"""Real UI modules against controlled subscription API responses, without runtime startup."""
from __future__ import annotations

import copy
import json
import time

import pytest

from tests._subscription_browser_shared import (
    PREVIEW_META as PREVIEW_META,
    PREVIEW_SCOPE as PREVIEW_SCOPE,
    PROFILE_FRAME as PROFILE_FRAME,
    WEB as WEB,
    capture as capture,
    capture_window_themes as capture_window_themes,
    passive_status as passive_status,
    scoped_catalog_answer as scoped_catalog_answer,
    status_answer as status_answer,
    subscription_ui as subscription_ui,
)
from tests._wizard_walk import rail_shows_its_steps, skip_to_review, walk
from tests.test_onboarding_complete_endpoint import (
    LIVE_SNAPSHOT, _pool, _profile, _setup_state,
    onboarding as onboarding,  # explicit re-export of the real atomic settings fixture
)
from tests.ui_chat_viewport_smoke import wait_drawer_closed

pytestmark = [pytest.mark.ui_browser]


def settings_saves(ui):
    """What each Settings Save wrote: its generic body together with the checker's keys the same
    Save sent first through the owner transaction (`/api/owner/safety-model`)."""
    saves, checker = [], {}
    for path, body in ui["posts"]:
        if path == "/api/owner/safety-model":
            checker = {**checker, **(body.get("settings") or {})}
        elif path == "/api/settings":
            saves.append({**body, **checker})
            checker = {}
    return saves


def show_fallback(page):
    """Close and leave Main's model list, then bring the Fallback group into view clear of the pinned footer."""
    from playwright.sync_api import expect

    main = page.locator('[data-model-role="main"] [data-model-role-model]')
    main.press('Escape')
    main.blur()
    expect(page.locator('[data-model-role="main"] [data-model-popup]')).to_be_hidden()
    group = page.locator('[data-model-role-group="fallback"]')
    group.evaluate("el => el.scrollIntoView({block: 'center'})")
    box, footer = group.bounding_box(), page.locator('.wizard-footer').bounding_box()
    assert box['y'] + box['height'] <= footer['y'], (box, footer)


def held_route(page, routes, request, method="POST"):
    """The route holding `request`, the exact request a test awaited, among `routes()`, the routes its handler holds.
    Sync Playwright dispatches route handlers only while inside its API. Yield to it in short intervals until the
    actual route arrives, without busy page evaluations or a single sleep that assumes it has arrived."""
    if request.method != method:
        raise AssertionError(f"expected a held {method}, got {request.method} {request.url}")
    deadline = time.monotonic() + 5
    while True:
        route = next((route for route in routes() if route.request is request), None)
        if route is not None:
            return route
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise AssertionError(f"no route holds {request.method} {request.url}")
        page.wait_for_timeout(min(25, remaining * 1000))


def _refresh_changed_inventory(page):
    """Read the wizard's new status rather than joining a read started before the fixture changed."""
    page.evaluate("async () => (await import('/onboarding/static/modules/claudexor_status_store.js'))"
                  ".claudexorStatus.refresh({afterCurrent: true})")


def summary_roles(page):
    """Summary's assignments, opened: one role's row by its label."""
    if not page.locator('[data-summary-assignments]').evaluate('el => el.open'):
        page.locator('[data-summary-assignments] > summary').click()
    rows = page.locator('[data-summary-part="assignments"] .summary-kv')
    return lambda label: rows.filter(has=page.get_by_text(label, exact=True))


def test_codex_quick_setup_computes_skipped_steps_and_finishes_once(subscription_ui, onboarding):
    ui = subscription_ui
    ui['backend']['client'] = onboarding.client
    onboarding.calls['snapshot_payload'] = {
        **LIVE_SNAPSHOT, 'harnesses': [LIVE_SNAPSHOT['harnesses'][1]],
        'profiles': {'profiles': [_profile('codex', 'personal')], 'harnessAccounts': [],
                     'accountPools': [_pool('codex', {'kind': 'profile', 'profileId': 'personal'})]},
        'model_catalog': ui['fixture']['catalog']['items'],
    }
    ui['fixture']['status']['profiles']['profiles'] = ui['fixture']['status']['profiles']['profiles'][:1]
    page = ui["page"]
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector('#skip-btn:not([hidden])')
    assert rail_shows_its_steps(page)
    capture(page, "accounts-connected")
    skip_to_review(page)
    page.wait_for_selector('.summary-card')
    assert "gpt-test" in page.locator('.summary-card').inner_text()
    page.locator('[data-summary-assignments] > summary').press('Enter')
    reviewers = page.locator('.summary-kv').filter(has=page.get_by_text('Reviewers', exact=True))
    assert "codex=gpt-test" in reviewers.inner_text()
    page.get_by_text('English, the source text; no language chosen yet.', exact=True).wait_for()
    capture(page, "summary-quick")
    page.click('#next-btn')
    page.wait_for_url(ui["url"] + "/")
    writes = [body for path, body in ui["posts"] if path == '/api/onboarding/complete']
    assert len(writes) == 1
    assert "OPENROUTER_API_KEY" not in writes[0]
    assert writes[0]["OUROBOROS_MODEL"] == 'claudexor::codex=gpt-test'
    # The reviewers are the catalog rows marked Reviewer; no lane is sent or kept.
    assert [row.get("review_eligible") for row in writes[0]["OUROBOROS_SUBAGENTS"]["items"]] == [True]
    assert not any(path == '/api/settings' for path, _ in ui["posts"])
    saved = onboarding.saved()
    assert saved['OUROBOROS_MODEL'] == writes[0]['OUROBOROS_MODEL']
    catalog = saved['OUROBOROS_SUBAGENTS']
    catalog = json.loads(catalog) if isinstance(catalog, str) else catalog
    posted = writes[0]["OUROBOROS_SUBAGENTS"]["items"]
    # The visible rows are saved as shown (the subscription preset may only append its own).
    assert [(row['subagent_id'], row.get('review_eligible')) for row in catalog['items'][:len(posted)]] == [('codex', True)]
    assert 'OUROBOROS_REVIEWER_SLOTS' not in saved
    assert not saved.get('OPENAI_API_KEY') and not saved.get('OPENROUTER_API_KEY')
    assert onboarding.calls['supervisor'] == 1


@pytest.mark.parametrize("source, filename, expected_source, artifact", [
    (r"W:\fixture\direct.gguf", "quant/previous.gguf", r"W:\fixture\direct.gguf", "direct.gguf"),
    ("fixture-labs/Local-GGUF", "quant/repository.gguf", "fixture-labs/Local-GGUF / quant/repository.gguf", "repository.gguf"),
], ids=["direct-Windows-file", "repository-file"])
def test_summary_local_artifact_and_late_review_pool_preserve_the_draft(subscription_ui, source, filename, expected_source, artifact):
    from playwright.sync_api import expect

    ui = subscription_ui
    page = ui["page"]
    legacy = "https://legacy.example.invalid/v1"
    ui["bootstrap"]["initialState"].update(
        localSource=source, localFilename=filename, localRoutingMode="all", legacyCompatibleBaseUrl=legacy,
        openaiKey=ui["bootstrap"]["secretPlaceholder"], compatibleBaseUrl="https://dedicated.example.invalid/v1",
    )
    page.route("**/*", lambda route: route.fallback() if route.request.url.startswith(ui["url"] + "/") else route.abort())
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector("#quick-start-btn:not([hidden])")
    walk(page, "accounts", "budget")
    preview_path = "**/api/onboarding/subagents/preview"
    held = []
    page.route(preview_path, lambda route: held.append(route))
    with page.expect_request(preview_path) as asked:
        page.click("#next-btn")
    page.wait_for_selector(".summary-card")
    summary = page.locator(".summary-card")

    def row(label):
        return summary.locator(".summary-kv").filter(has=page.get_by_text(label, exact=True)).locator("span")

    expect(row("Local source")).to_have_text(expected_source)
    expect(row("Main model")).to_have_text(f"Local · {artifact}")
    assert row("OpenAI").inner_text().startswith(f"configured for the legacy address {legacy}")
    assert "dedicated.example" not in row("OpenAI").inner_text()
    details = summary.locator("[data-summary-assignments]")
    caption = details.locator(":scope > summary")
    warning = page.locator("[data-review-pool-warning]")
    expect(warning).to_be_hidden()
    assert not details.evaluate("node => node.open")
    page.locator("#ui-language-select").select_option("__other__")
    language = page.locator("#ui-language-other")
    language.fill("pt-BR")
    language.press("Home")
    original = language.element_handle()
    caret = language.evaluate("node => node.selectionStart")

    def preview(request, *, packet, target):
        """Answers every held preview once `request`, the one the step asked for, is among them."""
        reply = copy.deepcopy(ui["fixture"]["preview"])
        reply["available_subagents"] = {"enabled": True, "items": [{
            "subagent_id": "fixture-reviewer", "review_eligible": True, "delivery": "packet" if packet else "native",
            "route": {"kind": "api_model", "target_id": target}, "recommended_use": "Fixture review.",
        }]}
        held_route(page, lambda: held, request)
        for route in held:
            route.fulfill(json=reply)
        held.clear()

    preview(asked.value, packet=True, target="openai::fixture-packet")
    expect(warning).to_be_visible()
    expect(warning).to_contain_text("Every reviewer is a Packet row")
    assert details.evaluate("node => node.open")
    assert original.evaluate("node => node === document.activeElement && node.isConnected")
    assert language.input_value() == "pt-BR" and language.evaluate("node => node.selectionStart") == caret
    expect(row("Safety Supervisor")).to_contain_text(f"Uses Light · Local · {artifact}")
    expect(row("Vision")).to_contain_text(f"Uses Main · Local · {artifact}")
    capture(page, f"summary-{artifact}-warning")

    # New ordinary status evidence asks for another preview while Summary remains mounted.
    def new_status(label):
        harness = ui["fixture"]["status"]["harnesses"][0]
        harness["models_error"] = label
        with page.expect_request(preview_path) as asked:
            _refresh_changed_inventory(page)
        return asked.value

    caption.press("Enter")
    assert not details.evaluate("node => node.open")
    preview(new_status("Fixture catalog changed"), packet=True, target="openai::fixture-fresh-packet")
    expect(row("Reviewers")).to_contain_text("fixture-fresh-packet", use_inner_text=False)
    assert not details.evaluate("node => node.open")
    expect(caption).to_be_focused()
    caption.press("Enter")
    assert details.evaluate("node => node.open")
    preview(new_status(""), packet=False, target="openai::fixture-reader")
    expect(warning).to_be_hidden()
    expect(row("Reviewers")).to_contain_text("fixture-reader")
    assert details.evaluate("node => node.open")
    expect(caption).to_be_focused()
    capture(page, f"summary-{artifact}-fresh-pool")

    language.press("Enter")  # Stage, do not save yet.
    assert not any(path == "/api/ui/i18n/language" for path, _ in ui["posts"])
    page.locator("#next-btn").press("Enter")
    page.wait_for_url(ui["url"] + "/")
    (writes,) = [body for path, body in ui["posts"] if path == "/api/onboarding/complete"]
    assert (writes["LOCAL_MODEL_SOURCE"], writes["LOCAL_MODEL_FILENAME"]) == (source, filename)
    assert [path for path, _ in ui["posts"] if path not in {"/api/onboarding/subagents/preview"}] == [
        "/api/onboarding/complete", "/api/ui/i18n/language",
    ]


@pytest.mark.parametrize("credential_harness, expected", [("codex", True), ("claude", False)])
def test_quick_start_requires_a_model_source_for_the_connected_harness(subscription_ui, credential_harness, expected):
    ui, page = subscription_ui, subscription_ui["page"]
    ui["fixture"]["catalog"]["model_sources"] = [
        {"id": "opaque-source", "label": "Managed models", "credentialHarness": credential_harness},
    ]
    with page.expect_response("**/api/model-catalog?view=sources"):
        page.goto(ui["url"] + "/onboarding")
    page.wait_for_function(
        "expected => document.querySelector('#quick-start-btn').hidden !== expected", arg=expected)
    assert page.locator("#quick-start-btn").is_visible() is expected


def test_settings_accounts_and_model_roles_use_the_same_compact_components(subscription_ui):
    from tests.settings_browser_helpers import open_settings
    ui = subscription_ui
    page = ui['page']
    page.goto(ui['url'] + '/#settings')
    # Subscription accounts live on Accounts and keys, never on Agents.
    accounts = open_settings(page, 'accounts')
    accounts.locator('[data-open-path^="accounts/"]').first.wait_for(state='visible')
    assert open_settings(page, 'agents').locator('#harness-accounts-groups, [data-open-path^="accounts/"]').count() == 0
    role = open_settings(page, 'models/role/main')
    main = role.locator('[data-model-role="main"]')
    main.locator('[data-model-role-model]').wait_for(state='visible')
    main.locator('[data-model-role-account]').select_option('work')
    controls = main.locator('.model-role-controls input, .model-role-controls select:not([data-model-role-source]), .model-role-controls [data-source-picker]')
    shapes = controls.evaluate_all("""(els) => els.filter((el) => !el.hidden && el.getClientRects().length).map((el) => ({
        font: getComputedStyle(el).fontSize, height: Math.round(el.getBoundingClientRect().height) }))""")
    assert len(shapes) >= 3, shapes  # source, model and account at least
    assert {shape['font'] for shape in shapes} == {'14px'}, shapes
    assert max(s['height'] for s in shapes) - min(s['height'] for s in shapes) <= 2, shapes
    capture(page, 'settings-models-desktop')
    page.set_viewport_size({'width': 390, 'height': 844})
    wait_drawer_closed(page)
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'settings-models-narrow')


def test_cursor_only_does_not_claim_model_access_and_api_only_finishes(subscription_ui):
    ui = subscription_ui
    ui['fixture']['status']['profiles']['profiles'] = [{
        'profile': {'profile_id': 'cursor-only', 'harness_id': 'cursor', 'enabled': True},
        'status': {'verification': 'passed'},
    }]
    page = ui['page']
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_function("() => document.querySelector('[data-agent-family=cursor]').textContent.includes('Signed in')")
    assert page.locator('#quick-start-btn').is_hidden()
    assert page.locator('#next-btn').is_disabled()
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent.startsWith('Cursor can run agents; Ouroboros itself still needs a model.')")
    assert 'still needs' not in page.locator('#agents-outcome').inner_text()
    # Removing the optional agent gives the API-only path the same five steps.
    ui['fixture']['status']['profiles']['profiles'] = []
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    page.click('#next-btn')
    page.wait_for_selector('#main-model')
    assert page.locator('#main-model').input_value()
    walk(page, 'models', 'summary')
    page.wait_for_selector('.summary-card')
    assert 'no API key' not in page.locator('.summary-card').inner_text()
    page.click('#next-btn')
    page.wait_for_url(ui['url'] + '/')
    body = [body for path, body in ui['posts'] if path == '/api/onboarding/complete'][0]
    assert body['OPENAI_API_KEY'] == 'fixture-api-credential'
    assert body['OUROBOROS_MODEL'].startswith('openai::')
    assert not body['subscriptionsConnected']


@pytest.mark.parametrize('sources_read', [True, False])
def test_an_agent_only_subscription_reads_what_it_runs_and_retry_stays_wherever_it_can_help(subscription_ui, sources_read):
    """Only agent subscriptions connected. Once the engine has named its model sources and none of them is connected,
    the reason beside Continue says what the subscriptions can run and what Ouroboros itself still needs; a healthy
    read leaves discovery nothing to retry, so there is no Retry and no "Optional" on the way forward. Retry stays
    wherever it can help: while the source list is unread, after a later read fails, and once a key makes the
    button the catalog's manual refresh again."""
    ui, page = subscription_ui, subscription_ui['page']
    ui['fixture']['status']['profiles']['profiles'] = [{
        'profile': {'profile_id': f'{harness}-only', 'harness_id': harness, 'enabled': True},
        'status': {'verification': 'passed'},
    } for harness in ('claude', 'cursor')]
    if not sources_read:
        ui['backend'].update(catalog_status=500, catalog_response={'error': 'Raw model service unavailable.'})
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_function("() => document.querySelector('[data-agent-family=cursor]').textContent.includes('Signed in')")
    reason = page.locator('.wizard-error')
    retry = page.locator('#onboarding-access-retry')
    optional = page.locator('[data-collapse="api-access"] > summary .selection-badge')
    if not sources_read:
        page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Raw model service unavailable')")
        assert reason.inner_text().startswith('Could not confirm that a connected account can run')
        assert 'Retry model discovery' in reason.inner_text() and retry.is_visible()
        assert optional.is_visible() and optional.inner_text() == 'Optional'
        assert page.locator('#next-btn').is_disabled()
        return
    page.wait_for_function("() => document.querySelector('.wizard-error').textContent.includes('still needs a model')")
    text = reason.inner_text()
    assert text == ('Claude Code and Cursor can run agents; Ouroboros itself still needs a model. '
                    'Connect Codex, add an API key, or choose a local model.')
    assert retry.is_hidden() and optional.is_hidden()
    assert page.locator('#next-btn').is_disabled() and page.locator('#quick-start-btn').is_hidden()
    capture(page, 'agent-only-sources-read')
    # A later read that fails is named, and named failures keep their Retry.
    ui['backend'].update(catalog_status=500, catalog_response={'error': 'Raw model service unavailable.'})
    ui['fixture']['status']['profiles']['profiles'].pop()  # Cursor disconnects: the connected set changes, the catalog is read again
    _refresh_changed_inventory(page)
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Raw model service unavailable')"
                           " && document.querySelector('.wizard-error').textContent.trim().startsWith('Claude Code can run agents;')")
    assert retry.is_visible() and reason.inner_text().startswith('Claude Code can run agents;')
    ui['backend'].pop('catalog_status'), ui['backend'].pop('catalog_response')
    with page.expect_response('**/api/onboarding/model-catalog'):
        retry.click()
    page.wait_for_function("() => document.querySelector('#onboarding-access-retry').hidden")
    # A key is another way to Main: Continue opens, and the button is the catalog's manual refresh again. The badge waits
    # for the provider's answer about the key.
    from playwright.sync_api import expect

    page.route('**/api/providers/test', lambda route: route.fulfill(json={'ok': True}))
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('fixture-api-credential')
    page.wait_for_selector('#next-btn:not([disabled])')
    assert retry.is_visible() and reason.inner_text() == ''
    assert optional.is_hidden(), 'a typed key is not Configured yet'
    page.locator('#openai-key').blur()
    expect(optional).to_have_text('Configured')
    assert retry.is_visible()
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts'])


@pytest.mark.parametrize('http_status', [200, 500])
def test_accounts_catalog_failure_is_visible_and_retry_keeps_the_draft(subscription_ui, http_status):
    ui, page = subscription_ui, subscription_ui['page']
    ui['backend'].update(preview_error='Agent model discovery unavailable.', catalog_status=http_status,
                         catalog_response={'error': 'Raw model service unavailable.'})
    page.goto(ui['url'] + '/onboarding')
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Raw model service unavailable')")
    assert page.locator('#next-btn').is_disabled()
    # The note offers only what the buttons allow: with Continue disabled, a Retry alone.
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.trim()"
                           ".endsWith('Agent model discovery unavailable. Retry.')")
    assert 'or Continue' not in page.locator('#onboarding-access-note').inner_text()
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('#openai-key').fill('owner-draft-credential')
    ui['backend'].pop('catalog_status')
    ui['backend'].pop('catalog_response')
    page.click('#onboarding-access-retry')
    page.wait_for_selector('#skip-btn:not([hidden])')
    assert page.locator('#openai-key').input_value() == 'owner-draft-credential'
    assert page.locator('[data-collapse="api-access"]').evaluate('(el) => el.open')
    assert not any(path == '/api/onboarding/complete' for path, _ in ui['posts'])


# The Work account list's reads, counted where the page makes them: `asked` at the call, `settled` in a task after the
# page has taken the answer in. A read the page never made shows in neither, whatever the network's timing.
WORK_ACCOUNT_READS = """(() => {
    const reads = window.__workReads = { asked: 0, settled: 0 };
    const settle = () => setTimeout(() => { reads.settled += 1; });
    const native = window.fetch;
    window.fetch = (input, init) => {
        const answer = native.call(window, input, init);
        if (!String(input?.url ?? input).includes('credential_profile_id=work')) return answer;
        reads.asked += 1;
        return answer.then((response) => {
            const body = response.json.bind(response);
            response.json = () => body().finally(settle);
            return response;
        }, (error) => { settle(); throw error; });
    };
})()"""


def test_late_catalog_does_not_restore_access_after_the_account_disconnects(subscription_ui):
    ui, page = subscription_ui, subscription_ui['page']
    ui['backend']['preview_error'] = 'Agent inventory unavailable.'
    held = []
    sources_pattern = '**/api/model-catalog?view=sources'
    page.route(sources_pattern, lambda route: held.append(route))
    with page.expect_request(sources_pattern) as asked:
        page.goto(ui['url'] + '/onboarding')
    request = asked.value
    held_route(page, lambda: held, request, 'GET')
    # The fixture has two verified Codex profiles; the family row shows their count, not a single login.
    page.wait_for_function("() => document.querySelector('#onboarding-access-note').textContent.includes('Checking model sources')"
                           " && document.querySelector('[data-agent-family=codex] .agent-family-status')?.textContent === '2 accounts signed in'")
    ui['fixture']['status']['profiles']['profiles'] = []
    _refresh_changed_inventory(page)
    page.wait_for_function("() => document.querySelector('[data-agent-family=codex] .agent-family-status')?.textContent === 'No account connected'")
    assert 'Checking model sources' in page.locator('#onboarding-access-note').inner_text()
    with page.expect_response(lambda response: response.request is request) as answered:
        for route in held:
            route.fulfill(content_type='application/json', body=json.dumps(ui['fixture']['catalog']))
    assert answered.value.ok and answered.value.finished() is None
    page.unroute(sources_pattern)
    # The wizard's own discovery has settled; a fulfilled route alone does not mean it processed the answer.
    page.wait_for_function("() => !document.querySelector('#onboarding-access-note').textContent.includes('Checking model sources')")
    assert page.locator('#next-btn').is_disabled()
    assert page.locator('#quick-start-btn').is_hidden()


def _zai_key(page, plan):
    page.locator('[data-collapse="api-access"] > summary').click()
    page.locator('[data-collapse="more-providers"] > summary').click()
    page.locator('#zai-key').fill('zai-fixture-credential')
    page.locator('#zai-plan').fill(plan)


def _recovery_light(ui, onboarding, monkeypatch, starts_inherited):
    """A setup reopened over the old global tier (Fast, kept: no role map saved) beside the launch map's Standard Main,
    Light following Main or on its own model, as the real bootstrap serves it; its catalog prices both models."""
    main_model, light_model = 'openai/fixture-main', 'openai/fixture-light'
    monkeypatch.setenv('OUROBOROS_MODEL_PROCESSING_PREFERENCES', '{"main": "standard"}')
    onboarding.settings_path.write_text(json.dumps({'OPENROUTER_API_KEY': 'fixture-openrouter-key',
        'OUROBOROS_MODEL': main_model, 'OUROBOROS_MODEL_LIGHT': '' if starts_inherited else light_model,
        'OUROBOROS_MODEL_FALLBACKS': '', 'OUROBOROS_CONSCIOUSNESS_SAFETY_MODE': 'full',
        'OUROBOROS_PROCESSING_PREFERENCE': 'fast'}), encoding='utf-8')
    initial = _setup_state(onboarding)  # `_live_setup`: the kept old tier and the tier read Start binds
    assert initial['retainedTier'] == {'tier': 'fast', 'launch': {'main': 'standard'}}
    ui['bootstrap'].update(initialState=initial, freshInstall=False)
    ui['fixture']['status']['profiles']['profiles'] = []
    ui['backend'].update(preview_client=onboarding.client, client=onboarding.client, catalog_response={
        'items': [{'id': model, 'value': model, 'label': model, 'price': {'input': 4, 'output': 20}}
                  for model in (main_model, light_model)], 'model_sources': [], 'errors': [], 'read_state': 'ok'})
    return initial, light_model
