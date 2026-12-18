"""Actual chat, model editor and Accounts against controlled wait responses."""
from __future__ import annotations

import copy
import json
from urllib.parse import parse_qs, urlparse

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.test_reconnect_feed_browser import HISTORY_LANDED
from tests.settings_browser_helpers import settings_page, top_path

subscription_ui = setup_browser.subscription_ui
capture = setup_browser.capture

pytestmark = [pytest.mark.ui_browser]
TASK = "analysis-task"
# The wait picker offers an API lane per provider whose credential is stored.
API_LANE = "api:openai"


def _chip_look(card):
    """The card chip's status mark (docs/DESIGN.md "Status marks"): its body tone, the mark's shape and hue, and
    whether any of its dots animates."""
    return card.locator('[data-live-phase]').evaluate("""el => { const mark = el.querySelector(':scope > .status-mark');
        const dots = [...mark.querySelectorAll('i')].map(dot => getComputedStyle(dot).animationName);
        return {tone: el.dataset.chipTone, shape: mark.dataset.shape, hue: mark.dataset.hue,
            animation: dots.find(name => name !== 'none') || 'none'}; }""")


@pytest.fixture
def waiting_ui(subscription_ui):
    ui = subscription_ui
    page = ui["page"]
    ui["settings"]["OPENAI_API_KEY"] = "***set***"
    rows = {
        key: {"wait_id": key, "revision": 1, "task_attempt": 1, "role": role,
              "model": "claudexor::codex=gpt-test", "source": "codex",
              "credential_profile_id": account, "credential_harness": "codex",
              "reason": "quota", "reset_at": None, "auto_continue": True,
              "state": "waiting", "worker_slot_held": True}
        for key, role, account in [("main-wait", "main", "personal"), ("light-wait", "light", "work")]
    }
    history = [{"type": "task_model_wait", "task_id": TASK, "chat_id": 1,
                "ts": "2026-09-06T22:00:00Z", **copy.deepcopy(row)} for row in rows.values()]
    sockets, controls, logins = [], [], []
    acknowledgements = {}
    status = {"terminal": False, "fail_next": False, "stale_next": False}
    # The serving socket proves the document's data profile first (gateway/ws.py), or the page drops every frame.
    page.route_web_socket("**/ws", lambda socket: (sockets.append(socket), socket.send(setup_browser.PROFILE_FRAME)))
    page.add_init_script("""window.waitFrames = 0;
        window.WebSocket = class extends window.WebSocket {
            constructor(...args) { super(...args); this.addEventListener('message', () => { window.waitFrames += 1; }); }
        };""")

    def reply(route, body, code=200):
        route.fulfill(status=code, content_type="application/json", body=json.dumps(body))

    page.route("**/api/state", lambda route: reply(route, {
        "sha": "browser-fixture", "supervisor_ready": True, "projects": [],
        "main_attention": [], "main_attention_complete": True,
        "active_chat_activities": [] if status["terminal"] else [{
            "activity_id": TASK, "kind": "managed_task", "chat_id": 1, "phase": "working",
            "model_waits": rows,
        }],
    }))
    def history_reply(route):
        messages = []
        for event in history:
            if event['type'] == 'task_done':
                messages.append({**event, 'role': 'system', 'text': '', 'system_type': 'task_summary', 'tool_calls': 1})
            else:
                messages.append({'role': 'system', 'text': '', 'system_type': 'task_model_wait',
                                 'task_id': TASK, 'ts': event['ts'],
                                 'model_waits': {event['wait_id']: event},
                                 **({'task_terminal_status': 'completed'} if status['terminal'] else {})})
        # A whole room's page, under the profile the document proves (api_client.js `chatHistory`).
        reply(route, {"profile_scope": setup_browser.PREVIEW_SCOPE, "messages": [*ui.get('wait_chat_messages', []), *messages],
                      "progress": [], "has_more": False, "page_cursor": "recent"})

    page.route("**/api/chat/history*", history_reply)
    page.route(f"**/api/tasks/{TASK}", lambda route: reply(route, {
        "task_id": TASK, "status": "completed" if status["terminal"] else "running", "model_waits": rows,
    }))

    def decide(route):
        body = route.request.post_data_json
        controls.append(body)
        if status["fail_next"]:
            status["fail_next"] = False
            reply(route, {"error": "Fixture connection failed before confirmation"}, 503)
            return
        key = body["decision_id"].split(":", 2)[2]
        row = rows[key]
        if status['stale_next']:
            # The competing host update happens at dispatch, after the view's
            # observation, so a bootstrap state read cannot remove this race.
            status['stale_next'] = False
            row['revision'] = 5
        if body["request_id"] in acknowledgements:
            reply(route, {**acknowledgements[body["request_id"]], "duplicate": True, "wait": row})
            return
        if body["revision"] != row["revision"] or row["state"] != "waiting":
            reply(route, {"ok": False, "reason_code": "stale_model_wait", "error": "This wait has changed.",
                          "state": row["state"], "wait": row}, 409)
            return
        row["pending_action"] = copy.deepcopy(body)
        ack = {"ok": True, "decision_id": body["decision_id"], "request_id": body["request_id"],
               "state": "waiting", "duplicate": False, "applied": False,
               "wait": copy.deepcopy(row), "saved": body.get("persist_role") is True}
        acknowledgements[body["request_id"]] = ack
        reply(route, ack, 202)

    page.route("**/api/decisions", decide)

    def login(route):
        logins.append(route.request.post_data_json)
        reply(route, {"job_id": "fixture-login", "job": {"state": "waiting_for_input", "phase": "awaiting_user"},
                      "sequence": 1, "cursor": "fixture",
                      "deviceCode": {"flow": "chatgptDeviceCode", "verificationUrl": "https://auth.example/device", "userCode": "ABCD-1234"}})

    page.route("**/api/claudexor/login", login)
    page.route("**/api/claudexor/login/fixture-login", lambda route: reply(route, {
        "job": {"state": "waiting_for_input", "phase": "awaiting_user"}, "sequence": 1,
        "deviceCode": {"flow": "chatgptDeviceCode", "verificationUrl": "https://auth.example/device", "userCode": "ABCD-1234"},
    }))

    def emit(row):
        event = {"type": "task_model_wait", "task_id": TASK, "chat_id": 1,
                 "ts": "2026-09-06T22:01:00Z", **copy.deepcopy(row)}
        history.append(event)
        before = page.evaluate('window.waitFrames')
        sockets[-1].send(json.dumps({"type": "log", "chat_id": 1, "data": event}))
        page.wait_for_function('(before) => window.waitFrames > before', arg=before)

    def apply(key):
        row = rows[key]
        command = row.pop("pending_action")
        row["revision"] += 1
        row["applied_request_id"] = command["request_id"]
        if command["action"] == "auto_continue":
            row["auto_continue"] = command["auto_continue"]
        else:
            row["state"] = "resolved"
            row["resolution"] = "model_switched" if command["action"] == "switch" else "retry_requested"
        if row.get("review_operation"):
            row["requires_owner_action"] = row["state"] == "waiting" and not row["auto_continue"]
        emit(row)

    ui.update(rows=rows, controls=controls, logins=logins, emit=emit, apply=apply, wait_status=status,
              sockets=sockets, history=history)
    # The state snapshot can render waits before initial history rebuilds the
    # card. Anchor the fixture in an actual history row before measuring DOM
    # identity, focus or computed styles on that presentation generation.
    ui["wait_chat_messages"] = [{"role": "assistant", "is_progress": True, "task_id": TASK,
                                 "text": "Preparing the model request", "ts": "2026-09-06T21:59:59Z"}]
    page.goto(ui["url"] + "/")
    page.wait_for_selector(f'.chat-live-card[data-task-id="{TASK}"][data-ts]')
    page.wait_for_selector('[data-wait-id="light-wait"]')
    yield ui


def test_multiple_waits_toggle_and_exact_role_switch_wait_for_application(waiting_ui):
    ui, page = waiting_ui, waiting_ui["page"]
    main = page.locator('[data-wait-id="main-wait"]')
    light = page.locator('[data-wait-id="light-wait"]')
    card = page.locator(f'.chat-live-card[data-task-id="{TASK}"]')
    assert page.locator('.model-wait-row').count() == 2
    assert card.locator('[data-live-phase]').inner_text() == 'Waiting for access'
    # Quota that resumes by itself: a neutral chip with still dots, nothing that moves and no owner's amber.
    assert _chip_look(card) == {'tone': 'neutral', 'shape': 'still', 'hue': 'ink', 'animation': 'none'}
    assert card.get_attribute('data-expanded') == '0'
    assert 'worker slot' in card.locator('[data-wait-slot]').inner_text()
    assert light.locator('[data-wait-auto]').is_checked()
    assert 'Account: personal' in main.inner_text()
    assert 'Account: work' in light.inner_text()
    capture(page, 'waiting-two-roles')
    light.locator('[data-wait-auto]').uncheck()
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-notice]').textContent.includes('Request accepted')")
    assert ui['controls'][-1]['decision_id'] == f'model_wait:{TASK}:light-wait'
    assert ui['controls'][-1]['revision'] == 1
    assert ui['rows']['light-wait']['auto_continue'] is True
    ui['apply']('light-wait')
    page.wait_for_selector('[data-wait-id="light-wait"] [data-wait-change]:not([disabled])')
    assert not light.locator('[data-wait-auto]').is_checked()
    light.locator('[data-wait-change]').click()
    light.locator('[data-model-role-source]').select_option(API_LANE)
    light.locator('[data-model-role-model]').fill('owner-model')
    assert not light.locator('[data-wait-persist]').is_checked()
    light.locator('[data-wait-apply]').click()
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-notice]').textContent.includes('Request accepted')")
    command = ui['controls'][-1]
    assert command['model'] == 'openai::owner-model'
    assert command['credential_profile_id'] == ''
    assert command['persist_role'] is False
    assert command['decision_id'].endswith(':light-wait')
    assert page.locator('.model-wait-row').count() == 2, 'accepted is not applied'
    ui['apply']('light-wait')
    page.wait_for_selector('[data-wait-id="light-wait"]', state='detached')
    assert main.count() == 1
    stale = {**ui['rows']['light-wait'], 'state': 'waiting', 'revision': 1}
    ui['emit'](stale)
    assert light.count() == 0


@pytest.mark.parametrize('answered', [True, False], ids=['answered-account', 'failed-account'])
def test_read_again_of_the_general_list_reads_the_waits_account_list_again_only_when_it_came_short(waiting_ui, answered):
    """On a core that lists all models together the window's general list failed, while the wait's own account list
    answered or failed too: once the core answers, the picker's Read again reads the general list and what it backs.
    An answered account list is never asked again, so a failure of such a needless request cannot replace a working
    line; a failed one is read again with it."""
    ui, page = waiting_ui, waiting_ui['page']
    ui['bootstrap']['contract']['scopedModelCatalogs'] = False
    ui['backend'].update(catalog_status=503, catalog_response={'error': 'Fixture list unavailable.'})
    page.evaluate("""async () => {
        const url = performance.getEntriesByType('resource').map((entry) => entry.name)
            .find((name) => new URL(name).pathname.endsWith('/settings_catalog.js'));
        await (await import(url)).refreshModelCatalog();
    }""")
    ui['backend'].clear()
    state = {'account_down': not answered}
    accounts = []

    def account_list(route):
        if not parse_qs(urlparse(route.request.url).query).get('source_id'):
            route.fallback()
            return
        accounts.append(route.request.url)
        if state['account_down']:
            route.fulfill(status=503, content_type='application/json', body=json.dumps({'error': 'Fixture account unavailable.'}))
        else:
            route.fallback()

    page.route('**/api/model-catalog*', account_list)
    role = page.locator('[data-wait-id="light-wait"]')
    role.locator('[data-wait-change]').click()
    status, retry = role.locator('[data-model-role-status]'), role.locator('[data-model-role-retry]')
    page.wait_for_function("words => document.querySelector('[data-wait-id=\"light-wait\"] [data-model-role-status]')?.textContent.includes(words)",
                           arg='Uses your subscription' if answered else 'Fixture account unavailable')
    retry.wait_for(state='visible')
    state['account_down'] = answered  # an answered account would now fail, should it be asked; a failed one answers
    before = len(accounts)
    with page.expect_request(lambda request: urlparse(request.url).path == '/api/model-catalog' and not urlparse(request.url).query):
        retry.click()
    retry.wait_for(state='hidden')
    assert len(accounts) - before == (0 if answered else 1), accounts[before:]
    assert 'Uses your subscription' in status.inner_text()
    assert not ui['controls'], 'reading again decides nothing for the task'


def test_edit_focus_persist_choice_and_narrow_layout_survive_sibling_updates(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    main = page.locator('[data-wait-id="main-wait"]')
    main.locator('[data-wait-change]').click()
    field = main.locator('[data-model-role-model]')
    field.fill('chosen-model')
    field.evaluate('(el) => { el.focus(); el.setSelectionRange(2, 5); window.waitInput = el; }')
    ui['rows']['light-wait']['revision'] += 1
    ui['rows']['light-wait']['reset_at'] = '2026-09-07T01:00:00Z'
    ui['emit'](ui['rows']['light-wait'])
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reset]').textContent.includes('Quota resets')")
    assert field.input_value() == 'chosen-model'
    assert field.evaluate('(el) => el === window.waitInput && document.activeElement === el && el.selectionStart === 2 && el.selectionEnd === 5')
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'waiting-model-picker-narrow')
    main.locator('[data-wait-persist]').check()
    main.locator('[data-wait-apply]').click()
    page.wait_for_function("() => document.querySelector('[data-wait-id=main-wait] [data-wait-notice]').textContent.includes('Settings saved')")
    assert ui['controls'][-1]['persist_role'] is True
    assert ui['controls'][-1]['decision_id'].endswith(':main-wait')


def test_auth_opens_existing_accounts_login_for_the_exact_profile(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    row = ui['rows']['light-wait']
    row.update(revision=2, reason='auth', worker_slot_held=False)
    ui['emit'](row)
    auth = page.locator('[data-wait-id="light-wait"]')
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]').textContent === 'Sign-in required'")
    assert not auth.locator('[data-wait-auto]').is_visible()
    capture(page, 'waiting-auth')
    auth.locator('[data-wait-login]').click()
    page.wait_for_selector('[data-login-card]')
    page.wait_for_function("() => document.querySelector('[data-login-card]').textContent.includes('ABCD-1234')")
    assert top_path(page) == 'accounts/codex', 'the sign-in card is on the provider\'s own page'
    assert settings_page(page, 'accounts/codex').locator('[data-login-card]').count() == 1
    assert ui['logins'][0]['harness'] == 'codex'
    assert ui['logins'][0]['profile_id'] == 'work'
    capture(page, 'waiting-auth-accounts')


def test_network_retry_reuses_request_and_terminal_history_suppresses_old_waits(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    ui['wait_status']['fail_next'] = True
    main = page.locator('[data-wait-id="main-wait"]')
    main.locator('[data-wait-retry]').click()
    main.locator('[data-wait-repeat]').wait_for(state='visible')
    request = copy.deepcopy(ui['controls'][-1])
    main.locator('[data-wait-repeat]').click()
    page.wait_for_function("() => document.querySelector('[data-wait-id=main-wait] [data-wait-notice]').textContent.includes('Request accepted')")
    assert ui['controls'][-1] == request
    terminal = {'type': 'task_done', 'task_id': TASK, 'status': 'completed',
                'artifact_status': 'ready', 'ts': '2026-09-06T22:02:00Z'}
    ui['wait_status']['terminal'] = True
    ui['history'].append(terminal)
    for socket in ui['sockets']:
        socket.send(json.dumps({'type': 'log', 'chat_id': 1, 'data': terminal}))
    page.wait_for_selector('.model-wait-row', state='detached')
    ui['emit']({**ui['rows']['light-wait'], 'revision': 99})
    assert page.locator('.model-wait-row').count() == 0
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector(f'.chat-live-card[data-task-id="{TASK}"][data-finished="1"]')
    assert page.locator('.model-wait-row').count() == 0
    capture(page, 'waiting-terminal-replay')


def test_stale_revision_uses_latest_host_state_before_a_new_action(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    ui['wait_status']['stale_next'] = True
    main = page.locator('[data-wait-id="main-wait"]')
    main.locator('[data-wait-retry]').click()
    page.wait_for_function("() => document.querySelector('[data-wait-id=main-wait] [data-wait-notice]').textContent.includes('This wait has changed')")
    assert main.locator('[data-wait-repeat]').is_hidden()
    previous = ui['controls'][-1]
    main.locator('[data-wait-retry]').click()
    page.wait_for_function("() => document.querySelector('[data-wait-id=main-wait] [data-wait-notice]').textContent.includes('Request accepted')")
    assert ui['controls'][-1]['revision'] == 5
    assert ui['controls'][-1]['request_id'] != previous['request_id']


def test_wait_updates_preserve_reading_position_away_from_the_live_edge(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    ui['wait_chat_messages'] = [{
        'role': 'user', 'text': f'Earlier message {index}: ' + 'Context retained for the task. ' * 12,
        'client_message_id': f'earlier-{index}', 'ts': f'2026-09-06T21:{index:02d}:00Z',
    } for index in range(24)]
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector('.chat-bubble.user')
    page.wait_for_selector('[data-wait-id="light-wait"]')
    page.wait_for_selector('#chat-messages[data-history-hydrated="true"]')
    scroll = page.locator('#chat-messages')
    scroll.evaluate('(el) => { el.style.overflowAnchor = "none"; }')
    # A real upward gesture cancels the initial history-follow frames and
    # establishes reading intent; assigning scrollTop alone does neither.
    page.wait_for_function("() => document.querySelector('#chat-messages').scrollTop > 0")
    scroll.hover()
    page.mouse.wheel(0, 300 - scroll.evaluate('(el) => el.scrollTop'))
    page.wait_for_function("() => Math.abs(document.querySelector('#chat-messages').scrollTop - 300) <= 1")
    assert scroll.evaluate('(el) => el.scrollHeight - el.clientHeight - el.scrollTop > 48')
    anchor = page.locator('.chat-bubble.user').nth(2)
    before = anchor.bounding_box()['y']
    ui['rows']['light-wait'].update(revision=2, reason='auth')
    ui['emit'](ui['rows']['light-wait'])
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]').textContent === 'Sign-in required'")
    assert abs(anchor.bounding_box()['y'] - before) <= 1
    capture(page, 'waiting-scroll-preserved')


def test_mixed_access_wait_replays_and_opens_accounts_without_automatic_login(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    ui['rows']['light-wait'].update(revision=2, reason='auth_quota', credential_profile_id='')
    ui['emit'](ui['rows']['light-wait'])
    mixed = page.locator('[data-wait-id="light-wait"]')
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]').textContent === 'Waiting for access'")
    assert mixed.locator('[data-wait-login]').is_hidden()
    assert mixed.locator('[data-wait-auto]').is_checked()
    assert mixed.locator('[data-wait-auto-label]').inner_text() == 'Continue automatically when access is restored'
    assert 'Some accounts need sign-in; others are waiting for quota.' in mixed.inner_text()
    assert 'Auto rotation' in mixed.inner_text() and 'Account:' not in mixed.inner_text()
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector('[data-wait-id="light-wait"]')
    assert mixed.locator('[data-wait-reason]').inner_text() == 'Waiting for access'
    mixed.locator('[data-wait-auto]').uncheck()
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-notice]').textContent.includes('Request accepted')")
    ui['apply']('light-wait')
    page.wait_for_selector('[data-wait-id="light-wait"] [data-wait-change]:not([disabled])')
    assert not mixed.locator('[data-wait-auto]').is_checked()
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'waiting-mixed-access-narrow')
    mixed.locator('[data-wait-settings]').click()
    settings_page(page, 'accounts').wait_for(state='visible')
    assert top_path(page) == 'accounts'
    assert ui['logins'] == []


def test_dated_unavailable_pool_waits_visibly_without_a_sign_in_prompt(waiting_ui):
    """An engine-dated pool refusal is neither quota nor sign-in: the card says so, names the
    engine's reset, keeps automatic continuation and never offers a login."""
    ui, page = waiting_ui, waiting_ui['page']
    ui['rows']['light-wait'].update(revision=2, reason='unavailable', credential_profile_id='',
                                    reset_at='2026-09-07T01:00:00Z')
    ui['emit'](ui['rows']['light-wait'])
    pool = page.locator('[data-wait-id="light-wait"]')
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]').textContent === 'Waiting for an account'")
    assert pool.locator('[data-wait-login]').is_hidden()
    assert pool.locator('[data-wait-auto]').is_checked()
    assert pool.locator('[data-wait-auto-label]').inner_text() == 'Continue automatically when access is restored'
    reset = pool.locator('[data-wait-reset]').inner_text()
    assert 'No account can serve this model now.' in reset and 'availability is unconfirmed' in reset
    assert 'Quota' not in reset and 'sign-in' not in pool.inner_text().lower()
    capture(page, 'waiting-unavailable-pool')
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'waiting-unavailable-pool-narrow')
    ui['rows']['light-wait'].update(revision=3, reset_at=None)
    ui['emit'](ui['rows']['light-wait'])
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reset]').textContent.includes('The reset time is not known.')")
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector('[data-wait-id="light-wait"]')
    assert pool.locator('[data-wait-reason]').inner_text() == 'Waiting for an account'
    assert ui['logins'] == []


@pytest.mark.parametrize("case,reason,access,label,signin,words", [
    ("auth", "auth", "auth", "Sign-in required", True, ""),
    ("quota", "quota", "quota", "Waiting for quota", False, "Quota reset time is not known."),
    ("combined", "auth_quota", "auth_quota", "Waiting for access", False,
     "Some accounts need sign-in; others are waiting for quota."),
    ("unavailable", "unavailable", "unavailable", "Waiting for an account", False,
     "No account can serve this model now."),
    ("unconfirmed", "auth", "", "Waiting for provider access", False, ""),
], ids=["auth", "quota", "combined", "unavailable", "unconfirmed"])
def test_engine_wait_follows_the_access_its_refusal_proved_and_offers_sign_in_only_for_authentication(
        waiting_ui, case, reason, access, label, signin, words):
    """The live producer states what its confirmed refusal proved in ``access_reason``. The real card says it, live and
    after a reload and on a phone, and offers the account's sign-in exactly when authentication is proven: the same
    row without that proof (``reason`` auth, access ``""``) only says it waits for provider access."""
    ui, page = waiting_ui, waiting_ui['page']
    pool = reason in ('auth_quota', 'unavailable')
    ui['rows']['light-wait'].update(revision=2, reason=reason, access_reason=access,
                                    credential_profile_id='' if pool else 'work',
                                    reset_at='2026-09-07T01:00:00Z' if reason == 'unavailable' else None)
    ui['emit'](ui['rows']['light-wait'])
    card = page.locator('[data-wait-id="light-wait"]')
    automatic = reason in ('quota', 'auth_quota', 'unavailable')

    def check_card():
        page.wait_for_function("label => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]')"
                               "?.textContent === label", arg=label)
        assert card.locator('[data-wait-login]').is_visible() is signin
        assert card.locator('[data-wait-auto]').is_visible() is automatic
        if automatic:
            assert card.locator('[data-wait-auto]').is_checked()
        reset = card.locator('[data-wait-reset]').inner_text()
        assert words in reset and ('Quota' not in reset or reason in ('quota', 'auth_quota'))
        assert ('Auto rotation' in card.inner_text()) is pool and ('Account: work' in card.inner_text()) is not pool

    check_card()
    capture(page, f'waiting-access-{case}')
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector('[data-wait-id="light-wait"]')
    check_card()
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    check_card()
    capture(page, f'waiting-access-{case}-narrow')
    assert ui['logins'] == []


def test_an_unconfirmed_quota_wait_keeps_its_control_and_promises_no_quota(waiting_ui):
    """A generic 402 on an explicit Wait names quota as its admission reason while its refusal proved nothing
    (``access_reason`` ''). The real card says it waits for provider access, keeps the automatic continuation
    the host polls worded for access, and promises neither quota nor a reset — live, after a reload, on a phone."""
    ui, page = waiting_ui, waiting_ui['page']
    ui['rows']['light-wait'].update(revision=2, reason='quota', access_reason='', reset_at='2026-09-07T01:00:00Z')
    ui['emit'](ui['rows']['light-wait'])
    card = page.locator('[data-wait-id="light-wait"]')

    def check_card():
        page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]')"
                               "?.textContent === 'Waiting for provider access'")
        assert card.locator('[data-wait-auto]').is_visible() and card.locator('[data-wait-auto]').is_checked()
        assert card.locator('[data-wait-auto-label]').inner_text() == 'Continue automatically when access is restored'
        assert card.locator('[data-wait-reset]').inner_text() == ''
        assert 'Quota' not in card.inner_text() and 'reset' not in card.inner_text().lower()
        assert card.locator('[data-wait-login]').is_hidden()

    check_card()
    capture(page, 'waiting-access-quota-unconfirmed')
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector('[data-wait-id="light-wait"]')
    check_card()
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    check_card()
    capture(page, 'waiting-access-quota-unconfirmed-narrow')
    assert ui['logins'] == []


def test_proven_authentication_opens_the_exact_profiles_sign_in(waiting_ui):
    """The explicit ``access_reason`` row reaches the same sign-in as a row from before the field."""
    ui, page = waiting_ui, waiting_ui['page']
    ui['rows']['light-wait'].update(revision=2, reason='auth', access_reason='auth', worker_slot_held=False)
    ui['emit'](ui['rows']['light-wait'])
    auth = page.locator('[data-wait-id="light-wait"]')
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]').textContent === 'Sign-in required'")
    auth.locator('[data-wait-login]').click()
    page.wait_for_selector('[data-login-card]')
    page.wait_for_function("() => document.querySelector('[data-login-card]').textContent.includes('ABCD-1234')")
    assert top_path(page) == 'accounts/codex', 'the sign-in card is on the provider\'s own page'
    assert ui['logins'][0]['harness'] == 'codex' and ui['logins'][0]['profile_id'] == 'work'
    capture(page, 'waiting-access-auth-accounts')


def _named_wait_engine(ui):
    page = ui['page']
    engine, store = 'build-box', 'fixture-remote-store'
    connection = {'name': engine, 'ssh_host': 'build-box.example', 'trusted': True}
    ui['settings'].update(OUROBOROS_ENGINE_CONNECTIONS=[connection],
                          OUROBOROS_ENGINE_TRUST={engine: {'store': store, 'principal': 'fixture-principal'}})
    page.route('**/api/engine-connections', lambda route: route.fulfill(json={
        'connections': [{**connection, 'observation': {'state': 'connected', 'store': store},
                         'owed_stops': {'runs': 0, 'starts': 0}}], 'stop_ledger_read': True,
    }))
    page.route(f'**/api/engine-connections/{engine}/catalog', lambda route: route.fulfill(json={
        'name': engine, 'state': 'connected', 'store_id': store, 'sources': [], 'harnesses': ['codex'],
        'accounts_state': 'ok', 'accounts': [{'harness_id': 'codex', 'profile_id': 'work',
                                            'enabled': True, 'verification': 'failed'}],
    }))
    return engine


def test_remote_authentication_opens_the_named_engine_without_local_login(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    engine = _named_wait_engine(ui)
    # The local subscription fixture already lists Codex gpt-test and the same work profile.
    row = ui['rows']['light-wait']
    row.update(revision=2, reason='auth', access_reason='auth', worker_slot_held=False,
               requires_owner_action=True, model=f'claudexor@{engine}::codex=gpt-test')
    ui['emit'](row)
    auth = page.locator('[data-wait-id="light-wait"]')
    auth.get_by_text('Sign-in required', exact=True).wait_for()
    button = auth.locator('[data-wait-login]')
    button.scroll_into_view_if_needed()
    label = button.inner_text()
    capture(page, 'waiting-access-remote-auth')
    button.click()

    destination = settings_page(page, f'engines/{engine}')
    destination.locator('[data-computer-harness="codex"]').filter(has_text='work').wait_for(timeout=10_000)
    assert top_path(page) == f'engines/{engine}'
    capture(page, 'waiting-access-remote-auth-engine')
    assert label == 'Remote sign-in'
    assert ui['logins'] == []
    assert page.locator('[data-login-card]').count() == 0


def test_remote_mixed_access_wait_opens_the_named_engine_settings(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    engine = _named_wait_engine(ui)
    row = ui['rows']['light-wait']
    row.update(revision=2, reason='auth_quota', access_reason='auth_quota',
               credential_harness='', credential_profile_id='', worker_slot_held=False,
               model=f'claudexor@{engine}::codex=gpt-test')
    ui['emit'](row)
    card = page.locator('[data-wait-id="light-wait"]')
    card.get_by_text('Waiting for access', exact=True).wait_for()
    assert card.locator('[data-wait-login]').is_hidden()
    control = card.locator('[data-wait-settings]')
    assert control.inner_text() == 'Accounts'
    control.click()

    path = f'engines/{engine}'  # Neither local Accounts nor its Resources row.
    destination = settings_page(page, path)
    destination.locator('[data-computer-harness="codex"]').filter(has_text='work').wait_for(timeout=10_000)
    assert top_path(page) == path
    assert ui['logins'] == []
    assert page.locator('[data-login-card]').count() == 0


def test_direct_api_wait_never_offers_subscription_login_or_auto_rotation(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    ui['rows']['light-wait'].update(revision=2, reason='auth', model='openai::primary-test', source='',
        credential_profile_id='', credential_harness='', auto_continue=False, availability_observation='unavailable')
    ui['emit'](ui['rows']['light-wait'])
    card = page.locator('[data-wait-id="light-wait"]')
    page.wait_for_function("() => document.querySelector('[data-wait-id=light-wait] [data-wait-reason]').textContent === 'Waiting for provider access'")
    assert card.locator('[data-wait-login]').is_hidden() and card.locator('[data-wait-auto]').is_hidden()
    assert 'Configured API access' in card.inner_text() and 'Auto rotation' not in card.inner_text()
    assert 'Automatic access checks are unavailable.' in card.inner_text()
    capture(page, 'waiting-direct-api-access')
    page.set_viewport_size({'width': 390, 'height': 844})
    assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    capture(page, 'waiting-direct-api-access-narrow')
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.wait_for_selector('[data-wait-id="light-wait"]')
    assert card.locator('[data-wait-login]').is_hidden()
    assert ui['logins'] == []


def test_a_spent_membership_window_shows_a_usage_limit_with_a_manual_retry(waiting_ui):
    ui, page = waiting_ui, waiting_ui['page']
    ui['rows']['main-wait'].update(
        revision=2, reason='quota', model='openai-compatible@member::k3.1-pro', source='',
        connection='openai-compatible@member', connection_profile='kimi-code',
        refusal_code='subscription_window_exhausted', credential_profile_id='', credential_harness='',
        auto_continue=False, availability_observation='unavailable', requires_owner_action=True)
    ui['emit'](ui['rows']['main-wait'])
    card = page.locator('[data-wait-id="main-wait"]')
    card.get_by_text('Membership usage limit reached', exact=True).wait_for()
    assert card.locator('[data-wait-model]').inner_text() == 'k3.1-pro · Kimi Code membership key'
    assert card.locator('[data-wait-reset]').inner_text() == (
        'Reset time not reported; check it in Kimi Code Console. '
        'Try again after the reset, choose another model, or stop.')
    assert card.locator('[data-wait-auto]').is_hidden() and card.locator('[data-wait-login]').is_hidden()
    assert card.locator('[data-wait-change]').is_visible() and card.locator('[data-wait-retry]').is_visible()
    # A desktop and a phone, both themes; the ordinary quota wait beside it keeps its own words.
    size = page.viewport_size
    for label, viewport in (('desktop', {'width': 1189, 'height': 789}), ('narrow', {'width': 390, 'height': 844})):
        page.set_viewport_size(viewport)
        for theme in ('light', 'dark'):
            page.evaluate('theme => document.documentElement.dataset.theme = theme', theme)
            card.scroll_into_view_if_needed()
            capture(page, f'waiting-membership-window-{label}-{theme}')
            assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth')
    page.set_viewport_size(size)
    assert page.locator('[data-wait-id="light-wait"] [data-wait-reason]').inner_text() != 'Membership usage limit reached'
    card.locator('[data-wait-retry]').click()
    page.wait_for_function("""() => document.querySelector('[data-wait-id=main-wait] [data-wait-notice]')
        .textContent.includes('Request accepted')""")
    assert ui['controls'][-1]['action'] == 'retry'


def test_wait_reconnect_preserves_unsubmitted_form_without_context_or_animation(waiting_ui):
    ui, page = waiting_ui, waiting_ui["page"]
    row = page.locator('[data-wait-id="main-wait"]')
    page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")
    waiting_card = page.locator('.chat-live-card[data-model-waiting="1"]')
    # An automatic wait is neutral and still; the same wait once only the owner can end it is the owner's move, amber.
    assert _chip_look(waiting_card) == {'tone': 'neutral', 'shape': 'still', 'hue': 'ink', 'animation': 'none'}
    ui['rows']['main-wait'].update(revision=2, auto_continue=False, requires_owner_action=True)
    ui['emit'](ui['rows']['main-wait'])
    page.wait_for_function("() => document.querySelector('.chat-live-card[data-model-waiting=\"1\"] .chat-live-phase')"
                           "?.dataset.chipTone === 'owner'")
    assert _chip_look(waiting_card) == {'tone': 'owner', 'shape': 'dot', 'hue': 'owner', 'animation': 'none'}
    row.locator('[data-wait-change]').click()
    field = row.locator('[data-model-role-model]')
    field.wait_for()
    assert row.locator('.model-role-details').count() == 0
    row.locator('[data-model-role-source]').select_option(API_LANE)
    assert row.locator('.model-role-details').count() == 0
    field.fill('unfinished-owner-model')
    row.locator('[data-wait-persist]').check()
    field.focus()
    field.evaluate("el => el.setSelectionRange(2, 8)")
    document_id = page.evaluate("window.waitDocumentId = crypto.randomUUID()")
    page.evaluate(HISTORY_LANDED)
    with page.expect_response('**/api/chat/history*'):
        ui["sockets"][-1].close()
    page.wait_for_function("() => window.historyLanded > 0")  # response received; assert the retained form below
    assert page.locator('[data-system-type="reconnect"]').count() == 0, "a reconnect adds no row"
    assert page.evaluate("window.waitDocumentId") == document_id
    assert field.input_value() == 'unfinished-owner-model'
    assert field.evaluate("el => document.activeElement === el")
    assert field.evaluate("el => [el.selectionStart, el.selectionEnd]") == [2, 8]
    assert row.locator('[data-wait-persist]').is_checked()
    assert row.locator('.model-role-details').count() == 0
    row.locator('[data-wait-apply]').click()
    page.wait_for_function("""() => document.querySelector('[data-wait-id=main-wait] [data-wait-notice]')
        .textContent.includes('Request accepted')""")
    assert ui["controls"][-1]["model"] == "openai::unfinished-owner-model"
    assert ui["controls"][-1]["persist_role"] is True
    assert set(ui["controls"][-1]) == {
        "request_id", "decision_id", "revision", "action", "model",
        "credential_profile_id", "use_local", "persist_role",
    }
    capture(page, "waiting-reconnected-draft-preserved")


def test_native_progress_keeps_its_wait_card_and_settles_only_its_controls(waiting_ui):
    ui, page = waiting_ui, waiting_ui["page"]
    task = "native-choice"

    def emit(frame):
        before = page.evaluate("window.waitFrames")
        ui["sockets"][-1].send(json.dumps(frame))
        page.wait_for_function("before => window.waitFrames > before", arg=before)

    progress = {"type": "chat", "role": "assistant", "chat_id": 1, "task_id": task,
                "is_progress": True, "content": "Checking the request",
                "ts": "2026-09-06T22:02:00Z"}
    emit(progress)
    card = page.locator(f'.chat-live-card[data-task-id="{task}"]')
    card.wait_for(state="visible")
    card.evaluate("el => { window.nativeWaitCard = el; }")
    wait = {**ui["rows"]["light-wait"], "wait_id": "native-wait", "worker_slot_held": False}
    event = {"type": "task_model_wait", "task_id": task, "chat_id": 1,
             "ts": "2026-09-06T22:02:01Z", **wait}
    emit({"type": "log", "chat_id": 1, "data": event})
    card.locator('[data-wait-id="native-wait"]').wait_for()
    emit({**progress, "content": "The same request is still waiting", "ts": "2026-09-06T22:02:02Z"})
    assert card.evaluate("el => el === window.nativeWaitCard")
    assert card.locator('[data-wait-id="native-wait"]').is_visible()
    assert card.locator('.model-wait-row').count() == 1
    assert page.locator(f'.chat-live-card[data-task-id="{TASK}"] .model-wait-row').count() == 2
    capture(page, "native-with-model-wait")
    terminal = {"type": "task_done", "task_id": task, "status": "completed",
                "ts": "2026-09-06T22:02:03Z"}
    emit({"type": "log", "chat_id": 1, "data": terminal})
    page.wait_for_selector(f'.chat-live-card[data-task-id="{task}"][data-finished="1"]')
    assert card.locator('.model-wait-row').count() == 0
    emit({"type": "log", "chat_id": 1, "data": {**event, "revision": 99}})
    assert card.locator('.model-wait-row').count() == 0
    assert page.locator(f'.chat-live-card[data-task-id="{TASK}"] .model-wait-row').count() == 2
    capture(page, "native-settled-sibling-waits-retained")


@pytest.mark.parametrize('action', ['switch', 'retry'])
def test_paid_review_controls_survive_author_terminal_and_reload(waiting_ui, tmp_path, monkeypatch, action):
    ui, page = waiting_ui, waiting_ui['page']
    monkeypatch.setenv('OUROBOROS_UI_EVIDENCE_DIR', str(tmp_path))
    print(f'PAID_REVIEW_UI_EVIDENCE {tmp_path}')
    # A paid operation owns a new wait. It cannot take over Light's existing wait ID.
    row = {**ui['rows']['light-wait'], 'wait_id': 'review-wait'}
    row.update(role='reviewer:one', worker_slot_held=False, requires_owner_action=False,
               model_wait_owner_id='review-operation-one',
               review_operation={'owner_id': 'review-operation-one', 'surface': 'task_acceptance',
                                 'retry_key': 'paid-panel', 'slot_id': 'one'})
    ui['rows'][row['wait_id']] = row
    # History can name an editor. Only the live review can confirm its current revision.
    proofs = []

    def confirm_review(route):
        proofs.append(row['revision'])
        proof = {'task_id': TASK, 'chat_id': 1, 'project_id': '', 'wait': row}
        route.fulfill(json={'review_wait': proof if row['state'] == 'waiting' else None})

    page.route(f'**/api/tasks/{TASK}?review_wait=review-wait', confirm_review)
    ui['emit'](row)
    waiter = page.locator('[data-wait-id="review-wait"]')
    waiter.locator('[data-wait-role]').filter(has_text='Reviewer').wait_for()
    assert page.locator('[data-wait-id="light-wait"] [data-wait-role]').inner_text() == 'Light'
    capture(page, 'paid-review-before-author-terminal')
    terminal = {'type': 'task_done', 'task_id': TASK, 'status': 'completed',
                'artifact_status': 'ready', 'ts': '2026-09-06T22:02:00Z'}
    ui['wait_status']['terminal'] = True
    ui['history'].append(terminal)
    ui['sockets'][-1].send(json.dumps({'type': 'log', 'chat_id': 1, 'data': terminal}))
    card = page.locator(f'.chat-live-card[data-task-id="{TASK}"][data-finished="1"]')
    card.wait_for()
    assert waiter.is_visible(), 'paid review outlives the terminal author'
    assert page.locator('[data-wait-id="main-wait"], [data-wait-id="light-wait"]').count() == 0
    assert _chip_look(card) == {'tone': 'ok', 'shape': 'dot', 'hue': 'ok', 'animation': 'none'}
    waiter.locator('[data-wait-auto]').uncheck()
    waiter.locator('[data-wait-notice]').filter(has_text='Request accepted').wait_for()
    assert ui['controls'][-1]['decision_id'] == f'model_wait:{TASK}:review-wait'
    assert proofs[-1] == ui['controls'][-1]['revision'] == row['revision']
    ui['apply']('review-wait')
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    card.wait_for()
    waiter.wait_for()
    assert not waiter.locator('[data-wait-auto]').is_checked()
    assert card.locator('[data-live-phase]').inner_text() == 'Done'
    capture(page, 'paid-review-after-author-terminal-reload')
    if action == 'switch':
        waiter.locator('[data-wait-change]').click()
        waiter.locator('[data-model-role-source]').select_option(API_LANE)
        waiter.locator('[data-model-role-model]').fill('replacement-reviewer')
        waiter.locator('[data-wait-apply]').click()
    else:
        waiter.locator('[data-wait-retry]').click()
    waiter.locator('[data-wait-notice]').filter(has_text='Request accepted').wait_for()
    assert ui['controls'][-1]['action'] == action
    assert ui['controls'][-1]['decision_id'] == f'model_wait:{TASK}:review-wait'
    assert proofs[-1] == ui['controls'][-1]['revision'] == row['revision']
    if action == 'switch':
        assert ui['controls'][-1]['model'] == 'openai::replacement-reviewer'
    ui['apply']('review-wait')
    waiter.wait_for(state='detached')
    ui['emit']({**row, 'revision': 99, 'state': 'waiting'})
    assert waiter.count() == 0, 'resolved operation cannot be revived by a stale waiting row'
    assert card.get_attribute('data-finished') == '1'


def test_a_checked_role_save_that_did_not_land_is_told_once_its_wait_settles(waiting_ui):
    """"Also save this role in Settings" is a separate fact from the task change. While the row
    waits, the card says it inline; once the row leaves because it resolved, one toast tells a
    save that did not land (a failure carrying the applied receipt, an unknown save whose row
    already resolved, a same-request duplicate). Finishing while waiting also tells it; merely
    disposing the view is silent."""
    ui, page = waiting_ui, waiting_ui['page']
    page.evaluate("""() => { window.__toasts = [];
        new MutationObserver((records) => { for (const record of records) for (const node of record.addedNodes)
            if (node.classList?.contains('toast')) window.__toasts.push(node.textContent); })
            .observe(document.body, { childList: true, subtree: true }); }""")
    toasts = lambda: page.evaluate('window.__toasts')  # noqa: E731
    answers, held = {}, []

    def decide(route):
        body = route.request.post_data_json
        ui['controls'].append(body)
        answer = answers[body['decision_id'].rsplit(':', 1)[1]].pop(0)
        if answer is None:
            held.append(route)  # answered later, after its row already resolved
            return
        code, payload = answer(body)
        route.fulfill(status=code, content_type='application/json', body=json.dumps(payload))

    page.route('**/api/decisions', decide)

    def resolved(key, request_id):
        row = ui['rows'][key]
        row.pop('pending_action', None)
        row.update(revision=row['revision'] + 1, state='resolved', resolution='model_switched',
                   applied_request_id=request_id)
        return copy.deepcopy(row)

    def pending(key, body):
        return {**copy.deepcopy(ui['rows'][key]),
                'pending_action': {k: v for k, v in body.items() if k != 'decision_id'}}

    def choose(key, model):
        view = page.locator(f'[data-wait-id="{key}"]')
        view.locator('[data-wait-change]').click()
        view.locator('[data-model-role-source]').select_option(API_LANE)
        view.locator('[data-model-role-model]').fill(model)
        view.locator('[data-wait-persist]').check()
        view.locator('[data-wait-apply]').click()
        return view

    # A failure that carries the applied receipt: the switch ran, the Settings save did not.
    answers['main-wait'] = [lambda body: (503, {
        'ok': False, 'reason_code': 'model_wait_decision_failed',
        'error': 'another settings write is still in progress after 1s; nothing was written — try again',
        'applied': True, 'saved': False, 'wait': resolved('main-wait', body['request_id'])})]
    choose('main-wait', 'busy-model').wait_for(state='detached')
    page.wait_for_function('() => window.__toasts.length === 1')
    assert toasts() == ['Main: model change applied; it was not saved in Settings.']
    assert ui['controls'][-1]['persist_role'] is True
    capture(page, 'role-save-applied-not-saved-toast')

    # The row resolves (the controller applied it) before the save answers; the save is unknown.
    answers['light-wait'] = [None]
    light = choose('light-wait', 'slow-model')
    for _ in range(500):
        if held:
            break
        page.wait_for_timeout(20)
    assert held, 'the request reached the host'
    ui['emit'](resolved('light-wait', ui['controls'][-1]['request_id']))
    light.wait_for(state='detached')
    assert len(toasts()) == 1, 'nothing is told before the Settings outcome is known'
    held.pop().fulfill(status=503, content_type='application/json', body=json.dumps({
        'ok': False, 'code': 'settings_save_timeout', 'saved': None,
        'error': 'the settings save is still running in the server and was left to finish on its own'}))
    page.wait_for_function('() => window.__toasts.length === 2')
    assert toasts()[1] == 'Light: model change applied; whether it was saved in Settings is unconfirmed.'
    capture(page, 'role-save-unconfirmed-after-resolution')

    # A same-request duplicate: still pending, the card says it inline; resolution tells it once.
    repeat = {**copy.deepcopy(ui['rows']['main-wait']), 'wait_id': 'repeat-wait', 'revision': 1, 'state': 'waiting'}
    for key in ('applied_request_id', 'resolution'):
        repeat.pop(key, None)
    ui['rows']['repeat-wait'] = repeat
    ui['emit'](repeat)
    answers['repeat-wait'] = [
        lambda body: (503, {'ok': False, 'reason_code': 'model_wait_decision_failed',
                            'error': 'Settings could not be read; nothing was written',
                            'applied': False, 'saved': False, 'wait': pending('repeat-wait', body)}),
        lambda body: (200, {'ok': True, 'decision_id': body['decision_id'], 'request_id': body['request_id'],
                            'state': 'waiting', 'duplicate': True, 'applied': False, 'saved': False,
                            'wait': pending('repeat-wait', body)})]
    view = choose('repeat-wait', 'repeat-model')
    view.locator('[data-wait-repeat]').wait_for(state='visible')
    first = copy.deepcopy(ui['controls'][-1])
    view.locator('[data-wait-repeat]').click()
    view.locator('[data-wait-notice]').filter(
        has_text='Settings were not saved. Request accepted; waiting for the task to apply it.').wait_for()
    assert ui['controls'][-1] == first, 'the same request, never a new one'
    capture(page, 'role-save-not-saved-pending-duplicate')
    assert len(toasts()) == 2
    ui['emit'](resolved('repeat-wait', first['request_id']))
    view.wait_for(state='detached')
    page.wait_for_function('() => window.__toasts.length === 3')
    assert toasts()[2] == 'Main: model change applied; it was not saved in Settings.'
    ui['emit'](ui['rows']['repeat-wait'])  # the same resolved frame again
    page.wait_for_timeout(300)
    assert len(toasts()) == 3, 'told once'

    # The task finishes with no resolved row: there is still news about this request's save.
    task = 'closing-task'

    def frame(data):
        before = page.evaluate('window.waitFrames')
        ui['sockets'][-1].send(json.dumps(data))
        page.wait_for_function('before => window.waitFrames > before', arg=before)

    progress = {'type': 'chat', 'role': 'assistant', 'chat_id': 1, 'task_id': task, 'is_progress': True,
                'content': 'Checking the request', 'ts': '2026-09-06T22:03:00Z'}
    frame(progress)
    closing = {**copy.deepcopy(repeat), 'wait_id': 'closing-wait', 'role': 'light', 'revision': 1, 'state': 'waiting'}
    for key in ('applied_request_id', 'resolution'):
        closing.pop(key, None)
    # This wait is closing-task's own: the census (which the frame below reads again) lists it under no other task.
    frame({'type': 'log', 'chat_id': 1, 'data': {'type': 'task_model_wait', 'task_id': task, 'chat_id': 1,
                                                 'ts': '2026-09-06T22:03:01Z', **closing}})
    answers['closing-wait'] = [lambda body: (503, {
        'ok': False, 'reason_code': 'model_wait_decision_failed', 'error': 'The Settings write was refused.',
        'applied': False, 'saved': False,
        'wait': {**copy.deepcopy(closing), 'pending_action': {k: v for k, v in body.items() if k != 'decision_id'}}})]
    closing_view = choose('closing-wait', 'closing-model')
    closing_view.locator('[data-wait-notice]').filter(has_text='Settings were not saved.').wait_for()
    frame({'type': 'log', 'chat_id': 1, 'data': {'type': 'task_done', 'task_id': task, 'status': 'completed',
                                                 'ts': '2026-09-06T22:03:02Z'}})
    closing_view.wait_for(state='detached')
    page.wait_for_function('() => window.__toasts.length === 4')
    assert toasts()[3] == 'Light: model wait ended; it was not saved in Settings.'
    capture(page, 'role-save-task-ended-before-resolution')

    # Exercise the real model-wait disposer independently of chat's task_done handling.
    command = {k: v for k, v in ui['controls'][-1].items() if k != 'decision_id'}
    disposable = {**closing, 'wait_id': 'disposable-wait', 'pending_action': command}
    answers['disposable-wait'] = [lambda _body: (503, {
        'ok': False, 'reason_code': 'model_wait_decision_failed', 'error': 'The Settings write was refused.',
        'applied': False, 'saved': False, 'wait': disposable})]
    page.evaluate("""async (row) => {
        const { createModelWaitController } = await import('/static/modules/model_wait.js');
        const { showToast } = await import('/static/modules/toast.js');
        const root = document.createElement('section');
        const timelineEl = document.createElement('div');
        root.append(timelineEl);
        document.body.append(root);
        const controller = createModelWaitController({ getRecord: () => ({root, timelineEl}), notify: showToast });
        controller.observe('disposable-task', {type: 'task_model_wait', ...row});
        root.querySelector('[data-wait-repeat]').click();
        window.disposeWaitingView = () => {
            controller.destroy();
            const cleared = !root.querySelector('.model-wait-row');
            root.remove();
            return cleared;
        };
    }""", disposable)
    page.locator('[data-wait-id="disposable-wait"] [data-wait-notice]').filter(
        has_text='Settings were not saved.').wait_for(state='attached')
    assert page.evaluate('() => window.disposeWaitingView()'), 'the controller actually removed its wait'
    assert len(toasts()) == 4, 'disposing a still-waiting view does not announce an ending'
    capture(page, 'role-save-closed-without-resolution')
