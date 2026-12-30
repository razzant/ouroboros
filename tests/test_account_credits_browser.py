"""Settings and quota-wait credit controls through the real UI, using fake accounts and no provider."""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone

import pytest

from tests import test_subscription_setup_browser as setup_browser
from tests.settings_browser_helpers import go_back, open_entry, open_settings, top_path
from tests.test_account_resources_browser import frame_section, passive_read
from tests.test_model_wait_browser import waiting_ui as waiting_ui

subscription_ui = setup_browser.subscription_ui
capture = setup_browser.capture
held_route = setup_browser.held_route
pytestmark = [pytest.mark.ui_browser]
CREDIT_PATH = '/api/owner/claudexor/account-credits'
CREDIT = {
    'harnessId': 'codex', 'profileId': 'work', 'mode': 'native_credits',
    'payerId': 'example-payer-938472', 'payerLabel': 'Codex payer (…938472)',
    'eligible': False, 'enabled': False, 'reason': 'consent_disabled', 'revision': 'rev-initial',
}
CREDIT_B = CREDIT | {'payerId': 'example-payer-520431', 'payerLabel': 'Codex payer (…520431)', 'revision': 'rev-new-payer'}


def add_work_account(ui):
    status = ui['fixture']['status']
    profiles = status['profiles']['profiles']
    existing = next(row for row in profiles if row['profile']['harness_id'] == 'codex')
    if not any(row['profile']['profile_id'] == 'work' for row in profiles):
        profiles.append(copy.deepcopy(existing))
        profiles[-1]['profile'].update(profile_id='work', enabled=True, display_name='Example AI Lab')
        profiles[-1]['identity'] = {'label': 'Example AI Lab'}
    quota = copy.deepcopy(status['quota'][0])
    checked = datetime.now(timezone.utc).isoformat()
    quota['subject'].update(harness='codex', subject_id='work', credential_route='vendor_native')
    quota.update(source='codex_app_server', observed_at=checked, freshness='fresh')
    quota['constraints'][0].update(id='codex:secondary', label='Weekly', used_ratio=1, window_seconds=604800,
                                  cooldown_until=None, applies_to_request_kinds=['text'])
    status['quota'].append(quota)
    wire = json.loads((setup_browser.WEB / 'tests/fixtures/account_resources.json').read_text(encoding='utf-8'))
    resource = wire['quota']['resources'][0]
    resource['target'] = {'harness': 'codex', 'profile_id': 'work'}
    for facet in ('balances', 'spending', 'resets'):
        resource[facet].update(source='codex_app_server', observed_at=checked, freshness='fresh',
                               last_attempt_at=checked, last_error=None)
    resource['balances']['value'][0].update(id='codex:credits', amount='24.60', unit='credits', currency=None,
                                            decimal_places=None)
    status.update(resources=[resource], resource_capabilities_read='ok',
                  resource_capabilities={'read': True, 'refresh': True, 'reset': True})
    return {'snapshots': [quota], 'absences': [], 'refreshed_at': checked, 'resources': [resource]}


def bind_credit_routes(page, state):
    def answer(route):
        if state['unsupported']:
            route.fulfill(status=501, json={'error': 'not implemented'})
            return
        if route.request.method == 'PATCH':
            body = route.request.post_data_json
            state['patches'].append(body)
            if state.get('patch_error'):
                route.fulfill(status=state['patch_error'], json={'error': 'synthetic refusal'})
                return
            current = state['credit']
            if any(body[key] != current[key] for key in ('payerId', 'revision')):
                route.fulfill(status=409, json={'error': 'stale revision'})
                return
            assert not body['enabled'] or current['reason'] == 'consent_disabled'
            if current['reason'] == 'payer_unconfirmed':
                current.update(enabled=False, payerId=None, payerLabel=None, revision=None)
            else:
                current.update(enabled=body['enabled'], eligible=body['enabled'], revision=f"rev-{len(state['patches'])}",
                               reason=None if body['enabled'] else 'consent_disabled')
            if state.get('lose_answer'):
                route.fulfill(status=200, content_type='application/json', body='not a settings list')
                return
            if state.get('hold_patches'):
                # The engine applied the write; its answer to the page never arrives.
                state.setdefault('pending_patches', []).append(route)
                return
        else:
            state.setdefault('reads', []).append(state['credit']['revision'])
            if state.get('hold_reads'):
                state.setdefault('pending_reads', []).append(route)
                return
        route.fulfill(json={'client': 'ouroboros-example', 'accounts': [state['credit']]})

    page.route(f'**{CREDIT_PATH}', answer)


def is_credit_read(request):
    return request.method == 'GET' and request.url.endswith(CREDIT_PATH)


def fulfill_credit_read(page, state, request):
    route = held_route(page, lambda: state.get('pending_reads', ()), request, 'GET')
    state['hold_reads'] = False
    pending = state.pop('pending_reads')
    assert pending == [route]
    route.fulfill(json={'client': 'ouroboros-example', 'accounts': [state['credit']]})


@pytest.mark.parametrize(('width', 'theme'), [(1440, 'light'), (390, 'dark')])
def test_pinned_quota_wait_opens_resources_and_credit_changes_are_explicit(waiting_ui, width, theme):
    from playwright.sync_api import expect

    ui, page = waiting_ui, waiting_ui['page']
    state = {'credit': CREDIT.copy(), 'patches': [], 'unsupported': False}
    quota_response = add_work_account(ui)
    pending_refresh = []
    page.route('**/api/claudexor/quota/refresh', lambda route: pending_refresh.append(route))
    bind_credit_routes(page, state)
    page.set_viewport_size({'width': width, 'height': 920})
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    ui['rows']['light-wait'].update(pinned_credential_profile_id='work', access_reason='quota')
    ui['errors'].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    wait = page.locator('[data-wait-id="light-wait"]')
    settings = wait.locator('[data-wait-settings]')
    expect(settings).to_be_visible()
    expect(wait.locator('[data-wait-credits]')).to_have_count(0)
    settings.scroll_into_view_if_needed()
    capture(page, f'account-credits-{width}-{theme}-wait')
    settings.click()
    target = page.locator('[data-harness="codex"][data-profile="work"]')
    more = target.locator('[data-resources]')
    panel = target.locator('.account-resource-panel')
    section = panel.locator('[data-credits-section]')
    expect(section.locator('[data-credits-state]')).to_have_text('Off')
    assert top_path(page) == 'accounts/codex'
    expect(panel).to_contain_text('100% used')
    expect(page.locator('[data-profile="personal"] .account-resource-panel')).to_have_count(0)
    expect(more).to_have_attribute('aria-expanded', 'true')
    expect(more).to_be_focused()
    expect(panel.get_by_role('heading', name='Resources', exact=True)).to_be_in_viewport(ratio=1)
    assert section.evaluate('e => e.scrollWidth <= e.clientWidth + 1')
    frame_section(section)
    capture(page, f'account-credits-{width}-{theme}-off')

    allow = section.locator('[data-credit-allow]')
    allow.click()
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    expect(dialog).to_contain_text(state['credit']['payerLabel'])
    expect(dialog).to_contain_text('subagents, reviews and background work')
    budget = dialog.locator('.confirm-dialog-detail-row').filter(has=page.get_by_text('Budget', exact=True)).locator('dd')
    expect(budget).to_have_text('Limits count only known costs. More requests can use credits while charges are unknown.')
    expect(budget).to_be_in_viewport(ratio=1)
    passive_read(page)  # reading unrelated account facts does not remount the modal
    expect(dialog.locator('[data-confirm-cancel]')).to_be_focused()
    capture(page, f'account-credits-{width}-{theme}-confirm')
    dialog.locator('[data-confirm-cancel]').click()
    expect(allow).to_be_focused()
    assert not state['patches']
    allow.click()
    dialog.locator('[data-confirm-ok]').click()
    expect(section.locator('[data-credits-state]')).to_have_text('On')
    expect(page.get_by_role('status').filter(has_text='Credit permission saved')).to_be_visible()
    expect(section.locator('.resource-message')).to_have_count(0)
    assert state['patches'] == [{key: CREDIT[key] for key in ('harnessId', 'profileId', 'payerId', 'revision')} | {'enabled': True}]
    frame_section(section)
    capture(page, f'account-credits-{width}-{theme}-on')

    # A refresh can lose payer confirmation without changing the saved grant's payer or revision.
    expect(panel).to_contain_text('24.60 credits')
    expect(panel.get_by_text('Extra usage', exact=True)).to_be_visible()
    expect(panel.locator('[data-resource-reset="opaque-grant"]')).to_have_attribute('aria-disabled', 'false')
    refresh = panel.locator('[data-refresh-account]') if width < 980 else page.locator('#btn-harness-refresh')
    prior = {key: state['credit'][key] for key in ('harnessId', 'profileId', 'payerId', 'revision')}
    with page.expect_request('**/api/claudexor/quota/refresh') as refresh_request:
        refresh.click()
    refresh_route = held_route(page, lambda: pending_refresh, refresh_request.value)
    unknown = copy.deepcopy(quota_response)
    checked = datetime.now(timezone.utc).isoformat()
    unknown['refreshed_at'] = checked
    for facet in ('balances', 'spending', 'resets'):
        unknown['resources'][0][facet].update(value=None, freshness='unknown', observed_at=checked,
                                              last_attempt_at=checked, last_error='payer_unconfirmed')
    state['credit'].update(payerLabel='Previous payer (…938472)', eligible=False, reason='payer_unconfirmed')
    pending_refresh.remove(refresh_route)
    with page.expect_response(lambda answer: is_credit_read(answer.request)):
        refresh_route.fulfill(json=unknown)
    expect(section.get_by_text('Checking credit settings…', exact=True)).to_have_count(0)
    expect(section.locator('[data-credits-state]')).to_have_text('Previous permission')
    expect(section).to_contain_text(state['credit']['payerLabel'])
    expect(section).to_contain_text('You can still turn off the last saved permission.')
    expect(section.locator('[data-credit-allow]')).to_have_count(0)
    expect(panel).to_contain_text('100% used')  # Included quota is independent of the payer's financial facets.
    expect(panel).not_to_contain_text('24.60 credits')
    expect(panel.get_by_text('Extra usage', exact=True)).to_have_count(0)
    expect(panel.locator('.resource-reset-offer, [data-resource-reset]')).to_have_count(0)
    for facet, label in (('balances', 'Balance'), ('spending', 'Spending'), ('resets', 'Resets')):
        line = panel.locator(f'[data-resource-reading="facet:{facet}"]')
        expect(line).to_contain_text(f'{label}: payer not confirmed · checked')
        expect(line).not_to_contain_text('Last check failed')
    frame_section(section)
    capture(page, f'account-credits-{width}-{theme}-previous-payer')
    revoke = section.locator('[data-credit-revoke]')
    expect(revoke).to_have_attribute('aria-disabled', 'false')
    revoke.click()
    expect(dialog).to_have_count(0)
    expect(section.locator('[data-credits-state]')).to_have_text('Off')
    expect(section.locator('[data-credit-allow], [data-credit-revoke]')).to_have_count(0)
    assert state['patches'][1:] == [prior | {'enabled': False}]
    assert not ui['controls'] and not ui['logins']

    # Restore A's verified permission, then simulate a provider refresh that confirms payer B.
    # Deliberately leave the refresh response pending: the app must not paint or read A as current.
    state['credit'].update(CREDIT | {'enabled': True, 'eligible': True, 'reason': None, 'revision': 'rev-current-a'})
    more.click()
    more.click()
    show = section.locator('[data-credits-state]')
    expect(show).to_have_text('On')
    prior_reads = list(state['reads'])
    with page.expect_request('**/api/claudexor/quota/refresh') as refresh_request:
        refresh.click()
    expect(show).to_have_text('Previous permission')
    refresh_route = held_route(page, lambda: pending_refresh, refresh_request.value)
    assert state['reads'] == prior_reads
    assert len(pending_refresh) == 1
    state['credit'].update(CREDIT_B)
    pending_refresh.remove(refresh_route)
    refresh_route.fulfill(json=quota_response)
    expect(show).to_have_text('Off')
    expect(section).to_contain_text(CREDIT_B['payerLabel'])
    expect(section).not_to_contain_text(CREDIT['payerLabel'])
    assert state['reads'] == prior_reads + [CREDIT_B['revision']]
    assert len(state['patches']) == 2


def test_confirmed_payer_omission_survives_a_later_failed_financial_check(subscription_ui):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    prior = add_work_account(ui)
    observed = datetime.now(timezone.utc) - timedelta(minutes=10)
    original = (observed - timedelta(minutes=2)).isoformat()
    for name in ('balances', 'spending', 'resets'):
        prior['resources'][0][name].update(observed_at=original, last_attempt_at=original)
    update = copy.deepcopy(prior)
    for offset, name in enumerate(('balances', 'spending', 'resets')):
        checked = (observed + timedelta(minutes=offset)).isoformat()
        update['resources'][0][name].update(value=None, freshness='unknown', observed_at=checked,
                                           last_attempt_at=checked, last_error='not_reported_for_confirmed_payer')
    page.route('**/api/claudexor/quota/refresh', lambda route: route.fulfill(json=update))
    credits = {'credit': CREDIT.copy(), 'patches': [], 'unsupported': False}
    bind_credit_routes(page, credits)
    page.set_viewport_size({'width': 390, 'height': 920})
    page.goto(ui['url'] + '/#settings')
    open_settings(page, 'accounts/codex')
    row = page.locator('[data-harness="codex"][data-profile="work"]')
    row.locator('[data-resources]').click()
    panel = row.locator('.account-resource-panel')
    refresh = panel.locator('[data-refresh-account]')
    balance = panel.locator('[data-resource-reading="facet:balances"]')
    spending = panel.locator('[data-resource-reading="facet:spending"]')
    resets = panel.locator('[data-resource-reading="facet:resets"]')
    expect(panel).to_contain_text('24.60 credits')
    refresh.click()
    for line, label in ((balance, 'Balance'), (spending, 'Spending'), (resets, 'Resets')):
        expect(line).to_contain_text(f'{label}: not reported for this payer · checked')
        expect(line).not_to_contain_text('Last check failed')

    update['resources'][0]['spending'].update(last_attempt_at=datetime.now(timezone.utc).isoformat(),
                                               last_error='network_timeout')
    refresh.click()
    expect(spending).to_contain_text('Spending: not reported · checked')
    expect(spending).to_contain_text('Last check failed · attempted')
    expect(spending).not_to_contain_text('for this payer')
    expect(balance).to_contain_text('Balance: not reported for this payer')
    expect(resets).to_contain_text('Resets: not reported for this payer')
    expect(panel).not_to_contain_text('24.60 credits')
    expect(panel.get_by_text('Extra usage', exact=True)).to_have_count(0)
    expect(panel.locator('[data-resource-reset]')).to_have_count(0)
    panel.get_by_text('Source details', exact=True).click()
    expect(panel.locator('[data-resource-reading="source:spending"]')).to_contain_text(
        f"{update['resources'][0]['spending']['observed_at']} · network_timeout")
    assert not credits['patches']


@pytest.mark.parametrize('used', [0.90, 1], ids=['ordinary-denial-at-90', 'window-at-100'])
def test_included_text_block_without_date_is_visible_without_inventing_recovery(subscription_ui, used):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    refresh = add_work_account(ui)
    status = ui['fixture']['status']
    now = datetime.now(timezone.utc)
    # used_ratio measures the window; availability.state and blocking_constraints carry the separate refusal.
    block_id = 'codex:ordinary_usage_denied' if used < 1 else 'codex:primary'
    block_label = 'Included text usage denied' if used < 1 else 'Limit reached'
    for snap, ratio, state in zip(status['quota'], (0.25, used), ('available', 'exhausted'), strict=True):
        snap['subject'].update(credential_route='vendor_native', plan_label='pro')
        snap.update(source='codex_app_server', observed_at=now.isoformat(), freshness='fresh', constraints=[
            {'id': f'codex:{name}', 'label': label, 'used_ratio': ratio, 'applies_to_request_kinds': ['text'],
             'window_seconds': hours * 3600, 'freshness': 'fresh', 'cooldown_until': None,
             'resets_at': None if state == 'exhausted' and used == 1 else (now + timedelta(hours=hours)).isoformat()}
            for name, label, hours in [('primary', 'Session', 5), ('secondary', 'Weekly', 168)]
        ], availability={'state': state, 'resets_at': None, 'model_scoped_exhaustions': [],
                         'blocking_constraints': [block_id] if state == 'exhausted' else []})
    if used == 1:
        refresh['snapshots'][0]['constraints'][1]['used_ratio'] = 0.1
    status['availability_scope'] = {'basis': 'quota_block', 'model': None, 'requestKind': 'text'}
    credits = {'credit': CREDIT | {'enabled': True, 'eligible': True, 'reason': None}, 'patches': [], 'unsupported': False}
    if used < 1:  # A denial with no full window is not permission to use a positive balance.
        credits['credit'].update(eligible=False, reason='credits_unavailable')
    bind_credit_routes(page, credits)
    # Unlike a rich passive read, the real exact-account refresh carries no scope echo.
    page.route('**/api/claudexor/quota/refresh', lambda route: route.fulfill(json=refresh))
    page.set_viewport_size({'width': 390, 'height': 920})
    page.add_init_script("localStorage.setItem('ouroboros.theme', 'dark')")
    page.goto(ui['url'] + '/')
    page.locator('.page.active [data-mobile-nav-toggle]:visible').click()
    page.click('[data-nav-page="dashboard"]')
    page.click('[data-dashboard-tab="costs"]')
    door = page.locator('[data-costs-account="accounts/codex"]')
    expect(door).to_contain_text('1 of 2 have room')
    expect(door).not_to_contain_text('next reset')
    door.evaluate("element => element.scrollIntoView({block: 'center', behavior: 'instant'})")
    expect(door).to_be_in_viewport(ratio=1)
    capture(page, f'account-credits-included-{used}-costs')
    door.click()
    assert top_path(page) == 'accounts/codex'
    denied = page.locator('[data-harness="codex"][data-profile="work"]')
    allowed = page.locator('[data-harness="codex"][data-profile="personal"]')
    expect(denied).to_contain_text(f'90% used · {block_label}' if used < 1 else block_label)
    expect(allowed).to_contain_text('25% used')
    expect(allowed).not_to_contain_text('Included text usage denied')
    denied.locator('[data-resources]').click()
    panel = denied.locator('.account-resource-panel')
    expect(panel.locator('[data-credits-state]')).to_have_text('On')
    if used < 1:
        expect(panel).to_contain_text('24.60 credits')
        expect(panel.locator('[data-credits-section]').get_by_text(
            'New requests cannot use credits right now.', exact=True)).to_be_visible()
    expect(panel.get_by_text(block_label, exact=True)).to_be_visible()
    expect(panel.locator('.resource-window').filter(has_text=f'{used:.0%} used')).to_have_count(2 if used < 1 else 1)
    expect(panel.locator('.resource-window[data-spent="true"]')).to_have_count(2 if used < 1 else 1)
    expect(panel.locator('.resource-window').filter(has_text='Renews')).to_have_count(0)
    with page.expect_response('**/api/claudexor/quota/refresh') as result:
        panel.locator('[data-refresh-account]').click()
    assert result.value.request.post_data_json == {'target': {'harness': 'codex', 'profile_id': 'work'}}
    expect(panel.locator('[data-refresh-account]')).to_have_attribute('aria-busy', 'false')
    expect(panel.get_by_text(block_label, exact=True)).to_be_visible()
    expect(panel.locator('.resource-window').filter(has_text='Renews')).to_have_count(0)
    section = panel.locator('[data-credits-section]')
    frame_section(section)
    expect(section.locator('[data-credit-revoke]')).to_be_in_viewport(ratio=1)
    capture(page, f'account-credits-included-{used}-settings')
    assert not credits['patches']


@pytest.mark.parametrize(('width', 'theme'), [(1440, 'light'), (390, 'dark')], ids=['desktop', 'phone'])
def test_agents_default_model_pins_distinguish_undated_text_denial_from_full_window(subscription_ui, width, theme):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    status = ui['fixture']['status']
    now = datetime.now(timezone.utc)
    status['quota'] = [
        {'subject': {'harness': 'codex', 'subject_id': profile, 'credential_route': 'vendor_native'},
         'source': 'codex_app_server', 'observed_at': now.isoformat(), 'freshness': 'fresh',
         'constraints': [{'id': 'codex:primary', 'label': 'Session', 'used_ratio': used,
                          'window_seconds': 18000, 'applies_to_request_kinds': ['text'], 'freshness': 'fresh',
                          'resets_at': reset, 'cooldown_until': None}],
         'availability': {'state': 'exhausted', 'resets_at': None, 'blocking_constraints': [block],
                          'model_scoped_exhaustions': []}}
        for profile, used, reset, block in (
            ('personal', 0.90, (now + timedelta(hours=2)).isoformat(), 'codex:ordinary_usage_denied'),
            ('work', 1, None, 'codex:primary'),
        )
    ]
    # Agents uses the shared status read with no model selector, not a per-agent quota request.
    status['availability_scope'] = {'basis': 'quota_block', 'model': None, 'requestKind': 'text'}
    codex = next(row for row in status['harnesses'] if row['id'] == 'codex')
    codex['models'] = [{'id': 'gpt-test', 'credential_profile_id': pin} for pin in ('personal', 'work')]
    ui['settings']['OUROBOROS_SUBAGENTS'] = {'enabled': True, 'items': [
        {'subagent_id': name, 'recommended_use': use, 'review_eligible': profile == 'work',
         'route': {'kind': 'agent_session', 'target_id': target, 'credential_profile_id': profile}}
        for name, use, target, profile in (
            ('personal-default', 'Personal account for draft edits.', 'codex', 'personal'),
            ('work-default', 'Work account for code review.', 'codex', 'work'),
            ('personal-model', 'Personal account with a selected model.', 'codex=gpt-test', 'personal'),
        )
    ]}
    page.set_viewport_size({'width': width, 'height': 920})
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.goto(ui['url'] + '/#settings')
    agents = open_settings(page, 'agents')
    page.locator('#page-settings [data-settings-page="agents"][data-settings-arrive]').wait_for(state='detached')
    for name, label in (('personal-default', 'Unavailable'), ('work-default', 'Limit reached')):
        chip = agents.locator(f'[data-entry-id="{name}"] .agent-chip[data-tone="warn"]')
        expect(chip).to_have_text(label)
        expect(chip).to_be_in_viewport(ratio=1)
    expect(agents.locator('[data-entry-id="personal-model"]')).to_be_visible()
    expect(agents.locator('[data-entry-id="personal-model"] .agent-chip[data-tone="warn"]')).to_have_count(0)
    capture(page, f'account-credits-agents-{width}-{theme}')

    # A generic unavailable chip alone could be a failed account lookup, not the typed quota denial.
    detail = open_entry(page, 'personal-default').locator('[data-subagent-status][data-tone="warn"]')
    expect(detail).to_have_text('codex · pinned account personal: Included text usage denied')
    open_settings(page, 'agents')
    detail = open_entry(page, 'personal-model').locator('[data-subagent-status][data-tone="neutral"]')
    expect(detail).to_have_text('codex · pinned account ready; quota availability not proven')


@pytest.mark.parametrize('payer_trigger', ['passive-clear', 'restart-with-same-balance'])
def test_open_credits_follows_passive_depletion_and_payer_changes(subscription_ui, payer_trigger):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    initial = add_work_account(ui)
    status = ui['fixture']['status']
    credit = CREDIT | {'enabled': True, 'eligible': True, 'reason': None}
    state = {'credit': credit, 'patches': [], 'unsupported': False}
    bind_credit_routes(page, state)
    width, theme = (390, 'dark') if payer_trigger == 'passive-clear' else (1440, 'light')
    page.set_viewport_size({'width': width, 'height': 920})
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', {json.dumps(theme)})")
    page.goto(ui['url'] + '/#settings')
    page.get_by_role('searchbox', name='Search settings').fill('Turn off credits')
    page.locator('[data-settings-result="door:codex-credits"]').click()
    assert top_path(page) == 'accounts/codex'
    expect(page.locator('.account-resource-panel')).to_have_count(0)  # search has no exact payer target
    row = page.locator('[data-harness="codex"][data-profile="work"]')
    expect(row).to_be_visible()
    row.locator('[data-resources]').click()
    panel = row.locator('.account-resource-panel')
    section = panel.locator('[data-credits-section]')
    label = section.locator('[data-credits-state]')
    balance = panel.locator('[data-resource-reading="facet:balances"]')
    revoke = section.locator('[data-credit-revoke]')
    expect(label).to_have_text('On')
    assert state['reads'] == [credit['revision']]

    def observe():
        # The tick's own reader, not Refresh, a provider call, or a second fixture renderer.
        page.evaluate("""async () => {
            const { claudexorStatus } = await import('/static/modules/claudexor_status_store.js');
            await claudexorStatus.observe({afterCurrent: true});
        }""")

    observed = copy.deepcopy(initial['resources'][0])
    depleted = copy.deepcopy(observed)
    depleted['balances']['freshness'] = 'stale'  # both dates, source, amount and last_error stay identical
    status['resources'] = [depleted]
    credit.update(eligible=False, reason='credits_unavailable')
    state['hold_reads'] = True
    with page.expect_request(is_credit_read) as credit_request:
        observe()
    expect(label).to_have_text('Previous permission')
    expect(panel).to_contain_text('24.60 credits')
    expect(balance).to_contain_text('Last known')
    expect(balance).not_to_contain_text('Last check failed')
    fulfill_credit_read(page, state, credit_request.value)
    expect(label).to_have_text('On')  # permission can stand without a spendable balance
    expect(section.get_by_text('New requests cannot use credits right now.', exact=True)).to_be_visible()
    status['resources'] = [observed]  # a later passive poll can replay the same measurement
    observe()
    expect(balance).to_contain_text('Last known')
    assert len(state['reads']) == 2
    status['resources'] = [depleted]
    frame_section(section)
    expect(revoke).to_be_in_viewport(ratio=1)
    capture(page, 'account-credits-passive-depletion' if width == 390 else 'account-credits-restart-depletion')

    # A different client clears the payer facts, or an explicit restart leaves the same stale balance.
    # Both make the old grant revoke-only while a passive settings reread settles.
    panel.get_by_text('Source details', exact=True).click()
    state['hold_reads'] = True
    credit.update(payerLabel='Previous payer (…938472)', reason='payer_unconfirmed')
    if payer_trigger == 'passive-clear':
        revoke.focus()
        unknown = copy.deepcopy(depleted)
        checked = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
        for name in ('balances', 'spending', 'resets'):
            unknown[name].update(value=None, freshness='unknown', observed_at=checked, last_attempt_at=checked,
                                 last_error='payer_unconfirmed')
        status['resources'] = [unknown]
        with page.expect_request(is_credit_read) as credit_request:
            observe()
    else:
        restart_pending = []
        runs = {'status': 'known', 'total': 0, 'ouroboros': 0, 'other': 0}

        def restart(route):
            if route.request.method == 'GET':
                route.fulfill(json={'token': 'restart-preview', 'engine': {'state': 'serving'}, 'runs': runs})
            else:
                restart_pending.append(route)

        page.route('**/api/claudexor/restart', restart)
        page.locator('#btn-claudexor-restart').click()
        with page.expect_request(
            lambda req: req.url.endswith('/api/claudexor/restart') and req.method == 'POST'
        ) as restart_request:
            page.locator('[role="dialog"]:not(#place-window):visible').locator('[data-confirm-ok]').click()
        expect(label).to_have_text('Previous permission')
        assert len(state['reads']) == 2
        restart_route = held_route(page, lambda: restart_pending, restart_request.value)
        restart_pending.remove(restart_route)
        with page.expect_request(is_credit_read) as credit_request:
            restart_route.fulfill(json={'restart': {'stop': 'stopped', 'serving': True, 'runs': runs}, 'status': status})
    expect(label).to_have_text('Previous permission')
    expect(section.locator('[data-credit-allow]')).to_have_count(0)
    expect(revoke).to_have_attribute('aria-disabled', 'false')
    observe()
    fulfill_credit_read(page, state, credit_request.value)
    expect(section).to_contain_text(credit['payerLabel'])
    if payer_trigger == 'passive-clear':
        expect(panel).not_to_contain_text('24.60 credits')
        expect(balance).to_contain_text('Balance: payer not confirmed')
        expect(revoke).to_be_focused()
    else:
        expect(panel).to_contain_text('24.60 credits')
        expect(balance).to_contain_text('Last known')
    expect(panel.locator('.resource-provenance[open]')).to_have_count(1)
    assert len(state['reads']) == 3
    frame_section(section)
    capture(page, f'account-credits-{payer_trigger}-previous-payer')

    state['patch_error'] = 403
    revoke.click()
    expect(section.get_by_role('status')).to_contain_text('Change not allowed')
    expect(label).to_have_text('Previous permission')
    frame_section(section)
    capture(page, f'account-credits-{payer_trigger}-revoke-refused-section')
    frame_section(section.get_by_role('status'))
    capture(page, f'account-credits-{payer_trigger}-revoke-refused')
    del state['patch_error']
    revoke.click()
    expect(label).to_have_text('Off')
    request = {key: CREDIT[key] for key in ('harnessId', 'profileId', 'payerId', 'revision')} | {'enabled': False}
    assert state['patches'] == [request, request]  # two deliberate presses, never a retry by the client


def test_open_credit_settings_recheck_on_return_and_on_same_payer_quota_change(subscription_ui, record_property):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    browser = page.context.browser
    if browser is not None:
        record_property('browser_engine', browser.browser_type.name)
    status = ui['fixture']['status']
    account = add_work_account(ui)
    quota = account['snapshots'][0]
    quota['constraints'][0].update(used_ratio=0.9, freshness='fresh')
    renews_at = quota['constraints'][0]['resets_at']
    quota['availability'] = {'state': 'available', 'resets_at': None, 'blocking_constraints': []}
    account['resources'][0]['diagnostics']['value'] = []  # No exhaustion diagnostic in this scenario.
    status['availability_scope'] = {'basis': 'quota_block', 'model': None, 'requestKind': 'text'}
    state = {'credit': CREDIT.copy(), 'patches': [], 'unsupported': False}
    bind_credit_routes(page, state)
    refreshes = []

    def refresh(route):
        refreshes.append(route.request.method)
        route.abort()

    page.route('**/api/claudexor/quota/refresh', refresh)
    page.set_viewport_size({'width': 390, 'height': 920})
    page.add_init_script("localStorage.setItem('ouroboros.theme', 'dark')")
    page.goto(ui['url'] + '/#settings')
    open_settings(page, 'accounts/codex')
    row = page.locator('[data-harness="codex"][data-profile="work"]')
    row.locator('[data-resources]').click()
    panel = row.locator('.account-resource-panel')
    section = panel.locator('[data-credits-section]')
    label = section.locator('[data-credits-state]')
    revoke = section.locator('[data-credit-revoke]')
    weekly = panel.locator('.resource-window').filter(has=page.get_by_text('Weekly', exact=True))
    expect(label).to_have_text('Off')
    expect(section.locator('[data-credit-allow]')).to_have_count(1)
    frame_section(section)
    capture(page, 'account-credits-390-dark-return-before-change')

    def expect_included_window_available():
        expect(weekly.locator('dd')).to_have_text('90% used')
        expect(weekly).to_have_attribute('data-spent', 'false')
        expect(row).not_to_contain_text('Limit reached')
        expect(row).not_to_contain_text('Included text usage denied')

    def observe_quota():
        page.evaluate("""async () => {
            const { claudexorStatus } = await import('/static/modules/claudexor_status_store.js');
            await claudexorStatus.observe({afterCurrent: true});
        }""")

    def set_hidden(hidden):
        page.evaluate("""hidden => {
            Object.defineProperty(document, 'hidden', {configurable: true, get: () => hidden});
            document.dispatchEvent(new Event('visibilitychange'));
        }""", hidden)

    # Another tab changes consent with no change to the account or quota snapshot.
    set_hidden(True)
    state['credit'].update(enabled=True, revision='rev-other-tab', reason='included_usage_remaining')
    state['hold_reads'] = True
    with page.expect_request(is_credit_read) as credit_request:
        set_hidden(False)
    expect(section.get_by_text('Checking credit settings…', exact=True)).to_be_visible()
    expect(section.locator('[data-credit-allow]')).to_have_count(0)
    frame_section(section)
    capture(page, 'account-credits-390-dark-return-checking-before-answer')
    fulfill_credit_read(page, state, credit_request.value)
    expect(label).to_have_text('On')
    expect(section).to_contain_text('Included usage is still available.')
    expect(panel).not_to_contain_text('Included usage exhausted')
    expect_included_window_available()
    expect(revoke).to_have_attribute('aria-disabled', 'false')
    frame_section(section)
    capture(page, 'account-credits-390-dark-return-included-remaining')
    revoke.focus()

    # A passive quota observation changes, but payer, credit balance and consent stay the same.
    quota['observed_at'] = (datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat()
    quota['constraints'][0].update(used_ratio=1, resets_at=None)
    quota['availability'].update(state='exhausted', blocking_constraints=[quota['constraints'][0]['id']])
    state['credit'].update(eligible=True, reason=None)
    state['hold_reads'] = True
    with page.expect_request(is_credit_read) as credit_request:
        observe_quota()
    expect(panel.get_by_text('Limit reached', exact=True)).to_be_visible()
    expect(weekly.locator('dd')).to_have_text('100% used')
    expect(weekly).to_have_attribute('data-spent', 'true')
    expect(label).to_have_text('Previous permission')
    expect(section).not_to_contain_text('Included usage is still available.')
    expect(revoke).to_have_attribute('aria-disabled', 'false')
    passive_read(page)  # unchanged status does not queue a second credit read
    fulfill_credit_read(page, state, credit_request.value)
    expect(label).to_have_text('On')
    expect(section).not_to_contain_text('Included usage is still available.')
    expect(revoke).to_be_focused()
    assert state['reads'] == [CREDIT['revision'], 'rev-other-tab', 'rev-other-tab']

    # A newer passive observation restores included usage. The quota window must recover even before the
    # credit GET answers; the payer and saved grant are unchanged, but credits are no longer eligible.
    quota['observed_at'] = (datetime.fromisoformat(quota['observed_at']) + timedelta(seconds=1)).isoformat()
    quota['constraints'][0].update(used_ratio=0.9, resets_at=renews_at)
    quota['availability'].update(state='available', blocking_constraints=[])
    state['credit'].update(eligible=False, reason='included_usage_remaining')
    state['hold_reads'] = True
    with page.expect_request(is_credit_read) as credit_request:
        observe_quota()
    expect(label).to_have_text('Previous permission')
    expect_included_window_available()
    fulfill_credit_read(page, state, credit_request.value)
    expect(label).to_have_text('On')
    expect(section).to_contain_text(CREDIT['payerLabel'])
    expect(section).to_contain_text('Included usage is still available.')
    expect_included_window_available()
    assert state['reads'] == [CREDIT['revision'], 'rev-other-tab', 'rev-other-tab', 'rev-other-tab']
    assert not refreshes and not state['patches']


@pytest.mark.parametrize('direction', ['turned-on', 'turned-off'])
def test_visible_window_rereads_consent_when_it_regains_focus(subscription_ui, direction):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    initial = add_work_account(ui)
    granted = {'enabled': True, 'eligible': True, 'reason': None}
    # The app receives a provider-side change to payer B while a visible window still has A's GET pending.
    other = CREDIT_B | (granted if direction == 'turned-on' else {})
    shown = CREDIT | (granted if direction == 'turned-off' else {})
    state = {'credit': shown.copy(), 'patches': [], 'unsupported': False}
    bind_credit_routes(page, state)
    refreshes = []
    page.route('**/api/claudexor/quota/refresh', lambda route: refreshes.append(route) or route.abort())
    page.set_viewport_size({'width': 390, 'height': 920})
    page.add_init_script("localStorage.setItem('ouroboros.theme', 'dark')")
    page.goto(ui['url'] + '/#settings')
    open_settings(page, 'accounts/codex')
    row = page.locator('[data-harness="codex"][data-profile="work"]')
    row.locator('[data-resources]').click()
    panel = row.locator('.account-resource-panel')
    section = panel.locator('[data-credits-section]')
    label = section.locator('[data-credits-state]')
    revoke = section.locator('[data-credit-revoke]')
    expect(label).to_have_text('On' if direction == 'turned-off' else 'Off')
    frame_section(section)
    capture(page, f'account-credits-390-dark-focus-{direction}-before')
    reads = len(state['reads'])
    state['hold_reads'] = True
    assert page.evaluate('!document.hidden')
    with page.expect_request(is_credit_read) as old_request:
        page.evaluate("window.dispatchEvent(new Event('focus'))")
    old = held_route(page, lambda: state.get('pending_reads', ()), old_request.value, 'GET')
    expect(section.locator('[data-credit-allow]')).to_have_count(0)  # the old payer cannot be allowed from a stale form
    if direction == 'turned-off':
        expect(label).to_have_text('Previous permission')  # stale consent keeps its revocation
        expect(revoke).to_have_attribute('aria-disabled', 'false')
    else:
        expect(section.get_by_text('Checking credit settings…', exact=True)).to_be_visible()
    frame_section(section)
    capture(page, f'account-credits-390-dark-focus-{direction}-checking')
    page.evaluate("""async () => {
        for (let repeat = 0; repeat < 2; repeat++) {
            window.dispatchEvent(new Event('focus'));
            await Promise.resolve();
        }
    }""")
    replaced = copy.deepcopy(initial['resources'][0])
    replaced['balances'].update(observed_at=(datetime.now(timezone.utc) + timedelta(seconds=1)).isoformat())
    replaced['balances']['value'][0]['amount'] = '25.70'
    ui['fixture']['status']['resources'] = [replaced]
    state['credit'] = other
    with page.expect_request(is_credit_read) as latest_request:
        passive_read(page)
    expect(panel).to_contain_text('25.70 credits')
    latest = held_route(page, lambda: state.get('pending_reads', ()), latest_request.value, 'GET')
    pending = state.pop('pending_reads')
    assert len(pending) == 2
    state['hold_reads'] = False
    latest.fulfill(json={'client': 'ouroboros-example', 'accounts': [other]})
    expect(label).to_have_text('On' if direction == 'turned-on' else 'Off')
    expect(section).to_contain_text(other['payerLabel'])
    # Releasing the older response last must not bring back the old payer or change the current buttons.
    with page.expect_response(lambda res: res.request == old.request):
        old.fulfill(json={'client': 'ouroboros-example', 'accounts': [shown]})
    paint = '() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))'
    page.evaluate(paint)
    expect(section).not_to_contain_text(CREDIT['payerLabel'])
    expect(section.locator('[data-credit-revoke]')).to_have_count(1 if direction == 'turned-on' else 0)
    expect(section.locator('[data-credit-allow]')).to_have_count(0 if direction == 'turned-on' else 1)
    frame_section(section)
    capture(page, f'account-credits-390-dark-focus-{direction}-after')

    row.locator('[data-resources]').click()  # closed: a return reads nothing
    page.evaluate("window.dispatchEvent(new Event('focus'))")
    page.evaluate(paint)
    assert state['reads'][reads:] == [shown['revision'], other['revision']]
    assert not refreshes and not state['patches']


@pytest.mark.parametrize('write_answer', ['confirmed', 'lost'], ids=['confirmed-save', 'lost-response'])
def test_visible_windows_recheck_after_a_write_on_the_same_payer(subscription_ui, write_answer):
    from playwright.sync_api import expect

    ui, observer = subscription_ui, subscription_ui['page']
    add_work_account(ui)
    writer = ui['new_page'](context=observer.context)
    frame = f'account-credits-390-dark-two-windows-{write_answer}'
    credit, patches = CREDIT.copy(), []
    listening = {'credit': credit, 'patches': patches, 'unsupported': False}
    saving = {'credit': credit, 'patches': patches, 'unsupported': False}
    for page, state in ((observer, listening), (writer, saving)):
        bind_credit_routes(page, state)
        # Both Settings pages participate as visible windows, even in a headless engine that hides background tabs.
        # Native window return cannot explain either read; keep ordinary focus on controls and the deliberate
        # synthetic focus event below, which sets up the older pending GET only.
        page.set_viewport_size({'width': 390, 'height': 920})
        page.add_init_script("""localStorage.setItem('ouroboros.theme', 'dark');
            Object.defineProperties(document, {
                hidden: {get: () => false}, visibilityState: {get: () => 'visible'},
            });
            window.addEventListener('focus', event => {
                if (event.isTrusted && event.target === window) event.stopImmediatePropagation();
            }, true);
            document.addEventListener('visibilitychange', event => {
                if (event.isTrusted) event.stopImmediatePropagation();
            }, true);""")

    def open_credits(page):
        page.goto(ui['url'] + '/#settings')
        open_settings(page, 'accounts/codex')
        row = page.locator('[data-harness="codex"][data-profile="work"]')
        row.locator('[data-resources]').click()
        section = row.locator('[data-credits-section]')
        expect(section.locator('[data-credits-state]')).to_have_text('Off')
        expect(section).to_be_visible()
        assert page.evaluate("!document.hidden && document.visibilityState === 'visible'")
        return section

    watch = open_credits(observer)
    edit = open_credits(writer)
    initial_rev = CREDIT['revision']
    assert listening['reads'] == saving['reads'] == [initial_rev]
    frame_section(watch)
    capture(observer, f'{frame}-before')
    listening['hold_reads'] = True
    # The engine saved the first write; its answer was lost, so the writer's own read is the first proof of it.
    saving['lose_answer'] = write_answer == 'lost'
    # A pre-write read has already asked for A's Off revision; the save must fence it, not join it.
    with observer.expect_request(is_credit_read) as old_request:
        observer.evaluate("window.dispatchEvent(new Event('focus'))")
    old = held_route(observer, lambda: listening.get('pending_reads', ()), old_request.value, 'GET')
    expect(watch.get_by_text('Checking credit settings…', exact=True)).to_be_visible()
    edit.locator('[data-credit-allow]').click()
    dialog = writer.locator('[role="dialog"]:not(#place-window):visible')
    expect(dialog).to_contain_text(CREDIT['payerLabel'])
    with observer.expect_request(is_credit_read) as latest_request:
        dialog.locator('[data-confirm-ok]').click()
    expect(edit.locator('[data-credits-state]')).to_have_text('On')
    expect(watch.locator('[data-credit-allow]')).to_have_count(0)
    if write_answer == 'lost':
        expect(edit.locator('.resource-message')).to_contain_text('Change not confirmed')
        expect(writer.get_by_role('status').filter(has_text='Credit permission saved')).to_have_count(0)
        frame_section(edit)
        capture(writer, f'{frame}-unconfirmed')
    else:
        expect(edit.locator('.resource-message')).to_have_count(0)
        expect(writer.get_by_role('status').filter(has_text='Credit permission saved')).to_be_visible()
    latest = held_route(observer, lambda: listening.get('pending_reads', ()), latest_request.value, 'GET')
    pending = listening.pop('pending_reads')
    assert len(pending) == 2
    listening['hold_reads'] = False
    latest.fulfill(json={'client': 'ouroboros-example', 'accounts': [credit]})
    expect(watch.locator('[data-credit-revoke]')).to_be_visible()
    with observer.expect_response(lambda res: res.request == old.request) as stale_answer:
        old.fulfill(json={'client': 'ouroboros-example', 'accounts': [CREDIT]})
    stale_answer.value.finished()
    observer.evaluate('() => Promise.resolve()')
    expect(watch.locator('[data-credits-state]')).to_have_text('On')
    expect(watch).to_contain_text(CREDIT['payerLabel'])
    expect(watch.locator('[data-credit-allow]')).to_have_count(0)
    granted_rev = credit['revision']  # capture the On revision before the fixture's next in-place mutation
    assert granted_rev == 'rev-1'
    assert listening['reads'] == [initial_rev, initial_rev, granted_rev]
    allow = {key: CREDIT[key] for key in ('harnessId', 'profileId', 'payerId', 'revision')} | {'enabled': True}
    assert patches == [allow]
    writer_reads = [initial_rev, granted_rev] if write_answer == 'lost' else [initial_rev]
    assert saving['reads'] == writer_reads
    frame_section(watch)
    capture(observer, f'{frame}-after')
    # The watching window holds the current permission: turning it off there is a second deliberate write,
    # and the window that first allowed credits learns of it without its own return.
    saving['hold_reads'] = True
    with writer.expect_request(is_credit_read) as revoke_read:
        watch.locator('[data-credit-revoke]').click()
    expect(watch.locator('[data-credits-state]')).to_have_text('Off')
    fulfill_credit_read(writer, saving, revoke_read.value)
    expect(edit.locator('[data-credits-state]')).to_have_text('Off')
    if write_answer == 'lost':
        expect(edit.locator('.resource-message')).to_contain_text('Change not confirmed')
    frame_section(watch)
    capture(observer, f'{frame}-revoked')
    frame_section(edit)
    capture(writer, f'{frame}-revoked-other-window')
    assert patches == [allow, allow | {'revision': granted_rev, 'enabled': False}]
    assert credit['revision'] == 'rev-2'
    assert listening['reads'] == [initial_rev, initial_rev, granted_rev]
    assert saving['reads'] == [*writer_reads, 'rev-2']


def is_credit_write(request):
    return request.method == 'PATCH' and request.url.endswith(CREDIT_PATH)


@pytest.mark.parametrize('answer', ['lost', 'unread', 'refused'], ids=['lost-answer', 'unread-answer', 'refused-answer'])
def test_leaving_accounts_page_with_an_unanswered_write_tells_the_open_window_once(subscription_ui, answer):
    from playwright.sync_api import expect

    ui, observer = subscription_ui, subscription_ui['page']
    add_work_account(ui)
    writer = ui['new_page'](context=observer.context)
    frame = f'account-credits-390-dark-page-left-{answer}'
    credit, patches = CREDIT.copy(), []
    listening = {'credit': credit, 'patches': patches, 'unsupported': False}
    saving = {'credit': credit, 'patches': patches, 'unsupported': False}
    for page, state in ((observer, listening), (writer, saving)):
        bind_credit_routes(page, state)
        page.set_viewport_size({'width': 390, 'height': 920})
        # Both Settings pages count as visible windows. A probe on the shared channel counts what other pages told them.
        page.add_init_script("""localStorage.setItem('ouroboros.theme', 'dark');
            Object.defineProperties(document, {
                hidden: {get: () => false}, visibilityState: {get: () => 'visible'},
            });
            window.addEventListener('focus', event => {
                if (event.isTrusted && event.target === window) event.stopImmediatePropagation();
            }, true);
            document.addEventListener('visibilitychange', event => {
                if (event.isTrusted) event.stopImmediatePropagation();
            }, true);
            window.__creditSignals = 0;
            new BroadcastChannel('ouro:account-credits').addEventListener('message', () => { window.__creditSignals += 1; });
        """)

    def open_credits(page):
        page.goto(ui['url'] + '/#settings')
        open_settings(page, 'accounts/codex')
        row = page.locator('[data-harness="codex"][data-profile="work"]')
        row.locator('[data-resources]').click()
        section = row.locator('[data-credits-section]')
        expect(section.locator('[data-credits-state]')).to_have_text('Off')
        expect(section).to_be_visible()
        return section

    watch = open_credits(observer)
    edit = open_credits(writer)
    initial_rev = CREDIT['revision']
    assert listening['reads'] == saving['reads'] == [initial_rev]
    frame_section(watch)
    capture(observer, f'{frame}-before')
    # The open window has asked to read again and not yet been answered when the other page leaves.
    listening['hold_reads'] = True
    with observer.expect_request(is_credit_read) as old_request:
        observer.evaluate("window.dispatchEvent(new Event('focus'))")
    old = held_route(observer, lambda: listening.get('pending_reads', ()), old_request.value, 'GET')
    if answer == 'lost':
        saving['hold_patches'] = True  # the engine saves the write and the page never hears of it
    elif answer == 'unread':
        saving['lose_answer'], saving['hold_reads'] = True, True  # an unreadable answer, then a readback left unfinished
    else:
        saving['patch_error'] = 403
    edit.locator('[data-credit-allow]').click()
    dialog = writer.locator('[role="dialog"]:not(#place-window):visible')
    expect(dialog).to_contain_text(CREDIT['payerLabel'])
    if answer == 'lost':
        with writer.expect_request(is_credit_write) as sent:
            dialog.locator('[data-confirm-ok]').click()
        held_route(writer, lambda: saving.get('pending_patches', ()), sent.value, 'PATCH')
    elif answer == 'unread':
        with writer.expect_request(is_credit_read) as readback:
            dialog.locator('[data-confirm-ok]').click()
        held_route(writer, lambda: saving.get('pending_reads', ()), readback.value, 'GET')
        expect(edit.locator('.resource-message')).to_contain_text('Change not confirmed')
    else:
        with writer.expect_response(lambda response: is_credit_write(response.request) and response.status == 403) as refused:
            dialog.locator('[data-confirm-ok]').click()
        refused.value.finished()
        expect(edit.locator('.resource-message')).to_contain_text('Change not allowed')
    allow = {key: CREDIT[key] for key in ('harnessId', 'profileId', 'payerId', 'revision')} | {'enabled': True}
    assert patches == [allow]
    saved = 'rev-initial' if answer == 'refused' else 'rev-1'
    assert credit['revision'] == saved
    # The owner leaves the Accounts page by the section's own Back. The write's page is gone before it could answer.
    if answer == 'refused':
        go_back(writer)
        old.fulfill(json={'client': 'ouroboros-example', 'accounts': [CREDIT]})
        assert observer.evaluate('window.__creditSignals') == 0
    else:
        with observer.expect_request(is_credit_read) as latest_request:
            go_back(writer)
        assert observer.evaluate('window.__creditSignals') == 1
        latest = held_route(observer, lambda: listening.get('pending_reads', ()), latest_request.value, 'GET')
        assert len(listening.pop('pending_reads')) == 2
        listening['hold_reads'] = False
        latest.fulfill(json={'client': 'ouroboros-example', 'accounts': [credit]})
        expect(watch.locator('[data-credits-state]')).to_have_text('On')
        expect(watch.locator('[data-credit-revoke]')).to_be_visible()
        # The older answer shows the Off revision from before the write; it must not undo the fresh one.
        with observer.expect_response(lambda response: response.request == old_request.value) as stale_answer:
            old.fulfill(json={'client': 'ouroboros-example', 'accounts': [CREDIT]})
        stale_answer.value.finished()
        observer.evaluate('() => Promise.resolve()')
        expect(watch.locator('[data-credits-state]')).to_have_text('On')
        expect(watch).to_contain_text(CREDIT['payerLabel'])
        frame_section(watch)
        capture(observer, f'{frame}-after')
        # Credits are on although no page confirmed that to its owner: the open window can still turn them off.
        watch.locator('[data-credit-revoke]').click()
        expect(watch.locator('[data-credits-state]')).to_have_text('Off')
        assert credit['revision'] == 'rev-2'
        frame_section(watch)
        capture(observer, f'{frame}-revoked')
        assert patches == [allow, allow | {'revision': saved, 'enabled': False}]
    assert listening['reads'] == [initial_rev, initial_rev, *([] if answer == 'refused' else [saved])]
    # Nothing further is read or sent from the page that left, and a refusal changed nothing to tell.
    assert saving['reads'] == [initial_rev, *(['rev-1'] if answer == 'unread' else [])]
    assert len(saving.get('pending_patches', ())) == (1 if answer == 'lost' else 0)
    assert len(saving.get('pending_reads', ())) == (1 if answer == 'unread' else 0)


def test_claude_management_link_survives_an_old_engine(subscription_ui):
    from playwright.sync_api import expect

    ui, page = subscription_ui, subscription_ui['page']
    state = {'credit': CREDIT.copy(), 'patches': [], 'unsupported': True}
    bind_credit_routes(page, state)
    status = ui['fixture']['status']
    status['profiles']['profiles'].append({
        'profile': {'harness_id': 'claude', 'profile_id': 'claude-qa', 'enabled': True, 'display_name': 'Example Claude'},
        'status': {'verification': 'passed', 'verification_source': 'vendor', 'availability': 'available'},
        'identity': {'label': 'Example Claude'},
    })
    page.set_viewport_size({'width': 1440, 'height': 920})
    page.goto(ui['url'] + '/#settings')
    open_settings(page, 'accounts/claude')
    row = page.locator('[data-harness="claude"][data-profile="claude-qa"]')
    with page.expect_response(lambda answer: CREDIT_PATH in answer.url and answer.status == 501):
        row.locator('[data-resources]').click()
    section = row.locator('[data-credits-section]')
    expect(section.locator('[data-credits-provider-link]')).to_have_attribute('href', 'https://claude.ai/settings/usage')
    expect(section.locator('button, [role="switch"]')).to_have_count(0)
    assert not state['patches']
    frame_section(section)
    capture(page, 'account-credits-claude-501')
