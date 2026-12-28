"""Native gestures on the Accounts renderer, with only synthetic transport."""
import copy
from urllib.parse import urlsplit

import pytest

from tests import test_account_resources_browser as accounts
from tests.settings_browser_helpers import SETTLED
from tests.test_account_resources_browser import (
    ObservationTransport, assert_at, center, open_accounts, store_call,
)

# Pytest discovers the two dependent fixtures in this module.
resources_ui = accounts.resources_ui
subscription_ui = accounts.subscription_ui

pytestmark = pytest.mark.ui_browser


def fixture_page(resources_ui):
    page = resources_ui["page"]
    origin = urlsplit(resources_ui["url"]).netloc
    page.route("**/*", lambda r: r.fallback() if urlsplit(r.request.url).netloc == origin else r.abort())
    return page


def begin(page, button, modality, *, hit=None):
    if modality == "space":
        button.focus()
        page.keyboard.down("Space")
        return lambda: page.keyboard.up("Space")
    target = button if hit is None else hit
    target.scroll_into_view_if_needed()
    point = center(target)
    assert_at(target, point)
    page.mouse.move(*point)
    page.mouse.down()

    def release():
        # Wording may change the button width during the read. The original point must
        # still hit the same node, or no native click could diagnose command retargeting.
        assert target.evaluate("(el, [x, y]) => el.contains(document.elementFromPoint(x, y))", point)
        page.mouse.up()

    return release


@pytest.mark.parametrize("modality", ["pointer", "space"])
@pytest.mark.parametrize("changed", [False, True], ids=["same-command", "new-command"])
def test_status_button_gesture_keeps_its_command(resources_ui, modality, changed):
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    status = ui["fixture"]["status"]["profiles"]["profiles"][0]["status"]
    status.update(verification="not_run", availability="unknown")
    transport = ObservationTransport(ui)
    logins = []

    def login(route):
        logins.append(route.request.post_data_json)
        route.fulfill(status=409, json={"code": "fixture_refusal", "error": "Synthetic request only"})

    page.route("**/api/claudexor/login", login)
    page, row = open_accounts(ui, width=1440)
    store_call(page, "s.refresh({afterCurrent: true})")
    button = row.locator("[data-harness-login]")
    expect(button).to_have_text("Check status")
    release = begin(page, button, modality)
    if changed:
        status.update(verification="failed", availability="unavailable")
    ui["fixture"]["status"]["profiles"]["profiles"][0]["profile"]["display_name"] = "Fresh account identity"
    ui["fixture"]["status"]["profiles"]["profiles"][0]["identity"]["label"] = "Fresh account identity"
    store_call(page, "s.observe({afterCurrent: true})")
    expect(button).to_have_text("Sign in" if changed else "Check status")
    expect(row.locator(".harness-account-main strong")).to_have_text("Fresh account identity")
    if modality == "space":
        expect(button).to_be_focused()
    full_before = transport.calls.count("full")
    release()
    if not changed:
        page.wait_for_function("async () => !(await import('/static/modules/claudexor_status_store.js')).claudexorStatus.loading")
    page.evaluate(SETTLED)
    assert not logins, "The held Check status gesture must never start Sign in"
    assert transport.calls.count("full") == full_before + (not changed)
    if changed:
        expect(button).to_be_enabled()
        button.press("Enter")
        expect(page.locator("[data-login-card]")).to_contain_text("Synthetic request only")
        assert [(body["harness"], body["profile_id"]) for body in logins] == [("claude", "claude-default")]


@pytest.mark.parametrize("modality", ["pointer", "space"])
@pytest.mark.parametrize("changed", [False, True], ids=["same-command", "new-command"])
def test_rotation_switch_gesture_keeps_its_command(resources_ui, modality, changed):
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    transport = ObservationTransport(ui)
    page, row = open_accounts(ui, width=1440)
    store_call(page, "s.refresh({afterCurrent: true})")
    button = row.get_by_role("switch")
    expect(button).not_to_be_checked()
    release = begin(page, button, modality, hit=row.locator(".ui-switch"))
    ui["fixture"]["status"]["profiles"]["profiles"][0]["profile"]["enabled"] = changed
    ui["fixture"]["status"]["profiles"]["profiles"][0]["profile"]["display_name"] = "Fresh account identity"
    ui["fixture"]["status"]["profiles"]["profiles"][0]["identity"]["label"] = "Fresh account identity"
    store_call(page, "s.observe({afterCurrent: true})")
    expect(row.locator(".harness-account-main strong")).to_have_text("Fresh account identity")
    expect(button).to_have_attribute("aria-checked", str(changed).lower())
    if modality == "space":
        expect(button).to_be_focused()
    transport.hold.add("patch")
    release()
    page.evaluate(SETTLED)
    if changed:
        assert not transport.pending["patch"], "The held enable gesture must never disable the account"
        expect(button).to_be_checked()  # native checkbox activation must also be cancelled
        if modality == "space":
            expect(button).to_be_focused()
        button.press("Space")  # a deliberate new gesture may now disable it
    assert transport.calls.count("patch") == 1
    _, body, _ = transport.pending["patch"][0]
    assert body["enabled"] is not changed
    assert ui["posts"][-1] == ("/api/claudexor/credential-profiles/claude/claude-default", {"enabled": not changed})
    ui["fixture"]["status"]["profiles"]["profiles"][0]["profile"]["enabled"] = not changed
    transport.release("patch")
    expect(button).to_have_attribute("aria-checked", str(not changed).lower())
    expect(button).to_be_enabled()


@pytest.mark.parametrize("transition", ["named-to-default", "default-to-named", "named-to-named"])
def test_family_add_does_not_retarget_on_release(resources_ui, transition):
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    profiles = ui["fixture"]["status"]["profiles"]["profiles"]
    original = profiles[0]
    profiles[:] = [] if transition == "default-to-named" else [original]
    ObservationTransport(ui)
    logins = []

    def login(route):
        logins.append(route.request.post_data_json)
        route.fulfill(status=409, json={"code": "fixture_refusal", "error": "Synthetic request only"})

    page.route("**/api/claudexor/login", login)
    page.goto(ui["url"] + "/#settings")
    accounts.open_settings(page, "accounts/claude")
    store_call(page, "s.refresh({afterCurrent: true})")
    button = page.locator('[data-family="claude"] [data-family-add]')
    expect(button).to_have_text("Connect" if not profiles else "Add account")
    release = begin(page, button, "space")
    if transition == "named-to-default":
        profiles.clear()
    else:
        original["profile"]["display_name"] = "Fresh account identity"
        original["identity"]["label"] = "Fresh account identity"
        profiles[:] = [original]
    store_call(page, "s.observe({afterCurrent: true})")
    expect(button).to_have_text("Connect" if not profiles else "Add account")
    if profiles:
        expect(page.locator(".harness-account-main strong")).to_have_text("Fresh account identity")
    expect(button).to_be_focused()

    release()
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    page.evaluate(SETTLED)
    if transition != "named-to-named":
        print(f"held gesture {transition}: dialogs={dialog.count()}, login requests={len(logins)}")
        assert not logins, "A held Add must not become Connect"
        expect(dialog).to_have_count(0)
        button.press("Enter")
    if profiles:
        expect(dialog).to_contain_text("Name for the additional")
        expect(dialog).to_have_count(1)
        assert not logins
        dialog.get_by_role("textbox").fill("fixture-account")
        dialog.locator("[data-confirm-ok]").click()
    expect(page.locator("[data-login-card]")).to_contain_text("Synthetic request only")
    assert [(body["harness"], body.get("profile_id", "")) for body in logins] == [
        ("claude", "fixture-account" if profiles else "")
    ]


def test_multi_family_login_mount_follows_the_active_job(resources_ui):
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    profiles = ui["fixture"]["status"]["profiles"]["profiles"]
    profiles.append({"profile": {"harness_id": "codex", "profile_id": "codex-default", "enabled": True},
                     "status": {"verification": "failed", "availability": "unavailable"}})
    login_calls = []
    refuse_cancel = True

    def login(route):
        body = route.request.post_data_json
        family = body["harness"]
        login_calls.append((family, body["profile_id"]))
        route.fulfill(json={"job_id": family, "job": {"harness": family, "state": "waiting_for_input"},
                            "deviceCode": {"flow": "oauth_url_input", "verificationUrl": "https://example.test/login"}})

    def prior(route):
        if route.request.method == "DELETE":
            if refuse_cancel:
                return route.fulfill(status=409, json={"error": "Synthetic release not proven"})
            return route.fulfill(json={"job": {"state": "cancelled", "outcome": {"reason": "owner_cancelled"}}})
        return route.fulfill(json={"job": {"state": "waiting_for_input"}})

    page.route("**/api/claudexor/login", login)
    page.route("**/api/claudexor/login/claude", prior)
    page, row = open_accounts(ui, width=1440)
    # The production provider door scopes to one family. Reuse its actual mounted view and the
    # exported default initializer to exercise the supported all-families renderer.
    expect(row).to_have_count(1)
    page.evaluate("""async () => {
        const {initHarnessAccounts} = await import('/static/modules/harness_accounts.js');
        await initHarnessAccounts({path: 'accounts/claude'});
    }""")
    first = page.locator('[data-family-login="claude"]')
    second = page.locator('[data-family-login="codex"]')
    a = row.locator('[data-harness-login]')
    b = page.locator('[data-profile="codex-default"] [data-harness-login]')
    # Verified sign-in-again is in More, not a permanently visible button.
    row.locator('[data-resources]').click()
    a.click()
    expect(first.locator('[data-login-code-input]')).to_be_visible()
    b.click()
    expect(first).to_contain_text('Could not cancel the active sign-in')
    expect(second.locator('[data-login-card]')).to_have_count(0)
    assert login_calls == [("claude", "claude-default")]
    refuse_cancel = False
    b.click()
    expect(second.locator('[data-login-card]')).to_be_visible()
    expect(first.locator('[data-login-card]')).to_have_count(0)
    assert login_calls == [("claude", "claude-default"), ("codex", "codex-default")]


# Claudexor #793, synthetic: the engine's own fixed sentence for an Antigravity account Google refuses where it runs.
REFUSAL = ("Your current account is not eligible for Antigravity, because it is not currently available in "
           "your location.")
# Google's sentence stands alone on the meta line: no separator after it, and the next fact starts below it.
STANDS_ALONE = """el => { const next = el.nextElementSibling, box = el.getBoundingClientRect();
    return ['none', 'normal'].includes(getComputedStyle(el, '::after').content)
        && (!next || next.getBoundingClientRect().top >= box.bottom - 1); }"""


@pytest.mark.parametrize("modality", ["pointer", "space"])
def test_a_refusal_reaching_an_open_row_keeps_a_held_sign_in_gesture_inert(resources_ui, modality):
    """The row the owner is about to sign in learns at a poll that Google refuses the account where the engine runs:
    Sign in leaves, the keyboard lands on the row's More in place, and the press held through the change starts no
    sign-in and opens nothing. The switch and Remove stay."""
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    status = ui["fixture"]["status"]
    status["harnesses"].append({"id": "agy", "display_name": "Antigravity", "enabled": True, "status": "ok",
                               "models": []})
    agy = {"harness_id": "agy", "profile_id": "abroad", "verification": "failed", "availability": "unavailable"}
    status["profiles"]["profiles"].append({
        "profile": {"harness_id": "agy", "profile_id": "abroad", "display_name": "Abroad", "enabled": True},
        "status": agy, "identity": {"label": "Abroad"}})
    ObservationTransport(ui)
    logins = []

    def login(route):
        logins.append(route.request.post_data_json)
        route.fulfill(status=409, json={"code": "fixture_refusal", "error": "Synthetic request only"})

    page.route("**/api/claudexor/login", login)
    page.set_viewport_size({"width": 1000, "height": 681})
    page.goto(ui["url"] + "/#settings")
    accounts.open_settings(page, "accounts/agy")
    store_call(page, "s.refresh({afterCurrent: true})")
    row = page.locator('.harness-account-row[data-harness="agy"][data-profile="abroad"]')
    sign_in, more = row.locator("[data-harness-login]"), row.locator("[data-resources]")
    expect(sign_in).to_have_text("Sign in")
    if modality == "space":
        sign_in.focus()
        page.keyboard.down("Space")
    else:
        sign_in.scroll_into_view_if_needed()
        point = center(sign_in)
        assert_at(sign_in, point)
        page.mouse.move(*point)
        page.mouse.down()
    stood = more.bounding_box()["y"]
    agy.update(availability="available", verification="failed", verification_source="vendor",
               verification_reason="unsupported_location", detail=REFUSAL, last_verified_at="2026-12-13T08:00:00.000Z")
    store_call(page, "s.observe({afterCurrent: true})")
    expect(row.locator(".harness-account-main .ui-status")).to_have_text("Signed in · Unavailable in this location")
    expect(row.locator(".meta-fact[data-statement]")).to_have_text(agy["detail"])
    assert row.locator(".meta-fact[data-statement]").evaluate(STANDS_ALONE), "a separator trails Google's sentence"
    expect(sign_in).to_have_count(0)
    expect(row.get_by_role("switch")).to_be_checked()
    expect(row.locator("[data-harness-remove]")).to_have_count(1)
    if modality == "space":
        expect(more).to_be_focused()
        page.keyboard.down("Space")  # the held key repeats, now on More
        page.keyboard.up("Space")
    else:
        page.mouse.up()
    page.evaluate(SETTLED)
    # Its sentence grows the row around More, which stays where it stood: the list moves, if anything, never More.
    assert abs(more.bounding_box()["y"] - stood) <= 1, "Handing the keyboard to More must not move it"
    assert not logins, "A press begun on the removed Sign in must never start a sign-in"
    expect(more).to_have_attribute("aria-expanded", "false")
    more.press("Enter")  # a deliberate new press opens it
    expect(more).to_have_attribute("aria-expanded", "true")
    assert not logins
    accounts.capture(page, f"agy-refusal-{modality}")


@pytest.mark.parametrize("start", ["top", "mid-list"])
def test_the_more_that_takes_the_keyboard_stays_put_through_a_refusal_and_its_recovery(resources_ui, start):
    """#793 on a phone, with the keyboard on the open row's Sign in, read from the list's top or from mid-list. Google's
    refusal arrives (a neighbour moves above the row, the sentence above its More), then its recovery, with no owner
    scroll between: each repaint keeps the row's More, which took the keyboard, where it stood on screen."""
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    status = ui["fixture"]["status"]
    status["harnesses"].append({"id": "agy", "display_name": "Antigravity", "enabled": True, "status": "ok",
                               "models": []})

    def account(profile_id, **state):
        status["profiles"]["profiles"].append({
            "profile": {"harness_id": "agy", "profile_id": profile_id, "display_name": profile_id, "enabled": True},
            "status": {"harness_id": "agy", "profile_id": profile_id, "verification_source": "vendor", **state},
            "identity": {"label": profile_id}})
        return status["profiles"]["profiles"][-1]["status"]

    abroad = account("abroad", availability="available", verification="failed")  # no reason yet: it asks to sign in
    account("expired", availability="unavailable", verification="failed")
    if start == "mid-list":
        for number in range(6):
            account(f"home-{number}", availability="available", verification="passed")
    ObservationTransport(ui)
    # Keep mobile single-column width (390px); for top-of-list, omit the >3-account quota card and match
    # open_accounts' 960px phone height so both More and Sign in below it clear the bottom fade at scrollTop == 0.
    page.set_viewport_size({"width": 390, "height": 960 if start == "top" else 844})
    page.goto(ui["url"] + "/#settings")
    accounts.open_settings(page, "accounts/agy")
    store_call(page, "s.refresh({afterCurrent: true})")
    rows = page.locator('.harness-account-row[data-harness="agy"]')
    row = page.locator('.harness-account-row[data-harness="agy"][data-profile="abroad"]')
    more, sign_in = row.locator("[data-resources]"), row.locator("[data-harness-login]")
    expect(rows.first).to_have_attribute("data-profile", "abroad")
    page.locator('[data-settings-page="accounts/agy"][data-settings-arrive]').wait_for(state="detached")
    on_screen = """(el) => {
        const box = el.closest('[data-settings-page]');
        const b = box.getBoundingClientRect(), r = el.getBoundingClientRect();
        return {
            scrollTop: box.scrollTop,
            inView: r.height > 0 && r.top >= Math.max(0, b.top) && r.bottom <= Math.min(innerHeight, b.bottom),
        };
    }"""
    if start == "mid-list":
        # Position More mid-list before clicking so Playwright does not scroll the container during click().
        more.evaluate("""(el) => {
            const box = el.closest('[data-settings-page]');
            box.scrollTop += el.getBoundingClientRect().top - box.getBoundingClientRect().top - 48;
        }""")
    page.evaluate(SETTLED)
    before_click = more.evaluate(on_screen)
    assert (before_click["scrollTop"] > 0) == (start == "mid-list"), (
        f"the list must start from {start}, scrollTop={before_click['scrollTop']}")
    assert before_click["inView"], f"More must be on-screen before click in {start}: {before_click}"
    more.click()
    expect(more).to_have_attribute("aria-expanded", "true")
    page.evaluate(SETTLED)
    after_click = more.evaluate(on_screen)
    assert after_click["inView"], f"More must remain on-screen after click in {start}: {after_click}"
    assert sign_in.evaluate(on_screen)["inView"], f"Sign in must be on-screen before focus in {start}"
    sign_in.focus()
    page.evaluate(SETTLED)
    expect(sign_in).to_be_focused()
    after_focus = sign_in.evaluate(on_screen)
    more_after_focus = more.evaluate(on_screen)
    assert after_focus["inView"] and more_after_focus["inView"], (
        f"More and Sign in must both stay on-screen after focus in {start}: {more_after_focus}, {after_focus}")
    if start == "top":
        assert after_click["scrollTop"] == 0 and after_focus["scrollTop"] == 0, (
            f"top setup must stay at scrollTop == 0 (after click={after_click['scrollTop']}, focus={after_focus['scrollTop']})")
    else:
        assert after_click["scrollTop"] > 0 and abs(after_focus["scrollTop"] - before_click["scrollTop"]) <= 1, (
            f"mid-list setup must stay scrolled without focus jump ({before_click['scrollTop']} -> {after_click['scrollTop']} -> {after_focus['scrollTop']})")
    for change in ("refusal", "recovery"):
        stood = more.bounding_box()["y"]
        if change == "refusal":
            abroad.update(verification_reason="unsupported_location", detail=REFUSAL,
                          last_verified_at="2026-12-13T08:00:00.000Z")
        else:
            abroad.pop("verification_reason")
            abroad.update(verification="passed", detail="Antigravity accepted the account.",
                          last_verified_at="2026-12-13T09:00:00.000Z")
        store_call(page, "s.observe({afterCurrent: true})")
        if change == "refusal":
            expect(row.locator(".meta-fact[data-statement]")).to_have_text(abroad["detail"])
            assert row.locator(".meta-fact[data-statement]").evaluate(STANDS_ALONE), "a separator trails the sentence"
            expect(rows.first).to_have_attribute("data-profile", "expired")  # a neighbour moved above the row
            expect(sign_in).to_have_count(0)
        else:
            expect(row.locator(".meta-fact[data-statement]")).to_have_count(0)
            expect(sign_in).to_have_count(1)
        expect(more).to_be_focused()
        page.evaluate(SETTLED)
        assert abs(more.bounding_box()["y"] - stood) <= 1, f"the {change} moved the More the keyboard is on"
        expect(more).to_have_attribute("aria-expanded", "true")


def test_a_refused_row_keeps_its_translated_words_and_an_empty_ring_until_it_recovers(resources_ui):
    """#793 on a page read in French. A poll brings Google's refusal of an account with a fresh reading of its window:
    rotation does not take it, so its row lights no ring, and its More still shows what was measured. The next poll,
    which changes only a neighbour, keeps the words the overlay translated in that new row and on the family's Add,
    nodes and all; the recovery drops the refusal and lights the ring."""
    from playwright.sync_api import expect

    ui = resources_ui
    page = fixture_page(ui)
    status = ui["fixture"]["status"]
    status["harnesses"].append({"id": "agy", "display_name": "Antigravity", "enabled": True, "status": "ok",
                               "models": []})

    def account(profile_id, **state):
        status["profiles"]["profiles"].append({
            "profile": {"harness_id": "agy", "profile_id": profile_id, "display_name": profile_id, "enabled": True},
            "status": {"harness_id": "agy", "profile_id": profile_id, "verification_source": "vendor", **state},
            "identity": {"label": profile_id}})
        return status["profiles"]["profiles"][-1]["status"]

    home = account("home", availability="available", verification="passed")
    transport = ObservationTransport(ui)
    page.set_viewport_size({"width": 1000, "height": 681})
    page.goto(ui["url"] + "/#settings")
    accounts.open_settings(page, "accounts/agy")
    store_call(page, "s.refresh({afterCurrent: true})")
    add = page.locator('.agent-family-card[data-family="agy"] [data-family-add]')
    expect(add).to_have_text("Add account")
    french = {"Add account": "Ajouter un compte",
              "Signed in · Unavailable in this location": "Connecté · Indisponible dans cette région",
              REFUSAL: "Ce compte n'est pas éligible à Antigravity dans votre région."}
    page.evaluate("""async (words) => {
        const {applyPayload} = await import('/static/modules/i18n.js');
        const entries = Object.fromEntries(Object.entries(words).map(([source, text]) => [source, {text}]));
        applyPayload({language: 'fr', english: false, revision: 1, entries});
    }""", french)
    expect(add).to_have_text(french["Add account"])
    reading = copy.deepcopy(ui["wire"]["quota"]["snapshots"][0])  # fresh and unscoped: a quarter of it used
    reading["subject"].update(harness="agy", subject_id="abroad")
    for constraint, used in zip(reading["constraints"], [0.25, 0.1]):
        constraint["used_ratio"] = used
    status["quota"].append(reading)
    abroad = account("abroad", availability="available", verification="failed",
                     verification_reason="unsupported_location", detail=REFUSAL,
                     last_verified_at="2026-12-13T08:00:00.000Z")
    store_call(page, "s.observe({afterCurrent: true})")
    row = page.locator('.harness-account-row[data-harness="agy"][data-profile="abroad"]')
    badge, statement = row.locator(".harness-account-main .ui-status"), row.locator(".meta-fact[data-statement]")
    lit = row.locator(".harness-account-mark .settings-gauge-lit")
    # The overlay translates text in place, so these nodes last until a read writes them: the new row's words, Add's.
    row.evaluate("""row => { window.__kept = [row.querySelector('.harness-account-main .ui-status'),
        row.querySelector('.meta-fact[data-statement]'),
        document.querySelector('.agent-family-card[data-family="agy"] [data-family-add]').firstChild]; }""")
    expect(badge).to_have_text(french["Signed in · Unavailable in this location"])
    expect(statement).to_have_text(french[REFUSAL])
    expect(row.locator(".harness-account-mark .settings-gauge-rail")).to_have_count(1)
    expect(lit).to_have_count(0)
    neighbour = page.locator('.harness-account-row[data-harness="agy"][data-profile="home"] .meta-fact')
    facts, polls = neighbour.count(), transport.calls.count("passive")
    home["last_verified_at"] = "2026-12-13T09:00:00.000Z"
    store_call(page, "s.observe({afterCurrent: true})")
    page.evaluate(SETTLED)
    assert transport.calls.count("passive") > polls
    expect(neighbour).to_have_count(facts + 1)  # the read was painted: the neighbour's check arrived
    assert page.evaluate("window.__kept.every(node => node.isConnected)"), "a read saying the same rewrote words"
    expect(statement).to_have_text(french[REFUSAL])
    expect(add).to_have_text(french["Add account"])
    row.locator("[data-resources]").click()
    expect(row.locator(".account-resource-panel")).to_contain_text("25% used")
    accounts.capture(page, "agy-refusal-translated")
    abroad.pop("verification_reason")
    abroad.update(verification="passed", detail="Antigravity accepted the account.",
                  last_verified_at="2026-12-13T09:00:00.000Z")
    store_call(page, "s.observe({afterCurrent: true})")
    expect(statement).to_have_count(0)
    expect(badge).to_have_count(0)
    expect(lit).to_have_count(1)
    accounts.capture(page, "agy-recovered-translated")
