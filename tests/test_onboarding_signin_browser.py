"""The sign-in step of setup (docs/DESIGN.md §7) in real engines, over the real modules and CSS: the accounts and their
programs, every way a sign-in goes, and what a failed or a running one says. The sheet around the step has its own
module, test_onboarding_layout_browser.py."""
from __future__ import annotations

import json
import pathlib
from urllib.parse import urlsplit

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests.test_subscription_setup_browser import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]

SETUP_WINDOW = (980, 752)
PHONE = (390, 844)
LOGIN = {"codex": {"flow": "chatgptDeviceCode", "verificationUrl": "https://auth.example/device", "userCode": "ABCD-1234"},
         "claude": {"flow": "oauth_url_input", "verificationUrl": "https://claude.example/oauth/authorize?code=true&state=fixture"}}
WARNING = "Subscription limits still apply. This connection does not enable paid credits or change your provider's spending limits."

FACTS = r"""() => {
  const se = document.scrollingElement;
  const box = (el) => { if (!el || el.closest('[hidden]')) return null; const b = el.getBoundingClientRect();
    if (!b.width || !b.height) return null;
    const hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2);
    return {x: b.left, y: b.top, w: b.width, h: b.height, bottom: b.bottom,
      inView: b.top >= 0 && b.bottom <= innerHeight + 0.5 && b.left >= 0 && b.right <= innerWidth + 0.5,
      uncovered: Boolean(hit && (hit === el || el.contains(hit) || hit.contains(el)))}; };
  const one = (sel) => box(document.querySelector(sel));
  const size = (sel) => getComputedStyle(document.querySelector(sel)).fontSize;
  const rows = [...document.querySelectorAll('[data-agent-family]')].map(box);
  const footer = document.querySelector('.wizard-footer');
  const rail = document.querySelector('.wizard-steps'), current = rail?.querySelector('.wizard-step.active');
  const railBox = rail?.getBoundingClientRect(), currentBox = current?.getBoundingClientRect();
  return {overflow: se.scrollHeight - se.clientHeight, sideways: se.scrollWidth - se.clientWidth, rows,
    columns: new Set(rows.map((row) => row.x)).size, widths: new Set(rows.map((row) => row.w)).size,
    connects: [...document.querySelectorAll('[data-agent-connect]')].map(box),
    next: one('#next-btn'), back: one('#back-btn'), reason: one('.wizard-error'), limits: one('.agent-limits-note'), footer: footer && box(footer),
    reasonInFooter: Boolean(document.querySelector('.wizard-footer .wizard-error')),
    footerVar: parseFloat(getComputedStyle(document.documentElement).getPropertyValue('--wizard-footer-height')),
    padding: parseFloat(getComputedStyle(document.documentElement).scrollPaddingBottom),
    measured: footer ? footer.getBoundingClientRect().height : 0,
    railLabel: rail?.getAttribute('aria-label'), currentMarked: current?.getAttribute('aria-current'),
    currentInRail: Boolean(currentBox && currentBox.left >= railBox.left - 0.5 && currentBox.right <= railBox.right + 0.5),
    badge: Boolean(document.querySelector('.wizard-badge')), nudge: document.body.innerText.includes('Connect Codex to start without'),
    limitsText: document.querySelector('.agent-limits-note')?.textContent.trim(), reasonText: document.querySelector('.wizard-error')?.textContent.trim(),
    sizes: {stepTitle: size('.step-title'), reason: size('.wizard-error'), next: size('#next-btn')}};
}"""


@pytest.fixture(params=["chromium", "webkit"])
def wizard(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


def _serve_login(page, harness):
    """The two sign-in disclosures the shared card renders, for a fictitious account."""
    answer = {"job_id": "fixture-login", "job": {"state": "waiting_for_input", "phase": "awaiting_user", "harness": harness},
              "sequence": 1, "cursor": "fixture", "deviceCode": LOGIN[harness]}
    page.route("**/api/claudexor/login**", lambda route: route.fulfill(json=answer))


STARTER = (pathlib.Path(__file__).resolve().parents[1] / "web/tests/fixtures/skills_v4/onboarding_starter_skills.json").read_text(
    encoding="utf-8")


def _open(ui, size, theme="light", connected=False, profiles=()):
    page = ui["page"]
    if not connected:
        ui["fixture"]["status"]["profiles"]["profiles"] = list(profiles)
    # The Skills step's list, as the gateway answers it (its cards are what the step's layout is about).
    page.route("**/api/onboarding/starter-skills", lambda route: route.fulfill(content_type="application/json", body=STARTER))
    page.set_viewport_size(dict(zip(("width", "height"), size)))
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    page.goto(ui["url"] + "/onboarding")
    page.wait_for_function("() => document.querySelectorAll('[data-agent-family]').length === 4")
    page.wait_for_selector("#quick-start-btn:not([hidden])" if connected else '[data-agent-family="codex"] [data-tone="muted"], [data-agent-family="codex"] .agent-family-status')
    if not connected:
        page.wait_for_function("() => document.querySelector('.wizard-error').textContent.includes('Connect Codex')")
    return page


def _facts(page):
    return page.evaluate(FACTS)


def _assert_way_forward(facts):
    """Back and Continue are in view and nothing lies over them, wherever the page is scrolled."""
    assert facts["next"] and facts["next"]["inView"] and facts["next"]["uncovered"], facts["next"]
    assert facts["back"] and facts["back"]["inView"] and facts["back"]["uncovered"], facts["back"]
    assert facts["sideways"] <= 1, facts["sideways"]


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("connected", [False, True], ids=["blank", "connected"])
def test_an_ordinary_accounts_state_fits_the_setup_window(wizard, connected, theme, tmp_path):
    page = _open(wizard, SETUP_WINDOW, theme, connected)
    facts = _facts(page)
    page.screenshot(path=str(diagnostic_directory(tmp_path / "frames", "fit", publish=True) / f"{'connected' if connected else 'blank'}-{theme}.png"), animations="disabled")
    assert facts["overflow"] == 0, facts
    # Four equal subscriptions in two columns, each with its action, all in view without a scroll.
    assert (len(facts["rows"]), facts["columns"], facts["widths"]) == (4, 2, 1), facts["rows"]
    assert all(row["inView"] and row["uncovered"] for row in facts["rows"] + facts["connects"])
    assert facts["limits"]["inView"] and facts["limitsText"] == WARNING
    _assert_way_forward(facts)
    # What the compact layout dropped is the repetition, never the size of the text or what it says.
    assert (facts["badge"], facts["nudge"]) == (False, False)
    assert (facts["railLabel"], facts["currentMarked"]) == ("Step 1 of 7", "step")
    assert facts["sizes"] == {"stepTitle": "24px", "reason": "12px", "next": facts["sizes"]["next"]}
    assert facts["reasonInFooter"]
    if connected:
        page.locator("#quick-start-btn").wait_for()
        assert "Signed in to Codex" in page.locator("#agents-outcome").inner_text()
    else:
        assert facts["reason"]["inView"] and facts["reasonText"].startswith("Connect Codex, enter an API key")
        assert page.locator("#agents-outcome").is_hidden()


# An old program the engine can update: the Accounts step's one program line (docs/DESIGN.md §7), fictitious values.
OLD_PROGRAM = {"harness": "codex", "selection": {"path": "/opt/vendor/bin/codex", "realPath": "/opt/vendor/bin/codex", "version": "0.50.0",
               "versionOutput": "codex 0.50.0", "overrideEnv": None, "overrideValue": None},
               "newest": {"status": "available", "source": "registry", "version": "0.60.0", "observedAt": "2026-11-20T00:00:00Z"},
               "updateAvailable": "yes", "releaseNotesUrl": None, "operation": None, "observedAt": "2026-11-20T00:00:00Z",
               "actions": {"update": {"available": True, "reason": None, "commands": []}, "install": {"available": True, "reason": None, "commands": []},
                           "exactVersion": {"available": False, "reason": "Not offered"}}}
PROGRAM_LINE = '[data-agent-family="codex"] .harness-model-program'


def _serve_programs(page, asked):
    def answer(route):
        asked.append(route.request.url)
        route.fulfill(json={"observedAt": "2026-11-20T00:00:00Z", "harnesses": [OLD_PROGRAM]})
    page.route("**/api/claudexor/maintenance/harnesses**", answer)


def _in_view(page, selector):
    return page.locator(selector).first.evaluate("""el => { const b = el.getBoundingClientRect(), f = document.querySelector('.wizard-footer').getBoundingClientRect();
        return b.top >= 0 && b.bottom <= f.top + 0.5 && b.left >= 0 && b.right <= innerWidth + 0.5; }""")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_one_update_line_keeps_the_accounts_step_in_the_setup_window(wizard, theme, tmp_path):
    evidence = diagnostic_directory(tmp_path / "frames", "program-line", publish=True)
    asked = []
    _serve_programs(wizard["page"], asked)
    page = _open(wizard, SETUP_WINDOW, theme, connected=True)
    page.wait_for_selector(PROGRAM_LINE)
    page.screenshot(path=str(evidence / f"update-line-{SETUP_WINDOW[0]}x{SETUP_WINDOW[1]}-{theme}.png"), animations="disabled")
    facts = _facts(page)
    assert facts["overflow"] == 0, facts
    assert all(row["inView"] and row["uncovered"] for row in facts["rows"] + facts["connects"])
    _assert_way_forward(facts)
    # One fact, its separator kept off the start of a line (docs/DESIGN.md §7).
    assert page.locator(PROGRAM_LINE).inner_text().split() == ["Program", "0.50.0", "·", "0.60.0", "available", "Update"]
    assert _in_view(page, f"{PROGRAM_LINE} [data-program-action]")
    assert page.locator(".harness-model-program").count() == 1, "only the family with something to act on"
    assert any("checkLatest=true" in url and "harness=codex" in url for url in asked), asked


# A family whose program the running engine lacks (owner's choice A, 26.11.2026): its row says so, and its one press
# installs the program and connects; Antigravity's next step is a name for the account. Fictitious values.
ABSENT_AGY = {**OLD_PROGRAM, "harness": "agy", "selection": dict.fromkeys(OLD_PROGRAM["selection"]),
              "newest": {"status": "not_read", "source": None}, "updateAvailable": "cannot_tell"}


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_a_missing_program_installs_and_connects_from_its_row_in_the_setup_window(wizard, theme, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "missing-program", publish=True)
    page, logins = wizard["page"], []
    page.route("**/api/claudexor/maintenance/harnesses**", lambda route: route.fulfill(
        json={"observedAt": "2026-11-26T00:00:00Z", "harnesses": [ABSENT_AGY, {**ABSENT_AGY, "harness": "opencode"}]}))

    def login(route):
        logins.append(route.request.post_data_json)
        route.fulfill(status=400, json={"error": "Antigravity keeps no default account; add a named one.",
                                        "code": "credential_profile_required", "required_actions": ["add_named_account"]})

    page.route("**/api/claudexor/login**", login)
    page = _open(wizard, SETUP_WINDOW, theme)
    row = page.locator('[data-agent-family="agy"]')
    expect(row.locator(".agent-family-status")).to_have_text("Not installed where Claudexor runs")
    expect(row.locator("[data-agent-connect]")).to_have_text("Install & connect")
    # The engine's other programs: one line under the rows, each its own Install, which installs and promises no sign-in.
    more = page.locator(".agent-other-programs")
    expect(more).to_contain_text("More programs:")
    expect(more.locator('[data-program="opencode"] [data-program-action="install"]')).to_have_text("Install")
    page.screenshot(path=str(evidence / f"row-{theme}.png"), animations="disabled")
    facts = _facts(page)
    assert facts["overflow"] == 0, facts
    assert all(item["inView"] and item["uncovered"] for item in facts["rows"] + facts["connects"])
    _assert_way_forward(facts)
    row.locator("[data-agent-connect]").click()
    expect(page.locator("#agents-login-host [data-profile-name-entry]")).to_be_visible()
    assert logins == [{"harness": "agy", "login_flow": "device_auth"}]
    page.screenshot(path=str(evidence / f"name-{theme}.png"), animations="disabled")


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["setup-window", "phone"])
def test_a_failed_sign_in_and_the_update_offer_share_the_viewport(wizard, size, tmp_path):
    evidence = diagnostic_directory(tmp_path / "frames", "program-line", publish=True)
    page = wizard["page"]
    _serve_programs(page, [])
    failed = {"job_id": "fixture-login", "job": {"state": "failed", "harness": "codex", "outcome": {"reason": "vendor_program_failed"}},
              "sequence": 1, "cursor": "fixture"}
    page.route("**/api/claudexor/login**", lambda route: route.fulfill(json=failed))
    page = _open(wizard, size)
    page.wait_for_selector(PROGRAM_LINE)
    page.click('[data-agent-connect="codex"]')
    page.wait_for_selector("[data-login-verdict]")
    # Scrolled just far enough that the verdict clears the pinned footer (WebKit's own reveal ignores its clearance),
    # again on each frame until the card and the rows have settled: a late reflow can move the verdict after one scroll.
    page.wait_for_function("""() => { const over = document.querySelector('[data-login-verdict]').getBoundingClientRect().bottom
        - document.querySelector('.wizard-footer').getBoundingClientRect().top;
        if (over > 0) window.scrollBy({behavior: 'instant', top: over + 4}); return over <= 0; }""", polling="raf")
    page.screenshot(path=str(evidence / f"failed-sign-in-{size[0]}x{size[1]}.png"), animations="disabled")
    assert _in_view(page, "[data-login-verdict]") and _in_view(page, f"{PROGRAM_LINE} [data-program-action]")
    _assert_way_forward(_facts(page))


# Another Codex sign-in already running in the default store when Connect asks for an account (#5499). The engine refuses
# a second with an untyped 409 and the gateway names the running one beside it (context.active_login); its snapshot is
# the ordinary job read with its device step. Cancel ends just it; the next create is the account asked for. Fictitious.
OPEN_JOB = {"jobId": "setup-fixture-open", "harness": "codex", "action": "login", "transport": "daemon", "profileId": None}
UNCONFIRMED = [{"profile": {"profile_id": "codex-default", "harness_id": "codex", "enabled": True},
                "status": {"verification": "not_run", "availability": "available"}, "identity": {}}]
ASKED_FOR = {"harness": "codex", "login_flow": "device_auth", "profile_id": "codex-default"}


def serve_open_login(page):
    """Every sign-in request of the page as (method, path, body), answered as the gateway would beside that login."""
    asked = []
    new = {**OPEN_JOB, "jobId": "setup-fixture-new", "profileId": "codex-default"}

    def answer(route):
        request = route.request
        path = urlsplit(request.url).path
        asked.append((request.method, path, request.post_data_json if request.method == "POST" else None))
        waiting = {"state": "waiting_for_input", "phase": "awaiting_user"}
        if request.method == "POST" and path == "/api/claudexor/login" and len(creates(asked)) == 1:
            route.fulfill(status=409, json={"error": "another codex login job is active", "code": "internal_error",
                                            "context": {"active_login": {"job_id": OPEN_JOB["jobId"], "profile_id": None,
                                                                         "transport": "daemon", "state": "waiting_for_input"}}})
        elif request.method == "POST":
            route.fulfill(json={"job_id": new["jobId"], "job": {**new, **waiting}, "sequence": 1, "cursor": "fixture",
                                "deviceCode": LOGIN["codex"]})
        elif request.method == "DELETE":
            route.fulfill(json={"job": {**OPEN_JOB, "state": "cancelled", "outcome": {"reason": "cancelled"}}})
        else:
            job = OPEN_JOB if path.endswith(OPEN_JOB["jobId"]) else new
            route.fulfill(json={"job": {**job, **waiting}, "sequence": 1, "cursor": "fixture", "deviceCode": LOGIN["codex"]})
    page.route("**/api/claudexor/login**", answer)
    return asked


def creates(asked):
    return [body for method, path, body in asked if method == "POST" and path == "/api/claudexor/login"]


# What the owner acts on stands whole above the pinned footer.
CLEAR = """(selectors) => { const footer = document.querySelector('.wizard-footer').getBoundingClientRect().top;
    return selectors.every((selector) => { const b = document.querySelector(selector)?.getBoundingClientRect();
        return Boolean(b && b.height) && b.top >= 0 && b.bottom <= footer + 0.5; }); }"""


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["setup-window", "phone"])
def test_a_running_sign_in_is_followed_until_cancelled_and_then_the_account_is_asked_for(wizard, size, tmp_path):
    """#5499: Connect beside another running Codex sign-in shows that one, its steps and Cancel once above the footer;
    a later poll leaves the page where the owner put it and a second press creates nothing. Cancel ends just it, and
    Connect again, shown the same way, starts the account asked for."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "open-sign-in", publish=True)
    page = wizard["page"]
    asked = serve_open_login(page)
    page = _open(wizard, size, profiles=UNCONFIRMED)
    connect = page.locator('[data-agent-connect="codex"][data-agent-profile="codex-default"]')
    connect.click()
    card = page.locator("#agents-login-host [data-login-card]")
    expect(card.locator("[data-login-observed]")).to_be_visible()
    expect(card.locator("h4")).to_contain_text("default store")
    expect(card).to_contain_text(LOGIN["codex"]["userCode"])
    steps = ["#agents-login-host [data-copy-device-code]", "#agents-login-host [data-login-cancel]"]
    page.wait_for_function(CLEAR, arg=steps)
    page.screenshot(path=str(evidence / f"followed-{size[0]}x{size[1]}.png"), animations="disabled")
    page.evaluate("window.scrollTo(0, 0)")
    page.wait_for_function("window.scrollY === 0")
    with page.expect_response(lambda r: r.request.method == "GET" and r.url.endswith(OPEN_JOB["jobId"]), timeout=10_000):
        pass
    page.wait_for_timeout(200)
    assert page.evaluate("window.scrollY") == 0, "shown once: a poll repaints in place"
    connect.click()
    page.wait_for_function(CLEAR, arg=steps)
    assert creates(asked) == [ASKED_FOR], asked
    card.locator("[data-login-cancel]").click()
    expect(card.locator("[data-login-retry]")).to_have_text("Connect again")
    page.wait_for_function(CLEAR, arg=["#agents-login-host [data-login-retry]"])
    page.screenshot(path=str(evidence / f"cancelled-{size[0]}x{size[1]}.png"), animations="disabled")
    with page.expect_request(lambda r: r.method == "POST" and urlsplit(r.url).path == "/api/claudexor/login"):
        card.locator("[data-login-retry]").click()
    assert creates(asked) == [ASKED_FOR, ASKED_FOR], asked
    assert [(method, path) for method, path, _ in asked if method == "DELETE"] == [("DELETE", f"/api/claudexor/login/{OPEN_JOB['jobId']}")]
    _assert_way_forward(_facts(page))


# ChatGPT's two ways (docs/DESIGN.md §7). The desktop app's bridge is a script of the page here, and every sign-in request
# is answered by the page's own route as the gateway would answer it: no engine, no account. Fictitious.
APP_BRIDGE = """window.pywebview = {api: {open_external_url: async (url) => {
    (window.openedLinks ||= []).push(url); return {ok: true}; }}};"""
ORDINARY_PAGE = {"flow": "chatgpt", "verificationUrl": "https://auth.example/authorize", "userCode": ""}
REFUSED = "codex login command failed. If the sign-in page rejected your one-time code, enable \"Allow device code login\"."
OTHER_WAY, LOGIN_HOST = "[data-login-other-way]", "#agents-login-host"


def serve_ways(page, refused=False):
    """The sign-in requests as (method, way or job); `refused`: the first sign-in ends, at its second poll, as one whose code
    ChatGPT did not accept. As at the gateway, the create answers with the bare job, and a poll brings the link or the code."""
    asked, ways, shown = [], {}, set()

    def answer(route):
        request = route.request
        if request.method == "POST":
            job = f"setup-fixture-{len(ways) + 1}"
            ways[job] = request.post_data_json["login_flow"]
            asked.append(("POST", ways[job]))
        else:
            job = urlsplit(request.url).path.rsplit("/", 1)[1]
            if request.method == "DELETE":
                asked.append(("DELETE", job))
        body = {"jobId": job, "harness": "codex", "action": "login", "transport": "daemon", "profileId": None}
        if request.method == "DELETE":
            answered = {"job": {**body, "state": "cancelled", "outcome": {"reason": "cancelled_by_user"}}}
        elif refused and job in shown and job == "setup-fixture-1":
            answered = {"job": {**body, "state": "failed", "phase": "completed", "outcome": {"reason": "command_failed"}, "message": REFUSED}}
        else:
            answered = {"job": {**body, "state": "waiting_for_input", "phase": "awaiting_user"}, "sequence": 1, "cursor": "fixture"}
            if request.method == "GET":
                shown.add(job)
                answered["deviceCode"] = LOGIN["codex"] if ways[job] == "device_auth" else ORDINARY_PAGE
        route.fulfill(json={"job_id": job, **answered})
    page.route("**/api/claudexor/login**", answer)
    return asked


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_the_app_opens_chatgpts_page_without_a_code_and_the_code_is_one_press_away(wizard, theme, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "chatgpt-ways", publish=True)
    page = wizard["page"]
    page.add_init_script(APP_BRIDGE)
    asked = serve_ways(page)
    page = _open(wizard, SETUP_WINDOW, theme)
    page.click('[data-agent-connect="codex"]')
    card = page.locator(f"{LOGIN_HOST} [data-login-card]")
    expect(card.locator("[data-open-signin]")).to_be_visible(timeout=20_000)
    expect(card.locator("[data-device-code]")).to_have_count(0)
    expect(card.locator("[data-login-elsewhere]")).to_have_count(0)
    expect(card.locator(OTHER_WAY)).to_have_text("Sign in with a code")
    page.screenshot(path=str(evidence / f"app-page-{theme}.png"), animations="disabled")
    card.locator("[data-open-signin]").click()
    page.wait_for_function("() => window.openedLinks?.length === 1")
    assert page.evaluate("() => window.openedLinks") == [ORDINARY_PAGE["verificationUrl"]], "the computer's own browser"
    assert len(page.context.pages) == 1
    card.locator(OTHER_WAY).click()
    expect(card.locator("[data-device-code]")).to_have_text(LOGIN["codex"]["userCode"], timeout=20_000)
    expect(card.locator(OTHER_WAY)).to_have_text("Sign in without a code")
    expect(card.locator("[data-login-other-way-where]")).to_have_count(0)
    assert asked == [("POST", "browser_callback"), ("DELETE", "setup-fixture-1"), ("POST", "device_auth")]
    card.locator(OTHER_WAY).scroll_into_view_if_needed()
    page.wait_for_function(CLEAR, arg=[f"{LOGIN_HOST} {OTHER_WAY}"])
    page.screenshot(path=str(evidence / f"app-code-{theme}.png"), animations="disabled")
    _assert_way_forward(_facts(page))


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["setup-window", "phone"])
def test_a_browser_starts_with_the_code_and_a_refused_one_says_why_with_both_ways_on(wizard, size, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "chatgpt-ways", publish=True)
    asked = serve_ways(wizard["page"], refused=True)
    page = _open(wizard, size)
    page.click('[data-agent-connect="codex"]')
    card = page.locator(f"{LOGIN_HOST} [data-login-card]")
    expect(card.locator("[data-device-code]")).to_have_text(LOGIN["codex"]["userCode"], timeout=20_000)
    expect(card.locator("[data-login-other-way-where]")).to_contain_text("only in a browser on the computer where Ouroboros runs")
    page.screenshot(path=str(evidence / f"browser-code-{size[0]}.png"), animations="disabled")
    expect(card.locator("[data-login-verdict]")).to_have_text(
        "Nobody signed in with this code. Some ChatGPT accounts do not allow codes until they are turned on under Security in ChatGPT’s settings.",
        timeout=20_000)
    expect(card.get_by_text(REFUSED)).to_be_hidden()
    card.locator(OTHER_WAY).scroll_into_view_if_needed()
    page.wait_for_function(CLEAR, arg=[f"{LOGIN_HOST} [data-login-retry]", f"{LOGIN_HOST} {OTHER_WAY}"])
    page.screenshot(path=str(evidence / f"refused-{size[0]}.png"), animations="disabled")
    card.locator("[data-login-engine-toggle]").click()
    expect(card.get_by_text(REFUSED)).to_be_visible()
    card.locator("[data-login-retry]").click()
    expect(card.locator("[data-device-code]")).to_be_visible(timeout=20_000)
    card.locator(OTHER_WAY).click()
    note = card.locator("[data-login-elsewhere]")
    expect(note).to_have_text("Open the link on the computer where Ouroboros runs; in Docker this way does not work.", timeout=20_000)
    note.scroll_into_view_if_needed()
    page.screenshot(path=str(evidence / f"browser-page-{size[0]}.png"), animations="disabled")
    assert asked == [("POST", "device_auth"), ("POST", "device_auth"), ("DELETE", "setup-fixture-2"), ("POST", "browser_callback")], (
        "an ended sign-in is not cancelled, a running one is")
    _assert_way_forward(_facts(page))


def test_accounts_that_could_not_be_read_are_said_once_with_try_again(wizard, tmp_path):
    """A failed read says so in the note above the rows, with Try again in reach on a phone too; a first launch, whose engine
    nobody has started, reports no failed check. Fictitious values."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "unread-accounts", publish=True)
    page, status = wizard["page"], wizard["fixture"]["status"]
    answered = dict(status["reads"])
    status["reads"] = dict.fromkeys(answered, "not_read")
    status["daemon"] = {"state": "not_provisioned", "runtime": {"state": "missing"}}
    page = _open(wizard, SETUP_WINDOW)
    note, again = page.locator("#agents-status-note"), page.locator("#agents-retry")
    expect(note).to_contain_text("were not read for this view")
    expect(again).to_be_hidden()
    assert "could not be" not in page.locator("#agents-accounts").inner_text()
    page.screenshot(path=str(evidence / "first-launch.png"), animations="disabled")
    status["daemon"] = {"state": "running", "engine_version": "fixture", "runtime": {"state": "ready"}}
    status["reads"] = {**answered, "accounts": "failed"}
    status["facets"] = {"accounts": {"observed_at": None, "stale": False, "error": "daemon_unreachable"}}
    page.reload()
    expect(note).to_contain_text("could not be read (daemon_unreachable)")
    expect(again).to_be_visible()
    for size in (SETUP_WINDOW, PHONE):
        page.set_viewport_size(dict(zip(("width", "height"), size)))
        page.evaluate("window.scrollTo(0, 0)")
        page.wait_for_function(CLEAR, arg=["#agents-retry"])
        assert page.locator("#agents-accounts").inner_text().count("could not be") == 1
        page.screenshot(path=str(evidence / f"unread-{size[0]}.png"), animations="disabled")
    status["reads"] = answered
    status.pop("facets")
    again.click()
    expect(page.locator('[data-agent-family="codex"] .agent-family-status')).to_have_text("No account connected")
    expect(page.locator("#agents-status-row")).to_be_hidden()


def test_login_steps_copy_codes_without_reporting_private_i18n_keys(wizard, tmp_path):
    from playwright.sync_api import expect

    other, requested = "w" * 63 + "x", "w" * 63 + "y"
    detail = "Fixture-private-engine-detail"
    followed_code, ordinary_code = "FOLLOWED-FIXTURE-CODE", "ORDINARY-FIXTURE-CODE"
    followed = {**OPEN_JOB, "profileId": other, "state": "waiting_for_input", "phase": "awaiting_user"}
    ordinary = {**followed, "jobId": "setup-fixture-own", "profileId": requested}
    creates_seen, show_link = 0, False

    def disclosure(job, code):
        return {"job": job, "deviceCode": {**LOGIN["codex"], "userCode": code}}

    def login(route):
        nonlocal creates_seen
        if route.request.method == "POST":
            creates_seen += 1
            if creates_seen == 1:
                route.fulfill(status=409, json={"code": "internal_error", "error": detail,
                    "context": {"active_login": {"job_id": followed["jobId"], "profile_id": other,
                                                 "transport": "daemon", "state": "waiting_for_input"}}})
            else:
                route.fulfill(json={"job_id": ordinary["jobId"], **disclosure(ordinary, ordinary_code)})
        elif route.request.url.endswith(followed["jobId"]):
            route.fulfill(json=disclosure(followed, followed_code) if show_link else {"job": followed})
        else:
            route.fulfill(json=disclosure(ordinary, ordinary_code))

    wizard["page"].route("**/api/claudexor/login**", login)
    profile = {**UNCONFIRMED[0], "profile": {**UNCONFIRMED[0]["profile"], "profile_id": requested}}
    page = _open(wizard, PHONE, profiles=[profile])
    page.evaluate("""async () => {
        const i18n = await import('/onboarding/static/modules/i18n.js');
        await i18n.bootLanguage();
        window.loginMisses = [];
        i18n.setMissTransport(({ items }) => window.loginMisses.push(...items));
        i18n.applyPayload({ language: 'fr', english: false, revision: 201, entries: {
            'Cancel sign-in': { text: 'Annuler la connexion', provenance: 'owner' },
        } });
        Object.defineProperty(navigator, 'clipboard', { configurable: true,
            value: { writeText: async text => { window.loginCopied = text; } } });
    }""")

    connect = page.locator(f'[data-agent-connect="codex"][data-agent-profile="{requested}"]')
    card = page.locator("#agents-login-host [data-login-card]")
    connect.click()
    expect(card.locator("h4")).to_contain_text(other)
    expect(card.locator("[data-login-observed]")).to_contain_text(requested)
    expect(card.locator("[data-login-cancel]")).to_have_text("Annuler la connexion")
    for selector, name in [("h4", other), ("[data-login-observed]", requested)]:
        assert card.locator(selector).evaluate("""(el, name) => {
            const walker = document.createTreeWalker(el, NodeFilter.SHOW_TEXT);
            let node;
            while ((node = walker.nextNode()) && !node.data.includes(name)) {}
            if (!node) return false;
            const start = node.data.indexOf(name), range = document.createRange();
            range.setStart(node, start); range.setEnd(node, start + name.length);
            const rects = [...range.getClientRects()], box = el.getBoundingClientRect();
            return rects.length > 1 && rects.every(r => r.left >= box.left - 1 && r.right <= box.right + 1
                && r.left >= -1 && r.right <= innerWidth + 1);
        }""", name), f"{selector} must wrap the exact profile within the card"
    summary = card.locator("[data-login-engine-toggle]")
    summary.click()
    summary.focus()
    expect(card.get_by_text(detail, exact=True)).to_be_visible()
    show_link = True
    expect(card.locator("[data-device-code]")).to_have_text(followed_code, timeout=7000)
    expect(summary).to_be_focused()
    expect(card.get_by_text(detail, exact=True)).to_be_visible()
    evidence = diagnostic_directory(tmp_path / "frames", "open-sign-in", publish=True)
    page.screenshot(path=str(evidence / "followed-long-names.png"), animations="disabled")
    # A wizard repaint can replace the host, not just the card inside it. The next job poll mounts into the new host.
    page.locator("#agents-login-host").evaluate("host => host.replaceWith(host.cloneNode(false))")
    expect(card.get_by_text(detail, exact=True)).to_be_visible(timeout=7000)
    card.locator("[data-copy-device-code]").click()
    page.wait_for_function("code => window.loginCopied === code", arg=followed_code)
    card.locator("[data-login-dismiss]").click()
    expect(card).to_have_count(0)
    connect.click()
    expect(card.locator("h4")).to_contain_text(requested)
    expect(card.locator("[data-login-engine-toggle]")).to_have_count(0)
    expect(card.locator("[data-device-code]")).to_have_text(ordinary_code)
    card.locator("[data-copy-device-code]").click()
    page.wait_for_function("code => window.loginCopied === code", arg=ordinary_code)

    misses = page.evaluate("""async () => {
        const i18n = await import('/onboarding/static/modules/i18n.js');
        i18n.translateNow(document.querySelector('#agents-login-host'));
        while (i18n.pendingMisses().length) await i18n.flushMisses();
        return window.loginMisses;
    }""")
    assert any(item["key"] == "Open sign-in link" for item in misses), "the overlay collected real chrome"
    for private_value in (other, requested, detail, followed_code, ordinary_code):
        assert private_value not in json.dumps(misses)


def test_a_stopped_engine_is_asked_nothing_until_the_owner_starts_it_to_list_programs(wizard, tmp_path):
    """Claudexor installed and idle: the rows keep Connect, one line says what Connect does for a missing program, and
    its press says before it is pressed that it starts the agent daemon; a refused start leaves it. Fictitious values."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "program-line", publish=True)
    page, asked, woke = wizard["page"], [], []
    status = wizard["fixture"]["status"]
    # The engine nobody has woken, as the backend answers it: `stale` AND every facet `not_read` — `daemonAnswered`
    # counts one `ok` facet as an answering engine, so the reads the fixture ships for a running daemon would draw the
    # step as if the programs were known. The fixture's own running reads are kept for the successful wake below, the
    # one act that serves them; the refused first wake leaves the status untouched.
    running_reads = dict(status["reads"])
    status["reads"] = {facet: "not_read" for facet in status["reads"]}
    status["daemon"] = {"state": "stale", "runtime": {"state": "ready"}}

    def inventory(route):
        asked.append(route.request.url)
        route.fulfill(json={"observedAt": "2026-11-26T00:00:00Z", "harnesses": [ABSENT_AGY, {**ABSENT_AGY, "harness": "opencode"}]})

    def wake(route):
        woke.append(route.request.method)
        if len(woke) == 1:
            route.fulfill(status=503, json={"error": "fixture_unavailable: The engine could not start."})
            return
        status["daemon"] = {"state": "running", "engine_version": "fixture", "runtime": {"state": "ready"}}
        status["reads"] = dict(running_reads)
        route.fulfill(json=status)

    page.route("**/api/claudexor/maintenance/harnesses**", inventory)
    page.route("**/api/claudexor/wake", wake)
    page = _open(wizard, SETUP_WINDOW)
    line = page.locator("[data-programs-unknown]")
    expect(line).to_contain_text("If a program is missing, Connect tries to install it first.")
    expect(line.locator('[data-program-action="find"]')).to_have_text("Show programs to install (starts the agent daemon)")
    page.screenshot(path=str(evidence / "stopped-engine.png"), animations="disabled")
    assert _in_view(page, '[data-programs-unknown] [data-program-action="find"]')
    assert page.locator(".harness-model-program").count() == 0
    assert "Not installed" not in page.locator("#agents-accounts").inner_text()
    assert asked == [] and woke == [], "showing the step asks and starts nothing"
    _assert_way_forward(_facts(page))
    line.locator('[data-program-action="find"]').click()
    expect(line).to_contain_text("Could not start the agent daemon: fixture_unavailable: The engine could not start.")
    page.screenshot(path=str(evidence / "stopped-engine-refused.png"), animations="disabled")
    line.locator('[data-program-action="find"]').click()
    row = page.locator('[data-agent-family="agy"]')
    expect(row.locator(".agent-family-status")).to_have_text("Not installed where Claudexor runs")
    expect(row.locator("[data-agent-connect]")).to_have_text("Install & connect")
    expect(page.locator('.agent-other-programs [data-program="opencode"] [data-program-action="install"]')).to_have_text("Install")
    expect(page.locator("[data-programs-unknown]")).to_have_count(0)
    page.screenshot(path=str(evidence / "stopped-engine-started.png"), animations="disabled")
    assert woke == ["POST", "POST"] and asked, (woke, asked)


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["setup-window", "phone"])
def test_an_update_the_engine_never_received_keeps_its_reason_and_offers_update_again(wizard, size, tmp_path):
    """The engine could not be acquired for the press (``acceptance=not_submitted``): the reason stays beside Update,
    a new press, through a visit to Models and back; the second press is sent."""
    evidence = diagnostic_directory(tmp_path / "frames", "program-line", publish=True)
    page = wizard["page"]
    _serve_programs(page, [])
    posts = []

    def create(route):
        posts.append(route.request.headers.get("idempotency-key"))
        if len(posts) == 1:
            route.fulfill(status=503, json={"error": {"code": "engine_unavailable", "message": "Engine temporarily busy",
                                                       "context": {"acceptance": "not_submitted", "scope": "this_attempt"}}})
        else:
            route.fulfill(json={"id": "fixture-op", "harness": "codex", "state": "queued"})
    page.route("**/api/claudexor/maintenance/operations", create)
    page = _open(wizard, size, connected=True)
    page.click(f"{PROGRAM_LINE} [data-program-action]")
    page.wait_for_function(f"() => document.querySelector('{PROGRAM_LINE}')?.textContent.includes('Update not started')")
    page.click("#next-btn")
    page.wait_for_selector('[data-model-role-group="light"]')
    page.click("#back-btn")
    page.wait_for_selector(PROGRAM_LINE)
    page.screenshot(path=str(evidence / f"not-submitted-{size[0]}x{size[1]}.png"), animations="disabled")
    line = page.locator(PROGRAM_LINE)
    assert "Update not started: Engine temporarily busy" in line.inner_text()
    button = line.locator('[data-program-action="latest"]')
    assert button.is_enabled() and button.inner_text() == "Update"
    assert line.locator('[data-program-action="rejoin"]').count() == 0
    button.click()
    page.wait_for_function(f"() => document.querySelector('{PROGRAM_LINE}')?.textContent.includes('Update queued')")
    assert len(posts) == 2 and posts[0] != posts[1], posts


def test_a_line_arriving_for_one_family_keeps_focus_on_another(wizard, tmp_path):
    page = wizard["page"]
    held = []
    unread = {**OLD_PROGRAM, "newest": {"status": "not_read", "source": None}, "updateAvailable": "cannot_tell"}

    def answer(route):
        if "checkLatest=true" in route.request.url:
            held.append(route)
        else:
            route.fulfill(json={"observedAt": "2026-11-20T00:00:00Z", "harnesses": [unread]})
    page.route("**/api/claudexor/maintenance/harnesses**", answer)
    _serve_login(page, "claude")
    page = _open(wizard, SETUP_WINDOW, connected=True)
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert held, "the newest-release read is outstanding"
    page.focus('[data-agent-connect="claude"]')
    held[0].fulfill(json={"observedAt": "2026-11-20T00:00:00Z", "harnesses": [OLD_PROGRAM]})
    page.wait_for_selector(PROGRAM_LINE)
    assert page.evaluate("() => document.activeElement?.dataset.agentConnect") == "claude"
    page.keyboard.press("Enter")  # still Claude's Connect: its sign-in opens
    page.wait_for_selector("[data-open-signin]")


@pytest.mark.parametrize("scene, size, harness, keys", [
    ("phone", (390, 640), None, False),
    ("short", (980, 500), None, False),
    ("keys-open", SETUP_WINDOW, None, True),
    ("codex-sign-in", SETUP_WINDOW, "codex", False),
    ("claude-sign-in-phone", PHONE, "claude", False),
])
def test_a_taller_state_scrolls_under_the_way_forward(wizard, scene, size, harness, keys, tmp_path):
    evidence = diagnostic_directory(tmp_path / "frames", "scrolls", publish=True)
    page = wizard["page"]
    if harness:
        _serve_login(page, harness)
    page = _open(wizard, size)
    if keys:
        page.locator('[data-collapse="api-access"] > summary').click()
        page.locator("#openrouter-key").wait_for()
    if harness:
        page.click(f'[data-agent-connect="{harness}"]')
        page.wait_for_selector("[data-open-signin]")
    page.evaluate("() => { document.activeElement?.blur?.(); window.scrollTo(0, 0); }")
    facts = _facts(page)
    page.screenshot(path=str(evidence / f"{scene}-top.png"), animations="disabled")
    assert facts["overflow"] > 0, "this state is taller than the window"
    _assert_way_forward(facts)
    assert facts["reason"]["inView"] and facts["reasonInFooter"]
    # The warning stands before any connection, above the sign-in that a Connect opens.
    limits = page.locator(".agent-limits-note")
    assert limits.inner_text() == WARNING
    if harness:
        assert limits.bounding_box()["y"] < page.locator("[data-open-signin]").bounding_box()["y"]
    # A real wheel to the end: the actions stay, and the whole sign-in card can be read and used.
    page.mouse.move(size[0] / 2, size[1] / 2)
    page.mouse.wheel(0, facts["overflow"] + 200)
    page.wait_for_function("() => { const se = document.scrollingElement; return se.scrollTop + se.clientHeight >= se.scrollHeight - 1; }")
    page.screenshot(path=str(evidence / f"{scene}-end.png"), animations="disabled")
    _assert_way_forward(_facts(page))
    controls = ["[data-open-signin]", "[data-copy-signin-link]", "[data-login-dismiss]"] if harness else []
    controls += ["[data-device-code]", "[data-copy-device-code]"] if harness == "codex" else ["[data-login-code-input]"] if harness == "claude" else []
    for selector in controls:
        control = page.locator(selector)
        control.scroll_into_view_if_needed()
        box, footer = control.bounding_box(), page.locator(".wizard-footer").bounding_box()
        assert box["y"] + box["height"] <= footer["y"] + 1, (selector, box, footer)
    _assert_way_forward(_facts(page))
    assert not page.locator(".wizard-badge").count()
