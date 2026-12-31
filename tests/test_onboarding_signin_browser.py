"""Setup's first step, how Ouroboros begins to think (docs/DESIGN.md §7), in real engines over the real modules and CSS: every
face at the sizes people meet it, a sign-in's two ways, a sign-in found open, the helpers and their programs. The sheet
around the step has its own module, test_onboarding_layout_browser.py; what the step decides is in
web/tests/onboarding_signin.test.js."""
from __future__ import annotations

import json
from urllib.parse import urlsplit

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests._subscription_browser_shared import subscription_ui as subscription_ui

pytestmark = [pytest.mark.ui_browser]

SETUP_WINDOW = (1100, 750)
PHONE = (390, 844)
SIZES = [SETUP_WINDOW, (800, 500), PHONE, (320, 568)]
GPT, CLAUDE = '[data-sign-in="codex"]', '[data-sign-in="claude"]'
LOGIN = {"codex": {"flow": "chatgptDeviceCode", "verificationUrl": "https://auth.example/device", "userCode": "ABCD-1234"},
         "claude": {"flow": "oauth_url_input", "verificationUrl": "https://claude.example/oauth/authorize?code=true&state=fixture"}}

# Nothing of the step hangs out of its sheet, the footer's presses are free, and every press can be scrolled to.
FITS = r"""() => {
  const shell = document.querySelector('.wizard-shell').getBoundingClientRect(), body = document.querySelector('.sheet-body');
  // On a phone the whole sheet scrolls and its footer follows a tall form: it is judged where the form ends.
  const sheet = document.querySelector('.wizard-shell'), was = sheet.scrollTop;
  const shown = (el) => { const b = el.getBoundingClientRect(); return b.width && b.height ? b : null; };
  const out = [...body.querySelectorAll('*')].filter((el) => { const b = !el.closest('svg, .signin-code i') && shown(el);
    return b && (b.left < shell.left - 0.5 || b.right > shell.right + 0.5); }).map((el) => el.className || el.tagName);
  sheet.scrollTop = sheet.scrollHeight;
  const foot = [...document.querySelectorAll('.wizard-footer .btn')].map(shown).filter(Boolean);
  const free = foot.every((b) => { const hit = document.elementFromPoint(b.left + b.width / 2, b.top + b.height / 2); return Boolean(hit?.closest('.wizard-footer')); });
  const rows = [...body.querySelectorAll('.sheet-row')].map(shown).filter(Boolean);
  const over = rows.slice(1).some((b, at) => b.top < rows[at].bottom - 0.5);
  const chip = shown(document.querySelector('#setup-language')), title = [...body.querySelectorAll('.step-title')].map(shown).find(Boolean);
  const covered = Boolean(title && body.scrollTop === 0 && title.right > chip.left && title.bottom > chip.top && title.top < chip.bottom
    && getComputedStyle(body).textAlign === 'center');
  const footIn = foot.every((b) => b.left >= shell.left - 0.5 && b.right <= shell.right + 0.5 && b.bottom <= innerHeight + 0.5);
  const onto = [...body.querySelectorAll('button, input, select, a')].filter((el) => !el.closest('details:not([open]) > :not(summary)')).map(shown).filter(Boolean).some((b) => foot.some((f) => b.bottom > f.top + 0.5 && b.top < f.bottom && b.right > f.left && b.left < f.right && getComputedStyle(body).overflowY !== 'auto'));
  sheet.scrollTop = was;
  return {sideways: body.scrollWidth - body.clientWidth, out, free, over, covered, onto, footIn};
}"""


def _fits(page):
    facts = page.evaluate(FITS)
    assert facts == {"sideways": 0, "out": [], "free": True, "over": False, "covered": False, "onto": False, "footIn": True}, facts


@pytest.fixture(params=["chromium", "webkit"])
def wizard(request, monkeypatch):
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    return request.getfixturevalue("subscription_ui")


def _open(ui, size, theme="light", connected=False, profiles=(), state=None):
    page = ui["page"]
    if not connected:
        ui["fixture"]["status"]["profiles"]["profiles"] = list(profiles)
    page.set_viewport_size(dict(zip(("width", "height"), size)))
    page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
    # The host answers as the served page does: it runs a local model where the fixture's page says a desktop shell would.
    page.add_init_script("""Object.defineProperty(window, '__OURO_ONBOARDING_BOOTSTRAP__', { configurable: true, get() { return this.served; },
        set(value) { this.served = { ...value, supportsLocalRuntimeControls: true, initialState: { ...value.initialState, ...STATE } }; } });"""
                         .replace("STATE", json.dumps(state or {})))
    with page.expect_response(lambda answer: "/api/claudexor/status" in answer.url):
        page.goto(ui["url"] + "/onboarding")
    page.wait_for_selector(GPT)
    return page


def _in(page):
    """The plan that is signed in already thinks at one press; the helpers stand under it."""
    page.click(GPT)
    page.wait_for_selector('.step-title:text-is("You’re in.")')
    return page


def _key_in(page):
    """A key thinks, so the engine may be anything."""
    page.route("**/api/providers/test", lambda route: route.fulfill(json={"ok": True}))
    page.click('[data-turn="key"]')
    page.fill("[data-first]", "sk-or-v1-fixture")
    page.click('[data-use="key"]')
    page.wait_for_selector('.step-title:text-is("You’re in.")')
    return page


# An old program the engine can update: a helper's one program line (docs/DESIGN.md §7), fictitious values.
OLD_PROGRAM = {"harness": "codex", "selection": {"path": "/opt/vendor/bin/codex", "realPath": "/opt/vendor/bin/codex", "version": "0.50.0",
               "versionOutput": "codex 0.50.0", "overrideEnv": None, "overrideValue": None},
               "newest": {"status": "available", "source": "registry", "version": "0.60.0", "observedAt": "2026-11-20T00:00:00Z"},
               "updateAvailable": "yes", "releaseNotesUrl": None, "operation": None, "observedAt": "2026-11-20T00:00:00Z",
               "actions": {"update": {"available": True, "reason": None, "commands": []}, "install": {"available": True, "reason": None, "commands": []},
                           "exactVersion": {"available": False, "reason": "Not offered"}}}


# A family whose program the running engine lacks (owner's choice A, 26.11.2026). Fictitious values.
ABSENT_AGY = {**OLD_PROGRAM, "harness": "agy", "selection": dict.fromkeys(OLD_PROGRAM["selection"]),
              "newest": {"status": "not_read", "source": None}, "updateAvailable": "cannot_tell"}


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
@pytest.mark.parametrize("size", SIZES, ids=["window", "small-window", "phone", "small-phone"])
def test_every_face_before_the_first_answer_fits_and_leads_back(wizard, size, theme, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "faces", publish=True)
    page = _open(wizard, size, theme)
    page.route("**/api/local-model/status", lambda route: route.fulfill(json={"status": "offline", "runtime_status": "ok", "runtime_install": "offered"}))

    def seen(name):
        page.screenshot(path=str(evidence / f"{name}-{size[0]}-{theme}.png"), animations="disabled")
        _fits(page)

    seen("first")
    assert page.locator(f"{GPT} svg, {CLAUDE} svg").count() == 0, "names, not marks"
    if size in (SETUP_WINDOW, PHONE):  # both buttons and both quiet doors without a scroll
        assert page.evaluate("() => { const b = document.querySelector('.sheet-body'), s = document.querySelector('.wizard-shell'); return Math.max(b.scrollHeight - b.clientHeight, s.scrollHeight - s.clientHeight); }") <= 1
    page.click('[data-turn="key"]')
    seen("key")
    page.click("[data-provider]")
    menu = page.locator(".signin-providers")
    box = menu.bounding_box()
    assert box["x"] >= 0 and box["x"] + box["width"] <= size[0] and box["y"] + box["height"] <= size[1], box
    menu.get_by_text("GigaChat", exact=True).click()
    expect(page.locator("#gigachat-password")).to_be_attached()
    seen("key-with-fields")
    page.click("#back-btn")
    page.click('[data-turn="local"]')
    seen("local")
    page.click(".signin-file > summary")
    seen("local-file")
    page.click('[data-turn="server"]')
    seen("server")
    page.click("#back-btn")
    expect(page.locator("[data-models]")).to_be_visible()
    page.click("#back-btn")
    expect(page.locator(GPT)).to_be_visible()
    expect(page.locator("#back-btn")).to_be_hidden()


@pytest.mark.parametrize("theme", ["light", "dark"])
@pytest.mark.parametrize("size", SIZES, ids=["window", "small-window", "phone", "small-phone"])
def test_who_thinks_stands_over_the_helpers_and_a_missing_program_installs_from_its_row(wizard, size, theme, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "in", publish=True)
    page, logins = wizard["page"], []
    page.route("**/api/claudexor/maintenance/harnesses**", lambda route: route.fulfill(
        json={"observedAt": "2026-11-26T00:00:00Z", "harnesses": [ABSENT_AGY, {**ABSENT_AGY, "harness": "opencode"}]}))

    def login(route):
        logins.append(route.request.post_data_json)
        route.fulfill(status=400, json={"error": "Antigravity keeps no default account; add a named one.",
                                        "code": "credential_profile_required", "required_actions": ["add_named_account"]})

    page.route("**/api/claudexor/login**", login)
    page = _in(_open(wizard, size, theme, connected=True))
    assert logins == [], "a plan that is signed in is not signed in twice"
    expect(page.locator("[data-who]")).to_contain_text("ChatGPT")
    row = page.locator('[data-agent-family="agy"]')
    expect(row.locator(".agent-family-status")).to_have_text("Does tasks · Not on this computer yet")
    expect(row.locator("[data-agent-connect]")).to_have_text("Install & connect")
    expect(page.locator('.agent-other-programs [data-program="opencode"] [data-program-action="install"]')).to_have_text("Install")
    page.screenshot(path=str(evidence / f"in-{size[0]}-{theme}.png"), animations="disabled")
    _fits(page)
    row.locator("[data-agent-connect]").click()
    expect(page.locator("#agents-login-host [data-profile-name-entry]")).to_be_visible()
    assert page.evaluate("() => document.querySelector('[data-agent-family=agy]').nextElementSibling.id") == "agents-login-host", "under its own row"
    assert [body["harness"] for body in logins] == ["agy"]
    page.screenshot(path=str(evidence / f"name-{size[0]}-{theme}.png"), animations="disabled")
    _fits(page)


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["window", "phone"])
def test_claude_code_alone_leads_to_the_three_ways_and_a_helper_signs_in_under_its_row(wizard, size, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "claude", publish=True)
    page, state = wizard["page"], {"done": False}
    waiting = {"job": {"jobId": "fixture-login", "harness": "claude", "state": "waiting_for_input", "phase": "awaiting_user"},
               "job_id": "fixture-login", "sequence": 1, "cursor": "fixture", "deviceCode": LOGIN["claude"]}
    page.route("**/api/claudexor/login**", lambda route: route.fulfill(json={**waiting, "job": {**waiting["job"], "state": "succeeded", "outcome": {"reason": "ok"}}, "deviceCode": None}
                                                                       if state["done"] else waiting))
    page = _open(wizard, size)
    page.click(CLAUDE)
    expect(page.locator("[data-login-code-input]")).to_be_visible()
    page.fill("[data-login-code-input]", "typed-by-hand")
    page.screenshot(path=str(evidence / f"sign-in-{size[0]}.png"), animations="disabled")
    _fits(page)
    wizard["fixture"]["status"]["profiles"]["profiles"] = [
        {"profile": {"profile_id": "claude-default", "harness_id": "claude", "enabled": True, "credential_kind": "config_dir_login"},
         "status": {"verification": "passed", "availability": "available"}, "identity": {}}]
    state["done"] = True
    expect(page.locator(".step-title:visible")).to_have_text("Claude can run my helpers.", timeout=20_000)
    expect(page.locator(".step-title:visible")).to_be_focused()
    page.screenshot(path=str(evidence / f"helpers-only-{size[0]}.png"), animations="disabled")
    _fits(page)
    assert page.locator(f'{GPT}, [data-turn="key"], [data-turn="local"]').count() == 3


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["window", "phone"])
def test_the_app_opens_chatgpts_page_without_a_code_and_the_code_is_one_press_away(wizard, size, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "chatgpt-ways", publish=True)
    page = wizard["page"]
    page.add_init_script(APP_BRIDGE)
    asked = serve_ways(page)
    page = _open(wizard, size)
    page.click(GPT)
    card = page.locator(f"{LOGIN_HOST} [data-login-card]")
    expect(card.locator("[data-open-signin]")).to_have_text("Open ChatGPT", timeout=20_000)
    expect(card.locator("[data-device-code]")).to_have_count(0)
    expect(card.locator("[data-login-elsewhere]")).to_have_count(0)
    card.locator("[data-open-signin]").click()
    page.wait_for_function("() => window.openedLinks?.length === 1")
    assert page.evaluate("() => window.openedLinks") == [ORDINARY_PAGE["verificationUrl"]], "the computer's own browser"
    expect(card).to_contain_text("Waiting for ChatGPT")
    page.screenshot(path=str(evidence / f"app-page-{size[0]}.png"), animations="disabled")
    _fits(page)
    card.locator(OTHER_WAY).click()
    expect(card.locator("[data-device-code]")).to_have_text(LOGIN["codex"]["userCode"], timeout=20_000)
    expect(card.locator(OTHER_WAY)).to_have_text("Sign in without a code")
    assert asked == [("POST", "browser_callback"), ("DELETE", "setup-fixture-1"), ("POST", "device_auth")]
    page.screenshot(path=str(evidence / f"app-code-{size[0]}.png"), animations="disabled")
    _fits(page)


@pytest.mark.parametrize("size", [SETUP_WINDOW, (320, 568)], ids=["window", "small-phone"])
def test_a_browser_starts_with_the_code_and_a_refused_one_says_why_with_both_ways_on(wizard, size, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "chatgpt-ways", publish=True)
    asked = serve_ways(wizard["page"], refused=True)
    page = _open(wizard, size)
    page.click(GPT)
    card = page.locator(f"{LOGIN_HOST} [data-login-card]")
    expect(card.locator("[data-device-code]")).to_have_text(LOGIN["codex"]["userCode"], timeout=20_000)
    expect(card.locator("[data-login-other-way-where]")).to_contain_text("only in a browser on the computer where Ouroboros runs")
    page.screenshot(path=str(evidence / f"browser-code-{size[0]}.png"), animations="disabled")
    _fits(page)
    expect(card).to_contain_text("Nobody signed in with this code. Some ChatGPT accounts do not allow codes until they are turned on under Security in ChatGPT’s settings.", timeout=20_000)
    expect(card.get_by_text(REFUSED)).to_be_hidden()
    page.screenshot(path=str(evidence / f"refused-{size[0]}.png"), animations="disabled")
    _fits(page)
    card.locator("[data-login-engine-toggle]").click()
    expect(card.get_by_text(REFUSED)).to_be_visible()
    card.locator("[data-login-retry]").click()
    expect(card.locator("[data-device-code]")).to_be_visible(timeout=20_000)
    card.locator(OTHER_WAY).click()
    expect(card.locator("[data-login-elsewhere]")).to_have_text("Open the page on the computer where Ouroboros runs; in Docker this way does not work.", timeout=20_000)
    assert asked == [("POST", "device_auth"), ("POST", "device_auth"), ("DELETE", "setup-fixture-2"), ("POST", "browser_callback")], (
        "an ended sign-in is not cancelled, a running one is")
    page.click("#back-btn")
    expect(page.locator(".signin-note")).to_have_text("Sign-in cancelled. Nothing changed.")
    assert asked[-1] == ("DELETE", "setup-fixture-3")


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["window", "phone"])
def test_a_running_sign_in_is_followed_until_cancelled_and_then_the_account_is_asked_for(wizard, size, tmp_path):
    """#5499: the button beside another running ChatGPT sign-in shows that one with its steps and Cancel. Cancel ends just
    it, and Connect again starts the account asked for."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "open-sign-in", publish=True)
    page = wizard["page"]
    asked = serve_open_login(page)
    page = _open(wizard, size, profiles=UNCONFIRMED)
    page.click(GPT)
    card = page.locator(f"{LOGIN_HOST} [data-login-card]")
    expect(card.locator("[data-login-observed]")).to_be_visible()
    expect(card.locator("h4")).to_have_text("Connect ChatGPT (default store)")
    expect(card).to_contain_text(LOGIN["codex"]["userCode"])
    page.screenshot(path=str(evidence / f"followed-{size[0]}.png"), animations="disabled")
    _fits(page)
    assert creates(asked) == [ASKED_FOR], asked
    card.locator("[data-login-cancel]").click()
    expect(card.locator("[data-login-retry]")).to_have_text("Connect again")
    with page.expect_request(lambda r: r.method == "POST" and urlsplit(r.url).path == "/api/claudexor/login"):
        card.locator("[data-login-retry]").click()
    assert creates(asked) == [ASKED_FOR, ASKED_FOR], asked
    assert [(method, path) for method, path, _ in asked if method == "DELETE"] == [("DELETE", f"/api/claudexor/login/{OPEN_JOB['jobId']}")]


def test_a_pasted_key_is_tried_at_once_and_one_of_another_provider_waits_for_its_owner(wizard, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "keys", publish=True)
    page, asked = _open(wizard, SETUP_WINDOW), []

    def answer(route):
        asked.append(route.request.post_data_json["provider_id"])
        route.fulfill(json={"ok": False, "error": "Invalid key"} if len(asked) == 1 else {"ok": True})

    page.route("**/api/providers/test", answer)
    paste = """(input, text) => { input.focus(); input.value = text;
        input.dispatchEvent(new InputEvent('input', { bubbles: true, inputType: 'insertFromPaste', data: text })); }"""
    page.click('[data-turn="key"]')
    expect(page.locator("[data-first]")).to_be_focused()
    page.locator("[data-first]").evaluate(paste, "sk-or-v1-wrong")
    expect(page.locator("#openrouter-key-check")).to_have_text("OpenRouter rejected this key. Copy it again or clear it.")
    expect(page.locator('[data-use="key"]')).to_be_disabled()
    page.screenshot(path=str(evidence / "refused.png"), animations="disabled")
    _fits(page)
    page.locator("[data-first]").evaluate(paste, "sk-ant-fixture")
    expect(page.locator("#openrouter-key-check")).to_have_text("This looks like an Anthropic key")
    page.screenshot(path=str(evidence / "whose.png"), animations="disabled")
    _fits(page)
    assert asked == ["openrouter"], "nobody is asked before the answer"
    page.click("[data-key-use]")
    expect(page.locator("#anthropic-key-check")).to_have_text("Works")
    page.click('[data-use="key"]')
    expect(page.locator("[data-who]")).to_contain_text("Anthropic")
    assert asked == ["openrouter", "anthropic"]


@pytest.mark.parametrize("size", [SETUP_WINDOW, PHONE], ids=["window", "phone"])
def test_a_local_model_shows_how_far_it_is_while_the_other_steps_stay_open(wizard, size, tmp_path):
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "local", publish=True)
    page, posts = wizard["page"], []
    local = {"status": "offline", "runtime_status": "missing", "runtime_install": "offered"}
    page.route("**/api/local-model/status", lambda route: route.fulfill(json=local))

    def install(route):
        posts.append(route.request.post_data_json)
        local.update(runtime_status="installing")
        route.fulfill(json={"status": "installing"})

    page.route("**/api/local-model/install-runtime", install)
    page = _open(wizard, size)
    page.click('[data-turn="local"]')
    page.click('[data-get="qwen35-9b"]')
    expect(page.locator('[data-model="qwen35-9b"]')).to_contain_text("Installing what runs it")
    assert [body["start_after_install"]["filename"] for body in posts] == ["Qwen3.5-9B-Q4_K_M.gguf"]
    local.update(status="downloading", runtime_status="ok", download_progress=0.21)
    expect(page.locator('[data-model="qwen35-9b"]')).to_contain_text("1.2 of 5.7 GB", timeout=15_000)
    page.screenshot(path=str(evidence / f"downloading-{size[0]}.png"), animations="disabled")
    _fits(page)
    page.click("#next-btn")
    expect(page.locator('.wizard-step[data-step="skills"]')).to_have_attribute("aria-current", "step")
    page.click("#back-btn")
    local.update(status="ready", download_progress=None)
    expect(page.locator(".step-title:visible")).to_have_text("You’re in.", timeout=15_000)
    page.screenshot(path=str(evidence / f"ready-{size[0]}.png"), animations="disabled")
    _fits(page)


@pytest.mark.parametrize("size", SIZES, ids=["window", "small-window", "phone", "small-phone"])
def test_what_runs_already_what_is_not_confirmed_and_what_is_to_be_picked_fit_and_lead_on(wizard, size, tmp_path):
    """The faces a second look at this step brings: which model of the plan, keys saved under names of their own, a server
    that wants a permission or did not answer, a model the host already runs. Every value is invented."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "second-look", publish=True)
    page, catalog, answer = wizard["page"], wizard["fixture"]["catalog"], {}
    first = catalog["items"][0]
    catalog["items"] = [{**first, "id": name, "name": name, "label": name, "value": f"claudexor::codex={name}", "is_default": False}
                        for name in ("gpt-fixture-terra", "gpt-fixture-sol", "gpt-fixture-luna", "gpt-fixture-astra")]
    keys = [{"kind": "openai", "name": name.lower(), "label": name, "api_key": "***set***"} for name in ("Work", "Home")]
    local = {"status": "ready", "runtime_status": "ok", "runtime_install": "offered", "stoppable": True, "context_length": 32768,
             "model_path": "/models/a-fixture-model-with-a-long-name-Q4_K_M.gguf"}
    page.route("**/api/local-model/status", lambda route: route.fulfill(json=local))
    page.route("**/api/openai-compatible/models", lambda route: route.fulfill(json={"models": ["one", "two"]}))
    page.route("**/api/providers/test", lambda route: route.fulfill(json=answer))
    page = _open(wizard, size, connected=True, state={"connections": keys})
    title = page.locator(".step-title:visible")

    def seen(name):
        page.screenshot(path=str(evidence / f"{name}-{size[0]}.png"), animations="disabled")
        _fits(page)

    page.click('[data-turn="key"]')
    expect(page.locator("[data-saved-key]")).to_have_count(2)
    seen("saved-keys")
    page.click("#back-btn")
    page.click('[data-turn="local"]')
    running = page.locator('[data-model="running"]')
    expect(running).to_contain_text("Running here now")
    seen("runs-already")
    page.click('[data-turn="server"]')
    page.fill('[data-form="url"]', "http://lab.test:11434/v1")
    page.fill('[data-form="serverModel"]', "one")
    answer.update(ok=False, code="ollama_guard_consent", error="withheld")
    page.click('[data-use="server"]')
    expect(page.locator("[data-server-consent]")).to_be_visible()
    expect(page.locator('[data-use="server"]')).to_have_text("Use this server")
    seen("asks-permission")
    answer.pop("code")
    answer.update(error="Could not reach provider")
    page.check("[data-consent]")
    page.click('[data-use="server"]')
    expect(page.locator('[data-use="server"]')).to_have_text("Use it anyway")
    page.click('[data-use="server"]')
    expect(title).to_have_text("Your server is saved.")
    seen("not-confirmed")
    page.click('[data-turn="home"]')
    page.click('[data-turn="local"]')
    running.locator("[data-local-use]").click()
    expect(title).to_have_text("You\u2019re in.")
    page.click('[data-turn="home"]')
    page.click(GPT)
    expect(title).to_have_text("Which model should I think with?")
    expect(title).to_be_focused()
    seen("which-model")
    page.click('[data-model-pick$="sol"]')
    expect(title).to_have_text("You\u2019re in.")
    expect(page.locator("#next-btn")).to_be_enabled()


def test_accounts_that_could_not_be_read_are_said_once_with_try_again(wizard, tmp_path):
    """A failed read says so over the helpers, with Try again; the first face, where nobody has pressed anything, reports
    nothing. Fictitious values."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "unread-accounts", publish=True)
    page, status = wizard["page"], wizard["fixture"]["status"]
    answered = dict(status["reads"])
    status["reads"] = {**answered, "accounts": "failed"}
    status["facets"] = {"accounts": {"observed_at": None, "stale": False, "error": "daemon_unreachable"}}
    page = _open(wizard, SETUP_WINDOW)
    assert "could not be" not in page.locator(".sheet-body").inner_text()
    page = _key_in(page)
    note, again = page.locator("#agents-status-note"), page.locator("#agents-retry")
    expect(note).to_contain_text("could not be read (daemon_unreachable)")
    page.screenshot(path=str(evidence / "unread.png"), animations="disabled")
    _fits(page)
    status["reads"] = answered
    status.pop("facets")
    again.click()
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

    connect = page.locator(GPT)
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
    expect(card.locator("[data-login-engine-toggle]")).to_have_count(0)
    expect(card.locator("[data-device-code]")).to_have_text(ordinary_code)
    page.evaluate("window.open = url => { window.loginOpened = url; }")
    card.locator("[data-open-signin]").click()  # one press takes the code along and opens the page
    page.wait_for_function("code => window.loginCopied === code", arg=ordinary_code)

    assert page.evaluate("window.loginOpened") == LOGIN["codex"]["verificationUrl"]
    misses = page.evaluate("""async () => {
        const i18n = await import('/onboarding/static/modules/i18n.js');
        i18n.translateNow(document.querySelector('#agents-login-host'));
        while (i18n.pendingMisses().length) await i18n.flushMisses();
        return window.loginMisses;
    }""")
    assert any(item["key"] == "Sign in without a code" for item in misses), "the overlay collected real chrome"
    for private_value in (other, requested, detail, followed_code, ordinary_code):
        assert private_value not in json.dumps(misses)


def test_a_stopped_engine_is_asked_nothing_and_the_rows_say_what_connect_does(wizard, tmp_path):
    """Claudexor installed and idle: the rows keep Connect and one line says what it does for a missing program. Nothing
    is asked or started by showing them, and no word of a daemon meets a newcomer."""
    from playwright.sync_api import expect
    evidence = diagnostic_directory(tmp_path / "frames", "program-line", publish=True)
    page, asked = wizard["page"], []
    status = wizard["fixture"]["status"]
    # The engine nobody has woken, as the backend answers it: `stale` AND every facet `not_read`.
    status["reads"] = {facet: "not_read" for facet in status["reads"]}
    status["daemon"] = {"state": "stale", "runtime": {"state": "ready"}}
    for path in ("**/api/claudexor/maintenance/harnesses**", "**/api/claudexor/wake"):
        page.route(path, lambda route: asked.append(route.request.url) or route.fulfill(json={}))
    page = _key_in(_open(wizard, SETUP_WINDOW))
    expect(page.locator("[data-programs-unknown]")).to_have_text("If a program is missing, Connect tries to install it first.")
    expect(page.locator("[data-agent-connect]")).to_have_count(4)
    page.screenshot(path=str(evidence / "stopped-engine.png"), animations="disabled")
    assert page.locator(".harness-model-program").count() == 0
    assert "Not on this" not in page.locator("#agents-family-list").inner_text()
    assert asked == [], "showing the step asks and starts nothing"
    _fits(page)


def test_a_path_in_the_engines_refusal_widens_no_row_on_a_phone(wizard):
    from playwright.sync_api import expect
    wizard["page"].route("**/api/claudexor/maintenance/harnesses**", lambda route: route.fulfill(status=503, json={
        "error": {"code": "maintenance_unavailable", "message": "No descriptor at /home/" + "engine" * 20 + "/control-api.json"}}))
    page = _in(_open(wizard, PHONE, connected=True))
    expect(page.locator("[data-programs-unknown]")).to_contain_text("No descriptor at")
    _fits(page)


def test_a_line_arriving_for_one_family_keeps_focus_on_another(wizard):
    page = wizard["page"]
    held = []
    unread = {**OLD_PROGRAM, "harness": "cursor", "newest": {"status": "not_read", "source": None}, "updateAvailable": "cannot_tell"}

    def answer(route):
        if "checkLatest=true" in route.request.url:
            held.append(route)
        else:
            route.fulfill(json={"observedAt": "2026-11-20T00:00:00Z", "harnesses": [unread]})
    page.route("**/api/claudexor/maintenance/harnesses**", answer)
    waiting = {"job_id": "fixture-login", "job": {"state": "waiting_for_input", "phase": "awaiting_user", "harness": "claude"},
               "sequence": 1, "cursor": "fixture", "deviceCode": LOGIN["claude"]}
    page.route("**/api/claudexor/login**", lambda route: route.fulfill(json=waiting))
    page = _in(_open(wizard, SETUP_WINDOW, connected=True))
    for _ in range(100):
        if held:
            break
        page.wait_for_timeout(50)
    assert held, "the newest-release read is outstanding"
    page.focus('[data-agent-connect="claude"]')
    for route in held:
        route.fulfill(json={"observedAt": "2026-11-20T00:00:00Z", "harnesses": [{**OLD_PROGRAM, "harness": "cursor"}]})
    line = page.locator('[data-agent-family="cursor"] .harness-model-program')
    line.wait_for()
    assert line.inner_text().split() == ["Program", "0.50.0", "·", "0.60.0", "available", "Update"]
    assert page.evaluate("() => document.activeElement?.dataset.agentConnect") == "claude"
    page.keyboard.press("Enter")  # still Claude's Connect: its sign-in opens under its row, what is typed there stays
    page.wait_for_selector("[data-open-signin]")
    page.fill("[data-login-code-input]", "typed-by-hand")
    page.wait_for_timeout(1500)
    assert page.locator("[data-login-code-input]").input_value() == "typed-by-hand"
    page.click("[data-agent-cancel]")
    page.wait_for_selector('[data-agent-connect="claude"]')
