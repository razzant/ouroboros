"""A first setup's Access on a real server over an empty data folder: Advanced opens the chat, Pro restarts once first.

Every claim is read back from the server: the boot that answers, the Access it runs, and the ``first_meeting`` rows: the
process that runs the chosen Access admits the one meeting, never the one before it. Screenshots and the seconds from Start to the chat go
to ``OUROBOROS_UI_EVIDENCE_DIR`` when a launcher names one, else to the test's own temporary directory.
"""

from __future__ import annotations

import json
import os
import pathlib
import runpy
import threading
import time

import pytest

from tests import fixtures_mock_llm
from tests._wizard_walk import press_step, sign_in_by_server, walk
from tests.test_onboarding_attempt_browser import _start
from tests.test_subscription_setup_browser import subscription_ui as subscription_ui
from tests.test_onboarding_consciousness_browser import (  # noqa: F401 - setup_server is a fixture
    OFFLINE, _browser, _get, _meetings, _record,
    _wait_supervisor_ready, setup_server,
)

pytestmark = [pytest.mark.ui_browser]
CARD = "[data-onboarding-restart]"


def _empty_server(srv) -> str:
    """No settings document at all, so the server calls the install new; the offline skill sources come from its launch."""
    for key in ("OUROBOROS_SKILL_SOURCES", "OUROBOROS_STARTER_SKILLS", "OUROBOROS_STARTER_SKILLS_TURN_ON"):
        srv.env[key] = str(OFFLINE[key])
    srv.start(supervisor=False)
    assert not (srv.data_dir / "settings.json").exists()
    return _get(srv.url, "/api/health")["boot"]["since"]


def _to_start(wizard, llm_url: str, access: str) -> None:
    """The whole wizard with ``access`` chosen, up to its last page."""
    wizard.wait_for_selector(".wizard-step", timeout=60_000)
    sign_in_by_server(wizard, llm_url, key="ui-smoke-key")
    press_step(wizard, "budget")
    wizard.locator(f'[data-runtime-mode="{access}"]').click()
    walk(wizard, "budget", "summary")


def _met(srv, page, since: float) -> float:
    """Seconds from ``since`` until the chat stands with the first meeting admitted."""
    page.wait_for_function("() => document.getElementById('chat-input') && !document.getElementById('onboarding-overlay')",
                           timeout=180_000)
    page.locator("#chat-input").wait_for(state="visible", timeout=60_000)
    deadline = time.time() + 120
    while not any(row["outcome"] == "admitted" for row in _meetings(srv.data_dir)):
        assert time.time() < deadline, _meetings(srv.data_dir)
        time.sleep(0.2)
    return round(time.time() - since, 1)


def _admitted_by(srv, boot: str) -> bool:
    """One meeting was admitted, by the process born at ``boot``; an earlier one may only have deferred it."""
    rows = _meetings(srv.data_dir)
    [admitted] = [row for row in rows if row["outcome"] != "deferred"]
    return admitted["outcome"] == "admitted" and admitted["ts"] > boot


def _running(srv) -> tuple:
    access = _get(srv.url, "/api/settings")["_meta"]["policy_state"]["access"]
    return access["effective"], access["restart_required"], _get(srv.url, "/api/health")["boot"]["since"]


def _doors(page) -> list:
    doors = []
    page.on("request", lambda req: doors.append(req.method) if req.url.endswith("/api/onboarding/restart") else None)
    return doors


def _refuse(page) -> list:
    """The door answers as a server without a coordinator would; its methods, as they come."""
    refused = []

    def answer(route):
        if route.request.method != "POST":
            return route.continue_()
        refused.append(route.request.method)
        route.fulfill(status=409, json={"error": "This server cannot restart itself.",
                                        "reason_code": "setup_restart_unavailable"})

    page.route("**/api/onboarding/restart", answer)
    return refused


def _out(tmp_path) -> pathlib.Path:
    out = pathlib.Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "ui-evidence") / "setup-restart"
    out.mkdir(parents=True, exist_ok=True)
    return out


@pytest.mark.parametrize("access", ["advanced", "pro"])
def test_the_chosen_access_runs_before_the_first_words(setup_server, tmp_path, access):  # noqa: F811
    """Setup over the main page. Advanced is what already runs: no restart. Pro: one restart, no card and no button."""
    from playwright.sync_api import expect, sync_playwright

    srv, out = setup_server, _out(tmp_path)
    born = _empty_server(srv)
    with sync_playwright() as pw:
        browser, page = _browser(pw, "chromium", size=(1440, 900))
        try:
            doors = _doors(page)
            seen = _record(page)
            page.goto(srv.url + "/", wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_selector(".onboarding-frame", timeout=60_000)
            wizard = page.locator(".onboarding-frame").element_handle().content_frame()
            _to_start(wizard, srv.llm_url, access)
            pressed = time.time()
            _start(wizard, seen["completions"], page)
            if access == "pro":
                expect(page.locator(CARD)).to_contain_text("Restarting once to apply Pro access", timeout=120_000)
                assert page.locator(CARD + " button").count() == 0
                page.screenshot(path=str(out / "restarting-1440.png"))
            seconds = _met(srv, page, pressed)
            page.wait_for_timeout(1500)
            page.screenshot(path=str(out / f"chat-after-{access}-1440.png"))
        finally:
            browser.close()
    effective, waits, boot = _running(srv)
    assert (effective, waits) == (access, False)
    assert (doors, boot != born) == ((["POST"], True) if access == "pro" else ([], False))
    assert _admitted_by(srv, boot), _meetings(srv.data_dir)
    (out / f"seconds-{access}.json").write_text(json.dumps({"start_to_chat": seconds}), encoding="utf-8")


def test_a_refused_restart_says_so_and_a_page_opened_again_carries_it_out(setup_server, tmp_path):  # noqa: F811
    """Setup in a plain tab on a phone. The restart is refused: one sentence with Try again. The page is closed there and
    opened again: the server still offers it, so the new page restarts once and the chat opens."""
    from playwright.sync_api import expect, sync_playwright

    srv, out = setup_server, _out(tmp_path)
    born = _empty_server(srv)
    with sync_playwright() as pw:
        browser, page = _browser(pw, "webkit", theme="dark", size=(390, 844))
        try:
            seen = _record(page)
            page.goto(srv.url + "/onboarding", wait_until="domcontentloaded", timeout=60_000)
            _to_start(page, srv.llm_url, "pro")
            refused = _refuse(page)
            _start(page, seen["completions"])
            card = page.locator(CARD)
            expect(card).to_contain_text("Setup is saved. I could not restart to apply Pro access.", timeout=120_000)
            page.screenshot(path=str(out / "refused-390.png"))
            with page.expect_response("**/api/onboarding/restart"):
                card.get_by_role("button", name="Try again").click()
            expect(card).to_contain_text("I could not restart")
            assert refused == ["POST", "POST"], "each press asks once"
            assert _running(srv) == ("advanced", True, born)
            context = page.context
            page.close()

            page = context.new_page()
            doors = _doors(page)
            page.goto(srv.url + "/", wait_until="domcontentloaded", timeout=60_000)
            _met(srv, page, time.time())
            assert doors == ["POST"]
        finally:
            browser.close()
    effective, waits, boot = _running(srv)
    assert (effective, waits, boot != born) == ("pro", False, True)
    assert _admitted_by(srv, boot), _meetings(srv.data_dir)


# pywebview's bridge as a desktop window gives it: to the window's own page only, some time after its load.
BRIDGE = """if (window.top === window) setTimeout(() => {
    window.pywebview = {api: {shell_info: async () => ({source_launcher: false}), open_external_url: async () => ({ok: true})}};
}, 400);"""


@pytest.mark.parametrize("size", [(1100, 750), (800, 500)])
def test_the_linux_qualification_sees_setup_begin_and_end_in_the_one_page(setup_server, tmp_path, size):  # noqa: F811
    """``scripts/qualify_linux_appimage.py`` over the real server and page, at the desktop window's own size and at its
    smallest; what stays unproved here is X11 and the AppImage. Setup stands over the main page with its way on in
    view, its frame reaches the bridge only the parent has, and the frame's own message ends it: no restart, no
    second page, no overlay."""
    from playwright.sync_api import expect, sync_playwright

    qualify = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1] / "scripts/qualify_linux_appimage.py"))
    srv, out = setup_server, _out(tmp_path)
    born, port = _empty_server(srv), int(srv.url.rsplit(":", 1)[1])
    receiver, received, _unexpected = qualify["fixture_receiver"](tmp_path, "nonce")
    fixture = tmp_path / "index.html"
    fixture.write_text("", encoding="utf-8")
    qualify["install_witness"](fixture, receiver.server_port, "nonce", tmp_path)

    def carry(route):  # the disposable checkout's index.html there; the same bytes appended to the answer here
        answer = route.fetch()
        route.fulfill(response=answer, body=answer.text() + fixture.read_text(encoding="utf-8"))

    def told(page, fact):
        deadline = time.time() + 90
        while not any(data.get(fact) for data in received):
            assert time.time() < deadline, received
            page.wait_for_timeout(100)
        return next(data for data in received if data.get(fact))

    try:
        with sync_playwright() as pw:
            browser, page = _browser(pw, "webkit", size=size)
            try:
                page.add_init_script(BRIDGE)
                page.route(srv.url + "/", carry)
                page.goto(srv.url + "/", wait_until="domcontentloaded", timeout=60_000)
                qualify["assert_setup"](told(page, "setup_visible"), port)
                expect(page.frame_locator(".onboarding-frame").locator('[data-sign-in="codex"]')).to_be_in_viewport(ratio=1)
                page.screenshot(path=str(out / f"desktop-first-start-{size[0]}.png"))
                # The keyboard is setup's: no key reaches the app under it, and Escape does not end a setup that is due.
                assert page.evaluate("document.activeElement.className") == "onboarding-frame"
                for key in ("Escape", "Tab", "Tab", "Tab", "Shift+Tab"):
                    page.keyboard.press(key)
                    assert page.evaluate("""[document.querySelector('#app').inert,
                        document.querySelector('#app').contains(document.activeElement),
                        Boolean(document.querySelector('.onboarding-frame'))]""") == [True, False, True], key
                receiver.receipt = qualify["complete_setup"](port, f"http://127.0.0.1:{receiver.server_port}/v1", tmp_path)
                proof = told(page, "overlay_absent")
                assert proof["href"] == srv.url + "/" and proof["main_visible"] is True
                assert [bool(data.get("setup_visible")) for data in received] == [True, False]
                assert page.evaluate("document.querySelector('#app').inert") is False
                page.screenshot(path=str(out / f"desktop-after-setup-{size[0]}.png"))
            finally:
                browser.close()
    finally:
        receiver.shutdown()
        receiver.server_close()
    assert _running(srv) == ("advanced", False, born)


@pytest.mark.parametrize("then", ["work stands in the queue", "opened without it"])
def test_nothing_restarts_once_the_moment_has_passed(setup_server, tmp_path, monkeypatch, then):  # noqa: F811
    """The restart is refused. Then tasks are given, or the person opens the app as it runs: every page opened after
    that shows the chat, asks for nothing, and the same process goes on."""
    from playwright.sync_api import expect, sync_playwright

    srv, out = setup_server, _out(tmp_path)
    released = threading.Event()
    monkeypatch.setattr(fixtures_mock_llm, "HOLD_RELEASE", released)
    monkeypatch.setattr(fixtures_mock_llm, "HOLD_SECONDS", 600)
    srv.env["OUROBOROS_MAX_WORKERS"] = "1"  # one task at most runs, held in its model call; the other stands in the queue
    born = _empty_server(srv)
    with sync_playwright() as pw:
        browser, page = _browser(pw, "chromium", size=(1440, 900))
        try:
            seen = _record(page)
            _refuse(page)
            page.goto(srv.url + "/", wait_until="domcontentloaded", timeout=60_000)
            page.wait_for_selector(".onboarding-frame", timeout=60_000)
            wizard = page.locator(".onboarding-frame").element_handle().content_frame()
            _to_start(wizard, srv.llm_url, "pro")
            _start(wizard, seen["completions"], page)
            card = page.locator(CARD)
            expect(card).to_contain_text("I could not restart to apply Pro access.", timeout=120_000)
            doors = _doors(page)
            chat = "() => document.getElementById('chat-input') && !document.getElementById('onboarding-overlay')"
            if then == "opened without it":
                card.get_by_role("button", name="Open Ouroboros now").click()
                page.wait_for_function(chat, timeout=120_000)
                assert doors == ["DELETE"]
                doors.clear()
                page.wait_for_timeout(3000)
                page.screenshot(path=str(out / "opened-without-it-1440.png"))
            else:
                _wait_supervisor_ready(srv.url, timeout_sec=120)
                for number in range(2):
                    page.request.post(srv.url + "/api/tasks", data={"description": f"Say OK {number}."})
                queue = _get(srv.url, "/api/tasks?queue_only=1")["queue"]
                assert queue["pending_count"], queue
            other = page.context.new_page()
            also = _doors(other)
            other.goto(srv.url + "/", wait_until="domcontentloaded", timeout=60_000)
            other.wait_for_function(chat, timeout=120_000)
            other.wait_for_timeout(3000)
            assert (doors, also) == ([], [])
            asked = other.request.post(srv.url + "/api/onboarding/restart")
            assert (asked.status, asked.json()["reason_code"]) == (409, "setup_restart_not_due")
        finally:
            released.set()
            browser.close()
    assert _running(srv) == ("advanced", True, born)


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_what_is_typed_before_the_server_says_whether_setup_is_due_stays(subscription_ui, monkeypatch, engine):
    """The room is drawn long before a loaded server answers that; the words a person types there meanwhile are his draft."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", engine)
    page = subscription_ui["new_page"](viewport={"width": 1280, "height": 800})
    held = []
    page.route("**/api/onboarding", lambda route: held.append(route))
    page.goto(subscription_ui["url"] + "/", wait_until="domcontentloaded")
    field = page.locator("#page-chat textarea")
    field.click()
    page.keyboard.type("first words")
    assert held and field.input_value() == "first words"
    held[0].fulfill(status=204, body="")
    page.keyboard.type(", and the next")
    page.wait_for_function("() => window.__ouroLayers !== undefined")
    assert field.input_value() == "first words, and the next"
    assert page.evaluate("() => !document.getElementById('app').inert && !document.getElementById('onboarding-overlay')")
