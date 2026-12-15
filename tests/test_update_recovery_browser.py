"""Exercise Updates' recovery doors over the real dashboard and synthetic status replies."""
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread
from urllib.parse import urlsplit

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests.test_update_letter_browser import BOOT, WEB

pytestmark = [pytest.mark.ui_browser]

ASSISTED = {"phase": "assisted_resolution", "task_id": "resolver", "attempt_id": "tx-resolver"}
HELD = "Update recovery is on hold."
RETRY = "Quit and reopen the desktop app, or restart the server process for a web deployment, to retry the recovery."

# The early return from _compute_managed_update_status, in _managed_update_payload's envelope.
GIT_UNVERIFIED_STATUS = {
    "current_version": "7.5.1", "latest_version": "", "running_sha": "", "letter": None,
    "update_tx": {"active": False}, "update_progress": {},
    "managed": True, "remote": "", "remote_branch": "", "target_ref": "",
    "official_repo_url": "", "update_channel": "development", "current_branch": "unknown", "current_sha": "",
    "current_short_sha": "", "latest_sha": "", "latest_short_sha": "", "latest_message": "", "ahead": 0, "behind": 0,
    "dirty": False, "dirty_count": 0, "dirty_preview": [], "warnings": ["git_checkout_unverified:Git proof unavailable"],
    "check_ok": False, "available": False, "safe_to_apply": False,
}


@pytest.mark.parametrize("scenario,engine,tx,headline", [
    pytest.param("pending_boot_smoke", "chromium", {"phase": "pending_boot_smoke", "local_work_recovery": True},
                 "Local changes still need recovery confirmation.", id="local-work"),
    pytest.param("gate_blocked", "chromium", {"phase": "gate_blocked"},
                 "An update attempt stopped mid-flight and needs recovery.", id="blocked"),
    *(pytest.param("held", engine, {**ASSISTED, "assisted_recovery_held": True}, HELD, id=f"held-{engine}")
      for engine in ("chromium", "webkit")),
    *(pytest.param("healthy", engine, ASSISTED, "A conflicting update is being resolved under review.",
                   id=f"healthy-{engine}") for engine in ("chromium", "webkit")),
    *(pytest.param("git_unverified", engine, None, "Updates are waiting for Git.", id=f"git-unverified-{engine}")
      for engine in ("chromium", "webkit")),
])
@pytest.mark.parametrize("width", [1360, 390])
def test_pending_restore_explains_real_server_restart(width, scenario, engine, tx, headline, tmp_path):
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1")
    playwright = pytest.importorskip("playwright.sync_api")
    unverified = scenario == "git_unverified"
    status = dict(GIT_UNVERIFIED_STATUS) if unverified else {
        "managed": True, "check_ok": None, "available": False,
        "current_version": "7.5.1", "current_sha": "a" * 40, "warnings": [], "update_tx": {"active": True, **tx},
    }
    if scenario in {"held", "healthy"}:
        # Same resolver, generation and retained operation on both sides. Only the hold changes.
        status["update_progress"] = {"operation_id": "op-resolver", "tx_attempt_id": ASSISTED["attempt_id"],
                                     "result": "assisted_started", "outcome": "", "current_generation": False,
                                     "active": False}
    offer = {**status, "current_sha": "a" * 40, "latest_sha": "b" * 40, "checked_target_sha": "b" * 40,
             "latest_version": "7.5.2", "checked_at": "2026-12-06T12:00:00Z", "check_ok": True,
             "available": True, "safe_to_apply": True, "local_changes": "absent", "warnings": []}
    visible_status = offer if unverified else status

    app_script = '<script type="module" src="/static/app.js"></script>'
    index = (WEB / "index.html").read_text(encoding="utf-8")
    assert index.count(app_script) == 1
    html = index.replace(app_script, BOOT).encode("utf-8")

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/fixture":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(html)
            else:
                self.path = self.path.removeprefix("/static")
                super().do_GET()

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    origin = f"http://127.0.0.1:{server.server_port}"
    requested, refused, errors = [], [], []

    def respond(route):
        url = urlsplit(route.request.url)
        if (url.scheme, url.netloc) != ("http", f"127.0.0.1:{server.server_port}"):
            route.abort()
            return
        if not url.path.startswith("/api/"):
            route.continue_()
            return
        request = (route.request.method, url.path)
        requested.append(request)
        if request == ("GET", "/api/update/status"):
            body = visible_status
        elif request == ("POST", "/api/update/check"):
            body = status if unverified else {**status, "check_ok": True}
        elif request[0] == "GET" and not url.path.startswith("/api/update/"):
            body = {"commits": [], "tags": []}
        else:
            refused.append(request)
            route.abort()
            return
        route.fulfill(content_type="application/json", body=json.dumps(body))

    expect = playwright.expect
    try:
        with playwright.sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": width, "height": 900}, has_touch=width < 980)
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/*", respond)
                page.goto(f"{origin}/fixture")
                panel = page.locator("#dashboard-panel-updates")
                summary = panel.locator("#updates-summary")
                hint = panel.locator("#updates-hint")
                primary = panel.locator("#btn-update-primary")
                update = panel.get_by_role("button", name="Update to 7.5.2", exact=True)
                if unverified:
                    expect(update).to_be_visible()
                    visible_status = status
                    page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                expect(summary).to_be_visible()
                expect(summary).to_have_text(headline)
                expect(hint).to_be_visible()
                expect(panel.locator("#btn-update-check")).to_be_hidden()
                expect(panel.locator("#updates-attempt-restore")).to_be_hidden()
                expect(panel.locator("#btn-update-replace")).to_be_disabled()
                for name in ("Restart now", "Apply update", "Restore", "Restore previous version"):
                    expect(panel.get_by_role("button", name=name, exact=True)).to_have_count(0)
                if scenario in {"held", "healthy"}:
                    expect(panel.locator("#updates-attempt")).to_be_visible()
                    attempt = panel.locator("#updates-attempt-headline")
                    if scenario == "held":
                        expect(hint).to_have_text(RETRY)
                        expect(panel.get_by_text(RETRY, exact=True)).to_have_count(1)
                        expect(panel.get_by_text("Watch progress in chat", exact=False)).to_have_count(0)
                        # The bound attempt has the same hold, but the headline should appear only once to the reader.
                        expect(attempt).to_have_text(HELD)
                        expect(attempt).to_be_hidden()
                        expect(panel.locator("#updates-attempt-text")).to_be_hidden()
                    else:
                        expect(hint).to_have_text("Watch progress in chat (task resolver). Applying another update waits for this resolution.")
                        expect(attempt).to_have_text("A reviewed resolution owns this update.")
                        expect(attempt).to_be_visible()
                        assert "restart the server process" not in panel.inner_text()
                if unverified:
                    expect(hint).to_have_text("Check that the installation opens its own Git checkout, then try again.")
                    expect(panel.locator(".updates-recovery")).to_be_hidden()
                    expect(update).to_have_count(0)
                elif scenario != "healthy":
                    assert "restart the server process" in hint.inner_text()

                assert all(method == "GET" for method, _ in requested)
                if scenario == "healthy":
                    expect(primary).to_be_hidden()
                    expect(primary).to_have_attribute("data-action", "")
                else:
                    expect(primary).to_be_visible()
                    expect(primary).to_have_text("Check again")
                    expect(primary).to_have_attribute("data-action", "check")
                    with page.expect_response(lambda r: urlsplit(r.url).path == "/api/update/check"
                                              and r.request.method == "POST") as checked:
                        primary.click()
                    assert checked.value.ok
                    expect(summary).to_have_text(headline)
                    expect(primary).to_have_text("Check again")
                    if unverified:
                        expect(primary).to_have_attribute("data-action", "check")
                        expect(panel.locator(".updates-recovery")).to_be_hidden()
                    assert [request for request in requested if request[0] != "GET"] == [("POST", "/api/update/check")]
                assert ("GET", "/api/update/status") in requested
                image = (diagnostic_directory(tmp_path, "update-recovery", publish=True)
                         / f"update-recovery-{scenario}-{engine}-{width}.png")
                page.screenshot(path=str(image), full_page=True)
                if unverified:
                    visible_status = {**offer, "checked_at": "2026-12-06T12:05:00Z"}
                    page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                    expect(update).to_be_visible()
                assert not refused and not errors, (refused, errors)
                print(f"UPDATE_RECOVERY_SCREENSHOT={image}")
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
