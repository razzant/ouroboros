"""The one-letter journey in real Dashboard/Updates, with synthetic replies and no runtime or model starts."""
import json
import os
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from urllib.parse import urlparse

import pytest
from ouroboros.test_evidence import diagnostic_directory

pytestmark = [pytest.mark.ui_browser]
WEB = Path(__file__).resolve().parents[1] / "web"
BOOT = """<script type="module">
import {initDashboard} from '/static/modules/dashboard.js';
import {initUpdates} from '/static/modules/updates.js';
document.querySelectorAll('[data-nav-page]').forEach(node=>node.classList.toggle('active',node.dataset.navPage==='dashboard'));
const state={activePage:'dashboard',dashboardActiveSubtab:'updates'};
const dashboard=initDashboard({state}); dashboard.page.classList.add('active');
const handlers=new Map();
window.__wsHandlers=handlers;
const ws={on(type,fn){handlers.set(type,fn);return()=>handlers.delete(type);},isConnected:()=>true};
initUpdates({mount:document.getElementById('dashboard-panel-updates'),state,ws});
dashboard.activateTab('updates');
</script>"""


@pytest.mark.parametrize(("engine", "width"), [("chromium", 1044), ("webkit", 390)])
def test_next_update_description_is_scoped_to_its_offer(engine, width, tmp_path):
    output = diagnostic_directory(tmp_path, "update-letter", publish=True)
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1")
    playwright = pytest.importorskip("playwright.sync_api")
    a, b, c, d = (value * 40 for value in "abcd")
    feed = {"update_channel": "development", "target_ref": "managed/ouroboros"}
    installed, earlier, offered = (
        {**feed, "base_sha": start, "target_sha": end} for start, end in ((a, b), (b, c), (b, d))
    )

    def saved(key, label, relation, revision):
        return {"state": "ready", "relation": relation, "description_current": relation == "pending", "revision": revision,
                "key": key, "text": label, "written_at": "2026-11-30T10:10:00Z", "author_version": "7.5.1"}

    def status(target, letter, request=None, inside=False):
        checked = {**feed, "base_sha": b, "target_sha": target} if target else None
        return {**feed, "managed": True, "check_ok": True, "available": bool(target),
                "safe_to_apply": bool(target), "current_version": "7.5.1", "latest_version": "7.5.2",
                "current_sha": b, "running_sha": b, "latest_sha": target, "checked_target_sha": target or b,
                "checked_at": "2026-11-30T10:20:00Z", "warnings": [], "update_tx": {"active": False},
                "letter": {**letter, "checked_key": checked, "request": request, "target_in_offer": inside}}

    old = saved(installed, "Описание уже установленной версии", "applied", 1)
    previous = saved(earlier, "Описание первого предложения", "superseded", 2)
    exact = saved(offered, "Описание всего следующего обновления", "pending", 3)
    # D's check judged C inside its whole range (`target_in_offer`): the package C grew into D on the same branch.
    grown = True
    request_c = {"task_id": "writer-c", "key": earlier, "mode": "write", "status": "scheduled", "saved": False,
                 "revision_at_request": 1}
    request_d = {"task_id": "writer-d", "key": offered, "mode": "write", "status": "scheduled", "saved": False,
                 "revision_at_request": 2, "replaces_revision": 2}
    current = {"status": status("", old), "checked": None, "preflight_letter": None}
    held, checks, posts = [], [], []

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            if self.path == "/fixture":
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                html = (WEB / "index.html").read_text(encoding="utf-8").replace(
                    '<script type="module" src="/static/app.js"></script>', BOOT)
                self.wfile.write(html.encode("utf-8"))
            else:
                self.path = self.path.removeprefix("/static")
                super().do_GET()

    def respond(route):
        path = urlparse(route.request.url).path
        if path == "/api/update/description":
            assert route.request.method == "POST" and json.loads(route.request.post_data) == {"mode": "latest"}
            posts.append(route.request.post_data_json)
            held.append(route)
            return
        if path == "/api/update/check":
            checks.append(route.request.method)
            current["status"] = current["checked"]
        if path in ("/api/update/status", "/api/update/check"):
            body = current["status"]
        elif path == "/api/update/preflight":
            body = {"merge_plan": {**offered, "available": True, "kind": "clean", "auto_mergeable": True,
                                   "recommended_strategy": "auto_merge", "local_dirty_count": 0},
                    "letter": current["preflight_letter"]}
        else:
            assert path != "/api/update/apply", "cancelling a confirmation must not apply"
            body = {"commits": [], "tags": []}
        route.fulfill(content_type="application/json", body=json.dumps(body))

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": width, "height": 900}, has_touch=width < 980)
                errors = []
                page.on("pageerror", lambda error: errors.append(str(error)))
                page.route("**/api/**", respond)

                def wait_held():  # the press reached the server: its one request is held here
                    for _ in range(100):
                        if held:
                            assert len(held) == 1
                            return
                        page.wait_for_timeout(50)
                    raise AssertionError("the press sent no request")

                def refresh(snapshot):
                    current["status"] = snapshot
                    with page.expect_response("**/api/update/status") as refreshed:
                        page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                    refreshed.value.finished()

                def dismiss_notice(message):
                    notice = page.locator(".toast").filter(has_text=message)
                    notice.get_by_role("button", name="Dismiss notice").click()
                    expect(notice).to_be_hidden()

                def answer_queued(request, snapshot):
                    wait_held()
                    current["status"] = snapshot
                    held.pop().fulfill(json={"status": "queued", "task_id": request["task_id"], "key": request["key"],
                                            "checked_key": request["key"], **{name: request[name]
                                            for name in ("replaces_revision",) if name in request}})

                expect = playwright.expect
                page.goto(f"http://127.0.0.1:{server.server_port}/fixture")
                body = page.locator("#updates-letter-body")
                note = page.locator("#updates-letter-note")
                date = page.locator("#updates-letter-meta")
                action = page.locator("#updates-letter-action")
                rewrite = page.locator("#updates-letter-rewrite")
                primary = page.locator("#btn-update-primary")
                dialog = page.get_by_role("dialog")
                expect(body).to_have_text(old["text"])
                expect(date).to_be_visible()
                assert not posts and not checks

                # A passive read discovers C. Its legacy failed rewrite belongs to B..C; the kept prose is A..B.
                failed_letter = {**old, "state": "failed", "latest_failed_key": earlier,
                                 "failed_at": "2026-11-30T10:17:00Z",
                                 "error_text": "Configured model capacity unavailable."}
                failed_offer = status(c, failed_letter)
                details = page.locator("#updates-letter-details summary")
                provenance = page.locator("#updates-letter-provenance")
                error = page.locator("#updates-letter-error")
                hint = page.locator("#updates-hint")

                def installed_is_hidden():
                    expect(body).to_be_hidden()
                    expect(date).to_be_hidden()
                    expect(rewrite).to_be_hidden()
                    expect(provenance).not_to_contain_text("aaaaaaaa")

                # Nothing is on offer: a Check and describe whose check fails leaves the installed text readable;
                # the next press that completes finds nothing new and no longer says the failure.
                expect(primary).to_have_text("Check and describe")
                primary.click()
                wait_held()
                held.pop().fulfill(json={"status": "check_failed", "checked_key": None, "update": {
                    **status("", old), "check_ok": False, "warnings": ["fetch_error:offline"]}})
                expect(hint).to_have_text("The last check failed: fetch_error:offline")
                expect(primary).to_have_text("Check and describe")
                expect(body).to_have_text(old["text"])
                expect(date).to_be_visible()
                primary.click()
                wait_held()
                held.pop().fulfill(json={"status": "no_update", "checked_key": None, "update": status("", old)})
                dismiss_notice("No new update to describe.")
                expect(hint).to_be_hidden()
                expect(body).to_have_text(old["text"])

                refresh(failed_offer)
                expect(action).to_have_text("Check and describe")
                installed_is_hidden()
                expect(note).to_contain_text("Refresh failed")
                details.click()
                expect(error).to_contain_text("bbbbbbbb → cccccccc")
                expect(error).to_contain_text("Configured model capacity unavailable.")
                details.click()
                assert posts == [{"mode": "latest"}] * 2 and not checks

                action.click()
                expect(action).to_have_text("Checking…")
                expect(action).to_be_disabled()
                expect(primary).to_have_text("Update to 7.5.2")
                expect(primary).to_be_enabled()
                installed_is_hidden()
                wait_held()
                failure = {**status("", old), "check_ok": False, "warnings": ["fetch_error:offline"]}
                held.pop().fulfill(json={"status": "check_failed", "update": failure, "checked_key": None})
                expect(hint).to_have_text("The last check failed: fetch_error:offline")
                expect(action).to_have_text("Check and describe")
                expect(action).to_be_enabled()
                expect(primary).to_have_text("Update to 7.5.2")
                expect(primary).to_be_enabled()
                installed_is_hidden()

                # A subsequent WS-triggered status read cannot restore A..B or erase the failed press.
                refresh(failed_offer)
                expect(hint).to_have_text("The last check failed: fetch_error:offline")
                expect(primary).to_have_text("Update to 7.5.2")
                expect(primary).to_be_enabled()
                expect(action).to_have_text("Check and describe")
                installed_is_hidden()
                assert posts == [{"mode": "latest"}] * 3 and not checks

                action.click()
                answer_queued(request_c, status(c, old, request_c))
                expect(note).to_contain_text("waiting to run")
                expect(hint).to_be_hidden()
                expect(action).to_have_text("Check")
                current["checked"] = status(d, old, {**request_c, "status": "running"})
                action.click()
                expect(note).to_contain_text("writing the description of bbbbbbbb → cccccccc")
                assert checks == ["POST"] and posts == [{"mode": "latest"}] * 4

                # C was pinned by its own press and saved late. While D's check has not judged C inside D (as on a
                # rewritten branch), nothing proves C is part of D: its text hides like an unrelated one.
                refresh(status(d, previous, {**request_c, "status": "completed", "saved": True}))
                expect(body).to_be_hidden()
                expect(note).to_have_text("No description of this update yet.")
                expect(action).to_have_text("Check and describe")
                # D's check judged C inside its range: the finished text of C reads as part of D.
                previous_d = status(d, previous, {**request_c, "status": "completed", "saved": True}, grown)
                refresh(previous_d)
                expect(body).to_have_text(previous["text"])
                expect(note).to_have_text("This description covers an earlier update (bbbbbbbb → cccccccc); "
                                          "changes found since are not in it.")
                expect(action).to_have_text("Update description")
                page.screenshot(path=str(output / f"earlier-{engine}-{width}.png"), full_page=True)
                current["preflight_letter"] = {**previous, "description_current": True}
                primary.click()
                expect(dialog).to_contain_text("No description is available for this exact preflight range.")
                expect(dialog).not_to_contain_text(previous["text"])
                dialog.get_by_role("button", name="Cancel", exact=True).click()
                expect(body).to_have_text(previous["text"])

                # The passive GET succeeded in HTTP, but Git status failed. The local writer's Pause is fresh.
                unread_git = {**status("", previous, {**request_c, "stop_state": "held"}), "check_ok": None,
                              "checked_at": None, "checked_target_sha": "", "warnings": ["status_error:fixture"]}
                unread_git["letter"]["text"] = "Local text whose range is not known to be on offer."
                refresh(unread_git)
                expect(body).to_have_text(previous["text"])
                expect(note).to_contain_text("is on hold")
                expect(page.locator("#updates-letter-label")).to_have_text("Saved description")
                expect(primary).to_have_attribute("data-action", "check")
                expect(rewrite).to_be_hidden()
                refresh(previous_d)
                expect(action).to_have_text("Update description")

                # An explicit replacement hides C while its single latest request is unresolved.
                action.click()
                expect(body).to_be_hidden()
                expect(note).to_contain_text("Checking the official channel")
                wait_held()
                held.pop().fulfill(status=503, json={"reason": "record_busy", "error": "No author was requested."})
                expect(note).to_contain_text("Could not request a description")
                expect(note).to_contain_text("covers an earlier update (bbbbbbbb → cccccccc)")
                expect(body).to_have_text(previous["text"])
                expect(action).to_be_enabled()

                # The check finds D while another window's writer rewrites C itself. The press asked nothing new: the
                # unread status keeps C as last shown, with no control of its own; the receipt is not the status read.
                older_writer = {**request_c, "task_id": "rewrite-c", "mode": "rewrite", "status": "running",
                                "revision_at_request": 2}
                action.click()
                expect(body).to_be_hidden()
                wait_held()
                page.route("**/api/update/status",
                           lambda route: route.fulfill(status=503, json={"error": "status unavailable"}), times=1)
                held.pop().fulfill(json={"status": "writing", "task_id": older_writer["task_id"], "key": earlier,
                                        "checked_key": offered, "update": status(d, previous, older_writer, grown)})
                expect(note).to_contain_text("Current status could not be refreshed.")
                expect(note).not_to_contain_text("is writing")
                expect(page.locator('#updates-letter-task [data-open-task="rewrite-c"]')).to_be_visible()
                expect(body).to_have_text(previous["text"])
                expect(page.locator("#updates-letter-label")).to_have_text("Saved description")
                expect(date).to_be_visible()
                expect(rewrite).to_be_hidden()
                expect(action).to_be_hidden()
                expect(primary).to_have_attribute("data-action", "check")
                expect(page.locator("#btn-update-replace")).to_be_disabled()

                # A readable status after that writer ends gives C back its own action.
                refresh(status(d, previous, {**older_writer, "status": "failed"}, grown))
                expect(body).to_have_text(previous["text"])
                expect(action).to_have_text("Update description")
                expect(action).to_be_enabled()
                action.click()
                answer_queued(request_d, status(d, previous, request_d, grown))
                expect(note).to_contain_text("waiting to run")
                expect(body).to_be_hidden()
                refresh(status(d, previous, {**request_d, "stop_state": "held"}, grown))
                expect(note).to_contain_text("task is on hold")
                expect(body).to_be_hidden()
                settled = status(d, exact, {**request_d, "status": "completed", "saved": True})
                settled["letter"]["checked_key"] = earlier  # The live offer advanced even though its facts did not save.
                refresh(settled)
                expect(body).to_have_text(exact["text"])
                assert posts == [{"mode": "latest"}] * 7 and checks == ["POST"]

                current["preflight_letter"] = exact
                primary.click()
                expect(dialog.locator("[data-confirm-content]")).to_contain_text(exact["text"])
                expect(dialog).not_to_contain_text(previous["text"])
                dialog.get_by_role("button", name="Cancel", exact=True).click()
                expect(body).to_have_text(exact["text"])

                # Rechecking the same exact range reuses its saved text; it neither buys a writer nor remounts prose.
                expect(action).to_have_text("Check and describe")
                page.evaluate("window.savedBody=document.querySelector('#updates-letter-body').firstChild")
                action.click()
                expect(action).to_have_text("Checking…")
                expect(primary).to_be_enabled()
                assert page.evaluate("window.savedBody===document.querySelector('#updates-letter-body').firstChild")
                wait_held()
                held.pop().fulfill(json={"status": "current", "key": offered, "checked_key": offered, "update": settled})
                dismiss_notice("Description is up to date.")
                expect(hint).to_be_hidden()
                expect(body).to_have_text(exact["text"])
                assert page.evaluate("window.savedBody===document.querySelector('#updates-letter-body').firstChild")
                assert posts == [{"mode": "latest"}] * 8 and checks == ["POST"]
                page.screenshot(path=str(output / f"exact-{engine}-{width}.png"), full_page=True)
                assert page.evaluate("document.documentElement.scrollWidth<=document.documentElement.clientWidth")
                assert errors == []
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
