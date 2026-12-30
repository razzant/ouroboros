"""Real Updates controls on desktop/mobile engines, backed only by synthetic HTTP replies."""

from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from threading import Thread
from urllib.parse import urlparse

import pytest

from ouroboros.test_evidence import diagnostic_directory
from tests.test_update_letter_browser import BOOT, WEB
from tests.ui_console_errors import PageErrors

pytestmark = [pytest.mark.ui_browser]


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
@pytest.mark.parametrize("width", [1360, 390])
def test_apply_discloses_before_post_and_applied_card_restores_locally(engine, width, tmp_path):
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("Set OUROBOROS_RUN_UI_SMOKE=1")
    playwright = pytest.importorskip("playwright.sync_api")
    base, target = "a" * 40, "b" * 40
    status = {"managed": True, "check_ok": True, "available": True, "safe_to_apply": True,
              "current_sha": base, "latest_sha": target, "warnings": [], "update_tx": {"active": False}}
    plan = {"base_sha": base, "target_sha": target, "available": True,
            "kind": "clean", "auto_mergeable": True, "local_dirty_count": 0}
    pin = {"action": "replace", "direction": "forward", "serving": {"version": "4.5.0"},
           "target": {"version": "4.6.0"}}
    effects = {"target_sha": target, "engine": pin, "replacement_engine": pin,
               "active_work": {"status": "unknown", "total": None},
               "runtime": {"installed": {"python": "3.10.19", "sqlite": "3.50.4"},
                           "bundle": {"python": "3.10.22", "sqlite": "3.53.1"}}}
    preflight = {"merge_plan": plan, "effects": effects}
    calls, impact_queries = [], []
    # Restore's engine paragraph is the server's sentence (engine_pin_policy.engine_pin_lines), never Apply's lines.
    records_said = ["That version cannot read the saved model and tool calls of 4,100 finished tasks until you update again: "
                    "they are compressed. Nothing is lost."]
    engine_said = ["Claudexor 4.6.1 is serving now. The selected version pins the older 4.5.0, so 4.6.1 keeps serving.",
                   "Main runs on this engine, so Main does not answer while it cannot start."]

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
        calls.append((path, route.request.post_data))
        body = {"commits": [], "tags": []}
        if path == "/api/update/status":
            body = status
        elif path == "/api/update/preflight":
            body = preflight
        elif path == "/api/update/remote-impact":
            impact_queries.append(urlparse(route.request.url).query)
            body = {"target": base, "supported": True, "lines": [], "engine": {"lines": engine_said},
                    "records": {"lines": records_said}}
            if plan["kind"] == "conflicting":
                body.update(target=target, supported=False, lines=["build-box: running sessions stop"])
        elif path == "/api/update/apply" and route.request.post_data_json["strategy"] == "assisted":
            body = {"status": "assisted_started", "task_id": "resolver"}
        elif path in {"/api/update/apply", "/api/git/rollback"}:
            body = {"status": "ok", "restarting": True, "message": "Nothing was pushed."}
        route.fulfill(content_type="application/json", body=json.dumps(body))

    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with playwright.sync_playwright() as pw:
            if engine == "webkit" and not Path(pw.webkit.executable_path).is_file():
                pytest.skip(f"{engine} is not installed in the test interpreter")
            browser = getattr(pw, engine).launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": width, "height": 844 if width == 390 else 900},
                                        is_mobile=width == 390, has_touch=width == 390)
                errors = PageErrors(page, engine)
                page.route("**/api/**", respond)
                url = f"http://127.0.0.1:{server.server_port}/fixture"
                for button, strategy in [("#btn-update-primary", "auto_merge"), ("#btn-update-replace", "replace")]:
                    page.goto(url)
                    if strategy == "replace":
                        page.locator(".updates-recovery summary").click()
                    page.locator(button).click()
                    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
                    dialog.wait_for()
                    text = dialog.inner_text()
                    assert dialog.locator("[data-confirm-alternative]").count() == 0
                    if strategy == "replace":
                        assert "If the local branch" in text and "rescue copy" in text and "staged version can be lost" in text
                        _reconnect_during_question(page, dialog, status)
                    for fact in ["Running tasks stop and continue by themselves after the restart",
                                 "Tasks already paused or held stay so until they are resumed",
                                 "4.5.0 → 4.6.0", "end all its active runs", "work: unknown",
                                 "forward-only", "3.10.19", "3.50.4", "3.10.22", "3.53.1"]:
                        assert fact in text
                    assert engine_said[0] not in text, "Apply and Replace keep their own engine paragraph"
                    assert (records_said[0] in text) == (strategy == "replace"), "a merge keeps what reads the saved calls"
                    assert impact_queries and "engine=1" not in impact_queries[-1], "Update pays no engine handshake"
                    before = len([path for path, _body in calls if path == "/api/update/apply"])
                    dialog.get_by_role("button", name="Cancel", exact=True).click()
                    assert len([path for path, _body in calls if path == "/api/update/apply"]) == before
                    if strategy == "auto_merge":
                        # A clean merge between commits says nothing about restoring working files.
                        status.update(safe_to_apply=False, local_changes="absent", dirty=True, dirty_count=3)
                        plan["local_dirty_count"] = 3
                        page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
                        playwright.expect(page.locator("#updates-hint")).to_contain_text("may cause conflicts")
                    page.locator(button).click()
                    dialog.wait_for()
                    if strategy == "auto_merge":
                        assert "Git stashes 3 uncommitted file(s). Restoring them after restart may cause conflicts." in dialog.inner_text()
                        assert not dialog.locator("[data-confirm-alternative]").count()
                    output = diagnostic_directory(tmp_path, "update-effects", publish=True) / f"{strategy}-{engine}-{width}.png"
                    page.screenshot(path=str(output), full_page=True)
                    print(f"UPDATE_EFFECTS_SCREENSHOT={output}")
                    dialog.locator("[data-confirm-ok]").click()
                    page.wait_for_function("document.querySelector('#btn-update-primary').textContent.includes('Restart')")
                    posted = [json.loads(body) for path, body in calls if path == "/api/update/apply"]
                    assert len(posted) == before + 1 and posted[-1]["strategy"] == strategy
                    assert posted[-1]["expected_base_sha"] == base and posted[-1]["expected_target_sha"] == target
                status.update(available=False, current_sha=target, update_progress={
                    "operation_id": "applied", "active": False, "outcome": "applied", "base_sha": base})
                page.goto(url)
                page.locator("#updates-attempt-restore").click()
                dialog = page.locator('[role="dialog"]:not(#place-window):visible')
                text = dialog.inner_text()
                assert "Nothing will be pushed" in text and "Engine data cannot be downgraded" not in text
                assert f"Claudexor on this computer after this change\n{engine_said[0]}\n{engine_said[1]}" in text, \
                    "Restore names both versions under their heading before the press"
                assert records_said[0] in text, "the calls that version cannot read"
                assert "engine=1" in impact_queries[-1], "Restore alone asks for this computer's engine"
                for apply_only in ("Running tasks stop", "3.10.19", "Currently active engine work"):
                    assert apply_only not in text
                assert not any(path == "/api/git/rollback" for path, _body in calls)
                dialog.locator("[data-confirm-ok]").click()
                page.wait_for_function("document.querySelector('#btn-update-primary').disabled")
                assert [json.loads(body) for path, body in calls if path == "/api/git/rollback"] == [
                    {"target": base, "label": "the version before this update"}], "the commit, named as it was shown"
                assert page.evaluate("document.documentElement.scrollWidth <= document.documentElement.clientWidth")
                _conflict_choices(page, url, status, preflight, calls, engine, width, output.parent)
                assert not errors.unexpected(), errors
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _reconnect_during_question(page, dialog, status, *, focus=None):
    from playwright.sync_api import expect

    # Hold the reconnect read open. Neither a stray click nor the returned status can submit the question.
    pending = []
    page.route("**/api/update/status", lambda route: pending.append(route), times=1)
    actions = dialog.locator("[data-confirm-ok], [data-confirm-alternative]").all()
    cancel = dialog.locator("[data-confirm-cancel]")
    original = dialog.element_handle()
    if focus is not None:
        focus.focus()
    with page.expect_request("**/api/update/status"):
        page.evaluate("window.__wsHandlers.get('open')({previouslyConnected:true})")
    expect(cancel).to_be_enabled()
    expect(dialog if focus is not None else cancel).to_be_focused()
    for button in actions:
        expect(button).to_be_disabled()
        button.evaluate("b => b.dispatchEvent(new MouseEvent('click', {bubbles: true}))")
    pending[0].fulfill(json=status)
    for button in actions:
        expect(button).to_be_enabled()
    assert original.evaluate("dialog => dialog.isConnected")
    expect(focus if focus is not None else cancel).to_be_focused()


def _conflict_choices(page, url, status, preflight, calls, engine, width, output):
    from playwright.sync_api import expect

    plan = preflight["merge_plan"]
    pins = {"expected_base_sha": plan["base_sha"], "expected_target_sha": plan["target_sha"]}
    status.update(available=True, update_channel="stable", current_sha=plan["base_sha"], current_version="7.13.3", latest_version="7.14.8",
                  local_changes="present", ahead=3, dirty=True, dirty_count=2, safe_to_apply=False, update_progress={})
    matches = [
        {"kind": "patch", "sha": "d7448760" + "f" * 32, "subject": "Make web test dates locale-independent"},
        {"kind": "subject_time", "sha": "28f5bdd8" + "1" * 32, "official_sha": "1868d620" + "2" * 32,
         "subject": "Set manual prices for models outside the catalog"},
    ]
    plan.update(kind="conflicting", auto_mergeable=False, recommended_strategy="assisted", local_dirty_count=2,
                code_conflict_paths=[f"src/file{i}.py" for i in range(17)],
                duplicate_local_commits={"scan": "ok", "matches": matches})
    key = {"base_sha": plan["base_sha"], "target_sha": plan["target_sha"]}
    preflight.update(letter={"key": key, "description_current": True, "text": "Set custom prices in **Settings**."},
                     qualification={**key, "commits": [{"sha": "f" * 40, "subject": "Incoming change"}]})
    preflight["effects"]["engine"] = {**preflight["effects"]["engine"], "action": "keep"}
    calls.clear()
    page.goto(url)
    page.evaluate("""async () => {
        const {createLayerStack} = await import('/static/modules/layers.js');
        window.layers = createLayerStack({shell: true});
    }""")
    dialog = page.locator('[role="dialog"]:not(#place-window):visible')
    primary = page.locator("#btn-update-primary")
    recovery = page.locator("#btn-update-replace")
    alternate = dialog.locator("[data-confirm-alternative]")
    cancel = dialog.locator("[data-confirm-cancel]")
    confirm = dialog.locator("[data-confirm-ok]")

    def posts():
        return [json.loads(body) for path, body in calls if path == "/api/update/apply"]

    def shot(name):
        expect(page.locator("html")).to_have_attribute("data-theme", name.split("-")[-1])
        page.screenshot(path=str(output / f"{name}-{engine}-{width}.png"))
        assert dialog.evaluate("""d => [d, ...d.querySelectorAll('.ui-modal-body, [data-confirm-content], .ui-modal-actions')]
            .every(el => el.scrollWidth <= el.clientWidth + 1) && [...d.querySelectorAll('button')].every(el => {
                const r = el.getBoundingClientRect();
                return r.left >= 0 && r.right <= innerWidth && r.bottom <= innerHeight
                    && el.scrollWidth <= el.clientWidth + 1 && el.scrollHeight <= el.clientHeight + 1
                    && (!matchMedia('(pointer: coarse)').matches || r.height >= 44);
            })""")

    def ready():
        expect(dialog).to_have_count(0)
        expect(primary).to_be_enabled()
        expect(recovery).to_be_enabled()

    for theme in ("light", "dark"):
        page.emulate_media(color_scheme=theme)
        expect(page.locator("html")).to_have_attribute("data-theme", theme)
        primary.click()
        expect(cancel).to_be_focused()
        expect(confirm).to_have_text("Start reviewed resolution")
        expect(alternate).to_have_class("btn btn-default")
        assert alternate.get_attribute("data-primary") is None
        expect(dialog.locator(".updates-letter-body strong")).to_have_text("Settings")
        expect(dialog.locator(".confirm-dialog-details")).to_contain_text("Incoming change")
        text = dialog.inner_text()
        for fact in ("Files with conflicts: 17", "model quota or API budget", "commits missing from this list", "matches in official history: 2",
                     "Git stashes 2 uncommitted file(s). Restoring them after restart may cause conflicts.",
                     "d7448760", matches[0]["subject"], "Git ignores whitespace",
                     "28f5bdd8", matches[1]["subject"], "author time only", "keeps the serving engine", "build-box"):
            assert fact in text, fact
        assert "cannot read the saved" not in text, "a merge keeps what reads the saved calls"
        shot(f"conflict-{theme}")
        if theme == "dark":
            _reconnect_during_question(page, dialog, status, focus=alternate)
        start = alternate.bounding_box()
        reads = list(calls)
        if theme == "light":
            page.keyboard.press("Alt+Shift+Tab" if engine == "webkit" else "Shift+Tab")
            expect(alternate).to_be_focused()
            page.keyboard.press("Enter")
        else:
            alternate.tap() if width == 390 else alternate.click()
        expect(confirm).to_have_text("Replace checkout")
        expect(confirm).to_have_class("btn btn-danger")
        expect(cancel).to_be_focused()
        end = confirm.bounding_box()
        assert start["x"] + start["width"] < end["x"], (start, end)
        for fact in ("aaaaaaaa → bbbbbbbb", "all local work", "commits with no match", "rescue copy", "working files",
                     "staged version can be lost", "If the local branch", "end all its active runs", "build-box",
                     "cannot read the saved model and tool calls"):
            assert fact in dialog.inner_text()
        assert reads == calls, "the same preflight and remote effects, no second read or Apply"
        shot(f"replace-{theme}")
        if theme == "dark":
            _reconnect_during_question(page, dialog, status, focus=confirm)
        page.keyboard.press("Enter" if theme == "light" else "Escape")
        ready()
        assert not posts()

    # A title is literal even when it resembles a control. A short preview must not hide the second kind.
    long_title = '<button data-confirm-ok>Settings</button>' + 'Z' * 180
    matches[:0] = [dict(matches[0], sha=str(i) * 40, subject=long_title) for i in range(3)]
    plan["duplicate_local_commits"].update(scan="partial", omitted=7)
    primary.click()
    history = dialog.locator(".updates-conflicts")
    expect(history).to_contain_text("Only part")
    assert long_title not in history.inner_text() and not history.locator("button").count()
    assert "not shown: 7" in history.inner_text() and "28f5bdd8" in history.inner_text()
    summary = history.locator("summary")
    summary.click()
    assert history.inner_text().count(matches[-1]["subject"]) == 1
    assert history.inner_text().count("Matching patches") == 1
    assert long_title in history.inner_text() and "1868d620" in history.inner_text()
    shot("partial-dark")
    summary.click()
    assert long_title not in history.inner_text() and "28f5bdd8" in history.inner_text()
    assert page.evaluate("window.layers.back('host-back')")
    ready()

    # A newer question owns the modal even if an event from the retired control arrives late.
    plan["duplicate_local_commits"] = {"scan": "unavailable", "matches": []}
    primary.click()
    expect(history).to_contain_text("Could not compare")
    alternate.evaluate("""async button => {
        const {openConfirmDialog} = await import('/static/modules/confirm_dialog.js');
        openConfirmDialog({title:'A newer question'});
        button.click();
    }""")
    expect(dialog.locator("h3")).to_have_text("A newer question")
    cancel.click()
    ready()
    assert not posts()

    # Two presses at the same spot used to open AND confirm Replace. A press in empty space
    # can move focus off Cancel, but never to the destructive action. Back still dismisses it.
    primary.click()
    start = alternate.bounding_box()
    x, y = start["x"] + start["width"] * .75, start["y"] + start["height"] / 2
    if width == 390:
        page.touchscreen.tap(x, y)
        page.touchscreen.tap(x, y)
    else:
        page.mouse.dblclick(x, y)
    expect(confirm).to_have_text("Replace checkout")
    expect(confirm).not_to_be_focused()
    assert not posts()
    assert page.evaluate("window.layers.back('host-back')")
    ready()
    assert not posts()

    # A passive read invalidates either question. A late event on the old button cannot use its old plan.
    original = dict(status)
    for i, change in enumerate(({"managed_by_deployment": "Managed elsewhere"}, {"current_sha": "e" * 40},
                                {"warnings": ["git_checkout_unverified:unread"]}, {"warnings": ["status_error:unread"]},
                                {"update_channel": "qa"}, {"update_tx": {"active": True, "phase": "assisted_resolution"}})):
        primary.click()
        if i % 2:
            alternate.click()
            expect(confirm).to_have_text("Replace checkout")
        old = confirm.element_handle()
        status.update(change)
        if i in (0, 1, 3):
            page.evaluate("window.__wsHandlers.get('open')({previouslyConnected:true})")
        else:
            page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
        expect(dialog).to_have_count(0)
        old.evaluate("button => button.click()")
        status.clear()
        status.update(original, ahead=10 + i)
        page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
        expect(page.locator("#updates-facts")).to_contain_text(f"{10 + i} local")
        ready()
        assert not posts()

    plan.pop("duplicate_local_commits")
    primary.click()
    expect(history).to_contain_text("Could not compare")
    confirm.click()
    ready()
    assert posts() == [{"strategy": "assisted", **pins}]

    plan["duplicate_local_commits"] = {"scan": "ok", "matches": []}
    primary.click()
    expect(history).to_contain_text("No matches found")
    alternate.click()
    expect(confirm).to_have_text("Replace checkout")
    expect(recovery).to_be_disabled()
    held = []
    page.route("**/api/update/apply", lambda route: held.append(route), times=1)
    with page.expect_request("**/api/update/apply"):
        confirm.evaluate("button => { button.click(); button.click(); }")
    status.update(ahead=7)
    page.evaluate("window.__wsHandlers.get('update_progress_changed')()")
    expect(page.locator("#updates-facts")).to_contain_text("7 local")
    expect(primary).to_be_disabled()
    expect(recovery).to_be_disabled()
    assert len(held) == 1 and held[0].request.post_data_json == {"strategy": "replace", "confirm_recovery": True, **pins}
    held[0].fulfill(json={"status": "ok", "restarting": True})
    expect(primary).to_have_text("Restarting…")
    assert posts() == [{"strategy": "assisted", **pins}], "only the one explicit merge, no extra Apply"
