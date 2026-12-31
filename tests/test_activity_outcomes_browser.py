"""Dashboard → Activity shows a known outcome first, over real rows, census and queue.

The rows come from the actual pipeline writer (``_store_task_result``) and the real
queue publication; the page loads the production Activity module and stylesheets
against routes that call the gateway's own queue and census readers. Control POSTs
are answered at the route (Stop and Resume keep their own server suites): what is
checked here is that a click or key on a row reaches that row's endpoint with the
same arguments it always sent, and that partial or failed reads keep the queue's rows
without inventing activity. Screenshots (light and dark, desktop and narrow, per engine) go to
``OUROBOROS_UI_EVIDENCE_DIR`` before anything is asserted, so a failing run still
leaves its picture.
"""
from __future__ import annotations

import json
import os
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from types import SimpleNamespace

import pytest

from tests._budget_pause_exact_helpers import _install_queue
from tests._work_projection_shared import state_fields, with_work_fields

pytestmark = [pytest.mark.ui_browser]
WEB = Path(__file__).resolve().parents[1] / "web"
HTML = """<!doctype html><html lang="en" class="ouro-ui"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<script src="/theme.js"></script>
<link rel="stylesheet" href="/ui.css"><link rel="stylesheet" href="/style.css">
<link rel="stylesheet" href="/model_wait.css"></head><body>
<div class="dashboard-shell"><div class="dashboard-panels">
<section class="dashboard-panel active" id="activity"></section></div></div>
<script type="module">
import {initActivity} from '/modules/activity.js';
document.documentElement.dataset.theme = new URLSearchParams(location.search).get('theme') || 'dark';
window.activity = initActivity({mount: document.getElementById('activity'), ws: {send() {}}});
await window.activity.refresh();
window.ready = true;
</script></body></html>"""


def _seed(root, monkeypatch):
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.task_results import write_task_result

    queue, _state, workers = _install_queue(root, monkeypatch)
    env = SimpleNamespace(drive_root=root, repo_dir=root)
    for task_id, title, usage, text in (
        ("failed-root", "Quarterly report",
         {"rounds": 1, "execution_status": "infra_failed", "reason_code": "provider_unavailable"},
         "Preserved incomplete work."),
        ("done-root", "Release notes", {"rounds": 1}, "Release notes are ready."),
        ("sleep-root", "Answered, then asleep", {"rounds": 1}, "The digest is sent."),
    ):
        task = {"id": task_id, "type": "task", "chat_id": 1, "root_task_id": task_id, "title": title, "text": title}
        write_task_result(root, task_id, "running", root_task_id=task_id, chat_id=1, title=title)
        # The real terminal writer: the answer is stored, root post-task work is still owed.
        _store_task_result(env, task, text, usage, {"tool_calls": [], "reasoning_notes": []}, review_evidence={})
        workers.RUNNING[task_id] = {"task": task, "started_at": time.time() - 42, "attempt": 1}
    # A warm model sleep is a physical queue fact: the work projection must keep it beside the answer.
    now = time.time()
    workers.RUNNING["sleep-root"].update(started_at=now - 8 * 3600, sleep_parked_at=now - (8 * 3600 - 20 * 60))
    workers.RUNNING["sleep-root"]["owner_wait"] = {
        "state": "waiting", "reason": "sleep", "sleep": {"mode": "warm"}, "task_attempt": 1}
    child = {"id": "child-1", "type": "task", "chat_id": 1, "root_task_id": "failed-root",
             "parent_task_id": "failed-root", "delegation_role": "subagent", "title": "Collect figures"}
    write_task_result(root, "child-1", "running", root_task_id="failed-root", parent_task_id="failed-root",
                      delegation_role="subagent")
    # A resumed helper: 4 minutes since this clock's origin, the earlier runs' time carried into its execution clock.
    workers.RUNNING["child-1"] = {"task": {**child, "_execution_consumed_sec": 2 * 3600 - 240},
                                  "started_at": now - 240, "attempt": 1}
    write_task_result(root, "paused-root", "scheduled", root_task_id="paused-root", chat_id=1)
    workers.PENDING.append({"id": "paused-root", "type": "task", "chat_id": 1, "root_task_id": "paused-root",
                            "title": "Budget-paused draft", "_budget_pause": {"reason": "budget"}})
    assert queue.persist_queue_snapshot("activity outcome fixture")
    return queue, workers


def _check_activity_reflow(browser, engine, url, evidence, set_clock, carried, api, posts):
    """Press real controls while the last queue response changes the layout. All POSTs end at the test route."""
    from playwright.sync_api import expect

    stop = '[data-act="task-control"][data-id="child-1"]'
    hurry = '.task-control-menu [data-task-control="hurry"]'
    errors, details = [], []

    def route_api(route):
        if route.request.url.endswith('/api/tasks/child-1'):
            details.append(route.request.url)
        api(route)

    def open_page(width, touch):
        set_clock(0)
        page = browser.new_page(viewport={"width": width, "height": 1600}, color_scheme="dark",
                                has_touch=touch, is_mobile=touch)
        page.on("pageerror", lambda exc: errors.append(str(exc)))
        page.route("**/api/**", route_api)
        page.goto(f"{url}?theme=dark")
        page.wait_for_function("window.ready === true")
        return page, page.locator(stop), page.locator("body > .task-control-menu")

    def frames():
        page.evaluate("() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))")

    def box(locator):
        return locator.bounding_box()

    def point(locator, y_offset=None):
        b = box(locator)
        return b["x"] + b["width"] / 2, b["y"] + (b["height"] / 2 if y_offset is None else y_offset)

    def dictionary(entries, language="ru"):
        page.evaluate("""async ({language, entries}) => {
            const i18n = await import('/modules/i18n.js');
            i18n.setMissTransport(() => null);
            i18n.applyPayload({language, entries: Object.fromEntries(Object.entries(entries)
                .map(([english, text]) => [english, {text}]))});
        }""", {"language": language, "entries": entries})

    def beside(step):
        expect(menu).to_be_visible()
        t, m = box(trigger), box(menu)
        assert 3 <= m["y"] - t["y"] - t["height"] <= 5, (engine, step, t, m)

    def repaint(consumed=None, *, failed=False, before_queue_reply=None):
        # Hold the queue *after* the sibling sections have painted: no later redraw may hide a stale position.
        held = []
        page.route("**/api/tasks?queue_only=1", lambda route: held.append(route), times=1)
        if consumed is not None:
            set_clock(consumed)
        was = box(trigger)["y"]
        page.evaluate("() => { window.pending = window.activity.refresh(); }")
        page.wait_for_function("""() => [...document.querySelectorAll('[data-activity-section][aria-busy]')]
            .map(section => section.dataset.activitySection).join() === 'queue'""")
        frames()
        assert len(held) == 1
        if before_queue_reply:
            before_queue_reply()
        if failed:
            held.pop().fulfill(status=503, json={"error": "offline"})
        else:
            api(held.pop())
        page.evaluate("window.pending")
        if not before_queue_reply:
            frames()
        moved = box(trigger)["y"] - was
        if consumed is not None:
            assert abs(moved) > 2, (engine, consumed, moved)
        return moved

    fit_js = """() => {
        const menus = [...document.querySelectorAll('.task-control-menu')], menu = menus[0];
        const trigger = document.querySelector('[data-act="task-control"][data-id="child-1"]');
        const sub = trigger.closest('.activity-row').querySelector(':scope > .activity-sub');
        const [m, t, w] = [menu, trigger, sub].map((el) => el.getBoundingClientRect());
        const focus = document.activeElement;
        const items = [...menu.querySelectorAll('.task-control-item')].map((item) => {
            const r = item.getBoundingClientRect();
            return item.contains(document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2));
        });
        return {same: menus.length === 1 && menu.__menu === true && trigger.__anchor === true
                    && trigger.getAttribute('aria-expanded') === 'true',
                focus: focus.__focus === true && menu.contains(focus) && focus.dataset.taskControl === 'hurry',
                // just below Stop…: MENU_GAP 4 with its top rounded to a whole pixel
                gap: m.top - t.bottom >= 3 && m.top - t.bottom <= 5, items: items.every(Boolean),
                inside: m.left >= 7.5 && m.right <= innerWidth - 7.5 && m.bottom <= innerHeight - 7.5,
                place: t.left >= w.right - 0.5 && t.top < w.bottom ? 'beside'
                    : t.top >= w.bottom - 0.5 ? 'stacked' : 'other',
                top: t.top, rawGap: m.top - t.bottom};
    }"""

    # Exercise both sides of the row breakpoint. Same trigger, menu, focused item and hit targets throughout.
    for width, place in ((390, "beside"), (360, "stacked")):
        page, trigger, menu = open_page(width, True)
        trigger.tap()
        beside("opened")
        labels = menu.locator("[data-task-control]").all_text_contents()
        page.locator(hurry).focus()
        page.evaluate("() => { document.activeElement.__focus = true;"
                      " document.querySelector('body > .task-control-menu').__menu = true; }")
        trigger.evaluate("el => { el.__anchor = true; }")
        before = box(trigger)["y"]
        for step in (None, carried, 0):
            if step is not None:
                repaint(step)
            fit = page.evaluate(fit_js)
            top, gap = fit.pop("top"), fit.pop("rawGap")
            assert fit == {"same": True, "focus": True, "gap": True, "items": True,
                           "inside": True, "place": place}, (engine, width, step, gap, fit)
            assert menu.locator("[data-task-control]").all_text_contents() == labels
            assert top > before + 1 if step else abs(top - before) < 0.5
        page.screenshot(path=str(evidence / f"activity-menu-refit-{engine}-{width}.png"))
        assert not posts and not errors, (posts, errors)
        page.close()

    def assert_hurry(release):
        assert not posts, posts  # nothing sent until release
        with page.expect_response(lambda response: response.url.endswith("/api/tasks?queue_only=1")):
            release()
        expect(menu).to_have_count(0)
        expect(page.locator('[data-activity-section="queue"]')).not_to_have_attribute("aria-busy", "true")
        assert [post["path"] for post in posts] == ["tasks/child-1/hurry"], posts
        posts.clear()

    page, trigger, menu = open_page(390, False)
    trigger.click()
    beside("opened")
    page.mouse.move(*point(page.locator(hurry)))
    page.mouse.down(button="right")
    repaint(carried)
    beside("right button does not pin the menu")
    page.mouse.up(button="right")
    for drag, consumed in ((True, 0), (False, carried)):
        held = box(menu)
        page.mouse.move(*point(page.locator(hurry)))
        page.mouse.down()
        page.evaluate("() => document.dispatchEvent(new PointerEvent('pointerup', {pointerId: 9999, isPrimary: true}))")
        repaint(consumed)
        assert box(menu) == held and not posts, (box(menu), held, posts)
        if drag:
            page.mouse.move(195, 4)
            page.mouse.up()
            frames()
            beside("released outside")
            assert not posts, posts
        else:
            assert_hurry(page.mouse.up)

    # Only a label changes: wrapping an earlier item would move Hurry up even when the menu's top stays put.
    wrap, item = page.locator('[data-task-control="finalize"]'), page.locator(hurry)
    long_wrap = "Закончить работу с последним ответом для владельца, а затем остановить оставшиеся шаги задачи"
    trigger.click()
    before = box(item)
    page.mouse.move(*point(item))
    page.mouse.down()
    dictionary({"Wrap up": long_wrap})
    frames()
    expect(wrap).to_have_text("Wrap up")
    assert box(item) == before
    assert_hurry(page.mouse.up)
    trigger.click()
    expect(wrap).to_have_text(long_wrap)
    page.keyboard.press("Escape")
    dictionary({}, "en")

    # The button itself can also move before the menu opens. Only a press on the kept button should act.
    details.clear()
    page.mouse.move(*point(trigger, box(trigger)["height"] - 1))
    page.mouse.down()
    assert repaint(0) < -2
    page.mouse.up()
    beside("closed trigger moved during press")
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)
    for dx, dy in ((-55, 0), (0, 4)):
        x, y = point(trigger, box(trigger)["height"] - 1)
        page.mouse.move(x, y)
        page.mouse.down()
        page.mouse.move(x + dx, y + dy)
        page.mouse.up()
        frames()
        expect(menu).to_have_count(0)
    assert len(details) == 1 and not posts, (details, posts)

    # The translation overlay can wrap the same status onto several more lines after a retry.
    status = page.locator('[data-activity-section="queue"] .activity-read-status')
    trigger.click()
    beside("before failure")
    repaint(failed=True)
    expect(status).to_contain_text("Could not refresh")
    english, height = status.text_content(), box(status)["height"]
    beside("failed")
    repaint()
    expect(status).to_have_text("")
    beside("recovered")
    page.screenshot(path=str(evidence / f"activity-menu-press-{engine}-390.png"))
    translated = ("Не удалось обновить. Показаны ранее загруженные значения; текущее состояние неизвестно и может "
                  "отличаться от того, что происходит сейчас. Откройте раздел «Активность» снова, чтобы повторить попытку.")
    dictionary({english: translated})
    for repeated in (False, True):
        moved = repaint(failed=True)
        expect(status).to_have_text(translated)
        assert box(status)["height"] > height + 2
        assert abs(moved) < 0.5 if repeated else moved > 2
        beside("translated failure")
    page.screenshot(path=str(evidence / f"activity-menu-translated-{engine}-390.png"))

    # Hold the detail read open, then fail the queue refresh. Force detail and menu placement to complete before
    # the overlay gets its next frame, so an English-first position cannot pass by happening to translate early.
    page.keyboard.press("Escape")
    repaint()
    held_detail = []
    page.route("**/api/tasks/child-1", lambda route: held_detail.append(route), times=1)
    with page.expect_request("**/api/tasks/child-1"):
        trigger.click()
    expect(menu).to_have_count(0)

    def hold_frames():
        page.evaluate("""() => {
            const raf = window.requestAnimationFrame, frames = [];
            window.requestAnimationFrame = fn => frames.push(fn);
            window.releaseFrames = () => {
                window.requestAnimationFrame = raf;
                frames.forEach(fn => raf(fn));
            };
        }""")

    repaint(failed=True, before_queue_reply=hold_frames)
    try:
        assert len(held_detail) == 1
        api(held_detail.pop())
        page.wait_for_function("() => document.querySelector('.task-control-menu') !== null", polling=25)
        before_frame = status.text_content(), box(menu)["y"]
    finally:
        page.evaluate("() => window.releaseFrames()")
    frames()
    expect(status).to_have_text(translated)
    assert before_frame[0] == translated and abs(box(menu)["y"] - before_frame[1]) < 0.5, before_frame
    beside("opened before the translation overlay's frame")
    assert not posts and not errors, (posts, errors)
    page.close()

    if engine != "chromium":  # only CDP can hold a real touch across a repaint in this fixture
        return
    page, trigger, menu = open_page(390, True)
    cdp = page.context.new_cdp_session(page)
    details.clear()

    def down(x, y):
        cdp.send("Input.dispatchTouchEvent", {"type": "touchStart", "touchPoints": [{"x": x, "y": y, "id": 1}]})

    def lift():
        cdp.send("Input.dispatchTouchEvent", {"type": "touchEnd", "touchPoints": []})

    def on_trigger(x, y):
        return trigger.evaluate("(btn, [x, y]) => btn.contains(document.elementFromPoint(x, y))", [x, y])

    # The browser enlarges a touch target beyond elementFromPoint. Aim into the gap between buttons, then
    # let a failed read push Stop… under the finger. Check what the browser actually pressed before lifting.
    page.evaluate("""() => addEventListener('pointerdown', event => {
        window.pressedControl = event.target.closest('button')?.dataset.id || '';
    }, true)""")
    # The warning wraps differently across fonts. Measure the landing spot, then restore
    # the gap before pressing. Stay in the upper part of Stop, clear of the next row.
    assert repaint(failed=True) > 2
    x, y = point(trigger, box(trigger)["height"] / 4)
    assert repaint() < -2
    assert not on_trigger(x, y)
    down(x, y)
    assert page.evaluate('window.pressedControl') == ''
    assert repaint(failed=True) > 2 and on_trigger(x, y)
    lift()
    page.wait_for_function("() => !document.querySelector('[data-activity-section=queue][aria-busy]')")
    frames()
    expect(menu).to_have_count(0)
    assert not details, details
    repaint(carried)
    down(*point(trigger, box(trigger)["height"] - 1))
    assert page.evaluate('window.pressedControl') == 'child-1'
    assert repaint(0) < -2
    lift()
    beside("opened by held tap")
    expect(trigger).to_have_attribute("aria-expanded", "true")
    assert len(details) == 1, details
    down(*point(page.locator(hurry), 2))
    assert repaint(carried) > 2
    assert_hurry(lift)  # a premature refit can send Wrap up instead

    # Model a browser's adjusted click separately from its raw touch hit: in a still menu, padding is allowed
    # to land on the nearest command. Manually deliver a detail>0 event because CDP normally adjusts both hits.
    pointer = {"pointerType": "touch", "pointerId": 15, "button": 0, "isPrimary": True}
    trigger.tap()
    beside("unchanged menu")
    menu.dispatch_event("pointerdown", pointer)
    menu.dispatch_event("pointerup", pointer)
    assert_hurry(lambda: page.locator(hurry).dispatch_event("click", {"detail": 1}))

    # Delay the click until the real 600 ms fallback has moved the menu. The old press cannot run a neighbour,
    # but a new tap must still send precisely the intended Hurry up request.
    trigger.tap()
    beside("before delayed click")
    before_refit = box(menu)
    wrap, item = page.locator('[data-task-control="finalize"]'), page.locator(hurry)
    item.dispatch_event("pointerdown", pointer)
    assert repaint(0) < -2 and box(menu) == before_refit
    item.dispatch_event("pointerup", pointer)
    page.wait_for_function("""top => document.querySelector('.task-control-menu').getBoundingClientRect().top < top - 2""",
                           arg=before_refit["y"])
    beside("after fallback moved the menu")
    menu.locator('[data-task-control="stop_now"]').dispatch_event("click", {"detail": 1})
    expect(menu).to_be_visible()
    assert not posts, posts
    assert_hurry(item.tap)

    # Repeat with ONLY an internal item move. The late click goes to the item now under the old point, without a
    # menu/anchor translation. A guard comparing only the menu's position would send Wrap up (a cancel POST).
    trigger.tap()
    menu_top, before = box(menu)["y"], box(item)
    xy = point(item, 2)
    item.dispatch_event("pointerdown", pointer)
    dictionary({"Wrap up": long_wrap})
    frames()
    assert box(item) == before
    page.screenshot(path=str(evidence / f"activity-menu-dictionary-held-{engine}-390.png"))
    item.dispatch_event("pointerup", pointer)
    expect(wrap).to_have_text(long_wrap)
    assert abs(box(menu)["y"] - menu_top) < 0.5 and box(item)["y"] > before["y"] + 2
    assert wrap.evaluate("(el, [x, y]) => el.contains(document.elementFromPoint(x, y))", xy)
    page.screenshot(path=str(evidence / f"activity-menu-dictionary-reflow-{engine}-390.png"))
    wrap.dispatch_event("click", {"detail": 1, "clientX": xy[0], "clientY": xy[1]})
    expect(menu).to_be_visible()
    assert not posts, posts
    assert_hurry(item.tap)
    assert not errors, errors
    cdp.detach()
    page.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_activity_outcome_rows_and_their_controls_in_a_real_browser(tmp_path, monkeypatch, engine):
    from playwright.sync_api import expect, sync_playwright
    from ouroboros.gateway.tasks import _queue_snapshot
    from ouroboros.outcomes import public_task_result
    from ouroboros.task_results import load_task_result

    from tests.test_chat_history_paging_browser import _seed_project_terminal_history, _TERMINAL_CASES

    queue_store, workers = _seed(tmp_path, monkeypatch)
    # All viewports read the same clock, even on a slow browser host.
    observed = workers.RUNNING["sleep-root"]["started_at"] + 8 * 3600
    monkeypatch.setattr("ouroboros.queue_observation.time", SimpleNamespace(time=lambda: observed))
    posts = []
    reads = {"state": "complete", "queue": "ok"}

    def api(route):
        request = route.request
        path = request.url.split("/api/", 1)[1]
        if request.method == "POST":
            posts.append({"path": path, "body": request.post_data_json})
            body = {"ok": True, "status": "accepted"}
        elif path.startswith("tasks?"):
            if reads["queue"] == "failed":
                return route.fulfill(status=503, content_type="application/json", body='{"error": "offline"}')
            body = {"tasks": [], "queue": _queue_snapshot(tmp_path)}
        elif path == "state":
            if reads["state"] == "failed":
                return route.fulfill(status=503, content_type="application/json", body='{"error": "offline"}')
            # The real census and the server's own work projection of it (its Resume controls included).
            availability = {"complete": True}
            fields = state_fields(tmp_path, availability=availability)
            if reads["state"] == "partial":  # one readable row; the rest of the census is unknown
                fields = with_work_fields({"active_chat_activities_complete": False, "active_chat_activities": [
                    r for r in fields["active_chat_activities"] if r["activity_id"] == "failed-root"]})
                availability["complete"] = False
            body = {"bg_consciousness_enabled": False, **fields,
                    "active_chat_activities_complete": availability["complete"]}
        elif path == "schedules":
            body = {"tasks": []}
        elif path.startswith("tasks/"):
            body = public_task_result(load_task_result(tmp_path, path.split("/", 1)[1]) or {})
        else:
            return route.fulfill(status=404, body="{}")
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith("/fixture"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(HTML.encode())
            else:
                super().do_GET()

    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/fixture"
    try:
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            try:
                for theme, width, height in (("light", 1200, 620), ("dark", 1200, 620),
                                             ("light", 390, 780), ("dark", 390, 780)):
                    page = browser.new_page(viewport={"width": width, "height": height}, color_scheme=theme)
                    errors = []
                    page.on("pageerror", lambda exc: errors.append(str(exc)))
                    page.route("**/api/**", api)
                    page.goto(f"{url}?theme={theme}")
                    page.wait_for_function("window.ready === true")
                    queue = page.locator('[data-activity-section="queue"]')
                    page.screenshot(path=str(evidence / f"activity-outcomes-{engine}-{theme}-{width}.png"))
                    assert errors == []

                    def row(task_id):
                        return queue.locator(".activity-row").filter(has=page.locator(f'[data-id="{task_id}"]'))

                    failed = row("failed-root").locator("[data-activity-phase]")
                    expect(failed).to_have_text("Stopped")
                    expect(failed).to_have_attribute("role", "status")
                    expect(failed).to_have_attribute("aria-label", "Task status: Stopped, Finalizing…")
                    expect(row("failed-root").locator(".chat-live-phase-secondary")).to_have_text("Finalizing…")
                    assert row("failed-root").inner_text().count("Finalizing…") == 1
                    expect(row("failed-root")).to_contain_text("1 subagent still working")
                    expect(row("done-root").locator("[data-activity-phase]")).to_have_text("Done")
                    # The queue's own wait outranks the census's generic finalization.
                    expect(row("sleep-root").locator(".chat-live-phase-secondary")).to_have_text("Waiting")
                    expect(row("sleep-root")).to_contain_text("Sleeping until it is woken")
                    # Both readings of the real queue, each way round, beside Stop… at every width: an 8 h
                    # sleep that ran 20 min, and a helper 4 min into this run with 2 h counted in total. The
                    # words are the formatter's own (pinned in web/tests/activity_elapsed_words.test.js).
                    said = page.evaluate("""async (clocks) => {
                        const {queueClockWords} = await import('/modules/activity_clock.js');
                        return clocks.map(([wall, execution]) => queueClockWords(wall, execution)); }""",
                                         [[8 * 3600, 20 * 60], [4 * 60, 2 * 3600]])
                    expect(row("sleep-root").locator(".activity-sub")).to_contain_text(f"· {said[0]}")
                    expect(row("child-1").locator(".activity-sub")).to_contain_text(f"· {said[1]}")
                    # Each shown number and its unit (a no-break space, #5506) sits on one line, really drawn, inside the
                    # row and clear of its buttons. A line may still break after a unit; only the pair is held together.
                    geometry = page.evaluate(r"""(ids) => ids.map((id) => {
                        const row = document.querySelector(`[data-act="task-control"][data-id="${id}"]`).closest('.activity-row');
                        const sub = row.querySelector('.activity-sub'), [area, shell] = [sub, row].map((el) => el.getBoundingClientRect());
                        const buttons = [...row.querySelectorAll('.activity-row-actions button')].map((b) => b.getBoundingClientRect());
                        const meets = (a, b) => a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom;
                        const pairs = [], walker = document.createTreeWalker(sub, NodeFilter.SHOW_TEXT);
                        for (let node; (node = walker.nextNode());) for (const m of node.data.matchAll(/\d+\u00a0\p{L}+/gu)) {
                            const range = document.createRange();
                            range.setStart(node, m.index); range.setEnd(node, m.index + m[0].length);
                            const rects = [...range.getClientRects()];
                            pairs.push({text: m[0], oneLine: new Set(rects.map((r) => Math.round(r.top))).size === 1,
                                drawn: rects.length > 0 && rects.every((r) => r.width > 0 && r.height > 0),
                                inside: rects.every((r) => r.left >= area.left - 0.5 && r.right <= area.right + 0.5 && r.bottom <= area.bottom + 0.5),
                                clear: !rects.some((r) => buttons.some((b) => meets(r, b)))});
                        }
                        return {pairs, clipped: sub.scrollWidth > sub.clientWidth || area.right > shell.right + 0.5};
                    })""", ["sleep-root", "child-1"])
                    good = {"oneLine": True, "drawn": True, "inside": True, "clear": True}
                    assert geometry == [
                        {"pairs": [{"text": "8\xa0h", **good}, {"text": "20\xa0min", **good}], "clipped": False},
                        {"pairs": [{"text": "4\xa0min", **good}, {"text": "2\xa0h", **good}], "clipped": False},
                    ], (theme, width, geometry)
                    if os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):  # opt-in close frames of the two clock rows
                        for task_id in ("sleep-root", "child-1"):
                            row(task_id).screenshot(path=str(evidence / f"activity-clock-{task_id}-{engine}-{theme}-{width}.png"),
                                                    animations="disabled")
                    # Its own row has no result yet: the child keeps its occupancy word.
                    expect(row("child-1").locator("[data-activity-phase]")).to_have_count(0)
                    expect(row("child-1")).to_contain_text("Working")
                    expect(row("paused-root")).to_contain_text("Paused")
                    expect(row("paused-root")).to_contain_text("Spending limit reached")
                    # The cut-off outcome's chip is drawn in the neutral pair with its neutral dot, the second fact in the
                    # quiet meta ink; Stop… is the neutral shared trigger, never a danger button.
                    colours = page.evaluate("""() => {
                        const probe = document.createElement('span');
                        document.body.append(probe);
                        const ink = (value) => { probe.style.color = value; return getComputedStyle(probe).color; };
                        const chip = document.querySelector('[data-id="failed-root"]').closest('.activity-row')
                            .querySelector('[data-activity-phase]');
                        const mark = chip.querySelector(':scope > .status-mark');
                        const stop = document.querySelector('[data-act="task-control"][data-id="failed-root"]');
                        const scroll = document.querySelector('#activity .dashboard-body');
                        const out = {chip: getComputedStyle(chip).color, chipBg: getComputedStyle(chip).backgroundColor,
                            second: getComputedStyle(chip.nextElementSibling).color, neutral: ink('var(--text-secondary)'),
                            neutralBg: ink('var(--status-neutral-bg)'), meta: ink('var(--text-meta)'),
                            mark: `${mark.dataset.shape}/${mark.dataset.hue}`, markInk: getComputedStyle(mark).color,
                            stop: stop.className,
                            overflow: scroll.scrollWidth - scroll.clientWidth};
                        probe.remove();
                        return out;
                    }""")
                    assert colours["chip"] == colours["neutral"] and colours["second"] == colours["meta"], colours
                    assert colours["chipBg"] == colours["neutralBg"], colours
                    assert (colours["mark"], colours["markInk"]) == ("dot/neutral", colours["meta"]), colours
                    assert colours["stop"] == "btn btn-sm btn-default", colours
                    assert colours["overflow"] <= 0, colours
                    page.close()

                carried = workers.RUNNING["child-1"]["task"]["_execution_consumed_sec"]

                def child_clock(consumed):
                    workers.RUNNING["child-1"]["task"]["_execution_consumed_sec"] = consumed
                    assert queue_store.persist_queue_snapshot("helper clock re-worded")

                try:
                    _check_activity_reflow(browser, engine, url, evidence, child_clock, carried, api, posts)
                finally:
                    child_clock(carried)

                page = browser.new_page(viewport={"width": 1200, "height": 620})
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.route("**/api/**", api)
                menu = page.locator("body > .task-control-menu")

                def load(theme="dark"):
                    # A fresh page per action: Activity ignores clicks while its last action refreshes.
                    page.goto(f"{url}?theme={theme}")
                    page.wait_for_function("window.ready === true")

                def open_menu(task_id):
                    load()
                    page.locator(f'[data-act="task-control"][data-id="{task_id}"]').click()
                    expect(menu).to_be_visible()
                    return menu.locator("[data-task-control]").all_text_contents()

                def settle(count):
                    deadline = time.monotonic() + 10
                    while len(posts) < count and time.monotonic() < deadline:
                        page.wait_for_timeout(50)
                    page.wait_for_function(
                        "!document.querySelector('[data-activity-section=queue]').hasAttribute('aria-busy')")

                # Keyboard: the trigger opens the same menu on the first action; Escape continues the run.
                load()
                trigger = page.locator('[data-act="task-control"][data-id="failed-root"]')
                trigger.focus()
                page.keyboard.press("Enter")
                expect(menu).to_be_visible()
                assert page.evaluate("document.activeElement.dataset.taskControl") == "finalize"
                page.keyboard.press("Escape")
                expect(menu).to_have_count(0)
                assert posts == []

                assert open_menu("failed-root") == ["Wrap up", "Hurry up", "Pause", "Stop now"]
                page.screenshot(path=str(evidence / f"activity-outcomes-{engine}-failed-menu.png"))
                menu.locator('[data-task-control="stop_now"]').click()
                settle(1)
                assert open_menu("child-1") == ["Wrap up", "Hurry up", "Stop now"]
                page.keyboard.press("Escape")
                assert open_menu("paused-root") == ["Resume", "Stop now"]
                menu.locator('[data-task-control="resume"]').click()
                settle(2)
                page.screenshot(path=str(evidence / f"activity-outcomes-{engine}-after-controls.png"))
                assert [post["path"] for post in posts] == ["tasks/failed-root/cancel", "tasks/paused-root/resume"]
                assert posts[0]["body"]["cascade"] is True and "stop_policy" not in posts[0]["body"]
                assert posts[0]["body"]["stop_action_id"].startswith("stop-")
                expect(page.locator('[data-id="failed-root"]').locator("xpath=../..").locator(
                    "[data-activity-phase]")).to_have_text("Stopped")

                queue = page.locator('[data-activity-section="queue"]')
                # A partial census describes its own rows; missing work projections stay unconfirmed.
                reads["state"] = "partial"
                load()
                expect(queue.locator("[data-activity-phase]")).to_have_count(1)
                expect(queue.locator("[data-activity-phase]")).to_have_text("Stopped")
                expect(page.locator('[data-id="done-root"]').locator("xpath=../..")).to_contain_text("Activity unconfirmed")
                expect(queue).not_to_contain_text("Nothing running")
                # An unreadable census proves nothing: no outcome chip, every queue row and control stays.
                reads["state"] = "failed"
                load()
                expect(queue.locator("[data-activity-phase]")).to_have_count(0)
                expect(queue.locator('[data-act="task-control"]')).to_have_count(5)
                page.screenshot(path=str(evidence / f"activity-outcomes-{engine}-census-unreadable.png"))
                # An unreadable queue is unknown, never empty.
                reads["queue"] = "failed"
                load()
                expect(queue.locator(".activity-read-status")).to_contain_text("Current state is unknown")
                expect(queue).not_to_contain_text("Nothing running")
                # A physical slot can still be present in the published snapshot when its result lands.
                # Join the queue to the real census at the same attempt, then let the slots retire.
                tasks = _seed_project_terminal_history(tmp_path)
                for tid, task in tasks.items():
                    workers.RUNNING[tid] = {"task": task, "started_at": time.time() - 12, "attempt": task["_attempt"]}
                assert queue_store.persist_queue_snapshot("project outcomes with their worker slots")
                reads.update(state="complete", queue="ok")
                load()
                for tid, phase, _, _ in _TERMINAL_CASES:
                    project_row = queue.locator(".activity-row").filter(has=page.locator(f'[data-id="{tid}"]'))
                    badge = project_row.locator("[data-activity-phase]")
                    expect(badge).to_be_visible()
                    expect(badge).to_have_text(phase)
                    project_row.screenshot(path=evidence / f"activity-{tid}-{engine}.png", animations="disabled")
                for tid in tasks:
                    del workers.RUNNING[tid]
                assert queue_store.persist_queue_snapshot("project slots retired")
                load()
                expect(queue.locator('[data-id="done-root"]').locator("xpath=../..")).to_contain_text("Done")
                for tid in tasks:
                    expect(queue.locator(f'[data-id="{tid}"]')).to_have_count(0)
                queue.screenshot(path=evidence / f"activity-retired-{engine}.png", animations="disabled")
                assert errors == []
                (evidence / f"activity-outcomes-{engine}-posts.json").write_text(json.dumps(posts, indent=2),
                                                                                encoding="utf-8")
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_activity_row_confirmation_returns_focus_and_only_refreshes_after_action(tmp_path, engine):
    from playwright.sync_api import expect, sync_playwright

    calls = []
    schedules = [{"id": "weekly", "name": "Weekly digest", "enabled": True}]
    services = [{"launch_id": "kept", "name": "Local preview", "state": "running"},
                {"launch_id": "capture", "name": "Export", "state": "capture_owed"}]
    kept_attempts = 0
    reads = {"/api/state": {"bg_consciousness_enabled": False},
             "/api/tasks?queue_only=1": {"queue": {"running": [], "pending": []}},
             "/api/schedules": {"tasks": schedules}, "/api/services/kept": {"services": services}}

    def fixture_route(route):
        request = route.request
        path = request.url.removeprefix("http://activity.test")
        if not request.url.startswith("http://activity.test/"):
            return route.abort()
        if path == "/fixture":
            return route.fulfill(content_type="text/html", body=HTML)
        if not path.startswith("/api/"):
            asset = WEB / path.split("?", 1)[0].lstrip("/")
            if asset.is_file() and asset.resolve().is_relative_to(WEB):
                return route.fulfill(path=asset)
            return route.fulfill(status=404)
        calls.append((request.method, path, request.post_data_json))
        if request.method == "GET" and path in reads:
            return route.fulfill(json=reads[path])
        if request.method == "POST" and path == "/api/schedules/weekly/action":
            schedules[0].update(status="delete_pending", withdrawal={"restorable": True, "work_in_flight": True})
            return route.fulfill(json={"changed": True, "status": "withdrawn", "audit": "recorded", "ok": True})
        if request.method == "POST" and path == "/api/services/kept/kept/stop":
            nonlocal kept_attempts
            kept_attempts += 1
            if kept_attempts == 1:
                services[0].update(state="capture_owed")
                return route.fulfill(json={"outcome": "stopped", "outputs": {"state": "captured", "receipt": "unconfirmed"}})
            if kept_attempts == 2:
                return route.fulfill(status=503, json={"detail": "receipt service unavailable"})
        if request.method == "POST" and path in ("/api/services/kept/kept/stop", "/api/services/kept/capture/stop"):
            services[:] = [s for s in services if s["launch_id"] != path.split("/")[-2]]
            return route.fulfill(json={"outcome": "stopped", "name": "Export" if path.endswith("/capture/stop") else "Local preview",
                                       "outputs": {"state": "captured"}})
        return route.fulfill(status=404, json={})

    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1200, "height": 800})
            page.route("**/*", fixture_route)
            page.goto("http://activity.test/fixture")
            page.wait_for_function("window.ready === true")
            dialog = page.locator('[role="dialog"]:not(#place-window):visible')
            cases = (
                ("weekly", "Delete schedule", "schedule-delete", "/api/schedules/weekly/action"),
                ("kept", "Stop Local preview", "kept-stop", "/api/services/kept/kept/stop"),
                ("capture", "Save outputs Export", "kept-stop", "/api/services/kept/capture/stop"),
            )
            cancelled = []
            for index, (row_id, question, act, _endpoint) in enumerate(cases):
                trigger = page.locator(f'[data-id="{row_id}"][data-act="{act}"]')
                calls.clear()
                if index == 1:
                    trigger.click()
                else:
                    trigger.focus()
                    page.keyboard.press("Enter")
                expect(dialog).to_have_accessible_name(question)
                expect(dialog).to_be_visible()
                if index == 0:
                    page.screenshot(path=str(evidence / f"activity-confirm-{engine}-open.png"))
                if index == 1:
                    dialog.get_by_role("button", name="Cancel").click()
                else:
                    page.keyboard.press("Escape")
                expect(dialog).to_have_count(0)
                page.wait_for_function("!document.querySelector('#activity [aria-busy=true]')")
                focused = trigger.evaluate("node => document.activeElement === node")
                cancelled.append((row_id, focused, list(calls)))
                page.screenshot(path=str(evidence / f"activity-confirm-{engine}-cancel-{row_id}.png"))

            schedule_focus = None
            for row_id, question, act, endpoint in cases:
                calls.clear()
                trigger = page.locator(f'[data-id="{row_id}"][data-act="{act}"]')
                trigger.focus()
                page.keyboard.press("Enter")
                expect(dialog).to_have_accessible_name(question)
                dialog.locator("[data-confirm-ok]").click()
                expect(dialog).to_have_count(0)
                if row_id == "weekly":
                    expect(page.locator(".activity-schedule")).to_contain_text("deletion pending")
                    schedule_focus = trigger.evaluate("node => document.activeElement === node")
                elif row_id == "kept":
                    expect(trigger).to_have_accessible_name("Save outputs Local preview")
                else:
                    expect(trigger).to_have_count(0)
                page.wait_for_function("!document.querySelector('#activity [aria-busy=true]')")
                assert calls[0][:2] == ("POST", endpoint), calls
                assert calls[0][2]["reason"], calls
                if row_id == "weekly":
                    assert calls[0][2]["action"] == "delete"
                assert sorted((verb, route) for verb, route, _ in calls[1:]) == [("GET", path) for path in sorted(reads)]
            toasts = page.locator(".toast-words")
            warning = toasts.filter(has_text="Choose Save outputs to finish recording the capture")
            error = toasts.filter(has_text="receipt service unavailable")
            success = toasts.filter(has_text="Stopped Local preview. Its log and declared outputs are kept.")
            unrelated = toasts.filter(has_text="Stopped Export. Its log and declared outputs are kept.")
            expect(warning).to_be_visible()
            save = page.get_by_role("button", name="Save outputs Local preview", exact=True)
            for before, after in ((warning, error), (error, success)):
                expect(before).to_be_visible()
                # A modal holds the warning's timer while the owner confirms Save outputs. The press is the keyboard's:
                # the page's notices stand at its top corner and can lie over the button (a wider face wraps them
                # taller), where a pointer waits for them to leave and their time, the unrelated notice's too, runs out
                # meanwhile.
                save.focus()
                page.keyboard.press("Enter")
                expect(dialog).to_have_accessible_name("Save outputs Local preview")
                dialog.locator("[data-confirm-ok]").click()
                expect(after).to_be_visible()
                expect(before).to_have_count(0, timeout=1000)
                expect(unrelated).to_be_visible()
            assert kept_attempts == 3
            page.screenshot(path=str(evidence / f"activity-confirm-{engine}-confirmed.png"))
            (evidence / f"activity-confirm-{engine}.json").write_text(
                json.dumps({"cancelled": cancelled, "schedule_focus_after_confirmation": schedule_focus}), encoding="utf-8")
            assert (cancelled, schedule_focus) == ([(row_id, True, []) for row_id, *_ in cases], True)
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_a_refused_confirmation_returns_to_the_control_a_late_read_drew_again(engine):
    """A return's reads are still out when Delete, Stop or Turn on is pressed. They answer while the question stands and
    draw that row again: Escape and Cancel give the focus to the same action of the same row, and ask nothing more. A
    one-off that fires meanwhile goes into the folded Finished group, which Escape opens to give its Delete the focus."""
    from playwright.sync_api import expect, sync_playwright

    calls, held = [], []
    state = {"bg_consciousness_enabled": False}
    schedules = [{"id": "weekly", "name": "Weekly digest", "enabled": True}, {"id": "daily", "name": "Daily digest", "enabled": True}]
    services = [{"launch_id": "kept", "name": "Local preview", "state": "running"}]
    reads = {"/api/state": state, "/api/tasks?queue_only=1": {"queue": {"running": [], "pending": []}},
             "/api/schedules": {"tasks": schedules}, "/api/services/kept": {"services": services}}
    preview = {"lines": ["It will also wake between your messages."],
               "places": [{"place_id": "place", "label": "Team room", "state": "active", "people": 2}]}
    holding = {"on": False}

    def fixture_route(route):
        path = route.request.url.removeprefix("http://activity.test")
        if not route.request.url.startswith("http://activity.test/"):
            return route.abort()
        if path == "/fixture":
            return route.fulfill(content_type="text/html", body=HTML)
        if not path.startswith("/api/"):
            asset = WEB / path.split("?", 1)[0].lstrip("/")
            return route.fulfill(path=asset) if asset.is_file() and asset.resolve().is_relative_to(WEB) else route.fulfill(status=404)
        calls.append((route.request.method, path))
        if path == "/api/consciousness?switch=on":
            return route.fulfill(json=preview)
        if route.request.method != "GET" or path not in reads:
            return route.fulfill(status=404, json={})
        if holding["on"]:
            return held.append((route, path))
        return route.fulfill(json=reads[path])

    cases = (
        ('[data-act="schedule-delete"][data-id="weekly"]', "Delete schedule",
         lambda: schedules[0].update(last_error="It could not start.", assignment_revision="r2")),  # its actions change too
        ('[data-act="kept-stop"][data-id="kept"]', "Stop Local preview", lambda: services[0].update(address="http://localhost:6006/")),
        ('[data-act="bg-toggle"]', "Turn on consciousness?", lambda: state.update(bg_consciousness_state={"position": "off"})),
        ('[data-act="schedule-delete"][data-id="daily"]', "Delete schedule", lambda: schedules[1].update(
            status="consumed", consumed=True, retained=True, enabled=False, completed_at="2026-09-21T00:00:00Z",
            trigger={"type": "once", "run_at": "2026-09-20T00:00:00Z"})),
    )
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1200, "height": 800})
            page.route("**/*", fixture_route)
            page.goto("http://activity.test/fixture")
            page.wait_for_function("window.ready === true")
            dialog = page.locator('[role="dialog"]:not(#place-window):visible')
            for index, (selector, question, change) in enumerate(cases):
                trigger = page.locator(selector)
                before = trigger.element_handle()
                holding["on"] = True
                page.evaluate("() => { window.activity.refresh(); }")  # the read a return to the page makes
                for _ in range(100):
                    if len(held) == len(reads):
                        break
                    page.wait_for_timeout(50)
                assert sorted(path for _, path in held) == sorted(reads)
                calls.clear()
                if index == 1:
                    trigger.click()
                else:
                    trigger.focus()
                    page.keyboard.press("Enter")
                expect(dialog).to_have_accessible_name(question)
                change()
                holding["on"] = False
                for route, path in held:
                    route.fulfill(json=reads[path])
                held.clear()
                page.wait_for_function("!document.querySelector('#activity [aria-busy=true]')")
                assert before.evaluate("node => node.isConnected") is False, f"{selector}: its row was drawn again"
                if index == 1:
                    dialog.get_by_role("button", name="Cancel").click()
                else:
                    page.keyboard.press("Escape")
                expect(dialog).to_have_count(0)
                expect(trigger).to_be_focused()
                expect(trigger).to_be_enabled()
                page.evaluate("() => new Promise((done) => setTimeout(done, 50))")
                assert calls == ([("GET", "/api/consciousness?switch=on")] if "bg-toggle" in selector else []), selector
            assert page.locator('[data-act="bg-toggle"]').inner_text() == "Turn on"
        finally:
            browser.close()


@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_resume_withdrawn_by_the_accepted_state_while_an_unrelated_read_is_held(tmp_path, monkeypatch, engine):
    """One accepted state settles a Resume. After the POST and the fresh ``/api/state`` that withdraws the
    control, no Activity door offers Resume again while an unrelated section (schedules) is still reading:
    one state GET serves the settle and the repaint, and the row's Stop stays its own live action. The real
    module runs on the real service page; the POST is answered at the route, which also does to the fixture's
    real store what the server's resume does (the budget pause leaves the pending row), so the state read the
    settle awaits is a real revoked snapshot, not a canned one."""
    from playwright.sync_api import expect, sync_playwright
    from ouroboros.gateway.tasks import _queue_snapshot
    from ouroboros.outcomes import public_task_result
    from ouroboros.task_results import load_task_result

    _, workers = _seed(tmp_path, monkeypatch)
    posts = []
    state_gets = []
    reads = {"hold_schedules": False}

    def api(route):
        request = route.request
        path = request.url.split("/api/", 1)[1]
        if request.method == "POST":
            posts.append({"path": path, "body": request.post_data_json})
            if path == "tasks/paused-root/resume":
                # The server's own resume, on the fixture's real store: the budget pause leaves the pending
                # row, so the next census/work-projection read no longer carries the Resume control.
                for row in workers.PENDING:
                    if row.get("id") == "paused-root":
                        row.pop("_budget_pause", None)
            body = {"ok": True, "status": "accepted"}
        elif path.startswith("tasks?"):
            body = {"tasks": [], "queue": _queue_snapshot(tmp_path)}
        elif path == "state":
            state_gets.append(path)
            body = {"bg_consciousness_enabled": False,
                    **state_fields(tmp_path, availability={"complete": True}),
                    "active_chat_activities_complete": True}
        elif path == "schedules":
            if reads["hold_schedules"]:
                return  # the unrelated section's read stays in flight; nothing of the queue waits for it
            body = {"tasks": []}
        elif path.startswith("tasks/"):
            body = public_task_result(load_task_result(tmp_path, path.split("/", 1)[1]) or {})
        else:
            return route.fulfill(status=404, body="{}")
        route.fulfill(status=200, content_type="application/json", body=json.dumps(body))

    class Handler(SimpleHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path.startswith("/fixture"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.end_headers()
                self.wfile.write(HTML.encode())
            else:
                super().do_GET()

    evidence = Path(os.environ.get("OUROBOROS_UI_EVIDENCE_DIR") or tmp_path / "evidence")
    evidence.mkdir(parents=True, exist_ok=True)
    server = ThreadingHTTPServer(("127.0.0.1", 0), partial(Handler, directory=str(WEB)))
    thread = Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/fixture"
    try:
        with sync_playwright() as pw:
            browser = getattr(pw, engine).launch(headless=True)
            try:
                page = browser.new_page(viewport={"width": 1200, "height": 620})
                errors = []
                page.on("pageerror", lambda exc: errors.append(str(exc)))
                page.route("**/api/**", api)
                page.goto(f"{url}?theme=dark")
                page.wait_for_function("window.ready === true")
                queue = page.locator('[data-activity-section="queue"]')
                menu = page.locator("body > .task-control-menu")

                def row(task_id):
                    return queue.locator(".activity-row").filter(has=page.locator(f'[data-id="{task_id}"]'))

                # Before the press: the paused row offers Resume beside its Stop, on both of its inputs.
                trigger = page.locator('[data-act="task-control"][data-id="paused-root"]')
                expect(trigger).to_have_attribute("data-resume", "1")
                trigger.click()
                expect(menu).to_be_visible()
                assert menu.locator("[data-task-control]").all_text_contents() == ["Resume", "Stop now"]
                # The unrelated schedules read stays in flight from here to the end of the scenario.
                reads["hold_schedules"] = True
                before = len(state_gets)
                menu.locator('[data-task-control="resume"]').click()

                # The queue repaints from the accepted state although the schedules read never returns:
                # the withdrawn control is gone from the row, one state GET behind settle and repaint.
                expect(row("paused-root")).not_to_contain_text("Spending limit reached")
                expect(trigger).not_to_have_attribute("data-resume", "1")
                assert len(state_gets) - before == 1
                assert [post["path"] for post in posts] == ["tasks/paused-root/resume"]
                page.screenshot(path=str(evidence / f"activity-resume-settled-{engine}.png"))

                # The trigger did not stick: the fresh snapshot's menu offers no repeat Resume, and the
                # adjacent Stop stays a live action of its own.
                trigger.click()
                expect(menu).to_be_visible()
                assert menu.locator("[data-task-control]").all_text_contents() == ["Pause", "Stop now"]
                menu.locator('[data-task-control="stop_now"]').click()
                deadline = time.monotonic() + 10
                while len(posts) < 2 and time.monotonic() < deadline:
                    page.wait_for_timeout(50)
                assert [post["path"] for post in posts] == ["tasks/paused-root/resume", "tasks/paused-root/cancel"]
                assert errors == []
            finally:
                browser.close()
    finally:
        server.shutdown()
        server.server_close()
