"""#1347: real retained bytes → gateway → Chat, with only transport faulted."""
import base64
from datetime import datetime, timedelta, timezone
import hashlib
import json
import re

import pytest

from tests._task_map_shared import pick_on_map
from tests.test_chat_history_paging_browser import (
    MAIN, _append, _assert_at_newest, _evidence_dir, _open, _open_project, _step, _idle, _result, _screenshot, _FRAMES,
)
from tests.test_chat_history_recovery_browser import _click_project
from tests.test_shell_interactions_browser import chromium_ui as chromium_ui, shell_ui as shell_ui
from tests.test_shell_interactions_browser import subscription_ui as subscription_ui
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data

pytestmark = [pytest.mark.ui_browser]

_FAULT = """() => {
    const original = window.fetch.bind(window);
    window.__continuityFault = null;
    window.__continuityScroll = [];
    const scroll = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop');
    Object.defineProperty(Element.prototype, 'scrollTop', {...scroll, set(value) {
        if (this.classList?.contains('chat-messages')) {
            window.__continuityScroll.push({mode: window.__continuityFault, id: this.id,
                before: scroll.get.call(this), value, stack: new Error().stack});
            if (window.__continuityScroll.length > 100) window.__continuityScroll.shift();
        }
        scroll.set.call(this, value);
    }});
    window.fetch = async (input, init) => {
        const url = new URL(typeof input === 'string' ? input : input.url, location.href);
        if (window.__holdQuestion && url.pathname === '/api/tasks/continuity-question') {
            await new Promise(resolve => { window.__releaseQuestion = resolve; });
        }
        const fault = window.__continuityFault;
        if (fault && url.pathname === '/api/chat/history' && Number(url.searchParams.get('chat_id')) === fault.chatId) {
            const kind = url.searchParams.has('cursor') ? 'saved' : 'recent';
            if (fault.fail === kind) throw new TypeError('controlled history read failure');
            if (fault.delay && (!fault.delayKind || fault.delayKind === kind))
                await new Promise(resolve => setTimeout(resolve, fault.delay));
        }
        return original(input, init);
    };
}"""


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_deep_reopen_delay_retry_and_live_arrival(direct_server_with_data, browser_engine, tmp_path):
    """Read pages back, a Project opened cold (its first opening in a page session) is at its newest message
    whether its read is fast, slow or failed and retried, and no older page is read; a switch away while that
    read is slow paints nothing into the other room. In the room a live answer stays below the passage being
    read, and a narrower window keeps that passage (owner decisions 2026-07-10, 2026-10-05). A return within the
    page session finds a room as left (owner 2026-11-03, DESIGN "History edges"; tests/test_room_suspension_browser.py
    and the retained-room cases of tests/test_history_rebase_browser.py prove it), so the cold opening here follows
    a reload: only the page's end lets a visited room go (web/modules/room_retire.js)."""
    from ouroboros.projects_registry import create_project
    from playwright.sync_api import sync_playwright
    from tests.ui_chat_viewport_smoke import _emit_ws_frame

    root = direct_server_with_data["data_dir"]
    project = create_project(root, "continuity-room", name="History continuity")
    other = create_project(root, "other-room", name="Other room")
    start = datetime(2026, 9, 1, tzinfo=timezone.utc)
    _append(root, "chat", [{
        "direction": "in", "chat_id": project["chat_id"],
        "ts": (start + timedelta(minutes=index)).isoformat(),
        "client_message_id": f"continuity-{index}",
        "text": f"Saved message {index:04d}. Reading the original discussion across archive pages.",
    } for index in range(1200)])
    offset = "node => node.getBoundingClientRect().top - node.closest('.chat-messages').getBoundingClientRect().top"
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 850})
            page.add_init_script(f"({_FAULT})()")
            _open(page, direct_server_with_data["url"])
            feed = _open_project(page, project)
            target = page.locator(f'{feed} [data-client-message-id="continuity-650"]')

            def leave_for_a_cold_open():
                page.locator('#project-panel-close').click()
                page.reload(wait_until="domcontentloaded", timeout=30_000)
                page.wait_for_function("() => window.__testSockets?.some(s => s.readyState === WebSocket.OPEN)")
                _idle(page, MAIN)

            def read_back():
                for _ in range(3):
                    _step(page, feed, automatic=True)
                target.wait_for(state="attached")
                target.evaluate("""node => {
                    const feed = node.closest('.chat-messages');
                    feed.dispatchEvent(new WheelEvent('wheel', {deltaY: -1}));
                    feed.scrollTop += node.getBoundingClientRect().top - feed.getBoundingClientRect().top - 80;
                }""")
                page.evaluate(_FRAMES)
                return target.evaluate(offset)

            for mode in ("fast", "delayed", "recent", "saved"):
                read_back()
                _screenshot(page, tmp_path, f"continuity-before-{mode}-{browser_engine}")
                leave_for_a_cold_open()
                page.evaluate("fault => { window.__continuityFault = fault; }", {
                    "chatId": project["chat_id"], "delay": 800 if mode == "delayed" else 0,
                    "fail": mode if mode in {"recent", "saved"} else None,
                })
                before = page.evaluate("() => window.__historyReads.length")
                _click_project(page, project)
                if mode == "recent":
                    retry = page.locator(f'{feed} .chat-load-older button')
                    page.wait_for_function("feed => document.querySelector(`${feed} .chat-load-older button`)?.textContent === 'Retry loading messages'", arg=feed)
                    # After a reload the room may also show its saved preview's own note (DESIGN "History edges").
                    assert page.locator(feed).locator('..').locator('.chat-load-older-note').filter(
                        has_text='could not be loaded').count() == 1
                    # The failed read leaves the CSS-visible feed off screen until the panel's entrance.
                    page.wait_for_function("""() => {
                        const panel = document.getElementById('project-panel');
                        return panel.classList.contains('open')
                            && !panel.getAnimations().some(a => a.pending || a.playState === 'running');
                    }""")
                    retry.evaluate("node => node.addEventListener('click', () => { window.__continuityFault = null; }, {once:true, capture:true})")
                    retry.click()
                _idle(page, feed)
                page.evaluate("() => { window.__continuityFault = null; }")
                cursors = page.evaluate("n => window.__historyReads.slice(n).filter(r => r.cursor).map(r => r.cursor)", before)
                if cursors:
                    (tmp_path / f"continuity-failed-{mode}-{browser_engine}.json").write_text(json.dumps(
                        page.evaluate("() => ({scroll:window.__continuityScroll, reads:window.__historyReads})"), indent=2))
                assert cursors == [], (mode, "the reopened room reads only its newest page")
                _assert_at_newest(page, feed, "Saved message 1199")
                _screenshot(page, tmp_path, f"continuity-{mode}-{browser_engine}")

            # Switching away while the reopen read is slow paints nothing into the
            # other room; opened again, the room is at its newest message.
            read_back()
            leave_for_a_cold_open()
            page.evaluate("fault => { window.__continuityFault = fault; }", {
                "chatId": project["chat_id"], "delay": 800})
            _click_project(page, project)
            page.locator(feed).wait_for(state="visible")
            page.locator('#project-panel-close').click()
            other_feed = _open_project(page, other)
            assert not page.locator(other_feed).get_by_text('Saved message', exact=False).count()
            page.locator('#project-panel-close').click()
            _click_project(page, project)
            _idle(page, feed)
            page.evaluate("() => { window.__continuityFault = null; }")
            _assert_at_newest(page, feed, "Saved message 1199")
            _screenshot(page, tmp_path, f"continuity-room-switch-{browser_engine}")

            # A live answer stays below the passage being read, without moving it.
            placed = read_back()
            _emit_ws_frame(page, {"type": "chat", "chat_id": project["chat_id"], "role": "assistant",
                                  "content": "LIVE_REPLY_AT_PRESENT", "ts": "2026-09-27T22:00:00Z"})
            page.evaluate(_FRAMES)
            assert page.locator(feed).get_by_text('LIVE_REPLY_AT_PRESENT', exact=True).count() == 1
            assert abs(target.evaluate(offset) - placed) <= 8
            reads = page.evaluate("() => window.__historyReads.length")
            # Read the first row that reaches the visible passage, not a row under the floating bar.
            # The feed itself can move on resize; the reader's row should keep its screen position.
            resize_anchor = page.locator(feed).evaluate("""root => {
                const feedBox = root.getBoundingClientRect();
                const bar = root.closest('.project-panel').querySelector('.project-panel-bar');
                const tint = bar.querySelector(':scope > .room-edge[data-edge="tint"]'), edge = tint ? tint.getBoundingClientRect().bottom - bar.getBoundingClientRect().bottom : 0;
                const top = Math.max(feedBox.top, bar.getBoundingClientRect().bottom + (Math.max(0, edge) || 0));
                const node = [...root.querySelectorAll('.chat-bubble[data-history-id]')].find(n => {
                    const box = n.getBoundingClientRect();
                    return box.height > 0 && box.bottom > top && box.top < feedBox.bottom;
                });
                return node && {id: node.dataset.historyId, top: node.getBoundingClientRect().top};
            }""")
            assert resize_anchor, "an older row is visible below the project bar before resize"
            page.set_viewport_size({"width": 760, "height": 850})
            page.evaluate(_FRAMES)
            assert page.evaluate("() => window.__historyReads.length") == reads, "layout starts no archive read"
            narrow = page.locator(f'{feed} [data-history-id="{resize_anchor["id"]}"]').evaluate(
                "node => node.getBoundingClientRect().top")
            assert abs(narrow - resize_anchor["top"]) <= 8, (resize_anchor, narrow)
            _screenshot(page, tmp_path, f"continuity-live-narrow-{browser_engine}")
            (tmp_path / f"continuity-reads-{browser_engine}.json").write_text(json.dumps(
                page.evaluate("() => window.__historyReads"), indent=2), encoding="utf-8")
        finally:
            browser.close()


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_terminal_publication_timing_and_answer_copy(direct_server_with_data, browser_engine, tmp_path, monkeypatch):
    from tests.test_terminal_occurrence import published_terminal_fixture
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    direct_server_with_data['stop_server']()
    published_terminal_fixture(root, monkeypatch)
    direct_server_with_data['start_server']()
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width':1280, 'height':850}, timezone_id='UTC', locale='en-US')
            _open(page, direct_server_with_data['url'])
            def check():
                rows = page.locator('#chat-messages .project-answer')
                assert rows.count() == 3
                assert rows.locator('.message').all_inner_texts() == ['NEW_TASK_ANSWER', 'OLD_TASK_ANSWER', 'LEGACY_TASK_ANSWER']
                # One compact limitation beside each non-clean final; the clean one stays unadorned.
                assert [row.locator('.project-answer-limitation').all_inner_texts() for row in rows.all()] == [
                    [], ['Failed'], ['Failed']]
                # One compact time line (owner 17.10, Q7 A): the row's own time also says when its task ended, both
                # facts only when their minutes differ; the full instants are its title and spoken text, no second note.
                times = rows.locator(':scope > .msg-time').evaluate_all("""ns => ns.map(n => [
                    n.querySelector('[aria-hidden="true"]').textContent, n.title, n.querySelector('.msg-time-full').textContent])""")
                # A day of another calendar year says its year (owner 28.11, T1): these 2026 days read after 2026 too.
                year = '' if datetime.now(timezone.utc).year == 2026 else ', 2026'
                assert [shown for shown, _, _ in times] == [f'Sep 25{year}, 15:19', f'Ended Sep 24{year}, 18:18 · added Sep 26{year}, 19:21',
                                                            f'End time not recorded · added Sep 26{year}, 19:21']
                assert all(title == spoken for _, title, spoken in times), times
                # The full instants in the interface's one calendar (utils.js absoluteTime): the day with its year, the
                # 24-hour clock.
                assert times[0][1] == 'Task ended Sep 25, 2026, 15:19 · Notification added Sep 25, 2026, 15:19', times
                assert times[1][1] == 'Task ended Sep 24, 2026, 18:18 · Notification added Sep 26, 2026, 19:21', times
                assert times[2][1] == 'Task end time not recorded · Notification added Sep 26, 2026, 19:21', times
                assert rows.locator(':scope > .msg-provenance:not(.project-answer-limitation)').count() == 0
                return times
            before = check()
            _screenshot(page, tmp_path, f'terminal-times-{browser_engine}')
            page.reload(wait_until='domcontentloaded')
            _idle(page, '#chat-messages')
            assert check() == before
            page.set_viewport_size({'width':390, 'height':844})
            if page.locator('#nav-drawer-backdrop').is_visible():
                page.locator('#nav-drawer-backdrop').click()  # the room's quarter, all the scrim covers
            page.evaluate(_FRAMES)
            assert check() == before
            _screenshot(page, tmp_path, f'terminal-times-narrow-{browser_engine}')
        finally:
            browser.close()


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_project_room_terminal_lines_separate_end_and_notification(direct_server_with_data, browser_engine, tmp_path, monkeypatch):
    """Inside the Project room the task's own saved end row keeps both times (#1347 A)."""
    from playwright.sync_api import sync_playwright

    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result

    root = direct_server_with_data['data_dir']
    direct_server_with_data['stop_server']()
    project = create_project(root, 'room-terminal-times', name='Room terminal times')
    ended = {'late': '2026-09-24T18:18:27+00:00', 'prompt': '2026-09-25T15:19:01+00:00', 'unknown': None}
    added = {'late': '2026-09-26T19:21:43+00:00', 'prompt': '2026-09-25T15:19:09+00:00', 'unknown': '2026-09-26T19:25:00+00:00'}
    for task_id in ('prompt', 'late', 'unknown'):
        bind_task_to_project(root, task_id, project['id'], project['chat_id'], origin={'absent': 'system'})
        write_task_result(root, task_id, 'running', task_attempt=0, started_at='2026-09-24T17:00:00+00:00',
                          project_id=project['id'], chat_id=project['chat_id'])
        monkeypatch.setattr('ouroboros.task_results.utc_now_iso', lambda: ended[task_id] or added[task_id])
        result = write_task_result(root, task_id, 'failed', _terminal_observed=bool(ended[task_id]),
                                   result=f'{task_id.upper()}_ROOM_RESULT')
        monkeypatch.setattr('ouroboros.terminal_projection.utc_now_iso', lambda: added[task_id])
        assert append_terminal_task_projection(root, task_id, {'id': task_id}, result, {})
    direct_server_with_data['start_server']()
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850}, timezone_id='UTC', locale='en-US')
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)

            def notes():
                found = {}
                for task_id in ended:
                    card = page.locator(f'{feed} .chat-live-card[data-task-id="{task_id}"]')
                    card.wait_for(state='attached')
                    if card.get_attribute('data-expanded') != '1':
                        card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
                    found[task_id] = card.locator(':scope > [data-live-timeline]').inner_text()
                return found

            found = notes()
            # The full instants in the interface's one calendar (utils.js absoluteTime).
            assert 'Task ended Sep 24, 2026, 18:18 · Notification added Sep 26, 2026, 19:21' in found['late'], found
            assert 'Task end time not recorded · Notification added Sep 26, 2026, 19:25' in found['unknown'], found
            assert 'Notification added' not in found['prompt'] and 'Task end' not in found['prompt'], found
            _screenshot(page, tmp_path, f'room-terminal-times-{browser_engine}')
            page.reload(wait_until='domcontentloaded')
            _idle(page, '#chat-messages')
            feed = _open_project(page, project)
            assert notes() == found
            page.set_viewport_size({'width': 390, 'height': 844})
            page.evaluate(_FRAMES)
            late = page.locator(f'{feed} .chat-live-card[data-task-id="late"]')
            late.scroll_into_view_if_needed()
            box = late.bounding_box()
            assert box['x'] >= 0 and box['x'] + box['width'] <= 391, box
            _screenshot(page, tmp_path, f'room-terminal-times-narrow-{browser_engine}')
        finally:
            browser.close()


def test_project_card_handled_git_refusal_and_cancel_times(direct_server_with_data, tmp_path, monkeypatch):
    """A handled Git refusal stays in Done's Details; a Stop names its own cause and both clocks."""
    from playwright.sync_api import expect, sync_playwright

    from ouroboros.project_dialogue import append_terminal_task_projection
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tool_call_log import append_call_row
    from tests.ui_console_errors import PageErrors

    fixture = direct_server_with_data
    root = fixture["data_dir"]
    fixture["stop_server"]()
    project = create_project(root, "inventory-cards", name="Garden inventory")
    chat_id = project["chat_id"]
    done, known, unknown = "inventory-checked", "inventory-stopped", "inventory-restored"
    git_preview = "⚠️ GIT_ERROR: unknown revision inventory-before-sort"
    known_reason = "Stopped from the app (Stop now) · The planting plan changed."
    unknown_reason = "The server stopped while this task was still running."
    # The unidentified end has a stored result timestamp too; it is not a cancellation clock.
    cases = [
        (done, "Check the inventory", "2026-09-25T15:19:01Z", "2026-09-25T15:19:09Z", {}),
        (known, "Count the east bed", "2026-09-24T18:18:27Z", "2026-09-26T19:21:43Z",
         {"source": "http_single", "reason": "The planting plan changed."}),
        (unknown, "Count the west bed", "2026-09-25T12:06:00Z", "2026-09-26T19:25:00Z",
         {"source": "snapshot_restore", "reason": "server_shutdown"}),
    ]
    for task_id, name, stored_at, added_at, cancel in cases:
        bind_task_to_project(root, task_id, project["id"], chat_id, origin={"absent": "system"})
        write_task_result(root, task_id, "running", task_attempt=1, started_at="2026-09-24T17:00:00Z",
                          project_id=project["id"], chat_id=chat_id, suggested_name=name)
        monkeypatch.setattr("ouroboros.task_results.utc_now_iso", lambda ts=stored_at: ts)
        result = write_task_result(root, task_id, "cancelled" if cancel else "completed",
                                   _terminal_observed=not cancel, _cancel_observed=task_id == known,
                                   **({"cancel_origin": cancel, "reason_code": "cancelled"} if cancel else
                                      {"result": "The inventory is ready.", "wake_summary": "The inventory is ready.",
                                       "reason_code": "final_message", "tool_calls": 1, "tool_errors": 0}))
        monkeypatch.setattr("ouroboros.terminal_projection.utc_now_iso", lambda ts=added_at: ts)
        assert append_terminal_task_projection(root, task_id, {"id": task_id}, result, {})

    # Two journal observations of ONE read-only call, not a hand-built history API response.
    call = {"task_id": done, "task_attempt": 1, "tool": "vcs_read", "invocation_id": "inventory-git-1"}
    for observation in (
        {"type": "tool_call_started", "ts": "2026-09-25T15:18:02Z"},
        {"type": "tool_call", "ts": "2026-09-25T15:18:03Z", "status": "git_error",
         "is_error": False, "result_preview": git_preview},
    ):
        assert append_call_row({}, root / "logs", {**call, **observation})["task_log"]

    fixture["start_server"]()
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        errors = PageErrors(None, "chromium")
        try:
            for width in (1240, 390):
                page = browser.new_page(viewport={"width": width, "height": 844}, locale="en-US", timezone_id="UTC",
                                        is_mobile=width == 390, has_touch=width == 390)
                errors.watch(page, navigates=False)
                _open(page, fixture["url"])
                feed = _open_project(page, project)
                for task_id in (done, known, unknown):
                    card = page.locator(f'{feed} .chat-live-card[data-task-id="{task_id}"]')
                    summary = card.locator(':scope > [data-live-summary-button]')
                    phase = summary.locator('[data-live-phase]')
                    expect(card).to_have_attribute("data-finished", "1")
                    timeline = card.locator(':scope > [data-live-timeline]')
                    if task_id == done:
                        titles = timeline.locator(':scope > .chat-live-line .chat-live-line-title')
                        refused_title = page.locator(".chat-live-line-title", has_text=re.compile(r"^Git refused the operation$"))
                        refusal = timeline.locator(':scope > .chat-live-line').filter(has=refused_title)
                        expect(refusal).to_be_hidden()
                    disclosure = summary.locator('[data-live-disclosure]')
                    expect(disclosure).to_have_attribute("aria-expanded", "false")
                    disclosure.click()
                    if task_id == done:
                        expect(refusal).to_have_count(1)
                        expect(refusal).to_have_class(re.compile(r"\bwarn\b"))
                        expect(refusal.locator(".chat-live-line-title")).to_be_visible()
                        evidence = titles.filter(has_text=re.compile(r"^\d+ tool calls?\b"))
                        expect(evidence).to_have_text(["1 tool call"], use_inner_text=True)
                        expect(titles.filter(has_text="One of the steps failed")).to_have_count(0)
                        body = refusal.locator(".chat-live-line-body")
                        expect(body).to_have_text(git_preview, use_inner_text=True)
                        shot = "handled-git-refusal"
                    else:
                        body = timeline.locator(':scope > .chat-live-line.cancelled .chat-live-line-body')
                        if task_id == known:
                            expect(body).to_contain_text(known_reason, use_inner_text=True)
                            expect(body).to_contain_text(re.compile(
                                r"Task cancelled Sep 24, 2026, 18:18 · Notification added Sep 26, 2026, 19:21"),
                                use_inner_text=True)
                            expect(body).not_to_contain_text("Task end time not recorded", use_inner_text=True)
                            shot = "cancel-known-time"
                        else:
                            expect(body).to_contain_text(unknown_reason, use_inner_text=True)
                            expect(body).to_contain_text(re.compile(
                                r"Task end time not recorded · Notification added Sep 26, 2026, 19:25"),
                                use_inner_text=True)
                            expect(body).not_to_contain_text(re.compile(r"Task (?:ended|cancelled) "), use_inner_text=True)
                            shot = "cancel-unknown-time"
                    card.scroll_into_view_if_needed()
                    expect(phase).to_have_text("Done" if task_id == done else "Stopped")
                    expect(phase).to_be_in_viewport()
                    expect(body).to_be_visible()
                    expect(body).to_be_in_viewport(ratio=1)
                    _screenshot(page, tmp_path, f"{shot}-{width}")
                page.close()
            assert not errors.unexpected(), errors.report()
        finally:
            browser.close()


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_latest_supersedes_a_held_question_reveal_and_a_later_reveal_lands(direct_server_with_data, browser_engine, tmp_path):
    """A question opened from Main whose detail is still held yields to the reader's ↓; a later
    reveal lands on the question, focuses it and keeps it through a reflow (DESIGN "History edges":
    only an explicit navigation lands anywhere but the newest message)."""
    from ouroboros.projects_registry import create_project, bind_task_to_project
    from ouroboros.task_results import write_task_result
    from playwright.sync_api import sync_playwright

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'navigation-room', name='Addressed history')
    _append(root, 'chat', [{
        'direction': 'in', 'chat_id': project['chat_id'],
        'ts': '2026-09-03T10:00:00Z' if index >= 1180 else '2026-09-01T10:00:00Z',
        'client_message_id': f'navigation-{index}', 'text': f'NAVIGATION_MESSAGE_{index:04d}',
    } for index in range(1200)])
    bind_task_to_project(root, 'continuity-question', project['id'], project['chat_id'], origin={'absent':'system'})
    write_task_result(root, 'continuity-question', 'completed', project_id=project['id'],
        chat_id=project['chat_id'], owner_quiz={'addressed': {
            'quiz_id':'addressed', 'state':'expired_terminal', 'question':'ADDRESSED_QUESTION',
            'options':['Yes', 'No'], 'option_details':['Proceed', 'Wait'], 'asked_at':'2026-09-02T10:00:00Z',
        }})
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={'width':1280, 'height':850})
            page.add_init_script(f'({_FAULT})()')
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            target = page.locator(f'{feed} [data-client-message-id="navigation-650"]')
            button = page.locator('#project-panel-body .chat-scroll-bottom-btn')

            # Begin a targeted navigation through the application's public event.
            # The detail response is held; a newer latest click must win even
            # when the real canonical question later arrives.
            for _ in range(3):
                _step(page, feed, automatic=True)
            target.wait_for(state='attached')
            target.evaluate("""node => {
                const feed = node.closest('.chat-messages');
                feed.dispatchEvent(new WheelEvent('wheel', {deltaY:-1}));
                feed.scrollTop += node.getBoundingClientRect().top - feed.getBoundingClientRect().top - 80;
            }""")
            page.evaluate(_FRAMES)
            page.locator('#project-panel-close').click()
            page.locator(feed).wait_for(state='hidden')  # the room is kept away, whole (room_retire.js)
            page.evaluate("""project => {
                window.__holdQuestion = true;
                window.dispatchEvent(new CustomEvent('ouro:open-project', {
                    detail:{project, task_id:'continuity-question', quiz_id:'addressed'}}));
            }""", project)
            page.wait_for_function('() => Boolean(window.__releaseQuestion)')
            _idle(page, feed)
            # A return finds the room as left (owner 2026-11-03, DESIGN "History edges"): while the reveal is held
            # the kept room still holds the passage read before closing; only the reveal's own landing replaces it.
            assert target.count() == 1, 'the kept room shows the passage it was left on while the reveal is held'
            # Scroll up by a user gesture so the visible button can be activated.
            page.locator(feed).evaluate("n => { n.dispatchEvent(new WheelEvent('wheel', {deltaY:-1})); n.scrollTop -= 350; }")
            page.evaluate(_FRAMES)
            button.click()
            page.evaluate('() => { window.__holdQuestion = false; window.__releaseQuestion(); }')
            _idle(page, feed)
            page.wait_for_timeout(100)
            page.evaluate(_FRAMES)
            assert page.locator(f'{feed} [data-quiz-id="addressed"]').count() == 0
            assert page.locator(feed).evaluate('n => n.scrollHeight - n.scrollTop - n.clientHeight') <= 8

            # A subsequent addressed read lands and remains the reading target
            # after reflow, even though the preceding intent followed latest.
            page.evaluate("""project => window.dispatchEvent(new CustomEvent('ouro:open-project', {
                detail:{project, task_id:'continuity-question', quiz_id:'addressed'}}))""", project)
            quiz = page.locator(f'{feed} [data-quiz-id="addressed"]')
            quiz.wait_for(state='visible')
            _idle(page, feed)
            page.wait_for_function("selector => document.querySelector(selector)?.contains(document.activeElement)",
                                   arg=f'{feed} [data-quiz-id="addressed"]')
            anchor = page.locator(feed).evaluate("""root => {
                const top = root.getBoundingClientRect().top;
                const node = [...root.querySelectorAll('.chat-bubble[data-history-id]')].find(n => n.getBoundingClientRect().bottom > top);
                return {id:node.dataset.historyId, offset:node.getBoundingClientRect().top - top};
            }""")
            page.set_viewport_size({'width':900, 'height':850})
            page.evaluate(_FRAMES)
            page.wait_for_timeout(120)  # allow ResizeObserver → RAF → header-reserve layout to settle
            after = page.locator(f'{feed} [data-history-id="{anchor["id"]}"]').evaluate(
                'n => n.getBoundingClientRect().top - n.closest(".chat-messages").getBoundingClientRect().top')
            if abs(after - anchor['offset']) > 8:
                (tmp_path / f'question-reflow-{browser_engine}.json').write_text(json.dumps(page.locator(feed).evaluate("""root => ({
                    scrollTop:root.scrollTop, rect:root.getBoundingClientRect().toJSON(),
                    visible:[...root.children].filter(n => n.getBoundingClientRect().bottom > root.getBoundingClientRect().top
                        && n.getBoundingClientRect().top < root.getBoundingClientRect().bottom).map(n => ({
                        class:n.className, id:n.dataset.historyId, task:n.dataset.taskId,
                        top:n.getBoundingClientRect().top, bottom:n.getBoundingClientRect().bottom})),
                    scroll:window.__continuityScroll,
                })"""), indent=2))
                _screenshot(page, tmp_path, f'question-reflow-failed-{browser_engine}')
            assert abs(after - anchor['offset']) <= 8
            assert quiz.evaluate('n => n.getBoundingClientRect().bottom > n.closest(".chat-messages").getBoundingClientRect().top')
            _screenshot(page, tmp_path, f'question-after-load-{browser_engine}')
        finally:
            browser.close()


_OFFSET = "n => n.getBoundingClientRect().top - n.closest('.chat-messages').getBoundingClientRect().top"
_FIRST_VISIBLE = """root => {
    const top = root.getBoundingClientRect().top;
    const node = [...root.querySelectorAll('.chat-bubble[data-history-id]')].find(n => n.getBoundingClientRect().bottom > top + 1);
    return node && {id:node.dataset.historyId, offset:node.getBoundingClientRect().top - top, scrollTop:root.scrollTop};
}"""


def test_reply_keeps_the_reading_place_after_viewport_clamps(shell_ui):
    _reply_after_clamp(shell_ui, 'wheel')


def test_key_reply_keeps_the_reading_place_after_viewport_clamps(chromium_ui):
    # A real ArrowUp scrolls Main in headless Chromium; native wheel covers WebKit separately.
    _reply_after_clamp(chromium_ui, 'key')


@pytest.mark.parametrize('gesture', ['wheel', 'key'])
def test_reply_keeps_the_reading_place_in_a_narrow_desktop_window(chromium_ui, gesture):
    _reply_after_clamp(chromium_ui, gesture, width=620)


def test_reply_after_width_only_clamp_uses_the_visible_place(chromium_ui):
    _width_only_clamp(chromium_ui)


def _width_only_clamp(ui):
    # Both windows are docked: the extra width goes to the transcript, not a newly opened sidebar.
    _reply_after_clamp(ui, 'wheel', width=740, wider=1440)


def _reply_after_clamp(shell_ui, gesture, *, width=1280, wider=None):
    """#4033: a reply keeps the passage visible after the desktop window changed."""
    from tests._phone_room_shared import facts, history, shot

    viewport = {'width': width, 'height': 730}
    page = shell_ui['new_page'](viewport=viewport, has_touch=False)
    page.set_default_timeout(7_000)
    rows = [f'Saved message {i:02d}. Look at the position of this line.' for i in range(50)]
    if wider is not None:
        # Rewrap the tail, leaving the positions of the short messages above it unchanged.
        rows = [f'Notebook page {i:02d}.' for i in range(49)]
        rows.append('\n'.join(f'Entry {i}: I marked the blue path from the old railway station to the fountain.'
                              for i in range(1, 10)))
    saved = history(rows)
    replayed = saved['messages'][-1]
    replayed['row_address'] = f'row:1@{replayed["ts"]}#000000000049'
    page.route('**/api/chat/history**', lambda route: route.fulfill(json=saved))
    sockets = []

    def attach(socket):
        sockets.append(socket)
        socket.send(json.dumps({'type': 'connection_profile', 'profile_scope': saved['profile_scope']}))

    page.route_web_socket('**/ws', attach)
    _open(page, shell_ui['url'])
    if width == 620:
        assert page.locator('html').get_attribute('data-layout') == 'stack'
        assert page.locator('html').get_attribute('data-pointer') == 'fine'
    feed = page.locator(MAIN)
    feed.locator('[data-history-id="chat:49"]').wait_for(state='attached')
    # A stable position must come from the app, not Chromium's scroll anchoring.
    feed.evaluate("n => n.style.setProperty('overflow-anchor', 'none')")
    end_gap = 'n => n.scrollHeight - n.clientHeight - n.scrollTop'

    def reading():
        return feed.evaluate("""root => {
            const top = root.getBoundingClientRect().top;
            const node = [...root.querySelectorAll('.chat-bubble[data-history-id]')]
                .find(n => n.getBoundingClientRect().top >= top + 120);
            const text = node?.querySelector('.message'), box = text?.getBoundingClientRect();
            return {id: node?.dataset.historyId, offset: node && node.getBoundingClientRect().top - top,
                    readable: !!box && text.contains(root.ownerDocument.elementFromPoint(box.left + 4, box.top + 8)),
                    layout: root.ownerDocument.documentElement.dataset.layout, width: root.clientWidth,
                    tailHeight: root.querySelector('[data-history-id="chat:49"]').getBoundingClientRect().height,
                    resizing: root.hasAttribute('data-resizing'),
                    top: root.scrollTop, height: root.clientHeight, scrollHeight: root.scrollHeight};
        }""")

    def place(ref):
        return feed.evaluate("""(root, id) => root.querySelector(`[data-history-id="${id}"]`)
            .getBoundingClientRect().top - root.getBoundingClientRect().top""", ref['id'])

    page.evaluate(_FRAMES)
    if gesture == 'key':
        feed.focus()
        for _ in range(3):
            page.keyboard.press('ArrowUp')
    else:
        bound = feed.bounding_box()
        page.mouse.move(bound['x'] + bound['width'] / 2, bound['y'] + 200)
        page.mouse.wheel(0, -110)
    page.wait_for_function("selector => { const n = document.querySelector(selector);"
                           " return n.scrollHeight - n.clientHeight - n.scrollTop > 48; }", arg=MAIN)
    # The reader has come to rest; this transition tests resize+append, not in-flight wheel/keypress animation.
    page.wait_for_timeout(350)
    page.evaluate(_FRAMES)
    before = reading()
    gap = feed.evaluate(end_gap)
    assert 48 < gap < 260, ('the gesture leaves the reader close enough to clamp', gap, before)
    resized = ({**viewport, 'width': wider} if wider is not None
               else {**viewport, 'height': viewport['height'] + round(gap) + 65})
    page.set_viewport_size(resized)
    page.evaluate(_FRAMES)
    expected = reading()
    if wider is not None:
        facts(f'width-resize-{shell_ui["engine"]}', {'before': before, 'after': expected, 'gapBefore': gap,
              'gapAfter': feed.evaluate(end_gap), 'oldRowNow': place(before) if before.get('id') else None})
        assert before['layout'] == expected['layout'] == 'docked', (before, expected)
        assert before['width'] < expected['width'] and before['height'] == expected['height'], (before, expected)
        assert before['readable'] and expected['readable'], (before, expected)
    assert feed.evaluate(end_gap) <= 1, ('the geometry clamps to the end', gap, before, expected)
    clamped_by = place(before) - before['offset']
    assert clamped_by > 20, (before, expected)
    if wider is not None:
        assert page.evaluate('innerHeight') == viewport['height']
        assert before['scrollHeight'] > expected['scrollHeight'], (before, expected)
        # A repeat of the last saved row is not a new reply. It neither mounts a duplicate nor spends the held place.
        sockets[-1].send(json.dumps({'type': 'chat', 'role': 'assistant', 'chat_id': 1, 'content': replayed['text'],
                                     'ts': replayed['ts'], 'row_address': replayed['row_address']}))
        page.evaluate(_FRAMES)
        assert feed.locator(f'[data-row-address="{replayed["row_address"]}"]').count() == 1
        assert abs(place(expected) - expected['offset']) <= 2, 'a replay does not move the clamped passage'
        page.set_viewport_size(viewport)
        page.evaluate(_FRAMES)
        assert abs(place(before) - before['offset']) <= 2, (before, reading())
        page.set_viewport_size(resized)
        page.evaluate(_FRAMES)
        assert feed.evaluate(end_gap) <= 1, reading()
        expected = reading()
        assert expected['readable'], expected
        clamped_by = place(before) - before['offset']
        assert clamped_by > 20, (before, expected)
    else:
        assert expected['height'] > before['height'], (before, expected)

    name = (f'reading-after-clamp-{shell_ui["engine"]}-{gesture}'
            + ('-width' if wider is not None else '-narrow' if width == 620 else ''))
    shot(page, f'{name}-clamped')
    facts(f'{name}-geometry', {'before': before, 'gap': gap, 'clamped': expected, 'before_row_after_clamp': place(before)})
    content = 'Incoming assistant message. ' + 'This reply should appear below the older passage. ' * 42
    assert sockets, 'the SPA opened a socket'
    scroll_height = feed.evaluate('n => n.scrollHeight')
    sockets[-1].send(json.dumps({'type': 'chat', 'role': 'assistant', 'chat_id': 1, 'content': content,
                                 'ts': '2026-11-03T18:00:00Z'}))
    feed.get_by_text('Incoming assistant message.', exact=False).wait_for(state='attached')
    page.evaluate(_FRAMES)
    assert feed.evaluate('n => n.scrollHeight') - scroll_height > clamped_by
    kept, away = place(expected), feed.evaluate(end_gap)
    facts(name, {'before': before, 'gap': gap, 'clamped': expected, 'append': reading(),
                 'tracked': expected['id'], 'offset_after_append': kept, 'gap_after_append': away})
    shot(page, f'{name}-append')
    assert abs(kept - expected['offset']) <= 2 and away > 20, (expected, kept, away)


# A Project feed's presses, scrolls, scrollends and the app's own scrollTop writes, in order: what tells
# a missed thumb, a release without its scrollend and a competing write apart when a drag fails (#2266).
_FEED_EVENTS = """feedId => {
    const log = window.__feedEvents = [];
    const own = node => new RegExp(feedId).test(node?.id || '');
    const find = () => [...document.querySelectorAll('[id$="messages"]')].find(own);
    const note = (type, feed, more) => log.push({type, at: Math.round(performance.now()), ...more,
        ...(feed && {gap: Math.round(feed.scrollHeight - feed.scrollTop - feed.clientHeight), client: feed.clientHeight})});
    for (const type of ['pointerdown', 'pointerup', 'pointercancel'])
        addEventListener(type, event => note(type, find(), {target: event.target?.id || event.target?.nodeName,
            x: event.clientX, y: event.clientY}), {capture: true, passive: true});
    for (const type of ['scroll', 'scrollend'])
        addEventListener(type, event => own(event.target) && note(type, event.target), {capture: true, passive: true});
    addEventListener('resize', () => note('resize', find()), {passive: true});
    const scrollTop = Object.getOwnPropertyDescriptor(Element.prototype, 'scrollTop');
    Object.defineProperty(Element.prototype, 'scrollTop', {...scrollTop, set(value) {
        if (own(this)) note('write', this, {value: Math.round(value), by: (new Error().stack || '').split('\\n').slice(1, 4).join(' < ')});
        scrollTop.set.call(this, value);
    }});
}"""


def _deep_gesture_history(root, narration=''):
    """A Review card, a photo and the reading target live on the third saved page; ``narration``
    lengthens each line of the Review card's own narration."""
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.projects_registry import create_project
    from tests.test_chat_history_paging_browser import _result

    project = create_project(root, 'gesture-room', name='Gesture continuity')
    cid, start = project['chat_id'], datetime(2026, 9, 1, tzinfo=timezone.utc)
    at = lambda index, seconds=0: (start + timedelta(minutes=index, seconds=seconds)).isoformat()
    image = base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jWQAAAABJRU5ErkJggg==')
    image_name = f'chat-media-{hashlib.sha256(image).hexdigest()}.png'
    store_task_artifact_bytes(root, 'gesture-media', image_name, image)
    rows = [{'direction': 'in', 'chat_id': cid, 'ts': at(index), 'client_message_id': f'gesture-{index}',
             'text': f'Gesture message {index:04d}. Reading the original discussion across archive pages.'}
            for index in range(900)]
    rows[425] = {'direction': 'out', 'chat_id': cid, 'ts': at(425), 'type': 'photo', 'task_id': 'gesture-media',
                 'text': 'Held photo', 'caption': 'Held photo', 'mime': 'image/png',
                 'download_url': f'/api/tasks/gesture-media/artifacts/{image_name}'}
    _append(root, 'chat', rows)
    review = {'panels': [{'panel_id': 'gesture-panel', 'surface': 'task_acceptance', 'aggregate_signal': 'PASS',
                          'transport_status': 'success', 'parse_status': 'valid',
                          'reason': 'DEEP_REVIEW_DETAIL ' + 'Reviewed evidence stays readable. ' * 12, 'actors': []}]}
    _append(root, 'progress', [
        *[{'ts': at(420, index), 'chat_id': cid, 'task_id': 'deep-review',
           'content': f'Deep review narration {index}. ' + 'Inspecting retained history. ' * 6 + narration}
          for index in range(3)],
        *[{'ts': at(700 + index // 2, index % 2), 'chat_id': cid, 'task_id': 'later-work',
           'content': f'Later work {index:03d}'} for index in range(200)],
    ])
    for task_id, extra in [('deep-review', {'review_projection': review, 'suggested_name': 'Deep review card'}),
                           ('later-work', {}), ('gesture-media', {})]:
        _result(root, task_id, chat_id=cid, project_id=project['id'], **extra)
    return project, image_name


def _bookmark_place(page, node, offset=30):
    node.evaluate("""(node, offset) => {
        const feed = node.closest('.chat-messages');
        feed.dispatchEvent(new WheelEvent('wheel', {deltaY:-1}));
        feed.scrollTop += node.getBoundingClientRect().top - feed.getBoundingClientRect().top - offset;
    }""", offset)
    page.evaluate(_FRAMES)
    return node.evaluate(_OFFSET)


def _nested_full_output_history(root, card_after=49):
    """A Project card whose child line holds a long fetched full output, between saved talk."""
    from ouroboros.projects_registry import create_project

    project = create_project(root, 'nested-scroll-room', name='Nested scroll history')
    cid = project['chat_id']
    full = ''.join(f'Retained paragraph {index:03d}. ' + 'The full output stays readable in place. ' * 3 + '\n\n'
                   for index in range(120)) + 'UNIQUE_NESTED_TAIL'
    lineage = {'subagent_task_id': 'nested-child', 'parent_task_id': 'nested-parent',
               'root_task_id': 'nested-parent', 'delegation_role': 'subagent', 'subagent_role': 'Archive reader'}
    # 150 recent human rows leave 50 on an older page; by default the card
    # opens the recent window, right below its Load-older boundary.
    def minute(index):
        return f'2026-09-01T{10 + index // 60:02d}:{index % 60:02d}'
    at = minute(card_after)
    _append(root, 'chat', [
        {'direction': 'in', 'chat_id': cid, 'ts': f'{minute(index)}:00Z',
         'client_message_id': f'nested-{index}', 'text': f'Nested context {index:03d}'} for index in range(200)])
    _append(root, 'progress', [
        {'chat_id': cid, 'ts': f'{at}:30Z', 'task_id': 'nested-parent', 'content': 'Parent narration'},
        {'chat_id': cid, 'ts': f'{at}:31Z', 'task_id': 'nested-child', **lineage,
         'subagent_event': 'completed', 'status': 'completed', 'content': 'Child finished',
         'result': full[:4000], 'result_truncated': True}])
    _result(root, 'nested-parent', chat_id=cid, project_id=project['id'], result='Parent finished.')
    _result(root, 'nested-child', chat_id=cid, project_id=project['id'], result=full, **lineage)
    return project


def _open_nested_full_output(page, url, project):
    _open(page, url)
    feed = _open_project(page, project)
    parent = page.locator(f'{feed} .chat-live-card[data-task-id="nested-parent"]')
    child = page.locator(f'{feed} .chat-live-card[data-task-id="nested-child"]')
    for card in (parent, child):
        card.wait_for(state='attached')
        if card is child:  # a helper is read under its root's map once picked there
            pick_on_map(page, 'nested-child', within=feed)
        if card.get_attribute('data-expanded') != '1':
            card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
    line = child.locator(':scope > [data-live-timeline] > .chat-live-line.expandable')
    line.locator('[data-live-line-toggle]').click()
    body = line.locator(':scope > .chat-live-line-body-full')
    body.get_by_text('UNIQUE_NESTED_TAIL', exact=False).wait_for(state='attached')
    page.evaluate(_FRAMES)
    return feed, child, line, body


# Where a reader's pointer is over `node`: the middle of the part of it that shows in its feed, above the composer that
# floats over the feed's foot; `room` is that part's height and `over` whether the pointer there reaches `node` itself.
_SEEN_POINT = """node => { const feed = node.closest('.chat-messages'), r = node.getBoundingClientRect(), f = feed.getBoundingClientRect();
    const composer = feed.closest('#page-chat, .chat-instance-panel')?.querySelector(':is(#chat-input-area, .chat-input-area)');
    const top = Math.max(r.top, f.top), bottom = Math.min(r.bottom, f.bottom, composer?.getBoundingClientRect().top ?? f.bottom);
    const x = r.left + r.width / 2, y = (top + bottom) / 2;
    return {x, y, room: bottom - top, over: node.contains(document.elementFromPoint(x, y))}; }"""


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_wheel_inside_full_output_neither_pages_nor_follows_until_its_edge(direct_server_with_data, browser_engine, tmp_path):
    """#1347 A: a real wheel scrolls the bounded output it is over; only at its edge does it move the feed."""
    from playwright.sync_api import sync_playwright

    project = _nested_full_output_history(direct_server_with_data['data_dir'])
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            # The helper's card stands under its root's map: a room this tall shows its output above the composer that
            # floats over the feed's foot while the feed stands at its top.
            page = browser.new_page(viewport={'width': 1280, 'height': 1000})
            feed, _child, _line, body = _open_nested_full_output(page, direct_server_with_data['url'], project)
            root = page.locator(feed)
            # Clicking the disclosures scrolled the card into view; settle at the
            # feed top without a gesture, so no archive read has been asked for.
            root.evaluate('feed => { feed.scrollTop = 0; }')
            page.evaluate(_FRAMES)
            body.evaluate('n => { n.scrollTop = Math.round((n.scrollHeight - n.clientHeight) / 2); }')
            page.evaluate(_FRAMES)
            aim = body.evaluate(_SEEN_POINT)
            assert aim['room'] > 40 and aim['over'], aim   # the wheel turns over the output itself
            assert root.evaluate('n => n.scrollTop') < 80
            before = {'reads': page.evaluate('() => window.__historyReads.length'),
                      'feed': root.evaluate('n => n.scrollTop'), 'body': body.evaluate('n => n.scrollTop')}
            page.mouse.move(aim['x'], aim['y'])
            page.mouse.wheel(0, -240)
            page.wait_for_timeout(400)
            page.evaluate(_FRAMES)
            after = {'reads': page.evaluate('() => window.__historyReads.length'),
                     'feed': root.evaluate('n => n.scrollTop'), 'body': body.evaluate('n => n.scrollTop')}
            (tmp_path / f'nested-wheel-{browser_engine}.json').write_text(json.dumps({'before': before, 'after': after}, indent=2))
            _screenshot(page, tmp_path, f'nested-wheel-{browser_engine}')
            assert after['body'] < before['body'], (before, after)
            assert abs(after['feed'] - before['feed']) <= 1, (before, after)
            assert after['reads'] == before['reads'], 'a wheel the full output consumed must not page the archive'

            # At the output's top edge the wheel chains to its card timeline, the
            # next bounded box that can still move: it scrolls; the feed still does not.
            timeline = body.locator('xpath=ancestor::*[@data-live-timeline][1]')
            timeline.evaluate('n => { n.scrollTop = n.scrollHeight; }')
            body.evaluate('n => { n.scrollTop = 0; }')
            page.evaluate(_FRAMES)
            chained = {'timeline': timeline.evaluate('n => n.scrollTop'), 'feed': root.evaluate('n => n.scrollTop')}
            assert chained['timeline'] > 0, chained
            inner = body.evaluate(_SEEN_POINT)
            assert inner['room'] > 20 and inner['over'], inner
            page.mouse.move(inner['x'], inner['y'])
            page.mouse.wheel(0, -240)
            page.wait_for_timeout(400)
            page.evaluate(_FRAMES)
            assert timeline.evaluate('n => n.scrollTop') < chained['timeline']
            assert abs(root.evaluate('n => n.scrollTop') - chained['feed']) <= 1
            assert page.evaluate('() => window.__historyReads.length') == before['reads'], 'the timeline absorbed it'

            # With the output and its card timeline at their top edges, the same
            # real wheel reaches the feed top.
            body.evaluate('n => { n.scrollTop = 0; n.closest("[data-live-timeline]").scrollTop = 0; }')
            page.evaluate(_FRAMES)
            page.mouse.wheel(0, -240)
            page.wait_for_function('n => window.__historyReads.length > n', arg=before['reads'], timeout=30_000)
            _idle(page, feed)
            assert page.locator(f'{feed} [data-client-message-id="nested-10"]').count() == 1
            _screenshot(page, tmp_path, f'nested-wheel-edge-{browser_engine}')
        finally:
            browser.close()


# #1524: a real wheel with the pointer on a named part of a card moves the feed exactly as far as the
# same wheel moves it over plain feed in that engine and page: the engine's own step, never a constant,
# since a Linux WebKit run has moved a feed by about half a wheel's delta. The part is first brought to
# the middle of the feed by script (a script decides no reading intent), so the feed has room both ways.
_AIM_AT_PART = """(part, [feedSelector, bare]) => {
    const feed = document.querySelector(feedSelector);
    const mid = feed.getBoundingClientRect().top + feed.getBoundingClientRect().height / 2;
    let box = part.getBoundingClientRect();
    feed.scrollTop += (box.top + box.height / 2) - mid;
    box = part.getBoundingClientRect();
    let x = box.left + Math.min(box.width - 3, Math.max(6, box.width * 0.3));
    let y = Math.min(box.bottom - 2, Math.max(box.top + 2, mid));
    // ``bare``: where the part's own box is hit (a gap or its padding), as the UI lane's wheel once hit a
    // bare actions row; a part with no such point keeps the default point, and onSelf says which it was.
    scan: for (const row of bare ? [box.top + box.height / 2, box.bottom - 2, box.top + 2] : []) {
        for (let column = box.left + 2; column < box.right - 1; column += 3) {
            if (document.elementFromPoint(column, row) === part) { x = column; y = row; break scan; }
        }
    }
    const hit = document.elementFromPoint(x, y);
    return {x, y, onPart: part === hit || part.contains(hit), onSelf: part === hit,
            hit: hit && (hit.className || hit.tagName),
            up: feed.scrollTop, down: feed.scrollHeight - feed.clientHeight - feed.scrollTop};
}"""
# A point of the feed with no card and no clipping or scrolling box between it and the feed.
_PLAIN_POINT = """feedSelector => {
    const feed = document.querySelector(feedSelector);
    const box = feed.getBoundingClientRect();
    const plain = node => {
        if (!node || !(node === feed || feed.contains(node))) return false;
        for (let el = node; el !== feed; el = el.parentElement) {
            if (el.classList.contains('chat-live-card') || getComputedStyle(el).overflowY !== 'visible') return false;
        }
        return true;
    };
    for (let row = 0; row < 24; row++) {
        const y = box.top + box.height / 2 + (row % 2 ? -1 : 1) * Math.ceil(row / 2) * 16;
        for (let x = box.right - 24; x > box.left + 4; x -= 12) {
            const hit = document.elementFromPoint(x, y);
            if (plain(hit)) return {x, y, hit: hit.className || hit.tagName, up: feed.scrollTop,
                                    down: feed.scrollHeight - feed.clientHeight - feed.scrollTop};
        }
    }
    return null;
}"""
# The feed's and the probed part's scrollTop once both have stopped for six frames; after a wheel
# (``from`` given), only once they moved or 600 ms passed, so a late-starting scroll is not read as none.
_SETTLED_TOPS = """([feedSelector, partIsScroller, from]) => new Promise(done => {
    const feed = document.querySelector(feedSelector);
    const part = partIsScroller ? document.querySelector('[data-wheel-probe]') : null;
    const read = () => [feed.scrollTop, part ? part.scrollTop : 0];
    const start = performance.now();
    let last = read(), still = 0;
    const tick = () => {
        const now = read();
        still = now[0] === last[0] && now[1] === last[1] ? still + 1 : 0;
        last = now;
        const moved = !from || now[0] !== from[0] || now[1] !== from[1];
        if (still >= 6 && (moved || performance.now() - start > 600)) done(now);
        else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
})"""


def _wheel_at(page, feed, x, y, dy, scroller=False):
    """One real wheel at (x, y): how far the feed and the probed part moved, settled before and after."""
    page.mouse.move(x, y)
    before = page.evaluate(_SETTLED_TOPS, [feed, scroller, None])
    page.mouse.wheel(0, dy)
    after = page.evaluate(_SETTLED_TOPS, [feed, scroller, before])
    return {'feed': round(after[0] - before[0], 2), 'part': round(after[1] - before[1], 2)}


def _plain_step(page, feed, dy):
    """How far this engine moves the feed for one wheel of ``dy`` over plain feed, from its middle."""
    page.locator(feed).evaluate('n => { n.scrollTop = Math.round((n.scrollHeight - n.clientHeight) / 2); }')
    page.evaluate(_FRAMES)
    tries = []
    for _ in range(3):  # an engine may drop a wheel; only this reference may be asked again
        point = page.evaluate(_PLAIN_POINT, feed)
        assert point and min(point['up'], point['down']) > 4 * abs(dy), ('no plain feed with room both ways', point)
        tries.append(dict(_wheel_at(page, feed, point['x'], point['y'], dy), hit=point['hit']))
        if tries[-1]['feed']:
            break
    assert tries[-1]['feed'] * dy > 0, ('a wheel over plain feed did not move it: nothing to compare with', tries)
    return tries[-1]['feed'], tries


def _wheel_over(page, feed, part, dy, scroller=False, bare=False):
    """One real wheel over ``part``: how far the feed and (for a scroller) the part moved, and what it hit."""
    part.evaluate("n => { document.querySelectorAll('[data-wheel-probe]').forEach(m => m.removeAttribute('data-wheel-probe'));"
                  " n.setAttribute('data-wheel-probe', ''); }")
    aim = part.evaluate(_AIM_AT_PART, [feed, bare])
    assert aim['onPart'], ('the pointer is not on the named part', aim)
    assert min(aim['up'], aim['down']) > 4 * abs(dy), ('the feed has no room both ways', aim)
    page.evaluate(_FRAMES)
    return dict(_wheel_at(page, feed, aim['x'], aim['y'], dy, scroller), hit=aim['hit'], on_self=aim['onSelf'])


def _toggle_card(page, card, expanded):
    if (card.get_attribute('data-expanded') == '1') != expanded:
        card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
        page.evaluate(_FRAMES)
        assert (card.get_attribute('data-expanded') == '1') == expanded


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_wheel_aimed_at_a_card_moves_the_feed_unless_a_scroller_there_consumes_it(
        direct_server_with_data, browser_engine, tmp_path):
    """#1524: a real wheel moves the feed exactly as far as the same wheel over plain feed, on the heading
    and summary row of a collapsed or an expanded root or child card, and on the heading, foot, actions
    row and action button of Main's live card, whose actions row is where the UI lane's Linux WebKit once
    saw a wheel scroll nothing.
    A bounded scroller there takes the wheel instead, and a part that swallows it is told apart, so a
    swallowed wheel could not pass as this. The claim is this engine run's: Linux WebKit and the system
    WKWebView are their own runs."""
    from playwright.sync_api import sync_playwright
    from tests.ui_chat_viewport_smoke import _emit_ws_frame

    project = _nested_full_output_history(direct_server_with_data['data_dir'], card_after=120)
    dy = 120
    seen = {'wheel': dy}

    def check(key, moved, feed_by, part_by=0):
        seen[key] = moved
        assert abs(moved['feed'] - feed_by) <= 1 and abs(moved['part'] - part_by) <= 1, (key, moved, feed_by, part_by)

    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        seen['browser'] = f'{browser_engine} {browser.version}'
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            feed, _child, _line, _body = _open_nested_full_output(page, direct_server_with_data['url'], project)
            step = {}
            for sign in (1, -1):
                step[sign], seen[f'plain feed {sign * dy}'] = _plain_step(page, feed, sign * dy)

            def card(task):
                return page.locator(f'{feed} .chat-live-card[data-task-id="{task}"]')

            def over_card_parts(task, expanded):
                for name, selector in (('heading', ':scope > [data-live-summary-button] .chat-live-title'),
                                       ('summary row', ':scope > [data-live-summary-button]')):
                    for sign in (1, -1):
                        check(f'{task} {"expanded" if expanded else "collapsed"} {name} {sign * dy}',
                              _wheel_over(page, feed, card(task).locator(selector).first, sign * dy), step[sign])

            # A child's card lives in its parent's; a collapsed parent hides it, so the child goes first.
            for task in ('nested-child', 'nested-parent'):
                _toggle_card(page, card(task), True)
                over_card_parts(task, True)
            for task in ('nested-child', 'nested-parent'):
                _toggle_card(page, card(task), False)
                over_card_parts(task, False)

            # A bounded scroller under the pointer, at mid-range, takes the wheel and the feed stays: the
            # child's full output, a box inside the child card inside its parent.
            for task in ('nested-parent', 'nested-child'):
                _toggle_card(page, card(task), True)
                if task == 'nested-parent':  # the closed root put its team away: its helper is picked on the map again
                    pick_on_map(page, 'nested-child', within=feed)
            line = card('nested-child').locator(':scope > [data-live-timeline] > .chat-live-line.expandable')
            output = line.locator(':scope > .chat-live-line-body-full')
            if not output.is_visible():
                line.locator('[data-live-line-toggle]').click()
            output.get_by_text('UNIQUE_NESTED_TAIL', exact=False).wait_for(state='attached')
            room = output.evaluate('n => { n.scrollTop = Math.round((n.scrollHeight - n.clientHeight) / 2);'
                                   ' return Math.min(n.scrollTop, n.scrollHeight - n.clientHeight - n.scrollTop); }')
            assert room > 2 * dy, ('the full output needs room both ways', room)
            moved = _wheel_over(page, feed, output, dy, scroller=True)
            seen['nested scroller'] = moved
            assert moved['part'] > 0 and abs(moved['feed']) <= 1, moved

            # The control: a box that swallows the wheel, put in the same feed. If a swallowed wheel moved
            # anything here, the checks above could not tell a swallowed wheel from a passed one.
            page.evaluate("""feedSelector => {
                const box = document.createElement('div');
                box.dataset.wheelControl = '';
                box.style.cssText = 'height:140px;overflow:auto;flex:none;align-self:stretch';
                box.innerHTML = '<div style="height:600px">control</div>';
                box.addEventListener('wheel', event => event.preventDefault(), {passive: false});
                const first = document.querySelector(feedSelector + ' .chat-live-card');
                first.parentElement.insertBefore(box, first);
                box.scrollTop = 200;
            }""", feed)
            check('swallowing control', _wheel_over(page, feed, page.locator(f'{feed} [data-wheel-control]'), dy,
                                                    scroller=True), 0)

            # Main's live card: its heading and its actions row (a run that can be stopped).
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            _open(page, direct_server_with_data['url'])
            stamp = lambda index: f'2026-11-01T10:{index // 60:02d}:{index % 60:02d}+00:00'
            for index in range(12):
                _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'content': 'Earlier message. ' * 12,
                                      'client_message_id': f'wheel-pre-{index}', 'ts': stamp(index)})
            for index in range(6):
                _emit_ws_frame(page, {'type': 'chat', 'role': 'assistant', 'is_progress': True, 'narration': True,
                                      'cancelable': True, 'chat_id': 1, 'task_id': 'wheel-live',
                                      'content': f'Live narration {index}. ' + 'Checking each result. ' * 4,
                                      'ts': stamp(30 + index)})
            for index in range(12):
                _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'content': 'Later message. ' * 12,
                                      'client_message_id': f'wheel-post-{index}', 'ts': stamp(60 + index)})
            live = page.locator(f'{MAIN} .chat-live-card[data-task-id="wheel-live"]')
            live.wait_for(state='visible')
            for sign in (1, -1):
                step[sign], seen[f'main plain feed {sign * dy}'] = _plain_step(page, MAIN, sign * dy)
            for expanded in (True, False):
                _toggle_card(page, live, expanded)
                for name, selector, bare in (('heading', ':scope > [data-live-summary-button] .chat-live-title', False),
                                             ('foot', ':scope > .chat-live-foot', True),
                                             ('actions', ':scope .chat-live-actions', True),
                                             ('action button', ':scope .chat-live-actions .btn', False)):
                    part = live.locator(selector).first
                    assert part.count() == 1 and part.is_visible(), (expanded, name)
                    for sign in (1, -1):
                        check(f'live {"expanded" if expanded else "collapsed"} {name} {sign * dy}',
                              _wheel_over(page, MAIN, part, sign * dy, bare=bare), step[sign])
        finally:
            (_evidence_dir(tmp_path) / f'card-wheel-{browser_engine}.json').write_text(json.dumps(seen, indent=2))
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_feed_scrollbar_drag_to_the_live_edge_follows_new_replies(direct_server_with_data, browser_engine, tmp_path):
    """#1347 A: dragging the feed's own scrollbar to the bottom leads to the present;
    a drag released away from it stays there even when a resize later reaches the end."""
    from playwright.sync_api import sync_playwright

    from ouroboros.projects_registry import create_project
    from tests.test_chat_history_paging_browser import _evidence_dir
    from tests.ui_chat_viewport_smoke import _emit_ws_frame

    root = direct_server_with_data['data_dir']
    project = create_project(root, 'scrollbar-room', name='Scrollbar drag')
    cid = project['chat_id']
    _append(root, 'chat', [
        {'direction': 'in', 'chat_id': cid, 'ts': f'2026-09-01T10:{index:02d}:00Z',
         'client_message_id': f'drag-{index}', 'text': f'Scrollbar context {index:02d}'} for index in range(60)])
    facts = {'presses': []}
    with sync_playwright() as pw:
        # Classic scrollbars: headless Chromium hides them by default.
        options = {'ignore_default_args': ['--hide-scrollbars']} if browser_engine == 'chromium' else {}
        browser = getattr(pw, browser_engine).launch(headless=True, **options)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(f'({_FEED_EVENTS})({json.dumps("^pchat-.*-messages$")})')
            _open(page, direct_server_with_data['url'])
            feed = _open_project(page, project)
            root_feed = page.locator(feed)
            # The panel slides in (--motion-open) and can still be moving after the room settles:
            # a press measured before it stops lands beside the 6px scrollbar and drags nothing.
            root_feed.evaluate("""feed => Promise.all(document.getAnimations()
                .filter(motion => motion.effect?.target?.contains?.(feed) && motion.effect.getComputedTiming().endTime !== Infinity)
                .map(motion => motion.finished.catch(() => {})))""")
            bar = facts['bar'] = root_feed.evaluate('n => n.offsetWidth - n.clientWidth')
            assert bar > 0, 'a classic feed scrollbar is present'
            _bookmark_place(page, page.locator(f'{feed} [data-client-message-id="drag-10"]'), 40)
            thumb_js = """n => n.getBoundingClientRect().top
                + (n.scrollTop + n.clientHeight / 2) / n.scrollHeight * n.clientHeight"""
            end_gap = 'n => n.scrollHeight - n.scrollTop - n.clientHeight'

            def drag(to_y, hold=0):
                box = root_feed.bounding_box()  # where the scrollbar is at this press
                press = {'x': box['x'] + box['width'] - bar / 2, 'y': root_feed.evaluate(thumb_js), 'to_y': to_y}
                facts['presses'].append(press)
                page.mouse.move(press['x'], press['y'])
                page.mouse.down()
                page.mouse.move(press['x'], to_y, steps=12)
                if hold:
                    page.wait_for_timeout(hold)
                page.mouse.up()
                page.evaluate(_FRAMES)
                press['gap'] = root_feed.evaluate(end_gap)
                return press['gap']

            def reply(key):
                _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': cid, 'content': f'A new reply {key}',
                                      'ts': '2026-09-01T11:30:00Z', 'client_message_id': key, 'sender_session_id': 'other-tab'})
                page.locator(f'{feed} [data-client-message-id="{key}"]').wait_for(state='attached')
                page.evaluate(_FRAMES)

            dragged = facts['dragged'] = drag(root_feed.evaluate('n => n.getBoundingClientRect().bottom') - 2)
            assert dragged <= 2, dragged
            reply('drag-new')
            gap = facts['gap'] = root_feed.evaluate(end_gap)
            _screenshot(page, tmp_path, f'scrollbar-drag-follows-{browser_engine}')
            assert gap <= 2, f'the dragged-to-bottom feed follows the new reply ({gap}px short)'

            # Released a little above the end; a taller window then clamps the feed
            # to its end. Only the release decided following: a new reply stays below.
            # The thumb rests before the release, as a hand's does: WebKit then reports the
            # drag's last scroll and its scrollend before the release, none after it.
            ratio = root_feed.evaluate('n => n.scrollHeight / n.clientHeight')
            released = facts['released'] = drag(root_feed.evaluate(thumb_js) - 90 / ratio, hold=300)
            assert 48 < released < 150, released
            page.set_viewport_size({'width': 1280, 'height': 1000})
            page.wait_for_timeout(150)
            page.evaluate(_FRAMES)
            resized = facts['resized'] = root_feed.evaluate(end_gap)
            assert resized <= 2, ('the taller window clamps the feed to its end', released, resized)
            first = facts['first'] = root_feed.evaluate(_FIRST_VISIBLE)
            reply('drag-away')
            kept = facts['kept'] = page.locator(f'{feed} [data-history-id="{first["id"]}"]').evaluate(_OFFSET)
            away = facts['away'] = root_feed.evaluate(end_gap)
            _screenshot(page, tmp_path, f'scrollbar-drag-released-away-{browser_engine}')
            assert abs(kept - first['offset']) <= 2 and away > 20, ('a drag released away does not follow', first, kept, away)
            assert page.evaluate('() => window.__historyReads.every(read => !read.cursor)'), 'a scrollbar drag pages nothing'
        finally:
            try:
                facts['events'] = page.evaluate('() => window.__feedEvents')
            except Exception as error:  # the measured facts still go out with the page gone
                facts['events'] = repr(error)
            (_evidence_dir(tmp_path) / f'scrollbar-drag-{browser_engine}.json').write_text(json.dumps(facts, indent=1))
            browser.close()


@pytest.mark.parametrize('browser_engine', ['chromium', 'webkit'])
def test_scrollbar_drag_released_away_stays_when_last_question_copy_remains_visible(
        direct_server_with_data, browser_engine, tmp_path):
    """A scrollbar drag away from the end does not follow new replies. Expiry
    cannot remove a still-visible last question and falsely clamp it to the end."""
    from urllib.parse import urlsplit

    from playwright.sync_api import sync_playwright

    from tests.test_chat_history_paging_browser import _evidence_dir
    from tests.ui_chat_viewport_smoke import _OBSERVE_STATE_READS, _emit_ws_frame

    root = direct_server_with_data['data_dir']
    _append(root, 'chat', [
        {'direction': 'in', 'chat_id': 1, 'ts': f'2026-09-01T10:{index:02d}:00Z',
         'client_message_id': f'main-{index}', 'text': f'Main context {index:02d}'} for index in range(60)])
    question = {'task_id': 'retire-task', 'quiz_id': 'retire-q', 'quiz_state': 'open', 'project_id': 'retire-room',
                'project_name': 'Retire room', 'project_chat_id': 12, 'question': 'Keep this copy of the output?',
                'options': ['Yes', 'No'], 'ts': '2026-09-01T11:00:00Z'}
    facts = {}
    with sync_playwright() as pw:
        options = {'ignore_default_args': ['--hide-scrollbars']} if browser_engine == 'chromium' else {}
        browser = getattr(pw, browser_engine).launch(headless=True, **options)
        try:
            page = browser.new_page(viewport={'width': 1280, 'height': 850})
            page.add_init_script(f'({_FEED_EVENTS})({json.dumps("^chat-messages$")})')
            page.add_init_script(f'({_OBSERVE_STATE_READS})()')
            # Main keeps a question copy only while a complete census names it (chat_decision.js
            # syncCurrentQuestions); as on a real host, this one is named until it is answered.
            census = {'current_questions': [question], 'current_questions_complete': True}

            def state_read(route):
                response = route.fetch()
                route.fulfill(response=response, json={**response.json(), **census})

            page.route(lambda url: urlsplit(url).path == '/api/state', state_read)
            page.route('**/api/tasks/retire-task', lambda route: route.fulfill(json={
                'task_id': 'retire-task', 'project_id': 'retire-room',
                'question_rooms': {'retire-q': {'state': 'known', 'chat_id': 12, 'project_id': 'retire-room'}},
                'owner_quiz': {'retire-q': {**question, 'state': 'open', 'asked_at': question['ts']}}}))
            _open(page, direct_server_with_data['url'])
            feed = page.locator(MAIN)
            _emit_ws_frame(page, {**question, 'type': 'chat', 'chat_id': 1, 'role': 'system',
                                  'system_type': 'project_question_pointer'})
            copy = page.locator(f'{MAIN} .chat-quiz-card[data-quiz-id="retire-q"]')
            copy.wait_for(state='visible')
            # A census read made since the copy appeared has applied (one may have been in flight before it).
            census_since = '(settled) => window.__stateReadsInFlight === 0 && window.__stateReadsSettled >= settled + 2'
            page.wait_for_function(census_since, arg=page.evaluate('() => window.__stateReadsSettled'))
            assert copy.count() == 1, 'the census names the open copy: it stays'
            _emit_ws_frame(page, {'type': 'quiz_state', 'task_id': 'retire-task', 'quiz_id': 'retire-q',
                                  'state': 'answered', 'answered_index': 0})
            copy.get_by_text('You answered', exact=True).wait_for()
            census['current_questions'] = []
            page.wait_for_function(census_since, arg=page.evaluate('() => window.__stateReadsSettled'))
            page.evaluate(_FRAMES)
            bar = facts['bar'] = feed.evaluate('n => n.offsetWidth - n.clientWidth')
            assert bar > 0, 'a classic feed scrollbar is present'
            end_gap = 'n => n.scrollHeight - n.scrollTop - n.clientHeight'
            assert feed.evaluate(end_gap) <= 2, 'Main opens at its newest message, the copy at the bottom'
            facts['copy_height'] = copy.evaluate('n => n.closest(".chat-bubble").getBoundingClientRect().height')
            # Released a little above the end, the thumb at rest first (WebKit then reports the
            # drag's scrollend before the release). The last question is still in the viewport.
            box = feed.bounding_box()
            x = box['x'] + box['width'] - bar / 2
            y = feed.evaluate("""n => n.getBoundingClientRect().top
                + (n.scrollTop + n.clientHeight / 2) / n.scrollHeight * n.clientHeight""")
            ratio = feed.evaluate('n => n.scrollHeight / n.clientHeight')
            page.mouse.move(x, y)
            page.mouse.down()
            page.mouse.move(x, y - 90 / ratio, steps=12)
            page.wait_for_timeout(300)
            page.mouse.up()
            page.evaluate(_FRAMES)
            facts['released_events'] = page.evaluate('() => window.__feedEvents.filter(e => e.type === "pointerup").length')
            released = facts['released'] = feed.evaluate(end_gap)
            assert 20 < released < facts['copy_height'], facts
            assert copy.evaluate("""n => n.getBoundingClientRect().bottom > n.closest('#chat-messages').getBoundingClientRect().top
                && n.getBoundingClientRect().top < n.closest('#chat-messages').getBoundingClientRect().bottom""")
            first = facts['first'] = feed.evaluate(_FIRST_VISIBLE)
            page.wait_for_timeout(5500)
            assert copy.count() == 1, 'expiry alone removed the visible copy and clamped the feed'
            assert abs(feed.evaluate(end_gap) - released) <= 2, facts
            _screenshot(page, tmp_path, f'scrollbar-visible-quiz-before-reply-{browser_engine}')
            _emit_ws_frame(page, {'type': 'chat', 'role': 'user', 'chat_id': 1, 'content': 'A new reply after the retirement',
                                  'ts': '2026-09-01T11:30:00Z', 'client_message_id': 'main-after',
                                  'sender_session_id': 'other-tab'})
            page.locator(f'{MAIN} [data-client-message-id="main-after"]').wait_for(state='attached')
            page.evaluate(_FRAMES)
            kept = facts['kept'] = feed.evaluate('(root, id) => root.querySelector(`[data-history-id="${id}"]`)'
                                                 '.getBoundingClientRect().top - root.getBoundingClientRect().top', first['id'])
            away = facts['away'] = feed.evaluate(end_gap)
            _screenshot(page, tmp_path, f'scrollbar-visible-quiz-after-reply-{browser_engine}')
            assert abs(kept - first['offset']) <= 2 and away > 20, ('a new reply does not make the drag follow', facts)
            assert page.evaluate('() => window.__historyReads.every(read => !read.cursor)'), 'a scrollbar drag pages nothing'
        finally:
            try:
                facts['events'] = page.evaluate('() => window.__feedEvents')
            except Exception as error:  # the measured facts still go out with the page gone
                facts['events'] = repr(error)
            (_evidence_dir(tmp_path) / f'scrollbar-retire-{browser_engine}.json').write_text(json.dumps(facts, indent=1))
            browser.close()
