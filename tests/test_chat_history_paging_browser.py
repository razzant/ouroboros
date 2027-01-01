"""Positive browser acceptance over real retained history and its gateway.

The history is the server's dialogue store: rows stored as the server stores them,
and the frozen JSONL archive of an older install imported as the upgrade imports it.
Only the request transport can be held/failed; every successful page and cursor
comes from the real history endpoint. The shared server uses its local mock LLM.
The layout-count guard at the end is the exception: its pages come from
web/tests/history_layout_fixture.html, the real chat instance over a stubbed transport.
"""
from __future__ import annotations

import base64
import hashlib
import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from ouroboros import dialogue_store
from tests import _dialogue as dialogue_test
from tests._landing_marks import record_marks, start_landing
from tests._shared import producer_evidence_dir
from tests._room_archive_world import lost_registry
from tests._store_shared import seed_result
from tests._task_map_shared import pick_on_map
from tests.test_ui_smoke_playwright import direct_server_with_data as direct_server_with_data
from tests.ui_chat_viewport_smoke import _CAPTURE_TEST_SOCKET, _SETTLE_RESTORE_FRAMES, _emit_ws_frame

pytestmark = [pytest.mark.ui_browser]
MAIN = "#chat-messages"
HISTORY_URL = "/api/chat/history"
_FRAMES = "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
_EDGE_SCROLL = """(root, direction) => {
    root.scrollTop = direction === 'older' ? 0 : root.scrollHeight;
    root.dispatchEvent(new WheelEvent('wheel', {deltaY: direction === 'older' ? -1 : 1}));
    root.dispatchEvent(new Event('scroll'));
}"""
_OBSERVE_HISTORY = """() => {
    const fetch = window.fetch.bind(window);
    window.__historyReads = [];
    window.__historyFault = '';
    window.fetch = async (input, init) => {
        const url = new URL(typeof input === 'string' ? input : input.url, location.href);
        if (url.pathname !== '/api/chat/history') return fetch(input, init);
        const read = {cursor: url.searchParams.get('cursor'),
            chatId: Number(url.searchParams.get('chat_id') || 1), done: false};
        window.__historyReads.push(read);
        if (read.cursor && window.__historyFault === 'hold') {
            window.__historyFault = '';
            await new Promise(resolve => { window.__releaseHistory = resolve; window.__heldHistory = read; });
        } else if (read.cursor && window.__historyFault === 'fail') {
            window.__historyFault = ''; read.error = 'injected transport failure'; read.done = true;
            throw new TypeError(read.error);
        }
        try {
            const response = await fetch(input, init);
            read.status = response.status;
            read.body = await response.clone().json();
            read.done = true;
            return response;
        } catch (error) { read.error = String(error); read.done = true; throw error; }
    };
}"""


def _append(root, stream, rows):
    """Rows the running server would have stored, appended to its own dialogue store."""
    for row in rows:
        dialogue_store.append(root, stream, row)


def _result(root, task_id, **fields):
    # The running server reads task results from its store (#1733); a result file
    # written after boot is imported only by the next boot.
    seed_result(root, task_id, {"task_id": task_id, "status": "completed", **fields})


def _human(index, chat_id=1, **extra):
    return {"ts": "2026-09-12T10:00:00Z", "chat_id": chat_id,
            "direction": "in", "text": f"history-human-{index:04d}", **extra}


def _progress(index, chat_id=1, **extra):
    return {"ts": "2026-09-12T10:00:00Z", "chat_id": chat_id,
            "task_id": f"history-task-{index // 145}",
            "content": f"history-progress-{index:04d}", **extra}


def _bulk_history(root):
    """An older install's chains: five archive segments of each stream and the live files, imported."""
    archives = {}
    for segment in range(5):
        archives[f"chat_20260901T00000{segment}.jsonl"] = [_human(segment * 360 + index) for index in range(360)]
        archives[f"progress_20260901T00000{segment}.jsonl"] = [_progress(segment * 145 + index) for index in range(145)]
    dialogue_test.seed(root, archives=archives, live={"chat": [_human(1800)], "progress": [_progress(725)]})
    dialogue_test.import_all(root)
    for index in range(6):
        _result(root, f"history-task-{index}")


def _sparse_history(root):
    from ouroboros.projects_registry import create_project

    project = create_project(root, "history-sparse", name="Sparse archive room")
    foreign = create_project(root, "history-foreign", name="Other archive room")
    # Stored after the archive navigation's history: the room's first message, five
    # archives' worth of another room's rows, then the room's latest message.
    _append(root, "chat", [
        _human(0, project["chat_id"], text="SPARSE_FIRST_SAVED_MESSAGE"),
        *[_human(index, foreign["chat_id"], text="OTHER_ROOM_ONLY " + "x" * 2000)
          for _segment in range(5) for index in range(350)],
        _human(1, project["chat_id"], text="SPARSE_LATEST_MESSAGE"),
    ])
    return project


def _open(page, url):
    page.add_init_script(f"({_CAPTURE_TEST_SOCKET})()")
    page.add_init_script(f"({_OBSERVE_HISTORY})()")
    page.goto(url, wait_until="domcontentloaded", timeout=30_000)
    page.wait_for_function("() => window.__testSockets?.some(socket => socket.readyState === WebSocket.OPEN)")
    _idle(page, MAIN)


def _idle(page, feed):
    page.wait_for_function("""feed => {
        const root = document.querySelector(feed);
        return root?.querySelector('.chat-load-older')
            && !root.querySelector('.chat-load-older button')?.disabled
            && window.__historyReads.every(read => read.done);
    }""", arg=feed, timeout=30_000)
    page.evaluate(_FRAMES)


def _reads(page, chat_id=1):
    return page.evaluate("id => window.__historyReads.filter(read => read.chatId === id)", chat_id)


def _step(page, feed, direction="older", *, automatic=False):
    before = page.evaluate("() => window.__historyReads.length")
    if automatic and direction == "older":
        page.locator(feed).evaluate(_EDGE_SCROLL, direction)
    else:
        # Mixed cards have no physical edge: the common button fills the known gap.
        # This exercises the visible button's handler without changing a reader's
        # selection or forcing an off-screen control into the reading viewport.
        page.locator(f"{feed} .chat-load-older button").evaluate("node => node.click()")
    page.wait_for_function("n => window.__historyReads.length > n", arg=before, timeout=30_000)
    _idle(page, feed)


def _to_beginning(page, feed):
    for _ in range(80):
        _idle(page, feed)
        # The walk's own reads carry a cursor. A refresh's recent read (a card finished,
        # the room's revision moved) can land after the last of them and says nothing
        # about the walk, so the beginning is the last cursor read that has no more.
        latest = page.evaluate("""() => {
            const reads = window.__historyReads.filter(read => read.done && read.body);
            return (reads.filter(read => read.cursor).at(-1) || reads.at(-1))?.body;
        }""")
        if latest and latest.get("has_more") is False:
            note = page.locator(feed).locator('..').locator('.chat-load-older-note').inner_text()
            assert note in {"Beginning of saved history", "Some saved history is not loaded. Shown messages may have gaps."}
            return
        _step(page, feed, automatic=True)
    pytest.fail("archive navigation did not reach its physical beginning")


def _open_project(page, project):
    row = page.locator(f'.nav-project-row[data-project-id="{project["id"]}"]')
    row.wait_for(state="attached", timeout=30_000)
    mobile_toggle = page.locator('#page-chat [data-mobile-nav-toggle]')
    # A translated-offscreen drawer is still CSS-visible to Playwright.
    if mobile_toggle.is_visible() and not page.locator('#primary-sidebar').evaluate("node => node.classList.contains('open')"):
        mobile_toggle.click()
    row.click()
    feed = f'#pchat-{project["id"]}-messages'
    page.locator(feed).wait_for(state="visible", timeout=30_000)
    _idle(page, feed)
    # Settle completed rendering before the first deliberate edge gesture.
    page.evaluate(_SETTLE_RESTORE_FRAMES)
    return feed


def _evidence_dir(tmp_path):
    """One destination for this file's screenshots, DOM dumps and HTML receipts.

    The DOM and terminal-child writers resolved HISTORY_UI_EVIDENCE_DIR privately and fell
    back into tmp_path, so a released scratch kept the migrated screenshot and took them.
    """
    return producer_evidence_dir(tmp_path / "history-ui-evidence", "history-ui",
                                 env="HISTORY_UI_EVIDENCE_DIR")


def _screenshot(page, tmp_path, name):
    root = _evidence_dir(tmp_path)
    page.screenshot(path=str(root / f"{name}.png"), full_page=False, animations="disabled")


@pytest.mark.parametrize(("width", "live_first"), [(1240, False), (390, True)])
def test_delivered_attempt_survives_older_pages_and_reload(direct_server_with_data, tmp_path, width, live_first):
    from playwright.sync_api import expect, sync_playwright
    from ouroboros.gateway.history_paging import _RECENT_WINDOW_BYTES
    from ouroboros.terminal_projection import _project_row
    from tests._store_shared import delete_result
    from tests.ui_chat_viewport_smoke import _OBSERVE_STATE_READS, _wait_state_reads_quiescent

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    task, answer = "herb-survey", "The east bed contains sage."
    ending = {"status": "failed", "task_attempt": 2, "reason_code": "finalization_incomplete",
              "terminal_origin": "model_final", "finalization_recovery": {"answer": "delivered"},
              "outcome_axes": {"lifecycle": {"status": "failed"}, "execution": {"status": "infra_failed"}}}
    summary = {"direction": "system", "type": "task_summary", "task_id": task}

    def saved(second, **fields):
        return _human(second, ts=f"2099-03-12T10:00:{second:02d}Z", **fields)

    child = "herb-reader"
    lineage = {"task_id": child, "subagent_task_id": child, "root_task_id": task,
               "parent_task_id": task, "delegation_role": "subagent", "subagent_role": "Reader"}
    stored = seed_result(root, child, {**lineage, **ending, "chat_id": 1, "result": "Private notes",
                                      "outcome_axes": {"execution": {"status": "infra_failed"}}})
    receipt = _project_row(child, stored, {}, {"chat_id": 1})
    assert delete_result(root, child)
    # Only the older summary retains the delivery receipt until the current result is available.
    _append(root, "chat", [
        saved(0, **summary, task_attempt=1, status="cancelled", text="First survey stopped."),
        saved(1, text="Survey the east bed again."),
        {**receipt, "ts": saved(2)["ts"]},
        saved(2, **summary, task_attempt=2, task_outcome=ending, text="Delivery recorded."),
        # Cross the real recent-page byte window; older evidence must first arrive through its cursor.
        saved(3, text="Keep the plant names.", metadata={"source": "x" * _RECENT_WINDOW_BYTES}),
        saved(5, **summary, task_attempt=2, status="failed", text="Processing ended."),
        saved(7, direction="out", task_id=task, task_attempt=2, text=answer),
    ])
    _append(root, "progress", [_progress(i, task_id=task, task_attempt=2, narration=True,
                                        ts=f"2099-03-12T10:00:0{i}Z", content=words)
                               for i, words in [(4, "Reading the notes."), (6, "Checking the names.")]])
    _append(root, "progress", [_progress(6, **lineage, subagent_event="progress", task_attempt=2,
                                         ts="2099-03-12T10:00:06.5Z", content="Reading the field notes.")])

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            page = browser.new_page(viewport={"width": width, "height": 844})
            # Limit newest-page reads (Main's, without a cursor or an anchor; their reasons ride the query). The gateway
            # encodes its quotas into the real next cursor.
            def newest(url):
                parts = urlsplit(url)
                return parts.path.endswith("/api/chat/history") and not {"cursor", "around", "chat_id"} & parse_qs(parts.query).keys()
            page.route(newest, lambda route: route.continue_(
                url=route.request.url + ("&" if "?" in route.request.url else "?") + "n_human=2"))
            page.add_init_script(f"({_OBSERVE_STATE_READS})()")
            _open(page, url)
            phase = page.locator(f'{MAIN} .chat-live-card[data-task-id="{task}"] > [data-live-summary-button] [data-live-phase]')
            child_card = page.locator(f'{MAIN} .chat-live-card[data-task-id="{child}"][data-parent-task-id="{task}"]')
            words = page.locator(f"{MAIN} .chat-bubble.assistant .message").filter(has_text=answer)
            expect(words).to_have_text([answer])
            recent = next(r["body"] for r in _reads(page) if not r["cursor"] and r.get("body"))

            def sparse(body):
                rows = [r for r in body["messages"] if r.get("task_id") == task]
                assert [r.get("status") for r in rows if r.get("system_type") == "task_summary"] == ["failed"]
                assert '"delivered"' not in json.dumps(rows)

            sparse(recent)
            assert not any(r.get("summary_kind") == "terminal_result_projection" for r in recent["messages"])
            expect(child_card).to_have_count(1)
            child_phase = child_card.locator(':scope > [data-live-summary-button] [data-live-phase]')
            expect(child_phase).not_to_have_text("Done")
            if live_first:
                _wait_state_reads_quiescent(page)
                _emit_ws_frame(page, {"type": "log", "chat_id": 1, "data": {"type": "task_done", "task_id": task, **ending}})
                expect(phase).to_have_text("Done")
                before = len(_reads(page))
                page.evaluate("() => window.__testSockets.at(-1).close()")
                page.wait_for_function("""n => window.__testSockets.at(-1)?.readyState === WebSocket.OPEN
                    && window.__testSockets.length > 1
                    && window.__historyReads.slice(n).some(r => !r.cursor && r.done && r.status === 200)""", arg=before)
                _idle(page, MAIN)
                recent = next(r["body"] for r in _reads(page)[before:] if not r["cursor"] and r.get("body"))
                sparse(recent)
                expect(phase).to_have_text("Done")

            def older(body):
                assert body["has_more"] and body["next_cursor"]
                _step(page, MAIN)
                return next(r["body"] for r in _reads(page) if r["cursor"] == body["next_cursor"] and r.get("body"))

            # The oversized message takes the first part of the older batch by itself.
            crossing = older(recent)
            assert crossing["continues_page"] is True
            assert [r.get("text") for r in crossing["messages"]] == ["Keep the plant names."]
            expect(child_phase).not_to_have_text("Done")
            earlier = older(crossing)
            [hidden] = [r for r in earlier["messages"] if r.get("task_id") == child]
            assert hidden["summary_kind"] == "terminal_result_projection" and not hidden["text"]
            expect(child_phase).to_have_text("Done")
            # A helper is read on its root's map once picked there (a settled team waits behind its capsule).
            pick_on_map(page, child, within=MAIN)
            if child_card.get_attribute("data-expanded") != "1":
                child_card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
            detail = child_card.locator(':scope > [data-live-timeline] .chat-live-line.done [data-live-line-toggle][aria-expanded="false"]')
            if detail.count():
                detail.click()
            expect(child_card).to_contain_text("The answer was delivered.")
            assert any(r.get("task_outcome", {}).get("finalization_recovery") == {"answer": "delivered"}
                       for r in earlier["messages"] if r.get("task_id") == task)
            expect(phase).to_have_text("Done")
            first = older(earlier)
            assert any(r.get("task_attempt") == 1 and r.get("status") == "cancelled"
                       for r in first["messages"] if r.get("task_id") == task)
            expect(phase).to_have_text("Done")

            _result(root, task, chat_id=1, result=answer, **ending)
            page.reload(wait_until="domcontentloaded")
            _idle(page, MAIN)
            current = next(r["body"] for r in _reads(page) if not r["cursor"] and r.get("body"))
            stamped = [r for r in current["messages"] if r.get("task_id") == task and r.get("task_terminal_status")]
            assert [(r["is_progress"], r["task_terminal_status"]) for r in stamped] == [
                (True, "failed"), (False, "failed"), (True, "failed")]
            assert stamped[1]["task_attempt"] == 2 and stamped[1]["finalization_recovery"]["answer"] == "delivered"
            expect(phase).to_have_text("Done")
            expect(words).to_have_text([answer])
            phase.scroll_into_view_if_needed()
            expect(phase).to_be_in_viewport()
            expect(words).to_be_in_viewport()
            _screenshot(page, tmp_path, f"delivered-attempt-{width}")
        finally:
            browser.close()


_LATE_ANSWER, _OWED_ANSWER = "trail-map-sent", "trail-map-owed"
_QUOTA_TASK = "trail-map-quota"
_LATE_TEXT = "The east trail marker is blue."
_OWED_TEXT = "The west trail marker is green."


_TERMINAL_CASES = (
    (_LATE_ANSWER, "Done", "The answer was delivered. The task stopped before its review evidence, "
     "artifacts and cost accounting were stored.", "final_answer_delivered"),
    (_OWED_ANSWER, "Stopped", "The answer was authored, but the task's finalization did not complete, "
     "so its review evidence, artifacts and cost accounting are incomplete.", "finalization_delivery_unconfirmed"),
    (_QUOTA_TASK, "Stopped", "Model subscription quota ran out before the task could finish.", ""),
)


def _store_promoted_quota_refusal(root, task):
    """Run the real refusal recorder and result writer, with no model or worker invocation."""
    from types import SimpleNamespace

    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.llm_claudexor import ClaudexorModelNotDispatched, record_quota_refusal
    from ouroboros.loop_llm_call import _LlmErrorContext, _record_llm_call_error
    from ouroboros.model_wait import ResourceDeferral, RoundQuotaAttempt
    from ouroboros.task_results import load_task_result
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    error = ClaudexorModelNotDispatched({"code": "subscription_window_exhausted", "message": "Synthetic quota refusal"})
    error.physical_attempt_capture = PhysicalAttemptCapture(
        attempt_id="quota-refused", model="mock-model", provider="claudexor", state="released",
        candidate_measurement_kind="canonical_json_v1")
    error.presence_all_operations_not_started = True
    usage = {}
    record_quota_refusal((), error)
    RoundQuotaAttempt(usage, task["_attempt"], 1).refused(error, None)
    _record_llm_call_error(error, _LlmErrorContext(
        task_id=task["id"], task_type="task", execution_id="fixture-execution", round_id="round-1",
        llm_call_id="first-call", round_idx=1, attempt=0, model="mock-model", request_ref=None,
        drive_logs=root / "logs", event_queue=None, accumulated_usage=usage))
    deferred = ResourceDeferral("main")
    deferred.retain(None, error, {"model": "mock-model"})
    usage.update(reason_code="resource_refusal_no_resend", execution_status="infra_failed", terminal_origin="host_notice",
                 resource_refusal=deferred.terminal(fallbacks_tried=[], owner_wait="not_allowed"))
    usage["resource_refusal"]["round"] = 1
    # This history fixture starts after the quota ending, not during post-task synthesis.
    _store_task_result(SimpleNamespace(drive_root=root, repo_dir=root), {**task, "_skip_post_task_synthesis": True},
                       "Quota unavailable.", usage, {"tool_calls": []})
    stored = load_task_result(root, task["id"], strict=True)
    assert stored["model_execution"]["resource_refusal"]["unstarted_request"] == {"attempt": task["_attempt"], "round": 1}
    return stored


def _seed_project_terminal_history(root, *, late_answer_receipt=True):
    """Seed isolated durable rows before server boot; only the sender's transient transport stays local."""
    from collections import deque
    from types import SimpleNamespace

    from ouroboros import config, terminal_outbox
    from ouroboros.project_dialogue import announce_project_started, project_completion_delivery_outcome
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import load_task_result, write_task_result
    from ouroboros.task_status import execution_owner_record
    from ouroboros.terminal_projection import _project_row, append_terminal_projection, settle_terminal_projection
    from ouroboros.utils import append_jsonl
    from ouroboros.working_checkpoint import adopt_registered_answer
    from supervisor import events_chat_delivery as sender, message_bus as bus, terminal_delivery as td
    from tests._cancel_intents_shared import DeliveryBus

    tasks = {}
    attempt = 2
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(config, "DATA_DIR", root)
        patch.setattr(config, "SETTINGS_PATH", root / "settings.json")
        queue, bridge = DeliveryBus(), bus.LocalChatBridge({})
        patch.setattr("supervisor.workers.get_event_q", lambda *, create=True: queue)
        patch.setattr(bus, "DATA_DIR", root)
        patch.setattr(bus, "get_bridge", lambda: bridge)
        patch.setattr(bus, "load_state", lambda: {"session_id": "trail-map-fixture", "owner_id": 1})
        patch.setattr(bus, "publish_event", lambda *_a, **_kw: None)
        patch.setattr(sender, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
        answer_sends = []
        send = bus.send_with_budget

        def record_send(chat_id, text, *args, **kwargs):
            if kwargs.get("role") != "system" and text in (_LATE_TEXT, _OWED_TEXT):
                answer_sends.append((str(chat_id), text))
            return send(chat_id, text, *args, **kwargs)

        patch.setattr(bus, "send_with_budget", record_send)
        host = SimpleNamespace(DRIVE_ROOT=root, RUNNING={}, EVENT_Q=queue, append_jsonl=append_jsonl,
                               send_with_budget=record_send)
        for tid, title, answer in [(_OWED_ANSWER, "West trail marker", _OWED_TEXT),
                                   (_QUOTA_TASK, "North trail marker", None),
                                   (_LATE_ANSWER, "East trail marker", _LATE_TEXT)]:
            # The start receipt is per project; each quiet room has exactly one latest work.
            project = create_project(root, tid, name=title + " project")
            chat = project["chat_id"]
            bind_task_to_project(root, tid, project["id"], chat, origin={"absent": "system"})
            lineage = {"chat_id": chat, "project_id": project["id"], "root_task_id": tid, "delegation_role": "root"}
            task = {**lineage, "id": tid, "type": "task", "_attempt": attempt, "title": title,
                    "source": "promote_chat_to_task", "text": f"Describe the {title.lower()}."}
            write_task_result(root, tid, "running", **lineage, title=title, source=task["source"],
                              task_attempt=attempt, execution_owner=execution_owner_record(root, task, "pooled"))
            tasks[tid] = task
            assert announce_project_started(root, project, tid, task=task)
            start = queue.get_nowait()
            assert start["delivery_id"] == f"project-start:{project['id']}"
            assert sender._handle_send_message(start, host)
            bus.send_with_budget(chat, "Checking the trail map.", is_progress=True, narration=True,
                                 task_id=tid, progress_meta={"task_attempt": attempt})
            if answer is None:
                stored = _store_promoted_quota_refusal(root, task)
            else:
                event = {"type": "send_message", "task_id": tid, "chat_id": chat, "text": answer,
                         "delivery_id": td.delivery_id_for(tid, answer), "terminal_origin": "model_final",
                         "task_attempt": attempt}
                # Keep the owed control inside replay backoff, even on a slow boot. Only the
                # registration clock is frozen; no delivery receipt or result phase is fabricated.
                with patch.context() as clock:
                    clock.setattr(terminal_outbox, "utc_now_iso", lambda: "2099-01-01T00:00:00Z")
                    assert td.register_pending_delivery(root, event)
                if tid == _LATE_ANSWER:
                    (pending,) = [p for p in td.pending_deliveries(root, strict=True)
                                  if p["delivery_id"] == event["delivery_id"]]
                    td._retire_exhausted(root, [pending])
                stored = adopt_registered_answer(root, task, tid, attempt=attempt, cause="app_stop")
                assert stored["finalization_recovery"]["answer"] == ("exhausted" if tid == _LATE_ANSWER else "owed")
                assert stored["finalization_recovery"]["delivery_bound"] is False
            if tid == _LATE_ANSWER:
                assert append_terminal_projection(root, tid, task, {}, result=stored)
                (published,) = [row for row in dialogue_test.chat_rows(root) if row.get("summary_id") == f"task-terminal:{tid}"]
                assert published["terminal_delivery"]["delivery_id"] == event["delivery_id"]
                assert published["terminal_delivery"]["state"] == "exhausted"
                assert "after the delivery attempts ran out" in published["text"]
                if late_answer_receipt:
                    # The ordinary send registers its receipt and settles the separate Main publication.
                    assert sender._handle_send_message(event, host)
                else:
                    # The answer reaches the room exactly once, but its receipt has not been registered yet:
                    # the open card must keep its exhausted Stopped state until that late receipt arrives.
                    def hold_receipt(_ctx, did, *, emitted):
                        assert did == event["delivery_id"]
                        (root.parent / "held-receipt.json").write_text(json.dumps(emitted), encoding="utf-8")
                        return True

                    with patch.context() as late:
                        # Hold both routes by which the sender registers this same acknowledgement.
                        late.setattr(sender, "_defer_delivery", lambda *_: None)
                        late.setattr(sender, "_register_delivered", hold_receipt)
                        assert sender._handle_send_message(event, host)
                recovered = load_task_result(root, tid, strict=True)["finalization_recovery"]
                assert recovered["answer"] == "exhausted"
                assert recovered["delivery_bound"] is late_answer_receipt
                if not late_answer_receipt:
                    # The original Stopped ending reached Main. The late answer receipt will revise its
                    # portal, not pay a second Main publication or create a new completion notice.
                    failed = load_task_result(root, tid, strict=True)
                    _, queued = project_completion_delivery_outcome(root, {}, tid, task, failed, {}, event_queue=queue)
                    assert queued
            elif tid == _QUOTA_TASK:
                # Use the same publication token for the Project row and its Main receipt.
                settle_terminal_projection(root, tid, task=task, event_queue=queue)
            else:
                # Replay the retained Project row of an answer that is still owed.
                _append(root, "chat", [_project_row(tid, stored, {}, {})])
                waits = {}
                settle_terminal_projection(root, tid, task=task, event_queue=queue, waits=waits)
                assert waits.get("on") == "terminal_delivery"
                continue
            notice = queue.get_nowait()
            assert (notice["delivery_id"], notice["role"]) == (f"project-completion:{tid}", "system")
            expected_phase = "done" if tid == _LATE_ANSWER and late_answer_receipt else "cancelled"
            assert notice["progress_meta"]["completion_notice"]["phase"] == expected_phase
            if tid == _LATE_ANSWER:
                # Main mirrors the saved model answer even while its Project delivery reads Stopped.
                assert notice["progress_meta"]["completion_answer"] == _LATE_TEXT
            else:
                assert not notice["progress_meta"].get("completion_answer")
            assert sender._handle_send_message(notice, host)
        expected_send = [(str(tasks[_LATE_ANSWER]["chat_id"]), _LATE_TEXT)]
        assert answer_sends == expected_send
        outgoing = [(str(r["chat_id"]), r["text"]) for r in dialogue_test.chat_rows(root)
                    if r.get("direction") == "out" and r.get("role") != "system"
                    and r.get("text") in (_LATE_TEXT, _OWED_TEXT)]
        assert outgoing == expected_send
    return tasks


def _seed_late_delivery_pending(root):
    """The answer exists in the room, but its late receipt is registered only after the page opens."""
    _seed_project_terminal_history(root, late_answer_receipt=False)


@pytest.mark.parametrize("direct_server_with_data", [_seed_project_terminal_history], indirect=True, ids=["1050x679"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_project_history_distinguishes_late_delivery_from_quota(direct_server_with_data, tmp_path, engine):
    """Open each real room from history and read the three actions without pressing any of them; in Main, press only
    the late answer's copy, before and after a reload, and land on that answer's own row in its Project."""
    from playwright.sync_api import expect, sync_playwright
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.projects_registry import get_project
    from supervisor.terminal_delivery import delivery_id_for
    from tests.test_chat_history_recovery_browser import _click_project
    from tests.ui_console_errors import PageErrors

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    evidence = _evidence_dir(tmp_path)
    projects = {tid: get_project(root, tid, strict=True) for tid, *_ in _TERMINAL_CASES}
    # Main's copy of the late answer opens that answer's own row in its Project: the one saved row carrying the
    # answer's delivery id (DESIGN "Project completion mirror"), found here by that id, never by its words.
    [delivered] = [row for row in dialogue_test.chat_rows(root)
                   if row.get("delivery_id") == delivery_id_for(_LATE_ANSWER, _LATE_TEXT)]
    assert (str(delivered["chat_id"]), delivered["text"]) == (str(projects[_LATE_ANSWER]["chat_id"]), _LATE_TEXT)
    answer_address = format_address(row_address(delivered))
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch()
        try:
            page = browser.new_page(viewport={"width": 1050, "height": 679}, reduced_motion="reduce")
            errors = PageErrors(page, engine)
            record_marks(page)
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)

            def check_card(scope, tid, phase, reason, stage):
                card = page.locator(f'{scope} .chat-live-card[data-task-id="{tid}"]')
                if scope == MAIN:
                    expect(card).to_have_attribute("data-portal", "1")
                head = card.locator(':scope > [data-live-summary-button]')
                badge, cause = head.locator('[data-live-phase]'), head.locator('[data-live-activity]')
                expect(badge).to_be_visible()
                expect(badge).to_have_text(phase)
                expect(cause).to_be_visible()
                expect(cause).to_contain_text(reason)
                if tid == _LATE_ANSWER:
                    expect(cause).not_to_contain_text("after the delivery attempts ran out")
                button = card.locator('[data-continue-task]')
                if tid == _QUOTA_TASK:
                    expect(button).to_be_visible()
                    expect(button).to_be_enabled()
                    expect(button).to_have_text("Continue")
                    expect(button).to_have_attribute("title", "Continue this work when model quota is available")
                else:
                    expect(button).to_have_count(0)
                if stage:
                    card.screenshot(path=evidence / f"{tid}-{stage}-{engine}.png", animations="disabled")
                else:
                    card.scroll_into_view_if_needed()
                    _screenshot(page, tmp_path, f"{tid}-{engine}-1050x679")

            def answers(scope, tid=None):
                messages = page.locator(f"{scope} .chat-bubble.assistant .message")
                late = messages.filter(has_text=_LATE_TEXT)
                if tid == _LATE_ANSWER:
                    expect(late).to_have_text([_LATE_TEXT])
                else:
                    expect(late).to_have_count(0)
                expect(messages.filter(has_text=_OWED_TEXT)).to_have_count(0)
                return late

            def land_on_answer(door):
                """A real press of the copy's door opens its Project with that exact row marked (chat_reply.js
                `markTarget`), never merely the room. The mark stands 1.6 s, so every mark from this press on is
                recorded as it is set (``tests/_landing_marks.py``) and read from that record, however late. Once
                this press's marks have ended, the record holds that one row in that one feed and nothing else, so
                a wrong landing in any other feed fails beside the right one."""
                feed = f'#pchat-{projects[_LATE_ANSWER]["id"]}-messages'
                answer = f"{feed} .chat-bubble.assistant[data-row-address={json.dumps(answer_address)}]"
                start_landing(page)
                door.click()
                expect(page.locator(feed)).to_be_visible()
                page.wait_for_function("""(landed) => {
                    const row = document.querySelector(landed);
                    return Boolean(row && window.__quoteMarks.includes(row));
                }""", arg=answer, timeout=15_000)
                expect(page.locator(answer)).to_be_in_viewport()
                expect(page.locator(f"{answer} .message")).to_have_text(_LATE_TEXT)
                ended = "() => window.__quoteMarks.every(node => !node.classList.contains('is-quote-target'))"
                page.wait_for_function(ended, timeout=15_000)  # each mark of this press stands 1.6 s
                marks = page.evaluate("""(feed) => window.__quoteMarks.map(
                    node => [Boolean(node.closest(feed)), node.dataset.rowAddress || node.className])""", feed)
                assert marks == [[True, answer_address]], marks  # the answer's own row, and no other row in any feed
                return feed

            for tid, phase, reason, refusal in _TERMINAL_CASES:
                project = projects[tid]
                chat_id = str(project["chat_id"])
                with page.expect_response(lambda r: r.ok and urlsplit(r.url).path == HISTORY_URL
                                          and parse_qs(urlsplit(r.url).query).get("chat_id") == [chat_id]) as history:
                    feed = _click_project(page, project)
                rows = history.value.json()["messages"]
                # A missing button alone could mean its authoritative offer has not arrived yet.
                [ending] = [r for r in rows if r.get("task_id") == tid and r.get("system_type") == "task_summary"]
                assert ending["continuation_offer"] == {
                    "eligible": tid == _QUOTA_TASK, "refusal": refusal,
                    "cause": {_LATE_ANSWER: "finalization_incomplete_delivered", _OWED_ANSWER: "finalization_incomplete",
                              _QUOTA_TASK: "subscription_window_exhausted"}[tid],
                }
                if tid == _LATE_ANSWER:
                    current = ending["current_outcome"]
                    assert current["outcome_phase"] == "done"
                    assert (current.get("terminal_delivery") or {}).get("state") not in {"exhausted", "unknown"}
                check_card(feed, tid, phase, reason, "")
                late = answers(feed, tid)
                if tid == _LATE_ANSWER:
                    late.screenshot(path=evidence / f"project-answer-{engine}.png", animations="disabled")
                page.locator("#project-panel-close").click()

            for stage in ("main-portal", "main-reload"):
                if stage == "main-reload":
                    page.reload(wait_until="domcontentloaded")
                for tid, phase, reason, _ in _TERMINAL_CASES:
                    check_card(MAIN, tid, phase, reason, stage)
                answers(MAIN, _LATE_ANSWER)
                expect(page.locator(MAIN)).not_to_contain_text(_OWED_TEXT, use_inner_text=True)
                mirror = page.locator(f"{MAIN} .chat-bubble.assistant.project-answer")
                expect(mirror).to_have_count(1)
                expect(mirror.locator(".message")).to_have_text(_LATE_TEXT)
                project_name = projects[_LATE_ANSWER]["name"]
                reference = mirror.locator('button.chat-live-project-card-btn[data-intent="open-project"]')
                expect(reference).to_be_visible()
                # The copy's door says what it opens, this answer, its row known (a work portal's door names the Project).
                expect(reference).to_have_attribute("aria-label", f"Open this answer in {project_name}")
                expect(reference.locator(".chat-live-project-name")).to_have_text(project_name)
                endings = page.locator(f"{MAIN} .chat-bubble.system .project-ending")
                for tid, phase, reason, _ in _TERMINAL_CASES:
                    title = projects[tid]["name"].removesuffix(" project")
                    entry = endings.filter(has=page.locator(".project-ending-title", has_text=title))
                    if tid == _QUOTA_TASK:
                        expect(entry.locator(".project-ending-head .ui-status")).to_have_text(phase)
                        cause = entry.locator(".project-ending-cause")
                    else:
                        expect(entry).to_have_count(0)
                        if tid == _OWED_ANSWER:
                            continue
                        entry = mirror
                        cause = mirror.locator(".project-answer-limitation")
                        expect(entry).not_to_contain_text("after the delivery attempts ran out")
                    expect(cause).to_be_visible()
                    expect(cause).to_have_text(reason)
                    entry.screenshot(path=evidence / f"history-{tid}-{stage}-{engine}.png", animations="disabled")
                if stage == "main-portal":
                    land_on_answer(reference)  # its room already drawn; after the reload, below, it is read again
                    page.locator("#project-panel-close").click()

            for tid, phase, reason, _ in _TERMINAL_CASES:
                if tid == _LATE_ANSWER:
                    feed = land_on_answer(reference)
                else:
                    feed = _click_project(page, projects[tid])
                check_card(feed, tid, phase, reason, "project-reopen")
                answers(feed, tid)
                trigger = page.locator("#project-panel .project-panel-bar .rw-trigger:visible")
                trigger.click()
                row = page.locator(f'#project-panel .rw-row[data-id="{tid}"]')
                expect(row.locator("..").locator(":scope > .rw-group")).to_have_text("Latest task")
                expect(row.locator(".rw-word")).to_have_text(phase)
                expect(row.locator(".rw-focus")).to_be_visible()
                expect(row.locator(".rw-focus")).to_contain_text(reason)
                if tid == _LATE_ANSWER:
                    expect(row).not_to_contain_text("after the delivery attempts ran out")
                row.locator("..").screenshot(path=evidence / f"project-latest-{tid}-{engine}.png",
                                             animations="disabled")
                page.keyboard.press("Escape")
                page.locator("#project-panel-close").click()
            assert not errors.unexpected(), errors
        finally:
            browser.close()


@pytest.mark.parametrize("direct_server_with_data", [_seed_late_delivery_pending], indirect=True,
                         ids=["late-delivery"])
@pytest.mark.parametrize("engine", ["chromium", "webkit"])
def test_open_failed_card_turns_done_when_the_late_receipt_arrives(direct_server_with_data, tmp_path, engine):
    """The open Project card and Main portal repaint on the same late receipt.

    The answer is already in the room exactly once and the terminal row stays the recorded
    failure. The canonical Main completion is already published too. Only the server's
    reconciliation binds the receipt; neither window gets an extra answer, terminal row,
    or notification. The older terminal frame must be harmless after the repaint.
    A third window sees the same receipt before its first terminal publication.
    """
    import re

    from playwright.sync_api import expect, sync_playwright
    from ouroboros.projects_registry import get_project
    from ouroboros.task_results import load_task_result
    from ouroboros.terminal_projection import live_terminal_event
    from supervisor import terminal_delivery as td
    from tests import _dialogue as dialogue_test
    from tests.test_chat_history_recovery_browser import _click_project
    from tests.ui_console_errors import PageErrors

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    tid = _LATE_ANSWER
    project = get_project(root, tid, strict=True)
    chat = project["chat_id"]
    evidence = _evidence_dir(tmp_path)
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        try:
            context = browser.new_context(viewport={"width": 1050, "height": 679}, reduced_motion="reduce")
            context.add_init_script("""
                window.__lateNotifications = [];
                window.__lateFrames = [];
                window.Notification = class {
                    static permission = 'granted';
                    static requestPermission() { return Promise.resolve('granted'); }
                    constructor(...args) { window.__lateNotifications.push(args); }
                    close() {}
                };
                const NativeWebSocket = window.WebSocket;
                window.WebSocket = class extends NativeWebSocket {
                    constructor(...args) {
                        super(...args);
                        this.addEventListener('open', () => {
                            window.__lateConnected = true;
                            window.__lateSocket = this;
                        });
                        this.addEventListener('message', event => {
                            try {
                                const data = JSON.parse(event.data);
                                const payload = data?.data && typeof data.data === 'object' ? data.data : data;
                                if (payload?.task_id === 'trail-map-sent') {
                                    window.__lateFrames.push({topic: data?.type, event: payload});
                                }
                            } catch (_) {}
                        });
                    }
                };
                try {
                    localStorage.setItem('ouroboros.notifications', JSON.stringify({
                        enabled: true, needs_answer: true, task_done: true, important: true,
                        main_reply: false, sound: false, show_text: false, tone_volume: 0,
                    }));
                } catch (_) {}
            """)
            page, main = context.new_page(), context.new_page()
            errors, main_errors = PageErrors(page, engine), PageErrors(main, engine)
            page.goto(url, wait_until="domcontentloaded", timeout=30_000)
            page.wait_for_function("() => window.__lateConnected === true")
            feed = _click_project(page, project)
            card = page.locator(f'{feed} .chat-live-card[data-task-id="{tid}"]')
            badge = card.locator(':scope > [data-live-summary-button] [data-live-phase]')
            activity = card.locator(':scope > [data-live-summary-button] [data-live-activity]')
            expect(card).to_have_count(1)
            expect(badge).to_have_text("Stopped")
            expect(activity).to_contain_text("finalization did not complete")
            expect(page.locator(f"{feed} .chat-bubble.assistant .message").filter(
                has_text=_LATE_TEXT)).to_have_text([_LATE_TEXT])
            card.scroll_into_view_if_needed()
            card.evaluate("""node => {
                window.__lateCard = node;
            }""")

            main.goto(url, wait_until="domcontentloaded", timeout=30_000)
            main.wait_for_function("() => window.__lateConnected === true")
            portal = main.locator(f'{MAIN} .chat-live-card[data-task-id="{tid}"]')
            main_badge = portal.locator(':scope > [data-live-summary-button] [data-live-phase]')
            main_activity = portal.locator(':scope > [data-live-summary-button] [data-live-activity]')
            reference = portal.locator('button.chat-live-project-card-btn[data-intent="open-project"]')
            expect(portal).to_have_count(1)
            expect(portal).to_have_attribute("data-portal", "1")
            expect(main_badge).to_be_visible()
            expect(main_badge).to_have_text("Stopped")
            expect(reference).to_have_attribute("aria-label", f"Open project {project['name']}")
            mirror = main.locator(f"{MAIN} .chat-bubble.assistant .message").filter(has_text=_LATE_TEXT)
            expect(mirror).to_have_text([_LATE_TEXT])
            expect(portal).not_to_contain_text(_LATE_TEXT, use_inner_text=True)
            portal.scroll_into_view_if_needed()
            portal.evaluate("node => { window.__lateCard = node; }")
            reference.focus()

            def terminal_rows():
                return [row for row in dialogue_test.chat_rows(root)
                        if row.get("summary_id") == f"task-terminal:{tid}"]

            def answer_rows():
                return [row for row in dialogue_test.chat_rows(root)
                        if row.get("task_id") == tid and row.get("text") == _LATE_TEXT]

            def main_completion_rows():
                return [row for row in dialogue_test.chat_rows(root) if row.get("task_id") == tid
                        and row.get("chat_id") == 1 and row.get("type") == "project_completion_summary"]

            before_terminal = terminal_rows()
            assert len(before_terminal) == 1
            assert before_terminal[0]["status"] == "failed"
            assert before_terminal[0]["outcome_phase"] == "cancelled"
            assert before_terminal[0]["terminal_delivery"]["state"] == "exhausted"
            assert len(answer_rows()) == 1
            before_main = main_completion_rows()
            assert len(before_main) == 1 and before_main[0]["completion_answer"] == _LATE_TEXT
            failed = load_task_result(root, tid, strict=True)
            assert failed["canonical_terminal_projection"]["main_disposition"] == "delivered"
            delayed_terminal = live_terminal_event(root, {
                "type": "task_done", "task_id": tid, "chat_id": chat, "status": "failed", "outcome_final": True,
                "outcome_axes": failed["outcome_axes"], "reason_code": failed["reason_code"],
                "terminal_delivery": before_terminal[0]["terminal_delivery"],
                "ts": before_terminal[0]["ts"],
            }, failed)

            def deliver_frame(window, frame):
                window.evaluate("""frame => window.__lateSocket.dispatchEvent(
                    new MessageEvent('message', { data: JSON.stringify(frame) }))""", frame)

            def deliver_delayed_terminal(window):
                deliver_frame(window, {
                        "type": "log", "chat_id": chat, "project_thread": True, "data": delayed_terminal,
                    })

            deliver_delayed_terminal(page)  # record any notification from the original terminal frame
            deliver_delayed_terminal(main)
            before_notifications = page.evaluate("() => window.__lateNotifications.length")
            before_main_notifications = main.evaluate("() => window.__lateNotifications.length")
            other_endings = {}
            for other in (_OWED_ANSWER, _QUOTA_TASK):
                row = load_task_result(root, other, strict=True)
                other_endings[other] = (row["status"], row.get("reason_code"),
                                        dict(row.get("finalization_recovery") or {}))
            card.screenshot(path=evidence / f"late-delivery-before-{engine}.png", animations="disabled")
            portal.screenshot(path=evidence / f"late-delivery-main-portal-before-{engine}.png", animations="disabled")

            # Reorder delivery to this Main window only. Keep the real early history, withholding
            # this task's ending; do not let detail polling stand in for the on-socket outcome.
            early = context.new_page()
            early_errors = PageErrors(early, engine)
            old_main = []

            def withhold_main_ending(route):
                response = route.fetch()
                assert response.ok
                body = response.json()
                held, visible = [], []
                for row in body["messages"]:
                    (held if row.get("task_id") == tid and row.get("system_type") != "project_started"
                     else visible).append(row)
                if not old_main:
                    old_main.extend(row for row in held if row.get("system_type") == "project_completion_summary")
                route.fulfill(response=response, json={**body, "messages": visible})

            early.route(re.compile(r"/api/chat/history(?:\?|$)"), withhold_main_ending)
            early.route(re.compile(rf"/api/tasks/{re.escape(tid)}(?:\?|$)"), lambda _route: None)
            early.goto(url, wait_until="domcontentloaded", timeout=30_000)
            early.wait_for_function("() => window.__lateConnected === true")
            early_portal = early.locator(f'{MAIN} .chat-live-card[data-task-id="{tid}"]')
            early_badge = early_portal.locator(':scope > [data-live-summary-button] [data-live-phase]')
            early_activity = early_portal.locator(':scope > [data-live-summary-button] [data-live-activity]')
            early_mirror = early.locator(f"{MAIN} .chat-bubble.assistant .message").filter(has_text=_LATE_TEXT)
            expect(early_portal).to_have_attribute("data-portal", "1")
            [old_completion] = old_main
            assert old_completion["outcome_axes"]["lifecycle"]["status"] == "failed"
            # The numbered start is prior evidence of the same physical attempt (as on a Main
            # turn before promotion); a bare project_started history row supplies only the room.
            deliver_frame(early, {"type": "log", "chat_id": 1, "data": {
                "type": "task_started", "task_id": tid, "chat_id": 1, "task_attempt": failed["task_attempt"],
                "ts": old_completion["ts"],
            }})
            expect(early_badge).to_be_visible()
            assert early_portal.get_attribute("data-finished") != "1"
            expect(early_mirror).to_have_count(0)
            early_portal.evaluate("node => { window.__lateCard = node; }")
            before_early_notifications = early.evaluate("() => window.__lateNotifications.length")

            # Record targeted Main reads after the old portal is visible. Its repaint must use the
            # arrival itself, not be accidentally rescued by a poll or a reload of task detail/history.
            main_reads = []
            def record_main_reads(request):
                if urlsplit(request.url).path in {HISTORY_URL, f"/api/tasks/{tid}"}:
                    main_reads.append(request.url)
            main.on("request", record_main_reads)

            delivery_id = td.delivery_id_for(tid, _LATE_TEXT)
            emitted = json.loads((root.parent / "held-receipt.json").read_text(encoding="utf-8"))
            assert (emitted["task_id"], emitted["task_attempt"], emitted["text"]) == (tid, 2, _LATE_TEXT)
            assert emitted["chat_id"] == emitted["resolved_chat_id"] == chat
            page.evaluate("() => { window.__lateFrames = []; }")
            main.evaluate("() => { window.__lateFrames = []; }")
            assert td.register_delivery(root, delivery_id, emitted=emitted, strict=True)
            assert td.terminal_answer_receipts(root, tid)["state"] == "delivered"

            # The server's ordinary delivery duty binds the receipt and repaints this same node.
            was_open_and_done = """() => {
                const card = window.__lateCard;
                if (!card?.isConnected) return false;
                const phase = card.querySelector(':scope > [data-live-summary-button] [data-live-phase]');
                return phase?.textContent.trim() === 'Done';
            }"""
            page.wait_for_function(was_open_and_done, timeout=60_000)
            main.wait_for_function(was_open_and_done, timeout=60_000)
            early.wait_for_function(was_open_and_done, timeout=60_000)
            assert not main_reads, main_reads
            main.remove_listener("request", record_main_reads)
            expect(badge).to_have_text("Done")
            expect(activity).to_contain_text("The answer was delivered")
            expect(activity).not_to_contain_text(re.compile("delivery attempts ran out", re.I))
            expect(main_badge).to_have_text("Done")
            expect(main_badge).to_have_attribute("aria-label", "Task status: Done")
            expect(main_activity).to_contain_text("The answer was delivered")
            expect(main_activity).not_to_contain_text(re.compile("delivery attempts ran out", re.I))
            expect(reference).to_be_focused()

            frames = page.evaluate("() => window.__lateFrames")
            updated = [frame["event"] for frame in frames
                       if frame["event"].get("type") == "task_outcome_updated"]
            assert len(updated) == 1, frames
            assert updated[0].get("task_attempt") == 2
            assert str(updated[0].get("chat_id")) == str(chat)
            assert updated[0]["current_outcome"]["outcome_phase"] == "done"
            assert updated[0]["current_outcome"]["task_attempt"] == 2
            assert updated[0]["current_outcome"]["revision"]
            assert updated[0]["current_outcome"]["finalization_recovery"]["delivery_bound"] is True
            assert updated[0]["current_outcome"]["finalization_recovery"]["chat_id"] == chat
            assert all(frame["topic"] == "log" for frame in frames
                       if frame["event"].get("type") == "task_outcome_updated")
            assert "text" not in updated[0] and "content" not in updated[0]
            assert not [frame for frame in frames if frame["event"].get("type") == "task_done"]
            main_frames = main.evaluate("() => window.__lateFrames")
            assert main_frames == [{"topic": "log", "event": updated[0]}], main_frames
            early_frames = early.evaluate("() => window.__lateFrames")
            assert [f for f in early_frames if f["event"].get("type") != "task_started"] == main_frames
            expect(early_activity).to_contain_text("The answer was delivered")
            expect(early_mirror).to_have_count(0)  # the outcome-only frame neither sends nor mirrors the answer
            assert early.evaluate("() => window.__lateNotifications.length") == before_early_notifications
            early_portal.screenshot(path=evidence / f"late-delivery-main-portal-early-done-{engine}.png",
                                    animations="disabled")
            deliver_frame(early, {**old_completion, "type": "chat", "content": old_completion["text"]})
            # This time the stale terminal carrier actually addresses Main. Its one old mirror
            # is the witness that the consumer took it; the portal must not take its old phase.
            expect(early_mirror).to_have_text([_LATE_TEXT])
            assert early_badge.inner_text() == "Done"
            assert early_portal.evaluate("node => node === window.__lateCard")
            expect(early_activity).to_contain_text("The answer was delivered")
            early_portal.screenshot(path=evidence / f"late-delivery-main-portal-after-delayed-failed-{engine}.png",
                                    animations="disabled")

            assert delayed_terminal["revision"] < updated[0]["current_outcome"]["revision"]
            deliver_delayed_terminal(page)
            deliver_delayed_terminal(main)
            page.wait_for_function("""() => window.__lateFrames.some(frame => frame.event.type === 'task_done')""")
            main.wait_for_function("""() => window.__lateFrames.some(frame => frame.event.type === 'task_done')""")
            expect(badge).to_have_text("Done")
            expect(main_badge).to_have_text("Done")
            expect(portal).to_have_count(1)
            expect(mirror).to_have_text([_LATE_TEXT])  # outcome-only repaint, no second answer
            expect(portal).not_to_contain_text(_LATE_TEXT, use_inner_text=True)

            stored = load_task_result(root, tid, strict=True)
            assert stored["status"] == "failed"
            assert stored["reason_code"] == "finalization_incomplete"
            assert stored["outcome_axes"]["execution"]["status"] == "infra_failed"
            recovery = stored["finalization_recovery"]
            assert recovery["answer"] == "exhausted"
            assert recovery["delivery_bound"] is True and recovery["chat_id"] == chat
            assert recovery["attempt"] == 2

            assert terminal_rows() == before_terminal, "the recorded terminal row must not be rewritten"
            assert main_completion_rows() == before_main, "the Main completion is not rewritten or repeated"
            assert len(answer_rows()) == 1, "the late receipt must not send the answer a second time"
            for other, before in other_endings.items():
                row = load_task_result(root, other, strict=True)
                assert (row["status"], row.get("reason_code"),
                        dict(row.get("finalization_recovery") or {})) == before
            assert page.evaluate("() => window.__lateNotifications.length") == before_notifications
            assert main.evaluate("() => window.__lateNotifications.length") == before_main_notifications
            card.screenshot(path=evidence / f"late-delivery-after-{engine}.png", animations="disabled")
            portal.screenshot(path=evidence / f"late-delivery-main-portal-after-{engine}.png", animations="disabled")
            assert not errors.unexpected(), errors
            assert not main_errors.unexpected(), main_errors
            assert not early_errors.unexpected(), early_errors
        finally:
            browser.close()


# A room shows its newest message (DESIGN "History edges"): the feed rests at its
# end and its last row is on screen, clear of the composer drawn over the feed.
_AT_NEWEST = """feed => {
    const root = document.querySelector(feed), box = root.getBoundingClientRect();
    const node = [...root.querySelectorAll('[data-history-id]')].at(-1);
    const composer = root.parentElement.querySelector('.chat-input-area, #chat-input-area');
    const floor = Math.min(box.bottom, composer?.getBoundingClientRect().top ?? box.bottom);
    const rect = node?.getBoundingClientRect();
    return {gap: root.scrollHeight - root.scrollTop - root.clientHeight, text: node?.textContent || '',
        top: rect ? rect.top - box.top : null, clearance: rect ? floor - rect.bottom : null};
}"""
_ROW_OFFSET = "n => n.getBoundingClientRect().top - n.closest('.chat-messages').getBoundingClientRect().top"


def _assert_at_newest(page, feed, newest):
    """The room is at its newest message: no distance left to its end, that row on screen."""
    page.evaluate(_FRAMES)
    at = page.evaluate(_AT_NEWEST, feed)
    assert at["gap"] <= 8 and newest in at["text"], at
    assert at["top"] is not None and at["top"] >= 0 and at["clearance"] >= -1, at
    return at


def _capture_selection_failure(page, title, output, engine, before_box, line_height):
    """Save this synthetic drag's facts before its browser context closes."""
    directory = Path(output) / "browser" / f"history-selection-{engine}-{page.viewport_size['width']}"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        facts = title.evaluate("""(node, before) => {
            const rect = node.getBoundingClientRect(), style = getComputedStyle(node);
            const selection = getSelection();
            const point = {x: before.box.x + 7, y: before.box.y + before.lineHeight / 2};
            return {viewport: {width: innerWidth, height: innerHeight, dpr: devicePixelRatio},
                selection: selection.toString(), rangeCount: selection.rangeCount,
                before, after: {x: rect.x, y: rect.y, width: rect.width, height: rect.height},
                connected: node.isConnected, userSelect: style.userSelect, lineHeight: style.lineHeight,
                hit: document.elementFromPoint(point.x, point.y)?.outerHTML,
                title: node.outerHTML, line: node.closest('.chat-live-line')?.outerHTML};
        }""", {"box": before_box, "lineHeight": line_height})
        (directory / "selection.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
    except Exception as error:
        print(f"HISTORY_SELECTION_DIAGNOSTIC facts unavailable: {type(error).__name__}", flush=True)
    for name, capture in (
        ("screenshot", lambda: page.screenshot(path=str(directory / "screenshot.png"), timeout=5_000)),
        ("dom", lambda: (directory / "page.html").write_text(page.content(), encoding="utf-8")),
    ):
        try:
            capture()
        except Exception as error:
            print(f"HISTORY_SELECTION_DIAGNOSTIC {name} unavailable: {type(error).__name__}", flush=True)
    print(f"HISTORY_SELECTION_DIAGNOSTIC {directory}", flush=True)


def _assert_main_beginning_visible(page):
    page.locator(MAIN).evaluate("node => { node.scrollTop = 0; node.dispatchEvent(new Event('scroll')); }")
    page.evaluate(_SETTLE_RESTORE_FRAMES)
    bounds = page.evaluate("""() => {
        const root = document.querySelector('#chat-messages');
        const first = [...root.querySelectorAll('.message')].find(node => node.textContent === 'history-human-0000');
        const note = root.parentElement.querySelector('.chat-load-older-note');
        const header = document.querySelector('#page-chat .chat-page-header');
        const box = root.getBoundingClientRect();
        const noteBox = note?.getBoundingClientRect(), headerBox = header?.getBoundingClientRect();
        return {top: first?.getBoundingClientRect().top, noteTop: noteBox?.top, noteBottom: noteBox?.bottom,
            noteInHeader: header?.contains(note), headerTop: headerBox?.top, headerBottom: headerBox?.bottom,
            floor: Math.max(box.top, header?.getBoundingClientRect().bottom || 0),
            bottom: box.bottom, scrollTop: root.scrollTop, note: note?.textContent};
    }""")
    assert bounds["scrollTop"] <= 1, bounds
    assert bounds["floor"] - 2 <= bounds["top"] < bounds["bottom"], bounds
    # Uncertain coverage stays in persistent chrome; a complete beginning note
    # belongs at the feed edge. Both must remain visible in their actual owner.
    note_floor = bounds["headerTop"] if bounds["noteInHeader"] else bounds["floor"]
    note_ceiling = bounds["headerBottom"] if bounds["noteInHeader"] else bounds["bottom"]
    assert note_floor - 2 <= bounds["noteTop"] < bounds["noteBottom"] <= note_ceiling + 2, bounds
    assert bounds["note"] in {"Beginning of saved history", "Some saved history is not loaded. Shown messages may have gaps."}, bounds


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_history_archive_navigation_arrival_retry_and_sparse_project(
    direct_server_with_data, browser_engine, tmp_path,
):
    from playwright.sync_api import sync_playwright

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    _bulk_history(root)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            for width, height, mobile in [(1280, 850, False), (390, 844, True)]:
                context = browser.new_context(viewport={"width": width, "height": height},
                                              is_mobile=mobile, has_touch=mobile)
                page = context.new_page()
                try:
                    _open(page, url)
                    first = next(read["body"] for read in _reads(page) if read.get("body"))
                    assert first["page_cursor"] and first["has_more"]
                    assert first["window"]["complete"] is False
                    initial_id = next(row["history_id"] for row in first["messages"]
                                      if row.get("text") == "history-human-1800")
                    page.evaluate("() => { window.__historyFault = 'fail'; }")
                    _step(page, MAIN)
                    assert page.locator(f"{MAIN} .chat-load-older button").inner_text() == "Retry loading messages"
                    failed_cursor = _reads(page)[-1]["cursor"]
                    assert page.locator(f'{MAIN} [data-history-id="{initial_id}"]').count() == 1
                    _step(page, MAIN)
                    assert _reads(page)[-1]["cursor"] == failed_cursor

                    page.evaluate("() => { window.__historyFault = 'hold'; }")
                    page.locator(f"{MAIN} .chat-load-older button").evaluate("node => node.click()")
                    page.wait_for_function("() => Boolean(window.__heldHistory)")
                    live_text = f"LIVE_DURING_HISTORY_{browser_engine}_{width}"
                    # The server stores a reply while the older page is held.
                    live = _human(1900, text=live_text, direction="out", format="markdown",
                                  ts="2026-09-13T10:00:00Z")
                    dialogue_store.append(root, "chat", live)
                    _emit_ws_frame(page, {"type": "chat", "role": "assistant", "chat_id": 1,
                                          "content": live_text, "ts": live["ts"]})
                    page.evaluate("() => window.__releaseHistory()")
                    _idle(page, MAIN)
                    assert page.locator(f"{MAIN} .message").filter(has_text=live_text).count() == 1
                    _to_beginning(page, MAIN)
                    assert page.locator(f"{MAIN} .chat-load-newer").count() == 0
                    page.locator(f"{MAIN} .message").filter(has_text="history-human-0000").wait_for(state="attached")
                    _assert_main_beginning_visible(page)
                    records = [row for read in _reads(page) if read.get("body", {}).get("messages")
                               for row in read["body"]["messages"]]
                    assert len({row["text"] for row in records if row.get("text", "").startswith("history-human-")}) == 1801
                    assert len({row["text"] for row in records if row.get("text", "").startswith("history-progress-")}) == 726
                    mounted = page.locator(f"{MAIN} [data-history-id]").evaluate_all(
                        "nodes => nodes.map(node => node.dataset.historyId)")
                    evidence = _evidence_dir(tmp_path)
                    (evidence / f"archive-dom-{browser_engine}-{width}.json").write_text(json.dumps(
                        page.locator(f"{MAIN} [data-history-id]").evaluate_all("""nodes => nodes.map(node => ({
                            id: node.dataset.historyId, tag: node.tagName, className: node.className,
                            task: node.closest('.chat-live-card')?.dataset.taskId, text: node.textContent.slice(0, 180),
                        }))"""), indent=2), encoding="utf-8")
                    _screenshot(page, tmp_path, f"archive-beginning-{browser_engine}-{width}")
                    assert len(mounted) == len(set(mounted)), "physical source rows must not duplicate"
                    assert len(mounted) < 1200, "distant page bodies must leave the rendered window"
                    # At the beginning the control has left; the present is the floating
                    # control's: one read of the newest page, which lands at its end.
                    assert page.locator(f"{MAIN} .chat-load-older button").evaluate("node => node.hidden")
                    seen = len(_reads(page))
                    page.locator("#chat-scroll-bottom").click()
                    page.wait_for_function("n => window.__historyReads.length > n", arg=seen)
                    _idle(page, MAIN)
                    assert [read["cursor"] for read in _reads(page)[seen:]] == [None]
                    _assert_at_newest(page, MAIN, live_text)
                    assert page.locator(f"{MAIN} .chat-load-newer").count() == 0
                    assert page.locator(f"{MAIN} .message").filter(has_text=live_text).count() == 1
                    page.reload(wait_until="domcontentloaded")
                    _idle(page, MAIN)
                    assert page.locator(f"{MAIN} .message").filter(has_text=live_text).count() == 1
                finally:
                    context.close()
            project = _sparse_history(root)
            for width, height, mobile in [(1280, 850, False), (390, 844, True)]:
                context = browser.new_context(viewport={"width": width, "height": height},
                                              is_mobile=mobile, has_touch=mobile)
                page = context.new_page()
                try:
                    _open(page, url)
                    feed = _open_project(page, project)
                    _assert_at_newest(page, feed, "SPARSE_LATEST_MESSAGE")
                    _to_beginning(page, feed)
                    # Every row of this room is mounted, so no edge control may claim
                    # that something newer waits beyond the rendered transcript, and
                    # further edge scrolling must not rescan the foreign-room pages.
                    assert page.locator(f"{feed} .chat-load-newer").count() == 0
                    settled = len(_reads(page, project["chat_id"]))
                    for direction in ("newer", "newer", "older"):
                        page.locator(feed).evaluate(_EDGE_SCROLL, direction)
                        _idle(page, feed)
                    assert len(_reads(page, project["chat_id"])) == settled, "a settled sparse room must not refetch"
                    assert page.locator(f"{feed} .message").filter(has_text="SPARSE_FIRST_SAVED_MESSAGE").count() == 1
                    assert "OTHER_ROOM_ONLY" not in page.locator(feed).locator('..').inner_text()
                    # A page is counted in the room's own rows: the first read holds both of
                    # them, behind five archives of another room, and no page is read empty.
                    assert not any(read.get("cursor") for read in _reads(page, project["chat_id"]))
                    _screenshot(page, tmp_path, f"sparse-beginning-{browser_engine}-{width}")
                finally:
                    context.close()
        finally:
            browser.close()


def _feature_history(root):
    from ouroboros.artifacts import store_task_artifact_bytes
    from ouroboros.project_dialogue import append_chat_annotation
    from ouroboros.projects_registry import create_project

    project = create_project(root, "history-details", name="History detail room")
    destination = create_project(root, "history-destination", name="Routing destination room")
    cid = project["chat_id"]
    quiz = {"quiz_id": "saved-choice", "question": "How should the retained history read?",
            "options": [{"label": "First", "detail": "Keep the first form"},
                        {"label": "Second", "detail": "Keep the second form", "recommended": True}],
            "state": "open", "assumption": "Keep inspecting the archive"}
    comment = "Use my own words\nKeep both lines."
    image = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jWQAAAABJRU5ErkJggg==")
    image_name = f"chat-media-{hashlib.sha256(image).hexdigest()}.png"
    for name, content in [(image_name, image), ("history-note.txt", b"Persisted history document\n")]:
        store_task_artifact_bytes(root, "history-media", name, content)
    old = [
        _human(0, cid, text="FEATURE_FIRST_SAVED_MESSAGE"),
        _human(1, cid, direction="out", type="quiz", task_id="quiz-owner", text=quiz["question"], quiz=quiz),
        _human(2, cid, direction="out", type="photo", task_id="history-media", text="Archived image", caption="Archived image",
               mime="image/png", download_url=f"/api/tasks/history-media/artifacts/{image_name}"),
        _human(3, cid, direction="out", type="document", task_id="history-media", text="Archived document", caption="Archived document",
               filename="history-note.txt", mime="text/plain", size_bytes=27,
               download_url="/api/tasks/history-media/artifacts/history-note.txt"),
        _human(4, cid, text="Routed archive message", client_message_id="routed-archive"),
    ]
    dialogue_test.seed(root, archives={"chat_20260901T000000.jsonl": old})
    # Only the conversation keeps Load more history: the narration's oldest rows
    # arrive with an older page of the conversation, before its first message.
    dialogue_test.seed(root, live={"chat": [
        _human(5, cid, text="Routed to another project", client_message_id="routed-other"),
        *[_human(index, cid) for index in range(6, 1655)],
        _human(1656, cid, direction="system", type="quiz_answer", task_id="quiz-owner", text="",
               quiz={**quiz, "state": "answered", "comment": comment}),
        *[_human(1700 + index, cid, text=f"Following dialogue {index}", ts="2026-09-12T10:00:01Z")
          for index in range(20)]]})
    append_chat_annotation(root, "routed-archive", action="route_to_project", status="delivered",
                           target="far-parent", target_label="History detail room", project_id=project["id"], project_chat_id=cid)
    append_chat_annotation(root, "routed-other", action="route_to_project", status="delivered",
                           target_label=destination["name"], project_id=destination["id"], project_chat_id=destination["chat_id"])
    child = {"task_id": "linked-child", "delegation_role": "subagent", "subagent_task_id": "linked-child",
             "parent_task_id": "far-parent", "root_task_id": "far-parent", "subagent_role": "Archive reader"}
    dialogue_test.seed(root, archives={"progress_20260901T000000.jsonl": [
        _progress(0, cid, task_id="far-parent", content="FAR_PARENT_ORIGINAL_NARRATION"),
        _progress(1, cid, **child, subagent_event="progress", content="EARLY_CHILD_NARRATION"),
    ], **{f"progress_20260902T00000{index}.jsonl": [
        _progress(2 + index * 130 + offset, cid) for offset in range(130)
    ] for index in range(5)}})
    narration = "## Copyable heading\n\nParagraph after heading. " + "Reading preserved source. " * 24
    narration += "\n[Reference link](https://example.com/history-reference)"
    review = {"panels": [{"panel_id": "history-panel", "surface": "task_acceptance", "aggregate_signal": "PASS",
                           "transport_status": "success", "parse_status": "valid", "reason": "REVIEW_DETAIL_SENTINEL", "actors": []}]}
    child_result = "TERMINAL_CHILD_RESULT\n## Result heading\nResult paragraph. UNIQUE_CHILD_TAIL"
    dialogue_test.seed(root, live={"progress": [
        _progress(700, cid, **child, subagent_event="completed", status="completed", content="Child finished",
                  result=child_result),
        _progress(701, cid, task_id="focus-root", content=narration, suggested_name="Selectable history title"),
    ]})
    dialogue_test.import_all(root)  # an older install's chains, as the upgrade imports them
    for task_id in ["far-parent", "linked-child", "focus-root", "history-media", "quiz-owner", *[f"history-task-{n}" for n in range(5)]]:
        _result(root, task_id, chat_id=cid, project_id=project["id"],
                **({"review_projection": review, "suggested_name": "Selectable history title"} if task_id == "focus-root" else {}))
    return project, destination, comment


def _open_review_control(control, *, wheel=False):
    page = control.page
    if wheel:
        # Reveal the control first. A later scroll into view would move the reading anchor out of the timeline.
        control.evaluate("""node => {
            const feed = node.closest('.chat-messages');
            feed.scrollTop += node.getBoundingClientRect().top - feed.getBoundingClientRect().top - 114;
        }""")
        page.evaluate(_SETTLE_RESTORE_FRAMES)
        position = """node => {
            const timeline = node.closest('.chat-live-card').querySelector(':scope > [data-live-timeline]');
            const rect = timeline.getBoundingClientRect();
            return {x: rect.left + 10, y: rect.top + 50, feed: node.closest('.chat-messages').scrollTop,
                remaining: timeline.scrollHeight - timeline.clientHeight - timeline.scrollTop};
        }"""
        start = control.evaluate(position)
        page.mouse.move(start["x"], start["y"])
        for delta in (-64, 64):
            page.mouse.wheel(0, delta)
            page.evaluate(_SETTLE_RESTORE_FRAMES)
            at = control.evaluate(position)
            assert at["feed"] == start["feed"], at
            assert at["remaining"] > 2 if delta < 0 else abs(at["remaining"]) <= 1, at

    # Capture after Playwright's actionability scroll and before the disclosure (including native summary).
    control.evaluate("""node => {
        const feed = node.closest('.chat-messages');
        const top = () => node.getBoundingClientRect().top - feed.getBoundingClientRect().top;
        window.__reviewPress = null;
        node.addEventListener('click', event => {
            const press = {trusted: event.isTrusted, before: top(), feed: feed.scrollTop,
                remaining: feed.scrollHeight - feed.clientHeight - feed.scrollTop};
            requestAnimationFrame(() => requestAnimationFrame(() => { press.frame2 = top(); }));
            window.__reviewPress = () => ({...press, settled: top(), connected: node.isConnected,
                open: node.getAttribute('aria-expanded') === 'true' || node.parentElement.open});
        }, {capture: true, once: true});
    }""")
    control.click()
    page.evaluate(_SETTLE_RESTORE_FRAMES)
    press = page.evaluate("() => window.__reviewPress()")
    assert press["trusted"] and press["connected"] and press["open"], (control, press)
    assert min(press["feed"], press["remaining"]) > 100, press
    if wheel:
        assert press["feed"] == start["feed"], "the click scrolled the feed after the timeline gesture"
    for when in ("frame2", "settled"):
        assert abs(press[when] - press["before"]) <= 2, (control, when, press)


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_history_details_selection_replay_and_project_reopen(direct_server_with_data, browser_engine, tmp_path, request):
    from playwright.sync_api import sync_playwright

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    project, destination, comment = _feature_history(root)
    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            for width, height, mobile in [(1280, 900, False), (390, 844, True)]:
                context = browser.new_context(viewport={"width": width, "height": height},
                                              is_mobile=mobile, has_touch=mobile)
                context.route("https://example.com/history-reference", lambda route: route.fulfill(body="Reference opened"))
                page = context.new_page()
                try:
                    _open(page, url)
                    feed = _open_project(page, project)
                    card = page.locator(f'{feed} .chat-live-card[data-task-id="focus-root"]')
                    card.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
                    line = card.locator(':scope > [data-live-timeline] .chat-live-line.expandable').filter(has_text="Copyable heading").first
                    toggle = line.locator('[data-live-line-toggle]')
                    title = line.locator('.chat-live-line-title')
                    title.scroll_into_view_if_needed()
                    line_height = title.evaluate("node => parseFloat(getComputedStyle(node).lineHeight)")
                    # The press starts on the title's first line once the title stands still and takes the pointer
                    # right there (hover's actionability: stable, receives events), never on a box still moving.
                    title.hover(position={"x": 7, "y": line_height / 2})
                    box = title.bounding_box()
                    page.mouse.down()
                    page.mouse.move(box["x"] + min(box["width"] - 4, 100), box["y"] + line_height / 2, steps=10)
                    page.mouse.up()
                    try:
                        assert page.evaluate("() => getSelection().toString().length > 0")
                    except AssertionError:
                        from tests.ci_evidence import output_dir

                        evidence = output_dir(request.config) or _evidence_dir(tmp_path)
                        _capture_selection_failure(page, title, evidence, browser_engine, box, line_height)
                        raise
                    assert line.get_attribute("data-expanded") == "0", "drag selection must not activate the title"
                    page.evaluate("() => getSelection().removeAllRanges()")
                    toggle.click()
                    assert line.get_attribute("data-expanded") == "1"
                    toggle.press("Enter")
                    assert line.get_attribute("data-expanded") == "0"
                    toggle.press(" ")
                    assert line.get_attribute("data-expanded") == "1"
                    assert line.locator('.chat-live-line-title br').count() > 0
                    copied = title.evaluate("""node => {
                        const range = document.createRange(); range.selectNodeContents(node);
                        const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
                        const copied = selection.toString(); selection.removeAllRanges(); return copied;
                    }""")
                    assert "Copyable heading\n" in copied and "Paragraph after heading" in copied
                    assert copied.count("Reading preserved source.") == 24
                    assert copied.rstrip().endswith("Reference link"), "copy must reach the full narration tail"
                    with page.expect_popup() as popup:
                        line.get_by_role("link", name="Reference link").click()
                    popup.value.wait_for_load_state()
                    popup.value.close()
                    assert line.get_attribute("data-expanded") == "1", "nested link must not toggle its title owner"

                    controls = (card.locator('[data-live-review-summary]'), card.locator('[data-review-group-toggle]'),
                                card.locator('[data-review-facts] > summary').first)
                    for control in controls:
                        _open_review_control(control)
                    if not mobile:
                        for control in reversed(controls):
                            control.press("Space")
                            assert control.evaluate("""node => node.getAttribute('aria-expanded') === 'false'
                                || node.parentElement.open === false""")
                        for control in controls:
                            _open_review_control(control, wheel=True)
                    detail = card.locator('[data-review-attempt-detail]').first
                    assert "REVIEW_DETAIL_SENTINEL" in detail.inner_text()
                    page.evaluate("""({feed, lineKey}) => {
                        const root = document.querySelector(feed);
                        const line = root.querySelector(`[data-live-line-key="${lineKey}"]`);
                        const card = line.closest('.chat-live-card');
                        const detail = card.querySelector('[data-review-attempt-detail]');
                        const focus = card.querySelector('[data-review-facts] > summary');
                        focus.focus({preventScroll:true});
                        root.scrollTop += detail.getBoundingClientRect().top - root.getBoundingClientRect().top - 80;
                        const range = document.createRange(); range.selectNodeContents(line.querySelector('.chat-live-line-title'));
                        const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
                        window.__historyKept = {line, detail, focus, selection: selection.toString(),
                            remaining: root.scrollHeight - root.scrollTop - root.clientHeight,
                            top: detail.getBoundingClientRect().top - root.getBoundingClientRect().top};
                    }""", {"feed": feed, "lineKey": line.get_attribute("data-live-line-key")})
                    assert page.evaluate("() => window.__historyKept.remaining > 100"), "fixture must place the review away from bottom-follow"
                    _screenshot(page, tmp_path, f"review-before-prepend-{browser_engine}-{width}")
                    _step(page, feed)
                    kept = page.evaluate("""feed => {
                        const root = document.querySelector(feed), old = window.__historyKept;
                        return {line: root.contains(old.line), detail: root.contains(old.detail),
                            focused: document.activeElement === old.focus,
                            selection: getSelection().toString() === old.selection,
                            drift: Math.abs(old.detail.getBoundingClientRect().top - root.getBoundingClientRect().top - old.top)};
                    }""", feed)
                    _screenshot(page, tmp_path, f"review-after-prepend-{browser_engine}-{width}")
                    assert kept["line"] and kept["detail"] and kept["focused"] and kept["selection"], kept
                    assert kept["drift"] <= 6, kept
                    _screenshot(page, tmp_path, f"selected-review-{browser_engine}-{width}")
                    page.evaluate("() => { getSelection().removeAllRanges(); document.activeElement?.blur(); }")
                    _to_beginning(page, feed)
                    child = page.locator(f'{feed} .chat-live-card[data-task-id="linked-child"]')
                    assert child.get_attribute("data-finished") == "1"
                    # A finished helper is read on its root's map once picked there: a settled team under a finished,
                    # collapsed root waits behind its Team door (DESIGN §5, the subagent map).
                    pick_on_map(page, "linked-child", within=feed)
                    child.wait_for(state="visible")
                    if child.get_attribute("data-expanded") != "1":
                        child.locator(':scope > [data-live-summary-button] [data-live-disclosure]').click()
                    assert "EARLY_CHILD_NARRATION" in child.inner_text()
                    assert "TERMINAL_CHILD_RESULT" in child.inner_text()
                    assert child.locator(':scope > [data-live-summary-button] [data-live-phase]').inner_text() == "Done"
                    evidence = _evidence_dir(tmp_path)
                    (evidence / f"terminal-child-{browser_engine}-{width}.html").write_text(child.evaluate("node => node.outerHTML"), encoding="utf-8")
                    _screenshot(page, tmp_path, f"terminal-child-{browser_engine}-{width}")
                    result_line = child.locator(':scope > [data-live-timeline] .chat-live-line').filter(has_text="TERMINAL_CHILD_RESULT").first
                    assert result_line.count() == 1, "the full terminal result must remain accessible in the child timeline"
                    if result_line.locator('[data-live-line-toggle]').count() and result_line.get_attribute("data-expanded") != "1":
                        result_line.locator('[data-live-line-toggle]').click()
                    result_copy = result_line.locator('.chat-live-line-body').evaluate("""node => {
                        const range = document.createRange(); range.selectNodeContents(node);
                        const selection = getSelection(); selection.removeAllRanges(); selection.addRange(range);
                        const copied = selection.toString(); selection.removeAllRanges(); return copied;
                    }""")
                    # A completed child's result is its report to the parent (#2273); [RESULT] stays for other endings.
                    assert result_copy.startswith("Report to parent\n") and "TERMINAL_CHILD_RESULT" in result_copy
                    assert "Result heading\n" in result_copy and "UNIQUE_CHILD_TAIL" in result_copy
                    quiz = page.locator(f'{feed} [data-quiz-id="saved-choice"]')
                    assert quiz.get_attribute("data-state") == "answered"
                    assert quiz.locator('.chat-quiz-answer').text_content() == f"Owner's answer: {comment}"
                    assert quiz.locator('.chat-quiz-option').count() == 2
                    assert quiz.locator('.chat-quiz-option.chosen').count() == 0
                    assert quiz.locator('.chat-quiz-option-recommended').count() == 1
                    image = page.locator(f'{feed} img')
                    page.wait_for_function("feed => [...document.querySelectorAll(`${feed} img`)].some(img => img.complete && img.naturalWidth > 0)", arg=feed)
                    assert image.count() > 0
                    assert page.locator(feed).get_by_text("history-note.txt", exact=True).count() > 0
                    anchor = page.locator(f'{feed} [data-client-message-id="routed-archive"]')
                    assert anchor.locator('.msg-routing-annotation').text_content() == "Routed to project · History detail room"
                    assert anchor.locator('.msg-routing-annotation').get_by_role("button").count() == 0
                    assert anchor.locator('.msg-routing-actions').count() == 0
                    other = page.locator(f'{feed} [data-client-message-id="routed-other"]')
                    # Words that went to another room end their one receipt line with that room's Project
                    # reference (DESIGN "Its form follows the surface's job"); no second row, right above the time.
                    assert other.locator('.msg-routing-annotation [data-intent="open-project"]').count() == 1
                    assert other.locator('.msg-routing-actions').count() == 0
                    assert other.evaluate("""node => {
                        const note = node.querySelector('.msg-routing-annotation'), time = node.querySelector('.msg-time');
                        const follows = (a, b) => (a.compareDocumentPosition(b) & Node.DOCUMENT_POSITION_FOLLOWING) !== 0;
                        return Boolean(note && time) && follows(note, time);
                    }""")
                    # Live receipt updates use the same room address as retained history.
                    for routed_project in (project, destination):
                        _emit_ws_frame(page, {"type": "message_annotation", "annotation_type": "routing_ack",
                            "chat_id": project["chat_id"], "client_message_id": "routed-other",
                            "action": "route_to_project", "status": "delivered", "target_label": routed_project["name"],
                            "project_id": routed_project["id"], "project_chat_id": str(routed_project["chat_id"])})
                        reference = other.locator('.msg-routing-annotation [data-intent="open-project"]')
                        if routed_project is destination:
                            assert other.locator('.msg-routing-annotation > span').first.text_content() == "Routed to"
                            assert reference.count() == 1
                        else:
                            assert other.locator('.msg-routing-annotation').text_content() == f"Routed to project · {routed_project['name']}"
                            assert reference.count() == 0
                    anchor.scroll_into_view_if_needed()
                    _screenshot(page, tmp_path, f"archive-features-{browser_engine}-{width}")
                    other.scroll_into_view_if_needed()
                    _screenshot(page, tmp_path, f"routing-other-project-{browser_engine}-{width}")
                    other.locator('.msg-routing-annotation [data-intent="open-project"]').click()
                    destination_feed = f'#pchat-{destination["id"]}-messages'
                    page.locator(destination_feed).wait_for(state="visible", timeout=30_000)
                    _idle(page, destination_feed)
                    _screenshot(page, tmp_path, f"routing-destination-opened-{browser_engine}-{width}")
                    # Opened again after reading back to its first message, the kept room is found as left, on
                    # that passage (owner 2026-11-03, DESIGN "History edges"), and reads no older page again;
                    # `Scroll to latest message` is the one return to its newest message (owner decision 2026-10-05).
                    # The destination was a jump from this room (DESIGN "Layers and dismissal"): its × returns
                    # here, this room's × goes to Main, and the room opens again from its row.
                    seen = len(page.evaluate("() => window.__historyReads"))
                    page.locator('#project-panel-close').click()
                    page.locator(f'#pchat-{project["id"]}-messages').wait_for(state="visible", timeout=30_000)
                    page.locator('#project-panel-close').click()
                    page.wait_for_function("() => !document.body.classList.contains('project-panel-open')")
                    reopened = _open_project(page, project)
                    assert not [read["cursor"] for read in page.evaluate("n => window.__historyReads.slice(n)", seen)
                                if read["cursor"]], "no older page is read again"
                    assert other.count() == 1, "the passage read before leaving is still there"
                    page.locator(f'#pchat-{project["id"]}-scroll-bottom').click()
                    _idle(page, reopened)
                    _assert_at_newest(page, reopened, "Following dialogue 19")
                    _screenshot(page, tmp_path, f"reopened-at-newest-{browser_engine}-{width}")
                finally:
                    context.close()
        finally:
            browser.close()


QUIET_ASK = "QUIET_ORIGIN_REQUEST: plan the archive migration"


def _rooms_behind_other_traffic(root):
    """Two Projects whose rows lie only in OLD archives, behind other rooms' traffic.

    ``history-quiet`` holds the owner's request that started it (a retained origin)
    and 12 messages in the oldest archive, behind eleven archives of other rooms;
    ``history-deep`` holds 400 messages (more than two pages) in two archives of its
    own, five archives of another room between and after them. The upgrade is settled:
    its maintenance pass has derived every room's appearance keys, as it does once the
    import is done (until it has, a Project's window names `chat_appearances_deriving`
    and is never complete).
    """
    from ouroboros import room_appearances
    from ouroboros.project_dialogue import build_owner_message_ref
    from ouroboros.projects_registry import bind_task_to_project, create_project

    quiet = create_project(root, "history-quiet", name="Quiet archived room")
    deep = create_project(root, "history-deep", name="Deep archived room")
    busy = create_project(root, "history-busy", name="Busy other room")
    asked = "2026-08-01T09:00:00Z"
    bind_task_to_project(root, "quiet-root", quiet["id"], quiet["chat_id"], origin={
        "ref": build_owner_message_ref(chat_id=1, client_message_id="quiet-ask", ts=asked, text=QUIET_ASK),
        "text": QUIET_ASK})
    at = lambda day, index: f"2026-08-{day:02d}T{10 + index // 60:02d}:{index % 60:02d}:00Z"  # noqa: E731

    def busy_archives(stamp):
        dialogue_test.seed(root, archives={f"chat_{stamp}{segment}.jsonl": [
            _human(index, busy["chat_id"], text="OTHER_ROOM_ONLY " + "x" * 2000) for index in range(350)]
            for segment in range(5)})

    dialogue_test.seed(root, archives={"chat_20260801T000000.jsonl": [
        _human(0, ts=asked, client_message_id="quiet-ask", text=QUIET_ASK),
        *[_human(index, quiet["chat_id"], ts=at(1, index), direction="out" if index % 2 else "in",
                 text=f"QUIET_ROW_{index:02d}") for index in range(12)],
        *[_human(index, deep["chat_id"], ts=at(2, index), text=f"DEEP_ROW_{index:04d}") for index in range(200)],
    ]})
    busy_archives("20260803T00000")
    dialogue_test.seed(root, archives={"chat_20260804T000000.jsonl": [
        _human(index, deep["chat_id"], ts=at(4, index - 200), text=f"DEEP_ROW_{index:04d}")
        for index in range(200, 400)]})
    busy_archives("20260805T00000")
    dialogue_test.seed(root, live={"chat": [
        _human(index, busy["chat_id"], text=f"OTHER_ROOM_LIVE {index}") for index in range(20)]})
    dialogue_test.import_all(root)  # the upgrade imports the old archives
    # The server runs its own maintenance beside this process, and a pass moves the mark only from the value it read,
    # so this one repeats until nothing is owed.
    for _pass in range(10):
        if not room_appearances.owed(root):
            break
        room_appearances.run(root, lambda: False)
    assert not room_appearances.owed(root), "the appearance pass is done"
    return quiet, deep


@pytest.mark.parametrize("browser_engine", ["chromium", "webkit"])
def test_a_room_behind_other_rooms_archives_opens_at_its_newest_message_and_pages_only_older(
    direct_server_with_data, browser_engine, tmp_path,
):
    """The owner's complaint (2026-10-04): a Project quiet for a while opened with nothing but
    its retained origin, its own messages cut off by other rooms' newer archives. A room's
    pages are its own rows (owner decisions 2026-10-05): it opens at its newest message
    without a press, complete when its whole history fits, and `Load more history` only
    ever lands the next OLDER rows above, by the previous page's cursor, until it leaves."""
    import re

    from playwright.sync_api import sync_playwright

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    quiet, deep = _rooms_behind_other_traffic(root)
    texts = "nodes => nodes.map(node => node.textContent)"

    def deep_rows(feed):
        found = (re.search(r"DEEP_ROW_(\d{4})", text) for text in
                 page.locator(f"{feed} [data-history-id]").evaluate_all(texts))
        return [int(match.group(1)) for match in found if match]

    with sync_playwright() as pw:
        browser = getattr(pw, browser_engine).launch(headless=True)
        try:
            for width, height, mobile in [(1280, 850, False), (390, 844, True)]:
                context = browser.new_context(viewport={"width": width, "height": height},
                                              is_mobile=mobile, has_touch=mobile)
                page = context.new_page()
                try:
                    _open(page, url)
                    feed = _open_project(page, quiet)
                    _assert_at_newest(page, feed, "QUIET_ROW_11")
                    reads = _reads(page, quiet["chat_id"])
                    assert reads and not any(read["cursor"] for read in reads), "opened without a press"
                    body = reads[-1]["body"]
                    assert body["window"]["complete"] is True and body["has_more"] is False, body["window"]
                    assert not any(row.get("origin_projected") for row in body["messages"]), \
                        "the request's own saved row adopts the retained origin"
                    shown = [text for text in page.locator(f"{feed} [data-history-id]").evaluate_all(texts)
                             if "QUIET_" in text]
                    assert len(shown) == 13 and QUIET_ASK in shown[0] and "QUIET_ROW_11" in shown[-1], shown
                    assert page.locator(f"{feed} .saved-project-context").count() == 0
                    panel = page.locator(feed).locator("..").inner_text()
                    assert "Some saved history is not loaded" not in panel and "OTHER_ROOM_ONLY" not in panel
                    assert page.locator(f"{feed} .chat-load-older-note").inner_text() == "Beginning of saved history"
                    assert page.locator(f"{feed} .chat-load-older button").evaluate("node => node.hidden")
                    _screenshot(page, tmp_path, f"quiet-room-newest-{browser_engine}-{width}")

                    page.locator("#project-panel-close").click()
                    feed = _open_project(page, deep)
                    _assert_at_newest(page, feed, "DEEP_ROW_0399")
                    reads = _reads(page, deep["chat_id"])
                    assert reads and not any(read["cursor"] for read in reads), "opened without a press"
                    newest = reads[0]["body"]  # the first recent read owns the paging chain
                    shown = deep_rows(feed)
                    assert newest["has_more"] is True and shown == list(range(250, 400)), shown[:3]
                    button = page.locator(f"{feed} .chat-load-older button")
                    cursor, presses = newest["next_cursor"], 0
                    while not button.evaluate("node => node.hidden"):
                        assert presses < 4, "the room's 400 messages are three pages"
                        # The reader scrolls up to the control and presses it.
                        page.locator(feed).evaluate(
                            "n => { n.dispatchEvent(new WheelEvent('wheel', {deltaY: -1})); n.scrollTop = 160; }")
                        page.evaluate(_FRAMES)
                        button.scroll_into_view_if_needed()
                        page.evaluate(_FRAMES)
                        first = page.locator(f"{feed} [data-history-id]").filter(has_text=f"DEEP_ROW_{shown[0]:04d}")
                        place, seen = first.evaluate(_ROW_OFFSET), len(_reads(page, deep["chat_id"]))
                        button.click()
                        page.wait_for_function("([id, n]) => window.__historyReads.filter(r => r.chatId === id).length > n",
                                               arg=[deep["chat_id"], seen])
                        _idle(page, feed)
                        presses += 1
                        pressed = _reads(page, deep["chat_id"])[seen:]
                        assert [read["cursor"] for read in pressed] == [cursor], \
                            "one press reads the next older page, by the cursor the previous page gave"
                        assert pressed[0]["body"]["messages"], "no press lands nothing"
                        now = deep_rows(feed)
                        added = now[:len(now) - len(shown)]
                        assert added and now[len(added):] == shown and added == sorted(added) and added[-1] < shown[0], \
                            ("older rows land above the rows already shown", added[:3], shown[:3])
                        assert abs(first.evaluate(_ROW_OFFSET) - place) <= 8, "the reader keeps their place"
                        shown, cursor = now, pressed[0]["body"].get("next_cursor")
                    assert presses == 2 and shown == list(range(400)), (presses, shown[:3])
                    assert all(read["cursor"] != newest["page_cursor"] for read in _reads(page, deep["chat_id"])), \
                        "the newest page is never read again"
                    assert page.locator(f"{feed} .chat-load-older-note").inner_text() == "Beginning of saved history"
                    _screenshot(page, tmp_path, f"deep-room-beginning-{browser_engine}-{width}")
                finally:
                    context.close()
        finally:
            browser.close()



# One `Load more history` press costs a bounded number of layouts, however many rows its page holds: the page is applied
# and released in one viewport transaction whose layout reads are batched (`web/modules/layout_batch.js`). Before, each
# row's read laid the whole document out again (136-713 layouts per press here; 25-38 s per deep press at ~48k elements
# in the macOS app's WKWebView). CDP `LayoutCount` also sees layouts the engine forces natively (Chromium lays out on a
# selection read), which a JS-side counter misses. The fixture is the real chat instance with only its transport
# stubbed; `shared` reuses the same expanded cards on every page, so mounted cards move and their timelines replay.
_WAIT_FRAMES = "async n => { for (let i = 0; i < n; i++) await new Promise(requestAnimationFrame) }"
_MARK_PASSAGE = """() => { const feed = document.querySelector('#chat-messages'), box = feed.getBoundingClientRect();
    const node = [...feed.children].find(n => n.dataset.historyId && n.getBoundingClientRect().bottom > box.top);
    window.__place = { node, top: node.getBoundingClientRect().top - box.top }; }"""
_PASSAGE_KEPT = """() => { const { node, top } = window.__place, feed = document.querySelector('#chat-messages');
    const shift = node.getBoundingClientRect().top - feed.getBoundingClientRect().top - top;
    return node.isConnected && Math.abs(shift) <= 1; }"""


def _layout_count(cdp):
    return next(m["value"] for m in cdp.send("Performance.getMetrics")["metrics"] if m["name"] == "LayoutCount")


def _layouts_per_press(browser, url, size, kind):
    context = browser.new_context(viewport={"width": 1000, "height": 800})
    try:
        page = context.new_page()
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        cdp = context.new_cdp_session(page)
        cdp.send("Performance.enable")
        page.goto(f"{url}/static/tests/history_layout_fixture.html?n={size}&kind={kind}")
        page.wait_for_function("window.__ready")
        if kind == "shared":
            page.locator("[data-live-disclosure]").evaluate_all("buttons => buttons.forEach(b => b.click())")
        page.evaluate(_WAIT_FRAMES, 36)
        layouts, rows = [], []
        for _ in range(5):
            page.evaluate("""() => { const feed = document.querySelector('#chat-messages');
                feed.dispatchEvent(new WheelEvent('wheel', { deltaY: -1 })); feed.scrollTop = 160; }""")
            page.evaluate(_WAIT_FRAMES, 36)
            page.evaluate(_MARK_PASSAGE)
            reads = page.evaluate("window.__reads.length")
            before = _layout_count(cdp)
            page.locator(".chat-load-older button").evaluate("button => button.click()")  # no actionability scroll
            page.wait_for_function("""n => window.__reads.length > n
                && !document.querySelector('.chat-load-older button').disabled""", arg=reads)
            page.evaluate(_WAIT_FRAMES, 36)  # Markdown, observers and the 30-frame changed-row sleep tail
            layouts.append(_layout_count(cdp) - before)
            rows.append(page.locator("#chat-messages > *").count())
            assert page.evaluate("window.__reads.length") == reads + 1, "one older page per press"
            assert page.evaluate(_PASSAGE_KEPT), "the passage being read stays in place"
        assert not errors, errors
        assert len(set(rows[-3:])) == 1, ("the page cap releases older pages", rows)
        assert page.locator(".project-answer.is-folded").count() > 0
        assert page.locator(".chat-quote-text").count() > 0
        assert page.locator("code.hljs").count() > 0
        return layouts
    finally:
        context.close()


def test_history_page_layout_count_is_bounded_by_batches(direct_server_with_data):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        try:
            url = direct_server_with_data["url"]
            for kind in ("mixed", "shared"):
                small, large = (_layouts_per_press(browser, url, rows, kind) for rows in (24, 96))
                facts = (browser.version, kind, small, large)
                assert max(small + large) <= 24, facts
                assert all(big <= little + 4 for little, big in zip(small, large)), facts
        finally:
            browser.close()


# --- The read-only archive while Main's history refuses for a lost Project registry (#3294) ----------------------
# The server is already running when this world is staged: it is the old zero-byte commit witness with no registry
# and no lock (tests._room_archive_world), never a modern registry, so no exact copy exists for storage to restore.
_RECORD_FETCHES = """() => {
    const fetch = window.fetch.bind(window);
    window.__allFetches = [];
    window.fetch = (input, init) => {
        const url = new URL(typeof input === 'string' ? input : input.url, location.href);
        window.__allFetches.push({method: (init?.method || 'GET').toUpperCase(), path: url.pathname, query: url.search});
        return fetch(input, init);
    };
}"""
_ARCHIVE_MAIN = ["Can you summarize yesterday's meeting notes?", "Let's make the website relaunch its own project.",
                 "Moved to Website relaunch", "Website relaunch: the staging link is ready.", "Quarterly report · Done"]
_ARCHIVE_ROOM = ["Let's make the website relaunch its own project.", "I'll start by auditing the current pages.",
                 "Please keep the old URLs working.", "Done: redirects are mapped for all 42 old URLs.",
                 "Website relaunch: the staging link is ready."]


def _lost_registry_world(root):
    from ouroboros.contracts.chat_id_policy import project_chat_id
    from tests._room_archive_world import binding, write_bindings

    assert (root / "state" / "projects.json.committed").read_bytes() == b""
    assert not (root / "state" / "projects.json").exists()
    beta, alpha = project_chat_id("beta"), project_chat_id("alpha")
    origin = "Let's make the website relaunch its own project."
    owner, out, host = {"direction": "in", "task_id": ""}, {"direction": "out"}, {"direction": "out", "role": "system"}
    for minute, row in enumerate([
        {**owner, "chat_id": 1, "text": "Can you summarize yesterday's meeting notes?"},
        {**out, "chat_id": 1, "task_id": "direct-1", "text": "Here is the summary of yesterday's meeting."},
        {**owner, "chat_id": 1, "text": origin, "client_message_id": "cm-beta"},
        {**host, "chat_id": 1, "task_id": "beta-task", "type": "project_handoff", "system_type": "project_handoff",
         "project_id": "beta", "project_name": "Website relaunch", "text": "Website relaunch"},
        {**out, "chat_id": 1, "task_id": "beta-task", "text": "I'll start by auditing the current pages."},
        {**owner, "chat_id": beta, "text": "Please keep the old URLs working."},
        {**out, "chat_id": beta, "task_id": "beta-task", "text": "Done: redirects are mapped for all 42 old URLs."},
        {**out, "chat_id": 1, "task_id": "beta-task", "type": "main_notice",
         "text": "Website relaunch: the staging link is ready."},
        {**host, "chat_id": 1, "task_id": "alpha-task", "type": "project_completion_summary",
         "system_type": "project_completion_summary", "project_id": "alpha", "project_name": "Quarterly report",
         "text": "**Quarterly report** · Done"},
        {**owner, "chat_id": alpha, "text": "Add the revenue chart to page 3."},
        {**out, "chat_id": alpha, "task_id": "alpha-task", "text": "The chart is on page 3 now."},
    ]):
        dialogue_store.append(root, "chat", {**row, "ts": f"2026-11-17T09:{minute:02d}:00Z"})
    write_bindings(root, [binding("beta-task", "beta", origin=origin, origin_id="cm-beta", origin_ts="2026-11-17T09:02:00Z")])


def _archive_texts(page):
    return page.locator(".room-archive .room-archive-text").all_inner_texts()


@pytest.mark.parametrize("direct_server_with_data", [lost_registry], indirect=True, ids=["legacy"])
@pytest.mark.parametrize(
    "engine,width,height,theme",
    [("chromium", 1280, 850, "dark"), ("webkit", 1280, 850, "dark"), ("webkit", 390, 844, "light")],
    ids=["chromium-1280-dark", "webkit-1280-dark", "webkit-390-light"],
)
def test_main_offers_a_read_only_archive_of_what_evidence_places(direct_server_with_data, tmp_path, engine, width, height,
                                                                  theme):
    """Main says the project list cannot be read and offers `Read saved messages` beside Retry; the reader shows
    Main's placed rows and a recognized room's, as plain words with no row control, and asks the server for nothing
    but archive pages (no read credit, no write)."""
    from playwright.sync_api import sync_playwright

    root, url = direct_server_with_data["data_dir"], direct_server_with_data["url"]
    _lost_registry_world(root)
    tag = f"{engine}-{width}-{theme}"
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": width, "height": height}, has_touch=width < 500)
            page.add_init_script(f"localStorage.setItem('ouroboros.theme', '{theme}')")
            page.add_init_script(f"({_RECORD_FETCHES})()")
            _open(page, url)
            # A state of the place: said at the feed's own edge, beside Retry and the door.
            page.wait_for_function(f"() => document.querySelector('{MAIN} .chat-load-older-note')?.textContent.includes('project list')")
            note = page.locator(f"{MAIN} .chat-load-older-note").first.inner_text()
            assert "The project list can’t be read, so Main’s saved history isn’t shown." in note
            door = page.locator(f"{MAIN} .chat-archive-door")
            assert door.is_visible() and door.inner_text() == "Read saved messages"
            assert page.locator(f"{MAIN} .chat-load-older-btn").first.inner_text() == "Retry loading messages"
            _screenshot(page, tmp_path, f"archive-door-{tag}")

            before = page.evaluate("() => window.__allFetches.length")
            page.locator(MAIN).focus()
            door.click()
            reader = page.locator("dialog.room-archive")
            reader.wait_for(state="visible")
            page.wait_for_function("() => document.querySelectorAll('.room-archive .room-archive-row').length >= 5")
            assert _archive_texts(page) == _ARCHIVE_MAIN
            assert reader.locator(".document-reader-meta").inner_text() == "Read-only · Main"
            assert reader.locator(".room-archive-feed button, .room-archive-feed a, .room-archive-feed textarea").count() == 0
            rooms = reader.locator("[data-archive-room]").all_inner_texts()
            assert rooms[0] == "Main" and set(rooms[1:]) == {"Website relaunch", "Quarterly report"}
            _screenshot(page, tmp_path, f"archive-main-{tag}")

            pressed = "() => document.querySelector('.room-archive [data-archive-room][aria-pressed=\"true\"]')?.textContent"
            relaunch = reader.get_by_role("button", name="Website relaunch")
            relaunch.focus()
            relaunch.press("Enter")
            page.wait_for_function(f"() => ({pressed})() === 'Website relaunch' && document.querySelectorAll("
                                   "'.room-archive .room-archive-row').length >= 5")
            assert _archive_texts(page) == _ARCHIVE_ROOM
            assert reader.locator(".document-reader-meta").inner_text() == "Read-only · Website relaunch"
            assert relaunch.evaluate("node => document.activeElement === node"), "the room picker keeps keyboard focus"
            _screenshot(page, tmp_path, f"archive-room-{tag}")

            reader.locator("[data-archive-room]", has_text="Quarterly report").click()
            page.wait_for_function(f"() => ({pressed})() === 'Quarterly report' && [...document.querySelectorAll("
                                   "'.room-archive .room-archive-text')].map(node => node.textContent).join('|') === "
                                   "'Add the revenue chart to page 3.'")
            asked = page.evaluate("n => window.__allFetches.slice(n)", before)
            archive = [request for request in asked if request["path"] == "/api/chat/archive"]
            assert len(archive) == 3 and all(request["method"] == "GET" for request in archive)
            writes = [request for request in asked if request["method"] != "GET"]
            assert not writes, f"the archive writes and acknowledges nothing: {writes}"

            page.keyboard.press("Escape")
            reader.wait_for(state="detached")
            focused = "node => document.activeElement === node"
            assert door.evaluate(focused), "Escape returns to the visible button after a pointer opening"
            page.keyboard.press("Enter")
            reader.wait_for(state="visible")
            assert reader.locator(".room-archive-body").evaluate(
                "node => document.activeElement === node && getComputedStyle(node).outlineStyle === 'solid'"
            ), "the keyboard reader opens with a visible focus ring"
            reader.get_by_role("button", name="Close", exact=True).click()
            reader.wait_for(state="detached")
            assert door.evaluate(focused), "Close returns to the same button after a keyboard opening"
            state = root / "state"
            assert not (state / "projects.json").exists() and (state / "projects.json.committed").read_bytes() == b"", \
                "the loss stays the old one: no registry was started by reading"
        finally:
            browser.close()


def test_main_shows_the_restored_list_after_a_cold_start(direct_server_with_data, tmp_path):
    """The server that saved the latest copy recovers the same fileless room. Main shows the fact
    in its ordinary history; the archive is not offered and project speech stays in its own room."""
    from playwright.sync_api import sync_playwright

    server = direct_server_with_data
    root, url = server["data_dir"], server["url"]
    with sync_playwright() as pw:
        browser = pw.webkit.launch(headless=True)
        try:
            page = browser.new_page(viewport={"width": 1100, "height": 750})
            _open(page, url)
            saved = page.request.post(url + "/api/projects", data={"id": "sketches", "name": "Sketches", "no_folder": True})
            assert saved.ok, saved.text()
            first = saved.json()["project"]
            assert first["no_folder"] and first["routing_incarnation"]
            page.close()
            server["stop_server"]()
            _append(root, "chat", [_human(1, text="Today's notebook"), _human(2, first["chat_id"], text="Blue pencil sketch")])
            registry = root / "state" / "projects.json"
            held = tmp_path / "original-registry"
            registry.rename(held)  # preserve the complete original, outside the disposable installation
            server["start_server"]()
            page = browser.new_page(viewport={"width": 1100, "height": 750})
            _open(page, url)
            page.get_by_text("Project list restored from its saved copy.", exact=False).first.wait_for()
            assert registry.read_bytes() == held.read_bytes()
            assert "Today's notebook" in page.locator(MAIN).inner_text()
            assert "Blue pencil sketch" not in page.locator(MAIN).inner_text()
            assert not page.locator(f"{MAIN} .chat-archive-door").is_visible()
            project = page.request.get(url + "/api/projects?id=sketches").json()["projects"][0]
            assert project["chat_id"] == first["chat_id"]
            messages = page.request.get(f"{url}/api/chat/history?chat_id={first['chat_id']}").json()["messages"]
            assert "Blue pencil sketch" in [row.get("text") for row in messages]
            _screenshot(page, tmp_path, "exact-list-restored-webkit")
        finally:
            browser.close()


_GATE_WORK = "gate-5228-work"
_GATE_TICK, _GATE_BACK = "2026-11-15T10:03:00+00:00", "2026-11-15T10:02:00+00:00"


def _gate_note(again, reason, door, at):
    return {"count": 1, "again": again, "seen": ["weather"],
            "latest": {"skill": "weather", "reason": reason, "door": door, "task_id": _GATE_WORK, "at": at}}


_GATE_OUTCOME = {"count": 1, "latest": {"reason": "critical_findings", "task_id": _GATE_WORK, "text": "finding",
                                        "at": _GATE_TICK}}
_GATE_NOTE = _gate_note(0, "review_problems", "after_review", _GATE_TICK)
_GATE_DOOR = _gate_note(1, "review_problems", "turned_on", _GATE_TICK)
_GATE_NEWEST = {**_GATE_OUTCOME, "skills": _gate_note(2, "no_review_verdict", "turned_on", _GATE_BACK)}
_GATE_FAILED = "Review: FAIL or no verdict 1× (latest: critical findings) · "
_GATE_FIRST = 'Review: skill "weather" left on over review problems'
_GATE_BOTH = _GATE_FAILED + 'skill "weather" left on over review problems'
_GATE_NONE = _GATE_FAILED + 'skill "weather" left on with no review verdict'
_GATE_AFTER = 'Skill "weather" was left on although its review found problems.'
_GATE_TURNED = 'Ouroboros turned on skill "weather" although its review found problems.'
_GATE_UNREVIEWED = 'Ouroboros turned on skill "weather" although no review passed its current files.'
# (the read, the fact it carries, the card's line after it, the end of its Details item after it)
_GATE_STEPS = [
    ("the first note", {"skills": _GATE_NOTE}, _GATE_FIRST, _GATE_AFTER),
    ("an outcome in the same tick", {**_GATE_OUTCOME, "skills": _GATE_NOTE}, _GATE_BOTH, _GATE_AFTER),
    ("only the door, same tick", {**_GATE_OUTCOME, "skills": _GATE_DOOR}, _GATE_BOTH, _GATE_TURNED),
    ("only the reason, clock stepped back", _GATE_NEWEST, _GATE_NONE, _GATE_UNREVIEWED),
    ("the same read twice", _GATE_NEWEST, _GATE_NONE, _GATE_UNREVIEWED),
    ("an older read arriving late", {**_GATE_OUTCOME, "skills": _GATE_DOOR}, _GATE_NONE, _GATE_UNREVIEWED),
]
_GATE_SEEN = """key => {
    const card = document.querySelector(`#chat-messages .chat-live-card[data-task-id="${key.work}"]`);
    const meta = card?.querySelector('[data-live-meta]');
    const items = card ? [...card.querySelectorAll(`[data-live-timeline] [data-live-line-key="${key.line}"]`)] : [];
    window.__gateMeta ||= meta;
    if (items.length) window.__gateItem ||= items[0];
    return {meta: meta?.innerText || '', item: items[0]?.innerText || '', items: items.length,
            sameMeta: meta === window.__gateMeta, sameItem: !items.length || items[0] === window.__gateItem,
            rows: document.querySelectorAll('#chat-messages > .chat-bubble:not(.typing-bubble)').length};
}"""


@pytest.mark.parametrize("engine,theme", [("webkit", "light"), ("chromium", "dark")])
def test_a_skill_left_on_again_redraws_the_open_card_by_its_counts(direct_server_with_data, tmp_path, engine, theme):
    """#5228: a skill left on again redraws an open work card's line and Details item in a real browser.

    One real SPA page shows a running work's card in Main and receives the work's fact in an order a coarse clock
    and a late read can give: one tick for every write, then a clock stepped back, the same fact twice and an older
    fact after a newer one. Each arrives as the live event an outcome count sends. A skill's part travels only with a
    later outcome's event or the card's next history or detail read, and the page hands those to the same consumer
    (``noteTaskDetails``): this test drives that consumer, not a read. The history endpoint's own read of the fact is
    ``test_review_overrides.py::test_a_page_load_shows_a_works_field_from_the_history_endpoint``. Fixture words and
    times are synthetic; no owner runtime or model is used. ``web/tests/review_gate_card.test.js`` owns the ordering
    rule; this checks that the served page redraws the same nodes by it in each engine."""
    from playwright.sync_api import sync_playwright
    from ouroboros.task_results import write_task_result
    from tests.ui_console_errors import PageErrors

    server = direct_server_with_data
    write_task_result(server["data_dir"], _GATE_WORK, "running", chat_id=1, root_task_id=_GATE_WORK,
                      delegation_role="root")
    evidence = producer_evidence_dir(tmp_path / "review-gate", "review-gate")
    facts = {"candidate_identity": server["candidate_identity"], "steps": []}
    key = {"work": _GATE_WORK, "line": f"review-gate-{_GATE_WORK}"}
    with sync_playwright() as pw:
        browser = getattr(pw, engine).launch(headless=True)
        page = browser.new_page(viewport={"width": 1100, "height": 750}, device_scale_factor=2,
                                color_scheme=theme, reduced_motion="reduce", timezone_id="UTC")
        errors = PageErrors(page, engine)
        facts["browser"] = {"engine": engine, "version": browser.version, "theme": theme, "viewport": "1100x750"}
        try:
            _open(page, server["url"])
            served = page.request.get(server["url"] + "/static/modules/review_gate_card.js")
            assert served.ok and served.body() == (server["repo_dir"] / "web/modules/review_gate_card.js").read_bytes()
            facts["served_review_gate_card_sha256"] = hashlib.sha256(served.body()).hexdigest()
            _emit_ws_frame(page, {"type": "log", "chat_id": 1, "data": {
                "type": "tool_call_started", "task_id": _GATE_WORK, "chat_id": 1, "ts": "2026-11-15T10:00:00Z",
                "tool": "read_file", "invocation_id": f"{_GATE_WORK}-read", "tool_call_id": "call_5228",
                "args": {"path": "skills/weather/SKILL.md"}}})
            card = page.locator(f'{MAIN} .chat-live-card[data-task-id="{_GATE_WORK}"]')
            card.wait_for(state="visible")
            card.evaluate("el => el.scrollIntoView({block: 'center'})")  # clear of the floating header and composer
            if card.get_attribute("data-expanded") != "1":
                card.locator(":scope > [data-live-summary-button] [data-live-disclosure]").click()
            facts["opened"] = page.evaluate(_GATE_SEEN, key)  # the open card before any read of the fact: frame 0
            card.screenshot(path=str(evidence / f"{engine}-{theme}-0.png"), animations="disabled")
            assert facts["opened"]["items"] == 0, "no review item before the first read"
            rows = facts["opened"]["rows"]
            for number, (name, fact, line, item) in enumerate(_GATE_STEPS, 1):
                _emit_ws_frame(page, {"type": "log", "chat_id": 1, "data": {
                    "type": "review_advisory_override", "task_id": _GATE_WORK, "work_task_id": _GATE_WORK,
                    "chat_id": 1, "ts": f"2026-11-15T10:1{number}:00Z", "review_overrides": fact}})
                page.evaluate(_FRAMES)
                seen = {"step": name, **page.evaluate(_GATE_SEEN, key)}
                facts["steps"].append(seen)
                card.screenshot(path=str(evidence / f"{engine}-{theme}-{number}.png"), animations="disabled")
                assert line in seen["meta"], seen
                assert seen["item"].rstrip().endswith(item), seen
                assert seen["items"] == 1 and seen["sameMeta"] and seen["sameItem"], "redrawn in place, never added"
                assert seen["rows"] == rows, "a read of the fact never adds a row to the feed"
            page.screenshot(path=str(evidence / f"{engine}-{theme}-page.png"), animations="disabled")
            assert not errors.unexpected(), errors
        finally:  # the test's own verdict: WebKit's own-origin fetch artifact (#1468) only counted, never shown
            facts["page_errors"] = errors.unexpected()
            facts["page_errors_set_aside"] = len(errors) - len(facts["page_errors"])
            (evidence / f"{engine}-{theme}.json").write_text(json.dumps(facts, indent=2), encoding="utf-8")
            browser.close()
