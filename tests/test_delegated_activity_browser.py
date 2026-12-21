"""Qualify #1350 in the served SPA without a model call.

A root and a child task each observe a delegated run through the real reader
(``delegate_activity.stream_observations`` over the engine's event stream, served by a fixture
daemon), the real progress transport (``agent._emit_progress`` →
``events_chat_delivery`` → ``message_bus``) and the real history endpoint. The page receives
the live frames over its WebSocket, then reconnects and reloads; every retained original is
downloaded through the real task-file route. Screenshots and the raw frames, history and
DOM snapshots go to ``OUROBOROS_UI_EVIDENCE_DIR`` when it is set.
"""
from __future__ import annotations

import hashlib
import json
import os
import queue
import re
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import delegate_activity
from ouroboros.agent import OuroborosAgent
from ouroboros.subagent_messages import subagent_message_meta
from ouroboros.task_results import write_task_result
from supervisor import events_chat_delivery, message_bus
from tests.test_delegated_activity import Daemon, _gateway, _harness, _run_event
from tests.test_reconnect_feed_browser import HISTORY_LANDED
from tests._room_browser_shared import history_client
from tests._task_map_shared import pick_on_map
from tests.test_subscription_setup_browser import (
    PREVIEW_SCOPE, PROFILE_FRAME, capture, capture_window_themes, subscription_ui as subscription_ui,
)
from tests.test_task_file_serving import _client

pytestmark = [pytest.mark.ui_browser]
ROOT, KID = "root1350q", "kid1350q"
LINEAGE = {"delegation_role": "subagent", "root_task_id": ROOT, "parent_task_id": ROOT, "subagent_role": "UI reviewer",
           "model": "coordinator-model", "executor_route": "claude"}
LONG = "I traced the card renderer end to end: " + "the executor's sentence stays whole in its source. " * 150
# What a reader sees (layout text), and what each row holds (for live/reconnect/reload equality).
VISIBLE, SNAPSHOT = ("""ids => ids.map(id => Array.from(document.querySelectorAll(`#chat-live-timeline-${id} > .chat-live-line`))
    .filter(line => !line.hidden).map(line => line.%s.replace(/\\s+/g, ' ').trim()))""" % key for key in ("innerText", "textContent"))
EXPAND = """ids => { for (const id of ids) {
    const card = document.querySelector(`.chat-live-card[data-task-id="${id}"]`);
    if (card && card.dataset.expanded !== '1') card.querySelector('[data-live-disclosure]').click();
} }"""


@pytest.fixture(params=["chromium", "webkit"])
def engine_ui(request, monkeypatch):
    """``subscription_ui`` in each engine the UI lane must prove; evidence per engine."""
    monkeypatch.setenv("OUROBOROS_UI_BROWSER_ENGINE", request.param)
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        monkeypatch.setenv("OUROBOROS_UI_EVIDENCE_DIR", str(Path(root) / request.param))
    return request.getfixturevalue("subscription_ui")


def _evidence(name, value):
    root = os.environ.get("OUROBOROS_UI_EVIDENCE_DIR")
    if root:
        Path(root).mkdir(parents=True, exist_ok=True)
        (Path(root) / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


class Producer:
    """The worker and supervisor halves of the live progress path, in process."""

    def __init__(self, data, monkeypatch):
        self.data, self.live = data, []
        bridge = message_bus.LocalChatBridge()
        bridge._broadcast_fn = self.live.append
        monkeypatch.setattr(message_bus, "DATA_DIR", data)
        monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
        monkeypatch.setattr(message_bus, "_BRIDGE", bridge)
        monkeypatch.setattr(message_bus, "publish_event", lambda *_: None)
        monkeypatch.setattr(events_chat_delivery, "_bound_project_chat_id", lambda *_: 0)
        kid = {"id": KID, "_attempt": 0, **LINEAGE}
        self.delivery = SimpleNamespace(DRIVE_ROOT=data, RUNNING={ROOT: {"task": {"id": ROOT, "_attempt": 0}},
                                                                  KID: {"task": kid}},
                                        send_with_budget=message_bus.send_with_budget,
                                        append_jsonl=lambda *_: pytest.fail("delivery raised"))
        write_task_result(data, ROOT, "running")
        write_task_result(data, KID, "running", **LINEAGE)

    def worker(self, task_id, lineage):
        events = queue.Queue()
        ctx = SimpleNamespace(task_id=task_id, task_attempt=0, drive_root=self.data, task_metadata={})
        agent = SimpleNamespace(
            _last_progress_ts=None, _event_queue=events, _current_chat_id=1, _current_task_id=task_id,
            tools=SimpleNamespace(_ctx=ctx),
            _subagent_progress_meta=lambda event: subagent_message_meta(lineage, task_id=task_id, event=event)
            if lineage else {})
        ctx.emit_progress_fn = partial(OuroborosAgent._emit_progress, agent)
        return ctx, events

    def _deliver(self, events):
        before = len(self.live)
        while not events.empty():
            frame = events.get_nowait()
            if frame["type"] == "send_message":
                events_chat_delivery._handle_send_message(frame, self.delivery)
        return self.live[before:]

    def say(self, worker, text):
        ctx, events = worker
        ctx.emit_progress_fn(text, narration=True)
        return self._deliver(events)

    def observe(self, worker, gateway, run_id, through, *, after, drain=None):
        """Publish one read through the current stream producer. An explicit legacy fence also exercises
        rendering of saved pre-feed records: their final gaps must remain readable in live/replayed views."""
        from ouroboros.gateways.claudexor_run_events import read_run_events

        ctx, _events = worker
        after = delegate_activity.shown_cursor(ctx, ctx.task_id, run_id, after)
        read = read_run_events(gateway, run_id, after_seq=after, through_seq=None, timeout_sec=2)
        problem = read.problem
        reason = f"stream_error:{problem['code']}" if problem else "read_bound:time"
        gaps = [{"after_seq": read.through_seq, "through_seq": through, "reason": reason,
                 **({"retryable": problem["retryable"]} if problem else {}),
                 **({"final": True} if drain is not None else {})}] if read.through_seq < through else []
        return self.publish(worker, delegate_activity.stream_observations(
            ctx, run_id, read, after=after, through=through, gaps=gaps))

    def publish(self, worker, observations):
        ctx, events = worker
        for activity, commit in observations:
            ctx.emit_progress_fn(delegate_activity.progress_text(activity), delegated_activity=activity)
            commit()
        return self._deliver(events)

    def lifecycle(self, text, event):
        before = len(self.live)
        message_bus.send_with_budget(1, text, is_progress=True, task_id=ROOT,
                                     progress_meta=subagent_message_meta(LINEAGE, task_id=KID, event=event))
        return self.live[before:]


def _journals():
    child = Daemon.for_run("run-kid", [
        [_harness(1, "tool_call", tool={"name": "Read", "target": "web/modules/chat.js"}),
         _harness(2, "tool_result", tool={"name": "Read", "status": "ok"}),
         _harness(3, "message", text=LONG),
         _harness(4, "thinking", text="Maybe the key lives in the card renderer, not in the transport."),
         _harness(5, "tool_call", tool={"name": "Bash", "target": "node --test web/tests"}),
         _harness(6, "tool_result", tool={"name": "Bash", "status": "error", "error_summary": "exit 1: 2 failed"})],
        [_harness(seq, "tool_call", tool={"name": "Grep", "target": "delegated_activity"}) for seq in (7, 8, 9)],
        [_harness(10, "tool_call", tool={"name": "Read"}), _harness(11, "tool_result", tool={"name": "Read", "status": "ok"}),
         _harness(12, "tool_call", tool={"name": "Bash"})],
        [_harness(13, "message", text="Reading the consumer."), _harness(14, "message", text="Reading the consumer."),
         _harness(15, "message", text="😀", delta=True)],
        [_harness(16, "message", text="All checks", delta=True), _harness(17, "message", text=" pass.", delta=True),
         _harness(18, "message", text="Summary: the card leads with the executor. " + "detail " * 400),
         _run_event(19, "run.completed")],
    ])
    root = Daemon.for_run("run-root", [[_harness(1, "message", text="Delegated the UI check; watching it."),
                                      _run_event(2, "reviewer.failed", error="Reviewer setup failed: model unavailable"),
                                      _harness(3, "tool_call", tool={"name": "Read"})]])
    return child, root


def test_delegated_rows_live_reconnect_reload_root_child_source_and_final_gap(engine_ui, tmp_path, monkeypatch):
    import ouroboros.gateways.claudexor_run_events as run_events

    ui = engine_ui
    page = ui["page"]
    data = tmp_path / "data"
    producer = Producer(data, monkeypatch)
    history = history_client(data, PREVIEW_SCOPE)
    ui["backend"]["task_gateway"] = _client(data)
    served, sockets = [], []

    def history_route(route):
        url = route.request.url
        response = history.get(url[url.index("/api/chat/history"):])
        served.append(response.json())
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    def task_route(route):
        # Past the page's API mock to the served origin, whose HTTP handler answers from
        # the real task-file route (``subscription_ui`` ``task_gateway``).
        route.continue_()

    def socket_route(ws):
        sockets.append(ws)
        ws.send(PROFILE_FRAME)  # the serving socket proves the document's profile first (gateway/ws.py)
        ws.send(json.dumps({"type": "heartbeat"}))

    def state_route(route):
        # The served build is named as the real endpoint names it (``gateway/state.py``), so a
        # reconnect keeps this page and must adopt its live rows. A state without ``sha``
        # makes the client reload the window instead, which is the reload case below.
        route.fulfill(content_type="application/json", body=json.dumps(
            {"supervisor_ready": True, "active_chat_activities": [], "projects": [], "sha": "cand1350"}))

    page.route("**/api/state", state_route)
    page.route("**/api/chat/history*", history_route)
    page.route("**/api/tasks/**", task_route)
    page.route_web_socket("**/ws", socket_route)
    page.goto(ui["url"])
    page.wait_for_selector("#chat-input")

    frames = []

    def push(payloads):
        for payload in payloads:
            frames.append(payload)
            sockets[-1].send(json.dumps(payload))

    child_daemon, root_daemon = _journals()
    child_gateway, root_gateway = _gateway(child_daemon), _gateway(root_daemon)
    root_worker, kid_worker = producer.worker(ROOT, None), producer.worker(KID, LINEAGE)
    push(producer.say(root_worker, "Coordinating the UI check."))
    push(producer.lifecycle("Child queued", "scheduled"))
    push(producer.say(kid_worker, "Watching the delegated run."))
    cursor = 0
    for step, through in enumerate((6, 9, 12, 15), start=1):
        child_daemon.revealed = step
        push(producer.observe(kid_worker, child_gateway, "run-kid", through, after=cursor))
        cursor = through
    root_daemon.revealed = 1
    push(producer.observe(root_worker, root_gateway, "run-root", 3, after=0))
    # A restarted reader resumes at the last retained range. This fixture retains a pre-feed
    # final gap after the byte bound, verifying old records still render and replay.
    delegate_activity.reset_process_memo()
    child_daemon.revealed = 5
    real_read = run_events.read_run_events

    def bounded_read(*args, **kwargs):
        read = real_read(*args, **{**kwargs, "max_bytes": 1800})
        return read

    with monkeypatch.context() as bounded:
        bounded.setattr(run_events, "read_run_events", bounded_read)
        push(producer.observe(kid_worker, child_gateway, "run-kid", 19, after=19, drain=1))

    root_card = page.locator(f'#chat-messages .chat-live-card[data-task-id="{ROOT}"]').first
    root_card.wait_for()
    root_card.locator("[data-live-disclosure]").first.click()
    kid_card = page.locator(f'.chat-live-card[data-task-id="{KID}"]').first
    kid_card.wait_for(state="attached")
    pick_on_map(page, KID)  # the helper is read under its root's map once the reader picks it there
    kid_card.wait_for()
    kid_card.locator("[data-live-disclosure]").first.click()
    page.wait_for_function(f"() => document.querySelector('#chat-live-timeline-{KID} .chat-delegated-final')")

    texts = page.evaluate(VISIBLE, [ROOT, KID])
    root_rows, child_rows = texts
    assert any("Watching the delegated run." in row for row in child_rows), "the child's own narration keeps its row"
    executor = [row for row in child_rows if "run-kid" in row]
    assert len(executor) == 4, child_rows
    first, stretch, repeated, final = executor
    assert "I traced the card renderer end to end" in first and "Thinking" in first
    assert "Maybe the key lives" not in first, "thinking stays behind its labelled disclosure"
    assert kid_card.locator(".chat-delegated-problem").first.inner_text() == \
        "Problem: claude · a01 · Bash: exit 1: 2 failed"
    assert "technical activity" in stretch and "6 technical events since seq 7" in stretch, \
        "two silent observations read as one row"
    assert re.search(r"\bGrep\s*×\s*3\b", stretch), stretch
    assert repeated.count("Reading the consumer.") == 2, "equal words at distinct seqs are two utterances"
    assert repeated.count("😀") == 1 and "😀" not in final and "\ude00" not in final, \
        "overlap after an astral fragment uses the producer's code point offset"
    assert "All checks pass." in final and "Reading the consumer." not in final, "the re-read shows only new seqs"
    assert "Not shown: seq 18–19 (read_bound:time)" in final, final
    assert "Bash · tool_result" not in " ".join(child_rows), "the flattened label text is not what the row shows"
    assert any("Reviewer setup failed: model unavailable" in row for row in root_rows)
    assert kid_card.locator("[data-live-title]").first.inner_text() == "UI reviewer"
    assert kid_card.locator("[data-live-activity]").first.inner_text() == "Watching the delegated run."
    assert root_card.get_attribute("data-finished") != "1" and kid_card.get_attribute("data-finished") != "1", \
        "a failed step or reviewer is a warning row, not a finished or failed task"
    capture(page, "1350-live-child-and-root")
    thinking = kid_card.locator("details.chat-delegated-thinking > summary").first
    assert thinking.inner_text() == "Thinking"
    thinking.click()
    assert "Maybe the key lives in the card renderer" in kid_card.locator(".chat-delegated-thought").first.inner_text()
    capture(page, "1350-live-thinking-open")
    with page.expect_download() as download:
        kid_card.locator("a.chat-delegated-source", has_text="open the full source").first.click()
    body = Path(download.value.path()).read_bytes()
    assert download.value.failure() is None
    lines = [json.loads(line) for line in body.decode().splitlines()]
    assert [line["seq"] for line in lines] == [1, 2, 3, 4, 5, 6] and lines[2]["payload"]["text"] == LONG
    assert hashlib.sha256(body).hexdigest() in download.value.suggested_filename
    capture(page, "1350-live-final-gap")
    live_snapshot = page.evaluate(SNAPSHOT, [ROOT, KID])
    stretch_row = page.locator(f"#chat-live-timeline-{KID} > .chat-live-line", has_text="technical activity").first
    stretch_row.locator("[data-live-line-toggle]").click()
    assert stretch_row.locator(".chat-delegated-seq").all_text_contents() == [f"#{seq}" for seq in range(7, 13)]
    details = stretch_row.locator(".chat-delegated-events li").all_inner_texts()
    assert re.search(r"\bGrep\b.*\bdelegated_activity\b", details[0]), details
    assert re.search(r"\bBash\b", details[-1]), details
    links = stretch_row.locator(".chat-delegated-sources a.chat-delegated-source").all()
    assert len(links) == 2, "each folded observation's source is one click away"
    for link, first_seq in zip(links, (7, 10)):
        label = link.inner_text()
        with page.expect_download() as original_download:
            link.click()
        raw = Path(original_download.value.path()).read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        assert [(row["run_id"], row["seq"]) for row in rows] == [
            ("run-kid", seq) for seq in range(first_seq, first_seq + 3)]
        assert re.search(rf"\bseq\s+{first_seq}\s*[-–—]\s*{first_seq + 2}\b", label), label
        assert re.search(rf"\b{len(rows)}\s+events?\b", label), label
        assert re.search(rf"\b{len(raw)}\s+bytes?\b", label), label
    stretch_row.scroll_into_view_if_needed()
    capture(page, "1350-live-stretch-expanded")
    stretch_row.locator("[data-live-line-toggle]").click()

    # A later read of the ended run catches the tail up: no new run, only the journal read.
    push(producer.observe(kid_worker, child_gateway, "run-kid", 19, after=19, drain=30))
    page.wait_for_function(f"() => !document.querySelector('#chat-live-timeline-{KID} .chat-delegated-final')")

    # Restore both sides of an already delivered middle fragment from one retained original.
    from playwright.sync_api import expect
    from supervisor.event_observation import minus_spans
    from tests.test_delegated_activity_speech import K1, _stream

    run = "run-backfill"
    words = ["I ", "would", " not", " merge."]
    daemon = Daemon.for_run(run, [_stream(1, words, K1, complete=False)])
    daemon.revealed = 1
    gateway = _gateway(daemon)
    read_mid = real_read(gateway, run, after_seq=2, through_seq=3, timeout_sec=2)
    ctx = kid_worker[0]
    push(producer.publish(kid_worker, delegate_activity.stream_observations(ctx, run, read_mid, after=2)))
    backfill = kid_card.locator(f'.chat-live-line[data-run-id="{run}"]:visible')
    expect(backfill.locator(".chat-delegated-message")).to_have_text([words[2]])
    original = real_read(gateway, run, after_seq=0, through_seq=4, timeout_sec=2)
    ref = delegate_activity._persist(ctx, KID, run, original.events)
    assert ref
    push(producer.publish(kid_worker, delegate_activity.retained_observations(
        ctx, run, lambda _task, spans: minus_spans(spans, [(3, 3)]))))
    expect(backfill.locator(".chat-delegated-message")).to_have_text(["".join(words)])
    backfill.locator("[data-live-line-toggle]").click()
    links = backfill.locator(".chat-delegated-sources a")
    expect(links).to_have_count(2)
    source = backfill.locator(f'.chat-delegated-sources a[download="{Path(ref["path"]).name}"]')
    with page.expect_download() as recovered:
        source.click()
    assert Path(recovered.value.path()).read_bytes() == "".join(event.data + "\n" for event in original.events).encode()

    backfill.locator("[data-live-line-toggle]").click()
    caught_up = page.evaluate(SNAPSHOT, [ROOT, KID])
    assert any("Summary: the card leads with the executor." in row for row in caught_up[1])
    capture(page, "1350-live-caught-up")

    fetched = len(served)
    page.evaluate("() => { window.__live1350 = true; }")
    page.evaluate(HISTORY_LANDED)
    sockets[-1].close()                               # reconnect: the client refetches history
    for _ in range(100):
        if len(sockets) >= 2 and len(served) > fetched:
            break
        page.wait_for_timeout(100)
    assert len(sockets) >= 2 and len(served) > fetched, (len(sockets), len(served), fetched)
    page.wait_for_function("() => window.historyLanded > 0")  # response received; assert the rebuilt rows below
    assert page.evaluate("() => window.__live1350 === true") and "_ouro_refresh" not in page.url, \
        "the reconnect refetched history into the live page instead of reloading it"
    page.wait_for_timeout(500)
    assert page.locator('[data-system-type="reconnect"]').count() == 0, "a reconnect adds no row"
    page.evaluate(EXPAND, [ROOT, KID])
    page.wait_for_function(f"() => document.querySelectorAll('#chat-live-timeline-{KID} > .chat-live-line').length > 3")
    reconnected = page.evaluate(SNAPSHOT, [ROOT, KID])
    capture(page, "1350-reconnected")
    assert reconnected == caught_up, "a reconnect adopts the live rows instead of drawing them again"

    ui["errors"].watch(page)  # the reload may cut off the page's own reads (tests/ui_console_errors.py)
    page.reload()
    page.locator(f'#chat-messages .chat-live-card[data-task-id="{ROOT}"]').first.wait_for()
    page.evaluate(EXPAND, [ROOT])
    page.locator(f'.chat-live-card[data-task-id="{KID}"]').first.wait_for(state="attached")
    pick_on_map(page, KID)  # a reloaded page opens with no helper picked
    page.evaluate(EXPAND, [KID])
    page.wait_for_function(f"() => document.querySelectorAll('#chat-live-timeline-{KID} > .chat-live-line').length > 3")
    reloaded = page.evaluate(SNAPSHOT, [ROOT, KID])
    assert [row for row in reloaded[1] if "run-kid" in row] == [row for row in caught_up[1] if "run-kid" in row], \
        "history replay presents the same executor rows as live"
    expect(backfill.locator(".chat-delegated-message")).to_have_text(["".join(words)])
    capture(page, "1350-reload-desktop")
    desktop = page.viewport_size
    page.set_viewport_size({"width": 390, "height": 844})
    capture(page, "1350-reload-mobile")
    with page.expect_download() as replayed:
        page.locator(f'.chat-live-card[data-task-id="{KID}"]').first.locator(
            "a.chat-delegated-source", has_text="open the full source").first.click()
    assert Path(replayed.value.path()).read_bytes() == body, "the replayed row opens the same retained original"
    if os.environ.get("OUROBOROS_UI_EVIDENCE_DIR"):
        single = kid_card.locator('.chat-live-line[data-run-id="run-kid"]', has_text="Reading the consumer.").first
        for kind, row in (("single", single), ("folded", backfill)):
            row.locator("[data-live-line-toggle]").click()
            source_note = row.locator(".chat-delegated-sources")
            for layout, size in (("mobile", {"width": 390, "height": 844}), ("desktop", desktop)):
                page.set_viewport_size(size)
                capture_window_themes(page, f"1350-sources-{kind}-{layout}", source_note)
    _evidence("1350-frames.json", frames)
    _evidence("1350-history-pages.json", served)
    _evidence("1350-dom.json", {"live_with_gap": live_snapshot, "caught_up": caught_up, "reconnected": reconnected,
                                "reloaded": reloaded})
    assert not ui["errors"].unexpected(), ui["errors"].report()


@pytest.mark.parametrize("empty_tail", [False, True])
def test_later_permanent_refusal_updates_earlier_gap_without_losing_words(engine_ui, tmp_path, monkeypatch, empty_tail):
    """The real worker→history→SPA flow renders current journal availability, not an older retry promise."""
    from tests.test_delegated_activity import LoopbackEngine, _refusal

    ui, data = engine_ui, tmp_path / "data"
    page = ui["page"]
    producer = Producer(data, monkeypatch)
    history = history_client(data, PREVIEW_SCOPE)
    sockets = []

    def history_route(route):
        url = route.request.url
        response = history.get(url[url.index("/api/chat/history"):])
        route.fulfill(status=response.status_code, content_type="application/json", body=response.text)

    def socket_route(ws):
        sockets.append(ws)
        ws.send(PROFILE_FRAME)  # the serving socket proves the document's profile first (gateway/ws.py)
        ws.send(json.dumps({"type": "heartbeat"}))

    page.route("**/api/chat/history*", history_route)
    page.route_web_socket("**/ws", socket_route)
    page.goto(ui["url"])
    page.wait_for_selector("#chat-input")
    worker = producer.worker(ROOT, None)
    frames = producer.say(worker, "Checking a delegated result.")
    words = "I read the candidate before the journal was removed."
    if empty_tail:
        words += " Extra detail." * 1000
        monkeypatch.setattr(delegate_activity, "_persist", lambda *_a, **_kw: {})
    engine = LoopbackEngine([_harness(1, "message", text=words)], tail=_refusal("run_event_not_found", True))
    variant = "empty-tail" if empty_tail else "gap"
    with engine.serving() as gateway:
        frames += producer.observe(worker, gateway, "run-1", 1 if empty_tail else 2, after=0)
        for frame in frames:
            sockets[-1].send(json.dumps(frame))
        card = page.locator(f'#chat-messages .chat-live-card[data-task-id="{ROOT}"]').first
        card.wait_for()
        card.locator("[data-live-disclosure]").first.click()
        page.wait_for_function("() => document.querySelector('.chat-delegated-message')?.textContent.includes('I read the candidate')")
        capture(page, f"track07-{variant}-before-permanent-refusal")
        engine.journal, engine.tail = [], _refusal("run_expired_by_retention", False)
        if empty_tail:
            from ouroboros import delegate_progress
            from ouroboros.gateways.claudexor_run_events import read_run_events

            # The body's follow of the run's journal (``delegate_feed.Feed._beat``): the refusal arrives inside the read.
            read = read_run_events(gateway, "run-1", after_seq=1, through_seq=None, timeout_sec=10)
            delegate_progress.emit_stream(worker[0], "run-1", read, after_seq=1)
            updates = producer._deliver(worker[1])
        else:
            updates = producer.observe(worker, gateway, "run-1", 3, after=1, drain=10)
        for frame in updates:
            sockets[-1].send(json.dumps(frame))
        page.wait_for_function("() => document.querySelector('.chat-live-card')?.textContent.includes('can no longer be read')")
    text = card.inner_text()
    assert "I read the candidate before the journal was removed." in text
    assert "next advance" not in text and "tries again" not in text and "reads them" not in text
    for toggle in card.locator("[data-live-line-toggle]").all():
        toggle.click()
    if empty_tail:
        card.locator(".chat-delegated-sources").first.scroll_into_view_if_needed()
    capture(page, f"track07-{variant}-after-permanent-refusal")
    page.reload()
    card = page.locator(f'#chat-messages .chat-live-card[data-task-id="{ROOT}"]').first
    card.wait_for()
    page.evaluate(EXPAND, [ROOT])
    page.wait_for_function("() => document.querySelector('.chat-live-card')?.textContent.includes('can no longer be read')")
    assert "I read the candidate before the journal was removed." in card.inner_text()
    assert "next advance" not in card.inner_text() and "tries again" not in card.inner_text()
    assert "journal holds it whole" not in card.inner_text()
    capture(page, f"track07-{variant}-refusal-after-reload")
    assert not ui["errors"].unexpected(), ui["errors"].report()
