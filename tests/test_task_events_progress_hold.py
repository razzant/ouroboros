"""A following task stream drains an observed progress write before sending its result."""
from __future__ import annotations

import asyncio
import json
import sqlite3
import threading
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

import pytest
from starlette.requests import Request

from ouroboros import cli, dialogue_retry, dialogue_store as ds, platform_layer, store
from ouroboros.gateway import task_events, tasks
from ouroboros.task_results import write_task_result
from supervisor import progress_writer, workers
from supervisor.event_observation import ObservedEventQueue
from tests._shared import write_queue_document


TASK = "task"


def _ts(second):
    return f"2026-01-01T00:00:{second:02d}Z"


def _append(root, source, content, second, **identity):
    row = {"task_id": TASK, "ts": _ts(second), "content": content, **identity}
    if source == "chat":
        row.update(chat_id=0, type="text", role="assistant", text=content)
    ds.append(root, source, row, emit_live=False)


def _complete(root, *, second=15, answer="done"):
    write_task_result(root, TASK, "completed", ts=_ts(second), result=answer)
    write_queue_document(root / "state" / "queue_snapshot.json",
                         {"ts": _ts(second), "pending": [], "running": []})


def _collect(root, method, wait, *, resume=None, on_event=None, frames=None):
    async def receive():
        return {"type": "http.request", "body": json.dumps({"v": 2, "wait": wait, "cursor": resume}).encode()}

    async def consume():
        request = Request({"type": "http", "method": method, "path": "/api/tasks/task/events",
                           "path_params": {"task_id": TASK}, "headers": [],
                           "query_string": f"wait={wait}&cursor={resume or 0}".encode() if method == "GET" else b"",
                           "app": SimpleNamespace(state=SimpleNamespace(drive_root=root))}, receive)
        response = await task_events.api_task_events(request)
        assert response.status_code == 200
        events = []
        async for frame in response.body_iterator:
            if frames is not None:
                frames.append(frame)
            for event in cli._parse_sse_lines(line.encode() for line in frame.splitlines(keepends=True)):
                events.append(event)
                if on_event is not None:
                    on_event(event)
        return events

    return asyncio.run(consume())


def _terminal(event):
    return event["type"] == "task_result" and event["data"]["status"] == "completed"


def _assert_final(events, answer="done"):
    [final] = [event for event in events if _terminal(event)]
    assert events[-1] is final
    assert final["data"]["result"] == answer
    assert "progress_pending" not in final
    assert not any(event["type"] == "error" for event in events)
    ranks = [event["seq"] for event in events if event["type"] in {"progress", "message", "task_result"}]
    assert ranks == sorted(set(ranks))
    return final


def _texts(events, kind):
    return [event["data"]["content"] for event in events if event["type"] == kind]


@pytest.fixture()
def root(tmp_path):
    root = tmp_path / "data"
    (root / "logs").mkdir(parents=True)
    write_task_result(root, TASK, "running", ts=_ts(5), result="working")
    _append(root, "progress", "first-step", 1)
    _append(root, "chat", "first-message", 20)  # the ranked legacy result can precede this suffix
    return root


@pytest.fixture()
def clock(monkeypatch):
    clock = SimpleNamespace(now=1000.0, sleeps=[], after_sleep=None)

    async def sleep(delay):
        clock.sleeps.append(delay)
        assert delay > 0 and len(clock.sleeps) <= 100, "the stream must respect its original wait"
        clock.now += delay
        if clock.after_sleep is not None:
            clock.after_sleep()

    # Drive the stream's clocks only; the real gateway and SQLite use their normal scheduling.
    monkeypatch.setattr(task_events, "time", SimpleNamespace(monotonic=lambda: clock.now, time=lambda: clock.now))
    monkeypatch.setattr(task_events, "asyncio", SimpleNamespace(sleep=sleep, to_thread=asyncio.to_thread))
    return clock


@pytest.fixture()
def slot(monkeypatch):
    slot = SimpleNamespace(root=None, ids={TASK}, commit=None, observed=False)

    def physical_pending_for(root, task_ids):
        matches = slot.root is not None and Path(root).resolve() == slot.root.resolve() and not slot.ids.isdisjoint(task_ids)
        slot.observed |= matches
        return matches

    def release():
        if slot.root is not None:
            slot.commit()
            slot.root = None  # release only after the dialogue write

    slot.release = release
    monkeypatch.setattr(progress_writer, "physical_pending_for", physical_pending_for)
    return slot


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_initial_terminal_waits_for_discovered_child_and_keeps_suffix(root, method, clock, slot, monkeypatch):
    child = root.parent / "child-drive"
    (child / "logs").mkdir(parents=True)
    write_task_result(root, "child", "running", ts=_ts(2), delegation_role="subagent",
                      parent_task_id=TASK, root_task_id=TASK, child_drive_root=str(child))
    _complete(root)
    slot.root, slot.ids = child, {"child"}

    def commit():
        _append(child, "progress", "child-step", 17, task_id="child")
        _append(root, "chat", "following-message", 22)
        _complete(root, answer="updated during the write")

    slot.commit, clock.after_sleep = commit, slot.release
    materializations = []
    load = tasks.load_effective_task_result

    def result(*args, **kwargs):
        if kwargs.get("materialize_artifacts", True):
            materializations.append(slot.root)
        return load(*args, **kwargs)

    monkeypatch.setattr(tasks, "load_effective_task_result", result)
    events = _collect(root, method, 2)

    final = _assert_final(events, "updated during the write")
    assert slot.observed and materializations == [None]
    assert _texts(events, "progress") == ["first-step", "child-step"]
    assert _texts(events, "message") == ["first-message", "following-message"]
    if method == "POST":
        assert final["cursor"]["positions"][str(child)]["progress"] == ds.stream_end(child, "progress")


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_release_during_the_first_read_still_rechecks_both_streams_at_resume(root, method, clock, slot, monkeypatch):
    _complete(root)
    prefix = next(event for event in _collect(root, method, 0) if event["type"] == "progress")
    resume = prefix["seq"] if method == "GET" else prefix["cursor"]
    slot.root = root

    def commit():
        _append(root, "progress", "after-progress-read", 17)
        _append(root, "chat", "after-chat-read", 22)

    slot.commit = commit
    name = "task_rows" if method == "GET" else "probe_rows"
    probe = getattr(ds, name)

    def release_after_chat_read(*args, **kwargs):
        rows = probe(*args, **kwargs)
        source = kwargs["stream"] if method == "GET" else args[1]
        if source == "chat":
            slot.release()
        return rows

    monkeypatch.setattr(ds, name, release_after_chat_read)
    events = _collect(root, method, 2, resume=resume)

    final = _assert_final(events)
    assert slot.root is None and not clock.sleeps  # the commit occurred during the read, not a timer
    assert _texts(events, "progress") == ["after-progress-read"]
    assert _texts(events, "message") == ["first-message", "after-chat-read"]
    if method == "POST":
        positions = final["cursor"]["positions"][str(root)]
        assert all(positions[source] == ds.stream_end(root, source) for source in ("progress", "chat"))


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_follow_delivers_new_running_rows_while_busy_then_drains_a_new_terminal(root, method, clock, slot):
    terminal_written = False

    def commit():
        _append(root, "progress", "last-step", 24)
        _append(root, "chat", "last-message", 26)

    slot.commit = commit
    clock.after_sleep = lambda: slot.release() if terminal_written and slot.observed else None

    def on_event(event):
        nonlocal terminal_written
        if event["type"] == "task_result" and event["data"]["status"] == "running":
            slot.root = root
            _append(root, "progress", "while-running", 21)
        elif event["data"].get("content") == "while-running":
            assert slot.root is root
            terminal_written = True
            slot.observed = False
            _complete(root, second=30)

    events = _collect(root, method, 2, on_event=on_event)

    _assert_final(events)
    assert terminal_written and slot.root is None
    assert _texts(events, "progress") == ["first-step", "while-running", "last-step"]
    assert _texts(events, "message") == ["first-message", "last-message"]


def test_legacy_synthetic_final_rereads_a_commit_before_the_result_refresh(root, clock, slot, monkeypatch):
    probe = ds.task_rows

    def finish_during_follow(*args, **kwargs):
        rows = probe(*args, **kwargs)
        if kwargs["stream"] == "chat":
            slot.release()
        return rows

    def commit():
        _append(root, "progress", "committed-mid-poll", 23)
        _append(root, "chat", "chat-mid-poll", 24)
        _complete(root, second=30)

    def on_event(event):
        if event["data"].get("content") == "first-message":
            slot.root, slot.commit = root, commit
            _append(root, "progress", "poll-delta", 21)

    monkeypatch.setattr(ds, "task_rows", finish_during_follow)
    events = _collect(root, "GET", 2, on_event=on_event)

    _assert_final(events)
    assert slot.root is None
    assert _texts(events, "progress") == ["first-step", "poll-delta", "committed-mid-poll"]
    assert _texts(events, "message") == ["first-message", "chat-mid-poll"]


def test_legacy_observes_a_slot_acquired_while_delivering_the_replay_prefix(root, clock, slot):
    _complete(root)
    slot.commit = lambda: _append(root, "progress", "after-prefix", 23)
    clock.after_sleep = slot.release

    def on_event(event):
        if event["data"].get("content") == "first-step":
            slot.root = root
        if event["data"].get("content") == "first-message":
            assert slot.root is root  # the already-read suffix can go without waiting

    events = _collect(root, "GET", 2, on_event=on_event)

    _assert_final(events)
    assert _texts(events, "progress") == ["first-step", "after-prefix"]
    assert _texts(events, "message") == ["first-message"]


@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("case", ["retained_refused", "zero", "foreign"])
def test_terminal_closes_at_bound_without_a_new_field(root, method, case, clock, slot, monkeypatch):
    _complete(root, second=30)
    if case != "retained_refused":
        slot.root = root
        slot.ids = {"other-tree"} if case == "foreign" else {TASK}
    else:
        monkeypatch.setattr(dialogue_retry, "pending_across",
                            lambda roots, ids, *, through, in_flight_only: 0 if in_flight_only else 1)
    if case == "zero":
        monkeypatch.setattr(workers, "get_event_q", lambda **_: pytest.fail("wait=0 consulted the bus"))
        monkeypatch.setattr(progress_writer, "physical_pending_for", lambda *_: pytest.fail("wait=0 consulted the writer"))
    wait = 0 if case == "zero" else 1
    start = clock.now

    events = _collect(root, method, wait)

    _assert_final(events)
    expected = wait if case == "retained_refused" else 0
    assert clock.now == pytest.approx(start + expected)
    assert _texts(events, "progress") == ["first-step"]
    assert _texts(events, "message") == ["first-message"]


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_write_opens_and_closes_during_first_frame_without_flipping_chat_order(root, method, clock, slot, monkeypatch):
    _complete(root, second=30)
    child = root.parent / "later-drive"
    child.mkdir()
    write_task_result(root, "child", "running", ts=_ts(2), delegation_role="subagent",
                      parent_task_id=TASK, root_task_id=TASK, child_drive_root=str(child))

    def commit():
        _append(root, "progress", "quick-local-step", 20)
        _append(child, "progress", "quick-step", 21, task_id="child")
        _append(root, "chat", "named-final", 22)

    def on_event(event):
        if event.get("data", {}).get("content") == "first-step":
            assert not slot.observed  # neither occupancy sample can see this whole write
            slot.root, slot.ids, slot.commit = child, {"child"}, commit
            slot.release()

    # Parent progress is first. A chat end read only after progress would let
    # the new final through before the newly written parent progress.
    monkeypatch.setattr(task_events, "_DIALOGUE_BATCH", 1)
    events = _collect(root, method, 2, on_event=on_event)

    _assert_final(events)
    assert not slot.observed and not clock.sleeps
    kinds = [(event["type"], event["data"]["content"]) for event in events
             if event["type"] in {"progress", "message"}]
    assert kinds.count(("message", "named-final")) == 1
    for step in ("quick-local-step", "quick-step"):
        assert kinds.count(("progress", step)) == 1
        assert kinds.index(("progress", step)) < kinds.index(("message", "named-final"))


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_terminal_cut_covers_queued_taken_and_retained_but_not_later_queue_input(root, method, clock, monkeypatch):
    _complete(root, second=30)
    bus = ObservedEventQueue()
    # The API reads through the actual serving-process lookup; it may not
    # create, consume, or replace that bus.
    monkeypatch.setattr(workers, "_EVENT_Q", bus)
    monkeypatch.setattr(workers, "_EVENT_Q_MANAGER", None)
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False)
    progress = {"type": "send_message", "task_id": TASK, "is_progress": True}
    bus.put(progress)
    watched_ids = frozenset({TASK})
    watched_roots = frozenset({dialogue_retry.dialogue_root(root).key})
    cut, owns_progress = bus.pending_progress_cut(watched_ids)
    assert owns_progress
    owed = 0

    def pending(roots, ids, *, through, in_flight_only):
        assert roots == watched_roots and ids == watched_ids
        return owed if not in_flight_only and (through is None or owed <= through) else 0

    def advance():
        nonlocal owed
        if len(clock.sleeps) == 1:
            (taken, _put_at, _waited, seq), = bus.drain(1)
            assert (taken, seq) == (progress, cut)
            assert bus.pending_progress_cut(watched_ids, cut) == (cut, True)  # taken, not yet in the writer
            bus.put(progress)  # same task, admitted beyond the watch's cut
        elif len(clock.sleeps) == 2:
            owed = 1
            bus.drain_pass_batch(0, None)  # retire taken batch after transferring work to retry
            assert bus.pending_progress_cut(watched_ids, cut) == (cut, False)
        elif len(clock.sleeps) == 3:
            owed = 0
            _append(root, "progress", "retried-step", 23)
        else:
            pytest.fail("a later queue input extended the predecessor cut")

    monkeypatch.setattr(dialogue_retry, "pending_across", pending)
    clock.after_sleep = advance
    events = _collect(root, method, 2)

    _assert_final(events)
    assert bus.qsize() == 1 and len(clock.sleeps) == 3
    assert _texts(events, "progress") == ["first-step", "retried-step"]


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_a_published_row_of_a_stuck_mixed_batch_no_longer_holds_its_terminal(root, method, clock, slot, monkeypatch):
    """One taken batch another work's stalled write pins: a row whose dispatch completed
    releases its own terminal without the batch retiring, while the untouched row keeps
    counting and a returned tail is owed again."""
    _complete(root, second=30)
    bus = ObservedEventQueue()
    monkeypatch.setattr(workers, "_EVENT_Q", bus)
    monkeypatch.setattr(workers, "_EVENT_Q_MANAGER", None)
    monkeypatch.setattr(workers, "_EVENT_Q_SHUTDOWN", False)
    ours = {"type": "send_message", "task_id": TASK, "is_progress": True}
    final = {"type": "send_message", "task_id": TASK, "delivery_id": f"final:{TASK}:answer"}
    done = {"type": "task_done", "task_id": TASK}
    theirs = {"type": "send_message", "task_id": "other", "is_progress": True}
    for event in (ours, final, done, theirs):
        bus.put(event)
    batch = bus.drain(4)

    def seq_of(event):
        [seq] = [row[3] for row in batch if row[0] is event]
        return seq

    bus.note_served_prefix(3)  # the writer-wait entry reports the dispatched prefix; theirs is in flight
    assert not bus.pending_progress_cut(frozenset({TASK}))[1]
    assert bus.pending_progress_cut(frozenset({"other"}))[1]  # an untouched taken row keeps counting

    events = _collect(root, method, 2)

    _assert_final(events)
    assert not clock.sleeps  # released at once, while the mixed batch stays taken
    assert bus.pending_progress_cut(frozenset({"other"}))[1]  # the read neither took nor retired the batch
    bus.restore_front(seq_of(theirs))  # the stalled row's tail returns to the queue
    assert not bus.pending_progress_cut(frozenset({TASK}))[1]
    bus.restore_front(seq_of(ours))  # a restored row is owed again until its next dispatch
    assert bus.pending_progress_cut(frozenset({TASK}))[1]
    assert _texts(events, "progress") == ["first-step"]


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_retry_only_follow_scans_off_loop_at_the_normal_follow_cadence(root, method, clock, monkeypatch):
    _complete(root, second=30)
    scans = []
    loop_thread = threading.get_ident()

    class CountingRows(OrderedDict):
        def items(self):
            scans.append((threading.get_ident(), clock.now))
            return super().items()

    # The watched row is the oldest: finding it takes a real reverse scan of
    # the buffer. No drain is in flight, so this debt may remain at expiry.
    monkeypatch.setattr(dialogue_retry, "_rows", CountingRows())
    monkeypatch.setattr(dialogue_retry, "_offer_seq", 0)
    monkeypatch.setattr(dialogue_retry, "_bytes", 0)
    monkeypatch.setattr(dialogue_retry, "_counts", dict(dialogue_retry._counts))
    monkeypatch.setattr(dialogue_retry, "_retry_after", 0.0)
    monkeypatch.setattr(dialogue_retry, "_wake", None)
    assert dialogue_retry.retain_progress(root, {"task_id": TASK, "content": "owed"})
    for i in range(256):
        assert dialogue_retry.retain_progress(root, {"task_id": f"unrelated-{i}", "content": "owed"})

    for _ in range(3):
        start = clock.now
        scans.clear()
        events = _collect(root, method, 1)
        _assert_final(events)
        assert clock.now == pytest.approx(start + 1)
        assert [at - start for _, at in scans] == pytest.approx([0.0, 0.5])
        assert all(thread != loop_thread for thread, _ in scans)
        assert _texts(events, "progress") == ["first-step"]
    assert len(dialogue_retry._rows) == 257


def test_legacy_resume_emits_progress_that_would_rank_inside_the_consumed_prefix(root, clock, slot):
    (root / "logs" / "events.jsonl").write_text("".join(
        json.dumps({"type": "event", "task_id": TASK, "ts": _ts(ts), "content": note}) + "\n"
        for ts, note in [(12, "E1"), (14, "E2")]), encoding="utf-8")
    prefix = _collect(root, "GET", 0)
    cursor = next(row["seq"] for row in prefix if row["data"].get("content") == "E2")
    _complete(root, second=5)  # keep the already consumed result-snapshot rank unchanged
    slot.root, slot.commit = root, lambda: _append(root, "progress", "older-source-time", 10)
    clock.after_sleep = slot.release

    events = _collect(root, "GET", 2, resume=cursor)

    _assert_final(events)
    assert _texts(events, "event") == []
    assert _texts(events, "progress") == ["older-source-time"]
    assert all(event["seq"] > cursor for event in events)


def test_legacy_remerge_keeps_backdated_progress_committed_after_poll_pinned_eof(root, clock, monkeypatch):
    log = root / "logs" / "events.jsonl"

    def add_event(second, content):
        with log.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps({"type": "event", "task_id": TASK, "ts": _ts(second),
                                     "content": content}) + "\n")

    add_event(12, "E1")
    add_event(14, "E2")
    read = tasks._read_live_jsonl_entries
    committed = False

    def read_interleaved(path, offset):
        nonlocal committed
        entries, end, inode = read(path, offset)
        if path == log and offset and any(row.get("content") == "interleaved" for row in entries):
            assert not committed  # this poll has already pinned and read its progress prefix
            committed = True
            _append(root, "progress", "backdated-during-file-read", 10)
            _append(root, "chat", "named-final", 22, delivery_id=f"final:{TASK}:answer")
            _complete(root, second=30)
        return entries, end, inode

    seeded = False

    def on_event(event):
        nonlocal seeded
        if event.get("data", {}).get("content") == "first-message" and not seeded:
            seeded = True
            _append(root, "progress", "present-at-poll", 21)
            add_event(11, "interleaved")  # earlier than the emitted file and chat tail: forces re-merge

    monkeypatch.setattr(tasks, "_read_live_jsonl_entries", read_interleaved)
    events = _collect(root, "GET", 2, on_event=on_event)

    _assert_final(events)
    assert seeded and committed
    assert [row["data"]["content"] for row in events if row["type"] in {"progress", "message"}] == [
        "first-step", "first-message", "backdated-during-file-read", "present-at-poll", "named-final",
    ]
    assert all("_dialogue_seq" not in event for event in events)


@pytest.mark.parametrize("method", ["GET", "POST"])
def test_actual_cli_follows_second_bounded_request_during_a_45_second_write(root, method, clock, slot, capsys):
    _complete(root, second=30)

    def commit():
        _append(root, "progress", "after-45s", 21)
        _append(root, "chat", "named-final", 22, delivery_id=f"final:{TASK}:answer")

    slot.root, slot.commit = root, commit
    requests, batches, start = [], [], clock.now

    def advance():
        if len(requests) == 1:
            clock.now = start + 30  # close the HTTP window while the slot remains owned
        else:
            assert len(requests) == 2
            clock.now = start + 45
            slot.release()

    class Client:
        def stream_sse(self, path, timeout, *, body=None):
            assert timeout == 40.0
            if method == "GET" and body is not None:
                raise cli.CLIError("legacy server") from HTTPError("http://test/events", 405, "", {}, None)
            query = parse_qs(urlsplit(path).query)
            wait = body["wait"] if body else int(query["wait"][0])
            resume = body["cursor"] if body else int(query["cursor"][0])
            assert wait == 30 and len(requests) < 2
            requests.append(resume)
            batches.append(_collect(root, method, wait, resume=resume))
            yield from batches[-1]

    clock.after_sleep = advance
    cli._watch_task(Client(), TASK, jsonl=True, quiet=False, timeout_sec=0)

    first, second = batches
    assert not any(_terminal(event) for event in first)
    if method == "POST":
        assert first[-1]["type"] == "cursor_checkpoint"
    assert requests == ([None, first[-1]["cursor"]] if method == "POST" else [0, first[-1]["seq"]])
    assert _texts(second, "progress") == ["after-45s"]
    assert _texts(second, "message") == ["named-final"]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    _assert_final(rows)
    assert [(row["type"], row["data"]["content"]) for row in rows if row["type"] in {"progress", "message"}] == [
        ("progress", "first-step"), ("message", "first-message"),
        ("progress", "after-45s"), ("message", "named-final"),
    ]


@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("commit_in_time", [True, False])
def test_cli_fractional_reconnect_still_follows_and_respects_deadline(
    root, method, commit_in_time, clock, slot, capsys, monkeypatch,
):
    _complete(root, second=30)
    slot.root = root
    slot.commit = lambda: _append(root, "progress", "after-checkpoint", 21)
    requests, batches, start = [], [], clock.now

    def advance():
        if len(requests) == 1:
            clock.now = start + 30
        else:
            # The same one-second server follow may return within or after the CLI's 0.8 s.
            clock.now = start + (30.2 if commit_in_time else 30.9)
            slot.release()

    class Client:
        def stream_sse(self, path, timeout, *, body=None):
            if method == "GET" and body is not None:
                raise cli.CLIError("legacy server") from HTTPError("http://test/events", 405, "", {}, None)
            query = parse_qs(urlsplit(path).query)
            wait = body["wait"] if body else int(query["wait"][0])
            resume = body["cursor"] if body else int(query["cursor"][0])
            assert len(requests) < 2
            requests.append((wait, timeout, resume))
            batches.append(_collect(root, method, wait, resume=resume))
            yield from batches[-1]

    clock.after_sleep = advance
    monkeypatch.setattr(cli, "time", SimpleNamespace(time=lambda: clock.now, sleep=lambda _delay: None))
    if commit_in_time:
        cli._watch_task(Client(), TASK, jsonl=True, quiet=False, timeout_sec=30.8)
    else:
        with pytest.raises(cli.TaskTimeoutCLIError, match="did not finish within 30.8s"):
            cli._watch_task(Client(), TASK, jsonl=True, quiet=False, timeout_sec=30.8)

    first, second = batches
    assert not any(_terminal(row) for row in first)
    assert [wait for wait, _, _ in requests] == [30, 1]
    assert [timeout for _, timeout, _ in requests] == pytest.approx([31.8, 1.8])
    assert requests[1][2] == (first[-1]["seq"] if method == "GET" else first[-1]["cursor"])
    _assert_final(second)
    assert _texts(second, "progress") == ["after-checkpoint"]
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    if commit_in_time:
        _assert_final(rows)
        assert _texts(rows, "progress") == ["first-step", "after-checkpoint"]
    else:
        assert not any(_terminal(row) for row in rows)
        assert _texts(rows, "progress") == ["first-step"]


@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("tier", [store.TIER_NAME, store.TIER_ENFORCED], ids=["name", "persist"])
def test_actual_cli_resumes_when_dialogue_acquisition_refuses_during_progress_commit(
    tmp_path, method, tier, clock, capsys, monkeypatch,
):
    root = tmp_path / "data"
    if tier == store.TIER_NAME:
        locks_enforced = platform_layer.kernel_file_locks_enforced
        monkeypatch.setattr(platform_layer, "kernel_file_locks_enforced",
                            lambda path, **kw: path != root / "state" / ds.LOCK_NAME and locks_enforced(path, **kw))
    else:
        filesystem = store._filesystem_type
        monkeypatch.setattr(store, "_filesystem_type", lambda path: None if path.name.startswith("dialog.sqlite")
                            else filesystem(path))
    ds.create(root, tier=tier)
    assert ds.header_tier(root) == tier
    write_task_result(root, TASK, "running", ts=_ts(5), result="working")
    _append(root, "progress", "first-step", 1)
    _append(root, "chat", "first-message", 20)

    signal = threading.Condition()
    writer = progress_writer.ProgressWriter(root, signal=signal, stopping=lambda: False)
    entered, release = threading.Event(), threading.Event()
    refused, receipts, requests, batches = [], [], [], []
    commit = store.commit

    if tier == store.TIER_ENFORCED:
        # Acquire the actual rollback-journal EXCLUSIVE lock before writing
        # rather than trying to pause inside SQLite's native COMMIT syscall.
        # The working reader, SQLite exception, typing and stream are real.
        execute, typed = store._StoreConnection.execute, ds._typed

        def exclusive(conn, sql, *args, **kwargs):
            if (sql == "BEGIN IMMEDIATE" and conn._store_kind == "dialog"
                    and threading.current_thread().name == "supervisor-progress-writer"):
                assert execute(conn, "PRAGMA journal_mode").fetchone()[0] == "persist"
                sql = "BEGIN EXCLUSIVE"
            return execute(conn, sql, *args, **kwargs)

        def observe_sqlite(exc):
            error = typed(exc)
            if isinstance(error, store.StoreBusy) and store.busy(exc, exact=True):
                refused.append(error)
            return error

        monkeypatch.setattr(store._StoreConnection, "execute", exclusive)
        monkeypatch.setattr(ds, "_typed", observe_sqlite)

    def hold_commit(conn):
        if threading.current_thread().name == "supervisor-progress-writer" and not release.is_set():
            assert conn.execute("SELECT count(*) FROM dialogue WHERE stream='progress'").fetchone()[0] == 2
            entered.set()
            assert release.wait(5), "the follow request did not resume while COMMIT was held"
        return commit(conn)

    class Client:
        def stream_sse(self, path, timeout, *, body=None):
            if method == "GET" and body is not None:
                raise cli.CLIError("legacy server") from HTTPError("http://test/events", 405, "", {}, None)
            query = parse_qs(urlsplit(path).query)
            wait = body["wait"] if body else int(query["wait"][0])
            resume = body["cursor"] if body else int(query["cursor"][0])
            assert timeout == 40 and wait == 30 and len(requests) < 3
            requests.append(resume)
            if len(requests) == 2:
                _complete(root, second=5)  # preserve the legacy result's replay rank across the close
                writer.offer({"task_id": TASK, "ts": _ts(21), "content": "held-step"}, receipts.append, None)
                assert entered.wait(5) and writer.pending and not writer.ready
                # The same actual refusal remains an error for a snapshot request.
                with store.acquisition_budget(0), store.observe_name_lock_refusals(refused.append):
                    [error] = _collect(root, method, 0, resume=resume)
                assert error["type"] == "error"
                frames = []
                with store.acquisition_budget(0.05), store.observe_name_lock_refusals(refused.append):
                    batch = _collect(root, method, wait, resume=resume, frames=frames)
                assert writer.pending and not writer.ready and not receipts
                if method == "GET":
                    assert frames == [": heartbeat\n\n"] and not batch
                else:
                    [checkpoint] = batch
                    assert checkpoint["type"] == "cursor_checkpoint" and checkpoint["cursor"] == resume
                release.set()
                with signal:
                    assert signal.wait_for(lambda: writer.ready, timeout=5)
                assert writer.publish_ready() and [receipt.row["content"] for receipt in receipts] == ["held-step"]
                _append(root, "chat", "named-final", 22, delivery_id=f"final:{TASK}:answer")
            else:
                batch = _collect(root, method, wait, resume=resume)
            batches.append(batch)
            yield from batch

    # The clock is deterministic; the short dialogue acquisitions use real locks.
    clock.after_sleep = lambda: setattr(clock, "now", 1030.0)
    monkeypatch.setattr(store, "commit", hold_commit)
    monkeypatch.setattr(cli, "time", SimpleNamespace(sleep=lambda _delay: None))  # GET's empty-heartbeat backoff
    try:
        cli._watch_task(Client(), TASK, jsonl=True, quiet=False, timeout_sec=0)
    finally:
        release.set()
        writer.close()

    expected_lock = ds.LOCK_NAME if tier == store.TIER_NAME else None
    assert [(exc.lock_name, exc.reason, exc.store_phase) for exc in refused] == [(expected_lock, "contention", "acquire")] * 2
    first, _, last = batches
    resume = first[-1]["seq"] if method == "GET" else first[-1]["cursor"]
    assert requests == [0 if method == "GET" else None, resume, resume]
    _assert_final(last)
    rows = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    _assert_final(rows)
    assert [(row["type"], row["data"]["content"]) for row in rows if row["type"] in {"progress", "message"}] == [
        ("progress", "first-step"), ("message", "first-message"),
        ("progress", "held-step"), ("message", "named-final"),
    ]


def test_v2_bad_position_still_refuses_while_progress_is_observed(root, slot):
    _complete(root, second=30)
    cursor = _collect(root, "POST", 0)[-1]["cursor"]
    cursor["positions"][str(root)]["progress"] += 1
    slot.root = root

    [error] = _collect(root, "POST", 1, resume=cursor)

    assert error["type"] == "error" and error["reason"] == "cursor_unavailable"
    assert error["error"] == "cursor position is beyond the dialogue stream"


@pytest.mark.parametrize("method", ["GET", "POST"])
@pytest.mark.parametrize("case", ["permission", "loose_match", "sql_body", "sql_unowned"])
def test_follow_does_not_checkpoint_a_semantically_different_store_refusal(root, slot, method, case, monkeypatch):
    _complete(root, second=30)
    if case != "sql_unowned":
        slot.root = root
    message = "lock permission denied" if case == "permission" else "dialogue read refused"

    def refused(*_args, **_kwargs):
        error = store.StoreBusy(message, lock_name=ds.LOCK_NAME if case == "permission" else None,
                               reason="permission" if case == "permission" else "contention")
        error.store_phase = "body" if case == "sql_body" else "acquire"
        if case == "permission":
            raise error
        cause = "could not open locked/dialog.sqlite" if case == "loose_match" else "database is locked"
        raise error from sqlite3.OperationalError(cause)

    monkeypatch.setattr(ds, "stream_end", refused)
    [error] = _collect(root, method, 1)

    assert error["type"] == "error" and error["error"] == message
