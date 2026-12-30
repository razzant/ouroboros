"""Ordinary exit hands off dialogue custody without sending or delaying the Panic door."""
import threading
from collections import OrderedDict
from types import SimpleNamespace

import pytest

from ouroboros import (dialogue_retry, dialogue_store, owned_shutdown, server_control, server_maintenance,
                      server_process, store, store_switch)
from supervisor import events_chat_delivery, state_initialization, terminal_delivery, workers
from tests._chat_delivery import host as host
from tests._dialogue import chat_rows, progress_rows
from tests.test_dialogue_retry import pinned
from tests.test_progress_delivery import _answer, _step


@pytest.fixture
def shutdown(monkeypatch):
    clock = SimpleNamespace(now=100.0, end=None, panic=False)
    latch = threading.Lock()
    monkeypatch.setattr(server_control, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(dialogue_retry, "time", SimpleNamespace(monotonic=lambda: clock.now))
    from ouroboros import task_activity_facts as cards

    monkeypatch.setattr(cards, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: clock.panic)
    monkeypatch.setattr(owned_shutdown, "stop_deadline", lambda: clock.end)
    monkeypatch.setattr(server_maintenance, "host_duty", lambda name: SimpleNamespace(latch=latch))
    return clock, latch


@pytest.fixture
def retry_rows(monkeypatch):
    for name, value in (("_rows", OrderedDict()), ("_bytes", 0), ("_counts", dict.fromkeys(dialogue_retry._counts, 0)),
                        ("_in_flight", None), ("_wake", None), ("_retry_after", 0.0), ("_offer_seq", 0)):
        monkeypatch.setattr(dialogue_retry, name, value)
    from ouroboros import task_activity_facts as cards, utils

    for name, value in (("_newest", OrderedDict()), ("_owed", OrderedDict()), ("_late", {}), ("_arrivals", 0)):
        monkeypatch.setattr(cards, name, value)
    frames = []
    monkeypatch.setattr(utils, "_log_sink", frames.append)
    monkeypatch.setattr(store, "_journal_mode", lambda *_: "PERSIST")
    return frames


def _progress(text):
    return {"chat_id": 1, "ts": "2026-12-18T01:00:00+00:00", "task_id": "work", "text": text}


def test_shutdown_hands_off_before_writer_join_and_drains_after(tmp_path, monkeypatch, shutdown, retry_rows):
    clock, latch = shutdown
    clock.end = clock.now + 1
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": "seed", "text": "seed"})
    dialogue_store._plan_first(tmp_path)
    row, observed = _progress("last step"), []

    def handoff(root, *, deadline, saving):
        assert latch.locked() and root == tmp_path and not observed and not progress_rows(tmp_path)
        assert deadline == clock.end and saving()
        observed.append("saved final in registry")
        clock.now += 0.25
        return 0

    def close(*, retain_unwritten):
        assert retain_unwritten and observed == ["saved final in registry"]
        assert dialogue_retry.retain_progress(tmp_path, row) > 0
        clock.now += 0.5

    drain = dialogue_retry.drain

    def finish(*, wait_sec, deadline, may_continue):
        assert latch.locked() and wait_sec == pytest.approx(0.25)
        assert deadline == clock.end and may_continue()
        observed.append("drain")
        return drain(wait_sec=wait_sec, deadline=deadline, may_continue=may_continue)

    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", handoff)
    monkeypatch.setattr(dialogue_retry, "drain", finish)
    retry_rows.clear()  # do not count the setup row
    server_control.finish_supervisor_progress(tmp_path, SimpleNamespace(close=close), deadline=clock.now + 2)
    assert observed == ["saved final in registry", "drain"] and not latch.locked()
    assert progress_rows(tmp_path) == [row] and retry_rows == []


def test_timed_out_pass_keeps_rows_from_both_roots(tmp_path, monkeypatch, shutdown, retry_rows):
    clock, latch = shutdown
    first, second = tmp_path / "first", tmp_path / "second"
    row = _progress("retained")
    assert dialogue_retry.retain_progress(first, row) > 0
    assert dialogue_retry.retain_progress(second, row) > 0

    def close(*, retain_unwritten):
        assert retain_unwritten
        clock.now += server_control.SUPERVISOR_JOIN_SEC  # physical close used the whole ordinary pass

    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", lambda _, **_k: 0)
    monkeypatch.setattr(dialogue_retry, "drain", lambda **_: pytest.fail("The ordinary allowance already expired"))
    server_control.finish_supervisor_progress(first, SimpleNamespace(close=close), deadline=clock.now + 2)
    assert not latch.locked()
    assert dialogue_retry.held_rows(first, "progress") == [row]
    assert dialogue_retry.held_rows(second, "progress") == [row]


def test_existing_replay_must_release_before_the_shutdown_pass(tmp_path, monkeypatch, shutdown):
    clock, _ = shutdown
    observed = []

    class BusyLatch:
        def acquire(self, blocking=True, timeout=-1):
            if not blocking:
                return False
            assert timeout == pytest.approx(2)
            observed.append("old replay returned")
            clock.now += 0.2
            return True

        def release(self):
            observed.append("stop pass returned")

    def close(*, retain_unwritten):
        assert retain_unwritten and observed == ["old replay returned", "final registered"]
        observed.append("writer closed")

    monkeypatch.setattr(server_maintenance, "host_duty", lambda _: SimpleNamespace(latch=BusyLatch()))
    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", lambda _, **_k: observed.append("final registered") or 0)
    monkeypatch.setattr(dialogue_retry, "drain", lambda **_: observed.append("buffer drained"))
    server_control.finish_supervisor_progress(tmp_path, SimpleNamespace(close=close), deadline=clock.now + 2)
    assert observed == ["old replay returned", "final registered", "writer closed", "buffer drained", "stop pass returned"]


def test_shutdown_grace_expires_inside_first_write(tmp_path, monkeypatch, shutdown, retry_rows):
    from ouroboros import task_activity_facts as cards

    clock, latch = shutdown
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": "seed"})
    first, second = {**_progress("first"), "narration": True}, _progress("second")
    for row in (first, second):
        dialogue_retry.retain_progress(tmp_path, row)
    original, calls = dialogue_store.append_progress, []

    def commit(root, row):
        assert latch.locked() and row == first and not calls
        calls.append(row)
        clock.now += 3  # already entered; its write still returns and releases its own progress ticket
        return original(root, row)

    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", lambda _, **_k: 0)
    monkeypatch.setattr(dialogue_store, "append_progress", commit)
    monkeypatch.setattr(cards, "_write_store", lambda *_: pytest.fail("a new card write after grace"))
    server_control.finish_supervisor_progress(tmp_path, None, deadline=clock.now + 2)
    assert calls == [first] and progress_rows(tmp_path) == [first] and not latch.locked()
    assert dialogue_retry.held_rows(tmp_path, "progress") == [second] and len(cards._owed) == 1


def test_shutdown_grace_expires_after_the_child_summary_before_its_current_marker(tmp_path, monkeypatch, shutdown, retry_rows):
    from ouroboros import project_dialogue, terminal_projection
    from ouroboros.task_results import load_task_result, write_task_result

    clock, latch = shutdown
    child = {"task_id": "child", "parent_task_id": "parent", "root_task_id": "root", "delegation_role": "subagent", "chat_id": 1}
    original, entered = project_dialogue.append_canonical_task_summary, []
    write_task_result(tmp_path, "child", "completed", **{k: v for k, v in child.items() if k != "task_id"})
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "ts": "seed"})

    def append(root, row, *, retained):
        assert retained and latch.locked()
        entered.append(row["summary_id"])
        result = original(root, row, retained=retained)
        clock.now += 3
        return result

    def close(*, retain_unwritten):
        assert retain_unwritten
        return lambda *, saving: terminal_projection.append_terminal_projection(
            tmp_path, "child", child, {"chat_id": 1}, may_save=saving)

    monkeypatch.setattr(project_dialogue, "append_canonical_task_summary", append)
    monkeypatch.setattr(terminal_projection, "write_task_result", lambda *_a, **_k: pytest.fail("new write after grace"))
    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", lambda _, **_k: 0)
    server_control.finish_supervisor_progress(tmp_path, SimpleNamespace(close=close), deadline=clock.now + 2)
    assert entered == ["task-terminal:child"]
    assert [row["summary_id"] for row in chat_rows(tmp_path) if row.get("task_id") == "child"] == entered
    assert not load_task_result(tmp_path, "child").get("canonical_terminal_projection")


def test_shutdown_does_not_recreate_a_missing_drive(tmp_path, monkeypatch, shutdown, retry_rows):
    clock, _ = shutdown
    missing, row = tmp_path / "gone", _progress("recorded in RAM")
    dialogue_retry.retain_progress(missing, row)
    dialogue_retry.retain_progress(tmp_path, row)
    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", lambda _, **_k: 0)
    server_control.finish_supervisor_progress(tmp_path, None, deadline=clock.now + 2)
    assert not missing.exists() and dialogue_retry.held_rows(missing, "progress") == [row]
    assert progress_rows(tmp_path) == [row]


def test_shutdown_grace_expires_between_owed_card_stores(tmp_path, monkeypatch, shutdown, retry_rows):
    from ouroboros import task_activity_facts as cards
    from ouroboros.task_results import load_task_result, write_task_result

    clock, latch = shutdown
    row = {**_progress("display now"), "narration": True}
    first, second = tmp_path, tmp_path / "second"
    for root in (first, second):
        write_task_result(root, "work", "running")
        cards.record_narration(root, row, seq=1, defer=True)
    original, opened = cards._write_store, []

    def write(lines, wait):
        assert latch.locked()
        opened.append(lines[0][1][0])
        original(lines, wait)
        clock.now += 3

    monkeypatch.setattr(events_chat_delivery, "handoff_volatile", lambda _, **_k: 0)
    monkeypatch.setattr(cards, "_write_store", write)
    server_control.finish_supervisor_progress(tmp_path, None, deadline=clock.now + 2)
    assert opened == [first] and len(cards._owed) == 1
    assert load_task_result(first, "work")["last_line"] == "display now"
    assert not load_task_result(second, "work").get("last_line")


@pytest.mark.parametrize("close_during_commit", [None, "generation", "signal", "grace"],
                         ids=["fixed-cut", "closed-generation", "first-signal-latch", "owned-stop-grace"])
def test_real_delivery_duty_releases_legacy_predecessor_before_later_progress(host, monkeypatch, close_during_commit):
    stop_event, exit_signalled, latch = threading.Event(), threading.Event(), threading.Lock()
    grace = False
    monkeypatch.setattr(server_maintenance, "_supervisor_stop", threading.Event())
    monkeypatch.setattr(server_maintenance, "_exit_signalled", exit_signalled)
    monkeypatch.setattr(server_maintenance, "_restart_requested", threading.Event())
    monkeypatch.setattr(server_maintenance, "_DELIVERY_WAKE", threading.Event())
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: False)
    monkeypatch.setattr(owned_shutdown, "stop_begun", lambda: grace)
    monkeypatch.setattr(workers, "get_event_q", lambda **_: host.wire)
    legacy = {**_progress("child finished"), "task_id": "child"}
    with pinned(host.root, writer=True):
        assert dialogue_store.append_quietly(host.root, "progress", legacy) is None
    final = _answer(host, "child", child=True)
    assert not events_chat_delivery._handle_send_message(final, host.ctx) and not host.frames
    assert _step(host, "child", line="later") > 0

    def sent():
        return [row for row in chat_rows(host.root) if row.get("delivery_id") == final["delivery_id"]]

    append, commit, insert, passes = dialogue_store.append_progress, store.commit, dialogue_store.insert_row, []
    replay = terminal_delivery.replay_pending_deliveries
    wrote_legacy = False

    def later_attempt(root, row):
        assert not close_during_commit, "the closed generation took another progress write"
        assert row["text"] == "later" and len(sent()) == 1, "a blocked later commit could still hold an earlier final"
        return append(root, row)

    def insert_legacy(conn, stream, seq, row, *args, **kwargs):
        nonlocal wrote_legacy
        insert(conn, stream, seq, row, *args, **kwargs)
        wrote_legacy |= stream == "progress" and row == legacy

    def commit_step(conn, *args, **kwargs):
        nonlocal grace
        if wrote_legacy:  # stop after starting the legacy append, before its physical commit returns
            if close_during_commit == "generation":
                stop_event.set()
            elif close_during_commit == "signal":
                exit_signalled.set()  # the first flag from _SignalStopServer, before _supervisor_stop
            elif close_during_commit == "grace":
                grace = True  # manual Restart entered owned stop without the process-exit flag yet
        return commit(conn, *args, **kwargs)

    def full_replay(root, **kwargs):
        passes.append(root)
        return replay(root, **kwargs)

    monkeypatch.setattr(store, "commit", commit_step)
    monkeypatch.setattr(dialogue_store, "insert_row", insert_legacy)
    monkeypatch.setattr(dialogue_store, "append_progress", later_attempt)
    monkeypatch.setattr(terminal_delivery, "replay_pending_deliveries", full_replay)
    latch.acquire()
    server_maintenance._run_terminal_duty(host.root, "terminal_delivery_replay", latch, stop_event)
    assert not latch.locked()
    if close_during_commit:
        assert not sent() and host.frames == [] and passes == []
        assert events_chat_delivery.unsaved_deferred_delivery_count(host.root) == 1
        assert [row["text"] for row in dialogue_retry.held_rows(host.root, "progress")] == ["later"]
    else:
        assert len(sent()) == len(host.frames) == len(passes) == 1
        assert dialogue_retry.held_rows(host.root, "progress") == []


def test_failed_ready_final_does_not_reacquire_storage_for_each_later_progress(host, monkeypatch):
    import sqlite3

    stop_event, latch = threading.Event(), threading.Lock()
    monkeypatch.setattr(server_maintenance, "_supervisor_stop", threading.Event())
    monkeypatch.setattr(server_maintenance, "_restart_requested", threading.Event())
    monkeypatch.setattr(server_maintenance, "_DELIVERY_WAKE", threading.Event())
    monkeypatch.setattr(server_control, "panic_termination_requested", lambda: False)
    monkeypatch.setattr(owned_shutdown, "stop_begun", lambda: False)
    monkeypatch.setattr(workers, "get_event_q", lambda **_: host.wire)
    examined = []

    class MeasuredRows(OrderedDict):
        def items(self):
            rows = super().items()

            class Traversal:
                def __iter__(self):
                    return iter(rows)  # count reverse barrier scans, not the FIFO batch

                def __reversed__(self):
                    for key, held in reversed(rows):
                        examined.append(held.seq)
                        yield key, held

            return Traversal()

    monkeypatch.setattr(dialogue_retry, "_rows", MeasuredRows())
    final = _answer(host, "child", child=True)
    did = final["delivery_id"]
    assert terminal_delivery.register_pending_delivery(host.root, final)
    earlier = [f"earlier step {n}" for n in range(24)]
    for text in earlier:
        assert _step(host, "child", line=text)
    assert not events_chat_delivery._handle_send_message(final, host.ctx)
    later = [f"later step {n}" for n in range(32)]
    for text in later:
        assert _step(host, "child", line=text)
    owed = terminal_delivery.pending_deliveries(host.root)
    append, insert = dialogue_store.append_progress, dialogue_store.insert_row
    refused, before_writes = [], []

    def observe_append(root, row):
        before_writes.append((row["text"], len(refused)))
        return append(root, row)

    def refuse_final(conn, stream, seq, row, *args, **kwargs):
        insert(conn, stream, seq, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == did:
            refused.append(row["text"])
            raise sqlite3.OperationalError("database is locked")  # the required chat write rolls back

    examined.clear()  # keep setup out of the serving pass's count
    with monkeypatch.context() as blocked:
        blocked.setattr(dialogue_store, "append_progress", observe_append)
        blocked.setattr(dialogue_store, "insert_row", refuse_final)
        latch.acquire()
        server_maintenance._run_terminal_duty(host.root, "terminal_delivery_replay", latch, stop_event)
    assert not latch.locked()
    assert before_writes == [(text, 0) for text in earlier] + [(text, 1) for text in later]
    assert refused == [final["text"]] * 2  # after the cut, then the normal outbox sweep
    assert len(examined) <= 4 * len(later)  # the newer tail is not scanned once per preceding write
    assert [row["text"] for row in progress_rows(host.root)] == earlier + later
    assert terminal_delivery.pending_deliveries(host.root) == owed  # no replay dispatch was spent
    assert not host.frames and not any(row.get("delivery_id") == did for row in chat_rows(host.root))

    latch.acquire()
    server_maintenance._run_terminal_duty(host.root, "terminal_delivery_replay", latch, stop_event)
    assert not latch.locked() and len(host.frames) == 1
    assert len([row for row in chat_rows(host.root) if row.get("delivery_id") == did]) == 1
    assert terminal_delivery.already_delivered(host.root, did)


def test_reused_legacy_key_after_eviction_does_not_extend_a_final_cut(host, monkeypatch):
    from supervisor import progress_delivery

    monkeypatch.setattr(dialogue_retry, "MAX_ROWS", 2)
    legacy = {**_progress("same bytes after eviction"), "task_id": "child"}
    dialogue_retry.retain(host.root, "progress", legacy)
    cut = dialogue_retry.pending_progress(host.root, {"child"})
    final = _answer(host, "child", child=True)
    assert cut and not events_chat_delivery._handle_send_message(final, host.ctx)
    (_, fence), = progress_delivery._snapshot(host.root)
    assert fence.waiting()

    assert _step(host, "child", line="newer one") > cut
    assert _step(host, "child", line="newer two") > cut  # evicts the original legacy row
    dialogue_retry.retain(host.root, "progress", legacy)  # same content key, a new offer sequence
    assert dialogue_retry.pending_progress(host.root, {"child"}) > cut
    assert not fence.waiting()
    assert terminal_delivery.replay_pending_deliveries(host.root, event_queue=host.wire) == [final["delivery_id"]]
    assert not progress_rows(host.root) and len(host.frames) == 1


@pytest.mark.parametrize("panic", [True, False], ids=["panic", "fault"])
def test_fault_and_panic_do_not_take_the_replay_latch(tmp_path, monkeypatch, shutdown, panic):
    clock, _ = shutdown
    clock.panic = panic
    closed = []
    monkeypatch.setattr(server_maintenance, "host_duty", lambda _: pytest.fail("This door must not touch the replay duty"))
    server_control.finish_supervisor_progress(tmp_path, SimpleNamespace(close=lambda: closed.append(True)),
                                              deadline=clock.now + 2 if panic else None)
    assert closed == [True]


@pytest.mark.parametrize("door", ["restart", "busy-registry", "spent-grace", "panic"])
def test_stop_after_dequeue_stamp_never_enters_the_final_sender(host, monkeypatch, shutdown, door):
    from contextlib import ExitStack

    from ouroboros import finalization_timing, server_liveness
    from supervisor.event_observation import ObservedEventQueue

    clock, latch = shutdown
    stopping, restarting = threading.Event(), threading.Event()
    host.ctx.progress_writer = SimpleNamespace(pending=False)
    final = _answer(host, "child", child=True)
    did = final["delivery_id"]
    host.wire.put(final)
    stamp = finalization_timing.stamp_finalization_dequeue

    def close_at_dequeue(event):
        assert event["delivery_id"] == did and host.wire.delivery_outstanding(did)
        stamp(event)
        restarting.set()
        stopping.set()
        clock.panic = door == "panic"

    monkeypatch.setattr(finalization_timing, "stamp_finalization_dequeue", close_at_dequeue)
    assert not server_liveness.drain_worker_events(
        host.wire, host.ctx, [0.0, {}, 0.0, None], stopping=stopping.is_set,
        restart_requested=restarting.is_set, on_restart=lambda *_: pytest.fail("no restart event"),
        progress_intake=lambda: pytest.fail("no bridge intake"))
    assert not host.frames and host.wire.qsize() == 1 and host.wire.delivery_outstanding(did)
    assert not terminal_delivery.pending_deliveries(host.root)
    if door == "spent-grace":
        class SpentGrace:
            def acquire(self, *, timeout):
                clock.now += timeout
                return False

        monkeypatch.setattr(server_maintenance, "host_duty", lambda _: SimpleNamespace(latch=SpentGrace()))

    with ExitStack() as held:
        writer = None
        if door == "busy-registry":
            held.enter_context(store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0))

            def close(*, retain_unwritten):
                assert retain_unwritten and latch.locked()
                assert not terminal_delivery.pending_deliveries(host.root)
                assert server_control.dialogue_exit_facts(host.root)["terminal_delivery_unsaved"] == 1
                held.close()  # the first register-only attempt met real contention

            writer = SimpleNamespace(close=close)
        server_control.finish_supervisor_progress(host.root, writer, deadline=clock.now + 2,
                                                  taken_tail=host.ctx.taken_restart_tail)
    assert not latch.locked() and not host.frames
    assert not any(row.get("delivery_id") == did for row in chat_rows(host.root))
    assert [row["delivery_id"] for row in terminal_delivery.pending_deliveries(host.root)] == (
        [did] if door in ("restart", "busy-registry") else [])
    assert events_chat_delivery.unsaved_deferred_delivery_count(host.root) == int(door == "spent-grace")
    if door == "spent-grace":
        # A serving sweep still has no right to send the shutdown-only copy itself.
        assert terminal_delivery.replay_pending_deliveries(host.root, event_queue=ObservedEventQueue()) == []
        assert not terminal_delivery.pending_deliveries(host.root) and not host.frames


@pytest.mark.parametrize("rows,unsaved,active,progress_busy",
                         [(3, 2, False, False), (0, 0, True, False), (0, 0, False, True), (0, 0, False, False)])
def test_unconfirmed_counts_are_reported_before_the_last_record_handoff(
        tmp_path, monkeypatch, shutdown, rows, unsaved, active, progress_busy):
    import sys

    _, latch = shutdown
    monkeypatch.setattr(server_process, "DATA_DIR", tmp_path)
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    monkeypatch.setattr(server_control, "drain_display_projections", lambda _: True)
    monkeypatch.setattr(dialogue_retry, "snapshot", lambda: {"rows": rows})
    monkeypatch.setattr(events_chat_delivery, "unsaved_deferred_delivery_count", lambda _: unsaved)
    monkeypatch.setitem(sys.modules, "supervisor.progress_writer",
                        SimpleNamespace(load_snapshot=lambda _root: {"busy": progress_busy}))
    observed = []
    monkeypatch.setattr(server_control, "_DIALOGUE_EXIT_LOG", SimpleNamespace(
        log=lambda _log, _level, message, *args: observed.append(message % args)))
    monkeypatch.setattr(server_control, "_finish_record_handoffs", lambda _: observed.append("finish"))
    if active:
        latch.acquire()
    try:
        server_control.finish_display_and_socket_lines(leaving_process=True)
    finally:
        if active:
            latch.release()
    warned = bool(rows or unsaved or active or progress_busy)
    assert len(observed) == (2 if warned else 1)
    if warned:
        assert f"{rows} buffered dialogue rows and {unsaved} terminal deliveries" in observed[0]
        # OK1: the latch is held across the writer's unbounded close join and never taken once grace
        # is spent, so the exit log names either owner honestly instead of only the delivery duty.
        assert f"a delivery or progress owner is still active: {bool(active or progress_busy)}" in observed[0]
    assert observed[-1] == "finish"


def test_exit_facts_name_a_busy_progress_writer_while_a_slot_is_unpublished(tmp_path):
    """OK1: a writer still holding a slot through its COMMIT is the owner the ordinary exit must
    own up to even when the delivery latch is unlocked or was never taken; the facts read it through
    the writer's own module snapshot, the same reader the census already shares."""
    from supervisor.progress_writer import ProgressWriter

    signal = threading.Condition()
    writer = ProgressWriter(tmp_path, signal=signal, stopping=lambda: False)
    try:
        assert not writer.pending and not server_control.dialogue_exit_facts(tmp_path)["progress_owner_active"]
        writer.offer(_progress("a step the exit must still own up to"), publish=lambda _receipt: None, withdraw=None)
        assert writer.pending, "the slot is held through its write and live publication"
        facts = server_control.dialogue_exit_facts(tmp_path)
        assert facts["progress_owner_active"] is True, "a busy writer names the owner with the latch unlocked"
        assert facts["terminal_delivery_replay_alive"] is False
    finally:
        writer.close()
    assert not writer.pending and not server_control.dialogue_exit_facts(tmp_path)["progress_owner_active"]


def test_restart_counts_live_replay_as_a_writer_but_not_unsaved_payloads(tmp_path, monkeypatch):
    monkeypatch.setattr(store_switch, "read_switch_intent", lambda _: None)
    checked = []

    def reset(root, blockers):
        assert root == tmp_path
        checked.append(blockers)
        return "reset_interrupted" if blockers else "reset_requested"

    monkeypatch.setattr(state_initialization, "hand_off_runtime_reset", reset)
    cleanup = {"live_children": [], "worker_exits": {"unconfirmed": []},
               "owned_stop": {"state": "completed", "unconfirmed": []}, "terminal_delivery_unsaved": 2}
    assert store_switch.switch_at_restart(tmp_path, None, {**cleanup, "terminal_delivery_replay_alive": True},
                                          restart_drained=True) == {"status": "reset_interrupted"}
    assert store_switch.switch_at_restart(tmp_path, None, cleanup, restart_drained=True) == {"status": "reset_requested"}
    assert checked == [["terminal_delivery_replay_alive"], []]
