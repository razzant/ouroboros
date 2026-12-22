"""A named answer waits for its predecessors at the actual chat/outbox boundary."""

import sqlite3
from collections import OrderedDict, deque
from itertools import count
from pathlib import Path
from threading import Event, Thread
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from ouroboros import dialogue_retry as retry, dialogue_store, store, task_finalization, utils
from ouroboros.task_results import write_task_result
from supervisor import events_chat_delivery as delivery, message_bus, progress_delivery, terminal_delivery as td
from supervisor.event_observation import ObservedEventQueue
from tests._dialogue import chat_rows, confirm_first_use, progress_rows


@pytest.fixture
def host(tmp_path, monkeypatch):
    confirm_first_use(tmp_path)
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "text": "seed", "ts": "2026-01-01T00:00:00Z"})
    frames = []
    bridge = message_bus.LocalChatBridge({})
    bridge._broadcast_fn = frames.append
    wire = ObservedEventQueue()
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"owner_id": 1})
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    monkeypatch.setattr(message_bus, "publish_event", lambda *_a, **_k: None)
    monkeypatch.setattr(utils, "_log_sink", None)
    monkeypatch.setattr(delivery, "_DELIVERED_MESSAGE_IDS", deque(maxlen=256))
    monkeypatch.setattr(delivery, "_ACTIVE_DELIVERIES", set())
    monkeypatch.setattr(delivery, "_DEFERRED_DELIVERIES", set())
    monkeypatch.setattr(progress_delivery, "_fences", {})
    monkeypatch.setattr(progress_delivery, "_unconfirmed", {})
    monkeypatch.setattr(retry, "_rows", OrderedDict())
    monkeypatch.setattr(retry, "_bytes", 0)
    monkeypatch.setattr(retry, "_offer_seq", 0)
    monkeypatch.setattr(retry, "_in_flight", None)
    monkeypatch.setattr(retry, "_retry_after", 0)
    monkeypatch.setattr(retry, "_counts", dict.fromkeys(retry._counts, 0))
    monkeypatch.setattr(retry, "_requested", Event())
    monkeypatch.setattr(retry, "_wake", None)
    ctx = SimpleNamespace(DRIVE_ROOT=tmp_path, RUNNING={}, EVENT_Q=wire,
                          send_with_budget=message_bus.send_with_budget, append_jsonl=utils.append_jsonl)
    return SimpleNamespace(root=tmp_path, ctx=ctx, wire=wire, frames=frames)


def _step(host, tid, *, line="earlier step", ancestry=("project-root",), lineage=()):
    row = dict(chat_id=1, task_id=tid, ts="2026-01-01T00:00:01Z", type="send_message",
               direction="out", role="assistant", text=line, content=line, root_task_id=ancestry[0],
               is_progress=True, narration=True)
    return retry.retain_progress(host.root, row, lineage=lineage)


def _answer(host, tid, *, text="the exact answer", token=None, child=False):
    task = {"id": tid, "chat_id": 1, "root_task_id": tid}
    base = dict(type="send_message", chat_id=1, task_id=tid, task_attempt=7, reply_attempt=7,
                text=text, log_text=text, format="markdown", ts="2026-01-01T00:00:02Z")
    if child:
        task.update(root_task_id="project-root", parent_task_id="parent", delegation_role="subagent")
        base["progress_meta"] = {"root_task_id": "project-root", "parent_task_id": "parent",
                                 "subagent_task_id": tid, "delegation_role": "subagent"}
    if token is not None:
        base["terminal_projection_token"] = token
    return td.project_terminal_result_event(host.root, task, tid, result_text=text,
                                            terminal_origin="model_final", base_event=base)


def _sweep(host):
    return td.replay_pending_deliveries(host.root, event_queue=host.wire)


def _chat(host, event):
    return [row for row in chat_rows(host.root) if row.get("delivery_id") == event["delivery_id"]]


def _bundle(event):
    event["terminal_custody_notice"] = "A delegated run remains open."
    event[delivery.RETAINED_WORK_FIELD] = {"id": "retained-work:turn:one", "text": "Work was kept."}
    return delivery.bundled_rows(event)[1]


def _deliver_bundle(host, companions):
    ids = [row["delivery_id"] for row in companions]
    assert _sweep(host) == ids
    for did in ids:
        queued = host.wire.get_nowait()
        assert queued["delivery_id"] == did
        assert delivery._handle_send_message(queued, host.ctx)
        host.wire.release_delivery(did)
    assert _sweep(host) == [] and td.pending_deliveries(host.root) == []
    assert [(frame["delivery_id"], frame["content"], frame["role"]) for frame in host.frames] == [
        (row["delivery_id"], row["text"], "system") for row in companions]
    assert [[row["text"] for row in _chat(host, companion)] for companion in companions] == [
        [companion["text"]] for companion in companions]


def _wrapped_answer(host, tid):
    """A completed answer carrying the Wrap up receipt derived from its saved audit."""
    from ouroboros import owner_stop_receipt

    audit = {owner_stop_receipt.FIELD: {"task_id": tid, "stop": {"task_id": tid, "request_id": "press-1"},
                                        "children": [{"task_id": "child-1", "status": "failed",
                                                      "terminal_host_notice": "Synthetic host fact {x}."}]}}
    stored = write_task_result(host.root, tid, "completed", chat_id=1, delegate_terminal_reconciliation=audit)
    return {**_answer(host, tid), **owner_stop_receipt.retained_work_fields(stored)}, audit


def test_unnamed_progress_does_not_enter_named_delivery_lock(host, monkeypatch):
    lock = MagicMock()
    lock.__enter__.side_effect = AssertionError("unnamed progress must not wait for named delivery claims")
    monkeypatch.setattr(delivery, "_DELIVERY_LOCK", lock)
    event = dict(type="send_message", chat_id=1, text="ordinary step", is_progress=True, role="assistant")
    assert delivery._handle_send_message(event, host.ctx)
    assert [frame["content"] for frame in host.frames] == [event["text"]]


@pytest.mark.parametrize("child", [False, True], ids=["root-insurance-refused", "child-first-uninsured"])
def test_empty_sweep_retains_full_answer_and_repairs_ack_without_resend(host, monkeypatch, child):
    tid = "child" if child else "project-root"
    event = _answer(host, tid, child=child)
    assert _step(host, tid) > 0
    fired = []
    retry.bind_wake(lambda: fired.append("duty"))
    actual_send = message_bus.send_with_budget
    sends = []

    def send(*args, **kwargs):
        sends.append(args)
        assert [row["text"] for row in progress_rows(host.root)] == ["earlier step"]
        return actual_send(*args, **kwargs)

    monkeypatch.setattr(message_bus, "send_with_budget", send)
    lock_name = "terminal_deliveries.json.lock"
    with store.name_lock(host.root, lock_name, timeout_sec=0):
        if not child:  # the real root producer tried to owe it before the live put
            with store.acquisition_budget(0):
                assert task_finalization.register_final_answer_owed(
                    {"id": tid}, event, env_drive_root=host.root) == task_finalization.OWED_UNREGISTERED
        host.wire.put(event)
        with monkeypatch.context() as main:
            main.setattr(td, "register_pending_delivery", lambda *_a, **_k: pytest.fail("waiting F tried the outbox on the bus"))
            assert not delivery._handle_send_message(host.wire.get_nowait(), host.ctx)
        host.wire.release_delivery(event["delivery_id"])
        assert td.pending_deliveries(host.root) == []
        assert delivery.unsaved_deferred_delivery_count(host.root) == 1
        assert _sweep(host) == [] and _sweep(host) == []  # empty disk snapshot, twice
        assert sends == [] and _chat(host, event) == []
        assert delivery.unsaved_deferred_delivery_count(host.root) == 1
        assert delivery.handoff_volatile(host.root) == 1  # a short, register-only attempt

        assert retry.drain() == 1
        fired.clear()
        delivery.request_deferred_delivery_replay(host.root, delivery_id="a different answer")
        assert fired == []
        delivery.request_deferred_delivery_replay(host.root, delivery_id=event["delivery_id"])
        assert fired == ["duty"]
        assert _sweep(host) == []  # a real send returned; registry is still locked for the ACK
        assert len(sends) == 1 and len(_chat(host, event)) == 1
        assert _sweep(host) == [] and len(sends) == 1  # no repeated transport even with another empty pass
        assert not td.already_delivered(host.root, event["delivery_id"])

    assert _sweep(host) == [event["delivery_id"]]
    assert delivery._handle_send_message(dict(event), host.ctx)
    assert _sweep(host) == []
    receipt, = td.terminal_answer_receipts(host.root, tid)["delivered"]
    assert receipt["task_attempt"] == 7 and receipt["chat_id"] == 1
    assert len(host.frames) == len(sends) == len(_chat(host, event)) == 1
    assert delivery.unsaved_deferred_delivery_count(host.root) == 0
    assert td.pending_deliveries(host.root) == []


def test_durable_handoff_keeps_the_first_cut_not_all_future_progress(host):
    event = _answer(host, "child", child=True)
    assert _step(host, "child") > 0
    assert not delivery._handle_send_message(event, host.ctx)
    assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    assert delivery.handoff_volatile(host.root) == 0
    owed, = td.pending_deliveries(host.root)
    assert owed["text"] == event["text"] and owed["task_attempt"] == 7
    assert delivery.replay_deferred_deliveries(host.root, [], event_queue=host.wire) == []
    assert retry.drain() == 1
    assert _step(host, "child", line="later step") > 0
    assert not delivery._handle_send_message(dict(event), host.ctx)  # cannot renew the cut
    assert _sweep(host) == [event["delivery_id"]]
    assert [row["text"] for row in progress_rows(host.root)] == ["earlier step"]
    assert [row["text"] for row in _chat(host, event)] == [event["text"]]
    assert retry.drain() == 1 and _sweep(host) == []


def test_later_sweep_keeps_the_original_registered_retry_clock(host, monkeypatch):
    event = _answer(host, "child", child=True)
    did = event["delivery_id"]
    assert td.register_pending_delivery(host.root, event)
    attempted_at = "2026-01-01T00:01:00Z"
    td.update_json_locked(td._registry_path(host.root), lambda data: {
        **data, "pending": {did: {**data["pending"][did], "dispatch_attempts": 1, "last_replay_at": attempted_at}}})
    before, = td.pending_deliveries(host.root)
    assert _step(host, "child")
    assert not delivery._handle_send_message(event, host.ctx)
    assert delivery.unsaved_deferred_delivery_count(host.root) == 0
    assert retry.drain() == 1
    clock = [td._instant(attempted_at) + 119]
    monkeypatch.setattr(td, "time", SimpleNamespace(time=lambda: clock[0]))
    assert _sweep(host) == [] and td.pending_deliveries(host.root) == [before]
    clock[0] += 1
    assert _sweep(host) == [did] and len(host.frames) == len(_chat(host, event)) == 1


def test_only_the_physical_claimant_can_use_the_first_uninsured_send(host, monkeypatch):
    event = _answer(host, "child", child=True)
    assert _step(host, "child")
    assert not delivery._handle_send_message(event, host.ctx)
    assert retry.drain() == 1
    entered, release, done = Event(), Event(), []
    actual_send = message_bus.send_with_budget

    def outcome_unknown(*args, **kwargs):
        entered.set()
        assert release.wait(3)
        actual_send(*args, **kwargs)  # the sink sees it; the handler cannot attest the transport result
        raise message_bus.MessageTransportError("synthetic lost transport reply")

    monkeypatch.setattr(message_bus, "send_with_budget", outcome_unknown)
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
        duty = Thread(target=lambda: done.extend(_sweep(host)))
        duty.start()
        try:
            assert entered.wait(3)
            assert _sweep(host) == [] and not delivery._handle_send_message(dict(event), host.ctx)
            assert _chat(host, event) == []
        finally:
            release.set()
            duty.join(3)
        assert not duty.is_alive() and done == []
    assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    assert not progress_delivery.has_held()  # an unknown effect is no longer a live continuation
    assert delivery.handoff_volatile(host.root) == 0
    assert td.register_pending_delivery(host.root, event)  # a later producer copy cannot buy another send
    assert _sweep(host) == [] and not delivery._handle_send_message(dict(event), host.ctx)
    assert len(host.frames) == len(_chat(host, event)) == 1
    assert not td.already_delivered(host.root, event["delivery_id"])


def test_withdrawn_stop_in_a_stale_sweep_never_becomes_a_first_send(host):
    event = _answer(host, "project-root", text="provisional Stop")
    event.update(delivery_id="cancel:project-root:episode", role="system",
                 terminal_origin="host_notice", system_type="cancel_receipt")
    assert td.register_pending_delivery(host.root, event)
    stale, = td.pending_deliveries(host.root)
    assert _step(host, "project-root")
    assert not delivery._handle_send_message(event, host.ctx)
    write_task_result(host.root, "project-root", "completed", result="Completion won")
    assert td.withdraw_stop_episode(host.root, "project-root")
    assert retry.drain() == 1
    assert delivery.replay_deferred_deliveries(host.root, [stale], event_queue=host.wire) == []
    assert td.pending_deliveries(host.root) == [] and _chat(host, event) == []
    kept = _answer(host, "project-root", text="Completion won")
    assert delivery._handle_send_message(kept, host.ctx)
    assert len(host.frames) == len(_chat(host, kept)) == 1


def test_obsolete_main_token_cannot_replace_a_newer_owed_envelope(host, monkeypatch):
    event = _answer(host, "project-root", token="old-publication")
    assert _step(host, "project-root")

    def canonical(publication):
        token = publication["terminal_projection_token"]
        write_task_result(host.root, "project-root", "completed", result=event["text"],
                          canonical_terminal_projection={"token": token, "main_disposition": "owed"},
                          canonical_terminal_projection_ready={"token": token, "main_delivery": {"event": publication}})

    canonical(event)
    assert not delivery._handle_send_message(event, host.ctx)
    assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    newer = {**event, "terminal_projection_token": "new-publication", "task_attempt": 8}
    update = td.update_json_locked

    def replace_before_lock(path, mutate, **kwargs):
        with monkeypatch.context() as current:
            current.setattr(td, "update_json_locked", update)
            canonical(newer)
            assert td.register_pending_delivery(host.root, newer)
            return update(path, mutate, **kwargs)

    with monkeypatch.context() as racing:
        racing.setattr(td, "update_json_locked", replace_before_lock)
        assert delivery.handoff_volatile(host.root) == 1  # mismatch is neither acceptance nor proven withdrawal
    before, = td.pending_deliveries(host.root)
    assert before["terminal_projection_token"] == "new-publication" and before["task_attempt"] == 8
    assert delivery.handoff_volatile(host.root) == 0 and td.pending_deliveries(host.root) == [before]
    assert retry.drain() == 1
    delivery._handle_send_message(event, host.ctx)
    assert _chat(host, event) == [] and host.frames == []
    assert delivery._handle_send_message(newer, host.ctx)
    assert len(host.frames) == 1 and _chat(host, newer)[0]["task_attempt"] == 8


def test_superseded_outbox_disposition_retires_the_first_envelope(host):
    event = _answer(host, "project-root", text="host fault notice")
    event.update(role="system", terminal_origin="host_notice")
    assert _step(host, "project-root")
    assert not delivery._handle_send_message(event, host.ctx)
    did = event["delivery_id"]
    td.update_json_locked(td._registry_path(host.root), lambda data: {
        **data, "superseded": {did: {**td.owed_row(event), "superseded_by": "cancel:project-root:later"}},
    })
    assert retry.drain() == 1
    assert _sweep(host) == [] and delivery.unsaved_deferred_delivery_count(host.root) == 0
    delivery._handle_send_message(dict(event), host.ctx)
    assert host.frames == [] and _chat(host, event) == []


@pytest.mark.parametrize("lineage", [None, ("second-child",)], ids=["unknown", "known-sibling"])
def test_same_room_is_not_a_barrier_but_unknown_lineage_is(host, lineage):
    event = _answer(host, "second-child", child=True)
    assert _step(host, "first-child") > 0
    assert delivery._handle_send_message(event, host.ctx, progress_lineage=lineage) is (lineage is not None)
    assert bool(_chat(host, event)) is (lineage is not None)
    assert retry.drain() == 1
    assert _sweep(host) == ([event["delivery_id"]] if lineage is None else [])
    assert len(_chat(host, event)) == 1


@pytest.mark.parametrize("replay", [False, True], ids=["ordinary-put", "replay-put"])
@pytest.mark.parametrize("terminal", [False, True], ids=["taskless-notice", "terminal-lineage-unknown"])
def test_taskless_delivery_scope_survives_a_rollback_of_unrelated_progress(host, monkeypatch, terminal, replay):
    from supervisor import events

    earlier = dict(type="send_message", is_progress=True, chat_id=1, task_id="neighbor", direction="out",
                   role="assistant", text="previous step", ts="2026-01-01T00:00:01Z")
    insert = dialogue_store.insert_row

    def refuse_progress(conn, stream, seq, row, *args, **kwargs):
        inserted = insert(conn, stream, seq, row, *args, **kwargs)
        if stream == "progress":
            raise sqlite3.OperationalError("database is locked")
        return inserted

    with monkeypatch.context() as blocked:
        blocked.setattr(dialogue_store, "insert_row", refuse_progress)
        assert retry.append_quietly(host.root, "progress", earlier) is None
    assert retry.held_rows(host.root, "progress") == [earlier] and progress_rows(host.root) == []

    if terminal:
        notice = _answer(host, "unresolved")
        notice.pop("task_id")
        notice.pop("terminal_origin")  # the terminal identity still rides a legacy outbox row
    else:
        notice = dict(type="send_message", chat_id=1, role="system", system_type="project_closure",
                      text="Project closed", delivery_id="project-closure:example")
    did = notice["delivery_id"]
    host.wire.put({**earlier, "text": "next step", "ts": "2026-01-01T00:00:02Z"})
    if replay:
        monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0)
        assert td.register_pending_delivery(host.root, notice)
        assert _sweep(host) == [did]
    else:
        assert td.enqueue_terminal_delivery_outcome(host.root, notice, event_queue=host.wire) == td.ENQUEUE_QUEUED

    batch = host.wire.drain(2)
    assert [row.get("delivery_id") for row, *_ in batch] == ([None, did] if terminal else [did, None])
    assert host.wire.delivery_outstanding(did)
    for row, *_ in batch:
        if row.get("delivery_id"):
            # This is the foreground's named-delivery path, which supplies the bus's lineage policy.
            events.dispatch_event(row, host.ctx, progress_writer=object())
            host.wire.release_delivery(did)
        else:
            events.dispatch_event(row, host.ctx)
    assert not host.wire.delivery_outstanding(did)
    assert progress_rows(host.root) == []
    live_before = ["next step"] if terminal else [notice["text"], "next step"]
    assert [frame["content"] for frame in host.frames] == live_before
    step = host.frames[-1]
    assert step["is_progress"] and step["task_id"] == earlier["task_id"]
    assert not ({"row_address", "stored_history_id"} & step.keys())
    assert bool(_chat(host, notice)) is not terminal
    assert retry.drain() == 2
    assert [frame["content"] for frame in host.frames] == live_before  # persistence does not broadcast again
    # A hash-bearing final with no producer ID is still ordered by its family, but cannot
    # prove whose exact answer the transport returned. Confirm chat/live and keep emitted.
    assert _sweep(host) == []
    if terminal:
        owed, = td.pending_deliveries(host.root)
        assert owed["delivery_id"] == did and owed["emitted"]["text"] == notice["text"]
        assert not td.already_delivered(host.root, did)
        assert td.terminal_answer_receipts(host.root, "unresolved")["delivered"] == []
    assert [row["text"] for row in progress_rows(host.root)] == ["previous step", "next step"]
    live_after = [*live_before, notice["text"]] if terminal else live_before
    assert [row["text"] for row in _chat(host, notice)] == [notice["text"]]
    assert [frame["content"] for frame in host.frames] == live_after
    assert _sweep(host) == [] and [frame["content"] for frame in host.frames] == live_after


def test_captured_slot_only_extends_the_cut_by_that_slots_retained_sequence(host, monkeypatch):
    from supervisor import progress_writer

    event = _answer(host, "child", child=True)
    token = [None]
    captured = []

    def capture(root, task_ids):
        captured.append((root, task_ids))
        return lambda: token[0]

    monkeypatch.setattr(progress_writer, "capture_progress_predecessor", capture)
    assert not delivery._handle_send_message(event, host.ctx)
    assert delivery.handoff_volatile(host.root) == 0
    assert _sweep(host) == []  # R is empty, but the exact earlier slot is still active
    token[0] = _step(host, "child")
    assert _sweep(host) == []  # the very same slot now owes a real R row
    assert retry.drain() == 1
    assert _step(host, "child", line="from a later slot") > token[0]
    assert _sweep(host) == [event["delivery_id"]]
    (selected, ids), = captured
    bound = retry.dialogue_root(host.root)
    assert isinstance(selected, retry.DialogueRoot)
    assert (selected.key, selected.path, ids) == (bound.key, bound.path, ("child",))
    assert [row["text"] for row in progress_rows(host.root)] == ["earlier step"]


@pytest.mark.parametrize("insured", [False, True], ids=["uninsured-child", "insured-root"])
def test_first_live_write_proven_refused_keeps_the_envelope_without_progress(host, monkeypatch, insured):
    event = _answer(host, "project-root" if insured else "child", child=not insured)
    if insured:
        assert td.register_pending_delivery(host.root, event)
    before = td.pending_deliveries(host.root)

    def unavailable(*_args, **_kwargs):
        failed = store.StoreBusy("synthetic refusal before SQLite write", reason="contention")
        failed.rollback_confirmed = True
        raise failed

    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
        with monkeypatch.context() as blocked:
            blocked.setattr(dialogue_store, "append", unavailable)
            assert not delivery._handle_send_message(event, host.ctx)
        assert delivery.unsaved_deferred_delivery_count(host.root) == int(not insured)
        assert td.pending_deliveries(host.root) == before
        assert host.frames == [] and _chat(host, event) == []
    assert _sweep(host) == [event["delivery_id"]]
    assert len(host.frames) == len(_chat(host, event)) == 1


@pytest.mark.parametrize("insured", [False, True], ids=["insurance-refused", "insured"])
def test_buffered_first_can_retry_after_real_rollback_without_progress(host, monkeypatch, insured):
    tid = "project-root"
    event = _answer(host, tid)
    did = event["delivery_id"]
    if insured:
        assert td.register_pending_delivery(host.root, event)
    before = td.pending_deliveries(host.root)
    insert, rolled_back = dialogue_store.insert_row, []

    def unavailable(conn, stream, seq, row, *args, **kwargs):
        insert(conn, stream, seq, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == did:
            rolled_back.append(did)
            raise sqlite3.OperationalError("database is locked")  # the real append transaction rolls back

    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
        if not insured:
            with store.acquisition_budget(0):
                assert task_finalization.register_final_answer_owed(
                    {"id": tid}, event, env_drive_root=host.root) == task_finalization.OWED_UNREGISTERED
        assert task_finalization.deliver_final_message_live(host.wire, [event], tid, register=False)
        with monkeypatch.context() as blocked:
            blocked.setattr(dialogue_store, "insert_row", unavailable)
            assert not delivery._handle_send_message(host.wire.get_nowait(), host.ctx)
        host.wire.release_delivery(did)
        assert rolled_back == [did] and host.frames == [] and _chat(host, event) == []
        assert delivery.unsaved_deferred_delivery_count(host.root) == int(not insured)
        assert td.pending_deliveries(host.root) == before
        assert not delivery._handle_send_message({**event, "task_attempt": 8}, host.ctx)
        host.wire.put(dict(event))  # the producer's buffered copy owns this outstanding bus entry
        assert _sweep(host) == [] and host.frames == [] and _chat(host, event) == []
        queued = host.wire.get_nowait()
        assert host.wire.delivery_outstanding(did)
        register, registrations = td.register_pending_delivery, []

        def insurance(root, row, **kwargs):
            saved = register(root, row, **kwargs)
            if row["delivery_id"] == did and not host.frames:
                registrations.append(saved)
            return saved

        with monkeypatch.context() as physical:
            physical.setattr(td, "register_pending_delivery", insurance)
            physical.setattr(td, "record_replay_dispatch", lambda *_a, **_kw: pytest.fail("used a replay"))
            delivery._handle_send_message(queued, host.ctx)
        host.wire.release_delivery(did)
        assert registrations == ([] if insured else [False])  # refused insurance did not gate first transport
        assert [frame["content"] for frame in host.frames] == [event["text"]]
        assert len(_chat(host, event)) == 1 and td.pending_deliveries(host.root) == before
        assert not td.already_delivered(host.root, did)  # the same lock still refuses the receipt
    assert _sweep(host) == [did]  # repair the returned send's receipt without another transport
    assert delivery._handle_send_message(dict(event), host.ctx) and _sweep(host) == []
    assert len(host.frames) == len(_chat(host, event)) == 1 and td.already_delivered(host.root, did)


@pytest.mark.parametrize("child", [False, True], ids=["root", "child"])
@pytest.mark.parametrize("failure", ["rollback", "before_room_send", "cold_acquire"])
def test_proven_first_refusal_during_sweep_keeps_the_original_cut(host, monkeypatch, child, failure):
    from ouroboros import projects_registry

    tid = "child" if child else "project-root"
    event = _answer(host, tid, child=child)
    did = event["delivery_id"]
    prior = _step(host, tid)
    assert prior > 0
    effects, wakes = [], []
    retry.bind_wake(lambda: wakes.append(True))
    insert, send = dialogue_store.insert_row, message_bus.send_with_budget

    def fail_insert(conn, stream, seq, row, *args, **kwargs):
        insert(conn, stream, seq, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == did:
            effects.append("refused chat write")
            raise sqlite3.OperationalError("database is locked")  # real dialogue transaction rolls back

    def refuse_binding(root, current):
        if current:
            effects.append("refused binding")
            raise store.StoreLost("strict binding read unavailable")
        return read_binding(root, current)

    read_binding = projects_registry._map
    log_chat, connection = message_bus.log_chat, store.connection

    def cold_connection(path, *args, **kwargs):
        if path == dialogue_store.path(host.root) and kwargs.get("opener") is not None:
            effects.append("refused lease")
            raise sqlite3.OperationalError("database is locked")  # the opener has not yielded a lease
        return connection(path, *args, **kwargs)

    def chat_with_cold_refusal(*args, **kwargs):
        with monkeypatch.context() as cold:
            cold.setattr(store, "connection", cold_connection)
            return log_chat(*args, **kwargs)

    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
        if not child:
            with store.acquisition_budget(0):
                assert task_finalization.register_final_answer_owed(
                    {"id": tid}, event, env_drive_root=host.root) == task_finalization.OWED_UNREGISTERED
        host.wire.put(event)
        assert not delivery._handle_send_message(host.wire.get_nowait(), host.ctx)
        host.wire.release_delivery(did)
        assert _sweep(host) == [] and effects == []
        assert retry.drain() == 1
        assert _step(host, tid, line="later step") > prior  # the later step must not move the cut
        wakes.clear()
        with monkeypatch.context() as blocked:
            if failure == "rollback":
                blocked.setattr(dialogue_store, "insert_row", fail_insert)
            elif failure == "before_room_send":
                blocked.setattr(projects_registry, "_map", refuse_binding)
            else:
                blocked.setattr(message_bus, "log_chat", chat_with_cold_refusal)
            assert _sweep(host) == []
        assert effects == [{"rollback": "refused chat write", "before_room_send": "refused binding",
                            "cold_acquire": "refused lease"}[failure]]
        assert wakes == [] and host.frames == [] and _chat(host, event) == []
        assert delivery.unsaved_deferred_delivery_count(host.root) == 1
        assert td.pending_deliveries(host.root) == []

    def recovered(*args, **kwargs):
        effects.append("sent")
        assert [row["text"] for row in progress_rows(host.root)] == ["earlier step"]
        return send(*args, **kwargs)

    monkeypatch.setattr(message_bus, "send_with_budget", recovered)
    assert _sweep(host) == [did]  # the very next ordinary sweep, with both faults gone
    assert delivery._handle_send_message(dict(event), host.ctx)
    assert _sweep(host) == [] and effects.count("sent") == 1
    assert len(host.frames) == len(_chat(host, event)) == 1
    assert td.already_delivered(host.root, did) and delivery.unsaved_deferred_delivery_count(host.root) == 0


def test_unknown_uninsured_live_write_keeps_its_disposition_without_polling_or_resending(host, monkeypatch):
    from ouroboros import terminal_outbox

    event = _answer(host, "project-root")
    did = event["delivery_id"]
    companions = _bundle(event)
    append, retain, waits = dialogue_store.append, terminal_outbox.retain_unconfirmed_first, []

    def interrupted(root, stream, row, *args, **kwargs):
        receipt = append(root, stream, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == did:
            raise store.StoreLost("chat COMMIT returned no usable confirmation")
        return receipt

    def disposition_write(root, unsaved):
        waits.append(store.bounded_wait(4.0))
        return retain(root, unsaved)

    monkeypatch.setattr(terminal_outbox, "retain_unconfirmed_first", disposition_write)
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
        with store.acquisition_budget(0):
            assert task_finalization.register_final_answer_owed(
                {"id": "project-root"}, event, env_drive_root=host.root) == task_finalization.OWED_UNREGISTERED
        with monkeypatch.context() as blocked:
            blocked.setattr(dialogue_store, "append", interrupted)
            assert not delivery._handle_send_message(dict(event), host.ctx)  # no earlier progress
        waits.clear()
        assert td.pending_deliveries(host.root) == [] and _sweep(host) == []
        assert waits == [0.0]  # one look per pass, without waiting for the busy outbox
        assert delivery.unsaved_deferred_delivery_count(host.root) == 1
        assert not progress_delivery.has_held()
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
    with monkeypatch.context() as stranded:
        stranded.setattr(progress_delivery, "_probe", lambda *_: pytest.fail("inert disposition polled as a fence"))
        stranded.setattr(progress_delivery, "handoff_volatile", lambda *_a, **_k: pytest.fail("saved only at exit"))
        assert _sweep(host) == []  # the next ordinary pass saves the disposition and owes its rows, sending nothing
        assert waits == [0.0, 0.0] and delivery.unsaved_deferred_delivery_count(host.root) == 0
        assert not delivery._handle_send_message(dict(event), host.ctx)
    assert host.frames == [] and [row["text"] for row in _chat(host, event)] == [event["text"]]
    assert td.register_pending_delivery(host.root, event)  # cannot reopen a persisted unknown first attempt
    progress_delivery._unconfirmed.clear()  # a successor only has the durable record
    assert not delivery._handle_send_message(dict(event), host.ctx)
    assert [row["delivery_id"] for row in td.pending_deliveries(host.root)] == [row["delivery_id"] for row in companions]
    _deliver_bundle(host, companions)
    assert not td.already_delivered(host.root, did)
    assert [row["text"] for row in _chat(host, event)] == [event["text"]]
    kept = td._read_registry(host.root)["exhausted"][did]
    assert kept["reason"] == "first_send_unconfirmed" and kept["text"] == event["text"]


@pytest.mark.parametrize("boundary", ["register", "send"])
def test_completion_between_stop_probe_and_effect_withdraws_the_volatile_stop(host, monkeypatch, boundary):
    event = _answer(host, "project-root", text="provisional Stop")
    event.update(delivery_id="cancel:project-root:episode", role="system",
                 terminal_origin="host_notice", system_type="cancel_receipt")
    did = event["delivery_id"]
    write_task_result(host.root, "project-root", "running", cancel_receipt={"delivery_id": did})
    assert _step(host, "project-root")
    assert not delivery._handle_send_message(dict(event), host.ctx)
    assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    assert retry.drain() == 1
    crossed = []

    def complete():
        crossed.append(True)
        write_task_result(host.root, "project-root", "completed", result="Completion won",
                          cancel_receipt={"delivery_id": did})
        assert td.withdraw_stop_episode(host.root, "project-root")
        assert td.pending_deliveries(host.root) == []

    update = td.update_json_locked
    resolve = delivery._bound_project_chat_id

    def before_register(path, mutate, **kwargs):
        assert td.pending_deliveries(host.root) == []  # the claimant has already read absence
        monkeypatch.setattr(td, "update_json_locked", update)
        complete()
        return update(path, mutate, **kwargs)

    def before_send(*args):
        assert [row["delivery_id"] for row in td.pending_deliveries(host.root)] == [did]
        monkeypatch.setattr(delivery, "_bound_project_chat_id", resolve)
        complete()
        return resolve(*args)

    if boundary == "register":
        monkeypatch.setattr(td, "update_json_locked", before_register)
    else:
        monkeypatch.setattr(delivery, "_bound_project_chat_id", before_send)
    assert _sweep(host) == [] and crossed == [True]
    assert td.pending_deliveries(host.root) == [] and _chat(host, event) == [] and host.frames == []
    assert delivery.unsaved_deferred_delivery_count(host.root) == 0
    assert not delivery._handle_send_message(dict(event), host.ctx) and _sweep(host) == []


def test_returned_stop_keeps_receipt_when_completion_withdraws_its_debt(host, monkeypatch):
    tid, did = "project-root", "cancel:project-root:episode"
    event = _answer(host, tid, text="provisional Stop")
    event.update(delivery_id=did, role="system", terminal_origin="host_notice", system_type="cancel_receipt")
    write_task_result(host.root, tid, "running", cancel_receipt={"delivery_id": did})
    assert _step(host, tid)
    assert not delivery._handle_send_message(dict(event), host.ctx)
    assert retry.drain() == 1
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0), monkeypatch.context() as blocked:
        blocked.setattr(delivery, "_register_delivered", lambda *_a, **_kw: False)
        assert _sweep(host) == [] and len(host.frames) == len(_chat(host, event)) == 1
    write_task_result(host.root, tid, "completed", cancel_receipt={"delivery_id": did})
    assert td.withdraw_stop_episode(host.root, tid)
    assert td.pending_deliveries(host.root) == [] and not td.already_delivered(host.root, did)
    assert delivery.handoff_volatile(host.root) == 0
    owed, = td.pending_deliveries(host.root)
    assert owed["delivery_id"] == did and owed["emitted"]["text"] == event["text"]
    assert _sweep(host) == [did] and td.already_delivered(host.root, did)
    assert len(host.frames) == len(_chat(host, event)) == 1 and _sweep(host) == []


def test_registered_original_keeps_one_first_send_after_the_progress_cut(host, monkeypatch):
    event = _answer(host, "child", child=True)
    did = event["delivery_id"]
    assert td.register_pending_delivery(host.root, event) and _step(host, "child")
    assert not delivery._handle_send_message(event, host.ctx)
    clock = td.pending_deliveries(host.root)
    assert retry.drain() == 1

    def unexpected(*_a, **_k):
        pytest.fail("the original must not use the replay claim")

    monkeypatch.setattr(td, "record_replay_dispatch", unexpected)
    with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
        assert _sweep(host) == []  # transport returned, only the acknowledgement was refused
        assert td.pending_deliveries(host.root) == clock
        assert len(host.frames) == len(_chat(host, event)) == 1
        assert _sweep(host) == [] and len(host.frames) == 1
    assert _sweep(host) == [did] and td.already_delivered(host.root, did)
    assert len(host.frames) == 1 and not td.pending_deliveries(host.root)


def test_fresh_registered_stop_busy_lookup_does_not_lose_its_first_send(host, monkeypatch):
    event = _answer(host, "project-root", text="Stop receipt")
    did = "cancel:project-root:episode"
    event.update(delivery_id=did, role="system", system_type="cancel_receipt", terminal_origin="host_notice")
    write_task_result(host.root, "project-root", "cancelled", cancel_receipt={"delivery_id": did})
    assert td.register_pending_delivery(host.root, event)
    clock = td.pending_deliveries(host.root)
    faults = []

    def busy(*_a, **_kw):
        faults.append(True)
        raise store.StoreBusy("current result row is briefly unavailable")

    monkeypatch.setattr(td, "_replay_due", lambda *_a, **_kw: False)
    with monkeypatch.context() as blocked:
        blocked.setattr("ouroboros.task_results.load_task_result", busy)
        assert not delivery._handle_send_message(event, host.ctx)
        assert faults and not host.frames and td.pending_deliveries(host.root) == clock
    assert _sweep(host) == [did] and td.already_delivered(host.root, did)
    assert len(host.frames) == len(_chat(host, event)) == 1


def test_registered_held_answer_keeps_emitted_and_the_bundle_before_the_split(host, monkeypatch):
    from ouroboros.terminal_outbox import read_emitted_answer

    event = _answer(host, "child", child=True)
    did = event["delivery_id"]
    event["terminal_custody_notice"] = "A delegated run remains open."
    event[delivery.RETAINED_WORK_FIELD] = {"id": "retained-work:turn:one", "text": "Work was kept."}
    custody_id = f"{did}:custody_notice"
    expected = [
        (did, event["text"], "assistant"),
        (custody_id, event["terminal_custody_notice"], "system"),
        ("retained-work:turn:one", event[delivery.RETAINED_WORK_FIELD]["text"], "system"),
    ]
    assert td.register_pending_delivery(host.root, event) and _step(host, "child")
    before, = td.pending_deliveries(host.root)
    assert not delivery._handle_send_message(dict(event), host.ctx)
    assert _sweep(host) == [] and not host.frames
    assert retry.drain() == 1

    register = td.register_pending_delivery
    split = []

    def block_first_companion(root, row, **kwargs):
        if row["delivery_id"] != custody_id:
            return register(root, row, **kwargs)
        with store.name_lock(root, "terminal_deliveries.json.lock", timeout_sec=0), store.acquisition_budget(0):
            saved = register(root, row, **kwargs)
        split.append(saved)
        return saved

    with monkeypatch.context() as crash:
        crash.setattr(td, "register_pending_delivery", block_first_companion)
        assert _sweep(host) == []
    assert split == [False]
    owed, = td.pending_deliveries(host.root)
    emitted = owed["emitted"]
    assert owed["delivery_id"] == did and owed["registered_at"] == before["registered_at"]
    assert owed["dispatch_attempts"] == 0 and not owed.get("delivery_deferred")
    assert emitted["text"] == event["text"] and emitted["chat_id"] == 1
    assert [(row["delivery_id"], row["text"], row["role"])
            for row in delivery.bundled_rows(owed)[1]] == expected[1:]
    assert td.terminal_answer_receipts(host.root, "child")["delivered"] == []
    assert len(_chat(host, event)) == 1 and len(host.frames) == 1

    delivery._DELIVERED_MESSAGE_IDS.clear()
    delivery._DEFERRED_DELIVERIES.clear()
    progress_delivery._fences.clear()
    monkeypatch.setattr(td, "time", SimpleNamespace(time=lambda: td._instant(before["registered_at"])))
    assert _sweep(host) == [did] and host.wire.qsize() == 0  # too young to dispatch a lost send
    receipt, = td.terminal_answer_receipts(host.root, "child")["delivered"]
    assert (receipt["sent_at"], receipt["chat_id"], receipt["task_attempt"]) == (emitted["sent_at"], 1, 7)
    recovered = read_emitted_answer(host.root, "child", receipt)
    assert recovered["text"] == event["text"] and recovered["terminal_origin"] == "model_final"
    registry = td._read_registry(host.root)
    assert sorted(registry["delivered"]) == sorted(row[0] for row in expected)
    assert not registry["pending"]
    assert delivery._handle_send_message(dict(event), host.ctx)  # a late copy cannot replace the receipt
    assert _sweep(host) == [] and td._read_registry(host.root) == registry
    assert [(frame["delivery_id"], frame["content"], frame["role"]) for frame in host.frames] == expected
    assert all(len(_chat(host, {"delivery_id": key})) == 1 for key, _, _ in expected)


@pytest.mark.parametrize("held", [True, False], ids=["held-replay", "unfenced-replay"])
def test_returned_charged_replay_hands_off_exact_receipt_before_restart(host, monkeypatch, held):
    from contextlib import ExitStack
    from ouroboros.terminal_outbox import read_emitted_answer

    tid = "child" if held else "project-root"
    event = _answer(host, tid, child=held)
    did = event["delivery_id"]
    event["presence_delivery"] = {"outcome": "sent", "text": "the separately delivered conversation copy"}
    assert td.register_pending_delivery(host.root, {**event, "delivery_deferred": True})
    before, = td.pending_deliveries(host.root)
    if held:
        assert _step(host, tid)
        assert not delivery._handle_send_message({**event, "_delivery_replay": True}, host.ctx)
        assert retry.drain() == 1
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
    bridge = message_bus.get_bridge()
    send = bridge.send_message
    physical = []

    def return_with_contended_ack(*args, **kwargs):
        physical.append(td.pending_deliveries(host.root)[0]["dispatch_attempts"])
        receipt = send(*args, **kwargs)
        contention.enter_context(store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0))
        return receipt

    # The transport and its history both succeeded; start contention only AFTER the charged send,
    # so the emitted update and strict ACK are the two refused writes.
    with ExitStack() as contention, monkeypatch.context() as sending:
        sending.setattr(bridge, "send_message", return_with_contended_ack)
        assert _sweep(host) == [] and physical == [1]
        tried, = td.pending_deliveries(host.root)
        assert tried["dispatch_attempts"] == 1 and not tried.get("emitted")
        assert not td.already_delivered(host.root, did)
        assert delivery.unsaved_deferred_delivery_count(host.root) == 1
        assert delivery.handoff_volatile(host.root) == 1  # the exit attempt also keeps custody under contention

    assert delivery.handoff_volatile(host.root) == 0  # directly from the shutdown owner, no intervening sweep
    saved, = td.pending_deliveries(host.root)
    assert {k: saved[k] for k in ("registered_at", "last_replay_at", "dispatch_attempts")} == {
        "registered_at": before["registered_at"], "last_replay_at": tried["last_replay_at"], "dispatch_attempts": 1}
    emitted = saved["emitted"]
    assert (emitted["text"], emitted["task_attempt"], emitted["chat_id"]) == (event["text"], 7, 1)
    assert emitted["presence_delivery"] == event["presence_delivery"]
    progress_delivery._fences.clear()
    delivery._DELIVERED_MESSAGE_IDS.clear()
    delivery._DEFERRED_DELIVERIES.clear()
    with monkeypatch.context() as restarted:
        restarted.setattr(bridge, "send_message", lambda *_a, **_kw: pytest.fail("receipt repair cannot resend"))
        assert _sweep(host) == [did] and _sweep(host) == []
    receipt, = td.terminal_answer_receipts(host.root, tid)["delivered"]
    source = read_emitted_answer(host.root, tid, receipt)
    assert {k: source[k] for k in ("text", "presence_delivery", "sent_at", "task_attempt", "chat_id")} == {
        k: emitted[k] for k in ("text", "presence_delivery", "sent_at", "task_attempt", "chat_id")}
    assert len(host.frames) == len(_chat(host, event)) == 1 and host.wire.qsize() == 0


@pytest.mark.parametrize("held", [True, False], ids=["held-first", "direct-first"])
def test_known_transport_refusal_at_the_first_send_keeps_registered_retry_clock(host, monkeypatch, held):
    event = _answer(host, "child", child=True)
    did = event["delivery_id"]
    event["terminal_custody_notice"] = "A separate custody fact."
    companion, = delivery.bundled_rows(event)[1]
    assert td.register_pending_delivery(host.root, event)
    before, = td.pending_deliveries(host.root)
    if held:
        assert _step(host, "child") and not delivery._handle_send_message(event, host.ctx)
        assert retry.drain() == 1
    bridge = message_bus.get_bridge()
    send = bridge.send_message
    entries = []

    def refuse_once(*args, **kwargs):
        if dict(kwargs.get("progress_meta") or {}).get("delivery_id") == did:
            entries.append(True)
            assert len(_chat(host, event)) == 1  # log_chat returned before the live transport's real refusal
            if len(entries) == 1:
                return False, "known transport refusal"
        return send(*args, **kwargs)

    monkeypatch.setattr(bridge, "send_message", refuse_once)
    clock = [td._instant(before["registered_at"]) + td._REPLAY_MIN_AGE_SEC - 1]
    monkeypatch.setattr(td, "time", SimpleNamespace(time=lambda: clock[0]))
    if not held:
        assert not delivery._handle_send_message(dict(event), host.ctx)
    assert _sweep(host) == [] and entries == [True]
    owed, = td.pending_deliveries(host.root)
    assert owed["delivery_id"] == did and owed["registered_at"] == before["registered_at"]
    assert owed["dispatch_attempts"] == 0 and owed["transport_failed"] is True and not owed.get("emitted")
    assert len(_chat(host, companion)) == 1  # independent fact can speak after the required answer row
    assert _sweep(host) == [] and not delivery._handle_send_message(dict(event), host.ctx) and entries == [True]
    if not held:
        progress_delivery._fences.clear()  # the durable fact alone bars another free first send
        assert not delivery._handle_send_message(dict(event), host.ctx) and entries == [True]
    clock[0] += 1
    assert _sweep(host) == [did] and entries == [True, True]
    assert len(_chat(host, event)) == len(_chat(host, companion)) == 1 and td.already_delivered(host.root, did)


def _prior_stop_stored(row):
    """Only the reachable branch of a2b4b6d::host_notice.stored for a Stop (code-less notice)."""
    assert not (row.get("notice") or {}).get("code")
    return {}


def _prior_stop_view(row, **_kwargs):
    """Only the reachable old view: no notice when there is no code."""
    assert not (row.get("notice") or {}).get("code")
    return {}


def test_stop_receipt_replays_through_prior_ingress_without_another_history_row(host, monkeypatch):
    from ouroboros import host_notice, owner_stop_receipt, task_store
    from ouroboros.chat_references import projection_fields
    from supervisor import message_ingress

    tid, preview = "stop-replay", "Synthetic author's saved words.\n\n⚠️ A literal mark in the saved paragraph."
    write_task_result(host.root, tid, "cancelled", chat_id=1, result=preview)
    event = td.build_unreviewed_salvage_event(host.root, {"chat_id": 1}, tid, outcome="stopped",
                                             settled_status="cancelled", salvaged_text=preview)
    did = event["delivery_id"]
    assert td.register_pending_delivery(host.root, event)
    bridge = message_bus.get_bridge()
    send = bridge.send_message
    attempts = []

    def refuse_after_append(*args, **kwargs):
        if (kwargs.get("progress_meta") or {}).get("delivery_id") == did:
            attempts.append(kwargs["ts"])
            if len(attempts) == 1:
                assert len(_chat(host, event)) == 1
                return False, "known transport refusal after the chat append"
        return send(*args, **kwargs)

    monkeypatch.setattr(bridge, "send_message", refuse_after_append)
    delivery._handle_send_message(dict(event), host.ctx)
    first, = _chat(host, event)
    owed, = td.pending_deliveries(host.root)
    assert attempts == [event["ts"]] and not host.frames and owed["transport_failed"] is True
    assert first["text"] == event["text"] and preview in first["text"]
    assert "notice" not in first
    calls, display = [], task_store.display_documents

    def read_page(root, ids):
        calls.append(set(ids))
        return display(root, ids)

    wrong_room = {**first, "chat_id": 2}
    wrong_id = {**first, "delivery_id": "a-different-delivery"}
    with monkeypatch.context() as page:
        page.setattr(task_store, "display_documents", read_page)
        saved = owner_stop_receipt.saved_notices(host.root, [first, first, wrong_id, wrong_room])
    assert calls == [{tid}]
    projected = host_notice.view(first, drive_root=host.root, lang="en", stop_notices=saved)
    assert projected == event["progress_meta"]
    for other in (wrong_id, wrong_room, {**first, "text": first["text"] + " "}):
        assert host_notice.view(other, drive_root=host.root, lang="en", stop_notices=saved) == {}

    # An archived dialogue can outlive the result. An absent or unreadable result
    # supplies no projection and never makes the English row or its address unavailable.
    with monkeypatch.context() as page:
        page.setattr(task_store, "display_documents", lambda *_a: {})
        assert owner_stop_receipt.saved_notices(host.root, [first]) == {}
        def unavailable(*_a):
            raise store.StoreBusy("display view unavailable")
        page.setattr(task_store, "display_documents", unavailable)
        assert owner_stop_receipt.saved_notices(host.root, [first]) == {}
    assert owner_stop_receipt.saved_notices(host.root, [first]) == saved, "a later readable page recovers its notice"
    addr = projection_fields(first)["row_address"]
    assert addr.startswith("row:1@")

    delivery._DELIVERED_MESSAGE_IDS.clear()
    delivery._DEFERRED_DELIVERIES.clear()
    progress_delivery._fences.clear()
    monkeypatch.setattr(td, "time", SimpleNamespace(time=lambda: td._instant(owed["registered_at"]) + 3601))
    with monkeypatch.context() as previous_generation:
        # The old normalization/projection replace the two generation-sensitive functions only;
        # the sender, outbox replay and indexed append path execute their real implementations.
        previous_generation.setattr(message_ingress.host_notice, "stored", _prior_stop_stored)
        previous_generation.setattr(host_notice, "view", _prior_stop_view)
        assert _sweep(host) == [did]
        if not td.already_delivered(host.root, did):
            queued = host.wire.get_nowait()
            assert queued["delivery_id"] == did and queued["_delivery_replay"] is True
            assert delivery._handle_send_message(queued, host.ctx)
            host.wire.release_delivery(did)

    assert attempts == [event["ts"], event["ts"]] and td.already_delivered(host.root, did)
    after, = _chat(host, event)
    assert after == first, "one canonical row and all original fields, including any unread stamp"
    assert projection_fields(after)["row_address"] == addr
    [frame] = host.frames
    assert frame["content"] == event["text"] and frame["row_address"] == addr and "notice" not in frame
    td.record_cancel_receipt_delivery(host.root, tid, did, 2, strict=True)
    assert owner_stop_receipt.saved_notices(host.root, [after, wrong_room]) == {
        owner_stop_receipt.saved_notice_key(wrong_room): projected["notice"]}


@pytest.mark.parametrize(("lane", "later_session"), [("cascade", "first"), ("miss", "first"), ("cascade", "next")],
                         ids=["cascade", "miss", "cascade-after-a-planned-restart"])
def test_a_rebuilt_stop_is_sent_and_replayed_as_the_row_it_owes(host, monkeypatch, lane, later_session):
    """Each real caller owes one build of a Stop and queues another, and a watchdog pass builds two more. Every build
    here has its own time and words, so sending any but the owed one leaves the replay a second chat row to store."""
    from ouroboros import host_notice, owner_stop_receipt
    from ouroboros.cancel_intents import SCOPE_CASCADE, request_cancel
    from supervisor import workers

    tid, state = "stop-built-twice", {"owner_id": 1, "session_id": "first"}
    write_task_result(host.root, tid, "running", chat_id=1, result="Working.")
    request = request_cancel(host.root, tid, scope=SCOPE_CASCADE)["request_id"]
    stored = write_task_result(host.root, tid, "cancelled", chat_id=1, result="Stopped.")
    did = f"{'cascade' if lane == 'cascade' else 'cancel'}:{tid}:{request}"
    ticks, kept = count(), count(1)
    monkeypatch.setattr(td, "utc_now_iso", lambda: f"2026-01-01T00:00:01.{next(ticks):06}Z")
    monkeypatch.setattr(td, "rescued_files_fact", lambda *_a: {"state": "positive", "count": next(kept)})
    monkeypatch.setattr(message_bus, "load_state", lambda: dict(state))
    monkeypatch.setattr(workers, "get_event_q", lambda **_kw: host.wire)
    bridge = message_bus.get_bridge()
    send, sent = bridge.send_message, []

    def refuse_first(chat_id, text, **kwargs):
        if (kwargs.get("progress_meta") or {}).get("delivery_id") == did:
            sent.append((chat_id, text, kwargs["ts"]))
            if len(sent) == 1:
                return False, "known transport refusal after the chat append"
        return send(chat_id, text, **kwargs)

    monkeypatch.setattr(bridge, "send_message", refuse_first)

    def deliver():
        if lane == "cascade":
            return td.deliver_cascade_summary(host.root, tid, {"chat_id": 1}, {})
        return td.deliver_miss_lane_outcome(host.root, host.root, stored, tid, "cancelled", event_queue=host.wire)

    def shown(row):
        saved = owner_stop_receipt.saved_notices(host.root, [row])
        return host_notice.view(row, drive_root=host.root, lang="en", stop_notices=saved)

    for _pass in range(2):  # the watchdog's pass finds the refused Stop still owed; its copy waits for the retry clock
        assert deliver()
        delivery._handle_send_message(host.wire.get_nowait(), host.ctx)
        host.wire.release_delivery(did)
    (owed,), (row,) = td.pending_deliveries(host.root), _chat(host, {"delivery_id": did})
    assert owed["transport_failed"] is True and row["session_id"] == "first" and host.frames == []

    delivery._DELIVERED_MESSAGE_IDS.clear()
    delivery._DEFERRED_DELIVERIES.clear()
    progress_delivery._fences.clear()
    state["session_id"] = later_session
    monkeypatch.setattr(td, "time", SimpleNamespace(time=lambda: td._instant(owed["registered_at"]) + 3601))
    assert _sweep(host) == [did] and td.already_delivered(host.root, did)
    assert _chat(host, owed) == [row], "the replay finds the row its first send stored"
    assert sent == [(1, owed["text"], owed["ts"])] * 2 and [frame["content"] for frame in host.frames] == [row["text"]]
    assert shown(row) == owed["progress_meta"]
    assert deliver() and host.wire.qsize() == 0  # a later pass says nothing and keeps the sent row's notice
    assert shown(row) == owed["progress_meta"]


def test_a_run_disclosure_built_again_is_queued_as_the_row_it_owes(host):
    """A later pass over a failed task names fewer open runs under the same id; its copy is the row already owed."""
    tid, queued = "runs-still-open", []
    stored = write_task_result(host.root, tid, "failed", chat_id=1, result="Synthetic failure.")
    for runs in (["run-a", "run-b"], ["run-b"]):
        assert td.deliver_miss_lane_outcome(host.root, host.root, stored, tid, "failed", event_queue=host.wire,
                                            unreconciled_runs=runs)
        queued.append(host.wire.get_nowait())
    assert queued[1] == queued[0] and "run-a" in queued[1]["progress_meta"]["notice"]["details"]


def test_rebuilt_stop_does_not_attach_new_words_to_an_earlier_owed_receipt(host):
    from ouroboros.task_results import load_task_result

    tid, did = "stop-previous-words", "cancel:stop-previous-words:press-specimen"
    write_task_result(host.root, tid, "cancelled", chat_id=1, result="Stopped.")
    owed = {"type": "send_message", "chat_id": 1, "task_id": tid, "system_type": "cancel_receipt", "role": "system",
            "text": "A previously owed English stop receipt.", "delivery_id": did, "ts": "2026-01-01T00:00:03Z"}
    assert td.register_pending_delivery(host.root, owed)
    rebuilt = td.build_unreviewed_salvage_event(host.root, {"chat_id": 1}, tid, outcome="stopped", delivery_id=did)
    assert (rebuilt["text"], rebuilt["ts"]) == (owed["text"], owed["ts"])
    assert "progress_meta" not in rebuilt
    assert "presentation" not in load_task_result(host.root, tid)["cancel_receipt"]


def test_only_a_named_stop_or_wrap_up_answers_as_stored_from_another_session(host):
    """A planned Restart starts a new session before it replays what it owes; every other row still compares its own."""
    stop = {"chat_id": 1, "direction": "system", "type": "cancel_receipt", "task_id": "root", "text": "Stopped.",
            "delivery_id": "cancel:root:one", "session_id": "first"}
    unnamed = {key: value for key, value in stop.items() if key != "delivery_id"}
    final = {**stop, "direction": "out", "type": "", "delivery_id": "final:root:one"}
    wrap_up = {**stop, "type": "custody_notice", "text": "Work saved at Wrap up:", "card_row": "timeline",
               "delivery_id": "cascade:root:one:retained_work"}
    unnamed_wrap_up = {key: value for key, value in wrap_up.items() if key != "delivery_id"}
    cases = [(stop, {}, True), (unnamed, {}, False), (final, {}, False),
             (stop, {"text": "Other words."}, False), (stop, {"delivery_id": "cancel:root:two"}, False),
             (wrap_up, {}, True), (unnamed_wrap_up, {}, False), (wrap_up, {"text": "Other work saved:"}, False),
             (wrap_up, {"delivery_id": "cascade:root:two:retained_work"}, False),
             ({**wrap_up, "delivery_id": "final:root:one:custody_notice"}, {}, False),
             ({**wrap_up, "type": "evolution_cleanup"}, {}, False), ({**wrap_up, "direction": "out"}, {}, False)]
    for index, (row, change, same) in enumerate(cases):
        row = {**row, "ts": f"2026-01-01T00:00:{10 + index}Z"}
        first = dialogue_store.append(host.root, "chat", row, idempotent=True)
        again = dialogue_store.append(host.root, "chat", {**row, "session_id": "next", **change}, idempotent=True)
        assert (again.duplicate, again.seq == first.seq) == (same, same), index
        assert again.row["session_id"] == ("first" if same else "next"), index


@pytest.mark.parametrize("later_session", ["first", "next"], ids=["same-session", "after-a-planned-restart"])
def test_a_refused_wrap_up_row_is_replayed_as_the_row_its_first_send_stored(host, monkeypatch, later_session):
    """After storing the separate Wrap up row, the transport refuses it; the next send finds that same stored row."""
    from ouroboros.chat_references import projection_fields

    tid, state = "wrap-refused", {"owner_id": 1, "session_id": "first"}
    monkeypatch.setattr(message_bus, "load_state", lambda: dict(state))
    event, _audit = _wrapped_answer(host, tid)
    event["terminal_custody_notice"] = "A delegated run remains open."
    answer, (custody, companion) = delivery.bundled_rows(event)
    did = companion["delivery_id"]
    assert td.register_pending_delivery(host.root, event)
    bridge = message_bus.get_bridge()
    send, refused = bridge.send_message, []

    def refuse_first(*args, **kwargs):
        if (kwargs.get("progress_meta") or {}).get("delivery_id") == did and not refused:
            (stored,) = _chat(host, companion)  # required history is already on disk at this boundary
            refused.append(stored)
            return False, "known transport refusal after the chat append"
        return send(*args, **kwargs)

    monkeypatch.setattr(bridge, "send_message", refuse_first)
    assert delivery._handle_send_message(dict(event), host.ctx)
    (owed,), (row,) = td.pending_deliveries(host.root), refused
    assert owed["delivery_id"] == did and owed["transport_failed"] is True
    assert owed["progress_meta"]["terminal_receipt"] == "retained_work" and "terminal_receipt" not in row
    assert (row["session_id"], row["type"], row["card_row"], row["card_row_id"]) == ("first", "custody_notice", "timeline", did)

    delivery._DELIVERED_MESSAGE_IDS.clear()
    delivery._DEFERRED_DELIVERIES.clear()
    progress_delivery._fences.clear()
    state["session_id"] = later_session
    monkeypatch.setattr(td, "time", SimpleNamespace(time=lambda: td._instant(owed["registered_at"]) + 3601))
    assert _sweep(host) == [did] and td.already_delivered(host.root, did)
    assert _chat(host, companion) == [row], "the replay finds the row its first send stored"
    assert [len(_chat(host, sent)) for sent in (answer, custody)] == [1, 1]
    assert [frame["delivery_id"] for frame in host.frames] == [sent["delivery_id"] for sent in (answer, custody, companion)]
    assert host.frames[-1]["row_address"] == projection_fields(row)["row_address"]

    # The same words, room and time under a later Stop's id are that Stop's own row.
    later = {**companion, "delivery_id": f"cascade:{tid}:press-2:retained_work"}
    later["progress_meta"] = {**companion["progress_meta"], "card_row_id": later["delivery_id"]}
    assert delivery._handle_send_message(later, host.ctx)
    assert [kept["session_id"] for kept in _chat(host, later)] == [later_session] and _chat(host, companion) == [row]


def test_wrap_up_has_its_own_projection_without_changing_the_card_row(host):
    from ouroboros import host_notice, owner_stop_receipt

    tid = "wrap-replay"
    event, audit = _wrapped_answer(host, tid)
    event["progress_meta"] = host_notice.fields("answer_notice")
    answer, (companion,) = delivery.bundled_rows(event)
    assert answer["progress_meta"] == event["progress_meta"]
    assert companion["delivery_id"] == companion["progress_meta"]["card_row_id"] == f"cascade:{tid}:press-1:retained_work"
    assert companion["system_type"] == "custody_notice" and companion["progress_meta"]["card_row"] == "timeline"
    assert companion["text"] == owner_stop_receipt.receipt_text(audit, owner_row=True)
    notice = companion["progress_meta"]["notice"]
    assert host_notice.lines_text(notice["lines"]) == companion["text"]
    assert any(part.get("template") == "{note}" and part.get("values") == {"note": "Synthetic host fact {x}."}
               for line in notice["lines"] if isinstance(line, list) for part in line)
    assert host_notice.stored(companion["progress_meta"]) == {}
    canonical = {**companion, "direction": "system"}
    saved = owner_stop_receipt.saved_notices(host.root, [canonical])
    assert host_notice.view(canonical, drive_root=host.root, lang="en", stop_notices=saved) == {"notice": notice}


def test_child_ending_retries_after_registry_read_and_publication_errors(host, monkeypatch):
    event = _answer(host, "child", child=True)
    did = event["delivery_id"]
    assert td.register_pending_delivery(host.root, event) and _step(host, "child")
    assert not delivery._handle_send_message(event, host.ctx)
    publications = []

    def publish(disposition, **_kwargs):
        publications.append(disposition)
        if len(publications) == 1:
            raise RuntimeError("the child's ending still owes publication")
        return True

    assert progress_delivery.follow_child_answer(host.root, "child", did, {"task_attempt": 7}, publish)
    assert retry.drain() == 1

    def unreadable(_root):
        raise OSError("child continuation cannot read the outbox")

    with monkeypatch.context() as missing:
        missing.setattr(progress_delivery, "_read_registry", unreadable)
        assert _sweep(host) == [did] and publications == []
    assert _sweep(host) == [] and publications == [{}]
    assert _sweep(host) == [] and publications == [{}, {}]
    assert _sweep(host) == [] and publications == [{}, {}]
    assert len(host.frames) == len(_chat(host, event)) == 1 and not progress_delivery.has_held()


@pytest.mark.parametrize("copy", ["intact", "replaced"])
@pytest.mark.parametrize("continuation", ["held-ending", "restart"])
def test_child_ending_names_the_saved_copy_only_after_its_bytes_match(host, monkeypatch, continuation, copy):
    from ouroboros import confined_files
    from supervisor import events_task_done

    event = _answer(host, "child", child=True)
    did, tid = event["delivery_id"], event["task_id"]
    custody, _ = _bundle(event)
    ending = {"task_attempt": event["task_attempt"], "chat_id": event["chat_id"]}
    if continuation == "restart":
        event["child_completion"] = ending  # the exit handoff's stamp: a new process has only the outbox row
    assert td.register_pending_delivery(host.root, event)
    progress_delivery.close_unconfirmed(progress_delivery.delivery_key(host.root, event), event)
    saved = td._read_registry(host.root)["exhausted"][did]["preserved_path"]
    assert saved.endswith(".undelivered.txt") and Path(saved).read_text(encoding="utf-8") == event["text"]
    if copy == "replaced":
        # One copy file per task: the same task's exhausted companion rewrites it before the ending reads it.
        td._retire_exhausted(host.root, [custody], may_send=lambda: False)
        assert Path(saved).read_text(encoding="utf-8") == custody["text"]
    opened, open_file = [], confined_files.open_confined_file

    def addressed(root, parts):
        parts = list(parts)
        opened.append(Path(root).resolve().joinpath(*parts))
        return open_file(root, parts)

    monkeypatch.setattr(confined_files, "open_confined_file", addressed)
    stated = []
    if continuation == "held-ending":
        def publish(disposition, *, may_send=None, saving=None):
            stated.append(disposition)
            return True

        assert progress_delivery.follow_child_answer(host.root, tid, did, ending, publish)
        progress_delivery.finish_child_endings(host.root, set(), may_send=lambda: True)
        assert not progress_delivery.has_held()
    else:
        progress_delivery._unconfirmed.clear()
        monkeypatch.setattr(events_task_done, "complete_saved_child_ending",
                            lambda _root, _tid, _child, disposition, **_: stated.append(disposition))
        assert td._kept_send_facts(host.root) == []
    assert stated == [{"state": "exhausted", "delivery_id": did, "chat_id": event["chat_id"],
                       "reason": "first_send_unconfirmed", "preserved_path": saved if copy == "intact" else None}]
    assert opened == [Path(saved).resolve()]  # the addressed copy only, read because the row names it


def test_bundled_rows_never_overtake_the_answer_or_their_own_newer_predecessor(host, monkeypatch):
    event = _answer(host, "child", child=True)
    event["terminal_custody_notice"] = "A delegated run remains open."
    companion = delivery.bundled_rows(event)[1][0]
    assert _step(host, "child") and td.register_pending_delivery(host.root, event)
    assert not delivery._handle_send_message(event, host.ctx)
    assert not delivery._handle_send_message(dict(event), host.ctx)
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)  # the would-be independent companion is already due
    assert _sweep(host) == [] and host.wire.qsize() == 0 and not host.frames
    assert [row["delivery_id"] for row in td.pending_deliveries(host.root)] == [event["delivery_id"]]
    assert retry.drain() == 1 and _step(host, "child", line="another step")
    assert _sweep(host) == [event["delivery_id"]]
    assert len(host.frames) == len(_chat(host, event)) == 1 and not _chat(host, companion)
    assert _sweep(host) == [] and host.wire.qsize() == 0
    assert retry.drain() == 1
    assert _sweep(host) == [companion["delivery_id"]]
    assert [frame["content"] for frame in host.frames] == [event["text"], companion["text"]]


@pytest.mark.parametrize(("held", "registry_busy"), [(True, False), (False, False), (True, True)],
                         ids=["held", "buffered-root", "held-disposition-busy"])
def test_registered_first_send_with_unknown_commit_never_renews_its_right(host, monkeypatch, held, registry_busy):
    from contextlib import nullcontext

    tid = "child" if held else "project-root"
    event = _answer(host, tid, child=held)
    did = event["delivery_id"]
    companions = _bundle(event)
    assert td.register_pending_delivery(host.root, event)
    if held:
        assert _step(host, tid) and not delivery._handle_send_message(event, host.ctx)
        assert retry.drain() == 1
    actual = dialogue_store.append

    def after_commit(root, stream, row, *args, **kwargs):
        receipt = actual(root, stream, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == did:
            raise store.StoreLost("the chat commit no longer has a usable receipt")
        return receipt

    clock = td.pending_deliveries(host.root)
    settlements = []
    settle = delivery._handoff_delivered_review

    def settle_observed(ctx, task, delivery_id):
        assert task == tid
        if delivery_id == did:
            settlements.append(td.terminal_answer_receipts(ctx.DRIVE_ROOT, task)["state"])
        return settle(ctx, task, delivery_id)

    monkeypatch.setattr(delivery, "_handoff_delivered_review", settle_observed)
    lock = store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0) if registry_busy else nullcontext()
    with lock:
        with monkeypatch.context() as lost:
            lost.setattr(dialogue_store, "append", after_commit)
            if held:
                assert _sweep(host) == []
            else:
                assert not delivery._handle_send_message(dict(event), host.ctx)
        if registry_busy:
            assert settlements == ["owed"] and td.pending_deliveries(host.root) == clock
            assert not delivery._handle_send_message(dict(event), host.ctx)
            assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
    if registry_busy:
        assert _sweep(host) == []  # closes the parent and owes both companions, without dispatch from the old snapshot
    assert not delivery._handle_send_message(dict(event), host.ctx)
    assert settlements == (["owed", "exhausted"] if registry_busy else ["exhausted"])
    assert not host.frames and len(_chat(host, event)) == 1
    registry = td._read_registry(host.root)
    kept = registry["exhausted"][did]
    assert [(key, row["text"]) for key, row in registry["pending"].items()] == [
        (row["delivery_id"], row["text"]) for row in companions]
    assert kept["reason"] == "first_send_unconfirmed" and kept["registered_at"] == clock[0]["registered_at"]
    assert kept["dispatch_attempts"] == 0 and not progress_delivery.has_held()
    progress_delivery._unconfirmed.clear()  # the durable unconfirmed disposition alone now bars a retry
    assert not delivery._handle_send_message(dict(event), host.ctx)
    _deliver_bundle(host, companions)
    assert td.terminal_answer_receipts(host.root, tid)["state"] == "exhausted"
    assert len(_chat(host, event)) == 1 and not td.already_delivered(host.root, did)


@pytest.mark.parametrize("already_delivered", [False, True], ids=["capacity", "deduplicated-companion"])
def test_unconfirmed_bundle_obeys_outbox_cap_and_keeps_companion_dispositions(host, monkeypatch, already_delivered):
    from ouroboros import terminal_outbox

    monkeypatch.setattr(terminal_outbox, "PENDING_CAP", 2)
    event = _answer(host, "project-root")
    did = event["delivery_id"]
    custody, wrap = _bundle(event)
    if already_delivered:
        assert delivery._handle_send_message(custody, host.ctx)
    older = _answer(host, "older")
    older_id = older["delivery_id"]
    assert td.register_pending_delivery(host.root, older) and td.register_pending_delivery(host.root, event)
    append = dialogue_store.append

    def ambiguous(root, stream, row, *args, **kwargs):
        stored = append(root, stream, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == did:
            raise store.StoreLost("the first COMMIT is unconfirmed")
        return stored

    monkeypatch.setattr(dialogue_store, "append", ambiguous)
    assert not delivery._handle_send_message(dict(event), host.ctx)
    registry = td._read_registry(host.root)
    assert registry["exhausted"][did]["reason"] == "first_send_unconfirmed"
    assert list(registry["pending"]) == [older_id if already_delivered else custody["delivery_id"], wrap["delivery_id"]]
    if already_delivered:
        assert custody["delivery_id"] in registry["delivered"] and len(_chat(host, custody)) == 1
    else:
        evicted = registry["exhausted"][older_id]
        assert evicted["reason"] == "outbox_capacity" and Path(evicted["preserved_path"]).read_text() == older["text"]


def test_waiting_insured_fences_share_the_sweep_snapshot_without_claiming_each(host, monkeypatch):
    for n in range(td.PENDING_CAP):
        tid = f"waiting-{n}"
        event = _answer(host, tid)
        assert td.register_pending_delivery(host.root, event)
        assert _step(host, tid, lineage=(tid,)) and not delivery._handle_send_message(
            event, host.ctx, progress_lineage=(tid,))
    assert len(progress_delivery._snapshot(host.root)) == td.PENDING_CAP

    actual, reads = td._read_registry, []

    def read(root):
        reads.append(root)
        return actual(root)

    monkeypatch.setattr(td, "_read_registry", read)
    monkeypatch.setattr(td, "_REPLAY_MIN_AGE_SEC", 0.0)
    assert _sweep(host) == []
    assert reads == [host.root, host.root]  # pending rows and returned-send repair, no per-fence read
    assert host.wire.qsize() == 0 and not host.frames


@pytest.mark.parametrize("registry_busy", [False, True])
def test_late_insurance_cannot_make_an_older_notice_outlive_a_delivered_stop(host, registry_busy):
    tid = "project-root"
    notice = _answer(host, tid, text="Older host notice")
    notice.update(role="system", terminal_origin="host_notice", terminal_custody_notice="Run still open.")
    assert _step(host, tid) and not delivery._handle_send_message(notice, host.ctx)
    assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    assert retry.drain() == 1
    stop = _answer(host, tid, text="Stopped")
    stop_id = "cancel:project-root:episode"
    stop.update(delivery_id=stop_id, role="system", system_type="cancel_receipt", terminal_origin="host_notice",
                ts="2026-01-01T00:00:11Z")
    write_task_result(host.root, tid, "cancelled",
                      cancel_receipt={"delivery_id": stop_id, "stop_requested_at": "2026-01-01T00:00:10Z"})
    assert td.register_pending_delivery(host.root, stop) and delivery._handle_send_message(stop, host.ctx)
    if registry_busy:
        with store.name_lock(host.root, "terminal_deliveries.json.lock", timeout_sec=0):
            assert _sweep(host) == [] and not _chat(host, notice) and len(host.frames) == 1
            assert delivery.unsaved_deferred_delivery_count(host.root) == 1
    assert _sweep(host) == [] and not _chat(host, notice) and len(host.frames) == 1
    mark = td._read_registry(host.root)["superseded"][notice["delivery_id"]]
    assert mark["superseded_by"] == stop_id and mark["text"] == notice["text"]
    assert mark["notice_owed_at"] == notice["ts"] and delivery.unsaved_deferred_delivery_count(host.root) == 0
    assert {row["text"] for row in td.pending_deliveries(host.root)} == {notice["terminal_custody_notice"]}


def test_unreadable_delivered_stop_proof_blocks_late_host_notice_until_it_can_be_superseded(host, monkeypatch):
    from ouroboros import task_results

    tid = "project-root"
    notice = _answer(host, tid, text="Older host notice")
    notice.update(role="system", terminal_origin="host_notice", terminal_custody_notice="Retain the open-run fact.")
    assert _step(host, tid) and not delivery._handle_send_message(notice, host.ctx)
    assert retry.drain() == 1
    stop = _answer(host, tid, text="Stopped")
    stop_id = "cancel:project-root:later"
    stop.update(delivery_id=stop_id, role="system", system_type="cancel_receipt", terminal_origin="host_notice",
                ts="2026-01-01T00:00:11Z")
    write_task_result(host.root, tid, "cancelled",
                      cancel_receipt={"delivery_id": stop_id, "stop_requested_at": "2026-01-01T00:00:10Z"})
    assert td.register_pending_delivery(host.root, stop) and delivery._handle_send_message(stop, host.ctx)
    actual = task_results.load_task_result
    refused = []

    def result_busy(root, task, **kwargs):
        if task == tid:
            if kwargs.get("strict"):
                refused.append(task)
                raise store.StoreBusy("the retained Stop witness cannot be read now", reason="contention")
            return None  # exactly what the legacy fail-soft loader returns under this contention
        return actual(root, task, **kwargs)

    with monkeypatch.context() as blocked:
        blocked.setattr(task_results, "load_task_result", result_busy)
        assert _sweep(host) == []
        assert refused and _chat(host, notice) == [] and td.pending_deliveries(host.root) == []
    assert _sweep(host) == [] and _chat(host, notice) == [] and len(host.frames) == 1
    mark = td._read_registry(host.root)["superseded"][notice["delivery_id"]]
    assert mark["superseded_by"] == stop_id
    assert {row["text"] for row in td.pending_deliveries(host.root)} == {notice["terminal_custody_notice"]}


def test_deadline_handoff_records_eviction_and_copy_without_starting_more_work(host, monkeypatch):
    owed = {f"final:old-{n}:0000000000000000": td.owed_row(
        {"chat_id": 1, "text": f"owed {n}", "task_id": f"old-{n}"}) for n in range(td.PENDING_CAP)}
    td.update_json_locked(td._registry_path(host.root), lambda registry: {**registry, "pending": owed})
    for tid in ("child-a", "child-b"):
        assert _step(host, tid) and not delivery._handle_send_message(_answer(host, tid, child=True), host.ctx)
    clock = [10.0]
    saved = td.register_pending_delivery
    registrations = []

    def register(root, event, **kwargs):
        registrations.append(event["task_id"])
        clock[0] = 30.0  # grace expires while the first admitted operation is in flight
        return saved(root, event, **kwargs)

    sends, projections = [], []
    monkeypatch.setattr(progress_delivery, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    monkeypatch.setattr(td, "register_pending_delivery", register)
    monkeypatch.setattr(message_bus, "send_with_budget", lambda *a, **_k: sends.append(a))
    monkeypatch.setattr("ouroboros.terminal_projection.settle_terminal_projection", lambda *a, **_k: projections.append(a))
    monkeypatch.setattr(utils, "_log_sink", lambda *args, **_kw: sends.append(args))
    assert delivery.handoff_volatile(host.root, deadline=20.0) == 1
    assert registrations == ["child-a"] and not sends and not projections and not host.frames
    retired = td._read_registry(host.root)["exhausted"]["final:old-0:0000000000000000"]
    assert retired["reason"] == "outbox_capacity" and Path(retired["preserved_path"]).read_text() == "owed 0"


def test_a_retiring_generation_does_not_start_transport_after_required_history(host, monkeypatch):
    event = _answer(host, "child", child=True)
    assert td.register_pending_delivery(host.root, event) and _step(host, "child")
    assert not delivery._handle_send_message(event, host.ctx)
    assert retry.drain() == 1
    may_send = [True]
    actual = dialogue_store.append

    def close_after_append(root, stream, row, *args, **kwargs):
        receipt = actual(root, stream, row, *args, **kwargs)
        if stream == "chat" and row.get("delivery_id") == event["delivery_id"]:
            may_send[0] = False
        return receipt

    with monkeypatch.context() as closing:
        closing.setattr(dialogue_store, "append", close_after_append)
        assert td.replay_pending_deliveries(host.root, event_queue=host.wire, may_send=lambda: may_send[0]) == []
    assert len(_chat(host, event)) == 1 and not host.frames
    assert td.pending_deliveries(host.root)[0]["dispatch_attempts"] == 0
    assert _sweep(host) == [event["delivery_id"]]  # a serving pass can send the exact kept row, without duplicating it
    assert len(host.frames) == len(_chat(host, event)) == 1
