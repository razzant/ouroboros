"""The waiting turn reads verified Replies under the question's original address, not display-room chatter."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient

from ouroboros.answer_facts import AFTER_ANSWER, WAITING_ANSWER_SEQ, waiting_answer_context
from ouroboros.chat_chain import format_address, row_address
from ouroboros.dialogue_store import accepted_row, inbound_since
from ouroboros.gateway import host_service
from ouroboros.owner_quiz import reconcile_terminal, record_answered, record_asked, record_publication
from ouroboros.owner_relay import owner_row_source
from ouroboros.projects_registry import bind_task_to_project, create_project
from supervisor import message_bus
from supervisor.update_quiz_turn import post_answer_context
from tests._dialogue import confirm_first_use
from tests._restart_saved_work_helpers import _ack, _stop_and_boot, restart_runtime, runtime as runtime


def _address(row):
    return format_address(row_address(row))


@pytest.fixture
def ingress(tmp_path, monkeypatch):
    confirm_first_use(tmp_path)
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    monkeypatch.setattr(message_bus, "load_state", lambda: {"session_id": "interval-test"})
    monkeypatch.setattr("ouroboros.chat_references.bundled_bridge", lambda _root: False)
    return message_bus.LocalChatBridge()


def _web(root, bridge, room, name, text, reply=""):
    bridge.handle_web_message(text, chat_id=room, client_message_id=name,
                              task_metadata={"reply_to": reply} if reply else {})
    return accepted_row(root, room, name).row


def _waiting(root, bridge, publication, *, attachments=None):
    asker = "asker"
    request = _web(root, bridge, publication, "request", "Draft a report.")
    questions = []
    for quiz in ("chosen", "unrelated"):
        record_asked(root, asker, quiz_id=quiz, question="Share the report?", options=["Yes"], chat_id=publication)
        record_publication(root, asker, quiz, publication)
        questions.append(_address(message_bus.log_chat("out", publication, 1, "Share the report?", task_id=asker,
            record_type="quiz", client_message_id=f"quiz_publication:{asker}:{quiz}", quiz={"quiz_id": quiz},
            require_write=True)))
    reconcile_terminal(root, asker)
    accepted = record_answered(root, asker, quiz_id="chosen", option_index=0, request_id="press",
                               allow_expired=True, attachments=attachments)
    assert accepted["ok"]
    late = {"task_id": asker, "quiz_id": "chosen", "answer_snapshot": {"task_id": asker, "quiz": accepted["block"]}}
    opening_id = f"quiz_late_answer:{asker}:chosen"
    row, _ = message_bus.accept_local_message(bridge, root, "1. Yes", chat_id=publication, user_id=1,
        source="web", client_message_id=opening_id, task_metadata={"late_answer": late, "chat_attachments": attachments})
    origin, _ = owner_row_source(row)
    task = {"id": "waiting", "chat_id": publication, "origin_message_ref": origin,
            "metadata": {"late_answer": late, WAITING_ANSWER_SEQ: accepted_row(root, publication, opening_id).seq}}
    return task, questions, request


def test_local_apply_quiz_takes_one_decision_before_the_resolver_finishes(runtime, ingress, monkeypatch):
    from supervisor import conversation_lane, update_merge, worker_chat_lane

    root, pool = runtime.root, runtime.workers
    monkeypatch.setattr(runtime.queue, "RETURNS_NAMED", {})
    pool.RUNNING.clear()
    answer, _, _ = _waiting(root, ingress, 1)
    tx = {"task_id": "resolver", "phase": "committing_assisted", "attempt_id": "apply"}
    monkeypatch.setattr(pool, "_repo_writer_gate_reason", update_merge.assisted_writer_gate_reason(tx))
    monkeypatch.setattr(pool, "_repo_writer_return_id", "apply")
    monkeypatch.setattr(pool, "repo_writer_admission_closed", lambda: pool._repo_writer_gate_reason)
    monkeypatch.setattr(pool, "send_with_budget", lambda *a, **kw: None)
    observed = []

    def read():
        current = dict(tx)
        observed.append((current["phase"], runtime.queue._queue_lock._is_owned()))
        tx.update(phase="pending_boot_smoke")
        return "valid", current

    monkeypatch.setattr(update_merge, "read_update_tx_strict", read)
    monkeypatch.setattr(conversation_lane, "replenish_after_claim", lambda: None)
    metadata = {"origin_message_ref": answer["origin_message_ref"], "late_answer": answer["metadata"]["late_answer"]}
    turn = worker_chat_lane.admit_owner_turn(1, "1. Yes", task_metadata=metadata)
    assert turn and turn["worker_id"] is None and not pool.PENDING
    assert turn["task"]["metadata"][WAITING_ANSWER_SEQ] == answer["metadata"][WAITING_ANSWER_SEQ]
    assert observed == [("committing_assisted", False), ("pending_boot_smoke", False)]
    [saved] = runtime.queue.name_queue_returns(pool.PENDING, "planned_restart", update_return_id="apply")
    assert saved["metadata"][WAITING_ANSWER_SEQ] == answer["metadata"][WAITING_ANSWER_SEQ]


def _assisted_lane(runtime, monkeypatch):
    from queue import Queue
    from supervisor import conversation_lane, update_merge
    from tests.conversation_carrier_support import install_lane_spare

    pool = runtime.workers
    pool.RUNNING.clear()
    tx = {"task_id": "resolver", "phase": "committing_assisted", "attempt_id": "apply"}
    monkeypatch.setattr(pool, "_repo_writer_gate_reason", update_merge.assisted_writer_gate_reason(tx))
    monkeypatch.setattr(pool, "_repo_writer_return_id", "apply")
    monkeypatch.setattr(pool, "repo_writer_admission_closed", lambda: pool._repo_writer_gate_reason)
    monkeypatch.setattr(pool, "send_with_budget", lambda *a, **kw: None)
    monkeypatch.setattr(pool, "get_event_q", lambda **kw: Queue())
    monkeypatch.setattr(pool, "REPO_DIR", runtime.root)
    monkeypatch.setattr(pool, "_get_chat_agent", lambda: pytest.fail("a changing checkout started a writer"))
    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", dict(tx)) if tx else ("absent", {}))
    monkeypatch.setattr(runtime.queue, "RETURNS_NAMED", {})
    monkeypatch.setattr(conversation_lane, "replenish_after_claim", lambda: None)
    return tx, install_lane_spare(pool)


def _move(runtime, tid):
    from ouroboros.gateway.projects import _prepare_conversion
    from ouroboros.project_placement import move_task_to_project

    root, pool = runtime.root, runtime.workers
    source, basis, *_ = _prepare_conversion(root, tid, "reports", "Reports", False)
    return move_task_to_project(root, tid, "reports", origin=source, basis=basis, initiated_by="owner",
                                running=pool.RUNNING, pending=pool.PENDING)


def _busy_read(fault, q, tid, case):
    """Fail a real off-lock read before the live turn leaves RUNNING."""
    from ouroboros import cancel_intents, store, store_bindings, task_results, usage_admission

    waits = []
    bindings = "busy-bindings" in case
    module, name = (store_bindings, "_current") if bindings else (task_results, "load_task_result")
    original = getattr(module, name)

    def read(root, key, **kw):
        if tid in q.RUNNING and (bindings or key == tid and kw.get("strict")):
            assert not q._queue_lock._is_owned()
            waits.append(store.bounded_wait(1))
            if len(waits) == 1 or case == "message-busy-twice":
                if case.endswith("-folder"):
                    from ouroboros.projects_registry import update_project

                    folder = root / "new-default"
                    folder.mkdir()
                    changed = update_project(root, "reports", working_dir=str(folder))
                    assert (changed["working_dir"], changed["routing_generation"]) == (str(folder), 1)
                if case == "message-busy-stop":
                    with fault.context() as stop:  # Stop reads the same card for its own purposes
                        stop.setattr(task_results, "load_task_result", original)
                        cancel_intents.request_cancel(root, tid, source="owner", requested_by="owner")
                if case == "message-busy-panic":
                    fault.setattr("ouroboros.server_control._restart_stop_requested", True)
                if case == "message-busy-replaced":
                    with q._queue_lock:
                        q.RUNNING[tid] = dict(q.RUNNING[tid])
                reason = case.split("-")[-1] if case.endswith(("-unknown", "-uninspectable")) else "contention"
                raise store.StoreBusy("opening contended", reason=reason)
        return original(root, key, **kw)

    if "busy-billing" in case:
        billing = usage_admission.task_billing_fields

        def prepare(*args, **kwargs):
            with fault.context() as patch:
                patch.setattr(task_results, name, read)
                return billing(*args, **kwargs)

        fault.setattr(usage_admission, "task_billing_fields", prepare)
    else:
        fault.setattr(module, name, read)
    return waits


def _busy_ledger(fault, q, tid, case):
    """Exercise ledger_billing_binding through the money store's rollback and error translation."""
    import sqlite3
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLockUnavailable

    waits, hold, binding = [], usage_store.hold, usage_store.Txn.binding

    def observe(root, **kw):
        if tid in q.RUNNING and kw.get("write") is False:
            assert not q._queue_lock._is_owned()
            waits.append(kw["timeout_sec"])
            if case.endswith("-unknown"):
                raise UsageLockUnavailable("rollback unknown", reason="contention")
        return hold(root, **kw)

    def read(txn, scope, key):
        if scope == "root" and key == tid and len(waits) == 1:
            raise sqlite3.OperationalError("database is locked")
        return binding(txn, scope, key)

    fault.setattr(usage_store, "hold", observe)
    fault.setattr(usage_store.Txn, "binding", read)
    return waits


@pytest.mark.parametrize("case", ["answer", "message", "late-message-hurry", "stop", "older-reader", "barrier",
                                  "receipt", "late-stop", "hurry", "hurry-older", "hurry-stop", "move", "move-hurry",
                                  "late-hurry", "late-move", "late-move-other-stop", "late-other-stop",
                                  "late-panic", "transferred-stop", "message-busy", "message-busy-billing",
                                  "message-busy-bindings", "message-busy-twice", "message-busy-stop",
                                  "message-busy-panic", "late-message-busy-move", "message-hurry", "answer-busy-billing",
                                  "message-busy-replaced", "message-uncertain-receipt",
                                  "message-busy-folder", "message-busy-billing-folder", "message-busy-bindings-folder",
                                  "message-before-cut", "message-busy-before-cut", "answer-before-cut", "message-document",
                                  "message-busy-unknown", "message-busy-uninspectable", "message-busy-ledger",
                                  "answer-busy-ledger", "message-busy-ledger-unknown", "message-busy-card-ledger"])
def test_resolver_finishes_while_the_turn_publishes(tmp_path, tmp_path_factory, ingress, monkeypatch, case):
    """No carrier took the opening, even if a control already created its first card."""
    from ouroboros import cancel_intents, delegate_restart_records
    from ouroboros.project_admission import project_admission_basis
    from ouroboros.projects_registry import project_binding_for_task, update_project
    from ouroboros.task_results import load_task_result
    from supervisor import conversation_lane, restart_retention, worker_assignment, worker_chat_lane
    from supervisor.events_budget import budget_hold_fact
    from tests.conversation_carrier_support import carry, install_lane_spare

    runtime = restart_runtime(tmp_path, monkeypatch)
    root, q, pool = runtime.root, runtime.queue, runtime.workers
    tx, spare = _assisted_lane(runtime, monkeypatch)
    moved = "move" in case
    original = str(tmp_path_factory.mktemp("original").resolve()) if case == "answer-before-cut" else ""
    project = create_project(root, "reports", working_dir=original)
    destination = project["chat_id"]
    room = 1 if moved else destination
    answered, _, _ = _waiting(root, ingress, room)
    answer = "message" not in case
    origin = (answered["origin_message_ref"] if answer else
              owner_row_source(_web(root, ingress, room, "new", "Write a report."))[0])
    metadata = {"origin_message_ref": origin}
    if not moved:
        metadata["project_id"] = "reports"
    if answer:
        metadata["late_answer"] = answered["metadata"]["late_answer"]
    if case.endswith("-before-cut"):
        other = str(tmp_path_factory.mktemp("later").resolve())
        forged = project_admission_basis("reports", {**project, "working_dir": other}, frozen=True)
        metadata.update(_project_admission=forged, _conversation_prepare={"project": forged})
    if case == "message-document":
        document = root / "table.txt"
        document.write_bytes(b"row 1")
        metadata["chat_attachment_uploads"] = [{"path": str(document), "label": document.name, "mime": "text/plain"}]
    publish = conversation_lane.publish_awaiting_rows
    seen = []
    controls = []
    other_stops = []

    def hurry(tid):
        from ouroboros.gateway.task_hurry import _admit_hurry_locked
        from ouroboros.owner_hurry import record_requested

        task, refusal, attempt = _admit_hurry_locked(tid)
        assert task and not refusal and attempt == 1
        record_requested(root, tid, request_id="hurry", attempt=attempt, requested_at="2026-12-29T09:00:00Z")
        controls.append(load_task_result(root, tid, strict=True))

    def move(tid):
        _move(runtime, tid)
        assert pool.RUNNING[tid]["task"]["chat_id"] == destination
        assert not load_task_result(root, tid, strict=True)
        if answer:
            with pytest.raises(ValueError, match="Project move"):
                post_answer_context(root, {**pool.RUNNING[tid]["task"], "placement_applied_at": "stale"})

    def finish_merge():
        assert not q._queue_lock._is_owned()
        saved = publish()
        [tid] = pool.RUNNING
        seen.append(tid)
        assert not load_task_result(root, tid, strict=True)
        tx.update(phase="pending_boot_smoke", pre_restart_smoke="passed", merge_commit="b" * 40)
        if moved and not case.startswith("late-"):
            move(tid)
        if "hurry" in case and not case.startswith("late-"):
            hurry(tid)
        if case in ("stop", "hurry-stop"):
            cancel_intents.request_cancel(root, tid, reason="owner stop", source="owner", requested_by="owner")
        return saved

    with monkeypatch.context() as patch:
        patch.setattr(conversation_lane, "publish_awaiting_rows", finish_merge)
        if case.endswith("-folder"):  # no choice read at admission: the later preparation must still fence its probe
            def unavailable(*_args):
                raise OSError("room temporarily unreadable")

            patch.setattr("ouroboros.composer_cognition.read_room", unavailable)
        worker_chat_lane.admit_owner_turn(room, "1. Yes" if answer else "Write a report.", task_metadata=metadata)
    [tid] = seen
    assert not spare.in_q
    _web(root, ingress, room, "later", "Keep it private.")
    if moved:
        _web(root, ingress, destination, "ambient", "Unrelated discussion in the Project.")
    if case.endswith("-before-cut"):
        assert pool.RUNNING[tid]["worker_id"] is None and not project_binding_for_task(root, tid, strict=True)
        assert update_project(root, "reports", working_dir=other)["working_dir"] == other
    pool.WORKERS.clear()  # only the imitated idle carrier was present
    from supervisor import task_admission
    with monkeypatch.context() as fault:
        if "busy" in case and "busy-ledger" not in case:
            waits = _busy_read(fault, q, tid, case)
        if "ledger" in case:
            ledger_waits = _busy_ledger(fault, q, tid, case)
        if case.endswith("-folder"):
            attempts, enqueue = [], q.enqueue_with_admission_receipt

            def transfer(task, **kwargs):
                attempts.append(enqueue(task, **kwargs))
                return attempts[-1]

            fault.setattr(q, "enqueue_with_admission_receipt", transfer)
        if case == "barrier":
            publish_snapshot = q.publish_queue_snapshot
            fault.setattr(q, "publish_queue_snapshot", lambda *, reason: False if reason == "agent_restart_admission"
                          else publish_snapshot(reason=reason))
        elif case == "receipt":
            fault.setattr(task_admission, "write_task_result", lambda *a, **kw: None)
        elif case == "message-uncertain-receipt":
            from ouroboros.store import StoreBusy

            writes, write = [], task_admission.write_task_result

            def unreadable(*a, **kw):
                raise StoreBusy("receipt unconfirmed", reason="contention")

            def committed(*a, **kw):
                writes.append(write(*a, **kw))
                unreadable()

            fault.setattr(task_admission, "write_task_result", committed)
            fault.setattr(task_admission, "load_task_result", unreadable)
        elif case.startswith("late-"):
            enqueue = q.enqueue_with_admission_receipt

            def control_before_transfer(*a, **kw):
                if case == "late-stop":
                    cancel_intents.request_cancel(root, tid, reason="owner stop", source="owner", requested_by="owner")
                elif case == "late-panic":
                    fault.setattr("ouroboros.server_control._restart_stop_requested", True)
                elif moved and pool.RUNNING[tid]["task"]["chat_id"] == 1:
                    move(tid)
                elif "other-stop" in case:
                    other = f"other-{len(other_stops)}"
                    other_stops.append(cancel_intents.request_cancel(root, other, source="owner", requested_by="owner"))
                elif not moved:
                    hurry(tid)
                return enqueue(*a, **kw)

            fault.setattr(q, "enqueue_with_admission_receipt", control_before_transfer)
        cut = q.name_queue_returns(pool.PENDING, "planned_restart", update_return_id="apply")
    if case.endswith("-folder"):
        [refused] = attempts
        assert refused["_admission_blocked"] == "project_routing_fence_changed"
        assert "routing_generation" in refused["_admission_detail"] and "working_dir" in refused["_admission_detail"]
        assert not cut and tid in pool.RUNNING and not load_task_result(root, tid, strict=True)
        return
    if case in ("message-busy-unknown", "message-busy-uninspectable", "message-busy-ledger-unknown",
                "message-busy-card-ledger"):
        assert len(ledger_waits if "ledger" in case else waits) == 1
        if case == "message-busy-card-ledger":
            assert ledger_waits == [0]  # the card already used the turn's only retry
        assert not cut and tid in pool.RUNNING and not load_task_result(root, tid, strict=True)
        return
    if case == "message-uncertain-receipt":
        [queued], [written] = cut, writes
        token = queued[task_admission.ADMISSION_RECEIPT_HOLD]
        assert tid not in pool.RUNNING and q.UNREAD_RECEIPTS == {token: tid}
        assert written["host_admission"] == {"status": "accepted", "token": token}
        return
    if case in ("message-busy-stop", "message-busy-panic", "message-busy-replaced"):
        assert len(waits) == 1 and not cut and tid in pool.RUNNING
        if case == "message-busy-replaced":
            return
    if case == "message-busy-twice":
        assert len(waits) == 2 and waits[1] == 0 and not cut and tid in pool.RUNNING
        assert not load_task_result(root, tid, strict=True)
        return
    if case == "message-hurry":
        assert not cut and tid in pool.RUNNING
    if "other-stop" in case:
        assert other_stops and not cancel_intents.has_active_intent(root, tid)
    if controls:
        assert load_task_result(root, tid, strict=True) == controls[0]
    if case in ("barrier", "receipt"):
        assert [item["id"] for item in cut] == [tid] and cut[0].get(task_admission.ADMISSION_RECEIPT_HOLD)
        assert tid not in pool.RUNNING
    if case == "transferred-stop":
        assert [item["id"] for item in cut] == [tid] and tid not in pool.RUNNING
        cancel_intents.request_cancel(root, tid, reason="owner stop", source="owner", requested_by="owner")
    restart_retention.prepare_restart_returns(root, pool.RUNNING, cut, transaction_id="apply",
                                               quiz_reader=case not in ("older-reader", "hurry-older"))
    receipt = delegate_restart_records.RestartLook(root).decision()
    if case in ("late-panic", "message-busy-panic"):
        assert tid in pool.RUNNING and not cut and not spare.in_q
        assert tid not in delegate_restart_records.return_task_names(receipt)
        return
    _ack(root, "apply")
    q.RETURNS_NAMED.clear()
    pool.open_repo_writer_admission()
    _stop_and_boot(q, pool)
    if case in ("stop", "late-stop", "hurry-stop", "transferred-stop", "message-busy-stop"):
        assert tid not in delegate_restart_records.return_task_names(receipt)
        assert not pool.PENDING and not pool.RUNNING and not spare.in_q
        if case in ("late-stop", "transferred-stop"):
            assert q.drive_cancel_intent_scope(tid, deliver=False) == "cancelled"
        assert load_task_result(root, tid)["status"] == "cancelled"
        return
    [row] = pool.PENDING
    assert row["id"] == tid and row["origin_message_ref"] == origin and row["project_id"] == "reports"
    assert row["chat_id"] == destination and origin["chat_id"] == room
    if case == "message-hurry":  # existing card: return the running seed, still owing its Project proof
        assert receipt["return_ids"] == [tid] and not receipt["queue_ids"]
        assert task_admission.prestart_returned_unsent(row, controls[0])["seed_return"]
        assert row["_project_admission_restore_hold"] and not pool.RUNNING
        return
    assert row["_project_admission"]["frozen"] and not pool.RUNNING
    if answer:
        assert row["metadata"]["late_answer"] == metadata["late_answer"]
        assert row["metadata"][WAITING_ANSWER_SEQ] == answered["metadata"][WAITING_ANSWER_SEQ]
        assert [(word["answer_room"], word["text"]) for word in post_answer_context(root, row)] == [
            (room, "Keep it private.")]
    if case in ("older-reader", "hurry-older", "barrier", "receipt"):
        assert budget_hold_fact(row) and tid not in receipt.get("queue_ids", [])
        return
    assert receipt["queue_ids"] == [tid] and not receipt["return_ids"] and not budget_hold_fact(row)
    if "busy" in case:
        reads = ledger_waits if "ledger" in case else waits
        assert len(reads) >= 2 and reads[1] == 0
        if case.endswith(("-billing", "-ledger")):
            assert len(reads) == 2
        assert row["metadata"]["billing_group"]["billing_group_id"] == tid
    if controls:
        assert task_admission.prestart_returned_unsent(row, controls[0])["seed_return"]
        with q._queue_lock:
            task_admission.revalidate_project_holds()  # the tick checks the original running card before assignment
        assert not row.get("_project_admission_restore_hold")
    spare = install_lane_spare(pool)
    ran = []
    for _ in range(2):
        assert worker_assignment._assign_returned_turns(q, 10., set())
        carry(pool, spare, SimpleNamespace(handle_task=lambda task: ran.append(task) or []))
    assert [task["id"] for task in ran] == [tid] and not pool.PENDING
    assert ran[0]["chat_id"] == destination
    if case.endswith("-before-cut"):
        from ouroboros.workspace_admission import room_chat_lens_dir

        basis = ran[0]["_project_admission"]
        assert basis == row["_project_admission"] and basis["project"]["working_dir"] == original
        assert room_chat_lens_dir(root, "reports", basis=basis) == (original, "")
    if case == "message-document":
        from ouroboros.delegate_documents import task_inputs

        task = ran[0]
        [file] = task["attachments"]
        assert task["task_contract"] == task["metadata"]["task_contract"]
        assert task["task_contract"]["attachment_manifest"] == [file]
        assert task["task_contract"]["objective"] == task["text"] and file["relpath"] in task["text"]
        ctx = SimpleNamespace(drive_root=root, task_id=tid, task_metadata=task["metadata"])
        [selected] = task_inputs(ctx, [file["relpath"]])
        assert Path(selected["abs_path"]).read_bytes() == b"row 1"
    elif not answer:
        assert ran[0]["text"] == "Write a report."
    binding = project_binding_for_task(root, tid)
    assert ran[0]["origin_message_ref"] == origin and binding["project_id"] == "reports"
    if moved:
        assert ran[0]["placement_applied_at"] == binding["bound_at"]


@pytest.mark.parametrize("queued", [False, True], ids=["live", "update-closed"])
def test_folderless_turn_binds_only_in_the_carrier_even_when_the_room_gains_a_folder(
        runtime, ingress, monkeypatch, tmp_path_factory, queued):
    from ouroboros.projects_registry import project_binding_for_task, update_project
    from supervisor import worker_assignment, worker_chat_lane
    from tests.conversation_carrier_support import carry

    root, pool = runtime.root, runtime.workers
    tx, spare = _assisted_lane(runtime, monkeypatch)
    if queued:
        tx.update(phase="materializing_assisted")
    chat = create_project(root, "reports")["chat_id"]
    origin, _ = owner_row_source(_web(root, ingress, chat, "new", "Write a report."))
    turn = worker_chat_lane.admit_owner_turn(chat, "Write a report.", task_metadata={
        "project_id": "reports", "origin_message_ref": origin})
    task = pool.PENDING[0] if queued else turn["task"]
    assert not project_binding_for_task(root, task["id"], strict=True)
    update_project(root, "reports", working_dir=str(tmp_path_factory.mktemp("later")))
    if queued:
        tx.clear()
        pool.open_repo_writer_admission()
        assert worker_assignment._assign_returned_turns(runtime.queue, 10., set())
    [sent] = carry(pool, spare, SimpleNamespace(handle_task=lambda task: []))
    assert sent["_project_admission"]["project"]["working_dir"] == ""
    assert project_binding_for_task(root, task["id"], strict=True)["project_id"] == "reports"


def test_deferred_answer_file_can_still_be_delegated_after_cold_pause(runtime, ingress, monkeypatch):
    from copy import deepcopy
    from ouroboros.chat_uploads import staging_specs, store_upload
    from ouroboros.delegate_documents import task_inputs
    from supervisor.worker_chat_lane import admit_owner_turn, prepare_conversation_task

    root = runtime.root
    tx, _ = _assisted_lane(runtime, monkeypatch)
    tx.update(phase="materializing_assisted")
    _, upload = store_upload(b"row 1", "table.txt", data_dir=root)
    answer, _, _ = _waiting(root, ingress, 1, attachments=[upload])
    admit_owner_turn(1, "1. Yes", task_metadata={"origin_message_ref": answer["origin_message_ref"],
        "late_answer": answer["metadata"]["late_answer"], "chat_attachment_uploads": staging_specs([upload], root)})
    [server] = runtime.workers.PENDING
    first = prepare_conversation_task(SimpleNamespace(), deepcopy(server), root)
    [file] = first["task_contract"]["attachment_manifest"]
    assert server["task_contract"]["attachment_manifest"] == []

    resumed = deepcopy(server)
    resumed["_budget_pause_resume"] = {"pause_id": "cold"}
    prepare_conversation_task(SimpleNamespace(), resumed, root)
    ctx = SimpleNamespace(drive_root=root, task_id=server["id"], task_metadata=resumed["metadata"])
    [selected] = task_inputs(ctx, [file["relpath"]])
    assert selected["sha256"] == upload["sha256"] and Path(selected["abs_path"]).read_bytes() == b"row 1"


@pytest.mark.parametrize("resume", ["_working_recovery", "_owner_wait_resume", "_budget_pause_resume"])
def test_preparing_an_upload_does_not_rewrite_a_continuations_contract(runtime, resume):
    from ouroboros.contracts.task_contract import attach_task_contract
    from supervisor.worker_chat_lane import prepare_conversation_task

    document = runtime.root / "table.txt"
    document.write_bytes(b"row 1")
    task = attach_task_contract({"id": "returning", "chat_id": 1, "text": "Earlier request", "_is_direct_chat": True,
        "admitted_dispatch": "possible", resume: {"source_task_id": "returning"},
        "metadata": {"chat_attachment_uploads": [{"path": str(document)}]}})
    before = dict(task["task_contract"])
    prepare_conversation_task(SimpleNamespace(), task, runtime.root)
    assert task["attachments"][0]["status"] == "staged"
    assert task["task_contract"] == task["metadata"]["task_contract"] == before


def test_a_queued_chat_message_keeps_its_attachment_manifest_across_a_cold_wake(tmp_path, monkeypatch, ingress):
    """(#6926) A document staged for an ordinary queued chat message keeps its verified identity through the cold
    sleep, the queue restore and the re-dispatch: the resumed worker still selects the original staged file."""
    from copy import deepcopy
    from ouroboros.agent import OuroborosAgent
    from ouroboros.delegate_documents import task_inputs
    from ouroboros.owner_mailbox import write_owner_message
    from ouroboros.projects_registry import create_project
    from supervisor import conversation_lane, restart_retention, worker_assignment, worker_chat_lane
    from supervisor.sleep_wake import wake_ready_sleepers
    from tests._budget_pause_exact_helpers import cold_park
    from tests.conversation_carrier_support import carry, dispatched_tasks, install_lane_spare

    runtime = restart_runtime(tmp_path, monkeypatch)
    root, q, pool = runtime.root, runtime.queue, runtime.workers
    tx, spare = _assisted_lane(runtime, monkeypatch)
    room = create_project(root, "reports")["chat_id"]
    _waiting(root, ingress, room)
    origin, _ = owner_row_source(_web(root, ingress, room, "new", "Write a report."))
    document = root / "table.txt"
    document.write_bytes(b"row 1")
    metadata = {"origin_message_ref": origin, "project_id": "reports",
                "chat_attachment_uploads": [{"path": str(document), "label": document.name, "mime": "text/plain"}]}
    publish = conversation_lane.publish_awaiting_rows
    seen = []

    def finish_merge():
        assert not q._queue_lock._is_owned()
        saved = publish()
        [running] = pool.RUNNING
        seen.append(running)
        tx.update(phase="pending_boot_smoke", pre_restart_smoke="passed", merge_commit="b" * 40)
        return saved

    with monkeypatch.context() as patch:
        patch.setattr(conversation_lane, "publish_awaiting_rows", finish_merge)
        worker_chat_lane.admit_owner_turn(room, "Write a report.", task_metadata=metadata)
    [tid] = seen
    pool.WORKERS.clear()
    cut = q.name_queue_returns(pool.PENDING, "planned_restart", update_return_id="apply")
    restart_retention.prepare_restart_returns(root, pool.RUNNING, cut, transaction_id="apply", quiz_reader=True)
    _ack(root, "apply")
    q.RETURNS_NAMED.clear()
    pool.open_repo_writer_admission()
    _stop_and_boot(q, pool)
    [row] = pool.PENDING
    assert row["id"] == tid

    # The first dispatch: the worker packet and the supervisor's row are independent copies, as a real process
    # handoff leaves them. The worker stages the document on its own copy.
    spare = install_lane_spare(pool)
    assert worker_assignment._assign_returned_turns(q, 10., set())
    [packet] = dispatched_tasks(spare)
    worker_copy = deepcopy(packet)
    supervisor_row = pool.RUNNING[tid]["task"]
    spare.in_q.append(worker_copy)
    [first] = carry(pool, spare, SimpleNamespace(handle_task=lambda task: []))
    [file] = first["attachments"]
    assert first["task_contract"]["attachment_manifest"] == [file]
    assert supervisor_row["task_contract"]["attachment_manifest"] == []  # the supervisor's row stayed provisional
    assert supervisor_row["attachments"] == [file]  # the carrier's bound frame taught the row the verified manifest (#6926)

    # The worker's running record, then a cold sleep parks the exact attempt on the supervisor's row.
    assert OuroborosAgent._persist_running_record(
        SimpleNamespace(env=SimpleNamespace(drive_root=root, budget_drive_root=root)), worker_copy)
    cold_park(root, monkeypatch, pool, q, tid, wake_after_sec=3600)
    [parked] = pool.PENDING
    assert parked["id"] == tid and parked["_budget_pause"]["reason"] == "sleep"

    # The wake grants the exact resume; the re-dispatch hands the parked row to the carrier again.
    assert write_owner_message(root, "Go on", tid, msg_id="wake-6926")
    [wake] = wake_ready_sleepers(q, only=tid)
    assert wake["ok"], wake
    assert worker_assignment._assign_returned_turns(q, 10., set())
    [resumed_packet] = dispatched_tasks(spare)
    assert resumed_packet["_budget_pause_resume"]
    resumed_copy = deepcopy(resumed_packet)
    spare.in_q.append(resumed_copy)
    [resumed] = carry(pool, spare, SimpleNamespace(handle_task=lambda task: []))

    # The resumed worker retains the original verified document: one staged file, and its contract selects it.
    [file] = resumed["attachments"]
    assert file["status"] == "staged"
    ctx = SimpleNamespace(drive_root=root, task_id=tid, task_metadata=resumed["metadata"])
    [selected] = task_inputs(ctx, [file["relpath"]])
    assert selected["sha256"] == file["sha256"] and Path(selected["abs_path"]).read_bytes() == b"row 1"
    assert resumed["task_contract"] == resumed["metadata"]["task_contract"]
    assert resumed["task_contract"]["attachment_manifest"] == [file]


@pytest.mark.parametrize("gate", ["ordinary", "assisted", "recovered"])
def test_available_carrier_still_takes_the_project_answer_immediately(runtime, ingress, monkeypatch, gate):
    from ouroboros.projects_registry import project_binding_for_task
    from supervisor import update_quiz_turn, worker_chat_lane
    from tests.conversation_carrier_support import carry

    root, pool = runtime.root, runtime.workers
    tx, spare = _assisted_lane(runtime, monkeypatch)
    if gate != "assisted":
        pool.open_repo_writer_admission()
    if gate == "ordinary":
        tx.clear()
    chat = create_project(root, "reports")["chat_id"]
    answer, _, _ = _waiting(root, ingress, chat)
    reads = []
    opening = update_quiz_turn._opening

    def read(*args):
        reads.append(runtime.queue._queue_lock._is_owned())
        return opening(*args)

    monkeypatch.setattr(update_quiz_turn, "_opening", read)
    turn = worker_chat_lane.admit_owner_turn(chat, "1. Yes", task_metadata={
        "origin_message_ref": answer["origin_message_ref"], "project_id": "reports",
        "late_answer": answer["metadata"]["late_answer"]})
    assert turn and turn["worker_id"] == spare.wid and not pool.PENDING
    assert reads == ([] if gate == "ordinary" else [False])
    [sent] = carry(pool, spare, SimpleNamespace(handle_task=lambda task: []))
    assert project_binding_for_task(root, sent["id"])["project_id"] == "reports"
    assert (WAITING_ANSWER_SEQ in sent["metadata"]) == (gate != "ordinary")


@pytest.mark.parametrize("case", ["before-bind", "bound", "bound-hurry", "bound-older", "bound-hurry-older",
                                  "bound-stop", "rollback"])
def test_main_withdrawal_follows_a_late_answer_through_a_project_move(runtime, ingress, monkeypatch, case):
    """Hold a real move across Restart's selection, or roll the merge back without stopping this server."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    from ouroboros import cancel_intents, delegate_restart_records, project_placement
    from ouroboros.agent import OuroborosAgent
    from ouroboros.task_results import load_task_result
    from supervisor import conversation_lane, restart_retention, task_admission, update_merge, worker_assignment, worker_chat_lane
    from supervisor.events_budget import budget_hold_fact
    from supervisor.update_quiz_turn import append_post_answer_context
    from tests.conversation_carrier_support import carry, install_lane_spare

    root, q, pool = runtime.root, runtime.queue, runtime.workers
    tx, spare = _assisted_lane(runtime, monkeypatch)
    destination = create_project(root, "reports")["chat_id"]
    answer, _, _ = _waiting(root, ingress, 1)
    origin = answer["origin_message_ref"]
    metadata = {"origin_message_ref": origin, "late_answer": answer["metadata"]["late_answer"]}
    publish = conversation_lane.publish_awaiting_rows

    def close_gate():
        assert publish()
        tx.update(phase="pending_boot_smoke", pre_restart_smoke="passed", merge_commit="b" * 40)
        return True

    with monkeypatch.context() as patch:
        patch.setattr(conversation_lane, "publish_awaiting_rows", close_gate)
        turn = worker_chat_lane.admit_owner_turn(1, "1. Yes", task_metadata=metadata)
    tid = turn["task"]["id"]
    assert not spare.in_q and not load_task_result(root, tid, strict=True)
    if case == "rollback":
        binding = _move(runtime, tid)["binding"]
        tx.clear()
        monkeypatch.setattr(update_merge, "active_update_tx", lambda: {})
        assert pool.open_repo_writer_admission_after_update_abort()
    else:
        stage = "_place" if case == "before-bind" else "_prepare_current_turn"
        proceed, paused = Event(), Event()
        original = getattr(project_placement, stage)

        def suspend(*args):
            assert not q._queue_lock._is_owned()
            paused.set()
            assert proceed.wait(15)
            return original(*args)

        with monkeypatch.context() as patch, ThreadPoolExecutor(1) as jobs:
            patch.setattr(project_placement, stage, suspend)
            move = jobs.submit(_move, runtime, tid)
            try:
                assert paused.wait(10)
                if "hurry" in case:
                    from ouroboros.gateway.task_hurry import _admit_hurry_locked

                    assert _admit_hurry_locked(tid)[1:] == ("", 1)
                if case == "bound-stop":
                    cancel_intents.request_cancel(root, tid, reason="owner stop", source="owner", requested_by="owner")
                cut = q.name_queue_returns(pool.PENDING, "planned_restart", update_return_id="apply")
                restart_retention.prepare_restart_returns(root, pool.RUNNING, cut, transaction_id="apply",
                                                         quiz_reader="older" not in case)
            finally:
                proceed.set()
            binding = move.result()["binding"]
        receipt = delegate_restart_records.RestartLook(root).decision()
        _ack(root, "apply")
        q.RETURNS_NAMED.clear()
        pool.open_repo_writer_admission()
        pool.WORKERS.clear()
        _stop_and_boot(q, pool)
        if case == "bound-stop":
            assert not pool.PENDING and load_task_result(root, tid)["status"] == "cancelled"
            return
        [row] = pool.PENDING
        assert row["id"] == tid and row["metadata"][WAITING_ANSWER_SEQ] == answer["metadata"][WAITING_ANSWER_SEQ]
        assert row["origin_message_ref"] == origin and row["project_id"] == "reports"
        if "older" in case:
            assert budget_hold_fact(row) and tid not in receipt["queue_ids"]
            return
        assert not budget_hold_fact(row) and receipt["queue_ids"] == [tid]
        with q._queue_lock:
            task_admission.revalidate_project_holds()
        spare = install_lane_spare(pool)

    _web(root, ingress, 1, "withdraw", "Do not publish.")
    _web(root, ingress, destination, "other", "Unrelated Project words.")
    heard = []

    def read(task):
        assert task["id"] == tid and task["chat_id"] == destination and task["origin_message_ref"] == origin
        assert task["placement_applied_at"] == binding["bound_at"] and task["_project_admission"]["frozen"]
        assert OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=root)), task)
        ctx = SimpleNamespace(task_id=tid, task_attempt=task.get("_attempt"), drive_root=root,
                              current_chat_id=task["chat_id"], project_id=task["project_id"],
                              budget_drive_root=root, task_metadata=task["metadata"])
        messages = []
        append_post_answer_context(ctx, messages)
        heard.extend(messages)
        return []

    for _ in range(2):
        conversation_lane.dispatch_awaiting_turns()
        assert worker_assignment._assign_returned_turns(q, 10., set())
        carry(pool, spare, SimpleNamespace(handle_task=read))
    [notice] = heard
    assert "Do not publish." in notice["content"] and "Unrelated Project words." not in notice["content"]


def test_moved_warm_quiz_returns_to_its_project_with_the_saved_main_answer(runtime, ingress, monkeypatch, tmp_path_factory):
    """The first worker already read the Main interval. Its open session pins execution across a later move."""
    from copy import deepcopy
    from ouroboros.agent import OuroborosAgent
    from ouroboros.project_placement import pending_placement, readmit_placement, refresh_pending_placement
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.quiz_input_facts import bound_late_answer
    from supervisor.terminal_delivery import lineage_chat_id
    from supervisor.update_quiz_turn import append_post_answer_context
    from supervisor.worker_chat_lane import ConversationRefusal, admit_owner_turn, prepare_conversation_task

    root = runtime.root
    tx, _ = _assisted_lane(runtime, monkeypatch)
    tx.update(phase="materializing_assisted")
    destination = create_project(root, "reports", working_dir=str(tmp_path_factory.mktemp("reports")))["chat_id"]
    answer, _, _ = _waiting(root, ingress, 1)
    origin, late = answer["origin_message_ref"], answer["metadata"]["late_answer"]
    admit_owner_turn(1, "1. Yes", task_metadata={"origin_message_ref": origin, "late_answer": late})
    [seed] = runtime.workers.PENDING
    first = prepare_conversation_task(None, deepcopy(seed), root)
    assert OuroborosAgent._persist_running_record(SimpleNamespace(env=SimpleNamespace(drive_root=root)), first)
    tid = seed["id"]
    ctx = SimpleNamespace(task_id=tid, task_attempt=first["_execution_owner"]["task_attempt"], drive_root=root,
                          budget_drive_root=root, current_chat_id=1, task_metadata=first["metadata"])
    _web(root, ingress, 1, "withdraw", "Do not publish.")
    append_post_answer_context(ctx, [])
    seed.update(task_contract=deepcopy(first["task_contract"]), _owner_wait_resume={
        "reason": "sleep", "observed_runs": {"sessions": ["own-session"]}})
    binding = _move(runtime, tid)["binding"]
    assert refresh_pending_placement(root, seed, lane=True)
    assert readmit_placement(root, seed, running={}, pending=[seed])
    returned = prepare_conversation_task(None, deepcopy(seed), root)
    assert returned["chat_id"] == destination == lineage_chat_id(root, returned, tid)
    assert returned["project_id"] == "reports" and returned["_project_admission"]["frozen"]
    assert returned["task_contract"] == first["task_contract"] and not returned.get("workspace_root")
    assert returned["metadata"]["resource_intent"]["kind"] == "system_repo"
    assert pending_placement(root, returned)["bound_at"] == binding["bound_at"]
    stored = project_binding_for_task(root, tid, strict=True)
    assert stored["source_ref"] == origin == returned["origin_message_ref"] == returned["metadata"]["origin_message_ref"]
    assert stored["source_text"] == "1. Yes" and stored["bound_at"] == binding["bound_at"]
    opening = accepted_row(root, 1, origin["client_message_id"]).row
    assert bound_late_answer(opening) == returned["metadata"]["late_answer"] == late
    ctx.current_chat_id, ctx.project_id, ctx.task_metadata = destination, "reports", returned["metadata"]
    messages = []
    append_post_answer_context(ctx, messages)
    [withdrawal] = ctx.task_metadata["late_answer"][AFTER_ANSWER]
    assert (withdrawal["answer_room"], withdrawal["chat_id"], withdrawal["text"]) == (1, 1, "Do not publish.")
    assert "Do not publish." in messages[0]["content"]
    with pytest.raises(ConversationRefusal) as refused:
        prepare_conversation_task(None, {**deepcopy(seed), "chat_id": 1}, root)
    assert refused.value.code == "update_quiz_project_unavailable"


@pytest.mark.parametrize("moved", [None, "asker", "waiting"], ids=["project-mirror", "moved-asker", "moved-waiting-task"])
def test_cross_room_reply_to_displayed_question_keeps_only_its_chain(tmp_path, ingress, moved):
    root = tmp_path
    project = create_project(root, "reports")
    other = create_project(root, "other")["chat_id"]
    publication, display = (1, project["chat_id"]) if moved else (project["chat_id"], 1)
    task, (question, wrong_question), request = _waiting(root, ingress, publication)
    if moved:
        moved_opening = request if moved == "asker" else accepted_row(
            root, publication, task["origin_message_ref"]["client_message_id"],
        ).row
        ref, text = owner_row_source(moved_opening)
        bind_task_to_project(root, moved, project["id"], origin={"ref": ref, "text": text})

    def web(room, name, text, reply=""):
        return _web(root, ingress, room, name, text, reply)

    local = web(publication, "local", "A same-room correction.")
    web(display, "ambient", "Other room's unrelated discussion.")
    web(display, "ambient-chain", "Reply to ambient text only.", _address(local))
    wrong = web(display, "wrong-question", "Only for the other card.", wrong_question)
    web(publication, "wrong-chain", "Only for the same other card.", _address(wrong))
    web(other, "third-room", "Not an appearance of this card.", question)
    # The display card's ordinary Reply submits the publication row's address, not a synthesized mirror address.
    reply = web(display, "withdrawal", "Keep the report private.", question)
    assert reply["reply_to"]["address"] == question and reply["reply_to"]["chat_id"] == publication
    more = web(publication, "cross-back", "Use the redacted draft only.", _address(reply))
    web(display, "cross-again", "Do not share it today.", _address(more))
    notice = message_bus.log_chat("system", publication, 1, "Task saved", task_id=task["id"],
        record_type="restart_notice", client_message_id=f"update-quiz-queued:{task['id']}",
        message_meta={"role": "system", "system_type": "restart_notice", "about_work_task_id": task["id"]},
        require_write=True)
    unrelated_notice = message_bus.log_chat("system", publication, 1, "Uncertain status", task_id=task["id"],
        record_type="task_start_unconfirmed", message_meta={"role": "system", "system_type": "task_start_unconfirmed"},
        require_write=True)
    web(display, "uncertain-notice", "Not the saved notice.", _address(unrelated_notice))
    web(display, "named-notice", "Keep the queue entry but wait.", _address(notice))

    rows = post_answer_context(root, task)
    assert [(row["chat_id"], row["text"]) for row in rows] == [
        (publication, "A same-room correction."), (display, "Keep the report private."),
        (publication, "Use the redacted draft only."), (display, "Do not share it today."),
        (display, "Keep the queue entry but wait."),
    ]
    task["metadata"].update(origin_message_ref=task["origin_message_ref"])
    task["metadata"]["late_answer"][AFTER_ANSWER] = rows
    assert [row["content"] for row in waiting_answer_context(task["metadata"])] == [row["text"] for row in rows]


def test_named_owner_inject_in_publication_room_needs_no_command_binding(tmp_path, ingress, monkeypatch):
    room = create_project(tmp_path, "reports")["chat_id"]
    task, (question, _), _ = _waiting(tmp_path, ingress, room)

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}  # exercise the real route after its owner grant check

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    client = TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: ingress))

    def inject(chat, text, name=None, **extra):
        result = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"}, json={
            "chat_id": chat, "user_id": 28, "text": text, **({"client_message_id": name} if name else {}), **extra,
        })
        return result.status_code

    assert inject(room, "Do not publish the report.", "owner-correction") == 202
    assert inject(1, "Main ambient input.", "unaddressed-main") == 202
    assert inject(1, "I meant a private draft.", "addressed-main", reply_to=question) == 202
    assert inject(room, "Uncorrelated injection.") == 202
    assert inject(room, "A host control, not words.", "host-control", ui_control={"name": "control"}) == 400
    message_bus.accept_local_message(ingress, tmp_path, "Transcript, not an owner inject.", chat_id=room,
        user_id=1, source="live_call", client_message_id="asr")
    row = accepted_row(tmp_path, room, "owner-correction").row
    assert row["source"] == "skill:reviewed-connector" and row["ingress_process"]
    assert [row["text"] for row in post_answer_context(tmp_path, task)] == [
        "Do not publish the report.", "I meant a private draft.",
    ]


@pytest.mark.parametrize("forwarded", [True, False], ids=["forwarded", "typed"])
def test_a_forward_limits_nothing_while_the_answer_waits_and_a_reply_through_it_keeps_its_link(tmp_path, ingress, forwarded):
    """(#6637) Another writer's "send nothing" is no limit of the owner's, in the answer's own room or as a Reply to its
    question elsewhere. The owner's own Reply to that forward still reaches the answer: only the chain links it from there."""
    room = create_project(tmp_path, "reports")["chat_id"]
    task, (question, _), _ = _waiting(tmp_path, ingress, room)
    message = {"message": {"forward_origin": {"type": "hidden_user", "sender_user_name": "Quiet Writer"}}} if forwarded else {}

    def said(chat, name, text, reply="", **transport):
        return message_bus.accept_local_message(ingress, tmp_path, text, chat_id=chat, user_id=28, client_message_id=name,
            source="skill:reviewed-connector", transport={"kind": "messenger", **transport},
            task_metadata={"reply_to": reply} if reply else {})[0]

    said(room, "ambient", "Send nothing at all.", **message)
    linked = said(1, "linked", "Never publish it.", question, **message)
    said(1, "own", "This one applies here too.", _address(linked))
    assert [row["text"] for row in post_answer_context(tmp_path, task)] == [
        *([] if forwarded else ["Send nothing at all.", "Never publish it."]), "This one applies here too."]


def test_moved_waiting_work_card_anchors_only_its_exact_reply_chain(tmp_path, ingress):
    from ouroboros.task_results import write_task_result

    display = create_project(tmp_path, "reports")
    room = display["chat_id"]
    other = create_project(tmp_path, "other")["chat_id"]
    task, _, _ = _waiting(tmp_path, ingress, 1)
    origin = task["origin_message_ref"]
    bind_task_to_project(tmp_path, task["id"], display["id"], origin={"ref": origin, "text": "1. Yes"})
    write_task_result(tmp_path, task["id"], "scheduled", chat_id=room)
    write_task_result(tmp_path, "neighbor", "scheduled", chat_id=room)

    _web(tmp_path, ingress, room, "ambient", "Unaddressed in the moved Project.")
    wrong = _web(tmp_path, ingress, room, "neighbor", "For neighboring work.", "task:neighbor")
    assert wrong["reply_to"]["kind"] == "work_card"
    _web(tmp_path, ingress, other, "foreign", "Not from the moved Project.", "task:waiting")
    correction = _web(tmp_path, ingress, room, "correction", "Keep the report private.", "task:waiting")
    assert correction["reply_to"]["kind"] == "work_card" and "row_sha256" not in correction["reply_to"]
    _web(tmp_path, ingress, 1, "linked", "Use the redacted draft only.", _address(correction))

    rows = post_answer_context(tmp_path, task)
    assert [(row["chat_id"], row["text"]) for row in rows] == [
        (room, "Keep the report private."), (1, "Use the redacted draft only."),
    ]
    assert rows[0]["reply_to"]["address"] == "task:waiting"
    task["metadata"]["origin_message_ref"] = origin
    task["metadata"]["late_answer"][AFTER_ANSWER] = rows
    assert [row["content"] for row in waiting_answer_context(task["metadata"])] == [row["text"] for row in rows]


def test_unnamed_host_inject_counts_only_after_canonical_dequeue(tmp_path, ingress, monkeypatch):
    import server

    room = create_project(tmp_path, "reports")["chat_id"]
    unrelated = create_project(tmp_path, "unrelated")["chat_id"]
    task, (question, wrong_question), _ = _waiting(tmp_path, ingress, room)

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_args, **_kwargs: None)
    routed = []
    monkeypatch.setattr(server, "_route_owner_message", lambda _bridge, _ctx, incoming: routed.append(incoming))

    with TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: ingress)) as client:
        def inject(chat, text, **extra):
            response = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"}, json={
                "chat_id": chat, "user_id": 28, "text": text, **extra,
            })
            assert response.status_code == 202 and response.json() == {"ok": True, "status": "queued"}

        inject(room, "Hold the report.")
        inject(1, "Keep the draft private.", reply_to=question)
        inject(1, "Unrelated Main conversation.")
        inject(room, "For a different question.", reply_to=wrong_question)
        inject(unrelated, "Reply from some other room.", reply_to=question)
        inject(room, "Run selected action", ui_control={"name": "button"})

    # A lookalike on the raw bus with the same source label and caller metadata is not the host's grant proof.
    ingress.enqueue_local_message("Raw queue text.", chat_id=room, user_id=28, source="skill:reviewed-connector",
                                  task_metadata={"_authenticated_inject": True, "dequeued_inject": True})
    assert post_answer_context(tmp_path, task) == []
    ctx = SimpleNamespace(load_state=lambda: {"owner_id": 1, "owner_chat_id": 1})
    server._process_bridge_updates(ingress, 0, ctx, timeout=0)
    records = {item.row["text"]: item for item in inbound_since(tmp_path, {room, 1, unrelated},
                                                              task["metadata"][WAITING_ANSWER_SEQ])}
    for text in ("Hold the report.", "Keep the draft private."):
        row = records[text]
        assert row.row["client_message_id"].startswith("host-")
        assert row.row["dequeued_inject"] is True and "ingress_process" not in row.row
        assert row.dispatch == "none"
    assert "dequeued_inject" not in records["Raw queue text."].row
    assert "Run selected action" not in records
    assert [row["text"] for row in post_answer_context(tmp_path, task)] == ["Hold the report.", "Keep the draft private."]
    assert {"Hold the report.", "Keep the draft private.", "Raw queue text."} <= {row["text"] for row in routed}


def test_unnamed_inject_replay_rejoins_its_row_but_next_bridge_has_a_new_identity(tmp_path, ingress, monkeypatch):
    import server

    room = create_project(tmp_path, "reports")["chat_id"]
    text = "Keep the report private."

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    monkeypatch.setattr(server.display_projections, "record_owner_activity", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server, "_route_owner_message", lambda *_args: None)
    ctx = SimpleNamespace(load_state=lambda: {"owner_id": 1, "owner_chat_id": 1})

    def drain_and_replay(bridge):
        with TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: bridge)) as client:
            response = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"},
                                   json={"chat_id": room, "user_id": 28, "text": text})
            assert response.status_code == 202
        [update] = bridge.get_updates(offset=0, timeout=0)
        assert update["update_id"] == 1  # the counter restarts, the stored identity must not
        for _ in range(2):
            assert bridge.requeue_updates([update]) == 1
            server._process_bridge_updates(bridge, 0, ctx, timeout=0)

    drain_and_replay(ingress)
    task, _, _ = _waiting(tmp_path, ingress, room)
    assert post_answer_context(tmp_path, task) == []
    drain_and_replay(message_bus.LocalChatBridge())
    first, second = [item for item in inbound_since(tmp_path, {room}, 0) if item.row["text"] == text]
    assert first.row["client_message_id"] != second.row["client_message_id"]
    assert first.seq < task["metadata"][WAITING_ANSWER_SEQ] < second.seq
    [limit] = post_answer_context(tmp_path, task)
    assert limit["row_sha256"] == row_address(second.row)["row_sha256"]


def _external_binding(root, publication, unknown=None, *, primary=False):
    from supervisor import state_initialization
    from supervisor.state import mark_unconfirmed

    path = root / "state" / "state.json"
    identity = state_initialization.mark_pending(root, origin="first_boot")
    state = dict(initialization_id=identity, owner_id=1, owner_chat_id=1,
                 owner_external_id=36, owner_external_chat_id=publication)
    if primary:
        state.update(owner_id=36, owner_chat_id=publication, owner_external_id=None, owner_external_chat_id=None)
    if unknown:
        mark_unconfirmed(state, unknown)
    path.write_text(json.dumps(state), encoding="utf-8")
    assert state_initialization.complete(root, identity, adopted=False)


@pytest.mark.parametrize("known", [True, False], ids=["bound-main", "unconfirmed-binding"])
def test_non_telegram_main_publication_can_receive_unquoted_web_withdrawal(tmp_path, ingress, known):
    publication = 83
    _external_binding(tmp_path, publication, None if known else "owner_external_chat_id")
    project = create_project(tmp_path, "unrelated")["chat_id"]
    task, (question, wrong_question), _ = _waiting(tmp_path, ingress, publication)
    _web(tmp_path, ingress, 1, "withdrawal", "Withdraw the publication.")
    _web(tmp_path, ingress, 1, "wrong", "For the wrong question.", wrong_question)
    _web(tmp_path, ingress, project, "other-project", "For a different project.", question)
    message_bus.accept_local_message(ingress, tmp_path, "Wrong Telegram chat identity.", chat_id=publication,
        user_id=publication, source="skill:telegram", client_message_id="tg:fake")
    rows = post_answer_context(tmp_path, task)
    assert [(row["chat_id"], row["text"]) for row in rows] == ([(1, "Withdraw the publication.")] if known else [])


@pytest.mark.parametrize("mode", ["linked-main", "unknown-chat", "unknown-sender", "project", "primary-main",
                                  "primary-unconfirmed", "primary-external-unknown", "primary-project-room"])
def test_web_main_accepts_only_linked_reply_of_bound_external_owner(tmp_path, ingress, monkeypatch, mode):
    external = create_project(tmp_path, "collision")["chat_id"] if mode == "primary-project-room" else 83
    _external_binding(tmp_path, external, {
        "unknown-chat": "owner_external_chat_id", "unknown-sender": "owner_external_id",
        "primary-unconfirmed": "owner_id", "primary-external-unknown": "owner_external_chat_id",
    }.get(mode), primary=mode.startswith("primary-"))
    publication = create_project(tmp_path, "reports")["chat_id"] if mode == "project" else 1
    task, (question, other_question), _ = _waiting(tmp_path, ingress, publication)

    async def authenticate(_ctx, token, permission, *, urgent=False):
        assert (token, permission) == ("test-token", "inject_chat")
        return "reviewed-connector", {}

    monkeypatch.setattr(host_service, "_authenticated", authenticate)
    with TestClient(host_service.create_host_service_app(tmp_path, bridge_getter=lambda: ingress)) as client:
        def inject(room, user, name, text, reply=""):
            response = client.post("/chat/inject", headers={"X-Skill-Token": "test-token"}, json={
                "chat_id": room, "user_id": user, "client_message_id": name, "text": text,
                **({"reply_to": reply} if reply else {}),
            })
            assert response.status_code == 202
            return accepted_row(tmp_path, room, name).row

        inject(82, 36, "other-room", "Different room.", question)
        inject(external, 37, "other-user", "Different sender.", question)
        inject(external, 36, "ambient", "No reply at all.")
        inject(external, 36, "other-question", "Not this question.", other_question)
        correction = inject(external, 36, "correct-reply", "Keep it private.", question)
    assert correction["reply_to"]["address"] == question
    _web(tmp_path, ingress, publication, "linked", "Use redactions.", _address(correction))

    assert [(row["chat_id"], row["text"]) for row in post_answer_context(tmp_path, task)] == (
        [(external, "Keep it private."), (1, "Use redactions.")] if mode in {"linked-main", "primary-main"} else [])
