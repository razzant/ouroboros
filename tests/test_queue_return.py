"""Synthetic queues only. No checkout, server, worker, signal or model."""
from __future__ import annotations

from pathlib import Path

import pytest

from ouroboros import store_switch
from ouroboros.work_stop import continuation_refusal, current_stop
from supervisor import queue, queue_return, queue_snapshot
from supervisor import queue_transfer as transfer
from tests._budget_pause_exact_helpers import _install_queue
from tests._queue_transfer import (
    ALIVE,
    DISPATCH,
    INTENT,
    SNAP,
    _files,
    _land,
    _pause,
    _pending,
    _read,
    _receipt,
    _results,
    _save,
    _switch,
    _task,
    _verified_return,
    _write,
)
from tests._queue_transfer import profile as profile
from tests._queue_transfer import root as root


def _queues(root):
    return {path: data for path, data in _files(root).items() if path.parts[0].startswith("queue")}


def _stop(root, tid, **extra):
    _write(root / "state/cancel_intents.json", {"schema_version": 1, "intents": {tid: {
        "task_id": tid, "request_id": "ci_123456789012", "state": "requested", "scope": "single",
        "source": "owner", "generation": 0, **extra}}})


def test_first_switch_before_state_exists(tmp_path, monkeypatch):
    root = tmp_path / "first"
    root.mkdir()
    checks = []
    original = transfer.confirm_absent
    monkeypatch.setattr(transfer, "confirm_absent", lambda path: (checks.append(path), original(path)))
    assert not transfer.packet_pending(root) and checks == [root / "state"]
    assert not list(root.iterdir())
    for path, intent in ((root, INTENT), (root / "missing", None)):
        with pytest.raises(FileNotFoundError):
            transfer.packet_pending(path, intent=intent)


@pytest.mark.parametrize("failure", ["missing", "not_directory", "unreadable"])
def test_unproved_absence_of_state_is_not_a_first_switch(root, monkeypatch, failure):
    state = root / "state"
    if failure == "missing":
        def lost(path):
            state.rename(root / "moved")
            return False
        monkeypatch.setattr(transfer, "_present", lost)
    elif failure == "unreadable":
        original = Path.lstat
        def refused(path):
            if path == state:
                raise PermissionError("unavailable")
            return original(path)
        monkeypatch.setattr(Path, "lstat", refused)
    else:
        state.rename(root / "moved")
        state.write_bytes(b"foreign")
    with pytest.raises((ValueError, OSError)):
        transfer.packet_pending(root)


def test_open_switch_only_allows_its_own_abandonment(root, monkeypatch):
    packet = _switch(root, _task("saved"), consume=False)
    before = _files(root)
    monkeypatch.setattr(queue_snapshot, "_look", lambda *_: pytest.fail("read before return"))
    _install_queue(root, monkeypatch)
    assert queue.restore_pending_from_snapshot() == 0 and queue_snapshot.saved_queue_undecided()
    assert queue.publish_queue_snapshot("startup") is not True
    assert (packet / SNAP).read_bytes() == before[Path("queue_transfer") / SNAP][1]
    monkeypatch.setattr(queue, "INITIALIZED", False)  # original cold switch owner
    transfer.abandon(root, intent=INTENT)
    assert not packet.exists() and (root / "state" / SNAP).is_file()


def test_public_step_cannot_replace_a_missing_private_seal(root):
    _save(root, _task("waiting"))
    step = transfer.isolate(root, intent=INTENT)
    _receipt(root, step)
    (root / "state/switch_intent.json").unlink()  # consumption skipped validate
    before = _files(root)
    with pytest.raises(ValueError, match="receipt"):
        transfer.validate_landed(root, intent=INTENT, step=step)
    with pytest.raises(ValueError, match="receipt"):
        queue_return.before_restore(root)
    assert _files(root) == before


def test_return_after_first_identity_uses_original_directories_and_rejects_a_copy(root):
    path = root / "state/install.json"
    path.unlink()
    _save(root, _task("held"))
    step = transfer.isolate(root, intent=INTENT)
    _land(root, step)
    _write(path, {"root": str(root), "id": "another", "copied_from": ["previous"]})
    with pytest.raises(ValueError):
        transfer.read_packet(root, intent=INTENT, step=step)
    _write(path, {"root": str(root), "id": "new"})
    transfer.validate_landed(root, intent=INTENT, step=step)
    assert _verified_return(root, step)["pending"][0]["id"] == "held"


@pytest.mark.parametrize("cut", ["manifest", "queue_transfer"])
@pytest.mark.parametrize("outcome", ["resume", "withdraw", "foreign"])
def test_interrupted_claim_has_one_recoverable_name(root, monkeypatch, cut, outcome):
    _save(root, _task("waiting"))
    packet = root / transfer.PACKET_REL
    stage = packet.with_suffix(".claim")
    rename, original = transfer.rename_exclusive, _files(root)
    existing = set(packet.parent.iterdir())

    def interrupted(source, target):
        if target.name == cut:
            raise OSError("before claim")
        rename(source, target)

    with monkeypatch.context() as fault:
        fault.setattr(transfer, "rename_exclusive", interrupted)
        with pytest.raises(OSError, match="before claim"):
            transfer.isolate(root, intent=INTENT)
    assert set(packet.parent.iterdir()) - existing == {stage}
    if outcome == "foreign":
        (stage / "manifest").write_bytes(b"unknown")
        before = _files(root)
        for op in (transfer.isolate, transfer.abandon):
            with pytest.raises((ValueError, OSError)):
                op(root, intent=INTENT)
        assert _files(root) == before
        return
    if outcome == "withdraw":
        transfer.abandon(root, intent=INTENT)
        assert _files(root) == original
    else:
        step = transfer.isolate(root, intent=INTENT)
        _land(root, step)
        assert _verified_return(root, step)["pending"][0]["id"] == "waiting"
    assert not stage.exists() and not packet.exists()


def test_two_distinct_transfers_keep_both_originals_and_only_the_latest_publication(root):
    packet = _switch(root, _task("first"))
    first = _read(packet / "receipt")["step"]
    _save(root, _task("second"), legacy=True)
    queue_return.before_restore(root)
    state = root / "state"
    archive = state / ("queue_returned-" + first["sha256"])

    def evidence():
        return {p.relative_to(archive): (p.stat().st_mode, p.read_bytes()) for p in archive.rglob("*") if p.is_file()}

    originals = evidence()
    assert originals and set(_pending(root)) == {"first", "second"}
    # A normal publisher has since certified those held rows. The next
    # switch is a distinct request for the same target, on the same drive.
    _save(root, *_pending(root).values())
    intent = {**INTENT, "requested_at": "2026-01-02T00:00:00+00:00"}
    _write(state / "switch_intent.json", intent)
    with pytest.raises(ValueError, match="different intent"):
        transfer.freeze(root, intent=intent)
    # The switch owner publishes this attempt's receipt before freezing the queue.
    _write(state / "switch_receipt.json", {"intent": intent, "steps": {}})
    transfer.freeze(root, intent=intent)
    latest = transfer.isolate(root, intent=intent)
    _write(state / "switch_receipt.json", {"intent": intent, "steps": {"queue": latest}})
    transfer.validate(root, intent=intent, step=latest)
    (state / "switch_intent.json").unlink()
    transfer._COLD.clear()
    _save(root, _task("third"), legacy=True)
    queue_return.before_restore(root)
    queue_return.verify_returned(root, intent=intent, step=latest)
    assert set(_pending(root)) == {"first", "second", "third"}
    assert evidence() == originals
    assert set(state.glob("queue_returned-*")) == {archive, state / ("queue_returned-" + latest["sha256"])}
    assert latest["sha256"] != first["sha256"]
    with pytest.raises((OSError, ValueError)):
        queue_return.verify_returned(root, intent=INTENT, step=first)


def test_verify_returned_needs_the_original_and_applied_publication(root, monkeypatch):
    packet = _switch(root, _task("saved"))
    step = _read(packet / "receipt")["step"]
    _save(root, _task("later"), legacy=True)
    queue_return.before_restore(root)
    returned = packet.with_name("queue_returned-" + step["sha256"])
    monkeypatch.setattr(queue_return, "_records", lambda *_: pytest.fail("reopened task decisions"))
    before = _files(root)
    assert queue_return.verify_returned(root, intent=INTENT, step=step) is None
    for intent, other in (({**INTENT, "reason": "other"}, step), (INTENT, {**step, "extra": True})):
        with pytest.raises(ValueError):
            queue_return.verify_returned(root, intent=intent, step=other)
    assert _files(root) == before
    for pending in (packet, packet.parent / "switch_intent.json"):
        pending.touch()
        with pytest.raises((OSError, ValueError)):
            queue_return.verify_returned(root, intent=INTENT, step=step)
        pending.unlink()
    (returned / "applied").rename(returned / "returning")
    with pytest.raises((OSError, ValueError)):
        queue_return.verify_returned(root, intent=INTENT, step=step)


@pytest.mark.parametrize("name", ["original", "before", SNAP, DISPATCH, ALIVE, "install.json"])
def test_verify_returned_rejects_changed_files_without_repair(root, name):
    packet = _switch(root, _task("first"))
    step = _read(packet / "receipt")["step"]
    _save(root, _task("second"), legacy=True)
    queue_return.before_restore(root)
    returned = packet.with_name("queue_returned-" + step["sha256"])
    originals = {"original": returned / SNAP, "before": returned / "applied" / (SNAP + ".old")}
    path = originals.get(name, packet.parent / name)
    path.write_bytes(path.read_bytes() + b" ")  # still valid JSON
    changed = _files(root)
    with pytest.raises(ValueError):
        queue_return.verify_returned(root, intent=INTENT, step=step)
    assert _files(root) == changed


def test_verify_returned_checks_digest_before_addressing_a_packet(root):
    for digest in ("a" * 63, "A" * 64, "../" + "a" * 61, None):
        step = {"status": "completed", "sha256": digest}
        with pytest.raises(ValueError, match="digest"):
            queue_return.verify_returned(root, intent=INTENT, step=step)


def test_verify_checked_switch_requires_the_unchanged_publication(root):
    _save(root)
    transfer.freeze(root, intent=INTENT, check_only=True)
    step = transfer.isolate(root, intent=INTENT, check_only=True)
    _receipt(root, step)
    (root / "state/switch_intent.json").unlink()
    transfer._COLD.clear()
    before = _files(root)
    assert queue_return.verify_returned(root, intent=INTENT, step=step) is None
    assert _files(root) == before
    _save(root, _task("newer"))
    with pytest.raises(ValueError):
        queue_return.verify_returned(root, intent=INTENT, step=step)


def test_refused_import_can_leave_a_stale_ending_only_for_its_own_id(root):
    from ouroboros import store, store_import

    _switch(root, _task("saved"))
    _results(root, saved={"status": "completed", "chat_id": 1, "task_attempt": 1})
    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_import.OCCUPIED, {"saved": "task_id_mismatch"})
    before = _queues(root)
    with pytest.raises(ValueError, match="for saved"):
        queue_return.before_restore(root)
    assert _queues(root) == before
    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_import.OCCUPIED, {"unrelated": "task_id_mismatch"})
    queue_return.before_restore(root)
    assert not _pending(root)


@pytest.mark.parametrize("bad", ["_budget_pause_resume", "_owner_wait_resume", "_seed_return",
                                 "_continuation_prepared", "_terminalization_retry", "_working_recovery"])
def test_unsupported_handoff_refused_before_export_or_move(root, bad):
    _save(root, _task("job", **{bad: {"source_task_id": "job"}}))
    before = _files(root)
    for op in (transfer.freeze, transfer.isolate):
        with pytest.raises(ValueError, match="job"):
            op(root, intent=INTENT)
        assert _files(root) == before


def test_both_writers_held_before_first_look_and_real_resume(root, monkeypatch):
    from ouroboros import delegate_recovery

    _results(root, first={"host_admission": {"token": "another-token", "status": "accepted"}},
             second={}, old={})
    _switch(root, _task("first"), _task("second"))
    _write(root / "state/switch_receipt.json", {"intent": {**INTENT, "requested_at": "later"}, "steps": {}})
    old = {"id": "old", "type": "task", "chat_id": 1, "text": "legacy"}
    _save(root, old, legacy=True)
    q, state, workers = _install_queue(root, monkeypatch)
    original = queue_snapshot._look
    def inspect(*args):
        rows = _pending(root)
        assert set(rows) == {"first", "second", "old"}
        assert all(current_stop(task)["door"] == "app_stop" for task in rows.values())
        assert rows["first"]["text"] == _task("first")["text"]
        assert not transfer.packet_pending(root)
        return original(*args)
    monkeypatch.setattr(queue_snapshot, "_look", inspect)
    # Even a valid Restart receipt whose id collides cannot select the transfer.
    transaction = {"queue_ids": ["first", "old"], "transaction_id": "restart"}
    spent = []
    monkeypatch.setattr(delegate_recovery, "restart_receipt", lambda *_a, **_k: {
        "returns": transaction, "restriction": {}})
    monkeypatch.setattr(queue_snapshot, "spend_queue_return", lambda _, receipt, waiting: not spent.append(receipt))
    assert q.restore_pending_from_snapshot() == 3
    assert spent == [transaction] and not queue_snapshot.saved_return_basis(root)["queue_ids"]
    rows = {t["id"]: t for t in workers.PENDING}
    assert rows["first"]["admitted_dispatch"] == "none" and "admitted_dispatch" not in rows["old"]
    assert continuation_refusal(rows["old"])["dispatch_unknown"]
    monkeypatch.setattr(state, "budget_remaining", lambda *_a, **_k: 5.0)
    assert not q.resume_budget_paused_task("old")["ok"]
    assert q.resume_budget_paused_task("first")["ok"] and not current_stop(rows["first"])
    assert current_stop(rows["second"])


@pytest.mark.parametrize("case", ["absent", "return", "conflict"])
def test_providerless_gate_after_import_before_recovery(root, monkeypatch, case):
    import sys

    from ouroboros import delegate_custody_current, startup_migrations, store
    from ouroboros.work_stop import stop_record
    from supervisor.events_budget import hold_result_fields

    if case != "absent":
        _switch(root, _task("waiting"), _task("done"))
        _save(root, _task("later"), legacy=True)
    else:
        (root / "state/switch_intent.json").unlink()
    panic = stop_record("panic_hold", held_at="later", binding={"root_task_id": "waiting"})
    _results(root, waiting=hold_result_fields(panic, "panic_hold"),
             done={"status": "completed", "task_attempt": 1, "chat_id": 2 if case == "conflict" else 1})
    before = _queues(root)
    boot, sequence = store_switch._Boot(), []

    def imported(path, **kwargs):
        # _run's service thread alone can open a writer inside the window.
        with store.open_store(path, write=True, barrier=True):
            sequence.append(("import", store.migrating(path)))
        return {"status": "unchanged"}

    end = store.end_import

    def publish(path):
        sequence.append(("publish", store.migrating(path), _pending(path) if case != "absent" else {}))
        end(path)

    monkeypatch.setattr(store_switch, "_resume", lambda *_: {"status": "nothing_pending"})
    monkeypatch.setattr(startup_migrations, "prepare_startup_state", imported)
    monkeypatch.setattr(delegate_custody_current, "flush_outbox", lambda *_: None)
    monkeypatch.setattr(store, "end_import", publish)
    if case == "absent":
        monkeypatch.setitem(sys.modules, "supervisor.queue_return", None)
        monkeypatch.setitem(sys.modules, "supervisor.queue_transfer", None)
    boot.steps.append(lambda: sequence.append(("recovery", store.store_ready(root))))
    store.begin_import(root)
    try:
        store_switch._run(root, root, boot, lambda: pytest.fail("unexpected restart"))
        assert sequence[0] == ("import", True)
        if case == "conflict":
            assert "chat_id" in boot.outcome["error"] and store.migrating(root)
            assert len(sequence) == 1 and _queues(root) == before
            return
        assert boot.published and sequence[1][:2] == ("publish", True) and sequence[2:] == [("recovery", True)]
        if case == "return":
            rows = sequence[1][2]
            assert set(rows) == {"waiting", "later"} and rows["waiting"]["_budget_pause_hold"] == panic
            assert current_stop(rows["later"])["door"] == "app_stop"
    finally:
        end(root)


def test_no_packet_no_writer_or_receipt_reads_and_no_publication_poll(root, monkeypatch):
    q, _, _ = _install_queue(root, monkeypatch)
    probes, stat = [], Path.lstat
    def observed(path):
        if path == root / transfer.PACKET_REL:
            probes.append(path)
        return stat(path)
    monkeypatch.setattr(Path, "lstat", observed)
    monkeypatch.setattr(queue_return, "_source", lambda *_: pytest.fail("no receipt"))
    assert q.restore_pending_from_snapshot() == 0
    assert q.publish_queue_snapshot("startup") is True
    assert q.publish_queue_snapshot("other") is True
    assert probes == [root / transfer.PACKET_REL]


def test_original_restriction_only_applies_to_the_work_it_caught(root, monkeypatch):
    with monkeypatch.context() as outgoing:
        outgoing.setattr(transfer, "_door", lambda *_: "owner_restart")
        _switch(root, _task("original"))
    _save(root, _task("later"))
    queue_return.before_restore(root)
    rows = _pending(root)
    assert current_stop(rows["original"])["door"] == "owner_restart"
    assert current_stop(rows["later"])["door"] == "app_stop"


@pytest.mark.parametrize("changed", [{"_attempt": 2}, {"root_task_id": "different"},
                                     {"_admission_owner_token": "different"}, {"project_id": "different"},
                                     {"origin_message_ref": {"from": "different"}}, {"text": "new input"}])
def test_conflict_keeps_both_until_authoritative_resolution(root, changed):
    packet = _switch(root, _task("same"))
    _save(root, _task("same", **changed))
    before = _queues(root)
    with pytest.raises(ValueError, match="conflicting"):
        queue_return.before_restore(root)
    # Even a real ending of the first assignment says nothing about the second.
    _results(root, same={"status": "completed", "task_attempt": 1, "chat_id": 1,
                         "api_admission": {"token": "reservation-same", "status": "accepted"}})
    with pytest.raises(ValueError, match="conflicting"):
        queue_return.before_restore(root)
    assert _queues(root) == before
    _save(root, _task("same"), _task("new"))
    queue_return.before_restore(root)
    assert not packet.exists() and set(_pending(root)) == {"new"}


def test_stronger_stop_and_current_dispatch_evidence_win(root):
    from ouroboros.work_stop import stop_record

    _switch(root, _task("same"), _task("issued"), _task("ended"))
    stronger = stop_record("panic_hold", held_at="prior")
    _save(root, _task("same", _budget_pause_hold=stronger))
    _results(root, issued={"admitted_dispatch": "possible", "admitted_dispatch_attempt": 1},
             ended={"status": "cancel_requested", "chat_id": 1})
    queue_return.before_restore(root)
    rows = _pending(root)
    assert set(rows) == {"same", "issued"}
    assert rows["same"]["_budget_pause_hold"] == stronger
    assert rows["issued"]["admitted_dispatch"] != "none" and continuation_refusal(rows["issued"])["dispatch_unknown"]


def test_cancel_projection_beats_its_queued_row(root):
    from supervisor.ended_work_helpers import WORK_FINISHED

    _switch(root, _task("cancelled"), _task("other"))
    _results(root, cancelled={"chat_id": 1, "task_attempt": 1})
    _stop(root, "cancelled", task_id="other")
    before = _queues(root)
    with pytest.raises(ValueError, match="Stop"):
        queue_return.before_restore(root)
    assert _queues(root) == before
    _stop(root, "cancelled")
    path = root / "state/cancel_intents.json"
    doc = _read(path)
    doc["intents"]["other"] = {**doc["intents"]["cancelled"], "task_id": "other", "source": WORK_FINISHED}
    _write(path, doc)
    queue_return.before_restore(root)
    assert set(_pending(root)) == {"other"}
    assert _read(path) == doc


def test_unbound_stop_cannot_hide_a_conflict_at_freeze(root):
    _save(root, _task("job"))
    _stop(root, "job")
    before = _queues(root)
    with pytest.raises(ValueError, match="job"):
        transfer.freeze(root, intent=INTENT)
    assert _queues(root) == before


@pytest.mark.parametrize("change", [
    {"task_attempt": 2}, {"task_attempt": True}, {"task_attempt": None}, {"parent_task_id": "elsewhere"},
    {"metadata": {"root_task_id": "another"}}, {"metadata": {"budget_drive_root": "another"}},
    {"project_id": "another"}, {"origin_message_ref": {"chat_id": 1, "id": "another"}},
    {"promotion_admission": {"routing_token": "another"}},
    {"workspace_preparation": {"token": "other"}}, {"continuation_admission": {"binding": {"successor_task_id": "new"}}},
    {"schedule_admission": {"task": {"id": "new"}}},
    {"execution_owner": {"task_id": "another", "task_attempt": 1}},
    {"admitted_dispatch_attempt": 2}, {"chat_id": None},
])
def test_ending_must_belong_to_its_row_even_without_a_duplicate(root, change):
    _switch(root, _task("kept"))
    _save(root, _task("old"), legacy=True)
    _results(root, old={"status": "completed", "task_attempt": 1, "chat_id": 1, **change})
    before = _queues(root)
    with pytest.raises(ValueError, match="old"):
        queue_return.before_restore(root)
    assert _queues(root) == before


@pytest.mark.parametrize("decision", ["intent", "latch", "ending"])
def test_previous_attempt_cannot_retire_the_receiver_of_its_saved_work(root, decision):
    recovery = {"source_task_id": "job", "from_attempt": 1, "source_ref": _pause("job")["source_ref"]}
    _switch(root, _task("job", _attempt=2, _working_recovery=recovery, admitted_dispatch="possible"))
    if decision == "intent":
        _stop(root, "job")
    status = {"intent": "scheduled", "latch": "cancel_requested", "ending": "failed"}[decision]
    _results(root, job={"status": status, "task_attempt": 1, "chat_id": 1})
    before = _queues(root)
    with pytest.raises(ValueError, match="attempt"):
        queue_return.before_restore(root)
    assert _queues(root) == before
    _results(root, job={"status": status, "task_attempt": 2, "chat_id": 1})
    queue_return.before_restore(root)
    assert not _pending(root)


def test_new_id_retry_needs_the_reciprocal_settled_leaf(root):
    _switch(root, _task("first"))
    retry = {"root_task_id": "first", "delegation_role": "root", "original_task_id": "first", "timeout_retry_from": "first"}
    _save(root, _task("later"), _task("leaf", _attempt=2, **retry))
    predecessor = {"status": "interrupted", "task_attempt": 1, "chat_id": 1,
                   "status_reconciled_from": "cancel_requested", "superseded_by": "leaf", "retry_task_id": "leaf"}
    leaf = {**retry, "status": "completed", "task_attempt": 2, "chat_id": 1, "supersedes_task_id": "first"}
    _results(root, first=predecessor, leaf={**leaf, "supersedes_task_id": "other"})
    before = _queues(root)
    with pytest.raises(ValueError, match="retry"):
        queue_return.before_restore(root)
    assert _queues(root) == before
    _results(root, leaf=leaf)
    queue_return.before_restore(root)
    assert set(_pending(root)) == {"later"}


def test_physical_zero_and_legacy_attempt_are_read_from_their_own_writers(root):
    _switch(root, _task("turn", _is_direct_chat=True))
    _save(root, {"id": "old", "chat_id": "1", "text": "queued"}, legacy=True)
    _results(root, turn={"status": "completed", "chat_id": 1, "task_attempt": 0,
                         "execution_owner": {"kind": "direct", "task_id": "turn", "task_attempt": 0}},
             old={"status": "cancelled", "chat_id": 1})
    queue_return.before_restore(root)
    assert not _pending(root)


def test_pause_landed_after_snapshot_and_activity_and_fences_survive(root):
    first = {"root_task_id": "first", "status": "paused", "fence_id": "a"}
    second = {"root_task_id": "second", "status": "paused", "fence_id": "b"}
    debt = {"event": {"event_id": "one", "type": "budget_scope_paused", "task_id": "first", "pause_id": "p"}}
    _switch(root, _task("first"), budget_root_fences=[first], park_activity=[debt])
    _save(root, _task("second"), budget_root_fences=[second])
    _results(root, first={"budget_pause": _pause("first")})
    queue_return.before_restore(root)
    saved, task = transfer.read_inputs(root), _pending(root)["first"]
    assert saved.snapshot["park_activity"] == [debt]
    assert saved.dispatch["budget_root_fences"] == [first, second]
    assert task["_budget_pause"]["checkpoint"]["source_ref"] == _pause("first")["source_ref"]
    assert current_stop(task)["door"] == "app_stop" and task["admitted_dispatch"] != "none"


def test_different_saved_point_refused_at_freeze(root):
    from ouroboros.budget_pause import exact_pause_marker

    pause = _pause("job")
    _results(root, job={"budget_pause": pause})
    marker = exact_pause_marker(pause)
    marker["checkpoint"]["source_ref"] = {**pause["source_ref"], "sha256": "b" * 64}
    _save(root, _task("job", _budget_pause=marker))
    with pytest.raises(ValueError, match="pause sources"):
        transfer.freeze(root, intent=INTENT)
    assert not transfer.packet_pending(root)


def test_cancelled_card_cannot_replace_the_source_of_the_same_pause(root):
    from ouroboros.budget_pause import exact_pause_marker

    pause = _pause("job")
    _results(root, job={"budget_pause": pause})
    _switch(root, _task("job", _budget_pause=exact_pause_marker(pause)))
    other = {**pause, "source_ref": {**pause["source_ref"], "sha256": "b" * 64}}
    _results(root, job={"status": "cancelled", "chat_id": 1, "task_attempt": 1, "budget_pause": other})
    before = _queues(root)
    with pytest.raises(ValueError, match="pause sources"):
        queue_return.before_restore(root)
    assert _queues(root) == before


@pytest.mark.parametrize("cut", ["plan", SNAP, DISPATCH, ALIVE, "returning", "foreign", "different"])
def test_interrupted_preparation_only_replaces_verified_copies(root, monkeypatch, cut):
    packet = _switch(root, _task("first"))
    stage = packet / "preparing"
    _save(root, _task("later"))
    rename, before = queue_return.rename_exclusive, transfer.observe_inputs(root)

    def interrupted(source, target):
        if target.name == ("returning" if cut in {"foreign", "different"} else cut):
            raise OSError("before plan")
        rename(source, target)

    with monkeypatch.context() as fault:
        fault.setattr(queue_return, "rename_exclusive", interrupted)
        with pytest.raises(OSError, match="before plan"):
            queue_return.before_restore(root)
    assert stage.is_dir() and transfer.observe_inputs(root) == before
    if cut in {"foreign", "different"}:
        (stage / ("foreign" if cut == "foreign" else SNAP)).write_bytes(b"keep")
        damaged = _files(root)
        with pytest.raises(ValueError, match="staging"):
            queue_return.before_restore(root)
        assert _files(root) == damaged
        return
    step = _read(packet / "receipt")["step"]
    saved = _verified_return(root, step)
    assert {row["id"] for row in saved["pending"]} == {"first", "later"}
    archive = packet.with_name("queue_returned-" + step["sha256"])
    assert not (archive / "preparing").exists() and not packet.exists()


@pytest.mark.parametrize("cut", [1, 2, 3, 4, 5, 6])
def test_recover_each_interrupted_move(root, monkeypatch, cut):
    packet = _switch(root, _task("first"))
    _save(root, _task("second"))
    original, calls = transfer._move, []
    def interrupt(*args):
        original(*args)
        calls.append(True)
        if len(calls) == cut:
            raise OSError("process lost")
    with monkeypatch.context() as fault:
        fault.setattr(transfer, "_move", interrupt)
        with pytest.raises(OSError, match="process lost"):
            queue_return.before_restore(root)
    assert packet.is_dir()
    queue_return.before_restore(root)
    assert not packet.exists() and set(_pending(root)) == {"first", "second"}


def test_crash_after_verified_write_never_rolls_back_later_decisions(root, monkeypatch):
    packet = _switch(root, _task("released"), _task("gone"))
    step = _read(packet / "receipt")["step"]
    with monkeypatch.context() as fault:
        def crash(*_):
            raise OSError("not yet retired")
        fault.setattr(queue_return, "_retire", crash)
        with pytest.raises(OSError, match="not yet retired"):
            queue_return.before_restore(root)
    assert current_stop(_pending(root)["released"])
    _save(root, _task("released", text="newer assignment"), _task("new"))
    newer = transfer.read_inputs(root)
    queue_return.before_restore(root)
    assert not packet.exists() and transfer.read_inputs(root) == newer
    with pytest.raises(ValueError):
        queue_return.verify_returned(root, intent=INTENT, step=step)
    assert transfer.read_inputs(root) == newer


def test_crash_before_readback_rechecks_a_later_ending(root, monkeypatch):
    packet = _switch(root, _task("saved"))
    _save(root, _task("other"))
    read = transfer.read_inputs
    with monkeypatch.context() as fault:
        def unavailable(path):
            if (packet / "returning").exists():
                raise OSError("readback failed")
            return read(path)
        fault.setattr(transfer, "read_inputs", unavailable)
        with pytest.raises(OSError, match="readback"):
            queue_return.before_restore(root)
    assert (packet / "returning").exists()
    _results(root, saved={"status": "completed", "task_attempt": 1, "chat_id": 1})
    queue_return.before_restore(root)
    assert not packet.exists() and set(_pending(root)) == {"other"}


def test_crash_between_moves_rechecks_an_ending_even_if_the_id_is_still_terminal(root, monkeypatch):
    packet = _switch(root, _task("saved"))
    _save(root, _task("later"))
    before = _queues(root)
    _results(root, saved={"status": "completed", "chat_id": 1, "task_attempt": 1})
    move = transfer._move

    def interrupt(*args):
        move(*args)
        raise OSError("interrupted")

    with monkeypatch.context() as fault:
        fault.setattr(transfer, "_move", interrupt)
        with pytest.raises(OSError, match="interrupted"):
            queue_return.before_restore(root)
    _results(root, saved={"status": "cancelled", "chat_id": 2, "task_attempt": 1})
    with pytest.raises(ValueError, match="chat_id"):
        queue_return.before_restore(root)
    assert _queues(root) == before
    _results(root, saved={"status": "cancelled", "chat_id": 1, "task_attempt": 1})
    queue_return.before_restore(root)
    assert not packet.exists() and set(_pending(root)) == {"later"}


def test_bad_private_receipt_and_live_queue_protect_both_inputs(root, monkeypatch):
    packet = _switch(root, _task("saved"))
    _save(root, _task("older"))
    before = _files(root)
    with monkeypatch.context() as live:
        live.setattr(queue, "owns_live_queue", lambda *_: True)
        live.setattr(queue, "PENDING", [_task("unsaved")])
        with pytest.raises(ValueError, match="live queue"):
            queue_return.before_restore(root)
        assert queue.PENDING[0]["id"] == "unsaved" and _files(root) == before
    raw = _read(packet / "receipt")
    _write(packet / "receipt", {**raw, "door": "changed"})
    damaged = _files(root)
    with pytest.raises(ValueError, match="receipt"):
        queue_return.before_restore(root)
    assert _files(root) == damaged
