"""Boot gaps, append ordering, notice receipts and the housekeeping that waits on recovery."""
import inspect
import json
import time
from contextlib import contextmanager

import pytest

from ouroboros import obligations as o, startup_migrations as migrations
from ouroboros import server_maintenance as maintenance, task_results as results
from tests._cancel_intents_shared import qenv as _qenv
from tests._store_shared import seed_result, unavailable_store, unreadable_result

qenv = _qenv  # a module attribute, not an imported name a test parameter would redefine (F811)


def test_bad_cancel_row_is_a_gap_while_good_row_migrates(tmp_path, monkeypatch):
    from ouroboros import cancel_intents
    from ouroboros.utils import atomic_write_json
    for task in ("good", "bad"):
        atomic_write_json(tmp_path / f"task_results/{task}.json", {"task_id": task, "status": "cancel_requested"})
    request = cancel_intents.request_cancel
    def fail_one(root, task, **kwargs):
        if task == "bad":
            raise OSError("one row cannot migrate")
        return request(root, task, **kwargs)
    monkeypatch.setattr(cancel_intents, "request_cancel", fail_one)
    assert migrations.prepare_startup_state(tmp_path, strict=False)["imported"]
    assert cancel_intents.active_intent(tmp_path, "good")
    assert results.load_task_result(tmp_path, "good", strict=True)["_schema_version"] == 1
    assert o.members(tmp_path, "unknowns")["cancel-latch:bad"]["reason"] == "cancel_latch_migration_failed"
    assert migrations.watermarks(tmp_path)["cancel_latches_generation"] == migrations.SCHEMA_GENERATION
    monkeypatch.setattr(cancel_intents, "request_cancel", request)
    assert migrations.prepare_startup_state(tmp_path)["status"] == "unchanged"
    assert cancel_intents.active_intent(tmp_path, "bad")
    assert not o.members(tmp_path, "unknowns")


@pytest.mark.parametrize("outcome", ["before_intent", "after_intent", "settled"])
def test_stamped_import_interruption_rejoins_on_ordinary_start(tmp_path, monkeypatch, outcome):
    from ouroboros import cancel_intents as ci, task_store

    migrations.prepare_startup_state(tmp_path)  # both store and migration generation are current
    results.write_task_result(tmp_path, "legacy", results.STATUS_CANCEL_REQUESTED)
    if outcome != "before_intent":
        o.add(tmp_path, "unknowns", "task:legacy", {"task_id": "legacy", "reason": "cancel_latch_migration_failed"})
    if outcome == "after_intent":
        ci.request_cancel(tmp_path, "legacy", source="boot_migration")
    if outcome == "settled":
        results.write_task_result(tmp_path, "legacy", results.STATUS_COMPLETED, result="natural completion")
    projection = tmp_path / "state/cancel_intents.json"
    original = projection.read_bytes() if projection.exists() else None
    saved_result = results.load_task_result(tmp_path, "legacy", strict=True, signed=True)
    monkeypatch.setattr(task_store, "list_documents", lambda *a, **kw: pytest.fail("task history enumerated"))
    for _ in range(2):
        migrations.prepare_startup_state(tmp_path)
        assert o.members(tmp_path, "unknowns") == {}
        assert results.load_task_result(tmp_path, "legacy", strict=True, signed=True) == saved_result
        if outcome == "settled":
            assert not projection.exists()
        else:
            assert ci.active_intent(tmp_path, "legacy")["source"] == "boot_migration"
            if original is None:
                original = projection.read_bytes()
            assert projection.read_bytes() == original


def test_cause_owned_claims_and_cleanup_cas_do_not_erase_other_observations(tmp_path, monkeypatch):
    from ouroboros import cancel_intents as ci, store, task_results, task_store
    from supervisor import workspace_preparation as preparation

    migrations.prepare_startup_state(tmp_path)
    results.write_task_result(tmp_path, "same", results.STATUS_REQUESTED, workspace_preparation={
        "token": "legacy", "phase": "admitting"})
    o.add(tmp_path, "unknowns", "task:same", {"task_id": "same", "reason": preparation.ADMISSION_UNCERTAIN,
                                           "preparation_token": "legacy", "phase": "admitting"})
    ci.migrate_legacy_cancel_latches(tmp_path, candidates={"same": {}})  # still not an admissible latch
    real_read = task_results.load_task_result
    with monkeypatch.context() as fault:
        fault.setattr(task_results, "admitted_results", lambda *_: {})
        fault.setattr(task_results, "load_task_result", lambda *a, **kw: (_ for _ in ()).throw(store.StoreBusy("busy")))
        assert list(o.result_rows(tmp_path, "pending_drives", ids=["same"])) == []
    read_key = "result-read:same"
    before = o.members(tmp_path, "unknowns")
    assert set(before) == {read_key, "cancel-latch:same", "task:same"}
    assert before[read_key]["reason"] == "StoreBusy"
    _, stamp = real_read(tmp_path, "same", strict=True, signed=True)
    o.record_gap(tmp_path, read_key, task_id="same", reason="StoreBusy")
    assert o.retire_gaps(tmp_path, [(read_key, before[read_key], stamp)]) == 0
    current = o.members(tmp_path, "unknowns")
    task_store.patch_document(tmp_path, "same", lambda row: {**row, "note": "later revision"})
    assert o.retire_gaps(tmp_path, [(read_key, current[read_key], stamp)]) == 0
    assert o.recover_result_gaps(tmp_path, current) == 1
    assert set(o.members(tmp_path, "unknowns")) == {"cancel-latch:same", "task:same"}


def test_unreadable_import_leaves_boot_available_and_explicit_repair_fails(tmp_path, monkeypatch):
    """The importer cannot read the result files: boot continues with an unavailable store
    (every door answers typed), no store generation is stamped, and the explicit repair fails."""
    from ouroboros import store, store_switch, store_import
    def unreadable(root):
        raise PermissionError("directory unreadable")
    monkeypatch.setattr(store_import, "_read_results", unreadable)
    assert migrations.prepare_startup_state(tmp_path, strict=False)["status"] == "unavailable"
    assert "strict=False" in inspect.getsource(store_switch._run)  # the boot door's import owner
    with store.importing(tmp_path), pytest.raises(o.ObligationsUnavailable):  # the boot door keeps its window open
        o.members(tmp_path, "nonterminal")
    assert not store.generation_stamped(tmp_path) and not store.store_path(tmp_path).exists()
    rows = [json.loads(line) for line in (tmp_path / "logs/supervisor.jsonl").read_text(encoding="utf-8").splitlines()]
    assert rows[-1]["type"] == "startup_migration" and rows[-1]["phase"] == "failed"
    with pytest.raises(PermissionError):
        migrations.prepare_startup_state(tmp_path, rebuild=True)
    monkeypatch.undo()
    assert migrations.prepare_startup_state(tmp_path)["imported"]
    assert o.members(tmp_path, "nonterminal") == {}


def test_migration_diagnostic_failure_does_not_close_boot(tmp_path, monkeypatch):
    monkeypatch.setattr(migrations, "_prepare_startup_state", lambda *a, **kw:
        (_ for _ in ()).throw(PermissionError("import unavailable")))
    monkeypatch.setattr(migrations, "append_jsonl", lambda *a, **kw:
        (_ for _ in ()).throw(OSError("logs unavailable")))
    assert migrations.prepare_startup_state(tmp_path, strict=False)["status"] == "unavailable"
    with pytest.raises(PermissionError, match="import unavailable"):
        migrations.prepare_startup_state(tmp_path, rebuild=True)


@pytest.mark.parametrize("kind", ["delegate_run_started", "delegate_run_settled"])
def test_custody_append_can_write_results_and_rows(tmp_path, monkeypatch, kind):
    """The chain append of a custody event holds no store transaction: a result write and an
    owner-held row published from inside it land, and the event's own rows follow."""
    from ouroboros import delegate_custody as custody
    from ouroboros import delegate_custody_current as current
    migrations.prepare_startup_state(tmp_path)
    assert custody.emit(tmp_path, custody.STARTED, {"run_id": "run", "task_id": "task"})
    def append(_path, _row, **_kwargs):
        assert "run" in current.runs(tmp_path, "state=?", (current.HELD,)) or kind == custody.SETTLED
        results.write_task_result(tmp_path, "other", "running")
        o.add(tmp_path, "custody_open", "invocation:other", {"request": {"invocation_id": "other"}})
        return True
    monkeypatch.setattr(current, "append_jsonl", append)
    assert custody.emit(tmp_path, kind, {"run_id": "run", "task_id": "task", "state": "succeeded"})
    assert "other" in o.members(tmp_path, "nonterminal")
    assert "invocation:other" in o.members(tmp_path, "custody_open")
    assert bool(custody.open_runs(tmp_path)) == (kind == custody.STARTED)
    if kind == custody.SETTLED:
        assert "run" in o.members(tmp_path, "delegated_runs")["task"]["closed_runs"]


def test_explicit_rebuild_replaces_custody_rows_from_the_chain(tmp_path):
    """The explicit repair refolds the custody rows from the retained event chain: a run row
    and a pending invocation no event supports are replaced, a derived set is untouched."""
    from ouroboros import delegate_custody as custody, store
    migrations.prepare_startup_state(tmp_path)
    results.write_task_result(tmp_path, "task", "running")
    o.add(tmp_path, "custody_open", "invocation:ghost", {"request": {"invocation_id": "ghost"}})
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_custody("ghost", {"run_id": "ghost", "task_id": "task"}, state="held")
    migrations.prepare_startup_state(tmp_path, rebuild=True)
    assert o.members(tmp_path, "custody_open") == {}
    assert custody.replay(tmp_path) == {}
    assert set(o.members(tmp_path, "nonterminal")) == {"task"}


@pytest.mark.parametrize("settled", [False, True])
def test_custody_nested_receipts_survive_fresh_current_read(tmp_path, settled):
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_custody_current import snapshot
    migrations.prepare_startup_state(tmp_path)
    source = {"path": "source.txt"}
    request = {"source": source, "complete_sha256": "a" * 64, "complete_chars": 2}
    assert custody.emit(tmp_path, custody.STARTED, {
        "run_id": "run", "task_id": "task", "work_order_coverage": "partial",
        "work_order_fingerprint": "a" * 64, "work_order_source_request": request,
    })
    if settled:
        assert custody.emit(tmp_path, custody.SETTLED, {"run_id": "run", "state": "succeeded"})
    for interaction in ("first", "second"):
        assert custody.emit(tmp_path, custody.SOURCE_RANGE_DELIVERY_CONFIRMED, {
            "run_id": "run", "interaction_id": interaction, "source": source,
            "complete_sha256": "a" * 64, "start_char": 0, "end_char": 2,
            "text_sha256": "b" * 64, "text_chars": 2,
        })
    actual = snapshot(tmp_path)["state"]["run"]._source_delivery_confirmations
    assert actual == custody.replay(tmp_path)["run"]._source_delivery_confirmations
    assert [receipt["interaction_id"] for receipt in actual] == ["first", "second"]


@pytest.mark.parametrize("debt", ["cost-owed", "cost-paid", "later-receipt"])
@pytest.mark.parametrize("writer_first", [True, False])
def test_custody_ack_serializes_with_result_membership(tmp_path, monkeypatch, writer_first, debt):
    """The acknowledgement reads the result row and retires the closing receipts it observed in ONE
    store transaction: a debt the result shows (``delegated_runs_unreconciled``), a receipt closed
    after the observation and an unpaid ``cost_revision`` each survive it. Only the money owner
    retires a revision, the one it observed: a revision raised while it publishes stays owed."""
    from ouroboros import delegate_custody as custody, delegate_terminal, store
    from ouroboros.delegate_custody_current import snapshot
    from supervisor import events_task_done as done, queue

    def owed():
        with store.open_store(tmp_path, write=False) as txn:
            return txn.get_row("delegated_runs", "task")

    monkeypatch.setattr(queue, "task_has_live_ownership", lambda *a, **kw: False)
    migrations.prepare_startup_state(tmp_path)
    results.write_task_result(tmp_path, "task", "completed")
    custody.emit(tmp_path, custody.STARTED, {"run_id": "old", "task_id": "task"})
    custody.emit(tmp_path, custody.SETTLED, {"run_id": "old", "task_id": "task", "state": "succeeded"})
    if debt == "cost-paid":
        delegate_terminal._refresh_custody_cost(tmp_path, "task")
    assert set(owed()["closed_runs"]) == {"old"} and ("cost_revision" in owed()) is (debt != "cost-paid")
    observed = snapshot(tmp_path)
    if debt == "later-receipt":  # every custody change owes money; this receipt closed after the observation
        custody.emit(tmp_path, custody.STARTED, {"run_id": "late", "task_id": "task"})
        custody.emit(tmp_path, custody.SETTLED, {"run_id": "late", "task_id": "task", "state": "succeeded"})
    before = owed()
    if writer_first:
        results.write_task_result(tmp_path, "task", "completed", delegated_runs_unreconciled=["new"])
    opened = []
    real_open = store.open_store
    @contextmanager
    def tracked(root, **kwargs):
        with real_open(root, **kwargs) as txn:
            opened.append(kwargs.get("write"))
            yield txn
    with monkeypatch.context() as patch:
        patch.setattr(store, "open_store", tracked)
        delegate_terminal._ack_current_receipts(tmp_path, "task", observed)
    assert opened == [True], "one write transaction covers the row read and the retirement"
    unobserved = {rid: raw for rid, raw in before["closed_runs"].items() if rid != "old"}
    if debt == "cost-paid" and not writer_first:
        assert owed() is None, "nothing left to owe: the row retires"
    else:
        assert owed() == {**before, "closed_runs": unobserved}, "the exact revision and later receipts survive"
    if not writer_first:
        assert ("task" in o.members(tmp_path, "delegated_runs")) is (debt != "cost-paid")
        results.write_task_result(tmp_path, "task", "completed", delegated_runs_unreconciled=["new"])
    assert "task" in o.members(tmp_path, "delegated_runs")
    if debt != "cost-paid":
        refresh, raced = done._refresh_terminal_task_cost, []

        def racing(*args, **kwargs):
            published = refresh(*args, **kwargs)
            if not raced:
                raced.append(custody.emit(tmp_path, custody.STARTED, {"run_id": "racer", "task_id": "task"}))
            return published

        monkeypatch.setattr(done, "_refresh_terminal_task_cost", racing)
        delegate_terminal._refresh_custody_cost(tmp_path, "task")
        assert owed()["cost_revision"] > before["cost_revision"], "the revision raised meanwhile stays owed"
        delegate_terminal._refresh_custody_cost(tmp_path, "task")
        assert "cost_revision" not in (owed() or {})
        assert set((owed() or {}).get("closed_runs", {})) == set(unobserved)


def test_unavailable_recovery_sets_do_not_escape_a_boot_door(tmp_path, monkeypatch):
    migrations.prepare_startup_state(tmp_path)
    unavailable_store(monkeypatch)
    monkeypatch.setattr(maintenance, "_startup_live_task_ids", lambda *a, **kw: set())
    report = maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
    assert "*" in report["unresolved"] and report["errors"]


@pytest.mark.parametrize("saved", ["readable", "missing", "damaged", "foreign_form", "newer", "absence_unconfirmed",
                                   "restore_raised"])
def test_startup_recovery_reconciles_nothing_against_a_saved_queue_no_restore_decided(tmp_path, monkeypatch, saved):
    """#5136: the startup recovery settles cold custody and orphaned rows against the saved queue's pending work. A
    snapshot the restore would not read as it is (unparsable, in no form a writer saved, newer, or a read that found
    nothing while the file is there), or one whose restore in this process raised, names nothing it may trust, on the
    no-provider path too, where no restore runs: the destructive pass is deferred (an ownership gap, so the prune keeps
    task sources) instead of reading it as empty. A confirmed absence names nothing to keep."""
    from ouroboros import queue_observation
    from supervisor import queue_snapshot
    from tests.test_saved_queue_custody import _unreadable

    migrations.prepare_startup_state(tmp_path)
    path = tmp_path / "state" / "queue_snapshot.json"
    found = {"damaged": b'{"pending": [', "foreign_form": b'{"records": [{"id": "lost"}]}',
             "newer": b'{"_schema_version": 2, "work_stop_format": 3, "pending": [], "running": []}'}.get(
        saved, b'{"pending": [], "running": []}')
    if saved != "missing":
        path.write_bytes(found)
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    monkeypatch.setattr(queue_snapshot, "_RESTORE_FAILED", {str(path.absolute()): "apply"} if saved == "restore_raised" else {})
    reconciled, resumed, held = [], [], []
    monkeypatch.setattr(maintenance, "_reconcile_cold_custody", lambda root, saved: reconciled.append(saved))
    monkeypatch.setattr("ouroboros.server_boot.resume_peer_replies", resumed.append)
    monkeypatch.setattr("ouroboros.server_boot.start_held_boot_stops",
                        lambda root, still_held: held.append((root, still_held())))
    with monkeypatch.context() as patch:
        if saved == "absence_unconfirmed":
            _unreadable(patch, path, FileNotFoundError(2, "a read that found nothing"))
        report = maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False,
                                                        prior_worker_pids=set(), providerless_hold=lambda: True)
    if saved in {"readable", "missing"}:
        assert reconciled == [[]] and resumed == [tmp_path] and "startup_ownership_unconfirmed: RuntimeError" not in report["errors"]
        assert held == []
    else:
        assert reconciled == resumed == [] and report["errors"] == ["startup_ownership_unconfirmed: RuntimeError"]
        assert held == [(tmp_path, True)], "already owed stops do not depend on a provider starting a supervisor"
        assert path.read_bytes() == found


def test_notice_receipts_import_once_and_publication_never_reads_chat(tmp_path, monkeypatch):
    from ouroboros import notice_receipts, utils
    from supervisor import message_bus
    row = {"chat_id": 7, "direction": "system", "type": "reviewer_default_notice"}
    utils.append_jsonl(tmp_path / "logs/chat.jsonl", row)
    migrations.prepare_startup_state(tmp_path)
    assert notice_receipts.recorded(tmp_path, 7, row["type"])
    assert not notice_receipts.recorded(tmp_path, 8, row["type"])
    monkeypatch.setattr(utils, "jsonl_chain_handles", lambda *a, **kw: pytest.fail("chat history read"))
    monkeypatch.setattr(utils, "iter_jsonl_chain_objects", lambda *a, **kw: pytest.fail("chat history read"))
    monkeypatch.setattr(message_bus, "DATA_DIR", tmp_path)
    message_bus.log_chat("system", 8, 0, "one notice", record_type="reviewer_default_notice", require_write=True)
    assert notice_receipts.recorded(tmp_path, 8, row["type"])
    assert not migrations.prepare_startup_state(tmp_path)["imported"]


def test_prunes_wait_off_ready_path_and_trees_wait_for_readable_recovery_links(tmp_path, monkeypatch):
    """Startup prunes nothing; a due child needs readable recovery links before retiring trees.
    Repair re-arms a resting pass. The worktree family remains the custody pass's."""
    from ouroboros import headless, maintenance_jobs, subagent_worktrees
    migrations.prepare_startup_state(tmp_path)
    monkeypatch.setattr(maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(maintenance, "_STARTUP_RECOVERY_GAPS", [False])
    calls = []
    monkeypatch.setattr(headless, "prune_task_trees", lambda *a, **kw: calls.append("trees"))
    monkeypatch.setattr(subagent_worktrees, "prune_orphans", lambda **kw: pytest.fail("worktrees on a reconcile pass"))
    o.add(tmp_path, "pending_drives", "task")
    maintenance._startup_prune_sweeps(preserve_task_sources=True, recovery_report={"unresolved": ["task"]})
    assert calls == []
    _retire(tmp_path)
    assert calls == [], "a recovery link that cannot be read keeps every tree for this pass"
    o.remove(tmp_path, "pending_drives", "task")
    assert _retire(tmp_path) is None and calls == [], "a recovery-set change alone does not walk history"
    maintenance_jobs.record(tmp_path, "runtime_retirement", state="pending")  # explicit repair after the gap clears
    _retire(tmp_path)
    assert _retire(tmp_path) is None
    assert calls == ["trees"], "an unchanged generation rests"


@pytest.mark.parametrize("gap", [None, "unreadable", "coarse", "set_aside"])
def test_reconcile_prunes_keep_live_tree_and_wait_out_recovery_gaps(tmp_path, monkeypatch, gap):
    import os
    migrations.prepare_startup_state(tmp_path)
    monkeypatch.setattr(maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(maintenance, "_STARTUP_RECOVERY_GAPS", [False])
    running = results.write_task_result(tmp_path, "running", "running")
    results.write_task_result(tmp_path, "settled", "completed", ts="2000-01-01T00:00:00+00:00")
    for task in ("running", "settled"):
        (tmp_path / "task_trees" / task).mkdir(parents=True)
    service = tmp_path / "services/settled/service.log"
    service.parent.mkdir(parents=True)
    service.write_text("retained service output", encoding="utf-8")
    os.utime(service, (1, 1))
    unreadable = unreadable_result(monkeypatch, "running") if gap == "unreadable" else {"on": False}
    if gap == "set_aside":
        from ouroboros import maintenance_retirement, store

        copy = "state/queue_snapshot.corrupt-tested.json"
        clean = {"errors": [], "unresolved": [], "protected": [], "prior_workers_ended": True}
        maintenance._startup_prune_sweeps(recovery_report=clean, saved_queue_gap=copy)
        with store.open_store(tmp_path, write=False) as txn:
            held = maintenance_retirement._startup_hold(txn.meta(maintenance_retirement.STARTUP))
        assert held["class"] == "source_recovery_pending" and copy in held["example"] and clean["errors"] == []
    else:
        maintenance._startup_prune_sweeps(preserve_task_sources=bool(gap),
            recovery_report={"errors": ["ownership unknown"]} if gap == "coarse" else {"unresolved": ["running"]})
    _retire(tmp_path)
    if gap:
        assert (tmp_path / "task_trees/settled").exists() and service.exists()
        _retire(tmp_path)
        assert (tmp_path / "task_trees/settled").exists() and service.exists(), "a later pass keeps them too"
        unreadable["on"] = False
        assert results.load_task_result(tmp_path, "running", strict=True) == running
        maintenance._startup_prune_sweeps()  # the next generation's boot, with recovery complete
        _retire(tmp_path)
    assert not (tmp_path / "task_trees/settled").exists() and not service.exists()
    assert (tmp_path / "task_trees/running").exists()


def test_a_kept_damaged_queue_stays_the_prunes_gap_when_its_restart_receipt_waits_once(qenv, tmp_path, monkeypatch):
    """R4-07 (#5136): the start keeps a zero-byte queue's exact copy and catches the direct root a dead process
    left, then cannot spend the restored queue's restart receipt once. That wait is the restart's records, never
    the queue reading again: Main gets no such row, the kept copy stays the start's, and the prune holds history."""
    from ouroboros import maintenance_retirement, queue_observation, server_boot, store
    from ouroboros.server_liveness import BootDocument
    from supervisor import queue_publication, restart_returns
    from tests.test_direct_roots_adoption import TID, _bus, _crashed_turn, _next_generation, _snapshot

    migrations.prepare_startup_state(tmp_path)
    monkeypatch.setattr(maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(maintenance, "_STARTUP_RECOVERY_GAPS", [False])
    monkeypatch.setattr(queue_observation, "_DAMAGE_RECHECK_SEC", 0)
    _bus(qenv, monkeypatch)
    monkeypatch.setattr(qenv.q, "persist_queue_snapshot", queue_publication.persist_queue_snapshot)  # saved for real
    monkeypatch.setattr(queue_publication, "tick_publisher_alive", lambda: False)  # the boot's write, before its loop
    _crashed_turn(qenv.drive)
    _snapshot(qenv, monkeypatch, "zero_byte")
    _next_generation(monkeypatch, qenv.drive)
    notices, waits, spends = [], [], []
    monkeypatch.setattr(server_boot, "_saved_queue_notice",
                        lambda _chat, code, _detail, **_kw: notices.append(code) or True)
    monkeypatch.setattr(server_boot, "_defer_update_for_saved_queue", lambda stopping, **_: True)
    monkeypatch.setattr(server_boot, "start_held_boot_stops", lambda root, holding: object())
    monkeypatch.setattr(server_boot.SavedQueueWait, "QUIET_SEC", 0)

    def consume(root, transaction):  # the restored queue's restart receipt: one failed write, then spent
        spends.append(transaction)
        if len(spends) == 1:
            raise PermissionError(13, "fixture: the restart receipt cannot be written yet")

    monkeypatch.setattr(restart_returns, "consume_return_transaction", consume)
    doc = BootDocument()
    doc.step_started(server_boot.SavedQueueWait.PHASE)
    wait = server_boot.SavedQueueWait([time.monotonic(), {}, time.thread_time(), None], lambda: False, doc,
                                      drive_root=tmp_path)
    qenv.q.init(qenv.drive)
    fenced: list = []

    def waiting(code, detail):
        waits.append(code)
        return wait(code, detail)

    qenv.q.restore_pending_from_snapshot(terminalized=fenced, waiting=waiting)

    assert fenced == [TID] and len(spends) == 2
    assert waits == ["set_aside", "restart_record"] and notices == ["set_aside"], "no row says the queue reads again"
    (step,) = [row for row in doc.snapshot()["steps"] if row["name"] == wait.PHASE]
    assert step.get("wait") == {"code": "restart_record"}, "named as the restart's records until the step ends"
    copy = wait.set_aside.split(";")[0]
    assert copy.startswith("state/queue_snapshot.corrupt-") and (tmp_path / copy).read_bytes() == b""
    clean = {"errors": [], "unresolved": [], "protected": [], "prior_workers_ended": True}
    maintenance._startup_prune_sweeps(recovery_report=clean, saved_queue_gap=wait.set_aside)
    with store.open_store(tmp_path, write=False) as txn:
        held = maintenance_retirement._startup_hold(txn.meta(maintenance_retirement.STARTUP))
    assert held["class"] == "source_recovery_pending" and copy in held["example"]


def test_a_failed_prune_step_spares_the_others_and_the_next_pass_runs_it_again(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from ouroboros import headless, owner_mailbox, review_operation
    from ouroboros.tools import services
    migrations.prepare_startup_state(tmp_path)
    monkeypatch.setattr(maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(maintenance, "_STARTUP_RECOVERY_GAPS", [False])
    monkeypatch.setattr(maintenance, "_periodic_zombie_reconcile", lambda **kw: None)
    monkeypatch.setattr(maintenance, "_sweep_settled_mailboxes", lambda *a: None)
    monkeypatch.setattr(maintenance, "_tick_maintenance_child", lambda: None)
    monkeypatch.setattr(review_operation, "retire_dead_review_pointers_softly", lambda *a, **kw: None)
    monkeypatch.setattr(owner_mailbox, "sweep_settled_owner_mailboxes",
                        lambda *a, **kw: pytest.fail("the drive-custody pass owns the mailbox sweep"))
    calls = []
    def unavailable(*_a, **_kw):
        calls.append("trees-unavailable")
        raise OSError("task trees unavailable")
    monkeypatch.setattr(headless, "prune_task_trees", unavailable)
    monkeypatch.setattr("ouroboros.delegate_state_sweep.sweep_settled_delegate_state",
                        lambda *a: calls.append("delegate") or {})
    latch = SimpleNamespace(release=lambda: None)
    maintenance._startup_prune_sweeps()
    maintenance._run_periodic_reconcile_sweep([0], latch=latch)
    _retire(tmp_path)
    assert calls == ["trees-unavailable", "delegate"]
    monkeypatch.setattr(headless, "prune_task_trees", lambda *a, **kw: calls.append("trees"))
    monkeypatch.setattr(services, "prune_service_logs", lambda *a: calls.append("services") or {})
    from ouroboros.maintenance_jobs import record
    record(tmp_path, "runtime_retirement", state="pending")  # explicit repair wakes the failed input
    maintenance._run_periodic_reconcile_sweep([0], latch=latch)
    _retire(tmp_path)
    maintenance._run_periodic_reconcile_sweep([0], latch=latch)
    _retire(tmp_path)
    assert calls == ["trees-unavailable", "delegate"] + ["trees", "services", "delegate"]


def test_tree_exclusions_follow_only_addressed_links_and_own_child_results(tmp_path, monkeypatch):
    from ouroboros.startup_task_files import startup_tree_exclusions
    migrations.prepare_startup_state(tmp_path)
    fields = ("parent_task_id", "root_task_id", "retry_task_id", "superseded_by", "original_task_id", "timeout_retry_from")
    results.write_task_result(tmp_path, "running", "running", metadata={field: field for field in fields})
    for tid in (*fields, "child", "unrelated"):
        seed_result(tmp_path, tid, {"_schema_version": 1, "task_id": tid, "status": "completed"})
    child = tmp_path / "task_drives/running"
    seed_result(child, "child", {"_schema_version": 1, "task_id": "child", "status": "completed"})
    read, listing, seen = results.load_task_result, results.list_task_results, []
    def addressed(root, task_id, **kwargs):
        if root == tmp_path:
            seen.append(task_id)
        return read(root, task_id, **kwargs)
    def own_results(root, **kwargs):
        assert root != tmp_path, "canonical history enumeration"
        return listing(root, **kwargs)
    monkeypatch.setattr(results, "load_task_result", addressed)
    monkeypatch.setattr(results, "list_task_results", own_results)
    expected = {"running", "child", *fields}
    assert startup_tree_exclusions(tmp_path) == (expected, "") and set(seen) == expected
    _set_aside(tmp_path, "quarantined")  # the import kept its file apart: no canonical record to read
    seen.clear()
    assert startup_tree_exclusions(tmp_path)[0] == expected | {"quarantined"} and set(seen) == expected, "held by its own id, never read"
    seed_result(tmp_path, "aside-root", {"_schema_version": 1, "task_id": "aside-root", "status": "completed"})
    seed_result(tmp_path / "task_drives/quarantined", "quarantined",  # its own drive still names its root
                {"_schema_version": 1, "task_id": "quarantined", "status": "completed", "root_task_id": "aside-root"})
    seen.clear()
    expected |= {"quarantined", "aside-root"}
    assert startup_tree_exclusions(tmp_path)[0] == expected and "quarantined" not in seen, "its own child store is followed"
    import errno
    import os
    import pathlib

    from ouroboros import confined_files
    opened = confined_files.confined_directory
    with monkeypatch.context() as patch:  # that store is its only link: there and unopenable is unknown, never empty
        patch.setattr(confined_files, "confined_directory", lambda root, parts=(): (
            (_ for _ in ()).throw(PermissionError("busy")) if tuple(parts)[-1:] == ("quarantined",) else opened(root, parts)))
        assert startup_tree_exclusions(tmp_path) == (None, "quarantined: PermissionError")
        # ... whatever pathlib's own predicate would answer (from Python 3.14 it reads a failed lookup as "no") ...
        is_dir = pathlib.Path.is_dir
        patch.setattr(pathlib.Path, "is_dir", lambda self: self.name != "quarantined" and is_dir(self))
        assert startup_tree_exclusions(tmp_path) == (None, "quarantined: PermissionError")
        # ... and a lookup that fails for any reason but absence is as unknown as the open was
        lstat = os.lstat
        patch.setattr(os, "lstat", lambda path, *a, **kw: (_ for _ in ()).throw(OSError(errno.EIO, "unreadable")) if (
            isinstance(path, (str, os.PathLike)) and os.path.basename(os.fspath(path)) == "quarantined") else lstat(path, *a, **kw))
        assert startup_tree_exclusions(tmp_path) == (None, "quarantined: OSError")
    _set_aside(tmp_path, "unrelated")  # a refused file beside an older row: the row is still served
    seen.clear()
    assert results.set_aside(tmp_path) == {"quarantined": "quarantined_before_import"}
    assert "unrelated" in startup_tree_exclusions(tmp_path)[0] and "unrelated" in seen, "read and followed like any member"
    o.add(tmp_path, "pending_drives", "absent")  # merely absent: its links are unknown, and the refusal names it
    assert startup_tree_exclusions(tmp_path) == (None, "absent: no record")


def _set_aside(root, task_id):
    """TASK_ID as the import leaves a result it could not admit: occupied, no row, still a pending drive."""
    from ouroboros import store, store_import

    with store.open_store(root, write=True) as txn:
        txn.set_meta(store_import.OCCUPIED, {**(txn.meta(store_import.OCCUPIED) or {}), task_id: "quarantined_before_import"})
    o.add(root, "pending_drives", task_id, {"task_id": task_id})


def test_a_result_the_import_set_aside_is_no_recovery_gap_and_keeps_only_its_own_tree(tmp_path, monkeypatch):
    """Startup recovery rests such a pending drive instead of failing on it at every boot, so settled trees and
    service logs retire; a strict read of it still refuses, and its own tree stays with its quarantined file."""
    import os
    migrations.prepare_startup_state(tmp_path)
    monkeypatch.setattr(maintenance, "DATA_DIR", tmp_path)
    monkeypatch.setattr(maintenance, "_STARTUP_RECOVERY_GAPS", [False])
    monkeypatch.setenv("OUROBOROS_GC_RETENTION_DAYS", "1")
    results.write_task_result(tmp_path, "settled", "completed", ts="2000-01-01T00:00:00+00:00")
    _set_aside(tmp_path, "quarantined")
    for task in ("settled", "quarantined"):
        (tmp_path / "task_trees" / task).mkdir(parents=True)
        os.utime(tmp_path / "task_trees" / task, (1, 1))
    service = tmp_path / "services/settled/service.log"
    service.parent.mkdir(parents=True)
    service.write_text("retained service output", encoding="utf-8")
    os.utime(service, (1, 1))
    with pytest.raises(ValueError, match="unreadable or invalid"):
        results.load_task_result(tmp_path, "quarantined", strict=True)
    for boot in range(2):  # the first pass examines the member, the second finds it resting
        report = maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
        assert (report["errors"], report["unresolved"]) == ([], []), boot
        assert "quarantined" in o.members(tmp_path, "pending_drives"), "a rest never retires the debt"
        assert o.members(tmp_path, "duty_rest")["drive_recovery:quarantined"]["waits_on"] == ["result_set_aside"]
    maintenance._startup_prune_sweeps(preserve_task_sources=bool(report["unresolved"] or report["protected"] or report["errors"]),
                                      recovery_report=report)
    _retire(tmp_path)
    assert not (tmp_path / "task_trees/settled").exists() and not service.exists()
    assert (tmp_path / "task_trees/quarantined").exists()
    from ouroboros import store, store_import
    from ouroboros.maintenance_jobs import job
    assert "holds" not in job(tmp_path, "runtime_retirement")
    read, asked = results.load_task_result, []
    monkeypatch.setattr(results, "load_task_result", lambda root, task_id, **kw: asked.append(task_id) or read(root, task_id, **kw))
    maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
    assert "quarantined" not in asked, "at rest while it stays set aside"
    with store.open_store(tmp_path, write=True) as txn:
        txn.set_meta(store_import.OCCUPIED, {})
    maintenance._run_startup_task_recovery(tmp_path, tmp_path, skip_live_data=False, prior_worker_pids=set())
    assert "quarantined" in asked, "no longer set aside: examined again"


def _retire(root):
    from ouroboros.maintenance import run_job
    maintenance._run_reconcile_prunes()
    return run_job(root, "runtime_retirement")
