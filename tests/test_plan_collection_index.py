"""Pending plan discovery reuses bounded SQLite collection without borrowing acceptance authority."""
from __future__ import annotations

import copy
import errno
import json
import sqlite3
import zlib

import pytest

from ouroboros import late_review_marks, plan_record, store, store_import, task_store
from ouroboros.evidence_xz import EvidenceCorrupt
from tests import test_late_review_marks as late
from tests._cases import chosen_rows
from tests._kept_session_final import (
    GONE,
    STORE,
    ObservingGateway,
    exited_controller,
    kept_session_final,
    unanswered_open,
)
from tests._store_journal_shared import store_state
from tests.test_late_review_marks import council as council
from tests.test_plan_record import _participant, _record
from tests.test_plan_task_tool import harness as harness
from tests.test_review_collection_index import _combined_schema, _legacy_store, _old_replace, _operation
from tests.test_store import document, publish
from tests.test_store_cutover import _plan, captured_statements


def _pending(**fields):
    return {**_participant("seat"), **fields}


def _flags(root, task_id):
    with store.open_store(root, write=False) as txn:
        return txn.row(task_id, "review_collection_pending", "plan_collection_pending", "write_seq")


def _retain_late_replies_without_wake(council, monkeypatch, released):
    from ouroboros import plan_collection_job
    from ouroboros.observability import read_call_payload

    with monkeypatch.context() as lossy:
        lost = late._lose_settlement_callbacks(lossy)
        lossy.setattr(plan_collection_job, "producer_published", lambda *_: None)  # exit before a wake survives
        council.transport.release(*released)
        late._until(lambda: len(lost) == len(released)
                    and sum(worker.is_alive() for worker in council.transport.workers) == 3 - len(released))
    operation = late._participant(council.h, "s1")["operation_id"]
    manifest, payload, _ = read_call_payload(council.h.drive, task_id=late.PLAN_TASK, call_id=f"{operation}_response")
    assert manifest["producer_complete"] and payload["message"]["content"] == council.transport.replies["m/a"]


def _forbid_plan_redispatch(monkeypatch):
    from ouroboros import review_substrate
    from ouroboros.tools import plan_ask

    def forbidden(*args, **kwargs):
        pytest.fail("collection never buys another ask")

    monkeypatch.setattr(plan_ask, "dispatch_ask", forbidden)
    monkeypatch.setattr(review_substrate, "run_review_request", forbidden)


@pytest.mark.parametrize(("raw", "expected"), chosen_rows([
    (None, False), ({}, False), (plan_record.empty_record(), False),
    (_record([_pending()]), True),
    (_record([_pending(owner_marked=False, dispatched=False, unresolved=True)]), True),
    (_record([_pending()], [_participant("later", status="answered")], revisions=2), True),
    *[(_record([_participant("seat", status=status)]), False)
      for status in ("answered", "unparseable", "failed", "not_dispatched")],
    ("broken", True), ({"schema_version": 99, "asks": []}, True),
    ({"schema_version": 3, "asks": "broken"}, True),
    ({"schema_version": 3, "asks": [None]}, True),
    ({"schema_version": 3, "asks": [{"participants": {}}]}, True),
    (_record([{"seat_id": "unknown", "status": "future_status"}]), True),
    (_record([_pending(status="answered", ledger_owed=True)]), True),
], 12, 13, 15, 16))
def test_plan_selection_is_pure_and_conservative(tmp_path, monkeypatch, raw, expected):
    def forbidden(*_args, **_kwargs):
        pytest.fail("selection must not read sources or fully validate/copy history")

    before = copy.deepcopy(raw)
    with monkeypatch.context() as patch:
        patch.setattr(plan_record, "validate_record", forbidden)
        patch.setattr(plan_record, "read_document", forbidden)
        assert plan_record.collection_pending(raw) is expected
    assert raw == before
    row = document("task", "running", plan_record=raw)
    publish(tmp_path, row)  # Unknown shape is retained, never a writer failure.
    assert _flags(tmp_path, "task") == (0, int(expected), 1)
    assert task_store.read_document(tmp_path, "task") == row


@pytest.mark.parametrize("tier", [store.TIER_ENFORCED, store.TIER_NAME])
def test_schema_three_false_acceptance_zero_never_hides_pending_plan_after_old_write(tmp_path, tier):
    original = document("task", plan_record=_record([_pending()]), result="whole historical answer")
    _legacy_store(tmp_path, original, owned_root=tmp_path, tier=tier, shape="v3")
    before = store_state(store.store_path(tmp_path))  # rows and any write's trace; a first WAL open's header aside
    assert task_store.read_document(tmp_path, "task") == original
    assert store_state(store.store_path(tmp_path)) == before, "passive reads must not upgrade"
    store_import.upgrade_current_schema(tmp_path)
    assert _flags(tmp_path, "task") == (0, None, 1)
    assert list(task_store.plan_collection_candidates(tmp_path)) == ["task"]
    assert _flags(tmp_path, "task") == (0, 1, 1)
    with store.open_store(tmp_path, write=True) as txn:
        # This actual predecessor knows acceptance and owner questions, but not plan selection.
        _old_replace(txn.conn, original, known=("has_owner_questions", "review_collection_pending"))
        assert txn.meta("schema_version") == store.SCHEMA_VERSION
    assert _flags(tmp_path, "task") == (0, None, 2)
    assert list(task_store.plan_collection_candidates(tmp_path)) == ["task"]
    assert _flags(tmp_path, "task") == (0, 1, 2)
    assert task_store.read_document(tmp_path, "task") == original


def test_actual_plan_writes_set_selection_until_the_last_pending_seat_settles(tmp_path):
    publish(tmp_path, document("task", "running", plan_record=_record()))
    ask = _record([_pending(), _participant("critic", owner_marked=False)])["asks"][0]
    plan_record.append_ask(tmp_path, "task", ask)
    assert _flags(tmp_path, "task") == (0, 1, 2)
    plan_record.update_participant(tmp_path, "task", ask_id="a1", seat_id="seat", facts={"status": "answered"})
    assert _flags(tmp_path, "task") == (0, 1, 3)
    plan_record.update_participant(tmp_path, "task", ask_id="a1", seat_id="critic", facts={"status": "failed"})
    assert _flags(tmp_path, "task") == (0, 0, 4)
    # An older pending observation neither reopens the settled seat nor writes a new task version.
    plan_record.update_participant(tmp_path, "task", ask_id="a1", seat_id="critic", facts={"status": "pending"})
    assert _flags(tmp_path, "task") == (0, 0, 4)
    assert list(plan_record.pending_participants(plan_record.load_plan_record(tmp_path, "task"))) == []


def test_schema_three_first_child_write_honors_budget_before_callback(tmp_path):
    child = tmp_path / "child"
    original = document("task", plan_record=_record())
    _legacy_store(child, original, owned_root=tmp_path, shape="v3")
    calls = []

    def change(row):
        with store.open_store(child, write=False) as txn:
            _combined_schema(txn)
        calls.append(row)
        return {**row, "plan_record": _record([_pending()])}

    with store.open_store(child, write=True):
        with store.acquisition_budget(0), pytest.raises(store.StoreBusy):
            task_store.patch_document(child, "task", change)
        with store.acquisition_budget(0):
            assert list(task_store.plan_collection_candidates(child)) == []
    assert calls == []
    with store.open_store(child, write=False) as txn:
        assert txn.meta("schema_version") == 3
    task_store.patch_document(child, "task", change)
    assert calls == [original] and _flags(child, "task") == (0, 1, 2)


def test_schema_three_interrupted_upgrade_rolls_back_body_indexes_and_metadata(tmp_path, monkeypatch):
    original = document("task", plan_record=_record([_pending()]))
    _legacy_store(tmp_path, original, owned_root=tmp_path, shape="v3")
    real = store.Txn.set_meta

    def interrupted(txn, key, value):
        real(txn, key, value)
        if key == "schema_version":
            assert txn.row("task", "plan_collection_pending") is None
            raise OSError("after DDL, before commit")

    with monkeypatch.context() as patch:
        patch.setattr(store.Txn, "set_meta", interrupted)
        with pytest.raises(OSError):
            store_import.upgrade_current_schema(tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.meta("schema_version") == 3
        assert "plan_collection_pending" not in {r["name"] for r in txn.conn.execute("PRAGMA table_info(tasks)")}
        assert "tasks_plan_collection" not in {r["name"] for r in txn.conn.execute("PRAGMA index_list(tasks)")}
        assert txn.load("task") == original and txn.row("task", "write_seq") == 1
    store_import.upgrade_current_schema(tmp_path)
    store_import.upgrade_current_schema(tmp_path)
    assert _flags(tmp_path, "task") == (0, None, 1)


@pytest.mark.parametrize("touch", ["body", "handoff"])
def test_off_lock_classification_cas_preserves_a_concurrent_pending_plan(tmp_path, monkeypatch, touch):
    _legacy_store(tmp_path, document("task", plan_record=_record()), owned_root=tmp_path, shape="v3")
    store_import.upgrade_current_schema(tmp_path)
    predicate = plan_record.collection_pending
    touched = []

    def classify(raw):
        if not touched:
            touched.append(True)
            # A real other-connection COMMIT fails if the classifier still holds its read lock.
            with monkeypatch.context() as patch:
                patch.setattr(plan_record, "collection_pending", predicate)
                if touch == "body":
                    with store.open_store(tmp_path, write=True, wait_sec=0) as txn:
                        txn.store_task(document("task", plan_record=_record([_pending()])))
                else:
                    task_store.patch_handoff(tmp_path, "task", "model_waits", "wait", lambda _: {"state": "closed"})
        return predicate(raw)

    monkeypatch.setattr(plan_record, "collection_pending", classify)
    assert list(task_store.plan_collection_candidates(tmp_path)) == []
    assert _flags(tmp_path, "task") == (0, 1 if touch == "body" else None, 2)
    assert list(task_store.plan_collection_candidates(tmp_path)) == (["task"] if touch == "body" else [])
    assert _flags(tmp_path, "task") == (0, 1 if touch == "body" else 0, 2)


def test_known_plan_work_uses_its_own_index_before_unknown_history(tmp_path, monkeypatch):
    _legacy_store(tmp_path, *(document(f"old-{i}", plan_record=_record()) for i in range(65)),
                  owned_root=tmp_path, shape="v3")
    task_store.patch_document(tmp_path, "z-plan", lambda _: document("z-plan", plan_record=_record([_pending()])))
    task_store.patch_document(tmp_path, "acceptance", lambda _: document("acceptance", review_operations={"op": _operation()}))
    seen = []

    def first():
        candidates = iter(task_store.plan_collection_candidates(tmp_path))
        seen.append(next(candidates))
        candidates.close()

    sql = captured_statements(monkeypatch, first)
    assert seen == ["z-plan"] and not any("task_bodies" in statement for statement, _ in sql)
    selected = [(statement, params) for statement, params in sql if "plan_collection_pending" in statement]
    assert selected
    assert all(any("tasks_plan_collection" in step for step in _plan(tmp_path, statement, params))
               for statement, params in selected)
    assert _flags(tmp_path, "old-0") == (0, None, 1)
    assert "plan_collection_pending" not in store.FLAG_COLUMNS.values()


def test_stopped_plan_classification_keeps_unknown_rows_for_next_pass(tmp_path, monkeypatch):
    _legacy_store(tmp_path, document("one"), document("two"), owned_root=tmp_path, shape="v3")
    store_import.upgrade_current_schema(tmp_path)
    predicate, stopped = plan_record.collection_pending, []

    def classify(raw):
        stopped.append(True)
        return predicate(raw)

    monkeypatch.setattr(plan_record, "collection_pending", classify)
    assert list(task_store.plan_collection_candidates(tmp_path, stop=lambda: bool(stopped))) == []
    assert _flags(tmp_path, "one") == (0, None, 1) and _flags(tmp_path, "two") == (0, None, 1)
    assert list(task_store.plan_collection_candidates(tmp_path)) == []
    assert _flags(tmp_path, "one") == (0, 0, 1) and _flags(tmp_path, "two") == (0, 0, 1)


def test_real_late_collector_revisits_only_pending_plan_after_legacy_history(council, monkeypatch):
    root = council.h.drive
    with store.open_store(root, write=True) as txn:
        for i in range(130):
            txn.store_task(document(f"old-{i:03}", plan_record=_record([_participant("done", status="answered")]),
                                    result="retained answer" * 500))
        txn.conn.execute("UPDATE tasks SET plan_collection_pending=NULL WHERE task_id LIKE 'old-%'")
    commits, original_commit, totals = [], store.commit, {}

    def committed(conn):
        # total_changes is cumulative on a cached connection: this transaction's rows are the step.
        total = conn.total_changes
        commits.append(total - totals.get(id(conn), (conn, 0))[1])
        totals[id(conn)] = (conn, total)
        return original_commit(conn)

    store.close_connections()  # fresh connections count from zero

    with monkeypatch.context() as patch:
        patch.setattr(store, "commit", committed)
        assert late_review_marks.replay_owed_late_reviews(root)["settled"] == 0
        assert late_review_marks._collect_ended_plan_asks(root, None) == 0  # child-owned collection
    assert sum(changes > 0 for changes in commits) == 3, "legacy classification commits by bounded batch, not per row"
    assert _flags(root, "old-000") == (0, 0, 1)
    assert _flags(root, late.PLAN_TASK)[1] == 1, "a running author retains its pending seat"
    with monkeypatch.context() as lossy:
        lost = late._lose_settlement_callbacks(lossy)
        council.transport.release("m/a")
        late._until(lambda: lost)
    assert late._owed_rows(root) == {}
    late._end(council.h)
    reads, body_text = [], store.Txn.body_text

    def body(txn, task_id):
        assert not task_id.startswith("old-"), "periodic collection reread closed history"
        reads.append(task_id)
        return body_text(txn, task_id)

    with monkeypatch.context() as patch:
        patch.setattr(store.Txn, "body_text", body)
        statements = captured_statements(patch, lambda: late_review_marks._collect_ended_plan_asks(root, None))
    assert reads and set(reads) == {late.PLAN_TASK}
    assert late._participant(council.h, "s1")["status"] == "answered"
    assert len(late._plan_marks(root)) == 1 and council.transport.calls.count("m/a") == 1
    selected = [(sql, params) for sql, params in statements if "SELECT task_id FROM tasks" in sql and "plan_collection_pending" in sql]
    assert selected and all(any("tasks_plan_collection" in step for step in _plan(root, sql, params)) for sql, params in selected)
    before = _flags(root, "old-000")
    late_review_marks._collect_ended_plan_asks(root, None)
    assert len(late._plan_marks(root)) == 1 and _flags(root, "old-000") == before


@pytest.mark.parametrize("after_candidate", [False, True])
@pytest.mark.parametrize("error", [OSError, ValueError])
def test_lazy_selection_failure_preserves_real_settlement_and_remaining_pending_seats(
        council, monkeypatch, caplog, after_candidate, error):
    root = council.h.drive
    with monkeypatch.context() as lossy:
        lost = late._lose_settlement_callbacks(lossy)
        council.transport.release("m/a")
        late._until(lambda: lost)
    late._end(council.h)
    assert late._participant(council.h, "s1")["status"] == "pending" and late._owed_rows(root) == {}
    candidates = task_store.plan_collection_candidates

    def interrupted(*args, **kwargs):
        if after_candidate:
            selected = iter(candidates(*args, **kwargs))
            try:
                yield next(selected)  # The real collector settles this seat before iteration fails.
            finally:
                selected.close()
        raise error("candidate iteration unavailable")

    with monkeypatch.context() as fault:
        fault.setattr(task_store, "plan_collection_candidates", interrupted)
        settled = late_review_marks._collect_ended_plan_asks(root, None)
    assert settled == int(after_candidate)
    assert "plan records are unreadable; their pending seats stay pending" in caplog.text
    assert late._participant(council.h, "s1")["status"] == ("answered" if after_candidate else "pending")
    assert all(late._participant(council.h, seat)["status"] == "pending" for seat in ("s2", "s3"))
    assert _flags(root, late.PLAN_TASK)[1] == 1
    assert late_review_marks._collect_ended_plan_asks(root, None) == int(not after_candidate)
    [mark] = late._plan_marks(root)
    assert mark["review"]["subject"]["seat_id"] == "s1"
    assert late._participant(council.h, "s1")["status"] == "answered"
    assert late_review_marks._collect_ended_plan_asks(root, None) == 0
    assert late._plan_marks(root) == [mark] and council.transport.calls.count("m/a") == 1


@pytest.mark.parametrize("discovery", ["initial", "changed", "legacy"])
@pytest.mark.parametrize("read", ["plan", "terminal", "collection"])
@pytest.mark.parametrize("failure", ["busy", "invalid"])
def test_failed_plan_examination_retries_contention_and_rests_on_invalid_input(council, monkeypatch, discovery, read, failure):
    from ouroboros import maintenance, maintenance_jobs, plan_collection_job, task_results
    from ouroboros.tools import plan_ask
    from tests.test_child_duty_rest import measured_rest

    root = council.h.drive
    if discovery == "changed":
        assert maintenance.run_job(root, "ended_plan_asks")["state"] == "done"
        measured_rest(root, "ended_plan_asks")
    with monkeypatch.context() as lossy:
        lost = late._lose_settlement_callbacks(lossy)
        council.transport.release()
        late._until(lambda: len(lost) == 3)
    maintenance.due(root)  # drain any contended producer wake before selecting the examination's token
    late._end(council.h)
    with store.open_store(root, write=True) as txn:
        if discovery == "legacy":
            txn.delete_row(plan_collection_job.CHANGED, late.PLAN_TASK)  # an older writer queued no token
        wake = txn.get_row(plan_collection_job.CHANGED, late.PLAN_TASK)
    assert bool(wake) is (discovery != "legacy")
    faults = []

    def busy(*args, **kwargs):
        faults.append(True)
        error = store.StoreBusy if failure == "busy" else {
            "plan": plan_record.PlanRecordInvalid, "terminal": ValueError, "collection": OSError,
        }[read]
        raise error("this child pass cannot read the retained plan")

    monkeypatch.setattr(plan_ask, "dispatch_ask", lambda *a, **kw: pytest.fail("collection never buys another ask"))
    owner, attribute = {"plan": (plan_record, "read_document"),
                        "terminal": (task_results, "load_task_result"),
                        "collection": (plan_ask, "collect_pending")}[read]
    with monkeypatch.context() as fault:
        fault.setattr(owner, attribute, busy)
        # ValueError refuses the stored input; an OSError in collection means it was not examined.
        state = "pending" if failure == "busy" else "failed" if read == "collection" else "done"
        assert maintenance.run_job(root, "ended_plan_asks") == {"state": state, "items": 0}
        if failure == "invalid":
            for _ in range(3):
                measured_rest(root, "ended_plan_asks")
    assert faults == [True]
    assert _flags(root, late.PLAN_TASK)[1] == 1
    assert all(late._participant(council.h, seat)["status"] == "pending" for seat in ("s1", "s2", "s3"))
    assert late._plan_marks(root) == []
    with store.open_store(root, write=False) as txn:
        assert txn.get_row(plan_collection_job.CHANGED, late.PLAN_TASK) == (wake if failure == "busy" else None)
    job = maintenance_jobs.job(root, "ended_plan_asks")
    assert job["state"] == state and job.get("error") == ("OSError" if state == "failed" else None)

    # Contention retries at the next pass; a deterministic failure waits for the task's next write.
    if failure == "invalid":
        measured_rest(root, "ended_plan_asks")
        task_store.patch_document(root, late.PLAN_TASK, lambda row: {**row, "result": "repaired input"})
    assert maintenance.run_job(root, "ended_plan_asks") == {"state": "done", "items": 3}
    assert _flags(root, late.PLAN_TASK)[1] == 0
    assert all(late._participant(council.h, seat)["status"] == "answered" for seat in ("s1", "s2", "s3"))
    marks = late._plan_marks(root)
    assert {mark["review"]["subject"]["seat_id"] for mark in marks} == {"s1", "s2", "s3"}
    with store.open_store(root, write=False) as txn:
        assert txn.get_row(plan_collection_job.CHANGED, late.PLAN_TASK) is None
    measured_rest(root, "ended_plan_asks")
    assert late._plan_marks(root) == marks and sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("publication", ["free", "busy", "lost-at-exit"])
def test_retained_plan_replies_recover_missed_wakes_without_new_task_writes(council, monkeypatch, publication):
    import threading
    import time
    from contextlib import nullcontext

    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, plan_collection_job
    from ouroboros.tools import plan_ask
    from tests.test_child_duty_rest import measured_rest
    from tests.test_producer_wake_contention import busy_store

    root = council.h.drive
    late._end(council.h)
    assert maintenance.run_job(root, plan_collection_job.JOB) == {"state": "done", "items": 0}
    # The first observation may publish newly discovered in-flight custody facts once.
    late._until(lambda: maintenance.run_job(root, plan_collection_job.JOB) is None)
    measured_rest(root, plan_collection_job.JOB)
    sequence = _flags(root, late.PLAN_TASK)[2]
    publish_wake, gate, elapsed, requested = plan_collection_job.producer_published, threading.Lock(), [], []
    publishing = threading.local()

    def publish(root, token):
        with gate, busy_store(root) if publication == "busy" else nullcontext():
            started = time.monotonic()
            publishing.active = True
            try:
                if publication != "lost-at-exit":  # death after durable reply, before a wake can survive
                    publish_wake(root, token)
                elapsed.append(time.monotonic() - started)
            finally:
                publishing.active = False

    with monkeypatch.context() as lossy:
        lost = late._lose_settlement_callbacks(lossy)
        lossy.setattr(plan_collection_job, "producer_published", publish)
        lossy.setattr(maintenance.child, "request",
                      lambda: requested.append(True) if getattr(publishing, "active", False) else None)
        council.transport.release()
        late._until(lambda: len(lost) == 3)
    assert len(elapsed) == 3 and max(elapsed) < 1
    assert len(requested) == (0 if publication == "lost-at-exit" else 3)
    assert _flags(root, late.PLAN_TASK) == (0, 1, sequence), "no task write rescued the publications"
    assert maintenance_jobs.job(root, plan_collection_job.JOB)["state"] == "done"
    if publication == "lost-at-exit":
        measured_rest(root, plan_collection_job.JOB)
        maintenance_retirement.record_startup(root, gaps=False)
    else:
        # The server's dispatch check must persist the wake before starting another process.
        assert plan_collection_job.JOB in maintenance.due(root)
        with store.open_store(root, write=False) as txn:
            assert txn.get_row(plan_collection_job.CHANGED, late.PLAN_TASK)
    monkeypatch.setattr(plan_ask, "dispatch_ask", lambda *a, **kw: pytest.fail("collection never buys another ask"))
    assert maintenance.run_job(root, plan_collection_job.JOB) == {"state": "done", "items": 3}
    assert all(late._participant(council.h, seat)["status"] == "answered" for seat in ("s1", "s2", "s3"))
    assert {mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root)} == {"s1", "s2", "s3"}
    measured_rest(root, plan_collection_job.JOB)
    maintenance_retirement.record_startup(root, gaps=False)
    measured_rest(root, plan_collection_job.JOB)  # boot does not wake settled history
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("loss", ["contended", "lost"])
@pytest.mark.parametrize(("pending", "after"), [
    pytest.param(1, "", id="first-known-page"),
    pytest.param(None, "a-legacy", id="second-legacy-page"),
    pytest.param(1, late.PLAN_TASK, id="after-settlement"),
])
def test_startup_plan_scan_retries_a_contended_or_lost_page_with_retained_reply(council, monkeypatch, pending, after,
                                                                               loss):
    """A contended page keeps the scan due for the next tick. A page the store loses otherwise ends discovery as no
    success (#3794): ``failed`` with the error's class, at rest on ordinary ticks, scanned again at boot."""
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
    late._until(lambda: maintenance.run_job(root, job) is None)  # any changed observation is consumed
    if pending is None:
        with store.open_store(root, write=True) as txn:
            txn.store_task(document(after))
            txn.conn.execute("UPDATE tasks SET plan_collection_pending=NULL WHERE task_id IN (?, ?)", (after, task))
        monkeypatch.setattr(task_store, "_COLLECTION_BATCH", 1)
    before = _flags(root, task)
    settled_early = after == task
    released = ("m/a", "m/b", "m/c") if settled_early else ("m/a",)
    _retain_late_replies_without_wake(council, monkeypatch, released)
    assert late._participant(council.h, "s1")["status"] == "pending" and _flags(root, task) == before
    measured_rest(root, job)
    maintenance_retirement.record_startup(root, gaps=False)

    select, faults = task_store._collection_ids, []

    def busy(root, column, flag, cursor):
        if column == "plan_collection_pending" and (flag, cursor) == (pending, after):
            faults.append(cursor)
            if loss == "lost":
                raise store.StoreLost("startup plan index page cannot be read")
            raise store.StoreBusy("startup plan index page is busy", reason="contention")
        return select(root, column, flag, cursor)

    _forbid_plan_redispatch(monkeypatch)
    with monkeypatch.context() as fault:
        fault.setattr(task_store, "_collection_ids", busy)
        assert maintenance.run_job(root, job) == {"state": "pending" if loss == "contended" else "failed",
                                                  "items": 3 if settled_early else 0}
    assert faults == [after]
    if pending is None:
        assert _flags(root, after) == (0, 0, 1), "the first legacy page committed without a body write"
    if not settled_early:
        assert _flags(root, task) == before and late._plan_marks(root) == []
    with store.open_store(root, write=False) as txn:
        assert txn.set_rows(plan_collection_job.CHANGED) == {}

    if loss == "lost":
        assert maintenance_jobs.job(root, job)["error"] == "StoreLost"
        assert job not in maintenance.due(root, lane="ordinary"), "a tick does not repeat a lost scan"
        measured_rest(root, job)
        maintenance_retirement.record_startup(root, gaps=False)
    assert job in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0 if settled_early else 1}
    assert "error" not in maintenance_jobs.job(root, job)
    s1 = late._participant(council.h, "s1")
    assert s1["status"] == "answered" and s1["reply"]["prose"] == "The rollback path is missing."
    marks = late._plan_marks(root)
    assert sorted(mark["review"]["subject"]["seat_id"] for mark in marks) == ["s1", "s2", "s3"][:len(released)]
    if not settled_early:
        assert all(late._participant(council.h, seat)["status"] == "pending" for seat in ("s2", "s3"))
        assert _flags(root, task)[1] == 1
        # The accepted reply's own write may leave a changed signature, not another startup scan.
        assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
    measured_rest(root, job)
    assert late._plan_marks(root) == marks and sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


def test_busy_plan_without_a_wake_survives_a_later_lost_index_page(council, monkeypatch):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
    _forbid_plan_redispatch(monkeypatch)
    measured_rest(root, job)
    maintenance_retirement.record_startup(root, gaps=False)
    select = task_store._collection_ids

    def lost(root, column, flag, cursor):
        if (column, flag, cursor) == ("plan_collection_pending", 1, task):
            raise store.StoreLost("later startup index page unavailable")
        return select(root, column, flag, cursor)

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("this candidate cannot be examined yet")

    with monkeypatch.context() as pages:
        pages.setattr(task_store, "_collection_ids", lost)
        with monkeypatch.context() as fault:
            fault.setattr(plan_record, "read_document", busy)
            assert maintenance.run_job(root, job) == {"state": "pending", "items": 0}
        assert maintenance_jobs.job(root, job)["error"] == "StoreLost"
        with store.open_store(root, write=False) as txn:
            assert txn.set_rows(plan_collection_job.CHANGED) == {}
        assert job in maintenance.due(root, lane="ordinary")
        assert maintenance.run_job(root, job, should_stop=lambda: True) == {"state": "pending", "items": 0}
        assert maintenance_jobs.job(root, job)["error"] == "StoreLost"
        assert late._participant(council.h, "s1")["status"] == "pending" and late._plan_marks(root) == []
        assert job in maintenance.due(root, lane="ordinary")
        assert maintenance.run_job(root, job) == {"state": "failed", "items": 3}
    assert maintenance_jobs.job(root, job)["error"] == "StoreLost"
    marks = late._plan_marks(root)
    assert {mark["review"]["subject"]["seat_id"] for mark in marks} == {"s1", "s2", "s3"}
    assert late._participant(council.h, "s1")["reply"]["prose"] == "The rollback path is missing."
    measured_rest(root, job)
    maintenance_retirement.record_startup(root, gaps=False)
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
    assert "error" not in maintenance_jobs.job(root, job)
    assert late._plan_marks(root) == marks and sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("fault_site", ["busy-write", "lost-write", "lost-read"])
def test_plan_store_failure_keeps_a_retained_reply_collectable(council, monkeypatch, fault_site):
    from ouroboros import maintenance, maintenance_jobs, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
    _forbid_plan_redispatch(monkeypatch)
    neighbor = document("z-neighbor", plan_record=_record([_pending()]))
    task_store.patch_document(root, neighbor["task_id"], lambda _: neighbor)
    task_store.patch_document(root, task, lambda row: {**row, "result": "a new examination is queued"})
    with store.open_store(root, write=False) as txn:
        token = txn.get_row(plan_collection_job.CHANGED, task)
    assert token is not None
    busy = fault_site == "busy-write"
    attribute = "read_document" if fault_site == "lost-read" else "patch_document"
    operation, faults = getattr(plan_record, attribute), []

    def unavailable(root, task_id, *args, **kwargs):
        if task_id == task:
            faults.append(task_id)
            raise (store.StoreBusy if busy else store.StoreLost)("unavailable during examination")
        return operation(root, task_id, *args, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(plan_record, attribute, unavailable)
        assert maintenance.run_job(root, job) == {"state": "pending" if busy else "failed", "items": 0}
        assert maintenance_jobs.job(root, job).get("error") == (None if busy else "StoreLost")
        with store.open_store(root, write=False) as txn:
            assert txn.set_rows(plan_collection_job.CHANGED) == ({task: token} if busy else {})
        assert _flags(root, neighbor["task_id"])[1] == 1  # the neighbor's unanswered seat outlives its examined wake
        assert late._plan_marks(root) == []
        if not busy:
            measured_rest(root, job)
    assert faults == [task] * (3 if busy else 1) and _flags(root, task)[1] == 1
    assert all(late._participant(council.h, seat)["status"] == "pending" for seat in ("s1", "s2", "s3"))
    if not busy:
        # A different queued write reruns the failed scan, including the unexamined seat with no token left.
        task_store.patch_document(root, neighbor["task_id"], lambda row: {**row, "result": "next trigger"})
    assert job in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, job) == {"state": "done", "items": 3}
    assert "error" not in maintenance_jobs.job(root, job)
    assert all(late._participant(council.h, seat)["status"] == "answered" for seat in ("s1", "s2", "s3"))
    assert late._participant(council.h, "s1")["reply"]["prose"] == "The rollback path is missing."
    assert {mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root)} == {"s1", "s2", "s3"}
    measured_rest(root, job)
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


def test_an_ended_plans_replies_reach_their_room_once_and_their_torn_ledger_when_it_reads_again(council, monkeypatch):
    """The author ended and its ask's ledger record holds torn bytes. The pass gives every reply to the plan and the
    room at once; the revisions the ledger refused keep the task due, and the pass after its next change that finds
    the record whole takes them there from the plan's own rows. A busy ledger lock alone keeps that pass due.
    Nothing is marked or sent twice."""
    from ouroboros import maintenance, maintenance_jobs, plan_collection_job, platform_layer, review_ledger
    from tests.test_child_duty_rest import measured_rest

    h, root, task, job = council.h, council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
    _forbid_plan_redispatch(monkeypatch)
    path = review_ledger.record_path(root, late.plan_record_now(h)["asks"][0]["record_id"])
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole) // 2])
    task_store.patch_document(root, task, lambda row: {**row, "result": "a new examination is queued"})
    assert maintenance.run_job(root, job) == {"state": "done", "items": 3}
    marks, owed = late._plan_marks(root), late.plan_record_now(h)["asks"][0]["participants"]
    assert len(marks) == 3 and all(seat["status"] == "answered" and seat["ledger_owed"] for seat in owed)
    assert maintenance.run_job(root, job) == {"state": "failed", "items": 0}  # the wake its own rows left
    assert maintenance_jobs.job(root, job)["error"] == "LedgerRevisionRefused" and _flags(root, task)[1] == 1
    measured_rest(root, job)

    path.write_bytes(whole)
    task_store.patch_document(root, task, lambda row: {**row, "result": "the next change"})

    acquire = platform_layer.acquire_exclusive_file_lock
    ledger_lock = root / "locks" / review_ledger.LEDGER_LOCK_NAME
    before = path.read_bytes()
    blocked = []

    def occupied(path, **kwargs):
        if path == ledger_lock:
            blocked.append(path)
            kwargs["outcome"].update(reason="contention", errno=None)
            return None  # the lock API returned no descriptor before its deadline
        return acquire(path, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(platform_layer, "acquire_exclusive_file_lock", occupied)
        assert maintenance.run_job(root, job) == {"state": "pending", "items": 0}
    assert blocked and path.read_bytes() == before
    assert late.plan_record_now(h)["asks"][0]["participants"] == owed and late._plan_marks(root) == marks
    assert job in maintenance.due(root, lane="ordinary")  # no task write or new wake after the lock clears
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
    record = review_ledger.load_record(root, path.stem)
    assert record["state"] == review_ledger.STATE_SETTLED
    assert {row["seat_id"]: (row["status"], row["operation_id"]) for row in record["rows"]} == {
        seat["seat_id"]: ("responded", seat["operation_id"]) for seat in owed}
    assert all(seat["reply_ref"] in row["source_refs"] for seat, row in zip(owed, record["rows"]))
    assert late.plan_record_now(h)["asks"][0]["participants"] == [{**seat, "ledger_owed": False} for seat in owed]
    assert _flags(root, task)[1] == 0 and late._plan_marks(root) == marks
    measured_rest(root, job)
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("fault_kind", ["truncated-gzip", "invalid-deflate"])
def test_a_corrupt_plan_response_does_not_starve_the_next_tasks_retained_replies(council, monkeypatch, fault_kind):
    """Inject the bare decoder failure at A's producer read; B still collects real saved replies at $0."""
    from ouroboros import maintenance, maintenance_jobs, observability, plan_collection_job
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.review_seat_outcome import UNREAD_OUTCOME, ensure_producer_prompt
    from tests.test_child_duty_rest import measured_rest

    root, job, bad = council.h.drive, plan_collection_job.JOB, "a-broken"
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
    _forbid_plan_redispatch(monkeypatch)
    request = ReviewRequest(surface="plan_review", task_id=bad, goal="review", reconciliation_identity={
        "root_task_id": bad, "subject_hash": "subject-a", "review_contract": "plan-v1", "roster_hash": "roster-a"})
    slot, operation = ReviewSlot("seat", "m"), "bad-review"
    binding = review_operation_binding(request, slot, operation)
    actor = ReviewActorRecord("seat", "m", "pending", operation_id=operation, recovery_binding=binding)
    ensure_producer_prompt(root, request, slot, actor)
    broken = document(bad, plan_record=_record([_pending(model="m", operation_id=operation, recovery_binding=binding)]))
    task_store.patch_document(root, bad, lambda _: broken)
    task_store.patch_document(root, late.PLAN_TASK, lambda row: {**row, "result": "examine B"})
    with store.open_store(root, write=False) as txn:
        assert set(txn.set_rows(plan_collection_job.CHANGED)) == {bad, late.PLAN_TASK}

    decoder_error = EOFError if fault_kind == "truncated-gzip" else zlib.error
    read, failed_reads = observability.read_call_payload, []

    def read_response(root_, *, task_id, call_id):
        if (task_id, call_id) == (bad, f"{operation}_response"):
            failed_reads.append(task_id)
            raise decoder_error("retained producer response is damaged")
        return read(root_, task_id=task_id, call_id=call_id)

    monkeypatch.setattr(observability, "read_call_payload", read_response)
    assert maintenance.run_job(root, job) == {"state": "done", "items": 3}
    assert failed_reads == [bad] and "error" not in maintenance_jobs.job(root, job)
    assert _flags(root, bad)[1] == 1 and _flags(root, late.PLAN_TASK)[1] == 0
    [(ask, participant)] = plan_record.pending_participants(plan_record.load_plan_record(root, bad))
    assert (ask["ask_id"], participant["operation_id"]) == ("a1", operation)
    assert participant["failure_code"] == UNREAD_OUTCOME and decoder_error.__name__ in participant["error"]
    assert participant["dispatched"] and participant["late_result_pending"] and not participant.get("reply")
    with store.open_store(root, write=False) as txn:
        assert set(txn.set_rows(plan_collection_job.CHANGED)) == {bad}, "only A's new observation queues a write wake"
    assert {mark["review"]["task_id"] for mark in late._plan_marks(root)} == {late.PLAN_TASK}
    assert late._participant(council.h, "s1")["reply"]["prose"] == "The rollback path is missing."
    sequence = _flags(root, bad)[2]
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
    assert _flags(root, bad)[2] == sequence, "the same gap does not write the task again"
    measured_rest(root, job)
    assert failed_reads == [bad, bad] and sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize(("suffix", "decoder_error"), [
    pytest.param("response", EOFError, id="truncated-response"),
    pytest.param("response", zlib.error, id="bad-response-deflate"),
    pytest.param("prompt", EOFError, id="truncated-prompt"),
    pytest.param("response", sqlite3.DatabaseError, id="damaged-sqlite-response"),
    pytest.param("response", EvidenceCorrupt, id="verification-failed-response"),  # typed: a read gap, not lost custody
    pytest.param("prompt", EvidenceCorrupt, id="verification-failed-prompt"),
])
def test_unread_plan_seat_does_not_starve_its_council_and_recovers_on_change(council, monkeypatch, suffix, decoder_error):
    from ouroboros import maintenance, observability, plan_collection_job
    from ouroboros.review_seat_outcome import UNREAD_OUTCOME
    from ouroboros.tools import plan_ask
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
    _forbid_plan_redispatch(monkeypatch)

    plan_record.update_participant(root, task, ask_id="a1", seat_id="s1", facts={
        "cost": 0.01, "resolved_model": "retained-model-label", "awaiting_since": "2026-12-01T00:00:00Z"})
    prior = late._participant(council.h, "s1")
    operation = prior["operation_id"]
    read, faults = observability.read_call_payload, []

    def read_call(root_, *, task_id, call_id):
        if (task_id, call_id) == (task, f"{operation}_{suffix}"):
            faults.append(call_id)
            exc = decoder_error("damaged plan call")
            if isinstance(exc, sqlite3.DatabaseError):
                exc.sqlite_errorcode = 11  # SQLITE_CORRUPT is not a retry signal.
            raise exc
        return read(root_, task_id=task_id, call_id=call_id)

    def marked_seats():
        return sorted(mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root))

    with monkeypatch.context() as damaged:
        damaged.setattr(observability, "read_call_payload", read_call)
        if suffix == "prompt":
            seq = _flags(root, task)[2]
            event = {"surface": "plan_review", "task_id": task, "operation_id": operation}
            assert plan_ask.attach_late_reply(root, event) == 0  # a notice cannot stand in for an unread assignment
            assert faults.pop() == f"{operation}_prompt" and _flags(root, task)[2] == seq
        assert maintenance.run_job(root, job) == {"state": "done", "items": 2}
        assert faults == [f"{operation}_{suffix}"]
        [(ask, unread)] = plan_record.pending_participants(plan_record.load_plan_record(root, task))
        assert (ask["ask_id"], unread["seat_id"], unread["failure_code"]) == ("a1", "s1", UNREAD_OUTCOME)
        assert unread["unresolved"] and unread["late_result_pending"] and not unread.get("reply")
        for key in ("operation_id", "prompt_ref", "response_ref", "recovery_binding", "dispatched", "cost",
                    "resolved_model", "awaiting_since"):
            assert unread.get(key) == prior.get(key), key
        assert _flags(root, task)[1] == 1 and marked_seats() == ["s2", "s3"]
        assert late._participant(council.h, "s2")["reply"]["prose"] == "Looks sound to me."
        sequence = _flags(root, task)[2]
        assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
        assert _flags(root, task)[2] == sequence
        measured_rest(root, job)
        assert faults == [f"{operation}_{suffix}"] * 2

    # The original bytes are readable again; an addressed change wakes the existing duty, not a new ask.
    task_store.patch_document(root, task, lambda row: {**row, "result": "retry reading the restored source"})
    assert maintenance.run_job(root, job) == {"state": "done", "items": 1}
    s1 = late._participant(council.h, "s1")
    assert s1["status"] == "answered" and s1["operation_id"] == operation and not s1["unresolved"]
    assert not s1["failure_code"] and s1["reply"]["prose"] == "The rollback path is missing."
    assert _flags(root, task)[1] == 0 and marked_seats() == ["s1", "s2", "s3"]
    measured_rest(root, job)
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize(("source", "suffix", "trigger", "controller_state"), [
    ("sqlite-busy", "response", "boot", None),
    ("sqlite-legacy-lock", "prompt", "wake", None),
    ("container-lock", "response", "wake", "dead"),
    ("container-lock", "response", "wake", "alive"),
    ("container-lock", "response", "wake", "unknown"),
    ("container-lock-damaged-index", "response", "wake", "dead"),
    ("container-lock-damaged-index", "response", "wake", "alive"),
    ("container-lock-damaged-index", "response", "wake", "unknown"),
    ("pack-index", "prompt", "wake", None),
])
def test_busy_plan_call_retries_without_a_new_write_or_dispatch(council, monkeypatch, source, suffix, trigger, controller_state):
    from ouroboros import evidence_packs, maintenance, maintenance_jobs, maintenance_retirement, observability
    from ouroboros import plan_collection_job, review_operation, task_source_store
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a",))
    _forbid_plan_redispatch(monkeypatch)
    controller = {"pid": 7, "session": "another-controller"}
    if controller_state is not None:
        plan_record.update_participant(root, task, ask_id="a1", seat_id="s1", facts={"review_controller": controller})
    prior = late._participant(council.h, "s1")
    if controller_state is not None:
        assert prior["review_controller"] == controller
    before = _flags(root, task)
    operation = prior["operation_id"]
    call_id = f"{operation}_{suffix}"
    if trigger == "boot":
        measured_rest(root, job)
        maintenance_retirement.record_startup(root, gaps=False)
    else:
        reply_manifest, _, reply_refs = observability.read_call_payload(root, task_id=task, call_id=f"{operation}_response")
        plan_collection_job.producer_published(root, [task, f"{operation}_response", reply_refs["manifest_ref"]["sha256"]])
        assert job in maintenance.due(root, lane="ordinary")
    with store.open_store(root, write=False) as txn:
        wake = txn.get_row(plan_collection_job.CHANGED, task)
    assert bool(wake) is (trigger == "wake")

    error = {
        "sqlite-busy": sqlite3.OperationalError("SQLite source temporarily unavailable"),
        "sqlite-legacy-lock": sqlite3.OperationalError("database is locked"),
        "container-lock": task_source_store.ContainerLockBusy(errno.EAGAIN, "container unavailable"),
        "container-lock-damaged-index": task_source_store.ContainerLockBusy(errno.EAGAIN, "container unavailable"),
        "pack-index": evidence_packs.EvidenceUnavailable("pack index unavailable", reason="busy"),
    }[source]
    if source == "sqlite-busy":
        error.sqlite_errorcode = 517  # SQLITE_BUSY_SNAPSHOT; the primary code, not the message, means busy.
    read, faults = observability.read_call_payload, []

    def read_call(root_, *, task_id, call_id):
        if (task_id, call_id) == (task, f"{operation}_{suffix}"):
            faults.append(call_id)
            raise error
        return read(root_, task_id=task_id, call_id=call_id)

    with monkeypatch.context() as fault:
        if source == "container-lock-damaged-index":
            container_read = observability.container_blob_bytes
            reply_ref = reply_manifest["full_payload_ref"]
            assert container_read(root, reply_ref, task_id=task) is not None
            archive = evidence_packs.packs_dir(root)
            archive.mkdir(parents=True, exist_ok=True)
            (archive / evidence_packs.DAMAGED_MARK).touch()
            container_waits = []
            wait_limit = task_source_store._BUSY_TIMEOUT_SEC

            def observe_read_call(root_, *, task_id, call_id, **kwargs):
                if (task_id, call_id) == (task, f"{operation}_{suffix}"):
                    faults.append(call_id)
                return read(root_, task_id=task_id, call_id=call_id, **kwargs)

            def read_container(root_, ref, **kwargs):
                if kwargs.get("task_id") == task and ref["sha256"] == reply_ref["sha256"]:
                    container_waits.append(store.bounded_wait(wait_limit))
                    raise error
                return container_read(root_, ref, **kwargs)

            fault.setattr(observability, "read_call_payload", observe_read_call)
            fault.setattr(observability, "container_blob_bytes", read_container)
        else:
            fault.setattr(observability, "read_call_payload", read_call)
        if controller_state is not None:
            probe = review_operation.controller_state
            fault.setattr(review_operation, "controller_state",
                          lambda identity: controller_state if identity == controller else probe(identity))
        assert maintenance.run_job(root, job) == {"state": "pending", "items": 0}
    assert faults == [call_id]
    if source == "container-lock-damaged-index":
        # One logical read first probes, then retries with a bounded wait after the fallbacks fail.
        probe_wait, retry_wait = container_waits
        assert probe_wait == 0 < retry_wait <= wait_limit
    assert "error" not in maintenance_jobs.job(root, job)
    assert _flags(root, task) == before and late._participant(council.h, "s1") == prior
    with store.open_store(root, write=False) as txn:
        assert txn.get_row(plan_collection_job.CHANGED, task) == wake
    assert late._plan_marks(root) == []

    # Next ordinary pass recovers the very same stored reply, including after a lost publication.
    assert job in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, job) == {"state": "done", "items": 1}
    recovered = late._participant(council.h, "s1")
    assert recovered["status"] == "answered" and recovered["operation_id"] == operation
    assert recovered["reply"]["prose"] == "The rollback path is missing."
    assert [mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root)] == ["s1"]
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0}  # the recovery's own change
    measured_rest(root, job)
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("controller_state", ["alive", "unknown"])
def test_waiting_plan_controller_without_contention_does_not_keep_collection_due(council, monkeypatch, controller_state):
    from ouroboros import maintenance, observability, plan_collection_job, review_operation
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a",))
    _forbid_plan_redispatch(monkeypatch)
    controller = {"pid": 7, "session": "another-controller"}
    plan_record.update_participant(root, task, ask_id="a1", seat_id="s1", facts={"review_controller": controller})
    prior = late._participant(council.h, "s1")
    assert prior["review_controller"] == controller
    before, operation = _flags(root, task), prior["operation_id"]
    read, probe = observability.read_call_payload, review_operation.controller_state
    _, _, refs = read(root, task_id=task, call_id=f"{operation}_response")
    plan_collection_job.producer_published(root, [task, f"{operation}_response", refs["manifest_ref"]["sha256"]])

    def read_call(root_, *, task_id, call_id):
        if task_id == task and call_id in {f"{operation}_response", f"{operation}_error"}:
            raise FileNotFoundError(call_id)  # waiting for the original writer, not a contended read
        return read(root_, task_id=task_id, call_id=call_id)

    monkeypatch.setattr(observability, "read_call_payload", read_call)
    monkeypatch.setattr(review_operation, "controller_state",
                        lambda identity: controller_state if identity == controller else probe(identity))
    assert job in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, job) == {"state": "done", "items": 0}
    assert _flags(root, task) == before and late._participant(council.h, "s1") == prior
    assert late._plan_marks(root) == []
    measured_rest(root, job)
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


def test_legacy_session_plan_retries_a_contended_assignment_read_and_reads_it_once(tmp_path, monkeypatch):
    from ouroboros import maintenance, observability, plan_collection_job, review_operation, task_source_store
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewRouteKind, ReviewSlot
    from ouroboros.review_seat_outcome import ensure_producer_prompt
    from ouroboros.tools.plan_review_runtime import checkpoint_participant
    from tests.test_child_duty_rest import measured_rest

    task, operation, job = "legacy-session", "session-op", plan_collection_job.JOB
    request = ReviewRequest(surface="plan_review", task_id=task, goal="review", reconciliation_identity={
        "root_task_id": task, "subject_hash": "subject", "review_contract": "plan-v1", "roster_hash": "roster"})
    slot = ReviewSlot("seat", "codex", route=ReviewRouteKind.AGENT_SESSION, session_target="codex")
    seat = _pending(model=slot.model, route=slot.route.value, checkpoint_required=True)
    publish(tmp_path, document(task, "running", plan_record=_record([seat])))
    binding = review_operation_binding(request, slot, operation)
    ensure_producer_prompt(tmp_path, request, slot, ReviewActorRecord(
        "seat", "codex", "pending", operation_id=operation, recovery_binding=binding))
    # The start checkpoint landed but the barrier never wrote a binding into the participant.
    controller = {"pid": 7, "session": "another-controller"}
    monkeypatch.setattr(review_operation, "controller_identity", lambda: dict(controller))
    checkpoint_participant(tmp_path, task, "a1", slot.slot_id, operation, "session-invocation")
    task_store.patch_document(tmp_path, task, lambda row: {**row, "status": "completed"})
    [(ask, prior)] = plan_record.pending_participants(plan_record.load_plan_record(tmp_path, task))
    assert not prior.get("recovery_binding") and prior["review_controller"] == controller
    assert prior["pending_invocation_id"] == "session-invocation"
    assert prior["operation_state"] == "pending_dispatch" and prior["late_result_pending"]
    _forbid_plan_redispatch(monkeypatch)
    probed = []

    def controller_state(identity):
        probed.append(identity)
        return "alive" if identity == controller else "dead"

    monkeypatch.setattr(review_operation, "controller_state", controller_state)
    before = _flags(tmp_path, task)
    read, prompts = observability.read_call_payload, []

    def read_call(root, *, task_id, call_id):
        if (task_id, call_id) == (task, f"{operation}_prompt"):
            prompts.append(call_id)
            if len(prompts) == 1:  # the collector's own read of the frozen assignment
                raise task_source_store.ContainerLockBusy(errno.EAGAIN, "prompt container unavailable")
        return read(root, task_id=task_id, call_id=call_id)

    monkeypatch.setattr(observability, "read_call_payload", read_call)
    assert maintenance.run_job(tmp_path, job) == {"state": "pending", "items": 0}
    assert prompts == [f"{operation}_prompt"] and not probed  # retried, never projected as a lost seat
    assert _flags(tmp_path, task) == before
    assert list(plan_record.pending_participants(plan_record.load_plan_record(tmp_path, task))) == [(ask, prior)]
    # The prompt is now readable: that one read binds the seat's collection, which reads it no second time. No
    # response exists and the controller still owns the seat.
    assert job in maintenance.due(tmp_path, lane="ordinary")
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    assert prompts == [f"{operation}_prompt"] * 2 and probed == [controller]
    assert _flags(tmp_path, task) == before and late._plan_marks(tmp_path) == []
    assert list(plan_record.pending_participants(plan_record.load_plan_record(tmp_path, task))) == [(ask, prior)]
    measured_rest(tmp_path, job)


def _kept_plan_wave(root, task, seats, monkeypatch, *, engine_refs=None, queued=(), credit=()):
    """Write a pre-barrier wave: Plan's pre-send checkpoint, original prompt, START and terminal observation.
    A ``queued`` or ``credit`` seat keeps only its START, without a claim: it never named a run."""
    from ouroboros import delegate_custody, review_operation
    from ouroboros.delegate_invocation import QUEUED_WITHOUT_RUN_ID
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewRouteKind, ReviewSlot
    from ouroboros.review_seat_outcome import ensure_producer_prompt
    from ouroboros.tools.plan_review_runtime import checkpoint_participant

    request = ReviewRequest(surface="plan_review", task_id=task, goal="review", session_root=str(root),
                            reconciliation_identity={"root_task_id": task, "subject_hash": "revision-1",
                                                     "review_contract": "plan-v1", "roster_hash": "frozen"})
    slots = [ReviewSlot(seat, "codex", route=ReviewRouteKind.AGENT_SESSION, session_target="codex") for seat in seats]
    record = _record([_participant(slot.slot_id, model=slot.model, dispatched=False) | {
        "route": slot.route.value, "checkpoint_required": True,
        **({"failure_code": QUEUED_WITHOUT_RUN_ID} if slot.slot_id in queued else {})} for slot in slots])
    with store.open_store(root, write=True) as txn:
        txn.store_task(document(task, "running", plan_record=record))
    terminals = {}
    with monkeypatch.context() as before_barrier:
        before_barrier.setattr(review_operation, "controller_identity", lambda: dict(GONE))
        for slot in slots:
            seat = slot.slot_id
            operation, token, run_id = (f"{name}-{task}-{seat}" for name in ("op", "inv", "run"))
            binding = review_operation_binding(request, slot, operation)
            ensure_producer_prompt(root, request, slot, ReviewActorRecord(
                seat, slot.model, "pending", operation_id=operation, recovery_binding=binding))
            checkpoint_participant(root, task, "a1", seat, operation, token)
            start = {"engine_ref": engine_refs[seat]} if engine_refs and seat in engine_refs else {}
            if seat in (*queued, *credit):
                approval = {"client": "test-client", "revisions": ["grant"]}
                assert delegate_custody.record_start_requested(
                    root, task_id=task, root_task_id=task, invocation_id=token, idempotency_key=token,
                    surface="plan_review", slot_id=seat, operation_id=operation, route="codex",
                    handshake_store_id=STORE, **start, request={
                        "prompt": "the question", "primaryHarness": "codex", "harnesses": ["codex"], "mode": "ask",
                        "access": "readonly", "authPreference": "subscription",
                        "scope": {"kind": "project", "root": str(root)},
                        **({"creditApproval": approval} if seat in credit else {})})
                continue
            _, terminals[run_id] = kept_session_final(root, request, slot, operation, run_id=run_id, token=token,
                                                      text=late._reply(f"Advice from {seat}."), start=start, started=start)
    prior = _kept_plan_seats(root, task)
    assert tuple(prior) == tuple(seats)
    assert all(row["pending_invocation_id"] and not row.get("recovery_binding") and not row.get("delegated_run_id")
               for row in prior.values())
    task_store.patch_document(root, task, lambda row: {**row, "status": "completed"})
    return terminals


def _kept_plan_seats(root, task):
    return {row["seat_id"]: row for row in plan_record.load_plan_record(root, task)["asks"][0]["participants"]}


@pytest.mark.parametrize("engine", ["no-answer", "answered-refusal", "refused-run-read", "answered-run-read"])
def test_stop_during_an_engine_wait_leaves_the_ended_plans_wake_and_replies_owed(tmp_path, monkeypatch, engine):
    from ouroboros import delegate_custody, maintenance, plan_collection_job, review_seat_outcome
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    publish(tmp_path)
    task, job = "stopped-wave", plan_collection_job.JOB
    # An engine that spoke leaves one last seat: no later seat's Stop check can accidentally preserve the wake for us.
    terminals = _kept_plan_wave(tmp_path, task, ("s1", "s2") if engine == "no-answer" else ("s1",), monkeypatch)
    exited_controller(monkeypatch)
    _forbid_plan_redispatch(monkeypatch)
    # A one-shot observation makes the collector, rather than the job's final should_stop(), retain the wake.
    stops, handshakes, opened, booked = [], [], [], []
    prior, custody = _kept_plan_seats(tmp_path, task), delegate_custody.custody_rows(tmp_path)
    with store.open_store(tmp_path, write=False) as txn:
        wake = txn.get_row(plan_collection_job.CHANGED, task)
    assert wake

    refusal = ClaudexorUnavailable("daemon_busy", "received refusal", status_code=503)

    class Gateway(ObservingGateway):
        store_identity = STORE

        def get_run(self, run_id, *, timeout_sec=None):
            stops.append(True)  # during the read, whatever it then answers
            return super().get_run(run_id, timeout_sec=timeout_sec)

    def opening(*, timeout_sec):
        handshakes.append(timeout_sec)
        if len(handshakes) > 1:
            raise unanswered_open()
        if engine.endswith("run-read"):
            return Gateway(refusal if engine == "refused-run-read" else terminals[f"run-{task}-s1"], [])
        stops.append(True)
        raise refusal if engine == "answered-refusal" else unanswered_open()

    read = review_seat_outcome.retained_terminal_detail
    monkeypatch.setattr(review_seat_outcome, "retained_terminal_detail",
                        lambda *args, **kw: opened.append(args[2]) or read(*args, **kw))
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", opening)
    monkeypatch.setattr("ouroboros.claudexor_daemon.owned_descriptor_path", lambda: tmp_path / "absent-engine")
    monkeypatch.setattr("ouroboros.usage_accounting.record_subscription_session", lambda run, **_: booked.append(run))
    assert maintenance.run_job(tmp_path, job, should_stop=lambda: stops.pop() if stops else False) == {
        "state": "pending", "items": 0}
    assert len(handshakes) == 1 and not stops and not opened and not booked
    assert _kept_plan_seats(tmp_path, task) == prior and delegate_custody.custody_rows(tmp_path) == custody
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(plan_collection_job.CHANGED, task) == wake

    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": len(terminals)}
    assert opened == booked == list(terminals)
    seats = _kept_plan_seats(tmp_path, task)
    assert [(s["status"], s["operation_id"], s["reply"]["prose"]) for s in seats.values()] == [
        ("answered", prior[seat]["operation_id"], f"Advice from {seat}.") for seat in prior]


@pytest.mark.parametrize("first_open", ["silent", "healthy"], ids=["one-bounded-opening", "healthy-each-seat-read"])
def test_plan_pass_reuses_only_one_silent_opening_and_tries_the_engine_again_next_pass(tmp_path, monkeypatch, first_open):
    from ouroboros import maintenance, plan_collection_job

    publish(tmp_path)
    task, job = "wide-wave", plan_collection_job.JOB
    work = {"kind": "work", "descriptor": "other-engine", "store": STORE}
    seats = ("s1", "s2", "s3", "s4", "other")
    terminals = _kept_plan_wave(tmp_path, task, seats, monkeypatch, engine_refs={"other": work})
    exited_controller(monkeypatch)
    _forbid_plan_redispatch(monkeypatch)
    descriptor = tmp_path / "owned-descriptor"
    descriptor.write_text("one engine generation", encoding="utf-8")
    monkeypatch.setattr("ouroboros.claudexor_daemon.owned_descriptor_path", lambda: descriptor)
    monkeypatch.setattr("ouroboros.claudexor_daemon.attach_home", lambda: None)
    calls, opens, booked = [], [], []
    mode = first_open

    class Gateway(ObservingGateway):
        def get_run(self, run_id, *, timeout_sec=None):
            calls.append((self.engine_ref, run_id))
            return terminals[run_id]

    def gateway(ref=None):
        reader = Gateway(None, [])
        reader.engine_ref, reader.store_identity = ref, STORE
        return reader

    def opening(*, timeout_sec):
        opens.append(timeout_sec)
        if mode == "silent":
            raise unanswered_open()  # charge its supplied deadline to the virtual wait, without sleeping
        return gateway()

    def other(ref, *, timeout_sec):
        assert ref == work and timeout_sec > 0
        return gateway(ref)

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", opening)
    monkeypatch.setattr("ouroboros.execution_domain.bound_gateway", other)
    monkeypatch.setattr("ouroboros.usage_accounting.record_subscription_session", lambda run, **_: booked.append(run))
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 5}
    local, distinct = list(terminals)[:4], list(terminals)[4]
    if mode == "silent":
        assert len(opens) == 1 and opens[0] > 0   # virtual wait: one bound rather than four
        assert calls == [(work, distinct)]  # the other engine is still read independently
    else:
        assert len(opens) == 4 and calls == [(None, run_id) for run_id in local] + [(work, distinct)]
    assert booked == list(terminals)
    assert [s["reply"]["prose"] for s in _kept_plan_seats(tmp_path, task).values()] == [f"Advice from {s}." for s in seats]

    opens.clear()
    calls.clear()
    first_booked = list(booked)
    mode = "healthy"
    following = _kept_plan_wave(tmp_path, "next-wave", ("s1",), monkeypatch)
    terminals.update(following)
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 1}
    assert len(opens) == 1 and calls == [(None, next(iter(following)))]
    assert booked == first_booked + list(following)


def test_ended_plan_asks_again_for_starts_without_a_run_until_an_engine_refuses_them(tmp_path, monkeypatch):
    """A queued start and a credit start without a claim can only be looked for by their token. While an engine gives no
    answer, or says only "not now", the wake becomes the timed retry of exactly those operations, and each due visit
    renews it; a refusal spends it. A Stop that came during such a wait goes first and leaves the wake as it was."""
    from ouroboros import delegate_custody, maintenance, review_operation
    from ouroboros import plan_collection_job as job
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    publish(tmp_path)
    task, clock, opens, stops = "runless-wave", [1_000.0], [], []
    work = {"kind": "work", "descriptor": "other-engine", "store": STORE}
    _kept_plan_wave(tmp_path, task, ("queued", "credit", "other"), monkeypatch, engine_refs={"other": work},
                    queued=("queued",), credit=("credit", "other"))
    exited_controller(monkeypatch)
    _forbid_plan_redispatch(monkeypatch)
    descriptor = tmp_path / "owned-descriptor"
    descriptor.write_text("one engine generation", encoding="utf-8")
    monkeypatch.setattr("ouroboros.claudexor_daemon.owned_descriptor_path", lambda: descriptor)
    monkeypatch.setattr("ouroboros.claudexor_daemon.attach_home", lambda: None)
    monkeypatch.setattr(job, "_now", lambda: clock[0])
    answers = {"silent": unanswered_open(), "busy": ClaudexorUnavailable("daemon_busy", "fixture", status_code=503),
               "too-old": ClaudexorUnavailable("engine_too_old", "fixture")}
    engine = "silent"

    def opening(ref=None, *, timeout_sec=None, attach=None):  # only records: its reader would swallow an assertion
        opens.append((ref, timeout_sec, attach))
        stops.append(True)
        raise answers[engine]

    def wake():
        with store.open_store(tmp_path, write=False) as txn:
            return txn.get_row(job.CHANGED, task)

    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", opening)
    monkeypatch.setattr("ouroboros.execution_domain.bound_gateway", opening)
    seats, custody, written = _kept_plan_seats(tmp_path, task), delegate_custody.custody_rows(tmp_path), wake()
    assert written
    assert maintenance.run_job(tmp_path, job.JOB, should_stop=lambda: stops.pop() if stops else False) == {
        "state": "pending", "items": 0}
    assert len(opens) == 1 and wake() == written

    bound, owed = review_operation._OBSERVE_TIMEOUT_SEC, sorted(seat["operation_id"] for seat in seats.values())
    for engine in answers:  # the change's own visit, then two of the timer's
        opens.clear()
        assert maintenance.run_job(tmp_path, job.JOB) == {"state": "done", "items": 0}
        # Only silence is shared, and only by the two seats of the owned engine: another engine is always asked itself.
        assert opens == [(None, bound, None)] * (1 if engine == "silent" else 2) + [(work, bound, False)]
        assert wake() == (None if engine == "too-old" else {
            "retry_at": clock[0] + job.CREDIT_RECHECK_SEC, "credit_operations": owed})
        assert maintenance.run_job(tmp_path, job.JOB) is None
        clock[0] += job.CREDIT_RECHECK_SEC
    assert _kept_plan_seats(tmp_path, task) == seats and delegate_custody.custody_rows(tmp_path) == custody


@pytest.mark.parametrize("entry", ["after-end", "late-hook"])
def test_plan_collection_only_skips_last_execution_in_an_unattended_pass(council, monkeypatch, tmp_path, entry):
    from ouroboros import maintenance, plan_collection_job, reviewer_slot_config
    from ouroboros.tools import plan_ask

    root, task = council.h.drive, late.PLAN_TASK
    late._end(council.h)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a",))
    _forbid_plan_redispatch(monkeypatch)
    path = tmp_path / "last-execution.json"
    newer = json.dumps({"s1": {"surface": "commit_gate", "ts": "2026-12-14T03:00:00Z"}})
    path.write_text(newer, encoding="utf-8")
    monkeypatch.setattr(reviewer_slot_config, "_last_execution_path", lambda: path)
    operation = late._participant(council.h, "s1")["operation_id"]
    if entry == "after-end":
        assert maintenance.run_job(root, plan_collection_job.JOB) == {"state": "done", "items": 1}
        assert path.read_text(encoding="utf-8") == newer
    else:
        assert plan_ask.attach_late_reply(root, {"surface": "plan_review", "task_id": task, "operation_id": operation}) == 1
        assert json.loads(path.read_text(encoding="utf-8"))["s1"]["surface"] == "plan_review"
    seat = late._participant(council.h, "s1")
    assert seat["status"] == "answered" and seat["reply"]["prose"] == "The rollback path is missing."
    assert seat["cost"] == 0.01 and sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("state", ["alive", "unknown"])
def test_unread_plan_source_defers_to_its_recorded_controller(tmp_path, monkeypatch, state):
    from ouroboros import observability, review_operation
    from ouroboros.tools.plan_review_runtime import collect_plan_participant

    controller = {"pid": 7, "session": "another-controller"}
    seat = _pending(operation_id="op-addressed", review_controller=controller)
    probes = []

    def unread(*args, **kwargs):
        raise EOFError("damaged prompt")

    monkeypatch.setattr(observability, "read_call_payload", unread)
    monkeypatch.setattr(review_operation, "controller_state", lambda identity: probes.append(identity) or state)
    row, observed = collect_plan_participant(tmp_path, "task-1", {"ask_id": "a1"}, seat, usage_ctx=None)
    assert row is None and observed == seat
    assert probes == [controller]


def test_plan_wakes_compare_opaque_tokens_and_keep_concurrent_replacement(tmp_path, monkeypatch):
    from ouroboros import maintenance, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    job, changed = plan_collection_job.JOB, plan_collection_job.CHANGED
    for task in ("a-plan", "b-plan"):
        task_store.patch_document(tmp_path, task, lambda _, task=task: document(task, plan_record=_record([_pending()])))
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    with store.open_store(tmp_path, write=True) as txn:
        for task in ("a-plan", "b-plan"):
            txn.conn.execute("INSERT INTO obligations(set_name,id,facts) VALUES (?,?,?)", (changed, task, "torn {"))

    examined, load = [], plan_record.load_plan_record

    def observe(root, task_id):
        examined.append(task_id)
        if task_id == "b-plan":
            plan_collection_job.producer_published(root, [task_id, "concurrent", "digest"])
        return load(root, task_id)

    def no_scan(*args, **kwargs):
        pytest.fail("a healthy change-only tick does not walk the index")

    monkeypatch.setattr(task_store, "_collection_ids", no_scan)
    with monkeypatch.context() as race:
        race.setattr(plan_record, "load_plan_record", observe)
        assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    assert examined == ["a-plan", "b-plan"]
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.set_rows(changed) == {"b-plan": {"producer": ["b-plan", "concurrent", "digest"]}}
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    assert all(_flags(tmp_path, task)[1] == 1 for task in examined)
    measured_rest(tmp_path, job)


def test_plan_ack_io_failure_reaches_maintenance_without_consuming_wake(tmp_path):
    from ouroboros import maintenance, maintenance_jobs, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    job, changed = plan_collection_job.JOB, plan_collection_job.CHANGED
    publish(tmp_path, document("plan", plan_record=_record([_pending()])))
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    plan_collection_job.producer_published(tmp_path, ["plan", "retained", "digest"])
    before = maintenance_jobs.job(tmp_path, job)
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("CREATE TRIGGER broken_ack BEFORE DELETE ON obligations "
                         f"WHEN OLD.set_name='{changed}' BEGIN SELECT RAISE(ABORT, 'ack refused'); END")
    with pytest.raises(store.StoreError, match="ack refused"):
        maintenance.run_job(tmp_path, job)
    assert maintenance_jobs.job(tmp_path, job) == before
    with store.open_store(tmp_path, write=True) as txn:
        assert txn.get_row(changed, "plan") == {"producer": ["plan", "retained", "digest"]}
        txn.conn.execute("DROP TRIGGER broken_ack")
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    assert _flags(tmp_path, "plan")[1] == 1
    measured_rest(tmp_path, job)


@pytest.mark.parametrize("visit", ["timer-only", "startup", "failed-discovery"])
def test_discovered_plan_siblings_are_not_filtered_by_a_due_credit_timer(council, monkeypatch, visit):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, plan_collection_job as job

    root, task = council.h.drive, late.PLAN_TASK
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job.JOB) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a",))
    _forbid_plan_redispatch(monkeypatch)
    sibling = late._participant(council.h, "s1")
    assert sibling["status"] == "pending" and late._plan_marks(root) == []
    op = late._participant(council.h, "s2")["operation_id"]
    monkeypatch.setattr(job, "_now", lambda: 1_000.0)
    with store.open_store(root, write=True) as txn:
        assert txn.get_row(job.CHANGED, task) is None, "the saved reply lost its wake"
        txn.put_row(job.CHANGED, task, {"retry_at": 1_000.0, "credit_operations": [op]})
        if visit == "failed-discovery":
            maintenance_jobs.record_in(txn, job.JOB, state="failed", addressed=True, error="StoreLost")
    if visit == "startup":
        maintenance_retirement.record_startup(root, gaps=False)

    discovers = visit != "timer-only"
    assert maintenance.run_job(root, job.JOB) == {"state": "done", "items": int(discovers)}
    s1 = late._participant(council.h, "s1")
    assert (s1["status"], s1["operation_id"]) == ("answered" if discovers else "pending", sibling["operation_id"])
    if discovers:
        assert s1["reply"]["prose"] == "The rollback path is missing."
    assert [mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root)] == (["s1"] if discovers else [])
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


@pytest.mark.parametrize("index_lost", [False, True], ids=["readable-index", "unavailable-index"])
def test_invalid_plan_rests_until_its_record_is_repaired(tmp_path, monkeypatch, index_lost):
    from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    def lost(*_args):
        raise store.StoreLost("the index cannot serve this scan")

    publish(tmp_path, document("invalid", plan_record={"schema_version": 99, "asks": []}))
    assert _flags(tmp_path, "invalid")[1] == 1
    with monkeypatch.context() as fault:
        if index_lost:
            fault.setattr(task_store, "_collection_ids", lost)
        # An already queued candidate is examined even if startup discovery cannot serve it; that discovery failed.
        assert maintenance.run_job(tmp_path, plan_collection_job.JOB) == {
            "state": "failed" if index_lost else "done", "items": 0}
    for _ in range(5):
        measured_rest(tmp_path, plan_collection_job.JOB)
    assert _flags(tmp_path, "invalid")[1] == 1, "examination does not clear plan debt"
    task_store.patch_document(tmp_path, "invalid", lambda row: {**row, "plan_record": _record()})
    assert _flags(tmp_path, "invalid")[1] == 0
    measured_rest(tmp_path, plan_collection_job.JOB)
    if index_lost:  # boot scans the failed discovery again; a whole scan clears its error
        maintenance_retirement.record_startup(tmp_path, gaps=False)
        assert maintenance.run_job(tmp_path, plan_collection_job.JOB) == {"state": "done", "items": 0}
        assert "error" not in maintenance_jobs.job(tmp_path, plan_collection_job.JOB)
        measured_rest(tmp_path, plan_collection_job.JOB)


def test_a_lost_scan_still_examines_queued_changes_and_the_next_change_scans_again(tmp_path, monkeypatch):
    """#3794: a discovery the store ends otherwise is ``failed``, not done; the queued change is examined all the same
    and nothing repeats it until the next queued change, which scans again; the first whole scan clears the error."""
    from ouroboros import maintenance, maintenance_jobs, plan_collection_job
    from tests.test_child_duty_rest import measured_rest

    job, select, pages = plan_collection_job.JOB, task_store._collection_ids, []

    def lost(root, column, flag, cursor):
        if column != "plan_collection_pending":
            return select(root, column, flag, cursor)
        pages.append(cursor)
        raise store.StoreLost("the index cannot serve this scan")

    def failed(scans):
        assert maintenance.run_job(tmp_path, job) == {"state": "failed", "items": 0}
        assert maintenance_jobs.job(tmp_path, job)["error"] == "StoreLost" and len(pages) == scans
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.set_rows(plan_collection_job.CHANGED) == {}, "the queued change was examined"
        measured_rest(tmp_path, job)

    publish(tmp_path, document("invalid", plan_record={"schema_version": 99, "asks": []}))
    with monkeypatch.context() as fault:
        fault.setattr(task_store, "_collection_ids", lost)
        failed(1)
        task_store.patch_document(tmp_path, "invalid", lambda row: {**row, "result": "still invalid"})
        failed(2)  # the task's next write queued its change: the scan runs again
    task_store.patch_document(tmp_path, "invalid", lambda row: {**row, "result": "readable index"})
    assert maintenance.run_job(tmp_path, job) == {"state": "done", "items": 0}
    assert "error" not in maintenance_jobs.job(tmp_path, job) and len(pages) == 2
    measured_rest(tmp_path, job)
    assert _flags(tmp_path, "invalid")[1] == 1, "examination does not clear plan debt"


def test_storeless_roundtrip_and_reimport_preserve_plan_and_derive_selector(tmp_path):
    original = document("task", plan_record=_record([_pending()]), result="exact historical text")
    source, restored = tmp_path / "source", tmp_path / "restored"
    publish(source, original)
    store_import.export_facts(source)
    exported = source / "task_results/task.json"
    copied = restored / "task_results/task.json"
    copied.parent.mkdir(parents=True)
    copied.write_bytes(exported.read_bytes())
    store_import.ensure_current_store(restored, with_children=False)
    assert task_store.read_document(restored, "task") == original and _flags(restored, "task")[1] == 1
    closed = copy.deepcopy(original)
    closed["plan_record"]["asks"][0]["participants"][0]["status"] = "answered"
    copied.write_text(json.dumps(closed), encoding="utf-8")
    store_import.ensure_current_store(restored, with_children=False)
    assert task_store.read_document(restored, "task") == original  # boot only opens the store
    store_import.run_legacy_reconcile(restored)
    assert task_store.read_document(restored, "task") == closed and _flags(restored, "task")[1] == 0


@pytest.mark.parametrize("malformed", [
    None, {"prose": "\ud800"}, {"objections": [{"id": "\ud800", "text": "Body"}]},
    {"objections": [{"id": "point", "text": "\ud800"}]}, {"withdrawn": [{"id": "\ud800", "why": "Reason"}]},
    {"withdrawn": [{"id": "point", "why": "\ud800"}]},
], ids=["nested", "prose", "objection-id", "objection-text", "withdrawal-id", "withdrawal-why"])
def test_malformed_plan_reply_keeps_its_source_and_valid_items_or_neighbors_settle_once(council, monkeypatch, malformed):
    from ouroboros import maintenance, plan_collection_job
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.task_results import write_task_result
    from tests.test_child_duty_rest import measured_rest

    h, task, job = council.h, late.PLAN_TASK, plan_collection_job.JOB
    root, neighbor = h.drive, "z-neighbor"
    if malformed is None:
        # The C decoder need not use Python's recursion limit. Check the actual failure below.
        raw = 'Reply: {"objections":' + "[" * 1_000_000
        with pytest.raises(RecursionError):
            json.JSONDecoder().raw_decode(raw, raw.index("{"))
    else:
        if "prose" not in malformed:
            malformed = {**malformed, "objections": [*(malformed.get("objections") or []), {"id": "valid", "text": "Keep this."}]}
        raw = "Reply: " + json.dumps(malformed, ensure_ascii=True)  # valid wire bytes, invalid decoded text
    council.transport.replies["m/a"] = raw
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
    # A later task has a real recorded answer to collect, not just a pending selector to examine.
    raw_neighbor = late._reply("A reply from the later task.")
    transport = late._Council({"m/a": raw_neighbor})
    h.state["slots"] = h.state["slots"][:1]
    with monkeypatch.context() as ready:
        ready.setattr("ouroboros.tools.plan_review_runtime.LLMClient", transport)
        lost = late._lose_settlement_callbacks(ready)
        late._write(h.make_ctx(task_id=neighbor), ask=["s1"])
        write_task_result(root, neighbor, "completed", chat_id=1, result="The later author ended.")
        transport.release()
        late._until(lambda: len(lost) == 1 and not any(worker.is_alive() for worker in transport.workers))
    [(neighbor_ask, pending)] = plan_record.pending_participants(plan_record.load_plan_record(root, neighbor))
    assert pending["operation_id"] == lost[0].operation_id
    _forbid_plan_redispatch(monkeypatch)
    task_store.patch_document(root, task, lambda row: {**row, "result": "examine the retained replies"})
    assert maintenance.run_job(root, job) == {"state": "done", "items": 4}
    with store.open_store(root, write=False) as txn:
        assert txn.set_rows(plan_collection_job.CHANGED) == {}, "the next task is examined too"
    assert _flags(root, neighbor)[1] == 0
    [neighbor_reply] = plan_record.load_plan_record(root, neighbor)["asks"][0]["participants"]
    assert (neighbor_reply["status"], neighbor_reply["operation_id"]) == ("answered", pending["operation_id"])
    source = neighbor_reply["reply_ref"]
    assert read_actor_source_bytes(root, source["task_id"], source["ref"]) == raw_neighbor.encode("utf-8")
    s1 = late._participant(council.h, "s1")
    bad_object = malformed is None or "prose" in malformed
    assert s1["status"] == "answered" and s1["reply_ref"]["status"] == "retained"
    if bad_object:  # a broken object: its words are read, and nothing is taken from it
        assert s1["reply"]["objections"] == s1["reply"]["withdrawn"] == []
        assert [item["key"] for item in s1["reply"]["ignored"]] == ["objections", "withdrawn"]
    else:
        assert s1["reply"]["objections"] == [{"id": "valid", "text": "Keep this."}]
        assert len(s1["reply"]["ignored"]) == 1 and "not valid Unicode text" in s1["reply"]["ignored"][0]["reason"]
    assert read_actor_source_bytes(root, s1["reply_ref"]["task_id"], s1["reply_ref"]["ref"]) == raw.encode("utf-8")
    assert [late._participant(council.h, seat)["status"] for seat in ("s2", "s3")] == ["answered", "answered"]
    marks = late._plan_marks(root)
    assert sorted((mark["review"]["task_id"], mark["review"]["subject"]["seat_id"]) for mark in marks) == [
        (task, "s1"), (task, "s2"), (task, "s3"), (neighbor, "s1")]
    [neighbor_mark] = [mark for mark in marks if mark["review"]["task_id"] == neighbor]
    assert neighbor_mark["review"]["subject"]["record_id"] == neighbor_ask["record_id"]
    assert neighbor_mark["target_ref"] == {**source["ref"], "task_id": source["task_id"]}
    [mark] = [mark for mark in marks if mark["review"]["task_id"] == task and mark["review"]["subject"]["seat_id"] == "s1"]
    assert ("not taken: objections (the reply object is broken" if bad_object else "objection valid: Keep this.") in mark["text"]
    assert mark["target_ref"] == {**s1["reply_ref"]["ref"], "task_id": s1["reply_ref"]["task_id"]}
    measured_rest(root, job)
    assert late._plan_marks(root) == marks
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"] and transport.calls == ["m/a"]


@pytest.mark.parametrize(("door", "fault"), [
    ("after-end", "sqlite-busy"),
    ("after-end", "container-lock"),
    ("after-end", "plan-write-busy"),
    ("released-hook", "sqlite-busy"),
    ("after-end", "disk-full"),
])
def test_a_contended_reply_write_keeps_the_seat_owed_and_marks_it_once(council, monkeypatch, door, fault):
    import time

    from ouroboros import maintenance, maintenance_jobs, plan_collection_job, task_source_store
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.review_ledger import load_record
    from tests.test_child_duty_rest import measured_rest

    root, task, job = council.h.drive, late.PLAN_TASK, plan_collection_job.JOB
    late._end(council.h)
    late._until(lambda: maintenance.run_job(root, job) is None)
    if door == "after-end":
        _retain_late_replies_without_wake(council, monkeypatch, ("m/a", "m/b", "m/c"))
        task_store.patch_document(root, task, lambda row: {**row, "result": "examine the retained replies"})
    _forbid_plan_redispatch(monkeypatch)
    prior, put, faults = late._participant(council.h, "s1"), task_source_store.put_source, []
    write_task = store.Txn.store_task

    def busy_plan_write(txn, document, **kwargs):
        if document.get("task_id") == task:
            ask = document[plan_record.PLAN_RECORD_KEY]["asks"][0]
            seat = next(row for row in ask["participants"] if row["seat_id"] == "s1")
            if seat["status"] == "answered":
                faults.append((ask["record_id"], seat["reply_ref"]))
                # The reply and its late mark were prepared in this transaction; neither has committed.
                assert any((row.get("record") or {}).get("subject", {}).get("seat_id") == "s1"
                           for row in txn.set_rows(late_review_marks.OWED_SET).values())
                busy = sqlite3.OperationalError("database is locked")
                busy.sqlite_errorcode = 5  # SQLITE_BUSY on Python 3.10 too
                raise busy  # open_store types the write failure; the ordinary Plan writer wraps it
        return write_task(txn, document, **kwargs)

    def put_source(root_, task_id, rel_path, data, **kwargs):
        if "-s1-response" not in str(kwargs.get("source_id") or ""):
            return put(root_, task_id, rel_path, data, **kwargs)
        faults.append(kwargs["source_id"])
        if fault == "sqlite-busy":
            busy = sqlite3.OperationalError("database is locked")
            busy.sqlite_errorcode = 5  # SQLITE_BUSY; the real container writer re-raises it as EIO from this cause
            raise busy
        raise (task_source_store.ContainerLockBusy(errno.EAGAIN, "container unavailable") if fault == "container-lock"
               else OSError(errno.ENOSPC, "no space left on device"))

    def marked_seats():
        return sorted(mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root))

    with monkeypatch.context() as writes:
        if fault == "plan-write-busy":
            writes.setattr(store.Txn, "store_task", busy_plan_write)
        else:
            writes.setattr(task_source_store, "put_source", put_source)
        if door == "released-hook":  # each seat's own custody hook, and its siblings' absorption, meet the busy store
            # This case faults the reply container, not first activation of Chronicle. On a cold journal
            # a concurrent healthy publisher can leave a durable duty on import_pending, with no mark yet.
            assert ChronicleStore(root).ensure_activated()["kind"] == "activation"
            published, publish_mark = [], late_review_marks.publish_late_review

            def observe_publication(root_, record):
                result = publish_mark(root_, record)
                published.append((record["publication_id"], result))
                return result

            writes.setattr(late_review_marks, "publish_late_review", observe_publication)
            council.transport.release()
            deadline = time.monotonic() + 20.0
            for worker in council.transport.workers:
                worker.join(max(0.0, deadline - time.monotonic()))
            assert not (live := [worker.name for worker in council.transport.workers if worker.is_alive()]), (
                live, faults, published)
            states = {p["seat_id"]: p["status"] for p in late.plan_record_now(council.h)["asks"][0]["participants"]}
            marks = marked_seats()
            assert faults and states == {"s1": "pending", "s2": "answered", "s3": "answered"} and marks == ["s2", "s3"], (
                faults, states, marks, published, late._owed_rows(root))
        first = maintenance.run_job(root, job)
        if fault == "disk-full":
            assert first == {"state": "failed", "items": 2} and len(faults) == 1
            assert maintenance_jobs.job(root, job)["error"] == "PlanReplySourceUnavailable"
            assert _flags(root, task)[1] == 1 and late._participant(council.h, "s1") == prior
            if job in maintenance.due(root, lane="ordinary"):  # consume the healthy siblings' newer task write, if queued
                assert maintenance.run_job(root, job) == {"state": "failed", "items": 0}
            measured_rest(root, job)
    s1 = late._participant(council.h, "s1")
    if fault == "disk-full":
        task_store.patch_document(root, task, lambda row: {**row, "result": "the source can be copied now"})
    else:
        assert first == {"state": "pending", "items": 0 if door == "released-hook" else 2}
        assert "error" not in maintenance_jobs.job(root, job) and _flags(root, task)[1] == 1
    assert s1["status"] == "pending" and not (s1.get("reply") or s1.get("reply_ref") or s1.get("answered_at"))
    assert s1["operation_id"] == prior["operation_id"] and (door == "released-hook" or s1 == prior)
    if fault == "plan-write-busy":
        [(record_id, source)] = faults
        ledger_seat = next(row for row in load_record(root, record_id)["rows"] if row["seat_id"] == "s1")
        assert (ledger_seat["status"], ledger_seat["operation_id"]) == ("responded", prior["operation_id"])
        assert [ref for ref in ledger_seat["source_refs"] if ref["role"] == "response"] == [source]
        with store.open_store(root, write=False) as txn:
            assert task in txn.set_rows(plan_collection_job.CHANGED)
            assert not any((row.get("record") or {}).get("publication_id") == "plan-late:a1:s1"
                           for row in txn.set_rows(late_review_marks.OWED_SET).values()), "the Plan write rolled back its mark"
    else:
        assert set(faults) == {faults[0]} and (door == "released-hook" or fault == "disk-full" or len(faults) == 1)
    assert marked_seats() == ["s2", "s3"]
    # The store is free again: the ordinary pass reads the same retained reply at $0 and marks it once.
    assert job in maintenance.due(root, lane="ordinary")
    assert maintenance.run_job(root, job) == {"state": "done", "items": 1}
    s1 = late._participant(council.h, "s1")
    assert s1["status"] == "answered" and s1["reply"]["prose"] == "The rollback path is missing."
    retained = read_actor_source_bytes(root, s1["reply_ref"]["task_id"], s1["reply_ref"]["ref"])
    assert retained.decode("utf-8") == council.transport.replies["m/a"]
    if fault == "plan-write-busy":
        assert s1["reply_ref"] == source  # recover the original ledger evidence, not a new dispatch
    assert marked_seats() == ["s1", "s2", "s3"]
    measured_rest(root, job)
    assert sorted(council.transport.calls) == ["m/a", "m/b", "m/c"]


def test_a_sanitized_task_name_reads_its_own_error_past_a_missing_response(tmp_path):
    from ouroboros.observability import persist_call
    from ouroboros.review_seat_outcome import read_review_producer_receipt

    task = "report_"  # its calls live under calls/report, beside the calls of a task named "report"
    assert read_review_producer_receipt(tmp_path, task, "op") is None
    persist_call(tmp_path, task_id=task, call_id="op_error", call_type="llm_error",
                 payload={"error": "provider refused"}, keep_raw=True)
    suffix, (manifest, payload, _refs) = read_review_producer_receipt(tmp_path, task, "op")
    assert (suffix, manifest["task_id"], payload["error"]) == ("error", task, "provider refused")
    persist_call(tmp_path, task_id="report", call_id="op_response", call_type="llm_response",
                 payload={"message": {"content": "the neighbor's reply"}}, keep_raw=True)
    with pytest.raises(ValueError, match="identity mismatch"):  # the neighbor's response is never this task's
        read_review_producer_receipt(tmp_path, task, "op")


def _first_ask_seat(document, task_id, seat_id):
    """The seat of the first ask in a task document about to be stored, or None for any other document."""
    record = document.get(plan_record.PLAN_RECORD_KEY) if document.get("task_id") == task_id else None
    asks = record.get("asks") if isinstance(record, dict) else None
    if not asks:
        return None
    return next((seat for seat in asks[0].get("participants") or [] if seat.get("seat_id") == seat_id), None)


@pytest.mark.parametrize("door", ["plan_task", "after-end"])
@pytest.mark.parametrize("busy_at", ["plan-write", "reply-source", "plan-read"])
def test_a_reply_returned_at_the_barrier_stays_collectable_past_two_busy_writes(harness, monkeypatch, busy_at, door):
    """#3794: an API seat's reply is back at the dispatch barrier, its producer's outcome saved, and then the store is
    busy twice: for the seat's settlement (its Plan link, or the ledger's first copy of the reply) and for the pending
    echo. The ask row named the operation before the send, so the next $0 read collects that same reply once."""
    from ouroboros import maintenance, plan_collection_job, review_wave, task_source_store
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.observability import read_call_payload
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK
    from ouroboros.review_ledger import load_record
    from ouroboros.tools import plan_ask
    from tests.test_child_duty_rest import measured_rest

    root, task, job = harness.drive, late.PLAN_TASK, plan_collection_job.JOB
    late.shared.projects(root)  # a proven room for a reply that settles after its author ended
    objection = "Add the rollback step: https://example.test/login?token=example"
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    replies = {"m/a": late._reply("The rollback path is missing.", objections=[("o1", objection)]),
               "m/b": late._reply("Looks sound to me."), "m/c": late.CLEAN}
    transport = late._Council(replies)
    transport.release()  # every seat answers at once; the barrier below waits until each producer has saved it
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", transport)
    barrier, armed, faults, released = [], [], [], []
    write_task, put, read = store.Txn.store_task, task_source_store.put_source, plan_record.read_document
    settle, release_roster = plan_ask.settle_released_reply, review_wave.ReviewWave.release_roster

    def answered_before_the_barrier(request, slots, slot_entries, returned_ids, slot_deadlines, clock):
        answered = all(entry.event.wait(20) for entry in slot_entries.values())
        ids = release_roster(request, slots, slot_entries, returned_ids, slot_deadlines, clock)
        barrier.append((len(slot_entries), answered, sorted(ids)))
        armed.append(True)  # the store is busy for what the barrier's rows write next
        return ids

    def busy():
        error = sqlite3.OperationalError("database is locked")
        error.sqlite_errorcode = 5  # SQLITE_BUSY on Python 3.10 too
        return error

    def store_task(txn, document, **kwargs):
        seat = _first_ask_seat(document, task, "s1") if armed else None
        if seat is not None and seat["status"] == "answered":
            faults.append(("answer", seat["reply_ref"]))
            raise busy()
        if seat is not None and seat["status"] == "pending" and seat.get("recovery_binding"):
            faults.append(("echo", seat["operation_id"]))  # the barrier's pending observation of the same seat
            raise busy()
        return write_task(txn, document, **kwargs)

    def read_document(root_, task_id, *args, **kwargs):
        if armed and busy_at == "plan-read" and task_id == task and not faults:
            faults.append(("read", task_id))
            raise store.StoreBusy("the first post-barrier Plan read is busy", reason="contention")
        return read(root_, task_id, *args, **kwargs)

    def put_source(root_, task_id, rel_path, data, **kwargs):
        if busy_at == "reply-source" and data == replies["m/a"].encode():
            faults.append(("source", kwargs["source_id"]))
            raise busy()  # the real container writer re-raises it as EIO from this cause
        return put(root_, task_id, rel_path, data, **kwargs)

    with monkeypatch.context() as writes:
        writes.setattr(review_wave.ReviewWave, "release_roster", staticmethod(answered_before_the_barrier))
        writes.setattr(store.Txn, "store_task", store_task)
        writes.setattr(plan_record, "read_document", read_document)
        writes.setattr(task_source_store, "put_source", put_source)
        writes.setattr(plan_ask, "settle_released_reply",
                       lambda *a, **kw: released.append(kw.get("actor")) or settle(*a, **kw))
        ask_text, _ = late._write(harness.make_ctx(), ask="council")
        late._until(lambda: len(transport.workers) == 3 and not any(worker.is_alive() for worker in transport.workers))
    s1 = late._participant(harness, "s1")
    op = s1["operation_id"]
    assert barrier == [(3, True, [])] and released == []  # every seat returned to the barrier; none was released
    assert faults[0][0] == {"plan-write": "answer", "reply-source": "source", "plan-read": "read"}[busy_at]
    assert faults[-1] == ("echo", op) and op.startswith("review_plan_review_s1_")  # it ran under the reserved address
    with _ACTIVE_LOCK:  # its worker published and ended: each door below reads the saved outcome, not a live attempt
        assert not [entry for entry in _ACTIVE.values() if entry.operation_id == op]
    # Neither write landed: the ask row keeps the address it named before the send, which claims no start.
    assert (s1["status"], s1["operation_state"]) == ("pending", "pending_dispatch") and plan_record.awaits_dispatch(s1)
    assert not (s1.get("unresolved") or s1.get("recovery_binding") or s1.get("reply") or s1.get("reply_ref"))
    assert [late._participant(harness, seat)["status"] for seat in ("s2", "s3")] == ["answered", "answered"]
    assert any("a busy store prevented settling s1" in line for line in harness.progress)
    assert any("s1's dispatch progress could not be recorded" in line for line in harness.progress)
    assert "Returned; Plan settlement deferred: s1" in ask_text and "collect the saved outcome at $0" in ask_text
    assert "Awaiting dispatch confirmation: s1" not in ask_text and "Started, reply not collected yet: s1" not in ask_text
    manifest, payload, _ = read_call_payload(root, task_id=task, call_id=f"{op}_response")
    assert manifest["producer_complete"]
    retained_projection = payload["message"]["content"]
    assert {"path": "$.message.content", "rule": "secret_query_parameter"} in manifest["redaction"]["rules"]
    assert "token=***REDACTED***" in retained_projection and "token=example" not in retained_projection
    # The masked wire copy is not the answer; the collector below reads the original.
    assert plan_record.parse_reply(retained_projection)[0] != plan_record.parse_reply(replies["m/a"])[0]
    assert manifest.get("plan_original", {}).keys() == {"sha256", "size", "chars"}
    record_id = late.plan_record_now(harness)["asks"][0]["record_id"]

    def ledger_seat():
        seat = next(row for row in load_record(root, record_id)["rows"] if row["seat_id"] == "s1")
        responses = [ref for ref in seat["source_refs"] if ref["role"] == "response"]
        return seat["status"], seat.get("operation_id"), responses

    _forbid_plan_redispatch(monkeypatch)
    if door == "plan_task":  # the author's next ordinary read, by a context that never saw the settlement
        ctx = harness.make_ctx()
        assert not getattr(ctx, "_review_settled_attempts", None)
        if busy_at == "plan-read":
            # The producer finished, but neither the ledger revision nor Plan linked it. A private source
            # mismatch is an explicit pending gap; the redacted wire bytes are not substitute advice.
            assert ledger_seat() == ("pending", None, [])

            def mismatched(root_, *, task_id, call_id):
                saved, body, refs = read_call_payload(root_, task_id=task_id, call_id=call_id)
                return ({**saved, "plan_original": {**saved["plan_original"], "sha256": "0" * 64}}, body, refs
                        ) if call_id == f"{op}_response" else (saved, body, refs)

            with monkeypatch.context() as mismatch:
                mismatch.setattr("ouroboros.observability.read_call_payload", mismatched)
                shown, _ = late._call(ctx)
            assert "returned — settlement deferred; plan_task() collects at $0" in shown
            assert late._participant(harness, "s1") == s1 and ledger_seat() == ("pending", None, [])
        text, _result = late._call(ctx)
        assert "Add the rollback step" in text and late._plan_marks(root) == []
    else:  # the author ended: the after-end pass collects it and keeps it in its room once
        late._end(harness)
        assert job in maintenance.due(root, lane="ordinary")
        assert maintenance.run_job(root, job) == {"state": "done", "items": 1}
        assert [mark["review"]["subject"]["seat_id"] for mark in late._plan_marks(root)] == ["s1"]
        measured_rest(root, job)
    s1 = late._participant(harness, "s1")
    assert (s1["status"], s1["operation_id"], s1["cost"]) == ("answered", op, 0.01)
    assert s1["reply"]["prose"] == "The rollback path is missing."
    assert s1["reply"]["objections"] == [{"id": "o1", "text": objection}]
    retained = read_actor_source_bytes(root, s1["reply_ref"]["task_id"], s1["reply_ref"]["ref"])
    assert retained.decode("utf-8") == replies["m/a"]
    assert ledger_seat() == ("responded", op, [s1["reply_ref"]])
    assert [kind for kind, _ in faults] == {"plan-write": ["answer", "echo"], "reply-source": ["source", "answer", "echo"],
                                            "plan-read": ["read", "echo"]}[busy_at]
    if busy_at != "plan-read":
        assert s1["reply_ref"] == faults[-2][1]  # the producer's original copy, not a second one
    if busy_at == "reply-source":
        from ouroboros.evidence_packs import handle_info

        assert handle_info(root, task, s1["reply_ref"]["ref"]["path"])["loose"] is True
    assert sorted(transport.calls) == ["m/a", "m/b", "m/c"]  # nothing was sent twice


def test_a_stale_wave_read_cannot_overwrite_the_same_seats_accepted_masked_reply(council, monkeypatch):
    from ouroboros import maintenance, plan_collection_job, review_ledger
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.plan_intention_ledger import settle_ledger_seat
    from ouroboros.tools import plan_ask

    h, task, transport = council.h, late.PLAN_TASK, council.transport
    monkeypatch.delenv("OUROBOROS_OBSERVABILITY_KEEP_RAW", raising=False)
    url = "https://example.test/login?token=example"
    transport.replies.update({"m/a": late._reply("Seat A", objections=[("a", url)]),
                              "m/b": late._reply("Seat B", objections=[("b", url)])})
    late._end(h)
    with monkeypatch.context() as crash:
        lost = late._lose_settlement_callbacks(crash)
        transport.release("m/a")
        late._until(lambda: len(lost) == 1 and sum(w.is_alive() for w in transport.workers) == 2)

    root = h.drive
    ask = late.plan_record_now(h)["asks"][0]
    read_original = plan_ask.producer_answer
    snapshots, accepted = [], []

    def let_seat_b_win(root_, task_, record_id, seat, op, row):
        source = read_original(root_, task_, record_id, seat, op, row)
        if not snapshots:
            assert seat == "s1" and late._participant(h, "s2")["status"] == "pending"
            snapshots.append(source)
            transport.release("m/b")
            late._until(lambda: sum(w.is_alive() for w in transport.workers) == 1)
            accepted.append(late._participant(h, "s2"))
        return source  # the second seat's worker is already gone when this older snapshot returns

    _forbid_plan_redispatch(monkeypatch)
    with monkeypatch.context() as older:
        older.setattr(plan_ask, "producer_answer", let_seat_b_win)
        assert maintenance.run_job(root, plan_collection_job.JOB) is not None
    [winner] = accepted
    assert winner["status"] == "answered" and winner["reply"]["objections"] == [{"id": "b", "text": url}]
    assert late._participant(h, "s2") == winner  # a stale parse failure must never retract the accepted reply
    source = winner["reply_ref"]
    assert read_actor_source_bytes(root, source["task_id"], source["ref"]) == transport.replies["m/b"].encode()

    # Independently exercise both writer locks with the poorer observation that had already crossed the read boundary.
    stale = {"status": "unparseable", "operation_id": winner["operation_id"], "parse_error": "a masked serialization"}
    before = review_ledger.load_record(root, ask["record_id"])
    settle_ledger_seat(root, task, ask["record_id"], "s2", stale)
    plan_record.update_participant(root, task, ask_id=ask["ask_id"], seat_id="s2", facts=stale, retry_key=ask["retry_key"])
    assert review_ledger.load_record(root, ask["record_id"]) == before
    assert late._participant(h, "s2") == winner
    [mark] = [m for m in late._plan_marks(root) if m["review"]["subject"]["seat_id"] == "s2"]
    assert mark["target_ref"] == {**source["ref"], "task_id": source["task_id"]}
    assert transport.calls.count("m/b") == 1


@pytest.mark.parametrize("fast_outcome", ["answered", "unknown"])
def test_the_last_released_seat_delivers_one_frame_with_the_fast_seats_outcome(harness, monkeypatch, fast_outcome):
    from ouroboros import review_wave
    from ouroboros.usage_accounting import PhysicalAttemptCapture
    from tests.test_plan_review_event_route import _mailbox_entries

    root, task = harness.drive, late.PLAN_TASK
    harness.state["slots"] = harness.state["slots"][:2]
    replies = {"m/a": late._reply("Fast seat", objections=[("fast", "Keep rollback.")]),
               "m/b": late._reply("Released seat", objections=[("slow", "Check the backup.")])}
    class Transport(late._Council):
        def chat(self, *, model, **kwargs):
            reply = super().chat(model=model, **kwargs)
            if model == "m/a" and fast_outcome == "unknown":
                error = RuntimeError("socket reset after the request left")
                error.physical_attempt_capture = PhysicalAttemptCapture(attempt_id="one", model=model, provider="test",
                                                                        state="dispatched", candidate_measurement_kind="opaque")
                raise error
            return reply

    transport = Transport(replies)
    transport.release("m/a")  # the other seat really is still in flight at the barrier
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", transport)
    release, write = review_wave.ReviewWave.release_roster, store.Txn.store_task
    refused = []

    def mixed_barrier(request, slots, entries, returned, deadlines, clock):
        assert entries["s1"].event.wait(20)
        released = release(request, slots, entries, returned, deadlines, clock)
        assert released == {"s2"}
        return released

    def busy_fast_reply(txn, document, **kwargs):
        seat = _first_ask_seat(document, task, "s1")
        if seat and seat["status"] == "answered" and not refused:
            refused.append(seat["operation_id"])
            raise store.StoreBusy("the fast seat's Plan write was busy", reason="contention")
        return write(txn, document, **kwargs)

    try:
        with monkeypatch.context() as fault:
            fault.setattr(review_wave.ReviewWave, "release_roster", staticmethod(mixed_barrier))
            fault.setattr(store.Txn, "store_task", busy_fast_reply)
            late._write(harness.make_ctx(), ask="council")
        fast = late._participant(harness, "s1")
        assert fast["status"] == "pending"
        if fast_outcome == "answered":
            assert [fast["operation_id"]] == refused
        else:
            assert fast["unresolved"] and fast["failure_code"] == "provider_outcome_unknown" and fast["cost"] is None
        slow = late._participant(harness, "s2")
        assert slow["status"] == "pending"
    finally:
        transport.release()
    late._until(lambda: len(transport.workers) == 2 and not any(worker.is_alive() for worker in transport.workers))
    _forbid_plan_redispatch(monkeypatch)
    [frame] = [entry for entry in _mailbox_entries(root, task)
               if str(entry.get("msg_id") or "").startswith(f"plan-complete:{task}:")]
    assert "still owed" not in frame["text"] and "failed" not in frame["text"]
    [ask] = late.plan_record_now(harness)["asks"]
    assert frame["msg_id"] == f"plan-complete:{task}:{ask['ask_id']}:{ask['record_id']}"
    first, second = ask["participants"]
    assert first["operation_id"] == fast["operation_id"] and second["operation_id"] == slow["operation_id"]
    assert second["reply"]["prose"] == "Released seat" and second["reply"]["objections"][0]["id"] == "slow"
    if fast_outcome == "answered":
        assert "2 answered" in frame["text"] and first["reply"]["objections"][0]["id"] == "fast"
    else:
        assert "1 answered, 1 unresolved (s1: outcome unknown" in frame["text"] and "a new ask may pay twice" in frame["text"]
        assert first["unresolved"] and first["status"] == "pending" and not first.get("reply")
    late._call(harness.make_ctx())
    assert len([entry for entry in _mailbox_entries(root, task) if entry.get("msg_id") == frame["msg_id"]]) == 1
    assert sorted(transport.calls) == ["m/a", "m/b"]


def test_overlapping_plan_asks_keep_their_reserved_api_operation_through_recovery(harness, monkeypatch):
    """A timed-out caller leaves its worker alive; a later ask on the same context must not change its seat's address."""
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event, current_thread

    from ouroboros import review_substrate, review_wave
    from ouroboros.loop_tool_execution import abandoned_on_timeout
    from ouroboros.observability import read_call_payload
    from ouroboros.review_ledger import load_record

    root, task, ctx = harness.drive, late.PLAN_TASK, harness.make_ctx()
    messages = ("First reply after the timeout", "Second reply from the new ask")
    costs = (0.01, 0.02)
    entered, proceed = ({name: Event() for name in ("a1", "a2")} for _ in range(2))
    calls, workers, observed, faults, asked = [], [], {}, [], {}
    run = review_substrate.run_review_request
    release_roster, store_task = review_wave.ReviewWave.release_roster, store.Txn.store_task

    def held_before_custody(request, **kwargs):
        ask = request.reconciliation_identity["plan_ask_id"]
        asked[ask] = kwargs["usage_ctx"]
        entered[ask].set()
        assert proceed[ask].wait(20)
        return run(request, **kwargs)

    class Transport:
        def chat(self, **kwargs):
            index = len(calls)
            calls.append(kwargs["model"])
            workers.append(current_thread())
            return ({"content": late._reply(messages[index])},
                    {"cost": costs[index], "prompt_tokens": 10, "completion_tokens": 5, "resolved_model": kwargs["model"]})

    def answered_before_barrier(request, slots, entries, returned, deadlines, clock):
        [entry] = entries.values()
        assert entry.event.wait(20)
        observed[request.retry_key] = entry.operation_id
        return release_roster(request, slots, entries, returned, deadlines, clock)

    def busy_after_reply(txn, document, **kwargs):
        asks = (document.get(plan_record.PLAN_RECORD_KEY) or {}).get("asks", [])
        for ask in asks if document.get("task_id") == task else []:
            [seat] = ask["participants"]
            if ask["retry_key"] in observed and seat.get("recovery_binding"):
                faults.append((ask["ask_id"], seat["status"]))
                error = sqlite3.OperationalError("database is locked")
                error.sqlite_errorcode = 5
                raise error
        return store_task(txn, document, **kwargs)

    late._write(ctx)
    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", Transport)
    with monkeypatch.context() as faults_only:
        faults_only.setattr(review_substrate, "run_review_request", held_before_custody)
        faults_only.setattr(review_wave.ReviewWave, "release_roster", staticmethod(answered_before_barrier))
        faults_only.setattr(store.Txn, "store_task", busy_after_reply)
        with ThreadPoolExecutor(max_workers=1) as next_ask:
            first = None
            try:
                with abandoned_on_timeout(120) as submit:
                    first = submit(lambda: late._call(ctx, ask=["s1"]))
                    assert entered["a1"].wait(20)
                    with pytest.raises(TimeoutError):
                        first.result(timeout=0)  # deterministically end the caller's wait, not the executor's work
                assert first.running()
                second = next_ask.submit(late._call, ctx, ask=["s1"])
                assert entered["a2"].wait(20)
                # Each ask has a task context of its own over the author's one set of review tables.
                assert len({id(c) for c in (ctx, asked["a1"], asked["a2"])}) == 3
                assert len({id(c.task_metadata) for c in (ctx, asked["a1"], asked["a2"])}) == 3
                for c in asked.values():
                    assert c.task_id == ctx.task_id == task and c.event_queue is ctx.event_queue
                    assert c._task_reviews is ctx._task_reviews and c.messages is None
                late._call(harness.make_ctx())  # a reserved address alone proves no send, loss, refusal or cost
                asks = late.plan_record_now(harness)["asks"]
                expected = {a["retry_key"]: a["participants"][0]["operation_id"] for a in asks}
                assert len(expected) == len(set(expected.values())) == 2 and not calls
                for ask in asks:
                    [seat] = ask["participants"]
                    assert plan_record.awaits_dispatch(seat) and seat["operation_state"] == "pending_dispatch"
                    assert seat.get("cost") is None and not seat.get("recovery_binding")
                proceed["a1"].set()  # A enters real custody while B still holds its own request open
                assert first.result(timeout=20)[1].status == "ok"
                proceed["a2"].set()
                assert second.result(timeout=20)[1].status == "ok"
            finally:
                for gate in proceed.values():
                    gate.set()
                if first is not None:
                    first.result(timeout=20)
        for worker in workers:
            worker.join(20)
            assert not worker.is_alive()

    assert observed == expected  # v11 uses B's reserved ID for A; then clearing the shared table leaves B unbound
    assert faults == [(ask, status) for ask in ("a1", "a2") for status in ("answered", "pending")]
    assert calls == ["m/a", "m/a"]
    for ask, message in zip(late.plan_record_now(harness)["asks"], messages):
        [seat] = ask["participants"]
        operation = expected[ask["retry_key"]]
        assert seat["operation_id"] == operation and plan_record.awaits_dispatch(seat)
        manifest, response, _ = read_call_payload(root, task_id=task, call_id=f"{operation}_response")
        assert manifest["producer_complete"] and response["message"]["content"] == late._reply(message)

    _forbid_plan_redispatch(monkeypatch)
    late._call(harness.make_ctx())  # the real reader starts without the original producers' in-process cache
    for ask, message, cost in zip(late.plan_record_now(harness)["asks"], messages, costs):
        [seat] = ask["participants"]
        operation = expected[ask["retry_key"]]
        [ledger_seat] = load_record(root, ask["record_id"])["rows"]
        assert (seat["status"], seat["operation_id"], seat["reply"]["prose"], seat["cost"]) == ("answered", operation, message, cost)
        assert (ledger_seat["status"], ledger_seat["operation_id"], ledger_seat["usd"]) == ("responded", operation, cost)
    assert calls == ["m/a", "m/a"]


@pytest.mark.parametrize("state", ["alive", "unknown", "local", "dead"])
@pytest.mark.parametrize("saved", ["nothing", "prompt"])
@pytest.mark.parametrize("seat_kind", ["reserved", "released"])
def test_a_reserved_plan_address_is_neither_a_send_nor_a_loss_while_its_dispatcher_may_live(tmp_path, monkeypatch,
                                                                                              seat_kind, saved, state):
    """#3794: an API seat's address written before its send, with no outcome behind it, waits for the ask's dispatcher:
    held (pending, owing nothing) while it may live, an unknown outcome once it is proven dead. A seat the barrier
    released keeps its own reading: its loss stands without asking the dispatcher."""
    from ouroboros import review_operation
    from ouroboros.review_dispatch import review_operation_binding
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.review_seat_outcome import ensure_producer_prompt
    from ouroboros.tools.plan_ask import reply_facts_from_row
    from ouroboros.tools.plan_review_runtime import collect_plan_participant

    task, operation = "task-1", "review_plan_review_seat_" + "0" * 32
    controller = {"pid": 7, "session": "the-dispatcher"}
    seat = _pending(operation_id=operation, operation_state="pending_dispatch",
                    **({"late_result_pending": True} if seat_kind == "released" else {}))
    ask = {"ask_id": "a1", "retry_key": "rk", "dispatch_controller": controller, "participants": [seat]}
    if saved == "prompt":  # its assignment is durable; no producer outcome is
        identity = {"root_task_id": task, "subject_hash": "subject", "review_contract": "plan-v1", "roster_hash": "roster"}
        request = ReviewRequest(surface="plan_review", task_id=task, goal="review", retry_key="rk",
                                reconciliation_identity=identity)
        slot = ReviewSlot("seat", "m/x")
        binding = review_operation_binding(request, slot, operation)
        ensure_producer_prompt(tmp_path, request, slot, ReviewActorRecord(
            "seat", "m/x", "pending", operation_id=operation, recovery_binding=binding))
    probes = []
    monkeypatch.setattr(review_operation, "controller_state", lambda identity: probes.append(identity) or state)
    row, _ = collect_plan_participant(tmp_path, task, ask, seat, usage_ctx=None)
    if seat_kind == "reserved" and state != "dead":
        assert row is None and probes == [controller]  # the seat stays pending, awaiting its dispatch
        return
    assert probes == ([controller] if seat_kind == "reserved" else [])
    facts = reply_facts_from_row(row)
    assert (row["operation_id"], row["operation_state"]) == (operation, "custody_lost")
    assert (facts["status"], facts["unresolved"]) == ("pending", True)  # unknown: neither answered nor not sent


def test_a_reserved_seat_with_a_producer_receipt_warns_of_unknown_charge_even_with_live_dispatcher(harness, monkeypatch):
    from threading import current_thread

    from ouroboros import review_operation, review_wave
    from ouroboros.observability import read_call_payload
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    root, task = harness.drive, late.PLAN_TASK
    sends, skipped = [], []
    release, write = review_wave.ReviewWave.release_roster, store.Txn.store_task

    class Transport:
        def chat(self, *, model, **kwargs):
            sends.append(current_thread())
            error = RuntimeError("socket reset after the request left")
            error.physical_attempt_capture = PhysicalAttemptCapture(attempt_id="one", model=model, provider="test",
                                                                    state="dispatched", candidate_measurement_kind="opaque")
            raise error

    def observed_before_barrier(request, slots, entries, returned, deadlines, clock):
        assert entries["s1"].event.wait(20)
        return release(request, slots, entries, returned, deadlines, clock)

    def busy_after_transport(txn, document, **kwargs):
        seat = _first_ask_seat(document, task, "s1")
        if seat and seat.get("unresolved"):
            skipped.append(seat["operation_id"])
            raise store.StoreBusy("the uncertain outcome could not be linked", reason="contention")
        return write(txn, document, **kwargs)

    monkeypatch.setattr("ouroboros.tools.plan_review_runtime.LLMClient", Transport)
    with monkeypatch.context() as fault:
        fault.setattr(review_wave.ReviewWave, "release_roster", staticmethod(observed_before_barrier))
        fault.setattr(store.Txn, "store_task", busy_after_transport)
        late._write(harness.make_ctx(), ask=["s1"])
    for worker in sends:
        worker.join(20)
        assert not worker.is_alive()
    seat = late._participant(harness, "s1")
    operation = seat["operation_id"]
    assert skipped == [operation] and plan_record.awaits_dispatch(seat)
    manifest, payload, _ = read_call_payload(root, task_id=task, call_id=f"{operation}_error")
    assert manifest["producer_complete"] and payload["producer_outcome"]["failure_code"] == "provider_outcome_unknown"
    monkeypatch.setattr(review_operation, "controller_state", lambda _identity: "alive")
    _forbid_plan_redispatch(monkeypatch)
    text, _ = late._call(harness.make_ctx())
    assert "a new ask to it may pay twice" in text
    seat = late._participant(harness, "s1")
    assert (seat["status"], seat["operation_id"], seat["failure_code"], seat["unresolved"]) == (
        "pending", operation, "provider_outcome_unknown", True)
    assert len(sends) == 1
