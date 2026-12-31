"""One request snapshot for live control/phase facts; card/question bodies belong to their reader."""
from contextlib import contextmanager
import pytest

from ouroboros import budget_pause, owner_pause, store, store_hot_facts as hot, task_store, work_stop
from ouroboros.gateway import state
from tests._budget_pause_exact_helpers import _install_queue
from tests.test_hot_facts import _old_task, _task
from tests.test_hot_facts_tree import _measure


def _seed(root, size):
    with store.open_store(root, write=True) as txn:
        _task(txn, "working")
        _task(txn, "finalizing", root_phase_checkpoint={"post_task_synthesis": "running"})
        _task(txn, "pausing", budget_pause={"state": "pausing", "task_attempt": 2})
        _task(txn, "queued")
        _task(txn, "paused", owner_pause={"state": "paused", "fence_id": "f", "finishing_reviews": ["review"]})
        _task(txn, "direct", owner_pause={"state": "requested", "fence_id": "d"},
              owner_wait={"state": "waiting", "reason": "owner_pause"})
        for index in range(size):
            _task(txn, f"foreign-{index:05}", status="completed", result="UNRELATED_BODY" * 100)


def _census(root, monkeypatch, availability=None):
    queue, _state, workers = _install_queue(root, monkeypatch)
    for tid in ("working", "finalizing", "pausing"):
        workers.RUNNING[tid] = {"task": {"id": tid, "root_task_id": tid}, "attempt": 2, "started_at": 1}
    workers.PENDING[:] = [{"id": "queued"}, {"id": "paused"}]
    queue.BUDGET_ROOT_FENCES["paused"] = {"cause": "owner_pause", "fence_id": "f", "status": "paused"}
    direct = [{"activity_id": "direct", "phase": "working", "kind": "direct_chat", "chat_id": 0}]
    # This contract measures D3/D4's typed facts. D5's card/question materializer
    # remains a separate reader, owned by WU5b; it must not hide control-body reads.
    monkeypatch.setattr(state, "_task_activity_facts", lambda *_: {})
    monkeypatch.setattr("ouroboros.project_admission.reserved_rooms", lambda _root: [])
    monkeypatch.setattr("ouroboros.post_task_checkpoint.post_task_model_waits", lambda _root: [])
    return lambda: state._chat_activities_snapshot_safe(
        root, direct_turns=direct, availability=availability if availability is not None else {"complete": True})


def test_census_uses_one_body_free_transaction_at_20_and_2000_rows(tmp_path, monkeypatch):
    roots = [tmp_path / "small", tmp_path / "large"]
    for root, size in zip(roots, (20, 2000)):
        _seed(root, size)
    real, measurements = store.open_store, []
    for root in roots:
        with monkeypatch.context() as patch:
            call = _census(root, patch)
            transactions = []
            active = []

            @contextmanager
            def opened(*args, **kwargs):
                from supervisor import queue
                assert not queue._queue_lock._is_owned(), "store read held the queue lock"
                transactions.append(kwargs["write"])
                with real(*args, **kwargs) as txn:
                    active.append(txn)
                    try:
                        yield txn
                    finally:
                        active.pop()

            def details(*_):
                assert not active, "display consumer held the store transaction"
                return {}

            patch.setattr(store, "open_store", opened)
            patch.setattr(state, "_task_activity_facts", details)
            patch.setattr(store.Txn, "body_text", lambda *_: pytest.fail("derived census read a body"))
            rows, cost = _measure(root, patch, lambda _: call())
            assert transactions == [False]
            phases = {row["activity_id"]: row["phase"] for row in rows}
            assert phases == {"working": "working", "finalizing": "finalizing", "pausing": "budget_pausing",
                              "queued": "queued", "paused": "budget_paused", "direct": "budget_paused"}
            assert next(row for row in rows if row["activity_id"] == "paused")["finishing_reviews"] is True
            measurements.append(cost)
    assert measurements[0] == measurements[1]
    assert measurements[0]["unrelated_bytes"] == 0


def test_snapshot_keeps_unknown_unknown_and_does_not_retry_each_member(tmp_path, monkeypatch):
    _seed(tmp_path, 0)
    availability = {"complete": True}
    call = _census(tmp_path, monkeypatch, availability)
    reads = []

    def unavailable(*args):
        reads.append(1)
        raise store.StoreBusy("injected read gap")

    with monkeypatch.context() as patch:
        patch.setattr(hot, "_read_rows", unavailable)
        rows = call()
    assert reads == [1]
    assert all(row["phase"] == "unknown" for row in rows)
    assert availability["complete"] is False
    availability["complete"] = True
    rows = call()
    assert availability["complete"] is True
    assert next(row for row in rows if row["activity_id"] == "working")["phase"] == "working"


@pytest.mark.parametrize("busy", [False, True], ids=["damaged-row", "failed-read"])
def test_parked_members_share_the_payers_hot_snapshot(tmp_path, monkeypatch, busy):
    """The controls were copied before the payer's read failed or its first row became invalid."""
    from ouroboros import usage_store
    from ouroboros.gateway.work_projection import works_snapshot

    payer = tmp_path / "payer"
    tasks = ("first", "second")
    for root in (tmp_path, payer):
        with store.open_store(root, write=True) as txn:
            for tid in tasks:
                _task(txn, tid, status="" if root == payer and tid == "first" else "scheduled", chat_id=1)
    usage_store.migrate_from_journal(payer)
    owners = [{"activity_id": tid, "chat_id": 1, "phase": "budget_paused", "pause_cause": "budget",
               "kind": "managed_task", "can_resume": True} for tid in tasks]
    raw = {tid: {"budget_drive_root": str(payer)} for tid in tasks}
    reads, read = [], hot._read_rows

    def capture(txn, ids):
        if txn.root == payer:
            reads.append(set(ids))
            if busy:
                raise store.StoreBusy("payer unavailable")
        return read(txn, ids)

    monkeypatch.setattr(hot, "_read_rows", capture)
    publication = {}
    body = works_snapshot(tmp_path, owners, raw, publication=publication)
    assert {work["work_id"] for work in body["works"]} == set(tasks)
    assert body["works_gaps"] == [{"reason": "resume_attempt_unavailable", "task_id": tid}
                                  for tid in (tasks if busy else tasks[:1])]
    assert str(payer) in publication["roots"]
    assert publication["reusable"] is (not busy)
    assert reads == [set(tasks)]


def test_request_snapshot_is_coherent_and_never_leaks_into_the_next_read(tmp_path):
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "root", budget_pause={"state": "pausing", "task_attempt": 1})
    with hot.snapshot([(tmp_path, "root")]):
        budget_pause.set_budget_pause(tmp_path, "root", {"state": "paused", "task_attempt": 1})
        assert budget_pause.budget_pause_row(tmp_path, "root")["state"] == "pausing"
    assert budget_pause.budget_pause_row(tmp_path, "root")["state"] == "paused"
    with pytest.raises(RuntimeError):
        with hot.snapshot([(tmp_path, "root")]):
            raise RuntimeError("consumer failed")
    budget_pause.set_budget_pause(tmp_path, "root", {"state": "resumed", "task_attempt": 1})
    assert budget_pause.budget_pause_row(tmp_path, "root")["state"] == "resumed"


@pytest.mark.parametrize("damaged_body", ["{}", "[]"])
def test_legacy_shape_error_is_unknown_until_the_authority_changes(tmp_path, monkeypatch, damaged_body):
    """Only the damaged row is unknown; its neighbours in the same store keep their phases."""
    _seed(tmp_path, 0)
    availability = {"complete": True}
    call = _census(tmp_path, monkeypatch, availability)
    with store.open_store(tmp_path, write=True) as txn:
        _old_task(txn, "working")
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='working'", (damaged_body,))
    phases = {"working": "working", "finalizing": "finalizing", "pausing": "budget_pausing",
              "queued": "queued", "paused": "budget_paused", "direct": "budget_paused"}
    rows = {row["activity_id"]: row for row in call()}
    assert {tid: row["phase"] for tid, row in rows.items()} == {**phases, "working": "unknown"}
    assert availability["complete"] is False and rows["working"]["can_resume"] is False
    availability["complete"] = True
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "working")
    assert {row["activity_id"]: row["phase"] for row in call()} == phases
    assert availability["complete"] is True


def test_phase_and_fence_publication_roll_back_with_the_body(tmp_path):
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "root", owner_pause={"state": "requested", "fence_id": "f"},
              owner_wait={"state": "waiting", "reason": "owner_pause"})
        before = txn.load("root")
        txn.conn.execute("CREATE TEMP TRIGGER reject_phase BEFORE INSERT ON tasks "
                         "BEGIN SELECT RAISE(ABORT,'injected phase failure'); END")
    change = lambda row: {**row, "root_phase_checkpoint": {"post_task_synthesis": "paused"},
                          "owner_wait": {"state": "retained", "reason": "sleep"}}
    with pytest.raises(store.StoreError, match="phase failure"):
        task_store.patch_document(tmp_path, "root", change)
    with pytest.raises(store.StoreError, match="phase failure"):
        owner_pause.set_fence_state(tmp_path, "root", fence_id="f", state="paused")
    with store.open_store(tmp_path, write=True) as txn:
        assert txn.load("root") == before
        assert txn.row("root", "post_task_synthesis", "owner_wait_state", "owner_pause_state") == ("", "waiting", "requested")
        txn.conn.execute("DROP TRIGGER reject_phase")
    task_store.patch_document(tmp_path, "root", change)
    owner_pause.set_fence_state(tmp_path, "root", fence_id="f", state="paused")
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.row("root", "post_task_synthesis", "owner_wait_state", "owner_wait_reason", "owner_pause_state") == (
            "paused", "retained", "sleep", "paused")


def test_phase_controls_preserve_attempt_and_warm_pause_predicates(tmp_path, monkeypatch):
    _seed(tmp_path, 0)
    with hot.snapshot([(tmp_path, "pausing"), (tmp_path, "direct")]):
        monkeypatch.setattr(store.Txn, "body_text", lambda *_: pytest.fail("control read a body"))
        assert work_stop.row_pausing(tmp_path, {"_attempt": 2}, "pausing") is True
        assert work_stop.row_pausing(tmp_path, {"_attempt": 1}, "pausing") is False
        assert state._direct_activity_pause_projection(tmp_path, {"activity_id": "direct", "phase": "working"}, {})["phase"] == "budget_paused"


def test_late_owner_registry_failure_preserves_queue_census(tmp_path, monkeypatch):
    _seed(tmp_path, 0)
    call = _census(tmp_path, monkeypatch)
    monkeypatch.setattr("ouroboros.post_task_checkpoint.post_task_model_waits",
                        lambda _root: (_ for _ in ()).throw(RuntimeError("registry unavailable")))
    assert len(call()) == 6


def test_display_memo_keeps_the_signature_of_the_body_it_actually_read(tmp_path, monkeypatch):
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "task", status="running")
    real, reads = task_store.read_document, []

    def racing_read(*args, **kwargs):
        reads.append(1)
        task_store.patch_document(tmp_path, "task", lambda row: {**row, "status": "completed"})
        return real(*args, **kwargs)

    monkeypatch.setattr(task_store, "read_document", racing_read)
    with hot.snapshot([(tmp_path, "task")]):
        assert state._task_activity_facts(tmp_path, "task")["display"]["status"] == "completed"
    with hot.snapshot([(tmp_path, "task")]):
        assert state._task_activity_facts(tmp_path, "task")["display"]["status"] == "completed"
    assert reads == [1], "a new body was cached under an older snapshot's signature"


def test_wake_run_title_uses_the_captured_attempt_and_the_record_that_named_it(tmp_path, monkeypatch):
    from ouroboros.consciousness_authority import CONSCIOUSNESS_INITIATOR, WAKE_CAUSE_OWN_CLOCK
    from ouroboros.task_results import write_task_result
    from supervisor.worker_chat_lane import name_wake_on_admission

    _install_queue(tmp_path, monkeypatch)
    metadata = {"initiator": CONSCIOUSNESS_INITIATOR, "wake_cause": WAKE_CAUSE_OWN_CLOCK}
    wake = {"id": "wake-title", "_is_direct_chat": True, "metadata": metadata,
            "_execution_owner": {"task_id": "wake-title", "task_attempt": 0}}
    ordinary = {"id": "named-neighbour", "_attempt": 1, "suggested_name": "Own time"}
    with store.open_store(tmp_path, write=True) as txn:
        _task(txn, "wake-title", task_attempt=0, metadata=metadata)
        _task(txn, "named-neighbour", task_attempt=1, title="Own time", suggested_name="Own time")

    def census(ordinal, *, running=False):
        queued = {**wake, "_attempt": ordinal}
        lane = {"activity_id": "wake-title", "kind": "direct_chat", "phase": "working",
                "chat_id": 1, "task_attempt": ordinal}
        copied = ([lane] if running else [], [ordinary] if running else [queued, ordinary], {},
                  [("wake-title", {**queued, "_queue_attempt": ordinal}, 1)] if running else [], [], [])
        rows = state._chat_activities_snapshot_safe(tmp_path, copied=copied, question_details=False)
        return {row["activity_id"]: row for row in rows}

    assert "run_title" not in census(1)["wake-title"], "a wake cause alone is not a title"
    frames = []
    name_wake_on_admission(tmp_path, wake, broadcast=frames.append)
    assert frames[0]["own_time_title"] is True
    stamped = {"text": "Own time", "task_attempt": 1, "own_time_title": True}
    assert census(1, running=True)["wake-title"]["run_title"] == stamped
    assert census(1)["wake-title"]["run_title"] == stamped  # same executor after parking: 0 -> wire 1
    for ordinal in (2, None):
        assert "run_title" not in census(ordinal)["wake-title"]

    write_task_result(tmp_path, "wake-title", "running", title="Own time")
    rows = census(1)
    assert rows["wake-title"]["run_title"] == {"text": "Own time", "task_attempt": 1}
    assert rows["named-neighbour"]["suggested_name"] == "Own time"
    assert "run_title" not in rows["named-neighbour"]


def test_historical_numeric_task_id_aligns_across_import_result_and_census_readers(tmp_path, monkeypatch):
    import json
    from ouroboros.consciousness_authority import CONSCIOUSNESS_INITIATOR, WAKE_CAUSE_OWN_CLOCK
    from ouroboros.store_import import ensure_current_store
    from ouroboros.task_results import load_task_result, task_results_dir

    metadata = {"initiator": CONSCIOUSNESS_INITIATOR, "wake_cause": WAKE_CAUSE_OWN_CLOCK}
    (task_results_dir(tmp_path) / "12345.json").write_text(json.dumps({
        "_schema_version": 1, "task_id": 12345, "status": "running", "task_attempt": 0,
        "title": "Own time", "own_time_title": True, "metadata": metadata, "chat_id": 1,
    }), encoding="utf-8")
    report = ensure_current_store(tmp_path, with_children=False)
    assert (report["results"], report["quarantined"], report["refused"]) == (1, 0, 0)
    assert load_task_result(tmp_path, "12345", strict=True)["task_id"] == 12345

    _install_queue(tmp_path, monkeypatch)
    wake = {"id": "12345", "_is_direct_chat": True, "metadata": metadata,
            "_execution_owner": {"task_id": "12345", "task_attempt": 0}, "_attempt": 1}
    copied = ([], [wake], {}, [], [], [])
    reads = {}
    [first] = state._chat_activities_snapshot_safe(tmp_path, copied=copied, question_reads=reads)
    assert "unread" not in reads and "required_question_unavailable" not in first
    assert first["status"] == "running" and first["outcome_axes"]["lifecycle"]["status"] == "running"
    assert first["run_title"] == {"text": "Own time", "task_attempt": 1}

    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body=? WHERE task_id='12345'",
                         (json.dumps({"_schema_version": 1, "task_id": 12345, "status": ""}),))
        txn.touch("12345")
    with pytest.raises(ValueError):
        load_task_result(tmp_path, "12345", strict=True)
    damaged_reads = {}
    [damaged] = state._chat_activities_snapshot_safe(tmp_path, copied=copied, question_reads=damaged_reads)
    assert damaged["required_question_unavailable"] is True and "unread" not in damaged_reads
    assert not ({"status", "outcome_axes", "run_title", "required_question"} & damaged.keys())
