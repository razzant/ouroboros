"""Child jobs rest on their own sources; retention wakes at actual age eligibility."""
import json
import os
import time

import pytest

from ouroboros import maintenance, maintenance_jobs, maintenance_retirement, plan_record, store
from ouroboros.task_results import write_task_result
from tests._cost_meter import BOUNDARY, CostMeter, HISTORY
from tests.test_plan_record import _participant, _record


def measured_rest(root, job):
    store.close_connections()
    # Compare uncontended opens at a fixed zero wait. A timed open can spend one extra
    # busy_timeout statement when the clock crosses a millisecond during connect.
    with CostMeter(root) as meter, store.acquisition_budget(0):
        token = BOUNDARY.set("rest")
        try:
            assert maintenance.run_job(root, job) is None
        finally:
            BOUNDARY.reset(token)
    counts = meter.snapshot("rest")["counts"]
    assert counts.get("writes", 0) == 0
    assert all(counts.get(f"{kind}:{category}", 0) == 0
               for category in HISTORY for kind in ("open", "read_bytes"))
    return {key: counts.get(key, 0) for key in ("vm_steps", "statements", "json_loads")}


def measured_wait(root, job):
    """A child already running takes JOB up and finds it waiting: no write and no history listing."""
    store.close_connections()
    with CostMeter(root) as meter, store.acquisition_budget(0):
        token = BOUNDARY.set("wait")
        try:
            assert maintenance.run_job(root, job) is not None
        finally:
            BOUNDARY.reset(token)
    counts = meter.snapshot("wait")["counts"]
    assert counts.get("writes", 0) == 0
    assert all(counts.get(f"{kind}:{category}", 0) == 0
               for category in HISTORY for kind in ("scandir", "listdir", "dir_entries"))
    return {key: counts.get(key, 0) for key in (
        "vm_steps", "statements", "json_loads", "stat:task_results", "open:task_results", "read_bytes:task_results")}


def test_an_aged_wire_waiting_for_its_task_rests_the_server_and_costs_an_awake_child_only_its_name(tmp_path, monkeypatch):
    """#3793: an aged settled call wire journal whose task is not proven over (a live queue owner) waits by name on the
    job row and reports no deadline, which would be past: the server never owes the history-sized pass for it and a
    repeated terminal write owes nothing. A child already running judges that name alone; unchanged, it writes nothing,
    lists no history and costs the same whatever unrelated history the root holds. Once the owner is gone that child
    removes the journal without any terminal rewrite, and the job rests."""
    from ouroboros.startup_migrations import prepare_startup_state
    from ouroboros.utils import atomic_write_json, utc_now_iso
    from ouroboros.contracts.realtime import canonical_json

    def call_result(root, tid):
        write_task_result(root, tid, 'completed', metadata={
            'execution_transport': {'kind': 'live_conversation', 'call_id': 'call-' + tid}})

    def wire(raw):
        return canonical_json({'at': time.time(), 'connection': 1, 'direction': 'host', 'raw': raw}) + '\n'

    def call_queue(root, running=()):
        stamp = {'generation': 'call-test', 'ts': utc_now_iso()}
        atomic_write_json(root / 'state/queue_snapshot.json', {**stamp, 'running': [{'id': tid} for tid in running]})
        atomic_write_json(root / 'state/queue.alive', stamp)

    costs, days = [], maintenance_retirement.get_gc_retention_days()
    for scale in (1, 30):
        root = tmp_path / f"root{scale:02}"
        prepare_startup_state(root)
        maintenance_retirement.record_startup(root, gaps=True)
        assert maintenance.run_job(root, "runtime_retirement")["state"] == "done"  # the inputs' first pass
        baseline = maintenance_jobs.job(root, "runtime_retirement").get("next_due")  # what the root itself owes
        young = [] if baseline is None else [baseline]
        artifacts = root / "task_results" / "artifacts"
        artifacts.mkdir(parents=True, exist_ok=True)
        for index in range(scale):  # unrelated settled history, each journal young with its own later deadline
            call_result(root, f"other{index:02}")
            path = artifacts / f"other{index:02}" / "conversation-wire.jsonl"
            path.parent.mkdir()
            path.write_text(wire("young wire"), encoding="utf-8")
            young.append(path.stat().st_mtime + days * 86400)
        held = artifacts / "held" / "conversation-wire.jsonl"
        held.parent.mkdir()
        held.write_text(wire("whole wire"), encoding="utf-8")
        aged = time.time() - (days + 1) * 86400
        os.utime(held, (aged, aged))
        call_queue(root, ["held"])
        call_result(root, "held")  # its terminal write owes the journal's age, already past
        assert maintenance.run_job(root, "runtime_retirement")["state"] == "done"
        row = maintenance_jobs.job(root, "runtime_retirement")
        assert row["call_wire_waiting"] == ["held"] and held.exists()
        assert row["next_due"] == pytest.approx(min(young), rel=0, abs=1e-6), "only the young deadlines"
        with monkeypatch.context() as untouched:
            untouched.setattr(maintenance_retirement, "_wire_waiting", lambda *_: pytest.fail("standby read by unrelated write"))
            write_task_result(root, "unrelated", "completed")
        service = root / "services" / "held"
        service.mkdir(parents=True)
        service_stamp = float(int(time.time()) - 3600)
        os.utime(service, (service_stamp, service_stamp))
        call_result(root, "held")
        due = min(row["next_due"], service_stamp + days * 86400)
        assert maintenance_jobs.job(root, "runtime_retirement")["next_due"] == due, "the other artifact's deadline stands"
        assert "runtime_retirement" not in maintenance.due(root), "a waiting journal is no reason to spawn a child"
        assert maintenance.run_job(root, "runtime_retirement")["state"] == "done"
        before = maintenance_jobs.job(root, "runtime_retirement")
        costs.append(measured_wait(root, "runtime_retirement"))
        assert maintenance_jobs.job(root, "runtime_retirement") == before and held.exists()
        call_queue(root)  # the owner is gone; no terminal write says so
        assert maintenance.run_job(root, "runtime_retirement")["state"] == "done" and not held.exists()
        row = maintenance_jobs.job(root, "runtime_retirement")
        assert "call_wire_waiting" not in row and row["next_due"] == due
        measured_rest(root, "runtime_retirement")
        assert all((artifacts / f"other{index:02}" / "conversation-wire.jsonl").exists() for index in range(scale))
    assert costs[0] == costs[1]


@pytest.mark.parametrize('named', [False, True])
def test_addressed_wire_retries_spend_no_nested_store_wait_and_keep_unvisited_names(tmp_path, monkeypatch, named):
    from ouroboros import delegate_capture_job, task_results
    from tests.test_server_maintenance_housekeeping import _call_result, _wire

    job = maintenance_retirement.JOB
    assert maintenance.run_job(tmp_path, job)['state'] == 'done'
    names = ['first', 'second', 'unvisited']
    for name in names:
        _wire(tmp_path, name)
        _call_result(tmp_path, name)
    prior = {"state": "failed", "errors": ["call_wire"], "call_wire_errors": {"first": "PermissionError"}} if named else {}
    maintenance_jobs.record(tmp_path, job, call_wire_waiting=names, next_due=None, **prior)
    capture_waits, task_reads = [], []

    def ready(_root):
        capture_waits.append(store.bounded_wait(10.0))
        if len(capture_waits) == 3:
            return {('new', 'capture')}
        raise store.StoreBusy('capture store is busy')

    def load(_root, name, **_kwargs):
        task_reads.append((name, store.bounded_wait(10.0)))
        if named and name == 'first':
            raise store.StoreBusy('/private/path should not appear', lock_name=store.LOCK_NAME, reason='contention')
        raise store.StoreBusy('signed read is busy')  # a SQLite wait cannot invent or clear a name

    monkeypatch.setattr(delegate_capture_job, 'ready_requests', ready)
    monkeypatch.setattr(task_results, 'load_task_result', load)
    monkeypatch.setattr(maintenance, 'lane_jobs', lambda *_: (job,))
    report = maintenance._report_fields(json.dumps(maintenance.run(tmp_path)).encode())
    outcome = report['jobs'][job]
    assert outcome == ({'state': 'failed', 'items': 1, 'lock': store.LOCK_NAME, 'reason': 'contention'}
                       if named else {'state': 'done', 'items': 1})
    assert capture_waits == [0, 0, 0] and task_reads == [('first', 0), ('second', 0)]
    row = maintenance_jobs.job(tmp_path, job)
    assert row['call_wire_waiting'] == names and row.get('next_due') is None
    assert row['errors'] == prior.get('errors', []) and row.get('call_wire_errors', {}) == prior.get('call_wire_errors', {})


def test_retirement_rests_after_unrelated_completion_and_wakes_at_earliest_age(tmp_path, monkeypatch):
    costs = []
    now = time.time()
    for scale in (1, 30):
        root = tmp_path / f"root{scale:02}"
        shots = root / "uploads/screenshots"
        shots.mkdir(parents=True)
        for index in range(10 * scale):
            path = shots / f"shot{index:04}.png"
            path.write_bytes(b"kept")
            os.utime(path, (now, now))
        maintenance_retirement.record_startup(root, gaps=True)
        assert maintenance.run_job(root, "runtime_retirement")["state"] == "done"
        write_task_result(root, "unrelated", "completed")
        costs.append(measured_rest(root, "runtime_retirement"))
        deadline = maintenance_jobs.job(root, "runtime_retirement")["next_due"]
        (root / "services").mkdir()  # directory activity is no reason to traverse history
        with monkeypatch.context() as clock:
            clock.setattr("ouroboros.retention.time.time", lambda: deadline - 1)
            measured_rest(root, "runtime_retirement")
            assert len(list(shots.iterdir())) == 10 * scale
            clock.setattr("ouroboros.retention.time.time", lambda: deadline + 1)
            assert maintenance.run_job(root, "runtime_retirement")["state"] == "done"
            assert list(shots.iterdir()) == []
            measured_rest(root, "runtime_retirement")
    assert costs[0] == costs[1]


def test_queue_negative_wire_waiters_share_custody_only_to_withhold_removal(tmp_path, monkeypatch):
    from ouroboros import launch_custody, owned_shutdown
    from ouroboros.tools import kept_service_outputs
    from ouroboros.utils import atomic_write_json
    from tests.test_server_maintenance_housekeeping import _call_queue, _call_result, _wire

    root, job = tmp_path, maintenance_retirement.JOB
    assert maintenance.run_job(root, job)['state'] == 'done'
    names = ['a', 'b', 'c', 'late']
    wires = [_wire(root, name) for name in names]
    for name in names:
        _call_result(root, name)
    _call_queue(root)  # none of the waiters has queue ownership
    maintenance_jobs.record(root, job, call_wire_waiting=names, next_due=None)
    process_set = owned_shutdown.owned_processes_path(root)
    records = {name: {'record_id': name, 'owner_task': name, 'root_task_id': name,
                      'kind': 'service', 'unconfirmed_since': '2026-11-15T00:00:00Z'} for name in names}
    atomic_write_json(process_set, {'schema_version': 1, 'records': {name: records[name] for name in names[:-1]}})
    reads, read = [], launch_custody.read_custody

    def observe(base, **kwargs):
        assert base == root and kwargs == {'every_drive': True}
        snapshot = read(base, **kwargs)
        reads.append(len(snapshot.records))
        if len(reads) == 1:
            atomic_write_json(process_set, {'schema_version': 1, 'records': records})
        return snapshot

    monkeypatch.setattr(launch_custody, 'read_custody', observe)
    monkeypatch.setattr(kept_service_outputs, 'owed_declarations', lambda *_: pytest.fail('no deletion candidate'))
    assert maintenance.run_job(root, job)['state'] == 'done'
    assert reads == [3, 4] and all(wire.exists() for wire in wires)
    assert maintenance_jobs.job(root, job)['call_wire_waiting'] == names


def test_marked_wire_waiters_share_spared_roots_but_a_new_owner_rechecks_them(tmp_path, monkeypatch):
    from ouroboros import process_custody as pc, process_scope
    from ouroboros.process_census import LAUNCH_SCOPE_PREFIX
    from ouroboros.tools import kept_service_outputs
    from tests.test_server_maintenance_housekeeping import _call_queue, _call_result, _wire

    root, job = tmp_path, maintenance_retirement.JOB
    assert maintenance.run_job(root, job)['state'] == 'done'
    names = ['a', 'b', 'c', 'late', 'queued']
    wires = [_wire(root, name) for name in names]
    for name in names:
        _call_result(root, name)
    _call_queue(root, ['queued'])
    maintenance_jobs.record(root, job, call_wire_waiting=names, next_due=None)

    services = {name: {'pid': 30001 + i, 'scope': 'session', 'purpose': 'service:' + name,
                       'owner_task': name, 'scope_marker': LAUNCH_SCOPE_PREFIX + f'{i:032x}',
                       'scope_birth': '1000.000000', 'session_id': 'fixture'} for i, name in enumerate(names)}
    daemon = {'pid': 30100, 'scope': 'daemon', 'purpose': 'test-daemon'}
    initial = [daemon, *(services[name] for name in names if name != 'late')]
    ledger = pc.ledger_path(root)
    ledger.parent.mkdir(parents=True, exist_ok=True)

    def write(rows):
        ledger.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')

    write(initial)
    reads, observations = [], []
    read = pc._read_ledger_records

    def counted(base, **kwargs):
        assert base.resolve() == root.resolve()
        found = read(base, **kwargs)
        reads.append(len(found[1]))
        return found

    def observe(targets, *, spared):
        [target] = targets
        observations.append((target['markers'], spared))
        if len(observations) == 1:
            write([*initial, services['late'], {**daemon, 'pid': 30101}])
        return {target['key']: 'live'}

    monkeypatch.setattr(pc, 'IS_WINDOWS', False)  # synthetic marked POSIX branch; OS observations are stubbed
    monkeypatch.setattr(pc, '_read_ledger_records', counted)
    monkeypatch.setattr(pc, '_fingerprint_matches', lambda row: row['scope'] == 'daemon')
    monkeypatch.setattr(process_scope, 'observe_owned_processes', observe)
    monkeypatch.setattr(kept_service_outputs, 'owed_declarations', lambda *_: pytest.fail('no deletion candidate'))
    assert maintenance.run_job(root, job)['state'] == 'done'
    assert reads == [5, 5, 7, 7]  # inventory and daemon roots once; both read fresh for 'late'
    assert observations == [([services[name]['scope_marker']], {30100, 30101} if name == 'late' else {30100})
                            for name in names if name != 'queued']
    assert all(wire.exists() for wire in wires)
    assert maintenance_jobs.job(root, job)['call_wire_waiting'] == names


def test_child_requires_recorded_startup_success_and_keeps_unknown_recovery_links(tmp_path, monkeypatch):
    """A closed recovery gate keeps every task tree and is the pass's typed hold on its job row (what
    recovery left, one example, since when); an open gate retires the tree and leaves no ``holds`` field."""
    from ouroboros import obligations

    write_task_result(tmp_path, "settled", "completed", ts="2000-01-01T00:00:00+00:00")
    tree = tmp_path / "task_trees/settled"
    tree.mkdir(parents=True)
    os.utime(tree, (1, 1))
    T1, T2, T3, T4, T5, T6, T7 = (f"2026-11-0{day}T00:00:00+00:00" for day in range(1, 8))
    clock = [""]
    monkeypatch.setattr("ouroboros.utils.utc_now_iso", lambda *_a, **_kw: clock[0])

    def passed(at):
        clock[0] = at
        maintenance.run_job(tmp_path, "runtime_retirement")
        row = maintenance_jobs.job(tmp_path, "runtime_retirement")
        assert row["state"] == "done"
        return row

    def held(example, since):  # the gate keeps every tree and service log unlisted: how many is unknown, never a number
        return [{"class": "source_recovery_pending", "count": None, "example": example, "since": since}]

    assert passed(T1)["holds"] == held("no startup recovery record", T1)
    assert tree.exists(), "missing startup result is unknown, not success"
    unread = "a: ValueError: task result authority is unreadable or invalid: task:a " + "x" * 200
    maintenance_retirement.record_startup(tmp_path, gaps=True, report={"unresolved": ["a", "b", "*"], "errors": [unread, "b: OSError"]})
    assert passed(T2)["holds"] == held(unread[:maintenance_jobs.HOLD_EXAMPLE_CHARS], T1), \
        "the gap's first error; since stays while the class stays held"
    maintenance_retirement.record_startup(tmp_path, gaps=True, report={"unresolved": [], "errors": ["ownership unknown"]})
    assert passed(T3)["holds"] == held("ownership unknown", T1), "no unresolved record: its first error line"
    maintenance_retirement.record_startup(tmp_path, gaps=True)
    assert passed(T4)["holds"] == held("startup recovery report missing", T1)
    obligations.add(tmp_path, "pending_drives", "ghost")
    maintenance_retirement.record_startup(tmp_path, gaps=False)
    assert passed(T5)["holds"] == held("recovery links unreadable: ghost: no record", T1), "no gap, but a named link has none"
    assert tree.exists()
    obligations.remove(tmp_path, "pending_drives", "ghost")
    maintenance_retirement.record_startup(tmp_path, gaps=False)
    assert "holds" not in passed(T6), "an open gate: the field is gone, never an empty list"
    assert not tree.exists()
    maintenance_retirement.record_startup(tmp_path, gaps=True)
    assert passed(T7)["holds"] == held("startup recovery report missing", T7), "a released class is held anew"


def test_malformed_retention_date_does_not_abort_a_task_write_or_schedule_retirement(tmp_path):
    from ouroboros import task_store

    write_task_result(tmp_path, "ended", "completed")
    (tmp_path / "task_trees/ended").mkdir(parents=True)
    assert maintenance_jobs.job(tmp_path, "runtime_retirement") is None
    for sequence, timestamp in enumerate(("not-a-timestamp", "12345.5"), start=2):
        with store.open_store(tmp_path, write=True) as txn:
            txn.conn.execute("UPDATE tasks SET drive_retention_at=? WHERE task_id='ended'", (timestamp,))
        handoff = {"state": "closed", "revision": sequence}
        assert task_store.patch_handoff(tmp_path, "ended", "model_waits", "wait", lambda _: handoff) == handoff
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.row("ended", "write_seq") == sequence
            assert txn.handoff("ended", "wait") == handoff, "the task writer committed through the retirement seam"
        job = maintenance_jobs.job(tmp_path, "runtime_retirement")
        if sequence == 2:
            assert job is None, "malformed retention data supplies no deadline"
        else:
            assert job["next_due"] == 12345.5 + maintenance_retirement.get_gc_retention_days() * 86400
            assert job["arrival"]


def test_ended_plan_job_rests_flat_and_wakes_on_terminal_or_producer_facts(tmp_path, monkeypatch):
    from ouroboros.observability import persist_call
    costs = []
    for scale in (1, 30):
        root = tmp_path / f"root{scale:02}"
        for index in range(5 * scale):
            record = _record([_participant("s1")])
            write_task_result(root, f"ended{index:04}", "completed", plan_record=record)
        assert maintenance.run_job(root, "ended_plan_asks")["state"] == "done"
        write_task_result(root, "unrelated", "completed")
        with monkeypatch.context() as clock:
            clock.setattr("ouroboros.utils.utc_now_iso", lambda: "2099-01-01T00:00:00+00:00")
            costs.append(measured_rest(root, "ended_plan_asks"))
        write_task_result(root, "new-ended", "completed")
        measured_rest(root, "ended_plan_asks")
        seen, load = [], plan_record.load_plan_record
        def observe(root, task_id):
            seen.append(task_id)
            return load(root, task_id)
        with monkeypatch.context() as changed:
            changed.setattr(plan_record, "load_plan_record", observe)
            write_task_result(root, "ended0000", "completed", plan_record=record, result="changed plan")
            assert maintenance.run_job(root, "ended_plan_asks") is not None
        assert seen == ["ended0000"]
        persist_call(root, task_id="ended0000", call_id="producer", call_type="plan_review_response",
                     payload={"producer_outcome": {}}, manifest={"surface": "plan_review", "producer_complete": True})
        seen.clear()
        with monkeypatch.context() as produced:
            produced.setattr(plan_record, "load_plan_record", observe)
            assert maintenance.run_job(root, "ended_plan_asks") is not None
        assert seen == ["ended0000"]
        assert maintenance.run_job(root, "ended_plan_asks") is None
    assert costs[0] == costs[1]


def test_legacy_pending_plan_observation_rests_then_accepts_the_same_operations_answer(tmp_path, monkeypatch):
    """A legacy missing assignment stays pending; observing the same absence again must not write the task."""
    from dataclasses import asdict

    from ouroboros import plan_collection_job, review_execution, review_substrate
    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot

    root, task, operation = tmp_path, "legacy-plan", "original-operation"

    def forbidden(*_args, **_kwargs):
        pytest.fail("collecting a legacy row and its later answer cannot start a review")

    monkeypatch.setattr(review_substrate, "run_review_request", forbidden)
    monkeypatch.setattr(review_execution, "run_delegated_review_session", forbidden)
    monkeypatch.setattr(maintenance.child, "request", lambda **_kw: None)  # drive the ordinary job here
    record = _record([{**_participant("s1"), "operation_id": operation}])
    write_task_result(root, task, "completed", plan_record=record)

    def task_facts():
        with store.open_store(root, write=False) as txn:
            return txn.row(task, "write_seq", "terminal_seq", "plan_collection_pending"), txn.get_row(plan_collection_job.CHANGED, task)

    assert maintenance.run_job(root, plan_collection_job.JOB) == {"state": "done", "items": 0}
    (first_write, first_terminal, pending), due = task_facts()
    [unknown] = plan_record.load_plan_record(root, task)["asks"][0]["participants"]
    assert pending == 1 and due and unknown["operation_state"] == "custody_lost" and unknown["unresolved"]
    assert unknown["status"] == "pending" and unknown["dispatched"] and unknown["operation_id"] == operation
    assert "pending_invocation_id" not in unknown
    with monkeypatch.context() as unchanged:
        unchanged.setattr(plan_record, "patch_document", forbidden)
        assert maintenance.run_job(root, plan_collection_job.JOB) == {"state": "done", "items": 0}
    assert task_facts() == ((first_write, first_terminal, 1), None)  # only its examination was consumed
    measured_rest(root, plan_collection_job.JOB)

    request = ReviewRequest(surface="plan_review", task_id=task, goal="ship")
    slot = ReviewSlot(slot_id="s1", model="m/x")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=task)
    binding = review_operation_binding(request, slot, operation)
    persist_call(root, task_id=task, call_id=f"{operation}_prompt", call_type="plan_review_prompt",
                 payload={"request": asdict(request), "slot": asdict(slot)}, manifest={"review_operation_binding": binding})
    answer = '{"prose":"Read the original operation.","objections":[],"withdrawn":[]}'
    actor = ReviewActorRecord(slot_id=slot.slot_id, model=slot.model, status="ok", operation_id=operation, recovery_binding=binding)
    persist_call(root, task_id=task, call_id=f"{operation}_response", call_type="plan_review_response",
                 payload={"producer_outcome": asdict(actor), "message": {"content": answer}, "usage": {"cost": 0.01}},
                 manifest={"surface": "plan_review", "producer_complete": True, "review_operation_binding": binding})
    assert task_facts()[1]["producer"][:2] == [task, f"{operation}_response"]
    assert maintenance.run_job(root, plan_collection_job.JOB) == {"state": "done", "items": 1}
    [settled] = plan_record.load_plan_record(root, task)["asks"][0]["participants"]
    assert settled["status"] == "answered" and settled["operation_id"] == operation
    assert settled["reply"]["prose"] == "Read the original operation." and not settled["unresolved"]
    (settled_write, settled_terminal, pending), due = task_facts()
    assert (settled_write > first_write and settled_terminal > first_terminal) and pending == 0 and due is None
    measured_rest(root, plan_collection_job.JOB)


def test_stale_plan_observation_cannot_rewrite_a_racing_answer_or_clear_its_start_address(tmp_path, monkeypatch):
    from ouroboros import task_store
    from ouroboros.tools import plan_ask
    from ouroboros.tools.plan_review_runtime import checkpoint_participant

    task, operation, invocation = "plan-race", "original-operation", "bound-invocation"
    record = _record([{**_participant("s1"), "route": "agent_session", "checkpoint_required": True}])
    write_task_result(tmp_path, task, "completed", plan_record=record)

    def collect(row):
        return plan_ask.record_reply(None, state_root=tmp_path, task_id=task, ask_id="a1", seat_id="s1", row=row)

    def seat(record):
        return record["asks"][0]["participants"][0]

    checkpoint_participant(tmp_path, task, "a1", "s1", operation, invocation)
    observation = {"operation_id": operation, "operation_state": "custody_lost", "model": "m/x", "error": "awaiting source"}
    pending = seat(collect(observation))
    assert pending["status"] == "pending" and pending["pending_invocation_id"] == invocation
    before = task_store.signature(tmp_path, task)
    with monkeypatch.context() as unchanged:
        def no_task_patch(*_args, **_kwargs):
            pytest.fail("a blank address echo must not acquire the task's write transaction")
        unchanged.setattr(plan_record, "patch_document", no_task_patch)
        assert seat(collect(observation)) == pending
    assert task_store.signature(tmp_path, task) == before

    real_update, racing_reply = plan_record.update_participant, []

    def settle_before_merge(*args, **kwargs):
        with monkeypatch.context() as winner:
            winner.setattr(plan_record, "update_participant", real_update)
            racing_reply.append(seat(collect({"operation_id": operation, "pending_invocation_id": invocation,
                                              "text": '{"prose":"Original answer."}', "model": "m/x"})))
        winner_stamp = task_store.signature(tmp_path, task)
        result = real_update(*args, **kwargs)
        assert task_store.signature(tmp_path, task) == winner_stamp  # no second publication inside the write gate
        return result

    monkeypatch.setattr(plan_record, "update_participant", settle_before_merge)
    settled = seat(collect({**observation, "error": "new observation from before the answer"}))
    assert settled == racing_reply[0] and settled["status"] == "answered"
    assert settled["reply"]["prose"] == "Original answer." and settled["pending_invocation_id"] == invocation


def test_a_racing_retirement_input_is_not_recorded_as_examined(tmp_path, monkeypatch):
    from ouroboros import delegate_state_sweep
    def arrive(root):
        maintenance_retirement.artifact_changed(root, timestamp=1)
        return {}
    monkeypatch.setattr(delegate_state_sweep, "sweep_settled_delegate_state", arrive)
    maintenance.run_job(tmp_path, "runtime_retirement")
    row = maintenance_jobs.job(tmp_path, "runtime_retirement")
    assert maintenance_retirement.due(tmp_path, row, {}, True)


def test_new_retained_images_schedule_their_own_age_after_an_empty_pass(tmp_path, monkeypatch):
    from ouroboros.image_preparation import retain_original
    maintenance.run_job(tmp_path, "runtime_retirement")
    original = retain_original(tmp_path / "uploads/views", b"original", "source.png")
    first = maintenance_jobs.job(tmp_path, "runtime_retirement")["next_due"]
    measured_rest(tmp_path, "runtime_retirement")
    later = original.parent / "later.png"
    later.write_bytes(b"later")
    os.utime(later, (original.stat().st_mtime + 86400, original.stat().st_mtime + 86400))
    maintenance_retirement.artifact_changed(tmp_path, timestamp=later.stat().st_mtime)
    with monkeypatch.context() as clock:
        clock.setattr("ouroboros.retention.time.time", lambda: first + 1)
        maintenance.run_job(tmp_path, "runtime_retirement")
        assert not original.exists() and later.exists()
        measured_rest(tmp_path, "runtime_retirement")
        second = maintenance_jobs.job(tmp_path, "runtime_retirement")["next_due"]
        assert second > first
        clock.setattr("ouroboros.retention.time.time", lambda: second + 1)
        maintenance.run_job(tmp_path, "runtime_retirement")
        assert not later.exists()
        measured_rest(tmp_path, "runtime_retirement")


def test_racing_plan_publication_survives_the_examined_signature(tmp_path, monkeypatch):
    from ouroboros import plan_collection_job
    write_task_result(tmp_path, "plan", "completed", plan_record=_record([_participant("s1")]))
    assert maintenance.run_job(tmp_path, "ended_plan_asks") == {"state": "done", "items": 0}
    plan_collection_job.producer_published(tmp_path, ["plan", "first", "digest"])
    load = plan_record.load_plan_record
    def arrive(root, task_id):
        plan_collection_job.producer_published(root, [task_id, "second", "digest"])
        return load(root, task_id)
    with monkeypatch.context() as race:
        race.setattr(plan_record, "load_plan_record", arrive)
        assert maintenance.run_job(tmp_path, "ended_plan_asks") == {"state": "done", "items": 0}
    with store.open_store(tmp_path, write=False) as txn:
        assert txn.get_row(plan_collection_job.CHANGED, "plan") == {"producer": ["plan", "second", "digest"]}
    assert maintenance.run_job(tmp_path, "ended_plan_asks") == {"state": "done", "items": 0}
    measured_rest(tmp_path, "ended_plan_asks")


def test_metrics_child_discovers_a_death_after_append_and_rests_after_catchup(tmp_path, monkeypatch):
    from ouroboros import subagent_metrics
    from ouroboros.utils import append_jsonl
    from tests.test_subagent_metrics import event
    subagent_metrics.publish(tmp_path, event("already-folded"))
    maintenance.run_job(tmp_path, "subagent_metrics")

    class ProcessExit(BaseException):
        pass

    def append(path, row):
        job = maintenance_jobs.job(tmp_path, "subagent_metrics")
        assert subagent_metrics.identity_key(row) == job["publication_owed"]
        return append_jsonl(path, row)

    with monkeypatch.context() as crash:
        crash.setattr(subagent_metrics, "append_jsonl", append)
        crash.setattr(subagent_metrics, "_publish_suffix", lambda *a: (_ for _ in ()).throw(ProcessExit()))
        with pytest.raises(ProcessExit):
            subagent_metrics.publish(tmp_path, event("saved-before-death"))
    assert maintenance.run_job(tmp_path, "subagent_metrics")["state"] == "done"
    assert subagent_metrics.read(tmp_path, "worker")["rows"][0]["dispatched"] == 2
    assert maintenance_jobs.job(tmp_path, "subagent_metrics")["publication_owed"] is None
    measured_rest(tmp_path, "subagent_metrics")


def test_completed_metrics_job_ignores_unrelated_events(tmp_path):
    from ouroboros import subagent_metrics
    from ouroboros.utils import append_jsonl
    from tests.test_subagent_metrics import event

    subagent_metrics.publish(tmp_path, event())
    maintenance.run_job(tmp_path, "subagent_metrics")
    for index in range(3):
        append_jsonl(tmp_path / "logs/events.jsonl", {"type": "unrelated_event", "index": index})
        measured_rest(tmp_path, "subagent_metrics")
