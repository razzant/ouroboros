"""A writer-held Continue is re-checked on the body cadence, not only at a member's terminal.

A Continue admitted while its predecessor's writers were not proven settled waits under
``continuation_writer_unsettled``. Its blockers can settle with no tree member reaching a
terminal (a delegated run's custody closes, a handoff resolves, a process exits, a late
phase ends), so the body maintenance schedules ``recheck_held_continuations`` while such a
row is pending. A writer hold installs no root fence: the held row itself is the hint, never
the owner-Pause fence gate. Each held predecessor gets one ``release_settled_continuations``,
the ordinary selection that re-checks the writers and selects a row once.

Real admission, real delegated custody and the real selection run here; the other live
blocker kinds are faked at the census seam (``action_writers``), one per kind.
"""
from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from ouroboros import delegate_custody as dc
from tests._budget_pause_exact_helpers import _install_queue
from tests._cases import case_folders
from tests._delegate_capture_child import idle_maintenance_child  # noqa: F401
from tests.test_owner_continue import NONCE, _interrupted

pytestmark = [pytest.mark.usefixtures("idle_maintenance_child")]  # module-global latches and the delegate custody cache

PRED = "pred-1"
DUTY = "held_continuation_recheck"


def _tick(monkeypatch, run=(), *, custody_due=False):
    """One body tick with the 20 s cadence due; only the named duties actually run (inline)."""
    import ouroboros.server_maintenance as sm

    started = []

    def start(latch, name, target, args):
        started.append(name)
        if name in run:
            target(*args)  # the duty releases its own latch
        else:
            latch.release()
        return True

    monkeypatch.setattr(sm, "_start_maintenance_thread", start)
    monkeypatch.setattr(sm, "_LAST_CANCEL_INTENT_SWEEP", [0.0])
    monkeypatch.setattr(sm, "_LAST_COLD_CUSTODY_SWEEP", [0.0])
    monkeypatch.setattr(sm, "_LAST_COPY_RETIREMENT", dict.fromkeys(sm._LAST_COPY_RETIREMENT, float("inf")))  # the 600 s cadences rest
    sm._periodic_supervisor_maintenance([0.0 if custody_due else time.time()], [time.time()])
    assert not sm._CONTINUATION_SWEEP_LOCK.locked()
    return started


def _held(workers, ack):
    from supervisor.events_budget import HOLD_CONTINUATION_WRITER, budget_hold_fact

    row = next(task for task in workers.PENDING if task["id"] == ack["successor_task_id"])
    assert budget_hold_fact(row)["reason"] == HOLD_CONTINUATION_WRITER
    return row


def _selections(root, task_id):
    rows = [json.loads(line) for line in (root / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    return [row for row in rows if row.get("type") == "budget_hold_selected" and row.get("task_id") == task_id]


def test_a_retained_delegated_run_releases_its_continue_through_the_tick_without_any_terminal(tmp_path, monkeypatch):
    from supervisor.continuation_admission import admit_continuation
    from supervisor.events_budget import budget_hold_fact

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    dc._CUSTODY.clear()
    assert dc.record_started(tmp_path, dc.RunCustody(
        run_id="run-leaf", task_id=PRED, route_id="codex", model="leaf-model",
        snapshot_id="snap-leaf", authority_source="active_workspace", ledger_root=str(tmp_path)))
    dc._CUSTODY.clear()
    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"], ack
    held = _held(workers, ack)
    assert [(b["kind"], b.get("run_id")) for b in budget_hold_fact(held)["blockers"]] == [("delegated_run", "run-leaf")]
    assert queue.BUDGET_ROOT_FENCES == {}, "a writer hold installs no fence"

    # The run is still retained: the duty is scheduled (no fence needed) and releases nothing.
    started = _tick(monkeypatch, run=(DUTY,))
    assert DUTY in started and "owner_pause_settlement" not in started
    assert budget_hold_fact(held)["blockers"][0]["run_id"] == "run-leaf"

    # The run's custody closes; no member of the tree reaches a terminal.
    dc._CUSTODY.clear()
    assert dc.emit(tmp_path, dc.SETTLED, {"run_id": "run-leaf", "task_id": PRED, "route": "codex",
                                          "model": "leaf-model", "state": "completed"})
    dc._CUSTODY.clear()
    assert DUTY in _tick(monkeypatch, run=(DUTY,))
    assert budget_hold_fact(held) is None
    assert held["_resume_selection"]["selected_by"] == "reconciliation"
    assert len(_selections(tmp_path, held["id"])) == 1
    # Released: the next tick has no held row to schedule for.
    assert DUTY not in _tick(monkeypatch)


LIVE_BLOCKERS = [
    {"kind": "delegated_run", "task_id": PRED, "run_id": "run-1", "state": "running"},
    {"kind": "model_handoff", "attempt_id": "attempt-1", "review_owned": False},
    {"kind": "tool_handoff", "task_id": PRED, "operation": {"tool": "external_write"}},
    {"kind": "owned_process", "task_id": PRED, "pid": 4242},
    {"kind": "custody_unreadable", "task_id": PRED},
    {"kind": "late_phase_running", "task_id": PRED},
    {"kind": "merge_operation", "task_id": PRED, "receipt_id": "merge-1"},
    {"kind": "workspace_executor", "task_id": PRED, "record_id": "exec-1", "executor_type": "local"},
]


def _admit_held_behind(tmp_path, monkeypatch, census):
    from supervisor import continuation_admission as admission

    monkeypatch.setattr(admission, "action_writers", lambda q, predecessor, **kw: [dict(row) for row in census])
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    ack = admission.admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] and ack["blockers"] == census, ack
    return queue, workers, _held(workers, ack)


def test_every_live_blocker_kind_holds_until_the_census_clears_then_the_duty_releases(subtests, tmp_path, monkeypatch):
    case_paths = case_folders(tmp_path)
    for blocker in LIVE_BLOCKERS:
        tmp_path = next(case_paths)
        with subtests.test(blocker=blocker), monkeypatch.context() as monkeypatch:
            from supervisor.continuation_admission import recheck_held_continuations
            from supervisor.events_budget import HOLD_CONTINUATION_WRITER, budget_hold_fact

            census = [dict(blocker)]
            _queue, _workers, held = _admit_held_behind(tmp_path, monkeypatch, census)
            assert recheck_held_continuations() == []
            assert budget_hold_fact(held)["reason"] == HOLD_CONTINUATION_WRITER
            assert _selections(tmp_path, held["id"]) == []

            census.clear()
            assert recheck_held_continuations() == [held["id"]]
            assert budget_hold_fact(held) is None
            assert recheck_held_continuations() == [], "a selected row is no longer held"


def test_concurrent_passes_and_a_terminal_reconciliation_select_the_row_once(tmp_path, monkeypatch):
    from supervisor import events_budget
    from supervisor.continuation_admission import recheck_held_continuations, release_settled_continuations

    census = [{"kind": "owned_process", "task_id": PRED, "pid": 4242}]
    _queue, _workers, held = _admit_held_behind(tmp_path, monkeypatch, census)
    census.clear()
    # Two duty passes and a member terminal's reconciliation observe at the same moment.
    barrier = threading.Barrier(3, timeout=10)
    real_observe = events_budget.observe_held_budget_selection

    def observe(q, task_id):
        barrier.wait()
        return real_observe(q, task_id)

    monkeypatch.setattr(events_budget, "observe_held_budget_selection", observe)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(recheck_held_continuations), pool.submit(recheck_held_continuations),
                   pool.submit(release_settled_continuations, PRED)]
        released = [future.result(timeout=20) for future in futures]
    assert sorted(task_id for result in released for task_id in result) == [held["id"]]
    assert len(_selections(tmp_path, held["id"])) == 1


def test_no_writer_hold_schedules_nothing_and_a_newer_hold_is_never_released(tmp_path, monkeypatch):
    from supervisor import continuation_admission as admission
    from supervisor.events_budget import HOLD_OWNER_RESTART, budget_hold_fact
    from supervisor.restart_retention import hold_after_stop

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    workers.PENDING.append({"id": "plain", "root_task_id": "plain"})
    calls = []
    real_release = admission.release_settled_continuations
    monkeypatch.setattr(admission, "release_settled_continuations",
                        lambda root: calls.append(root) or real_release(root))
    assert admission.held_continuation_predecessors(workers.PENDING) == []
    assert DUTY not in _tick(monkeypatch, run=(DUTY,))
    assert admission.recheck_held_continuations() == [] and calls == []

    # A Restart that caught the held Continue replaced its writer hold: no longer this duty's row.
    census = [{"kind": "custody_unreadable", "task_id": PRED}]
    _queue, workers, held = _admit_held_behind(tmp_path, monkeypatch, census)
    assert admission.held_continuation_predecessors(workers.PENDING) == [PRED]
    hold_after_stop(held, tmp_path, HOLD_OWNER_RESTART)
    assert budget_hold_fact(held)["reason"] == HOLD_OWNER_RESTART
    census.clear()
    assert admission.held_continuation_predecessors(workers.PENDING) == []
    assert DUTY not in _tick(monkeypatch, run=(DUTY,))
    assert admission.recheck_held_continuations() == []
    assert budget_hold_fact(held)["reason"] == HOLD_OWNER_RESTART


@pytest.mark.parametrize("initial", ["reused", "same_group", "unreadable"])
@pytest.mark.parametrize("extra", [{}, {"kernel_birth": ""}], ids=["legacy", "missing-measurement"])
def test_memory_view_custody_does_not_hold_continue_on_reused_pid(tmp_path, monkeypatch, initial, extra):
    from ouroboros import platform_layer as pl
    from ouroboros import process_custody as pc
    from ouroboros import process_identity
    from ouroboros.task_results import write_task_result
    from ouroboros.work_stop import resume_outcome
    from supervisor.continuation_admission import (
        admit_continuation,
        only_running_writers,
        recheck_held_continuations,
        writers_unsettled_refusal,
    )
    from supervisor.events_budget import budget_hold_fact

    pid, child = 41001, "legacy-memory-child"
    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    write_task_result(tmp_path, child, "completed", parent_task_id=PRED, root_task_id=PRED, result="finished")

    # POSIX session leader, no measured birth. Only the OS observation changes.
    ledger = pc.ledger_path(tmp_path)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    saved = (json.dumps({
        "ts": "2024-01-01T00:00:00+00:00", "pid": pid, "pgid": pid,
        "fingerprint": {"start_time": "Mon Jan 1 00:00:00 2024", "cmd_sha256": "a" * 64},
        "purpose": "memory_view", "scope": "task", "owner_task": child, "session_id": "a" * 32, **extra,
    }) + "\n").encode()
    ledger.write_bytes(saved)
    observed = initial

    def group_id(number, *, gone=0, denied=0):
        assert number == pid
        return {"same_group": pid, "reused": 42002, "unreadable": denied}[observed]

    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    monkeypatch.setattr(pl, "pid_is_alive", lambda number: number == pid)
    monkeypatch.setattr(pl, "pid_provably_gone", lambda number: False)
    monkeypatch.setattr(process_identity, "observe_process", lambda number: (None, None))
    for module in (pl, pc):
        monkeypatch.setattr(module, "process_group_id", group_id)

    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] is (initial != "reused"), ack
    successor = ack["successor_task_id"]
    if initial != "reused":
        row = _held(workers, ack)
        [blocker] = ack["blockers"]
        assert (blocker["task_id"], blocker["kind"]) == (child, "process_exit_unconfirmed")
        assert blocker["pid"] == pid
        assert blocker["detail"] == "process exit has not been confirmed"
        assert not only_running_writers(ack["blockers"])
        refusal = resume_outcome(writers_unsettled_refusal(ack["blockers"]))
        assert refusal["message"].endswith(blocker["detail"])
        assert "action" not in refusal and "acceptable_unknown" not in refusal
        observed = "unreadable"
        assert recheck_held_continuations() == []
        assert budget_hold_fact(row) is not None
        assert _selections(tmp_path, successor) == []

        observed = "reused"
        assert recheck_held_continuations() == [successor]
        assert row["_resume_selection"]["selected_by"] == "reconciliation"

    assert recheck_held_continuations() == []
    [row] = workers.PENDING
    assert row["id"] == successor and budget_hold_fact(row) is None
    assert len(_selections(tmp_path, successor)) == (0 if initial == "reused" else 1)
    assert ledger.read_bytes() == saved


@pytest.mark.parametrize("initial,kind", [
    ("darwin-start:1704067200.000001", "owned_process"),
    (None, "process_exit_unconfirmed"),
    ("darwin-start:1704067200.000002", None),
], ids=["same-birth", "unreadable-birth", "reused-pid"])
def test_recorded_task_birth_controls_continue_and_periodic_selection(tmp_path, monkeypatch, initial, kind):
    from ouroboros import platform_layer as pl
    from ouroboros import process_custody as pc
    from ouroboros import process_identity
    from ouroboros import server_maintenance as sm
    from supervisor.continuation_admission import admit_continuation
    from supervisor.events_budget import budget_hold_fact

    pid = 41001
    birth, replacement = "darwin-start:1704067200.000001", "darwin-start:1704067200.000002"
    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    monkeypatch.setattr(pc, "process_group_id", lambda _: 0)
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: {
        "start_time": "Mon Jan 1 00:00:00 2024", "cmd_sha256": "a" * 64,
    })
    monkeypatch.setattr(pl, "pid_is_alive", lambda number: number == pid)
    monkeypatch.setattr(process_identity, "process_kernel_birth", lambda _: birth)
    pc.record_process(tmp_path, pid=pid, cmd=["synthetic"], purpose="synthetic-task-helper",
                      scope="task", owner_task_id=PRED, reap_process_group=False)
    ledger = pc.ledger_path(tmp_path)
    saved = ledger.read_bytes()
    assert json.loads(saved)["kernel_birth"] == birth
    observed = initial
    monkeypatch.setattr(process_identity, "observe_process", lambda _: (observed, True))

    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] is (kind is not None), ack
    successor = ack["successor_task_id"]
    if kind is not None:
        row = _held(workers, ack)
        [blocker] = ack["blockers"]
        assert (blocker["task_id"], blocker["kind"]) == (PRED, kind)
        refusal = queue.resume_budget_paused_task(successor)
        assert refusal["ok"] is False and refusal["error"] == "predecessor_writers_unsettled", refusal
        assert refusal["blockers"] == [blocker] and "acceptable_unknown" not in refusal
        if kind == "owned_process":
            assert refusal["action"] == "wait_or_stop_the_previous_work"
        else:
            assert "action" not in refusal and refusal["message"].endswith("process exit has not been confirmed")

        busy = threading.Lock()
        monkeypatch.setattr(sm, "_CUSTODY_SWEEP_LOCK", busy)
        with busy:
            assert DUTY in _tick(monkeypatch, run=(DUTY,), custody_due=True)
            assert _held(workers, ack) is row and _selections(tmp_path, successor) == []
            observed = replacement
            started = _tick(monkeypatch, run=(DUTY,), custody_due=True)
            assert DUTY in started and "custody-maintenance" not in started and busy.locked()
        assert row["_resume_selection"]["selected_by"] == "reconciliation"

    assert DUTY not in _tick(monkeypatch, run=(DUTY,))
    [row] = workers.PENDING
    assert row["id"] == successor and budget_hold_fact(row) is None
    assert len(_selections(tmp_path, successor)) == int(kind is not None)
    assert ledger.read_bytes() == saved


@pytest.mark.parametrize("same_tree", [True, False], ids=["same-tree", "other-tree"])
@pytest.mark.parametrize("pending_copy", [False, True], ids=["ownership-set", "pending-copy"])
def test_pid_reuse_across_drives_holds_only_the_indexed_new_writer(tmp_path, monkeypatch, same_tree, pending_copy):
    from ouroboros import owned_shutdown
    from ouroboros import process_custody as pc
    from ouroboros import process_identity as identity
    from ouroboros import server_maintenance as sm
    from ouroboros.task_results import write_task_result
    from supervisor.continuation_admission import admit_continuation
    from supervisor.events_budget import budget_hold_fact

    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    pid, writer = 41001, "forked-writer"
    drive = tmp_path / "state" / "headless_tasks" / writer / "data"
    write_task_result(tmp_path, writer, "completed", parent_task_id=PRED if same_tree else "",
                      root_task_id=PRED if same_tree else writer, child_drive_root=str(drive), result="finished")
    old, new = "darwin-start:1704067200.000001", "darwin-start:1704067200.000002"
    observed = old
    monkeypatch.setattr(pc, "process_group_id", lambda _: 0)
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: {})
    monkeypatch.setattr(identity, "process_kernel_birth", lambda _: observed)
    monkeypatch.setattr(identity, "observe_process", lambda _: (observed, observed is not None))
    pc.record_process(tmp_path, pid=pid, cmd=["synthetic"], purpose="synthetic-helper", scope="task", owner_task_id=PRED)
    observed = new
    with monkeypatch.context() as publish:
        if pending_copy:
            publish.setattr(owned_shutdown, "_update", lambda *args, **kwargs: False)
        pc.record_process(drive, pid=pid, cmd=["synthetic"], purpose="synthetic-helper", scope="task",
                          owner_task_id=writer)
    [record] = owned_shutdown.owned_records(tmp_path, strict=True, only=set())
    assert record["drive_root"] == str(drive.resolve()) and record["ledger_entry"]["kernel_birth"] == new
    owner_set = owned_shutdown.owned_processes_path(tmp_path)
    pending = list(owner_set.with_name(owned_shutdown.PENDING_DIRNAME).glob("*.json"))
    assert len(pending) == int(pending_copy)
    files = [pc.ledger_path(tmp_path), pc.ledger_path(drive), owner_set, *pending]
    saved = {p: p.read_bytes() for p in files}

    # Reset needs all profile writers, including those owned by another tree.
    from supervisor import state_initialization

    monkeypatch.setattr(pc, "spared_daemon_roots", lambda _: set())
    assert state_initialization._process_blockers(tmp_path) == ["processes_unconfirmed:1"]
    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] is same_tree, ack
    successor = ack["successor_task_id"]
    if same_tree:
        held = _held(workers, ack)
        assert ack["blockers"] == [{"kind": "owned_process", "task_id": writer, "pid": pid}]
        busy = threading.Lock()
        monkeypatch.setattr(sm, "_CUSTODY_SWEEP_LOCK", busy)
        with busy:
            assert DUTY in _tick(monkeypatch, run=(DUTY,), custody_due=True)
            assert _held(workers, ack) is held and not _selections(tmp_path, successor)
            observed = None
            started = _tick(monkeypatch, run=(DUTY,), custody_due=True)
            assert DUTY in started and "custody-maintenance" not in started and busy.locked()
        assert held["_resume_selection"]["selected_by"] == "reconciliation"
    [row] = workers.PENDING
    assert row["id"] == successor and budget_hold_fact(row) is None
    assert len(_selections(tmp_path, successor)) == int(same_tree)
    assert {p: p.read_bytes() for p in files} == saved


def _writer_copies(case, root, ledger, old_copy, new_row):
    from ouroboros import owned_shutdown
    from ouroboros import process_custody as pc

    owner_set = owned_shutdown.owned_processes_path(root)
    pending_dir = owner_set.with_name(owned_shutdown.PENDING_DIRNAME)
    old = old_copy["ledger_entry"]["kernel_birth"]
    new, writer = new_row["kernel_birth"], new_row["owner_task"]
    original = None
    pending = list(pending_dir.glob("*.json"))
    files = [pc.ledger_path(root), owner_set]
    if case in {"stale-last", "torn-pending", "foreign-prefix"}:
        # None of these cases may be rescued by the writer's own ledger.
        ledger.unlink()
        assert not ledger.exists()
    else:
        files.append(ledger)

    if case == "stale-last":
        [new_copy] = pending
        assert json.loads(new_copy.read_bytes())["ledger_entry"]["kernel_birth"] == new
        first = pending_dir / f"{old_copy['record_id']}.{'0' * 32}.json"
        new_copy.rename(first)
        last = pending_dir / f"{old_copy['record_id']}.{'f' * 32}.json"
        last.write_text(json.dumps(old_copy), encoding="utf-8")
        pending = [first, last]
        [folded] = owned_shutdown.owned_records(root, strict=True)
        assert folded["owner_task"] == PRED and folded["ledger_entry"]["kernel_birth"] == old
    elif case == "torn-pending":
        [torn] = pending
        original = torn.read_bytes()
        assert json.loads(original)["ledger_entry"]["kernel_birth"] == new
        torn.write_bytes(b"{")
    elif case == "other-tree":
        [indexed] = owned_shutdown.owned_records(root, strict=True)
        assert indexed["owner_task"] == writer and indexed["ledger_entry"]["kernel_birth"] == new
    else:
        assert not pending and list(json.loads(owner_set.read_bytes())["records"].values()) == [old_copy]

    return files, pending, original


@pytest.mark.parametrize("case", [
    "ledger-only", "relative-ledger", "stale-last", "torn-pending",
    "other-tree", "case-alias-settled", "foreign-prefix",
])
def test_pid_reuse_rechecks_the_writers_own_ledger(tmp_path, monkeypatch, case):
    from ouroboros import install_identity, owned_shutdown
    from ouroboros import process_custody as pc
    from ouroboros import process_identity as identity
    from ouroboros.config import resolve_data_dir
    from ouroboros.task_results import write_task_result
    from supervisor import state_initialization
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations
    from supervisor.events_budget import budget_hold_fact

    root = tmp_path.resolve() / "data"
    root.mkdir()
    monkeypatch.chdir(root.parent)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", "./data" if case == "relative-ledger" else str(root))
    # The production cache keys on the env spelling, which is shared by
    # otherwise unrelated relative-root pytest fixtures in one interpreter.
    monkeypatch.setattr(install_identity, "_CANONICAL_ROOTS", {})
    assert resolve_data_dir().samefile(root)

    queue, _, workers = _install_queue(root, monkeypatch)
    _interrupted(root, PRED)
    pid, writer = 41001, "forked-writer"
    same_tree = case != "other-tree"
    layout = f"state/headless_tasks/{writer}/data"
    drive = root / layout
    address = str(drive)
    if case == "relative-ledger":
        address = f"./data/{layout}"
    elif case == "case-alias-settled":
        alias = root.with_name("DaTa")
        if not alias.exists():
            alias.symlink_to(root, target_is_directory=True)
        assert alias.samefile(root) and str(alias) != str(root)
        address = str(alias / layout)
    elif case == "foreign-prefix":
        address = str(root.with_name("data-neighbor") / layout)
    write_task_result(root, writer, "completed", parent_task_id=PRED if same_tree else "",
                      root_task_id=PRED if same_tree else writer,
                      metadata={"drive_root": address}, result="finished")

    old, new = "darwin-start:1704067200.000001", "darwin-start:1704067200.000002"
    observed = (old, True)
    monkeypatch.setattr(pc, "process_group_id", lambda _: 0)
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: {})
    monkeypatch.setattr(pc, "spared_daemon_roots", lambda _: set())
    monkeypatch.setattr(identity, "process_kernel_birth", lambda _: observed[0])
    monkeypatch.setattr(identity, "observe_process", lambda _: observed)
    pc.record_process(root, pid=pid, cmd=["synthetic"], purpose="synthetic-helper",
                      scope="task", owner_task_id=PRED)
    owner_set = owned_shutdown.owned_processes_path(root)
    [old_copy] = json.loads(owner_set.read_bytes())["records"].values()

    observed = (new, True)
    with monkeypatch.context() as publish:
        if case != "other-tree":
            publish.setattr(owned_shutdown, "_update", lambda *_a, **_kw: False)
        if case not in {"stale-last", "torn-pending", "other-tree"}:
            publish.setattr(owned_shutdown, "_write_pending", lambda *_a, **_kw: False)
        new_row = pc.record_process(drive, pid=pid, cmd=["synthetic"], purpose="synthetic-helper",
                                    scope="task", owner_task_id=writer)
    ledger = pc.ledger_path(drive)
    assert json.loads(ledger.read_bytes()) == new_row and new_row["kernel_birth"] == new
    files, pending, original = _writer_copies(case, root, ledger, old_copy, new_row)
    if case == "foreign-prefix":
        # Valid-looking matching live row, but outside the configured root.
        foreign_ledger = pc.ledger_path(root.parent / "data-neighbor" / layout)
        foreign_ledger.parent.mkdir(parents=True)
        foreign_ledger.write_text(json.dumps(new_row) + "\n", encoding="utf-8")
        files.append(foreign_ledger)
    elif case == "case-alias-settled":
        assert pc.ledger_path(alias / layout).samefile(ledger)
        observed = (None, False)

    saved = {p: p.read_bytes() for p in [*files, *pending]}
    initially_held = case not in {"other-tree", "case-alias-settled"}
    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] is initially_held, ack
    successor = ack["successor_task_id"]
    expected_reset = {
        "stale-last": ["processes_unconfirmed:1"],
        "other-tree": ["processes_unconfirmed:1"],
        "case-alias-settled": [],
    }.get(case, ["process_custody_unknown"])
    assert state_initialization._process_blockers(root) == expected_reset

    if initially_held:
        held = _held(workers, ack)
        if case in {"torn-pending", "foreign-prefix"}:
            assert [b["kind"] for b in ack["blockers"]] == ["process_custody_unreadable"]
            refusal = queue.resume_budget_paused_task(successor)
            assert refusal["error"] == "predecessor_writers_unsettled", refusal
            assert [b["kind"] for b in refusal["blockers"]] == ["process_custody_unreadable"]
            assert refusal["message"].endswith("its custody record could not be read")
            assert "action" not in refusal and "acceptable_unknown" not in refusal
        else:
            assert ack["blockers"] == [{"kind": "owned_process", "task_id": writer, "pid": pid}]
        assert recheck_held_continuations() == [] and not _selections(root, successor)
        assert _held(workers, ack) is held

        if case == "foreign-prefix":
            assert {p: p.read_bytes() for p in saved} == saved
            assert not ledger.exists()
            return
        if case == "torn-pending":
            [torn] = pending
            assert torn.read_bytes() == saved[torn]
            torn.write_bytes(original)
            saved[torn] = original
            # Same live OS facts; repairing the copy changes the reason, not the hold.
            refusal = queue.resume_budget_paused_task(successor)
            assert refusal["blockers"] == [{"kind": "owned_process", "task_id": writer, "pid": pid}]
            assert refusal["action"] == "wait_or_stop_the_previous_work"
            assert recheck_held_continuations() == [] and not _selections(root, successor)

        observed = (None, False)
        if case in {"ledger-only", "relative-ledger"}:
            ledger.write_bytes(b"{\n")
            assert recheck_held_continuations() == [] and not _selections(root, successor)
            assert _held(workers, ack) is held and ledger.read_bytes() == b"{\n"
            ledger.write_bytes(saved[ledger])
        assert recheck_held_continuations() == [successor]
        assert held["_resume_selection"]["selected_by"] == "reconciliation"

    observed = (None, False)
    assert state_initialization._process_blockers(root) == []
    [row] = workers.PENDING
    assert row["id"] == successor and budget_hold_fact(row) is None and recheck_held_continuations() == []
    assert len(_selections(root, successor)) == int(initially_held)
    assert {p: p.read_bytes() for p in saved} == saved
    if case in {"stale-last", "torn-pending"}:
        assert not ledger.exists()


def test_attributed_marked_launch_custody_damage_is_not_unknown_exit(tmp_path, monkeypatch):
    from ouroboros import owned_shutdown, process_census, process_scope
    from ouroboros import process_custody as pc
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    pid, birth = 41001, "darwin-start:1704067200.000001"
    marker = process_census.LAUNCH_SCOPE_PREFIX + "a" * 32
    monkeypatch.setattr(pc, "IS_WINDOWS", False)
    monkeypatch.setattr(pc, "process_group_id", lambda _: 0)
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: {})
    monkeypatch.setattr(pc, "spared_daemon_roots", lambda _: set())
    monkeypatch.setattr(process_census, "birth_text", lambda _: birth)
    launch = pc.record_process(tmp_path, pid=pid, cmd=["synthetic"], purpose="service:synthetic",
                               scope="task", owner_task_id=PRED, scope_marker=marker)

    def observe(targets, *, spared):
        [target] = targets
        assert (target["pid"], target["birth"], target["markers"]) == (pid, birth, [marker])
        return {target["key"]: "settled"}

    monkeypatch.setattr(process_scope, "observe_owned_processes", observe)
    owner_set = owned_shutdown.owned_processes_path(tmp_path)
    ledger = pc.ledger_path(tmp_path)
    [copy] = json.loads(owner_set.read_bytes())["records"].values()
    record_id = pc.custody_record_id(launch)
    assert copy["record_id"] == record_id and copy["owner_task"] == PRED
    pending_dir = owner_set.with_name(owned_shutdown.PENDING_DIRNAME)
    pending_dir.mkdir(exist_ok=True)
    pending = pending_dir / f"{record_id}.{'a' * 32}.json"
    pending.write_bytes(b"{")
    saved = {p: p.read_bytes() for p in (owner_set, ledger, pending)}

    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"], ack
    held = _held(workers, ack)
    [blocker] = ack["blockers"]
    assert (blocker["kind"], blocker["task_id"], blocker["pid"]) == ("process_custody_unreadable", PRED, pid)
    refusal = queue.resume_budget_paused_task(held["id"])
    assert [b["kind"] for b in refusal["blockers"]] == ["process_custody_unreadable"]
    assert refusal["message"].endswith("its custody record could not be read")
    assert "action" not in refusal and "acceptable_unknown" not in refusal
    assert recheck_held_continuations() == [] and not _selections(tmp_path, held["id"])
    assert {p: p.read_bytes() for p in saved} == saved

    pending.write_text(json.dumps(copy), encoding="utf-8")
    assert recheck_held_continuations() == [held["id"]]
    assert recheck_held_continuations() == [] and len(_selections(tmp_path, held["id"])) == 1
    assert owner_set.read_bytes() == saved[owner_set] and ledger.read_bytes() == saved[ledger]


def test_scanner_session_writers_recheck_by_a_measured_group(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import platform_layer as pl
    from ouroboros import process_custody as pc
    from ouroboros import process_identity as identity
    from ouroboros import skill_publish_scanner as scanner
    from supervisor.continuation_admission import admit_continuation, recheck_held_continuations
    from supervisor.events_budget import budget_hold_fact

    if pl.IS_WINDOWS:
        pytest.skip("POSIX session leaders only")
    _, _, workers = _install_queue(tmp_path, monkeypatch)
    _interrupted(tmp_path, PRED)
    pids = (41001, 41002, 41003)
    assigned = iter(pids)
    groups = dict(zip(pids, pids))
    monkeypatch.setattr(pc, "process_group_id", groups.__getitem__)
    monkeypatch.setattr(pl, "process_group_id", groups.__getitem__)
    monkeypatch.setattr(pc, "process_fingerprint", lambda *_: {})
    monkeypatch.setattr(identity, "process_kernel_birth",
                        lambda pid: "12345." + "a" * 32 if pid == pids[1] else None)
    monkeypatch.setattr(identity, "observe_process",
                        lambda pid: ("12345." if pid == pids[1] else None, None))
    args = {"drive_root": tmp_path, "scope": "task", "owner_task_id": PRED, "timeout_sec": 1}
    binary, report = tmp_path / "scanner", tmp_path / "report.json"
    report.write_bytes(b"[]")

    def popen(cmd, **kwargs):
        assert kwargs.get("start_new_session") is True
        payload = scanner.BETTERLEAKS_VERSION.encode() if cmd[1] == "version" else b"{}"
        return SimpleNamespace(pid=next(assigned), returncode=0, wait=lambda **_: 0,
                               communicate=lambda **_: (payload, b""))

    def no_signal(*_args, **_kwargs):
        pytest.fail("synthetic scanner must never be signalled")

    with monkeypatch.context() as spawn:
        spawn.setattr(pc.subprocess, "Popen", popen)
        spawn.setattr(pc, "kill_process_tree", no_signal)
        spawn.setattr(scanner, "kill_process_tree", no_signal)
        status, _ = scanner._probe_scanner_contract(
            scanner.ScannerExecutable(binary, "fixture"), cwd=tmp_path, config_path=tmp_path / "config",
            honor_inline_allowances=True, **args)
        assert status == ""
        assert scanner._run_detect(
            binary, projection=tmp_path / "projection", config_path=tmp_path / "config",
            ignore_path=tmp_path / "ignore", report_path=report, path_map={}, ignore_inline_allowances=False,
            **args) == ("", [])

    ledger = pc.ledger_path(tmp_path)
    saved = ledger.read_bytes()
    ack = admit_continuation(PRED, action_nonce=NONCE)
    assert ack["ok"] and ack["held"] and len(ack["blockers"]) == len(pids), ack
    row = _held(workers, ack)
    groups.update(dict.fromkeys(pids, 0))  # no getpgid result cannot release the same row
    assert recheck_held_continuations() == []
    assert budget_hold_fact(row)["blockers"] == ack["blockers"]
    groups.update(dict.fromkeys(pids, 42002))
    from ouroboros import server_maintenance as sm

    busy = threading.Lock()
    monkeypatch.setattr(sm, "_CUSTODY_SWEEP_LOCK", busy)
    with busy:
        assert DUTY in _tick(monkeypatch, run=(DUTY,), custody_due=True)
        assert budget_hold_fact(row) is None and busy.locked()
    assert recheck_held_continuations() == [] and len(_selections(tmp_path, row["id"])) == 1
    assert ledger.read_bytes() == saved
