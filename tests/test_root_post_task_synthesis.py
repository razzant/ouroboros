"""The root post-task synthesis phase of ``ouroboros.agent_task_pipeline``.

Split out of ``tests/test_agent_task_pipeline.py`` when that module was divided
by theme; every moved block is verbatim. Covers the durable
`root_phase_checkpoint` state machine and its exact-subtree cost
reconciliation, startup recovery of pending/indeterminate synthesis, the
shared pre-synthesis usage snapshot taken once before worker dispatch, and
that snapshot reaching (or staying out of) the free facts row and the
reflection prompt; and that the retired dialogue writer leaves no trace in the
phase: the frozen legacy dialogue files stay byte-identical and no Light call
is bought for the dialogue or the scratchpad (#918: only the mind's fold
rewrites it); the one memory call left, the fallback draft of one unit, is made
only while consciousness is off.
"""

from tests import _dialogue as dialogue_test

import json
from types import SimpleNamespace

import pytest

import ouroboros.agent_task_pipeline as pipeline
from ouroboros import obligations, project_naming
from ouroboros.task_results import load_task_result, write_task_result
from tests._post_task_synthesis import _charge, _end, _rows, room as _room

room = _room


def test_root_phase_checkpoint_is_durable_and_completion_is_idempotent(tmp_path):
    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    task = {"id": "root-checkpoint", "root_task_id": "root-checkpoint", "type": "task"}
    trace = {
        "tool_calls": [],
        "reasoning_notes": [],
        "root_phase_checkpoint": {
            "phase": "task_acceptance",
            "status": "pass",
            "pass_index": 1,
            "post_task_synthesis": "pending_once",
        },
    }
    pipeline._store_task_result(
        env, task, "done", {"rounds": 1, "cost": 0.0}, trace,
    )
    stored = pipeline.load_task_result(tmp_path, "root-checkpoint")
    assert stored["root_phase_checkpoint"]["post_task_synthesis"] == "pending_once"
    pipeline._set_root_post_task_checkpoint(env, task, "completed")
    assert pipeline._root_post_task_already_completed(env, task) is True

    # A repeated result materialization must preserve the terminal phase marker.
    pipeline._store_task_result(
        env, task, "done again", {"rounds": 1, "cost": 0.0}, trace,
    )
    stored = pipeline.load_task_result(tmp_path, "root-checkpoint")
    assert stored["root_phase_checkpoint"]["post_task_synthesis"] == "completed"

    degraded_task = {"id": "root-degraded", "root_task_id": "root-degraded"}
    pipeline.write_task_result(
        tmp_path, "root-degraded", pipeline.STATUS_COMPLETED,
        root_phase_checkpoint={"post_task_synthesis": "degraded"},
    )
    assert pipeline._root_post_task_already_completed(env, degraded_task) is True


def test_root_checkpoint_reconciles_exact_subtree_and_late_namer_cost(tmp_path):
    from ouroboros import usage_accounting as accounting

    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    task = {
        "id": "root-cost", "root_task_id": "root-cost", "type": "task",
        "budget_drive_root": str(tmp_path),
    }
    pipeline.write_task_result(
        tmp_path, "root-cost", pipeline.STATUS_COMPLETED,
        root_task_id="root-cost", accounted_upper_bound_usd=99.0, cost_final=True,
        root_phase_checkpoint={"post_task_synthesis": "running"},
    )

    def settle(task_id, cost):
        reservation = accounting.reserve_attempt(accounting.AttemptRequest(
            model="openai/gpt-5.2", provider="openai", reservation_usd=cost,
            drive_root=tmp_path, task_id=task_id, root_task_id="root-cost",
            global_limit_usd=10.0, root_limit_usd=10.0,
        ))
        accounting.mark_dispatched(reservation)
        accounting.settle_attempt(reservation, {}, cost_usd=cost, cost_final=True)

    settle("root-cost", 1.0)
    settle("abnormal-child", 2.0)
    pipeline._set_root_post_task_checkpoint(env, task, "completed")
    stored = pipeline.load_task_result(tmp_path, "root-cost")
    assert stored["accounted_upper_bound_usd"] == 1.0
    assert stored["accounted_upper_bound_usd_with_children"] == 3.0
    assert stored["cost_final"] is True
    assert stored["cost_with_children_partial"] is False

    settle("root-cost", 0.25)
    pipeline._set_root_post_task_checkpoint(env, task, "refresh")
    stored = pipeline.load_task_result(tmp_path, "root-cost")
    assert stored["root_phase_checkpoint"]["post_task_synthesis"] == "completed"
    assert stored["accounted_upper_bound_usd"] == 1.25
    assert stored["accounted_upper_bound_usd_with_children"] == 3.25


# A Project naming charge can arrive on either side of the root's ending (#6936).
def _expect_no_write(root, tid):
    before = load_task_result(root, tid, strict=True, signed=True)
    project_naming._refresh_root_cost_after_naming(root, tid)
    assert load_task_result(root, tid, strict=True, signed=True) == before


@pytest.mark.parametrize("running", [False, True], ids=["absent", "running"])
def test_naming_before_the_answer_leaves_the_executor_its_first_ending(room, running):
    root, tid = room.root, "seeds"
    if running:
        write_task_result(root, tid, "running", task_attempt=1, project_id="garden", chat_id=room.chat)
    _expect_no_write(root, tid)
    assert not room.sent and not dialogue_test.chat_rows(root)

    row = _end(root, tid, _attempt=1, project_id="garden", chat_id=room.chat)
    assert row["status"] == "completed" and row["result"] == "Harvested."
    assert row["root_phase_checkpoint"] == {"post_task_synthesis": "pending_once", "project_result": None}
    assert tid in obligations.members(root, "synthesis") and tid in obligations.members(root, "project_letters")


@pytest.mark.parametrize("phase", ["pending_once", "running", "paused"])
def test_naming_cannot_rewrite_an_open_phase(room, phase):
    root, tid = room.root, "sprouts"
    row = _end(root, tid, project_id="garden", chat_id=room.chat)
    checkpoint = {**row["root_phase_checkpoint"], "post_task_synthesis": phase}
    if phase == "paused":
        checkpoint["post_task_pause"] = {"payload_ref": {"sha256": "kept"}}
    write_task_result(root, tid, row["status"], root_phase_checkpoint=checkpoint)
    _expect_no_write(root, tid)
    assert tid in obligations.members(root, "synthesis") and not room.sent and not _rows()


@pytest.mark.parametrize("phase", ["completed", "degraded"])
def test_late_naming_refreshes_the_settled_cost_only(room, phase):
    root, tid = room.root, "peas"
    _end(root, tid, project_id="garden", chat_id=room.chat)
    before = pipeline._set_root_post_task_checkpoint(
        SimpleNamespace(drive_root=root), {"id": tid}, phase, strict=True)
    _charge(root, tid)
    project_naming._refresh_root_cost_after_naming(root, tid)
    row = load_task_result(root, tid, strict=True)
    checkpoint = row["root_phase_checkpoint"]
    assert row["accounted_upper_bound_usd"] == row["accounted_upper_bound_usd_with_children"] == 0.25
    assert checkpoint["accounting"]["accounted_upper_bound_usd"] == 0.25
    assert checkpoint["post_task_synthesis"] == phase
    assert checkpoint["project_result"] == before["root_phase_checkpoint"]["project_result"]
    assert row["canonical_terminal_projection"] == before["canonical_terminal_projection"]
    assert len(room.sent) == len(_rows()) == 1


def test_retry_root_checkpoint_preserves_logical_subtree_cost(tmp_path):
    from ouroboros import usage_accounting as accounting

    env = SimpleNamespace(drive_root=tmp_path, repo_dir=tmp_path)
    task = {
        "id": "retry-2",
        "root_task_id": "logical-root",
        "parent_task_id": "",
        "delegation_role": "root",
        "original_task_id": "retry-1",
        "timeout_retry_from": "retry-1",
        "budget_drive_root": str(tmp_path),
    }
    assert pipeline._is_root_post_task(task) is True
    assert pipeline._is_root_post_task({
        **task,
        "timeout_retry_from": "different-attempt",
    }) is False
    pipeline.write_task_result(
        tmp_path,
        "retry-2",
        pipeline.STATUS_COMPLETED,
        **{key: value for key, value in task.items() if key != "id"},
        root_phase_checkpoint={"post_task_synthesis": "running"},
    )

    def settle(task_id, cost):
        reservation = accounting.reserve_attempt(accounting.AttemptRequest(
            model="openai/gpt-5.2",
            provider="openai",
            reservation_usd=cost,
            drive_root=tmp_path,
            task_id=task_id,
            root_task_id="logical-root",
            global_limit_usd=10.0,
            root_limit_usd=10.0,
        ))
        accounting.mark_dispatched(reservation)
        accounting.settle_attempt(
            reservation, {}, cost_usd=cost, cost_final=True,
        )

    settle("logical-root", 1.25)
    settle("retry-2", 0.75)
    pipeline._set_root_post_task_checkpoint(env, task, "completed")

    stored = pipeline.load_task_result(tmp_path, "retry-2")
    assert stored["root_task_id"] == "logical-root"
    assert stored["accounted_upper_bound_usd"] == 0.75
    assert stored["accounted_upper_bound_usd_with_children"] == 2.0
    assert stored["cost_final"] is True


@pytest.mark.parametrize("rounds", [None, 0, 3])
def test_startup_recovery_reuses_pending_root_result_checkpoint(tmp_path, monkeypatch, rounds):
    pipeline.write_task_result(
        tmp_path,
        "recover-root",
        pipeline.STATUS_COMPLETED,
        root_task_id="recover-root",
        objective="finish recovery",
        total_rounds=99,
        **({"loop_outcome": {"usage": {"total_rounds": rounds}}} if rounds is not None else {}),
        accounted_upper_bound_usd=0.25,
        root_phase_checkpoint={
            "phase": "task_acceptance",
            "status": "pass",
            "post_task_synthesis": "pending_once",
        },
    )
    calls = []

    def fake_run(env, task, usage, trace, drive_logs, *, blocking=False,
                 sealed_final=None, **_recovery):
        calls.append((env.drive_root, task, usage, trace, drive_logs, blocking))
        pipeline._record_task_facts(env, task, usage, trace, drive_logs)
        pipeline._set_root_post_task_checkpoint(env, task, "completed")

    monkeypatch.setattr(pipeline, "_run_post_task_processing_async", fake_run)
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path, tmp_path / "repo") == 1
    assert calls[0][1]["id"] == "recover-root"
    assert calls[0][2]["rounds"] == rounds
    assert calls[0][3]["recovered_post_task_synthesis"] is True
    assert calls[0][-1] is False
    [row] = [r for r in dialogue_test.chat_rows(tmp_path) if r.get("summary_kind") == "host_task_facts"]
    assert row["tool_calls"] is None and row["tool_errors"] is None and row["rounds"] == rounds
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path, tmp_path / "repo") == 0


@pytest.mark.parametrize("case", [
    "counted-wait", "measured-zero", "trace-unavailable", "older-counts", "older-lane",
    "no-contract", "withheld", "evolution", "opted-out", "moved-after-finish", "legacy-refresh",
])
def test_split_finish_recovers_its_facts_and_only_its_own_chooser(tmp_path, monkeypatch, case):
    """The dispatch reached attempt 2 but its running mirror never replaced attempt 1."""
    from ouroboros import config, headless, post_task_evolution, projects_registry
    from ouroboros.task_status import execution_owner_record

    root, tid = tmp_path.resolve(), "late-harvest"
    monkeypatch.setattr(config, "DATA_DIR", root)
    monkeypatch.setattr(config, "get_post_task_evolution_enabled", lambda: case != "opted-out")
    monkeypatch.setattr(config, "get_post_task_evolution_cadence", lambda: "every_n:1")
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "pro")
    monkeypatch.setattr(pipeline, "in_worker_process", lambda: True)
    monkeypatch.setattr("ouroboros.llm.LLMClient", object)
    drafts, choices = [], []
    monkeypatch.setattr(pipeline, "_run_memory_fallback_draft", lambda env, *_: drafts.append(env.drive_root))
    monkeypatch.setattr(post_task_evolution, "_decide_promotion",
                        lambda env, view, sealed, _: choices.append((env.drive_root, view, sealed)))
    room = projects_registry.create_project(root, "garden")
    drive = headless.prepare_task_drive(root, tid, "empty")
    task = {"id": tid, "root_task_id": tid, "type": "evolution" if case == "evolution" else "task",
            "chat_id": room["chat_id"], "project_id": room["id"], "text": "Private project request",
            "drive_root": str(drive), "budget_drive_root": str(root), "_attempt": 2, "_phase_generation": "retry",
            "metadata": {"work_kind": "owner", "private": "Project context"},
            "task_contract": {"disabled_tools": ["toggle_evolution"] if case == "withheld" else []}}
    if case == "moved-after-finish":
        task.update(project_id="", chat_id=1)
    pipeline.write_task_result(root, tid, "interrupted", task_attempt=1, admitted_dispatch_attempt=2,
                               child_drive_root=str(drive), project_id=task["project_id"], chat_id=task["chat_id"])
    obligations.drive_started(root, task)
    task["_execution_owner"] = execution_owner_record(root, task, "pooled")
    pipeline.write_task_result(drive, tid, "running", task_attempt=2, execution_owner=task["_execution_owner"])
    calls = [{"tool": "tell_task"}, {"tool": "read_file", "is_error": True, "status": "timeout",
                                      "wait_ended_invocation_id": "wait-2"},
             {"tool": "finish_task", "completion_control": True}]
    trace = {"tool_calls": [] if case == "measured-zero" else calls,
             "loop_evidence_unavailable": case == "trace-unavailable"}
    events = []
    pipeline.emit_task_results(SimpleNamespace(drive_root=drive, repo_dir=root), None, None, events, task,
                               "Harvested.", {"rounds": 3}, trace, 0.0, drive / "logs")
    assert pipeline.load_task_result(root, tid)["task_attempt"] == 1 and not drafts and not choices
    [live] = [event for event in events if event["type"] == "task_metrics"]
    copied = headless.copy_child_task_result(root, task)
    assert (copied["task_attempt"], copied["status"], copied["root_phase_checkpoint"]["post_task_synthesis"]) == (
        2, "completed", "pending_once")
    if case == "older-counts":
        observations = copied["completion_observations"]
        observations["tool_metrics"]["task_attempt"] = 1
        pipeline.write_task_result(root, tid, "completed", completion_observations=observations)
    elif case == "older-lane":
        copied["loop_outcome"]["split_project"]["task_attempt"] = 1
        pipeline.write_task_result(root, tid, "completed", loop_outcome=copied["loop_outcome"])
    elif case == "no-contract":
        pipeline.write_task_result(root, tid, "completed", task_contract=None)
    elif case == "moved-after-finish":
        projects_registry.bind_task_to_project(root, tid, room["id"], origin={"absent": "system"})
    elif case == "legacy-refresh":
        pipeline.write_task_result(root, tid, "completed", root_phase_checkpoint={
            **copied["root_phase_checkpoint"], "post_task_synthesis": "refresh"})

    # Only make the worker synchronous. Keep the real claim, facts writer, cadence and terminal checkpoint.
    dispatch = pipeline._run_post_task_processing_async
    monkeypatch.setattr(pipeline, "_run_post_task_processing_async",
                        lambda *a, **kw: dispatch(*a, **{**kw, "blocking": True}))
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 1
    assert pipeline.recover_pending_root_post_task_synthesis(root) == 0
    phase = pipeline.load_task_result(root, tid)["root_phase_checkpoint"]
    facts = [row for row in dialogue_test.chat_rows(root) if row.get("summary_kind") == "host_task_facts"]
    counter = root / "state" / "post_task_evolution_counter.json"
    if case == "legacy-refresh":
        assert phase["post_task_stop_reason"] == "legacy_refresh_indeterminate"
        assert not facts and not drafts and not choices and not counter.exists()
        return
    assert phase["post_task_synthesis"] == "completed" and drafts == [root]
    [row] = facts
    assert row["task_attempt"] == 2 and row["rounds"] == 3
    keys = ("tool_calls", "tool_errors", "routing_tool_calls", "completion_tool_calls", "tool_call_counts")
    if case in ("trace-unavailable", "older-counts"):
        assert all(row[key] is None for key in keys) and "wait_ended_invocation_ids" not in row
    else:
        assert all(row[key] == live[key] for key in keys)
        if case == "measured-zero":
            assert (row["tool_calls"], row["tool_errors"], row["tool_call_counts"]) == (0, 0, {})
        else:
            assert tuple(row[key] for key in keys[:4]) == (3, 1, 1, 1)
            assert row["wait_ended_invocation_ids"] == ["wait-2"]
    if case in ("older-lane", "no-contract", "withheld", "evolution", "opted-out", "moved-after-finish"):
        assert not choices and not counter.exists()
    else:
        assert json.loads(counter.read_text())["n"] == 1
        [(target, view, sealed)] = choices
        assert target == root and view["metadata"] == {"work_kind": "owner", "globalized_from_project_task": True}
        assert not {"project_id", "text", "workspace_root"}.intersection(view)
        assert "Private project request" not in json.dumps(view) and sealed["final_result_text"] == "Harvested."


def test_startup_recovery_never_replays_indeterminate_paid_post_task_phase(tmp_path, monkeypatch):
    pipeline.write_task_result(
        tmp_path,
        "crashed-root",
        pipeline.STATUS_COMPLETED,
        root_task_id="crashed-root",
        root_phase_checkpoint={
            "phase": "task_acceptance",
            "status": "pass",
            "post_task_synthesis": "running",
        },
    )
    paid_replays = []
    monkeypatch.setattr(
        pipeline,
        "_run_post_task_processing_async",
        lambda *args, **kwargs: paid_replays.append((args, kwargs)),
    )

    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path, tmp_path / "repo") == 1
    assert paid_replays == []
    stored = pipeline.load_task_result(tmp_path, "crashed-root")
    checkpoint = stored["root_phase_checkpoint"]
    assert checkpoint["post_task_synthesis"] == "degraded"
    assert checkpoint["post_task_stop_reason"] == "restart_indeterminate_running"
    assert pipeline.recover_pending_root_post_task_synthesis(tmp_path, tmp_path / "repo") == 0


def test_periodic_orphan_reconcile_does_not_degrade_live_post_task_synthesis(tmp_path):
    from ouroboros.task_status import reconcile_orphaned_running_tasks

    pipeline.write_task_result(
        tmp_path,
        "live-synthesis",
        pipeline.STATUS_COMPLETED,
        root_task_id="live-synthesis",
        root_phase_checkpoint={
            "phase": "task_acceptance",
            "status": "pass",
            "post_task_synthesis": "running",
        },
    )

    assert reconcile_orphaned_running_tasks(tmp_path) == 0
    stored = pipeline.load_task_result(tmp_path, "live-synthesis")
    assert stored["root_phase_checkpoint"]["post_task_synthesis"] == "running"


def test_root_synthesis_uses_one_shared_nonfinal_subtree_cost_snapshot(tmp_path, monkeypatch):
    import ouroboros.memory as memory_mod
    import ouroboros.post_task_evolution as post_task_evolution
    import ouroboros.usage_accounting as accounting
    import ouroboros.llm as llm_mod

    reads = []
    order = []
    snapshots = []

    def fake_breakdown(root, *, root_task_id="", task_id="", custody_root=None, include_custody=False):
        assert custody_root == tmp_path
        assert include_custody is True
        order.append("snapshot")
        reads.append((root, root_task_id, task_id))
        return {
            "accounted_usd": 4.75,
            "reserved_usd": 1.5,
            "unresolved_upper_bound_usd": 0.75,
            "unknown_unmetered": 2,
            "integrity_degraded": False,
        }

    monkeypatch.setattr(accounting, "usage_breakdown", fake_breakdown)
    monkeypatch.setattr(llm_mod, "LLMClient", lambda: object())
    monkeypatch.setattr(memory_mod, "Memory", lambda **_kwargs: object())
    monkeypatch.setattr(
        pipeline, "_run_memory_fallback_draft",
        lambda *args, **kwargs: order.append("memory_fallback_draft"),
    )
    monkeypatch.setattr(
        pipeline,
        "_record_task_facts",
        lambda _env, _task, usage, *_args, **_kwargs: (
            order.append("facts"), snapshots.append(usage)
        ),
    )
    monkeypatch.setattr(post_task_evolution, "maybe_promote", lambda *args, **kwargs: order.append("promotion"))
    monkeypatch.setattr(pipeline, "_set_root_post_task_checkpoint",
                        lambda _env, _task, status, **kwargs: {"root_phase_checkpoint": {"post_task_synthesis": status}})

    env = SimpleNamespace(
        repo_dir=tmp_path,
        drive_root=tmp_path,
        drive_path=lambda rel: tmp_path / rel,
    )
    pipeline._run_post_task_processing_async(
        env,
        {
            "id": "root-synthesis",
            "root_task_id": "root-synthesis",
            "budget_drive_root": str(tmp_path),
        },
        {"rounds": 8, "cost": 1.25},
        {"tool_calls": [], "reasoning_notes": []},
        tmp_path / "logs",
        blocking=True,
    )

    assert reads == [(tmp_path, "root-synthesis", "")]
    assert order == ["snapshot", "facts", "memory_fallback_draft", "promotion"]
    assert len(snapshots) == 1
    snapshot = snapshots[0]
    assert snapshot["accounted_upper_bound_usd_with_children"] == 4.75
    assert snapshot["reserved_usd"] == 1.5
    assert snapshot["unresolved_upper_bound_usd"] == 0.75
    assert snapshot["unknown_unmetered"] == 2
    assert snapshot["ledger_integrity"] == "ok"
    assert snapshot["cost_final"] is False
    assert snapshot["cost_with_children_partial"] is True


def test_nonblocking_post_task_snapshot_precedes_worker_dispatch(tmp_path, monkeypatch):
    import ouroboros.usage_accounting as accounting

    order = []
    worker_targets = []

    monkeypatch.setattr(
        accounting,
        "usage_breakdown",
        lambda *_args, **_kwargs: order.append("snapshot") or {
            "accounted_usd": 1.0,
            "reserved_usd": 0.0,
            "unresolved_upper_bound_usd": 0.0,
            "unknown_unmetered": 0,
            "integrity_degraded": False,
        },
    )
    monkeypatch.setattr(pipeline, "_set_root_post_task_checkpoint",
                        lambda _env, _task, status, **kwargs: {"root_phase_checkpoint": {"post_task_synthesis": status}})

    class DeferredThread:
        def __init__(self, *, target, args=(), daemon):
            assert order == ["snapshot"]
            assert daemon is True
            worker_targets.append((target, args))

        def start(self):
            order.append("thread_start")

    monkeypatch.setattr(pipeline.threading, "Thread", DeferredThread)
    env = SimpleNamespace(
        repo_dir=tmp_path,
        drive_root=tmp_path,
        drive_path=lambda rel: tmp_path / rel,
    )

    pipeline._run_post_task_processing_async(
        env,
        {
            "id": "async-root",
            "root_task_id": "async-root",
            "budget_drive_root": str(tmp_path),
        },
        {"cost": 0.5},
        {},
        tmp_path / "logs",
    )

    assert order == ["snapshot", "thread_start"]
    assert len(worker_targets) == 1
    with pipeline._POST_TASK_SYNTHESIS_LOCK:
        pipeline._POST_TASK_SYNTHESIS_INFLIGHT.pop(
            (str(tmp_path.resolve(strict=False)), "async-root"), None
        )


def test_pre_synthesis_cost_failure_is_unavailable_not_zero(tmp_path, monkeypatch):
    import ouroboros.usage_accounting as accounting

    monkeypatch.setattr(
        accounting,
        "usage_breakdown",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("ledger unavailable")),
    )
    env = SimpleNamespace(drive_root=tmp_path)
    snapshot = pipeline._pre_synthesis_usage_snapshot(
        env,
        {"id": "root", "root_task_id": "root", "budget_drive_root": str(tmp_path)},
        {"rounds": 2, "cost": 1.0},
    )

    assert snapshot["accounted_upper_bound_usd_with_children"] is None
    assert snapshot["reserved_usd"] is None
    assert snapshot["unresolved_upper_bound_usd"] is None
    assert snapshot["unknown_unmetered"] is None
    assert snapshot["ledger_integrity"] == "unavailable"
    assert pipeline._summary_row_cost_fields(snapshot)["accounted_upper_bound_usd_with_children"] is None


def _capture_facts_row(tmp_path, usage, *, task_overrides=None):
    """The shared snapshot reaches the free facts row's flat fields."""
    drive_logs = tmp_path / "logs"
    drive_logs.mkdir(parents=True, exist_ok=True)
    task = {
        "id": "root-synthesis-prompt",
        "root_task_id": "root-synthesis-prompt",
        "type": "task",
        "text": "Inspect the shared cost snapshot",
        "drive_root": str(tmp_path),
    }
    task.update(task_overrides or {})
    trace = {
        "tool_calls": [{
            "tool": "run_command",
            "status": "error",
            "is_error": True,
            "result": "TOOL_ERROR: synthetic facts-row trigger",
        }],
        "reasoning_notes": [],
    }

    pipeline._record_task_facts(
        env=None,
        task=task,
        usage=usage,
        llm_trace=trace,
        drive_logs=drive_logs,
    )
    [row] = dialogue_test.log_rows(drive_logs / "chat.jsonl")
    return row


def test_shared_cost_snapshot_reaches_the_facts_row(tmp_path):
    snapshot = {
        "rounds": 8,
        "cost": 1.25,
        "accounted_upper_bound_usd_with_children": 4.75,
        "reserved_usd": 1.5,
        "unresolved_upper_bound_usd": 0.75,
        "unknown_unmetered": 2,
        "ledger_integrity": "ok",
        "cost_snapshot_at": "2026-07-15T12:34:56+00:00",
        "cost_final": False,
        "cost_with_children_partial": True,
        "cost_accounting_status": "available",
        "reason_code": "child_results_deferred",
        "outcome_axes": {
            "execution": {"status": "degraded"},
            "objective": {"status": "best_effort"},
            "review": {"status": "degraded"},
        },
    }

    row = _capture_facts_row(tmp_path, snapshot)
    for key in ("accounted_upper_bound_usd_with_children", "reserved_usd", "unresolved_upper_bound_usd",
                "unknown_unmetered", "cost_final", "cost_with_children_partial", "cost_accounting_status"):
        assert row[key] == snapshot[key], key
    assert row["reason_code"] == "child_results_deferred"
    assert row["outcome_axes"]["execution"]["status"] == "degraded"


def test_unavailable_cost_snapshot_is_null_not_zero_in_the_facts_row(tmp_path):
    snapshot = {
        "rounds": 8,
        "cost": 1.25,
        "accounted_upper_bound_usd_with_children": None,
        "reserved_usd": None,
        "unresolved_upper_bound_usd": None,
        "unknown_unmetered": None,
        "ledger_integrity": "unavailable",
        "cost_snapshot_at": "2026-07-15T12:35:00+00:00",
        "cost_final": False,
        "cost_with_children_partial": True,
        "cost_accounting_status": "unavailable",
    }

    row = _capture_facts_row(tmp_path, snapshot)
    for field in (
        "accounted_upper_bound_usd_with_children",
        "reserved_usd",
        "unresolved_upper_bound_usd",
        "unknown_unmetered",
    ):
        assert row[field] is None, field
    assert row["cost_accounting_status"] == "unavailable"


def test_child_legacy_usage_does_not_claim_a_subtree_snapshot(tmp_path):
    row = _capture_facts_row(
        tmp_path,
        {"rounds": 8, "cost": 1.25},
        task_overrides={
            "id": "child-synthesis-prompt",
            "root_task_id": "root-synthesis-prompt",
            "parent_task_id": "root-synthesis-prompt",
            "delegation_role": "subagent",
        },
    )

    assert "accounted_upper_bound_usd_with_children" not in row and "cost_snapshot_at" not in row


# --- the retired dialogue writer: a root's post-phase buys no dialogue Light call ---------------

class _RecordingLight:
    """Every Light send of the post-task phase, answered with prose."""

    prompts: list = []

    def __init__(self, *_args, **_kwargs):
        pass

    def chat(self, *, messages, **_kwargs):
        prompt = str(messages[0]["content"])
        type(self).prompts.append(prompt)
        usage = {"prompt_tokens": 3, "completion_tokens": 2, "cost": 0.0}
        return {"content": "I understand this run."}, usage


def _frozen_dialogue_install(root):
    """A data root the old writer would have consolidated: 250 chat rows past a frozen cursor,
    frozen legacy blocks, an identity, and a scratchpad past the retired compression threshold."""
    from ouroboros.memory import Memory

    (root / "logs").mkdir(parents=True, exist_ok=True)
    (root / "memory").mkdir(parents=True, exist_ok=True)
    with (root / "logs" / "chat.jsonl").open("w", encoding="utf-8") as handle:
        for index in range(250):
            handle.write(json.dumps({"ts": f"2026-09-01T{index // 60:02d}:{index % 60:02d}:00Z", "chat_id": 1,
                                     "direction": "in" if index % 2 else "out",
                                     "text": f"DIALOGUE-ROW-{index} owner and I discussed the plan."}) + "\n")
    blocks = [{"ts": "2026-08-31T00:00:00Z", "type": "summary", "range": "2026-08-31", "message_count": 40,
               "content": "### Block\nA legacy retelling of earlier dialogue."}]
    (root / "memory" / "dialogue_blocks.json").write_text(json.dumps(blocks), encoding="utf-8")
    (root / "memory" / "dialogue_meta.json").write_text(
        json.dumps({"last_consolidated_offset": 40, "pending_knowledge_nominations": []}), encoding="utf-8")
    (root / "memory" / "identity.md").write_text("I am Ouroboros. " * 20, encoding="utf-8")
    memory = Memory(root)
    for index in range(4):
        memory.append_scratchpad_block(f"note-{index}-" + (chr(97 + index) * 8_000), source=f"task-{index}")
    return memory


def test_root_post_phase_keeps_frozen_dialogue_memory_and_buys_no_dialogue_light_call(tmp_path, monkeypatch):
    """After N root tasks the frozen ``dialogue_blocks.json``/``dialogue_meta.json`` are byte-identical
    and no Light send carries the dialogue (the guard: the writer and its stage are gone), nor the
    scratchpad: its post-task pass is retired too (#918), so its blocks stay exactly as written until the
    mind folds them. An errored root buys no reflection and no Pattern Register rewrite any more. The
    install's chronicle is not active, so the fallback draft has nothing to read; its conditional sides
    are pinned below."""
    import ouroboros.llm as llm_mod
    import ouroboros.post_task_evolution as post_task_evolution

    from ouroboros import consolidator, context_fit
    from ouroboros.capability_evidence import CapabilityEvidence

    monkeypatch.setattr(consolidator, "_consolidation_route", lambda: ("test/model", False))
    monkeypatch.setattr(context_fit, "resolve_context_fit_route", lambda task, *, allow_fetch: (
        {"model": task["model"], "provider": "openrouter"},
        CapabilityEvidence(1_000_000, "confirmed", "test", "route-test", model=task["model"], provider="openrouter")))
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_, **_kw: 1.0)
    monkeypatch.setattr(_RecordingLight, "prompts", [])
    monkeypatch.setattr(llm_mod, "LLMClient", _RecordingLight)
    monkeypatch.setattr(post_task_evolution, "maybe_promote", lambda *_args, **_kwargs: None)
    memory = _frozen_dialogue_install(tmp_path)
    frozen = {name: (tmp_path / "memory" / name).read_bytes() for name in ("dialogue_blocks.json", "dialogue_meta.json")}
    scratch_before = memory.load_scratchpad_blocks()
    env = SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, drive_path=lambda rel: tmp_path / rel)
    trace = {"tool_calls": [{"tool": "run_command", "status": "error", "is_error": True,
                             "result": "TOOL_ERROR: a failure the old reflection admitted"}], "reasoning_notes": []}
    roots = [f"root-{index}" for index in range(3)]
    for task_id in roots:
        task = {"id": task_id, "root_task_id": task_id, "type": "task", "chat_id": 1,
                "text": f"Finish the work of {task_id}", "drive_root": str(tmp_path)}
        pipeline._store_task_result(env, task, "Done.", {"rounds": 3, "cost": 0.0}, trace)
        pipeline._run_post_task_processing_async(env, task, {"rounds": 3, "cost": 0.0}, trace,
                                                 tmp_path / "logs", blocking=True)

    # The guard: nothing of the dialogue was sent to Light, and the frozen files never changed.
    prompts = _RecordingLight.prompts
    assert not [prompt for prompt in prompts if "DIALOGUE-ROW-" in prompt]
    assert not [prompt for prompt in prompts if "Messages to summarize" in prompt or "Compare this draft memory" in prompt]
    assert {name: (tmp_path / "memory" / name).read_bytes() for name in frozen} == frozen
    events = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not [row for row in events if row.get("type") in {"chat_block_consolidation", "consolidation_skipped_locked"}]
    # No Light send exists at all: no scratchpad pass (#918), no reflection, no Pattern Register
    # rewrite, whatever the trace's errors; the blocks are byte-for-byte what was written, and every
    # phase completed.
    assert prompts == []
    assert memory.load_scratchpad_blocks() == scratch_before
    assert not [row for row in events if row.get("type") == "scratchpad_consolidation"]
    for task_id in roots:
        checkpoint = pipeline.load_task_result(tmp_path, task_id)["root_phase_checkpoint"]
        assert checkpoint["post_task_synthesis"] == "completed", checkpoint


class _RecordingLightWithDrafts(_RecordingLight):
    """The same Light, answering the fallback writer's draft request with a JSON page."""

    prompts: list = []

    def chat(self, *, messages, **kwargs):
        prompt = str(messages[0]["content"])
        if prompt.startswith("You are a helper drafting one memory"):
            type(self).prompts.append(prompt)
            return {"content": json.dumps({"text": "A helper account of the period.", "quotes": []})}, {
                "prompt_tokens": 3, "completion_tokens": 2, "cost": 0.0}
        return super().chat(messages=messages, **kwargs)


@pytest.mark.parametrize("consciousness", [False, True])
def test_the_one_memory_light_call_of_a_root_is_the_fallback_draft_and_only_while_consciousness_is_off(
        tmp_path, monkeypatch, consciousness):
    """The one exception to that rule, and its condition: with consciousness off and unfolded old periods of blocks 1-22, a
    queued root's post-phase sends exactly one memory Light call, the fallback draft of one period, which
    stands as a helper draft; with consciousness on the same root sends none and writes nothing."""
    import ouroboros.llm as llm_mod
    import ouroboros.post_task_evolution as post_task_evolution
    from ouroboros import consolidator, context_fit, memory_fallback
    from ouroboros.capability_evidence import CapabilityEvidence
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _memory_inventory_shared as shared

    monkeypatch.setattr(consolidator, "_consolidation_route", lambda: ("test/model", False))
    monkeypatch.setattr(context_fit, "resolve_context_fit_route", lambda task, *, allow_fetch: (
        {"model": task["model"], "provider": "openrouter"},
        CapabilityEvidence(1_000_000, "confirmed", "test", "route-test", model=task["model"], provider="openrouter")))
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_, **_kw: 1.0)
    monkeypatch.setattr(_RecordingLightWithDrafts, "prompts", [])
    monkeypatch.setattr(llm_mod, "LLMClient", _RecordingLightWithDrafts)
    monkeypatch.setattr(post_task_evolution, "maybe_promote", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(memory_fallback, "fallback_active", lambda: not consciousness)
    shared.world(tmp_path)
    journal = (tmp_path / "memory" / "chronicle" / "records.jsonl").read_bytes()
    env = SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, drive_path=lambda rel: tmp_path / rel)
    trace = {"tool_calls": [], "reasoning_notes": []}
    task = {"id": "root-queued", "root_task_id": "root-queued", "type": "task", "chat_id": 1,
            "text": "Finish the queued work", "drive_root": str(tmp_path)}
    pipeline._store_task_result(env, task, "Done.", {"rounds": 3, "cost": 0.0}, trace)
    pipeline._run_post_task_processing_async(env, task, {"rounds": 3, "cost": 0.0}, trace,
                                             tmp_path / "logs", blocking=True)

    drafts = [record for record in ChronicleStore(tmp_path).records(kinds=("page", "part"))
              if record["author"]["kind"] == "helper"]
    if consciousness:
        assert _RecordingLightWithDrafts.prompts == [] and drafts == []
        assert (tmp_path / "memory" / "chronicle" / "records.jsonl").read_bytes() == journal
    else:
        assert len(_RecordingLightWithDrafts.prompts) == 1 and len(drafts) == 1
        assert drafts[0]["metadata"]["unit"]["kind"] == "legacy" and drafts[0]["covers"]["stream_span"] == [6, 7]
    checkpoint = pipeline.load_task_result(tmp_path, "root-queued")["root_phase_checkpoint"]
    assert checkpoint["post_task_synthesis"] == "completed", checkpoint
