"""Nanny-leaf S1 + custody-absorption D1 contracts: the periodic sweep's late
settlement refreshes a TERMINAL task's stored custody disclosure (audit-only —
never cancels), the boot backfill heals generation-crossing stale rows, the
kill paths clear a stale list, and the retry-lineage projection stops
resurrecting the cleared run."""

from __future__ import annotations

import pathlib
import types

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_terminal
from ouroboros.task_results import (
    STATUS_FAILED,
    STATUS_RUNNING,
    load_task_result,
    write_task_result,
)
from tests._store_shared import result_exists, result_signature


def _stale_terminal_result(tmp_path: pathlib.Path, task_id: str, **extra) -> None:
    extra.setdefault("delegated_runs_unreconciled", ["run-stale"])
    write_task_result(
        tmp_path, task_id, STATUS_FAILED,
        reason_code="provider_unavailable",
        **extra,
    )


def _emit_started(tmp_path: pathlib.Path, run_id: str, task_id: str, **extra) -> None:
    payload = {"run_id": run_id, "task_id": task_id, "route": "claude", "shape": {}, **extra}
    assert custody.emit(tmp_path, custody.STARTED, payload)


def _emit_settled(
    tmp_path: pathlib.Path, run_id: str, task_id: str, *, cost: float = 1.25, **extra
) -> None:
    payload = {
        "run_id": run_id, "task_id": task_id, "route": "claude",
        "model": "claude-x", "state": "succeeded", "cost_usd": cost,
        "cost_final": True, "spend_disclosed": True, "spend_estimated": False,
        **extra,
    }
    assert custody.emit(tmp_path, custody.SETTLED, payload)


def test_sweep_refresh_clears_stale_unreconciled_after_settlement(tmp_path):
    _stale_terminal_result(tmp_path, "t-stale")
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-stale") is True
    result = load_task_result(tmp_path, "t-stale")
    assert result["delegated_runs_unreconciled"] == []
    assert result["delegate_terminal_reconciliation"]["trigger"] == "sweep_refresh"
    # Q5=A: the primary reason survives — the refresh never rewrites reason_code.
    assert result["reason_code"] == "provider_unavailable"
    assert result["status"] == STATUS_FAILED


@pytest.mark.parametrize("matching_store", [False, True], ids=["foreign", "admitting"])
def test_detached_wait_sweep_observes_a_recovered_binding_only_on_its_store(tmp_path, monkeypatch, matching_store):
    from unittest.mock import Mock

    from ouroboros import delegate_custody_current
    from ouroboros.task_results import STATUS_CANCELLED

    task, run_id = "detached-wait", "run-recovered"
    row = custody.RunCustody(task_id=task, run_id=run_id, daemon_store_id="store-a",
                             window_started_at="2026-10-01T00:00:00+00:00")
    monkeypatch.setattr(delegate_custody_current, "open_held_runs", lambda _: {run_id: row})
    write_task_result(tmp_path, task, STATUS_CANCELLED)
    gateway = Mock(spec_set=["store_identity", "handshake", "get_run", "close"])
    gateway.store_identity = "store-a" if matching_store else "store-b"
    gateway.get_run.return_value = {"summary": {"runId": run_id, "state": "running"}}
    cancel = Mock(side_effect=AssertionError("detached wait is not a Stop verdict"))
    monkeypatch.setattr(custody, "cancel_and_verify", cancel)

    [outcome] = custody.reconcile_orphaned_runs(
        tmp_path, running_task_ids=lambda: {task}, owner_wait_custody=lambda: (set(), {task}),
        gateway_factory=lambda: gateway,
    )
    if matching_store:
        gateway.get_run.assert_called_once_with(run_id)
        assert outcome["action"] == "left_live" and outcome["state"] == "running"
    else:
        gateway.get_run.assert_not_called()
        assert (outcome["action"], outcome["reason"]) == ("unreadable", "run_store_mismatch")
    cancel.assert_not_called()


def test_sweep_refresh_skips_running_and_clean_tasks(tmp_path):
    write_task_result(
        tmp_path, "t-running", STATUS_RUNNING,
        delegated_runs_unreconciled=["run-live"],
    )
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-running") is False
    assert load_task_result(tmp_path, "t-running")["delegated_runs_unreconciled"] == ["run-live"]

    write_task_result(tmp_path, "t-clean", STATUS_FAILED)
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-clean") is False
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "") is False


def test_sweep_refresh_keeps_disclosure_while_custody_still_open(tmp_path):
    from ouroboros import delegate_custody as custody

    assert custody.record_start_requested(
        tmp_path, run_id="", task_id="t-open", invocation_id="inv-9",
        idempotency_key="inv-9", max_seconds=30, request={"prompt": "brief"},
        project_id="project-9", project_owned=False, route="codex",
    )
    _stale_terminal_result(tmp_path, "t-open")
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-open") is True
    result = load_task_result(tmp_path, "t-open")
    # The refresh writes the honest CURRENT audit, not a blind clear.
    assert result["delegated_runs_unreconciled"] == ["invocation:inv-9"]


# ---------------------------------------------------------------------------
# D1a — boot backfill (generation-crossing settlements)
# ---------------------------------------------------------------------------


def test_boot_backfill_fixes_row_settled_in_a_previous_generation(tmp_path):
    """A run settled by a PREVIOUS generation's sweep appears in no current
    pass's outcomes; only the boot backfill can heal that stored row. Q2=B: the
    frozen run counters and the primary reason survive the refresh — the
    envelope (trigger + open_run_ids) is the current-liveness surface."""
    _emit_started(tmp_path, "run-1", "t-gen")
    _emit_settled(tmp_path, "run-1", "t-gen")
    write_task_result(
        tmp_path, "t-gen", STATUS_FAILED,
        reason_code="delegated_custody_unreconciled",
        delegated_runs_unreconciled=["run-1"],
        delegated_runs_started=1, delegated_runs_settled=0,
    )

    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == ["t-gen"]

    result = load_task_result(tmp_path, "t-gen")
    assert result["delegated_runs_unreconciled"] == []
    envelope = result["delegate_terminal_reconciliation"]
    assert envelope["trigger"] == "boot_backfill"
    assert envelope["open_run_ids"] == []
    # Owner Q2=B: counters are a historical snapshot at the original terminal
    # write, never recomputed; reason_code stays untouched (Q5=A).
    assert result["delegated_runs_started"] == 1
    assert result["delegated_runs_settled"] == 0
    assert result["reason_code"] == "delegated_custody_unreconciled"
    assert result["status"] == STATUS_FAILED

    # R5: the healed CURRENT state is agent-visible on the full-handoff
    # surface — get_task_result shows the empty list and the envelope's
    # trigger + open_run_ids next to the historical axes.
    import json

    from ouroboros.tools.control import _get_task_result
    from ouroboros.tools.registry import ToolContext

    output = _get_task_result(
        ToolContext(repo_dir=tmp_path, drive_root=tmp_path), "t-gen",
    )
    payload = output.split("[SUBTASK_OUTCOME]\n", 1)[1].split("\n[/SUBTASK_OUTCOME]", 1)[0]
    custody = json.loads(payload)["delegated_custody"]
    assert custody == {
        "unreconciled": [], "trigger": "boot_backfill", "audit_status": "ok",
        "open_run_ids": [], "pending_invocation_ids": [], "undisposed_patch_run_ids": [],
        # The stored actor key stays in the durable audit row, never in this model-facing handoff.
        "terminal_runs": [{"run_id": "run-1", "state": "succeeded", "model": "", "profile_id": ""}],
    }
    assert "selected_subagent_id" in envelope["terminal_runs"][0]


def test_truncated_custody_disclosure_names_both_retry_lineage_rows(tmp_path):
    """When the full-handoff custody disclosure truncates AND the row carries
    retry lineage, the resolvable full source names BOTH rows — the union may
    have inherited identifiers from the original row (final-gate sol#1)."""
    import json

    from ouroboros.tools.control import _subtask_outcome_summary

    row = {
        "task_id": "t-retry",
        "original_task_id": "t-orig",
        "status": STATUS_FAILED,
        "delegated_runs_unreconciled": [f"run-{i}" for i in range(12)],
    }
    summary = json.loads(_subtask_outcome_summary(row))
    custody = summary["delegated_custody"]
    assert custody["unreconciled_omitted"] == 2
    assert custody["full_source"] == [
        "get_task_result(task_id='t-retry', include_authority=True)",
        "get_task_result(task_id='t-orig', include_authority=True)",
    ]


def test_stale_child_replica_cannot_reshadow_healed_custody_fields(tmp_path):
    """Split-drive shape: the boot backfill heals only the CANONICAL row, but
    effective reads overlay a retained child replica. The custody disclosure
    pair is canonical-authoritative once present, so a stale replica must not
    re-shadow the healed row (it may still fill a canonical row that lacks the
    fields — the pre-copy-back window)."""
    from ouroboros.task_status import effective_task_result

    child_drive = tmp_path / "child"
    (child_drive / "task_results").mkdir(parents=True)
    write_task_result(
        child_drive, "t-split", STATUS_FAILED,
        reason_code="delegated_custody_unreconciled",
        delegated_runs_unreconciled=["run-9"],
    )
    write_task_result(
        tmp_path, "t-split", STATUS_FAILED,
        reason_code="delegated_custody_unreconciled",
        delegated_runs_unreconciled=[],
        delegate_terminal_reconciliation={
            "task_id": "t-split", "trigger": "boot_backfill", "outcomes": [],
            "unreconciled": [], "audit_status": "ok", "open_run_ids": [],
        },
        child_drive_root=str(child_drive),
    )

    merged = effective_task_result(tmp_path, load_task_result(tmp_path, "t-split"))

    assert merged["delegated_runs_unreconciled"] == []
    assert merged["delegate_terminal_reconciliation"]["trigger"] == "boot_backfill"

    # The pre-copy-back window still fills from the replica when the canonical
    # row carries no custody fields at all.
    write_task_result(
        tmp_path, "t-fill", STATUS_FAILED, reason_code="x",
        child_drive_root=str(child_drive),
    )
    write_task_result(
        child_drive, "t-fill", STATUS_FAILED, reason_code="x",
        delegated_runs_unreconciled=["run-fill"],
    )
    filled = effective_task_result(tmp_path, load_task_result(tmp_path, "t-fill"))
    assert filled["delegated_runs_unreconciled"] == ["run-fill"]


def test_boot_backfill_preserves_undisposed_patch_debt(tmp_path):
    """The incident shape: settled mutating run whose captured patch awaits its
    owner's disposition. The backfill rewrites the honest CURRENT audit —
    ``patch:<run_id>`` — and never blindly clears the disclosure to []."""
    _emit_started(tmp_path, "run-2", "t-incident", snapshot_id="snap-2")
    _emit_settled(tmp_path, "run-2", "t-incident")
    _stale_terminal_result(tmp_path, "t-incident",
                           delegated_runs_unreconciled=["run-2"])

    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == ["t-incident"]
    assert load_task_result(tmp_path, "t-incident")["delegated_runs_unreconciled"] == [
        "patch:run-2",
    ]


def test_second_boot_is_a_byte_level_noop_for_a_permanently_stale_row(tmp_path):
    """A row the audit cannot improve (undisposed patch) must not rewrite the
    result or append custody events on every boot."""
    _emit_started(tmp_path, "run-2", "t-incident", snapshot_id="snap-2")
    _emit_settled(tmp_path, "run-2", "t-incident")
    _stale_terminal_result(tmp_path, "t-incident",
                           delegated_runs_unreconciled=["run-2"])
    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == ["t-incident"]

    events_path = tmp_path / "logs" / "events.jsonl"
    row_before = result_signature(tmp_path, "t-incident")
    events_before = events_path.read_bytes()

    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == []

    assert result_signature(tmp_path, "t-incident") == row_before
    assert events_path.read_bytes() == events_before


def test_boot_backfill_adds_the_envelope_to_a_flat_only_kill_row(tmp_path):
    """R2: a kill-written row carrying only the flat list (no envelope) is NOT
    current — the next boot attaches the envelope once, and the boot after
    that is a byte-level no-op."""
    _emit_started(tmp_path, "run-6", "t-flat")
    write_task_result(
        tmp_path, "t-flat", STATUS_FAILED,
        delegated_runs_unreconciled=["run-6"],
    )

    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == ["t-flat"]
    result = load_task_result(tmp_path, "t-flat")
    assert result["delegated_runs_unreconciled"] == ["run-6"]
    envelope = result["delegate_terminal_reconciliation"]
    assert envelope["trigger"] == "boot_backfill"
    assert envelope["open_run_ids"] == ["run-6"]

    events_path = tmp_path / "logs" / "events.jsonl"
    row_before, events_before = result_signature(tmp_path, "t-flat"), events_path.read_bytes()
    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == []
    assert result_signature(tmp_path, "t-flat") == row_before
    assert events_path.read_bytes() == events_before


@pytest.mark.parametrize("ledger", ["imported", "cold"])
def test_lock_timeout_refresh_is_false_and_emits_no_evidence(tmp_path, monkeypatch, ledger):
    """R3 honesty: a refresh whose write never landed returns False and emits
    NO custody or cost evidence — the event may not claim a heal the store refused —
    and the row heals on the next boot. The money read the custody debt owes may be
    a cold usage store's first: its one-time import records itself, nothing else."""
    import json

    import ouroboros.task_results as task_results_mod
    from ouroboros import usage_store

    _emit_started(tmp_path, "run-7", "t-lock2")
    _emit_settled(tmp_path, "run-7", "t-lock2")
    _stale_terminal_result(tmp_path, "t-lock2",
                           delegated_runs_unreconciled=["run-7"])
    if ledger == "imported":
        usage_store.migrate_from_journal(tmp_path)  # what the server does at boot, before any sweep
    events_path = tmp_path / "logs" / "events.jsonl"
    events_before = events_path.read_bytes()

    def _timeout(*_args, **_kwargs):
        raise TimeoutError("lock held elsewhere")

    monkeypatch.setattr(task_results_mod, "patch_document", _timeout)
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-lock2") is False
    if ledger == "imported":
        assert events_path.read_bytes() == events_before
    else:
        events_after = events_path.read_bytes()
        assert events_after.startswith(events_before)
        added = [json.loads(line)["type"] for line in events_after[len(events_before):].splitlines()]
        assert added == ["usage_import_completed"], added
    assert load_task_result(tmp_path, "t-lock2")["delegated_runs_unreconciled"] == ["run-7"]

    monkeypatch.undo()
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-lock2") is True
    assert load_task_result(tmp_path, "t-lock2")["delegated_runs_unreconciled"] == []


def test_boot_backfill_shares_one_custody_replay_snapshot(tmp_path, monkeypatch):
    """Auditing N stored rows must not re-read the custody rows 4·N times: the whole
    backfill pays exactly one ``custody_audit_snapshot`` read, and never a chain fold."""
    from ouroboros import delegate_custody_current as current

    for index in range(3):
        run_id, task_id = f"run-{index}", f"t-batch-{index}"
        _emit_started(tmp_path, run_id, task_id)
        _emit_settled(tmp_path, run_id, task_id)
        _stale_terminal_result(tmp_path, task_id,
                               delegated_runs_unreconciled=[run_id])

    snapshots: list = []
    real_snapshot = current.snapshot
    monkeypatch.setattr(
        current, "snapshot",
        lambda *args, **kwargs: snapshots.append(1) or real_snapshot(*args, **kwargs),
    )
    monkeypatch.setattr(custody, "_iter_rows", lambda *a, **kw: pytest.fail("chain fold on the backfill"))
    refreshed = delegate_terminal.backfill_terminal_reconciliations(tmp_path)
    assert sorted(refreshed) == ["t-batch-0", "t-batch-1", "t-batch-2"]
    assert len(snapshots) == 1


def test_backfill_lock_timeout_is_fail_soft_and_heals_on_the_next_boot(tmp_path, monkeypatch):
    import ouroboros.task_results as task_results_mod

    _emit_started(tmp_path, "run-4", "t-locked")
    _emit_settled(tmp_path, "run-4", "t-locked")
    _stale_terminal_result(tmp_path, "t-locked",
                           delegated_runs_unreconciled=["run-4"])

    def _timeout(*_args, **_kwargs):
        raise TimeoutError("lock held elsewhere")

    monkeypatch.setattr(task_results_mod, "patch_document", _timeout)
    delegate_terminal.backfill_terminal_reconciliations(tmp_path)  # must not raise
    assert load_task_result(tmp_path, "t-locked")["delegated_runs_unreconciled"] == ["run-4"]

    monkeypatch.undo()
    assert delegate_terminal.backfill_terminal_reconciliations(tmp_path) == ["t-locked"]
    assert load_task_result(tmp_path, "t-locked")["delegated_runs_unreconciled"] == []


def test_the_boot_sweep_reconciles_nothing_and_still_heals_an_earlier_generations_settlement(tmp_path, monkeypatch):
    """A boot never waits on an engine: its custody sweep calls no orphan reconcile. Its backfill
    stays at boot and heals a row whose run an EARLIER generation settled (no current pass's
    outcomes ever name it), before task recovery publishes cards."""
    # Campaign owner: the startup sweep lives in ouroboros.server_maintenance
    # (server.py delegates); DATA_DIR is its module-level binding.
    from ouroboros import delegate_custody as custody_mod
    from ouroboros import server_maintenance as server_mod

    _emit_started(tmp_path, "run-5", "t-late")
    _emit_settled(tmp_path, "run-5", "t-late")  # an earlier generation's settlement
    _stale_terminal_result(tmp_path, "t-late", delegated_runs_unreconciled=["run-5"])
    monkeypatch.setattr(server_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(custody_mod, "reconcile_orphaned_runs",
                        lambda *a, **kw: pytest.fail("a boot runs no delegated reconcile"))
    server_mod._startup_custody_sweep()

    result = load_task_result(tmp_path, "t-late")
    assert result["delegated_runs_unreconciled"] == []
    assert result["delegate_terminal_reconciliation"]["trigger"] == "boot_backfill"


def test_a_periodic_pass_settlement_is_cleared_in_that_same_pass_and_only_once(tmp_path, monkeypatch):
    """This generation's settlements are healed by the pass that makes them: the reconcile parks the
    closing receipt and the cursor refresh, the next step of the same pass, clears the stored
    disclosure — even for an outcome shape the sweep-side refresh filter never sees (``[]``). A
    second pass adds no settlement and no second notice."""
    import threading

    from ouroboros import claudexor_daemon, process_custody, process_scope, terminal_projection
    from ouroboros import claudexor_exit_facts
    from ouroboros import delegate_custody as custody_mod
    from ouroboros import server_maintenance as server_mod

    _emit_started(tmp_path, "run-5", "t-late")
    _stale_terminal_result(tmp_path, "t-late", delegated_runs_unreconciled=["run-5"])
    monkeypatch.setattr(server_mod, "DATA_DIR", tmp_path)
    monkeypatch.setattr(terminal_projection, "reconcile_terminal_projections", lambda *_a: None)
    monkeypatch.setattr(claudexor_daemon, "get_owned_daemon", lambda: types.SimpleNamespace(
        clear_start_failure_latch=lambda *, cleared_by: False))
    monkeypatch.setattr(process_custody, "reap_orphaned_processes", lambda *a, **k: [])
    monkeypatch.setattr(process_scope, "settle_task_scopes", lambda *a, **k: None)
    monkeypatch.setattr(claudexor_exit_facts, "refresh_route_health", lambda: None)
    passes = []

    def fake_reconcile(drive_root, *, running_task_ids, gateway_factory,
                       owner_wait_custody, replay_pending, observe_pending, attach_remote, pause_claim_guard):
        if not passes:
            _emit_settled(tmp_path, "run-5", "t-late")
        passes.append(drive_root)
        return []

    monkeypatch.setattr(custody_mod, "reconcile_orphaned_runs", fake_reconcile)

    def one_pass():
        latch = threading.Lock()
        latch.acquire()
        server_mod._run_periodic_custody_sweep(threading.Event(), latch)
        assert not latch.locked()

    def settlements():
        return [row for row in custody.custody_rows(tmp_path) if row.get("type") == custody.SETTLED]

    one_pass()
    result = load_task_result(tmp_path, "t-late")
    assert len(passes) == 1 and result["delegated_runs_unreconciled"] == []
    assert result["delegate_terminal_reconciliation"]["trigger"] == "sweep_refresh"
    signature, settled = result_signature(tmp_path, "t-late"), settlements()
    assert len(settled) == 1

    one_pass()
    assert len(passes) == 2 and settlements() == settled
    assert result_signature(tmp_path, "t-late") == signature, "a second pass rewrites nothing"


# ---------------------------------------------------------------------------
# D1b — kill-path clear
# ---------------------------------------------------------------------------


def test_recorder_and_refresh_never_mint_a_row_for_an_absent_task(tmp_path):
    """The mandatory D1b pin, unit half: a task with NO stored row can never be
    minted through the recorder's STATUS_RUNNING fallback by a clean audit, and
    the guarded kill-path refresh touches only an existing row with a non-empty
    stored list."""
    clean = {
        "task_id": "t-none", "trigger": "cancel_publication",
        "outcomes": [], "unreconciled": [], "audit_status": "ok",
        "deferred_project_retirements": [],
    }
    delegate_terminal.record_terminal_reconciliation(tmp_path, "t-none", clean)
    assert delegate_terminal.refresh_terminal_reconciliation(
        tmp_path, "t-none", trigger="kill_path_clear") is False
    assert not result_exists(tmp_path, "t-none")


def _kill_env(tmp_path, monkeypatch):
    import supervisor.queue as q
    from supervisor import task_lifecycle, workers

    monkeypatch.setattr(q, "DRIVE_ROOT", tmp_path)
    monkeypatch.setattr(q, "PENDING", [])
    monkeypatch.setattr(q, "RUNNING", {}, raising=False)
    monkeypatch.setattr(workers, "WORKERS", {}, raising=False)
    monkeypatch.setattr(workers, "respawn_worker", lambda wid, **_kwargs: None, raising=False)
    monkeypatch.setattr(q, "persist_queue_snapshot", lambda reason="": None)
    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {}, raising=False)
    monkeypatch.setattr(task_lifecycle, "_ACTIVE_CASCADE_FENCES", {}, raising=False)
    return types.SimpleNamespace(q=q, tl=task_lifecycle, drive=tmp_path)


def test_kill_fast_lane_clears_a_stale_disclosure(tmp_path, monkeypatch):
    """The fast already-settled cancel lane performs no terminal write of its
    own; the guarded refresh clears a stale stored list there (D1b)."""
    from ouroboros import cancel_intents as ci

    env = _kill_env(tmp_path, monkeypatch)
    write_task_result(
        env.drive, "t-fast", STATUS_FAILED, result="settled long ago",
        reason_code="delegated_custody_unreconciled",
        delegated_runs_unreconciled=["run-stale"], delegated_runs_settled=0,
    )
    # The ingress saw live ownership (a worker still winding down) and minted on the
    # settled target; by the time custody runs the worker is gone: the fast lane.
    ci.request_cancel(env.drive, "t-fast", allow_settled_target=True)

    assert env.tl.cancel_task_custody("t-fast", deliver=False) == env.tl.CANCEL_ALREADY_SETTLED

    stored = load_task_result(env.drive, "t-fast")
    assert stored["status"] == STATUS_FAILED  # settled truth survives the kill
    assert stored["delegated_runs_unreconciled"] == []
    assert stored["delegate_terminal_reconciliation"]["trigger"] == "kill_path_clear"
    # Q2=B / Q5=A: frozen counter and primary reason are untouched.
    assert stored["delegated_runs_settled"] == 0
    assert stored["reason_code"] == "delegated_custody_unreconciled"


def test_kill_fast_lane_adds_no_write_when_nothing_is_stale(tmp_path, monkeypatch):
    """The mandatory D1b pin, lane half: an ordinary fast-lane kill (no stale
    stored list) performs ZERO task-result writes — no RUNNING mint, no second
    write per kill."""
    import ouroboros.task_results as task_results_mod
    from ouroboros import cancel_intents as ci

    env = _kill_env(tmp_path, monkeypatch)
    write_task_result(env.drive, "t-clean-kill", STATUS_FAILED, result="settled")
    ci.request_cancel(env.drive, "t-clean-kill", allow_settled_target=True)
    row_before = result_signature(tmp_path, "t-clean-kill")

    writes: list = []
    real_write = task_results_mod.write_task_result
    monkeypatch.setattr(
        task_results_mod, "write_task_result",
        lambda *args, **kwargs: writes.append(args) or real_write(*args, **kwargs),
    )
    assert env.tl.cancel_task_custody(
        "t-clean-kill", deliver=False) == env.tl.CANCEL_ALREADY_SETTLED
    assert writes == []
    assert result_signature(tmp_path, "t-clean-kill") == row_before


def test_miss_lane_already_settled_clears_stale_disclosure(tmp_path, monkeypatch):
    """R4: the finalize-on-miss already-settled branch performs no terminal
    write of its own; the guarded kill-path refresh clears a stale stored
    disclosure there, and a fresh row stays byte-identical (never minted)."""
    from supervisor import cancel_publication as cp
    from supervisor import terminal_delivery as td

    env = _kill_env(tmp_path, monkeypatch)
    monkeypatch.setattr(td, "deliver_miss_lane_outcome", lambda *a, **kw: True)
    monkeypatch.setattr(env.tl, "_settle_intent", lambda *a, **kw: None)

    # The incident ordering: the intent was captured while the task still
    # looked live, and the row settled before finalize-on-miss re-checked.
    intent = {"task_id": "t-miss-stale", "request_id": "r1", "generation": 1}
    write_task_result(
        env.drive, "t-miss-stale", STATUS_FAILED, result="settled elsewhere",
        delegated_runs_unreconciled=["run-stale"],
    )
    assert cp._finalize_cancel_intent_on_miss(
        env.q, "t-miss-stale", intent=intent) == cp.CANCEL_ALREADY_SETTLED
    stored = load_task_result(env.drive, "t-miss-stale")
    assert stored["status"] == STATUS_FAILED
    assert stored["delegated_runs_unreconciled"] == []
    assert stored["delegate_terminal_reconciliation"]["trigger"] == "kill_path_clear"

    # Fresh variant: nothing stale — zero task-result writes, byte-identical.
    import ouroboros.task_results as task_results_mod

    write_task_result(env.drive, "t-miss-clean", STATUS_FAILED, result="settled")
    row_before = result_signature(tmp_path, "t-miss-clean")
    writes: list = []
    real_write = task_results_mod.write_task_result
    monkeypatch.setattr(
        task_results_mod, "write_task_result",
        lambda *args, **kwargs: writes.append(args) or real_write(*args, **kwargs),
    )
    assert cp._finalize_cancel_intent_on_miss(
        env.q, "t-miss-clean",
        intent={"task_id": "t-miss-clean", "request_id": "r2", "generation": 1},
    ) == cp.CANCEL_ALREADY_SETTLED
    assert writes == []
    assert result_signature(tmp_path, "t-miss-clean") == row_before


def test_settled_stop_notice_speaks_the_custody_audit_it_just_ran(tmp_path, monkeypatch):
    """A later successful audit supersedes the earlier list. A failed refresh cannot clear a warning."""
    from unittest.mock import Mock
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor import cancel_publication as cp
    from supervisor.terminal_delivery import RUN_STATE_UNKNOWN_PREFIX

    env = _kill_env(tmp_path, monkeypatch)
    unknown = [f"{RUN_STATE_UNKNOWN_PREFIX}:audit_failed"]
    # A stale stored name and the caller's same name; no run exists: the refresh writes its clean audit.
    write_task_result(env.drive, "t-notice-stale", STATUS_CANCELLED, chat_id=5,
                     delegated_runs_unreconciled=["run-stale"])
    delivery = Mock(return_value=True)
    monkeypatch.setattr(cp, "_deliver_on_miss", delivery)
    assert cp._deliver_settled_stop(
        env.q, "t-notice-stale", STATUS_CANCELLED, ["run-stale"], deliver=True) is True
    assert delivery.call_args.kwargs["unreconciled_runs"] == []
    stale = load_task_result(env.drive, "t-notice-stale")["delegate_terminal_reconciliation"]
    assert stale["audit_status"] == "ok" and stale["unreconciled"] == []

    # A clean row and the caller's failed audit: the refresh's whole clean audit matched the row (it wrote
    # nothing), which is the positive evidence that retires the stale warning.
    write_task_result(env.drive, "t-notice-clean", STATUS_CANCELLED, chat_id=5)
    assert cp._deliver_settled_stop(env.q, "t-notice-clean", STATUS_CANCELLED, unknown, deliver=True) is True
    assert delivery.call_args.kwargs["unreconciled_runs"] == []
    assert "delegate_terminal_reconciliation" not in load_task_result(env.drive, "t-notice-clean")

    # Even True can mean only the execution evidence changed. A previous clean envelope is insufficient.
    for changed in (False, True):
        monkeypatch.setattr(delegate_terminal, "refresh_terminal_reconciliation", Mock(return_value=changed))
        for earlier in (["run-stale"], unknown):
            delivery.reset_mock()
            assert cp._deliver_settled_stop(env.q, "t-notice-stale", STATUS_CANCELLED, earlier, deliver=True)
            assert delivery.call_args.kwargs["unreconciled_runs"] == earlier


def test_settled_stop_notice_follows_the_strict_row_when_a_sweep_moves_it(tmp_path, monkeypatch):
    """A confirmed refresh proves the row's debt at its own moment; a sweep that clears the alarm before the strict
    read must not be undone by the list that refresh proved, and the earlier alarm must not come back with it."""
    from unittest.mock import Mock
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor import cancel_publication as cp

    env = _kill_env(tmp_path, monkeypatch)
    tid, run_id = "t-sweep-window", "run-window"
    _emit_started(env.drive, run_id, tid)  # still open: our refresh's audit owes it
    write_task_result(env.drive, tid, STATUS_CANCELLED, chat_id=5, delegated_runs_unreconciled=[run_id])
    delivery = Mock(return_value=True)
    monkeypatch.setattr(cp, "_deliver_on_miss", delivery)
    real_refresh = delegate_terminal.refresh_terminal_reconciliation

    def refresh_then_a_background_sweep(*args, **kwargs):
        refreshed = real_refresh(*args, **kwargs)
        _emit_settled(env.drive, run_id, tid)  # the run ends behind our back
        real_refresh(env.drive, tid)  # a sweep pass heals the row before the strict read
        return refreshed

    monkeypatch.setattr(delegate_terminal, "refresh_terminal_reconciliation", refresh_then_a_background_sweep)
    assert cp._deliver_settled_stop(env.q, tid, STATUS_CANCELLED, [run_id], deliver=True) is True
    assert delivery.call_args.kwargs["unreconciled_runs"] == []
    assert load_task_result(env.drive, tid)["delegated_runs_unreconciled"] == []


def test_settled_stop_notice_keeps_a_live_start_the_callers_list_did_not_name(tmp_path, monkeypatch):
    """The other direction, on the real store: a start that never answered is still owed after the caller's
    clean list; the refresh's audit names it, and the receipt it owes carries the warning."""
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor import cancel_publication as cp
    from supervisor import terminal_delivery as td
    from supervisor import workers
    from tests._cancel_intents_shared import _CaptureQueue

    env = _kill_env(tmp_path, monkeypatch)
    assert custody.record_start_requested(
        env.drive, run_id="", task_id="t-notice-live", invocation_id="inv-9",
        idempotency_key="inv-9", max_seconds=30, request={"prompt": "brief"},
        project_id="project-9", project_owned=False, route="codex",
    )
    write_task_result(env.drive, "t-notice-live", STATUS_CANCELLED, chat_id=5, result="stopped")
    queue = _CaptureQueue()
    monkeypatch.setattr(workers, "get_event_q", lambda create=True: queue)

    assert cp._deliver_settled_stop(env.q, "t-notice-live", STATUS_CANCELLED, [], deliver=True) is True
    live = load_task_result(env.drive, "t-notice-live")
    assert live["delegated_runs_unreconciled"] == ["invocation:inv-9"]
    [owed] = [row for row in td.pending_deliveries(env.drive) if row.get("task_id") == "t-notice-live"]
    assert "invocation:inv-9" in owed["text"]


def test_reaper_self_finalized_branch_clears_stale_disclosure(tmp_path, monkeypatch):
    """R4: a reap that finds the worker's OWN terminal result (self-finalized)
    keeps that write untouched but clears a stale stored disclosure through
    the guarded kill-path refresh; a fresh row stays byte-identical."""
    from supervisor import task_reaper, workers
    from supervisor import terminal_delivery as td

    env = _kill_env(tmp_path, monkeypatch)
    monkeypatch.setattr(workers, "get_event_q",
                        lambda: types.SimpleNamespace(put=lambda evt: None),
                        raising=False)
    monkeypatch.setattr(td, "deliver_miss_lane_outcome", lambda *a, **kw: True)
    monkeypatch.setattr("ouroboros.delegate_custody.reconcile_task_runs",
                        lambda *a, **kw: [])

    def _reap(task_id):
        task_reaper.reap_timed_out_task({
            "worker_id": 1, "proc": None, "task_id": task_id,
            "task": {"id": task_id, "chat_id": 3}, "task_type": "chat",
            "terminal_reason": "idle_timeout", "attempt": 1, "owner_chat_id": 3,
            "runtime_sec": 10.0, "will_retry": False, "retry_task_id": "",
        })

    write_task_result(
        env.drive, "t-self-stale", STATUS_FAILED, result="self-finalized",
        delegated_runs_unreconciled=["run-stale"],
    )
    _reap("t-self-stale")
    stored = load_task_result(env.drive, "t-self-stale")
    assert stored["status"] == STATUS_FAILED
    assert stored["delegated_runs_unreconciled"] == []
    assert stored["delegate_terminal_reconciliation"]["trigger"] == "kill_path_clear"

    # Fresh variant: nothing stale — zero task-result writes, byte-identical.
    import ouroboros.task_results as task_results_mod

    write_task_result(env.drive, "t-self-clean", STATUS_FAILED, result="self-finalized")
    row_before = result_signature(tmp_path, "t-self-clean")
    writes: list = []
    real_write = task_results_mod.write_task_result
    monkeypatch.setattr(
        task_results_mod, "write_task_result",
        lambda *args, **kwargs: writes.append(args) or real_write(*args, **kwargs),
    )
    _reap("t-self-clean")
    assert writes == []
    assert result_signature(tmp_path, "t-self-clean") == row_before


def test_retry_lineage_stops_resurrecting_cleared_run(tmp_path):
    from ouroboros.task_status import effective_task_result

    _stale_terminal_result(tmp_path, "t-orig", retry_task_id="t-retry")
    write_task_result(tmp_path, "t-retry", STATUS_FAILED, reason_code="provider_unavailable")

    before = effective_task_result(tmp_path, load_task_result(tmp_path, "t-orig"))
    assert "run-stale" in (before.get("delegated_runs_unreconciled") or [])

    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-orig") is True
    after = effective_task_result(tmp_path, load_task_result(tmp_path, "t-orig"))
    assert "run-stale" not in (after.get("delegated_runs_unreconciled") or [])

def test_refresh_rewrites_stale_substrate_counters_after_late_settlement(tmp_path):
    """The scout-A contract, reconciled with owner Q2=B by SURFACE: a terminal
    result written BEFORE the run settled must, after refresh, tell the truth
    in the CURRENT-TRUTH fields readers consume — actual_substrate and the
    envelope's evidence (where the chip reads subscription_cost_usd) — while
    the top-level delegated_runs_* counters stay the historical snapshot at
    the original terminal write, never recomputed."""
    _emit_started(tmp_path, "run-1", "t-late")
    write_task_result(
        tmp_path, "t-late", STATUS_FAILED,
        reason_code="provider_unavailable",
        delegated_runs_unreconciled=["run-1"],
        actual_substrate="harness_attempted",
        delegated_runs_started=1, delegated_runs_settled=0,
        delegated_runs_succeeded=0, delegated_runs_failed=0,
        delegated_runs_source_unresolved=0,
        subagent_envelope={
            "executor_route": "claude", "effective_executor": "harness",
            "actual_substrate": "harness_attempted",
            "execution_evidence": {
                "delegated_runs_started": 1, "delegated_runs_settled": 0,
                "delegated_runs_succeeded": 0, "delegated_runs_failed": 0,
                "subscription_cost_usd": None,
            },
        },
    )
    _emit_settled(tmp_path, "run-1", "t-late", cost=1.25)

    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-late") is True
    result = load_task_result(tmp_path, "t-late")
    assert result["delegated_runs_unreconciled"] == []
    assert result["actual_substrate"] == "harness_used"
    # Q2=B: the top-level counters are the frozen historical snapshot.
    assert result["delegated_runs_settled"] == 0
    assert result["delegated_runs_succeeded"] == 0
    ev = result["subagent_envelope"]["execution_evidence"]
    assert ev["delegated_runs_succeeded"] == 1
    assert ev["subscription_cost_usd"] == 1.25
    # Dispatch decisions are never overwritten by evidence reconciliation.
    assert result["subagent_envelope"]["executor_route"] == "claude"
    # Q5=A: the primary reason stays untouched.
    assert result["reason_code"] == "provider_unavailable"


def test_refresh_never_mints_evidence_for_undelegated_tasks(tmp_path):
    """A terminal task that never carried the harness-dispatch mirror gets no
    fabricated substrate block from a refresh."""
    write_task_result(tmp_path, "t-native", STATUS_FAILED)
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, "t-native") is False
    result = load_task_result(tmp_path, "t-native")
    assert "actual_substrate" not in result


def test_cursor_pass_heals_tasks_the_outcome_sweep_never_names(tmp_path):
    """A run settled OUTSIDE the sweep's reconcile outcomes (terminal-boundary
    settlement) is found by the cursor pass over newly appended custody rows;
    a second tick with no new rows does no work."""
    _emit_started(tmp_path, "run-9", "t-boundary")
    write_task_result(
        tmp_path, "t-boundary", STATUS_FAILED,
        delegated_runs_unreconciled=[],
        actual_substrate="harness_attempted",
        delegated_runs_started=1, delegated_runs_settled=0,
        delegated_runs_succeeded=0, delegated_runs_failed=0,
        delegated_runs_source_unresolved=0,
    )
    _emit_settled(tmp_path, "run-9", "t-boundary")

    assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 1
    result = load_task_result(tmp_path, "t-boundary")
    assert result["actual_substrate"] == "harness_used"
    # Q2=B: top-level counters stay the historical snapshot; the healed
    # current truth lives in the envelope evidence the readers consume.
    assert result["delegated_runs_succeeded"] == 0
    assert result["subagent_envelope"]["execution_evidence"]["delegated_runs_succeeded"] == 1
    # Cursor advanced: the same rows are never reprocessed.
    assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 0


def _receipts(root):
    from ouroboros import obligations as o

    return sorted(tid for tid, facts in o.members(root, "delegated_runs").items() if facts.get("closed_runs"))


@pytest.mark.parametrize("already_current", [False, True], ids=["rewrite", "no_op"])
def test_direct_refresh_acknowledges_receipt_from_its_own_snapshot(tmp_path, monkeypatch, already_current):
    from unittest.mock import Mock

    tid, run_id = "t-once", "run-once"
    _emit_started(tmp_path, run_id, tid)
    _stale_terminal_result(tmp_path, tid, delegated_runs_unreconciled=[run_id])
    _emit_settled(tmp_path, run_id, tid)
    if already_current:
        # The disclosure landed before ACK: the next refresh owes only ACK.
        audit = delegate_terminal.terminal_custody_disclosure(
            tmp_path, tid, snapshot=delegate_terminal.custody_audit_snapshot(tmp_path))
        assert delegate_terminal.record_terminal_reconciliation(tmp_path, tid, audit, addressed=True)
    assert _receipts(tmp_path) == [tid]

    snapshot = Mock(wraps=delegate_terminal.custody_audit_snapshot)
    monkeypatch.setattr(delegate_terminal, "custody_audit_snapshot", snapshot)
    unchanged = []
    assert delegate_terminal.refresh_terminal_reconciliation(tmp_path, tid, unchanged=unchanged) is (not already_current)
    assert unchanged == ([tid] if already_current else [])
    result = load_task_result(tmp_path, tid)
    assert result["delegated_runs_unreconciled"] == []
    assert [row["run_id"] for row in result["delegate_terminal_reconciliation"]["terminal_runs"]] == [run_id]
    assert _receipts(tmp_path) == []
    assert snapshot.call_count == 1


@pytest.mark.parametrize("error", ["store", "other"])
@pytest.mark.parametrize("stage", ["initial_read", "evidence", "ack"])
def test_cursor_reports_row_store_failure_after_healing_other_receipts(tmp_path, monkeypatch, caplog, error, stage):
    """A row's store failure is raised once the other rows healed; any other row failure stays that row's
    (fail-soft, as before). Either way the failed row's receipt waits for the next pass."""
    from ouroboros import store, task_results

    for tid in ("t-first", "t-later"):
        run_id = f"run-{tid}"
        _emit_started(tmp_path, run_id, tid)
        _stale_terminal_result(tmp_path, tid, delegated_runs_unreconciled=[run_id],
                               delegated_runs_started=1, actual_substrate="harness_attempted")
        _emit_settled(tmp_path, run_id, tid)
    assert _receipts(tmp_path) == ["t-first", "t-later"]
    owner, name = {"initial_read": (task_results, "read_document"),
                   "evidence": (delegate_terminal, "_rewrite_execution_evidence"),
                   "ack": (delegate_terminal, "_ack_current_receipts")}[stage]
    real = getattr(owner, name)

    def first_fails(root, tid, *args, **kwargs):
        if tid == "t-first":
            raise (store.StoreBusy("fixture: first row unavailable", reason="contention") if error == "store"
                   else ValueError("fixture: first row malformed"))
        return real(root, tid, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(owner, name, first_fails)
        if error == "store":
            with pytest.raises(store.StoreBusy, match="first row unavailable"):
                delegate_terminal.refresh_recently_settled_terminals(tmp_path, propagate_handoff=True)
        else:
            delegate_terminal.refresh_recently_settled_terminals(tmp_path, propagate_handoff=True)
            if stage != "initial_read":
                assert any(row.levelname == "WARNING" and row.exc_info and
                           isinstance(row.exc_info[1], ValueError) and "first row malformed" in str(row.exc_info[1])
                           for row in caplog.records)
        assert load_task_result(tmp_path, "t-later")["delegated_runs_unreconciled"] == []
        assert _receipts(tmp_path) == ["t-first"]
        if stage == "evidence":
            assert load_task_result(tmp_path, "t-first")["actual_substrate"] == "harness_attempted"

    delegate_terminal.refresh_recently_settled_terminals(tmp_path)
    assert _receipts(tmp_path) == []
    assert load_task_result(tmp_path, "t-first")["actual_substrate"] == "harness_used"


def test_cursor_defers_running_task_without_starving_later_settlements(tmp_path):
    """The grok finding, store era: a SETTLED receipt for a still-RUNNING parent waits in
    its own ``delegated_runs`` row — later settlements of other tasks heal at once, and
    the deferred task heals on the tick after its result turns terminal."""
    _emit_started(tmp_path, "run-a", "t-longlived")
    write_task_result(
        tmp_path, "t-longlived", STATUS_RUNNING,
        actual_substrate="harness_attempted",
        delegated_runs_started=1, delegated_runs_settled=0,
        delegated_runs_succeeded=0, delegated_runs_failed=0,
        delegated_runs_source_unresolved=0,
    )
    _emit_settled(tmp_path, "run-a", "t-longlived")
    assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 0
    assert _receipts(tmp_path) == ["t-longlived"]  # the receipt waits for its terminal result

    # A LATER terminal-boundary settlement heals immediately — not starved
    # behind the still-running parent.
    _emit_started(tmp_path, "run-b", "t-later")
    write_task_result(
        tmp_path, "t-later", STATUS_FAILED,
        actual_substrate="harness_attempted",
        delegated_runs_started=1, delegated_runs_settled=0,
        delegated_runs_succeeded=0, delegated_runs_failed=0,
        delegated_runs_source_unresolved=0,
    )
    _emit_settled(tmp_path, "run-b", "t-later")
    assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 1
    assert load_task_result(tmp_path, "t-later")["actual_substrate"] == "harness_used"

    # The deferred parent heals from the map once terminal, long after its
    # rows fell behind the offset.
    write_task_result(
        tmp_path, "t-longlived", STATUS_FAILED,
        actual_substrate="harness_attempted",
        delegated_runs_started=1, delegated_runs_settled=0,
        delegated_runs_succeeded=0, delegated_runs_failed=0,
        delegated_runs_source_unresolved=0,
    )
    assert delegate_terminal.refresh_recently_settled_terminals(tmp_path) == 1
    assert load_task_result(tmp_path, "t-longlived")["actual_substrate"] == "harness_used"
    assert _receipts(tmp_path) == []
    assert not (tmp_path / "state/delegate_terminal_refresh_cursor.json").exists()


def test_cursor_refresh_defers_a_task_whose_owner_is_still_live(tmp_path):
    """The cursor pass reads the SAME live-owner source as the two custody sweeps
    (INV-B): a task whose result is terminal while its worker still bills — the
    post-task synthesis window — is deferred, not rewritten under the live owner.
    Candidates first, liveness second: the batch comes from the receipts, the live
    set is read afterwards. Both directions."""
    _emit_started(tmp_path, "run-live", "t-still-billing")
    write_task_result(
        tmp_path, "t-still-billing", STATUS_FAILED,
        actual_substrate="harness_attempted",
        delegated_runs_started=1, delegated_runs_settled=0,
        delegated_runs_succeeded=0, delegated_runs_failed=0,
        delegated_runs_source_unresolved=0,
    )
    _emit_settled(tmp_path, "run-live", "t-still-billing")

    assert delegate_terminal.refresh_recently_settled_terminals(
        tmp_path, live_task_ids=lambda: {"t-still-billing"}) == 0
    assert load_task_result(tmp_path, "t-still-billing")["actual_substrate"] == "harness_attempted"
    assert _receipts(tmp_path) == ["t-still-billing"]

    # Quiet direction: once the owner is gone the deferred task heals from its receipt.
    assert delegate_terminal.refresh_recently_settled_terminals(
        tmp_path, live_task_ids=lambda: set()) == 1
    assert load_task_result(tmp_path, "t-still-billing")["actual_substrate"] == "harness_used"


@pytest.mark.parametrize("window", ["before_the_recorders_read", "after_the_recorders_read"],
                         ids=["read", "transaction"])
def test_a_competitors_confirmation_retires_the_stale_stop_notice(tmp_path, monkeypatch, window):
    """Our first read still owes the run; a competitor publishes the same clean confirmation before the recorder
    reads, or after the recorder's first read and before its transaction. That False is a confirmed match, so the
    Stop notice must not keep the stale alarm, and this refresh still acknowledges and rests nothing it did not
    write itself."""
    tid, run_id = "t-race", "run-race"
    _emit_started(tmp_path, run_id, tid)
    _emit_settled(tmp_path, run_id, tid)  # the run ended: the audit is clean
    write_task_result(tmp_path, tid, STATUS_FAILED, delegated_runs_unreconciled=[run_id])
    real_snapshot, published = delegate_terminal.custody_audit_snapshot, {}

    def publish(root, snapshot):
        if published.get("fired"):
            return
        published["fired"] = True
        audit = delegate_terminal.terminal_custody_disclosure(root, tid, snapshot=snapshot)
        published["written"] = delegate_terminal.record_terminal_reconciliation(root, tid, audit, addressed=True)
        published["row"] = result_signature(root, tid)

    if window == "before_the_recorders_read":
        def competitor(root, **kwargs):
            snapshot = real_snapshot(root, **kwargs)
            publish(root, snapshot)
            return snapshot

        monkeypatch.setattr(delegate_terminal, "custody_audit_snapshot", competitor)
    else:
        import ouroboros.task_results as task_results_mod

        real_write = task_results_mod.write_task_result

        def before_our_transaction(*args, **kwargs):
            publish(tmp_path, real_snapshot(tmp_path))  # the recorder has read; its transaction has not begun
            return real_write(*args, **kwargs)

        monkeypatch.setattr(task_results_mod, "write_task_result", before_our_transaction)

    confirmed, unchanged = [], []
    assert delegate_terminal.refresh_terminal_reconciliation(
        tmp_path, tid, unchanged=unchanged, confirmed=confirmed) is False
    assert published["written"] is True
    assert confirmed == [tid]
    assert unchanged == []
    assert result_signature(tmp_path, tid) == published["row"]
    assert _receipts(tmp_path) == [tid]


def test_a_refused_recorder_write_keeps_the_stale_notice(tmp_path, monkeypatch):
    """The other False: a write that never landed confirms nothing, so the caller keeps its alarm."""
    import ouroboros.task_results as task_results_mod

    tid, run_id = "t-refused", "run-refused"
    _emit_started(tmp_path, run_id, tid)
    _emit_settled(tmp_path, run_id, tid)
    write_task_result(tmp_path, tid, STATUS_FAILED, delegated_runs_unreconciled=[run_id])

    def _timeout(*_args, **_kwargs):
        raise TimeoutError("lock held elsewhere")

    monkeypatch.setattr(task_results_mod, "patch_document", _timeout)
    confirmed, unchanged = [], []
    assert delegate_terminal.refresh_terminal_reconciliation(
        tmp_path, tid, unchanged=unchanged, confirmed=confirmed) is False
    assert confirmed == []
    assert unchanged == []
    assert load_task_result(tmp_path, tid)["delegated_runs_unreconciled"] == [run_id]
    assert _receipts(tmp_path) == [tid]


def test_settled_stop_reads_its_snapshot_after_the_result_a_sweep_healed(tmp_path, monkeypatch):
    """The Stop path's audit must rest on custody read after the result it compares with. A sweep that heals the row
    in between must not be undone by an older view, and the first notice must not freeze the warning it cleared."""
    from unittest.mock import Mock

    import ouroboros.task_results as task_results_mod
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor import cancel_publication as cp

    env = _kill_env(tmp_path, monkeypatch)
    tid, run_id = "t-sweep-between", "run-between"
    _emit_started(env.drive, run_id, tid)  # still open when the Stop path looks
    write_task_result(env.drive, tid, STATUS_CANCELLED, chat_id=5, delegated_runs_unreconciled=[run_id])
    delivery = Mock(return_value=True)
    monkeypatch.setattr(cp, "_deliver_on_miss", delivery)

    real_load, swept = task_results_mod.load_task_result, {}

    def load_after_a_background_sweep(*args, **kwargs):
        row = real_load(*args, **kwargs)
        task = args[1] if len(args) > 1 else kwargs.get("task_id")
        if not swept and str(task or "") == tid:  # the refresh's own first read of this row
            swept["fired"] = True
            _emit_settled(env.drive, run_id, tid)  # the run ends behind our back
            swept["written"] = delegate_terminal.refresh_terminal_reconciliation(env.drive, tid)
        return row

    monkeypatch.setattr(task_results_mod, "load_task_result", load_after_a_background_sweep)
    assert cp._deliver_settled_stop(env.q, tid, STATUS_CANCELLED, [run_id], deliver=True) is True
    assert swept == {"fired": True, "written": True}
    assert delivery.call_args.kwargs["unreconciled_runs"] == []
    assert load_task_result(env.drive, tid)["delegated_runs_unreconciled"] == []


def test_settled_stop_leaves_a_disclosure_a_concurrent_writer_moved(tmp_path, monkeypatch):
    """Inside the write transaction the row may hold a disclosure another writer published since this audit's basis.
    The Stop path leaves it there, and an audit that confirmed nothing does not retire the caller's own warning."""
    from unittest.mock import Mock

    import ouroboros.task_results as task_results_mod
    from ouroboros.task_results import STATUS_CANCELLED
    from supervisor import cancel_publication as cp

    env = _kill_env(tmp_path, monkeypatch)
    tid, run_id = "t-concurrent", "run-concurrent"
    _emit_started(env.drive, run_id, tid)  # open: our audit still owes it
    write_task_result(env.drive, tid, STATUS_CANCELLED, chat_id=5, delegated_runs_unreconciled=[run_id])
    delivery = Mock(return_value=True)
    monkeypatch.setattr(cp, "_deliver_on_miss", delivery)

    real_write, published = task_results_mod.write_task_result, {}

    def before_our_transaction(*args, **kwargs):
        if not published:  # a concurrent sweep publishes another disclosure after our basis, before our write
            published["row"] = real_write(
                env.drive, tid, STATUS_CANCELLED,
                delegated_runs_unreconciled=["patch:run-other"],
                delegate_terminal_reconciliation={
                    "task_id": tid, "trigger": "sweep_refresh", "outcomes": [],
                    "unreconciled": ["patch:run-other"], "audit_status": "ok", "open_run_ids": [],
                    "pending_invocation_ids": [], "undisposed_patch_run_ids": ["run-other"],
                    "deferred_project_retirements": [], "terminal_runs": []})
        return real_write(*args, **kwargs)

    monkeypatch.setattr(task_results_mod, "write_task_result", before_our_transaction)
    assert cp._deliver_settled_stop(env.q, tid, STATUS_CANCELLED, [run_id], deliver=True) is True
    assert published["row"]["delegated_runs_unreconciled"] == ["patch:run-other"]
    assert load_task_result(env.drive, tid)["delegated_runs_unreconciled"] == ["patch:run-other"]
    assert delivery.call_args.kwargs["unreconciled_runs"] == [run_id]
