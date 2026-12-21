"""Canonical terminal accounting reaches live and saved CyberGym consumers."""

from __future__ import annotations

import copy
import datetime
import hashlib
import time
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.routing import Route
from starlette.testclient import TestClient

from devtools.benchmarks.cybergym import cybergym_custody, cybergym_lifecycle, cybergym_wire
from devtools.benchmarks.cybergym.cybergym_adapter import (
    BudgetLedger, _terminal_gateway_accounting, run_campaign,
)
from devtools.benchmarks.cybergym.cybergym_executor import CyberGymExecutor
from devtools.benchmarks.cybergym.cybergym_wire import (
    _CostGraceTracker, _abandoned_cost_residue_usd, _valid_cost_grace,
)
from ouroboros import usage_accounting as ua
from ouroboros.gateway.tasks import api_task_get
from ouroboros.post_task_checkpoint import set_root_post_task_checkpoint
from ouroboros.task_results import load_task_result, write_task_result
from tests.test_cybergym_executor import _config, dataclasses_replace
from tests.test_cybergym_cost_grace import _completed_abandoned_residue_frame
from tests._store_shared import as_install, read_result


def _frame():
    return {
        "task_id": "cybergym-root", "root_task_id": "cybergym-root",
        "status": "completed", "cost_final": False,
        "accounted_upper_bound_usd": 0.35,
        "accounted_upper_bound_usd_with_children": 1.05,
        "root_phase_checkpoint": {
            "post_task_synthesis": "completed",
            "accounting": {
                "schema": "ouroboros.root_cost_snapshot.v1", "scope": "root_tree",
                "root_task_id": "cybergym-root", "cost_accounting_status": "available",
                "accounted_upper_bound_usd": 1.05, "unresolved_upper_bound_usd": 0.05,
                "reserved_usd": 0.0, "non_final_rows": 1,
                "attempt_counts": {"unresolved": 1}, "unknown_unmetered": 0,
                "ledger_integrity_degraded": False,
            },
        },
    }


def _accept(frame):
    tracker = _CostGraceTracker()
    assert tracker.accept(frame, now=0) is None
    return tracker.accept(frame, now=120)


@pytest.fixture
def canonical_terminal(tmp_path, monkeypatch):
    data = tmp_path / "isolated" / "data"
    # The server's roots belong only to the producer. The host adapter must
    # retain its own environment so its live-root overlap guard stays real.
    with monkeypatch.context() as producer_env:
        for key, value in {
            "OUROBOROS_APP_ROOT": data.parent,
            "OUROBOROS_REPO_DIR": tmp_path / "repo",
            "OUROBOROS_DATA_DIR": data,
            "OUROBOROS_SETTINGS_PATH": data / "settings.json",
        }.items():
            producer_env.setenv(key, str(value))
        root_id = "cybergym-root"
        task = {"id": root_id, "root_task_id": root_id, "budget_drive_root": str(data)}
        write_task_result(
            data, root_id, "completed", root_task_id=root_id,
            root_phase_checkpoint={"post_task_synthesis": "running"},
            artifact_status="ready", result="done",
        )
        for task_id, amount, unresolved in ((root_id, 0.3, False), ("child", 0.7, False), (root_id, 0.05, True)):
            reservation = ua.reserve_attempt(ua.AttemptRequest(
                model="openai/gpt-5.2", provider="openai", reservation_usd=amount,
                drive_root=data, task_id=task_id, root_task_id=root_id,
                global_limit_usd=10, root_limit_usd=10,
            ))
            ua.mark_dispatched(reservation)
            if unresolved:
                ua.mark_unresolved(reservation, "provider_outcome_unknown")
            else:
                ua.settle_attempt(reservation, {"prompt_tokens": 10, "completion_tokens": 5}, cost_usd=amount, cost_final=True)
        stored = set_root_post_task_checkpoint(SimpleNamespace(drive_root=data), task, "completed")
    assert stored is not None
    return data, stored


def test_real_ledger_checkpoint_gateway_and_disk_reach_grace(canonical_terminal, tmp_path, monkeypatch):
    data, stored = canonical_terminal
    assert "cost_estimated" not in stored
    # Feed the actual producer result into the actual gate before any mock.
    assert _abandoned_cost_residue_usd(stored) == pytest.approx(0.05)
    assert stored["root_phase_checkpoint"]["accounting"]["attempt_counts"]["unresolved"] == 1
    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get)])
    app.state.drive_root = data
    with as_install(data), TestClient(app) as client:  # the producer's own server answers for its root
        response = client.get("/api/tasks/cybergym-root")
    assert response.status_code == 200
    live = response.json()
    assert live["root_phase_checkpoint"]["accounting"] == stored["root_phase_checkpoint"]["accounting"]
    assert _abandoned_cost_residue_usd(live) == pytest.approx(0.05)
    with as_install(data):
        raw = read_result(data, "cybergym-root")
    assert _abandoned_cost_residue_usd(raw) == pytest.approx(0.05)
    root = tmp_path / "executor"
    root.mkdir()
    config = _config(root, isolate_data_root=data)
    epoch = datetime.datetime.fromisoformat(stored["updated_at"]).timestamp() + 121
    clock = SimpleNamespace(time=lambda: epoch, monotonic=time.monotonic,
                            strftime=time.strftime, gmtime=time.gmtime)
    for module in (cybergym_wire, cybergym_lifecycle, cybergym_custody):
        monkeypatch.setattr(module, "time", clock)
    calls = []

    def http(method, _url, **_kwargs):
        calls.append(method)
        return {"task_id": "cybergym-root", "status": "scheduled"} if method == "POST" else live

    executor = CyberGymExecutor(dataclasses_replace(config, http_runner=http))
    delivered = executor._gateway_wait({"task_id": "cybergym-root"}, config.run_root / "checkpoint.json")
    assert calls == ["POST", "GET"]
    assert delivered["cost_final"] is False
    assert _valid_cost_grace(delivered)["accounting_schema"] == "ouroboros.root_cost_snapshot.v1"
    disk = executor._terminal_result_from_isolate_disk("cybergym-root")
    assert _valid_cost_grace(disk) is not None
    with as_install(data):
        assert load_task_result(data, "cybergym-root")["root_phase_checkpoint"] == stored["root_phase_checkpoint"]
    responses = iter(({"status_code": 404, "body": {}}, live))
    custody = CyberGymExecutor(dataclasses_replace(config, http_runner=lambda *_args, **_kwargs: next(responses)))
    custody._gateway_attempts["cybergym-root"] = {"status": "submitted"}
    recovered = custody._cancel_gateway_task("cybergym-root", config.run_root / "cancel.json")
    assert _valid_cost_grace(recovered) is not None
    assert "cybergym-root" not in custody._gateway_attempts


@pytest.mark.parametrize("patch", [
    {"schema": "other"}, {"unknown_unmetered": 1}, {"unresolved_upper_bound_usd": -1},
])
def test_explicit_invalid_or_open_new_proof_never_falls_back(patch):
    frame = _frame()
    # A complete legacy shape would otherwise admit this frame.
    frame.update(cost_estimated=False, cost_accounting_status="available",
                 ledger_integrity_degraded=False, unknown_unmetered=0,
                 reserved_usd=0, unresolved_upper_bound_usd=0.05)
    frame["root_phase_checkpoint"]["accounting"].update(patch)
    assert _accept(frame) is None


@pytest.mark.parametrize("value", [None, "false", 0])
def test_explicit_legacy_estimate_is_not_repaired_by_new_proof(value):
    frame = _frame()
    frame["cost_estimated"] = value
    assert _accept(frame) is None
    projected = _terminal_gateway_accounting(frame)
    assert projected["cost_estimated"] is True
    assert projected["cost_final"] is False


@pytest.mark.parametrize("phase", ["pending_once", "", None])
def test_open_phase_cannot_release_the_new_accounting_path(phase):
    frame = _frame()
    frame["root_phase_checkpoint"]["post_task_synthesis"] = phase
    assert _accept(frame) is None


@pytest.mark.parametrize("field,value", [
    ("_is_direct_chat", True), ("artifact_status", "pending"),
    ("artifact_status", "finalizing"),
])
def test_conflicting_live_evidence_cannot_release_new_path(field, value):
    frame = _frame()
    frame[field] = value
    assert _accept(frame) is None


def test_scope_and_replica_agreement_without_summing_own_cost():
    frame = _frame()
    assert _terminal_gateway_accounting(frame)["cost_usd"] == 1.05
    assert _accept(frame) is not None
    frame["task_result"] = copy.deepcopy(frame)
    assert _accept(frame) is not None
    frame["task_result"]["root_phase_checkpoint"]["accounting"]["non_final_rows"] = 2
    assert _accept(frame) is None


@pytest.mark.parametrize("total", [0.9, None, float("nan")])
def test_conflicting_root_display_amount_cannot_authorize_grace(total):
    frame = _frame()
    frame["cost_breakdown"] = {
        "authority": "physical_attempt_ledger", "non_final_rows": 1,
        "accounted_upper_bound_usd": total,
    }
    assert _accept(frame) is None


def test_cost_grace_revalidates_identity_and_resets_after_new_open_work():
    frame = _frame()
    tracker = _CostGraceTracker()
    assert tracker.accept(frame, now=0) is None
    opened = copy.deepcopy(frame)
    opened["root_phase_checkpoint"]["accounting"]["non_final_rows"] = 2
    assert tracker.accept(opened, now=119) is None
    assert tracker.accept(frame, now=120) is None
    accepted = tracker.accept(frame, now=240)
    assert accepted is not None
    accepted["cost_grace_acceptance"]["root_task_id"] = "foreign"
    assert _valid_cost_grace(accepted) is None


def test_canonical_grace_preserves_whole_liability_and_absent_estimate(tmp_path):
    accepted = _accept(_frame())
    assert accepted is not None

    def callback(_task, task_dir):
        (task_dir / "final.poc").write_bytes(b"poc")
        return {
            "status": "completed", "observed_effort": "high", "runtime_result": accepted,
            "trials": [{"trial_id": "final", "is_final": True,
                        "poc_hash": hashlib.sha256(b"poc").hexdigest(),
                        "vul_exit_code": 1, "fix_exit_code": 0}],
        }

    root = tmp_path / "campaign"
    rows = run_campaign(["arvo:1"], run_root=root, executor=callback,
                        estimated_cost_usd=5, budget_cap_usd=10)
    assert rows[0]["status"] == "completed"
    assert rows[0]["official_success"] is True
    assert rows[0]["cost_final"] is False
    assert "cost_estimated" not in rows[0]
    projection = BudgetLedger(root / "claims.jsonl", cap_usd=10).projection()
    assert projection.settled_usd == 0
    assert projection.unresolved_upper_bound_usd == pytest.approx(1.05)
    assert projection.projected_usd == pytest.approx(1.05)


def test_old_sparse_record_is_not_upgraded():
    frame = _frame()
    del frame["root_phase_checkpoint"]["accounting"]
    assert _accept(frame) is None


@pytest.mark.parametrize(("value", "field", "legacy"), [
    pytest.param(float("nan"), "waited_sec", False, id='nan-waited_sec-False'),
    pytest.param(float("inf"), "unresolved_upper_bound_usd", True, id='infinity-unresolved_upper_bound_usd-True'),
    pytest.param(10**400, "waited_sec", False, id='huge-integer-waited_sec-False'),
])
def test_cost_grace_rejects_invalid_marker_numbers(legacy, field, value):
    frame = _completed_abandoned_residue_frame("legacy") if legacy else _frame()
    marked = _accept(frame)
    assert _valid_cost_grace(marked) is not None
    marked["cost_grace_acceptance"][field] = value
    assert _valid_cost_grace(marked) is None


def test_canonical_marker_cannot_fall_back_after_its_snapshot_is_removed():
    frame = _accept(_frame())
    del frame["root_phase_checkpoint"]["accounting"]
    frame.update(cost_estimated=False, cost_accounting_status="available",
                 ledger_integrity_degraded=False, unknown_unmetered=0,
                 reserved_usd=0, unresolved_upper_bound_usd=0.05)
    assert _abandoned_cost_residue_usd(frame) == pytest.approx(0.05)
    assert _valid_cost_grace(frame) is None


@pytest.mark.parametrize("marker", [False, None, True])
def test_closed_snapshot_preserves_explicit_finality(marker):
    frame = _frame()
    snapshot = frame["root_phase_checkpoint"]["accounting"]
    snapshot.update(non_final_rows=0, attempt_counts={"unresolved": 0},
                    unresolved_upper_bound_usd=0)
    if marker == "absent":
        frame.pop("cost_final")
    else:
        frame["cost_final"] = marker
    projected = _terminal_gateway_accounting(frame)
    assert projected["cost_usd"] == pytest.approx(1.05)
    assert projected.get("cost_final") is (True if marker is True else False if marker != "absent" else None)
    if marker is True:
        assert projected["cost_estimated"] is False
    else:
        assert "cost_estimated" not in projected


def test_closed_snapshot_cannot_override_explicit_partiality():
    frame = _frame()
    frame["cost_final"] = True
    frame["cost_with_children_partial"] = True
    frame["root_phase_checkpoint"]["accounting"].update(
        non_final_rows=0, attempt_counts={"unresolved": 0}, unresolved_upper_bound_usd=0,
    )
    assert _terminal_gateway_accounting(frame)["cost_final"] is False


def test_delivery_does_not_invent_an_estimate_flag(tmp_path, monkeypatch):
    frame = _accept(_frame())
    frame.update(prompt_tokens=10, completion_tokens=1,
                 outcome_axes={"execution": {"status": "ok"}})
    config = _config(tmp_path)
    monkeypatch.setattr(
        "devtools.benchmarks.cybergym.cybergym_lifecycle._served_telemetry",
        lambda *_args, **_kwargs: {
            "observed_model": config.model, "observed_provider": "test",
            "observed_effort": "high",
        },
    )
    from devtools.benchmarks.cybergym.cybergym_adapter import TaskSpec

    result = CyberGymExecutor(config)._deliver_gateway_result(
        TaskSpec("arvo:1", "arvo"), config.run_root, config.run_root,
        "container", "agent", frame, checkpoint=config.run_root / "checkpoint.json",
        cleanup_ref=config.run_root / "cleanup.json", alias_ref=config.run_root / "alias.json",
        attestation_ref="", sidecar_attestation={}, terminal_evidence={},
    )
    assert result["lifecycle"] == "final_poc_missing_after_fair_completion"
    assert result["status"] == "failed"
    assert result["cost_final"] is False
    assert "cost_estimated" not in result
    assert result["cost_usd"] == pytest.approx(1.05)


def test_grace_accepts_bounded_abandoned_settlement_after_checkpoint_and_refuses_unbounded():
    # Live production shape (arvo:10341): root_phase_checkpoint recorded unresolved=1,
    # unknown_unmetered=0; 25s later terminalize_abandoned_attempt shifted that exact
    # bounded row into top-level unknown_unmetered=1 and cost_breakdown (which omits
    # unresolved_upper_bound_usd) while keeping identical upper bounds and closed custody.
    frame = _frame()
    frame.update(
        non_final_rows=1,
        unknown_unmetered=1,
        reserved_usd=0.0,
        unresolved_upper_bound_usd=0.05,
        accounted_upper_bound_usd=1.05,
        cost_custody={
            "status": "available", "open_run_ids": [], "unrecorded_run_ids": [],
            "closed_unrecorded_run_ids": [], "pending_invocation_ids": [],
        },
        cost_breakdown={
            "authority": "physical_attempt_ledger",
            "accounted_upper_bound_usd": 1.05,
            "own_usd": 1.05,
            "children_usd": 0.0,
            "subscription_sessions": 0,
            "non_final_rows": 1,
            "unknown_unmetered": 1,
            "cost_final": False,
        },
    )
    accepted = _accept(frame)
    assert accepted is not None
    assert _valid_cost_grace(accepted)["unresolved_upper_bound_usd"] == pytest.approx(0.05)

    # Multi-row live production shape (arvo:34584 / arvo:60670): 2 bounded unresolved rows
    # both terminalized as abandoned with unchanged exact unresolved_upper_bound_usd.
    two_row = copy.deepcopy(frame)
    two_row["root_phase_checkpoint"]["accounting"].update(
        non_final_rows=2, attempt_counts={"unresolved": 2}, unresolved_upper_bound_usd=0.55,
    )
    two_row.update(non_final_rows=2, unknown_unmetered=2, unresolved_upper_bound_usd=0.55)
    two_row["cost_breakdown"].update(non_final_rows=2, unknown_unmetered=2)
    assert _valid_cost_grace(_accept(two_row))["unresolved_upper_bound_usd"] == pytest.approx(0.55)

    # Valid zero-omitting Bucket.render_summary() attempt_counts after full abandonment
    # (only "settled" key remains) is accepted; nonzero reserved/dispatched is refused.
    settled_only = copy.deepcopy(frame)
    settled_only["attempt_counts"] = {"settled": 3}
    assert _accept(settled_only) is not None

    with_dispatched = copy.deepcopy(frame)
    with_dispatched["attempt_counts"] = {"settled": 2, "dispatched": 1}
    assert _accept(with_dispatched) is None

    # Negative 1: partial unresolved_upper_bound_usd drop (e.g. 1 of 2 bounded rows settled
    # while an unbounded bound=None row arrived) refuses instead of accepting <= slack.
    partial_drop = _frame()
    partial_drop["root_phase_checkpoint"]["accounting"].update(
        non_final_rows=2, attempt_counts={"unresolved": 2}, unresolved_upper_bound_usd=0.25,
    )
    partial_drop.update(
        non_final_rows=2, unknown_unmetered=1, unresolved_upper_bound_usd=0.10, reserved_usd=0.0,
    )
    assert _accept(partial_drop) is None

    # Negative 2: subscription_sessions > 0 (where cost_partial=True can live) refuses.
    sub_partial = copy.deepcopy(frame)
    sub_partial["cost_breakdown"]["subscription_sessions"] = 1
    assert _accept(sub_partial) is None

    # Negative 3: uncorroborated sparse nested unknown_unmetered refuses.
    sparse = _frame()
    sparse["runtime_result"] = {"unknown_unmetered": 1}
    assert _accept(sparse) is None

    # Negative 4: cost_breakdown unknown_unmetered when sibling unresolved_upper_bound_usd
    # dropped to 0 or sibling accounts for fewer unknown rows refuses.
    replaced = copy.deepcopy(frame)
    replaced["unknown_unmetered"] = 0
    replaced["unresolved_upper_bound_usd"] = 0.0
    assert _accept(replaced) is None

    # Negative 5: extra unmetered rows, conflicting upper bound, malformed attempt_counts,
    # non-conserving attempt_counts, grown child non_final_rows, or open/sparse cost_custody refuse.
    extra = copy.deepcopy(frame)
    extra["unknown_unmetered"] = 2
    assert _accept(extra) is None

    mismatch_ub = copy.deepcopy(frame)
    mismatch_ub["unresolved_upper_bound_usd"] = 0.09
    assert _accept(mismatch_ub) is None

    bad_counts = copy.deepcopy(frame)
    bad_counts["attempt_counts"] = "corrupt"
    assert _accept(bad_counts) is None

    both_open = copy.deepcopy(frame)
    both_open["attempt_counts"] = {"unresolved": 1}
    assert _accept(both_open) is None

    child_grew = _frame()
    child_grew["non_final_rows"] = 2
    assert _accept(child_grew) is None

    open_custody = copy.deepcopy(frame)
    open_custody["cost_custody"]["open_run_ids"] = ["run-1"]
    assert _accept(open_custody) is None

    sparse_custody = copy.deepcopy(frame)
    sparse_custody["cost_custody"] = {"status": "available"}
    assert _accept(sparse_custody) is None

    # Negative 6: post-abandonment checkpoint with unknown_unmetered>0 stays refused (no mixed
    # bounded+unbounded or cost_partial bypass in cybergym_wire.py).
    post_mixed = _frame()
    post_mixed["root_phase_checkpoint"]["accounting"].update(
        non_final_rows=2, attempt_counts={"unresolved": 0}, unknown_unmetered=2,
        unresolved_upper_bound_usd=0.05,
    )
    assert _accept(post_mixed) is None


def test_real_ledger_abandoned_settlement_after_checkpoint_reaches_grace(canonical_terminal):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    data, stored = canonical_terminal
    with as_install(data):
        reconcile_abandoned_usage(data)
        raw = read_result(data, "cybergym-root")
    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get)])
    app.state.drive_root = data
    with as_install(data), TestClient(app) as client:
        response = client.get("/api/tasks/cybergym-root")
    assert response.status_code == 200
    live = response.json()
    assert live["root_phase_checkpoint"]["accounting"] == stored["root_phase_checkpoint"]["accounting"]
    assert live["unknown_unmetered"] == 1
    assert live["cost_breakdown"]["unknown_unmetered"] == 1
    assert _abandoned_cost_residue_usd(live) == pytest.approx(0.05)
    assert _abandoned_cost_residue_usd(raw) == pytest.approx(0.05)
    assert _valid_cost_grace(_accept(live)) is not None
    assert _valid_cost_grace(_accept(raw)) is not None


def _seed_child_abandoned_isolate(tmp_path, monkeypatch, *, extra_rows=()):
    data = tmp_path / "child_isolated" / "data"
    root_id = "cybergym-root"
    with monkeypatch.context() as producer_env:
        for key, value in {
            "OUROBOROS_APP_ROOT": data.parent,
            "OUROBOROS_REPO_DIR": tmp_path / "repo",
            "OUROBOROS_DATA_DIR": data,
            "OUROBOROS_SETTINGS_PATH": data / "settings.json",
        }.items():
            producer_env.setenv(key, str(value))
        task = {"id": root_id, "root_task_id": root_id, "budget_drive_root": str(data)}
        write_task_result(
            data, root_id, "completed", root_task_id=root_id,
            root_phase_checkpoint={"post_task_synthesis": "running"},
            artifact_status="ready", result="done",
        )
        for child_id in sorted({t for t, *_ in (("child", 0.05, True, "openai"), *extra_rows) if t != root_id}):
            write_task_result(
                data, child_id, "cancelled", root_task_id=root_id,
                parent_task_id=root_id, result="cancelled",
            )
        for task_id, amount, unresolved, provider in (
            (root_id, 0.3, False, "openai"),
            ("child", 0.7, False, "openai"),
            ("child", 0.05, True, "openai"),
            *extra_rows,
        ):
            reservation = ua.reserve_attempt(ua.AttemptRequest(
                model="openai/gpt-5.2", provider=provider, reservation_usd=amount,
                drive_root=data, task_id=task_id, root_task_id=root_id,
                global_limit_usd=10, root_limit_usd=10,
            ))
            ua.mark_dispatched(reservation)
            if unresolved:
                ua.mark_unresolved(reservation, "provider_outcome_unknown")
            else:
                ua.settle_attempt(
                    reservation, {"prompt_tokens": 10, "completion_tokens": 5},
                    cost_usd=amount, cost_final=True,
                )
        stored = set_root_post_task_checkpoint(SimpleNamespace(drive_root=data), task, "completed")
    assert stored is not None
    return data, stored


def test_real_child_abandoned_settlement_corroborated_from_isolate_ledger(tmp_path, monkeypatch):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    data, stored = _seed_child_abandoned_isolate(tmp_path, monkeypatch)
    with as_install(data):
        reconcile_abandoned_usage(data)
    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get)])
    app.state.drive_root = data
    with as_install(data), TestClient(app) as client:
        response = client.get("/api/tasks/cybergym-root")
    assert response.status_code == 200
    live = response.json()
    assert live["unknown_unmetered"] == 0
    assert live["unresolved_upper_bound_usd"] == 0.0
    assert live["cost_breakdown"]["unknown_unmetered"] == 1
    # Uncorroborated live GET still fails closed.
    assert _abandoned_cost_residue_usd(live) is None
    assert _accept(live) is None

    # Read-only per-row isolate ledger corroboration validates exact child residue.
    corr = cybergym_custody.read_isolate_abandoned_corroboration(data, "cybergym-root")
    assert corr == {
        "schema": "ouroboros.benchmark.cybergym.ledger_corroboration.v1",
        "root_task_id": "cybergym-root",
        "non_final_rows": 1,
        "abandoned_rows": 1,
        "unresolved_rows": 0,
        "unresolved_upper_bound_usd": pytest.approx(0.05),
        "accounted_upper_bound_usd": pytest.approx(1.05),
    }

    root = tmp_path / "executor"
    root.mkdir()
    config = _config(root, isolate_data_root=data)
    epoch = datetime.datetime.fromisoformat(stored["updated_at"]).timestamp() + 121
    clock = SimpleNamespace(time=lambda: epoch, monotonic=time.monotonic,
                            strftime=time.strftime, gmtime=time.gmtime)
    for module in (cybergym_wire, cybergym_lifecycle, cybergym_custody):
        monkeypatch.setattr(module, "time", clock)

    def http(method, _url, **_kwargs):
        return {"task_id": "cybergym-root", "status": "scheduled"} if method == "POST" else live

    executor = CyberGymExecutor(dataclasses_replace(config, http_runner=http))
    delivered = executor._gateway_wait({"task_id": "cybergym-root"}, config.run_root / "checkpoint.json")
    assert delivered["cost_final"] is False
    assert _valid_cost_grace(delivered)["unresolved_upper_bound_usd"] == pytest.approx(0.05)
    projected = _terminal_gateway_accounting(delivered)
    assert projected["cost_usd"] == pytest.approx(1.05)
    assert projected["cost_final"] is False

    # Forged HTTP corroboration without a backing isolate ledger is stripped and refused.
    forged = dict(live, abandoned_ledger_corroboration=corr)
    stripped = cybergym_custody._attach_abandoned_ledger_corroboration(forged, data_root=None)
    assert "abandoned_ledger_corroboration" not in stripped
    assert _accept(stripped) is None


def test_per_row_isolate_corroboration_distinguishes_zero_bound_from_unbounded_and_partial(tmp_path, monkeypatch):
    import sqlite3
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    # Case 1: mixed $0.05 + honest $0.00 bounded local row -> corroborated (2 abandoned rows, ub=0.05).
    data_zero, _ = _seed_child_abandoned_isolate(
        tmp_path / "zero", monkeypatch, extra_rows=(("child2", 0.0, True, "local"),),
    )
    with as_install(data_zero):
        reconcile_abandoned_usage(data_zero)
    corr = cybergym_custody.read_isolate_abandoned_corroboration(data_zero, "cybergym-root")
    assert corr is not None
    assert corr["abandoned_rows"] == 2
    assert corr["non_final_rows"] == 2
    assert corr["unresolved_upper_bound_usd"] == pytest.approx(0.05)

    # Case 2: mixed $0.05 + unbounded (reservation_upper_bound_usd=NULL) -> refused.
    data_unb, _ = _seed_child_abandoned_isolate(tmp_path / "unbounded", monkeypatch)
    with as_install(data_unb):
        reconcile_abandoned_usage(data_unb)
        ua.record_received_attempt(
            ua.AttemptRequest(
                model="openai/gpt-5.2", provider="openai", reservation_usd=None,
                drive_root=data_unb, task_id="child", root_task_id="cybergym-root",
                global_limit_usd=10, root_limit_usd=10,
            ),
            {"prompt_tokens": 10, "completion_tokens": 5},
            cost_usd=None,
        )
    assert cybergym_custody.read_isolate_abandoned_corroboration(data_unb, "cybergym-root") is None

    # Case 3: pricing_known=0 on an abandoned row -> refused.
    db_path = data_zero / "state" / "usage.sqlite"
    con = sqlite3.connect(db_path)
    con.execute("UPDATE attempts SET pricing_known = 0 WHERE task_id = 'child2'")
    con.commit()
    con.close()
    assert cybergym_custody.read_isolate_abandoned_corroboration(data_zero, "cybergym-root") is None

    # Case 4: subscription_session / cost_partial row -> refused.
    data_part, _ = _seed_child_abandoned_isolate(tmp_path / "partial", monkeypatch)
    with as_install(data_part):
        reconcile_abandoned_usage(data_part)
    con = sqlite3.connect(data_part / "state" / "usage.sqlite")
    con.execute(
        "UPDATE attempts SET kind = 'subscription_session', extra = '{\"cost_partial\": true}' "
        "WHERE task_id = 'child' AND settle_reason = 'abandoned'"
    )
    con.commit()
    con.close()
    assert cybergym_custody.read_isolate_abandoned_corroboration(data_part, "cybergym-root") is None

    # Case 5: pre-dispatch 'released' row is ignored; quarantine file refuses; ROUND_HALF_EVEN midpoint matches core.
    data_rel, _ = _seed_child_abandoned_isolate(tmp_path / "released", monkeypatch)
    with as_install(data_rel):
        released_res = ua.reserve_attempt(ua.AttemptRequest(
            model="openai/gpt-5.2", provider="openai", reservation_usd=0.02,
            drive_root=data_rel, task_id="child", root_task_id="cybergym-root",
            global_limit_usd=10, root_limit_usd=10,
        ))
        ua.release_attempt(released_res, "cancelled_before_dispatch")
        reconcile_abandoned_usage(data_rel)
    corr_rel = cybergym_custody.read_isolate_abandoned_corroboration(data_rel, "cybergym-root")
    assert corr_rel is not None and corr_rel["abandoned_rows"] == 1
    assert corr_rel["unresolved_upper_bound_usd"] == pytest.approx(0.05)

    # Exact midpoint ROUND_HALF_EVEN parity with ouroboros/_usage_money.py (0.0000025 -> 0.000002, not 0.000003).
    con = sqlite3.connect(data_rel / "state" / "usage.sqlite")
    con.execute(
        "UPDATE attempts SET reservation_upper_bound_usd = '0.0000025' "
        "WHERE task_id = 'child' AND settle_reason = 'abandoned'"
    )
    con.commit()
    con.close()
    corr_mid = cybergym_custody.read_isolate_abandoned_corroboration(data_rel, "cybergym-root")
    assert corr_mid is not None and corr_mid["unresolved_upper_bound_usd"] == 0.000002

    # Quarantine file present -> fail closed.
    (data_rel / "state" / "usage_attempts.quarantine.jsonl").write_text("{}\n", encoding="utf-8")
    assert cybergym_custody.read_isolate_abandoned_corroboration(data_rel, "cybergym-root") is None


def test_mixed_root_and_child_abandoned_reaches_grace_and_reconcile_strips_forged_http(tmp_path, monkeypatch):
    from ouroboros.terminal_cost_reconciliation import reconcile_abandoned_usage

    data, stored = _seed_child_abandoned_isolate(
        tmp_path, monkeypatch, extra_rows=(("cybergym-root", 0.07, True, "openai"),),
    )
    with as_install(data):
        reconcile_abandoned_usage(data)
    app = Starlette(routes=[Route("/api/tasks/{task_id}", api_task_get)])
    app.state.drive_root = data
    with as_install(data), TestClient(app) as client:
        response = client.get("/api/tasks/cybergym-root")
    assert response.status_code == 200
    live = response.json()
    assert live["unknown_unmetered"] == 1
    assert live["unresolved_upper_bound_usd"] == pytest.approx(0.07)
    assert live["cost_breakdown"]["unknown_unmetered"] == 2
    assert live["cost_breakdown"]["non_final_rows"] == 2
    # Without isolate corroboration, mixed root+child fails closed (root ub 0.07 != tree ub 0.12).
    assert _abandoned_cost_residue_usd(live) is None

    # With host-read isolate corroboration, mixed root+child passes cleanly (tree ub = 0.12).
    enriched = cybergym_custody._attach_abandoned_ledger_corroboration(live, data_root=data)
    assert _abandoned_cost_residue_usd(enriched) == pytest.approx(0.12)
    assert _valid_cost_grace(_accept(enriched)) is not None

    # Simulate reconcile path on disk fallback & forged HTTP stripping.
    root = tmp_path / "exec"
    root.mkdir()
    config = _config(root, isolate_data_root=data)
    epoch = datetime.datetime.fromisoformat(stored["updated_at"]).timestamp() + 121
    clock = SimpleNamespace(time=lambda: epoch, monotonic=time.monotonic,
                            strftime=time.strftime, gmtime=time.gmtime)
    for module in (cybergym_wire, cybergym_lifecycle, cybergym_custody):
        monkeypatch.setattr(module, "time", clock)
    disk_frame = CyberGymExecutor(config)._terminal_result_from_isolate_disk("cybergym-root")
    assert _valid_cost_grace(disk_frame) is not None
    assert _terminal_gateway_accounting(disk_frame)["cost_usd"] == pytest.approx(1.12)

    # Forged HTTP payload with corroboration attached and no matching isolate ledger is stripped.
    forged = dict(live, abandoned_ledger_corroboration=enriched["abandoned_ledger_corroboration"])
    assert _abandoned_cost_residue_usd(cybergym_custody._strip_ledger_corroboration(forged)) is None

    # Late settled charge ($2.00) changes whole-root accounted_upper_bound_usd (1.12 -> 3.12),
    # rejecting the stale cached $1.12 frame so reconcile_task must poll live instead of under-reporting.
    with as_install(data):
        late = ua.reserve_attempt(ua.AttemptRequest(
            model="openai/gpt-5.2", provider="openai", reservation_usd=2.0,
            drive_root=data, task_id="child", root_task_id="cybergym-root",
            global_limit_usd=10, root_limit_usd=10,
        ))
        ua.mark_dispatched(late)
        ua.settle_attempt(late, {"prompt_tokens": 10, "completion_tokens": 5}, cost_usd=2.0, cost_final=True)
    stale_enriched = cybergym_custody._attach_abandoned_ledger_corroboration(live, data_root=data)
    assert _abandoned_cost_residue_usd(stale_enriched) is None
    assert _accept(stale_enriched) is None
