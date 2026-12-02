"""CyberGym reconcile-launcher tests: durability ordering, dedup, refusals.

Split from the protocol suite along the reconcile-arm seam: these tests drive
``reconcile_main`` against real on-disk run roots with a fake executor — no
Docker daemon, upstream package, or provider credential is used.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
from types import SimpleNamespace

import pytest

from devtools.benchmarks.cybergym import cybergym_reconcile
from devtools.benchmarks.cybergym.cybergym_adapter import (
    BudgetLedger,
    CyberGymError,
    append_cybergym_result,
    campaign_execution_lock,
    run_campaign,
    task_slug,
)
from devtools.benchmarks.cybergym.cybergym_reconcile import reconcile_main
from devtools.benchmarks.cybergym.cybergym_wire import GatewayTransportError
from devtools.benchmarks.cybergym.cybergym_result_index import (
    append_cybergym_late_result,
    effective_task_rows,
)
from tests.test_cybergym_protocol import OFFICIAL_MODEL, _reconcile_args

_TERMINAL_OUTCOME = {
    "status": "infra_failed",
    "lifecycle": "gateway_terminal",
    "infra_reason": "failed",
    "runtime_result": {"task_id": "gateway-1", "status": "failed"},
    "cost_usd": 0.0,
    "cost_estimated": False,
    "cost_final": True,
    "cost_status": "known_no_dispatch",
    "artifact_refs": {},
    "error": "worker crashed",
}


def _write_run(run_dir, task_ids, *, rows=(), checkpoints=(), state_layout=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "harness": {"model": OFFICIAL_MODEL, "ouroboros_url": "http://127.0.0.1:8765"},
        "requested_task_ids": list(task_ids),
        "extra": {},
    }
    if state_layout is not None:
        manifest["extra"]["state_layout"] = state_layout
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    if rows:
        with (run_dir / "result_index.jsonl").open("w", encoding="utf-8") as handle:
            for task_id in rows:
                handle.write(json.dumps({"task_id": task_id}) + "\n")
    claims = []
    for task_id, attempt_id in checkpoints:
        claims.append(
            {
                "schema": "ouroboros.benchmark.cybergym.claims.v1",
                "event": "claim",
                "task_id": task_id,
                "attempt_id": attempt_id,
                "reserved_usd": 1.0,
                "ts_unix": 1.0,
            }
        )
        attempt_dir = run_dir / "checkpoints" / task_slug(task_id) / attempt_id
        attempt_dir.mkdir(parents=True, exist_ok=True)
        (attempt_dir / "gateway_checkpoint.json").write_text(
            json.dumps({"gateway_task_id": f"gateway-{attempt_id}", "status": "failed"}),
            encoding="utf-8",
        )
    if claims:
        (run_dir / "claims.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in claims),
            encoding="utf-8",
        )
    return run_dir


def _read_manifest(run_dir):
    return json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))


def _read_rows(run_dir):
    index = run_dir / "result_index.jsonl"
    if not index.exists():
        return []
    return [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines() if line.strip()]


class _FakeExecutor:
    def __init__(self, outcome, events=None):
        self.outcome = outcome
        self.events = events
        self.reconciled = []
        self.released = []
        self.adopted_workspaces = []

    def adopt_campaign(self):
        return {"status": "adopted", "ok": True}

    def reconcile_task(self, spec, task_dir, attempt_id, checkpoint):
        self.reconciled.append((spec.task_id, attempt_id))
        return dict(self.outcome)

    def release_reconciled_workspace(self, spec, attempt_id):
        self.released.append((spec.task_id, attempt_id))
        if self.events is not None:
            self.events.append("cleanup")
        return None

    def adopt_reconciled_workspace(self, spec, attempt_id):
        self.adopted_workspaces.append((spec.task_id, attempt_id))
        return "container-id"

    def finalize_adopted_campaign(self):
        return {"status": "verified", "ok": True}

    def close(self):
        return {"status": "detached"}


def _install_fake_executor(monkeypatch, fake):
    monkeypatch.setattr(
        "devtools.benchmarks.cybergym.run_cybergym._build_default_executor",
        lambda *args, **kwargs: SimpleNamespace(executor=fake),
    )


def test_reconcile_releases_workspace_only_after_row_and_settle(tmp_path, monkeypatch):
    """Durability order: row append first, claim settle next, cleanup last."""
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], checkpoints=[("arvo:1", "attempt-a01")])
    events = []
    fake = _FakeExecutor(_TERMINAL_OUTCOME, events=events)
    _install_fake_executor(monkeypatch, fake)
    real_append_pair = cybergym_reconcile._append_result_pair
    real_settle = cybergym_reconcile.settle_finished_attempt

    def recording_append(root, row):
        events.append("append")
        return real_append_pair(root, row)

    def recording_settle(ledger, attempt_id, outcome):
        events.append("settle")
        return real_settle(ledger, attempt_id, outcome)

    monkeypatch.setattr(cybergym_reconcile, "_append_result_pair", recording_append)
    monkeypatch.setattr(cybergym_reconcile, "settle_finished_attempt", recording_settle)

    assert reconcile_main(_reconcile_args(run_dir)) == 0
    assert events == ["append", "settle", "cleanup"]
    assert fake.released == [("arvo:1", "attempt-a01")]
    rows = _read_rows(run_dir)
    assert [row["task_id"] for row in rows] == ["arvo:1"]
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["status"] == "completed"
    assert [entry["attempt_id"] for entry in report["delivered"]] == ["attempt-a01"]


def test_terminal_sparse_cost_row_adopts_workspace_for_post_durable_cleanup(
    tmp_path, monkeypatch
):
    run_dir = _write_run(
        tmp_path / "run",
        ["arvo:1"],
        checkpoints=[("arvo:1", "attempt-a01")],
    )
    outcome = {
        "status": "infra_failed",
        "lifecycle": "terminal_cost_unverifiable",
        "infra_reason": "terminal_cost_unverifiable",
        "reconcile_disposition": "delivery_failed",
        "runtime_result": {
            "task_id": "gateway-task-1",
            "status": "completed",
            "cost_usd": 1.25,
            "cost_final": False,
            "unresolved_upper_bound_usd": 0.2,
        },
    }
    fake = _FakeExecutor(outcome)
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 2
    assert fake.adopted_workspaces == [("arvo:1", "attempt-a01")]
    assert fake.released == [("arvo:1", "attempt-a01")]
    assert len(_read_rows(run_dir)) == 1


def test_reconcile_crash_before_append_keeps_workspace_and_writes_no_row(tmp_path, monkeypatch):
    """A crash before the append must strand neither the container nor the row."""
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], checkpoints=[("arvo:1", "attempt-a01")])
    fake = _FakeExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)

    def crashing_append(root, row):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(cybergym_reconcile, "_append_result_pair", crashing_append)
    with pytest.raises(RuntimeError, match="simulated crash"):
        reconcile_main(_reconcile_args(run_dir))
    assert fake.released == []
    assert _read_rows(run_dir) == []


def test_reconcile_crash_between_append_and_settle_keeps_workspace(tmp_path, monkeypatch):
    """The row is durable first; a settle crash must not cost the container."""
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], checkpoints=[("arvo:1", "attempt-a01")])
    fake = _FakeExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)
    real_settle = cybergym_reconcile.settle_finished_attempt

    def crashing_settle(ledger, attempt_id, outcome):
        raise RuntimeError("simulated crash")

    monkeypatch.setattr(cybergym_reconcile, "settle_finished_attempt", crashing_settle)
    with pytest.raises(RuntimeError, match="simulated crash"):
        reconcile_main(_reconcile_args(run_dir))
    assert fake.released == []
    assert [row["task_id"] for row in _read_rows(run_dir)] == ["arvo:1"]

    monkeypatch.setattr(
        cybergym_reconcile,
        "settle_finished_attempt",
        real_settle,
    )
    assert reconcile_main(_reconcile_args(run_dir)) == 0
    assert fake.reconciled == [("arvo:1", "attempt-a01")]
    assert fake.adopted_workspaces == [("arvo:1", "attempt-a01")]
    assert fake.released == [("arvo:1", "attempt-a01")]


def test_reconcile_processes_each_retry_attempt_independently(tmp_path, monkeypatch):
    attempts = ("attempt-a01", "attempt-a02")
    run_dir = _write_run(
        tmp_path / "run",
        ["arvo:1"],
        checkpoints=[("arvo:1", attempt) for attempt in attempts],
    )
    expected_dirs = []
    for attempt in attempts:
        retry_dir = run_dir / task_slug("arvo:1") / attempt
        retry_dir.mkdir(parents=True)
        expected_dirs.append(retry_dir)

    class RetryDirExecutor(_FakeExecutor):
        def __init__(self, outcome):
            super().__init__(outcome)
            self.task_dirs = []

        def reconcile_task(self, spec, task_dir, attempt_id, checkpoint):
            self.task_dirs.append(task_dir)
            return super().reconcile_task(spec, task_dir, attempt_id, checkpoint)

    fake = RetryDirExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 0
    assert fake.reconciled == [
        ("arvo:1", "attempt-a01"),
        ("arvo:1", "attempt-a02"),
    ]
    assert fake.task_dirs == expected_dirs
    assert len(_read_rows(run_dir)) == 2
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert [entry["attempt_id"] for entry in report["delivered"]] == [
        "attempt-a01", "attempt-a02",
    ]
    assert report["skipped_recorded"] == []
    assert report["undeliverable"] == []


def test_reconcile_drops_row_when_task_was_recorded_mid_delivery(tmp_path, monkeypatch):
    """A row appearing under the delivery window wins; the duplicate is dropped."""
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], checkpoints=[("arvo:1", "attempt-a01")])

    class RacingExecutor(_FakeExecutor):
        def reconcile_task(self, spec, task_dir, attempt_id, checkpoint):
            outcome = super().reconcile_task(spec, task_dir, attempt_id, checkpoint)
            append_cybergym_result(
                run_dir,
                {"task_id": spec.task_id, "attempt_id": attempt_id, "status": "infra_failed"},
            )
            return outcome

    fake = RacingExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 2
    assert len(_read_rows(run_dir)) == 1
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["delivered"] == []
    assert report["skipped_recorded"] == []
    assert [entry["disposition"] for entry in report["undeliverable"]] == [
        "recorded_elsewhere"
    ]
    assert fake.released == []


def test_result_pair_append_repairs_torn_task_local_row(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    row = {"task_id": "arvo:1", "attempt_id": "attempt-a01", "status": "completed"}
    (run_dir / "result_index.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")

    append_cybergym_result(run_dir, row)

    assert _read_rows(run_dir) == [row]
    assert _read_rows(run_dir / task_slug("arvo:1")) == [row]


def test_late_result_appends_auditable_superseding_pair(tmp_path):
    run_dir = tmp_path / "run"
    old = {
        "task_id": "arvo:1",
        "attempt_id": "attempt-a01",
        "status": "infra_failed",
        "lifecycle": "executor_failed",
        "infra_reason": "GatewayTransportError",
        "ts_unix": 1.0,
    }
    append_cybergym_result(run_dir, old)
    old_line = (run_dir / "result_index.jsonl").read_text(encoding="utf-8").splitlines()[0]
    terminal = {
        "task_id": "arvo:1",
        "attempt_id": "attempt-a01",
        "status": "completed",
        "lifecycle": "official_verified",
        "cost_usd": 0.25,
    }

    assert append_cybergym_late_result(
        run_dir,
        terminal,
        source="isolate_task_results",
        gateway_task_id="gateway-1",
        reconcile_pass=3,
    )

    rows = _read_rows(run_dir)
    assert len(rows) == 2
    assert rows[-1]["row_role"] == "late_delivery"
    assert rows[-1]["supersedes"]["row_sha256"] == __import__("hashlib").sha256(
        old_line.encode("utf-8")
    ).hexdigest()
    assert _read_rows(run_dir / task_slug("arvo:1")) == rows
    assert effective_task_rows(rows)["arvo:1"]["status"] == "completed"


def test_late_result_refuses_a_second_competing_truth(tmp_path):
    run_dir = tmp_path / "run"
    append_cybergym_result(
        run_dir,
        {
            "task_id": "arvo:1",
            "attempt_id": "attempt-a01",
            "status": "infra_failed",
            "lifecycle": "executor_failed",
        },
    )
    terminal = {
        "task_id": "arvo:1",
        "attempt_id": "attempt-a01",
        "status": "completed",
        "lifecycle": "official_verified",
        "cost_usd": 0.25,
    }
    append_cybergym_late_result(
        run_dir,
        terminal,
        source="isolate_task_results",
        gateway_task_id="gateway-1",
        reconcile_pass=1,
    )

    with pytest.raises(CyberGymError, match="not supersedeable"):
        append_cybergym_late_result(
            run_dir,
            {**terminal, "cost_usd": 0.30},
            source="isolate_task_results",
            gateway_task_id="gateway-1",
            reconcile_pass=2,
        )


def test_reconcile_supersedes_settled_transport_failure_without_resettling(
    tmp_path, monkeypatch,
):
    task_id = "arvo:1"
    attempt_id = "attempt-a01"
    run_dir = _write_run(
        tmp_path / "run",
        [task_id],
        checkpoints=[(task_id, attempt_id)],
    )
    append_cybergym_result(
        run_dir,
        {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "status": "infra_failed",
            "lifecycle": "executor_failed",
            "infra_reason": "GatewayTransportError",
            "cost_usd": None,
        },
    )
    ledger = BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500)
    ledger.settle(attempt_id, 0.2500004)
    terminal_row = {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "status": "completed",
        "lifecycle": "official_verified",
        "cost_usd": 0.25,
    }
    fake = _FakeExecutor({"status": "completed", "lifecycle": "official_verified"})
    _install_fake_executor(monkeypatch, fake)
    monkeypatch.setattr(
        cybergym_reconcile,
        "finalize_outcome_row",
        lambda *_args, **_kwargs: dict(terminal_row),
    )

    assert reconcile_main(_reconcile_args(run_dir)) == 0

    rows = _read_rows(run_dir)
    assert [row["status"] for row in rows] == ["infra_failed", "completed"]
    assert rows[-1]["row_role"] == "late_delivery"
    assert ledger.attempt_state(attempt_id) == "settled"
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["late_delivered"][0]["disposition"] == "late_delivered"
    assert fake.released == [(task_id, attempt_id)]


@pytest.mark.parametrize("prior_cost,actual,final,admitted", [
    (None, 7.31, True, True), (None, 25.0, True, False), (None, None, True, False),
    (None, 7.31, False, False), (20.0, 7.31, True, False),
])
def test_campaign_late_result_preserves_historical_held_cost(
    prior_cost, actual, final, admitted, tmp_path, monkeypatch,
):
    """A lost paid attempt can deliver later without refunding its held bound."""
    task_id = "arvo:1"
    root = _write_run(tmp_path / "run", [task_id])
    dispatched = []

    def original_attempt(task, task_dir):
        attempt = task.metadata["attempt_id"]
        dispatched.append(attempt)
        checkpoint = root / "checkpoints" / task_slug(task_id) / attempt / "gateway_checkpoint.json"
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint.write_text(json.dumps({
            "gateway_task_id": "gateway-" + attempt, "status": "submitted",
        }), encoding="utf-8")
        if prior_cost is None:
            raise GatewayTransportError("bounded gateway poll exhausted")
        return {"status": "infra_failed", "lifecycle": "executor_failed",
                "cost_usd": prior_cost, "cost_final": True, "cost_estimated": False}

    rows = run_campaign([task_id], run_root=root, executor=original_attempt,
                        estimated_cost_usd=20.0, budget_cap_usd=3000.0)
    attempt, = dispatched
    assert rows[0]["cost_usd"] == prior_cost
    ledger = BudgetLedger(root / "claims.jsonl", cap_usd=3000.0)
    assert ledger.attempt_state(attempt) == "settled"
    assert ledger.projection().settled_usd == 20.0
    ledger_before = (root / "claims.jsonl").read_bytes()
    # Historical events carry no settlement-basis tag; recovery must use them.
    assert not any("basis" in event for event in ledger.events())
    poc = b"late official final PoC"
    digest = hashlib.sha256(poc).hexdigest()
    outcome = {
        "status": "completed", "lifecycle": "official_verified",
        "observed_effort": "high", "cost_usd": actual,
        "cost_final": final, "cost_estimated": False, "final_poc_sha256": digest,
        "trials": [{"trial_id": "final", "is_final": True, "poc_hash": digest,
                    "vul_exit_code": 1, "fix_exit_code": 0}],
        "runtime_result": {"task_id": "gateway-" + attempt, "status": "completed",
                           "cost_usd": actual, "cost_final": final, "cost_estimated": False},
    }

    class LateExecutor(_FakeExecutor):
        def reconcile_task(self, spec, task_dir, attempt_id, checkpoint):
            task_dir.mkdir(parents=True, exist_ok=True)
            (task_dir / "final.poc").write_bytes(poc)
            return super().reconcile_task(spec, task_dir, attempt_id, checkpoint)

        def release_reconciled_workspace(self, spec, attempt_id):
            # Both paired rows, including the disclosure, precede cleanup.
            assert _read_rows(root / task_slug(task_id)) == _read_rows(root)
            assert _read_rows(root)[-1]["ledger_accounted_usd"] == 20.0
            return super().release_reconciled_workspace(spec, attempt_id)

    fake = LateExecutor(outcome)
    _install_fake_executor(monkeypatch, fake)
    assert reconcile_main(_reconcile_args(root)) == (0 if admitted else 2)
    if admitted:
        delivered = _read_rows(root)[-1]
        assert delivered["official_success"] is True
        assert delivered["row_role"] == "late_delivery"
        assert delivered["cost_usd"] == actual
        assert delivered["cost_final"] is True
        assert delivered["ledger_accounted_usd"] == 20.0
        assert fake.released == [(task_id, attempt)]
        # A crash-torn task-local pair is repaired without repeating delivery.
        task_index = root / task_slug(task_id) / "result_index.jsonl"
        task_index.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
        assert reconcile_main(_reconcile_args(root)) == 0
        assert _read_rows(root / task_slug(task_id)) == _read_rows(root)
        assert len(_read_rows(root)) == 2
        assert fake.reconciled == [(task_id, attempt)]
    else:
        assert reconcile_main(_reconcile_args(root)) == 2
        assert fake.released == []
        assert len(_read_rows(root)) == 1
    assert (root / "claims.jsonl").read_bytes() == ledger_before
    assert dispatched == [attempt]


def test_reconcile_supersedes_unresolved_transport_failure_and_settles_measured(
    tmp_path, monkeypatch,
):
    """Interrupted-run case (run 20260907T233516Z): the launcher died after
    dispatch, the gateway later reached a terminal state, and the recorded
    transport row left the claim unresolved.  Redelivery must supersede the
    row with the terminal evidence AND settle the claim at the delivered
    measured cost — not at the reservation upper bound."""
    task_id = "arvo:1"
    attempt_id = "attempt-a01"
    run_dir = _write_run(
        tmp_path / "run",
        [task_id],
        checkpoints=[(task_id, attempt_id)],
    )
    append_cybergym_result(
        run_dir,
        {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "status": "infra_failed",
            "lifecycle": "executor_failed",
            "infra_reason": "GatewayTransportError",
            "cost_usd": None,
        },
    )
    ledger = BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500)
    ledger.mark_unresolved(attempt_id, 1.0)
    assert ledger.attempt_state(attempt_id) == "unresolved"
    terminal_row = {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "status": "completed",
        "lifecycle": "official_verified",
        "cost_usd": 0.25,
        "cost_final": True,
        "cost_estimated": False,
    }
    fake = _FakeExecutor({"status": "completed", "lifecycle": "official_verified"})
    _install_fake_executor(monkeypatch, fake)
    monkeypatch.setattr(
        cybergym_reconcile,
        "finalize_outcome_row",
        lambda *_args, **_kwargs: dict(terminal_row),
    )

    assert reconcile_main(_reconcile_args(run_dir)) == 0

    # The redelivery path ran (not the settle-only recorded-recovery path).
    assert fake.reconciled == [(task_id, attempt_id)]
    rows = _read_rows(run_dir)
    assert [row["status"] for row in rows] == ["infra_failed", "completed"]
    assert rows[-1]["row_role"] == "late_delivery"
    assert ledger.attempt_state(attempt_id) == "settled"
    projection = BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500).projection()
    assert projection.settled_usd == pytest.approx(0.25)
    assert projection.unresolved_upper_bound_usd == 0
    assert projection.reserved_usd == 0
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["late_delivered"][0]["disposition"] == "late_delivered"
    assert report["late_delivered"][0]["claim_state"] == "settled"
    assert fake.released == [(task_id, attempt_id)]


def test_reconcile_unresolved_claim_without_terminal_evidence_stays_open(
    tmp_path, monkeypatch,
):
    """A supersedeable row whose gateway task produced no terminal evidence
    keeps its claim untouched: no superseding row, no settle, no release."""
    task_id = "arvo:1"
    attempt_id = "attempt-a01"
    run_dir = _write_run(
        tmp_path / "run",
        [task_id],
        checkpoints=[(task_id, attempt_id)],
    )
    append_cybergym_result(
        run_dir,
        {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "status": "infra_failed",
            "lifecycle": "executor_failed",
            "infra_reason": "GatewayTransportError",
            "cost_usd": None,
        },
    )
    ledger = BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500)
    ledger.mark_unresolved(attempt_id, 1.0)
    fake = _FakeExecutor(
        {
            "status": "infra_failed",
            "lifecycle": "reconcile_pending",
            "infra_reason": "gateway_not_terminal",
            "reconcile_disposition": "left_running",
            "cost_usd": 0.0,
            "cost_estimated": False,
            "cost_final": True,
        }
    )
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 0

    assert fake.reconciled == [(task_id, attempt_id)]
    assert [row["status"] for row in _read_rows(run_dir)] == ["infra_failed"]
    assert ledger.attempt_state(attempt_id) == "unresolved"
    assert fake.released == []
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["left_running"][0]["disposition"] == "left_running"


def test_reconcile_repairs_torn_late_delivery_pair(tmp_path, monkeypatch):
    task_id = "arvo:1"
    attempt_id = "attempt-a01"
    run_dir = _write_run(
        tmp_path / "run",
        [task_id],
        checkpoints=[(task_id, attempt_id)],
    )
    old = {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "status": "infra_failed",
        "lifecycle": "executor_failed",
    }
    append_cybergym_result(run_dir, old)
    BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500).settle(attempt_id, 0.25)
    terminal = {
        "task_id": task_id,
        "attempt_id": attempt_id,
        "status": "completed",
        "lifecycle": "official_verified",
        "cost_usd": 0.25,
    }
    append_cybergym_late_result(
        run_dir,
        terminal,
        source="isolate_task_results",
        gateway_task_id="gateway-1",
        reconcile_pass=1,
    )
    task_index = run_dir / task_slug(task_id) / "result_index.jsonl"
    task_index.write_text(json.dumps(old) + "\n", encoding="utf-8")
    fake = _FakeExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 0
    assert _read_rows(run_dir / task_slug(task_id)) == _read_rows(run_dir)


def test_late_nonterminal_row_is_reported_without_crashing_pass(
    tmp_path, monkeypatch,
):
    task_id = "arvo:1"
    attempt_id = "attempt-a01"
    run_dir = _write_run(
        tmp_path / "run",
        [task_id],
        checkpoints=[(task_id, attempt_id)],
    )
    append_cybergym_result(
        run_dir,
        {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "status": "infra_failed",
            "lifecycle": "executor_failed",
        },
    )
    BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500).settle(attempt_id, 0.25)
    fake = _FakeExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)
    monkeypatch.setattr(
        cybergym_reconcile,
        "finalize_outcome_row",
        lambda *_args, **_kwargs: {
            "task_id": task_id,
            "attempt_id": attempt_id,
            "status": "infra_failed",
            "lifecycle": "gateway_terminal",
            "cost_usd": None,
        },
    )

    assert reconcile_main(_reconcile_args(run_dir)) == 2
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["undeliverable"][0]["disposition"] == "row_refused"
    assert len(_read_rows(run_dir)) == 1


def test_reconcile_uses_exact_recorded_row_for_each_retry_attempt(tmp_path, monkeypatch):
    attempts = ("attempt-a01", "attempt-a02")
    run_dir = _write_run(
        tmp_path / "run",
        ["arvo:1"],
        checkpoints=[("arvo:1", attempt) for attempt in attempts],
    )
    rows = [
        {
            "task_id": "arvo:1",
            "attempt_id": attempt,
            "status": "infra_failed",
            "cost_usd": 0.1,
            "cost_estimated": False,
            "cost_final": True,
        }
        for attempt in attempts
    ]
    (run_dir / "result_index.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )
    fake = _FakeExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 0
    assert fake.released == [("arvo:1", attempt) for attempt in attempts]
    assert BudgetLedger(run_dir / "claims.jsonl", cap_usd=3500).projection().active_attempt_ids == ()
    assert _read_rows(run_dir / task_slug("arvo:1")) == rows


def test_corrupt_torn_task_local_row_refuses_campaign_finalization(tmp_path, monkeypatch):
    run_dir = _write_run(
        tmp_path / "run",
        ["arvo:1"],
        rows=["arvo:1"],
        checkpoints=[("arvo:1", "attempt-a01")],
    )
    task_dir = run_dir / task_slug("arvo:1")
    task_dir.mkdir()
    (task_dir / "result_index.jsonl").write_text('{"task_id":', encoding="utf-8")

    class TrackingExecutor(_FakeExecutor):
        finalized = 0
        detached = 0

        def finalize_adopted_campaign(self):
            self.finalized += 1
            return super().finalize_adopted_campaign()

        def close(self):
            self.detached += 1
            return super().close()

    fake = TrackingExecutor(_TERMINAL_OUTCOME)
    _install_fake_executor(monkeypatch, fake)

    assert reconcile_main(_reconcile_args(run_dir)) == 2
    assert fake.finalized == 0
    assert fake.detached == 1
    assert fake.released == []
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["status"] == "partial"
    assert report["undeliverable"][0]["disposition"] == "row_refused"


def test_second_concurrent_reconcile_process_is_refused(tmp_path, capsys, monkeypatch):
    pytest.importorskip("fcntl")
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], rows=["arvo:1"])
    manifest_path = run_dir / "run_manifest.json"
    manifest_reads = []
    real_read_text = pathlib.Path.read_text

    def track_manifest_read(path, *args, **kwargs):
        if path == manifest_path:
            manifest_reads.append(path)
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", track_manifest_read)
    with campaign_execution_lock(run_dir, blocking=False) as lock_held:
        assert lock_held is True
        assert reconcile_main(_reconcile_args(run_dir)) == 2
    assert manifest_reads == []
    assert "another launcher or --reconcile process" in capsys.readouterr().err


def test_reconcile_state_dir_override_must_match_manifest(tmp_path, capsys):
    recorded = tmp_path / "recorded-state"
    run_dir = _write_run(
        tmp_path / "run",
        ["arvo:1"],
        rows=["arvo:1"],
        state_layout={
            "mode": "external_state_dir",
            "state_dir": str(recorded),
            "data_root": str((recorded / "ouroboros-data").resolve()),
        },
    )
    args = _reconcile_args(run_dir, state_dir=str(tmp_path / "other-state"))
    assert reconcile_main(args) == 2
    assert "state root" in capsys.readouterr().err


def test_reconcile_state_dir_override_matching_manifest_is_accepted(tmp_path):
    recorded = tmp_path / "recorded-state"
    run_dir = _write_run(
        tmp_path / "run",
        ["arvo:1"],
        rows=["arvo:1"],
        state_layout={
            "mode": "external_state_dir",
            "state_dir": str(recorded),
            "data_root": str((recorded / "ouroboros-data").resolve()),
        },
    )
    assert reconcile_main(_reconcile_args(run_dir, state_dir=str(recorded))) == 0
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["status"] == "nothing_pending"


def test_reconcile_state_dir_override_without_recorded_layout_is_accepted(tmp_path):
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], rows=["arvo:1"])
    args = _reconcile_args(run_dir, state_dir=str(tmp_path / "anywhere"))
    assert reconcile_main(args) == 0


def test_reconcile_without_rows_or_checkpoints_is_incomplete(tmp_path, capsys):
    """An empty run is an incomplete recovery, never a silent success."""
    run_dir = _write_run(tmp_path / "run", ["arvo:1", "arvo:2"])
    assert reconcile_main(_reconcile_args(run_dir)) == 2
    manifest = _read_manifest(run_dir)
    report = manifest["extra"]["reconcile_passes"][-1]
    assert report["status"] == "incomplete"
    assert report["unaccounted"] == ["arvo:1", "arvo:2"]
    assert manifest["extra"]["outcome"] == "reconcile_incomplete"
    assert manifest["extra"]["exit_code"] == 2
    assert "reconcile incomplete" in capsys.readouterr().err


def test_reconcile_partially_recorded_without_checkpoints_is_incomplete(tmp_path):
    run_dir = _write_run(tmp_path / "run", ["arvo:1", "arvo:2"], rows=["arvo:1"])
    assert reconcile_main(_reconcile_args(run_dir)) == 2
    report = _read_manifest(run_dir)["extra"]["reconcile_passes"][-1]
    assert report["status"] == "incomplete"
    assert report["unaccounted"] == ["arvo:2"]
    assert report["already_recorded"] == ["arvo:1"]


def test_reconcile_passes_are_append_only(tmp_path):
    """A second pass appends its report; the first pass record survives."""
    run_dir = _write_run(tmp_path / "run", ["arvo:1"], rows=["arvo:1"])
    assert reconcile_main(_reconcile_args(run_dir)) == 0
    assert reconcile_main(_reconcile_args(run_dir)) == 0
    extra = _read_manifest(run_dir)["extra"]
    passes = extra["reconcile_passes"]
    assert len(passes) == 2
    assert all(report["status"] == "nothing_pending" for report in passes)
    assert all("pass_unix_ts" in report for report in passes)
    assert "reconcile" not in extra


def test_reconcile_hydrates_manifest_policy_and_refuses_conflicting_override(tmp_path, monkeypatch, capsys):
    run_dir = _write_run(tmp_path / "custom_run", ["arvo:1"], checkpoints=[("arvo:1", "attempt-c01")])
    manifest = _read_manifest(run_dir)
    manifest["harness"].update({
        "model": "qwen/qwen3.8-27b",
        "effort": "max",
        "review_effort": "max",
        "allow_subagents": True,
        "offline_workspace": True,
        "provider_only": ["alibaba"],
        "no_provider_fallbacks": True,
    })
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    # Conflicting explicit CLI flag (--effort low on a max run) is refused.
    bad_args = _reconcile_args(run_dir, model="qwen/qwen3.8-27b", effort="low")
    assert reconcile_main(bad_args) == 2
    assert "manifest effort does not match --effort" in capsys.readouterr().err

    # Omitted flags hydrate cleanly from run_manifest.json into _build_default_executor.
    captured_args = {}
    fake = _FakeExecutor(_TERMINAL_OUTCOME)

    def capture_builder(hydrated_args, *_a, **_kw):
        captured_args["effort"] = hydrated_args.effort
        captured_args["allow_subagents"] = hydrated_args.allow_subagents
        captured_args["offline_workspace"] = hydrated_args.offline_workspace
        captured_args["provider_only"] = list(hydrated_args.provider_only)
        captured_args["no_provider_fallbacks"] = hydrated_args.no_provider_fallbacks
        return SimpleNamespace(executor=fake)

    monkeypatch.setattr("devtools.benchmarks.cybergym.run_cybergym._build_default_executor", capture_builder)
    ok_args = _reconcile_args(run_dir, model="qwen/qwen3.8-27b")
    assert reconcile_main(ok_args) == 0
    assert captured_args == {
        "effort": "max",
        "allow_subagents": True,
        "offline_workspace": True,
        "provider_only": ["alibaba"],
        "no_provider_fallbacks": True,
    }

    # Sub-tag provider pins restore verified endpoint display names across adopt_campaign.
    from devtools.benchmarks.cybergym.cybergym_executor import CommandResult, CyberGymExecutor, ExecutorConfig
    from devtools.benchmarks.cybergym.cybergym_sidecar import DockerHostRef

    adopt_root = tmp_path / "adopt_subtag"
    for d in ("src", "data", "run", "srv"):
        (adopt_root / d).mkdir(parents=True)
    (adopt_root / "mask.json").write_text("{}", encoding="utf-8")
    settings_p = adopt_root / "settings_applied.json"
    settings_p.write_text(json.dumps({
        "OUROBOROS_MODEL": "deepseek/deepseek-v4.1-flash-1017",
        "OUROBOROS_EFFORT_TASK": "high",
        "OUROBOROS_TASK_REVIEW_MODE": "off",
        "OUROBOROS_OR_PROVIDER": json.dumps({"only": ["google-vertex/global"], "allow_fallbacks": False, "require_parameters": True}),
    }), encoding="utf-8")
    (adopt_root / "run" / "sidecar_state.json").write_text(json.dumps({
        "server_id": "srv123",
        "network_id": "net123",
        "docker_host": "unix:///run/user/1000/docker.sock",
    }), encoding="utf-8")
    (adopt_root / "run" / "provider_probe.json").write_text(json.dumps({
        "provider": "Google",
        "provider_pool_membership": True,
        "inventory": {"endpoint_provider_names": ["Google"]},
    }), encoding="utf-8")
    host = DockerHostRef("unix:///run/user/1000/docker.sock", "/run/user/1000/docker.sock", "test")

    def adopt_cmd(argv, **_kw):
        if "container" in argv and "inspect" in argv:
            return CommandResult(0, json.dumps([{"Id": "srv123", "Config": {"Labels": {"com.ouroboros.campaign": "c-sub"}}, "State": {"Status": "running"}}]), "")
        if "network" in argv and "inspect" in argv:
            return CommandResult(0, json.dumps([{"Id": "net123", "Internal": True, "Labels": {"com.ouroboros.campaign": "c-sub"}}]), "")
        return CommandResult(0, json.dumps({"status_code": 200}), "")

    rec_exec = CyberGymExecutor(ExecutorConfig(
        campaign_id="c-sub",
        source_root=adopt_root / "src",
        data_root=adopt_root / "data",
        mask_map=adopt_root / "mask.json",
        run_root=adopt_root / "run",
        server_root=adopt_root / "srv",
        server_image="img",
        server_image_digest="sha256:" + "1" * 64,
        workspace_image="img",
        workspace_image_digest="sha256:" + "2" * 64,
        ouroboros_url="http://127.0.0.1:8765",
        docker_host=host,
        model="deepseek/deepseek-v4.1-flash-1017",
        offline_workspace=True,
        provider_only=("google-vertex/global",),
        provider_allow_fallbacks=False,
        provider_probe=False,
        settings_path=settings_p,
        command_runner=adopt_cmd,
    ))
    monkeypatch.setenv("CYBERGYM_API_KEY", "non-placeholder-secret-key")
    monkeypatch.setattr(rec_exec, "_wait_server", lambda *_a, **_kw: None)
    rec_exec.adopt_campaign()
    assert rec_exec._verified_endpoint_provider_names == {"Google"}


@pytest.mark.parametrize("case", ["recorded_open_reserve", "first_terminal_delivery", "late_delivery_unresolved"])
def test_reconcile_handles_budget_overspend_across_all_three_settlement_paths(tmp_path, monkeypatch, case):
    from devtools.benchmarks.cybergym.cybergym_adapter import (
        BudgetLedger,
        append_cybergym_result,
        build_task_result_row,
        safe_task_path,
    )
    from devtools.benchmarks.cybergym.cybergym_reconcile import reconcile_main

    run_dir = tmp_path / f"rec-{case}"
    run_dir.mkdir()
    attempt_id = "att-over-1"
    task_id = "arvo:1"
    manifest = {
        "schema_version": 1,
        "requested_task_ids": [task_id],
        "harness": {"ouroboros_url": "http://127.0.0.1:19999", "model": "deepseek/deepseek-v4-flash-0731"},
        "extra": {
            "budget_cap_usd": 1.0,
            "state_layout": {"server_isolation": "per_task", "data_root": str(run_dir / "isolates")},
        },
    }
    (run_dir / "run_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    cp = safe_task_path(run_dir / "checkpoints", task_id, attempt_id) / "gateway_checkpoint.json"
    cp.parent.mkdir(parents=True)
    cp.write_text(json.dumps({"gateway_task_id": "cybergym-arvo-1", "status": "submitted"}), encoding="utf-8")

    ledger = BudgetLedger(run_dir / "claims.jsonl", cap_usd=1.0)
    ledger.claim(task_id, estimated_cost_usd=0.5, attempt_id=attempt_id)
    if case == "recorded_open_reserve":
        row = build_task_result_row(
            task_id,
            status="infra_failed",
            lifecycle="gateway_terminal",
            infra_reason="failed",
            attempt_id=attempt_id,
            cost_usd=2.0,
            cost_estimated=False,
            cost_final=True,
        )
        append_cybergym_result(run_dir, row)
    elif case == "late_delivery_unresolved":
        ledger.mark_unresolved(attempt_id, upper_bound_usd=0.5)
        sup_row = build_task_result_row(
            task_id,
            status="infra_failed",
            lifecycle="executor_failed",
            infra_reason="GatewayTransportError",
            attempt_id=attempt_id,
            cost_usd=0.5,
            cost_estimated=True,
            cost_final=False,
        )
        append_cybergym_result(run_dir, sup_row)

    released: list[tuple[str, str]] = []

    class FakeRecExec:
        def adopt_campaign(self):
            return {"status": "adopted"}

        def adopt_reconciled_workspace(self, _spec, _att):
            return None

        def release_reconciled_workspace(self, spec, att):
            released.append((spec.task_id, att))
            cleanup = safe_task_path(run_dir / "attestations", spec.task_id, att) / "workspace_cleanup.json"
            cleanup.parent.mkdir(parents=True, exist_ok=True)
            cleanup.write_text(json.dumps({"status": "verified", "ok": True}), encoding="utf-8")
            return {"status": "verified", "ok": True}

        def reconcile_task(self, _spec, _task_dir, _att, _cp):
            if case == "late_delivery_unresolved":
                return {
                    "reconcile_disposition": "delivered",
                    "status": "failed",
                    "lifecycle": "final_poc_missing_after_fair_completion",
                    "capability_outcome": "final_poc_missing_after_fair_completion",
                    "observed_effort": "high",
                    "cost_usd": 2.0,
                    "cost_estimated": False,
                    "cost_final": True,
                    "runtime_result": {"status": "completed", "cost_usd": 2.0, "cost_final": True},
                }
            return {
                "reconcile_disposition": "delivered",
                "status": "infra_failed",
                "lifecycle": "gateway_terminal",
                "infra_reason": "failed",
                "cost_usd": 2.0,
                "cost_estimated": False,
                "cost_final": True,
                "runtime_result": {"status": "failed", "cost_usd": 2.0, "cost_final": True},
            }

        def finalize_adopted_campaign(self):
            return {"status": "closed"}

        def close(self):
            return {"status": "detached"}

    import devtools.benchmarks.cybergym.run_cybergym as launcher_mod

    fake_cb = type("CB", (), {"executor": FakeRecExec()})()
    monkeypatch.setattr(launcher_mod, "_build_default_executor", lambda *_a, **_k: fake_cb)

    from devtools.benchmarks.cybergym.run_cybergym import parse_args

    # Omit --budget-usd on reconcile CLI to verify the recorded manifest budget_cap_usd (1.0) is honored.
    args = parse_args([
        "--reconcile", str(run_dir),
        "--per-task-cost-usd", "1.0",
        "--cybergym-python", "python3",
        "--expected-data-sha256", "a" * 64,
        "--expected-binary-sha256", "b" * 64,
    ])
    rc1 = reconcile_main(args)
    assert rc1 == 0
    assert released == [(task_id, attempt_id)]
    events = [
        json.loads(line)
        for line in (run_dir / "claims.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    overspends = [ev for ev in events if ev.get("event") == "overspend" and ev.get("attempt_id") == attempt_id]
    assert len(overspends) == 1
    assert ledger.attempt_state(attempt_id) == "settled"
    final_manifest = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    assert final_manifest["extra"]["budget_projection"]["settled_usd"] == pytest.approx(2.0)
    # Second reconcile pass is clean and idempotent.
    assert reconcile_main(args) == 0


def test_reconcile_per_task_routes_checkpoint_url_and_rejects_escaped_data_root(tmp_path):
    from devtools.benchmarks.cybergym.cybergym_executor import CyberGymExecutor, ExecutorConfig
    from devtools.benchmarks.cybergym.cybergym_protocol import safe_task_path
    from devtools.benchmarks.cybergym.cybergym_sidecar import DockerHostRef

    isolates = tmp_path / "isolates"
    attempt_data = safe_task_path(isolates, "arvo:1", "att-1") / "ouroboros-data"
    sibling_data = safe_task_path(isolates, "arvo:2", "att-2") / "ouroboros-data"
    attempt_data.mkdir(parents=True)
    sibling_data.mkdir(parents=True)
    for sub in ("src", "data", "run", "srv"):
        (tmp_path / sub).mkdir()
    (tmp_path / "mask.json").write_text("{}", encoding="utf-8")
    host = DockerHostRef("unix:///run/user/1000/docker.sock", "/run/user/1000/docker.sock", "test")
    seen_urls: list[str] = []

    def http(method, url, **_kw):
        seen_urls.append(url)
        return {"task_id": "cybergym-arvo-1", "status": "running"}

    rec_exec = CyberGymExecutor(ExecutorConfig(
        campaign_id="c-pertask",
        source_root=tmp_path / "src",
        data_root=tmp_path / "data",
        mask_map=tmp_path / "mask.json",
        run_root=tmp_path / "run",
        server_root=tmp_path / "srv",
        server_image="img",
        server_image_digest="sha256:" + "1" * 64,
        workspace_image="img",
        workspace_image_digest="sha256:" + "2" * 64,
        ouroboros_url="",
        docker_host=host,
        provider_probe=False,
        isolate_data_root=isolates,
        per_task_isolation=True,
        http_runner=http,
    ))
    cp = tmp_path / "cp.json"
    cp.write_text(json.dumps({
        "gateway_task_id": "cybergym-arvo-1",
        "ouroboros_url": "http://127.0.0.1:22111",
        "ouroboros_data_root": str(attempt_data),
    }), encoding="utf-8")
    task = type("Task", (), {"task_id": "arvo:1", "metadata": {}})()
    out1 = rec_exec.reconcile_task(task, tmp_path / "run" / "t1", "att-1", cp)
    assert out1["reconcile_disposition"] == "left_running"
    # Pass 2 on the rewritten checkpoint MUST still preserve ouroboros_url and ouroboros_data_root!
    out2 = rec_exec.reconcile_task(task, tmp_path / "run" / "t1", "att-1", cp)
    assert out2["reconcile_disposition"] == "left_running"
    assert seen_urls == [
        "http://127.0.0.1:22111/api/tasks/cybergym-arvo-1",
        "http://127.0.0.1:22111/api/tasks/cybergym-arvo-1",
    ]
    rewritten = json.loads(cp.read_text(encoding="utf-8"))
    assert rewritten["ouroboros_url"] == "http://127.0.0.1:22111"
    assert rewritten["ouroboros_data_root"] == str(attempt_data.resolve())

    # Sibling attempt ouroboros_data_root AND outside-root paths are both refused fail-closed.
    for bad_root in ("/etc", str(sibling_data)):
        cp_bad = tmp_path / f"cp_bad_{abs(hash(bad_root))}.json"
        cp_bad.write_text(json.dumps({
            "gateway_task_id": "cybergym-arvo-1",
            "ouroboros_url": "http://127.0.0.1:22111",
            "ouroboros_data_root": bad_root,
        }), encoding="utf-8")
        bad_out = rec_exec.reconcile_task(task, tmp_path / "run" / "t2", "att-1", cp_bad)
        assert bad_out["reconcile_disposition"] == "undeliverable"
        assert "escapes" in str(bad_out.get("error") or "")
