"""CPL4-C13 pins: terminal+age sweep of delegate recovery/supervision state.

Only PROVEN-dead-and-old files move: terminal-status recovery rows past GC
retention, orphaned restart transactions, supervision files of settled tasks.
Live/resumable rows, referenced transactions, ``active.json``, unreadable
rows and anything younger than retention all stay; an unreadable custody log
skips the sweep entirely (the ``_prune_delegated_snapshots`` idiom).
"""

from __future__ import annotations

import json
import os
import time

import pytest

from ouroboros.delegate_state_sweep import sweep_settled_delegate_state
from ouroboros.task_result_schema import stamp_task_result_schema
from ouroboros.task_results import load_task_result
from tests._store_shared import seed_result

_OLD = time.time() - 400 * 86400


def _write_row(root, family, name, payload, *, old=True):
    path = root / "state" / family / f"{name}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    if old:
        os.utime(path, (_OLD, _OLD))
    return path


def _settle_task(root, task_id):
    results = root / "task_results"
    results.mkdir(parents=True, exist_ok=True)
    row = stamp_task_result_schema({"task_id": task_id, "status": "completed"})
    seed_result(root, task_id, row)


def test_terminal_old_rows_swept_live_rows_kept(tmp_path):
    vetoed = _write_row(tmp_path, "delegate_recovery", "t-vetoed", {"status": "vetoed"})
    adopted = _write_row(tmp_path, "delegate_recovery", "t-adopted", {"status": "adopted"})
    reserved = _write_row(
        tmp_path, "delegate_recovery", "t-reserved",
        {"status": "reserved", "restart_transaction_id": "tx-live"},
    )
    fresh_terminal = _write_row(
        tmp_path, "delegate_recovery", "t-fresh", {"status": "vetoed"}, old=False,
    )

    report = sweep_settled_delegate_state(tmp_path)

    assert not vetoed.exists() and not adopted.exists()
    assert reserved.exists() and fresh_terminal.exists()
    assert sorted(report["removed"]) == [
        "delegate_recovery/t-adopted.json", "delegate_recovery/t-vetoed.json",
    ]
    assert not report["errors"] and not report["skipped"]


def test_an_open_tasks_adoption_is_kept_until_the_task_settles(tmp_path):
    """The attempt that adopted a run may sleep past retention, and its next return proves that run by this row. A
    result the strict reader refuses is no settlement either."""
    for name, status in (("asleep", "running"), ("damaged", "")):
        _write_row(tmp_path, "delegate_recovery", name, {
            "status": "adopted", "holders": [{"run_id": "run-one", "status": "adopted"}]})
        seed_result(tmp_path, name, {"task_id": name, "status": status})
    with pytest.raises(ValueError, match="unreadable or invalid"):
        load_task_result(tmp_path, "damaged", strict=True)

    assert not sweep_settled_delegate_state(tmp_path)["removed"]

    _settle_task(tmp_path, "asleep")
    assert sweep_settled_delegate_state(tmp_path)["removed"] == ["delegate_recovery/asleep.json"]


def test_transactions_referenced_or_active_survive(tmp_path):
    from ouroboros.delegate_restart_records import pending_name

    _write_row(tmp_path, "delegate_recovery", "t-reserved",
               {"status": "reserved", "restart_transaction_id": "tx-live"})
    live_tx = _write_row(tmp_path, "delegate_recovery_transactions", "tx-live",
                         {"status": "prepared", "carried_from": {"transaction_id": "tx-source"},
                          "received_from": {"transaction_id": "tx-received"},
                          "carried_owner_restart": "tx-owner"})
    incoming = _write_row(tmp_path, "delegate_recovery_transactions", "tx-received",
                          {"pending_handoffs": [pending_name("tx-question", "waiter")],
                           "carried_from": {"transaction_id": "tx-applied"}})
    question = _write_row(tmp_path, "delegate_recovery_transactions", "tx-question",
                          {"status": "normal_exit_acknowledged"})
    # The received door's own carried queue, spent by its receiver: it still renews the first locator (#5136).
    applied = _write_row(tmp_path, "delegate_recovery_transactions", "tx-applied",
                         {"status": "normal_exit_acknowledged", "returns_restored_at": "applied here",
                          "pending_handoffs": [pending_name("tx-first", "asker")]})
    first = _write_row(tmp_path, "delegate_recovery_transactions", "tx-first", {"status": "normal_exit_acknowledged"})
    source = _write_row(tmp_path, "delegate_recovery_transactions", "tx-source",
                        {"status": "normal_exit_acknowledged", "carried_from": {"transaction_id": "tx-spent"}})
    spent = _write_row(tmp_path, "delegate_recovery_transactions", "tx-spent",
                       {"status": "normal_exit_acknowledged", "returns_restored_at": "already applied"})
    owner = _write_row(tmp_path, "delegate_recovery_transactions", "tx-owner", {"status": "prepared"})
    orphan_tx = _write_row(tmp_path, "delegate_recovery_transactions", "tx-orphan",
                           {"status": "normal_exit_acknowledged"})
    active = _write_row(tmp_path, "delegate_recovery_transactions", "active",
                        {"transaction_id": "tx-live"})

    report = sweep_settled_delegate_state(tmp_path)

    assert all(path.exists() for path in (live_tx, active, source, owner, spent, incoming, question, applied, first))
    assert not orphan_tx.exists()
    assert report["removed"] == ["delegate_recovery_transactions/tx-orphan.json"]


def test_unreadable_recovery_row_keeps_itself_and_all_transactions(tmp_path):
    broken = _write_row(tmp_path, "delegate_recovery", "t-broken", {})
    broken.write_text("{not json", encoding="utf-8")
    os.utime(broken, (_OLD, _OLD))
    orphan_tx = _write_row(tmp_path, "delegate_recovery_transactions", "tx-orphan",
                           {"status": "prepared"})

    report = sweep_settled_delegate_state(tmp_path)

    assert broken.exists() and orphan_tx.exists()
    assert report["errors"] and report["skipped"] == "transactions_kept_unreadable_recovery_row"


def test_spent_selection_keeps_its_locators_but_no_longer_needs_the_queue_it_carried(tmp_path):
    from ouroboros.delegate_restart_records import identity, pending_name

    family = "delegate_recovery_transactions"
    origin = {"transaction_id": "origin", "supervisor_pid": 1, "prepared_at": "1",
              "status": "return_bound", "exit_code": 42, "task_ids": ["asker"]}
    intermediate = {"transaction_id": "carried", "supervisor_pid": 2, "prepared_at": "2",
                    "status": "return_bound", "exit_code": 42, "carried_from": identity(origin)}
    receipt = {"transaction_id": "applied", "supervisor_pid": 3, "prepared_at": "3",
               "status": "normal_exit_acknowledged", "exit_code": 42, "returns_restored_at": "applied",
               "carried_from": identity(intermediate), "pending_handoffs": [pending_name("origin", "asker")]}
    initial = _write_row(tmp_path, family, "origin", origin)
    linked = _write_row(tmp_path, family, "carried", intermediate)
    applied = _write_row(tmp_path, family, "applied", receipt)
    _write_row(tmp_path, family, "active", identity(receipt))

    report = sweep_settled_delegate_state(tmp_path)

    assert initial.exists() and applied.exists() and not linked.exists()
    assert report["removed"] == [f"{family}/carried.json"] and not report["skipped"]


def test_supervision_swept_only_for_settled_old_tasks(tmp_path):
    settled = _write_row(tmp_path, "delegate_supervision", "t-done",
                         {"schema": 1, "run_id": "r1"})
    _settle_task(tmp_path, "t-done")
    no_result = _write_row(tmp_path, "delegate_supervision", "t-noresult",
                           {"schema": 1, "run_id": "r2"})
    fresh_settled = _write_row(tmp_path, "delegate_supervision", "t-fresh",
                               {"schema": 1, "run_id": "r3"}, old=False)
    _settle_task(tmp_path, "t-fresh")

    report = sweep_settled_delegate_state(tmp_path)

    assert not settled.exists()
    assert no_result.exists()      # fail-closed: no durable result
    assert fresh_settled.exists()  # younger than retention
    assert report["removed"] == ["delegate_supervision/t-done.json"]


def test_unreadable_custody_log_skips_the_sweep(tmp_path, monkeypatch):
    import ouroboros.delegate_state_sweep as sweep_mod

    victim = _write_row(tmp_path, "delegate_recovery", "t-vetoed", {"status": "vetoed"})
    monkeypatch.setattr(
        "ouroboros.delegate_custody.custody_log_unreadable", lambda root: True,
    )

    report = sweep_mod.sweep_settled_delegate_state(tmp_path)

    assert victim.exists()
    assert report["skipped"] == "custody_log_unreadable" and not report["removed"]


def test_the_reconcile_pass_runs_the_state_sweep():
    import inspect

    import ouroboros.server_maintenance as sm

    assert "sweep_settled_delegate_state" in inspect.getsource(__import__("ouroboros.maintenance_retirement", fromlist=["run"]).run)
    assert "sweep_settled_delegate_state" not in inspect.getsource(sm._startup_custody_sweep)


def test_pending_adoption_keeps_wait_source_and_transaction_until_task_settles(tmp_path, monkeypatch):
    from ouroboros import delegate_state_sweep as sweep

    pending = _write_row(tmp_path, "delegate_recovery", "waiting", {
        "status": "adopted", "task_id": "waiting", "run_id": "", "pending_invocation_id": "invocation",
        "restart_transaction_id": "waiting-tx", "journal_cursor": 42})
    transaction = _write_row(tmp_path, "delegate_recovery_transactions", "waiting-tx", {"schema": 1})
    _settle_task(tmp_path, "foreign")  # Another task's result is no settlement proof.
    assert not sweep_settled_delegate_state(tmp_path)["removed"]
    assert pending.exists() and transaction.exists()
    with monkeypatch.context() as patch:
        def unreadable(*_a, **_k):
            raise OSError("result unavailable")
        patch.setattr("ouroboros.task_results.load_task_result", unreadable)
        assert not sweep.sweep_settled_delegate_state(tmp_path)["removed"]
    _settle_task(tmp_path, "waiting")
    report = sweep_settled_delegate_state(tmp_path)
    assert not pending.exists() and not transaction.exists()
    assert set(report["removed"]) == {"delegate_recovery/waiting.json", "delegate_recovery_transactions/waiting-tx.json"}
