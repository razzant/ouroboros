"""A due first evidence block and an imported receipt state what the ledger says, whichever writer lands last."""
from __future__ import annotations

import json

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_usage, usage_store
from ouroboros import session_cost_correction as correction
from ouroboros.delegate_collection import record_terminal_money
from ouroboros.delegate_evidence import task_execution_evidence
from ouroboros.task_results import load_task_result, write_task_result
from tests.test_session_cost_correction import (
    booked as booked, correct, estimate, listing, nested, owed, paid_by_an_earlier_release, store_result, unreadable,  # noqa: F401
    without_ledger)
from tests.test_session_cost_coverage import cash_reply, start
from tests.test_terminal_cost_reconciliation import attempt, dirty, env as env  # noqa: F401 - fixture


@pytest.mark.parametrize("debt", ["owed", "paid", "no-receipt"])
@pytest.mark.parametrize("rival", ["absent", "later", "lost"])
def test_a_correction_acknowledged_before_the_first_evidence_block_still_reaches_it(env, booked, monkeypatch, debt, rival):
    """One refresh writes its older reading last, or just before a rival that read the correction writes or loses its own."""
    from ouroboros import delegate_terminal, server_maintenance, store

    root, tid, rewrite, landed = booked, "task-run-one", delegate_terminal._rewrite_execution_evidence, []
    store_result(root, tid, actual_substrate="native_only", delegated_runs_started=1, delegated_runs_settled=0)
    if debt != "owed":
        paid_by_an_earlier_release(root, tid)
    if debt == "no-receipt":
        with store.open_store(root, write=True) as txn:
            txn.delete_row("delegated_runs", tid)

    def corrected_first(*older):
        def older_lands_first(*newer):
            landed.append(rewrite(*older))
            if rival == "lost":
                raise store.StoreBusy("synthetic lost evidence write", reason="contention")
            rewrite(*newer)

        assert correct(root, listing(root))["status"] == "applied"
        server_maintenance._reconcile_abandoned_usage(root)
        assert tid not in dirty(env)
        patch.setattr(delegate_terminal, "_rewrite_execution_evidence", older_lands_first)
        if rival != "absent":
            delegate_terminal.refresh_terminal_reconciliation(root, tid)
        patch.setattr(delegate_terminal, "_rewrite_execution_evidence", rewrite)  # only the rival loses its write
        if not landed:
            rewrite(*older)

    with monkeypatch.context() as patch:
        patch.setattr(delegate_terminal, "_rewrite_execution_evidence", lambda *args: (
            patch.setattr(delegate_terminal, "_rewrite_execution_evidence", rewrite), corrected_first(*args)))
        assert delegate_terminal.refresh_terminal_reconciliation(root, tid) is True
    for _sweep in range(2):
        server_maintenance._reconcile_abandoned_usage(root)
        delegate_terminal.refresh_recently_settled_terminals(root)
    evidence = nested(root, tid)
    assert evidence["subscription_cost_usd"] is None and evidence["subscription_cost_partial"] is True
    assert evidence["delegated_runs_settled"] == 1 and not owed(root, tid) and tid not in dirty(env)
    without_ledger(monkeypatch)
    assert delegate_terminal.refresh_recently_settled_terminals(root) == 0 and nested(root, tid) == evidence


def test_an_imported_unresolved_result_gets_one_reading_of_the_run_it_had_not_counted(env, tmp_path_factory, monkeypatch):
    """Its rebuilt receipt advances the settled count, so the earlier subtotal may not stay beside it."""
    from ouroboros import server_maintenance, startup_migrations, store
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals
    from ouroboros.usage_ledger import LEDGER_REL

    source, root = env.root, tmp_path_factory.mktemp("legacy")
    write_task_result(source, "tree", "running", root_task_id="tree")
    late = [start(source, run, task, "tree") for run, task in (
        ("run-late", "partial"), ("run-lone", "blockless"), ("run-kept", "replaced"))]
    for run, task in (("run-paid", "partial"), ("run-done", "reconciled")):
        assert record_terminal_money(source, start(source, run, task, "tree"), cash_reply(2))["settled"] is True
        store_result(source, task, delegated_runs_unreconciled=["run-late"] if task == "partial" else [],
                     subagent_envelope={"execution_evidence": task_execution_evidence(source, task)})
    store_result(source, "blockless", delegated_runs_unreconciled=["run-lone"])
    write_task_result(source, "replaced", "interrupted", delegated_runs_unreconciled=["run-kept"],  # no refresh pays it
                      subagent_envelope={"execution_evidence": task_execution_evidence(source, "replaced")})
    assert (nested(source, "partial")["delegated_runs_settled"], nested(source, "partial")["subscription_cost_usd"]) == (1, 2)
    for entry in late:
        assert record_terminal_money(source, entry, cash_reply(0.5))["settled"] is True
    usage_store.export_journal(source)
    for name in ("logs/events.jsonl", str(LEDGER_REL)):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes((source / name).read_bytes())
    for task in ("replaced", *(tasks := ("partial", "reconciled", "blockless"))):
        (root / "task_results").mkdir(exist_ok=True)
        (root / f"task_results/{task}.json").write_text(json.dumps(load_task_result(source, task)), encoding="utf-8")
    custody._CUSTODY.clear()
    startup_migrations.prepare_startup_state(root)
    with store.open_store(root, write=False) as txn:
        debts = txn.set_rows("delegated_runs")
    assert not any(facts.get("cost_revision") for facts in debts.values())  # the count alone names what nobody read
    quiet, stated = load_task_result(root, "reconciled"), nested(root, "partial")
    refresh_recently_settled_terminals(root)  # the ledger still waits for its own import: unread, so nothing moves
    assert nested(root, "partial") == stated and owed(root, "partial")
    server_maintenance._reconcile_abandoned_usage(root)
    refresh_recently_settled_terminals(root)
    evidence = nested(root, "partial")
    assert (evidence["delegated_runs_settled"], evidence["subscription_cost_usd"]) == (2, 2.5)
    assert not owed(root, *tasks) and load_task_result(root, "reconciled") == quiet
    without_ledger(monkeypatch)
    assert refresh_recently_settled_terminals(root) == 0 and nested(root, "partial") == evidence


def test_a_cost_pass_acknowledges_only_after_the_due_first_block_is_stated(env, booked, monkeypatch):
    from ouroboros import delegate_bootstrap_identity, server_maintenance

    root, tid = booked, "task-run-one"
    store_result(root, tid, actual_substrate="native_only", delegated_runs_started=1, delegated_runs_settled=0)
    before, stale = load_task_result(root, tid), task_execution_evidence(root, tid)
    assert stale["subscription_cost_usd"] == 1.25 and correct(root, listing(root))["status"] == "applied"

    def unread_identity(*_args):
        raise OSError("synthetic unread bootstrap identity")

    for owner, reader, failing in ((delegate_custody_usage, "_recorded_session_costs", unreadable),
                                   (delegate_bootstrap_identity, "read_identity", unread_identity)):
        with monkeypatch.context() as patch:
            patch.setattr(owner, reader, failing)
            server_maintenance._reconcile_abandoned_usage(root)
        assert tid in dirty(env) and "subagent_envelope" not in load_task_result(root, tid), reader
    store_result(root, tid, subagent_envelope={"execution_evidence": stale})  # lands after the pass read its result
    assert correction.restate_stored_session_costs(root, tid, before) is False and nested(root, tid) == stale
    server_maintenance._reconcile_abandoned_usage(root)
    assert nested(root, tid)["subscription_cost_usd"] is None and tid not in dirty(env)
    without_ledger(monkeypatch)
    stated = load_task_result(root, tid)
    no_mirror = {key: value for key, value in before.items() if key != "actual_substrate"}
    for row in (no_mirror, {**before, "actual_substrate": "harness_attempted"}, {**before, "status": "interrupted"}):
        assert correction.restate_stored_session_costs(root, tid, row) is True
    assert load_task_result(root, tid) == stated


@pytest.mark.parametrize("last", ["cost-pass", "payment"])
def test_a_first_block_read_between_two_settlements_never_outlives_the_later_payment(env, monkeypatch, last):
    """The second charge is booked but not SETTLED when one writer reads; the other reads both and lands on either side."""
    from ouroboros import delegate_terminal, server_maintenance

    root, tid = env.root, "two-runs"
    write_task_result(root, "tree", "running", root_task_id="tree")
    first, second = (start(root, run, tid, "tree") for run in ("run-first", "run-second"))
    store_result(root, tid, actual_substrate="native_only", delegated_runs_started=2, delegated_runs_settled=0)
    assert record_terminal_money(root, first, cash_reply(2))["settled"] is True
    emit, rewrite, read = custody.emit, delegate_terminal._rewrite_execution_evidence, []

    def booked_only(drive, kind, *args, **kwargs):
        return False if kind == custody.SETTLED else emit(drive, kind, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(custody, "emit", booked_only)
        record_terminal_money(root, second, cash_reply(0.5))
    attempt(env, tid)  # the task's own model call is what brings the cost pass here
    assert not custody.replay(root)["run-second"].settled and tid in dirty(env)

    def settled_meanwhile(*older):
        """The cost pass has read $2; its write lands before or after the refresh that pays the second settlement."""
        monkeypatch.setattr(delegate_terminal, "_rewrite_execution_evidence", rewrite)
        read.append(older[3]["subscription_cost_usd"])
        record_terminal_money(root, custody.replay(root)["run-second"], cash_reply(0.5))

        def refresh_write(*newer):
            if len(read) == 1:  # the refresh read both charges; the older reading lands first
                read.append(newer[3]["subscription_cost_usd"])
                rewrite(*older)
            return rewrite(*newer)

        with monkeypatch.context() as patch:
            if last == "payment":
                patch.setattr(delegate_terminal, "_rewrite_execution_evidence", refresh_write)
            delegate_terminal.refresh_terminal_reconciliation(root, tid)
        if last == "cost-pass":
            rewrite(*older)

    monkeypatch.setattr(delegate_terminal, "_rewrite_execution_evidence", settled_meanwhile)
    server_maintenance._reconcile_abandoned_usage(root)
    assert read == ([2, 2.5] if last == "payment" else [2]) and custody.replay(root)["run-second"].settled
    for _sweep in range(2):
        server_maintenance._reconcile_abandoned_usage(root)
        delegate_terminal.refresh_recently_settled_terminals(root)
    evidence = nested(root, tid)
    assert (evidence["delegated_runs_settled"], evidence["subscription_cost_usd"]) == (2, 2.5)
    assert not owed(root, tid) and tid not in dirty(env)
    without_ledger(monkeypatch)
    assert delegate_terminal.refresh_recently_settled_terminals(root) == 0 and nested(root, tid) == evidence


@pytest.mark.parametrize("counted", [0, 1], ids=["none-counted", "one-counted"])
@pytest.mark.parametrize("upgrade", ["in-place", "reimport"])
def test_a_receipt_an_earlier_release_paid_without_restating_gets_one_reading(env, monkeypatch, upgrade, counted):
    """v7.14.8 restated nothing and its successor no copy that counted no run; then the evidence write was lost."""
    from ouroboros import startup_migrations, store, store_import, store_switch
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals

    root, tid = env.root, "held"
    write_task_result(root, "tree", "running", root_task_id="tree")
    first, late = (start(root, run, tid, "tree") for run in ("run-first", "run-late"))
    if counted:
        assert record_terminal_money(root, first, cash_reply(2))["settled"] is True
    store_result(root, tid, delegated_runs_unreconciled=[],
                 subagent_envelope={"execution_evidence": task_execution_evidence(root, tid)})
    for entry, spend in ((first, 2), (late, 0.5))[counted:]:
        assert record_terminal_money(root, entry, cash_reply(spend))["settled"] is True
    paid_by_an_earlier_release(root, tid)
    if upgrade == "reimport":
        store_import.export_facts(root)
        store_switch._retire(root)
        custody._CUSTODY.clear()
        startup_migrations.prepare_startup_state(root)
    with store.open_store(root, write=False) as txn:
        assert "run-late" in txn.get_row("delegated_runs", tid)["closed_runs"]
    refresh_recently_settled_terminals(root)
    evidence = nested(root, tid)
    assert (evidence["delegated_runs_settled"], evidence["subscription_cost_usd"]) == (2, 2.5)
    assert not owed(root, tid)
    without_ledger(monkeypatch)
    assert refresh_recently_settled_terminals(root) == 0 and nested(root, tid) == evidence


def test_an_older_reading_that_lands_during_the_reading_of_an_advance_does_not_outlive_it(env, monkeypatch):
    """No debt gates that reading and its receipt goes with it: the reading that counts more settlements is the later."""
    from ouroboros import delegate_terminal

    root, tid, rewrite = env.root, "held", delegate_terminal._rewrite_execution_evidence
    write_task_result(root, "tree", "running", root_task_id="tree")
    first, late = (start(root, run, tid, "tree") for run in ("run-first", "run-late"))
    none_counted = task_execution_evidence(root, tid)
    assert record_terminal_money(root, first, cash_reply(2))["settled"] is True
    older = task_execution_evidence(root, tid)
    store_result(root, tid, subagent_envelope={"execution_evidence": none_counted})
    assert record_terminal_money(root, late, cash_reply(0.5))["settled"] is True
    paid_by_an_earlier_release(root, tid)

    def older_lands_first(*newer):
        assert (newer[3]["delegated_runs_settled"], newer[3]["subscription_cost_usd"]) == (2, 2.5)
        store_result(root, tid, subagent_envelope={"execution_evidence": older})
        rewrite(*newer)

    with monkeypatch.context() as patch:
        patch.setattr(delegate_terminal, "_rewrite_execution_evidence", older_lands_first)
        assert delegate_terminal.refresh_recently_settled_terminals(root) == 1
    assert not owed(root, tid) and (nested(root, tid)["delegated_runs_settled"], nested(root, tid)["subscription_cost_usd"]) == (2, 2.5)


@pytest.mark.parametrize("states", [("succeeded", "failed"), ("failed", "succeeded")], ids="-then-".join)
def test_an_older_refresh_keeps_the_whole_block_of_one_that_counted_more_runs(env, monkeypatch, states):
    """The newer refresh has acknowledged its receipts, so nothing would bring back the outcome of the second run."""
    from ouroboros import delegate_terminal

    root, tid, rewrite, newer = env.root, "two-runs", delegate_terminal._rewrite_execution_evidence, []
    write_task_result(root, "tree", "running", root_task_id="tree")
    first, second = (start(root, run, tid, "tree") for run in ("run-first", "run-second"))
    store_result(root, tid, subagent_envelope={"execution_evidence": task_execution_evidence(root, tid)})
    assert record_terminal_money(root, first, estimate(2, states[0]))["settled"] is True

    def newer_lands_first(*older):
        assert older[3]["delegated_runs_settled"] == 1
        patch.setattr(delegate_terminal, "_rewrite_execution_evidence", rewrite)
        assert record_terminal_money(root, second, estimate(0.5, states[1]))["settled"] is True
        delegate_terminal.refresh_terminal_reconciliation(root, tid)
        assert not owed(root, tid)
        newer.append(load_task_result(root, tid))
        rewrite(*older)

    with monkeypatch.context() as patch:
        patch.setattr(delegate_terminal, "_rewrite_execution_evidence", newer_lands_first)
        delegate_terminal.refresh_terminal_reconciliation(root, tid)
    evidence, result = nested(root, tid), load_task_result(root, tid)
    assert [evidence[f"delegated_runs_{key}"] for key in ("settled", "succeeded", "failed")] == [2, 1, 1]
    assert evidence["subscription_cost_usd"] == 2.5 and result["actual_substrate"] == "harness_used"
    assert result["subagent_envelope"] == newer[0]["subagent_envelope"]


def test_a_refresh_that_saw_the_same_runs_repairs_the_counters_its_payer_left(env):
    """A payment restates the cost and its count alone, also over a refresh whose own cost is still owed."""
    from ouroboros.delegate_terminal import _rewrite_execution_evidence

    root, tid = env.root, "two-runs"
    write_task_result(root, "tree", "running", root_task_id="tree")
    entries = [start(root, run, tid, "tree") for run in ("run-first", "run-second")]
    none_counted = task_execution_evidence(root, tid)
    for entry, reply in zip(entries, (estimate(2, "succeeded"), estimate(0.5, "failed"))):
        assert record_terminal_money(root, entry, reply)["settled"] is True
    store_result(root, tid, subagent_envelope={"execution_evidence": none_counted})
    existing = load_task_result(root, tid)
    live, project = correction.refreshed_evidence(root, tid, existing, "owed")
    assert (live["delegated_runs_settled"], live["delegated_runs_succeeded"]) == (0, 1)
    assert correction.restate_stored_session_costs(root, tid) is True
    paid = nested(root, tid)
    assert (paid["delegated_runs_settled"], paid["delegated_runs_succeeded"], paid["subscription_cost_usd"]) == (2, 0, 2.5)
    _rewrite_execution_evidence(root, tid, existing, live, project)
    evidence = nested(root, tid)
    assert [evidence[f"delegated_runs_{key}"] for key in ("settled", "succeeded", "failed")] == [2, 1, 1]
    assert evidence["subscription_cost_usd"] == 2.5
