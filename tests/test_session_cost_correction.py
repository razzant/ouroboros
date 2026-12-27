"""Named sessions booked at an engine estimate become unknown together, and what reports them follows the ledger."""
from __future__ import annotations

import copy
import json
from dataclasses import replace

import pytest

from ouroboros import delegate_custody as custody
from ouroboros import delegate_custody_usage
from ouroboros import session_cost_correction as correction
from ouroboros import usage_accounting as usage
from ouroboros import usage_store
from ouroboros.delegate_collection import record_terminal_money
from ouroboros.delegate_custody_usage import session_attempt_id
from ouroboros.delegate_evidence import task_execution_evidence
from ouroboros.task_results import load_task_result, write_task_result
from tests._usage_store_testing import ledger_rows
from tests.test_session_cost_coverage import cash_reply, start, unknown_cash_reply
from tests.test_terminal_cost_reconciliation import dirty, env as env  # noqa: F401 - fixture
from tests.test_usage_store import _store_snapshot

SHA = "a" * 64
ESTIMATES = {"run-one": 1.25, "run-two": 0.1}


def estimate(amount, state="interrupted"):
    reply = cash_reply(amount, estimated=True)
    reply["summary"]["state"] = state
    return reply


def book(root, replies, *, tree="tree"):
    """Each run settles in its own task of one tree, as the delegate collector books it."""
    write_task_result(root, tree, "running", root_task_id=tree)
    custody._CUSTODY.clear()  # another data root of the same test names the same runs
    for run, reply in replies.items():
        assert record_terminal_money(root, start(root, run, f"task-{run}", tree), reply)["settled"] is True


@pytest.fixture
def booked(tmp_path):
    book(tmp_path, {**{run: estimate(cost) for run, cost in ESTIMATES.items()}, "run-paid": cash_reply(2)})
    return tmp_path


def row_of(root, run="run-one"):
    with usage_store.read(root) as txn:
        return txn.attempt(session_attempt_id(run))


def listing(root, runs=ESTIMATES, **fields):
    rows = []
    for run in runs:
        row = row_of(root, run)
        rows.append({"attempt_id": row["attempt_id"], "run_id": run, "task_id": row["task_id"],
                     "expected_revision": row["revision"], "expected_ts_last": row["ts"],
                     "original_cost_usd": str(row["cost_usd"]), "corrected_cost_usd": None, "cost_final": False,
                     "evidence": {"path": f"evidence/{run}.json", "sha256": SHA}})
    total = sum((correction.Decimal(row["original_cost_usd"]) for row in rows if row["original_cost_usd"] != "None"),
                correction.Decimal(0))
    return {"owner_choice": "synthetic choice", "total_original_cost_usd": str(total), "rows": rows, **fields}


def correct(root, manifest, *, count=None, apply=True):
    return correction.correct_estimated_sessions(
        root, json.dumps(manifest).encode(), expected_count=len(manifest["rows"]) if count is None else count, apply=apply)


def test_every_total_reads_as_if_the_engine_had_never_priced_the_listed_runs(tmp_path):
    root, twin = tmp_path / "corrected", tmp_path / "never-priced"
    paid = {"run-paid": cash_reply(2)}
    book(root, {**{run: estimate(cost) for run, cost in ESTIMATES.items()}, **paid})
    book(twin, {**{run: unknown_cash_reply() for run in ESTIMATES}, **paid})
    before, listed = ledger_rows(root), listing(root)
    dry = correct(root, listed, apply=False)
    assert dry["status"] == "would_apply" and {row["status"] for row in dry["rows"]} == {"would_apply"}
    assert ledger_rows(root) == before and dry["ledger"]["settled_usd"] == 3.35
    done = correct(root, listed)
    assert done["status"] == "applied" and {row["status"] for row in done["rows"]} == {"applied"}
    assert (done["ledger_before"]["settled_usd"], done["ledger"]["settled_usd"]) == (3.35, 2)
    # Global, root, group, task, model, provider and category members, counts and money alike.
    assert _store_snapshot(root)[0] == _store_snapshot(twin)[0] and _store_snapshot(root)[0]
    with usage_store.read(root) as txn:
        assert {"tree", *(f"task-{run}" for run in ESTIMATES)} <= set(dict(txn.dirty_owners()))


def test_only_the_cost_changes_and_the_original_stays_readable(booked):
    old, listed = row_of(booked), listing(booked)
    correct(booked, listed)
    new = row_of(booked)
    record = new["cost_correction"]
    changed = {key for key in old.keys() | new.keys() if old.get(key) != new.get(key)}
    assert changed == {"seq", "revision", "cost_correction", "cost_usd", "reservation_upper_bound_usd", "pricing_known",
                       "cost_partial", "cost_estimated", "cost_unsettled"}
    assert new["cost_usd"] is None and new["ts"] == old["ts"]
    assert record["original"] == {"revision": 1, "cost_usd": 1.25, "cost_final": False,
                                  "reservation_upper_bound_usd": 1.25, "pricing_known": True}
    assert record["evidence"] == listed["rows"][0]["evidence"] and record["owner_choice"] == "synthetic choice"
    assert record["reason"] == "engine_estimate_not_payment" and record["corrected_at"] and record["manifest_sha256"]


def test_a_correction_does_not_stamp_a_cause_learned_later(booked):
    with usage_store.hold(booked) as txn:
        txn.conn.execute("INSERT OR REPLACE INTO bindings VALUES ('consciousness', 'tree', '{\"cause\": \"own\"}')")
    assert correct(booked, listing(booked))["status"] == "applied"
    assert "consciousness_cause" not in row_of(booked)


def test_a_repeat_writes_nothing(booked):
    listed = listing(booked)
    correct(booked, listed)
    after = _store_snapshot(booked)
    for apply in (False, True):
        again = correct(booked, listed, apply=apply)
        assert again["status"] == "already_applied" and "ledger_before" not in again
    assert _store_snapshot(booked) == after


@pytest.mark.parametrize("lists,choice", [([["run-one", "run-two"]], "another choice"),
                                          ([["run-one"], ["run-two"]], "synthetic choice")], ids=["owner-choice", "two-lists"])
def test_another_list_over_the_corrected_rows_is_no_repeat(booked, lists, choice):
    listed = listing(booked, owner_choice=choice)
    for part in lists:
        assert correct(booked, listing(booked, part))["status"] == "applied"
    after = _store_snapshot(booked)
    for apply in (False, True):
        report = correct(booked, listed, apply=apply)
        assert (report["status"], report.get("reason")) == ("refused", "applied_from_another_list")
    assert _store_snapshot(booked) == after


def stale(rows):
    rows[1]["expected_revision"] += 1


REFUSED_ROWS = {
    "revision_mismatch": stale,
    "row_missing": lambda rows: rows[1].update(run_id="run-other", attempt_id=session_attempt_id("run-other")),
    "task_mismatch": lambda rows: rows[1].update(task_id="another"),
    "time_mismatch": lambda rows: rows[1].update(expected_ts_last="2026-01-01T00:00:00+00:00"),
}


@pytest.mark.parametrize("reason", REFUSED_ROWS)
def test_one_row_that_differs_blocks_the_whole_set(booked, reason):
    listed, before = listing(booked), _store_snapshot(booked)
    REFUSED_ROWS[reason](listed["rows"])
    for apply in (False, True):
        report = correct(booked, listed, apply=apply)
        assert (report["status"], report["reason"]) == ("refused", "row_refused")
        assert [row.get("reason") for row in report["rows"]] == [None, reason]
    assert _store_snapshot(booked) == before


def test_another_amount_is_refused_even_when_the_total_agrees(booked):
    listed, before = listing(booked), _store_snapshot(booked)
    listed["rows"][0]["original_cost_usd"], listed["rows"][1]["original_cost_usd"] = "1.00", "0.35"
    assert [row["reason"] for row in correct(booked, listed)["rows"]] == ["amount_mismatch"] * 2
    assert _store_snapshot(booked) == before


def attempts(*bills):
    return {**estimate(None), "attemptExecution": [{"usageCost": {"cashUsd": cash, "cashKnowledge": knowledge}}
                                                   for cash, knowledge in bills]}


@pytest.mark.parametrize("reply,reason", [
    (cash_reply(2), "cost_final"),
    (estimate(0), "cost_zero"),
    (unknown_cash_reply(), "cost_already_unknown"),
    (attempts((2, "exact"), (None, "unknown")), "contains_known_payment"),
    (attempts((2, "exact"), (1, "estimated")), "contains_known_payment"),
    (attempts((2, "estimated"), (None, "unknown")), "contains_known_payment"),
], ids=["payment", "zero", "unknown", "exact-subtotal", "exact-beside-an-estimate", "estimated-subtotal"])
def test_what_is_not_only_an_estimate_is_refused(tmp_path, reply, reason):
    book(tmp_path, {"run-one": estimate(1.25), "run-two": reply})
    listed, before = listing(tmp_path), _store_snapshot(tmp_path)
    for row in listed["rows"]:  # an amount that no valid list can state still reaches the row's own judgement
        row["original_cost_usd"] = row["original_cost_usd"] if row["original_cost_usd"] not in ("None", "0.0") else "1"
    listed["total_original_cost_usd"] = str(sum(correction.Decimal(row["original_cost_usd"]) for row in listed["rows"]))
    report = correct(tmp_path, listed)
    assert report["status"] == "refused" and [row.get("reason") for row in report["rows"]] == [None, reason]
    assert _store_snapshot(tmp_path) == before


def test_a_provider_attempt_is_no_session(env):
    from tests.test_terminal_cost_reconciliation import attempt

    attempt(env)
    [row] = ledger_rows(env.root)
    assert correction.estimate_correction_refusal(row) == "not_a_settled_session"


def test_a_partly_applied_set_is_refused(booked):
    listed = listing(booked)
    assert correct(booked, listing(booked, ["run-one"]))["status"] == "applied"
    before = _store_snapshot(booked)
    report = correct(booked, listed)
    assert (report["status"], report["reason"]) == ("refused", "partly_applied")
    assert [row["status"] for row in report["rows"]] == ["already_applied", "would_apply"]
    listed["rows"][0]["evidence"]["sha256"] = "b" * 64
    assert correct(booked, listed)["rows"][0]["reason"] == "evidence_mismatch"
    assert _store_snapshot(booked) == before


BROKEN_LISTS = {
    "manifest_unreadable": lambda listed: listed.update(rows=["run-one"]),
    "owner_choice_missing": lambda listed: listed.update(owner_choice=" "),
    "count_mismatch": lambda listed: listed["rows"].pop(),
    "total_mismatch": lambda listed: listed.update(total_original_cost_usd="1.36"),
    "duplicate_row": lambda listed: listed["rows"].__setitem__(1, copy.deepcopy(listed["rows"][0])),
    "run_mismatch": lambda listed: listed["rows"][0].update(run_id="run-other"),
    "only_unknown_is_allowed": lambda listed: listed["rows"][0].update(corrected_cost_usd="0.5"),
    "manifest_row_invalid": lambda listed: listed["rows"][0]["evidence"].pop("sha256"),
}


@pytest.mark.parametrize("reason", BROKEN_LISTS)
def test_a_list_that_disagrees_with_itself_never_opens_the_ledger(booked, monkeypatch, reason):
    listed = listing(booked)
    BROKEN_LISTS[reason](listed)
    monkeypatch.setattr(usage_store, "hold", lambda *a, **k: pytest.fail("the ledger was opened"))
    assert correct(booked, listed, count=2) == {"status": "refused", "reason": reason, "rows": []}


def test_no_store_is_refused_and_none_is_made(booked, tmp_path_factory):
    empty = tmp_path_factory.mktemp("empty")
    assert correct(empty, listing(booked))["reason"] == "usage_store_missing"
    assert not list(empty.iterdir())


def test_a_store_being_exported_is_refused_and_a_report_prepares_no_handoff(booked, monkeypatch):
    listed = listing(booked)
    with usage_store.hold(booked) as txn:
        txn.set_meta("export", {"status": "writing"})
    refused = {"status": "refused", "reason": "usage_export_in_progress", "rows": []}
    with monkeypatch.context() as patch:
        patch.setattr(usage_store._core, "prepare_handoff", lambda *a, **k: pytest.fail("a report prepared a handoff"))
        assert correct(booked, listed, apply=False) == refused
    assert correct(booked, listed) == refused


def test_a_failure_inside_the_set_leaves_nothing_written(booked, monkeypatch):
    listed, before, write, seen = listing(booked), _store_snapshot(booked), usage_store.Txn.write, []

    def failing(self, row, previous=None):
        if seen:
            raise OSError("the disk went away")
        seen.append(write(self, row, previous))
        return seen[0]

    monkeypatch.setattr(usage_store.Txn, "write", failing)
    with pytest.raises(OSError, match="disk went away"):
        correct(booked, listed)
    assert seen[0]["cost_usd"] is None and _store_snapshot(booked) == before
    monkeypatch.undo()
    assert correct(booked, listed)["status"] == "applied"


@pytest.mark.parametrize("change", [
    {"cost_usd": 0.5}, {"cost_final": True}, {"task_id": "another"}, {"ts": "2026-01-01T00:00:00+00:00"}, {"note": "x"},
    {"cost_correction": {}}, {"state": "unresolved"},
], ids=lambda change: next(iter(change)))
def test_the_store_accepts_no_other_change_of_a_booked_session(booked, change):
    old = row_of(booked)
    row = correction.corrected_session_row(old, {"evidence": {"path": "e.json", "sha256": SHA}, "corrected_at": "now"})
    with pytest.raises(usage_store.UsageLedgerCorrupt), usage_store.hold(booked) as txn:
        txn.write({**row, **change}, old)
    assert row_of(booked) == old


def test_a_later_reading_of_the_same_run_repeats_the_corrected_row(booked):
    correct(booked, listing(booked))
    before = _store_snapshot(booked)
    # As after a crash between the row and its custody receipts.
    entry = replace(custody.replay(booked)["run-one"], settled=False, ledger_recorded=False)
    assert record_terminal_money(booked, entry, estimate(1.25))["settled"] is True
    assert _store_snapshot(booked) == before
    assert custody.replay(booked)["run-one"].cost_usd is None


def store_result(root, tid, **fields):
    write_task_result(root, tid, "cancelled", result="kept answer", root_task_id="tree", **fields)


def wrap_up(root, runs):
    """Wrap up's receipt as its capture stores it: the root's own runs and each child's."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_custody_usage import stated_session_costs
    from ouroboros.owner_stop_receipt import restate_run_costs, retained_run_facts

    entries = [run(root, name) for name in runs]
    facts = [{"run_id": entry.run_id, "state": "cancelled", **retained_run_facts(root, entry)} for entry in entries]
    return restate_run_costs({"task_id": "tree", "runs": facts[:1], "children": [
        {"task_id": f"task-{runs[1]}", "custody": {"terminal_runs": facts[1:]}}]}, stated_session_costs(root, entries))


def unreadable(*_args, **_kwargs):
    raise OSError("synthetic ledger that cannot be read")


def owed(root, *tasks):
    """The tasks whose stored result still awaits an ordinary custody cost refresh."""
    from ouroboros import store

    with store.open_store(root, write=False) as txn:
        return set(tasks) & set(txn.set_rows("delegated_runs"))


def stored_costs(root):
    evidence = load_task_result(root, "task-run-one")["subagent_envelope"]["execution_evidence"]
    receipt = load_task_result(root, "tree")["delegate_terminal_reconciliation"]["owner_stop_children"]
    rows = [*receipt["runs"], *receipt["children"][0]["custody"]["terminal_runs"]]
    return evidence["subscription_cost_usd"], [row["accounting"]["cost_usd"] for row in rows]


@pytest.fixture
def reported(env, booked):
    """A finished tree whose stored results already state the estimates."""
    store_result(booked, "task-run-one", subagent_envelope={
        "execution_evidence": task_execution_evidence(booked, "task-run-one")})
    for run in ("run-two", "run-paid"):
        store_result(booked, f"task-{run}")
    store_result(booked, "tree", delegate_terminal_reconciliation={
        "audit_status": "ok", "owner_stop_children": wrap_up(booked, ["run-one", "run-paid"])})
    from ouroboros import server_maintenance
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals

    refresh_recently_settled_terminals(booked)
    server_maintenance._reconcile_abandoned_usage(booked)
    assert not dirty(env) and stored_costs(booked) == (1.25, [1.25, 2])
    return env


def test_stored_reports_follow_the_corrected_row(reported):
    from ouroboros import server_maintenance
    from ouroboros.owner_stop_receipt import receipt_text

    root = reported.root
    kept = load_task_result(root, "tree")["delegate_terminal_reconciliation"]
    assert load_task_result(root, "task-run-one")["accounted_upper_bound_usd"] == 1.25
    correct(root, listing(root))
    evidence = task_execution_evidence(root, "task-run-one")
    assert evidence["subscription_cost_usd"] is None and evidence["subscription_cost_partial"] is True
    assert wrap_up(root, ["run-one", "run-paid"])["runs"][0]["accounting"]["cost_usd"] is None
    assert stored_costs(root)[0] == 1.25  # until the ordinary cost pass, which the correction leaves owed
    server_maintenance._reconcile_abandoned_usage(root)
    assert stored_costs(root) == (None, [None, 2]) and not dirty(reported)
    result = load_task_result(root, "tree")
    assert result["status"] == "cancelled" and result["cost_final"] is False
    assert load_task_result(root, "task-run-one")["accounted_upper_bound_usd"] is None
    audit = result["delegate_terminal_reconciliation"]
    assert "cost USD 1.25" in receipt_text(kept, prompt=True) and "cost USD 1.25" not in receipt_text(audit, prompt=True)
    money = kept["owner_stop_children"]["runs"][0]["accounting"]
    assert money.pop("cost_estimated") is True  # what qualified the amount leaves with it
    money.update(cost_usd=None)
    assert audit == kept  # nothing else of the frozen capture moved


def test_an_unread_ledger_is_unknown_and_keeps_the_restatement_owed(reported, monkeypatch):
    from ouroboros import server_maintenance

    root = reported.root
    correct(root, listing(root))
    with monkeypatch.context() as patch:
        patch.setattr(delegate_custody_usage, "_recorded_session_costs", unreadable)
        evidence = task_execution_evidence(root, "task-run-one")
        assert evidence["subscription_cost_usd"] is None and evidence["subscription_cost_unread"] is True
        assert wrap_up(root, ["run-one", "run-paid"])["runs"][0]["accounting"]["cost_usd"] is None
        server_maintenance._reconcile_abandoned_usage(root)
        assert stored_costs(root) == (1.25, [1.25, 2]) and {"tree", "task-run-one"} <= set(dirty(reported))
    server_maintenance._reconcile_abandoned_usage(root)
    assert stored_costs(root) == (None, [None, 2]) and not dirty(reported)


@pytest.mark.parametrize("closing_receipt_owed", [True, False])
def test_an_ordinary_cost_unread_at_the_end_is_read_by_a_later_sweep(env, booked, monkeypatch, closing_receipt_owed):
    from ouroboros import store
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals

    tasks = ("tree", "task-run-one")
    if not closing_receipt_owed:
        with store.open_store(booked, write=True) as txn:
            for tid in tasks:
                txn.put_row("delegated_runs", tid, {**txn.get_row("delegated_runs", tid), "closed_runs": {}})
    with monkeypatch.context() as patch:
        patch.setattr(delegate_custody_usage, "_recorded_session_costs", unreadable)
        store_result(booked, "task-run-one", subagent_envelope={
            "execution_evidence": task_execution_evidence(booked, "task-run-one")})
        store_result(booked, "tree", delegate_terminal_reconciliation={
            "audit_status": "ok", "owner_stop_children": wrap_up(booked, ["run-one", "run-paid"])})
        refresh_recently_settled_terminals(booked)
        assert stored_costs(booked) == (None, [None, None]) and owed(booked, *tasks) == set(tasks)
    refresh_recently_settled_terminals(booked)
    assert stored_costs(booked) == (1.25, [1.25, 2]) and not owed(booked, *tasks)
    evidence = load_task_result(booked, "task-run-one")["subagent_envelope"]["execution_evidence"]
    runs = load_task_result(booked, "tree")["delegate_terminal_reconciliation"]["owner_stop_children"]["runs"]
    assert "subscription_cost_unread" not in evidence and "cost_unread" not in runs[0]["accounting"]


def test_a_ledger_waiting_for_its_import_is_unread_and_one_never_kept_has_no_rows(tmp_path):
    entry = custody.RunCustody(run_id="run-one", task_id="task-one", route_id="test")
    assert delegate_custody_usage.stated_session_costs(tmp_path, [entry]) == {}
    (tmp_path / "state").mkdir()
    (tmp_path / "state/usage_attempts.jsonl").write_text("{}\n", encoding="utf-8")
    cost = delegate_custody_usage.stated_session_costs(tmp_path, [entry])["run-one"]
    assert cost["cost_usd"] is None and cost["cost_unread"] is True


def captured(root, task_id="tree", descendants=()):
    """Wrap up's real capture, as (receipt text for the model, notice for the owner, accounting by run)."""
    from ouroboros.owner_stop_receipt import EVENT_FIELD, capture_receipt, receipt_text, retained_work_fields

    capture_receipt(root, task_id, dict.fromkeys(descendants, "cancelled"), stop=(task_id, "ci_stop"))
    result = load_task_result(root, task_id)
    audit = result["delegate_terminal_reconciliation"]
    runs = [run for rows in (audit["owner_stop_children"]["runs"], *(
        child["custody"]["terminal_runs"] for child in audit["owner_stop_children"]["children"])) for run in rows]
    return receipt_text(audit), retained_work_fields(result)[EVENT_FIELD]["text"], {
        run["run_id"]: run["accounting"] for run in runs}


def finished(root, run, task_id, reply, *, tree="tree"):
    """A run whose terminal, answer and money are collected, as Wrap up finds it."""
    from ouroboros.delegate_collection import collect_terminal

    start(root, run, task_id, tree)
    reply = copy.deepcopy(reply)
    reply["summary"].update(runId=run, effectiveAccess="readonly")
    reply.update(lastSeq=4, primaryOutput={"text": "answer", "bytes": 6, "truncated": False})
    collect_terminal(root, run, detail=reply)
    assert custody.replay(root)[run].settled


@pytest.fixture
def stopped(env):
    """A finished tree with two runs of its own and one of its child, before Wrap up's capture."""
    write_task_result(env.root, "tree", "running", root_task_id="tree")
    for run, task_id in (("run-one", "tree"), ("run-two", "tree"), ("run-kid", "kid")):
        finished(env.root, run, task_id, estimate(ESTIMATES.get(run, 0.4)))
    for task_id in ("tree", "kid"):
        store_result(env.root, task_id)
    return env.root


def test_wrap_up_reads_the_ledger_once_for_all_its_runs(stopped, monkeypatch):
    reads, read = [], usage_store.read
    monkeypatch.setattr(usage_store, "read", lambda *a, **k: reads.append(a) or read(*a, **k))
    _text, _notice, costs = captured(stopped, descendants=["kid"])
    assert {run: cost["cost_usd"] for run, cost in costs.items()} == {**ESTIMATES, "run-kid": 0.4}
    assert len(reads) == 1


def test_a_cost_wrap_up_could_not_read_is_healed_by_an_ordinary_sweep(stopped, monkeypatch):
    """The task's closing receipts are paid before the stop, so only the unread cost itself can owe the second reading."""
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals

    root = stopped
    refresh_recently_settled_terminals(root)
    assert not owed(root, "tree", "kid")
    with monkeypatch.context() as patch:
        patch.setattr(usage_store, "read", unreadable)
        _text, _notice, costs = captured(root, descendants=["kid"])
    assert {run: cost["cost_usd"] for run, cost in costs.items()} == dict.fromkeys(("run-one", "run-two", "run-kid"))
    assert all(cost["cost_unread"] for cost in costs.values())
    refresh_recently_settled_terminals(root)
    receipt = load_task_result(root, "tree")["delegate_terminal_reconciliation"]["owner_stop_children"]
    runs = [*receipt["runs"], *receipt["children"][0]["custody"]["terminal_runs"]]
    assert {run["run_id"]: run["accounting"]["cost_usd"] for run in runs} == {**ESTIMATES, "run-kid": 0.4}
    assert not any("cost_unread" in run["accounting"] for run in runs) and not owed(root, "tree", "kid")
    captured(root, descendants=["kid"])
    assert not owed(root, "tree", "kid")  # an ordinary capture owes nothing


@pytest.mark.parametrize("reply,said,model", [
    (attempts((2, "exact"), (None, "unknown")), "known part of the cost $2.00, the rest unknown", "this is the known part, the rest unknown"),
    (attempts((2, "estimated"), (None, "unknown")), "estimated part of the cost $2.00, the rest unknown",
     "this is the known part, the rest unknown"),
    (estimate(2), "cost about $2.00", "cost not final"),
    (cash_reply(2), "cost $2.00", ""),
], ids=["paid-part", "estimated-part", "estimate-of-the-whole", "paid"])
@pytest.mark.parametrize("read_later", [False, True])
def test_wrap_up_says_what_its_amount_covers(env, monkeypatch, reply, said, model, read_later):
    from ouroboros.delegate_terminal import refresh_recently_settled_terminals
    from ouroboros.owner_stop_receipt import EVENT_FIELD, receipt_text, retained_work_fields

    root = env.root
    write_task_result(root, "tree", "running", root_task_id="tree")
    finished(root, "run-one", "tree", reply)
    store_result(root, "tree")
    if read_later:
        with monkeypatch.context() as patch:
            patch.setattr(usage_store, "read", unreadable)
            assert "cost unknown" in captured(root)[1]
        refresh_recently_settled_terminals(root)
        result = load_task_result(root, "tree")
        text = receipt_text(result["delegate_terminal_reconciliation"])
        notice = retained_work_fields(result)[EVENT_FIELD]["text"]
    else:
        text, notice, _costs = captured(root)
    assert said in notice and ("about" in notice) is ("about" in said)
    assert "cost USD 2" in text and model in text and ("cost not final" in text) is (model == "cost not final")


def test_a_complete_kept_answer_is_acknowledged_after_its_cost_changed(tmp_path):
    from types import SimpleNamespace

    from ouroboros.delegate_output import acknowledge_staged_output_delivery
    from ouroboros.tools.delegate_terminal_evidence import retained_terminal_result

    write_task_result(tmp_path, "tree", "running", root_task_id="tree")
    finished(tmp_path, "run-one", "tree", estimate(1.25))
    ctx = SimpleNamespace(task_id="tree", drive_root=tmp_path, budget_drive_root=tmp_path, task_metadata={})
    before = retained_terminal_result(ctx, "run-one")
    assert before["cost"]["cost_usd"] == 1.25 and "current_cost" not in before
    assert correct(tmp_path, listing(tmp_path, ["run-one"]))["status"] == "applied"
    payload = retained_terminal_result(ctx, "run-one")
    assert payload["output_delivery"]["complete"] and not custody.replay(tmp_path)["run-one"].output_consumed
    shown = json.dumps(payload)
    altered = json.dumps({**payload, "cost": payload.get("current_cost")})
    acknowledge_staged_output_delivery(ctx, {}, {"result": altered, "result_partial": False})
    assert not custody.replay(tmp_path)["run-one"].output_consumed  # the comparison still covers every kept field
    acknowledge_staged_output_delivery(ctx, {}, {"result": shown, "result_partial": False})
    assert custody.replay(tmp_path)["run-one"].output_consumed
    assert payload["cost"] == before["cost"] and payload["current_cost"]["cost_usd"] is None


@pytest.mark.parametrize("totals_already_paid", [False, True])
def test_a_correction_moved_through_the_journal_still_reaches_the_stored_reports(reported, monkeypatch, totals_already_paid):
    from ouroboros import server_maintenance, terminal_cost_reconciliation

    root = reported.root
    correct(root, listing(root))
    if totals_already_paid:  # only the nested copies are stale: every top-level figure already matches the ledger
        with monkeypatch.context() as patch:
            patch.setattr(correction, "restate_stored_session_costs", lambda *a, **k: False)
            server_maintenance._reconcile_abandoned_usage(root)
        assert load_task_result(root, "task-run-one")["accounted_upper_bound_usd"] is None
        assert stored_costs(root) == (1.25, [1.25, 2])
    revision = row_of(root)["revision"]
    usage_store.export_journal(root)
    monkeypatch.setattr(terminal_cost_reconciliation, "_LAST_UNRESOLVED", {})  # an export runs only between two processes
    server_maintenance._reconcile_abandoned_usage(root)
    assert stored_costs(root) == (None, [None, 2]) and not dirty(reported)
    assert row_of(root)["revision"] == revision == 2 and row_of(root, "run-paid")["revision"] == 1


def test_an_older_release_accepts_the_exported_correction_and_the_next_import_keeps_it(booked):
    from ouroboros.usage_ledger import LEDGER_REL
    from tests import _legacy_usage_validator as legacy

    listed = listing(booked)
    correct(booked, listed)
    summaries, bindings, rows, _marker = _store_snapshot(booked)
    usage_store.export_journal(booked)
    lines = (booked / LEDGER_REL).read_text(encoding="utf-8").splitlines()
    legacy._validate_records([json.loads(line, parse_float=legacy.LiteralFloat) for line in lines])
    assert _store_snapshot(booked)[:3] == (summaries, bindings, rows)
    assert correct(booked, listed)["status"] == "already_applied"


def test_the_command_reports_by_default_and_writes_only_on_apply(booked, tmp_path_factory, capsys):
    from scripts.correct_estimated_sessions import main

    listed, before = listing(booked), _store_snapshot(booked)
    path = tmp_path_factory.mktemp("list") / "sessions.json"
    path.write_text(json.dumps(listed), encoding="utf-8")
    command = ["--manifest", str(path), "--count", "2", "--data-root", str(booked)]

    def run(*extra):
        code = main([*command, *extra])
        return code, json.loads(capsys.readouterr().out)["status"]

    assert run() == (0, "would_apply") and _store_snapshot(booked) == before
    assert main([*command[:3], "3", *command[4:], "--apply"]) == 1 and _store_snapshot(booked) == before
    capsys.readouterr()
    assert run("--apply") == (0, "applied") and run("--apply") == (0, "already_applied")
    assert usage.usage_projection(booked)["settled_usd"] == 2
