"""Tree measurements never infer a critical path from overlapping ancestry."""
import logging
from types import SimpleNamespace

import pytest

from ouroboros import swarm_receipt as receipt
from ouroboros.task_results import load_task_result, write_task_result


def actor(name, start, end, **fields):
    return {"id": name, "start": start, "end": end, "terminal": end is not None, **fields}


def test_parallel_and_serial_intervals_measure_overlap_without_policy():
    parallel = receipt.fold_tree("root", [actor("a", 0, 10), actor("b", 0, 10)])
    serial = receipt.fold_tree("root", [actor("a", 0, 10), actor("b", 10, 20)])
    assert parallel["parallelism"]["mean_observed_parallelism"] == 2
    assert parallel["parallelism"]["overlap_sec"] == 10
    assert serial["parallelism"]["mean_observed_parallelism"] == 1
    assert serial["parallelism"]["overlap_sec"] == 0
    assert parallel["longest_causal_path"]["seconds"] is None
    assert serial["longest_causal_path"]["seconds"] is None  # serialization is not a causal edge


def test_explicit_nonoverlapping_edges_and_missing_or_ancestry_edges():
    actors = [actor("a", 0, 5), actor("b", 5, 12)]
    observed = [{"from": "a", "to": "b", "observed": True}]
    complete = {"tree": "complete", "causal_edges": "complete"}
    assert receipt.fold_tree("root", actors, edges=observed, coverage=complete)["longest_causal_path"]["seconds"] == 12
    assert receipt.fold_tree("root", actors, edges=observed)["longest_causal_path"]["seconds"] is None
    nested = [actor("a", 0, 12), actor("b", 3, 9, parent_task_id="a")]
    path = receipt.fold_tree("root", nested, edges=observed, coverage=complete)["longest_causal_path"]
    assert path["seconds"] is None and path["observed_seconds"] == 12
    assert len(path["rejected_edges"]) == 1


def test_live_child_root_end_and_unknown_interval_stay_provisional():
    coverage = {"tree": "complete"}
    actors = [actor("root", 0, 10), actor("child", 3, None)]
    provisional = receipt.fold_tree("root", actors, coverage=coverage)
    assert provisional["state"] == "provisional"
    assert provisional["coverage"]["intervals_observed"] == 1
    actors[1] = actor("child", 3, 15)
    assert receipt.fold_tree("root", actors, coverage=coverage)["state"] == "closed"
    assert receipt.fold_tree("root", actors)["state"] == "provisional"


@pytest.mark.parametrize("resolution", ["assigned", "refused"])
def test_unresolved_start_keeps_receipt_provisional_until_custody_resolves(tmp_path, resolution):
    from ouroboros import delegate_custody as custody

    write_task_result(tmp_path, "root", "completed")
    assert custody.record_start_requested(tmp_path, task_id="root", root_task_id="root",
        invocation_id="pending-one", request={"prompt": "already submitted"})
    pending = receipt.publish(tmp_path, "root")
    actor = next(a for a in pending["actor_intervals"] if a["kind"] == "delegated_start")
    assert pending["state"] == "provisional" and actor["invocation_id"] == "pending-one"
    assert actor["terminal"] is False and actor["state"] == "pending"
    assert actor["start"] is actor["end"] is actor["accounted_upper_bound_usd"] is None
    if resolution == "refused":
        assert custody.emit(tmp_path, custody.START_FAILED,
            {"task_id": "root", "invocation_id": "pending-one", "definite": True})
    else:
        run = custody.RunCustody(run_id="run-one", task_id="root", root_task_id="root", invocation_id="pending-one")
        assert custody.record_started(tmp_path, run)
        assigned = receipt.publish(tmp_path, "root")
        assert assigned["state"] == "provisional"
        assert {a["id"] for a in assigned["actor_intervals"]} == {"task:root", "run:run-one"}
        assert custody.emit(tmp_path, custody.TERMINAL_OBSERVED, {"run_id": run.run_id, "task_id": "root",
            "state": "succeeded", "observation_seq": 1, "source_ref": {"sha256": "a" * 64}})
        assert receipt.publish(tmp_path, "root")["state"] == "provisional"
        assert custody.emit(tmp_path, custody.SETTLED, {"run_id": run.run_id, "task_id": "root", "state": "succeeded"})
    closed = receipt.publish(tmp_path, "root")
    assert closed["state"] == "closed" and closed["revision"] > pending["revision"]
    assert not any(a["kind"] == "delegated_start" for a in closed["actor_intervals"])


def test_sibling_lock_waits_until_the_new_revision_is_published(tmp_path):
    import hashlib
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock
    from ouroboros.task_store import patch_document

    write_task_result(tmp_path, "root", "completed")
    before = receipt.publish(tmp_path, "root")
    lock_path = tmp_path / "state" / ("swarm_receipt." + hashlib.sha256(b"root").hexdigest() + ".lock")
    lock = acquire_exclusive_file_lock(lock_path, owner_aware_stale=True)
    assert lock is not None
    patch_document(tmp_path, "root", lambda row: {**row, "swarm_comparison": "A late observation."})
    entered, done = threading.Event(), threading.Event()

    def sibling():
        entered.set()
        try:
            return receipt.publish(tmp_path, "root")
        finally:
            done.set()

    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(sibling)
        try:
            assert entered.wait(10)
            assert not done.wait(2.1), "contending publication must survive the old acquisition window"
        finally:
            release_exclusive_file_lock(lock_path, lock)
        after = future.result(timeout=10)
    assert after["revision"] > before["revision"]
    assert after["mind_comparison"]["value"] == "A late observation."
    assert not lock_path.exists()


def test_cost_identity_account_context_and_mind_claim_are_separate():
    usage = [{"attempt_id": "api", "task_id": "root", "kind": "attempt", "cost_usd": None,
              "physical_context": {"capacity_total_tokens": 100, "target_total_tokens": 50}, "prompt_tokens": 43},
             {"attempt_id": "session", "task_id": "child", "kind": "subscription_session",
              "cost_usd": 0, "cost_final": True, "credential_profile_id": "account-a", "subscription_route": "codex"}]
    result = receipt.fold_tree("root", [], usage=usage + [usage[1]], coverage={"usage": "complete"},
                               mind_comparison="I would choose solo next time.")
    assert len(result["cost"]["attempts"]) == 2 and result["cost"]["total_usd"] is None
    assert result["cost"]["unknown_attempts"] == 1
    assert result["cost"]["attempts"][1]["account"]["credential_profile_id"] == "account-a"
    assert [p["task_id"] for p in result["supervisor_context_pressure"]] == ["root"]
    assert result["mind_comparison"]["author"] == "mind"
    usage[0].update(cost_usd=0.25, cost_final=True)
    result = receipt.fold_tree("root", [], usage=usage, coverage={"usage": "complete"})
    assert result["cost"]["total_usd"] == 0.25
    assert result["mind_comparison"]["state"] == "not_recorded"


def test_supervisor_pressure_does_not_relabel_an_executor_context():
    usage = [{"attempt_id": "api", "task_id": "child", "kind": "attempt", "physical_context": {"target_total_tokens": 50}}]
    child = actor("task:child", 0, 10, task_id="child")
    assert receipt.fold_tree("root", [child], usage=usage)["supervisor_context_pressure"] == []
    child["supervisor_route"] = {"model": "explicit-supervisor"}
    assert receipt.fold_tree("root", [child], usage=usage)["supervisor_context_pressure"][0]["task_id"] == "child"


def test_terminal_child_publication_revises_receipt_and_replay_does_not(tmp_path):
    write_task_result(tmp_path, "root", "running", started_at="2026-10-22T00:00:00Z")
    write_task_result(tmp_path, "child", "running", root_task_id="root", parent_task_id="root",
                      started_at="2026-10-22T00:01:00Z")
    receipt.publish(tmp_path, "root")
    write_task_result(tmp_path, "root", "completed", _terminal_observed=True)
    first = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert first["state"] == "provisional"
    write_task_result(tmp_path, "child", "completed", _terminal_observed=True)
    closed = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert closed["state"] == "closed" and closed["revision"] > first["revision"]
    write_task_result(tmp_path, "child", "completed")
    assert load_task_result(tmp_path, "root")["swarm_receipt"] == closed


def test_late_ledger_publication_revises_existing_receipt_after_transaction(tmp_path):
    from ouroboros.usage_accounting import record_subscription_session

    write_task_result(tmp_path, "root", "completed")
    receipt.publish(tmp_path, "root")
    before = load_task_result(tmp_path, "root")["swarm_receipt"]
    args = {"drive_root": tmp_path, "route": "codex", "task_id": "root", "root_task_id": "root",
            "credential_profile_id": "paid-profile", "spend_usd": 1.25}
    attempt_id = record_subscription_session("run-one", **args)
    after = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert after["revision"] > before["revision"]
    assert after["cost"]["total_usd"] == 1.25
    assert after["cost"]["attempts"][0]["attempt_id"] == attempt_id
    record_subscription_session("run-one", **args)
    assert load_task_result(tmp_path, "root")["swarm_receipt"] == after


def _count_tree_reads(monkeypatch):
    from ouroboros import swarm_receipt_sources

    tree_inputs = swarm_receipt_sources.tree_inputs
    roots = []

    def count(root, root_id, **kwargs):
        roots.append(root_id)
        return tree_inputs(root, root_id, **kwargs)

    monkeypatch.setattr(swarm_receipt_sources, "tree_inputs", count)
    return roots


@pytest.mark.parametrize("actor", ["root", "child"])
def test_late_settlement_replaces_unknown_cost_of_same_attempt(tmp_path, monkeypatch, actor):
    from ouroboros.usage_store import hold

    if actor == "root":
        write_task_result(tmp_path, "root", "completed")
    else:
        write_task_result(tmp_path, "root", "completed", root_task_id="root", metadata={"root_task_id": "other"})
        write_task_result(tmp_path, "child", "completed", root_task_id="root", parent_task_id="root")
    receipt.publish(tmp_path, "root")
    reads = _count_tree_reads(monkeypatch)
    previous = None
    for state in ("reserved", "dispatched", "unresolved", "settled"):
        reads.clear()
        fields = {"attempt_id": "late-api", "kind": "attempt", "state": state,
                  "task_id": actor, "root_task_id": "root", "provider": "test", "model": "test/model"}
        if state == "settled":
            fields.update(cost_usd=0.4, cost_final=True, settle_reason="late_receipt")
        with hold(tmp_path) as txn:
            previous = txn.write(fields, previous)
        result = load_task_result(tmp_path, "root")["swarm_receipt"]
        assert reads == ["root"]  # for a child, the real writer notified both IDs after this commit
        [attempt] = result["cost"]["attempts"]
        assert (attempt["attempt_id"], attempt["task_id"], attempt["cost_final"]) == (
            "late-api", actor, state == "settled")
        assert result["cost"]["total_usd"] == (0.4 if state == "settled" else None)
    reads.clear()
    receipt.usage_changed(tmp_path, [actor, "root"])
    assert reads == ["root"] and load_task_result(tmp_path, "root")["swarm_receipt"] == result


def _ended(value):
    return {row["id"] for row in value["actor_intervals"] if row["terminal"]}


def test_a_custody_write_folds_a_provisional_tree_and_never_a_closed_one(tmp_path, monkeypatch):
    """No receipt reads what drive settlement writes. While the receipt is provisional, a write that changes the row
    folds the tree once, which carries an earlier publication a busy store refused; the same settlement tried again
    writes and folds nothing. Once the tree is closed, a changed row is saved whole and folds nothing either: the pass
    settles the helpers of a tree one after another, and each used to fold all of them."""
    from ouroboros import task_custody, task_store
    from ouroboros.store import StoreBusy

    write_task_result(tmp_path, "root", "running", started_at="2026-10-22T00:00:00Z")
    for helper in ("child", "sibling"):
        write_task_result(tmp_path, helper, "running", root_task_id="root", parent_task_id="root",
                          started_at="2026-10-22T00:01:00Z")
    receipt.publish(tmp_path, "root")
    write_task_result(tmp_path, "root", "completed", _terminal_observed=True)
    patch, held = task_store.patch_document, [StoreBusy("publication held", reason="contention")]

    def publication(*args, **kwargs):
        if held:
            raise held.pop()
        return patch(*args, **kwargs)

    monkeypatch.setattr(task_store, "patch_document", publication)
    write_task_result(tmp_path, "child", "completed", _terminal_observed=True)  # its publication is refused
    stale = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert not held and "task:child" not in _ended(stale)
    reads = _count_tree_reads(monkeypatch)
    rows = ['{"kind": "owner_text", "text": "words no attempt read"}']

    def settle():
        row = load_task_result(tmp_path, "child")
        task_custody._write_custody_fields(tmp_path, "child", row, lambda current: task_custody._mail_fields(current, rows))

    settle()
    current = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert reads == ["root"] and load_task_result(tmp_path, "child")["unread_mailbox"]["rows"] == rows
    assert current["state"] == "provisional" and "task:child" in _ended(current)  # the sibling still works
    reads.clear()
    before = load_task_result(tmp_path, "child")
    for _attempt in range(3):
        settle()
    assert reads == [], "a covered projection wrote nothing: no fold of the tree for it"
    assert load_task_result(tmp_path, "child") == before and load_task_result(tmp_path, "root")["swarm_receipt"] == current
    write_task_result(tmp_path, "sibling", "completed", _terminal_observed=True)
    current = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert current["state"] == "closed"
    reads.clear()
    rows.append('{"kind": "owner_text", "text": "more words"}')
    settle()
    assert reads == [] and load_task_result(tmp_path, "child")["unread_mailbox"]["rows"] == rows
    assert load_task_result(tmp_path, "root")["swarm_receipt"] == current


@pytest.mark.parametrize("fault", ["publish_once", "publish_twice", "usage_read_once", "tree_read_once"])
def test_usage_refresh_keeps_the_next_alias_and_commit_after_failure(tmp_path, monkeypatch, fault):
    from ouroboros import swarm_rollup, task_store, usage_store
    from ouroboros.store import StoreBusy
    from ouroboros.usage_accounting import record_subscription_session

    write_task_result(tmp_path, "root", "completed")
    write_task_result(tmp_path, "child", "completed", root_task_id="root", parent_task_id="root")
    with usage_store.hold(tmp_path):
        pass
    before = receipt.publish(tmp_path, "root")
    reads = _count_tree_reads(monkeypatch)
    patch = task_store.patch_document
    hold = usage_store.hold
    patch_failures = {"publish_once": 1, "publish_twice": 2}.get(fault, 0)
    read_failure = fault == "usage_read_once"

    def patch_receipt(*args, **kwargs):
        nonlocal patch_failures
        if patch_failures:
            patch_failures -= 1
            raise StoreBusy("publication held", reason="contention")
        return patch(*args, **kwargs)

    def hold_ledger(*args, **kwargs):
        nonlocal read_failure
        if read_failure and reads and kwargs.get("write") is False:  # tree inputs, after admission and COMMIT
            read_failure = False
            raise usage_store.UsageLockUnavailable("ledger read held", reason="contention")
        return hold(*args, **kwargs)

    if fault == "tree_read_once":
        rollup = swarm_rollup.rollup_from_document

        tree_failure = True

        def read_tree(row):
            nonlocal tree_failure
            if tree_failure and reads == ["root"]:
                tree_failure = False
                raise OSError("fan-out witness unavailable")
            return rollup(row)

        monkeypatch.setattr(swarm_rollup, "rollup_from_document", read_tree)

    monkeypatch.setattr(task_store, "patch_document", patch_receipt)
    monkeypatch.setattr(usage_store, "hold", hold_ledger)
    actors = {"drive_root": tmp_path, "route": "codex", "task_id": "child", "root_task_id": "root"}
    first = record_subscription_session("first", **actors, spend_usd=0.25)
    after = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert reads == ["root", "root"]
    if fault == "publish_twice":
        assert after == before
    else:
        assert after["coverage"]["tree"] == after["coverage"]["usage"] == "complete"
        assert after["cost"]["total_usd"] == 0.25
        assert after["revision"] > before["revision"]
    reads.clear()
    second = record_subscription_session("second", **actors, spend_usd=0.5)
    final = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert reads == ["root"]
    assert final["revision"] > after["revision"] and final["cost"]["total_usd"] == 0.75
    assert {row["attempt_id"] for row in final["cost"]["attempts"]} == {first, second}


@pytest.mark.parametrize("replacement", ["before_anchor", "before_lock"])
def test_usage_refresh_rechecks_receipt_replaced_between_aliases(tmp_path, monkeypatch, replacement):
    from ouroboros import platform_layer, usage_store
    from ouroboros.usage_accounting import record_subscription_session

    write_task_result(tmp_path, "root", "completed")
    write_task_result(tmp_path, "child", "completed", root_task_id="root", parent_task_id="root")
    attempt = record_subscription_session("one", drive_root=tmp_path, route="codex", task_id="child",
                                          root_task_id="root", spend_usd=0.25)
    initial = receipt.publish(tmp_path, "root")
    assert initial["cost"]["total_usd"] == 0.25
    reads = _count_tree_reads(monkeypatch)
    hold = usage_store.hold
    sibling_pending = replacement == "before_lock"

    def unavailable(*args, **kwargs):
        if kwargs.get("write") is False:
            raise usage_store.UsageLockUnavailable("ledger held", reason="contention")
        return hold(*args, **kwargs)

    def replace_receipt():
        nonlocal sibling_pending
        sibling_pending = False
        with monkeypatch.context() as overlay:
            overlay.setattr(usage_store, "hold", unavailable)
            incomplete = receipt.publish(tmp_path, "root")
        assert incomplete["coverage"]["usage"] == "unknown" and incomplete["cost"]["total_usd"] is None
        assert incomplete["revision"] == initial["revision"] + 1

    acquire = platform_layer.acquire_exclusive_file_lock

    def acquire_after_sibling(path, **kwargs):
        if sibling_pending and path.name.startswith("swarm_receipt."):
            # The alias already saw the complete revision; the sibling finishes before it takes the lock.
            monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire)
            replace_receipt()
        return acquire(path, **kwargs)

    def aliases():
        yield "child"
        if replacement == "before_anchor":
            replace_receipt()
        else:
            monkeypatch.setattr(platform_layer, "acquire_exclusive_file_lock", acquire_after_sibling)
        yield "root"

    receipt.usage_changed(tmp_path, aliases())
    if sibling_pending:
        # A skipped alias leaves the in-flight publisher free to finish after it returns.
        replace_receipt()
    final = load_task_result(tmp_path, "root")["swarm_receipt"]
    assert final["revision"] == initial["revision"] + 2 and final["cost"]["total_usd"] == 0.25
    assert [row["attempt_id"] for row in final["cost"]["attempts"]] == [attempt]
    assert reads == ["root"] * 3


def test_usage_refresh_resolves_each_alias_against_the_current_tree(tmp_path, monkeypatch):
    from ouroboros import task_store
    from ouroboros.usage_store import hold

    for task_id in ("root", "other", "no-receipt"):
        write_task_result(tmp_path, task_id, "running")
    write_task_result(tmp_path, "moving", "running", root_task_id="root", parent_task_id="root")
    with hold(tmp_path):
        pass
    before = receipt.publish(tmp_path, "root")
    other_before = receipt.publish(tmp_path, "other")
    reads = _count_tree_reads(monkeypatch)
    anchor = task_store.receipt_anchor
    looked_up = []

    def read_anchor(root, identity):
        looked_up.append(identity)
        if identity == "temporarily-unreadable":
            raise OSError("anchor unavailable")
        return anchor(root, identity)

    monkeypatch.setattr(task_store, "receipt_anchor", read_anchor)

    def affected_ids():
        yield from (None, "system:provider_test", "temporarily-unreadable", "absent", "no-receipt", "root")
        # Change membership after this batch's first publication, before the next lookup.
        write_task_result(tmp_path, "moving", "running", root_task_id="other", parent_task_id="other",
                          _refresh_swarm_receipt=False)
        yield from ("moving", "other")

    receipt.usage_changed(tmp_path, affected_ids())
    assert looked_up == ["temporarily-unreadable", "absent", "no-receipt", "root", "moving", "other", "other"]
    assert reads == ["root", "other"]
    assert load_task_result(tmp_path, "root")["swarm_receipt"] == before
    assert "swarm_receipt" not in load_task_result(tmp_path, "no-receipt")
    after = load_task_result(tmp_path, "other")["swarm_receipt"]
    assert after["revision"] > other_before["revision"]
    assert {row["id"] for row in after["actor_intervals"]} == {"task:other", "task:moving"}


def test_sleep_selection_and_actual_wake_produce_only_observed_edges(tmp_path, monkeypatch):
    from ouroboros import model_sleep, swarm_receipt_sources
    from ouroboros import store
    from ouroboros.subagent_metrics import set_name

    ctx = SimpleNamespace(task_id="root", drive_root=tmp_path, budget_drive_root=None,
                          _model_sleep={"sleep_id": "sleep-one", "tasks": ["child"]})
    model_sleep.begin(ctx, started_at=4)
    ctx._model_sleep = None  # owner_wait clears the request before announcing the warm resume
    monkeypatch.setattr("ouroboros.swarm_wait_facts.utc_now_iso", lambda: "1970-01-01T00:00:10Z")
    model_sleep.announce_resumed(ctx, "task:child:completed")
    with store.open_store(tmp_path, write=False) as txn:
        waits = list(txn.set_rows(set_name("swarm_waits", "root")).values())
    assert waits[0]["selection"]["tasks"] == ["child"]
    assert waits[0]["woke_by"] == "task:child:completed"
    actors = {"task:root": actor("task:root", 0, 12), "task:child": actor("task:child", 4, 10)}
    edges = swarm_receipt_sources._wait_edges(actors, waits)
    assert any(e["from"] == "task:child" for e in edges)
    assert receipt.fold_tree("root", list(actors.values()), edges=edges)["longest_causal_path"]["observed_seconds"] == 8
    waits[0]["selection"]["tasks"] = []
    actors = {"task:root": actor("task:root", 0, 12), "task:child": actor("task:child", 4, 10)}
    assert not any(e["from"] == "task:child" for e in swarm_receipt_sources._wait_edges(actors, waits))


def test_tree_receipt_reads_measurement_producers_by_task_through_their_index(tmp_path):
    """One home for a measurement: the receipt reads the producers of the tree's tasks (call, run and review, with
    their account bindings) by task and first write through the index, never a scan; a body SQLite cannot read
    as JSON still counts; no per-task copy is written and another tree's producer stays out."""
    import math
    from ouroboros import maintenance, store, store_hot_facts, store_import, subagent_metrics as metrics
    from ouroboros import swarm_receipt_sources as sources
    from ouroboros.usage_store import hold

    write_task_result(tmp_path, "root", "completed")
    write_task_result(tmp_path, "child", "completed", root_task_id="root", parent_task_id="root")
    write_task_result(tmp_path, "other", "completed")
    with hold(tmp_path) as txn:
        txn.write({"attempt_id": "attempt", "kind": "external_unmetered", "state": "settled", "task_id": "child",
                   "root_task_id": "root", "cost_usd": None, "provider": "test"})
    base = {"row_id": "worker", "row_identity": {"kind": "api_model", "target_id": "test/model"}, "purpose": "execution",
            "ts": "2026-10-22T00:00:00Z", "dispatched": True, "terminal": True, "answer_received": True}
    run = ("run:r", "child", {"kind": "delegated_run", "start": "2026-10-22T00:00:01Z", "end": "2026-10-22T00:00:05Z",
                              "terminal": True, "account": {"profile_id": "subscription"}})
    for producer, task, fields in (  # a task's producers in first-write order, opposite to their ids
            run, ("review:seat", "root", {"kind": "review", "terminal": True, "usage_ref": {"ledger_attempt_ids": ["seat"]}}),
            ("call:c", "child", {"kind": "api_call", "requested_profile": "chosen",
                                 "observed_route": {"credentialProfileId": "served"},
                                 "usage_ref": {"ledger_attempt_ids": ["attempt"], "observed_attempt_id": "attempt"}}),
            ("run:elsewhere", "other", {"kind": "delegated_run", "terminal": True}),
            (*run[:2], {**run[2], "end": "2026-10-22T00:00:06Z"})):  # a re-publication keeps the first position
        metrics.publish(tmp_path, {**base, "producer_id": producer, "task_id": task,
                                   "actor": {"id": producer, "task_id": task, **fields}})
    maintenance.run_job(tmp_path, "subagent_metrics")
    with store.open_store(tmp_path, write=True) as txn:
        txn.put_row(metrics.PRODUCERS, "run:nan", {**base, "producer_id": "run:nan", "task_id": "root", "duration_sec": math.nan,
                    "actor": {"id": "run:nan", "task_id": "root", "kind": "delegated_run", "terminal": False}})
        assert not [name for name in txn.set_names() if name.startswith("swarm_actors-")]

    def read():
        statements = []
        with store.open_store(tmp_path, write=False) as txn:
            txn.conn.set_trace_callback(statements.append)
            measured = sources._measurements(txn, ["child", "root"])
            txn.conn.set_trace_callback(None)
            plans = [" ".join(row[3] for row in txn.conn.execute("EXPLAIN QUERY PLAN " + sql)) for sql in statements
                     if "obligations" in sql]
            return [event["producer_id"] for event in measured], plans, txn.meta("schema_version")

    order = ["run:r", "call:c", "review:seat", "run:nan"]
    measured, plans, _version = read()
    assert measured == order
    assert len(plans) == 2 and all("SEARCH obligations USING INDEX subagent_producers_by_task (" in plan
                                   and "SCAN obligations" not in plan for plan in plans), plans
    with store.open_store(tmp_path, write=True) as txn:  # a store the index's version step has not reached yet
        txn.conn.execute("DROP INDEX subagent_producers_by_task")
        txn.set_meta("schema_version", store_hot_facts.PRODUCER_TASK_VERSION - 1)
    measured, plans, version = read()
    assert (measured, version) == (order, store_hot_facts.PRODUCER_TASK_VERSION - 1)
    assert not any("subagent_producers_by_task" in plan for plan in plans)
    store_import.upgrade_current_schema(tmp_path)
    measured, plans, version = read()
    assert measured == order and version >= store_hot_facts.PRODUCER_TASK_VERSION
    assert len(plans) == 2 and all("USING INDEX subagent_producers_by_task (" in plan for plan in plans), plans
    inputs = sources.tree_inputs(tmp_path, "root")
    actors = {actor["id"]: actor for actor in inputs["actors"]}
    assert {"review:seat", "run:r", "run:nan"} <= set(actors) and not {"call:c", "run:elsewhere"} & set(actors)
    assert actors["run:r"]["account"] == {"profile_id": "subscription"}
    assert actors["run:r"]["start"] == "2026-10-22T00:00:01Z"
    [attempt] = inputs["usage"]
    assert (attempt["actor_id"], attempt["requested_profile"], attempt["observed_route"]) == (
        "task:child", "chosen", {"credentialProfileId": "served"})
    receipt.publish(tmp_path, "root")
    before = load_task_result(tmp_path, "root")["swarm_receipt"]
    metrics.publish(tmp_path, {**base, "producer_id": "review:seat", "task_id": "root", "actor": {
        "id": "review:seat", "task_id": "root", "kind": "review", "terminal": True, "end": "2026-10-22T00:00:09Z",
        "usage_ref": {"ledger_attempt_ids": ["seat"]}}})
    after = load_task_result(tmp_path, "root")["swarm_receipt"]
    seat = next(actor for actor in after["actor_intervals"] if actor["id"] == "review:seat")
    assert after["revision"] > before["revision"] and seat["end"] == "2026-10-22T00:00:09Z", "a late answer revises it"


def test_ordinary_task_writes_do_not_scan_tree_until_receipt_exists(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.swarm_receipt_sources.tree_inputs", lambda *a, **kw: pytest.fail("tree scan"))
    write_task_result(tmp_path, "root", "running")
    write_task_result(tmp_path, "root", "completed")


@pytest.mark.parametrize("case", ["selected", "pending", "additional"])
def test_review_detach_retains_the_canonical_waking_actor(tmp_path, monkeypatch, case):
    from ouroboros import review_pause, store, swarm_receipt_sources
    from ouroboros.subagent_metrics import set_name
    from tests.test_review_wake_selection import _entry, _pin

    entry = _entry("pending" if case == "pending" else "responded", additional=case == "additional")
    selected = {"reviewers": [] if case == "unselected" else [_pin()]}
    binding = {"task_id": "root", "drive_root": tmp_path, "selection": selected}
    monkeypatch.setattr(review_pause, "author_paused", lambda _op: False)
    monkeypatch.setattr("ouroboros.swarm_wait_facts.utc_now_iso", lambda: "1970-01-01T00:00:10Z")
    with review_pause.receptive_author(binding):
        binding["_swarm_wait_started"] = 4
        assert review_pause.author_detaches(None, [entry]) is (case == "selected")
    with store.open_store(tmp_path, write=False) as txn:
        waits = list(txn.set_rows(set_name("swarm_waits", "root")).values())
    assert waits[0]["woke_by"] == ("review_result" if case == "selected" else "whole_panel_returned")
    actors = {"task:root": actor("task:root", 0, 12), "review:op:seat": actor("review:op:seat", 4, 10)}
    edges = swarm_receipt_sources._wait_edges(actors, waits)
    assert any(edge["from"] == "review:op:seat" for edge in edges) is (case == "selected")


def test_only_tree_end_initializes_the_tree_receipt(tmp_path):
    from ouroboros.task_finalization import build_swarm_efficiency

    write_task_result(tmp_path, "root", "running")
    write_task_result(tmp_path, "child", "running", root_task_id="root", parent_task_id="root")
    env = SimpleNamespace(drive_root=tmp_path)
    build_swarm_efficiency(env, {"id": "child", "root_task_id": "root", "parent_task_id": "root"})
    assert "swarm_receipt" not in load_task_result(tmp_path, "child")
    assert "swarm_receipt" not in load_task_result(tmp_path, "root")
    build_swarm_efficiency(env, {"id": "root"})
    assert load_task_result(tmp_path, "root")["swarm_receipt"]["state"] == "provisional"


def test_receipt_source_failure_does_not_erase_observed_fanout(tmp_path, monkeypatch, caplog):
    from ouroboros.store import StoreBusy
    from tests.test_swarm_rollup import emit, build

    write_task_result(tmp_path, "parent", "running")
    emit(tmp_path)
    monkeypatch.setattr("ouroboros.swarm_receipt_sources.tree_inputs",
                        lambda *a, **kw: (_ for _ in ()).throw(OSError("unavailable source")))
    assert build(tmp_path)["subagent_count"] == 1
    # Each failed publication is one line naming its tree: a held store without a stack, any other fault with it.
    caplog.set_level(logging.WARNING, logger=receipt.__name__)
    for failure in (OSError("unavailable source"), StoreBusy("held", reason="contention")):
        caplog.clear()
        monkeypatch.setattr("ouroboros.swarm_receipt_sources.tree_inputs",
                            lambda *a, failure=failure, **kw: (_ for _ in ()).throw(failure))
        assert receipt.publish(tmp_path, "parent") is None
        [line] = [record for record in caplog.records if record.name == receipt.__name__]
        assert "root_task_id=parent" in line.getMessage()
        assert bool(line.exc_info) is not isinstance(failure, StoreBusy)


def test_full_task_handoff_discloses_receipt_only_when_recorded():
    import json
    from ouroboros.tools.control_task_results import _subtask_outcome_summary

    measured = receipt.fold_tree("root", [actor("root", 0, 2)])
    assert json.loads(_subtask_outcome_summary({"swarm_receipt": measured}))["swarm_receipt"] == measured
    assert "swarm_receipt" not in json.loads(_subtask_outcome_summary({}))


@pytest.mark.parametrize("task_id,expected", [("root", True), ("system:provider_test", False)])
def test_accounting_refresh_reads_only_task_result_identities(tmp_path, monkeypatch, task_id, expected):
    """The hook asks the store for typed facts of a task identity; it never parses a
    task result and never asks about a system accounting id."""
    from ouroboros import swarm_receipt, task_results, task_store

    lookups, publishes = [], []
    monkeypatch.setattr(task_results, "load_task_result",
                        lambda root, identity, **kwargs: pytest.fail("a receipt refresh parsed a task result"))
    monkeypatch.setattr(task_store, "receipt_anchor",
                        lambda root, identity: lookups.append(identity) or (identity, True, 1))
    monkeypatch.setattr(swarm_receipt, "publish", lambda root, identity: publishes.append(identity))
    swarm_receipt.refresh_for_task(tmp_path, task_id)
    assert lookups == publishes == ([task_id] if expected else [])


def test_refresh_follows_the_stored_root_and_skips_roots_without_a_receipt(tmp_path, monkeypatch):
    from ouroboros import swarm_receipt
    from ouroboros.task_results import write_task_result

    write_task_result(tmp_path, "root-a", "running")
    write_task_result(tmp_path, "child-a", "completed", root_task_id="root-a")
    publishes = []
    monkeypatch.setattr(swarm_receipt, "publish", lambda root, identity: publishes.append(identity))
    swarm_receipt.refresh_for_task(tmp_path, "child-a")
    assert publishes == []  # the root holds no receipt yet: nothing to revise
    from ouroboros.task_store import patch_document
    patch_document(tmp_path, "root-a", lambda current: {**current, "swarm_receipt": {"revision": 1}})
    swarm_receipt.refresh_for_task(tmp_path, "child-a")
    swarm_receipt.refresh_for_task(tmp_path, {"task_id": "child-a", "root_task_id": "root-a"})
    assert publishes == ["root-a", "root-a"]
    assert swarm_receipt.refresh_for_task(tmp_path, "absent-task") is None and publishes == ["root-a", "root-a"]


def test_receipt_anchor_resolves_the_root_and_the_receipt_without_a_body_parse(tmp_path):
    """Typed root, legacy metadata root (NULL or empty typed column), the task itself; JSON
    null and an absent key both mean no receipt, any other value means one; a root header
    without its body triggers nothing; an absent task is None."""
    from ouroboros import store, task_store

    with store.open_store(tmp_path, write=True) as txn:
        txn.store_task({"task_id": "root", "status": "running", "swarm_receipt": {"revision": 1}})
        txn.store_task({"task_id": "child", "status": "completed", "root_task_id": "root"})
        txn.store_task({"task_id": "legacy", "status": "completed", "metadata": {"root_task_id": "root"}})
        txn.conn.execute("UPDATE tasks SET root_task_id=NULL WHERE task_id='legacy'")
        txn.store_task({"task_id": "self", "status": "running"})
        txn.conn.execute("UPDATE tasks SET root_task_id=NULL WHERE task_id='self'")
    assert task_store.receipt_anchor(tmp_path, "child") == ("root", True, 1)
    assert task_store.receipt_anchor(tmp_path, "legacy") == ("root", True, 1)
    assert task_store.receipt_anchor(tmp_path, "self") == ("self", False, None)
    assert task_store.receipt_anchor(tmp_path, "missing") is None
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE tasks SET root_task_id='' WHERE task_id='legacy'")
    assert task_store.receipt_anchor(tmp_path, "legacy") == ("root", True, 1)
    for value, expected, revision in ((None, False, None), ({}, True, None), (False, True, None),
                                      ({"revision": True}, True, None), ({"revision": 2}, True, 2)):
        with store.open_store(tmp_path, write=True) as txn:
            txn.store_task({"task_id": "root", "status": "running", "swarm_receipt": value})
        assert task_store.receipt_anchor(tmp_path, "child") == ("root", expected, revision), value
    with store.open_store(tmp_path, write=True) as txn:
        txn.conn.execute("DELETE FROM task_bodies WHERE task_id='root'")
    assert task_store.receipt_anchor(tmp_path, "child") == ("root", False, None)
    assert task_store.receipt_anchor(tmp_path, "root") is None


def test_a_definite_start_refusal_stays_a_fact_of_the_tree_and_a_reviews_start_is_not_a_helpers(tmp_path):
    """Refused, it leaves ``custody_open`` and has no actor; a receipt that lost it would read as nothing tried."""
    from ouroboros import delegate_custody as custody

    write_task_result(tmp_path, "root", "completed")
    write_task_result(tmp_path, "child", "completed", root_task_id="root", parent_task_id="root")
    clean = receipt.publish(tmp_path, "root")
    assert clean["refused_starts"] == [], "a receipt that read the refusals says none, which an older one cannot say"
    assert receipt.publish(tmp_path, "root") == clean, "and stays one revision while nothing changes"
    assert "refused_starts" not in receipt.fold_tree("root", []), "a fold given no custody facts claims nothing"
    for task_id, invocation, extra in (("child", "helper-start", {}), ("root", "review-start", {"review_wave_id": "wave"})):
        assert custody.record_start_requested(tmp_path, task_id=task_id, root_task_id="root", invocation_id=invocation,
                                              request={"prompt": "already submitted"}, **extra)
    pending = receipt.publish(tmp_path, "root")
    assert {a["invocation_id"]: a["kind"] for a in pending["actor_intervals"] if a.get("invocation_id")} == {
        "helper-start": "delegated_start", "review-start": "review_custody"}
    assert pending["state"] == "provisional"
    for task_id, invocation in (("child", "helper-start"), ("root", "review-start")):
        assert custody.emit(tmp_path, custody.START_FAILED, {"task_id": task_id, "invocation_id": invocation,
                                                             "definite": True, "reason": "engine_refused"})
    refused = receipt.publish(tmp_path, "root")
    assert refused["refused_starts"] == [{"invocation_id": "helper-start", "task_id": "child", "reason": "engine_refused"}]
    assert refused["state"] == "closed", "a settled refusal holds nothing open"
    assert not any(a.get("invocation_id") for a in refused["actor_intervals"])
    assert load_task_result(tmp_path, "root")["swarm_receipt"]["refused_starts"] == refused["refused_starts"]
