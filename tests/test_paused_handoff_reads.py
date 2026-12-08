"""The paused-work display reads only the model requests still awaiting an answer (#1528).

``owner_pause.trees_model_requests`` answers every paused root in one read of the usage store's open-set index,
narrowed to dispatched and unresolved rows: the only states ``tree_census.model_handoffs`` names. Admission's
``tree_model_requests`` keeps the whole open set, whose reserved rows tie damaged members to their tree
(``tests/test_tree_census_damage.py``); a context build's roster reads that whole set of every live tree in one read
(``tree_census.trees_open_attempts``) and must answer each tree exactly as its single read does. Attempts are written by the store's own writer, cloned from rows the real
accounting API produced; the display's consumer (``work_status.model_tails``) is read beside each answer.
"""
from __future__ import annotations

import pytest

from tests._cost_meter import CostMeter, tagged

ROOTS = ("paused-a", "paused-b", "paused-c")
_DROP = {"revision", "seq", "ts"}


def _templates(root):
    """One row chain per state, as the real accounting API writes it (read back as the store holds it)."""
    from ouroboros import usage_accounting as ua, usage_store

    def request(task):
        return ua.AttemptRequest(model="vendor/model", provider="test", reservation_usd=.2, drive_root=root,
                                 task_id=task, root_task_id="template-root", category="task", source="llm.chat")

    def row(reservation):
        with usage_store.read(root) as txn:
            return txn.attempt(reservation.attempt_id)

    chains = {}
    for state in ("abandoned", "unresolved", "settled"):
        reserved = ua.reserve_attempt(request(f"template-{state}"))
        chain = [row(reserved)]
        ua.mark_dispatched(reserved)
        chain.append(row(reserved))
        if state == "abandoned":
            ua.terminalize_abandoned_attempt(reserved, reason="owner_task_terminal")
        elif state == "unresolved":
            ua.mark_unresolved(reserved, "provider_outcome_unknown")
        else:
            ua.settle_attempt(reserved, {"prompt_tokens": 10, "completion_tokens": 5}, cost_usd=0.001,
                              cost_final=True)
        chains[state] = [*chain, row(reserved)]
    chains["dispatched"] = chains["settled"][:2]
    chains["reserved"] = chains["settled"][:1]
    return chains


def _seed(root, chains, plan, stamp=None):
    """``plan``: (state, count, root_task_id, task_id) rows, each walking its template chain; ``stamp(n)``: the
    n-th attempt's time (default: the write's)."""
    from ouroboros import usage_store

    counter = 0
    with usage_store.hold(root) as txn:
        for state, count, root_task_id, task_id in plan:
            for _ in range(count):
                counter += 1
                previous = None
                for template in chains[state]:
                    row = {key: value for key, value in template.items() if key not in _DROP}
                    row.update(attempt_id=f"att-{state}-{counter:06d}", task_id=task_id, root_task_id=root_task_id,
                               parent_task_id=root_task_id)
                    if row.get("billing_group_id"):
                        row["billing_group_id"] = root_task_id
                    if stamp is not None:
                        row["ts"] = stamp(counter)
                    previous = txn.write(row, previous)


def _trees(root):
    from ouroboros.task_results import write_task_result

    for rid in ROOTS:
        write_task_result(root, rid, "running", root_task_id=rid, text="paused root")
        write_task_result(root, f"{rid}-c0", "completed", parent_task_id=rid, root_task_id=rid,
                          delegation_role="subagent", result="member")


def _answers(root):
    from ouroboros.gateway.work_status import model_tails
    from supervisor import tree_census

    tree_census._MEMO.clear()
    plural = tree_census.trees_model_handoffs(root, ROOTS)
    tree_census._MEMO.clear()
    single = {rid: tree_census.model_handoffs(root, rid) for rid in ROOTS}
    tree_census._MEMO.clear()
    batch = tree_census.trees_open_attempts(root, ROOTS)
    roster = {rid: tree_census.roster_model_handoffs(root, rid, batch) for rid in ROOTS}
    assert roster == single, "the roster's one read answers every tree as its single read does"
    return plural, single, {rid: model_tails(plural[rid]) for rid in ROOTS}, {rid: model_tails(single[rid])
                                                                               for rid in ROOTS}


@pytest.mark.parametrize("reader", ["trees_model_requests", "trees_open_model_requests"])
def test_the_display_read_addresses_the_open_set_index(tmp_path, monkeypatch, reader):
    from ouroboros import owner_pause, usage_store

    _templates(tmp_path)
    statements, real = [], usage_store.capture
    monkeypatch.setattr(usage_store, "capture",
                        lambda conn, sql, params, *a, **k: statements.append((conn, sql, params)) or real(
                            conn, sql, params, *a, **k))
    assert getattr(owner_pause, reader)(tmp_path, ROOTS) == {rid: [] for rid in ROOTS}
    (conn, sql, params), = statements
    with usage_store.read(tmp_path) as txn:
        plan = [str(row[-1]) for row in txn.conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
    assert any("attempts_open" in step for step in plan), plan
    if reader == "trees_model_requests":  # two states of the open set: a search of its index, never a walk
        assert not any(step.startswith("SCAN attempts") for step in plan), plan
    else:  # the whole open set: one pass over the open-set index alone, never a root's history
        assert [step for step in plan if "attempts" in step] == ["SCAN attempts USING INDEX attempts_open"], plan


@pytest.mark.parametrize("state", ["none", "reserved", "abandoned", "settled", "dispatched", "unresolved",
                                   "review_dispatched"])
def test_the_display_answers_what_admission_answers_for_every_state(tmp_path, state):
    _trees(tmp_path)
    chains = _templates(tmp_path)
    if state == "review_dispatched":
        chains["review_dispatched"] = [{**row, "review_slot_id": "slot", "review_skill": "review"}
                                       for row in chains["dispatched"]]
    if state != "none":
        _seed(tmp_path, chains, [(state, 2, "paused-a", "paused-a-c0")])
    plural, single, plural_tails, single_tails = _answers(tmp_path)
    assert plural == single and plural_tails == single_tails
    named = [row["kind"] for row in plural["paused-a"]]
    assert named == (["model_handoff"] * 2 if state in {"dispatched", "unresolved", "review_dispatched"} else [])
    assert plural["paused-b"] == plural["paused-c"] == []


def test_a_tree_without_a_sent_request_reads_no_member(tmp_path, monkeypatch):
    from supervisor import tree_census

    _trees(tmp_path)
    chains = _templates(tmp_path)
    _seed(tmp_path, chains, [("reserved", 2, "paused-a", "paused-a-c0"), ("abandoned", 5, "paused-a", "paused-a-c0"),
                             ("abandoned", 5, "paused-b", "paused-b-c0"), ("dispatched", 1, "paused-c", "paused-c-c0")])
    censuses, real = [], tree_census.writer_facts
    monkeypatch.setattr(tree_census, "writer_facts", lambda root, tree, **k: censuses.append(tree) or real(root, tree, **k))
    tree_census._MEMO.clear()
    answered = tree_census.trees_model_handoffs(tmp_path, ROOTS)
    assert censuses == ["paused-c"], "only the tree with a sent request reads its members"
    assert answered["paused-a"] == answered["paused-b"] == []
    assert [row["kind"] for row in answered["paused-c"]] == ["model_handoff"]


@pytest.mark.parametrize("shape", ["inactive_only", "reserved_only", "inactive_plus_dispatched"])
def test_a_broken_census_shows_the_owner_the_same_display(tmp_path, monkeypatch, shape):
    """Only the intermediate row differs: no member read, so no unreadable census beside unsent requests."""
    from ouroboros import owner_pause

    _trees(tmp_path)
    chains = _templates(tmp_path)
    plan = [("abandoned", 3, "paused-a", "paused-a-c0")] * (shape != "reserved_only")
    plan.append(("reserved", 2, "paused-a", "paused-a-c0"))
    if shape == "inactive_plus_dispatched":
        plan.append(("dispatched", 1, "paused-a", "paused-a-c0"))
    _seed(tmp_path, chains, plan)

    def broken(*_args, **_kwargs):
        raise ValueError("tree_membership_unreadable")

    monkeypatch.setattr(owner_pause, "tree_member_results", broken)
    plural, single, plural_tails, single_tails = _answers(tmp_path)
    assert [row["kind"] for row in single["paused-a"]] == ["attempt_custody_unreadable"]
    assert [row["kind"] for row in plural["paused-a"]] == (
        [] if shape != "inactive_plus_dispatched" else ["attempt_custody_unreadable"])
    assert plural_tails == single_tails == {rid: [] for rid in ROOTS}


def test_the_display_read_is_flat_against_history_and_unsent_rows(tmp_path):
    from ouroboros import owner_pause

    def measured(name, inactive):
        root = tmp_path / name
        root.mkdir()
        chains = _templates(root)
        plan = [("dispatched", 1, rid, f"{rid}-c0") for rid in ROOTS]
        plan += [("unresolved", 1, rid, f"{rid}-c0") for rid in ROOTS]
        plan += [(state, inactive, rid, f"{rid}-c0") for rid in ROOTS for state in ("settled", "abandoned", "reserved")]
        plan.append(("abandoned", inactive, "unpaused-root", "unpaused-root-t"))
        _seed(root, chains, plan)
        with CostMeter(root) as meter:
            rows = tagged(name, lambda: owner_pause.trees_model_requests(root, ROOTS))
            counts = meter.snapshot(name)["counts"]
        assert {rid: sorted(row["state"] for row in rows[rid]) for rid in ROOTS} == {
            rid: ["dispatched", "unresolved"] for rid in ROOTS}
        return {key: counts.get(key, 0) for key in ("statements", "rows_crossed", "json_loads", "json_chars")}

    small, large = measured("small", 2), measured("large", 200)
    assert small == large, (small, large)


def test_the_roster_read_gives_each_tree_its_single_read_in_order(tmp_path):
    """Every open state of three trees, timed so that time order differs from write order and from the open-set
    index's (state, row) order: each tree's list is its single read's, in write order (``decode_attempts``);
    settled rows and a tree with nothing open beside them."""
    from ouroboros import owner_pause

    chains = _templates(tmp_path)
    plan = [(state, 2, rid, f"{rid}-c0") for rid in ROOTS[:2]
            for state in ("unresolved", "reserved", "settled", "abandoned", "dispatched")]
    _seed(tmp_path, chains, plan, stamp=lambda n: f"2026-12-01T12:{59 - n // 2:02d}:00+00:00")
    batch = owner_pause.trees_open_model_requests(tmp_path, ROOTS)
    assert batch == {rid: owner_pause.tree_model_requests(tmp_path, rid) for rid in ROOTS}
    for rid in ROOTS[:2]:
        ids = [row["attempt_id"] for row in batch[rid]]
        numbers = [int(ident.rsplit("-", 1)[1]) for ident in ids]
        assert numbers == sorted(numbers), ids
        assert {ident.split("-")[1] for ident in ids} == {"unresolved", "reserved", "abandoned", "dispatched"}
    assert batch[ROOTS[2]] == []


def test_an_unreadable_store_answers_every_roster_tree_as_its_single_read(tmp_path, monkeypatch):
    from ouroboros import usage_store
    from supervisor import tree_census

    def unreadable(*_args, **_kwargs):
        raise usage_store.UsageAccountingError("usage store unreadable")

    monkeypatch.setattr(usage_store, "read", unreadable)
    batch = tree_census.trees_open_attempts(tmp_path, ROOTS)
    roster = {rid: tree_census.roster_model_handoffs(tmp_path, rid, batch) for rid in ROOTS}
    assert roster == {rid: tree_census.model_handoffs(tmp_path, rid) for rid in ROOTS} == {
        rid: [{"kind": "attempt_custody_unreadable", "detail": "usage store unreadable"}] for rid in ROOTS}


def test_a_context_build_reads_every_live_trees_attempts_once(tmp_path, monkeypatch):
    from ouroboros import usage_store
    from ouroboros.live_works import live_works_present
    from tests._shared import write_queue_document
    from ouroboros.utils import utc_now_iso

    chains = _templates(tmp_path)
    _seed(tmp_path, chains, [("dispatched", 1, rid, f"{rid}-c0") for rid in ROOTS])
    write_queue_document(tmp_path / "state" / "queue_snapshot.json", {"ts": utc_now_iso(), "running": [], "pending": [
        {"id": rid, "attempt": 1, "task": {"id": rid, "title": rid, "_attempt": 1,
                                           "_budget_pause": {"exact_continuation": True}}} for rid in ROOTS]})
    reads, real = [], usage_store.capture
    monkeypatch.setattr(usage_store, "capture", lambda conn, sql, *a, **k: (
        reads.append(sql) if "FROM attempts" in sql else None) or real(conn, sql, *a, **k))
    works = live_works_present(tmp_path)["works"]
    assert sorted(work["task_id"] for work in works if work.get("waiting")) == sorted(ROOTS)
    assert len(reads) == 1, reads
