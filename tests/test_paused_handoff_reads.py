"""The paused-work display reads only the model requests still awaiting an answer (#1528).

``owner_pause.trees_model_requests`` answers every paused root in one read of the usage store's open-set index,
narrowed to dispatched and unresolved rows: the only states ``tree_census.model_handoffs`` names. Admission's
``tree_model_custody`` also reads open member links, including reserved and abandoned attempts
(``tests/test_tree_census_damage.py``). Attempts are written by the store's own writer, cloned from rows the real
accounting API produced; the display's consumer (``work_status.model_tails``) is read beside each answer. The mind's
roster (``peer_roster``) draws the same tails from the same one read, made only when a tree asks.
"""
from __future__ import annotations

import json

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


def _seed(root, chains, plan):
    """``plan``: (state, count, root_task_id, task_id) rows, each walking its template chain."""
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
    return plural, single, {rid: model_tails(plural[rid]) for rid in ROOTS}, {rid: model_tails(single[rid])
                                                                               for rid in ROOTS}


def test_the_display_read_addresses_the_open_set_index(tmp_path, monkeypatch):
    from ouroboros import owner_pause, usage_store

    _templates(tmp_path)
    statements, real = [], usage_store.capture
    monkeypatch.setattr(usage_store, "capture",
                        lambda conn, sql, params, *a, **k: statements.append((conn, sql, params)) or real(
                            conn, sql, params, *a, **k))
    assert owner_pause.trees_model_requests(tmp_path, ROOTS) == {rid: [] for rid in ROOTS}
    (conn, sql, params), = statements
    with usage_store.read(tmp_path) as txn:
        plan = [str(row[-1]) for row in txn.conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
    assert any("attempts_open" in step for step in plan), plan
    assert not any(step.startswith("SCAN attempts") for step in plan), plan


def _admission(root, monkeypatch, tree):
    """What an admission names of ``tree``'s sends, from its own full census."""
    from supervisor import tree_census
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _state, _workers = _install_queue(root, monkeypatch)
    return [row for row in tree_census.conflicting_writers(queue, tree, drive_root=root)
            if row["kind"] in {"model_handoff", "attempt_custody_unreadable"}]


BOUND = {"local_answer_consumer_id": "consumer-1", "local_answer_task_attempt": 2}


@pytest.mark.parametrize("state", ["none", "reserved", "abandoned", "settled", "dispatched", "unresolved",
                                   "review_dispatched", "bound", "bound_retired", "bound_retired_by_another_attempt",
                                   "unbound_retired", "retirement_unreadable"])
def test_the_display_answers_what_admission_answers_for_every_state(tmp_path, monkeypatch, state):
    """The display reads the sends' own retirement rows, an admission the whole tree: one answer."""
    from ouroboros.local_custody_repair import UNBOUND_KEY
    from ouroboros.model_wait import retire_model_consumers
    from ouroboros.store import open_store
    from ouroboros.task_store import put_handoffs

    _trees(tmp_path)
    chains, sender = _templates(tmp_path), "paused-a-c0"
    extra = ({"review_slot_id": "slot", "review_skill": "review"} if state == "review_dispatched"
             else BOUND if "bound" in state and state != "unbound_retired" or state == "retirement_unreadable" else {})
    chains["sent"] = [{**row, **extra} for row in chains["dispatched"]]
    if state != "none":
        _seed(tmp_path, chains, [(state if state in chains else "sent", 2, "paused-a", sender)])
    if state in {"bound_retired", "bound_retired_by_another_attempt", "retirement_unreadable"}:
        retire_model_consumers(tmp_path, sender, {"consumer-1": 1 if "another" in state else 2})
    if state == "unbound_retired":  # one of the two, by its exact attempt
        put_handoffs(tmp_path, sender, "retired_model_consumers", {f"{UNBOUND_KEY}att-sent-000001": {
            "receiver": "unbound", "attempt_id": "att-sent-000001", "retired_at": "2026-12-24T00:00:00+00:00"}})
    if state == "retirement_unreadable":
        with open_store(tmp_path, write=True) as txn:
            txn.conn.execute("UPDATE task_handoffs SET facts='{' WHERE task_id=?", (sender,))
    plural, single, plural_tails, single_tails = _answers(tmp_path)
    assert plural == single and plural_tails == single_tails
    assert plural["paused-a"] == _admission(tmp_path, monkeypatch, "paused-a")
    named = [row["attempt_id"] for row in plural["paused-a"]]
    assert named == {"none": [], "reserved": [], "abandoned": [], "settled": [], "bound_retired": [],
                     "unbound_retired": ["att-sent-000002"]}.get(
        state, [f"att-{state if state in chains else 'sent'}-00000{n}" for n in (1, 2)])
    assert plural["paused-b"] == plural["paused-c"] == []


def test_a_sender_filed_under_another_tree_is_retired_for_the_display_and_still_holds_continue(tmp_path, monkeypatch):
    """No writer files a send and its sender under two trees; an old row may. The display believes the retirement
    it finds under the send's own key; an admission finds no such member and keeps holding."""
    from ouroboros.model_wait import retire_model_consumers

    _trees(tmp_path)
    chains = _templates(tmp_path)
    chains["sent"] = [{**row, **BOUND} for row in chains["dispatched"]]
    _seed(tmp_path, chains, [("sent", 1, "paused-a", "paused-b-c0")])
    retire_model_consumers(tmp_path, "paused-b-c0", {"consumer-1": 2})
    plural, single, *_tails = _answers(tmp_path)
    assert plural["paused-a"] == single["paused-a"] == []
    assert [row["kind"] for row in _admission(tmp_path, monkeypatch, "paused-a")] == ["model_handoff"]


def test_a_retired_send_of_a_damaged_member_is_answered_for_the_display_and_still_holds_continue(tmp_path, monkeypatch):
    """The display reads the retirement row alone; an admission cannot read the member it belongs to, and waits."""
    from ouroboros.model_wait import retire_model_consumers
    from ouroboros.store import open_store

    _trees(tmp_path)
    chains = _templates(tmp_path)
    chains["sent"] = [{**row, **BOUND} for row in chains["dispatched"]]
    _seed(tmp_path, chains, [("sent", 1, "paused-a", "paused-a-c0")])
    retire_model_consumers(tmp_path, "paused-a-c0", {"consumer-1": 2})
    with open_store(tmp_path, write=True) as txn:
        txn.conn.execute("UPDATE task_bodies SET body='{' WHERE task_id='paused-a-c0'")
    plural, single, *_tails = _answers(tmp_path)
    assert plural["paused-a"] == single["paused-a"] == []
    assert [row["kind"] for row in _admission(tmp_path, monkeypatch, "paused-a")] == ["model_handoff"]


def _sent_trees(root, count):
    """``count`` trees whose member sent two requests: one receiver retired, one still held."""
    from ouroboros.model_wait import retire_model_consumers
    from ouroboros.task_results import write_task_result

    chains, trees = _templates(root), [f"tree-{n:02d}" for n in range(count)]
    for tree in trees:
        write_task_result(root, tree, "running", root_task_id=tree)
        write_task_result(root, f"{tree}-c0", "completed", parent_task_id=tree, root_task_id=tree,
                          delegation_role="subagent", result="member")
        for name in ("held", "gone"):
            chains[f"{tree}-{name}"] = [{**row, **BOUND, "local_answer_consumer_id": f"{tree}-{name}"}
                                        for row in chains["dispatched"]]
        retire_model_consumers(root, f"{tree}-c0", {f"{tree}-gone": 2})
    _seed(root, chains, [(f"{tree}-{name}", 1, tree, f"{tree}-c0") for tree in trees for name in ("held", "gone")])
    return trees


def test_every_paused_trees_sends_cost_the_statements_of_one(tmp_path):
    """No member is read and no tree is asked alone (each such tree cost its own whole census)."""
    from ouroboros.store_connections import close_connections_under
    from supervisor import tree_census

    def measured(name, count):
        root = tmp_path / name
        root.mkdir()
        trees = _sent_trees(root, count)
        close_connections_under(root)  # the meter counts the connections opened under it
        with CostMeter(root) as meter:
            answers = tagged(name, lambda: tree_census.trees_model_handoffs(root, trees))
            seen = meter.snapshot(name)
        assert {tree: [row["kind"] for row in rows] for tree, rows in answers.items()} == {
            tree: ["model_handoff"] for tree in trees}
        assert {row["attempt_id"].rsplit("-", 2)[1] for rows in answers.values() for row in rows} == {"held"}
        # A connection sets its wait again when the milliseconds left have changed: that PRAGMA is time, not work.
        asked = sum(count for sql, count in seen["statements"].items() if not sql.startswith("PRAGMA"))
        return {"asked": asked, **{key: seen["counts"].get(key, 0) for key in ("begins", "rows_crossed", "task_body_reads")}}

    one, many = measured("one", 1), measured("many", 13)
    assert one == many and one["begins"] == 2 and one["task_body_reads"] == 0, (one, many)


def test_the_sends_retirements_are_read_by_their_key(tmp_path, monkeypatch):
    from ouroboros import store_capture
    from ouroboros.store import open_store
    from supervisor import tree_census

    trees, statements, real = _sent_trees(tmp_path, 2), [], store_capture.capture
    again = [{**row, **BOUND, "local_answer_consumer_id": "tree-00-gone"} for row in _templates(tmp_path)["dispatched"]]
    _seed(tmp_path, {"again": again}, [("again", 2, "tree-00", "tree-00-c0")])  # three sends one receiver was to take
    monkeypatch.setattr(store_capture, "capture", lambda conn, sql, params, *a, **k: statements.append((sql, params))
                        or real(conn, sql, params, *a, **k))
    tree_census.trees_model_handoffs(tmp_path, trees)
    (sql, params), = [row for row in statements if "task_handoffs" in row[0]]
    assert sorted(json.loads(params[0])) == [[f"{tree}-c0", f"{tree}-{name}"] for tree in trees for name in ("gone", "held")]
    with open_store(tmp_path, write=False) as txn:
        plan = [str(row[-1]) for row in txn.conn.execute(f"EXPLAIN QUERY PLAN {sql}", params)]
    assert any("SEARCH" in step and "(task_id=? AND op_id=?)" in step for step in plan), plan
    assert not any(step.startswith(("SCAN h", "SCAN task_handoffs")) for step in plan), plan


@pytest.mark.parametrize("shape", ["inactive_only", "inactive_plus_dispatched"])
def test_a_broken_census_hides_no_send_from_the_owner_and_still_holds_admission(tmp_path, monkeypatch, shape):
    from ouroboros import owner_pause

    _trees(tmp_path)
    chains = _templates(tmp_path)
    plan = [("abandoned", 3, "paused-a", "paused-a-c0"), ("reserved", 2, "paused-a", "paused-a-c0")]
    if shape == "inactive_plus_dispatched":
        plan.append(("dispatched", 1, "paused-a", "paused-a-c0"))
    _seed(tmp_path, chains, plan)

    def broken(*_args, **_kwargs):
        raise ValueError("tree_membership_unreadable")

    monkeypatch.setattr(owner_pause, "tree_member_results", broken)
    plural, single, plural_tails, single_tails = _answers(tmp_path)
    assert plural == single and plural_tails == single_tails
    assert [row["kind"] for row in plural["paused-a"]] == ([] if shape == "inactive_only" else ["model_handoff"])
    from supervisor import tree_census
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _state, _workers = _install_queue(tmp_path, monkeypatch)
    assert "tree_census_unreadable" in {
        row["kind"] for row in tree_census.conflicting_writers(queue, "paused-a", drive_root=tmp_path)}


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


def chains_states():
    return {"dispatched", "unresolved", "reserved", "abandoned"}


def _attempt_reads(monkeypatch):
    from ouroboros import usage_store

    reads, real = [], usage_store.capture
    monkeypatch.setattr(usage_store, "capture", lambda conn, sql, *a, **k: (
        reads.append(sql) if "FROM attempts" in sql else None) or real(conn, sql, *a, **k))
    return reads


@pytest.mark.parametrize("state", ["dispatched", "unresolved", "reserved", "abandoned", "unreadable", "shared_read_fails"])
def test_a_roster_reads_its_trees_unanswered_sends_once_and_says_what_each_tree_alone_says(tmp_path, monkeypatch, state):
    """Three listed roots that wait and two ended roots whose helpers still run: the roster makes ONE attempt read
    for its listed roots and one for its unlisted live work (each tree's own active-row read made three and two),
    and every row says exactly what the tree's own read says, an unreadable
    store included. When only the shared read fails, every tree reads its own and no tail is lost."""
    from ouroboros import owner_pause, peer_roster, usage_store
    from ouroboros.task_results import write_task_result
    from ouroboros.utils import utc_now_iso
    from supervisor import tree_census
    from tests._shared import write_queue_document

    _trees(tmp_path)
    ended = ("ended-a", "ended-b")
    for rid in ended:
        write_task_result(tmp_path, rid, "failed", title=rid)
        write_task_result(tmp_path, f"{rid}-c0", "completed", parent_task_id=rid, root_task_id=rid,
                          delegation_role="subagent", result="member")
    seeded = state if state in chains_states() else "dispatched"
    _seed(tmp_path, _templates(tmp_path), [(seeded, 2, rid, f"{rid}-c0") for rid in (*ROOTS[:2], ended[0])])
    write_queue_document(tmp_path / "state" / "queue_snapshot.json", {
        "ts": utc_now_iso(),
        "running": [{"id": f"{rid}-h", "task": {"id": f"{rid}-h", "parent_task_id": rid, "root_task_id": rid}}
                    for rid in ended],
        "pending": [{"id": rid, "attempt": 1, "task": {"id": rid, "title": rid, "_attempt": 1,
                                                       "_budget_pause": {"exact_continuation": True}}}
                    for rid in ROOTS]})
    if state == "unreadable":
        def unreadable(*_args, **_kwargs):
            raise usage_store.UsageAccountingError("usage store unreadable")

        monkeypatch.setattr(usage_store, "read", unreadable)
    asked, shared = [], owner_pause.trees_model_requests

    def recording(drive, named):
        asked.append(sorted(named))
        if state == "shared_read_fails":
            raise usage_store.UsageAccountingError("the shared read alone fails")
        return shared(drive, named)

    monkeypatch.setattr(owner_pause, "trees_model_requests", recording)
    reads = _attempt_reads(monkeypatch)

    def drawn():
        tree_census._MEMO.clear()
        del reads[:]
        roots = peer_roster.independent_roots(tmp_path)["roots"]
        listed = len(reads)
        other = peer_roster.unlisted_live_work(tmp_path, {row["task_id"] for row in roots})
        return roots, other, (listed, len(reads) - listed)

    roots, other, together = drawn()
    assert sorted(row["task_id"] for row in roots if row.get("waiting")) == sorted(ROOTS)
    assert [row["work_id"] for row in other] == list(ended)
    assert asked == [sorted(ROOTS), sorted(ended)]  # each list's shared read names the trees that list draws, no other
    monkeypatch.setattr(peer_roster, "_handoff_reader", lambda root, named: None)  # every tree reads its own
    alone_roots, alone_other, alone = drawn()
    assert (roots, other) == (alone_roots, alone_other)
    if state != "unreadable":
        assert (together, alone) == (((3, 2) if state == "shared_read_fails" else (1, 1)), (3, 2))
    # The read is not idle: a tree with an unanswered send names it, a tree without one does not.
    sent = state in {"dispatched", "unresolved", "shared_read_fails"}
    tails = {row["task_id"]: row.get("tails") or [] for row in roots}
    assert bool(tails["paused-a"]) is sent and bool(tails["paused-b"]) is sent and not tails["paused-c"]
    assert (len(other[0]["tails"]) > len(other[1]["tails"])) is sent


def test_a_roster_whose_trees_draw_no_tails_reads_no_attempts(tmp_path, monkeypatch):
    """The one read is made when the first tree asks: running roots that wait for nothing draw no tails, and the
    roster reads no attempt at all, whatever is open in the store."""
    from ouroboros import peer_roster
    from ouroboros.utils import utc_now_iso
    from tests._shared import write_queue_document

    _trees(tmp_path)
    _seed(tmp_path, _templates(tmp_path), [("dispatched", 1, rid, f"{rid}-c0") for rid in ROOTS])
    write_queue_document(tmp_path / "state" / "queue_snapshot.json", {"ts": utc_now_iso(), "pending": [], "running": [
        {"id": rid, "attempt": 1, "task": {"id": rid, "chat_id": 1}} for rid in ROOTS]})
    reads = _attempt_reads(monkeypatch)
    roots = peer_roster.independent_roots(tmp_path)["roots"]
    assert len(roots) == len(ROOTS) and not any(row.get("waiting") or row.get("tails") for row in roots)
    assert reads == []
