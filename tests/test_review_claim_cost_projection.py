"""Claim diagnostic money and recovered seat provenance, through current custody and real consumers."""
from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from ouroboros import delegate_custody as custody, delegate_custody_current as current
from ouroboros import delegate_engine_claims as claims, review_operation, review_session_custody, store
from ouroboros import usage_accounting as usage
from ouroboros.cost_projection import cost_display
from ouroboros.delegate_invocation import CLAIM, HANDOFF_UNSENT, MODE, RECEIPT
from ouroboros.gateways import claudexor_start_claims as wire
from ouroboros.review_price import skill_result_usage, skill_review_progress
from ouroboros.review_execution import ReviewRouteUnavailable
from ouroboros.review_records import ReviewSlot
from ouroboros.review_session_usage import incomplete_review_cash, review_cost_facts
from ouroboros.task_results import write_task_result
from supervisor.state import reconstruct_task_cost
from tests._claim_engine_shared import ClaimEngine


STAMP = "2026-12-13T12:01:01Z"


def _billing_trees(root, *trees):
    # A child START requires a recorded root; the start API does not invent its payer.
    for tree in trees:
        write_task_result(root, tree, "running", root_task_id=tree)


def _requested(root, token, *, task="buyer", tree="tree", wave="", reserve=False, claimed=True, **extra):
    submitted = (extra.get("processing") or {}).get("submitted")
    assert custody.record_start_requested(
        root, task_id=task, root_task_id=tree, invocation_id=token, idempotency_key=token,
        request={"prompt": "Review the candidate", "access": "readonly", "mode": "ask",
                 **({"processingPreference": submitted} if submitted else {})},
        route="test", handshake_store_id="store", review_skill="weather" if wave else "", review_wave_id=wave,
        **({MODE: True} if claimed else {}), **({"handoff": HANDOFF_UNSENT} if reserve else {}), **extra)


def _close(root, token, status=None, *, task="buyer", claimed=True):
    ref = {"invocation_id": token, "task_id": task}
    if status is None:
        assert custody.emit(root, custody.START_UNSENT, {**ref, "definite": True})
        return
    turn = status == "turn_sealed"
    claim = {"claim_id": "sc-" + "1" * 32, "store_id": "store", "operation": wire.TURN if turn else wire.RUN,
             "thread_id": "thread" if turn else None, "request_digest": "sha256:" + "1" * 64}
    if claimed:
        assert custody.emit(root, custody.ENGINE_CLAIM, {**ref, CLAIM: claim})
    receipt = {**claim, "status": status, "decided_at": STAMP,
               **({"turn_id": "retained-turn", "sealed_at": STAMP} if turn else {})}
    assert custody.emit(root, custody.START_FAILED, {**ref, "definite": True, RECEIPT: receipt})


@pytest.mark.parametrize("status", ["refused", "turn_sealed"])
def test_closed_claim_reader_retains_diagnostic_gap_without_an_open_start(tmp_path, monkeypatch, status):
    from ouroboros import delegate_pending

    _billing_trees(tmp_path, "tree")
    _requested(tmp_path, "ordinary")
    _requested(tmp_path, "other-tree", task="other", tree="other")
    _requested(tmp_path, "empty", task="empty")
    _close(tmp_path, "ordinary", status)
    _close(tmp_path, "other-tree", status, task="other")
    _close(tmp_path, "empty", task="empty")
    assert not custody.pending_invocations(tmp_path)
    assert usage.read_usage_records(tmp_path) == []
    monkeypatch.setattr(delegate_pending, "request_body", lambda *_a, **_k: pytest.fail("cost display hydrated a request"))
    for _ in range(2):  # true cold read of the same facts after rebuilding the current projection from custody history
        own = reconstruct_task_cost("buyer", fields=True, drive_root=tmp_path)
        assert own["cost_custody"]["closed_unpriced_invocation_ids"] == ["ordinary"]
        assert not own["cost_custody"]["pending_invocation_ids"]
        assert own["cost_final"] is False and own["accounted_upper_bound_usd"] is None
        assert own["cost_presentation"]["accounting_open"] is False
        assert cost_display(own) == "unknown (cost of a closed delegated start)"
        tree = usage.usage_breakdown(tmp_path, root_task_id="tree", include_custody=True)
        assert tree["cost_custody"]["closed_unpriced_invocation_ids"] == ["ordinary"] and not tree["cost_final"]
        assert not tree["by_task"]["buyer"]["cost_final"]
        empty = reconstruct_task_cost("empty", fields=True, drive_root=tmp_path)
        assert not empty["cost_presentation"]["has_unpriced"]
        assert "closed_unpriced_invocation_ids" not in empty["cost_custody"]
        current.rebuild(tmp_path, replace=True)


@pytest.mark.parametrize("wave", ["", "wave"], ids=["a helper's", "a review seat's"])
def test_a_closed_claim_leaves_its_tree_receipt_without_a_total(tmp_path, monkeypatch, wave):
    """The tree closes and what is priced stays known. A start closed as never sent has no cost to look for."""
    from ouroboros import store_hot_facts
    from ouroboros.swarm_receipt import publish

    def cost(state):
        receipt = publish(tmp_path, "tree")
        assert receipt["state"] == state and receipt["coverage"]["usage"] == "complete"
        assert len(receipt["cost"]["attempts"]) == 1 and receipt["cost"]["unknown_attempts"] == 0
        return [receipt["cost"][name] for name in ("known_final_usd", "unpriced_starts", "total_usd")]

    write_task_result(tmp_path, "tree", "completed")
    usage.record_subscription_session("paid", drive_root=tmp_path, route="codex", task_id="tree", root_task_id="tree", spend_usd=1.25)
    _requested(tmp_path, "unsent", task="tree", wave=wave, reserve=True)
    _close(tmp_path, "unsent", task="tree")
    assert cost("closed") == [1.25, 0, 1.25]
    _requested(tmp_path, "refusal", task="tree", wave=wave)
    cost("provisional")
    _close(tmp_path, "refusal", "refused", task="tree")
    assert cost("closed") == [1.25, 1, None]
    monkeypatch.setattr(store_hot_facts, "CLAIM_COST_VERSION", store.SCHEMA_VERSION + 1)  # an older store cannot tell
    assert cost("closed") == [1.25, None, None]


@pytest.mark.parametrize("opening", ["fresh", "upgrade"])
def test_claim_cost_indexes_cover_existing_rows_and_seek_from_cost_readers(tmp_path, monkeypatch, opening):
    from ouroboros.gateway.cost_breakdown import _task_cost_breakdown_view
    from ouroboros.store_import import ensure_current_store

    indexes = {"claim_cost_by_task", "claim_cost_by_tree"}

    def claim_indexes(txn):
        return {row["name"]: row["partial"] for row in txn.conn.execute("PRAGMA index_list(obligations)")
                if row["name"] in indexes}

    with monkeypatch.context() as patch:
        if opening == "upgrade":
            # The v17 DDL at 2102adad differs only by these two trailing statements.
            # Keep its writer ceiling through seeding: a current writer would upgrade on first touch.
            patch.setattr(store, "_SCHEMA", "\n".join(line for line in store._SCHEMA.splitlines()
                if not line.startswith("CREATE INDEX IF NOT EXISTS claim_cost_by_")))
            patch.setattr(store, "SCHEMA_VERSION", 17)
        ensure_current_store(tmp_path, with_children=False)

        _billing_trees(tmp_path, "tree", "other-tree")
        for token, task, tree, wave, status in (
            ("refusal", "buyer", "tree", "wave", "refused"),
            ("seal", "buyer", "tree", "other-wave", "turn_sealed"),
            ("sibling", "child", "tree", "wave", "turn_sealed"),
            ("foreign", "other", "other-tree", "wave", "refused"),
            ("unsent", "buyer", "tree", "wave", None),
        ):
            _requested(tmp_path, token, task=task, tree=tree, wave=wave, reserve=status is None)
            _close(tmp_path, token, status, task=task)
        with store.open_store(tmp_path, write=True) as txn:
            txn.conn.execute("INSERT INTO obligations(set_name,id,facts) VALUES ('custody_refused','legacy-bad','{')")

    if opening == "upgrade":
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.meta("schema_version") == 17 and not claim_indexes(txn)
            identity = store.file_identity(store.store_path(tmp_path))
            before = [tuple(row) for row in txn.conn.execute("SELECT id,facts FROM obligations "
                "WHERE set_name='custody_refused' ORDER BY id")]
        old = reconstruct_task_cost("buyer", fields=True, drive_root=tmp_path)
        assert old["cost_custody"]["status"] == "unavailable" and not old["cost_final"]
        with store.open_store(tmp_path, write=False) as txn:
            assert txn.meta("schema_version") == 17 and not claim_indexes(txn)
        ensure_current_store(tmp_path, with_children=False)  # the ordinary boot upgrade, in place
        assert store.file_identity(store.store_path(tmp_path)) == identity
        with store.open_store(tmp_path, write=False) as txn:
            assert [tuple(row) for row in txn.conn.execute("SELECT id,facts FROM obligations "
                "WHERE set_name='custody_refused' ORDER BY id")] == before

    with store.open_store(tmp_path, write=True) as txn:
        assert txn.meta("schema_version") == store.SCHEMA_VERSION >= 18
        assert claim_indexes(txn) == dict.fromkeys(indexes, 1)
        txn.conn.execute("ANALYZE obligations")
        sizes = {row[0]: int(row[1].split()[0]) for row in txn.conn.execute(
            "SELECT idx,stat FROM sqlite_stat1 WHERE tbl='obligations'") if row[0] in indexes}
        assert sizes == dict.fromkeys(indexes, 4)  # neither proven unsent nor invalid legacy JSON enters the indexes

    statements = []
    real_connection = store.connection

    @contextmanager
    def trace(*args, **kwargs):
        with real_connection(*args, **kwargs) as conn:
            conn.set_trace_callback(statements.append)
            try:
                yield conn
            finally:
                conn.set_trace_callback(None)

    for axis, keys, read in (
        ("task", 1, lambda: reconstruct_task_cost("buyer", fields=True, drive_root=tmp_path)),
        ("tree", 1, lambda: _task_cost_breakdown_view(tmp_path, {"task_id": "tree"})),
        ("task", 2, lambda: skill_review_progress(tmp_path, "weather", "wave", final=True, task_id="buyer")),
    ):
        statements.clear()
        with monkeypatch.context() as patch:
            patch.setattr(store, "connection", trace)
            view = read()
        # The tree's separate pending lookup names both custody sets in its partial-index predicate.
        # Select by the tested read's receipt predicate, not the index name we expect EXPLAIN to prove.
        selected = [sql for sql in statements if sql.lstrip().upper().startswith("SELECT")
                    and "custody_refused" in sql and "$.failure.engine_claim_receipt.status" in sql]
        assert len(selected) == 1, (axis, keys, selected)
        with store.open_store(tmp_path, write=False) as txn:
            plan = [row[3] for row in txn.conn.execute("EXPLAIN QUERY PLAN " + selected[0])]
        assert (len(plan) == 1 and plan[0].startswith("SEARCH ") and f"claim_cost_by_{axis}" in plan[0]
                and plan[0].count("=?") == keys), plan
        if keys == 2:
            assert view and view["total_usd"] is None
        else:
            expected = ["refusal", "seal"] if axis == "task" else ["refusal", "seal", "sibling"]
            assert view["cost_custody"]["closed_unpriced_invocation_ids"] == expected
            assert not view["cost_final"] and view["accounted_upper_bound_usd"] is None


def test_wave_price_keeps_closed_diagnostic_gap_beside_priced_evidence(tmp_path):
    from ouroboros.delegate_supervision import coordination_live_context

    _billing_trees(tmp_path, "tree", "empty-tree")
    _requested(tmp_path, "closed", wave="wave")
    _close(tmp_path, "closed", "refused")
    assert skill_review_progress(tmp_path, "weather", "wave", final=True, task_id="buyer")["total_usd"] is None
    assert not skill_review_progress(tmp_path, "weather", "other-wave", final=True, task_id="buyer")

    for run, wave in (("paid", "wave"), ("independent", "other-wave")):
        entry = custody.RunCustody(run_id=run, task_id="buyer", root_task_id="tree", review_skill="weather", review_wave_id=wave)
        assert custody.record_started(tmp_path, entry)
        usage.record_subscription_session(run, drive_root=tmp_path, route="test", task_id="buyer",
                                          root_task_id="tree", spend_usd=0.25,
                                          review_skill="weather", review_wave_id=wave)
        assert custody.emit(tmp_path, custody.SETTLED, {"run_id": run, "task_id": "buyer", "state": "succeeded"})
    amount = skill_review_progress(tmp_path, "weather", "wave", final=True, task_id="buyer")
    assert amount["total_usd"] is None and amount["priced_usd"] == .25
    assert skill_review_progress(tmp_path, "weather", "other-wave", final=True, task_id="buyer")["total_usd"] == .25
    own = reconstruct_task_cost("buyer", fields=True, drive_root=tmp_path)
    assert cost_display(own) == "Tracked: $0.50 (total unknown)"
    # The nanny reads the same settled subtotal and its coverage, never a price for the refusal.
    nanny = SimpleNamespace(task_id="buyer", root_task_id="tree", drive_root=tmp_path, budget_drive_root=str(tmp_path))
    spend = coordination_live_context(nanny)["settled_spend"]
    assert (spend["state"], spend["settled_usd"], spend["cost_final"]) == ("partial", .50, False)
    assert spend["unknown_unmetered"] == 0  # no invented ledger attempt
    nanny.root_task_id = nanny.task_id = "empty-tree"
    spend = coordination_live_context(nanny)["settled_spend"]
    assert (spend["state"], spend["settled_usd"], spend["cost_final"]) == ("known", 0.0, True)

    # A read without its original payer must not promote a stored $0 or fabricate a complete wave.
    result = {"task_id": "buyer", "record_id": "wave", "review_wave_id": "wave", "state": "settled",
              "verdict": {"aggregate": "NOT_DISPATCHED"}, "panel": {"assigned": ["slot"]},
              "rows": [{"seat_id": "slot", "operation_state": "not_dispatched", "failure_details": {
                  "claim_resolution": {"status": "refused", "cost_kind": "unknown"}}}],
              "wave_cost": {"usd": 0.0, "unknown": False}}
    assert skill_result_usage(tmp_path / "unpriced-copy", "weather", result) == {"total_usd": None}


@pytest.mark.parametrize("status,operation", [("turn_sealed", "settled"), (None, "not_dispatched")])
def test_cold_seat_and_attempt_repair_agree_on_exact_claim_closure(tmp_path, status, operation):
    from ouroboros.review_session_usage import pending_custody_facts
    from ouroboros.tools.review_change_custody import custody_closed_seats

    _billing_trees(tmp_path, "tree")
    tier = {"requested": "standard", "submitted": "standard"}
    _requested(tmp_path, "seat", source="review_substrate", surface="multi_model_review",
               slot_id="slot", operation_id="seat-op", processing=tier)
    _close(tmp_path, "seat", status)
    record = {**custody.invocation_record(tmp_path, "seat"), "invocation_id": "seat"}
    row = {"operation_id": "seat-op", "slot_id": "slot", "pending_invocation_id": "seat",
           "operation_state": "in_flight", "status": "not_dispatched", "usage": {"cost": 0.0} if status else {}}
    row["usage"].update(pending_custody_facts({"pending_invocation_id": "seat", "processing": tier}))
    row["usage"]["review_source_delivery"]["prompt_cache_ttl"] = "1h"
    if not status:
        row["usage"]["engine_claim"] = "unknown"
        row["failure_details"] = {"engine_claim": "unknown", "provider": "fixture"}
    actor, disposition = review_session_custody.pending_claim_observation(
        tmp_path, None, ReviewSlot(slot_id="slot", model="test"), row, "seat-op", record,
        decide=False, usage_ctx=None)
    assert actor.operation_state == operation
    assert actor.status == ("error" if status else "not_dispatched")
    assert not actor.late_result_pending and not actor.usage.get("pending_invocation_id")
    attempt = SimpleNamespace(task_id="buyer", triad_raw_results=[row], scope_raw_result={})
    [repaired] = custody_closed_seats(tmp_path, attempt, {})
    assert repaired["operation_state"] == operation and repaired["status"] == actor.status
    assert repaired["cost_usd"] == repaired["usage"]["cost"] == actor.usage["cost"]
    assert repaired["usage"]["cost_final"] is actor.usage["cost_final"]
    for evidence in (repaired["usage"], actor.usage):
        assert evidence["review_source_delivery"] == {"prompt_cache_ttl": "1h", **({"processing": tier} if status else {})}
    assert row["usage"]["review_source_delivery"]["processing"] == tier
    if status:
        assert disposition == review_operation.COLLECTED
        assert actor.usage["cost"] is None and actor.usage["cost_final"] is False
        assert repaired["failure_details"]["claim_resolution"]["turn_id"] == "retained-turn"
    else:
        assert disposition == review_operation.NEVER_DISPATCHED
        assert "claim_resolution" not in actor.usage
        assert repaired["failure_details"] == {"engine_claim": "unsent", "provider": "fixture"}
        assert repaired["usage"]["engine_claim"] == actor.failure_details["engine_claim"] == "unsent"
        assert row["failure_details"]["engine_claim"] == "unknown"
        result = {"state": "settled", "verdict": {"aggregate": "NOT_DISPATCHED"},
                  "panel": {"assigned": ["slot"]}, "rows": [{**repaired, "seat_id": "slot"}]}
        assert skill_result_usage(tmp_path, "weather", result) == {"rounds": 0, "total_tokens": 0, "total_usd": 0.0}


def test_plan_prices_a_confirmed_non_send_only_with_its_zero_receipt():
    from ouroboros.review_records import ReviewRouteKind
    from ouroboros.review_session_usage import plan_seat_cash
    from ouroboros.tools.plan_ask import _actor_row, reply_facts_from_row

    slot = ReviewSlot("seat", "test", route=ReviewRouteKind.AGENT_SESSION)

    def price(facts):
        return plan_seat_cash(facts, route=slot.route.value, model=slot.model)

    refused = {"status": "refused", "cost_kind": "unknown"}
    for resolution, amount, kind in [(refused, None, "unknown"), (None, 0.0, "measured")]:
        actor = review_session_custody.claim_closure_actor(
            slot, "review_continue_1", {}, "closed", resolution, code="closed")
        facts = reply_facts_from_row(_actor_row(actor, slot))
        assert (facts["cost"], facts["cost_kind"]) == (amount, kind)
        assert price(facts) == {"cost_usd": amount, "cost_kind": kind}

    # An initial refusal recovered from the intention ledger carries the amount without the kind.
    local = {"operation_state": "not_dispatched"}
    assert price(local)["cost_usd"] is None
    assert price({**local, "cost": 0.0, "cost_incomplete": True}) == {"cost_usd": None, "cost_kind": "unknown"}
    assert price({**local, "cost": 0.0}) == {"cost_usd": 0.0, "cost_kind": "measured"}
    assert price({"operation_state": "settled", "delegated_run_id": "run", "cost": 0.0})["cost_kind"] == "subscription"


@pytest.mark.parametrize("ended", [False, True], ids=["window-ended", "holder-ended"])
def test_uncarried_continuation_keeps_the_paid_total_without_a_second_charge(tmp_path, ended):
    from ouroboros import review_continuation as continuation, review_ledger as ledger, review_pause
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.review_state import CommitAttemptRecord, update_state

    first = {"slot_id": "seat", "operation_id": "old", "operation_state": "settled", "status": "error",
             "route": "agent_session", "cost_usd": .25, "delegated_run_id": "run"}
    [seat] = ledger.build_rows({"triad_raw": [first], "slot_executions": {
        "seat": {"effective": {"route": "agent_session:test"}, "cost_kind": "measured", "cost_usd": .25}}})
    decision = {"operation_id": "next", "supersedes": "old", "invocation_id": "start", "surface": "multi_model_review"}
    continuation._reopen(seat, decision)
    record = ledger.write_record(tmp_path, ledger.ReviewLedgerRecord(
        "wave", task_id="buyer", rows=[seat], panel={"pool": ["seat"]}, state="pending",
        verdict={"aggregate": "NOT_PERFORMED"}))
    if ended:
        attempt = CommitAttemptRecord(STAMP, "candidate", "reviewing", task_id="buyer", attempt=1,
                                      triad_raw_results=[first])
        update_state(tmp_path, lambda state: state.record_attempt(attempt))
        seats = []
        review_pause._settle_left_record({"record_id": "wave", "task_id": "buyer", "drive_root": tmp_path},
                                         seats, final=True, attempt=attempt, prior=record)
        assert seats[0]["cost_usd"] == 0.0
    else:
        continuation._settle_unsent(tmp_path, record, {"seat": (decision, continuation.WINDOW_SPENT)})
    saved = ledger.load_record(tmp_path, "wave")
    [seat] = saved["rows"]
    assert seat["operation_state"] == "not_dispatched" and seat["prior_operations"][0]["usd"] == .25
    assert saved["cost"] == {"usd": .25, "unknown": False}
    panel = ledger_record_panel(saved)
    assert panel["actors"][0]["cost"] == {"kind": "usd", "usd": 0.0}
    assert panel["cost"] == {"usd": .25, "seats": {"usd": 1, "unknown": 0, "subscription": 0}}


@pytest.mark.parametrize("sent", [True, False], ids=["remote-refusal", "local-write-timeout"])
def test_repair_prices_only_a_proven_local_failure_of_a_plain_start(tmp_path, sent):
    from ouroboros.review_records import ReviewRequest, ReviewRouteKind, reported_review_cost
    from ouroboros.review_session_usage import START_UNBOUND, claim_exception_usage
    from ouroboros.tools.review_change_custody import custody_closed_seats

    _billing_trees(tmp_path, "tree")
    binding = dict(surface="multi_model_review", slot_id="slot", operation_id="seat-op")
    _requested(tmp_path, "seat", claimed=False, source="review_substrate", **binding)
    failure = ({"reason": "run_deadline_passed", "start_sent": True} if sent else
               {"reason": "daemon_unreachable", "unsent_proof": {"transport": "WriteTimeout"}})
    assert custody.emit(tmp_path, custody.START_FAILED, {
        **binding, **failure, "task_id": "buyer", "invocation_id": "seat", "definite": True})
    row = {**binding, "operation_state": "in_flight", "pending_invocation_id": "seat",
           "cost_usd": None, "usage": {"cost": None, "cost_final": False}}
    attempt = SimpleNamespace(task_id="buyer", triad_raw_results=[row], scope_raw_result={})
    [seat] = custody_closed_seats(tmp_path, attempt, {})
    assert "engine_claim" not in seat["usage"] and "engine_claim" not in seat.get("failure_details", {})
    assert "claim_resolution" not in seat["custody_closure"]
    assert seat["cost_usd"] == reported_review_cost(seat["usage"]) == (None if sent else 0.0)
    assert seat["usage"]["cost_final"] is not sent
    with pytest.raises(ReviewRouteUnavailable) as cold:
        review_session_custody.recover_review_start(custody, tmp_path, "seat", "buyer", **binding)
    assert claim_exception_usage(cold.value) == seat["usage"]
    assert incomplete_review_cash(seat["usage"]) is sent
    if sent:
        assert seat["operation_state"] == "settled" and seat["failure_code"] == failure["reason"]
        assert seat["cost_kind"] == "unknown"
    else:
        assert seat["operation_state"] == "not_dispatched" and seat["cost_kind"] == "measured"

    # After the sender exits, both readers must replace even a provisional zero with the start's own facts.
    request = ReviewRequest(surface=binding["surface"], task_id="buyer", goal="Review the candidate",
                            reconciliation_identity={"root_task_id": "tree"})
    slot = ReviewSlot("slot", "test", route=ReviewRouteKind.AGENT_SESSION)
    pending = {**row, "usage": {"pending_invocation_id": "seat", "custody_state": START_UNBOUND,
                                "cost": 0.0 if sent else None, "cost_final": sent}}
    observed, fact = review_operation._observe_delegated_review(tmp_path, request, slot, pending, "seat-op")
    bound, lookup = review_session_custody.lookup_recorded_continuation_start(
        tmp_path, request, slot, pending, "seat", attach_only=True)
    assert not bound and fact == (review_operation.COLLECTED if sent else review_operation.NEVER_DISPATCHED)
    for actor in (observed, lookup):
        assert (actor.status, actor.operation_state, actor.failure_code) == (
            seat["status"], seat["operation_state"], seat["failure_code"])
        assert actor.usage == seat["usage"] and not actor.late_result_pending
        assert "engine_claim" not in actor.failure_details


@pytest.mark.parametrize("sealed", [True, False], ids=["sealed_later", "never_read"])
def test_an_unclaimed_starts_end_says_only_what_it_proves(tmp_path, sealed):
    """Sealed after its plain create, a start is closed at an unknown price and not called unrun; one whose request the
    engine never read cost nothing. The seat's cold reader and the attempt's repair agree."""
    from ouroboros.tools.review_change_custody import custody_closed_seats

    _billing_trees(tmp_path, "tree")
    _requested(tmp_path, "seat", claimed=False, source="review_substrate", surface="multi_model_review",
               slot_id="slot", operation_id="seat-op")
    if sealed:
        _close(tmp_path, "seat", "refused", claimed=False)
    else:
        assert custody.emit(tmp_path, custody.START_FAILED, {"invocation_id": "seat", "task_id": "buyer", "definite": True,
                                                             "reason": "engine_request_too_large", "status_code": 413})
    record = {**custody.invocation_record(tmp_path, "seat"), "invocation_id": "seat"}
    row = {"operation_id": "seat-op", "slot_id": "slot", "pending_invocation_id": "seat",
           "operation_state": "in_flight", "status": "error", "usage": {"cost": 0.0}}
    seen = review_session_custody.pending_claim_observation(
        tmp_path, None, ReviewSlot(slot_id="slot", model="test"), row, "seat-op", record, decide=False, usage_ctx=None)
    # A rejoin that would send, and one that only looks, are told the same.
    with pytest.raises(ReviewRouteUnavailable) as told:
        review_session_custody.recover_review_start(custody, tmp_path, "seat", "buyer", "multi_model_review",
                                                    slot_id="slot", operation_id="seat-op")
    assert told.value.engine_claim == ("refused" if sealed else "unsent") and told.value.code != "review_custody_lost"
    [repaired] = custody_closed_seats(tmp_path, SimpleNamespace(task_id="buyer", triad_raw_results=[row], scope_raw_result={}), {})
    own = reconstruct_task_cost("buyer", fields=True, drive_root=tmp_path)
    assert own["cost_final"] is not sealed
    if not sealed:
        assert seen is None and (repaired["operation_state"], repaired["status"]) == ("not_dispatched", "not_dispatched")
        assert repaired["usage"] == row["usage"]  # keep the earlier price without inventing a claim
        return
    actor, disposition = seen
    assert disposition == review_operation.COLLECTED and (actor.operation_state, actor.status) == ("settled", "error")
    assert repaired["error"] == actor.error and "held no work of this start and refused it" in actor.error and not actor.raw_text
    assert actor.usage["cost"] is repaired["usage"]["cost"] is None and "definitely_unrun" not in repaired["custody_closure"]
    assert incomplete_review_cash(actor.usage) and incomplete_review_cash(repaired["usage"])  # no subscription covers it


@pytest.mark.parametrize("ending", ["live", "accepted_unretained", "accepted_unavailable"])
def test_observed_review_start_joins_live_or_reports_unviewable_acceptance(tmp_path, monkeypatch, ending):
    from ouroboros import execution_domain
    from ouroboros.owner_pause import run_operation
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    _billing_trees(tmp_path, "tree")
    engine = ClaimEngine(tmp_path)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    launch = SimpleNamespace(task_id="buyer", root_task_id="tree", drive_root=tmp_path)
    with engine.gateway() as gateway:
        assert custody.record_start_requested(tmp_path, task_id="buyer", root_task_id="tree", invocation_id="live",
            request={"prompt": "Review it"}, route="test", idempotency_key="live", handshake_store_id=engine.store,
            source="review_substrate", surface="multi_model_review", slot_id="slot", operation_id="op",
            **claims.opt_in(gateway))
        with pytest.raises(ClaudexorUnavailable):
            run_operation(launch, claims.armed(tmp_path, "live", "buyer",
                lambda: gateway.start_run({"prompt": "Review it"}, idempotency_key="live"), first=True, required=True))

    if ending == "live":
        accepted = engine.accept("live", engine.pending["live"]["body"], state="running")
        engine.pending["live"]["job"], engine.settle_result = accepted, None
    else:
        engine.settle_result = (200, {"status": ending, "acceptedAs": {"kind": "job", "id": "original-job"},
                                      **({"reason": "generation_unavailable"} if ending == "accepted_unavailable" else {})})
    monkeypatch.setattr(execution_domain, "run_gateway", lambda *a, **k: engine.gateway())
    observed_runs = []

    def observe(_root, request, _slot, operation, run_id, invocation, *_args, raise_source_busy, pending, stop=None):
        assert not raise_source_busy and pending.operation_id == operation
        assert not hasattr(pending, "_producer_payload")
        assert invocation["task_id"] == request.task_id and invocation["run_id"] == run_id
        observed_runs.append(run_id)

    monkeypatch.setattr(review_operation, "_attach_only_run", observe)
    slot = ReviewSlot(slot_id="slot", model="test")
    request = SimpleNamespace(task_id="buyer", surface="multi_model_review", reconciliation_identity={"root_task_id": "tree"})
    row = {"operation_id": "op", "slot_id": "slot", "pending_invocation_id": "live", "usage": {},
           "operation_state": "in_flight", "status": "not_dispatched"}
    actor, disposition = review_operation._observe_delegated_review(tmp_path, request, slot, row, "op", controller_known=False)
    assert actor.status == "error" and len(engine.creates) == 1
    assert engine.settle_requests[-1] == ("live", True)
    if ending == "live":
        assert observed_runs == [actor.usage["delegated_run_id"]]
        assert actor.operation_state == "in_flight" and disposition == review_operation.DEFERRED
    else:
        assert not observed_runs and disposition == review_operation.UNAVAILABLE
        assert actor.usage["claim_resolution"]["accepted_as"]["id"] == "original-job"
        assert actor.usage["cost"] is None and not actor.usage.get("delegated_run_id")
        engine.settle_result = (404, {})
        again, _ = review_operation._observe_delegated_review(tmp_path, request, slot, row, "op", controller_known=False)
        assert again.usage["claim_resolution"] == actor.usage["claim_resolution"]


def _credited_claim_seat(tmp_path, monkeypatch, body):
    """A credited claim-mode seat of an ended author whose create reply was lost: its engine, its START's sha and one
    after-end collection pass, whose wait carries over as the owed duty keeps it."""
    from dataclasses import asdict

    from ouroboros import delegate_invocation, execution_domain, observability
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_records import ReviewRequest, ReviewRouteKind

    _billing_trees(tmp_path, "tree")
    engine = ClaimEngine(tmp_path)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    launch = SimpleNamespace(task_id="buyer", root_task_id="tree", drive_root=tmp_path)
    with engine.gateway() as gateway:
        assert custody.record_start_requested(tmp_path, task_id="buyer", root_task_id="tree", invocation_id="credit",
            request=body, route="test", idempotency_key="credit", handshake_store_id=engine.store,
            source="review_substrate", surface="multi_model_review", slot_id="slot", operation_id="op",
            **claims.opt_in(gateway))
        with pytest.raises(ClaudexorUnavailable):
            run_operation(launch, claims.armed(tmp_path, "credit", "buyer",
                lambda: gateway.start_run(body, idempotency_key="credit"), first=True, required=True))
    monkeypatch.setattr(execution_domain, "run_gateway", lambda *a, **k: engine.gateway())
    # The seat's retained assignment, as its ended author's wave left it; the collector proves the wave from it.
    request = ReviewRequest(surface="multi_model_review", task_id="buyer", retry_key="wave-credit", goal="review it",
                            subject="subject", policy={"parts": ["result"], "output_shape": "array"})
    slot = ReviewSlot(slot_id="slot", model="test", route=ReviewRouteKind.AGENT_SESSION, session_target="codex")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id="tree")
    binding = {**review_operation_binding(request, slot, "op"), "pending_invocation_id": "credit"}
    observability.persist_call(tmp_path, task_id="buyer", call_id="op_prompt", call_type="review_prompt",
                               payload={"request": asdict(request), "slot": asdict(slot)},
                               manifest={"review_operation_binding": binding})
    row = {"operation_id": "op", "slot_id": "slot", "pending_invocation_id": "credit", "usage": {},
           "operation_state": "in_flight", "status": "not_dispatched", "recovery_binding": binding}
    seat = SimpleNamespace(engine=engine, wait={}, sha=delegate_invocation.snapshot(tmp_path, ["credit"])["credit"][0][
        "request"]["request_ref"]["sha256"])
    seat.collect = lambda: review_operation.collect_recorded_review_actor(
        tmp_path, task_id="buyer", surface="multi_model_review", row=row, retry_key=request.retry_key,
        root_task_id="tree", unattended=True, wait=seat.wait)
    return seat


def test_credited_accepted_claim_with_a_busy_start_body_stays_owed_until_it_reads(tmp_path, monkeypatch):
    """The after-end collector reads a credited claim whose START envelope is busy: an unread outcome retried at $0,
    no settle request, no POST and one body read; once readable it is the never-busy outcome, an owed in-flight seat,
    never closed. Later unchanged passes of the same wait keep only that this exact START asked for credit: each asks
    its claim again, none reads the envelope (#3813)."""
    from ouroboros import delegate_invocation, observability
    from ouroboros.evidence_packs import EvidenceUnavailable

    seat = _credited_claim_seat(tmp_path, monkeypatch, {"prompt": "Review it",
                                                        "creditApproval": {"client": "test-client", "revisions": ["grant"]}})
    engine, collect = seat.engine, seat.collect
    engine.settle_result = (200, {"status": "accepted_unavailable", "acceptedAs": {"kind": "job", "id": "original-job"},
                                  "reason": "generation_unavailable"})
    monkeypatch.setattr(review_operation, "_attach_only_run", lambda *a, **k: pytest.fail("no run is bound"))
    readable, reads, busy = observability.read_blob_ref, [], [True]

    def start_body(root, ref, **kwargs):
        if isinstance(ref, dict) and ref.get("sha256") == seat.sha:
            reads.append(ref["sha256"])
            if busy[0]:
                raise EvidenceUnavailable("the retained START envelope is temporarily busy", reason="busy")
        return readable(root, ref, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", start_body)
    settles = len(engine.settle_requests)
    unread = collect()
    assert unread["failure_code"] == review_operation.UNREAD_OUTCOME and unread["late_result_pending"], unread
    assert (len(reads), len(engine.settle_requests), len(engine.creates)) == (1, settles, 1)
    assert delegate_invocation.snapshot(tmp_path, ["credit"])["credit"][0]["state"] == "pending"
    busy[0] = False
    actor = collect()
    assert (actor["operation_state"], actor["late_result_pending"], len(engine.creates)) == ("in_flight", True, 1)
    assert actor["usage"]["engine_claim"] == "accepted" and actor["usage"]["start_lookup"] == "found"
    assert actor["usage"]["claim_resolution"]["accepted_as"]["id"] == "original-job"
    assert len(reads) == 2 and len(engine.settle_requests) == settles + 1
    assert set(seat.wait["credit_start"]) == {"source"} and seat.wait["credit_start"]["source"]["source_sha256"] == seat.sha
    for repeat in (2, 3):
        assert collect() == actor, "an unchanged pass answers the same owed seat"
        assert len(reads) == 2 and len(engine.settle_requests) == settles + repeat and len(engine.creates) == 1


@pytest.mark.parametrize("busy", [False, True], ids=["start-reads", "start-busy-then-reads"])
def test_a_claim_bound_run_is_read_only_against_its_original_schema(tmp_path, monkeypatch, busy):
    """#3813: the after-end read whose claim binds the original run reads that run only against the schema its START
    asked for, through the same wait. A START that cannot be read right after the binding defers that read (a bound
    pending seat, nothing read without its schema), and the next pass reads the run against the original schema."""
    from ouroboros import delegate_accepted, delegate_invocation, observability
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.review_execution import review_session_output_schema

    schema = review_session_output_schema("multi_model_review", "array")
    assert schema
    seat = _credited_claim_seat(tmp_path, monkeypatch, {"prompt": "Review it", "outputSchema": schema, "harnesses": ["codex"],
                                                        "creditApproval": {"client": "test-client", "revisions": ["grant"]}})
    engine = seat.engine
    engine.pending["credit"]["job"] = engine.accept("credit", engine.pending["credit"]["body"], state="running")
    engine.settle_result = None  # the claim settles to the original accepted job, a running run
    observed, readable, bind, unreadable = [], observability.read_blob_ref, delegate_accepted.recover, [False]

    def attach(_root, _request, _slot, operation, run_id, invocation, _usage_ctx, _prompt_ref, wait, *, raise_source_busy,
               pending, stop=None):
        assert pending.operation_id == operation
        assert not hasattr(pending, "_producer_payload")  # no paid producer's receipt stands beside this claim
        observed.append((run_id, invocation["request"].get("outputSchema"), wait is seat.wait))  # the run is still live

    def start_body(root, ref, **kwargs):
        if unreadable[0] and isinstance(ref, dict) and ref.get("sha256") == seat.sha:
            raise EvidenceUnavailable("the retained START envelope is temporarily busy", reason="busy")
        return readable(root, ref, **kwargs)

    def bound_then_busy(*args, **kwargs):  # the START envelope turns busy right after the claim's binding lands
        try:
            return bind(*args, **kwargs)
        finally:
            unreadable[0] = busy

    monkeypatch.setattr(review_operation, "_attach_only_run", attach)
    monkeypatch.setattr(observability, "read_blob_ref", start_body)
    monkeypatch.setattr(delegate_accepted, "recover", bound_then_busy)
    first = seat.collect()
    run_id = first["usage"]["delegated_run_id"]
    assert run_id and delegate_invocation.snapshot(tmp_path, ["credit"])["credit"][0]["state"] == "started"
    assert (first["operation_state"], first["late_result_pending"], len(engine.creates)) == ("in_flight", True, 1)
    if busy:
        assert observed == [] and "wire" not in seat.wait, "no answer read without its schema, no unread wire kept"
        unreadable[0] = False
        again = seat.collect()
        assert (again["operation_state"], again["usage"]["delegated_run_id"]) == ("in_flight", run_id)
    assert observed == [(run_id, schema, True)] and len(engine.creates) == 1
    assert seat.wait["wire"]["body"]["outputSchema"] == schema


def test_fresh_claim_create_checks_stop_after_its_registered_handoff(tmp_path, monkeypatch):
    import ouroboros.budget_pause as budget_pause

    stop = SimpleNamespace(state="")
    operation = SimpleNamespace(control=lambda: None, result_root=tmp_path, task_id="buyer")
    monkeypatch.setattr(review_operation, "current_review_operation", lambda: operation)
    monkeypatch.setattr(review_operation, "operation_stop_state", lambda *_: stop.state)
    monkeypatch.setattr(budget_pause, "dispatch_fenced", lambda *_: False)
    callbacks = []

    def before_create(key, check, *, on_create, before_issue, before_arm):
        assert callable(before_issue) and callable(before_arm)
        callbacks.append((key, check, on_create))

    monkeypatch.setattr(claims, "before_create", before_create)
    with wire.routing("seat", lambda *a: pytest.fail("this test only observes the final guard")):
        review_session_custody.continuation_send_admitted(
            SimpleNamespace(operation_id="fresh", owner_deadline_at=""), None, tmp_path,
            launch_source=SimpleNamespace(task_id="buyer"), token="seat")
    [(key, check, on_create)] = callbacks
    assert key == "seat" and on_create is None  # this is neither a continuation nor a reconciliation send
    check()
    stop.state = "cancelled"
    from ouroboros.review_execution import ReviewRouteUnavailable
    with pytest.raises(ReviewRouteUnavailable) as exc:
        check()
    assert exc.value.code == "review_claim_author_fenced"


@pytest.mark.parametrize("entry", ["own", "own-read-gap", "foreign", "unattributed", "reserved", "late", "lost-handoff-ack"])
def test_only_the_sender_that_entered_can_return_after_an_unsent_write_failure(tmp_path, monkeypatch, entry):
    from ouroboros import custody_owed, delegate_invocation as inv, skill_review
    from ouroboros.review_continuation import PREFIX

    task, key, sender = "api_skill_review", "seat", review_operation.controller_identity()
    decision = dict(operation_id=PREFIX + "choice", surface="multi_model_review", invocation_id=key)
    record = dict(task_id=task, review_wave_id="wave", state="pending", rows=[dict(
        seat_id="slot", operation_id=decision["operation_id"], status="pending", continuations=[decision])])
    _requested(tmp_path, key, task=task, tree=task, wave="wave", reserve=True, source="review_substrate",
               surface=decision["surface"], operation_id=decision["operation_id"], slot_id="slot", **{inv.CLAIM_SENDER: sender})
    monkeypatch.setattr(custody_owed, "_FACTS", {})
    monkeypatch.setattr(custody_owed, "_wake", None)
    monkeypatch.setattr(custody_owed, "_wake_sent", False)
    emit, writes, misses = custody.emit, [], []
    handoff = {"invocation_id": key, "task_id": task}

    def fail_close(root, kind, facts, **kwargs):
        writes.append(kind)
        if kind == custody.START_UNSENT:
            return False
        written = emit(root, kind, facts, **kwargs)
        return written and not (entry == "lost-handoff-ack" and kind == custody.START_HANDOFF)

    def busy(root, token):
        misses.append(token)
        raise store.StoreBusy("sender return read busy", reason="contention")

    def send():
        if entry in {"own", "own-read-gap", "lost-handoff-ack"}:
            invocation = SimpleNamespace(operation_id=decision["operation_id"], task_id=task)
            assert review_session_custody.continuation_send_admitted(invocation, None, tmp_path, token=key)
        elif entry in {"foreign", "unattributed"}:
            other = {inv.CLAIM_SENDER: {**sender, "session": "other"}} if entry == "foreign" else {}
            assert custody.emit(tmp_path, custody.START_HANDOFF, {**handoff, **other})
        assert not custody.invocation_record(tmp_path, key).get(inv.CLAIM_RETURNED)
        if entry in {"own-read-gap", "late"}:
            patch.setattr(claims, "_read", busy)
        raise ReviewRouteUnavailable("local refusal before issue", code="review_subject_unavailable")

    monkeypatch.setattr(custody, "emit", fail_close)
    with monkeypatch.context() as patch, pytest.raises(ReviewRouteUnavailable) as refused:
        patch.setattr(review_session_custody, "_check_review_send", lambda *a, **k: None)
        claims.armed(tmp_path, key, task, send, first=False, required=True)()
    if entry in {"own-read-gap", "late"}:
        assert inv.CLAIM_RETURNED not in custody.invocation_record(tmp_path, key)
        if entry == "late":  # A second sender in the same process entered only after this one's lease ended.
            assert emit(tmp_path, custody.START_HANDOFF, {**handoff, inv.CLAIM_SENDER: sender})
        else:
            assert misses == [key, key] and custody_owed.labels() == [key]
        assert not skill_review._waiting_for_first_send(tmp_path, record)
        assert custody_owed.drain() == 0
    monkeypatch.setattr(custody, "emit", emit)
    start = custody.invocation_record(tmp_path, key)
    assert refused.value.engine_claim == "unknown" and start["state"] == "pending" and start[CLAIM] is None
    assert start["handoff"] == (HANDOFF_UNSENT if entry == "reserved" else inv.HANDOFF_ENTERED)
    assert refused.value.code == ("review_continuation_handoff_unrecorded" if entry == "lost-handoff-ack"
                                  else "review_subject_unavailable")
    if entry not in {"own", "own-read-gap"}:
        assert inv.CLAIM_RETURNED not in start and custody.ENGINE_CLAIM_RETURNED not in writes
        assert custody.START_UNSENT not in writes
        return
    assert writes == [custody.START_HANDOFF, custody.START_UNSENT, custody.ENGINE_CLAIM_RETURNED]
    requested, returned = [row for row in custody.custody_rows(tmp_path)
                           if row["type"] in {custody.START_REQUESTED, custody.ENGINE_CLAIM_RETURNED}]
    assert returned["request_event_id"] == requested["event_id"] and returned[inv.CLAIM_SENDER] == sender
    assert start[inv.CLAIM_RETURNED] is True
    assert skill_review._waiting_for_first_send(tmp_path, record) == skill_review.CONTINUATION_RETRY
    engine = ClaimEngine(tmp_path, store="store")
    monkeypatch.setattr(review_operation, "controller_identity", lambda: {**sender, "session": "next"})
    monkeypatch.setattr(review_operation, "controller_state", lambda _: "alive")
    with engine.gateway() as gateway:
        saved = {**start, "invocation_id": key}
        _, held = claims.settle_saved(tmp_path, gateway, saved, decide=False)
        assert held["action"] == "invocation_retained"
        _, read = claims.settle_saved(tmp_path, gateway, saved)
    assert read["action"] == "invocation_closed" and not engine.claim_requests


def test_remote_continuation_only_first_handoff_enters_remote_staging(tmp_path, monkeypatch):
    from ouroboros import remote_deadline
    from ouroboros.delegate_invocation import HANDOFF_ENTERED
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_continuation import PREFIX
    from ouroboros.review_execution import ReviewRouteUnavailable

    _billing_trees(tmp_path, "tree")
    _requested(tmp_path, "seat", reserve=True)
    monkeypatch.setattr(review_session_custody, "_check_review_send", lambda *a, **k: None)
    monkeypatch.setattr(remote_deadline, "_load", lambda *_: ("absent", None))

    class Gateway:
        stages_workspace = True
        custody_root = tmp_path

        def start_run(self, request, *, idempotency_key, recovering=False):
            return remote_deadline.check_start(self, idempotency_key, recovering=recovering)

    invocation = SimpleNamespace(operation_id=PREFIX + "test", task_id="buyer",
                                 retry_state={"pending_invocation_id": "seat"}, first_send_only=True)
    gateway = Gateway()
    reserved = custody.invocation_record(tmp_path, "seat")
    assert reserved["handoff"] == HANDOFF_UNSENT
    with pytest.raises(ClaudexorUnavailable) as exc:
        review_session_custody.send_review_start(gateway, None, {}, "seat", True)
    assert exc.value.code == "remote_start_not_replayed"
    assert custody.invocation_record(tmp_path, "seat") == reserved

    first = review_session_custody.continuation_send_admitted(invocation, None, tmp_path)
    assert first is True
    assert review_session_custody.send_review_start(gateway, None, {}, "seat", not first)
    entered = custody.invocation_record(tmp_path, "seat")
    assert (entered["state"], entered["handoff"], entered["request"]) == (
        "pending", HANDOFF_ENTERED, reserved["request"])

    with pytest.raises(ReviewRouteUnavailable) as exc:
        review_session_custody.continuation_send_admitted(invocation, None, tmp_path)
    assert exc.value.code == "review_continuation_handoff_unknown"
    assert custody.invocation_record(tmp_path, "seat") == entered
    assert sum(row["type"] == custody.START_HANDOFF and row.get("invocation_id") == "seat"
               for row in custody.custody_rows(tmp_path)) == 1


@pytest.mark.parametrize("replay, closed", [(True, True), (False, False), (False, True)])
def test_staging_stop_proves_only_a_first_send_with_a_closed_permission(replay, closed):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import ReviewRouteUnavailable, _submit_review_wire

    class Gateway:
        stages_workspace = True

        def start_run(self, request, *, idempotency_key, before_post, author_check, recovering=False):
            assert recovering is replay
            try:
                before_post()
            except ClaudexorUnavailable as exc:
                exc.unsent = closed
                raise
            pytest.fail("the send was not stopped")

    def stop():
        raise ReviewRouteUnavailable("stopped", code="review_continuation_author_fenced")

    with pytest.raises(ReviewRouteUnavailable) as denied:
        _submit_review_wire(Gateway(), None, {}, "seat", replay, None, {}, author_check=stop)
    if replay or not closed:
        assert denied.value.code == review_session_custody.REVIEW_START_LOOKUP_ONLY
        assert not getattr(denied.value, "unsent", False)
    else:
        assert denied.value.code == "review_continuation_author_fenced" and denied.value.unsent


def test_start_held_wrapper_keeps_claim_and_original_failure_distinct(tmp_path):
    from ouroboros.delegate_resume import StartHeld
    from ouroboros.review_custody import _ReviewAttemptHistory, _review_exception_projection, retryable_review_exception

    original = StartHeld("custody_unreadable")
    original.engine_claim = "unknown"
    wrapped, fate = review_session_custody.review_start_failure(
        original, tmp_path, SimpleNamespace(operation_id="fresh"), None,
        recovering=True, claimed=True, attempted=False, run_id="")
    facts, _, _, operation, code = _review_exception_projection(
        wrapped, {"pending_invocation_id": "key"}, _ReviewAttemptHistory(), {"pending_invocation_id": "key"})
    assert code == "custody_unreadable" and facts["engine_claim"] == fate == "unknown"
    assert operation == "in_flight" and not retryable_review_exception(wrapped, None)


def test_read_only_lookup_and_admitted_claim_settlement_are_different_steps(tmp_path, monkeypatch):
    from dataclasses import asdict

    from ouroboros import claudexor_daemon, execution_domain, review_substrate
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.observability import persist_call
    from ouroboros.owner_pause import run_operation
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_records import ReviewRequest
    from ouroboros.tools.review_change_custody import collect_recorded_commit_actor

    _billing_trees(tmp_path, "tree")
    engine = ClaimEngine(tmp_path)
    engine.create_result, engine.settle_result = "not_received", (503, {})
    launch = SimpleNamespace(task_id="buyer", root_task_id="tree", drive_root=tmp_path)
    with engine.gateway() as gateway:
        body = {"prompt": "Read it", "mode": "ask", "access": "readonly", "harnesses": ["test"],
                "primaryHarness": "test", "scope": {"kind": "project", "root": str(tmp_path)},
                "authPreference": "subscription"}
        assert custody.record_start_requested(tmp_path, task_id="buyer", root_task_id="tree", invocation_id="key",
            request=body, route="test", idempotency_key="key", handshake_store_id=engine.store,
            source="review_substrate", surface="multi_model_review", slot_id="slot", operation_id="op",
            **claims.opt_in(gateway))
        with pytest.raises(ClaudexorUnavailable):
            run_operation(launch, claims.armed(tmp_path, "key", "buyer",
                lambda: gateway.start_run(body, idempotency_key="key"), first=True, required=True))
    engine.settle_result = None
    monkeypatch.setattr(execution_domain, "seat_gateway", lambda *a, **k: ({}, engine.gateway()))
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_kw: engine.gateway())
    monkeypatch.setattr(review_substrate, "run_review_request", lambda *_a, **_kw: pytest.fail("started a new review"))
    request = ReviewRequest(task_id="buyer", surface="multi_model_review", goal=body["prompt"],
                            session_root=str(tmp_path), retry_key="wave")
    slot = ReviewSlot(slot_id="slot", model="test", route=ReviewRouteKind.AGENT_SESSION)
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id="tree")
    binding = {**review_operation_binding(request, slot, "op"), "pending_invocation_id": "key"}
    persist_call(tmp_path, task_id="buyer", call_id="op_prompt", call_type="review_prompt",
                 payload={"request": asdict(request), "slot": asdict(slot)}, manifest={"review_operation_binding": binding})
    row = {"operation_id": "op", "slot_id": "slot", "operation_state": "in_flight", "pending_invocation_id": "key",
           "model": slot.model, "route": slot.route.value, "recovery_binding": binding}
    launch._review_frozen_rows = {request.surface: {slot.slot_id: row}}

    offset = len(engine.settle_requests)
    bound, pending = review_session_custody.lookup_recorded_continuation_start(tmp_path, request, slot, row, "key")
    assert not bound and pending.usage["pending_invocation_id"] == "key"
    assert engine.settle_requests[offset:] == [("key", True)] and not engine.pending["key"]["sealed"]
    assert custody.invocation_record(tmp_path, "key")["state"] == "pending"

    actor = collect_recorded_commit_actor(launch, request.surface, slot.slot_id, request.retry_key)
    assert engine.settle_requests[offset:] == [("key", True), ("key", None)] and engine.pending["key"]["sealed"]
    assert engine.creates == [("key", engine.store, body)] and not engine.commands and not engine.cancels
    assert (actor["status"], actor["operation_state"]) == ("error", "settled")
    assert actor["usage"]["cost"] is None and actor["usage"]["cost_final"] is False
    saved = custody.invocation_record(tmp_path, "key")
    assert saved["state"] == "failed_definite" and not saved["run_id"]
    assert saved[RECEIPT]["status"] == "refused" and saved[RECEIPT]["claim_id"] == engine.pending["key"]["echo"]["claimId"]
    resolution = actor["failure_details"]["claim_resolution"]
    assert resolution["status"] == "refused" and resolution["cost_kind"] == "unknown"
    assert usage.read_usage_records(tmp_path) == []  # a diagnostic receipt is not a synthetic ledger attempt
    own = reconstruct_task_cost("buyer", fields=True, drive_root=tmp_path)
    assert own["cost_custody"]["closed_unpriced_invocation_ids"] == ["key"]
    assert not own["cost_final"] and own["accounted_upper_bound_usd"] is None


def test_an_empty_route_is_not_a_receipt_of_a_local_refusal():
    for observed in ({"route": ""}, {"route": "", "source": "requested"}, {"route": "agent_session", "source": "requested"}):
        assert review_cost_facts(0.0, route="agent_session", observed=observed) == {
            "cost_kind": "subscription", "cost_usd": 0.0}


def test_a_local_zero_and_a_measured_zero_have_different_wave_coverage():
    from ouroboros.review_records import ReviewActorRecord, ReviewRouteKind
    from ouroboros.review_session_usage import claim_usage, review_wave_cost, seat_operation_cost
    from ouroboros.reviewer_slot_config import reviewer_slot_execution_rows

    slot = ReviewSlot("s", "fake-small", route=ReviewRouteKind.AGENT_SESSION)
    actor = ReviewActorRecord("s", slot.model, "not_dispatched", operation_state="not_dispatched",
                              usage=claim_usage("unsent", None))
    row = reviewer_slot_execution_rows("skill", [actor], {"s": slot})["s"]
    assert (row["effective"], seat_operation_cost(row)) == ({"route": "", "model": ""}, {"kind": "usd", "usd": 0.0})
    unsent = {**row, "operation_id": "local", "operation_state": actor.operation_state}
    measured = {"operation_id": "sent", "operation_state": "settled", "cost_kind": "measured", "cost_usd": 0.0}
    included = {"operation_id": "included", "operation_state": "settled", "cost_kind": "subscription"}
    unknown = {"operation_id": "debt", "operation_state": "settled", "cost_kind": "unknown"}

    def wave(current, *prior):
        return review_wave_cost([{**current, "prior_operations": list(prior)}], [seat_operation_cost(current)])

    assert wave(unsent) == {"usd": 0.0, "seats": {"usd": 1, "subscription": 0, "unknown": 0}}
    assert wave(included, unsent) == wave(included)
    assert wave(included, measured) == wave(measured)
    assert wave(unsent, unknown) == wave(unknown) == {"usd": None, "seats": {"usd": 0, "subscription": 0, "unknown": 1}}
    assert wave(measured, unknown) == {"usd": 0.0, "seats": {"usd": 0, "subscription": 0, "unknown": 1}, "partial": True}
