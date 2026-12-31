"""Read the original paid seat through Plan and Change collection, not a second executor call."""

from concurrent.futures import wait
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import asdict, replace
from threading import Event, current_thread, get_ident

import pytest

from ouroboros import (
    claudexor_credit_dispatch, claudexor_daemon, delegate_custody, delegate_custody_current, review_pause, review_wave,
    usage_store,
)
from ouroboros.delegate_custody_usage import session_attempt_id
from ouroboros.gateway.cost_period import cost_period
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.owner_mailbox import drain_owner_entries, write_owner_message
from ouroboros.review_ledger import load_record
from ouroboros.review_state import load_state
from tests._review_registration_shared import registered_review as _registered_review
from tests._review_session_route_shared import FakeGateway, fake_route  # noqa: F401
from tests.fixtures_usage_store import data_root  # noqa: F401
from tests.test_credit_session_flow import engine as _credit_engine
from tests.test_plan_explicit_continuation import (
    _live_operations, _participant, harness,  # noqa: F401
)
from tests.test_plan_explicit_continuation import plan_session as _plan_session
from tests._plan_tool_calls import _call as plan_read, _write as plan_write
from tests.test_receptive_commit_review import _join
from tests.test_review_explicit_continuation import (
    INDEX_REVIEW, SESSION_ANSWER, _call as change_read, _change, _record_id, _review_json, _seat, _wave,
    author,  # noqa: F401
)
from tests.test_review_explicit_continuation import stopped_wave as _stopped_wave

plan_session, stopped_wave, credit_engine = _plan_session, _stopped_wave, _credit_engine  # fixtures by name
registered_review = _registered_review


GRANT = {"client": "ouroboros-credit-fixture", "revisions": ["first-grant"]}
ADMISSION = {"client": GRANT["client"], "harnessId": "codex", "profileId": "profile-a", "payerId": "payer-a"}
STORE = "credit-review-store"


@pytest.fixture
def start_workers(monkeypatch):
    """Observe the real seat worker futures (including errors), not a process-wide idle period."""
    workers = {}
    on_finish = {}
    original = review_wave.start_observed

    def start(*args, **kwargs):
        future = original(*args, **kwargs)
        if kwargs.get("report_uncaught"):
            name = kwargs["name"]
            workers[name] = future
            if name in on_finish:
                future.add_done_callback(on_finish[name])
        return future

    monkeypatch.setattr(review_wave, "start_observed", start)
    return workers, on_finish


def _assert_lost_start_finished(workers, session, calls, read_state):
    assert session in workers, workers
    _, pending = wait(workers.values(), timeout=10)
    assert not pending, {name: future.done() for name, future in workers.items()}
    for future in workers.values():
        future.result()
    seat = read_state()
    assert seat["operation_id"] not in _live_operations(), seat
    assert len(calls) == 1, f"{len(calls)} creating calls; seat: " + repr({
        field: seat.get(field) for field in ("operation_id", "status", "operation_state", "failure_code", "reported_cause")
    })


def _start_plan_with_lost_ack(h, workers, calls, monkeypatch):
    """Separate Plan's pending publication from this collection test's creating send."""
    name, returned, ordered_send = "ouroboros-review-plan_review-s2", Event(), Event()
    approval = claudexor_credit_dispatch.approval_for_send  # lost_ack's existing fake grant

    def after_pending(*args, **kwargs):
        if current_thread().name == name:
            assert returned.wait(10), "the Plan caller did not finish publishing its pending seat"
            ordered_send.set()
        return approval(*args, **kwargs)

    # The Plan drain and the seat use the same current store. On a rollback
    # journal the drain's commit can refuse the strict Stop read before POST.
    # Keep those checks real; these cases exercise recovery after a lost reply.
    with monkeypatch.context() as ordered:
        ordered.setattr(claudexor_credit_dispatch, "approval_for_send", after_pending)
        try:
            plan_write(h.make_ctx(), ask=["s2"])
        finally:
            returned.set()
        _assert_lost_start_finished(workers, name, calls, lambda: _participant(h)[1])
        assert ordered_send.is_set(), "the creating seat did not pass through its ordered grant read"


@pytest.fixture
def lost_ack(monkeypatch):
    """Freeze a synthetic grant; exercise actual dispatch and collection over a scripted engine."""
    monkeypatch.setattr(claudexor_credit_dispatch, "approval_for_send", lambda *a, **k: deepcopy(GRANT))
    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", lambda *a, **k: True)
    monkeypatch.setattr(FakeGateway, "store_identity", STORE, raising=False)
    monkeypatch.setattr(FakeGateway, "engine_ref", None, raising=False)
    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", lambda **kw: FakeGateway())
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **kw: FakeGateway())

    def install(threaded, *, before_post=None):
        slot = "start_thread_turn" if threaded else "start_run"
        original = getattr(FakeGateway, slot)
        calls, lookups, accepted = [], [], {}

        def lose(self, *args, idempotency_key):
            assert not calls, "a second creating POST reached the engine"
            calls.append((idempotency_key, deepcopy(args)))
            if before_post is not None:
                before_post(idempotency_key)
            accepted.update(original(self, *args, idempotency_key=idempotency_key))
            raise ClaudexorUnavailable("daemon_unreachable", "the create response was lost")

        def lookup(self, *args, idempotency_key):
            lookups.append((idempotency_key, deepcopy(args)))
            assert lookups[-1] == calls[0], "only the original key and wire body may be looked up"
            if accepted.get("visible"):
                return {"status": "found", "storeId": STORE, "handle": {
                    **{k: v for k, v in accepted.items() if k != "visible"},
                    "jobId": accepted["runId"], "state": "succeeded"}}
            return {"status": "not_found", "storeId": STORE}

        path = "/v2/threads/:id/turns/lookup" if threaded else "/v2/runs/lookup"
        monkeypatch.setattr(FakeGateway, "operations", lambda self, **kw: [{"method": "POST", "path": path}], raising=False)
        monkeypatch.setattr(FakeGateway, slot, lose)
        monkeypatch.setattr(FakeGateway, "lookup_thread_turn" if threaded else "lookup_run", lookup, raising=False)
        return calls, lookups, accepted

    return install


def _money_detail(wire_detail, monkeypatch, *, case, accepted):
    """Price and permission intentionally contradict the old summary and the live grant."""
    attempts = [{"attemptId": "a01", "creditAdmissions": [ADMISSION], "usageCost": (
        {"cashKnowledge": "unknown"} if case == "unpriced" else {"cashKnowledge": "exact", "cashUsd": .37})}]
    if case == "partial":
        attempts.append({"attemptId": "a02", "usageCost": {"cashKnowledge": "unknown"}})

    def detail(gateway, rid, **kw):
        assert rid == accepted["runId"]
        observed = wire_detail(gateway, rid, **kw)
        return {**observed, "summary": {**observed["summary"], "runId": rid, "spendUsd": 0},
                "attemptExecution": deepcopy(attempts)}

    monkeypatch.setattr(FakeGateway, "get_run", detail)
    return attempts


def _finish_locally(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("attach-only collection cannot start an engine, cancel a run, or retire a project")

    monkeypatch.setattr(claudexor_daemon, "ensure_owned_gateway", forbidden)
    monkeypatch.setattr(FakeGateway, "cancel_run", forbidden)
    monkeypatch.setattr(FakeGateway, "remove_project", forbidden)
    # The original grant is no longer usable to send; it remains the lookup key's original payload.
    monkeypatch.setattr(claudexor_credit_dispatch, "approval_for_send", lambda *a, **k: None)
    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", lambda *a, **k: False)


def _session_money(root, rid):
    with usage_store.read(root) as txn:
        return txn.attempt(session_attempt_id(rid))


def _assert_collection(root, accepted, token, case, attempts, seat):
    rid = accepted["runId"]
    entry = delegate_custody_current.run(root, rid)
    assert entry.invocation_id == token and entry.terminal_source and not entry.output_consumed
    assert entry.settled and entry.ledger_recorded and entry.review_owned
    [row] = [item for item in usage_store.read_usage_records(root) if item.get("run_id") == rid]
    assert row["attempt_id"] == session_attempt_id(rid) and row["attempt_execution"] == attempts
    assert row["task_id"] == entry.task_id and row["review_slot_id"] == seat and row["root_task_id"] == entry.root_task_id
    expected = {"exact": (.37, True, False), "partial": (.37, False, True), "unpriced": (None, False, True)}
    assert (row["cost_usd"], row["cost_final"], row.get("cost_partial", False)) == expected[case]
    assert cost_period(root, "24h")["account_credits"] == [
        {"harness": "codex", "profile": "profile-a", "payer": "payer-a", "admissions": 1}]
    return row


def _finish_during_join(monkeypatch, release):
    """Let the producer publish after the collector finds it, before the collector drains."""
    from ouroboros import review_live_join

    join = review_live_join.recorded_live_review_attempt

    def finish(*args):
        live = join(*args)
        assert live is not None
        monkeypatch.setattr(review_live_join, "recorded_live_review_attempt", join)
        release.set()
        assert live.event.wait(60), "joined producer did not publish its result"
        return live

    monkeypatch.setattr(review_live_join, "recorded_live_review_attempt", finish)


@pytest.mark.timeout(300)
def test_joined_review_keeps_the_original_receipt_when_the_reply_is_lost(
    tmp_path, monkeypatch, start_workers, provider_catalog_offline,
):
    """Join while the original send is outstanding. Its receipt lands on the producer's call."""
    import time
    from types import SimpleNamespace

    from ouroboros import review_custody
    from ouroboros.review_substrate import ReviewRequest, ReviewSlot, run_review_request
    from ouroboros.tools.review_change_custody import collect_recorded_commit_actor

    model, entered, release = "claudexor::codex=example", Event(), Event()
    ctx = SimpleNamespace(task_id="buyer", drive_root=tmp_path, pending_events=[])
    request = ReviewRequest(surface="multi_model_review", task_id=ctx.task_id, goal="Review", retry_key="join-lost",
                            drain_deadline=time.monotonic())
    slot = ReviewSlot("critic", model)
    calls = []

    def chat(**kwargs):
        calls.append(kwargs["chat_conversation_id"])
        entered.set()
        release.wait()  # Only the join or the test's finally can release the producer.
        error = TimeoutError("lost after dispatch")
        error.physical_attempt_capture = SimpleNamespace(attempt_id="send", state="unresolved", provider="claudexor", model=model)
        error.credit_invocation_id, error.operation_id = "send", "op"
        error.credit_observation = {"credit_operation_id": "op", "credit_admissions": [ADMISSION]}
        raise error

    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: tmp_path / "last.json")
    monkeypatch.setattr("ouroboros.delegate_custody_usage._review_attempt_rows", dict.fromkeys)
    monkeypatch.setattr(review_custody, "_NO_RESEND", {})
    _finish_during_join(monkeypatch, release)
    monkeypatch.setattr("ouroboros.review_substrate.LLMClient", lambda: SimpleNamespace(chat=chat))
    try:
        [pending] = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx).actors
        assert pending["operation_state"] == "pending_dispatch"
        assert entered.wait(60), "producer never entered chat"
        assert ctx._last_review_slot_executions == {}
        collector = review_wave.review_call(ctx)
        collector._review_frozen_rows = {request.surface: {slot.slot_id: pending}}
        collector._review_reconcile_only = True
        actor = collect_recorded_commit_actor(collector, request.surface, slot.slot_id, request.retry_key)
        assert release.is_set(), "the collector did not join the original worker"
    finally:
        release.set()
        for worker in start_workers[0].values():
            worker.result(timeout=60)
    assert calls == [pending["operation_id"]] == [actor["operation_id"]]
    assert actor["operation_state"] == "custody_lost" and actor["usage"]["credit_selection_observed"]
    assert ctx._last_review_slot_executions == {}
    # A drain that left before publication cannot borrow the now available receipt.
    early = SimpleNamespace()
    review_wave.return_review_call(early, collector, [pending])
    assert early._last_review_slot_executions == {}
    review_wave.return_review_call(ctx, collector, [actor])
    receipt = ctx._last_review_slot_executions["critic"]
    assert receipt["effective"]["physical_dispatch_observed"] and receipt["cost_kind"] == "unknown"


@pytest.mark.timeout(300)
@pytest.mark.parametrize("join, cash", [(False, 0.37), (True, 0.0), (True, None)],
                         ids=["direct", "joined-zero", "joined-unpriced"])
def test_paid_run_keeps_its_receipt_while_an_earlier_answer_is_owed(
    tmp_path, monkeypatch, registered_review, start_workers, join, cash,
):
    """The first drain can leave before any receipt. A later one can see the bill before the vote."""
    import time
    from types import SimpleNamespace

    from ouroboros import review_ledger, review_operation, review_session_usage
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.review_substrate import run_review_request
    from ouroboros.tools.review_change_custody import collect_recorded_commit_actor
    from ouroboros.tools.review_multi_model import _actor_query_result
    from ouroboros.tools.review_response import parse_model_response
    from ouroboros.triad_review import parse_seat_answer
    from ouroboros.utils import utc_now_iso
    from tests._review_session_route_shared import FakeLLM, _agent_request, _agent_slot
    from tests._terminal_answer_pair import transient

    engine, llm = registered_review, FakeLLM()
    engine.errors["earlier"] = transient()
    money = {"cashKnowledge": "unknown"} if cash is None else {"cashKnowledge": "exact", "cashUsd": cash}
    engine.detail["attemptExecution"] = [{"attemptId": "a01", "creditAdmissions": [ADMISSION], "usageCost": money}]
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: tmp_path / "last.json")
    monkeypatch.setattr("ouroboros.review_substrate.LLMClient", lambda: llm)
    request = _agent_request(surface="multi_model_review", policy={"parts": ["result"], "output_shape": "array"},
                             retry_key="paid-review", drain_deadline=time.monotonic() if join else None)
    slot = _agent_slot(slot_id="critic")
    ctx = SimpleNamespace(task_id=request.task_id, drive_root=tmp_path, pending_events=[])
    started = utc_now_iso()
    entered, release = Event(), Event()
    if join:
        get_run = engine.get_run

        def delayed(*args, **kwargs):
            entered.set()
            release.wait()  # Do not let a slow caller turn a joined read into a direct read.
            return get_run(*args, **kwargs)

        monkeypatch.setattr(engine, "get_run", delayed)
        _finish_during_join(monkeypatch, release)
    try:
        [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, usage_ctx=ctx).actors
        if join:
            assert actor["operation_state"] == "pending_dispatch"
            assert entered.wait(60), "producer never reached get_run"
            assert ctx._last_review_slot_executions == {}
            pending = actor
            collector = review_wave.review_call(ctx)
            collector._review_reconcile_only = True
            collector._review_frozen_rows = {request.surface: {slot.slot_id: pending}}
            actor = collect_recorded_commit_actor(collector, request.surface, slot.slot_id, request.retry_key)
            assert release.is_set() and actor["operation_id"] == pending["operation_id"]
    finally:
        release.set()
        for worker in start_workers[0].values():
            worker.result(timeout=60)
    assert actor["usage"]["earlier_answer_read_pending"] and actor["operation_state"] == "in_flight"
    assert not actor["quorum_contribution"] and len(engine.start_requests) == 1 and not llm.calls
    # The panel hands back a compact envelope. Usage is no longer available at this boundary.
    envelope = parse_model_response(*_actor_query_result(slot.model, actor, slot.slot_id))
    if join:
        early = SimpleNamespace()
        for other in (pending, {**envelope, "response_ref": {}}, {**envelope, "operation_id": "another-run"}):
            review_wave.return_review_call(early, collector, [other])
            assert early._last_review_slot_executions == {}
        review_wave.return_review_call(ctx, collector, [envelope])
    raw = parse_seat_answer(envelope, ["result"]).to_dict()
    plan = {"slot_id": slot.slot_id, "model": slot.model, "route": "agent_session", "parts": ["result"], "retrieves": True}
    facts = {"task_id": ctx.task_id, "root_task_id": ctx.task_id, "review_wave_id": request.retry_key,
             "triad_raw": [raw], "structured": {"rows": [plan], "started_ts": started},
             "slot_executions": ctx._last_review_slot_executions, "panel": {"pool": [slot.slot_id]}}
    wave = review_ledger.build_wave_record(facts, surface="result", drive_root=tmp_path)
    review_ledger.write_record(tmp_path, wave)
    record = load_record(tmp_path, wave.record_id)
    [seat] = record["rows"]
    assert (record["state"], seat["status"], seat["operation_id"]) == ("pending", "pending", actor["operation_id"])
    assert (seat["cost_kind"], seat["usd"]) == ("unknown" if cash is None else "measured", cash)
    panel = ledger_record_panel(record)
    [card] = panel["actors"]
    assert not card["quorum_contribution"] and card["parse_status"] == "awaiting"
    assert card["executions"] == [{"kind": "harness", "harness_id": "fake-review", "model": "fake-small"}]
    assert card["cost"] == {"kind": "unknown" if cash is None else "usd", "usd": cash}
    assert panel["cost"]["seats"]["subscription"] == 0 and panel["cost"]["usd"] == cash

    # The producer already saved its bill. This read can verify its run but cannot confirm a booking.
    observed = []

    def unconfirmed(root, task, invocation, gateway, detail):
        observed.append(invocation["run_id"])
        return None

    with monkeypatch.context() as busy:
        busy.setattr(review_session_usage, "record_observed_review_money", unconfirmed)
        reader = review_wave.review_call(ctx)
        replay = review_operation.collect_recorded_review_actor(
            tmp_path, task_id=ctx.task_id, surface=request.surface, row=raw, retry_key=request.retry_key, usage_ctx=reader)
    assert observed == [actor["usage"]["delegated_run_id"]]
    assert replay["operation_state"] == "in_flight" and not replay["quorum_contribution"]
    assert replay["usage"]["earlier_answer_read_pending"] and replay["usage"]["cost"] == cash
    assert replay["usage"]["verdict_provenance"] == actor["usage"]["verdict_provenance"]
    assert reader._last_review_slot_executions[slot.slot_id]["cost_kind"] == seat["cost_kind"]
    assert len(engine.start_requests) == len(usage_store.read_usage_records(tmp_path)) == 1 and not llm.calls

    def observe(incoming):
        return review_pause._settle_left_record(
            {"record_id": wave.record_id, "drive_root": str(tmp_path)}, [incoming], final=False)

    kept = observe(replay)
    [row] = kept["rows"]
    assert row["usage_ref"]["delegated_run_id"] == observed[0] and row["usd"] == cash
    assert kept["verdict"] == record["verdict"] and kept["state"] == "pending"
    assert observe(replay) == kept  # no new revision for the same observation
    other = {**replay, "usage": {**replay["usage"], "cost": 9.0, "cost_final": True, "cost_partial": False}}
    for stale in ({"operation_id": "older-operation"}, {"operation_id": ""}, {"review_wave_id": "another-wave"},
                  {"recovery_binding": {"operation_id": "older-operation"}}, {"usage": {"delegated_run_id": observed[0]}},
                  {"pending_invocation_id": "other-start"}, {"usage_ref": {"delegated_run_id": "other-run"}},
                  {"usage": {**other["usage"], "delegated_run_id": "another-run"}}):
        assert observe({**other, **stale}) == kept


@pytest.mark.parametrize("owed", ["final", "earlier", "worker-lost", "orphan", "booked-late", "booked-late-final"])
@pytest.mark.parametrize("cash", [.37, 0.0, None], ids=["paid", "paid-zero", "unpriced"])
def test_result_rejoins_keep_the_paid_execution_until_both_answers_are_read(
    tmp_path, monkeypatch, registered_review, cash, owed,
):
    """Exercise the delivery collector, the compact panel handback and the locked rewrite of the same record."""
    from unittest.mock import Mock

    from ouroboros import delegate_custody_usage, review_execution, review_operation
    from ouroboros.review_projection import ledger_record_panel
    from ouroboros.tools import review_result
    from ouroboros.tools.review_change import run_review_change
    from ouroboros.tools.review_collection import collect_change
    from tests._review_change_fixtures import _foreign_project
    from tests._review_session_route_shared import FakeLLM
    from tests._terminal_answer_pair import B_PATH, meta, transient
    from tests.review_pool_rosters import pool_roster, pool_seat, set_review_pool

    ctx, _project = _foreign_project(tmp_path, monkeypatch)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "required")
    engine, llm = registered_review, FakeLLM()
    set_review_pool(monkeypatch, pool_roster(pool_seat("critic", "fake-review=fake-small", kind="agent_session",
                                                        access="readonly", profile_id="requested")))
    telemetry = {"attempt_id": "a01", "harness_id": "fake-review", "observed_model": "fake-small"}
    if owed == "final":
        telemetry["profile_id"] = "observed"
    monkeypatch.setattr(FakeGateway, "telemetry", {"run_id": "run-1", "final_attempt_id": "a01", "attempts": [telemetry]})
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: tmp_path / "last.json")
    monkeypatch.setattr("ouroboros.tools.review.LLMClient", lambda: llm)
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    booked_late = owed in {"booked-late", "booked-late-final"}
    engine.errors[B_PATH if owed in {"final", "booked-late-final"} else "earlier"] = transient()
    money = {"cashKnowledge": "unknown"} if cash is None else {"cashKnowledge": "exact", "cashUsd": cash}
    engine.detail["attemptExecution"] = [{"attemptId": "a01", "creditAdmissions": [ADMISSION], "usageCost": money}]
    answer = "FINAL ANSWER: 2"
    subject = review_result.result_subject(ctx, None, governance_root=ctx.repo_dir, answer=answer)
    missed_poll = owed in {"worker-lost", "orphan"}
    if missed_poll:
        def before_first_read(_gateway, _custody, _root, _entry, run_id, _window):
            raise review_execution.ReviewPollUnavailable("No reply after the run started", run_id=run_id)

        monkeypatch.setattr(review_execution, "_poll_session_terminal", before_first_read)
    with monkeypatch.context() as initial:
        if booked_late:
            initial.setattr("ouroboros.usage_accounting.record_subscription_session", Mock(side_effect=OSError("ledger busy")))
        first = run_review_change(ctx, subject="result", answer=answer, _frozen_result=subject)
    record_id, operation = first["record_id"], first["rows"][0]["operation_id"]
    assert operation and first["state"] == "pending"

    def check(expected, *, state="pending", observed=True):
        record = load_record(ctx.drive_root, record_id)
        [seat] = record["rows"]
        assert (record["state"], seat["operation_id"]) == (state, operation)
        assert (seat["cost_kind"], seat["usd"], seat["cost_usd"]) == (
            "unknown" if expected is None else "measured", expected, expected)
        assert record["cost"] == {"usd": expected or 0.0, "unknown": expected is None}
        [card] = ledger_record_panel(record)["actors"]
        assert seat["requested"]["profile"] == "requested"
        assert seat["effective"]["profile"] == telemetry.get("profile_id", "")
        assert card["executions"] == ([{"kind": "harness", "harness_id": "fake-review", "model": "fake-small"}] if observed else [])
        assert card["cost"] == {"kind": "unknown" if expected is None else "usd", "usd": expected}
        assert card["quorum_contribution"] is (state == "settled")
        if state == "pending":
            assert (seat["status"], card["parse_status"]) == ("pending", "awaiting")
        elif owed == "final":
            assert seat["observed_model"] == "fake-small"

    def rejoin():
        delegate_custody._CUSTODY.clear()
        reader = replace(ctx)  # fresh attempt, same seat name already used by a different review
        reader._last_review_slot_executions = {"critic": {"cost_usd": 9.0, "cost_kind": "measured"}}
        joined = review_result._collect_running(reader, answer, record_id, subject)
        assert joined["record_id"] == record_id and joined["cost"] == {"usd": 0.0, "unknown": False}

    if missed_poll or booked_late:
        assert first["rows"][0]["usd"] is None and not usage_store.read_usage_records(ctx.drive_root)
        offline = Mock(side_effect=transient())
        with monkeypatch.context() as cold:
            if missed_poll:
                cold.setattr(review_operation, "controller_state", lambda *_a, **_kw: "dead")
            if owed == "orphan":
                [result] = delegate_custody.reconcile_orphaned_runs(ctx.drive_root, set(), gateway_factory=lambda: engine)
                assert result["ledger_recorded"] and result["run_id"] == "run-1"
                with monkeypatch.context() as silent:
                    silent.setattr(claudexor_daemon, "read_owned_gateway", offline)
                    with monkeypatch.context() as absent:
                        absent.setattr(review_operation, "read_review_producer_receipt", lambda *_a, **_kw: None)
                        read = collect_change(replace(ctx), first["review_reference"], read=True)
                    assert read["state"] == "pending" and read["cost"] == {"usd": 0.0, "unknown": False}
                    assert read["rows"][0]["usage_ref"]["delegated_run_id"] == "run-1"
                    check(cash, observed=False)
                    # The saved failed poll reappears. There is still no terminal read or answer.
                    attempt = load_state(ctx.drive_root).attempts[-1]
                    [row] = attempt.triad_raw_results
                    assert row["failure_code"] == "review_poll_unavailable"
                    actor = review_operation.collect_recorded_review_actor(
                        ctx.drive_root, task_id=ctx.task_id, surface="multi_model_review", row=row,
                        retry_key=attempt.review_retry_key)
                    assert actor["usage"]["cost"] == cash and actor["usage"]["cost_final"] is (cash is not None)
                    assert actor["operation_state"] == "in_flight" and not actor["quorum_contribution"]
                    offline.reset_mock()
            with monkeypatch.context() as lost:
                if owed == "worker-lost":
                    lost.setattr(review_operation, "read_review_producer_receipt", lambda *_a, **_kw: None)
                elif booked_late:
                    _, (_, producer, _) = review_operation.read_review_producer_receipt(ctx.drive_root, ctx.task_id, operation)
                    usage = producer["usage"]
                    assert usage["cost_partial"]
                    if owed == "booked-late-final":
                        assert not usage.get("earlier_answer_read_pending")
                    else:
                        assert usage["earlier_answer_read_pending"] and usage["settlement"]["ledger_recorded"] is False
                    check(None)
                    if owed == "booked-late-final":
                        telemetry["profile_id"] = "confirmed-later"  # absent from the receipt the offline read will replay
                read = collect_change(replace(ctx), first["review_reference"], read=True)
                assert read["state"] == "pending" and read["cost"] == {"usd": 0.0, "unknown": False}
                [booked] = usage_store.read_usage_records(ctx.drive_root)
                [row] = load_state(ctx.drive_root).attempts[-1].triad_raw_results
                assert row["operation_id"] == operation and row.get("cost_usd") is None
                assert read["rows"][0]["usage_ref"]["delegated_run_id"] == booked["run_id"]
                assert (booked["cost_usd"], booked["cost_final"]) == (cash, cash is not None)
                check(cash)
                cold.setattr(claudexor_daemon, "read_owned_gateway", offline)
                if booked_late:
                    # A missed observation must not re-publish the unbooked receipt through settle_from_collected.
                    reread = collect_change(replace(ctx), first["review_reference"], read=True)
                    assert reread["state"] == "pending" and reread["cost"] == {"usd": 0.0, "unknown": False}
                    offline.assert_called()
                    offline.reset_mock()
                    check(cash)
                rejoin()
                offline.assert_called()
                check(cash)
            # Finding the producer's original failed poll or unbooked receipt still gives no newer observation.
            offline.reset_mock()
            rejoin()
            offline.assert_called()
            assert usage_store.read_usage_records(ctx.drive_root) == [booked]
            check(cash)
    else:
        check(cash)
        for _ in range(2):
            rejoin()
            check(cash)
    if cash == .37:
        def unreadable(*_args, **_kw):
            raise OSError("the booked amount cannot be read now")

        with monkeypatch.context() as busy:
            busy.setattr(delegate_custody_usage, "_recorded_session_costs", unreadable)
            if booked_late:
                busy.setattr(claudexor_daemon, "read_owned_gateway", offline)
            rejoin()
            check(None)  # neither the old amount nor the engine's summary can fill a ledger gap
        read = collect_change(replace(ctx), first["review_reference"], read=True)
        assert read["state"] == "pending" and read["cost"] == {"usd": 0.0, "unknown": False}
        assert read["wave_cost"]["usd"] == cash
        check(cash)  # a reference read can see the producer's bill while the same answer is still owed
        rejoin()
        check(cash)
    engine.errors.clear()
    with monkeypatch.context() as final:
        if owed == "final":
            from pathlib import Path

            read_text = Path.read_text
            unavailable = Mock(side_effect=OSError("telemetry is busy while the final answer reads"))

            def read(path, *args, **kwargs):
                if path == engine.run_dir / "final" / "telemetry.yaml":
                    return unavailable()
                return read_text(path, *args, **kwargs)

            final.setattr(Path, "read_text", read)
        rejoin()
        if owed == "final":
            unavailable.assert_called()
    check(cash, state="settled")
    assert len(engine.start_requests) == len(usage_store.read_usage_records(ctx.drive_root)) == 1 and not llm.calls


def _defer_plan_answer(patch):
    get_run = FakeGateway.get_run

    def preview(self, run_id, **kw):
        detail = get_run(self, run_id, **kw)
        text = detail["primaryOutput"]["text"]
        detail["primaryOutput"] = {"path": "final/answer.txt", "text": text[:8], "bytes": len(text.encode()), "truncated": True}
        return detail

    patch.setattr(FakeGateway, "get_run", preview)
    patch.setattr(FakeGateway, "artifact_error", ClaudexorUnavailable("daemon_unreachable", "final not available"))


@pytest.mark.parametrize("case", ["exact", "partial", "unpriced"])
def test_plan_task_collects_a_paid_thread_turn_whose_202_was_lost(plan_session, lost_ack, start_workers, monkeypatch, case):
    from ouroboros.reviewer_slot_config import bind_reviewer_slot_record_id, reviewer_slot_last_executions

    h = plan_session
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: h.drive / "last.json")
    workers, _ = start_workers
    calls, lookups, accepted = lost_ack(threaded=True)
    _start_plan_with_lost_ack(h, workers, calls, monkeypatch)
    [(token, (thread, sent))] = calls
    assert sent["creditApproval"] == GRANT and thread == "thread-1"
    ask, pending = _participant(h)
    original = delegate_custody.invocation_record(h.drive, token)
    assert original["state"] == "pending" and original["request"]["_thread_id"] == thread
    assert pending["status"] == "pending" and pending["pending_invocation_id"] == token and pending["operation_id"]
    rid = accepted["runId"]
    _finish_locally(monkeypatch)
    before = len(lookups)
    plan_read(h.make_ctx())  # same plan's own read: a miss does not settle the seat or book a charge
    assert lookups[before:] == calls and _participant(h)[1]["status"] == "pending"
    assert delegate_custody.invocation_record(h.drive, token)["state"] == "pending" and _session_money(h.drive, rid) is None

    accepted["visible"] = True
    h.engine.fates[rid] = "answer"
    attempts = _money_detail(FakeGateway.get_run, monkeypatch, case=case, accepted=accepted)
    if case != "unpriced":
        from ouroboros.review_projection import ledger_record_panel

        before_reply = load_record(h.drive, ask["record_id"])
        with monkeypatch.context() as deferred:
            _defer_plan_answer(deferred)
            assert plan_read(h.make_ctx())[1].status == "ok"
            receipt = load_record(h.drive, ask["record_id"])
            [seat] = receipt["rows"]
            [card] = ledger_record_panel(receipt)["actors"]
            held = _participant(h)[1]
            assert (receipt["state"], seat["status"], held["status"]) == ("pending",) * 3
            assert not held.get("reply") and receipt["verdict"] == before_reply["verdict"] and not card["quorum_contribution"]
            assert (seat["operation_id"], seat["usage_ref"]["delegated_run_id"]) == (pending["operation_id"], rid)
            expected = .37 if case == "exact" else None
            assert (seat["usd"], seat["cost_usd"], held["cost"]) == (expected,) * 3
            assert card["cost"] == {"kind": "usd" if case == "exact" else "unknown", "usd": expected}
            assert plan_read(h.make_ctx())[1].status == "ok"
            assert load_record(h.drive, ask["record_id"]) == receipt
            _assert_collection(h.drive, accepted, token, case, attempts, "s2")
            if case == "exact":
                def unreadable(*_args, **_kw):
                    raise OSError("the recorded bill is unreadable")

                deferred.setattr("ouroboros.delegate_custody_usage._recorded_session_costs", unreadable)
                assert plan_read(h.make_ctx())[1].status == "ok"
                [gap] = load_record(h.drive, ask["record_id"])["rows"]
                assert (gap["status"], gap["cost_kind"], gap["usd"]) == ("pending", "unknown", None)
                assert _participant(h)[1]["cost"] is None
    reader = h.make_ctx()
    reader._last_review_slot_executions = {"s2": {"surface": "commit"}}
    reader._pending_review_context = {"commit": ""}
    _, read = plan_read(reader)
    final_ask, participant = _participant(h)
    assert read.status == "ok" and (final_ask["ask_id"], final_ask["record_id"]) == (ask["ask_id"], ask["record_id"])
    bind_reviewer_slot_record_id(reader._last_review_slot_executions, "other-commit")
    assert reader._last_review_slot_executions == {"s2": {"surface": "commit"}}
    assert reader._pending_review_context == {"commit": "", "plan": ""}
    last = reviewer_slot_last_executions()["s2"]
    assert (last["status"], last["review_record_id"]) == ("ok", ask["record_id"])
    assert participant["status"] == "answered" and participant["operation_id"] == pending["operation_id"]
    assert participant["reply"]["prose"] == "Looks sound to me."
    assert (participant["review_thread_id"], participant["review_turn_id"]) == (thread, f"turn-{rid}")
    assert participant["review_thread_receipt"]["run_id"] == rid
    assert load_record(h.drive, ask["record_id"])["state"] == "settled"
    recorded = _assert_collection(h.drive, accepted, token, case, attempts, "s2")
    assert lookups[before:] == calls * 2 and len(calls) == len(h.engine.threads) == 1
    _, reread = plan_read(h.make_ctx())
    assert reread.status == "ok" and _participant(h)[1] == participant
    assert reviewer_slot_last_executions()["s2"] == last
    assert lookups[before:] == calls * 2 and len(calls) == len(h.engine.threads) == 1
    assert _assert_collection(h.drive, accepted, token, case, attempts, "s2") == recorded


@pytest.mark.parametrize("refused", ["pending-ledger", "pending-plan", "final-ledger"])
def test_plan_final_with_unread_bill_keeps_both_prices_unknown(plan_session, lost_ack, start_workers, monkeypatch, refused):
    from unittest.mock import Mock

    from ouroboros import plan_record, review_ledger
    from ouroboros.store import StoreBusy

    h = plan_session
    monkeypatch.setattr("ouroboros.reviewer_slot_config._last_execution_path", lambda: h.drive / "last.json")
    calls, _, accepted = lost_ack(threaded=True)
    _start_plan_with_lost_ack(h, start_workers[0], calls, monkeypatch)
    ask, pending = _participant(h)
    _finish_locally(monkeypatch)
    accepted["visible"] = True
    h.engine.fates[accepted["runId"]] = "answer"
    attempts = _money_detail(FakeGateway.get_run, monkeypatch, case="exact", accepted=accepted)

    def ledger_seat():
        return load_record(h.drive, ask["record_id"])["rows"][0]

    busy = Mock(side_effect=StoreBusy("one projection refused the write"))
    with monkeypatch.context() as first:
        _defer_plan_answer(first)
        if refused == "pending-ledger":
            first.setattr(review_ledger, "revise_record", busy)
        if refused == "pending-plan":
            first.setattr(plan_record, "update_participant", busy)
        assert plan_read(h.make_ctx())[1].status == "ok"
    assert ledger_seat()["usd"] == (None if refused == "pending-ledger" else .37)
    assert _participant(h)[1].get("cost") == (None if refused == "pending-plan" else .37)

    unread = Mock(side_effect=OSError("bill busy"))
    with monkeypatch.context() as final:
        final.setattr("ouroboros.delegate_custody_usage._recorded_session_costs", unread)
        if refused == "final-ledger":
            final.setattr(review_ledger, "revise_record", busy)
        assert plan_read(h.make_ctx())[1].status == "ok"
    busy.assert_called_once()
    unread.assert_called()
    _, linked = _participant(h)
    assert (linked["operation_id"], linked["status"], linked["reply"]["prose"]) == (
        pending["operation_id"], "answered", "Looks sound to me.")
    assert (linked["cost_kind"], linked["cost"], linked["cost_usd"]) == ("unknown", None, None)
    if refused == "final-ledger":
        assert linked["ledger_owed"] and ledger_seat()["usd"] == .37
        assert plan_read(h.make_ctx())[1].status == "ok"
        assert _participant(h)[1] == {**linked, "ledger_owed": False}
    seat = ledger_seat()
    assert (seat["status"], seat["cost_kind"], seat["usd"], seat["cost_usd"]) == ("responded", "unknown", None, None)
    assert len(calls) == 1
    _assert_collection(h.drive, accepted, calls[0][0], "exact", attempts, "s2")


@pytest.mark.parametrize(("phase", "outcome"), [
    ("before-stamp", "clear"), ("before-create", "clear"), ("before-create", "busy"),
    ("before-create", "stopped"), ("before-create", "money"), ("after-money", "busy"),
])
def test_fresh_plan_credit_reads_through_short_store_contention(
    plan_session, lost_ack, start_workers, monkeypatch, phase, outcome,
):
    """Exercise a PERSIST writer and the strict reader's wait budget, without measuring a wait."""
    import sqlite3

    from ouroboros import review_session_custody, store
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.task_results import write_task_result
    from tests.test_producer_wake_contention import busy_store

    h = plan_session
    calls, lookups, _ = lost_ack(threaded=True)
    path = store.store_path(h.drive)
    journal = store._journal_mode
    monkeypatch.setattr(store, "_journal_mode", lambda p, tier: "PERSIST" if p.parent == path.parent
                        and (p == path or p.name.startswith(path.name + ".import-")) else journal(p, tier))
    check, connect = review_session_custody.require_fresh_credit_review_controls, store.connection
    require_credit = review_session_custody.require_review_credit
    returned, tokens, budgets = Event(), [], []
    allowed, writer, reader = True, None, None

    def connection(candidate, *args, **kwargs):
        nonlocal allowed, writer
        if writer is not None and get_ident() == reader and candidate == path and not budgets:
            budgets.append(store.bounded_wait(kwargs["wait_sec"]))
            if budgets[0] > 0 and outcome != "busy":
                # Release before the real connect, so clear cases prove a bounded allowance, not elapsed lock wait.
                writer.close()
                writer = None
                if outcome == "stopped":
                    write_task_result(h.drive, "task-1", "cancelled")
                elif outcome == "money":
                    allowed = False
        return connect(candidate, *args, **kwargs)  # never substitute a successful read

    def contend(invocation, source, request, *, before_stamp=False, **kw):
        nonlocal reader, writer
        if before_stamp != (phase == "before-stamp"):
            return check(invocation, source, request, before_stamp=before_stamp, **kw)
        assert returned.wait(10), "the Plan caller did not release its dispatch barrier"
        _, seat = _participant(h)
        token = seat["pending_invocation_id"]
        saved = delegate_custody.invocation_record(h.drive, token)
        assert not callable(invocation.dispatch_stamp) and saved["state"] == "pending" and not calls
        assert saved["request"]["creditApproval"] == GRANT
        tokens.append(token)
        with monkeypatch.context() as cut, ExitStack() as stack:
            reader = get_ident()
            if phase == "after-money":
                def lock_after_credit(*args, **kwargs):
                    nonlocal writer
                    require_credit(*args, **kwargs)
                    if get_ident() == reader:
                        # The first Stop read has passed. Keep the real writer busy through the last read,
                        # then close on unwind so the unsent START can be durably closed.
                        db = sqlite3.connect(path, timeout=0, isolation_level=None)
                        stack.callback(db.close)
                        assert db.execute("PRAGMA journal_mode = PERSIST").fetchone() == ("persist",)
                        db.execute("BEGIN EXCLUSIVE")
                        writer = stack

                cut.setattr(review_session_custody, "require_review_credit", lock_after_credit)
            else:
                stack.enter_context(busy_store(h.drive, exclusive=True))
                writer = stack
            try:
                return check(invocation, source, request, before_stamp=before_stamp, **kw)
            finally:
                writer = None

    monkeypatch.setattr(store, "connection", connection)
    monkeypatch.setattr(review_session_custody, "require_fresh_credit_review_controls", contend)
    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", lambda *_a, **_kw: allowed)
    try:
        plan_write(h.make_ctx(), ask=["s2"])
    finally:
        returned.set()
    [worker] = start_workers[0].values()
    worker.result(timeout=10)
    [token], [budget] = tokens, budgets
    assert not lookups
    if phase == "after-money":
        assert budget == 0
    else:
        assert 0 < budget <= ACQUISITION_SLICE_SEC
    saved = delegate_custody.invocation_record(h.drive, token)
    if outcome == "clear":
        [(key, (thread, wire))] = calls
        assert (key, thread, wire["creditApproval"]) == (token, "thread-1", GRANT)
        assert saved["state"] == "pending" and saved["request"]["_thread_id"] == thread
    else:
        assert not calls and saved["state"] == "failed_definite"
        if outcome != "stopped":  # cancelling the Plan owner can prevent projection of this already-closed start
            expected = "stop_unreadable" if outcome == "busy" else "credit_dispatch_not_admitted"
            assert _participant(h)[1]["failure_code"] == expected
        if phase == "after-money":
            with store.open_store(h.drive, write=False) as txn:
                failure = txn.get_row("custody_refused", token)["failure"]
            assert failure["type"] == delegate_custody.START_FAILED and failure["definite"] is True
            assert (failure["invocation_id"], failure["task_id"], failure["slot_id"], failure["reason"]) == (
                token, "task-1", "s2", "stop_unreadable")
            assert not (failure.get("start_sent") or failure.get("run_id") or saved.get("run_id"))
            _, seat = _participant(h)
            assert seat["operation_state"] == "not_dispatched" and not seat.get("pending_invocation_id")
            plan_read(h.make_ctx())
            _, reread = _participant(h)
            assert (reread["operation_id"], reread["operation_state"], reread["failure_code"]) == (
                seat["operation_id"], "not_dispatched", "stop_unreadable")
            assert not calls and not lookups and not reread.get("pending_invocation_id")


def _defer_earlier_answer(monkeypatch, rid):
    """The final has one advisory finding, so the earlier report is still needed before the seat can vote."""
    import json

    from tests._terminal_answer_pair import ANNOUNCED, B_PATH, LABEL, meta, transient

    read_run, catalog, ready = FakeGateway.get_run, FakeGateway.operations, Event()
    final = FakeGateway.run_dir / "final"
    final.mkdir(parents=True, exist_ok=True)
    (final / "telemetry.yaml").write_text(json.dumps({
        "run_id": rid, "final_attempt_id": "a01",
        "attempts": [{"attempt_id": "a01", "harness_id": "fake-review", "observed_model": "actual-model",
                      "profile_id": "actual-profile"}],
    }), encoding="utf-8")

    def detail(self, run_id, **kwargs):
        result = read_run(self, run_id, **kwargs)
        result["summary"]["runDir"] = str(FakeGateway.run_dir)
        answer = json.loads(result["primaryOutput"]["text"])
        answer.update(change=[LABEL], change_clean=False)
        result["primaryOutput"] = meta(B_PATH, json.dumps(answer))
        return result

    def earlier(self, run_id, **kwargs):
        if not ready.is_set():
            raise transient("the earlier answer")
        return detail(self, run_id, **kwargs)

    monkeypatch.setattr(FakeGateway, "get_run", detail)
    monkeypatch.setattr(FakeGateway, "operations", lambda self, **kw: [*catalog(self, **kw), *ANNOUNCED])
    monkeypatch.setattr(FakeGateway, "get_run_with_earlier_output", earlier, raising=False)
    return ready


@pytest.mark.parametrize(("case", "author_leaves"), [("exact", False), ("partial", False), ("unpriced", False),
                                                    ("exact", True)], ids=["exact", "partial", "unpriced", "mail"])
def test_change_reference_collects_a_paid_start_and_its_money_without_repurchase(
    stopped_wave, lost_ack, start_workers, monkeypatch, case, author_leaves,
):
    a = stopped_wave
    workers, on_finish = start_workers
    session = "ouroboros-review-multi_model_review-second"
    session_done = Event()
    on_finish[session] = lambda _: session_done.set()
    chat = a.reviewer.chat

    def chat_after_session(*args, **kwargs):
        # The sibling API seat must not pay the wave first and hide a checkpoint that requires it.
        assert session_done.wait(10), "session worker did not finish before the sibling API send"
        return chat(*args, **kwargs)

    monkeypatch.setattr(a.reviewer, "chat", chat_after_session)
    payment = []

    def observe_start_cut(*, at_post):
        [attempt] = load_state(a.data).filter_attempts(task_id=a.ctx.task_id, tool_name="review_change")
        [seat] = [row for row in attempt.triad_raw_results if row["slot_id"] == "second"]
        pending = seat["pending_invocation_id"]
        original = delegate_custody.invocation_record(a.data, pending)
        payment.append((at_post, attempt.paid, seat["operation_id"], pending))
        assert original["state"] == "pending" and original["request"]["creditApproval"] == GRANT
        return pending

    def observe_admission(*args, **kwargs):
        observe_start_cut(at_post=False)
        return True

    def observe_post(token):
        assert observe_start_cut(at_post=True) == token

    calls, lookups, accepted = lost_ack(threaded=False, before_post=observe_post)
    monkeypatch.setattr(claudexor_credit_dispatch, "paid_dispatch_allowed", observe_admission)
    a.engine.fates["run-1"] = "answer"
    if author_leaves:
        preparing, release, notice_done = Event(), Event(), Event()
        subscribe = review_pause.notify_when_settled

        def subscribe_to_notice(rows, notify, **kwargs):
            def observe_notice(unknown):
                notify(unknown)
                notice_done.set()

            return subscribe(rows, observe_notice, **kwargs)

        monkeypatch.setattr(review_pause, "notify_when_settled", subscribe_to_notice)

        def grant_after_mail(*args, **kwargs):
            preparing.set()
            assert release.wait(10), "author did not return to mail before grant read"
            return deepcopy(GRANT)

        monkeypatch.setattr(claudexor_credit_dispatch, "approval_for_send", grant_after_mail)
        outcome = {}
        author_call = _change(a, outcome, **INDEX_REVIEW)
        try:
            assert preparing.wait(10), outcome
            write_owner_message(a.data, "I'll read the review later.", a.ctx.task_id)
            _join(author_call)
            first = _review_json(outcome["result"])
            assert first["state"] == "pending" and not calls
            [attempt] = load_state(a.data).filter_attempts(task_id=a.ctx.task_id, tool_name="review_change")
            [seat] = [row for row in attempt.triad_raw_results if row["slot_id"] == "second"]
            assert not attempt.paid and seat["operation_state"] == "pending_dispatch", seat
            drain_owner_entries(a.data, a.ctx.task_id, a.ctx._loop_mailbox_seen_ids, 1)
        finally:
            release.set()
    else:
        first = _wave(a)
    reference = first["review_reference"]
    record_id = _record_id(reference)
    _assert_lost_start_finished(workers, session, calls, lambda: _seat(a, record_id))
    if author_leaves:
        # The mail-left notice also collects the roster. Let that independent read finish while
        # acceptance is still hidden, before measuring the explicit reference's lookups.
        assert notice_done.wait(60), "the mail-left review notice did not finish"
    op = _seat(a, record_id)["operation_id"]
    [(token, (sent,))] = calls
    assert payment == [(False, False, op, token), (False, True, op, token), (True, True, op, token)]
    assert sent["creditApproval"] == GRANT and delegate_custody.invocation_record(a.data, token)["state"] == "pending"
    rid = accepted["runId"]
    _finish_locally(monkeypatch)
    before = len(lookups)
    missed = change_read(a, review_reference=reference)
    assert missed["state"] == "pending" and lookups[before:] == calls
    assert _seat(a, record_id)["operation_id"] == op and _session_money(a.data, rid) is None

    accepted["visible"] = True
    attempts = _money_detail(FakeGateway.get_run, monkeypatch, case=case, accepted=accepted)
    if case == "exact":
        def wrong_terminal(self, run_id, **kw):
            own = a.engine.detail(self, run_id)
            return {**own, "summary": {**own["summary"], "runId": "run-of-another-seat", "spendUsd": 300}}

        with monkeypatch.context() as wrong:
            wrong.setattr(FakeGateway, "get_run", wrong_terminal)
            deferred = change_read(a, review_reference=reference)
        assert deferred["state"] == "pending" and _session_money(a.data, rid) is None
        assert delegate_custody.invocation_record(a.data, token)["run_id"] == rid  # the lookup bound; this detail did not
    if author_leaves:
        from ouroboros.review_projection import ledger_record_panel

        ready = _defer_earlier_answer(monkeypatch, rid)
        before_read = load_record(a.data, record_id)
        for _ in range(2):
            read = change_read(a, review_reference=reference, read=True)
            record = load_record(a.data, record_id)
            assert record["state"] == read["state"] == "pending"
            assert record["verdict"] == before_read["verdict"] and read["per_row"]["second"] == "pending"
            assert read["cost"] == {"usd": 0.0, "unknown": False}
            assert read["wave_cost"]["usd"] == record["cost"]["usd"] == round(before_read["cost"]["usd"] + .37, 6)
            for rows in (read["rows"], record["rows"]):
                seat = next(row for row in rows if row["seat_id"] == "second")
                assert (seat["operation_id"], seat["usage_ref"]["delegated_run_id"]) == (op, rid)
                assert (seat["cost_kind"], seat["usd"], seat["cost_usd"]) == ("measured", .37, .37)
                assert seat["effective"]["profile"] == "actual-profile"
                assert seat["physical_dispatch_observed"] and not seat["parts_answered"]
            card = next(row for row in ledger_record_panel(record)["actors"] if row["slot_id"] == "second")
            assert card["cost"] == {"kind": "usd", "usd": .37} and not card["quorum_contribution"]
            assert card["executions"] == [{"kind": "harness", "harness_id": "fake-review", "model": "actual-model"}]
            _assert_collection(a.data, accepted, token, case, attempts, "second")
        ready.set()
    final = change_read(a, review_reference=reference)
    row = _seat(a, record_id)
    assert final["state"] == "settled" and SESSION_ANSWER in str(final)
    assert (row["status"], row["operation_id"]) == ("responded", op)
    assert final["code_review_allowance"]["paid"] == 1 and final["cost"] == {"usd": 0.0, "unknown": False}
    recorded = _assert_collection(a.data, accepted, token, case, attempts, "second")
    change_read(a, review_reference=reference, read=True)
    assert lookups[before:] == calls * 2 and len(calls) == 1
    assert _assert_collection(a.data, accepted, token, case, attempts, "second") == recorded


@pytest.mark.parametrize("first_read", ["ready", "start-body-busy", "receipt-lost-offline", "daemon-offline", "lookup-offline", "binding-busy",
                                        "not-found", "refused", "unsupported", "foreign-handshake", "foreign-receipt"])
def test_ended_change_collects_accepted_credit_start_without_a_reference_read(stopped_wave, lost_ack, start_workers,
                                                                            monkeypatch, first_read):
    from ouroboros.late_review_marks import replay_owed_late_reviews
    from ouroboros.task_results import write_task_result

    a = stopped_wave
    calls, lookups, accepted = lost_ack(threaded=False)
    a.engine.fates["run-1"] = "answer"
    record_id = _record_id(_wave(a)["review_reference"])
    _assert_lost_start_finished(start_workers[0], "ouroboros-review-multi_model_review-second", calls, lambda: _seat(a, record_id))
    [(token, _)] = calls
    _finish_locally(monkeypatch)
    before = len(lookups)
    accepted["visible"] = first_read != "not-found"
    attempts = _money_detail(FakeGateway.get_run, monkeypatch, case="exact", accepted=accepted)
    write_task_result(a.data, a.ctx.task_id, "completed", chat_id=1, result="The author ended.")

    no_lookup = {"start-body-busy", "receipt-lost-offline", "daemon-offline", "unsupported", "foreign-handshake"}
    repeated = first_read in {"receipt-lost-offline", "daemon-offline"}  # one unchanged request, engine down
    lookup = FakeGateway.lookup_run
    from ouroboros import delegate_invocation, observability, review_state_custody

    op = _seat(a, record_id)["operation_id"]
    start_ref = delegate_invocation.snapshot(a.data, [token])[token][0]["request"]["request_ref"]
    # The lookup-only receipt its worker kept beside that START (lost with it in the receipt-lost variants).
    receipt_ref = (observability.read_call_manifest(a.data, task_id=a.ctx.task_id, call_id=f"{op}_error")[0]["full_payload_ref"]
                   if first_read == "daemon-offline" else None)
    read_blob, start_reads, receipt_reads, offline_attaches, lookup_attaches = observability.read_blob_ref, [], [], [], []
    lookup_start = review_state_custody.lookup_recorded_continuation_start

    def counted(root, ref, **kwargs):
        start_reads.extend([ref] if ref == start_ref else [])
        receipt_reads.extend([ref] if receipt_ref and ref == receipt_ref else [])
        return read_blob(root, ref, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", counted)

    def observed_lookup(*args, **kwargs):  # every argument passes through; it notes the attachments one lookup tried
        tried = len(offline_attaches)
        try:
            return lookup_start(*args, **kwargs)
        finally:
            lookup_attaches.append(len(offline_attaches) - tried)

    def read(self, *args, **kwargs):
        reply = lookup(self, *args, **kwargs)  # records the exact key and body even when the reply is unavailable
        if first_read == "lookup-offline":
            raise ClaudexorUnavailable("http_503", "lookup temporarily unavailable", status_code=503)
        if first_read == "refused":
            raise ClaudexorUnavailable("lookup_conflict", "lookup definitely refused", status_code=409)
        return {**reply, "storeId": "another-store"}

    def offline_gateway(**kwargs):
        offline_attaches.append(kwargs)
        raise ClaudexorUnavailable("daemon_unreachable", "review engine is temporarily down")

    def busy_binding(*args, **kwargs):
        from ouroboros.store import StoreBusy

        raise StoreBusy("the accepted run's STARTED write did not land")

    def early_detail(*args, **kwargs):
        pytest.fail("no detail or money read before the original run is durably bound")

    with monkeypatch.context() as fault:
        if first_read in {"start-body-busy", "receipt-lost-offline"}:
            # A crash lost the START acknowledgement AND the producer receipt, not the raw envelope's address.
            for suffix in ("response", "error"):
                observability.call_manifest_path(a.data, a.ctx.task_id, f"{op}_{suffix}").unlink(missing_ok=True)
        if first_read == "start-body-busy":
            from ouroboros.evidence_packs import EvidenceUnavailable

            def busy_start(root, ref, **kwargs):
                if ref == start_ref:
                    raise EvidenceUnavailable("the retained START envelope is temporarily busy", reason="busy")
                return counted(root, ref, **kwargs)

            fault.setattr(observability, "read_blob_ref", busy_start)
        if first_read in {"daemon-offline", "receipt-lost-offline"}:
            fault.setattr(claudexor_daemon, "read_owned_gateway", offline_gateway)
        if first_read in {"lookup-offline", "refused", "foreign-receipt"}:
            fault.setattr(FakeGateway, "lookup_run", read)
        if first_read == "binding-busy":
            fault.setattr(delegate_custody, "record_started", busy_binding)
        if first_read == "unsupported":
            fault.setattr(FakeGateway, "operations", lambda self, **kw: [])
        if first_read == "foreign-handshake":
            fault.setattr(FakeGateway, "store_identity", "another-store")
        if first_read != "ready":
            fault.setattr(FakeGateway, "get_run", early_detail)
        if repeated:
            fault.setattr(review_state_custody, "lookup_recorded_continuation_start", observed_lookup)
        passes, pass_reads, pass_receipts = (3 if repeated else 1), [], []
        for _ in range(passes):
            reads, receipts = len(start_reads), len(receipt_reads)
            report = replay_owed_late_reviews(a.data)
            pass_reads.append(len(start_reads) - reads)
            pass_receipts.append(len(receipt_reads) - receipts)
        if repeated:
            # Every pass tried its one attachment; only the first read the START envelope. The zeros need the caller
            # to hand its pass's record to the lookup (``known=record``, the review_operation call-site patch), and a
            # kept lookup-only receipt read once: its verified seat and its start's credit gate stay in the same wait.
            assert lookup_attaches == [1] * passes, lookup_attaches
            assert pass_reads == [1, 0, 0], pass_reads
            assert pass_receipts == ([1, 0, 0] if receipt_ref else [0] * passes), pass_receipts
        initial_lookups = [] if first_read in no_lookup else calls
        assert lookups[before:] == initial_lookups
        if first_read != "ready":
            assert (report["waiting"], report["settled"], report["failed"]) == (1, 0, 0), report
            assert load_record(a.data, record_id)["state"] == "pending"
            assert delegate_custody.invocation_record(a.data, token)["state"] == "pending"
            assert _session_money(a.data, accepted["runId"]) is None

    expected_lookups = initial_lookups
    if first_read != "ready":
        accepted["visible"] = True
        reads = len(start_reads)
        replay_owed_late_reviews(a.data)  # the next ordinary reconcile, not a second create or an author read
        assert not repeated or len(start_reads) > reads, "a returned engine's lookup reads it whole"
        expected_lookups = initial_lookups + calls
    seat = _seat(a, record_id)
    assert seat["status"] == "responded" and lookups[before:] == expected_lookups, (seat, lookups)
    assert load_record(a.data, record_id)["state"] == "settled"
    _assert_collection(a.data, accepted, token, "exact", attempts, "second")
    replay_owed_late_reviews(a.data)
    assert lookups[before:] == expected_lookups and len(calls) == 1


@pytest.mark.parametrize("supported", [True, False], ids=["paced", "unsupported-rests"])
def test_ended_plan_credit_lookup_retries_only_addressed_owed_operation(plan_session, lost_ack, start_workers, monkeypatch, supported):
    from ouroboros import maintenance, plan_collection_job as job, store
    from tests.test_late_review_marks import _end, _plan_marks

    h = plan_session
    calls, lookups, accepted = lost_ack(threaded=True)
    _start_plan_with_lost_ack(h, start_workers[0], calls, monkeypatch)
    ask, seat = _participant(h)
    [(token, (thread, _))] = calls
    _finish_locally(monkeypatch)
    if not supported:
        monkeypatch.setattr(FakeGateway, "operations", lambda self, **kw: [])
    _end(h)
    clock = [1_000.0]
    monkeypatch.setattr(job, "_now", lambda: clock[0])
    before = len(lookups)
    assert maintenance.run_job(h.drive, job.JOB) == {"state": "done", "items": 0}
    assert _participant(h)[1]["status"] == "pending" and not _plan_marks(h.drive)
    assert maintenance.run_job(h.drive, job.JOB) is None
    clock[0] += job.CREDIT_RECHECK_SEC
    if not supported:
        assert maintenance.run_job(h.drive, job.JOB) is None and lookups[before:] == []
        assert delegate_custody.invocation_record(h.drive, token)["state"] == "pending"
        return
    assert lookups[before:] == calls
    with store.open_store(h.drive, write=False) as txn:
        assert txn.get_row(job.CHANGED, "task-1")["credit_operations"] == [seat["operation_id"]]

    h.engine.fates[accepted["runId"]] = "answer"
    accepted["visible"] = True
    attempts = _money_detail(FakeGateway.get_run, monkeypatch, case="exact", accepted=accepted)
    assert maintenance.run_job(h.drive, job.JOB) == {"state": "done", "items": 1}
    final = _participant(h)[1]
    assert (final["status"], final["operation_id"], final["review_thread_id"]) == ("answered", seat["operation_id"], thread)
    assert len(_plan_marks(h.drive)) == 1 and load_record(h.drive, ask["record_id"])["state"] == "settled"
    recorded = _assert_collection(h.drive, accepted, token, "exact", attempts, "s2")
    clock[0] += job.CREDIT_RECHECK_SEC
    assert maintenance.run_job(h.drive, job.JOB) is None and lookups[before:] == calls * 2 and len(calls) == 1
    assert _assert_collection(h.drive, accepted, token, "exact", attempts, "s2") == recorded


def _reserve_credit_change_wave(root, actor, *, repo_key="/repo", owner_session="original-server"):
    import os

    from ouroboros import review_ledger
    from ouroboros.review_state import CommitAttemptRecord, update_state
    from tests.test_review_ledger import _facts, _plan, _raw

    repo = dict(task_id=actor["task_id"], repo_key=repo_key, tool_name="review_change", attempt=1)
    ledger = review_ledger.build_wave_record(_facts([
        _raw(actor["slot_id"], "gpt-test", "pending", operation_id=actor["operation_id"],
             operation_state="in_flight", late_result_pending=True, cost_usd=None),
    ], rows=[_plan(actor["slot_id"], "gpt-test", route="agent_session")], task_id=actor["task_id"], pending=True),
        surface="change", drive_root=root)
    review_ledger.write_record(root, ledger)
    reservation = CommitAttemptRecord(
        **repo, ts="2026-12-15T16:00:00+00:00", commit_message="test", status="reviewing", phase="review",
        root_task_id=actor["root_task_id"], review_retry_key="wave", review_owner_pid=os.getpid(),
        review_owner_session_id=owner_session, review_record_id=ledger.record_id, triad_raw_results=[{
            "slot_id": actor["slot_id"], "operation_id": actor["operation_id"], "operation_state": "in_flight", "model": "gpt-test",
        }],
    )
    update_state(root, lambda state: state.record_attempt(reservation))
    return repo, ledger, reservation


@pytest.mark.parametrize("case", ["exact", "sibling-paid", "producer-unreadable", "previous-owner", "entered", "bound"])
def test_dead_review_owner_recovers_credit_start_before_roster_checkpoint(credit_engine, monkeypatch, case):
    from types import SimpleNamespace

    from ouroboros import observability, platform_layer, review_execution, review_operation, store
    from ouroboros.process_custody import current_custody_session_id
    from ouroboros.review_dispatch import ReviewPaidStamp, reserve_review_roster
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths as reconcile
    from ouroboros.review_state import update_state
    from tests.test_credit_session_flow import _approval, _review, _review_invocation, _scope

    class OwnerDied(BaseException):
        pass

    engine = credit_engine
    original = _review_invocation(threaded=False)
    actor = dict(task_id=original.task_id, root_task_id="t-root", surface="multi_model_review",
                 slot_id=original.slot_id, operation_id=original.operation_id)
    ctx = SimpleNamespace(task_id=original.task_id, drive_root=engine.root)

    def reserve():
        _, ctx.ledger, ctx.reservation = _reserve_credit_change_wave(
            engine.root, actor, repo_key=str(engine.repo), owner_session=current_custody_session_id())

    def must_not_stamp():
        pytest.fail("worker death cut off this seat before the paid stamp")

    ctx._review_paid_stamp = ReviewPaidStamp(must_not_stamp, fail_closed=True, reserve=reserve)
    reserve_review_roster(ctx)
    call = review_wave.review_call(ctx)
    assert call._review_paid_stamp.reserve is None
    ledger, reservation = ctx.ledger, ctx.reservation
    pid = reservation.review_owner_pid
    checked = []

    def settle(owner):  # this process plays the owner and lives on: the row has to name a number that nobody has
        nobodys, gone = 880201, platform_layer.pid_provably_gone
        with monkeypatch.context() as death:
            death.setattr(review_operation, "attempt_owner_controller", lambda _row: {"pid": nobodys, "session": ""})
            death.setattr(platform_layer, "pid_provably_gone", lambda asked: asked == nobodys or gone(asked))
            return reconcile(engine.root, {owner})["reconciled"]

    def checkpoint(token):
        # The real review transport has published START; its checkpoint writer has not run even once.
        [attempt] = load_state(engine.root).attempts
        [seat] = attempt.triad_raw_results
        assert not attempt.paid and not {"prepaid_credit_checkpoint", "pending_invocation_id"} & seat.keys()
        start = delegate_custody.invocation_record(engine.root, token)
        assert start["state"] == "pending" and start["request"]["creditApproval"] == _approval()
        assert start["review_prepaid_owner"] == {"pid": pid, "session": reservation.review_owner_session_id}
        if case == "sibling-paid":
            def stamp(state):
                state.attempts[0].paid = True

            update_state(engine.root, stamp)
        elif case == "producer-unreadable":
            unread = observability.call_manifest_path(engine.root, actor["task_id"], f"{actor['operation_id']}_error")
            unread.parent.mkdir(parents=True, exist_ok=True)
            unread.write_text("{incomplete", encoding="utf-8")
        elif case == "previous-owner":
            def rebind(state):
                state.attempts[0].review_owner_session_id = "another-generation"

            update_state(engine.root, rebind)
        elif case == "entered":
            assert delegate_custody.emit(engine.root, delegate_custody.START_HANDOFF,
                                         {"invocation_id": token, "task_id": actor["task_id"]})
        elif case == "bound":
            assert delegate_custody.record_started(engine.root, delegate_custody.RunCustody(
                run_id="already-accepted", invocation_id=token, task_id=actor["task_id"],
            ))
        assert not settle(pid + 1)
        settle(pid)
        [attempt] = load_state(engine.root).attempts
        [seat] = attempt.triad_raw_results
        state = delegate_custody.invocation_record(engine.root, token)["state"]
        wave = load_record(engine.root, ledger.record_id)
        if case == "exact":
            assert (state, attempt.paid, attempt.late_result_pending) == ("failed_definite", False, False)
            assert seat["failure_code"] == "review_owner_ended_before_paid_start"
            assert (seat["operation_state"], seat["cost_usd"]) == ("not_dispatched", 0.0)
            assert (wave["state"], wave["verdict"]["aggregate"]) == ("settled", "NOT_DISPATCHED")
            with store.open_store(engine.root, write=False) as txn:
                assert txn.get_row("custody_refused", token)["failure"]["type"] == delegate_custody.START_UNSENT
            assert not settle(pid)
        else:
            assert state == ("started" if case == "bound" else "pending")
            assert seat["pending_invocation_id"] == token and attempt.late_result_pending and wave["state"] == "pending"
        checked.append(token)
        raise OwnerDied()

    # A dead sender never runs its in-process unwind. Only the death reducer can close this START.
    monkeypatch.setattr(review_execution, "settle_unbound_review_start", lambda *_a, **_kw: False)
    invocation = replace(original, surface=actor["surface"], pending_invocation_checkpoint=checkpoint,
                         dispatch_stamp=call._review_paid_stamp)
    with _scope(engine, original.task_id), pytest.raises(OwnerDied):
        _review(engine, invocation)
    assert len(checked) == 1 and not engine.posts and not engine.lookups


@pytest.mark.parametrize("case", ["exact", "mail-first", "checkpoint-first", "producer", "producer-unreadable",
                                  "producer-missing-body", "producer-packed-body", "producer-ref-missing", "sibling-paid", "legacy",
                                  "handoff-entered", "different-token", "bound"])
def test_dead_review_owner_closes_only_their_exact_prepaid_credit_checkpoint(tmp_path, monkeypatch, case):
    from types import SimpleNamespace

    from ouroboros import observability
    from ouroboros.review_custody import _ACTIVE
    from ouroboros.review_owner_custody import reconcile_review_custody_after_confirmed_process_deaths
    from ouroboros.review_seat_outcome import read_review_producer_receipt
    from ouroboros.review_state import checkpoint_pending_review_invocation, update_state
    from ouroboros.usage_accounting import UsageScope, usage_scope

    token = "pending-credit-start"
    actor = dict(task_id="reviewer-owner", root_task_id="reviewer-tree", surface="multi_model_review",
                 slot_id="seat", operation_id="fresh-review-operation")
    old_pid = 4_194_301
    repo, ledger, reservation = _reserve_credit_change_wave(tmp_path, actor)
    departed = None
    if case in {"mail-first", "checkpoint-first"} or case.startswith("producer"):
        source = observability.persist_call(tmp_path, task_id=actor["task_id"], call_id="waiter-error", call_type="review_error",
                                           payload={"error": "the author left only its own wait"}, manifest={"synthetic": True})
        departed = replace(reservation, status="reviewing", phase="late_wait", late_result_pending=True,
                           triad_raw_results=[{**reservation.triad_raw_results[0], "operation_state": "pending_dispatch",
                               "status": "error", "error": "the author left only its own wait", "late_result_pending": True,
                               "response_ref": source, "outcome": {"status": "pending"}, "transport_status": "awaiting",
                               "usage": {"author_left_for": review_pause.ADDRESSED_EVENT}}])
    if case == "mail-first":
        update_state(tmp_path, lambda state: state.record_attempt(departed))

    with usage_scope(UsageScope(task_id=actor["task_id"], root_task_id=actor["root_task_id"],
                                drive_root=tmp_path, review_slot_id=actor["slot_id"], non_task_operation=True)):
        assert delegate_custody.record_start_requested(tmp_path, **actor, run_id="", invocation_id=token, idempotency_key=token,
            request={"prompt": "Original review", "harnesses": ["codex"], "creditApproval": GRANT})
        with monkeypatch.context() as local:
            if case == "mail-first":
                local.setitem(_ACTIVE, "mail-departed-review", SimpleNamespace(
                    operation_id=actor["operation_id"], author_left_for=review_pause.ADDRESSED_EVENT))
            checkpoint_pending_review_invocation(tmp_path, **repo, review_retry_key="wave", surface=actor["surface"],
                slot_id=actor["slot_id"], operation_id=actor["operation_id"], invocation_id=token)
    if departed is not None and case != "mail-first":
        update_state(tmp_path, lambda state: state.record_attempt(departed))  # snapshot captured before the checkpoint
    assert delegate_custody.invocation_record(tmp_path, token)["state"] == "pending"
    if departed is not None:
        [pending] = load_state(tmp_path).attempts[-1].triad_raw_results
        assert pending["pending_invocation_id"] == pending["prepaid_credit_checkpoint"] == token
        assert pending["operation_state"] == "in_flight" and pending["response_ref"] == source
    if case.startswith("producer") and case != "producer-ref-missing":
        call_id = f"{actor['operation_id']}_error"
        if case == "producer":
            observability.persist_call(tmp_path, task_id=actor["task_id"], call_id=call_id, call_type="review_error",
                                       payload={"error": "its own producer error"})
        elif case == "producer-unreadable":
            unread = observability.call_manifest_path(tmp_path, actor["task_id"], call_id)
            unread.write_text("{incomplete", encoding="utf-8")
        else:
            from tests import _legacy_packs as packed

            body = packed.member(b'{"error":"its own producer error"}')
            ref = {"sha256": body["sha256"], "kind": "json", "size": body["size"], "encoding": "gzip"}
            observability.write_call_manifest(tmp_path, task_id=actor["task_id"], call_id=call_id,
                                              manifest={"call_type": "review_error", "full_payload_ref": ref})
            if case == "producer-packed-body":
                pack, sidecar = packed.write_pack(tmp_path, actor["task_id"], 1, [body])
                packed.index(tmp_path, pack, sidecar)
                _, (_, payload, _) = read_review_producer_receipt(tmp_path, actor["task_id"], actor["operation_id"])
                assert payload["error"] == "its own producer error"
            else:
                read_blob = observability.read_blob_ref

                def missing_body(root, blob, **kwargs):
                    if blob.get("sha256") == ref["sha256"]:
                        raise FileNotFoundError("the saved producer body is not readable now")
                    return read_blob(root, blob, **kwargs)

                monkeypatch.setattr(observability, "read_blob_ref", missing_body)
                with pytest.raises(OSError, match="receipt has no readable body"):
                    read_review_producer_receipt(tmp_path, actor["task_id"], actor["operation_id"])

    def interrupt(state):
        attempt = state.attempts[-1]
        attempt.review_owner_pid = old_pid
        if case == "sibling-paid":
            attempt.paid = True
        elif case == "legacy":
            attempt.triad_raw_results[0].pop("prepaid_credit_checkpoint", None)
        elif case == "different-token":
            attempt.triad_raw_results[0]["prepaid_credit_checkpoint"] = "another-seat-token"
        elif case == "producer-ref-missing":
            attempt.triad_raw_results[0]["response_ref"] = {"call_id": f"{actor['operation_id']}_error"}

    update_state(tmp_path, interrupt)
    if case == "handoff-entered":
        assert delegate_custody.emit(tmp_path, delegate_custody.START_HANDOFF,
                                     {"invocation_id": token, "task_id": actor["task_id"]})
    elif case == "bound":
        assert delegate_custody.record_started(tmp_path, delegate_custody.RunCustody(
            run_id="existing-run", invocation_id=token, task_id=actor["task_id"],
        ))
    assert not reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {old_pid + 1})["reconciled"]
    assert load_record(tmp_path, ledger.record_id)["state"] == "pending"
    reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {old_pid})
    [attempt] = load_state(tmp_path).filter_attempts(task_id=actor["task_id"], tool_name="review_change")
    [seat] = attempt.triad_raw_results
    if case in {"exact", "mail-first", "checkpoint-first"}:
        assert delegate_custody.invocation_record(tmp_path, token)["state"] == "failed_definite"
        assert not attempt.paid and not attempt.late_result_pending
        assert seat["operation_state"] == "not_dispatched" and seat["cost_usd"] == 0.0
        assert seat["failure_code"] == "review_owner_ended_before_paid_start" and seat["reported_cause"] == seat["error"]
        assert not {"pending_invocation_id", "prepaid_credit_checkpoint", "response_ref", "usage", "outcome"} & seat.keys()
        closed = load_record(tmp_path, ledger.record_id)
        [projected] = closed["rows"]
        assert closed["state"] == "settled" and closed["verdict"]["aggregate"] == "NOT_DISPATCHED"
        assert (projected["operation_state"], projected["usd"]) == ("not_dispatched", 0.0)
        if departed is not None:
            assert observability.call_manifest_path(tmp_path, actor["task_id"], source["call_id"]).is_file()
        assert not reconcile_review_custody_after_confirmed_process_deaths(tmp_path, {old_pid})["reconciled"]
    else:
        assert delegate_custody.invocation_record(tmp_path, token)["state"] == ("started" if case == "bound" else "pending")
        assert seat["pending_invocation_id"] == token and attempt.late_result_pending
        assert load_record(tmp_path, ledger.record_id)["state"] == "pending"


@pytest.mark.parametrize(("failure_site", "close"), [
    ("reader", "busy"), ("stamp", "dropped"), ("reader", "written"), ("stamp", "written"),
])
def test_failed_fresh_credit_start_releases_token_only_after_its_own_closure(credit_engine, monkeypatch, failure_site, close):
    from ouroboros import review_execution, review_session_custody, store
    from ouroboros.review_custody import (
        _ReviewAttemptHistory, _review_exception_projection, _worker_exception_operation_state, retryable_review_exception,
    )
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
    from tests.test_credit_session_flow import _approval, _review, _review_invocation, _scope

    engine, state, tokens = credit_engine, {}, []

    def checkpoint(token):
        start = delegate_custody.invocation_record(engine.root, token)
        assert start["state"] == "pending" and start["request"]["creditApproval"] == _approval()
        assert "review_prepaid_owner" not in start  # even a strict stamp here has no roster writer
        tokens.append(token)

    failure_type = OSError if failure_site == "reader" else store.StoreBusy

    def fail(*args, **kwargs):
        [token] = tokens
        assert state["pending_invocation_id"] == token and not engine.posts
        raise failure_type("review pre-send fault")

    if failure_site == "reader":
        monkeypatch.setattr(review_session_custody, "prepare_live_review_reader", fail)
    emit, closures = delegate_custody.emit, []

    def close_start(root, kind, payload, **kwargs):
        if kind == delegate_custody.START_FAILED and payload.get("invocation_id") in tokens:
            closures.append(payload)
            if close == "busy":
                raise store.StoreBusy("cannot commit START_FAILED")
            if close == "dropped":
                return False
        return emit(root, kind, payload, **kwargs)

    monkeypatch.setattr(delegate_custody, "emit", close_start)
    invocation = replace(_review_invocation(threaded=False), retry_state=state, pending_invocation_checkpoint=checkpoint,
                         dispatch_stamp=ReviewPaidStamp(fail, fail_closed=True) if failure_site == "stamp" else None)
    landed = close == "written"
    expected = failure_type if landed else review_execution.ReviewRouteUnavailable
    with _scope(engine, invocation.task_id), pytest.raises(expected, match="pre-send fault") as failure:
        _review(engine, invocation)
    [token], [closure] = tokens, closures
    assert closure["definite"] and closure["invocation_id"] == token and not closure.get("start_sent")
    assert delegate_custody.invocation_record(engine.root, token)["state"] == ("failed_definite" if landed else "pending")
    assert state.get("pending_invocation_id") == (None if landed else token)
    assert not engine.posts and not engine.lookups
    assert getattr(failure.value, "delegated_start_unsent", False) is landed
    expected_state = "not_dispatched" if landed else "in_flight"
    assert _worker_exception_operation_state(failure.value, state) == expected_state
    usage, _, _, operation, _ = _review_exception_projection(failure.value, {}, _ReviewAttemptHistory(), state)
    assert operation == expected_state and "delegated_start_unrequested" not in usage
    assert (usage.get("cost"), usage.get("cost_final")) == ((0.0, True) if landed else (None, None))
    if not landed:
        assert isinstance(failure.value.__cause__, failure_type)
        assert failure.value.code == REVIEW_START_LOOKUP_ONLY
        assert not retryable_review_exception(failure.value, None)


def test_closed_credit_stamp_failure_retains_collectable_not_dispatched_outcome(credit_engine):
    from types import SimpleNamespace

    from ouroboros import review_ledger, review_operation, reviewer_slot_config as settings, store
    from ouroboros.review_dispatch import ReviewPaidStamp, review_reconciliation_identity
    from ouroboros.review_records import reported_review_cost
    from ouroboros.review_substrate import ReviewCoordinator
    from tests._review_session_route_shared import FakeLLM, _agent_request, _agent_slot
    from tests.test_credit_session_flow import MODEL, _scope

    engine = credit_engine
    request = _agent_request(task_id="t-review", surface="skill_review", session_root=str(engine.repo))
    slot = _agent_slot(model=MODEL, session_target=f"codex={MODEL}", session_access="readonly")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id="t-root")
    tokens = []

    def fail_stamp():
        assert not engine.posts
        raise store.StoreBusy("original paid stamp failure")

    ctx = SimpleNamespace(drive_root=engine.root, task_id=request.task_id,
                          _review_paid_stamp=ReviewPaidStamp(fail_stamp, fail_closed=True))
    with _scope(engine, request.task_id):
        coordinator = ReviewCoordinator(llm=FakeLLM(), usage_ctx=ctx, drive_root=engine.root)
        actor = coordinator._run_slot(request, slot, retry_state={}, pending_invocation_checkpoint=tokens.append)
    [token] = tokens
    assert actor.outcome["status"] == actor.operation_state == "not_dispatched"
    assert "original paid stamp failure" in actor.error and token == actor.recovery_binding["pending_invocation_id"]
    assert delegate_custody.invocation_record(engine.root, token)["state"] == "failed_definite"
    assert not actor.usage.get("pending_invocation_id")
    recovered = review_operation.recover_review_producer(engine.root, request, slot, asdict(actor))
    assert recovered.operation_state == "not_dispatched" and recovered.outcome == actor.outcome
    assert recovered.error == actor.error and not engine.posts and not engine.lookups
    for current in (actor, recovered):
        assert current.usage.get("cost_final") is True and "delegated_start_unrequested" not in current.usage
        rows = settings.reviewer_slot_execution_rows(request.surface, [current], {slot.slot_id: slot})
        shown = settings.public_slot_executions(rows)[slot.slot_id]
        assert shown["cost"] == {"kind": "usd", "usd": 0.0} and shown["effective"] == {"route": "", "model": ""}
        raw = {**asdict(current), "route": slot.route.value, "cost_usd": reported_review_cost(current.usage)}
        seats = review_ledger.build_rows({"triad_raw": [raw], "slot_executions": rows})
        assert (seats[0]["cost_kind"], seats[0]["cost_usd"]) == ("measured", 0.0)
        assert review_ledger.record_cost(seats) == {"usd": 0.0, "unknown": False}


@pytest.mark.parametrize("credit, continued", [(True, False), (False, False), (False, True)],
                         ids=["credited", "subscription", "subscription-continuation"])
def test_an_unresolved_claim_start_body_is_read_once_per_wait(tmp_path, monkeypatch, credit, continued):
    """#3813: after a lost create reply the engine answers each claim settle with 503. A subscription reviewer's
    claim (no credit approval) keeps the verified absence of credit on its wait, as a credited one keeps its gate:
    later polls of the same unresolved START ask the claim again without reopening its envelope. A review Continue's
    START is recorded ``unsent`` and its handoff entered before the send: the current record, not that frozen row,
    decides."""
    from ouroboros import delegate_invocation, observability, review_operation
    from ouroboros.delegate_invocation import CLAIM_SENDER, HANDOFF_UNSENT
    from tests.test_review_claim_cost_projection import _credited_claim_seat

    if continued:
        recorded = delegate_custody.record_start_requested

        def continuation_start(root, **fields):
            written = recorded(root, **fields, handoff=HANDOFF_UNSENT)
            sender = {CLAIM_SENDER: review_operation.controller_identity()}
            assert delegate_custody.emit(root, delegate_custody.START_HANDOFF,
                                         {"invocation_id": fields["invocation_id"], "task_id": "buyer", **sender})
            return written

        monkeypatch.setattr(delegate_custody, "record_start_requested", continuation_start)
    body = {"prompt": "Review it", **({"creditApproval": dict(GRANT)} if credit else {})}
    seat = _credited_claim_seat(tmp_path, monkeypatch, body)
    record = delegate_invocation.snapshot(tmp_path, ["credit"])["credit"][0]
    assert record["request"].get("handoff") == (HANDOFF_UNSENT if continued else None)
    assert record.get("handoff") == ("entered" if continued else None)
    monkeypatch.setattr(review_operation, "_attach_only_run", lambda *a, **k: pytest.fail("no run is bound"))
    readable, reads = observability.read_blob_ref, []

    def counted(root, ref, **kwargs):
        if isinstance(ref, dict) and ref.get("sha256") == seat.sha:
            reads.append(ref["sha256"])
        return readable(root, ref, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", counted)
    settles = len(seat.engine.settle_requests)
    first = seat.collect()
    assert first["late_result_pending"] and first["usage"]["engine_claim"] == "unknown", first
    for polls in (2, 3):
        assert seat.collect() == first, "an unchanged pass answers the same owed seat"
        assert len(seat.engine.settle_requests) == settles + polls and len(seat.engine.creates) == 1
    assert len(reads) == 1, "the unresolved START envelope is opened once for the whole wait"
    kept = seat.wait["credit_start"]
    assert kept == {"source": kept["source"], **({} if credit else {"credit": False})}


def test_a_still_unsent_claim_start_keeps_its_whole_body_for_its_reader(tmp_path, monkeypatch):
    """#3813: only a START that has left keeps the verified absence of credit; one still ``unsent`` now answers its
    whole body on every pass, since its own first send reads it."""
    from ouroboros import delegate_invocation

    body, reads = {"prompt": "Review it"}, []
    start = {"invocation_id": "credit", "task_id": "buyer", delegate_invocation.MODE: True}
    monkeypatch.setattr(delegate_invocation, "_source", lambda start: {"invocation_id": start["invocation_id"]})
    monkeypatch.setattr(delegate_invocation, "_owed_body", lambda root, start: reads.append(1) or dict(body))
    wait = {}
    for _ in range(3):
        assert delegate_invocation._pending_review_wire(tmp_path, start, wait, unsent=True) == (body, False)
    assert len(reads) == 3 and "credit_start" not in wait
    assert delegate_invocation._pending_review_wire(tmp_path, start, wait, unsent=False) == (body, False)
    assert wait["credit_start"] == {"source": {"invocation_id": "credit"}, "credit": False}
    assert delegate_invocation._pending_review_wire(tmp_path, start, wait, unsent=False) == ({}, True)
    assert len(reads) == 4
