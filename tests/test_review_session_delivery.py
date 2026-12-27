"""Delivery mechanics of the delegated review session.

Split by theme out of ``tests/test_review_agent_session_route.py``. This module
owns what a delivered session may claim: error actors over verdicts, typed
terminal refusals, timeouts, truncated-output resolution, durable invocation
custody, started/pending recovery, retry replay and spend reconciliation.
"""

import json
import pathlib
import threading

import httpx
import pytest

from ouroboros import delegate_custody as custody
from ouroboros.review_execution import (
    REVIEW_SESSION_ROUTE_ENV,
)
from ouroboros.review_substrate import (
    ReviewCoordinator,
    run_review_request,
)
from ouroboros.triad_review import empty_array_is_verified_clean

from tests._review_registration_shared import registered_review as __registered_review
from tests._review_session_route_shared import _owned_gateway_uses_each_test_transport as __owned_gateway_uses_each_test_transport
from tests._review_session_route_shared import fake_route as __fake_route

# Fixtures are requested by name as test parameters, so they are re-bound through a
# module attribute: a direct import of a name that reappears as a parameter is an F811
# redefinition under the CI ruff gate.
_owned_gateway_uses_each_test_transport = __owned_gateway_uses_each_test_transport
fake_route = __fake_route
registered_review = __registered_review

from tests._review_registration_shared import _review_once
from tests._review_session_route_shared import (
    FakeGateway,
    FakeLLM,
    _agent_request,
    _agent_slot,
    _run_session_directly,
    _terminal_detail,
)
from tests._usage_store_testing import ledger_rows

# ---------------------------------------------------------------------------
# Delivery mechanics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("state", "cash", "partial"), [
    ("failed", 0.37, False), ("cancelled", 0.0, False), ("failed", 0.37, True),
], ids=["failed-billed", "cancelled-exact-zero", "failed-partial"])
def test_failed_session_state_is_an_error_actor_not_a_verdict(tmp_path, fake_route, monkeypatch, state, cash, partial):
    from types import SimpleNamespace

    from ouroboros import delegate_custody_usage, reviewer_slot_config
    from ouroboros.tools import review_helpers

    fake_route.detail = _terminal_detail("partial…", state=state)
    fake_route.detail["attemptExecution"] = [{
        "creditAdmissions": [{"client": "ouroboros", "harnessId": "codex", "profileId": "profile", "payerId": "payer"}],
        "usageCost": {"cashUsd": cash, "cashKnowledge": "exact"},
    }, *([{}] if partial else [])]
    events = []
    monkeypatch.setattr(delegate_custody_usage, "_EMITTED_SESSION_USAGE", {})
    monkeypatch.setattr(review_helpers, "emit_review_usage", lambda *_, usage, **kw: events.append(usage))
    monkeypatch.setattr(reviewer_slot_config, "_last_execution_path", lambda: tmp_path / "last.json")
    ctx = SimpleNamespace(task_lifecycle_bound=False)
    slot, llm = _agent_slot(), FakeLLM()
    result = run_review_request(_agent_request(), slots=[slot], drive_root=tmp_path, llm=llm, usage_ctx=ctx)
    actor = result.actors[0]
    assert actor["status"] == "error" and f"ended {state}" in actor["error"] and not actor["raw_text"]
    final = cash if not partial else None
    [event] = events
    assert (actor["usage"]["cost"], event["cost"], event["cost_final"]) == (final, final, not partial)
    assert actor["usage"]["cost_disclosed_usd"] == cash
    [session] = [row for row in ledger_rows(tmp_path) if row["kind"] == "subscription_session"]
    assert float(session["cost_usd"]) == cash and bool(session.get("cost_partial")) is partial
    recorded = reviewer_slot_config.public_slot_executions(reviewer_slot_config.reviewer_slot_last_executions())
    assert recorded[slot.slot_id]["cost"] == {"kind": "unknown" if partial else "usd", "usd": final}
    assert sum(len(gateway.start_requests) for gateway in fake_route.instances) == 1 and not llm.calls


def test_an_untyped_engine_failure_keeps_its_reported_words_as_a_record_field(tmp_path, fake_route):
    """An engine failure with `code: null` still says WHY in `safeMessage`. The host's
    `run_failed` is only the run's terminal STATE; the words ride beside it as the
    `reported_cause` field instead of surviving only inside the `error` prose."""
    words = "Selected model is at capacity. Please try a different model."
    detail = _terminal_detail("", state="failed")
    detail["summary"]["failure"] = {"phase": "harness", "category": "harness_error",
                                    "code": None, "safeMessage": words}
    fake_route.detail = detail
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    actor = result.actors[0]
    assert (actor["status"], actor["failure_code"], actor["reported_cause"]) == (
        "error", "run_failed", words)
    # Other direction: a failure the engine said nothing about, and a delivered review,
    # carry no words.
    fake_route.detail = _terminal_detail("partial…", state="failed")
    custody._CUSTODY.clear()
    silent = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path / "silent", llm=FakeLLM()).actors[0]
    assert (silent["failure_code"], silent["reported_cause"]) == ("run_failed", "")
    fake_route.detail = _terminal_detail("[]", conformance="passed")
    custody._CUSTODY.clear()
    delivered = run_review_request(_agent_request(), slots=[_agent_slot()],
                                   drive_root=tmp_path / "ok", llm=FakeLLM()).actors[0]
    assert (delivered["status"], delivered["reported_cause"]) == ("ok", "")


def test_applied_access_is_the_receipt_alone_never_the_request_echoed_back(tmp_path, fake_route):
    """`applied_access` promises APPLIED facts, verbatim from the run's own telemetry
    receipt. The daemon computes `access` as `effectiveAccess ?? the client's own parsed
    request`, so falling back to it published our ASK as if the engine had confirmed it —
    the same non-witness `_widened_access` already refuses to read."""
    detail = _terminal_detail("[]", conformance="passed")
    detail["summary"]["access"] = "workspace_write"   # the request, echoed
    fake_route.detail = detail
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    assert result.actors[0]["usage"]["applied_access"] == ""

    detail = _terminal_detail("[]", conformance="passed")
    detail["summary"]["effectiveAccess"] = "readonly"  # the derived witness
    detail["summary"]["access"] = "workspace_write"
    fake_route.detail = detail
    custody._CUSTODY.clear()
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path / "b", llm=FakeLLM())
    assert result.actors[0]["usage"]["applied_access"] == "readonly"


def _exhausted_window_detail():
    """A terminal whose RunFailure states a spent subscription window, verbatim in the
    engine's own shape (`RunFailureCode` + the STRUCTURAL `resetsAt`)."""
    detail = _terminal_detail("", state="failed")
    detail["summary"]["failure"] = {
        "phase": "routing", "category": "harness_unavailable",
        "code": "subscription_window_exhausted",
        "safeMessage": "every credential profile for this route is spent",
        "resetsAt": "2030-01-01T00:00:00Z",
        "nextActions": ["wait for the window to reopen"],
    }
    return detail


def test_a_typed_terminal_refusal_keeps_its_code_and_its_reset_time(tmp_path, fake_route):
    """The engine says WHY in a typed RunFailure. Flattening it into prose — and
    truncating that prose at 500 chars — threw away both the `code` a caller
    classifies on and the `resetsAt` it is meant to schedule against."""
    from ouroboros.gateways.claudexor import ClaudexorSubscriptionWindowExhausted
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    fake_route.detail = _exhausted_window_detail()
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-window", call_type="scope_review",
                         custody_root=tmp_path),
        llm=FakeLLM(),
    )
    with pytest.raises(ClaudexorSubscriptionWindowExhausted) as excinfo:
        executor.execute()
    assert excinfo.value.code == "subscription_window_exhausted"
    assert excinfo.value.reset_at == "2030-01-01T00:00:00Z"


def test_a_typed_refusal_is_not_relaunched_into_a_second_billed_session(tmp_path, fake_route):
    """The P3 slot rail is allowed two physical sends, for a transport transient or a
    format repair. A typed Claudexor refusal is neither: it says "this transport is not
    usable", so the second send is a deterministic re-refusal that spends vendor money
    for zero extra verdicts."""
    fake_route.detail = _exhausted_window_detail()
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    assert sum(len(inst.start_requests) for inst in fake_route.instances) == 1
    actor = result.actors[0]
    assert actor["status"] == "error"
    # B1: the typed facts ride the record as FIELDS, never as substrings of the
    # prose — the code, the healing instant and the transport class all survive.
    assert actor["failure_code"] == "subscription_window_exhausted"
    assert actor["reset_at"] == "2030-01-01T00:00:00Z"
    assert actor["transport_status"] == "provider_transport_error"


def test_timeout_cancels_the_run_and_fails_typed(tmp_path, fake_route):
    """The nanny owns the time cap: a run that never terminates is cancelled
    through the verified-cancel path and the slot fails as an ordinary timeout.
    Driven at the executor (the coordinator's own queue wait shares the same
    clock, so an end-to-end race would test the scheduler, not the cap)."""
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    fake_route.nonterminal = True
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(timeout_sec=1),
                         call_id="c-timeout", call_type="scope_review",
                         custody_root=tmp_path),
        llm=FakeLLM(),
    )
    with pytest.raises(TimeoutError):
        executor.execute()
    assert any(reason == "review_slot_timeout"
               for _rid, reason in fake_route.instances[0].cancels)


def test_truncated_primary_output_is_resolved_from_the_full_artifact(tmp_path, fake_route):
    """D7: the verdict is read from the FULL artifact, never a bounded preview."""
    full = "narrative " * 10 + "\n[]\nNO_FINDINGS"
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail(full[:20], truncated=True, path="primary.md",
                                         reported_bytes=len(full.encode()))
    fake_route.artifact_bytes = full.encode()
    result = run_review_request(_agent_request(policy={"parts": ["result"], "output_shape": "array"}), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    actor = result.actors[0]
    assert fake_route.instances[0].artifact_gets == [("run-1", "primary.md")]
    assert actor["status"] == "ok"
    assert actor["raw_text"].startswith(full) and actor["outcome"]["verdict"] == "PASS"


def test_registration_outlives_the_look_for_an_earlier_answer(tmp_path, registered_review):
    """A nonempty advisory verdict with no earlier report is not a pair with a missing half."""
    engine = registered_review
    _, _, actor = _review_once(tmp_path)
    assert engine.reads == ["detail", "earlier"]
    assert actor["usage"]["verdict_method"] == "strict" and actor["quorum_contribution"]
    assert actor["raw_text"] == engine.final
    assert actor["usage"]["settlement"]["project_retired"] and engine.removals == ["proj-new"]


def test_registration_release_waits_for_the_producers_durable_answer(tmp_path, registered_review, monkeypatch):
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_substrate import ReviewCoordinator

    engine = registered_review
    persist = ReviewCoordinator._persist_producer_outcome

    def boundary(coordinator, request, actor, *args):
        assert actor.raw_text == engine.final and len(ledger_rows(tmp_path)) == 1
        custody._CUSTODY.clear()
        custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
        assert not engine.removals  # A process can die here, after reading the full answer but before CAS.
        ref = persist(coordinator, request, actor, *args)
        assert ref
        custody._CUSTODY.clear()
        custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
        assert engine.removals == ["proj-new"]  # No caller return or separate read-finished stamp is needed.
        return ref

    monkeypatch.setattr(ReviewCoordinator, "_persist_producer_outcome", boundary)
    request, slot, actor = _review_once(tmp_path)
    reads = list(engine.reads)
    recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
    assert fact == "collected" and recovered.quorum_contribution and recovered.raw_text == engine.final
    assert engine.reads == reads and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("stopped", [False, True], ids=["producer", "stop-read"])
def test_competing_review_readers_cannot_erase_saved_words_after_release(tmp_path, registered_review, stopped):
    """Both cold readers see terminal detail; only the first artifact GET returns before release."""
    from ouroboros.observability import read_call_payload
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_session_custody import reread_stopped_output
    from ouroboros.tools.review_multi_model import review_request_task_id
    from tests._terminal_answer_pair import B_PATH, LABEL, meta, transient

    engine = registered_review
    if stopped:
        engine.detail["summary"]["state"] = "failed"
    engine.final = json.dumps([{**LABEL, "reason": "Detailed words. " * 4096}])
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.files[B_PATH] = engine.final.encode()
    engine.errors[B_PATH] = transient()
    request, slot, actor = _review_once(tmp_path, review_request_task_id(None))
    assert not actor["quorum_contribution"] and not engine.removals
    engine.errors.clear()
    custody._CUSTODY.clear()

    def collect():
        if stopped:
            partial = reread_stopped_output(tmp_path, actor)
            assert not partial["votes"]
            return partial.get("text")
        recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
        assert fact == "collected" and recovered.quorum_contribution
        _, payload, _ = read_call_payload(tmp_path, task_id=request.task_id, call_id=recovered.response_ref["call_id"])
        return payload["message"]["session_transcript"]

    read = engine.get_run_artifact

    def after_first_reader(run_id, path, **kwargs):
        engine.get_run_artifact = read
        assert collect() == engine.final
        custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
        assert engine.removals == ["proj-new"]
        return read(run_id, path, **kwargs)  # actual artifact GET on the stale detail, now 404

    engine.get_run_artifact = after_first_reader
    assert collect() == engine.final
    engine_reads = engine.reads[:]
    custody._CUSTODY.clear()
    assert collect() == engine.final and engine.reads == engine_reads
    assert len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("state", ["succeeded", "failed"])
def test_registered_review_reads_whole_artifacts_even_for_a_stopped_run(tmp_path, registered_review, state):
    from ouroboros.observability import read_call_payload
    from tests._terminal_answer_pair import A, A_PATH, B_PATH, meta

    engine = registered_review
    engine.final = '[]\nNO_FINDINGS'
    engine.files[B_PATH] = engine.final.encode()
    engine.detail["summary"]["state"] = state
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.earlier = meta(A_PATH, A, A[:5])
    engine.files[A_PATH] = A.encode()
    request, _, actor = _review_once(tmp_path)
    message = read_call_payload(tmp_path, task_id=request.task_id, call_id=actor["response_ref"]["call_id"])[1]["message"]
    assert message["session_transcript"] == engine.final
    if state == "succeeded":
        assert message["earlier_assistant_output"] == {"text": A}
    else:
        assert actor["status"] == "error" and not actor["quorum_contribution"]
    assert engine.removals == ["proj-new"] and custody.replay(tmp_path)["run-1"].settled


@pytest.mark.parametrize("state", ["succeeded", "failed"])
@pytest.mark.parametrize("store", ["same", "unattributed", "foreign"])
def test_artifact_gap_ends_registration_use_only_on_the_attested_store(tmp_path, registered_review, state, store):
    from ouroboros.review_session_custody import reread_stopped_output
    from tests._terminal_answer_pair import B_PATH, meta, permanent

    engine = registered_review
    engine.detail["summary"]["state"] = state
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    error = permanent("reclaimed artifact")
    if store != "unattributed":
        error.problem = {"context": {"storeId": engine.store_identity if store == "same" else "foreign-store"}}
    engine.errors[B_PATH] = error
    _, _, actor = _review_once(tmp_path)
    assert actor["status"] == "error" and not actor["quorum_contribution"]
    if store == "foreign":
        assert not engine.removals
        if state == "failed":
            assert actor["usage"]["partial_output"]["retry"] == "transient"
            del engine.errors[B_PATH]
            assert reread_stopped_output(tmp_path, actor)["text"] == engine.final
        else:
            assert actor["operation_state"] == "in_flight"
        assert len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1
        return
    assert actor["operation_state"] == "settled" and not actor["late_result_pending"]
    assert engine.removals == ["proj-new"] and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


def test_permanent_gap_on_owed_final_closes_the_read_not_the_vote(tmp_path, registered_review):
    from ouroboros.review_operation import _collect_pending_row
    from tests._terminal_answer_pair import B_PATH, meta, permanent, transient

    engine = registered_review
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors[B_PATH] = transient()
    request, slot, actor = _review_once(tmp_path)
    assert actor["operation_state"] == "in_flight" and not engine.removals
    engine.errors[B_PATH] = permanent("reclaimed artifact")
    recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
    assert fact == "collected" and not recovered.quorum_contribution and not recovered.raw_text
    assert "http_404" in recovered.usage["verdict_provenance"]["raw_transcript_gap"]
    assert len(engine.start_requests) == 1 and not engine.removals


@pytest.mark.parametrize("missing", ["earlier", "final", "stopped"])
def test_registration_outlives_the_author_for_an_owed_read(tmp_path, registered_review, missing):
    from ouroboros import late_review_marks, store
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_session_custody import reread_stopped_output
    from tests._store_shared import seed_result
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine = registered_review
    if missing == "earlier":
        engine.errors["earlier"] = transient()
    else:
        if missing == "stopped":
            engine.detail["summary"]["state"] = "failed"
        engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
        engine.errors[B_PATH] = (ClaudexorUnavailable("daemon_stopping", "The engine is draining", status_code=503)
                                 if missing == "final" else transient())
    request, slot, actor = _review_once(tmp_path)
    assert not actor["quorum_contribution"] and custody.replay(tmp_path)["run-1"].settled
    if missing == "stopped":
        assert actor["status"] == "error" and actor["usage"]["partial_output"]["retry"] == "transient"
    else:
        assert actor["operation_state"] == "in_flight"
    assert late_review_marks.owe_after_end(tmp_path, "owed", {"left_review": {
        "task_id": "collector", "attempt_task_id": request.task_id, "left": "stop_read" if missing == "stopped" else "unwaited"}})
    seed_result(tmp_path, request.task_id, {"task_id": request.task_id, "status": "completed"})
    custody._CUSTODY.clear()  # another process, with nothing but the durable task and late duty
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
    assert not engine.removals
    engine.errors.clear()
    if missing == "stopped":
        partial = reread_stopped_output(tmp_path, actor)
        assert partial["text"] == engine.final and not partial["votes"]
    else:
        recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
        assert fact == "collected" and recovered.raw_text == engine.final and recovered.quorum_contribution
    assert len(engine.start_requests) == 1 and not engine.removals  # attach-only means no release either
    with store.open_store(tmp_path, write=True) as txn:
        txn.delete_row(late_review_marks.OWED_SET, "owed")
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
    assert engine.removals == ["proj-new"] and len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("has_earlier", [False, True], ids=["no-earlier-turn", "report-appears"])
def test_result_review_cold_earlier_read_reuses_the_saved_final(tmp_path, registered_review, has_earlier, monkeypatch):
    from ouroboros import execution_domain
    from ouroboros.review_operation import collect_recorded_review_actor
    from ouroboros.review_seat_outcome import read_review_producer_receipt
    from tests._terminal_answer_pair import A_PATH, B_PATH, A, meta, permanent, transient

    engine = registered_review
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors["earlier"] = transient()
    request, _, actor = _review_once(tmp_path)
    assert actor["operation_state"] == "in_flight" and not actor["quorum_contribution"]
    assert actor["usage"]["earlier_answer_read_pending"] and not engine.removals
    _, (_, saved, _) = read_review_producer_receipt(tmp_path, request.task_id, actor["operation_id"])
    assert saved["message"]["session_transcript"] == engine.final
    token = actor["recovery_binding"]["pending_invocation_id"]
    assert token and saved["usage"]["pending_invocation_id"] == token
    assert engine.reads.count(B_PATH) == 1 and len(ledger_rows(tmp_path)) == 1
    engine.errors = {B_PATH: permanent("no longer available after the first read")}
    if has_earlier:
        engine.earlier = meta(A_PATH, A, A[:5])
        engine.files[A_PATH] = A.encode()
    row = {key: actor[key] for key in ("slot_id", "model", "operation_id", "operation_state", "recovery_binding")}

    def collect():
        custody._CUSTODY.clear()
        return collect_recorded_review_actor(tmp_path, task_id=request.task_id, surface=request.surface,
                                             row=row, retry_key=request.retry_key, wait={})

    recovered = collect()
    assert recovered["operation_state"] == "late_settled"
    assert recovered["quorum_contribution"] is not has_earlier
    assert recovered["raw_text"] == ("" if has_earlier else engine.final)
    assert not recovered["usage"].get("earlier_answer_read_pending")
    assert recovered["usage"]["settlement"] == saved["usage"]["settlement"]
    _, (_, complete, _) = read_review_producer_receipt(tmp_path, request.task_id, actor["operation_id"])
    assert complete["message"]["session_transcript"] == engine.final
    assert complete["message"]["earlier_assistant_output"] == ({"text": A} if has_earlier else {})
    assert engine.reads.count(B_PATH) == 1 and engine.reads.count("earlier") == 2
    assert not engine.removals  # collection does not release
    custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
    assert engine.removals == ["proj-new"] and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1
    reads = engine.reads[:]

    def need_engine(*args, **kwargs):
        pytest.fail("The retained outcome must be readable without an engine after retirement")

    monkeypatch.setattr(execution_domain, "run_gateway", need_engine)
    archived = collect()  # Same pre-settlement row, now even a run-detail GET would return 404.
    assert archived["operation_state"] == "late_settled" and not archived["late_result_pending"]
    for key in ("status", "raw_text", "outcome", "quorum_contribution", "recovery_binding", "response_ref"):
        assert archived[key] == recovered[key], key
    assert complete["producer_outcome"]["recovery_binding"]["pending_invocation_id"] == token
    assert complete["usage"]["invocation_id"] == token and "pending_invocation_id" not in complete["usage"]
    assert engine.reads == reads and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("fault", ["no_primary", "different_completion", "masked_copy"])
def test_owed_producer_replay_requires_the_same_terminal_and_original_final(tmp_path, registered_review, fault):
    from ouroboros.review_operation import collect_recorded_review_actor
    from ouroboros.review_seat_outcome import answer_identity, read_review_producer_receipt
    from tests._terminal_answer_pair import B_PATH, LABEL, meta, transient

    engine = registered_review
    if fault == "masked_copy":
        engine.final = json.dumps([{**LABEL, "reason": "See https://example.invalid/?api_key=synthetic-witness"}])
        engine.files[B_PATH] = engine.final.encode()
    primary = engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors["earlier"] = transient()
    request, _, actor = _review_once(tmp_path)
    operation = actor["operation_id"]
    assert actor["usage"]["earlier_answer_read_pending"] and not actor["quorum_contribution"]
    _, (_, producer, _) = read_review_producer_receipt(tmp_path, request.task_id, operation)
    engine.errors.clear()  # the new terminal would report no earlier answer
    if fault == "no_primary":
        engine.detail.pop("primaryOutput")
    elif fault == "different_completion":  # same lastSeq and B preview, but the completed physical attempt changed
        engine.detail["summary"]["finishedAt"] = "2026-12-24T09:00:01Z"
    else:
        stored = producer["message"]["session_transcript"]
        assert stored != engine.final and "synthetic-witness" not in stored
        engine.files[B_PATH] = engine.final.replace("synthetic-witness", "different-file-x").encode()

    def collect():
        custody._CUSTODY.clear()
        return collect_recorded_review_actor(tmp_path, task_id=request.task_id, surface=request.surface,
                                             row=actor, retry_key=request.retry_key, wait={})

    deferred = collect()
    assert deferred["operation_state"] == "in_flight" and not deferred["quorum_contribution"]
    engine.detail["primaryOutput"] = primary
    engine.detail["summary"].pop("finishedAt", None)
    engine.files[B_PATH] = engine.final.encode()
    recovered = collect()
    assert recovered["operation_state"] == "late_settled" and recovered["quorum_contribution"]
    _, (_, saved, _) = read_review_producer_receipt(tmp_path, request.task_id, operation)
    provenance = saved["usage"]["verdict_provenance"]
    assert {k: provenance[f"raw_transcript_{k}"] for k in ("sha256", "chars")} == answer_identity(engine.final)
    assert saved["message"]["session_transcript"] == producer["message"]["session_transcript"]
    assert engine.reads.count(B_PATH) == (3 if fault == "masked_copy" else 1)
    assert len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


_MASKED_REASON = "See https://example.invalid/?api_key=synthetic-witness"


def _call_records(root, task_id):
    """A task's saved calls as they stand: whatever was published or rewritten since reads differently."""
    from ouroboros.observability import call_manifest_directory

    return {path.name: path.read_bytes() for path in call_manifest_directory(root, task_id).glob("*.json")}


@pytest.mark.parametrize("owed", ["final", "earlier"])
def test_a_collected_runs_spend_is_offered_once_before_any_read_of_its_text(tmp_path, registered_review, monkeypatch, owed):
    """A cold collector offers the spend as soon as the run's terminal is booked: a text that does not read for now, and an
    author who ends before it does, lose no fact of it. Neither the next pass nor the answer offers it again."""
    from types import SimpleNamespace

    from ouroboros import delegate_custody_usage
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.tools import review_helpers
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine, told = registered_review, []
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors[B_PATH if owed == "final" else "earlier"] = transient()
    request, slot, actor = _review_once(tmp_path)
    assert actor["operation_state"] == "in_flight" and len(ledger_rows(tmp_path)) == 1
    monkeypatch.setattr(delegate_custody_usage, "_EMITTED_SESSION_USAGE", {})
    monkeypatch.setattr(review_helpers, "emit_review_usage",
                        lambda *_, usage, **kw: told.append((usage["delegated_run_id"], engine.reads[:])))

    def collect():
        engine.reads.clear()
        custody._CUSTODY.clear()
        return _collect_pending_row(tmp_path, request, slot, actor, SimpleNamespace(task_lifecycle_bound=False), {})

    assert [collect()[1], collect()[1]] == ["deferred", "deferred"] and told == [("run-1", ["detail"])]
    engine.errors.clear()
    recovered, fact = collect()
    assert fact == "collected" and recovered.quorum_contribution and recovered.raw_text == engine.final
    assert len(told) == len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("surface", ["result_review", "multi_model_review"])
@pytest.mark.parametrize(("ledger", "cash", "rows"), [
    ("booked-late", (0.25, 0.25, True, False), [0.25]),
    ("corrected", (None, None, False, True), [None]),
    ("unread", (None, None, False, True), [0.25]),
    ("still-unbooked", (None, 0.25, False, True), []),
], ids=["booked-late", "corrected", "unread", "still-unbooked"])
def test_a_rejoined_final_states_the_booked_money_beside_its_producers_facts(
        tmp_path, registered_review, monkeypatch, surface, ledger, cash, rows):
    """The paid producer saved its money while the ledger refused the write, beside an estimate made unknown since, or
    beside a row that does not read now. The collection that rejoins its final, from that producer's receipt or from the
    answer checkpoint of a ``multi_model_review``, states the row as it is now (an unread one is named so, never as a
    correction), keeps the producer's other facts and offers that money once, before the read that defers. A run nothing
    booked keeps the money its producer saved, never a later reading. Beside a checkpoint an unchanged pass opens no saved
    body, and the pass that settles opens that receipt once."""
    from types import SimpleNamespace

    from ouroboros import delegate_custody_usage, observability, usage_accounting
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_seat_outcome import SESSION_ANSWER_CHECKPOINT, read_review_producer_receipt
    from ouroboros.tools import review_helpers
    from tests._terminal_answer_pair import B_PATH, meta, transient
    from tests.test_session_cost_correction import correct, listing

    def refuse(*args, **kwargs):
        raise OSError("synthetic ledger that is out of reach")

    engine, told, book = registered_review, [], usage_accounting.record_subscription_session
    checkpointed, saved_booked = surface == "multi_model_review", ledger in {"corrected", "unread"}
    wait, opened, read_body = {}, [], observability.read_call_payload
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.detail["summary"].update(spendUsd=0.25, spendEstimated=ledger == "corrected")
    engine.errors["earlier"] = transient()
    if not saved_booked:
        monkeypatch.setattr(usage_accounting, "record_subscription_session", refuse)
    request, slot, actor = _review_once(tmp_path, surface=surface)
    operation = actor["operation_id"]
    _, (_, producer, _) = read_review_producer_receipt(tmp_path, request.task_id, operation)
    assert actor["operation_state"] == "in_flight" and producer["usage"]["cost_disclosed_usd"] == 0.25
    assert producer["usage"]["settlement"]["ledger_recorded"] is saved_booked
    if ledger == "booked-late":
        monkeypatch.setattr(usage_accounting, "record_subscription_session", book)
    elif ledger == "corrected":
        assert correct(tmp_path, listing(tmp_path, ["run-1"]))["status"] == "applied"
    elif ledger == "unread":
        monkeypatch.setattr(delegate_custody_usage, "_recorded_session_costs", refuse)
    monkeypatch.setattr(observability, "read_call_payload",
                        lambda *a, **kw: opened.append(kw["call_id"]) or read_body(*a, **kw))
    monkeypatch.setattr(delegate_custody_usage, "_EMITTED_SESSION_USAGE", {})
    monkeypatch.setattr(review_helpers, "emit_review_usage", lambda *_, usage, **kw: told.append(usage["cost_disclosed_usd"]))

    def collect():
        opened.clear()
        custody._CUSTODY.clear()
        return _collect_pending_row(tmp_path, request, slot, actor, SimpleNamespace(task_lifecycle_bound=False), {}, wait=wait)

    assert [collect()[1], collect()[1]] == ["deferred", "deferred"] and told == [cash[1]]
    assert not (checkpointed and opened)
    engine.detail["summary"]["spendUsd"] = 0.9  # what the engine says later is neither the row nor the producer's word
    engine.errors.clear()
    recovered, fact = collect()
    assert fact == "collected" and recovered.quorum_contribution and recovered.raw_text == engine.final
    assert not checkpointed or opened == [f"{operation}_{SESSION_ANSWER_CHECKPOINT}", f"{operation}_response"]
    _, (_, final, _) = read_review_producer_receipt(tmp_path, request.task_id, operation)
    assert final["message"]["earlier_assistant_output"] == {}  # the look did run and found none
    for usage in (recovered.usage, final["usage"]):
        assert tuple(usage[key] for key in ("cost", "cost_disclosed_usd", "cost_final", "cost_partial")) == cash
        assert ("cost_unsettled" in usage, "cost_unread" in usage) == (ledger == "corrected", ledger == "unread")
        assert usage["cost_estimated"] is False and "earlier_answer_read_pending" not in usage
        assert all(usage[key] == producer["usage"][key] for key in ("settlement", "requested_access", "custody_durable"))
    assert [row["cost_usd"] for row in ledger_rows(tmp_path)] == rows
    assert len(told) == len(engine.start_requests) == 1


@pytest.mark.parametrize(("saved", "carried"), [
    ({"status": "retained", "evidence_dir": "kept"}, True),
    ({"status": "capture_failed", "error": "the seat's copy was busy"}, False),
    ({"status": "capture_failed", "capture_gap": "legacy_successor_checking_copy_unavailable"}, True),
], ids=["retained", "failed", "typed-gap"])
def test_a_vote_beside_a_checkpoint_still_tries_a_failed_capture_again(tmp_path, registered_review, monkeypatch, saved, carried):
    """The vote collected from an answer checkpoint states what its paid producer kept of the seat's checking copy. A
    capture that failed then is tried again by the pass that settles; an older host's typed gap is no such failure."""
    from ouroboros import observability, review_checking
    from ouroboros.review_operation import _collect_pending_row
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine, read_body, now = registered_review, observability.read_call_payload, {"status": "partial", "evidence_dir": "now"}
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors["earlier"] = transient()
    request, slot, actor = _review_once(tmp_path, surface="multi_model_review")
    assert actor["operation_state"] == "in_flight"

    def of_an_investigating_seat(*args, **kwargs):  # this read-only one kept no copy: its receipt is read as if it had
        manifest, payload, refs = read_body(*args, **kwargs)
        if kwargs["call_id"] == f"{actor['operation_id']}_response":
            payload["usage"]["checking_evidence"] = dict(saved)
        return manifest, payload, refs

    monkeypatch.setattr(observability, "read_call_payload", of_an_investigating_seat)
    monkeypatch.setattr(review_checking, "terminal_seat_evidence", lambda *_args, **_kwargs: dict(now))
    engine.errors.clear()
    recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, None, wait={})
    assert fact == "collected" and "settlement" in recovered.usage  # its producer's own facts came along
    assert recovered.usage["checking_evidence"] == (saved if carried else now)


@pytest.mark.parametrize("fault", ["temporary", "gone"])
def test_a_vote_beside_a_checkpoint_waits_for_a_producer_receipt_that_does_not_read_now(
        tmp_path, registered_review, monkeypatch, fault):
    """Nothing booked the run: its paid producer saved $0.25 and its settlement, and the engine says $0.90 since. A disk
    error on that receipt's body leaves the vote to the next pass, which states the producer's facts. A body that is gone
    for good holds nothing back: the vote comes at once, with this reading."""
    import errno

    from ouroboros import observability, usage_accounting
    from ouroboros.review_operation import _collect_pending_row
    from tests._terminal_answer_pair import B_PATH, meta, transient

    def refuse(*args, **kwargs):
        raise OSError("synthetic ledger that is out of reach")

    engine, read_blob, wait, failing = registered_review, observability.read_blob_ref, {}, []
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.detail["summary"]["spendUsd"] = 0.25
    engine.errors["earlier"] = transient()
    monkeypatch.setattr(usage_accounting, "record_subscription_session", refuse)
    request, slot, actor = _review_once(tmp_path, surface="multi_model_review")
    receipt, _ = observability.read_call_manifest(tmp_path, task_id=request.task_id, call_id=f"{actor['operation_id']}_response")

    def blob(drive_root, ref, **kwargs):
        if failing and ref["sha256"] == receipt["full_payload_ref"]["sha256"]:
            raise failing[0]
        return read_blob(drive_root, ref, **kwargs)

    def collect():
        custody._CUSTODY.clear()
        return _collect_pending_row(tmp_path, request, slot, actor, None, {}, wait=wait)

    monkeypatch.setattr(observability, "read_blob_ref", blob)
    assert collect()[1] == "deferred"  # the earlier look is owed; from here on the wait holds that receipt without its body
    engine.errors.clear()
    engine.detail["summary"]["spendUsd"] = 0.9
    failing.append(OSError(errno.EIO, "the receipt does not read now") if fault == "temporary" else FileNotFoundError("gone"))
    if fault == "temporary":
        assert collect()[1] == "deferred"
        failing.clear()
    recovered, fact = collect()
    assert fact == "collected" and recovered.quorum_contribution and recovered.raw_text == engine.final
    assert (recovered.usage["cost_disclosed_usd"], "settlement" in recovered.usage) == (
        (0.25, True) if fault == "temporary" else (0.9, False))
    assert not ledger_rows(tmp_path) and len(engine.start_requests) == 1


@pytest.mark.parametrize("interrupted", ["never", "late-pass", "explicit-collection"])
def test_a_final_refused_for_good_still_lets_the_earlier_report_in(tmp_path, registered_review, interrupted):
    """The final is over the cap (413). Keep an earlier report read on a later pass even without a wait.
    Pair only the same completion. Save the report beside the proven gap, vote nothing, then release."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.observability import read_call_payload
    from ouroboros.review_operation import _collect_pending_row
    from tests._terminal_answer_pair import A_PATH, B_PATH, A, meta, transient

    engine = registered_review
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.earlier, engine.files[A_PATH] = meta(A_PATH, A, A[:5]), A.encode()
    refused = {"earlier": transient(),
               B_PATH: ClaudexorUnavailable("artifact_too_large", "The final is over the cap", status_code=413)}
    engine.errors = dict(refused)
    request, slot, actor = _review_once(tmp_path)
    assert actor["operation_state"] == "in_flight" and actor["usage"]["earlier_answer_read_pending"]

    def collect(wait):
        custody._CUSTODY.clear()
        custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
        assert not engine.removals
        return _collect_pending_row(tmp_path, request, slot, actor, None, {}, wait=wait)

    assert collect({})[1] == "deferred"
    del engine.errors["earlier"]
    if interrupted != "never":
        engine.errors[B_PATH] = transient()
        assert collect(None if interrupted == "explicit-collection" else {})[1] == "deferred"
        engine.errors = refused
        engine.detail["summary"]["finishedAt"] = "2031-01-01T12:12:00Z"
        assert collect(None)[1] == "deferred"
        engine.detail["summary"].pop("finishedAt")
    recovered, fact = collect({})
    assert (fact, recovered.operation_state) == ("collected", "late_settled")
    assert not recovered.quorum_contribution and not recovered.raw_text
    assert recovered.usage["verdict_method"] == "paired_verdict_unavailable"
    [_, saved, _] = read_call_payload(tmp_path, task_id=request.task_id, call_id=recovered.response_ref["call_id"])
    earlier = saved["message"]["earlier_assistant_output"]
    assert earlier["text"] == A and "artifact_too_large" in earlier["official_final_unavailable"]
    assert not saved["message"]["session_transcript"]
    custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
    assert engine.removals == ["proj-new"] and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("reader", ["stopped", "blocker", "final", "unpaired", "kept-earlier", "masked"])
def test_a_closing_generation_keeps_and_asks_nothing_after_the_read_in_hand(tmp_path, registered_review, monkeypatch, reader):
    """Stop or Restart closes the generation while the registration sweep (``stopped``, ``blocker``) or the late collector
    reads an ended run, its booked cost in the ledger included. The read in hand returns; the engine is asked for nothing
    more, no word of it is kept and no registration goes. The next generation's one pass takes the whole answer."""
    from contextlib import nullcontext

    from ouroboros import delegate_collection, delegate_custody_usage, review_pause
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.review_operation import _collect_pending_row
    from tests._terminal_answer_pair import A_PATH, B_PATH, LABEL, LATCH, A, meta, transient

    engine, sweep = registered_review, reader in {"stopped", "blocker"}
    if reader == "stopped":
        engine.detail["summary"]["state"] = "failed"
    engine.final = json.dumps([LATCH if reader == "blocker" else {**LABEL, "reason": _MASKED_REASON}])
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.earlier, engine.files = meta(A_PATH, A, A[:5]), {A_PATH: A.encode(), B_PATH: engine.final.encode()}
    owed = {"blocker": ["earlier"], "masked": ["earlier"], "stopped": [B_PATH], "kept-earlier": [B_PATH]}
    engine.errors = {what: transient() for what in owed.get(reader, ["earlier", B_PATH])}
    request, slot, actor = _review_once(tmp_path, surface="multi_model_review" if reader == "kept-earlier" else "result_review")
    engine.errors, catalog = {"earlier": transient()} if reader == "unpaired" else {}, engine.operations
    engine.operations = lambda **kw: engine.reads.append("catalog") or catalog(**kw)
    monkeypatch.setattr(delegate_collection, "complete_terminal_facts",  # a remote run's facts are a read of their own
                        lambda _gateway, _run_id, detail: engine.reads.append("facts") or detail)
    stated = delegate_custody_usage.stated_session_costs
    monkeypatch.setattr(delegate_custody_usage, "stated_session_costs",  # so is the collector's read of its booked cost
                        lambda *args: engine.reads.append("ledger") or stated(*args))
    look, run = ["catalog", "earlier", A_PATH], ["detail", "facts"]
    paid = [*run, "ledger"]
    order = {"blocker": look, "stopped": [*run, B_PATH], "kept-earlier": [*paid, B_PATH],
             "unpaired": [*paid, *look[:2], B_PATH]}.get(reader, [*paid, *look, B_PATH])

    def one_pass(last=None):
        engine.reads.clear()
        custody._CUSTODY.clear()
        if sweep:
            return retire_registrations(tmp_path, lambda: None if last in engine.reads else (set(), ()),
                                        gateway_factory=lambda: engine)
        return _collect_pending_row(tmp_path, request, slot, actor, None, {}, wait={}, stop=lambda: last in engine.reads)

    saved = _call_records(tmp_path, request.task_id)
    for count, last in enumerate(order, 1):
        with nullcontext() if sweep else pytest.raises(review_pause._StopAsked):
            one_pass(last)
        assert engine.reads == order[:count] and not engine.removals
        assert _call_records(tmp_path, request.task_id) == saved
    if reader == "unpaired":  # an open pass keeps this whole final beside the look still owed, and rejoins both later
        assert one_pass()[1] == "deferred" and engine.reads == order and _call_records(tmp_path, request.task_id) != saved
        engine.errors, order = {}, [*paid, *look, B_PATH]
    if not sweep:
        assert one_pass()[1] == "collected" and engine.reads == order and not engine.removals
        sweep = True
    one_pass()
    assert engine.removals == ["proj-new"] and _call_records(tmp_path, request.task_id) != saved
    assert len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


def _saved_by_an_older_host(host):
    """Until ``host`` is undone, saved finals name no terminal, as before ``terminal_answer_identity`` existed."""
    from ouroboros import observability, review_substrate

    persist = observability.persist_call

    def unnamed(value):
        return {key: unnamed(item) for key, item in value.items() if key != "terminal_answer_identity"} if (
            isinstance(value, dict)) else value

    def older(root, *, payload, manifest=None, **kw):
        return persist(root, payload=unnamed(payload), manifest=unnamed(manifest or {}), **kw)

    for module in (observability, review_substrate):
        host.setattr(module, "persist_call", older)


@pytest.mark.parametrize("kept", ["observed", "storeless", "damaged", "checkpoint", "unobserved", "plain"])
def test_a_final_saved_before_finals_named_their_terminal_rejoins_its_run(tmp_path, registered_review, monkeypatch, kept):
    """The installation is updated while an ended run's earlier answer is owed. The final its older host saved, masked or
    ``plain``, names no terminal; the run's own retained observation does, so another completion is refused before the
    artifact is read. Where no observation is usable the original bytes decide alone; other bytes are refused either way."""
    import errno

    from ouroboros import artifacts, observability
    from ouroboros.evidence_packs import EvidenceCorrupt
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_seat_outcome import answer_identity
    from tests._terminal_answer_pair import B_PATH, LABEL, meta, transient

    engine, fault, observed = registered_review, [], kept not in {"unobserved", "plain"}
    engine.final = json.dumps([{**LABEL, "reason": "The synthetic-witness" if kept == "plain" else _MASKED_REASON}])
    engine.files[B_PATH] = engine.final.encode()
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors["earlier"] = transient()
    emit, start, read = custody.emit, engine.start_run, artifacts.read_actor_source_bytes

    def source(root, task_id, ref, **kw):
        if fault and ref == entry.terminal_source:
            raise fault[0]
        return read(root, task_id, ref, **kw)

    def collect():
        engine.reads.clear()
        custody._CUSTODY.clear()
        return _collect_pending_row(tmp_path, request, slot, actor, None, {}, wait={})

    with monkeypatch.context() as host:
        _saved_by_an_older_host(host)
        if not observed:
            host.setattr(custody, "emit", lambda *a, **kw: a[1] != custody.TERMINAL_OBSERVED and emit(*a, **kw))
        if kept == "storeless":
            host.setattr(engine, "start_run", lambda *a, **kw: {k: v for k, v in start(*a, **kw).items() if k != "storeId"})
        if kept == "checkpoint":
            engine.errors[B_PATH] = transient()
        request, slot, actor = _review_once(tmp_path)
        if kept == "checkpoint":  # an unattended pass then kept the final it could read, beside the look still owed
            del engine.errors[B_PATH]
            assert collect()[1] == "deferred"
    entry = custody.replay(tmp_path)["run-1"]
    assert (bool(entry.terminal_source), bool(entry.daemon_store_id)) == (observed, kept != "storeless")
    suffix = "_review_session_answer" if kept == "checkpoint" else "_response"
    address = {"task_id": request.task_id, "call_id": actor["operation_id"] + suffix}
    manifest, old, _ = observability.read_call_payload(tmp_path, **address)
    assert "terminal_answer_identity" not in json.dumps([manifest, old])
    assert ("synthetic-witness" in json.dumps(old)) is (kept == "plain")
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", source)
    engine.errors.clear()
    look = engine.get_run_with_earlier_output
    engine.get_run_with_earlier_output = lambda *a, **kw: {**look(*a, **kw), "lastSeq": 99}
    assert collect()[1] == "deferred"  # a look that answered for another completion is still owed, never a lasting gap
    engine.get_run_with_earlier_output = look
    if kept == "damaged":
        fault.append(OSError(errno.EIO, "the observation does not read now"))
    if observed:
        if not fault:
            engine.detail["summary"]["finishedAt"] = "2026-12-24T09:00:01Z"
        assert collect()[1] == "deferred" and B_PATH not in engine.reads
        engine.detail["summary"].pop("finishedAt", None)
        fault[:] = [EvidenceCorrupt("the observation is damaged")] if fault else []
    engine.files[B_PATH] = engine.final.replace("synthetic-witness", "different-file-x").encode()
    assert collect()[1] == "deferred" and engine.reads.count(B_PATH) == 1
    engine.files[B_PATH] = engine.final.encode()
    recovered, fact = collect()
    assert fact == "collected" and recovered.quorum_contribution and engine.reads.count(B_PATH) == 1
    provenance = recovered.usage["verdict_provenance"]
    assert {k: provenance[f"raw_transcript_{k}"] for k in ("sha256", "chars")} == answer_identity(engine.final)
    assert len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("witness", ["kept", "checkpoint", "unread", "lost"])
def test_an_unsettled_review_keeps_the_terminal_its_old_final_was_read_from(tmp_path, registered_review, monkeypatch, witness):
    """The older host observed the terminal, but its settlement was refused, so a cold collector observes the run again.
    Another completion with the same last event and the same final bytes is booked and refused, on every pass: it never
    replaces the observation the unstamped final is proved by. An observation that does not read now keeps its place
    too; one that is lost proves no mismatch, so the final's exact bytes decide."""
    import errno
    from types import SimpleNamespace

    from ouroboros import artifacts, delegate_custody_usage
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_seat_outcome import answer_identity
    from ouroboros.tools import review_helpers
    from tests._terminal_answer_pair import B_PATH, LABEL, meta, transient

    engine, told, fault = registered_review, [], {"unread": OSError(errno.EIO, "not now"), "lost": FileNotFoundError("gone")}.get(witness)
    engine.final = json.dumps([{**LABEL, "reason": _MASKED_REASON}])
    engine.files[B_PATH] = engine.final.encode()
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors["earlier"] = transient()
    emit, read = custody.emit, artifacts.read_actor_source_bytes

    def source(root, task_id, ref, **kw):
        if fault and ref["sha256"] == original["sha256"]:
            raise fault
        return read(root, task_id, ref, **kw)

    def collect():
        engine.reads.clear()
        custody._CUSTODY.clear()
        return _collect_pending_row(tmp_path, request, slot, actor, SimpleNamespace(task_lifecycle_bound=False), {}, wait={})

    with monkeypatch.context() as host:
        _saved_by_an_older_host(host)
        host.setattr(custody, "emit", lambda *a, **kw: a[1] != custody.SETTLED and emit(*a, **kw))
        if witness == "checkpoint":
            engine.errors[B_PATH] = transient()
        request, slot, actor = _review_once(tmp_path)
        if witness == "checkpoint":
            del engine.errors[B_PATH]
            assert collect()[1] == "deferred"
    entry = custody.replay(tmp_path)["run-1"]
    original = entry.terminal_source
    assert original and not entry.settled and len(ledger_rows(tmp_path)) == 1
    monkeypatch.setattr(artifacts, "read_actor_source_bytes", source)
    monkeypatch.setattr(delegate_custody_usage, "_EMITTED_SESSION_USAGE", {})
    monkeypatch.setattr(review_helpers, "emit_review_usage", lambda *_, **kw: told.append(engine.reads[:]))
    engine.errors.clear()
    engine.detail["summary"]["finishedAt"] = "2026-12-24T09:00:01Z"
    if witness != "lost":
        assert [collect()[1], collect()[1]] == ["deferred", "deferred"] and B_PATH not in engine.reads
        assert told == [["detail"]]
        entry, fault = custody.replay(tmp_path)["run-1"], None
        assert entry.settled and entry.terminal_source == original
        assert collect()[1] == "deferred" and B_PATH not in engine.reads
        engine.detail["summary"].pop("finishedAt")
    recovered, fact = collect()
    assert fact == "collected" and recovered.quorum_contribution and engine.reads.count(B_PATH) == 1
    provenance = recovered.usage["verdict_provenance"]
    assert {k: provenance[f"raw_transcript_{k}"] for k in ("sha256", "chars")} == answer_identity(engine.final)
    assert told == [["detail"]] and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


def test_a_work_engines_owed_report_is_asked_of_that_engine_alone(tmp_path, registered_review, monkeypatch):
    """A blocker's reviewer ran on the deployment's work engine, which only the run's own custody row names. The sweep asks
    that engine for the report still owed and releases there; the owned engine is never asked, and a work engine that now
    serves another store answers for nothing."""
    from ouroboros import execution_domain
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.review_seat_outcome import read_review_producer_receipt
    from tests._terminal_answer_pair import A_PATH, B_PATH, LATCH, A, meta, transient

    engine = registered_review
    engine.engine_ref = {"kind": execution_domain.WORK_ENGINE, "descriptor": "/srv/work/control-api.json",
                         "store": engine.store_identity}
    engine.final = json.dumps([LATCH])
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final)
    engine.earlier, engine.errors = meta(A_PATH, A), {"earlier": transient()}
    request, _, actor = _review_once(tmp_path)
    assert actor["usage"]["verdict_method"] == "paired_final_blocker" and actor["quorum_contribution"]
    assert custody.replay(tmp_path)["run-1"].engine_ref == engine.engine_ref and not engine.removals
    engine.errors, other = {}, type(engine)()
    other.engine_ref, other.store_identity = {**engine.engine_ref, "store": "other-store"}, "other-store"
    other.operations = engine.operations
    other.get_run_with_earlier_output = lambda *a, **kw: pytest.fail("another store holds no answer of this run")
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway",
                        lambda **kw: pytest.fail("the owned engine never ran this reviewer"))
    for reached, words in ((other, None), (engine, A)):
        custody._CUSTODY.clear()
        monkeypatch.setattr(execution_domain, "work_gateway", lambda ref, **kw: reached)
        retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: pytest.fail("no owned registration"))
        _, (_, saved, _) = read_review_producer_receipt(tmp_path, request.task_id, actor["operation_id"])
        assert saved["message"]["earlier_assistant_output"].get("text") == words
        assert engine.removals == (["proj-new"] if words else []) and not other.removals
    assert saved["producer_outcome"]["quorum_contribution"] and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize("registered", [True, False], ids=["temporary-project", "operator-ephemeral"])
def test_one_shot_cannot_trade_an_owed_stopped_answer_for_cleanup(tmp_path, registered_review, caplog, registered):
    from contextlib import nullcontext

    from ouroboros.delegate_registration_policy import operator_review_scope
    from ouroboros.review_session_custody import reread_stopped_output
    from ouroboros.tools.review_multi_model import review_request_task_id
    from scripts.contributor_review_evidence import _seat_records
    from scripts.contributor_session_evidence import retire_review_registrations
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine = registered_review
    engine.detail["summary"]["state"] = "failed"
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors[B_PATH] = transient()
    checkout = str(tmp_path / "checkout")
    engine.engine_version = "6.7.0"
    request = _agent_request(surface="result_review", task_id=review_request_task_id(None), session_root=checkout)
    slot = _agent_slot()
    with nullcontext() if registered else operator_review_scope(checkout):
        [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM()).actors
    assert bool(custody.replay(tmp_path)["run-1"].project_id) is registered
    assert bool(engine.start_requests[0]["scope"].get("ephemeral")) is not registered
    assert actor["operation_state"] == "settled" and actor["usage"]["partial_output"]["retry"] == "transient"
    seat = {"operation_id": actor["operation_id"], "seat_id": slot.slot_id, "outcome": actor["outcome"],
            "operation_state": actor["operation_state"], "status": "error"}
    record = {"task_id": "", "state": "settled", "rows": [seat]}
    retire_review_registrations(tmp_path, record)
    assert not engine.removals and ("registration is still in use" in caplog.text) is registered
    engine.errors.clear()
    retire_review_registrations(tmp_path, record)
    assert engine.removals == (["proj-new"] if registered else [])
    assert len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1
    reads = engine.reads[:]
    [packet] = _seat_records(record, tmp_path)
    partial = reread_stopped_output(tmp_path, actor)
    assert packet["status"] == "error" and packet["stopped_output"] == partial
    assert partial["text"] == engine.final and not partial["votes"] and engine.reads == reads


def test_commit_reference_projects_only_its_saved_stop_evidence(tmp_path, registered_review, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import review_ledger, review_pause
    from ouroboros.review_session_custody import reread_stopped_output
    from ouroboros.review_state_custody import commit_stop_checkpoints
    from ouroboros.tools.commit_gate import _recorded_review, settle_commit_review_ledger
    from ouroboros.tools.git_review_cycle import _review_custody_pending
    from ouroboros.tools.registry import ToolContext
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine = registered_review
    engine.detail["summary"]["state"] = "failed"
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors[B_PATH] = transient()
    request, slot = _agent_request(surface="multi_model_review", retry_key="commit-wave"), _agent_slot()
    [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM()).actors
    ctx = ToolContext(drive_root=tmp_path, repo_dir=tmp_path, system_repo_dir=tmp_path, task_id=request.task_id)
    ctx._last_triad_raw_results = [actor]
    assert not _review_custody_pending(ctx) and not _review_custody_pending(ctx, counted_only=True)
    record_id = settle_commit_review_ledger(ctx, "Synthetic commit feedback")
    ledger_before = review_ledger.load_record(tmp_path, record_id)
    assert ledger_before["state"] == "settled" and ledger_before["rows"][0]["operation_id"] == actor["operation_id"]
    duties = []
    monkeypatch.setattr(review_pause, "watch_left_review", lambda *a, **kw: None)
    monkeypatch.setattr(review_pause, "owe_unwaited_review", lambda *a, **kw: duties.append(kw))
    assert not review_pause.watch_commit_settlement(ctx, retry_key=request.retry_key, attempt=1, record_id="record")
    assert duties == [{"surface": "commit", "attempt": 1, "retry_key": request.retry_key, "record_id": "record",
                       "left": "stop_read", "attempt_root": tmp_path}]
    seat = {"seat_id": slot.slot_id, "operation_id": actor["operation_id"], "status": "error"}
    attempt = SimpleNamespace(task_id=request.task_id, triad_raw_results=[actor], scope_raw_result={}, review_record_id=record_id)
    record, result = {"rows": [seat]}, {"rows": [seat.copy()]}
    commit_stop_checkpoints(tmp_path, attempt, record, result)
    assert "stopped_outputs" not in result
    engine.errors.clear()
    reread_stopped_output(tmp_path, actor)
    reads = engine.reads[:]
    commit_stop_checkpoints(tmp_path, attempt, {"rows": [{**seat, "operation_id": "elsewhere"}]}, result)
    assert "stopped_outputs" not in result
    commit_stop_checkpoints(tmp_path, attempt, record, result)
    [evidence] = result["stopped_outputs"]
    assert evidence["text"] == engine.final and not evidence["votes"] and result["rows"] == [seat]
    bound_record, handback = _recorded_review(ctx, attempt)
    assert bound_record == ledger_before and handback["stopped_outputs"] == [evidence]
    assert engine.reads == reads and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1


@pytest.mark.parametrize(("adopted", "has_earlier"), [(False, True), (True, True), (False, False)],
                         ids=["creator", "settled-adopter", "established-no-earlier-turn"])
def test_registration_keeps_a_live_blockers_earlier_report_owed_after_its_vote(tmp_path, registered_review, adopted, has_earlier):
    from ouroboros.delegate_collection import collect_terminal
    from ouroboros.delegate_custody_current import held_runs
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.delegate_invocation import invocation_state
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.review_seat_outcome import owed_earlier_source, read_review_producer_receipt
    from tests._bound_registration import owner_facts
    from tests._store_shared import seed_result
    from tests._terminal_answer_pair import A_PATH, B_PATH, LATCH, A, meta, permanent, transient

    engine = registered_review
    engine.final = json.dumps([LATCH])
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final)
    engine.earlier = meta(A_PATH, A)
    engine.errors["earlier"] = transient()
    request, slot = _agent_request(surface="result_review", task_id="t-agent", session_root=str(tmp_path)), _agent_slot()
    if adopted:
        engine.canonical_root = str(tmp_path.resolve())
        engine.registrations.append(engine.canonical_root)
        creator = custody.RunCustody(task_id="other-owner", run_id="creator-run", project_id="proj-new",
            route_id="codex", project_owned=True, ledger_root=str(tmp_path),
            **owner_facts(store=engine.store_identity, root=engine.canonical_root))
        assert custody.record_started(tmp_path, creator)
        assert custody.settle_run(tmp_path, engine, creator, _terminal_detail("Already saved ordinary output"))["settled"]
        collect_terminal(tmp_path, creator.run_id, gateway=engine)
        engine.reads.clear()
        seed_result(tmp_path, creator.task_id, {"task_id": creator.task_id, "status": "completed"})
    [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM()).actors
    assert ("run-1" not in held_runs(tmp_path)) is adopted  # the indexed sibling read is necessary
    assert actor["signal"] == "FAIL" and actor["quorum_contribution"] and not engine.removals
    assert actor["operation_state"] == "settled" and actor["usage"]["verdict_method"] == "paired_final_blocker"
    foreign = permanent("a replacement engine has no such run")
    foreign.problem = {"context": {"storeId": "foreign-store"}}
    engine.errors["earlier"] = foreign
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
    _, (_, saved, _) = read_review_producer_receipt(tmp_path, request.task_id, actor["operation_id"])
    assert not engine.removals and saved["message"]["earlier_assistant_output"]["retry"] == "transient"
    assert saved["message"]["session_transcript"] == engine.final and saved["producer_outcome"]["quorum_contribution"]
    engine.errors.clear()
    if not has_earlier:
        engine.earlier = None
    custody._CUSTODY.clear()
    retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
    assert engine.removals == ["proj-new"]
    reads = engine.reads[:]
    actor, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
    assert fact == "collected" and actor.signal == "FAIL" and actor.quorum_contribution
    if has_earlier:
        assert actor.usage["paired_output"]["earlier"]["text"] == A and not actor.usage["paired_output"]["votes"]
    else:
        run = custody.replay(tmp_path)["run-1"]
        invocation = {**invocation_state(tmp_path, run.invocation_id), "invocation_id": run.invocation_id}
        # The old answer checkpoint still carries its transient gap after archival; the later receipt says none.
        assert owed_earlier_source(tmp_path, run, invocation, actor.recovery_binding,
                                   saved["message"]["earlier_assistant_output"]) == {}
    assert engine.reads == reads and len(engine.start_requests) == 1 and len(ledger_rows(tmp_path)) == (2 if adopted else 1)


@pytest.mark.parametrize("delivery", ["report", "stopped", "late-report", "permanent-gap", "unposted-bill",
                                      "late-observation", "unposted-observation"])
def test_system_review_record_keeps_the_exact_report_or_ended_run_evidence(tmp_path, registered_review, monkeypatch, delivery):
    from pathlib import Path

    from ouroboros import deep_self_review, usage_accounting
    from ouroboros.delegate_custody_reconcile import retire_registrations
    from ouroboros.observability import persist_call, read_call_payload
    from ouroboros.review_ledger import load_record
    from ouroboros.reviewer_slot_config import ConfiguredReviewerSlot
    from ouroboros.tools import review_change
    from ouroboros.tools.registry import ToolContext
    from ouroboros.tools.review_collection import record_read
    from tests._terminal_answer_pair import B_PATH, meta, permanent, transient

    target = "fake-review=fake-small"
    row = ConfiguredReviewerSlot("report-seat", "agent_session", target, session_target=target, access="readonly")
    monkeypatch.setattr(review_change, "system_review_row", lambda *_: row)
    monkeypatch.setattr(review_change, "_system_tree", lambda _: ("1" * 40, "2" * 40))
    monkeypatch.setattr(deep_self_review, "deep_review_route", lambda _: ("", target))
    monkeypatch.setattr(deep_self_review, "_retrieving_task", lambda *_, **kw: (_MASKABLE, {
        "memory": {"inlined": 0, "total": 0, "dispositions": {}}, "required_sources": [],
        "bible_chars": 0, "governance_manifest": {}}))
    engine = registered_review
    engine.final = "The whole report includes a verified source at the end."
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.files[B_PATH] = engine.final.encode()
    if delivery in {"stopped", "unposted-bill"}:
        engine.detail["summary"]["state"] = "failed"
    if delivery in {"stopped", "late-report"}:
        engine.errors[B_PATH] = transient()
    elif delivery in {"permanent-gap", "unposted-observation"}:
        engine.errors[B_PATH] = permanent()
    elif delivery == "unposted-bill":
        def money_unavailable(*args, **kwargs):
            raise OSError("isolated test: usage store cannot write yet")

        bill = usage_accounting.record_subscription_session
        monkeypatch.setattr(usage_accounting, "record_subscription_session", money_unavailable)
    elif delivery == "report":
        first_prompt = True

        def one_failed_prompt(*args, **kwargs):
            nonlocal first_prompt
            if kwargs.get("call_type") == "deep_self_review_prompt" and first_prompt:
                first_prompt = False
                raise OSError("test: prompt write failed once")
            return persist_call(*args, **kwargs)

        monkeypatch.setattr("ouroboros.observability.persist_call", one_failed_prompt)
    if delivery in {"late-observation", "unposted-observation"}:
        emit = custody.emit
        monkeypatch.setattr(custody, "emit", lambda *a, **kw: False if a[1] == custody.TERMINAL_OBSERVED else emit(*a, **kw))
    root = Path(__file__).resolve().parents[1]
    ctx = ToolContext(repo_dir=root, system_repo_dir=root, drive_root=tmp_path, task_id="system-report")
    result = review_change.run_system_review(ctx, reviewer="report-seat", llm=FakeLLM())
    delivered = delivery in {"report", "late-observation"}
    assert result["report_delivered"] is delivered
    record = load_record(tmp_path, result["record_id"])
    assert result["usage"].get("system_review_producer")
    assert record["rows"][0]["system_review_producer"] == result["usage"]["system_review_producer"]
    op = result["usage"]["system_review_producer"]["operation_id"]
    manifest, prompt, _ = read_call_payload(tmp_path, task_id=ctx.task_id, call_id=f"{op}_prompt")
    assert manifest["full_payload_redacted"] is True and "compute_digest(payload)" not in prompt["session_prompt"]
    assert "compute_digest(payload)" in engine.start_requests[0]["prompt"]  # do not hash the masked copy as the start
    pure_reads = engine.reads[:]
    source = record_read(ctx, record, {}, read_only=True)["system_review_source"]
    assert engine.reads == pure_reads  # no transport even while stopped words are still owed
    if delivery in {"late-observation", "unposted-observation"}:
        from ouroboros.delegate_collection import observe_run

        entry = custody.replay(tmp_path)["run-1"]
        assert entry.settled and not entry.terminal_source and not engine.removals
        before, body_before, _ = read_call_payload(tmp_path, task_id=ctx.task_id, call_id=f"{op}_response")
        assert not before["producer_complete"]
        monkeypatch.setattr(custody, "emit", emit)
        engine.errors[B_PATH] = permanent("report artifact no longer exists")
        if delivery == "late-observation":
            assert observe_run(tmp_path, entry, engine.detail)
        custody._CUSTODY.clear()
        retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
        source = record_read(ctx, record, {}, read_only=True)["system_review_source"]
        assert source["message"] == body_before["message"]
        assert custody.replay(tmp_path)["run-1"].terminal_source
        after, body_after, _ = read_call_payload(tmp_path, task_id=ctx.task_id, call_id=f"{op}_response")
        assert after["producer_complete"] and after["full_payload_ref"] == before["full_payload_ref"]
        assert body_after == body_before
        assert engine.reads == pure_reads + (["detail"] if delivery == "unposted-observation" else [])
    if delivery in {"stopped", "late-report"}:
        assert not engine.removals and source["message"]["session_transcript_retry"] == "transient"
        engine.errors.clear()
        saved = _call_records(tmp_path, ctx.task_id)
        for last in ["earlier", B_PATH] if delivery == "late-report" else [B_PATH]:  # the generation closes in this read
            engine.reads.clear()
            retire_registrations(tmp_path, lambda: None if last in engine.reads else (set(), ()), gateway_factory=lambda: engine)
            assert engine.reads[-1] == last and not engine.removals and _call_records(tmp_path, ctx.task_id) == saved
        source = record_read(ctx, record, {}, read_only=False)["system_review_source"]
    elif delivery == "unposted-bill":
        assert source["evidence_only"] and source["message"]["session_transcript"] == engine.final
        assert not ledger_rows(tmp_path) and not engine.removals and not custody.replay(tmp_path)["run-1"].settled
        monkeypatch.setattr(usage_accounting, "record_subscription_session", bill)
        custody.reconcile_orphaned_runs(tmp_path, set(), gateway_factory=lambda: engine)
        assert custody.replay(tmp_path)["run-1"].settled and engine.reads == pure_reads
        retire_registrations(tmp_path, lambda: (set(), ()), gateway_factory=lambda: engine)
        assert engine.reads == pure_reads
    assert engine.removals == ["proj-new"] and len(engine.start_requests) == len(ledger_rows(tmp_path)) == 1
    assert source["evidence_only"] is not delivered
    if delivery in {"permanent-gap", "unposted-observation"}:
        assert "http_404" in source["message"]["session_transcript_gap"]
    else:
        assert source["message"]["session_transcript"] == engine.final
    if not delivered:
        assert not (tmp_path / "memory" / "deep_review.md").exists()


@pytest.mark.parametrize("old_engine", [False, True], ids=["supported", "old-refuses"])
def test_new_operator_session_uses_its_own_namespace_without_moving_the_review_root(tmp_path, registered_review, old_engine):
    from ouroboros.delegate_registration_policy import operator_review_scope

    engine = registered_review
    engine.engine_version = "6.6.0" if old_engine else "6.7.0"
    path = str(tmp_path / "checkout")
    request, slot = _agent_request(session_root=path, retry_key="operator"), _agent_slot()
    with operator_review_scope(path):
        [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM()).actors
    assert not engine.registrations and not engine.project_lookups
    if old_engine:
        assert not engine.start_requests
        assert actor["failure_code"] == "operator_review_scope_unavailable"
    else:
        [body] = engine.start_requests
        assert body["scope"] == {"kind": "project", "root": path, "ephemeral": True}
        assert body["access"] == "readonly" and body["mode"] == "ask"


@pytest.mark.parametrize("cold", [False, True])
def test_optional_look_does_not_strand_a_one_shot_all_clear(tmp_path, registered_review, cold):
    from dataclasses import asdict

    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.tools.review_multi_model import review_request_task_id
    from scripts.contributor_session_evidence import retire_review_registrations
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine = registered_review
    engine.final = '[]\nNO_FINDINGS'
    engine.files[B_PATH] = engine.final.encode()
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors["earlier"] = transient()
    if cold:
        engine.errors[B_PATH] = transient()
    request, slot, actor = _review_once(tmp_path, review_request_task_id(None))
    if cold:
        assert actor["operation_state"] == "in_flight" and not engine.removals
        del engine.errors[B_PATH]
        recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
        assert fact == "collected" and not engine.removals
        actor = asdict(recovered)
    assert actor["quorum_contribution"] and not actor["usage"].get("earlier_answer_read_pending")
    seat = {"operation_id": actor["operation_id"], "seat_id": slot.slot_id, "outcome": actor["outcome"],
            "operation_state": actor["operation_state"], "status": "responded"}
    retire_review_registrations(tmp_path, {"task_id": "", "state": "settled", "rows": [seat]})
    assert engine.removals == ["proj-new"] and len(engine.start_requests) == 1


def test_one_shot_retries_only_its_completed_readers_after_the_panel(tmp_path, registered_review):
    from ouroboros.delegate_custody_usage import project_retirement_lock
    from ouroboros.review_operation import _collect_pending_row
    from ouroboros.tools.review_multi_model import review_request_task_id
    from scripts.contributor_session_evidence import retire_review_registrations
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine = registered_review
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors[B_PATH] = transient()
    request, slot, actor = _review_once(tmp_path, review_request_task_id(None))
    row = custody.replay(tmp_path)["run-1"]
    assert row.project_owned and actor["operation_state"] == "in_flight"
    engine.errors.clear()
    with project_retirement_lock(tmp_path, row.project_id, engine=row):
        recovered, fact = _collect_pending_row(tmp_path, request, slot, actor, None, {})
    assert fact == "collected" and recovered.quorum_contribution and not engine.removals
    seat = {"operation_id": recovered.operation_id, "seat_id": slot.slot_id, "outcome": recovered.outcome,
            "operation_state": recovered.operation_state, "status": "responded"}
    record = {"task_id": "", "state": "settled", "rows": [seat]}
    retire_review_registrations(tmp_path, {**record, "state": "pending"})
    retire_review_registrations(tmp_path, {**record, "rows": [{**seat, "operation_id": "other"}]})
    assert not engine.removals
    retire_review_registrations(tmp_path, record)
    retire_review_registrations(tmp_path, record)
    assert engine.removals == ["proj-new"] and len(engine.start_requests) == 1
    assert not custody.replay(tmp_path)["run-1"].project_owned


@pytest.mark.parametrize("first", ["cancel", "reconcile"])
def test_another_settler_cannot_archive_a_review_before_its_reader(tmp_path, registered_review, first):
    engine = registered_review
    read = engine.get_run

    def race(rid, **kw):
        engine.get_run = read
        row = custody.replay(tmp_path)[rid]
        if first == "cancel":
            assert custody.cancel_and_verify(tmp_path, engine, row, "stop")["state"] == "succeeded"
        else:
            assert custody._reconcile_one(tmp_path, engine, row)["settled"]
        assert engine.reads == ["detail"]  # no bulk collection on either control path
        custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
        return read(rid, **kw)

    engine.get_run = race
    _, _, actor = _review_once(tmp_path, "api_skill_review")  # manual: no task row
    assert actor["raw_text"] == engine.final and actor["quorum_contribution"]
    assert engine.removals == ["proj-new"] and len(ledger_rows(tmp_path)) == 1


def test_busy_registration_on_manual_rejoin_does_not_cost_an_answer_or_a_send(tmp_path, registered_review):
    from ouroboros.delegate_registration_policy import operator_review_scope
    from ouroboros.delegate_custody_usage import project_retirement_lock
    from ouroboros.usage_accounting import UsageScope, usage_scope
    from tests._terminal_answer_pair import B_PATH, meta, transient

    engine, state = registered_review, {}
    scope = UsageScope(drive_root=tmp_path, task_id="api_skill_review", source="review_substrate", non_task_operation=True)
    engine.detail["primaryOutput"] = meta(B_PATH, engine.final, engine.final[:8])
    engine.errors[B_PATH] = transient()
    with usage_scope(scope), pytest.raises(RuntimeError, match="never read from a preview"):
        _run_session_directly(tmp_path, retry_state=state, task_id=scope.task_id)
    entry = custody.replay(tmp_path)["run-1"]
    assert entry.review_owned and entry.settled and not engine.removals and state["pending_invocation_id"] == entry.invocation_id
    engine.errors.clear()
    assert not engine.start_requests[0]["scope"].get("ephemeral")
    with usage_scope(scope), operator_review_scope(engine.registrations[0]), project_retirement_lock(tmp_path, entry.project_id, engine=entry):
        answer = _run_session_directly(tmp_path, retry_state=state, task_id=scope.task_id)
    assert answer["text"] == engine.final and not answer["settlement"]["project_retired"]
    assert not state and engine.start_keys == [entry.invocation_id] and not engine.removals
    custody.retire_settled_registrations(tmp_path, engine, live_task_ids=set())
    assert not engine.removals and len(ledger_rows(tmp_path)) == 1  # The raw call has no saved producer answer.


def test_unresolvable_truncated_output_refuses_instead_of_judging_a_preview(tmp_path, fake_route):
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fake_route.detail = _terminal_detail("head…", truncated=True, path="primary.md",
                                         reported_bytes=999_999)
    fake_route.artifact_error = ClaudexorUnavailable("http_410", "reclaimed", status_code=410)
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    actor = result.actors[0]
    assert actor["status"] == "error"
    assert "never read from a preview" in actor["error"]
    # And it is refused ONCE. The session SUCCEEDED and was fully billed; only
    # reading its transcript back failed, deterministically (the artifact is
    # reclaimed — a second identical fetch cannot find it). Relaunching bought a
    # second billed session and no second verdict.
    assert sum(len(inst.start_requests) for inst in fake_route.instances) == 1


def test_transport_retry_reuses_the_pending_invocation_id(tmp_path, fake_route):
    """Job-4 scheme: an indefinite start failure leaves the invocation PENDING,
    and the slot's permitted retry presents the SAME wire key with the same
    body, so the engine can return the run it already accepted."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    result = run_review_request(_agent_request(), slots=[_agent_slot()],
                                drive_root=tmp_path, llm=FakeLLM())
    assert result.actors[0]["status"] == "ok"  # the retry launched and finished
    keys = [k for inst in fake_route.instances for k in inst.start_keys]
    assert len(keys) == 2 and keys[0] == keys[1]
    bodies = [b for inst in fake_route.instances for b in inst.start_requests]
    assert bodies[0] == bodies[1]  # byte-identical replay, maxSeconds included



@pytest.fixture(autouse=True)
def _real_roots(tmp_path):
    """These reviews belong to real task trees: their roots exist before any session bills."""
    from ouroboros.task_results import write_task_result
    for root in ("t-root", "stored-root"):
        write_task_result(tmp_path, root, "running", root_task_id=root)


def _lineage_scope(*, skill_review=False):
    from ouroboros.usage_accounting import UsageScope

    review = ({
        "category": "skill_review_review", "source": "review_substrate",
        "review_skill": "happy_farm", "review_wave_id": "wave-restart",
        "review_slot_id": "skill-triad-2",
    } if skill_review else {})
    return UsageScope(
        task_id="t-agent", root_task_id="t-root", parent_task_id="t-parent", **review,
    )


def _custody_rows(drive_root):
    return [json.loads(line) for line in
            custody.event_log_path(drive_root).read_text().splitlines() if line.strip()]


def _seed_started_review_invocation(
    drive_root, *, invocation_id="inv-started", request_task_id="t-b",
    custody_task_id="t-b", run_id="run-started",
):
    """Write the exact request + STARTED facts an interrupted retry recovers."""
    route_id = "stored-review"
    request = {
        "prompt": "review this",
        "instructions": "stored review instructions",
        "authPreference": "subscription",
        "mode": "ask",
        "access": "readonly",
        "scope": {"kind": "project", "root": "/tmp/fake-repo"},
        "harnesses": [route_id],
        "primaryHarness": route_id,
        "maxSeconds": 30,
        "model": "stored-model",
        "effort": "xhigh",
        "outputSchema": {"type": "object"},
    }
    assert custody.record_start_requested(
        drive_root, run_id="", task_id=request_task_id,
        idempotency_key="stored-logical-key", invocation_id=invocation_id,
        max_seconds=30, request=request, project_id="proj-owned",
        project_owned=True, route=route_id, surface="scope_review",
        slot_id="scope_slot_1", root_task_id="stored-root",
        parent_task_id="stored-parent",
    )
    entry = custody.RunCustody(
        run_id=run_id, task_id=custody_task_id, route_id=route_id,
        model="stored-model", project_id="proj-owned", project_owned=True, source="review_substrate",
        root_task_id="stored-root", parent_task_id="stored-parent",
        ledger_root=str(drive_root), idempotency_key="stored-logical-key",
        invocation_id=invocation_id,
    )
    assert custody.record_started(drive_root, entry, shape={
        "effort": "xhigh", "access": "readonly", "mode": "ask",
        "isolation": "", "delegated": False, "root": "/tmp/fake-repo",
        "surface": "scope_review", "slot_id": "scope_slot_1",
    })


def test_started_invocation_recovery_reuses_exact_durable_custody(
    tmp_path, fake_route, monkeypatch,
):
    """#167: an already-STARTED retry is wait-only.

    It reuses the original custody/request identity, ignores current route and
    quota drift, and never writes a second STARTED row.
    """
    from ouroboros import subagents

    invocation_id = "inv-started-happy"
    _seed_started_review_invocation(tmp_path, invocation_id=invocation_id)
    custody._CUSTODY.clear()  # prove recovery from the durable rows, not the memo
    state = {"pending_invocation_id": invocation_id}

    monkeypatch.setenv(REVIEW_SESSION_ROUTE_ENV, "drifted-route=drifted-model:low")
    health_calls = []

    def _health_must_not_run(*args, **kwargs):
        health_calls.append((args, kwargs))
        raise AssertionError("route health is admission, not recovery")

    monkeypatch.setattr(subagents, "route_health", _health_must_not_run)
    fake_route.detail = _terminal_detail(
        '{"findings": []}', conformance="passed", model="stored-model",
    )

    facts = _run_session_directly(tmp_path, retry_state=state)

    gateway = fake_route.instances[-1]
    assert gateway.start_requests == [] and gateway.start_keys == []
    assert health_calls == []
    assert gateway.run_gets == ["run-started"]
    assert gateway.project_lookups == [] and gateway.registrations == []
    assert gateway.removals == []  # this historical START has no bound registration receipt
    assert facts["run_id"] == "run-started"
    assert facts["route_id"] == "stored-review"
    assert facts["model"] == "stored-model"
    assert facts["schema_asked"] is True
    assert facts["custody_durable"] is True
    assert facts["idempotent_recovery"] is True
    assert facts["settlement"]["settled"] is True
    assert state == {}

    rows = _custody_rows(tmp_path)
    started = [row for row in rows if row["type"] == custody.STARTED]
    assert len(started) == 1, started
    assert started[0]["route"] == "stored-review"
    assert started[0]["model"] == "stored-model"
    assert started[0]["effort"] == "xhigh"
    assert started[0]["project_id"] == "proj-owned"
    assert started[0]["project_owned"] is True
    assert started[0]["idempotency_key"] == "stored-logical-key"
    assert custody.open_runs(tmp_path) == []


@pytest.mark.parametrize(
    "case,request_owner,custody_owner,expected_lookup",
    [
        ("foreign", "durable-owner", "durable-owner", custody.FOREIGN),
        ("unknown", "claimant", "claimant", custody.UNKNOWN),
        ("durable_owner_mismatch", "durable-owner", "claimant", custody.OWNED),
    ],
)
def test_started_invocation_recovery_refuses_unproven_ownership_without_effects(
    tmp_path, fake_route, monkeypatch, case, request_owner, custody_owner,
    expected_lookup,
):
    """#167: the CURRENT task is claimant, and refusal consumes nothing."""
    from ouroboros import subagents
    from ouroboros.review_execution import ReviewRouteUnavailable

    invocation_id = f"inv-started-{case}"
    _seed_started_review_invocation(
        tmp_path, invocation_id=invocation_id, request_task_id=request_owner,
        custody_task_id=custody_owner,
    )
    custody._CUSTODY.clear()
    before = _custody_rows(tmp_path)
    state = {"pending_invocation_id": invocation_id}
    lookup_calls = []
    real_lookup = custody.lookup

    def _tracked_lookup(drive_root, claimant, run_id):
        lookup_calls.append((drive_root, claimant, run_id))
        if case == "unknown":
            return custody.UNKNOWN, None
        return real_lookup(drive_root, claimant, run_id)

    def _health_must_not_run(*_args, **_kwargs):
        raise AssertionError("unowned recovery reached route health")

    monkeypatch.setattr(custody, "lookup", _tracked_lookup)
    monkeypatch.setattr(subagents, "route_health", _health_must_not_run)

    with pytest.raises(ReviewRouteUnavailable, match="corroborate ownership"):
        _run_session_directly(tmp_path, task_id="claimant", retry_state=state)

    assert [(claimant, run_id) for _drive, claimant, run_id in lookup_calls] == [
        ("claimant", "run-started")
    ]
    if case != "unknown":
        assert real_lookup(tmp_path, "claimant", "run-started")[0] == expected_lookup
    assert state == {"pending_invocation_id": invocation_id}
    assert fake_route.instances == []  # no gateway means no poll, POST, or retirement
    assert _custody_rows(tmp_path) == before
    assert not any(row["type"] in (
        custody.PROJECT_RETIRED, custody.SETTLED, custody.LEDGER_RECORDED,
    ) for row in before)


def test_custody_rows_carry_lineage_from_the_bound_usage_scope(tmp_path, fake_route):
    """#112: BOTH custody writers — the pre-POST request row and the STARTED
    row — carry root/parent from the ambient UsageScope (the coordinator binds
    review_usage_scope per slot thread). Unbound stays EMPTY: the settlement
    layer owns the task_id fallback convention, never these writers."""
    from ouroboros.usage_accounting import usage_scope

    with usage_scope(_lineage_scope()):
        _run_session_directly(tmp_path, task_id="t-agent")

    rows = _custody_rows(tmp_path)
    requested = [r for r in rows if r["type"] == custody.START_REQUESTED]
    started = [r for r in rows if r["type"] == custody.STARTED]
    assert requested and started
    for row in (requested[-1], started[-1]):
        assert row["root_task_id"] == "t-root", row
        assert row["parent_task_id"] == "t-parent", row

    # No ambient scope → empty lineage, never an `or task_id` fallback here.
    custody._CUSTODY.clear()
    _run_session_directly(tmp_path / "unbound", task_id="t-agent")
    unbound = [r for r in _custody_rows(tmp_path / "unbound")
               if r["type"] == custody.STARTED]
    assert unbound and unbound[-1]["root_task_id"] == ""
    assert unbound[-1]["parent_task_id"] == ""


def test_restart_reconciliation_settles_review_spend_to_the_recorded_root(
    tmp_path, fake_route, monkeypatch
):
    """#112 Path A: a run whose worker died before settling is reconciled by
    the SUPERVISOR (no ambient scope). The replayed custody must carry the
    recorded lineage, so the subscription-session ledger row lands on the real
    root "t-root" — not on the review's own task id as a fake root."""
    import ouroboros.usage_accounting as ua
    from ouroboros.usage_accounting import usage_scope

    # The live run's ledger write fails, leaving an unsettled STARTED row.
    with monkeypatch.context() as m:
        m.setattr(ua, "record_subscription_session",
                  lambda *a, **k: (_ for _ in ()).throw(RuntimeError("ledger down")))
        with usage_scope(_lineage_scope(skill_review=True)):
            facts = _run_session_directly(tmp_path, task_id="t-agent")
    assert facts["settlement"]["settled"] is False

    # Restart: the in-process memo is gone and no scope is bound.
    custody._CUSTODY.clear()
    outcomes = custody.reconcile_orphaned_runs(
        tmp_path, running_task_ids=set(), gateway_factory=lambda: FakeGateway(),
    )
    assert [o["action"] for o in outcomes] == ["settle_attempted"]

    ledger = ledger_rows(tmp_path)
    sessions = [r for r in ledger if r.get("kind") == "subscription_session"]
    assert sessions, "reconciliation must write the subscription-session row"
    assert sessions[-1]["task_id"] == "t-agent"
    assert sessions[-1]["root_task_id"] == "t-root", sessions[-1]
    assert sessions[-1]["parent_task_id"] == "t-parent"
    assert (sessions[-1]["category"], sessions[-1]["source"]) == (
        "skill_review_review", "review_substrate",
    )
    assert (
        sessions[-1]["review_skill"], sessions[-1]["review_wave_id"],
        sessions[-1]["review_slot_id"],
    ) == ("happy_farm", "wave-restart", "skill-triad-2")


def test_pending_invocation_recovery_replays_the_recorded_lineage(tmp_path, fake_route):
    """#112 Path B: a start whose POST outcome stayed unknown leaves ONLY the
    START_REQUESTED row, and that record must carry the lineage rather than any
    ambient scope — the stored record is the single source of a replay's facts.

    Who replays it changed with issue #1006: this invocation belongs
    to a REVIEW panel, and the review substrate rejoins it by its own exact key
    (``review_session_custody``). The delegation sweep therefore RETAINS it
    instead of re-POSTing it, which would bind a second reviewer nobody asked
    for. The general recovery-and-replay mechanism for the task's own delegation
    stays pinned in ``tests/test_delegated_run_custody.py``.
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.usage_accounting import usage_scope

    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    state: dict = {}
    with usage_scope(_lineage_scope(skill_review=True)):
        with pytest.raises(ClaudexorUnavailable):
            _run_session_directly(tmp_path, task_id="t-agent", retry_state=state)
    assert state["pending_invocation_id"]

    pending = custody.pending_invocations(tmp_path)
    assert len(pending) == 1
    record = pending[0]
    assert record["root_task_id"] == "t-root"
    assert record["parent_task_id"] == "t-parent"
    assert (record["category"], record["source"]) == (
        "skill_review_review", "review_substrate",
    )
    assert (record["review_skill"], record["review_wave_id"], record["review_slot_id"]) == (
        "happy_farm", "wave-restart", "skill-triad-2",
    )

    # The delegation sweep names the owner and stands down: no POST, no bound
    # run, and the invocation is still there for its panel to rejoin.
    result = custody._recover_pending_invocation(tmp_path, FakeGateway(), record)
    assert result == {
        "invocation_id": record["invocation_id"], "task_id": "t-agent",
        "action": "invocation_retained", "reason": "review_panel_owns_invocation",
    }
    assert [r for r in _custody_rows(tmp_path)
            if r["type"] == custody.STARTED
            and r.get("recovered_from_pending_invocation")] == []
    assert custody.pending_invocations(tmp_path) == pending


def test_retry_replays_the_stored_route_and_registers_nothing_new(tmp_path, fake_route,
                                                                 monkeypatch):
    """A retry replays the STORED invocation, so every fact about it comes from the
    record — not from the environment as it stands at retry time.

    The old order computed the current route's project, key and schema ask BEFORE
    reading the pending invocation, so a retry POSTed the recorded body while checking
    the health of a route the run never used, re-registering a project the original
    attempt already bound, and writing a durable record that contradicted the bytes on
    the wire.
    """
    from ouroboros import subagents
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_session_preparation import review_first_start_window

    # Attempt 1: indefinite failure leaves the invocation PENDING.
    state: dict = {}
    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    with pytest.raises(ClaudexorUnavailable):
        _run_session_directly(tmp_path, retry_state=state, timeout_sec=901)
    pending = state["pending_invocation_id"]
    assert pending
    first_gateway = fake_route.instances[-1]
    [first_request] = first_gateway.start_requests
    assert first_request["maxSeconds"] == 901
    assert first_gateway.start_keys == [pending]

    # The environment is RECONFIGURED between the attempts.
    monkeypatch.setenv(REVIEW_SESSION_ROUTE_ENV, "other-route=other-model:high")
    before = [len(i.registrations) for i in fake_route.instances]
    health_calls = []

    def _health_must_not_run(*args, **kwargs):
        health_calls.append((args, kwargs))
        raise AssertionError("route health is fresh admission, not idempotent recovery")

    monkeypatch.setattr(subagents, "route_health", _health_must_not_run)

    with review_first_start_window(900.0, 100.0, lambda: 105.25):
        facts = _run_session_directly(tmp_path, retry_state=state, timeout_sec=895)

    assert facts["idempotent_recovery"] is True
    # The replay ran the ORIGINAL route, not the reconfigured one.
    assert facts["route_id"] == "fake-review"
    retry_gateway = fake_route.instances[-1]
    assert retry_gateway.start_requests[0]["primaryHarness"] == "fake-review"
    assert retry_gateway.start_requests[0]["harnesses"] == ["fake-review"]
    # The original request already passed admission. A fresh health snapshot can
    # drift while the first POST's outcome is unknown, so recovery joins by the
    # stored body/key and never re-admits it.
    assert health_calls == []
    # No project lookup or registration happened on the retry: the original
    # attempt's project rides the record.
    assert retry_gateway.project_lookups == []
    assert retry_gateway.registrations == []
    assert sum(before) == sum(len(i.registrations) for i in fake_route.instances)
    # Same wire key and complete request at the gateway boundary.
    assert retry_gateway.start_requests == [first_request]
    assert retry_gateway.start_keys == first_gateway.start_keys == [pending]


def test_retry_refuses_typed_when_the_stored_prompt_diverges(tmp_path, fake_route):
    """The replay sends the RECORDED bytes. If this call describes a different review,
    that is a typed refusal — never a silent review of something else."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import ReviewRouteUnavailable

    state: dict = {}
    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    with pytest.raises(ClaudexorUnavailable):
        _run_session_directly(tmp_path, retry_state=state, prompt="review THIS")

    with pytest.raises(ReviewRouteUnavailable, match="prompt"):
        _run_session_directly(tmp_path, retry_state=state, prompt="review SOMETHING ELSE")
    with pytest.raises(ReviewRouteUnavailable, match="session root"):
        _run_session_directly(tmp_path, retry_state=state, prompt="review THIS",
                              root="/tmp/other-repo")


@pytest.mark.parametrize("stage", ["launch_fence", "ConnectTimeout", "WriteTimeout", "answered_400"])
def test_only_a_start_proven_unsent_retires_the_registration_it_orphaned(tmp_path, fake_route, monkeypatch, stage):
    """A start the launch fence refused before its POST, or whose POST our client could not send, provably bound no
    run, so the project it created is retired and its token dies. An engine 400 answering an entered POST is no
    such proof (#3138: an accepted command can answer its own start with a 4xx): the registration and the token
    stay, the outcome unknown."""
    from ouroboros import review_execution
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.review_execution import ReviewRouteUnavailable

    from tests._bound_registration import enable_start_registry
    from tests._delegated_transport_shared import never_connected

    enable_start_registry(monkeypatch, fake_route)
    # This start registers the project itself (nothing pre-existing to reuse).
    fake_route.project_unregistered, cut = True, stage in ("ConnectTimeout", "WriteTimeout")
    if stage == "launch_fence":
        def fenced(*_args, **_kwargs):
            raise OwnerPauseRefused("owner_pause_fenced")
        monkeypatch.setattr(review_execution, "run_operation", fenced)
    else:
        fake_route.start_error = (never_connected(getattr(httpx, stage)) if cut else
                                  ClaudexorUnavailable("bad_request", "nope", status_code=400))
    state: dict = {}
    with pytest.raises((ClaudexorUnavailable, ReviewRouteUnavailable)):
        _run_session_directly(tmp_path, retry_state=state)

    gateway = fake_route.instances[-1]
    assert gateway.registrations == ["/tmp/fake-repo"]
    [token] = [row["invocation_id"] for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_REQUESTED]
    fate = custody.invocation_record(tmp_path, token)["state"]
    failed = [r for r in custody.custody_rows(tmp_path) if r.get("type") == custody.START_FAILED]
    if stage != "answered_400":  # a definitely unsent invocation is retired, never replayed
        assert (gateway.removals, fate, "pending_invocation_id" in state) == (["proj-new"], "failed_definite", False)
        assert len(gateway.start_requests) == cut
        assert [(r["definite"], r.get("unsent_proof"), "start_sent" in r) for r in failed] == [
            (True, {"transport": stage} if cut else None, False)]
    else:
        assert (gateway.removals, fate, state.get("pending_invocation_id")) == ([], "pending", token)
        assert [(r["definite"], r["project_retention_reason"]) for r in failed] == [
            (False, "start_outcome_unknown_run_may_exist")]


@pytest.mark.parametrize("cause", [httpx.ConnectTimeout, httpx.WriteTimeout])
@pytest.mark.parametrize("closed", [True, False], ids=["closure-recorded", "closure-lost"])
def test_a_seat_whose_create_is_proven_unsent_reads_alike_live_and_recovered(
        tmp_path, fake_route, monkeypatch, closed, cause):
    """No run began, so there is no session to settle, whoever reads the seat. Without its durable closure the
    start stays open under its token, for lookup only: neither a settled session nor another send."""
    from ouroboros import review_custody, review_operation
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
    from tests._delegated_transport_shared import never_connected

    monkeypatch.setattr(review_custody, "_NO_RESEND", {})  # a lookup-only seat is never bought again in its process
    if not closed:
        emit = custody.emit
        monkeypatch.setattr(custody, "emit", lambda root, kind, payload, **kw: (
            kind != custody.START_FAILED and emit(root, kind, payload, **kw)))
    fake_route.start_error = never_connected(cause)
    request, slot = _agent_request(), _agent_slot()
    [live] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM()).actors
    [start] = [row for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_REQUESTED]
    token = start["invocation_id"]
    assert sum(len(gateway.start_requests) for gateway in fake_route.instances) == 1
    assert custody.invocation_record(tmp_path, token)["state"] == ("failed_definite" if closed else "pending")
    assert (live["operation_state"], live["failure_code"], live["usage"]["pending_invocation_id"]) == (
        ("not_dispatched", "daemon_unreachable", "") if closed else ("in_flight", REVIEW_START_LOOKUP_ONLY, token)), live
    recovered, _ = review_operation._observe_delegated_review(
        tmp_path, request, slot, {**live, "pending_invocation_id": token}, start["operation_id"])
    assert recovered.operation_state == ("not_dispatched" if closed else "custody_lost")


@pytest.mark.parametrize("cause", [httpx.ConnectTimeout, httpx.WriteTimeout, httpx.ReadTimeout])
@pytest.mark.parametrize("ends", ["cancelled", "expired"])
def test_a_stop_or_deadline_before_a_second_attempt_never_hides_a_start_closed_unsent(
        tmp_path, fake_route, monkeypatch, ends, cause):
    """The work is stopped, or its time runs out, between a failed start and the seat's second attempt. A start closed
    unsent has nothing left to send, so the seat keeps that failure and reads as never sent. A start whose answer was
    lost could be sent again under its key, and there the stop or the deadline prevents it."""
    from ouroboros import review_substrate
    from tests._delegated_transport_shared import never_connected

    clock, passed, lost = review_substrate.monotonic_now, [0.0], cause is httpx.ReadTimeout

    def cancelled(_ctx):  # the second attempt's first check; its deadline is read right after
        passed[0] = 3600.0 if ends == "expired" else 0.0
        return ends == "cancelled"

    monkeypatch.setattr(review_substrate, "review_retry_cancelled", cancelled)
    monkeypatch.setattr(review_substrate, "monotonic_now", lambda: clock() + passed[0])
    fake_route.start_error = never_connected(cause)
    [seat] = run_review_request(_agent_request(), slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM()).actors
    [start] = [row for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_REQUESTED]
    token = start["invocation_id"]
    assert sum(len(gateway.start_requests) for gateway in fake_route.instances) == 1
    assert custody.invocation_record(tmp_path, token)["state"] == ("pending" if lost else "failed_definite")
    assert (seat["operation_state"], seat["usage"]["pending_invocation_id"]) == (
        ("in_flight", token) if lost else ("not_dispatched", "")), seat
    assert lost or seat["failure_code"] == "daemon_unreachable"


@pytest.mark.parametrize("cause", [httpx.ConnectTimeout, httpx.WriteTimeout])
@pytest.mark.parametrize("first_lands", ["the reissue's request", "the first send's closure"])
def test_a_first_send_and_its_reissue_never_both_decide_one_start(tmp_path, fake_route, monkeypatch, first_lands, cause):
    """A seat's caller can stop waiting while its sender is still at it, and an engine that names no store takes
    the same start again. The row that lands first decides: a reissue on record keeps the start and its registration
    against the closure of the first send, which was not whole; a start that closure ended is not sent again, an
    isolated checkout's too, which holds no registration lock to order the two."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_execution import ReviewRouteUnavailable
    from ouroboros.review_session_custody import REVIEW_START_LOOKUP_ONLY
    from tests._delegated_transport_shared import never_connected

    overtaken = first_lands == "the reissue's request"
    root = "/tmp/fake-repo" if overtaken else str(tmp_path / "state" / "review_checkouts" / "tok" / "repo")
    if overtaken:
        fake_route.project_unregistered = True
    else:
        pathlib.Path(root).mkdir(parents=True)
    first, again, sent, failures, record = {}, {}, [], {}, custody.record_start_requested
    reading, closed = threading.Event(), threading.Event()

    def run(name, state):
        with pytest.raises((ClaudexorUnavailable, ReviewRouteUnavailable)) as failure:
            _run_session_directly(tmp_path, root=root, retry_state=state)
        failures[name] = failure.value

    def reissue():  # as another pass of the panel reads the seat, while its first sender lives on
        again.update(first)
        run("reissue", again)

    other = threading.Thread(target=reissue)

    def start_run(_gateway, _request, *, idempotency_key=""):
        sent.append(idempotency_key)
        if len(sent) == 2:
            raise ClaudexorUnavailable("daemon_unreachable", "accepted, its reply lost", status_code=0)
        other.start()
        other.join(15) if overtaken else reading.wait(15)
        raise never_connected(cause)

    def recorded(drive, **row):
        if row["invocation_id"] in sent and not overtaken:
            reading.set()  # the reissue has read the open start
            closed.wait(15)
        return record(drive, **row)

    monkeypatch.setattr(fake_route, "start_run", start_run)
    monkeypatch.setattr(custody, "record_start_requested", recorded)
    run("first send", first)
    closed.set()
    other.join(15)
    [token] = {row["invocation_id"] for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_REQUESTED}
    definite = [row for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_FAILED and row["definite"]]
    fate = custody.invocation_record(tmp_path, token)["state"]
    if overtaken:
        assert (sent, fate, definite) == ([token, token], "pending", []), failures
        assert failures["first send"].code == REVIEW_START_LOOKUP_ONLY  # the reissue may have begun a run
        assert first["pending_invocation_id"] == again["pending_invocation_id"] == token
        assert not [project for gateway in fake_route.instances for project in gateway.removals]
    else:
        assert reading.is_set() and (sent, fate, len(definite)) == ([token], "failed_definite", 1), failures
        assert failures["reissue"].code == "review_custody_lost" and "pending_invocation_id" not in first


@pytest.mark.parametrize("code,status", [("daemon_unreachable", 0), ("daemon_busy", 503),
                                       ("daemon_unavailable", 503)])
def test_unknown_outcome_retains_the_registration_and_says_why(tmp_path, fake_route, code, status):
    """A transport error leaves the POST's fate UNKNOWN: a run may be live against
    this registration, so it is RETAINED and the durable row names the reason."""
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    fake_route.project_unregistered = True
    fake_route.start_error = ClaudexorUnavailable(code, "RPC unavailable", status_code=status)
    state: dict = {}
    with pytest.raises(ClaudexorUnavailable):
        _run_session_directly(tmp_path, retry_state=state)

    assert fake_route.instances[-1].removals == []
    assert [row["invocation_id"] for row in custody.pending_invocations(tmp_path)] == [state["pending_invocation_id"]]
    rows = [json.loads(ln) for ln in
            custody.event_log_path(tmp_path).read_text(encoding="utf-8").splitlines() if ln.strip()]
    failed = [r for r in rows if r.get("type") == custody.START_FAILED]
    assert failed and failed[-1]["project_retention_reason"] == (
        "start_outcome_unknown_run_may_exist"), failed[-1]


def test_started_run_reports_whether_its_custody_row_landed(tmp_path, fake_route,
                                                            monkeypatch):
    """record_started's answer is a FACT the caller needs: a run whose authoritative
    row did not land is custodied by this process alone, and reporting a plainly
    started run over that state is how a live run becomes unfindable."""
    import ouroboros.delegate_custody as custody_mod

    assert _run_session_directly(tmp_path)["custody_durable"] is True

    monkeypatch.setattr(custody_mod, "record_started", lambda *_a, **_k: False)
    assert _run_session_directly(tmp_path)["custody_durable"] is False


def test_session_is_never_restarted_for_format_repair(tmp_path, fake_route, monkeypatch):
    """5.5: a resend over bad output performs local extraction over the already
    collected transcript — the session is not relaunched."""
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail("prose without a verdict")
    monkeypatch.setenv("OUROBOROS_FINALIZATION_GRACE_SEC", "0")
    llm = FakeLLM(reply="UNEXTRACTABLE")
    from datetime import datetime, timedelta, timezone

    deadline = (datetime.now(timezone.utc) + timedelta(seconds=60)).isoformat()
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(deadline_at=deadline),
                         slot=_agent_slot(transport_timeout_sec=17),
                         call_id="c1", call_type="scope_review",
                         custody_root=tmp_path),
        llm=llm,
    )
    first = executor.execute()
    second = executor.execute()  # the coordinator's permitted resend
    assert len(fake_route.instances) == 1
    assert len(fake_route.instances[0].start_requests) == 1
    assert first.raw_text == second.raw_text == "prose without a verdict"
    assert len(llm.calls) == 2  # local extraction ran each time, no new session
    assert all(0 < call["timeout"] <= 17 for call in llm.calls)
    assert llm.calls[1]["timeout"] <= llm.calls[0]["timeout"]


def test_a_pool_exhausted_terminal_is_typed_like_a_spent_window(tmp_path, fake_route):
    """Cross-repo forward-compat (B1): a newer engine reports a spent credential POOL
    with its own RunFailureCode. A DATED pool gets the same timer-healing semantics and
    exception class — with the ORIGINAL code preserved, never relabelled. An unknown code stays the
    generic typed refusal (fail-open: old engines emit code:null and behave as today)."""
    from ouroboros.gateways.claudexor import (
        ClaudexorSubscriptionWindowExhausted, ClaudexorUnavailable)
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    detail = _exhausted_window_detail()
    detail["summary"]["failure"]["code"] = "credential_pool_exhausted"
    fake_route.detail = detail
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-pool", call_type="scope_review",
                         custody_root=tmp_path),
        llm=FakeLLM(),
    )
    with pytest.raises(ClaudexorSubscriptionWindowExhausted) as excinfo:
        executor.execute()
    assert excinfo.value.code == "credential_pool_exhausted"
    assert excinfo.value.reset_at == "2030-01-01T00:00:00Z"

    detail = _exhausted_window_detail()
    detail["summary"]["failure"]["code"] = "some_future_code"
    fake_route.detail = detail
    custody._CUSTODY.clear()
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(),
                         call_id="c-unknown", call_type="scope_review",
                         custody_root=tmp_path / "b"),
        llm=FakeLLM(),
    )
    with pytest.raises(ClaudexorUnavailable) as generic:
        executor.execute()
    assert not isinstance(generic.value, ClaudexorSubscriptionWindowExhausted)
    assert generic.value.code == "some_future_code"


def test_pending_retry_replays_the_stored_credential_pin(tmp_path, fake_route):
    """Phase D1 on the RECOVERY path: the stored request is the durable pin
    carrier. A pinned slot whose first attempt died mid-flight must replay as
    PINNED on the wire. Live route health is fresh admission and cannot block
    recovery of a POST whose provider outcome is still unknown."""
    import dataclasses

    from ouroboros import subagents
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.subagents import parse_subagent_harness

    pinned = dataclasses.replace(parse_subagent_harness("fake-review=fake-small"),
                                 profile_id="acct-pinned")

    # Attempt 1: pinned start dies indefinite; the invocation stays PENDING.
    state: dict = {}
    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    with pytest.raises(ClaudexorUnavailable):
        _run_session_directly(tmp_path, retry_state=state, session_route=pinned)
    assert state["pending_invocation_id"]

    # Attempt 2: the row now reads permanently unavailable (the agy shape).
    fake_route.start_error = None
    fake_route.catalog_entry["status"] = "unavailable"
    fake_route.catalog_entry["enabled"] = False
    health_calls = []

    def _health_must_not_run(*args, **kwargs):
        health_calls.append((args, kwargs))
        raise AssertionError("pending replay must not consult current route health")

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(subagents, "route_health", _health_must_not_run)
        facts = _run_session_directly(tmp_path, retry_state=state, session_route=pinned)

    assert facts["idempotent_recovery"] is True
    assert health_calls == []
    retry_starts = [r for inst in fake_route.instances for r in inst.start_requests]
    assert retry_starts[-1]["credentialProfileId"] == "acct-pinned"


def test_pending_invocation_checkpoint_precedes_provider_post(
    tmp_path, fake_route, monkeypatch,
):
    from ouroboros.delegate_custody import START_REQUESTED

    checkpoints = []
    original_start = FakeGateway.start_run

    def _start_after_checkpoint(self, request, *, idempotency_key=""):
        assert checkpoints == [idempotency_key]
        return original_start(self, request, idempotency_key=idempotency_key)

    monkeypatch.setattr(FakeGateway, "start_run", _start_after_checkpoint)

    facts = _run_session_directly(
        tmp_path,
        operation_id="op-checkpoint",
        pending_invocation_checkpoint=lambda invocation_id: checkpoints.append(
            invocation_id
        ),
    )

    assert facts["run_id"] == "run-1"
    assert checkpoints == [fake_route.instances[-1].start_keys[0]]
    requested = [
        row for row in _custody_rows(tmp_path)
        if row.get("type") == START_REQUESTED
    ][-1]
    assert requested["surface"] == "scope_review"
    assert requested["slot_id"] == "scope_slot_1"
    assert requested["operation_id"] == "op-checkpoint"

def test_retry_of_a_pinned_session_replays_without_fresh_account_health(
    tmp_path, fake_route, monkeypatch,
):
    """A pending retry replays its admitted pin without consulting live health."""
    from ouroboros import subagents
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.subagents import DelegationRoute

    pinned = DelegationRoute(route_id="fake-review", model="fake-small",
                             effort="low", profile_id="pinned-account")
    state: dict = {}
    fake_route.start_error = ClaudexorUnavailable("daemon_unreachable", "boom", status_code=0)
    with pytest.raises(ClaudexorUnavailable):
        _run_session_directly(tmp_path, retry_state=state, session_route=pinned)
    assert state["pending_invocation_id"]

    # The setting drifts to another route between the attempts.
    monkeypatch.setenv(REVIEW_SESSION_ROUTE_ENV, "other-route=other-model:high")
    health_calls = []

    def _health_must_not_run(*args, **kwargs):
        health_calls.append((args, kwargs))
        raise AssertionError("pending replay must not be blocked by current account health")

    monkeypatch.setattr(subagents, "route_health", _health_must_not_run)

    facts = _run_session_directly(tmp_path, retry_state=state)

    assert health_calls == []
    retry_gateway = fake_route.instances[-1]
    assert retry_gateway.start_requests[0]["credentialProfileId"] == "pinned-account"
    # And the fresh STARTED custody row carries the pin, symmetric with the
    # delegate lane, so the receipt line can disclose a requested-vs-ran drift.
    started = [r for r in _custody_rows(tmp_path) if r["type"] == custody.STARTED]
    assert started and started[-1]["profile_id"] == "pinned-account"
    assert facts["run_id"]


# ---------------------------------------------------------------------------
# #1547 link 3: a `succeeded` seen at the slot deadline is paid evidence
# ---------------------------------------------------------------------------


class _DeadlineWitnessLLM(FakeLLM):
    """Records what the stop axes say at the moment the extraction call is made."""

    def chat(self, **kwargs):
        import time

        from ouroboros.model_wait import dispatch_deadline_remaining_sec

        self.remaining_at_send = dispatch_deadline_remaining_sec()
        self.sent_at = time.monotonic()
        return super().chat(**kwargs)


def _late_success_executor(tmp_path, fake_route, monkeypatch, *, llm, seen_by, window=1.0):
    """A run still `running` through the whole slot budget whose natural
    `succeeded` is first seen either by the spent window's last read or by the
    verify read of the slot-deadline cancel (completion wins).

    The runtime's poll clock is test-local: it moves only by the runtime's own sleeps,
    each really slept so the slot's execution deadline does expire, and the run turns
    `succeeded` on the read the runtime itself makes with its window spent. No setup,
    custody or host stall can then move the success relative to the window. Returns the
    executor and the slot budget each of the runtime's reads was made with."""
    import time
    from types import SimpleNamespace

    from ouroboros import review_execution as rx
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    fake_route.nonterminal = True
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail("narrative first\n[]\nNO_FINDINGS")
    clock, reads, observe, original = [0.0], [], rx._observe_session, FakeGateway.get_run

    def sleep(seconds):
        time.sleep(seconds)
        clock[0] += seconds

    def observe_session(gateway, run_id, remaining, streak):
        reads.append(remaining)
        if seen_by == "spent_read" and remaining <= 0:
            FakeGateway.nonterminal = False  # it finished during the window's last sleep
        return observe(gateway, run_id, remaining, streak)

    def get_run(self, run_id, **kw):
        if seen_by == "verify_read" and self.cancels:
            FakeGateway.nonterminal = False
        return original(self, run_id, **kw)

    monkeypatch.setattr(rx, "time", SimpleNamespace(monotonic=lambda: clock[0], sleep=sleep))
    monkeypatch.setattr(rx, "_observe_session", observe_session)
    monkeypatch.setattr(FakeGateway, "get_run", get_run)
    if seen_by == "spent_read":
        # The subject is what the deadline read DOES with a `succeeded` it sees, not whether a
        # loaded test host schedules the read's worker thread inside its 1 ms wall bound: the
        # fake answers synchronously (the bound itself is pinned by the delegate_progress tests).
        from ouroboros import delegate_progress

        monkeypatch.setattr(delegate_progress, "_strict_poll",
                            lambda gateway, run_id, timeout: gateway.get_run(run_id, timeout_sec=timeout))
    return AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(timeout_sec=window),
                         call_id="c-late", call_type="scope_review", custody_root=tmp_path),
        llm=llm), reads


@pytest.mark.parametrize("seen_by, cancels", [("spent_read", []), ("verify_read", ["review_slot_timeout"])])
def test_a_success_first_seen_at_the_slot_deadline_is_accepted_and_extracted_past_the_slot_deadline(
        tmp_path, fake_route, monkeypatch, seen_by, cancels):
    """The deadline discovers `succeeded`: the verdict is accepted
    (``late_success_accepted``) and its light-model extraction runs on the
    operation's own wait — the slot's expired execution deadline no longer says
    ``deadline`` to the send. When the cancel's verify read is what found it,
    the cancel was still written under ``review_slot_timeout``."""
    import time

    from ouroboros.model_wait import execution_deadline_scope

    llm = _DeadlineWitnessLLM()
    executor, reads = _late_success_executor(tmp_path, fake_route, monkeypatch, llm=llm, seen_by=seen_by)
    slot_deadline = time.monotonic() + 1.0
    with execution_deadline_scope(slot_deadline, review_slot_id="scope_slot_1"):
        result = executor.execute()
    assert reads[-1] == 0 and all(budget > 0 for budget in reads[:-1]), \
        "the run read `running` inside its window; the runtime's last read was its spent one"
    assert llm.calls, "the late verdict was extracted, not dropped"
    assert llm.sent_at >= slot_deadline, "the slot deadline had really expired by the extraction send"
    assert llm.remaining_at_send is None, "the expired SLOT deadline must not reach the paid verdict's extraction"
    assert result.usage["late_success_accepted"] is True and result.usage["extraction"]
    assert empty_array_is_verified_clean(result.raw_text)
    assert [reason for _rid, reason in fake_route.instances[0].cancels] == cancels


def test_the_calendar_deadline_still_interrupts_the_late_verdict_phase(tmp_path, fake_route, monkeypatch):
    """Only the slot's execution deadline is lifted for the paid verdict: an
    explicit calendar ``deadline_at`` stays a stop axis of the extraction send."""
    import time

    from ouroboros.model_wait import calendar_scope, execution_deadline_scope

    llm = _DeadlineWitnessLLM()
    executor, _reads = _late_success_executor(tmp_path, fake_route, monkeypatch, llm=llm, seen_by="verify_read")
    with calendar_scope("2000-01-01T00:00:00+00:00"), \
            execution_deadline_scope(time.monotonic() + 1.0, review_slot_id="scope_slot_1"):
        result = executor.execute()
    assert llm.remaining_at_send == 0.0, "a spent calendar deadline is still visible to the send"
    assert result.usage["late_success_accepted"] is True
    assert [reason for _rid, reason in fake_route.instances[0].cancels] == ["review_slot_timeout"]


def test_a_success_read_inside_the_slot_budget_is_not_marked_late(tmp_path, fake_route):
    """The ordinary path keeps its ordinary record: ``late_success_accepted`` is False."""
    result = run_review_request(_agent_request(), slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM())
    assert result.actors[0]["status"] == "ok"
    assert result.actors[0]["usage"]["late_success_accepted"] is False
    assert fake_route.instances[0].cancels == []


def test_a_run_cancelled_at_the_slot_deadline_is_not_accepted_and_times_out_typed(tmp_path, fake_route, monkeypatch):
    """A `cancelled`/`failed` terminal the deadline read sees is never a late
    acceptance: the slot ends as the honest typed timeout, as today."""
    from ouroboros.review_execution import AgentSessionReviewExecutor, ReviewAssignment

    fake_route.nonterminal = True
    original = FakeGateway.get_run

    def get_run(self, run_id, **kw):
        if self.cancels:
            return _terminal_detail("", state="cancelled")
        return original(self, run_id, **kw)

    monkeypatch.setattr(FakeGateway, "get_run", get_run)
    executor = AgentSessionReviewExecutor(
        ReviewAssignment(request=_agent_request(), slot=_agent_slot(timeout_sec=1),
                         call_id="c-cancelled", call_type="scope_review", custody_root=tmp_path),
        llm=FakeLLM())
    with pytest.raises(TimeoutError, match="host-cancelled"):
        executor.execute()
    assert "late_success_accepted" not in executor._session_usage


def test_a_started_run_blind_to_its_deadline_stays_in_flight_through_the_real_substrate(
        tmp_path, fake_route, monkeypatch):
    """#1547 link 2, end to end: the run starts, every read of it fails (daemon
    unreachable) through the whole slot budget and the deadline cancel cannot be
    verified either. The drain hands back the slot as ``in_flight`` at its
    deadline; the worker's own settlement, projected by the real substrate from
    ``ReviewPollUnavailable``, keeps that seat ``in_flight`` with its pending
    token and run id — never settled, never a $0 retry."""
    import threading
    from types import SimpleNamespace

    from ouroboros import review_custody as custody_mod
    from ouroboros import review_execution as rx
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.review_custody import _attempt_key

    def blind(self, run_id, **_kw):
        self.run_gets.append(run_id)
        raise ClaudexorUnavailable("daemon_unreachable", "connection refused", status_code=0)

    def unreachable_cancel(self, run_id, *, reason=""):
        self.cancels.append((run_id, reason))
        raise ClaudexorUnavailable("daemon_unreachable", "connection refused", status_code=0)

    settled, worker_actors = threading.Event(), []
    original_settle = custody_mod._settle_review_attempt

    def spy_settle(entry, slot, actor, **kwargs):
        worker_actors.append(actor)
        try:
            return original_settle(entry, slot, actor, **kwargs)
        finally:
            settled.set()

    monkeypatch.setattr(FakeGateway, "get_run", blind)
    monkeypatch.setattr(FakeGateway, "cancel_run", unreachable_cancel)
    monkeypatch.setattr(rx, "_SESSION_POLL_SEC", 0.05)
    monkeypatch.setattr(custody_mod, "_settle_review_attempt", spy_settle)
    ctx = SimpleNamespace(task_id="t-agent", drive_root=tmp_path, budget_drive_root=tmp_path,
                          pending_events=[], event_queue=None)
    request, slot = _agent_request(retry_key="scope:t-agent"), _agent_slot(timeout_sec=0.5)
    result = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM(), usage_ctx=ctx)
    drained = result.actors[0]
    assert drained["operation_state"] == "in_flight" and drained["late_result_pending"]
    assert settled.wait(10), "the blind worker never settled"
    gateway, worker = fake_route.instances[0], worker_actors[0]
    assert gateway.start_requests and len(gateway.run_gets) >= 2, "started once, observed repeatedly"
    assert [reason for _rid, reason in gateway.cancels] == ["review_slot_timeout"]
    assert worker.status == "error" and worker.operation_state == "in_flight" and worker.late_result_pending
    assert worker.failure_code == "review_poll_unavailable"
    assert worker.usage["review_failure_phase"] == "delivery"
    assert worker.usage["delegated_run_id"] == "run-1" and worker.usage["pending_invocation_id"]
    key = _attempt_key(request, slot)
    assert ctx._review_pending_invocations[key]["pending_invocation_id"] == worker.usage["pending_invocation_id"]
    assert key not in (getattr(ctx, "_review_settled_attempts", None) or {}), \
        "an unobserved live run is not a replayable settled verdict"


class _InterruptedLLM(FakeLLM):
    """The host's separate extraction call dies after the run's whole answer was fetched (the #2989 loss window)."""

    def chat(self, **kwargs):
        self.calls.append(kwargs)
        raise RuntimeError("model_outcome_unknown: response stream was interrupted or malformed")


def _answers(root):
    return sorted(path.name for path in (root / "observability" / "calls").rglob("*review_session_answer*"))


def test_a_runs_whole_answer_is_kept_before_the_host_reads_a_verdict_from_it(tmp_path, fake_route, monkeypatch):
    from ouroboros import delegate_custody_current, observability
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_seat_outcome import read_terminal_answer, stage_terminal_answer_candidate
    from ouroboros.review_session_custody import read_session_answer_checkpoint

    words = "The second return path leaks the lock.\nEverything else reads fine."
    full = words + "\n" + "detail " * 40
    fake_route.manifest_capabilities = {}
    fake_route.detail = _terminal_detail(full[:20], truncated=True, path="primary.md", reported_bytes=len(full.encode()))
    fake_route.artifact_bytes = full.encode()
    fake_route.detail["summary"]["id"] = "run-1"  # the engine's detail names its run, as a real one does
    request = _agent_request(surface="multi_model_review", call_type="multi_model_review")
    slot = _agent_slot()
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=request.task_id)
    llm = _InterruptedLLM()
    result = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=llm)
    assert llm.calls  # the host's own extraction ran and was interrupted, whatever the seat's outcome became
    assert sum(len(inst.start_requests) for inst in fake_route.instances) == 1  # and nothing was sent again
    [name] = _answers(tmp_path)
    operation = name.removesuffix("_review_session_answer.json")
    binding = review_operation_binding(request, slot, operation)
    kept = read_session_answer_checkpoint(tmp_path, binding)
    assert kept["text"] == full and kept["run_id"] == "run-1"
    assert kept["words"]["provenance"] == "redacted_copy" and kept["words"]["checked_by"] == "size"
    assert kept["words"]["words_identity"] == "unknown" and kept["words"]["masked"] == []
    with pytest.raises(ValueError):  # another operation's binding never reads this answer
        read_session_answer_checkpoint(tmp_path, {**binding, "slot_id": "another"})

    # The observation preceded the checkpoint. Expose that same observation both before and after the manifest arrives.
    _no_send(monkeypatch)
    token = kept["invocation_id"]
    invocation = {**custody.invocation_record(tmp_path, token), "invocation_id": token}
    entry = delegate_custody_current.run(tmp_path, "run-1")
    path = observability.call_manifest_path(tmp_path, request.task_id, name.removesuffix(".json"))
    manifest = path.read_bytes()
    path.unlink()
    wait = {}
    stage_terminal_answer_candidate(tmp_path, request, slot, result.actors[0], invocation, wait)
    preview_candidate = wait["candidate"]
    assert preview_candidate["terminal_source"] == entry.terminal_source
    text, words = read_terminal_answer(tmp_path, preview_candidate)
    assert not text and words["provenance"] == "unavailable"
    path.write_bytes(manifest)
    assert delegate_custody_current.run(tmp_path, "run-1").terminal_source == entry.terminal_source

    # Staging the candidate costs only a manifest read even while the full copy is temporarily unavailable.
    ref = json.loads(manifest)["full_payload_ref"]
    read_blob = observability.read_blob_ref

    def busy_checkpoint(root, address, **kwargs):
        if address == ref:
            raise EvidenceUnavailable("the retained checkpoint is temporarily busy", reason="busy")
        return read_blob(root, address, **kwargs)

    with monkeypatch.context() as fault:
        fault.setattr(observability, "read_blob_ref", busy_checkpoint)
        stage_terminal_answer_candidate(tmp_path, request, slot, result.actors[0], invocation, wait)
        candidate = wait["candidate"]
        assert candidate != preview_candidate and candidate["run_state"] == "succeeded"
        assert "checkpoint" in candidate and "terminal_source" not in candidate
        with pytest.raises(EvidenceUnavailable):
            read_terminal_answer(tmp_path, candidate)
    assert read_terminal_answer(tmp_path, candidate) == (full, kept["words"])
    path.write_bytes(manifest + b"\n")  # the content can still parse, but this is a different manifest from the pin
    with pytest.raises(ValueError, match="manifest mismatch"):
        read_terminal_answer(tmp_path, candidate)


def test_a_preview_or_a_run_that_did_not_succeed_keeps_no_answer(tmp_path, fake_route):
    fake_route.detail = _terminal_detail("head…", truncated=True, path="primary.md", reported_bytes=999_999)
    fake_route.detail["summary"]["id"] = "run-1"
    fake_route.artifact_error = __import__("ouroboros.gateways.claudexor", fromlist=["x"]).ClaudexorUnavailable(
        "http_410", "reclaimed", status_code=410)
    run_review_request(_agent_request(surface="multi_model_review", call_type="multi_model_review"),
                       slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM())
    assert _answers(tmp_path) == []
    fake_route.detail = _terminal_detail("partial…", state="failed")
    fake_route.detail["summary"]["id"] = "run-1"
    run_review_request(_agent_request(surface="multi_model_review", call_type="multi_model_review", task_id="t-2"),
                       slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM())
    assert _answers(tmp_path) == []


# ---------------------------------------------------------------------------
# #2989: an already completed run's answer, read through the owning reference
# ---------------------------------------------------------------------------

_WORDS = "I found a problem with the second return path.\nEverything else reads fine."
_MASKABLE = "The retry keeps auth_token = compute_digest(payload) after rotation.\nEverything else reads fine."
_SUBJECT, _RETRY, _CONTRACT, _TASK = "d" * 64, "round-answer", "contract-1", "task-coll"


def _sha(text):
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _answered_wave(root, repo, *, text=_WORDS, checkpoint="verified", reviewed=_SUBJECT, outcome="custody_lost",
                   primary=None, earlier="", final_error=None, earlier_error=None):
    """One session seat whose host collection died while its delegated run succeeded: the run's custody started and
    terminal, the answer kept by the live executor's own reader (``checkpoint`` "verified"), or bound to no identity
    ("unbound"), or to another one ("foreign"), or kept by an older producer only as its bound failed-extraction
    receipt ("none", ``outcome`` "unknown"); then the wave's settled record and the attempt row it names."""
    from dataclasses import asdict
    from types import SimpleNamespace

    from ouroboros import delegate_collection, delegate_custody_current
    from ouroboros import review_ledger as ledger
    from ouroboros.observability import persist_call
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_session_custody import full_session_text
    from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
    from ouroboros.review_state import CommitAttemptRecord, load_state, make_repo_key, update_state

    op, token, run_id = "op-answer", "inv-answer", "run-answer"
    slot = ReviewSlot(slot_id="a", model="opus", route=ReviewRouteKind.AGENT_SESSION)
    request = ReviewRequest(surface="multi_model_review", task_id=_TASK, goal="g", retry_key=_RETRY,
                            call_type="multi_model_review")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=_TASK,
                                                                     contract=_CONTRACT)
    binding = review_operation_binding(request, slot, op)
    persist_call(root, task_id=_TASK, call_id=f"{op}_prompt", call_type="multi_model_review_prompt",
                 payload={"request": asdict(request), "slot": asdict(slot)}, manifest={"review_operation_binding": binding})
    custody.emit(root, custody.START_REQUESTED, {
        "task_id": _TASK, "root_task_id": _TASK, "surface": "multi_model_review", "slot_id": "a", "operation_id": op,
        "invocation_id": token, "request": {"prompt": "g"}})
    custody.emit(root, custody.STARTED, {
        "task_id": _TASK, "root_task_id": _TASK, "source": "review_substrate:multi_model_review",
        "surface": "multi_model_review", "run_id": run_id, "invocation_id": token})
    entry = delegate_custody_current.run(root, run_id)
    primary = {"text": text, "truncated": False} if primary is None else primary
    detail = {"summary": {"state": "succeeded", "id": run_id}, "primaryOutput": primary}
    bound = {**binding, "pending_invocation_id": token}
    if checkpoint == "verified":
        assert full_session_text(None, run_id, detail, checkpoint=(root, entry, binding)) == text
    elif checkpoint == "paired":  # the live reader's checkpoint of a run whose earlier answer the engine also gave
        from ouroboros.review_session_custody import full_session_answer
        from tests._terminal_answer_pair import PairEngine, meta, opted

        detail.update(lastSeq=9, attemptExecution=[{"attemptId": "a01"}])
        engine = PairEngine(opted(detail, meta("final/earlier-assistant-output.md", earlier)), read_error=earlier_error)
        if final_error is not None:
            engine.get_run_artifact = lambda *_args: (_ for _ in ()).throw(final_error)
        try:
            full_session_answer(engine, run_id, detail, checkpoint=(root, entry, binding))
        except RuntimeError:
            pass  # a read that may still heal: the live reader deferred, keeping what it read whole
    elif checkpoint == "none":
        actor = ReviewActorRecord("a", "opus", "error", error="Light extraction outcome unknown", operation_id=op,
                                  operation_state="custody_lost", failure_code="provider_outcome_unknown",
                                  recovery_binding=bound, usage={"delegated_run_id": run_id, "delegated_run_started": True})
        produced = {k: v for k, v in asdict(actor).items() if k not in {"raw_text", "usage", "prompt_ref", "response_ref"}}
        persist_call(root, task_id=_TASK, call_id=f"{op}_error", call_type="multi_model_review_error",
                     payload={"error": actor.error, "usage": actor.usage, "producer_outcome": produced},
                     manifest={"surface": "multi_model_review", "slot_id": "a", "model": "opus",
                               "producer_complete": True, "status": "error", "review_operation_binding": bound})
    else:  # the same address and payload, naming no identity of its words, or another one
        persist_call(root, task_id=_TASK, call_id=f"{op}_review_session_answer", call_type="review_session_answer",
                     keep_raw=False, payload={"run_id": run_id, "invocation_id": token, "text": text},
                     manifest={"review_operation_binding": binding, **({"verified_answer": {
                         "sha256": _sha(text + "!"), "chars": len(text) + 1, "checked_by": "untruncated"}}
                         if checkpoint == "foreign" else {})})
    assert delegate_collection.observe_run(root, entry, detail)
    closed = {"custody_lost": {"operation_state": "custody_lost", "failure_code": "review_custody_lost"},
              "unknown": {"operation_state": "late_settled", "failure_code": "provider_outcome_unknown"}}[outcome]
    seat = {"slot_id": "a", "model_id": "opus", "status": "error", "raw_text": "The producer ended without a verdict.",
            "parsed_items": [], "cost_usd": 0.01, "parts": ["change"], "recovery_binding": bound, "operation_id": op,
            "pending_invocation_id": token, **closed}
    facts = {"task_id": _TASK, "root_task_id": _TASK, "repo_dir": "/nowhere", "goal": "g", "scope": "s",
             "enforcement": "advisory", "blocked": False, "block_reason": "", "triad_raw": [seat],
             "structured": {"started_ts": "2026-11-18T00:00:00+00:00", "brief_texts": {"sha": "BRIEF"},
                            "rows": [{"slot_id": "a", "model": "opus", "route": "agent_session", "effort": "high",
                                      "parts": ["change"], "retrieves": False, "brief_sha": "sha"}]},
             "binding": {"tree_sha": "t" * 40, "parents": ["p" * 40], "diff_sha256": _SUBJECT},
             "binding_fingerprint": _SUBJECT, "review_contract_fingerprint": _CONTRACT, "review_wave_id": "wave-1",
             "retry_key": _RETRY, "lost_seat_terminal": True}
    record = ledger.write_record(root, ledger.build_wave_record(facts, surface="change", drive_root=root))
    attempt = CommitAttemptRecord(
        ts="2026-11-18T00:00:00Z", commit_message="m", status="reviewing", task_id=_TASK, root_task_id=_TASK,
        repo_key=make_repo_key(repo), tool_name="review_change", attempt=1, paid=True,
        review_record_id=record["record_id"], review_retry_key=_RETRY, review_contract_fingerprint=_CONTRACT,
        pre_review_fingerprint=reviewed, triad_raw_results=[seat])
    update_state(root, lambda state: state.record_attempt(attempt))
    return record, load_state(root).attempts[-1], SimpleNamespace(
        task_id=_TASK, drive_root=root, budget_drive_root=root, repo_dir=repo, task_metadata={}, pending_events=[],
        _review_wait_selection=None)


def _no_send(monkeypatch):
    """Every way out of a passive read fails the test: a gateway, an extractor, a model or a wave."""
    def forbidden(*_args, **_kwargs):
        pytest.fail("a passive read contacted a transport, an extractor, a model or a wave")

    for target in ("ouroboros.claudexor_daemon.read_owned_gateway", "ouroboros.claudexor_daemon.ensure_owned_gateway",
                   "ouroboros.review_verdict_extraction._extract_verdict_via_light_model", "ouroboros.llm.LLMClient.chat",
                   "ouroboros.review_substrate.run_review_request"):
        monkeypatch.setattr(target, forbidden)


def _read(ctx, record, attempt):
    from ouroboros.tools.review_collection import collect_change, reference_for

    return collect_change(ctx, reference_for(record, attempt))


@pytest.mark.parametrize(("text", "masks"), [(_WORDS, []), (_MASKABLE, ["secret_literal_assignment"])],
                         ids=["plain", "masked"])
def test_the_owning_reference_reads_a_completed_runs_answer_without_replay_and_keeps_the_failure(
        tmp_path, monkeypatch, text, masks):
    from ouroboros import review_ledger as ledger
    from tests._usage_store_testing import ledger_rows

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(root, repo, text=text)
    _no_send(monkeypatch)
    money = ledger_rows(root)
    seat = _read(ctx, record, attempt)["rows"][0]
    found = seat["original_run_answer"]
    shown = text.replace("compute_digest(payload)", "***REDACTED***")  # what the stored projection keeps
    assert {key: found[key] for key in ("provenance", "words_identity", "checked_by", "masked", "run_id",
                                        "operation_id", "invocation_id")} == {
        "provenance": "redacted_copy", "words_identity": "unknown", "checked_by": "untruncated", "masked": masks,
        "run_id": "run-answer", "operation_id": "op-answer", "invocation_id": "inv-answer"}
    assert found["text"] == shown and (found["copy_sha256"], found["copy_chars"]) == (_sha(shown), len(shown))
    assert "sha256" not in found and "chars" not in found  # the delivered source's own identity is never offered
    [source] = [ref for ref in seat["source_refs"] if ref["role"] == "redacted_run_answer"]
    assert source["ref"]["sha256"] == found["copy_sha256"]
    assert ledger.read_source(root, _TASK, source).decode() == shown  # the standard reader returns exactly those bytes
    # The original failed collection and its verdict stay as they were, beside the answer.
    after = ledger.load_record(root, record["record_id"])
    assert (seat["status"], seat["failure_code"], seat["operation_state"]) == ("error", "review_custody_lost", "custody_lost")
    assert {key: after[key] for key in ("state", "cost", "verdict")} == {key: record[key] for key in ("state", "cost", "verdict")}
    assert after["revision"] == record["revision"] + 1
    # Reading again changes nothing and spends nothing.
    assert _read(ctx, record, attempt)["rows"][0] == seat
    assert ledger.load_record(root, record["record_id"])["revision"] == after["revision"]
    assert ledger_rows(root) == money


def test_an_older_producers_run_is_read_from_its_bound_receipt_and_terminal_output(tmp_path, monkeypatch):
    from ouroboros import review_ledger as ledger

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(root, repo, checkpoint="none", outcome="unknown")
    _no_send(monkeypatch)
    seat = _read(ctx, record, attempt)["rows"][0]
    assert seat["original_run_answer"]["text"] == _WORDS and seat["failure_code"] == "provider_outcome_unknown"
    # Nothing read an earlier answer here (no checkpoint, no engine asked): it is unknown, never absent.
    assert seat["original_run_answer"]["earlier_assistant_output"] == {"unknown": "not_read"}
    assert ledger.load_record(root, record["record_id"])["revision"] == record["revision"] + 1


@pytest.mark.parametrize("case", ["unbound", "foreign", "other_attempt_subject"])
def test_words_no_identity_or_no_attempt_binds_are_never_shown_or_retained(tmp_path, monkeypatch, case):
    from ouroboros import review_ledger as ledger

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(
        root, repo, checkpoint="verified" if case == "other_attempt_subject" else case,
        reviewed="other-subject" if case == "other_attempt_subject" else _SUBJECT)
    _no_send(monkeypatch)
    seat = _read(ctx, record, attempt)["rows"][0]
    assert "original_run_answer" not in seat
    assert not [ref for ref in seat.get("source_refs") or [] if ref["role"].endswith("run_answer")]
    assert ledger.load_record(root, record["record_id"])["revision"] == record["revision"]


class _ReadOnlyEngine:
    """The engine as a passive read meets it: only the run's artifact may be read; any other use is recorded."""

    def __init__(self, served=None, error=None):
        self.served, self.error, self.calls = served, error, []

    def get_run_artifact(self, run_id, path):
        self.calls.append(("get_run_artifact", run_id, path))
        if self.error:
            raise self.error
        return self.served

    def close(self):
        self.calls.append(("close",))

    def __getattr__(self, name):  # a start, a POST, a cancel or a second read: all recorded, none served
        def used(*_a, **_k):
            self.calls.append((name,))
            raise AssertionError(f"a passive read used the engine's {name}")
        return used


def _preview_wave(root, repo, monkeypatch, engine, *, full=_WORDS, reported=None):
    """A succeeded run whose retained terminal observation kept only a truncated preview, no checkpoint (an older
    producer), with ``engine`` standing behind the run's invocation."""
    record, attempt, ctx = _answered_wave(
        root, repo, checkpoint="none", outcome="unknown",
        primary={"text": full[:12], "truncated": True, "path": "review.md",
                 "bytes": len(full.encode()) if reported is None else reported})
    _no_send(monkeypatch)
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: engine)
    return record, attempt, ctx


@pytest.mark.parametrize(("full", "masks"), [(_WORDS, []), (_MASKABLE, ["secret_literal_assignment"])],
                         ids=["plain", "masked"])
def test_a_preview_only_run_is_read_whole_from_the_engine_as_a_masked_copy(tmp_path, monkeypatch, full, masks):
    from ouroboros import review_ledger as ledger
    from tests._usage_store_testing import ledger_rows

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    engine = _ReadOnlyEngine(served=full.encode())
    record, attempt, ctx = _preview_wave(root, repo, monkeypatch, engine, full=full)
    money = ledger_rows(root)
    seat = _read(ctx, record, attempt)["rows"][0]
    found, shown = seat["original_run_answer"], full.replace("compute_digest(payload)", "***REDACTED***")
    assert found["text"] == shown and found["provenance"] == "redacted_copy" and found["masked"] == masks
    assert found["checked_by"] == "size" and found["words_identity"] == "unknown"
    assert (found["copy_sha256"], found["copy_chars"]) == (_sha(shown), len(shown))
    [source] = [ref for ref in seat["source_refs"] if ref["role"] == "redacted_run_answer"]
    assert ledger.read_source(root, _TASK, source).decode() == shown  # the bytes hashed are the bytes kept
    assert [call[0] for call in engine.calls] == ["get_run_artifact", "close"]  # one GET of the run's artifact only
    assert engine.calls[0][1:] == ("run-answer", "review.md")
    after = ledger.load_record(root, record["record_id"])  # the original failed collection stands independently
    assert (seat["status"], seat["failure_code"]) == ("error", "provider_outcome_unknown")
    assert {key: after[key] for key in ("state", "cost", "verdict")} == {key: record[key] for key in ("state", "cost", "verdict")}
    assert ledger_rows(root) == money


@pytest.mark.parametrize("case", ["engine_down", "artifact_gone", "wrong_size"])
def test_a_preview_whose_whole_text_the_engine_cannot_verify_stays_a_named_gap(tmp_path, monkeypatch, case):
    from ouroboros import review_ledger as ledger
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    engine = {"engine_down": None, "artifact_gone": _ReadOnlyEngine(error=ClaudexorUnavailable("http_410", "gone", status_code=410)),
              "wrong_size": _ReadOnlyEngine(served=b"entirely different bytes")}[case]
    record, attempt, ctx = _preview_wave(root, repo, monkeypatch, engine, reported=len(_WORDS.encode()) + 40)
    if engine is None:
        def down():
            raise ConnectionError("no daemon")
        monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", down)
    seat = _read(ctx, record, attempt)["rows"][0]
    found = seat["original_run_answer"]
    assert found["provenance"] == "unavailable" and "text" not in found
    assert _WORDS[:12] not in str(found)  # nothing of the preview is offered as words
    assert not [ref for ref in seat["source_refs"] if ref["role"].endswith("run_answer")]
    assert ledger.load_record(root, record["record_id"])["verdict"] == record["verdict"]
    if engine is not None:
        assert [call[0] for call in engine.calls] == ["get_run_artifact", "close"]


@pytest.mark.parametrize("mode", ["plan", "strict", "settled", "released", "unresolved"])
def test_paired_terminal_reply_in_real_review_executor_and_saved_response(tmp_path, fake_route, monkeypatch, mode):
    from types import SimpleNamespace

    from ouroboros import usage_accounting as ua
    from ouroboros.observability import read_call_payload
    from ouroboros.tools.review_collection import continued_bill
    from ouroboros.transport_custody import ProviderNotDispatched
    from tests._terminal_answer_pair import A, ANNOUNCED, B, LATCH, Light, meta

    plan = mode == "plan"
    official = {"plan": '{"prose":"Use the simple design.","objections":[],"withdrawn":[]}', "strict": "[]"}.get(mode, B)
    original = _terminal_detail(official)
    original["lastSeq"] = 42
    fake_route.detail = original
    early = meta("final/earlier-assistant-output.md", A)

    def opted(_self, run_id, *, timeout_sec=None):
        return {**original, "summary": {**original["summary"], "id": run_id},
                "primaryOutput": {**original["primaryOutput"], "earlierAssistantOutput": early}}

    # A physical terminal carries its own ID; the fixture otherwise omits it.
    prior_get = FakeGateway.get_run

    def named_detail(self, run_id, **kwargs):
        returned = prior_get(self, run_id, **kwargs)
        if "primaryOutput" in returned:
            original["summary"]["id"] = run_id
            return {**returned, "summary": {**returned["summary"], "id": run_id}}
        return returned

    bounds = []
    monkeypatch.setattr(FakeGateway, "get_run", named_detail)
    monkeypatch.setattr(FakeGateway, "operations", lambda _self, *, timeout_sec=None: (bounds.append(timeout_sec), ANNOUNCED)[1],
                        raising=False)
    monkeypatch.setattr(FakeGateway, "get_run_with_earlier_output", opted, raising=False)
    captures = []

    class AccountedLight(Light):
        def chat(self, **kwargs):
            assert kwargs["model_role"] == "light" and A in kwargs["messages"][0]["content"]

            def send():
                if mode == "released":
                    raise ProviderNotDispatched("the synthetic transport never submitted this request")
                if mode == "unresolved":
                    raise RuntimeError("the synthetic transport lost the reply after submission")
                return super(AccountedLight, self).chat(**kwargs)

            try:
                request = ua.AttemptRequest(model=kwargs["model"], provider="test", reservation_usd=.01)
                return ua.execute_physical_attempt(request, send, extractor=lambda reply: (reply[1], .01, True))
            finally:
                captures.append(ua.last_physical_attempt_capture().state)

    llm = AccountedLight(json.dumps([LATCH]))
    held = {}
    ctx = SimpleNamespace(_review_continuation_sends=held)
    # The shared fixture supplies run detail, not the separate plan-thread API.
    request = _agent_request(surface="result_review", policy={"output_shape": "plan_reply"} if plan else {})
    coordinator = ReviewCoordinator(llm=llm, drive_root=tmp_path, usage_ctx=ctx)
    ctx._review_continuation_sends = {}  # an identical reissue's ledger, installed before this call's worker ran
    result = coordinator.run(request, [_agent_slot()])
    assert not any(isinstance(key, tuple) for key in ctx._review_continuation_sends), "Light spend is this call's"
    [actor] = result.actors
    from ouroboros.gateways.claudexor import _READ_TIMEOUT_SEC, SHORT_POLL_TIMEOUT_SEC

    assert bounds and all(SHORT_POLL_TIMEOUT_SEC <= bound <= _READ_TIMEOUT_SEC for bound in bounds)  # the seat's own bound
    assert captures == ([] if mode in {"plan", "strict"} else [mode])
    assert len(llm.calls) == (1 if mode == "settled" else 0)
    assert continued_bill({"rows": []}, held) == {
        "usd": 0.0, "unknown": mode in {"settled", "unresolved"},
    }
    assert actor["usage"]["verdict_method"] == {
        "plan": "plan_reply", "strict": "strict", "settled": "light_model_extraction",
        "released": "paired_verdict_unavailable", "unresolved": "paired_verdict_unavailable",
    }[mode]
    provenance = actor["usage"]["verdict_provenance"]  # the record names both texts the verdict was read from
    assert provenance["earlier_transcript_chars"] == len(A) and provenance["raw_transcript_chars"] == len(official)
    if mode == "settled":
        assert [d["reason"] for d in actor["usage"]["capability_delta"]
                if d["reason"].endswith("instead_of_schema")] == ["paired_extraction_instead_of_schema"]
    response = actor["response_ref"]
    _, payload, _ = read_call_payload(tmp_path, task_id=request.task_id or "review", call_id=response["call_id"])
    assert payload["message"]["session_transcript"] == official
    assert payload["message"]["earlier_assistant_output"] == {"text": A}  # no identity beside a maskable copy
    if mode in {"plan", "strict"}:
        assert payload["message"]["content"] == official
    elif mode == "settled":
        assert json.loads(payload["message"]["content"]) == [LATCH]
    else:
        assert payload["message"]["content"] == ""


def test_a_masked_earlier_answer_is_kept_and_read_back_as_the_copy_it_is(tmp_path, monkeypatch):
    """Both texts of the pair keep the same words contract: the copy's own identity beside the delivery's check, the
    masks named, and the retained source read back whole; a source that could not be kept is never named kept."""
    from ouroboros import review_ledger as ledger

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(root, repo, checkpoint="paired", outcome="unknown", earlier=_MASKABLE)
    _no_send(monkeypatch)
    retain = ledger.retain_text_source

    def refuse_earlier(*args, **kwargs):
        if kwargs.get("role") == "redacted_earlier_assistant_output":
            return {**retain(*args, **{**kwargs, "text": ""}), "status": "unavailable", "error": "OSError: full disk"}
        return retain(*args, **kwargs)

    monkeypatch.setattr(ledger, "retain_text_source", refuse_earlier)
    seat = _read(ctx, record, attempt)["rows"][0]
    assert "original_run_answer" not in seat  # the earlier copy failed: nothing new is claimed, a later read retries
    assert ledger.load_record(root, record["record_id"])["revision"] == record["revision"]
    monkeypatch.setattr(ledger, "retain_text_source", retain)
    seat = _read(ctx, record, attempt)["rows"][0]
    found, shown = seat["original_run_answer"], _MASKABLE.replace("compute_digest(payload)", "***REDACTED***")
    earlier = found["earlier_assistant_output"]
    assert found["text"] == _WORDS and earlier["text"] == shown
    assert {key: earlier[key] for key in ("provenance", "masked", "checked_by", "words_identity")} == {
        "provenance": "redacted_copy", "masked": ["secret_literal_assignment"], "checked_by": "untruncated",
        "words_identity": "unknown"}
    assert (earlier["copy_sha256"], earlier["copy_chars"]) == (_sha(shown), len(shown))
    assert "sha256" not in earlier and "chars" not in earlier
    [source] = [ref for ref in seat["source_refs"] if ref["role"] == "redacted_earlier_assistant_output"]
    assert source["ref"]["sha256"] == earlier["copy_sha256"] and ledger.read_source(root, _TASK, source).decode() == shown
    assert _read(ctx, record, attempt)["rows"][0] == seat  # read again: nothing changes, nothing is retained twice


def test_a_final_never_readable_whole_still_leaves_its_earlier_answer_to_the_record(tmp_path, monkeypatch):
    """A final the engine will never serve whole (over its 4 MiB artifact limit) abstains, and the earlier answer the
    live reader verified stays the record's evidence beside the final's named gap."""
    from ouroboros import review_ledger as ledger
    from tests._terminal_answer_pair import permanent

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(
        root, repo, checkpoint="paired", outcome="unknown", earlier="The latch is missing.",
        primary={"text": "x" * 1000, "truncated": True, "path": "final/answer.md", "bytes": 5_000_000},
        final_error=permanent("a final over the artifact limit"))
    _no_send(monkeypatch)
    seat = _read(ctx, record, attempt)["rows"][0]
    found = seat["original_run_answer"]
    assert found["provenance"] == "unavailable" and "text" not in found
    assert found["earlier_assistant_output"]["text"] == "The latch is missing."
    assert found["earlier_assistant_output"]["official_final_unavailable"].startswith("http_404")
    assert not [ref for ref in seat["source_refs"] if ref["role"] == "redacted_run_answer"]
    assert [ref["role"] for ref in seat["source_refs"] if ref["role"].startswith("redacted_")] == [
        "redacted_earlier_assistant_output"]
    assert ledger.load_record(root, record["record_id"])["verdict"] == record["verdict"]


def _assert_owed_look(payload, diagnosis, served, actor):
    """The gap's own diagnosis is unchanged; the stamp beside it is that of the exact terminal the engine served."""
    from ouroboros.delegate_output import terminal_answer_identity

    kept = dict(payload["message"]["earlier_assistant_output"])
    assert kept.pop("terminal_answer_identity") == terminal_answer_identity(served, actor["usage"]["delegated_run_id"]) != ""
    assert kept == diagnosis


def test_a_live_pair_with_a_gap_defers_but_retains_its_final_and_gap(tmp_path, fake_route, monkeypatch):
    """No Light send is spent on half a pair, and the original invocation is still owed a read."""
    from ouroboros.observability import read_call_payload
    from tests._terminal_answer_pair import B, Light, transient

    original = _terminal_detail(B)
    original["lastSeq"] = 42
    fake_route.detail = original
    prior_get, served = FakeGateway.get_run, []

    def named_detail(self, run_id, **kwargs):
        returned = prior_get(self, run_id, **kwargs)
        if "primaryOutput" in returned:
            original["summary"]["id"] = run_id
            served.append({**returned, "summary": {**returned["summary"], "id": run_id}})
            return served[-1]
        return returned

    def catalog(_self, *, timeout_sec=None):
        raise transient("the catalog")

    monkeypatch.setattr(FakeGateway, "get_run", named_detail)
    monkeypatch.setattr(FakeGateway, "operations", catalog, raising=False)
    monkeypatch.setattr(FakeGateway, "get_run_with_earlier_output", lambda *_a, **_k: pytest.fail("no opt-in read"),
                        raising=False)
    llm = Light("[]")
    request = _agent_request(surface="result_review")
    result = run_review_request(request, slots=[_agent_slot()], drive_root=tmp_path, llm=llm)
    [actor] = result.actors
    assert not llm.calls and actor["status"] == "empty" and not actor.get("quorum_contribution")
    assert actor["usage"]["verdict_method"] == "paired_verdict_unavailable"
    assert actor["operation_state"] == "in_flight" and actor["usage"]["earlier_answer_read_pending"]
    payload = read_call_payload(tmp_path, task_id=request.task_id or "review", call_id=actor["response_ref"]["call_id"])[1]
    assert payload["message"]["session_transcript"] == B
    _assert_owed_look(payload, {"unknown": "catalog_unreadable", "retry": "transient"}, served[-1], actor)


def test_a_live_whole_final_settles_while_its_earlier_answer_cannot_be_read_now(tmp_path, fake_route, monkeypatch):
    """A final complete for the seat's question (the schema's object, unattested) is the verdict at once; the earlier
    answer's read that failed for now stays a named gap beside it, and no Light send is spent."""
    from ouroboros.observability import read_call_payload
    from tests._terminal_answer_pair import ANNOUNCED, Light, transient

    final = '{"findings": []}'
    original = _terminal_detail(final)
    original["lastSeq"] = 42
    fake_route.detail = original
    prior_get, served = FakeGateway.get_run, []

    def named_detail(self, run_id, **kwargs):
        returned = prior_get(self, run_id, **kwargs)
        if "primaryOutput" in returned:
            original["summary"]["id"] = run_id
            served.append({**returned, "summary": {**returned["summary"], "id": run_id}})
            return served[-1]
        return returned

    def unreadable(_self, run_id, *, timeout_sec=None):
        raise transient("the earlier answer")

    monkeypatch.setattr(FakeGateway, "get_run", named_detail)
    monkeypatch.setattr(FakeGateway, "operations", lambda _self, *, timeout_sec=None: ANNOUNCED, raising=False)
    monkeypatch.setattr(FakeGateway, "get_run_with_earlier_output", unreadable, raising=False)
    llm = Light("[]")
    request = _agent_request(surface="result_review")
    result = run_review_request(request, slots=[_agent_slot()], drive_root=tmp_path, llm=llm)
    [actor] = result.actors
    assert not llm.calls and actor["usage"]["verdict_method"] == "strict" and actor["status"] == "ok"
    assert actor["operation_state"] != "in_flight" and actor["quorum_contribution"]
    _, payload, _ = read_call_payload(tmp_path, task_id=request.task_id or "review", call_id=actor["response_ref"]["call_id"])
    _assert_owed_look(payload, {"unavailable": "terminal_read_unavailable", "retry": "transient"}, served[-1], actor)


def test_an_earlier_answer_read_before_its_final_is_kept_and_the_final_read_later(tmp_path, monkeypatch):
    """The live reader keeps an earlier answer it read whole even when the final could not be read at that moment; a
    later collection reads the final from the running engine (an artifact read, nothing started) beside it."""
    from ouroboros import review_ledger as ledger
    from tests._terminal_answer_pair import transient

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    final = "y" * 3000
    record, attempt, ctx = _answered_wave(
        root, repo, checkpoint="paired", outcome="unknown", earlier="The latch is missing.",
        primary={"text": final[:300], "truncated": True, "path": "final/answer.md", "bytes": len(final)},
        final_error=transient("the final's artifact"))
    _no_send(monkeypatch)
    engine = _ReadOnlyEngine(served=final.encode())
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: engine)
    seat = _read(ctx, record, attempt)["rows"][0]
    found = seat["original_run_answer"]
    assert found["text"] == final and found["provenance"] == "redacted_copy"
    assert found["earlier_assistant_output"]["text"] == "The latch is missing."
    assert not {"official_final_unavailable", "official_final_retry"} & set(found["earlier_assistant_output"])
    assert [call[0] for call in engine.calls] == ["get_run_artifact", "close"]
    assert ledger.load_record(root, record["record_id"])["verdict"] == record["verdict"]


def test_explicit_review_history_fills_the_bound_earlier_gap_without_reopening_the_verdict(tmp_path, monkeypatch):
    from ouroboros import review_ledger as ledger
    from tests._terminal_answer_pair import PairEngine, meta, opted, transient

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(root, repo, checkpoint="paired", outcome="unknown",
                                          earlier="The latch is missing.", earlier_error=transient())
    _no_send(monkeypatch)
    later = {"summary": {"state": "succeeded", "id": "run-answer"}, "lastSeq": 9,
             "attemptExecution": [{"attemptId": "a01"}], "primaryOutput": {"text": _WORDS, "truncated": False}}
    engine = PairEngine(opted(later, meta("final/earlier-assistant-output.md", "The latch is missing.")))
    monkeypatch.setattr("ouroboros.claudexor_daemon.read_owned_gateway", lambda: engine)
    seat = _read(ctx, record, attempt)["rows"][0]
    found = seat["original_run_answer"]
    assert found["text"] == _WORDS
    assert found["earlier_assistant_output"]["text"] == "The latch is missing."
    assert [call[0] for call in engine.calls] == ["catalog", "get_earlier"]
    assert ledger.load_record(root, record["record_id"])["verdict"] == record["verdict"]
    from ouroboros import review_operation  # a complete saved source does not re-arm the seat

    monkeypatch.setattr(review_operation, "retained_original_run_answer", lambda *_a, **_k: pytest.fail("re-read"))
    assert _read(ctx, record, attempt)["rows"][0]["original_run_answer"] == found


# ---------------------------------------------------------------------------
# #3813 R3: which masked words of a seat's run reach its originating room
# ---------------------------------------------------------------------------


def test_a_late_mark_shows_a_lost_seats_run_answer_as_explicit_history_does(tmp_path, monkeypatch):
    """(a) A seat whose custody was lost while its run succeeded keeps its own failure; its late room mark shows the
    run's masked words exactly where explicit history shows them, under the same binding and eligibility: this host's
    own copy before history kept a source, that source read back after, never an engine (base: the mark showed words
    only for a seat closed ``provider_outcome_unknown`` outside lost custody)."""
    from ouroboros import review_ledger as ledger
    from ouroboros import review_operation, review_pause

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(root, repo, text=_MASKABLE)
    _no_send(monkeypatch)
    duty = {"task_id": _TASK, "drive_root": str(root)}
    seats = [review_pause._left_seat(kind, slot_id, row, row) for kind, slot_id, row in review_pause._left_rows(attempt)]

    def marked():
        from ouroboros.review_owner_custody import with_run_answers

        [seat] = with_run_answers(duty, attempt, seats, ledger.load_record(root, record["record_id"]))
        assert (seat["status"], seat["failure_code"], seat["operation_state"]) == ("error", "review_custody_lost", "custody_lost")
        from ouroboros.review_seat_outcome import room_seat_words

        said = room_seat_words(seat)
        assert said.startswith("outcome unknown (") and said.endswith("its original run output (no vote) is in the retained source")
        return seat["original_run_answer"]

    local = marked()
    kept = _read(ctx, record, attempt)["rows"][0]["original_run_answer"]
    monkeypatch.setattr(review_operation, "retained_original_run_answer",
                        lambda *_a, **_k: pytest.fail("a kept source was re-derived from the run"))
    read_back = marked()
    assert local["text"] == kept["text"] == read_back["text"] == _MASKABLE.replace("compute_digest(payload)", "***REDACTED***")


@pytest.mark.parametrize("fault", ["temporary", "lasting"])
def test_a_late_mark_waits_for_a_kept_run_answer_that_does_not_read_now(tmp_path, monkeypatch, fault):
    """(a) Explicit history kept the run's masked answer as the record's source. A read of that source that fails for
    now fails the pass before anything stands in for it: no mark, the duty stays owed, and the next pass publishes the
    kept words; no engine is asked. A source that can never be read again yields to this host's own copy of the same
    words (base: a temporary failure became the source's gap, and the mark settled on whatever the local copy held, a
    truncated preview included)."""
    import errno

    from ouroboros import late_review_marks
    from ouroboros import review_ledger as ledger
    from tests.test_late_review_return import _answered_left_wave, _published_seat

    world = _answered_left_wave(tmp_path, monkeypatch)
    kept = _read(world.ctx, world.record, world.attempt)["rows"][0]["original_run_answer"]
    world.reads.clear()
    read = ledger.read_source
    error = OSError(errno.EIO, "the kept answer cannot be read now") if fault == "temporary" else FileNotFoundError("gone")
    failing = [error]

    def kept_source(root, task, source, *args, **kwargs):
        if source.get("role") == "redacted_run_answer" and failing:
            raise failing.pop() if fault == "temporary" else error
        return read(root, task, source, *args, **kwargs)

    monkeypatch.setattr(ledger, "read_source", kept_source)
    report = late_review_marks.replay_owed_late_reviews(world.root)
    if fault == "temporary":
        assert world.marks == [] and report["failed"] == 1, report
        late_review_marks.replay_owed_late_reviews(world.root)
    seat, body = _published_seat(world)
    assert seat["original_run_answer"]["text"] == kept["text"] and "compute_digest(payload)" not in body
    assert ("op-answer_review_session_answer" in world.reads) == (fault == "lasting"), world.reads


def test_an_earlier_only_checkpoint_shows_its_earlier_words_beside_its_final_gap(tmp_path, monkeypatch):
    """(c) The live reader kept a run's earlier answer whole while its final could not be read at that moment. Its
    checkpoint's manifest alone stages it as the run's terminal candidate (no engine), and the words it gives the room
    are the earlier answer, masked and named so (``answer``), beside the final's named gap (``final``), voting nothing
    (base: only a checkpoint with a whole final could be staged, so this run's words never reached the room)."""
    from ouroboros.review_dispatch import review_operation_binding, review_reconciliation_identity
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_records import ReviewRequest, ReviewSlot
    from ouroboros.review_seat_outcome import read_session_answer_checkpoint, read_terminal_answer, stage_terminal_answer_candidate
    from tests._terminal_answer_pair import transient

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    final = "y" * 3000
    _record, attempt, _ctx = _answered_wave(
        root, repo, checkpoint="paired", outcome="unknown", earlier=_MASKABLE,
        primary={"text": final[:300], "truncated": True, "path": "final/answer.md", "bytes": len(final)},
        final_error=transient("the final's artifact"))
    _no_send(monkeypatch)
    slot = ReviewSlot(slot_id="a", model="opus", route=ReviewRouteKind.AGENT_SESSION)
    request = ReviewRequest(surface="multi_model_review", task_id=_TASK, goal="g", retry_key=_RETRY,
                            call_type="multi_model_review")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=_TASK, contract=_CONTRACT)
    pinned = read_session_answer_checkpoint(root, review_operation_binding(request, slot, "op-answer"), manifest_only=True)
    wait = {}
    stage_terminal_answer_candidate(root, request, slot, attempt.triad_raw_results[0],
                                    {**custody.invocation_record(root, "inv-answer"), "invocation_id": "inv-answer"}, wait)
    candidate = wait["candidate"]
    assert candidate["checkpoint"]["manifest_sha256"] == pinned["manifest_sha256"] and "terminal_source" not in candidate
    text, words = read_terminal_answer(root, candidate)
    assert text == _MASKABLE.replace("compute_digest(payload)", "***REDACTED***")
    assert (words["answer"], words["provenance"], words["masked"]) == (
        "earlier_assistant_output", "redacted_copy", ["secret_literal_assignment"])
    assert words["final"]["provenance"] == "unavailable" and "could not be read whole" in words["final"]["reason"]
    assert words["official_final_retry"] == "transient"


def test_a_live_stopped_session_carries_its_masked_partial_output_but_its_receipt_keeps_no_copy(tmp_path, fake_route,
                                                                                               monkeypatch):
    """(b) A run the engine stopped after writing part of its answer fails its seat. The live actor carries that partial
    output masked and voting nothing, as cold collection and recovery project it, once its outcome is durable; its
    producer receipt keeps what was read in its message and no copy in its usage (base: only cold paths kept it, so a
    live wave's room lost it)."""
    from types import SimpleNamespace

    from ouroboros import reviewer_slot_config
    from ouroboros.observability import read_call_payload

    fake_route.detail = _terminal_detail("Partial: the latch fails; auth_token = compute_digest(payload) here.",
                                         state="cancelled")
    monkeypatch.setattr(reviewer_slot_config, "_last_execution_path", lambda: tmp_path / "last.json")
    request = _agent_request()
    result = run_review_request(request, slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM(),
                                usage_ctx=SimpleNamespace(task_lifecycle_bound=False))
    [actor] = result.actors
    kept = actor["usage"]["partial_output"]
    assert (actor["status"], actor["failure_code"], actor["raw_text"]) == ("error", "review_run_cancelled", "")
    assert (kept["partial"], kept["votes"]) == (True, False) and kept["text"].startswith("Partial: the latch fails")
    assert "compute_digest(payload)" not in kept["text"] and "***REDACTED***" in kept["text"]
    payload = read_call_payload(tmp_path, task_id=request.task_id or "review", call_id=actor["response_ref"]["call_id"])[1]
    assert "partial_output" not in json.dumps(payload) and "Partial: the latch fails" in payload["message"]["session_transcript"]


def test_a_live_stopped_sessions_output_that_did_not_read_in_time_stays_the_same_read_owed(tmp_path, fake_route,
                                                                                           monkeypatch):
    """#3813 C3: the engine stopped the run after writing part of its answer, and the whole output (its report is a
    truncated preview) did not read in time. The live seat still fails and votes nothing, and its masked gap says the
    same read is owed (``retry: transient``), never a final gap. Recovery reads that output again from the run its own
    start bound, through an engine read alone, and returns the whole words masked; nothing is sent, started or
    cancelled (base: the live seat kept the timeout as a final gap, so its words never reached its room)."""
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon, review_session_custody, reviewer_slot_config
    from tests._terminal_answer_pair import B_PATH, transient

    whole = "Partial: the latch fails; auth_token = compute_digest(payload) here. " * 4 + "The stop's last words."
    fake_route.detail = _terminal_detail(whole[:40], state="cancelled", truncated=True, path=B_PATH,
                                         reported_bytes=len(whole.encode()))
    fake_route.artifact_error = transient("the artifact read")
    monkeypatch.setattr(reviewer_slot_config, "_last_execution_path", lambda: tmp_path / "last.json")
    request = _agent_request()
    result = run_review_request(request, slots=[_agent_slot()], drive_root=tmp_path, llm=FakeLLM(),
                                usage_ctx=SimpleNamespace(task_lifecycle_bound=False))
    [actor] = result.actors
    kept = actor["usage"]["partial_output"]
    assert (actor["status"], actor["failure_code"], actor["raw_text"]) == ("error", "review_run_cancelled", "")
    assert (kept["partial"], kept["votes"], kept["retry"]) == (True, False, "transient") and kept["gap"], kept
    assert "text" not in kept and not actor.get("quorum_contribution")
    sent = [(len(gw.start_requests), len(gw.cancels)) for gw in fake_route.instances]
    fake_route.artifact_error, fake_route.artifact_bytes = transient("the artifact read again"), None
    engine = fake_route()
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_: engine)
    with pytest.raises(OSError):  # still not whole: the same read stays owed, nothing closes
        review_session_custody.reread_stopped_output(tmp_path, actor)
    fake_route.artifact_error, fake_route.artifact_bytes = None, whole.encode()
    words = review_session_custody.reread_stopped_output(tmp_path, actor)
    assert (words["partial"], words["votes"]) == (True, False) and "retry" not in words and "gap" not in words, words
    assert words["text"].endswith("The stop's last words.") and "compute_digest(payload)" not in words["text"]
    assert engine.start_requests == [] and engine.cancels == [] and len(engine.artifact_gets) == 2
    assert [(len(gw.start_requests), len(gw.cancels)) for gw in fake_route.instances][:len(sent)] == sent


@pytest.mark.parametrize("error", ["evidence", "store"])
def test_a_closed_seats_verified_assignment_is_kept_on_its_duty_while_its_checkpoint_does_not_read_now(
        tmp_path, monkeypatch, error):
    """#3813 C4: a seat closed ``provider_outcome_unknown`` whose run's checkpoint does not read now (an unreadable
    evidence pack, or a store busy for now) fails each publication pass and its duty stays owed. The first pass
    verifies the packed assignment and keeps it on the duty (``seat_waits``); unchanged failures read only its
    manifest, and the pass that reads the checkpoint publishes the kept words; a manifest that no longer matches the
    kept assignment is read whole again (base: every pass built a fresh wait and decompressed the verified prompt)."""
    import errno

    from ouroboros import late_review_marks, observability, store
    from tests.test_late_review_return import _answered_left_wave, _published_seat

    world = _answered_left_wave(tmp_path, monkeypatch)
    counted, down = observability.read_call_payload, {"left": 3}

    def checkpoint_down(*args, **kwargs):
        if kwargs.get("call_id") == "op-answer_review_session_answer" and down["left"]:
            down["left"] -= 1
            world.reads.append(kwargs.get("call_id"))
            raise OSError(errno.EIO, "the checkpoint does not read now") if error == "evidence" else store.StoreBusy(
                "the store is busy now", reason="contention")
        return counted(*args, **kwargs)

    monkeypatch.setattr(observability, "read_call_payload", checkpoint_down)
    for _ in range(3):
        report = late_review_marks.replay_owed_late_reviews(world.root)
        assert world.marks == [] and report["failed"] == 1, report
    assert world.reads.count("op-answer_prompt") == 1, world.reads
    assert world.reads.count("op-answer_review_session_answer") == 3
    with store.open_store(world.root, write=True) as txn:  # the kept assignment no longer names the saved manifest
        [(duty_id, row)] = [(key, value) for key, value in txn.set_rows(late_review_marks.OWED_SET).items()
                            if isinstance(value.get("left_review"), dict)]
        row["left_review"]["seat_waits"]["op-answer"]["assignment"]["manifest_sha256"] = "0" * 64
        txn.put_row(late_review_marks.OWED_SET, duty_id, row)
    late_review_marks.replay_owed_late_reviews(world.root)
    seat, body = _published_seat(world)
    assert seat["original_run_answer"]["text"] and "compute_digest(payload)" not in body
    assert world.reads.count("op-answer_prompt") == 2, world.reads


def test_stop_asked_after_a_closed_seats_prompt_is_read_stores_and_publishes_nothing_and_keeps_its_duty_owed(
        tmp_path, monkeypatch):
    """#3813 K5: a late pass reads a closed seat's packed assignment (its prompt), then Stop is asked: its run's
    checkpoint is not read, no room source is stored, nothing is published and the pass waits with its duty owed. The
    next pass publishes the seat's words (base: Stop was first asked after every run answer was read, so the same pass
    read the checkpoint and stored the source, stopping only before publication)."""
    from ouroboros import artifacts, late_review_marks, store
    from tests.test_late_review_return import _answered_left_wave, _published_seat

    world, kept, keep = _answered_left_wave(tmp_path, monkeypatch), [], artifacts.store_actor_source_bytes
    monkeypatch.setattr(artifacts, "store_actor_source_bytes", lambda *a, **k: kept.append(a) or keep(*a, **k))
    report = late_review_marks.replay_owed_late_reviews(world.root, stop=lambda: "op-answer_prompt" in world.reads)
    assert "op-answer_prompt" in world.reads and "op-answer_review_session_answer" not in world.reads, world.reads
    assert kept == [] and world.marks == [] and report["waiting"] == 1 and report["failed"] == 0, report
    with store.open_store(world.root, write=False) as txn:
        assert [row for row in txn.set_rows(late_review_marks.OWED_SET).values() if isinstance(row.get("left_review"), dict)]
    late_review_marks.replay_owed_late_reviews(world.root)
    seat, body = _published_seat(world)
    assert seat["original_run_answer"]["text"] and "compute_digest(payload)" not in body and kept


_PARTIAL = "Partial: the latch fails; auth_token = compute_digest(payload) here. " * 4 + "The stop's last words."


def _stopped_panel_seat(tmp_path, fake_route, monkeypatch, state):
    """A live delegated seat the engine stopped in ``state`` while its whole output did not read in time, taken the way
    a panel keeps it: the live producer's actor, the response parser's row, the parsed seat on its attempt row."""
    from types import SimpleNamespace

    from ouroboros import claudexor_daemon, review_pause, reviewer_slot_config
    from ouroboros.review_dispatch import review_reconciliation_identity
    from ouroboros.tools.review_response import parse_model_response
    from ouroboros.triad_review import parse_seat_answers
    from tests._terminal_answer_pair import B_PATH, transient

    fake_route.detail = _terminal_detail(_PARTIAL[:40], state=state, truncated=True, path=B_PATH,
                                         reported_bytes=len(_PARTIAL.encode()))
    fake_route.artifact_error = transient("the artifact read")
    monkeypatch.setattr(reviewer_slot_config, "_last_execution_path", lambda: tmp_path / "last.json")
    slot = _agent_slot(slot_id="t1")
    request = _agent_request(surface="multi_model_review", call_type="multi_model_review", retry_key=_RETRY,
                             policy={"parts": {"t1": ("change",)}})
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=request.task_id,
                                                                     contract=_CONTRACT)
    [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM(),
                                 usage_ctx=SimpleNamespace(task_lifecycle_bound=False)).actors
    row = parse_model_response(slot.model, actor, {})
    [parsed] = parse_seat_answers({"results": [row]}, {"t1": ("change",)}).actor_records
    attempt = SimpleNamespace(task_id=request.task_id, root_task_id=request.task_id, review_retry_key=_RETRY,
                              review_contract_fingerprint=_CONTRACT, triad_raw_results=[parsed.to_dict()],
                              scope_raw_result={})
    [(kind, slot_id, kept)] = review_pause._left_rows(attempt)
    engine = fake_route()
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_: engine)
    return SimpleNamespace(actor=actor, attempt=attempt, engine=engine, seat=review_pause._left_seat(kind, slot_id, kept, kept))


def _start_reads(tmp_path, monkeypatch):
    """Every decode of the seat's START body (its retained envelope), named by digest; ``fault`` raised instead."""
    from ouroboros import delegate_invocation, observability

    [token] = [row["invocation_id"] for row in custody.custody_rows(tmp_path) if row["type"] == custody.START_REQUESTED]
    sha = delegate_invocation.snapshot(tmp_path, [token])[token][0]["request"]["request_ref"]["sha256"]
    read, reads, fault = observability.read_blob_ref, [], []

    def counted(root, ref, **kwargs):
        if isinstance(ref, dict) and ref.get("sha256") == sha:
            reads.append(sha)
            if fault:
                raise fault[0]
        return read(root, ref, **kwargs)

    monkeypatch.setattr(observability, "read_blob_ref", counted)
    return reads, fault


@pytest.mark.parametrize("state", ["failed", "cancelled"])
def test_a_parsed_stop_whose_output_was_still_owed_brings_its_words_to_its_room(tmp_path, fake_route, monkeypatch, state):
    """#3813: the engine stopped the run (``failed`` keeps the engine's own code, ``cancelled`` a stop code) and its whole
    output did not read in time. The response parser puts the run's diagnostic in the seat's text; the late mark still
    takes the seat for a stop, says so to its room, and reads that same output once it can: the masked words, beside the
    original failure, voting nothing. The seat's START is decoded once for its receipt and both passes, and nothing is
    sent, started or cancelled (base: the parser dropped the run's state, so a failed run's diagnostic passed for an
    answer and its words were never read; the START was decoded again for each read)."""
    from ouroboros.review_owner_custody import recover_stop_words
    from ouroboros.review_pause import _owes_stop_read
    from ouroboros.review_seat_outcome import room_seat_words, unvoted_shape

    world = _stopped_panel_seat(tmp_path, fake_route, monkeypatch, state)
    seat, waits = world.seat, {}
    assert seat["status"] == ("error" if state == "failed" else "interrupted") and seat["raw_text"] == world.actor["error"]
    assert (seat["failure_code"] == "review_run_cancelled") == (state == "cancelled") and seat["failure_code"]
    assert seat["usage"]["review_run_state"] == state and _owes_stop_read([seat]) and unvoted_shape(seat) == "stopped"
    said = room_seat_words(seat)
    assert said.startswith("failed: ") and "its partial output could not be read (" in said, said
    sent = [(len(gw.start_requests), len(gw.cancels)) for gw in fake_route.instances]
    starts, _fault = _start_reads(tmp_path, monkeypatch)

    def recover():
        return recover_stop_words(tmp_path, world.attempt, [seat], wait_for=lambda op: waits.setdefault(op, {}))

    with pytest.raises(OSError):  # the same read is still owed: the pass fails and the seat stays as it was
        recover()
    assert len(starts) == 1 and len(world.engine.artifact_gets) == 1
    fake_route.artifact_error, fake_route.artifact_bytes = None, _PARTIAL.encode()
    [told] = recover()
    words = told["usage"]["partial_output"]
    assert (words["partial"], words["votes"]) == (True, False) and not {"retry", "gap"} & set(words), words
    assert words["text"].endswith("The stop's last words.") and "compute_digest(payload)" not in words["text"]
    assert {**told, "usage": None} == {**seat, "usage": None} and not told["parsed_items"]
    said = room_seat_words(told)
    assert said.startswith("failed: ") and said.endswith("its partial output (no vote) is in the retained source"), said
    assert len(starts) == 1 and len(world.engine.artifact_gets) == 2, "one START decode; one artifact read per pass"
    assert recover_stop_words(tmp_path, world.attempt, [told]) == [told] and len(world.engine.artifact_gets) == 2
    assert [(len(gw.start_requests), len(gw.cancels)) for gw in fake_route.instances] == sent


def test_an_unreadable_start_keeps_a_stops_read_owed_and_its_outcome_collected(tmp_path, fake_route, monkeypatch):
    """#3813: the START's body does not read now. The stop's complete receipt is still the seat's outcome, proven by
    the START's recorded facts without that body; only the read of its output, which needs it, stays owed: one attempt
    a pass, none after Stop, and no engine is asked."""
    import errno

    from ouroboros import review_pause
    from ouroboros.review_owner_custody import read_seat_outcome, recover_stop_words

    world = _stopped_panel_seat(tmp_path, fake_route, monkeypatch, "failed")
    starts, fault = _start_reads(tmp_path, monkeypatch)
    fault.append(OSError(errno.EIO, "the START does not read now"))
    row = {**world.attempt.triad_raw_results[0], "surface": "multi_model_review"}
    outcome, unread = read_seat_outcome(tmp_path, world.attempt, row, wait={})
    assert unread == "" and outcome["failure_code"] == world.seat["failure_code"] and outcome["status"] == "error"
    assert starts == [], "the receipt's check opens no START body"
    with pytest.raises(OSError):
        recover_stop_words(tmp_path, world.attempt, [world.seat], wait_for=lambda _op: {})
    assert len(starts) == 1 and world.engine.artifact_gets == []
    asked = []
    with pytest.raises(review_pause._StopAsked):  # asked before the seat, between its assignment and receipt, then here
        recover_stop_words(tmp_path, world.attempt, [world.seat], lambda: asked.append(1) or len(asked) == 3,
                           wait_for=lambda _op: {})
    assert len(starts) == 1 and len(asked) == 3 and world.engine.artifact_gets == []


def test_a_receipt_of_another_stop_owes_no_engine_read(tmp_path, fake_route, monkeypatch):
    """#3813: the seat's row names another failure than its receipt. That receipt is not this stop's, so its owed output
    is not read for it: no START body and no artifact, and the row's own owed read ends as a named gap (base: the
    artifact was read first and dropped after)."""
    from ouroboros.review_owner_custody import recover_stop_words

    world = _stopped_panel_seat(tmp_path, fake_route, monkeypatch, "failed")
    starts, _fault = _start_reads(tmp_path, monkeypatch)
    fake_route.artifact_error, fake_route.artifact_bytes = None, _PARTIAL.encode()
    other = {**world.seat, "failure_code": "another_failure"}
    [told] = recover_stop_words(tmp_path, world.attempt, [other], wait_for=lambda _op: {})
    assert told["usage"]["partial_output"] == {"partial": True, "votes": False,
                                               "gap": "its own receipt no longer names this stop"}
    assert told["failure_code"] == "another_failure" and starts == [] and world.engine.artifact_gets == []


@pytest.mark.parametrize("stopped", [True, False])
def test_stop_between_a_runs_two_kept_answers_leaves_the_second_unread(tmp_path, monkeypatch, stopped):
    """#3813 K5: explicit history kept a run's earlier report and its final as two sources. Stop that arrives while the
    first is read leaves the second unread and the duty owed; without it both reach the seat (base: Stop was asked only
    before the pair, so the final was still read after it)."""
    from ouroboros import review_ledger as ledger
    from ouroboros import review_pause

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    record, attempt, ctx = _answered_wave(root, repo, checkpoint="paired", outcome="unknown", earlier="The latch is missing.")
    _no_send(monkeypatch)
    _read(ctx, record, attempt)  # the explicit read keeps both as the record's sources
    read, roles = ledger.read_source, []

    def counted(at, task, source, *args, **kwargs):
        roles.append(source.get("role"))
        return read(at, task, source, *args, **kwargs)

    monkeypatch.setattr(ledger, "read_source", counted)
    seats = [review_pause._left_seat(kind, slot_id, row, row) for kind, slot_id, row in review_pause._left_rows(attempt)]
    saved = ledger.load_record(root, record["record_id"])
    roles.clear()

    def answers():
        from ouroboros.review_owner_custody import with_run_answers

        return with_run_answers({"task_id": _TASK, "drive_root": str(root)}, attempt, seats, saved,
                                stop=lambda: stopped and bool(roles))

    if stopped:
        with pytest.raises(review_pause._StopAsked):
            answers()
        assert len(roles) == 1 and "earlier" in roles[0], roles
        return
    [seat] = answers()
    found = seat["original_run_answer"]
    assert (found["text"], found["earlier_assistant_output"]["text"]) == (_WORDS, "The latch is missing.")
    assert len(roles) == 2 and "earlier" in roles[0] and "earlier" not in roles[1], roles


@pytest.mark.parametrize("stopped", [True, False])
def test_stop_during_a_legacy_output_lookup_leaves_its_terminal_observation_unread(tmp_path, monkeypatch, stopped):
    from ouroboros import delegate_collection, review_pause, review_seat_outcome

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    saved, attempt, _ = _answered_wave(root, repo, checkpoint="none", outcome="unknown")
    _no_send(monkeypatch)
    reads = []
    payload, terminal = delegate_collection.retained_payload, review_seat_outcome.retained_terminal_detail

    def read_payload(*args):
        assert payload(*args) is None  # only the legacy terminal observation can provide the text
        reads.append("collected")

    def read_terminal(*args):
        reads.append("terminal")
        return terminal(*args)

    monkeypatch.setattr(delegate_collection, "retained_payload", read_payload)
    monkeypatch.setattr(review_seat_outcome, "retained_terminal_detail", read_terminal)
    seats = [review_pause._left_seat(k, sid, row, row) for k, sid, row in review_pause._left_rows(attempt)]

    def collect():
        from ouroboros.review_owner_custody import with_run_answers

        return with_run_answers({"task_id": _TASK, "drive_root": str(root)}, attempt, seats, saved,
                                stop=lambda: stopped and "collected" in reads)

    if stopped:
        with pytest.raises(review_pause._StopAsked):
            collect()
        assert reads == ["collected"] and "original_run_answer" not in seats[0]
    else:
        [seat] = collect()
        assert reads == ["collected", "terminal"] and seat["original_run_answer"]["text"] == _WORDS


# ---------------------------------------------------------------------------
# #3813 R5: the after-end pass at the evidence and transport boundary
# ---------------------------------------------------------------------------


@pytest.fixture
def _offline_review_prices(monkeypatch):
    """No provider catalog is fetched: a simulated review's price lookup fails as offline, as in the R5 witnesses."""
    import requests

    from tests._shared import offline_provider_catalog

    with offline_provider_catalog(monkeypatch):
        def offline(*_args, **_kwargs):
            raise requests.ConnectionError("No catalog for simulated reviews")

        monkeypatch.setattr(requests, "get", offline)
        yield


def _mark_sources(root):
    from ouroboros.artifacts import read_actor_source_bytes
    from tests import test_late_review_return as late

    return [read_actor_source_bytes(root, late.TASK, mark["target_ref"]) for mark in late._late_marks(root)]


def test_stop_asked_once_the_run_is_read_skips_its_first_artifact_and_keeps_the_duty(
        tmp_path, monkeypatch, _offline_review_prices):
    """#3813 Stop: Stop arrives while the final collection reads the stopped run. No artifact is read after that GET,
    nothing durable is written and the duty stays owed: the next pass reads the run's words once (base: the attach-only
    read went on to the artifact and closed the seat after Stop)."""
    from ouroboros import claudexor_daemon, late_review_marks
    from tests import test_late_review_return as late
    from tests._terminal_answer_pair import B_PATH, meta
    from tests.launcher_network_guard import deny_real_network

    world = late._delegated_wave(tmp_path, monkeypatch, state="cancelled")
    full = world.seat.text
    detail = {"summary": {"state": "cancelled", "failure": {"code": "run_cancelled", "safeMessage": "The run was cancelled"}},
              "primaryOutput": meta(B_PATH, full, preview=full[:10]), "lastSeq": 4, "attemptExecution": [{"attemptId": "a01"}]}
    engine = late._StopEngine(detail, [full.encode()])
    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", lambda **_: engine)
    purchases = late._purchases(world.root)
    with deny_real_network() as net:
        late_review_marks.replay_owed_late_reviews(world.root, stop=lambda: ("get_run", world.run) in engine.calls)
    assert not net and ("get_run", world.run) in engine.calls
    assert ("artifact", world.run) not in engine.calls, "Stop came before the first artifact read"
    assert not late._late_marks(world.root) and late._purchases(world.root) == purchases
    late._pass(world)
    assert engine.calls.count(("artifact", world.run)) == 1 and len(late._late_marks(world.root)) == 1


def test_a_sqlite_fault_on_a_stops_receipt_is_read_again_never_closed_as_lost(
        tmp_path, monkeypatch, _offline_review_prices):
    """#3813 finding 2: SQLite answers the stop's error receipt with a disk I/O error once. That pass keeps the duty
    owed; the next reads the same receipt and the stop's masked words reach the room, never a gap saying the receipt
    no longer names the stop (base: the raw ``OperationalError`` read as a missing receipt, closed for good)."""
    import sqlite3

    from ouroboros import observability
    from ouroboros import task_source_store as tss
    from tests import test_late_review_return as late
    from tests import test_owed_roster_publication as debt

    world, owed = debt._returned_whole(tmp_path, monkeypatch)
    debt._owe(world, owed, "stop_read")
    manifest, _refs = observability.read_call_manifest(world.root, task_id=late.TASK, call_id="op-t1_error")
    digest, original, faults = manifest["full_payload_ref"]["sha256"], tss._read_snapshot_chunks, []

    def flaky(conn, name, **opts):
        if digest in name and not faults:
            faults.append(name)
            raise sqlite3.OperationalError("disk I/O error")
        return original(conn, name, **opts)

    with monkeypatch.context() as patch:
        patch.setattr(tss, "_read_snapshot_chunks", flaky)
        late._pass(world)
    assert len(faults) == 1 and not any(b"no longer names this stop" in body for body in _mark_sources(world.root))
    late._pass(world)
    sources = _mark_sources(world.root)
    assert any(late.TAIL.encode() in body for body in sources)
    assert not any(b"no longer names this stop" in body for body in sources)
    assert not any(late.SECRET.encode() in body for body in sources)


@pytest.mark.parametrize("earlier_unread", [False, True, "preview-final"], ids=["whole-pair", "retry-earlier", "preview-final"])
def test_a_final_blockers_earlier_report_reaches_the_room_beside_its_one_vote(
        tmp_path, monkeypatch, _offline_review_prices, earlier_unread):
    """#3813 finding 3: the run's final answer alone proves a blocker (``paired_final_blocker``); its earlier report
    names a separate defect. The blocker stays the receipt's one vote; the earlier report reaches the room's source,
    voting nothing, and is never written back into that receipt (base: the earlier report was dropped)."""
    from ouroboros import claudexor_daemon
    from ouroboros.observability import read_call_payload
    from tests import test_late_review_return as late
    from tests._terminal_answer_pair import A_PATH, B_PATH, PairEngine, detail, meta, opted, permanent, transient

    world = late._delegated_wave(tmp_path, monkeypatch)
    first = "The initial report found a separate defect in accounting"
    earlier = f"{first} beside {late.SECRET}."
    last = "Independent blocker in artifact lookup"
    final = json.dumps([{"item": "code_quality", "severity": "critical", "verdict": "FAIL", "reason": last}])
    response = detail(final, run=world.run)
    if earlier_unread == "preview-final":
        response["primaryOutput"] = meta(B_PATH, final, preview=final[:45])
    paired, calls = opted(response, meta(A_PATH, earlier)), []

    class Gateway(PairEngine):
        def get_run(self, run_id, **_kwargs):
            assert run_id == world.run
            return response

        def get_run_artifact(self, run_id, path, **_kwargs):
            assert (earlier_unread, run_id, path) == ("preview-final", world.run, B_PATH)
            calls.append(("get_final", run_id))
            if calls.count(("get_final", run_id)) != 1:
                raise permanent("the final artifact")
            return final.encode()

        def close(self):
            pass

    def gateway(**_kwargs):
        error = transient() if earlier_unread and not any(call[0] == "get_earlier" for call in calls) else None
        return Gateway(paired, calls, read_error=error)

    monkeypatch.setattr(claudexor_daemon, "read_owned_gateway", gateway)
    late._pass(world)
    address = {"task_id": late.TASK, "call_id": f"{world.seat.operation}_response"}
    if earlier_unread:
        assert late._record(world.root)["state"] == "pending"
        assert late._held_and_waiting(world.root) == (True, {"t1"})
        assert all(late._outcome(mark).get("votes") is False for mark in late._late_marks(world.root))
        with pytest.raises(FileNotFoundError):
            read_call_payload(world.root, **address)
        late._pass(world)
    data = read_call_payload(world.root, **address)[1]
    assert data["usage"]["verdict_method"] == "paired_final_blocker" and first in json.dumps(data["message"])
    assert first not in str(data["message"].get("content") or "") and "paired_output" not in data["usage"]
    record = late._record(world.root)
    assert record["state"] == "settled" and record["verdict"]["aggregate"] == "FAIL"
    [seat] = [row for row in record["rows"] if row["operation_id"] == world.seat.operation]
    answer = seat["answers"]["change"]
    assert answer["verdict"] == "FAIL" and [item["reason"] for item in answer["findings"]] == [last]
    marks = late._late_marks(world.root)
    [settlement] = [mark for mark in marks if late._outcome(mark).get("verdict") == "FAIL"]
    assert settlement["room_id"] == str(world.chats["alpha"])
    texts, sources = late._seen(world)
    late._no_secret(texts, sources)
    [body] = [body for body in sources["alpha"] if first in body]
    [shown] = [row for row in json.loads(body)["seats"] if row["operation_id"] == world.seat.operation]
    pair = shown["usage"]["paired_output"]
    assert pair["votes"] is False and last in pair["final"]["text"] and first in pair["earlier"]["text"]
    late._pass(world)
    assert {mark["id"] for mark in late._late_marks(world.root)} == {mark["id"] for mark in marks}
    assert [call[1] for call in calls if call[0] == "get_earlier"] == [world.run] * (1 + bool(earlier_unread))
    assert [call[1] for call in calls if call[0] == "get_final"] == ([world.run] if earlier_unread == "preview-final" else [])
    assert late._held_and_waiting(world.root) == (False, set()) and late._purchases(world.root) == world.purchases


def _older_parsers_stop(tmp_path, fake_route, monkeypatch):
    """A delegated run the engine failed with its whole output read, its seat parsed by an older response parser that
    did not project ``usage``: an engine code and the run's diagnostic, no typed stop."""
    from types import SimpleNamespace

    from ouroboros import review_pause, reviewer_slot_config
    from ouroboros.review_dispatch import review_reconciliation_identity
    from ouroboros.tools.review_response import parse_model_response
    from ouroboros.triad_review import parse_seat_answers

    fake_route.detail = _terminal_detail(_PARTIAL, state="failed")
    monkeypatch.setattr(reviewer_slot_config, "_last_execution_path", lambda: tmp_path / "last.json")
    slot = _agent_slot(slot_id="t1")
    request = _agent_request(session_root=str(tmp_path), surface="multi_model_review", call_type="multi_model_review",
                             retry_key=_RETRY, policy={"parts": {"t1": ("change",)}})
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=request.task_id,
                                                                     contract=_CONTRACT)
    [actor] = run_review_request(request, slots=[slot], drive_root=tmp_path, llm=FakeLLM(),
                                 usage_ctx=SimpleNamespace(task_lifecycle_bound=False)).actors
    parsed = parse_model_response(slot.model, actor, {})
    parsed.pop("usage", None)  # the older parser did not project this field
    [old] = parse_seat_answers({"results": [parsed]}, {"t1": ("change",)}).actor_records
    attempt = SimpleNamespace(task_id=request.task_id, root_task_id=request.task_id, review_retry_key=_RETRY,
                              review_contract_fingerprint=_CONTRACT, triad_raw_results=[old.to_dict()], scope_raw_result={})
    [(kind, slot_id, row)] = review_pause._left_rows(attempt)
    return attempt, row, review_pause._left_seat(kind, slot_id, row, row)


def test_an_older_parsers_failed_row_takes_the_stops_words_from_its_own_receipt(
        tmp_path, fake_route, monkeypatch, _offline_review_prices):
    """#3813 finding 7: the row keeps only the engine's code and diagnostic. Its own receipt, the same operation's,
    records the stop of that same failure with the run's whole words: the late mark shows them masked, voting nothing,
    the seat otherwise unchanged; the same seat under another operation reads nothing and stays an ordinary error
    (base: no typed stop on the row, so the receipt was never consulted)."""
    from ouroboros.review_owner_custody import read_seat_outcome, recover_stop_words
    from ouroboros.review_seat_outcome import room_seat_words, unvoted_shape
    from tests.launcher_network_guard import deny_real_network

    with deny_real_network() as net:
        attempt, row, seat = _older_parsers_stop(tmp_path, fake_route, monkeypatch)
        assert unvoted_shape(seat) == "" and not (seat.get("usage") or {}).get("partial_output")
        outcome, unread = read_seat_outcome(tmp_path, attempt, {**row, "surface": seat["surface"]})
        assert not unread and outcome["usage"]["partial_output"]["text"].endswith("The stop's last words.")
        [told] = recover_stop_words(tmp_path, attempt, [seat])
        sent = [(len(gw.start_requests), len(gw.cancels)) for gw in fake_route.instances]
        elsewhere = {**seat, "operation_id": "op-another"}
        assert recover_stop_words(tmp_path, attempt, [elsewhere]) == [elsewhere]
    assert not net
    words = told["usage"]["partial_output"]
    assert (words["partial"], words["votes"]) == (True, False) and words["text"].endswith("The stop's last words.")
    assert "compute_digest(payload)" not in words["text"] and {**told, "usage": None} == {**seat, "usage": None}
    assert "its partial output (no vote) is in the retained source" in room_seat_words(told)
    assert [(len(gw.start_requests), len(gw.cancels)) for gw in fake_route.instances] == sent
