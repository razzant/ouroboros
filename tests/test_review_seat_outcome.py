"""One declared producer contract drives durable records, gates and projections."""
from __future__ import annotations

import json
import queue
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from types import SimpleNamespace

import pytest

from ouroboros import review_custody, triad_review
from ouroboros.observability import read_call_payload
from ouroboros.review_records import ReviewActorRecord, ReviewRequest, ReviewSlot
from ouroboros.review_substrate import ReviewCoordinator, compact_review_projection
from ouroboros.tools.scope_review_contract import SCOPE_REQUIRED_ITEMS


def _body(critical=False):
    return json.dumps({"change": [{"item": "rollback", "verdict": "FAIL", "severity": "critical",
                                   "reason": "restore loses the prior value"}] if critical else [],
                       "change_clean": not critical,
                       "coupling": [{"item": item, "verdict": "PASS", "severity": "advisory",
                                     "reason": "checked callers"} for item in sorted(SCOPE_REQUIRED_ITEMS)]})  # sorted: the id must not depend on the hash seed


def _errors(root):
    path = root / "logs" / "events.jsonl"
    return [row for line in path.read_text().splitlines() if (row := json.loads(line))["type"] == "review_model_error"] if path.exists() else []


def _produce(root, text, parts, *, cost=None):
    class Answer:  # a normalized reply: the target it is priced under and the model the reply named
        def chat(self, **_kwargs):
            return {"content": text}, {"provider": "openai", "resolved_model": "observed/model",
                                       "reported_model": "observed/model", "cost": cost}

    ctx = SimpleNamespace(drive_root=root, task_id="truth", task_metadata={}, event_queue=queue.Queue(), pending_events=[])
    request = ReviewRequest(surface="multi_model_review", task_id="truth", goal="review", policy={"parts": parts})
    slot = ReviewSlot("seat", "requested/model", role_hint="Independent reviewer", native_retrieval_override=False)
    run = ReviewCoordinator(llm=Answer(), drive_root=root, usage_ctx=ctx).run(request, [slot])
    return run, ctx


@pytest.mark.parametrize("text,parts,verdict,parse,errors", [
    (_body(True), ["change", "coupling"], "FAIL", "valid", 0),
    (_body(), ["change", "coupling"], "PASS", "valid", 0),
    ("not an answer", ["result"], "DEGRADED", "malformed", 1),
])
def test_producer_consumer_and_cas_have_one_contract_truth(tmp_path, monkeypatch, text, parts, verdict, parse, errors):
    run, ctx = _produce(tmp_path, text, parts)
    [actor] = run.actors
    outcome = actor["outcome"]
    assert run.aggregate_signal == verdict
    assert actor["parse_status"] == outcome["parse"] == parse
    assert actor["transport_status"] == outcome["transport"] == "success"
    assert actor["model"] == "observed/model" and actor["provider"] == "openai"
    assert actor["actor_role"] == "Independent reviewer"
    assert actor["quorum_contribution"] == (parse == "valid")
    assert actor["enforcement_impact"] == ("veto" if verdict == "FAIL" else "supports_pass" if verdict == "PASS" else "abstains")
    assert {"outcome_id", "operation_id", "slot_id", "contract_id", "parts", "answers", "findings", "source_ref", "usage_ref"} <= outcome.keys()
    manifest, payload, _ = read_call_payload(tmp_path, **outcome["source_ref"])
    assert manifest["producer_complete"] is True
    assert payload["producer_outcome"]["outcome"] == outcome
    # What ran is the reply's own route; the configured row stays the request.
    execution = ctx._last_review_slot_executions["seat"]
    assert (execution["effective"]["model"], execution["effective"]["provider"]) == ("observed/model", "openai")
    assert execution["requested"]["model"] == "requested/model"
    assert len(_errors(tmp_path)) == errors

    def no_parse(*_a, **_kw):
        pytest.fail("a consumer reparsed the producer's answer")
    monkeypatch.setattr(triad_review, "whole_answer", no_parse)
    monkeypatch.setattr(triad_review, "parse_two_part_answer", no_parse)
    parsed = triad_review.parse_seat_answers({"results": [{**actor, "text": "malformed new settings"}]}, {"seat": ["change"]})
    assert parsed.actor_records[0].answers == outcome["answers"]
    assert parsed.actor_records[0].parts == parts
    triad_review.emit_review_model_error_events(ctx, parsed, source="multi_model_review")
    assert len(_errors(tmp_path)) == errors
    [projected] = compact_review_projection([asdict(run)])["panels"][0]["actors"]
    assert projected["parse_status"] == parse
    assert projected["semantic_verdict"] == (verdict if parse == "valid" else "")
    assert projected["provider"] == actor["provider"]


@pytest.mark.parametrize("state,transport,error_count", [
    ("in_flight", "", 0), ("pending_dispatch", "", 0),
    ("late_settled", "interrupted", 0), ("custody_lost", "provider_transport_error", 1),
    ("settled", "provider_transport_error", 1),
])
def test_pending_and_interruption_are_not_model_losses(tmp_path, state, transport, error_count):
    from ouroboros.review_seat_outcome import finalize_seat_outcome

    actor = ReviewActorRecord(slot_id="seat", model="m", status="error", operation_id="operation",
                              operation_state=state, late_result_pending=state in {"in_flight", "pending_dispatch", "custody_lost"},
                              transport_status=transport, error="no completed answer")
    request = ReviewRequest(surface="multi_model_review", task_id="truth", goal="g", policy={"parts": ["result"]})
    finalize_seat_outcome(request, ReviewSlot("seat", "m"), actor)
    triad_review.emit_review_run_errors(None, request, [actor], drive_root=tmp_path)
    triad_review.emit_review_run_errors(None, request, [actor], drive_root=tmp_path)
    assert len(_errors(tmp_path)) == error_count
    if state in {"in_flight", "pending_dispatch"}:
        assert actor.outcome["status"] == "pending" and actor.parse_status == "awaiting"
    if transport == "interrupted":
        assert actor.outcome["status"] == "interrupted" and actor.parse_status == "unavailable"


@pytest.mark.parametrize("delivery,gap", [
    ({"service_gap": "scratch_unavailable"}, "scratch_unavailable"),
    ({"service_gap": "OSError: raw detail"}, ""),  # only a bare typed code is a fact; no raw detail travels
    ({"strict_model": {"requested": False}}, ""), (None, ""),
])
def test_a_seats_failed_scratch_preparation_reaches_the_row_its_author_reads(delivery, gap):
    """``review_source_delivery.service_gap`` (fresh or cold, ``usage``) is projected onto the seat's outcome, which
    the author's rows (``review_change.review_result``) keep, and so do the compact handbacks: the commit gate's
    ``seat_verdicts`` and skill review's actor records and words, beside the seat's verdict; a seat with no failed
    preparation carries no field, and a good answer's verdict and quorum participation are the same as without it."""
    from ouroboros.review_ledger import build_rows
    from ouroboros.review_projection import seat_verdicts
    from ouroboros.review_seat_outcome import finalize_seat_outcome
    from ouroboros.skill_review_output import render_skill_review_block
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_skill import legacy_actor_records

    parts = ["change", "coupling"]
    request = ReviewRequest(surface="multi_model_review", task_id="truth", goal="g", policy={"parts": parts})

    def seat(usage):
        actor = ReviewActorRecord(slot_id="seat", model="m", status="ok", raw_text=_body(), operation_id="operation",
                                  operation_state="settled", usage=usage)
        finalize_seat_outcome(request, ReviewSlot("seat", "m"), actor)
        return actor

    plain, actor = seat({}), seat({} if delivery is None else {"review_source_delivery": delivery})
    [row] = build_rows({"structured": {"rows": [{"slot_id": "seat", "model": "m", "route": "agent_session",
                                                 "parts": parts}]}, "triad_raw": [asdict(actor)]})
    result = review_result({"rows": [row], "verdict": {"aggregate": "PASS"}}, reused=False)
    [shown] = result["rows"]
    assert shown["outcome"].get("service_gap", "") == gap and ("service_gap" in actor.outcome) is bool(gap)
    assert {k: v for k, v in actor.outcome.items() if k != "service_gap"} == plain.outcome
    assert (actor.semantic_verdict, actor.quorum_contribution) == ("PASS", True) == (plain.semantic_verdict,
                                                                                    plain.quorum_contribution)
    [verdict] = seat_verdicts({"rows": [row], "verdict": {"per_row": {"seat": "PASS"}}})
    [record] = legacy_actor_records(result)
    assert (verdict["verdict"], verdict.get("service_gap", ""), record.get("service_gap", "")) == ("PASS", gap, gap)
    words = render_skill_review_block({"skill": "s", "status": "clean", "raw_actor_records": [record]})
    assert ("Reviewer seat seat: scratch_unavailable: the host could not prepare" in words) is bool(gap)
    odd = render_skill_review_block({"skill": "s", "status": "clean", "raw_actor_records": [{"service_gap": ["x"]}]})
    assert "Reviewer seat" not in odd  # a malformed saved value neither raises nor speaks


@pytest.mark.parametrize("cell,gap", [
    ({"pending_invocation_id": "inv-1", "service_gap": "scratch_unavailable"}, "scratch_unavailable"),
    ({"pending_invocation_id": "inv-1", "delegated_run_id": "run-1", "service_gap": "scratch_unavailable"},
     "scratch_unavailable"),  # its run is bound and still live
    ({"service_gap": "scratch_unavailable"}, ""),  # its start settled: the session took both ids back
    ({"pending_invocation_id": "inv-1"}, ""),  # the start's folders were made
])
def test_a_row_made_while_no_run_reports_repeats_its_pending_starts_gap(cell, gap):
    """The waiter's timeout and a detached author's PENDING row (skill review's early return included) are made from
    the shared custody cell (``retry_state``): beside a pending start they repeat its exact ids and the bare
    ``service_gap`` it recorded, which the seat's outcome says; nothing is read or sent."""
    from ouroboros import review_pause
    from ouroboros.review_custody import ActiveReviewAttempt
    from ouroboros.review_seat_outcome import finalize_seat_outcome

    slot, request = ReviewSlot("seat", "m"), ReviewRequest(surface="skill_review", task_id="truth", goal="g")

    def error_actor(slot, error, operation_id="", operation_state="settled"):
        return ReviewActorRecord(slot.slot_id, slot.model, "error", error=error, operation_id=operation_id,
                                 operation_state=operation_state)

    waited = ActiveReviewAttempt(key="waited", operation_id="op", retry_state=dict(cell))
    left = ActiveReviewAttempt(key="left", operation_id="op", retry_state=dict(cell))
    left.author_left_for = review_pause.PROGRESS_EVENT
    for actor in (review_custody._late_or_timeout_actor(slot, waited, 1.0, error_actor),
                  review_pause.detached_actor(slot, left, error_actor, usage_ctx=None, request=request, operation=None)):
        ids = {key: actor.usage[key] for key in ("pending_invocation_id", "delegated_run_id") if key in actor.usage}
        assert ids == {key: cell[key] for key in ("pending_invocation_id", "delegated_run_id") if key in cell}
        assert finalize_seat_outcome(request, slot, actor).get("service_gap", "") == gap


@pytest.mark.parametrize("paused", [True, False])
def test_unsent_pause_refusal_is_not_a_reviewer_failure(tmp_path, paused):
    from ouroboros.review_seat_outcome import finalize_seat_outcome

    actor = ReviewActorRecord("seat", "m", "not_dispatched", operation_id="refused",
        operation_state="not_dispatched", usage={"owner_pause_preparing": paused}, error="unsent")
    request = ReviewRequest(surface="multi_model_review", goal="g", policy={"parts": ["result"]})
    finalize_seat_outcome(request, ReviewSlot("seat", "m"), actor)
    triad_review.emit_review_run_errors(None, request, [actor], drive_root=tmp_path)
    assert len(_errors(tmp_path)) == (0 if paused else 1)


def test_quorum_uses_assigned_seats_and_ignores_additional():
    from ouroboros.review_ledger import reduce_verdict

    records = [triad_review.ReviewActorRecord(model_id=str(i), status="responded" if i == 0 else "error",
                                             raw_text="", slot_id=str(i), parts=["result"],
                                             answers={"result": {"status": "responded", "verdict": "PASS"}} if i == 0 else {})
               for i in range(3)]
    panel = triad_review.ParsedTriadReview([], ["0"], records)
    assert not panel.quorum_met
    records[1].status, records[1].answers = "responded", records[0].answers
    assert panel.quorum_met
    records[1].additional = True
    rows = [record.to_dict() for record in records if not record.additional]
    quorum = reduce_verdict(rows)["quorum"]
    assert panel.quorum_met == (quorum["responded"] >= max(1, quorum["required"]))


def test_answer_progress_precedes_packet_parse(tmp_path, monkeypatch):
    from ouroboros.review_execution_projection import _reviewer_verb
    from ouroboros import review_seat_outcome

    observed = []
    parse = review_seat_outcome.finalize_seat_outcome
    monkeypatch.setattr(review_seat_outcome, "answer_received", lambda *_a: observed.append("received"))
    def finish(*args):
        if not args[-1].outcome:
            assert observed == ["received"]
            observed.append("parsed")
        return parse(*args)
    monkeypatch.setattr(review_seat_outcome, "finalize_seat_outcome", finish)
    _produce(tmp_path, "[]\nNO_FINDINGS", ["result"])
    assert observed == ["received", "parsed"]
    actor = ReviewActorRecord("s", "m", "ok")
    assert _reviewer_verb("multi_model_review", "finished", actor) == "answer received, verdict being read"
    actor.parse_status = "valid"
    assert _reviewer_verb("multi_model_review", "finished", actor) == "answered"
    actor.parse_status = "malformed"
    assert _reviewer_verb("multi_model_review", "finished", actor) == "returned an unreadable verdict"


@pytest.mark.parametrize("kind", ["session", "native"])
def test_retrieving_answer_progress_precedes_verdict_extraction(monkeypatch, kind):
    from ouroboros import review_execution, review_native_episode

    module = review_execution if kind == "session" else review_native_episode
    cls = module.AgentSessionReviewExecutor if kind == "session" else module.NativeToolRoundReviewExecutor
    observed = []
    def canonicalize(text, **_kwargs):
        assert observed == ["received"]
        observed.append("read")
        return text, "strict", {}
    monkeypatch.setattr(module, "canonicalize_session_verdict", canonicalize)
    request = ReviewRequest(surface="multi_model_review", goal="g", policy={"output_shape": "array"})
    slot = ReviewSlot("s", "m", route=cls.route, native_retrieval_override=kind == "native")
    executor = cls(review_execution.ReviewAssignment(request, slot), llm=object())
    executor._raw_transcript = "[]\nNO_FINDINGS"
    executor.answer_observer = lambda: observed.append("received")
    result = executor._verdict_result()
    assert result.raw_text == "[]\nNO_FINDINGS" and observed == ["received", "read"]


def test_gate_keeps_the_canonical_additional_seat_assignment():
    from ouroboros.review_seat_outcome import finalize_seat_outcome
    from ouroboros.tools.review import _collect_review_findings

    actor = ReviewActorRecord("adviser", "m", "ok", raw_text="[]\nNO_FINDINGS", operation_id="op")
    request = ReviewRequest(surface="multi_model_review", goal="g", policy={"parts": ["result"], "additional": True})
    finalize_seat_outcome(request, ReviewSlot("adviser", "m"), actor)
    result = _collect_review_findings(SimpleNamespace(), [{**asdict(actor), "text": actor.raw_text}],
                                     {"slot_ids": ["adviser"], "parts": [["coupling"]], "additional": [False]})
    [record] = result[3]
    assert record["additional"] is True and record["parts"] == ["result"]
    assert record["answers"] == actor.outcome["answers"]


def test_no_detach_waits_for_settlement_and_outer_exception_is_durable_before_ready(tmp_path, monkeypatch):
    from ouroboros.review_seat_outcome import publish_seat_execution

    entered, release, published = threading.Event(), threading.Event(), threading.Event()
    observed = []
    def fail(self, request, slot, **kw):
        entered.set()
        assert release.wait(10)
        raise ValueError("outer worker failed before executor preparation")
    monkeypatch.setattr(ReviewCoordinator, "_run_slot", fail)
    def publish(request, slot, actor, ctx, **kw):
        entry = next((e for e in review_custody._ACTIVE.values() if e.operation_id == actor.operation_id), None)
        observed.append(entry is None or entry.event.is_set())
        assert read_call_payload(tmp_path, **actor.outcome["source_ref"])[0]["producer_complete"]
        published.set()
        return publish_seat_execution(request, slot, actor, ctx, **kw)
    monkeypatch.setattr("ouroboros.review_seat_outcome.publish_seat_execution", publish)
    request = ReviewRequest(surface="multi_model_review", task_id="outer", goal="g", policy={"parts": ["result"]})
    coordinator = ReviewCoordinator(llm=object(), drive_root=tmp_path)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(coordinator.run, request, [ReviewSlot("seat", "m")])
            assert entered.wait(10)
            assert not future.done(), "ordinary whole-wave waiting stays intact"
            release.set()
            actor = future.result(timeout=10).actors[0]
        assert published.is_set() and observed == [False, True]
        assert actor["outcome"]["status"] == "error" and actor["response_ref"]
    finally:
        release.set()


def test_failed_durable_publication_never_marks_the_entry_ready(tmp_path):
    from ouroboros.review_wave import ReviewWave

    wave = ReviewWave(1)
    entry = review_custody.ActiveReviewAttempt("write-failed", "write-failed")
    actor = ReviewActorRecord("seat", "m", "ok", raw_text="[]\nNO_FINDINGS")
    observer = queue.Queue()
    def refuse(*_args):
        raise OSError("disk unavailable")
    with wave.worker(entry):
        review_custody._settle_review_attempt(entry, ReviewSlot("seat", "m"), actor,
            usage_ctx=None, request=ReviewRequest(surface="multi_model_review", goal="g"), task_id="t",
            result_queue=observer, settle_actor=refuse)
    pending = observer.get_nowait()
    assert not entry.event.is_set() and entry.actor is actor and entry.save_requested is not None
    assert (pending.operation_id, pending.operation_state, pending.late_result_pending) == ("write-failed", "in_flight", True)
    assert "saving its answer failed" in pending.error and wave.running == 0  # frees capacity, not custody


def test_a_held_answer_relays_only_its_ids_and_its_starts_bare_gap():
    """The pending row of an answer whose save failed keeps the held answer's ids and the bare ``service_gap`` its start
    recorded, as every other receipt of that seat says it; the code's detail and the answer itself never travel."""
    from ouroboros.review_wave import relay_answer

    entry = review_custody.ActiveReviewAttempt("held", "op-held")
    entry.actor = ReviewActorRecord("seat", "m", "ok", raw_text="[]\nNO_FINDINGS", operation_id="op-held", usage={
        "pending_invocation_id": "inv-held", "delegated_run_id": "run-held", "resolved_model": "m",
        "review_source_delivery": {"prompt_cache_ttl": "1h", "service_gap": "scratch_unavailable: OSError: /private/x"}})
    pending = relay_answer(entry, ReviewSlot("seat", "m"))
    assert (pending.operation_id, pending.operation_state, pending.late_result_pending) == ("op-held", "in_flight", True)
    assert {key: value for key, value in pending.usage.items() if key != "review_controller"} == {
        "pending_invocation_id": "inv-held", "delegated_run_id": "run-held",
        "review_source_delivery": {"service_gap": "scratch_unavailable"}}
    said = json.dumps(asdict(pending), default=str)
    assert "NO_FINDINGS" not in said and "/private/x" not in said


class _Disk:
    """The real substrate writes, failing while ``down``; ``attempts`` counts the answer's own saves
    (a pending row's best-effort error record is another write)."""

    def __init__(self, monkeypatch):
        from ouroboros import review_substrate

        self.down, self.attempts, real = True, 0, review_substrate.persist_call
        self.entered, self.release = threading.Event(), threading.Event()
        self.block = self.prompt_down = False
        def persist(*args, **kwargs):
            call_id = str(kwargs.get("call_id", ""))
            if self.down and self.prompt_down and call_id.endswith("_prompt"):
                raise OSError("prompt store unavailable")
            if call_id.endswith("_response"):
                self.attempts += 1
                if self.block:
                    self.entered.set()
                    assert self.release.wait(10), "test did not unblock the response writer"
                if self.down:
                    raise OSError("disk unavailable")
            return real(*args, **kwargs)
        monkeypatch.setattr(review_substrate, "persist_call", persist)


def _answering_seat(monkeypatch, sends, release=None):
    from ouroboros.review_dispatch import review_operation_binding

    def run_slot(self, request, slot, **kw):
        sends.append(kw["operation_id"])
        if release is not None:
            assert release.wait(10)
        return ReviewActorRecord(slot.slot_id, slot.model, "ok", raw_text="[]\nNO_FINDINGS", operation_id=kw["operation_id"],
                                 recovery_binding=review_operation_binding(request, slot, kw["operation_id"]))
    monkeypatch.setattr(ReviewCoordinator, "_run_slot", run_slot)


@pytest.fixture
def disk(monkeypatch):
    """The failing store; at teardown it recovers and every held answer lands, ending its worker."""
    disk = _Disk(monkeypatch)
    yield disk
    disk.down = False
    disk.release.set()
    for entry in list(review_custody._ACTIVE.values()):
        if entry.save_requested is not None:
            entry.save_requested.set()
            assert entry.event.wait(10)


def _held_threads():
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("ouroboros-review"))


def test_an_answer_whose_save_fails_never_holds_its_waiter_and_lands_once_with_its_id(tmp_path, monkeypatch, disk):
    """An exact retry after the model window nudges the writer without holding another observer."""
    import contextvars
    from ouroboros.review_wave import review_wave_scope

    sends = []
    _answering_seat(monkeypatch, sends)
    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 3600.0)  # only deliberate reads retry here
    coordinator = ReviewCoordinator(llm=object(), drive_root=tmp_path, usage_ctx=SimpleNamespace())
    request = ReviewRequest(surface="multi_model_review", task_id="held", goal="g", retry_key="held",
                            policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model")
    monkeypatch.setattr(review_custody, "_logical_timeout", lambda *_a: None)  # nothing bounds this wait
    with review_wave_scope(1) as wave, ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(contextvars.copy_context().run, coordinator.run, request, [slot]).result(timeout=10).actors[0]
        operation_id = first["operation_id"]
        assert first["outcome"]["status"] == "pending" and first["late_result_pending"] and sends == [operation_id]
        assert "saving its answer failed" in first["error"] and wave.running == 0
        assert disk.attempts == 1
        [entry] = review_custody._ACTIVE.values()
        entry.logical_deadline = 0.0  # preceding model's window is spent
        join_request = ReviewRequest(surface=request.surface, task_id=request.task_id, goal="g",
                                     retry_key=request.retry_key, reconcile_only=True, policy=request.policy)
        disk.block = True
        try:
            for reviewer in range(2):
                again = pool.submit(coordinator.run, join_request, [slot]).result(timeout=3).actors[0]
                assert (again["operation_id"], again["outcome"]["status"]) == (operation_id, "pending")
                assert disk.entered.wait(3), reviewer
            assert disk.attempts == 2 and sends == [operation_id]
            disk.down = False
        finally:
            disk.release.set()
        assert entry.event.wait(10)
        landed = coordinator.run(request, [slot]).actors[0]
    assert (landed["operation_id"], landed["status"], landed["outcome"]["status"]) == (operation_id, "ok", "responded")
    assert read_call_payload(tmp_path, **landed["outcome"]["source_ref"])[0]["producer_complete"]
    assert sends == [operation_id] and disk.attempts == 2 and not review_custody._ACTIVE
    assert entry.save_requested is None
    replay = coordinator.run(request, [slot]).actors[0]  # settled: the cached answer, nothing written or sent
    assert (replay["operation_id"], replay["outcome"]["status"], sends) == (operation_id, "responded", [operation_id])


def test_an_answer_saved_on_a_retry_shows_the_reviewers_own_story_too(tmp_path):
    """The receipt keeps the reading that votes; what anybody opens is the story with that reading after it."""
    request = ReviewRequest(surface="multi_model_review", task_id="retry", goal="g", policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model")
    actor = ReviewActorRecord("seat", "test/model", "ok", raw_text="[]", operation_id="op-retry",
                              usage={"verdict_method": "light_model_extraction"})
    actor._producer_payload = {"message": {"content": "[]", "session_transcript": "I read it all. Nothing to report."}}
    ReviewCoordinator(llm=object(), drive_root=tmp_path)._settle_actor(request, slot, actor)
    assert actor.raw_text.startswith("I read it all. Nothing to report.") and actor.outcome["verdict"] == "PASS"
    assert read_call_payload(tmp_path, **actor.outcome["source_ref"])[1]["message"]["content"] == "[]"


def _held(tmp_path, monkeypatch, retry_first_sec, task):
    sends = []
    _answering_seat(monkeypatch, sends)
    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", retry_first_sec)
    coordinator = ReviewCoordinator(llm=object(), drive_root=tmp_path, usage_ctx=SimpleNamespace())
    request = ReviewRequest(surface="multi_model_review", task_id=task, goal="g", retry_key=task,
                            policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model")
    return sends, coordinator, request, slot, coordinator.run(request, [slot]).actors[0]


def test_the_common_collector_retries_only_the_save_of_a_held_answer(tmp_path, monkeypatch, disk):
    """The reference reader and background collection return promptly while the exact save is blocked."""
    from ouroboros.review_operation import collect_recorded_review_actor

    sends, coordinator, request, _slot, pending = _held(tmp_path, monkeypatch, 3600.0, "collector")
    [entry] = review_custody._ACTIVE.values()
    def collect(ctx=None):
        return collect_recorded_review_actor(tmp_path, task_id=request.task_id, surface=request.surface,
                                            row=pending, retry_key=request.retry_key, usage_ctx=ctx)

    assert collect()["operation_state"] == "in_flight"
    assert disk.attempts == 1  # passive maintenance does not put a writer on its own stack
    disk.block = True
    with ThreadPoolExecutor(max_workers=2) as pool:
        try:
            assert pool.submit(collect, coordinator.usage_ctx).result(timeout=3)["operation_state"] == "in_flight"
            assert disk.entered.wait(3)
            assert pool.submit(collect).result(timeout=3)["operation_state"] == "in_flight"
            assert pool.submit(collect, coordinator.usage_ctx).result(timeout=3)["operation_state"] == "in_flight"
            disk.down = False
        finally:
            disk.release.set()
    assert entry.event.wait(10)
    actor = collect()
    assert (actor["operation_id"], actor["status"], actor["raw_text"], disk.attempts) == (
        pending["operation_id"], "ok", "[]\nNO_FINDINGS", 2)
    assert sends == [pending["operation_id"]] and not review_custody._ACTIVE


@pytest.mark.parametrize("prompt_down", [False, True])
def test_the_real_producer_does_not_retry_its_failed_save_in_the_initial_wait(tmp_path, monkeypatch, disk, prompt_down):
    from ouroboros.review_operation import collect_recorded_review_actor

    sends = []
    class Answer:
        def chat(self, **_kwargs):
            sends.append("paid-response")
            return {"content": "[]\nNO_FINDINGS"}, {"provider": "openai", "cost": 0.25}

    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 3600.0)
    request = ReviewRequest(surface="multi_model_review", task_id="real-writer", retry_key="real-writer", goal="g",
                            policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model", native_retrieval_override=False)
    coordinator = ReviewCoordinator(llm=Answer(), drive_root=tmp_path, usage_ctx=SimpleNamespace(drive_root=tmp_path))
    disk.prompt_down = prompt_down
    [pending] = coordinator.run(request, [slot]).actors
    assert pending["outcome"]["status"] == "pending" and disk.attempts == 1
    [entry] = review_custody._ACTIVE.values()
    def collect(ctx=None, task_id=request.task_id):
        return collect_recorded_review_actor(tmp_path, task_id=task_id, surface=request.surface,
                                            row=pending, retry_key=request.retry_key, usage_ctx=ctx)

    assert collect()["operation_state"] == "in_flight"
    assert collect(task_id="unrelated-task")["operation_state"] == "custody_lost"
    assert disk.attempts == 1
    disk.down = False
    collect(coordinator.usage_ctx)
    assert entry.event.wait(10)
    landed = collect()
    assert collect(task_id="unrelated-task")["operation_state"] == "custody_lost"
    [replayed] = coordinator.run(request, [slot]).actors
    assert replayed["operation_id"] == landed["operation_id"] and replayed["raw_text"] == landed["raw_text"]
    assert (landed["operation_id"], landed["raw_text"], disk.attempts, sends) == (
        pending["operation_id"], "[]\nNO_FINDINGS", 2, ["paid-response"])


@pytest.mark.parametrize("prompt_failures", [0, 1, 3], ids=["ordinary", "first-write-fails", "held-until-written"])
def test_a_prompt_whose_write_failed_is_saved_from_its_sent_words_before_its_answer_settles(
        tmp_path, monkeypatch, prompt_failures):
    """A saved answer keeps its assignment after the writer ends: never sent or written again, never rebuilt."""
    from ouroboros import review_substrate
    from ouroboros.review_operation import collect_recorded_review_actor

    sends, sent_messages, writes, real = [], [], [], review_substrate.persist_call
    class Answer:
        def chat(self, **kwargs):
            sends.append("paid-response")
            sent_messages.append(kwargs.get("messages"))
            return {"content": "[]\nNO_FINDINGS"}, {"provider": "openai", "cost": 0.25}

    def persist(*args, **kwargs):
        call_id = str(kwargs.get("call_id", ""))
        writes.append(call_id)
        # Only the seat's own prompt fails; a pending row's synthetic failure record is another operation.
        own_prompts = [c for c in writes if c.endswith("_prompt") and "_error" not in c]
        if call_id in own_prompts and len(own_prompts) <= prompt_failures:
            raise OSError("prompt store briefly unavailable")
        return real(*args, **kwargs)

    monkeypatch.setattr(review_substrate, "persist_call", persist)
    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 3600.0)  # only a deliberate read nudges
    request = ReviewRequest(surface="multi_model_review", task_id="prompt-held", retry_key="prompt-held", goal="g",
                            policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model", native_retrieval_override=False)
    coordinator = ReviewCoordinator(llm=Answer(), drive_root=tmp_path, usage_ctx=SimpleNamespace(drive_root=tmp_path))
    [first] = coordinator.run(request, [slot]).actors
    def collect(ctx=None):
        return collect_recorded_review_actor(tmp_path, task_id=request.task_id, surface=request.surface,
                                            row=first, retry_key=request.retry_key, usage_ctx=ctx)

    if prompt_failures > 2:  # the answer is saved and its prompt is not: held, never ready, never resent
        assert first["outcome"]["status"] == "pending" and collect()["operation_state"] == "in_flight"
        [entry] = review_custody._ACTIVE.values()
        collect(coordinator.usage_ctx)
        assert entry.event.wait(10)
    else:
        assert (first["status"], first["outcome"]["status"]) == ("ok", "responded")
    operation = first["operation_id"]
    def own(kind):
        return writes.count(f"{operation}_{kind}")

    assert not review_custody._ACTIVE and sends == ["paid-response"]
    assert (own("prompt"), own("response")) == (prompt_failures + 1, 1)
    landed = collect()  # the worker has ended: an address read, no model call
    assert landed["operation_state"] != "custody_lost", landed.get("error")
    assert (landed["operation_id"], landed["raw_text"]) == (operation, "[]\nNO_FINDINGS")
    [replayed] = coordinator.run(request, [slot]).actors
    assert (replayed["operation_id"], replayed["raw_text"]) == (operation, "[]\nNO_FINDINGS")
    _manifest, prompt, _refs = read_call_payload(tmp_path, task_id=request.task_id, call_id=f"{operation}_prompt")
    assert prompt["messages"] == sent_messages[0]  # the sent words, not a request/slot reconstruction
    assert sends == ["paid-response"] and (own("prompt"), own("response")) == (prompt_failures + 1, 1)


def test_a_reader_without_the_writers_registry_keeps_a_saved_answer_whose_prompt_is_still_held(tmp_path, monkeypatch):
    """Answer saved, prompt held: another process's reader names a gap while the holder lives, a loss once it is
    dead; after the prompt lands the same operation returns its words with no call, and a second read is the same."""
    from ouroboros import review_operation, review_substrate
    from ouroboros.review_operation import collect_recorded_review_actor

    sends, writes, real = [], [], review_substrate.persist_call
    class Answer:
        def chat(self, **_kwargs):
            sends.append("paid-response")
            return {"content": "[]\nNO_FINDINGS"}, {"provider": "openai", "cost": 0.25}

    def persist(*args, **kwargs):
        call_id = str(kwargs.get("call_id", ""))
        writes.append(call_id)
        own_prompts = [c for c in writes if c.endswith("_prompt") and "_error" not in c]
        if call_id in own_prompts and len(own_prompts) <= 3:
            raise OSError("prompt store briefly unavailable")
        return real(*args, **kwargs)

    monkeypatch.setattr(review_substrate, "persist_call", persist)
    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 3600.0)  # only a deliberate read nudges
    request = ReviewRequest(surface="multi_model_review", task_id="prompt-held-elsewhere",
                            retry_key="prompt-held-elsewhere", goal="g", policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model", native_retrieval_override=False)
    coordinator = ReviewCoordinator(llm=Answer(), drive_root=tmp_path, usage_ctx=SimpleNamespace(drive_root=tmp_path))
    [first] = coordinator.run(request, [slot]).actors
    operation, [entry] = first["operation_id"], review_custody._ACTIVE.values()
    assert first["outcome"]["status"] == "pending" and writes.count(f"{operation}_response") == 1
    with pytest.raises(FileNotFoundError):
        read_call_payload(tmp_path, task_id=request.task_id, call_id=f"{operation}_prompt")

    def elsewhere(holder, task_id=request.task_id):  # another process: no registry entry; its holder probes as given
        with monkeypatch.context() as other:
            other.setattr(review_custody, "_ACTIVE", {})
            other.setattr(review_operation, "controller_state", lambda *_args, **_kwargs: holder)
            return collect_recorded_review_actor(tmp_path, task_id=task_id, surface=request.surface,
                                                row=first, retry_key=request.retry_key)

    for holder in ("alive", "unknown"):
        gap = elsewhere(holder)
        assert (gap["operation_id"], gap["operation_state"], gap.get("raw_text") or "") == (operation, "in_flight", "")
        assert elsewhere(holder, task_id="unrelated-task")["operation_state"] == "custody_lost"
    assert elsewhere("dead")["operation_state"] == "custody_lost"  # the sent words ended with their only holder
    collect_recorded_review_actor(tmp_path, task_id=request.task_id, surface=request.surface, row=first,
                                  retry_key=request.retry_key, usage_ctx=coordinator.usage_ctx)  # the writer's nudge
    assert entry.event.wait(10)
    landed = elsewhere("dead")  # the prompt stands now: an address read, whoever held it
    assert (landed["operation_id"], landed["status"], landed["raw_text"]) == (operation, "ok", "[]\nNO_FINDINGS")
    assert elsewhere("dead") == landed and sends == ["paid-response"]
    assert (writes.count(f"{operation}_prompt"), writes.count(f"{operation}_response")) == (4, 1)


def test_an_early_reservation_whose_settlement_failed_keeps_a_held_answer_bound_by_its_attempt(tmp_path, monkeypatch):
    """#5020: the wave's attempt row was never rewritten (``settle_attempt`` refused), so a reader holds only the
    early reservation, without ``recovery_binding``. The attempt that reserved that operation on that seat binds it:
    pending while its owner lives, no words before the saved prompt, the same answer after it with no second call."""
    from ouroboros import review_operation, review_substrate
    from ouroboros.review_operation import collect_recorded_review_actor
    from ouroboros.tools.parallel_review import _reserved_actor_row

    sends, writes, real = [], [], review_substrate.persist_call
    class Answer:
        def chat(self, **_kwargs):
            sends.append("paid-response")
            return {"content": "[]\nNO_FINDINGS"}, {"provider": "openai", "cost": 0.25}

    def persist(*args, **kwargs):
        call_id = str(kwargs.get("call_id", ""))
        writes.append(call_id)
        if call_id.endswith("_prompt") and "_error" not in call_id and writes.count(call_id) <= 3:
            raise OSError("prompt store briefly unavailable")
        return real(*args, **kwargs)

    monkeypatch.setattr(review_substrate, "persist_call", persist)
    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 3600.0)
    request = ReviewRequest(surface="multi_model_review", task_id="early-row", retry_key="early-row", goal="g",
                            policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "test/model", native_retrieval_override=False)
    coordinator = ReviewCoordinator(llm=Answer(), drive_root=tmp_path, usage_ctx=SimpleNamespace(drive_root=tmp_path))
    [first] = coordinator.run(request, [slot]).actors
    operation, [entry] = first["operation_id"], review_custody._ACTIVE.values()
    early = _reserved_actor_row(slot, operation)
    assert first["outcome"]["status"] == "pending" and "recovery_binding" not in early

    def attempt(*rows):
        return SimpleNamespace(review_owner_pid=2 ** 22 + 7, review_owner_session_id="writer", paid=True,
                               tool_name="review_change", task_id=request.task_id, review_retry_key=request.retry_key,
                               triad_raw_results=list(rows), scope_raw_result=None)

    def elsewhere(holder, owner, task_id=request.task_id):
        with monkeypatch.context() as other:
            other.setattr(review_custody, "_ACTIVE", {})
            other.setattr(review_operation, "controller_state", lambda *_args, **_kwargs: holder)
            return collect_recorded_review_actor(tmp_path, task_id=task_id, surface=request.surface, row=early,
                                                retry_key=request.retry_key, attempt=owner)

    own = attempt(early)
    for holder in ("alive", "unknown"):
        gap = elsewhere(holder, own)
        assert (gap["operation_id"], gap["operation_state"], gap.get("raw_text") or "") == (operation, "in_flight", "")
        # Another address holds no producer outcome of its own: that seat is proven unreached there
        # (no loss) — ``_unreached_reservation``'s path, not this guard's, so the row stays owed.
        foreign = elsewhere(holder, own, task_id="unrelated-task")
        assert foreign["operation_state"] != "custody_lost"
        assert not (foreign.get("raw_text") or "")
        assert elsewhere(holder, None)["operation_state"] == "custody_lost"  # no attempt proves nothing
        other_seat = {**early, "slot_id": "another-seat"}
        assert elsewhere(holder, attempt(other_seat))["operation_state"] == "custody_lost"
        assert elsewhere(holder, attempt())["operation_state"] == "custody_lost"  # an attempt that never reserved it
    assert elsewhere("dead", own)["operation_state"] == "custody_lost"
    collect_recorded_review_actor(tmp_path, task_id=request.task_id, surface=request.surface, row=first,
                                  retry_key=request.retry_key, usage_ctx=coordinator.usage_ctx)  # the writer's nudge
    assert entry.event.wait(10)
    landed = elsewhere("dead", own)
    assert (landed["operation_id"], landed["status"], landed["raw_text"]) == (operation, "ok", "[]\nNO_FINDINGS")
    assert elsewhere("dead", own) == landed and sends == ["paid-response"]


from tests.test_plan_task_tool import harness as plan_harness  # noqa: E402, F401 — shared fixture


def test_fast_plan_ask_returns_when_dispatch_progress_fails_and_delivers_the_held_answer_once(
        plan_harness, monkeypatch, disk):  # noqa: F811 — the imported shared fixture
    from ouroboros import owner_mailbox, plan_record
    from ouroboros.store import StoreBusy
    from ouroboros.tools import plan_review_runtime
    from tests.test_plan_task_tool import CLEAN, _call, _write

    h = plan_harness
    h.state["slots"] = h.state["slots"][:1]
    ctx, sends, notices, failed = h.make_ctx(), [], [], []
    sent = threading.Event()
    real_patch, real_notice = plan_record.patch_document, owner_mailbox.write_task_message
    caller = threading.current_thread()

    class Answer:
        def chat(self, **_kwargs):
            sends.append(CLEAN)
            sent.set()
            return {"content": CLEAN}, {"provider": "openai", "cost": 0.25}

    def patch_progress(root, task_id, mutator, **kwargs):
        # The ask was durably appended; refuse the caller's next plan write at the actual store seam.
        if threading.current_thread() is caller and not failed and plan_record.load_plan_record(root, task_id)["asks"]:
            assert sent.wait(10)
            [entry] = review_custody._ACTIVE.values()
            assert entry.returned.wait(10), "the answer is held, not waiting on the model"
            assert entry.released_early and not entry.event.is_set()
            failed.append(entry)
            raise StoreBusy("the pending plan participant could not be updated")
        return real_patch(root, task_id, mutator, **kwargs)

    def deliver(*args, **kwargs):
        result = real_notice(*args, **kwargs)
        if kwargs.get("msg_id", "").startswith("plan-complete:"):
            notices.append((kwargs["msg_id"], result))
        return result

    monkeypatch.setattr(plan_review_runtime, "LLMClient", Answer)
    monkeypatch.setattr(plan_record, "patch_document", patch_progress)
    monkeypatch.setattr(owner_mailbox, "write_task_message", deliver)
    monkeypatch.setattr("ouroboros.review_wave.SAVE_RETRY_FIRST_SEC", 0.1)

    def ask():
        _write(ctx)
        return _call(ctx, ask=["s1"])

    try:
        ask()
        [entry] = failed
        [original] = plan_record.load_plan_record(h.drive, ctx.task_id)["asks"]
        assert original["participants"][0]["status"] == "pending"
        assert not entry.event.is_set() and notices == [] and sends == [CLEAN]
    finally:
        disk.down = False
        # On baseline the failure is deliberately allowed to escape, but the producer still drains.
        if failed:
            assert failed[0].event.wait(10)
    from tests.test_plan_explicit_continuation import _eventually

    # A new dispatch's frame names its ledger record (#4928); an earlier-schema ask keeps its bare id (test_reviewer_panel_r3).
    expected = f"plan-complete:{ctx.task_id}:{original['ask_id']}:{original['record_id']}"
    _eventually(lambda: notices, lambda got: got == [(expected, True)], "one delivered settlement frame")
    text, _ = _call(ctx)
    [same] = plan_record.load_plan_record(h.drive, ctx.task_id)["asks"]
    assert same["ask_id"] == original["ask_id"] and "Looks sound to me." in text
    [participant] = same["participants"]
    assert (participant["operation_id"], participant["status"]) == (entry.operation_id, "answered")
    assert sends == [CLEAN] and notices == [(expected, True)]


def test_detached_worker_reports_uncaught_exception_to_thread_hook(monkeypatch):
    from ouroboros.review_wave import start_observed

    error, seen, reported = RuntimeError("synthetic worker failure"), [], threading.Event()

    def fail():
        raise error

    def hook(args):
        seen.append(args.exc_value)
        reported.set()

    monkeypatch.setattr(threading, "excepthook", hook)
    result = start_observed(fail, report_uncaught=True)
    assert reported.wait(10) and seen == [error] and result.exception() is error


def test_a_held_answer_lands_by_itself_when_writing_recovers(tmp_path, monkeypatch, disk):
    """Nobody re-reads: the ended worker's own thread retries with backoff, then ends."""
    sends, coordinator, request, slot, pending = _held(tmp_path, monkeypatch, 0.05, "auto")
    [entry] = review_custody._ACTIVE.values()
    disk.down = False
    assert entry.event.wait(10), "the held answer's own worker saved it once writing recovered"
    landed = coordinator.run(request, [slot]).actors[0]
    assert (landed["operation_id"], landed["outcome"]["status"]) == (pending["operation_id"], "responded")
    assert sends == [pending["operation_id"]]
    for thread in [t for t in threading.enumerate() if t.name.startswith("ouroboros-review")]:
        thread.join(10)
    assert not _held_threads()


@pytest.mark.parametrize("when", ["new", "rejoin", "after_claim"])
def test_local_worker_start_refusal_preserves_the_external_invocation(tmp_path, monkeypatch, when):
    from ouroboros.review_execution import ReviewRouteKind

    sends, workers = [], []
    entered = threading.Event()
    invocation = "first-invocation"
    start = threading.Thread.start
    refuse_before = when == "new"

    def starting(thread):
        if thread.name != "ouroboros-review-plan_review-seat":
            return start(thread)
        if refuse_before:
            raise RuntimeError("no local worker available")
        start(thread)
        workers.append(thread)
        if when == "after_claim":
            assert entered.wait(5)
            raise RuntimeError("local start reported an error after the worker claimed the job")

    def seat(self, request, slot, *, operation_id, retry_state, **_kwargs):
        sends.append((operation_id, dict(retry_state)))
        entered.set()
        if when == "rejoin" and not retry_state:
            return ReviewActorRecord(slot.slot_id, slot.model, "error", error="the external review is pending",
                                     operation_id=operation_id, operation_state="in_flight",
                                     usage={"pending_invocation_id": invocation, "delegated_run_started": True})
        return ReviewActorRecord(slot.slot_id, slot.model, "ok", raw_text="[]\nNO_FINDINGS", operation_id=operation_id)

    monkeypatch.setattr(threading.Thread, "start", starting)
    monkeypatch.setattr(ReviewCoordinator, "_run_slot", seat)
    ctx = SimpleNamespace()
    request = ReviewRequest(surface="plan_review", task_id="read-refused", retry_key="read-refused", goal="g",
                            policy={"parts": ["result"]})
    slot = ReviewSlot("seat", "named/model", route=ReviewRouteKind.AGENT_SESSION, timeout_sec=30)
    coordinator = ReviewCoordinator(llm=object(), drive_root=tmp_path, usage_ctx=ctx)

    def run():
        try:
            return coordinator.run(request, [slot]).actors[0]
        finally:
            for worker in workers:
                worker.join(10)
                assert not worker.is_alive()

    first = run()
    if when == "new":
        assert first["status"] == first["operation_state"] == "not_dispatched"
        assert sends == [] and not review_custody._ACTIVE
    elif when == "after_claim":
        assert first["outcome"]["status"] == "responded" and sends == [(first["operation_id"], {})]
    else:
        operation = first["operation_id"]
        assert first["usage"]["delegated_run_started"] and first["usage"]["pending_invocation_id"] == invocation
        refuse_before = True
        refused = run()
        assert (refused["operation_id"], refused["operation_state"], refused["model"]) == (
            operation, "in_flight", "named/model")
        assert refused["late_result_pending"] and refused["usage"].get("cost") is None
        assert refused["usage"]["pending_invocation_id"] == invocation and sends == [(operation, {})]
        assert list(ctx._review_pending_invocations.values()) == [
            {"operation_id": operation, "pending_invocation_id": invocation}]
        refuse_before = False
        assert run()["outcome"]["status"] == "responded"
        assert sends == [(operation, {}), (operation, {"pending_invocation_id": invocation})]


def test_an_interrupted_synchronous_caller_leaves_while_its_producer_lives(monkeypatch):
    """The synchronous plan bridge leaves the producer when the caller's wait is interrupted."""
    import asyncio
    from ouroboros import review_wave
    from ouroboros.tools.plan_ask import run_plan_coroutine

    class Interrupted(BaseException):
        pass

    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    def producer():
        entered.set()
        assert release.wait(10)
        finished.set()
        return "answer"
    async def council():
        return await asyncio.get_running_loop().run_in_executor(None, producer)
    submit, observed = review_wave.start_observed, []
    def interrupt(*_args):
        assert entered.wait(10)
        raise Interrupted()
    def start(*args, **kwargs):
        observed.append(submit(*args, **kwargs))
        return SimpleNamespace(result=interrupt)
    monkeypatch.setattr(review_wave, "start_observed", start)
    try:
        with pytest.raises(Interrupted):
            run_plan_coroutine(council())
        assert entered.is_set() and not finished.is_set()
    finally:
        release.set()
        for future in observed:
            assert future.result(timeout=10) == "answer"


_PAIRED_FINAL = "Tests: 14 passed. The fixture keeps auth_token = compute_digest(payload) for later."
_PAIRS = {  # what the earlier look found, and the final read beside it
    "both": ({"text": "The latch is missing."}, _PAIRED_FINAL),
    "final_gap": ({"text": "The latch is missing.", "official_final_unavailable": "http_404: over the artifact limit"}, ""),
    "earlier_gap": ({"unavailable": "artifact_unavailable"}, _PAIRED_FINAL),
    "earlier_owed": ({"unknown": "catalog_unreadable", "retry": "transient"}, _PAIRED_FINAL),
    "voted": ({"text": "The latch is missing."}, '{"findings": []}'),
}


@pytest.mark.parametrize("case", list(_PAIRS))
def test_a_pair_read_without_a_combined_verdict_carries_both_masked_texts_to_its_room(case):
    """#3813 R3 (b): a run whose final and earlier answer were both read (each whole, or as its named gap) and formed
    no combined verdict carries both to its room, masked and voting nothing, whatever method left it without one, and
    the room names them. A pair whose earlier answer is still owed shows nothing yet; a seat that voted keeps no such
    copy (base: its receipt held both texts while the room said the seat gave no answer)."""
    from ouroboros.review_seat_outcome import room_seat_words as _seat_words
    from ouroboros.review_seat_outcome import unvoted_output

    earlier, final = _PAIRS[case]
    voted = case == "voted"
    actor = ReviewActorRecord("seat", "opus", "ok" if voted else "empty", raw_text=final if voted else "",
                              operation_state="late_settled",
                              usage={"verdict_method": "strict" if voted else "paired_verdict_unavailable"})
    message = {"content": actor.raw_text, "session_transcript": final, "earlier_assistant_output": earlier}
    kept = unvoted_output(actor, message).usage.get("paired_output")
    said = _seat_words(asdict(actor))
    if case in ("earlier_owed", "voted"):
        assert kept is None and "combined verdict" not in said
        return
    assert kept["votes"] is False and set(kept) == {"votes", "final", "earlier"} and "partial_output" not in actor.usage
    masked = _PAIRED_FINAL.replace("compute_digest(payload)", "***REDACTED***")
    assert kept["final"] == ({"gap": "http_404: over the artifact limit"} if case == "final_gap" else {"text": masked})
    assert kept["earlier"] == ({"gap": "artifact_unavailable"} if case == "earlier_gap" else {"text": "The latch is missing."})
    assert said.startswith("answered without a combined verdict; ") and "no answer" not in said, said
    assert ("earlier report" in said) == (case != "earlier_gap") and ("could not be read whole" in said) == (case == "final_gap")


def test_a_seats_unvoted_words_ride_its_parsed_record_and_nothing_else_of_its_usage():
    """#3813 R3 (b): the parsed seat record a panel keeps (its attempt row) carries only the masked words its seat kept
    without voting (``triad_review.UNVOTED_OUTPUTS``), never the rest of its usage; a seat with none keeps no usage
    (base: the parsed record dropped them, so a live wave's room never saw them)."""
    paired = {"votes": False, "final": {"text": "Tests: 14 passed."}, "earlier": {"gap": "artifact_unavailable"}}
    partial = {"partial": True, "votes": False, "gap": "RuntimeError: the partial output could not be read"}
    seats = [{"slot_id": "pair", "model": "opus", "status": "empty", "text": "", "parts": ["change"],
              "usage": {"paired_output": paired, "verdict_method": "paired_verdict_unavailable", "cost": 0.4}},
             {"slot_id": "stop", "model": "opus", "status": "error", "error": "ended cancelled", "text": "",
              "failure_code": "review_run_cancelled", "usage": {"partial_output": partial, "cost": 0.1}},
             {"slot_id": "plain", "model": "opus", "status": "error", "error": "boom", "text": "",
              "usage": {"cost": 0.1, "paired_output": "not an object"}}]
    pair, stop, plain = triad_review.parse_seat_answers(
        {"results": seats}, {seat["slot_id"]: ("change",) for seat in seats}).actor_records
    assert pair.to_dict()["usage"] == {"paired_output": paired}
    assert stop.to_dict()["usage"] == {"partial_output": partial}
    assert "usage" not in plain.to_dict()


def test_a_checkpoint_that_kept_both_answers_whole_brings_both_to_its_room_voting_nothing(tmp_path, monkeypatch):
    """#3813 K1: the process died after the live reader checkpointed a run's final AND its earlier report, before the
    producer receipt; the engine is gone, so the checkpoint is the evidence. Its terminal observation shows both, each
    masked under its own name and provenance, in one non-voting publication: the room's lines name the final and the
    earlier report, and the source it links keeps both (base: only the final was read, the earlier report holding the
    findings never reached the room, and the observation was marked published)."""
    from ouroboros import delegate_custody as custody
    from ouroboros import late_review_marks, review_pause
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.review_dispatch import review_reconciliation_identity
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.review_seat_outcome import read_terminal_answer, stage_terminal_answer_candidate
    from tests.test_review_session_delivery import _CONTRACT, _MASKABLE, _RETRY, _TASK, _answered_wave, _no_send

    root, repo = tmp_path / "data", tmp_path / "repo"
    root.mkdir(), repo.mkdir()
    final, earlier = "Tests: 14 passed.", _MASKABLE
    _record, attempt, _ctx = _answered_wave(root, repo, text=final, checkpoint="paired", outcome="unknown", earlier=earlier)
    _no_send(monkeypatch)
    slot = ReviewSlot(slot_id="a", model="opus", route=ReviewRouteKind.AGENT_SESSION)
    request = ReviewRequest(surface="multi_model_review", task_id=_TASK, goal="g", retry_key=_RETRY,
                            call_type="multi_model_review")
    request.reconciliation_identity = review_reconciliation_identity(request, [slot], root_task_id=_TASK, contract=_CONTRACT)
    wait = {}
    stage_terminal_answer_candidate(root, request, slot, attempt.triad_raw_results[0],
                                    {**custody.invocation_record(root, "inv-answer"), "invocation_id": "inv-answer"}, wait)
    text, words = read_terminal_answer(root, wait["candidate"])
    masked = earlier.replace("compute_digest(payload)", "***REDACTED***")
    assert text == final and words["answer"] == "final" and words["provenance"] == "redacted_copy"
    kept = words["earlier_assistant_output"]
    assert (kept["text"], kept["answer"], kept["provenance"]) == (masked, "earlier_assistant_output", "redacted_copy")

    marks = []
    monkeypatch.setattr(late_review_marks, "publish_late_review",
                        lambda _root, mark: marks.append(mark) or SimpleNamespace(status="saved"))
    duty = {"surface": "change", "task_id": _TASK, "retry_key": _RETRY, "record_id": "rec-k1", "drive_root": str(root)}
    review_pause._publish_terminal_observations(root, duty, {"op-answer": wait}, None)
    [mark] = marks
    assert mark["outcome"] == {"verdict": "", "votes": False} and wait.get("terminal_observation")
    lines = "\n".join(mark["lines"])
    assert "Final answer: Tests: 14 passed." in lines and "Earlier report: The retry keeps" in lines
    assert "compute_digest(payload)" not in lines
    final_seat, earlier_seat = json.loads(read_actor_source_bytes(root, _TASK, mark["source_ref"]))["seats"]
    assert (final_seat["raw_text"], final_seat["words"]["answer"]) == (final, "final")
    assert "earlier_assistant_output" not in final_seat["words"]
    assert (earlier_seat["raw_text"], earlier_seat["words"]["answer"]) == (masked, "earlier_assistant_output")
    assert earlier_seat["words"]["masked"] == ["secret_literal_assignment"] and earlier_seat["run_id"] == "run-answer"


def test_a_stopped_or_paired_seat_keeps_its_unvoted_words_through_the_response_parser_to_its_room():
    """#3813 K2: the multi-model response parser keeps only a seat's ``UNVOTED_OUTPUTS`` in both of its branches, so the
    parsed records (a stop the parser names ``interrupted`` with only its diagnostic as text; a pair it names
    ``parse_failure`` of its empty text) still carry them, and the room's words name them as kept, never as an answer
    in the source (base: the parser dropped them and the room said the stop answered, the pair gave nothing)."""
    from ouroboros.review_seat_outcome import room_seat_words as _seat_words
    from ouroboros.tools.review_response import parse_model_response

    partial = {"partial": True, "votes": False, "text": "The latch fails on the second path."}
    paired = {"votes": False, "final": {"text": "Tests: 14 passed."}, "earlier": {"text": "The latch is missing."}}
    stop = {"error": "Error: ended cancelled", "failure_code": "review_run_cancelled", "slot_id": "stop",
            "usage": {"partial_output": partial, "cost": 0.1, "delegated_run_id": "run-1"}}
    pair = {"choices": [{"message": {"content": ""}}], "slot_id": "pair",
            "usage": {"paired_output": paired, "verdict_method": "paired_verdict_unavailable", "cost": 0.4}}
    plain = {"error": "Error: boom", "slot_id": "plain", "usage": {"cost": 0.1, "partial_output": "not an object"}}
    rows = [parse_model_response("opus", result, {}) for result in (stop, pair, plain)]
    assert [row.get("usage") for row in rows] == [{"partial_output": partial}, {"paired_output": paired}, None]
    records = triad_review.parse_seat_answers({"results": rows}, {row["slot_id"]: ("change",) for row in rows}).actor_records
    stopped, pair_row, plain_row = (record.to_dict() for record in records)
    assert (stopped["status"], stopped["raw_text"]) == ("interrupted", "Error: ended cancelled")
    assert (pair_row["status"], pair_row["raw_text"]) == ("parse_failure", "")
    assert stopped["usage"] == {"partial_output": partial} and pair_row["usage"] == {"paired_output": paired}
    said = _seat_words(stopped)
    assert said.startswith("failed: Error: ended cancelled") and "partial output (no vote) is in the retained source" in said
    said = _seat_words(pair_row)
    assert said.startswith("answered without a combined verdict; its final answer and earlier report"), said
    from ouroboros.review_seat_outcome import unvoted_shape

    assert [unvoted_shape(row) for row in (stopped, pair_row, plain_row)] == ["stopped", "paired", ""]


def test_a_legacy_stop_whose_row_kept_only_its_diagnostic_reads_its_words_from_its_receipt(monkeypatch):
    """#3813 K2: an earlier version kept a stopped seat as the parser projected it (``interrupted``, the run's diagnostic
    as its only text) and no masked copy of its words; the late mark reads them once from its own stop receipt. Stop is
    asked before that read (K5) and a receipt that does not read now fails the pass (base: such a row was not
    recognized as a stop, so its words never reached the room)."""
    from ouroboros import review_owner_custody, review_pause

    row = {"slot_id": "stop", "operation_id": "op-stop"}
    monkeypatch.setattr(review_pause, "_left_rows", lambda _attempt: iter([("change", "stop", row)]))
    reads, partial = [], {"partial": True, "votes": False, "text": "The latch fails."}

    def receipt(_ledger, _attempt, asked, **_shared):  # the duty's wait and its Stop (K5)
        reads.append(asked["operation_id"])
        return {"failure_code": "review_run_cancelled", "usage": {"partial_output": partial}}, ""

    monkeypatch.setattr(review_owner_custody, "read_seat_outcome", receipt)
    seat = {"surface": "change", "slot_id": "stop", "operation_id": "op-stop", "status": "interrupted",
            "raw_text": "Error: ended cancelled", "failure_code": "review_run_cancelled", "operation_state": "settled"}
    [told] = review_owner_custody.recover_stop_words("ledger", object(), [seat])
    assert told["usage"]["partial_output"] == partial and reads == ["op-stop"]
    answered = {**seat, "status": "ok", "failure_code": "", "raw_text": "[]"}
    assert review_owner_custody.recover_stop_words("ledger", object(), [answered]) == [answered] and reads == ["op-stop"]
    with pytest.raises(review_pause._StopAsked):
        review_owner_custody.recover_stop_words("ledger", object(), [seat], lambda: True)
    assert reads == ["op-stop"]


def test_a_stop_whose_output_did_not_read_in_time_is_read_again_until_it_reads(monkeypatch):
    """#3813 C3: a live stop kept its output's gap as a read still owed (``retry: transient``). The late mark reads
    the stop's receipt and then that same output again (``reread_stopped_output``, an engine read alone); one that
    still does not read fails the pass with the seat as it was, one that reads shows the words, and the seat still
    votes nothing (base: the live seat's timeout was a final gap)."""
    from ouroboros import review_owner_custody, review_pause, review_session_custody

    row, owed = {"slot_id": "stop", "operation_id": "op-stop"}, {"partial": True, "votes": False, "retry": "transient", "gap": "t/o"}
    words, rereads = {"partial": True, "votes": False, "text": "The latch fails."}, []
    monkeypatch.setattr(review_pause, "_left_rows", lambda _attempt: iter([("change", "stop", row)]))
    monkeypatch.setattr(review_owner_custody, "read_seat_outcome", lambda *_a, **_k: (
        {"failure_code": "review_run_cancelled", "usage": {"partial_output": owed}}, ""))

    def reread(_root, outcome, **_shared):  # the seat's verified wait and its Stop
        rereads.append(outcome["usage"]["partial_output"])
        if len(rereads) == 1:
            raise OSError("the output does not read whole now")
        return words

    monkeypatch.setattr(review_session_custody, "reread_stopped_output", reread)
    seat = {"surface": "change", "slot_id": "stop", "operation_id": "op-stop", "status": "error", "raw_text": "",
            "failure_code": "review_run_cancelled", "operation_state": "settled", "usage": {"partial_output": owed}}
    with pytest.raises(OSError):
        review_owner_custody.recover_stop_words("ledger", object(), [seat])
    [told] = review_owner_custody.recover_stop_words("ledger", object(), [seat])
    assert told["usage"]["partial_output"] == words and told["status"] == "error" and rereads == [owed, owed]


def test_only_a_recorded_stop_makes_a_failed_seats_text_a_diagnostic():
    """#3813: a failed seat is a stopped run's only by its recorded stop (its code, its engine state or the partial
    output only a stop keeps), whatever text the parser put there; that state rides both parser projections. An
    ordinary error, a blank one, a malformed copy and a seat that answered stay what they were (base: an engine-failed
    run with its own code lost its state in the parser, and its diagnostic read as an answer kept in the source)."""
    from ouroboros.review_seat_outcome import room_seat_words as _seat_words
    from ouroboros.review_seat_outcome import unvoted_shape
    from ouroboros.tools.review_response import parse_model_response

    owed = {"partial": True, "votes": False, "retry": "transient", "gap": "the artifact did not answer"}
    raw = [{"error": "Error: run failed", "failure_code": "quota_hit", "slot_id": "failed",
            "usage": {"review_run_state": "failed", "partial_output": owed, "cost": 0.1}},
           {"error": "Error: run failed", "failure_code": "quota_hit", "slot_id": "empty", "usage": {"review_run_state": "failed"}},
           {"error": "Error: ended failed", "failure_code": "review_run_failed", "slot_id": "cold", "usage": {}},
           {"error": "Error: boom", "failure_code": "quota_hit", "slot_id": "plain",
            "usage": {"review_run_state": {"not": "a state"}, "partial_output": "not an object"}}]
    rows = [parse_model_response("opus", result, {}) for result in raw]
    records = triad_review.parse_seat_answers({"results": rows}, {row["slot_id"]: ("change",) for row in rows}).actor_records
    failed, empty, cold, plain = (record.to_dict() for record in records)
    assert failed["usage"] == {"partial_output": owed, "review_run_state": "failed"}
    assert empty["usage"] == {"review_run_state": "failed"} and "usage" not in cold and "usage" not in plain
    assert [unvoted_shape(row) for row in (failed, empty, cold, plain)] == ["stopped", "stopped", "stopped", ""]
    assert all(row["status"] == "error" and row["raw_text"] and not row["parsed_items"] for row in (failed, empty, cold, plain))
    assert _seat_words(failed) == f"failed: Error: run failed; its partial output could not be read ({owed['gap']})"
    assert [_seat_words(row) for row in (empty, cold)] == ["failed: Error: run failed", "failed: Error: ended failed"]
    assert _seat_words(plain).startswith("answered without a verdict read here")  # an ordinary error is read as before
    admitted = {**plain, "usage": {"partial_output": owed}}  # what admitted the owed read is enough to recognize it
    assert unvoted_shape(admitted) == "stopped"
    assert [unvoted_shape({**failed, "status": status}) for status in ("ok", "responded", "partial")] == ["", "", ""]
    assert unvoted_shape({**plain, "raw_text": "  "}) == ""
    for state in ("succeeded", "working", "stopped", "", ["failed"]):  # only a typed unsuccessful terminal is a stop
        row = parse_model_response("opus", {**raw[0], "usage": {"review_run_state": state}}, {})
        assert "usage" not in row and unvoted_shape({**plain, "usage": {"review_run_state": state}}) == ""
    assert unvoted_shape({**plain, "usage": {"partial_output": {"text": "unshaped"}}}) == ""


# ---------------------------------------------------------------------------
# #3813 R5: SQLite read gaps, a final blocker's pair, an older parser's stop
# ---------------------------------------------------------------------------

_KEPT_SECRET = "auth_token = compute_digest(payload) here"


def test_sqlite_refusal_of_a_review_call_is_a_read_gap_never_absence_or_corruption():
    """#3813 finding 2: SQLite refusing a retained review call (a disk I/O error, a lock) is saved bytes that did not
    read now (``read_gap``); a missing file stays absence and SQLite's corruption verdict stays itself (base: the raw
    ``OperationalError`` escaped the receipt reader and its caller took it for a lost outcome)."""
    import sqlite3

    from ouroboros.review_seat_outcome import call_read, read_gap
    from tests.launcher_network_guard import deny_real_network

    def raising(exc):
        def read(_root, **_args):
            raise exc
        return read

    with deny_real_network() as net:
        with pytest.raises(OSError) as io:
            call_read(raising(sqlite3.OperationalError("disk I/O error")), "root", task_id="t", call_id="op-t1_error")
        assert read_gap(io.value) and not isinstance(io.value, FileNotFoundError) and "op-t1_error" in str(io.value)
        assert getattr(io.value, "_evidence_read_contended") is False
        with pytest.raises(OSError) as locked:
            call_read(raising(sqlite3.OperationalError("database is locked")), "root", call_id="op-t1_error")
        assert read_gap(locked.value) and locked.value._evidence_read_contended is True
        with pytest.raises(sqlite3.DatabaseError) as corrupt:
            call_read(raising(sqlite3.DatabaseError("database disk image is malformed")), "root", call_id="c")
        assert type(corrupt.value) is sqlite3.DatabaseError and not read_gap(corrupt.value)
        with pytest.raises(FileNotFoundError):
            call_read(raising(FileNotFoundError("gone")), "root", call_id="c")
        assert call_read(lambda root, **args: (root, args), "root", call_id="c") == ("root", {"call_id": "c"})
    assert not net


def test_the_actual_receipt_lookup_turns_a_sqlite_fault_into_a_gap_and_then_reads(monkeypatch, tmp_path):
    """#3813 finding 2, the addressed lookup itself: one disk I/O fault on the error receipt raises a read gap (the
    duty stays owed), the next read returns that same receipt; nothing is skipped to the other suffix."""
    import sqlite3

    from ouroboros import observability
    from ouroboros.review_seat_outcome import read_gap, read_review_producer_receipt
    from tests.launcher_network_guard import deny_real_network

    calls, faults = [], []

    def payload(root, *, task_id, call_id):
        calls.append(call_id)
        if call_id.endswith("_response"):
            raise FileNotFoundError(call_id)
        if not faults:
            faults.append(call_id)
            raise sqlite3.OperationalError("disk I/O error")
        return {"call_id": call_id}, {"error": "stopped"}, {"manifest_ref": {"sha256": "m"}}

    monkeypatch.setattr(observability, "read_call_payload", payload)
    with deny_real_network() as net:
        with pytest.raises(OSError) as gap:
            read_review_producer_receipt(tmp_path, "task", "op-t1")
        assert read_gap(gap.value) and calls == ["op-t1_response", "op-t1_error"]
        suffix, (manifest, body, _refs) = read_review_producer_receipt(tmp_path, "task", "op-t1")
    assert not net and suffix == "error" and manifest["call_id"] == "op-t1_error" and body == {"error": "stopped"}


def _blocker_actor(**changes):
    final = json.dumps([{"item": "code_quality", "severity": "critical", "verdict": "FAIL",
                         "reason": "Independent blocker in artifact lookup"}])
    actor = ReviewActorRecord(slot_id="t1", model="m", status="responded", raw_text=final, signal="FAIL",
                              usage={"verdict_method": "paired_final_blocker"})
    for key, value in changes.items():
        setattr(actor, key, value)
    message = {"content": final, "session_transcript": final,
               "earlier_assistant_output": {"text": f"The initial report found a separate defect: {_KEPT_SECRET}."}}
    return actor, message


def test_a_final_blockers_pair_rides_beside_its_one_vote_masked_and_voting_nothing():
    """#3813 finding 3: a pair whose final answer alone proves a blocker votes that blocker only; both texts it was read
    from ride beside it masked, voting nothing, so the earlier report's separate finding reaches the room. The vote,
    its text and status are unchanged (base: only an ``empty`` pair kept its texts; the earlier report was lost)."""
    from ouroboros.review_seat_outcome import room_seat_words, unvoted_output, unvoted_shape

    actor, message = _blocker_actor()
    before = (actor.status, actor.raw_text, actor.signal)
    unvoted_output(actor, message)
    kept = actor.usage["paired_output"]
    assert kept["votes"] is False and kept["final"]["text"] == message["session_transcript"]
    assert kept["earlier"]["text"].startswith("The initial report found a separate defect")
    assert "compute_digest(payload)" not in json.dumps(kept), "the earlier report is masked whole"
    assert (actor.status, actor.raw_text, actor.signal) == before and actor.usage["verdict_method"] == "paired_final_blocker"
    read = triad_review.parse_seat_answer({**asdict(actor), "text": actor.raw_text}, ("change",))
    seat = {**asdict(actor), "outcome": {"answers": read.answers}}
    assert unvoted_shape(seat) == "", "the blocker stays the seat's one vote, never an unvoted pair"
    said = room_seat_words(seat)
    assert said.startswith("change FAIL (1 critical)") and said.endswith(
        "its final answer and earlier report (no vote) are in the retained source"), said


@pytest.mark.parametrize("change", [{"status": "error"}, {"status": "not_dispatched"},
                                    {"usage": {"verdict_method": "paired_final_blocker", "earlier_answer_read_pending": True}},
                                    {"usage": {"verdict_method": "session_schema"}}],
                         ids=["error", "unsent", "earlier-owed", "other-method"])
def test_no_pair_text_is_added_where_no_final_blocker_was_read(change):
    """#3813 finding 3 controls: a failed or unsent actor, a pair whose earlier answer is still owed and an ordinary
    verdict carry no pair; nothing is added to any vote."""
    from ouroboros.review_seat_outcome import unvoted_output

    actor, message = _blocker_actor(**change)
    unvoted_output(actor, message)
    assert "paired_output" not in actor.usage


_STOP_WORDS = {"partial": True, "votes": False, "text": "Partial: the stop's last words."}


def _legacy_seat(op="op-t1", **changes):
    """A seat an older response parser projected: a failed delegated run's engine code and diagnostic, no usage."""
    return {"surface": "multi_model_review", "slot_id": "t1", "operation_id": op, "status": "error",
            "failure_code": "run_failed", "raw_text": "The run failed", "error": "The run failed",
            "operation_state": "settled", "usage": {}, **changes}


def _receipt(op="op-t1", **changes):
    return {"surface": "multi_model_review", "slot_id": "t1", "operation_id": op, "operation_state": "settled",
            "status": "error", "failure_code": "run_failed",
            "usage": {"review_run_state": "failed", "partial_output": dict(_STOP_WORDS)}, **changes}


def _stop_lookup(monkeypatch, rows, receipt, *, unread=""):
    """The attempt's current roster ``rows`` and the receipt ``read_seat_outcome`` verifies, every read recorded."""
    from ouroboros import review_owner_custody, review_pause

    reads = []

    def read(_ledger, _attempt, row, *, wait=None, stop=None):
        reads.append(row)
        return (None if unread else receipt), unread

    monkeypatch.setattr(review_pause, "_left_rows", lambda _attempt: list(rows))
    monkeypatch.setattr(review_owner_custody, "read_seat_outcome", read)
    return reads


_ROW = ("multi_model_review", "t1", {"slot_id": "t1", "operation_id": "op-t1", "pending_invocation_id": "inv-1"})


def test_an_older_parsers_stop_takes_its_words_only_from_its_own_receipt_of_that_stop(monkeypatch, tmp_path):
    """#3813 finding 7: a failed row an older parser kept without usage takes the stop's masked words from its own
    receipt, read once under its own row, only when that receipt is the same operation's stop of the same failure;
    the seat's row, status and vote stay as they were (base: the row was taken for an ordinary error for good)."""
    from ouroboros.review_owner_custody import recover_stop_words
    from tests.launcher_network_guard import deny_real_network

    reads = _stop_lookup(monkeypatch, [_ROW], _receipt())
    seat = _legacy_seat()
    with deny_real_network() as net:
        [told] = recover_stop_words(tmp_path, object(), [seat])
    assert not net and told["usage"]["partial_output"] == _STOP_WORDS
    assert {**told, "usage": None} == {**seat, "usage": None} and seat["usage"] == {}
    assert reads == [{**_ROW[2], "surface": "multi_model_review"}]
    assert recover_stop_words(tmp_path, object(), [told]) == [told] and len(reads) == 1, "kept words are not reread"


@pytest.mark.parametrize("receipt", [
    _receipt(failure_code="run_timeout"),
    _receipt(usage={"partial_output": dict(_STOP_WORDS)}),
    _receipt(status="responded"),
    None,
], ids=["another-failure", "untyped-stop", "not-failed", "no-receipt"])
def test_an_ordinary_error_keeps_its_old_meaning_without_its_receipts_proven_stop(monkeypatch, tmp_path, receipt):
    """#3813 finding 7 controls: another failure, a receipt with words but no typed stop, an answered receipt or none
    leave the seat exactly as it was: no words, no gap, no vote."""
    from ouroboros.review_owner_custody import recover_stop_words

    _stop_lookup(monkeypatch, [_ROW], receipt)
    seat = _legacy_seat()
    assert recover_stop_words(tmp_path, object(), [seat]) == [seat]


@pytest.mark.parametrize("seat", [
    _legacy_seat(op="op-other"), _legacy_seat(failure_code=""), _legacy_seat(failure_code="provider_outcome_unknown"),
    _legacy_seat(operation_state="in_flight"), _legacy_seat(late_result_pending=True), _legacy_seat(status="responded"),
], ids=["wrong-operation", "no-code", "unknown-outcome", "in-flight", "late-pending", "answered"])
def test_a_seat_that_is_not_its_rows_settled_failure_is_never_looked_up(monkeypatch, tmp_path, seat):
    """#3813 finding 7: only the full ``(surface, slot, operation)`` of a settled failure with an engine code is read."""
    from ouroboros.review_owner_custody import recover_stop_words

    reads = _stop_lookup(monkeypatch, [_ROW], _receipt())
    assert recover_stop_words(tmp_path, object(), [seat]) == [seat] and reads == []


def test_an_older_parsers_stop_whose_receipt_does_not_read_now_keeps_the_duty_owed(monkeypatch, tmp_path):
    """#3813 findings 2 and 7: saved bytes that did not read now fail the pass (``OSError``): never absence."""
    from ouroboros.review_owner_custody import recover_stop_words

    _stop_lookup(monkeypatch, [_ROW], None, unread="OSError: The review call op-t1_error did not read now (disk I/O error)")
    with pytest.raises(OSError, match="does not read now"):
        recover_stop_words(tmp_path, object(), [_legacy_seat()])


def test_frozen_rows_add_a_validated_history_and_never_replace_the_current_roster(monkeypatch, tmp_path):
    """#3813 seam for an explicit continuation (P): ``frozen_rows`` adds exact historical rows, each matched by its full
    ``(surface, slot, operation)`` and read under its own START; a shared key reads the current roster's row; a frozen
    row of another operation is never read."""
    from ouroboros.review_owner_custody import recover_stop_words

    current = ("multi_model_review", "t1", {**_ROW[2], "pending_invocation_id": "current"})
    old = ("multi_model_review", "t1", _legacy_seat(op="op-old", pending_invocation_id="old", frozen_by="op-t1"))
    shadow = ("multi_model_review", "t1", _legacy_seat(pending_invocation_id="shadow", frozen_by="op-next"))
    present = {"surface": "multi_model_review", "slot_id": "t1", "operation_id": "op-t1", "status": "responded"}
    foreign = _legacy_seat(op="op-x")
    reads = _stop_lookup(monkeypatch, [current], _receipt(op="op-old"))
    kept, skipped, told = recover_stop_words(tmp_path, object(), [present, foreign], frozen_rows=[old])
    assert (kept, skipped) == (present, foreign)
    assert (told["operation_id"], told["frozen_by"], told["votes"]) == ("op-old", "op-t1", False)
    assert told["usage"]["partial_output"] == _STOP_WORDS
    assert [row["pending_invocation_id"] for row in reads] == ["old"]
    reads = _stop_lookup(monkeypatch, [current], _receipt())
    [kept] = recover_stop_words(tmp_path, object(), [_legacy_seat()], frozen_rows=[shadow])
    assert kept["usage"]["partial_output"] == _STOP_WORDS and "frozen_by" not in kept
    assert [row["pending_invocation_id"] for row in reads] == ["current"], "the current roster wins its own key"


def test_this_passs_verified_outcome_is_the_receipt_and_any_other_is_read(monkeypatch, tmp_path):
    """#3813 seam for the final collection (C): an outcome this same pass verified for exactly this seat is used as its
    receipt without reading prompt and body again; one for another slot, operation or a running seat is not."""
    from ouroboros.review_owner_custody import recover_stop_words

    reads = _stop_lookup(monkeypatch, [_ROW], _receipt())
    [told] = recover_stop_words(tmp_path, object(), [_legacy_seat()], collected={"op-t1": _receipt()})
    assert told["usage"]["partial_output"] == _STOP_WORDS and reads == []
    for other in (_receipt(slot_id="t2"), _receipt(operation_state="in_flight"), _receipt(op="op-x")):
        recover_stop_words(tmp_path, object(), [_legacy_seat()], collected={"op-t1": other})
    assert len(reads) == 3
