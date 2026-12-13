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
    monkeypatch.setattr(triad_review, "extract_json_array", no_parse)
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
