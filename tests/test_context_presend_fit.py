"""Known-window pressure reaches the real Main dispatch and its existing recovery."""
from dataclasses import replace
import json

import pytest

from ouroboros import loop, loop_model_call
from ouroboros.context_anchor import REFUSED_INPUTS_KEY
from tests.test_llm_claudexor import setup as gateway_fixture
from tests.test_model_wait import live_wait as wait_fixture
from tests.test_subscription_main_wait import main_call as main_fixture
from tests._usage_store_testing import dispatched_attempts

setup, live_wait, main_call = gateway_fixture, wait_fixture, main_fixture


def _large(ctx, *, known=True, stale=False, irreducible=False, repeats=48_000):
    """A start above the 200K window itself (``repeats`` 34,000: inside its reply reserve only)."""
    plan = ctx.context_fit_plan
    large = "Exact source text. " * repeats
    plan = replace(plan, window_tokens=200_000, status="confirmed" if known else "unprobeable", stale=stale,
                   max_projection=replace(plan.max_projection, system_content_json=json.dumps(large)))
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    ctx.messages[:] = plan.messages_for("max")
    if irreducible:
        ctx.messages[1]["content"] = large
    return large


def test_known_window_folds_before_first_provider_send(main_call, monkeypatch):
    from ouroboros import capability_evidence, context_anchor

    ctx, gateway, *_ = main_call
    large = _large(ctx)
    monkeypatch.setattr(context_anchor, "record_refused_input",
                        lambda *_a, **_kw: pytest.fail("predictions cannot teach provider refusals"))
    evidence = capability_evidence._load(ctx.drive_root).get("probes", {})
    answer, _, mode = loop._call_round_model(ctx)
    assert answer and mode == "low"
    assert len(gateway.creates) == 1
    assert large not in json.dumps(gateway.uploads[0][0])
    assert len(dispatched_attempts(ctx.drive_root)) == 1
    assert REFUSED_INPUTS_KEY not in ctx.accumulated_usage  # prediction is not a provider observation
    assert ctx.context_fit_plan.preferred_mode == "max"
    assert ctx.context_fit_plan.window_tokens == 200_000 and ctx.context_fit_plan.status == "confirmed"
    assert capability_evidence._load(ctx.drive_root).get("probes", {}) == evidence
    assert "_last_llm_error" not in ctx.accumulated_usage
    rows = [json.loads(line) for line in (ctx.drive_logs / "events.jsonl").read_text().splitlines()]
    [prediction] = [row for row in rows if row.get("checkpoint_kind") == "context_fit_refused"]
    assert prediction["cause"] == "known_window_prediction"
    assert prediction["response_reserve_tokens"] == 65_536  # the frame is the admitted line plus the reply reserve
    assert prediction["capacity_total_tokens"] - 65_536 == 200_000 - 8_192 < prediction["estimated_input_tokens"]
    assert prediction["predicted_free_tokens"] == (
        prediction["capacity_total_tokens"] - prediction["response_reserve_tokens"] - prediction["estimated_input_tokens"])
    assert prediction["physical_context"]["round_id"]
    assert prediction["candidate_context_sha256"] and "provider_message" not in prediction
    assert not any(row.get("type") in {"llm_api_error", "remote_context_overflow"} for row in rows)


def test_a_candidate_inside_the_reply_reserve_is_sent_whole(main_call):
    """The other direction (owner, 30 Sep 2026: nothing is removed on a guess; the host acts before a send only when
    the request does not fit under the most favourable reading): a stated 200K may bound the input alone, so a
    candidate that leaves less than the 65,536 reply reserve but stays under the admitted line goes out once, whole."""
    ctx, gateway, *_ = main_call
    large = _large(ctx, repeats=34_000)
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    size, line = fit.measurement.estimated_input_tokens, fit.measurement.capacity_total_tokens - fit.measurement.response_reserve_tokens
    assert not fit.predicted_capacity_miss and 200_000 - 65_536 < size < line == 191_808
    answer, _, mode = loop._call_round_model(ctx)
    assert answer and mode == "max" and len(gateway.creates) == 1
    assert large in json.dumps(gateway.uploads[0][0])
    assert not loop._context_overflow_retries(ctx.tools._ctx)
    rows = [json.loads(line) for line in (ctx.drive_logs / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not [row for row in rows if row.get("checkpoint_kind") == "context_fit_refused"]


@pytest.mark.parametrize("known,stale", [(False, False), (True, True)])
def test_unknown_or_stale_window_sends_the_first_full_request(main_call, known, stale):
    ctx, gateway, *_ = main_call
    large = _large(ctx, known=known, stale=stale)
    answer, _, mode = loop._call_round_model(ctx)
    assert answer and mode == "max" and len(gateway.creates) == 1
    assert large in json.dumps(gateway.uploads[0][0])
    assert not getattr(ctx.tools._ctx, "_context_overflow_retries", set())


def test_irreducible_prediction_exhausts_passes_without_a_paid_blind_round(main_call):
    ctx, gateway, *_ = main_call
    _large(ctx, irreducible=True)
    answer, cost, _ = loop._call_round_model(ctx)
    assert answer is None and cost == 0 and not gateway.creates
    assert ctx.accumulated_usage[loop_model_call.CONTEXT_REFUSAL_ROUND_KEY] == ctx.round_idx
    assert ctx.accumulated_usage["_last_llm_error_kind"] == "context_overflow"
    assert "pre-send" in ctx.accumulated_usage["_last_llm_error"]
    done = set(loop._context_overflow_retries(ctx.tools._ctx))
    assert len(done) == 2
    assert loop._call_round_model(ctx)[0] is None
    assert set(loop._context_overflow_retries(ctx.tools._ctx)) == done and not gateway.creates
    assert not dispatched_attempts(ctx.drive_root)
    assert REFUSED_INPUTS_KEY not in ctx.accumulated_usage


def test_a_claimed_change_still_needs_the_existing_strict_shrink_check(main_call, monkeypatch):
    ctx, gateway, *_ = main_call
    _large(ctx)
    monkeypatch.setattr(loop_model_call, "_apply_refusal_pass", lambda *a, **_kw: True)
    assert loop._call_round_model(ctx)[0] is None
    assert not gateway.creates
    skipped = [event.get("data", {}) for event in list(ctx.event_queue.queue)]
    assert len([row for row in skipped if row.get("reason") == "context_candidate_not_strictly_smaller"]) == 2


def test_positive_result_room_sends_without_recovery(main_call):
    ctx, gateway, *_ = main_call
    assert loop._call_round_model(ctx)[0]
    assert len(gateway.creates) == 1
    assert not loop._context_overflow_retries(ctx.tools._ctx)


@pytest.mark.parametrize("known,caption_repeats", [(True, 600), (True, 5), (False, 600)])
def test_caption_admission_measures_the_final_candidate(main_call, monkeypatch, known, caption_repeats):
    from ouroboros import vision_routing
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload

    ctx, gateway, *_ = main_call
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "caption")
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *a, **kw: "fixture/vision")
    caption = "The diagram shows a labelled connection. " * caption_repeats
    monkeypatch.setattr(ctx.llm, "vision_query",
                        lambda *a, **kw: (caption, {"prompt_tokens": 2, "completion_tokens": 6000, "cost": 0.01}))
    ctx.messages[-1]["content"] = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]
    before = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    capacity = before.estimated_input_tokens + 8_192 + 1000  # the pre-caption candidate sits 1,000 under the send ceiling
    plan = replace(ctx.context_fit_plan, window_tokens=capacity, status="confirmed" if known else "unprobeable")
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    # Dispatch appends its facts once; admission must use the already prepared request's estimate.
    monkeypatch.setattr(loop, "_measure_round_main_fit", lambda *a, **kw: fit)
    answer, _ = loop._dispatch_round_model(ctx, fit, attempt_cap=1)
    if known and caption_repeats == 600:
        assert answer is None and not gateway.creates
        refused = ctx.accumulated_usage[loop_model_call.REFUSED_CANDIDATE_KEY]
        assert refused["predicted_free_tokens"] < -3000
    else:
        assert answer and len(gateway.creates) == 1
        sent = gateway.uploads[0][0]
        assert caption.strip() in str(sent)
        if known:
            assert bounded_prompt_tokens_for_payload(sent, 0) + 8_192 < capacity
    assert REFUSED_INPUTS_KEY not in ctx.accumulated_usage


def _counted_provider(gateway, monkeypatch, admitted):
    """The fixture provider counts the bytes it received with the fit estimator (density 1.0); ``admitted``
    collects each final candidate's own estimator count as the real admission measured it."""
    from ouroboros import llm_attempt
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload

    read, admission = gateway.get_model_result, llm_attempt.main_context_fit_refusal

    def counted(operation_id, *, expected_ref, timeout_sec=None, raw_bytes=False):
        value = read(operation_id, expected_ref=expected_ref, timeout_sec=timeout_sec)
        value["usage"] = {"input_tokens": bounded_prompt_tokens_for_payload(gateway.uploads[-1][0], 0), "output_tokens": 7,
                          "cached_input_tokens": 0, "cache_write_tokens": None, "reasoning_tokens": 3}
        return json.dumps(value, ensure_ascii=False).encode() if raw_bytes else value

    def measured(request):
        admitted.append(request.prompt_tokens_bounded_estimate)
        return admission(request)

    monkeypatch.setattr(gateway, "get_model_result", counted)
    monkeypatch.setattr(llm_attempt, "main_context_fit_refusal", measured)


@pytest.mark.parametrize("store_unavailable", [False, True], ids=["settled", "both-writes-fail"])
def test_main_keeps_the_accepted_floor_without_learning_from_the_planned_tokenizer(main_call, monkeypatch,
                                                                                  store_unavailable):
    from functools import partial

    from ouroboros import capability_evidence as ce, usage_accounting as ua
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.context_window import observed_plan
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target
    from tests._native_model_testing import MODEL
    from tests._usage_store_testing import ledger_rows

    ctx, gateway, *_ = main_call
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: ctx.drive_root)
    tokenizer = target_scope(resolve_target(MODEL))
    assert tokenizer
    plan = replace(ctx.context_fit_plan, window_tokens=200_000, density_scope=tokenizer)
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    ctx.messages.append({"role": "user", "content": "word " * 12_000})
    admitted, writes = [], []
    _counted_provider(gateway, monkeypatch, admitted)

    def refuse(operation, *_args, **_kwargs):
        writes.append(operation)
        raise RuntimeError("fixture: usage store unavailable after reply")

    if store_unavailable:
        for operation in ("settle_attempt", "mark_unresolved"):
            monkeypatch.setattr(ua, operation, partial(refuse, operation))

    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    answer, _ = loop._dispatch_round_model(ctx, fit, attempt_cap=1)
    assert answer["content"] == gateway.results[0]["message"]["content"] and len(gateway.creates) == 1
    [row], [estimate] = ledger_rows(ctx.drive_root), admitted
    capture = ua.last_physical_attempt_capture()
    count = bounded_prompt_tokens_for_payload(gateway.uploads[0][0], 0)
    assert ce._density_of(4 * estimate, count) > 0  # the failed branch could have taught a witness
    assert capture.attempt_id == row["attempt_id"]
    assert capture.state == row["state"] == ("dispatched" if store_unavailable else "settled")
    assert writes == (["settle_attempt", "mark_unresolved"] if store_unavailable else [])
    plan = observed_plan(ctx.context_fit_plan, ctx.accumulated_usage, capture)
    anchor, floor = main_input_anchor(ctx.accumulated_usage, plan)
    assert floor == count  # dropping the answer's candidate because its bill is still open is wrong too
    _, basis = ce.resolve_main_token_density(ctx.drive_root, plan.route_fp, plan.model, estimate_tokens=estimate,
                                             view_kind=plan.view_kind, tokenizer=tokenizer)
    if store_unavailable:
        assert anchor is None and basis == "cold_estimate" and not capture.density_scope
    else:
        assert anchor.input_tokens == count and basis == "fresh_route_usage" and capture.density_scope == tokenizer


@pytest.mark.parametrize("captioned", [False, True])
def test_an_answer_teaches_the_density_of_the_bytes_it_was_sent(main_call, monkeypatch, captioned):
    """Two rounds on one 200K window (3 Nov 2026 witness): the anchor learned on the pre-caption estimate
    (density 1.285) and refused a second final candidate that fits beside the whole 65,536 reserve. The
    plain-text control has no preparation change and is sent either way."""
    from ouroboros import vision_routing
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.context_window import observed_plan
    from tests.test_llm_claudexor import ROUTE, result

    ctx, gateway, *_ = main_call
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "caption")
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *a, **kw: "fixture/vision")
    caption = "caption " * 15_000
    monkeypatch.setattr(ctx.llm, "vision_query",
                        lambda *a, **kw: (caption, {"prompt_tokens": 2, "completion_tokens": 30_000, "cost": 0.0}))
    plan = observed_plan(replace(ctx.context_fit_plan, window_tokens=200_000), {"_model_route": ROUTE})
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan  # the account the answers name
    image = [{"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]
    ctx.messages[:] = [*plan.messages_for("max"), {"role": "user", "content": "base" * 100_000},
                       {"role": "user", "content": image if captioned else caption}]
    admitted = []
    _counted_provider(gateway, monkeypatch, admitted)
    first, _ = loop._dispatch_round_model(ctx, loop._measure_round_main_fit(ctx, automatic_pass_used=False), attempt_cap=1)
    assert first and len(gateway.creates) == 1
    anchor, _floor = main_input_anchor(ctx.accumulated_usage, ctx.context_fit_plan)
    assert anchor.density == pytest.approx(1.0, abs=1e-3)  # the provider's own density, caption included
    ctx.round_idx = 2
    gateway.results.append(result())
    gateway.dispatch.append("response_received")
    second, _ = loop._dispatch_round_model(ctx, loop._measure_round_main_fit(ctx, automatic_pass_used=False), attempt_cap=1)
    assert len(admitted) == 2 and admitted[1] + 65_536 <= 200_000  # the second final candidate itself fits
    assert second and len(gateway.creates) == 2
    assert loop_model_call.REFUSED_CANDIDATE_KEY not in ctx.accumulated_usage
    # The round's own estimate (facts line, result delivery) carries the provider's count: no caption-sized room.
    assert abs(ctx.accumulated_usage["_context_prompt_estimate"] - admitted[1]) < 100


@pytest.mark.parametrize("large,known", [(True, True), (False, True), (True, False)])
def test_physical_fit_survives_transient_retry_and_account_reprepare(main_call, monkeypatch, large, known):
    from ouroboros import context, loop_llm_call
    from tests.test_llm_claudexor import result
    from tests.test_subscription_main_wait import ROUTE_B, _failed

    ctx, gateway, *_ = main_call
    ctx.messages.append({"role": "user", "content": "Read this exact evidence. " * (40000 if large else 100)})
    route = context._context_fit_route
    if not known:
        def unknown(*a, **kw):
            target, evidence = route(*a, **kw)
            evidence.status, evidence.window_tokens = "unprobeable", 0
            return target, evidence
        monkeypatch.setattr(context, "_context_fit_route", unknown)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *a, **kw: True)
    gateway.results = [result(outcome="failed", problem={
        "code": "provider_failed", "message": "fixture transient", "retryable": True,
        "context": {"httpStatus": 429, "vendorCode": "rate_limit_exceeded"}}),
        _failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "not_started", "response_received"]
    answer, _, _ = loop._call_round_model(ctx)
    if large and known:
        assert answer is None and len(gateway.creates) == 2  # the repaired oversized send never leaves
        assert loop._context_overflow_retries(ctx.tools._ctx)
    else:
        assert answer and len(gateway.creates) == 3
        assert not loop._context_overflow_retries(ctx.tools._ctx)
    assert REFUSED_INPUTS_KEY not in ctx.accumulated_usage


@pytest.mark.parametrize("receipt", ["answered", "absent", "foreign"])
def test_the_anchor_binds_the_answered_attempt_across_retry_and_reprepare(main_call, monkeypatch, receipt):
    """A transient retry and an account reprepare each admit their own final candidate; the answer's ledger
    receipt names the one the provider counted. A receipt naming no admitted candidate leaves the size unknown."""
    from ouroboros import loop_llm_call
    from ouroboros.context_anchor import main_input_anchor
    from ouroboros.context_fit import bounded_prompt_tokens_for_payload
    from ouroboros.context_window import observed_plan
    from tests.test_llm_claudexor import result
    from tests.test_subscription_main_wait import ROUTE_B, _failed

    ctx, gateway, *_ = main_call
    ctx.messages.append({"role": "user", "content": "Read this exact evidence. " * 100})
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *a, **kw: True)
    gateway.results = [result(outcome="failed", problem={
        "code": "provider_failed", "message": "fixture transient", "retryable": True,
        "context": {"httpStatus": 429, "vendorCode": "rate_limit_exceeded"}}),
        _failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "not_started", "response_received"]
    admitted = []
    _counted_provider(gateway, monkeypatch, admitted)
    if receipt != "answered":
        real = loop.last_physical_attempt_capture
        monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: None if receipt == "absent" else replace(
            real(), candidate_raw_sha256="a" * 64))
    answer, _, _ = loop._call_round_model(ctx)
    assert answer and len(gateway.creates) == 3 and len(admitted) == 3
    anchor, floor = main_input_anchor(ctx.accumulated_usage, observed_plan(ctx.context_fit_plan, ctx.accumulated_usage))
    if receipt == "answered":  # the account-B answer's own bytes, never the earlier attempts' or the plan's estimate
        assert anchor.input_tokens == floor == bounded_prompt_tokens_for_payload(gateway.uploads[-1][0], 0)
        assert anchor.estimate_tokens == admitted[-1] != ctx.accumulated_usage["_context_raw_input_tokens"]
    else:
        assert (anchor, floor) == (None, None)


@pytest.mark.parametrize("predecessor", ["none", "memo", "persisted"])
def test_new_size_density_witness_reaches_real_admission(main_call, monkeypatch, predecessor):
    from ouroboros import capability_evidence as ce
    from ouroboros.density_identity import target_scope
    from ouroboros.llm_routing import resolve_target
    from tests.test_llm_claudexor import MODEL

    ctx, gateway, *_ = main_call
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    plan = replace(ctx.context_fit_plan, window_tokens=800_000, density_scope=target_scope(resolve_target(MODEL)))
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    ctx.messages[:] = plan.messages_for("max")
    ctx.messages[1]["content"] = "word " * 720_000
    root, model = ce.canonical_evidence_root(), ce._normalized_density_model(MODEL)

    def record(raw):
        ce.record_token_density(root, model, prompt_chars=raw * 4, prompt_tokens=int(raw * 0.8),
                                route_fp=plan.route_fp, basis=ce.MAIN_DENSITY_BASIS, tokenizer=plan.density_scope,
                                view_kind=plan.view_kind)

    if predecessor != "none":
        record(97_000)
    if predecessor == "persisted":
        ce._DENSITY_MEMO.clear()
    record(600_000)
    record(600_000)  # an unchanged comparable sample still throttles
    pairs = ce._load(root)["token_density"][plan.density_scope]["pairs"]
    assert len(pairs) == (1 if predecessor == "none" else 2) <= ce._TOKEN_DENSITY_MAX_PAIRS
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    assert fit.measurement_density == 0.8 and 900_000 <= fit.raw_input_tokens < 910_000
    answer, _, _ = loop._call_round_model(ctx)
    assert answer and len(gateway.creates) == 1


@pytest.mark.parametrize("predicted", [True, False])
def test_size_terminal_distinguishes_prediction_from_provider_failure(main_call, predicted):
    from ouroboros.outcomes import derive_loop_outcome
    from tests.test_llm_claudexor import result
    from tests.test_provider_unknown_terminal_text import _ctx

    ctx, gateway, *_ = main_call
    if predicted:
        _large(ctx, irreducible=True)
    else:  # the provider refuses a sent request by size, stating no number (Claudexor passes no sentence on)
        gateway.results = [result(outcome="failed", problem={"code": "provider_failed", "message": "Controlled refusal",
            "context": {"httpStatus": 400, "vendorCode": "context_length_exceeded", "parameter": "input"}})] * 4
        gateway.dispatch = ["response_received"] * 4
    assert loop._call_round_model(ctx)[0] is None and bool(gateway.creates) is not predicted
    usage = ctx.accumulated_usage  # the round's own refusal, measured by the same round (round 1, as ``_ctx``'s)
    text, usage, trace = loop._handle_provider_unavailable(_ctx(ctx.drive_root, usage), error_kind="context_overflow")
    expected = "context_overflow" if predicted else "llm_api_error"
    assert usage["reason_code"] == expected and usage["_last_llm_error_kind"] == "context_overflow"
    assert "Context-size recovery" in text and "context exceeded" not in text
    assert ("smallest refused request" in text) is (not predicted)
    basis = "host prediction before sending, no provider response" if predicted else "from the bytes it sent"
    assert f"tokens ({basis}) on {ctx.active_model}; assumed window " in text
    outcome = derive_loop_outcome(text, usage, trace)
    assert outcome["failure"]["kind"] == ("runtime" if predicted else "provider")
    assert outcome["failure"]["error_kind"] == "context_overflow"


@pytest.mark.parametrize("cause,goes", [("known_window_prediction", True), ("exact_local_count", False)])
def test_the_one_send_past_an_estimate_never_passes_an_exact_count(main_call, monkeypatch, cause, goes):
    """The last step of a round full of reads I chose sends past this host's own estimate once
    (``window_learning.past_estimate``). A server's exact count of the very request is no estimate: it stays a refusal
    before a byte is sent, as without that step or on another route than the asked one, where an estimate is one too."""
    import contextlib
    from types import SimpleNamespace

    from ouroboros import llm_attempt
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

    ctx, *_ = main_call
    monkeypatch.setattr(llm_attempt, "main_context_fit_refusal", lambda _request: {"cause": cause})
    request = SimpleNamespace(candidate_raw_sha256="", prompt_tokens_bounded_estimate=1, physical_context=SimpleNamespace(route_fp="asked"))
    for ctx.past_estimate, admitted in (("asked", goes), ("another", False), (None, False)):
        with contextlib.suppress(PhysicalAttemptPreconditionFailed), loop_model_call._presend_context_fit(ctx) as admit:
            assert admit(request) is admitted


def test_strict_candidate_check_still_expires_after_first_transport_attempt(main_call, monkeypatch):
    from ouroboros import loop_llm_call
    from tests.test_llm_claudexor import result
    from tests.test_subscription_main_wait import ROUTE_B, _failed

    ctx, gateway, *_ = main_call
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *a, **kw: True)
    gateway.results = [result(outcome="failed", problem={
        "code": "provider_failed", "message": "fixture transient", "retryable": True,
        "context": {"httpStatus": 429, "vendorCode": "rate_limit_exceeded"}}),
        _failed("invalid_continuation", ROUTE_B), result(route=ROUTE_B)]
    gateway.dispatch = ["not_started", "not_started", "response_received"]
    strict_calls = []

    def strict(request):
        strict_calls.append(request)
        return len(strict_calls) == 1

    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    answer, _ = loop._dispatch_round_model(ctx, fit, attempt_cap=None, candidate_predicate=strict)
    assert answer and len(gateway.creates) == 3 and len(strict_calls) == 1
