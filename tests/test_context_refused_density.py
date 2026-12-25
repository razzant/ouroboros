"""A size refusal's own density measures that refusal's recovery, once, through the round measurement (#2232).

A host at cold density 1.0 sized a stated 15k excess while its floor believed the window still had
56k of room, so no rung that only physical pressure moves could answer and recovery ended at turn 0.
The provider's stated input of the refused attempt over the estimate of the bytes that same attempt
submitted measures that request. While its passes, and a renewal after them, size that refusal, the round
measurement counts at that density (floor, books, address sizing, renewal); the retry it produces is
measured as an ordinary request, and nothing keeps the density beyond that refusal.
"""
from __future__ import annotations

import hashlib
from ouroboros.memory_view_job import canonical_view
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import capability_evidence as ce
from ouroboros import context_fit, loop, loop_round_limits
from ouroboros import loop_model_call as lmc
from ouroboros import usage_accounting as ua
from ouroboros.context_anchor import measured_units, refused_request_density
from ouroboros.context_budget import REQUIRED_BOOK_UNFIT_KEY
from ouroboros.context_measurement import required_book_addition
from ouroboros.llm_attempt import _attempt_request
from ouroboros.loop_transport import provider_terminal_fallback_text, stamp_owner_provider_message
from ouroboros.physical_attempt_context import PhysicalAttemptContext
from tests._context_fit_fixtures import _round
from tests.test_context_fit_integration import _plan
from tests.test_context_local_density import (
    _count_planned_edge_start,
    _cyrillic_dense,
    _exact,
    _first_turn,
    _instance,
    _later_words,
    _one_pointer_went,
    _recovery_order,
)
from tests.test_context_local_density import routes as routes  # noqa: F401 - fixture

LIMIT, REPLY, DENSITY = 240_000, 65_536, 1.31


@pytest.fixture(autouse=True)
def _own_evidence_store(tmp_path, monkeypatch):
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)  # stated limits stay in this test's store
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})


def _stated(input_tokens, reply=REPLY, limit=LIMIT):
    return (f"Requested token count exceeds the model's maximum context length of {limit} tokens. You requested a "
            f"total of {input_tokens + reply} tokens: {input_tokens} tokens from the input messages and {reply} "
            "tokens for the completion.")


def _sent(route="route-a", estimate=145_078, **extra):
    context = SimpleNamespace(route_fp=route)
    return SimpleNamespace(prompt_tokens_bounded_estimate=estimate, physical_context=context, **extra)


def _measurement(route="route-a", density=1.0):
    return SimpleNamespace(route_fp=route, measurement_density=density, estimated_input_tokens=145_078,
                           anchor_input_tokens=None, accepted_input_tokens=None, capacity_total_tokens=LIMIT,
                           window_reading_tokens=None, reply_allowance_tokens=REPLY, capacity_deficit_tokens=0)


def _real_plan(*, preferred="low", window=LIMIT, book_chars=0):
    """The integration plan with a real captured core; ``book_chars`` makes this task directly require a handbook,
    which every mode's view carries as the same addition (no body binding preloads it)."""
    plan = _plan(preferred=preferred, window=window)
    core = context_fit.ContextCore("", "", "", "x" * book_chars, "", "", plan.user_content_json,
                                   development_required=bool(book_chars))
    return replace(plan, core=core, density_scope="tokenizer-v1:endpoint:synthetic")


def _refused_capture(estimate, *, route="route-a"):
    context = PhysicalAttemptContext(profile="owner_low", rendered_mode="low", measurement_basis="cold_estimate",
                                     route_fp=route, round_id="e:round:1", target_total_tokens=None,
                                     capacity_total_tokens=LIMIT, context_target_miss=False, automatic_pass_used=False)
    return ua.PhysicalAttemptCapture(attempt_id="refused", model="openai/test-model", provider="openai",
                                     state="unresolved", candidate_measurement_kind="canonical_json_v1",
                                     max_completion_tokens=REPLY, candidate_raw_sha256="old",
                                     candidate_raw_size_bytes=1_100, candidate_context_sha256="old-context",
                                     candidate_context_size_bytes=1_000, physical_context=context,
                                     prompt_tokens_bounded_estimate=estimate)


def _ctx(message):
    return SimpleNamespace(accumulated_usage={"_last_llm_provider_message": message}, active_context_mode="low",
                           context_fit_plan=SimpleNamespace(provider="claudexor", model="codex=gpt-6-astra"))


def test_only_a_stated_input_of_the_same_attempt_measures_its_density():
    usage, fit = {"_last_llm_provider_message": _stated(190_053)}, _measurement()
    assert refused_request_density(usage, _sent(), fit) == 190_053 / 145_078
    total_only = {"_last_llm_provider_message":
                  f"maximum context length is {LIMIT} tokens. You requested a total of 255589 tokens."}
    for words, refused, measured in (
            (total_only, _sent(), fit),  # a bare total holds a reply: no input of this request
            ({"_last_llm_provider_message": "context_length_exceeded"}, _sent(), fit),  # unnumbered
            ({}, _sent(), fit),  # a Claudexor refusal states no host-parsed numbers
            (usage, _sent(estimate=0), fit),  # an exact local count outranks the estimate, or none was submitted
            (usage, SimpleNamespace(predicted_free_tokens=-15_589, predicted_slack_tokens=30_000), fit),  # pre-send
            (usage, _sent(route="route-b"), fit),  # refused on another account's route, then rebound
            (usage, _sent(), _measurement(route="route-b"))):  # the round now measures another route
        assert refused_request_density(words, refused, measured) is None
    assert measured_units(None, object(), 45_589, 30_000, None) == (45_589, 30_000, None)  # no density: untouched


def test_the_client_capture_pairs_the_refusal_with_the_estimate_it_submitted(tmp_path, monkeypatch):
    """client → capture → refusal → the floor's reprojection: the provider's excess arrives once, in its units."""
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    (tmp_path / "data" / "state").mkdir(parents=True)
    ua._reset_task_cache_splits()
    context = PhysicalAttemptContext(profile="owner_low", rendered_mode="low", measurement_basis="cold_estimate",
                                     route_fp="route-a", round_id="e:round:1", target_total_tokens=None,
                                     capacity_total_tokens=LIMIT, context_target_miss=False,
                                     automatic_pass_used=False, measurement_density=1.0)
    body = {"model": "acme/flint-240k", "max_tokens": REPLY, "tools": [],
            "messages": [{"role": "system", "content": "core " * 116_000}, {"role": "user", "content": "go " * 900}]}
    with ua.bind_physical_attempt_context(context):
        request = replace(_attempt_request({"provider": "openrouter", "model": "acme/flint-240k"}, body),
                          drive_root=tmp_path / "data", task_id="t", root_task_id="t", reservation_usd=1.0)
    estimate = request.prompt_tokens_bounded_estimate
    stated = math.ceil(estimate * DENSITY)

    def wire():
        raise httpx.HTTPStatusError("context_length_exceeded", request=httpx.Request("POST", "https://fixture.invalid"),
            response=httpx.Response(400, json={"error": {"code": "context_length_exceeded",
                                                         "message": _stated(stated)}}))

    with pytest.raises(httpx.HTTPStatusError) as refusal:
        ua.execute_physical_attempt(request, wire)
    capture = refusal.value.physical_attempt_capture
    assert capture.prompt_tokens_bounded_estimate == estimate and capture.physical_context.route_fp == "route-a"
    with pytest.raises(httpx.HTTPStatusError) as local:  # the same bytes counted exactly by a local serving instance
        ua.execute_physical_attempt(replace(request, prompt_tokens_exact=estimate), wire)
    assert local.value.physical_attempt_capture.prompt_tokens_bounded_estimate == 0  # the exact count outranks it
    ctx = _ctx("")
    stamp_owner_provider_message(ctx.accumulated_usage, refusal.value)  # the loop's own stamp of this failure
    target, slack = lmc._refusal_target(ctx, SimpleNamespace(measurement=_measurement()), capture)
    excess = stated + REPLY - LIMIT
    assert excess > 0 and (target, slack) == (excess + LIMIT // 8, LIMIT // 8)  # the provider's own units
    assert ctx.refused_density == stated / estimate
    plan = _real_plan()
    at_refusal = context_fit.measure_main_fit(plan, plan.messages_for("low"), [], profile="owner_low",
                                             rendered_mode="low", round_id="r", refused_density=ctx.refused_density)
    seen = []
    monkeypatch.setattr(context_fit.ContextFitPlan, "reproject_for_route", lambda self, **kw: seen.append(kw) or self)
    floor_ctx = SimpleNamespace(context_fit_plan=plan, active_context_mode="low", messages=plan.messages_for("low"),
                                tool_schemas=[], tools=SimpleNamespace(_ctx=SimpleNamespace()), accumulated_usage={})
    assert not loop_round_limits._coarsen_memory_view(floor_ctx, at_refusal, saving=max(1, target - slack))
    assert (seen[0]["ratio"], seen[0]["refused_tokens"]) == (stated / estimate, excess)  # no second conversion
    assert seen[0]["unsent_start"] is True  # this fixture has neither an answered prefix nor a cold return
    # A pre-send prediction of the next candidate is no provider count: it resets the density.
    lmc._refusal_target(ctx, SimpleNamespace(measurement=_measurement()),
                        SimpleNamespace(predicted_free_tokens=-100, predicted_slack_tokens=30_000))
    assert ctx.refused_density is None


def test_the_round_measurement_counts_at_the_refusal_density_only_while_set(tmp_path):
    plan = _real_plan()
    ctx = _round(tmp_path, plan, words=40_000)
    ordinary = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    assert (ordinary.measurement_density, ordinary.measurement_basis) == (1.0, "cold_estimate")
    ctx.refused_density = DENSITY
    refused = loop._measure_round_main_fit(ctx, automatic_pass_used=True).measurement
    assert (refused.measurement_density, refused.measurement_basis) == (DENSITY, "refused_input")
    assert refused.estimated_input_tokens == math.ceil(ordinary.raw_input_tokens * DENSITY)
    assert ctx.accumulated_usage["_context_measurement_density"] == DENSITY  # what a renewal after the passes reads
    estimator = replace(plan, window_basis="estimator")  # a window declared in estimator units keeps them
    assert context_fit.measure_main_fit(estimator, ctx.messages, [], profile="owner_low", rendered_mode="low",
                                        round_id="r", refused_density=DENSITY).measurement.measurement_density == 1.0


@pytest.mark.parametrize("density", [None, DENSITY])
def test_books_to_maps_reprojects_at_the_refusal_density(tmp_path, monkeypatch, density):
    ctx = _round(tmp_path, _real_plan(preferred="max"), mode="max", words=40_000)
    ctx.refused_density = density
    seen = []
    monkeypatch.setattr(context_fit.ContextFitPlan, "reproject_for_route", lambda self, **kw: seen.append(kw) or self)
    lmc._reproject_actual_overflow_low(ctx)
    assert [(kw["ratio"], kw["select_mode"]) for kw in seen] == [(density or 1.0, "low")]
    assert seen[0]["measured_input_tokens"] is None  # no accepted preparation offset on this measurement


@pytest.mark.parametrize(("image_mode", "mode"), [("off", "low"), ("caption", "max")])
def test_recovery_prices_the_prepared_input_not_the_canonical_image_proxy(tmp_path, monkeypatch, mode, image_mode):
    """Real image preparation, then 500 tokens of excess: both recovery consumers keep Low.

    A ratio-only recovery after Off preparation saw a phantom 21,870-token excess and
    changed Low to Nano. Caption expansion has the opposite sign; both belong in the floor.
    The provider count is controlled, not a new model call or tokenizer qualification.
    """
    from ouroboros import vision_routing
    from ouroboros.context_anchor import InputAnchor
    from tests import _memory_view_synthetic as syn

    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: image_mode)
    monkeypatch.setattr(vision_routing, "resolve_vision_caption_model", lambda *_a, **_kw: "fixture/vision")
    client = SimpleNamespace(vision_query=lambda *_a, **_kw: ("caption " * 7500, {}))
    room = syn.room(notes=1)
    room["notes"][0]["text"] = "Held note. " + "n" * 8000
    core = context_fit.ContextCore("Core", "BIBLE", "", "", "Identity", "Facts", '"Assignment"',
        memory_view=canonical_view(syn.snapshot(room_facts=room, story=[], conversations=[])))
    if mode == "max":  # the books rung gives only a Body Map's step to its parts: a real Map, its parts and a reader
        from tests._reference_book_fixtures import booked

        core = booked(replace(core, section_root=str(tmp_path / "sections"), section_task_id="recovery"), tmp_path)
    plan = context_fit.build_context_fit_plan(None, core, {"id": "recovery", "_is_direct_chat": True},
        preferred_mode=mode, tool_schemas=[], route_resolver=lambda *_a, **_kw: (
            {"provider": "fixture", "model": "fixture"},
            SimpleNamespace(route_fp="", status="confirmed", stale=False, window_tokens=1_000_000)))
    routing = vision_routing.VisionRoutingContext(model="openai::fixture", llm=client, accumulated_usage={}, drive_root=tmp_path)
    prior = [*plan.messages_for(mode), {"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}
        for _ in range(20 if image_mode == "off" else 1)]}]
    growth = {"role": "user", "content": "x" * 4000}
    def estimate(rows):
        return context_fit.estimate_context_prompt_tokens(rows, [])

    def prepare(rows):
        return vision_routing.prepare_messages_for_send(rows, routing=routing)
    window = 131_072 if image_mode == "off" else 262_144
    floor = 8_192  # a stated total no refusal has confirmed admits a request under way up to this short of it
    prior[1]["content"] += "p" * (4 * (window - floor + 500 - estimate(prepare([*prior, growth]))))
    raw, prepared = estimate(prior), estimate(prepare(prior))
    anchor = InputAnchor(input_tokens=prepared, estimate_tokens=prepared, transcript_tokens=raw, round=1)
    assert (prepared < raw) is (image_mode == "off")
    plan = replace(plan, window_tokens=window, window_record=None)
    ctx = _round(tmp_path, plan, mode=mode)
    ctx.messages[:] = [*prior, growth]

    def measure(c, **_kw):
        return context_fit.measure_main_fit(c.context_fit_plan, c.messages, [], profile="owner_" + c.active_context_mode,
            rendered_mode=c.active_context_mode, round_id="recovery:2", anchor=anchor)

    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)
    fit = measure(ctx)
    deficit = fit.measurement.capacity_deficit_tokens
    assert estimate(prepare(ctx.messages)) + floor - window == 500  # actual prepared bytes
    assert 499 <= deficit <= 501  # carrying rounded prior counts may differ by one estimator token, either way
    if mode == "low":
        slack = context_fit.reclaim_low_water_margin(None, window)
        lmc._apply_refusal_step(ctx, "floor", fit, target=deficit + slack, slack=slack)
    else:
        lmc._reproject_actual_overflow_low(ctx)
    assert ctx.active_context_mode == "low" and ctx.context_fit_plan.window_tokens == window
    assert measure(ctx).measurement.response_reserve_tokens == REPLY
    assert not measure(ctx).predicted_capacity_miss


@pytest.mark.parametrize("basis", ["provider", "estimator", "refused"])
def test_recovery_offset_uses_the_effective_measurement_basis(basis):
    from ouroboros.context_anchor import InputAnchor

    plan = replace(_real_plan(), window_basis="estimator" if basis == "estimator" else "")
    anchor = InputAnchor(input_tokens=120_000, estimate_tokens=100_000, transcript_tokens=80_000, round=1)
    fit = context_fit.measure_main_fit(plan, plan.messages_for("low"), [], profile="owner_low", rendered_mode="low",
        round_id="basis", anchor=anchor, refused_density=1.5 if basis == "refused" else None).measurement
    if basis == "provider":
        assert fit.reprojection_anchor is anchor and fit.reprojection_input_tokens == anchor.view_terms(fit.raw_input_tokens)[1]
    else:
        assert fit.reprojection_anchor is None and fit.reprojection_input_tokens is None
        assert fit.measurement_density == (1.0 if basis == "estimator" else 1.5)


@pytest.mark.parametrize("density", [None, DENSITY])
def test_address_sizing_measures_candidates_at_the_refusal_density(tmp_path, monkeypatch, density):
    from ouroboros import context_source_view

    ctx = _round(tmp_path, _real_plan(), words=40_000)
    ctx.refused_density = density
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=True)
    seen = {}

    def view(messages, request, *, measure_candidate, usable_input, **_kw):
        seen.update(density=request.measurement_density, usable=usable_input, candidate=measure_candidate(messages))
        return messages, SimpleNamespace(status="no_eligible", reclaimed_tokens=0, checkpoint_ref=None,
                                         selected_unit_ids=())

    monkeypatch.setattr(context_source_view, "emergency_address_view", view)
    loop_round_limits._run_emergency_address_pass(ctx, fit, rung="unseen_bodies", goal_tokens=10_000)
    # The line this round's request is admitted at (a stated total less the reply floor), in provider tokens.
    assert seen["density"] == (density or 1.0) and seen["usable"] == LIMIT - 8_192
    assert seen["candidate"] == math.ceil(fit.measurement.raw_input_tokens * (density or 1.0))


@pytest.mark.parametrize("window,density,book_blamed", [
    (180_536, None, True),  # cold: the ordinary view seems to fit, so the handbook is blamed for the excess
    (180_536, DENSITY, False),  # at the refused request's density the ordinary view itself does not fit
    (200_536, DENSITY, True),  # where it does fit at that density, the excess is the handbook's alone: typed
])
def test_a_renewal_after_the_passes_sizes_at_the_refusal_density(tmp_path, monkeypatch, window, density, book_blamed):
    from ouroboros.context_budget import REQUIRED_BOOK_UNFIT_KEY
    from ouroboros.context_renewal import renew_after_refusal

    ctx = _round(tmp_path, _real_plan(window=window, book_chars=80_000), words=96_000)
    raw = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement.raw_input_tokens
    ctx.accumulated_usage["_last_llm_provider_message"] = _stated(math.ceil(raw * DENSITY), limit=window)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda *_a, **_kw: False)  # passes that cannot change anything
    capture = _refused_capture(raw if density else 0)
    assert lmc._recover_context_overflow(ctx, capture, 0.0)[0] is None
    ctx.accumulated_usage[lmc.CONTEXT_REFUSAL_ROUND_KEY] = ctx.round_idx
    limit_ctx = SimpleNamespace(accumulated_usage=ctx.accumulated_usage, round_idx=1, messages=ctx.messages,
                                drive_root=tmp_path, drive_logs=tmp_path / "logs", task_id="t", tool_schemas=[],
                                event_queue=None, context_fit_plan=ctx.context_fit_plan)
    assert renew_after_refusal(limit_ctx, ctx.tools) is False  # no tool rows a renewal could move here
    assert (REQUIRED_BOOK_UNFIT_KEY in ctx.accumulated_usage) is book_blamed
    assert ctx.accumulated_usage["_context_measurement_density"] == (math.ceil(raw * DENSITY) / raw if density else 1.0)


def test_the_retry_is_measured_ordinarily_while_its_passes_measured_at_the_refusal(tmp_path, monkeypatch):
    ctx = _round(tmp_path, _real_plan(), words=40_000)
    raw = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement.raw_input_tokens
    ctx.accumulated_usage["_last_llm_provider_message"] = _stated(math.ceil(raw * DENSITY))
    passes, sends = [], []
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda c, steps, fit, *_a, **_kw: passes.append(
        fit.measurement.measurement_density) or True)
    monkeypatch.setattr(loop, "_dispatch_round_model", lambda c, disposition, **_kw: sends.append(
        disposition.measurement.measurement_density) or ({"role": "assistant", "content": "fits"}, 0.0))
    assert lmc._recover_context_overflow(ctx, _refused_capture(raw), 0.0)[0]["content"] == "fits"
    assert passes == [math.ceil(raw * DENSITY) / raw] and sends == [1.0] and ctx.refused_density is None


def test_a_changed_view_that_was_never_sent_is_not_the_refused_request(tmp_path, monkeypatch):
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed
    from tests.test_loop_compaction import _ctx as _round_ctx
    from tests.test_loop_compaction import _failed_capture, _measure_cycle
    from tests.test_loop_compaction import _fit as _round_fit

    context = _round_ctx(tmp_path)
    context.accumulated_usage["_last_llm_provider_message"] = _stated(524_000, limit=500_000)
    failed = replace(_failed_capture(size=1_000), prompt_tokens_bounded_estimate=400_000)
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_round_fit()]))  # an ordinary 1.0 measure
    seen = []
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda ctx, steps, fit, target, slack=None, refused=False, **_kw:
                        seen.append((steps, ctx.refused_density, target, slack)) or True)

    def unsent(*_args, **_kwargs):
        raise PhysicalAttemptPreconditionFailed("the changed candidate is not strictly smaller")
    monkeypatch.setattr(loop, "_dispatch_round_model", unsent)
    assert lmc._recover_context_overflow(context, failed, 0.0)[0] is None
    target, slack = 524_000 + REPLY - 500_000 + 62_500, 62_500  # the provider's units while its density measures
    density = 524_000 / 400_000
    assert seen == [(("host_copies", "bodies", "floor"), density, target, slack),
                    (("books", "unseen_bodies"), None, *(math.ceil(n / density) for n in (target, slack)))]


def test_a_reused_call_context_starts_ordinary(tmp_path, monkeypatch):
    """A deferred candidate's context can be called again; a density its earlier recovery left prices nothing new."""
    from tests.test_loop_compaction import _ctx as _round_ctx
    from tests.test_loop_compaction import _fit as _round_fit

    context = _round_ctx(tmp_path)
    context.refused_density = DENSITY  # left by a recovery that ended without sending
    seen = []
    monkeypatch.setattr(loop, "_measure_round_main_fit",
                        lambda ctx, **_kw: seen.append(ctx.refused_density) or _round_fit())
    monkeypatch.setattr(loop, "_dispatch_round_model",
                        lambda c, d, **_kw: ({"role": "assistant", "content": "ok"}, 0.0))
    assert loop._call_round_model(context)[0]["content"] == "ok" and seen == [None]


def test_refusal_measurement_keeps_its_source_label_in_retained_capsules(tmp_path):
    from ouroboros import context_compaction as cc
    from tests.test_compaction import _authored, _fold, _large_unit

    messages = _large_unit("refused-source")
    request = replace(_authored(messages), measurement_basis="refused_input", measurement_density=DENSITY)
    folded, receipt = _fold(messages, request, tmp_path)
    assert receipt.status == "applied"
    capsule = folded[0]["content"][0]["_context_capsule"]
    assert capsule["measurement_basis"] == "refused_input"
    assert len(cc._atomic_units(folded)) == 1  # the real reader still accepts the retained capsule
    from dataclasses import asdict

    from jsonschema.exceptions import ValidationError

    from ouroboros.tools.vision_process import _read_receipt, _restore_capture
    from ouroboros.usage_ledger import _validate_candidate_facts

    captured = replace(_refused_capture(100), candidate_raw_sha256="a" * 64,
                       candidate_context_sha256="b" * 64)
    captured = replace(captured, physical_context=replace(captured.physical_context,
                       measurement_basis="refused_input", measurement_density=DENSITY))
    raw = asdict(captured)
    _validate_candidate_facts(raw, 1)
    receipt = _read_receipt({"receipt_id": "same", "capture": raw, "custody": None}, "same")
    assert _restore_capture(receipt["capture"]) == captured
    for invalid in ({"density_scope": 1}, {"extra_field": None}):
        with pytest.raises(ValidationError):
            _read_receipt({"receipt_id": "same", "capture": {**raw, **invalid}, "custody": None}, "same")
    for key in ("prompt_tokens_exact", "context_window_tokens_exact", "density_scope"):
        raw.pop(key)  # a receipt already retained by the old producer
    assert _restore_capture(_read_receipt({"receipt_id": "same", "capture": raw, "custody": None}, "same")["capture"]) == captured
    exact = replace(captured, prompt_tokens_exact=0, context_window_tokens_exact=16_384,
                    density_scope="tokenizer-v1:endpoint:synthetic")
    wire = json.loads(json.dumps({"receipt_id": "same", "capture": asdict(exact), "custody": None}))
    assert _restore_capture(_read_receipt(wire, "same")["capture"]) == exact


_TERMINAL = dict(is_transport_wait=False, waited_sec=0, is_deadline_exhausted=False)


@pytest.fixture
def round_call(tmp_path, monkeypatch):
    """A real round on its own evidence store, with no clock, deadline, facts row or reasoning retirement to vary."""
    from ouroboros import loop, loop_messages

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "evidence")
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    for name, value in (("_emit_checkpoint_event", lambda *_a, **_kw: None), ("_task_deadline_epoch", lambda *_a: None),
                        ("_retire_main_reasoning", lambda *_a, **_kw: None),
                        ("_server_web_allowed_by_task", lambda *_a: False)):
        monkeypatch.setattr(loop, name, value)
    monkeypatch.setattr(loop_messages, "append_context_facts", lambda *_a, **_kw: False)
    return lambda window, book_chars=0, **kw: _round(tmp_path, _real_plan(
        preferred=kw.get("mode", "low"), window=window, book_chars=book_chars), **kw)


@pytest.mark.parametrize("exact", [False, True], ids=["known_window_prediction", "exact_local_count"])
def test_a_size_terminal_names_the_final_candidate_it_refused(round_call, monkeypatch, exact):
    """Admission refused the final physical candidate (here the round's own clock line tips it), before any send: the
    terminal names that candidate's size, what counted it and the window it was held to, never the round's earlier
    estimate; a prediction teaches no refused size, an exact local count does."""
    from ouroboros import context_window as cw
    from ouroboros import loop
    from ouroboros import loop_model_call as lmc
    from ouroboros.llm_attempt import _attempt_request, main_context_fit_refusal
    from ouroboros.send_clock import SendClockPolicy, main_send_scope, stamp_clock_note
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed, bind_physical_attempt_context

    ctx = round_call(100_000, words=1_000)
    plan = ctx.context_fit_plan
    before = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    if not exact:  # a local window holding the unstamped candidate exactly: only the real clock line crosses it
        bare = _attempt_request({"provider": "openai", "model": plan.model}, {
            "model": plan.model, "max_tokens": 65_536, "messages": ctx.messages, "tools": []})
        total = max(before.estimated_input_tokens, bare.prompt_tokens_bounded_estimate) + 65_536
        limit = cw.WindowLimit(total, "total", "local_health", ce.utc_now_iso())  # dated, as its read is
        plan = replace(plan, window_tokens=total, window_record=cw.WindowRecord(
            plan.route_fp, total=limit, reserve=65_536, declared=(limit,)))
        ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
        before = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    seen = []

    def final_candidate(*_args, **kw):  # the transport boundary: the real admission judges the final candidate
        payload = {"model": plan.model, "max_tokens": 65_536, "messages": [dict(m) for m in ctx.messages], "tools": []}
        with bind_physical_attempt_context(kw["physical_context"]), main_send_scope(None if exact else SendClockPolicy()):
            request = _attempt_request({"provider": "openai", "model": plan.model},
                                       payload if exact else stamp_clock_note(payload))
        if exact:  # the serving instance's own count
            request = replace(request, prompt_tokens_exact=50_000, context_window_tokens_exact=100_000)
        seen.append(main_context_fit_refusal(request))
        assert kw["physical_fit_predicate"](request) is False
        raise PhysicalAttemptPreconditionFailed("final candidate refused before sending")

    monkeypatch.setattr(loop, "call_llm_with_retry", final_candidate)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: None)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda *_a, **_kw: False)
    assert lmc._call_round_model_once(ctx)[0] is None and len(seen) == 1
    size = seen[0].get("input_tokens", seen[0].get("estimated_input_tokens"))
    assert size != before.estimated_input_tokens
    text = provider_terminal_fallback_text(ctx.accumulated_usage, round_idx=ctx.round_idx, is_context_overflow=True,
                                           **_TERMINAL)
    if exact:
        assert (f"\nrequest input 50,000 tokens (exact local count before sending, no provider response) on "
                f"{plan.model}; the serving instance's window 100,000 total; reply reserve 65,536; "
                "remaining reply room 50,000; requested reply limit 65,536.") in text
    else:
        assert (f"\nrequest input estimated {size:,} tokens (host prediction before sending, no provider response) on "
                f"{plan.model}; assumed window {total:,} total: local serving window ") in text  # then its read's date
    assert f"{before.estimated_input_tokens:,} tokens" not in text
    assert ("smallest refused request ~50,000 tokens" in text) is exact


@pytest.mark.parametrize("primary,fallback", [
    ("size", "size"),  # each route's own pair: the fallback's request, its window and its smallest refused size
    ("size", "numberless_size"),  # the fallback's own sent bytes, never the primary's restored estimate
    ("size", "bad_request"),  # the primary's refusal named apart; nothing restored is set beside the fallback's words
    ("size", "empty"),
    ("uncomparable_size", "bad_request"),  # its recovery returned before any pass: the refusal was already kept whole
    ("transient", "size"),  # a fallback's refusal after the primary failed otherwise stays the round's
    ("size", "prediction"),  # the fallback's own admission: its book, window and reserve, never the restored primary's
    ("prediction", "size"),  # the provider's later refusal replaces the primary's prediction, its book arithmetic too
    ("prediction", "bad_request"),  # the primary's prediction named apart, without book arithmetic outside a size end
    # A Max primary carries the required handbook as the same addition as Low (no body binding holds it any more): the
    # walk restores the primary's own addition, the refusing Low fallback's own book stays named, with its admission's
    # arithmetic or, refused by the provider, without any.
    ("max_transient", "prediction"), ("max_size", "prediction"), ("max_transient", "size"),
    ("max_size", "bad_request"),  # outside a size end no handbook line, whoever carries the requirement
])
def test_a_failed_walk_names_each_size_refusal_with_its_own_route(round_call, monkeypatch, primary, fallback):
    """The walk restores the primary's facts after a failed candidate; the round's latest size refusal stays whole,
    with its own model, request and window, and the smallest refused size of that model alone. The task's required
    handbook is named with the refusing candidate's own size of it, also where the restored primary's view carries no
    addition, and subtracted only from that candidate's own admission (a prediction before sending), never from
    another route's view. The last failure's row and the acting route's own failure keep their meanings
    for their other readers."""
    from ouroboros import loop
    from ouroboros import loop_model_call as lmc
    from ouroboros.context_fit import _physical_context_for_fit
    from ouroboros.llm_attempt import refused_candidate_facts
    from ouroboros.loop_llm_call import REFUSED_CANDIDATE_KEY
    from ouroboros.loop_transport import stamp_owner_provider_message

    held, primary = primary.startswith("max_"), primary.removeprefix("max_")
    mode = "max" if held else "low"  # both routes carry the task's required handbook
    ctx = round_call(200_000, book_chars=8_000, words=4_000, mode=mode)
    primary_plan = ctx.context_fit_plan
    fallback_plan = replace(_real_plan(preferred=mode, window=500_000, book_chars=12_000),
                            model="anthropic/fallback", route_fp="route-b", provider="anthropic")
    # The two routes' handbooks differ in size, so the refusing candidate's own size cannot be read from the other's.
    assert primary_plan.core.required_book_tokens() != fallback_plan.core.required_book_tokens()
    # Sizes chosen so a minimum over every model would name the primary's: only the refusing model's key may answer.
    sizes = {primary_plan.model: (210_000, 200_000), fallback_plan.model: (510_000, 500_000)}
    outcomes = {primary_plan.model: primary, fallback_plan.model: fallback}
    kinds = {"size": "context_overflow", "uncomparable_size": "context_overflow", "numberless_size": "context_overflow",
             "bad_request": "bad_request", "empty": "llm_empty_response", "transient": "provider_transient",
             "prediction": "context_overflow"}
    sent, passes, predicted = [], [], []

    def provider(call, disposition, **_kw):  # what a failure leaves, stamped as the loop stamps it
        outcome, (size, window) = outcomes[call.active_model], sizes[call.active_model]
        usage = call.accumulated_usage
        if outcome == "prediction":  # the admission refused the final candidate unsent, as ``_presend_context_fit`` keeps it
            physical = _physical_context_for_fit(disposition)
            with ua.bind_physical_attempt_context(physical):
                request = _attempt_request({"provider": call.context_fit_plan.provider, "model": call.active_model},
                    {"model": call.active_model, "messages": call.messages, "tools": [], "max_tokens": REPLY})
            free = physical.capacity_total_tokens - physical.response_reserve_tokens - size
            predicted.append(refused_candidate_facts(
                request, capacity_total_tokens=physical.capacity_total_tokens, cause="known_window_prediction",
                response_reserve_tokens=physical.response_reserve_tokens, free_tokens=free, estimated_input_tokens=size,
                predicted_free_tokens=free, predicted_slack_tokens=0))
            usage.update({REFUSED_CANDIDATE_KEY: predicted[-1], "_last_llm_error_kind": "context_overflow",
                          "reason_code": "context_overflow", "_last_llm_provider_message": "",
                          "_last_llm_failure": {"model": call.active_model, "failure_code": "context_overflow"}})
            return None, 0.0
        usage.update(_last_llm_error_kind=kinds[outcome], reason_code="llm_api_error", execution_status="infra_failed",
                     _last_llm_failure={"model": call.active_model, "failure_code": kinds[outcome]})
        stamp_owner_provider_message(usage, {"message": {
            "size": _stated(size, limit=window), "uncomparable_size": _stated(size, limit=window),
            "numberless_size": "context_length_exceeded", "bad_request": "Upstream request failed",
            "transient": "fixture transient"}.get(outcome, "")})
        sent.append(replace(_refused_capture(size), model=call.active_model, provider=call.context_fit_plan.provider,
                            physical_context=_physical_context_for_fit(disposition),
                            **({"candidate_measurement_kind": "opaque"} if outcome == "uncomparable_size" else {})))
        return None, 0.0

    monkeypatch.setattr(loop, "_dispatch_round_model", provider)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: sent[-1] if sent else None)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda *_a, **_kw: passes.append(1) or False)  # change nothing
    monkeypatch.setenv("OUROBOROS_MODEL_FALLBACKS", fallback_plan.model)
    monkeypatch.setattr(loop, "_rebind_context_fit_plan", lambda *_a, **_kw: (fallback_plan, "low"))
    usage = ctx.accumulated_usage
    assert loop._call_round_model(ctx)[0] is None
    walked = lmc._run_cross_model_fallback_chain(
        llm=None, ctx=ctx.tools._ctx, tools=ctx.tools, messages=ctx.messages, active_model=primary_plan.model,
        active_use_local=False, tool_schemas=[], active_effort="high", max_retries=1, drive_logs=ctx.drive_logs,
        task_id="t", round_idx=ctx.round_idx, event_queue=None, accumulated_usage=usage, task_type="task",
        emit_progress=lambda *_a, **_kw: None, context_fit_plan=primary_plan, active_context_mode="low")
    assert walked[0] is None and usage["_context_route_fp"] == primary_plan.route_fp  # the walk restored the primary
    # The primary's own addition, the same in Max and Low: whole only by this task's contract, never by binding.
    assert usage["_context_required_book_tokens"] == primary_plan.core.required_book_tokens() > 0
    assert usage["_last_llm_failure"]["model"] == fallback_plan.model  # the last attempt's row, as other readers know it
    assert usage["_acting_route_failure"]["failure_code"] == kinds[primary]  # the acting route's own failure, kept
    assert bool(passes) is (primary != "uncomparable_size")  # that one round's recovery returned before its passes
    kind = usage["_last_llm_error_kind"]
    text = provider_terminal_fallback_text(usage, round_idx=ctx.round_idx,
                                           is_context_overflow=kind == "context_overflow", **_TERMINAL)
    refuser = fallback_plan if fallback in {"size", "numberless_size", "prediction"} else primary_plan
    refused, (size, window) = outcomes[refuser.model], sizes[refuser.model]
    stated = {"numberless_size": f"request input estimated {size:,} tokens (from the bytes it sent)",
              "prediction": f"request input estimated {size:,} tokens (host prediction before sending, no provider "
                            "response)"}.get(refused, f"request input {size:,} tokens (provider stated)")
    named = f"{stated} on {refuser.model}; assumed window {window:,} total: "
    if fallback == "prediction" and primary == "size":
        assert f"\nThe last alternative was not sent: {named}" in text
        assert (f"\nrequest input {sizes[primary_plan.model][0]:,} tokens (provider stated) on {primary_plan.model}; "
                f"assumed window {sizes[primary_plan.model][1]:,} total: ") in text
        assert "without it" not in text  # only a host prediction could decompose the deciding request
        assert usage[lmc.SIZE_REFUSAL_KEY]["route_fp"] == fallback_plan.route_fp  # latest evidence survived
        return
    if kind == "context_overflow":
        assert f"\n{named}" in text
        # A prediction is never a refused size; a provider's refusal is that model's smallest.
        assert (f"(smallest refused request ~{size:,} tokens" in text) is (refused != "prediction")
        if refused == "prediction":  # that admission's own book, window and reserve; the walk restored the primary's
            facts = predicted[-1]
            book = facts["physical_context"]["required_book_tokens"]
            usable = facts["capacity_total_tokens"] - facts["response_reserve_tokens"]
            restored = usage["_context_capacity_total_tokens"] - usage["_context_response_reserve_tokens"]
            assert refuser is fallback_plan and restored != usable and f"against {restored:,} usable" not in text
            assert (f"handbook (~{book:,} tokens), which stayed; without it the input is ~{size - book:,} against "
                    f"{usable:,} usable.") in text
        else:  # a request the provider refused was admitted with its book: its own size of it, and no arithmetic
            book = sent[-1].physical_context.required_book_tokens
            assert book == refuser.core.required_book_tokens()  # the refusing route's own, whatever the walk restored
            assert f"handbook (~{book:,} tokens), which stayed. The choices" in text and "without it" not in text
    else:  # the round's refusal, named apart from the failure that ended it, with no handbook line outside a size end
        assert f"\nEarlier in this round, a size refusal: {named}" in text
        assert text.count("request input") == 1 and "smallest refused" not in text and "handbook" not in text
    other = sizes[(fallback_plan if refuser is primary_plan else primary_plan).model][1]
    assert f"window {other:,} total" not in text  # no other route's window beside it


def test_the_round_size_refusal_lives_until_its_round_ends(round_call, monkeypatch):
    """Written where a refusal ends a send: a changed candidate that was never sent leaves it, the retry the provider
    refused again replaces it with its own facts, a cold continuation keeps it for its round, the next round's terminal
    does not read it, and an answer clears it with the round's refusal and the handbook a declined renewal blamed."""
    from ouroboros import loop
    from ouroboros import loop_model_call as lmc
    from ouroboros.context_anchor import REFUSED_INPUTS_KEY
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY
    from ouroboros.loop_transport import stamp_owner_provider_message
    from ouroboros.usage_accounting import PhysicalAttemptPreconditionFailed

    ctx = round_call(100_000, words=1_000)
    usage, script, sent, held = ctx.accumulated_usage, iter([120_000, None, 110_000, "answer"]), [], []

    def provider(*args, **kw):  # the transport boundary under the real dispatcher
        step = next(script)
        held.append((usage.get(SIZE_REFUSAL_KEY) or {}).get("tokens"))
        if step is None:
            raise PhysicalAttemptPreconditionFailed("the changed candidate is not strictly smaller")  # never sent
        sent.append(replace(_refused_capture(1_000), candidate_raw_sha256=f"sent-{len(sent)}",
                            physical_context=kw["physical_context"]))
        if step == "answer":
            return {"role": "assistant", "content": "fits"}, 0.0
        usage.update(_last_llm_error_kind="context_overflow", reason_code="llm_api_error",
                     _last_llm_failure={"model": args[2], "failure_code": "context_overflow"})
        stamp_owner_provider_message(usage, {"message": _stated(step, limit=100_000)})
        return None, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", provider)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: sent[-1] if sent else None)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda *_a, **_kw: True)  # each pass claims a change
    assert loop._call_round_model(ctx)[0] is None
    assert held == [None, 120_000, 120_000]  # the unsent candidate left the refusal as it was
    assert (usage[SIZE_REFUSAL_KEY]["tokens"], usage[SIZE_REFUSAL_KEY]["basis"]) == (110_000, "provider_stated")
    assert min(usage[REFUSED_INPUTS_KEY].values()) == 110_000  # the policy's own record, as before
    flags = dict(is_context_overflow=True, **_TERMINAL)
    text = provider_terminal_fallback_text(usage, round_idx=ctx.round_idx, **flags)
    assert "request input 110,000 tokens (provider stated)" in text
    # A cold continuation keeps the usage as JSON (``owner_wait.continuation_state``): the restored round names it alike.
    assert provider_terminal_fallback_text(json.loads(json.dumps(usage)), round_idx=ctx.round_idx, **flags) == text
    unslotted = {key: value for key, value in usage.items() if key != SIZE_REFUSAL_KEY}
    assert provider_terminal_fallback_text(usage, round_idx=ctx.round_idx + 1, **flags) == provider_terminal_fallback_text(
        unslotted, round_idx=ctx.round_idx + 1, **flags)  # another round's terminal reads none of it
    ctx.round_idx += 1
    usage[REQUIRED_BOOK_UNFIT_KEY] = True  # a declined renewal blamed the handbook; the answer shows it fit after all
    assert loop._call_round_model(ctx)[0]["content"] == "fits"
    assert SIZE_REFUSAL_KEY not in usage and lmc.CONTEXT_REFUSAL_ROUND_KEY not in usage
    assert REQUIRED_BOOK_UNFIT_KEY not in usage  # no later terminal tells of a handbook this answer carried


# The round's facts as its last measurement left them: what a refusal they do not describe must never borrow.
_ROUND_FACTS = {"execution_id": "e", "_context_prompt_estimate": 777_777, "_context_route_fp": "route-a",
                "_context_window": {"text": "window 999,999 total: server metadata; usable input 900,000; reply reserve 65,536"},
                "_last_llm_error_kind": "context_overflow", "_context_required_book_tokens": 3_333,
                "_context_capacity_total_tokens": 999_999, "_context_response_reserve_tokens": 65_536}


def _attempt(round_idx, route="route-a", sent=0, book=2_000, **facts):
    """A refused attempt of round ``round_idx``: its physical context (reserve 4,096, a required book of ``book`` tokens
    in a 60,000 window; 0 where its Max view holds the book anyway) and the bytes it sent; ``facts`` makes it a
    pre-send prediction's candidate."""
    physical = PhysicalAttemptContext(profile="owner_low", rendered_mode="low", measurement_basis="cold_estimate",
                                      route_fp=route, round_id=f"e:round:{round_idx}", target_total_tokens=None,
                                      capacity_total_tokens=60_000, context_target_miss=False, automatic_pass_used=False,
                                      measurement_density=1.0, response_reserve_tokens=4_096, required_book_tokens=book)
    return SimpleNamespace(physical_context=physical, prompt_tokens_bounded_estimate=sent, **facts)


_PREDICTED = dict(predicted_free_tokens=-5_096, estimated_input_tokens=61_000, capacity_total_tokens=60_000,
                  response_reserve_tokens=4_096)
_UNKNOWN_BOOK = "\nThis task directly requires the whole development handbook, which stayed. The choices"
_OWN_BOOK = "\nThis task directly requires the whole development handbook (~2,000 tokens), which stayed. The choices"


@pytest.mark.parametrize("refused,measured,message,request_line,book_line", [
    # No disposition: nothing measured this request; the round's facts lend it nothing.
    (None, False, "", "request size unknown on m; its window is not known here.", _UNKNOWN_BOOK),
    # Unmeasured, its own attempt: that attempt's bytes, reserve and book, never the round's window or estimate.
    (_attempt(3, sent=5_000), False, "", "request input estimated 5,000 tokens (from the bytes it sent) on m; its "
     "window is not known here; reply reserve 4,096.", _OWN_BOOK),
    # An earlier round's capture is another attempt: neither its bytes and reserve nor, unmeasured, the round's facts.
    (_attempt(2, sent=5_000), False, "", "request size unknown on m; its window is not known here.", _UNKNOWN_BOOK),
    # Measured, an earlier round's capture: this round's own estimate and window, never that capture's bytes or reserve.
    (_attempt(2, sent=5_000), True, "", "request input estimated 777,777 tokens (this round's estimate) on m; assumed "
     "window 999,999 total: server metadata; usable input 900,000; reply reserve 65,536.", _UNKNOWN_BOOK),
    # Measured, its own attempt on another route than the round's facts: that attempt's facts alone.
    (_attempt(3, route="route-b"), True, "", "request size unknown on m; its window is not known here; reply reserve "
     "4,096.", _OWN_BOOK),
    # The provider refused what the host sent and admitted with its book: its own size of it, no decomposition.
    (_attempt(3, sent=5_000), True, _stated(70_000, limit=60_000), "request input 70,000 tokens (provider stated) on "
     "m; assumed window 999,999 total", _OWN_BOOK),
    # An attempt recorded with no addition (a Max view that once held the book by body binding, an old record): the
    # round's later measure of the same route lends no size.
    (_attempt(3, sent=5_000, book=0), True, _stated(70_000, limit=60_000), "request input 70,000 tokens (provider "
     "stated) on m; assumed window 999,999 total", _UNKNOWN_BOOK),
    # An earlier round's prediction: its admission's book and window are not this round's.
    (_attempt(2, **_PREDICTED), True, "", "request input estimated 61,000 tokens (host prediction before sending, no "
     "provider response) on m; assumed window 999,999 total", _UNKNOWN_BOOK),
    # This round's own prediction: its admission's book, size, window and reserve, whatever the round's facts say.
    (_attempt(3, **_PREDICTED), True, "", "request input estimated 61,000 tokens (host prediction before sending, no "
     "provider response) on m; assumed window 999,999 total", "\nThis task directly requires the whole development "
     "handbook (~2,000 tokens), which stayed; without it the input is ~59,000 against 55,904 usable. The choices"),
    # A prediction whose facts state no size or window: unknown, and nothing is subtracted from it.
    (_attempt(3, predicted_free_tokens=-5_096), True, "", "request size unknown on m; assumed window 999,999 total",
     _OWN_BOOK),
], ids=["no_disposition", "unmeasured_own", "unmeasured_earlier_round", "measured_earlier_round", "own_other_route",
        "provider_refused_sent_book", "own_max_view_same_route", "earlier_round_prediction", "own_prediction",
        "own_prediction_without_its_size"])
def test_a_size_refusal_borrows_nothing_its_own_attempt_does_not_tell(refused, measured, message, request_line,
                                                                      book_line):
    """Negative controls for the refusal slot's guards (``remember_size_refusal``): a missing disposition, an
    unmeasured round, an earlier round's attempt and an own attempt on another route each leave unknown what that
    attempt does not tell, through the production terminal. An own attempt of this round names its own book, never
    the round's measure of the same route; only the host's own prediction keeps a handbook decomposition, its
    admission's own."""
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY, remember_size_refusal

    usage = json.loads(json.dumps({**_ROUND_FACTS, "_last_llm_provider_message": message}))
    remember_size_refusal(SimpleNamespace(accumulated_usage=usage, context_fit_plan=None, round_idx=3, active_model="m"),
                          refused, measured=measured)
    text = provider_terminal_fallback_text(usage, round_idx=3, is_context_overflow=True, **_TERMINAL)
    assert f"\n{request_line}" in text and book_line in text, text
    for borrowed in ("777,777", "999,999", "5,000", "4,096", "3,333", "~"):  # each only where its own attempt told it
        assert (borrowed in text) is (borrowed in request_line + book_line), (borrowed, text)
    slot = usage[SIZE_REFUSAL_KEY]
    assert ("book" in slot) is ("(~" in book_line) and ("capacity" in slot) is ("without it" in book_line)


def _diagnostic_terminal(ctx):
    """The actual round terminal carries usage and the renewed view, never a fit plan."""
    from ouroboros.context_renewal import renew_after_refusal

    limit = loop._RoundLimitContext(
        messages=ctx.messages, llm=SimpleNamespace(chat=lambda *_a, **_kw: pytest.fail("unexpected send")),
        active_model=ctx.active_model, active_effort="high", max_retries=1, drive_logs=ctx.drive_logs,
        task_id="t", round_idx=ctx.round_idx, event_queue=None, accumulated_usage=ctx.accumulated_usage,
        task_type="task", active_use_local=False, max_rounds=200, drive_root=ctx.drive_root)
    assert not hasattr(limit, "context_fit_plan")
    assert not renew_after_refusal(limit, ctx.tools)
    return loop._handle_provider_unavailable(limit, error_kind="context_overflow")[0]


def _diagnostic_candidate(ctx, physical, allowance):
    with ua.bind_physical_attempt_context(physical):
        request = _attempt_request({"provider": ctx.context_fit_plan.provider, "model": ctx.active_model}, {
            "model": ctx.active_model, "messages": ctx.messages, "tools": [],
            "max_tokens": allowance or ctx.accumulated_usage["_context_reply_allowance_tokens"]})
    capture = replace(_refused_capture(request.prompt_tokens_bounded_estimate), physical_context=physical,
        candidate_raw_sha256=request.candidate_raw_sha256, candidate_raw_size_bytes=request.candidate_raw_size_bytes,
        candidate_context_sha256=request.candidate_context_sha256,
        candidate_context_size_bytes=request.candidate_context_size_bytes)
    return request, capture


@pytest.mark.parametrize("refusal", ["provider", "prediction"])
@pytest.mark.parametrize("variant,refusals", [("unsent", 1), ("unchanged", 1), ("smaller", 2)])
def test_refused_book_arithmetic_reads_only_the_refused_candidate(round_call, monkeypatch, refusal, variant, refusals):
    """A rendered required book, the real admission and strict-shrink predicate and the production terminal. What the
    input is without the book is the host's own refusal before sending: that admission's book, size, window and
    reserve for the round's latest refused candidate, also after a changed view went unsent. The provider refused a
    request the host admitted with its book: its own size of the book then, never what fits without it, and never the
    round's later measure of the same route (the same view counted again at that refusal's own density)."""
    from ouroboros.llm_attempt import main_context_fit_refusal

    # The provider's window admits every candidate here; the smaller one starts the task but admits none of these.
    window, words, unsent, smaller = (100_000, 4_000, 1_900, 1_000) if refusal == "provider" else (
        17_000, 12_000, 5_700, 8_000)
    ctx = round_call(100_000, book_chars=8_000, words=words)
    # _real_plan's synthetic LOW_SYSTEM is useful for density tests but does not contain its core's book.
    # Build the real projection here so even the shrunk view still contains the measured handbook.
    plan = context_fit.build_context_fit_plan(None, ctx.context_fit_plan.core, {"id": "t"}, preferred_mode="low",
        route_resolver=lambda *_a, **_kw: ({"provider": "openai", "model": ctx.active_model},
            ce.CapabilityEvidence(window, "confirmed", "metadata", "route-a")), tool_schemas=[])
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = plan
    ctx.messages[:] = [*plan.messages_for("low"), {"role": "user", "content": "word " * words}]
    assert "x" * 8_000 in json.dumps(ctx.messages)
    sent, judged, passes, predicted = [], [], [], []

    def transport(*_a, **kw):
        request, capture = _diagnostic_candidate(ctx, kw["physical_context"], kw.get("max_tokens"))
        if kw.get("candidate_predicate"):
            judged.append(kw["candidate_predicate"](request))
            if not judged[-1]:
                raise ua.PhysicalAttemptPreconditionFailed("not strictly smaller")
        if not kw["physical_fit_predicate"](request):  # the real admission refuses it; its facts as it judged them
            predicted.append(main_context_fit_refusal(request))
            raise ua.PhysicalAttemptPreconditionFailed("refused before sending")
        sent.append(capture)
        ctx.accumulated_usage.update(_last_llm_error_kind="context_overflow", reason_code="llm_api_error")
        stamp_owner_provider_message(ctx.accumulated_usage, {
            "message": _stated(120_000 if len(sent) == 1 else 110_000, limit=100_000)})
        return None, 0.0

    def shrink(call, *_a, **_kw):
        passes.append(1)
        if len(passes) > 1 or variant == "unchanged":
            return False
        # Cyrillic carries more bytes: never strictly smaller, so never sent; fewer words are smaller.
        call.messages[-1]["content"] = "слово " * unsent if variant == "unsent" else "word " * smaller
        return True

    monkeypatch.setattr(loop, "call_llm_with_retry", transport)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: sent[-1] if sent else None)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", shrink)
    assert loop._call_round_model(ctx)[0] is None
    assert (len(sent), len(predicted)) == ((refusals, 0) if refusal == "provider" else (0, refusals))
    assert judged == ([] if variant == "unchanged" else [variant == "smaller"])
    usage = ctx.accumulated_usage
    assert 0 < usage["_context_required_book_tokens"] < usage["_context_prompt_estimate"]
    text = _diagnostic_terminal(ctx)
    assert "directly requires the whole development handbook" in text
    if refusal == "provider":
        from ouroboros.context_view_facts import SIZE_REFUSAL_KEY

        assert f"request input {110_000 if refusals == 2 else 120_000:,} tokens (provider stated)" in text
        own, later = sent[-1].physical_context.required_book_tokens, usage["_context_required_book_tokens"]
        assert usage[SIZE_REFUSAL_KEY]["route_fp"] == usage["_context_route_fp"]  # the same route either way
        # After a refusal the round measures its view at that refusal's density; only a changed view went unsent.
        assert (later > own) is (variant != "unsent") and (later == own) is (variant == "unsent")
        assert f"handbook (~{own:,} tokens), which stayed. The choices" in text and "without it" not in text
        assert later == own or f"~{later:,}" not in text
        return
    facts = predicted[-1]
    size, book = facts["estimated_input_tokens"], facts["physical_context"]["required_book_tokens"]
    usable = facts["capacity_total_tokens"] - facts["response_reserve_tokens"]
    assert size > usable and book == usage["_context_required_book_tokens"]  # the same handbook in every view here
    assert f"request input estimated {size:,} tokens (host prediction before sending, no provider response)" in text
    assert (f"handbook (~{book:,} tokens), which stayed; without it the input is ~{max(0, size - book):,} against "
            f"{usable:,} usable.") in text
    if variant == "unsent":  # the round's current measurement is the changed view, which went unsent
        later = usage["_context_prompt_estimate"]
        assert later != size and f"~{max(0, later - book):,} against" not in text
    if variant == "smaller":  # the first refused candidate is no longer the round's latest
        assert f"~{max(0, predicted[0]['estimated_input_tokens'] - book):,} against" not in text


@pytest.mark.parametrize("anchored", [False, True])
@pytest.mark.parametrize("seam", ["round", "smaller_send"])
def test_exact_local_nano_refusal_uses_its_own_request_facts(round_call, monkeypatch, seam, anchored):
    """The local instance's exact count names the refused request, refused in a round's send or in output recovery's
    smaller send; where the round's measure is anchored on an accepted request, the refusal becomes window evidence
    stored as an exact local count, never as a refusal that stated no number (the window Settings shows); an
    unanchored one stays task-local, as before."""
    from ouroboros import local_model, loop_llm_call
    from ouroboros import loop_output_exhaustion as recovery
    from ouroboros.context_anchor import INPUT_ANCHOR_KEY, _anchor_model_key
    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY, window_projection
    from ouroboros.context_window import observation_scope, resolve_window
    from ouroboros.llm import LLMClient
    from ouroboros.local_model_server import input_fingerprint

    ctx = round_call(100_000, words=1_000)
    if anchored:  # an accepted request of this conversation, at the estimator's own count (density 1)
        ctx.accumulated_usage[INPUT_ANCHOR_KEY] = {_anchor_model_key(ctx.context_fit_plan): {
            "input_tokens": 5_000, "estimate_tokens": 5_000, "round": 0, "rewrite_epoch": 0}}
    monkeypatch.setattr(local_model, "get_manager", lambda: SimpleNamespace(
        serving_context_evidence=lambda: {"context_window": 16_384, "confirmed": True, "process_id": 123,
                                          "source": "published_server_arguments", "port": 1},
        measure_prepared_input=lambda payload: {"supported": True, "input_is_exact": True, "input_tokens": 15_000,
            "context_window": 16_384, "process_id": 123, "native_input_sha256": input_fingerprint(payload),
            "output_limit_enforced": True, "reasoning_included_in_limit": True}))
    client = LLMClient(api_key="unused")
    monkeypatch.setattr(client, "_get_local_client", lambda: SimpleNamespace(chat=SimpleNamespace(
        completions=SimpleNamespace(create=lambda **_kw: pytest.fail("refused request must not send")))))
    produced = []

    def transport(*_a, **kw):
        physical = replace(kw["physical_context"], rendered_mode="nano", profile="owner_nano")
        with ua.bind_physical_attempt_context(physical), pytest.raises(LocalContextTooLargeError) as caught:
            client._chat_local([dict(m) for m in ctx.messages], None, max_tokens=65_536, tool_choice="auto")
        error = caught.value
        produced.append(error.refused_candidate)
        assert "below the floor of 4096" in str(error)
        assert "response_reserve_tokens" not in error.refused_candidate
        loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
            task_id="t", task_type="task", execution_id="e", round_id=physical.round_id, llm_call_id="c1",
            round_idx=ctx.round_idx, attempt=0, model=ctx.active_model, request_ref=None, drive_logs=ctx.drive_logs,
            event_queue=None, accumulated_usage=ctx.accumulated_usage))
        return None, 0.0

    monkeypatch.setattr(loop, "call_llm_with_retry", transport)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: None)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", lambda *_a, **_kw: False)
    if seam == "round":
        assert loop._call_round_model(ctx)[0] is None and len(produced) == 1
    else:  # the episode's checkpointing and attempt bookkeeping are not what is measured here
        monkeypatch.setattr(recovery, "_save", lambda _ctx: None)
        monkeypatch.setattr(recovery, "_invoke", lambda _ctx, send, _step, key=recovery.KEY: send())
        ctx.accumulated_usage[recovery.KEY] = {"stage": "smaller", "comparison": {
            "provider": ctx.context_fit_plan.provider, "model": ctx.active_model, "max_completion_tokens": 65_536,
            "candidate_measurement_kind": "canonical_json_v1", "candidate_raw_sha256": "earlier",
            "candidate_context_size_bytes": 10 ** 9}}
        assert recovery._send_smaller(ctx, 0.0)[0] is None and len(produced) == 1
    slot = ctx.accumulated_usage[SIZE_REFUSAL_KEY]
    assert (slot["tokens"], slot["local_window"], slot["reserve"], slot["reply_limit"]) == (15_000, 16_384, 0, 4_096)
    assert "window" not in slot  # the prior round's remote window is not this local instance's
    text = _diagnostic_terminal(ctx)
    assert "request input 15,000 tokens (exact local count before sending, no provider response)" in text
    assert "window 16,384 total; remaining reply room 1,384; requested reply limit 4,096" in text
    assert "65,536" not in text and "reply reserve" not in text
    scope, root = observation_scope(ctx.context_fit_plan), ce.canonical_evidence_root()
    rows = (((ce._load(root).get("main_windows") or {}).get(scope) or {}).get("observations") or [])
    refusals = [(row["refused"], row["kind"], row.get("basis")) for row in rows if row.get("refused")]
    assert refusals == ([(15_000, "input", "exact_local_count")] if anchored else [])
    projection = window_projection(resolve_window(ce.CapabilityEvidence(100_000, "confirmed", "provider_metadata", scope),
                                                  65_536, root=root, observation_fp=scope), under_way=True)
    assert (projection["source"], projection["basis"]) == (("refusal", "exact_local_count") if anchored
                                                           else ("provider_metadata", ""))
    assert ("(derived from an exact local count before sending); usable input 15,000" in projection["text"]) is anchored
    assert "stated no number" not in projection["text"]


@pytest.mark.parametrize("earlier_size", [False, True])
def test_network_terminal_keeps_size_facts_only_as_an_earlier_refusal(round_call, monkeypatch, earlier_size):
    from ouroboros import loop_llm_call

    ctx, sent, calls = round_call(100_000, words=1_000), [], []

    def transport(*_a, **kw):
        calls.append(1)
        if earlier_size and len(calls) == 1:
            _, capture = _diagnostic_candidate(ctx, kw["physical_context"], kw.get("max_tokens"))
            sent.append(capture)
            ctx.accumulated_usage.update(_last_llm_error_kind="context_overflow", reason_code="llm_api_error")
            stamp_owner_provider_message(ctx.accumulated_usage, {"message": _stated(120_000, limit=100_000)})
        else:
            loop_llm_call._record_llm_call_error(httpx.ConnectError("connection refused"), loop_llm_call._LlmErrorContext(
                task_id="t", task_type="task", execution_id="e", round_id=kw["physical_context"].round_id,
                llm_call_id=f"c{len(calls)}", round_idx=ctx.round_idx, attempt=0, model=ctx.active_model,
                request_ref=None, drive_logs=ctx.drive_logs, event_queue=None, accumulated_usage=ctx.accumulated_usage))
        return None, 0.0

    def shrink(call, *_a, **_kw):
        call.messages[-1]["content"] = "word " * 500
        return True

    monkeypatch.setattr(loop, "call_llm_with_retry", transport)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: sent[-1] if sent else None)
    monkeypatch.setattr(lmc, "_apply_refusal_pass", shrink)
    assert loop._call_round_model(ctx)[0] is None and len(calls) == (2 if earlier_size else 1)
    assert ctx.accumulated_usage["_last_llm_error_kind"] == "provider_error"
    text = provider_terminal_fallback_text(ctx.accumulated_usage, round_idx=ctx.round_idx,
                                           is_context_overflow=False, **_TERMINAL)
    assert ("Earlier in this round, a size refusal: request input 120,000 tokens" in text) is earlier_size
    assert "smallest refused" not in text
    if not earlier_size:
        assert "window" not in text and "request input" not in text
# --- R18: the refused-send queue keeps identities until a real dispatch; exact local facts ride the capture ---


def test_refused_send_queue_survives_a_rebuild_until_dispatch():
    from ouroboros.context_budget import bound_host_row
    from ouroboros.context_view_facts import (
        REFUSED_SENDS_KEY,
        append_refused_sends,
        consume_refused_sends,
        refused_sends_in_messages,
    )

    a = {"physical_attempt_id": "a", "text": "send a", "provider_counts": {"input": 5}}
    b = {"physical_attempt_id": "b", "text": "send b", "provider_counts": {"input": 5}}
    usage = {REFUSED_SENDS_KEY: [a, b]}
    messages = []
    assert append_refused_sends(usage, messages)
    sent = refused_sends_in_messages(usage, messages)
    assert sent == {"a", "b"}
    assert refused_sends_in_messages(usage, messages[1:]) == {"b"}
    assert usage[REFUSED_SENDS_KEY] == [a, b]  # a rebuild before dispatch loses nothing
    assert "send a" in messages[0]["content"] and "send b" in messages[1]["content"]
    assert not append_refused_sends(usage, messages)
    unrelated = [{"role": "user", "content": messages[0]["content"]}, bound_host_row("return_facts", messages[1]["content"]),
                 {**messages[0], "content": messages[1]["content"]}]  # exact owner/other-host quotes, then a changed host row
    assert not refused_sends_in_messages(usage, unrelated)
    assert append_refused_sends(usage, unrelated) and refused_sends_in_messages(usage, unrelated) == sent
    c = {"physical_attempt_id": "c", "text": "send c"}
    usage[REFUSED_SENDS_KEY].append(c)  # a late send arrives after preparation
    assert consume_refused_sends(usage, sent) == [a, b]
    assert usage[REFUSED_SENDS_KEY] == [c]
    assert consume_refused_sends(usage, sent) == []  # already consumed: idempotent
    assert usage[REFUSED_SENDS_KEY] == [c]


def test_equal_numbers_stay_distinct_identities():
    from ouroboros.context_view_facts import REFUSED_SENDS_KEY, append_refused_sends, refused_sends_in_messages
    from ouroboros.size_refusal import SizeRefusal, counts

    capture = _refused_capture(100)
    fact = SizeRefusal(requested=5, source="typed")
    a, b = (counts(replace(capture, attempt_id=identity), fact) for identity in ("a", "b"))
    assert a["provider_counts"] == b["provider_counts"] and a["physical_attempt_id"] != b["physical_attempt_id"]
    rows = json.loads(json.dumps([a, b]))  # a persisted row keeps its id; one with no id is not queued
    messages, usage = [], {REFUSED_SENDS_KEY: [*rows, {"text": "not observed"}]}
    assert append_refused_sends(usage, messages) and len(messages) == 2
    assert refused_sends_in_messages(usage, messages) == {"a", "b"}


def test_exact_local_measurement_rides_the_capture(tmp_path, monkeypatch):
    from ouroboros import size_refusal as sr

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    (tmp_path / "data" / "state").mkdir(parents=True)
    request = ua.AttemptRequest(model="m", provider="local", drive_root=tmp_path / "data", task_id="t",
                                root_task_id="t", reservation_usd=0.0, prompt_tokens_exact=123,
                                context_window_tokens_exact=456, max_completion_tokens=64)

    def wire():
        raise httpx.HTTPStatusError("refused", request=httpx.Request("POST", "http://127.0.0.1:9/v1"),
            response=httpx.Response(400, json={"error": {"code": "context_length_exceeded",
                "message": "prompt is too long: 123 tokens > 456 maximum"}}))

    with pytest.raises(httpx.HTTPStatusError) as caught:
        ua.execute_physical_attempt(request, wire)
    capture = caught.value.physical_attempt_capture
    assert (capture.prompt_tokens_exact, capture.context_window_tokens_exact) == (123, 456)
    assert capture.prompt_tokens_bounded_estimate == 0
    from ouroboros.size_refusal import SizeRefusal
    row = sr.counts(capture, SizeRefusal(window=456, requested=123, meaning="input",
                                         source="text:anthropic/prompt-too-long",
                                         upstream="prompt is too long: 123 tokens > 456 maximum"))
    assert row["host"]["input"] == 123 and row["host"]["window"] == 456
    assert row["provider_counts"]["input"] == 123 and row["provider_counts"]["window"] == 456


def _local_refusal(view="owner_turn", *, provider="local", instance="local-instance:42", images="text", exact=True,
                   round_id="r1"):
    """A pre-dispatch refusal of the built-in lane as both of its writers file it (``llm_attempt``:
    ``main_context_fit_refusal``, ``window_reply_candidate``'s floor) and the round reads it
    (``loop_model_call._refused_candidate``): the instance's exact count of 84 000 tokens for a request the estimator
    sized at 60 000. ``images``: ``text`` (a known make-up without images), ``digests`` (the request's own image
    digests), ``noted`` (images only in its raw hash's note) or ``unknown`` (no make-up known)."""
    import hashlib

    from ouroboros.llm_attempt import refused_candidate_facts
    from ouroboros.vision_routing import note_candidate_images

    physical = PhysicalAttemptContext("owner_low", "low", "cold_estimate", "route-a", round_id, 80_000, 80_000,
                                      False, False, view_kind=view, dispatch_account=instance)
    image = {"type": "image_url", "image_url": {"url": "https://fixture.invalid/image-a.png"}}
    payload = {"messages": [{"role": "user", "content": [image] if images == "noted" else "fixture"}]}
    raw = hashlib.sha256(json.dumps([payload, view, provider, instance, images, exact, round_id]).encode()).hexdigest()
    if images in ("text", "noted"):
        note_candidate_images(raw, payload)
    request = ua.AttemptRequest("local-model", provider, physical_context=physical, candidate_raw_sha256=raw,
                                prompt_tokens_bounded_estimate=60_000,
                                candidate_image_digests=("fixture-digest",) if images == "digests" else None)
    counted = {"input_tokens": 84_000, "context_window_tokens": 80_000} if exact else {"estimated_input_tokens": 84_000}
    return lmc._refused_candidate(refused_candidate_facts(request, **counted))


@pytest.mark.parametrize("refusal,reading,density", [
    ({}, ("route-a", "r1"), 1.4),  # an owner's turn
    ({"view": "focus"}, ("route-a", "r1"), 1.4),
    ({"view": "child"}, ("route-a", "r1"), 1.4),
    ({"view": "nanny"}, ("route-a", "r1"), 1.4),
    ({"images": "digests"}, ("route-a", "r1"), None),  # the server counts an image's placeholder, the estimator its proxy
    ({"images": "noted"}, ("route-a", "r1"), None),
    ({"images": "unknown"}, ("route-a", "r1"), None),  # a make-up nobody recorded may hold one
    ({}, ("route-a", "r2"), None),  # another round's refusal
    ({}, ("route-b", "r1"), None),  # the round now measures another route
    ({"round_id": ""}, ("route-a", ""), None),  # a refusal of no known round
    ({"instance": ""}, ("route-a", "r1"), None),  # no instance confirmed the window it counted against
    ({"instance": "connection:fixture"}, ("route-a", "r1"), None),  # an account, not a counting instance
    ({"exact": False}, ("route-a", "r1"), None),  # a prediction counts nothing
    ({"view": "own_wake"}, ("route-a", "r1"), None),
    ({"view": "helper"}, ("route-a", "r1"), None),
    ({"view": ""}, ("route-a", "r1"), None),  # an unclassified view
    ({"provider": "openai-compatible"}, ("route-a", "r1"), None),  # an owner's own server
], ids=["owner-turn", "focus", "child", "nanny", "image-digests", "image-noted", "make-up-unknown", "round-changed",
        "route-changed", "round-unknown", "no-instance", "connection-account", "estimated", "own-wake", "helper",
        "unclassified", "own-server"])
def test_an_exact_local_refusal_measures_the_current_recovery_at_its_own_count(tmp_path, refusal, reading, density):
    """A text request of a Main view the built-in lane's confirmed instance counted and refused before dispatch: the
    current recovery pass measures at that count over the estimate of the same request (84 000 / 60 000), on its round
    and route only (``refused_request_density``). Its own field carries the estimate, so the refusal window's reading
    of ``prompt_tokens_bounded_estimate`` is untouched, and nothing is filed: ``capability_evidence.json`` stays as it
    was (the density lives in the round's ``refused_density`` for one pass)."""
    refused = _local_refusal(**refusal)
    route, round_id = reading
    measured = refused_request_density({}, refused, SimpleNamespace(route_fp=route, round_id=round_id))
    assert measured == (pytest.approx(density) if density else None)
    assert not getattr(refused, "prompt_tokens_bounded_estimate", 0)
    assert not ce._read(tmp_path).get("token_density")


@pytest.mark.parametrize("message,refused_at,keeps", [
    ("", 60_000, False),  # no number: the route's wider window proves no room
    ("This model's maximum context length is 200000 tokens. However, you requested about 210000 tokens.", 115_000, False),
    ("This model's maximum context length is 200000 tokens. However, you requested about 210000 tokens.", 60_000, True),
], ids=["numberless", "total_only_overflowing", "total_only_with_room"])
def test_a_retrys_room_is_what_its_refusal_states(message, refused_at, keeps):
    """Review r4: a size-refused round's retry keeps its rolling mark only with room for another round under what the
    refusal states. A refusal that names no limit (a bare 413, a refusal below a size the route once took) proves none,
    whatever wider window the route's record keeps; one that states only the total it was asked counts the input that
    total implies (less the reply reserved) per token of the host's estimate, as one that states the input does."""
    from ouroboros.context_budget import REFUSED_RETRY_ROOM_TOKENS
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY, remember_size_refusal
    from ouroboros.loop_messages import _refused_retry_room

    usage = json.loads(json.dumps({**_ROUND_FACTS, "_last_llm_provider_message": message}))
    remember_size_refusal(SimpleNamespace(accumulated_usage=usage, context_fit_plan=None, round_idx=3, active_model="m"),
                          _attempt(3, sent=120_000), measured=True)
    retry = SimpleNamespace(window_record=SimpleNamespace(usable=967_232), raw_input_tokens=refused_at,
                            estimated_input_tokens=refused_at)
    ctx = SimpleNamespace(tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={})), task_type="task")
    room = _refused_retry_room(ctx, retry, usage[SIZE_REFUSAL_KEY])
    assert (room is not None and room >= REFUSED_RETRY_ROOM_TOKENS) is keeps, (room, usage[SIZE_REFUSAL_KEY])
    assert ("density" in usage[SIZE_REFUSAL_KEY]) is bool(message)


# --- A renewal publishes only a seed its route can take (#5097) --------------------------------------------------

CALL = {"id": "call_1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}


def _exchange(words):
    """A finished tool exchange: a renewal takes it out of the view."""
    return [{"role": "assistant", "content": None, "tool_calls": [CALL]},
            {"role": "tool", "tool_call_id": "call_1", "content": "row " * words}]


def _kept(words):
    """A host row neither a renewal nor the physical cut spends."""
    return {"role": "system", "content": "core " * words}


def _size_refused(tmp_path, monkeypatch, rows, *, capacity, reserve=1_000, density=1.0, book=0, plan=None, local=False,
                  schemas=(), **route):
    """A round its own size refusal ended, as the loop hands it to the renewal: ``(limit_ctx, tools, events)``. Its
    plan's reply ceiling is ``reserve``, so the next round measures that round's own frame."""
    plan = replace(plan or _real_plan(window=capacity), output_reserve_tokens=reserve)
    ctx = _round(tmp_path, replace(plan, provider="local", model="local-model") if local else plan)
    ctx.messages.extend(rows)
    ctx.accumulated_usage.update({
        "_context_capacity_total_tokens": capacity, "_context_response_reserve_tokens": reserve,
        "_context_measurement_density": density, "_context_required_book_tokens": book, "_context_fit_mode": "low",
        "_last_llm_error_kind": "context_overflow", lmc.CONTEXT_REFUSAL_ROUND_KEY: ctx.round_idx})
    events = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda _queue, _task, _logs, event: events.append(event))
    limit_ctx = SimpleNamespace(**{
        "accumulated_usage": ctx.accumulated_usage, "round_idx": ctx.round_idx, "messages": ctx.messages,
        "drive_root": tmp_path, "drive_logs": tmp_path / "logs", "task_id": "t", "tool_schemas": list(schemas),
        "event_queue": None, "context_fit_plan": ctx.context_fit_plan, "active_effort": "high", "task_type": "task",
        "active_use_local": local, **route})
    return limit_ctx, ctx.tools, events


def _filed_local_refusal(limit_ctx, tools, tokens=None, window=32_768, reply=None):
    """This round's refusal as the built-in lane files it before dispatch (``llm_attempt``'s exact local count) and the
    loop keeps it (``remember_size_refusal``): ``tokens`` in ``window``, by default the server's own count of the view
    as Main's send carries it. The passes after it measured at that refusal's density (``refused_request_density``),
    which the round's fit keeps. ``reply``: filed as the Nano sender's own shortfall files it, that reply's floor and
    no reserve. Returns the count."""
    from ouroboros.context_renewal import _measure_local_seed
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY, remember_size_refusal
    from ouroboros.llm_attempt import refused_candidate_facts
    from ouroboros.send_clock import pending_clock_row_tokens
    from ouroboros.vision_routing import note_candidate_images

    usage, plan, reserve = limit_ctx.accumulated_usage, limit_ctx.context_fit_plan, 8_192
    if tokens is None:
        tokens, window = _measure_local_seed(limit_ctx, tools, plan, limit_ctx.messages, list(limit_ctx.tool_schemas))
    usage["_context_route_fp"] = plan.route_fp
    raw = hashlib.sha256(json.dumps(limit_ctx.messages, sort_keys=True).encode()).hexdigest()
    note_candidate_images(raw, {"messages": limit_ctx.messages})  # a text request, as its sender records it
    physical = PhysicalAttemptContext("task_local_low", "low", "cold_estimate", plan.route_fp,
                                      f"e:round:{limit_ctx.round_idx}", window, window, False, False,
                                      view_kind="owner_turn", dispatch_account="local-instance:7")
    request = ua.AttemptRequest(plan.model, "local", physical_context=physical, candidate_raw_sha256=raw,
                                prompt_tokens_bounded_estimate=_raw(limit_ctx) + pending_clock_row_tokens({}, task_type="task"),
                                max_completion_tokens=reply or 0)
    admitted = {} if reply else dict(capacity_total_tokens=window, response_reserve_tokens=reserve,
                                     free_tokens=window - reserve - tokens, cause="exact_local_count")
    refused = lmc._refused_candidate(refused_candidate_facts(
        request, **admitted, input_tokens=tokens, context_window_tokens=window))
    remember_size_refusal(SimpleNamespace(accumulated_usage=usage, context_fit_plan=plan, round_idx=limit_ctx.round_idx,
                                          active_model=plan.model), refused, measured=True)
    assert (usage[SIZE_REFUSAL_KEY]["basis"], usage[SIZE_REFUSAL_KEY]["tokens"]) == ("exact_local_count", tokens)
    usage["_context_measurement_density"] = refused_request_density(usage, refused, SimpleNamespace(
        route_fp=plan.route_fp, round_id=physical.round_id))
    assert usage["_context_measurement_density"] == tokens / request.prompt_tokens_bounded_estimate
    usage["_context_measurement_basis"] = "refused_input"
    return tokens


def _raw(limit_ctx, rows=None, schemas=None):
    return context_fit.estimate_context_prompt_tokens(
        limit_ctx.messages if rows is None else rows, schemas, provider=limit_ctx.context_fit_plan.provider,
        reasoning_effort="high")


def _declined(limit_ctx, tools, events):
    """The renewal declined in this round: nothing published, the frame named for the round's own terminal."""
    from ouroboros.context_renewal import renew_after_refusal

    before, published = json.loads(json.dumps(limit_ctx.messages)), list(events)
    limit_ctx.accumulated_usage.pop("_context_refusal_frame", None)
    declined = renew_after_refusal(limit_ctx, tools) is False
    return (declined and limit_ctx.messages == before and events == published
            and bool(limit_ctx.accumulated_usage["_context_refusal_frame"]))


def _renewed(limit_ctx, tools, events):
    """One renewal published a strictly smaller view that keeps no tool row; its event's record."""
    from ouroboros.context_renewal import renew_after_refusal

    before, published = _raw(limit_ctx), len(events)
    assert renew_after_refusal(limit_ctx, tools) is True
    assert _raw(limit_ctx) < before and not any(row["role"] == "tool" for row in limit_ctx.messages)
    assert [event["checkpoint_kind"] for event in events[published:]] == ["context_view_renewed"]
    assert REQUIRED_BOOK_UNFIT_KEY not in limit_ctx.accumulated_usage
    return events[-1]


def _served(monkeypatch, tokens, *, window):
    """The built-in server as a renewal's count reaches it; ``tokens(payload)`` is its exact count. The payloads seen."""
    seen = []
    _instance(monkeypatch, _exact(lambda payload: seen.append(payload) or tokens(payload), window=window), window=window)
    return seen


def _payload_tokens(payload):
    return context_fit.estimate_context_prompt_tokens(payload["messages"], payload.get("tools"), provider="local")


def _counted_once_each(seen):
    """How many candidates the built-in server counted for one renewal, none twice and within its bound."""
    from ouroboros.context_renewal import RENEWAL_COUNTS

    shown = [json.dumps(payload["messages"], sort_keys=True) for payload in seen]
    assert len(set(shown)) == len(shown) <= RENEWAL_COUNTS
    return len(shown)


def _checkpoints(root, task_id="t"):
    """The names of the renewal inputs task ``t`` retains under ``root``: loose ``context_checkpoints`` handles or rows
    of its ``sources.sqlite``, where they are written now."""
    from tests._source_store_helpers import list_retained_sources

    return list_retained_sources(root, task_id)


def test_a_renewal_whose_seed_still_cannot_fit_declines_instead_of_spinning(tmp_path, monkeypatch):
    """A seed strictly smaller than the refused view, which a known window still cannot hold: no cut spends the core
    row that overflows it. The next round would refuse that seed before sending it, so this round ends with its named
    size refusal instead of opening another round without a model call, and retains no input for a record no view
    carries."""
    from ouroboros.context_renewal import _prepare_renewal_view

    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(20_000), *_exchange(2_000)], capacity=20_000)
    seed, record, checkpoint = _prepare_renewal_view(limit_ctx.messages, observation=None, usable_input=19_000,
                                                     measure=lambda rows: _raw(limit_ctx, rows))  # the selection alone
    assert record and checkpoint and 19_000 < _raw(limit_ctx, seed) < _raw(limit_ctx)  # it shrinks, not enough
    assert _declined(limit_ctx, tools, events) and not events
    assert REQUIRED_BOOK_UNFIT_KEY not in limit_ctx.accumulated_usage
    assert not _checkpoints(tmp_path)  # the decline wrote none in the round's own task root


@pytest.mark.parametrize("capacity,book,density,renews", [
    (None, 0, 1.0, True),  # nothing proves the smaller seed cannot fit
    (20_000, 5_000, 1.0, False),  # the view without the handbook overflows too: not the handbook's refusal
    (28_000, 5_000, 1.0, True),  # the seed without the handbook fits, beside it the window overflows
    (28_000, 0, 1.0, True),
    (28_000, 0, 1.31, False),  # the same seed at a route witness's density, the next round's too; no instance counts
], ids=["unknown-window", "book-and-ordinary-overflow", "only-the-book-overflows", "fits", "witness-density"])
def test_a_renewal_publishes_the_seed_its_known_window_holds_without_the_handbook(
        tmp_path, monkeypatch, capacity, book, density, renews):
    plan = _real_plan(window=capacity, book_chars=4 * book)  # the handbook the next round's plan adds
    book = required_book_addition(plan, "low") if book else 0
    if density > 1:  # the route's witness at the seed's size: what the next round's admission reads
        ce.record_token_density(tmp_path, plan.model, prompt_chars=80_000, prompt_tokens=26_200, route_fp=plan.route_fp,
                                basis=ce.MAIN_DENSITY_BASIS, view_kind=plan.view_kind, tokenizer=plan.density_scope)
    core = 20_000 + 4 * book // 5  # ``book`` tokens of the kept text are the handbook's
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(core), *_exchange(8_000)],
                                             capacity=capacity, book=book, density=density, plan=plan)
    limit_ctx.accumulated_usage["_context_measurement_basis"] = "fresh_route_usage" if density > 1 else "cold_estimate"
    counted = _served(monkeypatch, lambda _payload: 1, window=capacity or 1)
    if renews:
        _renewed(limit_ctx, tools, events)
        assert not book or _raw(limit_ctx) - book + 1_000 <= capacity < _raw(limit_ctx) + 1_000
    else:
        assert _declined(limit_ctx, tools, events) and REQUIRED_BOOK_UNFIT_KEY not in limit_ctx.accumulated_usage
    assert not counted  # the built-in server counts only its own route


@pytest.mark.parametrize("core,anchored,renews", [(20_000, False, True), (24_000, False, False), (20_000, True, False)],
                         ids=["fits-the-next-basis", "irreducible-frame", "anchored-overflow"])
def test_a_refused_density_prices_the_seed_as_the_next_round_admits_it(tmp_path, monkeypatch, core, anchored, renews):
    """The 1.31 that sized this round is the refused request's own (``refused_input``); the next round's admission no
    longer reads it and prices the seed at its ordinary basis: this conversation's anchor where one stands, else the
    route's start density. A seed that basis holds goes out, and the next refusal of it, nothing left to renew, ends
    there; a frame no basis holds, or one the anchor prices over the window, ends this round."""
    from ouroboros.context_anchor import INPUT_ANCHOR_KEY, _anchor_model_key

    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(core), *_exchange(8_000)], capacity=28_000,
                                             density=1.31)
    usage = limit_ctx.accumulated_usage
    usage["_context_measurement_basis"] = "refused_input"
    if anchored:  # this conversation's last accepted request: 40 000 tokens for 33 000 estimated
        usage[INPUT_ANCHOR_KEY] = {_anchor_model_key(limit_ctx.context_fit_plan): {
            "input_tokens": 40_000, "estimate_tokens": 33_000, "round": 1, "transcript_tokens": 33_000}}
    assert math.ceil(_raw(limit_ctx, [_kept(core)]) * 1.31) + 1_000 > 28_000  # at the refused density no seed fits
    if renews:
        _renewed(limit_ctx, tools, events)
        assert _raw(limit_ctx) + 1_000 <= 28_000  # the route's cold start density, 1.0, holds it
        assert _declined(limit_ctx, tools, events) and len(events) == 1
    else:
        assert _declined(limit_ctx, tools, events) and not events and not _checkpoints(tmp_path)
    assert REQUIRED_BOOK_UNFIT_KEY not in usage


@pytest.mark.parametrize("core,renews", [(10_000, True), (20_000, False)], ids=["fits-without-it", "overflows-without-it"])
def test_a_renewal_prices_no_catalogue_its_toolless_last_route_withholds(tmp_path, monkeypatch, core, renews):
    """A native Ollama model that takes no tools, with no route after it: its send goes without the catalogue, so the
    renewal and the frame a refusal names are priced without it too."""
    from ouroboros.context_view_facts import largest_parts
    from ouroboros.llm_ollama_policy import native_target_key
    from tests._ollama import TARGET

    monkeypatch.delenv("OUROBOROS_MODEL_FALLBACKS", raising=False)
    monkeypatch.setattr(lmc, "_fallback_route_follows", lambda *_a, **_kw: False)
    ce._store_evidence(tmp_path, "native_protocols", native_target_key(dict(TARGET)),
                       {"protocol": "ollama", "tools": False})
    catalogue = [{"type": "function", "function": {"name": "wide", "description": "schema " * 8_000, "parameters": {}}}]
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [_kept(core), *_exchange(8_000)], capacity=20_000, schemas=catalogue,
        llm=SimpleNamespace(_resolve_remote_target=lambda _model: dict(TARGET)), active_model=TARGET["requested_model"])
    if renews:
        _renewed(limit_ctx, tools, events)
        assert _raw(limit_ctx) + 1_000 <= 20_000 < _raw(limit_ctx, schemas=catalogue) + 1_000
        return
    assert _declined(limit_ctx, tools, events)
    sent, held = (largest_parts(SimpleNamespace(**{**vars(limit_ctx), "tool_schemas": schemas}), measured=False)
                  for schemas in ([], catalogue))
    assert limit_ctx.accumulated_usage["_context_refusal_frame"] == sent != held  # the withheld 14 000 tokens: no part


@pytest.mark.parametrize("counts,renews", [(23_000, True), (26_000, False), (40_000, False)],
                         ids=["count-fits", "reply-does-not", "over-the-window"])
def test_the_built_in_servers_own_count_decides_its_seed(tmp_path, monkeypatch, counts, renews):
    """The refused density says the seed overflows; the instance that will serve it counts it as Main's next send
    carries it: its clock line last, its effort, its work's role, no catalogue where none goes. A seed that count
    holds goes uncut; one it does not, with nothing left to cut, ends this round."""
    from ouroboros.llm import LLMClient
    from ouroboros.send_clock import CLOCK_NOTE_PREFIX

    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [_kept(18_000), *_exchange(4_000)], capacity=32_768, reserve=8_192, density=1.5,
        local=True, tool_schemas=None)
    prepare, asked = LLMClient._prepared_local_candidate, []
    monkeypatch.setattr(LLMClient, "_prepared_local_candidate", lambda self, *args, **kw: asked.append(
        (args, kw)) or prepare(self, *args, **kw))
    seen = _served(monkeypatch, lambda _payload: counts, window=32_768)
    if renews:
        assert "physical_cut" not in _renewed(limit_ctx, tools, events)
        assert math.ceil(_raw(limit_ctx) * 1.5) > 32_768 - 8_192  # the estimate alone would have declined
    else:
        assert _declined(limit_ctx, tools, events) and not events
    [payload], [(args, options)] = seen, asked
    assert str(payload["messages"][-1]["content"]).startswith(CLOCK_NOTE_PREFIX) and not payload.get("tools")
    assert payload["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}  # Main's work at this effort
    assert args[5] == "high" and (options["model_role"], options["alternating"]) == ("main", False)


def _dense_tool_results(payload):
    """The built-in server's count where a tool result costs twice what the estimate says: the refused view's density
    is the tool result's, never the rows a renewal keeps."""
    rows = payload["messages"]
    return _payload_tokens(payload) + _payload_tokens({"messages": [row for row in rows if row.get("role") == "tool"]})


def test_a_seed_the_busy_server_cannot_count_is_not_priced_at_the_refused_views_density(tmp_path, monkeypatch):
    """Review r4 (#5097): this round's refusal counted the view with its dense tool result over the window. Another
    generation then holds the built-in server's one slot, so the renewal cannot count the seed. The refused view's
    density, the tool result's, would price the seed over the window and end the task; it describes that view alone.
    The seed goes uncut to the next round's own check, whose count of it, its preparation's rows included, fits."""
    usable = 32_768 - 8_192
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(16_000), *_exchange(8_000)],
                                             capacity=32_768, reserve=8_192, local=True)
    seen = _served(monkeypatch, _dense_tool_results, window=32_768)
    told, refused = _filed_local_refusal(limit_ctx, tools), _raw(limit_ctx)
    assert told > usable
    from ouroboros import model_concurrency

    free = model_concurrency._attempt_measurement_slot
    _slot_free_for(monkeypatch, 0)
    event = _renewed(limit_ctx, tools, events)
    assert "physical_cut" not in event and len(seen) == 1  # only the refusal's own count; the seed's try found no slot
    assert math.ceil(_raw(limit_ctx) * told / refused) > usable  # at the refused view's density it would not go
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", free)  # the generation ended: the next
    # round's admission counts its request
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == 32_768 and 0 < tokens <= usable and len(seen) == 2


def _framed(*, core, book):
    """A plan whose system row holds ``core`` words and, for a task that directly requires it, a handbook of ``book``
    words as the renderer's own block, with the placement that says which block that is."""
    from ouroboros.section_floor import RequiredBookPlacement

    plan = _real_plan(window=32_768)
    blocks = [{"type": "text", "text": text} for text in ("core " * core, "book " * book, "room") if text]
    return replace(plan, low_projection=replace(plan.low_projection, system_content_json=json.dumps(blocks),
                                                book_placement=RequiredBookPlacement(1, None) if book else None))


@pytest.mark.parametrize("book", [0, 4_000], ids=["no-book", "required-book"])
def test_a_count_against_a_wider_window_is_not_this_rounds(tmp_path, monkeypatch, book):
    """The server restarted with a wider window between the refusal and the renewal. Its count proves nothing about the
    window this round measured: no handbook is blamed, a strictly smaller seed goes to its ordinary pre-send check
    once, and a second refusal, with nothing left to renew, ends there."""
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, _exchange(4_000), capacity=32_768, reserve=8_192, density=1.5, book=book * 5 // 4,
        plan=_framed(core=18_000, book=book), local=True)
    _filed_local_refusal(limit_ctx, tools, math.ceil(_raw(limit_ctx) * 1.5))  # in the old window, before the restart
    seen = _served(monkeypatch, _payload_tokens, window=65_536)
    _renewed(limit_ctx, tools, events)
    assert seen and max(map(_payload_tokens, seen)) < 65_536 - 8_192
    assert _declined(limit_ctx, tools, events) and len(events) == 1
    assert REQUIRED_BOOK_UNFIT_KEY not in limit_ctx.accumulated_usage


def test_a_counted_seed_over_its_window_is_cut_at_that_count_not_the_refused_density(tmp_path, monkeypatch):
    """At a stale 2.5 no cut could make this view fit; at the instance's own count one older reply is enough. My
    human's words and the newer reply stay."""
    from ouroboros.context_budget import bound_host_row

    said = bound_host_row("owner_words", "[Message from my human]: " + "keep " * 400)
    older, newer = ({"role": "assistant", "content": f"{name} " + "word " * words}
                    for name, words in (("older", 6_000), ("newer", 200)))
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [_kept(14_000), older, said, newer, *_exchange(4_000)], capacity=32_768, reserve=8_192,
        density=2.5, local=True)
    _served(monkeypatch, lambda payload: math.ceil(_payload_tokens(payload) * 1.05), window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert cut["after_tokens"] <= 32_768 - 8_192 < cut["before_tokens"]
    assert older not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    assert math.ceil(_raw(limit_ctx) * 2.5) > 32_768 - 8_192  # the stale density would still decline


@pytest.mark.parametrize("case", ["strict-template", "cap-zero"])
def test_a_seed_the_built_in_server_cannot_count_gets_one_ordinary_check(tmp_path, monkeypatch, case):
    """No count: a strict template refuses the ordinary copy (the one copy this count asks for; the route's learned
    layout is neither read nor written), or the owner's limit leaves no queue to try. The count this round's refusal
    filed was of the view with its tool exchange and sizes no other rows (review r4). The smaller seed goes out once
    and the next refusal, nothing left to renew, declines."""
    from ouroboros import model_concurrency
    from ouroboros.local_model_server import TEMPLATE_REFUSED

    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [_kept(18_000), *_exchange(4_000)], capacity=32_768, reserve=8_192, density=1.5, local=True)
    _filed_local_refusal(limit_ctx, tools, math.ceil(_raw(limit_ctx) * 1.5))  # the view counted at 1.5 when refused
    asked, slots, attempt = [], [], model_concurrency._attempt_measurement_slot
    refused = {"supported": False, "input_is_exact": False, "reason": TEMPLATE_REFUSED, "process_id": 7}
    _instance(monkeypatch, lambda payload, **_kw: asked.append(payload) or refused, window=32_768)
    monkeypatch.setattr(model_concurrency, "_chosen_cap", lambda: 0 if case == "cap-zero" else None)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", lambda *args: slots.append(args) or attempt(*args))
    monkeypatch.setattr("ouroboros.llm_local.remember_alternating", lambda *_a: pytest.fail("the record was written"))
    _renewed(limit_ctx, tools, events)
    assert (len(slots), len(asked)) == ((0, 0) if case == "cap-zero" else (1, 1))
    assert _declined(limit_ctx, tools, events) and len(events) == 1


def test_a_built_in_handbook_refusal_after_a_renewal_is_named_as_the_handbooks(tmp_path, monkeypatch):
    """Two rounds on one 32 768 window. The first renews: by the instance's count the seed without the handbook fits.
    The second refuses that whole seed, whose denser handbook lifts the refused density until the ordinary view looks
    too large as well. The instance counts that view without the handbook, and it fits: the handbook is what the
    window cannot hold, so the task ends as ``context_capacity``, not as another overflow."""
    from tests.test_provider_unknown_terminal_text import _ctx as _terminal_ctx

    plan = _framed(core=18_600, book=9_600)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, _exchange(4_000), capacity=32_768, reserve=8_192,
                                             plan=plan, local=True)
    usable, usage = 32_768 - 8_192, limit_ctx.accumulated_usage

    def tokens(payload):  # the handbook's text counts 1.25 tokens per estimated one, everything else 1.0
        return _payload_tokens(payload) + (3_000 if "book book" in json.dumps(payload["messages"]) else 0)

    def ordinary(rows):
        return _raw(limit_ctx, [{**rows[0], "content": [rows[0]["content"][0], rows[0]["content"][2]]}, *rows[1:]])

    def refuse_whole_view():  # what the round's own refusal of the view with its handbook leaves in its usage
        whole = _raw(limit_ctx)
        density = (whole + 3_000) / whole
        usage.update({"_context_measurement_density": density, "_context_required_book_tokens":
                      math.ceil(whole * density) - math.ceil(ordinary(limit_ctx.messages) * density)})
        return density

    seen = _served(monkeypatch, tokens, window=32_768)
    refuse_whole_view()
    assert "physical_cut" not in _renewed(limit_ctx, tools, events)
    exact = tokens(seen[-1])
    assert exact <= usable and len(seen) == 2  # the view before it, then the seed, each without the handbook
    density = refuse_whole_view()
    assert math.ceil(ordinary(limit_ctx.messages) * density) > usable  # the inflated estimate blames the whole view
    assert _declined(limit_ctx, tools, events) and usage[REQUIRED_BOOK_UNFIT_KEY] is True and len(seen) == 3
    assert all("book book" not in json.dumps(payload["messages"]) for payload in seen)
    _text, usage, _trace = loop._handle_provider_unavailable(_terminal_ctx(tmp_path, usage), error_kind="context_overflow")
    assert usage["reason_code"] == "context_capacity"


def _cyrillic_counted(payload):
    """A server's count where two Cyrillic letters are a token; other text counts as the fit estimate reads it."""
    return _payload_tokens(payload) + sum("а" <= ch <= "я" for ch in json.dumps(payload["messages"], ensure_ascii=False)) // 4


def test_a_lighter_handbook_does_not_hide_the_view_that_overflows_without_it(tmp_path, monkeypatch):
    """The refused density averages a light handbook into a dense Cyrillic tool result: at that density the view
    without the handbook looks as if it fits, and the handbook would be blamed. The instance counts that view: it
    overflows, so the renewal goes on, and the seed without the tool result fits as counted and goes out uncut."""
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [{"role": "assistant", "content": None, "tool_calls": [CALL]},
                                {"role": "tool", "tool_call_id": "call_1", "content": "слово " * 4_700}],
        capacity=32_768, reserve=8_192, book=12_000, plan=_framed(core=10_400, book=9_600), local=True)
    whole, usable = limit_ctx.messages, 32_768 - 8_192
    ordinary = [{**whole[0], "content": [whole[0]["content"][0], whole[0]["content"][2]]}, *whole[1:]]
    density = _cyrillic_counted({"messages": whole}) / _raw(limit_ctx)  # what the round's refusal measured
    limit_ctx.accumulated_usage["_context_measurement_density"] = density
    assert math.ceil(_raw(limit_ctx, ordinary) * density) <= usable < _cyrillic_counted({"messages": ordinary})
    seen = _served(monkeypatch, _cyrillic_counted, window=32_768)
    assert "physical_cut" not in _renewed(limit_ctx, tools, events)  # and no handbook blamed
    assert len(seen) == 2 and all("book book" not in json.dumps(payload["messages"]) for payload in seen)


def test_a_dense_seed_the_estimate_holds_is_counted_and_ends_its_round(tmp_path, monkeypatch):
    """The refused density averages a dense Cyrillic core with a light tool result: the seed without that result fits
    at it. The instance counts the seed, which overflows with nothing a cut may spend, so this round ends here: no
    view is published and no input is retained for one."""
    dense = {"role": "system", "content": "ядро " * 12_000}
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [dense, *_exchange(12_000)], capacity=32_768,
                                             reserve=8_192, local=True)
    usable, kept = 32_768 - 8_192, limit_ctx.messages[:-2]
    density = _cyrillic_counted({"messages": limit_ctx.messages}) / _raw(limit_ctx)
    limit_ctx.accumulated_usage["_context_measurement_density"] = density
    assert math.ceil((_raw(limit_ctx, kept) + 500) * density) <= usable < _cyrillic_counted({"messages": kept})
    seen = _served(monkeypatch, _cyrillic_counted, window=32_768)
    assert _declined(limit_ctx, tools, events) and not events and not _checkpoints(tmp_path)
    assert len(seen) == 1  # the seed, counted although its estimate fits


@pytest.mark.parametrize("dense", ["older-reply", "newest-words"])
def test_a_cut_recounts_its_cheapest_trial_once_where_a_dense_row_skews_the_seeds_count(tmp_path, monkeypatch, dense):
    """The seed's count spreads a dense Cyrillic reply over every row: at that average even a cut of every unit
    overflows. The next round's admission counts each trial in order, from the least: the cut that spends the dense
    older reply alone fits as counted and goes; my human's earlier words stay. Where the dense text is my human's
    newest words, which no cut spends, every trial overflows as counted and the round ends with nothing retained."""
    from ouroboros.context_budget import bound_host_row

    usable, heavy = 32_768 - 8_192, "слово " * 8_000
    earlier = bound_host_row("owner_words", "[Message from my human]: " + "keep " * 1_600)
    older = {"role": "assistant", "content": "older " + (heavy if dense == "older-reply" else "words " * 8_000)}
    said = bound_host_row("owner_words", "[Message from my human]: " + (heavy if dense == "newest-words" else "keep " * 400))
    newer = {"role": "assistant", "content": "newer " + "word " * 200}
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [_kept(15_000), earlier, older, said, newer, *_exchange(4_000)], capacity=32_768,
        reserve=8_192, density=1.26, local=True)
    seen, count = _served(monkeypatch, _cyrillic_dense([]), window=32_768), _cyrillic_dense([])
    if dense == "newest-words":
        assert _declined(limit_ctx, tools, events) and not events and not _checkpoints(tmp_path)
        assert len(seen) == 3  # the seed, then each cut in order: the older reply, then my human's earlier words too
        return
    rows = limit_ctx.messages[:-2]
    protected = [row for row in rows if row is not earlier and row is not older]
    assert math.ceil(_raw(limit_ctx, protected) * count({"messages": rows}) / _raw(limit_ctx, rows)) > usable
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert older not in limit_ctx.messages and all(row in limit_ctx.messages for row in (earlier, said, newer))
    assert cut["after_tokens"] <= usable and len(seen) == 2  # the seed, then the least cut, which went


def test_a_view_nothing_renews_is_cut_at_the_count_its_handbook_check_took(tmp_path, monkeypatch):
    """No tool row leaves, so nothing renews, and the refused density, which a light handbook averages down, says the
    view without the handbook fits. The instance's count of that view, taken to judge the handbook, overflows: no
    handbook is blamed, and the cut runs at that count and spends the dense older reply; my human's words and the newer
    reply stay, the cut counted before it goes."""
    from ouroboros.context_budget import bound_host_row

    said = bound_host_row("owner_words", "[Message from my human]: " + "keep " * 400)
    older, newer = ({"role": "assistant", "content": f"{name} " + text}
                    for name, text in (("older", "слово " * 4_400), ("newer", "word " * 200)))
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [older, said, newer], capacity=32_768, reserve=8_192, book=10_000,
        plan=_framed(core=10_000, book=8_000), local=True)
    whole, usable = limit_ctx.messages, 32_768 - 8_192
    ordinary = [{**whole[0], "content": [whole[0]["content"][0], whole[0]["content"][2]]}, *whole[1:]]
    density = _cyrillic_counted({"messages": whole}) / _raw(limit_ctx)  # what the round's refusal measured
    limit_ctx.accumulated_usage["_context_measurement_density"] = density
    assert math.ceil(_raw(limit_ctx, ordinary) * density) <= usable < _cyrillic_counted({"messages": ordinary})
    seen = _served(monkeypatch, _cyrillic_counted, window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]  # and no handbook blamed
    assert older not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    assert cut["after_tokens"] <= usable < cut["before_tokens"] and len(seen) == 2  # the view, then the cut that goes
    assert not any("book book" in json.dumps(payload["messages"]) for payload in seen)


def test_a_recounted_cut_stays_below_the_view_it_cuts(tmp_path, monkeypatch):
    """A short reply before a dense Cyrillic one, and nothing to renew. At the refused density even a cut of both
    overflows; at the rest's own density the uncut view, and a cut of the short reply alone that its record outweighs,
    both look as if they fit. Only a cut below the view it cuts is a cut: the short reply's alone is none and is never
    counted (review r3), both replies leave as counted, and the one input kept is the one the published record names."""
    from ouroboros.context_budget import bound_host_row

    usable, short = 32_768 - 8_192, {"role": "assistant", "content": "ok"}
    dense = {"role": "assistant", "content": "слово " * 3_000}
    said = bound_host_row("owner_words", "[Message from my human]: " + "keep " * 400)
    newer = {"role": "assistant", "content": "newer " + "word " * 200}
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(14_400), short, dense, said, newer],
                                             capacity=32_768, reserve=8_192, density=1.5, local=True)
    count, rows = _cyrillic_dense([]), limit_ctx.messages
    rest = [row for row in rows if row is not short and row is not dense]
    at_rest = count({"messages": rest}) / _raw(limit_ctx, rest)  # the rest's own density, about what the recount finds
    assert math.ceil(_raw(limit_ctx, rest) * 1.5) > usable  # no cut fits at the refused density
    # At that density the uncut view looks as if it fits even with a cut record added; as counted it overflows.
    assert math.ceil((_raw(limit_ctx) + 300) * at_rest) <= usable < count({"messages": rows})
    seen = _served(monkeypatch, _cyrillic_dense([]), window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert short not in limit_ctx.messages and dense not in limit_ctx.messages
    assert said in limit_ctx.messages and newer in limit_ctx.messages and len(cut["positions"]) == 2
    [kept] = _checkpoints(tmp_path)  # the cut's input, which its published record names, and no other
    assert cut["source"]["path"].endswith("/" + kept) and _counted_once_each(seen) == 2  # the view, then both out


def test_a_recounted_cut_counts_the_cheaper_cut_it_proposes(tmp_path, monkeypatch):
    """A substantial older reply in plain text, then a dense Cyrillic one, and nothing to renew. At the refused density
    no cut fits; the recount of the cheapest cut (both replies out) prices the rest at their own light density, where a
    cut of the plain reply alone looks as if it fits. As counted, the dense reply it keeps still overflows: that cut is
    counted before it goes, does not go, and both replies leave, as the recount showed fits; my human's words stay."""
    from ouroboros.context_budget import bound_host_row

    usable = 32_768 - 8_192
    plain = {"role": "assistant", "content": "older " + "words " * 2_000}
    dense = {"role": "assistant", "content": "слово " * 2_600}
    said = bound_host_row("owner_words", "[Message from my human]: " + "keep " * 400)
    newer = {"role": "assistant", "content": "newer " + "word " * 200}
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(15_000), plain, dense, said, newer],
                                             capacity=32_768, reserve=8_192, density=1.5, local=True)
    count, rows = _cyrillic_dense([]), limit_ctx.messages
    rest = [row for row in rows if row is not plain and row is not dense]
    at_rest = count({"messages": rest}) / _raw(limit_ctx, rest)  # about the density the recount finds
    assert math.ceil(_raw(limit_ctx, rest) * 1.5) > usable  # no cut fits at the refused density
    kept_dense = [row for row in rows if row is not plain]
    # At the rest's density the cut of the plain reply alone looks as if it fits; as counted it overflows.
    assert math.ceil((_raw(limit_ctx, kept_dense) + 300) * at_rest) <= usable < count({"messages": kept_dense})
    seen = _served(monkeypatch, _cyrillic_dense([]), window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert count({"messages": limit_ctx.messages}) <= usable  # the published view fits as counted
    assert plain not in limit_ctx.messages and dense not in limit_ctx.messages
    assert all(row in limit_ctx.messages for row in (said, newer)) and len(cut["positions"]) == 2
    assert cut["after_tokens"] <= usable < cut["before_tokens"] and _counted_once_each(seen) == 3  # view, both, one
    [kept] = _checkpoints(tmp_path)
    assert cut["source"]["path"].endswith("/" + kept)


def test_the_first_cut_a_search_proposes_is_counted_before_it_goes(tmp_path, monkeypatch):
    """Nothing renews, and at the refused density a cut of the older plain reply alone fits. The dense Cyrillic reply it
    keeps overflows as counted: that cut does not go uncounted, the search at its count proposes both replies, and that
    counted cut goes; my human's words stay."""
    from ouroboros.context_budget import bound_host_row

    usable = 32_768 - 8_192
    plain = {"role": "assistant", "content": "older " + "words " * 3_000}
    dense = {"role": "assistant", "content": "слово " * 4_000}
    said = bound_host_row("owner_words", "[Message from my human]: " + "keep " * 400)
    newer = {"role": "assistant", "content": "newer " + "word " * 200}
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(12_000), plain, dense, said, newer],
                                             capacity=32_768, reserve=8_192, local=True)
    count, rows = _cyrillic_dense([]), limit_ctx.messages
    kept_dense = [row for row in rows if row is not plain]
    assert _raw(limit_ctx) > usable  # the refused view, at the refused density
    assert _raw(limit_ctx, kept_dense) + 300 <= usable < count({"messages": kept_dense})  # fits as estimated, not counted
    seen = _served(monkeypatch, _cyrillic_dense([]), window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert count({"messages": limit_ctx.messages}) <= usable  # the published view fits as counted
    assert plain not in limit_ctx.messages and dense not in limit_ctx.messages
    assert all(row in limit_ctx.messages for row in (said, newer)) and len(cut["positions"]) == 2
    assert cut["after_tokens"] <= usable < cut["before_tokens"] and _counted_once_each(seen) == 3  # view, both, one
    [kept] = _checkpoints(tmp_path)
    assert cut["source"]["path"].endswith("/" + kept)


def _refused_at(tmp_path, monkeypatch, rows, density=1.31, **route):
    """A remote round refused at its own request's density (``refused_input``), window 28 000 and reserve 1 000."""
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, rows, capacity=28_000, density=density, **route)
    limit_ctx.accumulated_usage["_context_measurement_basis"] = "refused_input"
    return limit_ctx, tools, events


def _next_request(limit_ctx, tools, rows=None, *, counted=False):
    """The next round's request with ``rows`` (else the view the renewal left), sealed as a published view is, then
    prepared as ``_dispatch_round_model`` prepares a send: ``append_context_facts``, then ``_measure_round_main_fit``.
    ``(raw input, the size its physical admission takes)``: that measurement's density on its estimate with the clock
    line (``main_context_fit_refusal``). ``counted``: instead the built-in server's exact ``(input, window)`` of that
    request as Main sends it, the count its pre-send admission takes; nothing is generated."""
    import copy

    from ouroboros.loop_messages import append_context_facts
    from ouroboros.send_clock import pending_clock_row_tokens

    tool_ctx, plan = copy.copy(tools._ctx), limit_ctx.context_fit_plan
    ctx = loop._RoundModelCallContext(
        llm=SimpleNamespace(), messages=copy.deepcopy(limit_ctx.messages if rows is None else rows),
        tools=SimpleNamespace(_ctx=tool_ctx), context_fit_plan=plan, active_model=plan.model,
        tool_schemas=list(limit_ctx.tool_schemas), active_effort="high", max_retries=1, drive_logs=limit_ctx.drive_logs,
        task_id="t", round_idx=limit_ctx.round_idx + 1, event_queue=None,
        accumulated_usage=dict(limit_ctx.accumulated_usage), task_type="task",
        active_use_local=limit_ctx.active_use_local, active_context_mode="low", drive_root=limit_ctx.drive_root)
    tool_ctx.messages = ctx.messages
    loop.seal_task_transcript(ctx.messages)  # ``publish_reclaimed_transcript`` seals the view it publishes
    append_context_facts(ctx)
    if counted:
        from ouroboros.context_renewal import _measure_local_seed
        return _measure_local_seed(limit_ctx, tools, plan, ctx.messages, list(limit_ctx.tool_schemas))
    fit = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    clock = pending_clock_row_tokens({}, task_type="task")
    return fit.raw_input_tokens, math.ceil((fit.raw_input_tokens + clock) * fit.measurement_density)


def _witness(limit_ctx, root, size, density=1.31):
    """A fresh main-density witness of this route: a request of ``size`` estimated tokens, ``density`` tokens each."""
    plan = limit_ctx.context_fit_plan
    ce.record_token_density(root, plan.model, prompt_chars=4 * size, route_fp=plan.route_fp,
                            prompt_tokens=round(size * density), basis=ce.MAIN_DENSITY_BASIS, view_kind=plan.view_kind,
                            tokenizer=plan.density_scope)


@pytest.mark.parametrize("witness,renews,judged", [
    (lambda cold, _warm: 2 * cold, False, "cold"), (lambda cold, _warm: 2 * cold + 1, True, "cold"),
    (lambda cold, _warm: cold, False, "warm"),
    (lambda _cold, warm: -(-warm // 2), False, "warm"), (lambda _cold, warm: -(-warm // 2) - 1, True, "warm"),
], ids=["upper-edge", "past-upper-edge", "same-size", "lower-edge", "below-lower-edge"])
def test_a_renewed_seed_is_priced_at_the_band_its_own_request_reads(tmp_path, monkeypatch, witness, renews, judged):
    """Reviews r2 and r3 (#5097): the next round's admission prices its request, the seed with the rows that round's
    own preparation adds, at the route's witness only within 0.5x..2x of that request's size (``admission_price``,
    the one ``measure_main_fit`` reads); past either edge it is cold. That round's facts row names the measurement it
    took of the view before it, so a witness that view reads changes the request by a few tokens (``warm``) from one
    no witness reaches (``cold``). Nothing here may be cut: the renewal publishes exactly where that round, prepared as
    it prepares a send, admits its request, and declines where it does not. An edge is read from the request it judges
    (``judged``): an upper one from the request no witness reaches, whose facts row a witness past twice the bare seed
    misses too, a lower one from the request that reads it. Each witness reads exactly 2 tokens each whatever its size:
    a density rounded from its own size (``round(size * 1.31) / size``) moves that row's figures, its largest parts
    among them, and with them the request."""
    from ouroboros.context_renewal import _prepare_renewal_view

    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, [_kept(20_000), *_exchange(8_000)])
    seed = _prepare_renewal_view(limit_ctx.messages, observation=None, usable_input=27_000, density=1.31,
                                 measure=lambda rows: math.ceil(_raw(limit_ctx, rows) * 1.31))[0]
    cold = _next_request(limit_ctx, tools, seed)[0]  # the band is read at that request's size, not the bare seed's
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path / "aside")
    _witness(limit_ctx, tmp_path / "aside", cold, density=2)
    warm = _next_request(limit_ctx, tools, seed)[0]
    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    assert _raw(limit_ctx, seed) < min(warm, cold) and warm != cold
    _witness(limit_ctx, tmp_path, witness(cold, warm), density=2)
    assert _next_request(limit_ctx, tools, seed)[0] == {"cold": cold, "warm": warm}[judged]
    assert (_next_request(limit_ctx, tools, seed)[1] + 1_000 <= 28_000) is renews
    if renews:
        _renewed(limit_ctx, tools, events)
        assert [row["content"] for row in limit_ctx.messages] == [row["content"] for row in seed]  # that seed went
        assert _next_request(limit_ctx, tools)[1] + 1_000 <= 28_000  # and the next round admits it
    else:
        assert _declined(limit_ctx, tools, events) and not events and not _checkpoints(tmp_path)


def _owner_said(words=400):
    from ouroboros.context_budget import bound_host_row

    return bound_host_row("owner_words", "[Message from my human]: " + "keep " * words)


def _older_and_owner(core=16_500):
    """A seed the next round's price overflows by about one older reply: that reply, then my human's words."""
    older = {"role": "assistant", "content": "older " + "words " * 4_600}
    return older, _owner_said(), [_kept(core), older, _owner_said(), *_exchange(8_000)]


def test_a_renewed_seed_is_cut_only_as_far_as_the_next_rounds_price_needs(tmp_path, monkeypatch):
    """Review r2 (#5097): the renewed seed overflows the next round's cold price by an older reply; cutting it alone
    fits there, while at the refused request's 1.31 it would not. The cut is priced as that round admits it: the
    reply leaves, my human's words stay, and both the renewal's and the cut's inputs are kept."""
    older, said, rows = _older_and_owner()
    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, rows)
    rest = [row for row in rows if row is not older and row["role"] != "tool" and not row.get("tool_calls")]
    assert _raw(limit_ctx, rest) + 1_300 <= 28_000 < math.ceil(_raw(limit_ctx, rest) * 1.31) + 1_000
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert older not in limit_ctx.messages and said in limit_ctx.messages and len(cut["positions"]) == 1
    assert _raw(limit_ctx) + 1_000 <= 28_000 < cut["before_tokens"] + 1_000 and len(_checkpoints(tmp_path)) == 2


@pytest.mark.parametrize("failure", ["second-write", "wrong-reference"])
def test_a_renewal_whose_inputs_are_not_kept_exactly_publishes_nothing(tmp_path, monkeypatch, failure):
    """Both records a renewed and cut view names are written once that whole view is chosen, each write returning the
    content-addressed ref its record names; the write stores those bytes under their digest or raises, so nothing is
    read back here. A write that fails part way, or one that returns another ref than the record names, publishes
    nothing; the file written before stays, its content-addressed name holding only its own bytes."""
    from ouroboros import artifacts

    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, _older_and_owner()[2])
    store, wrote = artifacts.store_actor_source_bytes, []

    def stored(*args, **kwargs):
        wrote.append((kwargs["source_id"], kwargs["data"]))
        if failure == "second-write" and len(wrote) == 2:
            raise OSError("disk full")
        ref = store(*args, **kwargs)
        if failure == "wrong-reference" and len(wrote) == 2:  # the reference of other bytes, not these
            other = "0" * 64
            return {**ref, "sha256": other, "path": ref["path"].rsplit("-", 1)[0] + f"-{other}.json"}
        return ref

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", stored)
    assert _declined(limit_ctx, tools, events) and not events and len(wrote) == 2
    kept = _checkpoints(tmp_path)
    assert len(kept) == (1 if failure == "second-write" else 2)
    first = artifacts.actor_source_reference(category="context_checkpoints", source_id=wrote[0][0],
                                             data=wrote[0][1], extension="json")
    assert artifacts.read_actor_source_bytes(tmp_path, "t", first) == wrote[0][1]  # its own bytes, still readable


def test_a_published_renewal_keeps_both_checkpoints_readable_through_the_refs_their_records_name(tmp_path,
                                                                                                  monkeypatch):
    """The contract's other half: both writes succeed and the view goes out, and each record names the ref that reads
    back the exact bytes that view was priced from — the whole refused view for the renewal, the renewed seed (its
    renewal record in place of the tool exchange) for the cut."""
    import hashlib

    from ouroboros import artifacts
    from ouroboros.context_renewal import RENEWAL_RECORD_NAME

    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, _older_and_owner()[2])
    store, wrote = artifacts.store_actor_source_bytes, []
    monkeypatch.setattr(artifacts, "store_actor_source_bytes",
                        lambda *args, **kwargs: wrote.append((kwargs["source_id"], kwargs["data"]))
                        or store(*args, **kwargs))
    event = _renewed(limit_ctx, tools, events)
    kept = _checkpoints(tmp_path)
    assert len(wrote) == len(kept) == 2
    for (source_id, data), ref in zip(wrote, (event["source"], event["physical_cut"]["source"])):
        assert source_id == hashlib.sha256(data).hexdigest()  # content-addressed: the ref names these bytes
        assert artifacts.read_actor_source_bytes(tmp_path, "t", ref) == data
    assert {event["source"]["path"].rsplit("/", 1)[-1],
            event["physical_cut"]["source"]["path"].rsplit("/", 1)[-1]} == set(kept)
    whole, seed = (json.loads(data) for _source_id, data in wrote)
    assert any(row.get("role") == "tool" for row in whole) and not any(row.get("role") == "tool" for row in seed)
    assert any(row.get("_host_context_kind") == RENEWAL_RECORD_NAME for row in seed)


def test_the_cut_that_goes_is_the_least_one_its_count_holds(tmp_path, monkeypatch):
    """Review r2 (#5097): nothing renews, and the estimate lets two of three dense Cyrillic replies stay, which the
    built-in server counts over the window. The cut of every unit that may go is counted first and fits; the search
    on counts then finds the least cut a count holds, two replies, and that one goes, never the cut of all three or
    one only estimated; my human's words stay."""
    usable = 32_768 - 8_192
    dense = [{"role": "assistant", "content": f"слово{n} " * 1_400} for n in range(3)]
    said, newer = _owner_said(), {"role": "assistant", "content": "newer " + "word " * 200}
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(13_600), *dense, said, newer],
                                             capacity=32_768, reserve=8_192, local=True)
    count, rows = _cyrillic_dense([]), limit_ctx.messages
    assert _raw(limit_ctx, [row for row in rows if row is not dense[0]]) + 300 <= usable  # one out, as estimated
    assert count({"messages": [row for row in rows if row is not dense[0]]}) > usable  # as counted it does not
    seen = _served(monkeypatch, _cyrillic_dense([]), window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert count({"messages": limit_ctx.messages}) <= cut["after_tokens"] <= usable  # as the server counted it
    assert dense[0] not in limit_ctx.messages and dense[1] not in limit_ctx.messages and dense[2] in limit_ctx.messages
    assert said in limit_ctx.messages and len(cut["positions"]) == 2 and _counted_once_each(seen) <= 6


@pytest.mark.parametrize("server,renews", [("counts-only-the-view", True), ("counts-every-cut-over", False)])
def test_an_uncounted_cut_is_no_measured_impossibility(tmp_path, monkeypatch, server, renews):
    """Review r2 (#5097): the built-in server counted the view over its window. A cut it then cannot count proves
    nothing: the estimate proposes the cut, as for any route, and the next round's own check takes it. A cut of every
    unit it counts over the window is measured impossible: nothing goes and the round ends with its named refusal."""
    from ouroboros.local_model_server import input_fingerprint

    usable, plain = 32_768 - 8_192, {"role": "assistant", "content": "older " + "words " * 3_000}
    rows = [_kept(6_000 if renews else 30_000), plain, _owner_said(),
            {"role": "assistant", "content": "newer " + "word " * 200}]
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, rows, capacity=32_768, reserve=8_192, local=True,
                                             density=2.0)  # the refusal's own exact count, as the server counts
    assert math.ceil(_raw(limit_ctx) * 2) > usable
    seen = []

    def measure(payload, **_kw):
        seen.append(payload)
        if renews and len(seen) > 1:
            return {"supported": False}
        return {"supported": True, "input_is_exact": True, "input_tokens": 2 * _payload_tokens(payload),
                "context_window": 32_768, "process_id": 7, "native_input_sha256": input_fingerprint(payload),
                "output_limit_enforced": True, "reasoning_included_in_limit": True}
    _instance(monkeypatch, measure, window=32_768)
    if renews:
        cut = _renewed(limit_ctx, tools, events)["physical_cut"]
        assert plain not in limit_ctx.messages and cut["after_tokens"] <= usable  # proposed at the refusal's density
        # The receipt the record carries: the view's size is the server's own count, nothing estimated added to it;
        # the cut it never counted is the estimator's proposal for that round's check.
        assert cut["counted"] == ["before_tokens"] and cut["before_tokens"] == 2 * _payload_tokens(seen[0])
    else:
        assert _declined(limit_ctx, tools, events) and not events and not _checkpoints(tmp_path)
    assert 2 <= _counted_once_each(seen) <= 3  # the view and the cut of every unit; an unanswered try is not repeated


@pytest.mark.parametrize("capacity", [4_910, 4_665])
def test_a_floor_that_lists_a_record_costs_more_than_a_cheaper_ordered_cut(tmp_path, monkeypatch, capacity):
    """Review r3 (#5097): the cut of every unit spends the concluded record too, and its decision list's header with
    the record's per-position naming cost more than that record's own words save, so that floor counts over the
    window. The ordered search runs on the counts as well: the mind's prose alone fits as counted, keeps the record
    whole (its list never paid) and saves my human's early row, and both sizes the published record names are the
    server's counts. Before this change the floor's own count read as a measured impossibility and nothing went out.
    The server counts each request as the next round sends it, with the rows its own preparation adds (its facts row,
    about 240 tokens). In the 4 665 window r3 tried, the prose cut fits only without them, so that round would refuse
    it again: nothing fits, and this round declines at once instead of publishing it."""
    from ouroboros import review_history_view as view
    from ouroboros.context_budget import bound_host_row
    from ouroboros.review_resident_rows import (LIST_HEADING, REVIEW_CONTEXT_INDEX_KEY, _listed_envelope,
                                                _review_index_identity)
    from tests.test_review_index_row import ENDED, concluded_history

    _history, mandatory = concluded_history(scale=24)
    mandatory = {key: value for key, value in mandatory.items() if key != "concluded"}
    mandatory["concluded"] = {"rec-1": dict(ENDED)}
    rows = [{"role": "system", "content": "Required core."}, {"role": "user", "content": "Assignment."},
            bound_host_row("owner_words", "Early owner row: keep the staging copy."),
            *view._change_rows(mandatory, "density-task"),
            {"role": "assistant", "content": "word " * 300},
            bound_host_row("owner_words", "Newest owner turn: go on."),
            {"role": "assistant", "content": "Current tail."}]
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, rows, capacity=capacity, reserve=1_000, local=True)
    prose_at = next(i for i, row in enumerate(limit_ctx.messages)
                    if row.get("role") == "assistant" and row["content"] == "word " * 300)
    owner = next(row for row in limit_ctx.messages if "Early owner row" in row.get("content", ""))
    record = next(row for row in limit_ctx.messages if _review_index_identity(row) == ("commit", "record:rec-1"))
    added, usable = _next_request(limit_ctx, tools)[0] - _raw(limit_ctx), capacity - 1_000  # the next round's rows
    seen = _served(monkeypatch, _payload_tokens, window=capacity)
    if capacity == 4_665:
        assert _declined(limit_ctx, tools, events) and not events and not _checkpoints(tmp_path)
        assert all(_payload_tokens(payload) > usable for payload in seen)  # every trial, as that round sends it
        prose = [payload for payload in seen
                 if not any(row.get("content") == "word " * 300 for row in payload["messages"])
                 and not any(str(row.get("content")).startswith(LIST_HEADING) for row in payload["messages"])]
        assert prose and all(_payload_tokens(payload) - added <= usable for payload in prose)  # fits only without them
        return
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert cut["positions"] == [prose_at] and "listed_positions" not in cut
    assert owner in limit_ctx.messages and record in limit_ctx.messages  # the early row saved, the record whole
    assert not any(_listed_envelope(row.get(REVIEW_CONTEXT_INDEX_KEY)) for row in limit_ctx.messages)
    # Both sizes are the server's counts of the requests the next round sends, its own rows included.
    assert cut["counted"] == ["before_tokens", "after_tokens"] and cut["before_tokens"] == _payload_tokens(seen[0])
    assert cut["after_tokens"] <= usable < cut["before_tokens"]
    assert _next_request(limit_ctx, tools)[1] + 1_000 <= capacity  # the next round admits it, its own rows included
    # The trials that pay the record's list (the floor, and the record's own): counted over the window, they proved
    # nothing about the cheaper candidate that went — the prepared candidate keeps only its words, so the list is
    # named by its heading.
    listed = [payload for payload in seen
              if any(isinstance(row.get("content"), str) and row["content"].startswith(LIST_HEADING)
                     for row in payload["messages"])]
    assert listed and all(_payload_tokens(payload) > usable for payload in listed)
    _counted_once_each(seen)  # each trial counted once, never twice, within the renewal's own bound


def test_an_estimated_fit_the_local_instance_counts_over_cuts_the_dense_older_reply(tmp_path, monkeypatch):
    """Review r3 (#5097): nothing renews, and the ordinary estimate holds the whole view, so a renewal that trusted it
    would publish the view untouched to be refused again. The instance that will serve it counts the dense older reply
    over the window: the cut asks for that count, runs at it and spends the dense reply alone; my human's words and
    the newer reply stay, and both sizes the published record names are the server's counts."""
    usable = 32_768 - 8_192
    dense = {"role": "assistant", "content": "слово " * 3_000}
    said, newer = _owner_said(), {"role": "assistant", "content": "newer " + "word " * 200}
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(14_000), dense, said, newer],
                                             capacity=32_768, reserve=8_192, local=True)
    count = _cyrillic_dense([])
    assert _raw(limit_ctx) + 1_500 <= usable < count({"messages": limit_ctx.messages})  # fits as estimated, not counted
    seen = _served(monkeypatch, count, window=32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert count({"messages": limit_ctx.messages}) <= usable  # the published view fits as counted
    assert dense not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    assert cut["counted"] == ["before_tokens", "after_tokens"] and cut["after_tokens"] <= usable < cut["before_tokens"]
    # The newest owner turn and the current exchange are not spendable: the dense older reply is the one unit, so the
    # server counted the view, then the cut that went.
    assert _counted_once_each(seen) == 2


def _reply(name, words, word="words"):
    return {"role": "assistant", "content": f"{name} " + f"{word} " * words}


@pytest.mark.parametrize("earlier", [False, True], ids=["two-replies", "replies-then-earlier-words"])
def test_a_cut_across_a_witness_band_is_the_least_one_the_next_round_admits(tmp_path, monkeypatch, earlier):
    """Review r3 (#5097): the route's 12 000-token witness at 1.5 prices a request of 6 000 to 24 000 tokens at that
    density, a larger one cold. The renewed seed overflows cold; without its oldest reply it fits cold, while without
    the next reply too it falls inside the band and overflows there, so a smaller cut is not always cheaper. A search
    that assumed it was declined with two replies, and with more replies and my human's earlier words before them it
    went past the band to spend those words. The cut that goes is the least one the next round, prepared as it
    prepares a send, admits: the oldest reply alone."""
    first, said = _reply("first", 3_330), _owner_said()
    later = [_reply("second", 2_330), _reply("third", 2_330)] if earlier else [_reply("second", 2_660)]
    words = [_owner_said(1_575)] if earlier else []
    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, [
        _kept(12_650 if earlier else 16_600), *words, first, *later, said, *_exchange(8_000)])
    _witness(limit_ctx, tmp_path, 12_000, density=1.5)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    view = limit_ctx.messages
    assert first not in view and all(row in view for row in (*words, *later, said)) and len(cut["positions"]) == 1
    assert _next_request(limit_ctx, tools)[1] + 1_000 <= 28_000  # the next round admits it
    assert _next_request(limit_ctx, tools, [row for row in view if row is not later[0]])[1] + 1_000 > 28_000  # in band
    if earlier:  # what the search took before: my human's words with every reply, back under the band
        rest = [row for row in view if all(row is not other for other in (*later, *words))]
        assert _next_request(limit_ctx, tools, rest)[1] + 1_000 <= 28_000


def test_a_direct_remote_cut_is_priced_as_the_next_round_admits_it(tmp_path, monkeypatch):
    """Review r3 (#5097): no tool exchange renews, so the cut works on the refused view itself. That view keeps the
    refused request's 1.31; a cut is a new request, which the next round prices as it admits it, here cold. At 1.31
    even the cut of the older reply overflows, and the round ended; priced as that round admits it, the cut fits: the
    older reply leaves, my human's words and the newer reply stay. The record's sizes are that round's own, the cut's
    the very request it prepares once the cut is published (its facts row written after the rewrite)."""
    older, said, newer = _reply("older", 2_660), _owner_said(), _reply("newer", 200, "word")
    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, [_kept(17_800), older, said, newer])
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert older not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    size = _next_request(limit_ctx, tools)
    assert size[1] + 1_000 <= 28_000 < math.ceil(size[0] * 1.31) + 1_000
    assert cut["after_tokens"] == size[1] < 28_000 - 1_000 < cut["before_tokens"]


@pytest.mark.parametrize("changed", ["window", "rows"])
def test_a_cut_is_sized_in_the_window_its_count_names(tmp_path, monkeypatch, changed):
    """Review r3 (#5097): nothing renews, and the built-in server counts 28 000 for the view, 19 000 without the older
    reply and 15 000 without both. Its refusal's count describes only the request it refused (review r4). ``window``:
    the server restarted from 32 768 to a 24 576 window after counting the view in the old one. Beside the 8 192
    reserve the window it names leaves 16 384: one reply out still overflows there, both out fit and go. ``rows``: the
    refused view held another reply, which a pass that sent nothing took out; this view is counted anew and one reply
    out fits. Both sizes the record names are the server's counts of the views it names, nothing estimated added."""
    first, second, said, newer = _reply("first", 6_000), _reply("second", 2_700), _owner_said(), _reply("newer", 200)
    extra = [_reply("extra", 2_000)] if changed == "rows" else []
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(9_500), *extra, first, second, said, newer],
                                             capacity=32_768, reserve=8_192, local=True)

    def counted(payload):
        text = json.dumps(payload["messages"])
        return (34_000 if "extra words" in text else 28_000 if "first words" in text
                else 19_000 if "second words" in text else 15_000)
    _served(monkeypatch, counted, window=32_768)
    _filed_local_refusal(limit_ctx, tools)  # 34 000 or 28 000 in 32 768, as this round's refusal counted it
    limit_ctx.messages[:] = [row for row in limit_ctx.messages if not any(row is unit for unit in extra)]
    seen = _served(monkeypatch, counted, window=24_576 if changed == "window" else 32_768)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert first not in limit_ctx.messages and (second in limit_ctx.messages) is (changed == "rows")
    assert said in limit_ctx.messages and newer in limit_ctx.messages
    assert cut["counted"] == ["before_tokens", "after_tokens"] and (cut["before_tokens"], cut["after_tokens"]) == (
        28_000, 19_000 if changed == "rows" else 15_000)
    _counted_once_each(seen)


def _slot_free_for(monkeypatch, counts):
    """The built-in server's one slot: free for ``counts`` tries, then held by another task's generation."""
    from ouroboros import model_concurrency

    attempt, tries = model_concurrency._attempt_measurement_slot, []

    def busy(*args):
        tries.append(args)
        return attempt(*args) if len(tries) <= counts else None
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", busy)


@pytest.mark.parametrize("case", ["renewed", "direct", "refusal-count"])
def test_a_busy_slot_never_sends_a_cut_that_only_adds_its_record(tmp_path, monkeypatch, case):
    """Review r3 (#5097): another task's generation takes the built-in server's one slot right after it counted the
    view (``refusal-count``: before the renewal counted anything, where this round's refusal counted the view itself).
    A cut the server cannot count is judged at the next round's own estimate, whose 1.0 would admit a cut of the short
    "ok" before the dense Cyrillic reply, which only adds its record. No smaller than the view, that cut is never judged
    and never goes: the first cut that is smaller spends the dense reply with it, my human's earlier and newest words
    stay, and the server's count of the published view leaves room for the next round's rows. The record names the
    view's size as the server's count; with no count taken here (``refusal-count``), it is this round's price at its
    refusal's density (review r4: that count was of the request it refused, never taken as this view's), the cut its
    next round's own check."""
    earlier, short, said = _owner_said(200), {"role": "assistant", "content": "ok"}, _owner_said()
    dense = {"role": "assistant", "content": "слово " * 3_000}
    tail = _exchange(2_000) if case == "renewed" else [_reply("newer", 200)]
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(14_400), earlier, short, dense, said, *tail],
                                             capacity=32_768, reserve=8_192, local=True)
    count, usable = _cyrillic_dense([]), 32_768 - 8_192
    rest = [row for row in limit_ctx.messages if row.get("role") != "tool" and not row.get("tool_calls")]
    assert _raw(limit_ctx, rest) + 300 <= usable < count({"messages": rest})  # fits at 1.0, not as counted
    if case == "refusal-count":  # this round's exact local refusal of this very view, as the loop files it
        _filed_local_refusal(limit_ctx, tools, count({"messages": rest}))
    seen = _served(monkeypatch, count, window=32_768)
    _slot_free_for(monkeypatch, 0 if case == "refusal-count" else 1)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    view = limit_ctx.messages
    assert short not in view and dense not in view and earlier in view and said in view and len(cut["positions"]) == 2
    assert cut["counted"] == ([] if case == "refusal-count" else ["before_tokens"])
    assert _counted_once_each(seen) == (0 if case == "refusal-count" else 1)
    assert count({"messages": view}) + _next_request(limit_ctx, tools)[0] - _raw(limit_ctx) <= usable


@pytest.mark.parametrize("core,witness,goes", [(18_450, 12_000, True), (21_400, None, False), (24_000, 20_000, False)],
                         ids=["band-edge-above", "one-density", "past-every-density"])
def test_an_unprepared_next_round_ends_a_renewal_only_where_its_size_is_a_bound(tmp_path, monkeypatch, core, witness,
                                                                                  goes):
    """Review r3 (#5097): the next round's own preparation cannot run here, so the rows it adds are unknown and the
    renewed seed is sized without them. At one density that size bounds the next request from below: over the window,
    that round would refuse the seed again, and nothing goes. A 12 000-token witness at 1.5 puts the bare seed in its
    band and over the window, while those rows take the request past the band's edge, cold, where it fits: the size
    here proves nothing, so the seed goes uncut to that round's own check, its record naming no size. A 20 000-token
    witness puts an edge above a seed the window cannot hold even at one token per estimated one, the least density
    any band reads here: past that edge it fits no better, so it does not go either."""
    from ouroboros import loop_round_limits

    said = _owner_said()
    limit_ctx, tools, events = _refused_at(tmp_path, monkeypatch, [_kept(core), said, *_exchange(3_000)])
    if witness:
        _witness(limit_ctx, tmp_path, witness, density=1.5)

    def unprepared(*_args, **_kwargs):
        raise RuntimeError("the next round's preparation is unavailable here")
    monkeypatch.setattr(loop_round_limits, "_measure_trial_candidate", unprepared)
    if not goes:
        assert _declined(limit_ctx, tools, events) and not _checkpoints(tmp_path)
        seed = [row for row in limit_ctx.messages if row.get("role") != "tool" and not row.get("tool_calls")]
        assert _next_request(limit_ctx, tools, seed)[0] + 1_000 > 28_000  # that round refuses it at any band
        return
    event = _renewed(limit_ctx, tools, events)
    assert "physical_cut" not in event and said in limit_ctx.messages
    assert math.ceil(_raw(limit_ctx) * 1.5) + 1_000 > 28_000  # in the band without that round's rows
    assert _next_request(limit_ctx, tools)[1] + 1_000 <= 28_000  # past its edge with them: that round admits it


def test_a_declined_renewal_leaves_an_unread_nano_start_its_last_pointer(routes, monkeypatch, tmp_path):
    """The real loop: a refused built-in Nano start whose own rows carry an applied review capsule, a tool exchange a
    renewal takes out (no reply, so the input stays unread). Without it the seed still overflows and nothing else may
    be cut: the renewal declines, and the same round's last rescue sends the task behind its exact input pointer."""
    from ouroboros import context, context_renewal

    capture, capsule = context._capture_context_core, json.dumps([
        {"role": "assistant", "content": None, "tool_calls": [CALL]},
        {"role": "tool", "tool_call_id": "call_1", "content": "applied capsule " * 40}])
    monkeypatch.setattr(context, "_capture_context_core", lambda *args, **kw: replace(
        capture(*args, **kw), supplementary_messages_json=capsule))
    env, core, task, _lines, plan, _usable, _counted, _counts = _count_planned_edge_start(
        routes, monkeypatch, tmp_path, mark_lines=1_650)
    text, said = _later_words(2_000)
    order, renew = _recovery_order(monkeypatch), context_renewal.renew_after_refusal

    def renewal(limit_ctx, tools):  # the tool rows it could take out, then its answer
        order.append(("renewal", sum(row.get("role") == "tool" for row in limit_ctx.messages), renew(limit_ctx, tools)))
        return order[-1][2]

    monkeypatch.setattr(context_renewal, "renew_after_refusal", renewal)
    answer, _usage, sent, kinds, ctx = _first_turn(env, task, plan, monkeypatch, said=text)
    assert answer == "Reply." and [step for step in order if step[0] == "renewal"] == [("renewal", 1, False)]
    assert order[-1] == ("pointer", {"last": True}, True) and "context_view_renewed" not in kinds
    _one_pointer_went(env, core, task, sent, said, ctx)
