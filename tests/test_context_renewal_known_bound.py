"""A renewal ends its round only on a size the next round's own admission would take (#5097 review r5).

Three prices once ended a round although a strictly smaller request was admissible: a reply charged to an input-only
window, protected images priced at their canonical proxy where the send carries a marker, and a cut the built-in
server could not count priced at the density of the view it did count. Each case proves the smaller request admissible
by the measure that round uses (``llm_attempt.main_context_fit_refusal``, the built-in server's own count) before
asking the renewal; beside each, the same shape where that measure refuses it and the round still ends at once.

The #5097 correction asks that same admission where a renewal reads another price or window than the round that
refused: a previous accepted request's anchor beside Vision Off, an accepted input that lifts the declared window, a
dense reply that leaves with a cut the busy server cannot count, and a wider window the built-in server restarted
with beside a required handbook. Each goes where that round admits what goes out, and ends now where it would not.
Where that round cannot be prepared here, its own frame prices what Vision Off sends beside a text anchor; a cut the
busy server cannot count is judged in the window it answered last, wider or narrower than the one that refused.
"""
from __future__ import annotations

import copy
import json
import math
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce
from ouroboros import context_fit, loop
from ouroboros import loop_model_call as lmc
from ouroboros.context_renewal import RENEWAL_COUNTS
from ouroboros.llm_attempt import main_context_fit_refusal
from ouroboros.usage_accounting import AttemptRequest
from tests.test_context_local_density import _cyrillic_dense
from tests.test_context_refused_density import (_declined, _exchange, _kept, _next_request, _owner_said, _raw,
                                                _renewed, _reply, _served, _size_refused, _slot_free_for)


def _admission(limit_ctx, tools, rows=None, *, mode, wire, project=None):
    """The next round's pre-send admission of ``rows`` (else the view the renewal left), prepared as
    ``_dispatch_round_model`` prepares a send (sealed, its facts row appended, its fit measured) and sent with a
    ``wire``-token reply in canonical JSON. ``project``: the send's own projection of those rows (its image mode's),
    whose estimate that admission takes. ``(size it is judged at, its refusal facts or None)``."""
    from ouroboros.context_measurement import bounded_prompt_tokens_for_payload
    from ouroboros.loop_messages import append_context_facts
    from ouroboros.send_clock import pending_clock_row_tokens

    plan, tool_ctx = limit_ctx.context_fit_plan, copy.copy(tools._ctx)
    ctx = loop._RoundModelCallContext(
        llm=SimpleNamespace(), messages=copy.deepcopy(limit_ctx.messages if rows is None else rows),
        tools=SimpleNamespace(_ctx=tool_ctx), context_fit_plan=plan, active_model=plan.model, tool_schemas=[],
        active_effort="high", max_retries=1, drive_logs=limit_ctx.drive_logs, task_id="t",
        round_idx=limit_ctx.round_idx + 1, event_queue=None, accumulated_usage=dict(limit_ctx.accumulated_usage),
        task_type="task", active_use_local=False, active_context_mode=mode, drive_root=limit_ctx.drive_root)
    tool_ctx.messages = ctx.messages
    loop.seal_task_transcript(ctx.messages)
    append_context_facts(ctx)
    disposition = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    sent = project(ctx.messages) if project else ctx.messages
    size = bounded_prompt_tokens_for_payload({"messages": sent}, 0) + pending_clock_row_tokens({}, task_type="task")
    request = AttemptRequest(plan.model, "openai", prompt_tokens_bounded_estimate=size, max_completion_tokens=wire,
                             candidate_measurement_kind="canonical_json_v1",
                             physical_context=loop._physical_context_for_fit(disposition))
    return math.ceil(size * disposition.measurement.measurement_density), main_context_fit_refusal(request)


def _refused_by_admission(limit_ctx, tools, *, mode, wire):
    """This round as the loop files a refusal its own admission made before sending: the round's real fit of the
    view, then that admission's facts at the ``wire``-token reply kept as the round's size refusal."""
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY, remember_size_refusal

    usage, plan = limit_ctx.accumulated_usage, limit_ctx.context_fit_plan
    usage["_context_fit_mode"] = mode
    usage["_context_measurement_basis"] = "cold_estimate"
    ctx = SimpleNamespace(context_fit_plan=plan, active_context_mode=mode, active_model=plan.model,
                          messages=limit_ctx.messages, tool_schemas=[], active_effort="high", accumulated_usage=usage,
                          tools=tools, round_idx=limit_ctx.round_idx, fallback_trial=None, refused_density=None)
    disposition = loop._measure_round_main_fit(ctx, automatic_pass_used=False)
    request = AttemptRequest(plan.model, "openai", prompt_tokens_bounded_estimate=_raw(limit_ctx),
                             max_completion_tokens=wire, candidate_measurement_kind="canonical_json_v1",
                             physical_context=loop._physical_context_for_fit(disposition))
    facts = main_context_fit_refusal(request)
    assert facts is not None  # that admission refused the view itself: this round's refusal is its own
    remember_size_refusal(SimpleNamespace(accumulated_usage=usage, context_fit_plan=plan, round_idx=limit_ctx.round_idx,
                                          active_model=plan.model), lmc._refused_candidate(facts), measured=True)
    assert usage[SIZE_REFUSAL_KEY]["reserve"] == wire  # the whole wire reply its physical admission held back
    return disposition.measurement


@pytest.mark.parametrize("kind", ["input", "total"])
def test_a_reply_is_charged_only_to_the_limit_that_holds_it(tmp_path, monkeypatch, kind):
    """r5 F2: a Nano frame of 100 000 admitted input whose send asks the route's 16 384-token reply, over the mode's
    8 192 floor. An input limit holds no reply, so the renewed seed is admitted there and goes uncut; a total of
    108 192 does hold that reply past the floor, refuses the same seed, and with nothing left to cut the round ends
    now. Both read one window line (``WindowRecord.input_bound``), the one the admission reads."""
    from ouroboros.context_renewal import _prepare_renewal_view
    from ouroboros.context_window import resolve_window
    from tests._context_fit_fixtures import _plan, _projection

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    evidence = ce.CapabilityEvidence(100_000 if kind == "input" else 108_192, "confirmed", "metadata", "wire-route",
                                     window_kind=kind)
    start = resolve_window(evidence, 8_192, observation_fp="wire-route")
    plan = replace(_plan(preferred="nano", window=start.total_equivalent), route_fp="wire-route",
                   window_record=start, nano_projection=_projection("nano"))
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(75_000), *_exchange(8_000)],
                                             capacity=None, reserve=8_192, plan=plan)
    fit = _refused_by_admission(limit_ctx, tools, mode="nano", wire=16_384)
    assert (fit.capacity_total_tokens, fit.response_reserve_tokens) == (108_192, 8_192)  # admitted 100 000 either way
    seed = _prepare_renewal_view(limit_ctx.messages, observation=None, usable_input=100_000,
                                 measure=lambda rows: _raw(limit_ctx, rows))[0]  # the selection alone
    size, refusal = _admission(limit_ctx, tools, seed, mode="nano", wire=16_384)
    assert 108_192 - 16_384 < size <= 100_000  # past the charge a total would make, inside the admitted input
    assert (refusal is None) is (kind == "input")  # only the limit that holds the reply charges it
    if kind == "total":
        assert _declined(limit_ctx, tools, events)
        return
    event = _renewed(limit_ctx, tools, events)
    assert "physical_cut" not in event and [row["content"] for row in limit_ctx.messages[:-1]] == [
        row["content"] for row in seed[:-1]]  # that very seed went out, uncut
    assert _admission(limit_ctx, tools, mode="nano", wire=16_384)[1] is None


@pytest.mark.parametrize("kind", ["input", "total"])
def test_a_required_book_is_blamed_against_the_room_the_admission_reads(tmp_path, monkeypatch, kind):
    """r5 F2 at the required handbook: the same frame and wire reply, the refused view carrying a ~10 000-token
    handbook that is kept, never cut. Prepared as the next round sends it, the view without that handbook fits 100 000
    of admitted input, so on an input limit the handbook alone is what the window cannot hold and the round names the
    task's typed incompatibility (``context_capacity``). A total of 108 192 charges the wire reply too and refuses that
    view, so there the round ends as an overflow."""
    from ouroboros.context_measurement import _ordinary_rows
    from ouroboros.context_view_facts import size_refusal_cause
    from ouroboros.context_window import resolve_window
    from ouroboros.section_floor import RequiredBookPlacement
    from tests._context_fit_fixtures import _plan, _projection

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    evidence = ce.CapabilityEvidence(100_000 if kind == "input" else 108_192, "confirmed", "metadata", "wire-route",
                                     window_kind=kind)
    start, place = resolve_window(evidence, 8_192, observation_fp="wire-route"), RequiredBookPlacement(1, None)
    blocks = [{"type": "text", "text": text} for text in ("rules", "book " * 8_000, "room")]
    projection = replace(_projection("nano"), system_content_json=json.dumps(blocks), book_placement=place)
    plan = replace(_plan(preferred="nano", window=start.total_equivalent), route_fp="wire-route",
                   window_record=start, nano_projection=projection)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(75_000)], capacity=None, reserve=8_192,
                                             plan=plan)
    limit_ctx.messages[0] = projection.system_message()
    assert _refused_by_admission(limit_ctx, tools, mode="nano", wire=16_384).required_book_tokens > 9_000
    size, refusal = _admission(limit_ctx, tools, _ordinary_rows(limit_ctx.messages, place), mode="nano", wire=16_384)
    assert 108_192 - 16_384 < size < 100_000 and (refusal is None) is (kind == "input")  # the view without it
    limit_ctx.accumulated_usage["reason_code"] = "context_overflow"  # the round's own refusal
    assert _declined(limit_ctx, tools, events)  # nothing to renew or cut: the handbook stays
    assert size_refusal_cause(limit_ctx.accumulated_usage) == {"input": "context_capacity",
                                                               "total": "context_overflow"}[kind]


def _pictures(count=10):
    """My human's screenshots after their newest words: protected, and sent as markers where Vision is off."""
    return {"role": "user", "content": [{"type": "text", "text": "screens " * 100}, *(
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}} for _ in range(count))]}


def _sent_vision_off(tmp_path):
    """Main's send of ``rows`` with Vision off: each image a short marker (``prepare_messages_for_send``)."""
    from ouroboros import vision_routing

    routing = vision_routing.VisionRoutingContext(model="openai::fixture", llm=None, accumulated_usage={},
                                                  drive_root=tmp_path)
    return lambda rows: vision_routing.prepare_messages_for_send(rows, routing=routing)


@pytest.mark.parametrize("core,goes", [(17_600, True), (26_000, False)], ids=["proxy-over", "text-over"])
def test_images_the_send_omits_are_no_impossibility_their_proxy_alone_proves(tmp_path, monkeypatch, core, goes):
    """r5 P1(2): Vision Off sends each image as a short marker, while the canonical rows a renewal prices carry each
    at the estimator's image proxy. Ten protected images after my human's newest words put the cut of my older reply
    over the window at that proxy, though the request as sent fits: the cut goes, and the next round's admission of
    the projected request takes it. Where the text alone, images at nothing, stays over the window, that cut is known
    impossible and the round ends now."""
    from ouroboros import vision_routing

    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    pictures, older, said = _pictures(), _reply("older", 4_000), _owner_said()
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(core), older, said, pictures],
                                             capacity=28_000)
    project = _sent_vision_off(tmp_path)
    usable = 28_000 - 1_000
    assert context_fit.estimate_context_prompt_tokens(project(limit_ctx.messages), []) > usable  # the send was over
    rest = [row for row in limit_ctx.messages if row is not older]
    assert _raw(limit_ctx, rest) > usable  # at the canonical proxy the only cut stays over the window
    assert (context_fit.estimate_context_prompt_tokens(project(rest), []) + 1_000 <= 28_000) is goes
    if not goes:
        assert _declined(limit_ctx, tools, events)
        return
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert older not in limit_ctx.messages and said in limit_ctx.messages and pictures in limit_ctx.messages
    assert len(cut["positions"]) == 1 and not cut["counted"]
    assert _admission(limit_ctx, tools, mode="low", wire=1_000, project=project)[0] <= usable  # as the send carries it
    assert _next_request(limit_ctx, tools)[1] + 1_000 > 28_000  # the same request priced at the proxy of its pixels


def test_a_busy_slot_leaves_the_cut_of_every_unit_to_the_next_rounds_count(tmp_path, monkeypatch):
    """r5 P1(1): the built-in server counted the view, then another task's generation took its one slot. The dense
    reply that made the view dense is what the one cut spends; at the view's own density the light rest reads over the
    window, while that server's own count of it fits. No count refused that cut, so it goes to the next round's count
    (``test_an_uncounted_cut_is_no_measured_impossibility``: a cut counted over the window still ends the round)."""
    from ouroboros import model_concurrency

    dense, said, newer = {"role": "assistant", "content": "слово " * 6_000}, _owner_said(), _reply("newer", 200)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(16_000), dense, said, newer],
                                             capacity=32_768, reserve=8_192, local=True)
    count, usable = _cyrillic_dense([]), 32_768 - 8_192
    seen = _served(monkeypatch, count, window=32_768)
    free = model_concurrency._attempt_measurement_slot
    rest = [row for row in limit_ctx.messages if row is not dense]
    whole = count({"messages": limit_ctx.messages})
    assert whole > usable and math.ceil(_raw(limit_ctx, rest) * whole / _raw(limit_ctx)) > usable  # over as priced
    assert count({"messages": rest}) <= usable  # and under as that server counts it
    _slot_free_for(monkeypatch, 1)  # the view's count, then the slot is held
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert dense not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    assert cut["counted"] == ["before_tokens"] and len(seen) == 1  # the view alone reached that server
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", free)  # the generation ended
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == 32_768 and 0 < tokens <= usable  # the next round's own count holds it


@pytest.mark.parametrize("core,plan_reserve,goes", [(10_000, 4_000, True), (26_000, 4_000, False),
                                                    (18_000, 65_536, False)],
                         ids=["the-cut-fits-as-sent", "the-least-cut-over", "the-low-reply-reserve"])
def test_an_anchored_vision_off_cut_goes_only_where_the_next_round_admits_it(tmp_path, monkeypatch, core,
                                                                              plan_reserve, goes):
    """#5097 correction: the previous accepted request anchors the next round's price (18 000 input tokens for an
    estimate of 18 000, at a transcript of 28 000), Vision off sends ten protected images after my human's newest
    words as markers, and my older reply is the only unit a cut spends. Where that round's own admission takes the
    cut as it will be sent, the cut goes and that round admits it. Where it refuses even that least cut, over by its
    text or by the plan's real Low reply reserve (8 192) above the 4 000 this round recorded, the round ends now and
    publishes no remainder that round would refuse."""
    from ouroboros import vision_routing
    from ouroboros.context_anchor import ANCHOR_ESTIMATOR_VERSION, INPUT_ANCHOR_KEY, _anchor_model_key

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    older, said, pictures = _reply("older", 10_000), _owner_said(), _pictures()
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(core), older, said, pictures],
                                             capacity=28_000, reserve=4_000)
    plan = replace(limit_ctx.context_fit_plan, output_reserve_tokens=plan_reserve)
    tools._ctx.context_fit_plan = limit_ctx.context_fit_plan = plan
    usage = limit_ctx.accumulated_usage
    usage[INPUT_ANCHOR_KEY] = {_anchor_model_key(plan): {
        "input_tokens": 18_000, "estimate_tokens": 18_000, "round": 3, "rewrite_epoch": 0,
        "estimator_version": ANCHOR_ESTIMATOR_VERSION, "transcript_tokens": 28_000}}
    usage.update({"_context_anchor_input_tokens": 18_000, "_context_measurement_basis": "fresh_route_usage"})
    project, least = _sent_vision_off(tmp_path), [row for row in limit_ctx.messages if row is not older]
    assert (_admission(limit_ctx, tools, least, mode="low", wire=4_000, project=project)[1] is None) is goes
    if not goes:
        assert _declined(limit_ctx, tools, events)
        return
    _renewed(limit_ctx, tools, events)
    assert older not in limit_ctx.messages and said in limit_ctx.messages and pictures in limit_ctx.messages
    assert _admission(limit_ctx, tools, mode="low", wire=4_000, project=project)[1] is None


@pytest.mark.parametrize("floor", [120_000, None], ids=["accepted-input", "declared-window"])
def test_an_accepted_input_is_the_window_a_renewal_is_judged_in(tmp_path, monkeypatch, floor):
    """#5097 correction (Neon's case): a Nano frame declares a total of 108 192, and its send asks a 16 384-token
    reply. This round's fit read no accepted input; one of 120 000 on this route is recorded before the next round,
    whose admission lifts the window that proved short to it (``main_input_anchor`` reads it into ``resolve_window``).
    The renewed seed of about 115 000 goes, and that round admits it. With no accepted input the declared window
    refuses that seed, and the round ends now."""
    from ouroboros.context_anchor import ACCEPTED_INPUTS_KEY, _anchor_model_key
    from ouroboros.context_renewal import _prepare_renewal_view
    from ouroboros.context_window import resolve_window
    from tests._context_fit_fixtures import _plan, _projection

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    evidence = ce.CapabilityEvidence(108_192, "confirmed", "metadata", "wire-route", window_kind="total")
    start = resolve_window(evidence, 8_192, observation_fp="wire-route")
    plan = replace(_plan(preferred="nano", window=start.total_equivalent), route_fp="wire-route",
                   window_record=start, nano_projection=_projection("nano"))
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(92_000), *_exchange(8_000)],
                                             capacity=None, reserve=8_192, plan=plan)
    assert _refused_by_admission(limit_ctx, tools, mode="nano", wire=16_384).capacity_total_tokens == 108_192
    if floor:
        limit_ctx.accumulated_usage[ACCEPTED_INPUTS_KEY] = {_anchor_model_key(limit_ctx.context_fit_plan): floor}
    seed = _prepare_renewal_view(limit_ctx.messages, observation=None, usable_input=100_000,
                                 measure=lambda rows: _raw(limit_ctx, rows))[0]
    size, refusal = _admission(limit_ctx, tools, seed, mode="nano", wire=16_384)
    assert 108_192 - 16_384 < size < 120_000 and (refusal is None) is bool(floor)
    limit_ctx.accumulated_usage["reason_code"] = "context_overflow"  # the round's own refusal
    if not floor:
        assert _declined(limit_ctx, tools, events)
        return
    assert "physical_cut" not in _renewed(limit_ctx, tools, events)
    assert _admission(limit_ctx, tools, mode="nano", wire=16_384)[1] is None


@pytest.mark.parametrize("early_words,early_stays", [(40, True), (900, False)],
                         ids=["the-dense-reply-suffices", "early-words-too"])
def test_a_cut_the_busy_server_cannot_count_is_not_priced_at_the_rows_that_leave(tmp_path, monkeypatch,
                                                                                  early_words, early_stays):
    """#5097 correction: the built-in server counted the view, then another task's generation took its one slot. My
    human's early words come before a dense Cyrillic reply, which made that count dense. At the view's counted
    density the cut of that reply alone still reads over the window, so it would spend my human's early words too;
    the next round judges that cut at its own estimate and counts it before it sends: the early words stay, and that
    count admits what went out. Where they are long enough that the reply alone frees too little, they leave too."""
    from ouroboros import model_concurrency
    from ouroboros.context_budget import bound_host_row

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    dense = {"role": "assistant", "content": "слово " * 6_000}
    early = bound_host_row("owner_words", "[Message from my human]: " + "early " * early_words)
    said, newer = _owner_said(), _reply("newer", 200)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch,
                                             [_kept(16_000 if early_stays else 18_300), early, dense, said, newer],
                                             capacity=32_768, reserve=8_192, local=True)
    count, usable = _cyrillic_dense([]), 32_768 - 8_192
    rest = [row for row in limit_ctx.messages if row is not dense]
    whole = count({"messages": limit_ctx.messages})
    assert math.ceil(_raw(limit_ctx, rest) * whole / _raw(limit_ctx)) > usable  # over at the view's counted density
    assert (count({"messages": rest}) <= usable) is early_stays  # as that server counts it
    _served(monkeypatch, count, window=32_768)
    free = model_concurrency._attempt_measurement_slot
    _slot_free_for(monkeypatch, 1)  # the view's count, then the slot is held
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert dense not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    assert (early in limit_ctx.messages) is early_stays and len(cut["positions"]) == (1 if early_stays else 2)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", free)  # the generation ended
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == 32_768 and 0 < tokens <= usable  # the next round's own count holds it


@pytest.mark.parametrize("dense", [True, False], ids=["whole-request-over", "whole-request-fits"])
def test_a_wider_window_takes_a_required_handbook_only_at_its_own_count(tmp_path, monkeypatch, dense):
    """#5097 correction: the built-in server restarted from 32 768 to 65 536 after it counted the refused view, so a
    renewal reads a wider window than the one that refused. By that server's count the view without its required
    handbook fits; whether a renewal goes is that server's own count of the whole request. A Cyrillic handbook it
    counts densely leaves the whole request over the window, though a count of the view without it, scaled to the
    whole request's estimate, reads under: the handbook is named and nothing goes. A Latin one leaves it under: the
    renewal goes, and the next round's own count admits it."""
    from ouroboros.context_budget import REQUIRED_BOOK_UNFIT_KEY
    from ouroboros.context_measurement import _ordinary_rows
    from ouroboros.section_floor import RequiredBookPlacement
    from tests.test_context_refused_density import _filed_local_refusal, _real_plan

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    book_text, place = ("книга " if dense else "book ") * 9_000, RequiredBookPlacement(1, None)
    base = _real_plan(window=32_768)
    blocks = [{"type": "text", "text": text} for text in ("core " * 30_000, book_text, "room")]
    plan = replace(base, low_projection=replace(base.low_projection, system_content_json=json.dumps(blocks),
                                                book_placement=place))
    book = context_fit.estimate_context_prompt_tokens([{"role": "system", "content": book_text}], [])
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, _exchange(4_000), capacity=32_768, reserve=8_192,
                                             density=1.5, book=book, plan=plan, local=True)
    _filed_local_refusal(limit_ctx, tools, math.ceil(_raw(limit_ctx) * 1.5))  # in the window before the restart
    counted, room = [], 65_536 - 8_192
    _served(monkeypatch, _cyrillic_dense(counted), window=65_536)

    def text(rows):  # a call row's empty content, as the reference count reads it
        return [dict(row, content=row.get("content") or "") for row in rows]
    view, reference = limit_ctx.messages, _cyrillic_dense([])
    ordinary = _ordinary_rows(view, place)
    whole, alone = reference({"messages": text(view)}), reference({"messages": text(ordinary)})
    assert alone <= room and (whole > room) is dense
    assert math.ceil(_raw(limit_ctx, view) * alone / _raw(limit_ctx, ordinary)) <= room  # scaled, under
    if dense:
        assert _declined(limit_ctx, tools, events)
        assert limit_ctx.accumulated_usage[REQUIRED_BOOK_UNFIT_KEY] is True
        return
    _renewed(limit_ctx, tools, events)
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == 65_536 and 0 < tokens <= room


@pytest.mark.parametrize("transcript,core,goes", [(18_000, 10_000, True), (28_000, 10_000, True),
                                                  (18_000, 26_000, False)],
                         ids=["text-anchor", "anchor-sent-the-markers", "the-least-cut-over"])
def test_an_unprepared_round_prices_the_markers_vision_off_sends(tmp_path, monkeypatch, transcript, core, goes):
    """#5097 correction: where the next round cannot be prepared here (forced below; nothing shows how often its
    preparation raises), a view is judged in this round's own frame. My human's ten screenshots came after the request
    that anchors the price, a text one (an estimate of 18 000 at a transcript of 18 000): at that anchor's growth of
    the transcript each image would cost its canonical proxy, which no Vision Off send carries, and the cut of my older
    reply would read over the window. As sent it fits: it goes, and that round's own admission takes it. An anchor whose
    request carried the markers itself (a transcript of 28 000) reads the same; where even the least cut is over by its
    text, the round ends now."""
    from ouroboros import loop_round_limits, vision_routing
    from ouroboros.context_anchor import ANCHOR_ESTIMATOR_VERSION, INPUT_ANCHOR_KEY, _anchor_model_key
    from ouroboros.send_clock import pending_clock_row_tokens

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    older, said, pictures = _reply("older", 10_000), _owner_said(), _pictures()
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(core), older, said, pictures],
                                             capacity=28_000, reserve=4_000)
    usage = limit_ctx.accumulated_usage
    usage[INPUT_ANCHOR_KEY] = {_anchor_model_key(limit_ctx.context_fit_plan): {
        "input_tokens": 18_000, "estimate_tokens": 18_000, "round": 3, "rewrite_epoch": 0,
        "estimator_version": ANCHOR_ESTIMATOR_VERSION, "transcript_tokens": transcript}}
    usage.update({"_context_anchor_input_tokens": 18_000, "_context_measurement_basis": "fresh_route_usage"})
    project, least = _sent_vision_off(tmp_path), [row for row in limit_ctx.messages if row is not older]
    grown = 18_000 + _raw(limit_ctx, least) + pending_clock_row_tokens({}, task_type="task") - transcript
    assert (grown + 4_000 > 28_000) is (transcript == 18_000 or not goes)  # at the transcript's growth since
    unprepared, prepare = [], loop_round_limits._measure_trial_candidate

    def unavailable(*_a, **_kw):
        unprepared.append(True)
        raise RuntimeError("that round's preparation is unavailable here")
    monkeypatch.setattr(loop_round_limits, "_measure_trial_candidate", unavailable)
    if not goes:
        assert _declined(limit_ctx, tools, events) and unprepared
        return
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert unprepared and len(cut["positions"]) == 1
    assert older not in limit_ctx.messages and said in limit_ctx.messages and pictures in limit_ctx.messages
    monkeypatch.setattr(loop_round_limits, "_measure_trial_candidate", prepare)
    assert _admission(limit_ctx, tools, mode="low", wire=4_000, project=project)[1] is None  # that round admits it


@pytest.mark.parametrize("refused,restarted,free,early_stays", [
    (32_768, 65_536, 1, True), (32_768, 65_536, RENEWAL_COUNTS, True), (65_536, 32_768, 1, False)],
    ids=["wider-then-busy", "wider-slot-free", "narrower-then-busy"])
def test_an_uncounted_view_is_judged_in_the_window_the_server_last_answered_in(tmp_path, monkeypatch, refused,
                                                                               restarted, free, early_stays):
    """#5097 correction: the built-in server refused the view in one window and restarted with another; it counts the
    view once in its new window, then another task's generation takes its one slot. A cut it cannot count is judged
    at that round's own estimate in the window the server answered last, never the one that refused: the dense reply
    alone leaves where the wider window holds the rest, as it does where every cut is counted, and my human's early
    words stay; where the server now answers a narrower window, they leave too, as that window needs. Its count of
    the view prices no cut: only the view's own bytes are counted."""
    from ouroboros import model_concurrency
    from ouroboros.context_budget import bound_host_row
    from tests.test_context_refused_density import _filed_local_refusal, _payload_tokens

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    early = bound_host_row("owner_words", "[Message from my human]: " + "early " * 6_400)
    dense, said, newer = _reply("dense", 24_000), _owner_said(), _reply("newer", 200)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(18_000), early, dense, said, newer],
                                             capacity=refused, reserve=8_192, local=True)
    _filed_local_refusal(limit_ctx, tools, tokens=_payload_tokens({"messages": limit_ctx.messages}), window=refused)
    seen = _served(monkeypatch, _payload_tokens, window=restarted)
    free_slot = model_concurrency._attempt_measurement_slot
    _slot_free_for(monkeypatch, free)
    cut = _renewed(limit_ctx, tools, events)["physical_cut"]
    assert dense not in limit_ctx.messages and said in limit_ctx.messages and newer in limit_ctx.messages
    assert (early in limit_ctx.messages) is early_stays and len(cut["positions"]) == (1 if early_stays else 2)
    assert (cut["counted"] == ["before_tokens"]) is (free == 1) and (len(seen) == 1) is (free == 1)
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", free_slot)  # the generation ended
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == restarted and 0 < tokens <= restarted - 8_192  # the next round's own count holds it


@pytest.mark.parametrize("plan_window,plan_reply,reply,whole,cut_to", [
    (61_440, 4_096, 8_192, 59_000, 55_500), (67_000, 8_192, 4_096, 62_900, 60_900)],
    ids=["reply-floor-grew", "reply-floor-shrank"])
def test_a_refused_window_is_judged_with_the_reply_its_refusal_charged(tmp_path, monkeypatch, plan_window, plan_reply,
                                                                       reply, whole, cut_to):
    """#5097 correction (Astra 6.3): the built-in server, now serving another model on its port, refused the view in
    its own 65,536-token window at that model's reply floor, while the round's plan kept the previous model's reply.
    Busy, it counts no cut; the view is judged in the window that refused it beside the reply that refusal charged,
    never the plan's: only the older reply leaves, my human's early words stay, and the next round's count holds it."""
    from ouroboros import model_concurrency
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY
    from tests.test_context_refused_density import _filed_local_refusal

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    early, older, said = _owner_said(200), _reply("older", 4_200), _owner_said()
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(34_500), early, older, said],
                                             capacity=plan_window, reserve=plan_reply, local=True)
    _filed_local_refusal(limit_ctx, tools, tokens=whole, window=65_536, reply=reply)
    slot = limit_ctx.accumulated_usage[SIZE_REFUSAL_KEY]
    assert (slot["reserve"], slot["reply_limit"], slot["local_window"]) == (0, reply, 65_536)  # as the sender files it
    _served(monkeypatch, lambda payload: whole if older["content"] in json.dumps(payload) else cut_to, window=65_536)
    free_slot = model_concurrency._attempt_measurement_slot
    _slot_free_for(monkeypatch, 0)
    assert len(_renewed(limit_ctx, tools, events)["physical_cut"]["positions"]) == 1
    assert older not in limit_ctx.messages and early in limit_ctx.messages and said in limit_ctx.messages
    monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", free_slot)  # the generation ended
    assert _next_request(limit_ctx, tools, counted=True) == (cut_to, 65_536) and cut_to + reply <= 65_536



@pytest.mark.parametrize("core,goes", [(9_000, True), (10_500, False)], ids=["fits-as-sent", "over-as-sent"])
def test_an_unprepared_round_prices_a_text_seed_as_sent_where_its_last_image_left(tmp_path, monkeypatch, core, goes):
    """#5097 r6 (Astra): the accepted request that anchors the price carried a view_image screenshot, which Vision Off
    sent as a marker, so its transcript P exceeds its estimate B by that image's proxy over its marker. The renewal
    takes out that older exchange with its image; the seed is text alone. Where the next round cannot be prepared
    here, its frame once priced that seed at the anchor's growth of the transcript and so took the image's proxy off
    a second time: a seed that round refuses went out. Priced as sent it is judged as that round judges it: it goes
    where that round admits it and the round ends now where it would refuse it."""
    from ouroboros import loop_round_limits, vision_routing
    from ouroboros.context_anchor import (ANCHOR_ESTIMATOR_VERSION, INPUT_ANCHOR_KEY, _anchor_model_key,
                                          main_input_anchor)
    from ouroboros.context_measurement import bounded_prompt_tokens_for_payload
    from ouroboros.loop_messages import _append_or_merge_user_content
    from ouroboros.send_clock import pending_clock_row_tokens

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    call = {"id": "v", "type": "function", "function": {"name": "view_image", "arguments": '{"path": "shot.png"}'}}
    rows = [_kept(core), {"role": "assistant", "content": "", "tool_calls": [call]}]
    _append_or_merge_user_content(rows, [{"type": "text", "text": "[image: shot.png]"}, {
        "type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
        "_caption": "[image: shot.png]", "_source_path": "/original/shot.png"}])
    exchange = rows[1:]
    rows += [{"role": "tool", "tool_call_id": "v", "content": "Attached."}, _reply("seen", 2), _owner_said(9_000)]
    exchange.append(rows[3])
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, rows, capacity=28_000, reserve=4_000)
    project, clock = _sent_vision_off(tmp_path), pending_clock_row_tokens({}, task_type="task")
    view = limit_ctx.messages
    accepted = view[:next(i for i, row in enumerate(view) if row is rows[3]) + 1]  # the request the image went in
    sent = bounded_prompt_tokens_for_payload({"messages": project(accepted)}, 0) + clock
    usage = limit_ctx.accumulated_usage
    usage[INPUT_ANCHOR_KEY] = {_anchor_model_key(limit_ctx.context_fit_plan): {
        "input_tokens": sent, "estimate_tokens": sent, "round": 3, "rewrite_epoch": 0,
        "estimator_version": ANCHOR_ESTIMATOR_VERSION, "transcript_tokens": _raw(limit_ctx, accepted)}}
    usage.update({"_context_anchor_input_tokens": sent, "_context_measurement_basis": "fresh_route_usage"})
    anchor = main_input_anchor(usage, limit_ctx.context_fit_plan)[0]
    seed = [row for row in view if all(row is not gone for gone in exchange)]
    raw = _raw(limit_ctx, seed) + clock
    assert vision_routing.priced_as_sent(seed) is seed and anchor.transcript_tokens > anchor.estimate_tokens
    assert anchor.measure(raw) + 4_000 <= 28_000  # at the transcript's growth the seed reads as fitting either way
    assert (anchor.measure_prepared(raw) + 4_000 <= 28_000) is goes  # as sent: the image's proxy taken off once
    assert (_admission(limit_ctx, tools, seed, mode="low", wire=4_000, project=project)[1] is None) is goes
    unprepared = []

    def unavailable(*_a, **_kw):
        unprepared.append(True)
        raise RuntimeError("that round's preparation is unavailable here")
    monkeypatch.setattr(loop_round_limits, "_measure_trial_candidate", unavailable)
    if not goes:
        assert _declined(limit_ctx, tools, events) and unprepared
        return
    _renewed(limit_ctx, tools, events)
    assert unprepared and not any(row in limit_ctx.messages for row in exchange)
    assert _admission(limit_ctx, tools, mode="low", wire=4_000, project=project)[1] is None  # that round admits it


def _nano_frame(tmp_path, monkeypatch, book_words=0):
    """A Nano frame declaring a total of 108 192 on route ``wire-route`` (whose send asks a 16 384-token reply), its
    system row holding a handbook of ``book_words`` words as the renderer's own block where there is one."""
    from ouroboros.context_window import resolve_window
    from ouroboros.section_floor import RequiredBookPlacement
    from tests._context_fit_fixtures import _plan, _projection

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    evidence = ce.CapabilityEvidence(108_192, "confirmed", "metadata", "wire-route", window_kind="total")
    start, projection = resolve_window(evidence, 8_192, observation_fp="wire-route"), _projection("nano")
    if book_words:
        blocks = [{"type": "text", "text": text} for text in ("rules", "book " * book_words, "room")]
        projection = replace(projection, system_content_json=json.dumps(blocks),
                             book_placement=RequiredBookPlacement(1, None))
    return replace(_plan(preferred="nano", window=start.total_equivalent), route_fp="wire-route", window_record=start,
                   nano_projection=projection), projection


@pytest.mark.parametrize("core,book,taken,outcome", [
    (70_000, 0, 120_000, "resent"), (82_000, 0, 120_000, "resent"), (70_000, 0, None, "cut"),
    (82_000, 0, None, "declined"), (82_000, 8_000, 120_000, "book"), (79_000, 3_000, 120_000, "resent"),
    (-76_000, 0, 120_000, "resent")],
    ids=["whole-in-taken", "refused-price-band", "no-witness-cut", "no-witness-declined", "book-over-taken",
         "book-in-taken", "exchange-in-taken"])
def test_a_view_another_tasks_acceptance_outgrew_goes_whole(tmp_path, monkeypatch, core, book, taken, outcome):
    """#5097 F2 (Neon): a view with no exchange to renew, refused by its Nano admission at 108 192; before the
    renewal another task's answered request records an accepted input of 120 000 on this route (``record_input_anchor``
    → ``record_observation``), which the next round's admission reads. Where it takes the whole view the next round
    sends it again, no older reply spent, its own refusal there the window's (this round's refused price says nothing
    of a window it never read), nor does the round end; a handbook that takes the view over it is the handbook's
    (owner 1.11.2026), and a finished tool exchange stays too (a negative ``core``: that view holds one). Without
    that acceptance the declared window still cuts or ends the round."""
    from ouroboros.context_renewal import renew_after_refusal
    from ouroboros.context_view_facts import size_refusal_cause
    from ouroboros.context_window import record_observation

    plan, projection = _nano_frame(tmp_path, monkeypatch, book)
    older = _reply("older", 4_000 if core < 0 else 6_000)
    rows = [_kept(abs(core)), *(_exchange(3_000) if core < 0 else ()), older, _owner_said()]
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, rows, capacity=None, reserve=8_192, plan=plan)
    if book:
        limit_ctx.messages[0] = projection.system_message()
    assert _refused_by_admission(limit_ctx, tools, mode="nano", wire=16_384).capacity_total_tokens == 108_192
    if taken:
        record_observation(tmp_path, "wire-route", accepted=taken, kind="input", reserve=8_192, transmitted=16_384)
    size, refusal = _admission(limit_ctx, tools, mode="nano", wire=16_384)
    assert (refusal is None) is (outcome == "resent") and size > 108_192 - 16_384  # whole: over the declared room
    limit_ctx.accumulated_usage["reason_code"] = "context_overflow"
    if outcome == "cut":
        assert "physical_cut" in _renewed(limit_ctx, tools, events) and older not in limit_ctx.messages
        return
    if outcome == "resent":
        before = json.loads(json.dumps(limit_ctx.messages))
        assert renew_after_refusal(limit_ctx, tools) is True and limit_ctx.messages == before and not events
        return
    assert _declined(limit_ctx, tools, events) and older in limit_ctx.messages
    assert size_refusal_cause(limit_ctx.accumulated_usage) == ("context_capacity" if book else "context_overflow")


@pytest.mark.parametrize("core,gap,goes", [(5_000, 11_000, True), (5_000, 0, True), (6_400, 11_000, False)],
                         ids=["images-left-seed-fits", "text-anchor", "images-left-seed-over"])
def test_a_seed_is_smaller_by_its_size_where_the_anchor_prices_both_at_nothing(tmp_path, monkeypatch, core, gap, goes):
    """#5097 F3 (Neon): the last accepted request went with Vision Off markers (U = B = 6 000) whose images' proxies
    made its transcript 6 000 + ``gap``; those images have left since, unanswered. Its anchor prices this transcript and
    a smaller seed alike at 0 (``InputAnchor.measure`` clamps where the transcript is below P - B), and the next
    round's admission, pricing the request it sends, takes the seed: that seed is still strictly smaller and goes."""
    from ouroboros import vision_routing
    from ouroboros.context_anchor import ANCHOR_ESTIMATOR_VERSION, INPUT_ANCHOR_KEY, _anchor_model_key

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    monkeypatch.setattr(vision_routing, "get_image_input_mode", lambda: "off")
    limit_ctx, tools, events = _size_refused(
        tmp_path, monkeypatch, [_kept(core), *_exchange(1_600), _reply("older", 400), _owner_said()],
        capacity=12_000, reserve=4_000)
    usage = limit_ctx.accumulated_usage
    usage[INPUT_ANCHOR_KEY] = {_anchor_model_key(limit_ctx.context_fit_plan): {
        "input_tokens": 6_000, "estimate_tokens": 6_000, "round": 3, "rewrite_epoch": 0,
        "estimator_version": ANCHOR_ESTIMATOR_VERSION, "transcript_tokens": 6_000 + gap}}
    usage.update({"_context_anchor_input_tokens": 6_000, "_context_measurement_basis": "fresh_route_usage",
                  "reason_code": "context_overflow"})
    assert _admission(limit_ctx, tools, mode="low", wire=4_000)[1] is not None  # the whole view is refused
    if not goes:
        assert _declined(limit_ctx, tools, events)
        return
    _renewed(limit_ctx, tools, events)
    assert _admission(limit_ctx, tools, mode="low", wire=4_000)[1] is None


@pytest.mark.parametrize("later", [False, True], ids=["same-witness", "newer-acceptance"])
def test_a_refusal_in_the_window_an_acceptance_widened_ends_there(tmp_path, monkeypatch, later):
    """#5097 F2: the outgrown view went whole; the next round measures it in the wider window (128 192) and the server
    refuses it there. The acceptance that widened that window says nothing of this refusal, so the round ends; only
    a newer acceptance on the route (another task's, after this refusal) sends it once more."""
    from ouroboros.context_renewal import renew_after_refusal
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY
    from ouroboros.context_window import record_observation

    plan, _projection = _nano_frame(tmp_path, monkeypatch)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(82_000), _reply("older", 6_000),
                                             _owner_said()], capacity=None, reserve=8_192, plan=plan)
    _refused_by_admission(limit_ctx, tools, mode="nano", wire=16_384)
    record_observation(tmp_path, "wire-route", accepted=120_000, kind="input", reserve=8_192, transmitted=16_384)
    before = json.loads(json.dumps(limit_ctx.messages))
    assert renew_after_refusal(limit_ctx, tools) is True and limit_ctx.messages == before
    size = _admission(limit_ctx, tools, mode="nano", wire=16_384)[0]
    usage, limit_ctx.round_idx = limit_ctx.accumulated_usage, limit_ctx.round_idx + 1  # that round, on the task's usage
    usage.pop(SIZE_REFUSAL_KEY, None)
    loop._measure_round_main_fit(SimpleNamespace(
        context_fit_plan=plan, active_context_mode="nano", active_model=plan.model, messages=limit_ctx.messages,
        tool_schemas=[], active_effort="high", accumulated_usage=usage, tools=tools, round_idx=limit_ctx.round_idx,
        fallback_trial=None, refused_density=None), automatic_pass_used=False)
    usage.update({lmc.CONTEXT_REFUSAL_ROUND_KEY: limit_ctx.round_idx, "_last_llm_error_kind": "context_overflow"})
    assert usage["_context_capacity_total_tokens"] == 128_192
    record_observation(tmp_path, "wire-route", refused=size, kind="input", basis="")  # the server's stated size
    if later:
        record_observation(tmp_path, "wire-route", accepted=135_000, kind="input", reserve=8_192, transmitted=16_384)
        assert renew_after_refusal(limit_ctx, tools) is True and limit_ctx.messages == before and not events
        return
    assert _declined(limit_ctx, tools, events)


@pytest.mark.parametrize("restarted, accepted", [(None, 40_000), (65_536, 40_000), (65_536, 0)],
                         ids=["stale-acceptance-busy", "server-answered-wider", "server-answered-wider-unaccepted"])
def test_an_exact_local_refusal_is_outgrown_only_by_a_window_its_server_answers(tmp_path, monkeypatch, restarted,
                                                                                accepted):
    """#5097 Astra: the built-in server counted this view and refused it in its own window (32 768 with an 8 192
    reply), while the round's frame still read 38 192 and the route once took 40 000. With every count since taken by
    another task's generation, that frame is no wider window, only the one this server just refused, so the view is not
    sent again unchanged: the older reply leaves and the server's count admits what is left. Where the server, restarted
    wider, answers its count, the view goes whole and that count admits it, with no acceptance on the route too."""
    from ouroboros.context_renewal import renew_after_refusal
    from ouroboros.context_window import record_observation
    from tests.test_context_refused_density import _filed_local_refusal, _payload_tokens

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    older = _reply("older", 6_000)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(14_000), older, _owner_said()],
                                             capacity=38_192, reserve=8_192, local=True)
    if accepted:  # an acceptance before this refusal
        record_observation(tmp_path, limit_ctx.context_fit_plan.route_fp, accepted=accepted, kind="input",
                           reserve=8_192, transmitted=8_192)
    _served(monkeypatch, _payload_tokens, window=32_768)
    refused = _filed_local_refusal(limit_ctx, tools, window=32_768)
    assert 32_768 - 8_192 < refused <= 38_192 - 8_192  # the server refuses what the frame's estimate would admit
    before = json.loads(json.dumps(limit_ctx.messages))
    if restarted:
        seen = _served(monkeypatch, _payload_tokens, window=restarted)
        assert renew_after_refusal(limit_ctx, tools) is True and limit_ctx.messages == before and not events
        assert len(seen) == 1  # the one count that answered the wider window
    else:
        from ouroboros import model_concurrency
        free_slot = model_concurrency._attempt_measurement_slot
        _slot_free_for(monkeypatch, 0)
        assert "physical_cut" in _renewed(limit_ctx, tools, events) and older not in limit_ctx.messages
        monkeypatch.setattr(model_concurrency, "_attempt_measurement_slot", free_slot)  # the generation ended
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == (restarted or 32_768) and 0 < tokens <= window - 8_192  # the next round's own count holds it


def test_a_refusal_in_the_wider_window_the_server_answered_sends_nothing_whole_again(tmp_path, monkeypatch):
    """The view went whole on its server's own count in the 65 536 window it restarted with. The next round's own
    pre-dispatch count refuses it in that very window, filed as the built-in lane files it, on that round: that refusal
    is the window's, so the same view is not sent again unchanged; the older reply leaves and that count admits the
    rest."""
    from ouroboros.context_renewal import renew_after_refusal
    from ouroboros.context_view_facts import SIZE_REFUSAL_KEY
    from tests.test_context_refused_density import _filed_local_refusal, _payload_tokens

    monkeypatch.setattr(ce, "canonical_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    monkeypatch.setattr(ce, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    older = _reply("older", 6_000)
    limit_ctx, tools, events = _size_refused(tmp_path, monkeypatch, [_kept(14_000), older, _owner_said()],
                                             capacity=38_192, reserve=8_192, local=True)
    _served(monkeypatch, _payload_tokens, window=32_768)
    _filed_local_refusal(limit_ctx, tools, window=32_768)
    before = json.loads(json.dumps(limit_ctx.messages))
    _served(monkeypatch, _payload_tokens, window=65_536)
    assert renew_after_refusal(limit_ctx, tools) is True and limit_ctx.messages == before and not events
    limit_ctx.round_idx += 1  # that round dispatches nothing: its own count refuses the view
    usage = limit_ctx.accumulated_usage
    usage.pop(SIZE_REFUSAL_KEY, None)
    usage[lmc.CONTEXT_REFUSAL_ROUND_KEY] = limit_ctx.round_idx
    _served(monkeypatch, lambda payload: 3 * _payload_tokens(payload), window=65_536)
    assert _filed_local_refusal(limit_ctx, tools, window=65_536) > 65_536 - 8_192
    assert usage[SIZE_REFUSAL_KEY]["local_window"] == 65_536
    assert "physical_cut" in _renewed(limit_ctx, tools, events) and older not in limit_ctx.messages
    tokens, window = _next_request(limit_ctx, tools, counted=True)
    assert window == 65_536 and 0 < tokens <= window - 8_192
