"""Context attention, Lane B: dialogue-scope units with typed owner protection (3A), the
per-round facts line (5A), and the model-free steps of the refusal passes (7A).

Shares the serial Main fit fixtures of ``tests.test_loop_compaction``.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

from ouroboros import context_compaction as cc
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row
from ouroboros.context_source_view import _EMERGENCY_LABELS
from ouroboros.loop_messages import CONTEXT_FACTS_NAME
from tests._context_reclaim_fixtures import ASSISTANT, HOST, OWNER, _owner, _tool, _transcript
from tests.test_context_reclaim_materializer import _request
from tests.test_loop_compaction import _ctx, _failed_capture, _fit, _measure_cycle


def _kinds(messages, units):
    return [cc.unit_kind(messages, unit) for unit in units]


def test_dialogue_scope_adds_prose_units_under_the_same_positional_ids():
    messages = _transcript()
    tool_scope, dialogue = cc.context_units(messages), cc.context_units(messages, scope="dialogue")
    assert _kinds(messages, tool_scope) == ["tool", "tool"]
    assert _kinds(messages, dialogue) == ["tool", "assistant", "user", "user", "tool"]
    assert [unit.unit_id for unit in tool_scope] == [unit.unit_id for unit in dialogue if unit.unit_id in
                                                     {u.unit_id for u in tool_scope}]
    assert {unit.start for unit in dialogue}.isdisjoint({0, 1})  # the system view and the assignment are never units
    assert [unit.start for unit in dialogue if cc.unit_kind(messages, unit) != "tool"] == [4, 5, 6]


def test_unfinished_protocol_native_and_non_text_rows_stay_atomic():
    messages = [{"role": "system", "content": "S"}, {"role": "user", "content": "go"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "opaque"}]},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}]},
                {"role": "user", "content": "typed", "acceptance_observation": {"kind": "x"}},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "open", "type": "function", "function": {
                    "name": "read_file", "arguments": "{}"}}]}]  # the active continuation: no result yet
    assert cc.context_units(messages, scope="dialogue") == ()


def test_typed_owner_words_protect_their_rows_and_role_user_alone_does_not():
    messages = _transcript()
    units = cc.context_units(messages, scope="dialogue")
    protected = cc.owner_protected_unit_ids(messages, units)
    assert [unit.start for unit in units if unit.unit_id in protected] == [5]  # not the host receipt at 6
    untyped = [*messages[:5], {"role": "user", "content": OWNER}, *messages[6:]]  # delivered before typing
    assert cc.owner_protected_unit_ids(untyped, cc.context_units(untyped, scope="dialogue")) == frozenset()
    # 17.10.2026: a one-letter answer is a substring of most host rows; only the row's kind protects it.
    answered = [*messages, _owner("A")]
    answered_units = cc.context_units(answered, scope="dialogue")
    protected = cc.owner_protected_unit_ids(answered, answered_units)
    assert [unit.start for unit in answered_units if unit.unit_id in protected] == [5, len(answered) - 1]


def test_authored_view_folds_own_prose_keeps_owner_words_and_restores_exactly(tmp_path):
    messages = _transcript()
    request = replace(_request(messages, 0), working_note="Migration verified; old API kept.",
                      expected_view_revision=cc.context_reclaim_transcript_sha256(messages), keep_unit_ids=())
    assistant_unit = next(u for u in cc.context_units(messages, scope="dialogue") if cc.unit_kind(messages, u) == "assistant")
    candidate, receipt = cc.compact_tool_history_llm(
        messages, request=request, observed_messages=messages, tool_schemas=[], drive_root=tmp_path, task_id="mind",
        fit_candidate=lambda _m, _t: {"accepted": True})
    assert receipt.status == "applied"
    assert _owner(OWNER) in candidate  # the owner's words, verbatim and whole
    assert not any(m.get("role") == "assistant" and m.get("content") == ASSISTANT for m in candidate)
    assert not any(m.get("role") == "tool" for m in candidate) and candidate[:2] == messages[:2]
    restored, _ = cc._restored_source_views([{"checkpoint_ref": receipt.checkpoint_ref, "unit_id": assistant_unit.unit_id,
                                              "raw_sha256": assistant_unit.raw_sha256}],
                                            drive_root=tmp_path, task_id="mind", request=request)
    assert ASSISTANT in restored[0]["content"][0]["text"]
    assert cc._capsule_metadata(restored[0])[1]["retention"] == "source_view"


def test_actual_refusal_runs_the_host_copies_step_first(tmp_path, monkeypatch):
    """7A end to end on the host side: the refusal opens the first pass through the real emergency
    pass (no model): superseded host copies collapse, bodies no usable turn showed stay raw, the
    transcript is republished, and ONE strictly smaller retry follows before any second pass."""
    from ouroboros import loop

    context = _ctx(tmp_path)
    # 17.10.2026: the owner's one-letter answer "A" is a substring of every host row; it shields nothing now.
    old_facts = bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] Answer A recorded. " + HOST * 5)
    latest_facts = bound_host_row(CONTEXT_FACTS_NAME, "[CONTEXT_FACTS] Current measured facts")
    context.messages.extend([*_tool("one"), _owner(OWNER), _owner("A"), old_facts, latest_facts])
    inner = context.tools._ctx
    assert not getattr(inner, "_last_context_observation", None)  # first refused request: no usable exposure
    inner._owner_directives = [{"role": "user", "content": OWNER}, {"role": "user", "content": "A"}]
    events, sends = [], []
    def measure(trial, **_kwargs):
        from ouroboros.loop_model_call import _remember_main_fit
        measured = _fit(estimated_input=cc._context_tokens_for_messages(trial.messages, 1.0), goal=1)
        _remember_main_fit(trial, measured)
        return measured
    monkeypatch.setattr(loop, "_measure_round_main_fit", measure)

    def dispatch(ctx, disposition, *, candidate_predicate=None, max_tokens=None, **_kwargs):
        sends.append(list(ctx.messages))
        if len(sends) == 1:
            ctx.accumulated_usage["_last_llm_error_kind"] = "context_overflow"
            return None, 0.0
        assert candidate_predicate(_candidate(disposition, 800)) and max_tokens == 65_536
        return {"role": "assistant", "content": "fits", "tool_calls": []}, 0.0

    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: _failed_capture())
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **kw: events.append(kw or _a[-1]))
    msg, _cost, mode = loop._call_round_model(context)
    assert msg["content"] == "fits" and mode == "max" and len(sends) == 2
    assert old_facts in sends[0] and old_facts not in sends[1]
    assert latest_facts in sends[1]
    assert _owner(OWNER) in sends[1] and _owner("A") in sends[1]  # the owner's rows stay whole
    assert sends[1][2:4] == _tool("one")  # bodies: a later rung
    assert any(_EMERGENCY_LABELS["host_copies"] in json.dumps(m.get("content")) for m in sends[1])
    assert inner.messages is context.messages and inner._transcript_rewrite_sanctioned == "refusal_pass:host_copies"
    emergency = [e for e in events if e.get("checkpoint_kind") == "context_reclaim_emergency"]
    assert [(e["rung"], e["status"]) for e in emergency] == [("host_copies", "applied"), ("bodies", "no_eligible")]
    assert inner._context_overflow_retries == {("exec:round:1", "host_copies+bodies+floor")}  # once per round, whatever the route


def _candidate(disposition, size):
    from tests.test_loop_compaction import _candidate_request

    return _candidate_request(disposition, size=size)


def test_a_model_free_wake_delivery_earns_the_first_retry_before_any_rung(tmp_path, monkeypatch):
    """A wake's stored-source delivery applied on the refusal is already a smaller candidate:
    it is retried first; no rung is spent (or latched) unless that retry is refused too."""
    from ouroboros import loop, loop_model_call

    context = _ctx(tmp_path)
    sends = []
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit()]))
    monkeypatch.setattr(loop_model_call, "_project_wake_input", lambda ctx, *, overflowed=False: overflowed)

    def dispatch(ctx, disposition, *, candidate_predicate=None, **_kwargs):
        sends.append(candidate_predicate)
        if len(sends) == 1:
            ctx.accumulated_usage["_last_llm_error_kind"] = "context_overflow"
            return None, None  # a refused attempt may price as None
        assert candidate_predicate(_candidate(disposition, 800))
        return {"role": "assistant", "content": "fits", "tool_calls": []}, 0.25

    monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
    monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: _failed_capture())
    msg, cost, mode = loop._call_round_model(context)
    assert msg["content"] == "fits" and cost == 0.25 and mode == "max" and len(sends) == 2
    assert context.tools._ctx._context_overflow_retries == set()


def test_memory_step_passes_the_actual_window_and_current_transcript(tmp_path, monkeypatch):
    from ouroboros import loop
    from ouroboros.loop_round_limits import _coarsen_memory_view

    seen = []
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)

    def plan(system):
        p = SimpleNamespace(model="same-model", route_fp="route-a", preferred_mode="max", initial_mode="max",
                            core_sha256="a" * 64, core=object(), provider="openai", output_reserve_tokens=65_536,
                            window_tokens=500_000)
        p.projection = lambda mode: SimpleNamespace(system_content_json=system, calibration_ratio=1.0)
        p.reproject_transcript = lambda messages, mode: [{"role": "system", "content": system}, *messages[1:]]

        def reproject_for_route(*, window_tokens, known_window, ratio, output_reserve, admitted,
                                tool_schemas, start_mode, current_messages, refused_tokens, measured_input_tokens,
                                reasoning_effort, input_anchor, tool_frames, unsent_start):
            assert unsent_start is True  # no request of this fixture has been read (``start_unread``)
            assert measured_input_tokens is None and input_anchor is None  # no prepared-input anchor
            assert tool_frames is None  # no resident schemas: no route schema frame to price
            assert admitted is True  # a view under way is read at the line its own requests go out at
            assert reasoning_effort == "high"  # the round's effort: the request shape its measurement counted
            seen.append({"window": window_tokens, "known": known_window, "mode": start_mode,
                         "messages": list(current_messages), "schemas": list(tool_schemas),
                         "reserve": output_reserve, "refused": refused_tokens})
            return plan("COARSE")

        p.reproject_for_route = reproject_for_route
        return p

    context = _ctx(tmp_path)
    context.messages.extend(_tool("tail"))
    before = list(context.messages)
    context.context_fit_plan = context.tools._ctx.context_fit_plan = plan("FULL")
    # A large transcript changes memory granularity, never the route's physical window.
    fit = _fit(estimated_input=520_000, capacity_deficit=85_536)
    assert _coarsen_memory_view(context, fit) is True
    # Without a measured target the view saves the capacity deficit beyond the level it shows.
    assert seen == [{"window": 500_000, "known": True, "mode": "max", "messages": before,
                     "schemas": [], "reserve": 65_536, "refused": 85_536}]
    assert context.context_fit_plan.window_tokens == 500_000
    assert context.messages[0]["content"] == "COARSE" and context.messages[1:] == before[1:]
    assert context.tools._ctx.context_fit_plan is context.context_fit_plan
    assert _coarsen_memory_view(context, fit) is False  # already at this granularity
    _coarsen_memory_view(context, fit, saving=12_345)  # the refusal's measured target outranks the deficit
    assert seen[-1]["refused"] == 12_345
    fitting = _fit(estimated_input=300_000, capacity_deficit=0)  # refused although the estimate fits
    _coarsen_memory_view(context, fitting)
    assert seen[-1]["refused"] == 1  # still a strict narrowing: at least one element
    # The refusal is the evidence: an unknown window still narrows, without inventing a window number.
    unknown = replace(fit, measurement=replace(fit.measurement, capacity_total_tokens=None))
    _coarsen_memory_view(context, unknown)
    assert seen[-1]["window"] == 0 and seen[-1]["known"] is False and seen[-1]["refused"] == 85_536


def test_fallback_chain_admits_an_overflow_after_the_passes_and_keeps_its_other_gates():
    from ouroboros import loop_transport
    from ouroboros.loop_llm_call import RESTORED_UNKNOWN_ROUND_KEY

    ctx = SimpleNamespace(task_id="t", exact_model_route=False, route_wait_on_primary=False)
    assert loop_transport.fallback_chain_allowed(ctx, "context_overflow", None, {}) is True
    assert loop_transport.fallback_chain_allowed(ctx, "deadline_exhausted", None, {}) is False
    assert loop_transport.fallback_chain_allowed(ctx, "llm_output_exhausted", None, {}) is False
    assert loop_transport.fallback_chain_allowed(ctx, "context_overflow", None, {RESTORED_UNKNOWN_ROUND_KEY: {}}) is False
    assert loop_transport.fallback_chain_allowed(replace_ns(ctx, exact_model_route=True), "context_overflow", None, {}) is False


def replace_ns(ns, **changes):
    return SimpleNamespace(**{**vars(ns), **changes})


def test_facts_line_names_room_money_and_tariff_as_known_or_unknown(tmp_path, monkeypatch):
    from ouroboros import loop, pricing
    from ouroboros.loop_messages import CONTEXT_FACTS_HEADER, append_context_facts, context_facts_line

    context = _ctx(tmp_path, preferred="low", mode="low")
    context.messages.extend(_tool("one"))
    before = [dict(m) for m in context.messages]
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit(
        profile="owner_low", mode="low", anchor_input=110_000, anchor_round=3)]))
    assert append_context_facts(context, money={"wallet": {"status": "known", "remaining_usd": 12.5},
                                                "quota": "3 of 10 this hour"}) is True
    assert context.messages[:-1] == before  # appended as a new tail row, nothing before it rewritten
    line = context.messages[-1]["content"]
    assert context.messages[-1]["role"] == "user" and context.messages[-1][HOST_CONTEXT_KIND_KEY] == CONTEXT_FACTS_NAME
    assert line.startswith(f"{CONTEXT_FACTS_HEADER} round 1 ")
    assert "model same-model" in line and "mode low" in line
    usage = context.accumulated_usage
    # Free room is the window's (#1727); the target is its own fact, measured with the reply floor.
    free = 500_000 - usage["_context_prompt_estimate"] - usage["_context_response_reserve_tokens"]
    room = 250_000 - usage["_context_prompt_estimate"] - 65_536
    for part in ("window 500,000", "target 250,000",
                 "input ~120,000 before this line (round 3 accepted 110,000, +10,000 since)",
                 f"predicted free ~{free:,}", f"target room {room:,} (reply floor 65,536)",
                 "largest by kind tool calls and results ×2 (unit:2:3:", "own cost unknown",
                 "shared wallet $12.50 known headroom (unreserved; shared with other tasks)",
                 "quota 3 of 10 this hour", "elapsed unknown (no recorded start)",
                 "no execution limit", "observed tool results 0 (0 errored)"):
        assert part in line, part
    assert "should" not in line and "compact" not in line.lower()  # facts, no advice
    assert "tariff" not in line  # no rate is cached for this route: the slot says nothing, never a standing "unknown"
    assert append_context_facts(context) is False and len(context.messages) == len(before) + 1  # identical round/route/body/schema
    context.round_idx, context.accumulated_usage["cost"] = 2, 1.2345
    context.accumulated_usage["cost_final"] = False
    context.context_fit_plan.provider = "openai"
    monkeypatch.setattr(pricing, "get_pricing",
                        lambda *, provider, allow_live_fetch, model="": {"same-model": (2.0, 0, 0, 10.0)})
    from ouroboros.task_pacing import CostCeiling

    assert append_context_facts(context, money={
        "cost_ceiling": CostCeiling(state="disabled", root_cap_usd=40.0),
        "tree": {"settled_usd": 3.0, "accounted_usd": 3.0, "root_limit_usd": 40.0}}) is True
    second = context.messages[-1]["content"]
    assert "round 2" in second and "own recorded cost $1.23 (total not final)" in second
    assert "Task tree spend: ~$3.00 of $40.00 hard tree cap" in second
    assert "shared wallet unknown (not observed)" in second
    # No producer ever filled a quota slot: the line says nothing about quota rather than "quota unknown" every round.
    assert "tariff $2.00/M in, $10.00/M out" in second and "quota" not in second
    unbound = _ctx(tmp_path)
    unbound.context_fit_plan = None
    assert "input unmeasured" in context_facts_line(unbound, measured=False) and "window unknown" in context_facts_line(unbound, measured=False)
    assert append_context_facts(unbound) is True and "input unmeasured" in unbound.messages[-1]["content"]


def test_facts_after_a_refusal_name_the_refused_size_and_no_free_room(tmp_path, monkeypatch):
    """Both directions: an anchored, unrefused round states free room; once this model refused a
    size in this task the line names that size and states no free room."""
    from ouroboros import loop
    from ouroboros.context_anchor import record_refused_input
    from ouroboros.loop_messages import append_context_facts

    context = _ctx(tmp_path)
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit(anchor_input=110_000, anchor_round=3)]))
    assert append_context_facts(context, money={})
    line = context.messages[-1]["content"]
    assert "free ~" in line and "refused at" not in line
    record_refused_input(context.accumulated_usage, context.context_fit_plan, 520_000)
    context.round_idx = 2
    assert append_context_facts(context, money={})
    line = context.messages[-1]["content"]
    assert "refused at ~520,000" in line and "free unknown" in line and "free ~" not in line


def test_after_a_refusal_free_room_is_stated_as_the_measured_lower_bound_or_unknown(tmp_path, monkeypatch):
    """Review r1 (17.10): a refusal cleared free room for the rest of the task; the window still holds every
    input this model accepted here, so a smaller view (a renewal, folds) reads a measured lower bound."""
    from ouroboros import loop
    from ouroboros.context_anchor import record_refused_input
    from ouroboros.loop_messages import context_facts_line

    context = _ctx(tmp_path)
    record_refused_input(context.accumulated_usage, context.context_fit_plan, 933_000)
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit(
        estimated_input=500_000, anchor_input=490_000, anchor_round=9, accepted_input=921_840,
        reply_allowance=65_536)]))
    loop._measure_round_main_fit(context, automatic_pass_used=False)
    line = context_facts_line(context, measured=True)
    assert "free unknown (acceptance established no reply room)" in line
    assert "free ~" not in line and "refused at ~933,000" in line
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit(
        estimated_input=900_000, anchor_input=890_000, anchor_round=9, accepted_input=921_840,
        reply_allowance=65_536)]))
    loop._measure_round_main_fit(context, automatic_pass_used=False)
    assert "free unknown" in context_facts_line(context, measured=True)  # no room below what it accepted


def test_facts_refresh_for_changed_send_but_preserve_all_prior_rows(tmp_path, monkeypatch):
    from copy import deepcopy
    from ouroboros import loop
    from ouroboros.loop_messages import append_context_facts
    from ouroboros.loop_model_call import _presend_context_fit

    context = _ctx(tmp_path)
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit()]))
    assert append_context_facts(context, money={})
    assert not append_context_facts(context, money={})

    for change in ("body", "schemas", "route", "effort", "stale"):
        with _presend_context_fit(context) as admit:  # the earlier row went out: it is sent history
            assert admit(SimpleNamespace(physical_context=None))
        if change == "body":
            context.messages.append({"role": "user", "content": "A newly arrived owner correction."})
        elif change == "schemas":
            context.tool_schemas.append({"type": "function", "function": {"name": "new_capability"}})
        elif change == "route":
            context.context_fit_plan.route_fp = "different-account-route"
        elif change == "effort":
            context.active_effort = "max"
        else:
            context.context_fit_plan.stale = True
        before = deepcopy(context.messages)
        assert append_context_facts(context, money={}), change
        assert context.messages[:-1] == before  # append outside the sent prefix
        assert context.messages[-1][HOST_CONTEXT_KIND_KEY] == CONTEXT_FACTS_NAME
        assert not append_context_facts(context, money={}), change


def test_facts_largest_components_include_core_and_schemas(tmp_path, monkeypatch):
    from ouroboros import loop
    from ouroboros.loop_messages import append_context_facts

    context = _ctx(tmp_path)
    context.messages[0]["content"] = "Complete required core. " * 6000
    context.messages.extend(_tool("evidence"))
    context.tool_schemas = [{"type": "function", "function": {
        "name": "large_schema", "description": "Complete schema documentation. " * 3000}}]
    monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit()]))
    assert append_context_facts(context, money={})
    line = context.messages[-1]["content"]
    assert "system block (origin unrecorded)" in line and "tool schemas" in line and "tool calls and results" in line
    assert "core and books" not in line


def test_book_yields_are_offered_on_each_refused_view_after_the_passes(tmp_path, monkeypatch):
    """A required handbook's yields follow the two passes, each offered on the view the last retry actually sent
    (``loop_round_limits.book_yield_due``): a Max start the books rung lowered to Low reaches all three, one per further
    refusal, while no request of it was read; a view without a required handbook, one a reply read, a delegated
    child's, or a plan whose Low projection was never composed (the gate reads the plan's own ``low_projection``,
    ``ContextFitPlan``'s composed field, never the projection callable alone) keeps the two passes as the whole
    record (#3649, owner 23.11.2026, 1)."""
    from ouroboros import loop, loop_model_call
    from ouroboros.transcript_prefix import note_prefix_answer

    for book, read, role, composed in ((40_000, False, None, True), (0, False, None, True), (40_000, True, None, True),
                                         (40_000, False, "child", True), (40_000, False, None, False)):
        context = _ctx(tmp_path)  # a Max start: no send recorded
        context.context_fit_plan.core = SimpleNamespace(
            delegated_focus=False, required_book_tokens=lambda book=book: book)  # the same in every mode
        context.context_fit_plan.projection = lambda _mode, role=role: SimpleNamespace(
            calibration_ratio=1.0, memory_facts={"role": role} if role else {})
        if composed:  # a first contact composed this Low view: the plan carries it as its own field
            context.context_fit_plan.low_projection = context.context_fit_plan.projection("low")
        if read:
            note_prefix_answer(context.accumulated_usage, {"prompt_tokens": 9_000, "completion_tokens": 10}, "m", False)
        monkeypatch.setattr(loop, "_measure_round_main_fit", _measure_cycle([_fit()]))
        passes, sends = [], []

        def apply(ctx, steps, *_a, **_kw):
            passes.append(steps)
            if steps == loop_model_call.REFUSAL_PASSES[1]:
                ctx.active_context_mode = ctx.tools._ctx.active_context_mode = "low"  # the books rung lowered it
            return True

        def dispatch(ctx, _disposition, **_kwargs):
            sends.append(ctx.active_context_mode)
            ctx.accumulated_usage["_last_llm_error_kind"] = "context_overflow"  # refused again
            return None, 0.0

        monkeypatch.setattr(loop_model_call, "_apply_refusal_pass", apply)
        monkeypatch.setattr(loop, "_dispatch_round_model", dispatch)
        monkeypatch.setattr(loop, "last_physical_attempt_capture", lambda: _failed_capture())
        assert loop_model_call._recover_context_overflow(context, _failed_capture(), 0.0)[0] is None
        yields = loop_model_call.BOOK_YIELD_PASSES if book and not read and not role and composed else ()
        assert passes == [*loop_model_call.REFUSAL_PASSES, *yields], (book, read, role, composed)
        assert sends == ["max", "low", *(["low"] * len(yields))]


def test_size_facts_count_each_producer_kind_as_one_part_from_typed_metadata_only():
    """The facts line and a size refusal's terminal name what occupies the view by producer kind: nineteen small
    review-decision rows are one part larger than one big tool result (C11, 27.11: the review rows were 47% of the
    view, yet its largest single row was shown as "user ~36,406"). Kinds come from typed metadata only: a plain row
    that merely starts with the review heading is an ordinary delivered row. The largest single part stays named. The
    review rows are the review producer's own (``_index_message``), so the count follows whatever shape it writes."""
    from ouroboros.context_view_facts import largest_parts, largest_parts_text, producer_parts
    from ouroboros.review_history_view import REVIEW_CONTEXT_INDEX_KEY, _index_message

    messages = [{"role": "system", "content": "Core."}, {"role": "user", "content": "The assignment."},
                *(_index_message({"open": "d" * 4000}, "commit", f"/copy-{n}") for n in range(19)),
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "big result " * 3000},
                {"role": "user", "content": "[Current review decisions]\n" + "spoof " * 500}]
    ctx = SimpleNamespace(messages=messages, accumulated_usage={}, tool_schemas=[], context_fit_plan=None, active_effort="")
    kinds = largest_parts(ctx, measured=False)
    assert kinds[0][0] == "review decisions ×19" and kinds[0][1] > kinds[1][1]
    unit = next(unit for unit in cc.context_units(messages, scope="dialogue") if messages[unit.start].get("tool_calls"))
    rows = messages[unit.start:unit.end + 1]

    def json_chars(value):
        return len(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))

    # The first dialogue unit contributes only its row bodies; the standalone price pays an envelope too.
    part_tokens = (sum(map(json_chars, rows)) + 3) // 4
    label = f"tool calls and results ×2 ({unit.unit_id})"
    assert kinds[1] == [label, part_tokens] and sum(unit.unit_id in name for name, _ in kinds) == 1
    assert unit.context_size_tokens == (json_chars({"messages": rows, "tools": []}) + 3) // 4 > part_tokens
    visible = [{key: value for key, value in row.items() if key != REVIEW_CONTEXT_INDEX_KEY} for row in messages]
    whole_tokens = (json_chars({"messages": visible, "tools": []}) + 3) // 4
    assert sum(tokens for _kind, _name, _rows, tokens in producer_parts(messages, [])) == whole_tokens
    spoofed = largest_parts_text(largest_parts(SimpleNamespace(**{**vars(ctx), "messages": messages[:2] + messages[-1:]}),
                                               measured=False))
    assert "review decisions" not in spoofed and "other delivered rows" in spoofed


def test_size_facts_name_a_compact_review_row_as_review_decisions():
    """A resident review row written in the compact envelope (meta ``checkout`` with ``display: 1``: a subject its record
    repeats and a remark its reason already holds are left out) is still counted as review decisions, through the review
    producer's own writer (Fable REV3F C-F5, owed by the second of the two PRs to merge)."""
    from ouroboros.context_view_facts import largest_parts
    from ouroboros.review_history_view import REVIEW_CONTEXT_INDEX_KEY, _index_message

    rows = [{"decision_kind": "review_part", "review_record_id": "rec-1", "finding_id": f"f{n}",
             "subject": {"root": "/copy", "tree": "t1"}, "remark": [f"finding {n} " * 400],
             "reason": {"findings": [f"finding {n} " * 400]}} for n in range(2)]
    row = _index_message({"decision_rows": rows}, "commit", "/copy")
    assert row[REVIEW_CONTEXT_INDEX_KEY].get("display") == 1 and "repo_root" not in row[REVIEW_CONTEXT_INDEX_KEY]
    messages = [{"role": "system", "content": "Core."}, {"role": "user", "content": "The assignment."}, row]
    ctx = SimpleNamespace(messages=messages, accumulated_usage={}, tool_schemas=[], context_fit_plan=None, active_effort="")
    label = largest_parts(ctx, measured=False)[0][0]
    assert label.startswith("review decisions") and "other delivered rows" not in label



def test_size_facts_name_the_change_disputes_parts_and_split_its_decisions_from_their_typed_meta():
    """Fable D6 / D8 on the merged tree: the facts clause counts the plan row, a whole-checkout change row from before
    parts (in the compact display) and the change dispute's parts as one producer kind, review decisions, and splits
    the decisions of the standing parts from their typed meta, never their text: records, current, earlier, open, and
    the older rows that carry no counts. A plain row that only starts with the review heading stays another row."""
    from ouroboros import review_history_view as view
    from ouroboros.context_view_facts import _producer_kind, largest_parts
    from tests.test_review_index_row import commit_history, incident_history

    history = commit_history()
    parts = view._change_rows(view.split_review_history(history)["mandatory"], "facts-task")
    compact = view._index_message(view.split_review_history(commit_history("other"))["mandatory"], "commit", "/copy")
    plan, operative = incident_history()
    plan_row = view._index_message(view.split_review_history(plan, operative_subject=operative)["mandatory"], "plan")
    spoof = {"role": "user", "content": "[Current review decisions]\\n" + "spoof " * 50}
    messages = [{"role": "system", "content": "Core."}, {"role": "user", "content": "The assignment."}, plan_row,
                compact, *parts, spoof]
    assert compact[view.REVIEW_CONTEXT_INDEX_KEY]["display"] == 1
    assert [_producer_kind(messages, i, 1) for i in range(2, len(messages))] == [
        *["review decisions"] * (2 + len(parts)), "other delivered rows"]
    standing = [row[view.REVIEW_CONTEXT_INDEX_KEY]["standing"] for row in parts]
    assert standing == [{"current": 0, "historical": 4, "open": 0, "groups": 0},
                        {"current": 0, "historical": 4, "open": 0, "groups": 0},
                        {"current": 3, "historical": 1, "open": 0, "groups": 0},
                        {"current": 0, "historical": 0, "open": 0, "groups": 0}]
    ctx = SimpleNamespace(messages=messages, accumulated_usage={}, tool_schemas=[], context_fit_plan=None, active_effort="")
    label = next(label for label, _tokens in largest_parts(ctx, measured=False) if label.startswith("review decisions"))
    assert label.startswith(f"review decisions ×{2 + len(parts)}")
    assert "records 3; current 3, earlier 9; 1 earlier whole-checkout row uncounted" in label
    from unittest.mock import patch

    from ouroboros import review_resident_rows as resident
    covered = view._index_message(view.split_review_history(history)["mandatory"], "commit", "/repo")
    with patch.object(resident, "_resident_view", side_effect=AssertionError("decoded")):  # Astra RA2: meta only
        assert resident.decisions_split([*messages[:3], covered, *parts]) == (
            "records 3; current 3, earlier 9; 1 earlier whole-checkout row uncounted")


def test_size_facts_count_a_cuts_decision_list_as_review_decisions_and_say_how_many_records_it_lists():
    """#4410's facts after owner 1A: a concluded record's decision list (``display: 2``) is the producer kind review
    decisions, never another delivered row, and the split, from typed meta alone, keeps its decisions' standing and
    says how many records show as their decision list."""
    from unittest.mock import patch

    from ouroboros import review_history_view as view
    from ouroboros import review_resident_rows as resident
    from ouroboros.context_view_facts import _producer_kind
    from tests.test_review_index_row import concluded_history, ref

    _history, mandatory = concluded_history()
    parts = view._change_rows(mandatory, "facts-task")
    listed = resident.decision_list_row(parts[0], source=ref("cut", {"rows": 3}), position=2)
    messages = [{"role": "system", "content": "Core."}, {"role": "user", "content": "The assignment."}, listed, *parts[1:]]
    assert [_producer_kind(messages, i, 1) for i in range(2, len(messages))] == ["review decisions"] * 3
    with patch.object(resident, "_resident_view", side_effect=AssertionError("decoded")):
        assert resident.decisions_split(messages) == "records 2 (1 as their decision list); current 5, earlier 0, open 1"
        assert resident.decisions_split([*messages[:2], *parts]) == "records 2; current 5, earlier 0, open 1"


def test_facts_line_counts_each_kind_in_rows_and_names_the_largest_part_once(tmp_path):
    """×N counts what it says, transcript rows: two batches of one call and two results are six rows of tool calls
    and results (Astra rev1 C3, 27.11: the line said ×2). The largest single part is named once: after the kinds
    while its kind holds other parts too, else beside its kind, never the same size said twice (rev1 C1)."""
    from ouroboros.loop_messages import context_facts_line

    context = _ctx(tmp_path)
    for n, words in ((0, 3000), (1, 200)):
        ids = [f"c{n}a", f"c{n}b"]
        context.messages.append({"role": "assistant", "content": "", "tool_calls": [{"id": call, "type": "function",
                                 "function": {"name": "read_file", "arguments": "{}"}} for call in ids]})
        context.messages.extend({"role": "tool", "tool_call_id": call, "content": "prior result " * words} for call in ids)
    big = next(unit for unit in cc.context_units(context.messages, scope="dialogue") if unit.start == 2)
    line = context_facts_line(context, measured=False)
    assert "largest by kind tool calls and results ×6 ~" in line
    import re

    single = re.search(rf"; largest single {re.escape(big.unit_id)} ~([\d,]+)", line)
    assert single is not None and 0 < int(single[1].replace(",", "")) < big.context_size_tokens
    del context.messages[5:]  # one batch left: its unit is its kind's only part
    line = context_facts_line(context, measured=False)
    assert f"largest by kind tool calls and results ×3 ({big.unit_id}) ~{single[1]}" in line
    assert "largest single" not in line and line.count(big.unit_id) == 1
