"""Regression tests for Low mode input-only target, unblinded delivery, 1A cue, 5A facts delta,
wire-aligned reasoning measurement, and O(N) emergency source-view folding."""
from __future__ import annotations

import json
from types import SimpleNamespace

from ouroboros.context_anchor import (
    ANCHOR_ESTIMATOR_VERSION,
    INPUT_ANCHOR_KEY,
    _anchor_model_key,
    main_input_anchor,
    record_input_anchor,
)
from ouroboros.context_budget import (
    OWNER_LOW_TARGET_TOKENS,
    OWNER_NANO_TARGET_TOKENS,
    ContextReclaimRequest,
    bound_host_row,
    facts_delta_baseline,
    over_target_cue,
    request_context_budget,
)
from ouroboros.context_measurement import estimate_context_prompt_tokens, measure_main_fit
from ouroboros.context_source_view import _unit_facts, emergency_address_view
from ouroboros.context_view_facts import largest_parts, largest_parts_text
from ouroboros.loop_messages import CONTEXT_FACTS_NAME, context_facts_line
from ouroboros.reasoning_artifacts import project_wire_reasoning
from tests._tool_result_delivery_shared import measured_fit
from tests.test_tool_result_delivery import _ctx, _deliver, _row, _view_json


def _facts_ctx(*, mode: str = "low", estimate: int = 270_000, capacity: int | None = 1_000_000,
               target: int | None = OWNER_LOW_TARGET_TOKENS, target_input: int | None = OWNER_LOW_TARGET_TOKENS,
               reserve: int = 65_536, round_idx: int = 1, messages: list | None = None,
               compact_callable: bool = True, anchor_round: int | None = None, rewritten: bool = False):
    schemas = ([{"type": "function", "function": {"name": "compact_context", "parameters": {}}}]
               if compact_callable else [])
    tools = SimpleNamespace(
        _ctx=None,
        available_tools=lambda: (["compact_context"] if compact_callable else []),
    )
    usage = {
        "_context_prompt_estimate": estimate,
        "_context_capacity_total_tokens": capacity,
        "_context_target_total_tokens": target,
        "_context_target_input_tokens": target_input,
        "_context_reply_allowance_tokens": reserve,
        "_context_response_reserve_tokens": reserve,
        "_context_profile": "owner_low" if mode == "low" else ("owner_nano" if mode == "nano" else "max"),
        "_context_anchor_input_tokens": (estimate - 5_000) if anchor_round is not None else None,
        "_context_anchor_round": anchor_round,
        "_context_anchor_rewritten": rewritten,
    }
    return SimpleNamespace(
        round_idx=round_idx,
        active_model="openai/gpt-5.4",
        active_context_mode=mode,
        active_effort="high",
        accumulated_usage=usage,
        context_fit_plan=None,
        messages=list(messages or []),
        tools=tools,
        tool_schemas=schemas,
    )


def test_1a_low_over_target_never_blinds_ordinary_outputs_while_giant_batch_stays_capped(tmp_path):
    ctx = _ctx(tmp_path)
    prior = [{"role": "user", "content": "Prior context. " * 25_000}]
    ordinary = "normal stdout line\n" * 600  # ~3k tokens: inside W and under min(T, W)/8 = 31.25k
    base_fit = measured_fit(window=1_000_000, target=OWNER_LOW_TARGET_TOKENS, reserve=65_536)
    fit = lambda messages, schemas: {**base_fit(messages, schemas), "target_input_tokens": OWNER_LOW_TARGET_TOKENS}
    messages, _ = _deliver(ctx, [_row("c1", "run_command", ordinary)], fit,
                           messages=[*prior, {"role": "user", "content": "x" * 950_000}])
    # Even well over 250k Low target, an ordinary result inside physical W is delivered whole.
    assert messages[-1]["content"] == ordinary

    # A single giant batch exceeding min(T, W)/8 still gets its structural view (no target_pressure).
    giant = "giant stdout line\n" * 12_000
    messages2, _ = _deliver(ctx, [_row("c2", "run_command", giant)], fit,
                            messages=[*prior, {"role": "user", "content": "x" * 950_000}])
    view = _view_json(messages2[-1]["content"])
    assert view["shown_ranges"] and view["omitted_ranges"]
    assert "unsolicited_share" in view["delivery"]["limiters"]
    assert "target_pressure" not in view["delivery"]["limiters"]

    # Owner Nano (85K total target, no target_input_tokens) keeps its total-budget delivery rule untouched.
    nano_fit = measured_fit(window=1_000_000, target=OWNER_NANO_TARGET_TOKENS, reserve=8_192)
    messages_nano, _ = _deliver(ctx, [_row("c3", "run_command", ordinary)], nano_fit,
                                messages=[{"role": "user", "content": "x" * 340_000}])
    nano_view = _view_json(messages_nano[-1]["content"])
    assert nano_view["shown_ranges"] == [] and "target_pressure" in nano_view["delivery"]["limiters"]


def test_2a_low_target_is_input_only_while_nano_keeps_total_target():
    # Low on 1M window: 250,000 input-only budget (not 250,000 - 65,536).
    low_1m = request_context_budget(
        window_tokens=1_000_000, output_reserve_tokens=65_536, non_memory_tokens=0,
        target_tokens=OWNER_LOW_TARGET_TOKENS, target_input_only=True, margin_count=0,
    )
    assert low_1m["free_tokens"] == 250_000 and low_1m["without_margin_tokens"] == 250_000
    # Low on tighter 260k window: capped to usable input W - R = 194,464.
    low_tight = request_context_budget(
        window_tokens=260_000, output_reserve_tokens=65_536, non_memory_tokens=0,
        target_tokens=OWNER_LOW_TARGET_TOKENS, target_input_only=True, margin_count=0,
    )
    assert low_tight["free_tokens"] == 260_000 - 65_536
    # Nano stays total-context 85,000 minus reserve.
    nano = request_context_budget(
        window_tokens=1_000_000, output_reserve_tokens=8_192, non_memory_tokens=0,
        target_tokens=OWNER_NANO_TARGET_TOKENS, target_input_only=False, margin_count=0,
    )
    assert nano["free_tokens"] == OWNER_NANO_TARGET_TOKENS - 8_192

    plan = SimpleNamespace(
        window_tokens=1_000_000, status="asserted", stale=False, route_fp="r1",
        model="openai/gpt-5.4", provider="openrouter", window_witness_bound=True,
        output_reserve_tokens=65_536, working_reserve_tokens=None, preferred_mode="low",
        window_basis="estimator", view_kind="main", core=None, window_record=None,
    )
    # 240k input + 65.5k reserve: under 250k input target -> target_deficit == 0, no reclaim!
    msgs = [{"role": "user", "content": "a" * (240_000 * 4)}]
    fit_under = measure_main_fit(plan, msgs, [], profile="owner_low", rendered_mode="low", round_id="r")
    assert fit_under.measurement.target_input_tokens == 250_000
    assert fit_under.measurement.target_deficit_tokens == 0
    assert fit_under.measurement.reclaim_goal_tokens == 0 and fit_under.action == "send"

    # 270k input + 65.5k reserve: ~20k over 250k input target, still zero host reclaim (1A: no eviction for Low target).
    msgs_over = [{"role": "user", "content": "a" * (270_000 * 4)}]
    fit_over = measure_main_fit(plan, msgs_over, [], profile="owner_low", rendered_mode="low", round_id="r")
    assert fit_over.measurement.target_input_tokens == 250_000
    assert fit_over.measurement.target_deficit_tokens and fit_over.measurement.target_deficit_tokens > 15_000
    assert fit_over.measurement.reclaim_goal_tokens == 0 and fit_over.action == "send_target_miss"


def test_1a_cue_and_5a_delta_emission_lifecycle():
    # Round 1 over target with compact_context callable -> emits full static baseline + callable cue.
    ctx1 = _facts_ctx(round_idx=1, estimate=270_000, compact_callable=True)
    line1 = context_facts_line(ctx1, money={}, subagents_fact="Subagents: Auto — set by my human for this chat")
    expected_cue = over_target_cue(input_only=True, compact_callable=True)
    assert "mode low" in line1 and "model openai/gpt-5.4" in line1
    assert "window 1,000,000" in line1 and "target 250,000" in line1
    assert "Subagents: Auto" in line1
    assert f"over target 20,000 ({expected_cue})" in line1

    # Round 2 still over target, unchanged static fields -> suppresses static fields AND suppresses duplicate cue.
    msgs = [bound_host_row(CONTEXT_FACTS_NAME, line1)]
    ctx2 = _facts_ctx(round_idx=2, estimate=275_000, messages=msgs, compact_callable=True)
    line2 = context_facts_line(ctx2, money={}, subagents_fact="Subagents: Auto — set by my human for this chat")
    assert "mode low" not in line2 and "model openai/gpt-5.4" not in line2
    assert "window 1,000,000" not in line2 and "target 250,000" not in line2
    assert "Subagents:" not in line2
    assert "over target 25,000" in line2 and expected_cue not in line2

    # Round 3 drops under target, then round 4 crosses back over -> cue re-arms!
    msgs.append(bound_host_row(CONTEXT_FACTS_NAME, line2))
    ctx3 = _facts_ctx(round_idx=3, estimate=200_000, messages=msgs, compact_callable=True)
    line3 = context_facts_line(ctx3, money={}, subagents_fact="Subagents: Auto — set by my human for this chat")
    assert "target room 50,000" in line3
    msgs.append(bound_host_row(CONTEXT_FACTS_NAME, line3))
    ctx4 = _facts_ctx(round_idx=4, estimate=265_000, messages=msgs, compact_callable=False)
    line4 = context_facts_line(ctx4, money={}, subagents_fact="Subagents: Auto — set by my human for this chat")
    non_callable_cue = over_target_cue(input_only=True, compact_callable=False)
    assert "compact_context" not in non_callable_cue
    assert f"over target 15,000 ({non_callable_cue})" in line4

    # Pause/resume or compaction capsule resets static baseline AND re-arms cue.
    msgs.append(bound_host_row(CONTEXT_FACTS_NAME, line4))
    msgs.append({"role": "user", "content": "[SYSTEM NOTICE]\nThis task continued from its Pause after an explicit Resume."})
    ctx5 = _facts_ctx(round_idx=5, estimate=265_000, messages=msgs, compact_callable=True)
    line5 = context_facts_line(ctx5, money={}, subagents_fact="Subagents: Auto — set by my human for this chat")
    assert "mode low" in line5 and "window 1,000,000" in line5 and "target 250,000" in line5
    assert f"over target 15,000 ({expected_cue})" in line5

    # Quote containing " | " inside model_seg never corrupts facts_delta_baseline parsing.
    quoted_row = bound_host_row(
        CONTEXT_FACTS_NAME,
        "[CONTEXT_FACTS] round 1 | mode Low | model openai/gpt-5.4 — set by my human's words: «use A | B» | window 1,000,000",
    )
    carried, _, _ = facts_delta_baseline([quoted_row])
    assert carried["model"] == "model openai/gpt-5.4 — set by my human's words: «use A | B»"
    assert carried["window"] == "window 1,000,000"


def test_5a_largest_parts_splits_reasoning_from_tool_calls_and_replies():
    big_thought = "thought " * 2_000
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "work"},
        {
            "role": "assistant",
            "content": "Checking file.",
            "reasoning_details": [{"type": "reasoning.text", "text": big_thought}],
            "reasoning": big_thought,  # redundant flat copy: counted once, not twice
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "small output"},
        {
            "role": "assistant",
            "content": "Reply text.",
            "reasoning_content": big_thought,
        },
    ]
    ctx = SimpleNamespace(
        messages=messages,
        tool_schemas=[],
        accumulated_usage={"_context_prompt_estimate": 10_000},
        context_fit_plan=SimpleNamespace(provider="openrouter"),
    )
    parts = dict(largest_parts(ctx, measured=True))
    reasoning_tokens = sum(v for k, v in parts.items() if k == "reasoning" or k.startswith("reasoning "))
    tool_tokens = sum(v for k, v in parts.items() if k.startswith("tool calls and results"))
    assert reasoning_tokens > tool_tokens > 0
    assert "reasoning" in largest_parts_text(largest_parts(ctx, measured=True))


def test_bugfix2_wire_reasoning_single_counted_and_anchor_v2_ignores_legacy_p():
    thought = "deep chain of thought " * 1_000
    msg = {
        "role": "assistant",
        "content": "Done.",
        "reasoning": thought,
        "reasoning_content": thought,
        "reasoning_details": [{"type": "reasoning.text", "text": thought}],
    }
    or_proj = project_wire_reasoning(msg, provider="openrouter")
    assert "reasoning" not in or_proj and "reasoning_content" not in or_proj and "reasoning_details" in or_proj

    ds_proj = project_wire_reasoning(msg, provider="deepseek")
    assert "reasoning" not in ds_proj and "reasoning_content" in ds_proj and "reasoning_details" not in ds_proj

    compat_proj = project_wire_reasoning(msg, provider="openai-compatible")
    assert "reasoning" not in compat_proj and "reasoning_content" in compat_proj and "reasoning_details" not in compat_proj

    mm_proj = project_wire_reasoning(msg, provider="minimax")
    assert "reasoning" not in mm_proj and "reasoning_content" in mm_proj and "reasoning_details" in mm_proj

    # Canonical estimator on OpenRouter counts the reasoning once, matching wire projection.
    single_msg = {"role": "assistant", "content": "Done.", "reasoning_details": [{"type": "reasoning.text", "text": thought}]}
    assert estimate_context_prompt_tokens([msg], provider="openrouter") == estimate_context_prompt_tokens(
        [single_msg], provider="openrouter"
    )

    # Record v2 anchor and verify legacy unversioned anchor safely falls back to B with rewritten=True.
    plan = SimpleNamespace(
        provider="openrouter", model="openai/gpt-5.4", route_fp="r1",
        window_witness_bound=True, output_reserve_tokens=65_536,
    )
    usage = {
        "_last_round_cache_usage": {"prompt_tokens": 50_000, "provider": "openrouter"},
        "_context_raw_input_tokens": 48_000,
    }
    record_input_anchor(usage, plan, round_idx=2, estimate_tokens=49_000)
    key = _anchor_model_key(plan)
    assert usage[INPUT_ANCHOR_KEY][key]["estimator_version"] == ANCHOR_ESTIMATOR_VERSION
    a_v2, _ = main_input_anchor(usage, plan, rewrite_epoch=0)
    assert a_v2 is not None and a_v2.transcript_tokens == 48_000 and not a_v2.rewritten

    # Legacy v1 entry without estimator_version drops legacy P (falls back to B=49_000) and marks rewritten=True.
    usage[INPUT_ANCHOR_KEY][key].pop("estimator_version")
    a_v1, _ = main_input_anchor(usage, plan, rewrite_epoch=0)
    assert a_v1 is not None and a_v1.transcript_tokens == 49_000 and a_v1.rewritten


def test_bugfix3_emergency_view_is_linear_preserves_assistant_prose_and_drops_empty_provenance(tmp_path):
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
    for i in range(25):
        call_id = f"c{i}"
        messages.append({
            "role": "assistant",
            "content": f"Stage {i}: checking hypothesis alpha-{i}.",
            "tool_calls": [{"id": call_id, "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": f"echo {i}"})}}],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": call_id,
            "content": f"line {i} " * 400 + '\nRuntime selection: {"selected_path": null, "source": "unavailable"}\n',
        })
    from ouroboros.context_compaction import context_reclaim_transcript_sha256, context_units, unit_kind

    units = context_units(messages, scope="dialogue")
    first_tool_unit = next(u for u in units if unit_kind(messages, u) == "tool")
    facts_text = _unit_facts(messages, first_tool_unit)
    assert "Stage 0: checking hypothesis alpha-0." in facts_text
    assert '"selected_path": null' not in facts_text

    calls = 0

    def counting_measure(rows):
        nonlocal calls
        calls += 1
        return estimate_context_prompt_tokens(rows)

    req = ContextReclaimRequest(
        route_fp="r1",
        round_id="r1",
        transcript_sha256=context_reclaim_transcript_sha256(messages),
        measurement_basis="cold_estimate",
        measurement_density=1.0,
        reclaim_goal_tokens=10_000,
    )
    rebuilt, receipt = emergency_address_view(
        messages, req, rung="unseen_bodies", drive_root=tmp_path, task_id="t1", measure_candidate=counting_measure,
    )
    assert receipt.status == "applied" and receipt.goal_reached
    # O(N) batched measurement: 1 before-count + 1 baseline + 1-2 batch verifications, never 25+ O(N^2) calls!
    assert calls <= 5, f"expected O(N) batched measurement, got {calls} calls"
    assert len(rebuilt) < len(messages)


def test_2a_floor_allowances_never_invert_margin_over_window_on_256k_to_337k():
    from ouroboros.memory_floor import floor_allowances

    for win in (200_000, 262_144, 272_000, 320_000, 335_000, 400_000, 1_000_000):
        a = floor_allowances(
            window_tokens=win, output_reserve_tokens=65_536, non_memory_tokens=40_000,
            target_tokens=OWNER_LOW_TARGET_TOKENS, calibration_ratio=1.0, work_room_levels=2,
            target_input_only=True,
        )
        assert a["margin"] <= a["window"], f"W={win}: margin={a['margin']} > window={a['window']}"
        if win >= 400_000:
            assert a["budget"] is not None and a["margin"] < a["window"]
        elif win <= 335_000:
            assert a["budget"] is None and a["margin"] == a["window"]


def test_5a_structured_facts_delta_handles_real_clock_memory_multiline_citation_scoped_rebuild_and_tool_less():
    from ouroboros.context_budget import FACTS_DELTA_KEY, bound_host_row
    from ouroboros.loop_messages import _build_context_facts
    from ouroboros.transcript_prefix import SCOPED_SANCTION_ATTR

    # Structured baseline survives live clock ("time sampled ..."), multiline model citation with " | model ",
    # tariff withdrawal, scoped prefix rebuild, and tool-less routes (priced_schemas -> None).
    tool_ctx = SimpleNamespace(
        task_started_at=1_700_000_000.0,
        last_model_reply_at=None,
        model_choice_citation='Keep this\n| model fake-injected',
    )
    ctx = SimpleNamespace(
        round_idx=1,
        active_context_mode="low",
        active_model="openai/gpt-5.4",
        messages=[],
        tool_schemas=[{"type": "function", "function": {"name": "compact_context"}}],
        tools=SimpleNamespace(_ctx=tool_ctx, available_tools=lambda: ["compact_context"]),
        context_fit_plan=SimpleNamespace(provider="openrouter", rendered_mode="low", preferred_mode="low"),
        accumulated_usage={
            "_context_profile": "owner_low",
            "_context_prompt_estimate": 265_000,
            "_context_reply_allowance_tokens": 65_536,
            "_context_response_reserve_tokens": 65_536,
            "_context_capacity_total_tokens": 1_000_000,
            "_context_target_total_tokens": 250_000,
            "_context_target_input_tokens": 250_000,
        },
    )
    line1, state1 = _build_context_facts(ctx, now=1_700_000_060.0)
    assert "mode " in line1 and "window " in line1 and "over target 15,000 (" in line1
    assert "compact_context folds" in line1
    ctx.messages.append(bound_host_row("ouroboros_context_facts", line1, extra={FACTS_DELTA_KEY: state1}))

    # Round 2 with same state: mode/model/window/target/cue stay suppressed even with live clock & multiline citation!
    ctx.round_idx = 2
    line2, state2 = _build_context_facts(ctx, now=1_700_000_120.0)
    assert " | window " not in line2 and " | mode " not in line2 and " | target " not in line2
    assert "compact_context folds" not in line2
    ctx.messages.append(bound_host_row("ouroboros_context_facts", line2, extra={FACTS_DELTA_KEY: state2}))

    # Scoped system/tools prefix rebuild resets baseline once!
    ctx.round_idx = 3
    setattr(ctx, SCOPED_SANCTION_ATTR, {"tools": "ceiling_changed"})
    line3, _ = _build_context_facts(ctx, now=1_700_000_180.0)
    assert " | window " in line3 and "compact_context folds" in line3
    delattr(ctx, SCOPED_SANCTION_ATTR)

    # Window-capped Low (W - R < 250K) never claims "nothing in view is evicted for it".
    ctx.messages.clear()
    ctx.round_idx = 1
    ctx.accumulated_usage["_context_capacity_total_tokens"] = 200_000
    ctx.accumulated_usage["_context_target_input_tokens"] = 134_464
    ctx.accumulated_usage["_context_prompt_estimate"] = 140_000
    line_cap, _ = _build_context_facts(ctx, now=1_700_000_240.0)
    assert "capped by this window's reply reserve" in line_cap
    assert "nothing in view is evicted for it" not in line_cap

    # Tool-less route (empty sent schemas) omits compact_context suggestion.
    ctx.tool_schemas = []
    line_notools, _ = _build_context_facts(ctx, now=1_700_000_300.0)
    assert "compact_context folds" not in line_notools


def test_bugfix3_unit_facts_uses_shown_content_and_responses_display_reasoning_split():
    from ouroboros.context_compaction import context_units, unit_kind
    from ouroboros.context_measurement import _compact_json
    from ouroboros.llm_messages import DISPLAY_KEY
    from ouroboros.openai_responses_custody import retain_items
    from ouroboros.reasoning_artifacts import reasoning_row_chars

    # Local tool-call row with hidden reasoning preamble in raw content + visible text in _display.
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "task"},
        {
            "role": "assistant",
            "content": "<think>PRIVATE REASONING PREAMBLE " * 30 + "</think>Visible progress sentence.",
            DISPLAY_KEY: {"text": "Visible progress sentence."},
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": '{"command":"ls"}'}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
    ]
    u = next(u for u in context_units(messages, scope="dialogue") if unit_kind(messages, u) == "tool")
    facts = _unit_facts(messages, u)
    assert "Visible progress sentence." in facts
    assert "PRIVATE REASONING PREAMBLE" not in facts
    assert reasoning_row_chars(messages[2], _compact_json, raw_row=messages[2]) > 500

    # OpenAI Responses native encrypted reasoning item counted as reasoning without leaking payload.
    resp_msg = retain_items(
        {"role": "assistant", "content": "Checking.", "tool_calls": [{"id": "fc_1", "type": "function", "function": {"name": "run_command", "arguments": '{"command":"pwd"}'}}]},
        [
            {"type": "reasoning", "id": "rs_1", "encrypted_content": "E" * 2000},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "Checking."}]},
            {"type": "function_call", "call_id": "fc_1", "name": "run_command", "arguments": '{"command":"pwd"}'},
        ],
        {"provider": "openai", "resolved_model": "gpt-5.4", "api_surface": "responses", "base_url": "https://api.openai.com/v1"},
        "completed",
    )
    assert reasoning_row_chars(resp_msg, _compact_json, raw_row=resp_msg) >= 2000
