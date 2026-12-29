"""Regression tests for Low mode input-only target, unblinded delivery, 1A cue, 5A facts delta,
wire-aligned reasoning measurement, and O(N) emergency source-view folding."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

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
        "[CONTEXT_FACTS] round 1 | mode Low | model openai/gpt-5.4 — chosen by me, citing my human's words: «use A | B» | window 1,000,000",
    )
    carried, _, _ = facts_delta_baseline([quoted_row])
    assert carried["model"] == "model openai/gpt-5.4 — chosen by me, citing my human's words: «use A | B»"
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


def test_5a_unified_delta_and_first_appearance_glosses(monkeypatch):
    """Unified Rule 1 delta: steady zeros/unknowns and qualifiers emit on change and after any reset;
    a gloss rides the first row where its fact actually appears (even mid-baseline, e.g. superseded rows
    on round 2 or a wallet becoming known later), never strips authored focus text, round_limit clears
    cleanly on unbounded -> finite -> unbounded, and legacy window_evidence rows never overwrite window."""
    from ouroboros import loop
    from ouroboros.context_budget import FACTS_DELTA_KEY, bound_host_row, facts_delta_baseline
    from ouroboros.loop_messages import _build_context_facts

    limit_box = {"val": None}
    monkeypatch.setattr(loop, "_resolve_loop_max_rounds", lambda _ctx: limit_box["val"])
    tool_ctx = SimpleNamespace(task_started_at=1_700_000_000.0, last_model_reply_at=None)
    usage = {"_context_profile": "owner_low", "_context_prompt_estimate": 120_000, "_context_reply_allowance_tokens": 65_536,
             "_context_response_reserve_tokens": 65_536, "_context_capacity_total_tokens": 1_000_000,
             "_context_target_total_tokens": 250_000, "_context_target_input_tokens": 250_000,
             "_context_anchor_input_tokens": 118_000, "_context_anchor_round": 1, "_context_accepted_input_tokens": 118_000}
    ctx = SimpleNamespace(round_idx=1, active_context_mode="low", active_model="openai/gpt-5.4", messages=[],
                          tool_schemas=[{"type": "function", "function": {"name": "compact_context"}}],
                          tools=SimpleNamespace(_ctx=tool_ctx, available_tools=lambda: ["compact_context"]),
                          context_fit_plan=SimpleNamespace(provider="openrouter", rendered_mode="low", preferred_mode="low"),
                          accumulated_usage=usage)
    # R1: wallet unknown, no superseded rows yet -> all steady zeros/unknowns & clock start/exec gloss shown once.
    r1, s1 = _build_context_facts(ctx, money={}, now=1_700_000_060.0)
    assert r1.startswith("[CONTEXT_FACTS] round 1 (no round limit) | ")
    assert "planned reply cap 65,536 | " in r1 and " | window " in r1 and "window evidence" not in r1
    assert "own notes in view 0" in r1 and "own cost unknown" in r1 and "observed tool results 0 (0 errored)" in r1
    assert "shared wallet unknown (not observed)" in r1 and "since start " in r1
    assert "(quota waits and pauses excluded)" in r1 and "no execution limit" in r1
    assert "superseded host rows" not in r1
    ctx.messages.append(bound_host_row("ouroboros_context_facts", r1, extra={FACTS_DELTA_KEY: s1}))

    # R2: steady zeros/unknowns suppressed; superseded rows appear for the FIRST time -> gloss shown here!
    # Wallet transitions unknown -> known for the FIRST time -> unreserved gloss shown here!
    # Authored focus containing literal gloss text is NOT corrupted.
    ctx.round_idx, usage["_context_prompt_estimate"] = 2, 121_000
    usage.update({"_context_anchor_input_tokens": 119_000, "_context_anchor_round": 2})
    authored_focus = "own focus: keep (quota waits and pauses excluded) verbatim"
    r2, s2 = _build_context_facts(ctx, money={"wallet": {"status": "known", "remaining_usd": 12.5, "limit_usd": 50.0}},
                                  focus_fact=authored_focus, now=1_700_000_120.0)
    assert r2.startswith("[CONTEXT_FACTS] round 2 | ")
    assert "planned reply cap" not in r2 and "own notes in view" not in r2 and "own cost unknown" not in r2
    assert "observed tool results" not in r2 and "no execution limit" not in r2 and "since start " not in r2
    assert "window evidence: largest accepted input 118,000" in r2
    assert "superseded host rows 1 ~" in r2 and "(leave at a rebuild that starts before them)" in r2
    assert "shared wallet $12.50 known headroom of $50.00 limit (unreserved; shared with other tasks)" in r2
    assert authored_focus in r2
    ctx.messages.append(bound_host_row("ouroboros_context_facts", r2, extra={FACTS_DELTA_KEY: s2}))

    # R3: superseded & wallet glosses now suppressed; round limit changes unbounded -> 20 max.
    limit_box["val"] = 20
    ctx.round_idx = 3
    usage["_context_accepted_input_tokens"] = 119_000
    r3, s3 = _build_context_facts(ctx, money={"wallet": {"status": "known", "remaining_usd": 11.0, "limit_usd": 50.0}},
                                  now=1_700_000_180.0)
    assert r3.startswith("[CONTEXT_FACTS] round 3 of 20 max | ")
    assert "window evidence: largest accepted input is the anchor" in r3
    assert "(leave at a rebuild that starts before them)" not in r3 and "(unreserved; shared with other tasks)" not in r3
    assert "shared wallet $11.00 known headroom of $50.00 limit" in r3
    ctx.messages.append(bound_host_row("ouroboros_context_facts", r3, extra={FACTS_DELTA_KEY: s3}))

    # R4: round limit lifted back to unbounded -> "(no round limit)" re-appears cleanly!
    limit_box["val"] = None
    ctx.round_idx = 4
    r4, s4 = _build_context_facts(ctx, money={"wallet": {"status": "known", "remaining_usd": 11.0, "limit_usd": 50.0}},
                                  now=1_700_000_240.0)
    assert r4.startswith("[CONTEXT_FACTS] round 4 (no round limit) | ")
    assert "shared wallet" not in r4 and "window evidence" not in r4

    # Reset via sleep notice restores full baseline & glosses.
    ctx.messages = [{"role": "user", "content": "[SYSTEM NOTICE]\nYou slept for a while."}]
    again, _ = _build_context_facts(ctx, money={"wallet": {"status": "known", "remaining_usd": 11.0}}, now=1_700_000_300.0)
    assert "planned reply cap 65,536 | " in again and " | window " in again
    assert "(quota waits and pauses excluded)" in again
    assert "(unreserved; shared with other tasks)" in again

    # Legacy header without structured metadata: window evidence never overwrites window.
    legacy = bound_host_row("ouroboros_context_facts",
                            "[CONTEXT_FACTS] round 1 | window 1,000,000 | window evidence: largest accepted input 900,000")
    carried_legacy, _, _ = facts_delta_baseline([legacy])
    assert carried_legacy["window"] == "window 1,000,000"
    assert carried_legacy["window_evidence"] == "largest accepted input 900,000"


@pytest.mark.parametrize("reply_fact", [
    "reply reservation 65,536",
    "reply reservation 65,536 (reply floor 8,192)",
    "reply reservation 524,288 (planned maximum; fit reserve 65,536)",
    "planned reply cap 65,536",
    "planned reply cap 524,288 (fit reserve 65,536)",
])
def test_unstructured_reply_facts_stay_separate_from_the_model_segment(reply_fact):
    from ouroboros.context_budget import FACTS_DELTA_KEY, bound_host_row, facts_delta_baseline

    model = "model m (chosen with | a literal bar)"
    row = bound_host_row("ouroboros_context_facts", f"[CONTEXT_FACTS] round 1 | {model} | {reply_fact}")
    assert FACTS_DELTA_KEY not in row
    carried, _, _ = facts_delta_baseline([row])
    assert carried == {"model": model, "reserve": reply_fact}


@pytest.mark.parametrize("label", ["reply floor", "fit reserve"])
def test_unstructured_over_target_reserve_is_not_the_delta_cue(label):
    from ouroboros.context_budget import bound_host_row, facts_delta_baseline, over_target_cue

    cue = over_target_cue(input_only=False, compact_callable=True)
    header = "[CONTEXT_FACTS] round 1 | over target 10,000"
    suffix = f" ({label} 8,192)"
    first = bound_host_row("ouroboros_context_facts", f"{header} ({cue}){suffix}")
    follow = bound_host_row("ouroboros_context_facts", f"{header}{suffix}")
    assert facts_delta_baseline([follow]) == ({}, True, "")
    assert facts_delta_baseline([first, follow]) == ({}, True, cue)


def test_5a_structured_facts_delta_handles_real_clock_memory_multiline_citation_scoped_rebuild_and_tool_less():
    from ouroboros.context_budget import FACTS_DELTA_KEY, bound_host_row
    from ouroboros.loop_messages import _build_context_facts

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
    assert "compact_context(working_note=" in line1
    assert "chosen reads" not in line1
    ctx.messages.append(bound_host_row("ouroboros_context_facts", line1, extra={FACTS_DELTA_KEY: state1}))

    # Round 2 with same state: mode/model/window/target/cue stay suppressed even with live clock & multiline citation!
    ctx.round_idx = 2
    line2, state2 = _build_context_facts(ctx, now=1_700_000_120.0)
    assert " | window " not in line2 and " | mode " not in line2 and " | target " not in line2
    assert "compact_context(working_note=" not in line2
    ctx.messages.append(bound_host_row("ouroboros_context_facts", line2, extra={FACTS_DELTA_KEY: state2}))

    # Focus transition (none -> unavailable -> none) re-emits none instead of leaving stale error (Astra #11).
    none_focus = "self-authored focus: none; my human reads nothing under this work's name"
    ctx.round_idx = 3
    line3, state3 = _build_context_facts(ctx, focus_fact=none_focus, now=1_700_000_180.0)
    assert "self-authored focus: none; my human reads nothing under this work's name" in line3
    ctx.messages.append(bound_host_row("ouroboros_context_facts", line3, extra={FACTS_DELTA_KEY: state3}))
    ctx.round_idx = 4
    line4_err, state4_err = _build_context_facts(ctx, focus_fact="own focus unavailable (OSError)", now=1_700_000_200.0)
    assert "own focus unavailable (OSError)" in line4_err and state4_err.get("focus") == "own focus unavailable (OSError)"
    ctx.messages.append(bound_host_row("ouroboros_context_facts", line4_err, extra={FACTS_DELTA_KEY: state4_err}))
    ctx.round_idx = 5
    line5_back, state5_back = _build_context_facts(ctx, focus_fact=none_focus, now=1_700_000_210.0)
    assert "self-authored focus: none" in line5_back

    # Retiring earlier visible baseline rows while a sparse follow-up row survives must restore missing glosses
    # (wallet_known included, Astra #12) and baseline facts instead of marking suppressed glosses visible!
    m10 = {"wallet": {"status": "known", "remaining_usd": 10.0, "limit_usd": 20.0}}
    m9 = {"wallet": {"status": "known", "remaining_usd": 9.0, "limit_usd": 20.0}}
    w1, sw1 = _build_context_facts(ctx, money=m10, now=1_700_000_220.0)
    assert "(unreserved; shared with other tasks)" in w1
    ctx.messages.append(bound_host_row("ouroboros_context_facts", w1, extra={FACTS_DELTA_KEY: sw1}))
    w2, sw2 = _build_context_facts(ctx, money=m9, now=1_700_000_222.0)
    assert "shared wallet $9.00" in w2 and "(unreserved; shared with other tasks)" not in w2
    # Retire the $10 row holding the gloss; keep only the $9 row without the gloss -> next row with $9 MUST re-emit it!
    ctx.messages = [
        bound_host_row("ouroboros_host_state_retired", "[HOST STATE RETIRED] earlier facts retired"),
        bound_host_row("ouroboros_context_facts", w2, extra={FACTS_DELTA_KEY: sw2}),
    ]
    ctx.round_idx = 6
    line5, state5 = _build_context_facts(ctx, money=m9, now=1_700_000_225.0)
    assert " | mode " in line5 and " | window " in line5 and "compact_context(working_note=" in line5
    assert "shared wallet $9.00" in line5 and "(unreserved; shared with other tasks)" in line5
    assert state5.get("window") and state5.get("over_target_cue_shown") and state5.get("gloss:wallet_known") == "1"

    # Window-capped Low (W - R < 250K or input-only < 250K) reports window cap accurately without guessing reply reserve.
    ctx.messages.clear()
    ctx.round_idx = 1
    ctx.accumulated_usage["_context_capacity_total_tokens"] = 200_000
    ctx.accumulated_usage["_context_target_input_tokens"] = 134_464
    ctx.accumulated_usage["_context_prompt_estimate"] = 140_000
    line_cap, _ = _build_context_facts(ctx, now=1_700_000_240.0)
    assert "Low's 250K target is capped by this window" in line_cap
    assert "window's reply reserve" not in line_cap
    assert "nothing in view is evicted for it" not in line_cap

    # Tool-less route (empty sent schemas) omits compact_context suggestion.
    ctx.tool_schemas = []
    line_notools, _ = _build_context_facts(ctx, now=1_700_000_300.0)
    assert "compact_context(working_note=" not in line_notools


def test_facts_row_with_structured_delta_metadata_stays_foldable_dialogue_unit():
    from ouroboros.context_budget import FACTS_DELTA_KEY, bound_host_row
    from ouroboros.context_compaction import context_units

    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "assignment"},
        bound_host_row(
            "ouroboros_context_facts",
            "[CONTEXT_FACTS] round 1 | mode low | window 1,000,000",
            extra={FACTS_DELTA_KEY: {"mode": "mode low", "window": "window 1,000,000"}},
        ),
    ]
    units = context_units(messages, scope="dialogue")
    assert any(u.start == 2 and u.end == 2 for u in units)


def test_native_ollama_keeps_reasoning_while_generic_compatible_drops_flat_reasoning():
    from ouroboros.context_measurement import estimate_context_prompt_tokens
    from ouroboros.context_view_facts import producer_parts
    from ouroboros.reasoning_artifacts import project_wire_reasoning

    thought = "T" * 8000
    msg = {
        "role": "assistant",
        "content": "Done.",
        "reasoning": thought,
        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}],
    }
    assert project_wire_reasoning(msg, provider="openai-compatible", api_surface="ollama/chat").get("reasoning") == thought
    assert "reasoning" not in project_wire_reasoning(msg, provider="openai-compatible", api_surface="")
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}, msg, {"role": "tool", "tool_call_id": "c1", "content": "ok"}]
    ollama_tok = estimate_context_prompt_tokens(msgs, [], provider="openai-compatible", api_surface="ollama/chat")
    compat_tok = estimate_context_prompt_tokens(msgs, [], provider="openai-compatible", api_surface="")
    assert ollama_tok - compat_tok >= 1800
    parts = producer_parts(msgs, [], provider="openai-compatible", api_surface="ollama/chat", mode="low")
    r_tokens = sum(tok for kind, _name, _rows, tok in parts if kind == "reasoning")
    assert r_tokens >= 1800

    # ContextFitPlan stored projection rebind preserves route_api_surface="ollama/chat" in estimated_tokens.
    from tests._context_fit_fixtures import _plan
    plan = _plan(preferred="low", window=1_000_000)
    ollama_plan = type(plan)(**{**plan.__dict__, "provider": "openai-compatible",
                                "route_base_url": "http://127.0.0.1:11434/v1", "route_api_surface": "ollama/chat"})
    rebound = ollama_plan.reproject_for_route(
        window_tokens=1_000_000, known_window=True, output_reserve=65_536, ratio=1.0,
        tool_schemas=[], current_messages=msgs,
    )
    compat_plan = type(plan)(**{**plan.__dict__, "provider": "openai-compatible",
                                "route_base_url": "http://127.0.0.1:11434/v1", "route_api_surface": ""})
    compat_rebound = compat_plan.reproject_for_route(
        window_tokens=1_000_000, known_window=True, output_reserve=65_536, ratio=1.0,
        tool_schemas=[], current_messages=msgs,
    )
    assert rebound.low_projection.estimated_tokens - compat_rebound.low_projection.estimated_tokens >= 1800


def test_anthropic_native_custody_and_utf8_json_reasoning_weight_parity():
    from ouroboros.anthropic_native_custody import retain_native_assistant_content
    from ouroboros.context_measurement import _compact_json
    from ouroboros.context_view_facts import producer_parts
    from ouroboros.llm_messages import DISPLAY_KEY
    from ouroboros.openai_responses_custody import retain_items
    from ouroboros.reasoning_artifacts import reasoning_row_chars

    # 1. Direct Anthropic native custody thinking + redacted_thinking blocks split into reasoning.
    native_msg = retain_native_assistant_content(
        {
            "role": "assistant",
            "content": "Checking.",
            "tool_calls": [{"id": "tu_1", "type": "function", "function": {"name": "run_command", "arguments": '{"cmd":"ls"}'}}],
        },
        [
            {"type": "thinking", "thinking": "Step by step reasoning " * 120, "signature": "sig_abc"},
            {"type": "redacted_thinking", "data": "R" * 1200},
            {"type": "text", "text": "Checking."},
            {"type": "tool_use", "id": "tu_1", "name": "run_command", "input": {"cmd": "ls"}},
        ],
        {"provider": "anthropic", "resolved_model": "claude-opus-4-6", "base_url": "https://api.anthropic.com"},
    )
    assert reasoning_row_chars(native_msg, _compact_json, raw_row=native_msg) >= 3500
    msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}, native_msg, {"role": "tool", "tool_call_id": "tu_1", "content": "ok"}]
    parts = producer_parts(msgs, [], provider="anthropic", mode="low")
    assert sum(tok for kind, _n, _r, tok in parts if kind == "reasoning") >= 800

    # 2. OpenAI Responses Cyrillic reasoning summary matches UTF-8 byte weight (2 bytes per Cyrillic char).
    cyr = "Д" * 1000
    resp_msg = retain_items(
        {"role": "assistant", "content": "ok", "tool_calls": [{"id": "fc_2", "type": "function", "function": {"name": "run_command", "arguments": "{}"}}]},
        [
            {"type": "reasoning", "id": "rs_2", "summary": [{"type": "summary_text", "text": cyr}]},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "ok"}]},
            {"type": "function_call", "call_id": "fc_2", "name": "run_command", "arguments": "{}"},
        ],
        {"provider": "openai", "resolved_model": "gpt-5.4", "api_surface": "responses", "base_url": "https://api.openai.com/v1"},
        "completed",
    )
    assert reasoning_row_chars(resp_msg, _compact_json, raw_row=resp_msg) >= 2000

    # 3. Local _display reasoning preamble counts serialized JSON length (newlines escaped as \n = 2 chars).
    local_msg = {
        "role": "assistant",
        "content": "<think>" + ("a\n" * 50) + "</think>ok",
        DISPLAY_KEY: {"text": "ok"},
    }
    expected_delta = len(_compact_json(local_msg["content"])) - len(_compact_json("ok"))
    assert reasoning_row_chars(local_msg, _compact_json, raw_row=local_msg) == expected_delta


def test_low_request_context_budget_and_floor_allowances_under_tight_and_saturated_windows():
    from ouroboros.context_budget import request_context_budget
    from ouroboros.memory_floor import floor_allowances

    # 320K window, 65,536 reserve, 2 margins, 252K fixed input: no contradiction between free and target_deficit.
    b320 = request_context_budget(
        window_tokens=320_000, output_reserve_tokens=65_536, non_memory_tokens=252_000,
        target_tokens=250_000, margin_count=2, target_input_only=True,
    )
    assert b320["free_tokens"] == -2_000 and b320["target_deficit_tokens"] == 2_000
    assert b320["with_margin_tokens"] == 0 and b320["without_margin_tokens"] == 0

    # 260K window, 65,536 reserve, 210K fixed input: effective input is 194,464 -> deficit 15,536.
    b260 = request_context_budget(
        window_tokens=260_000, output_reserve_tokens=65_536, non_memory_tokens=210_000,
        target_tokens=250_000, margin_count=2, target_input_only=True,
    )
    assert b260["free_tokens"] == -15_536 and b260["target_deficit_tokens"] == 15_536

    # Saturated 400K window (310K fixed > 400K - 65,536 - 100K): budget must remain non-None (no 0 < 0 clamp bug).
    fa = floor_allowances(
        window_tokens=400_000, output_reserve_tokens=65_536, non_memory_tokens=310_000,
        target_tokens=250_000, work_room_levels=2, target_input_only=True,
    )
    assert fa["budget"] == 0 and fa["window"] == 0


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
