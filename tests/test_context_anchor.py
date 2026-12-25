"""Main measures its window on its own conversation (``context_anchor``).

17.10.2026: a 900k release task borrowed the token density of another task's 97k helper
request, was told ``free 171,453`` while its previous request was already 874,829 tokens,
stopped folding and died on a window refusal. These pins keep the estimate this
conversation's own and keep a stated window honest against what the model accepted.
"""

from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import pytest


@pytest.fixture(autouse=True)
def isolated_window_store(tmp_path, monkeypatch):
    from ouroboros import capability_evidence
    monkeypatch.setattr(capability_evidence, "canonical_evidence_root", lambda: tmp_path)

from ouroboros.context_anchor import (
    ACCEPTED_INPUTS_KEY, INPUT_ANCHOR_KEY, InputAnchor, main_input_anchor, record_input_anchor,
)


def _plan(*, model: str = "claudexor::codex/gpt-6-astra", provider: str = "claudexor", window: int = 872_000):
    from ouroboros.context_fit import ContextFitPlan, ContextFitProjection

    projection = lambda mode: ContextFitProjection(mode=mode, system_content_json=json.dumps(mode),  # noqa: E731
                                                   estimated_tokens=10, calibrated_tokens=10, calibration_ratio=1.0)
    return ContextFitPlan(  # one pinned account: an answer naming no route is its own (``observed_plan``)
        core_sha256="a" * 64, preferred_mode="max", initial_mode="max", model=model, provider=provider,
        route_fp="route-account-1", status="confirmed", stale=False, window_tokens=window,
        output_reserve_tokens=65_536, user_content_json=json.dumps("go"), account_pin="account-1",
        max_projection=projection("max"), low_projection=projection("low"))


def _settled(usage: dict, *, prompt: int, estimate: int, provider: str = "claudexor", cached: int = 0,
             substituted: list | None = None) -> dict:
    usage["_last_round_cache_usage"] = {"round": 7, "model": "gpt-6-astra", "provider": provider,
                                        "prompt_tokens": prompt, "cached_tokens": cached, "cache_write_tokens": 0}
    usage["_context_raw_input_tokens"] = estimate
    usage["_model_substitutions"] = substituted or []
    return usage


def _accept(usage: dict, plan, **kwargs) -> None:
    """The dispatch's call. Without image preparation the bytes sent count what the transcript counts (B = P);
    ``test_the_density_is_learned_on_the_sent_bytes_and_the_input_carried_forward`` separates them."""
    record_input_anchor(usage, plan, estimate_tokens=usage["_context_raw_input_tokens"], **kwargs)


def test_an_accepted_request_becomes_the_anchor_and_raises_the_floor():
    plan, usage = _plan(), {}
    _accept(_settled(usage, prompt=874_829, estimate=795_458, cached=873_216), plan, round_idx=1481)
    anchor, floor = main_input_anchor(usage, plan, rewrite_epoch=0)
    assert anchor == InputAnchor(input_tokens=874_829, estimate_tokens=795_458, round=1481, rewritten=False,
                                 transcript_tokens=795_458)
    assert floor == 874_829
    # A later, smaller accepted request moves the anchor but never lowers the floor.
    _accept(_settled(usage, prompt=600_000, estimate=550_000), plan, round_idx=1490)
    anchor, floor = main_input_anchor(usage, plan, rewrite_epoch=0)
    assert anchor.input_tokens == 600_000 and floor == 874_829


def test_an_account_rotation_and_another_model_have_no_anchor():
    plan, usage = _plan(), {}
    _accept(_settled(usage, prompt=500_000, estimate=480_000), plan, round_idx=3)
    rotated = SimpleNamespace(model=plan.model, provider=plan.provider)  # a new route fingerprint, same model
    assert main_input_anchor(usage, rotated, rewrite_epoch=0) == (None, None)
    other = SimpleNamespace(model="anthropic/claude-opus-5.5", provider="openrouter")
    assert main_input_anchor(usage, other, rewrite_epoch=0) == (None, None)


def test_each_model_keeps_its_own_anchor_so_a_return_after_a_fallback_stays_measured():
    """Both directions: a fallback's acceptance is its own anchor and never erases the primary's."""
    primary, usage = _plan(), {}
    fallback = _plan(model="claudexor::codex/gpt-6.1-sol")
    _accept(_settled(usage, prompt=874_829, estimate=795_458), primary, round_idx=10)
    _accept(_settled(usage, prompt=120_000, estimate=100_000), fallback, round_idx=11)
    assert main_input_anchor(usage, primary, rewrite_epoch=0)[0].input_tokens == 874_829
    assert main_input_anchor(usage, fallback, rewrite_epoch=0)[0].input_tokens == 120_000
    assert len(usage[INPUT_ANCHOR_KEY]) == 2


def test_a_substituted_answer_or_unknown_cache_semantics_leave_the_anchor_unchanged():
    plan, usage = _plan(), {}
    _accept(_settled(usage, prompt=400_000, estimate=380_000), plan, round_idx=2)
    _accept(_settled(usage, prompt=900_000, estimate=380_000,
                                 substituted=[{"requested": "a", "observed": "b"}]), plan, round_idx=3)
    assert main_input_anchor(usage, plan, rewrite_epoch=0)[0].input_tokens == 400_000  # a substitute teaches nothing
    unknown = _plan(model="gigachat/max", provider="gigachat")
    _accept(_settled(usage, prompt=50_000, estimate=40_000, provider="gigachat", cached=30_000),
                        unknown, round_idx=4)
    assert main_input_anchor(usage, unknown, rewrite_epoch=0) == (None, None)
    _accept(_settled(usage, prompt=50_000, estimate=40_000, provider="gigachat"), unknown, round_idx=5)
    assert main_input_anchor(usage, unknown, rewrite_epoch=0)[0].input_tokens == 50_000  # no cache: a total


@pytest.mark.parametrize("served", ["first", "second", ""], ids=["same-instance", "new-instance", "instance-unproved"])
def test_an_accepted_local_count_needs_its_own_tokenizer_for_a_new_anchor(served, monkeypatch):
    from ouroboros import capability_evidence, context_window

    plan = replace(_plan(model="local-fixture", provider="local", window=80_000),
                   density_scope="first", cold_sample=("route-account-1", "local-fixture", 20_000, 1.5, "medium"))
    usage = _settled({}, prompt=24_000, estimate=20_000, provider="local")
    _accept(usage, plan, round_idx=1, candidate=SimpleNamespace(density_scope="first"))
    assert main_input_anchor(usage, plan)[0].input_tokens == 24_000
    observations, prices = [], []
    monkeypatch.setattr(context_window, "record_observation", lambda *a, **kw: observations.append(kw))
    monkeypatch.setattr(capability_evidence, "record_token_density", lambda *a, **kw: prices.append(kw))
    _settled(usage, prompt=30_000, estimate=20_000, provider="local")
    answered = record_input_anchor(usage, plan, round_idx=2, estimate_tokens=20_000,
                                   candidate=SimpleNamespace(density_scope=served, prompt_tokens_exact=30_000),
                                   start_price={"calibration": "local-fixture"})
    assert answered.density_scope == served
    anchor, floor = main_input_anchor(usage, answered)
    if served != "first":
        assert answered.cold_sample is None and main_input_anchor(usage, plan)[1] == 24_000
    if served:
        assert (anchor.input_tokens, floor) == (30_000, 30_000)
        assert [row["accepted"] for row in observations] == [30_000]
        assert [row["tokenizer"] for row in prices] == [served]
    else:
        assert (anchor, floor) == (None, None)
        assert observations == prices == []


def test_a_count_that_cannot_be_this_requests_input_teaches_nothing():
    plan, usage = _plan(), {}
    _accept(_settled(usage, prompt=20, estimate=20_000), plan, round_idx=1)  # a delta or a stub
    assert main_input_anchor(usage, plan, rewrite_epoch=0) == (None, None)
    _accept(_settled(usage, prompt=31_000, estimate=20_000), plan, round_idx=2)  # a dense tokenizer
    assert main_input_anchor(usage, plan, rewrite_epoch=0)[0].input_tokens == 31_000


def test_a_gateway_that_counts_the_cache_read_twice_teaches_nothing():
    """Both directions: 2 x cached (+-1) is the gateway's double count, an honest cached row is a total."""
    plan, usage = _plan(model="openrouter::google/gemini-3.6-flash", provider="openrouter"), {}
    _accept(_settled(usage, prompt=2 * 300_000 - 1, estimate=310_000, provider="openrouter",
                                 cached=300_000), plan, round_idx=4)
    assert main_input_anchor(usage, plan, rewrite_epoch=0) == (None, None)  # no anchor, no inflated floor
    _accept(_settled(usage, prompt=320_000, estimate=310_000, provider="openrouter", cached=300_000),
                        plan, round_idx=5)
    assert main_input_anchor(usage, plan, rewrite_epoch=0)[0].input_tokens == 320_000


def test_a_rewrite_since_the_anchor_is_named():
    from ouroboros.transcript_prefix import rewrite_epoch, sanction_rewrite

    plan, usage, slot = _plan(), {}, SimpleNamespace()
    _accept(_settled(usage, prompt=300_000, estimate=290_000), plan, round_idx=9,
                        rewrite_epoch=rewrite_epoch(slot))
    assert main_input_anchor(usage, plan, rewrite_epoch=rewrite_epoch(slot))[0].rewritten is False
    sanction_rewrite(slot, "compaction")
    assert main_input_anchor(usage, plan, rewrite_epoch=rewrite_epoch(slot))[0].rewritten is True


def test_measurement_uses_this_conversations_anchor_before_other_witnesses(monkeypatch, tmp_path):
    """Without a usable witness the estimate stays cold; a task anchor always wins."""
    from ouroboros import capability_evidence
    from ouroboros.context_fit import estimate_context_prompt_tokens, measure_main_fit

    monkeypatch.setattr(capability_evidence, "resolve_main_token_density",
                        lambda *_a, **_kw: (1.0, "cold_estimate"))
    plan = _plan(window=1_000_000)
    messages = plan.messages_for("max")
    raw = estimate_context_prompt_tokens(messages, [], provider=plan.provider)
    cold = measure_main_fit(plan, messages, [], profile="owner_max", rendered_mode="max", round_id="r")
    assert cold.measurement.estimated_input_tokens == raw  # cold chars/4, the witness is never read
    assert cold.measurement.measurement_basis == "cold_estimate" and cold.measurement.anchor_input_tokens is None
    anchor = InputAnchor(input_tokens=874_829, estimate_tokens=795_458, round=1481)
    measured = measure_main_fit(plan, messages, [], profile="owner_max", rendered_mode="max", round_id="r",
                                anchor=anchor)
    assert measured.measurement.estimated_input_tokens == -(-raw * 874_829 // 795_458)
    assert measured.measurement.measurement_basis == "fresh_route_usage"
    assert (measured.measurement.anchor_input_tokens, measured.measurement.anchor_round) == (874_829, 1481)


def test_the_density_is_learned_on_the_sent_bytes_and_the_input_carried_forward(monkeypatch):
    """3 Nov 2026 witness: an image the send captioned left the transcript's estimate P at 101,406 while the
    bytes the provider counted (U = 130,326) had the estimator count B = 130,326. Dividing by P taught 1.285, and
    the next admission multiplied it onto captioned bytes again. The density is U / B; the round's estimate stays
    U plus the transcript's growth since, ``U + (P' - P) * U / B``, so no caption-sized room appears either."""
    from ouroboros import capability_evidence
    from ouroboros.context_fit import estimate_context_prompt_tokens, measure_main_fit

    monkeypatch.setattr(capability_evidence, "resolve_main_token_density", lambda *_a, **_kw: (1.0, "cold_estimate"))
    plan, usage = _plan(window=200_000), {}
    record_input_anchor(_settled(usage, prompt=130_326, estimate=101_406), plan, round_idx=1, estimate_tokens=130_326)
    anchor, floor = main_input_anchor(usage, plan, rewrite_epoch=0)
    assert (anchor.density, anchor.transcript_tokens, floor) == (1.0, 101_406, 130_326)
    messages = [*plan.messages_for("max"), {"role": "user", "content": "w" * 4 * 101_700}]
    raw = estimate_context_prompt_tokens(messages, [], provider=plan.provider)
    fit = measure_main_fit(plan, messages, [], profile="owner_max", rendered_mode="max", round_id="r", anchor=anchor)
    assert fit.measurement.measurement_density == 1.0  # the final admission's multiplier of the sent bytes
    assert fit.measurement.estimated_input_tokens == 130_326 + raw - 101_406 and raw > 101_406
    _settled(usage, prompt=140_000, estimate=110_000)
    record_input_anchor(usage, plan, round_idx=2, estimate_tokens=None)  # no receipt named the bytes it answered
    assert main_input_anchor(usage, plan, rewrite_epoch=0) == (anchor, floor)  # unknown stays unknown
    usage[INPUT_ANCHOR_KEY][next(iter(usage[INPUT_ANCHOR_KEY]))].pop("transcript_tokens")
    assert main_input_anchor(usage, plan, rewrite_epoch=0)[0].transcript_tokens == 130_326  # an older row: P = B


def test_an_accepted_input_raises_a_known_planning_window():
    from ouroboros.context_fit import measure_main_fit

    plan = _plan(window=872_000)
    messages = plan.messages_for("max")
    above = measure_main_fit(plan, messages, [], profile="owner_max", rendered_mode="max", round_id="r",
                             accepted_input_tokens=903_762)
    assert above.measurement.capacity_total_tokens == 903_762 + 65_536
    assert above.measurement.window_reading_tokens == 872_000
    below = measure_main_fit(plan, messages, [], profile="owner_max", rendered_mode="max", round_id="r",
                             accepted_input_tokens=640_000)
    # A floor under the window cancels nothing: the stated total stands, read as a request under way reads it.
    assert below.measurement.capacity_total_tokens - below.measurement.response_reserve_tokens == 872_000 - 8_192


def test_the_facts_line_states_where_the_size_comes_from():
    from ouroboros.loop_messages import context_facts_line

    usage = {"_context_prompt_estimate": 880_000, "_context_reply_allowance_tokens": 65_536,
             "_context_capacity_total_tokens": None, "_context_window_reading_tokens": 872_000,
             "_context_accepted_input_tokens": 903_762, "_context_anchor_input_tokens": 874_829,
             "_context_anchor_round": 1481, "_context_anchor_rewritten": False}
    ctx = SimpleNamespace(accumulated_usage=usage, active_context_mode="max", active_model="codex", messages=[],
                          tool_schemas=[], context_fit_plan=None, round_idx=1482, tools=None)
    line = context_facts_line(ctx, money={})
    assert "round 1481 accepted 874,829, +5,171 since" in line
    assert "| window unknown | window evidence: largest accepted input 903,762 |" in line  # no bound plan here
    assert "free unknown" in line
    usage.update(_context_capacity_total_tokens=1_000_000, _context_window_reading_tokens=1_000_000)
    assert "free ~54,464" in context_facts_line(ctx, money={})
    usage.update(_context_anchor_input_tokens=None, _context_anchor_round=None)
    cold = context_facts_line(ctx, money={})
    assert "cold chars/4 estimate" in cold and "predicted free ~54,464" in cold
    assert ACCEPTED_INPUTS_KEY not in usage  # the line reads facts; it records nothing


@pytest.mark.parametrize(("sent", "transmitted"), [(65_536, 65_536), (None, 131_072)])
def test_acceptance_records_the_reply_its_send_asked(tmp_path, sent, transmitted):
    """#4522 review (Carbon C2): a send may hold a planned raise at the reserve; the observation keeps what was sent,
    and the plan's allowance only when no capture states one."""
    from ouroboros import capability_evidence as ce

    plan, usage = _plan(), {"_context_reply_allowance_tokens": 131_072}
    candidate = SimpleNamespace(max_completion_tokens=sent) if sent else None
    _accept(_settled(usage, prompt=100_000, estimate=100_000), plan, round_idx=1, candidate=candidate)
    [row] = ce._load(tmp_path)["main_windows"][plan.route_fp]["observations"]
    assert row["transmitted"] == transmitted


@pytest.mark.parametrize("reserve", [None, 8_192, 65_536])
def test_acceptance_records_the_planned_reserve_separately_from_the_wire(tmp_path, reserve):
    from ouroboros import capability_evidence as ce

    plan, usage = _plan(), {"_context_reply_allowance_tokens": 1_234}
    if reserve is not None:
        usage["_context_response_reserve_tokens"] = reserve
    _accept(_settled(usage, prompt=100_000, estimate=100_000), plan, round_idx=1)
    [row] = ce._load(tmp_path)["main_windows"][plan.route_fp]["observations"]
    assert row["accepted"] == 100_000 and row["transmitted"] == 1_234
    assert row["reserve"] == (plan.output_reserve_tokens if reserve is None else reserve)
