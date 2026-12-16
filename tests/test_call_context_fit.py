"""The one reply allowance of a prepared Main candidate (``context_budget.reply_allowance_tokens``).

Owner decisions 2026-10-05 (1A 2A 3A): the Nano target sizes the input; the reply follows
the KNOWN route window; an unknown window is stood in for by the owner's Nano target; the
slack on an approximate count is an eighth of the window; the reply never goes below the
floor (8,192, or the caller's own ceiling when that is smaller) and never above the ceiling.
Low and Max keep the reserve the fit charged (65,536) as their floor; a Main ceiling above it (#4392) exists only
on a stated route maximum inside a known total window and follows that window down to the reserve.
"""

import math

import pytest

from ouroboros.context_budget import (
    MAIN_REPLY_CEILING_TOKENS,
    MAIN_REPLY_RESERVE_TOKENS,
    NANO_MIN_HEADROOM_TOKENS,
    OWNER_NANO_TARGET_TOKENS,
    RECLAIM_LOW_WATER_DIVISOR,
    exact_reply_shortfall,
    main_reply_ceiling,
    main_reply_may_grow,
    reply_allowance_tokens,
)

C = 65_536
INCIDENT_DENSITY = 0.835284798376117  # the fresh route witness of the Codex Cowork incident (scout S2)


@pytest.mark.parametrize(("provider", "state", "prior", "sent"), [
    pytest.param("openrouter", "unresolved", None, True, id="failed-api-send"),
    pytest.param("claudexor", "settled", None, False, id="engine-fit-only"),
    pytest.param("openrouter", "released", None, False, id="proved-unsent"),
    pytest.param("openrouter", "unresolved", "this-attempt", False, id="preceding-attempt"),
])
def test_failed_attempt_facts_distinguish_wire_reply_from_fit(tmp_path, monkeypatch, provider, state, prior, sent):
    from ouroboros import loop_llm_call
    from ouroboros.primary_route_observation import failed_attempt_facts
    from ouroboros.usage_accounting import PhysicalAttemptCapture

    model = "claudexor::codex=fixture" if provider == "claudexor" else "vendor/fixture-model"
    error = RuntimeError("fixture failure")
    error.physical_attempt_capture = PhysicalAttemptCapture("this-attempt", model, provider, state, "canonical_json_v1",
                                                            max_completion_tokens=131_072)
    usage = {"_context_prompt_estimate": 42, "_context_reply_allowance_tokens": 524_288}
    monkeypatch.setattr(loop_llm_call, "canonical_owner_root", lambda root: root)
    (tmp_path / "logs").mkdir()
    loop_llm_call._record_llm_call_error(error, loop_llm_call._LlmErrorContext(
        task_id="fixture", task_type="task", execution_id="run", round_id="run:round:1", llm_call_id="call", round_idx=1,
        attempt=0, model=model, use_local=False, request_ref=None, drive_logs=tmp_path / "logs", event_queue=None,
        accumulated_usage=usage, prior_attempt_id=prior))
    facts = failed_attempt_facts(usage, model, False)
    assert ("sent reply allowance 131,072" in facts) is sent
    assert ("planned reply cap 524,288" in facts) is (not sent)


def _nano(input_tokens, *, raw=None, window=None, owner=True, ceiling=C, exact=False):
    return reply_allowance_tokens(caller_max_tokens=ceiling, nano=True, owner_nano=owner, input_tokens=input_tokens,
                                  raw_input_tokens=raw, window_tokens=window, exact=exact)


def test_the_incident_requests_get_the_whole_ceiling_on_their_million_token_window():
    raw = 84_677
    calibrated = math.ceil(raw * INCIDENT_DENSITY)
    assert calibrated == 70_730  # what Main recorded for round 30 of the incident
    for growth in range(0, 6 * 28, 28):  # the six retries each stacked one clock line (+28 estimated tokens)
        assert _nano(calibrated + growth, raw=raw + growth, window=1_000_000) == C


def test_the_known_window_branch_is_continuous_and_monotone():
    window = 128_000
    assert _nano(62_464, window=window) == 49_536
    assert _nano(62_465, window=window) == 49_535
    assert _nano(46_464, window=window) == C and _nano(46_465, window=window) == C - 1
    values = [_nano(tokens, window=window) for tokens in range(0, window + 10_000, 997)]
    assert values == sorted(values, reverse=True)
    assert min(values) == NANO_MIN_HEADROOM_TOKENS and max(values) == C


def test_a_cold_install_on_a_128k_window_gets_the_room_the_window_leaves():
    assert _nano(91_677, raw=91_677, window=128_000) == 20_323  # density 1.0: 128,000 - 91,677 - 16,000


def test_the_raw_estimate_admits_when_it_is_the_larger_one():
    assert _nano(92_000, raw=110_000, window=128_000) == NANO_MIN_HEADROOM_TOKENS  # 128,000 - 110,000 - 16,000 < 8,192
    assert _nano(92_000, raw=80_000, window=128_000) == 20_000  # the calibrated count is the larger one


def test_an_exact_count_needs_no_slack_and_may_raise_an_over_cautious_estimate():
    window = 128_000
    assert _nano(80_000, raw=110_000, window=window, exact=True) == 48_000
    assert _nano(80_000, raw=110_000, window=window) == NANO_MIN_HEADROOM_TOKENS
    assert _nano(119_808, window=window, exact=True) == NANO_MIN_HEADROOM_TOKENS  # exactly the floor left
    assert not exact_reply_shortfall(caller_max_tokens=C, nano=True, input_tokens=119_808, window_tokens=window)
    assert exact_reply_shortfall(caller_max_tokens=C, nano=True, input_tokens=119_809, window_tokens=window)
    assert not exact_reply_shortfall(caller_max_tokens=C, nano=True, input_tokens=200_000, window_tokens=None)


def test_an_unknown_window_lets_the_owner_nano_target_stand_in():
    assert _nano(70_730) == 14_270
    assert _nano(91_677) == NANO_MIN_HEADROOM_TOKENS
    assert _nano(OWNER_NANO_TARGET_TOKENS - C - 1) == C  # the target has room for the whole ceiling
    assert _nano(70_730, owner=False) == C  # a Nano the window chose answers to the window alone


@pytest.mark.parametrize("ceiling", [4_096, 2_048, 256])
def test_a_ceiling_below_the_floor_is_never_raised(ceiling):
    assert _nano(10, ceiling=ceiling) == ceiling
    assert _nano(10, window=128_000, ceiling=ceiling) == ceiling
    assert _nano(127_000, window=128_000, ceiling=ceiling) == ceiling
    assert _nano(127_000, window=128_000, ceiling=ceiling, exact=True) == ceiling
    assert exact_reply_shortfall(caller_max_tokens=ceiling, nano=True, input_tokens=128_000 - ceiling + 1,
                                 window_tokens=128_000)
    assert not exact_reply_shortfall(caller_max_tokens=ceiling, nano=True, input_tokens=128_000 - ceiling,
                                     window_tokens=128_000)


@pytest.mark.parametrize(("input_tokens", "raw", "window"), [
    (0, 0, None),
    (70_730, 84_677, 128_000),
    (127_000, 127_000, 1_000_000),
    (300_000, 400_000, None),
])
def test_low_and_max_get_the_caller_ceiling_up_to_their_reserve(window, input_tokens, raw):
    for exact in (False, True):
        assert reply_allowance_tokens(caller_max_tokens=C, nano=False, owner_nano=False, input_tokens=input_tokens,
                                      raw_input_tokens=raw, window_tokens=window, exact=exact) == C


@pytest.mark.parametrize(("window", "input_tokens", "expected"), [
    (1_048_576, 110_000, MAIN_REPLY_CEILING_TOKENS),  # the benchmark's window: the whole raised ceiling
    (262_144, 120_000, 109_376),  # the room the input left beside the slack: 262,144 - 120,000 - 32,768
    (200_000, 110_000, MAIN_REPLY_RESERVE_TOKENS),  # a smaller window keeps the reserve its fit charged, as today
    (128_000, 60_000, MAIN_REPLY_RESERVE_TOKENS),
])
def test_a_raised_low_max_ceiling_follows_the_known_window_and_never_takes_input_room(window, input_tokens, expected):
    """The input keeps the room it has today on every window: the reply above the reserve is only what the window
    leaves after the input and its slack, and the floor stays the reserve the fit kept for the reply."""
    raised = main_reply_ceiling(C, 131_072, True)
    assert raised == MAIN_REPLY_CEILING_TOKENS
    reply = reply_allowance_tokens(caller_max_tokens=raised, nano=False, owner_nano=False,
                                   input_tokens=input_tokens, window_tokens=window)
    assert reply == expected and reply >= C
    assert reply == C or input_tokens + reply + math.ceil(window / RECLAIM_LOW_WATER_DIVISOR) <= window
    # The same rule at today's ceiling sends today's reply: nothing changes below the reserve.
    assert reply_allowance_tokens(caller_max_tokens=C, nano=False, owner_nano=False, input_tokens=input_tokens,
                                  window_tokens=window) == C


@pytest.mark.parametrize(("reserve", "proof", "total", "expected", "owned"), [
    (C, 0, True, C, C),  # no stated maximum (direct Anthropic, OpenAI, DeepSeek): what every route was sent
    (C, 131_072, False, C, C),  # a stated maximum without a known total window
    (C, 128_000, True, 128_000, 128_000),  # an acknowledged 128,000 is asked whole
    (C, 943_718, True, MAIN_REPLY_CEILING_TOKENS, 943_718),  # never above the ceiling unless the owner stated it
    (32_768, 32_768, True, 32_768, 32_768),  # a route maximum below the reserve still lowers both
    (4_096, 0, False, 4_096, 4_096),  # a lower known limit (an owner's cap, a legacy ceiling) stays the reserve
])
def test_a_main_ceiling_rises_only_on_a_stated_maximum_inside_a_known_total(reserve, proof, total, expected, owned):
    assert main_reply_ceiling(reserve, proof, total) == expected
    assert main_reply_ceiling(reserve, proof, total, owner=True) == owned


@pytest.mark.parametrize(("book", "hinted", "basis", "grows"), [
    (0, False, "fresh_route_usage", True),
    (0, False, "refused_input", True),
    (40_000, False, "fresh_route_usage", False),  # a required handbook keeps the reply it had without the book
    (0, True, "fresh_route_usage", False),  # a hinted start keeps the reply its scope was learned with
    (0, False, "cold_estimate", True),  # cold estimates grow only inside windows COLD_START_TOKEN_DENSITY leaves room for
])
def test_a_raised_ceiling_waits_for_the_facts_that_keep_the_input_whole(book, hinted, basis, grows):
    assert main_reply_may_grow(required_book_tokens=book, hinted_start=hinted, measurement_basis=basis) is grows
    # Two-direction guard on COLD_START_TOKEN_DENSITY inside reply_allowance_tokens:
    # 1M window has ample room for 131,072 on Round 1; 200k window with 80k raw input holds 65,536 only because of 1.65x.
    assert reply_allowance_tokens(
        caller_max_tokens=131_072, nano=False, owner_nano=False, input_tokens=50_000,
        raw_input_tokens=50_000, window_tokens=1_048_576, cold_estimate=True,
    ) == 131_072
    assert reply_allowance_tokens(
        caller_max_tokens=131_072, nano=False, owner_nano=False, input_tokens=80_000,
        raw_input_tokens=80_000, window_tokens=200_000, cold_estimate=True,
    ) == 65_536
    assert main_reply_may_grow(required_book_tokens=0, hinted_start=False, measurement_basis="cold_estimate", nano=True) is False


def test_the_slack_is_an_eighth_of_the_route_window_not_of_the_target():
    window = 128_000
    slack = math.ceil(window / RECLAIM_LOW_WATER_DIVISOR)
    assert slack == 16_000  # the reclaim landing helper would say ceil(min(85,000, W) / 8) = 10,625
    assert _nano(60_000, window=window) == window - 60_000 - slack
