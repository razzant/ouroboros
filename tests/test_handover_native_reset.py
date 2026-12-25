"""Active-turn repair survives Main's actual wait and canonical reprepare."""

from copy import deepcopy

import pytest

from ouroboros.llm_messages import STABLE_PREFIX_BLOCKS_KEY
from ouroboros.context_budget import bound_host_row
from ouroboros.send_clock import CLOCK_NOTE_PREFIX, CLOCK_ROW_NAME
from ouroboros import loop
from ouroboros.llm_claudexor import ModelTurnState
from tests.test_llm_claudexor import EARLIER, ROUTE, TURN, ledger, result
from tests.test_llm_claudexor import setup as gateway_fixture, turn_engine as engine_fixture
from tests.test_model_wait import live_wait as wait_fixture
from tests.test_subscription_main_wait import ROUTE_B, _without_context_facts, main_call as main_fixture

setup = gateway_fixture
turn_engine = engine_fixture
live_wait = wait_fixture
main_call = main_fixture


@pytest.mark.parametrize(("route", "quota_wait"), [(ROUTE, False), (ROUTE_B, False), (ROUTE_B, True)],
                         ids=["same-account-repair", "changed-account-repair", "changed-account-quota-wait"])
def test_main_dual_token_reset_survives_wait_reprepare_and_adopts_new_envelope(main_call, turn_engine, route, quota_wait):
    ctx, gateway, controller, events, _decide, observations = main_call
    original = deepcopy(ctx.messages)
    slot = ModelTurnState(deepcopy(EARLIER))
    ctx.tools._ctx.model_turn_state = slot
    failure = result(outcome="failed", route=route,
                     problem={"code": "invalid_continuation", "message": "refused"})
    landed = {**result(route=route), "nativeContinuation": deepcopy(TURN)}
    gateway.results = [failure, landed]
    gateway.dispatch = ["not_started", "response_received"]
    if quota_wait:
        gateway.results.insert(0, result(outcome="failed", problem={
            "code": "subscription_window_exhausted", "message": "wait for capacity"}))
        gateway.dispatch.insert(0, "not_started")

    answer, _cost, _mode = loop._call_round_model(ctx)

    assert answer and ctx.tools._ctx.model_turn_state is slot and slot.envelope == TURN
    assert gateway.uploads[0][0]["nativeContinuation"] == EARLIER
    assert gateway.uploads[-1][0]["nativeContinuation"] is None
    assert len(gateway.accepted_operations) == 2 + int(quota_wait)
    expected = deepcopy(original)
    for message in expected:
        message.pop("nativeContinuation", None)
    # A Main round seals one clock line into the repaired send and, once it answers, appends
    # exactly that line to the canonical transcript (``send_clock``).
    sent = _without_context_facts(gateway.uploads[-1][0]["messages"], physical=True)
    clock = sent[-1]
    assert clock["content"].startswith(CLOCK_NOTE_PREFIX)
    # The canonical line is typed host state bound to its text; the wire carries the text alone.
    assert _without_context_facts(ctx.messages) == [*expected, bound_host_row(CLOCK_ROW_NAME, clock["content"])]
    # The canonical system message carries the builder's host-only stable-prefix
    # declaration; the Codex send copy pops it (llm_claudexor._request).
    wire_expected = deepcopy(expected)
    wire_expected[0].pop(STABLE_PREFIX_BLOCKS_KEY, None)
    assert sent == [*wire_expected, clock]
    assert ctx.context_fit_plan.core_sha256 == "a" * 64
    assert any(item["model_route"] == route for item in observations)
    rows = ledger(ctx.drive_root)
    assert [row["state"] for row in rows].count("released") == 1 + int(quota_wait)
    assert [row["state"] for row in rows].count("settled") == 1
    # One current row per attempt: the answered attempt's row keeps its dispatch context.
    final_dispatch = [row for row in rows if row["state"] == "settled"][-1]
    assert final_dispatch["physical_context"]["route_fp"] == f"capacity-{route['credentialProfileId']}"
    if quota_wait:
        waits = [event for event in list(events.queue) if event.get("type") == "task_model_wait"]
        assert waits and waits[-1]["state"] == "resolved"
