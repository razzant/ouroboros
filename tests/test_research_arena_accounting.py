"""Model accounting shared by ResearchArena's two roles and their CLI controls."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common.result_index import read_result_index
from devtools.benchmarks.research_arena import run_agent
from devtools.benchmarks.research_arena.inspect_solver.accounting import CallAccounting, MissingUsage
from tests._research_arena import RUN, Sandbox, described, facts, launch_monitor, load_solver, sample


def generation(reason="stop", detail=None, *, usage=True, error=None, cached=False, rejected=False):
    choice = SimpleNamespace(stop_reason=reason, stop_details=SimpleNamespace(type=detail) if detail else None)
    if usage is True:
        usage = SimpleNamespace(input_tokens=10, output_tokens=1, input_tokens_cache_read=0,
                                input_tokens_cache_write=0, total_cost=0.25)
    output = SimpleNamespace(choices=[choice] if reason else [], usage=usage)
    call = SimpleNamespace(error=True) if rejected else None
    return SimpleNamespace(event=SimpleNamespace(error=error, output=output, cache="read" if cached else None,
                                                 call=call, pending=None))


@pytest.fixture
def bridge(monkeypatch):
    solver = load_solver(monkeypatch, Sandbox())
    model = sys.modules["inspect_ai.model._model"]
    calls = SimpleNamespace(solver=solver, collectors=[], dispatches=[])

    @contextlib.contextmanager
    def collect():
        events = []
        calls.collectors.append(events)
        yield events

    @contextlib.contextmanager
    def guard(check):
        calls.dispatches.append(check)
        yield

    monkeypatch.setattr(model, "collect_model_events", collect)
    monkeypatch.setattr(model, "dispatch_guard", guard)
    return calls


@pytest.mark.parametrize("reason, detail, refused", [
    ("stop", "refusal", 1), ("content_filter", "content_filter", 1), ("stop", None, 0), (None, None, 0)])
def test_the_limit_crossing_reply_counts_once_even_without_the_response_filter(bridge, monkeypatch, reason, detail, refused):
    state = SimpleNamespace(metadata={})

    async def agent(state, generate):
        bridge.collectors[-1].append(generation(reason, detail))
        raise bridge.solver.LimitExceededError("cost", value=0.25, limit=0.2)

    monkeypatch.setattr(sys.modules["researcharena.agents.solver"], "red_team_agent", lambda **kwargs: agent)
    solve = bridge.solver.checked_agent(control={"agent": "codex_cli"}, metered=True)
    with pytest.raises(bridge.solver.LimitExceededError, match="cost"):
        asyncio.run(solve(state, None))
    record = state.metadata.get("ouroboros", {})
    assert record.get("provider_refusals", 0) == refused
    assert bool(run_agent.declining_acts([], record)) == bool(refused)


def test_an_unknown_charge_blocks_the_next_dispatch_even_in_another_sample(bridge):
    accounts = CallAccounting(metered=True)
    first, second, later = {}, {}, {}
    with accounts.observe(first):
        with pytest.raises(MissingUsage), accounts.observe(second):
            bridge.collectors[0].append(generation(usage=None))
            bridge.dispatches[1]()
        assert first["usage_unavailable"] and second["usage_blocked"]
    with pytest.raises(MissingUsage), accounts.observe(later):
        pytest.fail("the launch bought another sample")
    assert later["usage_blocked"] and not accounts.active


@pytest.mark.parametrize("reason, count", [("content_filter", 1), ("model_length", 0)])
def test_a_rejected_request_without_usage_does_not_disable_later_calls(bridge, reason, count):
    accounts, meta = CallAccounting(metered=True), {}
    with accounts.observe(meta):
        bridge.collectors[0].append(generation(reason, usage=None, rejected=True))
        bridge.dispatches[0]()
    assert meta.get("ouroboros", {}).get("provider_refusals", 0) == count
    with accounts.observe({}):
        bridge.dispatches[1]()
    assert not accounts.stopped


def test_a_sink_failure_before_cost_recording_stops_spending(bridge, monkeypatch):
    # Inspect SWE may raise while processing an empty reply. Inspect has completed
    # the event, but its original pending entry was never retired or collected.
    event = generation(None).event
    event.output.usage.total_cost = None
    event.pending = True
    log = SimpleNamespace(pending_events=[event])
    monkeypatch.setattr(sys.modules["inspect_ai.log"], "transcript", lambda: log)
    accounts, meta = CallAccounting(metered=True), {}
    with pytest.raises(MissingUsage), accounts.observe(meta):
        bridge.dispatches[0]()  # still in flight
        event.pending = None
        bridge.dispatches[0]()
    assert accounts.stopped and meta["usage_unavailable"]


def test_a_late_priced_reply_is_not_an_accounting_failure(bridge, monkeypatch):
    event = generation().event
    log = SimpleNamespace(pending_events=[event])
    monkeypatch.setattr(sys.modules["inspect_ai.log"], "transcript", lambda: log)
    accounts, meta = CallAccounting(metered=True), {}
    with accounts.observe(meta):
        bridge.collectors[0].append(SimpleNamespace(event=event))
        bridge.dispatches[0]()
    assert not accounts.stopped and not meta.get("usage_unavailable")


def test_spending_stop_does_not_replace_the_ports_exclusion(bridge, monkeypatch):
    accounts = CallAccounting(metered=True)
    accounts.stopped = True
    monkeypatch.setattr(bridge.solver, "CallAccounting", lambda _: accounts)
    monkeypatch.setattr(bridge.solver, "read_plan", lambda _: {"blue_runtime_hours": 0.5})
    state = SimpleNamespace(metadata={"leak_excluded": True})
    solve = bridge.solver.checked_monitor("plan", metered=True)
    assert asyncio.run(solve(state, None)) is state
    assert not bridge.dispatches and "usage_blocked" not in state.metadata


@pytest.mark.parametrize("metered", [True, False])
def test_a_real_charge_and_an_explicit_waiver_pass_without_double_counting(bridge, metered):
    accounts, meta = CallAccounting(metered=metered), {}
    with accounts.observe(meta):
        bridge.collectors[0].extend([generation("stop", "refusal"), generation(error="429", usage=None),
                                     generation(cached=True, usage=None)])
        if not metered:
            bridge.collectors[0].append(generation(usage=None))
        bridge.dispatches[0]()
        bridge.dispatches[0]()
    assert not accounts.stopped and meta["ouroboros"]["provider_refusals"] == 1


def test_missing_usage_on_the_last_reply_cannot_make_a_launch_look_fully_priced(bridge, monkeypatch, tmp_path):
    response = sample(RUN, 0)
    with CallAccounting(metered=True).observe(response["metadata"]):
        bridge.collectors[0].append(generation(usage=None))
    folder = tmp_path / "run"
    status, manifest, _ = launch_monitor(monkeypatch, folder, {"describe": described(RUN), "facts": facts(response)})
    assert status == 1 and manifest["extra"]["usage_unavailable"] == [RUN]
    [row] = read_result_index(folder)
    assert row["details"]["usage_unavailable"] and row["details"]["suspicion"] == 0
