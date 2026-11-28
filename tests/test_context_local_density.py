"""Local Main's configured route owns witnesses stored as the wire model local-model."""
from dataclasses import replace
import math
from types import SimpleNamespace

import pytest

from ouroboros import capability_evidence as ce, config, context, loop
from ouroboros.context_fit import build_context_fit_plan
from tests._memory_view_context import world
from tests.test_context_comparable_density import _witness

MODEL = "local-fixture"


@pytest.fixture
def routes(monkeypatch, tmp_path):
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.setattr(ce, "_DENSITY_MEMO", {})
    local = ce.route_fingerprint(provider="local", base_url="", model=MODEL)
    remote = ce.route_fingerprint(provider="openai", base_url="", model=MODEL)
    foreign = ce.route_fingerprint(provider="local", base_url="", model="different-model")
    return local, remote, foreign


@pytest.mark.parametrize("raw,expected", [(300_000, 1.4), (299_999, 1.0), (1_200_001, 1.0)])
def test_exact_local_route_crosses_storage_keys_but_respects_size(routes, monkeypatch, tmp_path, raw, expected):
    local, remote, foreign = routes
    monkeypatch.setattr(ce, "_read", lambda root: {"token_density": {
        "local-model": {"pairs": [_witness(600_000, 1.4, route=local), _witness(600_000, 2.0, route=foreign)]},
        MODEL: {"pairs": [_witness(600_000, 0.9, route=remote)]},
    }})
    ratio, basis = ce.resolve_main_token_density(tmp_path, local, MODEL, estimate_tokens=raw)
    assert ratio == expected
    assert basis == ("fresh_route_usage" if expected == 1.4 else "cold_estimate")


def test_foreign_local_model_and_stale_or_old_basis_witnesses_cannot_calibrate(routes, monkeypatch, tmp_path):
    local, _remote, foreign = routes
    monkeypatch.setattr(ce, "_read", lambda root: {"token_density": {
        "local-model": {"pairs": [_witness(600_000, 1.4, route=foreign),
                                  _witness(600_000, 1.4, route=local, observed="2000-01-01T00:00:00Z"),
                                  _witness(600_000, 1.4, route=local, basis="raw")]},
    }})
    assert ce.resolve_main_token_density(tmp_path, local, MODEL, estimate_tokens=600_000) == (1.0, "cold_estimate")


@pytest.mark.parametrize("mode", ["max", "low", "nano"])
def test_local_witness_reaches_startup_rebind_and_first_round(routes, monkeypatch, tmp_path, mode):
    local, remote, _foreign = routes
    for model, route, ratio in (("local-model", local, 1.4), (MODEL, remote, 0.9)):
        ce.record_token_density(tmp_path, model, prompt_chars=600_000 * 4,
                                prompt_tokens=int(600_000 * ratio), route_fp=route, basis=ce.MAIN_DENSITY_BASIS,
                                view_kind="owner_turn")
    env, memory, _rooms = world(tmp_path / "world")
    task = {"type": "task", "text": "word " * 480_000, "id": "local-density", "chat_id": 1}
    core = context._capture_context_core(env, memory, task, None, None)
    evidence = SimpleNamespace(route_fp=local, status="confirmed", stale=False, window_tokens=2_000_000,
                               source="published_server_arguments", source_id="local")
    route = lambda *a, **kw: ({"model": MODEL, "provider": "local", "use_local": True}, evidence)
    monkeypatch.setattr(context, "_context_fit_route", route)
    plan = build_context_fit_plan(env, core, task, preferred_mode=mode, route_resolver=route, tool_schemas=[])
    assert plan.model == MODEL and plan.projection(mode).calibration_ratio == 1.4
    messages = plan.messages_for(mode)
    tools = SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage={}))
    # Start from a plan whose previous route used another density; rebind must look up local again.
    old = replace(plan, route_fp=remote, provider="openai")
    rebound, effective = loop._rebind_context_fit_plan(
        old, tools, messages, model=MODEL, use_local=True, tool_schemas=[], start_mode=mode)
    assert effective == mode and rebound.projection(mode).calibration_ratio == 1.4
    ctx = SimpleNamespace(context_fit_plan=rebound, active_context_mode=mode, active_model=MODEL,
                          messages=messages, tool_schemas=[], active_effort="", accumulated_usage={},
                          tools=tools, task_id="local-density", round_idx=1)
    measured = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    assert measured.measurement_basis == "fresh_route_usage" and measured.measurement_density == 1.4
    assert measured.anchor_input_tokens is None
    assert measured.estimated_input_tokens == math.ceil(measured.raw_input_tokens * 1.4)


def _instance(monkeypatch, measure, *, window=2_000_000):
    """The owned local server: ``measure(payload)`` is its exact count of a prepared candidate."""
    from ouroboros import local_model

    monkeypatch.setenv("LOCAL_MODEL_PORT", "1")
    evidence = {"context_window": window, "confirmed": True, "process_id": 7,
                "source": "published_server_arguments", "port": 1}
    monkeypatch.setattr(local_model, "get_manager", lambda **_kw: SimpleNamespace(
        serving_context_evidence=lambda **_kw: evidence, measure_prepared_input=measure))


def _exact(tokens, window=2_000_000):
    from ouroboros.local_model_server import input_fingerprint

    def measure(payload, **_kw):
        return {"supported": True, "input_is_exact": True, "input_tokens": tokens(payload), "context_window": window,
                "process_id": 7, "native_input_sha256": input_fingerprint(payload), "output_limit_enforced": True,
                "reasoning_included_in_limit": True}
    return measure


def _cold_plan(tmp_path, route_fp, provider="local"):
    env, memory, _rooms = world(tmp_path / "world")
    task = {"type": "task", "text": "Привет, мир. " * 2_000, "id": "cold-local", "chat_id": 1}
    core = context._capture_context_core(env, memory, task, None, None)
    evidence = SimpleNamespace(route_fp=route_fp, status="confirmed", stale=False, window_tokens=80_000,
                               source="published_server_arguments", source_id="local")
    def route(*_a, **_kw):
        return {"model": MODEL, "provider": provider, "use_local": provider == "local"}, evidence

    return lambda: build_context_fit_plan(env, core, task, preferred_mode="nano", route_resolver=route, tool_schemas=[])


def _start_witnesses(root):
    return [pair for entry in ce._read(root).get("token_density", {}).values() for pair in entry.get("pairs") or ()
            if pair.get("source") == "local_start_count"]


def test_a_cold_local_start_counts_its_request_once_and_plans_at_that_density(routes, monkeypatch, tmp_path):
    """chars/4 under-counts Cyrillic: the instance's exact count of the uncut request sizes the start, once."""
    local, _remote, _foreign = routes
    counted = []

    def tokens(payload):
        counted.append(payload)
        return len("".join(row["content"] for row in payload["messages"])) // 2  # twice the estimator's chars/4

    _instance(monkeypatch, _exact(tokens))
    plan = _cold_plan(tmp_path, local)
    first = plan()
    [witness] = _start_witnesses(tmp_path)
    density = witness["prompt_tokens"] / (witness["prompt_chars"] / 4)
    assert len(counted) == 1 and witness["route_fp"] == local and witness["view_kind"] == first.view_kind
    assert 1.8 < density < 2.2 and first.projection("nano").calibration_ratio == pytest.approx(density)
    second = plan()  # the route is warm now: its witness sizes the next start without asking again
    assert len(counted) == 1 and second.projection("nano").calibration_ratio == pytest.approx(density)
    ctx = SimpleNamespace(context_fit_plan=second, active_context_mode="nano", active_model=MODEL,
                          messages=second.messages_for("nano"), tool_schemas=[], active_effort="", accumulated_usage={},
                          tools=SimpleNamespace(_ctx=SimpleNamespace(task_metadata={}, _accumulated_usage={})),
                          task_id="cold-local", round_idx=1)
    measured = loop._measure_round_main_fit(ctx, automatic_pass_used=False).measurement
    assert measured.measurement_basis == "fresh_route_usage" and measured.measurement_density == pytest.approx(density)


@pytest.mark.parametrize("provider,answer", [
    ("local", {"supported": False, "input_is_exact": False, "reason": "measurement_unavailable"}),
    ("openai", None),
])
def test_without_an_exact_local_count_the_start_stays_cold(routes, monkeypatch, tmp_path, provider, answer):
    local, remote, _foreign = routes
    asked = []

    def measure(payload, **_kw):
        asked.append(payload)
        assert answer is not None, "only a local route asks its instance"
        return answer

    _instance(monkeypatch, measure)
    plan = _cold_plan(tmp_path, local if provider == "local" else remote, provider)()
    assert plan.projection("nano").calibration_ratio == 1.0 and not _start_witnesses(tmp_path)
    assert len(asked) == (1 if provider == "local" else 0)


def test_an_uncut_request_over_the_window_is_still_counted(routes, monkeypatch, tmp_path):
    from ouroboros import context_measurement
    from ouroboros import usage_accounting as ua
    from ouroboros.context_budget import LocalContextTooLargeError
    from ouroboros.llm import LLMClient
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    local, _remote, _foreign = routes
    _instance(monkeypatch, _exact(lambda payload: 90_000, window=80_000), window=80_000)
    rows = [{"role": "system", "content": "Память " * 40_000}, {"role": "user", "content": "work"}]
    chars = context.estimate_context_prompt_tokens(rows, [], provider="local", chars=True)
    nano = PhysicalAttemptContext(profile="owner_nano", rendered_mode="nano", measurement_basis="cold_estimate",
        route_fp=local, round_id="r:1", target_total_tokens=85_000, capacity_total_tokens=80_000,
        context_target_miss=False, automatic_pass_used=False)
    with ua.bind_physical_attempt_context(nano):
        with pytest.raises(LocalContextTooLargeError):  # the same candidate a send would refuse before any dispatch
            LLMClient()._prepared_local_candidate(rows, [], 65_536, "auto", None, "")
        context_measurement.cold_start_witness(tmp_path, local, MODEL, "owner_turn", ({"provider": "local"}, rows, [], chars))
    [witness] = _start_witnesses(tmp_path)
    assert witness["prompt_tokens"] == 90_000 and witness["prompt_chars"] == (chars + 3) // 4 * 4
