"""Tests for dynamic OpenRouter provider/route awareness, control, R3 ceiling preservation, and API."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from ouroboros.openrouter_routing import (
    RouteOptionsError,
    admitted_endpoints,
    catalog_quantization_summary,
    compose_openrouter_routing,
    intersect_provider_selectors,
    selector_matches_endpoint,
    validate_openrouter_route_options,
)
from ouroboros.pricing import PricingSchedule
from ouroboros.serving_preferences import (
    MAX_SERVING_PREFERENCES,
    canonical_route_key,
    clear_serving_preference,
    get_serving_preference,
    list_serving_preferences,
    save_serving_preference,
)


def _ep(
    tag: str,
    provider_name: str,
    *,
    prompt: float = 0.50,
    completion: float = 2.00,
    cache_read: float | None = 0.05,
    cache_write: float | None = None,
    quantization: str = "fp8",
    max_completion_tokens: int = 131_072,
    context_length: int = 262_144,
    service_tier: str | None = None,
    status: int = 0,
    supports_implicit_caching: bool = True,
) -> PricingSchedule:
    return PricingSchedule(
        (prompt, cache_read, cache_write, completion),
        source={
            "tag": tag,
            "endpoint_tag": tag,
            "provider_name": provider_name,
            "quantization": quantization,
            "max_completion_tokens": max_completion_tokens,
            "context_length": context_length,
            "service_tier": service_tier,
            "status": status,
            "supports_implicit_caching": supports_implicit_caching,
        },
    )


def _sample_catalog() -> dict[str, PricingSchedule]:
    return {
        "wafer/us": _ep("wafer/us", "Wafer", prompt=0.35, completion=1.40, cache_read=0.069, quantization="fp8", max_completion_tokens=131_072),
        "relace/fp4": _ep("relace/fp4", "Relace", prompt=0.25, completion=1.00, cache_read=0.05, quantization="fp4", max_completion_tokens=65_536),
        "baidu/fp8": _ep("baidu/fp8", "Baidu", prompt=0.90, completion=3.20, cache_read=None, quantization="fp8", max_completion_tokens=131_072, supports_implicit_caching=False),
        "alibaba/turbo": _ep("alibaba/turbo", "Alibaba", prompt=0.80, completion=2.40, cache_read=0.10, quantization="bf16", max_completion_tokens=131_072, service_tier="priority"),
    }


def test_selector_matching_and_intersection_preserve_narrow_tags():
    cat = _sample_catalog()
    assert selector_matches_endpoint("wafer/us", "wafer/us", cat["wafer/us"])
    assert selector_matches_endpoint("wafer", "wafer/us", cat["wafer/us"])
    assert selector_matches_endpoint("Wafer", "wafer/us", cat["wafer/us"])
    assert not selector_matches_endpoint("wafer/eu", "wafer/us", cat["wafer/us"])

    # Intersecting exact tag with family name keeps exact tag (never widens wafer/us -> Wafer).
    assert intersect_provider_selectors(["wafer/us", "relace/fp4"], ["Wafer"], catalog=cat) == ["wafer/us"]
    assert intersect_provider_selectors(["wafer/us"], ["Baidu"], catalog=cat) == []


def test_composer_monotonic_floors_fork3a_fork4a_and_cyber_pro():
    cat = _sample_catalog()

    # Unknown key or service_tier refused.
    with pytest.raises(RouteOptionsError) as exc:
        validate_openrouter_route_options({"service_tier": "priority"})
    assert exc.value.code == "forbidden_route_option"

    # Competing ranking keys refused (Probe P3).
    with pytest.raises(RouteOptionsError) as exc:
        validate_openrouter_route_options({"order": ["wafer/us"], "sort": "price"})
    assert exc.value.code == "contradictory_ranking_options"

    # Outside Cyber Pro: union ignore, intersect only & quantizations, keep allow_fallbacks=False, tighten max_price.
    composed = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3",
        owner_floor={"only": ["wafer/us", "relace/fp4"], "ignore": ["baidu"], "allow_fallbacks": False, "max_price": {"prompt": 0.50}},
        standing_options={"only": ["relace/fp4", "wafer/us", "alibaba/turbo"], "ignore": ["alibaba"], "max_price": {"prompt": 0.40}},
        cyber_pro=False,
        catalog=cat,
    )
    assert composed.provider["only"] == ["relace/fp4", "wafer/us"]
    assert composed.provider["ignore"] == ["alibaba", "baidu"]
    assert composed.provider["allow_fallbacks"] is False
    assert composed.provider["max_price"] == {"prompt": 0.4}

    # Outside Cyber Pro: mind cannot flip owner allow_fallbacks=False back to True.
    with pytest.raises(RouteOptionsError) as exc:
        compose_openrouter_routing(
            model="openrouter::z-ai/glm-5.3",
            owner_floor={"allow_fallbacks": False},
            work_options={"allow_fallbacks": True},
            cyber_pro=False,
            catalog=cat,
        )
    assert exc.value.code == "owner_floor_holds"

    # Fork 3A: fp4 allowed with disclosure; owner quantizations floor still binds outside Cyber Pro.
    fp4_res = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3",
        work_options={"quantizations": ["fp4"]},
        cyber_pro=False,
        catalog=cat,
    )
    admitted = admitted_endpoints(cat, fp4_res.provider)
    assert list(admitted) == ["relace/fp4"]
    qsum = catalog_quantization_summary(cat, admitted)
    assert qsum["admitted_formats"] == ["fp4"]
    assert set(qsum["excluded_formats"]) == {"bf16", "fp8"}

    with pytest.raises(RouteOptionsError) as exc:
        compose_openrouter_routing(
            model="openrouter::z-ai/glm-5.3",
            owner_floor={"quantizations": ["fp8", "bf16"]},
            work_options={"quantizations": ["fp4"]},
            cyber_pro=False,
            catalog=cat,
        )
    assert exc.value.code == "empty_quantization_pool"

    # Fork 4A: :floor/:nitro refuses conflicting order/sort outside Cyber Pro, allows ignore & pool-filtering only.
    with pytest.raises(RouteOptionsError) as exc:
        compose_openrouter_routing(
            model="openrouter::z-ai/glm-5.3:floor",
            work_options={"order": ["wafer/us"]},
            cyber_pro=False,
            catalog=cat,
        )
    assert exc.value.code == "owner_suffix_holds"

    floor_ok = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3:floor",
        work_options={"ignore": ["baidu"], "only": ["wafer/us", "relace/fp4"]},
        cyber_pro=False,
        catalog=cat,
    )
    assert floor_ok.provider["ignore"] == ["baidu"]
    assert floor_ok.provider["only"] == ["relace/fp4", "wafer/us"]

    # Cyber Pro: owner Settings floor is not an immutable internal veto, while active owner_words still binds.
    cyber_res = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3:floor",
        owner_floor={"allow_fallbacks": False, "quantizations": ["bf16"]},
        owner_words_options={"ignore": ["baidu"]},
        work_options={"order": ["relace/fp4"], "allow_fallbacks": True},
        cyber_pro=True,
        catalog=cat,
    )
    assert cyber_res.provider["order"] == ["relace/fp4"]
    assert cyber_res.provider["ignore"] == ["baidu"]
    assert cyber_res.provider["allow_fallbacks"] is True

    # Work replaces standing wholesale within mind authority.
    work_repl = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3",
        standing_options={"ignore": ["baidu"]},
        work_options={"ignore": ["alibaba"]},
        cyber_pro=False,
        catalog=cat,
    )
    assert work_repl.provider["ignore"] == ["alibaba"]


def test_serving_preferences_store_lifecycle_cap_and_pin(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    assert canonical_route_key("z-ai/glm-5.3") == "openrouter::z-ai/glm-5.3"
    assert canonical_route_key("openrouter@work::z-ai/glm-5.3:floor") == "openrouter@work::z-ai/glm-5.3:floor"

    first = save_serving_preference("z-ai/glm-5.3", {"ignore": ["baidu"]}, by="mind", why="0% cache", drive_root=tmp_path)
    assert first["route"] == "openrouter::z-ai/glm-5.3"
    assert first["options"] == {"ignore": ["baidu"]}

    second = save_serving_preference("openrouter::z-ai/glm-5.3", {"only": ["wafer/us"]}, by="owner_words", owner_words="pin wafer", drive_root=tmp_path)
    assert second["replaced"]["options"] == {"ignore": ["baidu"]}
    assert get_serving_preference("z-ai/glm-5.3", drive_root=tmp_path)["by"] == "owner_words"
    assert len(list_serving_preferences(drive_root=tmp_path)) == 1

    # Refuses non-OpenRouter lanes.
    with pytest.raises(RouteOptionsError) as exc:
        save_serving_preference("openai::gpt-5", {"ignore": ["x"]}, by="mind", drive_root=tmp_path)
    assert exc.value.code == "no_serving_choice_on_lane"

    # Refuses writes/clears under OUROBOROS_SETTINGS_SHA256 pin.
    monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", "deadbeef")
    with pytest.raises(RouteOptionsError) as exc:
        save_serving_preference("z-ai/glm-5.3", {"ignore": ["baidu"]}, by="mind", drive_root=tmp_path)
    assert exc.value.code == "settings_pinned"
    with pytest.raises(RouteOptionsError) as exc:
        clear_serving_preference("z-ai/glm-5.3", drive_root=tmp_path)
    assert exc.value.code == "settings_pinned"

    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    cleared = clear_serving_preference("z-ai/glm-5.3", drive_root=tmp_path)
    assert cleared["cleared"] is True
    assert list_serving_preferences(drive_root=tmp_path) == []
    assert MAX_SERVING_PREFERENCES == 256


def test_llm_fallback_bug1_and_bug2_preserve_narrow_only_and_allow_fallbacks(monkeypatch):
    from ouroboros.llm import LLMClient

    cat = _sample_catalog()
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda model, allow_live_fetch=False: cat)

    # Bug #1: _router_reask_kwargs intersects incumbent only (keeps wafer/us, refuses disjoint Baidu).
    target = {
        "provider": "openrouter",
        "model": "z-ai/glm-5.3",
        "supports_openrouter_extensions": True,
        "provider_routing": {"only": ["wafer/us"], "allow_fallbacks": False},
    }
    base_payload = {
        "model": "z-ai/glm-5.3",
        "extra_body": {"provider": {"only": ["wafer/us"]}},
    }

    def _err_with_receipt(provider_name: str):
        return SimpleNamespace(
            status_code=402,
            openrouter_metadata={"attempts": [{"provider": provider_name, "status": 400}]},
        )

    reask_ok = LLMClient._router_reask_kwargs(target, base_payload, failure=_err_with_receipt("Wafer"))
    assert reask_ok is not None
    assert reask_ok["extra_body"]["provider"]["only"] == ["wafer/us"]
    assert reask_ok["extra_body"]["provider"]["allow_fallbacks"] is False
    assert LLMClient._router_reask_kwargs(target, base_payload, failure=_err_with_receipt("Baidu")) is None

    # Bug #2: _reroute_same_model_kwargs preserves owner/work allow_fallbacks: False via single composer.
    sealed_msg = {
        "role": "assistant",
        "content": "",
        "reasoning_details": [{"type": "reasoning.encrypted", "data": "opaque"}],
    }
    rerouted = LLMClient()._reroute_same_model_kwargs(
        target,
        {
            "model": "z-ai/glm-5.3",
            "messages": [{"role": "user", "content": "hi"}, sealed_msg],
            "extra_body": {"provider": {"only": ["wafer/us"], "allow_fallbacks": False}},
        },
    )
    assert rerouted is not None
    assert rerouted["extra_body"]["provider"]["allow_fallbacks"] is False


def test_response_limits_r3_preserves_main_ceiling_on_soft_order_and_clamps_strict_only(monkeypatch):
    from ouroboros.response_limits import ResponseLimit

    cat = _sample_catalog()
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda model, allow_live_fetch=False: cat)
    limit = ResponseLimit(max_output_tokens=131_072, status="confirmed", source="catalog")
    target = {"provider": "openrouter", "model": "z-ai/glm-5.3"}

    # Soft order=["relace/fp4"] (allow_fallbacks not False): OpenRouter skips relace/fp4 on max_tokens > 65k (Probe P-R3).
    assert limit.proven_output_tokens(target, {"order": ["relace/fp4"]}) == 131_072
    assert limit.route_ceiling(131_072, target, {"order": ["relace/fp4"]}) == 131_072

    # Hard only=["relace/fp4"] + allow_fallbacks=False: strictly 65,536.
    assert limit.proven_output_tokens(target, {"only": ["relace/fp4"], "allow_fallbacks": False}) == 65_536
    assert limit.route_ceiling(131_072, target, {"only": ["relace/fp4"], "allow_fallbacks": False}) == 65_536

    # Proper-superset fix: quantizations=["fp8"] + ignore=["baidu"] is valid and keeps 131,072!
    assert limit.proven_output_tokens(target, {"quantizations": ["fp8"], "ignore": ["baidu"], "allow_fallbacks": False}) == 131_072


def test_control_plane_switch_model_and_schedule_subagent_route_options(tmp_path, monkeypatch):
    from ouroboros import route_choice
    from ouroboros.llm_routing import openrouter_chat_routing
    from ouroboros.tools.control_route_options import apply_switch_model_route_options, validate_subagent_route_options
    from ouroboros.tools.control_runtime import _switch_model

    cat = _sample_catalog()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    monkeypatch.delenv("OUROBOROS_OR_PROVIDER", raising=False)
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda model, allow_live_fetch=False: cat)
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda model, allow_live_fetch=False, force_refresh=False: (cat, "2026-12-05T20:00:00+00:00"))
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target", lambda m: {"provider": "openrouter", "model": m.split("::")[-1], "provider_routing": None})
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda self: ["z-ai/glm-5.3"])
    monkeypatch.setattr("ouroboros.tools.control_models.cyber_pro", lambda ctx: False)

    ctx = SimpleNamespace(
        drive_root=tmp_path,
        task_id="task-main-1",
        active_model="openrouter::z-ai/glm-5.3",
        active_model_override=None,
        active_use_local=False,
        active_use_local_override=None,
        active_effort="high",
        active_effort_override=None,
        route_choice=route_choice.following("main"),
        task_metadata={"type": "chat"},
        current_task_type="chat",
        event_queue=None,
    )

    # Options-only call sets work override without flipping route_choice.explicit!
    out = _switch_model(ctx, route_options={"ignore": ["baidu"]})
    assert out.startswith("OK (route_options):")
    assert ctx.active_route_options == {"ignore": ["baidu"]}
    assert route_choice.follows(ctx.route_choice) == "main"

    # Combined invalid route_options refuses WHOLE call with ZERO model mutation.
    ctx.active_model_override = None
    refusal = _switch_model(ctx, model="z-ai/glm-5.3", route_options={"unknown_knob": 1})
    assert "unknown_route_option" in refusal
    assert ctx.active_model_override is None

    # Fork 1A: Consciousness at Act autonomy refused for standing, allowed at Full autonomy.
    cons_act = SimpleNamespace(**{**ctx.__dict__, "current_task_type": "consciousness", "task_metadata": {"initiator": "consciousness", "model_role": "consciousness", "consciousness_autonomy": "act"}})
    _rec, err = apply_switch_model_route_options(cons_act, route_options={"ignore": ["baidu"]}, route_scope="standing", route="openrouter::z-ai/glm-5.3")
    assert "consciousness_standing_requires_full" in err

    cons_full = SimpleNamespace(**{**ctx.__dict__, "current_task_type": "consciousness", "task_metadata": {"initiator": "consciousness", "model_role": "consciousness", "consciousness_autonomy": "full"}})
    rec, err = apply_switch_model_route_options(cons_full, route_options={"ignore": ["baidu"]}, route_scope="standing", route="openrouter::z-ai/glm-5.3", why="Avoid Baidu 0% cache")
    assert err == "" and rec and rec["scope"] == "standing"

    # Fork 2B: saved standing preference applies to ANY call on that exact route (Reviewers, Light, Consciousness, etc.).
    composed_any = openrouter_chat_routing({"provider": "openrouter", "model": "z-ai/glm-5.3"}, [])
    assert composed_any["ignore"] == ["baidu"]

    # Subagent refused for standing, allowed for work.
    child_ctx = SimpleNamespace(**{**ctx.__dict__, "task_metadata": {"delegation_role": "subagent", "parent_task_id": "task-main-1"}})
    _rec, err = apply_switch_model_route_options(child_ctx, route_options={"ignore": ["alibaba"]}, route_scope="standing")
    assert "children_cannot_set_standing" in err

    # Mandatory R3 refusal: narrowing Main to relace/fp4 (65k) with allow_fallbacks=False shrinks baseline 131k ceiling!
    from ouroboros.response_limits import ResponseLimit
    monkeypatch.setattr("ouroboros.response_limits.resolve_response_limit", lambda *a, **kw: ResponseLimit(131_072, "confirmed", "catalog"))
    _rec, err = apply_switch_model_route_options(ctx, route_options={"only": ["relace/fp4"], "allow_fallbacks": False}, route_scope="work")
    assert "would_lower_reply_ceiling" in err

    # schedule_subagent validation: accepts OpenRouter API row, rejects agent_session row.
    val_ok, canonical, err = validate_subagent_route_options({"ignore": ["baidu"]}, route_spec={"kind": "api_model", "target_id": "openrouter::z-ai/glm-5.3"}, ctx=ctx)
    assert err == "" and val_ok == {"ignore": ["baidu"]} and canonical == "openrouter::z-ai/glm-5.3"

    _v, _c, err = validate_subagent_route_options({"ignore": ["baidu"]}, route_spec={"kind": "agent_session", "target_id": "codex"}, ctx=ctx)
    assert "no_serving_choice_on_lane" in err


def test_awareness_prefix_tariff_errors_usage_index_cost_period_and_consciousness_fork5a(tmp_path, monkeypatch):
    from ouroboros import context_health, loop_messages, transcript_prefix, usage_accounting as ua, usage_store
    from ouroboros.consciousness_view import cache_writes_text
    from ouroboros.gateway.cost_period import cost_period
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    # 1. transcript_prefix: moved_upstream derived right after entered_model + served_upstream vs served_account.
    assert transcript_prefix.prefix_class(
        {"departs": "append", "base_served_by": "Wafer"},
        served_by="Baidu",
    ) == ("moved_upstream", "Wafer -> Baidu")
    assert transcript_prefix.served_account_fields(
        {"response_provider": "Baidu"},
        {"provider": "openrouter", "model": "z-ai/glm-5.3", "served_upstream": "Wafer"},
        "openrouter",
        "z-ai/glm-5.3",
    ) == {"served_upstream": "Baidu", "previous_served_upstream": "Wafer"}
    assert transcript_prefix.served_account_fields(
        {"claudexor": {"route": {"credentialProfileId": "codex:pro1"}}},
        {},
        "claudexor",
        "gpt-6.2-astra",
    ) == {"served_account": "codex:pro1", "previous_served_account": None}

    # 2. loop_messages.cached_tariff_text: 3 sig digits below $0.10 ($0.069) + unique upstream match.
    cat = _sample_catalog()
    monkeypatch.setattr("ouroboros.pricing.get_pricing", lambda provider="", model="", allow_live_fetch=False: cat)
    text = loop_messages.cached_tariff_text(
        "z-ai/glm-5.3",
        "openrouter",
        1000,
        served_provider="Wafer",
    )
    assert "$0.069" in text

    # 3. context_health: attributes errors by model via response_provider.
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    events_file = tmp_path / "logs" / "events.jsonl"
    events_file.write_text(
        json.dumps({"type": "llm_api_error", "model": "z-ai/glm-5.3", "response_provider": "Baidu", "ts": "2026-12-05T10:00:00+00:00"}) + "\n",
        encoding="utf-8",
    )
    fake_env = SimpleNamespace(
        drive_root=tmp_path,
        budget_drive_root=tmp_path,
        drive_path=lambda rel: tmp_path / rel,
        repo_path=lambda rel: tmp_path / rel,
    )
    invariants = context_health.build_health_invariants(fake_env)
    assert "z-ai/glm-5.3 via Baidu" in invariants

    # 4. usage_store: boot index idx_attempts_route_ts used in EXPLAIN QUERY PLAN + zero-write settled rows projected.
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    (tmp_path / "logs").mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    usage_store.migrate_from_journal(tmp_path)

    for prov, cached, cost, prefix_fact in [
        ("Wafer", 900_000, 0.12, {"departs": "append"}),
        ("Baidu", 0, 0.90, {"departs": "append", "base_served_by": "Wafer"}),
    ]:
        physical = PhysicalAttemptContext(
            profile="owner_max", rendered_mode="max", measurement_basis="fresh_route_usage", route_fp="fp",
            round_id="exec:round:1", target_total_tokens=None, capacity_total_tokens=1_000_000,
            context_target_miss=False, automatic_pass_used=False,
            prefix=prefix_fact,
        )
        attempt = ua.reserve_attempt(ua.AttemptRequest(
            model="z-ai/glm-5.3", provider="openrouter", reservation_usd=5.0, global_limit_usd=1000.0,
            drive_root=tmp_path, task_id="t1", root_task_id="t1", category="subagent", source="test.or",
            candidate_measurement_kind="canonical_json_v1", candidate_raw_sha256="0" * 64,
            candidate_context_sha256="1" * 64, candidate_raw_size_bytes=2, candidate_context_size_bytes=1,
            physical_context=physical,
        ))
        ua.mark_dispatched(attempt)
        ua.settle_attempt(
            attempt,
            {
                "prompt_tokens": 1_000_000,
                "completion_tokens": 10_000,
                "cached_tokens": cached,
                "cache_write_tokens": 0,
                "response_provider": prov,
                "duration_ms": 2100,
                "ttft_ms": 400,
            },
            cost_usd=cost,
            cost_final=True,
        )

    import sqlite3

    conn = sqlite3.connect(tmp_path / "state" / "usage.sqlite")
    try:
        plan_rows = conn.execute(
            "EXPLAIN QUERY PLAN SELECT attempt_id FROM attempts "
            "WHERE provider = ? AND model = ? AND julianday(ts_reserved) >= julianday(?) "
            "ORDER BY julianday(ts_reserved) DESC, attempt_id DESC LIMIT 50",
            ("openrouter", "z-ai/glm-5.3", "2020-01-01T00:00:00+00:00"),
        ).fetchall()
        plan_text = " ".join(str(r[-1]) for r in plan_rows)
        assert "attempts_provider_model_time" in plan_text
    finally:
        conn.close()

    # 5. cost_period: by_upstream emitted when >1 upstream served + uncached_input with moved_upstream.
    period_data = cost_period(tmp_path, "30d")
    assert period_data["available"] is True
    glm_row = next(m for m in period_data["models"] if m["model"] == "z-ai/glm-5.3")
    assert len(glm_row["by_upstream"]) == 2
    assert {u["provider"] for u in glm_row["by_upstream"]} == {"Wafer", "Baidu"}
    assert any(u["class"] == "moved_upstream" and u["detail"] == "Wafer -> Baidu" for u in period_data["uncached_input"])

    # 6. Fork 5A: Consciousness Wake appends 24h uncached_input line with moved_upstream share, quiet when empty.
    wake_line = cache_writes_text(tmp_path)
    assert "install uncached input (24 h):" in wake_line
    assert "moved_upstream" in wake_line and "1,100,000 tokens" in wake_line

    empty_dir = tmp_path / "empty_local"
    empty_dir.mkdir()
    assert "install uncached input" not in cache_writes_text(empty_dir)


def test_inspect_route_cross_lane_and_gateway_api(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.cost_breakdown import make_cost_breakdown_endpoint
    from ouroboros.gateway.route_preferences_api import route_preferences_routes
    from ouroboros.route_inspection import inspect_route

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)

    # Zero OpenRouter HTTP on non-OpenRouter lanes even with refresh_catalog=True.
    or_fetches: list[str] = []
    monkeypatch.setattr(
        "ouroboros.pricing.read_openrouter_endpoint_catalog",
        lambda model, allow_live_fetch=False, force_refresh=False: (or_fetches.append(model) or {}, ""),
    )
    direct = inspect_route(route="openai::gpt-5", refresh_catalog=True, drive_root=tmp_path)
    assert direct["ok"] is True
    assert direct["target"]["provider"] == "openai"
    assert or_fetches == []
    assert direct["catalog_claims"]["refresh_ignored"] is True

    local = inspect_route(route="local::qwen3", refresh_catalog=True, drive_root=tmp_path)
    assert local["ok"] is True
    assert local["target"]["provider"] == "local"
    assert or_fetches == []

    # Gateway API: GET /api/route-observation, GET /api/cost-breakdown (with route_preferences), DELETE /api/route-preferences.
    save_serving_preference("openrouter::z-ai/glm-5.3", {"ignore": ["baidu"]}, by="mind", why="0% cache", drive_root=tmp_path)
    app = Starlette(routes=[
        *route_preferences_routes(tmp_path),
        Route("/api/cost-breakdown", endpoint=make_cost_breakdown_endpoint(tmp_path)),
    ])

    client = TestClient(app)
    obs = client.get("/api/route-observation?route=openai::gpt-5&period=24h")
    assert obs.status_code == 200 and obs.json()["ok"] is True
    assert client.get("/api/route-observation?period=bad").status_code == 400

    cb = client.get("/api/cost-breakdown")
    assert cb.status_code == 200
    assert len(cb.json()["route_preferences"]) == 1
    assert cb.json()["route_preferences"][0]["route"] == "openrouter::z-ai/glm-5.3"

    # Pinned settings -> 409 on DELETE.
    monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", "pinned")
    assert client.delete("/api/route-preferences?route=openrouter::z-ai/glm-5.3").status_code == 409
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)

    deleted = client.delete("/api/route-preferences?route=openrouter::z-ai/glm-5.3")
    assert deleted.status_code == 200
    assert deleted.json()["cleared"] is True
    assert deleted.json()["route_preferences"] == []
