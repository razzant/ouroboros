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
from tests._safety_fixtures import settings_install as settings_install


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
    assert selector_matches_endpoint("wafer/us", "wafer/us", "Wafer")
    assert selector_matches_endpoint("wafer", "wafer/us", "Wafer")
    assert selector_matches_endpoint("Wafer", "wafer/us", "Wafer")
    assert not selector_matches_endpoint("wafer/eu", "wafer/us", "Wafer")

    # Intersecting exact tag with family name keeps exact tag (never widens wafer/us -> Wafer).
    assert intersect_provider_selectors(["wafer/us", "relace/fp4"], ["Wafer"], catalog=cat) == ["wafer/us"]
    assert intersect_provider_selectors(["wafer/us"], ["Baidu"], catalog=cat) == []
    # Mixed syntactic + catalog display-name match must keep both valid providers.
    cat_mixed = {
        **cat,
        "google-vertex/global": _ep("google-vertex/global", "Google", prompt=0.5, completion=2.0),
    }
    assert intersect_provider_selectors(
        ["wafer/us", "Google"], ["Wafer", "google-vertex/global"], catalog=cat_mixed,
    ) == ["google-vertex/global", "wafer/us"]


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


def _router_refusal(provider_name=None):
    from tests._openrouter_wire import CREDITS, http_error

    # The SDK keeps only the inner error on .body. The full response carries the routing and billing facts.
    attempt = {"status": 400}
    if provider_name is not None:
        attempt["provider"] = provider_name
    return http_error(402, {"error": {"code": 402, "message": CREDITS}, "openrouter_metadata": {"attempts": [attempt]}})


def test_llm_fallback_bug1_and_bug2_preserve_narrow_only_and_allow_fallbacks(monkeypatch):
    from ouroboros.llm import LLMClient

    cat = _sample_catalog()
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda model, allow_live_fetch=False: cat)

    # Bug #1: _router_reask_kwargs intersects incumbent only (keeps wafer/us, refuses disjoint Baidu).
    target = {
        "provider": "openrouter",
        "resolved_model": "z-ai/glm-5.3",
        "supports_openrouter_extensions": True,
        "provider_routing": {"only": ["wafer/us"], "allow_fallbacks": False},
    }
    base_payload = {
        "model": "z-ai/glm-5.3",
        "extra_body": {"provider": {"only": ["wafer/us"]}},
    }

    reask_ok = LLMClient._router_reask_kwargs(target, base_payload, failure=_router_refusal("Wafer"))
    assert reask_ok is not None
    assert reask_ok["extra_body"]["provider"]["only"] == ["wafer/us"]
    assert reask_ok["extra_body"]["provider"]["allow_fallbacks"] is False
    assert LLMClient._router_reask_kwargs(target, base_payload, failure=_router_refusal("Baidu")) is None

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


@pytest.mark.parametrize(("acked", "routing", "main", "counted"), [
    (393_216, {"only": ["tenstorrent/fp8"], "allow_fallbacks": False}, 393_211, 393_211),  # sole pinned endpoint
    (393_216, {"only": ["small/fp8"], "allow_fallbacks": True}, 32_768, 32_768),  # fallback stays inside only
    # Large has 262,144 total: 229,376 after slack, 228,352 after another 1,024 input tokens.
    (393_216, {"only": ["small/fp8", "large/fp8"], "allow_fallbacks": False}, 229_376, 228_352),
    (393_216, {"only": ["small/fp8"], "allow_fallbacks": False}, 32_768, 32_768),  # even below the reserve
    (393_216, {"order": ["small/fp8"]}, 393_211, 393_211),  # soft order may skip Small
    (393_216, {}, 393_211, 393_211),
    (100_000, {"only": ["small/fp8"], "allow_fallbacks": False}, 100_000, 100_000),  # within the ceiling: as it was
])
def test_the_owners_route_wide_maximum_meets_a_hard_pin_at_its_highest_endpoint(tmp_path, monkeypatch, acked, routing,
                                                                                 main, counted):
    """R3 uses the highest eligible zero-input offer; Main's wire also charges the input. Helpers keep the owner cap."""
    from ouroboros.capability_evidence import utc_now_iso
    from ouroboros.context_budget import MAIN_REPLY_RESERVE_TOKENS
    from ouroboros.context_window import WindowLimit, WindowRecord
    from ouroboros.llm_attempt import recipient_scope
    from ouroboros.llm_helper_window import wire_reply_ceiling
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from ouroboros.response_limits import ResponseLimit
    from ouroboros.tools.control_route_options import _active_reply_ceiling_check

    cat = {"tenstorrent/fp8": _ep("tenstorrent/fp8", "Tenstorrent", max_completion_tokens=393_211, context_length=1_048_576),
           "small/fp8": _ep("small/fp8", "Small", max_completion_tokens=32_768),
           "large/fp8": _ep("large/fp8", "Large", max_completion_tokens=262_144)}
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *a, **kw: cat)
    at = utc_now_iso()
    limit = ResponseLimit(acked, "asserted", "owner_ack", at)
    monkeypatch.setattr("ouroboros.response_limits.resolve_response_limit", lambda *a, **kw: limit)
    target = {"provider": "openrouter", "model": "deepseek/deepseek-v4", "api_key": "fixture"}
    scope = recipient_scope(target)
    reserve = MAIN_REPLY_RESERVE_TOKENS
    total = WindowLimit(1_048_576, "total", "provider_metadata", at)
    context = PhysicalAttemptContext("owner_max", "max", "fresh_route_usage", scope, "exec:round:1", None,
        total.tokens, False, False, measurement_density=1.0, window_observation_fp=scope,
        window_record=WindowRecord(scope, total=total, reserve=reserve))

    assert wire_reply_ceiling(524_288, limit, target, routing, context) == main
    assert wire_reply_ceiling(524_288, limit, target, routing, context, input_counts=lambda: (1_024, 1_024)) == counted
    assert wire_reply_ceiling(reserve, limit, target, routing, context) == min(main, reserve)
    assert wire_reply_ceiling(524_288, limit, target, routing, None) == acked  # a helper's ceiling is unchanged
    lowered = _active_reply_ceiling_check("openrouter::deepseek/deepseek-v4", target, baseline_routing={},
                                          proposed_routing=routing, drive_root=tmp_path, is_main_focus=True)
    baseline = min(acked, 393_211)
    if main == baseline:
        assert lowered is None
    else:
        assert lowered.partition(":")[0] == "would_lower_reply_ceiling"
        assert f"from {baseline:,} to {main:,} tokens" in lowered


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
    from ouroboros.serving_preferences import work_route_state

    assert work_route_state(ctx).choice("openrouter::z-ai/glm-5.3").options == {"ignore": ["baidu"]}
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

    # schedule_subagent validation: accepts OpenRouter API row (disclosing quantizations), rejects agent_session row.
    val_ok, canonical, quant_sum, err = validate_subagent_route_options(
        {"ignore": ["baidu"]}, route_spec={"kind": "api_model", "target_id": "openrouter::z-ai/glm-5.3"}, ctx=ctx,
    )
    assert err == "" and val_ok == {"ignore": ["baidu"]} and canonical == "openrouter::z-ai/glm-5.3"
    assert quant_sum.get("catalog_complete") is True and "fp4" in quant_sum.get("admitted_formats", [])

    _v, _c, _q, err = validate_subagent_route_options(
        {"ignore": ["baidu"]}, route_spec={"kind": "agent_session", "target_id": "codex"}, ctx=ctx,
    )
    assert "no_serving_choice_on_lane" in err


@pytest.fixture
def raised_switch(tmp_path, monkeypatch):
    from ouroboros.capability_evidence import utc_now_iso
    from ouroboros.response_limits import ResponseLimit

    model = "openrouter::vendor/long-chat"
    catalog = {}

    def cached(_model, *, allow_live_fetch):
        assert not allow_live_fetch
        return catalog, "cached"

    def extra_read(*_a, **_kw):
        pytest.fail("switch_model must reuse its endpoint catalog")

    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", cached)
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", extra_read)
    monkeypatch.setattr("ouroboros.response_limits.resolve_response_limit",
                        lambda *a, **kw: ResponseLimit(393_216, "asserted", "owner_ack", utc_now_iso()))
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target", lambda m: {
        "provider": "openrouter", "model": m.split("::")[-1], "base_url": "https://openrouter.ai/api/v1",
        "provider_routing": {"require_parameters": True},
    })
    monkeypatch.setattr("ouroboros.llm.LLMClient.available_models", lambda self: [model])
    monkeypatch.setattr("ouroboros.tools.control_models.cyber_pro", lambda ctx: False)
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="long-chat", active_model=model, active_use_local=False,
                          active_model_override=None, active_role_override=None, task_metadata={"type": "chat"},
                          primary_route={"model": model, "use_local": False, "role": "main"})
    return ctx, catalog


@pytest.mark.parametrize(("supports_reasoning", "lowered"), [(False, False), (True, True), (None, True)],
                         ids=["excluded-by-chat-fields", "real-loss", "unknown-kept"])
def test_switch_reply_proof_uses_ordinary_chat_parameters(raised_switch, supports_reasoning, lowered):
    from ouroboros.serving_preferences import work_route_state
    from ouroboros.tools.control_runtime import _switch_model

    ctx, catalog = raised_switch
    for tag, limit in (("smaller", 131_072), ("larger", 393_216)):
        catalog[tag] = _ep(tag, tag, max_completion_tokens=limit, context_length=1_048_576)
    catalog["smaller"].source["supported_parameters"] = ["max_tokens", "reasoning"]
    if supports_reasoning is not None:
        catalog["larger"].source["supported_parameters"] = ["max_tokens"] + (["reasoning"] if supports_reasoning else [])

    options = {"only": ["smaller"]}
    result = _switch_model(ctx, route_options=options)
    choice = work_route_state(ctx).choice(ctx.active_model)
    if lowered:
        assert "would_lower_reply_ceiling" in result and "393,216" in result and "131,072" in result
        assert choice is None
    else:
        assert result.startswith("OK (route_options):") and choice.options == options


@pytest.mark.parametrize("only,lowered", [("wider", False), ("narrower", True)], ids=["no-false-loss", "real-loss"])
def test_switch_reply_proof_uses_zero_input_reply_room(raised_switch, only, lowered):
    from ouroboros.serving_preferences import work_route_state
    from ouroboros.tools.control_runtime import _switch_model

    ctx, catalog = raised_switch
    catalog["narrower"] = _ep("narrower", "Narrower", max_completion_tokens=262_144, context_length=262_144)
    catalog["wider"] = _ep("wider", "Wider", max_completion_tokens=240_000, context_length=1_048_576)
    options = {"only": [only]}
    result = _switch_model(ctx, route_options=options)
    choice = work_route_state(ctx).choice(ctx.active_model)
    if lowered:
        assert "would_lower_reply_ceiling" in result and "240,000" in result and "229,376" in result
        assert choice is None
    else:
        assert result.startswith("OK (route_options):") and choice.options == options


@pytest.mark.parametrize(("primary", "tier", "lowered", "separate"), [
    ("return", "standard", False, False), ("wait", "standard", False, False),
    ("return", "fast", True, False), ("", "standard", True, False), ("return", "standard", False, True),
], ids=["return-standard", "wait-standard", "return-fast-real-loss", "options-only-acting-fast", "pending-return"])
def test_switch_reply_proof_uses_the_returned_primary_tier(raised_switch, tmp_path, monkeypatch,
                                                          primary, tier, lowered, separate):
    from ouroboros import config
    from ouroboros.provider_connections import live_connection_account
    from ouroboros.serving_preferences import work_route_state
    from ouroboros.tools.control_runtime import _switch_model
    from tests._shared import saved_settings
    from tests._task_settings_helpers import save_role_choices

    ctx, catalog = raised_switch
    model = ctx.primary_route["model"]
    ctx.active_model = "openrouter::vendor/fallback"
    ctx.context_fit_plan = SimpleNamespace(model_role="fallback:0")
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    saved_settings(monkeypatch, tmp_path, OPENROUTER_API_KEY="fixture", OUROBOROS_MODEL=model,
                   OUROBOROS_MODEL_FALLBACKS=ctx.active_model,
                   OUROBOROS_MODEL_PROCESSING_PREFERENCES={"main": tier, "fallback": ["fast"]})
    save_role_choices({"fallback:0": (ctx.active_model, False), **({"main": (model, False)} if tier == "fast" else {})})
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target", lambda m: {
        "provider": "openrouter", "model": m.split("::")[-1], "base_url": "https://openrouter.ai/api/v1",
        "provider_routing": {"require_parameters": True}, "dispatch_account": live_connection_account(m),
    })
    for tag, limit in (("standard", 131_072), ("fast", 262_144)):
        catalog[tag] = _ep(tag, tag, max_completion_tokens=limit, context_length=1_048_576)
        catalog[tag].source["processing"] = tag

    options = {"only": ["standard"]}
    if separate:  # A previous tool in this batch changed the next route, not the still-current context fit.
        assert _switch_model(ctx, primary=primary).startswith("OK: switching to primary route")
        assert ctx.context_fit_plan.model_role == "fallback:0"
    result = _switch_model(ctx, primary="" if separate else primary, route_options=options)
    choice = work_route_state(ctx).choice(model if primary else ctx.active_model)
    if lowered:
        assert "would_lower_reply_ceiling" in result and "262,144" in result and "131,072" in result
        assert choice is None and ctx.active_model_override is None and ctx.active_role_override is None
    else:
        prefix = "OK (route_options):" if separate else "OK: switching to primary route"
        assert result.startswith(prefix) and choice.options == options
        assert (ctx.active_model_override, ctx.active_role_override, ctx.route_wait_on_primary) == (
            model, "main", primary == "wait",
        )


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

    # 5. cost_period: by_upstream emitted when >1 upstream served + exact UI contract keys + uncached_input.
    period_data = cost_period(tmp_path, "30d")
    assert period_data["available"] is True
    glm_row = next(m for m in period_data["models"] if m["model"] == "z-ai/glm-5.3")
    assert len(glm_row["by_upstream"]) == 2
    assert {u["provider"] for u in glm_row["by_upstream"]} == {"Wafer", "Baidu"}
    expected_up_keys = {
        "provider", "calls", "cost", "prompt_tokens", "cached_tokens",
        "completion_tokens", "effective_usd_per_m", "cache_hit_rate",
    }
    for up_row in glm_row["by_upstream"]:
        assert set(up_row.keys()) == expected_up_keys
    assert any(u["class"] == "moved_upstream" and u["detail"] == "Wafer -> Baidu" for u in period_data["uncached_input"])

    # 6. Fork 5A: Consciousness Wake appends 24h uncached_input line with moved_upstream % share, quiet when empty.
    wake_line = cache_writes_text(tmp_path)
    assert "install uncached input (24 h):" in wake_line
    assert "moved_upstream" in wake_line and "after upstream switch:" in wake_line and "%" in wake_line

    # Never silently drop moved_upstream even when ranked 5th+ among other causes.
    from ouroboros.consciousness_view import _uncached_input_line

    many_causes = _uncached_input_line([
        {"class": "first_call", "calls": 1, "uncached_tokens": 500},
        {"class": "tools_changed", "calls": 1, "uncached_tokens": 400},
        {"class": "system_changed", "calls": 1, "uncached_tokens": 300},
        {"class": "history_changed", "calls": 1, "uncached_tokens": 200},
        {"class": "moved_upstream", "calls": 1, "uncached_tokens": 100},
    ])
    assert "moved_upstream" in many_causes and "after upstream switch: 7%" in many_causes

    empty_dir = tmp_path / "empty_local"
    empty_dir.mkdir()
    assert "install uncached input" not in cache_writes_text(empty_dir)


def test_inspect_route_filters_the_fallback_catalog_by_its_effective_fast(settings_install, monkeypatch):
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.route_inspection import inspect_route
    from tests._task_settings_helpers import save_role_choices

    model = "openrouter::vendor/model"
    settings_install.write_text(json.dumps({
        "OPENROUTER_API_KEY": "fixture", "OUROBOROS_MODEL_FALLBACKS": model,
        "OUROBOROS_MODEL_PROCESSING_PREFERENCES": {"fallback": ["fast"]}}))
    catalog = {tag: _ep(tag, tag) for tag in ("standard", "fast")}
    for tag, endpoint in catalog.items():
        endpoint.source["processing"] = tag
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda *a, **kw: (catalog, ""))

    def admitted(role):
        view = inspect_route(role=role, drive_root=settings_install.parent)
        return {ep["tag"] for ep in view["catalog_claims"]["endpoints"] if ep["admitted_now"]}

    assert resolve_processing_preference("fallback:0") == "fast"
    assert admitted("fallback:0") == {"standard"}
    save_role_choices({"fallback:0": (model, False)})
    assert admitted("fallback") == {"standard", "fast"}


def test_inspect_route_filters_by_the_selected_agents_confirmed_tier(settings_install, monkeypatch):
    from ouroboros.remote_placement import bind_agent_fast
    from ouroboros.route_inspection import inspect_route
    from ouroboros.settings_integrity import task_settings_scope, task_settings_snapshot
    from tests._helper_owner_words_shared import _api_row, _settings

    model = "openrouter::vendor/model"
    settings = _settings({**_api_row("reader", model), "processing_preference": "fast"})
    settings_install.write_text(json.dumps({"OPENROUTER_API_KEY": "fixture"}))
    revision = "a" * 32
    monkeypatch.setattr("ouroboros.route_health.live_connection_revision_key",
                        lambda *a, **kw: "api:openrouter#" + revision)
    catalog = {tag: _ep(tag, tag) for tag in ("standard", "fast")}
    for tag, endpoint in catalog.items():
        endpoint.source["processing"] = tag
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda *a, **kw: (catalog, ""))

    def admitted(**kwargs):
        view = inspect_route(subagent_id="reader", drive_root=settings_install.parent, **kwargs)
        return {ep["tag"] for ep in view["catalog_claims"]["endpoints"] if ep["admitted_now"]}

    with task_settings_scope(task_settings_snapshot(settings, {})):
        assert admitted() == {"standard"}  # an old Fast without a payer
    bind_agent_fast(settings, "reader", {"before": {}, "after": {"openrouter": revision}},
                    confirmed_connection="openrouter")
    with task_settings_scope(task_settings_snapshot(settings, {})):
        assert admitted() == {"standard", "fast"}
        assert admitted(role="main") == {"standard", "fast"}
        revision = "b" * 32
        assert admitted() == {"standard"}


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
    from ouroboros.gateway.management_contracts import RouteObservationResponse
    assert "context_window" in RouteObservationResponse.__annotations__
    assert isinstance(obs.json()["context_window"], dict)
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

    # Malformed or missing DELETE selector must return 400 and NEVER silently clear stored preferences.
    save_serving_preference("openrouter::z-ai/glm-5.3", {"ignore": ["baidu"]}, by="mind", drive_root=tmp_path)
    assert client.delete("/api/route-preferences").status_code == 400
    assert client.request("DELETE", "/api/route-preferences", content=b"{bad-json", headers={"content-type": "application/json"}).status_code == 400
    assert len(list_serving_preferences(drive_root=tmp_path)) == 1
    assert client.delete("/api/route-preferences?route=*").status_code == 200
    assert list_serving_preferences(drive_root=tmp_path) == []
    # Unknown role on GET /api/route-observation returns 400 (not 500).
    assert client.get("/api/route-observation?role=nonexistent").status_code == 400


def test_r1_review_regressions_host_pins_degradation_limits_and_timing(tmp_path, monkeypatch):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_routing import openrouter_chat_routing, with_work_route_options
    from ouroboros.llm_stream import AssembledResponse
    from ouroboros.response_limits import ResponseLimit, _pinned_openrouter_endpoint_limits, _target_or_provider
    from ouroboros._usage_response import usage_from_response

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: "pro")

    # 1. Same-layer sort + preferred_max_latency must compose cleanly (no self-refusal).
    same_layer = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3",
        standing_options={"sort": "price", "preferred_max_latency": {"p90": 2.0}},
        cyber_pro=False,
    )
    assert same_layer.provider["sort"] == "price"
    assert same_layer.provider["preferred_max_latency"] == {"p90": 2.0}

    # 2. Round 2+ sealed host_pin allow_fallbacks=False clamps without wiping ignore/owner_words.
    save_serving_preference(
        "openrouter::z-ai/glm-5.3", {"ignore": ["baidu"], "allow_fallbacks": True},
        by="owner_words", owner_words="never baidu", drive_root=tmp_path,
    )
    target = {
        "provider": "openrouter",
        "resolved_model": "z-ai/glm-5.3",
        "usage_model": "z-ai/glm-5.3",
        "base_url": "https://openrouter.ai/api/v1",
        "supports_openrouter_extensions": True,
    }
    sealed_msgs = [{"role": "assistant", "content": "hi", "reasoning_details": [{"type": "reasoning.encrypted", "data": "abc"}]}]
    r2 = openrouter_chat_routing(target, sealed_msgs, drive_root=tmp_path)
    assert r2["ignore"] == ["baidu"]
    assert r2["allow_fallbacks"] is False
    assert target["_routing_provenance"]["allow_fallbacks"] == "host_pin"

    # 3. Cyber Pro: host_pins still beat owner_words, while Settings floor never vetoes Cyber Pro.
    cp = compose_openrouter_routing(
        model="openrouter::anthropic/claude-opus-4.5",
        host_pins={"require_parameters": True, "allow_fallbacks": False},
        owner_floor={"only": ["baidu"], "quantizations": ["bf16"]},
        owner_words_options={"ignore": ["baidu"], "allow_fallbacks": True, "require_parameters": False},
        cyber_pro=True,
    )
    assert cp.provider["ignore"] == ["baidu"]
    assert "only" not in cp.provider and "quantizations" not in cp.provider
    assert cp.provider["allow_fallbacks"] is False and cp.provider["require_parameters"] is True

    # 4. Layer-wise dispatch degradation: work conflict drops work ONLY, preserving standing owner_words.
    save_serving_preference(
        "openrouter::z-ai/glm-5.3", {"only": ["wafer/us"]},
        by="owner_words", owner_words="only wafer", drive_root=tmp_path,
    )
    t_deg = dict(target)
    with with_work_route_options({"only": ["baidu/fp8"]}, route="openrouter::z-ai/glm-5.3", by="mind"):
        degraded = openrouter_chat_routing(t_deg, [], drive_root=tmp_path)
    assert degraded["only"] == ["wafer/us"]
    assert t_deg["_routing_provenance"].get("_dropped_layer") == "work"

    # 5. Work-scoped verified owner_words supersede standing owner_words on dispatch.
    t_ow = dict(target)
    with with_work_route_options({"only": ["inference-net/us"]}, route="openrouter::z-ai/glm-5.3", by="owner_words"):
        ow_work = openrouter_chat_routing(t_ow, [], drive_root=tmp_path)
    assert ow_work["only"] == ["inference-net/us"]

    # 6. _target_or_provider must not crash with KeyError: 0 on unbound work options & must match bound route. A
    # catalog warm-up (mind=True) reads the whole composition; a reply budget planned before the send reads the
    # owner's route, without the mind's narrowing (it may yield at the send) and with the owner's words (#4951).
    cap_target = {
        "provider": "openrouter",
        "model": "z-ai/glm-5.3",
        "resolved_model": "z-ai/glm-5.3",
        "capability_route": {"provider": "openrouter", "model": "z-ai/glm-5.3", "dispatch_base_url": "https://openrouter.ai/api/v1"},
    }
    clear_serving_preference("openrouter::z-ai/glm-5.3", drive_root=tmp_path)
    for bound_route in ("", "openrouter::z-ai/glm-5.3"):
        with with_work_route_options({"ignore": ["baidu"]}, route=bound_route):
            assert _target_or_provider(cap_target, drive_root=tmp_path, mind=True).get("ignore") == ["baidu"]
            assert "ignore" not in _target_or_provider(cap_target, drive_root=tmp_path)
        with with_work_route_options({"ignore": ["baidu"]}, route=bound_route, by="owner_words"):
            assert _target_or_provider(cap_target, drive_root=tmp_path).get("ignore") == ["baidu"]

    # 7. P-R3 regression guard: bare {"allow_fallbacks": False} (repro) must NOT collapse 131k -> 8k!
    cat = {
        "wafer/us": _ep("wafer/us", "Wafer", max_completion_tokens=131_072),
        "deepinfra/fp4": _ep("deepinfra/fp4", "DeepInfra", max_completion_tokens=16_384),
        "deepinfra/fp4/flex": PricingSchedule((0.1, 0.02, None, 0.4), source={
            "endpoint_tag": "deepinfra/fp4/flex", "provider_name": "DeepInfra",
            "max_completion_tokens": 8_192, "service_tier": "flex", "processing": "economy",
        }),
    }
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *a, **kw: cat)
    assert _pinned_openrouter_endpoint_limits(cap_target, {"allow_fallbacks": False}) is None
    rl = ResponseLimit(max_output_tokens=131_072, status="confirmed", source="openrouter_catalog")
    assert rl.proven_output_tokens(cap_target, {"allow_fallbacks": False}) == 131_072
    assert rl.proven_output_tokens(cap_target, {"only": ["deepinfra"], "allow_fallbacks": False}) == 16_384

    # 7b. R3 guard catches 65,536 -> 8,192 proven drop (not hidden by 65,536 floor in main_reply_ceiling).
    from ouroboros.tools.control_route_options import _active_reply_ceiling_check

    cat_65k = {
        "mid/fp8": _ep("mid/fp8", "Mid", max_completion_tokens=65_536),
        "tiny/fp4": _ep("tiny/fp4", "Tiny", max_completion_tokens=8_192),
    }
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *a, **kw: cat_65k)
    monkeypatch.setattr("ouroboros.response_limits.resolve_response_limit", lambda *a, **kw: ResponseLimit(65_536, "confirmed", "catalog"))
    r3_drop = _active_reply_ceiling_check(
        "openrouter::z-ai/glm-5.3", cap_target,
        baseline_routing={}, proposed_routing={"only": ["tiny/fp4"], "allow_fallbacks": False},
        drive_root=tmp_path, is_main_focus=True,
    )
    assert r3_drop is not None and "would_lower_reply_ceiling" in r3_drop

    # 8. Bug #1 unnamed receipt keeps base re-ask contract (allow_fallbacks=False, no only);
    # Bug #2 concurrent standing edit preserves attempt's authorized pool.
    dummy = LLMClient()
    reask = dummy._router_reask_kwargs(target, {"extra_body": {"provider": {"require_parameters": True}}},
                                       failure=_router_refusal())
    assert reask is not None and reask["extra_body"]["provider"] == {"require_parameters": True, "allow_fallbacks": False}

    save_serving_preference("openrouter::z-ai/glm-5.3", {"only": ["baidu/fp8"]}, by="mind", drive_root=tmp_path)
    rerouted = dummy._reroute_same_model_kwargs(
        target,
        {
            "model": "z-ai/glm-5.3",
            "messages": sealed_msgs,
            "extra_body": {"provider": {"only": ["wafer/us"], "allow_fallbacks": False}},
        },
    )
    assert rerouted is not None
    assert rerouted["extra_body"]["provider"] == {"only": ["wafer/us"]}

    # 9. Returned usage carries no timing (#4951): settlement reads THIS attempt's host-measured time from its typed
    # carriers (``physical_timing_fields``); a provider's own field and another attempt's receipt are no evidence.
    from ouroboros._usage_response import PhysicalTiming, physical_timing_fields

    assembled = AssembledResponse({
        "provider": "Wafer",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "duration_ms": 999999, "ttft_ms": 888888},
        "_stream_receipt": {"attempt_id": "att-1", "duration_ms": 140, "ttft_ms": 50},
    })
    norm_u, _c, _f = usage_from_response(assembled, provider="openrouter")
    assert norm_u["response_provider"] == "Wafer"
    assert "duration_ms" not in norm_u and "ttft_ms" not in norm_u
    assert physical_timing_fields(assembled, "att-1") == {"duration_ms": 140, "ttft_ms": 50}
    assert physical_timing_fields(assembled, "att-2") == {}

    non_stream = SimpleNamespace(
        provider="Relace",
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
        _physical_timing=PhysicalTiming(attempt_id="att-3", duration_ms=320),
    )
    norm_ns, _c2, _f2 = usage_from_response(non_stream, provider="openrouter")
    assert "duration_ms" not in norm_ns and physical_timing_fields(non_stream, "att-3") == {"duration_ms": 320}
    spoofed = {"provider": "Relace", "usage": {"prompt_tokens": 1}, "_physical_timing": {"attempt_id": "att-4", "duration_ms": 1}}
    assert physical_timing_fields(spoofed, "att-4") == {}  # parsed JSON is a plain dict, never the host's carrier


def test_r1_review_local_role_named_conn_isolation_and_atomic_switch(tmp_path, monkeypatch):
    from ouroboros import usage_accounting as ua
    from ouroboros.route_inspection import inspect_route
    from ouroboros.tools.control_models import SwitchOutcome
    from ouroboros.tools.control_route_options import apply_switch_model_route_options, run_cited_switch_with_route_options
    from tests._usage_store_testing import fresh_tariff_reads

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    # A catalogue an earlier test left in this process would price the call seeded below without a cost.
    fresh_tariff_reads(monkeypatch)

    # 1. Local-only Main via USE_LOCAL_MAIN=true -> zero OpenRouter HTTP and provider == 'local'.
    or_fetches: list[str] = []
    monkeypatch.setattr(
        "ouroboros.pricing.read_openrouter_endpoint_catalog",
        lambda model, allow_live_fetch=False, force_refresh=False: (or_fetches.append(model) or {}, ""),
    )
    monkeypatch.setattr("ouroboros.route_choice.following_route", lambda role, **kw: ("z-ai/glm-5.3", True) if role == "main" else ("openai::gpt-5", False))
    local_main = inspect_route(role="main", refresh_catalog=True, drive_root=tmp_path)
    assert local_main["ok"] is True and local_main["target"]["provider"] == "local"
    assert or_fetches == []
    cons_role = inspect_route(role="consciousness", refresh_catalog=False, drive_root=tmp_path)
    assert cons_role["ok"] is True and cons_role["target"]["provider"] == "openai"

    # 2. Named @work connection SQL isolation + custody error classification + priced denominator.
    def _seed(model_str: str, cost: float | None, state: str = "settled", prov: str = "Wafer"):
        req = ua.AttemptRequest(
            model=model_str, provider="openrouter", reservation_usd=2.0, global_limit_usd=1000.0,
            drive_root=tmp_path, task_id="t1", root_task_id="t1", category="task", source="test.conn",
            candidate_measurement_kind="canonical_json_v1", candidate_raw_sha256="0" * 64,
            candidate_context_sha256="1" * 64, candidate_raw_size_bytes=2, candidate_context_size_bytes=1,
        )
        res = ua.reserve_attempt(req)
        if state == "released":
            ua.release_attempt(res, reason="pre_dispatch")
            return
        ua.mark_dispatched(res)
        if state == "dispatched":
            return
        ua.settle_attempt(
            res,
            {"prompt_tokens": 1_000_000, "completion_tokens": 1_000, "cached_tokens": 0, "response_provider": prov},
            cost_usd=cost, cost_final=cost is not None,
        )

    _seed("z-ai/glm-5.3", 1.0, "settled", "DefaultProv")
    _seed("openrouter@work::z-ai/glm-5.3", 2.0, "settled", "WorkProv")
    _seed("openrouter@work::z-ai/glm-5.3", None, "settled", "WorkProv")
    _seed("openrouter@work::z-ai/glm-5.3", None, "dispatched", "WorkProv")
    _seed("openrouter@work::z-ai/glm-5.3", None, "released", "WorkProv")

    monkeypatch.setattr(
        "ouroboros.llm_routing.resolve_target",
        lambda m, **kw: {
            "provider": "openrouter", "resolved_model": "z-ai/glm-5.3",
            "usage_model": "openrouter@work::z-ai/glm-5.3",
            "base_url": "https://openrouter.ai/api/v1", "connection": "work",
        },
    )
    named_obs = inspect_route(route="openrouter@work::z-ai/glm-5.3", period="30d", drive_root=tmp_path)
    emp = named_obs["empirical"]
    assert emp["settled_calls"] == 2 and emp["accepted_calls"] == 2
    assert emp["failed_calls"] == 0 and emp["unresolved_calls"] == 0
    assert emp["open_calls"] == 1
    assert emp["cost"] == 2.0 and "cost_usd" not in emp  # the public name; ABI-3 retired cost_usd
    assert emp["priced_prompt_tokens"] == 1_000_000
    assert emp["effective_usd_per_m_prompt"] == 2.0
    assert all(u["provider"] == "WorkProv" for u in emp["by_upstream"])

    # 3. settings_pinned refuses in preflight dry_run BEFORE model mutation; cited_switch plain refusal does not commit.
    monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", "pinned")
    ctx = SimpleNamespace(
        drive_root=tmp_path, task_id="root1", task_metadata={"type": "user"},
        active_model="openrouter::z-ai/glm-5.3", active_use_local=False,
        work_route_options=None,
    )
    rcpt, err = apply_switch_model_route_options(
        ctx, route_options={"ignore": ["baidu"]}, route_scope="standing", dry_run=True,
    )
    assert rcpt is None and "settings_pinned" in err
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)

    monkeypatch.setattr("ouroboros.owner_words.cited_owner_basis", lambda *a, **kw: ({"source": "chat", "quoted": "no baidu"}, ""))
    out = run_cited_switch_with_route_options(
        ctx,
        cited_switch=lambda *a, **kw: SwitchOutcome("Model write refused (plain text without warning prefix).", "refused"),
        refuse=lambda _c, t: f"REFUSED: {t}",
        model="openrouter::z-ai/glm-5.3",
        owner_words="no baidu",
        scope="work",
        project_id="",
        effort="",
        model_as_typed=False,
        ro_kw={"route_options": {"ignore": ["baidu"]}, "route_scope": "work", "route": "", "why": ""},
    )
    assert "OK (route_options)" not in out and "route_options not saved" in out
    assert ctx.work_route_options is None

    # 4. Subagent work clear stores {} (not None) so loop does not fall back to configured_subagent options.
    sub_ctx = SimpleNamespace(
        drive_root=tmp_path, task_id="child1", task_metadata={"parent_task_id": "root1", "configured_subagent": {"route_options": {"ignore": ["baidu"]}}},
        active_model="openrouter::z-ai/glm-5.3", active_use_local=False,
        work_route_options=None,
    )
    rcpt2, err2 = apply_switch_model_route_options(sub_ctx, route_options={}, route_scope="work")
    assert err2 == "" and rcpt2 is not None
    assert sub_ctx.work_route_options.choice("openrouter::z-ai/glm-5.3").options == {}
    assert [route for route, _choice in sub_ctx.work_route_options.entries] == ["openrouter::z-ai/glm-5.3"]


def test_r2_review_regressions_owner_words_merge_suffix_tiers_cyber_pro_privacy(tmp_path, monkeypatch):
    from ouroboros.llm_routing import openrouter_chat_routing, with_work_route_options
    from ouroboros.tools.control_route_options import apply_switch_model_route_options

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: "pro")

    target = {
        "provider": "openrouter",
        "resolved_model": "z-ai/glm-5.3",
        "usage_model": "z-ai/glm-5.3",
        "base_url": "https://openrouter.ai/api/v1",
        "supports_openrouter_extensions": True,
    }
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target", lambda m, **kw: dict(target))

    # 1. Neon P1-1: verified work owner_words must NOT be refused by mind's own standing preference.
    save_serving_preference("openrouter::z-ai/glm-5.3", {"order": ["baidu/fp8"]}, by="mind", drive_root=tmp_path)
    ctx = SimpleNamespace(
        drive_root=tmp_path, task_id="root1", task_metadata={"type": "user"},
        active_model="openrouter::z-ai/glm-5.3", active_use_local=False,
        work_route_options=None,
    )
    monkeypatch.setattr("ouroboros.owner_words.cited_owner_basis", lambda *a, **kw: ({"source": "live_call", "msg_id": "call-7", "cited": "use wafer first"}, ""))
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda *a, **kw: (_sample_catalog(), "2026-12-05"))
    rcpt, err = apply_switch_model_route_options(
        ctx, route_options={"order": ["wafer/us"]}, route_scope="work", owner_words="use wafer first",
    )
    assert err == "" and rcpt is not None and rcpt["effective_routing"]["order"] == ["wafer/us"]
    t1 = dict(target)
    with with_work_route_options({"order": ["wafer/us"]}, route="openrouter::z-ai/glm-5.3", by="owner_words"):
        dispatched = openrouter_chat_routing(t1, [], drive_root=tmp_path)
    assert dispatched["order"] == ["wafer/us"]
    assert "_dropped_layer" not in t1.get("_routing_provenance", {})

    # 2. Astra N1 + B2: standing owner_words only=['wafer/us'] merges with running work owner_words preferred_max_latency;
    # owner_words_basis preserves real verifier keys (msg_id, cited).
    saved = save_serving_preference(
        "openrouter::z-ai/glm-5.3", {"only": ["wafer/us"]}, by="owner_words",
        owner_words="only wafer", owner_words_basis={"source": "live_call", "msg_id": "call-7", "cited": "only wafer"},
        drive_root=tmp_path,
    )
    assert saved["owner_words_basis"]["msg_id"] == "call-7" and saved["owner_words_basis"]["cited"] == "only wafer"
    t2 = dict(target)
    with with_work_route_options({"preferred_max_latency": 2}, route="openrouter::z-ai/glm-5.3", by="owner_words"):
        merged_ow = openrouter_chat_routing(t2, [], drive_root=tmp_path)
    assert merged_ow["only"] == ["wafer/us"] and merged_ow["preferred_max_latency"] == 2

    # 3. Astra N2: :nitro + Priority endpoint and :floor + Flex endpoint are admitted cleanly.
    tier_cat = {
        "std/fp8": PricingSchedule((0.5, 0.05, None, 1.5), source={"endpoint_tag": "std/fp8", "provider_name": "Std", "processing": "standard", "max_completion_tokens": 131_072}),
        "prio/fp8": PricingSchedule((0.9, 0.1, None, 2.5), source={"endpoint_tag": "prio/fp8", "provider_name": "Prio", "processing": "fast", "service_tier": "priority", "max_completion_tokens": 131_072}),
        "flex/fp4": PricingSchedule((0.2, 0.02, None, 0.6), source={"endpoint_tag": "flex/fp4", "provider_name": "FlexP", "processing": "economy", "service_tier": "flex", "max_completion_tokens": 65_536}),
    }
    nitro = compose_openrouter_routing(model="openrouter::z-ai/glm-5.3:nitro", work_options={"only": ["prio/fp8"]}, catalog=tier_cat)
    assert nitro.provider["only"] == ["prio/fp8"]
    floor = compose_openrouter_routing(model="openrouter::z-ai/glm-5.3:floor", work_options={"only": ["flex/fp4"]}, catalog=tier_cat)
    assert floor.provider["only"] == ["flex/fp4"]

    # 4. Neon P1-2: Settings main processing tier "economy" (Flex) enforces K8a & admits Flex endpoints.
    from tests._shared import saved_settings

    saved_settings(monkeypatch, tmp_path, OUROBOROS_MODEL="openrouter::z-ai/glm-5.3",
                   OUROBOROS_MODEL_PROCESSING_PREFERENCES={"main": "economy"})
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda *a, **kw: (tier_cat, "2026-12-05"))
    clear_serving_preference("openrouter::z-ai/glm-5.3", drive_root=tmp_path)
    ctx_flex = SimpleNamespace(
        drive_root=tmp_path, task_id="root1", task_metadata={"type": "user"},
        active_model="openrouter::z-ai/glm-5.3", active_use_local=False,
        work_route_options=None,
    )
    _r_bad, err_k8a = apply_switch_model_route_options(ctx_flex, route_options={"only": ["std/fp8"]}, route_scope="work")
    assert "processing_tier_floor_holds" in err_k8a
    rcpt_flex, err_flex = apply_switch_model_route_options(ctx_flex, route_options={"only": ["flex/fp4"]}, route_scope="work")
    assert err_flex == "" and rcpt_flex is not None and rcpt_flex["effective_routing"]["only"] == ["flex/fp4"]

    # 5. Opus R2-1: Cyber Pro mind speed choice preserves unrelated owner privacy defaults (data_collection, zdr).
    cp_priv = compose_openrouter_routing(
        model="openrouter::z-ai/glm-5.3",
        owner_floor={"data_collection": "deny", "zdr": True, "order": ["baidu/fp8"]},
        standing_options={"sort": "throughput"},
        cyber_pro=True,
    )
    assert cp_priv.provider["sort"] == "throughput"
    assert "order" not in cp_priv.provider
    assert cp_priv.provider["data_collection"] == "deny" and cp_priv.provider["zdr"] is True
