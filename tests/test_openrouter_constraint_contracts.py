"""Owner limits hold in the send each role makes, and no price moves an outcome (#4951).

Each table pairs a counterexample with its controls. Owner words lose only the constraint a higher layer
contradicts, and a compatible mind layer still composes under them; a provider name and an endpoint tag, or a
documented quantization level and its variant, meet as the narrower selector at the send as at the preflight; a
child's options are checked at its own tier. A mind pool is weighed on the request the send carries: a helper's input
at its own measured density, and a ``tools`` OpenRouter would route only to endpoints that take it; a preview names
the fields it assumes. A stream received whole and rejected is failed whether its bill came in the stream, later or
never; a cut wire stays unresolved however priced; a Responses refusal counts as its adapter reads it.
"""

from __future__ import annotations

import copy

import pytest

from ouroboros import usage_accounting as ua
from ouroboros.pricing import PricingSchedule
from tests._openrouter_wire import isolated as isolated

ROUTE = "openrouter::z-ai/glm-5.3"
MODEL = "z-ai/glm-5.3"
_TARGET = {"provider": "openrouter", "resolved_model": MODEL, "usage_model": MODEL,
           "base_url": "https://openrouter.ai/api/v1", "processing_preference": "",
           "supports_openrouter_extensions": True, "api_key": "fixture"}
_TOOL = {"type": "function", "function": {"name": "read", "description": "Read one file.",
                                          "parameters": {"type": "object", "properties": {}}}}


def _ep(tag, name, context_length, *, out=8_192, prompt_cap=0, quantization="fp8", processing=None, params=None):
    source = {"tag": tag, "endpoint_tag": tag, "provider_name": name, "quantization": quantization,
              "max_completion_tokens": out, "context_length": context_length, "status": 0}
    for key, value in (("max_prompt_tokens", prompt_cap), ("processing", processing), ("supported_parameters", params)):
        if value:
            source[key] = value
    return PricingSchedule((0.5, 0.05, None, 2.0), source=source)


@pytest.fixture
def catalog(tmp_path, monkeypatch):
    """Fixture storage and one cached endpoint catalogue every reader sees (a test may replace its rows)."""
    rows = {"wafer/us": _ep("wafer/us", "Wafer", 1_048_576, out=65_536),
            "baidu/fp8": _ep("baidu/fp8", "Baidu", 131_072, prompt_cap=131_072)}
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    monkeypatch.delenv("OUROBOROS_OR_PROVIDER", raising=False)
    monkeypatch.setattr("ouroboros.config.get_runtime_mode", lambda: "pro")
    monkeypatch.setattr("ouroboros.pricing._read_endpoint_catalog", lambda *_a, **_k: rows)
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog",
                        lambda *_a, **_k: (rows, "2026-12-06T00:00:00+00:00"))
    monkeypatch.setattr("ouroboros.llm_routing.resolve_target",
                        lambda m, *_a, **_k: {"provider": "openrouter", "model": m.split("::")[-1],
                                              "provider_routing": None})
    monkeypatch.setattr("ouroboros.tools.control_models.cyber_pro", lambda _ctx: False)
    return rows


def _tokens(count):
    return [{"role": "user", "content": "x" * (4 * count)}]


def _send(target, messages, *, reply=4_096, tools=None):
    """The real send: the adapter's kwargs builder composes the routing it puts on the wire."""
    from ouroboros.llm import LLMClient

    kwargs = LLMClient()._build_remote_kwargs(target, messages, "high", reply, "auto", None, tools,
                                              skip_capability_fetch=True)
    return (kwargs.get("extra_body") or {}).get("provider") or {}, target.get("_routing_provenance") or {}


# --- Owner words, one constraint at a time --------------------------------------------------------------------

_CAP, _WORDS = {"max_price": {"prompt": 1}}, {"max_price": {"prompt": 2, "completion": 0.5}}


@pytest.mark.parametrize("floor, words, work, sent, lost", [
    (_CAP, _WORDS, None, {"max_price": {"prompt": 1, "completion": 0.5}}, "max_price.prompt"),
    ({"max_price": {"prompt": 1, "completion": 3}}, _WORDS, None, {"max_price": {"prompt": 1, "completion": 0.5}},
     "max_price.prompt"),
    (_CAP, {"max_price": {"prompt": 2, "completion": 0.5, "request": 0.01}}, None,
     {"max_price": {"prompt": 1, "completion": 0.5, "request": 0.01}}, "max_price.prompt"),
    ({"order": ["wafer"]}, {"ignore": ["Wafer", "baidu/fp8"]}, None, {"order": ["wafer"], "ignore": ["baidu/fp8"]},
     "ignore:Wafer"),
    (_CAP, _WORDS, {"ignore": ["relace"]}, {"max_price": {"prompt": 1, "completion": 0.5}, "ignore": ["relace"]},
     "max_price.prompt"),
    (_CAP, {"max_price": {"prompt": 0.5, "completion": 0.5}}, None, {"max_price": {"prompt": 0.5, "completion": 0.5}},
     None),
    ({"max_price": {"prompt": 1}, "order": ["wafer"]}, {"max_price": {"prompt": 2}, "ignore": ["wafer"]}, None,
     {"max_price": {"prompt": 1}, "order": ["wafer"]}, ""),
], ids=["mixed_price", "reversed_caps", "price_parts", "mixed_ignore", "mind_layer_composes", "no_conflict",
        "all_conflict"])
def test_owner_words_lose_only_the_contradicted_constraint(catalog, floor, words, work, sent, lost):
    """A contradicted price part or ``ignore`` selector is set aside alone (``_dropped_keys``); the words' other
    constraints, and a mind layer compatible with what stays, still bind the send."""
    from ouroboros.openrouter_routing import compose_openrouter_routing_for_dispatch

    composed = compose_openrouter_routing_for_dispatch(
        route_model=MODEL, route_key=ROUTE, host_pins={}, owner_floor=floor, owner_words_options=words,
        standing_options=None, work_options=work, cyber_pro=False)
    assert composed.provider == sent
    if lost is None:
        assert "_dropped_layer" not in composed.provenance
    else:
        assert composed.provenance["_dropped_layer"] == "owner_words"
        assert composed.provenance.get("_dropped_keys", "") == lost


def test_a_works_price_limit_replaces_only_the_part_it_names():
    """A person's standing limit on the price of an answer was erased whole when a work's own limit named the price of
    input alone, so the work could pay above it without anybody having said so."""
    from ouroboros.openrouter_routing import merge_owner_words_layers

    standing = {"max_price": {"prompt": 1, "completion": 2}, "ignore": ["baidu"]}
    joined = merge_owner_words_layers(standing, {"max_price": {"prompt": 0.5}})
    assert joined == {"max_price": {"prompt": 0.5, "completion": 2}, "ignore": ["baidu"]}
    assert merge_owner_words_layers(standing, {"max_price": {"completion": 3}})["max_price"] == {"prompt": 1, "completion": 3}
    assert standing["max_price"] == {"prompt": 1, "completion": 2}


@pytest.mark.parametrize("cyber_pro, pins, words, sent", [
    (True, {}, _WORDS, {"max_price": {"prompt": 2, "completion": 0.5}}),  # Cyber Pro: owner words over Settings
    (False, {"allow_fallbacks": False}, {"allow_fallbacks": True, **_CAP}, {"allow_fallbacks": False, **_CAP}),
], ids=["cyber_pro_words_over_settings", "host_pin_over_words"])
def test_priority_controls_keep_their_order(catalog, cyber_pro, pins, words, sent):
    from ouroboros.openrouter_routing import compose_openrouter_routing_for_dispatch

    composed = compose_openrouter_routing_for_dispatch(
        route_model=MODEL, route_key=ROUTE, host_pins=pins, owner_floor=_CAP if cyber_pro else {},
        owner_words_options=words, standing_options=None, work_options=None, cyber_pro=cyber_pro)
    assert composed.provider == sent and "_dropped_layer" not in composed.provenance


# --- Selectors meet as the narrower one, at the send as at the preflight --------------------------------------

def test_a_provider_name_and_its_endpoint_tag_meet_at_the_send(catalog):
    """Settings' ``Google`` and a work's ``google-vertex/global`` meet as the tag through the cached catalogue the
    send reads; without that catalogue the two names cannot be related and the work's layer yields, saying why."""
    from ouroboros.llm_routing import with_work_route_options
    from ouroboros.openrouter_routing import compose_openrouter_routing

    catalog.clear()
    catalog.update({"google-vertex/global": _ep("google-vertex/global", "Google", 1_048_576, out=65_536),
                    "google/regional": _ep("google/regional", "Google", 1_048_576, out=65_536)})
    floor, work = {"only": ["Google"]}, {"only": ["google-vertex/global"]}
    preflight = compose_openrouter_routing(model=MODEL, owner_floor=floor, work_options=work, catalog=dict(catalog))
    assert preflight.provider == work
    target = {**_TARGET, "provider_routing": floor}
    with with_work_route_options(work, route=ROUTE, by="mind"):
        sent, prov = _send(dict(target), _tokens(300))
        assert sent == work and "_dropped_layer" not in prov
        catalog.clear()  # a cold cache: the residual, named
        sent, prov = _send(dict(target), _tokens(300))
        assert sent == floor and (prov["_dropped_layer"], prov["_drop_code"]) == ("work", "empty_provider_pool")


@pytest.mark.parametrize("upper, lower, met", [
    (["fp8"], ["mxfp8"], ["mxfp8"]),
    (["fp4"], ["nvfp4"], ["nvfp4"]),
    (["mxfp8"], ["fp8"], ["mxfp8"]),
    (["fp8", "bf16"], ["fp8"], ["fp8"]),
    (["fp8"], ["fp4"], None),
], ids=["level_then_variant", "fp4_then_nvfp4", "variant_then_level", "plain_control", "disjoint_control"])
def test_a_quantization_level_and_its_variant_meet_as_the_narrower(catalog, upper, lower, met):
    from ouroboros.openrouter_routing import RouteOptionsError, compose_openrouter_routing

    rows = {"wide/mx": _ep("wide/mx", "Mx", 1_048_576, quantization="mxfp8"),
            "nv/fp4": _ep("nv/fp4", "Nv", 1_048_576, quantization="nvfp4"),
            "plain/fp8": _ep("plain/fp8", "Plain", 1_048_576)}
    for layers in ({"owner_floor": {"quantizations": upper}, "work_options": {"quantizations": lower}},
                   {"owner_floor": {"quantizations": upper}, "owner_words_options": {"quantizations": lower}}):
        if met is None:
            with pytest.raises(RouteOptionsError, match="conflicts with the owner's precision floor"):
                compose_openrouter_routing(model=MODEL, catalog=rows, **layers)
        else:
            assert compose_openrouter_routing(model=MODEL, catalog=rows, **layers).provider == {"quantizations": met}


@pytest.mark.parametrize("child, kept", [({"processing_preference": "economy"}, True),
                                         ({"processing_preference": "standard"}, False),
                                         ({"processing_preference": "", "work_processing": "economy"}, True)],
                         ids=["own_flex_tier", "standard_control", "work_tier_it_runs_on"])
def test_a_childs_options_are_checked_at_the_tier_its_own_sends_ask(catalog, child, kept):
    """A Flex-only pool for a child that runs at Flex is valid, though the scheduling work runs at Standard."""
    from types import SimpleNamespace

    from ouroboros.tools.control_route_options import attach_subagent_route_options

    catalog.clear()
    catalog.update({"std/fp8": _ep("std/fp8", "Std", 1_048_576, processing="standard"),
                    "flex/fp4": _ep("flex/fp4", "Flex", 1_048_576, quantization="nvfp4", processing="economy")})
    ctx = SimpleNamespace(drive_root=None, task_id="root1", task_metadata={"processing_preference": "standard"},
                          active_model=ROUTE, active_use_local=False, work_route_options=None)
    route = {"kind": "api_model", "target_id": ROUTE}
    configured = {"subagent_id": "or-child", "route": route, **child}
    attached, refusal = attach_subagent_route_options(ctx, {"route_options": {"only": ["flex/fp4"]}}, route,
                                                      dict(configured))
    if kept:
        assert refusal == "" and attached["route_options"] == {"only": ["flex/fp4"]}
    else:
        assert attached == configured and refusal.startswith("⚠️ empty_provider_pool")


# --- A mind pool weighed on the request the send carries ------------------------------------------------------

@pytest.mark.parametrize("small_lists, tools, strict, dropped", [
    (["max_tokens", "reasoning"], True, False, "parameter_ignored"),
    (["max_tokens", "reasoning"], False, False, ""),
    (["max_tokens", "reasoning"], True, True, "empty_provider_pool"),
    (None, True, False, ""),
    ("same_as_large", True, False, ""),
], ids=["default_tools", "text_send_control", "require_parameters_control", "unlisted_control", "nobody_lists_tools"])
def test_a_pool_that_would_lose_the_sends_tools_yields_to_one_that_takes_them(catalog, small_lists, tools, strict,
                                                                             dropped):
    """By default OpenRouter routes a sent ``tools`` only to endpoints that support it when some do, and drops the
    field where none does: a mind's pin to an endpoint whose stated list lacks it yields while the owner's route has
    one that takes it; a text send, an unstated list or a pool where nobody takes tools keeps the pin."""
    from ouroboros.llm_routing import with_work_route_options

    large = ["max_tokens", "reasoning"] + ([] if small_lists == "same_as_large" else ["tools"])
    catalog.clear()
    catalog.update({"small/text": _ep("small/text", "Small", 131_072, out=65_536,
                                      params=large if small_lists == "same_as_large" else small_lists),
                    "large/tools": _ep("large/tools", "Large", 1_048_576, out=65_536, params=large)})
    target = {**_TARGET, **({"provider_routing": {"require_parameters": True}} if strict else {})}
    with with_work_route_options({"only": ["small/text"]}, route=ROUTE, by="mind"):
        sent, prov = _send(dict(target), _tokens(300), tools=[copy.deepcopy(_TOOL)] if tools else None)
    if dropped:
        assert "only" not in sent and (prov["_dropped_layer"], prov["_drop_code"]) == ("work", dropped)
    else:
        assert sent.get("only") == ["small/text"] and "_dropped_layer" not in prov


@pytest.mark.parametrize("witness", [True, False], ids=["helper_density_2", "uncalibrated_control"])
def test_a_helpers_input_is_counted_at_its_own_measured_density(catalog, monkeypatch, witness):
    """A helper's 70k estimated tokens at its route's measured 2.0 tokens per estimate are 140k on the wire: a pin to
    a 131k endpoint yields for that send; without a witness the estimate is the count and the pin holds."""
    from ouroboros import capability_evidence as ce
    from ouroboros.llm_routing import with_work_route_options

    fingerprint = ce.route_fingerprint(provider="openrouter", model=MODEL, base_url=_TARGET["base_url"])
    window = ce.CapabilityEvidence(1_048_576, ce.STATUS_CONFIRMED, "openrouter_models", fingerprint, MODEL,
                                   "openrouter", ts=ce.utc_now_iso())
    monkeypatch.setattr(ce, "probe", lambda *_a, **_k: window)  # the cached window, never fetched
    if witness:
        from ouroboros.density_identity import target_scope
        ce.record_token_density(ce.canonical_evidence_root(), MODEL, prompt_chars=280_000, prompt_tokens=140_000,
                                route_fp=fingerprint, basis=ce.MAIN_DENSITY_BASIS, view_kind="helper",
                                tokenizer=target_scope(_TARGET))
    with with_work_route_options({"only": ["baidu/fp8"]}, route=ROUTE, by="mind"):
        sent, prov = _send(dict(_TARGET), _tokens(70_000))
    if witness:
        assert sent == {} and prov["_drop_code"] == "pool_window_too_small" and "140,0" in prov["_drop_message"]
    else:
        assert sent == {"only": ["baidu/fp8"]} and "_dropped_layer" not in prov


def test_a_preview_admits_by_the_fields_every_send_carries_and_promises_nothing(catalog):
    """Under ``require_parameters`` an endpoint whose list lacks ``reasoning`` cannot serve any Chat send; the
    preview says which fields its ``admitted_now`` assumes, so a real send's other fields can still narrow it."""
    from ouroboros.route_inspection import _openrouter_catalog_view

    catalog.clear()
    catalog.update({"noreason/x": _ep("noreason/x", "X", 1_048_576, params=["max_tokens"]),
                    "reason/y": _ep("reason/y", "Y", 1_048_576, params=["max_tokens", "reasoning"]),
                    "unlisted/z": _ep("unlisted/z", "Z", 1_048_576)})
    view = _openrouter_catalog_view(MODEL, {"require_parameters": True}, refresh_catalog=False,
                                    sample_prompt_tokens=1_000, sample_output_tokens=100, sample_cache_hit_rate=0.0)
    assert {row["tag"]: row["admitted_now"] for row in view["endpoints"]} == {
        "noreason/x": False, "reason/y": True, "unlisted/z": True}
    assert view["admission_assumptions"]["sent_fields"] == ["max_tokens", "reasoning"]


# --- An outcome is not its price ------------------------------------------------------------------------------

@pytest.mark.parametrize("case, outcome", [
    ("rejected_unpriced", "failed_calls"), ("rejected_priced", "failed_calls"), ("rejected_late", "failed_calls"),
    ("cut_unpriced", "unresolved_calls"), ("cut_priced", "unresolved_calls"),
])
def test_a_stream_rejected_whole_is_failed_however_its_bill_arrives(isolated, monkeypatch, case, outcome):
    """Through the real chat driver: a terminal stream the parser rejects (an invalid tool-call delta under ``stop``)
    is a known unsuccessful attempt with its price in the stream, applied later or never; a wire cut after partial
    output stays unresolved either way."""
    import httpx

    from ouroboros import pricing
    from tests._openrouter_wire import WireResponse, chunk, completion, observe_route, payload, rows, run_driver, sse
    from tests._openrouter_wire import target as route_target

    monkeypatch.setattr(pricing, "get_pricing", lambda **_: {})
    monkeypatch.setattr(pricing, "read_openrouter_endpoint_catalog", lambda *_a, **_k: ({}, ""))
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(isolated))
    paid = {"usage": completion()["usage"]} if case.endswith("_priced") else {}
    wire, failure = ((sse(chunk({"tool_calls": 1}, "stop", **paid)), None) if case.startswith("rejected")
                     else (sse(chunk({"content": "partial"}, **paid), done=False), httpx.ReadError("lost stream")))
    with ua.capture_attempt_ids() as sent, pytest.raises(Exception):
        run_driver(lambda **_kw: WireResponse(wire, failure=failure), payload(stream=True), route_target())
    attempt_id, = sent
    row = next(row for row in rows(isolated) if row["attempt_id"] == attempt_id)
    assert row["state"] == ("settled" if paid else "unresolved")  # the bill, its own fact
    if case == "rejected_late":
        fact = {"attempt_id": attempt_id, "provider": "openrouter", "cost_usd": 0.05,
                "evidence_ref": "synthetic:generation", "binding": row["provider_receipt_binding"]}
        assert ua.apply_provider_price_receipt(isolated, attempt_id, fact)["status"] == "applied"
    seen = observe_route(isolated, monkeypatch, "openrouter::vendor/test-stream")
    assert {name: seen[name] for name in ("accepted_calls", "failed_calls", "unresolved_calls")} == {
        name: int(name == outcome) for name in ("accepted_calls", "failed_calls", "unresolved_calls")}


def _request(root):
    from ouroboros.physical_attempt_context import PhysicalAttemptContext

    physical = PhysicalAttemptContext(
        profile="owner_max", rendered_mode="max", measurement_basis="fresh_route_usage", route_fp="fp",
        round_id="exec:round:1", target_total_tokens=None, capacity_total_tokens=1_000_000,
        context_target_miss=False, automatic_pass_used=False)
    return ua.AttemptRequest(
        model=MODEL, provider="openrouter", reservation_usd=5.0, global_limit_usd=1000.0, drive_root=root,
        task_id="t1", root_task_id="t1", category="subagent", source="test.or", candidate_measurement_kind="canonical_json_v1",
        candidate_raw_sha256="0" * 64, candidate_context_sha256="1" * 64, candidate_raw_size_bytes=2,
        candidate_context_size_bytes=1, physical_context=physical)


def _counted(root):
    from ouroboros.route_inspection import _empirical_route_stats

    seen = _empirical_route_stats(root, provider="openrouter", model_candidates=(MODEL,), period="24h")
    return seen["accepted_calls"], seen["failed_calls"], seen["unresolved_calls"]


_REFUSAL = {"type": "message", "role": "assistant", "content": [{"type": "refusal", "refusal": "I can't help."}]}
_CALL = {"type": "function_call", "call_id": "call_1", "name": "read", "arguments": "{}", "status": "completed"}
_TEXT = {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "I can't help with that."}]}


@pytest.mark.parametrize("output, status, counted", [
    ([_REFUSAL], "completed", (0, 1, 0)),
    ([_REFUSAL, _CALL], "completed", (1, 0, 0)),
    ([_TEXT], "completed", (1, 0, 0)),
    ([_TEXT], "incomplete", (0, 1, 0)),
], ids=["typed_refusal", "refusal_beside_a_valid_call", "safety_text", "incomplete_control"])
def test_a_responses_reply_counts_as_its_adapter_reads_it(tmp_path, monkeypatch, output, status, counted):
    """A completed Response whose only result is a typed refusal is no answer for the client, so the ledger keeps its
    failure facts and the inspector counts it failed; a valid call beside it, or ordinary refusing text, is an
    answer. The bill settles the same either way."""
    from ouroboros import usage_store

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    usage_store.migrate_from_journal(tmp_path)
    body = {"id": "resp_1", "object": "response", "model": MODEL, "status": status, "output": output,
            **({"incomplete_details": {"reason": "content_filter"}} if status == "incomplete" else {}),
            "usage": {"input_tokens": 10, "output_tokens": 3, "cost": 0.01}}
    with ua.capture_attempt_ids() as sent:
        ua.execute_physical_attempt(_request(tmp_path), lambda: copy.deepcopy(body))
    with usage_store.hold(tmp_path) as txn:
        row = txn.attempt(sent[0])
    assert (row["state"], row["cost_usd"]) == ("settled", 0.01)
    assert ("physical_failure" in row) is (counted[1] == 1)
    assert _counted(tmp_path) == counted


@pytest.mark.parametrize("facts, settled, counted", [
    ({"stage": "raised_exception", "exception_type": "RejectedProviderStream", "outcome_unknown": True}, False,
     (0, 1, 0)),
    ({"stage": "raised_exception", "exception_type": "IncompleteProviderStream"}, True, (0, 0, 1)),
    ({"stage": "raised_exception", "exception_type": "RuntimeError", "provider_status_code": None}, True, (0, 0, 1)),
    ({"stage": "raised_exception", "exception_type": "HTTPStatusError", "provider_status_code": 502}, False,
     (0, 1, 0)),
], ids=["legacy_rejected_unpriced", "legacy_cut_priced", "ambiguous_priced", "provider_status_control"])
def test_earlier_rows_are_read_by_their_own_unambiguous_markers(tmp_path, monkeypatch, facts, settled, counted):
    """Rows written before ``stream_rejected``: a terminal rejection is known by its exception's name, a cut or
    unexplained failure stays unknown however it was priced, a provider's status is failed priced or not."""
    from ouroboros import usage_store

    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path))
    (tmp_path / "state").mkdir(parents=True, exist_ok=True)
    usage_store.migrate_from_journal(tmp_path)
    attempt = ua.reserve_attempt(_request(tmp_path))
    ua.mark_dispatched(attempt)
    if settled:
        ua.settle_attempt(attempt, {"prompt_tokens": 10, "completion_tokens": 1}, cost_usd=0.25, cost_final=True)
    else:
        ua.mark_unresolved(attempt, "stream ended")
    with ua._locked(tmp_path) as view:
        row = view.attempt(attempt.attempt_id)
        view.record_evidence(attempt.attempt_id, {"physical_failure": dict(facts)}, expected_revision=row["revision"])
    assert _counted(tmp_path) == counted
