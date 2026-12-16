"""SDK failures reach the physical ledger; a failed answer and an unknown bill can coexist."""
import json
from types import SimpleNamespace

import httpx
import openai
import pytest

from ouroboros import openrouter_cost, pricing, route_inspection, usage_accounting as ua
from ouroboros.context_attempt_reader import read_attempt
from ouroboros.llm_stream import ProviderStreamError
from ouroboros.observability import read_blob_ref
from ouroboros.pricing import estimate_cost_optional
from ouroboros.transport_custody import single_physical_send
from tests._api_provider_testing import transport as transport
from tests._usage_store_testing import ledger_rows


MODEL = "fixture/chat"
ROUTE = f"openrouter::{MODEL}"
PUBLIC = "https://openrouter.ai/api/v1"


@pytest.mark.parametrize("case", [
    "confirmed", "confirmed_default_tier", "stream_request_http_refusal", "edge_no_router_receipt",
    "edge_no_router_receipt_with_tariff", "legacy_phrase", "false_attempt",
    "upstream", "selected_endpoint", "byok", "contradictory_price", "positive_price", "stream_frame",
    "error_metadata_attempts", "metadata_attempts", "metadata_provider", "metadata_byok", "metadata_price",
    "metadata_tools", "metadata_tokens", "error_provider_code", "metadata_provider_error_code",
    "metadata_byok_gateway_fee", "metadata_byok_contradictory_total", "metadata_byok_explicit_total",
    "byok_both_wallets_zero", "byok_both_wallets_paid",
    "bare_zero_clean", "bare_zero_router", "bare_zero_metadata", "bare_zero_error_metadata", "bare_zero_top_provider",
    "explicit_zero_envelope", "explicit_zero_usage_total", "explicit_zero_usage_usd",
    "generation_header", "generation_body", "generation_equal", "generation_conflict", "generation_existing_conflict",
    "generation_invalid_header",
    "missing_tariff", "flat_fee", "paid_tool", "media", "private_base", "direct_api", "wrong_recipient",
])
def test_public_openrouter_400_needs_both_route_and_money_evidence(transport, monkeypatch, case):
    edge_refusal = case in {"edge_no_router_receipt", "edge_no_router_receipt_with_tariff"}
    root, client, _ = transport
    monkeypatch.setattr(ua, "estimate_cost_optional", estimate_cost_optional)
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", PUBLIC)
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH", "openrouter")

    # Load the real catalog parser/cache from synthetic endpoint entries. A flat request meter
    # must produce an unknown token-only bound, even though prompt and completion rates are stated.
    for name in ("_cached_pricing", "_pricing_fetched_at", "_pricing_observed_at", "_pricing_retry_after"):
        monkeypatch.setattr(pricing, name, {})
    rates = {"prompt": "0.00001", "completion": "0.00001", "input_cache_read": "0.00001",
             "input_cache_write": "0.00001", "input_cache_write_1h": "0.00001",
             "request": "0.01" if case == "flat_fee" else "0"}
    catalog = {"data": {"id": MODEL, "endpoints": [
        {"tag": "upstream", "model_id": MODEL, "service_tier": None, "pricing": rates},
    ]}}

    def endpoint_catalog(url, **kwargs):
        assert url == f"{PUBLIC}/models/fixture/chat/endpoints"
        return SimpleNamespace(json=lambda: catalog, raise_for_status=lambda: None)

    monkeypatch.setattr("requests.get", endpoint_catalog)
    if case not in {"missing_tariff", "edge_no_router_receipt"}:
        assert pricing.read_openrouter_endpoint_catalog(ROUTE, allow_live_fetch=True)[0]
    monkeypatch.setattr("requests.get", lambda *a, **kw: pytest.fail("unexpected lookup on the send/refusal path"))
    monkeypatch.setattr("httpx.get", lambda *a, **kw: pytest.fail("generation lookup must be explicit and bound"))

    error = {"code": 400, "message": "Request rejected", "metadata": {"provider_name": None}}
    router = {"attempt": 0, "requested": MODEL, "is_byok": False,
              "endpoints": {"total": 1, "available": [{"provider": "upstream", "model": MODEL, "selected": False}]}}
    body = {"error": error, "openrouter_metadata": router}
    if edge_refusal:
        body = {"error": {"code": 400, "message": 'reasoning.effort: Invalid option: expected one of "max"|"high"'}}
    elif case == "legacy_phrase":
        error["message"] = "Error code: 404 No endpoints found"
        del body["openrouter_metadata"]
    elif case.startswith(("bare_zero_", "explicit_zero_")):
        body["usage"] = {"cost": 0}
        router["attempts"] = []
        body["metadata"] = {"attempts": []}
        error["metadata"]["attempts"] = []
        carrier = {"bare_zero_router": router, "bare_zero_metadata": body["metadata"],
                   "bare_zero_error_metadata": error["metadata"]}.get(case)
        if carrier is not None:
            carrier["attempts"].append({"provider": "upstream", "status": 400})
        if case == "bare_zero_top_provider":
            body["provider"] = "OpenAI"
        if case.startswith("explicit_zero_"):
            error["metadata"]["attempts"].append({"provider": "upstream", "status": 400})
            if case == "explicit_zero_envelope":
                body["total_cost_usd"] = 0
            else:
                field = "total_cost" if case == "explicit_zero_usage_total" else "total_cost_usd"
                body["usage"][field] = 0
    elif case == "false_attempt":
        router["attempt"] = False
    elif case == "upstream":
        router["attempts"] = [{"provider": "upstream", "status": 400}]  # contradicts even a literal count of zero
    elif case == "selected_endpoint":
        router["endpoints"]["available"][0]["selected"] = True
    elif case == "byok":
        router["is_byok"] = True
    elif case == "error_metadata_attempts":
        router["attempts"] = []  # A preferred but empty list cannot erase another receipt's attempts.
        error["metadata"]["attempts"] = [{"provider": "upstream", "status": 400}]
    elif case == "error_provider_code":
        error["metadata"]["provider_code"] = "context_length_exceeded"  # An upstream can return a code without a name.
    elif case in {"metadata_byok_gateway_fee", "metadata_byok_contradictory_total", "metadata_byok_explicit_total"}:
        error["metadata"]["is_byok"] = True  # The usage block itself lacks the matching wallet label.
        body["usage"] = {"cost": 0, "cost_details": {"upstream_inference_cost": .03}}
        if case != "metadata_byok_gateway_fee":
            body["total_cost_usd"] = 0 if case == "metadata_byok_contradictory_total" else .03
    elif case.startswith("metadata_"):
        body["metadata"] = {
            "metadata_attempts": {"attempts": [{"provider": "upstream", "status": 400}]},
            "metadata_provider": {"provider_name": "upstream"},
            "metadata_byok": {"is_byok": True},
            "metadata_price": {"cost_details": {"upstream_inference_cost": .12}},
            "metadata_tools": {"server_tool_use": {"web_search_requests": 1}},
            "metadata_tokens": {"prompt_tokens": 12},
            "metadata_provider_error_code": {"provider_error_code": "context_length_exceeded"},
        }[case]
    elif case == "contradictory_price":
        body["usage"] = {"cost": 0, "total_cost": .12}
    elif case == "positive_price":
        body["usage"] = {"cost": .12}
        error["metadata"]["attempts"] = [{"provider": "upstream", "status": 400}]
    elif case in {"byok_both_wallets_zero", "byok_both_wallets_paid"}:
        error["metadata"].update(is_byok=True, provider_code="context_length_exceeded",
                                 attempts=[{"provider": "upstream", "status": 400}])
        router.update(attempt=1, is_byok=True)
        charge, upstream = (0, 0) if case == "byok_both_wallets_zero" else (.01, .02)
        body["usage"] = {"is_byok": True, "cost": charge, "cost_details": {"upstream_inference_cost": upstream}}
    elif case in {"generation_body", "generation_conflict", "generation_equal", "generation_existing_conflict",
                  "generation_invalid_header"}:
        body["id"] = "gen-fixture" if case == "generation_equal" else "gen-body"

    base = {"private_base": "https://router.invalid/api/v1", "direct_api": "https://api.openai.com/v1",
            "wrong_recipient": "https://elsewhere.invalid/api/v1"}.get(case, PUBLIC)
    if case == "private_base":
        monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", base)
    messages = [{"role": "user", "content": "hello"}]
    if case == "media":
        messages[0]["content"] = [{"type": "image_url", "image_url": {"url": "https://fixture.invalid/example.png"}}]
    outbound, reservations = [], []
    stream_frame = case == "stream_frame"
    header = {
        "generation_header": "gen-fixture", "generation_equal": "gen-fixture", "generation_conflict": "gen-fixture",
        "generation_existing_conflict": "gen-fixture", "generation_invalid_header": "two, ids",
        "wrong_recipient": "gen-fixture", "direct_api": "gen-fixture",
    }.get(case)

    def wire(req):
        assert req.method == "POST" and str(req.url) == base + "/chat/completions"
        outbound.append(json.loads(req.content))
        if stream_frame:
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=f"data: {json.dumps(body)}\n\n".encode())
        if case == "generation_existing_conflict":
            ua.bind_provider_generation("gen-earlier", reservation=reservations[0])
        return httpx.Response(400, json=body, headers={"X-Generation-Id": header} if header else {})

    with openai.OpenAI(api_key="test-key", base_url=base, max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(wire), trust_env=False)) as sdk:
        monkeypatch.setattr(client, "_get_remote_client", lambda _target: sdk)
        error_type = ProviderStreamError if stream_frame else openai.BadRequestError
        with single_physical_send(reservations.append), pytest.raises(error_type):
            client.chat(messages, f"openai::{MODEL}" if case == "direct_api" else ROUTE, max_tokens=16,
                        stream=stream_frame or case == "stream_request_http_refusal",
                        processing_preference="standard" if case == "confirmed_default_tier" else "",
                        wait_for_resources=False, allow_server_web_search=case == "paid_tool",
                        tools=[{"type": "function", "function": {"name": "read", "parameters": {"type": "object"}}}])

    [candidate], [row], [reservation] = outbound, ledger_rows(root), reservations
    free = case in {"confirmed", "confirmed_default_tier", "stream_request_http_refusal"}
    zero = free or case in {"bare_zero_clean", "byok_both_wallets_zero"} or case.startswith("explicit_zero_")
    expected_cost = {"positive_price": .12, "metadata_byok_explicit_total": .03,
                     "byok_both_wallets_paid": .03}.get(case, 0.0 if zero else None)
    final = expected_cost is not None
    assert row["attempt_id"] == reservation.attempt_id
    assert row["state"] == ("settled" if final else "unresolved")
    assert row.get("cost_usd") == expected_cost
    assert bool(row.get("cost_final")) is final
    assert (row.get("settle_reason") == "pre_routing_rejection") is free
    if case == "metadata_byok_explicit_total":
        assert not row.get("cost_invalid") and not row.get("cost_basis")
    if case.startswith("byok_both_wallets_"):
        assert row["cost_basis"] == "byok_gateway_plus_upstream"
    assert row["physical_failure"]["provider_status_code"] == 400
    # Guard the real data conduits: the SDK may expose only the inner error, and add-ons must reach the wire.
    assert read_blob_ref(root, row["physical_failure"]["evidence_ref"])["body"] == body
    assert any(tool["type"] == "openrouter:web_search" for tool in candidate["tools"]) is (case == "paid_tool")
    if case == "media":
        assert candidate["messages"][0]["content"][0]["type"] == "image_url"
        assert row["has_nontext_input"] is True
    if case == "confirmed_default_tier":
        assert candidate["service_tier"] == "default"
    bound = row["reservation_upper_bound_usd"]
    if free or case.startswith(("metadata_", "generation_", "bare_zero_", "explicit_zero_")) or case in {
            "false_attempt", "upstream", "wrong_recipient", "error_metadata_attempts", "error_provider_code"}:
        assert bound is not None and bound > 0
    if case == "edge_no_router_receipt_with_tariff":
        assert bound is not None and bound > 0 and bound == reservation.reservation_upper_bound_usd
    if case in {"flat_fee", "missing_tariff", "edge_no_router_receipt", "paid_tool"}:
        assert bound is None
    expected_hold = 0 if final else round(bound or 0, 6)
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == expected_hold

    if case.startswith("generation_") or case in {"wrong_recipient", "direct_api"}:
        _check_generation_receipt(case, root, row, monkeypatch)

    if edge_refusal or case in {"stream_frame", "wrong_recipient", "private_base", "direct_api"}:
        # A numeric error body, or the same HTTP status from a different recipient, is not the bound Chat reply.
        assert row["transport_outcome"] == ("http_refused" if edge_refusal else "unknown")
        report, _ = read_attempt(root, row["task_id"], row["attempt_id"], report_facts=True)
        assert report["ledger_state"] == "unresolved"
        assert report["transport_observation"] == ("error_reply_recorded" if edge_refusal else "not_confirmed")

    if edge_refusal or case in {"bare_zero_metadata", "bare_zero_error_metadata"}:
        # Transport is known immediately; with or without a bound, the bill still needs a receipt.
        assert row["transport_outcome"] == "http_refused"
        inspected = route_inspection._empirical_route_stats(root, provider="openrouter",
            model_candidates=(row["model"],), period="24h")
        assert inspected["failed_calls"] == 1 and inspected["unresolved_calls"] == 0
        ua.settle_attempt(reservation, {"prompt_tokens": 12, "completion_tokens": 1}, cost_usd=.03, cost_final=True)
        [after] = ledger_rows(root)
        assert after["state"] == "settled" and after["cost_final"] is True
        assert (after["settle_reason"], after["cost_usd"], after["prompt_tokens"]) == ("late_receipt", .03, 12)
        assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == 0
        assert after["physical_failure"] == row["physical_failure"]
        assert after["transport_outcome"] == row["transport_outcome"]
        ua.terminalize_abandoned_attempt(reservation, reason="owner_task_terminal", expected_revision=row["revision"])
        assert ledger_rows(root) == [after], "an older maintenance observation cannot replace the bill"


def _check_generation_receipt(case, root, row, monkeypatch):
    target = {"provider": "openrouter", "base_url": PUBLIC, "api_key": "test-key"}
    binding = row.get("provider_receipt_binding", {})
    expected = {"generation_header": "gen-fixture", "generation_equal": "gen-fixture", "generation_conflict": "gen-fixture",
                "generation_existing_conflict": "gen-earlier", "generation_body": "gen-body",
                "generation_invalid_header": "gen-body"}.get(case)
    assert binding.get("generation_id") == expected
    conflict = {"generation_conflict": "gen-body", "generation_existing_conflict": "gen-fixture"}.get(case)
    if conflict:
        assert binding["conflict"] == {"observed_generation_id": conflict}
    else:
        assert "conflict" not in binding
    if not expected or conflict:
        assert openrouter_cost.fetch_generation_receipt(root, row, target) == {"status": "binding_unavailable"}
        return
    assert openrouter_cost.generation_binding(row)["generation_id"] == expected
    if case != "generation_header":
        return

    def lookup(url, *, params, follow_redirects, **kwargs):
        assert url == f"{PUBLIC}/generation" and params == {"id": "gen-fixture"} and follow_redirects is False
        return httpx.Response(200, json={"data": {"id": "gen-fixture", "total_cost": .03}})

    monkeypatch.setattr(httpx, "get", lookup)
    receipt = openrouter_cost.fetch_generation_receipt(root, row, target)
    assert receipt["status"] == "price" and ledger_rows(root) == [row]
    assert openrouter_cost.apply_retained_receipt(root, row["attempt_id"], receipt)["status"] == "applied"
    after, = ledger_rows(root)
    assert (after["state"], after["cost_final"], after["cost_usd"], after["settle_reason"]) == (
        "settled", True, .03, "late_receipt")
    assert after["physical_failure"] == row["physical_failure"] and after["transport_outcome"] == "http_refused"
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == 0


@pytest.mark.parametrize("wire,carrier,case", [
    pytest.param("http", "error", "wallet-fee", id="http-error-metadata-wallet-fee"),
    pytest.param("body", "error", "wallet-fee", id="body-error-metadata-wallet-fee"),
    pytest.param("body", "error", "upstream-only", id="body-partial-wallet-accepts-late-receipt"),
    pytest.param("sse", "body", "wallet-fee", id="sse-metadata-wallet-fee"),
    pytest.param("http", "router", "wallet-fee", id="http-router-metadata-wallet-fee"),
    pytest.param("body", "body", "contradictory-total", id="body-total-below-upstream-share"),
    pytest.param("http", "body", "contradictory-total", id="http-total-below-upstream-share"),
    pytest.param("sse", "error", "explicit-total", id="sse-complete-wallet-total"),
    pytest.param("body", "error", "explicit-total", id="body-complete-wallet-total"),
    pytest.param("body", "error", "free-pair", id="body-complete-free-wallets"),
    pytest.param("http", "body", "bare-provider", id="http-unqualified-zero-after-provider"),
    pytest.param("sse", "body", "bare-attempt", id="sse-unqualified-zero-after-attempt"),
    pytest.param("body", "error", "bare-previous", id="body-unqualified-zero-after-previous-errors"),
    pytest.param("http", "error", "clean", id="http-clean-refusal-can-shed"),
])
def test_wallet_evidence_drives_both_price_and_owner_baseline_send(transport, monkeypatch, wire, carrier, case):
    from contextlib import nullcontext

    from ouroboros import llm_routing, serving_preferences as sp
    from tests._openrouter_wire import completion

    root, client, _ = transport
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", PUBLIC)
    target = {"provider": "openrouter", "connection": "default", "resolved_model": MODEL,
              "usage_model": ROUTE, "dispatch_account": "api:openrouter@default#fixture",
              "base_url": PUBLIC, "api_key": "test-key", "supports_openrouter_extensions": True}
    sp.save_serving_preference(ROUTE, {"only": ["Anthropic"]}, by="mind", why="synthetic", drive_root=root)
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=root)
    assert routing["only"] == ["Anthropic"] and target["_mind_routing_layer_active"]
    native = {"code": 400, "message": "Request rejected"}
    body = {"choices": [], "error": native, "usage": {"cost": 0}}
    node, key = {"body": (body, "metadata"), "error": (native, "metadata"),
                 "router": (body, "openrouter_metadata")}[carrier]
    hint = {
        "bare-provider": {"provider_name": "fixture upstream"},
        "bare-attempt": {"attempt": 1},
        "bare-previous": {"previous_errors": [{"status": 503}]},
        "clean": {},
    }.get(case, {"is_byok": True})
    node[key] = hint
    if case == "upstream-only":
        body["usage"] = {"cost_details": {"upstream_inference_cost": .03}}
    if case in {"wallet-fee", "contradictory-total", "explicit-total", "free-pair"}:
        body["usage"]["cost_details"] = {"upstream_inference_cost": 0 if case == "free-pair" else .03}
    if case in {"contradictory-total", "explicit-total"}:
        body["total_cost_usd"] = 0 if case == "contradictory-total" else .03
    if case == "free-pair":
        body["usage"]["is_byok"] = True
        native["metadata"]["attempts"] = [{"provider": "fixture upstream", "status": 400}]
    posts = []

    def serve(request):
        assert (request.method, request.url.path) == ("POST", "/api/v1/chat/completions")
        posts.append(json.loads(request.content))
        if len(posts) > 1:
            assert case == "clean", "a refusal with work evidence must not send a second request"
            return httpx.Response(200, json=completion())
        if wire == "sse":
            return httpx.Response(200, headers={"Content-Type": "text/event-stream"},
                                  content=f"data: {json.dumps(body)}\n\n".encode())
        return httpx.Response(400 if wire == "http" else 200, json=body)

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http:
        sdk = openai.OpenAI(api_key="test-key", base_url=PUBLIC, http_client=http, max_retries=0)
        failure_type = {"http": openai.BadRequestError, "sse": ProviderStreamError}.get(wire)
        with pytest.raises(failure_type) if failure_type and case != "clean" else nullcontext():
            response = client._create_chat_completion_with_retries(sdk.chat.completions.create, {
                "model": MODEL, "messages": [{"role": "user", "content": "hello"}], "stream": wire == "sse",
                "extra_body": {"provider": routing}}, target)
            if case != "clean":
                _, usage = client._normalize_remote_response(response.model_dump(), target, wire_completion=response)
                assert usage.get("cost") == {"explicit-total": .03, "free-pair": 0}.get(case)
    assert len(posts) == (2 if case == "clean" else 1)
    assert posts[0]["provider"]["only"] == ["Anthropic"]
    row, *rescue = ledger_rows(root)
    amount = {"explicit-total": .03, "free-pair": 0, "clean": 0}.get(case)
    assert (row["state"], row.get("cost_usd"), bool(row.get("cost_final"))) == (
        "unresolved" if amount is None else "settled", amount, amount is not None)
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == (1 if amount is None else 0)
    if case == "upstream-only":
        reservation = ua.AttemptReservation(row["attempt_id"], root, row["model"], row["provider"], 1.0)
        ua.settle_attempt(reservation, {}, cost_usd=.03, cost_final=True)
        [refined] = ledger_rows(root)
        assert (refined["state"], refined["settle_reason"], refined["cost_usd"]) == ("settled", "late_receipt", .03)
        assert refined["physical_failure"] == row["physical_failure"]
    if case == "clean":
        assert "only" not in posts[1].get("provider", {})
        [accepted] = rescue
        assert (accepted["state"], accepted["cost_usd"], accepted["cost_final"]) == ("settled", .25, True)
    retained = read_blob_ref(root, row["physical_failure"]["evidence_ref"])["body"]
    assert retained["error"] == native and retained["usage"].get("cost") == (None if case == "upstream-only" else 0)
    if wire != "body":  # The SDK adds its default fields to the returned object only.
        assert retained == body


@pytest.mark.parametrize("cost,outcome", [
    pytest.param(None, "error", id="disputed"),
    pytest.param(0.0, "ok", id="settled-zero"),
    pytest.param(0.25, "ok", id="settled-paid"),
    pytest.param(0.25, "error", id="settled-paid-error"),
    pytest.param(0.25, "error-finish", id="settled-paid-error-finish"),
    pytest.param(0.25, "warning", id="settled-paid-warning"),
])
def test_only_the_undisputed_reply_teaches_review_density(transport, monkeypatch, cost, outcome):
    from ouroboros import capability_evidence as ce
    from ouroboros.density_identity import target_scope
    from ouroboros.physical_attempt_context import PhysicalAttemptContext
    from tests._openrouter_wire import completion

    root, client, _ = transport
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", PUBLIC)
    target = {"provider": "openrouter", "connection": "default", "resolved_model": MODEL,
              "usage_model": ROUTE, "dispatch_account": "api:openrouter@default#fixture",
              "base_url": PUBLIC, "api_key": "test-key", "supports_openrouter_extensions": True}
    tokenizer = target_scope(target)
    assert tokenizer
    physical = PhysicalAttemptContext(
        profile="owner_max", rendered_mode="max", measurement_basis="cold_estimate", route_fp="route",
        round_id="r1", target_total_tokens=None, capacity_total_tokens=1_000_000,
        context_target_miss=False, automatic_pass_used=False, view_kind="owner_turn",
        window_witness_bound=True, window_observation_fp="window")
    cold = (ce.COLD_START_TOKEN_DENSITY, "cold_conservative")
    assert ce.resolve_review_token_density(root, ROUTE, tokenizer=tokenizer) == cold

    counts = {"prompt_tokens": 50_000, "completion_tokens": 2, "total_tokens": 50_002}
    if cost is None:
        answer = completion(
            model=MODEL, choices=[], error={"code": 400, "message": "Request rejected"},
            metadata={"is_byok": True}, total_cost_usd=0,
            usage={**counts, "cost": 0, "cost_details": {"upstream_inference_cost": .03}},
        )
    else:
        answer = completion(model=MODEL, usage={**counts, "cost": cost})
        if outcome in {"warning", "error"}:
            answer["error"] = {"code": 502, "message": "Late upstream report"}
        if outcome == "error":
            answer["choices"] = []
        if outcome == "error-finish":
            answer["choices"][0]["finish_reason"] = "error"

    posts = []

    def serve(request):
        assert (request.method, str(request.url)) == ("POST", PUBLIC + "/chat/completions")
        posts.append(json.loads(request.content))
        return httpx.Response(200, json=answer)

    with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http, ua.bind_physical_attempt_context(physical):
        sdk = openai.OpenAI(api_key="test-key", base_url=PUBLIC, http_client=http, max_retries=0)
        response = client._create_chat_completion_with_retries(sdk.chat.completions.create, {
            "model": MODEL, "messages": [{"role": "user", "content": "word " * 32_000}],
            "stream": False, "max_tokens": 16,
        }, target)

    [post], [row] = posts, ledger_rows(root)
    capture = ua.last_physical_attempt_capture()
    assert post["model"] == MODEL and response.usage.prompt_tokens == 50_000
    assert capture.attempt_id == row["attempt_id"]
    assert 5_000 <= capture.prompt_tokens_bounded_estimate <= 100_000
    assert row["reservation_upper_bound_usd"] == 1.0
    assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == (1.0 if cost is None else 0.0)
    density = ce.resolve_review_token_density(root, ROUTE, tokenizer=tokenizer)
    facts = ce._read(root)
    store, windows = facts.get("token_density", {}), facts.get("main_windows", {})
    if cost is None:
        assert capture.state == row["state"] == "unresolved"
        assert row["reason"] == "Received failure does not establish a complete bill"
        assert row.get("cost_usd") is None and not row.get("cost_final")
        assert store == windows == {} and density == cold
    else:
        assert capture.state == row["state"] == "settled"
        assert row["cost_usd"] == cost and row["cost_final"] is True
        assert row["prompt_tokens"] == 50_000
        if outcome in {"error", "error-finish"}:
            assert row["physical_failure"]["stage"] == "response_body_error"
            assert capture.density_scope == "" and store == windows == {} and density == cold
            return
        assert response.choices[0].message.content == "done" and "physical_failure" not in row
        assert capture.density_scope == tokenizer
        assert windows["window"]["observations"][-1]["accepted"] == 50_000
        assert set(store) == {tokenizer}
        [witness] = store[tokenizer]["pairs"]
        estimate = capture.prompt_tokens_bounded_estimate
        assert (witness["prompt_tokens"], witness["prompt_chars"], witness["basis"], witness["source"]) == (
            50_000, 4 * estimate, ce.MAIN_DENSITY_BASIS, "dispatch_usage",
        )
        assert density[1] == "measured"
        assert density[0] == pytest.approx(50_000 / estimate * ce.MEASURED_DENSITY_SAFETY_FACTOR)


@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("wallet", [False, True], ids=["clean-signature-refusal", "partial-wallet-bill"])
def test_signature_repair_does_not_repeat_a_post_with_wallet_evidence(transport, monkeypatch, asynchronous, wallet):
    import asyncio

    from tests._openrouter_wire import completion

    root, client, _ = transport
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    target = {"provider": "openrouter", "resolved_model": MODEL, "usage_model": ROUTE,
              "connection": "default", "base_url": PUBLIC, "api_key": "test-key",
              "supports_openrouter_extensions": True}
    kwargs = {"model": MODEL, "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": "Working", "reasoning_details": [{"type": "reasoning.encrypted", "data": "sig"}]},
        {"role": "user", "content": "continue"},
    ]}
    error = {"code": 400, "message": "Corrupted thought signature"}
    body = {"error": error}
    if wallet:
        error["metadata"] = {"is_byok": True}
        body["usage"] = {"cost": 0, "cost_details": {"upstream_inference_cost": .03}}
    posts = []

    def serve(request):
        assert (request.method, request.url.path) == ("POST", "/api/v1/chat/completions")
        posts.append(json.loads(request.content))
        return httpx.Response(400, json=body) if len(posts) == 1 else httpx.Response(200, json=completion())

    async def send_async():
        async with httpx.AsyncClient(transport=httpx.MockTransport(serve), trust_env=False) as http:
            sdk = openai.AsyncOpenAI(api_key="test-key", base_url=PUBLIC, http_client=http, max_retries=0)
            return await client._create_chat_completion_with_retries_async(sdk.chat.completions.create, kwargs, target)

    def send():
        if asynchronous:
            return asyncio.run(send_async())
        with httpx.Client(transport=httpx.MockTransport(serve), trust_env=False) as http:
            sdk = openai.OpenAI(api_key="test-key", base_url=PUBLIC, http_client=http, max_retries=0)
            return client._create_chat_completion_with_retries(sdk.chat.completions.create, kwargs, target)

    if wallet:
        with pytest.raises(openai.BadRequestError):
            send()
        [row] = ledger_rows(root)
        assert len(posts) == 1 and (row["state"], row.get("cost_usd")) == ("unresolved", None)
        assert ua.usage_projection(root)["unresolved_upper_bound_usd"] == 1
    else:
        assert send().choices[0].message.content
        assert len(posts) == 2 and len(ledger_rows(root)) == 2
        assert "reasoning_details" not in posts[1]["messages"][1]
    assert posts[0]["messages"][1]["reasoning_details"] == kwargs["messages"][1]["reasoning_details"]
