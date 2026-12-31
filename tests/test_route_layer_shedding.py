"""Targeted tests for Commit C3: wire differential mind layer shedding, observed_refusal, and honest preflight receipt."""
from __future__ import annotations

import json
import os
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import (
    llm_routing,
    route_health,
    route_inspection,
    serving_preferences as sp,
    usage_accounting as ua,
)
from ouroboros.llm import LLMClient
from ouroboros.llm_attempt import single_physical_send
from ouroboros.tools.control_route_options import apply_switch_model_route_options


@pytest.fixture
def isolated_root(tmp_path, monkeypatch):
    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.delenv("OUROBOROS_SETTINGS_SHA256", raising=False)
    sp._MEMO.clear()
    sp._PINNED_REFUSALS.clear()
    sp._WORK_REFUSALS.clear()
    route_health._CACHE.clear()
    return root


class _HttpError(RuntimeError):
    def __init__(self, msg: str, *, status_code: int, code: str = "", body: dict | None = None, model_output_received: bool = False):
        super().__init__(msg)
        self.status_code = status_code
        if code:
            self.code = code
        self.body = body or {"error": {"code": status_code, "message": msg}}
        self.model_output_received = model_output_received


class _OkResponse:
    def __init__(self, text: str = "ok"):
        self._payload = {"id": "gen-ok", "choices": [{"message": {"content": text}, "finish_reason": "stop"}], "usage": {"cost": 0.01}}

    def model_dump(self):
        return dict(self._payload)


def _openrouter_target(route_model: str = "openrouter@or-anth::anthropic/claude-opus-5.5", rev: str = "api:openrouter@or-anth#rev1"):
    return {
        "provider": "openrouter",
        "connection": "or-anth",
        "resolved_model": "anthropic/claude-opus-5.5",
        "usage_model": route_model,
        "dispatch_account": rev,
        "base_url": "https://openrouter.ai/api/v1",
        "api_key": "sk-or-test",
        "supports_openrouter_extensions": True,
    }


def test_standing_mind_layer_sheds_on_404_marks_observed_refusal_and_resets_on_rev_or_resave(isolated_root, monkeypatch):
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    route_key = "openrouter@or-anth::anthropic/claude-opus-5.5"
    sp.save_serving_preference(route_key, {"ignore": ["Anthropic"]}, by="mind", why="avoid 400", drive_root=isolated_root)

    target = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    assert routing.get("ignore") == ["Anthropic"]
    assert target.get("_mind_routing_layer_active") == "mind_standing"
    assert target.get("_owner_baseline_routing") == {"require_parameters": True}

    client = LLMClient(api_key="sk-or-test")
    sent_providers: list[dict] = []

    def create(**kwargs):
        prov = (kwargs.get("extra_body") or {}).get("provider") or {}
        sent_providers.append(dict(prov))
        if prov.get("ignore"):
            raise _HttpError(
                "No endpoints available matching your guardrail",
                status_code=404,
                body={"error": {"code": 404, "message": "No endpoints available matching your guardrail"}, "openrouter_metadata": {"attempts": []}},
            )
        return _OkResponse("rescued")

    resp = client._create_chat_completion_with_retries(
        create,
        {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"provider": routing}},
        target,
    )
    assert resp.model_dump()["choices"][0]["message"]["content"] == "rescued"
    assert len(sent_providers) == 2
    assert sent_providers[0].get("ignore") == ["Anthropic"]
    assert "ignore" not in sent_providers[1] and sent_providers[1].get("require_parameters") is True

    # Standing entry now carries observed_refusal bound to rev1 and yields automatically on next send!
    saved = sp.get_serving_preference(route_key, drive_root=isolated_root)
    assert saved["observed_refusal"]["status"] == 404
    assert saved["observed_refusal"]["connection_revision"] == "api:openrouter@or-anth#rev1"

    target2 = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing2 = llm_routing.openrouter_chat_routing(target2, [], drive_root=isolated_root)
    assert "ignore" not in routing2
    assert target2["_routing_provenance"]["_drop_code"] == "serving_layer_refused"
    assert target2.get("_mind_routing_layer_active") is None

    # Rotating connection revision automatically re-activates standing without any timer!
    target3 = _openrouter_target(route_key, "api:openrouter@or-anth#rev2")
    routing3 = llm_routing.openrouter_chat_routing(target3, [], drive_root=isolated_root)
    assert routing3.get("ignore") == ["Anthropic"]

    # Re-saving standing preference clears observed_refusal immediately even on rev1!
    sp.save_serving_preference(route_key, {"ignore": ["Anthropic"]}, by="mind", why="retry after fix", drive_root=isolated_root)
    saved_after = sp.get_serving_preference(route_key, drive_root=isolated_root)
    assert "observed_refusal" not in saved_after
    target4 = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    assert llm_routing.openrouter_chat_routing(target4, [], drive_root=isolated_root).get("ignore") == ["Anthropic"]


def test_shedding_402_rescues_without_durable_mark_and_baseline_failure_blames_nothing(isolated_root, monkeypatch):
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    route_key = "openrouter@or-anth::anthropic/claude-opus-5.5"
    sp.save_serving_preference(route_key, {"only": ["Anthropic"]}, by="mind", why="prefer anthropic", drive_root=isolated_root)
    client = LLMClient(api_key="sk-or-test")

    # 402 BYOK bypass rescues current send cleanly WITHOUT writing durable observed_refusal!
    target = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    calls = []

    def create_402(**kwargs):
        prov = (kwargs.get("extra_body") or {}).get("provider") or {}
        calls.append(dict(prov))
        if prov.get("only"):
            raise _HttpError("Insufficient credits on BYOK", status_code=402)
        return _OkResponse("ok-after-402")

    resp = client._create_chat_completion_with_retries(
        create_402,
        {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"provider": routing}},
        target,
    )
    assert resp.model_dump()["choices"][0]["message"]["content"] == "ok-after-402"
    assert len(calls) == 2
    assert "observed_refusal" not in sp.get_serving_preference(route_key, drive_root=isolated_root)

    # When BOTH mind layer AND baseline fail, blame NOTHING on mind layer and propagate baseline_exc!
    target_both = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing_both = llm_routing.openrouter_chat_routing(target_both, [], drive_root=isolated_root)
    base_exc = _HttpError("Account key disabled", status_code=401)

    def create_both_fail(**kwargs):
        prov = (kwargs.get("extra_body") or {}).get("provider") or {}
        if prov.get("only"):
            raise _HttpError("No endpoints available", status_code=404)
        raise base_exc

    with pytest.raises(_HttpError) as caught:
        client._create_chat_completion_with_retries(
            create_both_fail,
            {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"provider": routing_both}},
            target_both,
        )
    assert caught.value is base_exc
    assert "observed_refusal" not in sp.get_serving_preference(route_key, drive_root=isolated_root)


@pytest.mark.parametrize("raised", [False, True], ids=["body", "raised-http"])
@pytest.mark.parametrize("status, metadata, billed, expected_posts", [
    pytest.param(402, {"limit_source": "openrouter_in_flight_budget"}, False, 1, id="in-flight-limit"),
    pytest.param(402, {"limit_source": "openrouter_key_limit", "scope": "key_limit"}, False, 1, id="key-limit"),
    pytest.param(403, {"limit_source": "openrouter_key_limit"}, False, 1, id="key-limit-403"),
    pytest.param(402, {"scope": "key_limit"}, False, 2, id="scope-alone"),
    pytest.param(403, {"previous_errors": [{"metadata": {"limit_source": "openrouter_key_limit"}}]}, False, 1,
                 id="previous-key-limit"),
    pytest.param(402, {"limit_source": "credit_balance"}, True, 1, id="work-before-billing-error"),
    pytest.param(402, {"limit_source": "credit_balance"}, False, 2, id="clean-billing-refusal"),
    pytest.param(403, {"error_type": "content_policy_violation"}, False, 1, id="policy-second-code"),
    pytest.param(403, {}, False, 2, id="clean-routing-refusal"),
])
def test_baseline_send_requires_an_uncontradicted_routing_refusal(isolated_root, monkeypatch, raised,
                                                                  status, metadata, billed, expected_posts):
    import contextlib

    from openai import APIStatusError, OpenAI
    from tests._openrouter_wire import completion

    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    target = _openrouter_target()
    sp.save_serving_preference(target["usage_model"], {"only": ["Anthropic"]}, by="mind", why="fixture",
                              drive_root=isolated_root)
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    assert routing["only"] == ["Anthropic"] and target["_mind_routing_layer_active"] == "mind_standing"
    error = {"error": {"code": status, "message": "Synthetic provider response", "metadata": metadata}}
    if billed:
        error["usage"] = {"prompt_tokens": 10, "completion_tokens": 0, "cost": 0.01}
    posts = []

    def respond(request):
        assert request.method == "POST" and request.url.path == "/api/v1/chat/completions"
        posts.append(json.loads(request.content)["provider"])
        if len(posts) > 1:
            return httpx.Response(200, json=completion())
        return httpx.Response(status if raised else 200, json={"choices": [], **error})

    client = LLMClient(api_key="sk-or-test")
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        sdk = OpenAI(api_key="sk-or-test", base_url=target["base_url"], http_client=http, max_retries=0)
        with pytest.raises(APIStatusError) if raised and expected_posts == 1 else contextlib.nullcontext() as failure:
            response = client._create_chat_completion_with_retries(
                sdk.chat.completions.create, {"model": target["resolved_model"], "messages": [{"role": "user", "content": "hi"}],
                                              "extra_body": {"provider": routing}}, target)
    assert len(posts) == expected_posts and posts[0]["only"] == ["Anthropic"]
    if "previous_errors" in metadata:  # uncertain work rules out shedding, but the current key did not refuse
        assert not ua.last_physical_attempt_capture().refused_key
    if expected_posts == 2:
        assert "only" not in posts[1] and response.model_dump()["choices"][0]["message"]["content"] == "done"
    elif raised:
        assert failure.value.response.json()["error"] == error["error"]
    else:
        assert response.model_dump()["error"] == error["error"]


@pytest.mark.parametrize("raised", [False, True], ids=["body", "raised-http"])
@pytest.mark.parametrize("alternative", [None, 12_000, 16_384], ids=["unknown", "short", "fits"])
def test_oversize_input_reaches_fit_unless_the_owner_pool_adds_room(isolated_root, monkeypatch, raised, alternative):
    from ouroboros import loop_llm_call, pricing
    from ouroboros.size_refusal import refusal_measure
    from tests._openrouter_wire import _socket_wire, completion
    from tests._usage_store_testing import ledger_rows

    def endpoint(size):
        return pricing.PricingSchedule((1, None, None, 2), source={"context_length": size})

    model, posts = "vendor/test-stream", []
    catalog = {"small": endpoint(8192), "other": endpoint(alternative)} if alternative else {}
    monkeypatch.setattr(pricing, "_read_endpoint_catalog", lambda *a, **kw: catalog)
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    monkeypatch.setattr(loop_llm_call, "main_loop_wire_options", lambda *a, **kw: {"stream": False})
    sp.save_serving_preference(model, {"only": ["small"]}, by="mind", drive_root=isolated_root)
    message = ("This endpoint's maximum context length is 8192 tokens. However, you requested about 13000 tokens "
               "(9000 of text input, 1000 of tool input, 3000 in the output).")

    def respond(request):
        if request.method != "POST":
            return httpx.Response(404)
        posts.append(json.loads(request.content))
        if len(posts) == 2 and alternative == 16_384:
            return httpx.Response(200, json=completion())
        return httpx.Response(400 if raised else 200, json={"error": {"code": 400, "message": message}, "choices": []})

    _socket_wire(monkeypatch, respond)
    usage = {}
    with ua.usage_scope(ua.UsageScope(drive_root=isolated_root, task_id="fit", root_task_id="fit")):
        reply, _ = loop_llm_call.call_llm_with_retry(LLMClient(api_key="fixture"),
            [{"role": "user", "content": "hello"}], model, None, "low", 1, isolated_root / "logs",
            "fit", 1, None, usage, max_tokens=3000)
    assert posts[0]["provider"]["only"] == ["small"]
    assert len(ledger_rows(isolated_root)) == len(posts)
    if alternative == 16_384:
        assert reply["content"] == "done" and len(posts) == 2 and "only" not in posts[1].get("provider", {})
        assert posts[0]["messages"] == posts[1]["messages"]
        assert posts[0]["max_tokens"] == posts[1]["max_tokens"] == 3000
    else:
        assert [post["max_tokens"] for post in posts] == [3000]
        assert reply is None and usage["_last_llm_error_kind"] == "context_overflow"
        assert refusal_measure(usage, 65536) == (8192, 3000, 10000)
        assert "observed_refusal" not in sp.get_serving_preference(model, drive_root=isolated_root)


@pytest.mark.parametrize("message,cap,window,alternative,expected", [
    ("prompt is too long: 140000 tokens > 131072 maximum", 32_768, 131_072, 1_000_000, 2),
    ("This model's maximum context length is 400000 tokens. However, you requested 410000 tokens.",
     20_000, 400_000, 409_999, 1),
    ("This model's maximum context length is 400000 tokens. However, you requested 410000 tokens.",
     20_000, 400_000, 410_000, 2),
])
def test_larger_endpoint_must_hold_the_finalized_ask(isolated_root, monkeypatch, message, cap, window, alternative, expected):
    from ouroboros import pricing, response_limits
    from ouroboros.llm_stream import AssembledResponse

    catalog = {name: pricing.PricingSchedule((1, None, None, 2), source={"context_length": size, "max_completion_tokens": cap})
               for name, size in (("small", window), ("other", alternative))}
    monkeypatch.setattr(pricing, "_read_endpoint_catalog", lambda *_a, **_kw: catalog)
    monkeypatch.setattr(response_limits, "response_limit_for_target",
                        lambda *_a, **_kw: response_limits.ResponseLimit(cap, "confirmed", "owner_ack"))
    monkeypatch.setattr("ouroboros.context_fit.bounded_prompt_tokens_for_payload", lambda *_: 90_000)
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    target = _openrouter_target()
    sp.save_serving_preference(target["usage_model"], {"only": ["small"]}, by="mind", drive_root=isolated_root)
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    sent = []

    def create(**payload):
        sent.append(payload)
        if len(sent) == 1:
            return AssembledResponse({"error": {"code": 400, "message": message}, "choices": []})
        return _OkResponse()

    response = LLMClient(api_key="fixture")._create_chat_completion_with_retries(create, {
        "model": target["resolved_model"], "max_tokens": 65_536, "messages": [{"role": "user", "content": "hi"}],
        "extra_body": {"provider": routing}}, target)
    assert [post["max_tokens"] for post in sent] == [cap] * expected
    assert sent[0]["extra_body"]["provider"]["only"] == ["small"]
    if expected == 2:
        assert "only" not in sent[1]["extra_body"]["provider"] and "error" not in response.model_dump()
    else:
        assert response.model_dump()["error"]["message"] == message


@pytest.mark.parametrize("routed", [False, True], ids=["owner-baseline", "router-reask"])
@pytest.mark.parametrize("kind", ["typed", "tos", "quoted-earlier-tos"])
def test_stream_403_content_does_not_reask_or_shed_a_routing_layer(isolated_root, monkeypatch, routed, kind):
    import contextlib

    from openai import OpenAI
    from ouroboros.llm_stream import ProviderStreamError
    from tests._openrouter_wire import chunk, sse

    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    target = _openrouter_target()
    sp.save_serving_preference(target["usage_model"], {"ignore": ["Google"]}, by="mind", drive_root=isolated_root)
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    assert target["_mind_routing_layer_active"] == "mind_standing"
    marker = "synthetic-private-stream-text"
    tos = f"Request prohibited due to a violation of provider terms of service: {marker}"
    policy = kind != "quoted-earlier-tos"
    words = {"typed": marker, "tos": tos,
             "quoted-earlier-tos": f"No endpoints available matching your guardrail; previous diagnostic: {tos}"}[kind]
    frame = {"error": {"code": 403, "message": words,
                       "metadata": {"error_type": "content_policy_violation"} if kind == "typed" else {}}}
    if routed:
        frame["openrouter_metadata"] = {"attempts": [{"status": 429, "provider": "Anthropic"}]}
    posts, pre_retry_episodes = [], []

    def episode():
        return route_health.active_connection_refusal(isolated_root, "openrouter", target["connection"],
                                                     current_revision=target["dispatch_account"])

    def respond(request):
        assert request.method == "POST" and request.url.path == "/api/v1/chat/completions"
        posts.append(json.loads(request.content)["provider"])
        if len(posts) > 1:
            pre_retry_episodes.append(episode())
        answer = frame if len(posts) == 1 else chunk({"role": "assistant", "content": "done"}, "stop",
                                                    model=target["resolved_model"])
        return httpx.Response(200, headers={"Content-Type": "text/event-stream"}, content=sse(answer))

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        sdk = OpenAI(api_key="sk-or-test", base_url=target["base_url"], http_client=http, max_retries=0)
        with pytest.raises(ProviderStreamError) if policy else contextlib.nullcontext() as rejected:
            response = LLMClient(api_key="sk-or-test")._create_chat_completion_with_retries(
                sdk.chat.completions.create, {"model": target["resolved_model"], "messages": [{"role": "user", "content": "hi"}],
                                              "stream": True, "extra_body": {"provider": routing}}, target)
    assert len(posts) == (1 if policy else 2) and posts[0]["ignore"] == ["Google"]
    if not policy:
        assert response.model_dump()["choices"][0]["message"]["content"] == "done"
        if routed:
            assert pre_retry_episodes == [None]  # An upstream attempt is contrary work for Accounts, not for re-ask.
            assert posts[1]["allow_fallbacks"] is False and posts[1]["only"] == ["Anthropic"]
        else:
            prior, = pre_retry_episodes
            assert prior["status_code"] == 403
            assert "ignore" not in posts[1]
    else:
        assert rejected.value.body["error"]["message"] == words
        assert rejected.value.display_message == "The provider's content filter stopped this request."
        assert not sp.get_serving_preference(target["usage_model"], drive_root=isolated_root).get("observed_refusal")
        assert episode() is None


def test_shedding_guards_owner_words_single_send_inflight_402_output_and_pinned_settings(isolated_root, monkeypatch):
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    route_key = "openrouter@or-anth::anthropic/claude-opus-5.5"
    client = LLMClient(api_key="sk-or-test")

    # 1. owner_words standing layer NEVER sheds!
    sp.save_serving_preference(route_key, {"ignore": ["Anthropic"]}, by="owner_words", owner_words="no anthropic", drive_root=isolated_root)
    target_ow = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing_ow = llm_routing.openrouter_chat_routing(target_ow, [], drive_root=isolated_root)
    assert target_ow.get("_mind_routing_layer_active") is None
    ow_calls = 0

    def fail_404(**kwargs):
        nonlocal ow_calls
        ow_calls += 1
        raise _HttpError("No endpoints available", status_code=404)

    with pytest.raises(_HttpError):
        client._create_chat_completion_with_retries(
            fail_404,
            {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"provider": routing_ow}},
            target_ow,
        )
    assert ow_calls == 1

    # Switch back to mind standing layer for remaining guard tests.
    sp.clear_serving_preference(route_key, allow_owner_clear=True, drive_root=isolated_root)
    sp.save_serving_preference(route_key, {"ignore": ["Anthropic"]}, by="mind", drive_root=isolated_root)

    # 2. single_physical_send() MUST NOT shed!
    target_ss = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing_ss = llm_routing.openrouter_chat_routing(target_ss, [], drive_root=isolated_root)
    ss_calls = 0

    def fail_ss(**kwargs):
        nonlocal ss_calls
        ss_calls += 1
        raise _HttpError("No endpoints available", status_code=404)

    with single_physical_send(lambda _r: None), pytest.raises(_HttpError):
        client._create_chat_completion_with_retries(
            fail_ss,
            {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"provider": routing_ss}},
            target_ss,
        )
    assert ss_calls == 1

    # 3. 402 openrouter_in_flight_budget, 401, 429, 503, ToS 403, and post-output failures MUST NOT shed!
    assert sp.mind_layer_shed_kwargs(target_ss, {}, failure=_HttpError("held", status_code=402, code="openrouter_in_flight_budget")) is None
    assert sp.mind_layer_shed_kwargs(target_ss, {}, failure=_HttpError("bad key", status_code=401)) is None
    assert sp.mind_layer_shed_kwargs(target_ss, {}, failure=_HttpError("rate limit", status_code=429)) is None
    assert sp.mind_layer_shed_kwargs(target_ss, {}, failure=_HttpError("down", status_code=503)) is None
    assert sp.mind_layer_shed_kwargs(target_ss, {}, failure=_HttpError("prohibited due to a violation of provider terms of service", status_code=403)) is None
    assert sp.mind_layer_shed_kwargs(target_ss, {}, failure=_HttpError("midstream", status_code=400, model_output_received=True)) is None


def test_shedding_rescues_a_call_under_pinned_settings(isolated_root, monkeypatch):
    """Under a real OUROBOROS_SETTINGS_SHA256 pin the refused layer is left out of the same call and of the next one."""
    import hashlib
    from ouroboros import config as _cfg
    monkeypatch.setattr(ua, "_reservation_cost", lambda _: 1.0)
    route_key = "openrouter@or-anth::anthropic/claude-opus-5.5"
    client = LLMClient(api_key="sk-or-test")
    sp.save_serving_preference(route_key, {"ignore": ["Anthropic"]}, by="mind", drive_root=isolated_root)
    settings_file = isolated_root / "settings.json"
    settings_bytes = b"{}\n"
    settings_file.write_bytes(settings_bytes)
    monkeypatch.setattr(_cfg, "SETTINGS_PATH", settings_file)
    monkeypatch.setenv("OUROBOROS_SETTINGS_SHA256", hashlib.sha256(settings_bytes).hexdigest())
    target = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    assert routing.get("ignore")
    kwargs = {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}],
              "extra_body": {"provider": routing}}

    def create(**kwargs):
        prov = (kwargs.get("extra_body") or {}).get("provider") or {}
        if prov.get("ignore"):
            raise _HttpError("No endpoints available", status_code=404)
        return _OkResponse("rescued")

    resp = client._create_chat_completion_with_retries(create, kwargs, target)
    assert resp.model_dump()["choices"][0]["message"]["content"] == "rescued"
    # Pinned fallback cache now yields on next dispatch too!
    following = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    assert "ignore" not in llm_routing.openrouter_chat_routing(following, [], drive_root=isolated_root)
    assert following["_routing_provenance"]["_drop_code"] == "serving_layer_refused"


def test_preflight_receipt_discloses_catalog_scope_and_recent_empirical_stats(isolated_root, monkeypatch):
    monkeypatch.setattr("ouroboros.pricing.read_openrouter_endpoint_catalog", lambda *a, **kw: ({}, ""))
    monkeypatch.setattr(
        "ouroboros.llm_routing.resolve_target",
        lambda m, **kw: {
            "provider": "openrouter", "resolved_model": "anthropic/claude-opus-5.5",
            "usage_model": "anthropic/claude-opus-5.5", "base_url": "https://openrouter.ai/api/v1", "connection": "",
        },
    )
    # Seed one recent failed attempt on the default connection.
    req = ua.AttemptRequest(
        model="anthropic/claude-opus-5.5", provider="openrouter", connection="default",
        reservation_usd=1.0, drive_root=isolated_root, task_id="t1", root_task_id="t1",
    )
    with pytest.raises(_HttpError):
        ua.execute_physical_attempt(req, lambda: (_ for _ in ()).throw(_HttpError("No endpoints available", status_code=404)))

    ctx = SimpleNamespace(
        drive_root=isolated_root, task_id="root1", task_metadata={"type": "user"},
        active_model="anthropic/claude-opus-5.5", active_use_local=False, work_route_options=None,
    )
    receipt, err = apply_switch_model_route_options(ctx, route_options={"ignore": ["baidu"]}, route_scope="standing")
    assert not err and receipt is not None
    assert receipt["checked_scope"] == "public_endpoint_catalog"
    assert "guardrails" in receipt["scope_note"]
    assert receipt["empirical_recent"]["failed_calls"] == 1
    assert receipt["empirical_recent"]["failure_causes"][0]["status"] == 404

    # inspect_route reflects standing_yielding when observed_refusal is active.
    sp.record_observed_refusal(
        "anthropic/claude-opus-5.5",
        connection_revision=route_health.live_connection_revision_key("anthropic/claude-opus-5.5"),
        status=404, words="guardrail", drive_root=isolated_root,
    )
    view = route_inspection.inspect_route(route="anthropic/claude-opus-5.5", drive_root=isolated_root)
    assert view["controls"]["standing_yielding"] is True


def test_signature_repair_runs_before_shedding_and_dropped_work_attributes_standing(isolated_root, monkeypatch):
    route_key = "openrouter@or-anth::anthropic/claude-opus-5.5"
    sp.save_serving_preference(route_key, {"ignore": ["Google"]}, by="mind", drive_root=isolated_root)
    client = LLMClient()
    monkeypatch.setattr(client, "_rotate_openrouter_session_affinity", lambda payload, target: payload)

    # 1. Stale reasoning-signature 400 repairs signature FIRST without shedding or blaming standing!
    target = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    routing = llm_routing.openrouter_chat_routing(target, [], drive_root=isolated_root)
    seen_calls = []

    def repair_signature(_target, candidate, _error, sent):
        assert sent == seen_calls[-1]
        return {**candidate, "_sig_stripped": True} if not candidate.get("_sig_stripped") else None

    monkeypatch.setattr(client, "_openrouter_signature_retry_kwargs", repair_signature)

    def create_sig(**kwargs):
        seen_calls.append(kwargs)
        if not kwargs.get("_sig_stripped"):
            raise _HttpError("Invalid thought signature", status_code=400)
        return _OkResponse("sig-repaired")

    resp = client._create_chat_completion_with_retries(
        create_sig,
        {"model": "anthropic/claude-opus-5.5", "messages": [{"role": "user", "content": "hi"}], "extra_body": {"provider": routing}},
        target,
    )
    assert resp.model_dump()["choices"][0]["message"]["content"] == "sig-repaired"
    assert len(seen_calls) == 2
    assert (seen_calls[1].get("extra_body") or {}).get("provider", {}).get("ignore") == ["Google"]
    assert "observed_refusal" not in (sp.get_serving_preference(route_key, drive_root=isolated_root) or {})

    # 2. If work layer was dropped at composition, active_layer attributes mind_standing!
    t_attr = _openrouter_target(route_key, "api:openrouter@or-anth#rev1")
    sp.attach_mind_layer_shed_context(
        t_attr, route_model="anthropic/claude-opus-5.5", route_key=route_key, conn_rev="api:openrouter@or-anth#rev1",
        drive_root=isolated_root, composed_provider={"ignore": ["Google"]}, owner_baseline_provider={},
        eff_work_mind={"only": ["Bad"]}, standing_opts={"ignore": ["Google"]}, provenance={"_dropped_layer": "work"},
    )
    assert t_attr["_mind_routing_layer_active"] == "mind_standing"

    # 3. Re-saving work route options via set_work_route_choice evicts in-process _WORK_REFUSALS.
    work_ctx = SimpleNamespace(work_route_options=None)
    sp.set_work_route_choice(work_ctx, route_key, {"only": ["Anthropic"]})
    sp.record_mind_layer_shed_result(
        {
            "_mind_routing_layer_active": "mind_work", "_mind_routing_route_key": route_key,
            "_mind_routing_connection_revision": "api:openrouter@or-anth#rev1",
            "_mind_routing_work_options": {"only": ["Anthropic"]},
        },
        status_code=404, words="guardrail",
    )
    assert sp.is_work_refused(route_key, {"only": ["Anthropic"]}, "api:openrouter@or-anth#rev1") is not None
    sp.set_work_route_choice(work_ctx, route_key, {"only": ["Anthropic"]})
    assert sp.is_work_refused(route_key, {"only": ["Anthropic"]}, "api:openrouter@or-anth#rev1") is None


SAID = "openrouter@or-anth::anthropic/claude-opus-5.5"


@pytest.fixture(params=["not read", "damaged", "emptied", "a newer version's", pytest.param(
    "a link whose volume is away", marks=pytest.mark.skipif(os.name == "nt", reason="making a link needs a privilege there"))])
def unread(request, isolated_root):
    """My human's words for one route are saved, and a process that has not read them yet cannot."""
    sp.save_serving_preference(SAID, {"zdr": True}, by="owner_words", owner_words="never keep it", drive_root=isolated_root)
    path, real = sp.preferences_path(isolated_root), Path.read_text
    whole, spoiled = path.read_text(encoding="utf-8"), path.stat().st_ino
    spoil = pytest.MonkeyPatch()
    if request.param.startswith("a link"):
        path.unlink()
        path.symlink_to(isolated_root / "away" / path.name)
    elif request.param in ("damaged", "emptied"):
        path.write_text(whole[:-4] if request.param == "damaged" else "", encoding="utf-8")
    elif request.param == "not read":
        spoil.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                      if self == path and path.exists() and path.stat().st_ino == spoiled else real(self, *a, **k))
    else:
        path.write_text(whole.replace('"schema_version":1', '"schema_version":2'), encoding="utf-8")
    sp._MEMO.clear()

    def repair():
        spoil.undo()
        path.unlink(missing_ok=True)
        path.write_text(whole, encoding="utf-8")

    yield SimpleNamespace(root=isolated_root, path=path, repair=repair)
    spoil.undo()


def test_a_request_whose_saved_preferences_were_not_read_does_not_leave(unread, monkeypatch):
    """No route is served then, not even one nothing was ever saved for: nobody knows that either. It is refused
    before any provider is asked, this route alone, with words my human can act on; a figure of it still composes."""
    from ouroboros.llm_attempt import ROUTING_REFUSED, RoutingRefusal
    from ouroboros.loop_llm_call import HOST_DISPATCH_WITHHELD, classify_llm_exception
    from tests._openrouter_wire import _chat, _keepalive_wire, _peer

    figure = _openrouter_target(SAID)
    llm_routing.openrouter_chat_routing(figure, [], drive_root=unread.root)
    assert figure["_routing_provenance"]["_drop_code"] == sp.UNREADABLE
    assert route_inspection.inspect_route(route=SAID, drive_root=unread.root)["controls"]["standing_preference"] is None
    sent = []
    _keepalive_wire(monkeypatch, _peer(sent))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    with pytest.raises(RoutingRefusal) as refused:
        _chat("openrouter::vendor/model")
    assert not sent and refused.value.code == ROUTING_REFUSED
    assert refused.value.presend_guidance == f"vendor/model was not asked. {sp.UNREADABLE_WORDS}"
    assert classify_llm_exception(refused.value).kind != HOST_DISPATCH_WITHHELD, "a fallback elsewhere may answer"
    unread.repair()
    _chat("openrouter::vendor/model")
    assert len(sent) == 1


@pytest.mark.parametrize("rule", ['{"data_collection": "deny"', "{'data_collection': 'deny'}", "resiliance"])
def test_nothing_leaves_for_openrouter_under_an_owner_rule_nobody_can_use(isolated_root, monkeypatch, rule):
    """A brace lost in a launch variable was no rule at all, and the words went to any host. This route alone waits."""
    from ouroboros.llm_attempt import ROUTING_REFUSED, RoutingRefusal
    from ouroboros.llm_openai_compatible import openrouter_web_search_server_tool
    from tests._openrouter_wire import _chat, _keepalive_wire, _peer

    sent = []
    _keepalive_wire(monkeypatch, _peer(sent))
    monkeypatch.setenv("OPENROUTER_API_KEY", "fixture")
    monkeypatch.setattr(LLMClient, "_get_supported_parameters", lambda *a, **k: None)
    monkeypatch.setenv("OUROBOROS_OR_PROVIDER", rule)
    for send in (lambda: _chat("openrouter::vendor/model"),
                 lambda: openrouter_web_search_server_tool(api_key="fixture", model="vendor/model", query="words",
                                                           search_context_size="low", _recovery=lambda *a, **k: sent.append(a))):
        with pytest.raises(RoutingRefusal) as refused:
            send()
        assert not sent and refused.value.code == ROUTING_REFUSED and "OUROBOROS_OR_PROVIDER" in refused.value.presend_guidance
    monkeypatch.setenv("OUROBOROS_OR_PROVIDER", '{"data_collection": "deny"}')
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", json.dumps(  # a row edited by hand holds its own requests alone
        [{"kind": "openrouter", "name": "byok", "api_key": "fixture", "provider_routing": rule}]))
    with pytest.raises(RoutingRefusal, match="provider_routing of this connection"):
        _chat("openrouter@byok::vendor/model")
    assert not sent
    _chat("openrouter::vendor/model")
    assert len(sent) == 1


def test_a_running_process_does_not_go_by_a_choice_it_sees_replaced(isolated_root, monkeypatch):
    """Unchanged, the file is not opened again. Changed and not read, an earlier permission is no answer: my human may
    have just forbidden it. The next read that succeeds serves the new choice."""
    from ouroboros.llm_attempt import RoutingRefusal
    from ouroboros.llm_attempt import sent_openrouter_routing

    path, opened = sp.preferences_path(isolated_root), Path.read_text
    say = lambda zdr: sp.save_serving_preference(SAID, {"zdr": zdr}, by="owner_words", owner_words="my words",  # noqa: E731
                                                 drive_root=isolated_root)
    send = lambda: sent_openrouter_routing(_openrouter_target(SAID), [], drive_root=isolated_root)  # noqa: E731
    say(False)
    remembered = dict(sp._MEMO)
    say(True)
    sp._MEMO.update(remembered)  # as another process holds it, that read the store before the change
    with monkeypatch.context() as refused:
        refused.setattr(Path, "read_text", lambda self, *a, **k: (_ for _ in ()).throw(OSError("injected"))
                        if self == path else opened(self, *a, **k))
        with pytest.raises(RoutingRefusal):
            send()
    assert send()["zdr"] is True
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: pytest.fail("an unchanged file was opened again")
                        if self == path else opened(self, *a, **k))
    assert send()["zdr"] is True


def test_nobody_writes_over_saved_preferences_they_did_not_read_but_my_human_can_start_them_anew(unread):
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.cost_breakdown import make_cost_breakdown_endpoint
    from ouroboros.gateway.route_preferences_api import route_preferences_routes

    seen = lambda: os.readlink(unread.path) if unread.path.is_symlink() else unread.path.read_bytes()  # noqa: E731
    before = seen()
    for write in (lambda: sp.save_serving_preference("openrouter::a/b", {"ignore": ["Baidu"]}, by="mind", drive_root=unread.root),
                  lambda: sp.clear_serving_preference(SAID, drive_root=unread.root),
                  lambda: sp.clear_serving_preference("", allow_owner_clear=False, drive_root=unread.root)):
        with pytest.raises(sp.RouteOptionsError) as refused:
            write()
        assert refused.value.code == sp.UNREADABLE
    assert sp.record_observed_refusal(SAID, connection_revision="r", status=404, drive_root=unread.root) is False
    with TestClient(Starlette(routes=[*route_preferences_routes(unread.root), Route(
            "/api/cost-breakdown", endpoint=make_cost_breakdown_endpoint(unread.root))])) as client:
        costs = client.get("/api/cost-breakdown").json()
        assert costs["route_preferences"] == [] and costs["route_preferences_error"] == sp.UNREADABLE_WORDS
        assert client.delete("/api/route-preferences", params={"route": SAID}).status_code == 409
        assert seen() == before
        assert client.delete("/api/route-preferences", params={"route": "*"}).json()["route_preferences"] == []
        assert "route_preferences_error" not in client.get("/api/cost-breakdown").json()
    assert not os.path.lexists(unread.path), "nothing saved is no file that could be unreadable again"


@pytest.mark.parametrize("later", [
    {"by": "owner_words", "rule": "something new"}, {"by": "owner_words", "options": {"zdr": True, "region": "eu"}},
    {"by": "owner_words", "options": {"zdr": "yes"}}, None])
def test_a_row_this_version_cannot_use_is_kept_and_holds_only_its_own_route(isolated_root, monkeypatch, later):
    """What a later version may write under the same schema, or a hand edit: this one serves the rest and carries that
    row along. An option it does not know is a wish it cannot keep, so the route does not go out without it."""
    from ouroboros.llm_attempt import RoutingRefusal
    from ouroboros.llm_attempt import sent_openrouter_routing

    path = sp.preferences_path(isolated_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"schema_version": 1, "routes": {SAID: later}}), encoding="utf-8")
    monkeypatch.setattr(sp, "MAX_SERVING_PREFERENCES", 2)
    for model in ("old/one", "a/b"):
        sp.save_serving_preference(f"openrouter::{model}", {"ignore": ["Baidu"]}, by="mind", drive_root=isolated_root)
    assert json.loads(path.read_bytes())["routes"][SAID] == later, "a full store drops my own oldest row, never this one"
    with pytest.raises(sp.RouteOptionsError) as whose:
        sp.save_serving_preference(SAID, {"zdr": False}, by="mind", enforce_owner_protection=True, drive_root=isolated_root)
    assert whose.value.code == "owner_words_protected"
    listed = sp.list_serving_preferences_view(drive_root=isolated_root)
    assert [(row["route"], row.get("unusable")) for row in listed] == [("openrouter::a/b", None), (SAID, True)]
    with pytest.raises(RoutingRefusal) as held:
        sent_openrouter_routing(_openrouter_target(SAID), [], drive_root=isolated_root)
    assert held.value.presend_guidance.endswith(f" was not asked. {sp.ROW_UNUSABLE_WORDS}"), "the others still answer"
    other = {**_openrouter_target("openrouter::a/b"), "resolved_model": "a/b"}
    assert sent_openrouter_routing(other, [], drive_root=isolated_root)["ignore"] == ["Baidu"]
    assert sp.clear_serving_preference(SAID, drive_root=isolated_root)["cleared"] is True  # the page's Clear of that one row
    assert sent_openrouter_routing(_openrouter_target(SAID), [], drive_root=isolated_root) is not None
    assert [row["route"] for row in sp.list_serving_preferences(drive_root=isolated_root)] == ["openrouter::a/b"]
    # Nobody says whose it is: not mine to clear, and it does not yield to a refusal as my own choice would.
    path.write_text(json.dumps({"schema_version": 1, "routes": {SAID: {"options": {"zdr": True}, "route": "another"}}}), encoding="utf-8")
    with pytest.raises(sp.RouteOptionsError):
        sp.clear_serving_preference(SAID, allow_owner_clear=False, drive_root=isolated_root)
    assert sp.record_observed_refusal(SAID, connection_revision="r", status=404, drive_root=isolated_root) is False
    assert sp.resolve_standing_layers_for_dispatch(SAID, isolated_root, connection_revision="r")[0] == {"zdr": True}
    assert sp.list_serving_preferences(drive_root=isolated_root)[0]["route"] == SAID, "its key names it, not a field of it"
