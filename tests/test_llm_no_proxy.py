"""``no_proxy`` asks for a client of one call; the process, never that word, chooses the way to the provider.

Covers:
- the Anthropic lane takes the installation's proxy whoever asks, and a forked child sends past it without a lookup
- the lane gets the caller's timeout from ``chat`` and ``chat_async``
- ``chat_async``'s client of one call for another provider follows the same process fact
- plan_review, review.py, review_multi_model.py ask for a client of one call
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _isolated_request_capabilities(monkeypatch, tmp_path):
    """Each fake provider starts without another test's learned wire policy."""
    from ouroboros import request_wire_contract
    from ouroboros.llm import LLMClient

    # A successful retry persists a drop-field action as exact-route wire
    # evidence, so each test gets its own evidence root; a warm /models
    # cache can also strip temperature before the fake's first rejection.
    monkeypatch.setattr(request_wire_contract, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_CACHE", {})
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", False)


PROXY = "http://proxy.invalid:3128"


def _behind_a_proxy(monkeypatch, *, forked):
    """An installation whose environment names a proxy, and the spawner's word for this process: a child forked on macOS
    may not look the system's proxies up (that lookup kills it)."""
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
        monkeypatch.setenv(name, PROXY)
    monkeypatch.setenv("OUROBOROS_TRANSPORT_NO_PROXY", str(int(forked)))
    if forked:
        for lookup in ("urllib.request.getproxies", "urllib.request.proxy_bypass", "httpx._utils.getproxies",
                       "requests.utils.getproxies", "requests.utils.proxy_bypass"):
            monkeypatch.setattr(lookup, lambda *_a: pytest.fail("a forked child asked the system for its proxies"))


# ---------------------------------------------------------------------------
# Test: the Anthropic lane's way to the provider is the process's
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("no_proxy", [False, True], ids=["main", "review"])
@pytest.mark.parametrize("forked", [False, True], ids=["server_policy", "forked"])
def test_the_anthropic_lane_takes_the_installations_proxy_whoever_asks(monkeypatch, forked, no_proxy):
    """Behind a proxy a review's or a picture's send reaches Anthropic through it, as Main's does. A forked child sends
    directly, and its send asks nobody for a proxy."""
    import json

    import requests

    from ouroboros.llm import LLMClient

    _behind_a_proxy(monkeypatch, forked=forked)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key")
    ways = []

    def send(_adapter, request, **kwargs):  # the wire: what requests decided is in its arguments
        ways.append(dict(kwargs["proxies"]).get("https"))
        response = requests.Response()
        response.status_code, response.url = 200, request.url
        response._content = json.dumps({
            "content": [{"type": "text", "text": "Hi"}], "usage": {"input_tokens": 10, "output_tokens": 5},
            "stop_reason": "end_turn", "role": "assistant", "model": "claude-opus-4-5",
        }).encode()
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    message, _usage = LLMClient().chat([{"role": "user", "content": "hello"}], "anthropic::claude-opus-4-5",
                                       max_tokens=1024, no_proxy=no_proxy)
    assert message["content"] == "Hi" and ways == [None if forked else PROXY]


def test_chat_anthropic_uses_requests_post():
    """The client uses requests.post for both sends rather than opening its own Session."""
    from requests import Response

    from ouroboros.llm import LLMClient

    target = {
        "provider": "anthropic",
        "resolved_model": "claude-opus-4-5",
        "usage_model": "anthropic/claude-opus-4-5",
        "api_key": "test-key",
        "base_url": "https://api.anthropic.com/v1",
        "default_headers": {},
        "supports_openrouter_extensions": False,
        "supports_generation_cost": False,
    }
    messages = [{"role": "user", "content": "hello"}]
    client = LLMClient()

    ok_response = MagicMock()
    ok_response.raise_for_status = MagicMock()
    ok_response.status_code = 200
    ok_response.json.return_value = {
        "content": [{"type": "text", "text": "Hi"}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "stop_reason": "end_turn",
        "role": "assistant",
    }
    # A bare mock invents model_dump(), masking the plain text behind a fictitious SDK body.
    rejected_response = Response()
    rejected_response.status_code = 400
    rejected_response.reason = "Bad Request"
    rejected_response.url = "https://api.anthropic.com/v1/messages"
    rejected_response.encoding = "utf-8"
    rejected_response._content = b"temperature is not supported for this model"
    rejected_response._content_consumed = True

    session_called = []

    class FakeSession:
        def __init__(self):
            self.trust_env = True
        def post(self, url, **kwargs):
            session_called.append(True)
            return ok_response

    fake_post = MagicMock(side_effect=[ok_response, rejected_response, ok_response])

    with patch("requests.post", side_effect=fake_post), \
         patch("requests.Session", FakeSession):
        client._chat_anthropic(
            target, messages, None, "medium", 1024, "auto", None
        )
        target["resolved_model"] = "claude-opus-4-8"
        target["usage_model"] = "anthropic/claude-opus-4-8"
        client._chat_anthropic(
            target, messages, None, "medium", 1024, "auto", 0.2
        )

    direct_target = client._resolve_remote_target("anthropic::claude-opus-4.8")

    assert fake_post.call_count == 3, "requests.post should retry once for parameter rejection"
    assert len(session_called) == 0, "only an address reached past a proxy opens its own Session"
    assert [call.args[0] for call in fake_post.call_args_list[1:]] == [rejected_response.url] * 2
    captured_payloads = [call.kwargs.get("json") or {} for call in fake_post.call_args_list]
    assert captured_payloads[1]["model"] == "claude-opus-4-8"
    assert captured_payloads[1]["temperature"] == 0.2
    assert captured_payloads[2]["model"] == "claude-opus-4-8"
    assert "temperature" not in captured_payloads[2]
    # v6.73.2 named-param binding: the error names ONLY temperature, so the
    # thinking/output_config effort carrier SURVIVES the retry — a temperature
    # rejection no longer collaterally strips reasoning control.
    assert captured_payloads[1]["thinking"] == captured_payloads[2]["thinking"] == {"type": "adaptive"}
    assert captured_payloads[1]["output_config"] == captured_payloads[2]["output_config"] == {"effort": "medium"}
    assert direct_target["provider"] == "anthropic"
    assert direct_target["resolved_model"] == "claude-opus-4-8"
    assert direct_target["usage_model"] == "anthropic/claude-opus-4-8"


def test_chat_anthropic_honors_explicit_timeout():
    from ouroboros.llm import LLMClient

    target = {
        "provider": "anthropic",
        "resolved_model": "claude-opus-4-5",
        "usage_model": "anthropic/claude-opus-4-5",
        "api_key": "test-key",
        "base_url": "https://api.anthropic.com/v1",
        "default_headers": {},
        "supports_openrouter_extensions": False,
        "supports_generation_cost": False,
    }
    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = {
        "content": [{"type": "text", "text": "Hi"}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "stop_reason": "end_turn",
        "role": "assistant",
    }
    fake_post = MagicMock(return_value=fake_response)

    with patch("requests.post", side_effect=fake_post):
        LLMClient()._chat_anthropic(
            target, [{"role": "user", "content": "hello"}], None, "medium", 1024, "auto", None, timeout=77.0,
        )

    assert fake_post.call_args.kwargs["timeout"] == 77.0


# ---------------------------------------------------------------------------
# Test: chat and chat_async hand the Anthropic lane the caller's timeout
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("asynchronous", [False, True])
def test_the_anthropic_lane_gets_the_callers_timeout(asynchronous):
    """The lane takes no word about the way to the provider, so the timeout follows the temperature in both callers."""
    from ouroboros.llm import LLMClient

    client = LLMClient()
    captured = []

    def lane(target, messages, tools, effort, max_tokens, tool_choice, temperature=None, timeout=None):
        captured.append((temperature, timeout))
        return {"role": "assistant", "content": "Hi"}, {"prompt_tokens": 10, "completion_tokens": 5}

    call = dict(messages=[{"role": "user", "content": "hello"}], model="anthropic::claude-opus-4-5",
                temperature=0.2, no_proxy=True, timeout=88.0)
    with patch.object(client, "_chat_anthropic", side_effect=lane):
        asyncio.run(client.chat_async(**call)) if asynchronous else client.chat(**call)

    assert captured == [(0.2, 88.0)]


# ---------------------------------------------------------------------------
# Test: chat_async's client of one call for a non-Anthropic provider
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("forked", [False, True], ids=["server_policy", "forked"])
def test_chat_async_client_of_one_call_follows_the_process(monkeypatch, forked):
    """chat_async(no_proxy=True) for a non-Anthropic model sends by its own httpx.AsyncClient, closed after the call:
    through the installation's proxy, and directly in a forked child."""
    from ouroboros.llm import LLMClient

    _behind_a_proxy(monkeypatch, forked=forked)
    client = LLMClient(api_key="test-or-key")
    built = []

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            self.kwargs, self.closed = kwargs, False
            built.append(self)

        async def aclose(self):
            self.closed = True

    fake_oa_client = MagicMock()
    fake_create = AsyncMock(return_value=MagicMock(
        model_dump=lambda: {
            "choices": [{"message": {"role": "assistant", "content": "Hi", "tool_calls": None}}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5},
        }
    ))
    fake_oa_client.chat.completions.create = fake_create

    # Resolve SDK inheritance before substituting its HTTP base class.
    with patch("openai.AsyncOpenAI", return_value=fake_oa_client), \
         patch("httpx.AsyncClient", FakeAsyncClient), \
         patch("requests.get", side_effect=AssertionError("no_proxy must not use requests.get")):
        asyncio.run(client.chat_async(messages=[{"role": "user", "content": "hello"}], model="openai/gpt-5.5",
                                      no_proxy=True))

    [http] = built
    assert http.closed and http.kwargs["trust_env"] is not forked
    if forked:
        assert http.kwargs["mounts"] == {}
    else:
        assert "transport" not in http.kwargs, "an explicit transport would disable httpx's own proxy mounts"


def test_chat_remote_no_proxy_retries_openrouter_parameter_rejection(monkeypatch):
    """OpenRouter no_proxy path retries once without optional sampling params."""
    from ouroboros.llm import LLMClient

    client = LLMClient(api_key="test-or-key")
    target = client._resolve_remote_target("anthropic/claude-opus-4.8")
    messages = [{"role": "user", "content": "hello"}]
    captured_kwargs = []

    class ParameterRejection(RuntimeError):
        status_code = 404
        body = {"error": {
            "message": "No endpoints found for requested parameter temperature",
        }}

    class FakeCompletions:
        def create(self, **kwargs):
            captured_kwargs.append(kwargs)
            if len(captured_kwargs) == 1:
                raise ParameterRejection(
                    "404 No endpoints found for requested parameter temperature"
                )
            return MagicMock(
                model_dump=lambda: {
                    "choices": [{"message": {"role": "assistant", "content": "ok", "tool_calls": None}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 5},
                }
            )

    fake_oa_client = MagicMock()
    fake_oa_client.chat.completions = FakeCompletions()
    fake_http_client = MagicMock()

    with patch.object(client, "_make_no_proxy_client", return_value=(fake_oa_client, fake_http_client)), \
         patch("requests.get", side_effect=AssertionError("no_proxy must not fetch capabilities")):
        msg, usage = client._chat_remote(
            target,
            messages,
            None,
            "medium",
            1024,
            "auto",
            0.2,
            no_proxy=True,
        )

    assert msg["content"] == "ok"
    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["temperature"] == 0.2
    assert "temperature" not in captured_kwargs[1]
    assert captured_kwargs[1]["extra_body"]["reasoning"]["effort"] == "medium"
    assert captured_kwargs[1]["extra_body"]["provider"]["require_parameters"] is True
    fake_http_client.close.assert_called_once()

    # The successful retry learns a route-scoped repair in the durable wire
    # store. A later call must use it on its FIRST send, without another 404.
    with patch.object(client, "_make_no_proxy_client", return_value=(fake_oa_client, fake_http_client)), \
         patch("requests.get", side_effect=AssertionError("no_proxy must not fetch capabilities")):
        learned_msg, _ = client._chat_remote(
            target, messages, None, "medium", 1024, "auto", 0.2, no_proxy=True,
        )
    assert learned_msg["content"] == "ok"
    assert len(captured_kwargs) == 3
    assert "temperature" not in captured_kwargs[2]
    assert captured_kwargs[2]["extra_body"]["reasoning"]["effort"] == "medium"
    assert captured_kwargs[2]["extra_body"]["provider"]["require_parameters"] is True
    assert fake_http_client.close.call_count == 2


def test_chat_remote_no_proxy_uses_warm_capabilities_without_a_rejection(monkeypatch):
    """A prior catalog fetch can omit temperature before the first no_proxy send."""
    from ouroboros.llm import LLMClient

    model = "anthropic/claude-opus-4.8"
    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True)
    LLMClient._SUPPORTED_PARAMS_CACHE[model] = {"max_tokens", "reasoning"}
    client = LLMClient(api_key="test-or-key")
    target = client._resolve_remote_target(model)
    response = MagicMock(model_dump=lambda: {
        "choices": [{"message": {"role": "assistant", "content": "ok", "tool_calls": None}}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5},
    })
    fake_oa_client, fake_http_client = MagicMock(), MagicMock()
    fake_oa_client.chat.completions.create.return_value = response

    with patch.object(client, "_make_no_proxy_client", return_value=(fake_oa_client, fake_http_client)), \
         patch("requests.get", side_effect=AssertionError("no_proxy must not fetch capabilities")):
        msg, _ = client._chat_remote(
            target, [{"role": "user", "content": "hello"}], None,
            "medium", 1024, "auto", 0.2, no_proxy=True,
        )

    assert msg["content"] == "ok"
    fake_oa_client.chat.completions.create.assert_called_once()
    payload = fake_oa_client.chat.completions.create.call_args.kwargs
    assert "temperature" not in payload
    assert payload["extra_body"]["reasoning"]["effort"] == "medium"
    assert payload["extra_body"]["provider"]["require_parameters"] is True
    fake_http_client.close.assert_called_once()


# ---------------------------------------------------------------------------
# Test: plan_review ReviewCoordinator path asks for a client of one call
# ---------------------------------------------------------------------------

def test_plan_review_slots_use_no_proxy(tmp_path):
    """The plan ask's shared review-substrate path must pass no_proxy=True."""
    from ouroboros.tools import plan_review_runtime

    captured_kwargs = []

    class FakeLLMClient:
        def chat(self, **kwargs):
            captured_kwargs.append(kwargs)
            return {"content": "AGGREGATE: GREEN\nAll good."}, {
                "prompt_tokens": 100,
                "completion_tokens": 50,
                "resolved_model": "test-model",
            }

    import asyncio as _asyncio
    fake_ctx = type("FakeCtx", (), {
        "drive_root": tmp_path,
        "task_id": "test-plan-review",
        "pending_events": [],
        "event_queue": None,
    })()

    # The slot runner (and its LLMClient construction site) lives in
    # plan_review_runtime; patch the owning module.
    from ouroboros.review_substrate import ReviewSlot

    with patch.object(plan_review_runtime, "LLMClient", return_value=FakeLLMClient()):
        result = _asyncio.run(
            plan_review_runtime.run_plan_review_slots(
                fake_ctx,
                [ReviewSlot(slot_id="slot_1", model="openai/gpt-5.5", effort="high")],
                system_prompt="system prompt",
                user_content="user content",
            )
        )

    assert result[0]["error"] is None
    assert len(captured_kwargs) == 1, "LLM should be called once"
    assert captured_kwargs[0].get("no_proxy") is True, (
        f"Expected no_proxy=True, got {captured_kwargs[0].get('no_proxy')}"
    )


# ---------------------------------------------------------------------------
# Test: review.py _query_model asks for a client of one call
# ---------------------------------------------------------------------------

def test_review_query_model_uses_no_proxy():
    """_query_model in review.py must call chat_async with no_proxy=True.

    _query_model signature: (llm_client, model, messages, semaphore)
    where messages is already a list of {role, content} dicts.
    """
    import asyncio
    from ouroboros.tools import review as review_mod

    captured_kwargs = []

    class FakeLLMClient:
        async def chat_async(self, **kwargs):
            captured_kwargs.append(kwargs)
            return {"content": "PASS"}, {
                "prompt_tokens": 50,
                "completion_tokens": 20,
                "resolved_model": "test-model",
            }

    messages = [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user content"},
    ]

    asyncio.run(
        review_mod._query_model(
            FakeLLMClient(),
            "openai/gpt-5.5",
            messages,
            asyncio.Semaphore(1),
        )
    )

    assert len(captured_kwargs) == 1, "chat_async should be called once"
    assert captured_kwargs[0].get("no_proxy") is True, (
        f"Expected no_proxy=True in review._query_model, got {captured_kwargs[0].get('no_proxy')}"
    )


# ---------------------------------------------------------------------------
# Test: the retrieving seat of the one wave asks for a client of one call
# ---------------------------------------------------------------------------

def test_retrieving_review_seat_uses_no_proxy(tmp_path):
    """A retrieving seat (two-part brief, native inspection episode) must send
    with no_proxy=True.

    The send is the bounded native inspection episode's synchronous ``chat``
    call; the flag rides the shared request the same way it does on every
    other review transport.
    """
    import asyncio
    from ouroboros.review_execution import ReviewRouteKind
    from ouroboros.tools.review_multi_model import _query_model

    captured_kwargs = []

    class FakeLLMClient:
        def chat(self, **kwargs):
            captured_kwargs.append(kwargs)
            return {"content": "[]"}, {"prompt_tokens": 100, "completion_tokens": 50}

    ctx = SimpleNamespace(repo_dir=tmp_path, drive_root=tmp_path, task_id="t", pending_events=[])
    asyncio.run(_query_model(
        FakeLLMClient(), "openai/gpt-5.5", [], asyncio.Semaphore(1), ctx=ctx, slot_id="slot_1",
        route=ReviewRouteKind.API_CHAT, native_retrieval=True,
        session_task="review the staged change", session_root=str(tmp_path)))

    assert len(captured_kwargs) >= 1, "the episode should send at least once"
    for kw in captured_kwargs:
        assert kw.get("no_proxy") is True, (
            f"the retrieving seat sent without no_proxy=True: {kw}"
        )
