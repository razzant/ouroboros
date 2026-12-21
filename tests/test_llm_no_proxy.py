"""Regression tests for LLM fork-safety: no_proxy parameter.

Covers:
- chat_async with no_proxy=True uses httpx.AsyncClient(trust_env=False) for non-Anthropic
- chat_async with no_proxy=True passes no_proxy through to _chat_anthropic for Anthropic
- _chat_anthropic with no_proxy=True uses requests.Session(trust_env=False)
- _chat_remote passes no_proxy through to _chat_anthropic for Anthropic provider
- plan_review, review.py, review_multi_model.py call chat_async with no_proxy=True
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


# ---------------------------------------------------------------------------
# Test: _chat_anthropic uses requests.Session(trust_env=False) when no_proxy=True
# ---------------------------------------------------------------------------

def test_chat_anthropic_no_proxy_uses_session_trust_env_false():
    """_chat_anthropic(no_proxy=True) must use requests.Session with trust_env=False."""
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

    fake_response = MagicMock()
    fake_response.raise_for_status = MagicMock()
    fake_response.status_code = 200
    fake_response.json.return_value = {
        "content": [{"type": "text", "text": "Hi"}],
        "usage": {"input_tokens": 10, "output_tokens": 5},
        "stop_reason": "end_turn",
        "role": "assistant",
        "model": "claude-opus-4-5",
    }

    captured_session_trust_env = []



    class FakeSession:
        def __init__(self):
            self.trust_env = True  # Default

        def post(self, url, **kwargs):
            captured_session_trust_env.append(self.trust_env)
            return fake_response

        # Context manager support for `with requests.Session() as session:`
        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

    with patch("requests.Session", FakeSession):
        msg, usage = client._chat_anthropic(
            target, messages, None, "medium", 1024, "auto", None, no_proxy=True
        )

    assert len(captured_session_trust_env) == 1, "Session.post should be called once"
    assert captured_session_trust_env[0] is False, (
        f"Expected trust_env=False, got {captured_session_trust_env[0]}"
    )


def test_chat_anthropic_no_proxy_false_uses_requests_post():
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
            target, messages, None, "medium", 1024, "auto", None, no_proxy=False
        )
        target["resolved_model"] = "claude-opus-4-8"
        target["usage_model"] = "anthropic/claude-opus-4-8"
        client._chat_anthropic(
            target, messages, None, "medium", 1024, "auto", 0.2, no_proxy=False
        )

    direct_target = client._resolve_remote_target("anthropic::claude-opus-4.8")

    assert fake_post.call_count == 3, "requests.post should retry once for parameter rejection"
    assert len(session_called) == 0, "Session should NOT be used for no_proxy=False"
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
            target, [{"role": "user", "content": "hello"}], None, "medium", 1024, "auto", None,
            no_proxy=False, timeout=77.0,
        )

    assert fake_post.call_args.kwargs["timeout"] == 77.0


# ---------------------------------------------------------------------------
# Test: chat_async with no_proxy=True passes through to Anthropic path
# ---------------------------------------------------------------------------

def test_chat_async_no_proxy_anthropic_path():
    """chat_async(no_proxy=True) on an Anthropic model must pass no_proxy=True
    to _chat_anthropic via asyncio.to_thread."""
    from ouroboros.llm import LLMClient

    client = LLMClient()
    messages = [{"role": "user", "content": "hello"}]
    model = "anthropic::claude-opus-4-5"

    captured_no_proxy = []

    def fake_chat_anthropic(target, messages, tools, effort, max_tokens, tool_choice, temp, np=False, timeout=None):
        captured_no_proxy.append(np)
        return {"role": "assistant", "content": "Hi"}, {"prompt_tokens": 10, "completion_tokens": 5}

    with patch.object(client, "_chat_anthropic", side_effect=fake_chat_anthropic):
        asyncio.run(
            client.chat_async(messages=messages, model=model, no_proxy=True)
        )

    assert len(captured_no_proxy) == 1, "_chat_anthropic should be called once"
    assert captured_no_proxy[0] is True, (
        f"no_proxy should be True, got {captured_no_proxy[0]}"
    )


# ---------------------------------------------------------------------------
# Test: chat_async with no_proxy=True uses httpx.AsyncClient for non-Anthropic
# ---------------------------------------------------------------------------

def test_chat_async_no_proxy_non_anthropic_uses_httpx_async_client():
    """chat_async(no_proxy=True) for a non-Anthropic model must create an
    httpx.AsyncClient with trust_env=False and mounts={}."""
    from ouroboros.llm import LLMClient

    client = LLMClient(api_key="test-or-key")
    messages = [{"role": "user", "content": "hello"}]
    model = "openai/gpt-5.5"

    captured_httpx_kwargs = []


    class FakeAsyncClient:
        def __init__(self, **kwargs):
            captured_httpx_kwargs.append(kwargs)
            self.closed = False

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
        asyncio.run(
            client.chat_async(messages=messages, model=model, no_proxy=True)
        )

    assert len(captured_httpx_kwargs) == 1, "httpx.AsyncClient should be created once"
    kw = captured_httpx_kwargs[0]
    assert kw.get("trust_env") is False, f"Expected trust_env=False, got {kw.get('trust_env')}"
    assert kw.get("mounts") == {}, f"Expected mounts={{}}, got {kw.get('mounts')}"


# ---------------------------------------------------------------------------
# Test: _chat_remote passes no_proxy to _chat_anthropic for Anthropic provider
# ---------------------------------------------------------------------------

def test_chat_remote_passes_no_proxy_to_anthropic():
    """_chat_remote with Anthropic target and no_proxy=True must call
    _chat_anthropic with no_proxy=True."""
    from ouroboros.llm import LLMClient

    client = LLMClient()
    messages = [{"role": "user", "content": "hello"}]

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

    captured_no_proxy = []
    captured_timeout = []

    def fake_chat_anthropic(t, msgs, tools, effort, max_tok, tc, temp=None, no_proxy=False, timeout=None):
        captured_no_proxy.append(no_proxy)
        captured_timeout.append(timeout)
        return {"role": "assistant", "content": "Hi"}, {}

    with patch.object(client, "_chat_anthropic", side_effect=fake_chat_anthropic):
        client._chat_remote(
            target, messages, None, "medium", 1024, "auto", None, no_proxy=True, timeout=88.0
        )

    assert len(captured_no_proxy) == 1
    assert captured_no_proxy[0] is True, (
        f"no_proxy should be True when passed to _chat_remote, got {captured_no_proxy[0]}"
    )
    assert captured_timeout[0] == 88.0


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
# Test: plan_review ReviewCoordinator path calls LLM with no_proxy=True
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
# Test: review.py _query_model calls chat_async with no_proxy=True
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
# Test: the retrieving seat of the one wave sends with no_proxy=True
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
