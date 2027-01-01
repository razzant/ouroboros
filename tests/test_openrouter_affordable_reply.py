"""#5994: a 402 that names what the balance can afford re-sends once at that reply cap.

The recorded shape (issue #5994): every Main request reserves ``MAIN_REPLY_RESERVE_TOKENS``, and
OpenRouter checks the account balance against that ceiling, not against what a reply uses — a
small balance answers 402 "This request requires more credits, or fewer max_tokens. You requested
up to 65536 tokens, but can only afford N." before a single message goes out. The recovery ladder
now re-sends the same request once with the refusal's own ceiling when that ceiling is an ordinary
reply. Nothing here touches the network: the SDK create call is a scripted fake (or a real SDK
over a mock transport), and accounting runs on a temp root.
"""
from __future__ import annotations

import json

import pytest

from ouroboros import usage_accounting as ua
from ouroboros.llm import LLMClient
from tests._openrouter_wire import CREDITS, http_error

MODEL = "anthropic/claude-opus-5.5"
RESERVE = 65_536


def refund_message(affordable=1_204, requested=RESERVE):
    """OpenRouter's own credit sentence with the number it names (#5994)."""
    return (f"This request requires more credits, or fewer max_tokens. You requested up to {requested} "
            f"tokens, but can only afford {affordable}. To increase, visit "
            "https://openrouter.ai/settings/credits and upgrade to a paid account")


def credits_error(message=None, **metadata):
    error = {"code": 402, "message": message if message is not None else refund_message(),
             "metadata": {"error_type": "payment_required", **metadata}}
    return {"error": error}


def target(provider="openrouter"):
    return {"provider": provider, "resolved_model": MODEL, "usage_model": MODEL,
            "base_url": "https://openrouter.ai/api/v1", "api_key": "fixture-key",
            "supports_openrouter_extensions": provider == "openrouter", "supports_generation_cost": True}


def request_kwargs(**extra):
    kwargs = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}],
              "max_tokens": RESERVE, "extra_body": {"provider": {"require_parameters": True}}}
    kwargs.update(extra)
    return kwargs


ANSWER = {"id": "gen-answer", "choices": [{"index": 0, "finish_reason": "stop",
                                           "message": {"role": "assistant", "content": "answer"}}],
          "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    import ouroboros.pricing as pricing
    import ouroboros.request_wire_contract as wire

    monkeypatch.setattr(wire, "canonical_wire_evidence_root", lambda: tmp_path)
    monkeypatch.setattr(pricing, "estimate_cost_optional", lambda *a, **k: None)
    monkeypatch.setattr(ua, "_reservation_cost", lambda request: 1.0)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    with ua.usage_scope(ua.UsageScope(drive_root=tmp_path, task_id="afford-task", root_task_id="afford-task")):
        yield tmp_path


def drive(script, *, provider="openrouter", kwargs=None):
    """Run one ladder call over scripted replies; return (result or raised error, sends)."""
    script, sends = list(script), []

    def reply(candidate):
        sends.append(candidate)
        item = script.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item

    client = LLMClient()
    payload = kwargs or request_kwargs()
    try:
        result = client._create_chat_completion_with_retries(
            lambda **candidate: reply(candidate), payload, target(provider))
    except Exception as exc:  # noqa: BLE001 - the raised error is the outcome under test
        result = exc
    assert not script, "every scripted reply was consumed"
    return result, sends


# --- the sentence itself -----------------------------------------------------------------------------------


def test_the_parser_reads_the_refusals_own_two_numbers():
    from ouroboros.openrouter_credits import affordable_reply_cap

    assert affordable_reply_cap(refund_message()) == 1_204
    assert affordable_reply_cap("You requested up to 65,536 tokens, but can only afford 1,204.") == 1_204
    assert affordable_reply_cap(refund_message(affordable=2 * RESERVE)) is None  # not below what was asked
    assert affordable_reply_cap("Available for 700 tokens. Try again with fewer max_tokens.") is None  # another shape
    assert affordable_reply_cap(CREDITS) is None  # the numberless credit sentence teaches no ceiling
    assert affordable_reply_cap("") is None and affordable_reply_cap(None) is None


def test_the_plan_lowers_only_the_carried_reply_fields():
    from ouroboros.openrouter_credits import plan_affordable_reply_retry

    failure = http_error(402, credits_error())
    sent = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}], "max_tokens": RESERVE}
    retry = plan_affordable_reply_retry(target(), sent, failure)
    assert retry["max_tokens"] == 1_204 and sent["max_tokens"] == RESERVE  # the physical copy stays intact
    assert retry["messages"] == sent["messages"]
    responses = {**sent, "max_completion_tokens": RESERVE}
    responses.pop("max_tokens")
    assert plan_affordable_reply_retry(target(), responses, failure)["max_completion_tokens"] == 1_204


@pytest.mark.parametrize("provider, status, message, metadata", [
    ("openai-compatible", 402, None, {}),  # another provider's money is not this rung's
    ("openrouter", 400, None, {}),  # only the 402 credit refusal names a ceiling
    ("openrouter", 402, CREDITS, {}),  # the numberless credit sentence
    ("openrouter", 402, None, {"limit_source": "openrouter_key_limit"}),  # the router's own key verdict
    ("openrouter", 402, refund_message(affordable=512), {}),  # below an ordinary reply: top up, not cut
])
def test_the_plan_stays_home_outside_its_one_case(provider, status, message, metadata):
    from ouroboros.openrouter_credits import plan_affordable_reply_retry

    failure = http_error(status, credits_error(message=message, **metadata))
    sent = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}], "max_tokens": RESERVE}
    assert plan_affordable_reply_retry(target(provider), sent, failure) is None


def test_a_cap_already_at_or_below_the_named_ceiling_is_not_lowered():
    from ouroboros.openrouter_credits import plan_affordable_reply_retry

    failure = http_error(402, credits_error())
    sent = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 512}
    assert plan_affordable_reply_retry(target(), sent, failure) is None


# --- the ladder itself -------------------------------------------------------------------------------------


def test_a_named_affordable_ceiling_re_sends_once_at_that_cap(isolated):
    outcome, sends = drive([http_error(402, credits_error()), ANSWER])

    assert len(sends) == 2
    assert sends[0]["max_tokens"] == RESERVE and sends[1]["max_tokens"] == 1_204
    assert sends[1]["messages"] == sends[0]["messages"] and sends[1]["extra_body"] == sends[0]["extra_body"]
    assert outcome["choices"][0]["message"]["content"] == "answer"


def test_the_stream_carrier_gets_the_same_retry(isolated):
    from tests.test_router_verdict_reask import Wire

    frame = {"id": "gen-402", "error": {"code": 402, "message": refund_message(),
                                        "metadata": {"error_type": "payment_required"}}}
    outcome, sends = drive([Wire(frame), Wire(ANSWER, b"data: [DONE]\n\n")],
                           kwargs=request_kwargs(stream=True, stream_options={"include_usage": True}))

    assert len(sends) == 2 and sends[1]["max_tokens"] == 1_204
    assert outcome.model_dump()["choices"][0]["message"]["content"] == "answer"


@pytest.mark.parametrize("message, metadata", [
    (CREDITS, {}),  # no number: nothing to lower to
    (None, {"limit_source": "openrouter_key_limit"}),  # the router's own key verdict stays terminal
    (refund_message(affordable=512), {}),  # under the floor: the balance cannot carry a message
])
def test_without_an_affordable_ordinary_reply_the_402_stays_terminal(isolated, message, metadata):
    import openai

    outcome, sends = drive([http_error(402, credits_error(message=message, **metadata))])

    assert len(sends) == 1 and isinstance(outcome, openai.APIStatusError) and outcome.status_code == 402


def test_a_non_openrouter_route_never_pays_this_rung(isolated):
    outcome, sends = drive([http_error(402, credits_error())], provider="openai-compatible")

    assert len(sends) == 1 and isinstance(outcome, Exception)


def test_the_realized_wire_carries_the_lowered_cap(isolated, monkeypatch):
    """Main → the real ladder over a real SDK on a mock transport: the second post asks the named cap."""
    import httpx
    import openai

    from tests._openrouter_wire import completion

    posts = []

    def wire(request):
        posts.append(json.loads(request.content))
        if len(posts) == 1:
            return httpx.Response(402, json=credits_error())
        return httpx.Response(200, json=completion(model=posts[-1]["model"]))

    with openai.OpenAI(api_key="fixture", base_url="https://wire.invalid/v1", max_retries=0,
                       http_client=httpx.Client(transport=httpx.MockTransport(wire))) as sdk:
        LLMClient()._create_chat_completion_with_retries(sdk.chat.completions.create, request_kwargs(), target())

    assert [post["max_tokens"] for post in posts] == [RESERVE, 1_204]
