import json
import logging
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ouroboros.loop_transport import provider_failure_hint as _provider_failure_hint
from ouroboros.loop_llm_call import (
    RETRY_WALL_EXHAUSTED_KEY,
    _normalize_usage_cost,
    call_llm_with_retry,
    classify_llm_exception,
)
from ouroboros.usage_accounting import PhysicalAttemptContext, UsageAccountingError


class _FailingLLM:
    def chat(self, **kwargs):
        raise RuntimeError("AuthenticationError('401 invalid_api_key')")


class _QuotaFailingLLM:
    calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        raise RuntimeError("Provider returned 402 insufficient credits")


class _SuccessfulLLM:
    def chat(self, **kwargs):
        return {"content": "ok"}, {"provider": "anthropic", "resolved_model": "anthropic/claude-sonnet-4-6"}


class _LengthStoppedLLM:
    def chat(self, **kwargs):
        return (
            {"content": "partial response", "tool_calls": []},
            {
                "provider": "fake",
                "resolved_model": "fake/model",
                "response_finish_reason": "length",
            },
        )


class _RetryThenStopLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return (
                {"content": "", "tool_calls": []},
                {"response_finish_reason": None},
            )
        return (
            {"content": "complete", "tool_calls": []},
            {"response_finish_reason": "stop"},
        )


class _ProviderError(Exception):
    def __init__(self, message, *, status_code=None, code=None):
        super().__init__(message)
        self.status_code = status_code
        if code is not None:
            self.code = code


class _RecordingEvents:
    def __init__(self):
        self.events = []

    def put(self, event):
        self.events.append(event)

    def put_nowait(self, event):
        self.events.append(event)


def _main_llm_state_events(events):
    return [event for event in events.events if event.get("type") == "main_llm_call_state"]


def test_call_llm_with_retry_records_last_error(tmp_path):
    usage = {}

    msg, cost = call_llm_with_retry(
        _FailingLLM(),
        [{"role": "user", "content": "hi"}],
        "openai::gpt-5.5",
        None,
        "medium",
        1,
        tmp_path,
        "task-1",
        1,
        None,
        usage,
        "task",
        False,
    )

    assert msg is None
    assert cost == 0.0
    assert "invalid_api_key" in usage["_last_llm_error"]
    assert usage["_last_llm_error_kind"] == "auth_error"
    assert usage["_last_llm_retry_same_request"] is False


def test_call_llm_with_retry_exposes_attempt_local_response_metadata(tmp_path):
    usage = {}
    response_meta = {"stale": True}

    msg, _cost = call_llm_with_retry(
        _LengthStoppedLLM(),
        [{"role": "user", "content": "hi"}],
        "fake/model",
        None,
        "medium",
        1,
        tmp_path,
        "task-response-meta",
        1,
        None,
        usage,
        "task",
        False,
        response_meta_out=response_meta,
    )

    assert msg == {"content": "partial response", "tool_calls": []}
    assert response_meta == {
        "finish_reason_present": True,
        "finish_reason": "length",
        "tool_call_count": 0,
    }


def test_response_metadata_tracks_the_returned_retry_attempt(tmp_path, monkeypatch):
    monkeypatch.setattr("ouroboros.loop_llm_call.time.sleep", lambda _seconds: None)
    response_meta = {}
    llm = _RetryThenStopLLM()

    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "fake/model", None,
        "medium", 2, tmp_path, "task-response-retry", 1, None, {},
        "task", False, response_meta_out=response_meta,
    )

    assert llm.calls == 2
    assert msg == {"content": "complete", "tool_calls": []}
    assert response_meta == {
        "finish_reason_present": True,
        "finish_reason": "stop",
        "tool_call_count": 0,
    }


def test_responses_status_reaches_the_projection_and_never_outlives_its_attempt(tmp_path, monkeypatch):
    """Replies from the real normalizer, not hand-built usage: a direct OpenAI Responses reply its provider left
    ``incomplete`` with no reason is no result and is retried. The caller's projection carries that attempt's
    terminal status until the next reply; the Chat Completions reply that answers leaves the exact Chat form."""
    from ouroboros.llm import LLMClient

    monkeypatch.setattr("ouroboros.loop_llm_call.time.sleep", lambda _seconds: None)
    target = {"provider": "openai", "resolved_model": "gpt-6.1-terra", "usage_model": "openai/gpt-6.1-terra",
              "base_url": "https://api.openai.com/v1", "default_headers": {}, "connection": "",
              "supports_openrouter_extensions": False, "supports_generation_cost": False}
    incomplete = {"id": "resp_1", "object": "response", "status": "incomplete", "incomplete_details": {},
                  "model": "gpt-6.1-terra", "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
                  "output": [{"id": "msg_1", "type": "message", "role": "assistant", "status": "incomplete",
                              "content": [{"type": "output_text", "text": "partial", "annotations": []}]}]}
    chat = {"id": "chatcmpl_1", "object": "chat.completion", "model": "gpt-6.1-terra",
            "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "complete"}, "finish_reason": "stop"}]}
    replies = [(incomplete, {**target, "api_surface": "responses"}), (chat, {**target, "api_surface": "chat_completions"})]
    response_meta, seen, client = {"stale": True}, [], LLMClient(api_key="k")

    class _ResponsesIncompleteThenChatLLM:
        def chat(self, **kwargs):
            seen.append(dict(response_meta))  # the caller's projection as this send begins
            body, reply_target = replies[len(seen) - 1]
            return client._normalize_remote_response(body, reply_target, skip_cost_fetch=True)

    msg, _cost = call_llm_with_retry(
        _ResponsesIncompleteThenChatLLM(), [{"role": "user", "content": "hi"}], "openai::gpt-6.1-terra", None,
        "medium", 2, tmp_path, "task-response-status", 1, None, {},
        "task", False, response_meta_out=response_meta,
    )

    assert msg["content"] == "complete"
    assert seen == [{}, {"finish_reason_present": True, "finish_reason": None, "tool_call_count": 0,
                         "response_status": "incomplete"}]
    assert response_meta == {"finish_reason_present": True, "finish_reason": "stop", "tool_call_count": 0}


class _OverflowStoppedLLM:
    """Non-empty output whose finish_reason reports a context-window overflow —
    the successful truncated-generation shape (acceptance row ERR-3)."""

    def __init__(self):
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        return (
            {"content": "partial but useful answer",
             "finish_reason": "model_context_window_exceeded"},
            {"provider": "openai", "resolved_model": "openai::gpt-5.5"},
        )


def test_non_empty_overflow_stopped_output_is_kept_without_retry(tmp_path):
    """ERR-3: a non-empty overflow-stopped response is retained as the delivery
    candidate — exactly one provider call, no semantic or transient-empty retry."""
    usage = {}
    llm = _OverflowStoppedLLM()
    msg, _cost = call_llm_with_retry(
        llm,
        [{"role": "user", "content": "hi"}],
        "openai::gpt-5.5", None, "medium", 3, tmp_path, "task-1", 1, None, usage, "task",
        False,
    )
    assert llm.calls == 1
    assert msg is not None
    assert msg["content"] == "partial but useful answer"
    assert "_last_llm_error" not in usage
    assert "_last_llm_error_kind" not in usage


class _RateLimitBodyLLM:
    """HTTP-200 response whose BODY carries a 429 (provider_error kind=rate_limit) with a
    present finish_reason — the canonical cloud.ru/OpenRouter rate-limit shape."""

    def chat(self, **kwargs):
        return (
            {"content": "", "finish_reason": "stop"},
            {"provider": "openai", "resolved_model": "openai::gpt-5.5",
             "provider_error": {"kind": "rate_limit", "code": 429}},
        )


def test_body_error_429_marks_rate_limit_kind_for_cooldown(tmp_path):
    from ouroboros.loop_llm_call import _COOLDOWN_ERROR_KINDS
    usage = {}
    msg, _cost = call_llm_with_retry(
        _RateLimitBodyLLM(),
        [{"role": "user", "content": "hi"}],
        "openai::gpt-5.5", None, "medium", 1, tmp_path, "task-1", 1, None, usage, "task",
        False,
        attempt_cap=1,
    )
    assert msg is None
    # The body-error 429 kind must be exposed for the F1 cooldown gate even though the
    # finish_reason is present (the generic event_type would be the non-cooling
    # "llm_empty_response"); preferring the body kind keeps a rate-limited model coolable.
    assert usage["_last_llm_error_kind"] == "rate_limit"
    assert usage["_last_llm_error_kind"] in _COOLDOWN_ERROR_KINDS


def test_call_llm_with_retry_clears_stale_last_error_on_success(tmp_path):
    usage = {
        "_last_llm_error": "old error",
        "_last_llm_error_kind": "auth_error",
    }

    msg, _cost = call_llm_with_retry(
        _SuccessfulLLM(),
        [{"role": "user", "content": "hi"}],
        "anthropic::claude-sonnet-4-6",
        None,
        "medium",
        1,
        tmp_path,
        "task-2",
        1,
        None,
        usage,
        "task",
        False,
    )

    assert msg == {"content": "ok"}
    assert "_last_llm_error" not in usage
    assert "_last_llm_error_kind" not in usage


def test_non_main_call_does_not_project_stale_main_fit_fields(tmp_path):
    import json

    usage = {
        "_context_profile": "owner_low",
        "_context_fit_mode": "low",
        "_context_target_miss": True,
    }
    msg, _cost = call_llm_with_retry(
        _SuccessfulLLM(), [{"role": "user", "content": "forced"}],
        "anthropic::claude-sonnet-4-6", None, "medium", 1, tmp_path,
        "task-forced", 1, None, usage, "task", False,
        physical_context=None,
    )
    assert msg == {"content": "ok"}
    event = next(row for row in map(json.loads, (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines())
                 if row["type"] == "llm_round")
    assert "context_profile" not in event
    assert "context_target_miss" not in event


class _EmptyBodyErrorLLM:
    def __init__(self, provider_error):
        self.provider_error = provider_error
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        return (
            {"content": "", "tool_calls": [], "finish_reason": "stop"},
            {"provider_error": self.provider_error},
        )


def test_empty_body_output_or_body_size_is_not_context_recovery(tmp_path):
    for provider_error in (
        {"kind": "provider_error", "code": 400,
         "message": "max_tokens 65536 exceeds maximum context length 32768"},
        {"kind": "provider_error", "code": 422, "message": "request body too large"},
    ):
        usage = {}
        llm = _EmptyBodyErrorLLM(provider_error)
        msg, _cost = call_llm_with_retry(
            llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5",
            None, "medium", 1, tmp_path, "task-body-size", 1, None, usage,
            "task", False, attempt_cap=1,
        )
        assert msg is None
        assert llm.calls == 1
        assert usage["_last_llm_error_kind"] == "request_too_large"


_EMPTY_RESPONSE_EVENT_TYPES = {
    "provider_body_error", "provider_incomplete_response", "llm_empty_response",
}


def _empty_response_event(drive_logs):
    import json

    return next(
        event
        for event in (
            json.loads(line)
            for line in (drive_logs / "events.jsonl").read_text().splitlines()
        )
        if event.get("type") in _EMPTY_RESPONSE_EVENT_TYPES
    )


def test_empty_response_event_attributes_the_upstream_provider(tmp_path):
    """Issue #468: the live case is an HTTP-200 body error, so the upstream label never
    reached ``llm_api_error`` — it belongs on the durable EMPTY-RESPONSE events, where
    the usage carrying it is already in hand. Without it a same-model provider incident
    names only the model and is unattributable after the fact."""

    class _AttributedBodyErrorLLM:
        calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            return (
                {"content": "", "tool_calls": [], "finish_reason": "stop"},
                {"response_provider": "DeepInfra",
                 "provider_error": {"kind": "rate_limit", "code": "429", "message": "rate"}},
            )

    usage = {}
    msg, _cost = call_llm_with_retry(
        _AttributedBodyErrorLLM(), [{"role": "user", "content": "hi"}],
        "deepseek/deepseek-v4-flash-0731", None, "medium", 1, tmp_path,
        "task-attribution", 1, None, usage, "task", False, attempt_cap=1,
    )

    assert msg is None
    event = _empty_response_event(tmp_path)
    assert event["response_provider"] == "DeepInfra"
    assert event["provider_error_kind"] == "rate_limit"
    assert event["model"] == "deepseek/deepseek-v4-flash-0731"


def test_empty_response_event_reports_absent_provider_attribution_as_null(tmp_path):
    """A missing upstream label is reported as an explicit null — never guessed from a
    neighbouring round's accumulated usage, and never silently dropped from the record."""
    usage = {}
    call_llm_with_retry(
        _EmptyBodyErrorLLM({"kind": "provider_error", "code": 400, "message": "nope"}),
        [{"role": "user", "content": "hi"}], "openai/gpt-5.5",
        None, "medium", 1, tmp_path, "task-no-attribution", 1, None, usage,
        "task", False, attempt_cap=1,
    )

    event = _empty_response_event(tmp_path)
    assert event["response_provider"] is None
    assert event["provider_error_kind"] == "provider_error"


def test_empty_structured_context_overflow_event_carries_fit_projection(tmp_path):
    usage = {
        "_context_profile": "owner_low",
        "_context_fit_mode": "low",
        "_context_target_miss": True,
        "_context_automatic_pass_used": True,
    }
    llm = _EmptyBodyErrorLLM({
        "kind": "provider_error",
        "code": "context_length_exceeded",
        "type": "invalid_request_error",
        "message": "input rejected",
    })
    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5",
        None, "medium", 1, tmp_path, "task-empty-overflow", 1, None, usage,
        "task", False, attempt_cap=1,
        physical_context=PhysicalAttemptContext(
            profile="owner_low",
            rendered_mode="low",
            measurement_basis="cold_estimate",
            route_fp="route",
            round_id="round-1",
            target_total_tokens=200_000,
            capacity_total_tokens=500_000,
            context_target_miss=True,
            automatic_pass_used=True,
        ),
    )
    assert msg is None and llm.calls == 1
    assert usage["_last_llm_error_kind"] == "context_overflow"
    event = next(row for row in map(json.loads, (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines())
                 if row["type"] == "remote_context_overflow")
    assert event["context_profile"] == "owner_low"
    assert event["context_fit_mode"] == "low"
    assert event["context_target_miss"] is True
    assert event["context_automatic_pass_used"] is True


def test_call_llm_with_retry_stops_non_retryable_same_request(tmp_path):
    usage = {}
    llm = _QuotaFailingLLM()

    msg, cost = call_llm_with_retry(
        llm,
        [{"role": "user", "content": "hi"}],
        "google/gemini-3.5-flash",
        None,
        "medium",
        3,
        tmp_path,
        "task-quota",
        1,
        None,
        usage,
        "task",
        False,
    )

    assert msg is None
    assert cost == 0.0
    assert llm.calls == 1
    assert usage["_last_llm_error_kind"] == "quota_exhausted"
    assert usage["_last_llm_retry_same_request"] is False


class _GlitchThenOkLLM:
    """finish_reason=null provider glitch for N calls, then a real response."""

    def __init__(self, glitches: int):
        self.glitches = glitches
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        if self.calls <= self.glitches:
            return {"content": "", "tool_calls": [], "finish_reason": None}, {}
        return {"content": "recovered"}, {"provider": "openrouter", "resolved_model": "openai/gpt-5.5"}


class _TransientFailingLLM:
    def __init__(self):
        self.calls = 0

    def chat(self, **kwargs):
        self.calls += 1
        raise _ProviderError("503 service unavailable, please retry", status_code=503)


def test_transient_finish_reason_null_recovers_on_same_model(tmp_path, monkeypatch):
    """finish_reason=null glitches retry the SAME model beyond the permanent
    3-attempt budget (terminal-bench death class) and recover without any
    cross-model fallback."""
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    usage = {}
    llm = _GlitchThenOkLLM(glitches=4)  # would die under the old max_retries=3

    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5", None,
        "medium", 3, tmp_path, "task-transient", 1, None, usage, "task", False,
    )

    assert msg == {"content": "recovered"}
    assert llm.calls == 5  # 4 glitches + 1 success, all same model
    assert "_last_llm_error" not in usage


def test_transient_retry_respects_remaining_deadline(tmp_path, monkeypatch):
    """Transient retries must not sleep past the task deadline."""
    import time as _time
    sleeps = []
    monkeypatch.setattr(_time, "sleep", lambda s: sleeps.append(s))
    usage = {}
    llm = _TransientFailingLLM()

    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5", None,
        "medium", 3, tmp_path, "task-deadline", 1, None, usage, "task", False,
        deadline_ts=_time.time() + 1.0,  # no room for any backoff sleep
    )

    assert msg is None
    assert llm.calls == 1  # stopped before burning the deadline on sleeps
    assert sleeps == []
    assert usage["_last_llm_error_kind"] == "provider_transient"


def test_finish_reason_null_deadline_stop_emits_durable_event(tmp_path, monkeypatch):
    """The finish_reason=null path must record llm_retry_deadline_exhausted
    when the deadline refuses the next backoff — same observability as the
    exception path."""
    import json as _json
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    usage = {}
    llm = _GlitchThenOkLLM(glitches=10)

    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5", None,
        "medium", 3, tmp_path, "task-null-deadline", 1, None, usage, "task", False,
        deadline_ts=_time.time() + 1.0,
    )

    assert msg is None
    assert llm.calls == 1
    events = [
        _json.loads(line)
        for line in (tmp_path / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    exhausted = [e for e in events if e.get("type") == "llm_retry_deadline_exhausted"]
    assert len(exhausted) == 1
    assert exhausted[0]["error_kind"] == "provider_incomplete_response"


def test_transient_retry_budget_env_override(tmp_path, monkeypatch):
    """OUROBOROS_TRANSIENT_RETRY_MAX tunes the transient budget but never
    drops below the caller's default budget."""
    from ouroboros.loop_llm_call import transient_retry_max

    monkeypatch.delenv("OUROBOROS_TRANSIENT_RETRY_MAX", raising=False)
    assert transient_retry_max(3) == 6  # default
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "8")
    assert transient_retry_max(3) == 8
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "1")
    assert transient_retry_max(3) == 3  # floored at caller default
    monkeypatch.setenv("OUROBOROS_TRANSIENT_RETRY_MAX", "junk")
    assert transient_retry_max(3) == 6


def test_transient_retry_max_propagates_from_settings():
    """A settings.json value must reach os.environ via apply_settings_to_env
    (the only hot-reload path) — otherwise the knob is silently inert.

    apply_settings_to_env pops every registered env key missing from the dict,
    so the WHOLE environ is snapshot-restored to avoid wiping provider
    credentials/model settings for later tests in this process.
    """
    import os

    from ouroboros.config import apply_settings_to_env
    from ouroboros.loop_llm_call import transient_retry_max

    snapshot = dict(os.environ)
    try:
        apply_settings_to_env({"OUROBOROS_TRANSIENT_RETRY_MAX": 9})
        assert transient_retry_max(3) == 9
    finally:
        os.environ.clear()
        os.environ.update(snapshot)


def test_permanent_classes_still_fail_fast(tmp_path, monkeypatch):
    """Permanent classes (auth) must not consume the transient budget."""
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    usage = {}

    class _CountingAuthLLM:
        calls = 0

        def chat(self, **kwargs):
            _CountingAuthLLM.calls += 1
            raise RuntimeError("AuthenticationError('401 invalid_api_key')")

    msg, _cost = call_llm_with_retry(
        _CountingAuthLLM(), [{"role": "user", "content": "hi"}], "openai/gpt-5.5",
        None, "medium", 3, tmp_path, "task-auth", 1, None, usage, "task", False,
    )

    assert msg is None
    assert _CountingAuthLLM.calls == 1
    assert usage["_last_llm_error_kind"] == "auth_error"


def test_classify_llm_exception_distinguishes_retryable_rate_limit():
    rate = classify_llm_exception(RuntimeError("429 rate limit exceeded"))
    quota = classify_llm_exception(RuntimeError("402 insufficient credits"))

    assert rate.kind == "provider_transient"
    assert rate.retry_same_request is True
    assert quota.kind == "quota_exhausted"
    assert quota.retry_same_request is False


@pytest.mark.parametrize(("status", "words", "kind"), [
    (503, "The billing service is temporarily unavailable, try again", "provider_transient"),
    (502, "Upstream answered: forbidden", "provider_transient"),
    (408, "Request timeout, quota exceeded for this moment", "provider_transient"),
    (402, "Payment Required", "quota_exhausted"),
    (None, "insufficient credits on this key", "quota_exhausted"),  # a gateway that sends only a phrase is still read
    (None, "Error 402: payment required", "quota_exhausted"),
])
def test_a_servers_own_failure_is_known_by_its_status_before_any_word(status, words, kind):
    error = _ProviderError(words, status_code=status) if status else RuntimeError(words)
    error.physical_attempt_capture = SimpleNamespace(  # as every send that raised leaves it
        state="unresolved", provider="openai-compatible", route_is_loopback=False)
    found = classify_llm_exception(error)
    assert (found.kind, found.retry_same_request) == (kind, kind == "provider_transient")


@pytest.mark.parametrize(("status", "body", "kind"), [
    (422, {"detail": [{"type": "extra_forbidden", "loc": ["body", "seed"], "msg": "Extra inputs are not permitted"}]},
     "bad_request"),
    (400, {"error": {"code": "invalid_function_parameters", "message": "Invalid schema for 'billing_meter_create'."}},
     "bad_request"),
    (404, {"error": {"code": "model_not_found", "message": "The model 'acme/billing-assistant-v2' does not exist."}},
     "provider_error"),
    # What does name the key or its money still does: the status, a whole code, a phrase.
    (403, {"error": {"message": "Forbidden"}}, "auth_error"),
    (403, {"error": {"message": "The model acme/billing-assistant-v2 needs access."}}, "auth_error"),
    (400, {"error": {"code": "unauthorized", "message": "The key was refused."}}, "auth_error"),
    (400, {"error": {"code": "billing_not_active", "message": "Your account is not active."}}, "quota_exhausted"),
    (400, {"error": {"code": "billing_hard_limit_reached", "message": "Billing hard limit has been reached."}},
     "quota_exhausted"),
    (400, {"error": {"type": "invalid_request_error", "message": "Your credit balance is too low to access the API."}},
     "quota_exhausted"),
])
def test_a_refused_field_or_an_unknown_name_is_no_refused_key(status, body, kind):
    """``extra_forbidden``, a tool's or a model's name with "billing" in it: the mind was told that the key or the money
    was refused and that asking again would not help, while the cause was a field of the request."""
    words = json.dumps(body)
    error = _ProviderError(words, status_code=status)
    error.body = body
    error.physical_attempt_capture = SimpleNamespace(state="unresolved", provider="openai-compatible", route_is_loopback=False,
                                                     provider_status_code=status)
    assert classify_llm_exception(error).kind == kind


@pytest.mark.parametrize(("vendor", "words", "kind"), [
    ("extra_forbidden", "Extra inputs are not permitted: reasoning_effort", "bad_request"),
    ("invalid_function_parameters", "Invalid schema for function 'billing_report'", "provider_error"),
    # The word itself, or a code of money, still says it.
    ("", "Unauthorized", "auth_error"),
    ("", "Your account is not active, please check your billing details.", "quota_exhausted"),
    ("billing_error", "Add money to go on.", "quota_exhausted"),
])
def test_the_engines_refusal_without_a_status_takes_a_name_for_a_name(vendor, words, kind):
    """A subscription's refusal that the engine could not name itself comes with no status at all."""
    from ouroboros.llm_claudexor import ClaudexorModelError

    error = ClaudexorModelError({"code": "provider_failed", "message": words, "retryable": False,
                                 "context": {"vendorCode": vendor}})
    error.provider_response_received = True
    assert classify_llm_exception(error).kind == kind


@pytest.mark.parametrize("failure", [402, 4031, 14005, 429, 4121, "a body cut off", "a proxy that refused the tunnel"])
def test_what_a_broken_connection_prints_is_no_answer_of_the_provider(failure):
    """The outcome stays unknown, so a possible bill stays open, whatever digits or words the printout carries."""
    import httpx
    import requests

    error = {"a body cut off": json.JSONDecodeError("Expecting value", "x" * 500, 401),  # line 1 column 402 (char 401)
             "a proxy that refused the tunnel": requests.exceptions.ProxyError("Tunnel connection failed: 403 Forbidden"),
             }.get(failure) or httpx.RemoteProtocolError(
                 f"peer closed connection without sending complete message body (received {failure} bytes, expected 90000)")
    error.physical_attempt_capture = SimpleNamespace(state="dispatched", provider="openrouter", route_is_loopback=False)
    assert classify_llm_exception(error).kind == "provider_outcome_unknown"


def test_openrouters_moderation_answer_is_a_content_refusal_by_its_field():
    def refused(metadata):
        body = {"error": {"code": 403, "message": "The input was flagged for violence", "metadata": metadata}}
        import httpx
        import openai

        return classify_llm_exception(openai.PermissionDeniedError("Error code: 403", body=body, response=httpx.Response(
            403, json=body, request=httpx.Request("POST", "https://openrouter.invalid/api/v1/chat/completions"))))

    assert refused({"reasons": ["violence"], "flagged_input": "a fictional duel", "provider_name": "Example"}).kind == "content_filter"
    assert refused({"error_type": "refusal"}).kind == "content_filter"
    assert refused({"provider_name": "Example"}).kind == "auth_error"


def test_openrouters_in_flight_budget_answer_is_a_pause_and_every_other_402_stays_a_refusal():
    """OpenRouter answers 402 both when a key cannot pay and when its money is only held by requests still in flight
    ("Retry after your in-flight requests settle"). Its documentation tells the two apart by
    ``error.metadata.limit_source``. The in-flight budget is transient: the same model is retried like a rate limit,
    so the work keeps its route and its cached start. Credits and a key's own limit stay an exhausted quota."""
    def refused(limit_source, reason="", unwrapped=True):
        error = _ProviderError("Error code: 402", status_code=402, code="402")
        inner = {"code": 402, "message": "This request would exceed your available credits given your current "
                 "in-flight requests.", "metadata": {"reason": reason, "limit_source": limit_source}}
        error.body = inner if unwrapped else {"error": inner}  # the OpenAI SDK hands the error object itself as the body
        return classify_llm_exception(error)

    for unwrapped in (True, False):
        pause = refused("openrouter_in_flight_budget", "in_flight_budget_exhausted", unwrapped)
        assert (pause.kind, pause.retry_same_request, pause.status_code) == ("provider_transient", True, 402)
        assert pause.provider_code == "openrouter_in_flight_budget"
        for limit_source, reason in (("openrouter_credits", "weight_exceeds_budget"), ("openrouter_key_limit", ""), ("", "")):
            quota = refused(limit_source, reason, unwrapped)
            assert (quota.kind, quota.retry_same_request, quota.provider_code) == ("quota_exhausted", False, "402")


def test_classify_llm_exception_uses_provider_code_before_429_status():
    quota = classify_llm_exception(
        _ProviderError("rate limit transport status", status_code=429, code="insufficient_quota")
    )

    assert quota.kind == "quota_exhausted"
    assert quota.retry_same_request is False
    assert quota.status_code == 429
    assert quota.provider_code == "insufficient_quota"


def test_numeric_400_defers_to_size_and_context_semantics():
    ordinary = classify_llm_exception(
        _ProviderError("400 bad request", status_code=400, code="400")
    )
    output_size = classify_llm_exception(_ProviderError(
        "max_tokens 65536 exceeds maximum context length 32768",
        status_code=400,
        code="400",
    ))
    context = classify_llm_exception(_ProviderError(
        "Prompt is too long for this model context window",
        status_code=400,
        code="400",
    ))

    assert ordinary.kind == "bad_request"
    assert output_size.kind == "request_too_large"
    assert context.kind == "context_overflow"


def test_meaningful_named_provider_code_keeps_precedence_over_error_text():
    quota = classify_llm_exception(_ProviderError(
        "Prompt is too long for this model context window",
        status_code=400,
        code="insufficient_quota",
    ))

    assert quota.kind == "quota_exhausted"
    assert quota.provider_code == "insufficient_quota"


def test_numeric_auth_and_quota_codes_keep_precedence_over_error_text():
    for code, expected in (
        ("401", "auth_error"),
        ("402", "quota_exhausted"),
        ("403", "auth_error"),
    ):
        classified = classify_llm_exception(_ProviderError(
            "Prompt is too long for this model context window",
            status_code=int(code),
            code=code,
        ))

        assert classified.kind == expected
        assert classified.provider_code == code


def test_later_meaningful_provider_type_wins_over_generic_numeric_code():
    for provider_type, expected in (
        ("insufficient_quota", "quota_exhausted"),
        ("unauthorized", "auth_error"),
    ):
        error = _ProviderError(
            "Prompt is too long for this model context window",
            status_code=400,
            code="400",
        )
        error.type = provider_type

        classified = classify_llm_exception(error)

        assert classified.kind == expected
        assert classified.provider_code == provider_type


def test_generic_bad_request_wrappers_do_not_hide_400_size_or_context_semantics():
    for provider_type in ("BadRequestError", "invalid_request_error"):
        for message, expected in (
            ("Prompt is too long for this model context window", "context_overflow"),
            ("request body too large", "request_too_large"),
        ):
            error = _ProviderError(message, status_code=400, code="400")
            error.type = provider_type

            classified = classify_llm_exception(error)

            assert classified.kind == expected
            assert classified.provider_code == "400"


def test_structured_context_code_stays_ahead_of_later_named_type():
    error = _ProviderError(
        "quota-looking transport detail",
        status_code=400,
        code="context_length_exceeded",
    )
    error.type = "insufficient_quota"

    classified = classify_llm_exception(error)

    assert classified.kind == "context_overflow"
    assert classified.provider_code == "context_length_exceeded"


def test_specific_named_bad_request_code_keeps_typed_precedence():
    error = _ProviderError(
        "Prompt is too long for this model context window",
        status_code=400,
        code="400",
    )
    error.type = "unsupported_parameter"

    classified = classify_llm_exception(error)

    assert classified.kind == "bad_request"
    assert classified.provider_code == "unsupported_parameter"


def test_non_http_numeric_provider_codes_do_not_inherit_the_400_marker():
    for code in ("4001", "1400"):
        context = classify_llm_exception(_ProviderError(
            "Prompt is too long for this model context window",
            status_code=400,
            code=code,
        ))
        ordinary = classify_llm_exception(_ProviderError(
            "ordinary bad request",
            status_code=400,
            code=code,
        ))

        assert context.kind == "context_overflow"
        assert context.retry_same_request is False
        assert context.provider_code == code
        assert ordinary.kind == "bad_request"
        assert ordinary.retry_same_request is False
        assert ordinary.provider_code == code


def test_classify_llm_exception_keeps_429_token_rate_retryable():
    rate = classify_llm_exception(
        _ProviderError("429 too many tokens per minute", status_code=429)
    )

    assert rate.kind == "provider_transient"
    assert rate.retry_same_request is True


def test_classify_llm_exception_keeps_text_only_token_rate_retryable():
    rate = classify_llm_exception(RuntimeError("Rate limit reached: too many tokens per minute"))
    plain_429 = classify_llm_exception(RuntimeError("429 too many tokens per minute"))

    assert rate.kind == "provider_transient"
    assert rate.retry_same_request is True
    assert plain_429.kind == "provider_transient"
    assert plain_429.retry_same_request is True


# Provider answers saved from live refusals (ids dropped), as the SDK hands them over: ``body`` is the error object.
_ALIBABA_RAW = ('data: {"error":{"code":"invalid_parameter_error","param":null,"message":"Range of input length should be '
                '[1, 983616]","type":"invalid_request_error"},"id":"chatcmpl-x"}\n\n')
_ALIBABA = {"code": 400, "message": "Provider returned error", "metadata": {
    "is_byok": False, "provider_name": "Alibaba", "raw": _ALIBABA_RAW,
    "previous_errors": [{"code": 400, "message": "Provider returned error", "provider_name": "Alibaba", "raw": _ALIBABA_RAW}]}}
_MANCER = {"message": "Provider returned error", "code": 400, "metadata": {"provider_name": "Mancer 2", "raw": (
    '{"error":{"data":"Input too long: 4026617 input tokens, limit is 1048576 for this model",'
    '"message":"Bad Parameters. \\n(No credits charged.)","type":"BAD_PARAMETERS"}}\n')}}
_CLOUDFLARE = {"message": "Provider returned error", "code": 400, "metadata": {"provider_name": "Cloudflare", "raw": (
    '{"errors":[{"message":"AiError: AiError: {\\"error\\":{\\"message\\":\\"This model\'s maximum context length is '
    '1048576 tokens. However, you requested 1 output tokens and your prompt contains at least 1048576 input tokens.\\",'
    '\\"type\\":\\"BadRequestError\\",\\"param\\":\\"input_tokens\\",\\"code\\":400}} (2e769af7-a677)","code":8007}],'
    '"success":false,"result":{},"messages":[]}')}}
_VENICE_TYPED = {"message": "Provider returned error", "code": 400, "metadata": {
    "provider_name": "Venice", "provider_error_code": "context_length_exceeded",
    "raw": '{"error":{"message":"Input too long: 3840008 input tokens, limit is 1048576 for this model","type":"invalid_request_error"}}'}}
_MORPH = {"message": "Provider returned error", "code": 413, "metadata": {
    "provider_name": "Morph", "raw": '{"error":{"message":"Payload Too Large","type":"invalid_request_error"}}'}}
_SIGNATURE = {"code": 400, "message": "Provider returned error", "metadata": {
    "provider_name": "Amazon Bedrock", "raw": '{"message":"Invalid `signature` in `thinking` block"}',
    "previous_errors": [{"code": 400, "message": "Provider returned error", "provider_name": "Anthropic",
                         "raw": '{"type":"error","error":{"type":"invalid_request_error","message":"prompt is too long: 1018535 tokens > 1000000 maximum"}}'}]}}
_OPENAI_200 = {"message": "Your input exceeds the context window of this model. Please adjust your input and try again.",
               "code": 400, "metadata": {"error_type": "invalid_request", "provider_code": "context_length_exceeded"}}
_MAKORA_200 = {"message": "Upstream error from Makora: Invalid request", "code": 400, "metadata": {"error_type": "invalid_request"}}
_RIVER_200 = {"message": "Upstream error from River: The request exceeds the model's context limit. Reduce the input or "
                         "requested output length.", "code": 502, "metadata": {"error_type": "provider_unavailable"}}


def _refused(status, body):
    error = _ProviderError(f"Error code: {status} - {body!r}", status_code=status)
    error.body = body
    return error


def test_one_reader_gives_each_party_of_an_answer_its_own_sentence_and_codes():
    """A gateway's wrapper, the upstream's own error inside ``metadata.raw`` (JSON in a string, an SSE ``data:`` line)
    and earlier upstream attempts are parties of one answer. A sentence is any string with a space under any key;
    an id or a name is none. A list is history only where its document also states a sentence outside lists."""
    from ouroboros._usage_response import provider_answer

    alibaba = provider_answer(_refused(400, _ALIBABA))
    assert alibaba.innermost() == ("Alibaba", "Range of input length should be [1, 983616]")
    assert alibaba.said[0] == ("", "Provider returned error", False)
    assert [row for row in alibaba.said if row[2]] == [("Alibaba", "Provider returned error", True),
                                                       ("Alibaba", "Range of input length should be [1, 983616]", True)]
    assert "invalid_parameter_error" in alibaba.own_codes() and "chatcmpl-x" not in str(alibaba)
    mancer = provider_answer(_refused(400, _MANCER))  # the real sentence sits under ``data``, beside a generic message
    assert ("Mancer 2", "Input too long: 4026617 input tokens, limit is 1048576 for this model", False) in mancer.said
    assert not any("Mancer 2" == text for _speaker, text, _history in mancer.said), "a speaker's name is no sentence"
    cloudflare = provider_answer(_refused(400, _CLOUDFLARE))  # ``errors[]`` inside ``raw`` is the answer itself
    assert not any(history for _speaker, _text, history in cloudflare.said)
    assert [text for speaker, text, _history in cloudflare.said if speaker == "Cloudflare"] == [
        "AiError: AiError: (2e769af7-a677)",
        "This model's maximum context length is 1048576 tokens. However, you requested 1 output tokens and your prompt "
        "contains at least 1048576 input tokens."]
    assert "8007" in cloudflare.own_codes() and "input_tokens" not in cloudflare.own_codes(), "``param`` is no code"
    whole = provider_answer({"id": "gen-1", "user_id": "user 1", "error": _OPENAI_200})  # an HTTP 200 body: its status
    assert whole.status == 400 and whole.innermost() == ("", _OPENAI_200["message"]) and "user 1" not in str(whole.said)
    assert "context_length_exceeded" in whole.own_codes()
    # A typed size code quotes its party's sentence that states the size, not an empty wrapper line before it.
    from ouroboros.context_budget import size_refusal

    wrapped = provider_answer({"error": {"code": "context_length_exceeded", "message": "Failed to create completion. Text: ''",
                                         "detail": "The input (4026551 tokens) is longer than the model's context length (1048576 tokens)."}})
    assert size_refusal(wrapped, 400)[3].startswith("The input (4026551 tokens)")
    raised = classify_llm_exception(_refused(400, {"code": "context_length_exceeded", "message": "Failed to create completion. Text: ''",
                                                   "detail": "The input (4026551 tokens) is longer than the model's context length (1048576 tokens)."}))
    assert raised.kind == "context_overflow" and raised.said[1].startswith("The input (4026551 tokens)")  # the raised path quotes it too
    bare = provider_answer({"error": {"code": "context_length_exceeded", "message": "Failed to create completion. Text: ''"}})
    assert size_refusal(bare, 400)[3] == "Failed to create completion. Text: ''"


def test_only_structured_validator_input_is_omitted_from_testimony():
    from ouroboros._usage_response import provider_answer

    text = "max_tokens must not exceed 64."
    item = {"type": "string_type", "loc": ["body", "messages", 3, "content"], "input": text}
    for value, include, echo in ((item, False, True), (item, True, False), ({"input": text}, False, False)):
        answer = provider_answer({"detail": [value]}, include_request_echoes=include)
        assert answer.validator_echo is echo and answer.walk_complete
        assert answer.said == (() if echo else (("", text, False),))


@pytest.mark.parametrize(("status", "body", "kind", "basis", "speaker"), [
    (400, _VENICE_TYPED, "context_overflow", "typed", "Venice"),      # a typed size code one layer down
    (400, _SIGNATURE, "context_overflow", "frozen", "Anthropic"),     # only an earlier upstream attempt said size
    (413, _MORPH, "context_overflow", "status_413", "Morph"),         # the one status that means too large
    (413, {**_MORPH, "metadata": {**_MORPH["metadata"], "provider_error_code": "rate_limit_exceeded"}},
     "provider_transient", "", ""),                                   # a typed cause of another kind keeps its kind
    (400, {**_SIGNATURE, "type": "insufficient_quota"}, "quota_exhausted", "", ""),
    (429, {**_VENICE_TYPED, "code": 429}, "provider_transient", "", ""),  # every other status is its own family,
    (502, {**_VENICE_TYPED, "code": 502}, "provider_transient", "", ""),  # whatever the answer's words or codes say
    (404, {"code": 404, "message": "This endpoint's maximum context length is 1000000 tokens."}, "provider_error", "", ""),
    (402, {"code": 402, "message": "Prompt tokens limit exceeded: 681176 > 402105. This endpoint's maximum context "
                                   "length is 1000000 tokens."}, "quota_exhausted", "", ""),
    (400, {"code": 400, "message": "Provider returned error", "metadata": {"raw": '{"message":"Invalid request"}',
           "previous_errors": [{"code": 429, "message": "Rate limit exceeded: too many tokens per minute"},
                               {"code": 402, "message": "Insufficient credits"}]}}, "bad_request", "", ""),
    (400, {"code": 400, "message": "Rate limit exceeded, please retry later"}, "bad_request", "", ""),  # words re-type no known status
    (400, {"code": 400, "message": "Input length 4026546 exceeds the maximum allowed input length of 1048544 tokens."},
     "bad_request", "", ""),                                          # digits inside a count restate no status
])
def test_the_final_status_sets_the_family_and_size_is_read_from_every_layer_of_a_client_refusal(status, body, kind, basis, speaker):
    """Only a client refusal (400, 413, 422) is read for size, from any layer of the same attempt: a typed size code,
    the frozen wording, or HTTP 413 alone. A typed cause of another kind on the current path keeps its kind, another
    status is its own family, and an earlier upstream attempt never re-types the final answer."""
    classified = classify_llm_exception(_refused(status, body))
    assert (classified.kind, classified.basis, classified.said[0]) == (kind, basis, speaker)
    assert classified.status_code == status and classified.retry_same_request is (kind == "provider_transient")


def test_an_http_200_error_body_is_a_refusal_under_the_status_its_code_names(tmp_path, monkeypatch):
    """OpenRouter passes an upstream refusal through an HTTP 200 body. Its integer ``error.code`` is the status, and
    size is read on the whole object before the transient heuristic: OpenAI's typed size refusal says "try again"
    and is no outage, an untyped «Invalid request» stays a rejected request, and a body 502 with size words is
    retried as the outage its status names, its sentence kept."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import body_error_facts, is_size_refusal

    def filed(error):
        facts = body_error_facts(error, LLMClient._is_transient_body_error(error))
        usage, llm = {}, _EmptyBodyErrorLLM(facts)
        call_llm_with_retry(llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5", None, "medium", 1, tmp_path,
                            "task-body-status", 1, None, usage, "task", False, attempt_cap=1)
        return facts, usage

    assert LLMClient._is_transient_body_error(_OPENAI_200), "its words alone read as transient"
    client = LLMClient()
    monkeypatch.setattr(client, "_reroute_same_model_kwargs", lambda *_a, **_kw: {"rerouted": True})
    rerouted = [client._reroute_kwargs_for_body_error(SimpleNamespace(model_dump=lambda error=error: {"error": error}), {}, {})
                for error in (_OPENAI_200, _MAKORA_200, _RIVER_200)]
    assert rerouted == [None, None, {"rerouted": True}]  # only the outage is asked again before Main reads the answer
    facts, usage = filed(_OPENAI_200)
    assert is_size_refusal(_OPENAI_200) and facts["kind"] == "provider_error" and facts["answer"]["basis"] == "typed"
    assert usage["_last_llm_error_kind"] == "context_overflow" and usage["_last_llm_provider_answer"]["basis"] == "typed"
    quota = {"code": 400, "type": "insufficient_quota", "message": "Account quota exceeded. Maximum context length is 128000 tokens."}
    facts, usage = filed(quota)  # a typed cause of another kind keeps its kind on the body path too: no size recovery, no ceiling
    assert usage["_last_llm_error_kind"] != "context_overflow"
    facts, usage = filed({**quota, "type": "invalid_request_error"})
    assert usage["_last_llm_error_kind"] == "context_overflow"
    nested = {"code": 400, "message": "Provider returned error", "metadata": {
        "raw": '{"error":{"code":"context_length_exceeded","message":"Input range exceeded"}}'}}
    facts, usage = filed(nested)  # the code sits only inside the upstream body: the body's own recognition is read once
    assert facts["answer"]["basis"] == "typed" and usage["_last_llm_error_kind"] == "context_overflow"
    facts, usage = filed(_MAKORA_200)
    assert not is_size_refusal(_MAKORA_200) and facts["kind"] == "provider_error" and facts["answer"]["untyped"] is True
    assert usage["_last_llm_error_kind"] == "provider_body_error"
    facts, usage = filed(_RIVER_200)
    assert not is_size_refusal(_RIVER_200) and facts["kind"] == "provider_transient" and "untyped" not in facts["answer"]
    assert usage["_last_llm_error_kind"] != "context_overflow"
    assert usage["_last_llm_provider_message"] == _RIVER_200["message"]


@pytest.mark.parametrize("code,message,transient", [
    pytest.param(400, "'msg': 'Value error, tool output rejected', ", False, id="echo-only"),
    pytest.param(400, "", False, id="no-validator-message"),
    pytest.param(400, "'msg': 'Upstream timed out', ", True, id="validator-message"),
    pytest.param(429, "'msg': 'Value error, tool output rejected', ", True, id="numeric-status"),
])
def test_transient_body_error_uses_the_validator_message_not_its_input(monkeypatch, code, message, transient):
    from ouroboros.llm import LLMClient
    from ouroboros.llm_attempt import body_error_facts

    error = {"code": code, "message": "[{'type': 'value_error', 'loc': ('body', 'messages', 3, 'content'), "
             + message + "'input': 'Fixture text mentions timeout, try again.'}]"}
    body = {"error": error}
    client = LLMClient()
    monkeypatch.setattr(client, "_reroute_same_model_kwargs", lambda *_a, **_kw: {"rerouted": True})
    assert bool(client._reroute_kwargs_for_body_error(SimpleNamespace(model_dump=lambda: body), {}, {})) is transient
    kind = "rate_limit" if code == 429 else "provider_transient" if transient else "provider_error"
    assert body_error_facts(error, client._is_transient_body_error(error), body=body)["kind"] == kind


def test_the_owner_line_quotes_the_sentence_that_carried_the_cause_with_its_speaker():
    """The stamp keeps the upstream's own sentence, not its gateway's wrapper, and names who said it; an answer
    that names no upstream is the provider's. An engine-typed refusal speaks through its typed fields only."""
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.loop_transport import fallback_reason_text, stamp_owner_provider_message

    def row(error):
        usage = {"_last_llm_error_kind": "bad_request", "_last_llm_failure": {"model": "qwen/qwen3.8-max-0902"}}
        stamp_owner_provider_message(usage, error, classify_llm_exception(error))
        return usage, fallback_reason_text(usage, "qwen/qwen3.8-max-0902")

    usage, text = row(_refused(400, _ALIBABA))
    assert text == (' after a rejected request on qwen/qwen3.8-max-0902. Alibaba said: "Range of input length should be '
                    '[1, 983616]"')
    assert usage["_last_llm_provider_answer"]["untyped"] is True and "basis" not in usage["_last_llm_provider_answer"]
    assert usage["_last_llm_provider_answer"]["codes"] == [
        ["", "400"], ["Alibaba", "invalid_parameter_error"], ["Alibaba", "invalid_request_error"]]
    assert usage["_last_llm_provider_answer"]["said"][:2] == [
        ["", "Provider returned error", False], ["Alibaba", "Range of input length should be [1, 983616]", False]]
    _usage, text = row(_refused(400, {"code": 400, "message": "Unsupported value: temperature"}))
    assert text.endswith('The provider said: "Unsupported value: temperature"')
    usage, text = row(ClaudexorModelError({"code": "invalid_request", "message": "Codex model request was refused (HTTP 400).",
        "context": {"httpStatus": 400, "vendorCode": "invalid_value", "parameter": "input", "providerMessage": "private-body"}}))
    assert "said" not in text and "_last_llm_provider_message" not in usage
    assert "said" not in usage["_last_llm_provider_answer"], "no sentence is invented for an engine's refusal"
    assert usage["_last_llm_provider_fields"] == {"code": "invalid_value", "parameter": "input"}


def test_dispatched_unknown_outcome_is_not_retried(tmp_path):
    """A dispatched request with no terminal provider outcome whose failure is
    NOT a typed transport death (here: a bare timeout — "we gave up", the
    provider may still be working) is never resent, even by the primary
    dispatch that carries the bounded transport-death budget."""
    usage = {}

    class _AmbiguousLLM:
        calls = 0

        def chat(self, **_kwargs):
            self.calls += 1
            exc = TimeoutError("socket ended without a terminal response")
            exc.physical_attempt_capture = SimpleNamespace(
                state="unresolved", provider_status_code=None,
                provider_code="", provider_error_type="TimeoutError",
            )
            raise exc

    llm = _AmbiguousLLM()
    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5",
        None, "medium", 3, tmp_path, "task-unknown", 1, None, usage,
        "task", False,
    )

    assert msg is None
    assert llm.calls == 1
    assert usage["_last_llm_error_kind"] == "provider_outcome_unknown"
    assert usage["_last_llm_retry_same_request"] is False


def test_explicit_terminal_5xx_remains_retryable():
    """The status decides before the words: "prefill" beside a 5xx is no refusal of the request."""
    for status in (500, 502, 503, 504, 599):
        exc = _ProviderError("not enough memory for prefill", status_code=status)
        exc.physical_attempt_capture = SimpleNamespace(
            state="unresolved", provider_status_code=status,
            provider_code="", provider_error_type="APIStatusError",
        )
        result = classify_llm_exception(exc)
        assert result.kind == "provider_transient"
        assert result.retry_same_request is True


def test_provider_failure_hint_empty_without_error():
    assert _provider_failure_hint({}) == ""


@pytest.mark.parametrize(("vendor", "parameter", "kind", "code"), [
    ("string_above_max_length", "instructions", "context_overflow", "provider_failed"),  # a smaller input cures it
    # The disclosed residual (CONSENSUS 1.4): no `parameter` check, so the code on a non-input field reads alike.
    ("string_above_max_length", "max_tokens", "context_overflow", "invalid_request"),
    ("context_length_exceeded", "input", "context_overflow", "provider_failed"),
])
def test_claudexor_display_reaches_error_and_terminal_without_retry(tmp_path, monkeypatch, code, vendor, parameter, kind):
    import json
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.loop_transport import provider_recovery_hint

    error = ClaudexorModelError({"code": code, "message": "Codex model request was refused (HTTP 400).",
        "context": {"httpStatus": 400, "vendorCode": vendor, "parameter": parameter, "providerMessage": "private-body"}})
    baseline = classify_llm_exception(error)
    events, usage = _RecordingEvents(), {"_context_fit_mode": "max"}

    class Refused:
        calls = 0

        def chat(self, **kwargs):
            self.calls += 1
            raise error

    llm = Refused()
    monkeypatch.setattr("ouroboros.loop_llm_call.time.sleep", lambda _s: pytest.fail("Field refusal cannot retry"))
    msg, _cost = call_llm_with_retry(llm, [{"role": "user", "content": "hi"}], "claudexor::fixture=exact-model",
        None, "high", 3, tmp_path, "task-refusal", 1, events, usage, "task", False)
    assert msg is None and llm.calls == 1
    assert usage["_context_fit_mode"] == "max" and usage["_last_llm_error_kind"] == baseline.kind == kind
    assert usage["_last_llm_retry_same_request"] is baseline.retry_same_request is False
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    event, = [row for row in rows if row["type"] == "llm_api_error"]
    assert [row["data"] for row in events.events if row.get("data", {}).get("type") == "llm_api_error"] == [event]
    assert event["error"] == error.display_message and event["status_code"] == baseline.status_code
    assert event["provider_code"] == baseline.provider_code and event["provider_message"] == error.problem["message"]
    assert "private-body" not in event["error"]
    assert ("remote_context_overflow" in [row["type"] for row in rows]) is (kind == "context_overflow")
    hint = _provider_failure_hint(usage)
    assert f'The provider reported error code "{vendor}" and parameter "{parameter}"' in hint
    assert "The provider said" not in hint and "provider_error_type=" not in hint and "private-body" not in hint
    assert event["provider_error_type"] == vendor and event["error"].startswith(f"provider_error_type={vendor}")
    assert provider_recovery_hint(usage) == provider_recovery_hint({**usage, "_last_llm_error": repr(error)})


def test_a_model_error_outlives_its_tasks_drive_in_the_canonical_log_once(tmp_path, monkeypatch):
    """REPLICA_RULE: a task with its own drive writes llm_api_error there and, durable only, to the installation's
    log, so the cause of a charge outlives the drive; a task on the canonical drive writes one row, and each
    error reaches the live stream once."""
    import json
    from ouroboros.llm_claudexor import ClaudexorModelError
    from ouroboros.utils import set_log_sink

    frames = []
    set_log_sink(frames.append)  # the autouse fixture removes it after the test
    monkeypatch.setattr("ouroboros.loop_llm_call.time.sleep", lambda _s: pytest.fail("Field refusal cannot retry"))
    child = tmp_path / "state" / "headless_tasks" / "child1" / "data" / "logs"
    for drive_logs, task_id in ((child, "child1"), (tmp_path / "logs", "main1")):
        drive_logs.mkdir(parents=True, exist_ok=True)
        error = ClaudexorModelError({"code": "invalid_request", "message": "Refused (HTTP 400).",
                                     "context": {"httpStatus": 400, "vendorCode": "string_above_max_length"}})

        class Refused:
            def chat(self, **kwargs):
                raise error

        call_llm_with_retry(Refused(), [{"role": "user", "content": "hi"}], "claudexor::fixture=exact-model",
                            None, "high", 3, drive_logs, task_id, 1, _RecordingEvents(), {}, "task", False)

    def errors(logs):
        return [row for row in map(json.loads, (logs / "events.jsonl").read_text().splitlines())
                if row["type"] == "llm_api_error"]

    replica, own = errors(tmp_path / "logs")
    assert errors(child) == [replica] and replica["task_id"] == "child1" and own["task_id"] == "main1"
    assert [frame["task_id"] for frame in frames if frame.get("type") == "llm_api_error"] == ["child1", "main1"]


def test_call_llm_with_retry_accumulates_live_catalog_estimated_cost(tmp_path):
    import queue

    class _EstimatedCostLLM:
        def chat(self, **kwargs):
            return (
                {"content": "ok"},
                {
                    "provider": "openrouter",
                    "resolved_model": "openai/gpt-new",
                    "prompt_tokens": 1000,
                    "completion_tokens": 100,
                    "cached_tokens": 0,
                    "cache_write_tokens": 0,
                },
            )

    usage = {}
    event_queue = queue.Queue()
    with patch("ouroboros.pricing.estimate_cost_optional", return_value=0.123456):
        _msg, _cost = call_llm_with_retry(
            _EstimatedCostLLM(),
            [{"role": "user", "content": "hi"}],
            "openai/gpt-new",
            None,
            "medium",
            1,
            tmp_path,
            "task-3",
            1,
            event_queue,
            usage,
            "task",
            False,
        )

    assert usage["cost"] == 0.123456
    events = [event_queue.get_nowait() for _ in range(event_queue.qsize())]
    usage_event = next(evt for evt in events if evt.get("type") == "llm_usage")
    assert usage_event["cost_estimated"] is True


@pytest.mark.parametrize(
    ("outcome", "terminal_phase"),
    [
        ("success", "finished"),
        ("empty", "failed"),
        ("exception", "failed"),
    ],
)
def test_main_llm_call_state_covers_every_terminal_path(
    outcome, terminal_phase, tmp_path,
):
    events = _RecordingEvents()

    class _OutcomeLLM:
        def chat(self, **_kwargs):
            started = _main_llm_state_events(events)
            assert len(started) == 1
            assert started[0]["phase"] == "started"
            assert started[0]["task_attempt"] == 4
            if outcome == "usage_error":
                raise UsageAccountingError("ledger unavailable")
            if outcome == "exception":
                raise RuntimeError("400 bad request")
            if outcome == "empty":
                return {"content": ""}, {}
            return {"content": "ok"}, {}

    kwargs = dict(
        llm=_OutcomeLLM(),
        messages=[{"role": "user", "content": "hi"}],
        model="openai/gpt-5.5",
        tools=None,
        effort="medium",
        max_retries=1,
        drive_logs=tmp_path,
        task_id="task-lease",
        round_idx=3,
        event_queue=events,
        accumulated_usage={},
        task_type="task",
        task_attempt=4,
        attempt_cap=1,
    )
    if outcome == "usage_error":
        with pytest.raises(UsageAccountingError, match="ledger unavailable"):
            call_llm_with_retry(**kwargs)
    else:
        call_llm_with_retry(**kwargs)

    state_events = _main_llm_state_events(events)
    assert [event["phase"] for event in state_events] == ["started", terminal_phase]
    identity = {
        key: state_events[0][key]
        for key in (
            "task_id", "task_attempt", "llm_call_id", "execution_id",
            "round_id", "call_attempt",
        )
    }
    assert identity["task_id"] == "task-lease"
    assert identity["task_attempt"] == 4
    assert identity["call_attempt"] == 1
    assert all(state_events[1].get(key) == value for key, value in identity.items())


def test_main_llm_retry_closes_old_lease_before_starting_the_next(
    monkeypatch, tmp_path,
):
    from ouroboros import loop_llm_call as call_module

    events = _RecordingEvents()

    class _RetryLLM:
        calls = 0

        def chat(self, **_kwargs):
            self.calls += 1
            if self.calls == 1:
                return {"content": ""}, {}
            return {"content": "ok"}, {}

    def _no_sleep(_seconds, _deadline):
        assert [event["phase"] for event in _main_llm_state_events(events)] == [
            "started", "failed",
        ]
        return True

    monkeypatch.setattr(call_module, "_sleep_within_deadline", _no_sleep)
    call_llm_with_retry(
        _RetryLLM(),
        [{"role": "user", "content": "hi"}],
        "openai/gpt-5.5",
        None,
        "medium",
        2,
        tmp_path,
        "task-retry-lease",
        1,
        events,
        {},
        "task",
        task_attempt=2,
    )

    state_events = _main_llm_state_events(events)
    assert [event["phase"] for event in state_events] == [
        "started", "failed", "started", "finished",
    ]
    assert [event["call_attempt"] for event in state_events] == [1, 1, 2, 2]
    assert state_events[0]["llm_call_id"] == state_events[1]["llm_call_id"]
    assert state_events[2]["llm_call_id"] == state_events[3]["llm_call_id"]
    assert state_events[0]["llm_call_id"] != state_events[2]["llm_call_id"]


def test_main_llm_call_state_reads_the_loop_attempt_carrier(tmp_path):
    events = _RecordingEvents()
    call_llm_with_retry(
        _SuccessfulLLM(),
        [{"role": "user", "content": "hi"}],
        "openai/gpt-5.5",
        None,
        "medium",
        1,
        tmp_path,
        "task-loop-carrier",
        1,
        events,
        {"_task_attempt": 7},
        "task",
    )
    state_events = _main_llm_state_events(events)
    assert [event["task_attempt"] for event in state_events] == [7, 7]
# ---------------------------------------------------------------------------
# OB-10 — provider-reported cost validation (`_normalize_usage_cost`)
# ---------------------------------------------------------------------------


class _ReportedCostLLM:
    """One successful round carrying whatever ``usage["cost"]`` the test supplies.

    ``sent_usage`` retains the exact per-call dict the loop normalizes IN PLACE, so
    a test can assert what was recorded for that round rather than only what the
    accumulator folded afterwards.
    """

    def __init__(self, cost=None, *, include_cost: bool = True, cost_final=None):
        self.cost = cost
        self.include_cost = include_cost
        self.cost_final = cost_final
        self.sent_usage = None

    def chat(self, **kwargs):
        usage = {
            "provider": "openrouter",
            "resolved_model": "openai/gpt-5.5",
            "prompt_tokens": 1000,
            "completion_tokens": 100,
        }
        if self.include_cost:
            usage["cost"] = self.cost
        if self.cost_final is not None:
            usage["cost_final"] = self.cost_final
        self.sent_usage = usage
        return {"content": "ok"}, usage


def _run_cost_round(llm, tmp_path, accumulated):
    return call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5", None,
        "medium", 1, tmp_path, "task-cost", 1, None, accumulated, "task", False,
    )


@pytest.mark.parametrize(
    "bad_cost",
    [True, -5, object()],
    ids=["bool", "negative", "foreign_type"],
)
def test_invalid_provider_cost_is_unknown_and_never_estimated(tmp_path, caplog, bad_cost):
    """A cost the provider DID send but that cannot be trusted is honestly unknown.

    Never a fabricated tariff (``float(True)`` is a plausible-looking ``1.0``),
    never ``0.0``, never a raise that kills the whole round, and never a catalog
    estimate standing in for a figure the provider actually reported.
    ``estimate_cost_optional`` is patched to a NONZERO value precisely so that a
    silent fall-through to estimation could not hide behind a ``None`` estimate.
    """
    accumulated = {}
    llm = _ReportedCostLLM(bad_cost)
    with caplog.at_level(logging.WARNING, logger="ouroboros.loop_llm_call"), patch(
        "ouroboros.pricing.estimate_cost_optional", return_value=0.99,
    ) as estimate:
        msg, cost = _run_cost_round(llm, tmp_path, accumulated)

    assert msg == {"content": "ok"}            # the round SURVIVES an invalid cost
    assert cost is None                        # unknown — neither 0.0 nor 0.99
    assert llm.sent_usage["cost"] is None      # recorded honestly for the round
    assert llm.sent_usage["cost_final"] is False   # unknown cost is never a closed book
    estimate.assert_not_called()               # estimation is SKIPPED, not consulted
    assert accumulated.get("cost") is None     # nothing folded into the total
    assert accumulated["cost_final"] is False  # the total is openly non-final
    assert "cost_estimated" not in accumulated
    warnings = [r for r in caplog.records if "invalid cost" in r.getMessage()]
    assert len(warnings) == 1
    assert f"type={type(bad_cost).__name__}" in warnings[0].getMessage()


def test_invalid_cost_clears_a_stale_cost_final_from_the_wire(tmp_path):
    """A provider that sends an invalid amount AND `cost_final: true` would leave an
    internally contradictory record: no trusted cost, yet the book declared closed.
    The pair must move together."""
    accumulated = {}
    llm = _ReportedCostLLM(True, cost_final=True)
    with patch("ouroboros.pricing.estimate_cost_optional", return_value=0.99):
        _msg, cost = _run_cost_round(llm, tmp_path, accumulated)

    assert cost is None
    assert llm.sent_usage["cost"] is None
    assert llm.sent_usage["cost_final"] is False
    assert accumulated["cost_final"] is False


def test_normalize_usage_cost_invalid_does_not_claim_an_estimate():
    """The tuple's 4th element is ``cost_estimated``: an UNKNOWN cost is not an
    ESTIMATED one, so the invalid path must leave that flag untouched."""
    usage = {"cost": "abc", "resolved_model": "openai/gpt-5.5", "provider": "openrouter"}
    with patch("ouroboros.pricing.estimate_cost_optional", return_value=0.99):
        cost, display_model, provider, cost_estimated = _normalize_usage_cost(
            usage, model="openai/gpt-5.5", use_local=False,
        )
    assert cost is None
    assert cost_estimated is False
    assert usage["cost"] is None
    assert display_model == "openai/gpt-5.5"
    assert provider == "openrouter"


def test_reported_zero_cost_is_a_legitimate_provider_zero(tmp_path):
    """A reported ``0.0`` (free tier, fully cached round) is DATA, not absence: it
    is neither re-estimated nor rejected as invalid."""
    accumulated = {}
    llm = _ReportedCostLLM(0.0)
    with patch(
        "ouroboros.pricing.estimate_cost_optional", return_value=0.99,
    ) as estimate:
        _msg, cost = _run_cost_round(llm, tmp_path, accumulated)

    assert cost == 0.0
    assert llm.sent_usage["cost"] == 0.0
    estimate.assert_not_called()
    assert accumulated["cost"] == 0.0


def test_valid_provider_cost_passes_through(tmp_path):
    """An ordinary reported amount reaches the accumulator unchanged."""
    accumulated = {}
    llm = _ReportedCostLLM(1.23)
    with patch(
        "ouroboros.pricing.estimate_cost_optional", return_value=0.99,
    ) as estimate:
        _msg, cost = _run_cost_round(llm, tmp_path, accumulated)

    assert cost == 1.23
    assert llm.sent_usage["cost"] == 1.23
    estimate.assert_not_called()
    assert accumulated["cost"] == 1.23


@pytest.mark.parametrize("include_cost", [False, True], ids=["absent", "explicit_none"])
def test_missing_provider_cost_still_uses_the_catalog_estimate(tmp_path, include_cost):
    """MISSING is not INVALID: with no provider cost the catalog-estimate path is
    unchanged — this is the case validation must NOT capture."""
    accumulated = {}
    llm = _ReportedCostLLM(None, include_cost=include_cost)
    with patch(
        "ouroboros.pricing.estimate_cost_optional", return_value=0.99,
    ) as estimate:
        _msg, cost = _run_cost_round(llm, tmp_path, accumulated)

    assert cost == 0.99
    estimate.assert_called_once()
    assert accumulated["cost"] == 0.99


# ---------------------------------------------------------------------------
# OB-01 — the transient retry-wall marker (`RETRY_WALL_EXHAUSTED_KEY`)
# ---------------------------------------------------------------------------


def _no_sleep(monkeypatch):
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda _s: None)


def test_transient_exhaustion_marks_the_retry_wall(tmp_path, monkeypatch):
    """The attempt budget running out on a TRANSIENT class is exactly what the
    marker means: more attempts on this model are pointless."""
    _no_sleep(monkeypatch)
    accumulated = {}

    msg, _cost = call_llm_with_retry(
        _TransientFailingLLM(), [{"role": "user", "content": "hi"}],
        "openai/gpt-5.5", None, "medium", 3, tmp_path, "task-wall", 1, None,
        accumulated, "task", False,
    )

    assert msg is None
    assert accumulated["_last_llm_error_kind"] == "provider_transient"
    assert accumulated[RETRY_WALL_EXHAUSTED_KEY] is True


def test_transient_deadline_stop_marks_the_retry_wall(tmp_path, monkeypatch):
    """The other half of the wall: the deadline refuses the next backoff."""
    import time as _time
    monkeypatch.setattr(_time, "sleep", lambda _s: None)
    accumulated = {}

    msg, _cost = call_llm_with_retry(
        _TransientFailingLLM(), [{"role": "user", "content": "hi"}],
        "openai/gpt-5.5", None, "medium", 3, tmp_path, "task-wall-deadline", 1,
        None, accumulated, "task", False, deadline_ts=_time.time() + 1.0,
    )

    assert msg is None
    assert accumulated[RETRY_WALL_EXHAUSTED_KEY] is True


def test_empty_response_exhaustion_marks_the_retry_wall(tmp_path, monkeypatch):
    """The response-shaped exit marks too: a finish_reason=null glitch that never
    recovered spent the same wall as a raised transient error."""
    _no_sleep(monkeypatch)
    accumulated = {}

    msg, _cost = call_llm_with_retry(
        _GlitchThenOkLLM(glitches=99), [{"role": "user", "content": "hi"}],
        "openai/gpt-5.5", None, "medium", 3, tmp_path, "task-wall-empty", 1,
        None, accumulated, "task", False,
    )

    assert msg is None
    assert accumulated[RETRY_WALL_EXHAUSTED_KEY] is True


def test_permanent_failure_leaves_the_retry_wall_unspent(tmp_path, monkeypatch):
    """A permanent class fails FAST — the wall is never spent, so the forced
    finalization keeps the one chance that class is entitled to."""
    _no_sleep(monkeypatch)
    accumulated = {}

    msg, _cost = call_llm_with_retry(
        _FailingLLM(), [{"role": "user", "content": "hi"}], "openai/gpt-5.5",
        None, "medium", 3, tmp_path, "task-auth-wall", 1, None, accumulated,
        "task", False,
    )

    assert msg is None
    assert accumulated["_last_llm_error_kind"] == "auth_error"
    assert RETRY_WALL_EXHAUSTED_KEY not in accumulated


def test_permanent_body_error_leaves_the_retry_wall_unspent(tmp_path):
    """Same rule on the response-shaped exit: a PERMANENT body error stopped
    without spending the wall."""
    accumulated = {}
    llm = _EmptyBodyErrorLLM(
        {"kind": "provider_error", "code": 400, "message": "bad request"},
    )

    msg, _cost = call_llm_with_retry(
        llm, [{"role": "user", "content": "hi"}], "openai/gpt-5.5", None,
        "medium", 3, tmp_path, "task-body-wall", 1, None, accumulated, "task",
        False, attempt_cap=1,
    )

    assert msg is None
    assert llm.calls == 1
    assert RETRY_WALL_EXHAUSTED_KEY not in accumulated


def test_retry_wall_marker_is_cleared_at_entry_of_every_invocation(tmp_path, monkeypatch):
    """REGRESSION: the primary and every fallback candidate SHARE one
    ``accumulated_usage``. A transient-exhausted primary followed by a
    permanent-failed fallback must NOT leave the marker standing — otherwise the
    permanent failure inherits "the wall is spent" and silently loses the one
    forced call its class is entitled to."""
    _no_sleep(monkeypatch)
    shared = {}

    call_llm_with_retry(
        _TransientFailingLLM(), [{"role": "user", "content": "hi"}],
        "openai/gpt-5.5", None, "medium", 3, tmp_path, "task-chain", 1, None,
        shared, "task", False,
    )
    assert shared[RETRY_WALL_EXHAUSTED_KEY] is True  # the primary spent its wall

    call_llm_with_retry(
        _FailingLLM(), [{"role": "user", "content": "hi"}],
        "anthropic/claude-opus-5", None, "medium", 3, tmp_path, "task-chain", 1,
        None, shared, "task", False, attempt_cap=2,
    )

    assert shared["_last_llm_error_kind"] == "auth_error"
    assert RETRY_WALL_EXHAUSTED_KEY not in shared


class _MarkerSeedingLLM:
    """Sets the wall marker DURING the call, i.e. AFTER `call_llm_with_retry`'s
    entry-clear has already run.

    Seeding it before the call instead would be vacuous: the entry-clear alone
    would satisfy the assertion and the successful-round pop could be deleted
    without any test noticing.
    """

    def __init__(self, accumulated):
        self.accumulated = accumulated

    def chat(self, **kwargs):
        self.accumulated[RETRY_WALL_EXHAUSTED_KEY] = True
        return (
            {"content": "ok"},
            {"provider": "anthropic", "resolved_model": "anthropic/claude-sonnet-4-6"},
        )


def test_successful_round_pops_the_retry_wall_marker(tmp_path):
    """A round that succeeds retires the marker beside the other stale per-round
    bookkeeping — the wall is no longer spent. Only the success-path pop can
    clear a marker set after entry, which is what makes this test load-bearing."""
    accumulated = {"execution_status": "infra_failed"}

    msg, _cost = call_llm_with_retry(
        _MarkerSeedingLLM(accumulated), [{"role": "user", "content": "hi"}],
        "anthropic::claude-sonnet-4-6", None, "medium", 1, tmp_path,
        "task-wall-ok", 1, None, accumulated, "task", False,
    )

    assert msg == {"content": "ok"}
    assert RETRY_WALL_EXHAUSTED_KEY not in accumulated
    assert "execution_status" not in accumulated


def test_llm_usage_durable_row_carries_reasoning_pin(monkeypatch, tmp_path):
    """The typed pin fact must reach the DURABLE llm_usage row in events.jsonl —
    disclosure that survives only in observability blobs is not grep-able
    (issue #468 triad finding). Mirrors the web_search_sources projection."""
    import pathlib
    from supervisor import events as sup_events
    from supervisor import events_budget as sup_events_budget

    captured = {}
    # The handler lives in the events_budget leaf on this tree and appends
    # through its own import, so that is the seam to observe.
    monkeypatch.setattr(
        sup_events_budget, "append_jsonl", lambda path, row: captured.update(row),
    )

    class _Ctx:
        RUNNING = {}
        DRIVE_ROOT = pathlib.Path(str(tmp_path))

        @staticmethod
        def update_budget_from_usage(usage):
            return None

    pin = {"sealed": True, "artifact": "encrypted"}
    evt = {"type": "llm_usage", "task_id": "t1",
           "usage": {"prompt_tokens": 1, "reasoning_pin": pin}}
    sup_events._handle_llm_usage(evt, _Ctx())
    assert captured.get("reasoning_pin") == pin

    # And absent stays absent — no null-noise on every unpinned row.
    captured.clear()
    sup_events._handle_llm_usage(
        {"type": "llm_usage", "task_id": "t1", "usage": {"prompt_tokens": 1}}, _Ctx())
    assert "reasoning_pin" not in captured


def test_provider_error_usage_key_is_host_owned(monkeypatch):
    """``usage.provider_error`` feeds retry classification and the durable
    empty-response events, so a provider usage EXTENSION must not be able to
    supply it: the host assigns it from the designated outer body-error shape
    only (adversarial R1 finding — spoof-pop parity with response_provider)."""
    from ouroboros.llm import LLMClient

    client = LLMClient()
    target = client._resolve_remote_target("deepseek/deepseek-v4-flash-0731")
    resp = {
        "id": "gen-1", "provider": "Real",
        "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1,
                  "provider_error": {"kind": "x" * 200, "code": "999"}},
    }
    _msg, usage = client._normalize_remote_response(resp, target, skip_cost_fetch=True)
    assert "provider_error" not in usage


def test_aborted_ladder_discards_staged_reasoning_pin(monkeypatch):
    """A ladder that stages the pin fact and then ABORTS (no normalize ran) must
    not leak that fact into a later unrelated call on the same thread
    (adversarial R1/R2 finding: false honesty disclosure)."""
    from ouroboros.llm import LLMClient

    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _m: None)
    # Simulate the abort residue: a staged pin note nobody popped.
    client._stage_reasoning_pin_disclosure({
        "model": "z-ai/glm-4.6",
        "extra_body": {"provider": {"allow_fallbacks": False}},
        "messages": [{"role": "assistant",
                      "reasoning_details": [{"type": "reasoning.encrypted", "data": "b"}]}],
    })

    target = client._resolve_remote_target("deepseek/deepseek-v4-flash-0731")
    kwargs = client._build_remote_kwargs(
        target, [{"role": "user", "content": "hi"}], "medium", 128, "auto", None, None)

    class _Resp:
        def model_dump(self):
            return {"id": "gen-2", "provider": "Clean",
                    "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 1}}

    resp = client._create_chat_completion_with_retries(lambda **_kw: _Resp(), kwargs, target)
    _msg, usage = client._normalize_remote_response(
        resp.model_dump(), target, skip_cost_fetch=True)
    assert "reasoning_pin" not in usage


def test_overlapping_ladders_keep_their_pin_notes_apart(monkeypatch):
    """Two calls on ONE client in two threads (seats of one panel): a whole call of the other, which discards, stages
    and reads its own note, runs between the send of this one and its reading, and takes nothing of it."""
    import threading
    from ouroboros.llm import LLMClient

    client = LLMClient()
    monkeypatch.setattr(client, "_get_supported_parameters", lambda _m: None)
    plain = [{"role": "user", "content": "q"}]
    sealed = [*plain, {"role": "assistant", "reasoning_details": [{"type": "reasoning.encrypted", "data": "b"}]}]

    def sent(model, messages):
        target = client._resolve_remote_target(model)
        kwargs = client._build_remote_kwargs(target, messages, "medium", 128, "auto", None, None)
        body = {"id": model, "provider": "P", "usage": {"prompt_tokens": 1},
                "choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]}
        answer = client._create_chat_completion_with_retries(
            lambda **_kw: SimpleNamespace(model_dump=lambda: body), kwargs, target)
        return lambda: client._normalize_remote_response(answer.model_dump(), target, skip_cost_fetch=True)[1]

    other, read = [], sent("z-ai/glm-4.6", sealed)
    thread = threading.Thread(target=lambda: other.append(sent("deepseek/deepseek-v4-flash-0731", plain)()))
    thread.start()
    thread.join(20)
    assert read()["reasoning_pin"] == {"sealed": True, "artifact": "encrypted"}
    assert len(other) == 1 and "reasoning_pin" not in other[0]


def _api_error_rows(logs):
    path = logs / "events.jsonl"
    return [row for row in map(json.loads, path.read_text(encoding="utf-8").splitlines())
            if row.get("type") == "llm_api_error"] if path.exists() else []


def test_a_cloud_route_without_its_key_ends_after_one_attempt_in_words_that_name_it(tmp_path, monkeypatch):
    """Main routed to OpenRouter with no key (an owner write that froze ``USE_LOCAL_MAIN=false``, stand runs of
    28.11): the SDK's untyped "Missing credentials" was read as a provider failure, repeated three times over 4 + 8 s
    and reported as "provider unavailable". The route refuses before the SDK is built, once, typed, in owner words."""
    import os

    import openai

    from ouroboros import loop_llm_call
    from ouroboros.llm import LLMClient
    from ouroboros.loop_transport import provider_terminal_fallback_text
    from tests.launcher_network_guard import deny_real_network

    for key in [key for key in os.environ if key.endswith(("_API_KEY", "_CREDENTIALS"))]:
        monkeypatch.delenv(key)
    built, sleeps = [], []

    class _Sdk:  # the SDK client's constructor: on the old path it is built, refuses untyped and is retried
        def __init__(self, **kwargs):
            built.append(sorted(kwargs))
            raise openai.OpenAIError("Missing credentials. Please pass an `api_key`.")

    monkeypatch.setattr(openai, "OpenAI", _Sdk)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *args, **kwargs: sleeps.append(args) or True)
    usage = {}
    with deny_real_network() as network:
        msg, _cost = call_llm_with_retry(LLMClient(), [{"role": "user", "content": "hi"}], "vendor/model", None,
                                         "medium", 3, tmp_path / "logs", "task-no-key", 1, None, usage, "task", False)
    words = "This request could not get an API key for OpenRouter, so vendor/model was not asked."
    assert msg is None and built == [] and sleeps == [] and network == []
    [row] = _api_error_rows(tmp_path / "logs")
    assert (row["attempt"], row["error_kind"], row["retry_same_request"]) == (1, "provider_policy_refusal", False)
    assert row["error"].startswith(words) and (row["use_local"], row["provider"]) == (False, "openrouter")
    assert usage["_last_llm_route_withheld"].startswith(words)
    terminal = provider_terminal_fallback_text(usage, round_idx=1, is_context_overflow=False, is_transport_wait=False,
                                               waited_sec=0.0, is_deadline_exhausted=False)
    assert terminal.startswith("⚠️ " + words) and "Settings › Accounts and keys" in terminal


def test_a_failed_attempt_records_the_routes_locality_and_provider(tmp_path):
    """``llm_api_error`` says which route failed: the local model or a provider (never request content or keys)."""
    usage = {}
    call_llm_with_retry(_FailingLLM(), [{"role": "user", "content": "hi"}], "qwen3.5-9b (local)", None, "medium", 1,
                        tmp_path / "logs", "task-local", 1, None, usage, "task", True)
    call_llm_with_retry(_FailingLLM(), [{"role": "user", "content": "hi"}], "openai::gpt-5.5", None, "medium", 1,
                        tmp_path / "logs", "task-cloud", 1, None, usage, "task", False)
    rows = _api_error_rows(tmp_path / "logs")
    assert [(row["task_id"], row["use_local"], row["provider"]) for row in rows] == [
        ("task-local", True, "local"), ("task-cloud", False, "openai")]


@pytest.mark.parametrize(("status", "words", "beside"), [
    (401, "API key not valid", "llm_non_retryable_same_request"),
    (400, "maximum context length is 8192 tokens", "remote_context_overflow")])
def test_a_key_saved_in_settings_is_hidden_in_each_row_of_a_providers_error(tmp_path, monkeypatch, status, words, beside):
    """A provider's error quotes the address it was asked at, and no rule knows this key by its form. The attempt has
    its own row, and a second one when the same request is not sent again."""
    from ouroboros import redaction

    key = "0a1b2c3d4e5f6071"
    monkeypatch.setattr(redaction, "configured_secret_values", lambda: (key,))
    redaction.saved_key_values()

    class Refusing:
        def chat(self, **_kwargs):
            error = RuntimeError(f"{words}: https://llm.example/v1?key={key}")
            error.status_code = status
            raise error

    usage = {}
    call_llm_with_retry(Refusing(), [{"role": "user", "content": "hi"}], "openai::gpt-5.5", None, "medium", 1,
                        tmp_path / "logs", "task-key", 1, None, usage, "task", False)
    rows = [json.loads(line) for line in (tmp_path / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    said = [row for row in rows if row["type"] in ("llm_api_error", beside)]
    assert [row["type"] for row in said] == ["llm_api_error", beside]
    for row in said:
        assert "?key=***" in str(row.get("error") or row["provider_message"]) and key not in json.dumps(row)
    assert key not in usage["_last_llm_error"]


def test_a_remote_attempt_names_the_provider_its_route_resolves_to(tmp_path):
    """A fallback written ``other (local)`` with its locality off goes to OpenRouter (``llm_routing._resolver_route``
    keeps the remote head), so its failure row names OpenRouter, never the local lane its spelling suggests."""
    usage = {}
    call_llm_with_retry(_FailingLLM(), [{"role": "user", "content": "hi"}], "other (local)", None, "medium", 1,
                        tmp_path / "logs", "task-fallback", 1, None, usage, "task", False)
    [row] = _api_error_rows(tmp_path / "logs")
    assert (row["model"], row["use_local"], row["provider"]) == ("other (local)", False, "openrouter")
