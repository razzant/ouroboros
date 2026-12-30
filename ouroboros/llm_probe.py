"""One-shot, physically accounted LLM capability probes.

Probe transports deliberately do not use the ordinary chat retry, fallback,
reasoning, cache, or capability-learning paths.  Target resolution and client
construction remain owned by the routing leaf the client composes
(:mod:`ouroboros.llm_routing`); this module only builds the final probe candidates
and dispatches each through the existing physical-attempt accounting seam.
Transport reachability is a separate non-generating metadata observation; it
never reserves a paid attempt or claims the prior generation completed.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import re
import time
from typing import Any, Mapping, Optional

from ouroboros._usage_response import (
    CONTENT_REFUSAL_FINISH_REASONS,
    OUTPUT_LIMIT_FINISH_REASONS,
    _first_chat_choice,
    _response_failed,
    failed_chat_completion,
)
from ouroboros.compatible_profiles import GATEWAYS
from ouroboros.hopscotch import zai_dialect
from ouroboros.llm_ollama import limit_compatible_send

from ouroboros.usage_accounting import (
    UsageScope,
    current_usage_scope,
    physical_attempt_limit,
    usage_scope,
)

PROVIDER_TEST_MAX_TOKENS = 16
PROVIDER_TEST_PROMPT = "Reply OK"
# Direct OpenAI is tested with one ordinary harmless function call through the connection's own API at the
# provider's default reasoning (no effort is forced: no one value suits every model): a model whose tools need
# another API then fails visibly here, not on its first real tool round. A trivial forced call is expected to spend
# a few hundred tokens of default reasoning; 4,096 leaves several times that and bounds the worst case. A reply the
# cap (or anything else) left unfinished is reported as that, never as a missing call (``_tool_test_result``).
# Chat asks in its runtime's forms and order (``_send_probe``): custom, function, function with reasoning none.
PROVIDER_TOOL_TEST_MAX_TOKENS = 4096
PROVIDER_TOOL_TEST_PROMPT = "Call the provider_test function with ok set to true."
_PROBE_FUNCTION = {"name": "provider_test", "description": "Confirms that this connection can call a function.",
                   "parameters": {"type": "object", "properties": {"ok": {"type": "boolean"}},
                                  "required": ["ok"], "additionalProperties": False}}


def profile_test_model(settings: Mapping[str, Any], connection: str) -> str:
    """First configured native ID on this key, without discovery: Main chat, Models, Agents, then Second check."""
    from ouroboros.compatible_profiles import KIND
    from ouroboros.composer_cognition import MAIN_CHAT_MODEL_KEY
    from ouroboros.configured_subagents import SOURCE_UNDECIDED, resolve_configured_subagents
    from ouroboros.model_slots import MODEL_ROLE_SETTINGS, model_role_local_key
    from ouroboros.provider_models import ACTIVE_MODEL_SETTING_KEYS, parse_model_route
    from ouroboros.route_choice import box_checked
    from ouroboros.safety_config import SAFETY_RECHECK_MODEL_KEY

    def on_key(text: Any, *, use_local: bool | None = None) -> str:
        route = parse_model_route(text, use_local=use_local)
        return route.model.strip() if route.valid and route.kind == KIND and route.connection == connection else ""

    # Roles with a box keep their lane even if the ID ends in " (local)"; boxless choices read the suffix.
    # Only the fallback chains separate IDs by commas. The legacy chain shares the modern chain's local box.
    legacy_fallback = "OUROBOROS_MODEL_FALLBACK"
    chains = {MODEL_ROLE_SETTINGS["fallback"], legacy_fallback}
    boxes = {key: box for role, key in MODEL_ROLE_SETTINGS.items() if (box := model_role_local_key(role))}
    boxes[legacy_fallback] = model_role_local_key("fallback")
    for key in (MAIN_CHAT_MODEL_KEY, *ACTIVE_MODEL_SETTING_KEYS):
        if key in {MODEL_ROLE_SETTINGS["websearch"], SAFETY_RECHECK_MODEL_KEY}:
            continue
        text = str(settings.get(key) or "")
        local = box_checked(settings.get(box)) if (box := boxes.get(key)) else None
        for choice in text.split(",") if key in chains else (text,):
            if model := on_key(choice, use_local=local):
                return model

    resolution = resolve_configured_subagents(settings)
    catalog = resolution.config if resolution.source != SOURCE_UNDECIDED else None
    if catalog is not None:
        for row in catalog.items:
            # The roster switch withholds delegation, while review_pool_slots still uses marked, enabled rows.
            if row.enabled and not row.route.is_session and (catalog.enabled or row.review_eligible):
                if model := on_key(row.route.target_id):
                    return model
    return on_key(settings.get(SAFETY_RECHECK_MODEL_KEY))


def profile_test_no_model(profile: str) -> str:
    """The place to give a profiled key a model while keeping its own profile."""
    from ouroboros import kimi_code, kimi_payg

    if profile in GATEWAYS:
        label, _, model = GATEWAYS[profile]
        key, hint = f"{label} key", ""
    else:
        key, model = {kimi_code.PROFILE: ("Kimi Code membership key", "k3.1-pro"),
                      kimi_payg.PROFILE: ("Kimi Open Platform key", "kimi-k3.1-pro")}[profile]
        hint = " (in setup: after Start Ouroboros)"
    return (f"No model chosen: in Models or Agents, choose this {key} with a model ID such as {model}, then Test "
            f"again once that is saved{hint}")


class ProbeEnvelopeError(RuntimeError):
    """A provider returned HTTP success without a completion envelope."""


class ProbeToolTestFailed(RuntimeError):
    """The tool test established no function call; ``reason`` is its bounded result."""

    def __init__(self, reason: str, status_code: Optional[int] = None):
        self.reason, self.status_code = reason, status_code
        super().__init__(reason)


def _accounted_send(
    target: dict[str, Any],
    candidate: dict[str, Any],
    send,
    *,
    source: str,
) -> Any:
    # Named at the owner leaf, not through the llm.py facade: an llm_* leaf never
    # imports its parent (the composition would cycle), and a test that patches the
    # executor patches llm_attempt, which is where `_execute_candidate` reads it.
    # The import stays lazy so importing this module costs nothing at startup.
    from ouroboros.llm_attempt import (
        _attempt_request,
        _candidate_before_dispatch,
        _execute_candidate,
        _physical_candidate,
        apply_processing_preference,
    )
    from ouroboros.model_slots import resolve_processing_preference

    route = target  # the physical attempt's admission stays on the target its caller reads (``_route_facts``)
    target = {**target, "processing_preference": resolve_processing_preference(override=target.get("processing_preference"))}
    final_candidate = _physical_candidate(candidate)
    apply_processing_preference(target, final_candidate)
    request = _attempt_request(target, final_candidate, source=source)
    return _execute_candidate(
        request,
        limit_compatible_send(route, lambda: send(final_candidate)),
        _candidate_before_dispatch(final_candidate, request),
    )


def accounted_one_shot(target: dict[str, Any], candidate: dict[str, Any], send, *, source: str) -> Any:
    """One accounted provider-test send attributed to ``system:<source>``; at most one physical attempt.
    A send made inside a task's own usage scope stays that task's (its root, budget and Stop fences), tagged
    ``source``: a synthetic system root would take the task's spending out of its control."""
    with _probe_scope(source):
        return _accounted_send(target, candidate, send, source=source)


@contextmanager
def _probe_scope(source):
    bound = current_usage_scope()
    task_id = f"system:{source}"
    scope = bound if bound is not None and bound.task_id and not bound.non_task_operation else UsageScope(
        task_id=task_id, root_task_id=task_id, category="provider_test", non_task_operation=True, source=source)
    with usage_scope(scope), physical_attempt_limit(1):
        yield


def _plain(value: Any) -> Any:
    if value is None or isinstance(value, (dict, list, str, int, float, bool)):
        return value
    for method_name in ("model_dump", "dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            try:
                return method()
            except Exception:
                pass
    json_method = getattr(value, "json", None)
    if callable(json_method):
        try:
            parsed = json_method()
            return parsed if not isinstance(parsed, str) else value
        except Exception:
            pass
    try:
        return vars(value)
    except TypeError:
        return value


def _label(value: Any) -> str:
    """A provider-named terminal label (status, reason, error code) as a short bounded token."""
    return re.sub(r"[^a-z0-9_.-]+", "", str(value or "").strip().lower())[:40]


def _tool_test_result(payload: dict, responses: bool) -> str:
    """'' when the one reply completed with complete calls of the test function, each with ``{"ok": true}``;
    else its bounded reason. A Response is read through the send path's own view (``completion_view``: calls only
    from a completed reply, each with its id, name and string arguments). An unfinished terminal leaves tool
    capability unestablished and names itself (incomplete and its reason, a failed or other status, no terminal
    fact); only a completed reply without such a call is "No function call returned"."""
    completion, status, withheld = payload, "", ()
    if responses:
        from ouroboros.openai_responses import completion_view

        completion, facts = completion_view(payload)
        status, withheld = str(facts.get("response_status") or ""), facts.get("response_withheld_output") or ()
        if not status:
            return "Reply status unknown"
        if status not in {"completed", "incomplete"}:
            code = _label((completion.get("error") or {}).get("type"))
            return f"Reply {_label(status)}" + (f" ({code})" if code else "")
    choice = _plain((completion.get("choices") or [{}])[0]) or {}
    message, finish = _plain(choice.get("message")) or {}, _label(choice.get("finish_reason"))
    if status == "incomplete" or finish in OUTPUT_LIMIT_FINISH_REASONS | CONTENT_REFUSAL_FINISH_REASONS:
        return f"Reply incomplete ({finish or 'no reason given'})"
    if not finish:
        return "Reply status unknown"
    calls = [_plain(call) or {} for call in message.get("tool_calls") or ()]
    if not calls:
        named = any(isinstance(item, dict) and item.get("name") == _PROBE_FUNCTION["name"] for item in withheld)
        return "Function call malformed" if named else "No function call returned"
    for call in calls:
        # A Chat custom call (the form the Chat probe asks for) carries its JSON in ``custom.input``.
        function = _plain(call.get("custom") if call.get("type") == "custom" else call.get("function")) or {}
        raw = function.get("input") if call.get("type") == "custom" else function.get("arguments")
        try:
            arguments = json.loads(raw) if isinstance(raw, str) else None
        except ValueError:
            arguments = None
        if not (isinstance(call.get("id"), str) and call["id"].strip() and function.get("name") == _PROBE_FUNCTION["name"]
                and isinstance(arguments, dict) and arguments.get("ok") is True):
            return "Function call malformed"
    return ""


def _gateway_completion_failed(payload: Any) -> bool:
    """An explicit failure takes precedence even if the gateway also returned text."""
    if not isinstance(payload, dict):
        return False
    first = _first_chat_choice(payload)
    message = first.get("message")
    return (payload.get("error") is not None or failed_chat_completion(payload)
            or str(first.get("finish_reason") or "").strip().lower() in CONTENT_REFUSAL_FINISH_REASONS
            or (isinstance(message, dict) and bool(message.get("refusal"))))


def _valid_completion_envelope(response: Any, provider: str, *, responses: bool = False,
                               expected_model: str = "", require_generated_text: bool = False) -> bool:
    payload = _plain(response)
    if not isinstance(payload, dict):
        return False
    if responses:
        return isinstance(payload.get("output"), list)
    if provider == "anthropic":
        return isinstance(payload.get("content"), list)
    choices = payload.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    first = _plain(choices[0])
    if not isinstance(first, dict) or "message" not in first:
        return False
    message = _plain(first.get("message"))
    if not isinstance(message, dict) or not (expected_model or require_generated_text):
        return isinstance(message, dict)
    return ((not expected_model or (payload.get("model") == expected_model and not _response_failed(payload)))
            and any(isinstance(value := message.get(field), str) and value.strip()
                    for field in ("content", "reasoning_content")))


def _error_facts(exc: BaseException) -> tuple[Optional[int], str, str]:
    capture = getattr(exc, "physical_attempt_capture", None)
    response = getattr(exc, "response", None)
    status = getattr(exc, "status_code", None) or getattr(response, "status_code", None)
    if status is None and capture is not None:
        status = getattr(capture, "provider_status_code", None)
    try:
        status = int(status) if status is not None else None
    except (TypeError, ValueError, OverflowError):
        status = None
    code = str(getattr(exc, "code", "") or "").strip().lower()
    error_type = str(getattr(exc, "type", "") or "").strip().lower()
    if capture is not None:
        code = str(getattr(capture, "provider_code", "") or code).strip().lower()
        error_type = str(
            getattr(capture, "provider_error_type", "") or error_type
        ).strip().lower()
    return status, code, error_type


# Cross-provider structured billing/credit exhaustion codes (SSOT shared by
# llm_probe, loop_llm_call, and route_health).
BILLING_CREDIT_CODES = frozenset({
    # Z.ai answers plan exhaustion as HTTP 429 code 1113 "Insufficient
    # balance" (billing, not rate limiting; a Coding Plan key on the
    # pay-as-you-go endpoint lands here too).
    "1113",
    "billing_hard_limit_reached",
    "credit_balance_too_low",
    "credits_exhausted",
    "insufficient_credits",
    "insufficient_quota",
})


def controlled_probe_error(exc: BaseException, target: Optional[Mapping[str, Any]] = None, *,
                           earlier_send: bool = False) -> dict[str, Any]:
    """Map typed transport facts to one bounded, provider-neutral reason (a QwenCloud key's codes by its reference)."""
    from ouroboros.qwencloud import qwencloud_test_reason
    from ouroboros._usage_response import provider_answer
    from ouroboros.kimi_code import auth_hint, is_kimi_code, is_kimi_profile, refusal
    from ouroboros.model_concurrency import ModelSlotTimeout, ModelSlotUnavailable

    status, code, error_type = _error_facts(exc)
    credit_codes = BILLING_CREDIT_CODES
    model_codes = {"model_not_found", "unknown_model"}
    kimi_refusal = refusal(status, provider_answer(exc))[0] if is_kimi_code(target) and status in {403, 429} else ""

    if isinstance(exc, ModelSlotUnavailable):
        cause = "The model queue was unavailable."
        if isinstance(exc, ModelSlotTimeout):
            stage = "the deadline expired after a slot was acquired" if exc.slot_acquired else "the slot wait expired"
            cause = f"Requests at once per model: {stage}." if exc.queued else "Test timed out during preparation."
        fate = "The next request was not sent. An earlier one was sent." if earlier_send else "The request was not sent."
        reason = f"{cause} {fate} Try again shortly."
    elif isinstance(exc, ProbeToolTestFailed):
        reason = exc.reason
    elif getattr(exc, "code", "") == "ollama_route_unsettled" and getattr(exc, "probe_reason", None):
        reason = exc.probe_reason
    elif getattr(exc, "code", "") == "ollama_window_unavailable" or str(getattr(exc, "code", "")).startswith("ollama_guard_"):
        reason = str(exc)  # an old Ollama, a held address or a missing consent: the owner's own next step
    elif vendor := qwencloud_test_reason(target, status, code, error_type):
        reason = vendor
    elif kimi_refusal == "provider_transient":
        reason = "Kimi Code could not verify your membership. Check that it is active and retry shortly."
    elif (is_kimi_code(target) and status == 403) or (is_kimi_profile(target) and status == 401):
        reason = auth_hint(status, target)  # an Open Platform 403 reads as any key's: a credit code there says so
    elif kimi_refusal == "subscription_window_exhausted":
        reason = "Kimi Code membership usage limit reached"
    elif kimi_refusal == "quota_exhausted" or status == 402 or code in credit_codes or error_type in credit_codes:
        reason = "No credits"
    elif status == 401:
        reason = "Invalid key"
    elif status == 403:
        reason = "Access denied"
    elif status == 404 or code in model_codes or error_type in model_codes:
        reason = "Model unavailable"
    elif status == 429:
        reason = "Rate limited"
    elif status is not None and 500 <= status < 600:
        reason = "Provider unavailable"
    else:
        timeout_types: tuple[type[BaseException], ...] = (TimeoutError,)
        connect_types: tuple[type[BaseException], ...] = (ConnectionError,)
        try:
            import httpx

            timeout_types += (httpx.TimeoutException,)
            connect_types += (httpx.ConnectError, httpx.TransportError)
        except Exception:  # pragma: no cover - dependency is shipped
            pass
        try:
            import requests

            timeout_types += (requests.Timeout,)
            connect_types += (requests.ConnectionError,)
        except Exception:  # pragma: no cover - dependency is shipped
            pass
        try:
            import openai

            timeout_types += (openai.APITimeoutError,)
            connect_types += (openai.APIConnectionError,)
        except Exception:  # pragma: no cover - dependency is shipped
            pass
        from ouroboros.net_transport import ExtraCaBundleError, through_proxy
        from ouroboros.transport_custody import is_pre_dispatch_transport_failure

        if isinstance(exc, ExtraCaBundleError):
            reason = str(exc)  # the owner's trust bundle, not the provider, is what failed
        elif isinstance(exc, timeout_types):  # one before any connection may be the proxy's own silence
            reason = "Timed out" + (through_proxy(target or {}) if is_pre_dispatch_transport_failure(exc) else "")
        elif isinstance(exc, connect_types):
            reason = "Could not reach provider" + through_proxy(target or {})
        else:
            reason = "Model request failed"
    return {
        "ok": False,
        "error": reason,
        "status_code": status,
        "exception_type": type(exc).__name__,
    }


def _chat_rungs():
    """Direct OpenAI Chat's own tool ladder, asked at the provider's default effort: custom, function, function with
    reasoning ``none`` (``request_wire_receipts.direct_openai_tool_candidate_ladder``)."""
    from ouroboros.request_wire_receipts import direct_openai_tool_candidate_ladder

    return direct_openai_tool_candidate_ladder("provider_default", remaining_physical_attempts=3)


def _chat_rung_form(model: str, rung) -> dict[str, Any]:
    """One rung as the Chat tool test's request: its dialect (the runtime's custom projection or plain functions) and
    its effort (no carrier at the provider's default, an explicit ``none`` on the task-local rung)."""
    from ouroboros.openai_chat_custom import project_function_tool_request_to_openai_custom

    form = {"model": model, "messages": [{"role": "user", "content": PROVIDER_TOOL_TEST_PROMPT}],
            "max_completion_tokens": PROVIDER_TOOL_TEST_MAX_TOKENS, "tool_choice": "required",
            "tools": [{"type": "function", "function": dict(_PROBE_FUNCTION)}]}
    if rung.effort == "none":
        form["reasoning_effort"] = "none"
    if rung.tool_dialect == "openai_chat_custom":
        projected = project_function_tool_request_to_openai_custom(form["tools"], "required")
        form.update(tool_choice=projected.tool_choice, tools=projected.catalog.wire_tools())
    return form


def _send_probe(target: dict[str, Any], candidate: dict[str, Any], dispatch, modes: dict, *,
                timeout: float) -> tuple[Any, dict[str, Any]]:
    """``(reply, the form it answered)``; record the requested tool form and the last form to reach the sender. Direct OpenAI Chat
    walks its runtime's rungs (``_chat_rungs``), each next one only after the exact typed refusal the runtime advances on
    (``openai_chat_dispatch.exact_tool_dialect_rejection``), each its own accounted one-shot: a pass on the last rung
    confirms the tool call with reasoning off, not reasoning. Any other refusal, an unknown outcome or a broken
    connection ends the test as it is; the connection's chosen API never changes."""
    from ouroboros.model_concurrency import model_call_scope
    from ouroboros.openai_chat_dispatch import exact_tool_dialect_rejection
    from ouroboros.request_wire_prework import raised_retry_conflicts
    from ouroboros.request_wire_refusal import read_wire_rejection

    api = str(target.get("api_surface") or "")

    def try_form(form, mode=None):
        if mode is not None:
            modes.setdefault("requested", mode)

        def admitted_send(payload):
            if mode is not None:
                modes["applied"] = mode
            return dispatch(payload)

        # The SDK's separate I/O timeout begins at the sender. A tool-form retry gets its own finite slot wait.
        with model_call_scope(str(form.get("model") or ""), test_timeout=timeout):
            return accounted_one_shot(target, form, admitted_send, source="provider_test")

    if not (target.get("provider") == "openai" and api == "chat_completions"):
        mode = ({"api": api, "tool_dialect": "function", "effort": "provider_default", "rung": "requested_wire_form"}
                if "tools" in candidate else None)
        return try_form(candidate, mode), candidate
    rungs = _chat_rungs()
    for index, rung in enumerate(rungs):
        form = _chat_rung_form(str(candidate.get("model") or ""), rung)
        try:
            return try_form(form, {"api": api, "tool_dialect": rung.tool_dialect,
                                   "effort": rung.effort, "rung": rung.reason_code}), form
        except Exception as refused:
            refusal = read_wire_rejection(refused)
            if (not exact_tool_dialect_rejection(refusal, rung.tool_dialect) or refusal.non_compatibility
                    or raised_retry_conflicts(refused, refusal.status)):  # nor is recorded work asked for twice
                raise
            if index + 1 == len(rungs):
                raise ProbeToolTestFailed("Tool calls refused by this API",
                                          getattr(refused, "status_code", None)) from refused
    raise AssertionError("unreachable: the last rung returns or raises")


def _route_facts(target: Mapping[str, Any], exc: Optional[BaseException] = None) -> dict[str, Any]:
    """What the test's own decision about a private compatible server was, whatever its outcome: ``caution`` when
    its physical send reached ``/v1`` on a server that named no program (``llm_ollama.limit_compatible_send``),
    ``code`` when that decision sent nothing (the gateway publishes ``ProviderTestResponse``'s ``code``); a Test admits nothing."""
    from ouroboros.llm_ollama_guard import TEST_CAUTION

    code = str(getattr(exc, "code", "") or "")
    return {**({"caution": TEST_CAUTION} if target.get("route_caution") else {}),
            **({"code": code} if code.startswith("ollama_guard_") else {})}


def _model_label(value: object, target: Mapping[str, Any]) -> str:
    """``value`` as a model ID the owner may be shown: a plain ID that does not contain the key, redacted; else ''."""
    from ouroboros.redaction import redact_projection

    key = str(target.get("api_key") or "")
    if isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9._:/-]{1,120}", value) and (not key or key not in value):
        return redact_projection(value).value
    return ""


def _tested_model(tested: list, target: Mapping[str, Any]) -> dict[str, str]:
    """``{"model": ...}``: the ID the last request this Test sent named (``ProviderTestResponse.model``), none unsent."""
    label = _model_label(tested[-1], target) if tested else ""
    return {"model": label} if label else {}


def _probe_candidate(target: Mapping[str, Any]) -> dict[str, Any]:
    provider = str(target.get("provider") or "")
    model = str(target.get("resolved_model") or "")
    if provider == "openai" and target.get("api_surface") == "responses":
        return {"model": model, "input": [{"role": "user", "content": PROVIDER_TOOL_TEST_PROMPT}], "store": False,
                "max_output_tokens": PROVIDER_TOOL_TEST_MAX_TOKENS, "tool_choice": "required",
                "tools": [{"type": "function", **_PROBE_FUNCTION, "strict": True}]}
    if provider == "openai":
        # Chat refuses function tools beside reasoning, so the Chat lane sends its tools as the runtime's custom
        # projection at every effort but none (``openai_chat_custom``; the recorded gpt-5.6-terra wire in
        # tests/fixtures/llm_wire): the probe asks in that form first, never plain functions before it.
        return _chat_rung_form(model, _chat_rungs()[0])
    from ouroboros.qwencloud import qwencloud_completion_tokens
    from ouroboros.kimi_code import adjustable_effort, is_kimi_profile
    from ouroboros.kimi_payg import payg_k3

    # QwenCloud's thinking models take the budget of reasoning and answer together in its documented field; an answer
    # that spends it all on reasoning is still the completion envelope the Test reads (``_valid_completion_envelope``).
    carrier = "max_completion_tokens" if payg_k3(target) or qwencloud_completion_tokens(target, model) else "max_tokens"
    candidate: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": PROVIDER_TEST_PROMPT}],
        carrier: PROVIDER_TEST_MAX_TOKENS,
    }
    if provider == "openrouter":
        candidate["extra_body"] = {"provider": {"allow_fallbacks": False}}
    elif is_kimi_profile(target):
        candidate[carrier] = 512
        if adjustable_effort(target):
            candidate["reasoning_effort"] = "low"
    elif zai_dialect(target):
        # Both GLM IDs refuse medium here. Low keeps Test cheap; allow reasoning before the short answer.
        candidate.update(max_tokens=512, reasoning_effort="low")
    from ouroboros.openrouter_attribution import disable_context_compression

    return disable_context_compression(target, candidate)  # the Test asks as the Chat it checks would ask


def _target_is_configured(target: Mapping[str, Any]) -> bool:
    provider = str(target.get("provider") or "")
    if provider == "openai-compatible":
        return bool(target.get("base_url") and (target.get("api_key") or target.get("keyless")))
    if provider == "gigachat":
        from ouroboros.credential_refusal import gigachat_auth_ready

        return gigachat_auth_ready(target)
    return bool(str(target.get("api_key") or "").strip())


def probe_provider_readiness(
    client,
    model: str,
    *,
    settings: Mapping[str, Any],
    timeout: float = 20.0,
) -> dict[str, Any]:
    """Send the short test request (direct OpenAI Chat: its runtime's rungs, ``_send_probe``) through one request-local
    provider target; a tool test's result names its requested and applied API, dialect and effort. The owner pressed
    Test and waits for it: its sends are the owner's own action (``model_concurrency.owner_action_calls``), so on their
    own server's engine a background call gives way to it, as to the built-in model's Test."""
    from ouroboros.model_concurrency import model_call_scope, owner_action_calls

    target: dict[str, Any] = {}
    remote_client = None
    modes: dict[str, dict[str, str]] = {}
    tested: list[str] = []
    try:
        target = client._resolve_remote_target(model, settings=settings)
        from ouroboros.model_slots import resolve_processing_preference
        target["processing_preference"] = resolve_processing_preference(settings=dict(settings))
        if str(target.get("provider") or "") == "gigachat" and "access_token" not in target:
            # Both readiness and construction use the draft's auth. The operator's runtime token cannot confirm a
            # different account; pin an absent draft token to empty so neither reader borrows it.
            target["access_token"] = ""
        if not _target_is_configured(target):
            return {
                "ok": False,
                "error": "Provider is not configured",
                "status_code": None,
                "exception_type": "ProviderNotConfigured",
            }
        candidate = _probe_candidate(target)
        from ouroboros.opencode_go import go_chat_headers

        if headers := go_chat_headers(target):
            candidate["extra_headers"] = headers
        provider = str(target.get("provider") or "")
        if provider == "cloudru":
            target["_cloudru_test_price_settings"] = {
                "OUROBOROS_RUB_USD_RATE": settings.get("OUROBOROS_RUB_USD_RATE", ""),
            }

        if provider == "openai-compatible":
            from ouroboros.llm_ollama import OllamaProgramChanged, chat_ollama, is_ollama
            target["settings_test"] = True
            if is_ollama(target, before_send=True):
                try:
                    with (_probe_scope("provider_test"), owner_action_calls(),
                          model_call_scope(model, test_timeout=timeout)):
                        chat_ollama(target, candidate["messages"], None, "none", PROVIDER_TEST_MAX_TOKENS, "auto",
                                    timeout=timeout, window=client.configured_window(target, settings))
                    return {"ok": True, "status_code": 200, "exception_type": ""}
                except OllamaProgramChanged:
                    pass

        if provider in {
            "openrouter", "openai", "openai-compatible", "minimax", "cloudru",
            "deepseek", "zai", "aimlapi",
        }:
            remote_client = client._new_remote_client(target)

            def send_openai(payload):
                from ouroboros.net_transport import bind_openai_headers

                scoped = bind_openai_headers(remote_client.with_options(timeout=timeout), target)
                if "input" in payload:  # the connection's Responses API
                    return scoped.responses.create(**payload)
                return scoped.chat.completions.create(**payload)

            dispatch = send_openai

        elif provider == "anthropic":
            import requests

            url = f"{str(target.get('base_url') or '').rstrip('/')}/messages"
            headers = {
                "x-api-key": str(target.get("api_key") or ""),
                "anthropic-version": "2023-06-01",
                "content-type": "application/json",
            }

            def send_anthropic(payload):
                from ouroboros.llm_attempt import processing_contract_headers
                from ouroboros.net_transport import answer_hook, requests_verify_kwargs
                response = requests.post(
                    url, headers={**headers, **processing_contract_headers(target, payload)}, json=payload, timeout=float(timeout),
                    hooks=answer_hook(follows_redirects=True), **requests_verify_kwargs(),
                )
                response.raise_for_status()
                return response

            dispatch = send_anthropic

        elif provider == "gigachat":
            # The target's token was settled above, so the library never imports a different
            # GIGACHAT_ACCESS_TOKEN behind it: a stale inherited token would make its auth
            # wrapper resend once after 401 even when transport retries are disabled.
            remote_client = client._new_gigachat_client(target, timeout=timeout, max_retries=0)

            def send_gigachat(payload):
                from ouroboros.llm_gigachat import observe_model_posts

                return observe_model_posts(remote_client).chat(payload)

            dispatch = send_gigachat

        else:
            raise ValueError("unsupported provider route")

        from ouroboros.kimi_code import is_kimi_code, is_kimi_profile

        gateway = GATEWAYS.get(target.get("profile")) if provider == "openai-compatible" else None
        if is_kimi_profile(target) or gateway:
            physical = dispatch

            def dispatch(payload):
                tested.append(str(payload.get("model") or ""))
                return physical(payload)

        with owner_action_calls():
            response, candidate = _send_probe(target, candidate, dispatch, modes, timeout=timeout)
        responses = "input" in candidate
        expected = target["resolved_model"] if is_kimi_profile(target) else ""
        hopscotch_glm = zai_dialect(target)
        # The ordinary envelope check accepts a message object even at the short probe's token cutoff.
        if gateway and _gateway_completion_failed(_plain(response)):
            raise ProbeToolTestFailed(f"{gateway[0]} reported a failed completion")
        if not _valid_completion_envelope(response, provider, responses=responses, expected_model=expected,
                                          require_generated_text=hopscotch_glm):
            if expected:
                service = "Kimi Code" if is_kimi_code(target) else "Kimi Open Platform"
                payload = _plain(response)
                if _response_failed(payload):
                    raise ProbeToolTestFailed(f"{service} reported a failed completion")
                reported = payload.get("model") if isinstance(payload, dict) else None
                if reported != expected:
                    label = _model_label(reported, target)
                    raise ProbeToolTestFailed(f"{service} returned a different model: {label}" if label else
                                              f"{service} did not confirm the chosen model")
                raise ProbeToolTestFailed(f"The chosen {service} model returned no completion text or reasoning")
            if hopscotch_glm:
                raise ProbeToolTestFailed("Hopscotch returned no usable completion text or reasoning")
            raise ProbeEnvelopeError("provider returned no completion envelope")
        if "tools" in candidate and (reason := _tool_test_result(_plain(response), responses)):
            raise ProbeToolTestFailed(reason)
        return {
            "ok": True,
            "status_code": 200,
            "exception_type": "",
            **modes,
            **_route_facts(target),
            **_tested_model(tested, target),
        }
    except Exception as exc:
        failure = controlled_probe_error(exc, target, earlier_send="applied" in modes)
        return {**failure, **modes, **_route_facts(target, exc),
                **_tested_model(tested, target)}
    finally:
        close = getattr(remote_client, "close", None)
        if callable(close):
            try:
                close()
            except Exception:
                pass


__all__ = [
    "PROVIDER_TEST_MAX_TOKENS",
    "PROVIDER_TEST_PROMPT",
    "accounted_one_shot",
    "controlled_probe_error",
    "probe_provider_readiness",
]


def upstream_transport_reachable(llm: Any, model: str, *, timeout: float, use_local: bool = False,
                                 model_role: str = "main", account_override: Optional[str] = None,
                                 observed_after: Optional[float] = None, expected_route: Optional[dict] = None) -> dict:
    """Non-generating observation of the selected upstream, never a paid probe."""
    import logging
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.utils import utc_now_iso
    from ouroboros.provider_models import claudexor_engine_kwargs, parse_claudexor_model, provider_for_model
    from ouroboros.loopback_http import is_loopback_base_url
    try:
        if use_local:
            from ouroboros.server_window import owned_local_server_ready
            if owned_local_server_ready(timeout=min(float(timeout), float(llm._no_proxy_timeout(timeout).connect))):
                return {"kind": "local_model_server", "program": "llama-cpp-python",
                        "model": "local-model", "observed_at": utc_now_iso()}
            return {}
        if provider_for_model(model, use_local=False) == "claudexor":
            from ouroboros.llm_claudexor import catalog_admits_model, model_catalog
            from ouroboros.model_slots import MODEL_ACCOUNTS_KEY, model_role_option
            source, native_model = parse_claudexor_model(model)
            account = (model_role_option(MODEL_ACCOUNTS_KEY, model_role, model=model, use_local=False)
                       if account_override is None else account_override)
            effective = expected_route or {}
            effective_profile = effective.get("credentialProfileId")
            if (effective.get("source", source) != source
                    or effective.get("model") not in (None, native_model)
                    or (account and effective_profile and account != effective_profile)):
                return {}
            account = account or effective_profile
            started = time.time() if observed_after is None else observed_after
            catalog = model_catalog(source, account or None, requested_model=native_model,
                                    timeout_sec=timeout, **claudexor_engine_kwargs(model))
            observed = parse_deadline_ts(catalog.get("observedAt"))
            # The existing model catalog owner performs fresh upstream discovery.
            # Old/cache-only metadata cannot establish recovery from this outage.
            if (catalog.get("source") == source and catalog.get("provenance") == "provider_http"
                    and observed and observed.timestamp() >= started
                    and (not account or catalog.get("credentialProfileId") == account)
                    and (not effective.get("accountFingerprint")
                         or catalog.get("accountFingerprint") == effective["accountFingerprint"])
                    and catalog_admits_model(catalog, native_model)):
                return {"kind": "upstream_catalog", "source": source,
                        "observed_at": catalog["observedAt"], "provenance": catalog["provenance"],
                        "credential_profile_id": catalog.get("credentialProfileId"),
                        "account_fingerprint": catalog.get("accountFingerprint")}
            return {}
        target = llm._resolve_remote_target(model)
        url = str(target.get("base_url") or "")
        if not url:
            return {}
        loopback = is_loopback_base_url(url)
        if loopback and (target.get("provider") != "openai-compatible" or not target.get("resolved_model")
                         or not (target.get("api_key") or target.get("keyless"))):
            return {}
        import httpx
        # Metadata carries no cognitive in-flight lease. Reuse the ordinary
        # connection allowance for every HEAD phase, not the LLM read window.
        timeout = min(float(timeout), float(llm._no_proxy_timeout(timeout).connect))
        from ouroboros.net_transport import model_read_client_options
        from ouroboros.opencode_go import go_client_headers
        # The send's way, but a plaintext question goes past the proxy, which could answer it for the server.
        with httpx.Client(timeout=timeout, follow_redirects=False, mounts={"http://": None},
                          **model_read_client_options(target)) as client:
            from ouroboros.llm_ollama import _gate
            known_ollama = _gate(target, before_send=False) is True
            if loopback or known_ollama:
                from ouroboros.server_window import compatible_local_server_ready, ollama_server_ready
                allow_other = loopback and not known_ollama
                until = time.monotonic() + timeout
                ready = ollama_server_ready(target, client, unnamed_on_absence=allow_other)
                if ready:
                    program = "ollama"
                elif ready is None and allow_other:
                    program = compatible_local_server_ready(target, client, until=until)
                else:
                    program = ""
                if program:
                    return {"kind": "local_model_server", "program": program, "model": target["resolved_model"],
                            "observed_at": utc_now_iso()}
                if ready is False or loopback:
                    return {}
            response = client.head(url, headers=target.get("default_headers") if target.get("profile")
                                   else go_client_headers(target.get("provider"), url))
        # An upstream HTTP refusal still proves connectivity. A gateway/server
        # outage does not. This says nothing about the old generation's outcome.
        if 200 <= response.status_code < 500:
            return {"kind": "upstream_http", "status_code": response.status_code,
                    "observed_at": utc_now_iso()}
    except Exception as error:
        logging.getLogger(__name__).debug("upstream transport still unavailable (%s)", type(error).__name__)
    return {}
