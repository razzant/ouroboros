"""The recovery ladder: what a failed or poisoned send is retried as.

Both drivers (sync and async) own the retry order for exceptions and HTTP 200
body errors: router re-ask, cache and optional parameter repair, reasoning
and endpoint unpinning, same-model rerouting. A rejected tool batch is a
terminal reply, never a request-shape refusal.
"""


from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import time
from dataclasses import replace
from functools import cache, partial
from typing import Any, Dict, Optional

from ouroboros._usage_response import (
    _PYDANTIC_LOC, _plain, failed_chat_completion, provider_body_error, refusal_body_conflicts,
    refusal_failure_payload, stamp_physical_timing,
)
from ouroboros.request_wire_contract import physical_candidate_sha256
from ouroboros.request_wire_receipts import message_reasoning_content_holders
from ouroboros.request_wire_prework import raised_retry_conflicts, returned_retry_conflicts
from ouroboros.llm_ollama import forget_rejection, limit_compatible_send
from ouroboros.local_role_order import (
    body_refusal, note_accepted, note_accepted_async, ordinary_accepted, remember_alternating, role_order_refused,
    role_order_retry, role_order_unlearned,
)

from ouroboros.llm_attempt import (
    _attempt_request,
    _candidate_before_dispatch,
    _execute_candidate,
    _execute_candidate_async,
    _finalized_chat_candidate, _finalized_chat_candidate_async,
    _wire_surface, reseal_ordinary_chat_before_reservation,
    _is_http_status,
    _is_provider_policy_refusal,
    is_size_refusal,
    reply_reserve_send,
    preserve_prior_dispatch,
    ProcessingNotStarted,
    strongest_dispatch_capture,
    processing_refusal,
    reasoning_strip_retry_allowed,
    single_physical_send_active,
)
from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.pricing import openrouter_has_conditional_media
from ouroboros.pricing_catalog import pin_tariff
from ouroboros.llm_stream import ProviderStreamError, consume_stream, consume_stream_async
from ouroboros.zai_chat import answered_echo_retry, reject_interrupted_json
from ouroboros.openai_responses import responses_route
from ouroboros.openai_responses_custody import EXCHANGE_TARGET_KEY, REPLAYED_TARGET_KEY, replay_exposure
from ouroboros.qwencloud import mark_qwencloud_attempt
from ouroboros.kimi_code import mark_attempt as mark_kimi_attempt
from ouroboros.transport_custody import (ProviderNotDispatched, is_processing_refusal, returned_refusal_conflicts,
                                         standard_retry_send, stream_answered)
from ouroboros.reasoning_artifacts import (
    note_replay_omission, note_zai_replay_omission,
    pop_reasoning_pin_note,
    pop_replay_omission,
    transcript_has_sealed_reasoning,
)
from ouroboros.request_wire_recovery import (
    note_wire_send_failed,
    note_wire_send_succeeded,
    plan_next_wire_retry,
    request_wire_scoped,
)
from ouroboros.serving_preferences import mind_layer_shed_kwargs, record_mind_layer_shed_result
from ouroboros.usage_accounting import UsageAccountingError, last_physical_attempt_capture


# The moved warnings keep the logger identity they were emitted under.
log = logging.getLogger("ouroboros.llm")


def _note_answered_chat_omission(client, target, candidate, result, replayed, original_echo):
    if replayed or original_echo:
        body = _plain(result)
        if original_echo and not message_reasoning_content_holders(candidate):
            if answered_echo_retry(body):
                note_zai_replay_omission(target)
        elif replayed and client._provider_body_error(body) is None:
            note_replay_omission(not client._has_replayed_reasoning_metadata(candidate.get("messages") or []))


def _before_dispatch(target, candidate, request):
    if responses_route(target):
        return _candidate_before_dispatch(candidate, request, exposure=partial(
            replay_exposure, spans=tuple(target.get(REPLAYED_TARGET_KEY) or ()),
            canonical_spans=tuple(target.get(EXCHANGE_TARGET_KEY) or ())))
    return _candidate_before_dispatch(candidate, request)


def _retryable_body_error(client: Any, body: Any, response: Any) -> Optional[Dict[str, Any]]:
    error = client._provider_body_error(body)
    if error and (is_size_refusal(body) or returned_retry_conflicts(body, response, last_physical_attempt_capture())
                  or (error.get("code") == 402 or "_stream_receipt" in body) and returned_refusal_conflicts(
                      last_physical_attempt_capture(), body, error.get("code"))):
        return None
    return error


def _rediscovers_on_failure(driver: Any) -> Any:
    """A failed compatible send may mean another program now serves its address: the
    next send asks again whether it is Ollama (``llm_ollama.forget_rejection``)."""
    import functools
    import inspect

    # The driver's keyword-only options pass through unchanged: the search legs send ``search_server_tool``.
    if inspect.iscoroutinefunction(driver):
        @functools.wraps(driver)
        async def driven_async(self: Any, create_fn: Any, kwargs: Any, target: Any, **options: Any) -> Any:
            try:
                return await driver(self, create_fn, kwargs, target, **options)
            except Exception as error:
                forget_rejection(target, error)
                raise
        return driven_async

    @functools.wraps(driver)
    def driven(self: Any, create_fn: Any, kwargs: Any, target: Any, **options: Any) -> Any:
        try:
            return driver(self, create_fn, kwargs, target, **options)
        except Exception as error:
            forget_rejection(target, error)
            raise
    return driven


def _plan_returned_wire_repair(client, response, candidate, sent, target):
    body = _plain(response)
    # Size is stated by the whole reply; the rejected field still belongs to the error node.
    if not (error := client._provider_body_error(body)) or is_size_refusal(body):
        return None
    strict = cache(lambda: _retryable_body_error(client, body, response) is None)
    return (client._retry_without_prompt_cache_parameter(sent, target, error, response_body=body, prework_conflict=strict)
            or plan_next_wire_retry(candidate, error=error, body_error=True, target=target, envelope=response,
                                    response_body=body, prework_conflict=strict))


def _check_received_error(client, response, request, target, candidate, *, account_received: bool = False):
    """Adapt a returned body error to the same physical failure as an SDK exception. Only an uncontradicted refusal
    proves no work. A contradicted one stays a failure on a chat send; a search leg (``account_received``) keeps it
    as the reply it received, so its own attempt row and its one usage event carry what that reply reported."""
    tier = request.submitted_processing_mode in {"priority", "flex", "fast", "ultrafast"}
    zai_json = request.provider == "zai" and not candidate.get("stream")
    body = _plain(response) if tier or zai_json else None
    if zai_json and isinstance(body, dict):
        reject_interrupted_json(body, response, getattr(last_physical_attempt_capture(), "attempt_id", ""))
    if tier and (native := client._provider_body_error(body)):
        error = RuntimeError(str(native.get("message") or "Provider refused the submitted processing tier"))
        error.status_code, error.body = native.get("status_code", native.get("code")), body
        error.response, error.response_body_error = response, True
        refusal = processing_refusal(target, candidate, error)
        if refusal is not error:
            raise refusal from error
        if is_processing_refusal(error) and not account_received:
            raise error


def _with_tariff(request, target: Dict[str, Any], candidate: Dict[str, Any]):
    """The request with the selected key's price evidence pinned before reservation (DeepSeek only; else no I/O),
    merged into what it already carries. The input kind is a fact of the final candidate, never its content: text
    alone when every message holds a string or text parts (an image, audio or file part is not text)."""
    if target.get("provider") != "deepseek":
        return request
    text_only = all(isinstance(message, dict) and (
        message.get("content") is None or isinstance(message.get("content"), str)
        or (isinstance(message["content"], list)
            and all(isinstance(part, dict) and part.get("type") == "text" for part in message["content"])))
        for message in candidate.get("messages") or [])
    pinned = pin_tariff(target, text_only=text_only and "input" not in candidate)
    return replace(request, cost_evidence={**(request.cost_evidence or {}), **pinned}) if pinned else request


class _RecoveryLadderMixin:
    """Provider-failure classification, one-shot repairs and the send drivers."""

    @staticmethod
    def _retry_without_prompt_cache_parameter(
        payload: Dict[str, Any],
        target: Dict[str, Any],
        error: BaseException | Dict[str, Any], *, response_body=None, prework_conflict=None,
    ) -> Optional[Dict[str, Any]]:
        """Remove a refused cache parameter from the last send; the remaining rungs read that copy."""
        from ouroboros.request_wire_recovery import (
            _CAPABILITY_REJECTION_MARKERS, _shape_refusal, _unknown_field_path, _value_implicated,
            rebind_registered_source,
        )
        from ouroboros.request_wire_refusal import read_wire_rejection

        raised = isinstance(error, BaseException)
        if is_size_refusal(error) or raised and (_is_provider_policy_refusal(error) or is_processing_refusal(error)):
            return None

        provider = str(target.get("provider") or "").strip().lower()
        extra_body = payload.get("extra_body")
        param = ""
        if provider == "openai" and "prompt_cache_key" in payload:
            param = "prompt_cache_key"
        elif (
            bool(target.get("supports_openrouter_extensions"))
            and isinstance(extra_body, dict)
            and "session_id" in extra_body
        ):
            param = "session_id"
        elif (
            provider == "openai-compatible"
            and isinstance(extra_body, dict)
            and "cache" in extra_body
        ):
            param = "cache"
        if not param:
            return None

        evidence = read_wire_rejection(error, response_body=response_body)
        text = evidence.message
        unknown = _unknown_field_path(text)
        allowed_paths = {param} if param == "prompt_cache_key" else {param, f"extra_body.{param}"}
        typed = evidence.typed_param.removeprefix("body.")
        if ((param not in text and not typed) or (typed and typed not in allowed_paths)
                or (unknown and unknown not in allowed_paths)
                or (not unknown and _value_implicated(evidence, text)
                    and not any(marker in text for marker in ("extra_forbidden", "extra inputs")))):
            return None
        if param == "cache":
            import re

            if not (typed or unknown) and not re.search(
                r"(?:^|[\s,(\[{])(?:extra_body\.)?cache(?=\s*[:=])"
                r"|\b(?:parameter|field|property|argument|supplied)[\s:=]+['\"`]?cache\b(?![_-])"
                r"|['\"`](?:extra_body\.)?cache['\"`]\s*(?:is\s+not|not\s+supported|not\s+permitted|unknown|unexpected|was\s+unexpected|unrecognized|extra|invalid)",
                text,
            ):
                return None
        cache_refusals = (*_CAPABILITY_REJECTION_MARKERS, "unknown field", "unexpected keyword",
                          "unexpected field", "additional properties")
        if not any(marker in text for marker in cache_refusals):
            return None
        capture = getattr(error, "physical_attempt_capture", None)
        if capture is not None and capture.candidate_raw_sha256 != physical_candidate_sha256(payload):
            return None
        if ((evidence.status is not None or capture is not None or not raised) and not _shape_refusal(evidence)
                or (raised_retry_conflicts(error, evidence.status) if raised else prework_conflict and prework_conflict())):
            return None

        def drop(candidate):
            if param == "prompt_cache_key":
                candidate.pop(param, None)
            elif isinstance(extra := candidate.get("extra_body"), dict):
                extra.pop(param, None)
                if not extra:
                    candidate.pop("extra_body")
            return candidate
        log.warning(
            "Retrying %s once without unsupported cache parameter %s",
            str(target.get("usage_model") or target.get("resolved_model") or "(unknown model)"),
            param,
        )
        return rebind_registered_source(payload, drop, keep_projection=True) or drop(copy.deepcopy(payload))

    @classmethod
    def _router_reask_kwargs(
        cls,
        target: Dict[str, Any],
        payload: Dict[str, Any],
        *,
        failure: Optional[BaseException] = None,
        response: Any = None,
    ) -> Optional[Dict[str, Any]]:
        """Re-ask OpenRouter once without fallbacks when its final status is its own.

        After failover OpenRouter answers with its LAST error, which can be its own verdict
        on a fallback the caller never needed (a credit check on paid shared capacity after
        every upstream refused the prompt as too long). Its opt-in receipt
        (``X-OpenRouter-Metadata``) lists the upstream attempts' providers and statuses, never
        their text: a final status absent from them came from no upstream. Before any model
        output, one re-send with ``provider.allow_fallbacks=False`` and ``provider.only`` = the
        attempted providers (the receipt's names, which ``only`` accepts; all other routing kept)
        makes an upstream's own error the final one, for the classifier and size recovery, or
        returns its answer as this call's answer. Without ``only`` the router picks one endpoint
        of its own, which can be paid shared capacity (probe 2026-10-26: one Amazon Bedrock
        attempt instead of the thirteen BYOK Anthropic keys), so a missing credit masks it again.
        """
        if str(target.get("provider") or "") != "openrouter":
            return None
        from ouroboros._usage_response import provider_answer
        from ouroboros.failure_classification import raised_refusal_conflicts
        from ouroboros.route_health import provider_content_refusal

        stream = isinstance(failure, ProviderStreamError)
        if failure is not None and (_is_provider_policy_refusal(failure) or isinstance(failure, ProviderNotDispatched)
                or is_processing_refusal(failure) or (getattr(failure, "stream_incomplete", False) and not stream)):
            return None
        body = _plain(response) if failure is None else refusal_failure_payload(failure)
        if not isinstance(body, dict) or not isinstance(receipt := body.get("openrouter_metadata"), dict):
            return None
        # For this rung only, ignore the selection/attempt facts, never money in that same receipt.
        verdict = {**body, "openrouter_metadata": {
            key: value for key, value in receipt.items() if key not in {"attempt", "attempts", "endpoints"}}}
        if failure is None:
            status = (cls._provider_body_error(verdict) or {}).get("code")
            if returned_refusal_conflicts(last_physical_attempt_capture(), verdict, status):
                return None
        else:
            status = None if getattr(failure, "stream_rejected", False) else getattr(failure, "status_code", None)
            if raised_refusal_conflicts(failure, status, payload=verdict):
                return None
        if status == 403 and provider_content_refusal(provider_answer(body), status):
            return None  # A final policy stop is not an upstream-routing differential.
        attempts = receipt.get("attempts")
        rows = [row for row in (attempts if isinstance(attempts, list) else []) if isinstance(row, dict)]
        statuses = {row.get("status") for row in rows if type(row.get("status")) is int}
        if not statuses or type(status) is not int or status in statuses:
            return None
        providers = list(dict.fromkeys(row["provider"].strip() for row in rows
                                       if isinstance(row.get("provider"), str) and row["provider"].strip()))
        extra = payload.get("extra_body", {})
        routing = extra.get("provider", {}) if isinstance(extra, dict) else None
        if not isinstance(routing, dict) or routing.get("allow_fallbacks") is False:
            return None  # fallbacks already forbidden, or a carrier shape this rung does not rewrite
        incumbent_only = routing.get("only")
        if isinstance(incumbent_only, list) and incumbent_only:
            from ouroboros.openrouter_routing import intersect_provider_selectors
            from ouroboros.pricing import _read_endpoint_catalog

            route_model = str(target.get("usage_model") or target.get("resolved_model") or "")
            cat = _read_endpoint_catalog(route_model, allow_live_fetch=False) if route_model else None
            narrowed = (
                intersect_provider_selectors(incumbent_only, providers, catalog=cat if isinstance(cat, dict) else None)
                if providers else list(incumbent_only)
            )
            if not narrowed:
                return None  # do not widen an exact incumbent 'only' outside its authorized pool
            only_for_reask = narrowed
        else:
            only_for_reask = providers
        retry_payload = copy.deepcopy(payload)
        retry_routing = retry_payload.setdefault("extra_body", {}).setdefault("provider", {})
        retry_routing.update({"allow_fallbacks": False, **({"only": only_for_reask} if only_for_reask else {})})
        log.warning(
            "OpenRouter final status %s is not among its upstream attempts' statuses %s; "
            "re-asking %s once on %s without provider fallbacks",
            status, sorted(statuses),
            str(target.get("usage_model") or target.get("resolved_model") or "(unknown model)"),
            ", ".join(only_for_reask) or "its own choice of provider",
        )
        return retry_payload

    _is_http_status = staticmethod(_is_http_status)

    def _openrouter_signature_retry_kwargs(
        self,
        target: Dict[str, Any],
        kwargs: Dict[str, Any],
        exc: Exception,
        sent: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Strip replayed reasoning once for a non-overflow OpenRouter 400."""
        if (not target.get("supports_openrouter_extensions")
                or not self._has_replayed_reasoning_metadata(kwargs.get("messages") or [])
                or not reasoning_strip_retry_allowed(exc, sent)):
            return None
        from ouroboros._usage_response import provider_answer
        from ouroboros.context_budget import cited_declared_limit
        from ouroboros.loop_llm_call import classify_llm_exception
        from ouroboros.openrouter_attribution import is_public_openrouter_api
        from ouroboros.pricing import declared_token_limits
        allowance = kwargs if sent is None else sent
        reply = int(allowance.get("max_completion_tokens") or allowance.get("max_tokens") or 0)
        model = str(target.get("usage_model") or kwargs.get("model") or target.get("resolved_model") or "")
        if (model and is_public_openrouter_api(target.get("base_url")) and classify_llm_exception(exc).untyped
                and cited_declared_limit(provider_answer(exc).said, reply, lambda: declared_token_limits("openrouter", model))):
            return None
        retry_kwargs = self._reroute_same_model_kwargs(target, kwargs)
        if retry_kwargs is not None:
            log.warning("OpenRouter 400: retrying once without the replayed reasoning")
        return retry_kwargs

    @staticmethod
    def _rotate_openrouter_session_affinity(
        payload: Dict[str, Any], target: Optional[Dict[str, Any]] = None,
    ) -> None:
        """A deliberate endpoint reroute must not reuse its sticky session key."""
        extra_body = payload.get("extra_body")
        if not isinstance(extra_body, dict) or not extra_body.get("session_id"):
            return
        previous = str((target.get("openrouter_session_base") if isinstance(target, dict) else None)
                       or extra_body["session_id"])
        digest = hashlib.sha256(
            f"{previous}\0reroute\0{time.time_ns()}".encode("utf-8")
        ).hexdigest()[:32]
        rotated = f"ouroboros-session-{digest}"
        if isinstance(target, dict) and target.get("openrouter_session_base"):
            from ouroboros.openrouter_attribution import seal_openrouter_session_id
            # target is freshly resolved per chat() call; keeping the rotated base ensures any
            # subsequent tier rebind on this rerouted attempt preserves the rotated session.
            target["openrouter_session_base"] = rotated
            seal_openrouter_session_id(target, payload)
        else:
            extra_body["session_id"] = rotated

    def _reroute_same_model_kwargs(
        self,
        target: Dict[str, Any],
        kwargs: Dict[str, Any],
        *,
        allow_portable_reasoning: bool = False,
    ) -> Optional[Dict[str, Any]]:
        """Same-model reroute: strip replayed reasoning metadata and drop the
        provider pin (``allow_fallbacks=false``, set only to preserve reasoning
        continuity) so OpenRouter can route to a HEALTHY endpoint of the SAME
        model. Shared by the 400 signature-rejection path and the transient
        200-body provider-error path. Returns None when no replayed reasoning is
        present (nothing to strip / no continuity pin to drop — default routing can
        already fall back across endpoints). NEVER switches model — only endpoint.

        ``allow_portable_reasoning`` (set ONLY by the transient body-error path): when the
        replayed artifact is NOT sealed (``transcript_has_sealed_reasoning`` — readable
        text/summary, or an opaque form vouched by the signed-portable roster) it survives
        the same-model sibling-provider switch, so PRESERVE it (retry the same payload and
        let OpenRouter route to a healthy endpoint) rather than needlessly dropping
        continuity on the very rate-limit path the failover exists for. The 400
        signature-REJECTION path never sets this: a 400 means the artifact WAS rejected,
        so it must strip regardless of shape. This is the SAME predicate as the proactive
        dispatch pin — one artifact-shape truth for both directions (the pre-#468
        openai/* carve-out here is now absorbed by the roster, which excludes openai/*)."""
        if not target.get("supports_openrouter_extensions"):
            return None
        messages = kwargs.get("messages")
        if not isinstance(messages, list) or not self._has_replayed_reasoning_metadata(messages):
            return None
        model_id = str(kwargs.get("model") or "").strip().lstrip("~")
        preserve_reasoning = (
            allow_portable_reasoning
            and not transcript_has_sealed_reasoning(messages, model_id)
        )
        if preserve_reasoning:
            retry_kwargs = copy.deepcopy(kwargs)
            self._rotate_openrouter_session_affinity(retry_kwargs, target)
            return retry_kwargs
        retry_kwargs = copy.deepcopy(kwargs)
        retry_kwargs["messages"] = self._strip_openrouter_roundtrip_metadata(messages)
        if not self._has_replayed_reasoning_metadata(retry_kwargs["messages"]):
            extra_body = retry_kwargs.get("extra_body")
            if isinstance(extra_body, dict) and isinstance(extra_body.get("provider"), dict):
                # Keep THIS attempt's authorized selectors/ranking intact so concurrent standing edits
                # cannot redirect the retry to an unauthorized pool or combine order + sort; drop ONLY
                # the host-synthesized sealed-reasoning allow_fallbacks=False pin, and only where this
                # attempt's own composition shows the pin alone held it: a layer that asked it too keeps
                # it, and policy read now never relaxes it (#4951).
                repaired = copy.deepcopy(extra_body["provider"])
                held_by = (target.get("_routing_provenance") or {}) if isinstance(target, dict) else {}
                if repaired.get("allow_fallbacks") is False and held_by.get("allow_fallbacks") == "host_pin":
                    repaired.pop("allow_fallbacks", None)
                if repaired:
                    extra_body["provider"] = repaired
                else:
                    extra_body.pop("provider", None)
                if not extra_body:
                    retry_kwargs.pop("extra_body", None)
        self._rotate_openrouter_session_affinity(retry_kwargs, target)
        return retry_kwargs

    _provider_body_error = staticmethod(provider_body_error)

    @staticmethod
    def _is_transient_body_error(err: Dict[str, Any]) -> bool:
        """Transient body-error = worth a same-model reroute/retry (rate limit,
        overload, upstream 5xx/timeout). Permanent client errors
        (auth/quota/bad-request) are not — they must surface unchanged."""
        try:
            code = int(err.get("code"))
        except (TypeError, ValueError):
            code = 0
        if code in (408, 409, 425, 429, 500, 502, 503, 504, 522, 524, 529):
            return True
        message = str(err.get("message") or "")
        if match := _PYDANTIC_LOC.match(message):
            message = " ".join((match["msg"] or "").split())
        text = message.lower()
        return any(marker in text for marker in ("rate limit", "too many requests", "overloaded", "temporarily",
                                                 "timeout", "timed out", "unavailable", "try again", "capacity"))

    def _reroute_kwargs_for_body_error(
        self,
        resp: Any,
        kwargs: Dict[str, Any],
        target: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """If an HTTP-200 response actually carries a TRANSIENT provider
        body-error, return same-model reroute kwargs (provider unpinned; reasoning
        continuity preserved when the replayed artifact is not sealed, dropped
        otherwise); None when not applicable."""
        try:
            resp_dict = resp.model_dump()
        except Exception:
            return None
        err = _retryable_body_error(self, resp_dict, resp)
        if not err or not self._is_transient_body_error(err):
            return None
        reroute = self._reroute_same_model_kwargs(
            target, kwargs, allow_portable_reasoning=True
        )
        if reroute is None:
            return None
        log.warning(
            "OpenRouter same-model reroute after transient provider body-error "
            "(code=%s); reasoning_continuity_%s",
            err.get("code"),
            "preserved"
            if self._has_replayed_reasoning_metadata(reroute.get("messages") or [])
            else "dropped",
        )
        return reroute

    def _strip_kwargs_for_encrypted_body_error(
        self,
        resp: Any,
        kwargs: Dict[str, Any],
        target: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """Strip replayed encrypted reasoning for a non-overflow body 400."""
        try:
            resp_dict = resp.model_dump()
        except Exception:
            return None
        body_err = _retryable_body_error(self, resp_dict, resp)
        if not body_err:
            return None
        try:
            code = int(body_err.get("code") or 0)
        except (TypeError, ValueError):
            code = 0
        if code != 400:
            return None
        if "encrypted content" not in str(body_err.get("message") or "").lower() or refusal_body_conflicts(resp_dict, code):
            return None
        stripped = self._reroute_same_model_kwargs(target, kwargs)
        if stripped is not None:
            log.warning(
                "OpenRouter strip-and-retry after encrypted-reasoning body error (code=400)"
            )
        return stripped

    @request_wire_scoped
    @_rediscovers_on_failure
    def _create_chat_completion_with_retries(
        self,
        create_fn: Any,
        kwargs: Dict[str, Any],
        target: Dict[str, Any],
        *,
        search_server_tool: bool = False,
    ) -> Any:
        kwargs = dict(kwargs)  # keep this ladder's narrowed send local
        # Discard a prior aborted ladder's pin note and omission fact.
        pop_reasoning_pin_note()
        pop_replay_omission()
        replayed = (target.get("supports_openrouter_extensions") and target.get("provider") != "zai"
                    and self._has_replayed_reasoning_metadata(kwargs.get("messages") or []))
        original_echo = None if target.get("provider") == "zai" else False
        transport_timeout = kwargs.get("timeout")
        prior_capture = None
        sent: list = [None]  # the physical copy the last send carried: a strict template's refusal reads its turns

        @reseal_ordinary_chat_before_reservation(target)
        def _send_once(candidate: Dict[str, Any], *, openrouter_catalog=None) -> Any:
            nonlocal prior_capture, original_echo
            candidate = sent[0] = _finalized_chat_candidate(target, candidate, _wire_surface(target), openrouter_catalog=openrouter_catalog)
            if original_echo is None:
                original_echo = bool(message_reasoning_content_holders(candidate))
            request = _with_tariff(_attempt_request(target, candidate), target, candidate)

            def dispatch():
                timeout = physical_dispatch_timeout(transport_timeout)
                t_dispatch = time.monotonic()
                try:
                    response = create_fn(**candidate, **({"timeout": timeout} if timeout is not None else {}))
                    if candidate.get("stream"):
                        response = consume_stream(stream_answered(response), expected_choices=candidate.get("n", 1),
                                                  responses=responses_route(target), opencode_go=request.opencode_go,
                                                  started_mono=t_dispatch)
                    else:
                        stamp_physical_timing(response, t_dispatch)
                except Exception as error:
                    if search_server_tool:
                        refusal_failure_payload(error)  # Retain charges on non-tier search failures too.
                    refusal = processing_refusal(target, candidate, error)
                    mark_kimi_attempt(refusal, target)  # the same profile verdict reaches Accounts and the caller
                    stamp_physical_timing(refusal, t_dispatch)  # a raised send's measured time rides its error
                    if refusal is error:
                        raise
                    raise refusal from error
                _check_received_error(self, response, request, target, candidate, account_received=search_server_tool)
                return response

            try:
                result = _execute_candidate(
                    request,
                    limit_compatible_send(target, dispatch, self._resolve_remote_target, request=request),
                    _before_dispatch(target, candidate, request),
                )
                note_wire_send_succeeded(
                    last_physical_attempt_capture(), target, prompt_cache_ttl=request.prompt_cache_ttl,
                    unpriced_add_on=request.unpriced_add_on or (
                        request.provider == "openrouter" and request.has_nontext_input and openrouter_has_conditional_media(request.model)),
                    has_nontext_input=request.has_nontext_input,
                )
                note_accepted(target, candidate, result)  # a local route's answer disproves its display facts
                prior_capture = strongest_dispatch_capture(prior_capture, last_physical_attempt_capture())
                self._stage_reasoning_pin_disclosure(candidate)
                _note_answered_chat_omission(self, target, candidate, result, replayed, original_echo)
                ordinary_accepted(target, "/v1", candidate, result)  # a strict route's record ends (``local_role_order``)
                return result
            except UsageAccountingError as exc:
                # Admission failure cannot leave its disclosure for a later call.
                self._pop_effort_clamp_disclosure()
                note_wire_send_failed()
                preserve_prior_dispatch(exc, prior_capture)
                raise
            except Exception as exc:
                prior_capture = strongest_dispatch_capture(prior_capture, getattr(exc, "physical_attempt_capture", None))
                mark_qwencloud_attempt(exc, target)  # its answer read by QwenCloud's own reference, this send's alone
                note_wire_send_failed()
                raise

        _send = reply_reserve_send(target, _send_once, lambda: sent[0], enabled=not search_server_tool)
        def _recover_existing(
            candidate: Dict[str, Any],
            *,
            failure: Optional[Exception] = None,
            response: Any = None,
        ) -> Any:
            """One bounded exception/body state machine, then signature recovery, then the turn order a strict
            chat template accepts (``local_role_order``: one send of the alternating copy per call)."""
            try:
                current_candidate, current_failure, current_response = candidate, failure, response
                signature_used, role_order, shed_info = False, None, None
                for _ in range(8):
                    role_send, shed_send, standard = False, False, False
                    if current_failure is None:
                        retry_kwargs = _plan_returned_wire_repair(self, current_response, current_candidate, sent[0], target)
                        if retry_kwargs is None and shed_info is None:
                            if shed := mind_layer_shed_kwargs(target, current_candidate, response=current_response, rotate_affinity=self._rotate_openrouter_session_affinity):
                                retry_kwargs, shed_info, shed_send = shed[0], shed[1], True
                        if retry_kwargs is None:
                            return current_response
                    else:
                        # A typed refusal is permanent by class (D09): no rung may re-attempt the refused call.
                        if _is_provider_policy_refusal(current_failure):
                            raise current_failure
                        retry_kwargs = (self._retry_without_prompt_cache_parameter(sent[0] or current_candidate, target, current_failure)
                                        or plan_next_wire_retry(current_candidate, error=current_failure, target=target))
                        standard = retry_kwargs is not None and is_processing_refusal(current_failure)
                        if retry_kwargs is None and not signature_used:
                            retry_kwargs = self._openrouter_signature_retry_kwargs(target, current_candidate, current_failure, sent[0])
                            signature_used = retry_kwargs is not None
                        if retry_kwargs is None and role_order is None:
                            retry_kwargs = role_order_retry(target, sent[0], current_candidate, current_failure)
                            role_order, role_send = (current_failure, True) if retry_kwargs is not None else (None, False)
                        if retry_kwargs is None and shed_info is None:
                            if shed := mind_layer_shed_kwargs(target, current_candidate, failure=current_failure, rotate_affinity=self._rotate_openrouter_session_affinity):
                                retry_kwargs, shed_info, shed_send = shed[0], shed[1], True
                        if retry_kwargs is None:
                            raise current_failure
                    current_candidate = retry_kwargs
                    try:
                        with standard_retry_send(standard):
                            current_response, current_failure = _send(retry_kwargs), None
                    except UsageAccountingError:
                        raise
                    except Exception as retry_exc:
                        if role_send:
                            role_order_unlearned(target, role_order, retry_exc, sent[0])
                        current_failure, current_response = retry_exc, None
                    else:
                        # An error body or an error finish answering the alternating copy is its refusal in another form.
                        body = _plain(current_response)
                        bad_resp = (refused := self._provider_body_error(body)) is not None or failed_chat_completion(body)
                        if role_send:
                            if bad_resp:
                                role_order_unlearned(target, role_order, body_refusal(current_response, refused or {}), sent[0])
                            remember_alternating(target, "/v1", role_order)
                        if shed_send and not bad_resp and shed_info is not None:
                            record_mind_layer_shed_result(target, status_code=shed_info[0], words=shed_info[1])
                if current_failure is not None:
                    raise current_failure
                return current_response
            except Exception:
                # The recovery ladder died terminally: discard any pending
                # effort-clamp note (a lane's build-time tier note) so it cannot
                # misattach to a later, unrelated response on this thread
                # (plan-review r3; lanes that never stage one would not reset it).
                self._pop_effort_clamp_disclosure()
                raise

        if single_physical_send_active() or search_server_tool:
            try:
                try:
                    return _send(kwargs)
                except ProcessingNotStarted as exc:
                    if single_physical_send_active():
                        raise
                    # Only a refusal before generation bound to this candidate permits a Standard retry.
                    standard = plan_next_wire_retry(kwargs, error=exc, target=target, processing_only=True)
                    if standard is None:
                        raise
                with standard_retry_send():
                    return _send(standard)
            except Exception as exc:
                role_order_refused(target, sent[0], exc)  # marks a one-send scope's refusal, grants nothing
                self._pop_effort_clamp_disclosure()
                raise
        try:
            resp = _send(kwargs)
        except UsageAccountingError:
            raise  # _send already discarded any pending clamp note (triad r4)
        except Exception as exc:
            # A router's own verdict is re-asked before any repair reads it.
            # A successful first cache repair still enters the existing router/body-error rails below.
            retry_kwargs = (self._router_reask_kwargs(target, kwargs, failure=exc)
                            or self._retry_without_prompt_cache_parameter(sent[0] or kwargs, target, exc))
            if retry_kwargs is not None:
                try:
                    resp = _send(retry_kwargs)
                    kwargs = retry_kwargs
                except UsageAccountingError:
                    raise
                except Exception as retry_exc:
                    return _recover_existing(
                        retry_kwargs, failure=retry_exc,
                    )
            else:
                return _recover_existing(kwargs, failure=exc)
        # The same once-only re-ask when the router's verdict is an HTTP-200 body.
        reask_kwargs = self._router_reask_kwargs(target, kwargs, response=resp)
        if reask_kwargs is not None:
            try:
                resp = _send(reask_kwargs)
                kwargs = reask_kwargs
            except UsageAccountingError:
                raise
            except Exception as exc:
                return _recover_existing(reask_kwargs, failure=exc)
        # HTTP-200 success can still carry a transient provider body-error
        # (OpenRouter passes 429/5xx through the body); reroute once to a healthy
        # endpoint of the SAME model while request kwargs are still mutable.
        reroute_kwargs = self._reroute_kwargs_for_body_error(resp, kwargs, target)
        if reroute_kwargs is not None:
            try:
                resp = _send(reroute_kwargs)
            except UsageAccountingError:
                raise
            except Exception as exc:
                if _is_provider_policy_refusal(exc) or is_processing_refusal(exc):
                    # A refused call is not a provider answer to fall back FROM.
                    self._pop_effort_clamp_disclosure()
                    raise
                return resp
            kwargs = reroute_kwargs
        # An encrypted-reasoning 400 delivered in the body (directly, or on the
        # response of the reroute above) gets the same one-shot strip-and-retry
        # as the exception path — never a permanent task-killing bad_request.
        strip_kwargs = self._strip_kwargs_for_encrypted_body_error(resp, kwargs, target)
        if strip_kwargs is not None:
            try:
                resp = _send(strip_kwargs)
                kwargs = strip_kwargs
            except UsageAccountingError:
                raise
            except Exception as exc:
                if _is_provider_policy_refusal(exc) or is_processing_refusal(exc):
                    self._pop_effort_clamp_disclosure()
                    raise
                return resp
        return _recover_existing(kwargs, response=resp)

    @request_wire_scoped
    @_rediscovers_on_failure
    async def _create_chat_completion_with_retries_async(
        self,
        create_fn: Any,
        kwargs: Dict[str, Any],
        target: Dict[str, Any],
    ) -> Any:
        # Discard a prior aborted ladder's pin note and omission fact.
        pop_reasoning_pin_note()
        pop_replay_omission()
        replayed = (target.get("supports_openrouter_extensions") and target.get("provider") != "zai"
                    and self._has_replayed_reasoning_metadata(kwargs.get("messages") or []))
        original_echo = None if target.get("provider") == "zai" else False
        transport_timeout = kwargs.get("timeout")
        prior_capture = None
        sent: list = [None]  # the physical copy the last send carried: a strict template's refusal reads its turns

        @reseal_ordinary_chat_before_reservation(target)
        async def _send(candidate: Dict[str, Any], *, openrouter_catalog=None) -> Any:
            nonlocal prior_capture, original_echo
            candidate = sent[0] = await _finalized_chat_candidate_async(target, candidate, _wire_surface(target), openrouter_catalog=openrouter_catalog)
            if original_echo is None:
                original_echo = bool(message_reasoning_content_holders(candidate))
            request = _attempt_request(target, candidate)
            if target.get("provider") == "deepseek":  # its key's balance read stays off the event loop
                request = await asyncio.to_thread(_with_tariff, request, target, candidate)

            async def dispatch():
                timeout = physical_dispatch_timeout(transport_timeout)
                t_dispatch = time.monotonic()
                try:
                    response = await create_fn(**candidate, **({"timeout": timeout} if timeout is not None else {}))
                    if candidate.get("stream"):
                        response = await consume_stream_async(stream_answered(response), expected_choices=candidate.get("n", 1),
                                                              responses=responses_route(target), opencode_go=request.opencode_go,
                                                              started_mono=t_dispatch)
                    else:
                        stamp_physical_timing(response, t_dispatch)
                except Exception as error:
                    refusal = processing_refusal(target, candidate, error)
                    mark_kimi_attempt(refusal, target)  # the same profile verdict reaches Accounts and the caller
                    stamp_physical_timing(refusal, t_dispatch)  # a raised send's measured time rides its error
                    if refusal is error:
                        raise
                    raise refusal from error
                _check_received_error(self, response, request, target, candidate)
                return response

            try:
                result = await _execute_candidate_async(
                    request,
                    limit_compatible_send(target, dispatch, self._resolve_remote_target, request=request),
                    _before_dispatch(target, candidate, request),
                )
                note_wire_send_succeeded(
                    last_physical_attempt_capture(), target, prompt_cache_ttl=request.prompt_cache_ttl,
                    unpriced_add_on=request.unpriced_add_on or (
                        request.provider == "openrouter" and request.has_nontext_input and openrouter_has_conditional_media(request.model)),
                    has_nontext_input=request.has_nontext_input,
                )
                await note_accepted_async(target, candidate, result)  # as the sync send; store work off the loop
                prior_capture = strongest_dispatch_capture(prior_capture, last_physical_attempt_capture())
                self._stage_reasoning_pin_disclosure(candidate)
                _note_answered_chat_omission(self, target, candidate, result, replayed, original_echo)
                ordinary_accepted(target, "/v1", candidate, result)  # a strict route's record ends (``local_role_order``)
                return result
            except UsageAccountingError as exc:
                # Sync-driver parity: central UAE discard (triad r4).
                self._pop_effort_clamp_disclosure()
                note_wire_send_failed()
                preserve_prior_dispatch(exc, prior_capture)
                raise
            except Exception as exc:
                prior_capture = strongest_dispatch_capture(prior_capture, getattr(exc, "physical_attempt_capture", None))
                mark_qwencloud_attempt(exc, target)  # its answer read by QwenCloud's own reference, this send's alone
                note_wire_send_failed()
                raise

        async def _recover_existing(
            candidate: Dict[str, Any],
            *,
            failure: Optional[Exception] = None,
            response: Any = None,
        ) -> Any:
            """Async twin of the bounded exception/body state machine."""
            try:
                current_candidate, current_failure, current_response = candidate, failure, response
                signature_used, role_order, shed_info = False, None, None
                for _ in range(8):
                    role_send, shed_send, standard = False, False, False
                    if current_failure is None:
                        retry_kwargs = _plan_returned_wire_repair(self, current_response, current_candidate, sent[0], target)
                        if retry_kwargs is None and shed_info is None:
                            if shed := mind_layer_shed_kwargs(target, current_candidate, response=current_response, rotate_affinity=self._rotate_openrouter_session_affinity):
                                retry_kwargs, shed_info, shed_send = shed[0], shed[1], True
                        if retry_kwargs is None:
                            return current_response
                    else:
                        # A typed refusal is permanent by class (D09): no rung may re-attempt the refused call.
                        if _is_provider_policy_refusal(current_failure):
                            raise current_failure
                        retry_kwargs = (self._retry_without_prompt_cache_parameter(sent[0] or current_candidate, target, current_failure)
                                        or plan_next_wire_retry(current_candidate, error=current_failure, target=target))
                        standard = retry_kwargs is not None and is_processing_refusal(current_failure)  # its Standard retry
                        if retry_kwargs is None and not signature_used:
                            retry_kwargs = self._openrouter_signature_retry_kwargs(target, current_candidate, current_failure, sent[0])
                            signature_used = retry_kwargs is not None
                        if retry_kwargs is None and role_order is None:
                            retry_kwargs = role_order_retry(target, sent[0], current_candidate, current_failure)
                            role_order, role_send = (current_failure, True) if retry_kwargs is not None else (None, False)
                        if retry_kwargs is None and shed_info is None:
                            if shed := mind_layer_shed_kwargs(target, current_candidate, failure=current_failure, rotate_affinity=self._rotate_openrouter_session_affinity):
                                retry_kwargs, shed_info, shed_send = shed[0], shed[1], True
                        if retry_kwargs is None:
                            raise current_failure
                    current_candidate = retry_kwargs
                    try:
                        with standard_retry_send(standard):
                            current_response, current_failure = await _send(retry_kwargs), None
                    except UsageAccountingError:
                        raise
                    except Exception as retry_exc:
                        if role_send:
                            await asyncio.to_thread(role_order_unlearned, target, role_order, retry_exc, sent[0])
                        current_failure, current_response = retry_exc, None
                    else:
                        # An error body or an error finish answering the alternating copy is its refusal in another form.
                        body = _plain(current_response)
                        bad_resp = (refused := self._provider_body_error(body)) is not None or failed_chat_completion(body)
                        if role_send:
                            if bad_resp:
                                await asyncio.to_thread(role_order_unlearned, target, role_order, body_refusal(current_response, refused or {}), sent[0])
                            await asyncio.to_thread(remember_alternating, target, "/v1", role_order)
                        if shed_send and not bad_resp and shed_info is not None:
                            await asyncio.to_thread(record_mind_layer_shed_result, target, status_code=shed_info[0], words=shed_info[1])
                if current_failure is not None:
                    raise current_failure
                return current_response
            except Exception:
                self._pop_effort_clamp_disclosure()
                raise

        if single_physical_send_active():
            try:
                return await _send(kwargs)
            except Exception as exc:
                role_order_refused(target, sent[0], exc)
                self._pop_effort_clamp_disclosure()
                raise
        try:
            resp = await _send(kwargs)
        except UsageAccountingError:
            raise  # _send already discarded any pending clamp note (triad r4)
        except Exception as exc:
            # A router's own verdict is re-asked before any repair reads it.
            # A successful first cache repair still enters the existing router/body-error rails below.
            retry_kwargs = (self._router_reask_kwargs(target, kwargs, failure=exc)
                            or self._retry_without_prompt_cache_parameter(sent[0] or kwargs, target, exc))
            if retry_kwargs is not None:
                try:
                    resp = await _send(retry_kwargs)
                    kwargs = retry_kwargs
                except UsageAccountingError:
                    raise
                except Exception as retry_exc:
                    return await _recover_existing(
                        retry_kwargs, failure=retry_exc,
                    )
            else:
                return await _recover_existing(kwargs, failure=exc)
        # The same once-only re-ask when the router's verdict is an HTTP-200 body.
        reask_kwargs = self._router_reask_kwargs(target, kwargs, response=resp)
        if reask_kwargs is not None:
            try:
                resp = await _send(reask_kwargs)
                kwargs = reask_kwargs
            except UsageAccountingError:
                raise
            except Exception as exc:
                return await _recover_existing(reask_kwargs, failure=exc)
        # HTTP-200 success can still carry a transient provider body-error
        # (OpenRouter passes 429/5xx through the body); reroute once to a healthy
        # endpoint of the SAME model while request kwargs are still mutable.
        reroute_kwargs = self._reroute_kwargs_for_body_error(resp, kwargs, target)
        if reroute_kwargs is not None:
            try:
                resp = await _send(reroute_kwargs)
            except UsageAccountingError:
                raise
            except Exception as exc:
                if _is_provider_policy_refusal(exc) or is_processing_refusal(exc):
                    # A refused call is not a provider answer to fall back FROM.
                    self._pop_effort_clamp_disclosure()
                    raise
                return resp
            kwargs = reroute_kwargs
        # An encrypted-reasoning 400 delivered in the body (directly, or on the
        # response of the reroute above) gets the same one-shot strip-and-retry
        # as the exception path — never a permanent task-killing bad_request.
        strip_kwargs = self._strip_kwargs_for_encrypted_body_error(resp, kwargs, target)
        if strip_kwargs is not None:
            try:
                resp = await _send(strip_kwargs)
                kwargs = strip_kwargs
            except UsageAccountingError:
                raise
            except Exception as exc:
                if _is_provider_policy_refusal(exc) or is_processing_refusal(exc):
                    self._pop_effort_clamp_disclosure()
                    raise
                return resp
        return await _recover_existing(kwargs, response=resp)
