"""The native Anthropic lane.

Anthropic is not OpenAI-compatible: system text is its own block list, tool
calls and tool results are content blocks, thinking is a request-level setting,
and cache writes are reported per tier. This module owns that translation in
both directions plus the request that carries it, so the OpenAI-compatible
shape never leaks into the native wire format or back out of it.
"""


from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.model_concurrency import limit_physical_send

from ouroboros.anthropic_native_custody import (
    anthropic_replay_scoped,
    mark_replayed_receipts_consumed,
    native_content_for_replay,
    retain_native_assistant_content,
)
from ouroboros.llm_attempt import (
    _VALID_CACHE_TTLS,
    _attempt_request,
    _candidate_before_dispatch,
    single_physical_send_active,
    _execute_candidate,
    _finalized_physical_candidate,
    preserve_prior_dispatch,
    strongest_dispatch_capture,
    apply_processing_preference,
    attach_processing_receipt,
    processing_contract_headers,
    processing_refusal,
    reasoning_strip_retry_allowed,
)
from ouroboros.deadline_utils import physical_dispatch_timeout
from ouroboros.llm_stream import consume_stream
from ouroboros.llm_capability_policy import normalize_reasoning_effort
from ouroboros.provider_models import anthropic_thinking_off_type
from ouroboros.reasoning_artifacts import note_replay_omission, pop_replay_omission
from ouroboros.request_wire_recovery import (
    finalize_wire_response,
    note_wire_send_failed,
    note_wire_send_succeeded,
    plan_next_wire_retry,
    request_wire_scoped,
)

from ouroboros.usage_accounting import UsageAccountingError, last_physical_attempt_capture, UsageScope, usage_scope
from ouroboros._usage_response import (
    _bounded_response_metadata_label, cache_pricing_usage, cache_write_split, cache_write_total,
    malformed_token_counts, native_prompt_tokens, observed_processing_mode, preserve_round_finish, reported_price,
    text_token_counts,
)
from ouroboros.event_usage import REPORTED_TOKENS_KEY, anthropic_token_counts, token_count


log = logging.getLogger("ouroboros.llm")


class _AnthropicLaneMixin:
    """Native Anthropic request building, dispatch and response normalisation."""

    async def _chat_anthropic_async(self, *args, **kwargs):
        """Retain the requests worker and its capture through logical cancellation."""
        from ouroboros.usage_accounting import adopt_physical_attempt_capture

        pop_replay_omission()

        def invoke():
            adopt_physical_attempt_capture(None)
            try:
                result = self._chat_anthropic(*args, **kwargs)
                return result, None, last_physical_attempt_capture(), pop_replay_omission()
            except BaseException as exc:
                capture = getattr(exc, "physical_attempt_capture", None) or last_physical_attempt_capture()
                if capture is not None:
                    exc.physical_attempt_capture = capture
                return None, exc, capture, False

        worker = asyncio.create_task(asyncio.to_thread(invoke))
        cancellation = None
        while not worker.done():
            try:
                await asyncio.shield(worker)
            except asyncio.CancelledError as exc:
                cancellation = exc
        result, error, capture, omitted = worker.result()
        adopt_physical_attempt_capture(capture)
        if cancellation is not None:
            cancellation.physical_attempt_capture = capture
            if error is not None and hasattr(error, "stream_receipt"):
                cancellation.stream_receipt = error.stream_receipt
            elif result is not None and result[1].get("stream_receipt"):
                cancellation.stream_receipt = result[1]["stream_receipt"]
            raise cancellation from error
        if error is not None:
            raise error
        # ContextVar writes in to_thread stay in its copy unless handed back explicitly.
        note_replay_omission(omitted)
        return result

    @staticmethod
    def _stringify_anthropic_content(value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        return str(value)

    @staticmethod
    def _coalesce_anthropic_message(
        messages: List[Dict[str, Any]],
        role: str,
        content: List[Dict[str, Any]],
    ) -> None:
        if not content:
            return
        if messages and messages[-1].get("role") == role and isinstance(messages[-1].get("content"), list):
            messages[-1]["content"].extend(content)
            return
        messages.append({"role": role, "content": list(content)})

    @staticmethod
    def _anthropic_image_block(image_url: str) -> Optional[Dict[str, Any]]:
        url = str(image_url or "").strip()
        if not url:
            return None
        if url.startswith("data:") and ";base64," in url:
            header, data = url.split(",", 1)
            mime = header[5:].split(";", 1)[0] or "image/png"
            return {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": mime,
                    "data": data,
                },
            }
        return {
            "type": "image",
            "source": {
                "type": "url",
                "url": url,
            },
        }

    def _anthropic_blocks_from_content(self, content: Any) -> List[Dict[str, Any]]:
        if content is None:
            return []
        if isinstance(content, str):
            return [{"type": "text", "text": content}] if content else []
        if not isinstance(content, list):
            text = self._stringify_anthropic_content(content)
            return [{"type": "text", "text": text}] if text else []

        blocks: List[Dict[str, Any]] = []
        for block in content:
            if isinstance(block, str):
                if block:
                    blocks.append({"type": "text", "text": block})
                continue
            if not isinstance(block, dict):
                text = self._stringify_anthropic_content(block)
                if text:
                    blocks.append({"type": "text", "text": text})
                continue

            block_type = str(block.get("type") or "").strip()
            if block_type in {"text", "input_text", "output_text"}:
                text = str(block.get("text") or "")
                if text:
                    normalized = {"type": "text", "text": text}
                    if isinstance(block.get("cache_control"), dict):
                        _ttl = str(block["cache_control"].get("ttl") or "")
                        normalized["cache_control"] = (
                            {"type": "ephemeral", "ttl": _ttl}
                            if _ttl in _VALID_CACHE_TTLS
                            else {"type": "ephemeral"}
                        )
                    blocks.append(normalized)
                continue
            if block_type == "image_url":
                image_url = str((block.get("image_url") or {}).get("url") or "")
                image_block = self._anthropic_image_block(image_url)
                if image_block:
                    blocks.append(image_block)
                continue
            if block.get("text"):
                normalized = {"type": "text", "text": str(block.get("text") or "")}
                if isinstance(block.get("cache_control"), dict):
                    _ttl = str(block["cache_control"].get("ttl") or "")
                    normalized["cache_control"] = (
                        {"type": "ephemeral", "ttl": _ttl}
                        if _ttl in _VALID_CACHE_TTLS
                        else {"type": "ephemeral"}
                    )
                blocks.append(normalized)
        return blocks

    @staticmethod
    def _sanitize_anthropic_tool_result_content(content: Any) -> Any:
        """Anthropic rejects empty tool_result content (and 400s on cache_control set
        for an empty text block). Drop empty text blocks, KEEP non-empty / non-text
        (image/document/search) blocks, and substitute a single placeholder only when
        the whole tool result would otherwise be empty (scalar ``""`` or list ``[]``)."""
        placeholder = "(no tool output)"
        if isinstance(content, list):
            cleaned = [
                b for b in content
                if not (
                    isinstance(b, dict)
                    and str(b.get("type") or "") == "text"
                    and not str(b.get("text") or "").strip()
                )
            ]
            return cleaned if cleaned else placeholder
        text = "" if content is None else str(content)
        return text if text.strip() else placeholder

    def _build_anthropic_messages(
        self,
        messages: List[Dict[str, Any]],
        target: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        messages = self._normalize_system_message_placement(messages)
        system_blocks: List[Dict[str, Any]] = []
        anthropic_messages: List[Dict[str, Any]] = []

        for message_index, msg in enumerate(messages):
            role = str(msg.get("role") or "").strip().lower()
            if role == "system":
                system_blocks.extend(self._anthropic_blocks_from_content(msg.get("content")))
                continue
            content = msg.get("content")
            if role in {"user", "tool"} and isinstance(msg.get("cache_control"), dict):
                # The seal's host-only row mark, rendered on this send copy only.
                content = self._content_with_cache_boundary(content, msg["cache_control"])

            if role == "user":
                self._coalesce_anthropic_message(
                    anthropic_messages,
                    "user",
                    self._anthropic_blocks_from_content(content),
                )
                continue

            if role == "assistant":
                matching_results = []
                cursor = message_index + 1
                while cursor < len(messages) and str(messages[cursor].get("role") or "") == "tool":
                    matching_results.append(str(messages[cursor].get("tool_call_id") or ""))
                    cursor += 1
                assistant_blocks = (
                    native_content_for_replay(msg, target, matching_results)
                    if target is not None else None
                )
                if assistant_blocks is None:
                    from ouroboros.llm_messages import normalize_tool_call_arguments_object

                    assistant_blocks = self._anthropic_blocks_from_content(msg.get("content"))
                    for tool_call in msg.get("tool_calls") or []:
                        function = tool_call.get("function") or {}
                        assistant_blocks.append({
                            "type": "tool_use",
                            "id": str(tool_call.get("id") or ""),
                            "name": str(function.get("name") or ""),
                            "input": normalize_tool_call_arguments_object(function.get("arguments")),
                        })
                self._coalesce_anthropic_message(anthropic_messages, "assistant", assistant_blocks)
                continue

            if role == "tool":
                tool_use_id = str(msg.get("tool_call_id") or "")
                if not tool_use_id:
                    raise ValueError("Anthropic direct tool result is missing tool_call_id.")
                raw_content = content
                # Anthropic accepts list tool_result content; stringify only scalars/dicts.
                if isinstance(raw_content, list):
                    tool_result_content: Any = self._copy_messages_with_cache_policy(
                        [{"role": "tool", "content": raw_content}],
                        allow_message_cache_control=True,
                        flatten_tool_content_blocks=False,
                    )[0]["content"]
                else:
                    tool_result_content = self._stringify_anthropic_content(raw_content)
                tool_result_content = self._sanitize_anthropic_tool_result_content(tool_result_content)
                self._coalesce_anthropic_message(
                    anthropic_messages,
                    "user",
                    [{
                        "type": "tool_result",
                        "tool_use_id": tool_use_id,
                        "content": tool_result_content,
                    }],
                )

        return system_blocks, anthropic_messages

    @staticmethod
    def _build_anthropic_tool_choice(tool_choice: Any) -> Optional[Dict[str, Any]]:
        if not tool_choice or tool_choice == "auto":
            return None
        if isinstance(tool_choice, dict):
            function = tool_choice.get("function") or {}
            name = str(function.get("name") or "").strip()
            if name:
                return {"type": "tool", "name": name}
            return None
        if not isinstance(tool_choice, str):
            return None
        if tool_choice in {"required", "any"}:
            return {"type": "any"}
        if tool_choice == "none":
            return {"type": "none"}
        return {"type": "tool", "name": tool_choice}

    @staticmethod
    def _cache_write_split(raw_usage: Dict[str, Any]) -> Dict[str, Optional[int]]:
        """The native write bins exposed by both native and OpenRouter replies."""
        return cache_write_split(raw_usage) if isinstance(raw_usage, dict) else {}

    def _normalize_anthropic_response(
        self,
        resp_dict: Dict[str, Any],
        target: Dict[str, Any],
        prompt_cache_ttl: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        content_blocks = resp_dict.get("content") or []
        text_parts: List[str] = []
        tool_calls: List[Dict[str, Any]] = []
        for block in content_blocks:
            if not isinstance(block, dict):
                continue
            block_type = str(block.get("type") or "").strip()
            if block_type == "text":
                text = str(block.get("text") or "")
                if text:
                    text_parts.append(text)
            elif block_type == "tool_use":
                tool_calls.append({
                    "id": str(block.get("id") or ""),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                })

        raw_usage = resp_dict.get("usage") or {}
        write_split = self._cache_write_split(raw_usage)
        written, invalid_write = cache_write_total(raw_usage, write_split)
        # The one write total the ledger reads (any valid alias, or both lifetime bins); unknown stays unknown.
        reported_written = None if invalid_write else written
        # v6.77.0: Anthropic EXCLUDES cache reads/writes from `input_tokens`, while
        # `prompt_tokens` is the OpenAI-semantics TOTAL input every consumer assumes —
        # `pricing.regular_input = prompt_tokens - cached - cache_write` clamped fresh
        # input to 0 on a cache-heavy call (and cache_hit_rate could exceed 1.0).
        inclusive = native_prompt_tokens(raw_usage, write_split, written, invalid_write)
        # With no reported writes the historical billing default is zero.
        if written is None and not (write_split or invalid_write):
            written = 0
        # An invalid counter is never laundered into a measured one: ``token_count`` keeps a
        # reported zero, keeps an unreported count unknown and never raises, so a malformed
        # count neither zeroes the row nor costs it its healthy neighbours or the reported
        # bill below. The read counter keeps the unreported-adds-nothing billing zero cache
        # routing reads (#1580); only a count that was reported may measure zero.
        cache_read = token_count(raw_usage.get("cache_read_input_tokens"))
        if raw_usage.get("cache_read_input_tokens") is None:
            cache_read = 0
        usage: Dict[str, Any] = {
            "prompt_tokens": inclusive,
            "completion_tokens": token_count(raw_usage.get("output_tokens")),
            "cached_tokens": cache_read,
            "cache_write_tokens": written,
            **({"cache_write_tokens_invalid": True} if invalid_write else {}),
            "provider": "anthropic",
            "resolved_model": str(target.get("usage_model") or target.get("resolved_model") or ""),
        }
        if (reported_model := _bounded_response_metadata_label(resp_dict.get("model"))) is not None:
            usage["reported_model"] = reported_model  # the reply's own ``model``; ``resolved_model`` stays the priced target
        # The counters above keep their billing shape; events read what was REPORTED (#1578).
        usage[REPORTED_TOKENS_KEY] = anthropic_token_counts({**raw_usage, "cache_creation_input_tokens": reported_written})
        for key in ("speed", "service_tier", "processing"):
            if key in raw_usage:
                usage[key] = raw_usage[key]
        attach_processing_receipt(target, usage)
        if isinstance(resp_dict.get("_stream_receipt"), dict):
            usage["stream_receipt"] = dict(resp_dict["_stream_receipt"])
        if prompt_cache_ttl:
            usage["prompt_cache_ttl"] = prompt_cache_ttl
        if write_split:
            usage["cache_write_tokens_by_ttl"] = write_split
        if isinstance(target.get("wire_layout"), dict):  # the shape this call's payload took (``_build_remote_candidate``)
            usage["wire_layout"] = dict(target["wire_layout"])
        amount, invalid, basis = reported_price(raw_usage, resp_dict.get("total_cost_usd"))
        if basis:
            usage["cost_basis"] = basis
        if amount is not None:
            usage["cost"] = amount
        elif invalid:
            usage["cost_invalid"] = True
        elif (not usage.get("provider_reported_cost_only")
                and not malformed_token_counts(raw_usage) and any(counts := (inclusive, text_token_counts(raw_usage)[1]))):
            # The ledger's reading: a malformed count prices nothing; an unreported output count is no observed zero.
            from ouroboros.pricing import estimate_cost_optional

            estimated_cost = estimate_cost_optional(
                usage["resolved_model"],
                *counts,
                cache_usage=cache_pricing_usage(usage, written, write_split),
                provider="anthropic",
                **({"processing_mode": observed_processing_mode("anthropic", usage)}
                   if usage.get("processing") else {}),
            )
            if estimated_cost is not None:
                usage["cost"] = estimated_cost
                usage["cost_estimated"] = True
        if usage.get("cost") is None:
            usage["cost"] = None
            if malformed_token_counts(raw_usage):
                # The row keeps its projection; the partial fact that settlement already
                # refuses keeps the loop's estimator off a malformed count as well.
                usage["cost_coverage"] = "partial"
        usage["cost_final"] = bool(
            usage.get("cost") is not None and not usage.get("cost_estimated")
        )
        # Disclose and clear any tier note pending for this call (this lane's payload stages
        # none); normal dispatch adaptation is disclosed through usage.request_wire.
        _clamp_note = self._pop_effort_clamp_disclosure()
        if _clamp_note:
            usage["reasoning_effort_clamped"] = _clamp_note
        _cache_note = self._pop_thread_disclosure("_cache_breakpoint_tls")
        if _cache_note:
            usage["prompt_cache_breakpoints_reduced"] = _cache_note

        message: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(text_parts),
        }
        if tool_calls:
            message["tool_calls"] = tool_calls
        # Surface Anthropic's stop_reason for direct-lane empty-response classification.
        stop_reason = resp_dict.get("stop_reason")
        if stop_reason:
            message["stop_reason"] = str(stop_reason)
        preserve_round_finish(usage, message, present="stop_reason" in resp_dict, value=stop_reason)
        if isinstance(details := resp_dict.get("stop_details"), dict):  # a refusal's category and explanation: a call fact
            usage["stop_details"] = {key: details.get(key) for key in ("category", "explanation")}
        message = retain_native_assistant_content(message, content_blocks, target)
        if tool_calls or str(message.get("content") or "").strip():
            message = mark_replayed_receipts_consumed(message)
        finalize_wire_response(message, usage)
        return message, usage

    def _build_remote_candidate(
        self, target: Dict[str, Any], messages: List[Dict[str, Any]],
        reasoning_effort: str, max_tokens: int, tool_choice: str,
        temperature: Optional[float], tools: Optional[List[Dict[str, Any]]],
        **remote_kwargs: Any,
    ) -> Dict[str, Any]:
        if target.get("provider") != "anthropic":
            return self._build_remote_kwargs(
                target, messages, reasoning_effort, max_tokens, tool_choice,
                temperature, tools, **remote_kwargs,
            )
        target["requested_reasoning_effort"] = normalize_reasoning_effort(reasoning_effort)
        source_messages = messages
        system, messages = self._build_anthropic_messages(messages, target)
        payload: Dict[str, Any] = {
            "model": str(target.get("resolved_model") or ""),
            "messages": messages, "max_tokens": max_tokens,
        }
        effort = normalize_reasoning_effort(reasoning_effort)
        if effort == "none":
            # The exact model's own off state; its signed between-tool notes replay through custody.
            payload["thinking"] = {"type": anthropic_thinking_off_type(payload["model"])}
        elif effort:
            payload["thinking"] = {"type": "adaptive"}
            payload["output_config"] = {"effort": "low" if effort == "minimal" else effort}
        if system:
            payload["system"] = system
        if temperature is not None:
            payload["temperature"] = temperature
        anthropic_tools = self._build_anthropic_tools(tools)
        if anthropic_tools:
            payload["tools"] = anthropic_tools
            choice = self._build_anthropic_tool_choice(tool_choice)
            if choice:
                payload["tool_choice"] = choice
        # A builder input, never a later mutation: whoever prices this payload
        # before the send (the budget wrap-up) builds it here too, and a key added
        # after the builder is a key the priced copy never has.
        if remote_kwargs.get("stream"):
            payload["stream"] = True
        apply_processing_preference(target, payload)
        target.pop("wire_layout", None)  # a reused target keeps no earlier build's shape
        if layout := self._cache_declared_system_context(source_messages, payload):
            target["wire_layout"] = layout
        return payload

    @request_wire_scoped
    @anthropic_replay_scoped
    def _chat_anthropic(
        self,
        target: Dict[str, Any],
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        reasoning_effort: str,
        max_tokens: int,
        tool_choice: str,
        temperature: Optional[float] = None,
        no_proxy: bool = False,
        timeout: Optional[float] = None,
        allow_server_web_search: bool = False,
        stream: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        import requests

        from ouroboros.credential_refusal import require_key

        require_key(target)  # no x-api-key, no request: the sync and the async send both start here
        pop_replay_omission()
        reasoning_omitted = False
        payload = self._build_remote_candidate(
            target, messages, reasoning_effort, max_tokens, tool_choice, temperature, tools,
            stream=stream,
        )
        self._normalize_payload_cache_ttl(target, payload)

        url = f"{str(target.get('base_url') or '').rstrip('/')}/messages"
        headers = {
            "x-api-key": str(target.get("api_key") or ""),
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        request_timeout = float(timeout) if timeout and timeout > 0 else 120
        prior_capture = None

        def _send(candidate: Dict[str, Any]):
            nonlocal prior_capture
            candidate = _finalized_physical_candidate(target, candidate, "messages", fresh_clock=True)
            request = _attempt_request(target, candidate, source="llm.anthropic")

            def _post():
                single_send = single_physical_send_active()
                t_dispatch = time.monotonic()

                def receive(sent):
                    if single_send and 300 <= sent.status_code < 400:
                        # The first request received a reply; it cannot be released as unsent.
                        sent.close()
                        raise requests.HTTPError(f"Model endpoint redirect not followed (HTTP {sent.status_code})",
                                                 response=sent)
                    if sent.status_code >= 400:
                        body_preview = (sent.text or "")[:2000]
                        error = requests.HTTPError(
                            f"{sent.status_code} {sent.reason} for url {sent.url}: {body_preview}",
                            response=sent,
                        )
                        refusal = processing_refusal(target, candidate, error)
                        if refusal is error:
                            raise error
                        raise refusal from error
                    return consume_stream(sent, native=True, started_mono=t_dispatch) if candidate.get("stream") else sent

                def post(sender):
                    nonlocal t_dispatch
                    t_dispatch = time.monotonic()
                    from ouroboros.net_transport import requests_verify_kwargs
                    out = receive(sender(url, headers={**headers, **processing_contract_headers(target, candidate)}, json=candidate,
                                         timeout=physical_dispatch_timeout(request_timeout),
                                         **({"allow_redirects": False} if single_send else {}),
                                         **requests_verify_kwargs(),
                                         **({"stream": True} if candidate.get("stream") else {})))
                    if not candidate.get("stream"):
                        try:
                            object.__setattr__(out, "_physical_timing", {"duration_ms": round(max(0.0, time.monotonic() - t_dispatch) * 1000)})
                        except Exception:
                            pass
                    return out

                if no_proxy:
                    with requests.Session() as session:
                        session.trust_env = False
                        return post(session.post)
                return post(requests.post)

            try:
                result = _execute_candidate(
                    request,
                    limit_physical_send(target, _post),
                    _candidate_before_dispatch(candidate, request),
                )
                note_wire_send_succeeded(last_physical_attempt_capture(), target)
                prior_capture = strongest_dispatch_capture(prior_capture, last_physical_attempt_capture())
                return result, request.prompt_cache_ttl
            except UsageAccountingError as exc:
                self._pop_effort_clamp_disclosure()
                note_wire_send_failed()
                preserve_prior_dispatch(exc, prior_capture)
                raise
            except Exception as exc:
                prior_capture = strongest_dispatch_capture(prior_capture, getattr(exc, "physical_attempt_capture", None))
                note_wire_send_failed()
                raise

        try:
            response, prompt_cache_ttl = _send(payload)
        except UsageAccountingError:
            raise
        except Exception as exc:
            if single_physical_send_active():
                self._pop_effort_clamp_disclosure()
                raise
            retry_payload = plan_next_wire_retry(payload, error=exc, target=target)
            if (retry_payload is None and reasoning_strip_retry_allowed(exc)
                    and any(block.get("type") in {"thinking", "redacted_thinking"}
                            for row in payload["messages"] for block in row["content"])):
                # Rebuild the exact view Main will adopt, including removal of native receipts.
                retry_payload = self._build_remote_candidate(
                    target, self._strip_openrouter_roundtrip_metadata(messages, keep_reasoning_content=True),
                    reasoning_effort, max_tokens, tool_choice, temperature, tools, stream=stream,
                )
                self._normalize_payload_cache_ttl(target, retry_payload)
                reasoning_omitted = True
            if retry_payload is None:
                self._pop_effort_clamp_disclosure()
                raise
            for _ in range(8):
                try:
                    response, prompt_cache_ttl = _send(retry_payload)
                    break
                except UsageAccountingError:
                    raise
                except Exception as retry_exc:
                    retry_payload = plan_next_wire_retry(
                        retry_payload, error=retry_exc, target=target,
                    )
                    if retry_payload is None:
                        self._pop_effort_clamp_disclosure()
                        raise
            else:
                self._pop_effort_clamp_disclosure()
                raise RuntimeError("request-wire recovery action bound exhausted") from exc
        body = response.json()
        result = self._normalize_anthropic_response(
            body,
            target,
            prompt_cache_ttl=prompt_cache_ttl,
        )
        if reasoning_omitted and self._provider_body_error(body) is None:
            note_replay_omission(True)
            log.warning("Anthropic 400: retry succeeded without the replayed reasoning")
        return result



def anthropic_web_search_server_tool(
    *,
    api_key: str,
    model: str,
    query: str,
    accounting_scope: Optional[UsageScope] = None,
    timeout: Optional[float] = None,
    processing_preference: str | None = None,
    target: Optional[Dict[str, Any]] = None,
    _recovery: Any,
) -> Any:
    """Run Anthropic's provider-owned web_search server tool."""

    import anthropic
    import os
    from ouroboros.model_slots import resolve_processing_preference
    from ouroboros.usage_accounting import current_usage_scope
    from dataclasses import replace

    if target is None:
        base_url = os.environ.get("ANTHROPIC_BASE_URL") or "https://api.anthropic.com"
        target = {"provider": "anthropic", "usage_model": model, "resolved_model": model,
                  "api_key": api_key, "base_url": base_url.rstrip("/") + "/v1"}
    target = {**target, "processing_preference": resolve_processing_preference("websearch", override=processing_preference)}
    # Messages.create adds /v1/messages; keep any prefix on the chosen endpoint.
    messages_base = target["base_url"].rstrip("/")
    if not messages_base.endswith("/v1"):
        raise ValueError("Anthropic Messages search needs a resolved /v1 base")
    client_kwargs: Dict[str, Any] = {"api_key": target["api_key"], "base_url": messages_base.removesuffix("/v1"),
                                     "max_retries": 0}
    if target.get("default_headers"):
        client_kwargs["default_headers"] = dict(target["default_headers"])
    if timeout is not None:
        client_kwargs["timeout"] = float(timeout)
    payload = dict(
        model=target["resolved_model"],
        max_tokens=2048,
        tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 5}],
        messages=[{"role": "user", "content": query}],
    )
    apply_processing_preference(target, payload)
    from ouroboros.net_transport import trust_ssl_context
    trust = trust_ssl_context()
    http_cls = getattr(anthropic, "DefaultHttpxClient", None)
    if trust is not None and http_cls is not None:
        # The SDK's own Default client keeps env proxies and takes the trust bundle as ``verify``.
        client_kwargs["http_client"] = http_cls(verify=trust)
    client = anthropic.Anthropic(**client_kwargs)
    def send(**candidate):
        # The stable Messages SDK exposes beta speed only through extra_body.
        # The merged HTTP body still equals the sealed native candidate above.
        kwargs = {key: value for key, value in candidate.items() if key != "speed"}
        if "speed" in candidate:
            kwargs["extra_body"] = {"speed": candidate["speed"]}
        if headers := processing_contract_headers(target, candidate):
            kwargs["extra_headers"] = headers
        return client.messages.create(**kwargs)
    if timeout is not None:
        payload["timeout"] = float(timeout)  # the leg's own bound: each send narrows it, never replaces it (#572)
    scope = replace(accounting_scope or current_usage_scope() or UsageScope(), source="web_search.anthropic")
    with usage_scope(scope):
        return _recovery(send, payload, target, search_server_tool=True)
