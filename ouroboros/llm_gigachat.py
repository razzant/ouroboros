"""Speaks to GigaChat through its own library, one function call a turn.

GigaChat owns its own transport library and its own message vocabulary: one
function call per turn, tool results as ``function``-role messages carrying JSON,
a system message only in first position, and a stricter schema validator. This
module owns that translation and the client whose auth the library refreshes.
"""


from __future__ import annotations

import contextvars
import json
import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from ouroboros._usage_response import _bounded_response_metadata_label, preserve_round_finish, sdk_choice_has_finish_reason
from ouroboros.deadline_utils import llm_transport_timeout_sec, physical_dispatch_timeout
from ouroboros.model_concurrency import limit_physical_send

from ouroboros.event_usage import REPORTED_TOKENS_KEY, token_count
from ouroboros.llm_attempt import (
    _attempt_request,
    _candidate_before_dispatch,
    _execute_candidate,
    _physical_candidate,
    attach_processing_receipt,
    bound_reply_allowance,
)
from ouroboros.transport_custody import single_physical_send_active

log = logging.getLogger(__name__)

_TEXT_JOIN = ""  # what a message's blocks are folded with (``_gigachat_text``)

# True only while one accounted ``client.chat`` runs on its sender thread.
_ACCOUNTED_SEND: contextvars.ContextVar[bool] = contextvars.ContextVar("gigachat_accounted_send", default=False)
# Caller's effective per-send socket timeout (seconds) for the active accounted send.
_ACCOUNTED_TIMEOUT: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "gigachat_accounted_timeout", default=None
)


def _bound_library_request(request: Any) -> None:
    """httpx request hook: narrow each library request of an accounted send as it starts (#572).

    The cached library client is built once with the route's default timeout
    and sends none per request, while one ``client.chat`` may make several
    requests: an OAuth token request, the chat request and, after a 401,
    another token request and the same sealed bytes again. Each takes the
    caller's effective timeout (``_ACCOUNTED_TIMEOUT``) narrowed to the
    caller's bounds left as it starts; a spent window or a Stop refuses it
    before its bytes. The value bounds each socket wait (connect, write, every
    read), not a request's total wall time. Requests outside an accounted send
    are untouched.
    """
    if not _ACCOUNTED_SEND.get():
        return
    import httpx

    call_timeout = _ACCOUNTED_TIMEOUT.get()
    base = (
        httpx.Timeout(call_timeout)
        if call_timeout is not None
        else httpx.Timeout(**request.extensions["timeout"])
    )
    request.extensions["timeout"] = physical_dispatch_timeout(base).as_dict()


def _is_model_post(request: Any) -> bool:
    """A chat POST on the library's ``_client``: password auth's POST /token there has no body, and OAuth has a
    client of its own; the model POST has buffered JSON."""
    return request.method == "POST" and bool(request.content)


def _trace_model_post(request: Any) -> None:
    """httpx request hook: the bound attempt's send facts, started over by each model POST (a 401's repeat too)."""
    if _is_model_post(request):
        from ouroboros.net_transport import send_trace

        request.extensions.update(send_trace())


def observe_model_posts(client: Any) -> Any:
    """``client`` (the library's), its model POSTs traced while an attempt's facts are bound; nothing else changes."""
    http = getattr(client, "_client", None)
    hooks = getattr(http, "event_hooks", None)
    if isinstance(hooks, dict) and _trace_model_post not in hooks.get("request", ()):
        http.event_hooks = {**hooks, "request": [*hooks.get("request", ()), _trace_model_post]}
    return client


def _reject_single_send_401(response: Any) -> None:
    """Surface the first chat refusal before the SDK can refresh and resend."""
    if not (_ACCOUNTED_SEND.get() and single_physical_send_active() and response.status_code == 401):
        return
    request = response.request
    if not _is_model_post(request):
        return
    import httpx
    from ouroboros.net_transport import note_dropped_error

    message = "GigaChat chat POST rejected with HTTP 401"
    try:
        response.read()
    except httpx.RequestError as exc:
        # Status is observed even if no response body could be read.
        note_dropped_error(exc)
        message += f"; response body unavailable ({type(exc).__name__})"
    raise httpx.HTTPStatusError(message, request=request, response=response)


def _bind_library_requests(client: Any) -> Any:
    """Hook the private HTTP clients the library builds lazily, ``_client`` and ``_auth_client``.

    Consumer-proven on the pinned ``gigachat`` 0.2.3 only. A synthetic stand-in
    without them keeps its construction timeout. A library client without them is
    logged as a gap: caller deadlines then narrow none of its socket timeouts.
    The trace comes last: a request refused before its bytes leaves the facts of the one before it.
    """
    bound = 0
    for name in ("_client", "_auth_client"):
        http = getattr(client, name, None)
        hooks = getattr(http, "event_hooks", None)
        if isinstance(hooks, dict):
            updated = dict(hooks)
            if _bound_library_request not in hooks.get("request", ()):
                updated["request"] = [*hooks.get("request", ()), _bound_library_request]
            if name == "_client" and _reject_single_send_401 not in hooks.get("response", ()):
                updated["response"] = [*hooks.get("response", ()), _reject_single_send_401]
            if updated != hooks:
                http.event_hooks = updated
            bound += 1
    if bound < 2 and type(client).__module__.split(".")[0] == "gigachat":
        log.warning("GigaChat library client %s exposes %d of 2 HTTP clients: caller deadlines do not narrow "
                    "the socket timeouts of the rest, which keep their construction values", type(client).__name__, bound)
    return observe_model_posts(client)


_GIGACHAT_ENV_TLS_KEYS = frozenset({"GIGACHAT_CERT_FILE", "GIGACHAT_KEY_FILE", "GIGACHAT_CA_BUNDLE_FILE"})


def _has_gigachat_env_tls() -> bool:
    """Case-insensitive check matching ``gigachat.settings.Settings`` (Pydantic BaseSettings).

    ``gigachat``'s ``Settings`` inherits ``case_sensitive=False`` on POSIX too. When a client cert or
    SDK CA bundle is configured in any casing, we must not pass the process-shared ``SSLContext``:
    ``httpx.create_ssl_context`` mutates a passed ``SSLContext`` in-place via ``load_cert_chain()``.
    """
    return any(key.upper() in _GIGACHAT_ENV_TLS_KEYS and bool(val) for key, val in os.environ.items())


def gigachat_client_options(target: Dict[str, Any]) -> Dict[str, Any]:
    """What every client of the library is built with, the sender's and the model list's: the connection's own address,
    trust and auth."""
    kwargs: Dict[str, Any] = {
        "scope": str(target.get("scope") or "GIGACHAT_API_PERS"),
        "verify_ssl_certs": bool(target.get("verify_ssl_certs", True)),
    }
    from ouroboros.net_transport import extra_ca_bundle, trust_ssl_context

    bundle = extra_ca_bundle()
    if bundle:
        kwargs["ca_bundle_file"] = bundle
    elif kwargs["verify_ssl_certs"] and not _has_gigachat_env_tls():
        kwargs["ssl_context"] = trust_ssl_context()
    # The target's auth is the connection's own and the only one. The library fills an auth field the caller omits
    # from ``GIGACHAT_*`` in the process environment (the built-in account's, beside a named connection) and tries
    # an authorization key and an access token before a user and password. An init argument outranks that
    # environment, ``""`` as well as a value (Provider Test's own form): the token, the key, the user and the
    # password are the target's own, so a connection never takes another account's field from the environment.
    for source, destination in (("api_key", "credentials"), ("base_url", "base_url")):
        if value := str(target.get(source) or ""):
            kwargs[destination] = value
    kwargs.setdefault("credentials", "")
    kwargs["user"] = str(target.get("user") or "")
    kwargs["password"] = str(target.get("password") or "")
    # One rule, the one readiness and the cache identity share: the effective token (``gigachat_effective_access_token``)
    # — an explicit field even when empty, a named connection isolated from the environment, the built-in one pinned
    # to what readiness checked — is constructed here, so the library never re-infers it from an environment this
    # caller did not read.
    from ouroboros.credential_refusal import gigachat_effective_access_token

    kwargs["access_token"] = gigachat_effective_access_token(target)
    return kwargs


class _GigaChatLaneMixin:
    """GigaChat client construction, message conversion and dispatch."""

    # ------------------------------------------------------------------
    # GigaChat (native `gigachat` library — NOT OpenAI-compatible)
    # ------------------------------------------------------------------
    @staticmethod
    def _new_gigachat_client(
        target: Dict[str, Any],
        timeout: Optional[float] = None,
        max_retries: Optional[int] = None,
    ):
        """Build a GigaChat library client for the given target."""
        try:
            from gigachat import GigaChat
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise RuntimeError(
                "The 'gigachat' package is required to use gigachat:: models. "
                "Install it with: pip install gigachat"
            ) from exc
        kwargs = gigachat_client_options(target)
        if timeout and timeout > 0:
            kwargs["timeout"] = float(timeout)
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        return GigaChat(**kwargs)

    def _get_gigachat_client(self, target: Dict[str, Any], timeout: Optional[float] = None):
        """Build (and cache) a GigaChat library client for the given target.

        Auth is the target's own connection: an authorization key (``credentials``
        + ``scope``, OAuth), an access token, or ``user``/``password`` (basic auth).
        ``_new_gigachat_client`` passes its key, user, password and token explicitly
        (empty included), so no other account's ``GIGACHAT_*`` auth from the
        environment answers for it. The library
        exchanges a key for a short-lived access token and refreshes it
        automatically, so caching the client across calls is safe. Any other
        ``GIGACHAT_*`` setting present in the environment (e.g.
        ``GIGACHAT_PROFANITY_CHECK``) is picked up by the library itself —
        except transport retries: ``max_retries=0`` is passed explicitly (an
        init argument outranks ``GIGACHAT_MAX_RETRIES``), because one
        ``client.chat`` is one accounted physical attempt and a retry belongs
        to the host's own ladder, re-prepared and re-measured. The SDK's 401
        refresh still repeats the sealed bytes on ordinary calls; a strict
        single send surfaces the first refusal instead.
        The cached client is constructed with the route's default timeout
        (never the library's own thirty seconds), and ``timeout`` is NOT part
        of the cache key: per-send timeouts and caller deadlines are applied
        on every request by ``_bound_library_request`` so shrinking task
        deadlines reuse one client and its OAuth access token."""
        from ouroboros.credential_refusal import gigachat_effective_access_token, require_gigachat_auth

        require_gigachat_auth(target)  # no usable auth: refuse before a client holds the environment's instead
        credentials = str(target.get("api_key") or "")
        user = str(target.get("user") or "")
        password = str(target.get("password") or "")
        scope = str(target.get("scope") or "GIGACHAT_API_PERS")
        base_url = str(target.get("base_url") or "")
        verify = bool(target.get("verify_ssl_certs", True))
        default_timeout = llm_transport_timeout_sec(None)  # never the library's own thirty seconds
        from ouroboros.net_transport import extra_ca_bundle, way_out

        # The connection and its effective access token are part of the client's identity: an explicit field (empty
        # included) outranks the environment, a named connection isolates itself from it, and the built-in one keeps
        # the operator's headless token — the one rule readiness and Provider Test share
        # (``gigachat_effective_access_token``). Without them one reused LLMClient handed a named connection the
        # built-in client's operator token whenever every other field matched.
        connection = str(target.get("connection") or "")
        token = gigachat_effective_access_token(target)
        cache_key = (credentials, user, password, scope, base_url, verify, extra_ca_bundle(),
                     connection, token, way_out(target))

        if cache_key not in self._gigachat_clients:
            self._gigachat_clients[cache_key] = _bind_library_requests(
                self._new_gigachat_client(target, timeout=default_timeout, max_retries=0))
        return self._gigachat_clients[cache_key]

    @staticmethod
    def _gigachat_text(content: Any) -> str:
        """Flatten OpenAI message content (str or list of blocks) to plain text.

        GigaChat messages carry a plain-string ``content``; multipart blocks and
        any ``cache_control`` markers are collapsed/dropped here.
        """
        if isinstance(content, list):
            parts: List[str] = []
            for block in content:
                if isinstance(block, dict):
                    if str(block.get("type") or "") in ("image_url", "image"):
                        # Explicit marker instead of a silent drop: the model
                        # (and the transcript reader) must know an image was
                        # present but our lane, not the model, could not carry it.
                        from ouroboros.llm_messages import own_lane_image_marker

                        parts.append(own_lane_image_marker("GigaChat", str(block.get("_caption") or "").strip()))
                        continue
                    parts.append(str(block.get("text", "")))
                else:
                    parts.append(str(block))
            return _TEXT_JOIN.join(parts)
        return str(content or "")

    @classmethod
    def _gigachat_function_result(cls, content: Any) -> str:
        """Return a function-result string that GigaChat accepts.

        GigaChat requires the ``function``-role message content to be a valid
        JSON document (it parses it server-side). Agent tool results are usually
        plain text (file contents, command output), so anything that isn't
        already valid JSON is wrapped as ``{"result": "<text>"}``.
        """
        text = cls._gigachat_text(content)
        try:
            json.loads(text)
            return text  # already valid JSON — pass through unchanged
        except Exception:
            return json.dumps({"result": text}, ensure_ascii=False)

    @classmethod
    def _gigachat_messages(cls, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Convert OpenAI-style messages to GigaChat's message list.

        Differences handled here:
        - role ``tool`` (a tool result) → role ``function`` with the function
          ``name`` resolved from the originating assistant ``tool_call_id``.
        - assistant ``tool_calls`` (a list) → a single ``function_call`` object.
          GigaChat supports ONE function call per turn, so parallel tool calls
          are collapsed to the first one.
        """
        messages = cls._normalize_system_message_placement(messages)
        out: List[Dict[str, Any]] = []
        call_id_to_name: Dict[str, str] = {}
        last_function_name: Optional[str] = None

        for msg in messages:
            role = str(msg.get("role") or "")

            if role == "tool":
                name = (
                    call_id_to_name.get(str(msg.get("tool_call_id") or ""))
                    or last_function_name
                    or "function"
                )
                out.append({
                    "role": "function",
                    "name": name,
                    "content": cls._gigachat_function_result(msg.get("content")),
                })
                continue

            effective_role = role if role in ("system", "user", "assistant") else "user"
            # GigaChat requires the system message to be the FIRST message and
            # rejects any later one ("system message must be the first message").
            # The agent injects system-reminders mid-conversation, so demote any
            # non-leading system message to a user message (keeps its content and
            # recency, which matters for reminders).
            if effective_role == "system" and out:
                effective_role = "user"

            gmsg: Dict[str, Any] = {
                "role": effective_role,
                "content": cls._gigachat_text(msg.get("content")),
            }

            tool_calls = msg.get("tool_calls")
            if role == "assistant" and tool_calls:
                # Record every id→name so following tool results resolve their
                # function name, but only the first call is sent to GigaChat.
                for tc in tool_calls:
                    if not isinstance(tc, dict):
                        continue
                    tcid = str(tc.get("id") or "")
                    tcname = str((tc.get("function") or {}).get("name") or "")
                    if tcid and tcname:
                        call_id_to_name[tcid] = tcname

                from ouroboros.llm_messages import normalize_tool_call_arguments_object

                first = tool_calls[0] if isinstance(tool_calls[0], dict) else {}
                fn = first.get("function") or {}
                name = str(fn.get("name") or "")
                gmsg["function_call"] = {
                    "name": name,
                    "arguments": normalize_tool_call_arguments_object(fn.get("arguments")),
                }
                last_function_name = name

            out.append(gmsg)

        return out

    def _chat_gigachat(
        self,
        target: Dict[str, Any],
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]],
        reasoning_effort: str,
        max_tokens: int,
        tool_choice: str,
        temperature: Optional[float] = None,
        timeout: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        target["requested_reasoning_effort"] = reasoning_effort

        client = self._get_gigachat_client(target, timeout=timeout)
        from ouroboros.llm_messages import system_spans

        # Where the fold puts each block of the leading system message, which placement keeps first and as it is
        # (``_normalize_system_message_placement``), for the readers of the sealed copy (``_attempt_request``).
        target.pop("wire_layout", None)
        if spans := system_spans(messages[0] if messages else None, _TEXT_JOIN):
            target["wire_layout"] = {"system_spans": spans}

        payload: Dict[str, Any] = {
            "model": str(target.get("resolved_model") or ""),
            "messages": self._gigachat_messages(messages),
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature

        functions = self._gigachat_functions(tools)
        if functions:
            payload["functions"] = functions
            # GigaChat accepts "auto"/"none" (or a specific {name}); it has no
            # strict "required", so anything else maps to "auto".
            payload["function_call"] = tool_choice if tool_choice in ("auto", "none") else "auto"

        # Current GigaChat-3 models can spend the full max_tokens budget on
        # hidden reasoning and return empty content/tool_calls when
        # reasoning_effort is sent. Keep the native path deterministic.

        from ouroboros.send_clock import stamp_clock_note

        # This lane bypasses the wire finalizer, so its Main clock line joins here,
        # before measurement and sealing. The library's transport retries are off
        # (``_get_gigachat_client``); an ordinary 401 refresh repeats these
        # sealed bytes without a fresher clock. A strict send never re-posts.
        candidate = bound_reply_allowance(target, _physical_candidate(stamp_clock_note(payload)))
        request = _attempt_request(target, candidate, source="llm.gigachat")

        effective_timeout = llm_transport_timeout_sec(timeout)

        def send():
            token = _ACCOUNTED_SEND.set(True)
            timeout_token = _ACCOUNTED_TIMEOUT.set(effective_timeout)
            try:
                return client.chat(candidate)
            finally:
                _ACCOUNTED_TIMEOUT.reset(timeout_token)
                _ACCOUNTED_SEND.reset(token)

        completion = _execute_candidate(
            request,
            limit_physical_send(target, send),
            _candidate_before_dispatch(candidate, request),
        )
        return self._normalize_gigachat_response(completion, target)

    def _normalize_gigachat_response(
        self,
        completion: Any,
        target: Dict[str, Any],
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """Convert a GigaChat ``ChatCompletion`` into (message, usage) dicts.

        A GigaChat ``function_call`` becomes a single OpenAI-style ``tool_calls``
        entry (arguments re-encoded as a JSON string). GigaChat exposes no
        automatic cost source, so the normalized usage reports ``cost=None``.
        """
        choices = getattr(completion, "choices", None) or []
        first = choices[0] if choices else None
        gmsg = getattr(first, "message", None) if first is not None else None

        content = (getattr(gmsg, "content", "") or "") if gmsg is not None else ""
        message: Dict[str, Any] = {"role": "assistant", "content": content}

        function_call = getattr(gmsg, "function_call", None) if gmsg is not None else None
        if function_call is not None:
            name = getattr(function_call, "name", "") or ""
            arguments = getattr(function_call, "arguments", None)
            if not isinstance(arguments, dict):
                arguments = {}
            try:
                args_str = json.dumps(arguments, ensure_ascii=False)
            except Exception:
                args_str = "{}"
            message["tool_calls"] = [{
                "id": "call_0",
                "type": "function",
                "function": {"name": name, "arguments": args_str},
            }]
            # OpenAI convention: content is None when the turn is a tool call.
            if not content:
                message["content"] = None

        usage_obj = getattr(completion, "usage", None)
        prompt_tokens = int(getattr(usage_obj, "prompt_tokens", 0) or 0) if usage_obj is not None else 0
        completion_tokens = int(getattr(usage_obj, "completion_tokens", 0) or 0) if usage_obj is not None else 0
        cached_tokens = int(getattr(usage_obj, "precached_prompt_tokens", 0) or 0) if usage_obj is not None else 0

        usage: Dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "cached_tokens": cached_tokens,
            "provider": str(target.get("provider") or "gigachat"),
            "resolved_model": str(target.get("usage_model") or target.get("resolved_model") or ""),
            "cost": None,
            "cost_final": False,
            # The counters above keep their billing shape; events read what was REPORTED (#1578).
            REPORTED_TOKENS_KEY: {name: token_count(getattr(usage_obj, attr, None)) for name, attr in (
                ("prompt_tokens", "prompt_tokens"), ("completion_tokens", "completion_tokens"),
                ("cached_tokens", "precached_prompt_tokens"))},
        }
        # The provider's cut marker survives normalization: consolidation refuses
        # a clipped correction by usage.response_finish_reason on every lane.
        if (reported := _bounded_response_metadata_label(getattr(completion, "model", None))) is not None:
            usage["reported_model"] = reported
        finish_reason = getattr(first, "finish_reason", None) if first is not None else None
        if isinstance(finish_reason, str) and finish_reason.strip():
            usage["response_finish_reason"] = finish_reason.strip()[:64]
        preserve_round_finish(usage, message, value=finish_reason,
                              present=sdk_choice_has_finish_reason(completion, finish_reason))

        if target.get("processing_preference"):
            from ouroboros._usage_response import processing_receipt

            usage["processing"] = processing_receipt(
                "gigachat", usage, requested=target["processing_preference"])
        attach_processing_receipt(target, usage)
        from ouroboros._usage_settlement import settled_cost_facts

        usage.update(settled_cost_facts(usage))  # the owner's tariff its attempt pinned (``manual_pricing``)
        return message, usage
