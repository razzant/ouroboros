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
import threading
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
    require_physical_dispatch_window,
)
from ouroboros.transport_custody import single_physical_send_active

log = logging.getLogger(__name__)

_TEXT_JOIN = ""  # what a message's blocks are folded with (``_gigachat_text``)

# The caller's socket timeout (seconds) while one accounted ``client.chat`` runs on its sender thread, else None.
_ACCOUNTED_TIMEOUT: contextvars.ContextVar[Optional[float]] = contextvars.ContextVar(
    "gigachat_accounted_timeout", default=None
)
_SENT_TOKEN: contextvars.ContextVar[Any] = contextvars.ContextVar("gigachat_sent_token", default=None)
_TOKEN_WAIT_POLL_SEC = 0.1


class _TokenLock:
    """The SDK holds its RLock across OAuth, including a refresh after 401.

    Only a contending sender polls its own dispatch window. The request hook
    checks again before sending, and chat POSTs stay outside the lock.
    """

    def __init__(self, lock: Any):
        self._lock = lock

    def __enter__(self) -> bool:
        if _ACCOUNTED_TIMEOUT.get() is None:
            return self._lock.acquire()
        wait = 0.0
        while not self._lock.acquire(timeout=wait):
            remaining = require_physical_dispatch_window()
            wait = min(_TOKEN_WAIT_POLL_SEC, remaining) if remaining is not None else _TOKEN_WAIT_POLL_SEC
        return True

    def __exit__(self, *exc) -> None:
        self._lock.release()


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
    call_timeout = _ACCOUNTED_TIMEOUT.get()
    if call_timeout is None:
        return
    import httpx

    request.extensions["timeout"] = physical_dispatch_timeout(httpx.Timeout(call_timeout)).as_dict()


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
    if _ACCOUNTED_TIMEOUT.get() is None or not single_physical_send_active() or response.status_code != 401:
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
    """Bind the token wait and the library's two lazy HTTP clients, ``_client`` and ``_auth_client``.

    Consumer-proven on the pinned ``gigachat`` 0.2.3 only. A synthetic stand-in
    without them keeps its construction timeout. A library client without them is
    logged as a gap: caller deadlines then narrow none of its socket timeouts.
    The trace comes last: a request refused before its bytes leaves the facts of the one before it.
    """
    from ouroboros.net_tls import freeze_http11_alpn

    bound = 0
    for name in ("_client", "_auth_client"):
        http = getattr(client, name, None)
        transports = [getattr(http, "_transport", None), *(getattr(http, "_mounts", None) or {}).values()]
        for transport in transports:
            pool = getattr(transport, "_pool", None)
            if pool is not None and not getattr(pool, "_http2", False):
                freeze_http11_alpn(getattr(pool, "_ssl_context", None))
                freeze_http11_alpn(getattr(pool, "_proxy_ssl_context", None))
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
    if bound < 2 and any(cls.__module__.split(".")[0] == "gigachat" for cls in type(client).__mro__):
        log.warning("GigaChat library client %s exposes %d of 2 HTTP clients: caller deadlines do not narrow "
                    "the socket timeouts of the rest, which keep their construction values", type(client).__name__, bound)
    lock = getattr(client, "_sync_token_lock", None)
    if lock is not None and not isinstance(lock, _TokenLock):
        client._sync_token_lock = _TokenLock(lock)
    return observe_model_posts(client)


_GIGACHAT_SDK_TLS_OPTIONS = {
    "GIGACHAT_CA_BUNDLE_FILE": "ca_bundle_file",
    "GIGACHAT_CERT_FILE": "cert_file",
    "GIGACHAT_KEY_FILE": "key_file",
}
_publication_lock = threading.Lock()


def _reset_publication_lock() -> None:
    global _publication_lock
    _publication_lock = threading.Lock()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_publication_lock)


def _gigachat_env_tls_paths() -> Dict[str, str]:
    # Fold case variants in os.environ order first so a later empty key overrides an earlier non-empty one (as Settings does).
    folded = {key.upper(): val for key, val in os.environ.items() if key.upper() in _GIGACHAT_SDK_TLS_OPTIONS}
    return {key: val for key, val in folded.items() if val}


def _gigachat_sdk_tls(
    paths: Optional[Dict[str, str]] = None, *, ignore_ca_bundle: bool = False
) -> Dict[str, Tuple[str, Any]]:
    from ouroboros.net_tls import _file_identity

    selected = paths if paths is not None else _gigachat_env_tls_paths()
    return {
        key: (val, _file_identity(val))
        for key, val in selected.items()
        if not (ignore_ca_bundle and key == "GIGACHAT_CA_BUNDLE_FILE")
    }


def _gigachat_trust(verify: bool) -> tuple:
    """Resolve the owner's bundle, the SDK's case-insensitive TLS settings and any default roots in use."""
    from ouroboros.net_tls import default_ssl_roots
    from ouroboros.net_transport import extra_ca_bundle

    bundle = extra_ca_bundle()
    sdk = _gigachat_sdk_tls(ignore_ca_bundle=bool(bundle))
    roots = default_ssl_roots() if verify and not bundle and "GIGACHAT_CA_BUNDLE_FILE" not in sdk else None
    return bundle, sdk, roots


def gigachat_client_options(target: Dict[str, Any], *, trust: Optional[tuple] = None) -> Dict[str, Any]:
    """What every client of the library is built with, the sender's and the model list's: the connection's own address,
    trust and auth."""
    from ouroboros.net_tls import default_ssl_context, ssl_context_for_bundle

    verify = bool(target.get("verify_ssl_certs", True))
    kwargs: Dict[str, Any] = {
        "scope": str(target.get("scope") or "GIGACHAT_API_PERS"),
        "verify_ssl_certs": verify,
    }
    bundle, sdk, roots = trust if trust is not None else _gigachat_trust(verify)
    has_ignored_sdk_ca = bool(bundle and not sdk and "GIGACHAT_CA_BUNDLE_FILE" in _gigachat_env_tls_paths())
    # With a client certificate httpx calls load_cert_chain() on the supplied context. Keep that context private.
    # When an overridden GIGACHAT_CA_BUNDLE_FILE exists in env, keep the explicit ca_bundle_file path so the
    # library's Settings precedence matches without handing out a shared context alongside ca_bundle_file.
    if verify and not sdk and not has_ignored_sdk_ca:
        kwargs["ssl_context"] = ssl_context_for_bundle(bundle) if bundle else default_ssl_context(roots)
    else:
        for env_key, option in _GIGACHAT_SDK_TLS_OPTIONS.items():
            if entry := sdk.get(env_key):
                if entry[0]:
                    kwargs[option] = entry[0]
        if bundle:
            kwargs["ca_bundle_file"] = bundle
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
        *,
        trust: Optional[tuple] = None,
    ):
        """Build a GigaChat library client for the given target."""
        try:
            from gigachat import GigaChat
        except ImportError as exc:  # pragma: no cover - exercised only without the dep
            raise RuntimeError(
                "The 'gigachat' package is required to use gigachat:: models. "
                "Install it with: pip install gigachat"
            ) from exc
        kwargs = gigachat_client_options(target, trust=trust)
        if timeout and timeout > 0:
            kwargs["timeout"] = float(timeout)
        if max_retries is not None:
            kwargs["max_retries"] = max_retries
        if trust is None:  # the probe owns its client outright
            return GigaChat(**kwargs)

        class SharedGigaChat(GigaChat):
            # In 0.2.3 a late 401 clears the *current* token before acquiring the refresh lock.
            # Expire just the object used for this POST. A sibling's replacement stays usable,
            # and the SDK still owns refresh, its lock and the decision whether to retry.
            @property
            def token(self):
                current = self._access_token
                if _ACCOUNTED_TIMEOUT.get() is not None:
                    _SENT_TOKEN.set(current)
                return current.access_token if current else None

            def _reset_token(self):
                if _ACCOUNTED_TIMEOUT.get() is None:
                    return super()._reset_token()
                rejected = _SENT_TOKEN.get()
                if rejected is not None:
                    rejected.expires_at = 1  # milliseconds since epoch; zero means no expiry

        return SharedGigaChat(**kwargs)

    def _get_gigachat_client(self, target: Dict[str, Any]):
        """Build (and cache) a GigaChat library client for the given target.

        Auth is the target's own connection: an authorization key (``credentials``
        + ``scope``, OAuth), an access token, or ``user``/``password`` (basic auth).
        ``_new_gigachat_client`` passes its key, user, password and token explicitly
        (empty included), so no other account's ``GIGACHAT_*`` auth from the
        environment answers for it. The library
        exchanges a key for a short-lived access token and refreshes it
        automatically, so caching the client across calls is safe. The SDK's TLS
        path variables (``GIGACHAT_CA_BUNDLE_FILE``, ``GIGACHAT_CERT_FILE``,
        ``GIGACHAT_KEY_FILE``) are resolved and passed explicitly on cached
        construction, with ``OUROBOROS_EXTRA_CA_BUNDLE`` taking ``ca_bundle_file``
        precedence; any other ``GIGACHAT_*`` setting present in the environment
        (e.g. ``GIGACHAT_PROFANITY_CHECK``) is picked up by the library itself —
        except transport retries: ``max_retries=0`` is passed explicitly (an
        init argument outranks ``GIGACHAT_MAX_RETRIES``), because one
        ``client.chat`` is one accounted physical attempt and a retry belongs
        to the host's own ladder, re-prepared and re-measured. The SDK's 401
        refresh still repeats the sealed bytes on ordinary calls; a strict
        single send surfaces the first refusal instead.
        The client is built with the route's default timeout (never the
        library's own thirty seconds); ``_bound_library_request`` gives each
        request its send's own, so shrinking task deadlines reuse one client
        and its OAuth access token."""
        from ouroboros.credential_refusal import gigachat_effective_access_token, require_gigachat_auth

        require_gigachat_auth(target)  # no usable auth: refuse before a client holds the environment's instead
        credentials = str(target.get("api_key") or "")
        user = str(target.get("user") or "")
        password = str(target.get("password") or "")
        scope = str(target.get("scope") or "GIGACHAT_API_PERS")
        base_url = str(target.get("base_url") or "")
        verify = bool(target.get("verify_ssl_certs", True))
        from ouroboros.net_transport import way_out

        # The connection and its effective access token are part of the client's identity: an explicit field (empty
        # included) outranks the environment, a named connection isolates itself from it, and the built-in one keeps
        # the operator's headless token — the one rule readiness and Provider Test share
        # (``gigachat_effective_access_token``). Without them one reused LLMClient handed a named connection the
        # built-in client's operator token whenever every other field matched.
        connection = str(target.get("connection") or "")
        token = gigachat_effective_access_token(target)
        cache_key = (credentials, user, password, scope, base_url, verify, connection, token, way_out(target))
        clients = self._gigachat_clients
        observed = clients.get(cache_key)
        trust = _gigachat_trust(verify)
        if observed is not None and observed[0] == trust:
            return observed[1]
        from ouroboros.net_tls import (
            _file_identity,
            _paths_walk_identities,
            _take_uncacheable,
            _walk_identities_changed,
            default_ssl_roots,
        )

        bundle, sdk, roots = trust
        sdk_paths = {k: v[0] for k, v in sdk.items() if v[0]}
        resolved_paths = {
            k: (os.path.realpath(path) if sdk[k][1] is not None else path)
            for k, path in sdk_paths.items()
        }
        resolved_sdk = {
            k: (resolved_paths[k], _file_identity(resolved_paths[k]))
            for k in sdk_paths
        }
        resolvable = [path for k, path in resolved_paths.items() if sdk[k][1] is not None]
        resolved_sdk_walk = _paths_walk_identities(resolvable) if resolvable else ()

        has_roots_file = bool(
            verify and sdk and not bundle and "GIGACHAT_CA_BUNDLE_FILE" not in sdk
            and roots and roots[0] != "ssl_cert_dir"
        )
        use_file_roots = bool(has_roots_file and roots[2] is not None)
        if use_file_roots:
            root_walk_before = _paths_walk_identities((roots[1],))
            resolved_root = os.path.realpath(roots[1])
            resolved_root_ident = _file_identity(resolved_root)
            root_resolved_walk = _paths_walk_identities((resolved_root,))
        else:
            root_walk_before = ()
            resolved_root = ""
            resolved_root_ident = None
            root_resolved_walk = ()

        _take_uncacheable()
        build_trust = (bundle, resolved_sdk, roots)
        client = _bind_library_requests(self._new_gigachat_client(
            target, timeout=llm_transport_timeout_sec(), max_retries=0, trust=build_trust))
        shared_ctx_uncacheable = _take_uncacheable()
        if (
            shared_ctx_uncacheable
            or any(sdk[k][1] is None or resolved_sdk[k][1] != sdk[k][1] for k in sdk_paths)
            or (has_roots_file and not use_file_roots)
            or _gigachat_sdk_tls(ignore_ca_bundle=bool(bundle)) != sdk
            or any(_file_identity(path) != resolved_sdk[k][1] for k, path in resolved_paths.items())
            or (resolvable and _walk_identities_changed(resolved_sdk_walk, _paths_walk_identities(resolvable)))
            or (
                use_file_roots and (
                    resolved_root_ident != roots[2]
                    or _file_identity(resolved_root) != resolved_root_ident
                    or _walk_identities_changed(root_walk_before, _paths_walk_identities((roots[1],)))
                    or _walk_identities_changed(root_resolved_walk, _paths_walk_identities((resolved_root,)))
                    or default_ssl_roots() != roots
                )
            )
        ):
            return client
        # Only publication is serialized. A concurrent builder may already have installed
        # this client generation, or another one which this call must not displace unless
        # re-reading trust outside the lock confirms this build is still current.
        while True:
            with _publication_lock:
                winner = clients.get(cache_key)
                if winner is not None and winner[0] == trust:
                    return winner[1]
                if winner is observed:
                    clients[cache_key] = (trust, client)
                    return client
                observed = winner
            if _gigachat_trust(verify) != trust:
                return client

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

        client = self._get_gigachat_client(target)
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
            token = _ACCOUNTED_TIMEOUT.set(effective_timeout)
            generation = _SENT_TOKEN.set(None)
            try:
                return client.chat(candidate)
            finally:
                _SENT_TOKEN.reset(generation)
                _ACCOUNTED_TIMEOUT.reset(token)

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
