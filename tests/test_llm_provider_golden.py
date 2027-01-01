"""Golden characterisation of every provider route in ``ouroboros/llm.py``.

The fixtures in ``tests/fixtures/llm_golden/`` record, per route, the exact
projection a route produces: the resolved provider target, the client the route
constructs (base url, header set, retry policy, proxy trust), every request
payload actually handed to a transport, the canonical byte digest of that
payload, the physical-attempt ledger rows the send produced, and the
``(message, usage)`` the route returns.

Nothing here touches the network: the OpenAI SDK, ``requests``, ``httpx`` and
the ``gigachat`` library are replaced by recording fakes driven by a scripted
response queue, and no fixture contains a real credential (every key is an
obviously synthetic ``*-fixture-key``).

The digests make the golden byte-level: reordering a payload key, adding a
header, resolving a different model slot, or changing the retry/fallback order
changes a recorded digest or the recorded attempt sequence and fails here.

Regenerating (deliberate re-baselining only — every diff must be explained):

    ~/ouro/venv/bin/python tests/test_llm_provider_golden.py --write
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import hashlib
import json
import os
import pathlib
import ssl
import sys
import tempfile

from tests._ollama import install_http as install_http
import types
from typing import Any, Dict, List, Optional
from unittest import mock

import pytest

REPO = pathlib.Path(__file__).parents[1]
if str(REPO) not in sys.path:  # allows the ``--write`` entry point below
    sys.path.insert(0, str(REPO))

from ouroboros import llm as llm_module  # noqa: E402
from ouroboros.llm import LLMClient  # noqa: E402

FIXTURE_DIR = REPO / "tests" / "fixtures" / "llm_golden"

# Every environment name any route reads. Cleared before each case in any letter
# case, as GigaChat's library reads its own, so a host export can never leak into
# a recorded projection.
_ROUTE_ENV_NAMES = (
    "OPENROUTER_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "OPENAI_ORG_ID",
    "OPENAI_PROJECT_ID",
    "OPENAI_CUSTOM_HEADERS",
    "OPENAI_COMPATIBLE_API_KEY",
    "OPENAI_COMPATIBLE_BASE_URL",
    "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED",
    "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE",
    "ANTHROPIC_API_KEY",
    "MINIMAX_API_KEY",
    "MINIMAX_REGION",
    "CLOUDRU_FOUNDATION_MODELS_API_KEY",
    "CLOUDRU_FOUNDATION_MODELS_BASE_URL",
    "GIGACHAT_CREDENTIALS",
    "GIGACHAT_USER",
    "GIGACHAT_PASSWORD",
    "GIGACHAT_ACCESS_TOKEN",
    "GIGACHAT_BASE_URL",
    "GIGACHAT_SCOPE",
    "GIGACHAT_VERIFY_SSL_CERTS",
    "GIGACHAT_CERT_FILE",
    "GIGACHAT_KEY_FILE",
    "GIGACHAT_KEY_FILE_PASSWORD",
    "GIGACHAT_CA_BUNDLE_FILE",
    "OUROBOROS_EXTRA_CA_BUNDLE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "LOCAL_MODEL_PORT",
    "OUROBOROS_OR_PROVIDER",
    "OUROBOROS_RETURN_REASONING",
    "OUROBOROS_MAIN_WEB_SEARCH",
    "OUROBOROS_MAIN_WEB_SEARCH_ENGINE",
    "OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS",
    "OUROBOROS_PROMPT_CACHE_TTL",
    "OUROBOROS_RUB_USD_RATE",
    "OUROBOROS_MODEL",
    "OUROBOROS_MODEL_HEAVY",
    "OUROBOROS_MODEL_LIGHT",
    "OUROBOROS_LLM_TRANSPORT_READ_TIMEOUT_SEC",
    "OUROBOROS_OBSERVABILITY_KEEP_RAW",
    "OUROBOROS_CONNECTIONS",
    "OUROBOROS_MODEL_ACCOUNTS",
    "OUROBOROS_MODEL_CONTEXT_WINDOWS",
    "OUROBOROS_PROCESSING_PREFERENCE",
    "OUROBOROS_MODEL_PROCESSING_PREFERENCES",
    "OUROBOROS_PROXY_LOOKUP_FORBIDDEN",
)

# Class-level caches LLMClient uses as process-global memory. Reset per case.
_CLASS_CACHE_NAMES = (
    "_SUPPORTED_PARAMS_CACHE",
    "_CONTEXT_LENGTH_CACHE",
)


# ---------------------------------------------------------------------------
# Synthetic provider failure. NOT a copy of any provider SDK type: it carries
# only the structural attributes llm.py reads (status_code / body / code).
# ---------------------------------------------------------------------------
class FixtureProviderError(Exception):
    """A scripted transport failure with provider-shaped structured facts."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        code: str = "",
        error_type: str = "",
        body: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(message)
        if status_code is not None:
            self.status_code = int(status_code)
        if code:
            self.code = code
        if error_type:
            self.type = error_type
        if body is not None:
            self.body = body


def _canonical(payload: Any) -> bytes:
    return json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        allow_nan=False, default=str,
    ).encode("utf-8")


def _digest(payload: Any) -> str:
    return hashlib.sha256(_canonical(payload)).hexdigest()


def _jsonable(value: Any) -> Any:
    return json.loads(json.dumps(value, default=_projected_object))


def _projected_object(value: Any) -> Any:
    """What the record keeps of an object JSON has no form for: a TLS context by its checks, never by its address."""
    if isinstance(value, ssl.SSLContext):
        return {"verify_mode": value.verify_mode.name, "check_hostname": value.check_hostname}
    return str(value)


class _Recorder:
    """Collects the ordered transport observations of one case."""

    def __init__(self, script: List[Dict[str, Any]]) -> None:
        self.script = list(script)
        self.sends: List[Dict[str, Any]] = []
        self.pricing_calls: List[Dict[str, Any]] = []
        self.sleeps: List[float] = []

    def next_step(self, transport: str) -> Dict[str, Any]:
        if not self.script:
            raise AssertionError(
                f"transport {transport} asked for send #{len(self.sends) + 1} "
                "but the fixture script is exhausted"
            )
        return self.script.pop(0)

    def record(self, transport: str, *, payload: Dict[str, Any], **extra: Any) -> Dict[str, Any]:
        step = self.next_step(transport)
        row: Dict[str, Any] = {"transport": transport}
        row.update({key: _jsonable(value) for key, value in extra.items()})
        row["payload"] = _jsonable(payload)
        row["payload_sha256"] = _digest(payload)
        self.sends.append(row)
        return step


# ---------------------------------------------------------------------------
# Fake transports
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, body: Dict[str, Any]) -> None:
        self._body = body

    def model_dump(self) -> Dict[str, Any]:
        return copy.deepcopy(self._body)

    @property
    def choices(self) -> Any:
        raw = self._body.get("choices") or []
        return [types.SimpleNamespace(message=types.SimpleNamespace(**(c.get("message") or {}))) for c in raw]

    @property
    def usage(self) -> Any:
        return types.SimpleNamespace(**(self._body.get("usage") or {}))


def _raise_step(step: Dict[str, Any]) -> None:
    raise FixtureProviderError(
        str(step.get("message") or "scripted failure"),
        status_code=step.get("status_code"),
        code=str(step.get("code") or ""),
        error_type=str(step.get("error_type") or ""),
        body=step.get("body"),
    )


def _resolve_step(step: Dict[str, Any]) -> Any:
    if step.get("kind") == "error":
        _raise_step(step)
    return _FakeResponse(step.get("body") or {})


class _FakeCompletions:
    def __init__(self, client: "_FakeOpenAI") -> None:
        self._client = client

    def create(self, **kwargs: Any) -> Any:
        step = self._client.recorder.record(
            "openai.chat.completions.create",
            payload=kwargs,
            client=self._client.observed,
        )
        return _resolve_step(step)


class _FakeOpenAI:
    recorder: _Recorder

    def __init__(self, **kwargs: Any) -> None:
        http_client = kwargs.get("http_client")
        self._client = http_client
        # Direct OpenAI construction reconciles the SDK's header map with the resolved account.
        self._custom_headers = dict(kwargs.get("default_headers") or {})
        self.observed = {
            "api_key": kwargs.get("api_key"),
            "base_url": kwargs.get("base_url"),
            "default_headers": kwargs.get("default_headers"),
            "max_retries": kwargs.get("max_retries"),
            "http_client": getattr(http_client, "observed", None),
        }
        self._options: Dict[str, Any] = {}
        chat = types.SimpleNamespace()
        chat.completions = _FakeCompletions(self)
        self.chat = chat

    def with_options(self, **options: Any) -> "_FakeOpenAI":
        clone = copy.copy(self)
        clone.observed = dict(self.observed, request_options=_jsonable(options))
        chat = types.SimpleNamespace()
        chat.completions = _FakeCompletions(clone)
        clone.chat = chat
        return clone


class _FakeHttpxClient:
    recorder: _Recorder

    def __init__(self, **kwargs: Any) -> None:
        timeout = kwargs.get("timeout")
        self.follow_redirects = kwargs.get("follow_redirects", False)  # httpx's own default
        self.observed = {
            "trust_env": kwargs.get("trust_env"),
            "mounts": kwargs.get("mounts"),
            "timeout": {
                "connect": getattr(timeout, "connect", None),
                "read": getattr(timeout, "read", None),
                "write": getattr(timeout, "write", None),
                "pool": getattr(timeout, "pool", None),
            },
        }

    def close(self) -> None:
        return None


class _FakeRequestsResponse:
    def __init__(self, step: Dict[str, Any], url: str) -> None:
        self.status_code = int(step.get("status_code") or 200)
        self.reason = str(step.get("reason") or "OK")
        self.url = url
        self._json = step.get("json") or {}
        self.text = str(step.get("text") or json.dumps(self._json, ensure_ascii=False))

    def json(self) -> Any:
        return copy.deepcopy(self._json)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            import requests

            raise requests.HTTPError(f"{self.status_code} for url {self.url}", response=self)


def _install_fakes(stack: contextlib.ExitStack, recorder: _Recorder, spec: Dict[str, Any]) -> None:
    import httpx
    import requests

    openai_cls = type("_CaseOpenAI", (_FakeOpenAI,), {"recorder": recorder})
    httpx_cls = type("_CaseHttpx", (_FakeHttpxClient,), {"recorder": recorder})
    stack.enter_context(mock.patch("openai.OpenAI", openai_cls))
    stack.enter_context(mock.patch.object(httpx, "Client", httpx_cls))
    for lookup in ("getproxies", "getproxies_environment"):  # no proxy of the host in a recorded route
        stack.enter_context(mock.patch(f"urllib.request.{lookup}", dict))
    if spec.get("model_operation"):
        _install_model_operation_fake(stack, recorder, spec)

    def _post(url: str, *, headers: Optional[Dict[str, str]] = None, json: Any = None,
              timeout: Any = None, trust_env: Any = None, **_rest: Any) -> Any:
        step = recorder.record(
            "requests.post",
            payload=json or {},
            url=url,
            headers=headers or {},
            timeout=timeout,
            session_trust_env=trust_env,
        )
        if step.get("kind") == "error":
            _raise_step(step)
        return _FakeRequestsResponse(step, url)

    def _get(url: str, *, headers: Optional[Dict[str, str]] = None, timeout: Any = None,
             **_rest: Any) -> Any:
        step = recorder.record(
            "requests.get",
            payload={},
            url=url,
            headers=sorted((headers or {}).keys()),
            timeout=timeout,
        )
        if step.get("kind") == "error":
            _raise_step(step)
        return _FakeRequestsResponse(step, url)

    class _FakeSession:
        def __init__(self) -> None:
            self.trust_env = True

        def __enter__(self) -> "_FakeSession":
            return self

        def __exit__(self, *_exc: Any) -> None:
            return None

        def post(self, url: str, **kwargs: Any) -> Any:
            return _post(url, trust_env=self.trust_env, **kwargs)

    stack.enter_context(mock.patch.object(requests, "post", _post))
    stack.enter_context(mock.patch.object(requests, "get", _get))
    stack.enter_context(mock.patch.object(requests, "Session", _FakeSession))

    # The gigachat library is optional; a synthetic module keeps the lane
    # replayable on a host (or CI runner) that never installed it. A chat runs the
    # request hooks the route put on the library's HTTP client, so the recorded
    # timeout is the one its request carries, beside the client's own.
    class _FakeGigaChat:
        def __init__(self, **kwargs: Any) -> None:
            self.observed = _jsonable(kwargs)
            self._client = types.SimpleNamespace(event_hooks={"request": [], "response": []})
            self._auth_client = types.SimpleNamespace(event_hooks={"request": [], "response": []})

        def chat(self, payload: Dict[str, Any]) -> Any:
            request = httpx.Request(
                "POST", "https://gigachat.fixture.invalid/chat/completions", content=_canonical(payload),
                extensions={"timeout": httpx.Timeout(self.observed["timeout"]).as_dict()})
            for hook in self._client.event_hooks["request"]:
                hook(request)
            step = recorder.record("gigachat.chat", payload=payload, client=self.observed,
                                   timeout=request.extensions["timeout"])
            if step.get("kind") == "error":
                _raise_step(step)
            return _gigachat_completion(step.get("body") or {})

    gigachat_module = types.ModuleType("gigachat")
    gigachat_module.GigaChat = _FakeGigaChat  # type: ignore[attr-defined]

    # Same for the Anthropic SDK used by the provider-owned web_search tool.
    class _FakeAnthropic:
        def __init__(self, **kwargs: Any) -> None:
            self.observed = _jsonable(kwargs)
            self.messages = types.SimpleNamespace(create=self._create)

        def _create(self, **payload: Any) -> Any:
            step = recorder.record("anthropic.messages.create", payload=payload, client=self.observed)
            return _resolve_step(step)

    anthropic_module = types.ModuleType("anthropic")
    anthropic_module.Anthropic = _FakeAnthropic  # type: ignore[attr-defined]
    # Restore only our SDK doubles; modules first imported by the call must stay registered.
    sdk_modules = stack.enter_context(pytest.MonkeyPatch.context())
    sdk_modules.setitem(sys.modules, "gigachat", gigachat_module)
    sdk_modules.setitem(sys.modules, "anthropic", anthropic_module)

    # Deterministic reroute affinity: the production key folds in time_ns().
    stack.enter_context(mock.patch("time.time_ns", lambda: 1_700_000_000_000_000_000))
    stack.enter_context(mock.patch("time.sleep", recorder.sleeps.append))

    # Cost projection: record the exact arguments each lane hands the pricer.
    estimate = spec.get("pricing_estimate", None)

    def _estimate_cost_optional(model: str, prompt_tokens: int, completion_tokens: int,
                                **kwargs: Any) -> Optional[float]:
        recorder.pricing_calls.append(_jsonable({
            "model": model,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            **kwargs,
        }))
        return estimate

    import ouroboros.pricing as pricing_module
    import ouroboros.usage_accounting as usage_module

    stack.enter_context(
        mock.patch.object(pricing_module, "estimate_cost_optional", _estimate_cost_optional)
    )
    # The ledger's own admission pricer holds its own import-time reference and
    # would otherwise reach the live catalog (and the process-global pricing
    # cache) from inside a recorded route.
    stack.enter_context(mock.patch.object(
        usage_module, "estimate_cost_optional", lambda *_a, **_k: 0.001
    ))
    for name in ("_cached_pricing", "_pricing_fetched_at", "_pricing_observed_at", "_pricing_retry_after",
                 "_cloudru_cached_keys", "_cloudru_readers", "_pricing_fetch_in_progress"):
        # A cold missing quote starts a cooldown, which must not leak between replays.
        stack.enter_context(mock.patch.object(pricing_module, name, type(getattr(pricing_module, name))()))

    ctx_len = spec.get("local_context_length")
    if ctx_len is not None:
        import ouroboros.local_model as local_model_module

        stack.enter_context(mock.patch.object(
            local_model_module, "get_manager",

            lambda: types.SimpleNamespace(serving_context_evidence=lambda: {
                "context_window": int(ctx_len) if ctx_len else None, "confirmed": bool(ctx_len)},
                measure_prepared_input=lambda payload: {"supported": False}),
        ))


def _gigachat_completion(body: Dict[str, Any]) -> Any:
    """Build a GigaChat-library-shaped completion object from fixture JSON."""
    message = body.get("message") or {}
    function_call = message.get("function_call")
    gmsg = types.SimpleNamespace(
        content=message.get("content", ""),
        function_call=types.SimpleNamespace(**function_call) if function_call else None,
    )
    usage = body.get("usage")
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(message=gmsg)],
        usage=types.SimpleNamespace(**usage) if usage else None,
    )


def _install_model_operation_fake(stack: contextlib.ExitStack, recorder: _Recorder, spec: dict) -> None:
    """Record model operations without pretending they use Chat Completions JSON.

    Reuse the owned-gateway fake and the real LLM/ledger/CAS adapter. A retried
    control POST with the same idempotency key remains one physical send.
    """
    from ouroboros import llm_claudexor
    from tests.test_llm_claudexor import Gateway, result

    class ModelGateway(Gateway):
        def create_model_operation(self, ref, *, timeout_sec=None, idempotency_key):
            if idempotency_key not in self.accepted_operations:
                payload = self.uploads[-1][0]
                step = recorder.record("claudexor.model_operation", payload=payload)
                if step.get("kind") == "error" and step.get("code") != "provider_policy_refusal":
                    _raise_step(step)
                value = copy.deepcopy(step.get("model_result") or result(outcome="failed", problem={
                    "code": step.get("code"), "message": step.get("message")}, route={
                    "source": payload["source"], "model": payload["model"],
                    "credentialProfileId": "conformance-profile", "accountFingerprint": "conformance-identity"}))
                index = len(self.accepted_operations)
                if index == 0:
                    self.results[0], self.dispatch[0] = value, "response_received"
                else:
                    self.results.append(value)
                    self.dispatch.append("response_received")
            return super().create_model_operation(ref, idempotency_key=idempotency_key, timeout_sec=timeout_sec)

        def get_model_result(self, operation_id, *, expected_ref, timeout_sec=None, raw_bytes=False):
            # Caller timeout binds this actual control read, NOT generation duration.
            recorder.sends[int(operation_id.removeprefix("op-"))]["timeout"] = timeout_sec
            return super().get_model_result(operation_id, expected_ref=expected_ref,
                                           timeout_sec=timeout_sec, raw_bytes=raw_bytes)

    gateway = ModelGateway()
    gateway.lose_create = bool(spec.get("lose_model_create_reply"))
    gateway.pending = bool(spec.get("cancel_model_after_create"))
    recorder.model_gateway = gateway
    stack.enter_context(mock.patch.object(llm_claudexor, "ensure_owned_gateway", lambda **_kw: gateway))


# ---------------------------------------------------------------------------
# Case execution
# ---------------------------------------------------------------------------
def _ledger_projection(root: pathlib.Path) -> List[Dict[str, Any]]:
    """Ordered physical attempts (by their first transition) with their stable
    accounting facts. The usage store keeps one current row per attempt, so the
    golden records its final state and durable row revisions (state transitions
    and retained evidence updates) under the historical ``transitions`` key."""
    from tests._usage_store_testing import attempt_rows_in_start_order

    attempts: List[Dict[str, Any]] = []
    for row in attempt_rows_in_start_order(root):
        entry = {
            "source": row.get("source"),
            "model": row.get("model"),
            "provider": row.get("provider"),
            "candidate_raw_sha256": row.get("candidate_raw_sha256"),
            "candidate_raw_size_bytes": row.get("candidate_raw_size_bytes"),
            "candidate_measurement_kind": row.get("candidate_measurement_kind"),
            "state": row.get("state"),
            "transitions": row.get("revision"),
        }
        if row.get("state") == "settled":
            entry["prompt_cache_ttl"] = row.get("prompt_cache_ttl")
            entry["cost_final"] = row.get("cost_final")
        attempts.append(entry)
    return attempts


def _call_route(client: LLMClient, call: Dict[str, Any]) -> Any:
    # Deep-copied: a route may legitimately mutate an argument in place
    # (``add_usage`` accumulates into ``total``), and the fixture must describe
    # the call, not carry the residue of the last replay.
    call = copy.deepcopy(call)
    kind = str(call.get("kind") or "method")
    if kind == "resolve_target":
        return client._resolve_remote_target(call["model"])
    if kind == "build_kwargs":
        target = client._resolve_remote_target(call["model"])
        args = call.get("args") or {}
        return client._build_remote_kwargs(
            target,
            args.get("messages") or [],
            args.get("reasoning_effort", "medium"),
            int(args.get("max_tokens", 1024)),
            args.get("tool_choice", "auto"),
            args.get("temperature"),
            args.get("tools"),
            **{k: v for k, v in args.items() if k in {
                "skip_capability_fetch", "allow_server_web_search", "response_format",
                "cache_affinity", "bypass_response_cache",
            }},
        )
    if kind == "method":
        return getattr(client, call["name"])(**(call.get("kwargs") or {}))
    if kind == "function":
        return getattr(llm_module, call["name"])(**(call.get("kwargs") or {}))
    if kind == "sequence":
        return [_call_route(client, step) for step in call["calls"]]
    raise AssertionError(f"unknown call kind {kind!r}")


def _observe(spec: Dict[str, Any]) -> Dict[str, Any]:
    recorder = _Recorder(spec.get("transport") or [])
    root = pathlib.Path(tempfile.mkdtemp(prefix="llm_golden_"))
    (root / "state").mkdir(parents=True, exist_ok=True)
    saved_caches = {name: copy.deepcopy(getattr(LLMClient, name)) for name in _CLASS_CACHE_NAMES}
    saved_flags = (LLMClient._SUPPORTED_PARAMS_FETCHED, LLMClient._CAPABILITIES_FETCH_OK)
    observed: Dict[str, Any] = {}
    with contextlib.ExitStack() as stack:
        env = stack.enter_context(mock.patch.dict(os.environ, {}, clear=False))
        del env
        for name in [key for key in os.environ if key.upper() in _ROUTE_ENV_NAMES]:
            del os.environ[name]
        os.environ["OUROBOROS_DATA_DIR"] = str(root)
        os.environ["OUROBOROS_SETTINGS_PATH"] = str(root / "settings.json")
        os.environ["TOTAL_BUDGET"] = str(spec.get("total_budget", 1000))
        for key, value in (spec.get("env") or {}).items():
            os.environ[key] = str(value)

        # Route code still reads the frozen ``config.DATA_DIR`` constant (the subscription
        # lane, stream evidence), so the env override alone would let host state leak into
        # (and a case's writes leak out of) a recorded projection.
        import ouroboros.config as config_module

        stack.enter_context(mock.patch.object(config_module, "DATA_DIR", root))
        stack.enter_context(mock.patch.object(config_module, "SETTINGS_PATH", root / "settings.json"))

        for name in _CLASS_CACHE_NAMES:
            setattr(LLMClient, name, type(saved_caches[name])())
        LLMClient._SUPPORTED_PARAMS_FETCHED = bool(spec.get("capabilities_fetched", True))
        LLMClient._CAPABILITIES_FETCH_OK = bool(spec.get("capabilities_fetch_ok", True))
        for model_id, params in (spec.get("supported_parameters") or {}).items():
            LLMClient._SUPPORTED_PARAMS_CACHE[model_id] = set(params)

        durable = spec.get("durable_evidence") or {}
        if durable:  # rows older releases learned: negative controls, never dispatch authority
            from tests._shared import write_legacy_capability_rows

            write_legacy_capability_rows(root, **durable)

        _install_fakes(stack, recorder, spec)
        if "builtin_openrouter_endpoint" in spec:
            from ouroboros import openrouter_attribution

            stack.enter_context(mock.patch.object(openrouter_attribution, "OPENROUTER_BASE_URL", spec["builtin_openrouter_endpoint"]))

        client_args = spec.get("client") or {}
        client = LLMClient(**client_args)
        call = copy.deepcopy(spec["call"])
        if spec.get("cancel_model_after_create"):
            call["kwargs"]["model_poll_control"] = lambda: "cancelled" if recorder.model_gateway.accepted_operations else None
        try:
            # An empty call context, for the same reason as the env and class caches
            # above: a per-call disclosure (effort clamp note, last physical attempt)
            # another test staged on this worker must not ride into the projection.
            result = contextvars.Context().run(_call_route, client, call)
        except BaseException as exc:  # noqa: BLE001 - the raise IS the projection
            observed["raised"] = {"type": type(exc).__name__, "message": str(exc)}
            if spec.get("model_operation"):
                observed["raised"].update(code=getattr(exc, "code", ""), control_reason=getattr(exc, "control_reason", ""))
        else:
            observed["returned"] = _project_result(result, str(spec["call"].get("project") or ""))

    for name, value in saved_caches.items():
        setattr(LLMClient, name, value)
    LLMClient._SUPPORTED_PARAMS_FETCHED, LLMClient._CAPABILITIES_FETCH_OK = saved_flags

    observed["sends"] = recorder.sends
    if recorder.sleeps:
        observed["transport_sleeps"] = [round(float(v), 3) for v in recorder.sleeps]
    if recorder.pricing_calls:
        observed["pricing_calls"] = recorder.pricing_calls
    ledger = _ledger_projection(root)
    if ledger:
        observed["physical_attempts"] = ledger
    observed["unused_script_steps"] = len(recorder.script)
    if spec.get("model_operation"):
        gateway = recorder.model_gateway
        observed["model_control"] = {"create_posts": len(gateway.creates), "operations": len(gateway.accepted_operations),
                                     "unique_create_keys": len(set(gateway.creates)), "cancels": gateway.cancels}
    return _jsonable(observed)


def _project_result(result: Any, projector: str = "") -> Any:
    if projector == "pricing_catalog":
        # A pricing row is a tuple subclass whose prompt-length tiers live on an
        # attribute JSON would silently drop.
        return {
            model_id: {
                "base": list(row),
                "tiers": [[int(size), list(tier)] for size, tier in getattr(row, "tiers", ())],
            }
            for model_id, row in sorted((result or {}).items())
        }
    if isinstance(result, tuple) and len(result) == 2 and isinstance(result[1], dict):
        message, usage = result
        usage = dict(usage)
        attempt_ids = usage.pop("ledger_attempt_ids", None)
        # The request-wire disclosure carries a per-process random attempt id
        # (upstream request_wire train). Project it to a stable presence flag,
        # exactly like the attempt-id ledger above: the golden pins that the
        # disclosure names AN attempt, never which random id it drew.
        if isinstance(usage.get("request_wire"), dict):
            wire = dict(usage["request_wire"])
            if "attempt_id" in wire:
                wire["attempt_id_present"] = bool(wire.pop("attempt_id"))
            usage["request_wire"] = wire
        projected: Dict[str, Any] = {"message": _jsonable(message), "usage": _jsonable(usage)}
        if attempt_ids is not None:
            projected["ledger_attempt_count"] = len(attempt_ids)
        return projected
    if isinstance(result, dict):
        return {"value": _jsonable(result), "value_sha256": _digest(result)}
    if hasattr(result, "model_dump"):
        return {"value": _jsonable(result.model_dump())}
    return {"value": _jsonable(result)}


# ---------------------------------------------------------------------------
# The table-driven replay
# ---------------------------------------------------------------------------
def _load_files() -> List[pathlib.Path]:
    return sorted(FIXTURE_DIR.glob("*.json"))


def _load_cases() -> List[Dict[str, Any]]:
    cases: List[Dict[str, Any]] = []
    for path in _load_files():
        payload = json.loads(path.read_text(encoding="utf-8"))
        for case in payload["cases"]:
            case = dict(case)
            case["_file"] = path.name
            cases.append(case)
    return cases


_CASES = _load_cases()


_CARRIER_ENDPOINT = "http://127.0.0.1:19876/carrier-only-sentinel"
_WIRE_CASES = [case for case in _CASES if case['id'] in {
    'openrouter.dispatch.happy_path', 'openai.dispatch.happy_path',
    'compatible.dispatch.happy_path', 'cloudru.dispatch.happy_path',
    'minimax.dispatch.happy_path', 'anthropic.dispatch.happy_path',
    'gigachat.dispatch.happy_path', 'openrouter.dispatch.tool_call_response',
    'openrouter.dispatch.no_proxy_client',
}]


@pytest.mark.parametrize('case', _WIRE_CASES, ids=lambda case: case['id'])
def test_capability_carrier_never_enters_provider_wire_or_attempt_ledger(monkeypatch, case):
    from ouroboros import llm_routing
    resolve = llm_routing.resolve_target
    seen = []

    def with_metadata(*args, **kwargs):
        target = resolve(*args, **kwargs)
        target['capability_route']['dispatch_base_url'] = _CARRIER_ENDPOINT
        seen.append(target)
        return target

    monkeypatch.setattr(llm_routing, 'resolve_target', with_metadata)
    observed = _observe(case['spec'])
    assert seen, 'the real dispatch must receive a target carrying the snapshot'
    assert observed == case['expected']
    serialized = json.dumps(observed)
    assert 'capability_route' not in serialized
    assert _CARRIER_ENDPOINT not in serialized


def test_golden_fixture_ids_are_unique_and_documented():
    ids = [case["id"] for case in _CASES]
    assert len(ids) == len(set(ids)), "duplicate golden case id"
    for case in _CASES:
        assert case.get("route"), f"{case['id']} has no route description"


def test_llm_provider_route_matches_golden(subtests):
    for case in _CASES:
        with subtests.test(case=case):
            observed = _observe(case["spec"])
            assert observed == case["expected"], (
                f"route {case['id']} drifted from {case['_file']}:\n"
                f"observed={json.dumps(observed, indent=2, sort_keys=True)}"
            )


@pytest.mark.parametrize("case_id", [
    "anthropic.dispatch.http_error_param_retry",
    "fallback.exception.mandatory_effort_floor_learned",
])
def test_retry_hint_without_a_matching_response_does_not_resend(case_id):
    """Keep the earlier incomplete transport inputs as controls for the two successful retries."""
    case = next(case for case in _CASES if case["id"] == case_id)
    spec = copy.deepcopy(case["spec"])
    first = spec["transport"][0]
    if first["kind"] == "response":
        # The old fake showed a hint in the exception preview but returned {} from json().
        first["text"] = json.dumps(first.pop("json"))
        url = case["expected"]["sends"][0]["url"]
        refused = {"type": "HTTPError", "message": f"400 Bad Request for url {url}: {first['text']}"}
    else:
        # The exception alone cannot establish that no billable work preceded the refusal.
        first.pop("body")
        refused = {"type": "FixtureProviderError", "message": first["message"]}

    observed = _observe(spec)
    assert observed["raised"] == refused
    assert observed["sends"] == case["expected"]["sends"][:1]
    assert observed["physical_attempts"] == case["expected"]["physical_attempts"][:1]
    assert observed["unused_script_steps"] == 1


def test_openrouter_target_golden_ignores_ambient_connections(monkeypatch):
    case = next(case for case in _CASES if case["id"] == "target.openrouter_default")
    monkeypatch.setenv("OUROBOROS_CONNECTIONS", '[{"kind":"openrouter","name":"default","enabled":false}]')
    assert _observe(case["spec"]) == case["expected"]


def test_openai_target_golden_ignores_ambient_sdk_account(monkeypatch):
    case = next(case for case in _CASES if case["id"] == "target.openai_direct")
    monkeypatch.setenv("OPENAI_ORG_ID", "ambient-fixture-org")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "ambient-fixture-project")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "OpenAI-Project: ambient-header-project")
    assert _observe(case["spec"]) == case["expected"]

    spec = copy.deepcopy(case["spec"])
    spec["env"].update(OPENAI_ORG_ID="", OPENAI_PROJECT_ID="explicit-fixture-project",
                       OPENAI_CUSTOM_HEADERS="OpenAI-Project: explicit-header-project")
    assert _observe(spec)["returned"]["value"]["sdk_account"] == {
        "organization": "", "project": "explicit-header-project",
    }


@pytest.mark.parametrize("role", ["", "main"])
def test_processing_environment_isolated_but_explicit_case_options_apply(monkeypatch, role):
    case = next(case for case in _CASES if case["id"] == "openai.dispatch.happy_path")
    spec = copy.deepcopy(case["spec"])
    if role:
        spec["call"]["kwargs"]["model_role"] = role
    monkeypatch.setenv("OUROBOROS_PROCESSING_PREFERENCE", "fast")
    monkeypatch.setenv("OUROBOROS_MODEL_PROCESSING_PREFERENCES", '{"main":"economy"}')
    assert _observe(spec) == case["expected"]
    key = "OUROBOROS_MODEL_PROCESSING_PREFERENCES" if role else "OUROBOROS_PROCESSING_PREFERENCE"
    spec.setdefault("env", {})[key] = '{"main":"standard"}' if role else "standard"
    explicit = _observe(spec)
    assert explicit["sends"][0]["payload"]["service_tier"] == "default"
    assert explicit["returned"]["usage"]["processing"]["requested"] == "standard"


def test_call_context_left_by_an_earlier_test_does_not_reach_the_replay():
    """A parallel worker runs other modules first; a per-call disclosure one of them
    staged and never consumed (a native effort mapping built without a send) must not
    be attributed to the recorded route."""
    from ouroboros.llm_capability_policy import _EFFORT_CLAMP_CVAR

    case = next(case for case in _CASES if case["id"] == "anthropic.dispatch.happy_path")
    token = _EFFORT_CLAMP_CVAR.set({
        "requested": "ultra", "applied": "max", "reason": "provider_wire_mapping", "model": "future",
    })
    try:
        assert _observe(case["spec"]) == case["expected"]
    finally:
        _EFFORT_CLAMP_CVAR.reset(token)


def test_golden_covers_every_declared_provider_lane():
    """Coverage floor: dropping a lane's fixtures must fail, not go unnoticed."""
    covered = {case["id"].split(".", 1)[0] for case in _CASES}
    assert covered >= {
        "target", "openrouter", "openai", "compatible", "cloudru", "minimax",
        "anthropic", "gigachat", "local", "fallback", "aux",
    }
    ledger_sources = {
        attempt["source"]
        for case in _CASES
        for attempt in case["expected"].get("physical_attempts", [])
    }
    assert ledger_sources >= {
        "llm.chat", "llm.local", "llm.anthropic", "llm.gigachat",
        "web_search.openrouter", "web_search.anthropic",
    }


def _write_golden() -> int:
    """Re-record every fixture's ``expected`` block from the live code."""
    changed = 0
    for path in _load_files():
        payload = json.loads(path.read_text(encoding="utf-8"))
        for case in payload["cases"]:
            observed = _observe(case["spec"])
            if case.get("expected") != observed:
                changed += 1
                print(f"re-recorded {case['id']}")
            case["expected"] = observed
        path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    print(f"{changed} case(s) re-recorded")
    return changed


if __name__ == "__main__":
    if "--write" not in sys.argv[1:]:
        raise SystemExit("usage: python tests/test_llm_provider_golden.py --write")
    _write_golden()


# Host-only fields never reach a provider (review 8, Fable): each key in ``HOST_ONLY_MESSAGE_KEYS`` is placed where the
# host carries it, on a message row or inside a content block, and every send path's wire is read for it.
from ouroboros.context_budget import NATIVE_TOOL_FOLD_HOLD_KEY  # noqa: E402
from ouroboros.llm_messages import HOST_ONLY_MESSAGE_KEYS  # noqa: E402

_HOST_ROW_KEYS = frozenset({
    NATIVE_TOOL_FOLD_HOLD_KEY,
    "_host_context_kind", "_host_text_sha256", "_tool_result_record", "_review_history_source", "_review_context_index",
    "_stable_prefix_blocks", "_context_capsule", "acceptance_observation", "_acceptance_observation", "review_feedback",
    "_review_image_id", "_display", "cache_control",
})

_SEND_PATH_CASES = [case for case in _CASES if case["id"] in {
    "openrouter.dispatch.happy_path", "openai.dispatch.happy_path", "compatible.dispatch.happy_path",
    "local.dispatch.tool_call_from_text", "anthropic.dispatch.happy_path", "gigachat.dispatch.happy_path",
}]


def _carrying(keys: list[str], ordinary: str) -> list:
    """Alternate roles so no adapter merges away a marked row or block."""
    rows = [{"role": "user", "content": ordinary}]
    for key in keys:
        marker = {"text": f"HOST-ONLY-MARK[{key}]"}
        visible = f"VISIBLE[{key}]"
        if key in _HOST_ROW_KEYS:
            rows.append({"role": "assistant", "content": visible, key: marker})
            rows.append({"role": "user", "content": "Go on."})
        else:
            rows.append({"role": "assistant", "content": "An earlier answer."})
            rows.append({"role": "user", "content": [{"type": "text", "text": visible, key: marker}]})
    return rows


def test_no_send_path_carries_a_host_only_field(subtests, monkeypatch, install_http):
    from ouroboros import llm_claudexor
    from tests.test_openai_responses import MODEL, _body, _install, _message

    assert len(_SEND_PATH_CASES) == 6
    keys = sorted(HOST_ONLY_MESSAGE_KEYS | {NATIVE_TOOL_FOLD_HOLD_KEY})
    ordinary = json.dumps({"nested": [{key: "USER-DATA-MARK"} for key in keys]})
    history = _carrying(keys, ordinary)
    wires = {}
    for case in _SEND_PATH_CASES:
        spec = copy.deepcopy(case["spec"])
        spec["call"]["kwargs"]["messages"].extend(history)
        observed = _observe(spec)
        assert "raised" not in observed and len(observed["sends"]) == 1, case["id"]
        wires[case["id"]] = json.dumps(observed["sends"], ensure_ascii=False)
    native_history = [{"role": "user", "content": "Hi."}, *history]
    wires["claudexor"] = json.dumps(llm_claudexor._request(
        {"source": "codex", "resolved_model": "fixture"}, copy.deepcopy(native_history), None, {}))
    client = LLMClient(api_key="openai-fixture-key")
    sent = _install(monkeypatch, client, [_body(_message("Done.", "final_answer"))])
    messages = copy.deepcopy(history)
    client.chat(messages=messages, model=MODEL, tools=[])
    assert len(sent) == 1 and sent[0]["input"]  # the actual responses.create input, past the shared dispatch
    assert messages == history
    wires["openai.responses"] = json.dumps(sent[0]["input"], ensure_ascii=False)
    from tests._ollama import OllamaHTTP, chat

    for stream in (False, True):
        native = copy.deepcopy(native_history)
        server = install_http(OllamaHTTP())
        chat(messages=native, stream=stream)
        assert native == native_history
        assert len(server.posts) == 1
        wires[f"ollama/{stream}"] = json.dumps(server.posts)
    for path, wire in wires.items():
        with subtests.test(path=path, check="opaque user JSON"):
            assert json.dumps(ordinary)[1:-1] in wire  # same names in opaque user JSON stay byte-identical
        for key in keys:
            with subtests.test(path=path, key=key):
                assert f"VISIBLE[{key}]" in wire  # dropping the carrier would hide a leak
                assert f"HOST-ONLY-MARK[{key}]" not in wire
                assert key == "cache_control" or f'"{key}"' not in wire  # a cache mark is translated, not carried
