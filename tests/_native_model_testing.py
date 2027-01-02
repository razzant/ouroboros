"""Synthetic Claudexor operations and a full Main loop with controlled route and book facts."""
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import replace
import hashlib
import json
import queue
import time
from types import SimpleNamespace

import httpx
import pytest

from ouroboros import context, loop, loop_llm_call, loop_transport, model_wait, usage_accounting as ua
from ouroboros import llm_claudexor as transport
from ouroboros.gateways.claudexor import ClaudexorUnavailable
from ouroboros.llm import LLMClient
from ouroboros.model_slots import MODEL_ACCOUNTS_KEY
from ouroboros.task_results import write_task_result
from ouroboros.tool_capabilities import META_TOOL_NAMES
from tests._context_fit_fixtures import _plan


MODEL = "claudexor::codex=exact-model"
ANOTHER_MODEL = "claudexor::codex=another-model"
ROUTE = {"source": "codex", "credentialProfileId": "account-a", "accountFingerprint": "fingerprint-a", "model": "exact-model"}
ROUTE_B = {**ROUTE, "credentialProfileId": "account-b", "accountFingerprint": "fingerprint-b"}
ROUTE_C = {**ROUTE, "credentialProfileId": "account-c", "accountFingerprint": "fingerprint-c"}
REF = {"resourceId": "res-one", "sha256": "sha256:" + "a" * 64, "sizeBytes": 99}


def substituted(route=None, *, served="cheaper-model", outcome="completed"):
    """One terminal generation the engine says came from another model."""
    value = result(outcome=outcome, route={**(route or ROUTE), "model": served})
    value["modelMismatch"] = {"requested": "exact-model", "observed": served}
    return value


def result(*, outcome="completed", cash=None, knowledge="unknown", route=None, problem=None):
    route = dict(ROUTE if route is None else route)
    return {"outcome": outcome, "message": {"role": "assistant", "content": "Ответ 🐍", "tool_calls": [
        {"id": "a", "type": "function", "function": {"name": "read", "arguments": '{ "path": "a" }'}},
        {"id": "b", "type": "function", "function": {"name": "read", "arguments": '{"path":"b"}'}},
    ], "nativeContinuation": {"route": route, "format": "codex.responses.v1", "payload": [
        {"type": "reasoning", "encrypted_content": "opaque+==\r\n", "_context_capsule": "not host metadata"},
    ]}}, "route": route, "usage": {"input_tokens": 20, "output_tokens": 7, "cached_input_tokens": 12,
                                    "cache_write_tokens": None, "reasoning_tokens": 3},
        "cost": {"knowledge": knowledge, "cashUsd": cash, "estimatedUsd": None, "valuationUsd": 12.5,
                 "valuationKnowledge": "exact", "billing": "unknown", "source": "provider", "provenance": ["fixture"]},
        "appliedOptions": {"reasoningEffort": "high"}, "problem": problem}


def receipt(preference="standard", native="default", observed="standard"):
    return {"requested": preference, "submitted": preference, "submittedNative": native,
            "observed": observed, "observedNative": [native], "reason": None,
            "source": "codex.service_tier"}


def _pool_quota():
    """The engine's own verdict before dispatch: every compatible account is quota-blocked."""
    return result(outcome="failed", route={}, problem={
        "code": "subscription_window_exhausted", "retryable": False,
        "message": "Every available model account is blocked by subscription quota",
        "context": {"source": "codex", "poolCause": "quota", "resetsAt": "2099-01-01T00:00:00Z"}})


def refusal(preference="economy", reason="capacity"):
    # Claudexor 6.2.0's emptyModelResult + processingAdmissionProblem after a non-OK POST.
    refused = result(outcome="failed", route={**ROUTE, "model": None})
    native = {"economy": "flex", "fast": "priority", "ultrafast": "ultrafast"}[preference]
    return {**refused, "message": None, "appliedOptions": {}, "usage": dict.fromkeys(refused["usage"]),
            "cost": {**refused["cost"], "valuationUsd": None, "valuationKnowledge": "unknown"},
            "processing": {**receipt(preference, native, "unknown"), "observedNative": []},
            "problem": {"code": "processing_unavailable", "message": "Engine refused processing",
                "context": {"httpStatus": 429 if reason == "capacity" else 400,
                    "vendorCode": "resource_unavailable" if reason == "capacity" else "unsupported_parameter",
                    "parameter": "service_tier", "generationStarted": False,
                    "processingFallback": "standard", "processingRefusal": reason}}}


CLAUDE = "claudexor::claude=claude-opus-5-6[1m]"  # a name the source's catalog may not list, typed by hand
ANSWERED = {"source": "claude", "credentialProfileId": "claude-login", "accountFingerprint": None,
            "model": "claude-opus-5-6"}  # the provider's own id of the model that answered: no context suffix
SOURCES = {"sources": [{"id": "codex", "processingPreferences": ["standard", "economy", "fast"]},
                       {"id": "claude", "label": "Claude", "credentialHarness": "claude", "processingPreferences": []}]}


def _answered(content="Done.", calls=(), **facts):
    """A completed step: no fingerprint, no native continuation, a list-price valuation and never a cash amount."""
    message = {"role": "assistant", "content": content}
    if calls:
        message["tool_calls"] = [{"id": f"call_{at:024x}", "type": "function", "function": {
            "name": name, "arguments": json.dumps(arguments)}} for at, (name, arguments) in enumerate(calls)]
    return {"outcome": "completed", "message": message, "route": dict(ANSWERED), "modelMismatch": None,
            "usage": {"input_tokens": 20, "output_tokens": 7, "cached_input_tokens": 12, "cache_write_tokens": 3,
                      "reasoning_tokens": None},
            "cost": {"knowledge": "unknown", "billing": "unknown", "source": "claude.cli", "provenance": ["list price"],
                     "estimatedUsd": None, "cashUsd": None, "valuationUsd": 0.0123, "valuationKnowledge": "estimated"},
            "appliedOptions": {}, "problem": None, **facts}


def _turn_engine():
    """The version of an engine that takes a request's active turn, as every one with this source does."""
    return transport.config.CLAUDEXOR_MODEL_TURN_STATE_MIN_VERSION


@pytest.fixture
def claude(setup, monkeypatch):  # noqa: F811 - the simulator fixture, with Claude Code published beside Codex
    root, gateway, client = setup
    monkeypatch.setattr(transport, "model_sources", lambda **_kw: deepcopy(SOURCES))
    monkeypatch.setattr(transport, "owned_engine_version", _turn_engine)
    gateway.results = [_answered()]
    return root, gateway, client


UNOFFERED = "No such model source"  # the engine's own words


def _ends_unoffered(monkeypatch, gateway):
    """The engine takes each request and ends it before any start: no route, no start time and no result to read."""
    monkeypatch.setattr(gateway, "get_model_result", lambda *_a, **_kw: pytest.fail("there is no result to read"))
    monkeypatch.setattr(gateway, "detail", lambda index: {
        "id": f"op-{index}", "state": "failed", "dispatch": {"state": "not_started", "startedAt": None},
        "response": {"state": "absent"},
        "problem": {"code": "model_source_unavailable", "message": UNOFFERED, "retryable": False}})


def _lost(begun=False, api_error="connection_failed", error_code="ECONNRESET"):
    """Both receipts of a request Claude Code got no answer to (Claudexor #931): the operation's own and its body, with
    nothing known of a reply or with generation ``begun``. An empty reason is a field it did not give."""
    state, outcome, generation = ("response_received", "incomplete", "started") if begun else ("unknown",) * 3
    given = {key: said for key, said in (("apiError", api_error), ("errorCode", error_code)) if said}
    body = _answered(message=None, outcome=outcome, route={**ANSWERED, "model": ANSWERED["model"] if begun else None}, problem={
        "code": "transport_unknown", "message": "Claude Code reported a connection failure.", "retryable": False,
        "context": {"terminalReason": "api_error", **given,
                    "failure": {"cause": "transport_unknown", "scope": "unknown", "generation": generation}}})
    if not begun:
        body["usage"]["output_tokens"] = 0
    return {"state": "interrupted", "dispatch": {"state": state, "route": dict(body["route"])},
            "response": {"state": "ready", "ref": REF}, "problem": deepcopy(body["problem"])}, body


def _ends(gateway, *ends):
    """The engine's operations in turn: an answer, or a lost request's two receipts (``_lost``)."""
    gateway.receipts = {at: end[0] for at, end in enumerate(ends) if isinstance(end, tuple)}
    gateway.results = [end[1] if isinstance(end, tuple) else end for end in ends]
    gateway.dispatch = ["response_received"] * len(ends)


def run_simulated_model_loop(ctx, tools, events, plan):
    ctx.context_fit_plan = tools._ctx.context_fit_plan = plan
    return loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_a, **_kw: None, queue.Queue(),
                             task_id="task-one", drive_root=ctx.drive_root, event_queue=events, initial_effort="high")


class Gateway:
    def __init__(self, results=None, dispatch=None):
        self.results = results or [result()]
        self.dispatch = dispatch or ["response_received"] * len(self.results)
        self.receipts = {}  # by operation: its own receipt, where it says more than its result
        self.uploads = []
        self.uploaded_bytes = []
        self.accepted_operations = {}
        self.creates = []
        self.reads = []
        self.acks = []
        self.cancels = []
        self.closed = 0
        self.lose_create = False
        self.ack_error = None
        self.pending = False
        self.read_error = False
        self.raw_result = None
        self.lookups = []
        self.operation_catalog = [{"method": "POST", "path": "/v2/model-operations/lookup"}]
        self.catalog_reads = 0
        self.capture_requests = []

    def operations(self, **_kwargs):
        self.catalog_reads += 1
        return deepcopy(self.operation_catalog)

    def upload_model_request(self, payload, *, idempotency_key, sha256, size_bytes, remaining=None):
        assert isinstance(payload, bytes)
        assert hashlib.sha256(payload).hexdigest() == sha256 and len(payload) == size_bytes
        self.uploaded_bytes.append(payload)
        payload = json.loads(payload)
        self.uploads.append((deepcopy(payload), idempotency_key))
        return REF

    def create_model_operation(self, ref, *, timeout_sec=None, idempotency_key, **options):
        assert ref == REF
        self.capture_requests.append(deepcopy(options))
        self.creates.append(idempotency_key)
        if idempotency_key not in self.accepted_operations:
            self.accepted_operations[idempotency_key] = len(self.accepted_operations)
        index = self.accepted_operations[idempotency_key]
        if self.lose_create:
            self.lose_create = False
            raise ClaudexorUnavailable("daemon_unreachable", "lost create reply")
        return self.detail(index)

    def lookup_model_operation(self, ref, *, idempotency_key, **options):
        assert ref == REF
        self.lookups.append(idempotency_key)
        if idempotency_key not in self.accepted_operations:  # the engine answers so for a key it never took
            raise ClaudexorUnavailable("model_operation_not_found", "no operation has this key", status_code=404)
        return self.detail(self.accepted_operations[idempotency_key])

    def get_model_operation(self, operation_id, *, timeout_sec=None):
        self.reads.append(operation_id)
        if self.read_error:
            raise ClaudexorUnavailable("daemon_unreachable", "control failed") from httpx.ConnectError("local dial failed")
        return self.detail(int(operation_id.removeprefix("op-")))

    def detail(self, index):
        if index in self.receipts:
            return {"id": f"op-{index}", **deepcopy(self.receipts[index])}
        value = self.results[index]
        succeeded = value["outcome"] == "completed" and value["message"] is not None
        return {"id": f"op-{index}", "state": "running" if self.pending else "succeeded" if succeeded else "failed",
                "dispatch": {"state": "started" if self.pending else self.dispatch[index], "route": value["route"]},
                "response": {"state": "absent"} if self.pending else {"state": "ready", "ref": REF},
                "problem": value["problem"]}

    def get_model_result(self, operation_id, *, expected_ref, timeout_sec=None, raw_bytes=False):
        assert expected_ref == REF
        value = deepcopy(self.results[int(operation_id.removeprefix("op-"))])
        if raw_bytes:
            return self.raw_result or json.dumps(value, ensure_ascii=False).encode("utf-8")
        return value

    def acknowledge_model_result(self, operation_id, sha256, *, timeout_sec=None):
        self.acks.append((operation_id, sha256))
        if self.ack_error:
            raise self.ack_error
        return {"id": operation_id, "response": {"state": "acknowledged", "ref": REF}}

    def cancel_model_operation(self, operation_id, *, reason_code, timeout_sec=None):
        self.cancels.append((operation_id, reason_code))
        return {"id": operation_id, "state": "running"}

    def close(self):
        self.closed += 1


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path / "data"
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(root / "settings.json"))
    # ``config.DATA_DIR`` is bound once per xdist worker (conftest ``_bind_pytest_runtime_roots``), and a request's
    # runtime section reads the queue snapshot and the reviewer-slot records under it: what earlier tests of the
    # worker left there is some 530 tokens of every later capture, and a view fitted near a mode's line then starts
    # in another mode. This test's requests read its own tree.
    monkeypatch.setattr(transport.config, "DATA_DIR", root)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    monkeypatch.delenv(MODEL_ACCOUNTS_KEY, raising=False)
    monkeypatch.setattr(transport.config, "CLAUDEXOR_MODEL_POLL_INTERVAL_SEC", 0.001)
    from ouroboros import pricing
    monkeypatch.setattr(pricing, "_fetch_live_rows", lambda *_: pytest.fail("Claudexor must not fetch API pricing"))
    gateway = Gateway()
    monkeypatch.setattr(transport, "ensure_owned_gateway", lambda **_kw: gateway)
    monkeypatch.setattr(transport, "read_owned_gateway", lambda **_kw: gateway)
    with ua.usage_scope(ua.UsageScope(drive_root=root, task_id="task-one", root_task_id="task-one")):
        yield root, gateway, LLMClient()


@pytest.fixture
def fixed_redial_clock(monkeypatch):
    # Scripted sleeps consume whole intervals. Give the redial timer an exact origin and keep real deadlines.
    monkeypatch.setattr(loop_transport, "time", SimpleNamespace(monotonic=lambda: 1000.0, time=time.time))


@pytest.fixture
def live_wait(setup, monkeypatch):
    from supervisor import queue as task_queue
    from ouroboros.gateway import task_model_wait as gateway

    root, transport, client = setup
    task = {"id": "task-one", "_attempt": 1, "drive_root": str(root)}
    monkeypatch.setattr(task_queue, "RUNNING", {"task-one": {"task": task, "attempt": 1}})
    monkeypatch.setattr(task_queue, "DRIVE_ROOT", root)
    monkeypatch.setattr(client, "claudexor_model_sources", lambda: {
        "sources": [{"id": "codex", "credentialHarness": "actual-harness", "label": "Fixture"}]})
    catalog = {"source": "codex", "credentialProfileId": "account-a", "models": [{"id": "exact-model"}]}
    monkeypatch.setattr(client, "claudexor_model_catalog", lambda *_, **_kw: catalog)
    monkeypatch.setattr(model_wait, "time", SimpleNamespace(monotonic=__import__("time").monotonic,
                                                            time=__import__("time").time,
                                                            sleep=lambda _seconds: None))
    write_task_result(root, "task-one", "running")
    events = queue.Queue()
    with model_wait.task_model_wait_scope(task=task, drive_root=root, event_queue=events,
                                          worker_slot_held=True) as controller:
        yield root, transport, client, controller, events, lambda body: gateway._decide(root, body)


@contextmanager
def round_attempts(root):
    """The loop's physical send tracker distinguishes its call from a nested tool's."""
    from ouroboros.llm_observability import SendRefusals
    from ouroboros.transport_custody import track_physical_attempts

    with track_physical_attempts(SendRefusals(None, root / "logs", None, {})):
        yield


@contextmanager
def round_receiver(ctx, root):
    with model_wait.task_model_wait_scope(task={"id": ctx.task_id}, drive_root=root, event_queue=None,
                                          worker_slot_held=False) as owner, round_attempts(root):
        owner.tool_context = ctx
        owner.control_reason = lambda **_: None
        yield


@pytest.fixture
def tracked_round(main_call):
    with round_attempts(main_call[0].drive_root):
        yield main_call


@pytest.fixture
def main_call(live_wait, monkeypatch):
    root, gateway, client, controller, events, decide = live_wait
    plan = replace(_plan(preferred="max", window=900_000), model=MODEL,
                   provider="claudexor", model_role="main", model_route=ROUTE,
                   route_fp="capacity-account-a")
    messages = [*plan.messages_for("max"), result()["message"],
                {"role": "tool", "tool_call_id": "a", "content": "verified read A"},
                {"role": "tool", "tool_call_id": "b", "content": "completed review B"}]
    inner = SimpleNamespace(task_id="task-one", task_attempt=1, task_metadata={},
                            active_model=MODEL, active_context_mode="max", messages=messages,
                            context_fit_plan=plan, event_queue=events, drive_logs=lambda: root / "logs")
    controller.tool_context = inner
    # A Main registry: both discovery selectors are callable (``tool_policy.usable_selectors``); ``schemas`` answers
    # the gateway check a cold rebind makes on the current tool list (``initial_tool_schemas`` → ``registry.schemas()``).
    tools = SimpleNamespace(_ctx=inner, schemas=lambda: [{"type": "function", "function": {
        "name": name, "description": "d", "parameters": {"type": "object"}}} for name in sorted(META_TOOL_NAMES)],
                            callable_rows=lambda namespace="": [{"name": n} for n in META_TOOL_NAMES])
    ctx = loop._RoundModelCallContext(
        llm=client, messages=messages, tools=tools, context_fit_plan=plan,
        active_model=MODEL, tool_schemas=[], active_effort="medium", max_retries=3,
        drive_logs=root / "logs", task_id="task-one", round_idx=1, event_queue=events,
        accumulated_usage={}, task_type="task", active_use_local=False,
        active_context_mode="max", drive_root=root)
    observations = []

    def route_evidence(task, **_kwargs):
        observations.append(deepcopy(task))
        observed = task.get("model_route") or {}
        account = task.get("credential_profile_id") or observed.get("credentialProfileId") or "account-b"
        subscription = task["model"] == MODEL and not task["use_local_model"]
        return ({"model": task["model"], "provider": "claudexor" if subscription else "local" if task["use_local_model"] else "openai"},
                SimpleNamespace(route_fp=f"capacity-{account}" if subscription else "other-route", status="confirmed",
                                stale=False, window_tokens=240_000 if subscription else 300_000,
                                source_id="codex" if subscription else "", source="advertised",
                                credential_profile_id=account if subscription else "",
                                account_fingerprint="fingerprint-b" if subscription else ""))

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    monkeypatch.setattr(loop, "_server_web_allowed_by_task", lambda _ctx: False)
    return ctx, gateway, controller, events, decide, observations


def _loop_tools(ctx, owner):
    from ouroboros.tools.registry import ToolRegistry

    tools = ToolRegistry(repo_dir=ctx.drive_root, drive_root=ctx.drive_root)
    tools._ctx.context_fit_plan = ctx.context_fit_plan
    tools._ctx.task_model_override = MODEL
    tools._ctx.task_attempt = 1
    tools._ctx.task_metadata = {}
    owner.tool_context = tools._ctx
    return tools


def _reply(route, message):
    row = result(route=route)
    row["message"] = message
    return row


def _bounded_creates(monkeypatch, gateway, maximum):
    create = gateway.create_model_operation

    def checked(*args, **kwargs):
        if len(gateway.creates) >= maximum:
            pytest.fail("unexpected extra model operation; the test must not retry into success")
        return create(*args, **kwargs)

    monkeypatch.setattr(gateway, "create_model_operation", checked)


def _run_denial_loop(ctx, tools, events):
    return loop.run_llm_loop(ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda *_a, **_k: None, queue.Queue(),
                             task_id="task-one", drive_root=ctx.drive_root, event_queue=events, initial_effort="high")


def _capacity_main(monkeypatch, ctx, owner, *, fallback_window, third=False):
    from ouroboros import context_fit as fit
    from tests._reference_book_fixtures import RATIO, RESERVE, SCHEMAS, _core

    primary_window = 400_000
    monkeypatch.setattr("ouroboros.loop_llm_call._sleep_within_deadline", lambda *_a, **_kw: True)
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off", "MCP_ENABLED": "false",
                       "OUROBOROS_MAX_ROUNDS": "4", "OUROBOROS_IMAGE_INPUT_MODE": "inline", "OUROBOROS_MODEL": MODEL,
                       "OUROBOROS_MODEL_FALLBACKS": f"{MODEL},{MODEL}" if third else MODEL, "OUROBOROS_SAFETY_MODE": "off",
                       "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.delenv("USE_LOCAL_MAIN", raising=False)
    monkeypatch.delenv("USE_LOCAL_FALLBACK", raising=False)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": ["account-b", "account-c"] if third else ["account-b"]}))

    def route_evidence(task, **_kwargs):
        role = task["model_role"]
        configured = {"main": "account-a", "fallback:0": "account-b", "fallback:1": "account-c"}[role]
        explicit = task.get("credential_profile_id")
        profile = (explicit if explicit is not None else configured) or "account-b"
        window = primary_window if role == "main" or (third and role == "fallback:0") else fallback_window
        return ({"model": MODEL, "provider": "claudexor"}, SimpleNamespace(
            route_fp=f"capacity-{profile}", status="confirmed", stale=False, window_tokens=window, source_id="codex",
            source="advertised", credential_profile_id=profile,
            account_fingerprint=f"fingerprint-{profile.removeprefix('account-')}"))

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    # A REAL plan over synthetic memory with the whole development handbook required (the #3775 composition: the
    # primary holds the whole request, a smaller route cannot hold even the minimum view beside the handbook).
    # Density is pinned so both routes measure the same request alike; the issue's density gap only widens it.
    monkeypatch.setattr(fit, "main_output_reserve_tokens", lambda **_kw: RESERVE)
    monkeypatch.setattr(fit, "_route_calibration_ratio", lambda *_a, **_kw: RATIO)
    monkeypatch.setattr("ouroboros.capability_evidence.resolve_main_token_density",
                        lambda *_a, **_kw: (RATIO, "fresh_route_usage"))
    head = len(ctx.context_fit_plan.messages_for("max"))
    core = _core(ctx.drive_root, required=True, book_tokens=82_000)
    plan = fit.build_context_fit_plan(
        SimpleNamespace(drive_root=ctx.drive_root), core, {"id": "task-one", "type": "task"}, preferred_mode="max",
        tool_schemas=SCHEMAS, route_resolver=lambda *_a, **_kw: route_evidence({"model_role": "main"}))
    plan = replace(plan, model=MODEL, provider="claudexor", model_role="main", model_route=deepcopy(ROUTE),
                   route_fp="capacity-account-a")
    tail = ctx.messages[head:]
    ctx.messages[:] = [*plan.messages_for("max"), *tail]
    ctx.context_fit_plan = plan
    tools = _loop_tools(ctx, owner)
    tools._ctx.context_fit_plan = plan
    tools._ctx.messages = ctx.messages
    tools._ctx.task_metadata = {"model_role": "main"}
    tools._ctx.is_direct_chat = True
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    return tools


def real_engine(tmp_path, monkeypatch, answers):
    """``(connect, asked, closed)``: ``connect`` opens a handshaken ClaudexorGateway on one descriptor whose
    ``/v2/operations`` answers pop from ``answers["operations"]`` (an int is an HTTP status, a ``httpx.Response`` is
    answered as it is), every other path is
    ``answers[path](request)``; ``asked`` records each request's path and query. Its handshake names the build
    ``answers.build`` (``None``: a version without its build sha), so another one from then on is an engine replaced."""
    import json

    import httpx

    from ouroboros.gateways import claudexor as wire

    home = tmp_path / "engine"
    (home / "daemon").mkdir(parents=True)
    (home / "daemon/token").write_text("test-token")
    (home / "daemon/control-api.json").write_text(json.dumps(
        {"host": "127.0.0.1", "port": 9999, "tokenPath": str(home / "daemon/token"), "pid": 1}))
    asked, closed = [], []

    def answer(request):
        path = request.url.path
        if path == "/v2/handshake":
            version, sha = getattr(answers, "build", (wire.CLAUDEXOR_MIN_VERSION, "r4")) or (wire.CLAUDEXOR_MIN_VERSION, "")
            return httpx.Response(200, json={"compatible": True, "protocolMajor": wire.CLAUDEXOR_PROTOCOL_MAJOR,
                "engine": {"version": version, "sha": sha}, "servingMode": "normal"})
        asked.append(path + (f"?{request.url.query.decode()}" if request.url.query else ""))
        if path == "/v2/operations":
            body = answers["operations"].pop(0)
            if isinstance(body, httpx.Response):
                return body
            return httpx.Response(body) if isinstance(body, int) else httpx.Response(200, json=body)
        return answers[path](request)

    client = httpx.Client
    monkeypatch.setattr(wire.httpx, "Client", lambda **kwargs: client(**kwargs, transport=httpx.MockTransport(answer)))

    def connect(**_kwargs):
        gateway = wire.ClaudexorGateway(wire.discover_daemon_at(home))
        gateway.handshake()
        close = gateway.close
        gateway.close = lambda: (closed.append(1), close())
        return gateway

    return connect, asked, closed


# --- the scripted engine's refusals and answers, and the real round loop over them -----
_DENIAL = {"code": "provider_failed", "message": "Synthetic refusal text.", "retryable": False,
           "context": {"vendorCode": "cyber_policy"}}
_BAD_REQUEST = {"code": "invalid_request", "message": "Synthetic bad request.", "retryable": False,
                "context": {"httpStatus": 400, "vendorCode": "invalid_value"}}
_WORDS = "Codex content-policy denial"


SIBLING = "claudexor::codex=sibling-model"
THIRD = "claudexor::codex=third-model"
_FILTER = {"code": "provider_content_refused", "message": "Synthetic filter text.", "retryable": False,
           "context": {"vendorCode": "content_filter", "failure": {"cause": "content_refusal"}}}
UNKNOWN = "provider_outcome_unknown_no_resend"
REPLACED = {  # Settings: the first spare's model is replaced by another, on another account
    "OUROBOROS_MODEL_FALLBACKS": f"{THIRD},{THIRD}",
    MODEL_ACCOUNTS_KEY: json.dumps({"main": "account-a", "fallback": ["account-e", "account-d"]}),
}


def _edit_settings(monkeypatch):
    for key, value in REPLACED.items():
        monkeypatch.setenv(key, value)


SIBLING_C = {**ROUTE_C, "model": "sibling-model"}  # ROUTE_C alone still names the original model on account-c
THIRD_B = {**ROUTE_B, "model": "third-model"}


def _sibling_main(monkeypatch, ctx, owner, fallbacks, *, accounts=("account-b", "account-c"), task_type="task"):
    """Main on ``MODEL`` (account-a); each fallback is its own model on its own account."""
    for key, value in {"OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_TASK_REVIEW_MODE": "off", "MCP_ENABLED": "false",
                       "OUROBOROS_MAX_ROUNDS": "4", "OUROBOROS_IMAGE_INPUT_MODE": "inline", "OUROBOROS_MODEL": MODEL,
                       "OUROBOROS_MODEL_FALLBACKS": ",".join(fallbacks), "OUROBOROS_SAFETY_MODE": "off",
                       "OUROBOROS_CONSCIOUSNESS_SAFETY_MODE": "off"}.items():
        monkeypatch.setenv(key, value)
    for key in ("USE_LOCAL_MAIN", "USE_LOCAL_FALLBACK"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(MODEL_ACCOUNTS_KEY, json.dumps({"main": "account-a", "fallback": list(accounts)}))

    def route_evidence(task, **_kwargs):
        index = int(task["model_role"].removeprefix("fallback:")) if task["model_role"].startswith("fallback:") else 0
        profile = task.get("credential_profile_id") or ("account-a" if task["model_role"] == "main" else accounts[index])
        return ({"model": task["model"], "provider": "claudexor"}, SimpleNamespace(
            route_fp=f"capacity-{profile}", status="confirmed", stale=False, window_tokens=900_000, source_id="codex",
            source="advertised", credential_profile_id=profile, account_fingerprint=f"fingerprint-{profile[-1]}"))

    monkeypatch.setattr(context, "_context_fit_route", route_evidence)
    ctx.context_fit_plan = replace(ctx.context_fit_plan, model_role="main", model_route=deepcopy(ROUTE))
    tools = _loop_tools(ctx, owner)
    tools._ctx.task_metadata = {"model_role": "main"}
    tools._ctx.is_direct_chat = task_type != "presence"
    tools._ctx.current_task_type = task_type
    tools._ctx.model_wait_context = owner
    owner.worker_slot_held = False
    return tools


def _run_sibling_loop(ctx, tools, events, task_type="task"):
    notes = []
    text, usage, trace = loop.run_llm_loop(
        ctx.messages, tools, ctx.llm, ctx.drive_logs, lambda text, **_kw: notes.append(text), queue.Queue(),
        task_id="task-one", drive_root=ctx.drive_root, event_queue=events, initial_effort="high", task_type=task_type)
    return text, usage, notes, trace


def _sent(gateway):
    return [(payload["source"], payload["model"], payload["account"]["profileId"]) for payload, _key in gateway.uploads]


# Each model answers from its own list (the last step repeats): the same script through the walk, the wait and the card.
A, B, C = "exact-model", "sibling-model", "third-model"


def _failed(problem):
    return result(outcome="failed", problem=deepcopy(problem)), "response_received"


def _says(text):
    return _reply(dict(ROUTE), {"role": "assistant", "content": text}), "response_received"


_DENIED, _FILTERED, _BAD = _failed(_DENIAL), _failed(_FILTER), _failed(_BAD_REQUEST)
_QUOTA, _LOST = (_pool_quota(), "not_started"), (result(outcome="unknown"), "unknown")
_UNDELIVERED = (result(outcome="failed", problem={
    "code": "transport_not_delivered", "message": "Controlled transport outcome", "retryable": True,
    "context": {"proof": "connection_not_written", "bodyBytes": 3_000_000, "handedToSocketBytes": 65_536}}), "not_started")


def _scripted_round(main_call, monkeypatch, fallbacks, steps, *, metadata=None, switch_to=None, switch_account="",
                    accounts=("account-b", "account-c"), served=None, on_wait=None, probe=None):
    """The real round loop over a scripted engine, with no real sleep: what went out, to whom, and how the run ended.
    ``served``: the account an Auto request to a model was served on (its engine's own answer).
    ``switch_to``: the owner presses Switch to that model on the run's first wait card (any later card is a Retry), on
    ``switch_account`` ("": Auto).
    ``on_wait``: called with the sleep's place in ``waits`` before each sleep (Settings may change meanwhile).
    ``probe``: the recovery probe's every answer (``{}``: nothing found, so a lost reply is not redialed)."""
    ctx, gateway, owner, events, decide, _observations = main_call
    tools = _sibling_main(monkeypatch, ctx, owner, fallbacks, accounts=accounts)
    tools._ctx.task_metadata.update(metadata or {})
    steps = steps(tools) if callable(steps) else steps
    waits, sent, create = [], [], gateway.create_model_operation
    monkeypatch.setattr(loop_transport, "interruptible_wait_sleep", lambda seconds, _wake: waits.append(seconds) or False)
    monkeypatch.setattr(loop_transport, "upstream_transport_reachable", lambda *_a, **_k: {"kind": "upstream_http", "status_code": 200})
    if probe is not None:
        monkeypatch.setattr(loop_transport, "upstream_transport_reachable", probe)
    monkeypatch.setattr(loop_llm_call, "_sleep_within_deadline", lambda *_a, **_k: True)
    switched = []
    if on_wait is not None:
        sleeps = loop_transport.interruptible_wait_sleep
        monkeypatch.setattr(loop_transport, "interruptible_wait_sleep",
                           lambda seconds, wake: (on_wait(len(waits)), sleeps(seconds, wake))[1])

    def catalog(source, account=None, *, requested_model="", **_k):  # the card's own observer
        wait = next((event for event in reversed(list(events.queue)) if event.get("type") == "task_model_wait"), None)
        if switch_to and wait and not switched:
            switched.append(decide({"request_id": "switch-once", "decision_id": f"model_wait:task-one:{wait['wait_id']}",
                                    "revision": wait["revision"], "action": "switch", "model": switch_to,
                                    "credential_profile_id": switch_account, "use_local": False, "persist_role": False}).status_code)
            return {}
        return {"source": source, "credentialProfileId": account, "models": [{"id": requested_model}]}

    monkeypatch.setattr(ctx.llm, "claudexor_model_catalog", catalog)
    gateway.results, gateway.dispatch = [], []

    def scripted(ref, *, idempotency_key, **options):
        if idempotency_key not in gateway.accepted_operations:
            payload = gateway.uploads[-1][0]
            rows = steps[payload["model"]]
            step = rows.pop(0) if len(rows) > 1 else rows[0]
            value, state = deepcopy(step() if callable(step) else step)
            if value.get("route"):
                value["route"] = {**value["route"], "model": payload["model"],
                                   "credentialProfileId": payload["account"].get("profileId") or (served or {}).get(payload["model"])}
            gateway.results.append(value)
            gateway.dispatch.append(state)
            if state != "not_started":
                sent.append((payload["model"], payload["account"].get("profileId")))
            assert len(gateway.results) < 40, f"runaway: {sent}"
        return create(ref, idempotency_key=idempotency_key, **options)

    monkeypatch.setattr(gateway, "create_model_operation", scripted)
    text, usage, notes, trace = _run_sibling_loop(ctx, tools, events)
    cards = {event["wait_id"] for event in list(events.queue) if event.get("type") == "task_model_wait"}
    return SimpleNamespace(text=text, usage=usage, notes=notes, waits=waits, cards=len(cards), sent=sent, switched=switched, uploads=gateway.uploads,
                           models=[model for model, _account in sent], source=(trace.get("forced_finalization") or {}).get("source"))


def _refusal_rows():
    """A round that met a typed denial on the primary, then an ordinary refusal on each kind of spare."""
    denial = {"model": MODEL, "use_local": False, "failure_code": "codex_content_policy_denied",
              "round_id": "e:round:5", "round": 5, "llm_call_id": "a-1", "ts": "2026-12-16T10:00:01+00:00"}
    return denial, {"model": MODEL, "use_local": False, "failure_code": "bad_request", "round_id": "e:round:5", "round": 5,
                     "llm_call_id": "b-1", "ts": "2026-12-16T10:00:02+00:00"}


def _parked(monkeypatch):
    """Every pause of the wait meets an exact Pause: the wait and the round's usage come back from their saved JSON."""
    step = loop._transport_wait_step

    def parked(episode, *, tools, **options):
        going, usage = step(episode, tools=tools, **options), tools._ctx._accumulated_usage
        if going:
            saved, facts = json.loads(json.dumps([episode.carried(time.monotonic(), time.time()), usage], default=str))
            vars(episode).update(vars(loop_transport.TransportWaitEpisode.resumed(saved, time.monotonic(), time.time())))
            usage.clear()
            usage.update(facts)
        return going

    monkeypatch.setattr(loop, "_transport_wait_step", parked)
