"""Model routers and the host's model/source calls for extensions (PluginAPI 2.8).

An extension may register a model router (``register_model_router``) and, inside a bound call, ask the model the
owner bound to it (``ask_model``) and read its work's sources (``read_source``). The host keeps everything an
extension must not hold: provider keys, the payment, the recipient check, Stop and the deadline.

A call is bound when the host runs it for a work: a router's dispatch (``dispatch_model_router``, whose binding rides
a ContextVar into the router's thread and the contexts copied from it) or a tool call of the same skill made for a
task (``owner_pause._TOOL_OPERATION``, the binding ``get_stop_state`` reads). Only the call itself is bound, never
``register`` or an unload callback. Out of process the per-call child sends each host call (and a router's
``get_stop_state``) over its stdio to the host while its tool or router runs (``serve_child_host_calls``), and the
host answers it in the context the call was dispatched from, so both execution modes meet the same binding, checks
and bounds (``HOST_CALL_MAX_BYTES``).

The host checks the declared permission, bound call, Stop, deadline and current publication, then the router's
admitted revision (router only) and the owner's exact route and recipient (``routing_policy.ask_grant``). ``ask_model`` takes the paid
model path of the host's own service calls: one route reading for the account, the model's concurrency slot, the
calling task's usage scope (category ``extension_model``) and ``chat_observed`` inside the routing policy's dispatch
seam (``routing_policy.plugin_dispatch``: the binding still the owner's, its exact recipient pinned). The host checks
Stop, durable skill liveness and the agreement at preparation, after a physical queue wait and before upload/create.
It checks Stop and liveness before returning the answer. Its roles are ``model_router`` and ``plugin_tool``. ``read_source`` reads
only through the work's own source object (``work_sources.open_work_sources`` under the owner's ``reads``; a router's
comes with its dispatch), never a path or a memory address. A page pins a tool call's grant for later sends; inside a
router's call the legacy whole-memory ``read_memory`` is refused (``router_call_bound``). Every refusal is a
``HostCallError`` with a ``code``.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import logging
import math
import os
import struct
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace
from typing import Any, Dict, Iterator, List, Mapping, Optional, Tuple

from ouroboros.contracts.model_routing import (
    HOST_CALL_MAX_BYTES,
    ROUTER_TIMEOUT_MAX_SEC,
    check_messages,
    check_positive,
    check_route_request,
    route_answer,
    source_page,
)
from ouroboros.contracts.plugin_api import HOST_CALL_CODES, ExecutionMode, ExtensionRegistrationError, HostCallError
from ouroboros.transport_custody import ProviderNotDispatched

log = logging.getLogger(__name__)

_PERMISSIONS = {"ask_model": "ask_model", "read_source": "read_sources"}
HOST_CALL_PERMISSIONS = frozenset(_PERMISSIONS.values())  # a tool child with either speaks host calls on its stdio
_STOP_STATE = "stop_state"  # a router child's get_stop_state, answered by the host; no permission
_MODEL_REFUSALS = ("budget", "deadline", "model_unavailable", "context_overflow")
_ENVELOPE_BYTES = 4096
_STOP_READ_SEC = 0.5  # how often a waiting router dispatch rereads the work's Stop
# What a router that declares no ``read_sources`` does not receive: the request's source content, emptied.
_UNREAD = {"conversation": {"rows": [], "next": None}, "decisions": [], "corrections": [], "memory": [],
           "memory_next": None}
_ROUTER_CALL: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "ouroboros_extension_router_call", default=None)
_child_channel: Optional["_ChildHostCalls"] = None


class _ModelAdmissionRefused(ProviderNotDispatched):
    """A host call's typed refusal before its prepared request could reach the model."""

    def __init__(self, refusal: HostCallError) -> None:
        super().__init__(str(refusal))
        self.code = refusal.code


# --- registration and Settings' lists ---

def router_descriptor(skill: str, name: Any, *, title: Any, description: Any = "",
                      timeout_sec: Any = 30) -> Dict[str, Any]:
    """One router's declaration, checked alike for ``register_model_router`` and a child catalog's row."""
    from ouroboros.extension_surface_names import _assert_tool_name

    short = _assert_tool_name(name)
    if not isinstance(title, str) or not title.strip():
        raise ExtensionRegistrationError(f"model router {short!r} needs a title")
    if not isinstance(description, str):
        raise ExtensionRegistrationError(f"model router {short!r} description must be text")
    if (isinstance(timeout_sec, bool) or not isinstance(timeout_sec, int)
            or not 1 <= timeout_sec <= ROUTER_TIMEOUT_MAX_SEC):
        raise ExtensionRegistrationError(
            f"model router {short!r} timeout_sec must be an integer from 1 to {ROUTER_TIMEOUT_MAX_SEC}")
    return {"id": f"{skill}:{short}", "name": short, "title": title.strip(), "description": description,
            "timeout_sec": timeout_sec, "skill": skill}


def registered_routers() -> List[Dict[str, Any]]:
    """This process's router declarations without their handlers (a child catalog's rows)."""
    from ouroboros.extension_registry_state import _lock, _model_routers

    with _lock:
        return [{key: value for key, value in spec.items() if key != "handler" and not key.startswith("_")}
                for _id, spec in sorted(_model_routers.items())]


def model_routers() -> List[Dict[str, Any]]:
    """Every published model router: ``{id, title, description, available, reason}``."""
    from ouroboros.extension_registry_state import _lock, _model_routers, _unloading

    with _lock:
        rows = [(dict(spec), spec["skill"] in _unloading) for spec in _model_routers.values()]
    return [{"id": spec["id"], "title": spec["title"], "description": spec["description"], "available": not closing,
             "reason": "its extension is unloading" if closing else ""}
            for spec, closing in sorted(rows, key=lambda row: row[0]["id"])]


def model_tools() -> List[Dict[str, Any]]:
    """Published extensions whose tools may ask a model: ``{skill, title}`` for each that declares ``ask_model`` and
    has a tool. Whether one may is the owner's routing policy (``tool_models``)."""
    from ouroboros.extension_registry_state import _extensions, _lock, _unloading

    rows = []
    with _lock:
        for name, bundle in sorted(_extensions.items()):
            if name in _unloading or not bundle.tools or not bundle.api_instances:
                continue
            if "ask_model" in bundle.api_instances[0]._permissions:
                manifest = getattr(bundle.loaded_skill, "manifest", None)
                rows.append({"skill": name, "title": str(getattr(manifest, "name", "") or name)})
    return rows


def model_routing_catalog() -> tuple[list[dict], list[dict]]:
    """Read capability lists and their private publication facts from the same live registry."""
    from ouroboros.extension_registry_state import _lock, live_publication

    with _lock:
        return ([{**row, "_publication": live_publication(row["id"].partition(":")[0])} for row in model_routers()],
                [{**row, "_publication": live_publication(row["skill"])} for row in model_tools()])


# --- the binding of a host call ---

def _tool_deadline(record: Dict[str, Any], name: str) -> float:
    """A tool call's host calls end with the tool's own window, counted from its claim."""
    from ouroboros.extension_registry_state import _lock, _tools

    with record["phase_lock"]:
        found = record.get("host_call_deadline")
    if found is not None:
        return found
    with _lock:
        timeout = float((_tools.get(name) or {}).get("timeout_sec") or 60)
    try:
        elapsed = max(0.0, time.time() - datetime.fromisoformat(str(record.get("claimed_at"))).timestamp())
    except (TypeError, ValueError):
        elapsed = 0.0
    with record["phase_lock"]:
        return record.setdefault("host_call_deadline", time.monotonic() + max(0.0, timeout - elapsed))


def _bound(skill: str) -> Optional[Dict[str, Any]]:
    """The router call or tool call of ``skill`` bound in this context, or None."""
    from ouroboros.extension_surface_names import extension_name_prefix
    from ouroboros.owner_pause import _TOOL_OPERATION

    router = _ROUTER_CALL.get()
    if router is not None:
        return router if router["skill"] == skill else None
    active = _TOOL_OPERATION.get()
    if active is None:
        return None
    source, name, record = active
    if not str(name or "").startswith(extension_name_prefix(skill)) or "phase_lock" not in record:
        return None
    return {"kind": "tool", "skill": skill, "subject": skill, "source": source, "record": record,
            "generation": record.get("extension_generation", ""), "deadline": _tool_deadline(record, str(name))}


def _require_continue(binding: Dict[str, Any], *, settling_router: bool = False) -> None:
    """The bound call's Stop; a tool call made for no task has no budget to pay a model from.

    Router settlement distinguishes closing the binding from stopping the work. Host calls still refuse on either.
    """
    from ouroboros.extension_plugin_api import STEP_STOP, _call_stop, _read_call_stop, _stop_answer

    record, source = binding["record"], binding["source"]
    answer = _call_stop(record, source)
    if settling_router and answer["reason"] == "operation_already_returned":
        # Handler exit ends only the binding. An unexplained host closure ends the invocation too.
        with record["phase_lock"]:
            expected_close = record.get("unloaded") or (record.get("stop_binding_closed") and not record["closed"])
            latched = record.get(STEP_STOP)
        if expected_close:
            reason = latched["reason"] if latched else _read_call_stop(source)
            if reason in ("", "no_task"):
                return  # _decided still checks the policy, publication and consent.
            answer = _stop_answer("stop", reason)
    if answer["status"] == "continue":
        if answer["reason"] == "no_task" and binding["kind"] != "router":
            raise HostCallError("unbound", answer["note"])
        return
    raise HostCallError("stopped" if answer["status"] == "stop" else "unbound", answer["note"])


def _require_revision(ctx: Any) -> str:
    """The routing policy's revision admitted with the work (``task_metadata.routing_revision``), still in force."""
    from ouroboros import routing_policy

    metadata = getattr(ctx, "task_metadata", None)
    admitted = str(metadata.get("routing_revision") or "") if isinstance(metadata, Mapping) else ""
    if not admitted or admitted != routing_policy.policy_revision():
        raise HostCallError("not_permitted", "the owner's routing policy changed since this work was admitted")
    return admitted


def _require_publication(binding: Dict[str, Any], *, router_start: bool = False) -> None:
    """Refresh the captured publication's controls, even if another process applied Off."""
    from pathlib import Path

    from ouroboros.extension_liveness import widget_publication_ready
    from ouroboros.extension_loader import is_extension_live
    from ouroboros.owner_pause import _member_coordinates

    skill, generation = binding["skill"], binding["generation"]
    root, _, _ = _member_coordinates(binding["source"])
    if not (generation and root and (
            is_extension_live(skill, Path(root), repo_path=binding.get("skills_repo_path") or None) if router_start
            else widget_publication_ready(skill, generation, Path(root)))):
        raise HostCallError("not_permitted", f"extension {skill!r} is no longer allowed to serve this call")


def _owner_grant(binding: Dict[str, Any]) -> Tuple[dict, dict]:
    """Read the exact route, source grant and its recipient together, for this publication."""
    from ouroboros import routing_policy

    router = binding["kind"] == "router"
    route, recipient = routing_policy.ask_grant(binding["subject"], router=router, generation=binding["generation"])
    if route is not None and recipient is not None:
        return route, recipient
    if router:
        raise HostCallError("recipient_unconfirmed", "the owner's confirmed routing no longer covers this router")
    raise HostCallError("not_permitted", f"the owner's routing policy binds nothing to {binding['subject']!r}")


def _bind_tool_reads(binding: Dict[str, Any], grant: Tuple[dict, dict], *, remember: bool = False) -> None:
    """Once a tool gets a page it cannot unsee it; changing its source grant or recipient needs a fresh call."""
    if binding["kind"] == "tool":
        record = binding["record"]
        with record["phase_lock"]:
            held = record.setdefault("source_recipient", grant) if remember else record.get("source_recipient")
        if held is not None and held != grant:
            raise HostCallError("not_permitted", "this call read under a different grant; run it again")


def _note_refusal(binding: Dict[str, Any], exc: HostCallError) -> None:
    """A router's host call that met a lost consent decides its dispatch, whatever the router answers afterwards; the
    first refusal of its model names the router's own failure after it (``dispatch_model_router``)."""
    if binding["kind"] != "router" or exc.code not in ("recipient_unconfirmed", *_MODEL_REFUSALS):
        return
    with binding["record"]["phase_lock"]:
        binding["record"].setdefault("refused" if exc.code == "recipient_unconfirmed" else "met", exc.code)


def _refusal(exc: ValueError) -> HostCallError:
    """A source reader's ``ValueError(code[, message])`` as the contract's error."""
    code = str(exc.args[0]) if exc.args else "failed"
    message = str(exc.args[1]) if len(exc.args) > 1 else ""
    return HostCallError(code if code in HOST_CALL_CODES else "failed", message)


# --- host calls ---

def _encoded(value: Any, what: str) -> bytes:
    try:
        data = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise HostCallError("invalid", f"{what} is not plain JSON: {exc}") from None
    if len(data) > HOST_CALL_MAX_BYTES:
        raise HostCallError("too_large", f"{what} exceeds {HOST_CALL_MAX_BYTES} bytes")
    return data


def host_call(skill: str, permissions: Any, op: str, args: Dict[str, Any], *, closing: bool = False) -> Any:
    """``PluginAPI.ask_model``/``read_source`` of ``skill``: out of process over the call's channel to the host, in
    process against the call bound in this context."""
    from ouroboros.extension_plugin_api import current_execution_mode

    permission = _PERMISSIONS.get(op)
    if permission is None or permission not in permissions:
        raise HostCallError("not_permitted", f"skill {skill!r} does not declare the {permission or op!r} permission")
    if closing:
        raise HostCallError("unbound", f"skill {skill!r} is unloading")
    if current_execution_mode() is ExecutionMode.OUT_OF_PROCESS:
        if _child_channel is None:
            raise HostCallError("unbound", "no tool or router call of this skill runs in this process")
        return _child_channel.call(op, args)
    try:
        return serve_host_call(skill, permissions, op, args)
    except HostCallError:
        raise
    except Exception:  # as the child's channel answers it
        log.warning("A host call of extension %s failed", skill, exc_info=True)
        raise HostCallError("failed", "the host could not answer this call") from None


def serve_host_call(skill: str, permissions: Any, op: str, args: Any, *, deadline: Optional[float] = None) -> Any:
    """One host call of ``skill`` against the call bound in this context, within ``deadline`` (monotonic, a child's
    window) as well as the bound call's own. The arguments and the answer each fit ``HOST_CALL_MAX_BYTES``. A router
    child's ``stop_state`` is its ``get_stop_state``."""
    if op == _STOP_STATE:
        return _router_stop_answer(skill)
    permission = _PERMISSIONS.get(op)
    if permission is None or not isinstance(args, Mapping):
        raise HostCallError("invalid", f"{op!r} is no host call with arguments")
    if permission not in permissions:
        raise HostCallError("not_permitted", f"skill {skill!r} does not declare the {permission!r} permission")
    _encoded(args, f"the {op} arguments")
    binding = _bound(skill)
    if binding is None:
        raise HostCallError("unbound", "no tool or router call of this skill runs in this context")
    try:
        _require_continue(binding)
        end = min(binding["deadline"], math.inf if deadline is None else deadline)
        if end <= time.monotonic():
            raise HostCallError("deadline", "this call's time is over")
        _require_publication(binding)
        if op == "read_source":
            return _read_source(binding, args)
        answer = _ask_model(binding, args, end)
        _require_publication(binding)
    except HostCallError as exc:
        _note_refusal(binding, exc)
        raise
    _encoded(answer, f"the {op} answer")
    return answer


def _ask_model(binding: Dict[str, Any], args: Mapping[str, Any], end: float) -> Dict[str, Any]:
    if set(args) - {"messages", "max_tokens", "timeout_sec"}:
        raise HostCallError("invalid", "ask_model takes messages, max_tokens and timeout_sec")
    messages = check_messages(args.get("messages"))
    max_tokens = check_positive(args.get("max_tokens"), "max_tokens", integer=True)
    timeout = check_positive(args.get("timeout_sec"), "timeout_sec")
    revision = _require_revision(binding["source"]) if binding["kind"] == "router" else None
    grant = _owner_grant(binding)
    _bind_tool_reads(binding, grant)
    bound = grant[0]
    model = str(bound.get("model") or "")
    if not model:
        raise HostCallError("not_permitted", f"the owner's routing policy binds no model to {binding['subject']!r}")
    remaining = min(end, time.monotonic() + timeout if timeout else math.inf) - time.monotonic()
    if remaining <= 0:
        raise HostCallError("deadline", "this call's time is over")
    cut = False
    try:
        msg, usage = _send(binding, messages, grant=grant, revision=revision, max_tokens=max_tokens,
                           wall_deadline=time.time() + remaining)
    except HostCallError:
        raise
    except Exception as exc:
        from ouroboros._usage_response import UnusableReplyError

        if not (isinstance(exc, UnusableReplyError) and exc.usability == "unfinished"):
            raise _model_refusal(exc) from None
        msg, usage, cut = exc.reply_message, exc.usage, True
    _require_continue(binding)  # a Stop during the send withholds its answer
    return _answer(msg, usage, model, cut=cut)


def _send(binding: Dict[str, Any], messages: List[Dict[str, str]], *, grant: Tuple[dict, dict],
          revision: Optional[str], max_tokens: Optional[float], wall_deadline: float) -> Any:
    """Use the task's ledger and the exact confirmed recipient. Bind the same admission to preparation and to the
    sender, whose real slot or engine preparation can wait after the launch predicate has passed."""
    from ouroboros import model_concurrency, routing_policy
    from ouroboros.llm import LLMClient
    from ouroboros.llm_observability import chat_observed
    from ouroboros.llm_openai_compatible import SERVICE_EFFORT
    from ouroboros.model_slots import route_binding
    from ouroboros.physical_attempt_context import with_queue_wait_admission
    from ouroboros.route_choice import live_route_scope
    from ouroboros.usage_accounting import (
        bind_physical_attempt_context,
        current_physical_attempt_context,
        current_physical_attempt_predicate,
        usage_scope,
    )

    router = binding["kind"] == "router"
    role = "model_router" if router else "plugin_tool"
    bound = grant[0]
    model, use_local = str(bound["model"]), bool(bound.get("use_local"))
    with live_route_scope():
        account = route_binding(model, use_local, role)[2]
    # Return resource refusals to the bound call: an ordinary model wait can substitute a different recipient.
    kwargs: Dict[str, Any] = dict(messages=messages, model=model, model_role=role, tools=None, use_local=use_local,
                                  model_account_override=account, timeout=max(0.0, wall_deadline - time.time()),
                                  caller_deadline_ts=wall_deadline, wait_for_resources=False)
    if router:
        kwargs["reasoning_effort"] = SERVICE_EFFORT
    if max_tokens is not None:
        kwargs["max_tokens"] = int(max_tokens)
    refused: List[HostCallError] = []
    prior = current_physical_attempt_predicate()
    ctx = binding["source"]
    try:
        with model_concurrency.model_call_scope(model, use_local, deadline_ts=wall_deadline):
            _require_continue(binding)
            with usage_scope(_usage_scope(binding)), \
                    routing_policy.plugin_dispatch(binding["subject"], router=router, revision=revision,
                                                   generation=binding["generation"], expected_grant=grant) as check_recipient:
                def readmit() -> None:
                    try:
                        _require_publication(binding)
                        check_recipient()
                        _bind_tool_reads(binding, grant)
                        if router:
                            _require_revision(ctx)
                        _require_continue(binding)  # the Settings read may have outlasted this bound call
                        if time.time() >= wall_deadline:
                            raise HostCallError("deadline", "this call's time is over")
                    except (HostCallError, routing_policy.RoutingRecipientChanged) as exc:
                        failure = (exc if isinstance(exc, HostCallError) else
                                   HostCallError("recipient_unconfirmed", "the model's recipient no longer stands"))
                        refused.append(failure)
                        _note_refusal(binding, failure)
                        raise _ModelAdmissionRefused(failure) from exc

                def admitted(request: Any) -> bool:
                    if prior is not None and prior(request) is False:
                        return False
                    try:
                        readmit()
                    except _ModelAdmissionRefused:
                        return False
                    return True

                # This prepared request has its own grant, never an enclosing send's queue admission.
                with with_queue_wait_admission(readmit), \
                        bind_physical_attempt_context(current_physical_attempt_context(), admitted):
                    return chat_observed(LLMClient(), drive_root=getattr(ctx, "drive_root", None),
                                         task_id=str(getattr(ctx, "task_id", "") or ""), call_type="extension_model",
                                         **kwargs)
    except Exception:
        if refused:
            raise refused[0] from None
        raise


def _usage_scope(binding: Dict[str, Any]) -> Any:
    """The calling task's usage scope for this send. A tool pays from the scope it runs in; a router dispatched for a
    work pays from that work's, never from a scope its dispatcher happened to run in."""
    from ouroboros.config import runtime_setting
    from ouroboros.usage_accounting import UsageScope, current_usage_scope

    source = f"extension_model:{binding['subject']}"
    ctx = binding["source"]
    meta = getattr(ctx, "task_metadata", None)
    meta = meta if isinstance(meta, Mapping) else {}
    task_id = str(getattr(ctx, "task_id", "") or meta.get("task_id") or "")
    active = current_usage_scope()
    if active is not None and (binding.get("kind") != "router" or active.task_id == task_id):
        return replace(active, category="extension_model", source=source)
    if not task_id:
        raise HostCallError("unbound", "this call names no work whose budget pays for a model")
    try:
        limit = float(runtime_setting("OUROBOROS_PER_TASK_COST_USD", "0") or 0)
    except (TypeError, ValueError):
        limit = 0.0
    return UsageScope(drive_root=meta.get("budget_drive_root") or getattr(ctx, "drive_root", None), task_id=task_id,
                      root_task_id=str(meta.get("root_task_id") or task_id),
                      parent_task_id=str(meta.get("parent_task_id") or ""), category="extension_model",
                      source=source, root_limit_usd=limit if limit > 0 else None)


def _model_refusal(exc: Exception) -> HostCallError:
    """A model send's failure in the contract's codes; the provider's own words stay in the host's log."""
    from ouroboros.llm_attempt import (
        ROUTING_REFUSED, ConnectionUnavailable, PhysicalDispatchInterrupted, RoutingRefusal, recipient_refused,
    )
    from ouroboros.loop_llm_call import classify_llm_exception
    from ouroboros.model_concurrency import ModelSlotTimeout
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.owner_pause import OwnerPauseRefused
    from ouroboros.usage_accounting import DispatchFenced, UsageAccountingError

    log.info("An extension's model call failed", exc_info=exc)
    if recipient_refused(exc):
        return HostCallError("recipient_unconfirmed", "the owner has not confirmed this model's recipient")
    if (isinstance(exc, (PhysicalDispatchInterrupted, ModelWaitInterrupted, OwnerPauseRefused, DispatchFenced))
            or getattr(exc, "code", "") == "model_operation_interrupted" and getattr(exc, "control_reason", "")):
        return HostCallError("stopped", "the work's Stop or Pause ended this model call")
    if isinstance(exc, UsageAccountingError):
        return HostCallError("budget", "the work's budget does not admit this model call")
    if isinstance(exc, (ModelSlotTimeout, TimeoutError)):
        return HostCallError("deadline", "the model did not answer within this call's time")
    if isinstance(exc, RoutingRefusal) and exc.code == ROUTING_REFUSED:
        return HostCallError("model_unavailable", exc.presend_guidance)
    if isinstance(exc, ProviderNotDispatched):
        return HostCallError("model_unavailable", "the bound model could not be reached; nothing was sent")
    if isinstance(exc, ConnectionUnavailable):
        return HostCallError("model_unavailable", "the bound model's connection is unavailable; nothing was sent")
    if classify_llm_exception(exc).kind == "context_overflow":
        return HostCallError("context_overflow", "the request did not fit the bound model's context window")
    return HostCallError("failed", "the model call failed")


def _answer(msg: Any, usage: Any, model: str, *, cut: bool = False) -> Dict[str, Any]:
    """The reply's visible text (no thinking, the final answer of a phased reply) and its usage."""
    from ouroboros._usage_response import (
        CONTENT_REFUSAL_FINISH_REASONS,
        OUTPUT_LIMIT_FINISH_REASONS,
        response_finish_reason,
        text_token_counts,
    )
    from ouroboros.loop_messages import _visible_round_text
    from ouroboros.openai_responses_custody import final_answer_text

    msg, usage = (msg if isinstance(msg, dict) else {}), (usage if isinstance(usage, dict) else {})
    finish = str(response_finish_reason(usage, msg)[1] or "").strip().lower()
    if msg.get("refusal") or finish in CONTENT_REFUSAL_FINISH_REASONS:
        raise HostCallError("failed", "the model declined to answer")
    final = final_answer_text(msg)
    content = msg.get("content") if final is None else final
    prompt, completion = text_token_counts(usage)
    cost = usage.get("cost")
    cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else None
    return {"text": _visible_round_text(content), "model": model,
            "truncated": cut or finish in OUTPUT_LIMIT_FINISH_REASONS,
            "usage": {"input_tokens": prompt, "output_tokens": completion, "cost_usd": cost}}


def _read_source(binding: Dict[str, Any], args: Mapping[str, Any]) -> Dict[str, Any]:
    if set(args) - {"ref", "start", "limit"}:
        raise HostCallError("invalid", "read_source takes ref, start and limit")
    ref, start = args.get("ref"), args.get("start", 0)
    limit = check_positive(args.get("limit"), "limit", integer=True)
    if not isinstance(ref, str) or not ref:
        raise HostCallError("invalid", "ref is a non-empty string")
    if isinstance(start, bool) or not isinstance(start, int) or start < 0:
        raise HostCallError("invalid", "start is a non-negative integer")
    router = binding["kind"] == "router"
    if router:
        _require_revision(binding["source"])
    grant = _owner_grant(binding)
    reads = tuple(grant[0].get("reads") or ())
    if not router and not reads:
        raise HostCallError("not_permitted", f"the owner's routing policy lets {binding['subject']!r} read nothing")
    _bind_tool_reads(binding, grant)
    sources = binding["sources"] if router else _tool_sources(binding, reads)
    if sources is None:
        raise HostCallError("not_found", "this router call was given no sources to read")
    try:
        page = sources.read_source(ref, start=start, limit=limit)
    except HostCallError:
        raise
    except ValueError as exc:
        raise _refusal(exc) from None
    checked = dict(source_page(page))  # every further field of the reader's page passes as it is
    _encoded(checked, "the read_source answer")
    if router:
        _require_revision(binding["source"])
    if _owner_grant(binding) != grant:
        raise HostCallError("not_permitted", "the owner changed this call's source grant while it read")
    _require_publication(binding)
    _require_continue(binding)  # a Stop during the read withholds its page
    _bind_tool_reads(binding, grant, remember=True)
    return checked


def _tool_sources(binding: Dict[str, Any], reads: Tuple[str, ...]) -> Any:
    """The calling work's sources under the owner's current ``reads`` for this skill: opened once per tool call, and
    opened again when those reads changed, so a narrowed grant never serves from the wider view (nor its refs)."""
    record = binding["record"]
    with record["phase_lock"]:
        opened = record.get("work_sources")
    if opened is not None and opened[0] == reads:
        return opened[1]
    ctx = binding["source"]
    metadata = getattr(ctx, "task_metadata", None)
    task = {"id": getattr(ctx, "task_id", ""), "task_id": getattr(ctx, "task_id", ""),
            "chat_id": getattr(ctx, "current_chat_id", None),
            "metadata": dict(metadata) if isinstance(metadata, Mapping) else {}}
    try:
        from ouroboros.work_sources import open_work_sources

        view = open_work_sources(task, ctx=ctx, reads=list(reads))
    except ValueError as exc:
        raise _refusal(exc) from None
    with record["phase_lock"]:
        record["work_sources"] = (reads, view)
    return view


# --- router dispatch ---

def dispatch_model_router(ctx: Any, router: str, request: Mapping[str, Any], *, sources: Any,
                          deadline: float, publication: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, str]]:
    """Run the router ``router`` (``"<skill>:<name>"``) over one work's ``request`` and return its checked answer,
    ``{"option", "reason"}``, or ``None`` when it abstains.

    ``ctx`` names the work (``task_id``, ``task_metadata`` with the admitted ``routing_revision``, ``drive_root``);
    ``sources`` is that work's source object (``work_sources``), the only thing its ``read_source`` reads;
    ``deadline`` is a ``time.monotonic()`` bound; it or the router's own ``timeout_sec``, whichever comes first, is
    the call's one end: for the router, its child (spawn included) and its host calls, and an answer or abstention
    the host could accept only at or after it is refused as ``deadline``. A router that declares no ``read_sources``
    receives the request without its conversation, decisions, corrections and memory. It blocks until the answer, the
    end or the work's Stop; call it outside every lock. A router left running past its end keeps no binding: its later
    host calls are refused.

    Refusals raise ``HostCallError``. Before the router runs, and again whatever it returned or raised, the host reads
    the work's Stop, the policy and the owner's consent. ``stopped`` and a host call's latched
    ``recipient_unconfirmed`` survive an unload. An ordinary unload reports ``not_permitted`` once the owner's
    binding has been checked. Only then ``not_found``, ``invalid``, ``deadline`` or ``failed``; a router that failed
    after the host refused its model reports that refusal (``budget``, ``deadline``, ``model_unavailable``,
    ``context_overflow``). Which model runs after a refusal is the caller's decision; the router's own answer is
    never applied then.
    """
    from ouroboros.extension_registry_state import extension_work_scope

    request = check_route_request(request)
    spec = model_router_publication(router) if publication is None else publication
    if spec is None or spec.get("id") != router:
        raise HostCallError("not_found", f"no published model router {router!r}")
    record: Dict[str, Any] = {"phase_lock": threading.Lock(), "closed": False}
    end = min(float(deadline), time.monotonic() + int(spec["timeout_sec"]))
    binding = {"kind": "router", "skill": spec["skill"], "subject": router, "source": ctx, "record": record,
               "generation": spec["extension_generation"], "skills_repo_path": spec["skills_repo_path"],
               "deadline": end, "sources": sources, "stop_read": 0.0}

    def unload() -> None:  # the publication's cancel: the call ends and its host calls are refused
        with record["phase_lock"]:
            record["closed"] = record["unloaded"] = True

    try:
        _decided(binding, at_entry=True)
        if end <= time.monotonic():
            raise HostCallError("deadline", "no time is left for the router")
        failure: Optional[HostCallError] = None
        answer = None
        with extension_work_scope(spec, SimpleNamespace(cancel=unload)):
            run = _run_router_child if spec.get("out_of_process") else _run_router_in_process
            try:
                answer = run(spec, _scoped_request(request, spec["permissions"]), binding)
            except HostCallError as exc:
                failure = exc
            except Exception:
                log.warning("Model router %s could not be dispatched", router, exc_info=True)
                failure = HostCallError("failed", f"router {router!r} could not be dispatched")
        _decided(binding)  # an answer chosen under a policy or consent no longer in force is never applied
        if failure is None and time.monotonic() >= end:  # nor one the host could accept only at or after the end
            failure = HostCallError("deadline", f"router {router!r} answered after its time")
        if failure is not None:
            with record["phase_lock"]:
                met = record.get("met") if failure.code == "failed" else None
            raise failure if met is None else HostCallError(met, f"router {router!r} failed after its model's {met}")
        return route_answer(answer, request)
    except ExtensionRegistrationError:
        raise HostCallError("not_permitted", f"extension {spec['skill']!r} changed before routing") from None
    except HostCallError:
        raise
    except Exception:
        log.warning("Model router %s could not be dispatched", router, exc_info=True)
        raise HostCallError("failed", f"router {router!r} could not be dispatched") from None
    finally:
        with record["phase_lock"]:
            record["closed"] = True


def _decided(binding: Dict[str, Any], *, at_entry: bool = False) -> None:
    """Decide the router's dispatch: work Stop, latched consent loss, current binding, then publication closure."""
    _require_continue(binding, settling_router=True)
    record = binding["record"]
    with record["phase_lock"]:
        refused = record.get("refused")
    if refused:
        raise HostCallError(refused, "a host call of this router met a consent no longer in force")
    _require_revision(binding["source"])
    _require_publication(binding, router_start=at_entry)
    _owner_grant(binding)


def _scoped_request(request: Dict[str, Any], permissions: Any) -> Dict[str, Any]:
    """What this router receives: without ``read_sources`` the request's own terms and the work's own words, with no
    conversation, decisions, corrections or memory and no ref to follow."""
    if "read_sources" in permissions:
        return request
    scoped = {**request, **{key: value for key, value in _UNREAD.items() if key in request}}
    work = request.get("work")
    if isinstance(work, Mapping):
        attachments = [{**item, "ref": None} if isinstance(item, Mapping) else item
                       for item in work.get("attachments") or ()]
        scoped["work"] = {**{key: value for key, value in work.items() if key not in {"objective_ref", "later_attachments"}},
                          "reply_to": None, "reply_excerpt": None, "attachments": attachments}
        if work.get("objective_truncated") is True:
            scoped["work"]["objective_available"] = False
    return scoped


def model_router_publication(router: str) -> Optional[Dict[str, Any]]:
    """Capture the router and its declared permissions without reading work sources or admitting dispatch."""
    from ouroboros.extension_registry_state import _extensions, _lock, _model_routers, _unloading

    with _lock:
        spec = _model_routers.get(str(router or ""))
        bundle = _extensions.get(spec["skill"]) if spec is not None else None
        if spec is None or bundle is None or spec["skill"] in _unloading or not bundle.generation_digest:
            return None
        loaded = bundle.loaded_skill  # the folder it loaded from, as a published tool names it (skills_repo_path)
        return {**spec, "extension_generation": bundle.generation_digest,
                "installation": bundle.installation, "runtime_identity": bundle.runtime_identity,
                "permissions": frozenset(bundle.api_instances[0]._permissions) if bundle.api_instances else frozenset(),
                "skills_repo_path": spec.get("skills_repo_path") or (str(loaded.skill_dir.parent) if loaded else "")}


def _stopped(binding: Dict[str, Any]) -> bool:
    """Whether the work's Stop ended the router (reread at most every ``_STOP_READ_SEC``)."""
    now = time.monotonic()
    if now - binding["stop_read"] < _STOP_READ_SEC:
        return False
    binding["stop_read"] = now
    try:
        _require_continue(binding)
    except HostCallError:
        return True
    return False


def _run_router_in_process(spec: Dict[str, Any], request: Dict[str, Any], binding: Dict[str, Any]) -> Any:
    """The router on its own thread, with this binding in its context; the dispatch waits, rereading the Stop."""
    from ouroboros.extension_plugin_api import close_stop_binding
    from ouroboros.extension_process_runner import disclose_inprocess_extension_dispatch

    record = binding["record"]
    ctx, done, outcome = binding["source"], threading.Event(), {}

    def run() -> None:
        _ROUTER_CALL.set(binding)
        try:
            outcome["answer"] = spec["handler"](json.loads(json.dumps(request)))
        except BaseException as exc:  # the router's own failure; the host answers ``failed``
            outcome["error"] = exc
        finally:
            close_stop_binding(ctx, record)
            done.set()

    disclose_inprocess_extension_dispatch(spec, drive_root=getattr(ctx, "drive_root", "."),
                                          surface_kind="model_router", surface=spec["id"], ctx=ctx)
    threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True,
                     name=f"model-router:{spec['id']}").start()
    while not done.wait(min(_STOP_READ_SEC, max(0.0, binding["deadline"] - time.monotonic()))):
        if time.monotonic() >= binding["deadline"]:
            raise HostCallError("deadline", f"router {spec['id']!r} did not answer in time")
        if _stopped(binding):
            with record["phase_lock"]:
                # The worker can close host calls just before signalling done. Let settlement read Stop then.
                if record["closed"] or not record.get("stop_binding_closed"):
                    raise HostCallError("stopped", "the work's Stop ended its routing")
    if "error" in outcome:
        log.info("Model router %s failed", spec["id"], exc_info=outcome["error"])
        raise HostCallError("failed", f"router {spec['id']!r} failed")
    return outcome.get("answer")


def _run_router_child(spec: Dict[str, Any], request: Dict[str, Any], binding: Dict[str, Any]) -> Any:
    import pathlib

    from ouroboros.extension_process_runner import (
        ExtensionProcessError,
        _base_env_for_skill,
        _extension_has_model_credentials,
        _operator_settings_for_child,
        _record_extension_dispatch,
        _run_child,
        _skill_for_dispatch,
    )
    from ouroboros.owner_pause import _member_coordinates

    ctx = binding["source"]
    root = pathlib.Path(_member_coordinates(ctx)[0]).resolve(strict=False)
    repo_dir = pathlib.Path(getattr(ctx, "serving_repo_dir", None) or getattr(ctx, "repo_dir", None) or ".")
    skills_repo = pathlib.Path(str(spec.get("skills_repo_path") or repo_dir))
    installation = str(spec.get("installation") or "")
    token = _ROUTER_CALL.set(binding)  # the host-call server runs in a copy of this context
    try:
        skill = _skill_for_dispatch(spec["skill"], root, skills_repo)
        result = _run_child(
            {"mode": "router", "operator_settings": _operator_settings_for_child(skill, root),
             "skill_name": skill.name, "surface": spec["id"], "request": request, "drive_root": str(root),
             "repo_dir": str(repo_dir), "skills_repo_path": str(skills_repo),
             # the payload it was published from, bound as a route's call binds it (``_interaction_target``)
             "content_hash": str(spec.get("content_hash") or ""), "installation": installation,
             "runtime_identity": "" if installation else str(spec.get("runtime_identity") or ""),
             "host_calls": True},  # every router child asks the host its Stop; its model and reads as permitted
            skill_dir=skill.skill_dir, drive_root=root, repo_dir=repo_dir,
            env=_base_env_for_skill(skill, root, repo_dir),
            timeout_sec=int(spec["timeout_sec"]), ends_at=binding["deadline"],  # the call's one end, spawn included
            on_spawn=((lambda: _record_extension_dispatch(
                dispatch_id=f"extension:model_router:{os.urandom(8).hex()}", drive_root=root, skill_name=skill.name,
                surface_kind="model_router", surface=spec["id"], ctx=ctx))
                if _extension_has_model_credentials(skill, root) else None),
            host_calls=functools.partial(serve_child_host_calls, skill=skill.name, permissions=spec["permissions"]),
            interrupt=lambda: _stopped(binding))
    except ExtensionProcessError as exc:
        code = {"stopped": "stopped", "timeout": "deadline"}.get(exc.failure_kind, "failed")
        log.info("Model router %s failed out of process", spec["id"], exc_info=True)
        raise HostCallError(code, f"router {spec['id']!r} {'was stopped' if code == 'stopped' else 'failed'}") from None
    finally:
        _ROUTER_CALL.reset(token)
    return result.get("answer")


def run_child_router(skill_name: str, router: str, request: Dict[str, Any]) -> Dict[str, Any]:
    """The child's ``router`` mode: the loaded router's answer as plain JSON."""
    from ouroboros.extension_registry_state import _lock, _model_routers

    with _lock:
        spec = _model_routers.get(router)
    if spec is None or spec.get("skill") != skill_name:
        raise RuntimeError(f"model router {router!r} is not registered")
    with child_host_calls_open():
        answer = spec["handler"](request)
    return {"answer": json.loads(json.dumps(answer))}


def router_stop_state(skill: str) -> Optional[Dict[str, str]]:
    """``get_stop_state`` in a router call of ``skill``: in process its binding's Stop, in a router's per-call child the
    host's answer over the channel; None outside a router call (a tool call's Stop is ``call_stop_state``'s own)."""
    from ouroboros.extension_plugin_api import _call_stop, _stop_answer

    binding = _ROUTER_CALL.get()
    if binding is not None:
        if binding["skill"] != skill:
            return _stop_answer("unbound", "unbound")
        return _call_stop(binding["record"], binding["source"])
    channel = _child_channel
    if channel is None or channel.mode != "router":
        return None
    try:
        answer = channel.call(_STOP_STATE, {})
    except HostCallError as exc:  # not running a call now (register), or a broken channel: never "continue"
        return _stop_answer("unbound", "unbound") if exc.code == "unbound" else _stop_answer("stop", "stop_unreadable")
    status = answer.get("status") if isinstance(answer, Mapping) else None
    reason = answer.get("reason") if isinstance(answer, Mapping) else None
    if status not in {"continue", "stop", "unbound"} or not isinstance(reason, str):
        return _stop_answer("stop", "stop_unreadable")
    return _stop_answer(status, reason)


def router_call_bound() -> bool:
    """Whether a model router's call runs here: in process its dispatch's context (and contexts copied from it), in a
    router's per-call child while that call runs. ``read_memory`` is refused there: a router reads its work only
    through ``read_source``, under the owner's grant."""
    if _ROUTER_CALL.get() is not None:
        return True
    channel = _child_channel
    return channel is not None and channel.mode == "router" and channel.active.is_set()


def _router_stop_answer(skill: str) -> Dict[str, str]:
    """The host's answer to a router child's ``stop_state``: its dispatch's Stop, as ``get_stop_state`` reads it."""
    from ouroboros.extension_plugin_api import _call_stop, _stop_answer

    binding = _bound(skill)
    if binding is None or binding["kind"] != "router":
        return _stop_answer("unbound", "unbound")
    return _call_stop(binding["record"], binding["source"])


# --- the out-of-process host-call channel ---

def _read_host_frame(stream: Any) -> Optional[tuple]:
    """One ``(kind, body)`` frame (``extension_route_stream``'s framing, this channel's bound), None at a clean end."""
    from ouroboros.extension_route_stream import _read_exact

    first = stream.read(1)
    if not first:
        return None
    size = struct.unpack("!I", first + _read_exact(stream, 3))[0]
    if not 1 <= size <= HOST_CALL_MAX_BYTES + _ENVELOPE_BYTES:
        raise ValueError("host-call frame exceeds its bound")
    return _read_exact(stream, 1), _read_exact(stream, size - 1)


class _ChildHostCalls:
    """The per-call child's end: stdout carries only host-call frames (the extension's own prints go to stderr),
    stdin the host's answers. Installed before the extension loads, open only while its call runs
    (``child_host_calls_open``); one host call at a time."""

    def __init__(self, mode: str) -> None:
        sys.stdout.flush()
        self.output = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
        os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
        self.input = os.fdopen(os.dup(sys.stdin.fileno()), "rb", buffering=0)
        null = os.open(os.devnull, os.O_RDONLY)  # the extension's own stdin reads never take the host's answers
        os.dup2(null, sys.stdin.fileno())
        os.close(null)
        self.mode = mode
        self.active = threading.Event()
        self.lock = threading.Lock()

    def call(self, op: str, args: Any) -> Any:
        from ouroboros.extension_route_stream import _write_frame

        _encoded(args, f"the {op} arguments")
        body = _encoded({"op": op, "args": args}, "the host call")
        with self.lock:
            if not self.active.is_set():
                raise HostCallError("unbound", "no tool or router call of this skill runs now")
            try:
                _write_frame(self.output, b"Q", body)
                frame = _read_host_frame(self.input)
            except (OSError, EOFError, ValueError) as exc:
                raise HostCallError("failed", f"the host-call channel broke: {exc}") from None
        reply = json.loads(frame[1]) if frame is not None and frame[0] == b"R" else None
        if not isinstance(reply, dict):
            raise HostCallError("failed", "the host-call channel closed without an answer")
        if reply.get("ok") is True:
            return reply.get("result")
        raise HostCallError(str(reply.get("code") or "failed"), str(reply.get("message") or ""))


def install_child_host_calls(mode: str) -> None:
    """Reserve this child's stdio for host calls (``_child_main``, before the extension loads); they open only for
    the call itself (``child_host_calls_open``)."""
    global _child_channel
    _child_channel = _ChildHostCalls(mode)


@contextlib.contextmanager
def child_host_calls_open() -> Iterator[None]:
    """Admit new frames only while the handler runs; closing admission never waits on an in-flight reply."""
    channel = _child_channel
    if channel is not None:
        channel.active.set()
    try:
        yield
    finally:
        if channel is not None:
            channel.active.clear()


def serve_child_host_calls(stdout: Any, stdin: Any, overflow: Dict[str, bool], deadline: float, *, skill: str,
                           permissions: Any) -> None:
    """The host's end, on the thread that otherwise drains the child's stdout, in the context the call was dispatched
    from: answer each request until the child closes its stdout. A malformed stream ends the call as an output
    violation (``overflow``); a child gone before its answer simply ends the loop."""
    from ouroboros.extension_route_stream import _write_frame

    while True:
        try:
            frame = _read_host_frame(stdout)
            if frame is None:
                return
            request = json.loads(frame[1]) if frame[0] == b"Q" else None
            if not isinstance(request, dict):
                raise ValueError("not a host-call request")
        except (OSError, EOFError, ValueError):
            overflow["stdout"] = True
            return
        try:
            reply = {"ok": True, "result": serve_host_call(skill, permissions, str(request.get("op") or ""),
                                                           request.get("args"), deadline=deadline)}
        except HostCallError as exc:
            reply = {"ok": False, "code": exc.code, "message": exc.message}
        except Exception:
            log.warning("A host call of extension %s failed", skill, exc_info=True)
            reply = {"ok": False, "code": "failed", "message": "the host could not answer this call"}
        try:
            body = _encoded(reply, "the host's answer")
        except HostCallError as exc:
            body = _encoded({"ok": False, "code": exc.code, "message": exc.message}, "a refusal")
        try:
            _write_frame(stdin, b"R", body)
        except (OSError, ValueError):  # the child is gone and its pipe closed
            return


__all__ = [
    "HOST_CALL_PERMISSIONS", "child_host_calls_open", "dispatch_model_router", "host_call",
    "install_child_host_calls", "model_router_publication", "model_routers", "model_routing_catalog", "model_tools",
    "registered_routers", "router_call_bound",
    "router_descriptor", "router_stop_state", "run_child_router", "serve_child_host_calls", "serve_host_call",
]
