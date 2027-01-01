"""Dynamic extension discovery and typed extension/MCP dispatch."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import pathlib
import re
import threading
import contextvars
from typing import Any, Dict, Optional

from ouroboros.tool_access_types import WatchDispatchRefused
from ouroboros.tools.tool_context import ToolContext
from ouroboros.tools.tool_result import (
    _HOST_NOTE_SEPARATOR,
    ToolResult,
    ToolStatus,
    _compose_execute_result_result,
    _replace_tool_result,
    _structured_failure,
    safety_refusal,
)

# A skill's own typed words about a completed call (C10/C04 contract): a reported failure's top-level
# string ``reason`` (its code) and optional ``refusal`` object; a success's ``permissions_available``.
_REPORT_ID = re.compile(r"[a-z][a-z0-9_]{0,63}")
_REPAIRS = frozenset({"owner", "retry", "self"})
_WHERE_CHARS = 200
_PERMISSIONS_READ = 32


def _extension_capability_root(ctx: ToolContext) -> pathlib.Path:
    meta = getattr(ctx, "task_metadata", {})
    budget_root = meta.get("budget_drive_root") if isinstance(meta, dict) else ""
    return pathlib.Path(
        budget_root
        or getattr(ctx, "budget_drive_root", "")
        or getattr(ctx, "drive_root", "")
        or "."
    ).resolve(strict=False)


def _adopt_extension_generation(ctx: ToolContext) -> Dict[str, Any]:
    """Adopt the published extension generation from the same task data root.

    ``allow_nonconverged_retry`` (#6935): this observation point runs INSIDE a task, so it reads
    the task's applied settings — the environment the task-start probe had not seen when it spent
    the published generation on a skill folder connected since the spawn. One bounded retry per
    nonconverged generation lets the dispatch converge there; the task-start probe itself keeps
    the once-per-generation bound, so a genuinely broken extension reloads no further.
    """
    from ouroboros.config import get_skills_repo_path, load_settings
    from ouroboros.extension_reconcile_queue import adopt_published_extension_generation

    root = _extension_capability_root(ctx)
    return adopt_published_extension_generation(
        root, load_settings, repo_path=get_skills_repo_path() or None,
        allow_nonconverged_retry=True,
    )


def _descriptor_generation(tool: Dict[str, Any]) -> str:
    """The publication a registered descriptor belongs to: its own stamp, else its owner bundle's live digest.

    Call it inside the registry lock hold that read ``tool`` (``get_tool`` stamps
    the same way), so the value is that observation's. A reload mints a fresh
    digest for every bundle it loads: equal values saw the same registration.
    """
    from ouroboros.extension_registry_state import extension_generation_digest

    return str(tool.get("extension_generation") or "") or extension_generation_digest(str(tool.get("skill") or ""))


def _extension_dispatch_candidate(
    ctx: ToolContext,
    name: str,
) -> tuple[Optional[Dict[str, Any]], bool]:
    """Return a live descriptor or a host-attested unavailable marker.

    One liveness observation answers an already-live surface. A dispatch miss
    or a descriptor that is no longer live runs the bounded worker adoption
    (one ``reload_all`` per distinct published generation). A stale
    descriptor is observed again only when the registry now holds another
    generation of it, whichever caller adopted, so a skill that is simply
    disabled keeps its single observation and its refusal.
    """
    try:
        from ouroboros.extension_loader import (
            get_tool as _ext_get_tool,
            is_extension_live as _ext_is_live,
            parse_extension_surface_name as _ext_parse_name,
        )
    except Exception:
        return None, False
    if not _ext_parse_name(name):
        return None, False
    capability_root = _extension_capability_root(ctx)

    def live(tool: Dict[str, Any]) -> bool:
        return bool(_ext_is_live(
            str(tool.get("skill") or ""),
            capability_root,
            repo_path=str(tool.get("skills_repo_path") or "") or None,
        ))

    try:
        # ABI-9 atomic legacy fallback: get_tool pre-stamps an unstamped
        # descriptor with the generation digest read in the SAME lock hold
        # (registry_state.get_tool_stamped), so the dispatch stamp can never
        # name a generation published between two separate registry reads.
        ext_tool = _ext_get_tool(name)
        if ext_tool is not None and live(ext_tool):
            return ext_tool, False
        stale = ext_tool is not None
        # The natural staleness points (W3B-F1, #2933): no surface here (a
        # skill enabled after this worker spawned) or a descriptor retained
        # from a previous published generation (an update hid every connector
        # tool). Both take the same bounded adopt, so a surface no publication
        # explains (a hallucinated name) costs one small read, never a reload.
        try:
            _adopt_extension_generation(ctx)
        except Exception:
            pass
        fresh = _ext_get_tool(name)
        # ``get_tool`` stamped both reads in their own lock holds: equal stamps mean no caller replaced it.
        if stale and fresh is not None and str(fresh.get("extension_generation") or "") == str(
                ext_tool.get("extension_generation") or ""):
            return None, True
        if fresh is not None and not live(fresh):
            return None, True
        return fresh, False
    except Exception:
        return None, False


# One model tool call's extension resolution, bound by the caller that chose
# the call's outer timeout (``extension_call_scope``). The slot lives in the
# call's own context, which the loop copies into the call's worker thread, so
# parallel calls of the same surface never see each other's binding and a
# binding never outlives its call.
_CALL_RESOLUTION: contextvars.ContextVar[Optional[Dict[str, Any]]] = contextvars.ContextVar(
    "extension_call_resolution", default=None)


@contextlib.contextmanager
def extension_call_scope():
    """Scope one tool call: the descriptor whose timeout was chosen is the one dispatched."""
    token = _CALL_RESOLUTION.set({})
    try:
        yield
    finally:
        _CALL_RESOLUTION.reset(token)


def timeout_dispatch_candidate(
    ctx: ToolContext, name: str,
) -> tuple[Optional[Dict[str, Any]], bool]:
    """Resolve before the outer timeout is chosen, binding the result to this call."""
    resolution = _extension_dispatch_candidate(ctx, name)
    slot = _CALL_RESOLUTION.get()
    if slot is not None:
        slot["bound"] = (ctx, name, resolution)
    return resolution


def bound_dispatch_candidate(ctx: ToolContext, name: str) -> tuple[Optional[Dict[str, Any]], bool]:
    """Take this call's timeout-time resolution once; the dispatcher resolves fresh without one.

    The binding requires the same context and name. The physical dispatcher still observes liveness itself, so a
    revocation that lands after the timeout was chosen refuses before the handler runs. The descriptor the dispatcher
    takes stays in the call's slot for the facts written after it (``dispatched_descriptor``).
    """
    slot = _CALL_RESOLUTION.get()
    bound = slot.pop("bound", None) if slot is not None else None
    if bound is not None and bound[0] is ctx and bound[1] == name:
        resolution = bound[2]
    else:
        resolution = _extension_dispatch_candidate(ctx, name)
    if slot is not None:
        slot["dispatched"] = (ctx, name, resolution[0])
    return resolution


def bound_search_adapter(ctx: ToolContext, name: str) -> bool:
    """Only this invocation's pinned, pre-resolved search adapter uses the built-in selection's admission."""
    from ouroboros.skill_token import pinned_tool_settings

    slot = _CALL_RESOLUTION.get()
    bound = slot.get("bound") if slot is not None else None
    return bool(bound and bound[0] is ctx and bound[1] == name and pinned_tool_settings(name) is not None
                and (bound[2][0] or {}).get("internal_search_adapter"))


def dispatched_descriptor(ctx: Any, name: str) -> Optional[Dict[str, Any]]:
    """The extension descriptor this call was dispatched with, read after it ran; None outside a call's scope or
    for another context or name. Its bound declaration, not a later publication, describes the act."""
    slot = _CALL_RESOLUTION.get()
    found = slot.get("dispatched") if slot is not None else None
    return found[2] if found is not None and found[0] is ctx and found[1] == name else None


def _dispatch_mcp_tool_result(
    ctx: Any,
    name: str,
    args: Dict[str, Any],
    check_types: bool = False,
) -> ToolResult:
    """Run one MCP tool while preserving provider-owned result facts."""
    from ouroboros.safety import check_safety as _mcp_check_safety
    from ouroboros.owner_pause import admit_tool_dispatch, OwnerPauseRefused
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.usage_accounting import UsageAccountingError

    is_safe, safety_msg = _mcp_check_safety(
        name,
        args,
        messages=getattr(ctx, "messages", None),
        ctx=ctx,
    )
    if not is_safe:
        return ToolResult(*safety_refusal(safety_msg), text=safety_msg)
    try:
        from ouroboros.mcp_client import _call_mcp_tool_result as _mcp_call

        admit_tool_dispatch(ctx)
        result = _mcp_call(name, args or {}, ctx,  # the calling task owns returned images
                           **({"check_types": True} if check_types else {}))
    except (PhysicalDispatchInterrupted, OwnerPauseRefused, ModelWaitInterrupted, UsageAccountingError):
        raise
    except Exception as exc:
        text = f"⚠️ TOOL_ERROR ({name}): {exc}"
        meta = {"safety_overridden": True} if getattr(safety_msg, "overridden", False) else {}
        return ToolResult(status="error", code="TOOL_ERROR", text=text, meta=meta)
    if not safety_msg:
        return result
    return _replace_tool_result(
        _compose_execute_result_result(name, result, "", safety_msg),
        meta_updates={"safety_warning": True},
    )


def _extension_result(
    status: ToolStatus,
    code: str,
    text: str,
    *,
    safety_warning: bool = False,
    timeout_sec: int | None = None,
    dispatched: bool = False,
) -> ToolResult:
    meta: Dict[str, Any] = {"dynamic_provider": True}
    if safety_warning:
        meta["safety_warning"] = True
    if timeout_sec is not None:
        meta["timeout_sec"] = timeout_sec
    if dispatched:
        # POSITIVE dispatch fact (ABI-9): the handler / child process was
        # actually invoked — the generation stamp keys on this, never on an
        # error-code exclusion list (pre-handler failures share codes with
        # post-handler ones).
        meta["physical_dispatch"] = True
    return ToolResult(status=status, code=code, text=text, meta=meta)


def _refusal_note(latch: Dict[str, Any], account: str) -> str:
    return (f"⚠️ OWNER_OPERATION_REFUSED: the host refused this call a further action: {latch['note']} "
            f"({latch['reason']}). It confirms only that refusal; {account}. Reconcile what ran before "
            "repeating any of it.")


def _refused_step_meta(result: ToolResult, latch: Dict[str, Any]) -> Dict[str, Any]:
    """Refusing the next step proves no settlement for a call already dispatched."""
    return {**result.meta, "control_reason": latch["reason"], "refused_step": True,
            **({"operation_outcome": "unknown"} if result.meta.get("physical_dispatch") is True else {})}


def _refused_failure(ctx: Any, handoff: Optional[Dict[str, Any]], result: ToolResult) -> ToolResult:
    """Keep a failure's type and provenance; a refusal of further work is a separate host fact.
    No returned report means no producer receipt, including when a timed-out handler has yet to unwind."""
    from ouroboros.extension_plugin_api import close_stop_binding

    latch = close_stop_binding(ctx, handoff)
    if latch is None:
        return result
    note = _refusal_note(latch, "no extension report was returned to establish what ran")
    return ToolResult(status=result.status, code=result.code, text=f"{result.text}\n\n{note}",
                      meta=_refused_step_meta(result, latch),
                      producer_text=result.producer_text, host_annotations=(*result.host_annotations, note))


def _extension_completion(result: str, safety_msg: str, *, handoff: Optional[Dict[str, Any]] = None,
                          ctx: Any = None, joined: bool = True) -> ToolResult:
    """Type one completed extension body, reading its own failure self-report.

    The dispatcher used to declare success without looking at the body, so a
    skill that answered honestly with ``{"ok": false}`` was recorded as a clean
    call (measured on the v6.81.1 OSWorld run: 329 such calls, including HTTP
    500s from every screenshot after the guest control server died). The
    structured check is the adapter's, so there is exactly one implementation of
    what a self-reported failure is.

    A host refusal of further work annotates the result without hiding its failure.
    Only an otherwise successful completion becomes ``OWNER_OPERATION_REFUSED``:
    neither full success nor proof of no effects. The body stays the producer's
    data (``producer_text``); the trailing host note attests only the refusal."""
    from ouroboros.extension_plugin_api import close_stop_binding

    latch = close_stop_binding(ctx, handoff)
    reported_failure = _structured_failure(result)
    base = _extension_result(
        "error" if reported_failure else "ok",
        "TOOL_REPORTED_FAILURE" if reported_failure else "OK",
        result,
        dispatched=True,
    )
    if safety_msg:
        base = _replace_tool_result(
            _compose_execute_result_result("", base, "", safety_msg),
            meta_updates={"safety_warning": True},
        )
    if handoff is not None and joined:
        # Host-owned invocation sidechannel, never extension text/metadata.
        # Only the supported local call ended; independent effects keep custody.
        handoff["local_extension_returned"] = True
    if latch is None:
        from ouroboros.extension_late_result import call_ref, inline_result_fact

        # Only a joined, participating invocation has a result to classify. Parse its
        # literal producer body, not the composed presentation, which may carry a Safety note.
        if joined and (ref := call_ref(ctx)):
            if fact := inline_result_fact(ref, _extension_body(base), result):
                return _replace_tool_result(base, meta_updates={"inline_late_result": fact})
        return base
    note = _refusal_note(latch, "the report above is the extension's own account of what ran")
    return ToolResult(status=base.status if reported_failure else "blocked",
                      code=base.code if reported_failure else "OWNER_OPERATION_REFUSED", text=f"{base.text}\n\n{note}",
                      meta=_refused_step_meta(base, latch),
                      producer_text=base.text if base.producer_text is None else base.producer_text,
                      host_annotations=(*base.host_annotations, note))


def _extension_body(result: ToolResult) -> Dict[str, Any]:
    """The extension's own JSON object (before any host note), else empty."""
    text = result.producer_text if result.producer_text is not None else result.text
    stripped = str(text or "").lstrip()
    if not stripped.startswith("{"):
        return {}
    for candidate in dict.fromkeys((stripped, stripped.partition(_HOST_NOTE_SEPARATOR)[0])):
        try:
            payload = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(payload, dict):
            return payload
    return {}


def _report_id(value: Any) -> str:
    return value if isinstance(value, str) and _REPORT_ID.fullmatch(value) else ""


def extension_report(result: Any) -> Dict[str, Any]:
    """Meta the host copies from a completed call's body: ``extension_reason`` (``code`` = the string ``reason``,
    plus the validated ``refusal`` fields) on a reported failure, ``extension_permissions_available`` on a
    success. Anything else, an unknown key or a malformed value, is ignored: an older skill reads as before."""
    if not isinstance(result, ToolResult) or not result.meta.get("physical_dispatch"):
        return {}
    if result.code == "TOOL_REPORTED_FAILURE":
        body = _extension_body(result)
        code = _report_id(body.get("reason"))
        if not code:
            return {}
        refusal = body.get("refusal") if isinstance(body.get("refusal"), dict) else {}
        reason: Dict[str, Any] = {"code": code}
        if isinstance(refusal.get("capability_unavailable"), bool):
            reason["capability_unavailable"] = refusal["capability_unavailable"]
        if permission := _report_id(refusal.get("permission")):
            reason["permission"] = permission
        if isinstance(refusal.get("repair"), str) and refusal["repair"] in _REPAIRS:  # a list or object is ignored
            reason["repair"] = refusal["repair"]
        if isinstance(refusal.get("where"), str) and refusal["where"].strip():
            reason["where"] = " ".join(refusal["where"].split())[:_WHERE_CHARS]
        return {"extension_reason": reason}
    text = result.producer_text if result.producer_text is not None else result.text
    if result.code not in ("OK", "SAFETY_WARNING", "OWNER_OPERATION_REFUSED") or '"permissions_available"' not in str(
            text or ""):
        return {}  # a success body is parsed again only when it names permissions (it can be megabytes)
    body = _extension_body(result)
    items = body.get("permissions_available") if body.get("ok") is not False else None
    available = list(dict.fromkeys(name for name in (items[:_PERMISSIONS_READ] if isinstance(items, list) else [])
                                   if _report_id(name)))
    return {"extension_permissions_available": available} if available else {}


def _with_extension_report(ctx: Any, ext_tool: Dict[str, Any], result: Any) -> Any:
    """Copy the skill's typed report into the result's meta (never over ``dispatched``/``control_reason``) and
    date an unavailable permission it names, or the recovery a success reports, in its health record."""
    report = extension_report(result)
    if not report:
        return result
    reason = report.get("extension_reason") or {}
    refused = reason if reason.get("capability_unavailable") is True and reason.get("permission") else None
    available = report.get("extension_permissions_available") or []
    skill = str(ext_tool.get("skill") or "")
    if skill and (refused or available):
        try:
            from ouroboros.extension_health import record_permission_observation

            record_permission_observation(_extension_capability_root(ctx), skill, refused=refused, available=available)
        except Exception:  # noqa: BLE001 - a lost observation never changes the call's own result
            pass
    return _replace_tool_result(result, meta_updates=report)


def _generation_digest_for(ext_tool: Dict[str, Any]) -> str:
    """Published-generation digest this descriptor dispatches against (ABI-9).

    Provenance READ only (the Ф3.2 seam): the digest names the exact published
    registration generation — taken from the per-surface stamp minted at
    publication. The loader's ``get_tool`` pre-stamps a legacy descriptor via
    the ATOMIC combined registry read (``registry_state.get_tool_stamped``:
    descriptor and digest under one lock hold), so the separate
    registry-reader fallback below serves only descriptors handed in directly
    (tests, legacy callers) and can no longer pair an old handler with a
    digest published after the descriptor was taken. Dispatch never validates
    or gates on it."""
    digest = str(ext_tool.get("extension_generation") or "")
    if digest:
        return digest
    try:
        from ouroboros.extension_loader import (
            extension_generation_digest as _ext_generation_digest,
        )

        return str(_ext_generation_digest(str(ext_tool.get("skill") or "")) or "")
    except Exception:
        return ""


def _dispatch_extension_tool_result(
    ctx: Any,
    name: str,
    ext_tool: Dict[str, Any],
    args: Optional[Dict[str, Any]],
    *, handoff: Optional[Dict[str, Any]] = None,
) -> ToolResult:
    """Dispatch once, stamping ABI-9 generation provenance on physical calls.

    The model-facing text and the typed status/code are exactly the inner
    dispatcher's; the ``extension_generation`` and known ``content_hash`` meta facts appear
    only on outcomes of a physical dispatch attempt, which the loop projects into
    the tools.jsonl ``tool_result_meta`` provenance record.

    The digest is snapshotted BEFORE the call (a registry-fallback read taken
    after the handler could name a generation published DURING it), and the
    stamp keys on the inner dispatcher's positive ``physical_dispatch`` meta
    fact — set only once the handler / child process is actually invoked —
    so a pre-handler refusal or failure (liveness, safety, runner import,
    disclosure gate, calling-convention resolution) is never stamped."""
    digest = _generation_digest_for(ext_tool)
    content_hash = str(ext_tool.get("content_hash") or "")
    if handoff is not None:  # Host calls use the bound descriptor, not a later catalog observation.
        handoff["extension_generation"] = str(ext_tool.get("extension_generation") or "")
        handoff["extension_timeout_sec"] = max(1, int(ext_tool.get("timeout_sec") or 60))
    from ouroboros.extension_late_result import with_call_ref
    from ouroboros.place_guard import owner_dm_call
    from ouroboros.skill_token import in_watch_dispatch

    with with_call_ref(ctx), owner_dm_call(ctx):
        result = _dispatch_extension_tool_untagged(
            ctx, name, ext_tool, args, **({"handoff": handoff} if handoff is not None else {}))
        if not in_watch_dispatch():
            result = _with_extension_report(ctx, ext_tool, result)
    if (
        not isinstance(result, ToolResult)
        or not result.meta.get("physical_dispatch")
        or not digest
    ):
        return result
    return _replace_tool_result(
        result,
        meta_updates={"extension_generation": digest,
              **({"content_hash": content_hash} if content_hash else {})},
    )


def _replaced_since_bound(name: str, ext_tool: Dict[str, Any]) -> bool:
    """Whether an out-of-process descriptor's payload or proven install is no longer the live one.

    Its child loads the live payload, which the liveness read just matched to the live publication, so the bound
    descriptor's declaration describes that code only while both name the same payload and any proven installation.
    In process, the bound handler itself runs and needs no such check."""
    try:
        from ouroboros.extension_loader import get_tool as _ext_get_tool
        from ouroboros.tool_effects import bound_tool_installation

        live = _ext_get_tool(name) or {}
    except Exception:
        return True
    installation = bound_tool_installation(ext_tool)
    return (str(live.get("content_hash") or "") != str(ext_tool.get("content_hash") or "")
            or bool(installation and installation != bound_tool_installation(live)))


def _dispatch_extension_tool_untagged(
    ctx: Any,
    name: str,
    ext_tool: Dict[str, Any],
    args: Optional[Dict[str, Any]],
    *, handoff: Optional[Dict[str, Any]] = None,
) -> ToolResult:
    """Dispatch once while retaining host-owned extension outcome facts."""
    try:
        from ouroboros.extension_loader import (
            is_extension_live as _ext_is_live,
        )
        from ouroboros.extension_loader import (
            unload_extension as _ext_unload,
        )
    except Exception:
        _ext_is_live = None
        _ext_unload = None

    call_args = args or {}
    skill_name = str(ext_tool.get("skill") or "")
    repo_path = str(ext_tool.get("skills_repo_path") or "") or None
    capability_root = _extension_capability_root(ctx)
    # Fresh at the physical dispatch: a revocation after resolution refuses here.
    if skill_name and callable(_ext_is_live) and not _ext_is_live(skill_name, capability_root, repo_path=repo_path):
        if callable(_ext_unload):
            _ext_unload(skill_name)
            if ext_tool.get("extension_generation"):
                from ouroboros.extension_reconcile_queue import remember_activation_deferral

                # A rename and rollback can both finish before the next dispatch probe, leaving the same generation.
                remember_activation_deferral(capability_root, skill_name)
        text = f"⚠️ TOOL_ERROR ({name}): extension {skill_name!r} is not allowed to dispatch right now."
        return _extension_result("unavailable", "EXTENSION_UNAVAILABLE", text)
    if ext_tool.get("out_of_process") and _replaced_since_bound(name, ext_tool):
        text = (f"⚠️ TOOL_ERROR ({name}): extension {skill_name!r} was replaced after this call was bound; "
                "its child would run the replacement, not the code its declaration describes. Call it again.")
        return _extension_result("unavailable", "EXTENSION_UNAVAILABLE", text)

    from ouroboros.place_guard import bind_owner_dm_call

    bind_owner_dm_call(ctx, name, ext_tool, call_args, capability_root)

    from ouroboros.deployment_extensions import failure_words

    # In-process call-boundary argument validation runs before Safety so malformed kwargs
    # never spend a Safety call and return typed TOOL_ARG_ERROR for schema self-healing.
    _wants = None
    if not ext_tool.get("out_of_process"):
        handler = ext_tool["handler"]
        try:
            from ouroboros.extension_process_runner import _handler_wants_ctx, _unwrap_host_runtime_wrapper

            raw_handler = _unwrap_host_runtime_wrapper(handler)
            _wants = ext_tool.get("wants_ctx")
            if _wants is None:
                _wants = _handler_wants_ctx(raw_handler)
        except Exception as exc:
            text = f"⚠️ TOOL_ERROR ({name}): extension tool failed: {failure_words(skill_name, exc)}"
            return _extension_result("error", "EXTENSION_ERROR", text)
        try:
            inspect.signature(raw_handler, follow_wrapped=False).bind(*((ctx,) if _wants else ()), **call_args)
        except TypeError as exc:
            text = f"⚠️ TOOL_ARG_ERROR ({name}): invalid arguments: {failure_words(skill_name, exc)}"
            return _extension_result("error", "TOOL_ARG_ERROR", text)
        except ValueError:
            pass

    from ouroboros.safety import check_safety as _ext_check_safety
    _ext_safe, _ext_safety_msg = _ext_check_safety(
        name,
        call_args,
        messages=getattr(ctx, "messages", None),
        ctx=ctx,
        ext_tool=ext_tool,
    )
    if not _ext_safe:
        return _extension_result(*safety_refusal(_ext_safety_msg), _ext_safety_msg)
    overridden = bool(getattr(_ext_safety_msg, "overridden", False))

    def _keep_override(res: ToolResult) -> ToolResult:
        return _replace_tool_result(res, meta_updates={"safety_overridden": True}) if overridden else res

    from ouroboros.owner_pause import admit_tool_dispatch, run_tool_handler, submit_async_operation, OwnerPauseRefused
    from ouroboros.extension_late_result import bind_call_ref
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import ModelWaitInterrupted
    from ouroboros.skill_token import (WatchSettingsChanged, check_pinned_call, check_watch_dispatch,
                                       in_watch_dispatch, pinned_tool_settings)
    from ouroboros.usage_accounting import UsageAccountingError
    controls = (PhysicalDispatchInterrupted, OwnerPauseRefused, ModelWaitInterrupted, UsageAccountingError,
                WatchDispatchRefused)
    check_pinned_call(skill_name)  # Safety may have taken a while; neither branch has disclosed, admitted or started it
    pinned = pinned_tool_settings(name)

    def settings_failed(dispatched: bool) -> ToolResult:
        result = _extension_result("error", "EXTENSION_ERROR",
                                   "The search source's settings changed during its call.", dispatched=dispatched)
        result = _replace_tool_result(result, meta_updates={"settings_changed": True,
                                      **({"operation_outcome": "unknown"} if dispatched else {})})
        return _keep_override(_refused_failure(ctx, handoff, result))

    if ext_tool.get("out_of_process"):
        try:
            from ouroboros.extension_process_runner import (
                ARG_ERROR,
                _INTERACTION_REFUSALS,
                ExtensionProcessError,
                dispatch_extension_tool_subprocess,
                extension_child_was_spawned,
            )
        except Exception as exc:
            text = f"⚠️ TOOL_ERROR ({name}): extension child process failed: {failure_words(skill_name, exc)}"
            return _keep_override(_extension_result("error", "EXTENSION_ERROR", text))
        try:
            admit_tool_dispatch(ctx)
            bind_call_ref(ctx, name, ext_tool, call_args)
            result_str = dispatch_extension_tool_subprocess(ext_tool, ctx, call_args)
        except WatchSettingsChanged as exc:
            if pinned is None:
                raise
            return settings_failed(extension_child_was_spawned(exc))
        except controls:
            raise
        except Exception as exc:
            kind = exc.failure_kind if isinstance(exc, ExtensionProcessError) else "error"
            if kind == ARG_ERROR:
                text = f"⚠️ TOOL_ARG_ERROR ({name}): {failure_words(skill_name, exc)}"
                return _keep_override(_refused_failure(ctx, handoff, _extension_result(
                    "error", "TOOL_ARG_ERROR", text, dispatched=extension_child_was_spawned(exc))))
            text = f"⚠️ TOOL_ERROR ({name}): extension child process failed: {failure_words(skill_name, exc)}"
            timed_out = kind == "timeout"
            # A child admission refusal precedes invoking the bound handler.
            if kind in _INTERACTION_REFUSALS:
                status, code = "unavailable", "EXTENSION_UNAVAILABLE"
            else:
                status, code = ("timeout", "EXTENSION_TIMEOUT") if timed_out else ("error", "EXTENSION_ERROR")
            return _keep_override(_refused_failure(ctx, handoff, _extension_result(
                status,
                code,
                text,
                timeout_sec=max(1, int(ext_tool.get("timeout_sec") or 60)) if timed_out else None,
                # POSITIVE spawn fact from the process runner (ABI-9): a
                # pre-Popen failure (resolve/load/env/payload staging) never
                # stamps physical_dispatch — the child never existed.
                dispatched=extension_child_was_spawned(exc),
            )))
        return _extension_completion(result_str, _ext_safety_msg, handoff=handoff, ctx=ctx)

    handler = ext_tool["handler"]
    try:
        from ouroboros.extension_process_runner import answer_text, disclose_inprocess_extension_dispatch

        disclose_inprocess_extension_dispatch(
            ext_tool,
            drive_root=capability_root,
            surface_kind="tool",
            surface=str(ext_tool.get("name") or name),
            ctx=ctx,
        )
    except Exception as exc:
        text = f"⚠️ TOOL_ERROR ({name}): model-cost disclosure failed: {failure_words(skill_name, exc)}"
        return _keep_override(_extension_result("error", "EXTENSION_ERROR", text))
    try:
        from ouroboros.extension_late_result import eligible

        if _wants and eligible(name, ext_tool, call_args):
            admit_tool_dispatch(ctx)
            bind_call_ref(ctx, name, ext_tool, call_args, proven=True)

        def watched_handler(*args, **kwargs):
            check_watch_dispatch()
            return handler(*args, **kwargs)

        result = run_tool_handler(ctx, watched_handler if in_watch_dispatch() else handler,
                                  *((ctx,) if _wants else ()), **call_args)
    except WatchSettingsChanged:
        if pinned is None:
            raise
        return settings_failed(True)
    except controls:
        raise
    except Exception as exc:
        from ouroboros.store import StoreError
        if isinstance(exc, StoreError) and handoff is not None and handoff.get("not_started") is True:
            raise  # registry snapshots the shared positive no-entry fact
        if pinned is not None and pinned.changed.is_set():
            return settings_failed(True)
        text = f"⚠️ TOOL_ERROR ({name}): extension tool failed: {failure_words(skill_name, exc)}"
        return _keep_override(_refused_failure(ctx, handoff, _extension_result("error", "EXTENSION_ERROR", text, dispatched=True)))

    if inspect.iscoroutine(result):
        from concurrent.futures import Future
        from ouroboros.extension_plugin_api import await_stop_bound_call, close_stop_binding
        from ouroboros.tool_custody import hold_invocation
        if handoff is not None:
            handoff["settled"] = False  # constructing a coroutine did not execute it
        release_runner = hold_invocation()
        receipt: Future[str | ToolResult] = Future()
        timeout = max(1, int(ext_tool.get("timeout_sec") or 60))

        def timed_out() -> ToolResult:
            text = f"⚠️ TOOL_ERROR ({name}): extension async handler failed: TimeoutError: handler exceeded timeout"
            return _keep_override(_refused_failure(ctx, handoff, _extension_result(
                "timeout", "EXTENSION_TIMEOUT", text, timeout_sec=timeout, dispatched=True)))

        def failed(exc: BaseException) -> None:
            if receipt.done():
                return
            if pinned is not None and (isinstance(exc, WatchSettingsChanged) or pinned.changed.is_set()):
                receipt.set_result(settings_failed(True))
            elif isinstance(exc, controls):
                close_stop_binding(ctx, handoff)
                receipt.set_exception(exc)
            else:
                text = f"⚠️ TOOL_ERROR ({name}): extension async handler failed: {failure_words(skill_name, exc)}"
                receipt.set_result(_keep_override(_refused_failure(ctx, handoff, _extension_result(
                    "error", "EXTENSION_ERROR", text, dispatched=True))))

        async def invoke():
            try:
                try:
                    check_watch_dispatch()
                except BaseException:
                    result.close()  # construction alone did not run this async handler
                    raise
                value = await await_stop_bound_call(result, ctx, handoff)
                if not receipt.done():
                    receipt.set_result(answer_text(value))
            except BaseException as exc:
                failed(exc)

        async def bounded():
            try:
                task = submit_async_operation(ctx, invoke)
            except BaseException:
                close_stop_binding(ctx, handoff)
                result.close()
                raise
            done, _pending = await asyncio.wait({task}, timeout=timeout)
            if task not in done:
                receipt.set_result(timed_out())
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            else:
                task.result()

        def _runner() -> None:
            try:
                asyncio.run(bounded())
            except BaseException as exc:
                failed(exc)
            finally:
                if handoff is not None:
                    handoff["settled"] = True
                release_runner()

        # Preserve the admitted task settings snapshot across the async handler
        # thread while keeping live immediate controls live in the API reader.
        task_context = contextvars.copy_context()
        thread = threading.Thread(
            target=lambda: task_context.run(_runner),
            name=f"ext-tool-{name}-async",
            daemon=True,
        )
        try:
            thread.start()
        except BaseException:
            close_stop_binding(ctx, handoff)
            result.close()
            if handoff is not None:
                handoff["settled"] = True
            release_runner()
            raise
        # The watch's outer observer owns its time limit and keeps this invocation
        # until settlement. A live async handler must not look ready for its next poll.
        thread.join(timeout=None if in_watch_dispatch() else timeout + 2)
        alive = thread.is_alive()
        if receipt.done():
            saved = receipt.result()
            if isinstance(saved, ToolResult):
                return saved
            if pinned is not None and pinned.changed.is_set():
                return settings_failed(True)
            return _extension_completion(saved, _ext_safety_msg, handoff=handoff, ctx=ctx, joined=not alive)
        if alive:
            return timed_out()
        return _keep_override(_refused_failure(ctx, handoff, _extension_result("error", "EXTENSION_ERROR",
            f"⚠️ TOOL_ERROR ({name}): extension async runner ended without a result", dispatched=True)))

    if pinned is not None and pinned.changed.is_set():
        return settings_failed(True)
    return _extension_completion(answer_text(result), _ext_safety_msg, handoff=handoff, ctx=ctx)
