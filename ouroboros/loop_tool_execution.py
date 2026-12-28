"""LLM-loop tool execution: dispatch, timeouts, first-show delivery, live logs."""

from __future__ import annotations

from ouroboros.model_wait import ModelWaitInterrupted, execution_deadline_scope, future_result, monotonic_now

import concurrent.futures
import copy
import contextlib
import contextvars
import json
import logging
import os
import pathlib
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple

from ouroboros import budget_pause
from ouroboros.tool_custody import submit_tool_future
from ouroboros.config import NESTED_SETTLEMENT_MARGIN_SEC, load_settings
from ouroboros.deadline_utils import deadline_clamped_timeout_sec
from ouroboros.extension_late_result import acknowledge_inline_result, local_finish_call
from ouroboros.late_tool_results import late_hint, late_watch_fields, record_call_id
from ouroboros.observability import new_call_id, persist_call
from ouroboros.redaction import mask_for_log
from ouroboros.tool_call_log import (
    CALL_STARTED, CALL_SETTLED, CALL_WAIT_ENDED, append_call_row, append_failed, batch_member_settlement,
    claim_settlement, elapsed_ms, host_settlement, invocation_fields, new_invocation, persist_dispatch_source,
    batch_member_not_started, batch_member_text, start_log_field, worker_phrase, worker_position,
)
from ouroboros.tool_capabilities import (
    FOREGROUND_MUTATIVE_TOOLS, call_segments, legacy_pool_response, load_tool_call_arguments,
    REVIEWED_MUTATIVE_TOOLS,
    STATEFUL_BROWSER_TOOLS,
    routing_action_for_tool, completion_control_call, substantive_tool_calls,
)
from ouroboros.tool_policy import call_label, miss_form, miss_label
from ouroboros.tool_result_delivery import (
    FitCandidate, delivery_notes, prepare_producer_sources, project_tool_result_batch,
    source_reader, typed_result_facts, with_delivery_note, with_producer_source,
)
from ouroboros.tool_result_record import TOOL_RESULT_RECORD_KEY, make_tool_result_record
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.script_tools import interrupted_script, script_dispatch_scope, script_snapshot
from ouroboros.tools.shell_process import COMMAND_TIMEOUT_TOOLS, command_timeout_for_call
from ouroboros.tools.tool_resolution import _normalize_tool_call_args
from ouroboros.tools.tool_result import (
    TOOL_CODE_SPECS, TOOL_MEDIA_REFS_KEY,
    LegacyTextResultAdapter,
    ToolResult,
)
from ouroboros.usage_accounting import BudgetExceeded, UsageAccountingError
from ouroboros.model_wait import pause_control_kind, typed_model_control
from ouroboros.utils import (
    append_jsonl,
    emit_cognitive_operation_event,
    emit_log_event,
    sanitize_tool_args_for_log,
    sanitize_tool_result_for_log,
    truncate_for_log,
    utc_now_iso,
)

log = logging.getLogger(__name__)

_PROCESS_RESULT_TOOLS = frozenset(
    {"run_command", "run_script", "start_service", "stop_service"}
)

def _emit_live_log(tools: ToolRegistry, payload: Dict[str, Any]) -> None:
    """Emit a live log through the registry context queue. Lineage (parent/root task
    ids) is merged in so a SUBAGENT's live log routes to its root project thread
    (C4.4) — only the root is bound, so without lineage the child's log stays in main."""
    tool_ctx = getattr(tools, "_ctx", None)
    event_queue = getattr(tool_ctx, "event_queue", None)
    enriched = dict(payload)
    from ouroboros.task_finalization import schedule_report_ctx
    if enriched.get("tool") == "presence_finish" and schedule_report_ctx(tool_ctx):
        enriched.pop("args", None)  # the exact call remains in the task's own retained evidence
        enriched.pop("result_preview", None)
    meta = _tool_task_metadata(tools)
    from ouroboros.project_placement import live_card_origin_meta
    for key, val in {**live_card_origin_meta(None, meta), **{k: meta[k] for k in ("parent_task_id", "root_task_id") if meta.get(k)}}.items():
        enriched.setdefault(key, val)
    # Tools share the cognitive-operation idle lease;
    # a timeout/late notice deliberately does NOT close the lease because the
    # worker thread may still be running after the logical caller returned.
    # The settlement row (``CALL_SETTLED``) closes it: every call publishes it
    # before its ``tool_call_finished`` frame, so that frame states no change.
    operation_id = str(enriched.get("invocation_id") or enriched.get("tool_call_id") or "")
    event_type = str(enriched.get("type") or "")
    if operation_id and event_type in {"tool_call_started", CALL_SETTLED}:
        emit_cognitive_operation_event(
            event_queue,
            task_id=str(enriched.get("task_id") or getattr(tool_ctx, "task_id", "") or ""),
            operation_id=operation_id,
            phase="started" if event_type == "tool_call_started" else "finished",
            kind="tool",
            task_attempt=enriched.get("task_attempt", getattr(tool_ctx, "task_attempt", None)),
            execution_id=str(enriched.get("execution_id") or ""),
            round_id=str(enriched.get("round_id") or ""),
            tool=str(enriched.get("tool") or ""),
        )
    emit_log_event(
        event_queue,
        {"ts": utc_now_iso(), **enriched},
        log_label="tool live",
    )


def _publish_settlement(tools, drive_logs, row):
    if completion_control_call(str(row.get("tool") or "")):
        row["completion_control"] = True
    action = routing_action_for_tool(str(row.get("tool") or ""))
    if action:
        row["routing_action"] = action
    outcome = _append_tool_log(tools, drive_logs, dict(row))
    _emit_live_log(tools, {**row, **({"settlement_log": outcome} if append_failed(outcome) else {})})
    return outcome


def _result_preview(result: str, failed: bool, limit: int) -> str:
    """A log row's copy of a result. A failure's is the text of an error, so it hides the keys saved in Settings too; an
    ordinary answer keeps a common word that is also a setting."""
    return truncate_for_log((mask_for_log if failed else sanitize_tool_result_for_log)(result), limit)


def _settle_host_error(tools, drive_logs, live, invocation, outcome):
    """Record a submission failure or a failed future through one settlement guard: ``interrupted`` when a control
    ended the call, else the host's own failure (``tool_call_log.host_settlement``)."""
    try:
        exc = outcome if isinstance(outcome, BaseException) else outcome.exception()
    except BaseException as failure:
        exc = failure
    if exc is not None and claim_settlement(invocation):
        _publish_settlement(tools, drive_logs, {
            **live, "ts": utc_now_iso(), "type": CALL_SETTLED, "is_error": True, **host_settlement(exc),
            "elapsed_ms": elapsed_ms(invocation),
            "result_preview": f"{type(exc).__name__}: {mask_for_log(str(exc))[:500]}",
            **({"invocation_not_started": True} if getattr(exc, "invocation_not_started", None) is True
               and ('_script_refusal' in invocation or getattr(getattr(tools, "_ctx", None), "_live_tool_step", None)) else {}),
            **start_log_field(invocation),
        })


def _settling_tool_worker(function, tools, drive_logs, live, invocation, *args):
    """All producer effects, including exceptional settlement, precede Future completion."""
    try:
        from ouroboros.tool_call_log import invocation_scope
        with invocation_scope(invocation):
            return function(*args)
    except BaseException as exc:
        _settle_host_error(tools, drive_logs, live, invocation, exc)
        raise


def _attach_late_tool_settlement(
    tools: ToolRegistry,
    future: Any,
    *,
    task_id: str,
    tool_call_id: str,
    correlation: Dict[str, Any],
    on_settled: Optional[Callable[[], None]] = None,
) -> None:
    """Close the cognitive lease when a timed-out worker finally settles."""
    tool_ctx = getattr(tools, "_ctx", None)
    event_queue = getattr(tool_ctx, "event_queue", None)
    # Claim the quiescence row BEFORE attaching: a budget pause may not release
    # the native worker while this callback is still producing effects, and
    # ``future.done()`` is not callback-complete (#1196).
    release_quiescence = budget_pause.hold_tool_settlement(tool_ctx, str(correlation.get("invocation_id") or tool_call_id))

    def _settled(_future: Any) -> None:
        try:
            if on_settled is not None:
                try:
                    on_settled()
                except Exception:
                    log.debug("Late tool cleanup failed", exc_info=True)
            emit_cognitive_operation_event(
                event_queue,
                task_id=task_id,
                operation_id=str(correlation.get("invocation_id") or tool_call_id),
                phase="finished",
                kind="tool",
                task_attempt=correlation.get("task_attempt"),
                execution_id=str(correlation.get("execution_id") or ""),
                round_id=str(correlation.get("round_id") or ""),
                tool=str(correlation.get("tool") or ""),
            )
        finally:
            release_quiescence()

    try:
        future.add_done_callback(_settled)
    except Exception:
        log.debug("Failed to attach late tool settlement callback", exc_info=True)
        release_quiescence()


def _tool_correlation(tools: ToolRegistry) -> Dict[str, Any]:
    ctx = getattr(tools, "_ctx", None)
    meta = getattr(ctx, "_current_llm_call_meta", {}) if ctx is not None else {}
    return dict(meta) if isinstance(meta, dict) else {}


def _tool_task_metadata(tools: ToolRegistry) -> Dict[str, Any]:
    ctx = getattr(tools, "_ctx", None)
    meta = getattr(ctx, "task_metadata", {}) if ctx is not None else {}
    data = dict(meta) if isinstance(meta, dict) else {}
    for key in ("parent_task_id", "root_task_id", "delegation_role"):
        if data.get(key):
            continue
        value = getattr(ctx, key, "") if ctx is not None else ""
        if value:
            data[key] = value
    if ctx is not None and getattr(ctx, "task_depth", None) is not None:
        data.setdefault("task_depth", getattr(ctx, "task_depth"))
    if ctx is not None and getattr(ctx, "budget_drive_root", ""):
        data.setdefault("budget_drive_root", getattr(ctx, "budget_drive_root"))
    return data


def _append_tool_log(tools: Any, drive_logs: pathlib.Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Append one call row (task log + canonical copy); the per-target outcome is returned."""
    return append_call_row(_tool_task_metadata(tools) if tools is not None else {}, drive_logs, payload)


def _with_correlation(payload: Dict[str, Any], correlation: Dict[str, Any], *, tool_call_id: str = "") -> Dict[str, Any]:
    out = dict(payload)
    for key in ("execution_id", "round_id", "llm_call_id"):
        if correlation.get(key):
            out[key] = correlation.get(key)
    if tool_call_id:
        out["tool_call_id"] = tool_call_id
    return out


# The tools whose handler bounds its own child through ``shell_process``'s one per-command
# resolution; the outer wait follows that resolution (``_get_tool_timeout``).
_PER_CALL_TIMEOUT_TOOLS = COMMAND_TIMEOUT_TOOLS
# TYPED process facts (exit_code, POSIX signal name, duration_ms, timed_out,
# killed_by_host, pre_exec_failure — plus resolved_runtime when the interpreter
# resolver substituted the executable) reach this loop through the thread-local
# channel in ouroboros.tools.process_facts. The channel is PUBLISHER-scoped, not
# name-scoped: any handler that measures a child of its own call publishes there
# (run_command/run_script, skill_exec, skill_preflight validators,
# verify_and_record checks, out-of-process extension children), so the loop
# clears the slot before every dispatch and merges whatever the call itself
# published. Typed facts take PRECEDENCE over the producer-meta copy from the
# ToolResult; a record with no typed publication carries no process facts at all
# (D02: prose is never harvested into typed fields).
# Structural ordering margin: the outer cap sits this far above the handler's
# resolved child timeout so its own (cleanly-messaged) timeout fires first and an
# ordinary settlement lands inside the wait. Not a wait duration — a race margin.
_PER_CALL_TIMEOUT_OUTER_MARGIN_SEC = NESTED_SETTLEMENT_MARGIN_SEC


def _tc_args(tc: Dict[str, Any]) -> Dict[str, Any]:
    """Best-effort parse of a tool call's JSON arguments (for timeout resolution)."""
    try:
        raw = (tc.get("function") or {}).get("arguments")
        return raw if isinstance(raw, dict) else load_tool_call_arguments(raw)
    except (ValueError, TypeError, AttributeError, RecursionError):
        pass
    return {}


def _get_tool_timeout(
    tools: ToolRegistry, tool_name: str, tool_args: Optional[Dict[str, Any]] = None
) -> Optional[int]:
    """Return max(settings/env timeout, per-tool minimum); ``None`` for a long-lived entry
    with no window (``ToolEntry.timeout_sec=None``), which Tool Timeout never re-caps and only
    the deadline clamp below can narrow.

    A handler that bounds its own child (``shell_process.COMMAND_TIMEOUT_TOOLS``) waits
    at least that child's timeout plus the settlement margin, resolved by the handler's
    own function from the arguments dispatch hands it (its alias folding, on a copy), so
    the child's cleanly reported timeout fires first; a second rule once ran a 1800 s
    check under a 1000 s wait (#1376). Near a task bound the child is narrowed to what is
    left of it less the finalization reserve and a spent bound starts no child, but this
    wait never drops below the registered window, so it can outlast that bound as it
    already could; what settles after the wait ends is a late result (``late_tool_results``).
    """
    settings_val = 0
    try:
        settings_val = int(load_settings().get("OUROBOROS_TOOL_TIMEOUT_SEC") or 0)
    except Exception:
        pass
    if settings_val <= 0:
        env_val = os.environ.get("OUROBOROS_TOOL_TIMEOUT_SEC")
        if env_val:
            try:
                parsed = int(env_val)
                if parsed > 0:
                    settings_val = parsed
            except ValueError:
                pass
    per_tool = tools.get_timeout(tool_name)
    base = max(settings_val, per_tool) if settings_val > 0 and per_tool is not None else per_tool
    if tool_name in {"analyze_screenshot", "vlm_query"}:
        from ouroboros.tools.vision import _vision_tool_timeout

        vision = _vision_tool_timeout(tools._ctx, tool_args or {})
        base = None if vision is None else max(base, vision)
    if tool_name in _PER_CALL_TIMEOUT_TOOLS:
        call_args, entry = dict(tool_args or {}), (getattr(tools, "_entries", None) or {}).get(tool_name)
        if entry is not None:
            _normalize_tool_call_args(entry, call_args)
        inner = command_timeout_for_call(tool_name, call_args, getattr(tools, "_ctx", None))
        return max(base, inner + _PER_CALL_TIMEOUT_OUTER_MARGIN_SEC)
    return _deadline_clamped_timeout(tools, tool_name, base)


# Network/long-wait tools whose OUTER timeout is clamped to the remaining task
# deadline (v6.54.3, 1.4A): one in-flight web_search with a 540s ceiling could
# otherwise swallow the whole remaining budget — finalize_now drains only at
# round boundaries, so the task slid past its deadline mid-tool (TB2.1
# gpt2-codegolf post-mortem). Local media/process tools stay unclamped: the
# per-call/run_command machinery and the deadline milestones own those.
_DEADLINE_CLAMPED_TOOLS = frozenset({
    "web_search", "browse_page", "browser_action", "youtube_transcript",
    "wait_task", "wait_tasks", "await_messages", "plan_task",
    "analyze_screenshot", "vlm_query", "generate_image", "list_image_models", "recover_image",
    "list_video_models", "generate_video", "recover_video",
})


def _deadline_clamped_timeout(tools: ToolRegistry, tool_name: str, base_timeout: Optional[int]) -> Optional[int]:
    """min(tool timeout, remaining − finalization reserve) for network/long tools; a tool
    with no window (``None``) takes the clamped remainder itself, else keeps ``None``. The
    arithmetic is ``deadline_utils.deadline_clamped_timeout_sec`` (one owner): with neither
    bound the behavior is byte-identical, an elapsed one stays unclamped (forced
    finalization owns it), and near the reserve the tool gets 1 s, never a grace-eating floor."""
    if tool_name not in _DEADLINE_CLAMPED_TOOLS:
        return base_timeout
    return deadline_clamped_timeout_sec(getattr(tools, "_ctx", None), base_timeout)


def _deliver_tool_results(
    ctx: Any,
    results: List[Dict[str, Any]],
    messages: List[Dict[str, Any]],
    tool_schemas: Optional[list],
    fit_candidate: Optional[FitCandidate],
    llm_trace: Dict[str, Any],
    pending_messages: Optional[list] = None,
) -> List[Dict[str, Any]]:
    """First-show views for one batch: measured when the caller supplied the
    frame, whole (truthful best effort, no invented cap) when it did not.

    The delivery receipt of a batch that was not delivered whole is recorded
    under ``llm_trace["tool_result_delivery"]`` (status, bounds, partial rows).
    """
    if ctx is None or fit_candidate is None or not results:
        return results
    from ouroboros.artifacts import task_id_for_artifacts
    from ouroboros.tools.view_media import result_media_facts

    def complete_fit(candidate: list, schemas: list) -> Dict[str, Any]:
        # Producer source locators and host notes are part of the delivered
        # candidate, including the zero-body minimum. Never add them after fit.
        shaped = list(candidate)
        for index, row in enumerate(results, len(candidate) - len(results)):
            shaped[index] = {**candidate[index], **result_media_facts(row), "content": with_delivery_note(
                row, with_producer_source(row, candidate[index]["content"]))}
        return fit_candidate([*shaped, *(pending_messages or [])], schemas)

    rows, receipt = project_tool_result_batch(
        results, messages, list(tool_schemas or []),
        drive_root=pathlib.Path(ctx.drive_root), task_id=task_id_for_artifacts(ctx),
        fit_candidate=complete_fit, policy="measured_frame", reader_available=source_reader(ctx),
    )
    if receipt.get("status") != "complete":
        llm_trace.setdefault("tool_result_delivery", []).append({
            key: value for key, value in receipt.items() if key != "fit"
        } | {"round_id": next((r.get("round_id") for r in results if r.get("round_id")), None)})
    return rows


def _typed_execution_failure(tool_ok: bool, tool_result: ToolResult | None) -> bool:
    """Whether the call failed, read from the published code instead of its text."""
    return not tool_ok or (isinstance(tool_result, ToolResult) and tool_result.status != 'ok')


def _extract_result_metadata(
    fn_name: str,
    result: Any,
    is_error: bool,
    tool_result: ToolResult | None = None,
) -> Dict[str, Any]:
    """Compatibility wrapper for text-only callers (old name and signature)."""
    if not isinstance(tool_result, ToolResult):
        tool_result = LegacyTextResultAdapter.from_text(fn_name, str(result or ""))
    # Text-only compatibility callers retain their legacy metadata shape.
    return {key: value for key, value in _typed_result_metadata(fn_name, result, is_error, tool_result).items()
            if key not in {"tool_result_status", "tool_result_code", "tool_result_meta"}}


def _typed_result_metadata(
    fn_name: str,
    result: Any,
    is_error: bool,
    tool_result: ToolResult | None = None,
) -> Dict[str, Any]:
    """Outcome facts for the trace, taken from the typed result.

    The status is the code's ``outcome_bucket``, which IS the trace vocabulary the
    outcome classifier and the web client already read, so the
    cutover replaces the PRODUCER of the field, not its consumers.

    Artifact registration, plan review and process results are the producer's typed
    facts: a tool whose text quotes their words has not done what they say. A skill
    publication is read from the producer's own JSON.
    """
    typed = tool_result if isinstance(tool_result, ToolResult) else None
    facts = typed.meta if typed is not None else {}
    meta: Dict[str, Any] = {"status": "error" if is_error else "ok"}
    if typed is not None:
        # One typed projection supplies both the legacy bucket and the published result facts.
        meta.update(status=TOOL_CODE_SPECS[typed.code].outcome_bucket,
                    tool_result_status=typed.status, tool_result_code=typed.code,
                    tool_result_meta={key: value for key, value in facts.items() if key != TOOL_MEDIA_REFS_KEY})
        if facts.get("artifact_registered") is True:
            meta["artifact_registered"] = True
        for key in ("verification", "image_attachment"):  # keep the criterion verdict (#1585) and the image receipt
            if isinstance(value := facts.get(key), dict):
                meta[key] = dict(value)
    if fn_name == "plan_task" and not is_error:
        # The planning organ's typed facts: which effect the call had and the record's
        # open objections / pending asks after it (never read from the text).
        effect = facts.get("plan_effect")
        counts = {key: facts.get(key) for key in ("plan_revision", "plan_open_objections", "plan_pending_asks")}
        if effect in {"write", "ask", "write+ask", "read"} and all(
            type(value) is int and value >= 0 for value in counts.values()
        ):
            meta["plan_effect"] = effect
            meta.update(counts)
    if facts.get("post_commit_tests") == "failed":
        # A preserved commit whose post-commit tests failed is a SUCCESS that
        # still holds a failure the trace keeps as a typed fact. The producer
        # states it; nothing here reads the result body for the word.
        meta["post_commit_tests"] = "failed"
    if fn_name in _PROCESS_RESULT_TOOLS:
        exit_code = facts.get("exit_code")
        if isinstance(exit_code, int) and not isinstance(exit_code, bool):
            meta["exit_code"] = exit_code
        signal_name = facts.get("signal")
        if isinstance(signal_name, str) and signal_name:
            meta["signal"] = signal_name
    if meta["status"] == "ok" and facts.get("shell_regex_auto_corrected") is True:
        # The autocorrection is a producer FACT carried in meta, not a text prefix.
        # A shell producer that also has a more specific code (no-match, exit error,
        # undeclared outputs) keeps that code; only an otherwise-plain success is
        # relabelled, which is what the retired text scan did for every shape.
        meta["status"] = "ok_autocorrected"
    if fn_name == "submit_skill_to_hub":
        from ouroboros.skill_publish_result import extract_skill_publish_result_metadata

        own = getattr(tool_result, "producer_text", None)  # the producer's own JSON, before any host note
        meta.update(extract_skill_publish_result_metadata(result if own is None else own))
    return meta


def _process_fact_fields(result_meta: Dict[str, Any]) -> Dict[str, Any]:
    """The typed process facts this call published, for the record consumers.

    One projection for the UI live-log card, the tools.jsonl row and the trace
    manifest, so every surface names the same members from the same merge —
    a member absent from ``result_meta`` stays absent here rather than being
    rendered as a null fact.
    """
    from ouroboros.tools.process_facts import PROCESS_FACT_KEYS

    return {key: result_meta[key] for key in PROCESS_FACT_KEYS if key in result_meta}


def _execute_browser_tool_bound(
    tools: ToolRegistry,
    tc: Dict[str, Any],
    drive_logs: pathlib.Path,
    task_id: str,
    generation: Any,
    invocation: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """The stateful (browser) submit wrapper: the call is BOUND to the browser
    generation the main thread saw at submit time. A call that only STARTS
    after its generation was retired (its own timeout fired before the worker
    reached the tool body) must not touch the replacement — its result goes to
    the settlement void anyway, so it refuses instead of executing."""
    tool_ctx = getattr(tools, "_ctx", None)
    current = getattr(tool_ctx, "browser_state", None) if tool_ctx is not None else None
    if generation is not None and current is not None and current is not generation:
        fn_name = str(tc.get("function", {}).get("name") or "")
        result = ("⚠️ BROWSER_SESSION_RETIRED: this call timed out before it "
                  "started and its browser generation was retired; nothing ran.")
        claim_settlement(invocation)
        _publish_settlement(tools, drive_logs, {  # the started call's settlement: a host refusal
            "ts": utc_now_iso(), "type": CALL_SETTLED, "tool": fn_name, "task_id": task_id,
            "result_preview": result, "is_error": True, "status": "refused",
            "elapsed_ms": elapsed_ms(invocation), **invocation_fields(invocation), **start_log_field(invocation)})
        return {"tool_call_id": tc.get("id"), "fn_name": fn_name, "result": result,
                "is_error": True, "args_for_log": {}, "is_code_tool": False}
    if tool_ctx is not None and generation is not None:
        from ouroboros.tools.browser import browser_call_scope

        # Bind before safety checks, in this invocation's context: after a
        # timeout the replacement worker may already be running another call.
        with browser_call_scope(tool_ctx, generation):
            return _execute_single_tool(tools, tc, drive_logs, task_id, invocation)
    return _execute_single_tool(tools, tc, drive_logs, task_id, invocation)


def _execute_single_tool(
    tools: ToolRegistry,
    tc: Dict[str, Any],
    drive_logs: pathlib.Path,
    task_id: str = "",
    invocation: Optional[Dict[str, Any]] = None,
    *, host_refusal: Optional[ToolResult] = None,
) -> Dict[str, Any]:
    """
    Execute a single tool call and return all needed info.

    Returns dict with: tool_call_id, fn_name, result, is_error, args_for_log, is_code_tool.
    Its ``tool_call`` row is the settlement of ``invocation`` (the wrapper's frozen
    identity; a direct caller gets a fresh one), whatever the caller's wait did.
    """
    requested_fn_name = str(tc["raw_tool"] if tc.get("raw_tool") is not None else tc["function"]["name"] or "")  # as sent
    fn_name = str(tc["function"]["name"] or "").strip()
    tool_call_id = tc["id"]
    is_code_tool = fn_name in tools.CODE_TOOLS
    invocation = invocation or new_invocation(
        tool_call_id, _tool_correlation(tools), getattr(getattr(tools, "_ctx", None), "task_attempt", None))
    # The FROZEN correlation: a body that starts after an executor wait never adopts a later round's ids.
    correlation = {key: invocation[key] for key in ("execution_id", "round_id", "llm_call_id") if key in invocation}
    # The invocation id and attempt make this call's own manifest (one address per invocation)
    # bindable to its wait-end record when it settles after a timeout (``late_tool_results``).
    trace_identity = {"tool": fn_name, "tool_call_id": tool_call_id, **({"via": tc["via"]} if tc.get("via") else {}),
                      "parent_call_id": correlation.get("llm_call_id"),
                      "execution_id": correlation.get("execution_id"), "round_id": correlation.get("round_id"),
                      **{key: invocation[key] for key in ("invocation_id", "task_attempt", "parent_invocation_id") if key in invocation}}
    settlement = {"type": CALL_SETTLED, "tool": fn_name, "task_id": task_id, **invocation_fields(invocation),
                  **start_log_field(invocation), **({"via": tc["via"]} if tc.get("via") else {})}
    from ouroboros.owner_citation import OWNER_EVIDENCE, evidence_refusal
    from ouroboros.tools.tool_discovery import with_gateway_schema
    try:
        args = load_tool_call_arguments(tc["function"].get("arguments"))
    except (TypeError, ValueError, RecursionError) as e:
        tool_result = with_gateway_schema(tools, fn_name, ToolResult(
            status="error", code="TOOL_ARG_ERROR",
            text=f"⚠️ TOOL_ARG_ERROR: Could not parse arguments for {miss_label(fn_name)}: {e}"
            + miss_form(fn_name, "\n")), via=tc.get("via"), argument_error=e)
        result = tool_result.text
        result_meta = _typed_result_metadata(fn_name, result, True, tool_result)
        trace_ref = {}
        try:
            trace_ref = persist_call(
                pathlib.Path(drive_logs).parent,
                task_id=task_id,
                call_id=new_call_id("tool_arg_error"),
                call_type="tool_call",
                payload={
                    **trace_identity, **({"raw_tool": requested_fn_name} if requested_fn_name != fn_name else {}),
                    "raw_arguments": tc.get("function", {}).get("arguments"),
                    "result": result,
                    "result_meta": result_meta,
                },
                manifest={
                    **trace_identity,
                    "status": "arg_error",
                    "tool_code": tool_result.code,
                    "error_preview": truncate_for_log(sanitize_tool_result_for_log(result), 600),
                },
            )
        except Exception:
            log.debug("Failed to persist tool arg-error observability payload", exc_info=True)
        claim_settlement(invocation)
        _publish_settlement(tools, drive_logs, _with_correlation({
            "ts": utc_now_iso(), **settlement, "args": {}, "result_preview": result, "is_error": True,
            "status": result_meta.get("status"), "tool_result_code": tool_result.code, "elapsed_ms": elapsed_ms(invocation),
            "result_ref": trace_ref.get("manifest_ref") if trace_ref else None,
        }, correlation, tool_call_id=tool_call_id))
        return {
            "tool_call_id": tool_call_id,
            "fn_name": fn_name,
            "result": result,
            "is_error": True,
            "tool_args": {},
            "args_for_log": {},
            "is_code_tool": is_code_tool,
            "trace_ref": trace_ref, "round_id": correlation.get("round_id"),
            "result_meta": result_meta,
            "tool_result": tool_result,
        }

    args_for_log = sanitize_tool_args_for_log(fn_name, args)

    # Drop any stale thread-local facts before dispatch so a path that runs no process of its own
    # cannot inherit a previous call's measurements.
    from ouroboros.tools.process_facts import consume_last_process_facts
    consume_last_process_facts()

    tool_ok, ran_with = True, None
    try:
        from ouroboros.delegate_output import staged_read_delivery_scope

        with staged_read_delivery_scope(), (script_dispatch_scope(tools, drive_logs, task_id, invocation,
                _get_tool_timeout, _execute_with_timeout) if fn_name == "run_script" else contextlib.nullcontext()):
            if check := invocation.get('_script_refusal'):
                host_refusal = host_refusal or check()
            host_refusal = host_refusal or evidence_refusal(getattr(tools, "_ctx", None), tc.get(OWNER_EVIDENCE))
            tool_result = host_refusal if host_refusal is not None else tools.execute_result(
                fn_name, args, **({"check_types": True} if invocation.get("_check_types") else {}))
        if host_refusal is None and (tc.get("via") or tool_result.status == "error"):
            tool_result = with_gateway_schema(tools, fn_name, tool_result, via=tc.get("via"), args=args)
        from ouroboros.place_words import with_destination_facts  # another place's words, for the next model request
        from ouroboros.tools.extension_dispatch import dispatched_descriptor  # read with the publication it ran
        tool_ctx = getattr(tools, "_ctx", None)
        ran_with = dispatched_descriptor(tool_ctx, fn_name)
        tool_result = tool_result if host_refusal else with_destination_facts(
            tool_ctx, fn_name, args, tool_result, ext_tool=ran_with, shown=str(tc.get(OWNER_EVIDENCE) or ""))
        result = tool_result.text
    except (UsageAccountingError, ModelWaitInterrupted):
        raise
    except Exception as e:
        tool_ok = False
        safe_error = sanitize_tool_result_for_log(f"{type(e).__name__}: {e}")
        result = f"⚠️ TOOL_ERROR ({call_label(fn_name)}): {safe_error}"
        tool_result = ToolResult(status="error", code="EXECUTOR_ERROR", text=result)
        append_jsonl(drive_logs / "events.jsonl", _with_correlation({
            "ts": utc_now_iso(), "type": "tool_error", "task_id": task_id,
            "tool": fn_name, "args": args_for_log, "error": mask_for_log(f"{type(e).__name__}: {e}"),
        }, correlation, tool_call_id=tool_call_id))
    tool_result, script, nested, control = script_snapshot(invocation, tool_result)
    result = tool_result.text
    # Read the typed outcome, never the program's stdout (ABI-6(b)).
    is_error = control is not None or _typed_execution_failure(tool_ok, tool_result)
    result_meta = _typed_result_metadata(fn_name, result, is_error, tool_result)
    interruption = host_settlement(control) if control is not None else {}
    result_meta.update(interruption, **script)  # A caught socket error can leave exit 0 alongside an interrupted call.
    from ouroboros.tool_effects import RETAINED_DECLARATION, retained_declaration
    if (kept := retained_declaration(ran_with)) is not None:  # readers after the call judge what it ran with
        result_meta[RETAINED_DECLARATION] = kept
    # A process publication owns the entire family, including absent members (no signal means no signal kill).
    # Without one the ToolResult facts stand.
    from ouroboros.tools.process_facts import PROCESS_FACT_KEYS

    process_facts = consume_last_process_facts()
    if process_facts:
        for stale_key in PROCESS_FACT_KEYS:
            result_meta.pop(stale_key, None)
        result_meta.update(process_facts)

    trace_ref = {}
    try:
        trace_ref = persist_call(
            pathlib.Path(drive_logs).parent,
            task_id=task_id,
            call_id=record_call_id("tool_call", str(invocation.get("invocation_id") or "")),
            call_type="tool_call",
            payload={
                **trace_identity, **({"raw_tool": requested_fn_name} if requested_fn_name != fn_name else {}),
                "args": args,
                "result": result,
                **({"producer_result": tool_result.producer_text,
                    "host_annotations": list(tool_result.host_annotations)}
                   if tool_result.producer_text is not None else {}),
                "tool_ok": tool_ok,
                "semantic_ok": not is_error,
                "result_meta": result_meta,
            },
            manifest={
                **trace_identity,
                "status": str(result_meta.get("status") or ("ok" if tool_ok else "exception")),
                "semantic_ok": not is_error,
                "tool_code": tool_result.code,
                **({"error_preview": truncate_for_log(sanitize_tool_result_for_log(result), 600)} if is_error else {}),
            },
        )
    except Exception:
        log.debug("Failed to persist tool observability payload", exc_info=True)

    claim_settlement(invocation)  # the real result always writes; it only stops a later host fallback
    settled_row = _with_correlation({
        "ts": utc_now_iso(), **settlement, "elapsed_ms": elapsed_ms(invocation),
        "args": args_for_log,
        "result_preview": _result_preview(result, is_error, 2000),
        "is_error": is_error,
        # `status` is the code's coarse outcome bucket; the exact published code rides beside
        # it, so the row answers "how did this call end" without opening the trace.
        "status": result_meta.get("status"), "tool_result_code": tool_result.code,
        # The typed process facts of THIS call ride the direct tools.jsonl row
        # too: the row is the surface an operator greps, and a killed or
        # never-started child must be readable there without the trace.
        **_process_fact_fields(result_meta),
        # Typed producer meta rides the DIRECT record too (bounded by the
        # ToolResult contract: <=32 keys, <=8KB, JSON-safe) so durable
        # provenance facts — the ABI-9 extension_generation digest included —
        # survive even when persist_call fails.
        "tool_result_meta": result_meta.get("tool_result_meta") or {}, **interruption, **script,
        "result_ref": trace_ref.get("manifest_ref") if trace_ref else None,
    }, correlation, tool_call_id=tool_call_id)
    invocation["settlement_log"] = _publish_settlement(tools, drive_logs, settled_row)
    if nested:
        trace_ref = {**(trace_ref or {}), **nested}
    if control is not None:
        invocation['script_interrupted'] = (tool_result.host_annotations[-1], result_meta, args_for_log, trace_ref)
        raise control

    return {
        "tool_call_id": tool_call_id,
        "fn_name": fn_name,
        "result": result,
        "is_error": is_error,
        "tool_args": args if isinstance(args, dict) else {},
        "args_for_log": args_for_log,
        "is_code_tool": is_code_tool,
        "trace_ref": trace_ref, "round_id": correlation.get("round_id"),
        "result_meta": result_meta,
        "tool_result": tool_result,
    }


class StatefulToolExecutor:
    """One sticky worker that serializes a task's browser calls in their caller context."""
    def __init__(self):
        self._executor: Optional[ThreadPoolExecutor] = None

    def submit(self, fn, *args, **kwargs):
        """Submit work to the sticky thread."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stateful_tool")
        context = contextvars.copy_context()
        return self._executor.submit(context.run, fn, *args, **kwargs)

    def reset(self):
        """Reset the sticky thread after timeout/error."""
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None

    def retire(self):
        """Detach from the sticky thread WITHOUT cancelling queued work.

        The timeout path queues the browser-generation cleanup BEHIND the
        hung call on this same thread; reset()'s cancel_futures would cancel
        exactly that cleanup and leak the browser."""
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=False)
            self._executor = None

    def shutdown(self, wait=True, cancel_futures=False):
        """Shutdown the sticky executor."""
        if self._executor is not None:
            self._executor.shutdown(wait=wait, cancel_futures=cancel_futures)
            self._executor = None


def tool_timeout_text(fn_name: str, timeout_sec: float, reset_msg: str = "") -> str:
    """The ONE sentence a model reads when its own tool call was abandoned.

    Shared with the native reviewer episode, whose inspection calls run under
    this same timeout policy: two spellings of "your tool did not come back"
    would be two contracts for one host fact.
    """
    return (  # values pasted into a name are not repeated (``call_label``)
        f"⚠️ TOOL_TIMEOUT ({call_label(fn_name)}): no answer within {timeout_sec}s, so control is returned to you. "
        f"{reset_msg}The call's outcome is unknown: an effect may already have happened, or may happen later. "
        "Before repeating a call that changes something, check what the original did (a plain read needs no check).")


@contextlib.contextmanager
def abandoned_on_timeout(timeout_sec: Optional[float], *, bounded: bool = True) -> Iterator[Callable[..., Any]]:
    """Own the private worker of ONE call so a timed-out call can be ABANDONED.

    The late-settlement half of tool execution, without its task-log rows, so
    the native reviewer episode bounds its inspection calls on the same
    mechanics the loop uses: the worker inherits the caller's execution
    deadline through a copied context (its inner waits share the bound), the
    caller waits with ``future_result`` (a quota pause does not spend the
    budget), and the executor is retired WITHOUT joining: the caller walks away.
    The reviewer episode never reads the worker's later value; the loop records
    it for its next authorized turn (``late_tool_results``). ``bounded=False``
    leaves the context unscoped for a terminal wait that must not be cut at all.
    """
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        with (execution_deadline_scope(monotonic_now() + timeout_sec) if bounded
              else contextlib.nullcontext()):
            context = contextvars.copy_context()
        yield lambda fn, *args: executor.submit(context.run, fn, *args)
    finally:
        executor.shutdown(wait=False, cancel_futures=True)


def _make_timeout_result(
    fn_name: str,
    tool_call_id: str,
    is_code_tool: bool,
    tc: Dict[str, Any],
    drive_logs: pathlib.Path,
    timeout_sec: int,
    task_id: str = "",
    reset_msg: str = "",
    correlation: Optional[Dict[str, Any]] = None,
    *,
    tools: Any = None,
    invocation: Optional[Dict[str, Any]] = None,
    live: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Create and log a timeout result: the caller's wait ENDED (#1316). The worker
    may still settle; its ``tool_call`` row is a separate fact in either order.
    ``live`` (the call's stamped live frame) also receives the same row live."""
    position = worker_position(invocation)  # P1: where the abandoned worker stands
    wait_text = tool_timeout_text(fn_name, timeout_sec, reset_msg) + worker_phrase(position)
    args_for_log, hint = {}, ""
    raw_args: Dict[str, Any] = {}
    try:
        raw_args = load_tool_call_arguments(tc["function"].get("arguments"))
        hint = late_hint(getattr(tools, "_ctx", None), invocation)  # only for arguments dispatch can parse too
        args_for_log = sanitize_tool_args_for_log(fn_name, raw_args)
    except Exception:
        pass
    tool_result = ToolResult(
        status="timeout",
        code="TOOL_TIMEOUT",
        text=wait_text + hint,
        meta={"timeout_sec": timeout_sec},
    )
    tool_result, script, nested, _ = script_snapshot(invocation, tool_result, waiting=True)
    result_meta = {**_typed_result_metadata(fn_name, tool_result.text, True, tool_result), **script}
    trace_ref = {}
    corr = dict(correlation or {})
    shared = {  # what both saved records say about the call
        "execution_id": corr.get("execution_id"),
        "round_id": corr.get("round_id"),
        "parent_call_id": corr.get("llm_call_id"),
        "tool_call_id": tool_call_id,
        "tool": fn_name,
        "timeout_sec": timeout_sec,
        **{key: invocation[key] for key in ("invocation_id", "task_attempt", "parent_invocation_id") if invocation and key in invocation},
    }
    sent = str(tc["raw_tool"] if tc.get("raw_tool") is not None else (tc.get("function") or {}).get("name", fn_name) or "")
    try:
        trace_ref = persist_call(
            pathlib.Path(drive_logs).parent,
            task_id=task_id,
            call_id=record_call_id("tool_timeout", str(shared.get("invocation_id") or "")),
            call_type="tool_timeout",
            payload={
                **shared, **({"raw_tool": sent} if sent != fn_name else {}),
                "args": raw_args,
                "args_redacted_preview": args_for_log,
                "result": tool_result.text,
                "result_meta": result_meta,
                **position,
            },
            manifest={
                **shared,
                "status": "timeout",
                "tool_code": tool_result.code,
                "error_preview": truncate_for_log(sanitize_tool_result_for_log(tool_result.text), 600),
            },
        )
    except Exception:
        log.debug("Failed to persist tool timeout observability payload", exc_info=True)

    result_ref = trace_ref.get("manifest_ref") if trace_ref else None
    if hint and not result_ref:  # no saved wait-end record, so no later result can be paired: name no address
        tool_result = replace(tool_result, text=tool_result.text.replace(wait_text + hint, wait_text, 1),
                              producer_text=wait_text if script else None)
    append_jsonl(drive_logs / "events.jsonl", _with_correlation({
        "ts": utc_now_iso(), "type": "tool_timeout",
        "task_id": task_id,
        "tool": fn_name, "args": args_for_log,
        "timeout_sec": timeout_sec,
        "result_ref": result_ref,
        # The UI keys a call's rows by invocation (#1316); this events twin joins that row.
        **({"invocation_id": invocation["invocation_id"]} if invocation and invocation.get("invocation_id") else {}),
    }, corr, tool_call_id=tool_call_id))
    row = _with_correlation({
        **(live or {}), "ts": utc_now_iso(), "type": CALL_WAIT_ENDED, "tool": fn_name, "task_id": task_id,
        "args": args_for_log, "timeout_sec": timeout_sec, "waited_ms": elapsed_ms(invocation),
        "result_preview": tool_result.text, "result_ref": result_ref, **invocation_fields(invocation),
        **start_log_field(invocation), **script, **{k: v for k, v in position.items() if k != "worker_stack"},
    }, corr, tool_call_id=tool_call_id)
    wait_log = _append_tool_log(tools, drive_logs, dict(row))
    if invocation is not None:
        invocation['wait_log'] = wait_log
    if live is not None:  # the live frame also names a failed append of this very row
        _emit_live_log(tools, {**row, **({"wait_log": wait_log} if append_failed(wait_log) else {})})

    return {
        "tool_call_id": tool_call_id,
        "fn_name": fn_name,
        "result": tool_result.text,
        "is_error": True,
        "args_for_log": args_for_log,
        "is_code_tool": is_code_tool,
        "trace_ref": {**(trace_ref or {}), **nested} if nested else trace_ref, "round_id": corr.get("round_id"),
        **invocation_fields(invocation),
        "wait_ended": True,  # independent of saving the manifest; a handler timeout sets no such flag
        "result_meta": result_meta,
        "tool_result": tool_result,
    }


def _emit_finished(tools: ToolRegistry, live: Dict[str, Any], result: Dict[str, Any],
                   started_at: float, **extra: Any) -> Dict[str, Any]:
    """The live ``tool_call_finished`` frame of one call (every branch shares it)."""
    result.update(invocation_fields(live))
    result_meta = result.get("result_meta") or {}
    published = result_meta.get("tool_result_meta") or {}  # a call the host refused a further step reads so live too
    _emit_live_log(tools, {
        **{key: value for key, value in live.items() if key not in {"ts", "timeout_sec", "terminal_wait"}},
        "type": "tool_call_finished",
        "args": result.get("args_for_log", live.get("args")),
        "duration_sec": round(time.perf_counter() - started_at, 3),
        "is_error": bool(result.get("is_error")),
        "status": result_meta.get("status"),
        **_process_fact_fields(result_meta),
        **({"verification": result_meta["verification"]} if "verification" in result_meta else {}),
        **({"tool_result_meta": {key: published[key] for key in ("refused_step", "control_reason") if key in published}}
           if published.get("refused_step") is True else {}),
        "result_preview": _result_preview(result.get("result", ""), bool(result.get("is_error")), 500),
        **extra,
    })
    return result


def _execute_with_timeout(
    tools: ToolRegistry,
    tc: Dict[str, Any],
    drive_logs: pathlib.Path,
    timeout_sec: Optional[int],
    task_id: str = "",
    stateful_executor: Optional[StatefulToolExecutor] = None,
    slot: Optional[Dict[str, Any]] = None,  # receives the invocation once issued, for a batch settling a raise
    *, script_call=None,  # host only, never from the provider's tool-call envelope
) -> Dict[str, Any]:
    """Execute one tool call with timeout handling (``None``: a long-lived handler that
    observes the owner's controls itself, waited for without a host timeout).

    The call's identity is frozen and its durable ``tool_call_started`` row written
    BEFORE submission (#1316): that row means host processing began, not that the
    handler ran. A failed append is disclosed on the later rows, never a veto."""
    tc = copy.deepcopy(tc)  # caller mutation during executor delay cannot change the dispatched request
    fn_name = str(tc["function"]["name"] or "").strip()
    tool_call_id = tc["id"]
    is_code_tool = fn_name in tools.CODE_TOOLS
    is_reviewed_mutative = fn_name in REVIEWED_MUTATIVE_TOOLS
    # A foreground mutator's timeout is soft: it bounds the worker's inner waits,
    # then the loop joins the handler (only a worker kill ends a hung one).
    terminal_wait = is_reviewed_mutative or fn_name in FOREGROUND_MUTATIVE_TOOLS
    use_stateful = stateful_executor and fn_name in STATEFUL_BROWSER_TOOLS
    started_at = time.perf_counter()
    correlation = script_call[0] if script_call else _tool_correlation(tools)
    tool_ctx = getattr(tools, "_ctx", None)
    attempt = correlation.get('task_attempt') if script_call else getattr(tool_ctx, 'task_attempt', None)
    invocation = new_invocation(tool_call_id, correlation, attempt)
    if script_call is not None:
        parent, refusal = script_call
        invocation.update(parent_invocation_id=parent['invocation_id'], _check_types=True, _script_refusal=refusal)
    if slot is not None:
        slot["invocation"] = invocation
    issued = getattr(tool_ctx, "_issued_views", None) or {}
    view = issued[tool_call_id] if tool_call_id in issued else getattr(tool_ctx, "_last_context_observation", None)
    invocation["chronicle_lead_rule"] = (view or {}).get("chronicle_lead_rule")
    try:
        arguments = load_tool_call_arguments(tc.get("function", {}).get("arguments"))
    except (ValueError, TypeError, RecursionError):
        arguments = {"raw_arguments": tc.get("function", {}).get("arguments")}
    persist_dispatch_source(_tool_task_metadata(tools), drive_logs, task_id, invocation, fn_name, arguments)
    args_for_log = sanitize_tool_args_for_log(fn_name, _tc_args(tc))
    # Host-stamped control calls are receipts, not substantive work.
    action = routing_action_for_tool(fn_name)
    receipt = {"routing_action": action} if action else {}
    if completion_control_call(fn_name):
        receipt["completion_control"] = True
    # Durable/live start share identity for replay deduplication.
    live = _with_correlation({
        "ts": utc_now_iso(), "type": CALL_STARTED, "task_id": task_id, "tool": fn_name,
        **({"via": tc["via"]} if tc.get("via") else {}), "timeout_sec": None if is_reviewed_mutative else timeout_sec,
        "terminal_wait": terminal_wait, "args": args_for_log,
        **receipt, **invocation_fields(invocation),
    }, correlation, tool_call_id=tool_call_id)
    invocation["start_log"] = _append_tool_log(tools, drive_logs, dict(live))
    live.update(start_log_field(invocation))  # the live frames (and the wait-end row built on them) disclose it
    _emit_live_log(tools, live)
    try:
        with contextlib.ExitStack() as scope:
            function, arguments = _execute_single_tool, (tools, tc, drive_logs, task_id, invocation)
            if use_stateful:
                from ouroboros.owner_pause import submit_tool
                # Capture the generation in the submitting thread. A timed-out
                # queued call must never enter its successor's browser state.
                generation = getattr(tool_ctx, "browser_state", None)
                function, arguments = _execute_browser_tool_bound, (tools, tc, drive_logs, task_id, generation, invocation)
                def submit(fn, *values):
                    # The invocation has captured its caller context before this
                    # per-tool envelope is added to the sticky worker's copy.
                    with execution_deadline_scope(monotonic_now() + timeout_sec):
                        return submit_tool(tool_ctx, fn_name, stateful_executor.submit, fn, *values)
            else:
                submit = scope.enter_context(abandoned_on_timeout(
                    timeout_sec, bounded=not is_reviewed_mutative and timeout_sec is not None))
            from ouroboros.owner_pause import OwnerPauseRefused
            from ouroboros.store import StoreError
            try:
                future, release_tool_custody = submit_tool_future(
                    tool_ctx, invocation["invocation_id"], fn_name, submit, _settling_tool_worker,
                    function, tools, drive_logs, live, invocation, *arguments)
            except (OwnerPauseRefused, StoreError) as exc:
                if not use_stateful:
                    raise
                from ouroboros.tools.tool_result import launch_refusal_result
                result = _execute_single_tool(tools, tc, drive_logs, task_id, invocation,
                                              host_refusal=launch_refusal_result(exc, not_started=True))
                return _emit_finished(tools, live, result, started_at)
            # Registration pins the caller through the wait and any late-hold
            # claim. The exact submitted future also identifies no-entry cancellation.
            invocation["_worker_future"] = future
            try:
                result = future.result() if is_reviewed_mutative else future_result(future, timeout_sec)
                return _emit_finished(tools, live, result, started_at)
            except (TimeoutError, concurrent.futures.TimeoutError):
                if fn_name in FOREGROUND_MUTATIVE_TOOLS:
                    # Publication-like mutation must not end with an ambiguous timeout.
                    _emit_live_log(tools, {
                        **live, "ts": utc_now_iso(), "type": "tool_call_late", "soft_timeout_sec": timeout_sec,
                        "message": (f"Foreground mutative tool '{fn_name}' exceeded {timeout_sec}s — still "
                                    "waiting for result (terminal wait: no background edits)"),
                    })
                    # Foreground mutators own effects that cannot safely be
                    # abandoned in a background thread.
                    return _emit_finished(tools, live, future.result(), started_at, late=True, terminal_wait=True)
                target, cleanup = (_retire_stateful_tool(stateful_executor, tool_ctx, future)
                                   if use_stateful else (future, None))
                def settled():
                    _settle_host_error(tools, drive_logs, live, invocation, future)
                    if cleanup is not None:
                        cleanup()
                _attach_late_tool_settlement(
                    tools, target, task_id=task_id, tool_call_id=tool_call_id,
                    correlation={**correlation, **invocation_fields(invocation), "tool": fn_name}, on_settled=settled)
                if use_stateful:
                    # Retire, do not cancel: the queued cleanup still belongs to this worker.
                    stateful_executor.retire()
                return _make_timeout_result(
                    fn_name, tool_call_id, is_code_tool, tc, drive_logs, timeout_sec, task_id,
                    "Browser state has been reset. " if use_stateful else "", correlation=correlation,
                    tools=tools, invocation=invocation,
                    live={**live, "duration_sec": round(time.perf_counter() - started_at, 3)})
            finally:
                release_tool_custody()
    except (TimeoutError, concurrent.futures.TimeoutError):
        raise
    except BaseException as exc:
        # Submission/no-entry cancellation has no producer to settle it. A live
        # worker retains its result even when wait-end/release bookkeeping fails;
        # a failure after real settlement cannot write a second settlement.
        worker = invocation.get("_worker_future")
        if worker is None or worker.cancelled():
            _settle_host_error(tools, drive_logs, live, invocation, exc if worker is None else worker)
        raise


def _retire_stateful_tool(stateful_executor, tool_ctx, future):
    """Queue browser cleanup on its owning worker; return its physical settlement target."""
    settlement_target = future
    on_settled: Optional[Callable[[], None]] = None
    if tool_ctx is not None:  # stateful branch: use_stateful is already true here
        from ouroboros.tools.browser import (
            _detach_browser,
            cleanup_browser_handles,
        )

        # SETTLEMENT ORDER (#409): this path only DETACHES (retires)
        # the generation — it never closes here, so a timeout never
        # preempts the call. The close is QUEUED on the retiring
        # executor behind the hung call and runs once that call
        # settles (at once in the already-settled race); it closes on
        # the generation's own event loop, from whichever thread runs
        # it. The task's end closes what a call never settled.
        retired_generation, _fresh = _detach_browser(tool_ctx)
        try:
            settlement_target = stateful_executor.submit(
                cleanup_browser_handles, retired_generation,
            )
        except Exception:
            # Degenerate fallback (executor already dead): settle on
            # the tool future and close best-effort in its callback.
            log.debug("cleanup submit failed; falling back to done-callback",
                      exc_info=True)
            settlement_target = future
            on_settled = lambda: cleanup_browser_handles(retired_generation)  # noqa: E731
    return settlement_target, on_settled


def _call_name(tc: Any) -> str:  # tolerant: a malformed call is named "", so it is never inert and runs alone
    fn = tc.get("function") if isinstance(tc, dict) else None
    return str(fn.get("name") or "").strip() if isinstance(fn, dict) else ""


def handle_tool_calls(
    tool_calls: List[Dict[str, Any]],
    tools: ToolRegistry,
    drive_logs: pathlib.Path,
    task_id: str,
    stateful_executor: StatefulToolExecutor,
    messages: List[Dict[str, Any]],
    llm_trace: Dict[str, Any],
    emit_progress: Callable[[str], None],
    *,
    fit_candidate: Optional[FitCandidate] = None,
    tool_schemas: Optional[list] = None,
    project_results: Optional[Callable] = None,
    ended_by: Optional[BaseException] = None,
) -> int:
    """Execute tool calls, append results, and return error count.

    ``fit_candidate(messages, schemas)`` is the round's Main measurement (the
    existing ``_measure_main_context_view`` fields) and ``tool_schemas`` the
    schemas the next send carries: together they let the result batch be
    delivered under the measured frame. Without them results are delivered
    whole, best effort, without inventing a cap. A pre-batch ``ended_by`` closes all calls NOT STARTED, then propagates.
    """
    initial_count = len(llm_trace.get("tool_calls") or [])
    results, control = (execute_tool_batch(tool_calls, tools, drive_logs, task_id, stateful_executor, llm_trace)
                        if ended_by is None else  # nothing was entered: each call's own settlement
                        ([_left_by_control(tools, tc, ended_by, started=False, skipped=True) for tc in tool_calls], ended_by))
    # A Stop, a passed deadline and any other failure leave here, before the results. A pause, a spent limit, a request to
    # finish (its last answer reads the batch) and a refusal before its call's effect leave below, after them.
    control = typed_model_control(control) if ended_by is None else control
    finish = ended_by is None and isinstance(control, ModelWaitInterrupted) and control.control_reason == "finalize_requested"
    if (ended_by is None and control is not None and not finish and not pause_control_kind(control)
            and not isinstance(control, BudgetExceeded)
            and (isinstance(control, ModelWaitInterrupted) or not getattr(control, "effect_not_started", False))):
        raise control
    try:
        errors = process_tool_results(results, messages, llm_trace, emit_progress, tools=tools,
                                      fit_candidate=fit_candidate, tool_schemas=tool_schemas, project_results=project_results)
        from ouroboros.loop_nudges import observe_handover_work
        batch = llm_trace.get("tool_calls", [])[initial_count:]
        observe_handover_work(tools._ctx, llm_trace, batch)
        if substantive_tool_calls(batch):
            tools._ctx._skill_finalization_injected = False
    except Exception:
        if control is None:
            raise
        from ouroboros.working_checkpoint import close_unanswered_calls

        log.warning("A batch was not fully recorded; the control that ended it goes on", exc_info=True)
        close_unanswered_calls(messages, "interruption")
    if finish:
        # What a tool itself had sent is for its own row to tell. As after a diagram's repair, its attempts stay named; they
        # are never read as a lost answer of the author, which would forbid the last answer.
        own, capture = getattr(control, "ledger_attempt_ids", None) or (), getattr(control, "physical_attempt_capture", None)
        control = ModelWaitInterrupted("finalize_requested", role=control.model_role)
        control.ledger_attempt_ids = [*own, *([capture.attempt_id] if capture is not None else [])]
    if control is not None:  # Either Pause rail now saves the closed batch in its own continuation.
        raise control
    return errors


def _batch_error_result(tools: ToolRegistry, tc: Dict[str, Any], text: str, *, meta=None) -> Dict[str, Any]:
    """A result only the batch can state about one of its calls, in the shape of any other (``meta``: settled facts)."""
    fn_name = str(tc.get("function", {}).get("name", "unknown") or "").strip()
    tool_result = None if meta else ToolResult(status="error", code="EXECUTOR_ERROR", text=text)
    return {
        "round_id": getattr(tools._ctx, "_current_llm_call_meta", {}).get("round_id"),
        "tool_call_id": tc.get("id", ""),
        "fn_name": fn_name,
        "result": text,
        "is_error": meta.get("is_error", True) if meta else True,
        "tool_args": {},
        "args_for_log": {},
        "is_code_tool": fn_name in tools.CODE_TOOLS,
        "result_meta": meta or _typed_result_metadata(fn_name, text, True, tool_result),
        "tool_result": tool_result,
    }


def _unexpected_batch_error(tools: ToolRegistry, tc: Dict[str, Any], exc: BaseException) -> Dict[str, Any]:
    return _batch_error_result(tools, tc, f"⚠️ TOOL_ERROR: Unexpected error: {sanitize_tool_result_for_log(str(exc))}")


def _left_by_control(tools: ToolRegistry, tc: Dict[str, Any], control: BaseException, *, started: bool,
                     skipped: bool = False) -> Dict[str, Any]:
    """What ending the batch left of one call (``batch_member_text``)."""
    label = call_label(str(tc.get("function", {}).get("name", "unknown") or "").strip())
    facts = batch_member_settlement(control, started=started, skipped=skipped)
    reason = facts.get("control_reason") or getattr(control, "control_reason", "") or type(control).__name__
    return _batch_error_result(tools, tc, batch_member_text(
        label, reason, started=started, before_effect=getattr(control, "effect_not_started", False)), meta=facts)


def execute_tool_batch(tool_calls: List[Dict[str, Any]], tools: ToolRegistry, drive_logs: pathlib.Path, task_id: str,
                       stateful_executor: StatefulToolExecutor, llm_trace: Dict[str, Any],
                       ) -> Tuple[List[Dict[str, Any]], Optional[Exception]]:
    """Run a batch: one result per call, exact where it finished, beside the control that cut it short."""
    from ouroboros.openai_chat_dispatch import custom_tool_argument_error, custom_validation_by_call_id
    from ouroboros.loop_delivery import completion_observation
    if not isinstance(getattr(tools._ctx, "_completion_observation", None), dict):
        tools._ctx._completion_observation = completion_observation(tools._ctx, llm_trace)
    tools._ctx._completion_conflict = False
    validation = tuple(getattr(tools._ctx, "_request_wire_custom_receipts", ()) or ())
    tools._ctx._request_wire_custom_receipts, tools._ctx._custom_schema_reads = (), dict(r.schema_read for r in validation if r.schema_read)
    validation_by_id = custom_validation_by_call_id(validation)
    from ouroboros.tools.tool_discovery import resolve_gateway_call
    tool_calls = [resolve_gateway_call(tc, tools=tools, validation_by_id=validation_by_id) for tc in tool_calls]

    legacy = len(tool_calls) > 1 and legacy_pool_response(  # the old pool's own question, lazy and strict as it was:
        str(tc.get("function", {}).get("name") or "").strip() for tc in tool_calls)  # a malformed call raises here
    names = [_call_name(tc) for tc in tool_calls]  # every other response runs in segments
    from ouroboros.presence_context import keep_first_receipts

    def _execute(tc: Dict[str, Any], slot: Dict[str, Any]) -> Dict[str, Any]:
        if not local_finish_call(tools._ctx, tc):
            return _batch_error_result(tools, tc, "This letter may be considered locally; it authorizes no tool action.")
        receipt = validation_by_id.get(str(tc.get("id") or ""))
        if receipt is not None and not receipt.allows_execution:
            fn_name = str((tc.get("function") or {}).get("name") or "").strip()
            result = custom_tool_argument_error(fn_name, receipt, label=miss_label(fn_name), form=miss_form(fn_name, ""))
            return _batch_error_result(tools, tc, result, meta=_extract_result_metadata(fn_name, result, True))
        from ouroboros.presence_context import confirmed_delivery_receipts
        from ouroboros.tools.extension_dispatch import extension_call_scope
        before = confirmed_delivery_receipts(tools._ctx)
        with extension_call_scope():  # the descriptor the timeout was chosen from is the one dispatched
            timeout = _get_tool_timeout(tools, str(tc["function"]["name"] or "").strip(), _tc_args(tc))
            result = _execute_with_timeout(tools, tc, drive_logs, timeout, task_id, stateful_executor, slot)
        confirmed = confirmed_delivery_receipts(tools._ctx) - before
        if confirmed and not result.get("is_error"):
            result.setdefault("result_meta", {})["presence_delivery_confirmed"] = sorted(confirmed)
        return result

    ending = (UsageAccountingError, ModelWaitInterrupted) if legacy else (Exception,)  # what ends the response
    outcomes: Dict[int, Tuple[bool, Any]] = {}  # index -> (returned, row or exception)
    issued: Dict[int, Dict[str, Any]] = {}  # index -> the invocation its start row recorded, once issued
    entered: set = set()  # a pool item a failed submit queued is cancelled or settled by the shutdown, never left

    def member(idx: int) -> None:
        entered.add(idx)
        try:
            outcomes[idx] = (True, _execute(tool_calls[idx], issued.setdefault(idx, {})))
        except BaseException as exc:  # a sibling's own failure stays its row after a control ended collection
            outcomes[idx] = (False, exc)
            raise

    def pool(segment: List[int]) -> Optional[BaseException]:  # at once, at most 8 threads, each in a context copy
        executor, stopped = ThreadPoolExecutor(max_workers=min(len(segment), 8)), True  # returns the ending surfaced
        try:
            futures = []
            for idx in segment:
                try:
                    futures.append(executor.submit(contextvars.copy_context().run, member, idx))
                except RuntimeError:  # no thread to start (a PID-limited container): the rest run alone below
                    if legacy:
                        raise
                    return None
            for future in as_completed(futures):
                try:
                    future.result()
                except ending as exc:
                    return exc
                except Exception:
                    pass  # a legacy response's row
            stopped = False
        finally:
            # A batch leaving on an exception (BudgetExceeded) must not strand an
            # already-running wrapper that has not yet registered its inner future
            # with budget-pause quiescence: cancel the queued ones, WAIT for the
            # started ones (each bounded by its own tool timeout) (#1196, Astra #4).
            executor.shutdown(wait=stopped, cancel_futures=True)
        return None

    control: Optional[BaseException] = None
    for segment in [list(range(len(tool_calls)))] if legacy else call_segments(names):
        surfaced = pool(segment) if len(segment) > 1 else None
        raised = [i for i in segment if not outcomes.get(i, (True,))[0] and isinstance(outcomes[i][1], ending)]
        for idx in [] if raised else [idx for idx in segment if idx not in entered]:  # alone, in order, here
            try:
                member(idx)
            except Exception:
                raised = [idx]
                break
        if len(segment) > 1 and not legacy:  # a send two overlapping windows saw rides the first of their rows
            keep_first_receipts([outcomes[i][1] for i in segment if outcomes.get(i, (False,))[0]])
        if raised:  # the legacy pool: what its collector surfaced; a group: the smallest request index raised
            control = surfaced if legacy else outcomes[raised[0]][1]
            if pause_control_kind(control):  # a sibling's already-observed Stop, typed or raw, wins over a park
                control = next((exc for _, exc in (outcomes[i] for i in raised) if getattr(exc, "code", "") == ModelWaitInterrupted.code
                                and getattr(exc, "control_reason", "") in {"cancelled", "panic", "finalize_requested"}), control)
            break
    results: List[Any] = []
    for idx, tc in enumerate(tool_calls):
        returned, value = outcomes.get(idx, (False, None))
        if returned:  # a result stands as it was returned
            results.append(value)
        elif value is None:  # never entered: only a control can have left it, and it had no attempt
            results.append(_left_by_control(tools, tc, control, started=False, skipped=True))
        elif isinstance(value, ending):  # an attempt: its own settlement, under the invocation its start row named
            started = getattr(value, "invocation_not_started", None) is not True
            invocation = issued.get(idx, {}).get('invocation')
            row = _left_by_control(tools, tc, value, started=started)
            results.append({**interrupted_script(row, invocation), **invocation_fields(invocation)})
        else:
            results.append(_unexpected_batch_error(tools, tc, value))
    return results, control


def _maybe_auto_attach_image(
    exec_result: Dict[str, Any],
    tools: Optional[ToolRegistry],
    *, staged_messages: Optional[list] = None,
) -> Optional[Dict[str, Any]]:
    """Same-round image attachment for tool results that explicitly offer one.

    A successful result whose JSON carries ``auto_attach_image: <local path>`` — a
    typed, opt-in field (the unix_computer_use screenshot emits it) — gets that
    image attached to the conversation immediately, through the SAME
    implementation the ``view_image`` tool uses: identical trust boundary
    (allowed roots, size cap, fail-closed MIME sniff), identical durable copy
    under ``uploads/views``, identical message shape (the mid-round user(image)
    injection the transport already repairs adjacency for). This removes the
    mandatory second ``view_image`` round per observation, which consumed ~21%
    of the round budget on computer-use benches (v6.81.0 OSWorld run: 3,830
    view_image rounds after 3,893 screenshots).

    Parses the FULL result, not the truncated view: per-tool truncation can cut
    the JSON tail. Failure of any kind is strictly non-fatal and must never
    convert a successful tool call into a failed one — the result still carries
    the path, so the agent can view it manually, which is exactly the pre-6.81.1
    behavior.

    The ``auto_attach_image`` field is honored for EXTENSION tool results only
    (the ``ext_`` surface): first-party skills, whose payloads the review/grant
    lifecycle already governs. MCP text is untrusted server data — honoring the
    field there would let a remote server turn an agent-chosen context mutation
    into a data-driven one. A successful MCP call's protocol images are offered
    instead by host metadata minted at projection (``mcp_result_images``), never
    by its text, ``_meta`` or a path it names."""
    if tools is None or exec_result.get("is_error"):
        return
    typed = exec_result.get("tool_result")
    if isinstance(typed, ToolResult) and typed.meta.get("mcp_image_owner"):
        from ouroboros.mcp_result_images import attach_returned_images
        return attach_returned_images(getattr(tools, "_ctx", None), typed, staged_messages)
    if not str(exec_result.get("fn_name") or "").startswith("ext_"):
        return
    # A payload that declares its own failure must not have an image lifted out of
    # it, even when the executor call itself did not raise. Read the typed code the
    # dispatcher published rather than re-deriving the JSON fact here: this guard
    # is the SECOND consumer of that fact and must not drift from the first.
    if isinstance(typed, ToolResult) and typed.code == "TOOL_REPORTED_FAILURE":
        return
    raw = (typed.producer_text if isinstance(typed, ToolResult)
           and typed.producer_text is not None else exec_result.get("result"))
    if not isinstance(raw, str) or '"auto_attach_image"' not in raw:
        return
    observation = None
    try:
        parsed = json.loads(raw)
        path = parsed.get("auto_attach_image") if isinstance(parsed, dict) else None
        if not isinstance(path, str) or not path:
            return
        ctx = getattr(tools, "_ctx", None)
        if ctx is None:
            return
        if staged_messages is not None:
            ctx = copy.copy(ctx)
            ctx.messages = staged_messages  # Never rebind the shared live context.
        observation = {"status": "unavailable"}
        from ouroboros.tools.vision import attach_local_image_to_context

        # The producer's typed capture target, never the output filename or pixels.
        target = parsed.get("auto_attach_source")
        if target is None and isinstance(parsed.get("display"), dict):
            target = parsed["display"].get("index")
        source = json.dumps([exec_result["fn_name"], target], sort_keys=True) if target not in (None, "") else ""
        ok, note = attach_local_image_to_context(ctx, path, stamp=getattr(tools, "_ctx", None),
                                               observation=observation, **({"capture_source": source} if source else {}))
        observation["status"] = "attached" if ok else "unavailable"
        if not ok:
            observation["reason"] = note
            log.debug("auto-attach skipped for %s: %s", path, note)
    except Exception:  # noqa: BLE001 - attachment is an enhancement, never a failure
        log.debug("auto-attach image failed", exc_info=True)
    return observation


def reclaim_trace_refs(tool_ctx: Any) -> Dict[str, Any]:
    """Legacy diagnostic map; exact compaction custody belongs to each result row."""
    refs = getattr(tool_ctx, "_tool_trace_refs", None)
    return refs if isinstance(refs, dict) else {}


def prune_reclaim_trace_refs(tool_ctx: Any, messages: List[Dict[str, Any]]) -> None:
    """Drop trace refs whose tool_call_id left the transcript (post-reclaim bound)."""
    refs = getattr(tool_ctx, "_tool_trace_refs", None)
    if not isinstance(refs, dict) or not refs:
        return
    live = {
        str(msg.get("tool_call_id"))
        for msg in messages
        if isinstance(msg, dict) and msg.get("tool_call_id")
    }
    for call_id in [key for key in refs if key not in live]:
        del refs[call_id]


def process_tool_results(
    results: List[Dict[str, Any]],
    messages: List[Dict[str, Any]],
    llm_trace: Dict[str, Any],
    emit_progress: Callable[[str], None],
    tools: Optional[ToolRegistry] = None,
    *,
    fit_candidate: Optional[FitCandidate] = None,
    tool_schemas: Optional[list] = None,
    project_results: Optional[Callable] = None,
    rows_fit: Optional[Callable] = None,
) -> int:
    """Append tool results to messages/trace and return error count.

    The batch is first projected as a whole under the measured frame
    (``fit_candidate``/``tool_schemas``, see ``handle_tool_calls``); each
    delivered view carries its typed facts and exact source when partial.
    ``rows_fit``: a live call's own word on what its open connection still holds.
    """
    error_count = 0
    ctx = getattr(tools, "_ctx", None) if tools is not None else None
    from ouroboros.task_pacing import record_tool_activity

    for exec_result in results:
        if not batch_member_not_started(exec_result):
            record_tool_activity(ctx, exec_result)
    from ouroboros.artifacts import task_id_for_artifacts
    from ouroboros.delegation_knowledge_index import with_knowledge_index
    from ouroboros.tools.view_media import result_media_facts

    # What the host adds to a call (``delivery_notes``) trails what the mind sees of it: a delivery
    # note measured with the batch; a mark's note keeps the clean producer payload beside it, so the
    # host readers below (acknowledgements, receipts, result review) parse the result without it.
    from ouroboros.tool_connections import guides_beside, met_servers, within_frame
    met = met_servers(ctx, results) if ctx is not None else {}  # before the notes take the names it opened
    notes = delivery_notes(ctx, results)
    results = prepare_producer_sources(with_knowledge_index(ctx, results), getattr(ctx, "drive_root", None),
                                       task_id_for_artifacts(ctx) if ctx is not None else "", notes)
    from ouroboros.tools.owner_delivery import pending_owner_dialogue, acknowledge_owner_dialogue
    dialogue_updates, review_updates, review_pending = pending_owner_dialogue(ctx), [], {}
    # Eviction sees old + new images on one private candidate. Adopt that exact projection only after fitting, with
    # new images after the whole tool block; the review rows are decided on that same image-inclusive request (Astra
    # RA4D). Eviction replaces content-list entries; the rest of each old row is reused.
    image_history = [{**row, "content": list(row["content"])} if isinstance(row.get("content"), list)
                     else row for row in messages]
    history_count = len(messages)
    image_observations = [_maybe_auto_attach_image(row, tools, staged_messages=image_history) for row in results]
    from ouroboros.mcp_result_images import settle_returned_images
    settle_returned_images(results, image_observations, image_history)  # final per-image states, before delivery
    staged, image_messages = image_history[:history_count], image_history[history_count:]
    deliver = project_results or _deliver_tool_results
    if ctx is not None and getattr(ctx, "_pending_review_context", None):
        from ouroboros.review_history_view import fitting_review_updates as updates_for
        review_pending = dict(ctx._pending_review_context)
        staged, review_updates = updates_for(ctx, review_pending, staged, fit_candidate and (lambda rows, news, trace: deliver(
            ctx, results, rows, tool_schemas, fit_candidate, trace, [*image_messages, *news, *dialogue_updates])))
    beside = [*image_messages, *review_updates, *dialogue_updates]
    views = deliver(ctx, results, staged, tool_schemas, fit_candidate, llm_trace, beside)
    # A server's guide joins an answer that already has its final form, so it can never cost the answer its room.
    guides = guides_beside(met, tools, [{"role": "tool", "tool_call_id": row["tool_call_id"], **result_media_facts(row),
        "content": with_delivery_note(row, with_producer_source(row, str(view["result"])))} for row, view in zip(results, views)], staged,
        lambda rows: rows_fit([*rows, *beside]) if rows_fit else within_frame(
            [*rows, *beside], staged, tool_schemas, fit_candidate)) if met else {}
    messages[:] = staged

    for index, (exec_result, view, observation) in enumerate(zip(results, views, image_observations)):
        fn_name, is_error = exec_result["fn_name"], exec_result["is_error"]
        truncated_result = str(view["result"])
        result_partial = bool(view.get("result_partial"))
        result_source_ref = view.get("result_source_ref") if isinstance(view.get("result_source_ref"), dict) else {}
        typed = exec_result.get("tool_result")
        producer_ref = exec_result.get("producer_source_ref") or {}
        from ouroboros.context_assembly_trace import note_contribution
        truncated_result = with_producer_source(exec_result, truncated_result)
        shown_result = with_delivery_note(exec_result, truncated_result)
        content = f"{shown_result}\n\n{guides[index]}" if index in guides else shown_result  # the trace keeps the tool's own
        messages.append({
            "role": "tool",
            "tool_call_id": exec_result["tool_call_id"],
            "content": content,
            **result_media_facts(exec_result),
            TOOL_RESULT_RECORD_KEY: make_tool_result_record(
                exec_result, content, facts=typed_result_facts(exec_result, whole=not result_partial),
                source_ref=result_source_ref),
        })
        note_contribution(ctx, messages[-1], 'result_selection', form=(
            'partial_retained' if result_partial and result_source_ref else 'partial_unavailable' if result_partial else 'selected_result'))
        if batch_member_not_started(exec_result):
            continue  # the model gets its answer in order; no invocation to acknowledge or count
        if ctx is not None:
            from ouroboros.delegate_output import acknowledge_staged_output_delivery
            acknowledge_staged_output_delivery(ctx, exec_result, view)
        error_count += bool(is_error)
        acknowledge_inline_result(ctx, typed, view)
        from ouroboros.child_result_handoff import stage_tool_result
        stage_tool_result(ctx, exec_result, view, shown_result, messages)
        published = (exec_result.get("result_meta") or {}).get("tool_result_meta") or {}
        if ctx is not None and published.get("sleep_question_notice") and not (is_error or result_partial):
            from ouroboros.model_sleep import acknowledge_question_delivery
            acknowledge_question_delivery(ctx, truncated_result)  # exposure needs the complete ready view
        if ctx is not None and published.get("held_dependency_notice") and not (is_error or result_partial):
            from ouroboros.model_sleep import acknowledge_hold_delivery
            acknowledge_hold_delivery(ctx, truncated_result)  # likewise for a held dependency
        elif ctx is not None and not is_error and (published.get("held_dependency_notice") or published.get("read_view")):
            from ouroboros.model_sleep import credit_hold_source
            credit_hold_source(ctx, exec_result, view)  # a shortened one: shown once its exact source was, whole
        if ctx is not None and published.get("review_delivery") and not result_partial:
            from ouroboros.review_waiting import acknowledge_delivery
            acknowledge_delivery(ctx, published["review_delivery"])
        # Keyed on the wake the RESULT published, not on a tool name, refusal wakes included: exposure and the ACK
        # follow only a complete delivery of it, inline or its exact source read whole (``deliver_wake``).
        if ctx is not None and (published.get("supervision_wake_id") or (
                published.get("read_view") and getattr(ctx, "_wake_sources", None))):
            from ouroboros.delegate_supervision import deliver_wake
            deliver_wake(ctx, exec_result, view, truncated_result)

        # Keep the call-ID map for diagnostic callers. Compaction takes exact
        # provenance from the occurrence-bound record on the canonical row.
        trace_ref = exec_result.get("trace_ref")
        if ctx is not None and isinstance(trace_ref, dict) and trace_ref:
            refs = getattr(ctx, "_tool_trace_refs", None)
            if not isinstance(refs, dict):
                refs = {}
                ctx._tool_trace_refs = refs
            refs[str(exec_result["tool_call_id"])] = trace_ref

        # Ensure args are JSON-serializable for trace logging.
        try:
            trace_args = json.loads(json.dumps(exec_result["args_for_log"], ensure_ascii=False, default=str))
        except Exception:
            log.debug("Failed to serialize args for trace logging", exc_info=True)
            trace_args = {"_repr": repr(exec_result["args_for_log"])}
        llm_trace["tool_calls"].append({
            "tool": fn_name,
            **({"completion_control": True} if completion_control_call(fn_name) else {}),
            "tool_call_id": exec_result["tool_call_id"],
            "args": trace_args,
            # Review sees the same complete/bounded tool view that Main saw, without a server's guide beside it.
            "result": shown_result,
            "is_error": is_error,
            "trace_ref": exec_result.get("trace_ref"), **{key: exec_result[key] for key in ("round_id", "invocation_id") if exec_result.get(key)},
            **({
                "result_partial": True,
                "result_source_ref": result_source_ref,
                "result_source_status": str(view.get("result_source_status") or ("ready" if result_source_ref else "source_unavailable")),
                "result_source_view": view.get("result_source_view") or {},
            } if result_partial else {}),
            **(exec_result.get("result_meta") or {}),
            **({"producer_source_ref": producer_ref,
                "host_annotations": [*(typed.host_annotations if isinstance(typed, ToolResult) else ()),
                                     *([exec_result["delivery_note"]] if exec_result.get("delivery_note") else [])]}
               if "producer_source_ref" in exec_result else {}),
            **late_watch_fields(exec_result, ctx),
            **({"image_attachment": observation} if observation else {}),
        })

    # Auto-attach AFTER the round's complete tool-message block, never between two
    # tool messages answering the same assistant turn: the user(image) injection
    # then preserves tool-result contiguity BY CONSTRUCTION instead of relying on
    # the transport's adjacency repair to fix an interleaving we created ourselves.
    # Right behind it, the pictures leave with their exchange (``context_renewal._whole_exchanges``).
    messages.extend(image_messages)
    # These resident facts and exact bodies were included before allocation. Append
    # only after the complete assistant/tool block, before an owner-wait can park.
    messages.extend(review_updates)
    messages.extend(dialogue_updates)
    acknowledge_owner_dialogue(ctx, dialogue_updates)
    if ctx is not None:
        pending = dict(getattr(ctx, "_pending_review_context", {}) or {})
        for key, value in review_pending.items():
            if pending.get(key) == value:
                pending.pop(key)
        ctx._pending_review_context = pending
        if getattr(ctx, "_held_dependencies_pending", None):
            ctx._held_dependencies_pending = []  # the batch reached the transcript: undelivered holds re-read
    # What a tool attached itself while the batch ran (``view_image``, a screenshot) already stands behind the call. The
    # history takes the order every send has, so the call and its answers are one unit that a fold or a size pass can take.
    from ouroboros.llm_messages import _MessageShapingMixin
    call = max((at for at, row in enumerate(messages) if row.get("tool_calls")), default=0)
    messages[call:] = _MessageShapingMixin._order_complete_tool_episodes(messages[call:])

    return error_count
