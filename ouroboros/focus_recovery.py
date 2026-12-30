"""Narrow draft P1 host source-projection seam: one deterministic B2 focus-loop recovery per task."""
import json
import logging

from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row, host_row_intact
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME

_WAIT_TOOLS = frozenset({"sleep", "wait", "wait_task", "wait_tasks", "await_messages", "delegate_wait"})


def focus_streak(rows, turns, execution_id, next_round):
    """Count verified calls in exactly four consecutive completed turns or decline."""
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.tool_result_record import read_tool_result_record
    from ouroboros.tools.tool_discovery import unwrap_tool_call_function

    if not execution_id or not isinstance(next_round, int) or len(turns) < 4:
        return 0
    seen, ids = set(), set()
    end = len(rows)
    for offset, unit in enumerate(reversed(turns[-4:]), 1):
        if rows[unit.start].get("content"):
            return 0
        calls = rows[unit.start].get("tool_calls")
        if not isinstance(calls, list) or not calls or unit.start + len(calls) != unit.end:
            return 0
        for i in range(unit.end + 1, end):
            if rows[i].get(HOST_CONTEXT_KIND_KEY) not in (CONTEXT_FACTS_NAME, CLOCK_ROW_NAME) or not host_row_intact(rows[i]):
                return 0
        for index, call in enumerate(calls, unit.start + 1):
            if not isinstance(call, dict) or not call.get("id") or call["id"] != rows[index].get("tool_call_id"):
                return 0
            if call["id"] in ids:
                return 0
            ids.add(call["id"])
            fn = call.get("function")
            if unwrap_tool_call_function(fn)[0] != "update_focus":
                return 0
            record = read_tool_result_record(rows[index])
            invocation = record.get("invocation") or {}
            key = invocation.get("invocation_id")
            if (record["state"] != "recorded" or record.get("tool") != "update_focus"
                    or record["facts"]["is_error"] is not False or record["facts"]["status"] != "ok"
                    or invocation.get("round_id") != f"{execution_id}:round:{next_round - offset}"
                    or not isinstance(key, str) or not key or key in seen):
                return 0
            seen.add(key)
        end = unit.start
    return len(seen)


def _trailing_candidate(row):
    from ouroboros.send_clock import CLOCK_ROW_NAME

    return (row.get("role") == "tool"
            or (row.get(HOST_CONTEXT_KIND_KEY) in (CONTEXT_FACTS_NAME, CLOCK_ROW_NAME) and host_row_intact(row)))


def recover_focus(ctx):
    """Run before Main measures its next request. Any ambiguity leaves the transcript alone."""
    from ouroboros.model_wait import ModelWaitInterrupted

    try:
        if ctx.round_idx >= 5 and ctx.messages and _trailing_candidate(ctx.messages[-1]):
            _recover(ctx)
    except ModelWaitInterrupted:
        raise
    except Exception:
        logging.getLogger(__name__).debug("Focus projection unavailable", exc_info=True)


def _recover(ctx):
    from ouroboros import context_compaction as compaction
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.context_budget import ContextReclaimRequest, _Selection
    from ouroboros.context_renewal import publish_reclaimed_transcript
    from ouroboros.focus import compact_focus
    from ouroboros.loop_nudges import _open_delegated_runs, _running_children
    from ouroboros.task_results import STATUS_RUNNING, load_task_result, write_task_result
    from ouroboros.tool_result_record import read_tool_result_record
    from ouroboros.tools.compact_context import foldable_tool_units, turn_calls

    rows, slot, task = ctx.messages, ctx.tools._ctx, ctx.task_id
    execution, n = ctx.accumulated_usage.get("execution_id"), ctx.round_idx
    turns = foldable_tool_units(rows)
    if not turns or read_tool_result_record(rows[turns[-1].end]).get("tool") != "update_focus":
        return
    count = focus_streak(rows, turns, execution, n)
    if not count or not task or getattr(ctx, "defer_resource_wait", None) is not None:
        return
    root = slot.drive_root
    if not root:
        return
    meta = slot.task_metadata or {}
    canonical = meta.get("budget_drive_root") or getattr(slot, "budget_drive_root", None) or root
    current = load_task_result(canonical, task, strict=True)
    if not current or "focus_recovery" in current or current.get("status") != STATUS_RUNNING:
        return
    focus = compact_focus(current.get("focus"))
    if not focus or focus["author_task_id"] != task:
        return
    if _running_children(ctx.tools, canonical, task) or _open_delegated_runs(slot, task):
        return
    prior_calls = None
    for turn in reversed(turns[:-4]):
        calls = turn_calls(rows, turn.start)
        if any(name != "update_focus" for name in calls):
            prior_calls = calls
            break
    if prior_calls and any(name in _WAIT_TOOLS for name in prior_calls):
        return
    previous = next((name for name in reversed(prior_calls) if name != "update_focus"), None) if prior_calls else None
    digest = compaction.context_reclaim_transcript_sha256(rows)
    request = ContextReclaimRequest(str(getattr(ctx.context_fit_plan, "route_fp", "") or ""),
                                    f"{execution}:round:{n}", digest, "cold_estimate", 1.0, 0)
    selection = _Selection(tuple(turns[-4:]), digest, 0)
    ref = compaction._persist_reclaim_checkpoint(rows, request, selection, drive_root=root, task_id=task)
    if not ref or json.loads(read_actor_source_bytes(root, task, ref))["messages"] != rows:
        return
    text = (f"[Host focus recovery] R{n-4}-R{n-1}: {count} successful update_focus calls in 4 rounds. "
            f"Previous non-focus tool: {previous or 'unknown'}. R{n-1} results unread. "
            f"Current focus (data): {json.dumps(focus['text'], ensure_ascii=False)}. "
            f"Original checkpoint: {json.dumps(ref, sort_keys=True)}")
    notice = bound_host_row("focus_recovery", text)
    marker = {"round_id": request.round_id, "checkpoint_ref": ref}

    def claim(live, fields):
        if (live.get("status") == STATUS_RUNNING and "focus_recovery" not in live
                and live.get("focus") == current.get("focus")
                and live.get("execution_owner") == current.get("execution_owner")
                and (not meta.get("_execution_owner") or meta["_execution_owner"] == live.get("execution_owner"))):
            return fields
        return None

    stored = write_task_result(canonical, task, STATUS_RUNNING, focus_recovery=marker,
                               _field_projector=claim, _refresh_swarm_receipt=False)
    if stored and stored.get("focus_recovery") == marker:
        publish_reclaimed_transcript(ctx, [*rows[:turns[-4].start], notice], by="focus_recovery")
        if getattr(ctx, "drive_logs", None) is not None:
            from ouroboros import loop
            try:
                loop._emit_checkpoint_event(ctx.event_queue, task, ctx.drive_logs, {
                    "checkpoint_kind": "focus_recovery", "round": n, "calls": count, "rounds": 4, "checkpoint_ref": ref,
                })
            except Exception:
                logging.getLogger(__name__).debug("Focus recovery checkpoint event failed", exc_info=True)
        if getattr(ctx, "active_model", None):
            from ouroboros.working_checkpoint import save_model_call
            save_model_call()
