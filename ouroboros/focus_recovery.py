"""Narrow draft P1 host source-projection seam: one deterministic B3 focus-loop recovery per task."""
import json
import logging
import re

from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, bound_host_row, host_row_intact
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME

_WAIT_TOOLS = frozenset({"sleep", "wait", "wait_task", "wait_tasks", "await_messages", "delegate_wait"})
_PLAIN_OK_RE = re.compile(r"^OK: focus\[[^\]\s]+\] updated \(authored_at=[^)\s]+\)\.$")


def _streak_entries(rows, turns, execution_id, next_round):
    """Collect verified calls in chronological order for exactly four consecutive completed turns, or decline."""
    from ouroboros.send_clock import CLOCK_ROW_NAME
    from ouroboros.tool_result_record import read_tool_result_record
    from ouroboros.tools.tool_discovery import unwrap_tool_call_function

    if not execution_id or not isinstance(next_round, int) or len(turns) < 4:
        return ()
    seen, ids = set(), set()
    by_turn = []
    end = len(rows)
    for offset, unit in enumerate(reversed(turns[-4:]), 1):
        if rows[unit.start].get("content"):
            return ()
        calls = rows[unit.start].get("tool_calls")
        if not isinstance(calls, list) or not calls or unit.start + len(calls) != unit.end:
            return ()
        for i in range(unit.end + 1, end):
            if rows[i].get(HOST_CONTEXT_KIND_KEY) not in (CONTEXT_FACTS_NAME, CLOCK_ROW_NAME) or not host_row_intact(rows[i]):
                return ()
        round_no = next_round - offset
        total = len(calls)
        turn_entries = []
        for call_idx, (index, call) in enumerate(enumerate(calls, unit.start + 1), 1):
            if not isinstance(call, dict) or not call.get("id") or call["id"] != rows[index].get("tool_call_id"):
                return ()
            if call["id"] in ids:
                return ()
            ids.add(call["id"])
            fn = call.get("function")
            name, parsed_args, raw_args = unwrap_tool_call_function(fn)
            if name != "update_focus":
                return ()
            if isinstance(parsed_args, dict):
                args = parsed_args
            else:
                try:
                    args = json.loads(raw_args)
                except (TypeError, ValueError):
                    return ()
            if not isinstance(args, dict):
                return ()
            raw_text = args.get("text")
            if not isinstance(raw_text, str):
                return ()
            focus_text = raw_text.strip()
            if not focus_text:
                return ()
            result_text = rows[index].get("content")
            if not isinstance(result_text, str):
                return ()
            record = read_tool_result_record(rows[index])
            invocation = record.get("invocation") or {}
            key = invocation.get("invocation_id")
            if (record["state"] != "recorded" or record.get("tool") != "update_focus"
                    or record["facts"]["is_error"] is not False or record["facts"]["status"] != "ok"
                    or invocation.get("round_id") != f"{execution_id}:round:{round_no}"
                    or not isinstance(key, str) or not key or key in seen):
                return ()
            seen.add(key)
            turn_entries.append((round_no, call_idx, total, focus_text, result_text))
        by_turn.append(turn_entries)
        end = unit.start
    return tuple(entry for turn_entries in reversed(by_turn) for entry in turn_entries)


def focus_streak(rows, turns, execution_id, next_round):
    """Count verified calls in exactly four consecutive completed turns or decline."""
    return len(_streak_entries(rows, turns, execution_id, next_round))


def _call_label(round_no, idx, total):
    return f"R{round_no}" if total == 1 else f"R{round_no} ({idx}/{total})"


def _format_notice(entries, previous, ref, next_round):
    """Format one factual host notice listing all focus texts (collapsing consecutive duplicates) and ok results."""
    focus_lines = []
    i = 0
    while i < len(entries):
        text = entries[i][3]
        j = i + 1
        while j < len(entries) and entries[j][3] == text:
            j += 1
        first_label = _call_label(entries[i][0], entries[i][1], entries[i][2])
        count = j - i
        if count == 1:
            label = first_label
        else:
            last_label = _call_label(entries[j - 1][0], entries[j - 1][1], entries[j - 1][2])
            label = f"{first_label}-{last_label} ({count}x)"
        focus_lines.append(f"- {label}: {json.dumps(text, ensure_ascii=False)}")
        i = j

    extra_results = [(_call_label(r, idx, tot), res) for r, idx, tot, _, res in entries if not _PLAIN_OK_RE.match(res)]
    lines = [
        f"[Host focus recovery] R{next_round - 4}-R{next_round - 1}: {len(entries)} successful update_focus calls in 4 rounds. "
        f"Previous non-focus tool: {previous or 'unknown'}.",
        "Focus texts written (data):",
        *focus_lines,
    ]
    if extra_results:
        lines.append(f"All {len(entries)} calls returned ok (R{next_round - 1} results shown here). Non-standard ok results (data):")
        lines.extend(f"- {label}: {json.dumps(res, ensure_ascii=False)}" for label, res in extra_results)
    else:
        lines.append(f"All {len(entries)} calls returned ok (R{next_round - 1} results shown here).")
    lines.append(f"Original checkpoint: {json.dumps(ref, sort_keys=True)}")
    return "\n".join(lines)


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
    entries = _streak_entries(rows, turns, execution, n)
    count = len(entries)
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
    text = _format_notice(entries, previous, ref, n)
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
