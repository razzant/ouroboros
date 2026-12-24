"""D#7 soft join-ledger tools (extracted from control.py to keep it under the module
size gate). The parent's explicit, structured (P5 — not parsed-from-prose) controls for
not orphaning spawned subagent children:

  - peek_task: inspect a child's status / latest beacons / result tail (a PURE READ —
    makes no finalization decision and does not alter the change-based handoff reminder).
  - discard_child_result: explicitly abandon a child's exact result through the
    shared typed task-tree decision ledger, lineage-gated to OWN children.

The shared lineage/ledger helpers (_status_drive_root, _is_own_child,
_record_child_decision_beacon), the reads that tell finalization which direct children
still owe a disposition (_load_direct_child_results, _child_disposition_state; the loop
re-exports both), the cancel_task handler (moved here from control.py, upgraded with
a recorded reason + lineage gate) and what a cancelled child's retained result still
admits (``_cancelled_result_*``, applied by integrate_subagent_patch) live here too.
"""

from __future__ import annotations

from ouroboros.tools.tool_result import ToolResult, _publish_tool_result, completed_local_read

import hashlib
import json
import logging
from pathlib import Path
from typing import Any, Dict

from ouroboros.headless_status import ARTIFACT_READY_STATUSES
from ouroboros.task_results import cancellation_blocks_child_result, validate_task_id
from ouroboros.task_status import load_effective_task_result, observe_cancellation_target
from ouroboros.tool_access_paths import canonical_data_root as _status_drive_root
from ouroboros.task_tree_ledger import (
    CHILD_RESULT_DISPOSITIONS,
    CHILD_RESULT_DISPOSITION_TYPE,
    child_result_disposition_violations,
    normalize_child_result_disposition_payload,
    tree_ledger_append,
)
from ouroboros.tools.registry import ToolContext, ToolEntry
from ouroboros.utils import json_dumps_utf8, utc_now_iso

log = logging.getLogger("ouroboros.tools.join_ledger")

_ARTIFACT_IDENTITY_FIELDS = (
    "id",
    "artifact_id",
    "kind",
    "name",
    "relpath",
    "sha256",
    "status",
)


def _child_result_sha256(result: Dict[str, Any]) -> str:
    """Hash the exact semantic child result consumed by a parent decision.

    Cost, timestamps, queue diagnostics, and parent-decision fields are omitted by
    construction. A content/status/artifact change therefore invalidates a prior
    disposition, while accounting or coordination telemetry does not. The host
    notice is part of the parent's consumed result, separate from model-answer
    identity; its absence preserves the historical hash exactly. So does hashing
    the custody text with its empty categories: a shorter display of the same
    facts must not void a recorded disposition (#1403).
    """

    semantic_result = result
    bundle = (
        semantic_result.get("artifact_bundle")
        if isinstance(semantic_result.get("artifact_bundle"), dict)
        else {}
    )
    # Stable artifact identities without volatile paths/timestamps.
    candidates: list[Any] = []
    if isinstance(semantic_result.get("artifacts"), list):
        candidates.extend(semantic_result.get("artifacts") or [])
    if isinstance(bundle.get("artifacts"), list):
        candidates.extend(bundle.get("artifacts") or [])
    identities: list[Dict[str, Any]] = []
    seen: set[str] = set()
    for item in candidates:
        if isinstance(item, str) and item.strip():
            item = {"path": item}
        if not isinstance(item, dict):
            continue
        identity = {
            key: item.get(key)
            for key in _ARTIFACT_IDENTITY_FIELDS
            if item.get(key) not in (None, "")
        }
        raw_path = str(item.get("path") or item.get("abs_path") or "").strip()
        if raw_path:
            artifact_path = Path(raw_path)
            if not artifact_path.is_absolute():
                identity.setdefault("relpath", artifact_path.as_posix())
            if "name" not in identity:
                identity["name"] = Path(raw_path).name
        if "status" in identity and isinstance(item.get("released"), dict):
            from ouroboros.payload_release_state import hashed_status  # an owner's Storage release keeps the identity

            identity["status"] = hashed_status(semantic_result, item)
        if not identity:
            continue
        encoded_identity = json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str)
        if encoded_identity in seen:
            continue
        seen.add(encoded_identity)
        identities.append(identity)
    payload = {
        "status": str(semantic_result.get("status") or ""),
        "result": semantic_result.get("result"),
        "trace_summary": semantic_result.get("trace_summary"),
        "artifact_status": str(semantic_result.get("artifact_status") or bundle.get("status") or ""),
        "artifacts": sorted(
            identities,
            key=lambda item: json.dumps(item, ensure_ascii=False, sort_keys=True, default=str),
        ),
    }
    from ouroboros.task_finalization import terminal_host_notice_text

    notice = terminal_host_notice_text(semantic_result, include_empty=True)
    if "terminal_host_notice" in semantic_result or notice:
        payload["terminal_host_notice"] = notice
    encoded = json_dumps_utf8(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _child_disposition_lineage(result: Dict[str, Any]) -> tuple[str, str, str]:
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    child_task_id = str(result.get("task_id") or result.get("id") or "").strip()
    parent_task_id = str(
        result.get("parent_task_id") or metadata.get("parent_task_id") or ""
    ).strip()
    root_task_id = str(
        result.get("root_task_id") or metadata.get("root_task_id") or parent_task_id
    ).strip()
    return root_task_id, parent_task_id, child_task_id


def _current_child_result_disposition(result: Dict[str, Any]) -> str:
    """Return the exact-hash disposition from the derived task-tree projection."""

    if str(result.get("child_result_disposition_source") or "") != "task_tree_ledger":
        return ""
    disposition = str(result.get("child_result_disposition") or "").strip().lower()
    expected = str(result.get("child_result_disposition_sha256") or "").strip().lower()
    if disposition not in CHILD_RESULT_DISPOSITIONS or len(expected) != 64:
        return ""
    return disposition if expected == _child_result_sha256(result) else ""


def _load_direct_child_results(
    status_root: Path,
    task_id: str,
    root_task_id: str,
) -> list[Dict[str, Any]]:
    """Read this task's direct children (plan review spawns none)."""

    from ouroboros.task_status import find_child_tasks

    return [
        row for row in find_child_tasks(
            Path(status_root),
            parent_task_id=task_id,
            root_task_id=root_task_id,
            exclude_task_id=task_id,
            scope="direct",
        )
        if isinstance(row, dict)
    ]


def _child_disposition_state(child: Dict[str, Any]) -> str:
    """Return the current task-tree exact-hash disposition, else cancellation.

    An integrated or irrelevant decision on a cancelled child's exact retained
    result is its state (the task stays cancelled); a deferral does not
    outrank the cancellation."""

    try:
        current = _current_child_result_disposition(child)
    except Exception:
        current = ""
    if current in ("integrated", "irrelevant"):
        return current
    # Explicit cancellation wins every completion race; late scratch results are
    # not recovered. Only a SETTLED ``cancelled`` counts as handled (GR2-8c):
    # ``cancel_requested`` is intent, so such a child stays cancel-pending.
    if (
        str(child.get("parent_decision") or "").strip().lower() == "cancelled"
        and str(child.get("status") or "").strip().lower() == "cancelled"
    ):
        return "cancelled"
    return current


def _cancelled_result_facts(result: Dict[str, Any], manifest: Dict[str, Any]) -> Dict[str, Any]:
    """What a decision on a cancelled child's consumed result names ({} unless it is cancelled).

    The task stays cancelled and only its retained capture is judged: the capture's time
    and its manifest's recorded identity, ``unknown`` where unrecorded."""
    if not cancellation_blocks_child_result(result):
        return {}
    publication = result.get("workspace_capture")
    if publication is not None:
        digest = publication["files"].get(publication["manifest"])
    else:
        digest = next((row.get("sha256") for row in result.get("artifacts") or []
                       if isinstance(row, dict) and row.get("kind") == "workspace_patch_manifest"), None)
    origin = result.get("cancel_origin")
    return {"status": "cancelled", "cancel_origin": dict(origin) if isinstance(origin, dict) and origin else "unknown",
            "artifact_attribution": str(result.get("artifact_attribution") or "unknown"),
            "capture_created_at": str(manifest.get("created_at") or "unknown"),
            "capture_manifest_sha256": str(digest or "unknown")}


def _cancelled_result_note(child_task_id: str, facts: Dict[str, Any]) -> str:
    """The decider's reminder of those facts beside the outcome."""
    origin = facts["cancel_origin"] if isinstance(facts["cancel_origin"], dict) else {}
    cause = ": ".join(str(origin[key]) for key in ("source", "reason") if origin.get(key)) or "cause unknown"
    return (f"\n{child_task_id} stays cancelled ({cause}). Only its retained capture was judged: captured "
            f"{facts['capture_created_at']}, manifest sha256 {facts['capture_manifest_sha256']}, attribution "
            f"{facts['artifact_attribution']}; work after that capture, if any, is not in it.")


def _cancelled_result_refusal(ctx: ToolContext, child_task_id: str, result: Dict[str, Any], reason: str,
                              target: str, manifest: Dict[str, Any]) -> str:
    """Why a cancelled child's retained result cannot be applied, verified or accepted now; "" when it can.

    Its capture must be ready with nothing owed, since a cancelled owner's capture is never
    completed later; the decider gives a reason; and a shared result waits while a direct
    run of its own in that folder may be live. Rejecting it is never refused here."""
    status = (result.get("workspace_capture") or {}).get("status", result.get("artifact_status"))
    owed = sorted(result.get("native_capture_pending") or {})
    if status not in ARTIFACT_READY_STATUSES or manifest.get("status") not in ARTIFACT_READY_STATUSES or owed:
        detail = ": ".join(filter(None, (manifest.get("capture_error_code"), manifest.get("note"))))
        return (f"⚠️ INTEGRATE_NATIVE_CANCELLED: {child_task_id} was cancelled and its retained capture is not ready "
                f"(artifact status {status or 'unknown'!r}{f'; capture owed for {owed}' if owed else ''}). {detail} "
                "A cancelled child's capture is never completed later, so nothing of it can be applied, verified or accepted; "
                "decision='reject' records a rejection, and a delegated run's own capture stays separate.")
    from ouroboros.tools.patch_verdict import decision_reason_refusal

    if refusal := decision_reason_refusal(reason, f"{child_task_id} was cancelled; deciding its retained result "
                                                  "needs reason, your judgment after reading it"):
        return refusal
    constraint = result.get("task_constraint") if isinstance(result.get("task_constraint"), dict) else {}
    if constraint.get("surface") == "external_workspace":
        from ouroboros.delegate_directory import live_direct_writers

        if live := live_direct_writers(_status_drive_root(ctx), child_task_id, target):
            return (f"⚠️ INTEGRATE_NATIVE_CANCELLED: {child_task_id} was cancelled, but a direct run of its own in its shared "
                    f"folder {target} may still be live ({'; '.join(live)}); nothing was verified or accepted. Decide "
                    "again once custody records its end, or reject.")
    return ""


def _record_child_result_disposition(ctx: ToolContext, payload: Dict[str, Any], rationale: str,
                                     *, success_text: str = "") -> str:
    outcome = _child_disposition_outcome(ctx, payload, rationale)
    if not isinstance(outcome, ToolResult):
        return outcome
    if outcome.code == "OK":
        return success_text or outcome.text
    return _publish_tool_result(ctx, outcome)


def _child_disposition_outcome(ctx: ToolContext, payload: Dict[str, Any], rationale: str) -> str | ToolResult:
    """Bind the exact hash under the child custody lock; the outer tool owns publication."""
    # Name every violated constraint at once; malformed input changes nothing.
    problems = child_result_disposition_violations(payload)
    reason_text = " ".join(str(rationale or "").split())
    if not reason_text:
        problems.append("tree_note text is required as the rationale")
    if problems:
        return ToolResult("error", "TOOL_ARG_ERROR", text=(
            "⚠️ CHILD_RESULT_DISPOSITION_INVALID: " + "; ".join(problems) + ". "
            "Correct example: tree_note(kind='decision', text='<why>', "
            "payload={'type': 'child_result_disposition', 'child_task_id': '<id>', "
            "'disposition': 'integrated'|'irrelevant'|'deferred', "
            "'child_result_sha256': '<the 64-hex sha from [SUBTASK_OUTCOME]/get_task_result>'})."
            " Nothing was recorded (atomic no-op)."))
    normalized = normalize_child_result_disposition_payload(payload)
    if normalized is None:  # unreachable: violations above are the same authority
        return ToolResult("error", "TOOL_ARG_ERROR", "⚠️ CHILD_RESULT_DISPOSITION_INVALID: payload failed normalization.")
    tid = normalized["child_task_id"]
    disposition = normalized["disposition"]
    expected = normalized["child_result_sha256"]

    status_drive_root = _status_drive_root(ctx)
    if not _is_own_child(ctx, status_drive_root, tid):
        return (f"⚠️ CHILD_RESULT_LINEAGE_FORBIDDEN: {tid} is not a direct child of this task; "
                "no disposition was recorded.")
    from ouroboros.task_custody import task_custody_lock
    from ouroboros.tools.task_tree import tree_root_id

    root_task_id = tree_root_id(ctx)
    parent_task_id = str(getattr(ctx, "task_id", "") or "").strip()
    lineage = (root_task_id, parent_task_id, tid)

    def snapshot(after_append: bool = False) -> Dict[str, Any] | ToolResult:
        try:
            result = load_effective_task_result(status_drive_root, tid) or {}
        except OSError:
            result = None
        if (result is not None and (result or not after_append)
                and result.get("child_result_disposition_read_status") != "unavailable"):
            return result
        phase = "readback" if after_append else "before_append"
        detail = ("its decision append was acknowledged, but the exact decision remains unconfirmed. "
                  "Inspect the ledger before issuing another disposition." if after_append else
                  "the prior disposition could not be read; no decision append was attempted.")
        return ToolResult("unavailable", "LEGACY_UNAVAILABLE", f"⚠️ Child {tid}: {detail}",
                          {"disposition_read_phase": phase,
                           "operation_outcome": "unknown" if after_append else "completed_no_effect"})

    def recorded(result: Dict[str, Any]) -> bool:
        return (result.get("child_result_disposition_source") == "task_tree_ledger"
                and result.get("child_result_disposition_sha256") == expected
                and result.get("child_result_disposition") == disposition
                and result.get("child_result_disposition_reason") == reason_text)

    with task_custody_lock(status_drive_root, tid, timeout_sec=0) as locked:
        if not locked:
            return (f"⚠️ CHILD_RESULT_DISPOSITION_BUSY: {tid}'s custody is held (scratch release "
                    "or copy-back); retry the same disposition once it is free. Nothing was recorded.")
        data = snapshot()
        if isinstance(data, ToolResult):
            return data
        if not data:
            return ToolResult("unavailable", "LEGACY_UNAVAILABLE", f"⚠️ CHILD_RESULT_STALE: {tid} has no current result to bind.")
        actual = _child_result_sha256(data)
        if actual != expected:
            return ToolResult("blocked", "LEGACY_BLOCKED", (
                f"⚠️ CHILD_RESULT_STALE: {tid} changed (expected {expected[:12]}, current "
                f"{actual[:12]}); inspect it again and submit the current hash."))
        if _child_disposition_lineage(data) != lineage:
            return (f"⚠️ CHILD_RESULT_LINEAGE_FORBIDDEN: {tid} does not carry the exact "
                    "root/parent lineage required for a tree-ledger disposition.")
        if recorded(data):
            return ToolResult("ok", "OK", f"OK: child {tid} is already marked {disposition} for result {expected[:12]} (idempotent).")

        metadata = getattr(ctx, "task_metadata", None)
        role = str((metadata.get("role") if isinstance(metadata, dict) else "") or getattr(ctx, "role", "") or "")
        append_outcome: dict[str, Any] = {}
        appended = tree_ledger_append(
            root_task_id, "decision", reason_text, task_id=parent_task_id, role=role,
            payload=normalized, allow_child_result_disposition=True, data_root=status_drive_root,
            outcome=append_outcome)
        append_state = append_outcome.get("state")
        if append_state == "invalid":
            return ToolResult(status="error", code="TOOL_ARG_ERROR", text=appended)
        if append_state == "not_written":
            return ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
                f"⚠️ CHILD_RESULT_DISPOSITION_WRITE_FAILED: the ledger could not start writing the decision for {tid}."),
                meta={"operation_outcome": "completed_no_effect", "reason": "append_not_started"})
        if append_state != "confirmed":
            return ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
                f"⚠️ CHILD_RESULT_DISPOSITION_WRITE_FAILED: the decision for {tid} may already be in the "
                "task-tree ledger. Check the child's disposition before repeating it."),
                meta={"operation_outcome": "unknown", "reason": "append_unconfirmed"})

        current = snapshot(after_append=True)
        if isinstance(current, ToolResult):
            return current
        if _child_result_sha256(current) != expected:
            return ToolResult("blocked", "LEGACY_BLOCKED", (
                f"⚠️ CHILD_RESULT_STALE: {tid} changed while its disposition was recorded; "
                "the old row remains audit evidence but does not close the new result."))
        if _child_disposition_lineage(current) != lineage:
            return f"⚠️ CHILD_RESULT_LINEAGE_FORBIDDEN: {tid} lineage changed while its disposition was recorded."
        if not recorded(current):
            return (f"⚠️ CHILD_RESULT_DISPOSITION_WRITE_FAILED: the ledger does not show the requested decision "
                    f"as current for {tid}. Inspect it before issuing another disposition.")
    return ToolResult(status="ok", code="OK", text=f"OK: child {tid} marked {disposition} for result {expected[:12]}.")


def _record_child_result_disposition_batch(ctx: ToolContext, payload: Dict[str, Any], rationale: str) -> str:
    """Record independent exact-hash decisions under the same rules and rationale as the single form."""
    envelope_extra = sorted(set(payload) - {"type", "children"})
    children = payload.get("children")
    if envelope_extra or not isinstance(children, list) or not children:
        return _publish_tool_result(ctx, ToolResult(
            status="error", code="TOOL_ARG_ERROR", text=(
                "⚠️ CHILD_RESULT_DISPOSITION_INVALID: the batch form is exactly "
                "{'type': 'child_result_disposition', 'children': [{'child_task_id', "
                "'disposition', 'child_result_sha256'}, ...]} with a non-empty array"
                + (f" (unknown key(s): {', '.join(envelope_extra)})" if envelope_extra else "")
                + ". Nothing was recorded (atomic no-op)."
            )))
    lines: list[str] = []
    confirmed = unavailable_before = indeterminate_after = unconfirmed_writes = not_started = 0
    for index, entry in enumerate(children):
        if not isinstance(entry, dict):
            lines.append(f"[entry {index}] ⚠️ CHILD_RESULT_DISPOSITION_INVALID: entry must be a JSON object.")
            continue
        single = dict(entry)
        single.setdefault("type", CHILD_RESULT_DISPOSITION_TYPE)
        label = str(entry.get("child_task_id") or f"entry {index}")
        outcome = _child_disposition_outcome(ctx, single, rationale)
        if isinstance(outcome, ToolResult):
            confirmed += outcome.code == "OK"
            unavailable_before += outcome.meta.get("disposition_read_phase") == "before_append"
            indeterminate_after += outcome.meta.get("disposition_read_phase") == "readback"
            unconfirmed_writes += outcome.meta.get("reason") == "append_unconfirmed"
            not_started += outcome.meta.get("reason") == "append_not_started"
        lines.append(f"[{label}] {outcome.text if isinstance(outcome, ToolResult) else outcome}")
    total = len(children)
    details = "\n" + "\n".join(lines)
    gaps = ", ".join(f"{count} {name}" for count, name in (
        (unavailable_before, "unavailable before append"),
        (indeterminate_after, "unconfirmed after append"),
        (unconfirmed_writes, "unconfirmed. Check the ledger before repeating those entries"),
        (not_started, "could not start writing")) if count)
    if unavailable_before or indeterminate_after or unconfirmed_writes:
        # Read gaps keep #5690's typed warning on partial success; an unconfirmed write is never one (#5691).
        if unconfirmed_writes:
            status, code = "unavailable", "LEGACY_UNAVAILABLE"
            meta = {"operation_outcome": "unknown", "reason": "append_unconfirmed",
                    "recorded": confirmed, "unconfirmed": unconfirmed_writes}
        else:
            status, code = ("ok", "LEGACY_WARNING") if confirmed else ("unavailable", "LEGACY_UNAVAILABLE")
            meta = {"operation_outcome": "unknown"} if indeterminate_after else {}
        header = (f"⚠️ CHILD_RESULT_DISPOSITION_PARTIAL: {confirmed}/{total} entries confirmed; {gaps}.")
        return _publish_tool_result(ctx, ToolResult(status=status, code=code, text=header + details, meta=meta))
    if confirmed == total:
        header = f"OK: batch child disposition recorded for {confirmed} child(ren)."
    elif confirmed:
        header = (f"⚠️ CHILD_RESULT_DISPOSITION_PARTIAL: {confirmed}/{total} entries recorded; "
                  "see the remaining entries below.")
    elif not_started:
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
            f"⚠️ CHILD_RESULT_DISPOSITION_WRITE_FAILED: 0/{total} entries confirmed; "
            f"{not_started} could not start writing." + details),
            meta={"reason": "append_not_started", **({"operation_outcome": "completed_no_effect"} if not_started == total else {})}))
    else:
        header = f"⚠️ CHILD_RESULT_DISPOSITION_INVALID: 0/{total} batch entries were recorded."
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=header + details))
    return header + details


def _record_current_child_result_disposition(
    ctx: ToolContext,
    child_task_id: str,
    disposition: str,
    rationale: str,
    *, success_text: str = "",
) -> str:
    """Bind an operation that genuinely consumed or rejected the current result."""

    try:
        tid = validate_task_id(child_task_id)
    except ValueError as exc:
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(f"⚠️ CHILD_RESULT_DISPOSITION_INVALID: {exc}")))
    data = load_effective_task_result(_status_drive_root(ctx), tid) or {}
    if not data:
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(f"⚠️ CHILD_RESULT_STALE: {tid} has no current result to bind.")))
    return _record_child_result_disposition(
        ctx,
        {
            "type": CHILD_RESULT_DISPOSITION_TYPE,
            "child_task_id": tid,
            "disposition": disposition,
            "child_result_sha256": _child_result_sha256(data),
        },
        rationale,
        success_text=success_text,
    )


def _record_child_decision_beacon(ctx: ToolContext, task_id: str, text: str) -> None:
    """Record a parent coordination decision about a child on the task-tree ledger
    (D#7) so the decision is durable + visible across the tree. Best-effort."""
    try:
        from ouroboros.tools.task_tree import tree_root_id

        rid = tree_root_id(ctx)
        if not rid:
            return
        from ouroboros.task_tree_ledger import tree_ledger_append

        meta = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
        role = str(meta.get("role") or getattr(ctx, "role", "") or "")
        tree_ledger_append(rid, "decision", text, task_id=str(task_id or ""), role=role)
    except Exception:
        log.debug("Failed to record child decision beacon for %s", task_id, exc_info=True)


def _is_own_child(ctx: ToolContext, status_drive_root: Path, tid: str, *, root_tree: bool = False) -> bool:
    """True if ``tid`` is a DIRECT child of the CURRENT task (D#7 safety): a parent
    decision may only describe the caller's OWN children, never an unrelated parent's
    join ledger. Resume alone may also select the caller's root tree, using
    stored lineage (a verified current retry's logical root), never a supplied root id. Fail-CLOSED on any error."""
    try:
        from ouroboros.task_status import find_child_tasks

        meta = getattr(ctx, "task_metadata", {}) if isinstance(getattr(ctx, "task_metadata", {}), dict) else {}
        my_id = str(getattr(ctx, "task_id", "") or meta.get("task_id") or "")
        if not my_id or not tid:
            return False
        from ouroboros.tools.control_events import child_resume_tree
        children = find_child_tasks(
            Path(status_drive_root), parent_task_id=my_id,
            root_task_id=child_resume_tree(ctx, status_drive_root, my_id) if root_tree else "",
            exclude_task_id=my_id, materialize_artifacts=False,
        )
        return any(str(c.get("task_id") or c.get("id") or "") == tid for c in children)
    except Exception:
        return False


def _is_delegated_task(ctx: ToolContext) -> bool:
    """Whether the current caller has a delegated-child tool profile."""

    try:
        from ouroboros.tool_access import active_tool_profile

        return active_tool_profile(ctx) in {
            "acting_subagent", "local_readonly_subagent",
        }
    except Exception:
        # Preserve the descendant-only authority even if profile projection
        # itself fails: a delegated lineage marker may narrow this caller but
        # must never widen it to arbitrary task inspection/control.
        metadata = (
            getattr(ctx, "task_metadata", {})
            if isinstance(getattr(ctx, "task_metadata", {}), dict)
            else {}
        )
        constraint = getattr(ctx, "task_constraint", None)
        return (
            str(getattr(constraint, "mode", "") or "") in {
                "acting_subagent", "local_readonly_subagent",
            }
            or str(metadata.get("delegation_role") or "") == "subagent"
        )


def _clip(text: object, limit: int, *, tail: bool = False) -> str:
    """Truncate to ``limit`` chars with an EXPLICIT omission marker so a peek never
    silently drops cognitive content (P1 — no silent horizon cut; the agent can then
    get_task_result the full body if it needs the omitted part)."""
    s = str(text or "")
    if len(s) <= limit:
        return s
    omitted = len(s) - limit
    if tail:
        return f"…(+{omitted} earlier chars omitted — get_task_result for the full body)\n{s[-limit:]}"
    return f"{s[:limit]}…(+{omitted} more chars omitted)"


@completed_local_read
def _peek_task(ctx: ToolContext, task_id: str, view: str = "summary") -> str:
    """Read a child's CURRENT status + latest coordination beacons + result tail (D#7 — the
    parent's 'see intermediate findings' right). A PURE READ: it changes no state. The
    pre-finalization handoff reminder is CHANGE-BASED (it re-surfaces whenever a child's
    status/result changes and is suppressed only by an explicit discard_child_result /
    cancel_task, or by being unchanged since last shown) — peeking neither suppresses nor
    re-triggers it. view: summary | partials | tail."""
    try:
        tid = validate_task_id(task_id)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (peek_task): {exc}"
    v = str(view or "summary").strip().lower()
    status_drive_root = _status_drive_root(ctx)
    if _is_delegated_task(ctx) and not _is_own_child(ctx, status_drive_root, tid):
        return (
            _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(f"⚠️ peek_task: {tid} is not a child of this task — a delegated task "
            "may inspect only its own children.")))
        )
    data = load_effective_task_result(status_drive_root, tid) or {}
    status = str(data.get("status") or "unknown")
    # SSOT cost projection (C2): a missing/unknown cost says "unknown", never a
    # confident $0.00, and an open amount is labelled as the upper bound it is.
    from ouroboros.task_carrier import reader_dispatch
    from ouroboros.cost_projection import cost_display, current_cost
    from ouroboros.project_admission import holds_for_reader

    data = current_cost(data, status_drive_root)
    parts = [
        f"Task {tid} [{status}] cost={cost_display(data)} (peek — NOT absorbed)",
        f"child_result_sha256={_child_result_sha256(data)}",
    ]
    holds = holds_for_reader(data, str(getattr(ctx, "task_id", "") or ""), reader_dispatch=reader_dispatch(ctx))
    parts += [f"{key}=" + json_dumps_utf8(fact, ensure_ascii=False, sort_keys=True) for key, fact in holds.items()]
    # Latest beacons this child posted to the shared ledger (partial_finding / blocker /
    # question / milestone), newest last.
    try:
        from ouroboros.tools.task_tree import tree_root_id
        from ouroboros.task_tree_ledger import tree_ledger_rows

        rid = tree_root_id(ctx)
        if rid:
            rows = [r for r in tree_ledger_rows(rid) if str(r.get("task_id") or "") == tid]
            if v in ("partials", "summary"):
                beacons = [
                    r for r in rows
                    if str(r.get("kind")) in (
                        "partial_finding", "blocker", "question", "milestone",
                        "interface_contract", "review_requested",
                    )
                ]
                if len(beacons) > 8:
                    parts.append(f"  …(+{len(beacons) - 8} older beacon(s) omitted; showing newest 8)")
                for r in beacons[-8:]:
                    detail = ""
                    if str(r.get("kind") or "") == "review_requested":
                        payload = r.get("payload") if isinstance(r.get("payload"), dict) else {}
                        detail = (
                            f" evidence_ref={_clip(payload.get('evidence_ref'), 1000)}"
                            f" evidence_sha256={str(payload.get('evidence_sha256') or '')}"
                        )
                    parts.append(
                        f"  • [{r.get('kind')}] {_clip(r.get('text'), 400)}{detail}"
                    )
    except Exception:
        if v in ("partials", "summary"):
            parts.append("  ⚠️ Latest beacons unavailable: the task tree ledger could not be read.")
        log.debug("peek_task ledger read failed for %s", tid, exc_info=True)
    if v in ("tail", "summary"):
        result = str(data.get("result") or "")
        if result:
            parts.append(f"[PEEK_RESULT_TAIL]\n{_clip(result, 1200, tail=True)}\n[/PEEK_RESULT_TAIL]")
    trace = str(data.get("trace_summary") or "")
    if trace and v == "tail":
        parts.append(f"[PEEK_TRACE]\n{_clip(trace, 800)}\n[/PEEK_TRACE]")
    return "\n".join(parts)


def _discard_child_result(ctx: ToolContext, task_id: str, reason: str) -> str:
    """Explicitly decide to ABANDON a child's result (D#7). This is the EXPLICIT,
    structured signal (P5 — not a parsed-from-prose phrase) that lets the parent finalize
    without that child: it records an exact-hash ``irrelevant`` decision in the shared
    task-tree ledger. A reason is REQUIRED so the abandon is an auditable judgment, not a
    silent loss. The raw child result is not mutated. Lineage-gated to OWN children."""
    try:
        tid = validate_task_id(task_id)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (discard_child_result): {exc}"
    reason_text = _clip(" ".join(str(reason or "").split()), 500)
    if not reason_text:
        return "⚠️ TOOL_ARG_ERROR (discard_child_result): a non-empty reason is required."
    status_drive_root = _status_drive_root(ctx)
    # D#7 safety: a parent may abandon only its OWN child's result.
    if not _is_own_child(ctx, status_drive_root, tid):
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(f"⚠️ discard_child_result: {tid} is not a child of this task — refusing to discard.")))
    return _record_current_child_result_disposition(
        ctx, tid, "irrelevant", reason_text,
        success_text=f"Discarded child result {tid} (reason: {reason_text}). It will not block finalization.",
    )


def _override_delegation_constraint(ctx: ToolContext, constraint_id: str, reason: str, constraint_task_id: str = "") -> str:
    """Explicitly override an unresolved delegation constraint in this task tree."""

    cid = str(constraint_id or "").strip()
    if not cid:
        return "⚠️ TOOL_ARG_ERROR (override_delegation_constraint): constraint_id is required."
    reason_text = _clip(" ".join(str(reason or "").split()), 500)
    if not reason_text:
        return "⚠️ TOOL_ARG_ERROR (override_delegation_constraint): a non-empty reason is required."
    try:
        from ouroboros.tools.task_tree import tree_root_id
        from ouroboros.task_tree_ledger import delegation_constraint_emitters, tree_ledger_append

        rid = tree_root_id(ctx)
        if not rid:
            return _publish_tool_result(ctx, ToolResult(status="unavailable", code="CAPABILITY_UNAVAILABLE", text=("⚠️ override_delegation_constraint: no task-tree scope.")))
        caller = str(getattr(ctx, "task_id", "") or "").strip()
        states = delegation_constraint_emitters(rid, cid)
        requested = str(constraint_task_id or "").strip()
        candidates = states.keys() & {requested} if requested else states.keys()
        eligible = sorted(tid for tid in candidates
                          if caller == rid == tid or _is_own_child(ctx, _status_drive_root(ctx), tid))
        if not caller or (candidates and not eligible):
            return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED",
                text=f"⚠️ override_delegation_constraint: only the parent of the emitter, or the root for its own constraint, may override {cid!r}."))
        if not requested and len(states) > 1:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text=f"Constraint {cid!r} has multiple emitters. Specify constraint_task_id from {', '.join(eligible)}."))
        if not eligible or not states[eligible[0]]:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR",
                text=f"Constraint {cid!r} is not open for the selected emitter."))
        emitter = eligible[0]
        meta = getattr(ctx, "task_metadata", None)
        role = (meta.get("role") if isinstance(meta, dict) else None) or getattr(ctx, "role", "")
        return tree_ledger_append(rid, "decision", f"overrode delegation constraint {cid}: {reason_text}",
            task_id=caller, role=str(role or ""), allow_constraint_override=True,
            payload={"constraint_id": cid, "decision": "overridden", "reason": reason_text, "constraint_task_id": emitter,
                     **({"parent_task_id": caller} if caller != emitter else {})})
    except Exception:
        log.debug("Failed to override delegation constraint %s", cid, exc_info=True)
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=(f"⚠️ override_delegation_constraint: failed to record override for {cid}.")))


def _resume_child_task(ctx: ToolContext, task_id: str, reason: str = "", accept_unknown=None) -> str:
    """Request one held descendant (Q9); the supervisor records the grant or refusal."""
    try:
        tid = validate_task_id(task_id)
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (resume_child_task): {exc}"
    reason_text = _clip(" ".join(str(reason or "").split()), 500)
    status_drive_root = _status_drive_root(ctx)
    own = _is_own_child(ctx, status_drive_root, tid, root_tree=True)
    requester = str(getattr(ctx, "task_id", "") or "")
    if not own:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(
            f"⚠️ resume_child_task: {tid} is not a child of this task — only your own "
            "budget-paused descendants can be selected for continuation.")))
    from ouroboros.tools.control_events import emit_child_resume
    request_id, emitted = emit_child_resume(ctx, {
        "type": "budget_resume_child",
        "task_id": tid,
        "requested_by": requester,
        "reason": reason_text,
        **({"accept_unknown": accept_unknown} if isinstance(accept_unknown, list) and accept_unknown else {}),
        "ts": utc_now_iso(),
    })
    if emitted not in {"live", "deferred"}:
        text = "Submission unconfirmed; it may have landed and was not resent" if emitted == "unconfirmed" else "Not submitted: serialization failed"
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ERROR", text=f"{text} ({request_id}).",
                                                   meta={"request_id": request_id, "submission": emitted}))
    _record_child_decision_beacon(ctx, tid, f"requested continuation of paused child {tid}" + (f": {reason_text}" if reason_text else ""))
    note = "live" if emitted == "live" else "deferred"
    return (
        f"Resume requested for {tid} ({note}, request {request_id}). The supervisor checks this REQUEST against the child's checkpoint, "
        "Stop, deadline, lifetime and budget. A grant removes the child's current_stop and queues the same task ID. "
        "A refusal keeps the hold. Read the child's status with peek_task or get_task_result. If the refusal offers "
        "a choice, your task mailbox receives its acceptable_unknown IDs. Name the IDs you accept and give a reason."
    )


_NO_CLOSE = object()


def _cancel_task(ctx: ToolContext, task_id: str, reason: str = "", stop_action_id: str = "",
                 close_expired: Any = _NO_CLOSE) -> str:
    from supervisor.followup_policy import StopActionConflict
    try:
        tid = validate_task_id(task_id)
        if not isinstance(stop_action_id, str) or len(stop_action_id) > 200:
            raise ValueError("stop_action_id must be a string of at most 200 characters")
    except ValueError as exc:
        return f"⚠️ TOOL_ARG_ERROR (cancel_task): {exc}"
    # The whole stated cause is the record: it rides the intent into custody,
    # the settled ``cancel_origin`` and the receipt. The tree-ledger note and
    # this reply only preview it, and ``_clip`` marks what they leave out.
    reason_text = " ".join(str(reason or "").split())
    reason_preview = _clip(reason_text, 500)
    status_drive_root = _status_drive_root(ctx)
    own = _is_own_child(ctx, status_drive_root, tid)
    if close_expired is not _NO_CLOSE and close_expired is not None:  # null is an unused optional, not a Close
        from ouroboros.parked_deadline import record_parent_close
        from ouroboros.tools.control import _emit_control_event

        words, recorded = record_parent_close(status_drive_root, tid, close_expired, stop_action_id=stop_action_id,
                                              requester=str(getattr(ctx, "task_id", "") or "") if own else "")
        if recorded:  # the durable request survives a lost or coalesced event: the watchdog re-feeds it
            _emit_control_event(ctx, {"type": "cancel_task", "task_id": tid, "requested_task_id": tid,
                                      "reason": "the deadline expired", "ts": utc_now_iso()})
        return words
    # Subagent isolation: a delegated child may cancel only its own children.
    # Project focus does not narrow an ordinary top-level principal; workspace
    # parents keep the same task-control authority as other top-level tasks.
    # A consciousness wake at Observe is narrowed the same way for the same
    # reason: it may stop the work it started, which is the other half of being
    # allowed to start read-only children, but not the owner's own running work.
    from ouroboros.consciousness_authority import is_observe_origin

    if not own and (_is_delegated_task(ctx) or is_observe_origin(getattr(ctx, "task_metadata", {}))):
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=(f"⚠️ cancel_task: {tid} is not a child of this task — a delegated task may only cancel its own children, and a consciousness wake at the Observe level is held to the same rule.")))
    from ouroboros.presence_authority import presence_caller_binding, presence_work_refusal

    if not own and presence_caller_binding(ctx) is not None:
        # A Presence caller stops only its own binding's work or its own tree, and
        # a redirected retry is judged at its effective target too — before any intent.
        from ouroboros.cancel_intents import _validated_single_cancel_target

        refusal = presence_work_refusal(ctx, tid, drive_root=status_drive_root, same_tree=True)
        if not refusal:
            try:
                effective = _validated_single_cancel_target(status_drive_root, tid)
            except Exception:
                effective = tid
            if effective != tid:
                refusal = presence_work_refusal(ctx, effective, drive_root=status_drive_root, same_tree=True)
        if refusal:
            return _publish_tool_result(ctx, ToolResult(status="blocked", code="ACCESS_BLOCKED", text=refusal))
    # Durable cancel intent — the ONE ingress (phase A, owner batch-4 1=A). The
    # canonical status never carries intent: the supervisor's cancellation
    # custody claims this intent, tears the task down, and settles the terminal
    # outcome (writing parent_decision only at that OUTCOME — never here, so a
    # child that finishes before the kill keeps its completed result; completion
    # wins, and discarding a kept result stays a separate explicit action).
    intent: Dict[str, Any] = {}
    # GR6-1 live-ownership check at the ingress: the durable terminal result
    # is persisted BEFORE post-task cognition ends, so a settled STATUS with a
    # live RUNNING row means a worker still spending — the mint must not
    # no-op as ``already_settled`` over it. Worker-side, the queue snapshot is
    # the ownership projection (the live maps belong to the supervisor).
    live_ownership = False
    live_helpers = False
    try:
        from ouroboros.cancel_intents import _validated_single_cancel_target, settled_status
        from ouroboros.task_status import task_has_live_queue_ownership, task_subtree_has_live_queue_rows

        live_ownership = task_has_live_queue_ownership(status_drive_root, tid)
        # This pre-read is only a fail-open liveness hint. request_cancel
        # resolves the target again under the projection lock before minting.
        retry_hint = _validated_single_cancel_target(status_drive_root, tid)
        if retry_hint != tid:
            live_ownership = live_ownership or task_has_live_queue_ownership(
                status_drive_root, retry_hint,
            )
        elif settled_status(status_drive_root, tid):
            # A settled root whose helpers or delegated runs still work is still
            # owned: the owner's Stop cascades over that tree, and so does this one.
            from ouroboros.delegate_custody_current import cascade_work_open

            live_helpers = (task_subtree_has_live_queue_rows(status_drive_root, tid)
                            or cascade_work_open(status_drive_root, tid))
            live_ownership = live_ownership or live_helpers
    except Exception:
        live_ownership = True
        log.debug("cancel_task live-ownership read failed for %s", tid, exc_info=True)
    try:
        from ouroboros.cancel_intents import CancelIntentProjectionCorrupt, request_cancel
        from supervisor.cancel_publication import agent_cancel_origin
        observation = observe_cancellation_target(status_drive_root, tid, include_execution=True,
            request_origin=agent_cancel_origin(status_drive_root, str(getattr(ctx, "task_id", "") or ""), reason_text))
        intent = request_cancel(
            status_drive_root,
            tid,
            reason=reason_text,
            source="agent_tool",
            requested_by=str(getattr(ctx, "task_id", "") or "") if own else "",
            allow_settled_target=live_ownership,
            observation=observation,
            stop_action_id=stop_action_id,
        )
    except StopActionConflict as exc:
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="STOP_ACTION_CONFLICT",
            text=f"⚠️ STOP_ACTION_CONFLICT: {exc}; nothing was changed.",
            meta={"operation_outcome": "completed_no_effect"}))
    except CancelIntentProjectionCorrupt:
        # GR4-8: a corrupt projection is not a transient — "retry" cannot
        # succeed until the file is repaired. The malformed file was preserved
        # (never overwritten) and a projection_corrupt_refused forensic row was
        # recorded in logs/supervisor.jsonl.
        log.error("cancel_task refused for %s: intent projection corrupt", tid)
        return (
            f"⚠️ CANCEL_INTENT_PROJECTION_CORRUPT: the cancel-intent projection "
            f"(state/cancel_intents.json) is corrupt; nothing was cancelled for {tid} "
            "and retrying cannot succeed until the file is repaired. The malformed "
            "file was preserved (no overwrite) and a projection_corrupt_refused "
            "forensic row was recorded in logs/supervisor.jsonl."
        )
    except Exception:
        log.debug("Failed to record durable cancel intent for %s", tid, exc_info=True)
        return (
            f"⚠️ CANCEL_INTENT_WRITE_FAILED: durable cancel intent for {tid} could not "
            "be recorded; nothing was cancelled. Retry, or report the failure."
        )
    observation["matches_cancel_target"] = observation.get("observed_task_id") == str(intent.get("task_id") or tid)
    observed_note = ("\n[OBSERVED_TARGET]\n" + json.dumps(observation, ensure_ascii=False)
                     + "\n[/OBSERVED_TARGET]\nThese source observations are separate from the caller's reason; "
                     "missing or stale facts do not prove that no work or spending occurred.")
    if intent.get("already_settled"):
        # Completion wins (owner 4=A): nothing to tear down, and minting an intent
        # for a settled task would show a false "Cancelling…" state on a finished
        # card until the watchdog cleaned it up.
        return (
            f"Nothing to cancel: {tid} had already finished ({intent.get('status')}). "
            "Its result is preserved — use discard_child_result if you want to drop it." + observed_note
        )
    helpers_note = ""
    if live_helpers and str(intent.get("task_id") or tid) == tid:
        # The tool's request names no scope, so an exact retry replays it whatever the
        # helpers did since; the host records the shape it runs, as a cascade records
        # its own (widen-only), and custody's cascade stops the live members.
        from ouroboros.cancel_intents import SCOPE_CASCADE, mark_intent_scope

        try:
            widened = mark_intent_scope(status_drive_root, tid, SCOPE_CASCADE) or intent.get("scope") == SCOPE_CASCADE
        except Exception:
            widened = False
            log.warning("cancel_task could not extend %s to its live helpers", tid, exc_info=True)
        helpers_note = (" It had already finished: its result stays and its still-running helpers and external runs"
                        " stop with it." if widened else " Its still-running helpers and external runs could not be"
                        " added to this Stop; they may keep running.")
    if own:
        _record_child_decision_beacon(
            ctx, tid,
            f"requested cancellation of child {tid}" + (f": {reason_preview}" if reason_preview else ""),
        )
    # Emit live so the supervisor processes the cancellation within one loop tick;
    # the durable intent survives a lost event (the supervisor watchdog re-feeds it).
    from ouroboros.tools.control import _emit_control_event

    physical_task_id = str(intent.get("task_id") or tid)
    emitted = _emit_control_event(ctx, {
        "type": "cancel_task",
        "task_id": physical_task_id,
        "requested_task_id": tid,
        "reason": reason_text,
        "ts": utc_now_iso(),
    })
    note = " (live)" if emitted == "live" else " (deferred to round end)"
    already = (" (same Stop action replayed)" if intent.get("stop_action_replayed") else
               " (existing cancellation custody retained)" if intent.get("already_requested") else "")
    return (
        f"Cancel requested: {tid}{(' — ' + reason_preview) if reason_preview else ''}{note}{already}.{helpers_note} "
        "cancel_state=pending until the supervisor confirms teardown; a child that "
        "already finished keeps its completed result (use discard_child_result to drop it)." + observed_note
    )


def get_tools() -> list[ToolEntry]:
    return [
        ToolEntry("resume_child_task", {
            "name": "resume_child_task",
            "description": "Select ONE held task. After the owner resumes your root, a root may select any of its "
                           "descendants and an intermediate parent its own direct children; a running root (or its "
                           "retry) may also select its own helper held only by an ordinary application stop, even "
                           "after waking from sleep. The task id stays the same. No automatic resume or fan-out: name "
                           "each child you still need, with a reason. The supervisor checks money, Stop/cancel intent, "
                           "deadline and finite lifetime as the owner's Resume does; the typed outcome is a "
                           "budget_resume_child_outcome event. A held child reads status scheduled with a current_stop "
                           "whose door is this tool. A grant removes only that stop; peek_task names any remaining "
                           "project_admission_hold. Cancelled, completed or otherwise-stopped children never revive; "
                           "one under a still-paused root is refused. A later voluntary cold sleep checks the original "
                           "selection without resending it.",
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string"},
                "reason": {"type": "string", "default": "", "description": "Why this child is still needed (recorded)."},
                "accept_unknown": {"type": "array", "items": {"type": "string"},
                                   "description": "Copy acceptable_unknown IDs from the refusal in your task mailbox. Give a reason. "
                                                  "The start may still run and spend money. Its request becomes lookup-only."},
            }, "required": ["task_id"]},
        }, _resume_child_task),
        ToolEntry("cancel_task", {
            "name": "cancel_task",
            "description": "Request cancellation of a running/scheduled task by ID (durable intent; "
                           "the supervisor confirms teardown and settles the outcome — the child shows "
                           "cancel_state=pending until then). A child that already finished keeps its "
                           "completed result: cancel means 'stop spending', not 'discard the result' "
                           "(use discard_child_result for that). Delegated children may target only "
                           "their own children. Give a short reason — it is recorded on the shared "
                           "task-tree ledger, so a stopped child is an auditable decision, not a "
                           "silent disappearance. An exact close_expired offer closes only that saved park of your own "
                           "direct child; it never becomes an ordinary Stop if the offer changed.",
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string"},
                "reason": {"type": "string", "default": "", "description": "Why you are stopping it (recorded for the tree + review)."},
                "stop_action_id": {"type": "string", "maxLength": 200, "description": "Stable ID for this Stop action: reuse after an uncertain response; use a new ID for a later intended Stop. Omission preserves legacy behavior without exact-retry deduplication."},
                "close_expired": {"type": "string", "description": "Exact offer from the host's deadline reminder, for that saved Pause alone. Omitted, the call asks for an ordinary Stop."},
            }, "required": ["task_id"]},
        }, _cancel_task),
        ToolEntry("peek_task", {
            "name": "peek_task",
            "description": "Look at a child task's CURRENT status (with the current_stop that holds it, if any), "
                           "its latest coordination beacons "
                           "(partial_finding/blocker/question/milestone) and a tail of its result — "
                           "a PURE READ. Use this to check intermediate findings or decide whether to keep "
                           "waiting / steer / cancel, without committing to a finalization decision. It "
                           "changes no state: reading records no decision about the child's result.",
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string"},
                "view": {"type": "string", "enum": ["summary", "partials", "tail"], "default": "summary",
                         "description": "summary = status+beacons+result tail; partials = beacons only; tail = result+trace tail."},
            }, "required": ["task_id"]},
        }, _peek_task),
        ToolEntry("discard_child_result", {
            "name": "discard_child_result",
            "description": "Explicitly decide to finalize WITHOUT a child's result (abandon it on purpose). "
                           "Requires a reason. This is the structured way to drop a child you no longer need "
                           "so it stops being flagged before you finalize — use it instead of just ignoring "
                           "the child, so the abandon is a logged judgment rather than a silent loss.",
            "parameters": {"type": "object", "properties": {
                "task_id": {"type": "string"},
                "reason": {"type": "string", "description": "Why this child's result is not needed."},
            }, "required": ["task_id", "reason"]},
        }, _discard_child_result),
        ToolEntry("override_delegation_constraint", {
            "name": "override_delegation_constraint",
            "description": "Release a direct child's delegation_constraint, or your own if you are the root. Requires a reason and records a decision for future admissions.",
            "parameters": {"type": "object", "properties": {
                "constraint_id": {"type": "string"},
                "constraint_task_id": {"type": "string", "description": "Emitting task ID when authors reuse a constraint_id."},
                "reason": {"type": "string", "description": "Why overriding this constraint is correct."},
            }, "required": ["constraint_id", "reason"]},
        }, _override_delegation_constraint),
    ]
