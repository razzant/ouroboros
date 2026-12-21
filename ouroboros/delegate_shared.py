"""Shared nanny-verb helpers: the typed refusal, the custody-rooted emit, and
run-ownership resolution.

Extracted from ``ouroboros/tools/delegate.py`` to break the import cycle the
delegate split left behind: ``delegate_interactions`` imported these three
helpers back from the facade (``tools/delegate`` → ``delegate_interactions`` →
``tools/delegate``), and the house seam pattern is one-way — an extracted
module never imports the facade back. ``tools.delegate`` re-exports all three,
so every existing reference and monkeypatch target keeps the same objects.

This module also owns the external-executor family's RESULT ENVELOPE. Inside the
family (``delegate_start``/``delegate_wait``/``delegate_cancel``/
``delegate_answer``/``delegate_message``, their producers and their host
consumers) a result is a native ``ToolResult``; only the five registered entries
project it back to the ``str`` handler ABI. The envelope is two additive JSON keys — ``ok`` and
``host_code`` — written beside the domain payload, never instead of it: the
domain ``reason`` keeps its own name and its own vocabulary, and nothing here
renames it into ``ToolResult.code``.
"""

from __future__ import annotations

import json
import logging
import pathlib
from dataclasses import dataclass, field
from typing import Any, Dict, Mapping, Optional, Tuple

from ouroboros import delegate_custody as custody
from ouroboros.delegate_custody import RunCustody as _RunCustody
from ouroboros.tools.registry import ToolContext
from ouroboros.store import StoreError
from ouroboros.tools.tool_result import (
    TOOL_CODE_SPECS,
    ToolResult,
    _publish_tool_result,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class SubagentSelectionError(ValueError):
    """Typed scheduling/start refusal, safe to project directly to a tool result."""

    code: str
    detail: str
    facts: Mapping[str, Any] = field(default_factory=dict)  # typed refusal facts, e.g. per-entry results

    def __str__(self) -> str:
        return f"{self.code}: {self.detail}"


# The two host classes the owner's rule leaves for this family (ARCHITECTURE
# §"Tool capability and execution": a refusal is recorded as a refusal, and a
# refused steer/refusal does not degrade the execution axis). A SUBSTRATE
# refusal — the daemon, the engine, custody or the run itself said no — is
# recorded and never degrading (`_outcome_tool_errors._POLICY_DENIAL_STATUSES`
# holds `tool_reported_failure`). An AGENT fault — the call itself was
# malformed or self-contradictory — degrades the execution axis. Neither is
# `TOOL_TIMEOUT` (nothing here timed out) nor `TOOL_ERROR` (which would hide
# which of the two this was).
SUBSTRATE_REFUSAL_CODE = "TOOL_REPORTED_FAILURE"
AGENT_FAULT_CODE = "TOOL_ARG_ERROR"

# The EXACT domain reasons whose refusal is the caller's own defect: a missing or
# empty required argument, two selectors that contradict each other, an answer
# row that is not an answer, a turn bound to one actor asking for another. Every
# other reason — including every engine/daemon code that arrives through
# `ClaudexorUnavailable` and every custody verdict — defaults to the substrate
# class, which is the safe direction: a reason nobody has classified yet is
# recorded honestly instead of being blamed on the agent.
_AGENT_FAULT_REASONS = frozenset({
    "answer_row_empty",
    "answer_row_invalid",
    "answers_required",
    "api_actor_requires_schedule_subagent",
    "checkpoint_requires_time_and_reason",
    "configured_actor_resource_mismatch",
    "configured_actor_route_mismatch",
    "empty_prompt",
    # The engine's typed rejection of a live message whose message_id was
    # replayed with DIFFERENT text: the caller reused an invocation identity.
    "idempotency_conflict",
    "input_files_invalid",
    "input_files_readonly_only",
    "knowledge_notes_invalid",
    "message_text_required",
    "message_frame_conflict",
    "reply_to_mismatch",
    "missing_interaction_id",
    "missing_run_id",
    "payload_binding_mismatch",
    "payload_selector_incomplete",
    "payload_selector_unresolved",
    # Persistent beside continue_from (a continuation keeps its run's mode), an explicit effort or plan mode, and
    # words that are not my human's. A row's own lock stays a substrate refusal.
    "persistent_continuation_conflict",
    "persistent_selector_conflict",
    "persistent_words_unverified",
    "retry_prompt_mismatch",
    "retry_selector_conflict",
    "run_selector_conflict",
    "selector_on_retry",
    "sleep_mode_refused",
    "source_response_invalid",
    "source_response_not_required",
    "subagent_selection_required",
    "subagent_selector_conflict",
    "unknown_subagent_id",
    "unsupported_root",
})


def refusal_host_code(reason: str) -> str:
    """The host class of one domain refusal reason. Exact keys, safe default."""
    return AGENT_FAULT_CODE if str(reason or "") in _AGENT_FAULT_REASONS else SUBSTRATE_REFUSAL_CODE


def delegate_result(payload: Mapping[str, Any], *,
                    meta: Optional[Mapping[str, Any]] = None) -> ToolResult:
    """Render one external-executor payload as its native result.

    The payload's own envelope keys ARE the classification: ``ok: false`` marks a
    refusal and ``host_code`` names its class. A payload without them is an
    ordinary observation and stays ``OK`` — a terminal run that FAILED is still a
    successful observation of an unsuccessful leaf, which is the distinction this
    whole envelope exists to keep.
    """
    code = "OK"
    if payload.get("ok") is False:
        code = str(payload.get("host_code") or "")
        if code not in TOOL_CODE_SPECS:
            code = SUBSTRATE_REFUSAL_CODE
    return ToolResult(
        status=TOOL_CODE_SPECS[code].status,
        code=code,
        text=json.dumps(dict(payload), ensure_ascii=False, indent=2),
        meta=dict(meta or {}),
    )


def delegate_payload(result: ToolResult) -> Dict[str, Any]:
    """The JSON object one native family result carries.

    Every producer here renders a JSON OBJECT, so this is a READ of the
    producer's own payload rather than a parse of untrusted text: a consumer that
    silently fell back to ``{}`` would ship an undecorated start receipt or an
    unacknowledgeable wake instead of failing where the contract actually broke.
    """
    payload = json.loads(result.text)
    if not isinstance(payload, dict):
        raise TypeError("delegate result text is not a JSON object")
    return payload


def publish_delegate_result(ctx: Any, result: ToolResult) -> str:
    """The family's ONE public boundary: publish the native result, return its text."""
    from ouroboros.delegate_progress import message_journal_receipt

    result = message_journal_receipt(ctx, result)
    return _publish_tool_result(ctx, result)


def _fail(tool: str, code: str, detail: str, **extra: Any) -> ToolResult:
    if tool == "delegate_start" and "engine_pool" not in extra:
        from ouroboros.engine_facts import engine_pool_line  # a refused start states the engine and pool facts

        extra["engine_pool"] = engine_pool_line()
    payload = {
        "status": "refused", "ok": False, "tool": tool, "reason": code,
        "host_code": refusal_host_code(code), "detail": detail, **extra,
    }
    return delegate_result(payload)


# The typed facts a refused snapshot provision may carry; the same keys ride the
# refusal payload, the $0 terminal, the availability row and the START_FAILED row.
# ``workspace_unprepared`` is the producer's own word that a definitely unrun start failed
# while the host prepared the folder its run works in (its validation, hold, registration
# or private copy); ``inputs_unprepared`` that it failed while the host prepared that start's
# inputs (``delegate_readonly_inputs.start_inputs``: their selection, copies or staging). A
# refused child's notice reads them, the folder's first (``agent_dispatch.executor_blocked_outcome``).
REFUSAL_FACT_KEYS = ("cause", "holder", "waited_sec", "retryable", "retry_hint", "input_files",
                     "workspace_unprepared", "inputs_unprepared", "claim_resolution")


def _emit(ctx: ToolContext, kind: str, payload: Dict[str, Any]) -> bool:
    return custody.emit(custody.custody_root(ctx), kind, {
        "task_id": str(getattr(ctx, "task_id", "") or ""), **payload,
    })


_UNKNOWN_RUN_HINT = ("The run may belong to a different drive or the id may be mistyped; get_task_result(<task_id>) "
                     "is the ownership-free way to read another task's delegated-run outcome.")


def task_id_read_hint(ctx: ToolContext, run_id: str) -> str:
    """For an id with no run custody: the exact read when it is a task on the caller's status root that
    get_task_result answers and the caller may call it (``arg_feedback.repair_call_available``), else ``""``.
    A store that cannot be read leaves the kind unknown, never the refusal itself."""
    from ouroboros.promotion_intent import promotion_intent_notice
    from ouroboros.store import StoreError
    from ouroboros.task_status import load_effective_task_result
    from ouroboros.tools.arg_feedback import repair_call_available
    from ouroboros.tools.control_task_results import _status_root

    try:
        record = (load_effective_task_result(_status_root(ctx), run_id, materialize_artifacts=False)
                  if run_id and repair_call_available(ctx, "get_task_result") else {})
    except (ValueError, OSError, StoreError):
        return ""
    return (f"That id names a task, not a delegated run: get_task_result(task_id={run_id!r}) reads it."
            if record and not promotion_intent_notice(run_id, record) else "")


def _owned_run(ctx: ToolContext, tool: str, run_id: str) -> Tuple[Optional[ToolResult], Optional[_RunCustody]]:
    """Resolve custody for a run, or return a typed refusal payload.

    The daemon bearer token grants the ENTIRE Claudexor API, so a run id is not a
    capability the way a file descriptor is — anything that can name a run can reach it,
    read it, or CANCEL it, and cancelling a reviewer destroys the verdict that was the
    point of running it. Ownership is therefore replayed from the durable start row:
    a restarted worker keeps its runs, and an id with NO durable record is UNKNOWN
    (refused as unresolvable), which is a different fact from a run that demonstrably
    belongs to someone else.
    """
    status, entry = custody.lookup(custody.custody_root(ctx), str(getattr(ctx, "task_id", "") or ""), run_id)
    if status == custody.UNKNOWN:
        return _fail(tool, "run_ownership_unknown",
                     "No durable record of that run id exists on this drive, so ownership "
                     "cannot be established. Unknown ownership is refused, not waved through.",
                     run_id=run_id, hint=task_id_read_hint(ctx, run_id) or _UNKNOWN_RUN_HINT), None
    if status == custody.FOREIGN:
        # The refusal stays a refusal; the additive facts give the caller the
        # two things it needs to stop being stuck — the run is over, and whom
        # to ask (get_task_result(owner_task_id) is the legitimate cross-task
        # read that already carries the delegated_runs_* counters).
        return _fail(tool, "run_not_owned",
                     "That run belongs to another task. Live control belongs to its starter; "
                     "completed-result access also permits a host-confirmed retry successor.",
                     run_id=run_id,
                     owner_task_id=str(getattr(entry, "task_id", "") or ""),
                     run_settled=bool(getattr(entry, "settled", False)),
                     run_terminal_state=str(getattr(entry, "terminal_state", "") or "")), None
    return None, entry


def message_run(ctx: ToolContext, tool: str, run_id: str):
    """Context-only reach: starter, ancestors and durable same-tree tasks.

    Unlike forward_to_worker, the independent-root roster is not a door into
    another root's executor. This resolver is never used for lifecycle control.
    """
    from ouroboros.install_identity import require_owned_root, StoreForeign
    from ouroboros.peer_roster import durable_descendant_of, peer_relation_to
    from ouroboros.task_status import load_effective_task_result

    root = custody.custody_root(ctx)
    sender = str(getattr(ctx, "task_id", "") or "")
    try:
        require_owned_root(root)
        require_owned_root(ctx.drive_root)
        status, entry = custody.lookup(root, sender, run_id)
        if status == custody.UNKNOWN or entry is None:
            hint = task_id_read_hint(ctx, run_id)
            return _fail(tool, "run_ownership_unknown", "No durable run custody is available.", run_id=run_id,
                         **({"hint": hint} if hint else {})), None, ""
        target = load_effective_task_result(root, entry.task_id) or {}
        for key in ("child_drive_root", "headless_child_drive_root", "drive_root"):
            if target.get(key):
                require_owned_root(pathlib.Path(target[key]))
        if status == custody.OWNED:
            return None, entry, "starter"
        own = load_effective_task_result(root, sender) if sender else {}
        if target and own:
            # Resolve the same reach facts as task mail; only host-stored lineage
            # supplies peer provenance, never anything in the sender's text.
            relation = peer_relation_to(root, sender, own, entry.task_id, target)
            if durable_descendant_of(root, entry.task_id, target, sender):
                relation = "ancestor"
            target_root = str(target.get("root_task_id") or (entry.task_id if not target.get("parent_task_id") else ""))
            own_root = str(own.get("root_task_id") or (sender if not own.get("parent_task_id") else ""))
            if relation and target_root and target_root == own_root and (
                    not entry.root_task_id or entry.root_task_id == target_root):
                return None, entry, relation
        return _fail(tool, "run_not_owned", "Messages require an ancestor or a task in the same durable tree.",
                     run_id=run_id, owner_task_id=entry.task_id), None, ""
    except StoreForeign as exc:
        return _fail(tool, "foreign_install_root", str(exc), run_id=run_id), None, ""
    except (OSError, ValueError, StoreError) as exc:
        return _fail(tool, "run_ownership_unknown", str(exc), run_id=run_id), None, ""


def _retry_lineage(task_id: str, row: Mapping[str, Any]) -> Dict[str, Any]:
    from ouroboros.task_results import resolve_task_lineage

    return resolve_task_lineage(task_id, **{
        key: row.get(key) for key in (
            "metadata", "root_task_id", "parent_task_id", "delegation_role",
            "original_task_id", "timeout_retry_from")})


def confirmed_retry_successor(task_id, row, load):
    """One reciprocal physical retry edge, with no claim about live ownership."""
    successor = str(row.get("superseded_by") or "")
    if not successor or successor == task_id or row.get("retry_task_id") != successor:
        return ""
    nxt = load(successor) or {}
    shape, target = _retry_lineage(task_id, row), _retry_lineage(successor, nxt)
    return successor if (
        shape["is_root_task"] and target["is_root_task"] and shape["root_task_id"] == target["root_task_id"]
        and all(nxt.get(key) == task_id for key in ("supersedes_task_id", "original_task_id", "timeout_retry_from"))
    ) else ""


def _confirmed_retry_chain(drive: Any, starter: str, reader: str, *,
                           distinguish_unreadable: bool = False) -> Optional[Tuple[str, ...]]:
    """Host result edges plus the worker-visible physical-ownership projection.

    Retry publication follows kill+join in task_reaper. Neither a shared root
    nor a task-authored predecessor is an edge. Read the whole root chain so a
    run started by an intermediate attempt has the same custody as the first.
    Queue-local supervisor globals are not available authority in a worker.

    Returns the chain's task ids, or ``()`` unless every link is recorded and the
    reader is the chain's leaf and its only pending/running attempt in a fresh
    queue snapshot. ``distinguish_unreadable`` returns ``None`` when a read fails
    or the queue has no fresh observation; malformed or conflicting records
    still return ``()``. Neither gives permission.
    """
    from ouroboros.task_results import load_task_result, _TRULY_TERMINAL_STATUSES
    from ouroboros.task_status import _load_queue_snapshot, queue_snapshot_observation

    try:
        start = load_task_result(drive, starter, strict=True) or {}
        shape = _retry_lineage(starter, start)
        if not shape["is_root_task"]:
            return ()
        root = str(shape["root_task_id"])
        current, chain = root, {}
        while current not in chain:
            row = load_task_result(drive, current, strict=True) or {}
            lineage = _retry_lineage(current, row)
            if not row or not lineage["is_root_task"] or lineage["root_task_id"] != root:
                return ()
            chain[current] = row
            successor = str(row.get("superseded_by") or "")
            retry = str(row.get("retry_task_id") or "")
            if not successor and retry in {"", current}:
                break  # same-id recovery is not a new-id edge
            if row.get("status") not in {"interrupted", *_TRULY_TERMINAL_STATUSES}:
                return ()
            successor = confirmed_retry_successor(current, row, lambda tid: load_task_result(drive, tid, strict=True))
            if not successor:
                return ()
            current = successor
        else:
            return ()  # cycle
        if current != reader or starter not in chain or starter == reader:
            return ()
        snapshot = _load_queue_snapshot(pathlib.Path(drive))
        if not queue_snapshot_observation(snapshot)["fresh"]:
            return None if distinguish_unreadable else ()
        active = []
        for bucket in ("pending", "running"):
            rows = snapshot.get(bucket)
            if not isinstance(rows, list):
                return ()
            for row in rows:
                if not isinstance(row, dict):
                    return ()
                tid = str(row.get("id") or row.get("task_id") or "")
                task = row.get("task")
                if not tid or not isinstance(task, dict):
                    return ()
                live = _retry_lineage(tid, task)
                if tid in chain:
                    # Any old pending/running attempt defeats quiescence. The
                    # surviving row must independently describe this retry.
                    if (tid != reader or not live["is_retry_root_attempt"]
                            or live["root_task_id"] != root
                            or live["original_task_id"] != chain[reader].get("original_task_id")):
                        return ()
                    active.append(tid)
                elif (live["root_task_id"] == root and not live["parent_task_id"]
                      and live["delegation_role"] != "subagent"):
                    return ()  # ambiguous live attempt outside the chain
        return tuple(chain) if active == [reader] else ()
    except (OSError, StoreError):
        return None if distinguish_unreadable else ()
    except (ValueError, TypeError, KeyError):
        return ()


def retry_result_status(ctx: ToolContext, drive: Any, run_id: str, *,
                        state: Optional[Mapping[str, _RunCustody]] = None,
                        require_readable: bool = False,
                        ) -> Tuple[str, Optional[_RunCustody], str]:
    """Additional authority for a completed product, never starter/live control.

    Refresh from durable custody, or reuse one read-side audit snapshot.
    CLOSED_ABSENT and panel-owned runs do not prove a task work product;
    a failed/cancelled terminal result does.
    Existing tool/file profile guards and materializer target guards still apply.
    ``require_readable`` raises on a failed custody probe so an explicit reader
    can distinguish an evidence gap from a readable miss.
    """
    from ouroboros.delegate_custody_current import run

    reader = str(getattr(ctx, "task_id", "") or "")
    if custody.custody_log_unreadable(drive):
        if require_readable:
            from ouroboros.store import StoreError

            raise StoreError("Custody store unreadable on retry result lookup.")
        return custody.UNKNOWN, None, ""
    entry = state.get(str(run_id or "")) if state is not None else run(drive, str(run_id or ""))
    if entry is None:
        return custody.UNKNOWN, None, ""
    if reader and reader == entry.task_id:
        return custody.OWNED, entry, ""
    if (reader and entry.task_id and not entry.review_owned  # the observed terminal, not money (#1969)
            and entry.terminal_state in custody.TERMINAL_STATES):
        chain = _confirmed_retry_chain(drive, entry.task_id, reader, distinguish_unreadable=True)
        if chain is None:
            return custody.UNKNOWN, entry, ""
        if chain:
            return custody.OWNED, entry, entry.task_id
    return custody.FOREIGN, entry, ""


def orphan_disposition_status(
    ctx: ToolContext, drive: Any, run_id: str, *,
    state: Optional[Mapping[str, _RunCustody]] = None,
) -> Tuple[str, Optional[_RunCustody], str]:
    """Custody for a DISPOSITION, with retry and orphan result authority.

    An obligation is held by the run's durable rows, not by the task that
    created them. Its starter or confirmed retry successor may decide its
    completed captured patch. Once the starter is terminal, a live TOP-LEVEL task may
    apply or reject the orphan; every apply-path guard still runs unchanged
    (recorded-target match, protected paths, proven drift, the whole-payload
    CAS), and the PATCH_DISPOSED row records who wrote it.

    ``_owned_run`` remains the starter/live-control fact. Successor wait uses
    a separate terminal-result branch, never live supervision or control.
    Mutators omit ``state`` and repeat this fresh check under their run lock;
    capture readers may share the existing read-side audit snapshot.

    Returns ``(status, entry, orphan_of)``, where ``orphan_of`` is the terminal
    owner's task id when the upgrade applied and "" otherwise.
    """
    from ouroboros.delegate_terminal import _task_is_terminal
    from ouroboros.tool_access import _TOP_LEVEL_PRINCIPAL_PROFILES, active_tool_profile

    reader = str(getattr(ctx, "task_id", "") or "")
    if custody.custody_log_unreadable(drive):
        return custody.UNKNOWN, None, ""
    if state is None:
        from ouroboros.delegate_custody_current import run

        found = run(drive, str(run_id or ""))  # the one row this call names, as a state mapping
        state = {} if found is None else {str(run_id or ""): found}
    durable = state.get(str(run_id or ""))
    if durable is not None:
        custody._CUSTODY[str(run_id)] = durable
    status, entry = custody.lookup(drive, reader, run_id)
    if reader:
        # A dead worker's late call must not race the admitted successor. Same
        # id recovery keeps authority; orphan recovery cannot revive a superseded caller.
        from ouroboros.task_results import load_task_result

        try:
            row = load_task_result(drive, reader, strict=True) or {}
            successor = str(row.get("superseded_by") or "")
            if successor and successor != reader and row.get("retry_task_id") == successor:
                nxt = load_task_result(drive, successor, strict=True) or {}
                if all(nxt.get(key) == reader for key in (
                        "supersedes_task_id", "original_task_id", "timeout_retry_from")):
                    return custody.FOREIGN, entry, ""
        except (OSError, ValueError, TypeError, StoreError):
            return custody.UNKNOWN, entry, ""
    if status == custody.FOREIGN:
        retry_status, retry_entry, predecessor = retry_result_status(ctx, drive, run_id, state=state)
        if retry_status == custody.OWNED and predecessor:
            # A successor is not an orphan aggregator: keep exact target rules.
            return retry_status, retry_entry, ""
    if (status == custody.FOREIGN and entry is not None and not entry.patch_disposed
            and (entry.settled or entry.terminal_state in custody.TERMINAL_STATES)  # execution ended (#1969)
            and str(active_tool_profile(ctx)) in _TOP_LEVEL_PRINCIPAL_PROFILES
            and _task_is_terminal(drive, entry.task_id)):
        return custody.OWNED, entry, str(entry.task_id or "")
    return status, entry, ""


def orphan_apply_target_ok(target: Any, active_root: Any) -> bool:
    """Target geometry for a terminal owner's orphan, never write authority.

    The recorded target may equal the active folder or lie inside configured
    projects/worktrees roots, regardless of its creator. Own/retry keep equality
    at their callers. Apply separately rechecks current write/Presence/body rights
    through ``workspace_copies.copy_apply_refusal``; this predicate grants none.
    """
    from ouroboros.config import get_subagent_projects_root, get_subagent_worktree_root
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.tool_access import path_is_relative_to

    try:
        target_path = pathlib.Path(str(target or "")).expanduser().resolve(strict=False)
        root_path = pathlib.Path(str(active_root or "")).expanduser().resolve(strict=False)
    except (OSError, ValueError):
        return False
    if not str(target or "").strip() or not str(active_root or "").strip():
        return False
    if target_path == root_path:
        return True

    def inside(root) -> bool:
        try:
            return path_is_relative_to(target_path, pathlib.Path(root()).expanduser().resolve(strict=False))
        except WorkRootUnavailable:  # an undecided default root contains nothing
            return False

    return any(inside(root) for root in (get_subagent_projects_root, get_subagent_worktree_root))


def orphan_capture_read_target(
    ctx: ToolContext, candidate: Any, *,
    snapshot: Optional[Mapping[str, Any]] = None,
) -> Optional[pathlib.Path]:
    """READ anchor for a confirmed retry's product or terminal owner's orphan.

    ``artifacts.delegated_capture_read_target`` rebinds ``artifact_store``
    reads for the caller's OWN ``delegated_runs/`` prefix only, so the task the
    orphan rule already authorizes to APPLY a foreign capture could not READ
    it: the sanctioned recovery root got ``outside selected root=artifact_store``
    twice on the very patch it was told to dispose. Authority is not widened
    here: the same result authority permits the read. Retry evidence remains
    readable after disposition, while the ordinary orphan rule is unchanged.

    Resolution is by PATH SHAPE first: a candidate must sit under
    ``<canonical data root>/task_results/artifacts/<owner_tid>/delegated_runs/
    <capture>/``. Everything else returns before custody is touched, so a plain
    refusal never pays for a custody read. Candidate rows come from a SHARED
    ``delegate_terminal.custody_audit_snapshot``, or one owner-task selection.
    The later ownership lookup still refreshes the matching named row.
    """
    from ouroboros.artifacts import DELEGATED_CAPTURE_PREFIX
    from ouroboros.headless import ARTIFACTS_DIR
    from ouroboros.tool_access import canonical_data_root, path_is_relative_to

    try:
        resolved = pathlib.Path(candidate).expanduser().resolve(strict=False)
        artifacts_root = (pathlib.Path(canonical_data_root(ctx)) / ARTIFACTS_DIR).resolve(strict=False)
        parts = resolved.relative_to(artifacts_root).parts
    except (OSError, TypeError, ValueError):
        return None
    if len(parts) < 3 or parts[1] != DELEGATED_CAPTURE_PREFIX:
        return None
    owner_tid, capture_name = parts[0], parts[2]
    if not owner_tid or owner_tid == str(getattr(ctx, "task_id", "") or ""):
        return None  # the caller's OWN prefix is delegated_capture_read_target's job
    drive = custody.custody_root(ctx)
    state = (snapshot or {}).get("state")
    # Successor evidence remains readable after disposition; the ordinary
    # orphan door still requires an undisposed patch through its own predicate.
    if state is None:
        from ouroboros.delegate_custody_current import runs as current_runs

        state = current_runs(drive, "task_id=?", (owner_tid,))
    rows = state.values()
    for row in rows:
        if str(row.task_id or "") != owner_tid:
            continue
        cap_dir = custody.delegated_capture_dir(drive, row.task_id, custody.capture_key(row))
        if cap_dir.name != capture_name or not path_is_relative_to(resolved, cap_dir):
            continue
        retry_status, _entry, predecessor = retry_result_status(ctx, drive, str(row.run_id), state=state)
        if retry_status == custody.OWNED and predecessor:
            return resolved
        # Keep the established memo seed; lookup still gives a fresh durable
        # row priority. Passing state avoids another owner-wide selection.
        custody._CUSTODY.setdefault(str(row.run_id), row)
        status, _entry, orphan_of = orphan_disposition_status(ctx, drive, str(row.run_id), state=state)
        if status == custody.OWNED and orphan_of:
            return resolved
    return None


__all__ = ["AGENT_FAULT_CODE", "SUBSTRATE_REFUSAL_CODE", "_emit", "_fail", "_owned_run",
           "delegate_payload", "delegate_result", "orphan_apply_target_ok",
           "orphan_capture_read_target", "orphan_disposition_status",
           "publish_delegate_result", "refusal_host_code", "retry_result_status"]
