"""Root post-task and cost checkpoints, replica overlays and child-final owner-word copies.

After the answer is delivered, the root's post-task synthesis is the same
task's remaining upkeep. An owner Pause reaching it at a paid boundary ends
the remaining stages at once: the phase settles ``degraded`` with
``owner_pause:skipped=…``, as a Stop settles it with its own skip, and nothing
is saved to resume. An earlier version saved such a Pause as the open
``post_task_synthesis="paused"`` with one ``post_task_pause`` record; nothing
writes it any more, nothing runs it, and the maintenance pass ends each one
once with the same disclosure. ``running`` across a restart stays
indeterminate exactly as before.
"""

from __future__ import annotations

import contextlib
import logging
import pathlib
import threading
from typing import Any, Dict

from ouroboros.cost_projection import (
    COST_ALIAS_PAIRS,
    COST_SCOPE_ROOT_TREE,
    build_cost_presentation,
    carry_cost_meta,
    honest_accounted_amount,
    with_cost_aliases,
)
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.install_identity import TASK_ROOT_FIELDS
from ouroboros.task_finalization import UNREGISTERED_FINAL_DELIVERY
from ouroboros.task_results import (
    TASK_COST_META_FIELDS,
    STATUS_COMPLETED,
    load_task_result,
    merge_review_projection,
    resolve_task_lineage,
    task_result_ended,
    write_task_result,
)
from ouroboros.terminal_time import (
    UNREADABLE_ATTEMPT, ending_checkpoint, executor_held, named_attempt, refused_resume, same_drive,
    source_task_attempt, superseded_attempt)
from ouroboros.utils import append_jsonl, machine_json, utc_now_iso

log = logging.getLogger(__name__)

POST_TASK_SYNTHESIS_LOCK = threading.Lock()
_CHECKPOINT_WRITE_LOCK = threading.Lock()  # Cost/checkpoint linearization never holds the live-owner registry.
# None reserves dispatch before the thread binds its live model-wait owner.
POST_TASK_SYNTHESIS_INFLIGHT: dict[tuple[str, str], Any] = {}
# ``paused`` is an earlier version's saved Pause: still owed, so its obligation
# row survives every write until the maintenance pass ends it.
POST_TASK_SYNTHESIS_OPEN_STATUSES = frozenset({"pending_once", "running", "paused"})
POST_TASK_SYNTHESIS_TERMINAL_STATUSES = frozenset({"completed", "degraded"})
_TERMINAL_ACCOUNTING_FIELDS = (
    *TASK_COST_META_FIELDS,
    "total_rounds",
    "prompt_tokens",
    "completion_tokens",
)
# Scrub set for the stale-accounting pops below: ABI-3 keeps the retired
# alias spellings HERE (read/scrub tolerance, never an emission) so a legacy
# replica/patch overlay cannot smuggle a stale `cost_usd` past a scrub that
# only knows the honest names — deprecated-wins at the write seam would then
# resurrect the stale amount.
_TERMINAL_ACCOUNTING_SCRUB_FIELDS = (
    *_TERMINAL_ACCOUNTING_FIELDS,
    *(old for _new, old in COST_ALIAS_PAIRS),
)


def post_task_synthesis_is_open(value: Any) -> bool:
    """Return whether a root still owes post-task synthesis."""
    return str(value or "") in POST_TASK_SYNTHESIS_OPEN_STATUSES


def post_task_synthesis_is_terminal(value: Any) -> bool:
    """Return whether canonical post-task synthesis has settled."""
    return str(value or "") in POST_TASK_SYNTHESIS_TERMINAL_STATUSES


def post_task_synthesis_is_paused(value: Any) -> bool:
    """A Pause an earlier version saved: owed until the maintenance pass ends it, never run."""
    return str(value or "") == "paused"


def result_placement(env, task):
    """Mark only the executor's actual new root ending. Its replica carries no publication authority."""
    from ouroboros.install_identity import layout_root
    from ouroboros.obligations import owe_project_letters
    from ouroboros.project_admission import host_unscoped
    from ouroboros.project_facts import sanitize_project_id
    from ouroboros.task_carrier import execution_kind

    root = task.get("budget_drive_root") or layout_root(env.drive_root)
    split = pathlib.Path(root).resolve() != pathlib.Path(env.drive_root).resolve()
    admitted, chat = sanitize_project_id(task.get("project_id")), task.get("chat_id")
    direct_main = not split and type(chat) is int and chat == 1 and execution_kind(task) == "direct"

    def accept(txn, current, document):
        if task_result_ended(current):  # The executor already bound the attempt in this write's field projector.
            return None
        if document["status"] in ("completed", "failed") and is_root_post_task(document):
            document["project_id"] = admitted or current.get("project_id") or ""
            if host_unscoped(task):
                document["_project_scope_none"] = True
            omit_chat = direct_main and document.get("chat_id") is None and not document["project_id"]
            if not omit_chat and document.get("chat_id") is None and chat is not None:
                document["chat_id"] = chat
            checkpoint = document.get("root_phase_checkpoint")
            phase = dict(checkpoint) if isinstance(checkpoint, dict) else {}
            if "post_task_synthesis" not in phase or phase["post_task_synthesis"] == "refresh":
                phase["post_task_synthesis"] = "pending_once"
            document["root_phase_checkpoint"] = {**phase, "project_result": None}
            if not split:
                owe_project_letters(txn, current, {**document, "chat_id": chat} if omit_chat else document)
        return document

    return accept


def split_result_authority(env, task):
    """Only the issuing drive sees a later dispatch or hold, even after a helper saved its local start."""
    root = task.get("budget_drive_root") or getattr(env, "budget_drive_root", None)
    if (task.get("_phase_generation") or task.get("_budget_pause_resume")) and root and not same_drive(root, env.drive_root):
        return load_task_result(root, task["id"], strict=True, body_only=True) or {}
    return None


def late_phase_state(drive_root: Any, task_id: str) -> str:
    """``running`` / ``""`` / ``unknown`` for one root's late phase.

    ``running`` is this process's in-flight key or a durable open phase another
    process may own (a pooled worker); ``unknown`` is unreadable authority. A
    Pause an earlier version saved runs nothing and writes nothing: ``""``.
    """
    if post_task_synthesis_in_flight(drive_root, task_id):
        return "running"
    try:
        row = load_task_result(pathlib.Path(drive_root), str(task_id), strict=True) or {}
    except Exception:
        return "unknown"
    checkpoint = row.get("root_phase_checkpoint") if isinstance(row.get("root_phase_checkpoint"), dict) else {}
    phase = str(checkpoint.get("post_task_synthesis") or "")
    return "running" if post_task_synthesis_is_open(phase) and not post_task_synthesis_is_paused(phase) else ""


def post_task_synthesis_in_flight(drive_root: Any, task_id: str) -> bool:
    """Whether THIS process is still running the paid post-task synthesis of
    ``task_id`` on ``drive_root`` — the in-flight key the pipeline holds from
    dispatch until its terminal checkpoint is stored (GR6-1, widened to the
    non-blocking lane): a direct-chat turn's loop returns and its liveness
    ends while the synthesis thread still bills, so the key is the live
    physical ownership the stop ingress and custody must see. Process-local
    on purpose: a durable ``running`` phase alone cannot tell a live worker
    from one that died before the boot reconciler degraded it."""
    tid = str(task_id or "").strip()
    if not tid or not drive_root:
        return False
    with POST_TASK_SYNTHESIS_LOCK:
        if all(held != tid for _root, held in POST_TASK_SYNTHESIS_INFLIGHT):
            return False  # asked of every relative, also under the queue lock: no path is resolved for a task not held
    try:
        root_key = str(pathlib.Path(drive_root).resolve(strict=False))
    except (TypeError, OSError, ValueError):
        return False
    with POST_TASK_SYNTHESIS_LOCK:
        return (root_key, tid) in POST_TASK_SYNTHESIS_INFLIGHT


def reserve_post_task_synthesis(root: Any, task_id: str, *, owner_liveness=None,
                                claim_guard=None, stop_requested=None):
    """Reserve this phase under the existing physical-ownership interlock; no IO under its local lock."""
    if stop_requested and stop_requested():
        return None
    if owner_liveness is not None and owner_liveness(task_id) is not False:
        return None
    key = (str(pathlib.Path(root).resolve(strict=False)), str(task_id))
    with claim_guard(stop_requested) if claim_guard else contextlib.nullcontext(True) as admitted:
        if admitted is False or (stop_requested and stop_requested()):
            return None
        # The queue probe consumes its pre-interlock reads here, without a wait.
        if owner_liveness is not None and owner_liveness(task_id) is not False:
            return None
        with POST_TASK_SYNTHESIS_LOCK:
            if key in POST_TASK_SYNTHESIS_INFLIGHT:
                return None
            POST_TASK_SYNTHESIS_INFLIGHT[key] = None
    return key


def release_post_task_synthesis(key) -> None:
    if key is not None:
        with POST_TASK_SYNTHESIS_LOCK:
            POST_TASK_SYNTHESIS_INFLIGHT.pop(key, None)


def post_task_checkpoint_witness(row: dict) -> dict:
    """Only the canonical phase and physical task attempt authorize its next transition."""
    from ouroboros.terminal_time import task_attempt_witness
    checkpoint = row.get("root_phase_checkpoint") or {}
    status = checkpoint.get("post_task_synthesis")
    return {"attempt": task_attempt_witness(row), "post_task_synthesis": status,
            **({"post_task_pause": checkpoint.get("post_task_pause")} if status == "paused" else {})}


def post_task_attempt_matches(task: dict, current: dict) -> bool:
    """A delayed original callback cannot acquire the canonical successor's phase."""
    saved, owned = named_attempt(current), task.get("_execution_owner") is not None
    incoming = source_task_attempt(task) if owned else named_attempt(task)
    # Only an unstamped first start can lack a number. A malformed owner is not such a start.
    if current and (owned and incoming is None or UNREADABLE_ATTEMPT in (saved, incoming) or saved != incoming and not (
            saved is None and incoming in (0, 1) or incoming is None and saved in (0, 1))):
        return False
    # The admitted task may lack the actor's start. Compare only when both carriers have it.
    return not (current.get("started_at") and task.get("started_at")) or current["started_at"] == task["started_at"]


def replica_attempt_matches(canonical: dict, replica: dict) -> bool:
    """Whether REPLICA records CANONICAL's own attempt: the same named attempt, or two rows that name none (a legacy
    pair); starts compare when both rows name one (an assignment mirror names none). An empty CANONICAL takes its
    first well-formed result. A later dispatch bars a lagging start even when both rows still name it."""
    if not isinstance(canonical, dict) or not isinstance(replica, dict):
        return False
    seen = named_attempt(replica)
    if (seen is UNREADABLE_ATTEMPT
            or refused_resume(replica) and replica["resource_limit"] != canonical.get("resource_limit")):
        return False
    if not canonical:
        return True
    held = named_attempt(canonical)
    if held is UNREADABLE_ATTEMPT or held != seen:
        return False
    if not task_result_ended(canonical) and (superseded_attempt(canonical, seen)
            or executor_held(canonical, legacy_end=seen is None and task_result_ended(replica))):
        return False
    return not (canonical.get("started_at") and replica.get("started_at")) or canonical["started_at"] == replica["started_at"]


def begin_root_post_task(env, task, *, expected_record=None,
                        owner_liveness=None, claim_guard=None, stop_requested=None, event_queue=None):
    """Acquire the phase's existing physical owner and confirm its running record before paid work."""
    root, task_id = root_checkpoint_roots(env, task)[0], str(task.get("id") or task.get("task_id") or "")
    current = load_task_result(root, task_id, strict=True) or {}
    status = (ending_checkpoint(current) or {}).get("post_task_synthesis")
    if status not in (None, "pending_once"):
        return None, None
    if not post_task_attempt_matches(task, current):
        child = task.get("child_drive_root") or task.get("drive_root")
        if child and pathlib.Path(child).resolve() != root:
            # The worker's end still owes copy-back. Its pending_once will be
            # recoverable there, without billing against an older parent start.
            return None, None
        raise PostTaskCheckpointChanged(f"post-task callback belongs to another attempt: {task_id}")
    expected = post_task_checkpoint_witness(expected_record if expected_record is not None else current)
    key = reserve_post_task_synthesis(root, task_id, owner_liveness=owner_liveness,
        claim_guard=claim_guard, stop_requested=stop_requested)
    if key is None:
        return None, None
    try:
        stored = set_root_post_task_checkpoint(env, task, "running", event_queue=event_queue,
                                              expected=expected, strict=True)
        if not stored or (stored.get("root_phase_checkpoint") or {}).get("post_task_synthesis") != "running":
            raise RuntimeError("post-task running checkpoint was not confirmed")
        return key, post_task_checkpoint_witness(stored)
    except BaseException:
        release_post_task_synthesis(key)
        raise


class PostTaskCheckpointChanged(RuntimeError):
    """The phase/attempt changed before this owner could publish its result."""


def post_task_dispatch_evidence(root: Any, task_id: str, stored: dict) -> bool:
    """Legacy pending_once can coexist with paid work; absence requires a readable exact-task ledger."""
    import json
    from ouroboros import usage_store
    from ouroboros.usage_ledger import UsageLedgerCorrupt

    if usage_store.integrity_degraded(pathlib.Path(root)):
        raise UsageLedgerCorrupt("post-task dispatch history is incomplete")
    with usage_store.read(root) as txn:
        rows = list(txn.conn.execute(
            "SELECT state,task_attempt,ts_dispatched,extra FROM attempts INDEXED BY attempts_task "
            "WHERE task_id=? AND (category='post_task' OR source IN "
            "('post_task_synthesis','memory_fallback','scratchpad_consolidation'))", (str(task_id),)))
    attempt = post_task_checkpoint_witness(stored)["attempt"].get("task_attempt")
    for row in rows:
        if attempt and row["task_attempt"] and row["task_attempt"] != attempt:
            continue
        extra = json.loads(row["extra"] or "{}")
        if (row["state"] != "released" or row["ts_dispatched"]
                or extra.get("launch_state") not in (None, "not_started")):
            return True  # Cost zero, settled money, and unknown transport do not prove unsent.
    return False


def post_task_model_wait(drive_root: Any, task_id: str):
    """The existing process-local synthesis owner, never a durable liveness guess."""
    key = (str(pathlib.Path(drive_root).resolve(strict=False)), str(task_id))
    with POST_TASK_SYNTHESIS_LOCK:
        owner = POST_TASK_SYNTHESIS_INFLIGHT.get(key)
    return owner if owner is not None and not owner.closed else None


def post_task_model_waits(drive_root: Any) -> list:
    root = str(pathlib.Path(drive_root).resolve(strict=False))
    with POST_TASK_SYNTHESIS_LOCK:
        owners = [owner for (path, _task), owner in POST_TASK_SYNTHESIS_INFLIGHT.items() if path == root]
    return [owner for owner in owners if owner is not None and not owner.closed]


def _stated_rounds(fields: Dict[str, Any]) -> int | None:
    """The physical round count this record says it observed, or ``None`` when it recorded none.

    ``loop_outcome.usage.total_rounds`` is the loop's own tally: a stored ``None`` (a capture the ledger
    could not read) and an absent usage are both unobserved, and neither is a zero.
    """
    loop_outcome = fields.get("loop_outcome")
    usage = loop_outcome.get("usage") if isinstance(loop_outcome, dict) else None
    value = usage.get("total_rounds") if isinstance(usage, dict) else None
    return value if type(value) is int and value >= 0 else None


def _delegated_receipt_counts(value: Any) -> tuple[int, int] | None:
    if not isinstance(value, dict) or value.get("evidence_read_failed"):
        return None
    counts = (value.get("delegated_runs_started"), value.get("delegated_runs_settled"))
    if any(isinstance(item, bool) or not isinstance(item, int) or item < 0 for item in counts):
        return None
    return counts


# A replica carries results, not canonical drive placement, copy-back provenance or local custody
# (including root-relative ``owner_mailbox`` terminal captures; ``unread_mailbox`` stays a union below).
CANONICAL_CUSTODY_FIELDS = ("launch_handoffs", "retired_tool_invocations", "retired_model_consumers",
                            "native_capture_pending", "received_file_outputs", "owner_mailbox", "resume_notice", *TASK_ROOT_FIELDS)
# A rejected ending lends none of its answer, execution or delivery fields, even where canonical has no value.
# The ending facts a card reads beside the words (``project_completion_facts``) belong to that ending too:
# whether an answer exists (``_result_text_present``), the stop it names (``cancel_origin``), the schedule it
# ran for (``schedule_name``), the review gate it passed (``review_overrides``), the finalization recovery and
# the adoptions it settled (``body_adoptions``). Files, independently published review, and custody have their
# own owners.
_ENDING_FIELDS = (
    "status", "result", "error", "ts", "reason_code", "outcome_axes", "loop_outcome", "review_status",
    "final_answer", "terminal_origin", "terminal_host_notice", "terminal_provider_notice", "terminal_provider_cause",
    "terminal_salvage_path", "resume_notice", UNREGISTERED_FINAL_DELIVERY,
    "trace_summary", "trace_refs", "model_execution", "completion_observations", "tool_calls", "resource_limit",
    "child_status", "wake_summary", "wake_summary_own", "suggested_name", "model_coined_name", "own_time_title", "wake_silent", "fold_read", "read_spans",
    "owner_message_sent", "main_message_sent", "main_message_sent_latest", "spoke_elsewhere",
    "_result_text_present", "cancel_origin", "schedule_name", "review_overrides", "finalization_recovery",
    "body_adoptions",
    *_TERMINAL_ACCOUNTING_SCRUB_FIELDS,
)


def canonical_keeps_replica_ending(canonical: dict, replica: dict) -> bool:
    """For a same-attempt replica, keep a settled status and any concrete contrary non-success ending.

    Completed/completed retains ordinary replica enrichment. A missing value is not a contradiction;
    known ending values compare exactly, never as a surrogate for physical attempt identity."""
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES

    held, seen = canonical.get("status"), replica.get("status")
    if held not in _TRULY_TERMINAL_STATUSES:
        return False
    if seen and seen != held:
        return True
    return held != STATUS_COMPLETED and any(
        canonical.get(key) and replica.get(key) and canonical[key] != replica[key]
        for key in ("terminal_origin", "result", "reason_code", "error")
    )


def canonical_name_fields(canonical_fields: Dict[str, Any]) -> tuple:
    """The name slots a titled canonical record owns over any replica of it (#3047).

    A ``title`` is authorship, and every write that names a titled run lands on the canonical record: admission,
    a Continue author's adopted subject (``adopt_continued_work_name``) with its successor's ``Continue:`` claim
    (``update_focus``), and a direct turn's namer. The execution-side namers (the closing sentence, a wake's cause)
    name only untitled runs, so a replica of a titled run holds a copy that may predate the canonical name. A model
    namer can attest an untitled canonical row's title; otherwise it takes the replica's name.
    """
    fields = ("title", "suggested_name", "model_coined_name")
    coined = canonical_fields.get("model_coined_name")
    if not str(canonical_fields.get("title") or "").strip():
        return fields[1:] if coined and coined == canonical_fields.get("suggested_name") else ()
    return tuple(field for field in fields if field in canonical_fields)


def _keep_canonical_retry(canonical: dict, replica: dict, overlay: dict, own: bool) -> None:
    """The work's Standard retry is the canonical row's one host fact (``terminal_projection.mark_standard_retry``): no
    replica writes it, and a same-attempt replica's execution never drops what canonical says of that attempt, a late
    proof written after the copy-back included. A foreign one lends nothing (its overlay is metadata and mail)."""
    from ouroboros.terminal_projection import INTERNAL_RETRY_FIELDS, standard_retry_for_attempt

    for field in INTERNAL_RETRY_FIELDS:
        overlay.pop(field, None)
    if not own or "model_execution" not in overlay:
        return
    held = canonical.get("model_execution") if isinstance(canonical.get("model_execution"), dict) else {}
    if held.get("standard_retry") is True or standard_retry_for_attempt(
            {**canonical, "task_id": canonical.get("task_id") or replica.get("task_id")}):
        execution = overlay["model_execution"] if isinstance(overlay["model_execution"], dict) else {}
        overlay["model_execution"] = {**execution, "standard_retry": True}


def _plain_word_copy(left: Any, right: Any, depth: int = 32) -> bool:
    """Prove identical store JSON without encoding long texts on each retained-replica read.

    Compare only plain values, in order. Fall back to the store encoder for other
    representations (including floats and non-text keys) or deeper nesting.
    """
    kind = type(left)
    if kind is not type(right) or not depth:
        return False
    if kind is str or kind is int or kind is bool or left is None:
        return left == right
    if kind is list:
        return len(left) == len(right) and all(_plain_word_copy(a, b, depth - 1) for a, b in zip(left, right))
    if kind is dict:
        return len(left) == len(right) and all(
            type(k) is str and type(other) is str and k == other and _plain_word_copy(a, b, depth - 1)
            for (k, a), (other, b) in zip(left.items(), right.items())
        )
    return False


def project_terminal_owner_word_copies(current: dict, selected: dict) -> None:
    """Shape a new child final or a late overlay on a stored child final, after attempt selection.

    The first ending uses the writer's merged document, including any replacement of live metadata.
    A recorded final's nested values survive missing or redundant updates, so an old final is not
    compacted and a compacted final does not get its duplicate back. Top-level lists stay whole.
    """
    metadata = selected.get("metadata")
    if not isinstance(metadata, dict):
        return
    settled = task_result_ended(current)
    task = current if settled else selected
    if resolve_task_lineage(task.get("task_id"), metadata=task.get("metadata"),
                            delegation_role=task.get("delegation_role"))["delegation_role"] != "subagent":
        return

    from ouroboros.owner_words import FIELD, ROOM_FIELD, ROOM_GAPS_FIELD

    held = current.get("metadata")
    held = held if isinstance(held, dict) else {}
    reduced = dict(metadata)
    for key in (FIELD, ROOM_FIELD, ROOM_GAPS_FIELD):
        if key not in metadata and (not settled or key not in held):
            continue
        full = selected.get(key, current.get(key))
        nested = metadata.get(key, held.get(key))
        if settled and key in held and nested is held[key]:
            reduced[key] = nested  # a carried legacy value; serialization cannot change this choice
            continue
        # Use the store's order-preserving JSON; Python equality also equates numbers and booleans.
        duplicate = (isinstance(full, list) and bool(full) and isinstance(nested, list)
                     and len(full) == len(nested) and (full is nested or _plain_word_copy(full, nested)
                                                      or machine_json(full) == machine_json(nested)))
        if settled and key in held and duplicate:
            reduced[key] = held[key]
        elif duplicate:
            reduced.pop(key, None)
        else:
            reduced[key] = nested
    selected["metadata"] = reduced


def project_replica_task_result_fields(
    canonical_fields: Dict[str, Any],
    replica_fields: Dict[str, Any],
) -> Dict[str, Any]:
    """Return the replica overlay permitted over a canonical task result.

    A terminal canonical post-task checkpoint owns its synthesis fields and
    accounting snapshot. Canonical custody also retains non-regressing delegation
    receipts and canonical-if-present reconciliation disclosures under the narrow
    rules below, a titled record's name (``canonical_name_fields``), and the work's
    model and tier choices (``owner_model.preserve_carrier``). A
    replica of the same attempt supplies result and trace unless canonical keeps its ending
    (``canonical_keeps_replica_ending``). Then none of the rejected ending fields are applied,
    including fields absent from canonical. A foreign attempt lends only metadata and mail;
    review snapshots retain the newest host publication of each panel, and a
    verification ledger stays canonical while the replica carries the same capture.
    ``updated_at`` is monotonic metadata only; it never selects field authority.
    """
    from ouroboros.owner_model import preserve_carrier
    from ouroboros.terminal_time import preserve_terminal_attempt, replica_terminal_time
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES

    own = replica_attempt_matches(canonical_fields, replica_fields)
    overlay = preserve_terminal_attempt(canonical_fields, replica_fields, foreign=not own)
    if not own:
        overlay = {key: overlay[key] for key in ("metadata", "unread_mailbox") if key in overlay}
    elif canonical_keeps_replica_ending(canonical_fields, replica_fields):
        for key in _ENDING_FIELDS:
            overlay.pop(key, None)
        status = replica_fields.get("status")
        if isinstance(status, str) and status in _TRULY_TERMINAL_STATUSES and status != canonical_fields["status"]:
            overlay["child_status"] = status  # record the worker's distinct terminal status, never a same-status echo
    if (canonical_fields.get("status") in _TRULY_TERMINAL_STATUSES
            or (own and replica_fields.get("status") in _TRULY_TERMINAL_STATUSES)):
        overlay["terminal_time"] = replica_terminal_time(canonical_fields, replica_fields)
    # The receiving drive's first accepted terminal transition owns provenance,
    # including its absence on historical rows; replicas cannot originate it.
    overlay.pop("canonical_terminal_projection_origin", None)
    _keep_canonical_retry(canonical_fields, replica_fields, overlay, own)
    overlay.pop("pause_notices", None)  # confirmed host transitions alone own pending chat disclosure
    for field in CANONICAL_CUSTODY_FIELDS:  # a replica never revives a retired claim nor erases a live one
        overlay.pop(field, None)
    if "metadata" in overlay:
        # Legacy placement readers consult metadata too. Keep CURRENT's placement (including absence)
        # without dropping other replica metadata, such as the execution's outcome references.
        canonical_meta = canonical_fields.get("metadata")
        replica_meta = overlay["metadata"]
        roots = {k: canonical_meta[k] for k in TASK_ROOT_FIELDS if k in canonical_meta} if isinstance(canonical_meta, dict) else {}
        if isinstance(replica_meta, dict):
            overlay["metadata"] = {**{k: v for k, v in replica_meta.items() if k not in TASK_ROOT_FIELDS}, **roots}
        elif roots:
            overlay.pop("metadata")
    # The replica keeps the model and tier its attempt started on; a later choice changes CURRENT alone. A client sends
    # each value back beside its request id (``if_current``), so both come from CURRENT, as in every stored write.
    overlay = preserve_carrier(canonical_fields, overlay)
    for field in canonical_name_fields(canonical_fields):
        overlay.pop(field, None)
        if field == "suggested_name":  # title words and proof come from one record
            overlay.pop("own_time_title", None)
    if "suggested_name" in overlay and "own_time_title" not in overlay and canonical_fields.get("own_time_title") is True:
        overlay["own_time_title"] = False  # the selected replica's unstamped name replaces the canonical proof
    # A compatible replica may enrich the loop, but an unobserved count cannot erase a measured one (including zero).
    held_rounds = _stated_rounds(canonical_fields)
    if held_rounds is not None and "loop_outcome" in overlay and _stated_rounds(overlay) is None:
        replica_loop = overlay["loop_outcome"]
        if isinstance(replica_loop, dict):
            usage = replica_loop.get("usage")
            overlay["loop_outcome"] = {**replica_loop, "usage": {
                **(usage if isinstance(usage, dict) else {}), "total_rounds": held_rounds}}
        else:
            overlay.pop("loop_outcome")
    # Unread-mail custody is a union: a stale replica never drops a canonical row.
    from ouroboros.task_custody import merge_unread_mail

    custody = merge_unread_mail(canonical_fields.get("unread_mailbox"), overlay.get("unread_mailbox"))
    if custody is not None:
        overlay["unread_mailbox"] = custody
    canonical_cost = canonical_fields.get("cost_presentation")
    replica_cost = overlay.get("cost_presentation")
    if (isinstance(canonical_cost, dict) and canonical_cost.get("scope") == COST_SCOPE_ROOT_TREE
            and (not isinstance(replica_cost, dict) or replica_cost.get("scope") != COST_SCOPE_ROOT_TREE)):
        # A worker's own bucket cannot replace an already published tree bucket.
        # Its own monetary fields remain own; the scoped amount/facts stay paired.
        overlay.pop("cost_presentation", None)
    if "review_projection" in overlay:
        overlay["review_projection"] = merge_review_projection(
            canonical_fields.get("review_projection"), overlay["review_projection"],
        )
    # Each producer call dates its ledger capture (``created_at``). The canonical copy of the same
    # capture holds the host's refreshed summary (#2472) and any refs retention rebound; only a
    # later capture from the child replaces it.
    ledger = canonical_fields.get("verification_ledger")
    if (isinstance(ledger, dict) and ledger.get("created_at")
            and isinstance(overlay.get("verification_ledger"), dict)
            and overlay["verification_ledger"].get("created_at") == ledger["created_at"]):
        overlay.pop("verification_ledger")
    canonical_checkpoint = canonical_fields.get("root_phase_checkpoint")
    if canonical_fields.get("project_id") and not overlay.get("project_id"):
        overlay.pop("project_id", None)
    if task_result_ended(canonical_fields):
        # A replica cannot reopen the canonical publication or change its audience.
        fixed = isinstance(canonical_checkpoint, dict) and "project_result" in canonical_checkpoint
        if fixed:
            for field in ("project_id", "_is_direct_chat", "chat_id"):
                overlay.pop(field, None)
        if isinstance(checkpoint := overlay.get("root_phase_checkpoint"), dict):
            overlay["root_phase_checkpoint"] = {k: v for k, v in checkpoint.items() if k != "project_result"}
            if fixed:
                overlay["root_phase_checkpoint"]["project_result"] = canonical_checkpoint["project_result"]
    canonical_checkpoint = canonical_checkpoint if isinstance(canonical_checkpoint, dict) else {}
    canonical_post_task = canonical_checkpoint.get("post_task_synthesis")
    replica_checkpoint = overlay.get("root_phase_checkpoint")
    if post_task_synthesis_is_terminal(canonical_post_task):
        merged_checkpoint = dict(canonical_checkpoint)
        if isinstance(replica_checkpoint, dict):
            merged_checkpoint.update(replica_checkpoint)
        merged_checkpoint["post_task_synthesis"] = canonical_post_task
        # The canonical phase owns this tree observation, including its absence
        # on older records. A replica cannot invent or replace that evidence.
        merged_checkpoint.pop("accounting", None)
        if "accounting" in canonical_checkpoint:
            merged_checkpoint["accounting"] = canonical_checkpoint["accounting"]
        if "post_task_stop_reason" in canonical_checkpoint:
            merged_checkpoint["post_task_stop_reason"] = canonical_checkpoint["post_task_stop_reason"]
        overlay["root_phase_checkpoint"] = merged_checkpoint
        for field in _TERMINAL_ACCOUNTING_SCRUB_FIELDS:
            overlay.pop(field, None)
    elif isinstance(replica_checkpoint, dict) and (canonical_post_task in ("running", "paused")
            or canonical_post_task and replica_checkpoint.get("post_task_synthesis") == "refresh"
            or canonical_post_task == "refresh" and canonical_checkpoint.get("project_result", False) is None
            and replica_checkpoint.get("post_task_synthesis") == "pending_once"):
        # A stale pending_once must not replay paid or indeterminate work.
        # A replica's old cost command cannot replace a real canonical phase.
        overlay["root_phase_checkpoint"] = {**replica_checkpoint, **{
            key: canonical_checkpoint[key] for key in ("post_task_synthesis", "post_task_pause")
            if key in canonical_checkpoint}}

    # Non-Project split synthesis writes this field in the canonical parent
    # root.  A later child replica must not replace it with stale child text.
    if isinstance(canonical_fields.get("continuation_narrative"), dict):
        if str(canonical_fields["continuation_narrative"].get("text") or "").strip():
            overlay.pop("continuation_narrative", None)

    # Write-side custody heals must survive both reducer consumers. A canonical
    # absence still accepts the first replica value.
    for field in (
        "delegated_runs_unreconciled",
        "delegate_terminal_reconciliation",
        # update_focus writes the canonical result only; a split root's worker
        # replica carries the stale (often null) execution-local copy.
        "focus",
        # The terminal-projection obligation and its receipt are canonical
        # bookkeeping (#1154): a replica that still carried the readiness row
        # would resurrect an obligation this drive had already settled, and a
        # replica marker would claim a Project row nobody appended here.
        "canonical_terminal_projection",
        "canonical_terminal_projection_ready",
        # The exact late results a row keeps of other attempts are copy-back's canonical custody
        # (``history_retention.retain_late_result``): a matching replica's stale copy never ages or
        # drops the kept list, while a row without one still adopts its first record.
        "late_attempt_results",
    ):
        if field in canonical_fields:
            overlay.pop(field, None)

    canonical_envelope = canonical_fields.get("subagent_envelope")
    canonical_evidence = (
        canonical_envelope.get("execution_evidence")
        if isinstance(canonical_envelope, dict)
        else None
    )
    if isinstance(canonical_evidence, dict) and canonical_evidence:
        replica_envelope = overlay.get("subagent_envelope")
        replica_evidence = (
            replica_envelope.get("execution_evidence")
            if isinstance(replica_envelope, dict)
            else None
        )

        canonical_counts = _delegated_receipt_counts(canonical_evidence)
        replica_counts = _delegated_receipt_counts(replica_evidence)
        canonical_wins = not isinstance(replica_evidence, dict) or not replica_evidence
        if isinstance(replica_evidence, dict) and replica_evidence:
            canonical_wins = bool(
                canonical_counts is not None
                and (
                    replica_counts is None
                    or all(a >= b for a, b in zip(canonical_counts, replica_counts))
                )
            )
        if canonical_wins:
            merged_envelope = (
                dict(replica_envelope)
                if isinstance(replica_envelope, dict)
                else dict(canonical_envelope)
            )
            merged_envelope["execution_evidence"] = dict(canonical_evidence)
            canonical_substrate = str(
                canonical_envelope.get("actual_substrate")
                or canonical_fields.get("actual_substrate")
                or ""
            ).strip()
            if canonical_substrate:
                merged_envelope["actual_substrate"] = canonical_substrate
                overlay["actual_substrate"] = canonical_substrate
            if "native_contribution" in canonical_envelope:
                merged_envelope["native_contribution"] = canonical_envelope[
                    "native_contribution"
                ]
            overlay["subagent_envelope"] = merged_envelope

    canonical_updated_at = parse_deadline_ts(canonical_fields.get("updated_at"))
    replica_updated_at = parse_deadline_ts(overlay.get("updated_at"))
    if canonical_updated_at is not None and (
        replica_updated_at is None or canonical_updated_at > replica_updated_at
    ):
        overlay["updated_at"] = canonical_fields["updated_at"]
    if task_result_ended(canonical_fields):
        # The same overlay serves copy-back and effective reads while the old replica can still be opened.
        project_terminal_owner_word_copies(canonical_fields, overlay)
    return overlay


def project_root_post_task_checkpoint_fields(
    canonical_fields: Dict[str, Any],
    patch_fields: Dict[str, Any],
) -> Dict[str, Any]:
    """Merge a root post-task patch against the CURRENT canonical checkpoint.

    The root writer owns only post-task synthesis and its accounting snapshot;
    every other checkpoint field remains whatever the current record says. Once post-task state
    is terminal, an open or different-terminal stale patch cannot replace that
    state or its accounting. A same-terminal patch remains valid so an explicit
    ``refresh`` can update the final cost snapshot.
    """
    overlay = dict(patch_fields)
    if canonical_fields.get("status"):
        # This writer enriches the current lifecycle record; it never owns a
        # possibly stale pre-lock lifecycle transition.
        overlay["status"] = canonical_fields["status"]
        if canonical_fields.get("project_id") or task_result_ended(canonical_fields):
            overlay.pop("project_id", None)  # a phase refresh owns neither admission nor placement
    canonical_checkpoint = canonical_fields.get("root_phase_checkpoint")
    patch_checkpoint = overlay.get("root_phase_checkpoint")
    current = dict(canonical_checkpoint) if isinstance(canonical_checkpoint, dict) else {}
    patch = patch_checkpoint if isinstance(patch_checkpoint, dict) else {}
    saved, incoming = current.get("post_task_synthesis"), patch.get("post_task_synthesis")
    if incoming == "refresh":
        return {}  # A command carries no phase or lifecycle authority.
    terminal = post_task_synthesis_is_terminal(saved)
    if terminal and incoming != saved:
        for field in _TERMINAL_ACCOUNTING_SCRUB_FIELDS:
            overlay.pop(field, None)
    elif incoming:
        if not terminal and "post_task_stop_reason" in patch:
            current["post_task_stop_reason"] = patch["post_task_stop_reason"]
        current["post_task_synthesis"] = incoming
        current.pop("accounting", None)
        if post_task_synthesis_is_terminal(incoming) and "accounting" in patch:
            current["accounting"] = patch["accounting"]
    overlay["root_phase_checkpoint"] = current
    return overlay


def is_root_post_task(task: Dict[str, Any]) -> bool:
    """Structural root test for the single global post-task synthesis authority."""
    if bool(task.get("_skip_post_task_synthesis")):
        return False
    meta = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    task_id = str(task.get("id") or task.get("task_id") or "")
    return bool(resolve_task_lineage(
        task_id,
        metadata=meta,
        root_task_id=task.get("root_task_id"),
        parent_task_id=task.get("parent_task_id"),
        delegation_role=task.get("delegation_role"),
        original_task_id=task.get("original_task_id"),
        timeout_retry_from=task.get("timeout_retry_from"),
    )["is_root_task"])


def root_checkpoint_roots(env: Any, task: Dict[str, Any]) -> list[pathlib.Path]:
    """Return the one durable phase authority (compatibility list shape)."""
    from ouroboros.install_identity import require_owned_root

    raw = task.get("budget_drive_root") or getattr(env, "drive_root", None)
    if not raw:
        return []
    try:
        return [require_owned_root(raw)]
    except (TypeError, OSError, ValueError):
        return []


def _root_accounting_snapshot(root_task_id: str, subtree: Dict[str, Any] | None) -> Dict[str, Any]:
    """Keep one root-tree ledger observation distinct from own-task money.

    This records row states, not an invoice or local-work closure. The phase
    owner supplies a fresh breakdown; unavailable refreshes retain no old proof.
    """
    source = subtree if isinstance(subtree, dict) else {}
    counts = source.get("attempt_counts")
    return {
        "schema": "ouroboros.root_cost_snapshot.v1",
        "scope": "root_tree",
        "root_task_id": root_task_id,
        "cost_accounting_status": "available" if subtree is not None else "unavailable",
        "accounted_upper_bound_usd": honest_accounted_amount(source),
        **{key: source.get(key) for key in (
            "unresolved_upper_bound_usd", "reserved_usd", "non_final_rows", "unknown_unmetered",
        )},
        "attempt_counts": (
            {"unresolved": counts.get("unresolved", 0)} if isinstance(counts, dict) else None
        ),
        "ledger_integrity_degraded": (
            source.get("integrity_degraded") if subtree is not None else True
        ),
    }


def set_root_post_task_checkpoint(
    env: Any,
    task: Dict[str, Any],
    status: str,
    *,
    stop_reason: str = "",
    event_queue: Any = None,
    expected: Dict[str, Any] | None = None,
    strict: bool = False,
    _last_word=None,
) -> Dict[str, Any] | None:
    """Merge the phase marker and return the record actually stored, if any."""
    if not is_root_post_task(task):
        return
    task_id = str(task.get("id") or task.get("task_id") or "")
    if not task_id:
        return
    refresh = status == "refresh"
    roots = root_checkpoint_roots(env, task)
    if not roots:
        return
    authority_root = roots[0]
    finalized_event: Dict[str, Any] | None = None
    # A late cost refresh can settle concurrently with post-task synthesis. A
    # shared critical section makes that refresh and the final snapshot linear.
    with _CHECKPOINT_WRITE_LOCK:
        existing = load_task_result(authority_root, task_id, strict=strict) or {}
        if refresh:
            # Naming can finish before the answer. Only a settled phase owns a snapshot to refresh.
            checkpoint = existing.get("root_phase_checkpoint")
            status = checkpoint.get("post_task_synthesis") if isinstance(checkpoint, dict) else None
            if (not post_task_synthesis_is_terminal(status) or not is_root_post_task(existing)
                    or existing.get("task_id") != task_id or task.get("task_id", task_id) != task_id
                    or not post_task_attempt_matches(task, existing)):
                return None
            observed = post_task_checkpoint_witness(existing)
            if expected is not None and expected != observed:
                return None
            expected = observed
            task = existing
        cost_fields: Dict[str, Any] = {"cost_final": False, "cost_with_children_partial": True}
        accounting = None
        if post_task_synthesis_is_terminal(status):
            metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
            logical_root_id = str(task.get("root_task_id") or metadata.get("root_task_id") or task_id)
            try:
                from ouroboros.usage_accounting import usage_breakdown
                from supervisor.state import reconstruct_task_cost

                cost_fields.update(reconstruct_task_cost(task_id, fields=True, drive_root=authority_root,
                                                         custody_root=env.drive_root))
                subtree = usage_breakdown(
                    authority_root, root_task_id=logical_root_id, custody_root=env.drive_root, include_custody=True
                )
                accounting = _root_accounting_snapshot(logical_root_id, subtree)
                subtree_final = bool(subtree.get("cost_final"))
                subtree_amount = honest_accounted_amount(subtree)
                cost_fields.update({
                    "accounted_upper_bound_usd_with_children": (
                        round(subtree_amount, 6) if subtree_amount is not None else None
                    ),
                    "cost_with_children_partial": not subtree_final,
                    "cost_custody": subtree.get("cost_custody"),
                    "cost_final": bool(cost_fields.get("cost_final") and subtree_final),
                    # #498: a ROOT's terminal record speaks for its whole tree, so
                    # the carrier is rebuilt from the SUBTREE bucket, replacing the
                    # own-scope one `reconstruct_task_cost` just attached. Presence
                    # is what selects it — a null subtree amount stays null and never
                    # falls back to the root's own (often zero) number.
                    "cost_presentation": build_cost_presentation(
                        subtree, scope=COST_SCOPE_ROOT_TREE),
                })
            except Exception:
                log.error("Failed to refresh final root cost projection for %s", task_id, exc_info=True)
                accounting = _root_accounting_snapshot(logical_root_id, None)
                cost_fields.update({
                    "cost_accounting_status": "unavailable",
                    "cost_accounting_error": "ledger_unavailable",
                    "accounted_upper_bound_usd": None,
                    "accounted_upper_bound_usd_with_children": None,
                    "cost_presentation": None,
                })
        # Normalize aliases last so no later producer can persist divergent totals.
        cost_fields = with_cost_aliases(cost_fields)
        checkpoint_patch = {"post_task_synthesis": status}
        if accounting is not None:
            checkpoint_patch["accounting"] = accounting
        if stop_reason:
            checkpoint_patch["post_task_stop_reason"] = str(stop_reason)
        stored: Dict[str, Any] | None = None
        # The parent may have only the phase while its execution drive holds the actual result.
        child = task.get("child_drive_root") or task.get("drive_root")
        split = not existing and child and pathlib.Path(child).resolve() != authority_root
        attempt = source_task_attempt(task) if split else None

        def project(current, patch):
            if expected is not None and machine_json(post_task_checkpoint_witness(current)) != machine_json(expected):
                raise PostTaskCheckpointChanged(f"post-task checkpoint changed for {task_id}")
            if refresh and (not is_root_post_task(current) or current.get("root_task_id") != existing.get("root_task_id")):
                raise PostTaskCheckpointChanged(f"cost owner changed for {task_id}")
            if refresh or _last_word is not None:
                patch = {**cost_fields, "root_phase_checkpoint": checkpoint_patch}
            return project_root_post_task_checkpoint_fields(current, patch)
        try:
            stored = write_task_result(
                authority_root,
                task_id,
                str(existing.get("status") or ("running" if split else task.get("status") or STATUS_COMPLETED)),
                _field_projector=project, _last_word=_last_word,
                root_task_id=str(task.get("root_task_id") or task_id),
                parent_task_id=task.get("parent_task_id"),
                budget_drive_root=str(authority_root),
                child_drive_root=child,
                **({"task_attempt": attempt} if attempt is not None else {}),
                project_id=str(task.get("project_id") or ""),
                root_phase_checkpoint=checkpoint_patch,
                **cost_fields,
            )
        except Exception:
            if strict:
                raise
            log.debug("Failed to update root post-task checkpoint", exc_info=True)
        stored_checkpoint = (stored or {}).get("root_phase_checkpoint")
        stored_post_task = stored_checkpoint.get("post_task_synthesis") if isinstance(stored_checkpoint, dict) else None
        if post_task_synthesis_is_terminal(stored_post_task):
            finalized_event = {
                "type": "task_cost_finalized",
                "ts": utc_now_iso(),
                "task_id": task_id,
                "root_task_id": str(stored.get("root_task_id") or task.get("root_task_id") or task_id),
                "post_task_status": stored_post_task,
                # The typed stop disclosure rides the same event (owner Stop-now
                # during synthesis, restart recovery): absent when nothing stopped.
                **({"post_task_stop_reason": str(stored_checkpoint.get("post_task_stop_reason"))}
                   if stored_checkpoint.get("post_task_stop_reason") else {}),
                # ABI-3: cost pair CONVERTED from a possibly-legacy stored row
                # (deprecated-wins) — the event carries honest names only.
                **carry_cost_meta(stored),
                **{
                    field: stored[field]
                    for field in ("total_rounds", "prompt_tokens", "completion_tokens")
                    if field in stored
                },
            }
    if finalized_event is not None:
        try:
            append_jsonl(authority_root / "logs" / "events.jsonl", finalized_event)
        except Exception:
            log.warning("Failed to persist finalized task cost for %s", task_id, exc_info=True)
        else:
            # v6.74.0 (D3): the durable append above is the record of truth; the
            # live UI push is best-effort. `get_bridge()` ASSERTS `init()` was
            # called and raised in post-task contexts without a live bus
            # (benchmark workers, headless finalization) — pure log noise.
            # `try_get_bridge` pushes only when a bridge actually exists.
            try:
                from supervisor.message_bus import try_get_bridge

                bridge = try_get_bridge()
                if bridge is not None:
                    # A bridge exists only in the server process, where the
                    # live RUNNING table is available for addressing.
                    from supervisor.log_addressing import address_handler_push

                    bridge.push_log(address_handler_push(authority_root, dict(finalized_event)))
            except Exception:
                log.debug("Live push of finalized task cost skipped for %s", task_id, exc_info=True)
    if refresh:
        return stored  # Publication belongs to the end, even if the cost write lost its race.
    settle_terminal_projection(authority_root, task_id, task=task, event_queue=event_queue)
    if stored is None:
        # The write failed: nothing was stored, and the contract is "the record
        # actually stored, if any" — a pre-existing row must not impersonate a
        # persisted checkpoint (callers treat None as "not persisted").
        return None
    # Settlement writes receipts/retirement and can race another enrichment.
    # Never hand a caller the pre-settlement obligation as current authority.
    try:
        return load_task_result(authority_root, task_id, strict=True)
    except Exception:
        if strict:
            raise
        log.warning("Failed to read settled root post-task checkpoint for %s", task_id, exc_info=True)
        return None


# Compatibility exports: the continuation owns no synthesis or result lock.
from ouroboros.terminal_projection import (  # noqa: E402, F401
    SETTLEMENT_NONE, SETTLEMENT_DEFERRED, SETTLEMENT_SETTLED,
    clear_terminal_projection_obligation as _clear_terminal_projection_obligation,
    settle_terminal_projection,
)


def _root_post_task_phase(env: Any, task: Dict[str, Any]) -> str:
    if not is_root_post_task(task):
        return ""
    task_id = str(task.get("id") or task.get("task_id") or "")
    roots = root_checkpoint_roots(env, task)
    existing = load_task_result(roots[0], task_id) if roots and task_id else None
    checkpoint = existing.get("root_phase_checkpoint") if isinstance(existing, dict) else None
    return str(checkpoint.get("post_task_synthesis") or "") if isinstance(checkpoint, dict) else ""


def root_post_task_already_completed(env: Any, task: Dict[str, Any]) -> bool:
    return post_task_synthesis_is_terminal(_root_post_task_phase(env, task))
