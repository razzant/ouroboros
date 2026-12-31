"""Continuation of a finished delegated run: ``delegate_start``'s ``continue_from=<run_id>``.

A delegated run stops for many reasons — its wall-clock cap, a vendor
subscription limit, a crash of the harness or of this host, a cancel, a
question its route could not ask mid-run — and the work it did is worth
finishing. This module is the ONE gate such a start passes, the ONE author of
the facts that bind the new run to its predecessor and the owner of the
same-tree hand-over. HOW the new run remembers the old one belongs to the
engine (``continueFrom``: the same native session, a session moved to another
account, or an evidence packet); the host decides only WHETHER this task may
continue that run and WHAT the continuing child is told.

Floor invariants, read from durable custody (each refusal is typed and a
definite no-run):

1. own task line — the run is this task's, or this task is its host-confirmed
   automatic retry successor (``delegate_shared.retry_result_status``), or a
   root the owner's Continue created from the run's tree root (the recorded
   ``continued_by`` binding, ``owner_continue.recorded_continuation``); room or
   folder equality grants nothing, and a review panel's run is never a task's;
2. terminal — the run's terminal is observed (its money may still settle) and no
   successor already continues it (one writer at a time);
3. no pending-ambiguous apply — an apply intent without a disposition means
   the tree MAY already carry its patch;
4. authority does not widen — native access is not wider than the run's
   recorded access, and a writing run writes for the target the old run held.
   An omitted ``access`` keeps that recorded access (``inherited_access``),
   so a continuation never refuses itself; an explicit one is the caller's;
5. a Persistent run keeps its mode and exact harness and model, regardless
   of carrier (``persistent_reasoning``); this does not pin the account.

Everything else is a FACT, never a refusal: the cause (any terminal cause), an
unread result, the patch disposition, another actor, route or configuration, a
changed or partially verified work order. The facts reach the parent in the
started payload and the continuing child in its PROMPT
(``continuation_prompt``) — never in ``instructions``, which a resumed vendor
session may keep from its first request. For the same reason every ordinary
continuation's prompt restates THIS run's access and workspace binding once it
is provisioned (``with_run_binding``, #2513); the persisted access line scopes
such facts to one run.

Same tree: while the predecessor's private execution snapshot is undisposed,
the successor runs IN it (same path, same baseline, no new snapshot) and its
own capture (``capture_id``) is the one cumulative patch. Its STARTED row
supersedes the predecessor's capture (``delegate_custody._supersede``); the
claim re-checks the predecessor under the snapshot's one disposition lock, the
lock every apply/reject takes, so a hand-over and a disposition never
interleave, and a superseded predecessor can be neither applied nor rejected.
A predecessor that ran on a remote engine's staged copy left its work on that
host: under the same lock its own capture brings it into the snapshot first
(``_remote_result_home``), or the start is refused before anything is recorded
or sent, and the host copy keeps that work; a start that reaches staging
without that capture is refused there, unsent (``unreturned_predecessor``).
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, NamedTuple, Optional, Tuple

from ouroboros import delegate_custody as custody
from ouroboros.delegate_shared import SubagentSelectionError
from ouroboros.route_spec import is_model_context_selector

log = logging.getLogger(__name__)

# The engine's start-schema key: present in ``GET /v2/agent-capabilities``
# ``runControlKeys`` exactly when the serving engine can continue a run.
ENGINE_CONTINUE_KEY = "continueFrom"
CARRIER_PREFERENCES = ("auto", "packet")

REFUSAL_SOURCE_UNKNOWN = "continuation_source_unknown"
REFUSAL_SOURCE_NOT_OWNED = "continuation_source_not_owned"
REFUSAL_SOURCE_NOT_TERMINAL = "continuation_source_not_terminal"
REFUSAL_SUPERSEDED = "continuation_superseded"
REFUSAL_APPLY_AMBIGUOUS = "continuation_apply_ambiguous"
REFUSAL_AUTHORITY_WIDENED = "continuation_authority_widened"
REFUSAL_TARGET_MISMATCH = "continuation_target_mismatch"
REFUSAL_SNAPSHOT_MISSING = "continuation_snapshot_missing"
REFUSAL_SNAPSHOT_RELEASED = "continuation_snapshot_released"
REFUSAL_ENGINE_UNSUPPORTED = "continuation_engine_unsupported"
REFUSAL_REMOTE_RESULT_UNREAD = "continuation_remote_result_unread"

_PAYLOAD_SNAPSHOT_RECOVERY = (
    "Inspect the prior result and preserve the edits you need. Apply or reject any outstanding patch with "
    "integrate_delegated_patch. Start a new delegate_start with root='skill_payload' and the same bucket and skill_name without continue_from."
)

_ACCESS_RANK = {"readonly": 0, "workspace_write": 1, "full": 2}
# Advice for the continuing child: one sentence per fact that no longer refuses.
_ADVICE = {
    "result_unread": ("Your previous final result was never read to its end by your supervisor: put "
                      "everything it must know into your final answer of this run."),
    "executor_changed": ("This run may use a different actor, route or configuration than the previous "
                         "one: trust what the workspace and recorded results show over remembered details."),
    "work_order_changed": ("Your supervisor's configured assignment differs from the one the previous run "
                           "was bound to: where they differ, the current assignment and this prompt govern."),
    "work_order_partial": ("The previous run's assignment was delivered only partially and its source ranges "
                           "are not fully verified: ask for any part you need instead of guessing it."),
}


class AdoptedSnapshot(NamedTuple):
    """The predecessor's undisposed execution snapshot, reused as this run's root."""

    snapshot_id: str
    baseline_sha: str
    path: str
    adopted_from: str
    excluded_untracked: tuple = ()  # the snapshot's own exclusions, for the start receipt
    restore: bool = False  # its checkout was released (or left half-made): the hand-over checks it out again
    copy_root: str = ""  # Full root of the predecessor snapshot explicitly adopted for this start.


class ContinuationStart(NamedTuple):
    """Everything one continuation start contributes beyond an ordinary start."""

    facts: Dict[str, Any] = {}       # parent-facing: the started payload's ``continuation``
    prompt: str = ""                 # wire prompt: host facts + the caller's continuation text
    request: Dict[str, Any] = {}     # wire keys: ``continueFrom`` (+ ``continueCarrier``)
    custody: Dict[str, Any] = {}     # START_REQUESTED/STARTED: lineage + same-tree capture identity
    snapshot: Optional[AdoptedSnapshot] = None
    note: str = ""                   # the caller's text, for the prompt once the run is bound
    words: str = ""                  # my human's rows of the starter's set, all of them (``continuation_words``)
    owner_rows: Dict[str, Any] = {}  # what ``words`` printed, for its START_REQUESTED (``start_owner_evidence``), and
                                     # the ``gaps`` of that read, which are no words: ``bind_continuation_memory`` tells them
    folder: Optional[str] = None    # fixed read scope: thread folder ("" if unknown) or payload target
    heads: Optional[list] = None    # a continuation's: the held heads its instructions hand to its prompt
    thread: Optional[Dict[str, Any]] = None  # a plan turn's: the engine's own record of its thread (``GET /v2/threads/:id``)


NO_CONTINUATION = ContinuationStart()
CUSTODY_KEYS = ("continuation_of", "capture_id", "snapshot_task_id", "thread_id",
                "execution_mode", "effective_access", "authority_ceiling", "promotion")


def earlier_held_heads(drive: Any, token: str) -> bool:
    """Only this continuation line's indexed STARTs can establish heads to retire."""
    from ouroboros.delegate_custody_current import run

    seen = set()
    while token and token not in seen:
        seen.add(token)
        row = run(drive, token)
        if row is None:
            break
        if row.request_event.get("held_heads"):
            return True
        token = row.continuation_of
    return False


def _task_line(ctx: Any, drive: Any, state: Dict[str, Any], entry: Any) -> str:
    """How this task holds the run: ``own``, ``retry_successor``, ``owner_continue`` or ""."""
    reader = str(getattr(ctx, "task_id", "") or "")
    if not reader or not entry.task_id or entry.review_owned:
        return ""
    if reader == entry.task_id:
        return "own"
    from ouroboros.delegate_shared import retry_result_status

    status, _entry, predecessor = retry_result_status(ctx, drive, entry.run_id, state=state)
    if status == custody.OWNED and predecessor:
        return "retry_successor"
    from ouroboros.owner_continue import recorded_continuation

    return "owner_continue" if recorded_continuation(drive, entry.root_task_id or entry.task_id, reader) else ""


# ``owner_continue.continuation_eligibility`` refusals a later fact may still turn into an offer: a budget whose close
# is not recorded yet, a deadline that cannot be read, a non-completed end (or a rail's) whose cause is neither an owner
# stop, a hard limit nor a recorded technical cause, or an adopted answer without a bound delivery proof.
# An ordinary completed row is ``author_finished`` before that test. ``every_offer`` holds them as offers;
# the registration reading does not.
_UNDECIDED_OFFERS = frozenset({"execution_budget_unknown", "deadline_unknown", "interruption_cause_unrecorded",
                               "finalization_delivery_unconfirmed", "resource_refusal_continue_unconfirmed"})


def still_continuable(drive: Any, entry: Any, live_task_ids=None, *, recoverable_handles=(),
                      every_offer: bool = False, ownership: Any = None) -> bool:
    """Retain a registration until its owner line and every root's Continue offer end.

    Each root of the recorded Continue chain (the original root and every
    successor it admitted) can be offered Continue after a technical break, so
    the offer is read at every settled member the walk reaches, not only at the
    run's own root; child tasks never carry an offer. An author's stop is offered Continue, but that offer adds
    no hold here: its line keeps a finished root's ordinary retention (every other check below still applies),
    and its successor's work order says so. An admitted claim is followed below, like any other. A row-only offer
    adds no lifetime hold; retention, Keep, custody and successor holds remain.
    ``every_offer`` is the stricter reading a managed document's release needs (``delegate_documents``): any
    offer holds, an author's stop included, and so does one whose eligibility a later fact may still decide
    (``_UNDECIDED_OFFERS``); the registration reading above never passes it.

    The sweep supplies its live census and exact reserved handles. Addressed result
    reads validate retry and Continue edges; missing/changed evidence keeps the
    registration. A caller rechecking under the queue lock passes the signed
    reads its unlocked check prepared, not the earlier verdict. This observation
    grants no continuation or execution authority. A review holds by ``delegate_registration_policy.review_use``.
    """
    from ouroboros.delegate_registration_policy import review_use

    use = review_use(drive, entry)
    if not entry.run_id or use == "":
        return False
    if ((entry.task_id, entry.run_id, entry.invocation_id) in recoverable_handles
            or (entry.task_id, entry.run_id, "") in recoverable_handles):
        return True
    if live_task_ids is None or not entry.task_id or use == "owed":
        return True
    from ouroboros.remote_stops import maintained

    if maintained(entry):  # a Settings probe's own operation: no task line or Continue offer can hold it
        return False
    from types import SimpleNamespace
    from ouroboros.owner_continue import AUTHOR_STOP_CAUSE, continuation_offer, recorded_continuation
    from ouroboros.task_status import SETTLED_STATUSES, load_effective_task_result
    from supervisor import queue
    from supervisor.queue_transitions import _live_retry_target_locked
    from supervisor.task_ownership import TaskOwnershipRead, prepare_retry_chain

    def resolved(row: Any) -> bool:
        # A timeout-retried task is rewritten `interrupted` naming its retry
        # (task_reaper); its line continues in that retry, followed below.
        return bool(row) and (row.get('status') in SETTLED_STATUSES or (
            row.get('status') == 'interrupted' and bool(row.get('superseded_by'))
            and row.get('superseded_by') == row.get('retry_task_id')))

    live = set(live_task_ids)
    reads = ownership if ownership is not None else TaskOwnershipRead(drive)
    root = entry.root_task_id or entry.task_id
    pending, seen = [entry.task_id, root], set()
    try:
        local_queue = queue.owns_live_queue(drive)
        if local_queue:
            with queue._queue_lock:
                live.update(str(row.get('id') or '') for row in queue.PENDING)
                live.update(queue.ADMISSION_RESERVATIONS)
        while pending:
            task_id = pending.pop()
            if task_id in seen:
                continue
            seen.add(task_id)
            if task_id in live:
                return True
            current = reads.load(task_id)
            if entry.review_owned:
                from ouroboros.obligations import review_collection_pending
                from ouroboros.plan_record import collection_pending

                if review_collection_pending(current) or collection_pending(current.get("plan_record")):
                    return True  # an open review or plan ask can outlive its author
            if not resolved(current):
                return True
            if local_queue and queue.task_has_live_ownership(task_id, ownership=reads):
                return True
            prepare_retry_chain(queue, task_id, reads.load)
            # The supplied census also covers reserved/recoverable tasks absent
            # from the process's queue maps. Their durable rows bind retry edges.
            census = SimpleNamespace(PENDING=[dict(row, id=tid) for tid, row in reads.rows.items()
                                             if tid in live], RUNNING={},
                                     QUEUE_MAX_RETRIES=queue.QUEUE_MAX_RETRIES)
            with queue._queue_lock:
                leaf, _ = _live_retry_target_locked(census, task_id, results=reads)
            if leaf in live or any(not resolved(row) for row in reads.rows.values()):
                return True
            if leaf != task_id:
                pending.append(leaf)
            claim = current.get('continued_by')
            if claim:
                successor = claim.get('successor_task_id') if isinstance(claim, dict) else ''
                if (not successor or successor in seen
                        or not recorded_continuation(drive, task_id, successor)):
                    return True
                pending.append(successor)
            else:  # the offer exactly as the task card reads it (a retry leaf's end)
                offer = continuation_offer(load_effective_task_result(drive, task_id, materialize_artifacts=False)
                                           or current, task_id)
                if offer['eligible'] and (every_offer or offer.get('cause') != AUTHOR_STOP_CAUSE):
                    return True
                if every_offer and offer.get('refusal') in _UNDECIDED_OFFERS:
                    return True
        return not reads.unchanged(reads.rows)
    except Exception:
        log.debug('Registration continuation authority unavailable for %s', entry.run_id, exc_info=True)
        return True


def _read_predecessor(drive: Any, token: str) -> Tuple[Any, str]:
    """Addressed custody row or read problem; a known missing row has no read problem."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.store import StoreError

    try:
        return run(drive, token), ""
    except (StoreError, OSError, ValueError):
        return None, f"The custody of run {token!r} could not be read; nothing was sent. Continue it again."


def predecessor_for_start(ctx: Any, run_id: Any) -> Any:
    """One selection read for inherited plan mode and reasoning mode, before the floor binds the run."""
    prior, problem = _read_predecessor(custody.custody_root(ctx), str(run_id or "").strip())
    if problem:
        raise SubagentSelectionError(REFUSAL_SOURCE_UNKNOWN, problem, {"definitely_unrun": True})
    return prior


def bind_continuation(ctx: Any, drive: Any, run_id: str, *, actor: Dict[str, Any], route: Any,
                      authority: Any, target_root: str,
                      canonical_work_order_fingerprint: str = "", plan_promotion: bool = False,
                      _prior: Any = None) -> Tuple[Dict[str, Any], str, str]:
    """``(facts, refusal_code, detail)``: the floors, from durable custody only.

    Nothing here reads the engine, so a daemon that is gone cannot turn an
    unknown run into an admitted one; ``facts`` is complete only when
    ``refusal_code`` is empty. ``start_binding`` passes the row just read for
    this binding, so source, mode and snapshot decisions all use the same row.
    """
    rid = str(run_id or "").strip()
    entry, problem = (_prior, "") if _prior is not None else _read_predecessor(drive, rid)
    if entry is None:
        return {}, REFUSAL_SOURCE_UNKNOWN, problem or _missing_predecessor(rid)
    from ouroboros.delegate_plan import promotion_permitted

    promoted = plan_promotion and promotion_permitted(
        ctx, entry, authority, target_root, str(actor.get("authority_fingerprint") or ""))
    if plan_promotion and not promoted:
        return {}, REFUSAL_AUTHORITY_WIDENED, "Plan implementation requires its starter and the recorded, still-current authority ceiling."
    line = _task_line(ctx, drive, {rid: entry}, entry)
    if not line:
        return {}, REFUSAL_SOURCE_NOT_OWNED, (
            f"Run {rid} belongs to task {entry.task_id or 'unknown'}"
            + (" (a review panel's run)" if entry.review_owned else "")
            + ", and this task is neither its owner, its confirmed retry successor, nor a root the "
            "owner's Continue created from its task tree.")
    if entry.terminal_state not in custody.TERMINAL_STATES:  # execution ended; money may still be pending (#1969)
        return {}, REFUSAL_SOURCE_NOT_TERMINAL, (
            f"Run {rid} has no observed terminal on its custody rows (state {entry.terminal_state or 'not observed'!r}): "
            "it may still be live. Wait on it with delegate_wait or cancel it and verify the receipt; "
            "never start a second writer over a run that may still be running.")
    if entry.superseded_by:
        return {}, REFUSAL_SUPERSEDED, (
            f"Run {rid} was already continued by run {entry.superseded_by}, which holds its snapshot and "
            "work now; continue from that run instead.")
    if entry.patch_apply_pending:
        from ouroboros.delegate_capture_job import ordinary_git

        step = ("First call integrate_delegated_patch for it with decision='apply': an earlier Git apply it can prove "
                "is recorded without changing a file. Only if that call answers APPLY_AMBIGUOUS, inspect the tree and "
                "resolve it with acknowledge_ambiguous=true" if ordinary_git(entry)
                else "Resolve it through integrate_delegated_patch(acknowledge_ambiguous=true)")
        return {}, REFUSAL_APPLY_AMBIGUOUS, (
            f"Run {rid} has a pending apply intent with no disposition: the tree MAY already carry its patch. "
            f"{step} before continuing.")
    this_access = str(getattr(authority, "access", "") or "")
    if (entry.access not in _ACCESS_RANK or this_access not in _ACCESS_RANK
            or _ACCESS_RANK[this_access] > _ACCESS_RANK[entry.access]) and not promoted:
        return {}, REFUSAL_AUTHORITY_WIDENED, (
            f"Run {rid} ran with access {entry.access or 'unrecorded'!r}; this start derives "
            f"{this_access or 'unrecorded'!r}. A continuation may keep or lower native access, never widen it"
            + ("; omit access to keep the run's own." if entry.access in _ACCESS_RANK else "."))
    ref = entry.resource_ref if isinstance(entry.resource_ref, dict) else {}
    if (this_access != "readonly" or ref.get("root") == "skill_payload") and (
            not entry.target_root or entry.target_root != str(target_root or "")):
        return {}, REFUSAL_TARGET_MISMATCH, (
            f"Run {rid} wrote for {entry.target_root or 'an unrecorded target'}; this task's present target is "
            f"{target_root or 'unrecorded'}. A writing continuation writes for the target the prior run held.")
    from ouroboros.persistent_reasoning import continuation_refusal

    code, detail = continuation_refusal(entry, actor, route, getattr(authority, "mode", None))
    if code:
        return {}, code, detail
    needs_disposition = bool(entry.snapshot_id or (
        ref.get("workspace_kind") == "directory" and ref.get("strategy") == "copy"))
    advice: List[str] = []
    if custody.output_unread(entry):  # read facts, not money
        advice.append("result_unread")
    if (not entry.selected_subagent_id or entry.selected_subagent_id != str(actor.get("selected_subagent_id") or "")
            or entry.route_id != str(getattr(route, "route_id", "") or "")
            or entry.config_fingerprint != str(actor.get("config_fingerprint") or "")):
        advice.append("executor_changed")
    canonical = str(canonical_work_order_fingerprint or "")
    if canonical and canonical != entry.work_order_fingerprint:
        advice.append("work_order_changed")
    if str(custody.work_order_source_verification(entry).get("status") or "") == "cannot_verify":
        advice.append("work_order_partial")
    facts: Dict[str, Any] = {
        "continuation_of": rid,
        "cause": entry.terminal_reason or entry.terminal_state,
        "prior_terminal_state": entry.terminal_state,
        "prior_terminal_reason": entry.terminal_reason,
        "prior_owner_task_id": entry.task_id,
        "task_line": line,
        "prior_patch_disposition": entry.patch_disposed or ("undisposed" if needs_disposition else "not_applicable"),
        "prior_target_root": entry.target_root,
        "prior_access": entry.access,
        "prior_baseline_sha": entry.baseline_sha,
        "prior_output": custody.output_disposition(entry),
        "prior_actor": entry.selected_subagent_id,
        "prior_route": entry.route_id,
        "prior_work_order_fingerprint": entry.work_order_fingerprint,
        "advice": advice,
    }
    return facts, "", ""


def _missing_predecessor(rid: str) -> str:
    return (f"No durable custody record names run {rid!r} on this drive; a continuation binds to a "
            "run this task can prove it holds.")


def inherited_access(ctx: Any, run_id: Any) -> Optional[str]:
    """The lowering an omitted ``access`` takes on ``continue_from``: the run's recorded access.

    The selected snapshot only ever lowers (``validate_subagent_snapshot``), so the start
    runs at the narrower of today's captured profile and the continued run's, and the
    task's own authority still shapes it (``_derive_authority``). ``full``, an unrecorded
    access or unreadable custody inherits nothing: the floors above answer those.
    """
    from ouroboros.configured_subagents import SESSION_ACCESS_LOWERING
    from ouroboros.delegate_custody_current import run

    drive = custody.custody_root(ctx)
    try:
        entry = None if custody.custody_log_unreadable(drive) else run(drive, str(run_id or "").strip())
    except Exception:
        log.debug("Continued run's access unavailable for %s", run_id, exc_info=True)
        return None
    access = str(getattr(entry, "access", "") or "")
    return access if access in SESSION_ACCESS_LOWERING else None


def inherited_processing(entry: Any, route: tuple) -> Optional[str]:
    """The tier a ``continue_from`` placed on ``route`` keeps: the continued run's captured one ('' when it asked for
    none); None when it recorded none or the new route falls outside the original choice."""
    from ouroboros.execution_domain import recorded_ref
    from ouroboros.model_slots import ACCELERATED_TIERS
    from ouroboros.remote_placement import session_processing
    from ouroboros.supervisor_route import agent_tier_on_route, processing_source

    captured = getattr(entry, "processing_preference", None)
    if not isinstance(captured, str):
        return None
    captured = captured.strip().lower()
    if captured not in ACCELERATED_TIERS:
        return captured
    source = processing_source(getattr(entry, "processing_source", None))
    chosen = source.get("processing_chosen_on")
    tier = session_processing(captured, entry.route_id, recorded_ref(entry), chosen_on=chosen,
                              model=getattr(entry, "model", ""), profile_id=getattr(entry, "profile_id", ""),
                              recipient=source.get("processing_recipient"))
    return agent_tier_on_route(tier, chosen, route) or None


def payload_predecessor(ctx, drive, token, selector_root, bucket, skill_name):
    """Resolve the selector from custody, not from the active workspace or a new payload."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.delegate_shared import _fail

    if custody.custody_log_unreadable(drive):
        return None, _fail("delegate_start", REFUSAL_SOURCE_UNKNOWN,
                           "The custody log cannot be read to bind the continuation.", definitely_unrun=True)
    prior = run(drive, token)
    ref = prior.resource_ref if prior is not None else {}
    if ref.get("root") != "skill_payload":
        refusal = _fail("delegate_start", "continuation_resource_conflict",
                        "A payload selector can only continue a recorded payload run.",
                        definitely_unrun=True) if selector_root else None
        return None, refusal
    if not _task_line(ctx, drive, {token: prior}, prior):
        return None, _fail("delegate_start", REFUSAL_SOURCE_NOT_OWNED,
                           "The payload run does not belong to this task line.", definitely_unrun=True)
    if selector_root and (str(bucket).strip(), str(skill_name).strip()) != (ref.get("source"), ref.get("skill_name")):
        return None, _fail("delegate_start", "continuation_resource_conflict",
                           "Use the recorded payload selector exactly, or omit root, bucket and skill_name.",
                           definitely_unrun=True)
    return prior, None


def _payload_baseline_refusal(entry, authority, requested_mode):
    """Check the original payload base; only a plain start may take a new one."""
    from ouroboros.skill_loader import SkillPayloadUnreadable
    from ouroboros.tools.delegate_integration import payload_content_hash

    if requested_mode == "plan":
        return "plan_mode_required", "Start a new plan without continue_from; this payload run has no plan thread."
    if authority.access != "readonly" and entry.patch_disposed:
        return REFUSAL_SNAPSHOT_RELEASED, "No undisposed payload snapshot to continue. Start a new run for the current payload."
    if authority.access != "readonly" and not entry.snapshot_id:
        return REFUSAL_SNAPSHOT_MISSING, "The run has no recorded payload snapshot; no new baseline was taken."
    baseline = entry.resource_ref.get("payload_hash")
    if baseline:
        try:
            if payload_content_hash(entry.target_root) == baseline:
                return "", ""
        except (OSError, ValueError, SkillPayloadUnreadable):
            return "payload_baseline_unverifiable", "The live skill payload could not be hashed."
        return "payload_baseline_drift", (
            "The live skill payload differs from the original snapshot baseline. The retained work stays separate; "
            "reconcile it explicitly before starting from new live bytes.")
    return "payload_baseline_unverifiable", "This run has no recorded payload baseline hash."


def _adopted_snapshot(entry: Any, authority: Any) -> Tuple[Optional[AdoptedSnapshot], str, str]:
    """The predecessor's undisposed snapshot a WRITING continuation runs in, or a refusal."""
    from ouroboros import work_domain
    from ouroboros.configured_subagents import SESSION_ACCESS_PROFILES

    if (str(getattr(authority, "access", "") or "") not in SESSION_ACCESS_PROFILES
            or not entry.snapshot_id or entry.patch_disposed):
        return None, "", ""
    try:
        from ouroboros.subagent_worktrees import checkout_whole, find_execution_snapshot

        record = find_execution_snapshot(entry.snapshot_id) or {}
        exists = bool(entry.execution_root and work_domain.exists(Path(entry.execution_root)))
    except Exception as exc:
        record = {"error": f"{type(exc).__name__}: {exc}"}
    # A checkout released after its saved capture comes back at the hand-over from commit C.
    if (not record.get("path") or not entry.execution_root or not entry.baseline_sha
            or not (exists or record.get("result_sha"))):
        recovery = (_PAYLOAD_SNAPSHOT_RECOVERY if entry.resource_ref.get("root") == "skill_payload" else
                    "Apply or reject its captured patch with integrate_delegated_patch, then continue "
                    "again: the next continuation starts from a fresh snapshot of the target.")
        return None, REFUSAL_SNAPSHOT_MISSING, (
            f"Run {entry.run_id}'s private snapshot {entry.snapshot_id} is gone or unreadable "
            f"({record.get('error') or 'no registry entry or directory'}), so its work cannot be continued in "
            f"the same tree. {recovery}")
    return AdoptedSnapshot(entry.snapshot_id, entry.baseline_sha, entry.execution_root, entry.run_id,
                           tuple(record.get("excluded_untracked") or ()), not checkout_whole(record),
                           str(record["path"])), "", ""


def continuation_prompt(facts: Dict[str, Any], caller_text: str, run_binding: str = "", words: str = "") -> str:
    """The continuing child's prompt: carrier-neutral host facts, then the caller's text.

    The engine puts its own notice (which carrier, what stopped) in front; this
    block states only what the host knows about the tree and the old result,
    ``run_binding`` this run's access and workspace (``with_run_binding``), and
    ``words`` my human's rows, a paragraph of their own between the binding and
    the caller's text (``continuation_words``).
    """
    rid, workspace = facts.get("continuation_of"), str(facts.get("workspace") or "")
    disposition = str(facts.get("prior_patch_disposition") or "")
    if workspace == "same_snapshot":
        tree = ("You continue in the SAME private snapshot the previous run worked in (same path, same "
                "baseline): everything it changed there is still there, and one cumulative patch of the whole "
                "work is captured when you finish."
                + (" Its checkout was restored from the saved result, so files Git ignores that the result never "
                   "added (environments, build outputs) and its .review-evidence/ files are not here; that "
                   "evidence stays retained beside its capture." if facts.get("checkout") == "recreated" else ""))
    elif disposition == "applied":
        tree = ("Its captured changes were APPLIED to the target, so the tree you start from contains them: "
                "do not redo or re-apply that work.")
    elif disposition == "rejected":
        tree = "Its captured changes were REJECTED: the tree you start from does NOT contain them."
    elif disposition == "evidence_retained":
        tree = ("It was an evidence-only investigation in a private copy: none of its changes are in the tree "
                "you start from; they are retained as evidence.")
    elif disposition == custody.NO_CHANGES:
        tree = "Its result held exactly the files its private copy started from: it changed no files to look for."
    elif disposition == "undisposed":
        tree = ("Its captured changes are NOT in the tree you start from: they wait for your supervisor's "
                "decision, so do not assume them.")
    elif str(facts.get("prior_access") or "readonly") == "readonly":
        tree = "It was read-only: it changed no files."
    else:
        tree = ("It wrote DIRECTLY into the target: the tree you start from already contains whatever it "
                "changed. Do not redo or re-apply that work.")
    reason = facts.get("prior_terminal_reason")
    lines = [
        f"HOST FACTS FOR THIS CONTINUATION OF RUN {rid}: that run settled {facts.get('prior_terminal_state')}"
        + (f" (reason {reason})" if reason else "") + f" and is not running. {tree}",
        "Check the workspace as it is NOW before repeating a step; a step that was cut off may or may not "
        "have taken effect.",
        *(_ADVICE[code] for code in facts.get("advice") or () if code in _ADVICE),
    ]
    text = "\n".join(lines)
    if run_binding:
        text += "\n\nTHIS RUN'S ACCESS AND WORKSPACE (current host facts of this turn):" + run_binding
    if words:
        text += "\n\n" + words
    note = str(caller_text or "").strip()
    return f"{text}\n\n{note}" if note else text


def continuation_words(ctx: Any, evidence: Optional[Dict[str, Any]] = None) -> str:
    """The continuation tail: every row of my human's of the starter's set (a continuation is a handoff: the room read
    live), each with the message it replies to, under the session heading with the host's closing line
    (``subagent_work_order.continuation_words_tail``); ``evidence`` collects what it prints, so this request's own
    instructions name each body shown here whole instead of printing it again. The continuing session must hold the
    words in this very request whatever the engine then chooses: ``auto`` falls back from a native session to a fresh
    one, and ``packet`` always starts one, that reads only the line's earlier prompts, cut to the engine's index budget
    and without their instructions; a plan thread re-briefs a new lane from earlier prompts the same way. A START of
    the line, or a live frame, may have given a row already: it rides again (in a resumed history a duplicate is the
    cheaper error). Linked conversation rows are separate: the final request takes them with its held heads
    after preparation, not with this owner-word evidence."""
    from ouroboros.subagent_work_order import continuation_words_tail

    return continuation_words_tail(ctx, evidence)


def run_start_evidence(root: Any, run_id: str) -> Optional[Tuple[set, set, list]]:
    """What ``run_id``'s own START records of my human's rows (``start_owner_evidence`` of its invocation record, the
    first START_REQUESTED row's facts): the printed versions, the live frames and the bodies shown whole by stamp
    (``start_bodies``: ``(event, words digest, stamp, proved)``). No earlier START of its ``continuation_of`` line
    counts: a continuation prints every current row in its own request (``continuation_words``) because the engine may
    give it a session holding no earlier one. A START from before that fact holds none: the stamps in its text prove no
    body. ``None`` when the START cannot be read."""
    from ouroboros.delegate_custody_current import run as current_run
    from ouroboros.delegate_invocation import invocation_record

    try:
        entry = current_run(root, run_id)
        record = invocation_record(root, entry.invocation_id) if entry else None
    except Exception:  # noqa: BLE001 — an unreadable START is one typed answer: None
        log.warning("START of run %s unreadable; every row rides", run_id, exc_info=True)
        return None
    if not isinstance(record, dict) or not isinstance(record.get("request"), dict):
        return None
    fact = record.get("start_owner_evidence") if isinstance(record.get("start_owner_evidence"), dict) else {}
    bodies = [tuple(body) for body in fact.get("bodies") or () if isinstance(body, list) and len(body) == 4
              and all(isinstance(part, str) and part for part in body[:3])]
    return (*({str(key) for key in fact.get(kind) or () if key} for kind in ("rows", "frames")), bodies)


def with_run_binding(start: ContinuationStart, authority: Any, binding: str, workdir: str,
                     inputs: str = "", *, named_notes: str = "", linked_rows: str = "",
                     selection: Any = None, prior_held: bool = False, linked_notice_only: bool = False) -> ContinuationStart:
    """Restate THIS run's access and workspace in an ordinary continuation's prompt (#2513).

    The engine's ``auto`` carrier may resume a native session that keeps an earlier
    request's instructions, whose binding named another run's root, scratch and access
    (a fresh snapshot, a lowering, in place after a copy). Every ordinary continuation,
    not only a changed root, so carries the exact text its own instructions got from the
    same renderers after provisioning, or, where none applies, the directory it starts
    in, plus this run's own selected ``input_files`` note. A new named-note selection
    and the heads its situation holds now (``start.heads``, whole, as its instructions were prepared and only name
    them: no earlier start proves one held) are sent only in the current prompt, which is read by both the native
    and packet carriers. A shared turn states a read problem or retirement of proven earlier heads: retained
    instructions are historical, not evidence that their notes are still held. Declared input supplies no selection.
    A plan-thread turn (no ``workspace`` fact) keeps its own contract, plus my human's rows (``words``),
    those heads and that note, even when the caller's text is empty. A turn owing any of them, or a
    promotion (whose access the thread's first instructions do not hold), restates this turn's typed
    access, without inventing a new binding or cwd: only a promotion of the plan's own private copy
    (``start.snapshot``) adds the binding its instructions got, naming the scratch a full-access turn owns,
    else none (a thread's turn carries no grant); one owing none is returned untouched, as a fresh start
    (``NO_CONTINUATION``, no facts) always is.
    """
    from ouroboros.delegate_start_instructions import access_instruction, no_copy_binding_instruction

    if not start.facts:
        return start
    heads = "".join(start.heads or ())
    status = ""
    if selection is not None and not heads:
        problem = bool(selection.problem or selection.entries)
        if problem or prior_held:
            state = "could not be read" if problem else "is empty"
            status = (f"[Host: the current linked or room-claiming note selection {state}. Any earlier automatically "
                      "held note heads remain history only and are not current on this turn.]")
    if not start.words:  # rows close with the gaps of their read; without rows those are host context too
        status = "\n\n".join(filter(None, (status, *start.owner_rows.get("gaps", ()))))
    # The state of held notes is host context. Keep the owner's heading and the caller's final direction intact.
    if "workspace" not in start.facts:
        if not ((linked_rows and not linked_notice_only) or start.words or inputs or named_notes or heads
                or start.facts.get("promotion")):
            # Notices may annotate a real turn, but not turn silence into a clarification or add ACCESS.
            if not start.prompt or not (status or linked_rows):
                return start
            return start._replace(prompt="\n\n".join(filter(None, (start.prompt, status, linked_rows))))
        current = access_instruction(authority.access, investigation=authority.investigation).strip() if authority else ""
        adopted = binding.strip() if start.facts.get("promotion") and start.snapshot is not None else ""
        prompt = "\n\n".join(part for part in (start.prompt, status, linked_rows, start.words, current, adopted, inputs)
                             if part)
    else:
        current = (access_instruction(authority.access, investigation=authority.investigation)
                   + (binding or no_copy_binding_instruction(workdir)) + inputs)
        words = "\n\n".join(part for part in (status, linked_rows, start.words) if part)
        prompt = continuation_prompt(start.facts, start.note, current, words)
    if named_notes or heads:
        from ouroboros.held_notes import HELPER_NOTE

        prompt = "\n\n".join(part for part in (prompt, heads, named_notes, HELPER_NOTE) if part)
    return start._replace(prompt=prompt)


def continuation_floors(ctx: Any, drive: Any, token: str, *, requested_mode: Any = None,
                        **binding: Any) -> Tuple[Any, Dict[str, Any], str, str]:
    """``(prior, facts, code, detail)``: ``bind_continuation``'s floors over one fresh read of the continued run.
    Custody alone: ``_delegate_start`` binds them before any engine is reached, and ``start_binding`` again on its
    own read once an engine serves the start."""
    prior, problem = _read_predecessor(drive, token)
    if prior is None:
        return None, {}, REFUSAL_SOURCE_UNKNOWN, problem or _missing_predecessor(token)
    return (prior, *bind_continuation(ctx, drive, token, plan_promotion=prior.mode == "plan" and requested_mode == "agent",
                                      _prior=prior, **binding))


def floor_refusal(ctx: Any, token: str, code: str, detail: str) -> Any:
    """A continuation refused before any snapshot or registration: a definite no-run with its start-blocked row."""
    from ouroboros.delegate_evidence import record_start_blocked
    from ouroboros.delegate_shared import _fail

    record_start_blocked(ctx, str(getattr(ctx, "task_id", "") or ""), code)
    return _fail("delegate_start", code, detail, continue_from=token, definitely_unrun=True)


def engine_continues(gateway: Any) -> bool:
    """Does the serving engine accept ``continueFrom`` (its run-start schema lists it)?"""
    keys = (gateway.agent_capabilities() or {}).get("runControlKeys")
    return isinstance(keys, list) and ENGINE_CONTINUE_KEY in keys


def start_binding(ctx: Any, drive: Any, token: str, *, gateway: Any, actor: Dict[str, Any], route: Any,
                  authority: Any, target_root: str, invocation_id: str, text: str, source_binding: Dict[str, Any],
                  coordination_context: str = "", carrier: Any = None,
                  canonical_work_order_fingerprint: str = "", requested_mode=None, override_plan_readiness=None,
                  plan_answers=None) -> Tuple[ContinuationStart, Optional[Any]]:
    """``(continuation, refusal)`` for ONE start: the floors, the engine bit, the tree.

    Decided before any snapshot or registration exists; a refusal is a definite
    no-run recorded as a start-blocked evidence row. The caller's continuation
    text is the configured session's coordination note, else the start prompt —
    never the canonical work order, which the old session (or the engine's
    evidence packet, or the plan thread) already holds, on a plan turn too; my
    human's rows ride beside it (``continuation_words``).
    """
    token = str(token or "").strip()
    prior, facts, code, detail = continuation_floors(
        ctx, drive, token, requested_mode=requested_mode, actor=actor, route=route, authority=authority,
        target_root=target_root, canonical_work_order_fingerprint=canonical_work_order_fingerprint)
    plan_turn = prior is not None and prior.mode == "plan"
    if not code and override_plan_readiness is not None and not plan_turn:
        code, detail = "plan_override_conflict", "override_plan_readiness requires a recorded plan predecessor."
    caller = coordination_context if bool(actor.get("compiled_work_order")) else text
    if not code and plan_turn:
        from ouroboros.delegate_plan import continuation
        from ouroboros.gateways.claudexor import ClaudexorUnavailable

        try:
            if route.route_id != prior.route_id or route.profile_id != prior.profile_id:
                raise ClaudexorUnavailable("plan_thread_route_mismatch", "Use the plan thread's recorded route and account.")
            bound = continuation(ctx, drive, prior, gateway, authority, actor, invocation_id, caller,
                override=override_plan_readiness, answers=plan_answers, carrier=carrier)
            if bound.snapshot:
                from ouroboros.delegate_source_coverage import inherit_source_obligations

                inherit_source_obligations(prior, source_binding)
            owner_rows: Dict[str, Any] = {}
            return bound._replace(words=continuation_words(ctx, owner_rows), owner_rows=owner_rows, heads=[]), None
        except ClaudexorUnavailable as exc:
            code, detail = exc.code, str(exc)
    adopted = None
    if not code:
        if prior.resource_ref.get("root") == "skill_payload":
            code, detail = _payload_baseline_refusal(prior, authority, requested_mode)
        if not code:
            adopted, code, detail = _adopted_snapshot(prior, authority)
    if not code and not engine_continues(gateway):
        code, detail = REFUSAL_ENGINE_UNSUPPORTED, (
            f"The serving Claudexor engine {getattr(gateway, 'engine_version', '') or '(unknown version)'} does "
            "not accept continueFrom, so the stopped run cannot be continued here. Start a plain new run whose "
            "prompt carries the remaining work, or continue after the engine is updated.")
    if code:
        return NO_CONTINUATION, floor_refusal(ctx, token, code, detail)
    entry = prior
    preference = str(carrier or "")
    facts.update(workspace="same_snapshot" if adopted else "fresh", carrier_preference=preference or "auto",
                 **({"checkout": "recreated"} if adopted and adopted.restore else {}))
    record = {"continuation_of": token}
    if adopted:
        from ouroboros.delegate_source_coverage import inherit_source_obligations

        inherit_source_obligations(entry, source_binding)
        record.update(capture_id=invocation_id, snapshot_task_id=entry.snapshot_task_id or entry.task_id)
    request = {"continueFrom": token, **({"continueCarrier": preference} if preference else {})}
    if (is_model_context_selector(entry.route_id, entry.model)
            and not is_model_context_selector(route.route_id, route.model)):
        # Claudexor 6.8.0 inherits model/models and strictModel as separate groups.
        # Leaving a chosen window clears its strictness. An empty map explicitly
        # selects the engine default instead of inheriting the old model or effort.
        request["strictModel"] = False
        if not route.model:
            request["models"] = {}
    if authority.access == "readonly" and entry.access != "readonly":
        from ouroboros.workspace_preflight import _route_row, route_grants_auxiliary_roots

        # Omission inherits the writer's live execution and auxiliary grants. Replace
        # the whole object with the ordinary read-only shape; scope still names the
        # current source, not the writer's private, possibly unapplied snapshot.
        execution = {"isolation": "envelope", "delegated": False}
        if route_grants_auxiliary_roots(_route_row(gateway, route.route_id)):
            execution["auxiliaryWritableRoots"] = []
        request["execution"] = execution
    read_scope = target_root if authority.access == "readonly" and entry.resource_ref.get("root") == "skill_payload" else None
    owner_rows = {}
    return ContinuationStart(
        facts=facts, prompt=continuation_prompt(facts, caller), request=request, custody=record, snapshot=adopted,
        note=caller, words=continuation_words(ctx, owner_rows), owner_rows=owner_rows,
        folder=read_scope, heads=[]), None


def replayed_custody(record: Dict[str, Any]) -> ContinuationStart:
    """A retry replays its recorded lineage; its body already carries the wire keys."""
    from copy import deepcopy

    return ContinuationStart(custody={key: deepcopy(record[key]) for key in CUSTODY_KEYS if key in record})


def retry_matches_caller_text(record: Dict[str, Any], text: str) -> bool:
    """A recorded prompt may hold more than its caller's text (a continuation's host facts, a fresh start's rows of
    the sources its held notes link), so its retry may name the caller's own text, whose digest the start recorded
    as its brief: a recorded fact, never a comparison of the two texts."""
    from hashlib import sha256

    return str(record.get("work_order_fingerprint") or "") == sha256(str(text).encode("utf-8")).hexdigest()


def _handover_refusal(drive: Any, row: Dict[str, Any]) -> Dict[str, Any]:
    """Re-check the predecessor at the claim, under the snapshot's disposition lock."""
    from ouroboros.delegate_custody_current import run

    rid, invocation = str(row.get("continuation_of") or ""), str(row.get("invocation_id") or "")
    prior = run(drive, rid)
    if prior is None or prior.terminal_state not in custody.TERMINAL_STATES:
        return {"reason": REFUSAL_SOURCE_NOT_TERMINAL, "detail": f"Run {rid} has no observed terminal."}
    if prior.superseded_by:
        return {"reason": REFUSAL_SUPERSEDED, "head": prior.superseded_by,
                "detail": f"Run {rid} was continued by run {prior.superseded_by} meanwhile; continue from it."}
    if prior.patch_disposed or prior.snapshot_id != str(row.get("snapshot_id") or ""):
        return {"reason": REFUSAL_SNAPSHOT_RELEASED, "detail": (
            f"Run {rid}'s snapshot was {prior.patch_disposed or 'rebound'} meanwhile. " +
            (_PAYLOAD_SNAPSHOT_RECOVERY if prior.resource_ref.get("root") == "skill_payload" else
             "Continue again (a fresh snapshot of the target is used once its patch is disposed)."))}
    if prior.patch_apply_pending:
        return {"reason": REFUSAL_APPLY_AMBIGUOUS, "detail": f"Run {rid} has a pending apply intent."}
    rival = next((str(item.get("invocation_id") or "") for item in custody.pending_invocations(drive)
                  if str(item.get("continuation_of") or "") == rid and item.get("capture_id")
                  and str(item.get("invocation_id") or "") != invocation), "")
    if rival:
        return {"reason": REFUSAL_SUPERSEDED, "pending_invocation_id": rival,
                "detail": f"Another continuation of run {rid} ({rival}) is already pending."}
    return {}


@contextmanager
def snapshot_handover(drive: Any, row: Dict[str, Any]) -> Iterator[Dict[str, Any]]:
    """Hold the snapshot's ONE disposition lock while the hand-over is re-checked
    and its START_REQUESTED row written; yields the refusal ({} = proceed)."""
    from ouroboros import work_domain
    from ouroboros.delegate_custody_current import run
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    prior = run(drive, str(row.get("continuation_of") or ""))
    if prior is None:
        yield {"reason": REFUSAL_SOURCE_UNKNOWN, "detail": "The continued run has no custody record."}
        return
    lock_path = custody.disposition_lock_path(drive, prior)
    try:
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        fd = acquire_exclusive_file_lock(lock_path, timeout_sec=20.0, owner_aware_stale=True)
    except Exception as exc:
        fd, busy = None, f" ({type(exc).__name__}: {exc})"
    else:
        busy = ""
    if fd is None:
        yield {"reason": "continuation_handover_busy",
               "detail": f"The continued run's snapshot lock is held or unavailable{busy}; retry after it completes."}
        return
    try:
        refusal = _handover_refusal(drive, row)
        from ouroboros.subagent_worktrees import find_execution_snapshot, recreate_snapshot_checkout

        # A released checkout, or the remnant of an interrupted release or restore, is checked out again.
        released = (find_execution_snapshot(str(row.get("snapshot_id") or "")) or {}).get("checkout_released")
        if not refusal and (released or not work_domain.exists(Path(str(row.get("execution_root") or "")))):
            try:
                recreate_snapshot_checkout(str(row.get("snapshot_id") or ""))
            except Exception as exc:
                refusal = {"reason": REFUSAL_SNAPSHOT_MISSING,
                           "detail": f"The continued run's checkout could not be restored from its saved result "
                                     f"({type(exc).__name__}: {exc}); nothing was started."}
        yield refusal or _remote_result_home(drive, str(row.get("continuation_of") or ""))
    finally:
        release_exclusive_file_lock(lock_path, fd)


def _remote_result_home(drive: Any, run_id: str) -> Dict[str, Any]:
    """Under the hand-over's lock: a predecessor that worked in a remote engine's staged copy has its result and
    evidence on that host, not in the snapshot its successor runs in, so its own capture (the one every collection
    makes under this lock: ``remote_workspace.mirror_result``, then the snapshot's result commit) runs first. ``{}``
    once it is captured; otherwise a refusal before any row or POST, and the host copy keeps the work."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.execution_domain import is_remote_ref

    prior = run(drive, run_id)
    ref = prior.engine_ref if prior is not None else {}
    if prior is None or not is_remote_ref(ref) or ref.get("workspace") or prior.patch_captured:
        return {}  # a remote workspace run worked where its successor works; a captured result is already here
    from ouroboros.tools.delegate_integration import capture_terminal_patch_for_drive

    try:
        block = capture_terminal_patch_for_drive(drive, prior, retain_investigation=False) or {}
    except Exception as exc:  # a capture that raised brought nothing home
        block = {"status": "failed", "note": f"{type(exc).__name__}: {exc}"}
    if getattr(run(drive, run_id), "patch_captured", False):
        return {}
    returned = block.get("remote_result") if isinstance(block.get("remote_result"), dict) else {}
    state = str(returned.get("state") or block.get("status") or "not captured")
    return {"reason": REFUSAL_REMOTE_RESULT_UNREAD,
            "remote_result": {key: returned[key] for key in ("state", "code") if returned.get(key)},
            "detail": (f"Run {run_id} worked on the remote engine {ref.get('connection')!r}, and its result could not "
                       f"be brought into the private snapshot this continuation would run in ({state}: "
                       f"{str(block.get('note') or '')[:300]}). Nothing was started; that work stays in its copy on "
                       "that host. Continue again once its engine can be reached.")}


def unreturned_predecessor(drive: Any, request: Dict[str, Any]) -> str:
    """The staging seam's check (``RemoteEngineGateway._prepare_start``): why a start that continues
    (``continueFrom``) a remote staged run IN that run's private snapshot may not be staged ("" when it may). Its
    claim's hand-over captures that run's work first (``_remote_result_home``); a start that reaches staging without it
    would send a copy lacking that work, so it is refused there before anything is sent. A reviewer seat's copy (no
    snapshot) comes home through its own seat capture instead."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.execution_domain import is_remote_ref

    rid = str(request.get(ENGINE_CONTINUE_KEY) or "")
    prior = run(drive, rid) if rid and drive is not None else None
    execution = request.get("execution") if isinstance(request.get("execution"), dict) else {}
    scope = request.get("scope") if isinstance(request.get("scope"), dict) else {}
    if (prior is None or prior.review_owned or prior.patch_captured or not prior.snapshot_id
            or not is_remote_ref(prior.engine_ref) or prior.engine_ref.get("workspace") or not prior.execution_root
            or prior.execution_root != str(execution.get("workspaceRoot") or scope.get("root") or "")):
        return ""
    return (f"This start continues run {rid} in its private copy, but that run's work on the remote engine "
            f"{prior.engine_ref.get('connection')!r} was never brought into the copy (its capture is still owed), so "
            "the copy sent would lack it. Nothing was sent; a continuation through delegate_start brings it home "
            "first.")


def disposition_refusal(drive: Any, entry: Any) -> str:
    """Why a run's captured patch may not be applied or rejected because of a hand-over."""
    if entry is None:
        return ""
    if entry.superseded_by:
        return (f"⚠️ INTEGRATE_DELEGATED_SUPERSEDED: run {entry.run_id} was continued by run "
                f"{entry.superseded_by} in the same snapshot; its work is part of that run's cumulative "
                "capture. Dispose that run instead; nothing was changed.")
    pending = next((str(item.get("invocation_id") or "") for item in custody.pending_invocations(drive)
                    if str(item.get("continuation_of") or "") == entry.run_id and item.get("capture_id")), "")
    if pending:
        return (f"⚠️ INTEGRATE_DELEGATED_CONTINUATION_PENDING: a continuation of run {entry.run_id} "
                f"(invocation {pending}) may be running in its snapshot. Wait for that start to settle "
                "(or retry it with retry_of) before disposing; nothing was changed.")
    return ""


def copy_generation_hold(drive: Any, entry: Any, record: Dict[str, Any]) -> str:
    """Why RECORD's present checkout is not positively ENTRY's own terminal generation (``""`` when it is): the
    durable record names the run's snapshot, its provisioning owner, target and baseline; the run's execution
    root is that checkout or a folder in it; the run ended; no hand-over took the copy or is pending; and a
    same-tree continuation's shared copy is its own only after its capture row (as ``_restored_from_pin``) or
    when its predecessor's durable record names this run as the one that took this very snapshot over."""
    from ouroboros.delegate_custody_current import run
    from ouroboros.subagent_worktrees import checkout_whole
    from ouroboros.workspace_copies import same_directory

    copy = Path(str(record.get("path") or "."))
    if drive is None or (record.get("snapshot_id") != entry.snapshot_id or not entry.baseline_sha
                         or str(record.get("task_id") or "") != (entry.snapshot_task_id or entry.task_id)
                         or not same_directory(record.get("target_root"), entry.target_root)
                         or str(record.get("baseline_sha") or "") != entry.baseline_sha):
        return "its copy's record does not name this run's snapshot, owner, target and baseline"
    if not checkout_whole(record) or not Path(entry.execution_root).is_dir():  # a released remnant is not the copy
        return "its recorded copy is no longer present whole"
    if not Path(entry.execution_root).resolve().is_relative_to(copy.resolve()):
        return "the run's execution root is not its recorded copy"
    unreceipted = bool(entry.capture_id and not entry.patch_captured)
    try:
        prior = run(drive, entry.continuation_of) if unreceipted and entry.continuation_of else None
    except Exception as exc:  # noqa: BLE001 - an unreadable hand-over proves nothing either way
        return f"its predecessor's hand-over could not be read ({type(exc).__name__})"
    if entry.terminal_state not in custody.TERMINAL_STATES or unreceipted and (
            prior is None or prior.superseded_by != entry.run_id or prior.patch_disposed != custody.SUPERSEDED
            or prior.snapshot_id != entry.snapshot_id):
        return "the copy is not provably this run's own ended generation"
    return "a hand-over holds its copy" if disposition_refusal(drive, entry) else ""


def terminal_continuity(run_id: str, summary: Dict[str, Any]) -> Dict[str, Any]:
    """The engine's continuation facts for a terminal payload: its ``resumable``
    block as sent, and one line per continued try. An older engine reports
    neither, and the payload then carries neither."""
    facts: Dict[str, Any] = {}
    if isinstance(summary.get("resumable"), dict):
        facts["resumable"] = summary["resumable"]
    names = custody.held_run_names({"summary": summary}, run_id)  # a run held by its job id
    lines = [_receipt_line(names, row) for row in summary.get("continuity") or () if isinstance(row, dict)]
    if lines:
        facts["continuity"] = lines
    return facts


def _receipt_line(names: frozenset, row: Dict[str, Any]) -> str:
    """One continued try: carrier, accounts, memory, attested model, and every non-default flag."""
    source = row.get("from") if isinstance(row.get("from"), dict) else {}
    target = row.get("to") if isinstance(row.get("to"), dict) else {}
    parts = [f"try {row.get('tryIndex')} ({row.get('attemptId') or '?'}): {row.get('carrier') or '?'} "
             f"after {row.get('cause') or '?'}"
             + (f" of run {source.get('runId')}" if source.get("runId") and str(source["runId"]) not in names else ""),
             f"profile {source.get('profileId') or '?'} -> {target.get('profileId') or '?'}",
             f"memory {row.get('memory') or 'unknown'}",
             f"model {row.get('observedModel') or 'unattested'}"]
    if row.get("modelMismatch"):
        parts.append("MODEL MISMATCH")
    if row.get("workspace") == "different_root":
        parts.append("different root")
    if row.get("identityCheck") not in (None, "matched_before_effects", "not_applicable"):
        parts.append(f"identity {row.get('identityCheck')}")
    if row.get("inputDelivery") == "uncertain":
        parts.append("last input may not have been delivered")
    if row.get("instructions") == "vendor_snapshot":
        parts.append("instructions: vendor snapshot")
    if isinstance(row.get("reingestedTokens"), int):
        parts.append(f"re-read {row['reingestedTokens']} tokens")
    return "; ".join(parts)


def _pre_admission_event_key(event: Dict[str, Any]) -> Optional[Tuple[str, ...]]:
    from ouroboros.gateways.claudexor_observation import PRE_ADMISSION_CONTINUATION_PRODUCERS

    if (event.get("type") != custody.START_FAILED or event.get("definite") is not True
            or event.get("pre_admission_rejected") is not True or event.get("start_sent") is not True
            or event.get("reason") != REFUSAL_SUPERSEDED or int(event.get("status_code") or 0) != 409
            or event.get("run_id")
            or (str(event.get("engine_version") or ""), str(event.get("engine_build_sha") or ""))
            not in PRE_ADMISSION_CONTINUATION_PRODUCERS):
        return None
    vals = tuple(str(event.get(k) or "") for k in ("invocation_id", "task_id", "continuation_of",
                 "superseded_by_head", "daemon_store_id", "request_digest", "wire_idempotency_key"))
    canonical = event.get("predecessor_canonical_run_id", "")
    bad_canon = "predecessor_canonical_run_id" in event and (
        not isinstance(canonical, str) or not canonical or canonical != canonical.strip()
        or canonical in (vals[0], vals[2], vals[3]))
    return ((*vals, canonical)
            if not bad_canon and all(vals) and vals[6] == vals[0] and vals[3] not in (vals[2], vals[0]) else None)


def _indexed_request_binding(record: Dict[str, Any], req: Dict[str, Any]) -> Dict[str, Any]:
    from ouroboros.delegate_pending import head_references

    inline = req.get("request")
    return {"event_id": str(req.get("event_id") or ""), "request_ordinal": record.get("request_ordinal"),
            "custody_ordinal": req.get("custody_ordinal"), "task_id": str(req.get("task_id") or ""),
            "request_ref": req.get("request_ref"), "held_heads": head_references(req),
            "inline_request": inline if isinstance(inline, dict) and inline else None}


def open_pending_request(
    txn: Any, iid: str, *, check_free: bool = False,
) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
    """``(record, request event)`` of a still pending start nobody decided on; ``check_free``: nor bound or refused."""
    from ouroboros import delegate_invocation as inv

    open_row = txn.get_row("custody_open", f"invocation:{iid}")
    if not isinstance(open_row, dict) or (check_free and (
            txn.get_row("custody_refused", iid) is not None or inv.bound_runs(txn, iid))):
        return None
    record = inv._read(txn, iid)
    if (not isinstance(record, dict) or record.get("state") != "pending" or record.get("run_id")
            or record.get("resume_decisions") or open_row.get("resume_decisions")):
        return None
    req = record.get("request")
    return (record, req) if isinstance(req, dict) and req == open_row.get("request") else None


def prepare_pre_admission_rejection_binding(
    drive_root: Any, event: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Off-lock CAS read and canonical digest check bound to the indexed START_REQUESTED row."""
    from ouroboros import store
    from ouroboros.delegate_pending import request_body
    from ouroboros.gateways.claudexor_observation import canonical_request_digest

    key = _pre_admission_event_key(event)
    if key is None or drive_root is None or store.probe(drive_root)[0] != "present":
        return None
    iid, _tid, pred, _head, _store_id, digest, _wire_key, canonical = key
    with store.open_store(drive_root, write=False) as txn:
        if (pair := open_pending_request(txn, iid)) is None:
            return None
    body = request_body(drive_root, pair[1])
    if (not isinstance(body, dict) or body.get("_thread_id") or body.get("_use_thread")
            or body.get("continueFrom") != pred or canonical_request_digest(body) != digest):
        return None
    return {"invocation_id": iid, "continuation_of": pred, "predecessor_canonical_run_id": canonical,
            "request_digest": digest, "binding": _indexed_request_binding(*pair)}


def can_settle_pre_admission_rejection(
    txn: Any, event: Dict[str, Any], *, verified: Optional[Dict[str, Any]] = None,
) -> bool:
    """Guard open custody and the verified off-lock binding atomically, without CAS reads or hashing here."""
    from ouroboros.delegate_accepted import predecessor_alias_custody_valid
    from ouroboros.execution_domain import is_work_ref, recorded_ref

    key = _pre_admission_event_key(event)
    if key is None or not isinstance(verified, dict):
        return False
    iid, tid, pred, head, store_id, digest, _wire_key, canonical = key
    if (verified.get("invocation_id") != iid or verified.get("continuation_of") != pred
            or verified.get("predecessor_canonical_run_id", "") != canonical
            or verified.get("request_digest") != digest or not isinstance(verified.get("binding"), dict)
            or (pair := open_pending_request(txn, iid, check_free=True)) is None):
        return False
    record, req = pair
    binding, req_ref, evt_ref = _indexed_request_binding(record, req), recorded_ref(req), recorded_ref(event)
    if (binding != verified["binding"] or not (binding["request_ref"] or binding["inline_request"])
            or str(req.get("invocation_id") or "") != iid or str(req.get("task_id") or "") != tid
            or str(req.get("root_task_id") or req.get("task_id") or "") != str(event.get("root_task_id") or tid)
            or str(req.get("continuation_of") or "") != pred
            or str(req.get("idempotency_key") or "") != str(event.get("idempotency_key") or "")
            or (req.get("idempotency_key") and str(req["idempotency_key"]) in (head, canonical))
            or req.get("surface") not in (None, "", "delegate") or (req.get("source") or "delegated_subagent") != "delegated_subagent"
            or (req.get("category") or "subagent") != "subagent"
            or any(req.get(k) for k in ("operation_id", "slot_id", *custody.REVIEW_ATTRIBUTION_KEYS))
            or req.get("thread_id") or str(req.get("execution_mode") or "") == "plan"
            or req.get("store_identity_unproven") is not True or str(req.get("daemon_store_id") or "")
            or str(req.get("handshake_store_id") or "") != store_id or is_work_ref(req_ref) != is_work_ref(evt_ref)
            or (is_work_ref(req_ref) and (req_ref.get("descriptor") != evt_ref.get("descriptor")
                                          or req_ref.get("store") != store_id or evt_ref.get("store") != store_id))):
        return False
    head_row = txn.custody_row(head)
    return (not (isinstance(head_row, dict) and str(head_row.get("invocation_id") or "") == iid) and (
        not canonical or predecessor_alias_custody_valid(
            txn, pred, canonical, store_id=store_id, engine_ref=evt_ref, exclude_invocation_id=iid)))


def settle_pre_admission_continuation_rejection(
    drive_root: Any, *, task_id: str, root_task_id: str, invocation_id: str, gateway: Any, exc: BaseException,
    accepted_read: Optional[Dict[str, Any]], request_body: Any, idempotency_key: str = "",
    engine: Optional[Dict[str, Any]] = None, owned_project_id: str = "", project_persistent: bool = False,
    registration_resolution: Any = None, history_facts: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Durably close open custody for a first ordinary continuation whose ``POST /v2/runs``
    a verified allowlisted producer rejected pre-admission with 409 ``continuation_superseded``."""
    from ouroboros.delegate_accepted import prove_job_run_alias
    from ouroboros.delegate_registration_policy import engine_facts, registration_proof
    from ouroboros.execution_domain import is_work_ref, recorded_ref, same_engine
    from ouroboros.gateways import claudexor_observation as obs

    proof = getattr(exc, "pre_admission_continuation_rejection", None)
    if (not isinstance(proof, obs.PreAdmissionContinuationRejection) or not invocation_id or not task_id
            or proof.idempotency_key != invocation_id or not proof.verified_on(gateway)
            or not isinstance(request_body, dict) or request_body.get("_thread_id") or request_body.get("_use_thread")
            or request_body.get("continueFrom") != proof.requested_predecessor_id
            or (idempotency_key and str(idempotency_key) in (proof.engine_head, proof.predecessor_run_id))
            or obs.canonical_request_digest(request_body) != proof.request_digest
            or not isinstance(accepted_read, dict) or accepted_read.get("lookup") != "not_found"
            or accepted_read.get("reason") != "accepted_start_not_found" or accepted_read.get("store_id") != proof.store_id):
        return None
    pred, reported, proof_ref, start_ref = (
        proof.requested_predecessor_id, proof.predecessor_run_id, dict(proof.engine_ref), recorded_ref(engine or {}))
    if (not same_engine(gateway, {"engine_ref": proof_ref}) or is_work_ref(start_ref) != is_work_ref(proof_ref)
            or (is_work_ref(proof_ref) and start_ref != proof_ref)):
        return None
    if not proof.predecessor_matched and (
            not prove_job_run_alias(drive_root, gateway, pred, reported, store_id=proof.store_id,
                                    engine_ref=proof_ref, exclude_invocation_id=invocation_id)
            or not proof.verified_on(gateway)):
        return None
    alias_fact = {"predecessor_canonical_run_id": reported} if reported != pred else {}
    retention = ("persistent_registration" if owned_project_id and project_persistent
                 else "continuation_head_may_share_registration" if owned_project_id else "")
    owed = ({**engine_facts(registration_resolution if registration_resolution is not None else gateway),
             **registration_proof(registration_resolution or {})} if owned_project_id and not project_persistent else None)
    event = {**(history_facts or {}), "run_id": "", "task_id": task_id, "root_task_id": root_task_id or task_id,
             "invocation_id": invocation_id, "idempotency_key": str(idempotency_key or ""),
             "wire_idempotency_key": proof.idempotency_key, "project_id": owned_project_id, "project_retired": False,
             "reason": REFUSAL_SUPERSEDED, "status_code": 409, "definite": True, "pre_admission_rejected": True,
             "start_sent": True, "continuation_of": pred, "superseded_by_head": proof.engine_head,
             "daemon_store_id": proof.store_id, "request_digest": proof.request_digest,
             "engine_version": proof.engine_version, "engine_build_sha": proof.engine_build_sha, **alias_fact,
             **({"engine_ref": proof_ref} if proof_ref else {}), **({"project_retention_reason": retention} if retention else {}),
             **({"registration_owed": owed} if owed is not None else {})}
    try:
        with custody.actor_decision_lock(drive_root, task_id):
            if not custody.emit(drive_root, custody.START_FAILED, event):
                return None
    except (custody.ActorDecisionLockUnavailable, OSError, TimeoutError):
        return None
    return {"continuation_of": pred, "superseded_by_head": proof.engine_head,
            "start_rejected_before_admission": True, "project_retired": False, **alias_fact,
            **({"project_id": owned_project_id, "project_retention_reason": retention} if owned_project_id else {})}


__all__ = ["AdoptedSnapshot", "ContinuationStart", "NO_CONTINUATION", "bind_continuation",
           "can_settle_pre_admission_rejection", "continuation_prompt", "continuation_words", "disposition_refusal",
           "engine_continues", "inherited_access", "prepare_pre_admission_rejection_binding", "replayed_custody",
           "retry_matches_caller_text", "run_start_evidence", "settle_pre_admission_continuation_rejection",
           "snapshot_handover", "start_binding", "terminal_continuity", "unreturned_predecessor", "with_run_binding"]
