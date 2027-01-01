"""Queue-owned acceptance, cancellation, and replay-safe resume transitions.

This module is a code boundary only: ``supervisor.queue`` remains the single
state authority and every mutation still runs under its existing process lock.
Imports of the queue are intentionally lazy so the public queue API can re-export
these helpers without creating an import cycle.
"""

from __future__ import annotations

import itertools
import logging
import pathlib
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple

from ouroboros.review_owner_custody import reconcile_confirmed_dead_review_owner as _reconcile_dead_review_owner
from ouroboros.utils import utc_now_iso

# Settlement PUBLICATION (outcome vocabulary, cancelled fields, owed-before-settle, stored truth, miss lane) lives in
# supervisor.cancel_publication, a module-size boundary like queue_transitions, re-exported for one public surface.
from supervisor.cancel_publication import (  # noqa: F401 -- intentional public re-exports
    CANCEL_ALREADY_SETTLED,
    CANCEL_CANCELLED,
    CANCEL_FAILED,
    CANCEL_NOT_FOUND,
    _CANCEL_TERMINALIZED,
    _audit_delegated_runs_on_kill,
    _cancel_result_fields,
    _cascade_delivery_row_locked,
    _cascade_result_guard,
    _custody_disclosure_fields,
    _deliver_on_miss,
    _deliver_settled_stop,
    _finalize_cancel_intent_on_miss,
    _intent_outcome_fields,
    _is_workspace_task_record,
    _load_result_row,
    _publish_cancelled_task,
    _recover_cascade_retry_leaf,
    _reconcile_delegated_runs_on_kill,
    _reconstructed_cost_fields,
    _register_owed_terminal_delivery,
    _retry_split_stop,
    _salvage_cancelled_output,
    _settle_or_reopen_intent,
    _single_split_stop,
    _stop_open_tree_runs,
    CascadeObservation,
    report_unsettled_cascade,
    shutdown_cancel_text,
)

log = logging.getLogger(__name__)


BUDGET_ROOT_FENCES: Dict[str, Dict[str, Any]] = {}


# Tasks whose subtree cancellation has begun (v6.82.0): descendant admission is
# FENCED under the queue lock, because a schedule event already draining would be
# admitted after any number of cascade sweeps. Bounded in memory (newest kept) —
# a cancelled tree is terminal, so an evicted entry names a tree that settled long
# ago; the registry is per-process because a restart re-derives it: restore cancels
# the PENDING children of every interrupted root, and terminal results do the rest.
CANCELLED_ROOT_FENCES: Dict[str, str] = {}
_CANCELLED_ROOT_FENCE_CAP = 4096
_CANCELLED_ROOT_FENCE_GRACE_SEC = 300.0
# Ids fenced by cascades that are STILL RUNNING. Pruning protects the union, not
# just the caller's own set: a second large cascade could otherwise push the cap
# over and evict an older in-flight cascade's fences, re-opening admission into a
# tree that is still being torn down. Add-only within a cascade; the whole entry
# is dropped when that cascade returns.
_ACTIVE_CASCADE_FENCES: Dict[str, set[str]] = {}
_CASCADE_TOKEN_SEQ = itertools.count()


def _next_cascade_token(task_id: str) -> str:
    """A unique key for one cascade's protected-fence set (concurrent cascades on
    the SAME target must not share, or the first to finish unprotects the other)."""
    return f"{task_id}:{next(_CASCADE_TOKEN_SEQ)}"


def _prune_cancellation_fences(*, protected: set[str]) -> None:
    """Bound the fence registry without evicting ANY in-flight cascade's ids.

    A single cascade may capture up to the per-root child ceiling (500) and several
    can overlap, so an oldest-first trim must skip the union of every RUNNING
    cascade's ids — protecting only the caller would let a second cascade evict an
    older one's fences and re-open admission into a tree still being torn down.
    Recently completed cascades receive a grace window too. Without it, the next
    cap-bound cascade could evict the just-completed root immediately after its
    active ownership was released, admitting a delayed schedule event from the
    supervisor queue. The cap is therefore soft while active/recent fences exist;
    a later prune removes them after the grace interval.
    """
    if len(CANCELLED_ROOT_FENCES) <= _CANCELLED_ROOT_FENCE_CAP:
        return
    live: set[str] = set(protected)
    for owned in _ACTIVE_CASCADE_FENCES.values():
        live |= owned
    for stale in list(CANCELLED_ROOT_FENCES):
        if len(CANCELLED_ROOT_FENCES) <= _CANCELLED_ROOT_FENCE_CAP:
            return
        if stale in live:
            continue
        try:
            stamp = str(CANCELLED_ROOT_FENCES.get(stale) or "").replace("Z", "+00:00")
            age = datetime.now(timezone.utc).timestamp() - datetime.fromisoformat(stamp).timestamp()
            if age < _CANCELLED_ROOT_FENCE_GRACE_SEC:
                continue
        except (TypeError, ValueError):
            # Unknown provenance fails safe: keep the fence instead of reopening
            # admission into a tree whose cancellation age cannot be proven.
            continue
        CANCELLED_ROOT_FENCES.pop(stale, None)


def root_cancellation_fenced(task: Dict[str, Any], root_task_id: str = "", ancestry: Optional[dict] = None) -> bool:
    """Whether this task descends from ANY task whose cancellation has begun.

    The full ANCESTRY is walked (not just root/immediate parent): `/api/tasks/{id}/
    cancel` accepts any live id, so a mid-tree cascade must also refuse a grandchild
    that a still-live deeper descendant schedules afterwards — its root is the
    original root and its parent is not the cancelled node. Callers hold the queue
    lock. A scan may share an initially empty ``ancestry`` only within one unchanged
    hold of that lock. Always consult the current fences, even on a repeated path.
    """
    if not CANCELLED_ROOT_FENCES:
        return False
    parent = str(task.get("parent_task_id") or "").strip()
    for candidate in (
        str(root_task_id or "").strip(),
        str(task.get("root_task_id") or "").strip(),
        parent,
    ):
        if candidate and candidate in CANCELLED_ROOT_FENCES:
            return True
    if not parent:  # a root has no ancestry to walk: never build the live map for it
        return False
    if ancestry is None:
        ancestry = {}
    if not ancestry:
        q = _queue_module()
        ancestry.update((str(item.get("id") or ""), item) for item in q.PENDING if isinstance(item, dict))
        ancestry.update((str(rid), meta["task"]) for rid, meta in q.RUNNING.items()
                        if isinstance(meta, dict) and isinstance(meta.get("task"), dict))
    seen: set[str] = set()
    while parent and parent not in seen and len(seen) < 100:
        if parent in CANCELLED_ROOT_FENCES:
            return True
        seen.add(parent)
        ancestor = ancestry.get(parent)
        parent = str(ancestor.get("parent_task_id") or "").strip() if isinstance(ancestor, dict) else ""
    return False


def apply_budget_root_admission_fence(task: Dict[str, Any], root_task_id: str) -> bool:
    """Latch new work under Pause or cancellation; money stays in the attempt ledger.
    Budget increases cannot resume refused roots. Cascade needs this gate because
    schedule_subagent can drain after its last sweep. Root Resume selects no children.
    """
    if root_cancellation_fenced(task, root_task_id):
        task["_admission_blocked"] = "root_cancelled"
        return True
    fence = BUDGET_ROOT_FENCES.get(str(root_task_id or ""))
    if not isinstance(fence, dict) or str(fence.get("status") or "") not in {"active", "paused"}:
        return False
    # One latch, typed by its cause: an owner Pause is not a monetary stop.
    task["_admission_blocked"] = ("root_owner_paused" if fence.get("cause") == "owner_pause"
                                  else "root_budget_fence")
    task["_budget_root_task_id"] = root_task_id
    task["_budget_fence_id"] = str(fence.get("fence_id") or "")
    return True


def snapshot_acceptance_roots(rows):
    roots = set()
    if not isinstance(rows, list):
        return roots, True
    for fence in rows:
        if not isinstance(fence, dict):
            return roots, True
        status = fence.get("status")
        if status in ("active", "sealed"):
            if not (root := str(fence.get("root_task_id") or "")):
                return roots, True
            # A saved author stop closes its own admission, not its children.
            if status != "sealed" or fence.get("outcome") != "author_stop":
                roots.add(root)
    return roots, False


def restore_queue_fences(
    raw_acceptance: Any, raw_budget: Any,
) -> tuple[set[str], bool, bool]:
    """Validate snapshot fences and restore the small root-budget admission map."""
    fenced_roots, malformed_acceptance = snapshot_acceptance_roots(raw_acceptance)
    malformed_budget = not isinstance(raw_budget, list)
    restored: Dict[str, Dict[str, Any]] = {}
    if not malformed_budget:
        for fence in raw_budget:
            if not isinstance(fence, dict):
                malformed_budget = True
                break
            root_id = str(fence.get("root_task_id") or "").strip()
            fence_id = str(fence.get("fence_id") or "").strip()
            if fence.get("status") in ("active", "paused"):
                if not root_id or not fence_id:
                    malformed_budget = True
                    break
                # Read old v6.64 candidates, but deliberately discard their
                # synchronized subtree lists and replay classification.  One
                # durable marker is the complete admission state.
                restored[root_id] = {
                    "status": "paused",
                    "scope": "root",
                    "root_task_id": root_id,
                    "fence_id": fence_id,
                    "auto_resume": False,
                    "paused_at": str(fence.get("paused_at") or utc_now_iso()),
                    # The owner's Pause survives the restart as itself, never
                    # as a monetary latch (owner_pause.py).
                    **({"cause": "owner_pause"} if fence.get("cause") == "owner_pause" else {}),
                }
    if not malformed_budget:
        BUDGET_ROOT_FENCES.clear()
        BUDGET_ROOT_FENCES.update(restored)
    return fenced_roots, malformed_acceptance, malformed_budget


def _queue_module():
    from supervisor import queue

    return queue


def cancel_task_by_id(task_id: str, *, observation: Optional[CascadeObservation] = None) -> bool:
    """Drive a recorded cascade to custody and intent settlement (invariant 14).

    Fence admission before the first snapshot; bounded re-sweeps catch launches already in the drain queue
    without letting a spawner wedge the caller. Keep per-member custody outcomes: a boolean OR would report
    success over a live child. Only terminalized ids leave the work set; failures stay for the next pass.
    Natural completion wins through the result writer's monotonic guard. A single Stop uses custody directly.
    Return True only once the summary is durably accounted for and this request's settle commits.
    ``observation`` carries diagnostic facts of this pass only; no diagnostic can settle or retry a Stop.
    """
    q = _queue_module()
    task_id = str(task_id or "").strip()
    if not task_id:
        return False
    from ouroboros.cancel_intents import (
        INTENT_CLAIMED, INTENT_REQUESTED, SCOPE_CASCADE, SETTLED_NOT_FOUND, active_intent, active_intents, settle_intent)
    from supervisor.terminal_cascade import _cascade_descendant_rows

    # An unreadable projection is not an empty tree. Only the ingress can widen
    # a Stop; this driver neither turns a single Stop into a cascade nor drives Close.
    try:
        cascade_claim = active_intent(q.DRIVE_ROOT, task_id, strict=True)
    except Exception:
        log.warning("Cascade authority could not be read for %s", task_id, exc_info=True)
        return False
    if not cascade_claim or cascade_claim.get("scope") != SCOPE_CASCADE or not cascade_claim.get("request_id"):
        return False
    request_id = cascade_claim["request_id"]
    # Close admission for the TARGET before the first snapshot (a schedule event
    # already draining would otherwise slip in), then each sweep fences every id it
    # captures — so a child naming a since-removed descendant as its parent is still
    # refused. The fence is the authority; the sweeps only catch children admitted
    # before it existed.
    cascade_token = _next_cascade_token(task_id)
    with q._queue_lock:
        CANCELLED_ROOT_FENCES[task_id] = utc_now_iso()
        _ACTIVE_CASCADE_FENCES[cascade_token] = {task_id}
        _prune_cancellation_fences(protected={task_id})
        # Capture the root's task row NOW (for the one cascade summary message):
        # after the sweeps it has left both live maps.
        root_task_row, queued = {}, False
        running_meta = q.RUNNING.get(task_id)
        if isinstance(running_meta, dict) and isinstance(running_meta.get("task"), dict):
            root_task_row = dict(running_meta["task"])
        else:
            root_task_row = next(
                (dict(item) for item in q.PENDING
                 if isinstance(item, dict) and str(item.get("id") or "") == task_id),
                {},
            )
            queued = bool(root_task_row)
        if not root_task_row:
            # THE POLTERGEIST SHAPE: the root is already settled (budget hard
            # stop) while its children keep running, so it is in neither live map
            # and its task-result row carries no chat_id. Without a routing row
            # the lineage resolves to chat 0 and the whole tree's teardown is
            # delivered NOWHERE — the incident's silent ending. Any live
            # descendant carries the lineage chat, so borrow it.
            root_task_row = _cascade_delivery_row_locked(q, task_id)
    cancelled = False
    already: set[str] = set()
    all_outcomes: Dict[str, str] = {}
    observation = observation if observation is not None else CascadeObservation()
    try:
        for _sweep in range(4):
            observation.member_waits.clear()
            observation.carriers.clear()
            observation.sessions = None  # a member that is still here may have started one since
            swept, outcomes = _cancel_subtree_sweep(q, task_id, already, cascade_token, cascade_claim, observation=observation)
            cancelled = swept or cancelled
            if not outcomes:
                break
            all_outcomes.update(outcomes)
            # ONLY terminalized ids are done. A `failed` id (stubborn process,
            # refused persistence) stays out of `already` so the next sweep
            # retries it.
            already.update(
                tid for tid, state in outcomes.items() if state in q._CANCEL_TERMINALIZED
            )
        leaf_settled = _recover_cascade_retry_leaf(q, task_id, cascade_claim, all_outcomes)
        # Delegated runs a settled member's end spared wait for this Stop (its verdict); the check below sees the rest.
        run_observations = _stop_open_tree_runs(q, task_id, cascade_claim)
        if not leaf_settled:
            return False  # an unconfirmed retry leaf is not a diagnosed cooperative wait
        from supervisor.cancel_publication import failed_cancel_is_resolved, live_presence_row

        # Restore can publish held PENDING without a result; check the saved queue before live custody.
        reads, absence_generation = None, None
        if all_outcomes.get(task_id) == CANCEL_NOT_FOUND:
            from supervisor.queue_publication import saved_queue_blocks_absence
            from supervisor.task_ownership import TaskOwnershipRead

            reads = TaskOwnershipRead(q.DRIVE_ROOT)
            try:
                if not reads.load(task_id):
                    if saved_queue_blocks_absence():
                        return False
                    # A competing claim can hide a PENDING row until a failed write requeues it.
                    absent = active_intent(q.DRIVE_ROOT, task_id, strict=True) or {}
                    absence_generation = absent.get("generation")
                    if (absent.get("request_id") != request_id or absent.get("scope") != SCOPE_CASCADE
                            or absent.get("state") != INTENT_REQUESTED or type(absence_generation) is not int):
                        return False
            except Exception:
                log.warning("Cascade absence could not be confirmed for %s", task_id, exc_info=True)
                return False
        # A concurrent cascade may have done the work: judge the tree, not who killed it.
        # PHYSICAL liveness only (GR2-1e): the root's own cascade intent stays
        # open until this very check passes, so counting it would be circular.
        waiting = task_subtree_live_reason(task_id, ignore_intents=True,
                                           **({"witnessed_carrier": observation.witnessed_carrier}
                                              if observation.carriers else {}))
        # Leaving the live maps does not resolve a refusal; a concurrent teardown
        # must prove both ready terminal files and released custody. One another pass holds right now is no refusal.
        held = {tid for tid, stop in active_intents(q.DRIVE_ROOT).items() if stop.get("state") == INTENT_CLAIMED}
        failed = {
            tid for tid, state in all_outcomes.items()
            if state == q.CANCEL_FAILED and tid not in held and not failed_cancel_is_resolved(q, tid)
        }
        if failed or waiting:
            report_unsettled_cascade(q, task_id, cascade_claim, sorted(failed), waiting,
                                     run_observations=run_observations, observation=observation)
            return False
        if not cancelled:
            log.info("Subtree %s was already down when this cascade ran", task_id)
        outcome = CANCEL_CANCELLED
        try:
            if reads is not None:
                from ouroboros.presence_runner import presence_execution_witness

                # Recheck the signed result; a miss also covers an interrupted predecessor or Presence.
                result = reads.prepared(task_id)
                if result:
                    result = reads.load(task_id)
                if ((not result or live_presence_row(result))
                        and presence_execution_witness(task_id, drive_root=reads.root) is not False):
                    return False
                if not result:
                    if task_has_live_ownership(task_id, ownership=reads):
                        return False
                    outcome = SETTLED_NOT_FOUND
            stopping = set(active_intents(q.DRIVE_ROOT, strict=True)) - {task_id}
            if task_id in held or stopping and stopping.intersection(_cascade_descendant_rows(pathlib.Path(q.DRIVE_ROOT), task_id)):
                # Another pass is still stopping one of them, its work perhaps being saved: the one summary tells its end.
                report_unsettled_cascade(q, task_id, cascade_claim, [], "helpers_still_stopping", observation=observation)
                return False
            root_intent = active_intent(q.DRIVE_ROOT, task_id, strict=True) or {}
        except Exception:
            log.warning("Cascade completion authority could not be read for %s", task_id, exc_info=True)
            return False
        if (root_intent.get("request_id") != request_id
                or root_intent.get("scope") != SCOPE_CASCADE or root_intent.get("state") != INTENT_REQUESTED
                or type(root_intent.get("generation")) is not int
                or (absence_generation is not None and root_intent["generation"] != absence_generation)):
            return False
        # Owe the tree's one idempotent summary even on an already-down replay.
        # Sweeps suppress per-task sends; a chatless miss requires a written handoff.
        try:
            from supervisor.owner_stop import graceful_completion_delivery
            from supervisor.terminal_delivery import deliver_cascade_summary

            summary_owed = graceful_completion_delivery(q, task_id, root_intent)
            if summary_owed is None:
                summary_owed = deliver_cascade_summary(
                    pathlib.Path(q.DRIVE_ROOT), task_id, root_task_row, all_outcomes, intent=root_intent, queued=queued,
                    **({"require_chatless_handoff": True} if outcome == SETTLED_NOT_FOUND else {}),
                ) is not False
        except Exception:
            log.warning("Cascade summary delivery failed for %s", task_id, exc_info=True)
            summary_owed = False
        # The scope CAS reserves retirement for this postcondition. Its checked
        # request and generation fence settlement; failed delivery leaves watchdog debt.
        if summary_owed:
            try:
                return settle_intent(
                    q.DRIVE_ROOT, task_id, outcome=outcome,
                    detail="cascade postcondition: no live subtree remains",
                    expected_generation=root_intent["generation"], request_id=request_id,
                    allow_cascade_scope=True,
                ) is not None
            except Exception:
                log.debug("cascade root-intent settle failed for %s", task_id, exc_info=True)
        else:
            log.warning("Cascade summary for %s could not be durably owed; leaving the intent open", task_id)
        return False
    finally:
        # The protected set is dropped only HERE — after the postcondition — so a
        # concurrent cascade's pruning can never evict this cascade's fences while
        # any of its checks still run.
        with q._queue_lock:
            _ACTIVE_CASCADE_FENCES.pop(cascade_token, None)


def early_split_stop(root, intent, target):
    """Return this boot's pool until it publishes the handoff, even during file recovery after exit."""
    q = _queue_module()
    if q.INITIALIZED or not target or not _single_split_stop(intent):
        return None
    from ouroboros.headless import _startup_child_drive
    from ouroboros.store import open_store
    from ouroboros.task_results import task_result_ended
    from ouroboros.terminal_time import _assignment_drive
    from supervisor.cancel_publication import live_presence_row

    pool = q.prior_pool(root)
    tid = intent.get("task_id")
    if (pool is None or not pool.owned_here() or pool.providerless_hold is not None
            or target.get("task_id") != tid or target.get("superseded_by")
            or task_result_ended(target) or live_presence_row(target)):
        return None
    drive = target.get("child_drive_root")
    if not drive:
        # A missed start mirror can leave only the physical task's handoff.
        with open_store(root, write=False) as txn:
            debt = txn.get_row("pending_drives", tid)
        if debt is not None and (not isinstance(debt, dict) or debt.get("task_id") != tid
                or debt.get("discovery_only") or debt.get("capture_only")
                or bool(debt.get("execution_drive_root")) != bool(debt.get("handoff"))):
            return None
        drive = _startup_child_drive(root, target, debt)
    return pool if _assignment_drive(drive, root, recovering=True) is False else None


def drive_cancel_intent_scope(task_id: str, *, deliver: bool = True,
                              observation: Optional[CascadeObservation] = None, first_split: Optional[dict] = None) -> str:
    """Execute the CURRENT durable cancel scope through its existing owner.

    A second press can widen scope or harden a graceful cascade. Read the row again before teardown.
    Without an intent, report ``already_settled`` or ``not_found`` and touch nothing (invariant 14).
    A read error gives no authority; even the first split handoff must claim its exact saved generation.
    """
    q = _queue_module()
    task_id = str(task_id or "").strip()
    if not task_id:
        return CANCEL_NOT_FOUND
    try:
        from ouroboros.cancel_intents import INTENT_REQUESTED, SCOPE_CASCADE, SPLIT_EXIT_WAIT, active_intent

        intent = active_intent(q.DRIVE_ROOT, task_id, strict=True, include_close=True)
    except Exception:
        log.error("Cancellation scope authority is unreadable for %s", task_id, exc_info=True)
        if deliver and first_split:
            return _retry_split_stop(q, first_split["split_wait_pool"], task_id, first_split)
        return CANCEL_FAILED
    if not isinstance(intent, dict):
        return CANCEL_ALREADY_SETTLED if _settled_status(q.DRIVE_ROOT, task_id) else CANCEL_NOT_FOUND
    from supervisor.expired_park_close import conditional
    if conditional(intent):
        return q.cancel_task_custody(task_id, deliver=deliver)
    try:
        from supervisor.owner_stop import revoke_hardened_owner_stop_control

        revoke_hardened_owner_stop_control(q, task_id, intent)
    except Exception:
        log.debug("Hardened owner-stop cleanup failed for %s", task_id, exc_info=True)
    if str(intent.get("scope") or "") == SCOPE_CASCADE:
        return (
            CANCEL_CANCELLED
            if q.cancel_task_by_id(task_id, **({"observation": observation} if observation is not None else {}))
            else CANCEL_FAILED
        )
    if deliver and first_split:
        pool = first_split["split_wait_pool"]

        def first(row):
            return (row.get("task_id") == task_id and row.get("request_id") == first_split["request_id"]
                    and row.get("state") == INTENT_REQUESTED and _single_split_stop(row)
                    and type(row.get("generation")) is int and row["generation"] == first_split["generation"]
                    and not q.INITIALIZED and q.prior_pool() is pool and not pool.ended.is_set())

        outcome = q.cancel_task_custody(task_id, split_retry=first)
        # Boot may have read the old projection before our rename. Only the
        # untouched admission generation can still use that same boot's handoff.
        if outcome == CANCEL_FAILED and pool.providerless_hold is not None:
            return _retry_split_stop(q, pool, task_id, first_split)
        return outcome
    if deliver and not q.INITIALIZED and SPLIT_EXIT_WAIT in intent:
        return _retry_split_stop(q, q.prior_pool(), task_id, intent)
    return q.cancel_task_custody(task_id, deliver=deliver)


def cancel_task_custody(
    task_id: str, *, deliver: bool = True, cascade_claim: Optional[Dict[str, Any]] = None,
    observation: Optional[CascadeObservation] = None, split_retry: Optional[Callable[[dict], bool]] = None,
) -> str:
    """Cancel one task and return a TYPED outcome, never a bare boolean.

    The sole settle owner follows the durable intent; the watchdog only re-feeds it.
    Claim before any capture so concurrent callers cannot both settle and emit
    ``task_done``. A refused claim means ``failed`` without mutation; no intent
    is a typed no-op unless the root's open ``cascade_claim`` covers the descendant.

    Capture under the queue lock: remove pending work or mark its worker
    ``reaping`` while leaving the RUNNING row visible to other custody readers.
    Natural completion keeps its terminal result and event, but a still-live
    worker can be captured. Kill and join off-lock so admission can continue.
    Public cancellation (terminal result, ``task_done``, respawn, drive cleanup,
    snapshot) requires confirmed worker death and a durable outcome. On failure,
    restore custody and release the claim so the watchdog can retry; return ``failed``.

    A workspace task's cancelled result carries ``artifact_attribution:
    "shared_unproven"``: the shared tree is captured outside the normal
    patch-capture seam, so its diff does not prove which actor authored it.

    ``deliver=False`` suppresses the per-task salvage chat delivery (cascade
    sweeps deliver ONE root message with a children digest instead); under a
    ``cascade_claim`` a child whose own intent write failed is still stopped.
    """
    q = _queue_module()
    from supervisor import workers
    from supervisor.ended_work_helpers import PRIOR_OWNER_UNCONFIRMED, closes_only_parked_row, yield_to_dispatch
    from supervisor.queue_timeouts import deadline_marker

    task_id = str(task_id or "").strip()
    if not task_id:
        return CANCEL_NOT_FOUND

    from supervisor.expired_park_close import conditional, drive

    # A parked Close never enters the retry, process, inline-turn or missing-row lanes.
    if split_retry is None and conditional(_active_intent(q, task_id, include_close=True)):
        exact = _claim_intent(q, task_id)
        if exact.get("claim_refused") or not exact:
            return CANCEL_FAILED
        if conditional(exact):
            return drive(q, task_id, exact)
        _release_intent_claim(q, task_id, error="An ordinary Stop joined Close", intent=exact)
        return CANCEL_FAILED

    from ouroboros.cancel_intents import SCOPE_SINGLE, SPLIT_EXIT_WAIT, _LATCH_SOURCE
    from supervisor.task_ownership import TaskOwnershipRead, observe_cancel_retry
    intent_before = _active_intent(q, task_id)
    if split_retry is not None and (not deliver or cascade_claim or not _single_split_stop(intent_before)):
        return CANCEL_FAILED  # the providerless handoff owns only its original single Stop
    # A proven physical latch can have a successor; its debt stays on the physical id.
    exact_latch = intent_before.get("source") == _LATCH_SOURCE and intent_before.get("scope") == SCOPE_SINGLE
    retry = (TaskOwnershipRead(q.DRIVE_ROOT), task_id, "") if exact_latch else observe_cancel_retry(q, task_id)
    if retry is None:
        return CANCEL_FAILED
    reads, retry_target, settled_retry_status = retry
    if split_retry is not None and (retry_target != task_id or settled_retry_status or not split_retry(intent_before)):
        return CANCEL_FAILED
    if settled_retry_status:
        return _settle_retry_lineage_completion(q, task_id, retry_target, settled_retry_status)
    if retry_target != task_id:
        return _cancel_live_retry_successor(q, task_id, retry_target, deliver=deliver)
    # The capture judges the row prepared outside the lock (A3): a full parse
    # under the queue lock makes every admission wait on SQLite, and a result
    # landing meanwhile is re-read after the kill (completion wins) or on miss.
    prepared = reads.prepared(task_id)
    if ((cascade_claim or {}).get("task_id") == task_id and prepared.get("status") == "interrupted"
            and prepared.get("superseded_by")):
        with q._queue_lock:
            if (task_id not in q.RUNNING and not any(isinstance(r, dict) and r.get("id") == task_id for r in q.PENDING)
                    and not any(w.busy_task_id == task_id for w in workers.WORKERS.values())):
                return CANCEL_NOT_FOUND  # only the addressed physical retry still owes custody
    settled = settled_status_of(prepared)
    from supervisor.cancel_publication import runner_takes_stop  # a witnessed Presence author's Stop is its runner's
    runner_owned = not settled and runner_takes_stop(q, task_id, prepared)

    # Claim before capture so the loser cannot put a row back or settle a miss.
    # Keep the previous claim for takeover below. A crash can strand a reaping
    # slot that assignment, health checks and crash detection all skip.
    if split_retry is not None:
        intent = _claim_intent(q, task_id, split_retry=split_retry)
    elif not deliver and SPLIT_EXIT_WAIT in intent_before:
        intent = _claim_intent(q, task_id, quiet=True)
    else:
        intent = _claim_intent(q, task_id)
    if intent.get("claim_refused") or (split_retry is not None and not intent):
        return CANCEL_FAILED
    if conditional(intent):
        return drive(q, task_id, intent)
    if not intent and not cascade_claim:
        # No durable request, no authority: typed from the stored result, nothing touched.
        return CANCEL_ALREADY_SETTLED if settled else CANCEL_NOT_FOUND
    deliver = deliver and not intent.get("cascade_latch")  # only the tree summarizes this recovery
    request_id = str(intent.get("request_id") or "")
    # Takeover authority (AR2-11, re-based on claim-first): our claim proves a
    # takeover ONLY if the pre-claim row was an ABANDONED custody claim on the
    # SAME intent. A live claimant would have refused us; a reaper-marked slot
    # carries no claim at all (the reaper owns that kill, and our trivially-
    # successful claim of a ``requested`` row grants no right to its slot).
    # The old under-lock re-read is superseded: a concurrent custody that
    # re-claimed after our pre-read would have made OUR claim the refused one.
    took_over_abandoned_claim = bool(
        intent
        and isinstance(intent_before, dict)
        and _reaping_owner_abandoned(intent_before)
        and str(intent_before.get("request_id") or "") == request_id
    )

    # ---- phase 1: capture under the lock -----------------------------------
    captured_was_reaping = False
    captured_pending = None
    prior_unconfirmed = False
    captured_awaiting = None  # a conversation-lane turn no carrier holds yet: no process, held like PENDING
    captured_worker = None
    captured_meta = None
    captured_running = None
    with q._queue_lock:
        # A settled result can still have a worker spending on post-task cognition (GR6-1).
        # Assignment retries own task_done and its event_published check even after copy-back.
        # The deadline reaper yields to Stop.
        for index, item in enumerate(q.PENDING):
            if str(item.get("id")) == task_id:
                if settled and isinstance(item.get("_terminalization_retry"), dict) and deadline_marker(item) is None:
                    break
                # Keep the row visible to boot and its snapshot until the old pool is checked.
                prior_unconfirmed = not settled and item.get("_prior_terminal_unchecked") == PRIOR_OWNER_UNCONFIRMED
                if not prior_unconfirmed:
                    q.PENDING.pop(index)
                captured_pending = None if settled else item
                break
        if not settled and captured_pending is None:
            from supervisor.conversation_lane import take_awaiting_turn
            captured_awaiting = take_awaiting_turn(task_id)
            captured_pending = captured_awaiting["task"] if captured_awaiting else None
        if captured_pending is None:
            for worker in workers.WORKERS.values():
                if worker.busy_task_id == task_id and not runner_owned:
                    from ouroboros.headless import terminal_task_files_ready
                    bound_task = (q.RUNNING.get(task_id) or {}).get("task") or {"id": task_id}
                    if (settled and not _worker_possibly_alive(worker)
                            and terminal_task_files_ready(q.DRIVE_ROOT, bound_task, prepared)):
                        # Settled result AND provably dead process: no live
                        # ownership remains — the fast path below settles and
                        # recovers a stranded ``reaping`` marker. Only a
                        # possibly-ALIVE worker (post-task cognition still
                        # spending) is worth the capture/kill path.
                        break
                    captured_was_reaping = bool(getattr(worker, "reaping", False))
                    if captured_was_reaping and not took_over_abandoned_claim:
                        # The slot is ALREADY owned — by the reaper or
                        # another in-flight custody. Exactly one owner
                        # kills, publishes and respawns; a second taker
                        # would double-kill and double-respawn the slot.
                        # `failed` is honest here: the task is not settled
                        # yet, the caller's sweep retries, and the
                        # postcondition keeps refusing success until the
                        # real owner confirms death and persists the
                        # outcome. Our claim is released so the watchdog
                        # (or the real owner) is not blocked by a claim
                        # whose holder deliberately backed off.
                        break
                    captured_worker = worker
                    # Assignment, health and crash detection skip a reaping slot. Keep its
                    # lineage in RUNNING until death and the saved ending are confirmed:
                    # during the off-lock kill, task_subtree_is_live must still see it or
                    # a concurrent cascade could report settlement over a live process.
                    captured_running = q.RUNNING.get(task_id)
                    captured_meta = dict(captured_running or {})
                    captured_worker.reaping = True
                    break

    if prior_unconfirmed:
        _release_intent_claim(q, task_id, error="prior execution ownership unconfirmed", intent=intent)
        return CANCEL_FAILED
    if captured_worker is not None and not cascade_claim and closes_only_parked_row(intent):
        # A dispatch that got there first keeps its process; a Stop or cascade that joined the closure is carried out.
        intent = yield_to_dispatch(q, task_id, intent, captured_worker, captured_was_reaping)
        if isinstance(intent, str):
            return intent
    if captured_pending is None and captured_worker is None:
        from ouroboros.review_operation import task_has_live_review_operation

        unsure: List[str] = []
        if task_has_live_review_operation(q.DRIVE_ROOT, task_id, unsure=unsure):
            # The operation reads this durable Stop. Keep it open until paid
            # workers release custody; a terminal author is not proof of that.
            waiting_for = "review_controller_unverified" if unsure else "review_operation"
            if observation is not None:
                observation.member_waits[task_id] = waiting_for
            error = "review controller liveness could not be confirmed" if unsure else "review operation still owns paid work"
            _release_intent_claim(q, task_id, error=error, intent=intent, waiting_for=waiting_for)
            return CANCEL_FAILED
        # A settled row does not prove the direct turn is done: the pipeline
        # persists the terminal BEFORE post-task cognition, whose in-process
        # synthesis thread outlives the turn's own liveness (the pooled twin:
        # a settled-but-live worker still goes through the kill path). Live
        # ownership wins over the settled fast path; the stored terminal
        # stays the answer either way.
        turn = workers.direct_chat_turn(task_id)
        from supervisor.cancel_publication import finish_in_process_turn  # a live inline Presence turn too
        in_process = finish_in_process_turn(q, task_id, turn, prepared, intent=intent, deliver=deliver,
                                            runner_owned=runner_owned, observation=observation)
        if in_process is not None:
            return in_process
    if settled and captured_worker is None and not captured_was_reaping:
        if intent or cascade_claim:
            from ouroboros.headless import terminal_task_files_ready
            from ouroboros.cancel_retry_lineage import retry_root_shape

            if (not terminal_task_files_ready(q.DRIVE_ROOT, prepared, prepared)
                    or not prepared.get("child_drive_root") and retry_root_shape(task_id, prepared)["is_retry_root_attempt"]):
                return _finalize_cancel_intent_on_miss(q, task_id, intent=intent, deliver=deliver)
        # A slot stranded at ``reaping`` by a custody attempt that crashed is
        # recovered HERE too: the task settled on its own afterwards, so nothing
        # else will ever revisit that worker.
        _recover_stranded_reaping_slot(q, task_id, intent_before)
        # GR5-3: the task is dead but its delegated runs may not be — the fast
        # already-settled path audits custody exactly like the kill path and
        # threads the disclosure into the miss-lane delivery.
        unreconciled = _reconcile_delegated_runs_on_kill(q, task_id)
        try:
            owed_ok = _deliver_settled_stop(q, task_id, settled, unreconciled, deliver=bool(intent) and deliver)
        except Exception as exc:
            _release_intent_claim(q, task_id, error=f"settled result unavailable: {type(exc).__name__}", intent=intent)
            return CANCEL_FAILED
        _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                 outcome=SETTLED_ALREADY, detail=settled)
        return CANCEL_ALREADY_SETTLED
    if captured_was_reaping and captured_worker is None:
        # The reaping-refusal branch above: nothing was mutated; give the claim
        # back so the real owner or the watchdog can finish.
        if intent:
            _release_intent_claim(
                q, task_id, error="slot owned by reaper or live custody",
                intent=intent,
            )
        return CANCEL_FAILED
    try:
        from ouroboros.cancel_retry_lineage import retry_root_shape

        # A logical cascade aliases the physical retry instead of minting an exact leaf claim.
        covering = (cascade_claim if not intent and cascade_claim
                    and retry_root_shape(task_id, prepared)["is_retry_root_attempt"] else None)
        if captured_pending is not None:
            return _finish_captured_pending(task_id, captured_pending, intent=intent, awaiting=captured_awaiting,
                                            may_close=not cascade_claim, covering_retry_stop=covering,
                                            told=observation.sessions if observation is not None else None)
        if captured_worker is not None:
            # ``settled_status`` (GR6-1b): a settled RESULT with a live WORKER
            # goes through the SAME kill/join path — the stored terminal truth
            # is preserved and the intent settles only after confirmed death.
            return _finish_captured_running(
                task_id, captured_worker, captured_meta or {},
                intent=intent, deliver=deliver, settled_status=settled,
                captured_running=captured_running, observation=observation, covering_retry_stop=covering,
            )
        return _finalize_cancel_intent_on_miss(q, task_id, intent=intent, deliver=deliver)
    except Exception:
        # A crash BETWEEN the capture and the respawn is what strands a slot at
        # ``reaping`` forever (the reaper's step-5 self-heal has the same
        # shape). Give the custody back and reopen the intent so the watchdog
        # retries instead of skipping the slot for the rest of the process life.
        log.error("Cancellation custody for %s raised; releasing custody", task_id, exc_info=True)
        _restore_custody(task_id, pending=None if captured_awaiting else captured_pending, worker=captured_worker,
                         awaiting=captured_awaiting)
        _release_intent_claim(
            q, task_id, error="custody raised mid-teardown",
            intent=intent,
        )
        return CANCEL_FAILED


# Forensic settle outcome for "the task had already settled on its own".
SETTLED_ALREADY = "already_settled"


def _worker_possibly_alive(worker: Any) -> bool:
    """Whether a captured slot's process may still be running — fail-CLOSED.

    Used only by the settled-capture gate (GR6-1b): a probe that raises must
    answer "possibly alive" so custody proceeds through the kill path and
    CONFIRMS the death, never assumes it.
    """
    try:
        return bool(worker.proc.is_alive())
    except Exception:
        return True


def _active_intent(q: Any, task_id: str, *, include_close: bool = False) -> Dict[str, Any]:
    """The durable intent row for this task, or ``{}`` (fail-soft)."""
    try:
        from ouroboros.cancel_intents import active_intent

        return active_intent(q.DRIVE_ROOT, task_id, include_close=include_close) or {}
    except Exception:
        log.debug("cancel-intent read failed for %s", task_id, exc_info=True)
        return {}


def _reaping_owner_abandoned(intent: Dict[str, Any]) -> bool:
    """Whether a ``reaping`` slot's custody owner is provably gone.

    Only claim_is_abandoned authorizes takeover. A reaper's marker carries no claim,
    and a live claimant keeps its slot regardless of age. An abandoned marker would
    keep assignment skipping this slot and every watchdog retry failing.
    """
    try:
        from ouroboros.cancel_intents import claim_is_abandoned

        return bool(intent) and claim_is_abandoned(intent)
    except Exception:
        log.debug("cancel-intent abandonment check failed", exc_info=True)
        return False


def _recover_stranded_reaping_slot(q: Any, task_id: str, intent: Dict[str, Any]) -> bool:
    """Clear (and respawn) a worker slot a DEAD custody attempt left ``reaping``.

    Mirrors the reaper's own self-heal: assignment, ``ensure_workers_healthy``
    and the crash detector all skip a ``reaping`` slot, so a marker whose owner
    crashed removes a worker from the pool permanently. Gated on the same
    abandoned-claim proof as the takeover — the reaper's own markers are never
    touched.
    """
    if not _reaping_owner_abandoned(intent):
        return False
    from supervisor import workers

    target = None
    with q._queue_lock:
        for worker in list(workers.WORKERS.values()):
            if worker.busy_task_id == task_id and getattr(worker, "reaping", False):
                target = worker
                break
        if target is None:
            return False
        try:
            alive = bool(target.proc.is_alive())
        except Exception:
            alive = False
        if alive:
            # The process outlived its custody: releasing the marker alone would
            # hand a live process back to assignment, so leave the slot owned and
            # let the next custody attempt kill it.
            return False
    log.warning(
        "Recovering worker slot %s stranded at reaping by an abandoned cancellation custody (task %s)",
        getattr(target, "wid", "?"), task_id,
    )
    _reconcile_dead_review_owner(q.DRIVE_ROOT, int(getattr(target.proc, "pid", 0) or 0))
    try:
        workers.respawn_worker(target.wid, expected_worker=target)
    except Exception:
        log.warning("Respawn of stranded slot for %s failed; clearing the marker", task_id, exc_info=True)
        with q._queue_lock:
            slot = workers.WORKERS.get(target.wid)
            if slot is target:
                slot.reaping = False
    return True


def _claim_intent(q: Any, task_id: str, *, split_retry=None, quiet=False) -> Dict[str, Any]:
    """Claim before capture so a miss cannot settle alongside a live owner.

    A live claim or failed read refuses custody. An empty result means no
    matching intent, so only a separate cascade can authorize a mutation.
    The boot handoff checks its request again inside the claim write.
    """
    try:
        from ouroboros.cancel_intents import claim_intent

        # A late ordinary driver cannot consume a wait released since its scope read.
        defer = not q.INITIALIZED and not quiet and split_retry is None
        return claim_intent(q.DRIVE_ROOT, task_id, owner="cancel_task_custody",
                            split_retry=split_retry, defer_split=defer) or {}
    except Exception:
        log.warning("cancel-intent claim failed for %s; refusing custody", task_id, exc_info=True)
        return {"claim_refused": True, "claim_error": "claim_read_failed"}


def _settle_retry_lineage_completion(
    q: Any, intent_task_id: str, retry_task_id: str, retry_status: str,
) -> str:
    """Settle an ancestor intent after its physical retry already finished.

    The successor's terminal result is the completion-wins authority.  Rewriting
    the historical interrupted row as cancelled would publish a second outcome
    and hide the successor that actually finished.  A cascade claim is released
    by the existing scope guard and remains for the cascade postcondition.
    """
    intent = _claim_intent(q, intent_task_id)
    if intent.get("claim_refused"):
        return CANCEL_FAILED
    if intent:
        from supervisor.cancel_publication import _settled_retry_files_ready

        try:
            if not _settled_retry_files_ready(q, retry_task_id):
                raise RuntimeError("retry terminal not ready")
        except Exception:
            _release_intent_claim(q, intent_task_id, error="retry terminal file publication unresolved", intent=intent)
            return CANCEL_FAILED
        _settle_intent(
            q,
            intent_task_id,
            outcome=SETTLED_ALREADY,
            detail=f"physical retry {retry_task_id} already settled as {retry_status}",
            intent=intent,
        )
    return CANCEL_ALREADY_SETTLED


def _cancel_live_retry_successor(
    q: Any, intent_task_id: str, retry_task_id: str, *, deliver: bool,
) -> str:
    """Carry one legacy immediate-single intent onto its physical retry.

    New single ingresses canonicalize in ``request_cancel`` and never need this
    compatibility lane.  Cascade and graceful policies have different owners;
    copying either onto a leaf and immediately calling custody would bypass the
    cascade postcondition or the paid finalization window, so those shapes fail
    closed and retain their original intent.
    """
    intent_before = _active_intent(q, intent_task_id)
    try:
        from ouroboros.cancel_intents import SCOPE_CASCADE, STOP_POLICY_FINALIZE, stop_policy

        if str(intent_before.get("scope") or "") == SCOPE_CASCADE or stop_policy(intent_before) == STOP_POLICY_FINALIZE:
            log.error("Refusing legacy retry-intent transfer for policy-owned task %s -> %s", intent_task_id, retry_task_id)
            return CANCEL_FAILED
    except Exception:
        return CANCEL_FAILED
    intent = _claim_intent(q, intent_task_id)
    if intent.get("claim_refused"):
        return CANCEL_FAILED
    if not intent:
        # A2: no durable request on the logical root mints none on its retry.
        return CANCEL_NOT_FOUND
    from ouroboros.cancel_intents import conditional_park_close
    if conditional_park_close(intent):
        from supervisor.expired_park_close import drive
        return drive(q, intent_task_id, intent)
    try:
        from ouroboros.cancel_intents import request_cancel

        request_cancel(q.DRIVE_ROOT, retry_task_id, reason=str(intent.get("reason") or "logical retry cancellation"),
                       source="timeout_retry_lineage", requested_by=str(intent.get("requested_by") or ""),
                       allow_settled_target=True)
    except Exception:
        log.error(
            "Could not carry cancellation from retry ancestor %s to %s",
            intent_task_id,
            retry_task_id,
            exc_info=True,
        )
        _release_intent_claim(
            q, intent_task_id,
            error="retry-lineage cancel intent write failed",
            intent=intent,
        )
        return CANCEL_FAILED

    outcome = cancel_task_custody(retry_task_id, deliver=deliver)
    if outcome not in _CANCEL_TERMINALIZED:
        _release_intent_claim(
            q, intent_task_id,
            error=f"retry-lineage custody did not settle ({outcome})",
            intent=intent,
        )
        return CANCEL_FAILED
    _settle_intent(
        q,
        intent_task_id,
        outcome=outcome,
        detail=f"logical cancellation followed live retry {retry_task_id}",
        intent=intent,
    )
    return outcome


def _settle_intent(
    q: Any, task_id: str, *, outcome: str, detail: str = "",
    intent: Optional[Dict[str, Any]] = None,
) -> bool:
    """Report whether this exact claim settled (fail-soft).

    Only this custody's exact request and generation fence the write. Cascade
    coverage alone does not let a member settle another claim.

    CASCADE OWNERSHIP (GR3-1, superseding the GR2-1e live-descendants gate): a
    ``scope=cascade`` intent is the WHOLE TREE's watchdog replay trigger AND
    the postcondition's summary obligation — per-task custody NEVER settles
    it, even when every descendant is already dead. A per-task settle over a
    dead-descendants cascade root would skip the tree's one owed summary (the
    incident's replay-to-silence shape). The refusal is enforced ATOMICALLY
    inside ``cancel_intents.settle_intent`` against the CURRENT durable scope
    — so a stale claim snapshot of an intent widened to cascade mid-flight
    cannot settle it either — and this caller's fenced claim is released in
    the same write, keeping the intent watchdog-replayable.
    """
    if not intent or not intent.get("request_id") or type(intent.get("generation")) is not int:
        return False
    try:
        from ouroboros.cancel_intents import settle_intent

        return settle_intent(
            q.DRIVE_ROOT, task_id, outcome=outcome, detail=detail,
            expected_generation=intent["generation"], request_id=intent["request_id"],
        ) is not None
    except Exception:
        log.debug("cancel-intent settle failed for %s", task_id, exc_info=True)
        _release_intent_claim(q, task_id, error="cancel-intent settlement failed", intent=intent)
        return False


def _release_intent_claim(
    q: Any, task_id: str, *, error: str,
    intent: Optional[Dict[str, Any]] = None, waiting_for: str = "",
) -> None:
    """Return this exact claim to ``requested`` so the watchdog retries (fail-soft)."""
    if not intent or not intent.get("request_id") or type(intent.get("generation")) is not int:
        return
    try:
        from ouroboros.cancel_intents import release_claim

        release_claim(
            q.DRIVE_ROOT, task_id, error=error,
            expected_generation=intent["generation"], request_id=intent["request_id"],
            waiting_for=waiting_for, observed_intent=intent,
        )
    except Exception:
        log.debug("cancel-intent claim release failed for %s", task_id, exc_info=True)


def _restore_custody(
    task_id: str, *, pending: Any = None, worker: Any = None,
    worker_reaping: bool = False, awaiting: Any = None,
) -> None:
    """Release custody after a failed cancellation.

    A captured PENDING task is put back in the queue. A RUNNING task needs no
    re-insert — capture never removed its row, so there is no ghost state to
    reconstruct; releasing the slot marker is the whole restore (a stranded
    ``reaping`` slot is skipped by assign and the health check forever).

    ``worker_reaping`` is the marker value to restore. The default False is
    right for the OWNING custody (it set the marker itself and its claim is
    released for the watchdog); a LOSER whose claim was refused passes the
    as-found value instead, because a True it found belongs to the concurrent
    winner still mid-kill (AR2-11).
    """
    q = _queue_module()
    with q._queue_lock:
        if pending is not None and task_id not in q.RUNNING and all(str(t.get("id")) != task_id for t in q.PENDING):
            q.PENDING.append(pending)
        if awaiting is not None:  # a captured awaiting lane row returns to RUNNING, never PENDING
            q.RUNNING.setdefault(task_id, awaiting)
        if worker is not None:
            worker.reaping = worker_reaping


def _finish_captured_pending(task_id: str, task: Dict[str, Any], *, intent: Optional[Dict[str, Any]] = None,
                             awaiting: Any = None, may_close: bool = True, exact_park: Any = None,
                             covering_retry_stop: Optional[Dict[str, Any]] = None,
                             told: Optional[List[Dict[str, Any]]] = None) -> str:
    """A queued task (or a lane turn ``awaiting`` its carrier) has no process, but a parked one may have run: what it left
    is saved first (``prepare_stop``), the result persisted second, published third. Under a cascade (``may_close``
    False) a closure intent it joined is an ordinary cancel of the row, and the cascade stops the tree's runs (``told``)."""
    q = _queue_module()
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, write_task_result
    from supervisor.cancel_publication import with_terminal_parent
    from supervisor.ended_work_helpers import prepare_closure, prepare_stop, stop_closed_runs

    answer_waiter = None
    if awaiting is not None:
        from supervisor.conversation_lane import armed, spawn_refusal

        if not armed() and spawn_refusal():  # the failed initializer left no task_done consumer
            from ouroboros.presence_carrier import unstarted_stop_waiter

            answer_waiter = unstarted_stop_waiter(task_id, awaiting)
    cost_fields = _reconstructed_cost_fields(q, task_id, task)
    closure = prepare_closure(q, task_id, task, intent, awaiting, cost_fields, exact=exact_park) if may_close else None
    if isinstance(closure, str):
        return closure
    closing, saved = closure or {}, {"note": "", "captured": "never_started", "ran": False}
    if not closing and awaiting is None:
        saved = prepare_stop(q, task_id, task, intent, cost_fields, settles=covering_retry_stop is None, told=told)
        if isinstance(saved, str):
            return saved
    try:
        existing = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}  # what the look just kept, or a retry
        publication = ({"_last_word": closing.get("last_word"), "_publication": closing.get("commit_guard")}
                       if closing else _cascade_result_guard(q, task_id, intent, covering_retry_stop=covering_retry_stop))
        stored = write_task_result(
            q.DRIVE_ROOT, task_id, STATUS_CANCELLED, _cancel_observed=True,
            **publication, **{**closing.get("lineage", {}), **_cancel_result_fields(
                task, existing=existing, result=closing.get("result") or f"Task cancelled by user/agent request.{saved['note']}",
                **closing.get("cancel_fields", {"artifact_capture": saved["captured"]}),
                **cost_fields, **_intent_outcome_fields(intent or {}),
            )},
        )
    except Exception:
        log.warning("Cancel persistence failed for pending task %s", task_id, exc_info=True)
        _restore_custody(task_id, pending=None if awaiting else task, awaiting=awaiting)
        _release_intent_claim(q, task_id, error="pending cancel persistence failed", intent=intent)
        return CANCEL_FAILED
    if closing.get("refused"):  # the closure's own transaction saw the work's control change: the row returns
        return closing["withdraw"]()
    announce = (exact_park or {}).get("announce") or (lambda _outcome: True)  # an exact Close's requester hears first
    if str((stored or {}).get("status") or "") != STATUS_CANCELLED:
        # The writer's monotonic guard refused it: it settled on its own between capture and write; that stands.
        if not announce(CANCEL_ALREADY_SETTLED):
            return CANCEL_FAILED
        if covering_retry_stop is None:
            _settle_intent(q, task_id, outcome=SETTLED_ALREADY, detail=str((stored or {}).get("status") or ""), intent=intent)
        return CANCEL_ALREADY_SETTLED
    if closing or may_close and saved["ran"]:
        stop_closed_runs(q, task_id)  # behind that durable verdict, before the intent settles
    if not announce(CANCEL_CANCELLED):  # the written verdict stands; the replay delivers, then settles and publishes
        return CANCEL_FAILED
    if covering_retry_stop is None:  # only the logical cascade's postcondition settles its claim
        _settle_intent(q, task_id, outcome="cancelled", detail=closing.get("detail") or "cancelled while pending", intent=intent)
    if answer_waiter is not None:
        answer_waiter()  # the durable cancellation answers the exact request, even without a draining loop
    q._emit_cancel_task_done(with_terminal_parent(task, stored), task_id, cost_fields=cost_fields,
                             **({"presence_waiter_retired": True} if answer_waiter is not None else {}))
    q.persist_queue_snapshot(reason="cancel_pending")
    return CANCEL_CANCELLED


def _finish_captured_running(
    task_id: str, worker: Any, meta: Dict[str, Any], *,
    intent: Optional[Dict[str, Any]] = None, deliver: bool = True,
    settled_status: str = "", captured_running: Optional[Dict[str, Any]] = None,
    observation: Optional[CascadeObservation] = None,
    covering_retry_stop: Optional[Dict[str, Any]] = None,
) -> str:
    """A running task: CONFIRM the process is dead, persist, then publish.

    A4 ordering: confirmed death → natural child-result copy (completion WINS) →
    workspace artifact capture from the REAL tree → settled durable result →
    delivery + ``task_done`` → drive cleanup.

    A settled_status can be an early checkpoint. Fully published CURRENT stays
    byte-identical; incomplete child adoption/artifacts use the existing file
    helper after confirmed death, before owed delivery, settlement and cleanup.
    """
    q = _queue_module()
    from supervisor.worker_pool_lifecycle import kill_worker_tree, remember_launch_groups
    from supervisor.worker_health import observe_stopping_calls, retire_confirmed_worker_consumers
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, write_task_result

    task = meta.get("task") if isinstance(meta.get("task"), dict) else {}

    # ---- phase 2: kill and join OUTSIDE the lock ---------------------------
    # EVERY exit from this phase restores custody: an exception from the platform
    # kill, the service-pid lookup or a join would otherwise strand a possibly-live
    # worker outside RUNNING, where `task_subtree_is_live` cannot see it and the
    # cascade would report a settled tree.
    try:
        with observe_stopping_calls(q.DRIVE_ROOT, {task_id: meta}, process=worker.proc) as interrupted:
            if worker.proc.is_alive():
                if worker.proc.pid:
                    remember_launch_groups([worker])  # only a live worker still proves the group of a leader that exited
                    kill_worker_tree(worker.proc.pid, proc=worker.proc, keep_services=True)
                else:
                    worker.proc.terminate()
            worker.proc.join(timeout=5)
            if worker.proc.is_alive() and worker.proc.pid:
                kill_worker_tree(worker.proc.pid, proc=worker.proc, keep_services=True)
                worker.proc.join(timeout=2)
    except Exception:
        log.error("Worker teardown for %s raised; cancellation refused", task_id, exc_info=True)
        _restore_custody(task_id, worker=worker)
        _release_intent_claim(q, task_id, error="worker teardown raised", intent=intent)
        return CANCEL_FAILED
    if worker.proc.is_alive():
        from supervisor import workers
        from supervisor.cancel_publication import _carrier_stamp
        from supervisor.inline_carrier import InlineCarrier

        wait = ""
        inline = isinstance(worker.proc, InlineCarrier)
        if inline and worker.proc.stop_requested and not worker.proc.stop_request_failed:
            with q._queue_lock:
                if (captured_running is not None and q.RUNNING.get(task_id) is captured_running
                        and _carrier_stamp(captured_running) == _carrier_stamp(meta)
                        and meta.get("worker_id") == worker.wid and workers.WORKERS.get(worker.wid) is worker):
                    wait = "inline_executor"
                    if observation is not None:
                        observation.member_waits[task_id] = wait
                        observation.carriers[task_id] = (captured_running, _carrier_stamp(meta))
        # Both branches restore custody. A cooperative thread is still live, but no OS kill was attempted.
        if wait:
            error = "inline executor has not exited"
        else:
            error = "worker survived kill escalation"
            if inline:
                error = "inline Stop request failed" if worker.proc.stop_request_failed else "inline executor ownership unconfirmed"
            log.error("Cancellation not confirmed for %s: %s", task_id, error)
        _restore_custody(task_id, worker=worker)
        _release_intent_claim(q, task_id, intent=intent, waiting_for=wait, error=error)
        return CANCEL_FAILED

    interrupted("app_restart" if (intent or {}).get("source") == "owner_restart" else "cancelled")
    _reconcile_dead_review_owner(q.DRIVE_ROOT, int(getattr(worker.proc, "pid", 0) or 0))
    with q._queue_lock:
        retire_confirmed_worker_consumers(worker, captured_running)

    # A terminal checkpoint can precede split-drive adoption and artifact capture.
    # Keep fully published CURRENT byte-identical; complete only work still owed.
    try:
        from ouroboros.headless import prepare_terminal_task_files, terminal_task_files_ready
        from ouroboros.cost_projection import carry_cost_meta

        stored = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
        ready = terminal_task_files_ready(q.DRIVE_ROOT, task, stored)
        if not ready:
            prepared = prepare_terminal_task_files(pathlib.Path(q.DRIVE_ROOT), task)
            stored = load_task_result(q.DRIVE_ROOT, task_id, strict=True) or {}
            ready = terminal_task_files_ready(q.DRIVE_ROOT, task, stored)
            if not ready and (settled_status or prepared.get("terminal_source_present") is not False):
                raise RuntimeError("terminal file publication is unresolved")
        # Decide from adopted terminal truth, not the pre-kill checkpoint. A
        # ready result keeps its own verdict; only our future cancelled write
        # authorizes an immediate request. Unknown file custody returns below
        # without claiming or requesting cancellation; its intent stays open.
        custody_audit = _audit_delegated_runs_on_kill(
            q, task_id, **({} if ready else {"deliberate_terminal": STATUS_CANCELLED}),
        )
        unreconciled = list(custody_audit.get("unreconciled") or [])
        if ready:
            stored_cost = carry_cost_meta(stored) or {
                "cost_accounting_status": "unavailable", "cost_final": False,
                "accounted_upper_bound_usd": None}
            owed_ok = _register_owed_terminal_delivery(
                q, task, task_id, stored, deliver=deliver, unreconciled_runs=unreconciled,
            )
            if covering_retry_stop is None:
                _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                         outcome=SETTLED_ALREADY, detail=str(stored["status"]))
            return _publish_cancelled_task(
                q, task_id, task, worker, stored, stored_cost,
                deliver=deliver, unreconciled_runs=unreconciled,
            )
    except Exception:
        log.warning("Cancel terminal-file recovery remains pending for %s", task_id, exc_info=True)
        _restore_custody(task_id, worker=worker)
        _release_intent_claim(q, task_id, error="terminal file publication unresolved", intent=intent)
        return CANCEL_FAILED

    # Cost reconstruction is EVIDENCE, not custody: a ledger read that fails must
    # degrade to unknown fields rather than strand a task whose worker is already
    # dead (supervisor/events.py::_authoritative_terminal_cost treats unavailable
    # accounting the same way).
    cost_fields = _reconstructed_cost_fields(q, task_id, task)
    # Rescue the partial result BEFORE the durable write — symmetrically with the
    # timeout kill (task_reaper), and for a stronger reason: publication below
    # DELETES a subagent's drive, so the observability blobs this reads are the
    # only copy of the work the cancelled task had already done (BIBLE P1). An
    # owner who cancels a task should not lose strictly more than a supervisor
    # timeout would.
    # A4: so is the REAL workspace tree, never a blanket "missing" stamp (owner batch-1 9=A). A task killed before its
    # durable row existed has nothing to capture onto and says so: a capture there once wrote a fabricated ``completed``,
    # which was then delivered (F5).
    from supervisor.ended_work_helpers import save_before_stop, sessions_ending

    salvage_note, salvage_text, salvage_path, captured = save_before_stop(
        q, task, task_id, running=True, told=sessions_ending(custody_audit))
    # GR3-2 minimal write-fence: the kill/join window above is where a stale
    # takeover could have re-claimed the intent. Re-verify OUR claim (pid +
    # generation) immediately before the durable terminal write; a lost claim
    # aborts the publication — the new owner (or the watchdog) writes the
    # terminal. Deliberately NOT a renewable-lease subsystem: one re-read at
    # the one write that matters. The release below is fenced, so it no-ops
    # when the claim really moved and only reopens OUR claim when the re-read
    # merely failed (fail-closed toward the watchdog, never a wedged claim).
    if intent and intent.get("request_id"):
        try:
            from ouroboros.cancel_intents import claim_still_owned

            still_ours = claim_still_owned(q.DRIVE_ROOT, task_id, intent)
        except Exception:
            still_ours = False
        if not still_ours:
            log.error(
                "Cancellation custody for %s lost its intent claim before the "
                "terminal write; aborting publication", task_id,
            )
            _restore_custody(task_id, worker=worker)
            _release_intent_claim(
                q, task_id, error="claim lost before terminal write", intent=intent,
            )
            return CANCEL_FAILED
    # GR2-4, owed before the terminal row (owner Fork 2): a settle landing between the write
    # and the registration sees the debt, never a Done card without the answer; the stop-episode
    # id keeps the publish below idempotent and a crash between settle and send replays it.
    # Completion wins: cancel_publication withdraws this salvage and owes the kept result.
    owed_ok = _register_owed_terminal_delivery(
        q, task, task_id, {"status": STATUS_CANCELLED, **_intent_outcome_fields(intent or {})}, deliver=deliver,
        salvage_text=salvage_text, salvage_path=salvage_path,
        unreconciled_runs=unreconciled,
    )
    try:
        existing = load_task_result(q.DRIVE_ROOT, task_id) or {}
        stored = write_task_result(
            q.DRIVE_ROOT, task_id, STATUS_CANCELLED, _cancel_observed=True,
            **_cascade_result_guard(q, task_id, intent, covering_retry_stop=covering_retry_stop),
            **_cancel_result_fields(
                task, existing=existing, artifact_capture=captured, **cost_fields,
                **_intent_outcome_fields(intent or {}),
                # UNCONDITIONAL (D1b): a clean audit writes [] so a stale
                # non-empty list from an earlier terminal write is cleared by
                # this same merge-write; the audit envelope rides the same
                # single write (R2) so list and envelope stay coherent.
                **_custody_disclosure_fields(custody_audit),
                # The cause belongs to the INTENT, not to the lane: a fence the
                # snapshot restore minted says the server stopped whether the
                # miss lane or this kill path settles it (ONE producer). Any
                # other cancel has no such cause and states the kill.
                result=(
                    shutdown_cancel_text(intent or {})
                    or "Running task cancelled and worker terminated."
                ) + salvage_note,
            ),
        )
    except Exception:
        log.warning("Cancel persistence failed for running task %s", task_id, exc_info=True)
        _restore_custody(task_id, worker=worker)
        _release_intent_claim(q, task_id, error="cancel persistence failed", intent=intent)
        return CANCEL_FAILED

    # ---- DURABLE BOUNDARY CROSSED -----------------------------------------
    # The task's terminal truth is on disk. Everything past this line is
    # publication and slot hygiene: it is FAIL-SOFT and idempotent, because
    # answering 503 now would report a cancellation that demonstrably happened,
    # and a raising respawn must never leave the slot stranded at `reaping`.
    stored_status = str((stored or {}).get("status") or STATUS_CANCELLED)
    # GR3-4: a registration that could NOT be made durable leaves the intent OPEN (claim
    # released for the watchdog) instead of settling over an unowed answer; the retry finds
    # the settled result and re-delivers on the miss lane. Completion wins (owner 4=A).
    if stored_status != STATUS_CANCELLED:
        if not terminal_task_files_ready(q.DRIVE_ROOT, task, stored):
            _restore_custody(task_id, worker=worker)
            _release_intent_claim(q, task_id, error="concurrent completion still owes terminal files", intent=intent)
            return CANCEL_FAILED
        owed_ok = _register_owed_terminal_delivery(
            q, task, task_id, stored, deliver=deliver,
            salvage_text=salvage_text, salvage_path=salvage_path,
            unreconciled_runs=unreconciled,
        )
    if covering_retry_stop is None:
        # Use the stored winner; the logical cascade settles only after its own summary is owed.
        cancelled = stored_status == STATUS_CANCELLED
        _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                 outcome="cancelled" if cancelled else SETTLED_ALREADY,
                                 detail="worker terminated" if cancelled else stored_status)
    return _publish_cancelled_task(
        q, task_id, task, worker, stored, cost_fields,
        deliver=deliver, salvage_text=salvage_text, salvage_path=salvage_path,
        unreconciled_runs=unreconciled,
    )


# Watchdog cadence guards: an intent younger than this may still be riding its
# own control event; the watchdog leaves it one tick before feeding custody.
_INTENT_WATCHDOG_MIN_AGE_SEC = 10.0


def sweep_cancel_intents(*, now: Optional[float] = None) -> Dict[str, str]:
    """Feed every open (unclaimed or stale-claimed) cancel intent into custody.

    The watchdog HALF of the phase-A cancel redesign: a lost control event (the
    incident wedged four children forever) no longer strands an intent, because
    the durable projection is re-swept on the supervisor tick and each open
    intent is driven through ``cancel_task_custody`` — the ONE settle owner.
    The watchdog itself never settles or writes terminal state. Also the boot
    driver for migrated legacy latches. Returns ``{task_id: typed outcome}``.
    """
    q = _queue_module()
    try:
        from ouroboros.cancel_intents import (
            INTENT_CLAIMED, active_intents, claim_is_abandoned,
        )
        from supervisor.owner_stop import OWNER_STOP_HOLDING, sweep_owner_stop_hold
    except Exception:
        return {}
    import time as _time

    current = now if now is not None else _time.time()
    outcomes: Dict[str, str] = {}
    from supervisor.worker_health import retry_stop_handoff_sweep

    with retry_stop_handoff_sweep(q.DRIVE_ROOT):
        try:
            # GR5-6: the watchdog is THE enforcement read — a corrupt projection is
            # disclosed (typed forensic row) instead of reading as "no intents".
            intents = active_intents(q.DRIVE_ROOT, disclose_corruption=True, include_close=True)
        except Exception:
            log.debug("cancel-intent sweep read failed", exc_info=True)
            return {}
        for task_id, intent in intents.items():
            if intent.get("state") == INTENT_CLAIMED and not claim_is_abandoned(intent, now=current):
                continue  # custody in flight; its owner settles or releases
            if sweep_owner_stop_hold(q, task_id, intent, now=current):
                # S3 policy-aware hold (§12.2 item 9): the graceful episode owns
                # this intent until its shared deadline; custody is NOT fed.
                outcomes[task_id] = OWNER_STOP_HOLDING
                continue
            raw = str(intent.get("requested_at") or "").replace("Z", "+00:00")
            try:
                requested_ts = datetime.fromisoformat(raw).timestamp()
            except (TypeError, ValueError):
                requested_ts = 0.0
            if requested_ts and (current - requested_ts) < _INTENT_WATCHDOG_MIN_AGE_SEC:
                continue  # give the in-band control event its tick first
            try:
                outcomes[task_id] = drive_cancel_intent_scope(task_id)
            except Exception:
                log.warning("cancel-intent sweep custody failed for %s", task_id, exc_info=True)
                outcomes[task_id] = CANCEL_FAILED
    return outcomes


def _cancel_subtree_sweep(
    q: Any, task_id: str, already: set[str], cascade_token: str = "",
    cascade_claim: Optional[Dict[str, Any]] = None, *, observation: Optional[CascadeObservation] = None,
) -> Tuple[bool, Dict[str, str]]:
    """One snapshot pass over the live subtree of ``task_id``: fence what it sees,
    then cancel it under the root's ``cascade_claim``. Returns
    ``(cancelled_anything, {task_id: typed_outcome})``."""
    from supervisor.queue_timeouts import persisted_parent_edges

    # The stored parent edges, read ONCE before the queue lock: the live maps lose a row the
    # moment its task ends, so a walk through them alone stops at an ended intermediate lead and
    # never reaches the live descendant below it (#6726). The stored edges bridge that gap.
    edges = persisted_parent_edges(q.DRIVE_ROOT)
    with q._queue_lock:
        live: Dict[str, Dict[str, Any]] = {
            str(task["id"]): task
            for task in q.PENDING
            if isinstance(task, dict) and str(task.get("id") or "")
        }
        live.update({
            str(running_id): meta["task"]
            for running_id, meta in q.RUNNING.items()
            if isinstance(meta, dict) and isinstance(meta.get("task"), dict)
        })
        descendants: List[Tuple[int, str]] = []
        for live_id, task in live.items():
            if live_id == task_id:
                continue
            root_id = str(task.get("root_task_id") or "")
            current = task
            current_id = live_id
            distance = 0
            seen: set[str] = set()
            reaches_target = root_id == task_id
            while isinstance(current, dict) and distance < 100:
                parent_id = str(current.get("parent_task_id") or "")
                if not parent_id or parent_id in seen:
                    break
                distance += 1
                if parent_id == task_id:
                    reaches_target = True
                    break
                seen.add(parent_id)
                current_id = parent_id
                current = live.get(parent_id)
                if current is None and edges.get(current_id):
                    # The parent ended and left the live maps: bridge on its stored edge so the
                    # walk reaches past it (#6726).
                    current = {"parent_task_id": edges[current_id]}
            if reaches_target:
                try:
                    distance = max(distance, int(task.get("depth") or 0))
                except (TypeError, ValueError):
                    pass
                descendants.append((distance, live_id))
        cancel_order = [
            item[1] for item in sorted(descendants, reverse=True)
            if item[1] not in already
        ]
        if task_id not in already:
            cancel_order.append(task_id)
        # What runs ends first: a parked task waits unharmed while its folder is saved, a running one works and spends.
        cancel_order.sort(key=lambda live_id: live_id not in q.RUNNING)
        parked = {live_id for live_id in cancel_order if live_id in live and live_id not in q.RUNNING}
        # Fence EVERY id captured in this snapshot before the lock is released:
        # once custody removes them from PENDING/RUNNING, a
        # still-draining schedule event names a parent that no longer exists in the
        # live maps, so the ancestry walk could not reconstruct the chain. Naming
        # the whole captured subtree makes the refusal a direct parent match.
        for fenced_id in cancel_order:
            CANCELLED_ROOT_FENCES[fenced_id] = utc_now_iso()
        if cascade_token:
            # Everything this sweep fenced joins the cascade's protected set for as
            # long as the cascade runs — not just for this one prune call.
            _ACTIVE_CASCADE_FENCES.setdefault(cascade_token, set()).update(cancel_order)
        _prune_cancellation_fences(protected={task_id, *cancel_order})
    if not cancel_order:
        return False, {}
    observation = observation or CascadeObservation()
    observation.snapshot_subtree(q, task_id, cascade_claim or {}, cancel_order, bool(already))
    # Every captured descendant gets its OWN durable intent before custody runs
    # (owner batch-4 1=A applies to the whole tree, not only the id the owner
    # named): a crash mid-cascade otherwise leaves the descendants with no
    # durable fence at all, and a restart could restore and RUN them under a
    # cancelled root. They settle inside this same call on the success path, so
    # the projection stays empty when nothing goes wrong.
    for live_id in cancel_order:
        if live_id == task_id:
            continue
        try:
            from ouroboros.cancel_intents import request_cancel

            # ``allow_settled_target=True`` (GR6-1): every id here was captured
            # from the LIVE maps under the queue lock a moment ago, so live
            # physical ownership exists even when the durable result already
            # settled (a worker burning post-task cognition). Without the flag
            # the mint no-ops and a crash mid-sweep leaves that child unfenced;
            # custody settles the intent ``already_settled`` in this same call
            # once the death is confirmed.
            request_cancel(
                q.DRIVE_ROOT, live_id,
                reason=f"subtree cancellation of {task_id}",
                source="cascade_descendant", requested_by=task_id,
                allow_settled_target=True,
            )
        except Exception:
            # AR2-1 (owner batch-4 1=A): a child whose durable intent could not
            # be written is NOT silently left unfenced. Custody still runs on it
            # this sweep under the root's ``cascade_claim`` (killing it now
            # beats leaving it live), but the failure is surfaced — warning +
            # typed forensic row — and the ROOT's open ``scope=cascade`` intent
            # makes the watchdog replay the WHOLE cascade after a crash,
            # re-attempting this mint.
            log.warning(
                "cascade descendant intent write failed for %s (child of %s); "
                "custody still runs this sweep, watchdog re-feeds via the root's "
                "cascade intent", live_id, task_id, exc_info=True,
            )
            try:
                q.append_jsonl(
                    pathlib.Path(q.DRIVE_ROOT) / "logs" / "supervisor.jsonl",
                    {"ts": utc_now_iso(), "type": "cascade_descendant_intent_write_failed",
                     "root_task_id": task_id, "task_id": live_id},
                )
            except Exception:
                log.debug("descendant intent-failure forensic append failed", exc_info=True)
    outcomes: Dict[str, str] = {}
    cancelled = False
    for live_id in cancel_order:
        # So do the sessions of those parked, all at once and once in a sweep: each folder then takes its time, and an
        # engine that does not answer costs one wait, not one for each helper. A Wrap up (no claim of the tree) lets the
        # root finish with its own sessions; each parked helper's end there with its own row.
        if live_id in parked and cascade_claim and observation.sessions is None:
            observation.sessions = _stop_open_tree_runs(q, task_id, cascade_claim)
        # Children first among those that run, then among the rest (cancel_order), each with its own typed
        # result — the parent's success can never mask a child's refusal.
        # deliver=False: the cascade delivers ONE root summary, not N messages.
        outcomes[live_id] = q.cancel_task_custody(live_id, deliver=False, cascade_claim=cascade_claim, observation=observation)
        cancelled = outcomes[live_id] == q.CANCEL_CANCELLED or cancelled
    return cancelled, outcomes


# Acceptance-fence, budget-resume and Project-deletion transitions live in
# supervisor.queue_transitions (module-size boundary); re-exported so
# `supervisor.queue` keeps ONE public import surface and existing callers are
# unchanged. The dependency is one-way: that module imports nothing from here.
from supervisor.queue_transitions import (  # noqa: E402, F401 -- intentional public re-exports
    _live_descendants_locked,
    _live_retry_target_locked,
    _settled_status,
    clear_acceptance_fence_for_root,
    settled_status_of,
    resume_budget_paused_task,
    resume_project_deletions,
    run_project_deletion,
    start_project_deletion,
    task_has_live_ownership,
    task_subtree_is_live,
    task_subtree_live_reason,
    transition_acceptance_fence,
)
