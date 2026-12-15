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
from typing import Any, Dict, List, Optional, Tuple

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
    _custody_disclosure_fields,
    _deliver_on_miss,
    _finalize_cancel_intent_on_miss,
    _intent_outcome_fields,
    _is_workspace_task_record,
    _load_result_row,
    _publish_cancelled_task,
    _reconcile_delegated_runs_on_kill,
    _reconstructed_cost_fields,
    _register_owed_terminal_delivery,
    _salvage_cancelled_output,
    _settle_or_reopen_intent,
    _stop_open_tree_runs,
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


def _live_tasks_locked(q: Any) -> Tuple[Dict[str, Dict[str, Any]], set[str]]:
    """Under Q: each live task by id, PENDING and every row a process holds (``occupied_rows``), and the ids only an
    ending row holds: links keeping their subtree reachable until a reaper proves the end, never a stop's target."""
    from supervisor.worker_pool_lifecycle import occupied_rows

    live = {tid: task for task in q.PENDING if isinstance(task, dict) and (tid := str(task.get("id") or ""))}
    held = {str(tid): meta["task"] for tid, meta in occupied_rows(q.RUNNING).items()
            if isinstance(meta, dict) and isinstance(meta.get("task"), dict)}
    ending = set(held) - set(live) - set(q.RUNNING)
    live.update(held)
    return live, ending


def root_cancellation_fenced(task: Dict[str, Any], root_task_id: str = "") -> bool:
    """Whether this task descends from ANY task whose cancellation has begun.

    The full ANCESTRY is walked (not just root/immediate parent): `/api/tasks/{id}/
    cancel` accepts any live id, so a mid-tree cascade must also refuse a grandchild
    that a still-live deeper descendant schedules afterwards — its root is the
    original root and its parent is not the cancelled node. Callers hold the queue
    lock, so the live maps (an ending row's link too: ``_live_tasks_locked``) are a
    consistent view; the walk is depth-bounded exactly like the cascade snapshot's.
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
    live, _ending = _live_tasks_locked(_queue_module())
    seen: set[str] = set()
    while parent and parent not in seen and len(seen) < 100:
        if parent in CANCELLED_ROOT_FENCES:
            return True
        seen.add(parent)
        ancestor = live.get(parent)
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


def cancel_task_by_id(task_id: str) -> bool:
    """Cancel a task and its atomically captured live subtree.

    The cascade is SYNCHRONOUS end to end (v6.82.0): the caller is answered only
    once the tree is actually torn down. That single decision is what removes the
    whole family of split-transaction hazards an ack-before-teardown design needs
    machinery for — no durable pre-acknowledgement latch, no partial-latch
    taxonomy, no fence ownership handed between a begin and a background teardown,
    no rollback that could withdraw a concurrent cascade's fences. What remains is
    the ADMISSION FENCE plus bounded re-sweeps.

    A cascade RE-SWEEPS: the snapshot is taken under the queue lock, but a
    `schedule_subagent` event already in the supervisor's drain queue can be
    admitted after it, so one snapshot alone could leave a late descendant
    running under a Cancelled root. Each sweep cancels what it saw; the loop
    stops when a fresh snapshot finds nothing new (bounded, so a pathological
    spawner cannot wedge the caller — the cancelled root's own worker is dead by
    then, so late arrivals are a draining queue, not an ongoing source).

    Every id gets a TYPED outcome from `queue.cancel_task_custody` — a boolean
    OR-aggregate would report success while a child that REFUSED to die is still
    live. Only terminalized ids are marked done; a failed id is retried by the
    next sweep. The call ends with an UNCONDITIONAL postcondition: it returns True
    only if nothing of the subtree is live any more.

    Completion always wins: custody is never taken from a task that already
    reached its own terminal result, and the durable write is refused by the
    result writer's monotonic guard if it settles mid-teardown.

    Cascade-only: a single cancel is ``cancel_task_custody`` with its typed
    outcome; the no-intent boolean facade is gone (invariant 14).
    """
    q = _queue_module()
    task_id = str(task_id or "").strip()
    if not task_id:
        return False
    # Close admission for the TARGET before the first snapshot (a schedule event
    # already draining would otherwise slip in), then each sweep fences every id it
    # captures — so a child naming a since-removed descendant as its parent is still
    # refused. The fence is the authority; the sweeps only catch children admitted
    # before it existed.
    cascade_token = _next_cascade_token(task_id)
    # Scope on the ROOT intent: a watchdog replay must re-run the cascade, not a
    # single cancel that would settle the root and leave descendants live.
    _record_cascade_scope(q, task_id)
    # That root intent is the tree's explicit authority (A2): every custody of
    # this cascade runs under it, so a child whose own mint failed is still
    # stopped; a tree nobody asked to cancel has none and nothing is touched.
    cascade_claim = _active_intent(q, task_id)
    with q._queue_lock:
        CANCELLED_ROOT_FENCES[task_id] = utc_now_iso()
        _ACTIVE_CASCADE_FENCES[cascade_token] = {task_id}
        _prune_cancellation_fences(protected={task_id})
        # Capture the root's task row NOW (for the one cascade summary message):
        # after the sweeps it has left both live maps.
        root_task_row: Dict[str, Any] = {}
        running_meta = q.RUNNING.get(task_id)
        if isinstance(running_meta, dict) and isinstance(running_meta.get("task"), dict):
            root_task_row = dict(running_meta["task"])
        else:
            root_task_row = next(
                (dict(item) for item in q.PENDING
                 if isinstance(item, dict) and str(item.get("id") or "") == task_id),
                {},
            )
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
    failed: set[str] = set()
    all_outcomes: Dict[str, str] = {}
    try:
        for _sweep in range(4):
            swept, outcomes = _cancel_subtree_sweep(q, task_id, already, cascade_token, cascade_claim)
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
            # A refusal stays one until a sweep settles it, even once a shorter graph no longer captures it.
            failed = (failed - already) | {tid for tid, state in outcomes.items() if state == q.CANCEL_FAILED}
        # Delegated runs a settled member's end spared wait for this Stop (its verdict); the check below sees the rest.
        _stop_open_tree_runs(q, task_id, cascade_claim)
        # UNCONDITIONAL postcondition. For a CASCADE the answer is a property of the
        # TREE, not a tally of who did the killing: success means nothing of the
        # subtree is live and nothing refused custody. (A concurrent cascade over
        # an overlapping subtree may legitimately have done the work — reporting
        # that as a failure would turn a settled tree into a 503. The endpoint's
        # own liveness pre-check still answers 404 for a tree that was never live.)
        # PHYSICAL liveness only (GR2-1e): the root's own cascade intent stays
        # open until this very check passes, so counting it would be circular.
        still_live = task_subtree_is_live(task_id, ignore_intents=True)
        # GR3-8: `failed` holds the sweeps' open refusals, but a CONCURRENT
        # cascade/custody may have settled those very ids after that sweep ran
        # (its claim refused ours, then it finished the teardown). Re-judge each
        # against the CURRENT durable status — only a genuinely-unsettled
        # refusal vetoes a converged tree; a stale one must not turn a settled
        # subtree into a skipped summary and a 503.
        failed = {
            tid for tid in failed
            if tid and not _settled_status(q.DRIVE_ROOT, tid)
        }
        if failed or still_live:
            log.error(
                "Subtree cancellation for %s did not settle (failed=%s, still_live=%s)",
                task_id, sorted(failed), still_live,
            )
            return False
        if not cancelled:
            log.info("Subtree %s was already down when this cascade ran", task_id)
        # GR3-1c: the tree's ONE summary is ALWAYS registered as owed BEFORE the
        # settle — INCLUDING the replay/already-down path (`not cancelled`), the
        # exact branch a crash mid-cascade replays through; skipping the message
        # there replays the incident to silence. Idempotent by the per-intent
        # delivery_id (GR4-2); a chat-less tree records a typed handoff row.
        # A2: sweeps suppress per-task delivery; this is the tree's one message.
        summary_owed = True
        try:
            from supervisor.owner_stop import graceful_summary_suppressed
            from supervisor.terminal_delivery import deliver_cascade_summary

            # Q4=A: a graceful stop whose root COMPLETED (owner-requested
            # finalization) is confirmed by the model's own answer + card
            # state; the cascade receipt would be a duplicate and is
            # consciously suppressed (typed forensic row inside the helper).
            if not graceful_summary_suppressed(q, task_id):
                summary_owed = deliver_cascade_summary(
                    pathlib.Path(q.DRIVE_ROOT), task_id, root_task_row, all_outcomes,
                ) is not False
        except Exception:
            log.warning("Cascade summary delivery failed for %s", task_id, exc_info=True)
            summary_owed = False
        # GR3-1: the root's cascade coordination intent settles HERE and ONLY
        # here — the postcondition is the exclusive cascade settle owner (the
        # atomic scope guard in `settle_intent` refuses every other site), and
        # the summary above was registered as owed first, so a crash in between
        # still replays the message. Fenced (GR3-1d) by the freshly-read row's
        # generation/request_id. GR4-1 (the uniform rule): a summary that could
        # NOT be durably owed leaves the cascade intent OPEN — the watchdog
        # re-runs the cascade next tick and re-attempts the registration.
        try:
            from ouroboros.cancel_intents import SCOPE_CASCADE, active_intent, settle_intent

            root_intent = active_intent(q.DRIVE_ROOT, task_id)
            if root_intent and str(root_intent.get("scope") or "") == SCOPE_CASCADE:
                if summary_owed:
                    settle_intent(
                        q.DRIVE_ROOT, task_id, outcome="cancelled",
                        detail="cascade postcondition: no live subtree remains",
                        expected_generation=root_intent.get("generation"),
                        request_id=str(root_intent.get("request_id") or ""),
                        allow_cascade_scope=True,
                    )
                else:
                    log.warning(
                        "Cascade summary for %s could not be durably owed; leaving "
                        "the cascade intent open for the watchdog", task_id,
                    )
        except Exception:
            log.debug("cascade root-intent settle failed for %s", task_id, exc_info=True)
        return True
    finally:
        # The protected set is dropped only HERE — after the postcondition — so a
        # concurrent cascade's pruning can never evict this cascade's fences while
        # any of its checks still run.
        with q._queue_lock:
            _ACTIVE_CASCADE_FENCES.pop(cascade_token, None)


def drive_cancel_intent_scope(task_id: str, *, deliver: bool = True) -> str:
    """Execute the CURRENT durable cancel scope through its existing owner.

    Ingress may widen a previously-single request to ``cascade`` and Stop-now
    may harden an already-graceful cascade.  Every in-band consumer therefore
    reads the durable row immediately before teardown instead of replaying the
    raw request shape.  No open intent is a typed no-op that touches nothing
    (``already_settled`` for a settled result, else ``not_found``: invariant
    14 gives a stale wake no authority); unreadable authority fails closed.
    """
    q = _queue_module()
    task_id = str(task_id or "").strip()
    if not task_id:
        return CANCEL_NOT_FOUND
    try:
        from ouroboros.cancel_intents import (
            SCOPE_CASCADE,
            active_intent,
        )

        intent = active_intent(q.DRIVE_ROOT, task_id, strict=True, include_close=True)
    except Exception:
        log.error(
            "Cancellation scope authority is unreadable for %s",
            task_id,
            exc_info=True,
        )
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
        log.debug(
            "Hardened owner-stop cleanup failed for %s",
            task_id,
            exc_info=True,
        )
    if str(intent.get("scope") or "") == SCOPE_CASCADE:
        return (
            CANCEL_CANCELLED
            if q.cancel_task_by_id(task_id)
            else CANCEL_FAILED
        )
    return q.cancel_task_custody(task_id, deliver=deliver)


def _record_cascade_scope(q: Any, task_id: str) -> None:
    """Stamp ``scope=cascade`` on the root's EXISTING intent.

    Every cancel ingress records the durable intent (owner batch-4 1=A); this
    records the SHAPE the supervisor is actually running, because a crash
    mid-cascade leaves that intent open and a watchdog replaying it as a SINGLE
    cancel would settle the root while its live descendants kept running and
    spending. Deliberately no minting: an intent this call created would be one
    nobody promised to settle.

    A failure here is LOUD (GR2-1c): the HTTP cascade ingress now mints its
    intent with the cascade scope itself, which makes this call the second
    line of defense — but for other ingresses it can still be the write that
    decides whether a crash replays the cascade or silently drops the
    descendants, so it is a warning plus a typed forensic row, never a debug
    whisper.
    """
    try:
        from ouroboros.cancel_intents import SCOPE_CASCADE, mark_intent_scope

        mark_intent_scope(q.DRIVE_ROOT, task_id, SCOPE_CASCADE)
    except Exception:
        log.warning("cascade scope record failed for %s", task_id, exc_info=True)
        try:
            q.append_jsonl(
                pathlib.Path(q.DRIVE_ROOT) / "logs" / "supervisor.jsonl",
                {"ts": utc_now_iso(), "type": "cascade_scope_record_failed",
                 "task_id": task_id},
            )
        except Exception:
            log.debug("cascade-scope forensic append failed for %s", task_id, exc_info=True)


def cancel_task_custody(
    task_id: str, *, deliver: bool = True, cascade_claim: Optional[Dict[str, Any]] = None,
) -> str:
    """Cancel one task and return a TYPED outcome, never a bare boolean.

    The ONE settle owner for cancellation (phase A): every ingress records a
    durable cancel intent first (``ouroboros.cancel_intents``); this custody
    CLAIMS that intent before teardown and SETTLES it with the terminal outcome.
    The supervisor watchdog only re-feeds open intents back here — it never
    settles on its own.

    CUSTODY model, in strictly ordered phases:

    0. CLAIM FIRST (GR2-2). The durable intent is claimed BEFORE any custody
       mutation. Two custody attempts racing the same task used to interleave —
       the loser entered the capture-miss lane before the winner claimed, saw
       no live claim, and double-settled (two ``cancelled`` writes, two
       ``task_done`` events). A refused claim is ``failed`` with ZERO
       mutation; no intent at all is a typed no-op with ZERO mutation (A2,
       invariant 14) unless ``cascade_claim`` — the root's open cascade intent
       a subtree sweep runs under — authorizes this descendant.
    1. UNDER THE QUEUE LOCK — capture. A pending task leaves q.PENDING; a running
       task keeps its authoritative q.RUNNING row and its worker slot is marked
       ``reaping`` so no other actor can dispatch, reap, or respawn it.
       A task that already reached its OWN settled result is not captured at
       all: natural completion wins, keeps its result AND its own event.
    2. OUTSIDE THE LOCK — kill and JOIN the worker. Process teardown must never
       hold the global queue lock (it blocks every admission and dispatch for
       the duration), and the death must be CONFIRMED, not assumed.
    3. Only after confirmed death AND a successful durable write does the task
       become publicly cancelled: terminal result, `task_done`, worker respawn,
       drive cleanup, snapshot. If either step fails, custody is RESTORED (the
       task goes back where it came from), the intent claim is released for the
       watchdog to retry, and the outcome is ``failed`` — the caller must not
       report a cancellation that did not happen.

    A workspace task's cancelled result carries ``artifact_attribution:
    "shared_unproven"``: the shared tree is captured outside the normal
    patch-capture seam, so its diff does not prove which actor authored it.

    ``deliver=False`` suppresses the per-task salvage chat delivery (cascade
    sweeps deliver ONE root message with a children digest instead); under a
    ``cascade_claim`` a child whose own intent write failed is still stopped.
    """
    q = _queue_module()
    from supervisor import workers
    from supervisor.ended_work_helpers import closes_only_parked_row, yield_to_dispatch

    task_id = str(task_id or "").strip()
    if not task_id:
        return CANCEL_NOT_FOUND

    from supervisor.expired_park_close import conditional, drive

    # A parked Close never enters the retry, process, inline-turn or missing-row lanes.
    if conditional(_active_intent(q, task_id, include_close=True)):
        exact = _claim_intent(q, task_id)
        if exact.get("claim_refused") or not exact:
            return CANCEL_FAILED
        if conditional(exact):
            return drive(q, task_id, exact)
        _release_intent_claim(q, task_id, error="An ordinary Stop joined Close", intent=exact)
        return CANCEL_FAILED

    from supervisor.task_ownership import observe_cancel_retry
    retry = observe_cancel_retry(q, task_id)
    if retry is None:
        return CANCEL_FAILED
    reads, retry_target, settled_retry_status = retry
    if settled_retry_status:
        return _settle_retry_lineage_completion(
            q, task_id, retry_target, settled_retry_status,
        )
    if retry_target != task_id:
        return _cancel_live_retry_successor(
            q, task_id, retry_target, deliver=deliver,
        )
    # The capture judges the row prepared outside the lock (A3): a full parse
    # under the queue lock makes every admission wait on SQLite, and a result
    # landing meanwhile is re-read after the kill (completion wins) or on miss.
    prepared = reads.prepared(task_id)
    settled = settled_status_of(prepared)
    from supervisor.cancel_publication import runner_takes_stop  # a witnessed Presence author's Stop is its runner's
    runner_owned = not settled and runner_takes_stop(q, task_id, prepared)

    # Read the durable intent BEFORE claiming it. The pre-claim row is what the
    # reaping-takeover gate below judges: a slot already marked ``reaping`` is
    # normally owned (reaper or a live custody) and must not be taken — but a
    # custody attempt that DIED mid-teardown leaves that marker behind forever
    # (assignment, the health check and the crash detector all skip a reaping
    # slot), so the watchdog would re-feed the intent into a permanent
    # CANCEL_FAILED loop. An ABANDONED claim is the proof the previous owner is
    # gone, and the only condition under which its slot is taken over.
    intent_before = _active_intent(q, task_id)

    # ---- phase 0: claim the intent BEFORE any mutation (GR2-2) -------------
    # Exclusivity comes from the claim, not from capture order: whichever
    # custody claims first owns the settle; the loser exits with ``failed``
    # having touched nothing, so it can never re-insert a captured row or
    # double-settle through the miss lane.
    intent = _claim_intent(q, task_id)
    if intent.get("claim_refused"):
        return CANCEL_FAILED
    if conditional(intent):
        return drive(q, task_id, intent)
    if not intent and not cascade_claim:
        # No durable request, no authority: typed from the stored result, nothing touched.
        return CANCEL_ALREADY_SETTLED if settled else CANCEL_NOT_FOUND
    generation = intent.get("generation")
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
    captured_awaiting = None  # a conversation-lane turn no carrier holds yet: no process, held like PENDING
    captured_worker = None
    captured_meta = None
    captured_running = None
    from supervisor.worker_health import detached_held_row

    with q._queue_lock:
        detached = detached_held_row(q.RUNNING, task_id)
        if settled:
            # Natural completion (or an earlier cancel) already decided this task.
            # A QUEUED row for a task with a terminal result is a ghost and is
            # dropped. A live WORKER is a different fact (GR6-1: the pipeline
            # persists the terminal result BEFORE post-task cognition ends), so
            # a settled RESULT does not mean a dead PROCESS — a busy worker is
            # captured below exactly like the unsettled path and driven through
            # kill/join. Completion wins on the write (the monotonic guard
            # keeps the stored terminal result) and the intent settles
            # ``already_settled`` only after the confirmed death.
            for index, item in enumerate(list(q.PENDING)):
                if str(item.get("id")) == task_id:
                    q.PENDING.pop(index)
                    break
        else:
            for index, item in enumerate(list(q.PENDING)):
                if str(item.get("id")) == task_id:
                    captured_pending = q.PENDING.pop(index)
                    break
            if captured_pending is None:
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
                    reaper_owned = isinstance(getattr(worker, "detached_row", None), dict)  # a timeout's: none to take
                    if captured_was_reaping and (reaper_owned or not took_over_abandoned_claim):
                        # Its existing owner alone kills, publishes and respawns. This pass
                        # reports unsettled and releases its claim so the watchdog can retry.
                        break
                    captured_worker = worker
                    # ONE ownership state, shared with the reaper: the slot is
                    # marked `reaping` (assign_tasks, ensure_workers_healthy and
                    # the crash detector all skip it), and the task REMAINS in
                    # RUNNING — authoritatively visible, lineage intact — until
                    # its death is confirmed and its terminal result persisted.
                    # Popping the row here would blind task_subtree_is_live for
                    # the whole off-lock kill window, letting a concurrent
                    # cascade report a settled tree over a still-live process.
                    captured_running = q.RUNNING.get(task_id)
                    captured_meta = dict(captured_running or {})
                    captured_worker.reaping = True
                    break

    if captured_worker is not None and not cascade_claim and closes_only_parked_row(intent):
        # A dispatch that got there first keeps its process; a Stop or cascade that joined the closure is carried out.
        intent = yield_to_dispatch(q, task_id, intent, captured_worker, captured_was_reaping)
        if isinstance(intent, str):
            return intent
    if captured_pending is None and captured_worker is None:
        from ouroboros.review_operation import task_has_live_review_operation

        if task_has_live_review_operation(q.DRIVE_ROOT, task_id):
            # The operation reads this durable Stop. Keep it open until paid
            # workers release custody; a terminal author is not proof of that.
            _release_intent_claim(q, task_id, error="review operation still owns paid work", intent=intent)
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
                                            runner_owned=runner_owned, detached=detached)
        if in_process is not None:
            return in_process
    if settled and captured_worker is None and not captured_was_reaping:
        # A slot stranded at ``reaping`` by a custody attempt that crashed is
        # recovered HERE too: the task settled on its own afterwards, so nothing
        # else will ever revisit that worker.
        _recover_stranded_reaping_slot(q, task_id, intent_before)
        # GR5-3: the task is dead but its delegated runs may not be — the fast
        # already-settled path audits custody exactly like the kill path and
        # threads the disclosure into the miss-lane delivery.
        unreconciled = _reconcile_delegated_runs_on_kill(q, task_id)
        # D1b: this lane performs no terminal write of its own, so a stale
        # non-empty stored disclosure would survive the kill forever. The
        # guarded refresh clears it only when the settled row already carries a
        # non-empty list AND the fresh audit differs — an ordinary fast-lane
        # kill (nothing stored, or already current) performs no extra write,
        # and a task with no stored row can never be minted here.
        try:
            from ouroboros.delegate_terminal import refresh_terminal_reconciliation

            refresh_terminal_reconciliation(
                pathlib.Path(q.DRIVE_ROOT), task_id, trigger="kill_path_clear",
            )
        except Exception:
            log.debug("Kill-path custody-disclosure refresh failed for %s",
                      task_id, exc_info=True)
        owed_ok = True
        if intent and deliver:
            # GR2-4 (fast already-settled re-entry): the settled answer is
            # delivered idempotently BEFORE the fenced settle removes the
            # intent — a crash between the two replays through the watchdog
            # and the durable-outbox dedupe suppresses any double. GR4-1: an
            # unowed answer reopens the intent instead of being settled over.
            owed_ok = _deliver_on_miss(
                q, task_id,
                _load_result_row(q, task_id), settled,
                unreconciled_runs=unreconciled,
            )
        _settle_or_reopen_intent(q, task_id, owed_ok=owed_ok, intent=intent,
                                 outcome=SETTLED_ALREADY, detail=settled, detached=detached)
        return CANCEL_ALREADY_SETTLED
    if captured_was_reaping and captured_worker is None:
        # The reaping-refusal branch above: nothing was mutated; give the claim
        # back so the real owner or the watchdog can finish.
        if intent:
            _release_intent_claim(
                q, task_id, error="slot owned by reaper or live custody",
                expected_generation=generation, request_id=request_id,
            )
        return CANCEL_FAILED
    try:
        if captured_pending is not None:
            return _finish_captured_pending(task_id, captured_pending, intent=intent, awaiting=captured_awaiting,
                                            may_close=not cascade_claim)
        if captured_worker is not None:
            # ``settled_status`` (GR6-1b): a settled RESULT with a live WORKER
            # goes through the SAME kill/join path — the stored terminal truth
            # is preserved and the intent settles only after confirmed death.
            return _finish_captured_running(
                task_id, captured_worker, captured_meta or {},
                intent=intent, deliver=deliver, settled_status=settled,
                captured_running=captured_running,
            )
        return _finalize_cancel_intent_on_miss(q, task_id, intent=intent, detached=detached)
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
            expected_generation=generation, request_id=request_id,
        )
        return CANCEL_FAILED


# Forensic settle outcome for "the task had already settled on its own".
SETTLED_ALREADY = "already_settled"


def _worker_possibly_alive(worker: Any) -> bool:
    """Whether a captured slot's process (a gated worker's unsettled Job included) may still run — fail-CLOSED.

    Used only by the settled-capture gate (GR6-1b): a probe that raises must answer "possibly alive" so custody
    proceeds through the kill path and CONFIRMS the death, never assumes it.
    """
    try:
        from supervisor.worker_pool_lifecycle import worker_exited
        return not worker_exited(worker.proc)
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

    The ONLY takeover signal. A slot marked by the REAPER carries no claim, and a
    live custody's claim is fresh — neither is taken. An abandoned CLAIM (dead
    process or aged past ``CLAIM_STALE_SEC``) names a custody attempt that will
    never come back, and leaving its marker in place skips that worker slot for
    the rest of the process's life while the watchdog re-feeds the same intent
    into a permanent ``failed``.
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
    from supervisor import worker_pool_lifecycle, workers

    target = None
    with q._queue_lock:
        for worker in list(workers.WORKERS.values()):
            if worker.busy_task_id == task_id and getattr(worker, "reaping", False):
                target = worker
                break
        if target is None or isinstance(getattr(target, "detached_row", None), dict):  # a timeout's slot: its reaper's
            return False
        try:
            alive = not worker_pool_lifecycle.worker_exited(target.proc)
        except Exception:
            alive = False
        if alive:
            # The process (or a gated worker's unsettled Job) outlived its custody: releasing the marker alone would
            # hand it back to assignment, so leave the slot owned and let the next custody attempt kill it.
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


def _claim_intent(q: Any, task_id: str) -> Dict[str, Any]:
    """Claim the durable intent for this custody attempt.

    Called BEFORE any custody mutation (GR2-2 claim-first): a refused claim
    (another LIVE custody owns the teardown) comes back with
    ``claim_refused: True`` and the caller exits ``failed`` having touched
    nothing — the interleaving where a capture-miss loser settled in parallel
    with the capture winner is structurally impossible once the claim is the
    first move.

    The two remaining shapes are deliberately DISTINCT (AR2-2):

    - ``{}`` means NO ACTIVE INTENT exists, and custody stops there (A2,
      invariant 14): nothing to claim, settle or replay, so the caller answers
      typed from the stored result and mutates nothing (a cascade claim aside).
    - A claim attempt that RAISED cannot tell whether a live owner exists, so
      it is treated as refused: proceeding would settle without the exclusivity
      the fence exists to prove.
    """
    try:
        from ouroboros.cancel_intents import claim_intent

        return claim_intent(q.DRIVE_ROOT, task_id, owner="cancel_task_custody") or {}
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
) -> None:
    """Settle (remove) the durable intent with its terminal outcome (fail-soft).

    ``intent`` is the row this custody CLAIMED: its generation fences the write,
    so a custody attempt that was taken over cannot delete an intent the new
    owner is still working.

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
    try:
        from ouroboros.cancel_intents import settle_intent

        settle_intent(
            q.DRIVE_ROOT, task_id, outcome=outcome, detail=detail,
            expected_generation=(intent or {}).get("generation"),
            request_id=str((intent or {}).get("request_id") or ""),
        )
    except Exception:
        log.debug("cancel-intent settle failed for %s", task_id, exc_info=True)


def _release_intent_claim(
    q: Any, task_id: str, *, error: str,
    expected_generation: Optional[int] = None, request_id: str = "",
    intent: Optional[Dict[str, Any]] = None,
) -> None:
    """Return a claimed intent to ``requested`` so the watchdog retries (fail-soft)."""
    if intent is not None:
        expected_generation = intent.get("generation")
        request_id = str(intent.get("request_id") or "")
    try:
        from ouroboros.cancel_intents import release_claim

        release_claim(
            q.DRIVE_ROOT, task_id, error=error,
            expected_generation=expected_generation, request_id=request_id,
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
                             awaiting: Any = None, may_close: bool = True, exact_park: Any = None) -> str:
    """A queued task (or a lane turn ``awaiting`` its carrier) has no process: persist first, publish second. Under a
    cascade (``may_close`` False) a closure intent it joined is an ordinary cancel of the row."""
    q = _queue_module()
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, write_task_result
    from supervisor.ended_work_helpers import prepare_closure, stop_closed_runs

    cost_fields = _reconstructed_cost_fields(q, task_id, task)
    closure = prepare_closure(q, task_id, task, intent, awaiting, cost_fields, exact=exact_park) if may_close else None
    if isinstance(closure, str):
        return closure
    closing = closure or {}
    try:
        existing = load_task_result(q.DRIVE_ROOT, task_id) or {}
        stored = write_task_result(
            q.DRIVE_ROOT, task_id, STATUS_CANCELLED, _last_word=closing.get("last_word"), _cancel_observed=True,
            _publication=closing.get("commit_guard"), **{**closing.get("lineage", {}), **_cancel_result_fields(
                task, existing=existing, result=closing.get("result") or "Task cancelled by user/agent request.",
                **closing.get("cancel_fields", {}), **cost_fields, **_intent_outcome_fields(intent or {}),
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
        _settle_intent(q, task_id, outcome=SETTLED_ALREADY, detail=str((stored or {}).get("status") or ""), intent=intent)
        return CANCEL_ALREADY_SETTLED
    if closing:  # the closure won its write; its helper's delegated runs stop only now, before the intent settles
        stop_closed_runs(q, task_id)
    if not announce(CANCEL_CANCELLED):  # the written verdict stands; the replay delivers, then settles and publishes
        return CANCEL_FAILED
    _settle_intent(q, task_id, outcome="cancelled", detail=closing.get("detail") or "cancelled while pending", intent=intent)
    q._emit_cancel_task_done(task, task_id, cost_fields=cost_fields, parked=True)
    q.persist_queue_snapshot(reason="cancel_pending")
    return CANCEL_CANCELLED


def _finish_captured_running(
    task_id: str, worker: Any, meta: Dict[str, Any], *,
    intent: Optional[Dict[str, Any]] = None, deliver: bool = True,
    settled_status: str = "", captured_running: Optional[Dict[str, Any]] = None,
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
    from supervisor.worker_pool_lifecycle import join_worker, kill_worker_tree, stop_worker_job, worker_exited
    from ouroboros.task_results import STATUS_CANCELLED, load_task_result, write_task_result

    task = meta.get("task") if isinstance(meta.get("task"), dict) else {}

    # ---- phase 2: kill and join OUTSIDE the lock ---------------------------
    # EVERY exit from this phase restores custody: an exception from the platform
    # kill, the service-pid lookup or a join would otherwise strand a possibly-live
    # worker outside RUNNING, where `task_subtree_is_live` cannot see it and the
    # cascade would report a settled tree.
    try:
        if not worker_exited(worker.proc):
            if worker.proc.pid:
                stop_worker_job(worker.proc) or kill_worker_tree(worker.proc.pid, keep_services=True)
            else:
                worker.proc.terminate()
        join_worker(worker.proc, 5)
        if worker.proc.pid and not worker_exited(worker.proc):
            stop_worker_job(worker.proc) or kill_worker_tree(worker.proc.pid, keep_services=True)
            join_worker(worker.proc, 2)
    except Exception:
        log.error("Worker teardown for %s raised; cancellation refused", task_id, exc_info=True)
        _restore_custody(task_id, worker=worker)
        _release_intent_claim(q, task_id, error="worker teardown raised", intent=intent)
        return CANCEL_FAILED
    if not worker_exited(worker.proc):
        # A stubborn process is NOT a cancelled task: restoring custody keeps the
        # tree honest (still live, still owned by this worker) so the caller can
        # report a refusal instead of an imaginary success.
        log.error("Worker for %s survived kill escalation; cancellation refused", task_id)
        _restore_custody(task_id, worker=worker)
        _release_intent_claim(q, task_id, error="worker survived kill escalation", intent=intent)
        return CANCEL_FAILED

    _reconcile_dead_review_owner(q.DRIVE_ROOT, int(getattr(worker.proc, "pid", 0) or 0))
    with q._queue_lock:
        from supervisor.worker_health import retire_confirmed_worker_consumers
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
    salvage_note, salvage_text, salvage_path = _salvage_cancelled_output(q, task, task_id)
    # A4: capture the REAL workspace tree BEFORE the settled write — the patch
    # artifacts come from git facts (commits/dirtiness), never a blanket
    # "missing" stamp (owner batch-1 9=A). WORKSPACE tasks only: for a plain
    # task there is no tree to capture, and ``finalize_task_artifacts`` on a
    # task without a durable result would default-stamp a fabricated
    # ``completed`` status. A capture that fails persists ``failed`` with its
    # error; ``_cancel_result_fields`` below preserves any terminal artifact
    # status this call recorded.
    # A4/F5 — the honesty fence on the capture. ``finalize_task_artifacts``
    # DEFAULTS a task with no durable result to ``completed``: a task killed
    # inside the spawn→RUNNING-write window has no stored result yet, so the
    # capture used to write a FABRICATED completion, which the monotonic guard
    # then defended against the real ``cancelled`` write — and the invented
    # ``completed`` was published AND delivered to the owner. So the capture runs
    # only when a durable row already exists to carry its own honest status; a
    # task that never got one has nothing captured and says so (``missing``,
    # "cancelled before workspace patch finalization"), instead of claiming a
    # completion that never happened.
    captured = "never_started"
    try:
        from ouroboros.headless import (
            _workspace_root_from_task, finalize_task_artifacts, task_is_readonly_subagent,
        )

        if _workspace_root_from_task(task) is not None and not task_is_readonly_subagent(task):
            if load_task_result(q.DRIVE_ROOT, task_id):
                captured = "attempted"
                finalize_task_artifacts(pathlib.Path(q.DRIVE_ROOT), task)
            else:
                # A4 (§8: провал capture = failed, не missing). The capture was
                # OWED — a RUNNING workspace task was killed — but cannot run,
                # because with no durable row ``finalize_task_artifacts`` would
                # fabricate a ``completed`` status (the F5 class). That is a
                # capture FAILURE, not an honest "nothing was ever due".
                captured = "owed_no_result"
    except Exception:
        log.debug("Cancel-path artifact capture failed for %s", task_id, exc_info=True)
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
        owed_ok = _register_owed_terminal_delivery(
            q, task, task_id, stored, deliver=deliver,
            salvage_text=salvage_text, salvage_path=salvage_path,
            unreconciled_runs=unreconciled,
        )
    if not owed_ok and intent and intent.get("request_id"):
        _release_intent_claim(
            q, task_id, error="owed terminal-delivery registration failed",
            intent=intent,
        )
    elif stored_status == STATUS_CANCELLED:
        _settle_intent(q, task_id, outcome="cancelled", detail="worker terminated",
                       intent=intent)
    else:
        # Completion wins (owner 4=A): the worker persisted its own terminal
        # result and the monotonic guard refused ours. Stamping a forensic
        # ``cancelled`` outcome over a task that COMPLETED would put the lie back
        # into the ledger the redesign exists to clean.
        _settle_intent(q, task_id, outcome=SETTLED_ALREADY, detail=stored_status,
                       intent=intent)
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
    cascade_claim: Optional[Dict[str, Any]] = None, *, observed_descendants: set[str] | None = None,
) -> Tuple[bool, Dict[str, str]]:
    """One snapshot pass over the live subtree of ``task_id``: fence what it sees,
    then cancel it under the root's ``cascade_claim``. Wrap up can collect every
    observed descendant for liveness before filtering stop targets. Returns
    ``(cancelled_anything, {task_id: typed_outcome})``."""
    with q._queue_lock:
        if observed_descendants is not None:  # Wrap up fences and witnesses ancestry before a reaper can unlink it.
            CANCELLED_ROOT_FENCES[task_id] = utc_now_iso()
        live, ending = _live_tasks_locked(q)
        descendants: List[Tuple[int, str]] = []
        for live_id, task in live.items():
            if live_id == task_id:
                continue
            root_id = str(task.get("root_task_id") or "")
            current = task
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
                current = live.get(parent_id)
            if reaches_target:
                if observed_descendants is not None:
                    observed_descendants.add(live_id)
                try:
                    distance = max(distance, int(task.get("depth") or 0))
                except (TypeError, ValueError):
                    pass
                descendants.append((distance, live_id))
        captured = [
            item[1] for item in sorted(descendants, reverse=True)
            if item[1] not in already
        ]
        if task_id not in already:
            captured.append(task_id)
        # Fence EVERY id captured in this snapshot before the lock is released:
        # once custody removes them from PENDING/RUNNING, a
        # still-draining schedule event names a parent that no longer exists in the
        # live maps, so the ancestry walk could not reconstruct the chain. Naming
        # the whole captured subtree makes the refusal a direct parent match.
        for fenced_id in captured:
            CANCELLED_ROOT_FENCES[fenced_id] = utc_now_iso()
        if cascade_token:
            # Everything this sweep fenced joins the cascade's protected set for as
            # long as the cascade runs — not just for this one prune call.
            _ACTIVE_CASCADE_FENCES.setdefault(cascade_token, set()).update(captured)
        _prune_cancellation_fences(protected={task_id, *captured})
        # An ending-only descendant stays a fenced link: its reaper alone ends it, never an intent or second stop.
        cancel_order = [tid for tid in captured if tid == task_id or tid not in ending]
    if not cancel_order:
        return False, {}
    _append_cascade_snapshot_log(q, task_id, cancel_order, already)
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
        # Children first (cancel_order is depth-sorted), each with its own typed
        # result — the parent's success can never mask a child's refusal.
        # deliver=False: the cascade delivers ONE root summary, not N messages.
        outcomes[live_id] = q.cancel_task_custody(live_id, deliver=False, cascade_claim=cascade_claim)
        cancelled = outcomes[live_id] == q.CANCEL_CANCELLED or cancelled
    return cancelled, outcomes


def _append_cascade_snapshot_log(
    q: Any, task_id: str, cancel_order: List[str], already: set[str],
) -> None:
    """Record the captured snapshot — FAIL-SOFT.

    The durable latch and the fences are already committed by the time this runs,
    so letting a telemetry write raise would abort the transaction after the tree
    was fenced and latched: the caller would answer 503 and never schedule the
    teardown, leaving a cancel-requested tree still running. Losing a log line is
    the strictly smaller loss.
    """
    try:
        q.append_jsonl(
            pathlib.Path(q.DRIVE_ROOT) / "logs" / "supervisor.jsonl",
            {
                "ts": utc_now_iso(),
                "type": "task_cancel_subtree_snapshot",
                "root_task_id": task_id,
                "descendant_task_ids": [tid for tid in cancel_order if tid != task_id],
                "descendant_count": len([tid for tid in cancel_order if tid != task_id]),
                "resweep": bool(already),
            },
        )
    except Exception:
        log.warning("Failed to log the cascade snapshot for %s", task_id, exc_info=True)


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
    transition_acceptance_fence,
)
