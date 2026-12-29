"""How the author leaves a review, and how its late answers reach the work or its room.

On Pause (owner decision 2026-10-08), the author stops: no commit, apply or publication.
An unsent seat latches a refusal under its first launch lock, even if Resume comes first.
An armed reviewer finishes. Its process stays warm until publication and closure
(ReviewOperation.maybe_close); Resume need not wait to rejoin.

late_result_pending means an outcome is still owed. detached_actor writes pending_dispatch for a seat
left before its first launch, which after a wait-only exit may still send, and in_flight for any
other, even one whose earlier start is only being checked. Elsewhere pending_dispatch may follow
a send (a released wait in review_custody), so the state alone never proves a seat unsent. A
pending row is no verdict, and absence proves no settlement.

Mail, a selected outcome, a wake time or a departed author ends only the wait. Even unsent
reviewers continue over the frozen subject. A reissue collects existing answers for free
but can send an outstanding start or pay for a Light reading (see reference_terms).
watch_left_review keeps a saved listener and one notice for a present author. Unattended
collection settles late reviews after their task ends.
"""

from __future__ import annotations

import contextvars
import copy
import hashlib
import json
import logging
import pathlib
import threading
import time
import uuid
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple

from ouroboros.config import IDLE_LEASE_MAX_SEC
from ouroboros.owner_pause import episode_armed
from ouroboros.review_operation import _CLOSED_DETACHED, _LIVE, _LOCK, START_UNBOUND, ReviewOperation

log = logging.getLogger(__name__)

# How often the author's drain re-reads its own owner fence while its review
# operation runs: a poll interval of the existing wait, not a bound.
DETACH_POLL_SEC = 1.0
# The author's drain mark is an attention lease, never a panel window: its seats keep their own
# windows (or none), and the supervisor bounds the lease by the task (``IDLE_LEASE_MAX_SEC``).
ADDRESSED_EVENT = "addressed_event"
HELPER_EVENT = "helper_result"
REVIEW_EVENT = "review_result"
TIME_EVENT = "wake_at"
PROGRESS_EVENT = "review_in_progress"
# The author never waits at all (a Presence completion: its speech is never held): its drain leaves at once,
# no mailbox notice follows, and the wave settles as an unwaited one (``owe_unwaited_review``).
DEPARTED_EVENT = "author_departed"
# A lost seat's cause, written only by the settlement that runs after its author's task ended.
AUTHOR_ENDED_CAUSE = "no retained outcome when its author's task ended"
# This process's identity: a left-review wait restored from a checkpoint names another
# process, whose live custody and settlement notice died with it.
PROCESS_TOKEN = uuid.uuid4().hex
# The interactive author whose change-review drain hears its addressed mail, bound
# BY VALUE at the panel's dispatch: drains and workers never read the live context.
_RECEPTIVE: contextvars.ContextVar = contextvars.ContextVar("ouroboros_receptive_review_author", default=None)


def receptive_binding(ctx: Any, wake_on: Any = None, *, state: Any = None, report_running: bool = False) -> Optional[Dict[str, Any]]:
    """An author with a continuation owner hears mail while it waits; a script or a
    caller without that owner keeps its synchronous wait (``None``)."""
    if state is not None and (binding := _RECEPTIVE.get()) and binding.get("task_id") == getattr(ctx, "task_id", None):
        # A skill's collector inherits its launch fence and mail cursor, not the outer tool's early progress return.
        inherited = {**binding, **copy.deepcopy(state)}
        if not report_running:
            inherited.pop("report_running_after", None)
        return inherited
    if not (report_running or callable(getattr(ctx, "owner_wait_callback", None)) or callable(getattr(ctx, "review_wait_callback", None))):
        return None
    drive_root, task_id = getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or "")
    if not drive_root or not task_id:
        return None
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.owner_mailbox import OwnerMailboxPeek
    from ouroboros.owner_pause import _member_coordinates, awaits_tree_selection, fence_closed, read_fence
    from ouroboros.review_waiting import select_helpers
    from ouroboros.store import StoreBusy, StoreError, acquisition_budget, admission_acquisition

    source = _member_coordinates(ctx)
    try:
        try:
            with admission_acquisition():
                fence = read_fence(*source[:2])
        except StoreBusy as exc:
            if exc.reason != "contention" or getattr(exc, "rollback_confirmed", None) is False:
                raise
            # Still binding: no worker or wait has used this generation. Never refresh it later.
            with acquisition_budget(ACQUISITION_SLICE_SEC):
                fence = read_fence(*source[:2])
        held = ((fence_closed(fence) and source[2] not in (fence.get("selected_members") or {}))
                or awaits_tree_selection(fence, source[2], source[1]))
        generation = int(fence.get("generation") or 0)
    except (OSError, StoreError, TypeError, ValueError):
        log.debug("Review launch generation unreadable; keep the observer, not a launch grant", exc_info=True)
        generation, held = None, False
    return {**({"report_running_after": time.monotonic() + DETACH_POLL_SEC} if report_running else {}),
            "drive_root": pathlib.Path(drive_root), "task_id": task_id, "attempt": getattr(ctx, "task_attempt", None) or 1,
            "task_attempt": getattr(ctx, "task_attempt", None) or 1, "repo_dir": getattr(ctx, "repo_dir", None),
            "task_metadata": copy.deepcopy(getattr(ctx, "task_metadata", None) or {}),
            "_loop_mailbox_seen_ids": frozenset(getattr(ctx, "_loop_mailbox_seen_ids", None) or ()),
            "_sleep_interaction_seen": copy.deepcopy(getattr(ctx, "_sleep_interaction_seen", None) or {}),
            "seen": frozenset(getattr(ctx, "_loop_mailbox_seen_ids", None) or ()), "peek": OwnerMailboxPeek(),
            "budget_drive_root": getattr(ctx, "budget_drive_root", None),
            "author_launch_fence": (source, generation, held),
            **(copy.deepcopy(state) if state is not None else select_helpers(ctx, wake_on))}


def rejoin_binding(ctx: Any, record_id: str, binding: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Restore the original selection before draining a repeated paid call."""
    from ouroboros.review_waiting import saved_selection

    binding = _RECEPTIVE.get() if binding is None else binding
    if not binding:
        return binding
    selected = saved_selection(ctx, record_id)
    ctx._review_wait_selection = selected
    return {**binding, **selected}


def recorded_rejoin_binding(ctx: Any, binding: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], str]:
    """For Git reviews, bind the wait only when the open readers belong to their round's frozen checkout.

    The original assignment, which a continuation keeps, proves the reader even if the checkout
    must be restored under its recorded spelling. An unrecognized or unreadable binding keeps a
    synchronous mail wait; preparing another checkout now cannot change what that reader reads (#5017).
    Result and skill reviews have their own delivery, not Git checkout geometry.
    """
    binding = _RECEPTIVE.get() if binding is None else binding
    if binding is None:
        return None, ""
    from ouroboros.review_state_custody import _review_roster_row_is_pending
    from ouroboros.tools.review_change_custody import recorded_commit_assignment
    from ouroboros.tools.review_subject import round_checkout_repo
    from ouroboros.unindexed import SUFFIX

    attempt = getattr(ctx, "_pending_review_attempt", None)
    unavailable = "receptive_wait_unavailable: the recorded reader is {}; this rejoin kept the synchronous wait"
    readers = () if getattr(attempt, "tool_name", "") in {"review_result", "review_skill"} else _left_rows(attempt)
    for surface, _slot, row in readers:
        if not _review_roster_row_is_pending(row):
            continue
        try:
            request, slot = recorded_commit_assignment(ctx, surface, row)
            if not slot.retrieves:  # a packet has no checkout reader
                continue
            if not request.session_root:
                return None, unavailable.format("unknown")
            home = round_checkout_repo(ctx, request.retry_key, request.task_id).parent.resolve()
            reader = pathlib.Path(request.session_root)
            if not reader.is_absolute() or reader.resolve() not in (home / "repo", home / ("repo" + SUFFIX)):
                return None, unavailable.format("outside its frozen checkout")
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
            return None, unavailable.format("unknown")
    record_id = str(getattr(attempt, "review_record_id", "") or getattr(ctx, "_current_review_record_id", ""))
    return rejoin_binding(ctx, record_id, binding), ""


def departed_binding(ctx: Any) -> Optional[Dict[str, Any]]:
    """The author of a wave nobody waits for: the drain detaches at its first slice and keeps the workers."""
    drive_root, task_id = getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or "")
    if not drive_root or not task_id:
        return None
    return {"drive_root": pathlib.Path(drive_root), "task_id": task_id, "departed": True,
            "attempt": getattr(ctx, "task_attempt", None) or 1, "seen": frozenset(), "peek": None}


@contextmanager
def receptive_author(binding: Optional[Dict[str, Any]]):
    """Bind (or, with ``None``, explicitly unbind) the receptive author for one wave."""
    token = _RECEPTIVE.set(binding)
    from ouroboros.swarm_wait_facts import review_started, review_woke
    review_started(binding)
    try:
        yield binding
    except BaseException:
        if binding:
            binding["_swarm_wait_outcome"] = "unwound"
        raise
    finally:
        review_woke(binding, (binding or {}).get("_swarm_wait_outcome", "whole_panel_returned"))
        _RECEPTIVE.reset(token)


def receptive_active() -> bool:
    return bool(_RECEPTIVE.get())


def author_hears_mail() -> bool:
    """An unread addressed message waits for the bound author: the loop's own
    non-destructive peek; delivery and acknowledgement stay with its drain."""
    binding = _RECEPTIVE.get()
    if not binding:
        return False
    try:
        return bool(binding["peek"].pending(binding["drive_root"], binding["task_id"], set(binding["seen"]),
                                            binding["attempt"]))
    except Exception:
        log.debug("receptive mailbox peek failed; the author keeps waiting", exc_info=True)
        return False


@contextmanager
def slot_episode(entry: Any, scope: Any):
    """Bind one physical review attempt's Pause exception for its own worker and
    for the author's drain, which reads whether it launched (``author_detaches``)."""
    from ouroboros.owner_pause import _member_coordinates, launch_lock, review_episode
    from ouroboros.review_operation import bind_review_operation

    root_drive, root_task_id, _ = _member_coordinates(getattr(entry.operation, "continuation_author", None) or scope)
    with bind_review_operation(entry.operation), review_episode(root_task_id, entry.operation) as marker:
        with launch_lock(root_drive, root_task_id):
            # The drain may detach before this worker even binds its marker.
            # Carry that refusal into the one marker, never replace an armed one.
            marker["pause_before_launch"] = entry.pause_before_launch
            marker["author_launch_fence"] = entry.author_launch_fence
            entry.episode = marker
        try:
            yield marker
        finally:
            if marker.get("pause_before_launch"):
                entry.pause_before_launch = True


def drain_slice(remaining: float) -> float:
    """Every drain waits in finite slices, never one unbounded block: each slice re-reads its author's fence and
    its wave's shared detach, which a drain no operation of this author owns observes too (``ReviewWave.collect``)."""
    return min(remaining, DETACH_POLL_SEC)


def _author_coordinates(parent: Any) -> Tuple[str, str, str]:
    """``(root_drive, root_task_id, task_id)`` of the author wait an operation serves."""
    from ouroboros.owner_pause import _member_coordinates

    source = getattr(parent, "tool_context", None)
    if source is None:
        task = parent.task if isinstance(getattr(parent, "task", None), dict) else {}
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        source = SimpleNamespace(task_id=parent.task_id, budget_drive_root=parent.canonical_root,
                                 root_task_id=str(task.get("root_task_id") or metadata.get("root_task_id") or parent.task_id))
    return _member_coordinates(source)


def author_fence_closed(parent: Any) -> bool:
    """A NEW panel under the author's accepted (or unreadable) Pause never starts.

    An early $0 refusal only: no allowance is minted here. Each physical attempt
    earns its own Pause exception at its first admitted handoff
    (``owner_pause.review_episode``).
    """
    from ouroboros.owner_pause import member_fence

    root_drive, root_task_id, task_id = _author_coordinates(parent)
    if not root_drive or not root_task_id:
        return False
    source = getattr(parent, "tool_context", None) or SimpleNamespace(
        task_id=task_id, root_task_id=root_task_id, budget_drive_root=root_drive)
    return bool(member_fence(source))


def operation_author_coordinates(operation: ReviewOperation) -> Tuple[str, str, str]:
    """Pause belongs to the waiting author; an observation has no worker-side model wait."""
    from ouroboros.owner_pause import _member_coordinates

    return (_author_coordinates(operation.wait) if operation.wait is not None
            else _member_coordinates(operation.continuation_author))


def author_paused(operation: ReviewOperation) -> bool:
    """Whether the owner's Pause holds this operation's author now.

    Read directly (never through ``member_fence``, which answers "open" for an
    armed reviewer): the author's root fence is closed and the author is not a
    selected member. Unreadable authority reads as not paused: the author's
    drain keeps waiting, which is the pre-existing behavior.
    """
    from ouroboros.owner_pause import fence_closed, read_fence

    root_drive, root_task_id, task_id = operation_author_coordinates(operation)
    try:
        fence = read_fence(root_drive or str(operation.result_root), root_task_id)
    except Exception:
        log.debug("author pause fence unreadable during the review drain", exc_info=True)
        return False
    return bool(fence_closed(fence) and task_id not in (fence.get("selected_members") or {}))


def author_detaches(operation: Any, pending_entries: Iterable[Any]) -> bool:
    """Detach promptly, retaining workers. Pause refuses every still-unsent slot;
    a wait-only exit (``left_wait_only``) refuses none — it ends only the author's own wait.

    Serialize with the first physical handoff: either that handoff armed the
    same episode first and it finishes, or Pause's refusal wins and survives
    Resume. No worker is reported ended merely because the author left.
    """
    from ouroboros.owner_pause import launch_lock

    if not author_paused(operation):
        departed = bool((_RECEPTIVE.get() or {}).get("departed"))
        from ouroboros.review_waiting import wake_reason

        binding = _RECEPTIVE.get() or {}
        observed = wake_reason(SimpleNamespace(**binding), binding, entries=pending_entries) if binding and not departed else ""
        reason = (DEPARTED_EVENT if departed else HELPER_EVENT if observed.startswith(("task:", "run:"))
                  else TIME_EVENT if observed == "timeout" else REVIEW_EVENT if observed == REVIEW_EVENT
                  else ADDRESSED_EVENT if observed else
                  PROGRESS_EVENT if time.monotonic() >= binding.get("report_running_after", float("inf")) else "")
        if not reason:
            return False
        binding["_swarm_wait_outcome"] = observed or reason
        for entry in pending_entries:
            if entry is not None:  # read by ``detached_actor`` of this drain
                entry.author_left_for = reason
        return True
    root_drive, root_task_id, _ = operation_author_coordinates(operation)
    with launch_lock(root_drive, root_task_id):
        if not author_paused(operation):
            return False
        if _RECEPTIVE.get() is not None:
            _RECEPTIVE.get()["_swarm_wait_outcome"] = "owner_pause"
        for entry in pending_entries:
            hold_review_launch(entry)
        return True


def hold_review_launch(entry: Any) -> None:
    """Under the launch lock, hold the next local handoff, not a recovered run's observation."""
    if entry is None:
        return
    entry.author_left_for = ""  # Pause, whatever an earlier wait left for
    if episode_armed(entry.episode) or entry.event.is_set() or entry.retry_state.get("delegated_run_id"):
        return
    entry.pause_before_launch = True
    if isinstance(entry.episode, dict):
        entry.episode["pause_before_launch"] = True


def left_wait_only(entry: Any) -> bool:
    """The author left only its own wait over this seat, never Pause: an unsent preparation still sends.
    The one definition the drain's PENDING row (``detached_actor``) and the seat's own start checkpoint
    (``review_state_custody``) read."""
    return (not getattr(entry, "pause_before_launch", False) and getattr(entry, "author_left_for", "")
            in {ADDRESSED_EVENT, HELPER_EVENT, REVIEW_EVENT, TIME_EVENT, PROGRESS_EVENT, DEPARTED_EVENT})


def detached_actor(slot: Any, entry: Any, error_actor: Callable[..., Any], *, usage_ctx: Any,
                   request: Any, operation: Any) -> Any:
    """The PENDING row the author takes with it when Pause or a wait-only exit (``left_wait_only``) detaches it.

    The physical operation stays live and settles late into this process's
    custody (``_review_settled_attempts``, keyed by the attempt identity), so the
    same request after Resume, or after a wait-only exit, replays it at $0.
    Never a verdict, never a stop.
    """
    from ouroboros.review_custody import _ACTIVE_LOCK
    from ouroboros.review_operation import stamp_review_controller
    from ouroboros.review_session_usage import pending_custody_facts

    with _ACTIVE_LOCK:
        if entry.event.is_set() and entry.actor is not None:
            try:
                return copy.deepcopy(entry.actor)
            except Exception:
                return entry.actor
        entry.detached = True
        if operation is not None:
            operation.author_detached = True
            if (getattr(operation, "continuation_author", None) is not None
                    and entry.operation is None and entry.detached_custodian is None):
                entry.detached_custodian = operation  # local retirement only; keep the original episode and send scope
    fresh = bool(entry.started_at)  # recovery's local worker is not proof about an earlier handoff
    preparing = entry.pause_before_launch and fresh
    left_for = getattr(entry, "author_left_for", "")
    yielded = left_wait_only(entry)
    armed = episode_armed(entry.episode)
    unsent = yielded and fresh and not armed
    custody = pending_custody_facts(entry.retry_state)
    activity = ("preparing its first launch, which still sends" if unsent else "handling its recorded run"
                if custody.get("delegated_run_id") else "past its local launch boundary" if armed else "being reconciled")
    message = (
        "Nobody waits for this reviewer (the author's speech is never held): it finishes the same check "
        "separately and its outcome settles into the record and a late mark in the author's room. No verdict "
        "yet; nothing was committed or applied."
        if yielded and left_for == DEPARTED_EVENT else
        "The skill review is still running. Its result will be available from the review reference."
        if yielded and left_for == PROGRESS_EVENT else
        ("A selected outcome or wake time was ready while this reviewer was " if left_for in {HELPER_EVENT, REVIEW_EVENT, TIME_EVENT} else
         "An addressed message reached the author while this reviewer was ")
        + activity
        + ": the author left only its own wait; the recorded check remains in review custody. No verdict "
        "yet; nothing was committed or applied. The same unchanged request rejoins this attempt in this process; "
        "nothing is sent again automatically."
        if yielded else
        "The owner paused the author before this reviewer's first launch. Its preparation is still owned "
        "by this operation; no reviewer was sent. That preparation cannot send after Resume and must "
        "finish before its final refusal is known. No verdict yet; nothing was committed or applied."
        if preparing else
        "The owner paused the author while this reviewer's recorded start was being reconciled. The worker "
        "may still observe earlier work, but cannot submit a new launch after this Pause. No verdict yet; "
        "nothing was committed or applied. After Resume the same unchanged request rechecks its custody."
        if not fresh and not armed and not custody.get("delegated_run_id") else
        "The owner paused the author after the launch handoff: the same check stays in "
        "review custody. No verdict yet; nothing was committed or applied. After Resume the "
        "same unchanged request rejoins this attempt in this process; nothing is sent again automatically.")
    actor = error_actor(slot, message, entry.operation_id, "pending_dispatch" if preparing or unsent else "in_flight")
    actor.late_result_pending = True
    actor.awaiting_since = entry.started_at
    usage = dict(getattr(actor, "usage", None) or {})
    usage.update({"author_left_for": left_for} if yielded else {"owner_pause_detached": True})
    if preparing:
        usage["owner_pause_preparing"] = True
    usage.update(custody)  # its exact ids and its start's recorded gap
    actor.usage = usage
    stamp_review_controller(actor, entry)
    if usage_ctx is not None:
        detached = getattr(usage_ctx, "_review_detached_operations", None)
        if not isinstance(detached, list):
            detached = []
            setattr(usage_ctx, "_review_detached_operations", detached)
        detached.append({"owner_id": getattr(operation, "owner_id", ""),
                         "surface": str(getattr(request, "surface", "") or ""),
                         "retry_key": str(getattr(request, "retry_key", "") or ""),
                         "slot_id": str(getattr(slot, "slot_id", "") or ""),
                         "operation_id": entry.operation_id, "attempt_key": entry.key,
                         "reason": left_for if yielded else "owner_pause"})
    return actor


def review_operation_state(owner_id: str) -> str:
    """``running`` while this process owns the operation live, ``closed`` once it
    closed here after its workers settled and published, else ``unknown``.

    A process-local fact for the resumed author's notice; absence is never read
    as settlement (the operation may have lived in a process that is gone).
    """
    owner_id = str(owner_id or "")
    with _LOCK:
        operation = _LIVE.get(owner_id)
        if operation is not None and not operation.closed:
            return "running"
        return "closed" if owner_id in _CLOSED_DETACHED else "unknown"


def live_detached_operations(task_id: str) -> List[Dict[str, Any]]:
    """The open review operations of ``task_id`` its paused author detached from.

    Their launched reviewers keep running in THIS process, which stays until each
    operation closes (after its settlement publication), never released on the
    settle event alone (``local_reviews_settled``). Facts only: owner id, surface,
    paid identity.
    """
    task_id = str(task_id or "")
    with _LOCK:
        operations = [op for op in _LIVE.values()
                      if op.task_id == task_id and not op.closed and op.author_detached]
    return [{"owner_id": op.owner_id, "surface": op.surface, "retry_key": op.retry_key,
             "controller": dict(op.identity)} for op in operations]


@contextmanager
def author_drain(parent: Any, operation: Any):
    """The author's synchronous drain of ``operation``: its own call holds the slot
    waiting on this panel (``model_sleep.declare_in_slot_wait``), so while it lasts
    the reply it prepares is the panel's work (``panel_activity``, DESIGN §9 typing)."""
    ctx = getattr(parent, "tool_context", None) if operation is not None else None
    if ctx is None:
        yield
        return
    from ouroboros import model_sleep

    key = f"review:{operation.owner_id}:{uuid.uuid4().hex}"
    model_sleep.declare_in_slot_wait(ctx, key, time.time() + IDLE_LEASE_MAX_SEC)
    # A collector can outlive both the calling tool and its task. Keep only the lease's return address.
    address = SimpleNamespace(event_queue=getattr(ctx, "event_queue", None), task_id=getattr(ctx, "task_id", ""),
                              task_attempt=getattr(ctx, "task_attempt", None), current_chat_id=getattr(ctx, "current_chat_id", None),
                              _in_slot_waits=getattr(ctx, "_in_slot_waits", None))
    del ctx
    try:
        yield
    finally:
        model_sleep.end_in_slot_wait(address, key)


def local_panel_seats(task_id: str) -> Tuple[set, set]:
    """This process's open panels of ``task_id``: ``(live seats, seats waiting for model
    access)``, each ``(owner_id, slot_id)`` as their wait rows name it. A settled seat is
    not live, whatever its panel's roster says."""
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK, worker_custodian

    with _LOCK:
        operations = {id(op): op for op in _LIVE.values() if op.task_id == str(task_id) and not op.closed}
    with _ACTIVE_LOCK:
        live = {(operations[key].owner_id, str(getattr(entry.assignment[1], "slot_id", "") or ""))
                for entry in _ACTIVE.values() if (key := id(worker_custodian(entry))) in operations
                and entry.assignment and not entry.event.is_set()}
    waiting = {(op.owner_id, slot) for op in operations.values() if op.wait is not None for slot in op.wait.waiting_slots()}
    return live, waiting


def panel_activity(live: Iterable[tuple], waiting: Iterable[tuple], *, owner_id: str = "") -> Optional[bool]:
    """Whether review work prepares the author's answer now: a live seat (of ``owner_id``'s
    panel, else of any) that is not waiting for model access. A drained panel with no live seat
    of its own is unknown, never work: the moments between its seats and a seat whose facts
    are missing or unattributed look the same."""
    seats = {seat for seat in live if not owner_id or seat[0] == owner_id}
    return bool(seats - set(waiting)) if seats else None if owner_id else False


def notify_when_settled(rows: List[Dict[str, Any]], notify: Callable[[int], None], *,
                        settled_keys: Iterable[str] = ()) -> bool:
    """Run ``notify(unknown)`` once EVERY seat these rows name has settled: the wave's own
    recorded roster its author left, never a single-slot request's quorum. A seat already
    outside live custody counts as settled only when this process retained its settled
    outcome (``settled_keys``); otherwise it stays unknown.
    Process-local: a lost process loses this notice, never the paid outcome."""
    from ouroboros.review_custody import _ACTIVE, _ACTIVE_LOCK

    keys = [str(row.get("attempt_key") or "") for row in rows if row.get("attempt_key")]
    if not keys:
        return False
    settled = set(settled_keys)
    with _ACTIVE_LOCK:
        entries = [(key, _ACTIVE.get(key)) for key in dict.fromkeys(keys)]
    unknown = sum(entry is None and key not in settled for key, entry in entries)

    def run() -> None:
        for _key, entry in entries:
            if entry is not None:
                entry.event.wait()
        try:
            notify(unknown)
        except Exception:
            log.warning("settlement notice for a left review failed", exc_info=True)

    threading.Thread(target=run, name="review-left-settlement", daemon=True).start()
    return True


def _skill_read_instruction(args: dict) -> str:
    if not args:
        return "The review ledger keeps its outcome."
    return ("The author can read it at $0 with "
            f"skill_review(skill={json.dumps(args['skill'])}, review_reference={json.dumps(args['review_reference'])}).")


_SKILL_SETUP = ("If the originating job still owns the reviewed files, it applies the verdict "
                "and finishes requested setup automatically.")


def reference_terms(reissue: str, what: str = "its outcome") -> str:
    """How a change or result review's reference collects (#3418): ``read=true`` reads at $0 and sends nothing; the
    reference alone also settles saved results, but may first send a start its seats carried, re-submit one under its
    original key or pay a Light reading of an answer. A commit's and a skill's collections keep their own words."""
    return (f"Re-issue review_change(review_reference=the original reference, read=true) to read {what} at $0, sending "
            f"nothing; {reissue} itself settles saved results at $0, but may first send a start its seats carried, "
            "re-submit one under its original key or pay a Light reading of an answer.")


def commit_collection_terms(reissue: str) -> str:
    """How a commit review's retry collects (#3418): only reading a saved verdict is $0; the re-issued call may first
    send a start still unsent or pay a first Light reading, so no caller promises $0 for the call itself."""
    return (f"Re-issue {reissue} to collect the outcome. Reading a saved verdict costs $0. "
            "The call may send an unsent review and incur a charge. A first Light reading may also cost.")


def watch_left_review(ctx: Any, *, surface: str, retry_key: str, reissue: str, attempt: int = 0,
                      record_id: str = "", attempt_root=None, attempt_task_id: str = "",
                      on_settlement: Optional[Callable] = None,
                      degraded: Optional[List[str]] = None) -> Optional[Dict[str, Any]]:
    """The author left this wave for mail, a selected outcome or a wake time: keep the wait on ``ctx._left_review_wait``
    (the serializer carries it; a new turn resets it), persist the room duty before process-local state can be lost
    (``_owe_left_review``); once the whole roster settles, send ONE notice per continuation made current to this listener
    (a verified successor included), or with no live drain hand the bound record to ``ended_left_review``. ``None``: no
    wait; a record that could not be read to keep it gets nothing written, and ``degraded`` receives what to say."""
    # Every seat THIS call left (a seat Pause latched earlier included), once one has a wait-only reason.
    rows = [row for row in (getattr(ctx, "_review_detached_operations", None) or []) if row.get("retry_key") == retry_key]
    if not retry_key or not any(row.get("reason") in {ADDRESSED_EVENT, HELPER_EVENT, REVIEW_EVENT, TIME_EVENT, PROGRESS_EVENT} for row in rows):
        return None
    from ouroboros.review_continuation import continued_operations
    from ouroboros.review_waiting import ReviewRecordUnreadable, save_wait, skill_review_read_args
    from ouroboros.skill_candidate import is_candidate_review
    from ouroboros.tool_access_paths import canonical_data_root

    task_id, drive_root = str(getattr(ctx, "task_id", "") or ""), pathlib.Path(ctx.drive_root)
    wave = _left_record({"canonical_root": canonical_data_root(ctx), "record_id": record_id})
    skill_setup = bool(wave and not is_candidate_review(wave))
    continued = continued_operations(wave)
    skill_args = skill_review_read_args(wave) if surface == "skill" else {}
    identity = (f"{surface}\0{task_id}\0{retry_key}\0{int(attempt or 0)}\0{record_id}"
                + "".join(f"\0{op}" for op in continued))  # each continuation made current is its own notice
    wait = {"surface": surface, "binding": f"{surface}-review:{retry_key}", "retry_key": retry_key,
            "attempt": int(attempt or 0), "record_id": str(record_id or ""), "task_id": task_id,
            "reissue": reissue, "owner": PROCESS_TOKEN, "done": False, "unknown_seats": 0,
            "msg_id": f"{surface}-review-settled:" + hashlib.sha256(identity.encode()).hexdigest()[:24]}
    if attempt_root is not None:
        wait.update(attempt_root=str(attempt_root), attempt_task_id=attempt_task_id or task_id)
    wait.update({k: copy.deepcopy(v) for k, v in (getattr(ctx, "_review_wait_selection", None) or {}).items()
                 if k in {"selection", "seen_helpers", "seen_outcomes", "seen_outcome_states", "outcome_states_by_task"}})
    if (wait.get("selection") or {}).get("reviewers"):
        wait["selection"]["record_id"] = str(record_id or "")
    wait["review_reference"] = {"record_id": str(record_id), "surface": surface, "task_id": _left_task_id(wait)}
    if skill_args:
        wait.update(skill=skill_args["skill"], review_reference=skill_args["review_reference"])
    wait["continued"] = continued
    wait["duty_id"] = _left_mark_id(wait)
    if record_id:
        try:
            saved = save_wait(ctx, record_id, wait)
        except ReviewRecordUnreadable as exc:  # nothing written, no listener checked: no wait, duty or notice here
            log.warning("Review wait for record %s was not saved", record_id, exc_info=True)
            if degraded is not None:
                terms = (_skill_read_instruction(skill_args) if surface == "skill" else commit_collection_terms(reissue)
                         if surface == "commit" else reference_terms(reissue))
                degraded.append(f"review_wait_unsaved: the wait this call left could not be saved ({exc}), so no "
                                f"[Review settled] notice follows from this wait. {terms}")
            return None
        if saved is None:
            return None  # No notice can claim a revision that was never made durable.
    ctx._left_review_wait = wait
    named = f"attempt #{wait['attempt']}" if wait["attempt"] else f"record {wait['record_id'] or retry_key[-12:]}"
    named += f" of task {attempt_task_id}" if attempt_task_id not in ("", task_id) else ""
    record = {key: wait[key] for key in ("surface", "task_id", "attempt", "record_id", "retry_key", "msg_id",
              "selection", "seen_helpers", "seen_outcomes", "review_reference", "skill", "continued", "attempt_root", "attempt_task_id") if key in wait}
    # The late mark's root and the author's drive, bound by value; the duty lands before this call returns.
    record.update(unknown_seats=0, drive_root=str(drive_root), canonical_root=str(canonical_data_root(ctx)))
    written = json.loads(json.dumps({"left_review": record}, default=str))  # the duty its own publication discharges
    _owe_left_review(record)

    def notify(unknown: int) -> None:
        from ouroboros.owner_mailbox import mailbox_drain_ended
        from ouroboros.merge_receipts import review_settlement_facts

        verdict = _settled_aggregate(record)
        unknown = record["unknown_seats"] if verdict else max(1, unknown)
        record["unknown_seats"] = unknown
        status = "[Review custody] The local wait ended for" if unknown else "[Review settled] The reviewers finished"
        subject = (f"the skill review ({named})" if surface == "skill"
                   else f"the paid {surface} review ({named}) you left while a chosen event was ready")
        text = (f"{status} {subject}"
                + (f"; durable revision {record.get('revision')} reads {verdict}" if verdict else "") + ". ")
        if surface == "skill":
            text += (_SKILL_SETUP + " " if skill_setup else "") + _skill_read_instruction(skill_args)
        else:
            terms = commit_collection_terms(reissue) if surface == "commit" else reference_terms(reissue)
            text += f"That review call committed or applied nothing. {terms} Or choose another course."
        if unknown:
            text += (f" {unknown} seat(s) have no confirmed outcome and stay unknown; "
                     "the same call reads what was recorded.")
        _, _, merge_words = review_settlement_facts(record.get("canonical_root") or drive_root,
                                                  task_id, str(record.get("record_id") or ""), record.get("revision"))
        text += "".join("\n" + words for words in merge_words)
        if mailbox_drain_ended(drive_root, task_id):
            wait.update(done=True, noticed=False, unknown_seats=int(unknown), notice=text)
            ended_left_review(record, owed=written)  # a duty written again since is replayed on its own
            return
        msg_id = f"{record['msg_id']}:custody" if unknown else record["msg_id"]
        feedback = {**{k: record[k] for k in ("surface", "task_id", "attempt", "record_id", "retry_key", "unknown_seats", "revision", "review_reference") if k in record}, "msg_id": msg_id, "settled": not unknown}
        placed, notice = _place_review_notice(drive_root, task_id, msg_id, text, review_feedback=feedback)
        # Settlement ends the park. The owed duty still keeps the outcome for the room after the author's task ends.
        wait.update(done=True, noticed=placed, unknown_seats=int(unknown), notice=notice, msg_id=msg_id)

    if on_settlement is not None:
        # The originating job still owns setup. Wake it after the listener's durable write,
        # including an inconclusive settlement: its collector can then read known custody.
        done = threading.Event()

        def notify_job(unknown: int) -> None:
            try:
                notify(unknown)
            finally:
                done.set()

        watching = notify_when_settled(rows, notify_job, settled_keys=(getattr(ctx, "_review_settled_attempts", None) or {}).keys())
        on_settlement((record, done if watching else None))
    else:
        notify_when_settled(rows, notify, settled_keys=(getattr(ctx, "_review_settled_attempts", None) or {}).keys())
    return wait


def bind_wave_settlement(ctx, result, *, surface, retry_key, durable, skill_lifecycle=False, continued=(), seats=()):
    """A pending skill job receives its local listener along with the result. The ledger stays serializable. When the
    record cannot keep the wait, the result's ``degraded_reasons`` say so and a pending wave is owed unwaited. A wave
    that returned whole while one of its ``seats`` (this wave's parsed rows) still owes its stopped run's words
    (``retry: transient``) owes that one read to its room after its author ends (``left="stop_read"``, #3813 C3)."""
    def bind(handle):
        result["settlement"] = handle

    pending = result.get("state") == "pending"
    receiver = bind if pending and skill_lifecycle else None
    record_id = result["record_id"]
    wait = (watch_left_review(ctx, surface=surface, retry_key=retry_key, record_id=record_id,
                              reissue="skill_review" if surface == "skill" else "review_change(review_reference=the original reference)",
                              on_settlement=receiver, degraded=result.get("degraded_reasons")) if durable else None)
    if pending and wait is None:
        owe_unwaited_review(ctx, surface=surface, retry_key=retry_key, record_id=record_id,
                            continued=continued, on_settlement=receiver)
    elif wait is None and _owes_stop_read(seats):
        owe_unwaited_review(ctx, surface=surface, retry_key=retry_key, record_id=record_id, left="stop_read")
    return wait


def _owes_stop_read(rows) -> bool:
    """Whether a seat that voted nothing still owes the read of its stopped run's words (``retry: transient``)."""
    return any(((row.get("usage") or {}).get("partial_output") or {}).get("retry") == "transient"
               for row in rows if isinstance(row, dict))


def watch_commit_settlement(ctx, *, retry_key, attempt, record_id):
    refs = dict(surface="commit", retry_key=retry_key, record_id=record_id, attempt=attempt)
    wait = watch_left_review(ctx, **refs, reissue="the same unchanged commit_reviewed call")
    scope = getattr(ctx, "_last_scope_raw_result", None) or {}
    rows = [*(getattr(ctx, "_last_triad_raw_results", None) or ()), *(scope.get("raw_results") or [scope])]
    if wait is None and getattr(ctx, "task_id", "") and _owes_stop_read(rows):
        owe_unwaited_review(ctx, **refs, left="stop_read", attempt_root=ctx.drive_root)
    return wait is not None


def owe_unwaited_review(ctx: Any, *, surface: str, retry_key: str, record_id: str, attempt: int = 0,
                        left: str = "unwaited", attempt_root: Any = None, attempt_task_id: str = "",
                        continued: Any = (), selected_operations: Any = (), on_settlement: Optional[Callable] = None) -> bool:
    """Persist an after-end left-wave duty when no ``watch_left_review`` mail wait owns it (an unwaited wave, an unread
    settled wave, or an explicit continuation selection/reselection); never downgrades an existing mail-left duty."""
    from ouroboros.tool_access_paths import canonical_data_root

    if not retry_key or not record_id:
        return False
    task_id, drive_root, canonical = str(getattr(ctx, "task_id", "") or ""), pathlib.Path(ctx.drive_root), canonical_data_root(ctx)
    cont = [] if left == "unread" else [str(op) for op in (continued or ()) if op]
    identity = f"{surface}\0{task_id}\0{retry_key}\0{int(attempt or 0)}\0{record_id}" + "".join(f"\0{op}" for op in cont)
    record = {
        "surface": surface, "task_id": task_id, "attempt": int(attempt or 0), "record_id": str(record_id),
        "retry_key": retry_key, "unknown_seats": 0, "left": left, "drive_root": str(drive_root), "canonical_root": str(canonical),
        "msg_id": f"{surface}-review-settled:" + hashlib.sha256(identity.encode()).hexdigest()[:24],
        **({"continued": cont} if cont else {}),
        **({"selected_operations": [str(op) for op in selected_operations if op]} if selected_operations else {}),
        **({"attempt_root": str(attempt_root), "attempt_task_id": attempt_task_id or task_id} if attempt_root is not None else {})}
    if on_settlement is not None:
        on_settlement((record, None))
    return _owe_left_review(record)


def retire_unread_review(ctx: Any, *, surface: str, record_id: str) -> bool:
    """A saved state now holds a receipt of every current outcome of ``record_id``
    (``review_waiting.acknowledge_delivery``), so the unread duty ``owe_unwaited_review(left="unread")`` wrote for
    it has no cause left and is retired, exactly that row: the same mark id held by a left or unwaited wave of the
    record, another record's duty and another task's stay owed, and the record and its seat sources are untouched.
    ``False`` when there was no such row or the store refused (the duty then stays owed)."""
    from ouroboros import store  # the owed rows' own store (``late_review_marks._owed``)
    from ouroboros.late_review_marks import OWED_SET  # D06->D15 is lazy-only
    from ouroboros.tool_access_paths import canonical_data_root

    task_id = str(getattr(ctx, "task_id", "") or "")
    if not task_id or not record_id:
        return False
    duty_id = _left_mark_id({"surface": surface, "task_id": task_id, "record_id": str(record_id), "attempt": 0})

    def unread(row: Optional[Dict[str, Any]]) -> bool:
        duty = (row or {}).get("left_review") or {}
        return (duty.get("left"), duty.get("task_id"), duty.get("record_id")) == ("unread", task_id, str(record_id))

    root = canonical_data_root(ctx)
    try:
        with store.open_store(root, write=False) as txn:
            if not unread(txn.get_row(OWED_SET, duty_id)):
                return False
        with store.open_store(root, write=True) as txn:
            if not unread(duty := txn.get_row(OWED_SET, duty_id)):
                return False
            txn.delete_row(OWED_SET, duty_id)
        from ouroboros.review_owner_custody import release_duty_roster  # its pin ends with the duty
        release_duty_roster(duty["left_review"])
        return True
    except Exception:
        log.warning("unread review %s of task %s: its duty stays owed", record_id, task_id, exc_info=True)
        return False


def left_review_custody_note(wait: Dict[str, Any]) -> str:
    """What an author restored in another process learns of the review it left."""
    if wait.get("surface") == "skill":
        args = {"skill": wait["skill"], "review_reference": wait["review_reference"]} if wait.get("skill") else {}
        return ("[Review custody] This process no longer owns the running skill review. "
                + _skill_read_instruction(args)
                + f" Seats without a recorded outcome remain unknown. Selected wake sources: {json.dumps(wait.get('selection') or {})}.")
    reissue = wait.get('reissue') or 'the same unchanged call'
    collect = (commit_collection_terms(reissue) if wait.get("surface") == "commit"
               else reference_terms(reissue, "what its reviewers recorded"))
    return (f"[Review custody] The {wait.get('surface') or 'change'} review you left for an addressed message is "
            "no longer in this process's live custody (a restart or new execution). Nothing was committed or "
            f"applied. {collect} A seat without a recorded outcome stays unknown. "
            f"Original reference: {json.dumps(wait.get('review_reference') or {'record_id': wait.get('record_id')})}. "
            f"Selected wake sources: {json.dumps(wait.get('selection') or {})}.")


def _place_review_notice(drive_root, task_id, msg_id, text, **fields) -> tuple[bool, str]:
    from ouroboros.owner_mailbox import MailboxWriteUnconfirmed, write_task_message

    try:
        placed = write_task_message(drive_root, text, task_id, source_task_id=task_id, provenance="system",
                                    msg_id=msg_id, require_absent_on_failure=True, **fields)
    except MailboxWriteUnconfirmed as exc:
        if exc.row_visible is True:
            return True, text  # addressable in the mailbox; not a confirmed write or read receipt
        return False, text + " Mailbox delivery is unconfirmed; this notice may also arrive there."
    return placed, text


def wake_restored_left_review(ctx: Any) -> bool:
    """A cold-restored wait whose left review lived in the ended process: its settlement
    notice can no longer come, so the custody note goes to the author's mailbox, which also
    ends that wait at once instead of a park nothing would end. A settled wave's own notice
    already says it; a wait of this process is left alone."""
    wait = getattr(ctx, "_left_review_wait", None)
    if not isinstance(wait, dict) or wait.get("owner") == PROCESS_TOKEN:
        return False
    if wait.get("done") and wait.get("noticed"):
        wait["owner"] = PROCESS_TOKEN
        return False
    task_id = str(getattr(ctx, "task_id", "") or "")
    note = left_review_custody_note(wait)
    custody_msg_id = f"{wait.get('msg_id') or 'left-review'}:custody-ended"
    placed, notice = _place_review_notice(pathlib.Path(ctx.drive_root), task_id, custody_msg_id, note)
    wait.update(owner=PROCESS_TOKEN, done=True, noticed=placed, notice=notice, msg_id=custody_msg_id,
                wake_reason="review_custody_ended")
    return placed


# A wave's attempt rows by surface; the commit gate answers under both of its spellings.
_LEFT_TOOLS = {"commit": ("commit_reviewed", "vcs_commit_reviewed"), "change": ("review_change",),
               "result": ("review_result",), "skill": ("review_skill",)}
# the mark's writer surface (late_review_marks)
_LEFT_SURFACES = {"commit": "commit_gate", "change": "change", "result": "result", "skill": "skill"}
_SEAT_FACTS = ("model", "status", "operation_id", "operation_state", "late_result_pending", "raw_text", "error",
               "failure_code", "reported_cause", "transport_status", "reset_at", "http_status", "failure_details",
               "prompt_ref", "response_ref", "usage", "cost_usd", "cost_estimate", "cost_kind", "tokens_in",
               "tokens_out", "outcome", "outcome_id", "usage_ref", "recovery_binding", "review_wave_id",
               "coverage", "capability_delta", "reported_model", "physical_dispatch_observed", "answers", "parsed_items")


def _left_mark_id(record: Dict[str, Any]) -> str:
    from ouroboros.late_review_marks import late_review_mark_id  # D06->D15 is lazy-only

    surface = str(record["surface"])
    return late_review_mark_id(_LEFT_SURFACES.get(surface, surface), str(record["task_id"]), _left_publication_id(record))


def _left_publication_id(record: Dict[str, Any]) -> str:
    """One left wave's mark: its record and attempt, and each operation an explicit continuation made current."""
    continued = "".join(f":{operation}" for operation in record.get("continued") or [])
    return f"{record['surface']}-late:{record.get('record_id') or record['retry_key']}:{int(record.get('attempt') or 0)}{continued}"


def _owe_left_review(record: Dict[str, Any]) -> bool:
    """The left wave's room duty as one owed row keyed by its mark id, written once, when the author leaves
    (its live controller, this process, may still settle it) and before anything process-local can be lost.
    Nothing rewrites it on settlement: the replay reads settlement from the wave's own records
    (``settle_left_review``), so a refused write cannot strand answers already paid for. The mark that
    discharges it follows the author's task end. Unwaited and unread-only registrations never
    replace an independently owed mail-left wave; a mail-left registration can strengthen either."""
    from ouroboros.late_review_marks import owe_after_end  # D06->D15 is lazy-only
    from ouroboros.review_operation import controller_identity
    from ouroboros.review_owner_custody import owe_with_roster  # its row's roster pinned first, under the row's lock

    return owe_with_roster(record, lambda: owe_after_end(record.get("canonical_root") or record["drive_root"],
        _left_mark_id(record), {"left_review": dict(record), "controller": controller_identity()},
        replace=record.get("left") not in {"unread", "unwaited", "stop_read"}))


def settle_left_review(drive_root: Any, row: Dict[str, Any], *, stop: Any = None) -> str:
    """The owed duty of a left wave whose author's task ended: ``ended_left_review`` once no live worker or operation of
    the wave (here, or a rejoin's in another process) can still settle a seat (``_left_roster_settled``), else ``waiting``.
    A real task's wave whose attempt names no owner process has none that could still settle it; a pseudo-owner's
    (``review_checking_prune._PSEUDO_SEAT_OWNERS``) stays unknown. ``stop``: the maintenance pass's, asked between seats."""
    from ouroboros.review_checking_prune import _PSEUDO_SEAT_OWNERS
    from ouroboros.review_operation import controller_state
    from ouroboros.review_state_custody import _known_wave_holders, wave_has_live_review_operation

    record, state = dict(row["left_review"]), controller_state(row.get("controller"))
    owner = row.get("controller") if isinstance(row.get("controller"), dict) else {}
    if state == "unknown" and not owner.get("pid") and _left_task_id({"task_id": "", **record}) not in _PSEUDO_SEAT_OWNERS:
        state = "dead"
    if state == "local" and wave_has_live_review_operation(_custody_root(record), str(record["retry_key"]), holders=(
            _known_wave_holders(_left_task_id(record), _left_record(record), (str(record.get("task_id") or ""),)))):
        return "waiting"
    prepared = None
    if state not in {"dead", "local"}:
        prepared = dict(record.get("seat_waits") or {})
        if not _left_roster_settled(record, waits=prepared, stop=stop):
            return _keep_left_waits(record, prepared)
    return ended_left_review(record, stop=stop, prepared_waits=prepared, owed=row)


def _custody_root(record: Dict[str, Any]) -> pathlib.Path:
    """Where the wave's reviewer assignments and producer outcomes were written: the canonical custody
    root (``review_custody.custody_root``) for every surface, never the child drive of a headless or
    forked author (where an old wave's attempt row may still live, ``_left_attempt``). The reader falls
    back canonical→child."""
    return pathlib.Path(record.get("canonical_root") or record["drive_root"])


def _left_attempt(record: Dict[str, Any], *, strict: bool = False) -> Any:
    """The left wave's own attempt row, the whole roster its author left; ``LookupError`` when it is gone. A wave is its
    panel record when it has one, else its attempt number: a duty naming a record matches the row bound to it (a row with
    no record id only while no admitted root holds that row: a legacy row), never one bound to another record; a duty
    naming none matches the row of its attempt number whatever record was bound to that row later, and at attempt 0
    only a row with no record id; the newest wins a tie. ``strict`` (the final collection): a state file that cannot be
    read is remembered while the other root is searched and raised (``OSError``, a read to retry, never an empty state)
    unless a row was matched positively there."""
    from ouroboros.review_state import _load_state_unlocked, load_state

    # Change attempts moved to canonical custody; a pre-move legacy row is still read until this wave re-enters through its
    # author's context. A row already located by its record (an attach: ``attempt_record_id``) is that row on its drive alone.
    roots = (_left_review_root(record),) if record.get("attempt_root") else dict.fromkeys((_left_review_root(record), pathlib.Path(record["drive_root"])))
    rows, failure = [], None
    for root in roots:
        try:
            attempts = (_load_state_unlocked(root) if strict else load_state(root)).attempts
        except Exception as exc:
            failure = failure or (exc if isinstance(exc, OSError) else OSError(f"its review state is unreadable: {exc}"))
            continue
        rows += [(_left_binding(record, row), row) for row in reversed(attempts)]
    found = ([row for bound, row in rows if bound == "record"]
             or ([] if record.get("record_id") and failure else [row for bound, row in rows if bound == "attempt"]))
    if not found:
        raise failure or LookupError("its attempt row is not in the review state")
    return found[0]


def _left_binding(record: Dict[str, Any], row: Any) -> str:
    """How a left wave's duty names an attempt row, ``_left_attempt``'s rule and its roster pin's: ``"record"`` (the row
    bound to the record it names), ``"attempt"`` (a legacy row with no record id, or its attempt number when the duty
    names no record), ``""`` (another wave's row: two purchases of one retry key are two waves)."""
    if str(record.get("retry_key") or "") != row.review_retry_key:
        return ""
    if (row.tool_name not in _LEFT_TOOLS.get(str(record["surface"]), ()) or record.get("tool_name") not in (None, row.tool_name)
            or row.task_id != _left_task_id(record) or record.get("attempt_record_id") not in (None, row.review_record_id)):
        return ""
    attempt_no, wanted = int(record.get("attempt") or 0), str(record.get("record_id") or "")
    if wanted and row.review_record_id == wanted:
        return "record"
    return "attempt" if (int(row.attempt or 0) == attempt_no if attempt_no and not wanted
                         else not row.review_record_id and attempt_no in (0, int(row.attempt or 0))) else ""


def _left_task_id(record: Dict[str, Any]) -> str:
    return str(record.get("attempt_task_id") or record["task_id"])


def _left_review_root(record: Dict[str, Any]) -> pathlib.Path:
    """Where the wave's attempt row lives: the located owner's drive (``attempt_root``), else canonical custody for
    ``review_change`` waves (change, result, skill: ``review_state_root``) and the author's own drive for commit waves."""
    return pathlib.Path(record.get("attempt_root") or (record.get("canonical_root") if record.get("surface") in ("change", "result", "skill") else "")
                        or record["drive_root"])


def _left_rows(attempt: Any) -> Iterable[Tuple[str, str, Dict[str, Any]]]:
    """``(surface, slot_id, row)`` of every seat the attempt row records, frozen as the gate reconciles them."""
    from ouroboros.review_custody import prepare_frozen_review_reconciliation

    holder = SimpleNamespace()
    prepare_frozen_review_reconciliation(holder, attempt)
    yield from ((kind, slot_id, row) for kind, rows in holder._review_frozen_rows.items() for slot_id, row in rows.items())


def _compacted_roster(attempt: Any) -> bool:
    from ouroboros.review_state_custody import _attempt_review_roster_rows
    return bool(getattr(attempt, "raw_stripped", False) and not _attempt_review_roster_rows(attempt))


def _left_roster_settled(record: Dict[str, Any], *, waits: Optional[dict] = None, stop: Any = None) -> bool:
    """Whether every seat of the left wave has a terminal outcome on disk: settled in its attempt row, or the
    producer's own retained CAS under its recorded assignment (``recover_review_producer``). A completed
    producer whose delegated start is still in flight leaves nothing for a live controller to settle once no
    review operation of the task is live (``task_has_live_review_operation``: none can still bind or rejoin
    that start); the final collection then reads it attach-only, where a run still running stays pending.
    Local reads only, never a send or a remote poll; an unreadable record proves no settlement."""
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.review_ledger import open_additional_seats
    from ouroboros.review_operation import recorded_review_assignment, recover_review_producer
    from ouroboros.review_seat_outcome import settled_receipt_unchanged
    from ouroboros.review_state_custody import _known_wave_holders, wave_has_live_review_operation

    drive, retry_key = _custody_root(record), str(record["retry_key"])
    try:
        attempt = _left_attempt(record)
        prior = _left_record(record, attempt, strict=True)
        holders, rows_cache = _known_wave_holders(_left_task_id(record), prior, (str(record.get("task_id") or ""),)), {}
        if _compacted_roster(attempt):
            return (prior.get("state") == "settled" and not open_additional_seats(prior)
                    or not wave_has_live_review_operation(drive, retry_key, holders=holders, rows=rows_cache))
        for kind, _slot_id, row in _left_rows(attempt):
            if not _row_is_pending(row):
                continue
            if stop is not None and stop():
                return False
            op = str(row.get("operation_id") or "")
            wait = dict(waits.get(op) or {}) if waits is not None and op else None
            try:
                request, slot = recorded_review_assignment(drive, task_id=_left_task_id(record), surface=kind, row=row,
                    retry_key=retry_key, root_task_id=str(attempt.root_task_id or ""),
                    review_contract=str(attempt.review_contract_fingerprint or ""), wait=wait)
                if settled_receipt_unchanged(drive, request.task_id or "review", op, wait):
                    continue  # the same assignment's completed receipt is unchanged: counted without its body
                actor = recover_review_producer(drive, request, slot, row, raise_unread=True, wait=wait)
            finally:
                if wait:
                    waits[op] = wait
            if actor is None or (actor.operation_state == "in_flight" and wave_has_live_review_operation(drive, retry_key, holders=holders, rows=rows_cache)):
                return False
        return True
    except Exception:
        log.debug("left review %s: settlement unreadable; its duty keeps waiting", record.get("retry_key"), exc_info=True)
        return False


class _StopAsked(Exception):
    """Stop was asked between the seats of a final collection: the wave stays as it was and its duty owed."""


def _ask_stop(stop: Any) -> None:
    if stop is not None and stop():
        raise _StopAsked


class _LeftGenerationMoved(Exception):
    """The ledger advanced between observation and locked settlement; retry the same duty, not the wave."""


def _keep_left_waits(record, waits):
    from ouroboros.late_review_marks import keep_seat_waits

    before = record.get("seat_waits") or {}
    if before != waits:
        keep_seat_waits(_custody_root(record), _left_mark_id(record), before, waits)
    return "waiting"


def ended_left_review(record: Dict[str, Any], *, stop: Any = None, prepared_waits: Optional[dict] = None,
                      owed: Optional[Dict[str, Any]] = None) -> str:
    """Keep a left review's outcome in its author's room once the author's task ended (#1738): owed seats are collected at
    $0 and the record settles; once no seat may still return (``_wave_open``, one test with or without a record) the mark
    publishes, and only then does the attempt row close (``_close_left_attempt``). A crash between the two converges on
    the next pass: the wave's own mark is there (``unchanged``, released included), so the still-held row closes and
    nothing is published twice; a mark id held by another kind of mark (``conflict``) closes nothing. An ``unwaited``
    wave already ``received_whole`` (unless a stop's read is still owed) and an unrecorded pre-choice duty publish none.
    A failure, a final settlement's or a transient read's too (``_left_seats``), is ``failed`` and the duty stays owed;
    Stop between seats, ``waiting``. It discharges or freezes only the owed row ``owed`` (``publish_owed``)."""
    from ouroboros.late_review_marks import KEPT_OWED, replay_settled_late_review
    from ouroboros.review_continuation import late_stop_reads
    from ouroboros.review_owner_custody import publish_owed, recover_stop_words, release_owed_roster, repin_owed_roster, with_run_answers
    from ouroboros.review_state_custody import selection_duty_unrecorded
    from ouroboros.store import StoreError
    from ouroboros.review_waiting import received_whole

    held = KEPT_OWED - {"failed"}  # a room not proven or memory not activated: owed, never guessed elsewhere
    try:
        root = record.get("canonical_root") or record["drive_root"]
        replay = replay_settled_late_review(root, _left_mark_id(record))
        if replay is not None and replay.status not in held | {"unchanged"}:
            return replay.status  # placed from its frozen publication, a collision, or still unreadable
        if replay is None and selection_duty_unrecorded(root, record):
            return "collected"
        waits: Dict[str, Any] = {}
        collected: Dict[str, Any] = {}
        inputs = record if prepared_waits is None else {**record, "seat_waits": prepared_waits}
        attempt, seats, gap = _left_seats(inputs, final=True, stop=stop, waits=waits, collected=collected)
        prior = _left_record(record, attempt, strict=True)
        _publish_terminal_observations(root, record, waits, stop)
        _ask_stop(stop)
        settled = None if gap else _settle_left_record(record, seats, final=True, attempt=attempt, prior=prior)
        if _wave_open(seats, settled):
            if not gap and replay is None:
                # Checkpoint partial progress only; a final pass must leave custody intact until the ledger and notice.
                _settle_left_attempt(record, attempt, seats, settled, quiet=True)
            return _keep_left_waits(record, waits)
        if settled is None and attempt is not None and replay is None:
            attempt = _left_attempt(record, strict=True)  # recordless closure compares the exact saved attempt
            if not gap and not _formed_no_record(record, attempt):
                return _keep_left_waits(record, waits)  # a panel record appeared since this pass's ledger read
        if replay is not None:
            _close_left_attempt(record, attempt, seats, settled, replay)
            return replay.status
        whole = received_whole(settled or prior, prior, task_id=str(record.get("task_id") or ""))
        shown = settled or (prior if prior.get("state") == "settled" else None)
        try:  # a seat closed without its words reads them once, then each run's answer, all under the seat's one wait
            history, readable, elsewhere = late_stop_reads(record, shown or prior, attempt, seats, stop=stop)
            if record.get("left") == "unwaited" and whole and not (history or _owes_stop_read(readable)):
                _close_left_attempt(record, attempt, seats, settled)
                return "collected"
            def wait_for(op):
                return _seat_wait(record, waits, op)

            told = recover_stop_words(_custody_root(record), attempt, readable, stop,
                                      wait_for=wait_for, collected=collected, frozen_rows=history)
            answered = with_run_answers(record, attempt, told, shown, wait_for=wait_for, stop=stop) + elsewhere
        except (OSError, StoreError):  # a read that may heal: its verified progress kept, duty owed (#3813)
            # Keep the last sibling once a settled ledger and a durable duty protect its roster, including old duties.
            checkpoint = shown if shown and shown.get("state") == "settled" and (
                getattr(attempt, "owed_roster_publication", False) or repin_owed_roster(record, attempt, owed)) else None
            _settle_left_attempt(record, attempt, [seat for seat in seats if not _owes_stop_read([seat])], checkpoint, quiet=True)
            _keep_left_waits(record, {**(record.get("seat_waits") or {}), **{op: w for op, w in waits.items() if w}})
            raise
        _ask_stop(stop)  # before its room source is stored
        mark = _left_review_mark(record, attempt, answered, gap, shown, whole=whole and record.get("left") == "uncollected")
        _ask_stop(stop)  # and once more before it is published
        placed = publish_owed(root, mark, owed)
        if placed.status in held | {"saved", "unchanged"}:  # in view, or its frozen publication held by its owed row
            _close_left_attempt(record, attempt, seats, settled, placed, str(mark["source_ref"].get("path") or ""))
        release_owed_roster(record, attempt)  # its duty discharged or frozen beside its own source, else the pin stays
        return placed.status
    except _StopAsked:
        return "waiting"
    except _LeftGenerationMoved:
        return _keep_left_waits(record, waits)
    except Exception:
        log.warning("left review %s of task %s keeps no mark in view", record.get("retry_key"), record.get("task_id"), exc_info=True)
        return "failed"


def _seat_wait(record, waits, operation):
    """A seat's one verified wait for this pass, begun from the one its duty kept (``seat_waits``)."""
    prior = dict((record.get("seat_waits") or {}).get(operation) or {})
    return waits.setdefault(str(operation), prior) if operation else prior


def _publish_terminal_observations(root, record, waits, stop):
    """A source in the room independent of whether the original wave can settle. The original duty stays owed."""
    from ouroboros.late_review_marks import late_review_mark_id, publish_late_review, replay_settled_late_review
    from ouroboros.review_seat_outcome import read_terminal_answer, terminal_observation_seats

    for wait in waits.values():
        candidate = wait.pop("candidate", None)
        if not candidate:
            continue
        _ask_stop(stop)
        observation = hashlib.sha256(json.dumps(candidate, sort_keys=True).encode()).hexdigest()
        if wait.get("terminal_observation") == observation:
            continue
        surface, task_id = _LEFT_SURFACES[record["surface"]], str(record["task_id"])
        publication = f"{_left_publication_id(record)}:observation:{observation}"
        mark_id = late_review_mark_id(surface, task_id, publication)
        if replay := replay_settled_late_review(root, mark_id):
            if replay.status not in {"saved", "unchanged"}:
                continue
        else:
            try:
                text, words = read_terminal_answer(root, candidate)
            except (OSError, ValueError, RuntimeError):
                log.debug("review observation %s stays unread", observation, exc_info=True)
                continue
            if not text:
                # A verified preview may be skipped until its source identity changes. A read gap may not.
                if words.get("provenance") == "unavailable":
                    wait["terminal_observation"] = observation
                continue
            state = candidate["run_state"]
            kind = "terminal" if state == "succeeded" else "partial"
            exact = {"kind": "left_review_terminal_observation", "record_id": record.get("record_id"),
                     "seats": terminal_observation_seats(candidate, text, words)}
            _ask_stop(stop)  # before its room source is stored
            mark = _keep_room_review(root, mark_id, exact, {"surface": surface, "task_id": task_id, "publication_id": publication,
                "outcome": {"verdict": "", "votes": False}, "subject": {"record_id": str(record.get("record_id") or ""), **{
                    key: candidate[key] for key in ("slot_id", "operation_id", "run_id", "run_state")}},
                "lines": [f"Retained {kind} output from reviewer {candidate['model'] or candidate['slot_id']} "
                          f"(run {state}). At observation, collection was pending. These words carry no vote."]},
                with_excerpt=True)
            _ask_stop(stop)  # and before it is published
            if publish_late_review(root, mark).status not in {"saved", "unchanged"}:
                continue  # the publication's existing replay owns any frozen delivery
        wait["terminal_observation"] = observation


def _wave_open(seats: List[Dict[str, Any]], settled: Optional[Dict[str, Any]]) -> bool:
    """Whether a seat of the wave may still return: one whose saved answer did not read now, even under a record that
    settled on it before a crash (its same lookup is owed again, never told unknown or closed lost); else its settled
    record stays pending or an adviser of it runs, or, with no record, a seat is in flight, unsent or deferred."""
    from ouroboros.review_ledger import open_additional_seats
    from ouroboros.review_operation import UNREAD_OUTCOME

    if any(_seat_unknown(seat) and seat.get("failure_code") == UNREAD_OUTCOME for seat in seats):
        return True
    if settled is not None:
        return settled.get("state") == "pending" or bool(open_additional_seats(settled))
    return any(_seat_unknown(seat) and seat.get("operation_state") != "custody_lost" for seat in seats)


def _close_left_attempt(record: Dict[str, Any], attempt: Any, seats: List[Dict[str, Any]],
                        settled: Optional[Dict[str, Any]], placed: Any = None, source: str = "") -> None:
    """The attempt row closes once its outcome is in view or owed (``placed``: its mark, else the outcome replayed): from
    its settled record (``_settle_left_attempt``), or, when the wave formed no panel record (``_formed_no_record``), as
    infrastructure (``close_recordless_attempt``). ``quiet``: a refused write leaves the row held for the next pass."""
    if settled is not None or attempt is None or not _formed_no_record(record, attempt):  # a lost seat closes too
        _settle_left_attempt(record, attempt, [_lost_closed(seat) if _seat_unknown(seat) else seat for seat in seats],
                             settled, quiet=True, late=True)
        return
    from ouroboros.tools.review_change_custody import close_recordless_attempt

    mark, room = getattr(placed, "mark_id", "") or _left_mark_id(record), getattr(placed, "room_id", "")
    kept = sum(bool(str(seat.get("raw_text") or seat.get("text") or "").strip()) for seat in seats)  # their words
    where = (f"in room {room}" if room else "in the list without a room") if getattr(placed, "status", "") in {
        "saved", "unchanged"} else "(not placed yet: its publication stays owed)"
    details = ("Its author ended before this paid review formed a panel record; this attempt records no verdict of its "
               f"own. {kept} seat(s) kept an answer; they are in its late-review mark {mark} {where}"
               + (f", and its full source is retained at {source}." if source else "."))
    try:
        close_recordless_attempt(_left_review_root(record), attempt, [_lost_closed(seat) if _seat_unknown(seat) else seat
                                                                      for seat in seats], details, ledger=_custody_root(record))
    except Exception:
        log.warning("left review %s: its attempt row keeps its custody as recorded", record.get("retry_key"), exc_info=True)


def _lost_closed(seat: Dict[str, Any]) -> Dict[str, Any]:
    """A seat no outcome was retained for, once its wave is final: closed ``settled``/``error``, its own cause kept
    beside ``AUTHOR_ENDED_CAUSE`` (the record holds it lost), so the attempt row holds no custody for it."""
    cause = "; ".join(dict.fromkeys(filter(None, (" ".join(str(seat.get("reported_cause") or seat.get("error") or "").split()),
                                                  AUTHOR_ENDED_CAUSE))))
    return {**seat, "status": "error", "operation_state": "settled", "late_result_pending": False, "error": cause,
            "reported_cause": cause, "failure_code": str(seat.get("failure_code") or "review_custody_lost"),
            "usage": {key: value for key, value in (seat.get("usage") or {}).items() if key != "pending_invocation_id"}}


def _formed_no_record(record: Dict[str, Any], attempt: Any) -> bool:
    """No panel record exists for the wave: neither the duty nor its attempt names one, or the file each names is
    positively absent. An unreadable file, an invalid id or contention is not absence."""
    from ouroboros.review_ledger import record_path

    for record_id in {str(record.get("record_id") or ""), str(getattr(attempt, "review_record_id", "") or "")} - {""}:
        try:
            record_path(_custody_root(record), record_id).stat()
            return False
        except FileNotFoundError:
            continue
        except (OSError, ValueError):
            return False
    return True


def _left_seats(record: Dict[str, Any], *, final: bool = False, stop: Any = None,
                waits: Optional[dict] = None, collected: Optional[dict] = None) -> Tuple[Any, List[Dict[str, Any]], str]:
    """``(attempt row, seats, gap)`` of one left wave: every seat of its recorded roster with its own
    recorded outcome, a still-owed seat collected at $0; ``gap`` names an unreadable record. The final collection
    (``final``, ``ended_left_review``) asks ``stop`` before each seat it collects and once after the last, collects
    unattended (Settings' last execution stays), reads the attempt strictly, and lets a read that may succeed later (an
    ``OSError`` other than a missing file, a busy store) raise: its duty stays owed rather than closing on that gap."""
    from ouroboros import store
    from ouroboros.review_custody import _row_is_pending
    from ouroboros.review_operation import collect_recorded_review_actor

    task_id, retry_key, drive = _left_task_id(record), str(record["retry_key"]), _custody_root(record)
    attempt, seats, gap = None, [], ""
    try:
        attempt = _left_attempt(record, strict=True) if final else _left_attempt(record)
        if _compacted_roster(attempt):
            return attempt, [], "its attempt row was compacted and keeps no seat roster"
        for kind, slot_id, row in _left_rows(attempt):
            actor = row
            if _row_is_pending(row):
                if final and stop is not None and stop():
                    raise _StopAsked
                op = str(row.get("operation_id") or "")
                wait = dict((record.get("seat_waits") or {}).get(op) or {}) if waits is not None and op else None
                actor = collect_recorded_review_actor(drive, task_id=task_id, surface=kind, row=row, retry_key=retry_key,
                    root_task_id=str(attempt.root_task_id or ""), review_contract=str(attempt.review_contract_fingerprint or ""),
                    attempt=attempt, unattended=final, stop=stop if final else None, **({"wait": wait} if wait is not None else {}))
                if wait:
                    waits[op] = wait
                if collected is not None and op and not _row_is_pending(actor):
                    collected[op] = {**actor, "surface": kind}
            seats.append(_left_seat(kind, slot_id, row, actor))
        if final and stop is not None and stop():  # once more after the last read, before anything durable
            raise _StopAsked
    except Exception as exc:  # an unreadable record: every seat stays unknown, said in the mark itself
        if final and (isinstance(exc, (_StopAsked, store.StoreError)) or isinstance(exc, OSError) and not isinstance(exc, FileNotFoundError)):
            raise
        gap = f"{type(exc).__name__}: {exc}"
    return attempt, seats, gap


def _left_seat(kind: str, slot_id: str, row: Dict[str, Any], actor: Dict[str, Any]) -> Dict[str, Any]:
    """One seat of a left wave as its record settles (``_settle_left_record``): ``actor``, the row's own outcome or one
    collected for it, under the row's parts; a dead owner's close projects its rows the same way."""
    parts = (actor.get("outcome") or {}).get("parts") or row.get("parts") or (row.get("review_plan") or {}).get("parts") or ()
    typed = _own_typed_critical(actor, slot_id)
    return {"surface": kind, "slot_id": slot_id, "parts": list(parts), **{key: actor[key] for key in _SEAT_FACTS if actor.get(key) is not None},
            "model": actor.get("model") or actor.get("model_id"), "raw_text": actor.get("raw_text") or actor.get("text") or "",
            **({"critical_findings": typed} if typed else {})}


def _own_typed_critical(actor: Dict[str, Any], slot_id: str) -> List[Dict[str, Any]]:
    """The typed critical items an older body's seat speaks through (the ledger's reader, ``_settle_left_record``): only
    a record with neither outcome nor ``answers``, and only items naming no other seat; an untyped list is no answer."""
    from ouroboros.review_ledger import ANSWERED_STATUSES, typed_critical_items

    listed = actor.get("critical_findings") if actor.get("status") in ANSWERED_STATUSES and not (
        actor.get("outcome") or "answers" in actor) else None
    return [item for item in typed_critical_items(listed) if str(item.get("slot_id") or item.get("seat_id") or slot_id) == slot_id]


def _kept_answer(seat: Dict[str, Any]) -> bool:
    """Whether a seat kept an answer, read as its projection reads one (``_left_seat``): its words, a saved response,
    a saved outcome not read yet, or its own typed critical items."""
    from ouroboros.review_operation import UNREAD_OUTCOME

    return bool(str(seat.get("raw_text") or seat.get("text") or "").strip() or seat.get("response_ref")
                or seat.get("failure_code") == UNREAD_OUTCOME or _own_typed_critical(seat, str(seat.get("slot_id") or seat.get("slot") or "")))


def _seat_unknown(seat: Dict[str, Any]) -> bool:
    """No retained outcome: in flight, unsent or lost custody (never sent again)."""
    return (str(seat.get("operation_state") or "") in {"pending_dispatch", "in_flight", "custody_lost"}
            or bool(seat.get("late_result_pending")))


def _left_record(record: Dict[str, Any], attempt: Any = None, *, strict: bool = False) -> Dict[str, Any]:
    """The wave's ledger and delivery receipts; strict late collection distinguishes unreadable from absent."""
    from ouroboros import review_ledger as ledger

    record_id = str(record.get("record_id") or getattr(attempt, "review_record_id", "") or "")
    try:
        payload = ledger.load_record(record.get("canonical_root") or record["drive_root"], record_id) if record_id else None
    except ValueError:
        if strict:
            raise
        payload = None
    if strict and payload and not _left_ledger_matches(record, payload, record_id):
        raise ValueError("the retained panel record belongs to another review wave")
    return payload or {}


def _left_ledger_matches(record, payload, record_id):
    """The duty can predate newer choices, but every operation it named must belong to this wave's lineage."""
    saved = (payload.get("fingerprints") or {}).get("retry_key")
    return (payload.get("record_id") == record_id and payload.get("task_id") == _left_task_id(record)
            and saved in (None, "", record.get("retry_key"))
            and set(record.get("continued") or ()) <= {op for row in payload.get("rows") or ()
                for op in (row.get("operation_id"), *(row.get("superseded_operation_ids") or ())) if op})


def _settle_left_record(record: Dict[str, Any], seats: List[Dict[str, Any]], *, final: bool, attempt: Any = None,
                        writer=None, prior=None) -> Optional[Dict[str, Any]]:
    """Settle the wave's ledger record from ``seats`` (``parse_seat_answers`` -> ``settle_from_collected``): in-flight, unsent
    or live ``START_UNBOUND`` seats stay pending, and so does a seat whose saved answer exists but did not read now
    (``UNREAD_OUTCOME``), final or not, so its duty waits and a later pass reads it at $0; ``final`` closes ended unsent
    choices, fails lost seats, and raises when it fails."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_operation import UNREAD_OUTCOME
    from ouroboros.review_records import reported_review_cost
    from ouroboros.triad_review import parse_seat_answers
    record_id = str(record.get("record_id") or getattr(attempt, "review_record_id", "") or "")
    if not record_id or prior == {}:
        return None
    drive, settlement, work_seats = record.get("canonical_root") or record["drive_root"], {}, seats
    if final:  # an explicit choice its ended holder never sent is a typed refusal, never sent by maintenance
        from ouroboros.review_continuation import unsent_decisions
        doc = prior if prior is not None else ledger.load_record(drive, record_id) or {}  # read once; unreadable raises
        by_slot = {str(s.get("slot_id") or ""): s for s in unsent_decisions(
            drive, doc, seats, author=str(record.get("task_id") or ""), attempt=attempt,
            attempt_root=_left_review_root(record) if attempt is not None else None, settlement=settlement)}
        work_seats = [by_slot.pop(str(s.get("slot_id") or ""), s) for s in seats] + list(by_slot.values())
    live_ops = settlement.get("live_operations") or ()
    open_slots = None if prior is None else {s["seat_id"] for s in prior.get("rows") or [] if ledger.seat_open(s)}
    results, row_parts, typed, observations = [], {}, {}, []
    for seat in work_seats:
        slot, unknown = str(seat.get("slot_id") or ""), _seat_unknown(seat)
        if open_slots is not None and slot not in open_slots:
            continue  # no reading or parsing a ledger seat whose answer already settled
        lost = str(seat.get("operation_state") or "") == "custody_lost"
        seat_final = final and str(seat.get("operation_id") or "") not in live_ops
        if unknown and (not lost or seat.get("failure_code") == UNREAD_OUTCOME
                        or (not seat_final and (seat.get("usage") or {}).get("custody_state") == START_UNBOUND)):
            if seat.get("operation_state") == "in_flight":
                observations.append(seat)  # a run can have a bill before its words can be read
            continue  # its answer may still arrive, its saved bytes read on a later pass (final too), or its live author's collection binds its start
        row_parts[slot] = tuple(seat.get("parts") or ("change",))
        result = {key: seat[key] for key in _SEAT_FACTS if seat.get(key) is not None and key != "cost_usd"}
        usage = seat.get("usage") or {}
        cost = next((seat[key] for key in ("cost_usd", "cost_estimate") if seat.get(key) is not None), None)
        result.update(slot_id=slot, cost_estimate=reported_review_cost(usage if cost is None else {**usage, "cost": cost}),
                      tokens_in=seat.get("tokens_in") or usage.get("prompt_tokens", 0),
                      tokens_out=seat.get("tokens_out") or usage.get("completion_tokens", 0))
        raw = str(seat.get("raw_text") or "")
        if unknown:  # its own cause kept, beside the author's end once final
            cause = _lost_closed(seat)["reported_cause"] if seat_final else seat.get("reported_cause") or seat.get("error") or "no retained outcome"
            result.update(verdict="ERROR", text="", operation_state="custody_lost",
                          failure_code=str(seat.get("failure_code") or "review_custody_lost"),
                          reported_cause=str(cause))
        elif "not_dispatched" in (str(seat.get("operation_state") or ""), str(seat.get("status") or "")):
            result.update(operation_state="not_dispatched", text="")
        elif (seat.get("status") in ledger.ANSWERED_STATUSES and (kept := ledger.typed_critical_items(seat.get("critical_findings")))
              and "".join(raw.split()) in ("", "[]")):
            # _left_seat has already verified that this bare legacy list belongs to the seat. Its empty serialization
            # cannot overrule the recorded finding. Keep the bytes as evidence, out of the reply parser.
            typed[slot] = {"status": seat["status"], "critical_findings": kept, "raw_text": raw}
            result["text"] = ""
        elif not raw.strip() or str(seat.get("status") or "") == "error":  # a stopped run's own words (the engine's) first
            result.update(verdict="ERROR", text=str(seat.get("error") or "no answer"), reported_cause=" ".join(str(
                seat.get("reported_cause") or seat.get("error") or "no answer").split())[:400])
        else:
            result["text"] = raw
        results.append(result)
    try:
        parsed = parse_seat_answers({"results": results}, row_parts)
        actors = [{**actor.to_dict(), "usage": result.get("usage")} for actor, result in zip(parsed.actor_records, results)]
        for actor in actors:  # the ledger's legacy reader: kept typed items FAIL the seat's change answer
            if actor["slot_id"] in typed:
                actor.pop("answers", None), actor.pop("parsed_items", None)
                actor.update(typed[actor["slot_id"]])
        from ouroboros.review_continuation import continued_operations

        generation = continued_operations(prior) if prior is not None else None

        def matches(current):
            if not _left_ledger_matches(record, current, record_id):
                raise ValueError("the panel's binding changed before late publication")
            # Check even with no incoming actor. Holder changes within a generation are checked by ``accept``.
            if continued_operations(current) != generation:
                raise _LeftGenerationMoved
            return True

        settled = ledger.settle_from_collected(drive, record_id, actors + observations, accept=settlement.get("accept"), writer=writer,
                                               **({"matches": matches} if prior is not None else {}))
        if prior is not None:
            if settled is None:
                raise _LeftGenerationMoved  # the record read by this pass did not survive to the lock
            matches(settled)
        if settled is not None and (confirmed := settlement.get("confirmed_seats")):
            rest = dict(confirmed)
            seats[:] = [rest.pop(str(s.get("slot_id") or ""), s) for s in seats] + list(rest.values())
        return settled
    except Exception:
        if final:  # a final failure raises (e.g. a stamped row's START not yet retired): its duty stays owed, ``failed``
            raise
        log.warning("left review %s: its record %s stays as it was", record.get("retry_key"), record_id, exc_info=True)
        return None


def _settled_aggregate(record: Dict[str, Any]) -> str:
    """Reconcile the left wave; only its closed generation supplies the notice's revision and unknown count."""
    from ouroboros.review_continuation import continued_operations
    from ouroboros.review_ledger import seat_open
    attempt, seats, gap = _left_seats(record)
    settled = (_left_record(record) if _compacted_roster(attempt) else None) if gap else _settle_left_record(record, seats, final=False)
    whole = bool(settled and settled.get("state") == "settled" and settled.get("rows")
                 and not any(map(seat_open, settled["rows"])) and continued_operations(settled) == record.get("continued", []))
    _settle_left_attempt(record, attempt, seats, settled, quiet=not whole)  # counted completion, an adviser still running
    if whole:
        record.update(revision=settled["revision"], unknown_seats=sum(map(_seat_unknown, settled["rows"])))
    return str((settled.get("verdict") or {}).get("aggregate") or "") if whole else ""


def _settle_left_attempt(record: Dict[str, Any], attempt: Any, seats: List[Dict[str, Any]],
                         settled: Optional[Dict[str, Any]], *, quiet: bool = False, late: bool = False) -> None:
    """The attempt row, on its owner's drive, takes its record's settled seats through the shared ``settle_collected_attempt``:
    counted completion ends its review phase, a running adviser keeps custody, the whole-wave notice stays the record's. Only
    closed seats pass; a running, unsent or unknown one keeps its rejoin binding. ``quiet`` logs what the producer never needed.
    ``late``: the after-end close can release the stop-read hold; for a commit, going on over it without a reason counts."""
    from ouroboros.review_custody import _row_is_pending

    closed = [seat for seat in seats if not _row_is_pending(seat)]
    if attempt is None or not closed or late and settled is None:
        return
    from ouroboros.tools.review_change_custody import _settled_row, settle_collected_attempt

    if settled is None:  # advance only the exact held operations, with their original kinds and seats
        pending = {(kind, slot, row.get("operation_id")) for kind, slot, row in _left_rows(attempt)
                   if row.get("operation_id") and _row_is_pending(row)}
        closed = [seat for seat in closed if (seat.get("surface"), seat.get("slot_id"), seat.get("operation_id")) in pending]
        if not closed:
            return
    if not late and _settled_row(attempt, closed, settled) == attempt:
        return
    try:
        settle_collected_attempt(_left_review_root(record), attempt, closed, settled, ledger=_custody_root(record),
                                 late_commit=late and record.get("surface") == "commit", close_stop_hold=late)
    except Exception:
        if not quiet:
            raise
        log.warning("left review %s: its attempt row keeps its custody as recorded", record.get("retry_key"), exc_info=True)


# Why a held wave's author can no longer collect it, in the mark's words: what its duty's writer established
# (``review_owner_custody``: the owner's death that closed it, or the derived rule, ``_uncollected_reason``).
_UNCOLLECTED = {"task_ended": "its author's task ended", "owner_ended": "the process that bought it ended",
                "buyer_ended": "the process that bought it ended and no task holds it"}


def _keep_room_review(root, source_id, source, mark, *, with_excerpt=False, settled=False):
    """Mask the whole room publication before encoding sources or shortening words. The ledger stays independent."""
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.redaction import redact_projection
    from ouroboros.review_records import project_named_evidence

    safe = redact_projection({**mark, "source": source}).value
    exact = safe.pop("source")
    for seat in exact["seats"] if with_excerpt else ():  # each kept text under its own name
        short = str(seat.get("shown_as") or "") + " ".join(seat["raw_text"].split())
        safe["lines"].append(short if len(short) <= 400 else short[:400] + "…")

    def encode(row):
        return json.dumps(row, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")

    safe["source_ref"] = store_actor_source_bytes(root, safe["task_id"], category="context_checkpoints",
        source_id=source_id, data=encode(exact), extension="json")
    if settled and exact.get("attempt_row") is not None:
        # An attempt close changes phase/status and projects its producer's file inventory to an address.
        stable = {**exact, "attempt_row": {k: v for k, v in exact["attempt_row"].items() if k not in ("phase", "status")},
                  "seats": [project_named_evidence(seat) for seat in exact["seats"]]}
        safe["settlement_source_sha256"] = hashlib.sha256(encode(stable)).hexdigest()
    return safe


def _left_review_mark(record: Dict[str, Any], attempt: Any, seats: List[Dict[str, Any]], gap: str,
                      settled: Optional[Dict[str, Any]], *, whole: bool = False) -> Dict[str, Any]:
    """The late-review record of one left wave, composed from its attempt row and retained source. ``whole``: a saved
    transcript of its author already holds every outcome (``received_whole``), told as a fact, never a suppression."""
    from ouroboros.late_review_marks import outcome_facts, outcome_words  # D06->D15 is lazy-only
    from ouroboros.review_continuation import stop_read_publication_facts
    from ouroboros.review_seat_outcome import room_seat_words
    from ouroboros.merge_receipts import review_settlement_facts

    surface, task_id, retry_key = str(record["surface"]), str(record["task_id"]), str(record["retry_key"])
    root = record.get("canonical_root") or record["drive_root"]
    attempt_no = int(record.get("attempt") or 0)
    revision = (settled or {}).get("revision")
    original_id = str(record.get("record_id") or "")
    ledger_id = str((settled or {}).get("record_id") or original_id)
    later_binding = {"settled_record_id": ledger_id} if ledger_id != original_id else {}
    merged, room_facts, merge_words = review_settlement_facts(root, task_id, ledger_id, revision, in_room=True)
    unknown = [seat for seat in seats if not seat.get("frozen_by") and _seat_unknown(seat)]
    # The listener's count belongs to its notice; the retained settlement counts its own evidence.
    roster = (settled or {}).get("rows")
    unknown_count = (sum(map(_seat_unknown, roster)) if roster else None) if gap else len(unknown)
    source = {"kind": "left_review_settlement", "gap": gap, "seats": seats, "merged_under_record": merged,
              **room_facts, "review_revision": revision, "unknown_seats": unknown_count,
              **({"verdict": settled["verdict"]} if settled and "verdict" in settled else {}),
              "record_id": original_id, **later_binding, **{key: record.get(key) for key in ("surface", "task_id", "attempt", "retry_key",
                                                  "msg_id", "left", "reason")},
              "attempt_row": {key: getattr(attempt, key, None) for key in (
                  "repo_key", "tool_name", "attempt", "review_record_id", "pre_review_fingerprint", "phase",
                  "status", "block_reason")} if attempt is not None else None}
    named = f"attempt #{attempt_no}" if attempt_no else f"record {record.get('record_id') or retry_key[-12:]}"
    how = ("that continued after the tool returned" if surface == "skill"
           else "that its author stopped waiting for" if record.get("left") == "unwaited"
           else "that never reached its author" if record.get("left") == "unread"
           else "whose stopped seat's words had not read when it returned" if record.get("left") == "stop_read"
           else "that its author left for an addressed message")
    outcome = outcome_facts(settled)  # the same facts the mark keeps, told in the same words as the list
    if record.get("left") == "stop_read":
        outcome = stop_read_publication_facts(outcome, seats)
    # Lifecycle facts only: why its author can no longer collect it; whether a seat answered is each seat's own line.
    # The effect clause speaks of this call alone (not of merges under other records); a wave nobody collected says none.
    uncollected = record.get("left") == "uncollected"
    head = ((f"The paid {surface} review ({named}, started {record.get('started') or 'at a time not recorded'}) was still "
             f"held in review custody when {_UNCOLLECTED.get(str(record.get('reason')), _UNCOLLECTED['task_ended'])}; it "
             "is kept here for me to read. ") if uncollected
            else f"The paid {surface} review ({named}) {how}, kept here because its author's task ended. ")
    # A record-less row that recorded its own outcome (``close_recordless_attempt`` keeps it) may have formed a verdict.
    head += (f"Its record now reads {outcome_words(outcome)}" if (outcome or {}).get("verdict")
             else "No panel verdict was formed for it" if not _formed_no_record(record, attempt)
             else "No panel record was kept for it" if getattr(attempt, "status", "reviewing") != "reviewing"
             else "No panel verdict was formed for it, and none can be formed from these answers now; a new review is "
             "a new purchase")
    head += (("; " if surface == "skill" or uncollected else "; the review call itself committed or applied nothing; ")
             + (f"per-seat attempt details are unavailable ({gap}), and the saved ledger outcome is retained." if gap and (outcome or {}).get("verdict")
                else f"its record could not be read ({gap}), so every seat's outcome stays unknown." if gap else "each seat's recorded state follows."))
    if surface == "skill":
        from ouroboros.skill_candidate import is_candidate_review
        from ouroboros.review_waiting import skill_review_read_args

        args = skill_review_read_args(settled or {}) or (
            {"skill": record["skill"], "review_reference": record["review_reference"]} if record.get("skill") else {})
        # The job that would finish setup lived in the process that bought the review: an uncollected wave's is gone.
        setup = settled and not uncollected and not is_candidate_review(settled)
        head += (" " + _SKILL_SETUP if setup else "") + " " + _skill_read_instruction(args)
    if unknown:
        head += f" {len(unknown)} seat(s) have no retained outcome and stay unknown; nothing is sent again."
    receipt = ["Every outcome below was already returned to its author's saved transcript."] if whole else []
    decided = {(str(row.get("seat_id") or ""), row.get("operation_id") or ""): row for row in roster or []}

    def seat_line(seat):
        saved = decided.get((seat["slot_id"], seat.get("operation_id") or ""))
        if seat.get("frozen_by"):
            return f"- {seat.get('model') or 'reviewer'} (seat {seat['slot_id']}, before Continue; no vote): {room_seat_words(seat, None)}"
        return f"- {seat.get('model') or 'reviewer'} (seat {seat['slot_id']}): {room_seat_words(seat, saved)}"

    return _keep_room_review(root, f"left-review-{surface}-{hashlib.sha256(retry_key.encode()).hexdigest()[:16]}", source,
           {"surface": _LEFT_SURFACES.get(surface, surface), "task_id": task_id,
            "settled_at": settled.get("ts") if settled and settled.get("state") == "settled" else "",
            "publication_id": _left_publication_id(record), **room_facts, "outcome": outcome,
            "lines": [head, *receipt, *merge_words, *map(seat_line, seats)],
            "subject": {"retry_key": retry_key, "attempt": attempt_no, "record_id": original_id, **later_binding,
                        "reviewed_fingerprint": str(getattr(attempt, "pre_review_fingerprint", "") or "")}},
           settled=(settled or {}).get("state") == "settled")
