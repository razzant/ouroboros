"""The owner's Pause of a whole task tree: its durable fence and launch gate.

Owner Batch4 (5A/7A), amended 2026-10-08 (#1562, full variant): Pause fences
NEW effects of every member of one root's tree; operations already handed to an
executor finish; the member's OWN delegated runs get a concrete stop
(``external_runs`` policy ``stop_task_owned``) while reviewers that already
launched finish their same check (``review_episode``, armed only at the
attempt's actual handoff under this module's launch lock); each member parks
warm (owner wait) or as the exact same-ID pause the budget rail already writes
(``budget_pause``, reason ``owner``). Nothing here is a scheduler, a ledger or
a second pause store:

- The FENCE is one projection on the ROOT's task result (``owner_pause``),
  written by the supervisor's accept step through the task result's own
  locked read-modify-write (atomic replace), and released by the root's
  explicit Resume. Every member reads the same file: the queue's admission
  fence keeps new descendants from being admitted or assigned, and this
  durable projection is what a member that is ALREADY running consults at
  each launch handoff.
- Preparation and durable claims precede confirmed executor submission,
  serialized with Pause by a short per-root lock. No lock spans body/network
  completion. Claims and started operations are custody, not wire receipts;
  a crash never proves success. Nested/queued transports take their final gate
  when ready, and returned invocations cannot acquire a late background start.
- A member's SAFE BOUNDARY (the loop's round drain, a pre-dispatch model wait,
  a warm owner wait woken by the ``owner_pause`` mailbox control) reads the
  same fence and enters the exact pause without buying a model round.

The fence being closed is NOT the tree being Paused: the root's ``state``
turns ``paused`` only when no member of the tree still runs and every member's
own sent work (delegated runs included) has settled, an ended member's too: a
terminal result is not ended execution, and nothing parks to stop what it left
running, so the fence owns that stop (``ended_member_runs``, #2669). Reviewers
the Pause lets finish never keep it pausing (the fence lists them as
``finishing_reviews``). Until then the truthful state is ``requested``.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager, nullcontext, suppress
from dataclasses import dataclass
from contextvars import ContextVar, copy_context
import pathlib
import threading
import time
import uuid
from typing import Any, Callable, ContextManager, Dict, Iterable, Optional, Tuple

from ouroboros.store import StoreBusy, StoreError, acquisition_budget, admission_acquisition, physical_acquisition

from ouroboros.work_stop import direct_selection

log = logging.getLogger(__name__)

_TOOL_OPERATION = ContextVar("owner_pause_tool_operation", default=None)
_HANDED_TOOL = ContextVar("owner_pause_handed_tool", default=None)
_HANDED_MODEL = ContextVar("owner_pause_handed_model", default="")
# One PHYSICAL review attempt's completion allowance (``review_episode``):
# armed only by that attempt's first launch the fence admitted.
_REVIEW_EPISODE = ContextVar("owner_pause_review_episode", default=None)
_REVIEW_ADMISSION = ContextVar("owner_pause_review_admission", default=None)
# (source, reader, key) for one live batch's End or drained Stop. A nested job can keep
# just the key to match this reader in the invocation's admission context (carry_invocation).
_CALL_END = ContextVar("owner_pause_call_end", default=None)
# ``(source, function)``: what ``run_operation`` admitted, in its worker's context only (``admitted_again``).
_ADMITTED = ContextVar("owner_pause_admitted_operation", default=None)

RAIL_OWNER_PAUSE = "owner_pause"
REASON_OWNER = "owner"

FENCE_REQUESTED = "requested"
FENCE_PAUSED = "paused"
FENCE_RELEASED = "released"
CLOSED_FENCE_STATES = frozenset({FENCE_REQUESTED, FENCE_PAUSED})

# The saved pause of a member whose sent delegated work had not settled yet: a
# checkpoint exists, but the member is not cleanly Paused (never a false Paused).
SETTLEMENT_EXTERNAL_RUNNING = "external_writers_running"
SETTLEMENT_SETTLED = "settled"

NOT_STARTED_TEXT = ("⚠️ OWNER_PAUSE_NOT_STARTED: NOT STARTED — a Pause of this task tree stopped this "
                    "operation before it was launched. Nothing ran; it may be issued again after Resume.")


class OwnerPauseRefused(Exception):
    """Pause authority refused fence installation or a new launch. ``held``: a recorded Pause fenced this launch
    and nothing was submitted; an unreadable fence or another refusal is not held."""

    def __init__(self, *args: Any, held: bool = False) -> None:
        super().__init__(*args)
        self.held = bool(held)


class LaunchBusy(OwnerPauseRefused):
    """A submission lock could not be acquired. Keep the cause and its host checkpoint separate."""

    def __init__(self, reason="unknown", *, wait_kind="launch_lock_wait"):
        super().__init__("owner_launch_authority_unavailable")
        self.reason = reason
        self.wait_kind = wait_kind


# --- the durable fence --------------------------------------------------------------

_CACHE_LOCK = threading.Lock()
_CACHE: Dict[str, bool] = {}  # observed authority only, never cached control values


def _lock_path(root_drive: Any, root_task_id: str) -> pathlib.Path:
    from ouroboros.task_results import task_results_dir

    return task_results_dir(pathlib.Path(root_drive), create=True) / f"{root_task_id}.launch.lock"


def _control_projection(root_drive: Any, root_task_id: str) -> Dict[str, Any]:
    """One addressed control read; an unknown fence is never an open one."""
    from ouroboros.store_hot_facts import controls

    root_task_id = str(root_task_id or "").strip()
    if not root_task_id or root_drive in (None, ""):
        return {}
    key = f"{root_drive}:{root_task_id}"
    try:
        projection = controls(root_drive, root_task_id)
    except StoreBusy:
        raise
    except StoreError as exc:
        raise ValueError("owner_pause_authority_unreadable") from exc  # the store could not answer: unknown, never open
    if not projection:
        from ouroboros.task_result_schema import TASK_RESULT_QUARANTINE_DIR
        from ouroboros.task_results import task_results_dir

        quarantine = task_results_dir(pathlib.Path(root_drive), create=False) / TASK_RESULT_QUARANTINE_DIR
        with _CACHE_LOCK:
            prior = _CACHE.get(key)
        if prior or (quarantine / f"{root_task_id}.json").exists() or any(quarantine.glob(f"{root_task_id}.*.json")):
            raise ValueError("owner_pause_authority_missing")  # a row that was, or was refused: never an open fence
        return {}
    # Remember only that this process saw authority, preserving the missing-row
    # refusal. Current controls always come from the store or the request snapshot.
    with _CACHE_LOCK:
        _CACHE[key] = True
    return projection


def read_fence(root_drive: Any, root_task_id: str, *, _observations=None) -> Dict[str, Any]:
    """Current owner Pause; the same memo also carries admission's small sleep projection."""
    if _observations is None:
        projection = _control_projection(root_drive, root_task_id)
    else:
        if root_task_id not in _observations:
            _observations[root_task_id] = _control_projection(root_drive, root_task_id)
        projection = _observations[root_task_id]
    fence = projection.get("owner_pause") or {}
    if not isinstance(fence, dict) or (fence and fence.get("state") not in
                                       {FENCE_REQUESTED, FENCE_PAUSED, FENCE_RELEASED}):
        raise ValueError("owner_pause_authority_unreadable")
    return dict(fence)


def fence_closed(fence: Dict[str, Any]) -> bool:
    return str((fence or {}).get("state") or "") in CLOSED_FENCE_STATES


def owner_stopped(row: Any) -> bool:
    """A root whose own terminal is a recorded Stop (its cancel intent's ``cancel_origin``): Stop outranks Pause.
    It owns what remains (that intent's watchdog, the sweep a closed fence would refuse), so no Pause holds over it."""
    origin = row.get("cancel_origin") if isinstance(row, dict) else None
    return bool(isinstance(origin, dict) and origin.get("request_id") and row.get("status") == "cancelled")


def root_stopped(root_drive: Any, root_task_id: str) -> bool:
    """``owner_stopped`` of the root's stored row; unreadable is False, so the census still decides."""
    from ouroboros.task_results import load_task_result

    try:
        return owner_stopped(load_task_result(root_drive, root_task_id, strict=True))
    except Exception:
        return False


def answered_phase_work(root, task_id, row, *, txn=None):
    """An answered actor's (upkeep, review), shared by Pause and late-start publication.

    The latter sees the pointers in its write snapshot without probing a controller process.
    Neither caller reads the actor's row again to see its own pointers.
    """
    from ouroboros.post_task_checkpoint import post_task_synthesis_in_flight, post_task_synthesis_is_open
    from ouroboros.review_operation import task_has_live_review_operation
    from ouroboros.task_results import load_task_result

    def load(tid):
        if tid == task_id:
            return row
        return (txn.load(tid) if txn is not None else load_task_result(root, tid, strict=True)) or {}

    checkpoint = row.get("root_phase_checkpoint")
    upkeep = (isinstance(checkpoint, dict) and post_task_synthesis_is_open(checkpoint.get("post_task_synthesis"))
              or post_task_synthesis_in_flight(root, task_id))
    review = bool(row) and task_has_live_review_operation(root, task_id, result_loader=load,
                                                         probe_controller=txn is None)
    return upkeep, review


def pause_identity(fence: Dict[str, Any]) -> list:
    """The presses a Pause's record stands for: its fence and every request on it. A second press may join a closed
    fence; what the Pause writes there while it settles (gaps, finishing reviews, released members) is none."""
    presses = {fence.get("request_id"), *(fence.get("requests") or ())} - {None, ""}
    return [fence.get("fence_id"), sorted(presses)]


def same_pause(seen: Dict[str, Any], now: Dict[str, Any]) -> bool:
    """Whether one record, read twice, shows the same presses and no Resume of its tree between."""
    return (fence_closed(seen) == fence_closed(now) and pause_identity(seen) == pause_identity(now)
            and seen.get("resume_grant") == now.get("resume_grant"))


def asked_pause(root_drives: Iterable[Any], root_task_id: str) -> Dict[Tuple[pathlib.Path, str], Dict[str, Any]]:
    """The tree's Pause as a Resume finds it when pressed, by the record it was read from: the one reading its answer
    and every check that lifts a Pause go by. An unreadable record is left out: unknown, never open."""
    asked = {}
    for drive in dict.fromkeys(map(pathlib.Path, root_drives)):
        with suppress(Exception):
            asked[drive, root_task_id] = read_fence(drive, root_task_id)
    return asked


def paused_gap(asked: dict, task_id: str) -> Dict[str, Any]:
    """``{"membership_gaps": ...}`` the task's own still-closed Pause names in ``asked_pause``'s reading, else ``{}``:
    the fence's fact, never the episode's older notice."""
    fence = next((fence for (_drive, tree), fence in asked.items() if tree == task_id and fence_closed(fence)), {})
    gaps = fence.get("membership_gaps")
    return {"membership_gaps": dict(gaps)} if isinstance(gaps, dict) and gaps.get("count") else {}


def later_pause(asked: Optional[dict], root_drive: Any, root_task_id: str, fence: dict) -> Optional[Dict[str, Any]]:
    """The refusal of a Resume whose tree's record (``fence``, read now) holds other presses than it first saw, closed
    or lifted since, else None. Any Pause ``asked`` could not read may be newer than it. ``asked`` None: no press."""
    if asked is None:
        return None
    seen = asked.get((pathlib.Path(root_drive), root_task_id))
    if seen is None:
        return {"ok": False, "error": "owner_pause_custody_unreadable"} if fence.get("fence_id") else None
    return None if pause_identity(seen) == pause_identity(fence) else {"ok": False, "error": "selection_authority_changed"}


def root_actor(root_drive: Any, root_task_id: str, task_id: str, *, strict: bool = False) -> bool:
    """Whether ``task_id`` acts for ``root_task_id``'s whole tree (#1730).

    The root itself, or the CURRENT physical attempt its reciprocal timeout-retry
    chain ends at (``cancel_intents._validated_single_cancel_target``: typed root
    attempts, host-written forward links). A descendant, a superseded attempt or
    an unreadable chain is not; lineage ids alone grant nothing. The tree's
    fence and latch stay on the logical root; grants stay on physical rows.
    A grant issuer uses ``strict``: unreadable identity must refuse the action,
    never select member authority instead of root authority.
    """
    task_id, root_task_id = str(task_id or ""), str(root_task_id or "")
    if not task_id or not root_task_id or task_id == root_task_id:
        return bool(task_id) and task_id == root_task_id
    from ouroboros.cancel_intents import _validated_single_cancel_target
    from ouroboros.store_hot_facts import read

    try:
        row = read(root_drive, root_task_id) or {}
        if not row.get("superseded_by") and not row.get("retry_task_id"):
            return False
        return _validated_single_cancel_target(root_drive, root_task_id) == task_id
    except Exception:
        if strict:
            raise
        log.warning("Retry lineage of %s is unreadable; %s is not its root actor", root_task_id, task_id,
                    exc_info=True)
        return False


def _resume_outstanding(current: Dict[str, Any], fence: Dict[str, Any]) -> bool:
    """The physical root's unrevoked Resume grant names this logical fence.

    The fence stays closed from the grant until the resumed worker consumes it
    (``reopen_for_resume``); that grant would release whatever shares its fence.
    """
    from ouroboros.budget_pause import STATE_RESUME_GRANTED, STATE_RESUMED

    row = current.get("budget_pause") if isinstance(current.get("budget_pause"), dict) else {}
    grant = row.get("grant") if isinstance(row.get("grant"), dict) else {}
    return bool(fence.get("fence_id") and grant.get("owner_pause_fence_id") == fence["fence_id"]
                and not grant.get("revoked_at") and row.get("state") in {STATE_RESUME_GRANTED, STATE_RESUMED})


def next_fence(root_task_id, old, request_id, attribution):
    """One new launch generation, including its superseded fence and earlier request identities."""
    from ouroboros.utils import utc_now_iso

    requests = dict(old.get("requests") or {})
    if old.get("request_id"):
        requests.setdefault(old["request_id"], {"fence_id": old.get("fence_id"), "generation": old.get("generation")})
    fence = {**attribution, "fence_id": uuid.uuid4().hex, "request_id": request_id,
             "state": FENCE_REQUESTED, "requested_at": utc_now_iso(), "requested_at_ts": time.time(),
             "root_task_id": str(root_task_id), "generation": int(old.get("generation") or 0) + 1,
             **({"supersedes_fence_id": old["fence_id"]} if fence_closed(old) else {})}
    requests[request_id] = {**attribution, "fence_id": fence["fence_id"], "generation": fence["generation"]}
    return {**fence, "requests": requests}


def install_fence(root_drive: Any, root_task_id: str, *, request_id: str,
                  late_work: bool = False,
                  actor_id: str = "", by: Optional[dict] = None) -> Tuple[Dict[str, Any], bool]:
    """Close the root's fence durably; ``(fence, created)``.

    Idempotent by ``request_id`` across Resume and later Pause generations;
    every acknowledged action stays on this same root projection. A
    second press while closed names that fence, never an additional Pause,
    unless outstanding Resume authority names it or a member works under it by
    its own: then this fresh Pause gets its own fence, which neither opens. A
    retry's ``actor_id`` is revalidated under the logical launch lock; its
    physical row carries the grant, while the fence stays on the logical root. A
    terminal root refuses: a finished tree has nothing to pause — unless its
    answered task still owns late work: an open post-task checkpoint read
    under this lock (the Pause ends that upkeep at once), or a live review
    operation, live descendants or a delegated tail the caller attests (``late_work``). ``by`` is the author a press
    declared (``control_actor.pause_author``): the fence keeps its first one,
    and a press that declared nobody claims none. Raises
    ``OwnerPauseRefused`` without any write on refusal; any write failure
    propagates, so the caller never acknowledges an undurable Pause.
    """
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    from ouroboros.task_results import (
        _TRULY_TERMINAL_STATUSES, load_task_result, require_writable_task_result_schema, stamp_task_result_schema,
    )
    from ouroboros.task_store import patch_document
    from ouroboros.control_actor import control_actor, pause_author
    author = {**control_actor(), **(by or {})}
    attribution = {"by": author} if author else {}
    outcome: Dict[str, Any] = {}

    def update(current: dict) -> Optional[dict]:
        if not current:
            raise OwnerPauseRefused("root_result_missing")
        require_writable_task_result_schema(current)
        old = current.get("owner_pause") if isinstance(current.get("owner_pause"), dict) else {}
        requests = dict(old.get("requests") or {})
        if old.get("request_id"):
            requests.setdefault(old["request_id"], {
                "fence_id": old.get("fence_id"), "generation": old.get("generation")})
        prior = requests.get(request_id)
        if prior:
            replay = dict(old) if prior.get("fence_id") == old.get("fence_id") else {
                **prior, "request_id": request_id, "root_task_id": str(root_task_id),
                "state": FENCE_RELEASED}
            outcome.update(fence=replay, created=False)
            return None
        checkpoint = current.get("root_phase_checkpoint")
        late_open = isinstance(checkpoint, dict) and post_task_synthesis_is_open(checkpoint.get("post_task_synthesis"))
        if current.get("status") in _TRULY_TERMINAL_STATUSES and not (late_work or late_open):
            raise OwnerPauseRefused("task_terminal")
        if (fence_closed(old) and not old.get("observe_only") and not old.get("selected_members")
                and not _resume_outstanding(actor_current if actor_current is not None else current, old)):
            requests[request_id] = {**attribution, "fence_id": old["fence_id"], "generation": old.get("generation")}
            fence = {**old, **({} if pause_author(old)["actor"] else attribution), "requests": requests}
            outcome.update(fence=fence, created=False)
            return stamp_task_result_schema({**current, "owner_pause": fence})
        fence = next_fence(root_task_id, old, request_id, attribution)
        outcome.update(fence=fence, created=True)
        return stamp_task_result_schema({**current, "owner_pause": fence})

    from ouroboros.store import STORE_WAIT_SEC
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC

    started = time.monotonic()
    while True:
        try:
            with launch_lock(root_drive, root_task_id, wait=False), acquisition_budget(0):
                actor_current = None
                if actor_id and actor_id != root_task_id:
                    if not root_actor(root_drive, root_task_id, actor_id):
                        raise OwnerPauseRefused("retry_lineage_unverified")
                    actor_current = load_task_result(pathlib.Path(root_drive), actor_id, strict=True)
                    if not actor_current:
                        raise OwnerPauseRefused("retry_lineage_unverified")
                patch_document(pathlib.Path(root_drive), str(root_task_id), update)
            break
        except (StoreBusy, LaunchBusy) as exc:
            remaining = STORE_WAIT_SEC - (time.monotonic() - started)
            if (exc.reason != "contention" or remaining <= 0
                    or isinstance(exc, StoreBusy) and not getattr(exc, "rollback_confirmed", False)):
                raise
            # This is the owner's request, not a model turn. Its idempotent write
            # retries within the existing physical store budget, BEFORE acknowledgement.
            time.sleep(min(ACQUISITION_SLICE_SEC, remaining))
    return dict(outcome["fence"]), bool(outcome["created"])


def set_fence_state(root_drive: Any, root_task_id: str, *, fence_id: str, state: str,
                    expected_state: str = "", row_update: Any = None, **fields: Any) -> Dict[str, Any]:
    """Compare-and-set the fence's state on its own ``fence_id`` (never another Pause's).

    ``expected_state`` also binds the state its caller read: a Resume that
    released this same fence after that read refuses a stale write here.
    ``row_update`` rewrites the root's row in this same write: what stands or falls with the transition.
    A write that keeps the state keeps its date: ``requested_at`` is the press (``control_actor.pause_author``).
    """
    from ouroboros.task_results import (
        require_writable_task_result_schema, stamp_task_result_schema,
    )
    from ouroboros.utils import utc_now_iso

    written: Dict[str, Any] = {}

    def update(current: dict) -> Optional[dict]:
        require_writable_task_result_schema(current)
        old = current.get("owner_pause") if isinstance(current.get("owner_pause"), dict) else {}
        if str(old.get("fence_id") or "") != str(fence_id or ""):
            raise ValueError("owner pause fence identity changed")
        if expected_state and str(old.get("state") or "") != expected_state:
            raise ValueError("owner pause fence state changed")
        if str(old.get("state") or "") == state and not fields:
            written.update(old)
            return None
        moved = {} if str(old.get("state") or "") == state else {f"{state}_at": utc_now_iso()}
        fence = {**old, **fields, "state": state, **moved}
        written.update(fence)
        from ouroboros.pause_notices import notice_fields
        notice = (notice_fields(current, root_drive, root_task_id, fence_id, "owner", fence=fence)
                  if state == FENCE_PAUSED and old.get("state") != FENCE_PAUSED else {})
        row = {**current, **notice, "owner_pause": fence}
        return stamp_task_result_schema(row_update(row) if row_update else row)

    from ouroboros.task_store import patch_document
    patch_document(pathlib.Path(root_drive), str(root_task_id), update)
    return dict(written)


def release_fence(root_drive: Any, root_task_id: str, *, reason: str, _wake: bool = True) -> Dict[str, Any]:
    """Reopen the root's fence for an explicit Resume (a no-op when already open).

    Called where the resumed ROOT actually starts: the worker consuming its
    exact grant, or the queue selecting a never-started root. A grant revoked
    before it ran (a restart, a Stop) therefore leaves the tree fenced.
    """
    fence = read_fence(root_drive, root_task_id)
    if not fence_closed(fence):
        return fence
    released = set_fence_state(root_drive, root_task_id, fence_id=str(fence.get("fence_id") or ""),
                               state=FENCE_RELEASED, release_reason=str(reason or "owner_resume"))
    if _wake:
        from ouroboros.peer_channel_queue import wake_for_task_control

        wake_for_task_control(root_drive, task_id=root_task_id)
    return released


def _keeps_newer_hold(current, fence_id, grant=None):
    """A Pause newer than the Resume that names ``fence_id`` holds the tree: on a fence of its own, or as a press that
    joined the same one after ``grant`` (its ``owner_pause_presses``; an older grant names none) was written."""
    if not fence_id or not fence_closed(current):
        return False
    if current.get("fence_id") == fence_id:
        presses = pause_identity(current)
        return (grant or {}).get("owner_pause_presses", presses) != presses
    return current.get("supersedes_fence_id") == fence_id or bool(
        current.get("active_delegated_start") and any(
            press.get("fence_id") == fence_id for press in (current.get("requests") or {}).values()))


def recovered_start_over_latch(current, latch):
    """A recovered writer replaced this exact owner Pause before its queue latch was projected."""
    return bool(current.get("active_delegated_start") and latch and latch.get("cause") == "owner_pause"
                and current.get("fence_id") != latch.get("fence_id")
                and _keeps_newer_hold(current, latch.get("fence_id")))


def reopen_for_resume(root_drive: Any, root_task_id: str, task_id: str, *,
                      fence_id: str, grant_id: str) -> None:
    """Consume one explicit Resume's fence authority where its work starts.

    A root (or its retry's current attempt, ``root_actor``) reopens its tree; an owner-selected child of a terminal
    root opens only its own member. A press since its grant is a newer owner Pause (``_keeps_newer_hold``): the Resume
    is superseded, releases nothing, and the member parks at its next safe boundary. Any other identity change refuses.
    """
    from ouroboros.budget_pause import budget_pause_row
    if not fence_id:  # A grant minted under an open tree cannot release a later hold.
        return
    publication_gap = None
    reopened = False
    with launch_lock(root_drive, root_task_id), acquisition_budget(0):
        current = read_fence(root_drive, root_task_id)
        if _keeps_newer_hold(current, fence_id, budget_pause_row(pathlib.Path(root_drive), task_id).get("grant")):
            pass
        elif current.get("fence_id") != fence_id:
            raise ValueError("owner_pause_fence_changed")
        elif root_actor(root_drive, root_task_id, task_id):
            try:
                release_fence(root_drive, root_task_id, reason="owner_resume_consumed", _wake=False)
                reopened = True
            except StoreBusy as exc:
                publication_gap = exc
        else:
            select_member_resume(root_drive, root_task_id, task_id, fence_id=fence_id, grant_id=grant_id, _wake=False)
            reopened = True
    if publication_gap is not None:
        _finish_resume_publication(root_drive, root_task_id, task_id, fence_id, grant_id, publication_gap)
    elif reopened:
        from ouroboros.peer_channel_queue import wake_for_task_control

        wake_for_task_control(root_drive, task_id=task_id)


def _finish_resume_publication(root_drive: Any, root_task_id: str, task_id: str, fence_id: str, grant_id: str,
                               error: StoreBusy | LaunchBusy) -> None:
    """Retry only the root fence write, outside its lock.

    Nothing the Resume already started restarts here. Each try rechecks the physical actor's grant and the presses it
    names under its logical root lock; unknown rollback or the existing STORE_WAIT_SEC physical acquisition bound
    leaves the caller's hold intact; no task/review lifetime is extended.
    """
    from ouroboros.store import STORE_WAIT_SEC
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.cancel_intents import _validated_single_cancel_target, cancel_pending
    from ouroboros.task_results import load_task_result

    started = time.monotonic()
    needs_rollback = True  # The first error came from the publication writer.
    while True:
        remaining = STORE_WAIT_SEC - (time.monotonic() - started)
        if (error.reason != "contention" or remaining <= 0
                or needs_rollback and isinstance(error, StoreBusy) and not getattr(error, "rollback_confirmed", False)):
            raise error
        time.sleep(min(ACQUISITION_SLICE_SEC, remaining))
        needs_rollback = False  # Lock/authority probes below have not attempted a write.
        try:
            with launch_lock(root_drive, root_task_id, wait=False), acquisition_budget(0):
                current = read_fence(root_drive, root_task_id)
                if current.get("fence_id") != fence_id:
                    if _keeps_newer_hold(current, fence_id):
                        return  # The newer Pause keeps the original resumed work held.
                    raise OwnerPauseRefused("owner_pause_fence_changed")
                if task_id != root_task_id and _validated_single_cancel_target(root_drive, root_task_id) != task_id:
                    raise OwnerPauseRefused("root_resume_authority_changed")
                row = load_task_result(root_drive, task_id, strict=True) or {}
                grant = (row.get("budget_pause") or {}).get("grant") or {}
                if _keeps_newer_hold(current, fence_id, grant):
                    return  # A press on the logical root of a retry joins this fence: it keeps the tree held.
                if (not grant_id or grant.get("grant_id") != grant_id
                        or grant.get("owner_pause_fence_id") != fence_id or grant.get("revoked_at")):
                    raise OwnerPauseRefused("root_resume_authority_changed")
                if (any(cancel_pending(root_drive, member, strict=True) for member in {root_task_id, task_id})
                        or row.get("status") == "cancelled"):
                    raise OwnerPauseRefused("cancelled")
                needs_rollback = True
                release_fence(root_drive, root_task_id, reason="owner_resume_consumed", _wake=False)
            from ouroboros.peer_channel_queue import wake_for_task_control

            wake_for_task_control(root_drive, task_id=task_id)
            return
        except (StoreBusy, LaunchBusy) as exc:
            error = exc


@acquisition_budget(0)
def select_member_resume(root_drive: Any, root_task_id: str, task_id: str, *,
                         fence_id: str, grant_id: str, _wake: bool = True) -> None:
    """Consume one child Resume under a terminal root; keep its siblings fenced.

    Caller holds ``launch_lock``. The consumed explicit grant, root terminality
    and exact fence are checked again here; neither lineage nor a terminal
    transition grants this exception. A new Pause has no selected members.
    """
    from ouroboros.budget_pause import budget_pause_row, STATE_RESUMED
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from ouroboros.utils import utc_now_iso

    root = load_task_result(root_drive, root_task_id, strict=True) or {}
    member = load_task_result(root_drive, task_id, strict=True) or {}
    row = budget_pause_row(pathlib.Path(root_drive), task_id)
    grant = row.get("grant") or {}
    if (task_id == root_task_id or root.get("status") not in _TRULY_TERMINAL_STATUSES
            or str(member.get("root_task_id") or (member.get("metadata") or {}).get("root_task_id") or "") != root_task_id
            or row.get("state") != STATE_RESUMED or not grant_id
            or grant.get("grant_id") != grant_id or not grant.get("consumed_at")
            or grant.get("revoked_at") or grant.get("authority") != "explicit_resume"
            or not direct_selection(grant)
            or grant.get("owner_pause_fence_id") != fence_id):
        raise OwnerPauseRefused("member_resume_authority_changed")
    fence = read_fence(root_drive, root_task_id)
    if fence.get("fence_id") != fence_id or not fence_closed(fence):
        raise OwnerPauseRefused("owner_pause_fence_changed")
    selected = dict(fence.get("selected_members") or {})
    selected[task_id] = {"grant_id": grant_id, "selected_at": utc_now_iso()}
    set_fence_state(root_drive, root_task_id, fence_id=fence_id, state=fence["state"],
                    selected_members=selected)
    if _wake:
        from ouroboros.peer_channel_queue import wake_for_task_control

        wake_for_task_control(root_drive, task_id=task_id)


def consumed_member_resume(root_drive: Any, root_task_id: str, task_id: str, *, attempt: int) -> Dict[str, str]:
    """A child's consumed Resume whose worker stopped before ``reopen_for_resume``; ``{}`` otherwise.

    Read only (#1716): the member's own consumed, unrevoked grant naming this still-closed fence, from the ``attempt``
    whose saved work is resumed. A root (whose own Resume door lifts its fence), another attempt, another fence or an
    unreadable row answers ``{}``. Only the owner's held-row selection completes it, after every refusal check
    (``complete_consumed_member_resume``).
    """
    from ouroboros.budget_pause import STATE_RESUMED, budget_pause_row

    try:
        row = budget_pause_row(pathlib.Path(root_drive), task_id)
        grant, fence = row.get("grant") or {}, read_fence(root_drive, root_task_id)
    except Exception:
        return {}
    fence_id = str(grant.get("owner_pause_fence_id") or "")
    if (root_actor(root_drive, root_task_id, task_id) or row.get("state") != STATE_RESUMED
            or not grant.get("consumed_at")
            or grant.get("revoked_at") or int(row.get("task_attempt") or 0) != int(attempt)
            or not fence_id or fence.get("fence_id") != fence_id or not fence_closed(fence)
            or task_id in (fence.get("selected_members") or {})):
        return {}
    return {"fence_id": fence_id, "grant_id": str(grant.get("grant_id") or "")}


def interrupted_member_resume(root_drive: Any, root_task_id: str, task_id: str, *, attempt: int) -> Optional[bool]:
    """Whether the owner's own Resume of this member was consumed, then interrupted (read only).

    Not the owner's deliberate Pause, so Main offers the member's existing Resume (#1660): its consumed, unrevoked,
    owner-selected explicit grant from ``attempt`` names the still-closed fence of its terminal root, which has not
    selected it yet (``consumed_member_resume``) or selected it on that same grant. A newer Pause (``_keeps_newer_hold``),
    another attempt, a revoked or model grant or a live root answers False; ``None`` when a fact it needs cannot be
    read, which the census keeps as unknown. A current root retry is a root actor, never this member exception.
    The Resume itself rechecks all of it.
    """
    from ouroboros.budget_pause import STATE_RESUMED, budget_pause_row
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES

    try:
        if root_actor(root_drive, root_task_id, task_id, strict=True):
            return False
        row = budget_pause_row(pathlib.Path(root_drive), task_id)
        grant = row.get("grant") or {}
        own = bool(row.get("state") == STATE_RESUMED and int(row.get("task_attempt") or 0) == int(attempt)
                   and grant.get("grant_id") and grant.get("consumed_at") and not grant.get("revoked_at")
                   and grant.get("authority") == "explicit_resume" and direct_selection(grant))
    except Exception:
        return None
    if not own:  # the member's own facts already say no: its root is never read
        return False
    try:
        fence = read_fence(root_drive, root_task_id)
        root = _control_projection(root_drive, root_task_id)
    except Exception:
        return None
    selected = (fence.get("selected_members") or {}).get(task_id)
    return bool(root.get("status") in _TRULY_TERMINAL_STATUSES
                and fence_closed(fence) and grant.get("owner_pause_fence_id") == fence.get("fence_id")
                and not _keeps_newer_hold(fence, fence.get("fence_id"), grant)
                and (selected is None or isinstance(selected, dict) and selected.get("grant_id") == grant["grant_id"]))


def complete_consumed_member_resume(root_drive: Any, root_task_id: str, task_id: str, consumed: Dict[str, str],
                                    publish: Any, withdraw: Any, *, fence: Dict[str, Any],
                                    locked_tree: tuple[pathlib.Path, str] | None = None) -> str:
    """Release one owner-selected member on its consumed Resume's fence (``fence``, as the selection read it: a press
    that joined it since is not lifted); ``""`` or why not.

    The caller holds the queue lock, so the launch lock is never awaited: a busy tree refuses. A conditional Panic
    selection already holds its exact tree's launch lock and passes its scope. The queue selection is published first
    (``publish``), while this member's launch is still fenced, so a failed snapshot leaves the fence untouched; then
    ``select_member_resume`` re-checks the grant and fence and releases the member. A failed release withdraws the
    selection; a process lost in between leaves the member fenced, so nothing starts, and restore treats the row like
    any other selected, undispatched one.
    """
    try:
        with (nullcontext() if locked_tree == (pathlib.Path(root_drive), root_task_id)
              else launch_lock(root_drive, root_task_id, wait=False)):
            if not same_pause(fence, read_fence(root_drive, root_task_id)):
                return "owner_pause_fence_changed"
            if not publish():
                return "snapshot_not_persisted"
            try:
                select_member_resume(root_drive, root_task_id, task_id, fence_id=consumed["fence_id"],
                                     grant_id=consumed["grant_id"], _wake=False)
            except Exception:
                withdraw()
                raise
    except Exception as exc:
        log.warning("Consumed Resume of %s was not completed; its fence stays closed", task_id, exc_info=True)
        return "owner_pause_custody_unreadable" if isinstance(exc, StoreBusy) else f"{type(exc).__name__}: {exc!s:.200}"
    from ouroboros.peer_channel_queue import wake_for_task_control

    wake_for_task_control(root_drive, task_id=task_id)
    return ""


# --- member side: the gate every launch family shares ----------------------------------

def admit_delegated_start(drive_root: Any, payload: Dict[str, Any], *,
                          request_write_scope: Callable[[], ContextManager[Callable[[], None]]] | None = None) -> bool:
    """Bind billing and register START_REQUESTED before releasing launch admission.

    This is custody, not an observation of transport bytes. A crash after the
    claim must be reconciled using its existing idempotency key. The assignment's write
    scope yields a callback for proof about publication, not preparation or admission.
    """
    from types import SimpleNamespace
    from ouroboros._usage_wait import retry_presend
    from ouroboros.delegate_custody import emit, START_REQUESTED
    from ouroboros.delegate_custody_current import defer_outbox
    from ouroboros.model_wait import current_model_wait
    from ouroboros.usage_admission import task_billing_fields
    from ouroboros.utils import utc_now_iso

    source = SimpleNamespace(drive_root=drive_root, task_id=str(payload.get("task_id") or ""),
                             root_task_id=str(payload.get("root_task_id") or payload.get("task_id") or ""))
    # START custody is this session's paid admission and its late receipt's bucket: an
    # unestablished authority raises typed here, before any row or POST (owner 2026-10-14).
    # A host operation its caller bound explicitly as non-task (no task lineage) is its own
    # uncapped group on the global axis, exactly as its reservations are; never a prefix guess.
    from ouroboros.usage_accounting import current_usage_scope
    bound = current_usage_scope()
    if not source.root_task_id:  # no task identity at all: an unattributed host start, no group to guess
        binding = {}
    elif bound is not None and bound.non_task_operation is True and str(bound.root_task_id or "") == source.root_task_id:
        binding = {"billing_group_id": source.root_task_id, "billing_group_limit_usd": None}
    else:
        binding = task_billing_fields({"id": source.task_id}, source.root_task_id, None, drive_root)
    payload = {"ts": utc_now_iso(), "event_id": uuid.uuid4().hex, **payload}
    payload["billing_group"] = {k: v for k, v in binding.items() if k.startswith("billing_group_")}
    retrying = False

    def claim_once():
        nonlocal retrying
        owner = current_model_wait()
        if retrying and owner is not None:
            reason = owner.control_reason()
            if reason:
                from ouroboros.llm_attempt import PhysicalDispatchInterrupted
                raise PhysicalDispatchInterrupted(reason)
        retrying = True
        with launch_admission(source, wait=False), (
            request_write_scope() if request_write_scope is not None else nullcontext()
        ) as unwritten:
            if unwritten is not None:
                return emit(drive_root, START_REQUESTED, payload, propagate_contention=True, on_unwritten=unwritten)
            return emit(drive_root, START_REQUESTED, payload, propagate_contention=True)

    with defer_outbox():  # Drain outside the launch fence, and outside the proven-unsent retry.
        return retry_presend(claim_once, check=False)


def _member_coordinates(source: Any) -> Tuple[str, str, str]:
    """``(root_drive, root_task_id, task_id)`` of a tool context or usage scope."""
    if getattr(source, "non_task_operation", False) is True:
        return "", "", ""
    meta = getattr(source, "task_metadata", None)
    meta = meta if isinstance(meta, dict) else {}
    task_id = str(getattr(source, "task_id", "") or "")
    root_task_id = str(meta.get("root_task_id") or getattr(source, "root_task_id", "") or task_id)
    root_drive = (meta.get("budget_drive_root") or getattr(source, "budget_drive_root", None)
                  or getattr(source, "drive_root", None) or "")
    return str(root_drive or ""), root_task_id, task_id


def awaits_tree_selection(fence: dict, task_id: str, root_task_id: str) -> bool:
    """An explicitly resumed terminal tree selects each child, including retained warm stacks."""
    grant = fence.get("resume_grant") or {}
    return bool(fence.get("state") == FENCE_RELEASED and grant.get("tree_only")
                and not grant.get("revoked_at") and task_id != root_task_id
                and task_id in (fence.get("warm_members") or ()) and task_id not in (fence.get("selected_members") or {}))


def member_fence(source: Any, *, _observations=None) -> Dict[str, Any]:
    """Read the shared fence strictly: unreadable authority refuses new effects."""
    root_drive, root_task_id, _task_id = _member_coordinates(source)
    if not root_drive or not root_task_id:
        return {}
    marker = _REVIEW_EPISODE.get()
    if (isinstance(marker, dict) and marker.get("root_task_id") == root_task_id
            and marker.get("pause_before_launch")):
        # The author detached before this slot's first handoff. Its preparation
        # may still unwind after Resume, but that does not authorize a late send.
        return {"state": FENCE_REQUESTED, "reason": "owner_pause_before_review_launch"}
    try:
        from ouroboros.model_wait import current_model_wait
        owner = current_model_wait()
        required = getattr(source, "task_lifecycle_bound", False) or (
            owner is not None and owner.task_id == _task_id)
        observations = _observations if _observations is not None else {}
        fence = read_fence(root_drive, root_task_id, _observations=observations)
        if required and not observations[root_task_id].get("present"):
            raise ValueError("owner_pause_authority_missing")
    except StoreBusy:
        raise
    except Exception:
        log.warning("Owner pause authority unreadable for %s", root_task_id, exc_info=True)
        return {"state": "unknown", "reason": "owner_pause_authority_unreadable"}
    if fence_closed(fence) and _task_id in (fence.get("selected_members") or {}):
        return {}  # One consumed owner Resume, bound to this fence generation.
    if fence_closed(fence) and _episode_dispatched_before(fence, root_task_id):
        return {}  # The already-started review episode finishes its own check.
    if awaits_tree_selection(fence, _task_id, root_task_id):
        return {**fence, "state": FENCE_PAUSED, "awaiting_selection": True}
    return fence if fence_closed(fence) else {}


def wait_member_fence(source: Any) -> Dict[str, Any]:
    """Read at the member's safe boundary, retaining its stack through contention.

    Only this pure observation repeats, outside queue, launch and money locks.
    A busy store proves neither an open fence nor an accepted Pause. The usual
    reader still owns unknown authority; supervisor/launch callers do not wait.
    """
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.budget_pause import _HOLD_POLL_SEC, _hold_control_reason, _publish_hold
    from ouroboros.model_wait import ModelWaitInterrupted

    started, episode_id, entered = time.monotonic(), uuid.uuid4().hex, False

    def publish(phase):
        detail = "Waiting for control storage" if phase == "entered" else "Control storage wait ended"
        _publish_hold(source, {
            "checkpoint_kind": "control_store_wait", "state": "waiting" if phase == "entered" else "ended",
            "hold_reason": "control_store_contention", "phase": phase, "episode_id": episode_id,
            "elapsed_sec": time.monotonic() - started, "detail": detail, "content": detail,
            "text": detail, "role": "system", "system_type": "task_checkpoint",
        })

    try:
        while True:
            try:
                with acquisition_budget(ACQUISITION_SLICE_SEC):
                    return member_fence(source)
            except StoreBusy as exc:
                if exc.reason != "contention" or getattr(exc, "rollback_confirmed", None) is False:
                    raise
                control = _hold_control_reason(source)
                if control:
                    raise ModelWaitInterrupted(control) from exc
                if not entered:
                    entered = True
                    publish("entered")
                time.sleep(_HOLD_POLL_SEC)
    finally:
        if entered:
            publish("ended")


@contextmanager
def review_episode(root_task_id: str, operation: Any = None):
    """Bind ONE physical review attempt's Pause exception to this context (owner 2026-10-08).

    The owner's full variant: a reviewer that already started finishes the
    SAME check while its author is paused — its further model rounds,
    inspections and run starts — but nothing new starts. The marker yielded
    here is armed only by this attempt's first ACTUAL physical handoff: the
    exact model sender handed to its executor (``submit_model``), or an
    operation submitted at its final start point (``operation_start``: the
    delegated run's POST, a process start, a tool executor) — each still under
    the root's launch lock that admitted it with the fence OPEN. Registering
    an operation, a ``START_REQUESTED`` row (the POST still meets the fence), a
    noted dispatch, a preparation, a capacity probe or a ledger transition is
    no authority. A Pause accepted later has
    a newer generation, so the armed attempt alone passes it; an attempt that
    had not launched when the Pause landed is refused at $0 like any other
    launch. The author's own context never carries a marker: its tools, sends,
    commit, apply and publication stay refused.
    """
    marker = {"root_task_id": str(root_task_id or ""), "operation": operation, "armed_generation": None}
    token = _REVIEW_EPISODE.set(marker)
    try:
        yield marker
    finally:
        _REVIEW_EPISODE.reset(token)


def episode_armed(marker: Any) -> bool:
    """Whether this physical review attempt launched before any later Pause."""
    return isinstance(marker, dict) and marker.get("armed_generation") is not None


def remember_review_launch_fence(source: Any) -> None:
    """Fence slow review preparation across Pause/Resume when no author wait pinned a generation.

    Remember the generation of the deciding member only. The short admission reads controls but does not
    arm the episode or hold any lock while the reader prepares its subject.
    """
    marker = _REVIEW_EPISODE.get()
    if not isinstance(marker, dict) or episode_armed(marker) or marker.get("author_launch_fence"):
        return
    with launch_admission(source):
        _remember_admitted_review_fence(source)


def _remember_admitted_review_fence(source: Any) -> None:
    marker, admission = _REVIEW_EPISODE.get(), _REVIEW_ADMISSION.get()
    if admission is not None and not marker.get("author_launch_fence"):
        marker["author_launch_fence"] = (_member_coordinates(source), admission["generation"], False)


def _episode_dispatched_before(fence: Dict[str, Any], root_task_id: str) -> bool:
    marker = _REVIEW_EPISODE.get()
    if (not episode_armed(marker) or marker.get("root_task_id") != str(root_task_id or "")
            or getattr(marker.get("operation"), "closed", False)):
        return False
    try:
        return int(marker["armed_generation"]) < int(fence.get("generation") or 0)
    except (TypeError, ValueError):
        return False


def arm_review_episode(source: Any) -> None:
    """Call INSIDE ``launch_admission`` right after the actual handoff succeeded:
    the fence admitted it under the same launch lock, so this attempt's episode
    began before any Pause that lock has not yet let in. Arms once."""
    root_drive, root_task_id, _task_id = _member_coordinates(source)
    marker = _REVIEW_EPISODE.get()
    if not isinstance(marker, dict) or episode_armed(marker) or marker.get("root_task_id") != str(root_task_id or ""):
        return
    admitted = _REVIEW_ADMISSION.get()
    if (not isinstance(admitted, dict) or admitted.get("root_drive") != root_drive
            or admitted.get("root_task_id") != root_task_id):
        return
    # The store was read before submission under the same launch lock. A busy
    # post-send read must neither erase this started episode nor invite a retry.
    marker["armed_generation"] = admitted["generation"]


def scope_fence() -> Dict[str, Any]:
    """The closed fence over the model send bound to this execution context."""
    try:
        from ouroboros.usage_accounting import current_usage_scope

        scope = current_usage_scope()
    except Exception:
        return {}
    if scope is None or not str(getattr(scope, "task_id", "") or ""):
        return {}
    return member_fence(scope)


@contextmanager
def launch_lock(root_drive: Any, root_task_id: str, *, wait: bool = True):
    """Serialize local admission; ``wait=False`` never waits under a queue lock."""
    from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

    if not root_drive or not root_task_id:
        yield
        return
    path = _lock_path(root_drive, root_task_id)
    outcome = {}
    fd = acquire_exclusive_file_lock(path, owner_aware_stale=True, outcome=outcome,
                                     **({} if wait else {"timeout_sec": 0.0}))
    if fd is None:
        raise LaunchBusy(outcome.get("reason", "unknown"))
    try:
        yield
    finally:
        release_exclusive_file_lock(path, fd)


def _validate_launch(source: Any, root_resume=None):
    root_drive, root_id, task_id = _member_coordinates(source)
    observations = {}
    fence = member_fence(source, _observations=observations)
    marker = _REVIEW_EPISODE.get()
    unarmed = isinstance(marker, dict) and marker.get("root_task_id") == root_id and not episode_armed(marker)
    def controls(member_id):
        if member_id not in observations:
            observations[member_id] = _control_projection(root_drive, member_id)
        return observations[member_id]
    if fence:
        from ouroboros.budget_pause import STATE_RESUME_GRANTED

        allowed = False
        if root_resume and fence_closed(fence):
            row = controls(task_id).get("budget_pause") or {}
            grant = row.get("grant") or {}
            root_allowed = root_actor(root_drive, root_id, task_id)
            if not root_allowed and direct_selection(grant):
                from ouroboros.task_results import _TRULY_TERMINAL_STATUSES
                root_allowed = controls(root_id).get("status") in _TRULY_TERMINAL_STATUSES
            allowed = bool(row.get("state") == STATE_RESUME_GRANTED
                and root_allowed
                and (grant.get("owner_pause_fence_id") or row.get("owner_fence_id")) == fence.get("fence_id")
                and row.get("pause_id") == root_resume.get("pause_id")
                and grant.get("grant_id") == root_resume.get("grant_id")
                and grant.get("authority") == "explicit_resume"
                and not grant.get("revoked_at") and not grant.get("consumed_at"))
        if not allowed:  # only a positively read Pause holds; an unreadable fence stays a plain refusal
            if unarmed and fence_closed(fence):
                marker["pause_before_launch"] = True
                raise OwnerPauseRefused("owner_pause_before_review_launch", held=True)
            raise OwnerPauseRefused(str(fence.get("reason") or "owner_pause"), held=fence_closed(fence))
    from ouroboros.budget_pause import STATE_PAUSING, STATE_PAUSED, STATE_RESUME_GRANTED

    if root_drive and task_id:
        # Only a task's own sleep fences its launches, until its own grant starts it. A sleep is its
        # actor's wait: a sleeping root fences no member (owner Pause, money and Stop keep their gates).
        try:
            row = controls(task_id).get("budget_pause") or {}
        except StoreBusy:
            raise
        except Exception as exc:
            raise OwnerPauseRefused("model_sleep_authority_unreadable") from exc
        grant = row.get("grant") or {}
        if (row.get("reason") == "sleep" and row.get("state") in {STATE_PAUSING, STATE_PAUSED, STATE_RESUME_GRANTED}
                and not (root_resume and row.get("state") == STATE_RESUME_GRANTED
                         and row.get("pause_id") == root_resume.get("pause_id")
                         and grant.get("grant_id") == root_resume.get("grant_id")
                         and not grant.get("revoked_at") and not grant.get("consumed_at"))):
            raise OwnerPauseRefused("model_sleep")

    current = observations.get(root_id, {})
    if unarmed:
        bound_source, generation, held = marker.get("author_launch_fence") or (None, 0, False)
        if bound_source == (root_drive, root_id, task_id):
            current_generation = int((current.get("owner_pause") or {}).get("generation") or 0)
            # A successful read of generation zero cannot hide an intervening Pause. A released
            # newer fence cannot tell when it advanced if the original read failed.
            if generation is None and current_generation:
                raise OwnerPauseRefused("owner_pause_generation_unreadable")
            if held or (generation is not None and current_generation > generation):
                marker["pause_before_launch"] = True
                raise OwnerPauseRefused("owner_pause_before_review_launch", held=True)
    return current


@contextmanager
def launch_admission(source: Any, *, root_resume: Optional[Dict[str, Any]] = None, wait: bool = True,
                     dispatch: bool = False, before_lock: Callable[[], None] | None = None):
    """Validate and submit under Pause exclusion; contention waits only BEFORE yielding.

    A read-only ``before_lock`` check runs before each lock attempt, including after contention.
    Money/queue holders pass wait=False and unwind to their existing retry owner.
    The yielded operation is never replayed by this context manager. ``dispatch``: the
    submission starts its own invocation's effect, so the caller's controls are read in
    this same transaction, and a contended read waits with it, its lock released. Read and
    waits keep the bounds the invocation inherited, not a tool's soft wait envelope; the lock,
    its stack and the retry stay in this context.
    """
    from ouroboros.model_wait import current_model_wait
    from ouroboros._usage_wait import retry_presend
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    root_drive, root_id, task_id = _member_coordinates(source)
    caller = _caller_context(source) if dispatch else None
    def enter():
        owner = current_model_wait()
        if owner is not None and owner.task_id == task_id and owner.closed:
            raise OwnerPauseRefused("operation_already_returned")
        if before_lock is not None:
            before_lock()
        stack = ExitStack()
        review_admission = None
        try:
            stack.enter_context(launch_lock(root_drive, root_id, wait=False))
            with admission_acquisition():
                controls = _validate_launch(source, root_resume)
                if dispatch and caller is not None:
                    caller.copy().run(require_tool_dispatch, source)
                elif dispatch:
                    require_tool_dispatch(source)
                marker = _REVIEW_EPISODE.get()
                if (isinstance(marker, dict) and not episode_armed(marker)
                        and marker.get("root_task_id") == root_id):
                    review_admission = {"root_drive": root_drive, "root_task_id": root_id,
                        "generation": int((controls.get("owner_pause") or {}).get("generation") or 0)}
        except BaseException:
            stack.close()
            raise
        return stack, review_admission
    # A successful retry returns the still-held launch lock. Publish the wait's
    # end only after submission and unlock; diagnostics must not delay that gate.
    with ExitStack() as wait_reports:
        try:
            stack, admitted = (retry_presend(enter, check=False, controls=caller,
                                            defer_wait_close=wait_reports) if wait else enter())
        except PhysicalDispatchInterrupted as refused:
            if dispatch:
                _start_phase(refused, source)
            raise
        with stack, admission_acquisition():
            token = _REVIEW_ADMISSION.set(admitted)
            try:
                yield
            finally:
                _REVIEW_ADMISSION.reset(token)


def tree_member_results(root_drive: Any, root_task_id: str, *, linked: Iterable[str] = (),
                        known: Optional[Dict[str, tuple]] = None) -> Any:
    """Select complete retained membership, then strictly read its authority.

    ``task_store.tree_facts`` selects the tree (``linked``: ids the caller's own queue,
    custody or model-request sources tie to it) and names the rows it could not read. A
    member whose strict read refuses or no longer finds its own record joins them as linked:
    it holds this tree while the others still answer. An unavailable store refuses the census.
    Selection never supplies live status or custody. ``known``: ``{task_id: (signature, row)}``, rows
    the caller's earlier census admitted for this tree, each read at or after that store signature
    (``tree_census``). An offered member is confirmed by its signature read after every strict read
    of this census: still that one, its row is returned as given (unchecked, in the caller's own
    projection) as if read last, not decoded again; moved, it is read, and the rest are confirmed
    again. Returns a ``TreeCensus``.
    """
    from ouroboros.store_hot_facts import lineage_root
    from ouroboros.task_results import load_task_result
    from ouroboros.task_store import TreeCensus, signatures, tree_facts

    try:
        census = tree_facts(root_drive, root_task_id, linked=linked)
    except StoreBusy:
        raise
    except StoreError as exc:
        raise ValueError("tree_membership_unreadable") from exc
    members, unresolved = {}, dict(census.unresolved)

    def strict(task_id: str) -> None:
        try:
            row = load_task_result(root_drive, task_id, strict=True)
        except StoreError:
            raise
        except (ValueError, TypeError, AttributeError, KeyError, RecursionError):
            unresolved[task_id] = {"reason": "record_unreadable", "linked": True}
            return
        if row is None:  # its row without the body that answers for it (or gone since): it alone is unknown
            unresolved[task_id] = {"reason": "body_missing", "linked": True}
            return
        if lineage_root(row) == root_task_id:
            members[task_id] = row

    pending = [task_id for task_id in census.members if known and task_id in known]
    for task_id in [task_id for task_id in census.members if task_id not in set(pending)]:
        strict(task_id)
    while pending:  # each pass confirms the offered rows after every strict read so far, or reads what moved
        standing = signatures(root_drive, pending)
        moved = [task_id for task_id in pending if standing.get(task_id) != known[task_id][0]]
        if not moved:
            members.update((task_id, known[task_id][1]) for task_id in pending)
            break
        for task_id in moved:
            strict(task_id)
        pending = [task_id for task_id in pending if task_id not in set(moved)]
    members = {task_id: members[task_id] for task_id in census.members if task_id in members}
    return TreeCensus(members, dict(sorted(unresolved.items())))


def tree_model_requests(root_drive: Any, root_task_id: str, *, attempt_ids: Optional[Iterable[str]] = None) -> list:
    """Full open model rows, including abandoned claims for an addressed owner decision."""
    from json import dumps

    from ouroboros import usage_store

    with usage_store.read(root_drive) as txn:
        root_id = str(root_task_id)
        captured = (txn.open_attempt_rows(root_task_id=root_id) if attempt_ids is None else
                    txn.attempt_rows(f"{usage_store._OPEN_PREDICATE} AND root_task_id=? "
                                     "AND attempt_id IN (SELECT value FROM json_each(?))",
                                     (root_id, dumps(sorted(attempt_ids)))))
    return usage_store.decode_attempts(captured)


def tree_model_custody(root_drive: Any, root_task_id: str, *, include_handoffs: bool = True) -> tuple[set[str], list]:
    """One money snapshot: all open member links, with full rows only for possible answer handoffs.

    Reserved and abandoned rows can tie damaged task records to the tree even when
    they are not answer handoffs. Sleep needs only the links, not the send payloads.
    """
    from ouroboros import _usage_open_sets, usage_store

    root_id = str(root_task_id)
    with usage_store.read(root_drive) as txn:
        links = _usage_open_sets.linked_tasks(txn.conn, root_id)
        requests = txn.handoff_attempt_rows((root_id,)) if include_handoffs else None
    members = {_usage_open_sets.task_key(task_id, extra) for task_id, extra in links.tuples()} - {""}
    return members, usage_store.decode_attempts(requests) if requests is not None else []


class ModelHandoffDataError(ValueError):
    """A selection to split. Only a successful single-root capture whose rows fail to decode covers its revision."""

    def __init__(self, *args, covered: bool = False):
        super().__init__(*args)
        self.revision_covered = covered


def trees_model_requests(root_drive: Any, root_task_ids: Iterable[str], *, allow_stale: bool = False) -> Dict[str, list]:
    """The model requests still awaiting an answer (dispatched, unresolved) of many roots in ONE read: the
    handoffs a display names over every paused tree, one transaction, not one per tree. Admission adds
    the links in ``tree_model_custody``. The roster keeps its ordinary read. A display opts into
    ``allow_stale``: pending history is unavailable, never imported here. Raises on failure: unknown, never none."""
    import sqlite3

    from ouroboros import usage_store
    from ouroboros.store_capture import can_split_capture

    roots = sorted({str(root) for root in root_task_ids})
    with usage_store.read(root_drive, allow_stale=allow_stale) as txn:
        try:
            captured = txn.handoff_attempt_rows(roots)
        except sqlite3.DataError as exc:
            if not can_split_capture(txn.conn, exc):
                raise
            # A connection's size limit can prevent capture without proving anything about the stored rows.
            raise ModelHandoffDataError(str(exc)) from exc
    try:
        attempts = usage_store.decode_attempts(captured)
    except (ValueError, TypeError, AttributeError, RecursionError) as exc:
        # Valid JSON can still have the wrong shape, a bad number or excessive nesting.
        raise ModelHandoffDataError(str(exc), covered=len(roots) == 1) from exc
    grouped: Dict[str, list] = {root: [] for root in roots}
    for attempt in attempts:
        grouped.setdefault(str(attempt.get("root_task_id") or ""), []).append(attempt)
    return grouped


@contextmanager
def tool_handoff(source: Any, name: str):
    """Bind one actual invocation; its existing future owns local completion.

    A directly called registry without that owner keeps the durable fallback.
    Merely entering registry preparation is never an ordinary handler handoff.
    """
    from ouroboros.tool_custody import invocation_outcome, retain_invocation, settle_invocation
    from ouroboros._usage_wait import retry_presend
    from ouroboros.model_wait import ModelWaitInterrupted

    inherited = _TOOL_OPERATION.get()
    outcome = (inherited[2] if inherited and inherited[0] is source and inherited[1] == name
               and not inherited[2].get("registry_entered") else invocation_outcome(source, name))
    outcome["registry_entered"] = True
    token = _TOOL_OPERATION.set((source, name, outcome))
    root_drive, root_id, task_id = _member_coordinates(source)
    refusal = None
    interruption = None
    try:
        handed = _HANDED_TOOL.get()
        with _CACHE_LOCK:
            outcome["handed"] = bool(handed and handed["invocation"] == (id(source), name) and not handed["claimed"])
            if outcome["handed"]:
                handed["claimed"] = True
        if not outcome.get("memory_owned") and root_drive and task_id:
            def claim_once():
                from ouroboros.model_wait import current_model_wait
                owner = current_model_wait()
                if owner is not None and owner.task_id == task_id and owner.closed:
                    raise OwnerPauseRefused("operation_already_returned")
                with (launch_lock(root_drive, root_id, wait=False) if outcome["handed"]
                      else launch_admission(source, wait=False)):
                    retain_invocation(outcome)
            retry_presend(claim_once, check=False)
        yield outcome
    except (OwnerPauseRefused, StoreError) as exc:
        refusal = exc
        raise
    except ModelWaitInterrupted as exc:  # the invocation's own model wait (its Safety check, say) ended it here
        interruption = exc
        raise
    finally:
        with outcome["phase_lock"]:
            outcome["closed"], outcome["admission_context"] = True, None
            ended = refusal if refusal is not None else interruption
            if ended is not None:
                # Snapshot with closure, not before a competing admitted start.
                ended.invocation_not_started = outcome.get("not_started") is True
        _TOOL_OPERATION.reset(token)
        if outcome.get("future_row") is None:
            settle_invocation(outcome)


def current_tool_operation(source: Any, name: str) -> str:
    """Exact synchronous invocation identity, never an exemption by tool name."""
    active = _TOOL_OPERATION.get()
    return str(active[2].get("operation_id") or "") if active and active[0] is source and active[1] == name else ""


def record_mcp_call_returned(name: str) -> None:
    """This invocation's MCP runner ended: its ``asyncio.run`` returned or raised after loop
    shutdown. Only that runner records it, also after a timeout closed the call (a nested
    runner holds the invocation until then), never result text or provider meta. It settles
    this local claim alone, not its remote duty, other processes, runs or money."""
    active = _TOOL_OPERATION.get()
    if active and active[1] == name:
        active[2]["mcp_call_returned"] = True


@contextmanager
def operation_start(source: Any = None, *, arm_review: bool = True, wait: bool = True,
                    before_lock: Callable[[], None] | None = None):
    """Final local operation-start point after preparation, serialized with Pause.

    Hold only across the local submission (for example Popen), never its wait.
    Preparation must finish first; ``before_lock`` rechecks a prepared fact
    before each admission attempt. A nested start refused here proves no effect
    for that submission, not for an earlier start in the same invocation.
    """
    active = _TOOL_OPERATION.get()
    source = source if source is not None else (active[0] if active else None)
    own = bool(active and active[0] is source)
    with launch_admission(source, dispatch=own, wait=wait, before_lock=before_lock):
        if own:
            _mark_tool_start(active[2])
        yield
        if arm_review:
            arm_review_episode(source)  # the submission inside succeeded under this same lock
        else:
            _remember_admitted_review_fence(source)  # claim work has not sent the seat's first model request


def _mark_tool_start(outcome: dict) -> None:
    """Order admission against closure; never hold this lock across I/O.

    Called after root admission. The durable RLock remains independent: taking
    it here could make Pause wait for another thread's custody write.
    """
    with outcome["phase_lock"]:
        if outcome.get("closed"):
            raise OwnerPauseRefused("operation_already_returned")
        outcome["not_started"] = False


def submit_tool(source: Any, name: str, submit: Any, function: Any, *args: Any):
    """Hand one invocation to its existing sticky executor under Pause exclusion."""
    with launch_admission(source):
        with physical_acquisition():
            context = copy_context()
            context.run(_HANDED_TOOL.set, {"invocation": (id(source), name), "claimed": False})
            handed = submit(context.run, function, *args)
        arm_review_episode(source)
        return handed


@dataclass(frozen=True)
class CheckedSubmission:
    """An operation with a custody decision held only across its executor handoff.

    ``admission`` is entered before Pause admission and holds its own lock outside the launch lock.
    """
    function: Any
    admission: Any
    defer_review_arm: bool = False  # a claim issue is preparation, not the seat's launch

    def __call__(self, *args, **kwargs):
        return self.function(*args, **kwargs)

    @contextmanager
    def handoff(self):
        released = threading.Event()

        def run(*args, **kwargs):
            released.wait()
            return self.function(*args, **kwargs)

        try:
            yield run
        finally:
            released.set()  # Even an immediately scheduled worker starts I/O after both locks exit.


def run_operation(source: Any, function: Any, /, *args: Any, **kwargs: Any):
    """Submit an opaque synchronous call; join outside the short launch lock.

    The forwarders' own parameters are positional-only: every keyword, such as
    a tool argument named ``source`` or ``function``, belongs to the callee.

    The worker owns only this call. Its copied context does not authorize any
    nested process, model or delegated submission after a subsequent Pause.
    """
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="operation") as executor:
        checked = isinstance(function, CheckedSubmission)
        handoff = function.handoff() if checked else nullcontext(function)
        admission = function.admission() if checked else nullcontext()
        # A checked submission's actor lock precedes the root's launch lock, as in every START claim.
        launch = operation_start(source, arm_review=False) if checked and function.defer_review_arm else operation_start(source)
        with handoff as submitted, admission, launch:
            with physical_acquisition():
                context = copy_context()
                context.run(_ADMITTED.set, (source, function))
                future = executor.submit(context.run, submitted, *args, **kwargs)
        return future.result()


def admitted_again(*, create: bool = False, before_admission: Optional[Callable[[], None]] = None,
                    before_arm: Optional[Callable[[], None]] = None, wait_observation: Optional[ExitStack] = None) -> None:
    """Pass again, at a later effect of the operation this worker runs, the admission ``run_operation`` gave its
    submission: a ``CheckedSubmission``'s custody decision, then the launch admission, both released before that
    effect. Only the creating egress can arm a claimed review episode. For a paid create,
    ``before_admission`` rechecks money off locks on every attempt; ``before_arm`` checks current
    controls and clocks under a try-held wait-owner lock. ``wait_observation`` publishes the end after the caller's
    handoff. No transport or paid stamp belongs to this retry."""
    admitted = _ADMITTED.get()
    if admitted is None:
        raise OwnerPauseRefused("engine_claim_launch_unproven")
    source, function = admitted
    wait = before_admission is None
    caller = _caller_context(source)

    def attempt():
        with ExitStack() as admission:
            if before_admission is not None:
                from ouroboros.model_wait import current_model_wait

                with physical_acquisition():
                    before_admission()  # Exact claim/source and money reads use their ordinary off-lock policy.
                # The registered dispatch check runs in the captured caller context; its owner can differ from
                # this worker's (e.g. a review operation). Neither clock may stall admission after the money read.
                caller_owner = caller.copy().run(current_model_wait) if caller is not None else None
                for owner in dict.fromkeys((current_model_wait(), caller_owner)):
                    if owner is not None:
                        if not owner.lock.acquire(blocking=False):
                            raise LaunchBusy("contention", wait_kind="model_control_wait")
                        admission.callback(owner.lock.release)
            if isinstance(function, CheckedSubmission):
                admission.enter_context(function.admission(**({} if wait else {"wait": False})))
            admission.enter_context(operation_start(source, arm_review=create, wait=wait))
            if before_arm is not None:
                before_arm()

    if wait:
        attempt()
        return

    from ouroboros._usage_wait import retry_presend
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    try:
        retry_presend(attempt, check=False, controls=caller, defer_wait_close=wait_observation)
    except PhysicalDispatchInterrupted as refused:
        _start_phase(refused, source)
        raise


@contextmanager
def call_end_reader(source: Any, reader: Any):
    """Bind a live call's End/drained-Stop ``reader`` to the work its batch starts from this context.

    Each invocation of the batch takes its caller context and its worker context as copies of this
    one, and so do their nested runners: the reader lives exactly as long as that work, so a worker
    the batch stopped waiting for still reads its own call at every later gate. ``source`` itself
    never holds it, so work started elsewhere, ordinary or another call's, cannot inherit it.
    """
    token = _CALL_END.set((source, reader, object()))
    try:
        yield
    finally:
        _CALL_END.reset(token)


def require_tool_dispatch(source: Any) -> None:
    """Read caller controls at an effect boundary, without claiming its custody ended.

    Its strict read may meet a contended store, so it runs only inside a transaction its
    retry owner repeats: ``launch_admission(dispatch=True)``, ``run_tool_handler`` or
    ``admit_tool_dispatch``. An earlier local handoff stays started even when this later
    submission is refused. A live call's End is read from the context its batch bound
    (``call_end_reader``), the invocation's captured caller context and its worker alike.
    """
    from ouroboros.model_wait import current_model_wait, dispatch_deadline_remaining_sec
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    owner = current_model_wait()
    bound = _CALL_END.get()
    reader = bound[1] if bound and (bound[0] is source or bound[2] is getattr(source, "_call_end_key", None)) else None
    reason = (reader() if reader is not None else None) or (
        owner.control_reason(strict_current=True) if owner is not None else None)
    remaining = dispatch_deadline_remaining_sec()
    if reason or remaining is not None and remaining <= 0:
        raise _start_phase(PhysicalDispatchInterrupted(reason or "deadline"), source)


def _start_phase(refused: Any, source: Any) -> Any:
    """A refusal before an effect keeps the invocation's actual phase: unstarted only while nothing of it began."""
    active = _TOOL_OPERATION.get()
    refused.invocation_not_started = active is None or (
        active[0] is source and active[2].get("not_started") is True)
    return refused


def _caller_context(source: Any) -> Any:
    """The context captured when ``source``'s own invocation was created: its caller's bounds, never a
    tool's soft wait envelope. None outside that invocation or for an older outcome."""
    active = _TOOL_OPERATION.get()
    return active[2].get("admission_context") if active and active[0] is source else None


def _caller_admission(source: Any, gate: Any) -> Any:
    """Repeat the short unsent ``gate`` only while its read is contended, after it unwound its locks,
    under the caller's admission context: a tool's soft wait envelope never vetoes it, and it never
    wraps a handler or transport. A refusal, the gate's or a control seen while waiting, keeps the
    invocation's start phase."""
    from ouroboros._usage_wait import retry_presend
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    admission = _caller_context(source)
    try:
        if admission is None:
            return retry_presend(gate, check=False)
        return admission.run(retry_presend, gate, check=False)
    except PhysicalDispatchInterrupted as refused:
        _start_phase(refused, source)
        raise


def admit_tool_dispatch(source: Any) -> None:
    """The entry of a dynamic transport (MCP, isolated extension), which has no ``run_tool_handler``:
    the same controls, read before any preparation."""
    _caller_admission(source, lambda: require_tool_dispatch(source))


def run_tool_handler(source: Any, function: Any, /, *args: Any, **kwargs: Any):
    """The prepared callable passes directly to its already-running worker.

    Taking this exact invocation under the launch lock is the handoff, not a
    queued preparation or a row write. The next action outside is the body;
    every nested operation still has its own fresh operation_start gate.
    """
    from ouroboros.tools.process_facts import process_facts_handoff

    active = _TOOL_OPERATION.get()
    outcome = active[2] if active and active[0] is source else None
    try:
        with process_facts_handoff(function) as invoke:
            def take():
                root, tree, _task = _member_coordinates(source)
                with (launch_lock(root, tree, wait=False) if outcome and outcome.get("handed")
                      else launch_admission(source, wait=False)):
                    require_tool_dispatch(source)
                    if outcome is not None:
                        _mark_tool_start(outcome)
                    arm_review_episode(source)
            # Validate the inherited caller controls, not this tool's soft wait
            # envelope. The body keeps the worker envelope for inner waits.
            _caller_admission(source, take)
            return invoke(*args, **kwargs)
    finally:
        if outcome is not None:
            outcome["settled"] = True


def submit_async_operation(source: Any, function: Any, /, *args: Any, **kwargs: Any):
    """Submit to the current event loop without executing the body under a lock."""
    import asyncio

    async def invoke():
        return await function(*args, **kwargs)

    with operation_start(source):
        with physical_acquisition():
            return asyncio.create_task(invoke())


def submit_async_preparation(function: Any, *args: Any, source: Any = None, **kwargs: Any):
    """Admit a nested transport's local preparation before it opens anything.

    Entering an MCP stdio transport starts the server process: that handoff
    serializes with Pause here, so an accepted Pause refuses it. It is not the
    operation start: ``submit_async_operation`` stays the final gate for the
    call itself (and for a returned invocation). The body runs after the short
    lock, never under it. ``source`` names the task outside a tool invocation
    (a task's MCP discovery); otherwise the active invocation's task decides.
    """
    import asyncio

    active = _TOOL_OPERATION.get()

    async def invoke():
        return await function(*args, **kwargs)

    source = source if source is not None else active[0] if active else None
    own = bool(active and active[0] is source)
    with launch_admission(source, dispatch=own):
        if own:
            _mark_tool_start(active[2])  # preparation can open a process/socket
        with physical_acquisition():
            task = asyncio.create_task(invoke())
        return task


def model_handed_off(attempt_id: str = "") -> bool:
    """Only this physical attempt may finish despite a later owner Pause."""
    if not attempt_id:
        from ouroboros.usage_accounting import last_physical_attempt_capture
        attempt_id = getattr(last_physical_attempt_capture(), "attempt_id", "")
    return bool(attempt_id and _HANDED_MODEL.get() == attempt_id)


def submit_model(reservation: Any, submit: Any, function: Any):
    """Transfer the exact sender to an executor, mutually exclusive with Pause."""
    from ouroboros.llm_attempt import _PhysicalSendNotStarted, require_physical_dispatch_window

    try:
        with launch_admission(reservation.scope, wait=False):
            require_physical_dispatch_window()
            with physical_acquisition():
                context = copy_context()
                context.run(_HANDED_MODEL.set, reservation.attempt_id)
                handed = submit(context.run, function)
            arm_review_episode(reservation.scope)  # the exact sender now owns these bytes
            return handed
    except OwnerPauseRefused as exc:
        if isinstance(exc, LaunchBusy) and exc.reason == "contention":
            raise
        raise _PhysicalSendNotStarted(str(exc)) from exc
