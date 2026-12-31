"""Reconciliation of delegated runs: the settle-or-cancel sweeps and their recovery.

The open-run and pending-invocation projections, the loop-exit release, the
kill-path, tree-Stop and orphan sweeps and the per-run settle-or-cancel core. Extracted
from delegate_custody.py (v7 DEL1 split); delegate_custody.py re-exports every
name, so every existing reference — the tools, the supervisor sweeps, the
tests and monkeypatch targets — still finds them there.
"""

from __future__ import annotations

import logging
import pathlib
from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple

from ouroboros._usage_rows import REVIEW_ATTRIBUTION_KEYS
from ouroboros.delegate_registration_policy import record_persistent as _record_persistent
from ouroboros.observability import timed_phase
from ouroboros.subagent_history import session_request_facts

if TYPE_CHECKING:  # annotation-only name; lazy under future annotations, never imported at runtime
    from ouroboros.delegate_custody import RunCustody


# The parent logger name is pinned on purpose: records moved with their code
# keep the exact `%(name)s` every handler and reader saw before the split.
log = logging.getLogger("ouroboros.delegate_custody")


def _mark_root_cost(drive_root: Any, custody: Any) -> None:
    """A custody transition this process made (a run started or settled): the root's live cost
    figure is read again by the next display-projection pass (RV_MAIN M7). In a worker the memo is idle."""
    from ouroboros.cost_projection import LIVE_ROOT_COSTS

    LIVE_ROOT_COSTS.mark(drive_root, getattr(custody, "root_task_id", "") or getattr(custody, "task_id", ""))


def _custody():
    """The parent custody module, read at call time.

    The custody members stay monkeypatch-addressable at their historical
    ``ouroboros.delegate_custody`` bindings (tests rebind them there), so this
    leaf resolves every cross-reference through the module at each call instead
    of freezing whatever object a from-import saw at import time.
    """
    from ouroboros import delegate_custody

    return delegate_custody


def open_runs(drive_root: Any, state: Optional[Dict[str, "RunCustody"]] = None) -> List[RunCustody]:
    """Runs with a durable start and no durable settlement (``state``: a shared
    pre-read snapshot, so a batch of audits pays one read; else the held rows that
    may be open, so the settled held majority is never decoded: ``open_held_runs``)."""
    if state is None:
        from ouroboros.delegate_custody_current import open_held_runs

        state = open_held_runs(drive_root)
    return [custody for custody in state.values() if not custody.settled]


def run_tree_id(custody: RunCustody) -> str:
    """The task tree a run belongs to: its recorded root, else its own task (the custody store's tree key)."""
    return str(custody.root_task_id or custody.task_id or "")


def tree_open_runs(drive_root: Any, task_id: str) -> List[RunCustody]:
    """The bound runs selected by the same subtree read that admits and completes a cascade Stop."""
    from ouroboros.delegate_custody_current import cascade_open_runs

    return cascade_open_runs(drive_root, task_id)


def stop_tree_runs(drive_root: Any, task_id: str, *,
                   gateway_factory: Optional[Callable[[], Any]] = None, owner_stop=None) -> List[Dict[str, Any]]:
    """Cancel the open runs a cascade Stop of ``task_id`` reaches (``tree_open_runs``), behind the owner's verdict.

    A run outlives every owner terminal that was not a verdict (``_reconcile_one``'s inverted floor), so
    the open runs of a settled tree waited for exactly this one: the owner's cancellation, which also
    speaks for a review panel's run. A Stop is a release surface: attach-only, no daemon is started and no
    pending invocation is replayed (exit does not admit). An unconfirmed cancel leaves the run open.
    """
    from ouroboros.task_results import STATUS_CANCELLED

    runs = tree_open_runs(drive_root, task_id)
    if not runs:
        return []
    return _reconcile_each(drive_root, runs, gateway_factory or attach_only_gateway,
                           deliberate_terminal=STATUS_CANCELLED, owner_stop=owner_stop, attach_remote=False,
                           report_transport_failure=True)


def pending_invocations(drive_root: Any,
                        rows: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, Any]]:
    """Invocations with a durable request row, no bound run, no definite refusal.

    The launched-never-collected class one step EARLIER than ``open_runs``: a
    worker death between the accepted POST and ``record_started`` leaves only the
    ``START_REQUESTED`` row. Facts come from the FIRST request row (the minting,
    same rule as ``invocation_record``). Legacy rows without a body stay excluded;
    an unreadable request reference retains identity with ``request=None``.
    Reconciliation cannot replay it without that body. ``rows`` shares
    one pre-read snapshot with ``replay`` for consistent inventory reads."""
    from ouroboros.delegate_pending import pending_invocations as replay_pending

    return replay_pending(drive_root, rows)


def attach_only_gateway() -> Any:
    """The release surfaces' transport: attach to a serving daemon, never start one.

    Exit does not admit (DEVELOPMENT "Process Custody Rule"): a loop exit, a kill
    boundary or a stop settles what is already running and provisions, downloads,
    spawns and admits nothing. ``read_owned_gateway`` raises the typed
    ``ClaudexorUnavailable`` when no daemon answers, which every reconcile pass
    already treats as "skipped, the sweep re-judges".
    """
    from ouroboros.claudexor_daemon import read_owned_gateway

    return read_owned_gateway()


_loop_exit_audit: ContextVar[Optional[Dict[str, Any]]] = ContextVar("loop_exit_audit", default=None)


@contextmanager
def defer_loop_exit_audit(usage: Dict[str, Any]):
    """Retain only audit facts for delivery; resource release still finishes in this scope."""
    token = _loop_exit_audit.set(usage)
    try:
        yield
    finally:
        _loop_exit_audit.reset(token)


@timed_phase("release_task_runs")
def release_task_runs(drive_root: Any, task_id: str, *,
                      gateway_factory: Optional[Callable[[], Any]] = None) -> List[Dict[str, Any]]:
    """Run the one non-panic terminal custody boundary for a normal loop exit.

    A release path: ``gateway_factory`` defaults to ``attach_only_gateway``, and a
    pending invocation of this task is never replayed here (``reconcile_task_runs``).
    """

    from ouroboros.delegate_terminal import (
        record_terminal_reconciliation,
        terminal_reconcile_task,
    )

    deferred = _loop_exit_audit.get()
    result = terminal_reconcile_task(
        drive_root, task_id, gateway_factory=gateway_factory or attach_only_gateway,
        trigger="loop_exit", audit=deferred is None,
    )
    if deferred is None:
        record_terminal_reconciliation(drive_root, task_id, result)
    else:
        deferred["delegate_terminal_reconciliation"] = result
    return list(result.get("outcomes") or [])


@timed_phase("custody_reconcile", within="release_task_runs")
def reconcile_task_runs(drive_root: Any, task_id: str, *,
                        gateway_factory: Optional[Callable[[], Any]] = None,
                        deliberate_terminal: str = "",
                        run_ids: Optional[set[str]] = None) -> List[Dict[str, Any]]:
    """Settle or cancel ONE task's open runs from the DURABLE rows (kill path).

    The supervisor-side twin of ``release_task_runs`` for a task whose worker was
    just KILLED (cancellation custody / reap): the graceful release never ran and
    its memo died with the process, so the durable rows are the only complete
    view. Cheap when the task delegated nothing. A release surface: the task's
    pending (START_REQUESTED-only) invocations are NOT replayed here — a re-POST
    starts work, and exit does not admit; they stay durable for the admitted
    periodic sweep (``reconcile_orphaned_runs``; a boot runs none), which
    recovers them under the same key once the owner is gone. A review panel's
    own pending invocation, which that sweep leaves to its panel (#1006), is
    named here once as retained, through no transport. ``gateway_factory``
    defaults to ``attach_only_gateway``; a kill boundary names it explicitly.

    ``deliberate_terminal`` is the caller's verdict on the task's open runs: the
    terminal status a KILLING caller is about to write when that terminal is the
    task's deliberate end (an owner cancellation), or ``interrupted`` for an
    abrupt loss whose task continues in a later attempt (a signal-death retry, the
    work an owner Restart returns or a fault holds). The kill boundary audits
    custody before its terminal write, so the durable result the inverted floor
    otherwise reads does not exist yet; the caller already knows the verdict and
    states it here rather than having the host guess or re-read a file that is
    not there. Empty means "no verdict from me", which is what every host bound
    (deadline, reap) and every read-only sweep passes.
    """
    mine = str(task_id or "")
    if not mine:
        return []
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.delegate_custody_current import open_held_runs, task_snapshot
    from ouroboros.execution_domain import registration_engine

    view = task_snapshot(drive_root, mine)  # one read; pending starts remain the admitted sweep's duty
    if run_ids is not None:
        view = {"runs": {rid: run for rid, run in view["runs"].items() if rid in run_ids}, "pending": []}
    held = [c for c in view["runs"].values() if not c.settled]
    named = [_retain_panel_invocation(drive_root, record) for record in view["pending"]
             if _custody().review_owned_source(record.get("source"))]
    # Also the task's OWN registrations no reader still needs (a finished review's): a one-shot process may
    # never see the ``registration-retirement`` duty's tick. Every other one is that duty's (#5845).
    # A registration with ANY other unsettled run on its engine is live; unsettled runs are held rows.
    owned = {(registration_engine(r), r.project_id) for r in view["runs"].values() if r.project_owned and r.project_id
             and not still_continuable(drive_root, r, None)}
    owned -= ({(registration_engine(r), r.project_id) for r in open_held_runs(drive_root).values()
               if r.project_id and r.run_id and not r.settled and r.run_id not in view["runs"]} if owned else set())
    if not held and not owned:
        return named  # pending invocations alone open no transport: the sweep or their panel owns them
    return [*named, *_reconcile_each(drive_root, held, gateway_factory or attach_only_gateway,
                                     deliberate_terminal=deliberate_terminal, attach_remote=False, retiring=owned)]


def prepare_periodic_pause_claim_guard(drive_root, task_id, tree, fence_id, member, *, admitted):
    """Prepare the periodic generation's memory-only handoff; saved custody is read off Q."""
    from ouroboros.budget_pause import dispatch_fenced
    from ouroboros.delegate_recovery import owner_has_reserved_custody
    from ouroboros.post_task_checkpoint import POST_TASK_SYNTHESIS_INFLIGHT, POST_TASK_SYNTHESIS_LOCK
    from supervisor import queue, task_reaper, workers
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.queue_snapshot import saved_queue_undecided
    from supervisor.queue_transitions import _live_retry_target_locked

    if not admitted() or owner_has_reserved_custody(drive_root, task_id):
        return None
    synthesis = (str(pathlib.Path(drive_root).resolve(strict=False)), task_id)

    def handoff():
        # The caller holds the tree launch lock. Never wait for Q in that order.
        if not queue._queue_lock.acquire(blocking=False):
            return False
        try:
            latch = queue.BUDGET_ROOT_FENCES.get(tree) or {}
            if (not queue.INITIALIZED or saved_queue_undecided()
                    or latch.get("cause") != "owner_pause" or latch.get("fence_id") != fence_id
                    or task_id in queue.RUNNING or any(row.get("id") == task_id for row in queue.PENDING)
                    or any(w.busy_task_id == task_id for w in workers.WORKERS.values())
                    or get_direct_activity_registry().get(task_id) is not None):
                return False
            if _live_retry_target_locked(queue, task_id, prepared=member)[0] != task_id:
                return False  # A stray live alias invalidates even a signed member with no retry links.
            with queue._reap_queue.mutex:
                if any(isinstance(job, dict) and str(job.get("task_id") or "") == task_id
                       for job in (*queue._reap_queue.queue, *task_reaper._deferred_reap_jobs)):
                    return False
            with POST_TASK_SYNTHESIS_LOCK:
                synthesizing = synthesis in POST_TASK_SYNTHESIS_INFLIGHT
            return not synthesizing and not dispatch_fenced(task_id) and admitted()
        finally:
            queue._queue_lock.release()

    return handoff


def reconcile_orphaned_runs(
    drive_root: Any,
    running_task_ids: Optional[Any] = None,
    *,
    gateway_factory: Optional[Callable[[], Any]] = None,
    recoverable_task_ids: Optional[set] = None,
    recoverable_handles: Optional[set] = None,
    owner_wait_custody: Optional[Callable[[], tuple[set, set[str]]]] = None,
    replay_pending: Optional[Callable[[], bool]] = None,
    observe_pending: Optional[Callable[[], bool]] = None,
    attach_remote: bool | Callable[[], bool] = True,
    pause_claim_guard=None,
) -> List[Dict[str, Any]]:
    """Settle or cancel every open run whose owning task is no longer running.

    The admitted pass is the periodic sweep's, off the loop; a boot runs none (its generation's first follows
    readiness), so a boot never waits on an engine or on SSH. A sent-unknown remote start is read at a bounded pace
    (``remote_stops.lookup_due``) on its own store (``remote_stops.locate_started``), its owner's or an orphan's.

    The owner-is-gone predicate is the SAME one ``process_custody.reap_orphaned_processes``
    already uses (the supervisor's live task set), so a delegated run and a spawned
    process cannot disagree about whether their owner still exists. ``running_task_ids``
    is that set, or a zero-arg callable producing it; None means UNKNOWN and reconciles
    nothing — never mass-cancel on missing info. The periodic caller's ``owner_wait_custody`` supplies exact reservations and waits returned
    without their delegates. Read their already-snapshotted ordinary runs without granting a Stop or
    classifying the task as gone; their unbound starts remain lookup-only.

    ``gateway_factory`` is named by every production caller: the admitted periodic
    sweep ensures, a stop or the owner's Restart attaches; a caller that names none gets
    the attach-only transport (a bare sweep can only attach). ``replay_pending`` is the admission
    predicate for re-POSTing an orphaned pending invocation (``_recover_pending_invocation``);
    it is re-asked immediately before each replay, so a stop that lands mid-pass defers
    the rest. ``None`` (the release and Restart surfaces) never replays: the rows stay
    durable and are reported ``invocation_retained`` unless recovered without replay.
    ``observe_pending`` admits recovery before any replay, rechecked per row: an orphan's start is looked
    up, and the engine may decide its saved claim or, with its sender's proof, a legacy one; a live, reserved, paused
    or protected owner's start is only observed (``_observe_pending_invocation``). ``None`` admits neither lookup
    nor claim settlement; attach-only recovery can admit them without replay. The periodic sweep derives
    both predicates from one not-stopping check.
    """
    if running_task_ids is None:
        return []
    # CANDIDATES FIRST, LIVENESS SECOND, exactly as the process reaper reads its ledger:
    # replaying the custody log takes seconds, and a candidate exists ⇒ its owner was
    # registered earlier (admission takes ``_queue_lock`` before any spawn), so an owner
    # absent from the LATER snapshot is really gone rather than merely not yet admitted.
    from ouroboros.delegate_custody_current import open_held_runs
    candidates = [c for c in open_held_runs(drive_root).values()
                  if not c.settled]  # settled collection debt belongs to the body's independent held-row reader
    # The class ONE STEP EARLIER (P34R.2): an invocation whose POST the daemon may have
    # accepted but whose worker died before record_started has no run row for the sweep
    # above to find — a live mutating run nobody could ever collect. Recovered here on
    # the SAME owner-is-gone predicate; a pending invocation whose owner is ALIVE stays
    # untouched, because that owner holds the retry token and decides.
    unbound = _custody().pending_invocations(drive_root)
    # Read the carrier before the live set: if it hands the task off meanwhile, the later live
    # census still protects its pending starts. Neither read expands the already captured run set.
    wait_protection, detached_waits = owner_wait_custody() if owner_wait_custody is not None else ((), ())
    live = running_task_ids() if callable(running_task_ids) else running_task_ids
    if live is None:
        return []  # the snapshot could not be taken: still UNKNOWN, still touch nothing
    live_or_reserved = set(live)
    protected = {*wait_protection, *(recoverable_handles or ())}
    if recoverable_task_ids:
        from ouroboros.delegate_recovery import recoverable_handles as saved_handles

        protected.update(pair for pair in saved_handles(drive_root) if pair[0] in recoverable_task_ids)
    from ouroboros.delegate_engine_claims import opted_in
    from ouroboros.execution_domain import is_remote_ref, recorded_ref
    from ouroboros.remote_stops import lookup_due, maintained, owed

    observations = {c.run_id for c in candidates if c.task_id in detached_waits and not c.review_owned and not owed(c)}
    orphans = [c for c in candidates if (c.task_id and (c.task_id not in live_or_reserved or c.run_id in observations)
               and (c.task_id, c.run_id, c.invocation_id) not in protected
               and (c.task_id, c.run_id, "") not in protected)
               or owed(c)]  # Emergency Stop's durable remote stop intent: stopped whoever owns the run now

    def paced(record: Dict[str, Any]) -> bool:
        # A remote start read on its engine's store, an SSH attach when its tunnel is down, is asked at a bounded
        # pace; an owed one is paced where it is resolved (``_reconcile_engine``).
        return not is_remote_ref(recorded_ref(record)) or owed(record) or lookup_due(record)

    # A review surface's pending invocation belongs to its panel, which rejoins it by its exact key (#1006): this
    # sweep would only re-report "retained" every pass. Once its task is over: ``look_up_ended_review_starts``.
    held = [record for record in unbound
            if record["task_id"] and not _custody().review_owned_source(record.get("source"))]
    # A remote start Emergency Stop owes a stop is resolved whoever owns it (a review panel's too), and never
    # re-POSTed (``remote_stops.resolve_owed_start``).
    stray = [record for record in unbound if owed(record) or (
        record["task_id"] and not _custody().review_owned_source(record.get("source"))
        and (not maintained(record) or opted_in(record))  # only claimed probes can prove that their sender returned
        and record["task_id"] not in live_or_reserved and record["task_id"] not in detached_waits
        and (record["task_id"], "", record["invocation_id"]) not in protected and paced(record))]
    # The rest have an owner holding their retry token (live, reserved or protected, a paused
    # one included): only what the engine already accepted for them is read and bound (#3138);
    # a remote start's by its own store (``remote_stops.locate_started``), never by its body.
    strays = {record["invocation_id"] for record in stray}
    watched = ([record for record in held if record["invocation_id"] not in strays and paced(record)]
               if observe_pending is not None else [])
    outcomes = _reconcile_each(drive_root, orphans, gateway_factory or attach_only_gateway, pending=stray,
                               live_task_ids=live_or_reserved, recoverable_handles=protected, replay_pending=replay_pending,
                               watched=watched, observe_pending=observe_pending, attach_remote=attach_remote,
                               pause_claim_guard=pause_claim_guard, observe_only_runs=observations)
    # Only the admitted periodic sweep supplies both live predicates and may attach a fresh remote connection.
    if observe_pending is not None and replay_pending is not None:
        from ouroboros.remote_retirement import retire_runless

        def may_attach():
            return attach_remote() if callable(attach_remote) else attach_remote

        def admitted():
            return may_attach() and observe_pending() and replay_pending()

        if may_attach():  # before scanning duties; each retirement rechecks the full admission predicate
            outcomes.extend(retire_runless(drive_root, admitted))
    return outcomes


def observe_review_pending_starts(drive_root: Any) -> List[Dict[str, Any]]:
    """Read the accepted work behind this profile's REVIEW-owned pending starts and bind each once (#3294).

    The one Reset case the orphan sweep deliberately leaves alone (#1006): a review start whose POST the
    engine may have accepted and whose START_REQUESTED row outlived its worker. The sweep leaves review
    starts to their panel, and a panel is a RECOVERED seat's own rejoin
    (``review_session_custody.rejoin_recorded_review``); the Reset's profile-work check runs once this
    generation's own stops are confirmed, so no seat ever recovers and the start would stay pending
    forever — holding the Reset as ``delegated_starts_unknown`` with nobody left to resolve it. This pass
    is attach-only, grouped by engine and scoped to those review rows. A reservation no sender entered is given
    up first, whatever engine answers (``retire_reserved_start``). A claim-mode start is decided by the
    engine for its exact claim (#5147), a legacy one it does not know for a claim issued now
    (``delegate_accepted.decide_unclaimed``). Binding an acceptance
    leaves Stop to the caller (``stop_tree_runs``); a valid refusal receipt closes the start without creating
    or replaying it. An unreadable request, unreachable or foreign store, unsettled claim or bare legacy
    refusal keeps the start pending and the Reset interrupted.
    """
    from ouroboros.delegate_engine_claims import retire_reserved_start

    records = [record for record in pending_invocations(drive_root)
               if _custody().review_owned_source(record.get("source")) and not retire_reserved_start(drive_root, record)]
    if not records:
        return []
    from ouroboros.execution_domain import engine_factory, engine_groups

    outcomes: List[Dict[str, Any]] = []
    for ref, (bound,) in engine_groups(records):
        outcomes.extend(_reconcile_engine(
            drive_root, [], engine_factory(ref, attach_only_gateway, attach=False), None, [],
            deliberate_terminal="", live_task_ids=None, recoverable_handles=(),
            replay_pending=None, watched=bound, observe_pending=lambda: True, settle_claims=True))
    return outcomes


# The answers that leave a start unknown for as long as the same store and engine release serve.
_LEAVES_UNKNOWN = frozenset({"accepted_start_not_found", "accepted_start_refused", "accepted_start_unsupported",
                             "accepted_start_store_mismatch", "accepted_turn_without_run", "engine_claim_store_mismatch",
                             "engine_claim_issue_refused"})


def _engine_cannot_say(gateway: Any, serving: Dict[str, Any], read: Dict[str, Any]) -> bool:
    """Whether READ is the SERVING engine's own answer that leaves a start unknown: an accepted claim whose command it no
    longer keeps, or one of the above while GATEWAY still names the store and release that were greeted. A transport fault
    (beside whatever an earlier read had kept), a refusal of the moment, a body unreadable now, a binding that did not land
    or another store answering than the one greeted is no answer: the next pass asks again."""
    accepted = read["reason"] == "accepted_start_unbound" and bool(read.get("claim_resolution"))
    return read.get("store_id", serving["store_id"]) == serving["store_id"] and (accepted or (
        read["reason"] in _LEAVES_UNKNOWN
        and (gateway.store_identity, gateway.engine_version) == (serving["store_id"], serving["engine_version"])))


def look_up_ended_review_starts(drive_root: Any, live: Callable[[str], Any], admitted: Callable[[], bool]) -> List[Dict[str, Any]]:
    """Ask the engine what became of the REVIEW-owned starts whose answer was lost and whose task is over (#5843).

    The sweep leaves a review's start to its panel, which rejoins it by its key (#1006). A task that ended leaves no panel
    (``review_state_custody.review_over``; ``live``: the supervisor's probe), and its start would stay open for good,
    holding every copy a run could still be bound into (``review_checking_prune``, whose pass asks here first). Each start
    is read as Reset reads it (``_observe_pending_invocation``): at the engine it was recorded for, attached to and never
    started, under its own key, never sent again. An accepted run is bound and settled by the sweep like any other; a
    start is closed only by its own claim, which the engine refused or which its dead sender never saved
    (``settle_saved``), or, where it has none, by the engine's decision (``delegate_accepted.decide_unclaimed``). One that
    was only reserved for a continuation was never sent and is given up without asking (``retire_reserved_start``). An
    answer that leaves a start unknown (``_engine_cannot_say``) is kept on its row (``START_LOOKED_UP``) with the store and
    engine release that gave it, and that start is asked for again only once another store or release serves: a request
    body can be tens of megabytes; an engine's heaviest go last. ``admitted()`` is asked before each start. Returns the
    starts that no longer wait: bound (here or by another reader) or closed."""
    from ouroboros.delegate_invocation import snapshot
    from ouroboros.execution_domain import engine_factory, engine_groups
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_stops import owed
    from ouroboros.review_state_custody import review_over

    lost = sorted((record for record in _custody().pending_invocations(drive_root)
                   if _custody().review_owned_source(record.get("source")) and not owed(record)),
                  key=lambda record: int((record.get("request_ref") or {}).get("size") or 0))
    outcomes: List[Dict[str, Any]] = []
    for ref, (starts,) in engine_groups(lost):
        if not starts or not admitted():
            continue
        try:
            with engine_factory(ref, attach_only_gateway, attach=False)() as gateway:
                gateway.handshake()
                # ``asked``: a body before ``decide_unclaimed`` only looked, so what it kept is asked for once more.
                serving = {"store_id": gateway.store_identity, "engine_version": gateway.engine_version, "asked": "to_decide"}
                for record in starts:
                    if not admitted():
                        break
                    if serving.items() <= (record.get("start_lookup") or {}).items():
                        continue
                    task_id = record["task_id"]
                    still = partial(review_over, drive_root, task_id, live)  # asked again before each step no one can undo
                    if not still():
                        continue
                    read = _observe_pending_invocation(drive_root, gateway, record, settle=True, still=still)
                    if read["action"] != "invocation_retained":
                        outcomes.append(read)
                    elif _engine_cannot_say(gateway, serving, read):
                        held, _runs = snapshot(drive_root, [record["invocation_id"]])[record["invocation_id"]]  # no body
                        _custody().emit(drive_root, _custody().START_LOOKED_UP, {
                            "run_id": "", "invocation_id": record["invocation_id"], "task_id": task_id, **serving,
                            "reason": read["reason"], "requested_at": str(((held or {}).get("request") or {}).get("ts") or ""),
                            **({"detail": read["lookup_detail"]} if read.get("lookup_detail") else {})})
        except ClaudexorUnavailable:
            log.debug("Review starts of ended tasks wait: their engine does not answer now", exc_info=True)
    return outcomes


def _reconcile_each(drive_root: Any, runs: List[RunCustody],
                    gateway_factory: Callable[[], Any],
                    pending: Optional[List[Dict[str, Any]]] = None,
                    deliberate_terminal: str = "", live_task_ids=None, recoverable_handles=(),
                    replay_pending: Optional[Callable[[], bool]] = None,
                    watched: Optional[List[Dict[str, Any]]] = None,
                    observe_pending: Optional[Callable[[], bool]] = None, owner_stop=None,
                    attach_remote: bool | Callable[[], bool] = True, pause_claim_guard=None,
                    observe_only_runs=(), report_transport_failure: bool = False,
                    retiring=frozenset()) -> List[Dict[str, Any]]:
    """One settle-or-cancel pass, one transport per engine. Shared by every reconcile surface.

    ``gateway_factory`` has NO default: the caller names whether this pass may ensure
    (the admitted sweep) or only attach (every release, kill, stop and Restart path).
    ``pending`` is the durable sweep's extra duty: START_REQUESTED-only invocations
    (P34R.2), passed by ``reconcile_orphaned_runs`` alone; the task-scoped
    ``reconcile_task_runs`` leaves them to the sweep. Asked again before each row,
    ``observe_pending()`` admits reading a row's accepted work and ``replay_pending()`` a
    miss's replay; a row neither admits is retained. ``watched`` rows, whose owner holds
    them, are only read and bound. ``retiring``: the registrations (engine, project id) the caller's own
    task made, retired after its runs settled. The installation's other owned registrations are never
    walked here: a Stop, a Restart or a finish would wait for it (``retire_registrations``).
    Each engine (``execution_domain.engine_groups``) sees only its own rows: a lost create is re-POSTed
    only where it was bound and one engine's answer never settles another's work.
    """
    if gateway_factory is None:
        raise ValueError("delegated-run reconciliation needs an explicit gateway factory: "
                         "ensure_owned_gateway for the admitted sweep, attach_only_gateway otherwise")
    from ouroboros.delegate_collection import retry_retained_review_bills
    from ouroboros.delegate_custody_current import held_runs
    from ouroboros.execution_domain import engine_factory, engine_groups, registration_engine

    outcomes = []
    if pending is not None:  # orphan maintenance, not Stop or a task's terminal-release boundary
        runs, outcomes = retry_retained_review_bills(drive_root, runs, on_settlement=_mark_root_cost)
    from ouroboros.remote_retirement import copy_due, disposal_owed, owns_remote_copy, room_owed

    snapshot = list(held_runs(drive_root).values())  # one indexed read: owned registrations and copies are HELD rows
    registrations = [row for row in snapshot if row.project_owned and (registration_engine(row), row.project_id) in retiring]
    copies = [row for row in snapshot
              # a remote run's host folder whose retention has ended and removal is due: its engine's pass
              if (owns_remote_copy(row) and not copy_due(drive_root, row, live_task_ids=live_task_ids,
                                                         recoverable_handles=recoverable_handles))
              # or what waits there for room may come or its discard Let them go freed: the durable sweep alone
              or (pending is not None and (room_owed(drive_root, row) or disposal_owed(drive_root, row)))]
    for ref, (bound_runs, bound_pending, bound_registrations, bound_watched, bound_copies) in engine_groups(
            runs, pending or [], registrations, watched or [], copies):
        outcomes.extend(_reconcile_engine(
            drive_root, bound_runs, engine_factory(ref, gateway_factory, attach=attach_remote), bound_pending if pending is not None else None,
            bound_registrations, deliberate_terminal=deliberate_terminal, live_task_ids=live_task_ids,
            recoverable_handles=recoverable_handles, replay_pending=replay_pending, watched=bound_watched,
            observe_pending=observe_pending, owner_stop=owner_stop, attach_remote=attach_remote,
            pause_claim_guard=pause_claim_guard, observe_only_runs=observe_only_runs,
            report_transport_failure=report_transport_failure, copies=bound_copies))
    return outcomes


def delegate_wait_custody(drive_root: Any) -> Tuple[set, set]:
    """Protection and exclusions for the current sweep's already-read custody rows."""
    from itertools import chain

    from ouroboros.delegate_recovery import continuation_handles, owner_restart_in_progress, recoverable_handles
    from ouroboros.delegate_restart_records import RestartLook
    from ouroboros.owner_wait import restore_owner_wait_allowed
    from supervisor.queue import PENDING, RUNNING, _queue_lock

    with _queue_lock:
        pending_waits = [dict(task) for task in PENDING if task.get("_owner_wait_resume")]
        # The worker cannot act before the warm grant removes this exact handoff under Q, before
        # put(resume_granted). Since the sweep read its candidates first, new starts after the grant
        # cannot be in this selection. Never subtract these ids from the physical live census.
        detached = {str(task["id"]) for task in chain(pending_waits, (m.get("task") or {} for m in RUNNING.values()))
                    if task.get("id") and isinstance(wait := task.get("_owner_wait_resume"), dict)
                    and wait.get("without_delegates") is True and wait.get("state") == "waiting"
                    and wait.get("wait_id") and wait.get("source_ref") and wait.get("task_attempt") == task.get("_attempt", 1)}
    # Share only the receipt look, not the boot's bypass of the live owner-Restart latch.
    look = RestartLook(drive_root)
    continued = {str(task["id"]) for task in pending_waits
                 if not owner_restart_in_progress(drive_root) and restore_owner_wait_allowed(
                     drive_root, task, protect_delegates=True, boot_look=look)}
    return recoverable_handles(drive_root, look=look) | continuation_handles(drive_root, continued), detached


def retire_registrations(drive_root: Any, look: Callable[[], Optional[Tuple[Any, Any]]], *,
                         gateway_factory: Optional[Callable[[], Any]] = None) -> None:
    """The ``registration-retirement`` duty: every registration this installation still owns, engine by engine (#5845).

    Each one reads its own runs and, once none of them needs it, asks the engine for its release; no settlement,
    finish, Stop or Restart waits for the pass. ``look()`` gives the current ``(live task ids, protected handles)``,
    asked again before each duty, and None once this generation stops serving: the rest stays owed for a later pass.
    Attach-only."""
    from ouroboros.delegate_continuation import still_continuable
    from ouroboros.delegate_custody_current import held_runs, owed_registrations
    from ouroboros.execution_domain import engine_factory, engine_groups, registration_engine
    from ouroboros.review_pause import _StopAsked
    from ouroboros.review_seat_outcome import recover_review_source

    def current():  # an unknown live set is no answer: nothing is asked or retired on it
        facts = look()
        return None if facts is None or facts[0] is None else facts

    if (facts := current()) is None:
        return
    # A registration is a project id on one engine: the same id on another engine is another registration.
    snapshot, owed_rows = list(held_runs(drive_root).values()), owed_registrations(drive_root)
    owned = {(registration_engine(row), row.project_id) for row in snapshot if row.project_owned and row.project_id}
    owned |= {(registration_engine(row), str(row.get("project_id") or "")) for row in owed_rows}
    in_use: set = set()  # one unsettled or continuable row keeps the whole project

    read = set()

    def recover_read(row):
        if (row.run_id not in read and (row.review_owned or row.source == "deep_self_review")
                and row.settled and row.task_id not in facts[0]):
            read.add(row.run_id)
            try:
                recover_review_source(drive_root, row, may_read=lambda: (
                    (latest := current()) is not None and row.task_id not in latest[0]))
            except (OSError, ValueError, RuntimeError, _StopAsked):
                log.debug("Review %s's addressed source is still owed", row.run_id, exc_info=True)

    for row in snapshot:
        key = (registration_engine(row), row.project_id)
        if key in owned:
            recover_read(row)
        if (key in owned and key not in in_use and row.run_id
                and (not row.settled or still_continuable(drive_root, row, facts[0], recoverable_handles=facts[1]))):
            in_use.add(key)
    due = [*(row for row in snapshot if row.project_owned and row.project_id
             and (registration_engine(row), row.project_id) not in in_use),
           *(row for row in owed_rows if (registration_engine(row), str(row.get("project_id") or "")) not in in_use)]
    for ref, (rows,) in engine_groups(due):
        if rows and current() is not None:
            _reconcile_engine(drive_root, [], engine_factory(ref, gateway_factory or attach_only_gateway,
                                                             attach=lambda: current() is not None),
                              None, rows, deliberate_terminal="", live_task_ids=None, recoverable_handles=(),
                              replay_pending=None, look=current, read_reviews=recover_read)


def _reconcile_engine(drive_root: Any, runs: List[RunCustody], gateway_factory: Callable[[], Any],
                      pending: Optional[List[Dict[str, Any]]], registrations: List[RunCustody], *,
                      deliberate_terminal: str, live_task_ids, recoverable_handles,
                      replay_pending: Optional[Callable[[], bool]], watched=(),
                      observe_pending: Optional[Callable[[], bool]] = None, owner_stop=None, settle_claims: bool = False,
                      attach_remote: bool | Callable[[], bool] = True, pause_claim_guard=None,
                      observe_only_runs=(), report_transport_failure: bool = False, copies=(),
                      look=None, read_reviews=None) -> List[Dict[str, Any]]:
    """``_reconcile_each``'s pass over one engine: its runs, pending invocations, named registrations and copies."""
    from ouroboros.delegate_engine_claims import close_stopped_empty, opted_in, paused_sweep_check
    from ouroboros.remote_stops import lookup_due, owed, resolve_owed_start, resolve_unsent_start, unsent

    def _replay_admitted() -> bool:
        return replay_pending is not None and bool(replay_pending())

    def _read_admitted() -> bool:
        return observe_pending is not None and bool(observe_pending())

    owed_starts = [record for record in pending or [] if owed(record)]  # resolved without a POST: no admission asked
    pending = None if pending is None else [record for record in pending if not owed(record)]
    # A start whose POST never left is closed here and now, with no engine asked; a sent-unknown one is looked
    # for when its lookup is due (``remote_stops.lookup_due``), never re-read every tick.
    closed, remote_reads = [], []
    for record in owed_starts:
        local = (resolve_unsent_start(drive_root, record) if unsent(record) else close_stopped_empty(drive_root, record))
        if local is not None:
            closed.append(local)
        elif lookup_due(record):
            remote_reads.append(record)
    owed_starts = remote_reads
    reading = _read_admitted()
    retained = [] if reading or _replay_admitted() else [
        {"invocation_id": str(record["invocation_id"]), "task_id": str(record["task_id"]),
         "action": "invocation_retained", "reason": "replay_not_admitted"}
        for record in pending or []]
    watched = list(watched or ()) if reading else []
    if not runs and not registrations and not copies and not watched and not owed_starts and (not pending or retained):
        return closed + retained  # no transport is opened for rows this pass may not read or replay
    pause_checks = {row["invocation_id"]: paused_sweep_check(drive_root, row, pause_claim_guard)
                    for row in (pending or ()) if opted_in(row)} if reading and pause_claim_guard else {}
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    intents = {}
    for row in runs:
        if (not row.settled and row.run_id not in observe_only_runs and is_remote_ref(recorded_ref(row))
                and _verdict_cancels_run(drive_root, row, deliberate_terminal)):
            intents[row.run_id] = note_remote_stop_intent(row)
    gateway = None
    outcomes: List[Dict[str, Any]] = [*closed, *retained]
    try:
        try:
            gateway = gateway_factory()
            gateway.handshake()
        except ClaudexorUnavailable as exc:
            # Name the failed observation, not an attempt to cancel. An empty run selection still returns no such row.
            log.debug("delegated-run reconciliation: transport unavailable", exc_info=True)
            return [*closed, *retained, *({"run_id": row.run_id, "task_id": row.task_id,
                    "action": "cancel_pending" if row.run_id in intents else "unreadable", "reason": exc.code,
                    **({"transport_unavailable": True} if report_transport_failure else {}),
                    **({"stop_intent": intents[row.run_id]} if row.run_id in intents else {})}
                    for row in runs if row.run_id in intents or report_transport_failure and not row.settled)]
        if getattr(gateway, "stages_workspace", False):
            # A remote engine's start facts (its phases, the body it POSTed, a replay's handoff) live in this pass's
            # custody root (``remote_engines``): its reads and replays look there, never in another root.
            gateway.custody_root = drive_root
        for custody in runs:
            outcomes.append(_custody()._reconcile_one(
                drive_root, gateway, custody,
                deliberate_terminal=deliberate_terminal,
                observe_only=custody.run_id in observe_only_runs,
                **({"owner_stop": owner_stop} if owner_stop else {}),
            ))
        attempted = {row.run_id for row in runs if owed(row)}
        for record in owed_starts:
            outcomes.extend(resolve_owed_start(drive_root, gateway, record, deliberate_terminal=deliberate_terminal,
                                               attempted=attempted))
        for record in [] if retained else (pending or []):
            may_read, may_replay = _read_admitted(), _replay_admitted()  # rechecked at dispatch: a stop defers the rest
            if not (may_read or may_replay):
                outcomes.append({"invocation_id": str(record["invocation_id"]),
                                 "task_id": str(record["task_id"]),
                                 "action": "invocation_retained", "reason": "replay_not_admitted"})
                continue
            outcomes.append(_recover_pending_invocation(
                drive_root, gateway, record, deliberate_terminal=deliberate_terminal, may_read=may_read,
                may_replay=may_replay, read_admitted=_read_admitted, replay_admitted=_replay_admitted,
                pause_check=pause_checks.get(record["invocation_id"]),
            ))
        for record in watched:
            if not _read_admitted():  # a stop mid-pass defers the rest; the owner keeps the row either way
                break
            observed = _observe_pending_invocation(drive_root, gateway, record, settle=settle_claims)
            if observed["action"] in ("accepted_start_bound", "invocation_closed"):  # in flight or unknown is no news
                outcomes.append(observed)
        if registrations:
            from ouroboros.execution_domain import registration_engine

            _custody().retire_settled_registrations(
                drive_root, gateway, live_task_ids=live_task_ids, recoverable_handles=recoverable_handles, look=look,
                read_reviews=read_reviews,
                projects={(registration_engine(row), str(row["project_id"] if isinstance(row, dict) else row.project_id))
                          for row in registrations})
        from ouroboros.remote_retirement import owns_remote_copy, retire_settled_copies

        copies = [row for row in copies if owns_remote_copy(row)]
        if copies and (attach_remote() if callable(attach_remote) else attach_remote):
            outcomes.extend(retire_settled_copies(drive_root, copies, live_task_ids=live_task_ids,
                                                  recoverable_handles=recoverable_handles, gateway=gateway))
    finally:
        try:
            if gateway is not None:
                gateway.close()
        except Exception:
            log.debug("delegated-run reconciliation close failed", exc_info=True)
    return outcomes


def _retain_panel_invocation(drive_root: Any, record: Dict[str, Any]) -> Dict[str, Any]:
    """Name a REVIEW surface's pending invocation as retained: its panel rejoins it (#1006)."""
    result = {"invocation_id": str(record["invocation_id"]), "task_id": str(record["task_id"]),
              "action": "invocation_retained", "reason": "review_panel_owns_invocation"}
    _custody().emit(drive_root, _custody().RECONCILED, result)
    return result


def _observe_pending_invocation(drive_root: Any, gateway: Any, record: Dict[str, Any], *, settle: bool = False,
                                still: Optional[Callable[[], bool]] = None) -> Dict[str, Any]:
    """Read what the engine accepted for a pending start its owner still holds (live, reserved or
    protected, a paused owner's included), and bind it once (``delegate_accepted.recover``). A review's
    start is read as its panel reads it: one that carries a credit approval, at its own store alone.

    A watcher only reads; it can record an engine decision already made, never seal a new one. Only the lanes that
    know its owner gone, Reset's after the stop and ``look_up_ended_review_starts``, pass ``settle`` to permit a
    decision: for a saved claim, or for a start that has none (``delegate_accepted.decide_unclaimed``, which asks STILL,
    the lane's proof, again). About a start that was only reserved they ask nothing: it is given up, or kept for whoever
    may use it. A miss keeps the owner, retry token and Pause intact. No lane re-sends or cancels;
    the existing owners of an open run still own its fate.
    """
    from ouroboros.delegate_accepted import decide_unclaimed, recover
    from ouroboros.delegate_engine_claims import opted_in, retire_reserved_start, settle_saved
    from ouroboros.delegate_invocation import snapshot, start_is_unsent
    from ouroboros.delegate_pending import request_body
    from ouroboros.review_session_custody import _recover_recorded_review_start

    key = str(record["invocation_id"])
    named = {"invocation_id": key, "task_id": str(record["task_id"])}
    if settle and start_is_unsent(snapshot(drive_root, [key])[key][0] or {}):
        if retire_reserved_start(drive_root, record, wait=still is None):
            return {**named, "action": "invocation_closed_unsent"}
        return {**named, "action": "invocation_retained", "reason": "engine_claim_first_handoff_reserved"}
    if opted_in(record):
        held, receipt = settle_saved(drive_root, gateway, record, decide=settle)
    else:
        body = request_body(drive_root, record)
        if not isinstance(body, dict) or not body:
            return {**named, "action": "invocation_retained", "reason": "invocation_request_unrecorded"}
        asked = {**record, "request": body}
        held, receipt = (_recover_recorded_review_start(drive_root, gateway, asked, key)
                         if _custody().review_owned_source(record.get("source")) else recover(drive_root, gateway, asked))
        if held is None and settle:
            held, receipt = decide_unclaimed(drive_root, gateway, asked, receipt, still)
    if held is not None and receipt["action"] == "accepted_start_bound":
        _custody().emit(drive_root, _custody().RECONCILED, receipt)
    return receipt


@timed_phase("custody_pending", within="release_task_runs")
def _recover_pending_invocation(drive_root: Any, gateway: Any,
                                record: Dict[str, Any], *,
                                deliberate_terminal: str = "", may_read: bool = False,
                                may_replay: bool = True, read_admitted: Optional[Callable[[], bool]] = None,
                                replay_admitted: Optional[Callable[[], bool]] = None, pause_check=None) -> Dict[str, Any]:
    """Recover the run (if any) behind an orphaned pending invocation, idempotently.

    With ``may_read``, what the engine already accepted is read first (``delegate_accepted.recover``):
    a found command, or a retained turn's run, is bound once and reconciled like any open run,
    with nothing re-sent; accepted work custody cannot bind now, an answer from a store this start
    is not for, or a typed refusal to read it keeps it pending with no replay (``NO_REPLAY``).
    Nothing found, the engine is made to refuse a start whose ended sender was told that its create
    never arrived whole (``delegate_unsent_start``), while ``read_admitted`` still holds; one it
    cannot decide stays pending, never sent.
    Otherwise, only with ``may_replay``, the stored canonical body is
    re-POSTed under the invocation's own wire key: the engine returns the ORIGINAL handle when
    the first POST was accepted, and starts fresh only when the daemon truly never saw it. Keys
    live per engine store, so the re-POST goes only to the store the start was submitted to
    (``replay_store_unproven(require_identity=True)``: even a legacy or identity-less row needs that
    receipt for an automatic replay; a lookup miss neither widens nor replaces it). No answer
    to the replay retires anything, a 4xx included: with a read admitted the work it may hold is
    read again and bound; otherwise the invocation and its registration stay pending, unknown.

    A REVIEW surface's own pending invocation is retained untouched: its panel
    rejoins it through ``review_session_custody``, and a delegation-domain
    re-POST here would bind a reviewer nobody on this task asked for (#1006).
    """
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    invocation_id = str(record["invocation_id"])
    task_id = str(record["task_id"])
    if _custody().review_owned_source(record.get("source")):
        return _retain_panel_invocation(drive_root, record)
    from ouroboros.delegate_engine_claims import opted_in, settle_saved

    if opted_in(record):  # settle a saved identity, not its replay body
        if not may_read:
            return {"invocation_id": invocation_id, "task_id": task_id, "action": "invocation_retained",
                    "reason": "replay_not_admitted"}
        held, read = settle_saved(drive_root, gateway, record, pause_check=pause_check)
        if held is not None:
            if read["action"] == "accepted_start_bound":
                _custody().emit(drive_root, _custody().RECONCILED, read)
            if pause_check is None:
                return _custody()._reconcile_one(drive_root, gateway, held, deliberate_terminal=deliberate_terminal)
            # The Pause/Stop census, not the snapshot that admitted this read, owns any next control.
        return read
    from ouroboros.delegate_pending import RETRY_INPUTS_UNVERIFIED, replay_input_evidence, replay_store_unproven, request_body
    from ouroboros.evidence_packs import EvidenceUnavailable
    try:
        body = request_body(drive_root, record, raise_unavailable=True)
    except EvidenceUnavailable:  # stored, but where cannot be learned now: retained for a later pass, recorded never
        return {"invocation_id": invocation_id, "task_id": task_id,
                "action": "invocation_retained", "reason": "evidence_unavailable"}
    if not isinstance(body, dict) or not body:
        result = {"invocation_id": invocation_id, "task_id": task_id,
                  "action": "invocation_retained", "reason": "invocation_request_unrecorded"}
        _custody().emit(drive_root, _custody().RECONCILED, result)
        return result
    record = {**record, "request": body}
    from types import SimpleNamespace

    from ouroboros.delegate_accepted import NO_REPLAY, accepted_after_refusal, bind_started, recover
    from ouroboros.delegate_resume import checked_start, LOOKUP_ONLY
    from ouroboros.owner_pause import OwnerPauseRefused, run_operation
    from ouroboros.persistent_reasoning import replay_unsupported
    from ouroboros.subagent_route_health import family_admission

    held, looked = recover(drive_root, gateway, record) if may_read else (None, {"reason": "", "lookup": "not_read"})
    from ouroboros.delegate_unsent_start import settle_answered_start

    if held is None and (decided := settle_answered_start(drive_root, gateway, record, looked, read_admitted)) is not None:
        held, looked = decided
        if held is None:
            return looked
    if held is not None:
        if looked["action"] == "accepted_start_bound":
            _custody().emit(drive_root, _custody().RECONCILED, looked)
        return _custody()._reconcile_one(drive_root, gateway, held, deliberate_terminal=deliberate_terminal)
    if looked["reason"] in NO_REPLAY:
        return looked
    if record.get("resume_decisions") or "creditApproval" in body:
        return {**looked, "task_id": task_id, "invocation_id": invocation_id,
                "action": "invocation_retained", "reason": LOOKUP_ONLY}
    retained = {"invocation_id": invocation_id, "task_id": task_id, "action": "invocation_retained", "lookup": looked["lookup"]}
    if not may_replay:  # a read alone is admitted: nothing is sent
        return {**retained, "reason": "replay_not_admitted"}
    if getattr(gateway, "stages_workspace", False):
        # A remote start is never sent again under its key (``RemoteEngineGateway.start_run``): its body would carry
        # another deadline. One whose POST never left is closed; any other stays looked for by its task group.
        from ouroboros.remote_stops import resolve_unsent_start, unsent

        if unsent(record):
            return resolve_unsent_start(drive_root, record, basis="no record that its POST was about to leave this "
                                        "computer")
        return {**retained, "reason": "remote_start_not_replayed"}
    if replay_input_evidence(record):  # the sweep has no current delegating actor's hearing or grants
        return {**retained, "reason": RETRY_INPUTS_UNVERIFIED}
    if unproven := replay_store_unproven(record, getattr(gateway, "store_identity", ""), require_identity=True):
        # No row per pass: the pending request row stays the durable fact while that store is not served.
        return {**retained, "reason": "invocation_store_unproven", "detail": unproven}
    if unadmitted := family_admission(gateway, body.get("model"), body) or replay_unsupported(gateway, body):
        return {**retained, "reason": unadmitted}
    from ouroboros.delegate_plan import read_start_scope_trust
    from ouroboros.delegate_registration_policy import registration_held

    with registration_held(drive_root, gateway, record) as refusal:
        if refusal:
            return {**retained, **refusal}
    try:  # Outside the registration and launch locks, only after lookup and the legacy replay's store fence.
        read_start_scope_trust(gateway, drive_root, body,
                               str(record.get("execution_root") or "") if record.get("snapshot_id") else "")
    except ClaudexorUnavailable as exc:
        return {**retained, "reason": exc.code, "detail": str(exc)}
    request = dict(body)

    def submit():
        # Lookup and waiting for the launch lock can outlive the pass's admission snapshot.
        if replay_admitted is not None and not replay_admitted():
            raise OwnerPauseRefused("replay_not_admitted")
        return gateway.start_run(request, idempotency_key=invocation_id)

    try:
        # START_REQUESTED records custody, not an earlier executor handoff.
        # The same-key POST may create a run: submit under Pause exclusion,
        # then join outside the launch lock just like ordinary delegation.
        handle = run_operation(SimpleNamespace(drive_root=drive_root, task_id=task_id,
            root_task_id=record.get("root_task_id") or task_id),
            checked_start(drive_root, task_id, invocation_id, submit))
    except OwnerPauseRefused as exc:
        return {"invocation_id": invocation_id, "task_id": task_id,
                "action": "invocation_retained", "reason": str(exc)}
    except ClaudexorUnavailable as exc:
        # No answer to the replay proves its POSTs created nothing: with a read admitted, the work they may have
        # accepted is bound for this pass's settlement (``accepted_after_refusal``); otherwise all stays pending.
        held, read = accepted_after_refusal(drive_root, gateway, invocation_id, exc) if may_read else (None, {})
        if held is not None:
            if read["action"] == "accepted_start_bound":
                _custody().emit(drive_root, _custody().RECONCILED, read)
            return _custody()._reconcile_one(drive_root, gateway, held, deliberate_terminal=deliberate_terminal)
        status = int(getattr(exc, "status_code", 0) or 0)
        if 400 <= status < 500:  # recorded as this attempt's answer, never as a definite refusal: nothing is retired
            _custody().emit(drive_root, _custody().START_FAILED, {
                "run_id": "", "task_id": task_id, "project_id": record["project_id"],
                "project_retired": False, "reason": f"recovery_refused_{exc.code}",
                "invocation_id": invocation_id, "definite": False,
                "project_retention_reason": "start_outcome_unknown_run_may_exist",
                **session_request_facts(record["request"], selected_subagent_id=record.get("selected_subagent_id", ""),
                    task_id=task_id, route=record.get("route", ""), processing=record.get("processing") or {},
                    row_processing=record.get("row_processing")),
            })
            result = {"invocation_id": invocation_id, "task_id": task_id, "action": "invocation_retained",
                      "reason": "start_refusal_unproven", "lookup": read.get("lookup", "not_read")}
        else:
            result = {"invocation_id": invocation_id, "task_id": task_id,
                      "action": "recovery_unreachable"}
        _custody().emit(drive_root, _custody().RECONCILED, result)
        return result
    run_id = str(handle.get("runId") or handle.get("jobId") or "")
    if not run_id:
        # Queued without an id: durably enqueued, still unnameable. Leave the
        # invocation pending; the next sweep replays the same key and tries again.
        result = {"invocation_id": invocation_id, "task_id": task_id,
                  "action": "recovery_pending"}
        _custody().emit(drive_root, _custody().RECONCILED, result)
        return result
    custody, shape = recovered_custody(drive_root, gateway, record, run_id, _custody().admitted_store_id(handle))
    # The owner may have returned since this pass listed it: a read can already hold the command by its job id.
    bound = bind_started(drive_root, custody, shape=shape, exclusive=True, observed_state=str(handle.get("state") or ""))
    if bound.custody is None or not bound.durable:
        return {"invocation_id": invocation_id, "task_id": task_id, "action": "invocation_retained",
                "reason": "accepted_start_unbound", "lookup": looked["lookup"]}
    if not bound.adopted:
        _mark_root_cost(drive_root, bound.custody)
    return _custody()._reconcile_one(
        drive_root, gateway, bound.custody, deliberate_terminal=deliberate_terminal,
    )


def recovered_custody(drive_root: Any, gateway: Any, record: Dict[str, Any], run_id: str,
                      daemon_store_id: str) -> Tuple[RunCustody, Dict[str, Any]]:
    """The STARTED facts of a run recovered for a pending invocation: ``(custody, shape)``.

    Every fact comes from the invocation's record and its stored ``request`` (the replay's
    body), verbatim; ``daemon_store_id`` is the store whose own answer named the run (a replay
    receipt's ``storeId``, a lookup's, a remote start's task-group read: ``remote_stops``). Current
    access, target validity and model health are never inferred from these old start facts.
    """
    body = record["request"]
    invocation_id, task_id = str(record["invocation_id"]), str(record["task_id"])
    # What an earlier answer about an ordinary start kept for the run it turns out to have (``delegate_unsent_start``).
    kept = {} if _custody().review_owned_source(record.get("source")) else record.get("start_lookup") or {}
    execution = body.get("execution") if isinstance(body.get("execution"), dict) else {}
    scope = body.get("scope") if isinstance(body.get("scope"), dict) else {}
    from ouroboros.delegate_plan import plan_facts
    from ouroboros.execution_domain import engine_key, is_bound_ref, is_peer_ref, recorded_ref

    # The engine this invocation was bound to before its POST (this pass reached it there): the recovered row
    # keeps it, with the store that engine proved, as a fresh start's row does; else a later pass would ask the
    # owned engine about a work, remote or peer run and take its 404 for the run's absence.
    bound = recorded_ref(record)
    peer = is_peer_ref(bound)
    engine = dict(bound) if is_bound_ref(bound) else {}
    if engine and not engine.get("store"):
        proven = getattr(gateway, "engine_ref", None)
        if is_bound_ref(proven) and engine_key(proven)[0] == engine_key(engine)[0] and proven.get("store"):
            engine["store"] = str(proven["store"])
    access = str(body.get("access") or ("readonly" if peer else ""))
    delegated = True if peer else bool(execution.get("delegated"))
    custody = _custody().RunCustody(
        engine_ref=engine,
        run_id=run_id, task_id=task_id, daemon_store_id=str(daemon_store_id or ""),
        window_started_at=str(record.get("requested_at") or kept.get("requested_at") or ""),
        row_effort=record.get("row_effort", kept.get("row_effort")),
        max_seconds=int(record.get("max_seconds") or body.get("maxSeconds") or 0),
        **plan_facts(record),
        route_id=str(record["route"] or ("peer" if peer else body.get("primaryHarness") or "")),
        model=str(body.get("model") or ""),
        profile_id=str(body.get("credentialProfileId") or ""),
        effort=body.get("effort"),
        processing_preference=(record.get("processing") or {}).get("requested"),
        processing_source=(record.get("processing") or {}).get("choice") or {},
        row_processing=record.get("row_processing"),
        project_id=record["project_id"], project_owned=bool(record["project_owned"]),
        project_persistent=_record_persistent(record),
        root_task_id=str(record.get("root_task_id") or ""),
        parent_task_id=str(record.get("parent_task_id") or ""),
        category=str(record.get("category") or ("peer" if peer else "subagent")),
        source=str(record.get("source") or ("peer_letter" if peer else "delegated_subagent")),
        **{key: str(record.get(key) or "") for key in REVIEW_ATTRIBUTION_KEYS},
        # The sweep runs against the canonical root; a recovered run's ledger row
        # belongs there like every other (P34R.1).
        ledger_root=str(drive_root),
        idempotency_key=str(record["idempotency_key"]), invocation_id=invocation_id,
        continuation_of=str(record.get("continuation_of") or ""),
        capture_id=str(record.get("capture_id") or ""),
        snapshot_task_id=str(record.get("snapshot_task_id") or ""),
        selected_subagent_id=str(record.get("selected_subagent_id") or ""),
        config_fingerprint=str(record.get("config_fingerprint") or ""),
        work_order_fingerprint=str(record.get("work_order_fingerprint") or ""),
        work_order_coverage=str(record.get("work_order_coverage") or ""),
        work_order_source_request=(
            dict(record.get("work_order_source_request"))
            if isinstance(record.get("work_order_source_request"), dict) else {}
        ),
        authority_fingerprint=str(record.get("authority_fingerprint") or ""),
        # The C1 isolation binding survives recovery VERBATIM: the recovered
        # run executes in the originally provisioned snapshot (the replayed
        # body's scope.root), so its STARTED row must name that binding or the
        # snapshot and the child's work become GC food once no longer pending.
        snapshot_id=str(record.get("snapshot_id") or ""),
        execution_root=str(record.get("execution_root") or ""),
        baseline_sha=str(record.get("baseline_sha") or ""),
        target_root=str(record.get("target_root") or ""),
        authority_source=str(record.get("authority_source") or ""),
        # Carried opaquely VERBATIM — recovery never re-authorizes a target (R1-2).
        resource_ref=record.get("resource_ref") if isinstance(record.get("resource_ref"), dict) else {},
        # The GRANTED shape on the recovered OBJECT too, not only the row (gate
        # fix 8c): the memo must answer the same lookups the replay does.
        access=access,
        mode=str(body.get("mode") or ""),
        isolation=str(execution.get("isolation") or ""),
        delegated=delegated)
    return custody, {
        # The stored invocation is the single source of a recovered run's facts — the same
        # doctrine the explicit retry path follows.
        "effort": str(body.get("effort") or ""), "access": access,
        "mode": str(body.get("mode") or ""), "isolation": str(execution.get("isolation") or ""),
        "delegated": delegated, "root": str(scope.get("root") or ""),
        "recovered_from_pending_invocation": True,
        "max_seconds": custody.max_seconds,
    }


def _owner_terminal_is_deliberate(drive_root: Any, task_id: str, *,
                                  cancellation_only: bool = False) -> bool:
    """Whether the run's owning task ended ON PURPOSE (owner answer B1-A, the floor
    INVERTED: cancel only behind a verdict).

    True only when the owner's durable result is readable, truly terminal, and its
    execution axis says the task finished by its own decision: a completed, degraded
    or best-effort answer, a failure the agent itself declared, or a cancellation.
    A provider or transport death, a worker crash (``infra_failed``), an interrupted
    row, a missing, unreadable or still-running result all answer False and SPARE
    the run: an undignified nanny death must not kill a healthy paid run, and
    "unknown" is exactly the case the answer is about. No reason-code table and no
    special crash branch: the axis the finalizers already write is the class. The
    spared run keeps the bounds it started with: the ``maxSeconds`` it was sent, else none
    but its own end, a later verdict and the owner's Stop (a run of an unbounded task is
    sent no invented window; ARCHITECTURE, custody).

    Only recorded cancellation speaks for a panel-owned run (#1006) or a lookup-only
    start that may have surfaced after its owner finished. The reviewer's slot window
    and the run's own ``maxSeconds`` still apply. A current interruption of a bound
    ordinary run comes from the killing caller, never from this historical read.
    """
    from ouroboros.outcomes import (
        EXECUTION_BEST_EFFORT,
        EXECUTION_CANCELLED,
        EXECUTION_DEGRADED,
        EXECUTION_FAILED,
        EXECUTION_OK,
        normalize_outcome_axes,
    )
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result

    try:
        result = load_task_result(drive_root, str(task_id or ""))
    except Exception:
        return False
    if not isinstance(result, dict) or str(result.get("status") or "") not in _TRULY_TERMINAL_STATUSES:
        return False
    execution = str((normalize_outcome_axes(result).get("execution") or {}).get("status") or "")
    if cancellation_only:
        return execution == EXECUTION_CANCELLED
    return execution in {EXECUTION_OK, EXECUTION_DEGRADED, EXECUTION_BEST_EFFORT,
                         EXECUTION_FAILED, EXECUTION_CANCELLED}


def _reconcile_collection(drive_root: Any, gateway: Any, custody: RunCustody, *,
                          detail=None) -> Dict[str, Any]:
    """Retain observation and money here; the body's collector owns bulk output and files."""
    from ouroboros.delegate_custody_current import collection_pending, run

    before = run(drive_root, custody.run_id) or custody
    if detail is not None:
        _custody().settle_run(drive_root, gateway, custody, detail)
        _mark_root_cost(drive_root, custody)
    after = run(drive_root, custody.run_id) or before
    _custody().record_settled_unread(drive_root, after)
    result = {"run_id": after.run_id, "task_id": after.task_id,
              "action": "settle_attempted", "settled": after.settled,
              "collection": {"status": "pending" if collection_pending(after) else "collected"},
              **_custody().output_disposition(after)}
    if after != before:
        _custody().emit(drive_root, _custody().RECONCILED, result)
    return result


def _run_stop_facts(cancelled: Dict[str, Any]) -> Dict[str, Any]:
    """Diagnostics beside the custody outcome: a typed refusal, plus the remote receipt when present."""
    remote = {"stop_intent": cancelled["stop_intent"], "cancel_accepted": cancelled.get("accepted") is True,
              "state": str(cancelled.get("state") or "")} if cancelled.get("stop_intent") else {}
    return {**remote, "control_refused": True} if cancelled.get("fault_reason") == _custody().CANCEL_REJECTED_RUN_STILL_LIVE else remote


def _verdict_cancels_run(drive_root: Any, custody: RunCustody, deliberate_terminal: str) -> bool:
    """Only a cancellation explicitly speaks for a reviewer's run (#1006); a recovered run's earlier finish
    does not speak for its later discovery, but a caller's exact interruption does. A kill boundary can name
    its imminent deliberate verdict before the terminal write (`cancel_publication`, `task_lifecycle`);
    the sweep otherwise reads the durable result. Deadline, reap and ordinary completion do not speak for a panel."""
    from ouroboros.remote_stops import owed
    from ouroboros.task_results import STATUS_CANCELLED, STATUS_INTERRUPTED

    recovered = getattr(custody, "resume_start_state", None) is not None
    claimed = (deliberate_terminal == STATUS_CANCELLED if custody.review_owned else
               deliberate_terminal in (STATUS_INTERRUPTED, STATUS_CANCELLED) if recovered else bool(deliberate_terminal))
    return claimed or owed(custody) or _owner_terminal_is_deliberate(
        drive_root, custody.task_id, cancellation_only=recovered or custody.review_owned)


def note_remote_stop_intent(custody: Any) -> str:
    from ouroboros import remote_deadline
    from ouroboros.execution_domain import is_remote_ref, recorded_ref

    ref = recorded_ref(custody)
    if getattr(custody, "settled", False) or not is_remote_ref(ref):
        return ""
    try:
        return remote_deadline.note_stop_requested(custody.run_id, engine_ref=ref)
    except Exception as exc:
        log.warning("Remote Stop intent could not be recorded for %s", custody.run_id, exc_info=True)
        return f"unrecorded:{type(exc).__name__}"


@timed_phase("custody_run", within="release_task_runs")
def _reconcile_one(drive_root: Any, gateway: Any, custody: RunCustody, *,
                   deliberate_terminal: str = "", owner_stop=None, observe_only: bool = False) -> Dict[str, Any]:
    from ouroboros.delegate_resume import observe_bound_state, recovered_cancel_detail
    from ouroboros.execution_domain import is_peer_ref, recorded_ref, run_store_refusal
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.remote_stops import PANIC_STOP_UNCONFIRMED, owed

    c = _custody()
    recovered = getattr(custody, "resume_start_state", None) is not None
    panic_intent = owed(custody)

    def cancel_allowed() -> bool:
        return panic_intent or (not observe_only and _verdict_cancels_run(drive_root, custody, deliberate_terminal))

    if refusal := run_store_refusal(gateway, custody):
        return {"run_id": custody.run_id, "task_id": custody.task_id,
                "action": "cancel_pending" if cancel_allowed() else "unreadable",
                "reason": refusal.code}
    if recovered and cancel_allowed():
        cancelled = c.cancel_and_verify(drive_root, gateway, custody, "owner_task_gone", owner_stop=owner_stop)
        if cancelled.get("terminal_detail") is not None:
            return _reconcile_collection(drive_root, gateway, custody)  # cancel already retained the exact terminal
        action = ("absent" if cancelled["state"] == "absent" else
                  "cancelled" if cancelled["outcome"] == c.CANCEL_CONFIRMED else "cancel_pending")
        result = {"run_id": custody.run_id, "task_id": custody.task_id, "outcome": cancelled["outcome"],
                  "action": action, **_run_stop_facts(cancelled), **c.output_disposition(custody)}
        c.emit(drive_root, c.RECONCILED, result)
        return result
    try:
        detail = gateway.get_run(custody.run_id)
    except ClaudexorUnavailable as exc:
        if c.daemon_says_absent(exc, gateway=gateway, run=custody):
            c.close_absent_run(drive_root, gateway, custody, "reconcile_absent", absence=exc)
            result = {"run_id": custody.run_id, "task_id": custody.task_id, "action": "absent"}
        elif (getattr(exc, "code", "") == "peer_link_unavailable" and is_peer_ref(recorded_ref(custody))
              and not recovered and cancel_allowed()):
            # A linked Ouroboros's letter whose place is Paused here: its content waits, its Stop does not
            # (``cancel_and_verify`` reads it back for that Stop alone, ``delegate_resume.stop_read_run``). A
            # lookup-only start was answered above: only a recorded cancellation stops it, never a Pause here.
            cancelled = c.cancel_and_verify(drive_root, gateway, custody, "owner_task_gone")
            result = {"run_id": custody.run_id, "task_id": custody.task_id, "action": "cancelled",
                      "outcome": cancelled["outcome"], **_run_stop_facts(cancelled), **c.output_disposition(custody)}
        else:
            from ouroboros.delegate_collection import _peer_observation_lost, record_observation_loss

            if _peer_observation_lost(custody, exc):
                record_observation_loss(drive_root, custody, peer_error=exc)
            elif c.daemon_says_absent(exc):  # a 404, but not proved by this run's store above
                record_observation_loss(drive_root, custody)
            else:
                c.record_containment_fault(drive_root, custody, "reconcile_unreadable", f"{exc.code}: {exc}", yields=True)
            result = {"run_id": custody.run_id, "task_id": custody.task_id, "action": "unreadable"}
        # NO capture of a run's own copy here (C1-R2): across the D30 boundary an absent run may
        # still be WRITING its snapshot; an eager capture would freeze an
        # incomplete patch the idempotent core then serves forever. Custody
        # closes, the snapshot survives (undisposed - GC keeps it), the duty
        # surfaces via undisposed_patches(); capture happens at disposition.
        c.emit(drive_root, c.RECONCILED, result)
        return result
    if (c.names_another_run(detail, custody.run_id)
            or recovered and not recovered_cancel_detail(gateway, custody, detail)
            or observe_bound_state(drive_root, custody, c.summary_of(detail).get("state")) is False):
        return {"run_id": custody.run_id, "task_id": custody.task_id, "action": "unreadable"}
    if c.is_terminal(detail):
        if custody.review_owned:
            settled = c.settle_run(drive_root, gateway, custody, detail)
            _mark_root_cost(drive_root, custody)
            c.record_settled_unread(drive_root, custody)
            result = {"run_id": custody.run_id, "task_id": custody.task_id,
                      "action": "settle_attempted", **settled, **c.output_disposition(custody)}
        else:
            return _reconcile_collection(drive_root, gateway, custody, detail=detail)
    elif recovered or not cancel_allowed():
        # The inverted floor (B1-A): a live run outlives every owner terminal that
        # was not a verdict. Two ways to know the verdict, and the caller's is
        # first because a kill boundary audits custody BEFORE it writes its own
        # terminal (the A4 ordering): `deliberate_terminal` is the status that
        # caller is about to write. Everyone else, including the periodic sweep,
        # reads the durable result. Without either, the run stays live: it settles
        # itself through the terminal arm above when it ends, and its snapshot
        # work becomes an undisposed_patches obligation like any other.
        result = {"run_id": custody.run_id, "task_id": custody.task_id, "action": "left_live",
                  "state": str(c.summary_of(detail).get("state") or ""),
                  # A spared reviewer names its owner, so the receipt is not read
                  # as an unexplained survival of the task's own delegation.
                  **({"reason": "review_panel_owns_run"} if custody.review_owned else {}),
                  **c.output_disposition(custody)}
    else:
        cancelled = c.cancel_and_verify(drive_root, gateway, custody, "owner_panic" if panic_intent else "owner_task_gone")
        if panic_intent and cancelled["outcome"] != c.CANCEL_CONFIRMED:  # still owed until proven
            c.record_containment_fault(drive_root, custody, PANIC_STOP_UNCONFIRMED,
                                       f"Emergency Stop's stop is still unconfirmed: {cancelled['outcome']}")
        result = {"run_id": custody.run_id, "task_id": custody.task_id, "action": "cancelled",
                  "outcome": cancelled["outcome"], **_run_stop_facts(cancelled), **c.output_disposition(custody)}
        # settle_run retained a verified terminal read-back. Bulk capture stays
        # with the body or native review owner, including on Stop and Restart.
        # An accepted cancel or absence supplies no terminal execution evidence.
    c.emit(drive_root, c.RECONCILED, result)
    return result
