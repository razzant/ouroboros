"""Owner graceful stop ("Wrap up" / finalize-then-stop, Q1/Q2/Q3=A/Q6=A, 2026-08-15).

The policy half of the S3 cancel-finalization design, kept OUT of the pinned
``supervisor/task_lifecycle.py`` (which keeps a line-neutral dispatch at the
intent sweep) and ``supervisor/queue.py`` (which keeps one typed predicate in
its timeout enforcement):

- the durable cancel intent (``ouroboros/cancel_intents.py``) with
  ``stop_policy=finalize_then_cancel`` is the ONLY owner will — no second
  ledger, timer, or lease;
- the grace episode REUSES the existing coupled ``finalize_now`` control +
  RUNNING-row latch (``task_reaper.request_finalization_grace``), with the
  episode/control identity derived deterministically from the durable stop
  ``request_id`` so watchdog/restart replays never mint a duplicate control;
- ``sweep_cancel_intents`` calls ``sweep_owner_stop_hold`` per open intent:
  before the shared deadline the episode is armed/held (custody NOT fed);
  at the deadline, on a settled result, or after an immediate upgrade the
  generic custody feed proceeds — the existing custody stays the only killer;
- Q6=A cascade: live descendants are hard-settled deepest-first with ZERO paid
  turns through the existing subtree sweep, then only the root's one bounded
  tool-less turn runs over the preserved child results.

Panic and every non-graceful cancel are untouched: absence of the explicit
policy is byte-identical immediate hard cancellation (§13.1).
"""

from __future__ import annotations

import logging
import pathlib
import threading
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

from ouroboros.utils import append_jsonl, utc_now_iso

log = logging.getLogger(__name__)

# The sweep outcome recorded while an owner-stop episode holds an open intent.
OWNER_STOP_HOLDING = "owner_stop_finalizing"

# (intent task, control) of each orchestration pass now running in this process.
_PASSES: set = set()
_PASSES_LOCK = threading.Lock()

_CHILD_PROJECTION_MAX_ROWS = 20


def _parse_ts(raw: Any) -> float:
    text = str(raw or "").replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
        return (parsed if parsed.tzinfo else parsed.replace(tzinfo=timezone.utc)).timestamp()
    except (TypeError, ValueError):
        return 0.0


def _requested_ts(intent: Dict[str, Any]) -> float:
    return _parse_ts(intent.get("requested_at"))


def _drained_ts(intent: Dict[str, Any]) -> float:
    """When the loop actually DELIVERED the finalize control to the model.

    Stamped by the worker's production mailbox drain
    (``cancel_intents.mark_finalize_control_drained``, first drain wins) and
    read back here by the sweep; 0.0 while the control is still undelivered.
    """
    return _parse_ts(intent.get("control_drained_at"))


def owner_stop_deadline_ts(intent: Dict[str, Any], grace_sec: float) -> float:
    """The episode's EFFECTIVE deadline (owner decisions 2026-08-15, 1=A + 2=A).

    Two immutable anchors, never extended by progress:

    - before the finalize control is DELIVERED to the model (no durable drain
      stamp yet): the OUTER safety cap alone applies — stop request time +
      ``OWNER_STOP_OUTER_CAP_SEC`` — so a task inside a long blocking tool
      call keeps its bounded final turn instead of being killed 120s after
      the button press;
    - after delivery: ``min(drain + grace SSOT, request + outer cap)`` — the
      episode budget starts ticking at the drain, and the outer cap still
      bounds the whole episode from the owner's request.

    ``grace_sec<=0`` means the graceful-stop feature is OFF (same semantics
    as ``running_owner_stop_tasks``): NO episode window exists anywhere,
    pre-drain included — never a request+outer-cap window. The sweep then
    feeds custody immediately (the immediate custody path).
    """
    from ouroboros.config import OWNER_STOP_OUTER_CAP_SEC

    if float(grace_sec or 0.0) <= 0:
        return 0.0
    requested = _requested_ts(intent)
    if not requested:
        return 0.0
    outer_deadline = requested + float(OWNER_STOP_OUTER_CAP_SEC)
    drained = _drained_ts(intent)
    if drained:
        return min(drained + float(grace_sec), outer_deadline)
    return outer_deadline


def owner_stop_open(intent: Any) -> bool:
    """Whether an UNCLAIMED finalize-policy intent is still OPEN.

    Open means: the durable intent carries the explicit finalize policy and no
    custody claim holds it (a claim means the kill already started). This is
    the HOLD predicate for the generic timeout rails (§12.2 item 8): a running
    task stays held against the generic idle/finalization-grace machinery while
    the deadline gates the sweep's arm-vs-feed-custody decision
    (``sweep_owner_stop_hold``).  A task's earlier explicit deadline and
    absolute safety ceiling remain independent hard axes; neither the hold nor
    the final model turn may widen them.
    """
    if not isinstance(intent, dict):
        return False
    from ouroboros.cancel_intents import INTENT_CLAIMED, STOP_POLICY_FINALIZE, stop_policy

    if stop_policy(intent) != STOP_POLICY_FINALIZE:
        return False
    return intent.get("state") != INTENT_CLAIMED


def owner_stop_active(intent: Any, *, now: float, grace_sec: float) -> bool:
    """Whether an OPEN graceful stop episode is still inside its window.

    Active means OPEN (``owner_stop_open``) plus the EFFECTIVE deadline
    (``owner_stop_deadline_ts``: outer cap before the control is delivered,
    ``min(drain + grace, request + outer cap)`` after) has not passed.
    Own/descendant progress NEVER extends either anchor (§12.2 item 8).
    Consulted by the SWEEP only (arm vs feed custody); the enforcement hold
    uses the deadline-free ``owner_stop_open`` but still yields to the task's
    explicit deadline and absolute ceiling.
    """
    if not owner_stop_open(intent):
        return False
    deadline = owner_stop_deadline_ts(intent, grace_sec)
    return bool(deadline) and now < deadline


def queue_grace_sec(q: Any) -> float:
    """The shared finalization-grace SSOT as the queue currently holds it."""
    try:
        return float(getattr(q, "FINALIZATION_GRACE_SEC", 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def running_owner_stop_tasks(drive_root: Any, *, grace_sec: float) -> set:
    """Task ids whose OPEN owner-stop intent bypasses generic idle/grace rails.

    Read once per enforcement pass (one small locked projection read), then
    checked per RUNNING row — the typed predicate ``supervisor/queue.py``
    consults before generic spare-withdraw, spare-reset, second-grace,
    silence-attention and reaping branches (§12.2 item 8). The task's explicit
    deadline and absolute safety ceiling are checked separately by the queue
    and never inherit this hold.  Within those hard bounds the hold covers the
    whole open-intent window, including the short expiry window before custody
    consumes the intent, so no generic rail acts on the stopping task.
    ``grace_sec<=0`` means the graceful-stop feature is off (the sweep feeds
    custody immediately), so no hold is needed.
    """
    if float(grace_sec or 0.0) <= 0:
        return set()
    try:
        from ouroboros.cancel_intents import active_intents

        intents = active_intents(drive_root)
    except Exception:
        log.debug("owner-stop enforcement read failed", exc_info=True)
        return set()
    held: set[str] = set()
    for task_id, intent in intents.items():
        if not owner_stop_open(intent):
            continue
        held.add(task_id)
        try:
            from ouroboros.cancel_intents import _validated_single_cancel_target

            held.add(_validated_single_cancel_target(drive_root, task_id))
        except Exception:
            # A corrupt chain must not let the generic timeout rail kill a
            # possible graceful root attempt. Include every live root-shaped
            # row that still names the logical id; the intent sweep will expose
            # the authority failure instead of silently bypassing the hold.
            try:
                from supervisor import queue as q

                with q._queue_lock:
                    for running_id, meta in q.RUNNING.items():
                        task = meta.get("task") if isinstance(meta, dict) else None
                        if (
                            isinstance(task, dict)
                            and str(task.get("root_task_id") or "") == task_id
                            and str(task.get("delegation_role") or "") == "root"
                        ):
                            held.add(str(running_id))
            except Exception:
                log.debug(
                    "owner-stop retry hold resolution failed for %s",
                    task_id,
                    exc_info=True,
                )
    return held


def sweep_owner_stop_hold(q: Any, task_id: str, intent: Dict[str, Any], *, now: float) -> bool:
    """The policy-aware sweep decision for ONE open intent (§12.2 item 9).

    True  = the graceful episode holds this tick: descendants (cascade) are
            hard-settled with zero paid turns, the root's grace episode is
            idempotently armed/held, custody is NOT fed. A pass overlapping
            one already orchestrating this episode (the ingress kick-off and
            a sweep tick) only holds: one control and one owner notice.
    False = the generic custody feed proceeds (immediate policy, hardened
            intent, expired deadline, settled root, or a root that never
            started — pending tasks never buy a model turn).
    """
    grace = queue_grace_sec(q)
    if not owner_stop_active(intent, now=now, grace_sec=grace):
        return False
    try:
        from ouroboros.cancel_intents import (
            _validated_single_cancel_target,
            settled_status,
        )

        physical_task_id = _validated_single_cancel_target(q.DRIVE_ROOT, task_id)
        if _task_hard_bound_reached(q, physical_task_id, now=now):
            # A later graceful-stop request cannot buy a final turn beyond a
            # caller-supplied deadline or the global absolute safety ceiling.
            # Feed the existing cancellation custody instead.
            return False
        if settled_status(q.DRIVE_ROOT, physical_task_id):
            # Natural completion won (or an earlier terminal landed): feed
            # custody so completion-wins settles the intent honestly.
            return False
    except Exception:
        # Unknown lineage/result authority is not permission to bypass the
        # active grace window and feed hard custody.  Hold until the existing
        # durable deadline expires; the outer predicate then releases the
        # generic hard path without extending owner authority indefinitely.
        log.warning("owner-stop settled read failed for %s", task_id, exc_info=True)
        return True
    claim = (task_id, owner_stop_control_id(intent))
    with _PASSES_LOCK:
        if claim in _PASSES:
            return True  # the running pass alone reads, writes and stamps this episode's latch
        _PASSES.add(claim)
    try:
        return orchestrate_graceful_stop(q, task_id, intent, now=now)
    except Exception:
        log.warning("owner-stop orchestration failed for %s", task_id, exc_info=True)
        return True
    finally:
        _PASSES.discard(claim)


def _task_hard_bound_reached(q: Any, task_id: str, *, now: float) -> bool:
    """Mirror the queue's two hard time axes without introducing a new SSOT."""
    from ouroboros.model_wait import execution_elapsed_seconds

    try:
        with q._queue_lock:
            meta = q.RUNNING.get(task_id) if isinstance(q.RUNNING, dict) else None
            if not isinstance(meta, dict):
                return False
            task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
            # The SAME clock the queue's timeout rail reads: wall time minus the
            # quota union minus the separate budget-paused interval (#1196).
            clock = {key: meta.get(key) for key in
                     ("task", "started_at", "model_wait_quota_clock", "budget_paused_sec", "sleep_parked_at")}
        deadline_ts = float(q._task_deadline_ts(task) or 0.0)
        if deadline_ts and now >= deadline_ts:
            return True
        from ouroboros.runtime_limits import resolve_task_execution_timeout_sec
        absolute_ceiling = resolve_task_execution_timeout_sec(task, global_ceiling=q.get_task_abs_ceiling_sec())
        if float(clock.get("started_at") or 0.0) > 0 and absolute_ceiling is not None:
            return execution_elapsed_seconds(clock, now) >= float(absolute_ceiling)
        return False
    except Exception:
        # Unreadable hard-bound authority is not permission to extend a task.
        log.warning(
            "owner-stop hard-bound read failed for %s",
            task_id,
            exc_info=True,
        )
        return True


def kick_graceful_stop(task_id: str) -> None:
    """``begin_graceful_stop`` on a thread of its own: no door waits for it. One that cannot start leaves the durable
    intent to the watchdog."""
    try:
        threading.Thread(target=begin_graceful_stop, args=(task_id,), name=f"owner-stop-{task_id[:8]}", daemon=True).start()
    except Exception:
        log.debug("owner-stop thread failed for %s", task_id, exc_info=True)


def begin_graceful_stop(task_id: str) -> None:
    """Ingress kick-off: run one orchestration pass off the HTTP thread.

    The HTTP handler answered with the immediate durable pending
    acknowledgement already; this pass arms the episode without waiting for the
    ~20s sweep tick. Crash-safe: the durable intent alone replays the whole
    episode through ``sweep_cancel_intents`` -> ``sweep_owner_stop_hold``.
    """
    from supervisor import queue as q

    try:
        from ouroboros.cancel_intents import active_intent
        from supervisor.conversation_lane import failed_boot_presence_intake

        intent = active_intent(q.DRIVE_ROOT, task_id)
        if isinstance(intent, dict) and not sweep_owner_stop_hold(q, task_id, intent, now=time.time()):
            with q._queue_lock:
                meta = q.RUNNING.get(task_id)
            # Nothing runs to be wrapped up: a queued row ends now, not at the watchdog's tick, and after a failed
            # boot there is no watchdog. A resend may have withdrawn the row HTTP saw; custody resolves the miss.
            if meta is None or failed_boot_presence_intake(meta):
                q.drive_cancel_intent_scope(task_id)
    except Exception:
        log.warning("owner-stop ingress orchestration failed for %s", task_id, exc_info=True)


def orchestrate_graceful_stop(q: Any, task_id: str, intent: Dict[str, Any], *, now: float) -> bool:
    """One idempotent hold tick: settle descendants (Q6=A), arm the root episode.

    Returns True while the episode genuinely holds a LIVE running root; a root
    that is pending/missing returns False so custody settles it immediately
    (zero model turns — §13.1).
    """
    from ouroboros.cancel_intents import (
        SCOPE_CASCADE,
        _validated_single_cancel_target,
    )

    cascade = str(intent.get("scope") or "") == SCOPE_CASCADE
    physical_task_id = _validated_single_cancel_target(q.DRIVE_ROOT, task_id)
    descendants_settled = True
    if cascade:
        descendants_settled = _settle_descendants_hard(
            q,
            task_id,
            exclude_task_ids={task_id, physical_task_id},
        )
    with q._queue_lock:
        running_meta = (
            q.RUNNING.get(physical_task_id)
            if isinstance(q.RUNNING, dict) else None
        )
    if not isinstance(running_meta, dict):
        # The in-process direct-chat turn has no RUNNING row but drains the
        # same owner mailbox on the canonical drive: arm its episode from the
        # queue-shaped record the chat agent exposes.
        from ouroboros.task_results import load_task_result
        from supervisor import workers
        from supervisor.cancel_publication import live_presence_row
        from supervisor.queue import task_has_live_ownership

        turn = workers.direct_chat_turn(physical_task_id)
        if turn is None and live_presence_row(row := load_task_result(q.DRIVE_ROOT, physical_task_id) or {}) \
                and task_has_live_ownership(physical_task_id):
            # A live inline Presence turn the shared owner holds drains this control too (#2012); the
            # control needs no intake lock: one its author never drains is never read, and custody
            # settles the intent from that author's own terminal.
            turn = {**row, _PRESENCE_TURN: True}
        if turn is None:
            # PENDING (never started -> zero turns) or gone (miss lane): feed
            # custody. The sweep's generic path settles both shapes.
            return False
        running_meta = {"task": turn, "started_at": float(turn.get("_started_at") or now)}
    if not descendants_settled:
        # The cascade root never receives its paid final turn while a child is
        # still live.  Keep the owner-stop intent open and retry the bounded
        # descendant sweep on the next watchdog tick; expiry still releases
        # the ordinary hard-custody path.
        _forensic(q, task_id, "owner_stop_descendants_pending", intent)
        return True
    return _arm_owner_stop_episode(
        q,
        physical_task_id,
        intent,
        running_meta,
        now=now,
        cascade=cascade,
        logical_task_id=task_id,
    )


_PRESENCE_TURN = "_owner_stop_presence_turn"
_PRESENCE_ARMED: set = set()  # controls this process wrote to Presence turns: one control and toast each


def _settle_descendants_hard(
    q: Any, task_id: str, *, exclude_task_ids: set[str] | None = None,
) -> bool:
    """Q6=A: live descendants are hard-stopped deepest-first, zero paid turns.

    Reuses the existing cascade subtree sweep with the ROOT excluded — each
    descendant gets its own durable intent and custody teardown, per-task
    delivery suppressed (the tree's story is the root's finalization or, on
    expiry, the one cascade summary). Idempotent: a settled subtree yields an
    empty sweep. The root id is fenced FIRST so late descendant admission is
    refused while the root finalizes (§12.2 item 3).
    """
    from supervisor.task_lifecycle import (
        CANCELLED_ROOT_FENCES,
        _cancel_subtree_sweep,
        _live_descendants_locked,
        _prune_cancellation_fences,
    )

    excluded = set(exclude_task_ids or {task_id})
    with q._queue_lock:
        CANCELLED_ROOT_FENCES[task_id] = utc_now_iso()
        _prune_cancellation_fences(protected={task_id})
    try:
        settled = set(excluded)
        # Reuse the ordinary cascade's bounded re-sweep shape.  The root and
        # its physical retry leaf are pre-settled only for this descendant
        # pass, so every other live node is hard-stopped deepest-first.
        for _sweep in range(4):
            _cancelled, outcomes = _cancel_subtree_sweep(
                q, task_id, settled,
            )
            settled.update(
                child_id
                for child_id, outcome in outcomes.items()
                if outcome in q._CANCEL_TERMINALIZED
            )
            if not outcomes:
                break
        with q._queue_lock:
            remaining = {
                str(row.get("task_id") or "")
                for row in _live_descendants_locked(q, task_id)
                if str(row.get("task_id") or "") not in excluded
            }
        if remaining:
            log.warning(
                "owner-stop descendants remain live for %s: %s",
                task_id,
                sorted(remaining),
            )
            return False
        return True
    except Exception:
        log.warning("owner-stop descendant sweep failed for %s", task_id, exc_info=True)
        return False


def owner_stop_control_id(intent: Dict[str, Any]) -> str:
    """Deterministic episode/control identity from the durable stop request."""
    return f"ownerstop:{str(intent.get('request_id') or '')}"


def owner_stop_terminal_fields(drive_root: Any, task_id: str) -> Dict[str, Any]:
    """The stop a turn that took the owner-stop rail ended on, for its terminal record.

    Stop now on an in-process turn and Wrap up both end the loop under the one
    ``owner_requested_finalization`` reason, so the durable intent, still open
    while the turn publishes its terminal, is where the command is known. The
    result carries the ``cancel_origin`` a settled cancel records
    (``cancel_publication._intent_outcome_fields``) plus the effective
    ``stop_policy``: Stop now pressed during a Wrap up reads ``immediate``. An
    absent or unreadable intent answers ``{}``, and the record keeps its
    generic reading instead of an invented command.
    """
    from ouroboros.cancel_intents import active_intent, resolve_owner_stop_intent, stop_policy
    from supervisor.cancel_publication import _intent_outcome_fields

    try:
        key, intent = task_id, active_intent(drive_root, task_id)
        if not intent:
            key, intent = resolve_owner_stop_intent(drive_root, task_id)
    except Exception:
        log.debug("owner-stop origin unreadable for %s", task_id, exc_info=True)
        return {}
    origin = _intent_outcome_fields(intent).get("cancel_origin") if intent else None
    if not origin:
        return {}
    fields = {"cancel_origin": {**origin, "stop_policy": stop_policy(intent)}}
    request_id = origin.get("request_id")
    if key != task_id and intent.get("task_id") == key and request_id and request_id == intent.get("request_id"):
        fields["cancel_origin_copy"] = {"task_id": key, "request_id": request_id}
    return fields


def owner_stop_origin(drive_root: Any, task_id: str) -> Dict[str, Any]:
    """The cause alone, for consumers that do not project schedule controls."""
    return owner_stop_terminal_fields(drive_root, task_id).get("cancel_origin", {})


def owner_stop_ending(record: Dict[str, Any]) -> tuple:
    """``(command, ending)`` a record of the owner-stop rail reads with; twin: ``ownerStopEnding``.

    The command is the typed stop ``owner_stop_origin`` put on its terminal
    (``cancel_origin.stop_policy``): ``stop_now`` or ``wrap_up``. The ending is
    ``stop`` for Stop now and for a request to finish that got no final answer
    (its own failed execution, an outage's too), ``summary`` for the answer it
    got; a record without a command cannot say which button it was. ``""`` for
    any other reason, except a provider wait ended by its recorded accepted Stop
    control.
    The one classification of an ending (``outcome_ending``) reads it.
    """
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION

    origin = record.get("cancel_origin") if isinstance(record.get("cancel_origin"), dict) else {}
    command = {"immediate": "stop_now", "finalize_then_cancel": "wrap_up"}.get(str(origin.get("stop_policy") or ""), "")
    reason = str(record.get("reason_code") or "")
    if reason == "provider_unavailable" and command == "stop_now" and origin.get("control_reason") == REASON_OWNER_STOPPED_DIRECT_TURN:
        return command, "stop"  # the accepted control ended this wait; provider facts remain
    if reason != REASON_OWNER_REQUESTED_FINALIZATION:
        return "", ""
    axes = record.get("outcome_axes") if isinstance(record.get("outcome_axes"), dict) else {}
    execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
    unanswered = str(execution.get("status") or "") in {"failed", "infra_failed"}
    return command, "stop" if command == "stop_now" or unanswered else "summary"


# The finalize control custody writes for a STOPPED in-process direct-chat turn
# (immediate policy). The loop's forced-finalization branch recognizes it and
# ends the turn WITHOUT a further model call: a retained delivery candidate or
# the typed fallback text — the honest twin of killing a worker.
REASON_OWNER_STOPPED_DIRECT_TURN = "owner_stopped_direct_chat_turn"
# The host's own stop of an inline turn (a pool teardown or a managed update, ``inline_carrier.arm_inline_stop``)
# writes that same control with this typed second line naming its technical source, inside the one published frame:
# whichever reader takes the frame first knows whose stop it is. My human's Stop writes none; readers that act on
# the control read its first line alone, so the rail, its priorities and its zero calls stay one.
HOST_STOP_PREFIX = "host_stop_source: "


def host_stop_source(control_text: Any) -> str:
    """The technical source a host-written stop control names (``HOST_STOP_PREFIX``), ``""`` for any other text."""
    from ouroboros.owner_continue import TECHNICAL_CANCEL_SOURCES

    lines = str(control_text or "").splitlines()
    if (len(lines) < 2 or lines[0].strip() != REASON_OWNER_STOPPED_DIRECT_TURN
            or not lines[1].startswith(HOST_STOP_PREFIX)):
        return ""
    source = lines[1][len(HOST_STOP_PREFIX):].strip()
    return source if source in TECHNICAL_CANCEL_SOURCES else ""


def host_stop_origin(source: Any) -> Dict[str, Any]:
    """The ``cancel_origin`` a turn the host stopped (``host_stop_source``) records: the host's, never my human's."""
    return {"source": str(source), "control_reason": REASON_OWNER_STOPPED_DIRECT_TURN} if source else {}


def restart_return_named(drive_root: Any, task_id: str) -> bool:
    """Whether a planned Restart named ``task_id`` to return (``#6845``).

    The naming receipt is durable and is published before the pool teardown, so
    both the dying attempt and its successor can ask it. Fail-closed: an
    unreadable, malformed or unprepared receipt proves no return, and a host
    shutdown control keeps its ordinary meaning for work that was not selected.
    """
    try:
        from ouroboros.delegate_recovery import active_restart_transaction
        from ouroboros.delegate_restart_records import EXIT_ACK, RETURN_BOUND, return_task_names

        row = active_restart_transaction(drive_root)
        if not isinstance(row, dict) or not row or str(row.get("status") or "") not in {
                "prepared", EXIT_ACK, RETURN_BOUND}:
            return False
        return str(task_id) in return_task_names(row)
    except Exception:
        log.debug("Restart return naming unreadable for %s; host stop keeps its meaning", task_id, exc_info=True)
        return False


def revoke_host_shutdown_controls(drive_root: Any, task_id: str) -> bool:
    """Revoke host-named ``finalize_now`` frames a dead attempt's shutdown wrote (``#6845``).

    Only frames whose first line is the host stop and whose typed second line
    names a technical source are revoked; an owner's control (no host line) and
    every other reason stay live, so a concurrent actual Stop still wins.
    Returns True when no host control remains live (or none was written); False
    when a revocation could not be confirmed.
    """
    try:
        from ouroboros.owner_mailbox import (
            KIND_CONTROL_REVOKED, KIND_FINALIZE_NOW, _mailbox_path, mail_records, revoke_owner_control,
        )

        root = pathlib.Path(drive_root)
        rows = mail_records(_mailbox_path(root, str(task_id)))
    except Exception:
        log.debug("Host shutdown controls for %s could not be read", task_id, exc_info=True)
        return False
    revoked = {str(row.get("text") or "") for row in rows if row.get("kind") == KIND_CONTROL_REVOKED}
    ok = True
    for row in rows:
        if row.get("kind") != KIND_FINALIZE_NOW or not row.get("msg_id") or str(row["msg_id"]) in revoked:
            continue
        text = str(row.get("text") or "")
        if (text.splitlines()[:1] and text.splitlines()[0].strip() == REASON_OWNER_STOPPED_DIRECT_TURN
                and host_stop_source(text)):
            if revoke_owner_control(root, str(task_id), str(row["msg_id"])):
                revoked.add(str(row["msg_id"]))
            else:
                ok = False
    return ok


def runner_reads_stop(waiter: Any) -> bool:
    """A Presence author reads its own Stop wherever it runs: no custody kill ends it once witnessed (#2012)."""
    task = getattr(waiter, "task", None)
    return isinstance(task, dict) and bool(task.get("_presence_turn"))


def in_process_stop_now(owner_ctx: Any) -> Optional[bool]:
    """Whether Stop now holds the in-process turn ``owner_ctx`` acts for (an inline Presence or a direct
    chat turn, whose Stop kills no process): its open immediate intent, one read. A pooled worker reads
    nothing (its Stop is the kill), except a Presence author, its lane's or a moved turn's in a pool worker:
    custody leaves a witnessed author's Stop to its runner there too (#2012, ``cancel_publication.runner_takes_stop``).
    ``None`` is unknown, never "no Stop": the projection, or this turn's
    own row in it, cannot be read, and nothing bounds how long that lasts; another row's damage hides no
    Stop of this turn. A running in-slot wait and a command wait poll it (``_await_messages``,
    ``shell_process.communicate_or_stop``)."""
    waiter = getattr(owner_ctx, "model_wait_context", None)
    if waiter is None or (getattr(waiter, "worker_slot_held", True) and not runner_reads_stop(waiter)):
        return False
    from ouroboros.cancel_intents import STOP_POLICY_IMMEDIATE, read_active_intents, stop_policy

    task_id = str(waiter.task_id or "").strip()
    if not task_id:
        return None  # no turn identity to read: unknown, as a refused read
    intents, unseen = read_active_intents(waiter.canonical_root)
    if unseen is None or task_id in unseen:
        return None
    intent = intents.get(task_id)
    if not isinstance(intent, dict) or stop_policy(intent) != STOP_POLICY_IMMEDIATE:
        return False
    # Keep the same observation as TaskModelWait.control_reason for a command interrupted here.
    waiter.control_origin = {"source": intent.get("source"), "stop_policy": STOP_POLICY_IMMEDIATE}
    return True


def presence_stop_now(owner_ctx: Any) -> bool:
    """Whether Stop now holds the inline Presence turn whose final answer closes its admission.

    Its custody writes no control and leaves the open intent to the turn (#2012), whose dispatch
    gate reads it before each call; a call already sent can still return that answer, so each
    closing admission (the ordinary, the forced, an authored stop's at a hard rail) reads it once
    more, as ``_handle_model_wait_control`` does. A pooled worker (its Stop is the kill) and a
    direct turn (custody's control) keep their own rails; an unknown read answers False here.
    """
    task = getattr(getattr(owner_ctx, "model_wait_context", None), "task", None)
    return bool(isinstance(task, dict) and task.get("_presence_turn") and in_process_stop_now(owner_ctx))


def _mark_owner_stop_control_drained(
    owner_ctx: Any, drive_root: Optional[pathlib.Path], task_id: str,
) -> bool:
    """Stamp the owner-stop finalize control's DELIVERY on the durable intent.

    The intent lives on the CANONICAL data root (``budget_drive_root`` first;
    a forked task's mailbox drive differs). Idempotent (first drain wins). A
    failed stamp is retried ONCE; still unconfirmed, a typed forensic event
    is appended and no extended budget is assumed: the sweep keeps the
    request+outer-cap deadline, and ``_owner_stop_window_elapsed`` reads the
    same unstamped intent, bounding the worker by that anchor."""
    try:
        from ouroboros.cancel_intents import (
            mark_finalize_control_drained,
            resolve_owner_stop_intent,
        )

        root = (
            str(getattr(owner_ctx, "budget_drive_root", "") or "")
            or (str(drive_root) if drive_root is not None else "")
        )
        if not (root and task_id):
            return False
        root_path = pathlib.Path(root)
        for _ in range(2):
            if mark_finalize_control_drained(root_path, task_id):
                return True
            _intent_task_id, row = resolve_owner_stop_intent(root_path, task_id)
            if isinstance(row, dict) and str(row.get("control_drained_at") or ""):
                return True  # already stamped: the durable anchor is confirmed
            if not isinstance(row, dict) or not row:
                # The same stop request was hardened/settled while this
                # mailbox row was being drained.  It is a stale control, not a
                # persistence failure and must not buy a final model turn.
                return False

        append_jsonl(root_path / "logs" / "events.jsonl", {
            "ts": utc_now_iso(), "type": "owner_stop_stamp_failed",
            "task_id": task_id,
        })
        return False
    except Exception:
        log.debug("owner-stop drain stamp failed for %s", task_id, exc_info=True)
        return False


def _owner_stop_control_is_current(
    owner_ctx: Any,
    drive_root: Optional[pathlib.Path],
    task_id: str,
    control_msg_id: str,
) -> bool:
    """Whether this deterministic mailbox control still names the live policy."""
    try:
        from ouroboros.cancel_intents import resolve_owner_stop_intent

        root = (
            str(getattr(owner_ctx, "budget_drive_root", "") or "")
            or (str(drive_root) if drive_root is not None else "")
        )
        if not (root and task_id and control_msg_id):
            return False
        _intent_task_id, intent = resolve_owner_stop_intent(
            pathlib.Path(root), task_id,
        )
        return bool(intent) and owner_stop_control_id(intent) == str(control_msg_id)
    except Exception:
        log.debug(
            "owner-stop control validation failed for %s",
            task_id,
            exc_info=True,
        )
        return False


def _narrow_round_deadline(ctx: Any, candidate: Any) -> Optional[float]:
    """Apply a later control deadline without ever widening task authority."""
    try:
        deadline = float(candidate)
    except (TypeError, ValueError, OverflowError):
        return ctx.deadline_ts
    current = ctx.deadline_ts
    if current is None:
        ctx.deadline_ts = deadline
    else:
        try:
            ctx.deadline_ts = min(float(current), deadline)
        except (TypeError, ValueError, OverflowError):
            ctx.deadline_ts = deadline
    return ctx.deadline_ts


def _owner_stop_window_elapsed(ctx: Any) -> bool:
    """Bind and check the owner-stop deadline."""
    try:
        from ouroboros import task_pacing
        from ouroboros.cancel_intents import (
            STOP_POLICY_FINALIZE,
            resolve_owner_stop_intent,
            stop_policy,
        )

        root = getattr(ctx, "status_drive_root", None) or ctx.drive_root
        if root is None or not ctx.task_id:
            return False
        _intent_task_id, intent = resolve_owner_stop_intent(
            pathlib.Path(root), ctx.task_id,
        )
        if not isinstance(intent, dict) or stop_policy(intent) != STOP_POLICY_FINALIZE:
            return False
        deadline = owner_stop_deadline_ts(
            intent, float(task_pacing.get_finalization_grace_sec()),
        )
        if deadline:
            effective_deadline = _narrow_round_deadline(ctx, deadline)
            return time.time() >= float(effective_deadline)
        return True
    except Exception:
        log.debug("owner-stop window check failed for %s", ctx.task_id, exc_info=True)
        return False


def revoke_hardened_owner_stop_control(
    q: Any, task_id: str, intent: Dict[str, Any],
) -> bool:
    """Best-effort retract an unread graceful control after Stop-now hardens it.

    The durable immediate policy is the authority and cancellation proceeds
    even if mailbox cleanup fails.  This helper removes the ordinary queued
    case through the existing append-only revocation protocol and clears the
    paired RUNNING latch without emitting the unrelated "task resumed" toast.
    The loop independently validates the current durable policy at drain time,
    closing the race where the control was already read.
    """
    try:
        from ouroboros.cancel_intents import (
            STOP_POLICY_IMMEDIATE,
            _validated_single_cancel_target,
            stop_policy,
        )

        if (
            stop_policy(intent) != STOP_POLICY_IMMEDIATE
            or not str(intent.get("hardened_at") or "")
        ):
            return False
        physical_task_id = _validated_single_cancel_target(
            q.DRIVE_ROOT, task_id,
        )
        control_id = owner_stop_control_id(intent)
        with q._queue_lock:
            meta = q.RUNNING.get(physical_task_id)
            if not isinstance(meta, dict):
                return False
            if str(meta.get("finalization_control_msg_id") or "") != control_id:
                return False
            task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
            task_drive = q._task_drive_for_task(task, physical_task_id)
        from ouroboros.owner_mailbox import revoke_owner_control

        if not revoke_owner_control(
            pathlib.Path(task_drive), physical_task_id, control_id,
        ):
            return False
        with q._queue_lock:
            current = q.RUNNING.get(physical_task_id)
            if (
                isinstance(current, dict)
                and str(current.get("finalization_control_msg_id") or "")
                == control_id
            ):
                current.pop("finalization_requested_at", None)
                current.pop("finalization_reason", None)
                current.pop("finalization_control_msg_id", None)
                q.RUNNING[physical_task_id] = current
        _forensic(q, task_id, "owner_stop_control_revoked_on_hardening", intent)
        return True
    except Exception:
        log.warning(
            "owner-stop hardened-control revocation failed for %s",
            task_id,
            exc_info=True,
        )
        return False


def _arm_owner_stop_episode(
    q: Any, task_id: str, intent: Dict[str, Any], running_meta: Dict[str, Any],
    *, now: float, cascade: bool, logical_task_id: str = "",
) -> bool:
    """Idempotently arm the coupled finalize_now control + RUNNING latch."""
    from supervisor.conversation_lane import failed_boot_presence_intake
    from supervisor.task_reaper import request_finalization_grace
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION

    control_id = owner_stop_control_id(intent)
    direct_turn: Optional[Dict[str, Any]] = None
    with q._queue_lock:
        meta = q.RUNNING.get(task_id)
        if failed_boot_presence_intake(meta):
            return False  # no author can read finalize_now; use ordinary pre-start custody
        if not isinstance(meta, dict):
            # The in-process direct-chat turn: the caller synthesized
            # ``running_meta`` from the chat agent's record; its armed-control
            # latch lives on that record (``workers.stamp_direct_chat_turn``).
            # A witnessed Presence turn's latch is ``_PRESENCE_ARMED``.
            candidate = running_meta.get("task") if isinstance(running_meta, dict) else None
            if not (isinstance(candidate, dict) and (candidate.get("_is_direct_chat") or candidate.get(_PRESENCE_TURN))):
                return False
            direct_turn = candidate
            meta = running_meta
        task = meta.get("task") if isinstance(meta.get("task"), dict) else {}
        latch = meta if direct_turn is None else task
        if str(latch.get("finalization_control_msg_id") or "") == control_id or (
                task.get(_PRESENCE_TURN) and control_id in _PRESENCE_ARMED):
            return True  # already armed; the mailbox drain dedupes by msg_id
        chat_id = int(task.get("chat_id") or 0)
        task_drive = q._task_drive_for_task(task, task_id)
    control_text = REASON_OWNER_REQUESTED_FINALIZATION
    if cascade:
        projection = _child_result_projection(q, logical_task_id or task_id, receipt_task_id=task_id, stop=(
            str(intent.get("task_id") or logical_task_id or task_id), str(intent.get("request_id") or "")))
        if projection:
            control_text = f"{control_text}\n{projection}"
    grace_deadline = owner_stop_deadline_ts(intent, queue_grace_sec(q))
    remaining = max(0, int(grace_deadline - now)) if grace_deadline else 0
    def _write_control(_turn: Any = None) -> str:
        from ouroboros.host_notice import phrase
        text, said = phrase(
            "finalization_grace", "The owner asked task {task_id} to summarize and stop. One final "
            "answer is being produced now (≤{seconds}s); Stop now remains available and escalates the same stop "
            "request immediately.", task_id=task_id, seconds=remaining)
        return request_finalization_grace(
            pathlib.Path(task_drive), task_id, REASON_OWNER_REQUESTED_FINALIZATION,
            chat_id=chat_id, stamp=int(_requested_ts(intent) or now),
            control_msg_id=control_id, control_text=control_text, task=task, once=True,
            toast=(f"⏳ {text}", said),
        )

    if task.get(_PRESENCE_TURN):
        # Its drain re-reads the durable intent (handle_finalize_now_entry), so a
        # hardened Stop now or a settled turn never buys the final turn.
        if written := _write_control():
            _PRESENCE_ARMED.add(written)
    elif direct_turn is not None:
        # Atomic against the turn's completion (its admission lock): a turn
        # that already ended arms nothing — custody settles it on the sweep.
        from supervisor import workers

        armed = workers.arm_direct_chat_turn(
            task_id, _write_control,
            latch_key="finalization_control_msg_id",
            finalization_requested_at=_requested_ts(intent) or now,
            finalization_reason=REASON_OWNER_REQUESTED_FINALIZATION,
        )
        if armed is None:
            return False
        written = str(armed.get("finalization_control_msg_id") or "")
    else:
        written = _write_control()
    if not written:
        # The control write failed; hold anyway (the deadline still bounds the
        # episode) and let the next sweep tick retry the same deterministic id.
        _forensic(q, task_id, "owner_stop_arm_failed", intent)
        return True
    with q._queue_lock:
        meta = q.RUNNING.get(task_id)
        if isinstance(meta, dict):
            meta["finalization_requested_at"] = _requested_ts(intent) or now
            meta["finalization_reason"] = REASON_OWNER_REQUESTED_FINALIZATION
            meta["finalization_control_msg_id"] = written
            q.RUNNING[task_id] = meta
    _forensic(q, task_id, "owner_stop_armed", intent)
    return True


def graceful_completion_delivery(q: Any, task_id: str, intent: Dict[str, Any]) -> Optional[bool]:
    """None owes the tree receipt; a completed Wrap up owes only its own answer (Q4=A).

    True means accounted, including parent handoff and quiet finishes. False leaves
    the Stop open: a saved result alone does not prove that its send was registered.
    """
    from ouroboros.cancel_intents import STOP_POLICY_FINALIZE, _validated_single_cancel_target, stop_policy
    from ouroboros.headless import terminal_task_files_ready
    from ouroboros.task_results import STATUS_COMPLETED, load_task_result
    from supervisor.cancel_publication import _register_owed_terminal_delivery

    if stop_policy(intent) != STOP_POLICY_FINALIZE:
        return None
    physical_task_id = _validated_single_cancel_target(q.DRIVE_ROOT, task_id)
    stored = load_task_result(q.DRIVE_ROOT, physical_task_id, strict=True) or {}
    if stored.get("status") != STATUS_COMPLETED:
        return None
    if not terminal_task_files_ready(q.DRIVE_ROOT, stored, stored):
        return False  # file recovery still owes the body, not a quiet finish or a missing room
    owed = _register_owed_terminal_delivery(q, stored, physical_task_id, stored, deliver=True)
    if owed:
        _forensic(q, task_id, "owner_stop_summary_suppressed", intent)
    return owed


def _forensic(q: Any, task_id: str, event: str, intent: Dict[str, Any]) -> None:
    try:
        append_jsonl(
            pathlib.Path(q.DRIVE_ROOT) / "logs" / "supervisor.jsonl",
            {"ts": utc_now_iso(), "type": "owner_stop", "event": event,
             "task_id": task_id, "request_id": str(intent.get("request_id") or "")},
        )
    except Exception:
        log.debug("owner-stop forensic append failed for %s", task_id, exc_info=True)


def _child_result_projection(q: Any, task_id: str, *, receipt_task_id: str = "", stop: tuple = ()) -> str:
    """Q6=A: persist full Wrap up facts, then project the root's ONE bounded final input.

    Membership is the cascade ancestry walk (``terminal_delivery._cascade_descendant_rows``),
    DELIBERATELY including settled-cancelled children (§12.2 item 4); the receipt keeps every
    child and run, the projection counts what it omits. No ledger is added. ``stop`` is the
    cascade intent's (task id, request id), the identity of the receipt's card row."""
    from ouroboros.owner_stop_receipt import capture_receipt, receipt_text
    from supervisor.terminal_delivery import _cascade_descendant_rows

    try:
        gaps: list = []
        rows = _cascade_descendant_rows(pathlib.Path(q.DRIVE_ROOT), task_id, strict=True, gaps=gaps)
        audit = capture_receipt(pathlib.Path(q.DRIVE_ROOT), receipt_task_id or task_id, rows,
                                gap="; ".join(gaps), stop=stop)
        return receipt_text(audit, prompt=True, max_rows=_CHILD_PROJECTION_MAX_ROWS)
    except Exception:
        log.warning("owner-stop retained-work receipt unavailable for %s", task_id, exc_info=True)
        try:
            audit = capture_receipt(pathlib.Path(q.DRIVE_ROOT), receipt_task_id or task_id, {},
                                    gap="child_receipt_unavailable", stop=stop)
            return receipt_text(audit, prompt=True)
        except Exception:
            return "[CHILD_RESULTS] Retained child work could not be verified; saved work is unknown."


def handle_finalize_now_entry(entry, owner_ctx, drive_root, task_id, controls) -> None:
    """Apply a drained KIND_FINALIZE_NOW mailbox control (extracted verbatim
    from the loop's drain dispatch; the stop-control currency/latch checks
    belong beside the rest of the owner-stop semantics in this module).

    Sets ``controls["finalize_now"]`` (and the deadline timestamp for the
    non-owner-stop reason) unless the owner-stop control is stale or its
    first-drain latch was already spent.
    """
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
    from ouroboros import task_pacing

    text = str(entry.get("text") or "deadline")
    first_line = text.splitlines()[0].strip() if text else ""
    if (first_line == REASON_OWNER_STOPPED_DIRECT_TURN and host_stop_source(text)
            and restart_return_named(drive_root, task_id)):
        # A shutdown request to the previous executor, not a Stop of this
        # return: the Restart already selected it, so the frame must not
        # finalize the attempt that drains it (#6845). An owner's control
        # (no host line) never reaches this branch.
        if owner_ctx is not None:
            owner_ctx._host_stop_source = ""
        return
    if first_line == REASON_OWNER_REQUESTED_FINALIZATION:
        if not _owner_stop_control_is_current(
            owner_ctx, drive_root, task_id, str(entry.get("msg_id") or ""),
        ):
            return
        # Owner-stop budget starts at delivery; first drain wins.
        if not _mark_owner_stop_control_drained(owner_ctx, drive_root, task_id):
            return
        if not _owner_stop_control_is_current(
            owner_ctx, drive_root, task_id, str(entry.get("msg_id") or ""),
        ):
            return
    else:
        opened = parse_deadline_ts(entry.get("ts"))
        if opened is not None:
            controls["finalize_deadline_ts"] = (
                opened.timestamp()
                + task_pacing.effective_finalization_reserve_sec(owner_ctx)
            )
    if owner_ctx is not None:  # the accepted frame's own host source, "" for any other: no stamp can trail it
        owner_ctx._host_stop_source = host_stop_source(text)
    controls["finalize_now"] = text
