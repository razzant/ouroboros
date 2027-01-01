"""One due schedule occurrence becomes at most one admitted root (#1315).

The occurrence lives on the EXISTING carriers — the schedule row, the task
result and the queue snapshot — never a second ledger or scheduler:

- row ``occurrence``: ``{token, task_id, due_at, fingerprint, phase: claimed|admitted}``;
- row ``hold``: ``{reason, detail, since, retry_after}`` — a typed WAIT (capacity,
  a broken or protected folder, an unknown fact; a known folder that is only absent
  starts instead, with ``workspace_availability``). A wait mints no failed root, no
  ``failure_count`` and no room message; ``manage_schedules`` and the Activity
  schedule list show it, and the mind decides whether to say anything;
- task result ``schedule_admission``: ``{schedule_id, token, due_at, status,
  dispatch: none|possible, task}`` — the frozen task an accepted occurrence runs;
- ``metadata.schedule_occurrence``: identity, timing, room proof, previous outcome and any labelled watch data.

Read receipts and prepare resources off-lock. Under queue+table locks recheck signatures,
identity, edits and policy, enqueue, commit the receipt, advance the row and save the snapshot
(False counts as failure). A failed durable step unqueues; recover only from durable facts.
Confirmed contention defers the same identity without a hold. Before handoff the launcher
writes ``dispatch=possible`` with the Project mark (``dispatch_projection``,
``worker_assignment._commit_launch``). Only orphan/custody recovery owns a possible start;
external effects need not be exactly once.

A claimed occurrence with no result and no dispatch mark may prepare again once
absent from the locked live queue: enqueue alone cannot reach a worker, and
snapshot restore requires the matching receipt. The same token and task id
survive restart; no process-local witness is needed. Unreadable or foreign
results and admitted rows with missing receipts remain unknown. Dispatch
possibility lives monotonically on the row and receipt, so a first attempt whose
receipt still says none never reached a worker (``first_dispatch_unsent``); restore
holds a positive one visibly (``restore_verdict``). Retention removal reads the
receipt from the table's exact root and preserves accepted or unknown obligations.

A refusal at admission is a hold, not a stored witness. An older admission
consumes only its own firing point, never a later authored one. A custody re-run
of an already-possible occurrence is marked again even after its row is deleted
or a successor occurrence replaced it.

A recurring row that waited keeps ONE overdue occurrence (no catch-up burst) and,
once admitted, moves to the next FUTURE cron point: a delayed run may land
between two cron instants. That reading of "the row waits" is the author's. A
recurring schedule's end (``until``) drops an unstarted claim and stops that
overdue occurrence; an accepted receipt never meets it (``schedule_time``).
A claim marks the fork it makes (``_claim_fork``); the table write that discards it unaccepted
keeps the task ID and token of a fork so marked until rollback removes that drive or it is gone.
"""

from __future__ import annotations

import contextlib
import copy
import datetime
import hashlib
import json
import logging
import pathlib
import re
import uuid
from typing import Any, Callable, Dict, List, Literal, Optional

from ouroboros.confined_files import read_confined_json, root_spellings
from ouroboros.headless import task_state_dir
from ouroboros.schedule_contract import PLACE_CAPTURE_SHA, place_capture_sha, task_followup_row
from ouroboros.utils import atomic_write_json, utc_now_iso
from supervisor.task_ownership import TaskOwnershipRead, BUSY, CHANGED

log = logging.getLogger(__name__)

# Host-owned row fields: never authored by a template; admission mints task facts.
OCCURRENCE_FIELDS = ("occurrence", "hold", "continuation_of", "delete_requested_at",
                     "delete_requested_by", "delete_reason", "last_outcome", "previous_run_open")
_FINGERPRINT_FIELDS = ("task", "trigger", "timezone", "cron", "name", "description", "enabled", "manual_override",
                       "followup_origin", "followup_relation", "writer_kind", "writer_origin")
_SETTLED = "settled"
_DISCARDED_PREPARATIONS = "discarded_preparations"
_FORK_CLAIM = ("data", "state", "schedule_claim.json")  # inside a claim's fork: the claim that made it
_CLAIM_ID = re.compile(r"[0-9a-f]{16}")


def _queue():
    from supervisor import queue

    return queue


def contention(error: Optional[BaseException]) -> bool:
    """A temporary acquisition gap an automatic pass defers on, never unknown authority:
    confirmed store contention (rolled back or a read) or a held table, cancellation or
    launch lock, also when a reader wrapped it. Other ``StoreBusy`` reasons, corrupt,
    foreign and policy refusals keep their own meaning."""
    from ouroboros.owner_pause import LaunchBusy
    from supervisor.workspace_preparation import store_contention

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if store_contention(error) or (isinstance(error, (LaunchBusy, TimeoutError))
                                       and getattr(error, "reason", "") == "contention"):
            return True
        error = error.__cause__
    return False


def unanswered_read(error: Optional[BaseException]) -> bool:
    """A read that gave no answer yet (I/O, a busy store, contention), also when a reader wrapped it; bytes read as
    missing, corrupt or refused are an answer."""
    from gzip import BadGzipFile
    from ouroboros.evidence_packs import SidecarCorrupt
    from ouroboros.store import StoreBusy

    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if contention(error) or isinstance(error, StoreBusy) or (
                isinstance(error, OSError) and not isinstance(error, (FileNotFoundError, BadGzipFile, SidecarCorrupt))):
            return True
        error = error.__cause__
    return False


def fingerprint(record: Dict[str, Any], *, extra_fields: tuple[str, ...] = ()) -> str:
    """What the owner/agent authored for this row; extra fields bind a separate use without changing claim hashes."""
    body = {key: record.get(key) for key in (*_FINGERPRINT_FIELDS, *extra_fields)}
    if record.get("watch") is not None:
        body["watch"] = record["watch"]  # a watch's bound read: a rebind reconsiders an unstarted claim
    if record.get("until"):
        body["until"] = record["until"]  # so does a changed end; rows without one keep their hashes
    if record.get("assignment_writer_recorded") is True:
        body["assignment_writer_recorded"] = True  # legacy fingerprints keep their exact meaning
    if record.get("retarget_recovered_resource") is True:
        body["retarget_recovered_resource"] = True
    if record.get(PLACE_CAPTURE_SHA):
        body[PLACE_CAPTURE_SHA] = record[PLACE_CAPTURE_SHA]
    return hashlib.sha256(json.dumps(body, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def remember_claim_basis(record: Dict[str, Any]) -> None:
    """Keep a legacy claim's pre-edit basis before an existing owner changes the row."""
    if isinstance(record.get("occurrence"), dict):
        record["occurrence"] = {"fingerprint": fingerprint(record), **record["occurrence"]}


def holding(record: Dict[str, Any], now: datetime.datetime) -> bool:
    hold = record.get("hold") if isinstance(record.get("hold"), dict) else {}
    try:
        until = datetime.datetime.fromisoformat(str(hold.get("retry_after") or ""))
    except ValueError:
        return False
    return (until if until.tzinfo else until.replace(tzinfo=datetime.timezone.utc)) > now


def set_hold(record: Dict[str, Any], reason: str, detail: str = "", *, retry_sec: Optional[int] = None) -> None:
    """A typed wait on the row itself; the first ``since`` survives a repeat. A recurring row's coming end is looked at
    when it comes, however long the wait."""
    from supervisor.schedule_time import parse_schedule_time

    if retry_sec is None:
        from ouroboros.config import get_bg_wakeup_min_sec

        retry_sec = int(get_bg_wakeup_min_sec())
    now = datetime.datetime.now(datetime.timezone.utc)
    retry = now + datetime.timedelta(seconds=max(0, int(retry_sec)))
    end = parse_schedule_time(record.get("until"), datetime.timezone.utc)
    prior = record.get("hold") if isinstance(record.get("hold"), dict) else {}
    record["hold"] = {
        "reason": str(reason), "detail": str(detail)[:500],
        "since": str(prior.get("since") or now.isoformat()) if prior.get("reason") == reason else now.isoformat(),
        "retry_after": (min(retry, end) if end is not None and end > now else retry).isoformat(),
    }


def claim(record: Dict[str, Any], due_at: str) -> Dict[str, Any]:
    """A new occurrence for a due row: one token, one task id, kept across retries."""
    from ouroboros.consciousness_authority import schedule_requires_own_time
    from ouroboros.task_results import new_task_id

    record.pop("previous_run_open", None)
    record["occurrence"] = {"token": uuid.uuid4().hex[:16], "task_id": new_task_id(),
                            "due_at": str(due_at), "phase": "claimed", "claimed_at": utc_now_iso(),
                            "fingerprint": fingerprint(record)}
    if schedule_requires_own_time(record):
        record["occurrence"]["own_time"] = True
    if isinstance(record.get("trigger"), dict) and record["trigger"].get("type") == "watch":
        from supervisor.schedule_watch import claim_payload

        record["occurrence"]["watch"] = claim_payload(record)  # what was observed, frozen for its work
    return view(record)


def _accepted_own(occurrence: dict, task: dict) -> bool:
    """Keep the frozen gate, including accepted legacy tasks the worker already holds."""
    from ouroboros.consciousness_authority import is_own_work

    return occurrence.get("own_time") is True or is_own_work(task.get("metadata"))


def view(record: Dict[str, Any], stored_task: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    occ = dict(record["occurrence"])
    return {"schedule_id": str(record.get("id") or ""), "record": copy.deepcopy(record),
            "fingerprint": fingerprint(record), "occurrence": occ, "stored_task": stored_task}


def _is_live(task_id: str) -> bool:
    q = _queue()
    return task_id in q.RUNNING or any(
        isinstance(row, dict) and str(row.get("id") or "") == task_id for row in q.PENDING)


def reconcile(record: Dict[str, Any], *, reads: Optional[TaskOwnershipRead] = None) -> tuple[str, Optional[Dict[str, Any]]]:
    """Decide an existing occurrence from durable facts (caller holds the locks).

    ``live`` (T pending/running), ``settled`` (occurrence done: T possibly dispatched,
    running or terminal — existing custody owns it), ``prepare`` (claimed, never
    dispatched: prepare the SAME T again), ``reconsider`` (unstarted,
    changed definition/control or a passed end: evaluate the new due point), ``republish`` (accepted but not in flight
    and never dispatched: re-enqueue the frozen task), or ``hold`` (unknown or
    missing accepted evidence — never replayed on absence alone), or ``retry``
    (the prepared receipt changed; observe again next pass)."""
    occ = record["occurrence"]
    task_id, token = str(occ.get("task_id") or ""), str(occ.get("token") or "")
    if not task_id or not token:
        set_hold(record, "occurrence_evidence_missing", "the existing occurrence has no task id or token")
        return "hold", None
    if occ.get("dispatch") == "possible":
        return _SETTLED, None
    if _is_live(task_id):
        return "live", None
    try:
        result = _read_back(task_id, reads=reads)
    except ReceiptChanged:
        return "retry", None
    except Exception as exc:
        if contention(exc):
            raise  # the same occurrence waits a pass; contention is not unreadable evidence
        set_hold(record, "occurrence_result_unreadable", f"{type(exc).__name__}: {exc}")
        return "hold", None
    admission = result.get("schedule_admission") if isinstance(result.get("schedule_admission"), dict) else {}
    frozen = admission.get("task")
    ours = (isinstance(frozen, dict) and str(admission.get("token") or "") == token
            and admission.get("schedule_id") == record.get("id")
            and frozen.get("id") == task_id)
    if result and not ours:
        set_hold(record, "occurrence_task_conflict", f"task {task_id} result belongs to another admission")
        return "hold", None
    if ours and (admission.get("dispatch") == "possible" or str(result.get("status") or "") != "scheduled"):
        return _SETTLED, None
    if ours:
        task = copy.deepcopy(frozen)
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        timing = metadata.get("schedule_occurrence")
        if (isinstance(timing, dict) and timing.get("token") == token
                and timing.get("schedule_id") == record.get("id")):
            # Legacy accepted tasks froze identity before timing was projected.
            # Enrich host facts only; neither today's template nor clock is evidence.
            for key, value in (("due_at", admission.get("due_at") or occ.get("due_at")),
                               ("claimed_at", occ.get("claimed_at"))):
                if not timing.get(key) and value:
                    timing[key] = value
        for key in ("_owner_hold", "_consciousness_continuation"):
            if key in result:
                task[key] = copy.deepcopy(result[key])
        return "republish", task
    if _unstarted_claim(occ, result):
        from supervisor.schedule_time import recurrence_over
        from supervisor.schedule_watch import claim_live  # a watch claim must still carry only what is owed now
        if (not record.get("enabled", True) or recurrence_over(record) or
                occ.get("fingerprint", fingerprint(record)) != fingerprint(record) or not claim_live(record, occ)):
            return "reconsider", None  # unstarted work: the NEW definition must be due, before its end
        return "prepare", None
    set_hold(record, "occurrence_evidence_missing",
             f"occurrence {token} (phase={occ.get('phase') or 'unknown'}) has no usable "
             f"admission receipt for task {task_id}; execution history is unknown")
    return "hold", None


def _unstarted_claim(occ: Dict[str, Any], result: Dict[str, Any]) -> bool:
    """Under the table transaction, only a receipt-less claim can be re-prepared.

    Admission holds this transaction through receipt/row writes; dispatch must
    retain a matching receipt and mark before a worker receives the task.
    """
    return occ.get("phase") == "claimed" and not result and occ.get("dispatch") != "possible"


def sleeping_claim_id(record, reads, now) -> str:
    """An unchanged, held claim with a successful absence read, not an owed receipt.

    This skips only occurrence work. The pass separately considers policy, previous
    work and retention, and checks receipt absence again under the table lock.
    """
    occ = record["occurrence"]
    tid = str(occ.get("task_id") or "")
    if (tid and occ.get("token") and occ.get("due_at") and record.get("enabled", True)
            and not record.get("delete_requested_at") and holding(record, now)
            and tid not in reads.errors and tid in reads.stamps and reads.stamps[tid] is None
            and _unstarted_claim(occ, reads.rows[tid]) and occ.get("fingerprint") == fingerprint(record)):
        return tid
    return ""


def owed(record: Dict[str, Any], *, drive_root: Optional[pathlib.Path] = None,
         reads: Optional[TaskOwnershipRead] = None) -> Optional[bool]:
    """Whether the row carries an ACCEPTED occurrence that is neither in flight nor
    settled — work its deletion would silently drop. ``None``: missing, unreadable
    or conflicting evidence cannot establish that obligation."""
    occ = record.get("occurrence") if isinstance(record.get("occurrence"), dict) else None
    if occ is None or occ.get("dispatch") == "possible":
        return False
    try:
        result = _read_back(str(occ.get("task_id") or ""), drive_root=drive_root, reads=reads)
    except Exception:
        return None
    if _unstarted_claim(occ, result):
        return False
    admission = result.get("schedule_admission") if isinstance(result.get("schedule_admission"), dict) else {}
    if admission.get("token") != occ.get("token"):
        return None
    if admission.get("dispatch") == "possible" or str(result.get("status") or "") in {
            "completed", "failed", "cancelled", "infra_failed"}:
        return False
    return True if (admission.get("dispatch") == "none" and result.get("status") == "scheduled"
                    and isinstance(admission.get("task"), dict)) else None


def work_settled(record: Dict[str, Any], *, drive_root: Optional[pathlib.Path] = None,
                 reads: Optional[TaskOwnershipRead] = None) -> bool:
    """Occurrence settlement is not task settlement: keep its control row until both.

    A receipt-less claim positively never started, and a row that never admitted
    anything owes nothing: neither needs a queue observation to prove settlement.
    Otherwise the admitted task must be absent from the queue and its result
    settled. Task rows have no GC, so an absent result is no proof of settlement:
    bare absence without an occurrence is only a legacy compatibility case.
    Prepared reads retain owner_pause's refusal for authority seen by this
    process's fence reads or recorded in quarantine. Quarantine remains evidence
    across restarts. This refusal and unreadable or unknown evidence keep the row.
    """
    from supervisor.queue_schedules import _schedule_running_or_queued
    from ouroboros.task_status import SETTLED_STATUSES

    root = drive_root if drive_root is not None else _queue().DRIVE_ROOT
    occ = record.get("occurrence") if isinstance(record.get("occurrence"), dict) else {}
    tid = str(occ.get("task_id") or record.get("last_task_id") or "")
    try:
        if occ and _unstarted_claim(occ, _read_back(str(occ.get("task_id") or ""), drive_root=root, reads=reads)):
            # Only an earlier occurrence's task can be unsettled.
            occ, tid = {}, str(record.get("last_task_id") or "")
            if not tid:
                return True
        elif not occ and not tid and not record.get("completed_at"):
            return True
        if _schedule_running_or_queued(str(record.get("id") or ""), root, task_id=tid) is not False:
            return False
        if not tid:
            return not occ
        result = _read_back(tid, drive_root=root, reads=reads)
        return (not occ) if not result else result.get("status") in SETTLED_STATUSES
    except Exception:
        return False


def deletion_settled(record: Dict[str, Any], *, drive_root: Optional[pathlib.Path] = None,
                     reads: Optional[TaskOwnershipRead] = None) -> bool:
    """Whether withdrawal/GC has settled work: nothing retained still needs the row.

    An independent schedule's row has no role once its accepted run starts. A
    continuation (related, or an unrecorded published relationship) is the
    task's Stop/Restart release and ``scheduled_start`` binding until it settles.
    """
    from supervisor.followup_policy import relation_kind

    return relation_kind(record) == "independent" or work_settled(record, drive_root=drive_root, reads=reads)


def binding_task_id(record):
    occurrence = record.get("occurrence")
    return str((occurrence.get("task_id") if isinstance(occurrence, dict) else None)
               or record.get("last_task_id") or "")


def repair_followup_binding(record: Dict[str, Any], *, reads: Optional[TaskOwnershipRead] = None,
                            relations: Optional[Dict[str, Dict[str, Any]]] = None) -> bool:
    """Supervisor-only convergence of a resolved, already fired, unrun occurrence.

    The canonical frozen receipt commits before the live row and
    snapshot. Unqueued work is rebound by prepare and its admission write instead.
    A partial publication stays non-dispatchable at bound_task; another
    tick completes the SAME identity. No missing/possible receipt buys a rebind.
    Return whether this call committed a replacement receipt, even if its queue
    publication failed: policy must no longer reuse an earlier body for it.
    The caller holds queue/table and origin control locks; ``relations`` is what
    ``prepare_relations`` proved before them, never read here.
    """
    from ouroboros.dialogue_provenance import presence_relation_metadata
    from supervisor.followup_policy import bind_task, relation_kind

    q = _queue()
    tid = binding_task_id(record)
    if not tid or relation_kind(record) == "unknown":
        return False
    live = next((t for t in q.PENDING if str(t.get("id") or "") == tid), None)
    rewritten = False
    try:
        stored = _read_back(tid, reads=reads)
        if live is None:
            return False  # busy/changed evidence still defers before claiming new work
        receipt = stored.get("schedule_admission") or {}
        frozen = receipt.get("task") or {}
        token = receipt.get("token")
        occ = record.get("occurrence") or {}
        if (not token or receipt.get("schedule_id") != record.get("id")
                or frozen.get("id") != tid or stored.get("status") != "scheduled"
                or receipt.get("dispatch") != "none" or occ.get("dispatch") == "possible"
                or (occ and (occ.get("task_id") != tid or occ.get("token") != token))
                or tid in q.RUNNING):
            return False
        if live is not None and (live.get("admitted_dispatch") != "none" or
                (live.get("metadata") or {}).get("schedule_occurrence") !=
                (frozen.get("metadata") or {}).get("schedule_occurrence")):
            return False
        rebound = copy.deepcopy(frozen)
        bind_task(q.DRIVE_ROOT, rebound, record)
        _adopt_relation(rebound, (relations or {}).get(tid) or {})
        if rebound != frozen or any((stored.get(key) or {}) != (rebound.get(key) or {}) for key in ("metadata", "deadline_at", "task_contract")):
            item = {"task": rebound, "occurrence": {"token": token, "task_id": tid,
                    "due_at": receipt.get("due_at")}, "schedule_id": record["id"]}
            if _write_receipt(item, record) is not True:
                return False
            rewritten = True
        if live is not None:
            before = copy.deepcopy(live)
            bind_task(q.DRIVE_ROOT, live, record)
            _adopt_relation(live, presence_relation_metadata(rebound["metadata"]))  # follows its committed receipt
            if live != before and q.publish_queue_snapshot(reason="followup_binding_repaired") is not True:
                live.clear()
                live.update(before)
        return rewritten
    except Exception as exc:
        if isinstance(exc, ReceiptChanged) or contention(exc):
            raise  # unread is not unbound: the caller defers this row, never claims past it
        log.warning("Fired follow-up %s retains its binding hold", tid, exc_info=True)
        return rewritten


def _fork_claim(root: pathlib.Path, tid: str) -> Optional[str]:
    """The claim token TID's fork is marked with; "" without a fork or a mark. None: unreadable or malformed, unknown."""
    try:
        path = task_state_dir(physical := root_spellings(root)[0], tid).joinpath(*_FORK_CLAIM)
        mark = read_confined_json(physical, path.relative_to(physical).parts, strict=True)
    except (OSError, ValueError):
        return None
    if mark is not None and not all(_CLAIM_ID.fullmatch(str(mark.get(key))) for key in ("task_id", "token")):
        return None
    return "" if mark is None else str(mark["token"]) if mark["task_id"] == tid else "another task"


def _claim_fork(root: pathlib.Path, tid: str, token: str) -> None:
    """Before a fork's first byte: only a folder this very call creates is marked as the claim's own. An unmarked one
    (a claim older than the mark) is used as before and never rolled back; another's, or a reserved id, refuses."""
    path = (folder := task_state_dir(root, tid)).joinpath(*_FORK_CLAIM)
    if tid in _queue().ADMISSION_RESERVATIONS or _fork_claim(root, tid) not in {token, ""}:
        raise ValueError(f"the working folder of task {tid} is not this occurrence's own")
    with contextlib.suppress(FileExistsError):
        folder.mkdir(parents=True)
        path.parent.mkdir(parents=True)
        atomic_write_json(path, {"schema_version": 1, "task_id": tid, "token": token}, trailing_newline=True)


def discard_claim(record: Dict[str, Any], *, store: Optional[Dict[str, Any]] = None) -> None:
    """Drop a claim. Pass the table only after proving nonadmission under its transaction: a fork the claim made, or
    one unreadable now, stays addressed there; a claim that forked nothing owes no write."""
    occ = record.pop("occurrence", None) or {}
    tid, token = str(occ.get("task_id")), str(occ.get("token"))
    if (store is not None and _CLAIM_ID.fullmatch(tid) and _CLAIM_ID.fullmatch(token) and
            _fork_claim(_queue().DRIVE_ROOT, tid) in {token, None}):
        store.setdefault(_DISCARDED_PREPARATIONS, {})[tid] = token
    record.pop("hold", None)


def settle(record: Dict[str, Any]) -> None:
    """The occurrence is over (dispatched/ran/ended): the row may claim its next one."""
    occ = record.pop("occurrence", {}) or {}
    record.pop("hold", None)
    record["last_task_id"] = str(occ.get("task_id") or record.get("last_task_id") or "")
    if occ.get("phase") == "claimed":  # a dispatched claim whose row never advanced
        _advance(record, occ)


def _advance(record: Dict[str, Any], occ: Dict[str, Any]) -> None:
    """Account for the accepted claim; consume only its own firing point, never the newly edited trigger."""
    from supervisor.schedule_time import advanced, parse_schedule_time, timezone_for_schedule

    if isinstance(occ.get("watch"), dict):
        from supervisor.schedule_watch import advance

        return advance(record, occ)
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    tz = timezone_for_schedule(record)
    now = datetime.datetime.now(datetime.timezone.utc).astimezone(tz)
    record.update(last_run_at=now.isoformat(), last_task_id=str(occ.get("task_id") or ""))
    if trigger.get("type") == "watch":
        return  # the clock admission is history, and spent no subscription run
    once = str(trigger.get("type") or "cron") == "once"
    due = trigger.get("run_at") if once else record.get("next_run_at")
    due = parse_schedule_time(due, tz)
    claimed_due = parse_schedule_time(occ.get("due_at"), tz)
    if due is None or claimed_due is None or due.timestamp() != claimed_due.timestamp():
        # An accepted receipt can outlive a still-claimed row after a failed
        # write. Consume only its firing point, never a later authored one.
        return
    record["last_error"] = ""
    record.pop("hold", None)
    if once:
        record.update(enabled=False, completed_at=now.isoformat(), next_run_at="")
        return
    try:
        record.update(advanced(record, due if due.timestamp() > now.timestamp() else now, now))
    except Exception as exc:
        record["last_error"] = f"{type(exc).__name__}: {exc}"


# --- prepare (NO locks held) -------------------------------------------------

# Memory only: a fresh claim's preparation that admission deferred on contention, by
# occurrence identity. The next pass resolves everything again and borrows only its
# forked drive, for the same claim, authored fingerprint, folder and Project (``_bind``),
# so contention never forks the task drive twice; admission still reads every control,
# Project, billing and allowance fact fresh. Restart forgets it: the durable claim then
# prepares the same identity again.
_DEFERRED: Dict[tuple, Dict[str, Any]] = {}


def _occurrence_key(item: Dict[str, Any]) -> tuple:
    occ = item["occurrence"]
    return item["schedule_id"], str(occ.get("token") or ""), str(occ.get("task_id") or "")


def retain_deferred(rows: List[Dict[str, Any]]) -> None:
    """Forget kept preparations whose occurrence no row of the table still names."""
    live = {_occurrence_key({"schedule_id": str(row.get("id") or ""), "occurrence": row["occurrence"]})
            for row in rows if isinstance(row, dict) and isinstance(row.get("occurrence"), dict)}
    for key in set(_DEFERRED) - live:
        _DEFERRED.pop(key, None)


def prepare(claimed: Dict[str, Any]) -> Dict[str, Any]:
    """Build the occurrence's task and resolve its resource, off every lock.

    Always resolved fresh (room folder, explicit folder, usability, Project basis); a
    deferred preparation of the same claim and fingerprint only lends its fork, once."""
    from supervisor.queue_schedules import load_schedule_store
    restart = (load_schedule_store(_queue().DRIVE_ROOT).get("followup_restart") or {}).get("control_id", "")
    claimed = {**claimed, "prepared_restart_episode": restart}
    key = _occurrence_key(claimed)
    if claimed.get("stored_task") or (_DEFERRED.get(key) or {}).get("fingerprint") != claimed["fingerprint"]:
        _DEFERRED.pop(key, None)
    try:
        return _prepare(claimed)
    finally:
        _DEFERRED.pop(key, None)


def _prepare(claimed: Dict[str, Any]) -> Dict[str, Any]:
    if claimed.get("stored_task"):
        from supervisor.followup_policy import bind_task

        task = copy.deepcopy(claimed["stored_task"])
        # Already accepted recovery freezes its resource and original incarnation.
        # Repair only host relationship facts here; the admission writer commits
        # them before publication, without invalidating this pass's signed read.
        try:
            bind_task(_queue().DRIVE_ROOT, task, claimed["record"])
        except ValueError as exc:
            return {**claimed, "task": task, "hold": ("followup_binding_unavailable", str(exc))}
        _adopt_relation(task, _origin_relation(task, claimed["record"]))
        return {**claimed, "task": task, "project_admission": task.get("_project_admission")}
    from supervisor.queue_schedules import _task_from_schedule

    record, occ = claimed["record"], claimed["occurrence"]
    try:
        task = _task_from_schedule(record, task_id=str(occ["task_id"]))
    except (ValueError, TypeError) as exc:
        return {**claimed, "task": {}, "hold": ("followup_binding_unavailable", str(exc))}
    if task.get("chat_id") is None:
        return {**claimed, "task": task, "hold": ("owner_chat_unknown", "the owner destination is not currently known")}
    task["metadata"]["schedule_basis"] = {
        "author": (record.get("followup_relation") or {}).get("declared_by") or record.get("source") or "unknown",
        "origin": copy.deepcopy(record.get("followup_origin") or {}),
    }
    task["metadata"]["schedule_occurrence"] = {
        "schedule_id": claimed["schedule_id"], "token": occ["token"],
        "due_at": str(occ.get("due_at") or ""), "claimed_at": str(occ.get("claimed_at") or ""),
        **({"watch": copy.deepcopy(occ["watch"])} if isinstance(occ.get("watch"), dict) else {}),
    }
    if ((capture := record.get(PLACE_CAPTURE_SHA)) and task_followup_row(record)
            and capture == place_capture_sha(task["metadata"].get("presence"))):
        task["metadata"]["schedule_occurrence"][PLACE_CAPTURE_SHA] = capture
    previous_id = str(record.get("last_task_id") or "")
    if previous_id:
        from supervisor.schedule_view import visible_last_outcome

        outcome = visible_last_outcome(record)
        task["metadata"]["schedule_occurrence"].update(
            previous_task_id=previous_id,
            previous=(copy.deepcopy(outcome) if outcome.get("task_id") == previous_id
                      else {"task_id": previous_id, "state": "pending_observation"}),
        )
    from ouroboros.dialogue_provenance import presence_metadata_binding, presence_metadata_relation

    recipient, source = (task.get("chat_id"), task.get("project_id")), str(task.get("project_id") or "")
    place = presence_metadata_binding(task["metadata"]) is not None  # resolve_resource read no room for it
    # The owner's related work already carrying its relation reads its room from its lineage in resolve_resource:
    # that room (never one its explicit folder implies, ``_bind``) is read again at admission like a converted one's.
    related, owner_room = {} if place or not presence_metadata_relation(task["metadata"]) else {"source": source}, None
    try:  # confirmed contention reading the origin or its room: the claim waits a pass, unforked and never held
        relation = _origin_relation(task, record, fresh=True)  # read before any fork
        try:
            hold, basis = resolve_resource(task, record, **({"lineage_room": related} if related else {}))
        except Exception as exc:
            if related and contention(exc):
                raise  # its lineage's room went unread: a pass's wait (below), never a hold
            hold, basis = ("resource_resolution_failed", f"{type(exc).__name__}: {exc}"), None
        _adopt_relation(task, relation)  # after the resource decision its saved row recorded
        if relation and place and hold is None:
            hold = _owner_work_room(task)  # a place's row: its resource decision forked nothing
            owner_room = None if hold else {"source": source, "chosen": str(task.get("project_id") or "")}
        elif hold is None and "chosen" in related:
            owner_room = related
    except Exception as exc:
        if contention(exc):
            return {**claimed, "task": task, "busy": f"{type(exc).__name__}: {exc}"}
        hold, basis = ("resource_resolution_failed", f"{type(exc).__name__}: {exc}"), None  # held, never retried
    if (task.get("chat_id"), task.get("project_id")) != recipient:
        from supervisor.schedule_lifecycle import materialize_assignment_history

        # Earlier owner sources answer to the recipient resolution settled, read again from this same claimed row.
        materialize_assignment_history(record, task, drive_root=_queue().DRIVE_ROOT)
    return {**claimed, "task": task, "hold": hold, "binding_basis": basis,
            "project_admission": task.get("_project_admission"), **({"owner_room": owner_room} if owner_room else {})}


def _room_moved(item: Dict[str, Any]) -> Any:
    """A new owner-related claim's room (``_owner_work_room``, or its lineage's in ``resolve_resource``) read again
    from its true source, its lineage's bindings in the read its admission takes after ``origin_claim_lock``: never
    from the room this preparation chose. True when that room is not the one chosen, or its read meets contention:
    the claim is prepared again next pass. A read that fails otherwise is the hold ``_owner_work_room`` gives it
    (its reason, retried later as any hold), never a probe repeated each pass without one."""
    from ouroboros.project_admission import task_project_membership

    room = item["owner_room"]
    try:
        now, known = task_project_membership(_queue().DRIVE_ROOT, {**item["task"], "project_id": room["source"]})
    except Exception as exc:
        return True if contention(exc) else (getattr(exc, "reason", "registry_unreadable"), str(exc))
    item["task"]["metadata"]["schedule_occurrence"]["room_proven"] = known  # same id may now be bound
    return now != room["chosen"]


def _owner_work_room(task: Dict[str, Any]) -> Optional[tuple]:
    """A place's follow-up just proven the owner's related work (``_adopt_relation``) joins the room its birth facts
    name, read here off Q and frozen as any admission keeps it; its folder stays the one its place chose."""
    from ouroboros.projects_registry import project_admission_view, task_project_membership

    try:
        project_id, known_room = task_project_membership(_queue().DRIVE_ROOT, task)
        task["metadata"]["schedule_occurrence"]["room_proven"] = known_room
        if project_id:
            task["project_id"] = project_id
            task["_project_admission"] = project_admission_view(
                _queue().DRIVE_ROOT, project_id, allow_unregistered=not known_room, frozen=True)
    except Exception as exc:
        if contention(exc):
            raise  # read again next pass (``_prepare``), never held
        return getattr(exc, "reason", "registry_unreadable"), str(exc)
    return None


def _handed_relation(task_id: str) -> tuple[Dict[str, Any], Dict[str, Any]]:
    """The effective record of ``task_id`` (a forked root's door stamp lies on its child drive until copy-back) and the
    relation it would hand work it starts, in the order a producer decides it: a carrier of its own first, then that."""
    from ouroboros.dialogue_provenance import presence_record_metadata, presence_root_carrier, presence_root_relation
    from ouroboros.task_status import load_effective_task_result

    result = load_effective_task_result(_queue().DRIVE_ROOT, task_id, materialize_artifacts=False)
    source = presence_record_metadata(result)
    return result, {} if presence_root_carrier(source, task_contract=result.get("task_contract")) else presence_root_relation(source)


def _origin_relation(task: Dict[str, Any], record: Dict[str, Any], *, fresh: bool = False) -> Dict[str, Any]:
    """The relation new work of a follow-up recorded before it existed (#2482) proves, else ``{}``. Off Q.

    Its template, and a receipt accepted then, keep the binding authority the scheduling work held. An occurrence, or a
    new Continue of one that already ran (``continuation_admission``), is the owner's related work only when the record
    the host-written ``followup_origin`` names would hand the same binding's relation to work it starts. That source may
    itself be an old run still holding the carrier: a root of this binding with no ceiling or speaker of its own. Then
    the origin its own host facts retained is read next, under the same checks (``recorded_origin``), until a record hands
    the relation or stops the proof: missing, unreadable, foreign, a child, a speaker, under a ceiling, with no host
    source, or an id already read (a corrupt cycle ends there, unread). The binding alone proves nothing, and a queued
    occurrence reads again; a ``fresh`` claim's confirmed contention raises (it waits a pass, ``_prepare``).

    Cost, off Q and no O(1): one effective-record read per unresolved generation. What proves carries the relation by
    value, so its later generations read one record or none. A chain that never proves, like a place's own acting
    follow-ups, is read to its end by each new occurrence, and again on each pass while that occurrence stays queued.
    """
    from ouroboros.dialogue_provenance import (
        PRESENCE_BINDING_AUTHORITY_KEY,
        presence_metadata_relation,
        presence_related_work,
    )
    from ouroboros.schedule_continuation import recorded_origin

    meta, contract = task.get("metadata") or {}, task.get("task_contract") or {}
    origin, binding = str((record.get("followup_origin") or {}).get("task_id") or ""), presence_metadata_relation(meta)
    if (not origin or not binding or "presence" in meta or PRESENCE_BINDING_AUTHORITY_KEY not in meta
            or "capability_ceiling" in contract):
        return {}
    seen: set = set()
    try:
        while origin and origin not in seen:
            seen.add(origin)
            result, relation = _handed_relation(origin)
            if relation:
                return relation if presence_metadata_relation(relation) == binding else {}
            stops = ("presence" in (result.get("metadata") or {}) or "capability_ceiling" in (result.get("task_contract") or {})
                     or not presence_related_work(binding, result))
            origin = "" if stops else recorded_origin(result)
    except Exception as exc:  # unread proves nothing either way
        if fresh and contention(exc):
            raise
    return {}


def _adopt_relation(task: Dict[str, Any], relation: Dict[str, Any]) -> None:
    """Only the carrier moves: resources, custody and the saved row stay as recorded."""
    from ouroboros.dialogue_provenance import PRESENCE_BINDING_AUTHORITY_KEY

    if relation:
        task["metadata"].pop(PRESENCE_BINDING_AUTHORITY_KEY, None)
        task["metadata"].update(relation)


def _window(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The consciousness allowance, read exactly (a ledger lock) immediately BEFORE the
    admission locks — never under the queue lock, and never the stale read of a long
    prepare: the same freshness the ordinary enqueue door gives every wake."""
    q = _queue()
    if not q._consciousness_root(task):
        return None
    from ouroboros.consciousness_allowance import allowance_window

    return allowance_window(q.DRIVE_ROOT)


_MINTED_FOLLOWUP_ID = re.compile(r"followup-.+-[0-9a-f]{6}")  # the follow-up writer's only id: task id, 6 hex


def _owner_door_intent(template: Dict[str, Any], record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The owner's Schedules door stamped no intent through v7.5.1; such a row takes that door's rule.
    Proof is the stored row itself: the task template that door always wrote, and ``source=owner`` or no
    source and ``legacy_unrecorded``, with no other producer's origin, skill or continuation, no template
    source but ``owner`` and no id a follow-up (``followup-<task>-<6 hex>``) or skill (``skill-``) writer
    minted. That door kept any id and template metadata it was sent, so the owner's own name proves nothing.
    Stricter than ``relation_kind`` on purpose: a relationship does not establish a resource. A row another
    producer could have left (a stripped follow-up) waits visibly instead of running in a guessed folder.
    A chat address or a later writer proves nothing."""
    from ouroboros.schedule_contract import owner_door_intent
    from supervisor.followup_policy import legacy_unrecorded

    meta = template.get("metadata") if isinstance(template.get("metadata"), dict) else {}
    source, schedule_id = record.get("source"), str(record.get("id") or "")
    if not template or not (source == "owner" or (not source and legacy_unrecorded(record))):
        return None
    if (any(record.get(key) for key in ("followup_origin", "origin_task_id", "skill", "continuation_of"))
            or any(meta.get(key) for key in ("origin_task_id", "origin_root_task_id"))
            or meta.get("source") not in (None, "", "owner")
            or _MINTED_FOLLOWUP_ID.fullmatch(schedule_id) or schedule_id.startswith("skill-")):
        return None
    return {**owner_door_intent(template.get("project_id")), "recovered_from": "owner_door"}


def resolve_resource(task: Dict[str, Any], record: Dict[str, Any], *,
                     lineage_room: Optional[Dict[str, Any]] = None) -> tuple[Optional[tuple], Optional[str]]:
    """Bind the occurrence's resource from its producer-stamped INTENT, else one recovered from the
    origin's record or the owner door's rule; recovered intent rides this task, never the row.

    ``room_default``: the room's CURRENT folder (a folderless room stays folderless:
    task scratch is only its default cwd). ``explicit_resource``: the recorded folder,
    revalidated. A known folder that is merely absent now is still bound: the ordinary
    occurrence starts with that address and its availability fact (#1799, owner choice
    A), so another folder is never substituted; a broken or forbidden address waits.
    ``explicit_none``: folderless even if the room has a folder now. ``system_repo``:
    unchanged. Returns ``(hold, binding_basis)``. ``lineage_room`` receives the room the lineage named
    (``chosen``), before an explicit folder may name one for a task with none (``_bind``)."""
    from ouroboros.dialogue_provenance import presence_metadata_binding
    from ouroboros.workspace_admission import resolve_room_workspace, unavailable_workspace_address
    from supervisor import workers
    from supervisor.followup_policy import recover_resource_intent, retarget_room_intent

    def bind_or_hold(root: str, error: str, address: str) -> Optional[tuple]:
        missing = unavailable_workspace_address(address, system_repo_dir=workers.REPO_DIR,
                                                drive_root=_queue().DRIVE_ROOT) if error else ""
        if error and not missing:
            return ("workspace_unusable", error)
        return _bind(task, missing or root, unavailable=error if missing else "")

    template = record.get("task") if isinstance(record.get("task"), dict) else {}
    meta = task["metadata"]
    if presence_metadata_binding(meta) is not None:
        return None, None  # Presence keeps its frozen binding (queue_schedules)
    intent = template.get("metadata", {}).get("resource_intent") if isinstance(template.get("metadata"), dict) else None
    if not (isinstance(intent, dict) and intent.get("kind")):
        intent = recover_resource_intent(_queue().DRIVE_ROOT, record) or _owner_door_intent(template, record)
    if intent is None:
        return ("resource_intent_unknown", "this schedule does not record which folder it runs in; delete it, and "
                "if the work is still wanted schedule it again from the room or folder it belongs to"), None
    intent = dict(intent)
    if record.get("retarget_recovered_resource") is True:
        intent = retarget_room_intent(intent, template.get("project_id"))
    meta["resource_intent"] = intent
    kind = str(intent.get("kind") or "")
    from ouroboros.projects_registry import project_admission_view, task_project_membership

    try:
        project_id, known_room = task_project_membership(_queue().DRIVE_ROOT, task)
        meta["schedule_occurrence"]["room_proven"] = known_room  # _bind can still name a folder's scope
        if lineage_room is not None:
            lineage_room["chosen"] = project_id
        if project_id:
            task["project_id"] = project_id
            task["_project_admission"] = project_admission_view(
                _queue().DRIVE_ROOT, project_id, allow_unregistered=not known_room,
                frozen=kind != "room_default")
    except Exception as exc:
        if lineage_room is not None and contention(exc):
            raise  # the owner's related work reads its room again next pass (``_prepare``)
        return (getattr(exc, "reason", "registry_unreadable"), str(exc)), None
    if kind == "room_default":
        if not project_id:
            return ("resource_intent_unknown", "room_default intent names no project"), None
        room = task["_project_admission"]["project"]
        basis = str(room.get("working_dir") or "").strip()
        if not basis or str(room.get("lifecycle") or "active") != "active":
            return None, ""  # folderless (task scratch as default cwd); a closed room meets the admission fence
        root, error = resolve_room_workspace(drive_root=_queue().DRIVE_ROOT, system_repo_dir=workers.REPO_DIR,
                                             project_id=project_id, project_admission=task["_project_admission"])
        return bind_or_hold(root, error, basis), basis
    if kind == "explicit_resource":
        address = str(intent.get("root") or "").strip()
        if not address:
            return ("workspace_unusable", "the recorded explicit_resource intent names no folder"), None
        root, error = resolve_room_workspace(drive_root=_queue().DRIVE_ROOT, system_repo_dir=workers.REPO_DIR,
                                             project_id="", explicit_workspace=address)
        return bind_or_hold(root, error, address), None
    return None, None  # explicit_none, system_repo, template: nothing to bind


def _bind(task: Dict[str, Any], root: str, *, unavailable: str = "") -> None:
    """The same external-workspace admission promotion performs (folder, forked
    memory drive, bounded preflight, the workspace block). This occurrence's deferred
    preparation (``_DEFERRED``) lends its existing fork only to the same folder and Project.
    ``unavailable`` is why a kept address is absent: it rides the metadata and the block."""
    if not root:
        return None
    from ouroboros.headless import prepare_task_drive
    from ouroboros.workspace_admission import bounded_workspace_preflight, compose_workspace_block

    q = _queue()
    task.update(workspace_root=root, workspace_mode="external", memory_mode="forked")
    if not str(task.get("project_id") or "").strip():
        from ouroboros.projects_registry import project_scope_admission

        task["_project_admission"] = project_scope_admission(q.DRIVE_ROOT, workspace_root=root)
        task["project_id"] = task["_project_admission"]["project_id"]
    occ = task["metadata"].get("schedule_occurrence") or {}
    kept = (_DEFERRED.get((str(occ.get("schedule_id") or ""), str(occ.get("token") or ""), str(task["id"])))
            or {}).get("task") or {}
    if (kept.get("workspace_root") == root and kept.get("drive_root") and pathlib.Path(kept["drive_root"]).is_dir()
            and str(kept.get("project_id") or "") == str(task.get("project_id") or "")):
        child = pathlib.Path(kept["drive_root"])
    else:
        _claim_fork(q.DRIVE_ROOT, str(task["id"]), str(occ.get("token") or ""))
        child = prepare_task_drive(q.DRIVE_ROOT, str(task["id"]), "forked", project_id=str(task.get("project_id") or ""))
    if child is not None:
        task.update(drive_root=str(child), budget_drive_root=str(q.DRIVE_ROOT))
    preflight = bounded_workspace_preflight(root)
    task["metadata"].update(workspace_root=root, workspace_preflight=preflight)
    if unavailable:
        task["metadata"]["workspace_availability"] = {"state": "missing", "observed_at": utc_now_iso(),
                                                      "detail": unavailable[:500]}
    task["text"] = (f"{task['text']}\n\n[HEADLESS_WORKSPACE]\n"
                    + compose_workspace_block(workspace_root=root, workspace_mode="external",
                                              memory_mode="forked", workspace_preflight=preflight,
                                              unavailable=unavailable)
                    + "[END_HEADLESS_WORKSPACE]")
    return None


# --- admit (queue + table locks) ---------------------------------------------

def _admission_closed(stop: Optional[Callable[[], bool]]) -> bool:
    """Under Q: the owning generation is stopping, or a returning stop (planned or owner
    Restart, a managed update's writer gate) already named the queue it returns. A later
    admission would boot as unacknowledged work held for Resume, so the claim waits."""
    from supervisor.workers import repo_writer_admission_closed

    return bool((stop is not None and stop()) or _queue().RETURNS_NAMED or repo_writer_admission_closed())


def release_discarded_preparations(root: pathlib.Path, snapshot: Dict[str, Any], *, stop=None) -> None:
    """Settle committed rollback addresses, moving only an affirmatively marked fork and keeping unknowns owed."""
    pending = snapshot.get(_DISCARDED_PREPARATIONS)
    if not isinstance(pending, dict) or not pending:
        return
    from ouroboros.task_custody import settle_child_drive
    from ouroboros.tools.kept_service_outputs import owed_declarations
    from supervisor.queue_schedules import _write_scheduled_tasks, load_schedule_store, schedule_table_transaction

    q, settled, owed = _queue(), {}, None
    for tid, token in pending.items():
        if stop is not None and stop():
            return
        if not (_CLAIM_ID.fullmatch(tid) and isinstance(token, str) and _CLAIM_ID.fullmatch(token)):
            continue  # malformed locators remain evidence, never filesystem selections
        try:
            if _fork_claim(root, tid) not in {token, None}:
                settled[tid] = token
                continue
            if owed is None:  # one initial selection per batch; custody rechecks fresh under its move guard
                owed = False  # an unreadable inventory holds the rest of this batch
                owed = owed_declarations(root)
            if owed is False:
                continue
            def live(occupant):  # rechecked under Q before the move
                if occupant != tid or tid in q.ADMISSION_RESERVATIONS or _read_back(tid, drive_root=root):
                    return True
                return q.task_settlement_liveness(tid) if _fork_claim(root, tid) == token else None

            outcome = settle_child_drive(root, tid, task_state_dir(root_spellings(root)[0], tid) / "data", live=live,
                                         guard=q.task_settlement_interlock, stop=stop, admission_rollback=True, owed=owed)
            if outcome["status"] == "removed":
                settled[tid] = token
        except Exception:
            log.debug("Schedule rollback of %s is unconfirmed; its address stays", tid, exc_info=True)
    if not settled or (stop is not None and stop()):
        return
    try:
        with schedule_table_transaction(root):
            table = load_schedule_store(root)
            current = table.get(_DISCARDED_PREPARATIONS)
            done = [tid for tid, token in settled.items() if isinstance(current, dict) and current.get(tid) == token]
            if done and not (stop is not None and stop()):
                for tid in done:
                    del current[tid]
                if not current:
                    table.pop(_DISCARDED_PREPARATIONS)
                _write_scheduled_tasks(table, root)
    except Exception:
        log.debug("Schedule rollback acknowledgement did not settle; the address stays", exc_info=True)


def admit(prepared: List[Dict[str, Any]], *, stop: Optional[Callable[[], bool]] = None) -> None:
    """Read billing/allowance off Q; recheck, enqueue, receipt, row, snapshot under Q.
    Failure leaves no half-admitted task; closure or contention defers the same identity."""
    q = _queue()
    from supervisor.queue_schedules import (
        ScheduleStoreUnreadable, _schedule_phase, _write_scheduled_tasks, automatic, load_schedule_store,
        schedule_transaction,
    )
    from supervisor.schedule_time import parse_schedule_time, recurrence_over, timezone_for_schedule

    if stop is not None and stop():
        return
    windows, billing = {}, {}
    for p in prepared:
        if not p.get("hold") and not p.get("busy"):  # a busy preparation is deferred below, unbilled
            windows[p["schedule_id"]] = _window(p["task"])
            try:
                billing[p["schedule_id"]] = q.prepare_root_billing(p["task"])
            except Exception as exc:
                log.warning("Root billing for scheduled %s is unavailable; it waits a pass",
                            p["schedule_id"], exc_info=not contention(exc))
                if contention(exc):
                    break  # the money store is held: the rest wait a pass too, without another wait each
    reads = prepare_receipts([p["record"] for p in prepared], drive_root=q.DRIVE_ROOT)

    def defer(item: Dict[str, Any]) -> None:  # _bind lends a fork only to the same folder and Project
        if not item.get("stored_task") and not item.get("hold") and (
                not item.get("owner_room") or item["task"].get("drive_root")):
            _DEFERRED[_occurrence_key(item)] = item

    def defer_until_due(item, record, due):
        set_hold(record, "occurrence_not_due", "wall clock is before the claimed firing point")
        record["hold"]["retry_after"] = due.isoformat()
        defer(item)

    # Serialize owner-related admission against placement: lock, then fresh bindings, then Q.
    # A move or busy read defers the claim; other read failures hold it.
    owner_rooms = [p for p in prepared if p.get("owner_room") and p["schedule_id"] in billing]
    again: set = set()
    with contextlib.ExitStack() as locked:
        # Runs last, after every admission lock; only the committed IDs become eligible.
        released: Dict[str, str] = {}
        locked.callback(release_discarded_preparations, q.DRIVE_ROOT, {_DISCARDED_PREPARATIONS: released}, stop=stop)
        if owner_rooms:
            from ouroboros.projects_registry import origin_claim_lock

            claim_lock = origin_claim_lock()
            if claim_lock.acquire(blocking=not automatic()):
                locked.callback(claim_lock.release)
            else:
                again = {id(p) for p in owner_rooms}
        if billing:  # only prepared admissions can reach enqueue_task
            from ouroboros.store import acquisition_budget

            # Prime the shared read before Q, keeping the automatic pass's no-wait probe.
            with acquisition_budget(0) if automatic() else contextlib.nullcontext():
                locked.enter_context(q.bindings_before_q(q.DRIVE_ROOT, fresh=bool(owner_rooms) and not again))
            for p in owner_rooms:
                moved = id(p) not in again and _room_moved(p)
                if moved is True:
                    again.add(id(p))
                elif moved:
                    p["hold"] = moved  # set on its row below, as a hold its preparation found
        try:
            locked.enter_context(schedule_transaction(q.DRIVE_ROOT))
        except Exception as exc:
            if contention(exc):  # a held table: every fresh preparation waits a pass intact
                for item in prepared:
                    defer(item)
            raise
        try:
            data = load_schedule_store(q.DRIVE_ROOT)
        except ScheduleStoreUnreadable:
            log.error("Scheduled task store became unreadable before admission; nothing admitted")
            return
        rows = {str(row.get("id") or ""): row for row in data.get("tasks") or []}
        earlier = set(data.get(_DISCARDED_PREPARATIONS) or {})
        admitted: List[str] = []
        changed = False
        for item in prepared:
            record = rows.get(item["schedule_id"])
            occ = item["occurrence"]
            current = record.get("occurrence") if isinstance(record, dict) else None
            if (not isinstance(current, dict) or current.get("token") != occ["token"]
                    or current.get("task_id") != occ["task_id"]):
                continue  # deleted, or another pass already moved this row on
            if _admission_closed(stop):
                break
            if id(item) in again:
                defer(item)  # prepared again next pass from its row as it stands (``owner_rooms`` above)
                continue
            if not item.get("hold") and item["schedule_id"] not in billing:
                defer(item)
                continue
            try:
                verdict, stored = reconcile(record, reads=reads)  # signed facts revalidated under Q
            except Exception as exc:
                if not contention(exc):
                    raise
                defer(item)
                continue
            if verdict == "retry":
                defer(item)
                continue
            changed = True
            if verdict == "reconsider":
                discard_claim(record, store=data)
                continue
            if verdict not in {"prepare", "republish"}:
                continue
            if (verdict == "republish") != bool(item.get("stored_task")) or stored != item.get("stored_task"):
                continue  # accepted/held facts changed: prepare their frozen task on the next pass
            fresh_claim = verdict == "prepare"
            if fresh_claim and (not record.get("enabled", True) or fingerprint(record) != item["fingerprint"]):
                discard_claim(record, store=data)  # disabled/edited during prepare: future only
                continue
            if item.get("hold"):
                set_hold(record, *item["hold"])
                continue
            if ("prepared_restart_episode" in item and item["prepared_restart_episode"] !=
                    (data.get("followup_restart") or {}).get("control_id", "")):
                record["followup_wait"] = "owner_restart_in_progress"
                continue  # Retain the exact owed claim; re-prepare next pass, without a future hold.
            from supervisor.followup_policy import control_guard, refresh_policy
            from supervisor.queue_schedules import own_time_waits
            prepared_task, enqueued, due = item["task"], False, None
            try:
                with control_guard(q.DRIVE_ROOT, record):
                    # A resolved relationship must reach the frozen receipt before
                    # policy checks its binding. This is repair of accepted, unrun
                    # work; current controls still decide whether it may enqueue.
                    if (item.get("stored_task") and prepared_task != item["stored_task"]
                            and _write_receipt(item, record) is not True):
                        continue
                    policy = refresh_policy(q.DRIVE_ROOT, data, record)
                    if policy.get("busy"):
                        defer(item)
                        continue
                    if policy.get("hold") or policy["wait"] or record.get("followup_hold"):
                        continue
                    # Own work waits while own time is off, judged on what this occurrence froze if it has
                    # a receipt: a fresh claim is dropped (the row stays due), an accepted one waits on a hold.
                    frozen = item.get("stored_task")
                    if own_time_waits(record, q.DRIVE_ROOT,
                                      accepted_own=_accepted_own(current, frozen) if frozen else None):
                        if fresh_claim:
                            discard_claim(record, store=data)
                        else:
                            set_hold(record, "own_time_off", "own work waits while own time is off")
                        continue
                    if fresh_claim:
                        due = parse_schedule_time(current.get("due_at"), timezone_for_schedule(record))
                        now = datetime.datetime.now(datetime.timezone.utc)
                        if holding(record, now):
                            defer(item)
                            continue
                        if due is not None and due.timestamp() > now.timestamp():
                            defer_until_due(item, record, due)
                            continue
                        from supervisor.schedule_watch import claim_live
                        # The row's end came, a window closed or its answer expired meanwhile.
                        if recurrence_over(record, now, due) or not claim_live(record, current, now):
                            discard_claim(record, store=data)  # the row is due again only on what is owed then
                            continue
                    current.pop("admission", None)  # retire the legacy refusal witness
                    # An accepted receipt is immutable: its republication keeps the scope it froze, absence too.
                    with q.capture_admitted_closure(prepared_task) as admitted_closure, q.prepared_root_billing(
                            prepared_task, resolved=billing[item["schedule_id"]]), (
                            q.host_readmission(occ["task_id"], "accepted_republish") if frozen
                            else contextlib.nullcontext()):
                        outcome = q.enqueue_task(prepared_task, consciousness_window=windows.get(item["schedule_id"]),
                                                 project_admission=item.get("project_admission"),
                                                 defer_barrier=True,
                                                 continuation=bool((frozen or {}).get("_consciousness_continuation") if frozen
                                                                   else record.get("continuation_of")))
                    block = str(outcome.get("_admission_blocked") or "") if isinstance(outcome, dict) else ""
                    if block and outcome.get("_admission_contention"):
                        defer(item)
                        continue
                    if block:
                        _refused(record, block, outcome, store=data if fresh_claim else None)
                        continue
                    enqueued = True
                    if fresh_claim and (pid := outcome.get("project_id")) and (
                            (not item.get("project_admission") and not prepared_task.get("project_id")) or
                            (record.get("retarget_recovered_resource") is True and
                             str(record["task"].get("project_id") or "").strip() == pid)):
                        meta = outcome["metadata"]  # a deferred preparation may still share the nested record
                        outcome["metadata"] = {**meta, "schedule_occurrence": {**meta["schedule_occurrence"], "room_proven": True}}
                    item["task"] = outcome  # preserve host-stamped continuation and admission facts
                    landed = _write_receipt(item, record, admitted_closure=admitted_closure, due=due)
                    if landed is not True:
                        _unqueue([str(occ["task_id"])])
                        if landed == "expired":
                            discard_claim(record, store=data)
                        elif landed == "not_due" and due is not None:
                            item["task"] = prepared_task
                            defer_until_due(item, record, due)
                        else:
                            set_hold(record, "receipt_failed", "the admission receipt could not be written and verified")
                        continue
            except Exception as exc:
                if not contention(exc):
                    raise
                if enqueued:  # a rolled-back or unread receipt: reconcile prepares or republishes it
                    _unqueue([str(occ["task_id"])])
                item["task"] = prepared_task
                defer(item)
                continue
            if current.get("phase") == "claimed":
                _advance(record, current)
            current["phase"] = "admitted"
            record["occurrence"] = current
            admitted.append(str(occ["task_id"]))
        if not changed:
            return
        try:
            if _write_scheduled_tasks(data) is False:
                raise OSError("schedule write returned False")
        except Exception:
            _unqueue(admitted)  # the receipts stand; the rows' claims reconcile next pass
            log.error("Scheduled task store write failed after admission; admitted tasks withdrawn", exc_info=True)
            return
        released.update((tid, token) for tid, token in data.get(_DISCARDED_PREPARATIONS, {}).items() if tid not in earlier)
        if admitted:
            published = None
            with _schedule_phase("queue_snapshot_publish", failed_return=lambda: published is not True):
                published = q.publish_queue_snapshot(reason="scheduled_tasks")
            if published is not True:
                _unqueue(admitted)  # republished from their receipts next pass
                log.error("Queue snapshot failed after scheduled admission; %d task(s) withdrawn", len(admitted))


def _refused(record: Dict[str, Any], block: str, outcome: Dict[str, Any], *, store: Optional[dict] = None) -> None:
    detail = str(outcome.get("_admission_detail") or outcome.get("_worker_pool_disabled_reason") or "")
    trigger = record.get("trigger") if isinstance(record.get("trigger"), dict) else {}
    if block == "project_routing_fence" and outcome.get("_project_lifecycle") == "tombstoned":
        message = f"Scheduled task was not queued: the project {outcome.get('_project_id') or ''} was deleted."
        discard_claim(record, store=store)
        record["last_error"] = message
        if str(trigger.get("type") or "cron") == "once":
            record.update(enabled=False, completed_at=utc_now_iso(), next_run_at="")
        else:
            set_hold(record, block, message, retry_sec=24 * 3600)
            record["hold"]["lifecycle"] = "tombstoned"  # a watch reads no more until an edit lifts it (schedule_watch)
        return
    set_hold(record, block, detail)


def _write_receipt(item: Dict[str, Any], record: Dict[str, Any], *, admitted_closure: tuple | list = (),
                   due: Optional[datetime.datetime] = None) -> bool | Literal["expired", "not_due"]:
    """Commit the frozen task and room over absence or this token's undispatched receipt.
    The returned document proves the write without another read under Q. Only a proven
    absent first receipt can be refused by the clock inside its transaction."""
    from ouroboros.task_results import STATUS_SCHEDULED, write_task_result
    from supervisor.schedule_time import recurrence_over

    task, occ = item["task"], item["occurrence"]
    timing = (task.get("metadata") or {}).get("schedule_occurrence") or {}
    receipt = {"schedule_id": item["schedule_id"], "token": occ["token"],
               "due_at": timing.get("due_at") or occ.get("due_at"),
               "status": "accepted", "dispatch": "none", "task": task}

    def _accept(current: Dict[str, Any], incoming: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if not current:
            return incoming
        prior = current.get("schedule_admission") if isinstance(current.get("schedule_admission"), dict) else {}
        if (str(current.get("status") or "") != STATUS_SCHEDULED or prior.get("token") != occ["token"]
                or prior.get("schedule_id") != item["schedule_id"]
                or (prior.get("task") or {}).get("id") != task["id"] or prior.get("dispatch") != "none"):
            return None
        for key in ("_owner_hold", "_consciousness_continuation"):
            if key in current:
                task[key] = copy.deepcopy(current[key])
        return incoming

    cutoff: Optional[Literal["expired", "not_due"]] = None

    def _before_write(_txn: Any, current: Dict[str, Any], document: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        nonlocal cutoff
        if not current:
            now = datetime.datetime.now(datetime.timezone.utc)
            cutoff = "expired" if recurrence_over(record, now, due) else "not_due" if due is not None and due > now else None
            if cutoff:
                return None
        return document

    try:
        stored = write_task_result(
            _queue().DRIVE_ROOT, str(task["id"]), STATUS_SCHEDULED, _field_projector=_accept,
            _last_word=_before_write if record.get("until") and not item.get("stored_task") else None,
            strict_existing_dict=True, _admitted_closure=admitted_closure,
            root_task_id=str(task["id"]), actor_id="scheduler", delegation_role="root",
            chat_id=task.get("chat_id"), project_id=str(task.get("project_id") or ""),
            description=str(task.get("description") or task.get("text") or ""),
            expected_output=str(task.get("expected_output") or ""), constraints=str(task.get("constraints") or ""),
            context=str(task.get("context") or ""), deadline_at=str(task.get("deadline_at") or ""),
            allowed_resources=task.get("allowed_resources") if isinstance(task.get("allowed_resources"), dict) else {},
            task_contract=task.get("task_contract") if isinstance(task.get("task_contract"), dict) else {},
            result="Scheduled task queued.", metadata=dict(task.get("metadata") or {}),
            schedule_id=item["schedule_id"], schedule_name=str(record.get("name") or ""),
            schedule_admission=receipt,
            **{key: task[key] for key in ("title", "suggested_name", "objective") if task.get(key)},
            **({"reasoning_effort": task["reasoning_effort"]} if task.get("reasoning_effort") else {}),
            **({"billing_group": task["metadata"]["billing_group"]}
               if (task.get("metadata") or {}).get("billing_group") else {}),
            **{key: task[key] for key in ("_owner_hold", "_consciousness_continuation") if key in task})
        if not isinstance(stored, dict):
            return False
    except Exception as exc:
        if contention(exc):
            raise  # rolled back or committed-but-unreturned: ``reconcile`` decides next pass
        log.warning("Scheduled admission receipt failed for %s", task.get("id"), exc_info=True)
        return False
    if cutoff and not stored:
        return cutoff
    got = stored.get("schedule_admission") if isinstance(stored.get("schedule_admission"), dict) else {}
    landed = (stored.get("task_id") == task["id"] and str(stored.get("status") or "") == STATUS_SCHEDULED
              and got == receipt)
    if landed and task.get("suggested_name"):
        from supervisor.worker_chat_lane import _broadcast_task_named

        # The live card is born named (pooled progress frames carry no name); replay reads the document.
        _broadcast_task_named({"type": "task_named", "task_id": str(task["id"]), "suggested_name": str(task["suggested_name"])})
    return landed


class ReceiptChanged(ValueError):
    """A prepared receipt no longer describes this pass; defer without a durable hold."""


def observed_signatures(root, task_ids):
    """One zero-wait check of addressed projections; busy is not an empty store."""
    from ouroboros.store import StoreBusy, acquisition_budget
    from ouroboros.task_store import signatures

    try:
        with acquisition_budget(0):
            return signatures(root, task_ids) if task_ids else {}
    except StoreBusy:
        return None


def prepare_receipts(records: List[Dict[str, Any]], *, drive_root: pathlib.Path) -> TaskOwnershipRead:
    """One pass's addressed receipts, outside Q; errors remain errors at consumption.

    Body and handoff writers advance the signature. Display-only task-card writes
    do not, but none of these decisions consumes their line/counter fields.
    """
    from ouroboros.store import acquisition_budget

    reads = TaskOwnershipRead(drive_root)
    # Reconciliation and repair read the binding. GC skips in-flight rows, so for
    # its candidates the binding already is last_task_id. Outcome-only history is separate.
    task_ids = {tid for row in records if (tid := binding_task_id(row))}
    for tid in sorted(task_ids):
        try:
            with acquisition_budget(0):  # an optional observation defers on contention
                reads.load(tid)
        except Exception:
            pass  # TaskOwnershipRead retains the exact failure, never an absent row.
    return reads


def prepare_relations(records: List[Dict[str, Any]], reads: TaskOwnershipRead) -> Dict[str, Dict[str, Any]]:
    """Beside the receipts and off Q: what the origin of each accepted, unstarted occurrence proves (``_origin_relation``).

    Binding repair consumes this under Q. Only a receipt still keeping the old carrier costs reads (the walk that proof
    describes, each pass while it stays queued), and contention proves nothing: the next pass reads it again."""
    from ouroboros.store import acquisition_budget

    relations: Dict[str, Dict[str, Any]] = {}
    for record in records:
        tid = binding_task_id(record)
        stored = reads.rows.get(tid) or {}
        receipt = stored.get("schedule_admission")
        if (stored.get("status") == "scheduled" and isinstance(receipt, dict)
                and receipt.get("dispatch") == "none" and isinstance(receipt.get("task"), dict)):
            with acquisition_budget(0):
                relation = _origin_relation(receipt["task"], record)
            if relation:
                relations[tid] = relation
    return relations


def _read_back(task_id: str, *, drive_root: Optional[pathlib.Path] = None,
               reads: Optional[TaskOwnershipRead] = None) -> Dict[str, Any]:
    """Strict receipt, or a prepared body after a zero-wait signature check under Q.

    A changed/unprepared identity waits a pass; unreadable is never absence. Other
    callers keep their strict direct read and its existing locking contract.
    """
    from ouroboros.task_results import load_task_result

    if reads is not None:
        if task_id in reads.errors:
            reads.load(task_id)  # refused again, in the same words
        if task_id not in reads.rows:
            raise ReceiptChanged(task_id)
        state = reads.recheck((task_id,))
        if state == CHANGED:
            raise ReceiptChanged(task_id)
        if state == BUSY:
            from ouroboros.store import StoreBusy
            raise StoreBusy("schedule receipt signature busy", reason="contention")
        return reads.prepared(task_id)
    return load_task_result(drive_root if drive_root is not None else _queue().DRIVE_ROOT, task_id, strict=True) or {}


def _unqueue(task_ids: List[str]) -> None:
    q = _queue()
    wanted = set(task_ids)
    if wanted:
        q.PENDING[:] = [row for row in q.PENDING if not (isinstance(row, dict) and str(row.get("id") or "") in wanted)]


def _occurrence_of(task: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    occ = (task.get("metadata") or {}).get("schedule_occurrence") if isinstance(task.get("metadata"), dict) else None
    return occ if isinstance(occ, dict) else None


def record_dispatch_possible(task: Dict[str, Any]) -> bool:
    """Before a worker receives a schedule-born task: durably say it MAY run now (alone).

    Strict and verified by reading the canonical file back; ``False`` means do not
    dispatch (the task stays pending). The launcher writes the same receipt mark in
    one transaction with the Project mark (``worker_assignment._commit_launch``).
    Tasks without an occurrence are untouched (``True``)."""
    from supervisor.task_admission import commit_dispatch_marks

    projection = dispatch_projection(task)
    if projection is None:
        return True
    if commit_dispatch_marks(task, [projection]) is not True:
        return False
    try:
        return mark_occurrence_row(task, redispatch=projection.redispatch)
    except Exception:
        return False


def dispatch_projection(task: Dict[str, Any], *, row: str = "") -> Optional[Any]:
    """The schedule half of a launch's dispatch mark; None for a task without an occurrence.

    Only this token's receipt, not yet terminal, is marked — a terminal or foreign
    result is never re-dispatched through here. A custody re-queue of an
    already-possible occurrence (worker retry, budget resume) is marked again: that
    re-run is custody's decision, not a replay. ``row`` is ``occurrence_row``'s
    reading: a successor's row refuses a FIRST handoff before anything is written.
    """
    from types import SimpleNamespace
    from ouroboros.task_results import STATUS_INTERRUPTED, STATUS_RUNNING, STATUS_SCHEDULED

    occ = _occurrence_of(task)
    if occ is None:
        return None
    token, mark = str(occ.get("token") or ""), uuid.uuid4().hex[:12]
    schedule_id = str(occ.get("schedule_id") or "")
    projection = SimpleNamespace(token=token, mark=mark, redispatch=False)

    def project(current: Dict[str, Any], _incoming: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        admission = current.get("schedule_admission") if isinstance(current.get("schedule_admission"), dict) else {}
        if current.get("_owner_hold"):
            task["_owner_hold"] = copy.deepcopy(current["_owner_hold"])
            return None
        if (task.get("_owner_hold") or not token or not schedule_id
                or str(admission.get("token") or "") != token
                or not isinstance(admission.get("task"), dict)
                or admission["task"].get("id") != task.get("id")
                or str(admission.get("schedule_id") or "") != schedule_id
                or str(current.get("status") or "") not in {STATUS_SCHEDULED, STATUS_RUNNING, STATUS_INTERRUPTED}):
            return None
        projection.redispatch = admission.get("dispatch") == "possible"
        if row == "other" and not projection.redispatch:
            return None  # a first handoff needs its own row (custody may re-run an old one)
        return {"schedule_admission": {**admission, "dispatch": "possible", "dispatch_at": utc_now_iso(),
                                       "dispatch_mark": mark},
                "status": STATUS_RUNNING, "result": "Assigned to a worker."}

    def verify(stored: Dict[str, Any]) -> bool:
        got = stored.get("schedule_admission") if isinstance(stored.get("schedule_admission"), dict) else {}
        return (got.get("token") == token and got.get("dispatch_mark") == mark
                and str(stored.get("status") or "") == STATUS_RUNNING)

    projection.project, projection.verify = project, verify
    return projection


def occurrence_row(task: Dict[str, Any]) -> str:
    """Before the mark, under the caller's table hold: ``ours`` (the row still names this
    occurrence), ``absent`` (deleted: the frozen receipt alone suffices) or ``other``."""
    from supervisor.queue_schedules import load_schedule_store, schedule_table_transaction

    occ = _occurrence_of(task) or {}
    with schedule_table_transaction(_queue().DRIVE_ROOT):
        rows = load_schedule_store(_queue().DRIVE_ROOT).get("tasks") or []
    row = next((r for r in rows if r.get("id") == occ.get("schedule_id")), None)
    if row is None:
        return "absent"
    return "ours" if (row.get("occurrence") or {}).get("token") == occ.get("token") else "other"


def mark_occurrence_row(task: Dict[str, Any], *, redispatch: bool) -> bool:
    """After the receipt says ``possible``: the row's monotonic copy, read back.

    Custody may resume an old task after its occurrence retired, without editing a
    successor; a first handoff needs its row. A deleted schedule does not
    invalidate its frozen admitted task: the receipt is independently sufficient."""
    from supervisor.queue_schedules import _write_scheduled_tasks, load_schedule_store, schedule_transaction

    occ = _occurrence_of(task) or {}
    token = str(occ.get("token") or "")
    with schedule_transaction(_queue().DRIVE_ROOT):
        data = load_schedule_store(_queue().DRIVE_ROOT)
        row = next((r for r in data["tasks"] if r.get("id") == occ.get("schedule_id")), None)
        if row is not None:
            current = row.get("occurrence") or {}
            if current.get("token") != token:
                if redispatch:
                    occ["dispatch"] = "possible"
                return redispatch
            current["dispatch"] = "possible"
            if _write_scheduled_tasks(data) is False:
                return False
            saved = load_schedule_store(_queue().DRIVE_ROOT)
            if not any((r.get("occurrence") or {}).get("token") == token and
                       (r.get("occurrence") or {}).get("dispatch") == "possible" for r in saved["tasks"]):
                return False
    occ["dispatch"] = "possible"
    return True


def restore_allowed(task: Dict[str, Any]) -> bool:
    """Snapshot restore revives a schedule-born pending row only on ``replay``."""
    return restore_verdict(task) == "replay"


def own_receipt(task: Dict[str, Any], existing: Any) -> Dict[str, Any]:
    """The schedule receipt ``existing`` (this row's stored result, already read) holds for exactly this row's
    occurrence: its token, schedule and frozen row id; ``{}`` when missing or foreign. Pure: nothing is read."""
    occ = _occurrence_of(task) or {}
    admission = existing.get("schedule_admission") if isinstance(existing, dict) else None
    admission = admission if isinstance(admission, dict) else {}
    frozen = admission.get("task")
    return admission if (occ.get("token") and admission.get("token") == occ["token"]
                         and admission.get("schedule_id") == occ.get("schedule_id")
                         and isinstance(frozen, dict) and frozen.get("id") == task.get("id")) else {}


def restore_verdict(task: Dict[str, Any], *, waits_on: Any = None) -> str:
    """Snapshot restore's reading of one schedule-born pending row (``_restore_reading``). ``waits_on`` names the read
    failures that answer ``busy`` (read again) rather than ``unknown``; selected first attempts and the archive
    duty also defer unanswered I/O."""
    return _restore_reading(task, waits_on)[0]


def schedule_refusal_basis(verdict: str) -> str:
    """What the occurrence read established when it could not authorize replay."""
    return {"possible": "dispatch_unconfirmed", "settled": "schedule_settled",
            "busy": "schedule_receipt_busy"}.get(verdict, "schedule_receipt_unverified")


def _restore_reading(task: Dict[str, Any], waits_on: Any = None, *, read=None) -> tuple[str, Dict[str, Any]]:
    """``replay``: the receipt is readable, ours, still ``scheduled`` and never marked
    dispatchable. ``possible``: the receipt or row positively says a handoff may have
    happened and the task has not settled — restore holds it visibly, never replays
    it. ``busy``: contention or a read gap covered by the caller's retry policy — read again by reconciliation, or for
    a first attempt the snapshot calls possible, by the Project custody restore gates it with.
    ``settled`` (it ran) and ``unknown`` (missing, unreadable, foreign) are not
    replayed: custody owns a started run, and the scheduler's reconcile holds an
    unprovable one. A row without an occurrence replays unless it names a schedule."""
    waits_on = waits_on or contention
    occ = _occurrence_of(task)
    if occ is None:
        return ("unknown" if (task.get("metadata") or {}).get("schedule_id") else "replay"), {}
    from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, load_task_result
    from ouroboros.working_checkpoint import _read_once

    read = read or _read_once
    try:
        existing = read(load_task_result, _queue().DRIVE_ROOT, str(task.get("id") or ""), strict=True) or {}
    except Exception as exc:
        return ("busy" if waits_on(exc) else "unknown"), {}
    admission = own_receipt(task, existing)
    if not admission:
        return "unknown", existing
    frozen = admission["task"]
    for key in ("_owner_hold", "_consciousness_continuation"):
        if key in existing or key in frozen:
            task[key] = copy.deepcopy(existing.get(key, frozen.get(key)))
    if str(existing.get("status") or "") in _TRULY_TERMINAL_STATUSES:
        return "settled", existing
    if occ.get("dispatch") == "possible" or admission.get("dispatch") == "possible":
        return "possible", existing
    try:
        from supervisor.queue_schedules import load_schedule_store

        rows = read(load_schedule_store, _queue().DRIVE_ROOT).get("tasks") or []
    except Exception as exc:
        return ("busy" if waits_on(exc) else "unknown"), existing
    if any((r.get("occurrence") or {}).get("token") == occ.get("token") and
           (r.get("occurrence") or {}).get("dispatch") == "possible" for r in rows):
        return "possible", existing
    return ("replay" if str(existing.get("status") or "") == "scheduled" and admission.get("dispatch") == "none"
            else "unknown"), existing


def restore_snapshot_dispatch(task: Dict[str, Any], *, waits_on=None, read=None) -> tuple[str, bool]:
    """Boot's dispatch verdict and first-put proof from one occurrence observation, never a second receipt read."""
    verdict, existing = _restore_reading(task, waits_on, read=read)
    return verdict, verdict == "replay" and first_attempt(task) and _unstarted_receipt(existing)


def _unstarted_receipt(existing: Dict[str, Any]) -> bool:
    marked = existing.get("admitted_dispatch_attempt")
    return not existing.get("started_at") and (marked is None or type(marked) is int and marked == 1)


def first_dispatch_unsent(task: Dict[str, Any]) -> bool:
    """Whether a schedule-born row's own receipt proves its FIRST handoff never happened.

    Every launcher marks that receipt before any put, and the mark is monotonic, so a
    first attempt with no continuation carrier, no retry lineage and a ``replay``
    receipt was never sent — even when an earlier launcher's queue row (or Project
    mark of attempt 1) already said ``possible`` before a later step failed. Restore
    and hold release then treat it as never started under the existing stop/return
    authority. Rows without an occurrence, retries, continuations and unread or
    foreign receipts stay unknown."""
    if not first_attempt(task):
        return False
    verdict, existing = _restore_reading(task)
    return verdict == "replay" and _unstarted_receipt(existing)


def first_attempt(task: Dict[str, Any]) -> bool:
    """A schedule-born FIRST attempt: no continuation carrier and no retry lineage."""
    return not (_occurrence_of(task) is None or task.get("_attempt", 1) not in (None, 1)
                or "_working_recovery" in task
                or any(task.get(key) for key in ("original_task_id", "timeout_retry_from", "_owner_wait_resume",
                                                 "_budget_pause_resume", "_terminalization_retry")))
