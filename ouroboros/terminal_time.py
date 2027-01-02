"""Which attempt may end a task, which statuses settle it and when it ended.

The executor and copy-back compare the same attempt, drive, handoff and Resume
grant. Only the helper that owns a grant may report a refusal before using it.

The clock records the transition separately from publication. Its observer is the executor ending
its own attempt (``executor_terminal``), or the supervisor cancelling work it holds
(``supervisor_cancel``: when it recorded the cancel, never the moment a process died).
Recovery and legacy records stay unknown. A trusted replica transfers a matching fact;
its receiver never becomes a new clock. No history scan or timestamp inference.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Callable

SUPERVISOR_CANCEL = "supervisor_cancel"
OBSERVED_SOURCES = ("executor_terminal", SUPERVISOR_CANCEL)

STATUS_COMPLETED = "completed"
STATUS_REJECTED_DUPLICATE = "rejected_duplicate"
STATUS_FAILED = "failed"
STATUS_CANCELLED = "cancelled"

# Monotonic lifecycle: stale scheduled/running mirrors cannot overwrite cancellation
# or terminal outcomes (the ghost-subagent class). Unknown statuses never block.
_TRULY_TERMINAL_STATUSES = frozenset({
    STATUS_COMPLETED,
    STATUS_FAILED,
    STATUS_CANCELLED,
    STATUS_REJECTED_DUPLICATE,
})


def task_result_ended(row: Any) -> bool:
    """Only a well-formed row naming a final status settles."""
    return isinstance(row, dict) and isinstance(row.get("status"), str) and row["status"] in _TRULY_TERMINAL_STATUSES


def task_attempt_witness(row: dict) -> dict:
    metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
    return {**{key: row.get(key) for key in ("task_attempt", "_attempt", "started_at")},
            "metadata_attempt": metadata.get("attempt"), "metadata_task_attempt": metadata.get("task_attempt")}


def execution_owner_attempt(task_id, owner) -> int | None:
    """Read a host-stamped owner by exact task identity, not by lane or origin alone."""
    if not task_id or not isinstance(owner, dict) or owner.get("task_id") != task_id:
        return None
    value = owner.get("task_attempt")
    return value if type(value) is int and value >= 0 else None


def source_task_attempt(task: dict, *, recovered: bool = False) -> int | None:
    """Attempt of this producer's input, never the result current at publication."""
    owner = task.get("execution_owner" if recovered else "_execution_owner")
    value = task.get("task_attempt") if recovered else None
    if value is None and owner is not None:
        # A first direct turn has physical attempt 0 even when the queue tracks
        # its first dispatch as 1. An unbound owner cannot disambiguate them.
        return execution_owner_attempt(task.get("id") or task.get("task_id"), owner)
    if value is None:
        value = task.get("_attempt")
    if value is None:
        value = task.get("task_attempt")
    return value if type(value) is int and value >= 0 else None


def captured_task_attempt(task: dict, queue_attempt=None) -> int | None:
    """Physical attempt of a captured queue actor; queue 1 is not necessarily executor 1."""
    ordinal = task.get("_attempt") if queue_attempt is None else queue_attempt
    owner = execution_owner_attempt(task.get("id") or task.get("task_id"), task.get("_execution_owner"))
    if ordinal is None:
        return owner
    if type(ordinal) is not int or ordinal < 0:
        return None
    return 0 if ordinal == 1 and owner == 0 else ordinal


def first_launch_continued(task_id, owner, attempt) -> bool:
    """A first direct or Presence launch (``owner``, its stamp: physical 0) going on as attempt 1, its queue's own
    number: a Resume, its own return or an owner's answer hands the same work on. A crash retry is 2 and Continue
    another task (``supervisor.task_admission._working_attempt_refusal``)."""
    return (type(attempt) is int and attempt == 1 and isinstance(owner, dict)
            and owner.get("kind") in ("direct", "presence") and execution_owner_attempt(task_id, owner) == 0)


UNREADABLE_ATTEMPT = object()


def named_attempt(row: dict):
    """Compare legacy rows in their original precedence order. Metadata never establishes a new owner."""
    witness = task_attempt_witness(row)
    for key in ("task_attempt", "_attempt", "metadata_task_attempt", "metadata_attempt"):
        value = witness[key]
        if value is not None:
            return value if type(value) is int and value >= 0 else UNREADABLE_ATTEMPT
    return None


def superseded_attempt(row: dict, attempt: int | None) -> bool:
    """Even a possible later dispatch bars the old writer. It proves no start of its own."""
    from ouroboros.cancel_retry_lineage import discharged_retry_latch

    if discharged_retry_latch(row):
        return True
    if attempt is None:
        return "admitted_dispatch_attempt" in row
    mark = row.get("admitted_dispatch_attempt")
    if "admitted_dispatch_attempt" in row and (type(mark) is not int or mark < 1):
        return True  # admission writes whole numbers from 1: a damaged mark cannot rule out a later dispatch
    owner = execution_owner_attempt(row.get("task_id"), row.get("execution_owner"))
    return any(type(n) is int and n > attempt for n in (source_task_attempt(row, recovered=True), owner, mark))


def executor_held(row: dict, *, legacy_end=False) -> bool:
    """Only a child's already saved legacy end can win over an old cancel request (owner 4=A)."""
    return bool(row.get("_owner_hold") or row.get("status") == "cancel_requested" and not legacy_end)


def executor_fields(current: dict, fields: dict) -> dict | None:
    """Bind a worker's start, assignment or ending before the store derives the clock and read stamp."""
    attempt = fields["task_attempt"]
    if type(attempt) is not int or attempt < 0 or executor_held(current) or superseded_attempt(current, attempt):
        return None
    prior = source_task_attempt(current, recovered=True)
    if prior != attempt and (prior is not None or attempt > 1):
        # An assignment can replace the old start before the worker measures its own.
        if current.get("started_at"):
            fields.setdefault("started_at", None)
        if "_attempt" in current:
            fields["_attempt"] = attempt
    return fields


def same_drive(recorded, root) -> bool | None:
    """Whether two spellings name one physical drive. None proves neither: no path recorded or an unreadable disk."""
    if not recorded or not root:
        return None
    if str(recorded) == str(root):
        return True  # the ordinary case reads no file system
    from ouroboros.confined_files import same_store_object

    try:
        return same_store_object(recorded, root, strict=True)
    except (TypeError, OSError, ValueError):
        return None


def _assignment_drive(recorded, root, recovering: bool) -> bool | None:
    """An unreadable comparison of recorded paths leaves the missed assignment owed to archive recovery."""
    same = same_drive(recorded, root)
    if recovering and same is None and recorded and root:
        raise OSError("execution drive identity unavailable")
    return same


def dispatched_attempt(task: dict, root, *, recovering=False) -> int | None:
    """Only the host's physical handoff can move a live result past a missing start."""
    owner = task.get("_execution_owner")
    attempt = execution_owner_attempt(task.get("id"), owner)
    if (attempt is not None and type(task.get("_attempt")) is int and attempt == task["_attempt"]
            and owner.get("kind") in ("direct", "presence", "pooled")
            and isinstance(task.get("_phase_generation"), str) and task["_phase_generation"]
            and _assignment_drive(owner.get("data_root"), root, recovering)):
        return attempt
    return None


def mark_start_refusal(usage: dict) -> None:
    """Only the host branch that refused entry to the loop can attest this."""
    usage["_start_refused"] = True


def refused_resume(row) -> bool:
    """This worker ended before spending its Resume. Only verified copy-back can retire that grant."""
    limit = row.get("resource_limit") if isinstance(row, dict) else None
    return isinstance(limit, dict) and limit.get("status") == "abandoned" and bool(limit.get("grant_id"))


def resume_identity(point):
    return {key: point.get(key) for key in ("grant_id", "pause_id", "grant_generation", "pause_generation")}


def resume_notice_fields(task, event, drive):
    """Keep only a split helper's actual outgoing host frame beside its proposed ending."""
    from ouroboros.finalization_timing import without_finalization_timing

    point = task.get("_budget_pause_resume")
    if (not point or not event or event.get("terminal_origin") != "host_notice" or task.get("_is_direct_chat")
            or task.get("delegation_role") != "subagent" or same_drive(task.get("budget_drive_root"), drive) is not False):
        return {}
    return {"resume_notice": {"grant": resume_identity(point), "frame": without_finalization_timing(event)}}


def accept_resume_notice(txn, child, current, replica, document):
    """Only the first adoption can turn a worker's proposal into an outbox obligation."""
    from ouroboros.terminal_outbox import delivery_id_for

    proposal = replica.get("resume_notice")
    if not isinstance(proposal, dict) or task_result_ended(current) or not _same_helper(current, replica):
        return
    tid = current["task_id"]
    debt = txn.get_row("pending_drives", tid) or {}
    owner = debt.get("execution_owner") or {}
    attempt = execution_owner_attempt(tid, owner)
    frame, point = proposal.get("frame"), proposal.get("grant")
    pause = current.get("budget_pause") or {}
    grant = pause.get("grant") or {}
    if (not attempt or debt.get("task_id") != tid or owner.get("kind") != "pooled"
            or not same_drive(owner.get("data_root"), txn.root) or not same_attempt_witness(owner, replica.get("execution_owner"))
            or not same_attempt_witness(owner, document.get("execution_owner"))
            or not debt.get("handoff") or debt["handoff"] != replica.get("execution_handoff")
            or not same_drive(debt.get("execution_drive_root"), child)):
        return
    expected = {"grant_id": grant.get("grant_id"), "grant_generation": grant.get("generation"),
                "pause_id": pause.get("pause_id"), "pause_generation": pause.get("pause_generation")}
    if (not grant.get("grant_id") or grant.get("revoked_at") or not same_attempt_witness(expected, point)
            or not isinstance(frame, dict) or frame.get("type") != "send_message" or frame.get("role") != "system"
            or frame.get("task_id") != tid or frame.get("task_attempt") != attempt or document.get("task_attempt") != attempt
            or frame.get("terminal_origin") != "host_notice" or document.get("terminal_origin") != "host_notice"
            or frame.get("delivery_id") != delivery_id_for(tid, document.get("result"))
            or frame.get("terminal_record", frame.get("text")) != document.get("result")):
        return
    if (pause.get("state") == "resume_granted" and refused_resume(document) and point == resume_identity(document["resource_limit"])
            or pause.get("state") == "resumed" and grant.get("consumed_at")):
        document["resume_notice"] = frame


def _same_helper(row, producer) -> bool:
    """The issuing record and the worker or its returned copy must agree on the delegation."""
    return (row.get("delegation_role") == producer.get("delegation_role") == "subagent"
            and bool(row.get("parent_task_id")) and row["parent_task_id"] == producer.get("parent_task_id")
            and row.get("root_task_id") == producer.get("root_task_id") != row.get("task_id"))


def _refusal_copy(row) -> bool:
    """An executor's typed refusal can be a failure or a cancellation. A supervisor Stop never qualifies."""
    return (refused_resume(row) and row.get("status") in ("failed", "cancelled")
            and row.get("terminal_origin") == "host_notice" and bool(row.get("reason_code"))
            and bool(row["resource_limit"].get("abandoned_at"))
            and terminal_time_fact(row)["source"] == "executor_terminal")


def _newer_grant(previous, point) -> bool:
    """Reusing the drive requires a later grant of the very same pause."""
    old, new = previous.get("grant_generation"), point.get("grant_generation")
    return (type(old) is int and type(new) is int and old < new
            and previous["grant_id"] != point.get("grant_id")
            and previous.get("pause_id") == point.get("pause_id")
            and previous.get("pause_generation") == point.get("pause_generation"))


def _matches_grant(row, point, attempt, root, *, replica=False) -> bool:
    """The executor carries the exact source. A returned proposal carries only the two identities and generations."""
    from supervisor.task_admission import _exact_resume_granted

    pause = row.get("budget_pause") or {}
    if not _exact_resume_granted({"_budget_pause_resume": point}, root, existing=row):
        return False
    if not replica and (type(point.get("task_attempt")) is not int or point["task_attempt"] != attempt
                        or not point.get("source_ref") or point["source_ref"] != pause.get("source_ref")):
        return False
    return (bool(pause.get("pause_id")) and pause["pause_id"] == point.get("pause_id")
            and all(type(a) is int and type(b) is int and a == b for a, b in (
                (attempt, pause.get("task_attempt")), (point.get("pause_generation"), pause.get("pause_generation")),
                (point.get("grant_generation"), pause["grant"].get("generation")))))


def resume_drive_owner(task, tid, point, prior, root, drive) -> Callable[[dict], bool] | None:
    """For a replaceable refusal, return the grant check for both reads of the issuing row."""
    from ouroboros.owner_wait import governing_continuation

    attempt = dispatched_attempt(task, root)
    if (not _refusal_copy(prior) or prior.get("task_id") != tid or not _same_helper(prior, task)
            or not _newer_grant(prior["resource_limit"], point)
            or prior.get("budget_pause") or not same_drive(prior.get("drive_root"), drive)
            or governing_continuation(task) != "exact_pause" or not same_drive(task.get("drive_root"), drive)
            or attempt is None or named_attempt(prior) != attempt
            or executor_held(prior) or superseded_attempt(prior, attempt)):
        return None

    def owns(row):
        return (row.get("task_id") == tid and _same_helper(row, task) and row.get("admission_outcome") != "never_admitted"
                and _matches_grant(row, point, attempt, root) and ending_attempt(task, row, root) is not None)

    return owns


def held_result(row: dict, *, task=None, root=None, usage=None, fields=None, replica=None) -> bool:
    """Only a helper can end on a refused start before its loop consumes Resume.

    A root may already have an unsent answer. Recovery returns it to the exact
    pause. Only acceptance on the issuing drive retires a split helper's
    grant and takes custody of any notice.
    """
    from ouroboros.budget_pause import LIVE_PAUSE_STATES, STATE_ABANDONED, STATE_RESUME_GRANTED
    from ouroboros.cancel_retry_lineage import discharged_retry_latch
    from ouroboros.owner_wait import governing_continuation

    if executor_held(row) or discharged_retry_latch(row) or row.get("admission_outcome") == "never_admitted":
        return True
    pause = row.get("budget_pause") or {}
    if pause.get("state") != STATE_RESUME_GRANTED:
        # The execution drive carries the issuing drive's checked proposal, never its live pause.
        return (replica is not None or pause.get("state") in LIVE_PAUSE_STATES
                or bool(usage and usage.get("_start_refused") is True and not usage.get("_refused_resume")
                        and task and governing_continuation(task) == "exact_pause"))
    if replica is None:
        if (not task or task.get("id") != row.get("task_id") or governing_continuation(task) != "exact_pause"
                or not usage or usage.get("_start_refused") is not True or "_exception_end" in usage
                or usage.get("terminal_origin") != "host_notice" or not usage.get("reason_code")
                or usage.get("execution_status") not in ("infra_failed", "cancelled")):
            return True
        point = task["_budget_pause_resume"]
        attempt = dispatched_attempt(task, root)
    else:
        if not _refusal_copy(replica) or replica.get("task_id") != row.get("task_id"):
            return True
        usage = replica
        point = replica["resource_limit"]
        attempt = replica.get("task_attempt")
    if not _matches_grant(row, point, attempt, root, replica=replica is not None):
        return True
    if not _same_helper(row, task if replica is None else replica):
        if replica is None:
            import logging

            logging.getLogger(__name__).warning("Task %s refused before Resume (%s), keeping its saved pause",
                                                row["task_id"], usage["reason_code"])
        return True
    if fields is not None:
        import time

        ended = point["abandoned_at"] if replica is not None else time.time()
        fields["budget_pause"] = {**pause, "state": STATE_ABANDONED, "abandoned_at": ended,
                                  "abandon_reason": usage["reason_code"]}
        fields["resource_limit"] = {"status": STATE_ABANDONED, "abandoned_at": ended, **resume_identity(point)}
    return False


def pool_handoff(task, root, *, txn=None) -> bool | None:
    """Check one pending drive, including a same-attempt Resume. Conversation retries bypass drive_started.

    True is this launch and False another one. None proves neither.
    """
    tid = task["id"]
    if txn is None:
        from ouroboros.store import open_store

        with open_store(root, write=False) as read:
            return pool_handoff(task, root, txn=read)
    debt = txn.get_row("pending_drives", tid)
    if not debt or not debt.get("handoff"):
        return None  # no proof for copy-back, no proof of a replacement for a live actor
    if debt.get("task_id") != tid or debt["handoff"] != task["_phase_generation"]:
        return False
    return same_drive(debt.get("execution_drive_root"), task.get("drive_root") or root)


def displaced_handoff(task, current, root, *, txn=None):
    """Resume may replace a pool handoff without changing the attempt or publishing a start."""
    return (dispatched_attempt(task, root) is not None and task["_execution_owner"]["kind"] == "pooled"
            and pool_handoff(task, root, txn=txn) is False)


def pre_answer_refresh(status, checkpoint) -> bool:
    """A pre-answer naming cost used to leave this command alone on a live attempt."""
    return checkpoint == {"post_task_synthesis": "refresh"} and status in ("requested", "scheduled", "running", "interrupted")


def ending_checkpoint(row: dict):
    checkpoint = row.get("root_phase_checkpoint")
    return None if pre_answer_refresh(row.get("status"), checkpoint) else checkpoint


def ending_attempt(task: dict, current: dict, root, *, legacy_finish=False, recovering=False) -> dict | None:
    """Return the executor's fields for this row, or None when it cannot claim the ending.

    The first direct carrier can name physical 0 under queue ordinal 1. A return with
    its own stamp of 1, or a crash retry of 2, may find that first start still on disk.
    """
    attempt = source_task_attempt(task)
    held = named_attempt(current)
    recorded = source_task_attempt(current, recovered=True)
    if attempt is None:
        if task.get("_execution_owner") is not None:
            return {} if legacy_finish and not current else None
        if named_attempt(task) is not None:
            return None
        # The original unnumbered finish can close an open start without numbering it.
        if legacy_finish and not task_result_ended(current) and held in (None, recorded):
            attempt = recorded
        elif held is not None or recorded is not None:
            return None
    elif task.get("_execution_owner") is not None and captured_task_attempt(task) != attempt:
        return None
    if current.get("task_id", task.get("id")) != task.get("id"):
        return None
    if attempt is not None and (held not in (None, attempt) or recorded not in (None, attempt)):
        if (task_result_ended(current) or ending_checkpoint(current) or type(recorded) is not int
                or held not in (None, recorded) or attempt <= recorded
                or dispatched_attempt(task, root, recovering=recovering) != attempt):
            return None
    elif task.get("started_at") and current.get("started_at") and task["started_at"] != current["started_at"]:
        return None
    if attempt is None:
        return {} if "admitted_dispatch_attempt" not in current else None
    fields = {"task_attempt": attempt}
    owner = task.get("_execution_owner")
    split = (task.get("drive_root") and dispatched_attempt(task, root, recovering=recovering) == attempt
             and owner["kind"] == "pooled" and _assignment_drive(task["drive_root"], root, recovering) is False)
    # A return can reuse the attempt and drive. Copy-back checks the exact owner of this handoff.
    if owner and (recorded != attempt or not current.get("execution_owner") or (split and not task_result_ended(current))):
        fields["execution_owner"] = owner
    if split:
        fields["execution_handoff"] = task["_phase_generation"]
    return executor_fields(current, fields)


def _split_hold(current: dict, recovered_attempt: int | None) -> bool:
    """Recovery can have parked the very worker whose ending the pending drive proves, before its start
    reached the issuing store. Discount only that sleep, keeping every independent control."""
    from ouroboros.budget_pause import STATE_PAUSED
    from ouroboros.owner_pause import fence_closed
    from ouroboros.work_stop import retained_warm_sleep, retains_direct_wait

    pause, wait = current.get("budget_pause") or {}, current.get("owner_wait")
    limit = current.get("resource_limit") or {}
    if (recovered_attempt is not None and pause.get("state") == STATE_PAUSED and not pause.get("grant")
            and type(pause.get("task_attempt")) is int and pause["task_attempt"] == recovered_attempt
            and retained_warm_sleep(pause, wait) and type(wait.get("task_attempt")) is int
            and pause.get("source_ref") and wait.get("source_ref") and not fence_closed(current.get("owner_pause"))
            and (not limit or isinstance(limit, dict) and limit.get("status") == "budget_hold"
                 and retains_direct_wait(limit.get("reason")))):
        current = {**current, "budget_pause": None}
    return held_result(current)


def split_attempt_fields(root, child, task, current, replica, *, txn=None, observed_drive=None) -> dict:
    """A pool handoff under file custody can supply a missed assignment at copy-back.

    After a crash the installation's pending drive supplies the launch, and
    the executor's ending must echo it. A replica alone never chooses an attempt.
    The receiving store still compares its original witness for terminal time.
    """
    if (not child or not current or task_result_ended(current) or not task_result_ended(replica)
            or not current.get("task_id") or current["task_id"] != replica.get("task_id")
            or current.get("task_attempt") == replica.get("task_attempt")):
        return {}
    recovered = task is None
    if recovered:
        if not replica.get("execution_handoff"):
            return {}
        if txn is None and observed_drive is None:
            from ouroboros.store import open_store

            with open_store(root, write=False) as read:
                return split_attempt_fields(root, child, task, current, replica, txn=read)
        # A passive read may already have located the replica by this very receipt.
        # A writer always checks its own transaction.
        debt = (txn.get_row("pending_drives", current["task_id"]) if txn is not None else observed_drive) or {}
        owner = debt.get("execution_owner")
        task = {"id": debt.get("task_id"), "_execution_owner": owner,
                "_attempt": execution_owner_attempt(current["task_id"], owner),
                "_phase_generation": debt.get("handoff"), "drive_root": debt.get("execution_drive_root")}
    attempt = dispatched_attempt(task, root, recovering=recovered)
    if (attempt is None or task["_execution_owner"]["kind"] != "pooled"
            or task.get("id") != current["task_id"]
            or replica.get("execution_handoff", task["_phase_generation"]) != task["_phase_generation"]
            or type(replica.get("task_attempt")) is not int or replica["task_attempt"] != attempt
            or not same_attempt_witness(task["_execution_owner"], replica.get("execution_owner"))
            or terminal_time_fact(replica)["source"] != "executor_terminal"
            or _split_hold(current, attempt if recovered else None)
            or not _assignment_drive(task.get("drive_root"), child, recovered)
            or _assignment_drive(child, root, recovered) is not False
            or replica.get("drive_root") not in (None, "")
            and not _assignment_drive(replica["drive_root"], child, recovered)):
        return {}
    claim = ending_attempt(task, current, root, recovering=recovered)
    if claim and (recovered or pool_handoff(task, root, txn=txn)):
        return claim
    return {}


def split_handoff_displaced(root, child, task, current, replica, *, txn=None, observed_drive=None) -> bool:
    """Reject a split ending when the host's handoff or dispatch proves another generation owns the drive."""
    if not isinstance(replica, dict) or task_result_ended(current) or not task_result_ended(replica):
        return False
    split = bool(child) and same_drive(child, root) is False
    handoff = replica.get("execution_handoff") if split else None
    stamped = isinstance(handoff, str) and bool(handoff)
    if stamped:
        if replica.get("drive_root") not in (None, "") and same_drive(replica["drive_root"], child) is False:
            return True
        if isinstance(task, dict) and isinstance(task.get("_phase_generation"), str) and task["_phase_generation"]:
            if handoff != task["_phase_generation"]:
                return True
    pooled_task = (isinstance(task, dict) and dispatched_attempt(task, root) is not None
                   and task["_execution_owner"]["kind"] == "pooled")
    tid = (current or {}).get("task_id") or replica.get("task_id") or (task or {}).get("id")
    if not pooled_task and not (stamped and tid):
        return False
    if txn is None and (observed_drive is None or pooled_task):
        from ouroboros.store import open_store

        with open_store(root, write=False) as read:
            return split_handoff_displaced(root, child, task, current, replica, txn=read)
    if pooled_task and pool_handoff(task, root, txn=txn) is False:
        return True
    if not (stamped and tid):
        return False
    debt = txn.get_row("pending_drives", str(tid)) if txn is not None else observed_drive
    if not debt or not debt.get("handoff"):
        return False
    return (debt.get("task_id") != str(tid) or debt["handoff"] != handoff
            or same_drive(debt.get("execution_drive_root"), child) is False
            or "execution_owner" in debt and replica.get("execution_owner") is not None
            and not same_attempt_witness(debt["execution_owner"], replica["execution_owner"]))


def same_attempt_witness(left: dict, right) -> bool:
    return isinstance(right, dict) and left.keys() == right.keys() and all(
        value == right[key] and type(value) is type(right[key]) for key, value in left.items())


def terminal_time_fact(row: dict) -> dict:
    """Validate a host record's fact; generic ts/updated_at are never evidence."""
    attempt = task_attempt_witness(row)
    unknown = {"v": 1, "occurred_at": None, "source": "unknown", "attempt": attempt}
    fact = row.get("terminal_time")
    if not isinstance(fact, dict) or fact.get("v") != 1 or not same_attempt_witness(attempt, fact.get("attempt")):
        return unknown
    if fact.get("source") not in OBSERVED_SOURCES or not isinstance(fact.get("occurred_at"), str):
        return unknown
    try:
        parsed = datetime.fromisoformat(fact["occurred_at"].replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            return unknown
    except ValueError:
        return unknown
    return {"v": 1, "occurred_at": fact["occurred_at"], "source": fact["source"], "attempt": attempt}


def preserve_terminal_attempt(canonical: dict, incoming: dict, *, foreign: bool = False) -> dict:
    """An immutable terminal fact and its validating witness travel together.

    Enrichment cannot turn a settled attempt into another attempt, nor a ``foreign``
    replica (another attempt's) a live one. Explicit reopen/reset still owns that
    transition; unrelated metadata remains writable.
    """
    fields = dict(incoming)
    if canonical.get("status") not in _TRULY_TERMINAL_STATUSES and not foreign:
        return fields
    for key in ("task_attempt", "_attempt", "started_at"):
        if key in canonical:
            fields[key] = canonical[key]
        else:
            fields.pop(key, None)
    if "metadata" in fields:
        metadata = dict(fields["metadata"]) if isinstance(fields["metadata"], dict) else {}
        original = canonical.get("metadata")
        original = original if isinstance(original, dict) else {}
        for key in ("attempt", "task_attempt"):
            if key in original:
                metadata[key] = original[key]
            else:
                metadata.pop(key, None)
        fields["metadata"] = metadata
    return fields


def terminal_time_patch(existing, incoming, *, status, task_id, observed_at=None, replica=None,
                        source="executor_terminal"):
    """``source`` names the observer of ``observed_at``; the supervisor observes only its own cancel."""
    if status not in _TRULY_TERMINAL_STATUSES:
        return {}
    merged = {**existing, **incoming, "task_id": task_id}
    if existing.get("status") in _TRULY_TERMINAL_STATUSES:
        # A legacy/unknown terminal is just as immutable as a known one.
        fact = terminal_time_fact(existing)
    elif (replica is not None and replica.get("task_id") == task_id
          and task_attempt_witness(replica) == task_attempt_witness(merged)
          and (not existing or task_attempt_witness(replica) == task_attempt_witness(existing))):
        # Compare BEFORE the replica overlay: it cannot replace the receiver's
        # attempt witness and thereby authenticate its own stale occurrence.
        fact = terminal_time_fact(replica)
    elif observed_at and (source == "executor_terminal" or (source == SUPERVISOR_CANCEL and status == "cancelled")):
        fact = {"v": 1, "occurred_at": observed_at, "source": source,
                "attempt": task_attempt_witness(merged)}
    else:
        fact = terminal_time_fact({**merged, "terminal_time": None})
    return {"terminal_time": fact}


def replica_terminal_time(canonical, replica):
    """Read-side overlay follows the same attempt and immutable-fact rule."""
    if canonical.get("status") in _TRULY_TERMINAL_STATUSES:
        return terminal_time_fact(canonical)
    if not canonical or (canonical.get("task_id") == replica.get("task_id")
                         and task_attempt_witness(canonical) == task_attempt_witness(replica)):
        return terminal_time_fact(replica)
    return terminal_time_fact({**canonical, **replica, "terminal_time": None})
