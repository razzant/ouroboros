"""Confirmed pause disclosures, retained on the task until local chat records them.

The pause writer registers an episode in the SAME result update as confirmation,
and that write publishes the task in the ``pause_notices`` obligation set
(``ouroboros/obligations.py``) before the result is replaced. The off-loop
maintenance owner reads that set, so a pass costs one result read per task that
owes a notice: it never enumerates completed results and never reads chat
history. The saved chat row is the receipt, recorded by notice id when the
append lands (``ouroboros/notice_receipts.py``) and dropped once the task
acknowledges it; it is never proof of external delivery. Resume and later
pauses retain the duty. No separate outbox or lifecycle authority exists.
Continue, cold sleep and Resume name an unattributed damaged record with the
same bounded fact and words (``gap_fact``, ``gap_words``).
"""
from __future__ import annotations

import logging
import pathlib
import threading
import time
from contextlib import contextmanager
from typing import Any

from ouroboros.host_notice import phrase
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
_LOCK = threading.Lock()

# What a return of saved or parked work says the same way at every door: a Pause, a restart, a crash, a saved wait, a cold
# sleep. A door joins the ones true of it and adds what it alone knows; none of them tells the mind what to do about it.
COUNTERS_STAND = "Cumulative spend, rounds and elapsed execution time were NOT reset."
EFFECTS_STAND = "What the calls above returned stands as recorded; none was run again, and repeating one may repeat its effects."
TOOLS_ENDED = ("The earlier browser, task-session connections and task-local services ended or are out of reach: what they "
               "returned above tells what was, not what runs now.")
FILES_MAY_DIFFER = "Files may have changed since: what was read above tells what they held then."


@contextmanager
def observe_pause_save(fault: dict, stage: str):
    """Name only the operation that actually raised, without changing its exception or retry path."""
    try:
        yield
    except Exception:
        fault["stage"] = stage
        raise


def pause_save_failure(exc: BaseException, location: dict) -> dict:
    """The failed exact pause's sanitized diagnostic, not an inference about its original checkpoint."""
    import sqlite3

    from ouroboros.store import StoreError

    fact = {"operation": "save_exact_pause", "error_type": type(exc).__name__, **location}
    errno = getattr(exc, "errno", None)
    if type(errno) is int:
        fact["errno"] = errno
    sqlite_error = exc.__cause__ if isinstance(exc, StoreError) else exc
    code = getattr(sqlite_error, "sqlite_errorcode", None) if isinstance(sqlite_error, sqlite3.Error) else None
    if type(code) is int:
        fact["sqlite_errorcode"] = code
    if getattr(exc, "rollback_confirmed", None) is True:
        fact["rollback_confirmed"] = True
    return fact


def authority_interruption_notice(fact: dict, *, subject: str, code: str) -> dict:
    """Render the recorded authority failure; diagnostic fields belong in Details. A Safety objection no record could
    keep is named as itself, never as the control read whose rail carried it."""
    refused = fact["kind"] == "refused"
    values = {}
    if refused:
        template = ("No new paid call was admitted because this task's billing lineage is missing or not its own; this "
                    "is not a budget limit, neither waiting nor a budget change repairs it, and saved work stays retained.")
    else:
        if fact.get("cause") == SAFETY_RECORD_UNWRITABLE:
            failed = ("The call did not run because this work's Safety record could not keep the objection a reading raised, "
                      "and this task's exact pause could not be saved")
        else:
            target = subject if subject in {"billing authority", "dispatch-fence authority"} else "{subject}"
            failed = (f"No new paid call was admitted because this task's {target} could not be read and its exact pause "
                      "could not be saved")
            if target == "{subject}":
                values["subject"] = subject
        template = f"{failed}; this is not a budget limit, saved work stays retained, and nothing unsaved is promised back."
    raw = fact["detail"]
    if not refused:
        raw += f"; pause: {fact['exact_pause_unavailable'] or 'no actor context'}"
    if failure := fact.get("pause_save_failure"):
        raw += f"; exact pause: {failure['error_type']}"
        for key, label in (("stage", "stage"), ("errno", "errno"), ("sqlite_errorcode", "SQLite code"),
                           ("rollback_confirmed", "rollback confirmed")):
            if key in failure:
                raw += f"; {label}: {failure[key]}"
    text, said = phrase(code, template, details=raw, **values)
    return {"text": text, "record": f"{text} ({raw})", **said}


def pause_hold_facts(reason: str, *, exc: BaseException | None = None, detail: dict | None = None) -> dict:
    """One typed hold fact: WHY this task is still fenced and nonterminal."""
    from ouroboros.store import StoreBusy
    row = {"hold_reason": reason, "observed_at": time.time()}
    if exc is not None:
        row["error"] = f"{type(exc).__name__}: {str(exc)[:200]}"
        row["retryable_contention"] = (isinstance(exc, StoreBusy) and exc.reason == "contention"
                                       and getattr(exc, "rollback_confirmed", False) is True)
    if detail is not None:
        row["unsettled"] = {
            "review_attempts": (detail.get("review_attempts") or {}).get("unsettled") or [],
            "tool_futures": (detail.get("tool_futures") or {}).get("unsettled") or [],
            "observation_error": str(detail.get("observation_error") or ""),
        }
    return row


def notice_fields(current: dict, root: Any, task_id: str, episode_id: str, reason: str, *,
                  fence: dict | None = None, cause: str | None = None, pause: dict | None = None) -> dict:
    """Called inside the result writer, only for a newly confirmed pause episode.

    ``fence`` is the owner Pause this episode confirms: the author it declared
    (``control_actor.pause_author``) is kept with the notice, so a later Pause
    of the same task never rewords it. So are the damaged records its census
    settled without (``membership_gaps``): the owner reads them in this row.
    """
    from ouroboros.control_actor import pause_author

    if not episode_id or reason not in {"budget", "owner", "authority"}:
        return {}
    # Rechecking an unreadable authority can pause repeatedly without asking the owner to act.
    # A new failure to save a Safety objection changes the next step and needs its own notice.
    if pause is not None:
        cause = pause.get("cause")
    once_per_work = reason == "authority" and cause != SAFETY_RECORD_UNWRITABLE
    identity = f"pause:{task_id}:{'authority' if once_per_work else episode_id}"
    pending = dict(current.get("pause_notices") or {})
    if once_per_work:
        from ouroboros.work_stop import failed_wake_return_fields

        if current.get("wake_return_notice_registered"):
            return {}
        if pause and failed_wake_return_fields(pause):
            # Replace the promise in its one slot, even if already acknowledged. A late
            # acknowledgement of the promise cannot retire the changed notice.
            pending[identity] = {"reason": reason, "cause": cause, **pending.get(identity, {}),
                                 "confirmed_at": utc_now_iso(), "wake_return_refused": True}
            return {"pause_notices": pending, "authority_notice_registered": True, "wake_return_notice_registered": True}
        if current.get("authority_notice_registered"):
            return {}
        if identity in pending:
            return {"authority_notice_registered": True}
    by = {"by": pause_author(fence)} if fence is not None else {}
    gaps = (fence or {}).get("membership_gaps")
    gaps = {"membership_gaps": dict(gaps)} if isinstance(gaps, dict) and gaps.get("count") else {}
    pending.setdefault(identity, {"reason": reason, "confirmed_at": utc_now_iso(), **by, **gaps, **({"cause": cause} if cause else {})})
    return {"pause_notices": pending, **({"authority_notice_registered": True} if once_per_work else {})}


_RETAINED = "Its work is retained; Resume continues it."
GAP_ROWS = 20  # a membership gap names this many unattributed rows and counts all of them


def gap_fact(rows: list, prior: Any = None) -> dict:
    """The damaged rows a tree census tied to no tree, as one bounded fact (``membership_gaps``). Joined to
    ``prior`` (a closed Pause's fact, at its Resume) each row is named once, the Pause's first, and the count
    never drops below the Pause's own, which may count rows it could not name."""
    prior = prior if isinstance(prior, dict) and type(prior.get("count")) is int else {}
    named: dict = {}
    for row in [*(prior.get("rows") or ()), *rows]:
        if isinstance(row, dict):
            named.setdefault(str(row.get("task_id") or ""), row)
    count = max(prior.get("count", 0), len(named))
    return {"rows": list(named.values())[:GAP_ROWS], "count": count} if count > 0 else {}


def _gap_phrase(gaps: Any, lead: str) -> tuple[str, dict]:
    count = gaps.get("count") if isinstance(gaps, dict) else None
    if type(count) is not int or count <= 0:
        return "", {}
    names = [str(row["task_id"]) for row in gaps.get("rows") or () if isinstance(row, dict) and row.get("task_id")]
    more = count - len(names)
    named = "{task_ids}" + (" and {remaining} more" if more > 0 else "")
    one = count == 1
    template = (f" {lead} {{count}} saved task record{'' if one else 's'} that could not be read and "
                f"that nothing ties to this task ({named}); whether {'it belongs' if one else 'they belong'} here is unknown.")
    return template, {"count": count, "task_ids": ", ".join(names), **({"remaining": more} if more > 0 else {})}


def gap_words(gaps: Any, lead: str = "The Pause did not wait for") -> str:
    """The records an action did not wait for, named; never claimed to be another task's."""
    template, values = _gap_phrase(gaps, lead)
    return template.format(**values)


SAFETY_RECORD_UNWRITABLE = "safety_record_unwritable"  # technical pause requiring manual Resume
WAKE_RETURN_REFUSED = "The saved wake could not be verified. Use Resume to try again."
_AUTHORITY_SUBJECTS = {
    "dispatch_fence_unreadable": "which tasks are stopped for spending",
    "dispatch_fence_invalid": "a valid list of tasks stopped for spending",
    "read_failed": "its spending record", "malformed_binding": "which spending account to use",
    "start_custody_unreadable": "whether its delegated work started",
    "owner_pause_authority_unreadable": "whether you paused its work",
    "owner_launch_authority_unavailable": "whether it may start the next step",
}


def authority_subject(cause: str) -> str:
    """What the paused task could not read, in the reader's terms."""
    return _AUTHORITY_SUBJECTS.get(str(cause or "").partition(":")[0], "")


def authority_wait_text(cause: str) -> str:
    if cause == SAFETY_RECORD_UNWRITABLE:
        return "The task could not save a Safety objection. Use Resume to check again."
    subject = authority_subject(cause)
    return f"The task will continue automatically when it can read {subject}." if subject else ""


def authority_code(cause: str) -> str:
    """The reason a task ends with where its technical pause could not be saved: a Safety objection no record could
    keep is its own (``safety_record_unwritable``), never the control read whose rail carried it."""
    return SAFETY_RECORD_UNWRITABLE if cause == SAFETY_RECORD_UNWRITABLE else "control_authority_unreadable"


def authority_envelope(cause: str) -> dict:
    """A technical pause's typed cause, returning by itself as a saved check rereads it
    (``supervisor.sleep_wake.authority_readable``); a Safety objection no record could keep has no such check and
    waits for Resume, as its words say (``authority_wait_text``)."""
    automatic = {} if cause == SAFETY_RECORD_UNWRITABLE else {"auto_resume": True, "resume_policy": "authority_readable"}
    return {"cause": cause, **automatic}


# Every sentence ``authority_wait_text`` can say: a technical pause in other words may quote someone.
AUTHORITY_WAIT_TEXTS = frozenset(map(authority_wait_text, (*_AUTHORITY_SUBJECTS, SAFETY_RECORD_UNWRITABLE)))


# A Resume refused on money (``supervisor.budget_resume``). The answer's ``message`` is what every door shows
# (``work_stop.resume_outcome``), so no client keeps a copy of these sentences. A per-task cap is no next step for the
# work that used it up: the setting reaches only work that starts after it; this work's
# own conversational cap (``set_task_cost_cap``) is the next step, and raising it never
# resumes anything by itself. An independent fence of another provenance is a different limit: the
# conversational cap refuses it (``independent_cap_binds``), so its words must not claim that remedy.
RESUME_REFUSAL_WORDS = {
    "consciousness_allowance_exhausted": "the consciousness limit has nothing left for it now.",
    "consciousness_allowance_unknown": "what is left of the consciousness limit cannot be read now.",
    "consciousness_disabled": "consciousness is off.",
    "budget_still_exhausted": "the total budget has nothing left; raise it, then press Resume.",
    "tariff_reading": "the total budget has nothing left and the price of its next call is being read; press Resume again in a moment.",
    "root_accounting_unavailable": "this work's cost accounting could not be read. Try Resume again later, or end the work.",
    "root_hard_cap_exhausted": "this work's per-task cost cap is used up; raise this work's cap conversationally (set_task_cost_cap), then press Resume.",
    "independent_cap_exhausted": "this work's independent cost limit is used up; set_task_cost_cap does not raise it. Resolve that limit at its source, or end this work.",
    "work_cap_export_unverified": "this work's cap is used up, and a retained cap decision is unverified. Verify that record before trying Resume again.",
    "work_cap_reconcile_pending": "this work's cap is used up, and exported cap reconciliation is pending. Complete startup migration before amending it or trying Resume again.",
}
# The two that name the money all works share, while a monthly sum is its limit: raising it continues what it stopped by
# itself, but not a work stopped before it was set, so the words promise neither.
MONTH_REFUSAL_WORDS = {
    "budget_still_exhausted": "the monthly limit is reached; raise it in Costs first.",
    "tariff_reading": RESUME_REFUSAL_WORDS["tariff_reading"].replace("total budget has nothing left", "monthly limit is reached"),
}


def cap_exhausted_error(money: dict, axis: str | None = None) -> str:
    """The typed refusal for an exhausted cap, by what a money snapshot shows binds.

    ``root_hard_cap_exhausted`` is the work's own cap — the one ``set_task_cost_cap``
    raises, amended or not. ``independent_cap_exhausted`` names a fence of another
    provenance: that tool refuses those (``independent_cap_binds``), so their remedy must
    not claim it. ``axis`` overrides the snapshot's binding axis (a caller that knows which
    axis's tree was exhausted reads that axis's own source) unless the complete
    observation identifies a separate or unverified fence. A legacy read without
    those facts keeps the ordinary per-task refusal.
    """
    from ouroboros._usage_rows import ORDINARY_GROUP_CAP_SOURCES, WORK_CAP_SCOPE

    if isinstance(money, dict):
        if block := money.get("work_cap_block"):
            return block["error"]
        axis = axis if axis in {"root", "group"} else money.get("binding_axis")
        cap = money.get(f"{axis}_axis") if axis in {"root", "group"} else None
        group = money.get("group_axis")
        unlimited_group = isinstance(group, dict) and "limit_usd" in group and group["limit_usd"] is None
        source = str((cap or {}).get("source") or "")
        if (source == WORK_CAP_SCOPE or (axis == "root" and not source and not unlimited_group)
                or axis == "group" and source in ORDINARY_GROUP_CAP_SOURCES):
            return "root_hard_cap_exhausted"
        if axis in {"root", "group"} and isinstance(cap, dict) and cap.get("limit_usd") is not None:
            return "independent_cap_exhausted"
    return "root_hard_cap_exhausted"


def _pause_notice(notice: dict) -> tuple[str, dict]:
    """The sentence one owed notice says; an owner Pause names the author its own fence declared, and the words that
    press recorded follow its head verbatim, whoever declared it (a press without words says none)."""
    if notice.get("reason") == "delegated_start_risk":
        from ouroboros.delegate_resume import risk_notice
        return risk_notice(notice["decision"])
    if notice.get("reason") == "owner":
        by = notice.get("by") if isinstance(notice.get("by"), dict) else {}  # a notice saved before ``by``: nobody
        said = " ".join(str(by.get("text") or "").split())
        actor = {"owner": "You", "ouroboros": "Ouroboros"}.get(str(by.get("actor") or ""))
        gap, values = _gap_phrase(notice.get("membership_gaps"), "The Pause did not wait for")
        if actor and said:
            head = f"{actor} paused this task: {{words}}"
            values["words"] = said if said.endswith((".", "!", "?", "…")) else f"{said}."
        else:
            head = f"{actor} paused this task." if actor else "This task was paused."
        return phrase("pause_owner", f"{head} {_RETAINED}{gap}", **values)
    authority = notice.get("reason") == "authority"
    if authority and notice.get("wake_return_refused"):
        return phrase("pause_authority", WAKE_RETURN_REFUSED)
    if authority and (words := authority_wait_text(notice.get("cause"))):
        return phrase("pause_authority", f"{words} Its work is saved.")
    if authority:
        return phrase("pause_authority", "The task could not read a saved decision about spending or permission to work. "
                      "Its work is saved. Use Resume to check again.")
    from ouroboros.settings_setup_contract import budget_month

    # The row stays in the chat while the card moves on: a work the month's money stopped goes on by itself, one at its own
    # cap waits for Resume, and only the card knows which this is.
    if budget_month():
        return phrase("pause_budget", "The task paused at a spending limit. Its work is saved, and its card says how it goes on.")
    return phrase("pause_budget", "The task paused because of its budget limit. Its work is retained. "
                  "Use Resume on the task when available.")


def notice_text(notice: dict) -> str:
    return _pause_notice(notice)[0]


def _acknowledge(root: pathlib.Path, task_id: str, identity: str, notice: dict) -> None:
    """Drop one recorded notice from the task; the last one retires its membership."""
    from ouroboros.task_results import require_writable_task_result_schema
    from ouroboros.task_store import patch_document

    def update(current: dict):
        require_writable_task_result_schema(current)
        pending = dict(current.get("pause_notices") or {})
        if pending.get(identity) != notice:
            return None
        pending.pop(identity)
        updated = {**current, "pause_notices": pending}
        if not pending:
            updated.pop("pause_notices")
        return updated

    patch_document(root, task_id, update)


def reconcile_pause_notices(drive_root: Any, *, stop_requested=None) -> None:
    """The existing off-loop maintenance retries local publication, never Resume."""
    from ouroboros import notice_receipts, obligations
    from ouroboros.task_results import load_task_result
    from supervisor.log_addressing import address_task_event
    from supervisor import message_bus

    root = pathlib.Path(drive_root).resolve()
    if message_bus.DATA_DIR is None or pathlib.Path(message_bus.DATA_DIR).resolve() != root:
        return  # The shared message writer has not bound this installation yet.
    if not _LOCK.acquire(blocking=False):
        return
    try:
        try:
            candidates = sorted(obligations.members(root, "pause_notices"))
        except obligations.ObligationsUnavailable:
            # The lifecycle import reported this already; the rebuild job repairs
            # it. Nothing here substitutes a scan of results or chat history.
            log.debug("Pause notices wait for the obligations rebuild", exc_info=True)
            return
        for task_id in candidates:
            if stop_requested is not None and stop_requested():
                return
            try:
                result = load_task_result(root, task_id, strict=True)
                if not result or not result.get("pause_notices"):
                    continue  # the membership is the document's own flag: nothing owed, nothing to retire
                event = address_task_event({task_id: {"task": result}}, root, {"task_id": task_id})
                chat_id = message_bus.notification_chat_route(event.get("chat_id"))
                if chat_id is None:
                    continue  # No destination is not permission to default to Main.
                for identity, notice in dict(result["pause_notices"]).items():
                    if stop_requested is not None and stop_requested():
                        return
                    if not isinstance(notice, dict):
                        continue
                    row_id = f"{identity}:wake_return_refused" if notice.get("wake_return_refused") else identity
                    receipt = notice_receipts.pause_receipt_id(chat_id, row_id)
                    # Read per notice: a failed send whose row DID land (a live
                    # transport error after the append) is seen on the next pass.
                    receipts = obligations.members(root, "pause_notice_receipts")
                    if receipt not in receipts:
                        text, said = _pause_notice(notice)
                        message_bus.send_with_budget(
                            chat_id, text, task_id=task_id, role="system",
                            system_type="task_pause_notice", narration=False, require_write=True,
                            ensure_record_boundary=True,
                            progress_meta={**{k: event[k] for k in ("root_task_id", "parent_task_id") if k in event},
                                           "pause_reason": notice.get("reason"), "card_row": "timeline", "card_row_id": row_id,
                                           **said},
                        )
                    if stop_requested is not None and stop_requested():
                        return
                    # The first row may have landed just before its acknowledgement was lost.
                    if row_id != identity and (prior := notice_receipts.pause_receipt_id(chat_id, identity)) in receipts:
                        obligations.remove(root, "pause_notice_receipts", prior)
                    _acknowledge(root, task_id, identity, notice)
                    obligations.remove(root, "pause_notice_receipts", receipt)
            except Exception:
                # append-before-ack is recovered from the receipt the append
                # wrote, not by trusting a failed send.
                log.warning("Pause notice for %s remains owed to local history", task_id, exc_info=True)
    finally:
        _LOCK.release()
