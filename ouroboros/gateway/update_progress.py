"""Keeps how far the last update came: managed_update_attempt in state/state.json.

The retained observation of the existing managed-update executor.

Presentation state, never update or recovery authority: nothing here decides,
retries, schedules or recovers an update. Only the synchronous executor that
acquired the update lock advances its own operation; cancelling the HTTP await
does not finish work still running in ``asyncio.to_thread``. The LAST admitted
attempt outlives the process as one ``state.json`` value (``STATE_KEY``), bound
to its initiating generation and, before any transaction is written, to that
transaction's existing ``attempt_id``. A later generation concludes it only
from a boot branch's explicit meaning (``observed``) for the transaction that
branch processed, while serving the commit that meaning implies; a branch's
known ``failed`` recovery names no checkout, so it needs no served commit and a
later restored generation may still conclude it. Missing, unbound or unreadable
evidence is a named ``unknown``, never success. A request refused before
admission stays its own HTTP answer.
"""

from __future__ import annotations

import copy
import functools
import json
import logging
import os
import threading
import uuid

from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)
_lock = threading.Lock()
_current: dict = {}
_boot_owner: threading.Event | None = None  # the serving lifespan's one-shot stop, never cleared on reentry
_boot_settled = threading.Event()
_boot_deferred: list = []  # [halted, (kind, identity) or None] while this boot defers Update
STATE_KEY = "managed_update_attempt"
# Each is advanced immediately before worker/service teardown, and ``applying``
# immediately before each lane's first repository step (pinned by source tests).
_TEARDOWN_STAGES = frozenset({"stopping_workers", "stopping_services"})
_MUTATION_STAGE = "applying"
_BOOT_OUTCOMES = frozenset({"applied", "not_applied", "rolled_back", "failed"})
# A later boot's conclusion replaces an earlier boot's, its failure detail included.
_BOOT_DETAIL = {"error": "", "reason": "", "stash_note": "", "blockers": []}
_FIELDS = ("operation_id", "generation", "stage", "started_at", "stage_started_at", "active", "result",
           "error", "restart_required", "outcome", "outcome_at", "concluded_by", "reason", "blockers", "active_writers",
           "work_stop", "base_sha", "target_sha", "tx_attempt_id", "keep_branch", "stash_note", "generation_facts")


def _generation() -> str:
    from ouroboros.process_custody import current_custody_session_id

    return current_custody_session_id() or f"pid:{os.getpid()}"


def _shape(record: dict) -> dict:
    """The stored and public fields, whole: one record already bounds the history."""
    return {key: record[key] for key in _FIELDS if key in record}


def _store(mutate) -> bool:
    """Serialized cross-process read/check/write under the state lock; ``mutate(stored)`` returns
    the replacement or ``None`` to keep it. True means an accepted replacement was saved."""
    from supervisor.state import update_state

    accepted = False

    def apply(state: dict) -> None:
        nonlocal accepted
        value = state.get(STATE_KEY)
        replacement = mutate(dict(value) if isinstance(value, dict) else {})
        if replacement is not None:
            state[STATE_KEY] = replacement
            accepted = True

    update_state(apply)
    return accepted


def _persist(record: dict, *, replace: bool = False) -> None:
    """Recover a failed first save only over its unchanged admission predecessor."""
    baseline = record.get("_retention_base")  # None is unknown; {} is known absence.

    def mutate(stored: dict):
        nonlocal baseline
        if replace:
            # Only begin replaces the record, under admission's update lock. Capture the
            # predecessor even if persistence then fails, including after the primary write.
            baseline = copy.deepcopy(stored)
        same = stored.get("operation_id") == record.get("operation_id") and stored.get("concluded_by") != "boot"
        unchanged = baseline is not None and stored == baseline
        return _shape(record) if replace or same or unchanged else None

    try:
        failed = not _store(mutate)
    except Exception:
        failed = True
        log.warning("Could not retain the update attempt", exc_info=True)
    with _lock:
        if _current.get("operation_id") == record.get("operation_id"):
            _current["retention_unconfirmed"] = failed
            if not failed:
                _current.pop("_retention_base", None)
            elif baseline is not None:
                _current["_retention_base"] = baseline


def _read_saved() -> tuple[str, dict]:
    """``(status, record)`` through the typed state read: absent, valid, corrupt or unreadable."""
    from supervisor.state import read_state

    observed = read_state()
    if observed.quality == "uninitialized":
        return "absent", {}
    if observed.quality not in ("current", "recovered"):
        return "unreadable", {}
    value = observed.values.get(STATE_KEY)
    if value is None:
        return "absent", {}
    if isinstance(value, dict) and value.get("operation_id"):
        return "valid", dict(value)
    return "corrupt", {}


def _unknown(reason: str) -> dict:
    """A record that exists or may exist but cannot be read: named, never absent."""
    return {"operation_id": reason, "active": False, "outcome": "unknown", "reason": reason,
            "current_generation": False}


def _bound(record: dict, tx: dict | None) -> bool:
    """Whether the transaction this attempt was bound to is still active."""
    attempt = str(record.get("tx_attempt_id") or "")
    if not attempt:
        return False
    if tx is None:
        try:
            from supervisor.update_merge import active_update_tx

            tx = active_update_tx()
        except Exception:
            return True  # unreadable custody keeps the attempt waiting, never concluded
    return str((tx or {}).get("attempt_id") or "") == attempt


def _public(record: dict, tx: dict | None) -> dict:
    view = _shape(record)
    if record.get("retention_unconfirmed"):
        view["retention_unconfirmed"] = True  # live fact; an unsuccessful write cannot preserve it
    if not view.get("operation_id"):
        return {}
    here = view.get("generation") == _generation()
    view["current_generation"] = here
    if not here:
        view["active"] = False  # an older server's executor is gone, whatever it last wrote
    if view.get("concluded_by") != "executor":
        view.pop("work_stop", None)  # only the executor's own conclusion carries its teardown fact
    if view.get("outcome") or view.get("active"):
        return view
    # Something can still conclude it: this server's restart, the boot finalizer, or the bound transaction.
    with _lock:
        boot_pending = not _boot_settled.is_set() and not (_boot_owner is not None and _boot_owner.is_set())
    waiting = (view.get("result") in ("restart_requested", "restart_required") if here
               else boot_pending) or _bound(view, tx)
    if not waiting:
        view.update(outcome="unknown", reason=view.get("reason") or "no_completion_record")
    return view


def snapshot(tx: dict | None = None) -> dict:
    """This server's live attempt, else the retained one; ``tx`` is the caller's active-transaction read."""
    with _lock:
        live = {key: value for key, value in _current.items() if key != "owner_thread"}
    try:
        status, saved = ("valid", live) if live else _read_saved()
    except Exception:
        log.debug("Could not read the retained update attempt", exc_info=True)
        status, saved = "unreadable", {}
    if status in ("unreadable", "corrupt"):
        return _unknown("state_unreadable" if status == "unreadable" else "record_unreadable")
    try:
        return _public(saved, tx)
    except Exception:
        log.debug("Could not project the update attempt", exc_info=True)
        return _unknown("record_unreadable")


def _notify() -> None:
    # A progress notice is NOT update_status_ready: that event proves the boot
    # finalizer returned, and the UI uses it to settle a reconnect episode.
    from ouroboros.gateway.ws import broadcast_ws_sync

    broadcast_ws_sync({"type": "update_progress_changed"})


def notify_changed() -> None:
    """Ask every client to read the status again; observes nothing itself."""
    try:
        _notify()
    except Exception:
        log.debug("Could not publish update status invalidation", exc_info=True)


def defer_boot(halted, *, queue_tx: tuple[str, str] | None = None,
               assisted_wait: tuple[str, tuple[str, str, str]] | None = None,
               body_stop: threading.Event | None = None) -> bool:
    """This generation's boot left Update alone (store unpublished, boot unready). An in-process fact, never a
    conclusion of the attempt, its transaction or an adoption: a passive status read reports it (``boot_deferred``)
    while this generation serves, so a client that missed the cue still learns the boot is over. ``halted`` says
    this generation is stopping; then, as after its next admitted attempt, it reports nothing. ``queue_tx`` binds a
    wait for the saved queue to the update's own (attempt id, landed commit); ``assisted_wait`` binds the detached
    finalizer's wait to its exact resolver transaction. Neither describes another active transaction. Only
    an outstanding finalizer takes one: once ``observe_boot`` settled it, a supervisor revived later (a settings save)
    would hide the restart its failed boot left behind a wait no one retires (#5136)."""
    wait = ("saved_queue", queue_tx) if queue_tx is not None else assisted_wait
    with _lock:
        if body_stop is not _boot_owner or _boot_settled.is_set() or (
            body_stop is not None and body_stop.is_set()
        ):
            return False
        if _boot_deferred == [halted, wait]:
            return True  # polling the same fact is not a second status change
        _boot_deferred[:] = [halted, wait]
    notify_changed()
    return True


def clear_assisted_wait(body_stop: threading.Event) -> None:
    """The detached finalizer is leaving its wait, not necessarily finishing recovery."""
    with _lock:
        if (body_stop is not _boot_owner or body_stop.is_set() or not _boot_deferred
                or _boot_deferred[1] is None or _boot_deferred[1][0] == "saved_queue"):
            return
        _boot_deferred.clear()
    notify_changed()


def finalizer_started(body_stop: threading.Event | None = None) -> None:
    """Register the serving lifespan before its detached finalizer or supervisor can publish (#5136)."""
    global _boot_owner
    with _lock:
        _boot_owner = body_stop
        _boot_deferred.clear()
        _boot_settled.clear()


def finalizer_finished(body_stop: threading.Event | None, *, unobserved=None) -> None:
    """Retire only this lifespan's finalizer. If it never decided, a serving lifespan reports that Update was left
    alone (not a saved-queue wait and not a verdict). A later Settings revival cannot re-register a wait."""
    with _lock:
        if body_stop is not _boot_owner or _boot_settled.is_set() or (
            body_stop is not None and body_stop.is_set()
        ):
            return
        _boot_deferred[:] = [unobserved, None] if unobserved is not None else []
        _boot_settled.set()
    notify_changed()


def finalizer_retired(body_stop: threading.Event) -> None:
    """Drop the stopped lifespan's observations with no notice and no wait for its finalizer thread."""
    global _boot_owner
    with _lock:
        if body_stop is _boot_owner:
            _boot_owner = None
            _boot_deferred.clear()
            _boot_settled.set()


def boot_deferred() -> bool:
    return bool(boot_status(None, {}))


def boot_status(tx: dict | None, progress: dict) -> dict:
    """One read of the deferral, projected over this status read's own transaction and attempt."""
    with _lock:
        halted, wait = _boot_deferred or (None, None)
    try:
        if halted is None or halted():
            return {}
    except Exception:
        return {}
    if wait is None or (tx is None and not progress):  # ordinary deferral, or a caller asking about the latch alone
        return {"boot_deferred": True}
    if not tx or progress.get("current_generation") is True:
        return {}
    kind, identity = wait
    if kind == "saved_queue":
        matches = tx.get("phase") == "pending_boot_smoke" and identity == (tx.get("attempt_id"), tx.get("merge_commit"))
    else:
        from ouroboros.contracts.schema_versions import read_schema_version
        from supervisor.update_merge import UPDATE_TX_SCHEMA_VERSION, _ASSISTED_PHASES
        from supervisor.update_recovery import assisted_hold_identity

        matches = (tx.get("phase") in _ASSISTED_PHASES and read_schema_version(tx) <= UPDATE_TX_SCHEMA_VERSION
                   and identity == assisted_hold_identity(tx))
    return {"boot_deferred": True, "boot_waiting": kind} if matches else {}


def begin(*, base_sha: str = "", target_sha: str = "") -> None:
    """Called only after the executor acquired the existing update lock: the next admitted attempt."""
    global _current
    with _lock:
        _boot_deferred.clear()
    try:
        now = utc_now_iso()
        record = {
            "operation_id": uuid.uuid4().hex, "generation": _generation(),
            "stage": "preparing", "started_at": now, "stage_started_at": now,
            "active": True, "result": "", "error": "", "restart_required": False,
            "outcome": "", "work_stop": "none", "base_sha": str(base_sha or ""), "target_sha": str(target_sha or ""),
        }
        from ouroboros.update_generation_facts import sample
        record["generation_facts"] = {"before": sample(), "after": None}
        # A failure before the state mutator runs otherwise leaves no comparison
        # baseline. This read is only a candidate: later recovery compares it under
        # the state lock, including all conclusion fields, before replacing anything.
        try:
            status, saved = _read_saved()
            if status in ("absent", "valid"):
                record["_retention_base"] = copy.deepcopy(saved)
        except Exception:
            log.debug("Could not read the update retention baseline", exc_info=True)
        with _lock:
            _current = {**record, "owner_thread": threading.get_ident()}
        _persist(record, replace=True)
        _notify()
    except Exception:
        log.debug("Could not publish update progress", exc_info=True)


def advance(stage: str) -> None:
    try:
        with _lock:
            if (not _current.get("active")
                    or _current.get("owner_thread") != threading.get_ident()
                    or _current.get("stage") == stage):
                return
            _current.update(stage=stage, stage_started_at=utc_now_iso())
            if stage in _TEARDOWN_STAGES:
                _current["work_stop"] = "invoked"
            if stage == _MUTATION_STAGE:
                _current["mutating"] = True  # in memory only: read by this executor's own _finish
        _notify()
    except Exception:
        log.debug("Could not publish update stage", exc_info=True)


def link(tx: dict, *, keep_branch: str = "") -> None:
    """Bind this executor's attempt to its transaction BEFORE that transaction is written."""
    _note(tx_attempt_id=str(tx.get("attempt_id") or ""), **({"keep_branch": str(keep_branch)} if keep_branch else {}))


def writer_refusal(blockers, writers, *, held, returned, restart_required, stash_note, running) -> str:
    """The primary advice for this attempt; raw blocker details remain separate."""
    files = "" if stash_note else " The repository was not changed."
    if blockers and blockers[0].startswith("custody_ledger: prior writers unknown"):
        return "No work was stopped. Restart Windows, then reopen Ouroboros to rule out earlier writers."
    handoff = all(item.startswith("conversation_handoff:") for item in blockers)
    if returned is None and blockers and (handoff or all(item.startswith("active:") for item in blockers)):
        # Only the lane row's own folder fact: a placement retry alone can have other causes.
        folder = handoff and any(running.get(item.partition(":")[2], {}).get("_placement_folder_wait") for item in blockers)
        turns = {row["kind"] for row in writers.values() if row.get("executor") != "inline_call"}
        advice = ("New work is held. Restart Ouroboros to continue." if held
                  else "A conversation is waiting for its Project folder. Restore the folder or choose a usable one, then try again." if folder
                  else "A conversation was waiting to start. Please try again shortly." if handoff
                  else "Answer any open question, then try again when the work finishes." if turns
                  else "Try again when it finishes.")
        if not held and "direct_chat" in turns:
            advice = "If you paused the chat, resume it. " + advice
        error = f"No work was stopped by this request.{files} {advice}"
    elif restart_required:
        left = ("Work is held: it could not be proven stopped or brought back." if held
                else "Work was interrupted and the workers did not start again.")
        error = f"Nothing was applied.{files} {left} Restart Ouroboros to continue. The blockers name what did not settle."
    elif returned:
        error = (f"Nothing was applied.{files} Work goes on: saved tasks are back in the queue or wait for Resume. A "
                 "task with nothing saved may have been interrupted, and services that were stopped stay stopped. The blockers "
                 "name what may still be running.")
    else:
        error = ("Nothing was applied: background maintenance, a handoff or a service's record had not settled. This attempt stopped "
                 f"no work.{files} Try again later.")
    summary = " " + writer_summary(writers) if writers else ""
    return error + summary


def writer_summary(writers: dict) -> str:
    """Also identify the turns for readers of the plain refusal, including vcs_rollback. A turn registers the chat
    it came from. Its card may since have moved to another room, so the text says source."""
    labels = []
    for task_id, row in writers.items():
        kind = {"presence": "Presence", "direct_chat": "Chat"}.get(row["kind"], "Work")
        if row.get("executor") == "inline_call":
            kind = "Live call"
        room = f" from source room {row['chat_id']}" if "chat_id" in row else ""
        executor = f", {row['executor']}" if "executor" in row else ""
        labels.append(f"{kind}{room} ({task_id}{executor})")
    return "Active at timeout: " + ", ".join(labels) + "."


def refuse(reason: str, blockers: list[str]) -> None:
    """Save why this executor's attempt did not land BEFORE its stopped work goes back: that work may be the mind that
    asked, reading its next context before ``_finish`` completes this same record."""
    _note(outcome="not_applied", reason=reason, blockers=list(blockers))


def _note(**facts) -> None:
    """Retain facts of this executor's own running attempt before its conclusion."""
    try:
        with _lock:
            if not _current.get("active") or _current.get("owner_thread") != threading.get_ident():
                return
            _current.update(facts)
            record = {key: value for key, value in _current.items() if key != "owner_thread"}
        _persist(record)
    except Exception:
        log.debug("Could not retain a fact of the update attempt", exc_info=True)


def _executor_outcome(body: dict, code: int, error: Exception | None, mutating: bool) -> str:
    """What this executor proved; "" while a restart or the transaction owner must conclude.

    An attempt that never announced ``applying`` reached no repository step of the update,
    whatever its status code."""
    if error is None and code < 400:
        return ""
    if not mutating:
        return "not_applied"
    if code == 409 and body.get("outcome") == "not_applied":
        return "not_applied"  # the physical first step refused; recovery verified no tree effect
    if code == 409 and body.get("rolled_back") is True:
        return "rolled_back"  # rollback_managed_update verified the restored checkout
    if code == 409 and body.get("abandoned") is True:
        return "not_applied"  # Git refused the first tree step; HEAD verified at its base
    return "failed"


def _finish(response, error: Exception | None) -> None:
    try:
        body = json.loads(response.body) if response is not None else {}
        code = getattr(response, "status_code", 500)
        failure = str(body.get("error") or error or "")
        result = ("failed" if error or code >= 400
                  else "restart_requested" if body.get("restarting")
                  else str(body.get("status") or "completed"))
        with _lock:
            if not _current.get("active") or _current.get("owner_thread") != threading.get_ident():
                return
            outcome = _executor_outcome(body, code, error, bool(_current.get("mutating")))
            _current.update(
                active=False, result=result, error=failure, outcome=outcome,
                restart_required=bool(body.get("restart_required") or result == "restart_required"),
                reason=str(body.get("reason") or ""), blockers=[str(item) for item in body.get("blockers") or []],
                **({"active_writers": body["active_writers"]} if body.get("active_writers") else {}),
                stash_note=str(body.get("stash_note") or ""),
                **({"keep_branch": str(body["keep_branch"])} if body.get("keep_branch") else {}),
                **({"outcome_at": utc_now_iso(), "concluded_by": "executor"} if outcome else {}),
            )
            record = {key: value for key, value in _current.items() if key != "owner_thread"}
        _persist(record)
        _notify()
    except Exception:
        log.debug("Could not finish update progress", exc_info=True)


def _conclude(seen: dict, result: dict, bootstrap_ok: bool, *, halted) -> None:
    global _current
    from ouroboros.server_process import server_source_baseline

    outcome, reason, note, failure = str(seen["outcome"]), "", str(result.get("stash_note") or ""), {}
    if outcome == "failed":
        # The branch's own report, whatever the checkout now holds: cause, recovery detail, unproven stops.
        reason, error = str(seen["reason"]), str(result.get("msg") or "")
        failure = {"error": error, "blockers": [str(item) for item in result.get("blockers") or []]}
        note = "" if note == error else note
    elif outcome == "applied" and not bootstrap_ok:
        outcome, reason = "unknown", "startup_unconfirmed"
    elif not (seen.get("commit") and server_source_baseline() == seen["commit"]):
        outcome, reason = "unknown", "running_source_mismatch"
    change = {"active": False, "outcome": outcome, "outcome_at": utc_now_iso(), "concluded_by": "boot",
              "restart_required": False, **({"reason": reason} if reason else {}), **failure,
              **({"stash_note": note} if note or outcome == "failed" else {})}
    from ouroboros.update_generation_facts import sample
    after = sample() if outcome == "applied" else None

    concluded: dict = {}

    def mutate(stored: dict):
        if halted() or stored.get("tx_attempt_id") != seen["attempt_id"] or stored.get("generation") == _generation():
            return None  # another attempt, or this very server: no restart happened in between
        prior = dict(_BOOT_DETAIL) if stored.get("concluded_by") else {}
        current = {**prior, **change}
        # `result` remains the executor's result across boots. Its original error
        # is not a boot diagnostic to replace or erase after a later recovery.
        original_error = str(stored.get("error") or "") if stored.get("result") == "failed" else ""
        if original_error:
            current["error"] = original_error
            if outcome == "failed":
                current["stash_note"] = "\n".join(dict.fromkeys(
                    text for text in (str(result.get("msg") or ""), note) if text and text != original_error))
        concluded.update(_shape({**stored, **current, "generation_facts": {
            **(stored.get("generation_facts") or {"before": None}), "after": after}}))
        return dict(concluded)

    try:
        _store(mutate)
        return
    except Exception:
        log.warning("Could not retain the boot update conclusion", exc_info=True)
    if not concluded:
        # The write path failed before reading the record: the same guards over the typed read.
        status, stored = _read_saved()
        if status == "valid":
            mutate(stored)
    with _lock:
        # Kept live, as an unsaved executor attempt is; never over a newer attempt this server began.
        if not halted() and concluded and _current.get("operation_id") in (None, concluded["operation_id"]):
            _current = {**concluded, "retention_unconfirmed": True}


def observe_boot(finalize, *, ready: bool, bootstrap_ok: bool, body_stop: threading.Event | None = None,
                 halted=lambda: False) -> dict:
    """Run the existing boot finalizer unchanged, then conclude the attempt bound to the transaction
    the returning branch processed, from the meaning it named. Grants the finalizer nothing."""
    returned = False
    try:
        if halted():
            return {}
        result = finalize(supervisor_ready=ready)
        returned = True
        try:
            seen = (result or {}).get("observed")
            if (not halted() and isinstance(seen, dict) and seen.get("attempt_id") and seen.get("outcome") in _BOOT_OUTCOMES
                    and (seen["outcome"] != "failed" or seen.get("reason"))):
                _conclude(seen, result, bootstrap_ok, halted=halted)
        except Exception:
            log.debug("Could not observe the boot update outcome", exc_info=True)
        return result
    finally:
        finalizer_finished(body_stop, unobserved=None if returned else halted)


def observe_result(execute):
    """Observe the actual executor's return, including a disconnected client."""
    @functools.wraps(execute)
    def observed(*args, **kwargs):
        response, error = None, None
        try:
            response = execute(*args, **kwargs)
            return response
        except Exception as exc:
            error = exc
            raise
        finally:
            _finish(response, error)

    return observed
