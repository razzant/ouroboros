"""Settles model calls that an ended task left open and adds late costs to its totals.

Terminal maintenance reads open attempts and revisioned projection debt.

Recovery custody is separate from money. Dirty owners are acknowledged only
through the revision whose cost was projected; a later receipt retains debt.
Each pass observes what stays unresolved, per subject (open attempts, cost
projections), as one id-to-reason map; only a change of that map is published,
and only a reason new to the subject logs a representative traceback.
"""
from __future__ import annotations

import errno
import logging
import json
import os
import pathlib
import re
import threading
from collections import Counter
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from functools import cache

log = logging.getLogger(__name__)
_PROBING: set[tuple[str, str]] = set()
_PROBE_LOCK = threading.Lock()
_UNRESOLVED_LOCK = threading.Lock()
# (root, subject) -> the last observed id->reason map, the last published
# signature, the last publication failure, (attempts) the last gateway-close
# failure and (costs) the absence rest and the last clean pass's inputs;
# current entries only.
_LAST_UNRESOLVED: dict[tuple[str, str], dict] = {}
ATTEMPTS, COST_PROJECTIONS = "attempt", "cost_projection"
_NO_ANSWER = "receipt_or_terminal_custody_unavailable"
_LOOKUPS_PER_PASS = 8  # A backlog of old keys must not monopolize the engine on a maintenance tick.
VIDEO_PRICE_RECOVERY_SET = "video_price_recovery"
_ID_FIELDS = {ATTEMPTS: "attempt_ids", COST_PROJECTIONS: "task_ids"}
_CODE = re.compile(r"[a-z][a-z0-9_.:-]{0,63}")


def _candidate(row):
    """The duty's own decision over the indexed candidate rows."""
    from ouroboros._usage_rows import REVIEW_CUSTODY_KEYS
    from ouroboros.transport_custody import OPEN_ATTEMPT_STATES
    from ouroboros.usage_ledger import is_abandoned_settlement

    return (row.get("kind", "attempt") == "attempt" and not any(row.get(key) for key in REVIEW_CUSTODY_KEYS)
            and (row.get("state") in OPEN_ATTEMPT_STATES
                 or (row.get("provider") == "claudexor" and is_abandoned_settlement(row))))


def _addressed_attempts(txn, attempt_ids):
    """Seek explicitly owed attempts by PK; never search settled history for debt."""
    return txn.attempt_rows("attempt_id IN (SELECT value FROM json_each(?))", (json.dumps(sorted(attempt_ids)),))


def _pending_raw_review(row):
    from ouroboros._usage_open_sets import has_closed_fact
    from ouroboros.usage_ledger import is_abandoned_settlement

    open_receipt = row.get("state") in {"dispatched", "unresolved"} or (
        is_abandoned_settlement(row) and not has_closed_fact(row.get("recovery")))
    return (row.get("kind", "attempt") == "attempt" and row.get("provider") == "claudexor"
            and bool(row.get("review_slot_id")) and open_receipt)


def _reconcile_video(root, row):
    from ouroboros.video_order_receipts import reconcile

    return reconcile(root, row)


def _video_order(row):
    from ouroboros._usage_rows import REVIEW_CUSTODY_KEYS

    binding = row.get("provider_receipt_binding")
    return (row.get("kind", "attempt") == "attempt" and row.get("category") == "video_generation"
            and row.get("provider") != "claudexor"
            and isinstance(binding, dict) and binding.get("api_surface") == "video_generation"
            and not any(row.get(key) for key in REVIEW_CUSTODY_KEYS))


def _recovery_fact(root, row, outcome, basis, *, revision=None, due_at=None):
    from ouroboros import usage_store
    from ouroboros.utils import utc_now_iso

    fact = {"outcome": outcome, "at": utc_now_iso(), "basis": basis}
    if due_at is not None:
        fact["due_at"] = due_at.isoformat()
    with usage_store.hold(root) as txn:
        return txn.record_recovery(row["attempt_id"], fact, expected_revision=row["revision"] if revision is None else revision)


def _defer_lookup(root, row, basis):
    from ouroboros.deadline_utils import parse_deadline_ts
    from ouroboros.runtime_limits import NETWORK_WAIT_BACKOFF_MAX_SEC

    now, cap = datetime.now(timezone.utc), timedelta(hours=1)
    delay = timedelta(seconds=NETWORK_WAIT_BACKOFF_MAX_SEC)
    if isinstance(prior := row.get("recovery"), dict) and isinstance(last := prior.get("basis"), dict) and last.get("code") == basis["code"]:
        start, end = parse_deadline_ts(prior.get("at")), parse_deadline_ts(prior.get("due_at"))
        if start and end:
            delay = max(delay, min(cap, 2 * (end - start)))
    due = now + delay
    if provider_due := _retry_after(basis.get("retry_after")):
        basis["provider_due_at"] = provider_due.isoformat()
        due = max(due, provider_due)
    _recovery_fact(root, row, "unresolved", basis, due_at=due)


def _deferred(fact, generation, *, lookup=True):
    """A server delay follows the operation. A missing key or route delays only another lookup."""
    from ouroboros.deadline_utils import parse_deadline_ts

    basis = fact.get("basis")
    now = datetime.now(timezone.utc)
    if isinstance(basis, dict) and basis.get("header") != "Retry-After":
        if (until := parse_deadline_ts(basis.get("provider_due_at"))) and until > now:
            return True
        if not lookup:
            return False
        if (previous := basis.get("engine_generation")) and (current := generation()) is not None:
            return current == previous  # a new descriptor can serve a new capability
    due = parse_deadline_ts(fact.get("due_at")) if basis else None
    return due is not None and due > now


def _keep_credit_evidence(root, row, evidence):
    from ouroboros import usage_store

    if not evidence or row.get("credit_admissions"):
        return row
    with usage_store.hold(root) as txn:
        if txn.record_evidence(row["attempt_id"], evidence, expected_revision=row["revision"]):
            return txn.attempt(row["attempt_id"])


def _retry_after(value):
    """Read a provider delay or date independently of the host backoff."""
    if not value:
        return None
    try:
        return datetime.now(timezone.utc) + timedelta(seconds=max(0, float(value)))
    except (ValueError, OverflowError):
        try:
            return parsedate_to_datetime(value).astimezone(timezone.utc)
        except (ValueError, TypeError, OverflowError):
            return None


def _unresolved(events, row, basis):
    events[str(row['attempt_id'])] = str(basis)


def _reason(exc):
    """A stable failure reason: class plus errno or code, never a per-id message or path."""
    code = getattr(exc, "errno", None)
    code = errno.errorcode.get(code, code) if isinstance(code, int) else getattr(exc, "code", None)
    if code is None and _CODE.fullmatch(str(exc)):
        code = str(exc)  # A typed refusal such as owner_pause_authority_missing.
    return f"{type(exc).__name__}:{code}" if code not in (None, "") else type(exc).__name__


def _subject_state(root, subject):
    """The subject's diagnostic memory; the caller holds ``_UNRESOLVED_LOCK``."""
    return _LAST_UNRESOLVED.setdefault((str(root), subject),
                                       {"observed": {}, "published": None, "fault": None, "close": None})


def _close_gateway(root, gateway):
    """A failed close of the pass's borrowed gateway retains nothing; it is logged once per change."""
    try:
        gateway.close()
        exc = reason = None
    except Exception as error:
        exc, reason = error, _reason(error)
    with _UNRESOLVED_LOCK:
        state = _subject_state(root, ATTEMPTS)
        repeated, state["close"] = state["close"] == reason, reason
    if reason and not repeated:
        log.debug("Usage recovery gateway close failed (%s)", reason, exc_info=exc)


def _publish_unresolved(root, observations, *, subject=ATTEMPTS, faults=None, keep=(), complete=True):
    """Publish one changed summary, without an interprocess lock or polling wait.

    ``observations`` maps each id this pass found unresolved to its reason;
    an id in ``keep`` (still a candidate whose outcome this pass did not prove)
    keeps its previous reason, so a skipped or partial pass proves no recovery. The
    observed map is replaced every pass and holds only current ids. A reason
    absent from the previous map logs one representative traceback from
    ``faults``, which it empties: a kept exception holds its pass's own frame, that
    frame holds ``faults``, and every body the pass has read would wait in memory for
    a full collection. An unchanged pass logs nothing at any level. Publication is
    separate: an incomplete pass never publishes, and a failed write retries
    on the next pass with one warning per failure kind, so neither an
    unwritable log nor a stable error repeats a stack. Outstanding custody
    stays in the store; these rows are observations, never authority.
    """
    from ouroboros.utils import _write_fd_fully, assert_test_data_path, utc_now_iso
    from supervisor.message_bus import try_get_bridge

    with _UNRESOLVED_LOCK:
        state = _subject_state(root, subject)
        previous = state["observed"]
        current = {key: previous[key] for key in keep if key in previous}
        current.update(observations)
        state["observed"] = current
        known = set(previous.values())
        fresh = {}
        for key, reason in sorted(current.items()):
            if reason not in known and (faults or {}).get(key) is not None:
                fresh.setdefault(reason, (key, faults[key]))
    for reason, (example, exc) in fresh.items():
        count = sum(1 for value in current.values() if value == reason)
        log.warning("Terminal maintenance %s: %d unresolved with %s (e.g. %s)", subject, count, reason, example,
                    exc_info=exc)
    if faults:
        faults.clear()
    if not complete:
        return
    ids = tuple(sorted(current))
    by_basis = dict(sorted(Counter(current.values()).items()))
    signature = tuple(sorted(current.items()))
    path = root / "logs" / "supervisor.jsonl"
    assert_test_data_path(path)
    try:
        with _UNRESOLVED_LOCK:
            if state["published"] == signature or state["published"] is None and not ids:
                if subject == COST_PROJECTIONS and not ids:
                    # Nothing to retry once no nonempty map is owed or left published.
                    state["fault"] = None
                return
            # 50 is the hard identifier-list size limit of one log row. Compare
            # the FULL id->reason map above so changes beyond this display cap still emit.
            shown = ids[:50]
            event = {"type": "duty_unresolved", "duty": "terminal-maintenance", "subject": subject,
                     "ts": utc_now_iso(), "count": len(ids), "by_basis": by_basis,
                     _ID_FIELDS[subject]: list(shown), "reasons": {key: current[key] for key in shown}}
            path.parent.mkdir(parents=True, exist_ok=True)
            data = (json.dumps(event, ensure_ascii=False) + '\n').encode('utf-8')
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, 'O_BINARY', 0), 0o644)
            try:
                _write_fd_fully(fd, data, path)
            finally:
                os.close(fd)
            state["published"], state["fault"] = signature, None
        bridge = try_get_bridge()
        if bridge is not None:
            bridge.push_log(event)
    except Exception as exc:
        with _UNRESOLVED_LOCK:
            repeated, state["fault"] = state["fault"] == _reason(exc), _reason(exc)
        if not repeated:
            log.warning("Unresolved %s observations could not be published", subject, exc_info=True)


def imported_projection_debt(root, buckets, *, degraded=False):
    """One-time import only: seed missing/different stored task and root costs.

    The importer already holds every summary; no published store is opened.
    Unreadable, foreign and live results retain debt for the ordinary duty.
    """
    from ouroboros._usage_rows import Bucket, _with_integrity
    from ouroboros.task_results import load_task_result, validate_task_id
    owners = {key for scope, key in buckets if scope in {"task", "root"} and key}
    for owner in sorted(owners):
        try:
            validate_task_id(owner)
        except ValueError:
            continue
        try:
            current = load_task_result(root, owner, strict=True) or {}
            if not current:
                yield owner
                continue
            from supervisor.events_task_done import _authoritative_terminal_cost

            logical = str(current.get("root_task_id") or owner)
            breakdown = {"integrity_degraded": degraded,
                         "by_task": {owner: _with_integrity(buckets.get(("task", owner), Bucket()).render_breakdown(), degraded)},
                         "by_root": {logical: _with_integrity(buckets.get(("root", logical), Bucket()).render_breakdown(), degraded)}}
            fields = _authoritative_terminal_cost(owner, current, current, {}, root,
                                                  breakdown=breakdown, canonical_only=True)
            if current and all(current.get(key) == value for key, value in fields.items()):
                continue
        except Exception:
            pass  # Missing/unreadable authority keeps a named projection obligation.
        yield owner


def _contended(exc) -> bool:
    """Store contention or a mid-pass ownership change, possibly wrapped: neither is a fault or proof of absence."""
    from ouroboros.store import StoreBusy
    from supervisor.task_ownership import OwnershipChanged

    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, OwnershipChanged):
            return True
        if isinstance(exc, StoreBusy) and getattr(exc, "reason", "") == "contention":
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _present_facts(root, task_ids) -> tuple:
    """``(ids, facts)``: the valid task ids among TASK_IDS and the typed facts of those with a row, in
    one statement; ``facts`` is ``None`` when the query went unanswered, which proves nothing."""
    from ouroboros.task_results import validate_task_id
    from ouroboros.task_store import task_facts

    ids = set()
    for task_id in task_ids:
        try:
            ids.add(validate_task_id(task_id))
        except ValueError:
            pass  # System accounting scopes own no task result.
    if not ids:
        return ids, {}
    try:
        return ids, task_facts(root, where="task_id IN (SELECT value FROM json_each(?))", params=(json.dumps(sorted(ids)),))
    except Exception:
        return ids, None  # Only proven absence skips a read; the ownership read reports the rest.


def _refresh_costs(root: pathlib.Path, reads) -> None:
    from ouroboros import store, usage_store
    from ouroboros.obligations import COST_ARRIVALS, DutyRest
    from ouroboros.task_results import validate_task_id
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    from ouroboros.session_cost_correction import restate_stored_session_costs
    from supervisor.events_task_done import _refresh_terminal_task_cost
    from supervisor.queue import task_has_live_ownership

    def targets(task_id, current):
        yield task_id, current
        if current.get("superseded_by") or current.get("retry_task_id"):
            from supervisor import queue
            from supervisor.queue_transitions import _live_retry_target_locked
            from supervisor.task_ownership import prepare_retry_chain

            prepare_retry_chain(queue, task_id, reads.load)
            with queue._queue_lock:
                leaf, settled = _live_retry_target_locked(queue, task_id, results=reads)
            if leaf != task_id and settled:
                yield leaf, reads.load(leaf)

    with store.open_store(root, write=False) as txn:
        arrivals = int(txn.meta(COST_ARRIVALS) or 0)
    with usage_store.read(root) as txn:
        money_marker = txn.marker()
        with _UNRESOLVED_LOCK:
            state = _subject_state(root, COST_PROJECTIONS)
            # A repeat over exactly the inputs of a clean full pass has nothing to select or read (#5613).
            # Any changed input voids that proof; the clean pass left no absence rest, so the change reads in full.
            if state.get("clean") == [arrivals, money_marker]:
                return
            state["clean"] = None
            inputs = state.get("absence_inputs")
            resting = bool(inputs and inputs[0] == arrivals and inputs[1][0] == money_marker[0]
                           and inputs[1][1] <= money_marker[1])
            owners = dict(state.get("present_owners", ())) if resting else {}
        if not resting:
            owners.update(txn.dirty_owners())
        elif inputs[1] != money_marker:
            owners.update(txn.dirty_owners(since=inputs[1][1]))
        owners = list(owners.items())
    if resting and not owners:
        state["absence_inputs"] = [arrivals, money_marker]
        # Retry a failed diagnostic publication, not the proven-absent owners.
        if state["fault"] is not None or state["published"] is None:
            _publish_unresolved(root, {}, subject=COST_PROJECTIONS, keep=state["observed"])
        return
    ids = {}
    for owner, _revision in owners:
        try:
            ids[owner] = validate_task_id(owner)
        except ValueError:
            pass  # System accounting scopes own no task result.
    # A money-only pass selects newer dirty rows plus still-present owners. Successful
    # absence keeps debt; arrival, a changed ledger epoch or restart reselects it.
    _ids, facts = _present_facts(root, ids.values())
    settled = set() if facts is None else {tid for tid, row in facts.items() if row["status"] in SETTLED_STATUSES}
    rest = DutyRest(root, "cost_projection", {ids[owner]: {"usage_revision": revision}
                                              for owner, revision in owners if owner in ids}, partial=resting)
    acknowledged, pending, failures, faults = [], set(), {}, {}
    for owner, revision in owners:
        task_id = ids.get(owner)
        if task_id is None:
            continue
        pending.add(task_id)
        if facts is not None and task_id not in facts:
            failures[task_id] = "result_absent"
            rest.wait(task_id, "result_absent", absent=True, report={"reason": "result_absent"})
            continue
        if facts is not None and task_id not in settled or task_id in rest.resting:
            continue
        try:
            current = reads.load(task_id)
            if post_task_synthesis_is_open((current.get("root_phase_checkpoint") or {}).get("post_task_synthesis")):
                rest.wait(task_id, "post_task_synthesis_open")  # only its own phase write closes it
            if (not current or current.get("status") not in SETTLED_STATUSES
                    or post_task_synthesis_is_open((current.get("root_phase_checkpoint") or {}).get("post_task_synthesis"))
                    or task_has_live_ownership(task_id, ownership=reads)):
                continue
            projection_targets = list(targets(task_id, current))
            if all(not task_has_live_ownership(tid, ownership=reads)
                   and _refresh_terminal_task_cost(root, tid, current=row)
                   and restate_stored_session_costs(root, tid, row)
                   for tid, row in projection_targets):
                acknowledged.append((owner, revision))
                pending.discard(task_id)
        except Exception as exc:
            if _contended(exc):
                continue  # Busy is not a change: the owner keeps its last observation, read again next pass.
            failures[task_id], faults[task_id] = _reason(exc), exc
    if acknowledged:
        # One short acknowledgement transaction after all result I/O. A crash
        # before it merely repeats successful projections; newer receipts win.
        with usage_store.hold(root) as txn:
            for owner, revision in acknowledged:
                txn.ack_dirty_owner(owner, revision)
    for owner, _revision in acknowledged:
        rest.candidates.pop(owner, None)
    absent = {tid for tid, reason in failures.items() if reason == "result_absent"}
    unchanged_absence = bool(absent) and rest.readable and all(
        rest.signatures.get(tid) is None for tid in absent)
    confirmed = rest.commit(confirm=absent if unchanged_absence else ())
    with _UNRESOLVED_LOCK:
        if resting:
            # Never swallow another absent owner's arrival during this partial pass.
            state["absence_inputs"] = ([arrivals, money_marker] if not absent or
                unchanged_absence and confirmed == arrivals else None)
            state["absent_owners"].difference_update(ids.values())
            state["absent_owners"].update(absent)
        else:
            state["absence_inputs"] = [confirmed, money_marker] if unchanged_absence and confirmed is not None else None
            state["absent_owners"] = absent
        state["present_owners"] = [(owner, rev) for owner, rev in owners if owner in pending and owner not in absent]
        if (resting and all(state["observed"].get(tid) == reason for tid, reason in failures.items())
                and not any(tid in state["observed"] and tid not in failures for tid in ids.values())
                and state["fault"] is None and state["published"] is not None):
            return faults.clear()  # as ``_publish_unresolved`` does
        kept = pending | state.get("absent_owners", set()) if resting else pending
    _publish_unresolved(root, failures, subject=COST_PROJECTIONS, faults=faults, keep=kept)
    if not resting and not ids and rest.readable and not rest.marks:
        with _UNRESOLVED_LOCK:
            # Clean needs no task id, a read with no rest of this duty and no publication owed: the empty
            # map published, or none ever needed. A cleanup or publication failure proves nothing.
            if state["fault"] is None and state["published"] in (None, ()):
                state["clean"] = [arrivals, money_marker]


def reconcile_abandoned_usage(drive_root: pathlib.Path) -> None:
    """Close unowned terminal-task attempts; price and remote custody stay separate."""
    from ouroboros import obligations, store, usage_store
    from ouroboros import usage_accounting as usage
    from ouroboros.claudexor_daemon import read_owned_gateway
    from ouroboros.credit_admission_evidence import host_refused_create
    from ouroboros.claudexor_model_recovery import (
        REVIEW_RECOVERY_SET, ModelOperationGone, expired_model_call, keep_model_outcome, nothing_to_recover, owned_lookup_generation,
        recover_model_attempt as recover_review_model_attempt,
    )
    from ouroboros.gateways.claudexor import DAEMON_BUSY_CODES, ClaudexorUnavailable
    from ouroboros.execution_domain import engine_key, run_gateway
    from ouroboros.llm_claudexor import recover_model_attempt
    from ouroboros.post_task_checkpoint import post_task_synthesis_is_open
    from supervisor.task_ownership import TaskOwnershipRead
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.transport_custody import ProviderNotDispatched, release_pre_dispatch_attempt
    from ouroboros.usage_ledger import is_abandoned_settlement
    from supervisor.queue import task_has_live_ownership

    root = pathlib.Path(drive_root).resolve()
    try:
        with store.open_store(root, write=False) as txn:
            review_debts = obligations.members_in(txn, REVIEW_RECOVERY_SET)
            video_debts = obligations.members_in(txn, VIDEO_PRICE_RECOVERY_SET)
    except store.StoreError:
        log.debug("Addressed usage recovery obligations unreadable; they stay owed", exc_info=True)
        review_debts, video_debts = {}, {}
    with usage_store.read(root) as txn:  # captured in one step, decoded after the read closed
        captured = txn.recoverable_attempt_rows()
        expired = txn.expired_model_ids()
        addressed = review_debts.keys() | video_debts.keys() | expired
        captured_debts = _addressed_attempts(txn, addressed) if addressed else None
    unreadable = set()
    rows = usage_store.decode_attempts(captured, unreadable=unreadable)
    done_reviews, video_selected, done_videos = set(), set(), set()
    for row in (usage_store.decode_attempts(captured_debts, unreadable=unreadable)
                if captured_debts is not None else ()):
        attempt_id = row["attempt_id"]
        if attempt_id in expired and (expired_model_call(row) or host_refused_create(row, attempt_id)):
            rows.append(row)
        elif attempt_id in review_debts and row.get("task_id") == review_debts[attempt_id].get("task_id"):
            if _pending_raw_review(row):
                rows.append(row)
            elif row.get("state") in {"settled", "released"}:
                done_reviews.add(attempt_id)  # ordinary completion or a prior recovery discharged it
        if (isinstance(video_debt := video_debts.get(attempt_id), dict) and video_debt.get("task_id")
                and row.get("task_id") == video_debt["task_id"]
                and row.get("state") in {"settled", "released"} and _video_order(row)):
            video_selected.add(attempt_id)
            rows.append(row)  # active rows are already selected by the working index
    reads, eligible, faults = TaskOwnershipRead(root), {}, {}
    observations = dict.fromkeys(unreadable, "usage_attempt_unreadable")
    # A task proven absent or not settled yet cannot be eligible: one statement, not 3-4 reads per task per pass.
    ids, facts = _present_facts(root, {str(row.get("task_id") or "") for row in rows})
    if facts is not None:
        eligible.update({tid: False for tid in ids if (facts.get(tid) or {}).get("status") not in SETTLED_STATUSES})
    # An open attempt keeps its last reason unless this pass observes a new one or
    # proves an outcome: a recovered receipt, a release, a terminal settlement or
    # terminal remote custody. Skipped, live or lost-race outcomes prove nothing.
    unproven = {str(row["attempt_id"]) for row in rows}
    with _UNRESOLVED_LOCK:
        attempt_state = _subject_state(root, ATTEMPTS)
        observed, after = attempt_state["observed"], attempt_state.get("after_lookup")
    # A persistent miss can be due again before a large backlog has had its first turn.
    if after in unproven:
        offset = next(i for i, row in enumerate(rows, 1) if row["attempt_id"] == after)
        rows = rows[offset:] + rows[:offset]
    unproven.update(unreadable)
    lookups = 0
    probes_complete = True
    gateway, unavailable, blocked_keys = None, set(), set()  # engine_key(None) is the owned engine
    generation = cache(owned_lookup_generation)  # one descriptor read per pass, only on a missing capability

    def eligible_task(task_id):
        if not task_id:
            return False
        if task_id not in eligible:
            try:
                task = reads.load(task_id)
                checkpoint = task.get("root_phase_checkpoint") or {}
                eligible[task_id] = (
                    task.get("status") in SETTLED_STATUSES
                    and not task_has_live_ownership(task_id, ownership=reads)
                    and not post_task_synthesis_is_open(checkpoint.get("post_task_synthesis"))
                )
            except Exception:
                eligible[task_id] = False  # Unreadable ownership permits neither duty.
        return eligible[task_id]

    def abandon(row, outcome, basis):
        state = "settled" if abandoned else usage.terminalize_abandoned_attempt(
            reservation, reason="owner_task_terminal", expected_revision=row["revision"])
        if state == "settled" and outcome:
            if not _recovery_fact(root, row, outcome, basis, revision=row["revision"] + (0 if abandoned else 1)) and raw_review:
                return  # the late receipt right still needs an addressed collector
        if state in {"settled", "released"}:
            unproven.discard(attempt_id)

    def borrowed_gateway():
        nonlocal gateway
        if gateway is None:
            try:
                gateway = read_owned_gateway()
            except Exception:
                unavailable.add(None)
                blocked_keys.add(None)
                raise
        return gateway

    def probe_gateway(request=None, *, lookup=False):
        nonlocal probing, lookups, by_key
        if fact.get("outcome") in {"operation_gone", "terminal"}:
            raise ClaudexorUnavailable("recovery_terminal", "Remote custody already terminal")
        if _deferred(fact, generation, lookup=lookup):
            raise ClaudexorUnavailable("recovery_not_due", "This recovery read is not due")
        probing = engine_key(request)
        if probing in unavailable or (lookup and (probing in blocked_keys or lookups >= _LOOKUPS_PER_PASS)):
            raise ClaudexorUnavailable("recovery_skipped", "Engine reads deferred to the next pass")
        if lookup:
            lookups += 1
            by_key = True
            with _UNRESOLVED_LOCK:
                attempt_state["after_lookup"] = attempt_id
        if request is not None:  # created on a remote engine: read there and nowhere else, this probe only
            return run_gateway(request, read_owned_gateway, attach=not lookup)
        return borrowed_gateway()

    try:
        for row in rows:
            task_id = str(row.get("task_id") or "")
            raw_review = bool(row.get("review_slot_id") or row.get("review_skill"))
            video_price_debt = row["attempt_id"] in video_selected
            remote, abandoned = row.get("provider") == "claudexor", is_abandoned_settlement(row)
            # A system call has no terminal task to wait for. Its own proof authorizes only local cleanup.
            local_release = task_id.startswith("system:") and host_refused_create(row, row["attempt_id"])
            independent = expired_model_call(row) or local_release
            if not independent and eligible.get(task_id) is False:
                continue
            fact = row["recovery"] if isinstance(row.get("recovery"), dict) else {}
            if (remote and row.get("state") != "reserved" and nothing_to_recover(
                    root, row, unanswered=not raw_review and observed.get(str(row["attempt_id"])) == _NO_ANSWER,
                    unavailable=blocked_keys, lookup_deferred=lookups >= _LOOKUPS_PER_PASS or _deferred(fact, generation))):
                continue  # its reason stands (``unproven``): its owner's whole result is not read to say it again
            if not independent and (not (raw_review or video_price_debt or _candidate(row)) or not eligible_task(task_id)):
                continue
            probe_key = str(root), row["attempt_id"]
            with _PROBE_LOCK:
                if probe_key in _PROBING:
                    probes_complete = False  # A partial observation cannot declare the set empty.
                    continue
                _PROBING.add(probe_key)
            attempt_id = str(row["attempt_id"])
            reservation = usage.AttemptReservation(
                str(row["attempt_id"]), root, str(row.get("model") or ""),
                str(row.get("provider") or ""), row.get("reservation_upper_bound_usd"),
                str(row.get("processing_preference") or ""), str(row.get("submitted_processing_mode") or ""),
                row.get("processing_basis"),
                provider_reported_cost_only=bool(row.get("provider_reported_cost_only")),
                unpriced_add_on=bool(row.get("unpriced_add_on")),
                has_nontext_input=bool(row.get("has_nontext_input")), manual_tariff=row.get("manual_tariff"),
            )
            try:
                recovered = probing = None
                by_key = False
                if remote and row.get("state") != "reserved":
                    # Offline receipts still win during Retry-After; only the HTTP probe is
                    # suppressed. A recorded terminal outcome ends selection (``RECOVERABLE``).
                    # One probe policy (Retry-After, terminal facts) for the owned engine and a recorded remote one.
                    reader = recover_review_model_attempt if raw_review else recover_model_attempt
                    recovered = reader(root, row, gateway_factory=probe_gateway,
                                       lookup_factory=lambda request=None: probe_gateway(request, lookup=True),
                                       **({"credit_only": True} if raw_review else {}))
                    if recovered is None or (local_release and recovered[0] != "released"):
                        _unresolved(observations, row, _NO_ANSWER)
                        continue
                if not independent and task_has_live_ownership(task_id, ownership=reads):
                    continue
                if video_price_debt:
                    current = (row if row.get("cost_final") is True or row["state"] == "released"
                               else _reconcile_video(root, row))
                    if (current.get("cost_final") is True or current.get("state") == "released"
                            or current.get("revision") == row["revision"]):
                        # The ended owner had no applicable retained bill, or the bill is now final.
                        if not task_has_live_ownership(task_id, ownership=reads):
                            done_videos.add(attempt_id)
                            unproven.discard(attempt_id)
                    continue
                if (row.get("category") == "video_generation" and row.get("state") in {"dispatched", "unresolved"}
                        and _video_order(row)):
                    if row.get("cost_final") is True:
                        continue
                    current = _reconcile_video(root, row)
                    if current.get("state") in {"settled", "released"}:
                        unproven.discard(attempt_id)
                        continue
                    if current.get("revision") != row.get("revision"):
                        continue  # retry from the current row, not the stale observation
                    if task_has_live_ownership(task_id, ownership=reads):
                        continue
                disposition, reported, cost, final = recovered or ("abandoned", {}, None, False)
                if disposition == "lookup_deferred":
                    _defer_lookup(root, row, reported)
                    _unresolved(observations, row, reported["code"])
                    continue
                if disposition == "not_applicable":
                    unproven.discard(attempt_id)
                    continue
                if disposition in {"released", "abandoned", "pending"}:
                    # Persist a selection even while the operation is running. No price or outcome changed.
                    if (row := _keep_credit_evidence(root, row, reported)) is None:
                        continue
                if disposition == "pending":
                    _unresolved(observations, row, _NO_ANSWER)
                    continue
                if disposition == "settled":
                    try:
                        stored = usage.settle_attempt(reservation, reported, cost_usd=cost, cost_final=final,
                                                      expected_revision=row["revision"])
                    except BaseException:
                        keep_model_outcome(root, reported)
                        raise
                    if not raw_review or not _pending_raw_review(stored):
                        unproven.discard(attempt_id)
                elif disposition == "released":
                    if release_pre_dispatch_attempt(reservation, ProviderNotDispatched("recovered model operation never started"),
                                                    expected_revision=row["revision"]) != "released":
                        continue
                    unproven.discard(attempt_id)
                elif disposition == "abandoned":
                    abandon(row, "terminal" if remote and recovered else None, "recover_model_attempt:abandoned")
            except ClaudexorUnavailable as exc:
                if exc.code == "recovery_skipped":
                    continue  # keep the previous observation and still collect local receipts
                if exc.code == "recovery_terminal":
                    unproven.discard(attempt_id)  # Terminal remote custody is already a durable fact.
                    continue
                if exc.code == "recovery_not_due":
                    basis = fact.get("basis") or {}
                    _unresolved(observations, row, (basis.get("code") if isinstance(basis, dict) else str(basis))
                                or "provider_retry_after")
                    continue
                if isinstance(exc, ModelOperationGone):
                    if not independent and task_has_live_ownership(task_id, ownership=reads):
                        continue
                    if (row := _keep_credit_evidence(root, row, exc.credit_evidence)) is None:
                        continue  # do not close a revision that did not retain the selection
                    abandon(row, "operation_gone", {"operation_get_status": exc.status_code, "code": exc.code})
                    continue
                if (exc.observation_timeout or exc.code in DAEMON_BUSY_CODES or exc.status_code == 503
                        or exc.code in {"remote_engine_offline", "remote_ssh_timeout", "remote_ssh_failed",
                                        "remote_engine_busy", "remote_engine_not_running", "model_lookup_catalog_unread"}):
                    blocked_keys.add(probing)
                    if not (by_key and exc.code == "remote_engine_offline"):  # only a known id may reopen this tunnel
                        unavailable.add(probing)
                if due := _retry_after(exc.retry_after):
                    _recovery_fact(root, row, "unresolved", {"header": "Retry-After", "value": exc.retry_after,
                                                           "code": exc.code}, due_at=due)
                elif (by_key and exc.code != "remote_engine_offline" and probing in blocked_keys
                      and not getattr(exc, "operation_id", None)):
                    _defer_lookup(root, row, {"code": exc.code})
                _unresolved(observations, row, exc.code)
            except Exception as exc:
                _unresolved(observations, row, f"recovery_failed:{_reason(exc)}")
                faults[attempt_id] = exc
            finally:
                with _PROBE_LOCK:
                    _PROBING.discard(probe_key)
                if raw_review and attempt_id not in unproven:
                    done_reviews.add(attempt_id)
    finally:
        if gateway is not None:
            _close_gateway(root, gateway)
        _publish_unresolved(root, observations, faults=faults, keep=unproven, complete=probes_complete)
    if done_reviews or done_videos:
        with store.open_store(root, write=True) as txn:
            for attempt_id in done_reviews:
                txn.delete_row(REVIEW_RECOVERY_SET, attempt_id)
            for attempt_id in done_videos:
                txn.delete_row(VIDEO_PRICE_RECOVERY_SET, attempt_id)
    _refresh_costs(root, reads)
