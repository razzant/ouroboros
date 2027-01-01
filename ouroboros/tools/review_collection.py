"""Collect an existing paid review by identity, before consulting mutable inputs. An author continuation's
reference names the subject that review covered the same way: its paths stay the default scope (#2680)."""
from __future__ import annotations

import copy
import json
import os
import pathlib
from functools import partial

SHOWN_OUTCOMES = "shown_outcomes"  # the delivery a commit reference answers (``require_shown``), never its identity


def reference_for(record, attempt=None):
    reference = {"record_id": record["record_id"], "task_id": record["task_id"],
                 "surface": "commit" if attempt and attempt.tool_name == "commit_reviewed" else (record["surface"] if record["surface"] in {"result", "skill"} else "change")}
    if attempt is not None:
        reference.update({key: getattr(attempt, key) for key in
                          ("repo_key", "tool_name", "attempt", "pre_review_fingerprint")})
        reference["review_record_id"] = record["record_id"]
    return reference


def resolve_reference(ctx, reference, *, commit=False):
    """Identity lookup only: no dispatch or landing. A change, result or skill record whose row is gone resolves with none."""
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_state import _attempt_review_roster_rows, make_repo_key

    if not isinstance(reference, dict):
        raise ValueError("review_reference must be the object returned by the original review")
    record_id = str(reference.get("record_id") or reference.get("review_record_id") or "")
    record = load_record(ledger_root(ctx), record_id) if record_id else None
    if not record or not continued_review_author(ctx, record.get("task_id")):
        raise ValueError("review_reference does not name this author's review record")
    if commit and reference.get("repo_key", make_repo_key(pathlib.Path(ctx.repo_dir))) != make_repo_key(pathlib.Path(ctx.repo_dir)):
        raise ValueError("the reference belongs to another repository")
    root, attempt = (locate_commit_source(ctx, {**reference, "task_id": record["task_id"]}, record_id=record_id) if commit
                     else record_attempt(ctx, record))
    # A wave reserves its roster before any seat sends and is paid only at its first send (#2410): the
    # reserved operations are the custody this reference collects, whether or not one was sent yet.
    reserved = attempt is not None and any(row.get("operation_id") for row in _attempt_review_roster_rows(attempt))
    if not (attempt is not None and (attempt.paid or reserved)) or (
            not commit and attempt.raw_stripped and record.get("state") != "settled"):
        if commit or record.get("surface") == "commit_gate":
            if record.get("state") == "settled" and (record.get("verdict") or {}).get("aggregate") == "NOT_DISPATCHED":
                refusal = record.get("dispatch_refusal") if isinstance(record.get("dispatch_refusal"), dict) else {}
                raise ValueError("this review was never dispatched (NOT_DISPATCHED"
                                 + (f", {refusal['kind']}" if refusal.get("kind") else "")
                                 + "): no reviewer was sent or paid, so there is no answer to collect")
            raise ValueError(commit_source_missing(ctx, record["task_id"]) if commit else
                             "the original paid attempt or its recorded roster is unavailable")
        attempt = None  # a reservation is no send: the record alone answers (``record_read``)
    if (attempt.tool_name == "commit_reviewed" if attempt is not None else record.get("surface") == "commit_gate") != commit:
        raise ValueError("collect this reference with its original review tool")
    expected = reference_for(record, attempt)
    if attempt is None:  # a key its record contradicts is refused; one no saved fact proves is named by ``record_read``
        unproven_keys(record, reference)
    elif any(key not in expected or expected[key] != value for key, value in reference.items() if key != SHOWN_OUTCOMES):
        raise ValueError("review_reference identity differs from the recorded paid attempt")
    return root, attempt, record


def record_attempt(ctx, record):
    """``(root, row)``: the attempt row a change, result or skill ``record`` names, from canonical custody, read first,
    else a recorded Continue predecessor's own retained drive (a row written there before custody moved), listed only
    then: a busy retained drive never hides the canonical row (#3418). Read strictly: an unreadable state is
    refused by name, never read as a row that is gone; a commit's retained-first order is ``locate_commit_source``'s."""
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_state import _load_state_unlocked
    from ouroboros.store import StoreError
    from ouroboros.tools.review_change_custody import review_state_root

    task, own = record["task_id"], record["task_id"] == str(ctx.task_id)
    canonical, where = (review_state_root(ctx) if own else ledger_root(ctx)), "its canonical custody"

    def held(root):
        return next((row for row in reversed(_load_state_unlocked(pathlib.Path(root), strict_attempt_authority=True).attempts)
                     if row.review_record_id == record["record_id"] and row.task_id == task), None)
    try:  # an own task's busy lock stays its own refusal
        if (row := held(canonical)) is not None or own:
            return canonical, row
        where = f"a retained drive of {task}"
        kept = str(pathlib.Path(canonical).resolve(strict=False))
        return next(((root, row) for root in commit_attempt_roots(ctx, task)
                     if str(pathlib.Path(root).resolve(strict=False)) != kept and (row := held(root)) is not None),
                    (canonical, None))
    except (OSError, ValueError, StoreError) as exc:  # a busy retained drive's listing too (``StoreBusy``)
        if record.get("surface") == "skill":  # a skill's own read, always $0 (``_skill_read_instruction``)
            retry = "the same reference reads it again at $0."
        else:  # a bare reissue may first send a start it carries; only its own read=true is $0 (#3418)
            from ouroboros.review_pause import reference_terms
            retry = reference_terms("review_change(review_reference=the original reference)")
        raise ValueError(f"this review's attempt state is unreadable on {where} ({exc}); this call read and sent "
                         f"nothing; {retry}") from exc


def unproven_keys(record, reference):
    """The keys of ``reference`` its record cannot prove once the attempt row is gone: its attempt number, and a repository
    key or fingerprint an older record keeps no fact for. The record's binding proves the reviewed material and its retry
    key the repository key; a key the record contradicts is refused."""
    prints, subject = record.get("fingerprints") or {}, record.get("subject") or {}
    retry, unproven = str(prints.get("retry_key") or ""), []
    held = {**reference_for(record), "review_record_id": record["record_id"], "pre_review_fingerprint": prints.get("binding"),
            "tool_name": {"result": "review_result", "skill": "review_skill"}.get(record.get("surface"), "review_change")}
    for key, value in reference.items():
        if key == "repo_key" and retry:  # the round's retry key names the reviewed root's repository key
            known = retry.startswith(f"review:{value}:{subject.get('kind')}:{subject.get('diff_sha')}:")
        elif held.get(key) or key not in ("attempt", "repo_key", "pre_review_fingerprint"):
            known = key == SHOWN_OUTCOMES or (key in held and held[key] == value)
        else:
            unproven.append(key)
            continue
        if not known:
            raise ValueError(f"review_reference {key} differs from what its review record holds")
    return unproven


def commit_source_missing(ctx, task_id):
    message = "the original paid attempt or its recorded roster is unavailable"
    return message if task_id == str(ctx.task_id) else f"REVIEW_PREDECESSOR_SOURCE_UNAVAILABLE: {task_id}: {message}"


def commit_attempt_roots(ctx, task_id, *, verified_canonical=None, on_error=None):
    """Admitted physical commit-state roots in priority order (retained drives, then canonical; never a fork).
    Unreadable higher-priority placements raise, or report via ``on_error`` and stop before canonical fallback."""
    if verified_canonical is None:
        if task_id == str(ctx.task_id):
            return [pathlib.Path(ctx.drive_root)]
        if not continued_review_author(ctx, task_id):
            return []
        from ouroboros.review_ledger import ledger_root
        verified_canonical = ledger_root(ctx)
    from ouroboros.source_retention import retained_task_roots
    failed = []
    def _fail(path, exc):
        failed.append((path, exc))
        on_error(path, exc)
    retained = retained_task_roots(verified_canonical, task_id, strict=True, on_error=_fail if on_error else None)
    paths = [pathlib.Path(root) for root in (retained if failed else (*retained, verified_canonical))]
    return list({str(path.resolve(strict=False)): path for path in paths}.values())


def locate_commit_source(ctx, reference, *, record_id, recover=False):
    """Resolve a commit attempt on its owning drive; genuine rows across all admitted drives outrank cold recovery."""
    from ouroboros.review_state import _load_state_unlocked, make_repo_key
    from ouroboros.tools.review_change_custody import commit_reference_source

    task, repo_key, loaded, errors = reference.get("task_id"), make_repo_key(pathlib.Path(ctx.repo_dir)), [], []
    expected = record_id or reference.get("review_record_id")
    for root in commit_attempt_roots(ctx, task, on_error=lambda path, exc: errors.append((path, exc))):
        state = _load_state_unlocked(root, strict_attempt_authority=True)
        loaded.append((root, state))
        candidates = state.filter_attempts(repo_key=repo_key, task_id=task, tool_name=reference.get("tool_name"), attempt=reference.get("attempt"))
        row = next((item for item in reversed(candidates) if item.repo_key == repo_key
                    and item.tool_name in {"commit_reviewed", "vcs_commit_reviewed"}
                    and (not expected or item.review_record_id == expected)), None)
        if row is not None:
            if reference.get("pre_review_fingerprint", row.pre_review_fingerprint) != row.pre_review_fingerprint:
                raise ValueError("review_reference identity differs from the recorded paid attempt")
            return root, (commit_reference_source(ctx, reference, state, row, locked=False, root=root) if recover else row)
    if errors:
        raise errors[0][1]
    recovered = [(root, found) for root, state in loaded if recover
                 and (found := commit_reference_source(ctx, reference, state, None, locked=False, root=root)) is not None]
    return next(((root, row) for root, row in recovered if row.paid), (loaded[-1][0], recovered[0][1])) if recovered else (None, None)


def continued_review_author(ctx, task_id):
    """Whether this task may read and decide on a commit review that ``task_id`` received: its own, or one a
    predecessor received when the owner's recorded Continue claims lead from that task to this one
    (``owner_continue.recorded_continuation``). Room, root, sibling or parent ancestry grants nothing (#2901)."""
    own, task_id = str(getattr(ctx, "task_id", "") or ""), str(task_id or "")
    if not own or not task_id or task_id == own:
        return bool(own) and task_id == own
    from ouroboros.owner_continue import recorded_continuation
    from ouroboros.review_ledger import ledger_root

    return recorded_continuation(ledger_root(ctx), task_id, own)


def reference_lineage(ctx, record):
    """Beside a reused result: whether its ``review_reference`` is readable here. Another task's wave is read and collected
    by reference only by that task and its recorded Continue chain (``continued_review_author``); no grant is added."""
    owner = str(record.get("task_id") or "")
    if not owner or continued_review_author(ctx, owner):
        return {}
    return {"reference_scope": {"readable_by": "original_lineage_only", "task_id": owner, "detail": (
        "This reused review is returned in full here. Its review_reference names the original wave's task, so only "
        "that task and its recorded Continue chain can read or collect it by reference; nothing was bought or sent.")}}


def attempt_roster(root, attempt):
    """The paid attempt's recorded seats, and each seat's compare-and-swap (``Roster.transition``) under its state lock."""
    from ouroboros.review_continuation import ContinuationRefused, Roster
    from ouroboros.review_pause import _left_rows
    from ouroboros.review_state import ReviewStateMutation, _utc_now, load_state, update_state

    rows = {slot: (surface, row) for surface, slot, row in _left_rows(attempt)}

    def seat_of(state, seat_id):
        current = state.latest_attempt_for(repo_key=attempt.repo_key, tool_name=attempt.tool_name,
                                           task_id=attempt.task_id, attempt=int(attempt.attempt or 0))
        for seats in ((current.triad_raw_results or []), ((current.scope_raw_result or {}).get("raw_results") or [])) if current else ():
            index = next((i for i, row in enumerate(seats) if str(row.get("slot_id") or row.get("slot") or "") == seat_id), None)
            if index is not None:
                return current, seats, index
        return current, None, None

    def carried(seat_id):
        _current, seats, index = seat_of(load_state(pathlib.Path(root)), seat_id)
        return dict(seats[index]) if seats is not None else {}

    def transition(seat_id, decision, build):
        after = {}

        def mutate(state):
            current, seats, index = seat_of(state, seat_id)
            if current is None or seats is None:
                raise ContinuationRefused("roster_unavailable", "the paid attempt row is no longer in the review state")
            operation = str(seats[index].get("operation_id") or "")
            if operation != decision["operation_id"]:
                if operation != decision["supersedes"]:
                    raise ContinuationRefused("roster_changed", f"seat {seat_id}'s attempt row no longer names {decision['supersedes']}")
                seats[index] = build(seats[index])
                current.late_result_pending = bool(current.late_result_pending or seats[index].get("late_result_pending"))
                current.updated_ts = _utc_now()
            after.clear()
            after.update(seats[index])
            return ReviewStateMutation(None, changed=operation != decision["operation_id"])
        update_state(pathlib.Path(root), mutate)
        return dict(after)
    return Roster(task_id=str(attempt.task_id), retry_key=str(attempt.review_retry_key), rows=rows, transition=transition,
                  carried=carried, root_task_id=str(attempt.root_task_id or ""),
                  review_contract=str(attempt.review_contract_fingerprint or ""))


def offered_now(ctx, root, attempt, record):
    """The record's offer read as its choice reads each stopped seat's start, on the attempt roster in hand (#4281)."""
    from ouroboros.delegate_custody import custody_root
    from ouroboros.review_continuation import checked_offers

    return checked_offers(ctx, custody_root(ctx), record, attempt_roster(root, attempt))


def continue_or_repair(ctx, root, attempt, record, selections):
    """An explicit choice (``selections``), else the repair of an already recorded one; ``None`` facts when
    neither applies. Returns the record, the attempt row read again, and what this call decided or projected."""
    from ouroboros.delegate_custody import custody_root
    from ouroboros.review_continuation import arm, current_decisions, project_decisions
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_state import load_state

    if selections is None and not current_decisions(record):
        return record, attempt, None
    roster, commit = attempt_roster(root, attempt), reference_for(record, attempt)["surface"] == "commit"
    if selections is not None:
        outcome = arm(ctx, record, roster, selections, drive=ledger_root(ctx), custody=custody_root(ctx),
                      attempt=int(attempt.attempt or 0) if commit else 0, attempt_root=root if commit else None)
        record, facts = outcome["record"], {"continued": outcome["continued"]}
    else:
        p = project_decisions(ctx, custody_root(ctx), record, roster, drive=ledger_root(ctx))
        record, facts = p["record"], {"repaired": p["written"], "window_spent": p["spent"], "not_sent": p["unsent"]}
    attempt = load_state(pathlib.Path(root)).latest_attempt_for(
        repo_key=attempt.repo_key, tool_name=attempt.tool_name, task_id=attempt.task_id, attempt=int(attempt.attempt or 0)) or attempt
    return record, attempt, facts


def repair_round(ctx, root, *, repo_key, tool_name, retry_key, recheck_unreadable=False):
    """Before a call of a round reads that round's cached roster (an identical reissue, the result delivery's
    collection, an identical commit): a choice recorded on the round's newest attempt is projected first, so it
    is rejoined and sent under its own token rather than met by a competing wave. ``None`` when none is owed."""
    from ouroboros.review_continuation import current_decisions
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_state import load_state

    attempts = [row for row in load_state(pathlib.Path(root)).filter_attempts(
        repo_key=repo_key, tool_name=tool_name, task_id=str(getattr(ctx, "task_id", "") or ""))
        if retry_key and row.review_retry_key == retry_key and row.review_record_id]
    attempt = max(attempts, key=lambda row: int(row.attempt or 0), default=None)
    try:
        record = load_record(ledger_root(ctx), attempt.review_record_id) if attempt is not None else None
    except Exception:
        if recheck_unreadable:
            return None  # cold commit admission must verify the addressed record before buying a wave
        raise
    if not record or not current_decisions(record):
        return None
    return continue_or_repair(ctx, root, attempt, record, None)


def collect_change(ctx, reference, continue_seats=None, *, read=False, skill_lifecycle=False):
    """Rejoin without freezing, testing, applying or buying another attempt. Saved results cost $0.
    Read mode, predecessors and candidates send nothing. For the author, collect_wave sends chosen successors
    first, including saved unsent choices. Code results include the allowance. The skill job owns settlement."""
    from ouroboros.review_cycles import allowance_field
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_state import replay_look_head
    from ouroboros.skill_candidate import is_candidate_review
    from ouroboros.tools.commit_gate import resolve_root_task_id

    root, attempt, record = resolve_reference(ctx, reference)
    read = read or is_candidate_review(record)
    own = record["task_id"] == str(ctx.task_id)
    if continue_seats is not None and (read or not own or attempt is None):
        raise ValueError("continue_seats continues this task's own review over its kept attempt row only; nothing was decided or sent")
    if attempt is None:  # a record-only read heads its checkout and states a code wave's allowance as a collection does
        replay_look_head(ledger_root(ctx), record)
        checkout = str((record.get("subject") or {}).get("root") or "")  # the wave's saved root; unproven is unknown
        return {**record_read(ctx, record, reference, read_only=read or not own), **(allowance_field(
            ctx, resolve_root_task_id(ctx), "review_change", checkout=checkout if pathlib.Path(checkout).is_absolute() else "")
            if record.get("surface") in ("change", "preflight") else {})}
    result = (collect_wave(ctx, root, attempt, record, continue_seats, read_only=read, skill_lifecycle=skill_lifecycle,
                           decide_late_claim=not read and continue_seats is None,
                           reissue="review_change(review_reference=the original reference)") if own
              else attached_collection(ctx, root, attempt, record))
    replay_look_head(ledger_root(ctx), record)  # a settled replay writes no record that would place its head
    return {**_with_run_answers(ctx, attempt, record, result)[1],
            **allowance_field(ctx, resolve_root_task_id(ctx), attempt.tool_name, checkout=attempt.repo_key)}


def record_read(ctx, record, reference, *, read_only=True):
    """Without an attempt row (eviction, compaction or skill reuse), verify saved receipts against the original
    assignment. Never restore an attempt or continue a seat. Keep gaps and unproven reference keys visible.
    Only read_only=False may recover missing system report text from the original run."""
    from ouroboros.review_history import read_original_run_answers
    from ouroboros.review_ledger import ledger_root, seat_open
    from ouroboros.review_seat_outcome import system_review_record_source
    from ouroboros.tools.review_change import review_result

    unproven = unproven_keys(record, reference)
    held = record.get("state") != "settled" or any(seat_open(row) for row in record["rows"])
    record, gap, durable = _recorded_producers(ledger_root(ctx), record) if held else (record, "", True)
    result = review_result(record, reused=True)
    read_original_run_answers(ctx, record["task_id"], result["rows"])
    held = record.get("state") != "settled" or any(seat_open(row) for row in result["rows"])
    return {**result, **system_review_record_source(ledger_root(ctx), record, read_only=read_only), "continuable_seats": [],
            **({"collection_gap": "Some seats are still open; this read holds no attempt row of the wave. "
                                  + (gap + "; " if gap else "") + "this read sent nothing; whether the wave itself "
                                  "was sent is the record's to say."} if held else {}),
            **(unwritten_collection(gap) if not durable else {}),
            **({"reference_gap": f"The record alone does not prove this reference's {', '.join(unproven)}: its attempt row "
                                 "is gone, so it is read under its own id only."} if unproven else {})}


def _with_run_answers(ctx, attempt, record, result):
    """``(record, result)`` with each seat's separately attested run answer and its provenance (``review_history``):
    retained once the record binds the attempt, then read back whole. Nothing is sent."""
    from ouroboros.review_history import read_original_run_answers, retain_original_run_answers
    from ouroboros.review_session_usage import with_open_gaps
    from ouroboros.tools.review_change import review_result

    # A second write here could silently replace an unwritten answer with the earlier, pending record.
    revised = None if result.get("durable") is False else retain_original_run_answers(ctx, attempt, record, result)
    if revised is not None:
        rendered = review_result(revised, reused=result.get("reused", True), cost=result.get("cost"))
        rendered["rows"] = with_open_gaps(rendered["rows"], result["rows"])  # what this read joined for an open seat
        rendered["degraded_reasons"].extend(
            reason for reason in result["degraded_reasons"] if reason not in rendered["degraded_reasons"])
        record, result = revised, {**result, **{k: v for k, v in rendered.items()
                                                if k != "continuable_seats"}}  # the offer read on the roster stays (#4281)
    read_original_run_answers(ctx, attempt.task_id, result["rows"])
    return record, result


def continued_bill(final, sends):
    """The price of a wave this call joined or continued, read once from its own ledger (``sends``,
    ``review_price.note_send``): the successors whose recorded start it handed to the engine first, as ``final``
    records them. Choosing, recording or carrying a start, reading a recorded answer or joining a run another call
    sent prices nothing; every other operation of the wave, a superseded one or a later head of the same seat
    included, it only joined. Anything its own workers did that no record prices for it (a re-post of a recorded
    start, a send or reading still possible as custody ended, a Light verdict reading), or a first send ``final`` no
    longer holds, keeps the share unknown, never a known $0."""
    from ouroboros.review_price import retained_bill

    sends = dict(sends)  # one reading: a worker this call left may still add its first send
    first = {op for op, entered in sends.items() if entered}
    held = {str(op.get("operation_id") or "") for row in final.get("rows") or []
            for op in (row, *(row.get("prior_operations") or ()))} - {""}
    bill = retained_bill(final, first & held)
    return {**bill, "unknown": True} if first - held or not all(sends.values()) else bill


def _row_deferred(detail, reason="review_state_busy", *, collect=""):
    """``collect``: what a later collection of this wave's reference may cost (``collect_wave``'s, from
    ``review_pause``); without it that reference only reads, at $0 (a skill review's or an attached read)."""
    again = ("A later collection of the same reference reconciles a retained, writable attempt row without a fresh "
             f"review. {collect}" if collect else
             "Collect the same reference at $0; a retained, writable attempt row can reconcile without a fresh review.")
    return {"state": "deferred", "reason": reason, "detail": str(detail),
            "next": f"The review record holds the collected outcome independently of this row. {again}"}


def _selected_continuation_operations(continuation):
    """Only this call's explicit choices, not every continued seat the wave ever held."""
    return frozenset(row["operation_id"] for row in (continuation or {}).get("continued", ()) if row["operation_id"])


def _write_collected(root, record, settle, *, keep_preview):
    """Keep the original merge on write failure; an unwritten skill merge prices only the seats, not the whole wave."""
    if not keep_preview:
        return settle(), True
    from ouroboros.review_ledger import RecordUnchanged
    from ouroboros.tools.review_change import _write_outcome

    durable = True

    def write(merge):
        def preview(entered):
            try:
                return dict(record) if entered else merge(record, retain=False)  # never retry a failed merge on older inputs
            except RecordUnchanged:
                return dict(record)
        nonlocal durable
        payload, durable = _write_outcome(root, record["record_id"], merge, preview, rejoin=True)
        if not durable and payload["surface"] == "skill":
            payload["cost"]["unknown"] = True
        return payload
    return settle(writer=write), durable


def unwritten_collection(gap):
    return {"durable": False, "continuable_seats": [], "collection_gap": "; ".join(filter(None, (
        gap, "Adviser outcome not confirmed in the ledger; collect the same reference again at $0")))}


def collect_wave(ctx, root, attempt, record, continue_seats=None, *, reissue, read_only=False, skill_lifecycle=False,
                 sends=None, decide_late_claim=False):
    """Join one recorded wave's original operations onto its record and attempt row: saved results settle at $0, but a
    start its seats carried may be sent first, or re-submitted under its original key; ``read_only`` projects and
    dispatches nothing. Already-settled records are read after reconciling any deferred attempt row (#2779).
    ``sends``: this call's own ledger (``continued_bill``), kept by a caller that prices an error exit."""
    from ouroboros import review_pause
    from ouroboros.review_custody import _row_is_pending, prepare_frozen_review_reconciliation
    from ouroboros.review_frames import release_recorded_frames
    from ouroboros.review_ledger import ledger_root, load_record, open_additional_seats, revise_record
    from ouroboros.review_session_usage import with_open_gaps
    from ouroboros.review_state_records import ReviewStateLockError
    from ouroboros.review_dispatch import ReviewPaidStamp
    from ouroboros.review_wave import review_call, review_wave_scope, start_observed
    from ouroboros.store import StoreError
    from ouroboros.tool_custody import hold_invocation
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_change_custody import (
        change_task, collect_recorded_commit_actor, reconcile_collected_attempt, recorded_change_panel, settle_collected_attempt,
    )

    # What a later collection of this wave's own reference may cost (``_row_deferred``); a skill review's only reads.
    collect = (review_pause.reference_terms(reissue) if attempt.tool_name in ("review_change", "review_result")
               else review_pause.commit_collection_terms(reissue) if attempt.tool_name != "review_skill" else "")
    if (record.get("brief") or {}).get("dispute_input") is None:
        from ouroboros.review_history import _gap

        inputs = copy.deepcopy(attempt.review_input) or {"previous_records": [], "gaps": [
            _gap("paid wave has no saved dispute-input binding", record_id=record["record_id"])]}
        def retain_input(current):
            if (current.get("brief") or {}).get("dispute_input") is None:
                current["brief"] = {**(current.get("brief") or {}), "dispute_input": inputs}
            return current
        record = revise_record(ledger_root(ctx), record["record_id"], retain_input) or record
    record, attempt, continuation = (record, attempt, None) if read_only else continue_or_repair(
        ctx, root, attempt, record, continue_seats)
    if skill_lifecycle and continue_seats is not None:
        # Only an accepted choice belongs to this lifecycle job. Its physical send follows below.
        from ouroboros.skill_review_runner import checkpoint_review_wave
        checkpoint_review_wave(ctx, record["record_id"], record.get("review_wave_id") or "",
                               skill_name=record["subject"]["skill"])
    ctx._left_review_wait = copy.deepcopy(record.get("waiting") or {})
    from ouroboros.review_waiting import select_helpers
    select_helpers(ctx)  # Synchronous collectors also restore the saved selection.
    attach = record.get("surface") in {"change", "preflight"} and not attempt.raw_stripped
    late = open_additional_seats(record)
    if record.get("state") == "settled" and not (read_only and late and not (attach or attempt.raw_stripped)):
        ctx._left_review_wait = None
        record, gap, durable = (_recorded_producers(ledger_root(ctx), record, ctx=ctx,
            attempt=attempt if attach else None, decide_claim=decide_late_claim)
            if late else (record, "", True))
        result = {**review_result(record, reused=True), **({"continuation": continuation} if continuation else {})}
        if not durable:
            return {**result, **unwritten_collection(gap)}
        if gap and open_additional_seats(record):
            result["collection_gap"] = gap + "; a later read of the same reference retries at $0"
        result.update(offered_now(ctx, root, attempt, record) if result["continuable_seats"] else {})
        try:
            reconcile_collected_attempt(root, ledger_root(ctx), attempt, record)
        except ReviewStateLockError as exc:
            result["attempt_row"] = _row_deferred(exc, collect=collect)
        release_recorded_frames(ctx, attempt, record)  # settled while its author was away: the frames' copies go
        return result
    collector = review_call(ctx if attempt.tool_name == "commit_reviewed" else change_task(ctx))
    collector._pending_review_attempt = attempt
    collector._current_review_retry_key = attempt.review_retry_key
    collector._review_continuation_sends = {} if sends is None else sends  # this call's own
    collector._review_reconcile_only = True
    collector._review_read_only = bool(read_only)
    collector._review_continuation_seats = _selected_continuation_operations(continuation)
    collector._review_wait_selection = copy.deepcopy(ctx._review_wait_selection)
    if attempt.tool_name != "commit_reviewed":  # a commit's collection keeps its own gate's stamp
        # A carried start this collection may send first pays the reserved row it collects, once, before that POST: its
        # coordinates are this row's, taken now, and a row gone or rekeyed refuses the send (``mark_review_attempt_paid``).
        from ouroboros.review_state import mark_review_attempt_paid
        owed = not read_only and not attempt.paid and attempt.task_id == str(ctx.task_id)
        collector._review_paid_stamp = ReviewPaidStamp(partial(
            mark_review_attempt_paid, root, repo_key=attempt.repo_key, tool_name=attempt.tool_name, task_id=attempt.task_id,
            attempt=int(attempt.attempt or 0), review_retry_key=attempt.review_retry_key), fail_closed=True) if owed else None
    prepare_frozen_review_reconciliation(collector, attempt)
    panel = recorded_change_panel(collector, attempt)
    binding = review_pause.receptive_binding(ctx, state=ctx._review_wait_selection)
    binding, unfrozen = review_pause.recorded_rejoin_binding(collector, binding) if binding is not None else (None, "")
    with review_pause.receptive_author(binding), review_wave_scope() as wave, wave.continuation_observation():
        if continue_seats is not None:
            ctx._commit_collection_operations = collector._review_continuation_seats
        # One observed thread per seat: an interrupted collector leaves without joining a live seat. Each holds this call
        # until it returns: before its reviewer registers, only that shows a cold sleep a start still to be sent (#6605).
        def collect_seat(seat, release):
            try:
                raw = collect_recorded_commit_actor(collector, "multi_model_review", seat.slot.slot_id, attempt.review_retry_key)
            finally:
                release()
            return {**raw, "slot_id": seat.slot.slot_id, "parts": list(seat.parts),
                    "model": raw.get("model") or raw.get("model_id"),
                    "raw_text": raw.get("raw_text") or raw.get("text") or ""}
        try:
            futures = [start_observed(collect_seat, seat, hold := hold_invocation(), unstarted=hold) for seat in panel.seats]
            seats = [future.result() for future in futures]
        finally:
            ctx._review_detached_operations = list(collector._review_detached_operations)
    coordinates = {"record_id": record["record_id"], "drive_root": str(ctx.drive_root),
                   "canonical_root": str(ledger_root(ctx)), "retry_key": attempt.review_retry_key}
    settled, durable = _write_collected(ledger_root(ctx), record,
        partial(review_pause._settle_left_record, coordinates, seats, final=False),
        keep_preview=late or (attach and not read_only and attempt.task_id == str(ctx.task_id)))
    if settled is None:
        raise StoreError("the original review record could not be durably collected")
    handoff = {"record_id": record["record_id"], "state": settled.get("state"), "degraded_reasons": []}
    row_deferred, foreign = None, attempt.task_id != str(ctx.task_id)
    if durable:
        try:
            settle_collected_attempt(root, attempt, [s for s in seats if not _row_is_pending(s)] if read_only else seats,
                                     settled, **({"ledger": ledger_root(ctx)} if foreign else {}))
        except ReviewStateLockError as exc:
            row_deferred = _row_deferred(exc, collect=collect)
        except (OSError, StoreError, LookupError, ValueError) as exc:
            if not foreign:
                raise
            row_deferred = _row_deferred(exc, "source_attempt_unavailable")
        release_recorded_frames(ctx, attempt, settled, seats)  # the final settlement: no seat still reads the frames
        surface = reference_for(record, attempt)["surface"]
        if skill_lifecycle and surface == "skill":
            from ouroboros.review_continuation import continued_operations

            wait = review_pause.bind_wave_settlement(ctx, handoff, surface=surface, retry_key=attempt.review_retry_key,
                durable=True, skill_lifecycle=True, continued=continued_operations(settled))
        else:
            wait = review_pause.watch_left_review(ctx, surface=surface, retry_key=attempt.review_retry_key,
                attempt=int(attempt.attempt or 0) if surface == "commit" else 0, record_id=record["record_id"], reissue=reissue,
                attempt_root=root if surface == "commit" else None, attempt_task_id=attempt.task_id if surface == "commit" else "",
                degraded=handoff["degraded_reasons"])
        if wait is None:
            ctx._left_review_wait = None
        try:  # A concurrent settlement may have advanced the ledger while the attempt row was busy.
            settled = load_record(ledger_root(ctx), record["record_id"]) or settled
        except (OSError, StoreError, ValueError):
            pass  # this call already has a durable canonical readback
    else:
        ctx._left_review_wait = None  # a preview cannot settle the attempt, free readers or claim a listener
    result = review_result(settled, reused=not continuation,
                           cost=continued_bill(settled, collector._review_continuation_sends))
    result["rows"] = with_open_gaps(result["rows"], seats)  # after settlement and watch: their inputs stay the seats
    unbound = [f"{s['slot_id']} ({s['failure_code']}): {s.get('error') or ''}" for s in seats if not read_only
               and s.get("operation_state") == "in_flight" and s.get("failure_code")
               and not (s.get("usage") or {}).get("delegated_run_id")]
    if unbound:  # no bound run is not proof of no send
        result["collection_gap"] = "Review start not confirmed for " + "; ".join(unbound)
    if unfrozen and unfrozen not in result["degraded_reasons"]:
        result["degraded_reasons"].append(unfrozen)
    result["degraded_reasons"].extend(handoff["degraded_reasons"])  # a wait its record could not keep
    if "settlement" in handoff and result["state"] == "pending":
        result["settlement"] = handoff["settlement"]
    if not durable:
        result.update(unwritten_collection(result.get("collection_gap")) if late else {"durable": False})
    if result["continuable_seats"]:
        result.update(offered_now(ctx, root, attempt, settled if durable else record))
    if row_deferred:
        result["attempt_row"] = row_deferred
    return {**result, "continuation": continuation} if continuation else result


def commit_offer(ctx, record_id):
    """A commit outcome outside the handback names its stopped seats' checked offers or reasons for refusal."""
    from ouroboros.review_continuation import record_with_continuation_candidates
    from ouroboros.review_state import load_state
    from ouroboros.tools.commit_gate import COMMIT_SEAT_CHOICE

    record = record_with_continuation_candidates(ctx, record_id)
    if not record:
        return ""
    root = pathlib.Path(ctx.drive_root)
    attempt = next((row for row in reversed(load_state(root).attempts)
                    if row.review_record_id == record_id and row.task_id == str(ctx.task_id)), None)
    if attempt is None:
        return ""
    offers = offered_now(ctx, root, attempt, record)
    words = COMMIT_SEAT_CHOICE if offers["continuable_seats"] else "Reviewer continuation unavailable."
    return f"\n{words}\n" + json.dumps({"review_reference": reference_for(record, attempt), **offers}, ensure_ascii=False, default=str)


def state_busy_refusal(exc):
    """A collection the shared review-state lock refused before it settled the wave (#2779): recoverable, never
    a missing result. Returns the tool text."""
    from ouroboros.review_pause import reference_terms

    return (f"⚠️ REVIEW_STATE_BUSY: {exc}. The shared review state stayed locked, so this collection stopped before it "
            "settled its wave; nothing was staged or committed. A start this call carried, a continuation it chose "
            "included, may already have been sent under its recorded key; every answer and choice recorded for this wave "
            "stays on its review record, and no start is replayed under a new key. "
            + reference_terms("review_change(review_reference=the original reference)", "them"))


def collect_commit_reference(ctx, reference, **request):
    """Commit collection by reference: returns the attempt to resume, or a refused/unavailable/read-only outcome."""
    from ouroboros.review_continuation import ContinuationRefused
    from ouroboros.store import StoreError
    from ouroboros.tools.commit_gate import unavailable_commit_source
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    ctx._commit_collection_operations = set()
    try:
        return prepare_commit_collection(ctx, reference, **request)
    except ContinuationRefused as exc:  # an explicit choice of the old subject's seats, refused or recorded unsent
        return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=_continuation_block(exc)["message"]
                                                    + "\n" + json.dumps(exc.payload(), ensure_ascii=False, default=str)))
    except (OSError, StoreError, ValueError) as exc:
        selected = bool(ctx._commit_collection_operations)
        if isinstance(exc, ValueError) and not selected:
            return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=str(exc)))
        return unavailable_commit_source(ctx, exc, possibly_sent=selected)


_PAID_FIELDS = ("review_rebuttal", "goal", "scope", "reviewers", "reason", "preflight_reviewer", "since_review",
                "author_disposition", "frames_manifest", "stage_working_files")  # ``commit_reviewed``'s ``mutations``


def prepare_commit_collection(ctx, reference, *, commit_message="", mutations=(), continue_seats=None):
    """Separate from the author continuation: resume the paid gate itself (``continue_seats``: and its
    chosen stopped seats, armed only after the staged bytes match, ``bind_commit_collection``). Only this task's
    collection of the exact staged bytes it reviewed resumes the gate; any other collection reads the outcome
    (``settled_read``) or joins the wave read-only (``read_only_collection``), before anything is staged."""
    from ouroboros.review_continuation import parse_selections
    from ouroboros.tools import git as git_mod

    root, attempt, record = resolve_reference(ctx, reference, commit=True)
    changed = [name for name, value in zip(_PAID_FIELDS, mutations) if value]
    changed += ["commit_message"] if commit_message and commit_message != attempt.commit_message else []
    if changed:  # the fields named (06.11), so the next call can omit exactly them
        raise ValueError(f"a paid reference cannot change its commit message, brief, panel, author disposition or "
                         f"staging (changed: {', '.join(changed)}); omit them to collect the paid review as recorded"
                         + ("; stage_working_files stages new bytes, which only an author_disposition continuation "
                            "lands" if "stage_working_files" in changed else ""))
    ctx._collect_commit_continue_seats = None if continue_seats is None else (parse_selections(continue_seats) and continue_seats)
    if attempt.status == "succeeded":
        raise ValueError("this paid attempt already committed; collection cannot commit it again")
    own = attempt.task_id == str(ctx.task_id)
    staged = git_mod._fingerprint_staged_diff(pathlib.Path(ctx.repo_dir))
    exact = own and bool(matching_commit_fingerprint(ctx, staged, attempt, record))
    if continue_seats is None and (read := settled_read(ctx, root, attempt, record, exact=exact, staged=staged)):
        return read
    if attempt.raw_stripped:  # a compacted row keeps no roster to rejoin, and custody is never rebuilt from it
        raise ValueError("the returned review outcome is missing or no longer has its exact evidence")
    if not exact:  # never this gate's landing: an explicit continue_seats continues the OLD frozen subject's seats
        return read_only_collection(ctx, root, attempt, record, staged, continue_seats)
    ctx._collect_commit_source = attempt
    ctx._collect_commit_observed_fingerprint = staged["fingerprint"]
    ctx._review_resume_pending = True
    ctx._pending_review_attempt = attempt
    return attempt


def settled_read(ctx, root, attempt, record, *, exact, staged):
    """A non-resumable gate returns its exact closed outcome; a compacted row cannot rejoin an open adviser."""
    from ouroboros.review_ledger import ledger_root, seat_open
    from ouroboros.tools.commit_gate import commit_readback_text
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_change_custody import settled_record

    settled = settled_record(ledger_root(ctx), attempt, record, all_seats=not attempt.raw_stripped)
    if settled is None or (exact and not attempt.raw_stripped):
        return ""
    result = review_result(settled, reused=True)
    if result["continuable_seats"]:
        result.update(offered_now(ctx, root, attempt, settled))
    if attempt.raw_stripped and any(seat_open(row) for row in result["rows"]):
        result.update(collection_gap="The counted outcome is retained. An additional adviser's "
                      "outcome is unknown: the compacted attempt no longer holds a roster to collect it.")
    return commit_readback_text(ctx, attempt, settled, staged, result, "Review outcome already settled, returned read-only")


def read_only_collection(ctx, root, attempt, record, staged, continue_seats=None):
    """Collect the original commit wave without landing; only an explicit ``continue_seats`` can send."""
    from ouroboros.review_ledger import ledger_root, load_record, seat_open
    from ouroboros.store import StoreError
    from ouroboros.tools.commit_gate import commit_readback_text
    from ouroboros.tools.review_change import review_result

    sends = {}  # this call's own ledger, read again if the collection fails after its sends settled
    try:
        result = (collect_wave(ctx, root, attempt, record, continue_seats, sends=sends,
                    reissue="commit_reviewed(review_reference=the original reference)", read_only=continue_seats is None)
                  if attempt.task_id == str(ctx.task_id) or continue_seats is not None else attached_collection(ctx, root, attempt, record))
    except (OSError, StoreError, ValueError):
        selected = getattr(ctx, "_commit_collection_operations", ())
        try:
            saved = load_record(ledger_root(ctx), record["record_id"]) if selected else None
        except (OSError, StoreError, ValueError):
            saved = None
        if not saved or not set(selected) <= {row.get("operation_id") for row in saved["rows"] if not seat_open(row)}:
            raise
        result = {**review_result(saved, reused=False, cost=continued_bill(saved, sends)),
                  "continuation": {"selected_outcomes_retained": True}}
        if result["continuable_seats"]:
            try:
                _, refreshed = locate_commit_source(ctx, reference_for(saved, attempt), record_id=saved["record_id"])
            except (OSError, StoreError, ValueError):
                refreshed = None  # the ledger still stands; a row from the old roster cannot authorize a new operation
            result.update(offered_now(ctx, root, refreshed or attempt, saved))
    return commit_readback_text(ctx, attempt, {**record, "state": result["state"], "rows": result["rows"]}, staged, result,
                           "Review outcome collected read-only")


def attached_collection(ctx, root, attempt, record):
    """A verified successor collects the predecessor's wave of any surface attach-only, never sending or rejoining
    its workers; only a commit wave offers its stopped seats (a change, result or skill wave is read, #2901). The
    ledger settles first; a busy predecessor attempt row defers only its closed-seat projection; a compacted row:
    ``left_record``."""
    from ouroboros import review_pause
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_session_usage import with_open_gaps
    from ouroboros.review_state_records import ReviewStateLockError
    from ouroboros.store import StoreError
    from ouroboros.tools.review_change import review_result

    commit = record.get("surface") == "commit_gate"
    left = {"surface": reference_for(record, attempt)["surface"], "task_id": str(attempt.task_id),
            "record_id": str(record["record_id"]), "attempt_record_id": str(attempt.review_record_id or ""),
            "retry_key": str(attempt.review_retry_key or ""), "attempt": int(attempt.attempt or 0),
            "drive_root": str(root), "attempt_root": str(root), "canonical_root": str(ledger_root(ctx))}
    wave, seats, gap = review_pause._left_seats(left)
    settled, gap, durable = left_record(ctx, attempt, record, left, seats, gap)
    result = review_result(settled or record, reused=True)
    if not durable:
        return {**result, **unwritten_collection(gap)}
    result["rows"] = with_open_gaps(result["rows"], seats)  # a seat left open, unbound too, still says its start's gap
    if not commit:
        result["continuable_seats"] = []
        if gap:  # a commit's readback is the gate's own
            result["collection_gap"] = f"its seats were not collected here ({gap}); this read sent nothing"
    elif result["continuable_seats"]:
        result.update(offered_now(ctx, root, wave or attempt, settled or record))
    try:
        review_pause._settle_left_attempt(left, wave, seats, settled)
    except ReviewStateLockError as exc:
        result["attempt_row"] = _row_deferred(exc)
    except (OSError, StoreError, LookupError, ValueError) as exc:
        result["attempt_row"] = _row_deferred(exc, "source_attempt_unavailable")
    return result


def _recorded_producers(root, record, *, ctx=None, attempt=None, decide_claim=False):
    """Return (record, gap, durable) from reserved producers. Only an addressed change author may resolve an open claim."""
    from dataclasses import asdict

    from ouroboros.review_ledger import seat_open, settle_from_collected
    from ouroboros.review_operation import recorded_review_assignment, recover_review_producer
    from ouroboros.review_records import reported_review_cost
    from ouroboros.review_session_custody import observe_recorded_review_start

    fingerprints = record.get("fingerprints") or {}
    owner = record.get("root_task_id") or (record["task_id"] if record["surface"] == "skill" else "")
    retry, contract = fingerprints.get("retry_key"), fingerprints.get("review_contract")
    if not (owner and retry and contract):
        return record, "the record lacks its original root, retry key or review contract", True
    roster = {(row.get("slot_id"), row.get("operation_id")): row
              for row in (attempt.triad_raw_results if attempt else ()) if isinstance(row, dict)}
    decide_claim = (decide_claim and attempt is not None and record.get("surface") == "change"
                    and attempt.tool_name == "review_change" and record["task_id"] == attempt.task_id == str(ctx.task_id)
                    and (owner, retry, contract, fingerprints.get("binding")) == (
                        attempt.root_task_id, attempt.review_retry_key, attempt.review_contract_fingerprint,
                        attempt.pre_review_fingerprint)
                    and len(roster) == len(attempt.triad_raw_results)
                    and all((seat.get("seat_id"), seat["operation_id"]) in roster
                            for seat in record["rows"] if seat.get("operation_id")))
    actors, gaps = [], []
    for seat in filter(seat_open, record["rows"]):
        slot_id, operation = seat.get("seat_id"), seat.get("operation_id")
        if not slot_id or not operation:
            gaps.append("a reserved seat has no operation address")
            continue
        addressed = roster.get((slot_id, operation))
        row = addressed or {"slot_id": slot_id, "operation_id": operation}
        try:
            # These ledger surfaces dispatch all their parts under the panel's physical lane.
            request, slot = recorded_review_assignment(root, task_id=record["task_id"], surface="multi_model_review",
                row=row, retry_key=retry, root_task_id=owner, review_contract=contract)
            actor = recover_review_producer(root, request, slot, row, raise_unread=True)
            if addressed and slot.route == "agent_session" and (actor is None or actor.operation_state == "in_flight"):
                owned_claim = decide_claim and seat.get("additional") and not seat.get("superseded_operation_ids")
                actor = observe_recorded_review_start(root, request, slot, row, usage_ctx=ctx, producer=actor,
                                                      decision_attempt=attempt if owned_claim else None)
        except FileNotFoundError:
            gaps.append(f"{slot_id}: original assignment missing")
            continue
        except OSError as exc:  # saved bytes that exist but did not read now: the seat stays open, a later read is $0
            gaps.append(f"{slot_id}: its saved assignment or outcome did not read now ({type(exc).__name__}: {exc}); a later read retries at $0")
            continue
        except (ValueError, KeyError, TypeError) as exc:
            gaps.append(f"{slot_id}: original assignment mismatched ({type(exc).__name__}: {exc})")
            continue
        if actor is None or actor.operation_state in {"pending_dispatch", "in_flight", "custody_lost"}:
            why = (actor.error or actor.reported_cause) if actor is not None and (
                actor.operation_state == "custody_lost" or actor.failure_code == "review_subject_unavailable") else ""
            gaps.append(f"{slot_id}: no verified complete producer outcome" + (f" ({why})" if why else ""))
            if actor is None or actor.operation_state != "in_flight" or not actor.usage.get("delegated_run_id"):
                continue
        actors.append({**asdict(actor), "model_id": actor.model, "cost_usd": reported_review_cost(actor.usage)})
    settled, durable = (_write_collected(root, record, partial(settle_from_collected, root, record["record_id"], actors),
                                         keep_preview=record.get("state") == "settled") if actors else (record, True))
    return settled or record, "; ".join(gaps), durable


def left_record(ctx, attempt, record, left, seats, gap):
    """Keep a late-adviser preview on write failure; a compacted row can still read saved producers."""
    from ouroboros import review_pause
    from ouroboros.review_ledger import ledger_root, open_additional_seats, seat_open
    from ouroboros.review_owner_custody import OPENED_SURFACES

    if not gap:
        settled, durable = _write_collected(ledger_root(ctx), record, partial(review_pause._settle_left_record, left, seats, final=False),
                                            keep_preview=open_additional_seats(record))
        return settled, "", durable
    if not attempt.raw_stripped or record.get("surface") not in OPENED_SURFACES:
        return None, gap, True
    record, missing, durable = _recorded_producers(ledger_root(ctx), record) if open_additional_seats(record) else (record, "", True)
    return record, "; ".join(filter(None, (gap, missing))) if not durable or any(map(seat_open, record["rows"])) else "", durable


def reviewed_subject(ctx, source):
    """What the review an author continuation names covered: its record's base and tree, read once and bound to the
    reference's own fingerprint, and their concrete paths in this repository (``diff-tree --no-renames -z``: rename
    sides apart, names literal). ``returned`` names the entries whose staged version the wave's flag replaced and its
    handback returned (#5180): not changed by that review, yet part of what it selected. ``{"error": ...}`` when that
    composition cannot be recovered."""
    from ouroboros.mutation_attribution import _run_git
    from ouroboros.review_ledger import ledger_root, load_record

    record_id = str(getattr(source, "review_record_id", "") or "")
    try:
        record = load_record(ledger_root(ctx), record_id) if record_id else None
    except ValueError as exc:
        return {"error": f"its review record is unreadable ({exc})"}
    subject = (record or {}).get("subject") or {}
    base, tree = str(subject.get("base") or ""), str(subject.get("tree_sha") or "")
    if record is None:
        return {"error": "the review record it names is missing" if record_id else "this older review has no review record"}
    if (record.get("fingerprints") or {}).get("binding") != source.pre_review_fingerprint or not (base and tree):
        return {"error": "its review record does not bind the reviewed subject"}
    try:
        names = _run_git(pathlib.Path(ctx.repo_dir), "diff-tree", "-r", "--no-renames", "--ignore-submodules=none",
                         "--name-only", "-z", base, tree)  # an ``ignore = all`` gitlink is still a reviewed path
    except (OSError, RuntimeError) as exc:
        return {"error": f"the reviewed trees are not readable in this repository ({exc})"}
    paths = [name for name in names.split("\0") if name]
    if not paths:
        return {"error": "its review record names no changed path"}
    returned = [str(path) for path in (subject.get("returned_staging") or []) if str(path)]
    return {"base": base, "tree": tree, "paths": paths, "returned": sorted(set(returned) - set(paths))}


def _directories_without_entry(repo, names):
    """Of ``names``, those whose path is a directory Git stages as no entry of its own. Git's evidence decides, never
    the directory's shape: a gitlink indexed at the name is one entry (``git add`` keeps or moves it), and so is a
    repository Git resolves there (``rev-parse --resolve-git-dir``) while nothing is indexed below the name; a
    ``.git`` marker alone proves nothing. The files any other such directory holds are other paths."""
    from ouroboros.mutation_attribution import _run_git

    found = [name for name in names if (repo / name).is_dir() and not (repo / name).is_symlink()]
    if not found:
        return []
    rows = [row.split("\t", 1) for row in _run_git(
        repo, "-c", "core.precomposeunicode=false", "--literal-pathspecs", "ls-files", "--stage", "-z", "--", *found
    ).split("\0") if "\t" in row]
    gitlinks = {path for entry, path in rows if entry.startswith("160000 ")}
    below = {name for name in found for _entry, path in rows if path.startswith(f"{name}/")}

    def repository(name):
        try:
            return os.path.lexists(repo / name / ".git") and bool(_run_git(repo, "rev-parse", "--resolve-git-dir",
                                                                           f"{name}/.git").strip())
        except RuntimeError:  # not a gitdir: a marker, an empty directory or a gitfile that resolves nowhere
            return False
    return [name for name in found if name not in gitlinks and (name in below or not repository(name))]


def _unchanged_now(repo, names):
    """Of ``names``, those that differ from HEAD neither in the index nor on disk: tracked and clean, or absent from
    both (a directory Git stages as no entry there is none, ``_directories_without_entry``). An ignored file on disk
    still differs, so staging answers for it as for any explicit selection; so may all that lies in an unread folder."""
    from ouroboros.mutation_attribution import _git_status_paths, _run_git

    changed, tracked = set(_git_status_paths(repo)), set(_run_git(repo, "ls-files", "-z").split("\0"))
    folders = tuple(name for name in changed if name.endswith("/"))
    names = [name for name in names if name not in changed and not name.startswith(folders)]
    gone = set(_directories_without_entry(repo, [name for name in names if name not in tracked]))
    return [name for name in names if name in tracked or not os.path.lexists(repo / name) or name in gone]


def replaced_by_directories(ctx, paths):
    """Of the paths about to be staged, the reviewed entries an author continuation selected with paths omitted
    (``author_scope``) whose names now hold a directory Git stages as no entry (``_directories_without_entry``):
    staging removes each exact entry and adds nothing the directory holds, paths its review never named. An explicit
    selection keeps Git's meaning of a directory."""
    selected = set((getattr(ctx, "_author_commit_scope", None) or {}).get("selected") or ())
    return _directories_without_entry(pathlib.Path(ctx.repo_dir), [path for path in paths if path in selected])


def author_scope(ctx, *, paths_omitted):
    """Read the subject an author continuation's reference reviewed once (``ctx._author_commit_scope``). With paths
    omitted, its paths are the selection, never every attributed candidate (#2680): those that no longer differ from
    HEAD are named and left out, and nothing else is added but the entries the wave's flag replaced and its handback
    returned (``reviewed_subject``'s ``returned``), which the staged index holds again. Before anything is staged, a
    composition that cannot be recovered asks for explicit paths, and one with nothing left to land says so; ``None``
    lets the call continue."""
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    scope = ctx._author_commit_scope = reviewed_subject(ctx, ctx._author_commit_source)
    if not paths_omitted:
        return None
    if not scope.get("error"):
        try:
            scope["unchanged"] = _unchanged_now(pathlib.Path(ctx.repo_dir), scope["paths"] + scope["returned"])
            scope["selected"] = sorted((set(scope["paths"]) | set(scope["returned"])) - set(scope["unchanged"]))
        except (OSError, RuntimeError) as exc:
            scope["error"] = f"which of its paths still differ from HEAD is unreadable ({exc})"
    if scope.get("error"):
        return _publish_tool_result(ctx, ToolResult(status="error", code="TOOL_ARG_ERROR", text=(
            "ERROR: REVIEWED_PATHS_UNAVAILABLE: omitted paths mean the paths this review_reference reviewed, and "
            f"{scope['error']}. Name the paths to land in paths: an explicit selection continues without a new "
            "review. Nothing was staged or committed.")))
    if not scope["selected"]:
        return (f"⚠️ GIT_NO_CHANGES: no reviewed path differs from HEAD now ({', '.join(scope['unchanged'])}); "
                "nothing was staged or committed, and no other path was taken in their place.")
    return None


def _listed(names, limit=20):
    return ", ".join(names[:limit]) + (f" and {len(names) - limit} more" if len(names) > limit else "")


def disclose_subject_delta(ctx, pre_fingerprint):
    """Compare, once, the staged subject an author continuation is about to land with the subject its reference
    reviewed, and publish the comparison before tests and Git: a progress note now, the same text in the result, and
    the returned fact for the author's decision record. The note names the paths that differ in bytes or
    composition; the four trees keep everything else recoverable."""
    from ouroboros.mutation_attribution import _run_git

    scope = getattr(ctx, "_author_commit_scope", None) or reviewed_subject(ctx, ctx._author_commit_source)
    binding = pre_fingerprint.get("binding") or {}
    staged, head = str(binding.get("tree_sha") or ""), str((binding.get("parents") or [""])[0])
    base, tree = str(scope.get("base") or ""), str(scope.get("tree") or "")
    fact = {"relation": "unknown", "reviewed_base": base, "reviewed_tree": tree, "staged_base": head, "staged_tree": staged}
    error = str(scope.get("error") or "")
    if not error and (staged, head) == (tree, base):
        fact["relation"], text = "same", f"staged tree {staged[:12]} is exactly the reviewed tree."
    elif not error:
        def paths(a, b):
            return {name for name in _run_git(pathlib.Path(ctx.repo_dir), "diff-tree", "-r", "--no-renames",
                                              "--ignore-submodules=none", "--name-only", "-z", a, b).split("\0") if name}
        try:
            reviewed, current, changed = set(scope["paths"]), paths(head, staged), paths(tree, staged)
        except (OSError, RuntimeError) as exc:
            error = f"the trees are not comparable here ({exc})"
        else:
            unchanged = set(scope.get("unchanged") or ())
            clauses = [f"{label}: {_listed(sorted(names))}" for label, names in (
                ("changed since review", changed & reviewed & current), ("not in the reviewed paths", current - reviewed),
                ("reviewed but no longer different from HEAD", (reviewed - current) & unchanged),
                ("reviewed but left out", reviewed - current - unchanged)) if names]
            clauses += [f"HEAD moved from {base[:12]} to {head[:12]}"] if head != base else []
            fact["relation"] = "different"
            text = f"staged tree {staged[:12]} differs from the reviewed tree {tree[:12]}: " + "; ".join(clauses) + "."
    if error:
        text = f"the reviewed tree is unavailable ({error}), so staged tree {staged[:12]} cannot be compared with it."
    fact["text"] = text = "Author continuation: " + text
    advisory = getattr(ctx, "_review_advisory", None)
    if isinstance(advisory, list):
        advisory.append(text)
    try:
        ctx.emit_progress_fn(text)
    except Exception:
        pass
    return fact


def subject_moves(repo, targets) -> bool:
    """Whether staging TARGETS would change the index: one differs from its working file, or the release sync
    would write. Asked at collection and again before staging, under the Git lock."""
    from ouroboros.commit_admission import _version_sync_due
    from ouroboros.tools.git_plumbing import _status_rows, _top
    from ouroboros.tools.release_sync import sync_release_metadata

    top, prefix = _top(repo)
    moved = bool(targets) and any(state[1] != " " for state, _path in _status_rows(top, [prefix + p for p in targets]))
    return moved or (_version_sync_due(repo, targets) and bool(sync_release_metadata(str(repo), write=False)))


def moved_peer_refusal(attribution, staged):
    """Under the lock, a peer whose subject moved lends no retained composition (``_selection_changed``): a
    call relying on it, an uncertain staged path it did not name, is refused before any sync or staging, its index
    as the open wave left it; ``None`` lets any other call stage as a new subject under the ordinary rules."""
    selection = (attribution or {}).get("selection") or {}
    unnamed = sorted((set((attribution or {}).get("uncertain") or []) & set(staged))
                     - set(selection.get("explicit_uncertain") or []))
    return {"status": "blocked", "block_reason": "review_binding", "message": (
        "⚠️ REVIEW_SELECTION_CHANGED_BLOCKED: staging would change the subject of the retained open review, "
        f"and this call did not explicitly select its uncertain paths: {', '.join(unnamed)}. Nothing was "
        "synced, staged or dispatched and no commit was created; the index stays as that review left it and the "
        "files remain. Name the paths you intend to review.")} if unnamed else None


def collected_open_peer(ctx, commit_message, goal, scope, review_rebuttal, paths):
    """Under the Git lock, return (exact peer, moved subject). Only an unchanged staged subject lends
    its retained composition. New working bytes of a matching staged peer take the ordinary selection
    rules, and may not silently carry its unnamed uncertain paths (``moved_peer_refusal``)."""
    from ouroboros.tools import git as git_mod
    from ouroboros.tools.commit_gate import exact_open_peer

    if not getattr(ctx, "_review_open_peers", None):
        return None, False
    repo = pathlib.Path(ctx.repo_dir)
    try:
        staged = git_mod._fingerprint_staged_diff(repo)
        fingerprint = staged.get("fingerprint", "")
        peer = exact_open_peer(ctx, commit_message, goal=goal, scope=scope, review_rebuttal=review_rebuttal,
                               fingerprint=fingerprint, staged=staged) if fingerprint else None
        if peer is None:
            return None, False
        targets = ([git_mod.safe_relpath(path) for path in paths if str(path).strip()] if paths is not None
                   else sorted(git_mod._staged_index(repo)))
        moved = subject_moves(repo, targets)
    except Exception:
        return None, False
    return (None, True) if moved else (peer, False)


def _selection_changed(ctx, retry_key):
    """A collected peer only permits its exact final subject; restaging cannot lend that permission to a new wave."""
    peer = getattr(ctx, "_review_collected_peer", None)
    selection = getattr(ctx, "_commit_attribution", None) or {}
    unnamed = sorted(set(selection.get("uncertain") or []) - set(selection.get("explicit_uncertain") or []))
    return unnamed if peer is not None and retry_key != peer.review_retry_key else []


def _continuation_block(exc):
    """A commit call's typed outcome for a continuation refused before its choice, or recorded and unsent."""
    from ouroboros.review_continuation import ContinuationRefused

    typed = isinstance(exc, ContinuationRefused)
    unsent = typed and bool(exc.recorded)
    return {"status": "blocked", "block_reason": "review_continuation_unsent" if unsent else "review_continuation_refused",
            "continuation": exc.payload() if typed else {"reason": "record_unreadable"},
            "message": f"REVIEW_CONTINUATION_{'UNSENT' if unsent else 'REFUSED'}: {exc}. "
                       + (exc.consequence() if typed else "Nothing was decided or sent; the review is unchanged.")
                       + " No commit was created."}


def decided_round_attempts(ctx, repo_key):
    """This task's settled commit attempts (an additional seat may still run) whose record holds a recorded
    continuation no projection carried yet."""
    from ouroboros.review_continuation import current_decisions
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_state import _attempt_has_active_review_custody, attempt_counted_seats_closed, load_state
    from ouroboros.tools.commit_gate import _current_review_tool_name

    found = []
    for attempt in load_state(pathlib.Path(ctx.drive_root)).filter_attempts(
            repo_key=repo_key, tool_name=_current_review_tool_name(ctx), task_id=str(getattr(ctx, "task_id", "") or "")):
        if attempt.review_record_id and attempt.review_retry_key and (
                not _attempt_has_active_review_custody(attempt) or attempt_counted_seats_closed(attempt)):
            try:
                record = load_record(ledger_root(ctx), attempt.review_record_id)
            except Exception:
                # Only a discovery hint. The staged intent's own admission read reports unavailable evidence.
                continue
            if record and current_decisions(record):
                found.append(attempt)
    return found


def recorded_round_choice(ctx, retry_key, *, recheck_unreadable=False):
    """A plain commit call of a round whose recorded continuation a crash left unprojected: that round's own
    attempt with the choice projected (``repair_round``), for the gate to rejoin as its open attempt, never a
    new paid wave; ``None`` when nothing is owed. The retry key binds the staged bytes and intent, a changed
    selection projects nothing, and the rejoined gate keeps its tests and Stop/deadline checks before Git. A
    projection refused now is held for ``bind_commit_collection``'s typed block."""
    from ouroboros.review_continuation import ContinuationRefused
    from ouroboros.review_state import _attempt_has_active_review_custody, make_repo_key
    from ouroboros.tools.commit_gate import _current_review_tool_name

    ctx._review_round_refusal = None
    if getattr(ctx, "_collect_commit_source", None) is not None or _selection_changed(ctx, retry_key):
        return None  # a reference binds its own source below; a changed selection is blocked below
    try:
        repaired = repair_round(ctx, ctx.drive_root, repo_key=make_repo_key(pathlib.Path(ctx.repo_dir)),
                                tool_name=_current_review_tool_name(ctx), retry_key=retry_key,
                                recheck_unreadable=recheck_unreadable)
    except ContinuationRefused as exc:
        ctx._review_round_refusal = _continuation_block(exc)
        return None
    if repaired is None:
        return None
    _record, attempt, _facts = repaired
    return attempt if _attempt_has_active_review_custody(attempt) else None


def commit_collection_binding_refusal(ctx, staged) -> str:
    """Recheck the current-format observation that already proved the reference, without rereading its record."""
    if _reference_binding_matches(ctx, staged):
        return ""
    return ("REVIEW_BINDING_BLOCKED: current staged bytes differ from the paid reference or cannot be verified, so "
            "this paid gate cannot resume. Call again with the same review_reference to read the original wave back "
            "read-only, or use continue_seats for its stopped seats on the frozen subject. Nothing was staged or committed.")


def _reference_binding_matches(ctx, staged):
    return (staged.get("ok") and staged.get("canonical_fingerprint", staged.get("fingerprint"))
            == ctx._collect_commit_observed_fingerprint)


def matching_commit_fingerprint(ctx, staged, attempt, record=None):
    """Resolve a paid row's original fingerprint; '' is different, None is unproved.

    Older patches carried Git's then-current abbreviation and prefix spelling. An addressed record provides its
    original patch digest, not replacement candidate facts. Substituting that digest into the observed binding
    must reproduce the saved hash, including all merge parents, VERSION and both tag fields. No Git re-rendering
    or re-keying of the paid request is involved. This permits collection, not reconstruction of missing diff bytes.
    """
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.review_state import make_repo_key
    from ouroboros.tools.git_review_cycle import commit_binding_digest

    expected = getattr(attempt, "pre_review_fingerprint", "")
    current = staged.get("binding") or {}
    if not expected or not staged.get("ok"):
        return None
    if staged.get("fingerprint") == expected:
        return expected
    if record is None and attempt.review_record_id:
        try:
            record = load_record(ledger_root(ctx), attempt.review_record_id)
        except (OSError, ValueError):
            return None
    if not record or record.get("surface") != "commit_gate" or record.get("task_id") != attempt.task_id:
        return None
    prints, held = record.get("fingerprints"), record.get("subject")
    if not isinstance(prints, dict) or prints.get("binding") != expected or not isinstance(held, dict):
        return None
    root, base, tree = (held.get(key) for key in ("root", "base", "tree_sha"))
    if ((held.get("root_kind"), held.get("kind")) != ("system_repo", "index")
            or not all(isinstance(v, str) and v for v in (root, base, tree))
            or make_repo_key(pathlib.Path(root)) != attempt.repo_key):
        return None
    if (base, tree) != ((current.get("parents") or [""])[0], current.get("tree_sha")):
        return ""
    old_diff = held.get("diff_sha")
    if not isinstance(old_diff, str) or len(old_diff) != 64 or set(old_diff) - set("0123456789abcdef"):
        return None
    return expected if commit_binding_digest({**current, "diff_sha256": old_diff}) == expected else ""


def _bind_retry(staged, attempt):
    prior = attempt.pre_review_fingerprint
    if prior != staged.get("fingerprint"):
        staged.update(canonical_fingerprint=staged["fingerprint"], fingerprint=prior)
    return prior, attempt.review_retry_key


def resolve_open_commit_round(ctx, staged, retry_key, commit_message, *, goal, scope, rebuttal):
    """Project the already-selected/open round before preflight; a missing legacy identity buys no second wave."""
    from ouroboros.review_state_model import attempt_sent_nothing
    from ouroboros.tools.commit_gate import exact_open_peer
    from ouroboros.tools.parallel_review import commit_round_keys

    fingerprint = staged.get("fingerprint", "")
    if source := getattr(ctx, "_collect_commit_source", None):
        # This reference was resolved against its original record before taking the Git lock.
        # bind_commit_collection refuses a moved observation before arming anything.
        return (*_bind_retry(staged, source), None) if _reference_binding_matches(ctx, staged) else (fingerprint, retry_key, None)
    candidate = getattr(ctx, "_pending_review_attempt", None)
    peer = exact_open_peer(ctx, commit_message, goal=goal, scope=scope, review_rebuttal=rebuttal,
                           fingerprint=fingerprint, staged=staged, fresh_retry_key=retry_key if candidate is None else "")
    held = candidate or (peer if peer is not None and not attempt_sent_nothing(peer) else None)
    prior = (held.pre_review_fingerprint if held is peer else matching_commit_fingerprint(ctx, staged, held)) if held else ""
    if prior and prior != fingerprint:
        chosen = held is peer or held.review_retry_key in commit_round_keys(
            ctx, commit_message, goal=goal, scope=scope, review_rebuttal=rebuttal, binding_fingerprint=prior)
        if chosen:
            fingerprint, retry_key = _bind_retry(staged, held)
    repaired = recorded_round_choice(ctx, retry_key, recheck_unreadable=held is None)
    return fingerprint, retry_key, repaired or peer


def _settled_non_send(attempt, record):
    """A stamped wave needs its bound settled record and the independently kept whole-roster proof."""
    from ouroboros.review_dispatch import compacted_non_send_digest, non_send_operations, recorded_withheld_operations
    from ouroboros.review_state_custody import _attempt_has_active_review_custody, _attempt_review_roster_rows

    if _attempt_has_active_review_custody(attempt):
        return {}
    kept = {} if attempt.raw_stripped else non_send_operations(_attempt_review_roster_rows(attempt)) or {}
    if record is None:
        return kept if not attempt.paid and not attempt.review_record_id else {}
    withheld = recorded_withheld_operations(record)
    admitted = non_send_operations(record.get("rows") or [], reserved=True if attempt.paid else None)
    if (withheld is None or admitted is None or (attempt.paid and not admitted)
            or record.get("state") != "settled"):
        return {}
    recorded = {**admitted, **withheld}
    if attempt.raw_stripped:
        proof = attempt.compacted_non_send_sha256
        return recorded if proof and proof == compacted_non_send_digest(attempt, recorded) else {}
    return kept if kept == recorded else {}


def resolve_completed_commit_round(ctx, staged, retry_key, commit_message, commit_start, *, goal, scope, rebuttal):
    """Collect a usable prior verdict at $0 after this call's checks, even across the Git patch-format change."""
    from ouroboros.review_ledger import (
        VERDICT_FAIL, VERDICT_NOT_DISPATCHED, VERDICT_NOT_PERFORMED, VERDICT_PASS, VERDICT_QUORUM_FAILED, reusable_outcome)
    from ouroboros.review_state import make_repo_key, settle_completed_round
    from ouroboros.tools.commit_gate import _current_review_tool_name
    from ouroboros.tools.git_review_cycle import _record_binding_refusal
    from ouroboros.tools.parallel_review import _commit_review_retry_key

    repo_key, contract = make_repo_key(pathlib.Path(ctx.repo_dir)), ctx._current_review_contract_fingerprint
    candidate = None

    def select_round(attempts, read_record):
        nonlocal candidate
        unsent = set()
        for attempt in sorted(attempts, key=lambda row: int(row.attempt or 0), reverse=True):
            # Today's full key, with only the material digest substituted; never a former contract or a different panel role.
            exact, prior = attempt.review_retry_key == retry_key, attempt.pre_review_fingerprint
            if not exact and (not prior or not attempt.paid or attempt.repo_key != repo_key or not contract
                    or attempt.review_contract_fingerprint != contract
                    or attempt.review_retry_key != _commit_review_retry_key(ctx, commit_message, goal=goal, scope=scope,
                        review_rebuttal=rebuttal, binding_fingerprint=prior)):
                continue
            candidate = attempt
            record = read_record(attempt.review_record_id) if attempt.review_record_id else None
            if not record and (attempt.paid or attempt.review_record_id):
                raise ValueError("the addressed outcome is missing")
            if record and (record.get("record_id"), record.get("surface"), record.get("task_id"),
                           (record.get("fingerprints") or {}).get("binding")) != (
                    attempt.review_record_id, "commit_gate", attempt.task_id, prior):
                raise ValueError("the outcome's binding could not be verified")
            if not exact:
                proof = matching_commit_fingerprint(ctx, staged, attempt, record)
                if proof == "":
                    candidate = None  # positively different staged subject, not unavailable proof
                    continue
                if proof is None:
                    raise ValueError("the outcome's historical Git binding could not be verified")
            verdict = ((record or {}).get("verdict") or {}).get("aggregate")
            if record is None or verdict == VERDICT_NOT_DISPATCHED:
                if not (operations := _settled_non_send(attempt, record)):
                    raise ValueError("the compacted attempt has no matching whole-roster non-send proof"
                                     if attempt.raw_stripped else "not every seat has a verified, settled non-send")
                unsent.update(op for op in operations.values() if op)
                candidate = None  # a proved non-send cannot hide an earlier usable round
                continue
            if (verdict not in (VERDICT_PASS, VERDICT_FAIL, VERDICT_NOT_PERFORMED, VERDICT_QUORUM_FAILED)
                    or (attempt.raw_stripped and reusable_outcome(record))):
                raise ValueError("the outcome's verdict or roster could not be verified")
            return attempt, record, unsent
        return None, None, unsent

    try:
        reusable = settle_completed_round(ctx, pathlib.Path(ctx.drive_root), repo_key=repo_key,
            tool_name=_current_review_tool_name(ctx), task_id=str(getattr(ctx, "task_id", "") or ""),
            review_retry_key=retry_key, exclude_attempt=int(getattr(ctx, "_current_review_attempt_number", 0) or 0),
            select_round=select_round)
    except Exception as exc:
        source = (f"review {candidate.review_record_id or f'#{candidate.attempt}'}" if candidate is not None
                  else "the commit review attempt state")
        next_step = ("Inspect the original attempt in review_status or by review_reference. "
                     if candidate is not None and candidate.raw_stripped else
                     "Retry when the evidence is readable, or read the outcome by its original review_reference. ")
        gap = (f"⚠️ REVIEW_BINDING_BLOCKED: {source} could not be verified ({type(exc).__name__}: {exc}). "
               f"{next_step}No new panel was sent and nothing was committed.")
        return _record_binding_refusal(ctx, commit_message, commit_start, gap, staged, goal=goal, scope=scope)
    if reusable is not None:
        _, ctx._current_review_retry_key = _bind_retry(staged, reusable)
        ctx._pending_review_attempt, ctx._review_reconcile_only = reusable, True
    return None


def bind_commit_collection(ctx, staged, retry_key):
    unnamed = _selection_changed(ctx, retry_key)
    if unnamed:
        return {"status": "blocked", "block_reason": "review_binding", "message": (
            "⚠️ REVIEW_SELECTION_CHANGED_BLOCKED: the prepared index no longer matches the retained review, "
            f"and this call did not explicitly select its uncertain paths: {', '.join(unnamed)}. "
            "No new review was dispatched or commit created. The prepared index and files remain; inspect "
            "the changed composition and name the paths you intend to review.")}, retry_key
    refused, ctx._review_round_refusal = getattr(ctx, "_review_round_refusal", None), None
    if refused:  # this round's recorded choice could not be projected now (``recorded_round_choice``)
        return refused, retry_key
    source = getattr(ctx, "_collect_commit_source", None)
    if source is None:
        return None, retry_key
    if refusal := commit_collection_binding_refusal(ctx, staged):
        return {"status": "blocked", "message": refusal, "block_reason": "review_binding"}, retry_key
    from ouroboros.review_ledger import ledger_root, load_record

    try:  # the exact subject is bound: only now may a chosen stopped seat continue (tests still run before Git)
        record, attempt, continuation = continue_or_repair(
            ctx, ctx.drive_root, source, load_record(ledger_root(ctx), source.review_record_id) or {},
            getattr(ctx, "_collect_commit_continue_seats", None))
    except ValueError as exc:  # a typed refusal (or a recorded choice nothing sent yet), or an unreadable record
        return _continuation_block(exc), retry_key
    ctx._review_continuation_seats = _selected_continuation_operations(continuation)
    ctx._collect_commit_source = ctx._pending_review_attempt = attempt
    ctx._current_review_attempt_number, ctx._current_review_record_id = attempt.attempt, attempt.review_record_id
    ctx._left_review_wait = copy.deepcopy(record.get("waiting") or {})
    ctx._current_review_retry_key = attempt.review_retry_key
    ctx._current_review_rebuttal_sha256 = attempt.rebuttal_sha256
    return None, attempt.review_retry_key


def publish_commit_delivery(ctx, text):
    from ouroboros.review_waiting import publish_delivery
    from ouroboros.review_ledger import ledger_root, load_record
    from ouroboros.tools.tool_result import append_published_text
    if notes := getattr(ctx, "_commit_call_notes", None):  # fields this call set aside or filled (06.11), and disclosures it must make (#6668)
        text, ctx._commit_call_notes = append_published_text(ctx, text, "\nNote: " + " ".join(notes)), []
    record_id = str(getattr(ctx, "_current_review_record_id", "") or "")
    record = load_record(ledger_root(ctx), record_id) if record_id else None
    return publish_delivery(ctx, text, record) if record else text


def note_commit_call(ctx, text):
    """One sentence the commit call's result ends with: a field this call set aside or filled (06.11), or a
    disclosure the call must make (e.g. an unconfirmed record update, #6668 defect 9)."""
    notes = getattr(ctx, "_commit_call_notes", None)
    if not isinstance(notes, list):
        notes = ctx._commit_call_notes = []  # a missing list must not swallow the sentence (#6668 defect 9)
    if text not in notes:
        notes.append(text)


class ContinuationWaits(ValueError):
    """A returned commit outcome whose reviewers are still running: the author's decision waits for them."""


class ContinuationUnread(ValueError):
    """The review record holds an outcome the decision's reference does not name (#2902)."""


def _seat_outcome(seat):
    """What a seat row shows, comparable between an attempt row and its ledger record (``review_ledger._apply_raw``)."""
    from ouroboros.review_ledger import ANSWERED_STATUSES

    outcome = seat.get("outcome") or {}
    return (str(seat.get("operation_id") or ""), str(outcome.get("outcome_id") or seat.get("outcome_id") or ""),
            str(outcome.get("status") or seat.get("status") or "") in ANSWERED_STATUSES)


def shown_field(ctx, row):
    """The reference field of a handback rendering attempt ``row``: its record's outcomes that the row itself shows, seat
    by seat, under the same operation and outcome. A writer settles the record before the row, so a seat the row shows
    running, or closed with an earlier outcome (an answer after a failure, a continued seat's successor), is not named.
    Empty when the row is bound to no readable record."""
    from ouroboros.review_ledger import ledger_root, load_record, seat_open
    from ouroboros.review_state import _attempt_review_roster_rows
    from ouroboros.review_waiting import shown_outcomes

    try:
        record = load_record(ledger_root(ctx), row.review_record_id) if row.review_record_id else None
    except (OSError, ValueError):
        record = None
    if not record:
        return {}
    roster, seats = _attempt_review_roster_rows(row), [seat for seat in record.get("rows") or [] if isinstance(seat, dict)]

    def slot(raw):
        return str(raw.get("slot_id") or raw.get("slot") or "")

    def carried(index, seat):  # joined as ``review_ledger.build_rows`` joins raw rows: by slot, else by position
        raw = next((item for item in roster if slot(item) == str(seat.get("seat_id") or "")), None)
        raw = roster[index] if raw is None and len(roster) == len(seats) and not slot(roster[index]) else raw
        return raw is not None and not seat_open(raw) and (
            not raw.get("late_result_pending") or raw.get("operation_state") == "custody_lost") and _seat_outcome(raw) == _seat_outcome(seat)
    return {SHOWN_OUTCOMES: shown_outcomes(record, [seat for index, seat in enumerate(seats) if carried(index, seat)])}


def require_shown(ctx, reference, source):
    """``source`` when the decision's ``reference`` names every outcome its record holds now, else
    ``ContinuationUnread``: a host-stored answer is no answer the author received (#2902), and the free collection
    returns it under a new reference. An older reference proves no delivery, except of a record with nothing to read; a
    review with no record cannot have gained an outcome. Cyber Pro's judgment stands, with the gap stated."""
    from ouroboros.review_ledger import VERDICT_NOT_DISPATCHED, ledger_root, load_record
    from ouroboros.review_waiting import outcome_states, shown_outcomes
    from ouroboros.tools.review_helpers import cyber_review_authority

    ctx._author_commit_unread = False
    record_id = str(reference.get("review_record_id") or getattr(source, "review_record_id", "") or "")
    record = load_record(ledger_root(ctx), record_id) if record_id else None
    if record is None or reference.get(SHOWN_OUTCOMES) == shown_outcomes(record) or (
            SHOWN_OUTCOMES not in reference and record.get("state") == "settled"
            and (not outcome_states(record) or (record.get("verdict") or {}).get("aggregate") == VERDICT_NOT_DISPATCHED)):
        return source
    if not cyber_review_authority():
        raise ContinuationUnread("its review record now holds an outcome this review_reference did not return")
    ctx._author_commit_unread = True  # the landing check states it beside the decision's evidence
    text = "Cyber Pro: the review record holds an outcome this review_reference did not return; this decision did not read it."
    advisory = getattr(ctx, "_review_advisory", None)
    if isinstance(advisory, list) and text not in advisory:
        advisory.append(text)
    return source


def _state_unread_evidence(ctx, source):
    """The Cyber Pro decision's evidence, on its row and record: what it holds was not all returned to this author."""
    from ouroboros.review_doctrine import EVIDENCE_KIND
    from ouroboros.review_ledger import ledger_root, note_author_decision

    author = getattr(ctx, "_author_commit_record", None)
    snapshot = author.get(EVIDENCE_KIND) if isinstance(author, dict) else None
    if getattr(ctx, "_author_commit_unread", False) and isinstance(snapshot, dict) and not snapshot.get("unread_outcomes"):
        snapshot["unread_outcomes"] = True
        if source.review_record_id:
            note_author_decision(ledger_root(ctx), source.review_record_id, author)


def commit_landing_refusal(ctx, commit_message, started_at, managed_tx):
    """The check at the last moment before ``git commit`` (tests done, no review-state lock held, Pause undisturbed): an
    outcome settled since the decision was validated sends it back. Later arrivals are concurrent with the commit."""
    import time

    from ouroboros.tools import git as git_mod
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    source = getattr(ctx, "_author_commit_source", None)
    if source is None:
        return ""
    try:
        require_shown(ctx, ctx._author_commit_reference, source)
        _state_unread_evidence(ctx, source)
        return ""
    except (OSError, ValueError) as exc:
        text = continuation_refusal(exc, effect="No commit was created and the files are preserved.")
    try:  # the refusal is recorded and returned even when its cleanup fails
        if managed_tx:  # a managed merge keeps its whole index, retryable
            from supervisor.update_merge import restore_assisted_resolution_after_commit_error
            if restore_assisted_resolution_after_commit_error(managed_tx) is False:
                text += " The managed update's resolution phase was not restored; recover it before retrying."
        else:
            git_mod._unstage_candidate(ctx)
    except Exception as cleanup:  # noqa: BLE001 - named in the refusal, never silent
        text += f" Restoring the index after this refusal failed ({type(cleanup).__name__}: {cleanup}); it may still hold the candidate."
    git_mod._record_commit_attempt(ctx, commit_message, "blocked", block_reason="review_outcome_unread", block_details=text,
                                   duration_sec=time.time() - started_at, phase="preflight")
    return _publish_tool_result(ctx, ToolResult(status="blocked", code="LEGACY_BLOCKED", text=text))


def continuation_refusal(exc: Exception, *, effect: str = "Nothing was staged or committed.") -> str:
    """A refused author continuation names the next call its cause leaves (06.11)."""
    if isinstance(exc, ContinuationWaits):
        step = ("collect that outcome (its review_reference, no author_disposition) once its reviewers answer, "
                "then decide.")
    elif isinstance(exc, ContinuationUnread):
        from ouroboros.review_pause import commit_collection_terms
        step = (commit_collection_terms("the commit call with this review_reference and no author_disposition")
                + " Read it, then decide with the review_reference that call returns.")
    else:
        step = ("decide with the review_reference an outcome you read returned (the last commit_reviewed call names "
                "its own), or call without author_disposition to review the current bytes.")
    return f"⚠️ REVIEW_AUTHOR_CONTINUATION_INVALID: {exc}. {effect} Next: {step}"


def default_commit_continuation(ctx, kwargs) -> str:
    """A decision without ``review_reference``: "" with the decision set aside, so this call asks for the review
    when none of this copy was returned yet; else a refusal that names the exact reference of the latest returned
    outcome. The reference a decision quotes from an outcome it read is what shows that outcome reached the mind: a
    default would let a decision written beside its review in one message land before that review was shown, on a
    live call or a fallback alike (owner 11.10, review 06.11)."""
    if (kwargs.get("author_disposition") is None or kwargs.get("review_reference") is not None
            or kwargs.get("continue_seats") is not None):
        return ""
    from ouroboros.review_state import _load_state_unlocked, make_repo_key

    repo_key, task_id = make_repo_key(pathlib.Path(ctx.repo_dir)), str(getattr(ctx, "task_id", "") or "")
    try:
        state = _load_state_unlocked(pathlib.Path(ctx.drive_root), strict_attempt_authority=True)
        returned = [attempt for attempt in state.filter_attempts(repo_key=repo_key, task_id=task_id)
                    if attempt.tool_name in {"commit_reviewed", "vcs_commit_reviewed"}
                    and attempt.phase in {"review_only", "late_wait"} and attempt.pre_review_fingerprint]
    except (OSError, ValueError) as exc:
        return (f"⚠️ REVIEW_AUTHOR_CONTINUATION_INVALID: this copy's review state is unreadable ({exc}). Nothing "
                "was staged or committed. Next: name review_reference, or call without author_disposition.")
    if not returned:
        kwargs["author_disposition"] = None
        note_commit_call(ctx, "author_disposition was set aside: no review of this copy was returned yet, so this call "
                         "asks for it; decide after its outcome.")
        return ""
    latest = returned[-1]
    record_id = str(getattr(latest, "review_record_id", "") or "")
    named = {"surface": "commit", "repo_key": repo_key, "task_id": task_id, "tool_name": latest.tool_name,
             "attempt": latest.attempt, "pre_review_fingerprint": latest.pre_review_fingerprint,
             **({"review_record_id": record_id} if record_id else {})}
    if record_id:
        from ouroboros.review_pause import commit_collection_terms

        collect = commit_collection_terms(
            f"commit_reviewed with review_reference={json.dumps(named)} and no author_disposition")
    else:
        collect = ("No wave record is linked. Read the original tool result if retained; if already read, "
                   f"use review_reference={json.dumps(named)} with author_disposition.")
    return ("⚠️ REVIEW_AUTHOR_CONTINUATION_INVALID: author_disposition names no review_reference, and a decision "
            "answers an outcome it has read. Nothing was staged or committed. "
            f"Next: use the reference returned with attempt {latest.attempt} if you read its outcome. {collect}")


def set_aside_wrong_step_fields(ctx, continuation, wake_on):
    """A continuation's fields of another step are set aside with a note, never a refusal (06.11): it keeps the
    saved wake selection, and it dispatches no critic for ``since_review`` to brief. Returns the wake to use."""
    if continuation and wake_on is not None:
        wake_on = None
        note_commit_call(ctx, "wake_on was set aside: it shapes a new ask, and a continuation keeps the saved selection.")
    if continuation and getattr(ctx, "_review_since", ""):
        ctx._review_since = ""
        note_commit_call(ctx, "since_review was set aside: it shapes a new wave's brief, and a continuation "
                         "dispatches no critic.")
    return wake_on


def without_broken_subagent_check(ctx, disposition):
    """A malformed optional ``subagent_check`` is a recorded gap, never the refusal of the decision it rides with."""
    from ouroboros.review_doctrine import parse_subagent_check

    if not isinstance(disposition, dict) or disposition.get("subagent_check") is None:
        return disposition
    try:
        parse_subagent_check(disposition["subagent_check"])
    except ValueError as exc:
        note_commit_call(ctx, f"subagent_check was set aside ({exc}); the decision records no helper check.")
        return {key: value for key, value in disposition.items() if key != "subagent_check"}
    return disposition


def conclude_change(ctx, reference, value):
    """The author's $0 word on a recorded code review's change (owner 1A, 28.11; ``review_doctrine.CONCLUSIONS_KEY``):
    given up (``abandoned``), merged where no ``pr_merge`` receipt records it (``merged``), or ``in_work`` (again, or
    beyond the one delivery a merge ends). Kept on this task's record or one a recorded Continue predecessor received,
    beside its findings and never one of their author decisions: no seat is sent and no verdict, answer, standing,
    brief, card or review count changes; only a physical cut of the window reads it. The reference's own fields must
    agree with that record and, where its paid attempt is still recorded, with that attempt (``reference_for``)."""
    from ouroboros.review_doctrine import CONCLUSION_STATES, CONCLUSIONS_KEY
    from ouroboros.review_history_view import queue_review_history_context
    from ouroboros.review_ledger import ledger_root, load_record, record_revision, revise_record
    from ouroboros.review_state import load_state
    from ouroboros.utils import utc_now_iso

    named = {str(reference.get(key)) for key in ("record_id", "review_record_id") if reference.get(key)} \
        if isinstance(reference, dict) else set()
    record = load_record(ledger_root(ctx), next(iter(named))) if len(named) == 1 else None
    if not record or not continued_review_author(ctx, record.get("task_id")):
        raise ValueError("review_reference does not name one review record of this author")
    if record.get("surface") not in {"change", "commit_gate", "preflight"}:
        raise ValueError(f"only a code review's change is concluded; this record reviews a {record.get('surface')}")
    rid, task = record["record_id"], record["task_id"]
    rows = [row for root in [ledger_root(ctx), *commit_attempt_roots(ctx, task)]
            for row in reversed(load_state(pathlib.Path(root)).attempts) if row.review_record_id == rid and row.task_id == task]
    attempt = next((row for row in rows if reference.get("attempt", row.attempt) == row.attempt), rows[0] if rows else None)
    expected = reference_for(record, attempt) if attempt is not None else {"record_id": rid, "review_record_id": rid,
                                                                            "task_id": task}
    if any(expected.get(key, value) != value or (attempt is not None and key not in expected)
           for key, value in reference.items() if key != SHOWN_OUTCOMES):
        raise ValueError("review_reference identity differs from the recorded review")
    state, reason = (value.get("state"), value.get("rationale")) if isinstance(value, dict) else (None, None)
    if not isinstance(value, dict) or set(value) - {"state", "rationale"} or state not in CONCLUSION_STATES \
            or not isinstance(reason, str) or not reason.strip():
        raise ValueError("author_conclusion is {state: " + " | ".join(CONCLUSION_STATES) + ", rationale: why}")
    word = {"state": state, "rationale": " ".join(reason.split()), "recorded_at": utc_now_iso(),
            **({"decided_by_task": str(ctx.task_id)} if task != str(ctx.task_id) else {})}
    try:  # the revision it writes is named, so a merge card reads no later review from it
        kept = revise_record(ledger_root(ctx), rid, lambda now: {**now, CONCLUSIONS_KEY: [
            *(now.get(CONCLUSIONS_KEY) or []), {**word, "revision": record_revision(now) + 1}]})
    except OSError:
        kept = None
    if kept is None:
        raise LookupError("the review ledger could not record it; nothing changed")
    queue_review_history_context(ctx, family="commit")  # the work's accounts read it; no record's body is news
    return {"record_id": rid, "author_conclusion": word, "aggregate": str((record.get("verdict") or {}).get(
        "aggregate") or ""), "dispatched": False, "cost": {"usd": 0.0, "unknown": False},
        "note": "No seat was sent; the verdict, every answer and its standing, the brief and the card are unchanged."}
