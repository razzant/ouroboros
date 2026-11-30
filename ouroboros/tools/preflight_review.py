"""``preflight_review``: one named row's early look at the worktree (decision 3A).

The tool is ``review_change(subject=worktree, surface=preflight, reviewers=[reviewer])``
on the system repository, the same action ``commit_reviewed(preflight_reviewer=…)``
takes, so a preflight has no pipeline of its own: one ledger record, the record's
reuse, its budget and the code-review allowance it spends with ``review_change``'s
code waves and the commit panel. A ``surface=preflight`` record never answers the
commit panel (the reuse key carries the surface). ``deterministic_only`` keeps the
free release metadata and labelled worktree book balance (``commit_gate.release_diagnostics``);
``advisory_review`` stays callable under the old name. ``review_status`` is the
read-only diagnostic of commit attempts and the checkout's preflight freshness.

A commit attempt records its seats' operations before any send; its row binds a review
record only once its gate settles. Where the process ended between the two (a Restart,
whose confirmed owner death may settle the row's tokenless seats as lost), the row alone
leads to the seats' outcomes: ``unrecorded_attempts`` lists such rows of this task (its own
drive) and of its verified Continue predecessors (their admitted drives), any checkout, out
of the reads the status makes, and ``read_attempt`` reads one by its address at $0
(``_read_unrecorded_attempt``). That read is a pure reader: it sends, settles, writes and
releases nothing, and starts or schedules no collection, so each seat's verdict, receipt and
copy stay with the collection that owns it, if one runs. It is no ``review_reference``, so
an author continuation still answers a review it was returned.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Dict, List, Optional

from ouroboros.tools.arg_feedback import argument_refusal
from ouroboros.tools.registry import ToolContext, ToolEntry


def _handle_preflight_review(
    ctx: ToolContext, reviewer: str = "", commit_message: str = "", goal: str = "", scope: str = "",
    review_rebuttal: str = "", paths: Optional[List[str]] = None, deterministic_only: bool = False,
    source: str = "",
) -> str:
    from ouroboros.tools.commit_gate import commit_preflight_choice_error, release_diagnostics

    if deterministic_only:
        return json.dumps(release_diagnostics(ctx, paths, source), ensure_ascii=False, indent=2)
    reviewer = str(reviewer or "").strip()
    error = (commit_preflight_choice_error(reviewer, skipped=False, continuation=False, ctx=ctx,
                                          goal=goal or commit_message, scope=scope, review_rebuttal=review_rebuttal)
             if reviewer else "reviewer is required: name one enabled catalog row by id or handle")
    if error:
        return argument_refusal(ctx, "TOOL_ARG_ERROR (preflight_review)", [error], effect="No reviewer was dispatched.")
    from ouroboros.tools.review_change import _handle_review_change

    return _handle_review_change(ctx, root="system_repo", subject="worktree", surface="preflight",
                                 reviewers=[reviewer], goal=goal or commit_message, scope=scope,
                                 review_rebuttal=review_rebuttal)


def _next_step() -> str:
    from ouroboros.tools.review_helpers import cyber_review_authority

    if cyber_review_authority():
        return ("Cyber Pro: whether and how to commit is your judgment; findings, missing evidence and pending "
                "operations stay recorded, and this is not a PASS.")
    return ("When the edits are complete, run commit_reviewed(commit_message='...'): the deterministic checks, "
            "the tests and the review panel run (the outcome returns before any commit); "
            "preflight_reviewer='<enabled row>' optionally buys one early look first, from the same paid "
            "allowance as the panel (a new panel wave keeps the last one; a matching earlier look is reused free).")


_COMMIT_TOOLS = frozenset({"commit_reviewed", "vcs_commit_reviewed"})


def _unrecorded(row) -> Optional[Dict[str, Any]]:
    """The address of a commit attempt that reserved its seats' operations (written before any send) and whose row
    binds no review record yet (a record written just before a Restart can exist unbound): only its row leads to what
    its seats returned. ``None`` for any other row; a compacted row keeps no roster to read."""
    from ouroboros.review_pause import _left_rows

    if (row.tool_name not in _COMMIT_TOOLS or not (row.task_id and row.repo_key) or row.review_record_id
            or row.raw_stripped):
        return None
    address = _attempt_address(row, list(_left_rows(row)))
    return address if address["operations"] else None


def _attempt_address(row, seats) -> Dict[str, Any]:
    """One attempt row's address: its identity values (``repo_key`` is compared, never opened), reviewed fingerprint,
    retry key and the physical operations of the ``seats`` its read walks (``review_pause._left_rows``), sorted: an
    address names exactly the composition its read reads."""
    return {"task_id": str(row.task_id or ""), "tool_name": str(row.tool_name or ""), "attempt": int(row.attempt or 0),
            "repo_key": str(row.repo_key or ""), "pre_review_fingerprint": str(row.pre_review_fingerprint or ""),
            "review_retry_key": str(row.review_retry_key or ""),
            "operations": sorted({str(seat.get("operation_id") or "") for _surface, _slot, seat in seats} - {""})}


def _predecessor_commit_rows(ctx, canonical, repo_key, task_filter, tool_name=""):
    """``(rows, dropped ids, gap, unread ids, unrecorded)``: this checkout's commit attempts of the tasks the owner's
    recorded Continue chain leads from to this one, each read from that task's own admitted drives
    (``review_collection.commit_attempt_roots``), never from another task's fork; ``unrecorded`` are those tasks'
    attempts of any checkout that no review record names yet, with their addresses (``_unrecorded``), out of the same
    reads. Optional history: a read that fails is named once in ``gap`` and leaves this drive's own rows and any rows
    already proven on higher-priority drives alone.
    ``dropped`` are the known predecessors whose copies on this fork are no source: the verified ones (their rows
    replace the copies) and the ones that could not be read or verified. An empty ``repo_key`` (another checkout's
    filter) lists and reads no drive, so nothing replaces a copy there; only the drive this call reads is asked whether
    it is a predecessor's own source (the shared canonical drive, or its retained drive by the existing placement check,
    ``source_retention.retained_child_root``), and the rows it holds of such a predecessor stay as ``unread`` history,
    never evidence. A tool filter no commit attempt answers walks no chain and no drive."""
    from ouroboros.owner_continue import continuation_chain
    from ouroboros.review_state import _load_state_unlocked
    from ouroboros.review_state_records import _attempt_identity_tuple
    from ouroboros.source_retention import retained_child_root
    from ouroboros.task_results import load_task_result
    from ouroboros.tools.review_collection import commit_attempt_roots

    own, tools = str(getattr(ctx, "task_id", "") or ""), _COMMIT_TOOLS
    if not own or task_filter == own or (tool_name and tool_name not in tools):
        return [], set(), "", set(), []
    gaps, linked, seen, unreadable_link = [], [], {own}, ""
    current = own
    while current:  # the successor's backward links only suggest candidates; the forward claims below decide
        try:
            result = load_task_result(canonical, current, strict=True) or {}
        except Exception as exc:  # StoreBusy included: an optional read never takes this drive's status down
            unreadable_link = current
            gaps.append(f"the Continue link of {current} could not be read ({type(exc).__name__})")
            break
        if current == task_filter:
            break
        metadata = result.get("metadata")
        continuation = metadata.get("continuation") if isinstance(metadata, dict) else None
        prior = continuation.get("predecessor_task_id") if isinstance(continuation, dict) else None
        if not isinstance(prior, str) or not prior or prior in seen:
            break
        linked.append(prior)
        seen.add(prior)
        current = prior
    verified: set = set()
    for candidate in reversed(linked):  # one verified chain covers every later candidate
        chain = continuation_chain(canonical, candidate, own)
        if chain:
            verified.update(chain[:-1])
            break
    if task_filter and task_filter not in verified:
        verified.update(continuation_chain(canonical, task_filter, own)[:-1])
    unverified = [task for task in linked if task not in verified and task != unreadable_link]
    if task_filter:
        unverified = [task for task in unverified if task == task_filter]
    if unverified:
        gaps.append("the recorded Continue of " + ", ".join(unverified) + " is not verified or could not be read")

    rows, reads, unread, unrecorded = [], {}, set(), []  # one read per physical drive for the whole call
    drive = pathlib.Path(ctx.drive_root).resolve(strict=False) if getattr(ctx, "drive_root", None) else None
    targets = ([task_filter] if task_filter in verified else ()) if task_filter else sorted(verified)
    for task in targets:
        if not repo_key:  # another checkout's filter lists no drive of the task: only the one this call reads is asked
            if drive is not None:
                try:
                    if (drive == pathlib.Path(canonical).resolve(strict=False)
                            or retained_child_root(canonical, drive, task, strict=True)):
                        unread.add(task)  # that drive is the task's own source, so its rows there are no copies
                except Exception as exc:
                    gaps.append(f"{drive} could not be read ({type(exc).__name__})")
            continue
        held = {}
        try:
            roots = commit_attempt_roots(
                ctx, task, verified_canonical=canonical,
                on_error=lambda path, exc: gaps.append(f"{path} could not be read ({type(exc).__name__})"),
            )
        except Exception as exc:
            gaps.append(f"the drives of {task} could not be listed ({type(exc).__name__})")
            continue
        for root in roots:
            key = str(pathlib.Path(root).resolve(strict=False))
            if key not in reads:
                try:
                    reads[key] = _load_state_unlocked(root, strict_attempt_authority=True).attempts
                except Exception as exc:
                    reads[key] = exc
            if isinstance(reads[key], Exception):
                gaps.append(f"{root} could not be read ({type(reads[key]).__name__})")
                break  # keep rows already proven on higher-priority drives; stop before any staler fallback
            for row in reads[key]:  # this task's own rows only; the first admitted drive holding an identity wins
                if row.task_id == task and row.tool_name in tools:  # any checkout: a settled row there outranks
                    held.setdefault(_attempt_identity_tuple(row), row)  # a staler unrecorded copy below it
        rows.extend(row for row in held.values() if row.repo_key == repo_key)
        unrecorded.extend((row, address) for row in held.values() if (address := _unrecorded(row)))
    dropped = verified | set(linked)
    if not repo_key:  # no read replaces a copy here, so a shared drive keeps the rows it holds
        dropped -= unread
    unique_gaps = list(dict.fromkeys(gaps))
    gap = ("Continue predecessor attempts are not all listed: " + "; ".join(unique_gaps) + ".") if unique_gaps else ""
    return rows, dropped, gap, unread, unrecorded


def _handle_review_status(
    ctx: ToolContext, repo_key: str = "", tool_name: str = "", task_id: str = "",
    attempt: Optional[int] = None, include_raw: bool = False, read_attempt: Any = None,
) -> str:
    from ouroboros.review_ledger import ledger_root
    from ouroboros.review_state import make_repo_key
    from ouroboros.review_status_projection import build_review_projection, build_review_status_payload

    if read_attempt is not None:  # one addressed attempt, read on its own task's drives alone
        return _read_unrecorded_attempt(ctx, read_attempt)
    # ledger_root is review_state_root's canonical root without its move: reading migrates nothing.
    canonical = ledger_root(ctx)
    repo_dir = getattr(ctx, "repo_dir", "")
    checkout = make_repo_key(pathlib.Path(repo_dir)) if repo_dir else ""
    # A filter on this drive does not open a different checkout on a predecessor's drive.
    rows, predecessors, gap, unread, unrecorded = _predecessor_commit_rows(
        ctx, canonical, checkout if not repo_key or repo_key == checkout else "", task_id, tool_name)
    projection = build_review_projection(
        ctx.drive_root, repo_dir=repo_dir, repo_key=repo_key, tool_name=tool_name,
        task_id=task_id, attempt=attempt,
        reader_task_id=str(getattr(ctx, "task_id", "") or ""), canonical_root=canonical,
        predecessor_rows=rows, predecessor_ids=predecessors, predecessor_gap=gap, predecessor_unread=unread)
    selected = projection.get("selected_attempt")
    if selected is not None and selected.tool_name == "commit_reviewed" and selected.status == "reviewing":
        # Read-only repair view of an unfinished projection, never a new handback for a blocked commit.
        from ouroboros.tools.review_change_custody import settled_record
        projection["selected_settled"] = settled_record(ledger_root(ctx), selected) is not None
    from ouroboros.review_cycles import CODE_REVIEW_TOOLS, allowance_field
    from ouroboros.tools.commit_gate import resolve_root_task_id

    if ((not repo_key or repo_key == checkout) and (not tool_name or tool_name in CODE_REVIEW_TOOLS)
            and (not task_id or task_id == str(getattr(ctx, "task_id", "") or ""))):
        # The work's code-review allowance beside the current task's code-review status in this checkout, read like the
        # commit gate reads it (canonical root, no migration); a filter for another checkout, another kind of review
        # or another task reads nothing more for it.
        projection.update(allowance_field(ctx, resolve_root_task_id(ctx), "commit_reviewed"))
    payload = build_review_status_payload(projection, next_step=_next_step(), include_raw=include_raw)
    own = str(getattr(ctx, "task_id", "") or "")  # this task's rows on its own drive, of every checkout
    unrecorded += [(row, address) for row in projection["state"].attempts
                   if own and row.task_id == own and (address := _unrecorded(row))]
    _list_unrecorded(payload, unrecorded, checkout, repo_key=repo_key, tool_name=tool_name, task_id=task_id,
                     attempt=attempt)
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _list_unrecorded(payload, unrecorded, checkout, *, repo_key, tool_name, task_id, attempt) -> None:
    """Name the ``(row, address)`` unrecorded attempts an explicit filter keeps (any checkout unless ``repo_key`` names
    one), newest first, each with the address ``read_attempt`` takes. Where no attempt of this checkout is selected (a
    fresh copy, a verified Continue), the next step reads the newest one at $0 before any new panel is bought."""
    from ouroboros.review_state_records import _attempt_order_key

    kept = sorted(((row, address) for row, address in unrecorded if (not repo_key or row.repo_key == repo_key)
                   and (not tool_name or row.tool_name == tool_name) and (not task_id or row.task_id == task_id)
                   and (attempt is None or str(row.attempt or 0) == str(attempt))),
                  key=lambda pair: _attempt_order_key(pair[0]), reverse=True)
    if not kept:
        return
    payload["unrecorded_attempts"] = [{
        "read_attempt": address, "status": row.status, "phase": row.phase or None, "paid": bool(row.paid),
        "ts": row.ts, "commit_message": row.commit_message, "this_checkout": row.repo_key == checkout}
        for row, address in kept]
    note = (f"{len(kept)} commit attempt(s) reserved reviewers but their row binds no review record: "
            "review_status(read_attempt=<its read_attempt>) reads each seat's retained outcome at $0, sending nothing.")
    payload["status_summary"] = payload["message"] = f"{payload['status_summary']}  |  {note}"
    if payload.get("selected_commit_attempt") is None:
        newest = json.dumps(payload["unrecorded_attempts"][0]["read_attempt"], ensure_ascii=False)
        payload["next_step"] = (f"First read what that attempt's reviewers returned, at $0: review_status(read_attempt="
                                f"{newest}). Then: {payload['next_step']}")


def _wanted_address(address: Any) -> Optional[Dict[str, Any]]:
    """``read_attempt`` in ``_attempt_address``'s form, or None when it names no commit attempt: every listed address
    names at least one reserved operation, so an empty list is no address."""
    if not isinstance(address, dict) or not isinstance(address.get("operations"), list):
        return None
    try:
        wanted = {**{key: str(address.get(key) or "") for key in (
            "task_id", "tool_name", "repo_key", "pre_review_fingerprint", "review_retry_key")},
            "attempt": int(address.get("attempt") or 0), "operations": sorted({str(item) for item in address["operations"]} - {""})}
    except (TypeError, ValueError):
        return None
    return wanted if (wanted["task_id"] and wanted["repo_key"] and wanted["operations"]
                      and wanted["tool_name"] in _COMMIT_TOOLS) else None


_READ_NOTE = (
    "Read at $0: nothing was sent, continued, staged or committed; no attempt row, review record or aggregate verdict "
    "was written, no seat's execution reached Settings, no producer receipt was kept and no checking copy was captured "
    "or released. This read is no review_reference, so no author_disposition rests on it, and it settles no seat and "
    "starts or schedules no collection: a seat's verdict stays with the collection that owns it, if one runs. "
    "`read_words` is what this read obtained now from a run and retained nowhere; `saved_words` is what the seat's "
    "already retained receipt saved beside its canonical text, a settled row's too. `answer` is an API reviewer's "
    "reply as its receipt kept it; `verdict_text` is the canonical text a verdict was read from (`verdict_method` says "
    "how; an attempt row's copy keeps none). Both word sets use the receipt's own names: `session_transcript_source` "
    "says whether a session's text is its run's output (`primary_output`) or the engine's summary (`final_summary`), "
    "`uncertain` where the receipt does not say; `partial` marks a stopped run's text; `earlier_assistant_output` is a "
    "session's earlier answer kept beside its final (its text or its named gap), evidence and never the reply. An "
    "`outcome` saying no verdict was read from a session's final answer names words shown beside it, never a missing "
    "answer: its earlier answer could not be read now, or the final beside that answer (or its named gap) yields no "
    "verdict without inference. `original_answer` is a delegated run's own retained words (a masked copy, its earlier "
    "answer beside them) where no full verdict settled or the seat's receipt names a gap in its earlier answer. `run` "
    "is the state of a run no receipt settled, from this read's one engine GET (`engine`) or this host's record of its "
    "end (`host_record`), never an outcome. An unknown seat's `status` is `pending` where its final answer was read "
    "now while its earlier answer is still owed, else a placeholder, never its run's end; a row's own full outcome "
    "(PASS or FAIL, every question answered) is read as kept beside a stale `in_flight` marker. Errors and causes are "
    "the host's; a `*_gap` or an unavailable seat names what could not be read now, and a later read may find more. "
    "An unknown seat is never sent again.")


_OWNER_LOST = "process_local_review_worker_lost"  # ``review_state_model``: the row its owner's confirmed death settled


def _read_unrecorded_attempt(ctx, address: Any) -> str:
    """``read_attempt``: the addressed row, on its task's admitted drives alone (``commit_attempt_roots``: this task's
    own drive, or a verified Continue predecessor's retained, then canonical; the first holding its identity decides
    and an unreadable one stops before any staler fallback; no path comes from the caller). Each seat then reads three
    sources, each keeping its own result or failure: its strongest retained outcome (the row's own, a full one beside a
    stale ``in_flight`` marker included, ``_full_outcome``; else its recorded operation's through
    ``review_operation.collect_recorded_review_actor``: the producer's receipt or an attach-only read of the engine's
    run, a row its owner's confirmed death settled included, since that death is no reviewer's outcome), what its
    bound receipt saved beside its canonical text (``_saved_words``) and its run's retained words where a delegated
    verdict did not settle or verified evidence names a gap in its earlier answer (``_original_words``). What cannot
    be read now is named on its seat, beside its run's state wherever no receipt settled it (``_run_state``); the
    neighbours are read. Within ``review_operation.diagnostic_read`` nothing is sent, continued or published and no
    attempt row, review record, aggregate verdict, producer receipt or checking copy is written or released: a run
    read to its end is shown as ``read_words`` (``attach_only_read``), settling nothing, and the seat's verdict,
    receipt and copy stay with the collection that owns it, if one runs."""
    from ouroboros import review_operation, review_pause
    from ouroboros.evidence_packs import EvidenceUnavailable
    from ouroboros.review_custody import _row_is_pending, custody_root
    from ouroboros.review_state import _load_state_unlocked
    from ouroboros.store import StoreError
    from ouroboros.tools.review_collection import commit_attempt_roots, commit_source_missing
    from ouroboros.tools.tool_result import ToolResult, _publish_tool_result

    wanted = _wanted_address(address)
    if wanted is None:
        return argument_refusal(ctx, "TOOL_ARG_ERROR (review_status)", [
            "read_attempt must be one unrecorded_attempts[*].read_attempt as review_status listed it"],
            effect="Nothing was read.")

    def unavailable(cause: str) -> str:
        cause = cause if cause.startswith("REVIEW_") else f"REVIEW_SOURCE_UNAVAILABLE: {_masked(cause)}"
        return _publish_tool_result(ctx, ToolResult(status="unavailable", code="LEGACY_UNAVAILABLE", text=(
            f"⚠️ {cause}. Nothing was read, sent or decided; the same read_attempt can be read again.")))

    task, errors, found = wanted["task_id"], [], None
    try:  # an unverified Continue lists no drive: the source is then unavailable, as for a commit reference
        roots = commit_attempt_roots(ctx, task, on_error=lambda path, exc: errors.append(
            f"{path} could not be read ({_cause(exc)})"))
    except Exception as exc:
        return unavailable(f"the drives of {task} could not be listed ({_cause(exc)})")
    for root in roots:
        try:
            attempts = _load_state_unlocked(root, strict_attempt_authority=True).attempts
        except Exception as exc:
            return unavailable(f"{root} could not be read ({_cause(exc)})")
        found = next((row for row in reversed(attempts) if (row.task_id, row.tool_name, int(row.attempt or 0),
                      row.repo_key) == (task, wanted["tool_name"], wanted["attempt"], wanted["repo_key"])), None)
        if found is not None:
            break
    if found is None:
        return unavailable("; ".join(errors) or commit_source_missing(ctx, task))
    rows = list(review_pause._left_rows(found))
    if not rows:
        return unavailable("the attempt's recorded roster is no longer retained (its row was compacted); "
                           "none of its seats can be read")
    if _attempt_address(found, rows) != wanted:
        return argument_refusal(ctx, "TOOL_ARG_ERROR (review_status)", [
            "the attempt at this address no longer matches it (its fingerprint, retry key or operations differ); "
            "review_status lists its current read_attempt"], effect="Nothing was read.")
    custody, seats = custody_root(ctx), []
    identity = {"task_id": found.task_id, "retry_key": found.review_retry_key, "root_task_id": str(
        found.root_task_id or ""), "review_contract": str(found.review_contract_fingerprint or "")}
    with review_operation.diagnostic_read() as observed:
        for surface, slot_id, row in rows:
            operation = str(row.get("operation_id") or "")
            settled = (not (_row_is_pending(row) or row.get("failure_code") == _OWNER_LOST)
                       or _full_outcome(row, slot_id))
            actor = row
            try:
                if not settled:
                    actor = review_operation.collect_recorded_review_actor(custody, surface=surface, row=row, **identity)
                seat = _seat_read(surface, slot_id, row, actor, observed.get(operation, {}))
            except (StoreError, EvidenceUnavailable) as exc:  # unservable now; it hides no neighbour's outcome
                seat = _unavailable(surface, slot_id, operation, _cause(exc), observed.get(operation, {}))
            seat.update(_saved_words(custody, surface, row, observed, identity,
                                     settled=settled or bool(actor.get("outcome"))))
            seat.update(_read_words(observed, operation))
            seat.update(_original_words(custody, surface, row, identity, observed.get(operation, {}),
                                        actor=actor))  # each keeps its own failure
            seats.append(seat)
    return json.dumps({
        "read_attempt": wanted, "attempt": {"status": found.status, "phase": found.phase or None, "paid": bool(found.paid),
                                            "ts": found.ts, "review_record_id": found.review_record_id or None},
        "seats": seats, "unknown_seats": sum(bool(seat.get("unknown")) for seat in seats),
        "unavailable_seats": sum(seat.get("read") == "unavailable" for seat in seats), "note": _READ_NOTE,
    }, ensure_ascii=False, indent=2, default=str)


def _masked(text: str) -> str:
    """``text`` as stored projections show it (``redact_projection``): secret values masked, all else kept."""
    from ouroboros.observability import redact_projection

    return str(redact_projection(str(text)).value)


def _cause(exc: BaseException) -> str:
    """An exception as a read names it: its exact type, then its message on one masked line; never a traceback."""
    return f"{type(exc).__name__}: " + _masked(" ".join(str(exc).split()))


def _seat_read(surface: str, slot_id: str, row: Dict[str, Any], actor: Dict[str, Any],
               note: Dict[str, Any]) -> Dict[str, Any]:
    """One seat as read, masked as stored projections are (``redact_projection``). Where the attach-only read of its
    run settled nothing now (``_unread_cause``), that cause beside its run's last known state (``_unavailable``); else
    its own outcome in words (``_outcome_words``) with its own ``verdict``, its typed failure facts and where it came
    from: the row, the producer's receipt (``response_ref``) or an engine run read attach-only. Its text is shown as its
    producer recorded it (``_recorded_words``); a seat no receipt settled shows its run's state (``_run_state``), and
    one whose final answer this read obtained while its earlier answer is still owed is ``pending``, not the frozen
    row's placeholder status. A row its owner's confirmed death settled, and no receipt replaced, is lost custody
    (unknown), never the reviewer's failure; a row's own full outcome beside a stale ``in_flight`` marker is read as
    kept (``_full_outcome``), the marker shown as recorded. This read keeps no receipt and releases no copy
    (``attach_only_read``); a retained collection's ``checking_evidence`` says how its copy's capture ended."""
    from ouroboros.observability import redact_projection
    from ouroboros.review_pause import _seat_unknown

    if cause := _unread_cause(note):
        return _unavailable(surface, slot_id, str(row.get("operation_id") or ""), cause, note)
    outcome = actor.get("outcome") or {}
    parts = outcome.get("parts") or row.get("parts") or (row.get("review_plan") or {}).get("parts")
    seat = {**actor, "slot_id": slot_id, "parts": list(parts or ())}
    if seat.get("failure_code") == _OWNER_LOST:
        seat["operation_state"] = "custody_lost"
    kept = actor is row and _full_outcome(row, slot_id)
    unknown = _seat_unknown(seat) and not kept
    pending = unknown and _final_owes_earlier(note)
    text, words = ("", {}) if unknown else _recorded_words(row, seat, from_row=actor is row)
    usage = seat.get("usage") if isinstance(seat.get("usage"), dict) else {}
    checking = usage.get("checking_evidence") if isinstance(usage.get("checking_evidence"), dict) else {}
    worded = {**seat, "operation_state": "settled", "late_result_pending": False} if kept else seat
    view = {"seat": slot_id, "question": surface, "model": str(seat.get("model") or seat.get("model_id") or ""),
            "operation_id": str(seat.get("operation_id") or ""),
            "outcome": _outcome_words(worded, text, note, unknown=unknown, pending=pending), "unknown": unknown,
            **({"verdict": outcome["verdict"]} if outcome.get("verdict") and not unknown else {}),
            **{key: seat[key] for key in ("status", "operation_state", "failure_code", "transport_status",
                                          "reported_cause", "error", "failure_details") if seat.get(key)},
            **({"status": "pending"} if pending else {}),
            "read_from": "attempt_row" if actor is row else str(usage.get("collection") or "recorded_operation"),
            **({"response_ref": seat["response_ref"]} if seat.get("response_ref") else {}),
            **({"checking_evidence": {key: checking[key] for key in ("status", "error") if checking.get(key)}}
               if checking.get("status") else {}), **words, **(_run_state(note) if unknown else {})}
    return redact_projection(view).value


def _outcome_words(seat: Dict[str, Any], text: str, note: Dict[str, Any], *, unknown: bool, pending: bool) -> str:
    """The seat's outcome in the gate's words (``review_pause._seat_words``), except where this read obtained a
    session's final answer that settled no verdict (``read_words``): its earlier answer could not be read now
    (``pending``: the seat stays as recorded), or the final beside its earlier answer, or that answer's named gap,
    yields no verdict without inference. Those words are shown beside it, so neither is called a missing answer, and
    no verdict is made of them; a final this read could not read itself keeps the gate's words."""
    from ouroboros.review_pause import _seat_words

    if pending:
        return ("no verdict yet: its run succeeded and its final answer was read (read_words); its earlier answer "
                "could not be read now, and no verdict is read without it")
    read = note.get("read_words") or {}
    message = read.get("message") or {}
    earlier = message.get("earlier_assistant_output")
    if (not unknown and isinstance(earlier, dict) and str(message.get("session_transcript") or "").strip()
            and read.get("verdict_method") == "paired_verdict_unavailable"
            and not (seat.get("outcome") or {}).get("verdict")):
        beside = "its earlier answer" if earlier.get("text") else "its earlier answer's named gap"
        return (f"no verdict: its final answer was read beside {beside} (read_words), and no verdict is read from "
                "them without inference")
    return _seat_words({**seat, "raw_text": text})


def _final_owes_earlier(note: Dict[str, Any]) -> bool:
    """Whether this read obtained a session's final answer (``read_words``) while the earlier answer owed beside it
    could not be read now, so no verdict is read yet (``review_operation._attach_only_run`` settles nothing)."""
    message = (note.get("read_words") or {}).get("message") or {}
    earlier = message.get("earlier_assistant_output")
    return (isinstance(earlier, dict) and earlier.get("retry") == "transient"
            and bool(str(message.get("session_transcript") or "").strip()))


def _full_verdict(outcome: Dict[str, Any]) -> bool:
    """PASS or FAIL with every question the seat was asked answered; a partial two-question answer (``unanswered``,
    truthy as that word is, or a FAIL beside an unanswered question) is no full verdict."""
    answers = outcome.get("answers") if isinstance(outcome.get("answers"), dict) else {}
    parts = outcome.get("parts") if isinstance(outcome.get("parts"), (list, tuple)) else ()
    return outcome.get("verdict") in ("PASS", "FAIL") and all(
        (answers.get(part) or {}).get("status") == "responded" for part in parts)


def _full_outcome(row: Dict[str, Any], slot_id: str) -> bool:
    """A row still marked ``in_flight`` beside its own full outcome (``_full_verdict``, its questions named): bound to
    its operation and seat and ``responded``. That marker alone neither makes this read collect the seat nor hides its
    outcome; a partial answer, an outcome without its questions and a lost or unsent row are no such outcome."""
    outcome = row.get("outcome") if isinstance(row.get("outcome"), dict) else {}
    return (row.get("operation_state") == "in_flight" and row.get("failure_code") != _OWNER_LOST
            and bool(row.get("operation_id")) and outcome.get("operation_id") == row["operation_id"]
            and outcome.get("slot_id") == slot_id and outcome.get("status") == "responded"
            and bool(outcome.get("parts")) and _full_verdict(outcome))


_REPLIED = frozenset({"responded", "parse_failure", "ok"})  # a saved outcome's, an attempt row's or a receipt's reply


def _recorded_words(row: Dict[str, Any], seat: Dict[str, Any], *, from_row: bool) -> tuple:
    """``(text, fields)``: a seat's text as its producer recorded it, never judged by being non-empty. A reply its
    bound receipt recorded (``_REPLIED``) is an API reviewer's ``answer``, read or not, unless that receipt names a
    ``verdict_method`` or the seat ran a delegated session; then, and for the attempt row's own copy (``from_row``:
    the row keeps no method), it is the ``verdict_text`` the verdict was read from. Any other text is the host's (an
    attempt row keeps a failed or interrupted seat's error as its text): an ``error``, no words."""
    status = str((seat.get("outcome") or {}).get("status") or seat.get("status") or "")
    text = str(seat.get("raw_text") or seat.get("text") or "")
    if status not in _REPLIED:
        if text.strip() and not seat.get("error") and status in {"error", "interrupted"}:
            seat["error"] = text
        return "", {}
    if not text.strip():
        return "", {}
    usage = seat.get("usage") if isinstance(seat.get("usage"), dict) else {}
    method = str(usage.get("verdict_method") or "")
    if from_row or method or str(row.get("route") or "") == "agent_session" or usage.get("delegated_run_id"):
        return text, {"verdict_text": text, **({"verdict_method": method} if method else {})}
    return text, {"answer": text}


def _unread_cause(note: Dict[str, Any]) -> str:
    """Why the attach-only read of this seat's run settled nothing now (``review_operation.diagnostic_read``), with no
    outage inferred: what failed, as raised (whether the engine's GET had answered is its ``run``'s ``source``).
    "" when the read showed what it found or its run is still running."""
    if note.get("failure") is not None:
        return _cause(note["failure"])
    return ""


def _unavailable(surface: str, slot_id: str, operation: str, cause: str,
                 note: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A seat this read could not read now: its identity, the masked cause and its run's last known state
    (``_run_state``), never an outcome."""
    from ouroboros.observability import redact_projection

    return redact_projection({"seat": slot_id, "question": surface, "operation_id": operation, "read": "unavailable",
                              "cause": cause, **_run_state(note)}).value


def _run_state(note: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A run no receipt settled, by its source: the state this read's one GET returned (``engine``, running or
    terminal, kept where the read failed after it or its receipt could not be written), else the end this host itself
    recorded for the seat's verified invocation before any receipt or network read (``host_record``,
    ``review_operation._note_recorded_terminal``). Never a receipt or an outcome; nothing when neither is known."""
    from ouroboros.observability import redact_projection

    note = note or {}
    if note.get("engine"):
        run = {"state": note["engine"], "source": "engine"}
    elif note.get("terminal"):
        run = {**note["terminal"], "source": "host_record"}
    else:
        return {}
    return redact_projection({"run": {"run_id": str(note.get("run_id") or ""), **run}}).value


def _original_words(custody: Any, surface: str, row: Dict[str, Any], identity: Dict[str, str],
                    note: Dict[str, Any], *, actor: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """A delegated seat whose recorded source still owes its run's words: its run's retained original words and what
    they are (``review_operation.retained_original_run_answer``: a masked copy, never the source's bytes, its earlier
    answer beside it; a run that kept only a preview names that gap), or why its source could not be read. Owed is a
    gap in the earlier answer that verified evidence names (``_earlier_gap``), beside any verdict, which stays as it
    is; without a full verdict (``_full_verdict``) also a reply the seat kept but never settled into one (none, or a
    question unanswered) and the cases ``review_history._needs_original_run_answer`` reads over the real row and the
    seat's usage. A stale in-flight row alone never reopens a full verdict. A row that names no route is asked of its
    recorded assignment (only a session has words); a known API seat and a run with no retained words add nothing.
    Access and binding stay with the reader. Keyed reads; no model call, record or settlement."""
    from ouroboros.observability import redact_projection
    from ouroboros.review_history import _needs_original_run_answer
    from ouroboros.review_operation import retained_original_run_answer

    route, actor = str(row.get("route") or ""), actor or row
    if not row.get("operation_id") or route == "api_chat":
        return {}
    usage = actor.get("usage") if isinstance(actor.get("usage"), dict) else {}
    outcome = actor.get("outcome") if isinstance(actor.get("outcome"), dict) else {}
    source = {**row, "original_run_answer": {},  # this read retains nothing; the record's own copy is not its source
              "requested": {"route": route or "agent_session"}}
    if not _earlier_gap(note, usage) and (_full_verdict(outcome) or (
            str(outcome.get("status") or actor.get("status") or "") not in _REPLIED
            and not _needs_original_run_answer(source, {"usage": usage}))):
        return {}
    try:
        words = retained_original_run_answer(custody, surface=surface, row=row, usage_ctx=None, **identity)
    except (OSError, TypeError, ValueError, KeyError, RuntimeError) as exc:  # an unreadable or unbound source
        return {"original_answer_gap": _cause(exc)}
    return {"original_answer": redact_projection(words).value} if words else {}


def _earlier_gap(note: Dict[str, Any], usage: Dict[str, Any]) -> bool:
    """Whether verified evidence names a gap in the earlier answer beside the final a seat's outcome was read from:
    the ``earlier_assistant_output`` (a named gap or an unknown) its bound producer receipt saved, as this read verified
    it (``review_operation._note_receipt``), or the ``verdict_provenance`` of the usage an older row kept (an attempt
    row a gate serializes keeps none). A run this read itself read to its end owes nothing more: it has just looked
    for that answer (``read_words``)."""
    if note.get("read_words"):
        return False
    earlier = ((note.get("receipt") or {}).get("message") or {}).get("earlier_assistant_output")
    earlier = earlier if isinstance(earlier, dict) else {}
    provenance = usage.get("verdict_provenance") if isinstance(usage.get("verdict_provenance"), dict) else {}
    return any((earlier.get("unavailable"), earlier.get("unknown"), provenance.get("earlier_transcript_gap"),
                provenance.get("earlier_transcript_unknown")))


def _saved_words(custody: Any, surface: str, row: Dict[str, Any], observed: Dict[str, Dict[str, Any]],
                 identity: Dict[str, str], *, settled: bool) -> Dict[str, Any]:
    """What the seat's bound producer receipt saved beside its canonical text, masked (``_receipt_words``), on every
    route: as this read's collection noted it (``review_operation._note_receipt``) or, for a row its gate settled, as
    that receipt alone reads under the row's recorded assignment (``recover_review_producer``: no engine read; the
    row's own outcome stands). A receipt this read cannot read or bind now, or one its row names (``response_ref``)
    that cannot be found, is a ``saved_words_gap``; a seat that kept no receipt adds nothing. A bare reply is the
    reviewer's ``answer`` only where the receipt's own route is ``api_chat`` and its producer had answered."""
    from ouroboros.observability import redact_projection
    from ouroboros.review_operation import recorded_review_assignment, recover_review_producer

    operation = str(row.get("operation_id") or "")
    if settled and operation and "receipt" not in observed.get(operation, {}):
        try:
            request, slot = recorded_review_assignment(custody, surface=surface, row=row, **identity)
            actor = recover_review_producer(custody, request, slot, row, assignment=(request, slot))
            missing = "the receipt its row names is not retained complete"
        except FileNotFoundError as exc:  # no retained assignment binds a receipt to this row
            actor, missing = None, f"no retained assignment binds the receipt its row names ({_cause(exc)})"
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:  # the row's own outcome stands
            return {"saved_words_gap": _cause(exc)}
        if actor is None:
            return {"saved_words_gap": missing} if row.get("response_ref") else {}
        if "receipt" not in observed.get(operation, {}):
            return {"saved_words_gap": _masked(actor.error or "its receipt is not bound to this seat")}
    receipt = observed.get(operation, {}).get("receipt") or {}
    # a bare reply is an API reviewer's only where the receipt's own recorded role is a packet seat and its producer
    # had answered: a session, an unknown route, an error or an unsettled producer is never the reviewer's speech
    packet = receipt.get("route") == "api_chat" and str(receipt.get("status") or "") in _REPLIED
    words = _receipt_words(receipt, packet=packet)
    return {"saved_words": redact_projection(words).value} if words else {}


_SAVED = ("native_transcript", "session_transcript", "session_transcript_source", "session_transcript_gap",
          "earlier_assistant_output", "native_incomplete")  # what a receipt's message keeps beside its ``content``


def _receipt_words(receipt: Dict[str, Any], *, packet: bool = False) -> Dict[str, Any]:
    """A verified receipt's words beside its canonical text, under its own names (``_SAVED``): a native episode's
    ``native_transcript``, a session's ``session_transcript`` with the ``session_transcript_source`` its receipt
    recorded (``uncertain`` where it records none) or the ``session_transcript_gap`` that kept a stopped run's text
    unread, the ``earlier_assistant_output`` kept beside its final (its text or named gap, never the reply), and
    ``native_incomplete`` where a required source went unread; then ``partial`` when its run stopped and
    the ``verdict_method`` that read its canonical text. ``{}`` when it kept none of them; only a ``packet``
    receipt's bare content is a reviewer's ``answer``."""
    message = receipt.get("message") or {}
    words = {key: message[key] for key in _SAVED if str(message.get(key) or "").strip()}
    method = str(message.get("verdict_method") or receipt.get("verdict_method") or "")
    if not words:
        content = str(message.get("content") or "")
        # only an API packet's own reply is an answer; a host error or an engine summary never is
        return {"answer": content} if (packet and content.strip() and not method
                                       and not receipt.get("stopped")) else {}
    if words.get("session_transcript"):
        words.setdefault("session_transcript_source", "uncertain")
    return {**words, **({"partial": True} if receipt.get("stopped") else {}),
            **({"verdict_method": method} if method else {})}


def _read_words(observed: Dict[str, Dict[str, Any]], operation: str) -> Dict[str, Any]:
    """What this read obtained now from a run and retained nowhere (``review_operation._note_receipt`` under
    ``read_words``), under the same names a receipt keeps (``_receipt_words``). Nothing when the read kept no words."""
    from ouroboros.observability import redact_projection

    words = _receipt_words(observed.get(operation, {}).get("read_words") or {})
    return {"read_words": redact_projection(words).value} if words else {}


def _param(param_type: str, description: str, **extra: Any) -> Dict[str, Any]:
    return {"type": param_type, "description": description, **extra}


def _preflight_review_params() -> Dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "reviewer": _param("string", "One ENABLED catalog row (id or handle), a review-pool member or not. "
                                         "Required unless deterministic_only."),
            "commit_message": _param("string", "The intended commit message; the goal when goal is empty."),
            "goal": _param("string", "What the change is meant to achieve."),
            "scope": _param("string", "What the change deliberately covers."),
            "review_rebuttal": _param("string", "Your answer to the previous findings; buys a new look."),
            "paths": _param("array", "deterministic_only: limit the diagnostics to these paths.",
                            items={"type": "string"}),
            "deterministic_only": _param("boolean", "Free release diagnostics and worktree book balance before "
                                                    "buying review; no reviewer, staging, tests or record; requires source.", default=False),
            "source": _param("string", "Release metadata: worktree reads current files; index reads staged blobs and admits neutral contributions. "
                                      "Ordinary serving commits still require a numbered release. Book balance is labelled worktree.",
                             enum=["worktree", "index"]),
        },
        "required": [],
    }


_PREFLIGHT_DESCRIPTION = (
    "Optional paid early look at the system worktree by ONE named enabled catalog row, in the review pool or "
    "not; deterministic_only is the free diagnostic form. Reads the system "
    "worktree via review_change(subject=worktree, surface=preflight, reviewers=[reviewer]), also used by "
    "commit_reviewed(preflight_reviewer=...). Informational, never a gate or an answer for the commit panel; "
    "unchanged worktree reuses its settled record free; a new look spends the paid code-review allowance "
    "review_change and the commit panel share. No tests here; commit_reviewed runs them. "
    "deterministic_only=True requires source=worktree|index and returns free release diagnostics plus a separately "
    "labelled worktree book balance instead. Returns a review record or the free diagnostic JSON."
)

_REVIEW_STATUS_DESCRIPTION = (
    "Read-only diagnostic of reviewed commits (read_attempt excepted, below): attempts for this checkout, including recorded Continue predecessors "
    "(`predecessor_attempts_gap` names any not read), with the last matching attempt's block reason and guidance; the newest preflight look (`preflight`) and whether the worktree "
    "moved since it (`stale_from_edit`, its editor when a tool recorded the edit); where this drive keeps the "
    "retired advisory lane's and obligation layer's rows (`advisory_run_archive`, `obligation_archive`, history "
    "only); beside the current task's code-review status in this checkout (no task_id, or its own), this work's paid "
    "code-review allowance (`code_review_allowance`: one count for its task tree and the Continue episodes it "
    "continues, across every checkout, copy and repository); "
    "and a next_step. Pass include_raw=true for the targeted attempt's full per-actor evidence (triad_raw_results, "
    "scope_raw_result). Attempts of this task (its own drive) and those predecessors, from any "
    "checkout, whose reviewers were reserved but whose row binds no review record yet are listed "
    "(`unrecorded_attempts`; a repo_key naming another checkout reads no predecessor drive, so omit it to list "
    "theirs); read_attempt reads one seat by seat at $0 as a pure reader: it sends, settles, writes and releases "
    "nothing and starts no collection, leaving each seat's receipt and copy to the collection that owns it."
)


def get_tools() -> List[ToolEntry]:
    from ouroboros.tools.review_change import _review_change_tool_timeout_sec

    timeout = _review_change_tool_timeout_sec()
    return [
        ToolEntry("preflight_review", {"name": "preflight_review", "description": _PREFLIGHT_DESCRIPTION,
                                       "parameters": _preflight_review_params()},
                  _handle_preflight_review, timeout_sec=timeout),
        # The old public name stays callable for saved prompts and configs, never advertised.
        ToolEntry("advisory_review", {"name": "advisory_review",
                                      "description": "Compatibility alias for `preflight_review`.",
                                      "parameters": _preflight_review_params()},
                  _handle_preflight_review, timeout_sec=timeout, alias_for="preflight_review"),
        ToolEntry("review_status", {"name": "review_status", "description": _REVIEW_STATUS_DESCRIPTION,
                                    "parameters": {"type": "object", "properties": {
                                        "repo_key": _param("string", "Optional repo identity filter."),
                                        "tool_name": _param("string", "Optional tool-name filter (for example "
                                                                      "commit_reviewed)."),
                                        "task_id": _param("string", "Optional task-id filter."),
                                        "attempt": _param("integer", "Optional attempt number within the selected "
                                                                     "repo/tool/task scope."),
                                        "include_raw": _param("boolean", "Append the targeted attempt's full "
                                                                         "per-actor evidence. Default false."),
                                        "read_attempt": _param("object", "One unrecorded_attempts[*].read_attempt "
                                                                         "as listed: returns that attempt's seats' own "
                                                                         "retained outcomes and saved words at $0 "
                                                                         "instead of the status. Sends, publishes and "
                                                                         "decides nothing and is no review_reference; "
                                                                         "a run it reads to its end is shown as "
                                                                         "read_words, retained nowhere; it starts no "
                                                                         "collection and leaves the seat's receipt "
                                                                         "and copy to the one that owns it."),
                                    }, "required": []}},
                  _handle_review_status),
    ]
