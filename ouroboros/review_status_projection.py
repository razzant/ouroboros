"""Commit-review status projection over the durable review-state records.

Boundary: this leaf reads ``review_state`` records (commit attempts and the stale marker; the
retired advisory lane's and obligation layer's archives only by their address) and renders the semantic
read-model plus the human-facing ``review_status`` payload and one-line message; of the ledger it reads only the one
wave record a selected change, result or skill attempt links (``wave_record``). It knows nothing
about other evidence and must never import ``ouroboros.review_evidence`` — the
dependency runs the other way, which keeps the module a leaf. It also owns the read-only join of a split-drive task's
canonically held ``review_change`` attempts that ``review_evidence`` shares; ``review_status`` widens that join to the
result and skill attempts the same root keeps.
"""

from __future__ import annotations

import pathlib
from typing import Any, Dict, List, Tuple

from ouroboros.utils import truncate_review_artifact


def build_review_projection(
    drive_root: Any,
    *,
    repo_dir: Any = None,
    repo_key: str = "",
    tool_name: str = "",
    task_id: str = "",
    attempt: int | None = None,
    reader_task_id: str = "",
    canonical_root: Any = None,
    predecessor_rows: Any = (),
    predecessor_ids: Any = (),
    predecessor_gap: str = "",
    predecessor_unread: Any = (),
) -> Dict[str, Any]:
    """Build the semantic read-model shared by review_status-style renderers.

    ``task_id`` is a record FILTER; ``reader_task_id`` is the calling task, the
    only identity the stale-marker attribution may be relative to, and the one
    whose change, result and skill rows ``canonical_root`` holds: they join this drive's
    rows before any filter, so every filter reads the drive's own view. The
    retired advisory lane's rows are only named where they are kept
    (``advisory_run_archive``), never read as freshness, guidance or debt.
    """
    from ouroboros.review_state import load_state, make_repo_key

    drive_root_path = pathlib.Path(drive_root)
    repo_dir_path = pathlib.Path(repo_dir) if repo_dir else None
    state = load_state(drive_root_path)
    state.attempts, canonical_unreadable = with_canonical_change_attempts(
        state.attempts, canonical_root, drive_root_path, reader_task_id, tools=WAVE_RECORD_TOOLS)
    if predecessor_rows or predecessor_ids:
        state.attempts = _with_predecessor_attempts(state.attempts, predecessor_rows, predecessor_ids)
    checkout_key = make_repo_key(repo_dir_path) if repo_dir_path is not None else None
    repo_filter = repo_key or checkout_key
    tool_filter = tool_name or None
    task_filter = task_id or None
    attempts = state.filter_attempts(
        repo_key=repo_filter,
        tool_name=tool_filter,
        task_id=task_filter,
        attempt=attempt,
    )
    selected_attempt = attempts[-1] if attempts else (
        None if (repo_filter or tool_filter or task_filter or attempt is not None) else state.latest_attempt()
    )
    # Predecessor history that could not be read, or that this filter does not read (``predecessor_unread``): another
    # task's row on this drive is then a historical local row, never authorized evidence, so it offers no continuation
    # reference.
    held = {id(row) for row in predecessor_rows}
    unproven = bool(selected_attempt is not None and id(selected_attempt) not in held
                    and selected_attempt.task_id != reader_task_id
                    and (predecessor_gap or selected_attempt.task_id in predecessor_unread))
    # Without a preflight look nothing is fresh or stale: a stale marker no look precedes
    # was written by the retired advisory lane and stays history in the file (owner decision).
    stale_from_edit, effective_status, stale_ts, stale_reason = False, "none", None, None
    # The look is read where the ledger lives (the canonical root), the markers on this drive.
    matching_checkout = repo_dir_path if repo_filter == checkout_key else None
    # ``marker`` invalidated this checkout's look, never another scope's newer one.
    look, marker = _preflight_look(state, pathlib.Path(canonical_root or drive_root_path), matching_checkout,
                                   repo_filter or "")
    if look is not None:
        # The author's preflight is the checkout's look (D5-002): a
        # marker written before the look does not stale it; a worktree that moved
        # since the look does, with the editor named when a mutation was recorded.
        stale_from_edit = bool(look["stale_from_edit"])
        effective_status = "unknown" if look.get("unreadable") else "stale" if stale_from_edit else "fresh"
        if look.get("freshness_gap") and not stale_from_edit:
            effective_status = "unknown"
        stale_ts = marker["ts"] if marker else ("now (worktree moved)" if look["tree_moved"] else None)
        stale_reason = marker["reason"] if marker else (_TREE_MOVED_REASON if look["tree_moved"] else None)
    try:
        from ouroboros.utils import read_json_dict

        advisory_overrides = read_json_dict(drive_root_path / "state" / "advisory_overrides.json") or {}
    except Exception:
        advisory_overrides = {}
    wave_facts, wave_reader = ({}, {}) if unproven else _wave_record(
        selected_attempt, pathlib.Path(canonical_root or drive_root_path), reader_task_id)
    return {
        "state": state,
        "filters": {
            "repo_key": repo_filter,
            "tool_name": tool_filter,
            "task_id": task_filter,
            "attempt": attempt,
        },
        "attempts": attempts,
        "selected_attempt": selected_attempt,
        "effective_status": effective_status,
        "stale_from_edit": stale_from_edit,
        "stale_from_edit_ts": stale_ts,
        "stale_reason": stale_reason,
        # Attribution of the marker only; stale_from_edit/freshness above never read it.
        **state.stale_marker_provenance(reader_task_id, marker=marker),
        "preflight": look,
        "advisory_overrides": advisory_overrides,
        "canonical_attempts_unreadable": canonical_unreadable,
        "predecessor_attempts_gap": str(predecessor_gap or ""),
        "predecessor_row_unproven": unproven,
        "advisory_run_archive": _advisory_run_archive(state, drive_root_path),
        "obligation_archive": _obligation_archive(state, drive_root_path),
        "wave_record": wave_facts,
        "wave_reader": wave_reader,
    }


_ARCHIVE_NOTE = (
    "The retired advisory pre-review lane, kept as recorded: `advisory_runs` and the commit_readiness_debts "
    "it minted (source advisory_review with a readiness_warning:advisory: fingerprint, and advisory_stale "
    "copies of the stale marker). History only, never current freshness, guidance or debt, as is a stale "
    "marker no preflight look precedes. Read it with read_file(path=<path>, start_char/max_chars) or, "
    "on your own drive, query_data(op='json', kind='advisory_review', select='advisory_runs')."
)


def _retired_debts(state: Any) -> Tuple[List[Any], List[Any]]:
    """The stored debt rows as ``(the retired advisory lane's, the obligation layer's)``."""
    from ouroboros.review_state_records import _is_archived_advisory_debt

    debts = (getattr(state, "retired_review_rows", None) or {}).get("commit_readiness_debts")
    debts = debts if isinstance(debts, list) else []
    advisory = [row for row in debts if _is_archived_advisory_debt(row)]
    return advisory, [row for row in debts if not _is_archived_advisory_debt(row)]


def _advisory_run_archive(state: Any, drive_root: pathlib.Path) -> Dict[str, Any]:
    """Where this store keeps the retired advisory lane's rows and the debts they minted
    (owner decision: archive only); ``{}`` when it keeps none. ``path`` is the file this
    projection read, so a split child's own drive is never mistaken for another root."""
    from ouroboros.review_state import _STATE_RELPATH

    advisory_debts = _retired_debts(state)[0]
    if not state.advisory_runs and not advisory_debts:
        return {}
    return {"path": str(drive_root.resolve(strict=False) / _STATE_RELPATH), "advisory_runs": len(state.advisory_runs),
            "advisory_debts": len(advisory_debts), "note": _ARCHIVE_NOTE}


_OBLIGATION_ARCHIVE_NOTE = (
    "Rows the retired obligation layer stored, kept as recorded: history only, never current work. This "
    "checkout's open ones show in the Review Continuity section until a commit lands in it; the findings they "
    "came from stay in their review records. Read them with read_file(path=<path>, start_char/max_chars) or, on "
    "your own drive, query_data(op='json', kind='advisory_review', select='open_obligations')."
)


def _obligation_archive(state: Any, drive_root: pathlib.Path) -> Dict[str, Any]:
    """Where this store keeps what the retired obligation layer stored, counted as stored (the retired advisory
    lane's debts stay in ``advisory_run_archive``); ``{}`` when it keeps none."""
    from ouroboros.review_state import _STATE_RELPATH

    obligations = (getattr(state, "retired_review_rows", None) or {}).get("open_obligations")
    obligations = obligations if isinstance(obligations, list) else []
    debts = _retired_debts(state)[1]
    if not obligations and not debts:
        return {}
    return {"path": str(drive_root.resolve(strict=False) / _STATE_RELPATH), "open_obligations": len(obligations),
            "commit_readiness_debts": len(debts), "note": _OBLIGATION_ARCHIVE_NOTE}


# The rows whose record the canonical root keeps (``review_change_custody.review_state_root``), and every row a Continue
# predecessor's own drives lend ``review_status`` (``preflight_review._predecessor_attempt_rows``).
WAVE_RECORD_TOOLS = frozenset({"review_change", "review_result", "review_skill"})
PREDECESSOR_TOOLS = WAVE_RECORD_TOOLS | {"commit_reviewed", "vcs_commit_reviewed"}
_WAVE_RECORD_NOTE = (
    "The wave record's own reduction of its seats, read once by the record id this attempt row holds. The attempt's "
    "status and block_reason say what happened to the attempt (an owner process that died, for one); a verdict here "
    "is the record's, never the attempt's, and is shown only when the record settled. Reading it grants no Continue, "
    "collection or new review.")


def _wave_seat_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    """Each seat once, in the ledger's own words: an answer arrived; open (``seat_open``); never dispatched (a refusal or
    an unsent wave); lost with its worker (an owner's proven death, no producer outcome kept); outcome unknown (lost
    custody, never sent again); ended without a usable answer."""
    from ouroboros import review_ledger as ledger

    counts = dict.fromkeys(("answered", "open", "not_dispatched", "worker_lost", "outcome_unknown", "no_answer"), 0)
    for seat in rows:
        key = ("answered" if str(seat.get("status") or "") in ledger.ANSWERED_STATUSES
               else "open" if ledger.seat_open(seat)
               else "not_dispatched" if ledger.row_verdict(seat) == ledger.VERDICT_NOT_DISPATCHED
               else "worker_lost" if seat.get("failure_code") == "process_local_review_worker_lost"
               else "outcome_unknown" if seat.get("operation_state") == "custody_lost" or seat.get("late_result_pending")
               else "no_answer")
        counts[key] += 1
    return counts


def _wave_record(attempt: Any, ledger_root: pathlib.Path,
                 reader_task_id: str) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """The selected change, result or skill attempt's wave record as public ``review_status`` facts: its state, its seats
    counted apart and, once settled, its recorded aggregate; beside them the $0 read of that record its own reader
    admits (``_wave_reader``). One bounded local read of the record the row already links
    (``review_ledger.load_record``), under no lock: no scan, collection, send or remote read. Read for the attempt's own
    task and for its recorded Continue chain, the readers ``review_change`` and ``skill_review`` already let read it by
    reference (``owner_continue.recorded_continuation``, as ``review_collection.continued_review_author``); another task
    is told only that it is not read. An unreadable record is named apart from a missing one; neither, nor an unread
    one, offers a read. ``({}, {})`` when the selected row is no such attempt or links no record."""
    record_id = str(getattr(attempt, "review_record_id", "") or "")
    if attempt is None or not record_id or str(getattr(attempt, "tool_name", "") or "") not in WAVE_RECORD_TOOLS:
        return {}, {}
    owner = str(getattr(attempt, "task_id", "") or "")
    try:
        from ouroboros.owner_continue import recorded_continuation

        readable = bool(owner) and (owner == reader_task_id or (
            bool(reader_task_id) and recorded_continuation(ledger_root, owner, reader_task_id)))
    except Exception as exc:
        return {"record_id": record_id, "not_read": f"its Continue chain could not be read ({type(exc).__name__})"}, {}
    if not readable:
        return {"not_read": "another task's wave; only that task and its recorded Continue chain read its record"}, {}
    from ouroboros import review_ledger as ledger

    try:
        record = ledger.load_record(ledger_root, record_id)
    except (OSError, ValueError) as exc:
        return {"record_id": record_id, "unreadable": f"{type(exc).__name__}: {exc}"}, {}
    if record is None or str(record.get("task_id") or "") != owner:
        return {"record_id": record_id, "missing": "no record of this task's wave is kept under this id"}, {}
    settled = record.get("state") == ledger.STATE_SETTLED
    return {"record_id": record_id, "state": str(record.get("state") or ""), "revision": ledger.record_revision(record),
            "aggregate": str((record.get("verdict") or {}).get("aggregate") or "") or None if settled else None,
            "seats": _wave_seat_counts([row for row in record.get("rows") or () if isinstance(row, dict)]),
            "note": _WAVE_RECORD_NOTE}, _wave_reader(record)


def _wave_reader(record: Dict[str, Any]) -> Dict[str, Any]:
    """The read-only door of one wave record the reader may read, in the shape ``review_waiting`` redirects with: a
    skill record whose subject keeps its skill and reviewed bytes to ``skill_review`` with its exact content hash
    (``review_waiting.skill_review_read_args``); every other change, result or skill record (an older skill record kept
    without its digest included) to ``review_change`` with the record's reference
    (``review_collection.reference_for``). Both read the record at $0 for its task and its recorded Continue chain;
    neither continues another task's seats nor starts a review."""
    from ouroboros.review_waiting import skill_review_read_args
    from ouroboros.tools.review_collection import reference_for

    arguments = skill_review_read_args(record) if record.get("surface") == "skill" else {}
    if arguments:
        return {"tool": "skill_review", "arguments": arguments}
    return {"tool": "review_change", "arguments": {"review_reference": reference_for(record), "read": True}}


def _with_predecessor_attempts(attempts: List[Any], rows: Any, dropped_ids: Any) -> List[Any]:
    """``attempts`` with the Continue predecessors' commit and wave rows read from their own drives. The fork's copy of
    a known predecessor (read, or named in the gap) is no source and is dropped; every other local row stays. The whole
    is in the same order contract as every merged projection (``_attempt_order_key``)."""
    from ouroboros.review_state_records import _attempt_identity_tuple, _attempt_order_key

    held = {_attempt_identity_tuple(row) for row in rows}
    kept = [row for row in attempts if _attempt_identity_tuple(row) not in held and not (
        row.task_id in dropped_ids and row.tool_name in PREDECESSOR_TOOLS)]
    return sorted([*kept, *rows], key=_attempt_order_key)


def with_canonical_change_attempts(attempts: List[Any], canonical_root: Any, drive_root: Any,
                                   task_id: str, *, tools: Any = ("review_change",)) -> Tuple[List[Any], str]:
    """``attempts`` (this task's drive rows) plus the ``review_change`` rows its canonical
    root holds for it (``review_change_custody.review_state_root``), and why that root
    could not be read ("" when it was). The canonical row wins an identity both roots
    hold (a move interrupted between its two saves). Reading moves nothing; an
    unreadable canonical state is named, never read as no rows. ``tools`` widens the
    join to the other wave rows that root keeps (``review_result``, ``review_skill``);
    only ``review_status`` passes it, so commit evidence keeps reading change rows alone."""
    if not canonical_root or not task_id or (
            pathlib.Path(canonical_root).resolve() == pathlib.Path(drive_root).resolve()):
        return attempts, ""
    from ouroboros.review_state import _STATE_RELPATH, _load_state_unlocked
    from ouroboros.review_state_records import _attempt_identity_tuple, _attempt_order_key

    try:
        state = _load_state_unlocked(pathlib.Path(canonical_root), strict_attempt_authority=True)
    except (OSError, TypeError, ValueError) as exc:
        return attempts, f"{pathlib.Path(canonical_root) / _STATE_RELPATH} unreadable ({type(exc).__name__}: {exc})"
    wanted = frozenset(tools)
    owned = [row for row in state.filter_attempts(task_id=task_id) if row.tool_name in wanted]
    held = {_attempt_identity_tuple(row) for row in owned}
    return (sorted([*(row for row in attempts if _attempt_identity_tuple(row) not in held), *owned],
                   key=_attempt_order_key) if owned else attempts), ""


_TREE_MOVED_REASON = "The worktree no longer matches the tree the preflight read."


def _preflight_look(state: Any, ledger_root: pathlib.Path, repo_dir: pathlib.Path | None,
                    repo_key: str) -> Tuple[Dict[str, Any] | None, Dict[str, str]]:
    """The checkout's newest preflight look (a ``surface=preflight`` ledger record that
    answered, ``review_state.current_look``) and the marker that staled it (``{}`` when none
    did). The worktree moved since the look by the stale marker a recorded mutation wrote
    after its input was read (``review_state.look_marker``), or, for a ``worktree`` look, by
    the live tree against the tree it read. An ``index`` or ``base..head`` look read another
    tree, so a live worktree that differs from it shows no movement and leaves freshness
    unknown. ``None`` when the checkout has no look; a tree that cannot be read leaves
    freshness unknown unless a marker establishes an edit. A look that
    cannot be read is named (``unreadable``), never read as no look: the checkout's
    marker still speaks. A later wave that was refused, is still open or answered
    nothing is no look and leaves the last answered one in place."""
    try:
        from ouroboros.review_state import current_look, look_marker, look_time

        record = current_look(ledger_root, repo_key)
    except Exception as exc:
        marker = state.stale_marker(repo_key)
        return {"unreadable": f"{type(exc).__name__}: {exc}", "marked": bool(marker), "tree_moved": False,
                "stale_from_edit": bool(marker)}, marker
    if not record:
        return None, {}
    subject = record.get("subject") or {}
    recorded_tree, kind = str(subject.get("tree_sha") or ""), str(subject.get("kind") or "")
    current_tree = ""
    if repo_dir is not None and recorded_tree:
        try:
            from supervisor.update_candidate import worktree_snapshot_tree

            current_tree, _error = worktree_snapshot_tree("HEAD", cwd=str(repo_dir))
        except Exception:
            current_tree = ""
    marker, gap = look_marker(state, repo_key, record)
    marker = {} if gap else marker  # an undated look no marker postdates: unknown, never stale by an earlier edit
    if not (recorded_tree and current_tree):
        gap = gap or "worktree comparison unavailable"
    differs = bool(current_tree and current_tree != recorded_tree)
    tree_moved = differs and kind == "worktree"
    if differs and not tree_moved:
        gap = gap or (f"the live worktree is not the {kind} tree this look read" if kind else
                      "the live worktree is not the tree this look read, whose kind is not recorded")
    rows = [row for row in (record.get("rows") or []) if isinstance(row, dict)]
    return {
        "record_id": str(record.get("record_id") or ""),
        "ts": look_time(record),
        **({"freshness_gap": gap} if gap else {}),
        "state": str(record.get("state") or ""),
        "aggregate": str((record.get("verdict") or {}).get("aggregate") or ""),
        "reviewer": str(rows[0].get("seat_id") or "") if rows else "",
        "tree_sha": recorded_tree[:12],
        "marked": bool(marker),
        "tree_moved": tree_moved,
        "stale_from_edit": bool(marker) or tree_moved,
    }, marker


def build_review_status_payload(projection: Dict[str, Any], *, next_step: str, include_raw: bool = False) -> Dict[str, Any]:
    selected_attempt = projection.get("selected_attempt")
    payload: Dict[str, Any] = {
        "latest_advisory_status": projection["effective_status"],
        "stale_from_edit": projection["stale_from_edit"],
        "stale_from_edit_ts": projection["stale_from_edit_ts"],
        "stale_reason": projection["stale_reason"],
        **{key: projection.get(key, "") for key in ("stale_task_id", "stale_attribution", "stale_repo_key")},
        "preflight": projection.get("preflight"),
        "filters": projection["filters"],
        "attempts": [_review_status_attempt_to_dict(item) for item in reversed(projection.get("attempts") or [])],
        "selected_commit_attempt": _review_status_attempt_payload(selected_attempt),
        "status_summary": _review_status_message(projection),
        "next_step": next_step,
    }
    # A bound settled record (``selected_settled``, read by the caller) offers the same reference before a consumer
    # repairs the row's own projection; this read-only diagnostic writes nothing. Only a commit attempt offers the
    # commit door; a change, result or skill attempt offers only the read of its wave record that was read here.
    settled = bool(projection.get("selected_settled"))
    wave_tool = selected_attempt is not None and str(selected_attempt.tool_name or "") in WAVE_RECORD_TOOLS
    if wave_tool:
        reader = projection.get("wave_reader") or {}
        if reader:
            payload["review_reference"] = dict(reader["arguments"]["review_reference"])
            payload["wave_reader"] = reader
            payload["next_step"] = (
                f"Read this wave's record at $0 with {reader['tool']} and these exact arguments (wave_reader). Reading "
                "grants no Continue of another task's seats and starts no review; independent checks still apply.")
        else:
            why = ("wave_record names why" if projection.get("wave_record") else
                   "its task's Continue history is not proven here" if projection.get("predecessor_row_unproven") else
                   "the row links no wave record")
            payload["next_step"] = (
                f"This {_attempt_kind(selected_attempt)}'s wave record is not read here ({why}), so this status offers "
                "no reference or next review; read the original review's tool result if it is retained.")
    elif selected_attempt is None and (wanted := str(projection["filters"].get("tool_name") or "")) in WAVE_RECORD_TOOLS:
        # A lookup of one wave kind answers for that kind: no commit door and no other author's row stands in for it.
        why = (" (predecessor_attempts_gap names what was not listed)" if projection.get("predecessor_attempts_gap")
               else " (canonical_attempts_unreadable names what was not read)"
               if projection.get("canonical_attempts_unreadable") else "")
        payload["next_step"] = (
            f"No readable {wanted} record for these filters on this request{why}, so this status offers no reference "
            "or next review; read the original review's tool result if it is retained.")
    elif selected_attempt is not None and not projection.get("predecessor_row_unproven") and (
            selected_attempt.tool_name in {"commit_reviewed", "vcs_commit_reviewed"}) and (
            settled or selected_attempt.phase in {"review_only", "late_wait"}):
        from ouroboros.review_records import review_outcome_received

        received = settled or review_outcome_received(
            [*selected_attempt.triad_raw_results, selected_attempt.scope_raw_result],
            findings=[*selected_attempt.critical_findings, *selected_attempt.advisory_findings],
            terminal=selected_attempt.phase == "review_only" and selected_attempt.status == "reviewed",
        )
        if received:
            payload["review_reference"] = {"surface": "commit", **{key: getattr(selected_attempt, key) for key in
                ("repo_key", "task_id", "tool_name", "attempt", "pre_review_fingerprint", "review_record_id")}}
            payload["next_step"] = ("Read the returned findings. You may revise and request another permitted review, stop, or collect the whole outcome at $0 "
                "with commit_reviewed, this review_reference and no author_disposition. Collection can also send a previously chosen continuation "
                "that never started; that start can incur cost. The review_reference that call returns, with an "
                "explicit author_disposition/rationale, commits the current bytes of the paths it reviewed (or the paths you name) without a new "
                "panel. Independent checks still apply.")
    if projection.get("canonical_attempts_unreadable"):
        payload["canonical_attempts_unreadable"] = projection["canonical_attempts_unreadable"]
    if projection.get("predecessor_attempts_gap"):
        payload["predecessor_attempts_gap"] = projection["predecessor_attempts_gap"]
    for key in ("advisory_run_archive", "obligation_archive", "code_review_allowance", "wave_record"):  # when present
        if projection.get(key):
            payload[key] = projection[key]
    payload["message"] = payload["status_summary"]
    # Persistent advisory-enforcement visibility (BIBLE P3 loud-advisory bound):
    # how many blocking-grade signals advisory enforcement waved through.
    overrides = projection.get("advisory_overrides")
    if isinstance(overrides, dict) and overrides.get("count"):
        payload["advisory_overrides_count"] = int(overrides.get("count") or 0)
        payload["advisory_overrides_recent"] = list(overrides.get("recent") or [])
    if include_raw and selected_attempt is not None:
        payload["raw_evidence"] = {
            "attempt_ts": selected_attempt.ts,
            "attempt_number": int(selected_attempt.attempt or 0) or None,
            "tool_name": selected_attempt.tool_name or None,
            "triad_raw_results": list(selected_attempt.triad_raw_results or []),
            "scope_raw_result": dict(selected_attempt.scope_raw_result or {}),
        }
    return payload


def _review_status_attempt_payload(ca: Any) -> Dict[str, Any] | None:
    if ca is None:
        return None
    data = {
        key: getattr(ca, key) or None
        for key in ("block_reason", "repo_key", "tool_name", "task_id", "phase", "fingerprint_status")
    }
    data.update({
        "status": ca.status,
        "commit_message": ca.commit_message,
        "ts": ca.ts,
        "duration_sec": round(ca.duration_sec, 1),
        "block_details_preview": truncate_review_artifact(ca.block_details, limit=300) if ca.block_details else None,
        "attempt": int(ca.attempt or 0) or None,
        "blocked": bool(ca.blocked),
        "late_result_pending": bool(ca.late_result_pending),
        "critical_findings": len(ca.critical_findings or []),
        "advisory_findings": len(ca.advisory_findings or []),
        "readiness_warnings": list(ca.readiness_warnings or []),
        "pre_review_fingerprint": ca.pre_review_fingerprint[:12] or None,
        "post_review_fingerprint": ca.post_review_fingerprint[:12] or None,
        "degraded_reasons": list(ca.degraded_reasons or []),
        # Max-Review-Cycles accounting facts (Q16 auditability): the typed
        # block class, the dispatch-paid fact, and the identities the free
        # refusal/replay decisions key on.
        "block_class": str(getattr(ca, "block_class", "") or "") or None,
        "paid": bool(getattr(ca, "paid", False)),
        "rebuttal_sha256": str(getattr(ca, "rebuttal_sha256", "") or "")[:12] or None,
        "review_contract_fingerprint": str(getattr(ca, "review_contract_fingerprint", "") or "")[:12] or None,
        "root_task_id": str(getattr(ca, "root_task_id", "") or "") or None,
        **_review_status_actor_summary(ca),
    })
    return data


def _review_status_attempt_to_dict(item: Any) -> Dict[str, Any]:
    data = _review_status_attempt_payload(item) or {}
    data.pop("commit_message", None)
    data.pop("block_details_preview", None)
    data["ts"] = item.ts
    return data


def _review_status_actor_summary(attempt: Any) -> Dict[str, Any]:
    from ouroboros.review_records import TYPED_FAILURE_FACT_KEYS

    def actor(row):
        return {key: row[key] for key in ("slot_id", "model_id", "status", *TYPED_FAILURE_FACT_KEYS,
                                          "response_ref") if key in row}

    scope_raw = getattr(attempt, "scope_raw_result", None) or {}
    return {
        "triad_actors": [
            actor(r)
            for r in (getattr(attempt, "triad_raw_results", None) or [])
        ],
        "scope_actor": (
            actor(scope_raw)
            if scope_raw.get("status") else None
        ),
    }


def _buyer_gone(attempt: Any) -> bool:
    """Whether the process that bought ``attempt``'s review is proven gone: no live worker of it will settle it."""
    from ouroboros.review_operation import attempt_owner_controller, controller_state

    owner = attempt_owner_controller(attempt)
    return owner is not None and controller_state(owner) == "dead"


def _attempt_kind(attempt: Any) -> str:
    """What kind of attempt this row is, in the words the status line uses."""
    return {"review_result": "result review", "review_skill": "skill review",
            "review_change": "change review"}.get(str(getattr(attempt, "tool_name", "") or ""), "commit attempt")


def _attempt_records_reviewer_evidence(attempt: Any) -> bool:
    """Whether this attempt's own row records a reviewer operation, a wave record or retry evidence.

    Only what the row holds counts: the actor rows a reviewer operation wrote, the ledger record
    of its wave (``review_record_id``) and the key a retry wrote (``review_retry_key``). What the row
    does NOT hold is no fact about the attempt's fate — it only means this record cannot confirm one.
    """
    if getattr(attempt, "triad_raw_results", None):
        return True
    scope = getattr(attempt, "scope_raw_result", None)
    if isinstance(scope, dict) and scope:
        return True
    if str(getattr(attempt, "review_record_id", "") or ""):
        return True
    if str(getattr(attempt, "review_retry_key", "") or ""):
        return True
    return False


def _spent_allowance_words(attempt: Any, projection: Dict[str, Any]) -> str:
    """A recorded exhaustion, in the past tense and in its own kind's words: a result or skill row keeps its own count
    and never points to the code allowance. Present guidance only when the code allowance this status carries is
    spent now (an unlimited or raised cap shows what is left instead)."""
    if getattr(attempt, "tool_name", "") in ("review_result", "review_skill"):
        return ("The paid allowance of this kind of review was spent when this attempt was refused "
                "(OUROBOROS_REVIEW_MAX_CYCLES; it keeps its own count).")
    spent = ("The paid code-review allowance was spent when this attempt was refused (OUROBOROS_REVIEW_MAX_CYCLES; one "
             "allowance per work, across its checkouts, copies, repositories and Continue episodes).")
    fact = projection.get("code_review_allowance") or {}
    if not fact:
        return spent
    remaining = fact.get("remaining")
    if remaining == 0:
        return (f"{spent} It is spent now (code_review_allowance): decide whether what was reviewed is enough: finish, "
                "or land with a plain statement of what was not reviewed.")
    bound = "at most " if fact.get("floor") and isinstance(remaining, int) else ""
    return f"{spent} code_review_allowance now: remaining {bound}{remaining}."


def _review_status_message(projection: Dict[str, Any]) -> str:
    ca = projection.get("selected_attempt")
    current = f"Current advisory: {projection['effective_status']}"
    if ca and ca.status in ("blocked", "failed"):
        from ouroboros.review_ledger import NOT_PERFORMED_PHRASES

        counts_only = "The commit gate counts only a PASS/FAIL answer"
        reason_map = {
            "no_advisory": "Held by the retired advisory gate (history); commits no longer wait for a preflight.",
            "pool_empty": ("Review NOT_PERFORMED (history): no row was marked Reviewer; an empty review pool "
                           "now reviews on the Main model alone, so retrying the commit runs that review."),
            "coupling_not_performed": (
                f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['coupling_not_performed']}. {counts_only}; "
                "retry the commit or configure a retrieving reviewer seat (Settings → Agents, a Reviewer row that reads the work itself)."),
            "change_unanswered": (
                f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['change_unanswered']}. {counts_only}; "
                "retry the commit — each seat's error is recorded in the attempt."),
            "no_counted_reviewers": (
                f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['no_counted_reviewers']}."),
            "review_late_result_pending": (
                f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['review_late_result_pending']}; no verdict is counted yet. "
                + ("The process that bought it ended, so it does not land by itself while this task runs: re-issue the commit with its "
                   "review_reference to collect what its reviewers recorded at $0; a seat without a recorded outcome "
                   "stays unknown." if _buyer_gone(ca) else
                   "The pending result settles into the ledger when it lands; retry the commit afterwards.")),
            "result_unanswered": (
                f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['result_unanswered']}. A result review counts only a "
                "PASS/FAIL answer; each seat's error is recorded in the attempt."),
            "skill_unanswered": (
                f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['skill_unanswered']}. A skill review counts only a "
                "PASS/FAIL answer; each seat's error is recorded in the attempt, and the skill stays pending."),
            "critical_findings": "Reviewers found critical issues. Repair or rebut (review_rebuttal) the findings listed, then re-run commit_reviewed.",
            "review_quorum": "Not enough reviewers answered; the recorded seat causes follow below.",
            "infra_failure": "Infrastructure failure. Check block_details.",
            "scope_blocked": "Scope reviewer blocked the commit. Address scope review findings.",
            "preflight": "A deterministic preflight check failed (release metadata, syntax or staged companions). See block_details.",
            "tests_preflight_blocked": "The tests preflight failed before review. Fix the failures in block_details.",
            "revalidation_failed": "The staged diff changed after review. Re-run the review.",
            "fingerprint_unavailable": "The staged diff could not be fingerprinted. Fix git diff and retry.",
            "overlap_guard": "Another reviewed attempt is still active. Wait or expire it before retrying.",
            "attempt_cap_reached": "The same staged diff was review-blocked repeatedly. Change the diff or rebut via review_rebuttal.",
            "identical_diff_refused": "This exact staged diff was already review-blocked. Change the diff or supply a NEW review_rebuttal (identical bytes are never re-reviewed for pay).",
            "review_cycles_exhausted": _spent_allowance_words(ca, projection),
            "review_subject_binding_mismatch": "The reviewed managed subject is not the tree this commit would write. Re-stage the intended candidate and retry so review and commit describe the same tree.",
        }
        label = "BLOCKED" if ca.status == "blocked" else "FAILED"
        what = {"review_result": "result review", "review_skill": "skill review"}.get(getattr(ca, "tool_name", ""), "commit")
        if what == "result review":  # a result is revised and delivered again, never committed
            reason_map.update(
                critical_findings="Reviewers found critical issues in the result. Revise it or answer the findings, then deliver again.",
                review_late_result_pending=(
                    f"Review NOT_PERFORMED: {NOT_PERFORMED_PHRASES['review_late_result_pending']}; no verdict is counted yet. "
                    "The next delivery of the same result collects it at $0."))
        current = (
            f"Last {what} {label} ({ca.block_reason or 'unclassified'}): "
            f"{reason_map.get(ca.block_reason, ca.block_reason or 'unknown')}"
            f"  |  {current}"
        )
        if ca.block_reason == "review_quorum":
            from ouroboros.review_records import review_failure_summary
            current += "\n" + "\n".join(review_failure_summary(row) for row in (ca.triad_raw_results or [])
                                         if row.get("status") != "responded")
    elif ca and ca.status == "reviewing" and not _attempt_records_reviewer_evidence(ca):
        # An open row is not a running panel. The row says the attempt reached the review phase and stopped
        # there: without a recorded reviewer operation, wave record or retry evidence it cannot confirm that a
        # panel was dispatched or sent, and what its preparation and its outcome became stays unknown.
        current = (f"Last {_attempt_kind(ca)}: its row is marked reviewing, but the record holds no reviewer "
                   "operation, no wave record and no retry evidence — it does not confirm that a review panel was "
                   "dispatched or sent, and the attempt's preparation and its outcome may still be unknown."
                   f"  |  {current}")
    if projection.get("canonical_attempts_unreadable"):
        current = (f"{current}  |  This task's canonically held review_change attempts are not listed: "
                   f"{projection['canonical_attempts_unreadable']}")
    if projection.get("predecessor_attempts_gap"):
        current = f"{current}  |  {projection['predecessor_attempts_gap']}"
    if aggregate := (projection.get("wave_record") or {}).get("aggregate"):  # the record's verdict, apart from the row's
        current = f"{current}  |  Its wave record settled {aggregate} (wave_record)."
    return current
