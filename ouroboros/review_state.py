"""Durable advisory/review state with full compact atomic encoding.
Shallow mappings retain raw evidence and normalization. Conditional saves strictly
load and prepare under lock; only equal payloads skip replacement. Acquisition
failures retain platform causes without changing timeout or stale-lock policy.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
import time
from datetime import datetime
from typing import Any, Callable, Dict, Iterable, List, Optional

from ouroboros.utils import (
    path_for_prose,
    write_text_atomic,
    truncate_review_artifact as _truncate_review_artifact,
    truncate_review_artifact as _truncate_review_reason,
)
from ouroboros.platform_layer import acquire_exclusive_file_lock, release_exclusive_file_lock

log = logging.getLogger(__name__)

_STATE_RELPATH = "state/advisory_review.json"
_LOCK_RELPATH = "locks/advisory_review.lock"
# What the retired obligation layer stored, in its saved order; kept as an archive under these keys and written back
# unchanged right after the attempts.
RETIRED_REVIEW_KEYS = ("open_obligations", "next_obligation_seq", "commit_readiness_debts",
                       "next_commit_readiness_debt_seq")
_RETIRED_DEFAULTS = {"open_obligations": [], "next_obligation_seq": 1, "commit_readiness_debts": [],
                     "next_commit_readiness_debt_seq": 1}


def _malformed_roster_row(surface: str) -> Dict[str, Any]:
    from ouroboros.review_dispatch import slot_id_for_row

    prefix = "custody_lost_scope_slot" if surface == "scope_review" else "custody_lost_slot"
    return {
        "slot_id": slot_id_for_row(0, prefix=prefix),
        "status": "error",
        "error": "durable review roster container is malformed",
        "operation_state": "custody_lost",
        "late_result_pending": True,
    }


def _commit_attempt_from_dict(d: Dict[str, Any]) -> CommitAttemptRecord:
    ts = str(d.get("ts", ""))
    status = str(d.get("status", "failed"))
    raw_triad = d.get("triad_raw_results")
    raw_scope = d.get("scope_raw_result")
    return CommitAttemptRecord(
        **{key: str(d.get(key, default)) for key, default in _ATTEMPT_STR_DEFAULTS.items()},
        ts=ts,
        status=status,
        duration_sec=float(d.get("duration_sec", 0.0)),
        critical_findings=list(d.get("critical_findings") or []),
        attempt=_coerce_int(d.get("attempt", 0)),
        phase=str(d.get("phase", infer_review_phase(status, str(d.get("block_reason", ""))))),
        blocked=bool(d.get("blocked", status == "blocked")),
        advisory_findings=_normalize_findings(d.get("advisory_findings") or []),
        obligation_ids=[str(x) for x in (d.get("obligation_ids") or [])],
        readiness_warnings=[str(x) for x in (d.get("readiness_warnings") or [])],
        late_result_pending=bool(d.get("late_result_pending", False)),
        degraded_reasons=[str(x) for x in (d.get("degraded_reasons") or [])],
        started_ts=str(d.get("started_ts", ts)),
        updated_ts=str(d.get("updated_ts", ts)),
        finished_ts=str(d.get("finished_ts", ts if status in ("blocked", "failed", "succeeded") else "")),
        triad_models=[str(x) for x in (d.get("triad_models") or [])],
        triad_raw_results=(
            list(raw_triad) if isinstance(raw_triad, list)
            else [] if raw_triad is None
            else [_malformed_roster_row("multi_model_review")]
        ),
        scope_raw_result=(
            dict(raw_scope) if isinstance(raw_scope, dict)
            else {} if raw_scope is None
            else {"raw_results": [_malformed_roster_row("scope_review")]}
        ),
        author_disposition=(dict(d.get("author_disposition"))
                            if isinstance(d.get("author_disposition"), dict) else {}),
        review_input=dict(d.get("review_input") or {}),
        adviser_selectors=[str(x) for x in (d.get("adviser_selectors") or [])],
        paid=bool(d.get("paid", False)),
        staging_handback_consumed=bool(d.get("staging_handback_consumed", False)),
        review_owner_pid=_coerce_int(d.get("review_owner_pid", 0)),
        raw_stripped=bool(d.get("raw_stripped", False)),
    )


_ATTEMPT_AUTHORITY_STRING_FIELDS = frozenset({
    "ts", "status", "phase", "started_ts", "updated_ts", "finished_ts",
    "task_id", "repo_key", "tool_name", "review_retry_key", "review_budget_repo_key",
    "review_contract_fingerprint", "block_reason", "review_owner_session_id",
})
_ATTEMPT_AUTHORITY_BOOL_FIELDS = frozenset({
    "blocked", "paid", "late_result_pending", "raw_stripped", "staging_handback_consumed",
})


def _validate_attempt_authority_shape(data: Dict[str, Any]) -> List[Any]:
    """Validate only mutation-authoritative attempt structure.

    Ordinary ``load_state`` remains fail-soft.  A locked read-modify-write must
    instead refuse malformed lifecycle authority before normalization can turn
    it into a different, writable value.  Nested reviewer rosters deliberately
    stay out of this validator: their existing fail-soft ``custody_lost``
    hardening is the recovery contract.
    """
    # The retired advisory lane's rows are a verbatim archive: no row holds authority,
    # so only their container is checked, and every row is saved back unchanged.
    if not isinstance(data.get("advisory_runs", []), list):
        raise ValueError("advisory review runs must be a list")
    raw_attempts = data.get("attempts", [])
    if not isinstance(raw_attempts, list):
        raise ValueError("advisory review attempts must be a list")
    for index, item in enumerate(raw_attempts):
        if not isinstance(item, dict):
            raise ValueError(f"advisory review attempt {index} must be an object")
        for key in _ATTEMPT_AUTHORITY_STRING_FIELDS:
            if key in item and not isinstance(item[key], str):
                raise ValueError(
                    f"advisory review attempt {index} has invalid {key}"
                )
        for key in _ATTEMPT_AUTHORITY_BOOL_FIELDS:
            if key in item and not isinstance(item[key], bool):
                raise ValueError(
                    f"advisory review attempt {index} has invalid {key}"
                )
        if "attempt" in item and (
            not isinstance(item["attempt"], int) or isinstance(item["attempt"], bool)
        ):
            raise ValueError(
                f"advisory review attempt {index} has invalid attempt"
            )
        if "review_owner_pid" in item and (
            not isinstance(item["review_owner_pid"], int)
            or isinstance(item["review_owner_pid"], bool)
            or item["review_owner_pid"] < 0
        ):
            raise ValueError(
                f"advisory review attempt {index} has invalid review_owner_pid"
            )
        if "duration_sec" in item and (
            not isinstance(item["duration_sec"], (int, float))
            or isinstance(item["duration_sec"], bool)
        ):
            raise ValueError(
                f"advisory review attempt {index} has invalid duration_sec"
            )
    return raw_attempts


def _earlier_stale_markers_from(raw: Any) -> Dict[str, Dict[str, Any]]:
    """Displaced stale markers as saved, read as leniently as the newest one; a row without a time is none.
    A checkout's second held marker rides as ``then``, with the newest time dropped after it
    (``dropped_through``); an earlier body reads the first row alone, as it held it."""
    def row_of(saved: Any) -> Dict[str, Any]:
        if not isinstance(saved, dict) or not saved.get("ts"):
            return {}
        then = row_of(saved.get("then"))
        return {**{name: str(saved.get(name) or "") for name in ("ts", "reason", "task_id")},
                **({"dropped_through": str(saved["dropped_through"])} if saved.get("dropped_through") else {}),
                **({"then": then} if then else {})}

    rows = raw if isinstance(raw, dict) else {}
    return {str(key): held for key, row in rows.items() if (held := row_of(row))}


def _load_state_unlocked(
    drive_root: pathlib.Path, *, strict_attempt_authority: bool = False,
    source_snapshot: Optional[List[tuple[str, Any]]] = None,
) -> AdvisoryReviewState:
    path = drive_root / _STATE_RELPATH
    if not path.exists():
        return AdvisoryReviewState()

    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if not isinstance(data, dict):
        if strict_attempt_authority:
            raise ValueError("advisory review state root must be an object")
        return AdvisoryReviewState()
    if source_snapshot is not None:
        source_snapshot.append((raw, data.get("saved_at")))

    raw_attempts = (
        _validate_attempt_authority_shape(data)
        if strict_attempt_authority else data.get("attempts", [])
    )

    advisory_runs = data.get("advisory_runs", [])
    attempts = [_commit_attempt_from_dict(item) for item in (item for item in raw_attempts if isinstance(item, dict))]

    state = AdvisoryReviewState(
        state_version=_coerce_int(data.get("state_version", data.get("schema_version", _STATE_SCHEMA_VERSION))),
        advisory_runs=list(advisory_runs) if isinstance(advisory_runs, list) else [],
        attempts=attempts,
        last_stale_from_edit_ts=str(data.get("last_stale_from_edit_ts", "")),
        last_stale_reason=str(data.get("last_stale_reason", "")),
        last_stale_repo_key=str(data.get("last_stale_repo_key", "")),
        last_stale_task_id=str(data.get("last_stale_task_id", "")),
        earlier_stale_markers=_earlier_stale_markers_from(data.get("earlier_stale_markers")),
        paid_code_waves=[row for row in (data.get("paid_code_waves") if isinstance(data.get("paid_code_waves"), list)
                                         else []) if isinstance(row, dict)],
        # Empty lists and default counters carry nothing; an earlier body reads their absence as empty. A counter
        # past its default is kept with the lists, so a rollback does not number a new obligation like an old one.
        retired_review_rows=({key: data[key] for key in RETIRED_REVIEW_KEYS if key in data}
                             if any(data.get(key) not in (None, default) for key, default in _RETIRED_DEFAULTS.items())
                             else {}),
    )

    state.attempts.sort(key=_attempt_order_key)
    return state


def load_state(drive_root: pathlib.Path) -> AdvisoryReviewState:
    """Load review state, returning empty state on error."""
    try:
        return _load_state_unlocked(drive_root)
    except Exception as e:
        path = drive_root / _STATE_RELPATH
        log.warning("Failed to load advisory review state from %s: %s", path, e)
        return AdvisoryReviewState()


_EVIDENCE_REF_KEYS = frozenset({"retained_in", "sha256", "bytes", "file_count"})


def _project_named_evidence(row: Any) -> Any:
    """Copy a roster row, keeping its inventory only as a ref to the producer payload."""
    ref = row.get("response_ref") if isinstance(row, dict) else None
    usage = row.get("usage") if ref and not (isinstance(ref, str) and not ref.strip()) else None
    evidence = usage.get("checking_evidence") if isinstance(usage, dict) else None
    named = evidence.get("named_evidence") if isinstance(evidence, dict) else None
    already = (isinstance(named, dict) and set(named) == _EVIDENCE_REF_KEYS
               and isinstance(named.get("sha256"), str) and len(named["sha256"]) == 64
               and type(named.get("bytes")) is int and type(named.get("file_count")) is int)
    if not named or already:
        return row
    canonical = json.dumps(named, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
    projected = {"retained_in": ref, "sha256": hashlib.sha256(canonical).hexdigest(),
                 "bytes": len(canonical), "file_count": len(named) if isinstance(named, list) else 0}
    return {**row, "usage": {**usage, "checking_evidence": {**evidence, "named_evidence": projected}}}


def _project_roster(rows: Any) -> Any:
    if not isinstance(rows, list):
        return rows
    projected = [_project_named_evidence(row) for row in rows]
    return rows if all(new is old for new, old in zip(projected, rows)) else projected


def _project_scope(scope: Any) -> Any:
    raw = scope.get("raw_results") if isinstance(scope, dict) else None
    if isinstance(raw, list):
        projected = _project_roster(raw)
        return scope if projected is raw else {**scope, "raw_results": projected}
    return _project_named_evidence(scope) if isinstance(scope, dict) and scope and "raw_results" not in scope else scope


def _project_saved_evidence(attempts: Any) -> None:
    for attempt in attempts if isinstance(attempts, list) else ():
        if not isinstance(attempt, dict):
            continue
        for key, project in (("triad_raw_results", _project_roster), ("scope_raw_result", _project_scope)):
            projected = project(attempt.get(key))
            if projected is not attempt.get(key):
                attempt[key] = projected


def _save_state_unlocked(
    drive_root: pathlib.Path, state: AdvisoryReviewState, *, unchanged_from: tuple[str, Any] | None = None,
) -> None:
    path = drive_root / _STATE_RELPATH
    path.parent.mkdir(parents=True, exist_ok=True)
    # Fill missing additive mappings before shallow encoding; keep legacy author/source bindings.
    for attempt in state.attempts:
        for name in ("author_disposition", "review_input", "adviser_selectors"):
            if not hasattr(attempt, name):
                setattr(attempt, name, [] if name == "adviser_selectors" else {})
    earlier_markers = getattr(state, "earlier_stale_markers", None) or {}
    data: Dict[str, Any] = {
        "state_version": _STATE_SCHEMA_VERSION,
        "schema_version": _STATE_SCHEMA_VERSION,
        "advisory_runs": state.advisory_runs,
        "attempts": [_dataclass_mapping(r) for r in state.attempts],
        # What the retired obligation layer stored, exactly as loaded, where it stood (a ``__new__`` state has none).
        **(getattr(state, "retired_review_rows", None) or {}),
        "last_stale_from_edit_ts": state.last_stale_from_edit_ts,
        "last_stale_reason": state.last_stale_reason,
        "last_stale_repo_key": state.last_stale_repo_key,
        "last_stale_task_id": state.last_stale_task_id,
        # Only once a marker of another scope was displaced: one scope keeps the legacy shape.
        **({"earlier_stale_markers": earlier_markers} if earlier_markers else {}),
        # Only once a wave was noted: every other state file keeps its shape.
        **({"paid_code_waves": waves} if (waves := getattr(state, "paid_code_waves", None)) else {}),
        "saved_at": unchanged_from[1] if unchanged_from is not None else _utc_now(),
    }
    _project_saved_evidence(data.get("attempts"))
    content = json.dumps(
        data, ensure_ascii=False, separators=(",", ":"), default=_dataclass_mapping,
    )
    if unchanged_from is not None:
        # Original text cannot alias normalized rows; JSON keeps True != 1.
        # Legacy formatting/key order may save once; only saved_at is ignored.
        if content == unchanged_from[0]:
            return
        data["saved_at"] = _utc_now()
        content = json.dumps(data, ensure_ascii=False, separators=(",", ":"), default=_dataclass_mapping)
    write_text_atomic(path, content)


def save_state(drive_root: pathlib.Path, state: AdvisoryReviewState) -> None:
    """Persist atomically under the review-state lock; never skip a failed save.
    Acquisition failures raise ReviewStateLockError, a TimeoutError.
    """
    lock_path = drive_root / _LOCK_RELPATH
    outcome: Dict[str, Any] = {}
    lock_fd = acquire_review_state_lock(drive_root, outcome=outcome)
    if lock_fd is None:
        raise ReviewStateLockError(lock_path, outcome)
    try:
        _save_state_unlocked(drive_root, state)
    finally:
        release_review_state_lock(drive_root, lock_fd)


def update_state(
    drive_root: pathlib.Path,
    mutator: Callable[[AdvisoryReviewState], Any], *, lock_timeout_sec: float = 4.0,
) -> Any:
    """Locked RMW; only explicit ReviewStateMutation no-ops can skip a save.

    The complete prepared payload must still equal the strict load. Ordinary mutators always save;
    None still returns the prepared state. ``lock_timeout_sec`` bounds the wait for a busy lock.
    """
    outcome: Dict[str, Any] = {}
    lock_fd = acquire_review_state_lock(drive_root, lock_timeout_sec, outcome=outcome)
    if lock_fd is None:
        raise ReviewStateLockError(drive_root / _LOCK_RELPATH, outcome)
    try:
        source_snapshot: List[tuple[str, Any]] = []
        state = _load_state_unlocked(drive_root, strict_attempt_authority=True, source_snapshot=source_snapshot)
        result = mutator(state)
        if isinstance(result, ReviewStateMutation):
            previous = source_snapshot[0] if not result.changed and source_snapshot else None
            _save_state_unlocked(drive_root, state, unchanged_from=previous)
            result = result.value
        else:
            _save_state_unlocked(drive_root, state)
        return state if result is None else result
    finally:
        release_review_state_lock(drive_root, lock_fd)


def acquire_review_state_lock(
    drive_root: pathlib.Path,
    timeout_sec: float = 4.0,
    stale_sec: float = 90.0,
    *, outcome: Optional[Dict[str, Any]] = None,
) -> Optional[int]:
    lock_path = drive_root / _LOCK_RELPATH
    started = time.monotonic()
    lock_fd = acquire_exclusive_file_lock(
        lock_path, timeout_sec=timeout_sec, stale_sec=stale_sec,
        metadata=f"pid={os.getpid()} ts={_utc_now()}\n", outcome=outcome,
    )
    if outcome is not None:
        outcome.update(elapsed_sec=time.monotonic() - started, timeout_sec=timeout_sec)
    return lock_fd


def release_review_state_lock(drive_root: pathlib.Path, lock_fd: Optional[int]) -> None:
    lock_path = drive_root / _LOCK_RELPATH
    release_exclusive_file_lock(lock_path, lock_fd)


_SNAPSHOT_EXCLUDE_PATHS = frozenset({
    "state/advisory_review.json",
    "state/queue_snapshot.json",
})


def discover_repo_root(path: pathlib.Path) -> pathlib.Path:
    """Return nearest directory containing .git, else resolved input path."""
    resolved = path.resolve()
    current = resolved if resolved.is_dir() else resolved.parent
    while True:
        if (current / ".git").exists():
            return current
        if current.parent == current:
            return resolved if resolved.is_dir() else resolved.parent
        current = current.parent


def make_repo_key(repo_dir: pathlib.Path) -> str:
    return str(discover_repo_root(repo_dir))


def preflight_head_keys(root: str) -> tuple:
    """The checkout heads a preflight look of ``root`` holds: any checkout's, and its own while it is on disk."""
    return ("", make_repo_key(pathlib.Path(root))) if pathlib.Path(root).exists() else ("",)


def compute_snapshot_hash(
    repo_dir: pathlib.Path,
    commit_message: str = "",
    paths: list[str] | None = None,
) -> str:
    """Build a deterministic hash for the current worktree snapshot."""
    if isinstance(paths, list) and len(paths) == 0:
        paths = None

    changed_digests: List[tuple[str, str]] = []

    def _record_digest(relpath: str) -> None:
        relpath = relpath.strip()
        if not relpath or relpath in _SNAPSHOT_EXCLUDE_PATHS:
            return
        file_path = repo_dir / relpath
        try:
            if file_path.is_file():
                digest = hashlib.sha256(file_path.read_bytes()).hexdigest()[:16]
            else:
                digest = "deleted"
        except Exception:
            digest = "unreadable"
        changed_digests.append((relpath, digest))

    if paths is not None:
        for relpath in paths:
            _record_digest(relpath)
    else:
        try:
            from ouroboros.tools.review_helpers import list_changed_paths_from_git_status

            for relpath in list_changed_paths_from_git_status(
                repo_dir,
                include_sources_for_renames=True,
            ):
                _record_digest(relpath)
        except Exception as e:
            log.debug("compute_snapshot_hash: git status failed: %s", e)

    h = hashlib.sha256()
    for relpath, digest in sorted(changed_digests):
        h.update(f"{relpath}:{digest}\n".encode())
    return h.hexdigest()[:32]


def invalidate_advisory_after_mutation(
    drive_root: pathlib.Path,
    *,
    mutation_root: pathlib.Path | None = None,
    changed_paths: Optional[List[str]] = None,
    source_tool: str = "",
    mutating_task_id: str = "",
    ledger_root: Any = None,
) -> None:
    """Mark the checkout's newest preflight look stale after a mutation (CHECKLISTS
    "Finish all edits first", D5-002); an ambiguous repo scope marks every checkout.

    ``mutating_task_id`` attributes the marker to the task whose tool call
    mutated the checkout; a caller without task identity records none (unknown).
    The marker goes to the state on ``drive_root``; the look is read from
    ``ledger_root`` (the canonical root that holds the ledger) when given, else from
    ``drive_root``, as ``stale_marker_status`` reads it. A look that cannot be read is
    unknown, not absent: the mutation is marked anyway (naming this editor) beside
    the checkout's earlier markers, and readers measure them against the look once it
    reads, so neither an edit that look already read returns nor this one is lost.
    A look that kept no input time is held the same way against its record's last write
    (``ts``, the latest its input can have been read): a marker at or after that already
    covers it, so only the first such edit is written.
    The retired advisory lane's archived rows are never touched.
    """
    try:
        changed_paths = [str(p).strip() for p in (changed_paths or []) if str(p).strip()]
        resolved_repo_keys = _resolve_mutation_repo_keys(mutation_root, changed_paths)
        # Exactly one resolved checkout scopes the marker; none or several leave it unscoped.
        repo_key = resolved_repo_keys[0] if len(resolved_repo_keys) == 1 else ""
        reason_ts, unread = _utc_now(), False
        try:
            look = current_look(ledger_root or drive_root, repo_key)
            if look is None:
                return
            look_ts = look_time(look)
            if not look_ts:
                look_ts, unread = str(look.get("ts") or "") or reason_ts, True
        except (OSError, ValueError) as exc:
            log.warning("preflight look unreadable; mutation marked stale anyway: %s", exc)
            look_ts, unread = reason_ts, True
        reason = _build_invalidation_reason(source_tool, mutation_root, changed_paths, resolved_repo_keys)

        def _invalidate_look(state: AdvisoryReviewState) -> ReviewStateMutation:
            changed = state.mark_look_stale(
                look_ts, reason_ts=reason_ts, reason=reason,
                stale_repo_key=repo_key, stale_task_id=mutating_task_id, unread_look=unread,
            )
            return ReviewStateMutation(changed, changed=changed)

        update_state(drive_root, _invalidate_look)
    except Exception as e:
        log.debug("invalidate_advisory_after_mutation failed (non-fatal): %s", e)


def stale_marker_status(state: AdvisoryReviewState, drive_root: pathlib.Path,
                        repo_key: str = "", *, ledger_root: Any = None) -> tuple[Dict[str, str], str]:
    """The stale marker that staled the checkout's newest preflight look (D5-002; ``{}``
    when none did, so its truth is whether one did), and why that look could not be read
    ("" when it could). The look is read from ``ledger_root`` (the canonical root that
    holds the ledger) when given, else from ``drive_root``, whose state holds the markers.

    A marker no look precedes was written by the retired advisory lane: history kept in
    the file (owner decision: archive only), never current freshness. An unreadable look
    is a gap, not an absence: the checkout's marker stays shown and the gap is named.
    A readable look is measured by ``look_marker``.
    An empty ``repo_key`` reads the newest marker's own checkout."""
    key = repo_key or state.last_stale_repo_key
    if not state.stale_marker(key):
        return {}, ""
    try:
        look = current_look(ledger_root or drive_root, key)
    except Exception as exc:  # each caller's own fallback would drop its whole view
        return state.stale_marker(key), f"{type(exc).__name__}: {exc}"
    return look_marker(state, key, look) if look else ({}, "")


_UNDATED_LOOK_REASON = ("This preflight look kept no input time, only when its record was last written; an edit "
                        "recorded before then may have been the first after its input, so no editor is named.")


def look_marker(state: AdvisoryReviewState, repo_key: str, look: Dict[str, Any]) -> tuple[Dict[str, str], str]:
    """The marker that staled the readable ``look`` (``{}`` when none did) and why its freshness is unknown (""
    when known). A look that kept no input time is bounded by its record's last write ``ts``, never dated by it: a
    marker at or after that stales it, naming the editor only when no held marker precedes it; without one its
    freshness is unknown and an earlier marker shows unnamed."""
    if at := look_time(look):
        return state.stale_marker(repo_key, at), ""
    bound = str(look.get("ts") or "")
    after, first = (state.stale_marker(repo_key, bound) if bound else {}), state.stale_marker(repo_key)
    if after and after == first:
        return after, ""
    held = after or first
    return ({**held, "reason": _UNDATED_LOOK_REASON, "task_id": ""} if held else {}), (
        "" if after else "preflight input time not recorded")


def review_participation(record: Dict[str, Any]) -> str:
    """Strongest evidence that any seat received the input, over the whole wave, also readable from a portable merge
    receipt. The verdict reduces the counted seats alone (``reduce_verdict``), so a counted seat refused before launch
    leaves it NOT_DISPATCHED beside an adviser that answered: seats and answer counts speak first. ``answered``: a current
    seat, counted or adviser, holds a readable answer. ``sent``: an operation, current or one a Continue superseded
    (``prior_operations``), proves its send (an observed dispatch, a malformed reply) without one. ``refused``, ``paused``
    and ``prepared`` prove that no operation of any seat was sent (``refused``: the wave's own refusal, or a NOT_DISPATCHED
    aggregate over operations each terminal unsent); an operation whose send is unresolved, like a seat or operation that
    is no readable entry, leaves ``unknown``. Money and totals are no evidence of a send, and a receipt's saved word
    (written by the rule of its day) never outranks an answer count."""
    from ouroboros.review_execution_projection import ledger_seat_for_read
    from ouroboros.review_ledger import ANSWERED_STATUSES, VERDICT_NOT_DISPATCHED

    def unsent_operation(operation: Dict[str, Any]) -> bool:
        return operation.get("status") == "skipped" or "not_dispatched" in (
            str(operation.get("status") or ""), str(operation.get("operation_state") or ""))

    aggregate = (record.get("verdict") or {}).get("aggregate") or record.get("aggregate")
    refusal = bool(record.get("dispatch_refusal"))
    refused = refusal or aggregate == VERDICT_NOT_DISPATCHED
    rows = record.get("rows") or []
    rows = rows if isinstance(rows, (list, tuple)) else [None]
    unsent = 0
    sent = paused = unresolved = False
    for row in rows:
        if not isinstance(row, dict):
            unresolved = True
            continue
        priors = row.get("prior_operations") or ()
        for prior in priors if isinstance(priors, (list, tuple)) else (None,):  # never an answer of this wave, still its send
            if not isinstance(prior, dict):
                unresolved = True
            elif not unsent_operation(prior):
                if prior.get("physical_dispatch_observed") is True or prior.get("status") in {*ANSWERED_STATUSES, "parse_failure"}:
                    sent = True
                else:
                    unresolved = True
        op, status = row.get("operation_state"), row.get("status")
        if op == "pending_dispatch" and row.get("owner_pause_preparing"):
            paused = True
            unsent += 1
        elif unsent_operation(row):
            unsent += 1
        elif op == "pending_dispatch":
            unresolved = unresolved or not refusal  # never launched: proven unsent under the wave's own refusal only
        elif status in ANSWERED_STATUSES:
            return "answered"
        elif ledger_seat_for_read(row).get("physical_dispatch_observed") is True or status == "parse_failure":
            sent = True
        else:
            unresolved = True
    if rows:
        if sent:
            return "sent"
        if unresolved:
            return "unknown"
        if refused:
            return "refused"
        if unsent == len(rows):
            return "paused" if paused else "prepared"
        return "unknown"
    panel = record.get("panel") or {}
    counts = [panel.get(k) for k in ("counted_answers", "adviser_answers")]
    if any(type(n) is int and n > 0 for n in counts):
        return "answered"
    saved = record.get("participation")
    if saved in ("answered", "sent", "paused", "prepared", "refused", "unknown"):
        return saved
    if refused:
        return "refused"
    # Before seats or answer counts were retained, a settled verdict was the evidence of a look.
    if not all(type(n) is int for n in counts) and record.get("state") == "settled" and aggregate in {"PASS", "FAIL"}:
        return "answered"
    return "unknown"


def completed_preflight_look(record: Dict[str, Any]) -> bool:
    """Only a settled, answered wave advances the checkout's look."""
    return record.get("state") == "settled" and review_participation(record) == "answered"


def current_look(ledger_root: Any, repo_key: str = "") -> Optional[Dict[str, Any]]:
    """The checkout's current preflight look, ``None`` when it never had one. ValueError (unknown, never
    absence) when the ledger cannot say, or when its head is a record an earlier writer kept although it
    answered nothing: the look before it is not established."""
    from ouroboros.review_ledger import latest_preflight_record

    look = latest_preflight_record(ledger_root, repo_key=repo_key)
    if look is not None and not completed_preflight_look(look):
        raise ValueError(f"preflight head {look.get('record_id')} answered nothing; the earlier look is not established")
    return look


def replay_look_head(ledger_root: Any, record: Dict[str, Any]) -> None:
    """A free replay of an answered preflight look (its reference collected again, a same-subject reuse) writes no
    record, so it places the look's checkout head as the look's next write would (``review_ledger._places_head``): a
    head write a stop cut off after the record recovers. Only the addressed record and the heads are read under the
    ledger lock (an undated look's segment listing and hot index only where no look of its checkout is known) and
    nothing is written while the head stands; a failure never withholds the answer."""
    from ouroboros.review_ledger import RecordUnchanged, revise_record

    def as_is(_current: Dict[str, Any]) -> None:
        raise RecordUnchanged()

    if record.get("surface") == "preflight":
        try:
            revise_record(ledger_root, str(record.get("record_id") or ""), as_is)
        except Exception:
            log.warning("preflight head not placed on replay of %s", record.get("record_id"), exc_info=True)


def unindexed_answer(ledger_root: Any, look: Dict[str, Any]) -> Optional[bool]:
    """Whether this answered look can recover a head write cut off before its index row.
    A settled hot row proves prior indexing (``False``). Without one, a gap, a full bounded read or a rotation
    may hide that row (``None``). Only the immediately preceding pending revision (no row for a first revision)
    in a complete hot read with no rotation since this write proves the cut (``True``). This proves nothing about
    the absence or order of other looks."""
    from ouroboros.review_ledger import INDEX_MAX_BYTES, STATE_PENDING, STATE_SETTLED, newest_rotation_ts, recent_records

    gaps: set[str] = set()
    rows = recent_records(ledger_root, limit=INDEX_MAX_BYTES, hot_only=True, surface="preflight", gap_reasons=gaps)
    newest = next((row for row in rows if row.get("record_id") == look.get("record_id")), None)
    if (newest or {}).get("state") == STATE_SETTLED:
        return False
    if gaps or len(rows) >= INDEX_MAX_BYTES:
        return None
    written, rotated = _capture_time(look.get("ts")), _capture_time(newest_rotation_ts(ledger_root, gaps))
    if gaps or written is None or (rotated is not None and rotated + 1 > written):  # a segment's name keeps whole seconds
        return None
    newest = newest or {"revision": 0, "state": STATE_PENDING}  # none in the whole hot index: before a first revision
    if newest.get("state") == STATE_PENDING and newest.get("revision") == int(look.get("revision") or 1) - 1:
        return True
    return None


def look_time(look: Optional[Dict[str, Any]]) -> str:
    """When capture of this input began. Older answer and revision timestamps cannot date its contents."""
    return str(((look or {}).get("subject") or {}).get("capture_started_at") or "")


def preflight_input_time(look: Optional[Dict[str, Any]]) -> Optional[float]:
    return _capture_time(look_time(look))


def _capture_time(value: Any) -> Optional[float]:
    raw = str(value or "")
    try:
        stamp = datetime.fromisoformat(raw[:-1] + "+00:00" if raw.endswith("Z") else raw)
    except ValueError:
        return None
    return stamp.timestamp() if stamp.tzinfo is not None else None


def select_preflight_heads(rows: Optional[List[Dict[str, Any]]], load: Callable[[str], Optional[Dict[str, Any]]],
                           saved: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Recover input order from a whole bounded index (newest row first; ``None``: not whole); keep only heads that
    can outrank any unplaced look.

    ``saved`` is an earlier heads file, which followed every write of a look: each look it knew began before the file
    was last ``written``. Where input order is not recoverable its pointer stays, ``unordered`` up to that time. A
    checkout a complete ``saved`` never named still has no look."""
    data: Dict[str, Any] = {"heads": {}, "unordered": {}}
    gaps: List[Optional[float]] = []
    for row in reversed(rows or ()):
        try:
            record = load(row["record_id"])
        except (OSError, ValueError):
            record = None
        if record is not None and not completed_preflight_look(record):
            continue
        if root := ((record or {}).get("subject") or {}).get("root"):
            place_preflight_look(data, preflight_head_keys(str(root)), record or {}, load)
        else:
            gaps.append(_capture_time(row.get("capture_started_at")))
    if rows is not None and not gaps:
        return {**data, "complete": True}

    def outranks_gaps(record_id: str) -> bool:
        at = preflight_input_time(load(record_id))
        return all(at is not None and gap is not None and at > gap for gap in gaps)

    heads = {key: rid for key, rid in data["heads"].items() if key not in data["unordered"] and outranks_gaps(rid)}
    last_written = {key: rid for key, rid in ((saved or {}).get("heads") or {}).items() if key not in heads}
    return {"heads": {**last_written, **heads}, "unordered": dict.fromkeys(last_written, (saved or {}).get("written")),
            "complete": bool((saved or {}).get("complete"))}


def place_preflight_look(data: Dict[str, Any], keys: Iterable[str], look: Dict[str, Any],
                         load: Callable[[str], Optional[Dict[str, Any]]],
                         recovered: Optional[Callable[[], Optional[bool]]] = None) -> bool:
    """Make a newly answered ``look`` the head of ``keys`` where its input is provably the newest.

    A record's own time only bounds when its undated input began, and the record written last need not carry the
    latest one, so ``unordered`` keeps, per checkout, the latest time any of its looks can have begun. An input
    captured after that is the newest; until then no order is guessed and that checkout alone is unknown.

    A ``recovered`` look, whose head write a stop cut off (``review_ledger._places_head``), only takes a checkout (or
    the any-checkout head) that holds no look on complete history, once ``recovered()``, asked only then, proves that
    cut; ``False`` when it takes none. If proof is incomplete (``None``), those keys turn unknown up to the look's
    own time, with no pointer: a later captured input settles them as usual. Every existing, newer or
    unknown head stays exactly, and none on incomplete history stays unknown."""

    def began_by(record: Dict[str, Any]) -> float:
        at = preflight_input_time(record)
        at = _capture_time(record.get("ts")) if at is None else at
        return time.time() if at is None else at  # nothing recorded: no later than this reading

    heads, unordered = data["heads"], data.setdefault("unordered", {})
    if recovered is not None:  # what no pointer names on incomplete history may be newer elsewhere
        keys = [key for key in keys if data.get("complete") and key not in heads and key not in unordered]
        proven = recovered() if keys else False
        if proven is None:  # the answer stands while its head write stays unprovable: unknown, never no look
            unordered.update(dict.fromkeys(keys, began_by(look)))
            return True
        if not proven:
            return False
    at, latest_start = preflight_input_time(look), began_by(look)
    for key in keys:
        previous = heads.get(key)
        if previous != look["record_id"] and (previous or key in unordered):
            try:
                held = (load(previous) if previous else None) or {}
            except (OSError, ValueError):
                held = {}
            placed = key not in unordered and preflight_input_time(held) is not None
            bound = unordered[key] if key in unordered else began_by(held)
            if placed and latest_start <= bound:
                continue  # an older first settlement cannot replace the newest captured input
            if at is not None and at > bound:
                unordered.pop(key, None)
            else:
                unordered[key] = max(bound, latest_start)
        heads[key] = look["record_id"]
    return True


def format_status_section(state: AdvisoryReviewState, repo_dir: Optional[pathlib.Path] = None) -> str:
    """Render historical review state for LLM context. Live freshness is not history:
    ``review_status`` and the Review Continuity line read the stale marker against the look."""
    repo_key = make_repo_key(repo_dir) if repo_dir is not None else None
    attempts = state.filter_attempts(repo_key=repo_key) if repo_key is not None else list(state.attempts)
    last_attempt = state.latest_attempt_for(repo_key=repo_key) if repo_key is not None else state.latest_attempt()

    if last_attempt is None:
        return "## Advisory Pre-Review Status\n\nNo reviewed attempts recorded yet."

    lines = [
        "## Advisory Pre-Review Status",
        "(Historical — run `review_status` for gate-accurate live freshness)",
    ]

    # Cap the historical ledger with EXPLICIT omission notes (the continuation
    # pattern): the full history stays on disk behind `review_status`, but this
    # section rides into EVERY task's context for the repo_key's lifetime, so
    # unbounded rendering grew monotonically with commit activity (~24K chars
    # live at the submarine forensics). P1: disclosed omission — the note names
    # the count and the recovery path; nothing is silently dropped.
    _LEDGER_ATTEMPT_CAP = 5
    _COMMIT_MSG_CAP = 300

    if attempts:
        lines.append("\n### Recent reviewed attempts")
        if len(attempts) > _LEDGER_ATTEMPT_CAP:
            lines.append(
                f"⚠️ OMISSION NOTE: {len(attempts) - _LEDGER_ATTEMPT_CAP} older attempt(s) "
                f"omitted (showing {_LEDGER_ATTEMPT_CAP} most recent; run `review_status` "
                "for the full ledger)."
            )
            attempts = attempts[-_LEDGER_ATTEMPT_CAP:]
        for item in attempts:
            tool = item.tool_name or _DEFAULT_TOOL_NAME
            num = int(item.attempt or 0)
            label = f"{tool}#{num}" if num else tool
            phase = item.phase or "review"
            facts = [f"status={item.status}", f"phase={phase}", f"blocked={'yes' if item.blocked else 'no'}"]
            if item.commit_message:
                facts.append(
                    "commit="
                    + _truncate_review_artifact(str(item.commit_message or ""), limit=_COMMIT_MSG_CAP).replace("\n", " ")
                )
            if item.late_result_pending:
                facts.append("late_result_pending=yes")
            if item.readiness_warnings:
                facts.append(f"warnings={len(item.readiness_warnings)}")
            if item.degraded_reasons:
                facts.append(f"degraded={len(item.degraded_reasons)}")
            lines.append(f"- {label}: {', '.join(facts)}")
            triad_raw = getattr(item, "triad_raw_results", None) or []
            if triad_raw:
                actor_summaries = (f"{r.get('model_id', '?')}={r.get('status', '?')}" for r in triad_raw)
                lines.append(f"    triad_actors: {', '.join(actor_summaries)}")
            scope_raw = getattr(item, "scope_raw_result", None) or {}
            if scope_raw and scope_raw.get("status"):
                lines.append(f"    scope_actor: {scope_raw.get('model_id', '?')}={scope_raw.get('status', '?')}")

    ca = last_attempt
    if ca and ca.status in ("blocked", "failed"):
        icon = "🚫" if ca.status == "blocked" else "❌"
        lines.append(f"\n{icon} **Last commit {ca.status.upper()}** | {ca.ts}")
        lines.append(
            "   Commit: "
            + _truncate_review_artifact(str(ca.commit_message or ""), limit=_COMMIT_MSG_CAP).replace("\n", " ")
        )
        lines.append(f"   Tool: {ca.tool_name or _DEFAULT_TOOL_NAME}")
        if ca.attempt:
            lines.append(f"   Attempt: {ca.attempt}")
        if ca.block_reason:
            lines.append(f"   Reason: {ca.block_reason}")
        if ca.block_details:
            preview = _truncate_review_artifact(ca.block_details, limit=200).replace("\n", " ")
            lines.append(f"   Details: {preview}")
        if ca.duration_sec > 0:
            lines.append(f"   Duration: {ca.duration_sec:.1f}s")
        if ca.readiness_warnings:
            lines.append(f"   Readiness warnings ({len(ca.readiness_warnings)}):")
            for warning in ca.readiness_warnings:
                lines.append(f"     - {_truncate_review_reason(warning, limit=160)}")
        critical_findings = list(ca.critical_findings or [])
        advisory_findings = list(ca.advisory_findings or [])
        if critical_findings:
            _append_finding_lines(lines, critical_findings, "Critical findings")
        elif advisory_findings:
            _append_finding_lines(lines, advisory_findings, "Advisory findings")

    return "\n".join(lines)


def _resolve_mutation_repo_keys(
    mutation_root: pathlib.Path | None,
    changed_paths: List[str],
) -> List[str]:
    base = mutation_root.resolve() if mutation_root is not None else None
    repo_keys: List[str] = []

    def _record(candidate: pathlib.Path) -> None:
        key = make_repo_key(candidate)
        if key and key not in repo_keys:
            repo_keys.append(key)

    if base is not None:
        _record(base)
    for rel_path in changed_paths:
        candidate = pathlib.Path(rel_path)
        if not candidate.is_absolute() and base is not None:
            candidate = (base / rel_path).resolve()
        elif not candidate.is_absolute():
            continue
        _record(candidate if candidate.exists() else candidate.parent)
    return repo_keys


def _build_invalidation_reason(
    source_tool: str,
    mutation_root: pathlib.Path | None,
    changed_paths: List[str],
    repo_keys: List[str],
) -> str:
    tool = source_tool or "mutation"
    repo_hint = ""
    if len(repo_keys) == 1:
        repo_hint = f" repo={repo_keys[0]}"
    elif len(repo_keys) > 1:
        repo_hint = " repo=multiple"
    path_hint = ""
    if changed_paths:  # a POSIX byte name reads as its exact JSON literal: the strict UTF-8 save keeps the marker
        preview = ", ".join(map(path_for_prose, changed_paths[:3]))
        if len(changed_paths) > 3:
            preview += f", +{len(changed_paths) - 3} more"
        path_hint = f" paths={preview}"
    elif mutation_root is not None:
        path_hint = f" root={mutation_root}"
    return f"{tool} mutated the worktree; advisory freshness invalidated.{repo_hint}{path_hint}"


# v7next F2.3a (D06): moved spans live in their owner leaves; re-exported
# here so this facade stays the single import surface for callers and tests.
from ouroboros.review_state_records import (  # noqa: E402, F401 -- intentional public re-exports
    CommitAttemptRecord,
    ReviewStateLockError,
    ReviewStateMutation,
    _ATTEMPT_MERGE_INCOMING_FIRST,
    _ATTEMPT_MERGE_INCOMING_LISTS,
    _ATTEMPT_STR_DEFAULTS,
    _DEFAULT_TOOL_NAME,
    _LEGACY_CURRENT_REPO_KEY,
    _MAX_ATTEMPT_HISTORY,
    _REVIEW_ATTEMPT_GRACE_SEC,
    _REVIEW_ATTEMPT_TTL_SEC,
    _STATE_SCHEMA_VERSION,
    _append_finding_lines,
    _attempt_identity_tuple,
    _attempt_order_key,
    _coerce_int,
    _dataclass_mapping,
    _dedupe_strings,
    _filter_lifecycle_records,
    _filter_repo_scope,
    _is_archived_advisory_debt,
    _merge_attempt,
    _normalize_findings,
    _parse_iso_ts,
    _utc_now,
    infer_review_phase,
)

from ouroboros.review_state_model import (  # noqa: E402, F401 -- intentional public re-exports
    AdvisoryReviewState,
)

from ouroboros.review_state_custody import (  # noqa: E402, F401 -- intentional public re-exports
    ReservedReviewSlotRefused,
    _ACTIVE_REVIEW_OPERATION_STATES,
    _STRIPPED_DETAILS_LIMIT, _STRIPPED_MESSAGE_LIMIT,
    _attempt_has_active_review_custody,
    _attempt_history_evictable,
    _attempt_review_roster_rows,
    _review_roster_row_is_pending,
    _strip_attempt_heavy_payload,
    attempt_counted_seats_closed,
    checkpoint_pending_review_invocation,
    counted_roster_rows,
    late_write_outlived,
    mark_review_attempt_paid,
    settle_completed_round,
    settled_row_outlives,
)
