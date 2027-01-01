"""Record types of the review ledger and the pure rules that shape them.

The commit-attempt record, the retention and TTL bounds it is trimmed to, the
repo-scope filter that keeps a multi-repo ledger honest, the retired advisory
lane's debt predicate, attempt identity/ordering and merging, and the timestamp
helpers. Every rule here is a pure function of its inputs. Extracted from
ouroboros/review_state.py (v7 D06 split, re-cut on the v7next tip);
review_state.py re-exports every name.
"""

from __future__ import annotations

import json
from dataclasses import MISSING, dataclass, field, fields, is_dataclass
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ReviewStateMutation:
    """An opt-in mutation result with an explicit changed-state fact.

    Only audited mutators use this result. False permits a save comparison,
    never a skipped lock/load or omission of load/persistence normalization.
    """

    value: Any
    changed: bool


class ReviewStateLockError(TimeoutError):
    """Keep acquisition facts while preserving callers' TimeoutError contract."""

    def __init__(self, lock_path: Any, outcome: Dict[str, Any]) -> None:
        super().__init__(f"Could not acquire review state lock for {lock_path}")
        self.lock_outcome = dict(outcome)
        self.reported_cause = json.dumps(self.lock_outcome, separators=(",", ":"))


def _dataclass_mapping(value: Any) -> Dict[str, Any]:
    """Let the JSON encoder recurse without dataclasses.asdict's deep copies."""
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: getattr(
                value,
                item.name,
                item.default_factory() if item.default_factory is not MISSING else item.default,
            )
            for item in fields(value)
        }
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _rs():
    """The parent review-state module, read at call time.

    The review-state members stay monkeypatch-addressable at their historical
    ``ouroboros.review_state`` bindings (tests rebind them there), so this leaf
    resolves every such cross-reference through the module at each call instead
    of freezing whatever object a from-import saw at import time.
    """
    from ouroboros import review_state

    return review_state


_STATE_SCHEMA_VERSION = 3


_MAX_ATTEMPT_HISTORY = 50


_DEFAULT_TOOL_NAME = "commit_reviewed"


_LEGACY_CURRENT_REPO_KEY = "__legacy_current_repo__"


_REVIEW_ATTEMPT_TTL_SEC = 1800


_REVIEW_ATTEMPT_GRACE_SEC = 120


_PREPAID_UNSENT = "review_owner_ended_before_paid_start"


def _prepaid_credit_token(row: Dict[str, Any]) -> str:
    """The invocation named by this exact pre-payment checkpoint, not any later start token."""
    token = str(row.get("pending_invocation_id") or "")
    return token if token == row.get("prepaid_credit_checkpoint") else ""


def _filter_repo_scope(records: List[Any], repo_key: str | None) -> List[Any]:
    if repo_key is None:
        return list(records)
    exact_match_exists = any(str(getattr(record, "repo_key", "") or "") == repo_key for record in records)
    return [
        record
        for record in records
        if (str(getattr(record, "repo_key", "") or "") == repo_key)
        or (
            not exact_match_exists
            and str(getattr(record, "repo_key", "") or "") in ("", _LEGACY_CURRENT_REPO_KEY)
        )
    ]


def _is_archived_advisory_debt(row: Any) -> bool:
    """A stored debt row of the retired advisory lane: one minted from an old run's
    readiness warning (``source=advisory_review`` with a ``readiness_warning:advisory:``
    fingerprint) or an ``advisory_stale`` copy of the stale marker, which nothing derives
    any more (the marker is the one freshness fact, read against the preflight look).

    That lane is an archive (owner decision): the row is kept exactly as stored,
    beside what the retired obligation layer stored; ``review_status`` counts it in
    ``advisory_run_archive``.
    """
    if not isinstance(row, dict):
        return False
    fingerprint = str(row.get("fingerprint") or "")
    return fingerprint == "advisory_stale" or (
        row.get("source") == "advisory_review" and fingerprint.startswith("readiness_warning:advisory:"))


_ATTEMPT_STR_DEFAULTS = {"commit_message": "", "snapshot_hash": "", "block_reason": "", "block_details": "", "task_id": "", "repo_key": _LEGACY_CURRENT_REPO_KEY, "tool_name": _DEFAULT_TOOL_NAME, "pre_review_fingerprint": "", "post_review_fingerprint": "", "fingerprint_status": "", "scope_model": "", "block_class": "", "rebuttal_sha256": "", "review_contract_fingerprint": "", "review_retry_key": "", "root_task_id": "", "review_owner_session_id": "", "review_record_id": "", "review_budget_repo_key": "", "review_override_reason": ""}


_ATTEMPT_MERGE_INCOMING_FIRST = ("ts", "commit_message", "status", "snapshot_hash", "block_reason", "block_details", "duration_sec", "task_id", "repo_key", "tool_name", "phase", "pre_review_fingerprint", "post_review_fingerprint", "fingerprint_status", "scope_model", "block_class", "rebuttal_sha256", "review_contract_fingerprint", "review_retry_key", "root_task_id", "review_owner_session_id", "review_record_id", "review_override_reason")


_ATTEMPT_MERGE_INCOMING_LISTS = ("critical_findings", "advisory_findings", "obligation_ids", "readiness_warnings")


def _filter_lifecycle_records(
    records: List[Any],
    *,
    repo_key: str | None = None,
    tool_name: str | None = None,
    task_id: str | None = None,
    attempt: int | None = None,
) -> List[Any]:
    results = _filter_repo_scope(records, repo_key)
    return [
        record
        for record in results
        if (tool_name is None or str(getattr(record, "tool_name", "") or "") == tool_name)
        and (task_id is None or str(getattr(record, "task_id", "") or "") == task_id)
        and (attempt is None or int(getattr(record, "attempt", 0) or 0) == int(attempt))
    ]


def _append_finding_lines(lines: List[str], findings: List[Dict[str, Any]], header: str) -> None:
    lines.append(f"   {header} ({len(findings)}):")
    for finding in findings:
        label = str(finding.get("item") or finding.get("reason") or "?")
        reason = _rs()._truncate_review_reason(finding.get("reason", ""), limit=160)
        lines.append(f"     - {label}: {reason}")


def attempt_kind(attempt: Any) -> str:
    """What kind of reviewed attempt a row is, in the words a reader sees: one ledger holds them all."""
    return {"review_result": "result review", "review_skill": "skill review",
            "review_change": "change review"}.get(str(getattr(attempt, "tool_name", "") or ""), "commit attempt")


@dataclass
class CommitAttemptRecord:
    """Reviewed mutative tool attempt lifecycle record."""

    ts: str
    commit_message: str
    status: str
    snapshot_hash: str = ""
    block_reason: str = ""
    block_details: str = ""
    duration_sec: float = 0.0
    task_id: str = ""
    critical_findings: List[Dict[str, Any]] = field(default_factory=list)
    repo_key: str = _LEGACY_CURRENT_REPO_KEY
    tool_name: str = _DEFAULT_TOOL_NAME
    attempt: int = 0
    phase: str = "review"
    blocked: bool = False
    advisory_findings: List[Dict[str, Any]] = field(default_factory=list)
    # Ids the retired obligation layer gave this row's findings; history only: nothing mints new ones, and a
    # later write of the same attempt drops them (the incoming row wins).
    obligation_ids: List[str] = field(default_factory=list)
    readiness_warnings: List[str] = field(default_factory=list)
    late_result_pending: bool = False
    pre_review_fingerprint: str = ""
    post_review_fingerprint: str = ""
    fingerprint_status: str = ""  # "pending" | "matched" | "mismatch" | "unavailable"
    degraded_reasons: List[str] = field(default_factory=list)
    started_ts: str = ""
    updated_ts: str = ""
    finished_ts: str = ""
    triad_models: List[str] = field(default_factory=list)
    scope_model: str = ""
    triad_raw_results: List[Dict[str, Any]] = field(default_factory=list)
    scope_raw_result: Dict[str, Any] = field(default_factory=dict)
    # Max-Review-Cycles semantics (owner Q12/Q16/Q22/Q23): the typed class of a
    # blocked row ("verdict" = reviewer findings, "infra" = fit/quorum/transport/
    # revalidation facts, "" = preflight/legacy), the content hash of the rebuttal
    # supplied with the attempt (absent on old rows = no rebuttal), whether a paid
    # triad/scope dispatch physically happened for this attempt (recorded at
    # dispatch time, plan-review precedent), the review-contract fingerprint the
    # attempt ran under (roster+routes+enforcement+prompt contract; a changed
    # fingerprint lapses free-replay/refusal authority), and the root task the
    # attempt belongs to (the whole task tree shares one paid-cycle ceiling).
    block_class: str = ""
    rebuttal_sha256: str = ""
    paid: bool = False
    review_contract_fingerprint: str = ""
    review_retry_key: str = ""
    root_task_id: str = ""
    # Accounting owner of a paid code-review wave (review_change and the commit gate).
    # The physical repo_key/retry/source remain exact; this host-proven copy source
    # survives execution-root GC.
    review_budget_repo_key: str = ""
    # Existing process-custody identity for the process that owns every
    # process-local reviewer thread in this paid attempt. A sibling worker boot
    # shares the session but has another pid; neither fact alone proves loss.
    review_owner_session_id: str = ""
    review_owner_pid: int = 0
    # True once the row's heavy forensic payloads (raw reviewer results, full
    # free text) were compacted because the preserved accounting row fell
    # outside the newest-50 ledger window (see _strip_attempt_heavy_payload).
    raw_stripped: bool = False
    compacted_non_send_sha256: str = ""
    # A settled wave whose late publication is owed (pinned by ``review_owner_custody._owe_closed_waves`` for a dead
    # owner, ``owe_with_roster`` for an author's or a derived duty, before the duty is written): its roster stays
    # compaction-proof (``_strip_attempt_heavy_payload``) while an owed ``left_review`` duty names this row, which
    # the end of any duty asks under the state lock (``release_owed_roster``); the duty keeps identifiers only.
    owed_roster_publication: bool = False
    # Optional canonical author-finish stance for an advisory commit. Raw
    # reviewer evidence remains in the same attempt row beside this record.
    author_disposition: Dict[str, Any] = field(default_factory=dict)
    # Review ledger record this attempt's authoritative wave was written to
    # (``state/review_ledger/<record_id>.json``); "" on rows older than the ledger.
    review_record_id: str = ""
    # A terminal handback spent this wave's right to restore its carried index, even if cleanup failed.
    staging_handback_consumed: bool = False
    # Exact preparation inputs (known prior record ids and a retained rebuttal).
    review_input: Dict[str, Any] = field(default_factory=dict)
    # Kept for history, never proof of roles or effort.
    adviser_selectors: List[str] = field(default_factory=list)
    # Original change/preflight request and reuse key, separate from admitted seats and dispute history.
    review_selection: Dict[str, Any] = field(default_factory=dict)
    # The FAIL or no verdict the gate let this attempt go on past (``review_overrides``): what a later continuation
    # of it, in any process, went on over when no review record says more. "" when its review met none.
    review_override_reason: str = ""


def _attempt_identity_tuple(attempt: CommitAttemptRecord) -> tuple[str, str, str, str]:
    attempt_number = int(attempt.attempt or 0)
    identity_token = (
        f"attempt:{attempt_number}"
        if attempt_number > 0
        else f"ts:{attempt.started_ts or attempt.ts or ''}"
    )
    return (
        str(attempt.repo_key or _LEGACY_CURRENT_REPO_KEY),
        str(attempt.tool_name or _DEFAULT_TOOL_NAME),
        str(attempt.task_id or ""),
        identity_token,
    )


def _attempt_order_key(attempt: CommitAttemptRecord) -> tuple[float, int, str]:
    ts_value = (
        str(getattr(attempt, "finished_ts", "") or "")
        or str(getattr(attempt, "updated_ts", "") or "")
        or str(getattr(attempt, "started_ts", "") or "")
        or str(getattr(attempt, "ts", "") or "")
    )
    ts_epoch = _parse_iso_ts(ts_value)
    return (
        ts_epoch if ts_epoch is not None else 0.0,
        int(getattr(attempt, "attempt", 0) or 0),
        ts_value,
    )


def _coerce_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _normalize_findings(items: List[Any]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for item in items:
        if isinstance(item, dict):
            normalized.append(item)
        elif item:
            normalized.append({"reason": str(item), "severity": "advisory"})
    return normalized


def _continued_rows(existing: Any, incoming: Any) -> List[Any]:
    """Accept the incoming roster without regressing a continued, settled or checkpointed operation."""
    rows = {str(row.get("slot_id") or ""): row for row in existing or [] if isinstance(row, dict)}

    def current(row: Any) -> Any:
        old = rows.get(str(row.get("slot_id") or "")) if isinstance(row, dict) else None
        if old is None:
            return row
        operation = str(row.get("operation_id") or "")
        if (superseded := old.get("superseded_operation_ids")) and operation in {"", *superseded}:
            return old  # a continuation keeps its successor over a stale snapshot
        if _rs().settled_row_outlives(old, row):
            return old
        if (operation and operation == old.get("operation_id") and (token := _prepaid_credit_token(old))
                and (row.get("operation_state") == "pending_dispatch" or _rs()._review_roster_row_is_pending(row))):
            from ouroboros.review_dispatch import recorded_invocation_tokens

            if recorded_invocation_tokens(row) <= {token}:
                state = row.get("operation_state") or old.get("operation_state")
                return {**row, "pending_invocation_id": token, "prepaid_credit_checkpoint": token,
                        "late_result_pending": True, "operation_state": "in_flight" if state == "pending_dispatch" else state}
        return row
    return [current(row) for row in incoming or existing or []]


def _continued_scope(existing: Any, incoming: Any) -> Dict[str, Any]:
    merged = dict(incoming or existing or {})
    if isinstance(merged.get("raw_results"), list) and isinstance((existing or {}).get("raw_results"), list):
        merged["raw_results"] = _continued_rows(existing["raw_results"], merged["raw_results"])
    return merged


def _merge_attempt(existing: CommitAttemptRecord, incoming: CommitAttemptRecord) -> CommitAttemptRecord:
    data = {
        name: getattr(incoming, name) or getattr(existing, name)
        for name in _ATTEMPT_MERGE_INCOMING_FIRST
    }
    data.update({name: list(getattr(incoming, name)) for name in _ATTEMPT_MERGE_INCOMING_LISTS})
    # block_reason and its block_details are one pair: the open wave's pending handback wrote
    # ``review_late_result_pending`` beside its REVIEW_PENDING instruction. A write carrying a reason
    # of its own replaces that marker, so the finished wave's "still in flight" instruction must not
    # ride along as an inherited detail: an empty incoming detail is "no detail", never "the old one"
    # (#6775). A write keeping the marker (still open) keeps the pair as it stands.
    if (getattr(incoming, "block_reason", "") and getattr(existing, "block_reason", "") == "review_late_result_pending"
            and data["block_reason"] != "review_late_result_pending"):
        data["block_details"] = getattr(incoming, "block_details", "") or ""
    data.update(
        attempt=int(incoming.attempt or existing.attempt or 0),
        blocked=bool(incoming.blocked or incoming.status == "blocked"),
        late_result_pending=bool(incoming.late_result_pending),
        degraded_reasons=list(incoming.degraded_reasons or existing.degraded_reasons),
        started_ts=existing.started_ts or incoming.started_ts or existing.ts,
        updated_ts=incoming.updated_ts or existing.updated_ts or _utc_now(),
        finished_ts=incoming.finished_ts or existing.finished_ts,
        triad_models=list(incoming.triad_models or existing.triad_models),
        triad_raw_results=_continued_rows(getattr(existing, "triad_raw_results", None), getattr(incoming, "triad_raw_results", None)),
        scope_raw_result=_continued_scope(getattr(existing, "scope_raw_result", None), getattr(incoming, "scope_raw_result", None)),
        author_disposition=dict(incoming.author_disposition or existing.author_disposition),
        review_input=dict(getattr(incoming, "review_input", None) or getattr(existing, "review_input", None) or {}),
        adviser_selectors=list(
            getattr(incoming, "adviser_selectors", None)
            or getattr(existing, "adviser_selectors", None)
            or []
        ),
        review_selection=existing.review_selection or incoming.review_selection,
        # Once an attempt physically dispatched a paid triad/scope wave the fact is
        # durable: a later terminal update on the same row must never launder it.
        paid=bool(getattr(incoming, "paid", False) or getattr(existing, "paid", False)),
        staging_handback_consumed=incoming.staging_handback_consumed or existing.staging_handback_consumed,
        review_budget_repo_key=existing.review_budget_repo_key or incoming.review_budget_repo_key,
        review_owner_pid=int(
            getattr(incoming, "review_owner_pid", 0)
            or getattr(existing, "review_owner_pid", 0)
            or 0
        ),
        compacted_non_send_sha256=(existing.compacted_non_send_sha256 if existing.raw_stripped
                                   else incoming.compacted_non_send_sha256),
        # The compaction mark is sticky too — an unlikely late merge onto an
        # over-window row must not present a stripped row as a full one.
        raw_stripped=bool(
            getattr(incoming, "raw_stripped", False) or getattr(existing, "raw_stripped", False)
        ),
        # The roster's owed-publication pin is sticky alike: a later terminal merge on
        # the same row must not drop what an owed publication still needs.
        owed_roster_publication=bool(
            getattr(incoming, "owed_roster_publication", False)
            or getattr(existing, "owed_roster_publication", False)
        ),
    )
    merged = CommitAttemptRecord(**data)
    roster = _rs()._attempt_review_roster_rows(merged)
    if merged.late_result_pending and roster and roster != _rs()._attempt_review_roster_rows(incoming) and not any(
            _rs()._review_roster_row_is_pending(row) for row in roster) and not _rs()._stop_read_held(merged):
        merged.late_result_pending = False  # only a late snapshot raised it: the rows it named stay settled
    if merged.raw_stripped:
        # A late terminal merging onto an already-compacted row (a stale
        # in-flight row that slid past the newest-50 window) must not
        # resurrect heavy reviewer raw payloads onto it: re-strip the merged
        # result — accounting facts (paid/root_task_id/fingerprints/
        # block_class/critical_findings) all survive the strip by design.
        _rs()._strip_attempt_heavy_payload(merged, force=True)
    return merged


def infer_review_phase(status: str, block_reason: str = "") -> str:
    """Map an attempt status/block_reason pair to its review phase (SSOT)."""
    if status == "reviewing":
        return "review"
    if status == "blocked":
        if block_reason == "no_advisory":
            return "advisory_gate"
        if block_reason == "preflight":
            return "preflight"
        return "blocking_review"
    if status == "succeeded":
        return "commit"
    if status == "failed":
        return "infra"
    return "review"


def _parse_iso_ts(value: str) -> Optional[float]:
    if not value:
        return None
    try:
        from datetime import datetime
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except Exception:
        return None


def _dedupe_strings(items: List[str]) -> List[str]:
    seen: set[str] = set()
    deduped: List[str] = []
    for item in items:
        text = str(item or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        deduped.append(text)
    return deduped


def _utc_now() -> str:
    from ouroboros.utils import utc_now_iso
    return utc_now_iso()
