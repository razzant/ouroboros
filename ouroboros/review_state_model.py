"""The in-memory review ledger and every transition it permits.

``AdvisoryReviewState`` is the whole mutable state of one drive's review history:
commit attempts and the stale markers, their lifecycle transitions, freshness and
expiry rules, and the projections the review surfaces read; the retired advisory
lane's rows and what the retired obligation layer stored ride along verbatim, never
read as freshness, guidance or debt. Only ``earlier_open_obligations`` projects
open work from these rows by replaying recorded landings under the legacy checkout rules.
It owns no persistence — loading, saving, locking and repo identity stay with ``review_state``. Extracted from
ouroboros/review_state.py (v7 D06 split, re-cut on the v7next tip);
review_state.py re-exports the class at its historical binding. The class-level and
parameter defaults the call-time handle cannot carry, and the legacy checkout key,
stay import-bound to their ``review_state_records`` owner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from ouroboros.review_state_records import (
    _LEGACY_CURRENT_REPO_KEY,
    _PREPAID_UNSENT,
    _REVIEW_ATTEMPT_GRACE_SEC,
    _REVIEW_ATTEMPT_TTL_SEC,
    _STATE_SCHEMA_VERSION,
)

if TYPE_CHECKING:  # annotation-only names; lazy under future annotations, never imported at runtime
    from ouroboros.review_state_records import CommitAttemptRecord


def _rs():
    """The parent review-state module, read at call time.

    The review-state members stay monkeypatch-addressable at their historical
    ``ouroboros.review_state`` bindings (tests rebind them there), so this leaf
    resolves every such cross-reference through the module at each call instead
    of freezing whatever object a from-import saw at import time.
    """
    from ouroboros import review_state

    return review_state


def attempt_sent_nothing(item: Any) -> bool:
    """Whether this attempt provably sent no reviewer: unpaid, keyed (only a body whose fail-closed paid stamp
    precedes every send writes a retry key), its stored roster whole (never a compacted row) and empty or holding
    exactly the one seat the freeze invents for an empty roster (``review_custody.empty_roster_placeholder``).
    Damage, any other seat, or anything added to that seat or beside an empty scope roster is not emptiness."""
    from ouroboros.review_custody import empty_roster_placeholder

    triad, scope = getattr(item, "triad_raw_results", None), getattr(item, "scope_raw_result", None)
    if getattr(item, "paid", True) or getattr(item, "raw_stripped", False) or not str(
            getattr(item, "review_retry_key", "") or ""):
        return False
    return scope in ({}, {"raw_results": []}) and triad in ([], [empty_roster_placeholder()])


def attempt_expiry_epoch(item: CommitAttemptRecord, *, ttl_sec: int = _REVIEW_ATTEMPT_TTL_SEC,
                         grace_sec: int = _REVIEW_ATTEMPT_GRACE_SEC) -> Optional[float]:
    """The existing expiry clock; this says when, not whether the row can expire."""
    started = _rs()._parse_iso_ts(item.started_ts or item.ts)
    return None if started is None else started + ttl_sec + grace_sec


def _row_key(row: Dict[str, Any]) -> str:
    """A stored row's checkout key; an empty or missing one is the legacy key, as the retired layer read it."""
    return str(row.get("repo_key") or "") or _LEGACY_CURRENT_REPO_KEY


def _written_before(row: Dict[str, Any], landed: Any) -> bool:
    """Whether a stored obligation row was last written before a landing; an unreadable stamp never is."""
    written = _rs()._parse_iso_ts(str(row.get("updated_ts") or row.get("source_attempt_ts") or ""))
    return written is not None and written < landed


_DROPPED_MARKER_REASON = ("Edits made while the preflight look could not be read invalidated it; "
                          "which of them came first after the look is not recorded.")


def _held_beside(held: Optional[Dict[str, Any]], row: Dict[str, str]) -> Dict[str, Any]:
    """A displaced marker joins those its checkout holds: the first two stay named (the
    second as ``then``), a later one keeps only its time (``then.dropped_through``)."""
    if not held:
        return row
    then = held.get("then")
    return {**held, "then": {**then, "dropped_through": row["ts"]} if then else row}


@dataclass
class AdvisoryReviewState:
    """Top-level durable review state."""

    state_version: int = _STATE_SCHEMA_VERSION
    # The retired advisory lane's rows exactly as stored (owner decision: archive only).
    # Nothing writes, normalizes or interprets them; saving writes them back unchanged.
    advisory_runs: List[Any] = field(default_factory=list)
    attempts: List[CommitAttemptRecord] = field(default_factory=list)
    last_stale_from_edit_ts: str = ""
    last_stale_reason: str = ""
    last_stale_repo_key: str = ""
    # The task whose mutation or review wrote the marker; "" = not recorded.
    last_stale_task_id: str = ""
    # last_stale_* is the newest marker; the markers of other scopes it displaced stay
    # here, by checkout key ("" = unscoped): {"ts", "reason", "task_id"} (#2573), and so
    # do its own scope's earlier ones while that checkout's look could not be read
    # (``_held_beside``: a second as ``then``, later ones only as its ``dropped_through``).
    earlier_stale_markers: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    # What the retired obligation layer stored (``open_obligations``, ``commit_readiness_debts`` with the advisory
    # lane's debts among them, and their ``next_*_seq`` counters), under their original keys and exactly as stored:
    # In ``earlier_open_obligations`` a recorded landing clears older rows for its checkout,
    # or older keyless rows if no remaining row matches that checkout.
    # No rows are added; the stored rows are written back unchanged for rollback.
    retired_review_rows: Dict[str, Any] = field(default_factory=dict)
    # On the canonical root only: one row per paid code-review wave whose attempt row lives on a task's own drive
    # (``review_cycles.note_paid_code_wave``), so the wave stays counted after that drive is retired. Accounting
    # alone: never an attempt of this root, never shown, expired, collected or continued; kept like paid rows.
    paid_code_waves: List[Dict[str, Any]] = field(default_factory=list)

    def latest_attempt(self) -> Optional[CommitAttemptRecord]:
        return self.attempts[-1] if self.attempts else None

    def latest_attempt_for(
        self,
        *,
        repo_key: str | None = None,
        tool_name: str | None = None,
        task_id: str | None = None,
        attempt: int | None = None,
    ) -> Optional[CommitAttemptRecord]:
        matches = self.filter_attempts(
            repo_key=repo_key,
            tool_name=tool_name,
            task_id=task_id,
            attempt=attempt,
        )
        return matches[-1] if matches else None

    def get_active_attempts(self, *, repo_key: str | None = None) -> List[CommitAttemptRecord]:
        active = [
            item for item in self.attempts
            if _rs()._attempt_has_active_review_custody(item)
        ]
        return _rs()._filter_repo_scope(active, repo_key)

    def filter_attempts(
        self,
        *,
        repo_key: str | None = None,
        tool_name: str | None = None,
        task_id: str | None = None,
        attempt: int | None = None,
    ) -> List[CommitAttemptRecord]:
        return _rs()._filter_lifecycle_records(
            self.attempts,
            repo_key=repo_key,
            tool_name=tool_name,
            task_id=task_id,
            attempt=attempt,
        )

    def next_attempt_number(self, repo_key: str, tool_name: str, task_id: str = "", *, above: int = 0) -> int:
        """The next number of this task's attempts, never one at or below ``above`` (a number the caller still holds)."""
        candidates = self.filter_attempts(repo_key=repo_key, tool_name=tool_name, task_id=task_id)
        latest = max((int(item.attempt or 0) for item in candidates), default=0)
        return max(latest, int(above or 0)) + 1

    def earlier_open_obligations(self, repo_key: Optional[str]) -> List[Dict[str, Any]]:
        """The open obligations the retired layer stored, as stored, with every commit that landed since replayed
        over them in order the way that layer's ``on_successful_commit`` cleared them: a landing clears the rows of
        its checkout when a remaining row names it, else the rows stored without a checkout key, each only if written
        before it. A landing row the attempt window evicted reads as none, so a row stays longer, never shorter.
        Review Continuity, the open-work rule and a new continuation's snapshot all read this; ``repo_key`` narrows
        it as that layer's ``get_open_obligations`` did: that checkout's rows when one remains, else the keyless."""
        stored = (getattr(self, "retired_review_rows", None) or {}).get("open_obligations")
        remaining = [row for row in (stored if isinstance(stored, list) else []) if isinstance(row, dict)]
        if not remaining:  # an install that never had Blocking reads no landing at all
            return []
        unkeyed = {"", _LEGACY_CURRENT_REPO_KEY}
        landings = []
        for item in self.attempts:
            landed = _rs()._parse_iso_ts(str(item.finished_ts or item.updated_ts or item.ts or ""))
            if item.status == "succeeded" and landed is not None:
                landings.append((landed, str(item.repo_key or "") or _LEGACY_CURRENT_REPO_KEY))
        for landed, where in sorted(landings):
            scope = {where} if any(_row_key(row) == where for row in remaining) else unkeyed
            remaining = [row for row in remaining if not (_row_key(row) in scope and _written_before(row, landed))]
        rows = [row for row in remaining if str(row.get("status", "still_open")) == "still_open"]
        if repo_key is None:
            return rows
        scope = {repo_key} if any(_row_key(row) == repo_key for row in remaining) else unkeyed
        return [row for row in rows if _row_key(row) in scope]

    def _newest_stale_marker(self) -> Dict[str, str]:
        return {"ts": self.last_stale_from_edit_ts, "reason": self.last_stale_reason,
                "task_id": self.last_stale_task_id, "repo_key": self.last_stale_repo_key}

    def _stale_markers(self) -> List[Dict[str, str]]:
        """Every marker held, with its checkout key: the newest, then those it displaced,
        a checkout's second in ``then`` (a ``__new__``-built state has no factory default)."""
        rows = [self._newest_stale_marker()]
        for key, held in (getattr(self, "earlier_stale_markers", None) or {}).items():
            first = {name: value for name, value in held.items() if name != "then"}
            rows += [{**row, "repo_key": key} for row in (first, held.get("then")) if row]
        return [row for row in rows if row.get("ts")]

    def stale_marker(self, repo_key: str = "", look_ts: str = "") -> Dict[str, str]:
        """The marker that invalidated ``repo_key``'s look recorded at ``look_ts`` (any
        look when empty): the first written at or after it, scoped to that checkout or
        unscoped (an unscoped marker applies to every checkout); ``{}`` when none was.
        At equal times the checkout's own came first: ``mark_look_stale`` writes none once
        an unscoped one covers its look.
        A look a dropped marker (``dropped_through``) may have been first after is stale
        with no editor named, never a later edit's name or reason."""
        rows = [row for row in self._stale_markers() if row["repo_key"] in ("", repo_key)]
        gap = next((row for row in rows if row["ts"] < look_ts <= row.get("dropped_through", "")), None)
        if gap:
            return {"ts": gap["dropped_through"], "reason": _DROPPED_MARKER_REASON, "task_id": "",
                    "repo_key": gap["repo_key"]}
        return min((row for row in rows if row["ts"] >= look_ts),
                   key=lambda row: (row["ts"], row["repo_key"] != repo_key), default={})

    def marker_postdates(self, look_ts: str, repo_key: str = "") -> bool:
        """Whether a stale marker already covers a look recorded at ``look_ts`` on ``repo_key``."""
        return bool(look_ts and self.stale_marker(repo_key, look_ts))

    def mark_look_stale(
        self, look_ts: str, *, reason_ts: str = "", reason: str = "", stale_repo_key: str = "", stale_task_id: str = "",
        unread_look: bool = False,
    ) -> bool:
        """Write the stale marker for a preflight look — a ``surface=preflight``
        review-ledger record (D5-002). The FIRST mutation after the look writes the
        marker and later ones keep it, so the marker names the mutation that
        invalidated the look, never the latest editor. The newest marker of another
        scope is displaced, not erased. While the look cannot be read or kept no input
        time (``unread_look``; ``look_ts`` is then the mutation's own time, or that look's
        last write) the scope's own newest is displaced
        too: once the look reads, it takes the first held that postdates it, so neither
        an edit it already read nor this one is lost. A scope keeps the first two it
        holds by name and a later one by time alone (``_held_beside``), so a look that
        one was first after reads as a gap. Returns whether this call wrote it."""
        if not look_ts or self.marker_postdates(look_ts, stale_repo_key):
            return False
        earlier = dict(getattr(self, "earlier_stale_markers", None) or {})
        newest = {"ts": self.last_stale_from_edit_ts, "reason": self.last_stale_reason, "task_id": self.last_stale_task_id}
        if newest["ts"] and (unread_look or self.last_stale_repo_key != stale_repo_key):
            earlier[self.last_stale_repo_key] = _held_beside(earlier.get(self.last_stale_repo_key), newest)
        if not unread_look:
            earlier.pop(stale_repo_key, None)  # superseded: it does not cover this look
        self.earlier_stale_markers = earlier
        self.last_stale_from_edit_ts = reason_ts or _rs()._utc_now()
        self.last_stale_reason = reason
        self.last_stale_repo_key = stale_repo_key
        self.last_stale_task_id = stale_task_id
        return True

    def stale_marker_provenance(self, task_id: str = "", *, marker: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        """Whose mutation or review wrote ``marker`` (a ``stale_marker`` row; by default the
        newest marker), and for which checkout.

        Attribution, never scoping (#783, owner 6A): staleness is a fact about
        the checkout, so every task on it keeps seeing the marker; this only
        names the writer relative to the reading ``task_id``. An unrecorded
        writer (legacy marker, or a writer without task identity) or a reader
        without identity stays ``unknown`` — never re-attributed to either side.
        An empty ``stale_repo_key`` is an ambiguous or unrecorded checkout scope,
        which is why that marker applies to every checkout.
        """
        marker = self._newest_stale_marker() if marker is None else marker
        if not marker.get("ts"):
            return {"stale_task_id": "", "stale_attribution": "", "stale_repo_key": ""}
        writer, reader = str(marker.get("task_id") or ""), str(task_id or "")
        relation = ("this_task" if writer == reader else "other_task") if writer and reader else "unknown"
        return {"stale_task_id": writer, "stale_attribution": relation,
                "stale_repo_key": str(marker.get("repo_key") or "")}

    def stale_marker_attribution_note(self, task_id: str = "", *, marker: Optional[Dict[str, str]] = None) -> str:
        """Prose form of ``stale_marker_provenance`` for text surfaces ("invalidated by …")."""
        provenance = self.stale_marker_provenance(task_id, marker=marker)
        writer = provenance["stale_task_id"]
        note = {
            "this_task": f"this task ({writer})",
            "other_task": f"another task ({writer}); the shared checkout stays stale for every task on it",
        }.get(provenance["stale_attribution"]) or (
            f"task {writer}" if writer else "an unrecorded writer (legacy or unattributed marker)")
        if not provenance["stale_repo_key"]:
            note += "; checkout scope ambiguous or unrecorded, so it applies to every checkout"
        return note

    def record_attempt(self, attempt: CommitAttemptRecord) -> CommitAttemptRecord:
        """Upsert one reviewed attempt into durable state; its findings stay as given. A landing clears the stale
        markers of its checkout (``on_successful_commit``)."""
        now = _rs()._utc_now()
        attempt.tool_name = str(attempt.tool_name or _rs()._DEFAULT_TOOL_NAME)
        attempt.repo_key = str(attempt.repo_key or _LEGACY_CURRENT_REPO_KEY)
        attempt.blocked = bool(attempt.blocked or attempt.status == "blocked")
        if not attempt.started_ts:
            attempt.started_ts = attempt.ts or now
        if not attempt.ts:
            attempt.ts = attempt.started_ts
        attempt.updated_ts = now
        if attempt.status in ("blocked", "failed", "succeeded", "reviewed") and not attempt.finished_ts:
            attempt.finished_ts = now

        merged = self._upsert_attempt(attempt)
        if merged.status == "succeeded":
            self.on_successful_commit(repo_key=merged.repo_key)
        return merged

    def _upsert_attempt(self, attempt: CommitAttemptRecord) -> CommitAttemptRecord:
        key = _rs()._attempt_identity_tuple(attempt)
        for idx, existing in enumerate(self.attempts):
            if _rs()._attempt_identity_tuple(existing) == key:
                merged = _rs()._merge_attempt(existing, attempt)
                self.attempts[idx] = merged
                return merged
        self.attempts.append(attempt)
        self._trim_attempt_history()
        return attempt

    def _trim_attempt_history(self) -> None:
        """Authority-preserving eviction (Q16 fix round, F1): trimming to the
        historical cap may only evict NON-authoritative rows, oldest first.
        Paid rows are the money ledger ``count_paid_review_cycles`` derives each
        review pool's ceiling from — evicting them would let a capped root task
        loop until the ceiling forgets itself — and verdict-block rows are kept
        with them. Both preserved classes are bounded
        by the money ceiling itself, so only the noise portion (free refusals,
        preflight facts, unpaid infra rows) is capped at
        ``_MAX_ATTEMPT_HISTORY``; the list may exceed the cap only by the
        authority-bearing rows. Preserved rows that fall OUTSIDE the newest-50
        window are COMPACTED (``_strip_attempt_heavy_payload``): accounting
        facts are immortal, heavy forensic payloads are not — keeping the
        serialized ledger ~O(preserved rows x small record) instead of growing
        by full reviewer raw output per reviewed commit forever."""
        overflow = len(self.attempts) - _rs()._MAX_ATTEMPT_HISTORY
        if overflow <= 0:
            return
        kept: List[CommitAttemptRecord] = []
        for item in self.attempts:
            if overflow > 0 and _rs()._attempt_history_evictable(item):
                overflow -= 1
                continue
            kept.append(item)
        self.attempts = kept
        for item in self.attempts[:-_rs()._MAX_ATTEMPT_HISTORY]:
            if _rs()._attempt_has_active_review_custody(item):
                continue
            _rs()._strip_attempt_heavy_payload(item)

    def on_successful_commit(self, repo_key: str | None = None) -> None:
        """A landing clears the stale markers of its checkout and the unscoped one; ``repo_key=None`` clears every
        marker."""
        if repo_key is None:
            self.last_stale_from_edit_ts = ""
            self.last_stale_reason = ""
            self.last_stale_repo_key = ""
            self.last_stale_task_id = ""
            self.earlier_stale_markers = {}
            return

        if self.last_stale_repo_key in ("", repo_key):
            self.last_stale_from_edit_ts = ""
            self.last_stale_reason = ""
            self.last_stale_repo_key = ""
            self.last_stale_task_id = ""
        earlier = getattr(self, "earlier_stale_markers", None) or {}
        self.earlier_stale_markers = {key: row for key, row in earlier.items() if key not in ("", repo_key)}

    def expire_stale_attempts(
        self,
        *,
        now_ts: str | None = None,
        ttl_sec: int = _REVIEW_ATTEMPT_TTL_SEC,
        grace_sec: int = _REVIEW_ATTEMPT_GRACE_SEC,
    ) -> List[CommitAttemptRecord]:
        """Auto-expire stale reviewing/late attempts after TTL+grace."""
        now_ts = now_ts or _rs()._utc_now()
        now_epoch = _rs()._parse_iso_ts(now_ts)
        if now_epoch is None:
            return []

        expired: List[CommitAttemptRecord] = []
        for item in self.attempts:
            # TTL cleans up unpaid rows no reviewer was sent for. It must never become permission
            # to buy over paid work, or over a late row that may still receive a result.
            if item.status != "reviewing" or item.paid or (
                    item.late_result_pending and not attempt_sent_nothing(item)):
                continue
            expiry = attempt_expiry_epoch(item, ttl_sec=ttl_sec, grace_sec=grace_sec)
            if expiry is None or now_epoch < expiry:
                continue

            item.status = "failed"
            item.phase = "expired"
            item.blocked = False
            item.block_reason = "infra_failure"
            item.block_details = (
                f"Auto-expired stale reviewed attempt after {ttl_sec + grace_sec}s TTL+grace."
            )
            item.duration_sec = max(item.duration_sec, round(now_epoch - expiry + ttl_sec + grace_sec, 1))
            item.finished_ts = now_ts
            item.updated_ts = now_ts
            item.late_result_pending = False
            item.readiness_warnings = _rs()._dedupe_strings(
                list(item.readiness_warnings or [])
                + ["Previous reviewed attempt auto-expired after exceeding TTL+grace."]
            )
            expired.append(item)

        return expired

    def reconcile_process_local_review_custody_after_owner_loss(
        self,
        *,
        now_ts: str | None = None,
        recoverable_invocations: Optional[Dict[str, str]] = None,
        confirmed_dead_owner_pids: Optional[set[int]] = None,
        close_prepaid: Any = None,
    ) -> List[CommitAttemptRecord]:
        """Settle process-local rows whose exact owning process is dead.

        Callers supply only pids whose death they proved. A delegated row
        carrying a durable ``pending_invocation_id`` is different: its
        Claudexor run may still be live and remains recoverable.

        This is intentionally not TTL policy. A worker boot, task return, or
        elapsed duration proves nothing about a sibling process. If no durable
        delegated token remains after confirmed owner death, the attempt fails
        without a review verdict and an explicit later attempt may start.
        """
        stamp = now_ts or _rs()._utc_now()
        recoverable = dict(recoverable_invocations or {})
        dead_pids = {int(pid) for pid in (confirmed_dead_owner_pids or set()) if int(pid) > 0}
        if not dead_pids:
            return []
        changed: List[CommitAttemptRecord] = []
        for item in self.attempts:
            if not _rs()._attempt_has_active_review_custody(item):
                continue
            if int(getattr(item, "review_owner_pid", 0) or 0) not in dead_pids:
                continue
            if _rs()._stop_read_held(item):
                continue  # a settled wave held only for its stop's owed read: no worker of it was lost
            item_changed = False
            roster_rows = _rs()._attempt_review_roster_rows(item)
            for row in roster_rows:
                if not _rs()._review_roster_row_is_pending(row):
                    continue
                if not item.paid and close_prepaid and close_prepaid(item, row):
                    # The waiter's synthetic error stays in call history, not in the producer outcome.
                    for key in ("pending_invocation_id", "prepaid_credit_checkpoint", "outcome", "outcome_id",
                                "response_ref", "usage", "usage_ref", "raw_text", "text", "transport_status", "parse_status"):
                        row.pop(key, None)
                    if isinstance(row.get("recovery_binding"), dict):
                        row["recovery_binding"].pop("pending_invocation_id", None)
                    reason = "The review owner ended before this reviewer's start was sent."
                    row.update(status="not_dispatched", operation_state="not_dispatched", late_result_pending=False,
                               cost_usd=0.0, failure_code=_PREPAID_UNSENT, reported_cause=reason, error=reason)
                    item_changed = True
                    continue
                if str(row.get("pending_invocation_id") or "").strip():
                    continue
                operation_id = str(row.get("operation_id") or "").strip()
                recovered_token = str(recoverable.get(operation_id) or "")
                if recovered_token:
                    # A START_REQUESTED/STARTED row may land immediately before
                    # the exact-slot checkpoint. Its operation id joins the two
                    # existing ledgers without guessing by task or slot.
                    row["pending_invocation_id"] = recovered_token
                    row["late_result_pending"] = True
                    item_changed = True
                    continue
                row["operation_state"] = "settled"
                row["late_result_pending"] = False
                row["status"] = "error"
                row["failure_code"] = "process_local_review_worker_lost"
                row["error"] = "process-local review owner process was confirmed dead"
                item_changed = True
            still_pending = any(
                _rs()._review_roster_row_is_pending(row)
                for row in roster_rows
            )
            # Legacy paid stamps predate durable roster reservation. A process
            # can therefore restart with an active top-level row but no slot
            # rows at all, or with only already-terminal rows whose aggregate
            # was never written. The orchestration process is gone; preserve
            # the evidence and close the attempt as infra failure rather than
            # blocking every future commit forever.
            if not item_changed and still_pending:
                continue
            if not item_changed and not (
                item.status == "reviewing" or item.late_result_pending
            ):
                continue
            item.status = "reviewing" if still_pending else "failed"
            item.phase = "late_wait" if still_pending else "infra"
            item.block_reason = (
                "review_late_result_pending" if still_pending else "infra_failure"
            )
            item.block_details = (
                "The process-local review owner was confirmed dead; "
                "delegated rows remain available for exact reconciliation."
                if still_pending
                # An attempt fact for every kind of attempt: a commit attempt's status carries no wave record, so the
                # pointer to one is ``review_status``'s own, beside the record it read (``status_summary``).
                else "The process coordinating the review was confirmed dead; "
                "this attempt records no verdict of its own."
            )
            item.late_result_pending = still_pending
            if not still_pending:
                item.finished_ts = stamp
            item.updated_ts = stamp
            changed.append(item)
        return changed
