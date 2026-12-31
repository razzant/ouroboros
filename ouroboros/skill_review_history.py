"""Addressed skill tool receipts and the append-only ``review_history.jsonl`` an earlier version wrote.

Rows were appended per lifecycle terminal (one per ``job_id``) until the skill review joined the
shared review mechanism (owner, 21.10): since then a skill review's durable record is the review
ledger (``surface="skill"``) and nothing writes here. The Skills card's history and the chat card's
detail of an old row still read it, bounded as before: every reader windows the 4 MB tail, and
``review_round`` / ``snapshot_attempt`` / ``snapshot_revised`` of rows that never persisted them are
derived at read time (``normalize_history``). Rows are never rewritten. ``ledger_history_rows`` projects the
skill's ledger records as the card's later history rows; ``allocate_ordinals`` counts both for a new title.
"""

from __future__ import annotations

import hashlib
import pathlib
from typing import Any, Dict, Iterator, List, Optional

from ouroboros.utils import iter_jsonl_objects, sanitize_tool_result_for_log, update_json_locked

_DETAIL_LOOKUP_MAX_BYTES = 4 * 1024 * 1024
_DETAIL_LOOKUP_MAX_RECORDS = 128


_UI_REVIEW_FIELDS = (
    "ts", "status", "review_status", "job_status", "lifecycle_status",
    "content_hash", "job_id", "record_id", "group_id", "review_round", "snapshot_attempt",
    "snapshot_revised", "task_id", "root_task_id", "origin_task_id",
    "origin_root_task_id", "presentation_owner_task_id", "chat_id", "source",
    "terminal_reason", "started_at", "finished_at", "executions", "panel", "continuable_seats",
    "last_heartbeat_at", "progress", "dispatch_refusal_code", "dispatch_refusal_settings",
)


def review_ui_row(value: Dict[str, Any], *, legacy: bool = False) -> Dict[str, Any]:
    from ouroboros.review_execution_projection import normalize_review_executions

    row = {key: value[key] for key in _UI_REVIEW_FIELDS if key in value}
    if "executions" in row:
        executions = normalize_review_executions(row["executions"])
        # An old flattened API badge cannot distinguish its pricing label from a reply's own name.
        row["executions"] = normalize_review_executions([
            {"kind": entry["kind"]} if entry["kind"] != "harness" else entry for entry in executions
        ]) if legacy else executions
    return row


def review_history_path(drive_root: pathlib.Path, skill_name: str) -> pathlib.Path:
    return pathlib.Path(drive_root) / "state" / "skills" / skill_name / "review_history.jsonl"


def job_receipt_path(drive_root: pathlib.Path, job_id: str) -> pathlib.Path:
    from ouroboros.review_ledger import ledger_dir

    # A receipt belongs to the host, outside the state directory handed to skill code.
    key = hashlib.sha256(job_id.encode("utf-8", errors="surrogatepass")).hexdigest()
    return ledger_dir(drive_root) / "skill_jobs" / (key + ".json")


def retain_job_receipt(drive_root: pathlib.Path, job: Dict[str, Any], *, issued_reuse: bool = False) -> None:
    """Retain a tool's own result or its explicit issue of a reference to a reused wave."""
    if job.get("source") != "tool" or not all(job.get(k) for k in ("job_id", "task_id", "content_hash")):
        return
    if not job.get("finished_at") and not job.get("record_id"):
        return
    fields = ("job_id", "task_id", "skill", "content_hash", "record_id", "status", "finished_at")
    if not job.get("record_id"):
        fields += ("review_status", "terminal_reason", "findings")
    receipt = {k: job[k] for k in fields if k in job}
    if issued_reuse:
        receipt["reuse_recipient"] = job["task_id"]
    def keep(previous):
        # A checkpoint may be restored or replaced. It cannot mint or rewrite a recipient's grant.
        return None if previous.get("reuse_recipient") or previous == receipt else receipt
    update_json_locked(job_receipt_path(drive_root, job["job_id"]), keep, strict_existing_dict=True)


def candidate_review_reference(ctx: Any, ledger: pathlib.Path, record: Dict[str, Any]) -> Dict[str, str]:
    """A detached review's pointer, including the recipient receipt if reused across tasks. No live job exists."""
    from ouroboros.tools.review_collection import continued_review_author

    subject = record["subject"]
    reference = {"record_id": record["record_id"], "content_hash": subject["tree_sha"]}
    if not continued_review_author(ctx, record.get("task_id")):
        task_id = str(getattr(ctx, "task_id", "") or "")
        if not task_id:
            raise ValueError("No task can own the review readback receipt")
        identity = f"{record['record_id']}\0{task_id}"
        receipt_id = "candidate-reuse-" + hashlib.sha256(identity.encode("utf-8")).hexdigest()
        retain_job_receipt(ledger, {**reference, "job_id": receipt_id, "skill": subject["skill"],
                                    "task_id": task_id, "source": "tool"}, issued_reuse=True)
        reference["job_id"] = receipt_id
    return reference


def _ordinal(value: Any, default: int = 0) -> int:
    try:
        return max(0, int(value))
    except (TypeError, ValueError):
        return default


def _normalize_bounded_ordinals(record: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Normalize stored ordinals when a bounded read cannot derive them."""
    normalized = dict(record)
    for key in ("review_round", "snapshot_attempt"):
        try:
            normalized[key] = max(0, int(record.get(key)))
        except (TypeError, ValueError, OverflowError):
            return None
    normalized["snapshot_revised"] = bool(record.get("snapshot_revised"))
    return normalized


def normalize_history(entries: List[Dict[str, Any]], skill_name: str) -> List[Dict[str, Any]]:
    """Add read-time ordinals to legacy rows without rewriting the audit log."""
    group_rounds: Dict[str, int] = {}
    snapshot_attempts: Dict[tuple[str, str], int] = {}
    last_hash: Dict[str, str] = {}
    out: List[Dict[str, Any]] = []
    for source in entries:
        entry = dict(source)
        group_id = str(entry.get("group_id") or f"manual:{skill_name}")
        content_hash = str(entry.get("content_hash") or "")
        review_round = max(group_rounds.get(group_id, 0) + 1, _ordinal(entry.get("review_round")))
        group_rounds[group_id] = review_round
        attempt_key = (group_id, content_hash)
        snapshot_attempt = max(snapshot_attempts.get(attempt_key, 0) + 1, _ordinal(entry.get("snapshot_attempt")))
        snapshot_attempts[attempt_key] = snapshot_attempt
        revised = bool(last_hash.get(group_id) and last_hash[group_id] != content_hash)
        if content_hash:
            last_hash[group_id] = content_hash
        entry.update(group_id=group_id, review_round=review_round, snapshot_attempt=snapshot_attempt,
                     snapshot_revised=bool(entry.get("snapshot_revised", revised)))
        out.append(entry)
    return out


def load_history(drive_root: pathlib.Path, skill_name: str, limit: int = 3, *, group_id: str = "") -> List[Dict[str, Any]]:
    """History rows inside the bounded tail window; ``limit=0`` is every row of the window."""
    try:
        entries = normalize_history(
            [row for row in iter_jsonl_objects(review_history_path(drive_root, skill_name), tail_bytes=_DETAIL_LOOKUP_MAX_BYTES)
             if isinstance(row, dict)], skill_name)
    except OSError:
        return []
    if group_id:
        entries = [entry for entry in entries if entry.get("group_id") == group_id]
    return entries[-limit:] if limit > 0 else entries


def iter_history_rows_bounded(drive_root: pathlib.Path, skill_name: str) -> Iterator[Dict[str, Any]]:
    """RAW history rows of one skill inside the same bounded tail window."""
    for row in iter_jsonl_objects(review_history_path(pathlib.Path(drive_root), skill_name), tail_bytes=_DETAIL_LOOKUP_MAX_BYTES):
        if isinstance(row, dict):
            yield row


def find_history_job_bounded(drive_root: pathlib.Path, skill_name: str, job_id: str) -> tuple[Optional[Dict[str, Any]], str]:
    """Find one immutable terminal row inside a fixed tail window: ``(row, status)`` with ``status`` one of
    ``found`` / ``not_found`` / ``absent`` / ``unavailable`` (outside the bounded window) / ``io_error``."""
    path = review_history_path(drive_root, skill_name)
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return None, "absent"
    except OSError:
        return None, "io_error"
    if size <= 0:
        return None, "absent"
    byte_window_truncated = size > _DETAIL_LOOKUP_MAX_BYTES
    gaps: set[str] = set()
    try:
        parsed = list(iter_jsonl_objects(path, max_entries=_DETAIL_LOOKUP_MAX_RECORDS + 1,
                                         tail_bytes=_DETAIL_LOOKUP_MAX_BYTES, gap_reasons=gaps))
    except FileNotFoundError:
        return None, "absent"
    except OSError:
        return None, "io_error"
    records_truncated = len(parsed) > _DETAIL_LOOKUP_MAX_RECORDS
    if records_truncated:
        parsed = parsed[-_DETAIL_LOOKUP_MAX_RECORDS:]
    source_record = next((row for row in reversed(parsed) if str(row.get("job_id") or "") == job_id), None)
    # max_entries counts raw tail lines while parsed contains valid objects: a malformed or partial raw
    # row can hide ordinal-bearing authority just as surely as byte or record truncation.
    projection_incomplete = byte_window_truncated or records_truncated or bool(gaps)
    if source_record is not None:
        ordinal_fields = ("review_round", "snapshot_attempt", "snapshot_revised")
        if projection_incomplete and any(key not in source_record for key in ordinal_fields):
            return None, "unavailable"
        if projection_incomplete:
            normalized = _normalize_bounded_ordinals(source_record)
            return (normalized, "found") if normalized is not None else (None, "unavailable")
        record = next((row for row in reversed(normalize_history(parsed, skill_name))
                       if str(row.get("job_id") or "") == job_id), None)
        return record, "found"
    if projection_incomplete:
        return None, "unavailable"
    return None, "not_found" if parsed else "absent"


def _task_owns_review(record: Dict[str, Any], task_id: str, skill_name: str) -> bool:
    """Existing physical/origin/presentation ownership or the recorded task group, never a path grant."""
    lifecycle = (record.get("brief") or {}).get("skill") or record
    owners = [record.get("task_id"), *(lifecycle.get(key) for key in
              ("task_id", "origin_task_id", "presentation_owner_task_id"))]
    return task_id in owners or lifecycle.get("group_id") == f"task:{task_id}:{skill_name}"


def _ledger_review_detail(drive_root: pathlib.Path, skill_name: str, job_id: str) -> Optional[Dict[str, Any]]:
    """The review ledger record a chat row references: by its record id, or by the lifecycle job id the
    record's brief kept; ``None`` when this skill has no such record."""
    from ouroboros import review_ledger as ledger
    from ouroboros.tools.review_skill import skill_record_rows

    for row in skill_record_rows(drive_root, skill_name, limit=100):
        record_id = str(row.get("record_id") or "")
        if record_id != job_id:
            try:
                record = ledger.load_record(drive_root, record_id)
            except ValueError:
                continue
            if not record or str(((record.get("brief") or {}).get("skill") or {}).get("job_id") or "") != job_id:
                continue
        else:
            try:
                record = ledger.load_record(drive_root, record_id)
            except ValueError:
                continue
        if record:
            return record
    return None


def _history_job_status(drive_root: pathlib.Path, skill_name: str, record: dict, reason: str) -> tuple[str, str]:
    """The cached history follows the job and ledger, never a separate read of live start custody."""
    if record.get("state") == "settled":
        return "completed", reason

    from ouroboros.review_continuation import current_decisions
    from ouroboros.skill_review_runner import read_review_job

    if not current_decisions(record):
        return "running", reason
    job = read_review_job(drive_root, skill_name)
    if job.get("skill") == skill_name:
        # An attestation or a replacement still starting need not have a ledger record.
        if job.get("record_id") != record.get("record_id"):
            return "pending", "The earlier continuation has no confirmed outcome."
        if (job.get("status") == "failed" and job.get("finished_at") and job.get("terminal_reason")
                and job.get("content_hash") and job["content_hash"] == (record.get("subject") or {}).get("tree_sha")):
            return "failed", job["terminal_reason"]
    return "running", reason


def _render_ledger_review_detail(drive_root: pathlib.Path, skill_name: str, record: Dict[str, Any]) -> Dict[str, Any]:
    """One skill record rendered as the chat card's detail: the findings grouped by seat, the seats that did
    not answer, the gate's status of the verdict and the wave's accounting (paid, reused, cost). This owner
    projection is redacted; the record and the tool's return keep the reviewers' text."""
    from ouroboros.cost_projection import usd_text
    from ouroboros.review_price import skill_result_usage
    from ouroboros.review_state import load_state, review_participation
    from ouroboros.skill_review import render_skill_review_block
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_skill import legacy_actor_records, outcome_status, reviewer_models

    result = review_result(record, reused=False)
    status, findings, reason = outcome_status(result)
    job_status, reason = _history_job_status(drive_root, skill_name, record, reason)
    actors = legacy_actor_records(result)
    told = [{"model_id": a["model_id"], "slot_id": a["slot_id"], "status": a["status"], "read_by_light": a.get("read_by_light"),
             "author_wrote_to_it": a.get("author_wrote_to_it"), "raw_text": "(raw reviewer output withheld from chat; retained with the review record)"}
            for a in actors if a["status"] != "responded" or a.get("read_by_light") or a.get("author_wrote_to_it")]
    usage = skill_result_usage(drive_root, skill_name, result)
    outcome = {"skill": skill_name, "status": status, "content_hash": str((record.get("subject") or {}).get("tree_sha") or ""),
               "total_usd": usage.get("total_usd"), "total_tokens": usage.get("total_tokens"),
               "findings": [{**f, "model": f.get("model") or f.get("seat_id")} for f in findings],
               "reviewer_models": reviewer_models(result), "raw_actor_records": told, "error": reason,
               "record_id": str(record.get("record_id") or ""), "panel": dict(record.get("panel") or {})}
    markdown = sanitize_tool_result_for_log(render_skill_review_block(outcome))
    accounting = []
    # Only the whole wave's participation says whether the panel was dispatched (an answer, a malformed reply, an observed
    # or superseded operation) or proven unsent; a reservation says neither. The write-ahead paid stamp is the Max Review
    # Cycles debit alone: it can land for an unresolved start request before any POST. The price stays its own fact below.
    participation = review_participation(record)
    if participation in {"answered", "sent"}:
        accounting.append("paid panel dispatch (counts toward Max Review Cycles)")
    else:
        refusal = record.get("dispatch_refusal") or {}
        accounting.append("no panel was dispatched" + (": " + str(refusal.get("kind") or "refused") if refusal else "")
                          if participation in {"refused", "prepared", "paused"} else "panel dispatch not confirmed")
        if any(row.paid and row.review_record_id == record["record_id"] for row in
               load_state(drive_root).filter_attempts(tool_name="review_skill", task_id=record.get("task_id"))):
            accounting.append("counts toward Max Review Cycles")
    subtotal = usage.get("priced_usd")
    if subtotal is not None:
        accounting.append(f"{usd_text(subtotal)} for the priced calls")
    if (record.get("fingerprints") or {}).get("review_contract"):
        accounting.append(f"review contract {str(record['fingerprints']['review_contract'])[:12]}…")
    if accounting:
        markdown += "\n\n_Review accounting: " + "; ".join(accounting) + "._"
    return {"markdown": markdown, "status": status, "content_hash": outcome["content_hash"], "job_status": job_status}


def review_history_detail(
    drive_root: pathlib.Path, skill_name: str, job_id: str, *, task_id: str = "",
) -> Dict[str, Any]:
    """Locate ONE review by the id a chat row carries and render its markdown: a review ledger record of
    the skill (its own id, or the lifecycle job id its brief kept), else a terminal row an earlier version
    appended to ``review_history.jsonl`` (read-only, bounded). Raw reviewer text never leaves the record or
    the history file: findings are the already-normalized items, and degraded (non-responsive) reviewers are
    disclosed by model + status with a pointer instead of the raw body."""
    from ouroboros.skill_loader import _sanitize_skill_name
    from ouroboros.skill_review_output import render_skill_review_block, saved_skill_review_display
    from ouroboros.skill_review_status import (
        STATUS_BLOCKERS,
        STATUS_CLEAN,
        STATUS_PENDING,
        STATUS_WARNINGS,
    )

    if not skill_name or _sanitize_skill_name(skill_name) != skill_name or not job_id:
        return {"error": "unknown skill or review job", "status_code": 404}
    recorded = _ledger_review_detail(drive_root, skill_name, job_id)
    if recorded is not None:
        if task_id and not _task_owns_review(recorded, task_id, skill_name):
            return {"error": "Review does not belong to this task.", "status_code": 404}
        return _render_ledger_review_detail(drive_root, skill_name, recorded)
    record, lookup_status = find_history_job_bounded(
        drive_root, skill_name, job_id,
    )
    if lookup_status == "absent":
        return {"error": "no review history for skill", "status_code": 404}
    if lookup_status == "io_error":
        return {
            "error": "review history is temporarily unavailable; retry the detail",
            "status_code": 503,
        }
    if record is None:
        error = (
            "review record unavailable outside the bounded history window"
            if lookup_status == "unavailable"
            else "review record not found"
        )
        return {"error": error, "status_code": 404}
    if task_id and not _task_owns_review(record, task_id, skill_name):
        return {"error": "Review does not belong to this task.", "status_code": 404}
    raw_actors = [
        {**actor, "slot_id": str(actor.get("slot_id") or f"legacy-actor-{i}"),
         "raw_text": "(raw reviewer output withheld from chat; stored in review_history.jsonl)"}
        for i, actor in enumerate(record.get("raw_actor_records") or [], 1) if isinstance(actor, dict)
    ]
    findings = [
        {**item, "slot_id": actor["slot_id"], **({"additional": True} if actor.get("additional") else {})}
        for actor in raw_actors
        for item in (actor.get("parsed_items") or [])
        if isinstance(item, dict)
    ]
    reviewer_models = [f"{actor.get('model_id') or actor.get('model') or 'unknown'} [{actor['slot_id']}]" for actor in raw_actors]
    status = str(record.get("status") or "pending")
    terminal_reason = str(record.get("terminal_reason") or "")
    lifecycle_status = str(
        record.get("job_status") or record.get("lifecycle_status") or ""
    ).strip().lower()
    lifecycle_failed = lifecycle_status in {
        "failed", "error", "timeout", "interrupted", "cancelled",
    }
    # Interrupted/timeout/failed records carry no review verdict; surface the
    # terminal reason honestly instead of pretending a review body exists.
    error_note = (
        terminal_reason or lifecycle_status or status
        if lifecycle_failed
        else ("" if status in {
            STATUS_CLEAN, STATUS_WARNINGS, STATUS_BLOCKERS, STATUS_PENDING,
        } else (terminal_reason or status))
    )
    attempt = int(record.get("snapshot_attempt") or 1)
    outcome = saved_skill_review_display(drive_root, {
        "skill": skill_name,
        "status": status,
        "content_hash": str(record.get("content_hash") or ""),
        "findings": findings,
        "reviewer_models": reviewer_models,
        "review_round": int(record.get("review_round") or attempt),
        "snapshot_attempt": attempt,
        "snapshot_revised": bool(record.get("snapshot_revised")),
        "raw_actor_records": raw_actors,
        "error": error_note,
    })
    markdown = sanitize_tool_result_for_log(render_skill_review_block(outcome, attempt_idx=attempt))
    if any(str(actor.get("status") or "") != "responded" for actor in raw_actors):
        markdown += (
            "\n\n_A terminal reviewer slot that never started or refused has no "
            "physical-attempt ledger row; incomplete attempt coverage can therefore be final._"
        )
    # The accounting facts an earlier version put on the row ride the free-form markdown detail: the
    # response contract (SkillReviewHistoryDetailResponse) is typed to exactly four fields.
    accounting = []
    replayed = bool(record.get("replayed_from_ts"))
    if replayed:
        accounting.append(
            f"free replay of the {record.get('replayed_from_ts')} verdict; "
            "no physical reviewer dispatch for this replay"
        )
    elif record.get("paid"):
        accounting.append("paid panel dispatch (counted toward Max Review Cycles by that version)")
    if record.get("review_contract_fingerprint"):
        accounting.append(
            f"panel contract {str(record.get('review_contract_fingerprint'))[:12]}…"
        )
    if record.get("rebuttal_sha256"):
        accounting.append(f"rebuttal sha256 {str(record.get('rebuttal_sha256'))[:12]}…")
    if accounting:
        markdown += "\n\n_Review accounting: " + "; ".join(accounting) + "._"
    markdown += "\n\n_Cost: $0 (free replay)._" if replayed else "\n\n_Cost unavailable (a row of an earlier version)._"
    return {
        "markdown": markdown,
        "status": status,
        "content_hash": outcome["content_hash"],
        "job_status": str(record.get("job_status") or ""),
    }


def ledger_history_rows(drive_root: pathlib.Path, skill_name: str) -> list[Dict[str, Any]]:
    """This skill's review ledger records as the card's history rows, oldest first: the lifecycle facts the
    record's brief kept (job, group, source), the gate's status of its verdict, its panel and executions,
    and a Skills-page record's stopped seats the page itself may continue (``continuable_seats``)."""
    from ouroboros import review_ledger as ledger
    from ouroboros.review_continuation import continuable_seats
    from ouroboros.review_execution_projection import ledger_seat_executions
    from ouroboros.tools.review_change import review_result
    from ouroboros.tools.review_skill import outcome_status, reviewer_access_refusal, skill_record_rows

    rows: list[Dict[str, Any]] = []
    for row in reversed(skill_record_rows(drive_root, skill_name, limit=10)):
        try:
            record = ledger.load_record(drive_root, str(row.get("record_id") or ""))
        except ValueError:
            record = None
        if not record:
            continue
        result = review_result(record, reused=False)
        status, _findings, reason = outcome_status(result)
        facts = dict((record.get("brief") or {}).get("skill") or {})
        job_status, reason = _history_job_status(drive_root, skill_name, record, reason)
        code, _, settings_page = reviewer_access_refusal(result)
        rows.append({
            "ts": str(record.get("ts") or ""), "status": status, "review_status": status,
            "job_status": job_status, "lifecycle_status": "succeeded" if job_status == "completed" else job_status,
            "content_hash": str((record.get("subject") or {}).get("tree_sha") or ""),
            "job_id": str(facts.get("job_id") or record.get("record_id") or ""), "record_id": str(record.get("record_id") or ""),
            "group_id": str(facts.get("group_id") or ""), "source": str(facts.get("source") or ""),
            "task_id": str(record.get("task_id") or ""), "root_task_id": str(record.get("root_task_id") or ""),
            "dispatch_refusal_code": code, "dispatch_refusal_settings": settings_page,
            "terminal_reason": reason, "started_at": str(record.get("ts") or ""), "finished_at": str(record.get("ts") or ""),
            "panel": dict(record.get("panel") or {}),
            "executions": [execution for seat in record.get("rows") or [] if isinstance(seat, dict)
                           for execution in ledger_seat_executions(seat)],
            # Only the page's own reviews (``gateway.extensions._ApiReviewCtx``): a task's are its own to continue.
            **({"continuable_seats": offers} if record.get("task_id") == "api_skill_review"
               and (offers := continuable_seats(record)) else {}),
        })
    return rows


def allocate_ordinals(drive_root: pathlib.Path, skill_name: str, group_id: str, content_hash: str) -> tuple[int, int, bool]:
    """Presentation ordinals of the next review: its round in the group, its attempt on this snapshot, and
    whether the snapshot changed since the last one — counted over the group's legacy history rows and this
    skill's ledger records (never review authority: the card's title and the chat line)."""
    from ouroboros.tools.review_skill import skill_record_rows

    legacy = [row for row in load_history(drive_root, skill_name, limit=0)
              if str(row.get("group_id") or "") == group_id]
    records = skill_record_rows(drive_root, skill_name, limit=200)
    hashes = [str(row.get("content_hash") or "") for row in legacy] + [
        str((row.get("subject") or {}).get("tree_sha") or "") for row in reversed(records)]
    last = hashes[-1] if hashes else ""
    return len(hashes) + 1, hashes.count(content_hash) + 1, bool(last and last != content_hash)


def review_title(payload: Dict[str, Any]) -> str:
    content_hash = str(payload.get("content_hash") or "")[:12] or "unknown"
    revised = " — revised snapshot" if payload.get("snapshot_revised") else ""
    return (
        f"Skill review round {int(payload.get('review_round') or 1)} — "
        f"snapshot {content_hash} (attempt {int(payload.get('snapshot_attempt') or 1)})"
        f"{revised}"
    )


__all__ = ["allocate_ordinals", "find_history_job_bounded", "iter_history_rows_bounded", "ledger_history_rows", "load_history",
           "normalize_history", "review_history_path", "review_history_detail", "review_title"]
