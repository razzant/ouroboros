"""Reviewed-commit fingerprint revalidation helpers."""

from __future__ import annotations

import time
from typing import Any, Dict, Optional

from ouroboros.tools.commit_gate import _record_commit_attempt
from ouroboros.utils import append_jsonl, utc_now_iso


def _emit_review_state_event(ctx, event_type: str, **payload: Any) -> None:
    try:
        append_jsonl(ctx.drive_logs() / "events.jsonl", {
            "ts": utc_now_iso(),
            "type": event_type,
            "task_id": str(getattr(ctx, "task_id", "") or ""),
            **payload,
        })
    except Exception:
        pass


def _build_revalidation_failure(
    *,
    kind: str,
    before: Dict[str, Any],
    after: Optional[Dict[str, Any]] = None,
    author_continuation: bool = False,
) -> str:
    retry = ("Check the final files and retry this continuation with the same review_reference and author_disposition."
             if author_continuation else "Check the final files and re-run commit_reviewed on the final staged diff.")
    if kind == "revalidation_failed":
        first, last = str(before.get("fingerprint", "")), str((after or {}).get("fingerprint", ""))
        change = ("selected working files no longer match the prepared candidate (staged fingerprint unchanged)"
                  if first == last else f"the staged candidate changed (before={first[:12]}, after={last[:12]})")
    else:
        detail = before.get("reason") or (after or {}).get("reason") or "fingerprint unavailable"
        change = f"could not verify the prepared candidate ({detail})"
    return (f"⚠️ REVIEW_REVALIDATION_FAILED: {change}. No commit was made. "
            "Any saved review remains a record of its original subject. " + retry)


def handle_revalidation_failure(
    ctx,
    commit_message: str,
    commit_start: float,
    *,
    pre_fingerprint: Dict[str, Any],
    post_fingerprint: Optional[Dict[str, Any]] = None,
    kind: str,
    record_commit_attempt=_record_commit_attempt,
) -> str:
    msg = _build_revalidation_failure(kind=kind, before=pre_fingerprint, after=post_fingerprint,
                                      author_continuation=getattr(ctx, "_author_commit_source", None) is not None)
    fingerprint_status = "mismatch" if kind == "revalidation_failed" else "unavailable"
    degraded_reason = (
        pre_fingerprint.get("reason")
        or (post_fingerprint or {}).get("reason")
        or msg
    )
    _emit_review_state_event(
        ctx,
        "reviewed_attempt_revalidation_failed",
        kind=kind,
        tool=str(getattr(ctx, "_current_review_tool_name", "") or ""),
        pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""),
        post_review_fingerprint=(post_fingerprint or {}).get("fingerprint", ""),
        detail=degraded_reason,
    )
    ctx._review_advisory = []
    record_commit_attempt(
        ctx,
        commit_message,
        "blocked",
        block_reason="revalidation_failed" if kind == "revalidation_failed" else "fingerprint_unavailable",
        block_details=msg,
        duration_sec=time.time() - commit_start,
        critical_findings=[],
        advisory_findings=[],
        readiness_warnings=["The candidate must pass revalidation before committing."],
        phase="revalidation",
        pre_review_fingerprint=pre_fingerprint.get("fingerprint", ""),
        post_review_fingerprint=(post_fingerprint or {}).get("fingerprint", ""),
        fingerprint_status=fingerprint_status,
        degraded_reasons=[degraded_reason] + list(getattr(ctx, "_review_degraded_reasons", []) or []),
        triad_models=getattr(ctx, "_last_triad_models", []),
        scope_model=getattr(ctx, "_last_scope_model", ""),
        triad_raw_results=getattr(ctx, "_last_triad_raw_results", []),
        scope_raw_result=getattr(ctx, "_last_scope_raw_result", {}),
    )
    return msg
