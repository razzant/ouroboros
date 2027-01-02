"""Main-loop provider calls: request observation, retries, pricing and usage events."""

from __future__ import annotations

from ouroboros.config import NETWORK_WAIT_BACKOFF_MAX_SEC, get_finalization_grace_sec, runtime_setting  # noqa: F401 - get_finalization_grace_sec: legacy monkeypatch seam

import contextlib
import pathlib
import queue
import re
import time
from contextvars import copy_context
from dataclasses import dataclass, replace
from typing import Any, Callable, Dict, List, Optional, Tuple

import logging

from ouroboros import helper_recovery, model_concurrency
from ouroboros.llm_observability import (
    SendRefusals, _remember_llm_call as _remember_llm_call, answered_receipt, emit_empty_response,
    emit_main_call_state as _emit_main_llm_call_state, emit_main_live_log, emit_main_round_finished,
    failed_call_last, fold_retrieval_usage, host_step, persist_observed_call,
    record_main_request, record_main_response, short_error_text as _short_error_text, solve_send_mark, work_attempt,
)
from ouroboros.context_timing import timed
from ouroboros.context_anchor import sent_reply_tokens
from ouroboros.deadline_utils import (
    caller_calendar_scope, main_deadline_kwargs, owner_deadline_exhausted,
    main_transport_timeout_sec as _main_transport_timeout,
)
from ouroboros.knowledge import observed_route_stamp
from ouroboros.llm import LLMClient, LocalContextTooLargeError, add_usage
from ouroboros.llm_claudexor import (
    CODEX_CONTENT_POLICY_DENIED, CODEX_CONTENT_POLICY_DISPLAY, DAEMON_UNANSWERED_CODES, ClaudexorModelError, ClaudexorModelNotDispatched,
    codex_content_policy_denial, daemon_not_delivered, diagnostic_vendor_type, propagate_model_error, presence_refusal_unstarted,
)
from ouroboros.llm_claudexor_inputs import input_refusal_facts
from ouroboros.llm_substitution import (
    request_parameter_refusal, same_route_refusal, stamp_parameter_refusal, stamp_substitutions,
)
from ouroboros.loop_routes import declined_in_round, send_refused
from ouroboros.model_slots import send_binding_options
from ouroboros.model_wait import (
    RoundQuotaAttempt, OWNER_WORDS_WAITING, ModelWaitInterrupted, current_model_wait, model_wait_reason,
    pre_dispatch_control_reason, propagate_model_control,
)
from ouroboros.llm_stream import LATER_OUTPUT_LIMIT_USAGE_KEY, STREAM_403_WORDS, ProviderStreamError
from ouroboros.held_note_relay import LinkedRowsWithheld, queue_wait_admission, revalidate_acting
from ouroboros.primary_route_observation import error_display_fields, error_refusal_telemetry, note_content_refusal, note_error_content_refusal
from ouroboros.openai_chat_dispatch import CUSTOM_RECEIPTS_USAGE_KEY, pop_custom_validation_receipts
from ouroboros.llm_attempt import PROVIDER_POLICY_REFUSAL, ROUTING_REFUSED, ROUTING_WITHHELD, _PhysicalSendNotStarted, _is_provider_policy_refusal, is_size_refusal, single_physical_send, track_physical_attempts
from ouroboros.observability import mark_last_answer, new_call_id, new_execution_id, persist_call
from ouroboros.pricing import emit_llm_usage_event, normalize_usage_cost as _normalize_usage_cost
from ouroboros.llm_routing import _resolver_route
from ouroboros.qwencloud import qwencloud_refusal
from ouroboros.redaction import mask_for_log
from ouroboros.send_clock import main_send_scope
from ouroboros.task_pacing import main_loop_wire_options, task_chat_conversation_id
from ouroboros.task_custody import canonical_owner_root
# Keep the repeat key and reader available here to the round and finalization callers.
from ouroboros.transport_custody import (LEGACY_RESUME_SEND_KEY, RESTORED_UNKNOWN_ROUND_KEY, ProcessingNotStarted, ProviderNotDispatched, answer_on_chain,
                                        TIMEOUT_REPEAT_KEY, _capture_on_chain, _unsent_call, attempt_custody_event_fields, unreleased_engine_attempt,
                                        claim_timeout_repeat, connection_failed, engine_hold, exact_repeat_admission, remember_control_hold,
                                        LegacyResumeSend, legacy_resume_send, legacy_resume_send_available,
                                        http_response_on_chain, is_pre_dispatch_transport_failure, legacy_transport_round,
                                        outcome_unknown_on_chain, round_provider_outcome_unknown, timeout_repeat_blocked)
from ouroboros._usage_response import (CONTENT_REFUSAL_FINISH_REASONS, INTERMEDIATE_FINISH_REASONS, OUTPUT_LIMIT_FINISH_REASONS,
                                       TOOL_CALL_FINISH_REASONS, output_exhaustion_facts, provider_answer, refusal_failure_payload,
                                       reply_usability, response_finish_reason, typed_values, usage_reply_usability)
from ouroboros.usage_accounting import PhysicalAttemptContext, PhysicalAttemptPreconditionFailed, UsageAccountingError, bind_physical_attempt_context, current_usage_scope, last_physical_attempt_capture, physical_attempt_capture_from_exception
from ouroboros.physical_attempt_context import OBSERVED, observe_dispatch, with_queue_wait_admission, with_wire_admission
from ouroboros.effort_evidence import asked_and_confirmed_cache_ttl, asked_and_sent_effort
from ouroboros.transcript_prefix import note_prefix_answer, own_change_fields, refresh_attempt_prefix, served_account_fields
from ouroboros.context_budget import MAIN_REPLY_CEILING_TOKENS, MAIN_REPLY_RESERVE_TOKENS
from ouroboros.event_usage import REPORTED_TOKENS_KEY, event_token_counts
from ouroboros.window_learning import take_failed_route
from ouroboros.utils import (
    append_jsonl,
    emit_cognitive_operation_event,
    emit_log_event,
    has_log_sink,
    sanitize_tool_result_for_log,
    utc_now_iso,
)
from ouroboros.zai_chat import interrupted_batch_classification_source, private_batch_diagnostic

log = logging.getLogger(__name__)
HOST_DISPATCH_WITHHELD = "host_dispatch_withheld"
# What a Main request asks without a planned raise (``MainFitMeasurement.raised_reply_tokens``): the reserve.
MAIN_LOOP_MAX_TOKENS = MAIN_REPLY_RESERVE_TOKENS


# Per-class retry policy: TRANSIENT provider failures (finish_reason=null glitches, 429/5xx/overloaded)
# get a larger same-model attempt budget than permanent classes, because the owner deliberately runs
# single-model setups (all slots = one model, empty fallback) for clean measurement and a 3-attempt cap
# turned recoverable provider blips into whole-task "No viable fallback model configured" deaths.
# Permanent classes (auth/quota/bad_request/too large) keep failing fast. There is NO cross-model
# fallback here — the same request is retried on the SAME model. One narrower class (owner decision
# 21.10.2026, #1886): a configured API child whose stream the provider ended with an explicit timeout
# after model output gets at most ONE repeat (``TIMEOUT_REPEAT_KEY``); after it nothing more is sent on
# the round and its parent, which chose that actor, decides.
_TRANSIENT_RETRY_KINDS = frozenset({"provider_transient", "provider_incomplete_response"})
# OB-01: stamped when THIS invocation spent its same-model retry wall without a usable response; entry-cleared
# per invocation; PERMANENT classes leave it unspent. Its twin: a series of 2+ attempts (not a deadline) ended it.
RETRY_WALL_EXHAUSTED_KEY, RETRY_ATTEMPTS_SPENT_KEY = "_llm_retry_wall_exhausted", "_llm_retry_attempts_spent"
# A rate limit in a completed body (HTTP 200 with a 429 error) also cools down the model.
# Widening cooldown must not enlarge the same model's transient retry budget.
_COOLDOWN_ERROR_KINDS = _TRANSIENT_RETRY_KINDS | {"rate_limit"}
# A subscription window that is spent but heals on a timer. SSOT for the name.
# Deliberately NOT `quota_exhausted`: that class is classified PERMANENT, which is
# correct for a billing refusal (402, no credits) and wrong for a plan window whose
# only cure is waiting. Its `reset_at` is a disclosed fact, never a sleep: configured
# routes answer first, then model_wait's visible wait (or inline Presence's typed refusal).
SUBSCRIPTION_WINDOW_EXHAUSTED = "subscription_window_exhausted"
_TRANSIENT_RETRY_DEFAULT = 6
_TRANSIENT_BACKOFF_CAP_SEC = NETWORK_WAIT_BACKOFF_MAX_SEC
# Stop retrying when the remaining task deadline cannot absorb the backoff
# sleep plus a useful follow-up attempt — burning the last minutes of a task
# deadline sleeping between retries is worse than failing visibly.
_DEADLINE_RETRY_FLOOR_SEC = 10.0
# An open wait paces redials; a live primary continuation can separately earn ordinary non-delivery repeats.
TRANSPORT_WAIT_REDIAL_KEY = "_transport_wait_redial"
# A local pre-dispatch refusal's own candidate facts (``LocalContextTooLargeError.refused_candidate``), for the
# round's one strict-shrink retry; a wait's reprepare rebinds the remaining attempts' fit and send options.
REFUSED_CANDIDATE_KEY, REBOUND_SEND_KEY = "_refused_candidate", "_main_send_rebound"
# The logical round's first started frame ({"round_id", "at": monotonic}); retries, fallbacks and redials keep it.
ROUND_STARTED_KEY = "_llm_round_started"
# This call's attempts that carried the candidate its send seam admitted for my Max ask ({attempt: sha}, written by
# ``loop_routes._FirstContactHint.heard``); a timeout repeat granted over one names it and its recipient (``exact_repeat_grant``).
MAX_ASK_ATTEMPTS_KEY = "_max_ask_attempts"


def round_sent_before(usage: Dict[str, Any], round_idx: Any) -> bool:
    """Whether this logical round already started a send (``ROUND_STARTED_KEY``): its next one is prepared anew."""
    return (usage.get(ROUND_STARTED_KEY) or {}).get("round_id") == f"{usage.get('execution_id')}:round:{round_idx}"


def transient_retry_max(default_retries: int) -> int:
    """Attempt budget for transient provider failure classes.

    Tunable via OUROBOROS_TRANSIENT_RETRY_MAX (SSOT default in
    config.SETTINGS_DEFAULTS); never below the caller's default budget so
    misconfiguration cannot reduce existing resilience.
    """
    try:
        from ouroboros.config import SETTINGS_DEFAULTS
        default_value = int(SETTINGS_DEFAULTS.get("OUROBOROS_TRANSIENT_RETRY_MAX", _TRANSIENT_RETRY_DEFAULT))
    except Exception:
        default_value = _TRANSIENT_RETRY_DEFAULT
    raw = runtime_setting("OUROBOROS_TRANSIENT_RETRY_MAX", "").strip()
    try:
        value = int(raw) if raw else default_value
    except ValueError:
        value = default_value
    return max(int(default_retries), value)


def _empty_response_log_msg(usage: Dict[str, Any], is_provider_glitch: bool, exhausted: bool = False) -> str:
    """Honest message for an empty/incomplete LLM response: a transient provider
    body-error (OpenRouter 429/5xx inside an HTTP 200, surfaced as usage
    ``provider_error``) that a same-model reroute could not escape is named as
    itself, not as a blank finish_reason=null glitch, and an output-exhausted reply
    as itself. Pure: the error KIND is owned by the caller's typed assignment."""
    provider_error = usage.get("provider_error") if isinstance(usage, dict) else None
    if isinstance(provider_error, dict):
        return f"Provider returned a body error (code={provider_error.get('code')}): {provider_error.get('message')}"
    if isinstance(usage, dict) and usage.get("response_status") == "incomplete":
        return f"LLM reply ended incomplete (finish_reason={usage.get('response_finish_reason')}); its output is no result"
    if is_provider_glitch:
        return "Provider returned incomplete response (finish_reason=null)"
    if exhausted:
        return "LLM reply ended on its output limit before any visible text or tool call"
    return "LLM returned empty response (no content, no tool_calls)"


def _classify_empty_response(usage: Dict[str, Any], msg: Dict[str, Any]) -> Tuple[str, bool, bool]:
    """Classify an empty / no-tool-call response → (event_type, is_provider_glitch,
    permanent), reading the finish once (``response_finish_reason``). Structured
    overflow and a TYPED non-transient body error (WA1 kind ``provider_error``: auth /
    quota / bad_request) are PERMANENT — a same-model reroute already failed in the
    transport, so retrying here only burns the transient budget. So is output
    exhaustion, an empty reply without a body error that ended on its output limit:
    the same request ends the same way. It stays an ``llm_empty_response`` (the only
    permanent one; its kind is ``llm_output_exhausted``). So is the provider's own
    content refusal: ``provider_content_refusal``, kind ``content_filter``, a route fact.
    Only rate_limit / provider_transient body errors and a missing or null finish (a glitch) retry."""
    finish = str(response_finish_reason(usage, msg)[1] or "").strip().lower()
    body_err = usage.get("provider_error") if isinstance(usage, dict) else None
    if isinstance(body_err, dict) and body_err.get("kind") == "quota_exhausted":
        return "provider_body_error", False, True
    if finish in _STRUCTURED_CONTEXT_OVERFLOW_CODES:
        return "remote_context_overflow", False, True
    if ((isinstance(body_err, dict) and body_err.get("kind") == "content_filter")
            or (not body_err and (finish in CONTENT_REFUSAL_FINISH_REASONS
                                  or (isinstance((msg or {}).get("refusal"), str) and bool(msg["refusal"].strip()))))):
        return "provider_content_refusal", False, True
    # A refusal under its body's own status; a typed cause of another kind keeps its kind, as on an exception.
    typed_other = isinstance(body_err, dict) and any(
        _provider_code_kind(str(body_err.get(key) or "")) in ("quota_exhausted", "auth_error") for key in ("type", "code"))
    if isinstance(body_err, dict) and not typed_other:
        # The stamped answer projection is the one decision: its basis/size, never a re-read of the normalized
        # negative reason (#3858), whose quoted and history rows are no party of the current answer. A projection
        # whose only size row is a negative ("excluded") is no recognition; an unprojected body keeps the legacy read.
        projected = body_err.get("answer")
        if isinstance(projected, dict):
            size = projected.get("size")
            # "excluded" is the negative reason: a size row that states no number this attempt may take.
            excluded = isinstance(size, dict) and size.get("source") == "excluded"
            recognized = bool(projected.get("basis")) or (bool(size) and not excluded)
        else:
            recognized = is_size_refusal(body_err)
        if recognized:
            return "remote_context_overflow", False, True
    if not body_err and finish in OUTPUT_LIMIT_FINISH_REASONS:
        return "llm_empty_response", False, True
    is_provider_glitch = not finish
    transient_body = isinstance(body_err, dict) and body_err.get("kind") in ("rate_limit", "provider_transient")
    permanent = bool(body_err) and not transient_body
    event_type = "provider_body_error" if permanent else "provider_incomplete_response" if is_provider_glitch else "llm_empty_response"
    return event_type, is_provider_glitch, permanent


def _attempt_loop_budget(max_retries: int, attempt_cap: Optional[int]) -> int:
    """Attempt-loop ceiling. Normally ``transient_retry_max(max_retries)``; when
    ``attempt_cap`` is set (F1 fallback candidate), cap the WHOLE loop (every error class)
    to a small total so the chain tries a candidate a fixed couple of times then moves on.
    Applied only to candidates; the primary passes None and keeps its full budgets."""
    budget = transient_retry_max(max_retries)
    return budget if attempt_cap is None else max(1, min(int(budget), int(attempt_cap)))


def _record_and_emit_empty_response(
    *, usage, msg, accumulated_usage, event_queue, drive_logs, task_id, execution_id,
    round_id, llm_call_id, round_idx, attempt, model, task_type, content, tool_calls,
    request_ref, response_ref, transient_budget, context_fit_event_fields,
    task_attempt=None, attempts=None, role="",
) -> tuple:
    """Classify an empty / no-tool-call response, log + emit its events, and stamp
    accumulated_usage (last error / execution_status / reason_code / F1 cooldown kind).
    Returns ``(event_type, is_provider_glitch, permanent)`` for the caller's retry
    decision. Extracted from call_llm_with_retry to keep that loop readable."""
    from ouroboros.route_choice import primary_wait_holds

    finish_reason = response_finish_reason(usage, msg)[1]
    body_error = usage.get("provider_error") if isinstance(usage, dict) and isinstance(usage.get("provider_error"), dict) else {}
    event_type, is_provider_glitch, permanent = _classify_empty_response(usage, msg)
    unproven_access = body_error.get("unproven_access_kind")
    held_access = unproven_access if unproven_access and primary_wait_holds(getattr(current_model_wait(), "tool_context", None), role) else ""
    if held_access:  # a returned body may report an access error without proving there was no work
        event_type, is_provider_glitch, permanent = "provider_body_error", False, True
    body_ids = (usage.get("ledger_attempt_ids") or ()) if event_type == "remote_context_overflow" else ()
    refused_send = attempts.close(None, accumulated_usage, refused_body_ids=body_ids) if attempts is not None else None
    exhausted = event_type == "llm_empty_response" and permanent  # the classifier's output exhaustion
    refused = event_type == "provider_content_refusal"
    words = note_content_refusal(accumulated_usage, usage, msg) if refused else {}  # its own words, for its round's row
    log_msg = (f"The provider's content filter stopped this request (finish_reason={finish_reason})" if refused
               else _empty_response_log_msg(usage, is_provider_glitch, exhausted))
    log.warning("%s%s", log_msg, "; not retried by this loop" if permanent else f", attempt {attempt + 1}/{transient_budget}")
    emit_empty_response(
        event_type, event_queue=event_queue, drive_logs=drive_logs,
        base={"task_id": task_id, "execution_id": execution_id, "round_id": round_id, **_scope_lineage(),
              "llm_call_id": llm_call_id, "round": round_idx, "attempt": attempt + 1,
              "model": model, "finish_reason": finish_reason, "task_attempt": task_attempt,
              # The endpoint and typed HTTP-200 error distinguish same-model provider incidents (#468).
              "response_provider": usage.get("response_provider"),
              "provider_error_kind": body_error.get("kind"),
              **words, **context_fit_event_fields, **({"refused_send": refused_send,
                 "physical_attempt_id": refused_send["physical_attempt_id"]} if refused_send else {})},
        task_type=task_type, now=utc_now_iso,
        details={"content": content, "tool_calls": tool_calls,
                 "request_ref": request_ref, "response_ref": response_ref},
    )
    if event_type == "remote_context_overflow":
        status, reason, kind = "infra_failed", "llm_api_error", "context_overflow"
    else:
        status = "infra_failed" if (is_provider_glitch and not permanent) else "failed"
        reason = event_type
        # Failure kind surfaced to recovery on empty/body-error replies; exhaustion never triggers transient recovery.
        kind = held_access or ("llm_output_exhausted" if exhausted else "content_filter" if refused
                              else _cooldown_kind_for_empty_response(body_error, event_type))
    accumulated_usage.update({
        "_last_llm_error": _short_error_text(log_msg), "execution_status": status,
        "reason_code": reason, "_last_llm_error_kind": kind, "_last_llm_attempt_custody": "",  # a response arrived
    })
    accumulated_usage.pop("_last_llm_retry_after_sec", None)
    accumulated_usage.pop("_last_llm_other_clean_accounts", None)
    if exhausted:  # this attempt's own facts for the next round's host fact (loop.run_llm_loop)
        capture = last_physical_attempt_capture()  # the response's own receipt, read as send_clock reads it
        sent = capture.max_completion_tokens if capture is not None and capture.state in {"settled", "dispatched"} else None
        accumulated_usage["_last_llm_output_exhausted"] = output_exhaustion_facts(usage, sent)
    from ouroboros.loop_transport import stamp_owner_provider_message
    failure = accumulated_usage["_last_llm_failure"] = accumulated_usage.get("_last_llm_call_meta", {})
    stamp_owner_provider_message(accumulated_usage, {"message": words.get("provider_message")} if refused else body_error)
    failure.update(failure_code=kind, error=accumulated_usage["_last_llm_error"])
    if unproven_access:
        failure["connection_refusal_unproven"] = True
    stamp_parameter_refusal(failure, body_error.get("request_parameter_code"), body_error.get("refused_output_limit"))
    finish = str(finish_reason or "").strip().lower()
    failure.pop("size_finish", None)
    if event_type == "remote_context_overflow" and not body_error and finish in _STRUCTURED_CONTEXT_OVERFLOW_CODES:
        failure["size_finish"] = finish  # this empty reply's own size finish (``context_window.record_start_refusal``)
    helper_recovery.record_failed_repeat(accumulated_usage)
    return event_type, is_provider_glitch, permanent


def _cooldown_kind_for_empty_response(body_error: Dict[str, Any], event_type: str) -> str:
    """Pick the failure kind exposed on an empty/body-error response, preferring the validated
    provider body-error kind (e.g. `rate_limit` / `provider_transient`) over `event_type`."""
    body_kind = str(body_error.get("kind") or "")
    if body_kind == "quota_exhausted":
        return body_kind
    if body_error and _output_or_body_size_message(str(body_error.get("message") or "")):
        return "request_too_large"
    return body_kind if body_kind in _COOLDOWN_ERROR_KINDS else event_type


def _retry_backoff_sec(attempt: int, is_transient: bool) -> float:
    from ouroboros.failure_classification import jittered_backoff_sec
    cap = _TRANSIENT_BACKOFF_CAP_SEC if is_transient else 30.0
    return jittered_backoff_sec(min(2.0 ** attempt * 4, cap), cap_sec=cap)


def _sleep_within_deadline(
    seconds: float, deadline_ts: Optional[float], *, wake_check: Optional[Callable[[], bool]] = None,
) -> bool:
    """Sleep ``seconds`` if the task deadline (epoch seconds) allows another
    attempt afterwards. Returns False — without sleeping — when the remaining
    time budget cannot absorb the backoff, signalling the caller to stop.
    Optional owner input or a typed control may interrupt the wait early."""
    if deadline_ts and float(deadline_ts) - time.time() < float(seconds) + _DEADLINE_RETRY_FLOOR_SEC:
        return False
    if wake_check is not None:
        from ouroboros.loop_transport import interruptible_wait_sleep

        return not interruptible_wait_sleep(seconds, wake_check)
    time.sleep(float(seconds))
    return True


def _emit_retry_deadline_exhausted(
    drive_logs: pathlib.Path, *, task_id: str, execution_id: str, round_id: str,
    round_idx: int, attempt: int, model: str, error_kind: str,
) -> None:
    """Durable record that retries stopped because the deadline could not
    absorb another backoff sleep (emitted by BOTH transient failure paths)."""
    append_jsonl(drive_logs / "events.jsonl", {
        "ts": utc_now_iso(), "type": "llm_retry_deadline_exhausted",
        "task_id": task_id, "execution_id": execution_id, "round_id": round_id,
        "round": round_idx, "attempt": attempt + 1,
        "model": model, "error_kind": error_kind,
    })


def _deadline_not_dispatched(
    deadline_ts: Optional[float], accumulated_usage: Dict[str, Any],
    drive_logs: pathlib.Path, *, task_id: str, model: str, round_idx: int,
    event_queue: Optional[queue.Queue] = None, llm_call_id: str = "",
    task_attempt: Any = None, execution_id: str = "", round_id: str = "",
    reserve_sec: Optional[float] = None,
) -> bool:
    # ``None`` preserves the low-level helper's raw-deadline contract.  The
    # production round dispatcher supplies the finalization reserve explicitly;
    # direct callers such as retry diagnostics can still exercise a first
    # admitted attempt and let the retry backoff gate stop the next one.
    if not owner_deadline_exhausted(deadline_ts=deadline_ts, reserve_sec=0.0 if reserve_sec is None else reserve_sec):
        return False
    if llm_call_id:
        timed("event_put", emit_cognitive_operation_event, event_queue, task_id=task_id, operation_id=llm_call_id,
              phase="failed", kind="llm", task_attempt=task_attempt, execution_id=execution_id, round_id=round_id)
    # The current refusal and the older unresolved attempt are separate facts.
    accumulated_usage.update(_last_llm_retry_same_request=False, execution_status="infra_failed",
                             reason_code="deadline_exhausted")
    if not (legacy_transport_round(accumulated_usage) is not None
            and accumulated_usage.get("_last_llm_error_kind") == "provider_outcome_unknown"):
        accumulated_usage.update(_last_llm_error_kind="deadline_exhausted",
                                 _last_llm_error="owner deadline exhausted before dispatch")
    append_jsonl(drive_logs / "events.jsonl", {
        "ts": utc_now_iso(),
        "type": "llm_not_dispatched",
        "task_id": task_id,
        "round": round_idx,
        "model": model,
        "reason_code": "deadline_exhausted",
    })
    return True


@dataclass
class _LlmErrorContext:
    task_id: str
    task_type: str
    execution_id: str
    round_id: str
    llm_call_id: str
    round_idx: int
    attempt: int
    model: str
    request_ref: Optional[Dict[str, Any]]
    drive_logs: pathlib.Path
    event_queue: Optional[queue.Queue]
    accumulated_usage: Dict[str, Any]
    context_fit_event_fields: Optional[Dict[str, Any]] = None
    task_attempt: Any = None
    deadline_ts: Optional[float] = None
    max_retries: int = 0
    transient_budget: int = 0
    owner_input_check: Optional[Callable[[], List[str]]] = None  # unread owner input ids: a granted repeat yields to them
    requested_profile: Optional[str] = None
    model_role: str = ""
    round_entry: bool = False  # a configured fallback trial keeps its own bounded retry wall
    use_local: Optional[bool] = None  # the asked route's locality, for its failure row
    configured_api_child: bool = False  # its parent chose this exact API actor (``TIMEOUT_REPEAT_KEY``)
    prior_attempt_id: Optional[str] = None  # the attempt last captured before this call began (``_own_capture``)
    refused_send: Optional[Dict[str, Any]] = None  # the two counts of the refused send this error names (``SendRefusals.close``)
    plain_request_follows: bool = False  # a letter's one send a strict template refused (``local_role_order``)


@dataclass(frozen=True)
class LlmErrorClassification:
    kind: str
    retry_same_request: bool
    status_code: Optional[int] = None
    provider_code: str = ""
    # Wall-clock seconds until the failure can heal, when the provider states it.
    # Set only by classes whose recovery is a KNOWN INSTANT (a subscription window
    # reset), never by classes whose recovery is guesswork — those keep the ordinary
    # exponential backoff.
    retry_after_sec: Optional[float] = None
    reset_at: str = ""
    # A size refusal's recognition basis (``context_budget.size_refusal``) and the ``(speaker, sentence)`` that carried it.
    basis: str = ""
    said: Tuple[str, str] = ("", "")
    # A client refusal no typed code explains: only such an answer may be recognised by a cited declared limit.
    untyped: bool = False


from ouroboros.context_budget import (  # one overflow vocabulary for every seam
    CONTEXT_OVERFLOW_CODES as _STRUCTURED_CONTEXT_OVERFLOW_CODES,
    OUTPUT_OR_BODY_SIZE_MARKERS, SIZE_REFUSAL_STATUSES,
    output_or_body_size_message as _output_or_body_size_message, size_refusal,
)
from ouroboros.size_refusal import cited_size_refusal
_FORCED_INCOMPLETE_FINISH_REASONS = (_STRUCTURED_CONTEXT_OVERFLOW_CODES | OUTPUT_LIMIT_FINISH_REASONS
                                     | TOOL_CALL_FINISH_REASONS | INTERMEDIATE_FINISH_REASONS)


def forced_response_is_incomplete(response_meta: Optional[Dict[str, Any]], *, completion_request: bool = False) -> bool:
    """Return whether a forced provider response is not a complete final. ``completion_request`` waives
    exactly the reply's one completion call (its count and tool-call finish) and a provider length cut
    (owner 30 Oct, A: a whole request is the author's act; its own parse refuses a cut inside it, and
    ``forced_response_cut`` keeps the fact); an overflowed or null-finished response stays incomplete.
    The response facts are read, never rewritten."""
    if not isinstance(response_meta, dict):
        return False
    finish_reason = response_meta.get("finish_reason")
    reasons = _FORCED_INCOMPLETE_FINISH_REASONS - (
        TOOL_CALL_FINISH_REASONS | OUTPUT_LIMIT_FINISH_REASONS if completion_request else frozenset())
    if reply_usability(finish_reason, response_meta.get("response_status"), {}) == "unusable":
        return True
    return int(response_meta.get("tool_call_count") or 0) > int(completion_request) or (
        response_meta.get("finish_reason_present") is True
        and (
            finish_reason is None
            or str(finish_reason).strip().lower() in reasons
        )
    )


def forced_response_cut(response_meta: Optional[Dict[str, Any]]) -> str:
    """The provider's output-limit finish of a forced response, '' when it named none."""
    meta = response_meta if isinstance(response_meta, dict) else {}
    finish = str(meta.get("finish_reason") or "").strip().lower()
    return finish if meta.get("finish_reason_present") is True and finish in OUTPUT_LIMIT_FINISH_REASONS else ""


from ouroboros.llm_probe import BILLING_CREDIT_CODES as _BILLING_CREDIT_CODES
from ouroboros.route_health import ANTHROPIC_BYOK_LOW_CREDIT_PHRASE as _BYOK_LOW_CREDIT
_NON_RETRYABLE_PROVIDER_MARKERS = {
    "quota_exhausted": (
        *_BILLING_CREDIT_CODES, _BYOK_LOW_CREDIT, "insufficient credits", "insufficient_credit",
        "quota exceeded", "billing", "payment required", "402",
    ),
    "auth_error": ("invalid_api_key", "unauthorized", "forbidden", "401", "403"),
    "request_too_large": (*OUTPUT_OR_BODY_SIZE_MARKERS, "too many tokens"),
    "bad_request": (
        "badrequest", "bad request", "conversation must end with a user message",
        "prefill", "unsupported", "invalid request", "400",
    ),
}
# Parts of names too (``billing_report``): in a sentence only the word itself counts, and none beside a status of the request.
_BARE_WORDS = frozenset({"billing", "unauthorized", "forbidden"})
#: A client refusal's kind where only its HTTP status says it.
_REFUSED_STATUS_KINDS = {400: "bad_request", 401: "auth_error", 402: "quota_exhausted", 403: "auth_error", 422: "bad_request"}
from ouroboros.failure_classification import (
    RECEIVED_SERVER_CODES,
    RETRYABLE_PROVIDER_CODES as _RETRYABLE_PROVIDER_CODES,
    RETRYABLE_PROVIDER_MARKERS as _RETRYABLE_PROVIDER_MARKERS,
    exception_provider_code as _fc_exception_provider_code,
    exception_status_code as _exception_status_code,
    is_rate_limit_text as _is_rate_limit_text,
    provider_code_kind as _fc_provider_code_kind,
    classify_claudexor_failure_fact, extract_retry_after_sec,
)

is_rate_limit_text = _is_rate_limit_text  # public SSOT aliases for the safety lane
NON_RETRYABLE_PROVIDER_MARKERS = _NON_RETRYABLE_PROVIDER_MARKERS


def _provider_code_kind(provider_code: str) -> str:
    return _fc_provider_code_kind(provider_code, _NON_RETRYABLE_PROVIDER_MARKERS)


def _exception_provider_code(values: List[str], body_values: List[str], size_family: bool) -> str:
    return _fc_exception_provider_code(
        values, body_values, size_family,
        structured_overflow_codes=_STRUCTURED_CONTEXT_OVERFLOW_CODES,
        non_retryable_markers=_NON_RETRYABLE_PROVIDER_MARKERS,
    )


def _exception_provider_message(exc: Exception, safe_error: str = "") -> str:
    """The Logs diagnostic of a failure: the innermost party's own sentence (``provider_answer``), sanitized and
    truncated, else the exception's printed form. Two refusals can share a status and code (a content-filter block,
    a rejected field), so the durable event keeps the words; never the owner row or an input to classification."""
    if codex_content_policy_denial(exc):
        return CODEX_CONTENT_POLICY_DISPLAY
    if closed := private_batch_diagnostic(exc):
        return closed
    if isinstance(exc, ProviderStreamError) and (closed := exc.display_message):
        return closed
    engine = getattr(exc, "problem", None)  # an engine-typed problem's own message is its Logs diagnostic
    return mask_for_log(provider_answer(exc).innermost()[1] or str(
        (engine.get("message") if isinstance(engine, dict) else "") or safe_error or "").strip())[:600]


def classify_llm_exception(exc: Exception, safe_error: str = "") -> LlmErrorClassification:
    """Classify provider errors without changing model/request semantics."""
    if (source := interrupted_batch_classification_source(exc)) is not None:
        return classify_llm_exception(source)

    safe = safe_error or sanitize_tool_result_for_log(repr(exc))
    if getattr(exc, "processing_refusal_conflict", False):
        return LlmErrorClassification("provider_outcome_unknown", False, _exception_status_code(exc))
    if isinstance(exc, ProcessingNotStarted):
        return LlmErrorClassification("provider_error", False, _exception_status_code(exc))
    from ouroboros.route_health import API_KEY_AUTH, API_KEY_WAIT_REASONS, ApiKeyBodyRefusal, api_key_refusal_reason, provider_content_refusal
    status_code = _exception_status_code(exc)
    refusal_status = None if getattr(exc, "stream_rejected", False) else status_code
    stream = isinstance(exc, ProviderStreamError)
    if (exc.stream_403_display_kind == "content_filter" if stream else
            status_code == 403 and http_response_on_chain(exc) and provider_content_refusal(provider_answer(exc), status_code)):
        return LlmErrorClassification("content_filter", False, status_code, "content_filter")
    if getattr(getattr(exc, "physical_attempt_capture", None), "refused_key", ""):
        return LlmErrorClassification("quota_exhausted", False, status_code, "openrouter_key_limit")
    reason = model_wait_reason(exc)
    if not reason and ((stream and not exc.explicit_timeout and refusal_status in {None, 400})
                       or (not stream and refusal_status == 400 and http_response_on_chain(exc))):
        # A typed access refusal controls routing even when prior work disqualifies it from key recovery.
        answer = provider_answer(refusal_failure_payload(exc))
        if answer.walk_complete:
            reason = api_key_refusal_reason(refusal_status, answer.own_codes(), answer=answer,
                provider=getattr(_capture_on_chain(exc), "provider", ""), qwencloud=getattr(exc, "qwencloud_attempt", False))
    if reason in API_KEY_WAIT_REASONS:
        auth = reason == API_KEY_AUTH
        vendor, code = exc.profile_refusal if isinstance(exc, ApiKeyBodyRefusal) else ("", "")
        if not auth and getattr(exc, "qwencloud_attempt", False):
            vendor, code = qwencloud_refusal(refusal_status, typed_values(exc, provider_answer(exc)))
        return LlmErrorClassification("auth_error" if auth else "quota_exhausted", False, refusal_status, code if vendor == "billing" else "")
    if getattr(exc, "stream_rejected", False): return LlmErrorClassification("provider_error", False)  # complete wire judged unusable: a local verdict, never a same-model repeat
    if isinstance(exc, LinkedRowsWithheld):  # the host's own refusal after a queue wait: a next attempt, if any, prepares anew
        return LlmErrorClassification("provider_error", getattr(exc, "retryable", True), None, exc.code)
    if str(getattr(exc, "code", "")).startswith("ollama_") and hasattr(exc, "retryable"):
        return LlmErrorClassification(exc.kind, exc.retryable, _exception_status_code(exc), exc.code,
                                      retry_after_sec=extract_retry_after_sec(exc) if exc.retryable else None)
    if isinstance(exc, ClaudexorModelNotDispatched) and not exc.operation_id and exc.code in DAEMON_UNANSWERED_CODES:
        settled = getattr(getattr(exc, "physical_attempt_capture", None), "state", None) == "settled"
        return LlmErrorClassification("transport_unavailable", not settled, status_code, exc.code)
    if getattr(exc, "code", "") == "model_outcome_unknown":
        return LlmErrorClassification("provider_outcome_unknown", False)
    if getattr(exc, "code", "") == "credit_dispatch_not_admitted":
        kind = HOST_DISPATCH_WITHHELD if getattr(exc, "credit_withheld_before_create", False) else "provider_error"
        return LlmErrorClassification(kind, False, status_code, exc.code)
    if (code := getattr(exc, "code", "")) in (ROUTING_WITHHELD, ROUTING_REFUSED):  # the routing rules' own refusal
        kind = HOST_DISPATCH_WITHHELD if code == ROUTING_WITHHELD else PROVIDER_POLICY_REFUSAL  # lost consent: no walk
        return LlmErrorClassification(kind, False, status_code, code)
    if getattr(exc, "tool_exchange_refused", False):  # a local chat template refused the tool exchange (local_role_order)
        return LlmErrorClassification("bad_request", False, _exception_status_code(exc), "tool_exchange_refused")
    if codex_content_policy_denial(exc):
        return LlmErrorClassification(CODEX_CONTENT_POLICY_DENIED, False, _exception_status_code(exc), exc.code)
    if getattr(exc, "code", "") == "model_substituted": return LlmErrorClassification("model_substituted", False, 0, exc.code)  # a well-formed request the route answered with another model: chain-eligible, never cools the requested one
    answer = provider_answer(exc)
    if _is_provider_policy_refusal(exc):
        pcode = _exception_provider_code(typed_values(exc, answer), answer.own_codes(), not status_code or status_code in SIZE_REFUSAL_STATUSES)
        return LlmErrorClassification(PROVIDER_POLICY_REFUSAL, False, status_code, pcode or PROVIDER_POLICY_REFUSAL)
    if (cx := classify_claudexor_failure_fact(exc, status_code)) is not None:
        if cx[0] == "context_overflow":
            said = (size_refusal(answer, status_code, [cx[3]]) or (*[""] * 2, *answer.innermost()))[2:]
            return LlmErrorClassification("context_overflow", False, cx[2], cx[3], basis="typed", said=said)
        return LlmErrorClassification(cx[0], cx[1], cx[2], cx[3], retry_after_sec=cx[4], reset_at=cx[5])
    if getattr(exc, "code", "") in {"unsupported_parameter", "invalid_continuation", "auth_changed", "model_unavailable", "model_source_unavailable", "model_catalog_identity_mismatch", "model_capability_refused", "model_retry_invalid", "input_requirements_unmet", "remote_media_unconfirmed"}:  # the last two: a request's inline originals, no repeat (``vision_routing.model_input_refusal``)
        return LlmErrorClassification("bad_request", False, status_code, exc.code)
    if getattr(exc, "code", "") in {"auth_required", "auth_unavailable", "auth_refresh_failed"}:
        return LlmErrorClassification("auth_error", False, status_code, exc.code, retry_after_sec=extract_retry_after_sec(exc))
    if isinstance(exc, LocalContextTooLargeError):
        return LlmErrorClassification("context_overflow", False)
    # A reset forecast is evidence, not proof that an unavailable pool exhausted quota.
    wcode, reset_at = str(getattr(exc, "code", "") or ""), str(getattr(exc, "reset_at", "") or "")
    retry_after = extract_retry_after_sec(exc)
    if wcode == SUBSCRIPTION_WINDOW_EXHAUSTED:
        return LlmErrorClassification(wcode, False, status_code, retry_after_sec=retry_after, reset_at=reset_at)
    if wcode == "credential_pool_exhausted" and (reset_at or reason):
        return LlmErrorClassification("provider_error", False, status_code, wcode, reset_at=reset_at)
    # The final status sets the family: only a client refusal, or an answer with no status, is read for size.
    size_family = not status_code or status_code in SIZE_REFUSAL_STATUSES
    values = typed_values(exc, answer)
    provider_code = _exception_provider_code(values, answer.own_codes(), size_family)
    # Legacy Claudexor fallback (engines predating problem.context.failure).
    vendor_code = str(getattr(exc, "type", None) or "").lower()
    if (wcode == "provider_failed" and getattr(exc, "provider_response_received", False) is True
            and vendor_code in RECEIVED_SERVER_CODES and (not status_code or 500 <= status_code <= 599)
            and (getattr(exc, "retryable", False) is True or (not status_code
                and isinstance(exc, ClaudexorModelError) and (exc.problem.get("context") or {}).get("stage") in {"event", "terminal"}
                and getattr(physical_attempt_capture_from_exception(exc), "state", None) == "settled"))):
        return LlmErrorClassification("provider_transient", True, status_code, vendor_code, retry_after_sec=retry_after)
    # The printout can repeat the rejected input even when the validator stated no sentence of its own; a pool refusal's names accounts.
    printed = "" if answer.validator_echo or wcode == "credential_pool_exhausted" else safe
    said = "\n".join(text for _, text, history in answer.said if not history)
    low = (said or printed).lower()
    # A connection that broke or never opened brought no words of the provider's; and the numbers any failure with an
    # unknown outcome prints (bytes received, the column where a body was cut off) are no codes.
    broken = not status_code and not said and (connection_failed(exc) or is_pre_dispatch_transport_failure(exc))
    if not status_code and not said and outcome_unknown_on_chain(exc):
        low = re.sub(r"\d+", " ", low)
    if size_family and provider_code.lower() in _STRUCTURED_CONTEXT_OVERFLOW_CODES:
        return LlmErrorClassification("context_overflow", False, status_code, provider_code, basis="typed",
                                      said=(size_refusal(answer, status_code, [provider_code]) or (*[""] * 2, *answer.innermost()))[2:])
    if getattr(exc, "qwencloud_attempt", False):  # this send's own target was QwenCloud's (ouroboros.qwencloud)
        vendor, vendor_code = qwencloud_refusal(status_code, values)
        if vendor:  # its token-rate quota waits like any rate limit; its billing refusals are final
            return LlmErrorClassification("provider_transient" if vendor == "rate" else "quota_exhausted", vendor == "rate", status_code, vendor_code, retry_after_sec=retry_after if vendor == "rate" else None)
    if kimi := getattr(exc, "kimi_code_refusal", None):  # only its transient membership check keeps a Retry-After
        transient = kimi[0] == "provider_transient"
        return LlmErrorClassification(kimi[0], transient, status_code, provider_code, reset_at=reset_at, said=kimi[1:],
                                      retry_after_sec=retry_after if transient else None)
    bare = _BARE_WORDS if status_code in (400, 404, 422) else ()
    provider_kind = _provider_code_kind(provider_code)
    # Named codes and numeric auth/quota codes are typed authority. Only a
    # numeric code that maps to generic bad_request defers to the semantic body
    # classifiers below, which can distinguish output/context failures.
    if provider_kind and (provider_code, provider_kind) != ("400", "bad_request"):
        return LlmErrorClassification(provider_kind, False, status_code, provider_code)
    if (provider_code.lower() in _RETRYABLE_PROVIDER_CODES or status_code == 429
            or (not status_code and not broken and _is_rate_limit_text(low))):
        return LlmErrorClassification("provider_transient", True, status_code, provider_code, retry_after_sec=retry_after)
    if size := size_refusal(answer, status_code, printed=printed):  # size evidence outranks output words on the same answer
        return LlmErrorClassification("context_overflow", False, status_code, size[1] or provider_code, basis=size[0], said=size[2:])
    # A refusal the provider's own code and wording explain is no untyped client refusal, so the secondary
    # cited-number step (``context_anchor.cited_limit_refusal``, untyped only) and raw exception repr take nothing
    # from a previous answer it only cites (#3858).
    # SDK printouts can repeat a rejected parameter or a validator's echoed request, neither is a size limit.
    typed_param = cited_size_refusal(answer) or (status_code in (400, 422) and bool(request_parameter_refusal(exc)[1]))
    untyped = status_code in SIZE_REFUSAL_STATUSES and not typed_param
    output_texts = (*(row[1] for row in answer.said), *(() if typed_param else (printed,)))
    if size_family and any(_output_or_body_size_message(text) for text in output_texts):
        return LlmErrorClassification("request_too_large", False, status_code, provider_code, untyped=untyped)
    # Keep the size/output-limit rules above. Claudexor's accepted-response terminal can name an ordinary
    # rejected field with no HTTP status; neither a generic engine failure nor a diagnostic label proves one.
    if (not status_code and wcode in {"provider_failed", "invalid_request"} and isinstance(exc, ClaudexorModelError)
            and not exc.retryable and getattr(exc, "provider_response_received", False) is True
            and request_parameter_refusal(exc)[0]):
        return LlmErrorClassification("bad_request", False, status_code, provider_code)
    if provider_kind:
        return LlmErrorClassification(provider_kind, False, status_code, provider_code, untyped=untyped)
    server_side = status_code == 408 or (status_code is not None and 500 <= status_code <= 599)
    if not server_side and not broken:  # words name a refusal only where nothing firmer speaks
        for kind, markers in _NON_RETRYABLE_PROVIDER_MARKERS.items():
            # A known final status is the status: digits inside a sentence (a count like 4026546) never restate it.
            if any(not status_code and re.search(rf"\b{marker}\b", low) if marker.isdigit()
                   else re.search(rf"(?<![_-]){marker}(?![_-])", low) if marker in _BARE_WORDS else marker in low
                   for marker in markers if marker not in bare):
                return LlmErrorClassification(kind, False, status_code, provider_code, untyped=untyped)
    if kind := _REFUSED_STATUS_KINDS.get(status_code):
        return LlmErrorClassification(kind, False, status_code, provider_code, untyped=untyped)
    if server_side:
        return LlmErrorClassification("provider_transient", True, status_code, provider_code, retry_after_sec=retry_after)
    if status_code is not None and 400 <= status_code <= 499:
        return LlmErrorClassification("provider_error", False, status_code, provider_code)
    capture = getattr(exc, "physical_attempt_capture", None)
    if outcome_unknown_on_chain(exc):
        # The provider may still finish a request whose socket outcome is
        # unknown, even when an earlier usage frame settled its exact price.
        # Money does not establish a terminal response. Typed provider errors
        # above retain their existing classifications and retry policy.
        return LlmErrorClassification(
            "provider_outcome_unknown", False, status_code, provider_code,
        )
    if (  # no attempt yet: a file's engine silent while its send was prepared (``llm_claudexor.observe_inline_inputs``)
        (str(getattr(capture, "state", "") or "") == "released" or capture is None and isinstance(exc, ClaudexorModelNotDispatched))
        and str(getattr(capture, "provider", "") or "") != "local"
        and not bool(getattr(capture, "route_is_loopback", False))
        and is_pre_dispatch_transport_failure(exc) and not model_wait_reason(exc)  # an engine resource verdict is no outage
    ):
        # Typed $0 fact: the request never reached a REMOTE provider (released custody + typed pre-dispatch
        # failure). Retrying the same request is free and safe; the engine's not-delivered receipt repeats within
        # the ordinary bound (``_stop_after_llm_error``), other pacing is the round-level episode's in loop.py. A local
        # provider's connect failure stays on the generic path — a stopped local server is not a network outage worth
        # waiting out — and so does a loopback OpenAI-compatible route (Ollama / LM Studio / vLLM): its provider
        # stamp is remote-shaped but the server is on this host.
        return LlmErrorClassification(
            "transport_unavailable", True, status_code, provider_code,
        )
    if any(marker in low for marker in _RETRYABLE_PROVIDER_MARKERS):
        return LlmErrorClassification("provider_transient", True, status_code, provider_code, retry_after_sec=retry_after)
    return LlmErrorClassification("provider_error", True, status_code, provider_code, retry_after_sec=retry_after)


def _scope_lineage() -> Dict[str, str]:
    """The producer's own known lineage, never a history walk."""
    scope = current_usage_scope()
    return {key: str(getattr(scope, key)) for key in ("root_task_id", "parent_task_id") if getattr(scope, key, "")}


def _record_llm_call_error(
    error: Exception, ctx: _LlmErrorContext, *, held: bool | None = None,
) -> bool:
    """Record the round failure and decide whether the caller may retry the unchanged request."""
    safe_error = sanitize_tool_result_for_log(repr(error))
    held = unreleased_engine_attempt(error) if held is None else held
    if (held and not getattr(error, "operation_id", "") and getattr(error, "code", "") in DAEMON_UNANSWERED_CODES
            and error.physical_attempt_capture.state != "settled"):
        trial = getattr(getattr(current_model_wait(), "tool_context", None), "_in_fallback_trial", False)
        held = trial and ctx.attempt + 1 >= ctx.transient_budget  # the acting model can redial, a spent fallback cannot
    if held:
        code = getattr(error, "control_reason", "") or getattr(error, "code", "")
        classification = LlmErrorClassification(HOST_DISPATCH_WITHHELD, False, _exception_status_code(error), code)
    else:
        classification = classify_llm_exception(error, safe_error)
    private_batch = private_batch_diagnostic(error)
    policy_words = STREAM_403_WORDS.get(classification.kind)  # a policy refusal's diagnostic may quote the input
    # Shared first-round no-send observation; inline Presence consumes it under its own separate retry policy.
    ctx.accumulated_usage["_presence_pre_dispatch_only"] = bool(ctx.accumulated_usage.get("_presence_pre_dispatch_only", True) and presence_refusal_unstarted(error, ctx.round_idx))
    display_fields = error_display_fields(error)
    provider_message = private_batch or policy_words or _exception_provider_message(error, safe_error)
    # Display metadata must not enter the classifier's text heuristics.
    private_frame = isinstance(error, ProviderStreamError) and error.numeric_stream_403
    if held:
        display_fields["attempt_not_released"] = True
        if isinstance(original := getattr(error, "original_refusal", None), ClaudexorModelError):
            display_fields["original_refusal"] = {"operation_id": original.operation_id, "code": original.code}
    if vendor_type := diagnostic_vendor_type(error):
        display_fields["diagnostic_vendor_type"] = vendor_type
    if isinstance(error, ProviderStreamError) and error.stream_403_display_kind:
        display_fields["stream_403_display_kind"] = error.stream_403_display_kind
    display_message = private_batch or policy_words or getattr(error, "display_message", None)
    display_error = mask_for_log(display_message if isinstance(display_message, str) and display_message else repr(error))
    custody_fields = attempt_custody_event_fields(error)
    public_custody = {key: value for key, value in custody_fields.items() if key != "provider_error_type"} if private_frame else custody_fields
    tier_conflict = getattr(error, "processing_refusal_conflict", False)
    timed_out = bool(not tier_conflict and ctx.configured_api_child and custody_fields.get("explicit_timeout") and custody_fields.get("model_output_received"))
    will_retry = classification.kind != HOST_DISPATCH_WITHHELD and (
        classification.retry_same_request or timed_out or ctx.plain_request_follows)
    if classification.kind == "provider_outcome_unknown":
        from ouroboros.tools.vision_media import quarantine_unknown_tool_media

        quarantine_unknown_tool_media(ctx.accumulated_usage)
        ctx.accumulated_usage["_pending_transport_outcome"] = {
            **public_custody, "round_id": ctx.round_id, "model": ctx.model,
            "operation_id": str(getattr(error, "operation_id", "") or ""),
            "model_role": str(getattr(error, "model_role", "") or ctx.model_role),
            "route": dict(getattr(error, "route", {}) or {}), "outcome": "unknown",
            "request_ref": ctx.request_ref.get("manifest_ref") if ctx.request_ref else None,
            **{flag: True for flag in ("processing_refusal_conflict", "retain_partial_reply", "same_operation_recoverable", "new_generation_forbidden")
               if getattr(error, flag, False)},
        }
    elif (isinstance(ctx.accumulated_usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict)
          and classification.kind != "transport_unavailable"):
        will_retry = False  # a later failure is not permission to dial over the old unresolved request
    identity = {
        "task_id": ctx.task_id, "execution_id": ctx.execution_id, "round_id": ctx.round_id, **_scope_lineage(),
        "llm_call_id": ctx.llm_call_id, "round": ctx.round_idx, "attempt": ctx.attempt + 1,
        "model": ctx.model,
    }
    public_code = "" if private_batch else classification.provider_code
    display_code = "403" if private_frame else public_code
    err_resp_provider = str(
        (getattr(error, "usage", None) or {}).get("response_provider")
        or (getattr(error, "route", None) or {}).get("response_provider")
        or getattr(error, "response_provider", "")
        or ""
    ).strip()
    from ouroboros.provider_connections import PROVIDER_KINDS, refused_dispatch_account
    from ouroboros.route_health import connection_refusal_conflict, observe_connection_unavailable
    parsed_route = None if ctx.use_local else _resolver_route(ctx.model)
    err_provider = "local" if ctx.use_local else parsed_route.kind
    err_connection = "" if ctx.use_local else (parsed_route.connection or ("default" if err_provider in PROVIDER_KINDS else ""))
    if getattr(error, "code", "") == "connection_unavailable":
        observe_connection_unavailable(ctx.drive_logs.parent, ctx.model, error, use_local=bool(ctx.use_local))
    refusal_telemetry, refusal_category = error_refusal_telemetry(error, classification.kind)
    error_event = {
        "ts": utc_now_iso(), "type": "llm_api_error", **identity, "error": display_error,
        "error_kind": classification.kind, "retry_same_request": will_retry,
        "status_code": classification.status_code, "provider_code": display_code,
        "provider_message": provider_message, "use_local": ctx.use_local, "provider": err_provider,  # where it went
        **({"connection": err_connection} if err_connection else {}),
        **({"response_provider": err_resp_provider} if err_resp_provider else {}),
        "requested_profile": ((getattr(error, "usage", {}) or {}).get("claudexor") or {}).get(
            "requested_profile", getattr(error, "requested_profile", ctx.requested_profile)),
        "observed_route": dict(getattr(error, "route", {}) or {}),
        **public_custody, **display_fields, **refusal_telemetry,
        **({"operation_id": str(error.operation_id)} if getattr(error, "operation_id", "") else {}),
        **(ctx.context_fit_event_fields or {}), "ledger_attempt_ids": list(getattr(error, "ledger_attempt_ids", None) or []),
        "request_ref": ctx.request_ref.get("manifest_ref") if ctx.request_ref else None, **({"refused_send": ctx.refused_send} if ctx.refused_send else {}),
    }
    if not append_jsonl(ctx.drive_logs / "events.jsonl", error_event) or not has_log_sink():
        emit_log_event(ctx.event_queue, error_event, log_label="LLM call error")
    if (owner := canonical_owner_root(ctx.drive_logs.parent)) != ctx.drive_logs.parent.resolve(strict=False):
        append_jsonl(owner / "logs" / "events.jsonl", error_event, live=False)  # REPLICA_RULE: the drive goes, the charge stays
    failure = {"error": _short_error_text(display_error), "resource_refusal": model_wait_reason(error),
        "operation_id": str(getattr(error, "operation_id", "") or ""),
        "not_dispatched_provider": (getattr(getattr(error, "physical_attempt_capture", None), "provider", "claudexor")
                                    if isinstance(error, ClaudexorModelNotDispatched) else ""),
        **{key: error_event[key] for key in ("ts", "llm_call_id", "round", "round_id", "model", "requested_profile", "observed_route", "status_code", "ledger_attempt_ids")},
        "provider_code": public_code, "use_local": ctx.use_local, "model_role": ctx.model_role,
        "failure_code": classification.kind, "reset_at": classification.reset_at, **display_fields, **{key: value for key, value in custody_fields.items()
            if key in ("physical_attempt_id", "attempt_custody_state", "attempt_end_known", "generation_id", "explicit_timeout", "model_output_received")}}
    if classification.kind == "provider_outcome_unknown" and custody_fields.get("stream_incomplete") and not tier_conflict:
        failure["stream_incomplete"] = True  # no answer came, even where a usage frame settled the price
    if err_provider in PROVIDER_KINDS and custody_fields.get("physical_attempt_id"):
        failure["connection_revision"] = refused_dispatch_account(error, ctx.model, ctx.use_local)
        if (conflict := connection_refusal_conflict(error, classification.status_code)) is not None:
            failure["connection_refusal_unproven"] = conflict
    if classification.kind == "provider_outcome_unknown":
        ctx.accumulated_usage["_pending_transport_outcome"].update(
            {key: failure.get(key) for key in ("use_local", "requested_profile", "connection_revision")})
    if private_batch and getattr(error, "interrupted_tool_batch", False):
        failure["interrupted_tool_batch"] = True
    capture = _own_capture(_capture_on_chain(error), ctx.prior_attempt_id)
    if classification.kind == "quota_exhausted" and getattr(capture, "refused_key", ""):
        failure["refused_key"] = capture.refused_key
    if getattr(capture, "state", None) in OBSERVED and (reply := sent_reply_tokens(capture)) > 0:
        failure["physical_reply_allowance"] = reply
    if isinstance(error, LocalContextTooLargeError) and getattr(error, "refused_candidate", None) and not custody_fields:
        failure["size_refused_before_dispatch"] = True  # exact sizing before a reservation, not released custody
    if isinstance(error, ClaudexorModelNotDispatched):
        failure.update(input_refusal_facts(error))
    if isinstance(error, ProviderNotDispatched):
        failure["provider_not_dispatched"] = True
        guidance = getattr(error, "presend_guidance", None)
        if guidance or (getattr(error, "route_withheld", False) and (guidance := getattr(error, "route_caution", None))):
            failure["presend_guidance"] = guidance
        if getattr(error, "engine_accepted", False) or held and failure["operation_id"]:
            failure["engine_accepted"] = True  # unsent to the model, yet the engine took it: never "not sent"
    if held:
        failure.update(provider_not_dispatched=True, not_dispatched_provider="claudexor")
        opening = (failure.get("presend_guidance") or "Claudexor accepted the request but did not start generation."
                   if failure.get("engine_accepted") else "The last Claudexor request was not sent.")
        failure["presend_guidance"] = opening + " Its spending reservation is still open, so retries stopped."
        if custody_fields.get("attempt_custody_state") == "settled":
            failure["presend_guidance"] = "The spending log entry for this request is already closed. Retries stopped."
    if isinstance(error, ProviderStreamError) and error.explicit_timeout:
        failure["reported_stream_timeout"] = True  # an error frame is not a known attempt end
    if not private_batch and classification.kind == "bad_request" and classification.status_code in (None, 0, 400, 422):
        code, _ = request_parameter_refusal(error)
        if not code and cited_size_refusal(provider_answer(error)):
            code = "invalid_parameter"  # reuse the current-answer evidence, never the size an earlier response cited
        stamp_parameter_refusal(failure, code, getattr(error, "refused_output_limit", {}))
    if timed_out or ctx.configured_api_child and TIMEOUT_REPEAT_KEY in ctx.accumulated_usage:
        failure["manifest_ref"] = persist_call(ctx.drive_logs.parent, task_id=ctx.task_id,
            call_id=ctx.llm_call_id + "_error", call_type="llm_error", payload=error_event)["manifest_ref"]
    ctx.accumulated_usage.setdefault("llm_call_refs", []).append(failure)
    note_error_content_refusal(ctx.accumulated_usage, error, failure, err_provider, refusal_category)
    ctx.accumulated_usage["_last_llm_failure"] = failure  # reuse this attempt's row, not the wait's kind
    ctx.accumulated_usage.update(_last_llm_error=failure["error"], _last_llm_resource_refusal=failure["resource_refusal"],
                                 _last_llm_error_kind=classification.kind, _last_llm_retry_same_request=will_retry, _last_llm_attempt_custody=custody_fields.get("attempt_custody_state", ""))
    from ouroboros.failure_classification import stamp_failure_classification_fields
    stamp_failure_classification_fields(error, classification, failure, ctx.accumulated_usage)
    from ouroboros.size_refusal import stamp_failure
    # A private frame's classification can itself carry the provider's quoted sentence.
    stamp_failure(ctx.accumulated_usage, {} if policy_words or private_batch else error,
                  None if private_batch else classification)
    # An earlier failure's code or reset date never words this one (``provider_recovery_hint``); no date schedules a retry.
    for stale in ("_last_llm_provider_code", "_last_llm_reset_at"):
        ctx.accumulated_usage.pop(stale, None)
    ctx.accumulated_usage.update({key: value for key, value in (("_last_llm_status_code", classification.status_code),
        ("_last_llm_provider_code", public_code), ("_last_llm_reset_at", classification.reset_at)) if value})
    stamp_substitutions(ctx.accumulated_usage, error)
    ctx.accumulated_usage.update(execution_status="infra_failed", reason_code="llm_api_error")
    if classification.kind == "context_overflow":
        if getattr(error, "refused_candidate", None):  # the local lane's pre-dispatch refusal: its own comparison facts
            ctx.accumulated_usage[REFUSED_CANDIDATE_KEY] = dict(error.refused_candidate)
        overflow_event_type = "local_context_overflow" if isinstance(error, LocalContextTooLargeError) else "remote_context_overflow"
        append_jsonl(ctx.drive_logs / "events.jsonl", {
            "ts": utc_now_iso(), "type": overflow_event_type, **identity, "error": display_error,
            **(ctx.context_fit_event_fields or {}),
        })
        return True
    if not will_retry:
        append_jsonl(ctx.drive_logs / "events.jsonl", {
            "ts": utc_now_iso(), "type": "llm_non_retryable_same_request", **identity,
            "error_kind": classification.kind, "status_code": classification.status_code,
            "provider_code": display_code, "provider_message": provider_message, **display_fields,
        })
        return True
    return False


def _stop_after_llm_error(ctx: _LlmErrorContext, sent: Any = None, *, continuation=None, not_delivered=False) -> bool:
    """Stop at custody fences or the ordinary retry wall. An open wait paces its own redials, except this fresh grant."""
    accumulated_usage = ctx.accumulated_usage
    error_kind = str(accumulated_usage.get("_last_llm_error_kind") or "")
    failure = accumulated_usage.get("_last_llm_failure") or {}
    if TIMEOUT_REPEAT_KEY in accumulated_usage or error_kind == "provider_outcome_unknown":
        return True  # the spent repeat or current unknown belongs to its no-resend rail
    from ouroboros.failure_classification import decide_inline_retry_backoff, retry_after_remaining
    from ouroboros.loop_transport import can_wait_out_refusal
    from ouroboros.transport_custody import round_lost_answers

    can_wait = can_wait_out_refusal(getattr(current_model_wait(), "tool_context", None))
    if (can_wait and ctx.round_entry and accumulated_usage.get(TRANSPORT_WAIT_REDIAL_KEY)
            and retry_after_remaining(failure) and round_lost_answers(accumulated_usage, ctx.round_idx)):
        failure["retry_after_handoff"] = True  # the episode owes its own pacing even if the vendor delay elapses before it reads the row
        return True
    if continuation is not None and not (error_kind == "transport_unavailable" and not_delivered):
        return True  # a fresh continuation adds no repeat over a dispatched, missing or mixed receipt
    if error_kind == "transport_unavailable" and (isinstance(accumulated_usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict)
            or (continuation is None and (accumulated_usage.get(TRANSPORT_WAIT_REDIAL_KEY)
                or (failure.get("provider_code") != "transport_not_delivered" and not daemon_not_delivered(failure))))):
        return True
    timed_out = bool(ctx.configured_api_child and failure.get("explicit_timeout") and failure.get("model_output_received"))
    backoff, attempt_budget = decide_inline_retry_backoff(
        attempt=ctx.attempt, round_id=ctx.round_id, max_retries=ctx.max_retries,
        transient_budget=ctx.transient_budget, is_transient=(error_kind in _TRANSIENT_RETRY_KINDS),
        timed_out=timed_out, error_kind=error_kind, accumulated_usage=accumulated_usage,
        transient_cap_sec=_TRANSIENT_BACKOFF_CAP_SEC, subscription_window_kind=SUBSCRIPTION_WINDOW_EXHAUSTED,
        can_episode_wait=can_wait, is_pinned=bool(ctx.requested_profile), floor_backoff_fn=_retry_backoff_sec,
    )
    if timed_out:
        helper_recovery.record_timeout(accumulated_usage, ctx.round_id, sent,
                                       accumulated_usage.get(MAX_ASK_ATTEMPTS_KEY) or {}, granted=backoff is not None)
    if backoff is not None:
        # A granted repeat re-sends the request as built. Owner words that arrived meanwhile end its wait: the round start
        # drains them and rebuilds, same route and round (#2996 joins Main follow-ups to this turn). Words a yield already
        # met cannot wake again (a row that drain leaves unread); a timeout repeat resends its own bytes.
        unread = None if timed_out else ctx.owner_input_check
        fresh = (lambda: not set(unread()) <= set(accumulated_usage.get("_owner_words_met") or ())) if unread else None
        if (continuation.sleep(backoff, ctx.deadline_ts, fresh, _sleep_within_deadline) if continuation is not None
                else _sleep_within_deadline(backoff, ctx.deadline_ts, **({"wake_check": fresh} if fresh else {}))):
            return False
        if fresh is not None and fresh():  # woken for them, or out of time: the round start reads them first
            accumulated_usage["_owner_words_met"] = [mark for mark in unread() if mark != "direct_incoming"]  # drained
            append_jsonl(ctx.drive_logs / "events.jsonl", {"ts": utc_now_iso(), "type": "llm_not_dispatched", "task_id": ctx.task_id,
                         "round": ctx.round_idx, "model": ctx.model, "reason_code": OWNER_WORDS_WAITING, "error_kind": error_kind})
            raise ModelWaitInterrupted(OWNER_WORDS_WAITING)
        _emit_retry_deadline_exhausted(
            ctx.drive_logs, task_id=ctx.task_id, execution_id=ctx.execution_id,
            round_id=ctx.round_id, round_idx=ctx.round_idx, attempt=ctx.attempt,
            model=ctx.model, error_kind=error_kind,
        )
    accumulated_usage.update({RETRY_WALL_EXHAUSTED_KEY: True, RETRY_ATTEMPTS_SPENT_KEY: 1 < attempt_budget <= ctx.attempt + 1})
    return True


def _empty_response_wall_spent(is_provider_glitch: bool, permanent_body_error: bool, usage: Dict[str, Any]) -> bool:
    """Empty-response exit: spent only while the PROVIDER is failing (finish=None
    glitch or transient body error); a permanent body error and a live provider
    (finish="stop"/"length") both keep their one forced call."""
    return not permanent_body_error and (is_provider_glitch or bool(usage.get("provider_error")))


def provider_no_call_source(accumulated_usage: Dict[str, Any], deadline_exhausted: bool, *,
                            compare_output_limit: bool = False, recap_round: Any = None,
                            refused_key_cleared: bool = False) -> Tuple[str, bool]:
    """Return source and wall status. Unknown work outranks the wall. Deadline grace cannot bypass a hold or renew a spent grant."""
    if round_provider_outcome_unknown(accumulated_usage):
        return "provider_outcome_unknown_no_resend", False
    if accumulated_usage.get("resource_refusal"): return "resource_refusal_no_resend", True  # typed temporary refusal: no route or owner wait recovered it
    acting = accumulated_usage.get("_acting_route_failure") or accumulated_usage.get("_last_llm_failure") or {}
    if (same_route_refusal(accumulated_usage, compare_output_limit=compare_output_limit, refused_key_cleared=refused_key_cleared)
            or acting.get("stream_403_display_kind") == "content_filter" or acting.get("failure_code") in (CODEX_CONTENT_POLICY_DENIED, "content_filter")
            or accumulated_usage.get("_last_llm_error_kind") in (HOST_DISPATCH_WITHHELD, CODEX_CONTENT_POLICY_DENIED, "content_filter") or declined_in_round(accumulated_usage, recap_round)
            or engine_hold(accumulated_usage, recap_round)):
        return "same_route_refusal_no_resend", False  # a salvage call is another send of the refused request
    if TIMEOUT_REPEAT_KEY in accumulated_usage: return "timeout_repeat_spent_no_resend", True  # its repeat answered nothing
    if not deadline_exhausted and bool(accumulated_usage.get(RETRY_WALL_EXHAUSTED_KEY)):
        return "retry_wall_exhausted_no_repay", True
    return "", False


from ouroboros.context_view_facts import context_fit_event_fields as _context_fit_event_fields


def _record_round_cache_facts(
    accumulated_usage: Dict[str, Any],
    usage: Dict[str, Any],
    *,
    round_idx: int,
    round_id: str = "",
    model: str = "",
    provider: str = "",
    physical: Any = None,
) -> tuple[Dict[str, Any], int | None]:
    """Cache facts of this round only (no dollar counterfactuals).

    Returns cache fields and the round's duration. The observed cached share and gap since the previous
    successful round give no prognosis or proof of expiry. Round facts and supervision wakes read the accepted
    response's finish time and the TTL stamped on its request. ``duration_ms`` spans the round
    from its first frame (retries, fallbacks and waits included) and settles it: a later call on
    the same round id (a wrap-up) measures only itself. No verdict is derived: on a
    Codex route the provider reports no cache writes, so one would never fire there.
    """
    reported = event_token_counts(usage)  # #1578: REPORTED counters; an unreported one makes these null
    prompt_tokens, cached_tokens = reported["prompt_tokens"], reported["cached_tokens"]
    prompt_cache_ttl = str(usage.get("prompt_cache_ttl") or "")
    cache_hit_rate = None if None in (prompt_tokens, cached_tokens) else (cached_tokens / prompt_tokens if prompt_tokens else 0.0)
    now, prev_finished = time.monotonic(), accumulated_usage.get("_last_llm_round_finished_monotonic")
    gap_since_prev_round_sec = round(max(0.0, now - float(prev_finished)), 1) if isinstance(prev_finished, (int, float)) else None
    started = accumulated_usage.pop(ROUND_STARTED_KEY, None)
    duration_ms = round(max(0.0, now - float(started["at"])) * 1000) if isinstance(started, dict) and started.get("round_id") == round_id else None
    accumulated_usage["_last_llm_round_finished_monotonic"] = now
    accumulated_usage["_last_prompt_cache_ttl"] = prompt_cache_ttl
    earlier = accumulated_usage.get("_last_round_cache_usage") or {}
    accumulated_usage["_last_round_cache_usage"] = {  # also this accepted call's own money, as its producer stated it
        "round": round_idx, "model": model, "provider": provider, "billing": (usage.get("cost_evidence") or {}).get("billing"),
        **{key: usage.get(key) for key in ("prompt_tokens", "cached_tokens", "cache_write_tokens", "cost", "cost_final")},
        **({"capacity_input_tokens": usage["capacity_input_tokens"]} if usage.get("capacity_input_tokens") is not None else {}),
        **({"density_input_tokens": usage["_density_input_tokens"]} if "_density_input_tokens" in usage else {}),  # None: teaches none
        # The native load statement it was dispatched under, a pair (what it binds: context_anchor.record_input_anchor).
        **({"ollama_load_statement": list(pair)} if isinstance(pair := usage.get("ollama_load_statement"), (list, tuple)) and len(pair) == 2 else {}),
        "finished_at": time.time(), **served_account_fields(usage, earlier, provider, model),  # wall clock: survives a restart
        **asked_and_sent_effort(usage), **asked_and_confirmed_cache_ttl(usage),  # this call's own: the aggregate may hold an earlier one's
        **own_change_fields(physical),  # its own attempt's receipt, whatever counts the answer reports
        REPORTED_TOKENS_KEY: reported}  # cache routing reads the billing-shaped counters above; route facts these
    return {"prompt_cache_ttl": prompt_cache_ttl, "cache_hit_rate": cache_hit_rate,
            "gap_since_prev_round_sec": gap_since_prev_round_sec}, duration_ms


def _prepare_main_messages(
    messages: List[Dict[str, Any]],
    *,
    model: str,
    llm: LLMClient,
    accumulated_usage: Dict[str, Any],
    drive_root: pathlib.Path,
    task_id: str,
    event_queue: Optional[queue.Queue],
    use_local: bool,
    task_attempt: Any = None,
    deadline_ts: Optional[float] = None,
    dispatch_deadline_ts: Optional[float] = None,
    model_role: str = "main",
    model_account_override: Optional[str] = None,
    local_consideration: bool = False,
    round_idx: int | None = None,
    fresh_attempt: bool = False,
) -> List[Dict[str, Any]]:
    from ouroboros import vision_routing

    if local_consideration:
        return vision_routing._rewrite(messages, lambda _: "[Image omitted from local letter consideration.]")
    # Caption leases use the running ordinal, even on a first turn with no _attempt on its input.
    if task_attempt is None and task_id and (owner := current_model_wait()) is not None:
        if getattr(owner, "task_id", None) == task_id and not getattr(owner, "closed", False):
            task_attempt = owner.attempt
    if fresh_attempt:
        vision_routing.clear_start_captions()
    old = legacy_transport_round(accumulated_usage)
    cached_only = old is not None and round_idx is not None and old.get("round_id") == f"{accumulated_usage.get('execution_id')}:round:{round_idx}"
    try:
        with (caller_calendar_scope(deadline_ts, dispatch_only=False),
              caller_calendar_scope(dispatch_deadline_ts, dispatch_only=True)):
            routing = vision_routing.VisionRoutingContext(
                model=model, llm=llm, accumulated_usage=accumulated_usage,
                drive_root=drive_root, task_id=task_id, event_queue=event_queue,
                use_local=use_local, task_attempt=task_attempt, deadline_ts=deadline_ts,
                model_role=model_role, model_account_override=model_account_override, cached_captions_only=cached_only,
            )
            # Vision keeps its ledger entries and shared usage, but its last capture and evidence root stay local.
            prepared = copy_context().run(vision_routing.prepare_messages_for_send, messages, routing=routing)
    except Exception as error:  # a failed projection never falls back to the canonical pixels
        propagate_model_control(error, role=model_role)  # Main's own send window, including before a reservation exists
        propagate_model_error(error)
        if isinstance(error, ClaudexorModelNotDispatched):  # its files' own engine stayed silent: never sent without them
            raise
        log.warning("image preparation failed; images withheld per the image-input mode", exc_info=True)
        prepared = vision_routing.withhold_images(messages, error)
    if use_local:
        from ouroboros.local_index_form import note_attachment_projection

        note_attachment_projection(messages, prepared)
    return prepared


def _main_schema_reader(schemas, *, use_local):
    """Reader for this prepared text request only; nested calls and the local send opt out."""
    if not use_local and schemas:
        from ouroboros.tools.tool_discovery import schema_reader_for

        return schema_reader_for(schemas)
    return None


def _main_work_route_scope(tool_ctx, model, use_local, role=""):
    """Bind the work layer to this prepared send, including a replacement inside a waitable call; ``role`` is the
    send's own (``model_role``): the routing rules pin only their lead's own send (``route_rules.lead_send``)."""
    if tool_ctx is None:
        return contextlib.nullcontext()
    from ouroboros.config import get_runtime_mode
    from ouroboros.consciousness_authority import effective_runtime_mode
    from ouroboros.llm_routing import with_work_route_options
    from ouroboros.route_rules import lead_send  # a lead its routing rules chose: its confirmed recipient only
    from ouroboros.serving_preferences import work_route_state

    work = None if use_local else work_route_state(tool_ctx).choice(model)
    mode = effective_runtime_mode(get_runtime_mode(), getattr(tool_ctx, "task_metadata", None) or {})
    return lead_send(tool_ctx, model, use_local, with_work_route_options(
        work.options if work else None, route=model, by=work.by if work else "mind", runtime_mode=mode), role=role)


def _send_main_candidate(
    llm: LLMClient, kwargs: Dict[str, Any], *, model: str, use_local: bool, deadline_ts: Optional[float],
    physical_context: Optional[PhysicalAttemptContext],
    candidate_predicate: Optional[Callable[[Any], Any]],
    physical_fit_predicate: Optional[Callable[[Any], Any]] = None,
    send_clock_policy: Any = None, canonical_messages: Optional[List[Dict[str, Any]]] = None,
    native_source_target: tuple | None = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    predicate = candidate_predicate if candidate_predicate is not None else physical_fit_predicate
    if candidate_predicate is not None and physical_fit_predicate is not None:
        predicate = lambda request: candidate_predicate(request) is not False and physical_fit_predicate(request) is not False
        predicate.start_room = getattr(physical_fit_predicate, "start_room", None)  # a Max asked back takes no pages
    tool_ctx = getattr(current_model_wait(), "tool_context", None)
    if physical_context is not None:
        from ouroboros.context_assembly_trace import bind_contribution_input

        physical_context = bind_contribution_input(physical_context, kwargs, canonical_messages, tool_ctx)
    binding = (contextlib.nullcontext() if physical_context is None and predicate is None else
               bind_physical_attempt_context(physical_context, candidate_predicate=predicate))
    if (reader := _main_schema_reader(kwargs.get("tools"), use_local=use_local)) is not None:
        kwargs = {**kwargs, "schema_reader": reader}
    # Main's clock line per physical send; the consumed one joins ``canonical_messages``.
    with (model_concurrency.model_call_scope(model, use_local, deadline_ts), binding,
          _main_work_route_scope(tool_ctx, model, use_local, kwargs.get("model_role") or ""),
          main_send_scope(send_clock_policy, canonical_messages, source_target=native_source_target)):
        return llm.chat(**kwargs)


def _take_response_facts(usage: Dict[str, Any], msg: Dict[str, Any], accumulated_usage: Dict[str, Any]) -> str:
    """Move one response's facts from its usage to the round; returns the Chat adapter's later output limit."""
    model_facts = usage.get("claudexor") or {}
    accumulated_usage["_model_route"] = dict(model_facts.get("route") or {})
    accumulated_usage["_model_limits"] = model_facts.get("model_limits")  # this answer's own, or none
    accumulated_usage["_model_substitutions"] = model_facts.get("substituted") or []
    for stale in ("_last_llm_error", "_last_llm_error_kind", "_last_llm_failure", "_acting_route_failure", "_last_llm_retry_same_request",
                  "_last_llm_status_code", "_last_llm_provider_code", "_last_llm_provider_message",
                  "_last_llm_retry_after_sec", "_last_llm_other_clean_accounts", "_round_retry_budget",
                  "_last_llm_provider_fields", "_last_llm_provider_answer", "_last_llm_provider_message_cut", "_last_llm_provider_call_id", "_last_llm_resource_refusal",
                  "_last_llm_output_exhausted", "_last_llm_attempt_custody", "_last_llm_size_refusal"):
        accumulated_usage.pop(stale, None)
    from ouroboros.loop_transport import take_route_facts
    take_route_facts(usage, accumulated_usage)
    receipts = pop_custom_validation_receipts(usage, msg["tool_calls"] if isinstance(msg.get("tool_calls"), list) else [])
    accumulated_usage.pop(CUSTOM_RECEIPTS_USAGE_KEY, None)
    if receipts:
        accumulated_usage[CUSTOM_RECEIPTS_USAGE_KEY] = receipts
    return usage.pop(LATER_OUTPUT_LIMIT_USAGE_KEY, "")


def _own_capture(capture: Any, prior_attempt_id: Optional[str]) -> Any:
    """A pre-send refusal cannot borrow the capture left by the preceding call."""
    return capture if capture is not None and getattr(capture, "attempt_id", None) != prior_attempt_id else None


def _handle_main_llm_call_exception(
    error: Exception, ctx: _LlmErrorContext, call_identity: Tuple[Any, ...], *, continuation, attempts, quota,
    response_received_at: str | None,
) -> bool:
    """Close the exact call (its Last call too, once its provider provably answered); decide whether the loop stops."""
    _emit_main_llm_call_state(ctx.event_queue, call_identity, "failed",
                              capture=_own_capture(physical_attempt_capture_from_exception(error), ctx.prior_attempt_id),
                              processing_last=failed_call_last(error, ctx.accumulated_usage),
                              response_received_at=response_received_at)
    ctx.accumulated_usage.pop(CUSTOM_RECEIPTS_USAGE_KEY, None)
    if not (held := unreleased_engine_attempt(error)):
        propagate_model_control(error, role=ctx.model_role)  # Task control never enters provider fallback/retry.
    repeat = TIMEOUT_REPEAT_KEY in ctx.accumulated_usage
    recorded_stop = _record_llm_call_error(error, ctx, held=held)
    failure = ctx.accumulated_usage.get("_last_llm_failure") or {}
    if _unsent_call(failure) and attempts.has_earlier_send(failure, quota.seen if quota else set()):
        failure["recovery_call_has_unreleased_attempt"] = True  # an earlier variant of this very call was sent (``mixed_call``)
    stopped = recorded_stop or _stop_after_llm_error(ctx, _capture_on_chain(error), continuation=continuation,
        not_delivered=bool(continuation and quota is not None and continuation.matches(error)
                           and attempts.all_not_delivered(error, quota.seen, ctx.prior_attempt_id)))
    if repeat:
        helper_recovery.record_failed_repeat(ctx.accumulated_usage)
    return stopped


def _replace_response_meta(
    target: Optional[Dict[str, Any]], usage: Optional[Dict[str, Any]] = None, msg: Optional[Dict[str, Any]] = None,
    *, later_output_limit: str = "",
) -> None:
    """Replace one caller-owned, attempt-local response fact projection: the first finish every reader keeps and, for
    ordinary call admission alone, the Chat adapter's later output limit and Claudexor's stateless completion."""
    if target is None:
        return
    target.clear()
    if usage is None or msg is None:
        return
    finish_present, finish_reason = response_finish_reason(usage, msg)
    target.update(finish_reason_present=finish_present, finish_reason=finish_reason,
                  tool_call_count=len(msg["tool_calls"]) if isinstance(msg.get("tool_calls"), list) else 0)
    if usage.get("response_status") is not None:  # a provider-stated terminal (Responses); a Chat reply states none
        target["response_status"] = usage["response_status"]
    if (later := later_output_limit.strip()).lower() in OUTPUT_LIMIT_FINISH_REASONS:
        target["later_output_limit"] = later
    if usage.get("provider") == "claudexor" and (usage.get("claudexor") or {}).get("stateless_completed") is True:
        target["stateless_completed"] = True  # only the Claudexor adapter writes that provider label


def forced_response_parts(
    result: Any, accumulated_usage: Dict[str, Any],
) -> Tuple[str, Dict[str, Any]]:
    """Normalize the forced-call seam while preserving legacy tuple patches."""
    if isinstance(result, tuple):
        return (
            str(result[0] or "").strip(),
            dict(result[1]) if len(result) > 1 and isinstance(result[1], dict) else {},
        )
    meta = accumulated_usage.pop("_forced_response_meta", {})
    return str(result or "").strip(), dict(meta) if isinstance(meta, dict) else {}


def _admit_letter(letter, request, candidate, reservation) -> None:
    if not letter.admit(request, candidate, reservation):
        raise PhysicalAttemptPreconditionFailed("letter input was not admitted", attempt_id=reservation.attempt_id)


def _end_unsent_main(error, deadlines, owner, letter, refuse_dispatch, *, preparing, capture, quota, restricted) -> str | None:
    """Keep an unsent letter staged. Only its own expired send window may give way to plain Main on a deadline."""
    unknown = outcome_unknown_on_chain(error)
    if preparing:
        before_reservation = isinstance(error, (ModelWaitInterrupted, ClaudexorModelNotDispatched))
    else:
        gate = getattr(error, "previous_error", None) or error
        before_reservation = (isinstance(gate, _PhysicalSendNotStarted) and quota is not None
                              and not (unknown or capture or quota.seen or getattr(error, "ledger_attempt_ids", None)
                                       or (letter and letter.claim)))
    if letter and (before_reservation or (isinstance(error, LinkedRowsWithheld) and getattr(error, "physical_attempt_capture", None) is None)):
        letter.refused = True
    released = letter and letter.settle(capture)  # return its own proven release even on Pause or Stop
    if restricted or unknown or not (before_reservation or released) or getattr(error, "credit_withheld_before_create", False):
        return None
    control = getattr(error, "control_reason", "")
    if not control:
        return "plain" if released else None
    if control != "deadline" or not owner_deadline_exhausted(deadline_ts=deadlines.get("caller_dispatch_deadline_ts")):
        return None
    if (reason := pre_dispatch_control_reason(owner)) and reason != "deadline":  # the letter's window has unwound
        raise ModelWaitInterrupted(reason, role=getattr(error, "model_role", "")) from error
    if reason or owner_deadline_exhausted(deadline_ts=deadlines["caller_deadline_ts"]):
        return None
    return "reserve" if refuse_dispatch() else ("plain" if letter else None)


def _end_unanswered(accumulated_usage: Dict[str, Any], route_caution: tuple,
                    exchange: Optional[Callable[[], Any]]) -> Tuple[None, float]:
    """How a call that ends with no answer closes: its last send's caution is noted, and a refused tool exchange
    still standing at the end is settled and typed only now (``local_role_order``)."""
    from ouroboros.loop_transport import note_route_caution
    note_route_caution(accumulated_usage, route_caution[0], withheld=route_caution[1], route=route_caution[2])
    if exchange is not None:
        exchange()
        accumulated_usage["_last_llm_provider_code"] = "tool_exchange_refused"  # its words (``loop_transport``)
        (accumulated_usage.get("_last_llm_failure") or {})["tool_exchange_refused"] = True  # the ended call's own record
    return None, 0.0


def note_main_reprepare(usage, physical, kwargs):
    """Hand back fit, binding and the logical reply ask, never the inner adapter's repair options."""
    prior_fit, prior_options, _ = usage.get(REBOUND_SEND_KEY, (None, None, None))
    options = (send_binding_options(kwargs.get("model_account_override"), kwargs["processing_preference"],
                                    kwargs.get("processing_connection")) if "processing_preference" in kwargs else prior_options)
    usage[REBOUND_SEND_KEY] = (physical if physical is not None else prior_fit, options, kwargs["max_tokens"])


def _take_main_reprepare(usage, physical, options, max_tokens):
    fit, rebound, reply_ask = usage.pop(REBOUND_SEND_KEY, (None, None, max_tokens))
    return fit if fit is not None else physical, rebound if rebound is not None else options, reply_ask


def _init_call_round_usage(accumulated_usage: Dict[str, Any], round_idx: int) -> Tuple[str, str]:
    from ouroboros.failure_classification import sync_round_avoid_profiles
    for key in ("_transport_wait_closed", RETRY_WALL_EXHAUSTED_KEY, RETRY_ATTEMPTS_SPENT_KEY, REFUSED_CANDIDATE_KEY, REBOUND_SEND_KEY,
                MAX_ASK_ATTEMPTS_KEY, "_last_llm_retry_after_sec", "_last_llm_other_clean_accounts"):
        accumulated_usage.pop(key, None)
    execution_id = str(accumulated_usage.setdefault("execution_id", new_execution_id()))
    round_id = f"{execution_id}:round:{round_idx}"
    sync_round_avoid_profiles(round_id)
    return execution_id, round_id


def call_llm_with_retry(
    llm: LLMClient, messages: List[Dict[str, Any]], model: str,
    tools: Optional[List[Dict[str, Any]]], effort: str, max_retries: int,
    drive_logs: pathlib.Path, task_id: str, round_idx: int, event_queue: Optional[queue.Queue],
    accumulated_usage: Dict[str, Any], task_type: str = "", use_local: bool = False,
    deadline_ts: Optional[float] = None,
    attempt_cap: Optional[int] = None,
    allow_server_web_search: bool = False,
    physical_context: Optional[PhysicalAttemptContext] = None,
    candidate_predicate: Optional[Callable[[Any], Any]] = None,
    task_attempt: Any = None, response_meta_out: Optional[Dict[str, Any]] = None,
    transport_reserve_sec: Optional[float] = None,
    initial_messages: Optional[List[Dict[str, Any]]] = None,
    owner_input_check: Optional[Callable[[], List[str]]] = None,
    model_role: str = "main", model_turn_state: Any = None, model_account_override: Optional[str] = None,
    processing_preference: Optional[str] = None, physical_send_claim: Optional[Callable[[Any], None]] = None,
    send_clock_policy: Any = None, max_tokens: int = MAIN_LOOP_MAX_TOKENS, configured_api_child: bool = False,
    physical_fit_predicate: Optional[Callable[[Any], Any]] = None,  # every send; candidate_predicate is first-attempt-only
    local_consideration: bool = False, letter_send: Any = None,
    processing_connection: tuple[str, str] | None = None, work_role: str = "", first_attempt: int = 0,
    tools_optional: Callable = bool, continuation_retry=None, round_entry: bool = False, acting_account: Optional[Callable] = None,
    helper_ctx: Any = None, redial: Optional[Callable[[Any], None]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[float]]:
    """Call one model. A replacement keeps the refused attempt's position, limits and pauses (``first_attempt``).
    ``max_tokens`` bounds the ask (a strict shrink takes the failed send's allowance). The candidate holds the sent
    value. Each send asks ``tools_optional`` whether it may omit its catalogue (``loop_routes.catalogue_optional``)."""
    from ouroboros.model_slots import resolve_processing_preference
    send_options = send_binding_options(model_account_override, processing_preference, processing_connection)
    send_options["processing_preference"] = resolve_processing_preference(
        model_role, override=processing_preference, model=model, use_local=use_local, options=send_options)
    _replace_response_meta(response_meta_out)
    drive_root = pathlib.Path(drive_logs).parent
    execution_id, round_id = _init_call_round_usage(accumulated_usage, round_idx)
    resume_send = legacy_resume_send(accumulated_usage, round_idx)
    if resume_send is not None and not legacy_resume_send_available(resume_send, task_id, round_id):
        return None, None
    restored = legacy_transport_round(accumulated_usage)
    if restored is None or restored.get("round_id") != round_id:
        accumulated_usage.pop(RESTORED_UNKNOWN_ROUND_KEY, None)
    record = accumulated_usage.get(TIMEOUT_REPEAT_KEY) or {}
    if timeout_repeat_blocked(accumulated_usage): return None, None
    if record and not record.get("state") and record.get("round_id") != round_id:
        accumulated_usage.pop(TIMEOUT_REPEAT_KEY, None)  # legacy, unrelated round
    context_fit_event_fields = _context_fit_event_fields(accumulated_usage) if physical_context is not None else {}
    transient_budget = 1 if local_consideration or resume_send is not None else _attempt_loop_budget(max_retries, attempt_cap)
    if task_attempt is not None:
        accumulated_usage["_task_attempt"] = task_attempt
    task_attempt = accumulated_usage.get("_task_attempt")
    owner = current_model_wait()
    activity_attempt = task_attempt if task_attempt is not None or not owner or owner.task_id != task_id else owner.attempt

    def refuse_dispatch(call_id=""):
        return _deadline_not_dispatched(deadline_ts, accumulated_usage, drive_logs, task_id=task_id, model=model,
            round_idx=round_idx, round_id=round_id, reserve_sec=transport_reserve_sec, event_queue=event_queue,
            llm_call_id=call_id, task_attempt=task_attempt, execution_id=execution_id)

    response_cache_bypass_requested, send_messages = False, None
    from ouroboros.loop_transport import note_route_caution, note_withheld_route
    route_caution = (None, False, "")  # a failed send's caution, whether it was withheld and its route; noted when no answer came
    exchange = None  # an ambiguous refusal of a tool exchange: typed only if the call ends with it (``local_role_order``)
    for attempt in range(first_attempt, transient_budget):
        quota, request_ref = None, {}
        response_received_at, preparing, deadlines = None, False, {}
        letter = letter_send if attempt == 0 else None
        account = (letter.route.get("credential_profile_id") if letter else None) or send_options["model_account_override"]
        if send_refused(accumulated_usage, model, use_local, model_role, owner, round_idx, refuse_dispatch):
            return None, None
        settle_account = continuation_retry.attempt_account if continuation_retry is not None else acting_account
        if settle_account is not None:  # before the attempt exists: a control raised here keeps its letter staged
            account = settle_account(model, use_local, model_role, account)
        llm_call_id = new_call_id("llm")
        call_identity = (task_id, activity_attempt, llm_call_id, execution_id, round_id, attempt + 1)
        prior = getattr(last_physical_attempt_capture(), "attempt_id", None)  # never this call's context
        call_ids = {"llm_call_id": llm_call_id, "execution_id": execution_id, "round_id": round_id,
                    "round": round_idx, "attempt": attempt + 1}  # this physical call in every record of it below
        # This call's physical sends, its own retries included: each refused one's two counts, logged and told once.
        attempts = SendRefusals(physical_send_claim, drive_logs, event_queue, {"task_id": task_id, **call_ids, **_scope_lineage(), "model": model},
                                usage=accumulated_usage, continuation=continuation_retry)
        try:
            timed("event_put", emit_cognitive_operation_event, event_queue, task_id=task_id, operation_id=llm_call_id,
                  phase="started", kind="llm", task_attempt=task_attempt, execution_id=execution_id, round_id=round_id)
            withheld = attempt > first_attempt and revalidate_acting(getattr(owner, "tool_context", None), messages, send_messages)
            deadlines = main_deadline_kwargs(deadline_ts, transport_reserve_sec, letter)
            if (preparing := send_messages is None or TIMEOUT_REPEAT_KEY not in accumulated_usage or bool(letter_send and attempt == 1)):
                withheld, send_messages = False, initial_messages if attempt == 0 and initial_messages is not None else _prepare_main_messages(
                    messages, model=model, model_role=model_role, model_account_override=account,
                    llm=llm, accumulated_usage=accumulated_usage, drive_root=drive_root, task_id=task_id,
                    event_queue=event_queue, use_local=use_local, task_attempt=task_attempt, deadline_ts=deadline_ts,
                    dispatch_deadline_ts=deadlines.get("caller_dispatch_deadline_ts"), round_idx=round_idx,
                    fresh_attempt=attempt > first_attempt, **({"local_consideration": True} if local_consideration else {}),
                )
                preparing = False
            if letter and letter.frame:
                send_messages = [*send_messages, {"role": "user", "content": letter.frame}]
            if (accumulated_usage.get(ROUND_STARTED_KEY) or {}).get("round_id") != round_id:
                accumulated_usage[ROUND_STARTED_KEY] = {"round_id": round_id, "at": time.monotonic()}
            emit_main_live_log(event_queue, {
                "type": "llm_round_started", "task_id": task_id, "task_type": task_type, **call_ids, "task_attempt": task_attempt,
                "model": model, "reasoning_effort": effort, "use_local": bool(use_local),
            }, now=utc_now_iso)
            if ((grant := accumulated_usage.get(TIMEOUT_REPEAT_KEY) or {}).get("round_id") == round_id
                    and physical_context is not None and max_tokens > MAIN_REPLY_CEILING_TOKENS):
                physical_context = replace(physical_context, repeat_reply_cap=(grant.get("first") or {}).get("physical_reply_allowance", 0))
            kwargs = {
                "messages": send_messages, "tools": tools, "model": model,
                "chat_conversation_id": task_chat_conversation_id(task_id),
                "model_role": model_role, "model_turn_state": model_turn_state,
                "model_operation_observer": lambda fact, identity=call_identity, prior=prior: _emit_main_llm_call_state(
                    event_queue, identity, "observed", fact.get("model_activity"),
                    _own_capture(last_physical_attempt_capture(), prior), dispatch_evidence=fact.get("dispatch_evidence")),
                **send_options, "model_account_override": account,
                **({"work_role": work_role} if work_role else {}),
                "reasoning_effort": effort,
                "max_tokens": max_tokens,
                **main_loop_wire_options(model, allow_server_web_search=allow_server_web_search, use_local=use_local,
                                         bypass_response_cache=response_cache_bypass_requested),
                **deadlines,
                "use_local": use_local,
                "tools_optional": tools_optional,  # always the reader: the wire reads it after every wait
                "timeout": _main_transport_timeout(model, deadline_ts, reserve_sec=0.0, use_local=use_local),
            }
            host_step("model_call")  # the round's own facts, fit and send copy, before its first record
            request_ref = record_main_request(
                drive_root, task_id=task_id, llm_call_id=llm_call_id,
                messages=messages, send_messages=send_messages, tools=tools, model=model, effort=effort,
                max_tokens=max_tokens, use_local=use_local, allow_server_web_search=allow_server_web_search,
                response_cache_bypass_requested=response_cache_bypass_requested, accumulated_usage=accumulated_usage,
                call_ids=call_ids, context_fit_event_fields=context_fit_event_fields,
                persist=persist_observed_call, writer=persist_call, now=utc_now_iso,
            )
            host_step("request_record")
            if refuse_dispatch(llm_call_id):
                return None, None
            _emit_main_llm_call_state(event_queue, call_identity, "started")
            if (repeat := TIMEOUT_REPEAT_KEY in accumulated_usage) or letter or resume_send is not None: kwargs["wait_for_resources"] = False
            ordinary_resume = not (repeat or letter)
            strict = (single_physical_send(LegacyResumeSend(resume_send, task_id, round_id, auth_reissue=ordinary_resume,
                                                           prefer_alternating=ordinary_resume and not local_consideration))
                      if resume_send is not None else single_physical_send(lambda r: claim_timeout_repeat(accumulated_usage, call_ids, r)) if repeat
                      else single_physical_send(redial or (lambda _reservation: None)) if redial or letter else contextlib.nullcontext())
            physical_context = refresh_attempt_prefix(physical_context, accumulated_usage, model, use_local)  # a retry after its own answer
            attempts.prepared_messages(send_messages)
            wire = (lambda request, candidate, reservation: _admit_letter(letter, request, candidate, reservation)) if letter else None
            quota = RoundQuotaAttempt(accumulated_usage, activity_attempt, round_idx)
            queued = queue_wait_admission(getattr(owner, "tool_context", None), messages, send_messages, candidate_predicate is not None)
            if configured_api_child:
                wire, queued = helper_recovery.retry_admission(helper_ctx, accumulated_usage, round_idx, wire, queued)
            wire = exact_repeat_admission(accumulated_usage.get(TIMEOUT_REPEAT_KEY), wire, call_ids, withheld=withheld)
            with (strict, with_wire_admission(wire), with_queue_wait_admission(queued), track_physical_attempts(attempts),
                  observe_dispatch(attempts.dispatch_observer(call_identity, quota.seen, helper=configured_api_child)),
                  solve_send_mark(accumulated_usage, event_queue, task_id, work_attempt(getattr(owner, "tool_context", None), task_id),
                                  drive_root=canonical_owner_root(drive_root))):  # the work's own store, its task drive's too
                msg, usage = _send_main_candidate(
                    llm, kwargs, model=model, use_local=use_local, deadline_ts=deadline_ts,
                    physical_context=physical_context, candidate_predicate=candidate_predicate if attempt == 0 else None,
                    physical_fit_predicate=physical_fit_predicate, send_clock_policy=send_clock_policy,
                    canonical_messages=messages, native_source_target=(drive_root, task_id))
                response_received_at = utc_now_iso()
            quota = None  # A returned response cannot attest a pre-dispatch refusal.
            physical = _own_capture(last_physical_attempt_capture(), prior)
            included = letter.observe(physical, usage) if letter else None
            mark_last_answer(accumulated_usage)
            host_route = usage.get("model_role_route") or {}
            model, use_local = host_route.get("model", model), host_route.get("use_local", use_local)
            note_prefix_answer(accumulated_usage, usage, model, use_local)  # a reply that read its input moves its route's base
            physical_context, send_options, max_tokens = _take_main_reprepare(accumulated_usage, physical_context, send_options, max_tokens)
            context_fit_event_fields = _context_fit_event_fields(accumulated_usage, usage) if physical_context is not None else {}
            later_output_limit = _take_response_facts(usage, msg, accumulated_usage)
            cost, display_model, provider, cost_estimated = _normalize_usage_cost(
                usage, model=model, use_local=use_local, provider=getattr(physical, "provider", "") or "unknown")
            accumulated_usage["_observed_route"] = observed_route_stamp(usage)
            add_usage(accumulated_usage, usage)
            fold_retrieval_usage(accumulated_usage, usage)
            response_ref = record_main_response(
                drive_root, task_id=task_id, llm_call_id=llm_call_id,
                msg=msg, usage=usage, accumulated_usage=accumulated_usage, call_ids=call_ids,
                model=model, display_model=display_model, provider=provider, use_local=use_local,
                request_ref=request_ref, physical=physical, host_route=host_route,
                model_account_override=send_options["model_account_override"],
                persist=persist_observed_call, writer=persist_call, now=utc_now_iso,
            )
            category = task_type if task_type in ("evolution", "consciousness", "review", "summarize") else "task"
            emit_llm_usage_event(
                event_queue, task_id, display_model,
                {**usage, "llm_call_id": llm_call_id, "execution_id": execution_id,
                 "round_id": round_id, "round": round_idx},
                cost, category, provider=provider, source="loop", cost_estimated=cost_estimated,
                response_received_at=response_received_at,
            )
            tool_calls = msg.get("tool_calls") or []
            content = msg.get("content")
            if local_consideration and not included:
                attempts.close(None, accumulated_usage)
                _emit_main_llm_call_state(event_queue, call_identity, "failed", capture=physical,
                                          processing_last=answered_receipt(usage), response_received_at=response_received_at)
                return None, cost  # the reply is retained above, but cannot act for the original room
            accumulated_usage["_presence_pre_dispatch_only"] = False  # a response has been received
            _replace_response_meta(response_meta_out, usage, msg, later_output_limit=later_output_limit)
            # A provider-stated terminal that is no result reads as a reply without usable output (``reply_usability``).
            if usage_reply_usability(usage, msg) == "unusable" or (not tool_calls and (not content or not content.strip())):
                event_type, is_provider_glitch, permanent = _record_and_emit_empty_response(
                    usage=usage, msg=msg, accumulated_usage=accumulated_usage,
                    event_queue=event_queue, drive_logs=drive_logs, task_id=task_id,
                    execution_id=execution_id, round_id=round_id, llm_call_id=llm_call_id,
                    round_idx=round_idx, attempt=attempt, model=model, role=host_route.get("role", model_role), task_type=task_type,
                    content=content, tool_calls=tool_calls, request_ref=request_ref,
                    response_ref=response_ref, transient_budget=transient_budget,
                    context_fit_event_fields=context_fit_event_fields, task_attempt=task_attempt, attempts=attempts)
                _emit_main_llm_call_state(event_queue, call_identity, "failed", processing_last=answered_receipt(usage),
                                          response_received_at=response_received_at)
                if (continuation_retry is None or attempt == first_attempt) and not permanent and attempt < transient_budget - 1 and accumulated_usage.keys().isdisjoint((RESTORED_UNKNOWN_ROUND_KEY, TIMEOUT_REPEAT_KEY)):
                    if _sleep_within_deadline(min(2.0 ** attempt, _TRANSIENT_BACKOFF_CAP_SEC), deadline_ts):
                        # Only a glitch that is actually retried asks the gateway for a fresh response.
                        continuation_retry = None  # a received reply on entry used its existing recovery, not the upload retry
                        response_cache_bypass_requested |= event_type == "provider_incomplete_response" and not usage.get("provider_error")
                        continue
                    _emit_retry_deadline_exhausted(
                        drive_logs, task_id=task_id, execution_id=execution_id,
                        round_id=round_id, round_idx=round_idx, attempt=attempt,
                        model=model, error_kind=event_type,
                    )
                if _empty_response_wall_spent(is_provider_glitch, permanent, usage):
                    accumulated_usage[RETRY_WALL_EXHAUSTED_KEY] = True
                return None, cost
            attempts.close(None, accumulated_usage)  # a refusal outlived by its own retry still has one row and fact
            accumulated_usage["_last_llm_call_meta"]["usable_reply"] = True  # this call's own row, filed by ``record_main_response``
            for stale in ("_quota_round", "execution_status", "result_status", "reason_code", RETRY_WALL_EXHAUSTED_KEY, RETRY_ATTEMPTS_SPENT_KEY,
                          RESTORED_UNKNOWN_ROUND_KEY, LEGACY_RESUME_SEND_KEY, TIMEOUT_REPEAT_KEY, "_pending_transport_outcome"):
                accumulated_usage.pop(stale, None)  # a USABLE response closes the round's repeat records and Resume claim
            accumulated_usage["rounds"] = accumulated_usage.get("rounds", 0) + 1
            cache_facts, duration_ms = _record_round_cache_facts(accumulated_usage, usage, round_idx=round_idx,
                round_id=round_id, model=display_model, provider=provider, physical=physical)
            emit_main_round_finished(event_queue, drive_logs, {
                **{key: accumulated_usage[key] for key in ("first_request_at", "first_answer_at")},
                **_scope_lineage(), "reasoning_effort": effort, "provider": provider,
                **cache_facts, "duration_ms": duration_ms, "cost_usd": cost,
                "request_ref": request_ref.get("manifest_ref") if request_ref else None,
                "response_ref": response_ref.get("manifest_ref") if response_ref else None,
            }, {"task_id": task_id, "task_type": task_type, **call_ids, "task_attempt": task_attempt, "model": display_model},
                usage=usage, message=msg, context_fit_fields=context_fit_event_fields, rounds=accumulated_usage["rounds"], now=utc_now_iso)
            _emit_main_llm_call_state(event_queue, call_identity, "finished", capture=physical,
                                      processing_last=answered_receipt(usage), response_received_at=response_received_at)
            return msg, cost
        except Exception as e:
            e.attempt_position = attempt  # a replacement (including forced Low) resumes at this position
            if quota is not None: quota.refused(e, prior)
            capture = None if preparing else _own_capture(physical_attempt_capture_from_exception(e), prior)
            host_route = getattr(e, "model_role_route", {}) or {}
            failed_route = host_route.get("model", model), host_route.get("use_local", use_local)
            remember_control_hold(e, accumulated_usage, call_ids, *failed_route)
            if isinstance(e, UsageAccountingError) and not unreleased_engine_attempt(e) and not (letter and isinstance(e, _PhysicalSendNotStarted)):
                if letter: letter.settle(capture)
                attempts.close(None, accumulated_usage)
                _emit_main_llm_call_state(event_queue, call_identity, "failed", response_received_at=response_received_at)
                propagate_model_control(e, role=model_role)
                return helper_recovery.retry_handover(e, accumulated_usage, call_ids, capture)
            ended = _end_unsent_main(e, deadlines, owner, letter, lambda: refuse_dispatch(llm_call_id),
                                     preparing=preparing, capture=capture, quota=quota, restricted=local_consideration)
            if ended == "reserve": return None, None  # the caller still owns finalization
            if getattr(e, "route_caution_used", None):  # an earlier send of the call went on that route
                note_route_caution(accumulated_usage, e.route_caution_used[0], route=e.route_caution_used[1])
            if getattr(e, "route_caution", None):
                route_caution = (e.route_caution, bool(getattr(e, "route_withheld", False)), getattr(e, "route_caution_key", ""))
            note_withheld_route(accumulated_usage, route_caution)
            exchange = getattr(e, "tool_exchange_settle", None)
            if ended == "plain":
                attempts.close(e, accumulated_usage)
                _emit_main_llm_call_state(event_queue, call_identity, "failed", capture=capture)
                raise PhysicalAttemptPreconditionFailed("optional letter send was not started",
                                                        attempt_id=getattr(capture, "attempt_id", "")) from e
            model, use_local = failed_route
            take_failed_route(e, accumulated_usage, model)
            if isinstance(e, ClaudexorModelNotDispatched) and not e.operation_id and not e.route:
                accumulated_usage.pop("_model_route", None)  # no engine operation observed a route; keep the prepared fit
            if continuation_retry is not None and attempt == first_attempt and answer_on_chain(e): continuation_retry = None
            if REBOUND_SEND_KEY in accumulated_usage:  # a wait's reprepare bound a new route inside this attempt
                physical_context, send_options, max_tokens = _take_main_reprepare(accumulated_usage, physical_context, send_options, max_tokens)
                context_fit_event_fields = _context_fit_event_fields(accumulated_usage)
            if _handle_main_llm_call_exception(e, _LlmErrorContext(
                    task_id=task_id, task_type=task_type, execution_id=execution_id,
                    round_id=round_id, llm_call_id=llm_call_id, round_idx=round_idx,
                    attempt=attempt, model=model, use_local=bool(use_local), request_ref=request_ref,
                    drive_logs=drive_logs, event_queue=event_queue,
                    accumulated_usage=accumulated_usage,
                    context_fit_event_fields=context_fit_event_fields,
                    task_attempt=task_attempt, deadline_ts=deadline_ts,
                    max_retries=max_retries, transient_budget=transient_budget,
                    owner_input_check=owner_input_check,
                    configured_api_child=configured_api_child,
                    requested_profile=host_route.get("credential_profile_id", send_options["model_account_override"]),
                    model_role=host_route.get("role", model_role), round_entry=round_entry,
                    prior_attempt_id=prior, refused_send=attempts.close(e, accumulated_usage),
                    plain_request_follows=bool(letter and not local_consideration and getattr(e, "role_order_unrepaired", False)),
                ),
                call_identity, continuation=continuation_retry, attempts=attempts, quota=quota,
                response_received_at=response_received_at,
            ):
                break
    return _end_unanswered(accumulated_usage, route_caution, exchange)
