"""Nanny input into a delegated run's LIVE session: the answer to its question,
and a live message into its running turn.

Extracted from ``ouroboros/tools/delegate.py`` when that module crossed its size
gate — the same split as ``delegate_output`` / ``delegate_progress`` /
``delegate_containment``, and one coherent concern: the engine parks a run on an
AskUserQuestion-style interaction (full question text/options on the run detail;
a row carrying ``timeout_at`` benign-declines at the engine timeout, a null one
waits until answered), and the nanny — the task that owns the
run — is the party that answers (owner decision 7=A, poltergeist phase B).
``_delegate_message`` is the same concern one step earlier: a message placed
into the run's live turn through the engine's capability-declared channel
(``liveInput`` on the route's catalog row), typed end to end and never guessed.
``tools.delegate`` re-exports these names, so every existing reference (and the
tests) still finds them there, and ``_REPORTED_INTERACTIONS`` stays one object.

A row's ``delivery`` decides what the engine's ``delivered`` means. ``blocking``
held the run, and the answer resumes it. ``async`` held nothing: the run never
stopped, the answer is only handed to the agent's next user message, so it
confirms no ``source_response``. A call reads the row only where the answer
depends on it (``reply_to``, a verified source); the ordinary answer reads none
just for a sentence, so its receipt names both meanings and claims neither, and
an unread or unknown kind confirms no source.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from typing import Callable, Any, Dict, List, Optional, Tuple

from ouroboros.delegate_output import _PAYLOAD_ENVELOPE_HEADROOM, _stage_full_output
from ouroboros.delegate_shared import (
    AGENT_FAULT_CODE,
    SUBSTRATE_REFUSAL_CODE,
    _emit,
    _fail,
    _owned_run,
    message_run,
    delegate_result,
    refusal_host_code,
)
from ouroboros.delegate_reply import addressed_questions, validate_answer_address, require_pending_address
from ouroboros.tool_capabilities import tool_result_limit
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import ToolResult
from ouroboros.utils import truncate_within_limit

log = logging.getLogger(__name__)

# Which interaction ids each run has ALREADY had returned as a `waiting_on_user` payload, process-local:
# the durable fact is the engine's own pending-interaction store, and losing this memo (a new process)
# costs one duplicate return. Without it a nanny that escalated a question up the task hierarchy and
# waited again would get the same known question back, whole, at every wake.
_REPORTED_INTERACTIONS: Dict[str, frozenset] = {}
_REPORTED_INTERACTIONS_MAX_KEYS = 128

# Inline bounds for the waiting_on_user preview when the full question set spills.
_QUESTION_PREVIEW_CHARS = 600
_OPTION_PREVIEW_CHARS = 200
# EVERY harness-authored DISPLAY scalar is bounded, not just question/options
# (F2): the header, source tool and timestamps are engine/harness-authored
# strings too, and a 50k header pushed a "bounded" projection to 3x the tool
# budget. The one exception is the ANSWER KEYS (R2-8): `interaction_id` and
# `question_id` are echoed verbatim into delegate_answer, so a truncated key
# with an embedded marker yields an engine not_found — keys ride whole, and a
# row whose keys alone overflow the budget is dropped WHOLE with the counter
# instead (the full set is staged to the artifact regardless).
_SCALAR_PREVIEW_CHARS = 200
_MAX_INLINE_QUESTIONS = 3
_MAX_INLINE_OPTIONS = 12


def _interactions_are_news(run_id: str, pending: List[Dict[str, Any]], acknowledged: Any = ()) -> bool:
    """True when this pending set has not been returned for this run yet — and
    record it. A re-ask after a decline is a NEW interaction id, so it is news.
    ``acknowledged`` is what the run's acknowledged wakes durably showed: a process
    with no memory of the run (a cold sleep woke in a new one) does not show it again."""
    ids = frozenset(str(row.get("interaction_id") or "") for row in pending)
    if _REPORTED_INTERACTIONS.get(run_id) == ids:
        return False
    if run_id not in _REPORTED_INTERACTIONS and ids and ids <= frozenset(str(item) for item in acknowledged):
        _REPORTED_INTERACTIONS[run_id] = ids
        return False
    if run_id not in _REPORTED_INTERACTIONS \
            and len(_REPORTED_INTERACTIONS) >= _REPORTED_INTERACTIONS_MAX_KEYS:
        _REPORTED_INTERACTIONS.pop(next(iter(_REPORTED_INTERACTIONS)))
    _REPORTED_INTERACTIONS[run_id] = ids
    return True


def _preview_scalar(value: Any, limit: int) -> Any:
    """Bound ONE harness-authored scalar for the inline projection; non-strings
    pass through untouched (a ``None`` header stays ``None``). Strict cut
    (marker INSIDE the limit): these are preview fields — the full values ride
    the spilled artifact — so the budget wins over the anti-waste floor."""
    return truncate_within_limit(value, limit) if isinstance(value, str) else value


def _bounded_interactions(pending: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """A budget-safe projection of the pending questions, with the cuts COUNTED.

    EVERY harness-authored display scalar is bounded (F2) — question, options,
    header, source tool, timestamps — because each of them crosses the trust
    boundary from the engine/harness: a single 50k header made the "bounded"
    projection 3x the tool budget while every question field obeyed its cap.
    The ANSWER KEYS (`interaction_id`, `question_id`) ride WHOLE (R2-8): they
    are echoed verbatim into delegate_answer, so a 160-char cut with an
    embedded marker produced an id the engine has never issued (not_found).
    An oversized-key row is handled by the shed loop dropping the row whole.
    """
    out: List[Dict[str, Any]] = []
    for row in pending:
        questions = row.get("questions") or []
        shown = [{
            "question_id": str(question.get("question_id") or ""),
            "question": truncate_within_limit(
                str(question.get("question") or ""), _QUESTION_PREVIEW_CHARS),
            "header": _preview_scalar(question.get("header"), _SCALAR_PREVIEW_CHARS),
            "options": [
                {"label": truncate_within_limit(
                    str(option.get("label") or ""), _OPTION_PREVIEW_CHARS)}
                for option in (question.get("options") or [])[:_MAX_INLINE_OPTIONS]
            ],
            "multi_select": bool(question.get("multi_select")),
        } for question in questions[:_MAX_INLINE_QUESTIONS]]
        out.append({
            "interaction_id": str(row.get("interaction_id") or ""),
            **{key: row[key] for key in ("run_id", "attempt_id", "harness_id", "reply_to") if key in row},
            "source_tool": _preview_scalar(row.get("source_tool"), _SCALAR_PREVIEW_CHARS),
            "requested_at": _preview_scalar(row.get("requested_at"), _SCALAR_PREVIEW_CHARS),
            "timeout_at": _preview_scalar(row.get("timeout_at"), _SCALAR_PREVIEW_CHARS),
            **({"delivery": _preview_scalar(row["delivery"], _SCALAR_PREVIEW_CHARS)} if "delivery" in row else {}),
            "questions": shown,
            "questions_omitted": max(0, len(questions) - len(shown)),
        })
    return out


def _waiting_on_user_note(pending: List[Dict[str, Any]], async_only: bool = False) -> str:
    """The immediate waiting note, its expiry claim keyed on the rows' own
    ``timeout_at`` (R2-7e): a null ``timeout_at`` means NO automatic expiry, so
    promising a benign decline there would invite waiting for a timeout that
    never comes. ``async_only`` is the whole set's fact (claudexor #628): the
    agent keeps working, and an answer is a handoff to its next user message."""
    from ouroboros.delegate_progress import waiting_expiry_clause

    if async_only:
        return (
            "The run KEEPS WORKING: the question(s) above hold nothing (async_questions_only; "
            f"each row's delivery is async); {waiting_expiry_clause(pending, True)}. Answer "
            "with delegate_answer(run_id, interaction_id, answers=[{question_id, "
            "selected_labels, free_text}]) when an answer would help: it reaches the agent "
            "as its next user message in this session, and `delivered` means the engine "
            "handed it over, not that the agent read it. A question ABOVE your authority "
            "(spending money, changing scope, external actions) is not yours to guess: "
            "escalate it with escalate(question, options, stake, assumption, reply_to=<address "
            "above>) — as a subagent you escalate to your PARENT task — and keep waiting with "
            "delegate_wait. If the question carries a source-request envelope, answer with "
            "source_response={schema:1, kind:'source_response', complete_sha256, source, "
            "start_char, end_char, text}; the host verifies the exact canonical range before "
            "delivering it, and that handoff alone does not confirm its delivery. Do not "
            "promote a partial preview to complete authority. Do not cancel a run merely "
            "because it asked a question."
        )
    mixed = (" Rows whose delivery is async hold nothing; the others hold the run."
             if any(row.get("delivery") == "async" for row in pending if isinstance(row, dict)) else "")
    return (
        "The run is PAUSED on the question(s) above and stays paused until "
        f"answered; {waiting_expiry_clause(pending)}.{mixed} Answer with "
        "delegate_answer(run_id, interaction_id, answers=[{question_id, "
        "selected_labels, free_text}]) — answer from the task context you "
        "already hold. A question ABOVE your authority (spending money, "
        "changing scope, external actions) is not yours to guess: escalate it "
        "with escalate(question, options, stake, assumption, reply_to=<address above>) — as a subagent "
        "you escalate to your PARENT task (the owner sees only what no "
        "ancestor answers), the reply reaches your mailbox on a later round, "
        "and you relay it back with delegate_answer — meanwhile keep waiting "
        "with delegate_wait. If the question carries a source-request envelope, answer "
        "with source_response={schema:1, kind:'source_response', complete_sha256, "
        "source, start_char, end_char, text}; the host verifies the exact canonical "
        "range before delivering it. Do not promote a partial preview to complete "
        "authority. Do not cancel a run merely because it asked a question."
    )


# Route fact of EVERY pending question, inline, spilled and re-waited alike: a run
# paused on a question keeps its session, so the answer (delegate_answer, free_text
# included) resumes THIS session rather than starting a new physical run — and each
# resumed turn is a paid/quota round. Its honest opposite is the ``input_required``
# terminal's ``continuation: new_physical_run`` (delegate_terminal_evidence). Neutral
# on purpose: nothing here names a question a contribution or an exchange.
SAME_SESSION_CONTINUATION: Dict[str, str] = {
    "continuation": "same_session",
    "continuation_note": ("the answer resumes THIS session (delegate_answer, free_text "
                          "included); each resumed turn is a paid/quota round"),
}
# The same route for questions that hold nothing (claudexor #628): the agent never paused, and
# an answer is handed to THIS running session as its next user message, not a resumed turn.
ASYNC_SESSION_CONTINUATION: Dict[str, str] = {
    "continuation": "same_session",
    "continuation_note": ("the answer reaches THIS running session as the agent's next user "
                          "message (delegate_answer, free_text included); nothing was paused"),
}


def _waiting_on_user_payload(ctx: ToolContext, run_id: str, state: str,
                             last_seq: int, pending: List[Dict[str, Any]],
                             source_request: Any = None, source_verification: Any = None,
                             async_only: bool = False, detail: Any = None, facts: str = "") -> str:
    """The IMMEDIATE typed return for a run that is waiting on an answer.

    ``async_only`` says no question of this WHOLE set holds the run; given the run
    ``detail`` it is judged there (``claudexor_observation.question_attention``),
    before any preview below can shed the only blocking row. The same ``detail`` gives
    what its snapshot reports of tool rows and compactions (``observed_activity``,
    ``facts``: how the read asked): a spilled set's artifact holds it whole, and inline
    it takes only the room the questions leave (``delegate_progress.fit_activity``), else
    the address where this read keeps it.

    The full question text rides inline when it fits the tool budget; otherwise
    the WHOLE set spills to the task drive (sha256/size receipt — never the
    generic head-truncation, which severs JSON mid-string) and the inline view is
    a counted bounded preview. The spill file's name is INTERACTION-ADDRESSED
    (``<run>.<sha12>.interactions.json``, F15): a different pending set writes a
    different file, so a receipt handed out for an earlier set keeps describing
    bytes that still exist instead of being silently overwritten.
    """
    if detail is not None:
        from ouroboros.gateways.claudexor_observation import question_attention

        async_only = question_attention(detail, pending)[1]
    pending = addressed_questions(str(getattr(ctx, "task_id", "") or ""), run_id, pending)
    full: Dict[str, Any] = {
        "status": "waiting_on_user",
        "run_id": run_id,
        "state": state,
        "last_seq": last_seq,
        "pending_interactions": pending,
        **({"async_questions_only": True} if async_only else {}),
        "note": _waiting_on_user_note(pending, bool(async_only)),
        **(ASYNC_SESSION_CONTINUATION if async_only else SAME_SESSION_CONTINUATION),
    }
    if isinstance(source_request, dict) and source_request:
        full["work_order_source_request"] = dict(source_request)
    if isinstance(source_verification, dict) and source_verification:
        full["work_order_verification"] = dict(source_verification)
    artifact_payload = {key: full[key] for key in (
        "run_id", "pending_interactions", "work_order_source_request", "work_order_verification",
    ) if key in full}
    if detail is None:
        return json.dumps(_interactions_payload(ctx, full, "delegate_wait", artifact_payload),
                          ensure_ascii=False, indent=2)
    from ouroboros.delegate_progress import activity_source, compact_activity, fit_activity, observed_activity

    stage = activity_source(ctx, run_id)
    artifact_payload["observed_activity"] = whole = observed_activity(detail, facts=facts, stage=stage)
    payload = _interactions_payload(ctx, full, "delegate_wait", artifact_payload)
    room = tool_result_limit("delegate_wait") - _PAYLOAD_ENVELOPE_HEADROOM
    spilled = bool((payload.get("interactions_delivery") or {}).get("artifact"))
    # Whole questions that leave no room for even the counts keep this read's activity at an address (or say why
    # none): the wake carrying this payload spills whole when that state overflows it.
    fit_activity(payload, whole, lambda: compact_activity(whole, stage), room,
                 "in_interactions_artifact" if spilled else "withheld_for_the_questions",
                 source=None if spilled else activity_source(ctx, run_id, view=True))
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _interactions_payload(ctx: ToolContext, full: Dict[str, Any], tool_name: str,
                          artifact_payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Fit the caller's envelope; spill the complete observation before previewing.

    Shared by wait and message refusal; neither rendering path marks questions
    as reported. Whole answer keys survive inline or in the addressed artifact.
    """
    run_id, pending = full["run_id"], full.get("pending_interactions", [])
    budget = tool_result_limit(tool_name)
    text = json.dumps(full, ensure_ascii=False, indent=2)
    if len(text) <= budget - _PAYLOAD_ENVELOPE_HEADROOM:
        return full
    spill = (json.dumps(artifact_payload, ensure_ascii=False, indent=2)
             if artifact_payload is not None else text)
    spill_sha = hashlib.sha256(spill.encode("utf-8", "replace")).hexdigest()[:12]
    try:
        artifact = _stage_full_output(ctx, run_id, spill,
                                      suffix=f".{spill_sha}.interactions")
    except Exception:
        log.warning("Failed to stage pending interaction observation", exc_info=True)
        artifact = None
    full["interactions_delivery"] = {
        "complete": False,
        "artifact": artifact,
        "read_next": ({"tool": "read_file", "root": artifact["root"],
                       "path": artifact["path"], "start_line": 1, "max_lines": 2000}
                      if artifact else None),
        "note": (
            "The inline questions are a bounded preview; the artifact holds the FULL "
            "question set, and its sha256/size above is the completeness receipt — "
            "read it to EOF before answering. Preview option labels are not exact "
            "selectable values."
            if artifact else
            "PARTIAL AND UNRECOVERABLE INLINE: the full question set could not be "
            "staged to the task drive. Treat the preview as incomplete; do not answer "
            "using preview labels. Re-check with delegate_wait."
        ),
    }
    # The preview must FIT, not merely be smaller: rows shed from the tail with
    # the cut counted (same discipline as every other bounded delivery here),
    # measured on the rendered payload rather than estimated.
    bounded = _bounded_interactions(pending)
    while True:
        full["pending_interactions"] = bounded
        full["interactions_omitted"] = max(0, len(pending) - len(bounded))
        rendered = json.dumps(full, ensure_ascii=False, indent=2)
        if len(rendered) <= budget - _PAYLOAD_ENVELOPE_HEADROOM:
            return full
        if len(bounded) <= 1 and "advances" in full:
            # The question is the point of this payload: the compact advances
            # ride-along yields before the last question row does.
            full.pop("advances", None)
            continue
        if not bounded:
            if tool_name == "delegate_message":
                return _bounded_message_envelope(full, budget - _PAYLOAD_ENVELOPE_HEADROOM)
            # Nothing left to shed: the remaining bytes are this module's own
            # envelope plus the artifact receipt, which cannot realistically
            # overflow — hand back what there is.
            return full
        bounded = bounded[:-1]
        if not bounded:
            # R2-4 last resort (proven 15 210 > 15 000): when even the single
            # remaining bounded row is over budget after the advances yielded,
            # the row is DROPPED too — the counted omission plus the staged
            # artifact (sha256/size receipt above) is what ships, never a
            # payload the generic truncator would sever mid-structure.
            full["interactions_note"] = (
                "not even one bounded question row fits this payload; "
                + ("read the staged artifact above to EOF before answering." if artifact else
                   "the full source could not be staged; re-check with delegate_wait.")
            )


# What each typed answer outcome MEANS for the nanny — relayed verbatim so the
# model never re-derives semantics from an enum member.
_ANSWER_NOTES = {
    # The plain receipt: this call did not read the answered row, or read a kind this host
    # does not know. The two below are earned by a row it did read.
    "delivered": "The engine reports the answer delivered to the live session; this receipt "
                 "alone does not say whether the question held the run. If it did "
                 "(delivery=blocking), the run resumes on the answer; if it held nothing "
                 "(delivery=async), the answer reaches the agent as its next user message, "
                 "which does not prove the agent read it. Keep watching with delegate_wait.",
    "delivered_blocking": "The answer reached the live session; the run resumes on it. "
                          "Keep watching with delegate_wait.",
    # ``delivered`` for a question that held nothing (claudexor #628): a handoff only.
    "delivered_async": "The engine handed the answer to the running session as the agent's "
                       "next user message; that is a handoff, not proof the agent read it, "
                       "and the run was never paused on it. Keep watching with delegate_wait.",
    "already_resolved": "The interaction was already resolved: it expired, the run ended, "
                        "or an earlier answer landed. This answer was not accepted; do "
                        "NOT re-post this or any other answer for it.",
    "not_found": "No such pending interaction (or run) exists on the daemon. "
                 "Re-read the run with delegate_wait before doing anything else.",
    "rejected": "The engine refused the answer set as invalid for these questions "
                "(see detail). Fix the answer rows for this interaction or leave it "
                "unanswered. This refusal says nothing about whether the run is held "
                "or when the question expires.",
}


def _normalized_answers(
    answers: Any, source_response: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[List[Dict[str, Any]]], Optional[ToolResult]]:
    """The wire-shaped answer rows, or a typed argument refusal.

    Model-facing snake_case in, engine camelCase out — one translation, here.
    STRICT before the POST (F14): labels must be a list of STRINGS and every row
    must carry a non-empty label set and/or free text. Nothing is coerced — a
    number silently str()-ed into a label, or an empty row posted as "an answer",
    changes the intent the engine acts on, which is worse than a typed refusal
    the model can fix.
    """
    if not isinstance(answers, list) or not answers:
        return None, _fail(
            "delegate_answer", "answers_required",
            "answers must be a non-empty list of {question_id, selected_labels, "
            "free_text} rows — one per question you are answering. To deliberately "
            "NOT answer, simply keep waiting (a question with a timeout_at declines "
            "benignly at the engine timeout; timeout_at=null waits until answered).",
        )
    wire: List[Dict[str, Any]] = []
    source_text = ""
    source_attached = False
    if isinstance(source_response, dict):
        source_text = json.dumps(
            {"schema": 1, "kind": "source_response", **source_response},
            ensure_ascii=False, separators=(",", ":"), sort_keys=True,
        )
    for row in answers:
        if not isinstance(row, dict) or not str(row.get("question_id") or "").strip():
            return None, _fail(
                "delegate_answer", "answer_row_invalid",
                "Every answers row needs the question_id from the waiting_on_user "
                "payload (plus selected_labels and/or free_text).",
            )
        labels = row.get("selected_labels")
        if labels is None:
            labels = []
        if not isinstance(labels, list) or any(not isinstance(label, str) for label in labels):
            return None, _fail(
                "delegate_answer", "answer_row_invalid",
                "selected_labels must be a list of STRINGS — the option labels "
                "verbatim from the waiting_on_user payload. Nothing is coerced: a "
                "number or object in the list would silently change which option "
                "you picked.",
            )
        free_text = row.get("free_text")
        if free_text is not None and not isinstance(free_text, str):
            return None, _fail(
                "delegate_answer", "answer_row_invalid",
                "free_text must be a string when present — nothing is coerced.",
            )
        if not any(label.strip() for label in labels) and not (free_text or "").strip():
            return None, _fail(
                "delegate_answer", "answer_row_empty",
                "Every answers row needs a non-empty selected_labels and/or "
                "free_text — an empty row is not an answer. To deliberately NOT "
                "answer, keep waiting (a question with a timeout_at declines "
                "benignly at the engine timeout; timeout_at=null waits until "
                "answered).",
            )
        encoded_free_text = free_text if isinstance(free_text, str) and free_text else None
        if source_text and not source_attached:
            encoded_free_text = (
                f"{encoded_free_text}\n\n[SOURCE_RESPONSE]\n{source_text}"
                if encoded_free_text else source_text
            )
            source_attached = True
        wire.append({
            "questionId": str(row.get("question_id")).strip(),
            "selectedLabels": list(labels),
            "freeText": encoded_free_text,
        })
    return wire, None


def _answer_delivery_unknown(gateway: Any, run_id: str, interaction_id: str,
                             exc: Exception,
                             seconds_left: Optional[float] = None,
                             *, is_peer: bool = False,
                             pin: Optional[Dict[str, Any]] = None) -> ToolResult:
    """The typed outcome for a transport that died mid-answer: re-read, never re-guess.

    An ambiguous failure means the answer MAY have landed. The one forbidden move
    is auto-retrying a DIFFERENT answer — that turns one ambiguous delivery into
    two conflicting intents — so the hint names the same-answer retry or the
    re-read, from what the detail actually shows.

    ``seconds_left`` is the caller's remaining internal time budget (F8/sol #5):
    a non-positive value SKIPS the re-read entirely — a call whose budget is
    spent issues no further wire calls — and otherwise bounds it.
    """
    still_pending: Optional[bool] = None
    reserved = False
    if seconds_left is None or seconds_left > 0:
        try:
            from ouroboros.delegate_progress import poll_bound
            from ouroboros.gateways.claudexor import pending_interactions as cx_pending

            kwargs = ({} if seconds_left is None
                      else {"timeout_sec": poll_bound(seconds_left)})
            detail = gateway.get_run(run_id, **kwargs)
            matched = next((row for row in cx_pending(detail) if row["interaction_id"] == interaction_id), None)
            still_pending = matched is not None
            reserved = bool(matched and matched.get("delivery_state") == "reserved")
        except Exception:
            still_pending = None
    if is_peer:
        delivery_state = ("reserved_unconfirmed" if reserved else "pending_unconfirmed" if still_pending is True
                          else "unconfirmed")
        if reserved:
            hint = ("the receiver reserved this answer on the wire, but mailbox delivery to the asking task is "
                    "INCOMPLETE (not confirmed). Retry delegate_answer with the EXACT SAME answers (and the same "
                    "reply_to) while permitted to verify or complete delivery; NEVER post a different answer for "
                    "this interaction.")
        elif still_pending is True:
            hint = ("the interaction is STILL PENDING, so the answer most likely never arrived: retry "
                    "delegate_answer with the EXACT SAME answers while permitted; NEVER post a different answer.")
        elif still_pending is False:
            hint = ("the question is not listed as pending now (the answer may have landed with a lost receipt, "
                    "been held while the link is paused or its rules changed, or resolved another way). Delivery is "
                    "NOT confirmed: check with delegate_wait or retry delegate_answer with ONLY the EXACT SAME "
                    "pinned answer while permitted to verify confirmation; NEVER post a different answer.")
        elif seconds_left is not None and seconds_left <= 0:
            hint = ("this call's own time budget is spent, so the detail was NOT re-read. Delivery is NOT "
                    "confirmed: re-check with delegate_wait or retry ONLY the EXACT SAME pinned answer while "
                    "permitted; NEVER post a different answer for this interaction.")
        else:
            hint = ("the run detail could not be re-read either. Delivery is NOT confirmed: re-check with "
                    "delegate_wait or retry ONLY the EXACT SAME pinned answer while permitted; NEVER post a "
                    "different answer for this interaction.")
        payload: Dict[str, Any] = {
            "status": "delivery_unknown", "delivery_state": delivery_state, "confirmed": False,
            "run_id": run_id, "interaction_id": interaction_id, "still_pending": still_pending,
            "transport_error": f"{getattr(exc, 'code', type(exc).__name__)}: {exc}",
            "note": f"The answer POST did not come back confirmed; {hint}",
        }
        if isinstance(pin, dict) and pin.get("letter_id"):
            payload["pinned_letter_id"] = str(pin["letter_id"])
        return delegate_result(payload)
    if still_pending is True:
        hint = ("the interaction is STILL PENDING, so the answer most likely never "
                "arrived: retry delegate_answer with the SAME answers.")
    elif still_pending is False:
        hint = ("the interaction is NO LONGER PENDING: the answer may have been "
                "delivered, or it resolved another way (timeout, run end). Re-read "
                "the run with delegate_wait; do NOT re-post, and NEVER post a "
                "different answer for this interaction.")
    elif seconds_left is not None and seconds_left <= 0:
        hint = ("this call's own time budget is spent, so the detail was NOT "
                "re-read. Re-check with delegate_wait before anything else, and "
                "NEVER post a different answer for this interaction.")
    else:
        hint = ("the run detail could not be re-read either. Re-check with "
                "delegate_wait before anything else, and NEVER post a different "
                "answer for this interaction.")
    return delegate_result({
        "status": "delivery_unknown",
        "run_id": run_id,
        "interaction_id": interaction_id,
        "still_pending": still_pending,
        "transport_error": f"{getattr(exc, 'code', type(exc).__name__)}: {exc}",
        "note": f"The answer POST did not come back typed; {hint}",
    })


_PEER_REMOTE_REFUSALS = frozenset({
    "link_paused", "peer_may_not_start", "link_silent", "install_mismatch", "link_unknown", "panic_hold",
})


def _peer_address_exact(address: dict, entry: Any, iid: str) -> bool:
    """A peer question address must carry this exact starter, run, interaction and single question_id."""
    return (
        set(address) == {"starter_task_id", "run_id", "interaction_id", "question_ids"}
        and address.get("starter_task_id") == entry.task_id
        and address.get("run_id") == entry.run_id
        and address.get("interaction_id") == iid
        and address.get("question_ids") == [iid]
    )


def _peer_answer_receipt(ctx: ToolContext, entry: Any, rid: str, iid: str, wire: list) -> Optional[ToolResult]:
    """An answer to a linked Ouroboros's question already settled for this exact starter, run, question and bytes
    (``delegate_message_store`` pin): its confirmed receipt (the ``msg_id`` the asking work's mailbox recorded),
    returned before any new decision (the words' reading, the link's state, this task's launch gate) with nothing
    sent or read again; another answer pinned for that question is refused before its reading. ``None`` when this
    answer still needs its send: no pin, an unconfirmed one of these same bytes, or rows the send path refuses."""
    from ouroboros.delegate_message_store import peer_answer_pin_matches, read_peer_answer_pin
    from ouroboros.gateways.claudexor import ClaudexorUnavailable
    from ouroboros.gateways.peer import peer_answer_letter

    pin = read_peer_answer_pin(ctx, entry, iid)
    if pin is None:
        return None
    try:
        lid, _body, raw = peer_answer_letter(rid, iid, wire)
    except ClaudexorUnavailable:
        return None
    if not peer_answer_pin_matches(pin, entry, iid, lid, raw):
        return _fail("delegate_answer", "peer_answer_conflict",
                     "another answer was already pinned for this peer question; replacing it with different bytes "
                     "is forbidden — retry the exact same answer or re-read with delegate_wait; nothing was sent",
                     run_id=rid, host_code=AGENT_FAULT_CODE)
    msg_id = str(pin.get("msg_id") or "").strip()
    if pin.get("delivery_state") != "confirmed" or not msg_id:
        return None
    return delegate_result({
        "status": "delivered", "run_id": rid, "interaction_id": iid, "accepted": True, "detail": "",
        "confirmed": True, "delivery_state": "confirmed", "replayed": True,
        "receipt": {"letter_id": lid, "msg_id": msg_id},
        "note": (f"This exact answer was delivered earlier: the linked Ouroboros recorded it in the asking work's "
                 f"mailbox as {msg_id}. Nothing was sent, read or checked again; delivered is not read."),
    })


def _peer_answer_post(ctx: ToolContext, entry: Any, gateway: Any, rid: str, iid: str, wire: list,
                      timeout_sec: float) -> Dict[str, Any]:
    """Pin answer bytes and POST through the same launch gate as a work letter (`owner_pause.run_operation`).

    A Pause or Stop before submission returns typed `answer_held`: nothing was pinned or sent. A receiver
    refusal, a disconnected channel before transmission and an unknown wire outcome keep their distinct types.
    A validated answer receipt can wake delivery of other consented messages and replies to this link.
    """
    from ouroboros import delegate_custody as custody, owner_pause, peer_channel_queue
    from ouroboros.delegate_message_store import claim_peer_answer_pin
    from ouroboros.gateways.peer import _unavailable
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted

    def post() -> Dict[str, Any]:
        return gateway.answer_interaction(rid, iid, wire, timeout_sec=timeout_sec,
                                          before_send=lambda lid, raw: claim_peer_answer_pin(ctx, entry, iid, lid, raw))
    try:
        body = owner_pause.run_operation(ctx, post)
    except (owner_pause.OwnerPauseRefused, PhysicalDispatchInterrupted) as exc:
        code = getattr(exc, "code", "") or str(exc) or "owner_paused"
        raise _unavailable("answer_held", f"this task's own Pause or Stop holds the answer ({code}); nothing was "
                                          "sent; the same answer goes once this task runs again") from exc
    if isinstance(body, dict) and body.get("accepted") is True:
        peer_channel_queue.note_verified_exchange(custody.custody_root(ctx), str((entry.engine_ref or {}).get("link_id") or ""))
    return body


def _validate_answer_address_live(ctx: ToolContext, entry: Any, gateway: Any, address: dict,
                                  iid: str, wire: list, left_fn: Any) -> Tuple[Optional[str], Optional[ToolResult]]:
    """Verify reply_to against current pending questions; a pinned peer answer may recover only when the exact
    single-question address matches and no live row for this interaction disagrees."""
    from ouroboros.delegate_progress import _strict_poll, poll_bound
    from ouroboros.execution_domain import is_peer_ref
    from ouroboros.gateways.claudexor import ClaudexorUnavailable, pending_interactions

    rid = entry.run_id
    peer = is_peer_ref(entry.engine_ref)
    if peer and not _peer_address_exact(address, entry, iid):
        return None, _fail(
            "delegate_answer", "reply_to_mismatch",
            "peer reply_to must match starter_task_id, run_id, interaction_id and carry exactly one question_id",
            run_id=rid,
        )
    try:
        detail = _strict_poll(gateway, rid, poll_bound(left_fn(), strict=True))
        rows = pending_interactions(detail, strict=True)
        live_matching = [row for row in rows if row.get("interaction_id") == iid]
        if live_matching:
            # A live row exists for this interaction: require exact live address match; never bypass a live mismatch.
            require_pending_address(address, rows)
            return live_matching[0]["delivery"], None
        if not peer:
            require_pending_address(address, rows)
            return None, None
        from ouroboros.delegate_message_store import peer_answer_pin_matches, read_peer_answer_pin
        from ouroboros.gateways.peer import peer_answer_letter

        pin = read_peer_answer_pin(ctx, entry, iid)
        if pin is None:
            require_pending_address(address, rows)
        lid, _body, raw = peer_answer_letter(rid, iid, wire)
        if peer_answer_pin_matches(pin, entry, iid, lid, raw):
            return "blocking", None
        return None, _fail(
            "delegate_answer", "peer_answer_conflict",
            "another answer was already pinned for this peer question; replacing it with different bytes "
            "is forbidden — retry the exact same answer or re-read with delegate_wait; nothing was sent",
            run_id=rid, host_code=AGENT_FAULT_CODE,
        )
    except (ValueError, ClaudexorUnavailable) as exc:
        if peer and getattr(exc, "channel_connect_failed", False):
            raise  # let delegate_answer return the same pre-send refusal as without reply_to
        if getattr(exc, "code", "") in {"answer_row_mismatch", "empty_answer", "invalid_letter"}:
            return None, delegate_result({
                "status": "rejected", "ok": False, "host_code": AGENT_FAULT_CODE,
                "run_id": rid, "interaction_id": iid, "accepted": False, "detail": str(exc),
                "note": _ANSWER_NOTES["rejected"],
            })
        return None, _fail("delegate_answer", "reply_to_unresolved", str(exc), run_id=rid)


def _observed_delivery(gateway: Any, run_id: str, interaction_id: str, seconds_left: float) -> Optional[str]:
    """The pending row's ``delivery`` by one bounded read before a source answer is sent:
    the fact its receipt rests on. ``None`` when unread or absent: unknown, never blocking."""
    if seconds_left <= 0:
        return None
    try:
        from ouroboros.delegate_progress import poll_bound
        from ouroboros.gateways.claudexor import pending_interactions as cx_pending

        detail = gateway.get_run(run_id, timeout_sec=poll_bound(seconds_left))
        return next((row["delivery"] for row in cx_pending(detail) if row["interaction_id"] == interaction_id), None)
    except Exception:
        log.debug("delivery of %s/%s unread before its source answer", run_id, interaction_id, exc_info=True)
        return None


# The 4xx codes that are PAYLOAD-SEMANTIC — a verdict about these answer bytes
# (fix the rows), mapped to the `rejected` shape (F3, narrowed by R2-1): 400/422
# validation, 409 conflict, 413 too large. Everything else — 401/403 (auth),
# 408 (the server gave up waiting), 429 (rate), any other 4xx — says nothing
# about the rows and flows to `delivery_unknown`, whose bounded re-read names
# the correct move (still pending ⇒ retry the SAME answers).
_REJECTED_STATUS_CODES = frozenset({400, 409, 413, 422})

# The internal wall-clock budget for ONE delegate_answer call, strictly below
# its ToolEntry timeout (120s, pinned by test): handshake, any row read, the answer
# POST and the ambiguity re-read are budgeted against what remains, and exhaustion
# returns the typed ``delivery_unknown`` instead of letting the executor
# thread-kill the call mid-wire (F8/sol #5). The handshake gets at most a short
# slice so the POST always has room inside the budget.
_ANSWER_DEADLINE_SEC = 100.0
_ANSWER_HANDSHAKE_MAX_SEC = 30.0


def _delegate_answer(
    ctx: ToolContext, run_id: str, interaction_id: str = "", answers: Any = None,
    source_response: Optional[Dict[str, Any]] = None,
    reply_to: Optional[Dict[str, Any]] = None,
) -> ToolResult:
    """Answer a delegated run's pending interactive question (B4, owner 7=A).

    Custody-gated like cancel: the bearer token reaches every run, so only the
    task that started a run may speak for its user. The outcome is TYPED end to
    end — the engine's own delivered/not_found/already_resolved/rejected ride
    through verbatim; a PAYLOAD-SEMANTIC 4xx (``_REJECTED_STATUS_CODES``) maps
    to the ``rejected`` shape (F3, narrowed by R2-1: only a verdict about these
    bytes says fix the rows); a spent subscription window keeps its own typed
    outcome carrying ``reset_at`` (a schedulable condition, never flattened);
    every other 4xx and status 0 / 5xx / transport death becomes
    ``delivery_unknown``, which carries a bounded re-read of the detail, never a
    silent retry (a re-post of a DIFFERENT answer after an ambiguous delivery is
    two conflicting intents in flight). The whole call runs under an internal
    monotonic deadline strictly below its ToolEntry timeout (F8), and no failure
    ever reaches the model as a raw traceback (F7).
    """
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.execution_domain import run_gateway
    from ouroboros.gateways.claudexor import (
        ClaudexorGateway, ClaudexorSubscriptionWindowExhausted,
        ClaudexorUnavailable,
    )

    rid = str(run_id or "").strip()
    if not rid:
        return _fail("delegate_answer", "missing_run_id", "run_id is required")
    iid = str(interaction_id or "").strip()
    not_mine, entry = _owned_run(ctx, "delegate_answer", rid)
    if not_mine or entry is None:
        return not_mine or _fail("delegate_answer", "run_ownership_unknown",
                                 "custody unresolved", run_id=rid)
    if entry.mode == "plan":
        from ouroboros.delegate_plan import answer_plan

        if iid or source_response is not None:
            return _fail("delegate_answer", "plan_answer_conflict", "Plan questions are artifacts; omit interaction_id and source_response.")
        return answer_plan(ctx, entry, answers, reply_to)
    if not iid:
        return _fail("delegate_answer", "missing_interaction_id",
                     "interaction_id is required (from the waiting_on_user payload)")
    verified_source = None
    if source_response is not None:
        from ouroboros.subagent_work_order import validate_work_order_source_response
        from ouroboros.delegate_source_coverage import source_request_for_response

        if (str(entry.work_order_coverage or "") != "partial"
                and not entry.work_order_source_request.get("inherited_sources")):
            return _fail(
                "delegate_answer", "source_response_not_required",
                "This delegated run has no partial work-order source request; do not "
                "send source_response metadata for it.", run_id=rid,
            )
        verified_source, source_error = validate_work_order_source_response(
            ctx, source_request_for_response(entry, source_response), source_response,
        )
        if source_error or verified_source is None:
            return _fail(
                "delegate_answer", "source_response_invalid",
                "The source response was NOT delivered: "
                f"{source_error or 'verification_failed'}. Read the canonical source "
                "and retry the same interaction with an exact selector, digest and "
                "character range.", run_id=rid,
            )
    wire, arg_error = _normalized_answers(answers, source_response)
    if arg_error or wire is None:
        return arg_error
    from ouroboros.execution_domain import is_peer_ref
    from ouroboros.peer_letters import answer_refusal

    peer_run = is_peer_ref(entry.engine_ref)
    try:
        address = validate_answer_address(reply_to, entry.task_id, rid, iid, wire)
        if address is not None and peer_run and not _peer_address_exact(address, entry, iid):
            raise ValueError("peer reply_to must carry exactly one question_id matching interaction_id")
    except ValueError as exc:
        return _fail("delegate_answer", "reply_to_mismatch", str(exc), run_id=rid)
    if peer_run and (earlier := _peer_answer_receipt(ctx, entry, rid, iid, wire)) is not None:
        return earlier  # this exact answer's confirmed receipt, or another answer's pin: before any new decision
    deadline = time.monotonic() + _ANSWER_DEADLINE_SEC
    delivery: Optional[str] = None  # the answered row's own kind, when this call read it

    def _left() -> float:
        return deadline - time.monotonic()

    # A letter's answer: its exact words, read once within this call's time and before its bytes are pinned or sent.
    # A refusal here is this side's alone: the receiver was not read, so it says nothing of the question there.
    if refused := answer_refusal(ctx, entry, iid, wire):
        return _fail("delegate_answer", "answer_words_refused", refused, run_id=rid)
    try:  # the engine the run was started on (``execution_domain``), never the current default
        gateway = run_gateway(entry, ClaudexorGateway, timeout_sec=poll_bound(min(_left(), _ANSWER_HANDSHAKE_MAX_SEC)))
        gateway.handshake(timeout_sec=poll_bound(min(_left(), _ANSWER_HANDSHAKE_MAX_SEC)))
    except ClaudexorUnavailable as exc:
        return _fail("delegate_answer", exc.code, str(exc), run_id=rid)
    try:
        try:
            # This read spends the call's budget (a spent one reads nothing), so it
            # precedes the check that guards the POST.
            if address is None and verified_source is not None:
                delivery = _observed_delivery(gateway, rid, iid, _left())
            if _left() <= 0:
                # Budget spent before the POST: typed, and NO further wire calls
                # (the zero budget also suppresses the re-read inside).
                return _answer_delivery_unknown(
                    gateway, rid, iid,
                    TimeoutError(f"local time budget ({_ANSWER_DEADLINE_SEC:.0f}s) "
                                 "exhausted before the answer POST was sent"),
                    seconds_left=0.0, is_peer=peer_run)
            if address is not None:
                delivery, addr_error = _validate_answer_address_live(ctx, entry, gateway, address, iid, wire, _left)
                if addr_error is not None:
                    return addr_error
                if _left() <= 0:
                    return _fail("delegate_answer", "reply_to_unresolved",
                                 "Question validation exhausted the deadline; no answer was sent.", run_id=rid)
            if peer_run:  # its bytes pinned, then one physical POST through this task's launch gate
                body = _peer_answer_post(ctx, entry, gateway, rid, iid, wire, poll_bound(_left(), strict=True))
            else:
                body = gateway.answer_interaction(rid, iid, wire, timeout_sec=poll_bound(_left(), strict=True))
        except ClaudexorUnavailable as exc:
            status_code = int(getattr(exc, "status_code", 0) or 0)
            if isinstance(exc, ClaudexorSubscriptionWindowExhausted):
                # R2-1: a spent subscription window is a SCHEDULABLE condition,
                # not a verdict about these bytes — the typed outcome keeps the
                # class distinct and carries the reset time the caller is meant
                # to plan against (review_execution treats the same class as
                # schedulable). The answer definitely did NOT land: the typed
                # refusal happened before delivery, so the question is still
                # pending and the SAME answers stay valid.
                return delegate_result({
                    "status": "subscription_window_exhausted",
                    "ok": False, "host_code": SUBSTRATE_REFUSAL_CODE,
                    "run_id": rid, "interaction_id": iid,
                    "accepted": False,
                    "reset_at": str(getattr(exc, "reset_at", "") or "") or None,
                    "detail": str(exc),
                    "note": (
                        "The engine's subscription window is spent and heals on "
                        "a timer, not on payment; the answer was NOT delivered "
                        "and the question is still pending. Retry the SAME "
                        "answers after reset_at, or keep waiting with "
                        "delegate_wait meanwhile."),
                })
            if status_code == 501:
                return _fail(
                    "delegate_answer", "interaction_answers_unsupported",
                    "This engine build has no interaction-answer service. A "
                    "question carrying a timeout_at benign-declines at the engine "
                    "timeout (the run continues on stated assumptions); one with "
                    "timeout_at=null stays parked until the run is cancelled. An async "
                    "question (delivery=async) holds nothing: the run keeps working and "
                    "the question closes unanswered at its timeout_at, sending nothing.",
                    run_id=rid)
            if status_code == 404:
                # A bodyless 404 is the daemon's own "no such run" — a definite
                # absence, not an ambiguous transport.
                return delegate_result({
                    "status": "not_found", "ok": False, "host_code": SUBSTRATE_REFUSAL_CODE,
                    "run_id": rid, "interaction_id": iid,
                    "accepted": False, "detail": str(exc),
                    "note": _ANSWER_NOTES["not_found"],
                })
            refusal_code = str(getattr(exc, "refusal_code", "") or "")
            if refusal_code == "no_budget":  # a linked Ouroboros (gateways/peer.py)
                return delegate_result({
                    "status": "no_budget", "ok": False, "host_code": SUBSTRATE_REFUSAL_CODE,
                    "run_id": rid, "interaction_id": iid, "accepted": False, "detail": str(exc),
                    "note": "The receiving Ouroboros refused the answer: that letter's cost ceiling is spent there. "
                            "Nothing was delivered and the rows are not at fault; its human may resume the work."})
            from ouroboros.gateways.peer import NOTHING_SENT as _PEER_NOTHING_SENT
            if peer_run and (exc.code in _PEER_NOTHING_SENT or getattr(exc, "channel_connect_failed", False)):
                hc = AGENT_FAULT_CODE if exc.code == "peer_answer_conflict" else SUBSTRATE_REFUSAL_CODE
                return _fail("delegate_answer", exc.code, str(exc), run_id=rid, host_code=hc)
            if peer_run and refusal_code in _PEER_REMOTE_REFUSALS and status_code in (401, 403):
                return _fail("delegate_answer", refusal_code, str(exc), run_id=rid,
                             refusal_code=refusal_code, host_code=SUBSTRATE_REFUSAL_CODE)
            if status_code in _REJECTED_STATUS_CODES:
                # F3/R2-1: payload-semantic 4xx -> rejected; auth/rate/timeout 4xx -> delivery_unknown.
                return delegate_result({
                    "status": "rejected", "ok": False, "host_code": AGENT_FAULT_CODE,
                    "run_id": rid, "interaction_id": iid,
                    "accepted": False, "detail": str(exc),
                    "note": _ANSWER_NOTES["rejected"] + (
                        f" This was a definite engine refusal (HTTP {status_code}): "
                        "fix the rows; do not re-post the same bytes."),
                })
            pin = None
            if peer_run:
                from ouroboros.delegate_message_store import read_peer_answer_pin
                pin = read_peer_answer_pin(ctx, entry, iid)
            return _answer_delivery_unknown(gateway, rid, iid, exc,
                                            seconds_left=_left(), is_peer=peer_run, pin=pin)
        status = str(body.get("status") or "")
        source_receipt = None
        # ``delivered`` proves the answer reached a session that was HELD on it. For a question
        # that held nothing it is the engine's handoff to the agent's next user message, never
        # its consumption, so it confirms no source; an unread kind confirms nothing either.
        source_delivery_proven = status == "delivered" and delivery == "blocking"
        if status == "already_resolved" and verified_source is not None:
            from ouroboros.delegate_source_coverage import source_delivery_confirmed

            source_delivery_proven = source_delivery_confirmed(
                entry, iid, verified_source,
            )
        if source_delivery_proven and verified_source is not None:
            from ouroboros import delegate_custody as custody

            if status == "delivered":
                from ouroboros.delegate_source_coverage import record_source_delivery_confirmed

                record_source_delivery_confirmed(
                    custody.custody_root(ctx), entry,
                    interaction_id=iid, verified_source=verified_source,
                )
            source_landed = custody.record_source_range_verified(
                custody.custody_root(ctx), entry,
                start_char=verified_source["start_char"],
                end_char=verified_source["end_char"],
                complete_sha256=verified_source["complete_sha256"],
                source=verified_source["source"],
                text_sha256=verified_source["text_sha256"],
                text_chars=verified_source["text_chars"],
            )
            source_receipt = (
                custody.work_order_source_verification(entry)
                if source_landed else {
                    "status": "cannot_verify",
                    "reason": "source_receipt_unwritten",
                    "can_authorize": False,
                }
            )
        elif verified_source is not None:
            source_receipt = {
                "status": "cannot_verify",
                "reason": "source_delivery_unconfirmed",
                "can_authorize": False,
                **({"interaction_delivery": delivery or "unknown"} if status == "delivered" else {}),
            }
        if status in ("delivered", "already_resolved"):
            # F6 (gemini #2): the reported-question memo is stale the moment the
            # engine resolves an interaction — pop it so the NEXT wait re-reports
            # promptly (a re-ask, or the remaining questions of the same set,
            # are news again) instead of holding a full window over them.
            _REPORTED_INTERACTIONS.pop(rid, None)
        if peer_run and status == "delivered" and body.get("msg_id"):  # confirmed: also the letter's card
            from ouroboros.delegate_message_store import confirm_peer_answer_pin
            from ouroboros.place_projection import observe_letter_answer
            confirm_peer_answer_pin(ctx, entry, iid, str(body.get("letter_id") or ""), str(body["msg_id"]))
            observe_letter_answer(ctx, entry, iid, wire)
        _emit(ctx, "delegate_interaction_answered", {
            "run_id": rid, "interaction_id": iid, "status": status,
            "questions_answered": len(wire),
        })
        # The row this call read picks the sentence; unread or unknown keeps the plain receipt.
        kind_note = _ANSWER_NOTES.get(f"delivered_{delivery}") if status == "delivered" else None
        result = {
            "status": status,
            "run_id": rid,
            "interaction_id": iid,
            "accepted": bool(body.get("accepted")),
            "detail": str(body.get("message") or ""),
            "note": kind_note or _ANSWER_NOTES.get(status, ""),
        }
        if peer_run and status == "delivered" and body.get("msg_id"):
            result.update(confirmed=True, delivery_state="confirmed",
                          receipt={"letter_id": str(body.get("letter_id") or ""), "msg_id": str(body["msg_id"])})
        if status in ("rejected", "not_found"):
            # A definite typed refusal is recorded, never an OK observation: rejected
            # rows are the agent's fault; an absent interaction or run is a substrate
            # refusal, the class the untyped 404 above already records.
            result.update({"ok": False, "host_code": (
                AGENT_FAULT_CODE if status == "rejected" else SUBSTRATE_REFUSAL_CODE)})
        if source_receipt is not None:
            result["work_order_verification"] = source_receipt
        return delegate_result(result)
    except Exception as exc:  # noqa: BLE001 — F7: never a raw traceback to the model
        # F7 (gemini #3): an unexpected failure around the gateway call or the
        # body handling is an AMBIGUOUS delivery, typed — the POST may or may
        # not have landed, and a traceback teaches the model nothing except to
        # retry blindly.
        log.warning("delegate_answer failed untyped for %s/%s", rid, iid, exc_info=True)
        return _answer_delivery_unknown(gateway, rid, iid, exc, seconds_left=_left(), is_peer=peer_run)
    finally:
        gateway.close()


# -- delegate_message: a live message into the run's running turn ----------------
#
# What each typed live-message outcome MEANS for the nanny, relayed verbatim like
# ``_ANSWER_NOTES``. Custody of ``message_id`` (the wire Idempotency-Key, minted
# here, returned in EVERY result): the engine REPLAYS a succeeded command's stored
# receipt under the same key, so every FINAL verdict (delivered / accepted /
# rejected / not_active / unsupported) is that invocation's answer forever — the
# SAME message_id is re-sent ONLY after ``delivery_unknown``; a new message after
# any final verdict needs a NEW id (omit message_id). Never a content-stable key.
_MESSAGE_NOTES = {
    "delivered": "The harness CONSUMED this message inside the live turn (a correlated "
                 "native echo); obedience is unproved. Keep watching with delegate_wait "
                 "(timeline rows carrying this messageId — message.* receipts and the harness "
                 "status row — carry messageId and outcome). This "
                 "message_id is spent: a further message needs a NEW one (omit message_id).",
    "accepted": "The harness's acceptance boundary was observed; CONSUMPTION is unproved "
                "until a timeline row with this message_id reads outcome=delivered (Codex "
                "answers accepted first; the consumption echo lands as a later status row). Keep watching with "
                "delegate_wait. This message_id is spent: a further message needs a NEW one.",
    "rejected": "An explicit refusal of THIS submission (see reason/detail): the vendor "
                "refused the steer on a still-active turn, the call itself was in error, "
                "or the daemon could not persist admission. The message did NOT land. A "
                "retry needs a NEW message_id — a replay of this one returns this verdict.",
    "not_active": "No eligible live target existed before dispatch (no live attempt, a "
                  "terminal or settled run, a turn gap, an attempt mismatch, or a PENDING "
                  "question — answer that with delegate_answer). Nothing was written to the "
                  "harness. A later message needs a NEW message_id.",
    "unsupported": "This route/run has no live-input channel (engine without the operation, "
                   "harness liveInput none, or a thread-bound run). Nothing was written. "
                   "Wait for terminal settlement, or cancel a misdirected run and verify settlement. "
                   "Then preserve useful work with delegate_start(subagent_id=..., continue_from=<run_id>, "
                   "prompt=<corrections>), following its actor-selection and authority rules. "
                   "The engine reuses the session where possible, otherwise retained evidence; "
                   "some work may need repeating.",
    "delivery_unknown": "The message MAY have landed (transport loss, timeout, malformed "
                        "reply, receipt-save failure). Do NOT send a different message. "
                        "Re-check the timeline with delegate_wait (rows carrying this messageId "
                        "carry its outcome); to retry, call delegate_message again "
                        "with the SAME message_id and the SAME text — the engine replays "
                        "the stored receipt instead of delivering twice.",
    "not_found": "The daemon answered 404 for this run after advertising the operation "
                 "and the route's live-input capability: the run is unknown to it. "
                 "Custody is untouched; re-read the run with delegate_wait first.",
}

# A reason that overrides the outcome note: a FAILED capability read is not a
# missing channel, so the note must not prescribe cancel + restart.
_MESSAGE_REASON_NOTES = {
    "capability_read_failed": "The route's live-input capability could not be READ (daemon "
                              "or catalog error), so nothing was sent and the channel is "
                              "unknown, not absent. Keep the run; re-check with delegate_wait "
                              "and send again later with a NEW message_id.",
}

# The 4xx problem bodies that are a PAYLOAD verdict about these message bytes
# (malformed, secret-bearing, too long): ``rejected`` as the agent fault it is.
# 409 is deliberately absent — on this route it is the idempotency store
# speaking (``idempotency_conflict`` = the same message_id with different text,
# a rejection; ``delivery_in_progress`` / ``delivery_interrupted`` = a delivery
# whose fate is unknown), read from the typed ``code`` FIRST.
_MESSAGE_PAYLOAD_VERDICT_CODES = frozenset({400, 413, 422})
# The internal wall-clock budget for ONE delegate_message call, strictly below
# its ToolEntry timeout (120s): handshake, the two capability reads and the
# POST plus any question read are budgeted against what remains (the steer is bounded at
# 30s inside the engine), and exhaustion returns a typed outcome instead of an
# executor thread-kill mid-wire.
_MESSAGE_DEADLINE_SEC = 100.0


def _live_input_unsupported(gateway: Any, route_id: str,
                            left: Callable[[], float]) -> Tuple[str, str, str]:
    """``(reason, detail, live_input)`` — reason empty when the route CAN take a
    live message. Discovery is structural (A18): the engine's own route catalog
    must list the operation AND the route's catalog row must declare a
    ``liveInput`` other than ``none``; a read that fails is ``unsupported`` too
    (no POST on a guess), never a refusal that spends a model round."""
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.gateways.claudexor import RUN_MESSAGE_OPERATION, run_message_supported

    try:
        if left() <= 0:
            return ("deadline_exhausted", "budget spent before the operations read", "unknown")
        if not run_message_supported(gateway.operations(timeout_sec=poll_bound(left()))):
            return ("engine_lacks_operation",
                    f"the engine's /v2/operations catalog does not list "
                    f"{' '.join(RUN_MESSAGE_OPERATION)}", "")
        if left() <= 0:
            return ("deadline_exhausted", "budget spent before the capability read", "unknown")
        catalog = gateway.agent_capabilities(timeout_sec=poll_bound(left()))
        row = next((item for item in (catalog.get("harnesses") or [])
                    if isinstance(item, dict) and str(item.get("id") or "") == route_id), None)
    except Exception as exc:  # noqa: BLE001 — a failed read is "unknown", answered typed
        return ("capability_read_failed", f"{type(exc).__name__}: {exc}", "unknown")
    if row is None:
        return ("route_not_in_capability_catalog",
                f"route {route_id!r} has no row in /v2/agent-capabilities", "")
    live_input = str(row.get("liveInput") or "none")
    if live_input == "none":
        return ("route_live_input_none",
                f"route {route_id!r} declares liveInput={live_input!r}", live_input)
    return ("", "", live_input)


def _message_problem_outcome(exc: Exception) -> Tuple[str, str, Optional[str]]:
    """``(outcome, reason, host_code)`` for an untyped refusal of the message POST.

    The typed ``code`` is read FIRST (A16): a 409 ``idempotency_conflict`` is a
    definite rejection of this submission (same message_id, different text); the
    other 409s, every 5xx, status 0 (transport death) and every non-verdict 4xx
    (auth, rate, timeout) say nothing about delivery and are ``delivery_unknown``;
    ANY 404 — every daemon 404 has a body — is the host's own ``not_found``
    (custody untouched: ``daemon_says_absent`` is never consulted here).
    """
    status = int(getattr(exc, "status_code", 0) or 0)
    code = str(getattr(exc, "code", "") or "") or f"http_{status}"
    if status == 409 and code == "idempotency_conflict":
        return "rejected", code, refusal_host_code(code)
    if status == 409:
        return "delivery_unknown", code, None
    if status == 404:
        return "not_found", code, SUBSTRATE_REFUSAL_CODE
    if status in _MESSAGE_PAYLOAD_VERDICT_CODES:
        return "rejected", code, AGENT_FAULT_CODE
    return "delivery_unknown", code, None


def _message_pending_observation(gateway: Any, run_id: str,
                                 remaining: Callable[[], float]) -> Dict[str, Any]:
    """One current detail read, separate from the possibly replayed refusal."""
    from ouroboros.delegate_progress import _strict_poll, poll_bound
    from ouroboros.gateways.claudexor import pending_interactions

    observation: Dict[str, Any] = {"status": "not_read", "reason": "deadline_exhausted"}
    result: Dict[str, Any] = {"interaction_observation": observation}
    seconds_left = remaining()
    if seconds_left > 0:
        try:
            detail = _strict_poll(gateway, run_id, poll_bound(seconds_left, strict=True))
            # Missing/malformed rows are unknown, never an observed empty set.
            pending = pending_interactions(detail, strict=True)
            result["pending_interactions"] = pending
            observation.update(status="observed" if pending else "empty", reason=None)
        except Exception as exc:  # an observation failure cannot replace the refusal
            observation.update(status="unavailable", reason="detail_read_failed",
                               detail=truncate_within_limit(
                                   f"{getattr(exc, 'code', type(exc).__name__)}: {exc}", 600))
    observation["note"] = (
        "Current run-detail observation after the message refusal, which may be a stored "
        "receipt; this does not prove these questions blocked that POST. Questions may "
        "resolve before an answer arrives; use delegate_answer "
        "with these IDs and answer from task context, or escalate beyond your authority."
        if observation["status"] == "observed" else
        "The current detail returned no answerable pending questions; the original refusal is "
        "unchanged. The question may have resolved since dispatch; this does not prove "
        "an answer was delivered. Re-check with delegate_wait."
        if observation["status"] == "empty" else
        "Pending questions are unknown: the detail read failed or the call budget was "
        "spent. The original refusal is unchanged; re-check with delegate_wait."
    )
    return result


def _bounded_message_envelope(payload: Dict[str, Any], budget: int) -> Dict[str, Any]:
    """Keep the typed refusal while shedding oversized receipt fields WHOLE.

    The full receipt is already in interactions_delivery's addressed source (or
    explicitly unavailable). IDs are never shortened into plausible new IDs.
    This measures the final JSON, including delivery and omission metadata.
    """
    fields = ("detail", "run_id", "message_id", "attempt_id", "harness_id",
              "live_input", "native_turn_id", "frame")
    while len(json.dumps(payload, ensure_ascii=False, indent=2)) > budget:
        present = [key for key in fields if key in payload]
        if not present:
            raise ValueError("message refusal envelope exceeds its fixed budget")
        key = max(present, key=lambda name: len(json.dumps(payload[name], ensure_ascii=False)))
        payload.pop(key)
        payload.setdefault("fields_omitted", []).append(key)
        payload["fields_omitted_count"] = len(payload["fields_omitted"])
        payload["fields_omitted_note"] = (
            "These receipt fields were omitted whole to fit; exact values are in "
            "interactions_delivery.artifact. Do not infer or reconstruct IDs."
            if payload.get("interactions_delivery", {}).get("artifact") else
            "These receipt fields were omitted whole to fit and the full source could "
            "not be staged. Their values are unavailable here; do not infer IDs."
        )
    return payload


def _message_result(ctx: ToolContext, facts: Dict[str, Any], *, outcome: str,
                    reason: str = "", http_status: int = 0, detail: str = "",
                    host_code: Optional[str] = None,
                    questions: Optional[Dict[str, Any]] = None, **engine: Any) -> ToolResult:
    """Record the receipt (``delegate_message_outcome``, digest and size, never
    the text) and render the typed result. ``host_code`` marks a refusal;
    ``delivery_unknown`` and the two positive outcomes are OK observations."""
    if "frame" in facts:
        from ouroboros.delegate_message_store import record_outcome

        try:
            record_outcome(ctx, facts["run_id"], facts["message_id"], outcome, reason)
        except Exception:
            log.warning("Could not retain message outcome; prepared frame remains", exc_info=True)
    _emit(ctx, "delegate_message_outcome", {
        **facts, "outcome": outcome, "reason": reason, "http_status": int(http_status),
        "attempt_id": str(engine.get("attempt_id") or ""),
        "harness_id": str(engine.get("harness_id") or ""),
    })
    payload: Dict[str, Any] = {
        "status": outcome, "run_id": facts["run_id"], "message_id": facts["message_id"],
        **({"frame": facts["frame"]} if "frame" in facts else {}),
        "accepted": outcome in ("delivered", "accepted"), "reason": reason or None,
        "attempt_id": str(engine.get("attempt_id") or "") or None,
        "harness_id": str(engine.get("harness_id") or "") or None,
        "live_input": str(engine.get("live_input") or "") or None,
        "native_turn_id": str(engine.get("native_turn_id") or "") or None,
        "detail": detail,
        "note": _MESSAGE_REASON_NOTES.get(reason) or _MESSAGE_NOTES.get(outcome, ""),
    }
    if host_code:
        payload.update({"ok": False, "host_code": host_code})
    if questions is not None:
        payload.update(questions)
        try:
            # Even an unknown/empty question read can carry an oversized refusal.
            renderable = dict(payload)
            payload = _interactions_payload(ctx, renderable, "delegate_message")
            if "pending_interactions" not in questions:
                payload.pop("pending_interactions", None)
        except Exception as exc:
            # Keep the typed message receipt even if observation rendering fails.
            payload.pop("pending_interactions", None)
            payload["interaction_observation"] = {
                "status": "unavailable", "reason": "detail_render_failed",
                "detail": truncate_within_limit(f"{type(exc).__name__}: {exc}", 600),
                "note": "Questions could not be rendered; re-check with delegate_wait.",
            }
            payload["interactions_delivery"] = {
                "complete": False, "artifact": None, "read_next": None,
                "note": "The complete observation could not be rendered or staged.",
            }
            payload = _bounded_message_envelope(
                payload, tool_result_limit("delegate_message") - _PAYLOAD_ENVELOPE_HEADROOM)
    return delegate_result(payload)


def _delegate_message(ctx: ToolContext, run_id: str, text: Any,
                      message_id: str = "", reply_to: Optional[Dict[str, Any]] = None) -> ToolResult:
    """Place one live message into a delegated run's running turn.

    Same-tree tasks and ancestors may send context; lifecycle control remains
    with the starter. The persisted host frame identifies the actual sender.
    The outcome is TYPED end to end and mirrors the engine's
    ``LiveMessageOutcome`` 1:1 (``delivered`` / ``accepted`` / ``rejected`` /
    ``not_active`` / ``unsupported`` / ``delivery_unknown``) plus the host's own
    ``not_found``; the engine's ``reason`` rides verbatim. Two host short-circuits
    never POST a FRESH message: a settled run (``not_active``) and a route with
    no live-input channel (``unsupported``, discovered structurally from the
    operation catalog and the route row's ``liveInput`` — no harness-name
    branch). The host mints ``message_id`` (= the wire Idempotency-Key) and
    returns it; a call carrying a previously returned id SKIPS both
    short-circuits and POSTs so the engine replays the stored receipt (A27) —
    the recovery for ``delivery_unknown``, and ONLY for it. No retry loop, no
    stall detector: the whole call runs under one internal deadline strictly
    below its ToolEntry timeout, and no failure reaches the model as a
    traceback.
    """
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.execution_domain import run_gateway
    from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable

    rid = str(run_id or "").strip()
    if not rid:
        return _fail("delegate_message", "missing_run_id", "run_id is required")
    body_text = text if isinstance(text, str) else ""
    if not body_text.strip():
        return _fail("delegate_message", "message_text_required",
                     "text is required: the message to place into the run's live "
                     "session, a non-empty string (nothing is coerced).", run_id=rid)
    not_mine, entry, relation = message_run(ctx, "delegate_message", rid)
    if not_mine or entry is None:
        return not_mine or _fail("delegate_message", "run_ownership_unknown",
                                 "custody unresolved", run_id=rid)
    mid = str(message_id or "").strip()
    replay = bool(mid)
    from ouroboros.delegate_message_store import prepare
    from ouroboros.delegate_reply import normalize_reply_to

    try:
        address = normalize_reply_to(reply_to)
        record = prepare(ctx, entry, relation, body_text, mid, address)
    except ValueError as exc:
        return _fail("delegate_message", "message_frame_conflict", str(exc), run_id=rid, message_id=mid)
    except Exception as exc:
        return _fail("delegate_message", "message_frame_unwritten", str(exc), run_id=rid, message_id=mid)
    mid = record["frame"]["message_id"]
    facts = {"run_id": rid, "message_id": mid, "text_chars": len(body_text),
             "text_sha256": hashlib.sha256(body_text.encode("utf-8", "replace")).hexdigest(),
             "frame": record["frame"]}
    if not replay and entry.settled:
        return _message_result(
            ctx, facts, outcome="not_active", reason="run_settled",
            host_code=SUBSTRATE_REFUSAL_CODE,
            detail="custody records this run as settled; there is no live turn to steer")
    deadline = time.monotonic() + _MESSAGE_DEADLINE_SEC

    def _left() -> float:
        return deadline - time.monotonic()

    gateway = None
    try:  # the engine the run was started on (``execution_domain``); an unreachable one is a typed failure
        gateway = run_gateway(entry, ClaudexorGateway, timeout_sec=poll_bound(min(_left(), _ANSWER_HANDSHAKE_MAX_SEC)))
        gateway.handshake(timeout_sec=poll_bound(min(_left(), _ANSWER_HANDSHAKE_MAX_SEC)))
    except ClaudexorUnavailable as exc:
        if gateway is not None:
            gateway.close()
        return _fail("delegate_message", exc.code, str(exc), run_id=rid, message_id=mid)
    try:
        live_input = ""
        if not replay:
            reason, detail, live_input = _live_input_unsupported(gateway, str(entry.route_id or ""), _left)
            if reason and reason != "deadline_exhausted":
                return _message_result(ctx, facts, outcome="unsupported", reason=reason,
                                       host_code=SUBSTRATE_REFUSAL_CODE, detail=detail, live_input=live_input)
        verdict, body = _post_live_message(gateway, rid, record, _left, live_input)
        questions = None
        if body is not None and verdict["outcome"] == "not_active" and verdict["reason"] == "interaction_pending":
            try:
                questions = _message_pending_observation(gateway, rid, _left)
                if "pending_interactions" in questions:
                    questions["pending_interactions"] = addressed_questions(
                        entry.task_id, rid, questions["pending_interactions"])
            except Exception as exc:
                # Enrichment is after the known POST verdict, outside its catch-all.
                questions = {"interaction_observation": {
                    "status": "unavailable", "reason": "detail_read_failed",
                    "detail": truncate_within_limit(f"{type(exc).__name__}: {exc}", 600),
                    "note": "Current questions are unknown; re-check with delegate_wait.",
                }}
        return _message_result(ctx, facts, questions=questions, **verdict)
    finally:
        gateway.close()


def _post_live_message(gateway: Any, rid: str, record: Dict[str, Any], left: Callable[[], float],
                       live_input: str = "") -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """``(verdict, body)`` of ONE live message POST, the keyword facts ``_message_result`` records and renders,
    shared by a caller's ``delegate_message`` and the placement of my human's rows (``_place_into_run``): a budget
    spent before the POST sends nothing (the key stays unused, so the same-id retry is right), a typed refusal
    is classified (``_message_problem_outcome``), the engine's verdict rides 1:1, and an untyped failure is
    ``delivery_unknown`` (F7: never a raw traceback). ``body`` is the engine's answer when it gave one."""
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.gateways.claudexor import ClaudexorUnavailable

    mid = record["frame"]["message_id"]
    try:
        if left() <= 0:
            return dict(outcome="delivery_unknown", reason="deadline_exhausted", live_input=live_input,
                        detail=(f"local time budget ({_MESSAGE_DEADLINE_SEC:.0f}s) spent before "
                                "the message POST was sent; nothing was sent")), None
        try:
            body = gateway.send_run_message(rid, record["wire_text"], idempotency_key=mid,
                                            timeout_sec=poll_bound(left()))
        except ClaudexorUnavailable as exc:
            outcome, reason, host_code = _message_problem_outcome(exc)
            return dict(outcome=outcome, reason=reason, host_code=host_code, detail=str(exc),
                        http_status=int(getattr(exc, "status_code", 0) or 0), live_input=live_input), None
        outcome, reason = str(body.get("outcome") or ""), str(body.get("reason") or "")
        host_code = (refusal_host_code(reason) if outcome == "rejected"
                     else SUBSTRATE_REFUSAL_CODE if outcome in ("not_active", "unsupported") else None)
        return dict(outcome=outcome, reason=reason, http_status=200, host_code=host_code,
                    detail=str(body.get("message") or ""), attempt_id=body.get("attemptId"),
                    harness_id=body.get("harnessId"), live_input=body.get("liveInput") or live_input,
                    native_turn_id=body.get("nativeTurnId")), body
    except Exception as exc:  # noqa: BLE001 — F7: never a raw traceback to the model
        log.warning("live message POST failed untyped for %s/%s", rid, mid, exc_info=True)
        return dict(outcome="delivery_unknown", reason="host_exception",
                    detail=f"{type(exc).__name__}: {exc}"), None


def _start_gave(started: Tuple[set, list], seen: Dict[int, Tuple[set, Dict[str, Any]]], i: int, root: Any,
                row: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
    """``None`` when ``started`` (``_owed``) holds all that row ``i``'s frame would give now: its ``frame_version``
    under the row's own identity (a physical row's digest, else its by-value identity: a later delivery of the same
    source event is another row with its own stamp), of the chat row its quote holds read as a START prints one, once
    per row in a pass, an answered card closed by what its answer's frame gives beyond it (``with_card_facts``: where it
    returns, when, what its asker did). No START gives a row that cannot be read so, nor one whose frame alone
    (``_quote_body``) says what it answers: the preview of a message a START names by address only, an answer whose card
    that START does not print. Their frames are placed: the quote each is made of, its words
    naming the body that START showed whole of the same recorded event in the exact bytes (``started_words``; a rebuilt
    row's event is the one its corpus row copies) beside the frame's own handle, time, carriage, files and reply."""
    from ouroboros.delegated_owner_projection import frame_version, started_words, with_card_facts
    from ouroboros.owner_quiz import answer_card_facts
    from ouroboros.owner_relay import origin_files
    from ouroboros.owner_words import _chat_words, answered_card_source

    (frames, bodies), (identities, address, quote, went) = started, row[:4]
    if (frames or bodies) and i not in seen:
        try:
            held = quote["owner_row"]
            source_root = held.get("_owner_source_root") or root
            words, *target = _chat_words(held, key=address, carrier=f"went to {went}" if went else "", source="owner_mailbox",
                                         root=source_root, attachments=origin_files(held, root))
            closed, (block, asker) = with_card_facts(target, root), answered_card_source(held, source_root)
            adds = closed != target or not answer_card_facts(block, str(asker or ""))  # else the frame alone says it
            target = closed
            named_by = [one for one in identities if isinstance(one, tuple) and one[0] in ("row_sha256", "governing_word")]
            reply = {} if words.get("reply_beside") else held.get("_owner_reply_target") or held.get("reply_to") or {}
            named = adds and (not reply or bool(target) and bool(target[0]["text"] or not (reply.get("text") or reply.get("snippet"))))
            rebuilt = held.get("_owner_corpus_rebuilt") is True  # no recorded chat row: its digest is no event
            seen[i] = ({frame_version(words, *target[:1], identity=one) for one in named_by} if named else set(),
                       {**{key: value for key, value in words.items() if not (rebuilt and key == "row_sha256")},
                        **(held.get("_owner_corpus_copy") or {})})
        except Exception:  # noqa: BLE001
            log.warning("owner words frame for %s not matched to its START; it is placed", address, exc_info=True)
            seen[i] = (set(), {})
    versions, words = seen.get(i, (set(), {}))
    if frames and not frames.isdisjoint(versions):
        return None
    text = started_words(words, bodies) if words else ""  # the session holds them: the frame gives what is new
    return {**quote, "owner_row": {**quote["owner_row"], "text": text}} if text else quote


def _owed(root: Any, run_id: str, frames: list, versions: Dict[int, Tuple[set, Dict[str, Any]]],
          rows: List[Tuple[Any, ...]]) -> List[Tuple[str, Dict[str, Any], str]]:
    """``(address, quote, went)`` per row ``run_id`` is owed a frame of now: what its own START does not attest its host
    blocks gave (``run_start_evidence``, ``_start_gave``; a START that cannot be read, or one from before the fact,
    attests nothing), until a frame of ``frames`` ended it; then only what that frame could not read (``completing``)."""
    from ouroboros.delegate_continuation import run_start_evidence
    from ouroboros.delegate_message_store import PLACEMENT_ENDED, completing

    started = (run_start_evidence(root, run_id) or (set(), set(), []))[1:3]
    last, owed = {str(row["frame"]["owner_words"].get("address") or ""): row for row in frames}, []
    for i, (_identities, address, quote, went, _before, quiet) in enumerate(rows):
        prior = last.get(address)
        ended = prior and (prior.get("outcome") in PLACEMENT_ENDED or prior["frame"]["owner_words"].get("completes"))
        framed = None if quiet else completing(prior, quote, root) if ended else _start_gave(started, versions, i, root, rows[i])
        if framed is not None:
            owed.append((address, framed, went))
    return owed


def _place_into_run(ctx: Any, run: Any, owed: List[Tuple[str, Dict[str, Any], str]], *, host: bool = False,
                    replays: Any = ()) -> List[Tuple[str, Dict[str, Any], str, Dict[str, Any]]]:
    """One session of my human's frames into ``run`` under the message deadline, one handshake: the pending frame
    rows a caller already chose (``replays``: the body's, ``delegate_message_store.replay_frames``), then the owed
    rows ``(address, quote, went)``, each framed as the starter's and chosen with any other placer's frames in one
    transaction (``delegate_message_store.place_frame``: a row reaches a run once); every frame is sent on the
    typed outcome path (``_message_result``: digest and size). A replay (prior ``prepared``/``delivery_unknown``)
    always reaches the engine, its recorded bytes under its id. Only owed rows, which may take a new frame, read the
    route's capability first: a new frame on a route with no live input, or an engine without the operation,
    records ``unsupported`` with no POST. An engine that cannot be discovered or reached, or a read that fails,
    sends nothing; the host's frames then wait ``prepared`` for the body, which replays them with no read. A letter
    to a linked Ouroboros takes no live words (``peer_letters.takes_no_live_input``): every row and replay ends
    ``unsupported`` here, with no engine reached, and stays with the starter.
    ``(address, verdict, prior outcome, frame row)`` per frame sent."""
    from ouroboros.delegate_message_store import PLACEMENT_REPLAYS, place_frame, placement_text
    from ouroboros.delegate_progress import poll_bound
    from ouroboros.execution_domain import run_gateway
    from ouroboros.gateways.claudexor import ClaudexorGateway, ClaudexorUnavailable
    from ouroboros.peer_letters import takes_no_live_input

    deadline = time.monotonic() + _MESSAGE_DEADLINE_SEC
    sent: List[Tuple[str, Dict[str, Any], str, Dict[str, Any]]] = []
    unheard = takes_no_live_input(run)  # my human's rows never leave for another installation on their own

    def waits(why: str) -> list:
        log.warning("owner words placement into run %s waits: %s", run.run_id, why, exc_info=True)
        for address, quote, went in owed if host else ():
            place_frame(ctx, run, *placement_text(quote, address, went), host=True)  # ahead of the engine's answer
        return sent
    try:  # a missing or unreadable daemon descriptor is the engine's absence this pass, never the task's end
        gateway = None if unheard else run_gateway(  # the run's own engine (``execution_domain``)
            run, ClaudexorGateway, timeout_sec=poll_bound(min(_MESSAGE_DEADLINE_SEC, _ANSWER_HANDSHAKE_MAX_SEC)))
    except ClaudexorUnavailable:
        return waits("engine not discovered")
    try:
        reason = detail = live_input = ""
        if unheard:
            reason, detail, live_input = unheard, "a letter to a linked Ouroboros takes no live words", "none"
        else:
            try:
                gateway.handshake(timeout_sec=poll_bound(min(_MESSAGE_DEADLINE_SEC, _ANSWER_HANDSHAKE_MAX_SEC)))
            except ClaudexorUnavailable:
                return waits("engine handshake failed")
        if owed and not unheard:
            reason, detail, live_input = _live_input_unsupported(
                gateway, str(run.route_id or ""), lambda: deadline - time.monotonic())
            if reason in ("capability_read_failed", "deadline_exhausted"):
                return waits(f"{reason} ({detail})")

        def send(address: str, record: Dict[str, Any], prior: str) -> None:
            facts = {"run_id": run.run_id, "message_id": record["frame"]["message_id"], "text_chars": len(record["text"]),
                     "text_sha256": hashlib.sha256(record["text"].encode("utf-8", "replace")).hexdigest(),
                     "frame": record["frame"]}
            if reason and (unheard or prior not in PLACEMENT_REPLAYS):  # a replay reaches the engine: it may be delivered
                verdict: Dict[str, Any] = dict(outcome="unsupported", reason=reason, host_code=SUBSTRATE_REFUSAL_CODE,
                                               detail=detail, live_input=live_input)
            else:
                verdict, _body = _post_live_message(gateway, run.run_id, record, lambda: deadline - time.monotonic(),
                                                    live_input)
            _message_result(ctx, facts, **verdict)
            sent.append((address, verdict, prior, record))
        for row in replays:
            send(str(row["frame"]["owner_words"].get("address") or ""), row, str(row.get("outcome") or ""))
        for address, quote, went in owed:
            try:  # the frame is the write-ahead record: no frame, no POST
                record, prior = place_frame(ctx, run, *placement_text(quote, address, went), host=host)
            except Exception:  # noqa: BLE001
                log.warning("owner words frame for %s into run %s unwritten", address, run.run_id, exc_info=True)
                continue
            if record is not None:  # None: another placer's frame ended the row for this run
                send(address, record, prior)
    finally:
        if gateway is not None:
            gateway.close()
    return sent


def _fact_line(address: str, run_id: str, outcome: str, reason: Any) -> str:
    return f"[Host fact: my human's row {address} for session run {run_id}: {outcome}{f' ({reason})' if reason else ''}]"


def place_rows_into_runs(ctx: ToolContext) -> List[str]:
    """The starter's catch-up of my human's rows in the sessions it has open, from its own round top alone
    (``loop_round_limits._drain_incoming_messages`` with ``place_live_runs``), after the host's placement at receipt
    (``place_at_receipt``): each run this task started and still holds open (``open_runs`` by this focus, never a
    review-owned run) hears each row of the rows this run carries down (``owner_relay._rows_to_carry``) whose
    content the run's own START row does not attest (``start_owner_evidence``: the version the START's own host blocks
    printed; never its prose) and whose last frame has not ended it (``_place_into_run``); words that START showed whole
    are named there, not repeated (``_start_gave``).
    A row carried only as passive context (``owner_mailbox.member_carriage``: a row its source room answered while
    this work could not) takes no frame here: a session reads its words in its work order or with its next continuation.
    ``delivered``, ``accepted``, ``rejected`` and ``unsupported`` end a row for that run (``unsupported``: no live
    input, so the row rides the next continuation); ``delivery_unknown`` and a frame never answered replay its bytes
    under the same id; ``not_active`` or ``not_found`` on a run the census still holds open takes a new frame.
    Nothing here raises. Returns the host fact lines for the starter's own context: one per row and run whose
    outcome changed here, and one per frame the host placed that this context was not yet told of (``untold``)."""
    from ouroboros.delegate_custody import custody_root
    from ouroboros.delegate_custody_reconcile import open_runs
    from ouroboros.delegate_message_store import PLACEMENT_REPLAYS, mark_told, placed_words
    from ouroboros.owner_relay import _rows_to_carry

    lines: List[str] = []
    try:
        task_id, root = str(getattr(ctx, "task_id", "") or ""), custody_root(ctx)
        runs = [run for run in open_runs(root) if run.task_id == task_id and not run.review_owned]
        rows = _rows_to_carry(ctx, root) if runs else []
        owed_by_run, versions = {}, {}
        for run in runs if rows else []:
            frames = placed_words(ctx, run.run_id)
            untold = [row for row in frames if row.get("untold") and row.get("outcome") not in PLACEMENT_REPLAYS]
            owed_by_run[run.run_id] = (run, untold, _owed(root, run.run_id, frames, versions, rows))
    except Exception:  # noqa: BLE001 — a census that cannot be read places nothing this round; the loop goes on
        log.warning("owner words placement census unavailable this round", exc_info=True)
        return lines
    for run, untold, owed in owed_by_run.values():
        sent = _place_into_run(ctx, run, owed) if owed else []
        lines += [_fact_line(row["frame"]["owner_words"]["address"], run.run_id, row["outcome"], row.get("reason"))
                  for row in untold] + [_fact_line(address, run.run_id, verdict["outcome"], verdict.get("reason"))
                                        for address, verdict, prior, _row in sent if verdict["outcome"] != prior]
        if told := [row["frame"]["message_id"] for row in [*untold, *(row for *_sent, row in sent)] if row.get("untold")]:
            try:
                mark_told(ctx, run.run_id, told)
            except Exception:  # noqa: BLE001 — a fact not marked is told once more, never lost
                log.warning("owner words facts of run %s not marked told", run.run_id, exc_info=True)
    return lines


def place_at_receipt(root: Any, work_id: str, rows: List[Tuple[Any, ...]]) -> Optional[threading.Thread]:
    """The host's placement of my human's rows a work just received (``owner_relay.carry_at_receipt``) into every
    open session of its tree (``tree_open_runs``; never a review's run or a settled one), on a host thread started
    now, outside every focus's turn and seat: each row without an ended frame whose content the run's own START row does
    not attest, framed as the run's starter's (``_place_into_run``). What the engine could not take this time waits
    for the next pass (the starter's round top, or the next receipt). Returns the thread, or ``None`` when the tree
    holds no session open."""
    from ouroboros.delegate_custody_reconcile import tree_open_runs

    try:
        runs = [run for run in tree_open_runs(root, work_id) if not run.review_owned]
    except Exception:  # noqa: BLE001 — the starters' round tops place what this could not read
        log.warning("owner words at receipt: open sessions of %s unreadable", work_id, exc_info=True)
        return None
    if not runs:
        return None
    thread = threading.Thread(target=_place_runs_at_receipt, args=(root, runs, rows), name="owner-words-placement",
                              daemon=True)
    thread.start()
    return thread


def _place_runs_at_receipt(root: Any, runs: List[Any], rows: List[Tuple[Any, ...]]) -> None:
    from ouroboros.delegate_feed import owe_placement
    from ouroboros.delegate_message_store import placed_words, starter

    versions: Dict[int, Tuple[set, Dict[str, Any]]] = {}
    for run in runs:
        try:
            ctx = starter(root, run)
            if owed := _owed(root, run.run_id, placed_words(ctx, run.run_id), versions, rows):
                _place_into_run(ctx, run, owed, host=True)
            owe_placement(root)
        except Exception:  # noqa: BLE001 — a host thread: what it could not place waits for the next pass
            log.warning("owner words placement into run %s failed at receipt", run.run_id, exc_info=True)
