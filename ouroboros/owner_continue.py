"""The owner's Continue of interrupted or explicitly unfinished work: identity, eligibility, sources.

Continue starts a new root in the same room and folder, only on request. The successor decides how to proceed
and asks there if unsure. It cannot steer old children; under the recorded relation it may apply or verify a
finished direct child's native result, accept a shared one as it stands, or reject it (``integrate_subagent_patch``).

The ID derives from verb, predecessor and client nonce, stable across retries and reloads. Before creating a row,
queueing or touching the workspace, ``supervisor/continuation_admission.py`` claims the predecessor under its lock.
A failed claim has no effect. Replay compares the full binding (including destination, group and token); even a
new nonce on a stale card points to the one accepted successor. Intentional new work belongs in the conversation.

``continuation_eligibility`` reads typed causes on a settled root: Restart or graceful shutdown (recorded by
``worker_pool_lifecycle._write_failure_result``), a boot restore fence, infrastructure or a technical limit, even
when forced finalization returned best effort. An author's ``finish_task(action="stop")`` is recorded by
``review_records.recorded_stop_rationale``. An owner Stop, Panic, ordinary finish, deadline, money limit, live root
or unknown cause refuses. ``execution_carry`` keeps the explicit API/CLI budget and elapsed execution; spent or unknown budgets refuse.

``owner_sources`` separates the original and later owner inputs (read or unread), the predecessor's own account and
unread peer mail. A missing required source is a gap; a non-owner start retains its producer's opening as such.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import pathlib
import re
from contextlib import ExitStack
from functools import partial
from typing import Any, Dict, List, Optional, Tuple

from ouroboros.answer_facts import (
    AFTER_ANSWER, ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, accepted_answer_stamp, answer_limits_text, card_input, card_reference_view, carried_form_reading, continued_answer_metadata, continued_card_lines,
    has_living_card, opening_form_fields, preferred_form_reading, press_record, recorded_reading, retained_card_input, row_source,
    submission_evidence_lines, unrecorded_entry_input, unrecorded_form_key, waiting_answer_context, with_answer_limits,
)
from ouroboros.api_continuation import accepted_api_opening, drafted_place_opening, valid_api, valid_occasion
from ouroboros.chat_uploads import answer_evidence, quoted_inputs, stored_refs
from ouroboros.delegated_owner_projection import (COPY_EVENT, COPY_WORDS, continuation_line, copy_facts, copy_fields,
                                                 finish_spans, remember_span, unconfirmed_words, with_cited_events)
from ouroboros.dialogue_provenance import (admission_note, agent_note_heading, agent_note_text, author_words,
                                           declared_author, program_source)
from ouroboros.owner_quiz import late_answer_owner_text, secret_outcome_block
from ouroboros.owner_source import (DELIVERED_KEYS, carded, continued_card_reply, exact_twin_mail_kind, legacy_form_receipt_check,
                                    legacy_form_variant, same_opening, selected_quiz_opening, start_answer, start_answer_source, start_citations)
from ouroboros.owner_words import (OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS, OWNER_SOURCES, SCHEDULE_ITEM_IDS, SCHEDULE_TEXT,
                                   answered_card, attachments_line, continuation_place_attribution, reply_target)
from ouroboros.pause_notices import SAFETY_RECORD_UNWRITABLE
from ouroboros.peer_letters import continued_letter_lines
from ouroboros.review_evidence_sections import captured_owner_corpus, renders_exactly
from ouroboros.safety_evidence import closure_notice, mailbox_mail_kind, opening_card_mail_kind, trusted_mail_kind, verified_chat_mail_kind
from ouroboros.store import StoreError
from ouroboros.utils import utc_now_iso
from ouroboros.task_results import require_writable_task_result_schema, stamp_task_result_schema
from ouroboros.task_store import patch_document

VERB = "continue"
BINDING_VERSION = 1
WORK_CHAIN_MAX_HOPS = 64  # bounded family reads, counting both end episodes
_NONCE_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")

# Recorded stop sources that are the owner's explicit decision (never Continue)
# and the ones that record a technical interruption. Unknown sources refuse.
OWNER_STOP_SOURCES = frozenset({"http_single", "http_cascade", "http_graceful", "cascade_descendant",
                                "owner", "owner_stop", "panic", "calls_disabled"})  # Calls (beta) switched off
TECHNICAL_CANCEL_SOURCES = frozenset({"owner_restart", "snapshot_restore", "server_shutdown"})
# Terminal reason codes that name an infrastructure failure or a technical
# execution limit — not a decision about the work. Owner 1A: technical limits
# included; the successor keeps every explicit whole-work bound regardless.
TECHNICAL_REASON_CODES = frozenset({
    "provider_unavailable", "provider_failure", "llm_api_error", "provider_rejected_tool_dialect",
    "reaper_wedged_worker_alive", "round_limit", "execution_deadline", "absolute_ceiling",
    "task_exception", "workers_unavailable", "worker_pool_unavailable", "finalization_grace",
    "idle_timeout", "worker_crash_signal", "worker_crash_retry_exhausted",
    # A worker that died after an owner wait or with budget-continuation evidence
    # is not retried automatically (replaying would repeat effects): an explicit
    # Continue is exactly its manual path (#1543), a new root from this one's notes,
    # never its saved state, which retires with the work (prune_worked_copies).
    "worker_crash_owner_wait", "worker_crash_budget_pausing",
    # A positively reconciled orphan is a technical interruption, not an
    # unrecorded cause. Continue still rechecks owner sources and live custody.
    "orphaned_running_after_worker_restart", "interrupted_retry_lost",
    # Unreadable billing or dispatch-fence authority, or an unrecorded Safety objection, without an exact pause.
    "billing_authority_unreadable", "control_authority_unreadable", SAFETY_RECORD_UNWRITABLE,
    "output_recovery_exhausted",
    # Records of turns that ended while a chat turn's accounting wait still had a window of its own: storage, not
    # the work, ended them; Continue is their manual path, never an automatic retry.
    "accounting_wait_expired",
    # A pooled start its own context capture refused: a known window that cannot hold it, or a handbook the task
    # itself requires that could not be read (the producer's own cause; other authority refusals keep theirs). The
    # successor keeps that requirement; a larger route, the Context mode or a new task without it is the caller's choice.
    "context_capacity", "required_reference_unavailable",
    # The size recovery's own forecast refused the last candidate (a provider's size refusal ends as llm_api_error,
    # already here): the window, not a decision about the work, ended it. The successor starts from the window the
    # route has learned since (P1, 15.11.2026); Continue stays the owner's explicit act, never an automatic retry.
    "context_overflow",
})
# The loop's forced-finalization rails that are technical limits: an extracted
# best-effort answer settles ``completed``, the host fallback ``failed``
# (``outcomes.derive_loop_outcome``), so the rail, not the status word, decides.
EXECUTION_LIMIT_RAILS = frozenset({"round_limit", "finalization_grace"})
AUTHOR_STOP_CAUSE = "author_stop"  # a completed row its own author stopped as unfinished (no rail or cancel ended it)
# The work's own hard bounds (its deadline, its money): a new task id never
# extends them, so a task they ended is not offered Continue.
HARD_LIMIT_REASON_CODES = frozenset({"deadline", "deadline_local", "budget_exhausted"})
OWNER_SOURCE_KINDS = frozenset({"owner_text", "quiz_answer", "quiz_closed", "card_input"})
# The retained owner corpus (``review_evidence.task_inputs``) labels each row by its recorder's typed
# ``source`` (``loop_messages._record_owner_directive``): my human's later words (the one owner list less
# the first text; the successor's seeding set), the run's first text (a projection of the original, never a
# later message), a task's words and a confirmed account's place words (context; an order only by cite). A row whose
# label is none of these is not promoted to owner text. The door's labels in words carried by value (a follow-up's, a
# drafted start's ``owner_corpus``) are my human's.
CORPUS_INITIAL_SOURCES = frozenset({"origin_message", "initial_user", "initial_text", "initial_text_transcript"})
CARD_ANSWER_SOURCES = frozenset({"owner_quiz_answer", OWNER_PRESS})  # an answer to a card: words, or a press (an act)
CORPUS_OWNER_SOURCES = OWNER_SOURCES - CORPUS_INITIAL_SOURCES
CARRIED_DOOR_SOURCES = frozenset({"origin_message", "initial_user"})
CORPUS_TASK_SOURCES = frozenset({"principal_task_message", "relayed_peer_message"})
CORPUS_PLACE_SOURCES = frozenset({"place_confirmed"})  # my human's confirmed account in a place: provenance, whole
# A schedule's text under its recorded supplier (``owner_words.SCHEDULE_TEXT``): the work's assignment and conditions,
# carried whole to every successor and from it to its helpers, never owner text.
CORPUS_SCHEDULE_SOURCES = frozenset({SCHEDULE_TEXT})
# The typed ids an owner-source row may carry, each a string when present: its message, a task message's sender and
# relaying sibling, an owner answer's card, the chat row it is and that id's room, a place message's provider
# identity (``presence_message_facts.place_row_facts``); its ``reply_to`` rides beside them.
PLACE_ROW_IDS = ("conversation_id", "message_id")  # a confirmed place row's provider identity, read again at a cite
ROW_IDS = ("msg_id", "source_task_id", "relayed_from_task_id", "quiz_id", "client_message_id", "chat_id", "row_sha256", "relay_source_root", *PLACE_ROW_IDS)
OPENING_ANSWER_FIELDS = ("reply_to", "source_task_id", "quiz_id", "pressed", ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION)
# A confirmed place row carried on: that identity, the event's time at its source (``ts``) apart from when the work
# captured it (``received``); one never stands for the other.
PLACE_ROW_FACTS = (*PLACE_ROW_IDS, "ts", "received")


def row_identity(row: Dict[str, Any]) -> str | tuple:
    """The row or delivery identity, qualified for comparisons of unproved legacy form sightings."""
    if row.get("row_sha256"):
        return f"row-sha256:{row['row_sha256']}"
    client = str(row.get("client_message_id") or "")
    alias = str(row.get("msg_id") or "") or (f"client {row.get('chat_id') or ''} / {client}" if client else "")
    variant = legacy_form_variant(row, named=bool(alias))
    return (alias, variant) if variant is not None else alias


# The binding's copy of the work's explicit execution budget (``execution_carry``).
EXECUTION_CARRY_KEYS = ("execution_timeout_sec", "execution_consumed_sec")
WAKE_OPENING = "consciousness_wake"
AGENT_NOTE_OPENING = "agent_note"  # a program's note under its declared author, never an owner message


def valid_nonce(nonce: Any) -> str:
    text = str(nonce or "").strip()
    if not _NONCE_RE.fullmatch(text):
        raise ValueError("action_nonce must be 8-128 characters of [A-Za-z0-9_-]")
    return text


def successor_id(predecessor_task_id: str, nonce: str) -> str:
    digest = hashlib.sha256(f"{VERB}|{predecessor_task_id}|{nonce}".encode("utf-8")).hexdigest()
    return f"{str(predecessor_task_id)[:48]}-c{digest[:16]}"


def binding_sha(binding: Dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(binding, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False).encode("utf-8")).hexdigest()


def _is_root(result: Dict[str, Any], task_id: str) -> bool:
    root = str(result.get("root_task_id") or task_id)
    return root == str(task_id) and not str(result.get("parent_task_id") or "")


def recorded_execution_seconds(result: Dict[str, Any]) -> float | None:
    """The execution seconds closed on the predecessor's last attempt, or ``None`` when unrecorded."""
    from ouroboros.model_wait import EXECUTION_CLOSE_KEY

    close = result.get(EXECUTION_CLOSE_KEY) if isinstance(result.get(EXECUTION_CLOSE_KEY), dict) else {}
    sec, attempt = close.get("sec"), close.get("attempt")
    try:
        last = int(result.get("task_attempt") or 0)
    except (TypeError, ValueError):
        last = -1
    known = (type(sec) in (int, float) and math.isfinite(sec) and sec >= 0
             and type(attempt) is int and attempt == last)
    return float(sec) if known else None


def execution_carry(result: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """The work's explicit execution budget for its Continue (#939), ``None`` when it has none."""
    from ouroboros.runtime_limits import explicit_execution_timeout_sec

    total = explicit_execution_timeout_sec(result)
    if total is None:
        return None
    return {"execution_timeout_sec": total, "execution_consumed_sec": recorded_execution_seconds(result)}


def recorded_task_type(result: Dict[str, Any]) -> str:
    """The kind of work the record's task contract names (``build_task_contract``: the running write and the final
    store carry it), else the admission metadata's copy; ``""`` when neither names one."""
    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    for contract in (result.get("task_contract"), metadata.get("task_contract")):
        if isinstance(contract, dict) and contract.get("task_type"):
            return str(contract["task_type"])
    return ""


def continuation_eligibility(result: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """``{"eligible": bool, "cause": str, "refusal": str}`` from typed facts only.

    An older row's custody stamp is read beneath (``outcomes.recorded_cause``); a
    stamped row whose cause was never recorded still refuses, naming the stamp."""
    from ouroboros.deadline_utils import seconds_until
    from ouroboros.extension_late_result import restricted_return
    from ouroboros.outcomes import recorded_cause
    from ouroboros.review_records import recorded_stop_rationale
    from ouroboros.task_finalization import quota_continue_cause
    from ouroboros.task_status import SETTLED_STATUSES
    from ouroboros.working_checkpoint import REASON_FINALIZATION_INCOMPLETE

    status = str(result.get("status") or "")
    if not result:
        return {"eligible": False, "cause": "", "refusal": "predecessor_missing"}
    if status not in SETTLED_STATUSES:
        return {"eligible": False, "cause": "", "refusal": "predecessor_live"}
    if not _is_root(result, task_id):
        return {"eligible": False, "cause": "", "refusal": "not_a_root_task"}
    if result.get("admission_outcome") == "never_admitted":  # nothing ran: its start is asked again, never continued
        return {"eligible": False, "cause": recorded_cause(result), "refusal": "never_admitted"}
    if (result.get("metadata") or {}).get("execution_transport") is not None:
        return {"eligible": False, "cause": "realtime_transport", "refusal": "realtime_restart_required"}
    reason = recorded_cause(result)
    if reason in HARD_LIMIT_REASON_CODES:
        return {"eligible": False, "cause": reason, "refusal": "hard_limit_reached"}
    if reason == "billing_authority_refused":  # missing/foreign lineage: Continue cannot supply one
        return {"eligible": False, "cause": reason, "refusal": "billing_lineage_refused"}
    author_stopped = status == "completed" and recorded_stop_rationale(result) is not None
    if status == "completed" and reason not in EXECUTION_LIMIT_RAILS and not author_stopped:
        return {"eligible": False, "cause": "finished", "refusal": "author_finished"}
    origin = result.get("cancel_origin") if isinstance(result.get("cancel_origin"), dict) else {}
    source = str(origin.get("source") or "")
    if source in OWNER_STOP_SOURCES:
        return {"eligible": False, "cause": source, "refusal": "stopped_by_owner"}
    if restricted_return(result):
        return {"eligible": False, "cause": reason, "refusal": "late_result_continue_unsupported"}
    # A reached hard deadline is one too (the supervisor's grace rail may have been it).
    deadline = next((row["deadline_at"] for row in (result, result.get("metadata"), result.get("task_contract"))
                     if isinstance(row, dict) and row.get("deadline_at")), "")
    if deadline and seconds_until(deadline) == 0.0:
        return {"eligible": False, "cause": "deadline", "refusal": "hard_limit_reached"}
    carry = execution_carry(result)
    consumed = (carry or {}).get("execution_consumed_sec")
    if consumed is not None and consumed >= carry["execution_timeout_sec"]:
        return {"eligible": False, "cause": "execution_deadline", "refusal": "hard_limit_reached"}
    if reason == REASON_FINALIZATION_INCOMPLETE:
        # A matching delivery changes the refusal, never permission to repeat an adopted final.
        recovery = result.get("finalization_recovery")
        if (result.get("reason_code") == reason and result.get("terminal_origin") == "model_final"
                and isinstance(recovery, dict) and recovery.get("delivery_bound") is True
                and type(recovery.get("attempt")) is int and type(result.get("task_attempt")) is int
                and recovery["attempt"] == result["task_attempt"]):
            return {"eligible": False, "cause": f"{reason}_delivered", "refusal": "final_answer_delivered"}
        return {"eligible": False, "cause": reason, "refusal": "finalization_delivery_unconfirmed"}
    if source in TECHNICAL_CANCEL_SOURCES or str(origin.get("reason") or "") == "server_shutdown":
        cause = source or "server_shutdown"
    elif reason == "resource_refusal_no_resend":
        cause = quota_continue_cause(result)
        if origin or not cause:
            return {"eligible": False, "cause": reason, "refusal": "resource_refusal_continue_unconfirmed"}
    elif not origin and reason in TECHNICAL_REASON_CODES:
        cause = reason
    elif author_stopped:
        cause = AUTHOR_STOP_CAUSE
    else:
        return {"eligible": False, "cause": source or reason or str(result.get("reason_code") or ""),
                "refusal": "interruption_cause_unrecorded"}
    if carry is not None and consumed is None:
        return {"eligible": False, "cause": cause, "refusal": "execution_budget_unknown"}
    if cause in {AUTHOR_STOP_CAUSE, "subscription_window_exhausted"} and deadline and seconds_until(deadline) is None:
        return {"eligible": False, "cause": cause, "refusal": "deadline_unknown"}
    # Where Continue would be offered: a deep self-review saves no midpoint, so a successor would be an ordinary task
    # (a finished or owner-stopped one keeps its own refusal above).
    if recorded_task_type(result) == "deep_self_review":
        return {"eligible": False, "cause": "deep_self_review", "refusal": "deep_review_restart_required"}
    return {"eligible": True, "cause": cause, "refusal": ""}


def _exact_rows(lines: List[Any]) -> Tuple[List[Dict[str, Any]], bool]:
    """The JSON-object rows of mailbox lines, each with its exact text, and whether every line was one."""
    rows: List[Dict[str, Any]] = []
    for line in lines:
        try:
            entry = json.loads(line)
        except (TypeError, ValueError):
            continue
        if isinstance(entry, dict):
            rows.append({**entry, "_exact_row": line})
    return rows, len(rows) == len(lines)


def _mail_rows(drive_root: pathlib.Path, task_id: str) -> Tuple[List[Dict[str, Any]], bool, bool]:
    """Every owner and peer row of the mailbox (read AND unread) in order, whether the read was whole, whether it exists."""
    from ouroboros.owner_mailbox import _mailbox_path, mailbox_lines

    path = _mailbox_path(drive_root, task_id)
    if not path.exists():
        return [], True, False
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        return [], False, True
    rows, whole = _exact_rows(mailbox_lines(content))
    return rows, whole and (not content or content.endswith("\n")), True


def _drafted_start(root: pathlib.Path, result: Dict[str, Any], task_id: str, metadata: Dict[str, Any],
                   gaps: List[str]) -> Optional[Dict[str, Any]]:
    """The start ``start_task`` recorded without an owner message (``origin_message_absent``).

    Each answer must match its own card and delivery, else record a gap. Only this work's captured event follows
    its drafted objective; neither supplies owner words (#1376).
    """
    author, objective = metadata.get("objective_author"), result.get("objective") or result.get("description")
    if not (isinstance(author, dict) and author.get("kind") == "task" and isinstance(author.get("task_id"), str)
            and author["task_id"].strip() and isinstance(objective, str) and objective.strip()):
        gaps.append("start_objective_unreadable")
        return None
    answers: List[Dict[str, Any]] = []
    for row in metadata.get("owner_corpus") if isinstance(metadata.get("owner_corpus"), list) else []:
        if not isinstance(row, dict) or row.get("source") not in CARD_ANSWER_SOURCES:
            continue  # the corpus pass names a malformed row; other owner words stay later sources
        reply = row.get("reply_to") or {}
        if (isinstance(reply, dict) and reply.get("card_id") and reply.get("pressed_label") == row.get("content")
                and not row.get("quiz_id") and not str(row.get("msg_id") or "").startswith("quiz_answer:")):
            continue  # a living-card submission rides by value in the corpus, outside the local quiz protocol
        if (answer := start_answer(root, task_id, row, author["task_id"])) is None:
            gaps.append("start_quiz_answer_unresolved")
        elif answer not in answers:
            answers.append(answer)
    expected = result.get("expected_output")
    return {"source": "drafted_start", "task_id": task_id, "objective": objective,
            **({"expected_output": expected} if isinstance(expected, str) and expected.strip() else {}),
            **drafted_place_opening(metadata),
            "author": copy.deepcopy(author), "answers": answers}


def _answer_row_shape(row: Any) -> bool:
    """A start's answer as ``start_answer`` builds it: words, or a file alone whose every ref is evidence."""
    files = row.get("attachments", []) if isinstance(row, dict) else None
    return (isinstance(row, dict) and row.get("source") in CARD_ANSWER_SOURCES and isinstance(row.get("card"), dict)
            and isinstance(files, list) and len(answer_evidence(files)) == len(files)
            and isinstance(row.get("content"), str) and bool(row["content"].strip() or files)
            and all(isinstance(row.get(key), str) and row[key].strip() for key in ("msg_id", "source_task_id", "quiz_id")))


def valid_start(start: Any) -> bool:
    """A chained start basis exactly as ``_drafted_start`` builds it."""
    answers = start.get("answers") if isinstance(start, dict) else None
    return (isinstance(start, dict) and start.get("source") == "drafted_start"
            and all(isinstance(start.get(key), str) and start[key].strip() for key in ("task_id", "objective"))
            and isinstance(start.get("author"), dict) and start["author"].get("kind") == "task"
            and isinstance(answers, list) and all(_answer_row_shape(row) for row in answers))


def _retained_start(start: Any, gaps: List[str]) -> Optional[Dict[str, Any]]:
    """Read a chained start, recovering each answer's source from its saved card."""
    if not valid_start(start) or not valid_occasion(start.get("occasion")):
        gaps.append("start_source_malformed")
        return None
    answers = []
    for row in start["answers"]:
        if (source := start_answer_source(row["card"], row)) is None or row["card"].get("quiz_id") != row["quiz_id"]:
            gaps.append("start_quiz_answer_unresolved")
        else:
            answers.append({**row, "source": source, **accepted_answer_stamp(row["card"])})
    return {**start, "answers": answers}


def _wake_opening(metadata: Dict[str, Any], task_id: str, gaps: List[str]) -> Optional[Dict[str, Any]]:
    """The opening a consciousness wake's own row recorded, copied by value, or a named gap: own clock, its
    ``wake_task_metadata`` reason; place focus, the recorded sender, context, words, staging facts and connector
    report. Only a separate ``place_owner`` row carries the confirmed account's addressed owner words."""
    from ouroboros.consciousness_authority import (WAKE_CAUSE_FOCUS, WORK_KIND_CONSCIOUSNESS, focus_evidence,
                                                   is_consciousness_origin, wake_cause, work_kind)
    from ouroboros.presence_message_facts import connector_facts, event_reader

    cause = wake_cause(metadata)
    presence = metadata.get("presence") if isinstance(metadata.get("presence"), dict) else {}
    opening = {"source": WAKE_OPENING, "task_id": task_id, "wake_cause": cause}
    if cause == WAKE_CAUSE_FOCUS:
        focus = copy.deepcopy(focus_evidence(metadata.get("focus")))
        opening.update(focus=focus, observed_text=presence.get("observed_text"))
        if presence.get("staged_attachments"):
            opening["staged_attachments"] = copy.deepcopy(presence["staged_attachments"])
        actor = focus.get("actor") if isinstance(focus, dict) and isinstance(focus.get("actor"), dict) else {}
        event = presence.get("event") if isinstance(presence.get("event"), dict) else {}
        if reported := connector_facts(event.get("message"), text=str(presence.get("observed_text") or ""),
                                       sender=str(actor.get("display_name") or actor.get("platform_actor_id") or ""),
                                       source=event_reader(task_id, "message.non_text")):
            opening["reported"] = reported
    else:
        opening["wake_reason"] = metadata.get("wake_reason")
    if not (is_consciousness_origin(metadata) and work_kind(metadata) == WORK_KIND_CONSCIOUSNESS
            and valid_wake(opening)):
        gaps.append("wake_opening_unreadable")
        return None
    return opening


def valid_wake(wake: Any) -> bool:
    """A wake opening exactly as ``_wake_opening`` builds it (also its chained copy)."""
    from ouroboros.consciousness_authority import WAKE_CAUSE_FOCUS, WAKE_CAUSE_OWN_CLOCK

    if not (isinstance(wake, dict) and wake.get("source") == WAKE_OPENING
            and isinstance(wake.get("task_id"), str) and wake["task_id"].strip()):
        return False
    if wake.get("wake_cause") == WAKE_CAUSE_OWN_CLOCK:
        return isinstance(wake.get("wake_reason"), str) and bool(wake["wake_reason"].strip())
    focus = wake.get("focus")
    return (wake.get("wake_cause") == WAKE_CAUSE_FOCUS and isinstance(wake.get("observed_text"), str)
            and isinstance(wake.get("reported", ""), str)
            and isinstance(focus, dict) and isinstance(focus.get("actor"), dict)
            and all(isinstance(focus.get(key), str) and focus[key].strip() for key in ("place_id", "conversation_key")))


def _agent_note_opening(root: pathlib.Path, result: Dict[str, Any], task_id: str,
                        gaps: List[str]) -> Optional[Dict[str, Any]]:
    """The opening a program's note recorded for an ordinary conversation (the agent-note command door): the
    declared author and the row's exact address, both host-only facts of the predecessor's own record
    (``admission_author``). The words come from the shared reader of the machine note
    (``dialogue_provenance.agent_note_text``) at that exact address: the program's literal text, never the neutral
    receipt fallback and never my human's words. An address that resolves to no received note, or a received note
    without its body, is a named gap: the continuation refuses rather than reconstruct."""
    from ouroboros.chat_chain import resolve_row

    if (note := admission_note(result)) and (address := note["row_address"]):
        try:
            row, _found = resolve_row(root, address)
        except (OSError, ValueError, TypeError, StoreError):
            row = None
        if declared_author(row) == note["author"]:
            opening = {"source": AGENT_NOTE_OPENING, "task_id": task_id, "author": dict(note["author"]), "row_address": address,
                       **({"origin": note["origin"]} if note.get("origin") else {})}
            if program_source(row) == "late_result":
                return {**opening, "words": "", "late_result": True}
            if words := agent_note_text(row):
                return {**opening, "words": words}
    gaps.append("agent_note_unreadable")
    return None


def valid_agent_note(opening: Any) -> bool:
    """An agent-note opening exactly as ``_agent_note_opening`` builds it (also its chained copy)."""
    return (isinstance(opening, dict) and opening.get("source") == AGENT_NOTE_OPENING
            and bool(declared_author(opening, "author"))
            and all(isinstance(opening.get(key), str) and opening[key].strip() for key in ("task_id", "row_address"))
            and isinstance(opening.get("words"), str)
            and (not opening["words"] if opening.get("late_result") is True else bool(opening["words"].strip())))


def _retained_opening(kind: str, opening: Any, gaps: List[str]) -> Optional[Dict[str, Any]]:
    """Validate the selected chained opening; a malformed one never falls through to another source."""
    if kind == "start":
        return _retained_start(opening, gaps)
    validate = {"wake": valid_wake, "api": valid_api, "note": valid_agent_note}[kind]
    if validate(opening):
        return opening
    gaps.append("agent_note_source_malformed" if kind == "note" else f"{kind}_source_malformed")
    return None


def declared_inputs(predecessor_task_id: str, result: Dict[str, Any], sources: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The work's inputs as its direct predecessor holds them, for the successor's own copy (``[]``: none): its own
    manifest (contract, canonical over the stored copy, else its row), then what its owner messages attached and its
    relays quoted (``owner_sources``), each verified where held: its own stores, canonical first, the one hop its lineage
    read admits (``artifacts.held_attachment_manifest``), and saved chat uploads (``chat_uploads.quoted_inputs``). Bytes
    no longer held stay a ``source_missing`` gap; an unreadable manifest refuses ``continuation_inputs_unavailable``."""
    from ouroboros.artifacts import held_attachment_manifest

    metadata = result.get("metadata") if isinstance(result.get("metadata"), dict) else {}
    authority = next((source for source in (result.get("task_contract"), metadata.get("task_contract"), result) if
                      isinstance(source, dict) and (source.get("attachment_manifest") or source.get("attachment_manifest_ref"))), None)
    try:
        held = [row for src in ([authority] if authority else []) + sources["attached"]
                for row in held_attachment_manifest(sources["drives"], predecessor_task_id, src)]
        return held + quoted_inputs(sources["drives"][0], sources["quoted"], held)  # the canonical root's chat uploads
    except ValueError as exc:
        raise ValueError("continuation_inputs_unavailable") from exc


def inputs_text(predecessor_task_id: str, copied: List[Dict[str, Any]], authority: Dict[str, Any]) -> str:
    """The successor's own input block (``artifacts.render_attachment_lines``) and where it came from."""
    from ouroboros.artifacts import render_attachment_lines

    lost = "; ".join(f"{row.get('label')} ({row.get('size')} bytes, sha256 {row['sha256']})" for row in copied
                     if row.get("status") == "rejected" and row.get("reason") == "source_missing" and row.get("sha256"))
    return (f"The work's inputs, copied from task {predecessor_task_id} into this task's own artifact store; "
            f"each copy matched the identity its row records:\n[ATTACHMENTS]\n{render_attachment_lines(authority)}\n"
            "[END_ATTACHMENTS]" + (f"\nMissing (their recorded bytes were gone when a Continue copied this work's "
                                   f"inputs): {lost}." if lost else ""))


def _bound_origin_snapshot(root, task_id, metadata, origin_ref, gaps):
    """Complete a missing input from the predecessor's binding for that exact origin, never another project copy."""
    snapshot = snap if isinstance(snap := metadata.get("origin_message_snapshot"), dict) else {}
    if not isinstance(origin_ref, dict) or not origin_ref.get("row_sha256") or snapshot.get("input"):
        return snapshot
    from ouroboros.projects_registry import project_binding_for_task

    try:
        bound = project_binding_for_task(root, task_id, strict=True) or {}
    except (StoreError, ValueError):
        gaps.append("project_binding_unreadable")  # never quietly lose the opening's answer on an unreadable binding
        return snapshot
    return {**snapshot, "input": bound["source_input"]} if bound.get("source_ref") == origin_ref and bound.get("source_input") else snapshot


def restore_original_opening(root, original, snapshot, held_messages, *, selected=None, carried_opening=False, accepted=None):
    """Restore the address, files and accepted reading. Return (has opening, address, physical row)
    so the current Place check can use this same read. A file placeholder contributes no words."""
    from ouroboros import chat_references, peer_letter_reply
    from ouroboros.chat_chain import format_address
    from ouroboros.project_dialogue import (opening_forward, opening_input, opening_words, _text_sha256,
                                           owner_message_ref_is_valid, resolve_owner_message_source)
    from ouroboros.owner_relay import origin_files, owner_row_address
    from ouroboros.owner_words import _held_origin, owner_row

    if not original:
        return False, None, None
    row = None
    ref, content = original.get("origin_message_ref"), original.get("content")
    snapshot = snapshot if isinstance(snapshot, dict) else {}
    reply = snapshot.get("reply")
    address = original.get("msg_id") or (reply.get("address") if isinstance(reply, dict) else None)
    if owner_message_ref_is_valid(ref):
        row = _held_origin(ref, held_messages)
        named = snapshot.get("projectable") is False and ref.get("row_sha256") and ref.get("ts")
        if not row and (not address or not original.get("reply_to") or named):
            try:
                row = resolve_owner_message_source(root, ref)
            except (OSError, StoreError):
                pass  # retained text or a recorded placeholder still stands
        item = retained_card_input(row, row.get("_owner_source_root") or root) if row else {}
        physical_kind = ""
        if row:
            address = owner_row_address(row)
            if ((not carried_opening or isinstance(selected, dict) and selected.get("source") == "initial_user")
                    and ref.get("row_sha256") and item.get("quiz_id") and item["content"] == content
                    and (kind := verified_chat_mail_kind(row, item["source"], item, opening=True)) and owner_row(row)):
                physical_kind = kind
                if not carried_opening:  # a routed copy still needs the full corpus comparison below
                    item["mail_kind"] = kind
            if not item and not original.get("reply_to") and (target := chat_references.corpus_reply_target(
                    root, peer_letter_reply.carry(row.get("reply_to"), accepted), held=row.get("_owner_reply_target"))):
                original["reply_to"] = target
        typed = opening_forward(row, snapshot.get("input")) or opening_input(None, root, retained=snapshot.get("input"))
        if quiz := selected_quiz_opening(original, row, item, typed, selected, physical_kind=physical_kind):
            item, address = quiz, address or format_address(ref)
        elif typed:
            if has_living_card(typed) or has_living_card(item):
                item = preferred_form_reading(item, opening_words({"ref": ref, "text": content, "source_input": typed}))
            elif (not item or item["source"] == OWNER_CARD_INPUT) and original.get("input_source") in (None, OWNER_CARD_INPUT):
                item = opening_words({"ref": ref, "text": content, "source_input": typed})
            elif typed.get("quiz_id") and (typed["quiz_id"], typed.get("source_task_id")) == (original.get("quiz_id"), original.get("source_task_id")):
                for key, value in accepted_answer_stamp(typed, retained=True).items():
                    original.setdefault(key, value)
        if carried_opening and (item.get("quiz_id") or original.get("quiz_id")):
            original.pop("mail_kind", None)  # only the matched projection can supply the carried kind
        if (fields := opening_form_fields(original, item)) is not None:
            original.update(fields)
        elif item and (item["source"] != OWNER_CARD_INPUT or original.get("input_source") in (None, OWNER_CARD_INPUT)):
            original.update(input_source=item["source"], words=item["content"],
                            **{key: item[key] for key in OPENING_ANSWER_FIELDS if key in item})
            if item.get("mail_kind"):
                original.setdefault("mail_kind", item["mail_kind"])
        if original.get("input_source") == OWNER_CARD_INPUT:
            original.pop("basis", None)
            original.pop("cited", None)
        if not ref["client_message_id"] and not original.get("msg_id") and address:
            original["msg_id"] = address
        if files := snapshot.get("attachments") or (origin_files(row, root) if row else []):
            original["attachments"] = files
        placeholder = snapshot.get("placeholder_text") or ((row or {}).get("text") if (row or {}).get("text_placeholder") else None)
        if content in (None, "", placeholder) and isinstance(placeholder, str) and placeholder and ref["text_sha256"] == _text_sha256(placeholder):
            original.update(content="", placeholder_text=placeholder)
            return True, address, row
    return isinstance(content, str) and bool(content.strip()), address, row


def _quiz_answer_consumed_by_predecessor(root: pathlib.Path, task_id: str, result: Dict[str, Any],
                                         drives: List[pathlib.Path], entry: Dict[str, Any]) -> bool:
    """Whether ``task_id`` itself read an addressed ordinary ``kind="quiz_answer"`` mailbox letter, so Continue may
    carry it as read history: its live ACK first, then its asker's exact receipt (``read_at`` naming this reader and
    letter, or a legacy one), else, once no record holds the question (its bounded block evicted), its own custody
    (``custody_proves_read``). A delivery by recovery to another work is that work's read; a letter without quiz
    provenance, or a record from before delivery receipts, is carried as before. Unproved, inconsistent or
    unreadable-receipt ordinary answers are omitted (with their staged attachments) without a source gap, so other
    owner mail and Continue proceed while ``question_answers.deliver_answer`` remains the single delivery owner."""
    provenance = entry.get("quiz_delivery") if isinstance(entry.get("quiz_delivery"), dict) else {}
    asker, quiz_id = str(provenance.get("task_id") or ""), str(provenance.get("quiz_id") or "")
    if not asker or not quiz_id:
        return True
    if secret_outcome_block(entry) is not None:
        return False
    from ouroboros.owner_mailbox import mail_read_state
    from ouroboros.question_answers import answer_message_id, custody_proves_read
    from ouroboros.task_store import read_document

    msg_id = str(entry.get("msg_id") or "")
    # Read the vanishing live ACK ledger BEFORE the canonical receipt: settlement persists
    # ``delivery["read_at"]`` before unlinking ``.acks.jsonl``, so any cleanup interleaving
    # leaves at least one of the two observations positive.
    if msg_id and any(mail_read_state(drive, task_id, msg_id) is True for drive in drives):
        return True
    canonical = pathlib.Path(provenance.get("canonical_root") or root)
    try:
        stored = read_document(canonical, asker)
    except Exception:
        return False  # unknown ordinary quiz receipt omits only this letter and its inputs
    quizzes = stored.get("owner_quiz") if isinstance(stored, dict) else None
    if not isinstance(quizzes, dict) and asker == task_id and canonical.resolve(strict=False) == root.resolve(strict=False):
        quizzes = result.get("owner_quiz")
    block = quizzes.get(quiz_id) if isinstance(quizzes, dict) else None
    if not isinstance(block, dict) or block.get("state") != "answered":  # no receipt left: only its own custody speaks
        return bool(msg_id) and custody_proves_read(root, task_id, entry["_exact_row"], drives)
    if secret_outcome_block(block) is not None:
        return False
    delivery = block.get("delivery")
    if not isinstance(delivery, dict) or not delivery:
        return True
    if not msg_id:
        return False
    legacy_match = (not delivery.get("recipient_task_id") and asker == task_id and not delivery.get("route")
                    and msg_id in {f"quiz_answer:{quiz_id}", answer_message_id(asker, quiz_id)})
    return bool(delivery.get("read_at") and (
        delivery.get("recipient_task_id") == task_id and delivery.get("msg_id") == msg_id or legacy_match))


def _predecessor_mail(root, task_id, result, container, gaps):
    """Read retained and live mailbox rows; keep the drives, live rows by drive and captured unread rows."""
    from ouroboros.task_custody import own_child_drives

    rows, complete, live, drives, live_by_drive = [], True, False, [root], []
    try:
        drives += own_child_drives(root, task_id)
        for drive in drives:
            entries, whole, present = _mail_rows(drive, task_id)
            rows.extend(entries)
            complete, live = complete and whole, live or present
            if present:
                live_by_drive.append((drive, entries))
    except (OSError, ValueError):
        complete = False
    if not complete:
        gaps.append("owner_mailbox_unreadable")
    captured_owner = container(result, "owner_mailbox", dict, "retained_mailbox_malformed")
    if not live and ("owner_mailbox" not in result or captured_owner.get("read_complete") is not True):
        gaps.append("owner_mailbox_uncaptured" if "owner_mailbox" not in result else "owner_mailbox_capture_incomplete")
    unread = container(result, "unread_mailbox", dict, "retained_mailbox_malformed")
    owner_held, owner_whole = _exact_rows(container(captured_owner, "rows", list, "retained_mailbox_malformed"))
    unread_held, unread_whole = _exact_rows(container(unread, "rows", list, "retained_mailbox_malformed"))
    if not (owner_whole and unread_whole):
        gaps.append("retained_mailbox_row_malformed")
    unread_complete = ("unread_mailbox" not in result) or (unread.get("read_complete") is True)
    # A terminal capture outlives cleanup, but deferred history may have received later mail.
    return owner_held + unread_held + rows, drives, live_by_drive, owner_held, unread_held, unread_complete


def _chained_row(row: Any, text_key: str, source_key: str, sources: Optional[frozenset[str]], *,
                 later: bool) -> Tuple[Optional[dict], str]:
    """Copy a retained row, checking a later quiz answer against the accepted card saved with it."""
    if not (isinstance(row, dict) and isinstance(row.get(text_key), str)
            and all(isinstance(row.get(field, ""), str) for field in (source_key, "words", *ROW_IDS))):
        return None, "chained_owner_source_malformed"
    source = row.get(source_key, "")
    if sources is not None and source not in sources:
        return None, "owner_source_provenance_unknown"
    kept = dict(row)
    if "mail_kind" in kept and not (later and trusted_mail_kind(kept["mail_kind"], source=source)):
        kept.pop("mail_kind", None)
    if later and "card" in row:
        card, files = row["card"], row.get("attachments")
        if (not isinstance(card, dict) or not (row["content"].strip() or answer_evidence(files))  # a file alone answers
                or not row.get("quiz_id") or card.get("quiz_id") != row["quiz_id"]
                or (proven := start_answer_source(card, row)) is None):
            return None, "chained_owner_source_malformed"
        kept.update(accepted_answer_stamp(card))  # an exact card, not the delivery's timestamp
        if proven == OWNER_PRESS or source == OWNER_PRESS:
            kept["source"] = proven
    return (unrecorded_entry_input(kept) if later else kept), ""


def _peer_note_signature(source: Any) -> Dict[str, Any]:
    """A peer row keeps beside its text who wrote it, so a Continue's reader never meets 'task unknown': a program's note
    its recorded author (the host's own ``declared_author`` alone) and exact source address, to re-read the original
    there; another work's note its signature, the facts and the line its reader saw."""
    from ouroboros.note_signature import note_head
    note, origin = (source.get(key) if isinstance(source, dict) else None for key in ("agent_note", "sender_origin"))
    if not (author := declared_author(note, "author") if isinstance(note, dict) else {}):
        return {"sender_origin": dict(origin), "signed": note_head(source.get("source_task_id"), origin)} if (
            isinstance(origin, dict) and origin.get("form")) else {}
    ref = note.get("reply_reference") if isinstance(note.get("reply_reference"), dict) else {}
    reply = note.get("reply_address") or (ref.get("address") if ref.get("row_sha256") and not ref.get("unresolved") else "")
    return {"agent_note": {"author": author, "row_address": str(note.get("row_address") or ""),
                           **({"reply_address": reply} if isinstance(reply, str) and reply else {}),
                           **({"late_result": True} if note.get("late_result") is True or note.get("late_report_ref") else {})}}


def _fill_source(row: dict, *, mail_kind="", delivered=None, copied=None, stamp=None, twin=None, reply=None):
    """Complete a matched source from its mailbox or corpus twin without changing the quoted bytes."""
    if not row:
        return
    if isinstance(target := row.get("reply_to"), dict):
        from ouroboros.peer_letter_reply import complete_target

        row["reply_to"] = complete_target(target, twin.get("reply_to") if twin else reply)
    if stamp and not (row.get(ANSWER_SUBMISSION) and stamp.get(ANSWER_SUBMISSION) != row[ANSWER_SUBMISSION]):
        for key, value in stamp.items():
            row.setdefault(key, value)
    value = exact_twin_mail_kind(row, twin) if twin else mail_kind
    if not row.get("mail_kind") and (kind := trusted_mail_kind(value, source=row.get("source"))):
        row["mail_kind"] = kind
    if copied and not row.get("row_sha256") and not row.get(COPY_EVENT):  # a line listed it before COPY_EVENT existed
        row.update(copied)  # the event and the length of the same words, as ``same`` held (``copy_facts``)
    if delivered and not row.get("row_sha256") and "delivered" not in row and all(
            str(row.get(key) or "") in ("", str(delivered.get(key) or "")) for key in ("chat_id", "client_message_id")):
        row["delivered"] = dict(delivered)


def _retain_predecessor_mail(root: pathlib.Path, task_id: str, result: Dict[str, Any], drives: List[pathlib.Path],
                             rows: List[Dict[str, Any]], gaps: List[str], *, named: Any, keep: Any, reading: Any,
                             seen: Dict[str | tuple, Tuple[str, bool]], original_address: str, limits: list, accounts_by_root, confirmed_mail) -> tuple:
    """The predecessor's mailbox rows under the caller's identity rule (``named``): each owner row listed once (``keep``),
    its entry's time in ``ts`` as it always was (the bytes its successor's quotes are built on) and named for what it is,
    the mailbox's receipt (``received``); a repeat completes its matching source. Place attribution joins ``confirmed_mail``
    for the new render, outside those rows. Returns exact rows by id, our staged entries, quoted uploads and peer rows."""
    from ouroboros.chat_references import corpus_reply_target
    from ouroboros.presence_message_facts import forwarded_text

    exact, attached, quoted, peers = {}, [], [], []
    exact_seen, quoted_rows, agreed = set(), set(), {}
    for entry in rows:
        if any(not isinstance(entry.get(key, ""), str) for key in ("msg_id", "kind", "source_task_id")):
            gaps.append("owner_mailbox_row_malformed")
            continue
        msg_id, kind = entry.get("msg_id", ""), entry.get("kind") or "owner_text"
        if entry["_exact_row"] in exact_seen:
            continue
        if kind in OWNER_SOURCE_KINDS | {"task_message"} and not isinstance(entry.get("text") or "", str):
            gaps.append("owner_mailbox_row_malformed")  # the writer stores text; never str() a body
            continue
        exact_seen.add(entry["_exact_row"])
        if secret_outcome_block(entry) is not None:
            continue  # form outcomes remain recoverable task evidence, never fabricated owner words
        if kind == "quiz_answer" and not _quiz_answer_consumed_by_predecessor(root, task_id, result, drives, entry):
            continue  # unconsumed or elsewhere-routed answers stay solely with question_answers.deliver_answer
        if kind == "quiz_answer" and (entry.get("quiz_delivery") or {}).get("answer_snapshot"):
            entry = {**entry, "text": late_answer_owner_text(entry["quiz_delivery"]["answer_snapshot"])}
        if living := card_input(entry, root):
            entry = {**entry, "text": living["content"]}
        elif told := forwarded_text(entry):  # as the drain recorded it
            entry = {**entry, "text": told}
        files = kind in OWNER_SOURCE_KINDS and (entry.get("attachment_manifest") or "attachment_manifest_ref" in entry)
        if (same := named(msg_id, str(entry.get("text") or ""), kind in OWNER_SOURCE_KINDS,
                          living or None, mail=entry)) is not None:
            if same and files and msg_id not in exact:  # a message an earlier source carried: its files are still ours
                exact[msg_id] = entry["_exact_row"]
                attached.append(entry)
            if same and kind in OWNER_SOURCE_KINDS and msg_id:
                agreed.setdefault(msg_id, entry["_exact_row"])  # identity evidence even when there are no staged files
                copied = {} if living else copy_fields(entry)  # the event its source's hash proves, for a row listed before
                _fill_source(reading(msg_id)[0], mail_kind=mailbox_mail_kind(entry, living), copied=copied,
                             reply=entry.get("reply_reference"), stamp=accepted_answer_stamp(living, retained=True)
                             or accepted_answer_stamp((entry.get("quiz_delivery") or {}).get("answer_snapshot")))
            continue
        if msg_id:
            exact[msg_id] = entry["_exact_row"]  # a late answer's frame, or an earlier rendering, is proven against it
        if kind in OWNER_SOURCE_KINDS:
            row = {"source": living.get("source") if living else row_source(entry, "owner_quiz_answer" if kind == "quiz_answer" else "owner_mailbox"),
                   "content": str(entry.get("text") or ""), "msg_id": msg_id,
                   "ts": str(entry.get("ts") or ""), "exact_row": entry["_exact_row"],
                   **({"received": str(entry["ts"])} if entry.get("ts") else {}), **(living or {})}
            row.update({} if living else copy_fields(entry))
            if mail_kind := mailbox_mail_kind(entry, living, source=row["source"]):
                row["mail_kind"] = mail_kind
            read_reply = corpus_reply_target if entry.get("kind") == "owner_text" else reply_target
            if target := row.get("reply_to") or read_reply(root, entry.get("reply_reference")):
                row["reply_to"] = target
            keep(carded(row, entry, root), msg_id)  # a live delivery's card, or a late answer's snapshot, beside the words
            if files:
                attached.append(entry)  # the files that message attached, staged in this task's own store
        elif kind == "relay_entry" and not entry.get("host_carried"):  # a carried row is the tree's, not this corpus
            for item, quoted_files, fresh_kind in _relay_owner_inputs(root, entry, accounts_by_root):
                if fresh_kind and "mail_kind" not in item:
                    confirmed_mail.add((item["row_sha256"], item["content"]))
                limits.extend(item.get(AFTER_ANSWER, ()))  # the accepted relay can complete a previously kept answer
                identity, address = row_identity(item), item["msg_id"]
                if address not in seen and identity not in seen and address != original_address:
                    keep(item, identity, address)
                    seen[address] = seen[identity] = (item["content"], True)
                else:
                    _fill_source(reading(identity)[0], twin=item)
                if identity not in quoted_rows:
                    quoted_rows.add(identity)
                    quoted.extend(quoted_files)
        if kind in {"relay_entry", "task_message"} and not (entry.get("host_carried") or entry.get("work_reply")):
            peers.append({"msg_id": msg_id, "ts": str(entry.get("ts") or ""),
                          "source_task_id": str(entry.get("source_task_id") or ""),
                          "provenance": "independent_task" if kind == "relay_entry" else str(entry.get("provenance") or ""),
                          "text": str(entry.get("text") or ""), **_peer_note_signature(entry)})
    return {**agreed, **exact}, attached, quoted, peers


def owner_sources(drive_root: Any, result: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """The predecessor's owner sources, authored note pointer and peer context, apart.

    The opening is one recorded state: ``original``, frozen ``schedule``, drafted ``start``, ``wake``, ``api``, program
    ``note``, or a named gap. Only the producer can attest absence; non-owner openings seed no words. Unreadable or
    unrecognized sources stay gaps that refuse admission, never reconstructed or silently dropped owner text."""
    root = pathlib.Path(drive_root)
    gaps: List[str] = []

    def container(parent, key, kind, gap):
        value = parent.get(key, kind())
        if not isinstance(value, kind):
            gaps.append(gap)
            return kind()
        return value

    metadata = continued_answer_metadata(result, task_id, container(result, "metadata", dict, "owner_source_metadata_malformed"), gaps)
    continuation = {} if (api_admitted := "api_admission" in result) else container(metadata, "continuation", dict, "chained_owner_source_malformed")
    chained = container(continuation, "owner_sources", dict, "chained_owner_source_malformed")
    from ouroboros import peer_letter_reply
    from ouroboros.consciousness_authority import wake_cause
    from ouroboros.schedule_continuation import continuation_schedule, keep_schedule_text, scoped_owner_corpus
    from ouroboros.schedule_contract import SCOPED_EXCERPT_REFS
    schedule, frozen, schedule_text, schedule_place = continuation_schedule(result, task_id, chained, gaps)
    openings: Dict[str, Optional[Dict[str, Any]]] = dict.fromkeys(("start", "wake", "api", "note"))
    chained_kind = next((kind for kind in openings if chained.get(kind) is not None), "")
    origin_ref = {} if api_admitted else result.get("origin_message_ref", metadata.get("origin_message_ref", {}))
    origin_words = None if api_admitted else result.get("origin_message_text", metadata.get("origin_message_text"))
    original: Optional[Dict[str, Any]] = None
    if "owner_sources" in continuation and not ((schedule or chained_kind) and chained.get("original") is None):
        original = dict(container(chained, "original", dict, "chained_owner_source_malformed"))
    elif origin_ref or origin_words:
        original = _opening_message(root, origin_ref, origin_words, metadata)
    absent, aliases = not api_admitted and metadata.get("origin_message_absent") is True, {}
    if absent and isinstance(metadata.get("owner_corpus"), list):
        corpus, aliases = start_citations(metadata["owner_corpus"])
        metadata = {**metadata, "owner_corpus": corpus}
    if absent and (origin_ref or origin_words or metadata.get("origin_suppressed")):
        gaps.append("opening_owner_message_conflict")  # the producer never writes both
    snapshot = _bound_origin_snapshot(root, task_id, metadata, origin_ref, gaps)
    corpus, author = metadata.get("owner_corpus"), metadata.get("objective_author")
    carried_opening = isinstance(author, dict) and author.get("kind") in ("task", "continuation")
    selected = (corpus[0] if carried_opening and not schedule and (original or {}).get("origin_message_ref") == origin_ref
                and isinstance(corpus, list) and corpus else None)
    has_opening, original_address, opening_row = restore_original_opening(root, original, snapshot, selected=selected,
        held_messages=result.get("held_owner_messages"), carried_opening=carried_opening, accepted=metadata.get("reply_reference"))
    if not (schedule or has_opening):
        if chained_kind:  # a Continue of a Continue keeps the opening it was admitted on
            openings[chained_kind] = _retained_opening(chained_kind, chained[chained_kind], gaps)
        elif api_admitted:
            openings["api"] = accepted_api_opening(result, metadata, task_id, gaps)
        elif absent:
            if "opening_owner_message_conflict" not in gaps:
                openings["start"] = _drafted_start(root, result, task_id, metadata, gaps)
        elif wake_cause(metadata):
            openings["wake"] = _wake_opening(metadata, task_id, gaps)
        elif admission_note(result):
            openings["note"] = _agent_note_opening(root, result, task_id, gaps)
        else:
            gaps.append("original_owner_message_text")
    if original and (original.get("source") != "origin_message" or original.get("input_source") not in (None, OWNER_PRESS, OWNER_CARD_INPUT, OWNER_FORWARD, "owner_mailbox", "owner_quiz_answer", "origin_message") or
                     not isinstance(original.get("origin_message_ref", {}), dict)):
        gaps.append("original_owner_source_malformed")
    later, peers, confirmed = [], [], []  # owner inputs, peer words behind a reader, confirmed place words whole
    later_by_id: Dict[str | tuple, Tuple[Dict[str, Any], Optional[Dict[str, Any]]]] = {}  # displayed row and original comparison row
    # The start's answers keep their one identity: a corpus copy is the same message.
    seen: Dict[str | tuple, Tuple[str, bool]] = {identity: (row["content"], True) for row in (openings["start"] or {}).get("answers") or []
                                                for identity in (row["msg_id"], row_identity(row))}
    seen.update(aliases)
    opening_ref = raw_ref if isinstance(raw_ref := (original or {}).get("origin_message_ref"), dict) else {}
    if opening_ref.get("row_sha256") and has_opening:
        seen[row_identity(opening_ref)] = (original.get("words", original["content"]), True)
    exact: Dict[str, str] = {}  # this task's own exact rows by delivery key: the mailbox pass fills it after reading drives
    delivery_rows: Dict[str, str] = {}
    observe_form = legacy_form_receipt_check(gaps)

    def reading(identity, delivery=""):
        return later_by_id.get(identity) or (not isinstance(identity, tuple) and (
            later_by_id.get(delivery) or later_by_id.get(delivery_rows.get(identity, "")))) or ({}, None)

    def named(identity: str | tuple, words: str, owner: bool, corpus: Optional[Dict[str, Any]] = None, *,
              mail: Optional[Dict[str, Any]] = None, raw: Optional[Dict[str, Any]] = None, chained=False) -> Optional[bool]:
        """None on first sight, True on a compatible repeat, False and a gap on conflict. Compare the form data
        even when two notices have the same text. An exact mailbox line can verify an
        older reading of its card against the original row; that row is used for comparison only."""
        if owner and corpus is not None:
            observe_form(identity, corpus, mail, chained=chained)
        # A physical row may also have an independent mailbox delivery id. The
        # mailbox pass reads that carrier by its own id, including staged files.
        delivery = (corpus or {}).get("msg_id") if (corpus or {}).get("source") in {"owner_mailbox", OWNER_CARD_INPUT, OWNER_FORWARD, *CARD_ANSWER_SOURCES} else ""
        if (isinstance(identity, str) and delivery and not delivery.startswith("row:") and identity != delivery
                and delivery_rows.setdefault(delivery, identity) == identity):
            if delivery in seen:
                seen.setdefault(identity, seen[delivery])
            seen.setdefault(delivery, (words, owner))
            if delivery in exact:
                exact[identity] = exact[delivery]
        if isinstance(identity, str) and identity not in seen:
            identity = delivery_rows.get(identity, identity)
        if not identity or identity not in seen:
            if identity:
                seen[identity] = (words, owner)
            return None
        listed, before = reading(identity, delivery or "")
        same_words = seen[identity] == (words, owner)
        if corpus is not None and listed:
            incoming, prior = unrecorded_form_key(corpus), unrecorded_form_key(listed)
            if incoming != prior and (same_words or incoming is not None and prior is not None):
                gaps.append("owner_message_identity_conflict")
                return False
        if same_words:
            return True
        kept = listed if mail else corpus
        if (line := mail["_exact_row"] if mail else exact.get(identity)) and kept and seen[identity][1] == owner:
            twin = json.loads(line)
            recorded = (before if mail else raw) or kept
            if not mail and isinstance(twin.get("late_answer"), dict) or "words" not in kept and (
                    recorded_reading(twin, recorded, root) or not mail and renders_exactly(twin, kept["content"], drives, task_id)):
                return True
        gaps.append("owner_message_identity_conflict")
        return False

    def keep(item: Dict[str, Any], *ids: str | tuple, raw: Optional[Dict[str, Any]] = None) -> None:
        """Carry the projected row; keep its original only in the local identity comparison."""
        later.append(item)
        later_by_id.update(dict.fromkeys(filter(None, ids), (item, raw)))

    for gap in container(chained, "gaps", list, "chained_owner_source_malformed"):
        gaps.append(gap if isinstance(gap, str) and gap else "chained_owner_source_malformed")
    # Validate identities before deduplication: a dict comprehension would hide rivals.
    for key, target, text_key, source_key, sources in (
        ("later", later, "content", "source", CORPUS_OWNER_SOURCES | CARRIED_DOOR_SOURCES),
        ("confirmed_place", confirmed, "content", "source", CORPUS_PLACE_SOURCES),
        ("peer_context", peers, "text", "provenance", None),
    ):
        for raw in container(continuation if key == "peer_context" else chained, key, list,
                             "chained_owner_source_malformed"):
            row, gap = _chained_row(raw, text_key, source_key, sources, later=target is later)
            if gap:
                gaps.append(gap)
                continue
            identity = row_identity(row)
            if named(identity, row.get("words", row[text_key]), target is later, row, raw=raw, chained=True) is None:
                keep(row, identity, raw=raw) if target is later else target.append(row)
    quizzes = result.get("owner_quiz") if isinstance(result.get("owner_quiz"), dict) else {}

    def corpus_pass(rows: List[Any], malformed: str, *, carried: bool = False) -> None:
        """Read a recorded corpus under the same row and delivery comparison as a chained record. The run's first
        text is the original's projection; a door row the start carried by value (``carried``) is my human's words
        unless it repeats that original. A task's words are context; an unknown label is never promoted to owner text."""
        texts = {True: {row.get("words", row["content"]) for row in later} | {str((original or {}).get("content") or "")},
                 False: {row["text"] for row in peers}}
        for index, row in enumerate(rows):
            # The recorder writes a non-empty text body, a source label, string ids and, beside a rendering, its words.
            if not (isinstance(row, dict) and isinstance(row.get("content"), str)
                    and (row["content"].strip() or row.get("attachments") and row.get("source") in CARRIED_DOOR_SOURCES | CORPUS_OWNER_SOURCES)
                    and all(isinstance(row.get(key, ""), str) for key in ("source", "words", *ROW_IDS))):
                gaps.append(malformed)
                continue
            msg_id, source, text = str(row.get("msg_id") or ""), str(row.get("source") or ""), row["content"]
            words = row.get("words", text)  # the exact text a rendered row was delivered as; the rendering stays
            client = str(row.get("client_message_id") or "")
            if source in CORPUS_SCHEDULE_SOURCES:  # the assignment's text, carried whole beside the words, never theirs
                keep_schedule_text(schedule_text, row)
                continue
            if source not in CORPUS_INITIAL_SOURCES | CORPUS_OWNER_SOURCES | CORPUS_TASK_SOURCES | CORPUS_PLACE_SOURCES:
                gaps.append("owner_source_provenance_unknown")  # never promoted to owner text
                continue
            mail_kind = trusted_mail_kind(row.get("mail_kind"), source=source)
            door = source in CARRIED_DOOR_SOURCES and (carried or row.get("carried") or bool(client) or msg_id.startswith("row:"))
            if door and original is not None:  # a carried copy of the original's own message is that message
                door = not same_opening(row, opening_ref, original_address, original, words, index)
            # A typed form or answer may itself be the opening, but only under the opening's retained identity.
            form = isinstance(row.get("reply_to"), dict) and row["reply_to"].get("card_id")
            opening = bool(original and opening_ref and (source in CARD_ANSWER_SOURCES | {OWNER_CARD_INPUT, OWNER_FORWARD} or form)
                           and same_opening(row, opening_ref, original_address, original, words, index, typed=True))
            if opening and original.get("quiz_id") and not has_living_card(original):
                continue  # the opening's exact quiz match was already checked, not just its corpus address
            if source in CORPUS_INITIAL_SOURCES and not door or opening:
                form = opening_form_fields(original, {**row, "content": words}) if opening else None
                if form is not None:
                    original.update(form)
                    mail_kind = trusted_mail_kind(mail_kind, source=original.get("input_source"))
                elif original is not None and isinstance(row.get("reply_to"), dict):
                    original.setdefault("reply_to", row["reply_to"])
                    _fill_source(original, reply=row["reply_to"])  # a letter's captured words, for its own address only
                if opening and original is not None:
                    if form is None and original.get("input_source") == OWNER_CARD_INPUT and source != OWNER_CARD_INPUT:
                        original.update(input_source=source, words=words,
                                        **({"reply_to": row["reply_to"]} if row.get("reply_to") else {}))
                    elif form is None:
                        if source in (OWNER_PRESS, OWNER_CARD_INPUT, OWNER_FORWARD, "owner_mailbox", "owner_quiz_answer"):
                            original.setdefault("input_source", source)
                        original.setdefault("words", words)
                    for key in (*ROW_IDS, *(accepted_answer_stamp(row, retained=True) if form is None else {}), "basis", "cited"):
                        if key in ("basis", "cited") and original.get("input_source") == OWNER_CARD_INPUT:
                            original.pop(key, None)
                        elif row.get(key):
                            original.setdefault(key, row[key])
                    if mail_kind:
                        original.setdefault("mail_kind", mail_kind)
                continue
            owner = source in CORPUS_OWNER_SOURCES or door
            raw = row
            if owner:
                row = unrecorded_entry_input(row)
                source, text = row["source"], row["content"]
                words = row.get("words", text)
                mail_kind = trusted_mail_kind(row.get("mail_kind"), source=source)
            identity = row_identity(row)
            if (same := named(identity, words, owner, row, raw=raw)) is not None or not identity and words in texts[owner] and not door:
                if same and owner:
                    # Show the verified delivery beside its listed twin, or supply the copy event this pass proved.
                    _fill_source(reading(identity, msg_id)[0], stamp=accepted_answer_stamp(row, retained=True),
                                 delivered={key: row[key] for key in DELIVERED_KEYS if row.get(key)} if row.get("row_sha256") else None,
                                 copied=copy_facts(row) if not row.get("row_sha256") and row.get(COPY_EVENT) else None, twin=row)
                continue
            if not isinstance(identity, tuple):
                texts[owner].add(words)
            if owner:
                ids = {key: row[key] for key in (*ROW_IDS[1:], COPY_EVENT, COPY_WORDS, ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, "ts", "received", "sent_at", "edited_at", "reply_to", "attachments", "carried", "delivered") if row.get(key)}
                # An answer to the predecessor's own card reads that card from its own record.
                card = (answered_card(quizzes.get(ids.get("quiz_id", "")), text)
                        if source in CARD_ANSWER_SOURCES and ids.get("source_task_id") == task_id else None)
                keep({"source": source, "content": text, "msg_id": msg_id, **ids,
                      **({"mail_kind": mail_kind} if mail_kind else {}),
                      **({"card": card, **accepted_answer_stamp(card)} if card else {}), **({"words": words} if "words" in row else {})}, identity, raw=raw)
            elif source in CORPUS_PLACE_SOURCES:  # carried whole: its ids, provider identity, times and reply target
                confirmed.append({"source": source, "content": text, "msg_id": msg_id,
                                  **{key: row[key] for key in (*PLACE_ROW_FACTS, "chat_id", "client_message_id", "row_sha256")
                                     if row.get(key)},
                                  **({"reply_to": row["reply_to"]} if isinstance(row.get("reply_to"), dict) else {})})
            elif source in CORPUS_TASK_SOURCES:
                peers.append({"msg_id": msg_id, "ts": "", "source_task_id": str(row.get("source_task_id") or ""),
                              "provenance": source, "text": text,
                              **({"relayed_from_task_id": str(row["relayed_from_task_id"])}
                                 if row.get("relayed_from_task_id") else {}), **_peer_note_signature(row)})

    # The start's own corpus (``metadata.owner_corpus``, which the producer persisted) keeps
    # the owner words this root began with even when no terminal corpus was captured.
    started, scope = scoped_owner_corpus(frozen, chained, container(metadata, "owner_corpus", list, "start_owner_corpus_malformed"))
    if scope is None:
        gaps.append("schedule_source_malformed")
    corpus_pass(with_cited_events(started, continuation_line(root, metadata)),
                "start_owner_corpus_row_malformed", carried=True)
    rows, drives, live_by_drive, owner_held, unread_held, unread_complete = _predecessor_mail(
        root, task_id, result, container, gaps)
    limits, accounts_by_root, confirmed_mail = [], {}, set()
    mailed, attached, quoted, mail_peers = _retain_predecessor_mail(
        root, task_id, result, drives, rows, gaps, named=named, keep=keep, reading=reading, seen=seen,
        original_address=original_address, limits=limits, accounts_by_root=accounts_by_root, confirmed_mail=confirmed_mail)
    exact.update(mailed)
    peers += mail_peers
    base_relays = result["open_relays"] if "open_relays" in result else chained.get("open_relays", {})
    from ouroboros.owner_held_state import merge_rows, place_clock
    from ouroboros.work_reply import unread_work_replies
    unread_relays, unread_held_rows = unread_work_replies(
        root, task_id, live_by_drive, unread_held, owner_rows=owner_held,
        unread_complete=unread_complete, open_relays=base_relays, gaps=gaps)
    # Recapture missing rows under the same identity rules. Exact mail outranks its presentation; the chat
    # row a delivered copy verified appears beside it (delivered), never in place of its identity.
    captured = captured_owner_corpus(result, container, gaps)
    corpus_pass(captured, "retained_owner_corpus_row_malformed")
    accepted = metadata.get("reply_reference")
    if original and not opening_row and isinstance(accepted, dict) and peer_letter_reply.is_key(accepted.get("address")):
        # No chat row names the letter part these words answer. The sender's own retained selection proves the accepted
        # words; else this opening's corpus twin must name that part. A gap refuses, never drops or swaps what they answer.
        chosen = metadata.get("reply_to") if isinstance(metadata.get("reply_to"), dict) else None
        _fill_source(original, reply=accepted)
        if chosen and peer_letter_reply.captured(accepted) and peer_letter_reply.same_selection(accepted, chosen):
            original["reply_to"] = peer_letter_reply.target(None, accepted)
        elif not peer_letter_reply.same_selection(original.get("reply_to"), chosen or accepted):
            gaps.append("original_owner_reply_unverified")
    limits.extend(waiting_answer_context(metadata, started, captured))
    if start := openings["start"]:  # even a bare duplicate keeps the verified answer's restrictions
        openings["start"] = {**start, "answers": [with_answer_limits(row, limits) for row in start.get("answers") or []]}
    original, later = with_answer_limits(original, limits), [with_answer_limits(row, limits) for row in later]
    export = next((str(row["path"]) for row in result.get("artifacts") or [] if isinstance(row, dict)
                   and row.get("kind") == "memory_export" and pathlib.Path(str(row.get("path") or "")).is_file()), "")
    from ouroboros.task_custody import task_artifact_stores
    readable = (*(drive / "task_drives" / task_id for drive in drives), *task_artifact_stores(root, task_id))
    held = merge_rows(container(chained, "held_owner_messages", dict, "chained_owner_source_malformed"), unread_held_rows)
    held = merge_rows(held, container(result, "held_owner_messages", dict, "retained_owner_corpus_malformed"))
    return {"original": original and {**original, **place_clock(opening_row or {})}, "schedule": schedule, **openings, "later": later,
            "peer_context": peers, "confirmed_place": confirmed, "schedule_text": schedule_text, "schedule_place": schedule_place,
            **({SCOPED_EXCERPT_REFS: scope} if scope else {}),
            "gaps": list(dict.fromkeys(gaps)), "drives": drives, "memory_export": export,
            "open_relays": {**unread_relays, **(base_relays if isinstance(base_relays, dict) else {})},
            "held_owner_messages": held, **continuation_place_attribution(held, root, accounts_by_root, confirmed_mail, opening_row,
                                                                         metadata, origin_ref),
            "attached": attached, "quoted": quoted + _answer_inputs(root, task_id, quizzes, later, exact),
            "readable": ", ".join(str(path) for path in readable if path.is_dir()),
            "predecessor_note": {"task_id": task_id, "reader": "get_task_result",
                                 "kind": "predecessor_authored_note"}}


def _answer_inputs(root: pathlib.Path, task_id: str, quizzes: Dict[str, Any], later: List[Dict[str, Any]],
                   letters: Dict[str, str]) -> List[Dict[str, Any]]:
    """The stored uploads of the card answers this work read whose letter (and its staged copy) is gone: taken from
    the winner's own record (this work's card, or one whose delivery names this work as its reader), each matched to
    the corpus row by upload id and digest. A ref only the corpus row names, or a file never received, stages nothing."""
    from ouroboros.owner_source import answered_quiz_block

    found = []
    for row in later:
        asker, quiz_id = str(row.get("source_task_id") or ""), str(row.get("quiz_id") or "")
        if (row.get("source") not in CARD_ANSWER_SOURCES or row.get("msg_id") in letters
                or not (asker and quiz_id and row.get("attachments"))):
            continue
        if asker == task_id:  # its own card: the row carries that card only when its record has these words
            block = quizzes.get(quiz_id) if row.get("card") else None
        else:
            block = answered_quiz_block(root, asker, quiz_id)
            if (block.get("delivery") or {}).get("recipient_task_id") != task_id:
                continue
        carried = {(ref.get("upload"), ref.get("sha256")) for ref in stored_refs(row["attachments"])}
        found += [ref for ref in answer_evidence((block or {}).get("attachments"))
                  if not ref.get("unavailable") and (ref.get("upload"), ref.get("sha256")) in carried]
    return found


def _opening_message(root, ref, text, metadata: dict) -> dict:
    """Rebuild the opening from its own producer facts, including a submitted form or an answered quiz."""
    original = {"source": "origin_message", "content": text, "origin_message_ref": ref}
    if submitted := card_input(metadata, root, "origin_message"):
        original.update(words=submitted["content"],
                        **({"input_source": submitted["source"]} if submitted["source"] != "origin_message" else {}),
                        **({"mail_kind": mail_kind} if (mail_kind := opening_card_mail_kind(submitted)) else {}),
                        **{k: submitted[k] for k in OPENING_ANSWER_FIELDS if k in submitted})
    return original


def _relay_owner_inputs(root, entry: dict, accounts_by_root):
    """Yield the retained inputs, their uploads and their kind for this render, verified against each source store."""
    from ouroboros.chat_references import corpus_reply_target
    from ouroboros.owner_held_state import owner_row_identity, place_clock
    from ouroboros.owner_relay import input_text, origin_files, row_attachments
    from ouroboros.tools.vision_media_recipient import row_admitted_to
    from ouroboros.work_reply import verified_relay_rows
    for _index, row, source_root, address in verified_relay_rows(root, entry, accounts_by_root):
        item = (living := card_input(row, source_root)) or carried_form_reading(row)
        if row.get("corpus_answer") and not row.get("card_press") and item.get("reply_to"):
            item["reply_to"] = card_reference_view(item["reply_to"])
        if not item:
            carried = row.get("corpus_answer") or {}  # a rebuilt quote's card, rejoined by its address
            target = card_reference_view(carried.get("reply_to") or {}) or corpus_reply_target(
                source_root, row.get("reply_to"), held=row.get("_owner_reply_target"))
            item = {"source": row_source(row, "owner_mailbox", source_root), "content": input_text(row),
                    **{k: carried[k] for k in ("source_task_id", "quiz_id") if carried.get(k)},
                    **({"reply_to": target} if target else {})}
        files = [{**ref, **row_admitted_to(row), "_owner_source_root": str(source_root)} for ref in row_attachments(row, source_root)]
        ids = {"msg_id": address, "ts": row.get("ts") or "", **place_clock(row), "row_sha256": owner_row_identity(row)["row_sha256"],
               **({"mail_kind": kind} if (kind := verified_chat_mail_kind(row, item["source"], living)) else {}),
               **({"attachments": refs} if (refs := origin_files({**row, "_owner_source_root": source_root}, root)) else {})}
        yield (with_answer_limits(carded({**item, **ids}, row, source_root), row.get(AFTER_ANSWER)), files,
               kind or verified_chat_mail_kind(row, item["source"], living, current_place=True))


def continuation_room(drive_root: Any, predecessor_task_id: str, result: Dict[str, Any]) -> Dict[str, Any]:
    """A strict binding outranks admission, including while the result's Project write is pending."""
    from ouroboros.projects_registry import project_binding_for_task
    from ouroboros.task_finalization import moved_presence_quota_project

    bound = project_binding_for_task(drive_root, predecessor_task_id, strict=True)
    if moved := moved_presence_quota_project(result):
        if not bound or bound.get("origin_bound") or moved != {
            "project_id": bound.get("project_id"), "chat_id": bound.get("project_chat_id"),
        }:
            raise ValueError("Moved Presence Project binding no longer matches the refused attempt")
    if not bound:
        return {"chat_id": result.get("chat_id"), "project_id": str(result.get("project_id") or "")}
    chat = bound.get("project_chat_id")
    if type(chat) is not int or chat <= 0:
        raise ValueError("Project binding is unavailable")
    return {"chat_id": chat, "project_id": bound["project_id"]}


def carried_execution_fields(binding: Dict[str, Any]) -> Dict[str, Any]:
    """A successor carries the work's closed budget even when continued before its first attempt."""
    if "execution_timeout_sec" not in binding:
        return {}
    from ouroboros.model_wait import execution_opening

    return {"execution_timeout_sec": binding["execution_timeout_sec"],
            **execution_opening(binding, binding["execution_consumed_sec"])}


def owner_corpus_rows(sources: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The successor's seeded owner corpus (``_initialize_owner_directives``): exact words with their typed ids, reply
    targets and a rendering's ``words``, the start's answers first; an answered card rides beside its answer as its reply target."""
    rows: List[Dict[str, Any]] = []
    original = sources.get("original") if isinstance(sources.get("original"), dict) else {}
    start = sources.get("start") if isinstance(sources.get("start"), dict) else {}
    ref = original.get("origin_message_ref") or {}
    opening = {**{key: str(ref[key]) for key in ("chat_id", "client_message_id", "ts", "row_sha256") if ref.get(key)},
               **original, "content": original.get("words", original.get("content")),
               "source": original.get("input_source", "origin_message")}
    for row in [opening, *(start.get("answers") or []), *(sources.get("later") or [])]:
        if (isinstance(row, dict) and (str(row.get("content") or "").strip() or row.get("attachments"))
                and not unconfirmed_words(row, sources.get("unconfirmed_place_rows", ()))):
            row = unrecorded_entry_input(row)
            card = continued_card_reply(row)
            source = row.get("source") or "owner_mailbox"
            mail_kind = trusted_mail_kind(row.get("mail_kind"), source=source)
            rows.append({"source": source, "content": row["content"],  # a card wins
                         **{key: row[key] for key in (*ROW_IDS, COPY_EVENT, COPY_WORDS, ANSWER_ACCEPTED_AT, ANSWER_SUBMISSION, "ts", "received", "sent_at", "edited_at", "reply_to", "attachments", "carried", "basis", "cited", "delivered", "pressed", AFTER_ANSWER) if row.get(key)},
                         **({"mail_kind": mail_kind} if mail_kind else {}),
                         **({"reply_to": card, **accepted_answer_stamp(row.get("card"))} if card else {}),
                         **{key: row[key] for key in ("words",) if key in row}})  # exact, even empty
    # Schedule text under its supplier and confirmed-place provenance ride beside owner words, outside owner sources.
    for field, source, keys in (("schedule_text", SCHEDULE_TEXT, SCHEDULE_ITEM_IDS),
                                ("confirmed_place", "place_confirmed", ("msg_id", *PLACE_ROW_FACTS, "reply_to"))):
        for row in sources.get(field) or []:
            if isinstance(row, dict) and str(row.get("content") or "").strip():
                rows.append({"source": source, "content": row["content"],
                             **{key: row[key] for key in keys if row.get(key)}})
    return rows


def _later_time(row: Dict[str, Any]) -> str:
    """A later row's delivery stamp, and the separate decision time if verified."""
    delivered = row.get("delivered") if isinstance(row.get("delivered"), dict) else {}
    received, verified = str(row.get("received") or ""), str(row.get("edited_at") or row.get("sent_at") or delivered.get("ts") or "")
    delivery = (f"{verified} (received {received})" if verified else f"received {received}") if received else str(row.get("ts") or "")
    accepted = accepted_answer_stamp(row, retained=True).get(ANSWER_ACCEPTED_AT)
    return f"answer accepted {accepted}" + (f" · {delivery}" if delivery else "") if accepted else delivery


def recorded_system_checkout(result: Dict[str, Any]) -> Dict[str, str]:
    """The predecessor's recorded system-checkout observations, each dated by its own capture.

    The only per-task fact is the mutation baseline's ``system_repo`` surface: ``rev-parse HEAD`` at its
    ``captured_at``. The task's own attributed commit or an accepted fast-forward re-anchors it (new SHA, new time),
    so it is an observation at that moment — never the task's start, the code its process imported, or the checkout
    now. A retained terminal snapshot of the same surface is a second dated observation; a body candidate's row
    (``candidate``) is not the checkout (its base may be the copy's creation, not HEAD then). Nothing recorded: ``{}``.
    """
    evidence = result.get("mutation_evidence") if isinstance(result.get("mutation_evidence"), dict) else {}
    baseline = evidence.get("baseline") if isinstance(evidence.get("baseline"), dict) else {}
    surface = next((row for row in baseline.get("surfaces") or [] if isinstance(row, dict)
                    and row.get("surface_type") == "system_repo" and isinstance(row.get("git"), dict)
                    and row["git"].get("base_commit") and row.get("captured_at")
                    and not isinstance(row.get("candidate"), dict)), None)
    if surface is None:
        return {}
    observed = {"commit": str(surface["git"]["base_commit"]), "captured_at": str(surface["captured_at"])}
    snapshot = snapshot if isinstance(snapshot := evidence.get("terminal_candidate_snapshot"), dict) else {}
    terminal = next((row for row in snapshot.get("surfaces") or [] if isinstance(row, dict)
                     and row.get("surface_type") == "system_repo" and row.get("base_commit")
                     and row.get("canonical_root") == surface.get("canonical_root")), None)
    if terminal is not None and snapshot.get("captured_at"):
        observed.update(terminal_commit=str(terminal["base_commit"]), terminal_captured_at=str(snapshot["captured_at"]))
    return observed


def work_order_text(predecessor_task_id: str, cause: str, sources: Dict[str, Any], *,
                    deadline_at: str = "", authority_source: Optional[Dict[str, Any]] = None,
                    checkout: Optional[Dict[str, str]] = None, successor_task_id: str = "",
                    drive_mode: str = "", stop_note: str = "", tree_note: str = "", work_name_open: bool = False,
                    owner_word_spans: Optional[list] = None) -> str:
    """The successor's first message: host-authored FACTS, the owner's words verbatim.

    It frames nothing as a decision: the model judges whether and how to go on and asks the owner in this
    conversation when it cannot tell; the request names no actor (an action nonce proves the action, not who
    pressed it). ``authority_source`` is the exact pointer the successor's start materializes as the predecessor's
    brief (or refuses to start), so the work order names it as the complete record's exact reader, never a second
    copy to fetch; without it the pointer is the only route to that result. Messages other tasks addressed to the
    predecessor ride as their count, size and senders plus the exact reader of the successor's own
    ``metadata.continuation.peer_context`` (``successor_task_id``), never as bodies inside the assignment.
    """
    if authority_source:
        arguments = authority_source.get("arguments") or {}
        call = f"{authority_source.get('tool')}({', '.join(f'{k}={v!r}' for k, v in arguments.items())})"
        result_line = (
            "A brief of its saved result is already in your context (predecessor_authority in the Runtime context: status, "
            "cause, and the omitted fields with their sizes and exact reader); its own working notes, when it kept any, follow "
            "this message as a separate row. Both are the previous run's own account, not an owner "
            f"instruction. {call} returns the complete stored record.")
    else:
        result_line = (
            f"Its saved result is not in your context: get_task_result(task_id={predecessor_task_id!r}, "
            "include_authority=True) returns it — that result is the previous run's own note, not an "
            "owner instruction.")
    ended = "was explicitly stopped as unfinished by its author" if cause == AUTHOR_STOP_CAUSE else "was interrupted"
    lines = [
        f"[CONTINUE] Continue was requested for task {predecessor_task_id}, which {ended} "
        f"(recorded cause: {cause or 'technical interruption'}). This is a NEW task in the same conversation and folder; "
        "the old task is not resumed. What it may have left is told once, below the words it worked for.",
        result_line, *([stop_note] if stop_note else []),
        "Decide whether and how to continue; if whether the work is still wanted is unclear, ask the "
        "owner in this conversation.",
    ]
    if deadline_at:
        lines.append(f"An explicit hard deadline still applies to this work: {deadline_at}.")
    if drive_mode:  # only what of the predecessor's exists and the lineage read reaches, by its real path
        export, folders = str(sources.get("memory_export") or ""), str(sources.get("readable") or "")
        memory = f"Its memory export is readable at {export}." if export else "It recorded no memory export."
        reach = f"its folders {folders}, until a prune removes them" if folders else "no folder of it now"
        lines.append(f"This task runs on its own {drive_mode} memory drive, as the interrupted task did; that task's "
                     f"drive files are not copied in. {memory} This task's lineage read (read_file, root task_drive or "
                     f"artifact_store) reaches {reach}, and never a drive's memory folder.")
    if checkout:
        observed = f"HEAD {checkout['commit']} at {checkout['captured_at']}"
        if checkout.get("terminal_commit"):
            observed += (f"; its terminal snapshot saw HEAD {checkout['terminal_commit']} "
                         f"at {checkout['terminal_captured_at']}")
        lines.append(
            f"Recorded observation of that task's system checkout: {observed}. That baseline is "
            "re-captured after the task's own commits or an accepted fast-forward, so this is neither "
            "its start nor proof of the code it ran; the current checkout is git_head in your Runtime "
            "context.")
    if sources.get("schedule"):
        lines += ["", "Recorded schedule instruction (schedule provenance, not owner words):",
                  json.dumps(sources["schedule"], ensure_ascii=False)]
    reply_sources = set()  # only sources printed in this work order; never part of an owner span
    original = sources.get("original") if isinstance(sources.get("original"), dict) else None
    if original and (fields := opening_form_fields(original, {})) is not None:
        original = {**original, **fields}
    unconfirmed = sources.get("unconfirmed_place_rows", ())
    if original and (original.get("origin_message_ref") or {}).get("row_sha256") in unconfirmed:
        lines += ["", "Recorded opening from a place (owner account unconfirmed):", str(original.get("words", original["content"]))]
    elif original and (str(original.get("content") or "").strip() or original.get("input_source") == OWNER_FORWARD):
        wording = original.get("words", original["content"])
        if original.get("input_source") == OWNER_PRESS:
            lines += ["", press_record(wording, original.get("source_task_id"), who="the owner", card=original)]
        elif original.get("input_source") in (OWNER_CARD_INPUT, OWNER_FORWARD):  # the host's own line says what it is
            lines += ["", wording]
        else:
            lines += ["", "Owner's original instruction (verbatim):", str(wording)]
            remember_span(owner_word_spans, lines, {**(original.get("origin_message_ref") or {}), **original}, wording)
    elif original and original.get("content") == "":
        lines += ["", "The owner opened this work with a file and wrote no words."]
    if original:
        lines.extend(submission_evidence_lines(original, opening=True, reply_sources=reply_sources))
        if accepted := accepted_answer_stamp(original, retained=True).get(ANSWER_ACCEPTED_AT):
            lines.append(f"[Host record: opening answer accepted {accepted}.]")
        if limits := answer_limits_text(original):
            lines.extend(("", limits))
    start = sources.get("start") if isinstance(sources.get("start"), dict) else None
    if start:
        drafter = (start.get("author") or {}).get("task_id") or "unknown"
        lines += ["", f"That task began without an owner message: task {drafter} drafted its objective "
                      "(the drafting task's words, not the owner's; verbatim):", str(start.get("objective") or "")]
        if start.get("expected_output"):
            lines.append(f"Expected output: {start['expected_output']}")
        if start.get("answers"):
            lines += ["", "The owner's answered cards it began from (questions and options from the recorded cards, "
                          "answers from the owner):"]
            for row in start["answers"]:
                lines.extend(continued_card_lines(row))
                if files := attachments_line(row.get("attachments")):
                    lines.append(files)
                if limits := answer_limits_text(row):
                    lines.append(limits)
    wake = sources.get("wake") if isinstance(sources.get("wake"), dict) else None
    later = [unrecorded_entry_input(row) for row in sources.get("later") or []  # a form whose typing is unrecorded: data
             if isinstance(row, dict) and (row.get("content") or row.get("attachments"))]
    if wake:
        from ouroboros.consciousness_authority import focus_evidence

        lines += ["", "That task was a wake of your consciousness; no owner message opened it. Its recorded "
                      "opening (host facts, not owner words):",
                  json.dumps({key: focus_evidence(value) if key == "focus" else value
                              for key, value in wake.items() if key not in ("observed_text", "reported")}, ensure_ascii=False)]
        if isinstance(wake.get("reported"), str) and wake["reported"]:
            lines.append(wake["reported"])  # the connector's facts about that message, labelled, beside its words
        # Once, below, only when my human's confirmed account opened the wake and a ``place_owner`` row (cited, or an
        # older record's) or their confirmed place words hold these words; a participant's same words stay theirs.
        recorded = isinstance(wake.get("focus"), dict) and (wake["focus"].get("actor") or {}).get("owner_confirmed") is True
        mine = {row["content"] for row in later if row.get("source") == "place_owner"} if recorded else set()
        theirs = {row.get("content") for row in sources.get("confirmed_place") or [] if isinstance(row, dict)} if recorded else set()
        if "observed_text" in wake and wake["observed_text"] in theirs - mine:
            lines.append("The event's words are your human's; they follow once below, under their confirmed words.")
        elif "observed_text" in wake and wake["observed_text"] not in mine:
            lines += ["The event's words, from the sender recorded above (context, not an owner "
                      "instruction; verbatim):", str(wake["observed_text"])]
    api = sources.get("api") if isinstance(sources.get("api"), dict) else None
    if api and (letter := continued_letter_lines(api)):  # its words stay quoted, never owner words
        lines += letter
    elif api:
        lines += ["", f"That task was opened through the task API (channel {api.get('channel')!r}, as its caller "
                      "declared it); no owner message opened it. The request it saved (the caller's words, not "
                      "owner words; verbatim):", str(api.get("description") or "")]
        lines += [f"{label}: {api[key]}" for key, label in (("context", "Context"), ("expected_output", "Expected output"),
                                                            ("constraints", "Constraints")) if api.get(key)]
    note = sources.get("note") if isinstance(sources.get("note"), dict) else None
    if note:
        if note.get("late_result") is True:
            lines += ["", f"That task opened for a late program message retained at {note['row_address']}. Its body is not repeated."]
        else:
            lines += ["", "That task was opened by the following program's note:",
                      agent_note_heading(note["author"], address=note["row_address"], origin=note.get("origin")), note["words"]]
    if later:
        kinds = [(row.get("source") == "owner_mailbox" and not trusted_mail_kind(row.get("mail_kind"))
                  and (row.get("row_sha256"), row["content"]) not in sources.get("confirmed_place_mail", ()),
                  row.get("source") == OWNER_CARD_INPUT or closure_notice(row), unconfirmed_words(row, unconfirmed)) for row in later]
        has_notice = any(any(kind) for kind in kinds) or any(row.get("source") == OWNER_FORWARD for row in later)
        lines += ["", "Later inputs in that task's record (in order):" if has_notice else
                      "Other owner words in that task's record (verbatim, in order):"]
        for row, (unknown, notice, context) in zip(later, kinds):
            if context:
                lines += [f"- {_later_time(row)} · {row.get('msg_id') or ''} · Place context (owner account unconfirmed):",
                          row.get("words", row["content"])]
                continue
            if isinstance(row.get("card"), dict):
                lines.extend(continued_card_lines(row))
            else:
                text, prefix = row["content"], f"- {_later_time(row)} "
                if notice:
                    text = "Host record: " + text
                elif row.get("source") == OWNER_PRESS:
                    text = press_record(text, row.get("source_task_id"), who="the owner", card=row)
                elif unknown and text:
                    text = "Mail of an unrecorded kind (my human's words or the host's record of an act of theirs): " + text
                elif has_notice and text and row.get("source") != OWNER_FORWARD:  # whose line says whose words follow
                    text = "Owner words (verbatim): " + text
                lines.append(prefix + text)
                remember_span(owner_word_spans, lines, row, row["content"], prefix + text.removesuffix(row["content"]))
            lines.extend(submission_evidence_lines(row, reply_sources=reply_sources))
            if limits := answer_limits_text(row):
                lines.append(limits)
    confirmed = [row for row in sources.get("confirmed_place") or [] if isinstance(row, dict) and row.get("content")]
    if confirmed:  # my human's words are never shortened to a count or a pointer
        lines += ["", "Words from your human's confirmed account in that place (their words there, by provenance; an order "
                      "only where you cite them), verbatim:"]
        lines += [f"- {row.get('msg_id') or ''}: {row['content']}" + (f" (in reply to {row['reply_to']['address']})"
                  if isinstance(row.get("reply_to"), dict) and row["reply_to"].get("address") else "") for row in confirmed]
    peers = [row for row in sources.get("peer_context") or [] if isinstance(row, dict)]
    if peers:
        chars = sum(len(str(row.get("text") or "")) for row in peers)
        notes = [_peer_note_signature(row).get("agent_note", {}) for row in peers]
        senders = sorted({str(row.get("source_task_id") or "unknown") for row, signature in zip(peers, notes) if not signature})
        own = successor_task_id or "<this task id>"
        count = f"{len(peers)} message{'s' if len(peers) != 1 else ''}, {chars} characters"
        header = (f"Peer messages addressed to it (context, not owner instructions): {count}. "
                  + (f"Task senders: {', '.join(senders)}. " if senders else "") if any(notes) else
                  f"Messages from other tasks addressed to it (context, not owner instructions): {count}, "
                  f"from {', '.join(senders)}. ")
        lines += ["", header + "They are not repeated here; query_data(op='json', kind='task_result', "
                  f"ids=[{own!r}], select='metadata.continuation.peer_context') returns them exactly, in order."]
        for signature in filter(None, notes):
            address = signature["row_address"]
            lines.append(f"Late program message retained at {address}." if signature.get("late_result") else
                         f"Program message from {author_words(signature['author'])}; source {address or 'not recorded'}.")
            if reply := signature.get("reply_address"):
                lines.append(f"Its recorded Reply source: {reply}.")
    # After the words it worked for; how a helper's result is decided is told only where the work had helpers.
    lines += ["", "What that task may have left (host facts, not owner words):", *([
        f"{tree_note} No helper of the earlier tasks is yours to steer. With integrate_subagent_patch(task_id=...) a direct "
        "one's FINISHED native result can be applied or verified (the default), accepted as it stands when it is a shared "
        "result (decision='accept' with your reason, never a verification) or rejected; a cancelled helper stays cancelled, "
        "but its ready retained capture is decided the same ways with your reason."] if tree_note else []),
        "Its stopped delegated runs other than plans, if any, are yours to continue with delegate_start(subagent_id=..., "
        "continue_from=<run_id>, prompt=...) instead of redoing them.",
        "Continue cancels no follow-up it scheduled and releases no hold: a held one does not fire until it is restored "
        "(manage_schedules(action='list') shows them). Original money and hard deadlines still apply to related work."]
    if work_name_open:
        lines += ["", "This work has no subject name of its own yet. With your first update_focus, also pass work_name: "
                      "a short name for what the work is about that stays as it continues, not its status; the "
                      "tool's answer says whether it was taken."]
    text = "\n".join(lines)
    if owner_word_spans is not None:
        finish_spans(owner_word_spans, lines, text)
    return text


def claim_on_predecessor(drive_root: Any, predecessor_task_id: str, nonce: str, binding: Dict[str, Any],
                         *, declared_by: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], bool]:
    """Bind before effects. Return (claim, created), replaying the recorded claim for its nonce.

    Another nonce raises ``ValueError("already_continued:<successor>")``. A newly ineligible
    predecessor refuses. Every refusal writes nothing.
    """
    from ouroboros.owner_keep import claim_lock

    outcome: Dict[str, Any] = {}

    def update(current: dict) -> Optional[dict]:
        require_writable_task_result_schema(current)
        claim = current.get("continued_by") if isinstance(current.get("continued_by"), dict) else {}
        if claim:
            if str(claim.get("action_nonce") or "") == nonce:
                outcome.update(claim=dict(claim), created=False)
                return None
            raise ValueError(f"already_continued:{claim.get('successor_task_id') or ''}")
        # Only a new claim takes the deletion interlock, without waiting, through commit.
        # A stale nonce must leave it free for the publisher the transaction already found.
        if not held.enter_context(claim_lock(drive_root, predecessor_task_id)):
            raise ValueError("continuation_custody_busy")
        verdict = continuation_eligibility(current, predecessor_task_id)
        if not verdict["eligible"]:
            raise ValueError(verdict["refusal"])
        if (execution_carry(current) or {}) != {key: binding[key] for key in EXECUTION_CARRY_KEYS if key in binding}:
            raise ValueError("execution_budget_changed")  # a later close: the same nonce rebinds
        from ouroboros.control_actor import control_actor
        claim = {"by": control_actor() or dict(declared_by or {}), "successor_task_id": binding["successor_task_id"],
                 "action_nonce": nonce, "binding": dict(binding), "binding_sha256": binding_sha(binding),
                 "bound_at": utc_now_iso(), "state": "bound"}
        outcome.update(claim=claim, created=True)
        return stamp_task_result_schema({**current, "continued_by": claim})

    with ExitStack() as held:
        patch_document(pathlib.Path(drive_root), predecessor_task_id, update)
    return dict(outcome["claim"]), bool(outcome["created"])


def mark_claim_admitted(drive_root: Any, predecessor_task_id: str, nonce: str) -> None:
    """Record on the predecessor that its claimed successor is durably admitted."""
    def update(current: dict) -> Optional[dict]:
        require_writable_task_result_schema(current)
        claim = current.get("continued_by") if isinstance(current.get("continued_by"), dict) else {}
        if str(claim.get("action_nonce") or "") != nonce or claim.get("state") == "admitted":
            return None
        return stamp_task_result_schema(
            {**current, "continued_by": {**claim, "state": "admitted", "admitted_at": utc_now_iso()}})

    patch_document(pathlib.Path(drive_root), predecessor_task_id, update)


def continued_by_binding(result: Dict[str, Any]) -> dict:
    """The predecessor's hash-bound successor claim, whether prepared or admitted."""
    claim = result.get("continued_by") if isinstance(result.get("continued_by"), dict) else {}
    binding, successor = (claim.get("binding") if isinstance(claim.get("binding"), dict) else {}), claim.get("successor_task_id")
    return binding if (isinstance(successor, str) and successor and binding.get("successor_task_id") == successor
                       and claim.get("binding_sha256") == binding_sha(binding)) else {}


def continuation_chain(drive_root: Any, predecessor_task_id: str, task_id: str, *, load=None) -> List[str]:
    """Follow hash-verified ``continued_by`` claims between two exact root IDs, or return ``[]``.

    Both endpoints are included. A recorded predecessor ID must match; unreadable results or shared
    room, folder or root identity prove nothing. The family-read depth bound does not apply.
    """
    if load is None:
        from ouroboros.task_results import load_task_result
        load = partial(load_task_result, drive_root, strict=True)

    current, target = str(predecessor_task_id or ""), str(task_id or "")
    chain: dict[str, None] = {}
    while current and target and current not in chain:
        chain[current] = None
        try:
            result = load(current) or {}
        except Exception:
            return []
        claim = continued_by_binding(result)
        successor = claim.get("successor_task_id")
        if not successor or claim.get("predecessor_task_id", current) != current or successor in chain:
            return []
        if successor == target:
            return [*chain, target]
        current = successor
    return []


def recorded_continuation(drive_root: Any, predecessor_task_id: str, task_id: str, *, load=None) -> bool:
    """The existing yes/no form of the verified explicit-Continue chain."""
    return bool(continuation_chain(drive_root, predecessor_task_id, task_id, load=load))


def continuation_offer(result: Dict[str, Any], task_id: str) -> Dict[str, Any]:
    """What a settled card may offer: Continue, or the successor it already has.

    A bound claim retries its exact stored action until admission is confirmed.
    Only then does the card point to the successor; new work uses conversation.
    """
    claim = result.get("continued_by") if isinstance(result.get("continued_by"), dict) else {}
    if claim.get("successor_task_id"):
        bound = claim.get("state") == "bound"
        return {"eligible": False, "refusal": "continuation_unconfirmed" if bound else "already_continued",
                "successor_task_id": str(claim["successor_task_id"]), "state": str(claim.get("state") or ""),
                **({"action_nonce": str(claim.get("action_nonce") or "")} if bound else {})}
    return continuation_eligibility(result, task_id)


OFFER_VIEW_KEYS = ("eligible", "cause", "refusal", "successor_task_id", "state")


def offer_view(result: Dict[str, Any], task_id: str) -> Optional[Dict[str, Any]]:
    """The offer a later reader of a ROOT's whole stored row is shown, recomputed on every read: the card's own
    ``continuation_offer`` without a claim's nonce. ``None`` for a non-root row, live or settled (a child's work
    is its root's): decided first, since eligibility names a live row ``predecessor_live`` before it asks."""
    if not _is_root(result, task_id):
        return None
    offer = continuation_offer(result, task_id)
    return {key: offer[key] for key in OFFER_VIEW_KEYS if key in offer}
