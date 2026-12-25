"""Terminal delivery and sealed final ground truth for root task finalization.

Extracted seams used by ``agent_task_pipeline`` (kept at its module ceiling).
Incident e9108a09: the owner's answer was ready 34 minutes before delivery
because the buffered terminal events waited behind a hung post-task groom; the
idle reaper then killed the worker and the answer never reached chat, while
the reflection — written from the error trace — declared the delivered PDF
missing. The two seams below fix both halves: the answer leaves early over
the live queue, and synthesis receives the delivered outcome as ground truth
(a prompt input, not a validator — durable writes are never blocked on it).

Terminal provenance extends the same custody rule. A provider outage is an
infrastructure failure even when useful text survived. A complete current
model candidate remains Ouroboros's byte-exact answer and host outage facts
become a separate System incident; stale/last-response model bytes are host
salvage and a notice the host wrote alone is a host notice, neither speech. The
provider rail may recover a compacted transcript from persisted LLM output,
and forced finalization still retains its original semantics: owner-stop gets
one logical model call because steering is fenced, while the generic rail may
refresh once for a late owner directive. These invariants belong here because
this module joins producer provenance, durable result, delivered projection,
and sealed post-task ground truth.
"""

from __future__ import annotations

import json
import logging
import os
import pathlib
import stat
from typing import Any, Dict, List

from ouroboros.utils import json_dumps_utf8, path_for_prose, sanitize_tool_result_for_log, truncate_review_artifact, utc_now_iso
from ouroboros.observability import stamp_finalization_enqueue

log = logging.getLogger(__name__)

# Prompt bounds: the overflow count is disclosed instead of silently dropped.
_SEALED_MANIFEST_MAX_FILES = 200
_COMPLETION_SKILL_PREVIEW_ROWS = 20

# Closed producer vocabulary. Missing remains a valid legacy state and must
# never be inferred from result text or lifecycle status.
TERMINAL_ORIGIN_MODEL_FINAL = "model_final"
TERMINAL_ORIGIN_HOST_SALVAGE = "host_salvage"
# A terminal text the HOST wrote alone (a budget rejection, a round-limit rail
# with nothing to deliver, a scheduled swarm handoff). It is not salvage: its
# own words remain an owner-facing System diagnostic. Presence never turns
# host-authored text into external speech.
TERMINAL_ORIGIN_HOST_NOTICE = "host_notice"
HOST_AUTHORED_TERMINAL_ORIGINS = frozenset({
    TERMINAL_ORIGIN_HOST_SALVAGE, TERMINAL_ORIGIN_HOST_NOTICE,
})
_STAMPED_TERMINAL_ORIGINS = frozenset({
    TERMINAL_ORIGIN_MODEL_FINAL, *HOST_AUTHORED_TERMINAL_ORIGINS,
})
TERMINAL_PLAN_REVIEW_NOTE = (
    "Plan review was still open when the outage forced finalization; "
    "its details remain in the task."
)


def exception_notice(exc: BaseException, subject: str = "task") -> Dict[str, Any]:
    """The host notice of work an unexpected exception ended (``host_notice``): ``text``, the owner's one phrase;
    ``notice``, its code and the raw error as details; ``record``, the sentence the task result keeps with the raw
    error, which the parent's digest, the CLI and the task's details read as before (BIBLE P1)."""
    from ouroboros.host_notice import fields, fixed_source

    raw = f"{type(exc).__name__}: {exc}"
    phrase = fixed_source("task_exception", subject == "turn") if subject in {"task", "turn"} else f"This {subject} stopped on an unexpected error."
    return {"text": phrase, **fields("task_exception", details=raw), "record": f"{phrase[:-1]}: {raw}"}


def set_terminal_host_notice(usage: Dict[str, Any], *parts: str) -> None:
    """Keep the current host disclosure beside the answer, never inside its identity."""
    notice = sanitize_tool_result_for_log("\n\n".join(part.strip() for part in parts if part.strip()))
    if notice:
        usage["terminal_host_notice"] = notice
    else:
        usage.pop("terminal_host_notice", None)


def set_terminal_plan_review_open(usage: Dict[str, Any], plan_suffix: str) -> None:
    """Type the plan clause this exit states, and only it: an exit after a hold whose clause is gone
    leaves no flag (absent = not open: a clean result carries no key)."""
    if plan_suffix.strip():
        usage["terminal_plan_review_open"] = True
    else:
        usage.pop("terminal_plan_review_open", None)


def terminal_host_notice_text(result: Dict[str, Any], *, include_empty: bool = False) -> str:
    """Join host notices and the stored receipt without changing history or its hash.
    Replace only this audit's exact alternate suffix; preserve all other host text.
    ``include_empty`` has the meaning of ``terminal_custody_notice``.
    """
    from ouroboros.delegate_terminal import terminal_custody_notice

    base = str(result.get("terminal_host_notice") or "")
    custody = terminal_custody_notice(result, include_empty=include_empty)
    other = base and terminal_custody_notice(result, include_empty=not include_empty)
    if other and other != custody and (base == other or base.endswith("\n\n" + other)):
        base = base[:-len(other)].removesuffix("\n\n")
    if not custody or base == custody or base.endswith("\n\n" + custody):
        return base
    return "\n\n".join(part for part in (base, custody) if part)


def terminal_custody_notice_text(result: Dict[str, Any]) -> str:
    """Live/replayed card rows carry custody separately; single-body transports use the joined notice."""
    from ouroboros.delegate_terminal import terminal_custody_notice

    return terminal_custody_notice(result, owner_row=True)


def result_kept_internal(row: Dict[str, Any]) -> bool:
    """The saved final text stays internal even if a live message or a host notice went out."""
    return row.get("wake_silent") is True or schedule_report_run(row)


def quiet_finish(row: Dict[str, Any]) -> bool:
    """A silent finish is quiet only when neither the mind nor the host sent a message."""
    return result_kept_internal(row) and not row.get("owner_message_sent") and not terminal_host_notice_text(row)


def schedule_report_run(row: Dict[str, Any]) -> bool:
    """A run of an older schedule that still carries its frozen Presence ceiling and speaker (#3687): its report is
    its record (``loop_completion_schema``), so no room shows an excerpt of it, a salvage receipt included. The one
    classifier: a live run marks its delivery candidate and ``wake_silent`` from it once, and every reader that holds
    only the stored row (a replay, an outbox row's task, a preview) asks it of that row."""
    metadata = row.get("metadata") if isinstance(row, dict) and isinstance(row.get("metadata"), dict) else {}
    contract = row.get("task_contract") if isinstance(row, dict) and isinstance(row.get("task_contract"), dict) else {}
    return all(isinstance(value, dict) for value in (
        metadata.get("presence"), metadata.get("schedule_occurrence"), contract.get("capability_ceiling")))


def schedule_report_ctx(ctx: Any) -> bool:
    """``schedule_report_run`` of a live tool context's own task facts."""
    return schedule_report_run({"metadata": getattr(ctx, "task_metadata", None) or {},
                                "task_contract": getattr(ctx, "task_contract", None) or {}})


def schedule_report_fields(row: Dict[str, Any]) -> Dict[str, bool]:
    """The card has a saved report reader without a result excerpt."""
    return {"schedule_report_only": True} if schedule_report_run(row) else {}


def work_label(*rows: Any) -> Dict[str, str]:
    """``{"target_label": name}`` a finished task's notifications say (rows in hand, no read); ``{}``, never a placeholder."""
    from ouroboros.projects_registry import task_presentation_name
    return {"target_label": name} if (name := task_presentation_name(*rows, fallback="")) else {}


def wake_cause_title(metadata: Dict[str, Any]) -> str:
    """The host's admission title; the authored title slot stays empty."""
    from ouroboros.consciousness_authority import wake_cause
    from ouroboros.usage_origin import cause_label

    cause = wake_cause(metadata)
    if cause == "own_clock":
        return "Own time"
    if cause == "focus":
        focus, place = metadata.get("focus") or {}, (metadata.get("presence") or {}).get("place") or {}
        return str(focus.get("label") or cause_label(
            str(metadata.get("consciousness_cause") or "place:" + str(focus.get("place_id") or "")), [place]))
    return ""


def terminal_notice_text(result: Dict[str, Any], *, include_empty: bool = False) -> str:
    """The same terminal notices on transports with one text body or no event stream."""
    return "\n\n".join(part for part in (
        str(result.get("terminal_provider_notice") or ""),
        terminal_host_notice_text(result, include_empty=include_empty),
    ) if part)


#: One stamped terminal cause, one incident (#3547/#4284): its code and short phrase for the card's provider line and the
#: secondary incident; an unstamped ending keeps the outage default. A server refusal's line is its notice's first line
#: (``terminal_incident_view``); an install's own limit gives the card no provider line.
_PROVIDER_INCIDENTS = {
    "local_capacity": ("local_model_capacity", "This task stopped because the model queue could not start its last request"),
    "local_engine": ("local_engine_silent", "This task stopped because the local Claudexor engine did not answer"),
    "server_is_overloaded": ("provider_overloaded", "This task stopped after the model provider reported overload"),
    "server_error": ("provider_server_error", "This task stopped after the model provider returned a server error"),
    "server_timeout": ("provider_server_timeout", "This task stopped after the model provider reported a server timeout"),
    "provider_outcome_unknown": ("provider_outcome_unknown", "The request has no confirmed provider outcome."),
    "request_not_sent": ("model_request_not_sent", "The model request did not start generation"),
    "bad_request": ("provider_request_refused", "The request was rejected as invalid for this route"),
    "resource_unavailable": ("provider_resource_unavailable", "The provider reported that a requested resource was unavailable."),
    "request_too_large": ("provider_request_too_large", "The provider rejected the request as too large"),
    "quota_exhausted": ("provider_quota_refused", "The provider rejected the request for quota or billing reasons"),
    "rate_limit": ("provider_rate_limited", "The model provider limited the request rate"),
    "auth_error": ("provider_auth_refused", "Authentication or authorization was refused by the provider"),
}
#: A stream 403's incidents say the stream reader's own words (``llm_stream.STREAM_403_WORDS``), read when told so that
#: a reader of finished work (the recall door) loads no model module.
_STREAM_403_CAUSES = {"content_filter": "provider_content_refusal", "access_refused": "provider_access_refused",
                      "unattributed_403": "provider_outcome_unknown"}
_SERVER_TERMINAL_WORDS = {
    "server_is_overloaded": "The model provider reported overload.",
    "server_error": "The model provider returned a server error.",
    "server_timeout": "The model provider reported a server timeout.",
}
_SERVER_CAUSES = tuple(_SERVER_TERMINAL_WORDS)
SERVER_SALVAGE_SUFFIX = " Intermediate output is saved in the task details."
_OUTAGE = ("provider_outage", "A model-provider outage stopped this task")
_WITHOUT_PROVIDER_CARD_LINE = {"provider_outage", "local_model_capacity", "local_engine_silent"}
_DIAGNOSTIC_INCIDENTS = {
    "server_overloaded": "server_is_overloaded", "server_is_overloaded": "server_is_overloaded",
    "overloaded_error": "server_is_overloaded", "service_unavailable_error": "server_is_overloaded",
    "server_error": "server_error", "request_timeout": "server_timeout",
    "insufficient_quota": "quota_exhausted", "quota_exceeded": "quota_exhausted", "usage_limit_reached": "quota_exhausted",
    "rate_limit_error": "rate_limit", "rate_limit_exceeded": "rate_limit",
    "invalid_token": "auth_error", "context_length_exceeded": "request_too_large", "resource_unavailable": "resource_unavailable",
}


def _provider_incident(cause: str) -> tuple[str, str]:
    if cause == "codex_content_policy_denied":  # a model declined the request: no outage, no provider failure
        from ouroboros.llm_claudexor import CODEX_CONTENT_POLICY_DISPLAY

        return "model_content_policy_denial", CODEX_CONTENT_POLICY_DISPLAY
    if cause in _STREAM_403_CAUSES:
        from ouroboros.llm_stream import STREAM_403_WORDS
        return _STREAM_403_CAUSES[cause], STREAM_403_WORDS[cause]
    if cause.startswith("diagnostic:"):
        from ouroboros.llm_claudexor import DIAGNOSTIC_VENDOR_TYPES

        vendor_type = cause.removeprefix("diagnostic:")
        if words := DIAGNOSTIC_VENDOR_TYPES.get(vendor_type):
            kind = _DIAGNOSTIC_INCIDENTS.get(vendor_type, "bad_request")
            return _PROVIDER_INCIDENTS[kind][0], words
    return _PROVIDER_INCIDENTS.get(cause, _OUTAGE)


def _saved_work_incident(words: str) -> str:
    return f"{words}; its partial work and workspace files are kept."


def server_terminal_phrase(cause: str, *, words: str = "", timeout_settled: bool | None = None,
                           skipped_for_size: bool | None = None) -> str:
    """Opening line shared by the terminal writer and the fixed-text catalog; ``words`` is closed diagnostic copy.

    ``None`` means no timeout frame or no trailing alternative respectively. Provider text, routes and measured
    quantities are appended on separate lines by the producer, beyond the translation key.
    """
    line = words or _SERVER_TERMINAL_WORDS.get(cause, _SERVER_TERMINAL_WORDS["server_error"])
    if timeout_settled is not None:
        line += (" The request's outcome is unconfirmed." if timeout_settled else
                 " The request's outcome and cost are unconfirmed.")
    if skipped_for_size is not None:
        line += (" The last alternative was not sent because the request did not fit its context window."
                 if skipped_for_size else " The last alternative was not sent.")
    return line + " Any files written so far are preserved."


def fixed_provider_notice_sources() -> dict[str, tuple[str, ...]]:
    """Closed incident and terminal phrases, never a result's raw diagnosis or generated wording."""
    from ouroboros.llm_claudexor import DIAGNOSTIC_VENDOR_TYPES

    variants: dict[str, dict[str, None]] = {}
    causes = (*_PROVIDER_INCIDENTS, "", "codex_content_policy_denied", *_STREAM_403_CAUSES,
              *("diagnostic:" + vendor for vendor in DIAGNOSTIC_VENDOR_TYPES))
    for cause in causes:
        code, words = _provider_incident(cause)
        if cause in _SERVER_CAUSES or code in _WITHOUT_PROVIDER_CARD_LINE:
            words = _saved_work_incident(words)
        variants.setdefault(code, {})[words] = None
    diagnostic_words = dict.fromkeys(("", *DIAGNOSTIC_VENDOR_TYPES.values()))
    for cause in _SERVER_CAUSES:
        phrases = variants[_PROVIDER_INCIDENTS[cause][0]]
        # A native stream timeout frame and an engine diagnostic type come from different transports.
        openings = [(words, None) for words in diagnostic_words]
        if cause == "server_timeout":
            openings.extend((("", True), ("", False)))
        for words, timeout_settled in openings:
            for skipped_for_size in (None, False, True):
                line = server_terminal_phrase(cause, words=words, timeout_settled=timeout_settled,
                                              skipped_for_size=skipped_for_size)
                phrases[line] = None
    return {code: tuple(words) for code, words in variants.items()}


_BOOK_REFUSALS = {"required_book", "required_book_unsent"}
# Every closed opening that terminal_incident_view can return also has a saved-output form.
SALVAGE_INCIDENT_CODES = ("context_capacity", "model_content_policy_denial",
                          *(_PROVIDER_INCIDENTS[cause][0] for cause in _SERVER_CAUSES))


def terminal_incident_view(cause: str, notice: str) -> tuple[str, dict]:
    """A typed refusal supplies the owner's phrase and the host record behind Details."""
    from ouroboros.host_notice import fields

    if notice and cause in _BOOK_REFUSALS:
        from ouroboros.context_view_facts import required_book_row

        row = required_book_row(notice, cause)
        return row["text"], {"notice": row["notice"]}
    if notice and cause == "codex_content_policy_denied":  # a model's refusal in plain words; the round's record behind Details
        code, words = _provider_incident(cause)
        return words, fields(code, details=notice.removeprefix("⚠️ "))
    if not notice or cause not in _SERVER_CAUSES:
        return "", {}
    phrase, _, details = notice.partition("\n")
    phrase = phrase.removeprefix("⚠️ ")
    # The whole exact displayed phrase localizes, including a salvage pointer.
    return phrase, fields(_PROVIDER_INCIDENTS[cause][0], details=details)


def provider_incident_line(record: Dict[str, Any]) -> str:
    """The short terminal cause, never the provider's diagnostic details."""
    cause = str(record.get("terminal_provider_cause") or "")
    if cause in _SERVER_CAUSES or cause in _BOOK_REFUSALS:
        return terminal_incident_view(cause, str(record.get("terminal_provider_notice") or ""))[0]
    code, words = _provider_incident(cause)
    return words if code not in _WITHOUT_PROVIDER_CARD_LINE else ""


def send_provider_death_notice(
    ctx: Any, chat_id: int, task_id: Any, final_result: Dict[str, Any],
) -> bool:
    """Send the secondary incident, unless the primary is already the receipt
    (any host-authored primary carries this notice itself: a second row would repeat it)."""
    if str(final_result.get("terminal_origin") or "") in HOST_AUTHORED_TERMINAL_ORIGINS:
        return False
    plan_note = (
        TERMINAL_PLAN_REVIEW_NOTE
        if final_result.get("terminal_plan_review_open") is True and not final_result.get("terminal_host_notice") else ""
    )
    from ouroboros.host_notice import fields

    # One stable phrase from the terminal's typed cause (the install's own model slots or engine, else the provider)
    # and its step; the diagnostic (its last code and wait), the open plan review and the task's id are the notice's
    # details. The task's result keeps its own text.
    cause = str(final_result.get("terminal_provider_cause") or "")
    notice = str(final_result.get("terminal_provider_notice") or "")
    code, said = _provider_incident(cause)
    phrase = provider_incident_line(final_result)
    details = "\n\n".join(part for part in (f"task {task_id}", notice, plan_note) if part)
    ctx.send_with_budget(
        chat_id, phrase or _saved_work_incident(said),
        role="system", system_type="terminal_incident",
        progress_meta=fields(code, step="inspect_task", details=details),
        **({"local_only": True} if final_result.get("admission_author") else {}),  # as the rest of that turn
    )
    return True


def provider_terminal_body(text: str, notice: str) -> str:
    """Render a host-labelled status beside raw text on single-body transports."""
    if not notice:
        return text
    return (text + "\n\n" if text else "") + "[Host status]\n" + notice


def host_operation_reply_kwargs(
    source_ref: Any, terminal_status: str = "", client_message_id: str = "", transport: Any = None,
) -> Dict[str, Any]:
    """Correlate a host-accepted reply without inventing a durable task result.

    Callers supply the host-captured source, never a transport's arbitrary
    metadata. An empty status marks an acknowledgement, not completion.
    ``client_message_id`` names the owner submission a System row answers, so the
    live frame settles that submission's ``Sending...`` and no other; it is not
    persisted and confers no finality. ``transport``: the address its turn carries
    (``chat_references.TURN_ADDRESS``), where the receipt is told.
    """
    from ouroboros.project_dialogue import owner_message_ref_is_valid

    meta: Dict[str, Any] = {"client_message_id": str(client_message_id)} if client_message_id else {}
    if isinstance(transport, dict) and transport:
        meta["transport"] = dict(transport)
    if owner_message_ref_is_valid(source_ref):
        meta["origin_message_ref"] = dict(source_ref)
        if terminal_status:
            meta["task_terminal_status"] = terminal_status
    return {"progress_meta": meta} if meta else {}


def stamp_root_final_phase(
    send_event: Dict[str, Any], task: Dict[str, Any], *, post_task_open: bool, terminal_status: str,
) -> None:
    """Type a root's final frame for the client's live conclusion gate.

    With post-task synthesis still OPEN the owner's answer leaves early: the
    typed phase marker (progress_meta merges into the WS chat payload) holds
    the card on "Finalizing…" until the settled task_done, instead of the
    early final reading as the task's terminal conclusion. With post-task
    already settled a DIRECT turn's bare final IS the turn's terminal word
    (#369), so it names ``terminal_status`` — the status the durable row
    settles to, which the chat row persists and replay reads as the card's
    phase (a stopped turn is ``failed``, never a blanket ``completed``) —
    managed roots keep their task_done conclusion untouched.
    """
    if post_task_open:
        send_event.setdefault("progress_meta", {}).update(
            task_phase="finalizing", task_terminal_status=terminal_status,
        )
    elif task.get("_is_direct_chat"):
        send_event.setdefault("progress_meta", {})["task_terminal_status"] = terminal_status


# The address of a final owed while its Project room was unreadable: no ``chat_id`` until the outbox
# replay's room rule reads (``supervisor.terminal_delivery``), never the conversation's own room.
PROJECT_ROOM_ADDRESS = "project_room"


def presence_root_project_room(env_drive_root: Any, task: Dict[str, Any]) -> int | None:
    """The internal Project room a Presence-origin root lives in: 0 when proven none, ``None`` while unknown.

    Its conversation hears the Presence result; the room its work lives in by the room
    rule (``projects_registry.RoomResolver``, strict: a binding or an admitted registered
    Project chat) keeps that root's ordinary final, as every root's. A place room shares the
    Project id range and is never one, so no number decides. Unreadable authority is neither
    a guessed room that could be external nor "none" (logged): the final stays owed with
    ``PROJECT_ROOM_ADDRESS`` for the outbox replay to ask this again.
    """
    from ouroboros.projects_registry import RoomResolver

    try:
        root = pathlib.Path(task.get("budget_drive_root") or env_drive_root)
        return int(RoomResolver(root, strict=True)(task.get("id"), task.get("parent_task_id"),
                                                  task.get("root_task_id")) or 0)
    except Exception:
        log.warning("Project room of Presence root %s unreadable; its final stays owed for the room rule",
                    task.get("id"), exc_info=True)
        return None


def prepare_terminal_send_event(
    env_drive_root: Any, task: Dict[str, Any], text: str,
    usage: Dict[str, Any], send_event: Dict[str, Any],
    *, presence: bool, custody_audit: Dict[str, Any] | None = None, ctx: Any = None,
) -> Dict[str, Any]:
    """Preserve raw host salvage, then build the one live/replay projection."""
    usage.pop(UNREGISTERED_FINAL_DELIVERY, None)  # a replacement candidate (including silence) starts without this fact
    metadata = task.get("metadata") or {}
    direct = task.get("_is_direct_chat")
    if (timing := usage.get("_finalization_timing")) and not presence:
        timing.update(task_attempt=task.get("_attempt"), task_type=task.get("type"),
                      is_direct_chat=bool(direct),
                      delegation_role=task.get("delegation_role", ""),
                      initiator=metadata.get("initiator", ""))
        send_event["_finalization_timing"] = timing
    from ouroboros.terminal_time import source_task_attempt

    if model_execution := model_execution_projection(usage, reason_code=str(usage.get("reason_code") or ""),
                                                     standard_attempt=source_task_attempt(task)):  # its answer's own
        from ouroboros.lead_fact import owner_only_execution

        # A Place's own row and payload keep their shape; its owner reads these facts on the work's card.
        send_event.setdefault("progress_meta", {})["model_execution"] = (
            owner_only_execution(model_execution) if presence else model_execution)
    if not presence and direct and metadata.get("_host_operation"):
        correlation = host_operation_reply_kwargs(task.get("origin_message_ref"))
        send_event.setdefault("progress_meta", {}).update(correlation.get("progress_meta", {}))
    # Cleanup may settle a run after the model observed it. Read only this task's
    # current rows; annotation and result persistence follow the live queue put.
    from ouroboros.delegate_terminal import terminal_custody_disclosure

    root, tid = task.get("budget_drive_root") or env_drive_root, str(task.get("id") or "")
    if custody_audit is None:
        custody_audit = terminal_custody_disclosure(pathlib.Path(root), tid, usage.get("delegate_terminal_reconciliation"))
    usage["delegate_terminal_reconciliation"] = custody_audit
    origin = str(usage.get("terminal_origin") or "")
    if not presence:
        if direct and origin == TERMINAL_ORIGIN_MODEL_FINAL and (work := usage.get("about_work_task_id")):
            send_event.setdefault("progress_meta", {})["about_work_task_id"] = work
        if origin == TERMINAL_ORIGIN_MODEL_FINAL and usage.get("wake_silent") is not True:
            from ouroboros.delivery_facts import author_of  # its run's record of who wrote exactly these bytes, not us
            send_event.update({} if (said := author_of(ctx, text)) is None else {"reply_attempt": said})
        # One voice: the host disclosure stays a typed field OF THE RESULT (CLI
        # stderr, --jsonl, parent handoff, reviewers, synthesis, the child-result
        # hash) and never becomes a second chat row. Current delegated custody
        # still travels in its own field so the delivery seam can type it as a
        # card row (#1006).
        if custody_notice := terminal_custody_notice_text(usage):
            send_event["terminal_custody_notice"] = custody_notice
        # Wrap up's receipt: its own row, one Stop identity on every carrier.
        from ouroboros.owner_stop_receipt import retained_work_fields

        try:  # a receipt that cannot render never holds the answer
            send_event.update(retained_work_fields(usage))
        except Exception:
            log.warning("Wrap up receipt row unavailable for %s", task.get("id"), exc_info=True)
    if origin not in _STAMPED_TERMINAL_ORIGINS:
        return send_event
    row = usage.get("host_notice_row") if isinstance(usage.get("host_notice_row"), dict) else {}
    if (origin == TERMINAL_ORIGIN_HOST_NOTICE and not presence and row.get("text") and row.get("notice")
            and text == row.get("record")):
        # The host published its notice's record (no suffix or other words joined it): the row says the phrase with
        # the notice beside it, and the result keeps the record's sentence.
        send_event.update(text=str(row["text"]), log_text=str(row["text"]), terminal_record=text)  # recovery's result
        send_event.setdefault("progress_meta", {})["notice"] = dict(row["notice"])
    canonical_root = pathlib.Path(root)
    if text and origin == TERMINAL_ORIGIN_HOST_SALVAGE:
        try:
            from ouroboros.observability import preserve_salvaged_output

            usage["terminal_salvage_path"] = preserve_salvaged_output(canonical_root, tid, text)
        except Exception:
            log.warning("Failed to pre-preserve terminal host salvage", exc_info=True)
            usage["terminal_salvage_path"] = ""
    if presence:
        return send_event  # Presence's existing body renderer owns its delivery outcome.
    from supervisor.terminal_delivery import project_terminal_result_event

    return project_terminal_result_event(
        canonical_root, task, tid, result_text=text, terminal_origin=origin, base_event=send_event,
        provider_notice=str(usage.get("terminal_provider_notice") or ""),
        provider_cause=str(usage.get("terminal_provider_cause") or ""),
    )


def terminal_result_fields(usage: Dict[str, Any], *, existing: Dict[str, Any] | None = None,
                           title: str | None = "", metadata: Dict[str, Any] | None = None,
                           task_contract: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Carry current custody and origin facts without minting empty custody envelopes."""
    from ouroboros.delegate_terminal import _stored_disclosure_matches
    from ouroboros.project_naming import summary_names_run
    from ouroboros.text_sentences import first_sentence
    fields: Dict[str, Any] = {}
    audit = usage.get("delegate_terminal_reconciliation")
    prior = existing or {}
    if isinstance(audit, dict) and (prior.get("delegate_terminal_reconciliation")
            or "delegated_runs_unreconciled" in prior or not _stored_disclosure_matches({}, audit)):
        fields["delegate_terminal_reconciliation"] = dict(audit)
        fields["delegated_runs_unreconciled"] = list(audit.get("unreconciled") or [])
    origin = str(usage.get("terminal_origin") or "")
    if origin in _STAMPED_TERMINAL_ORIGINS:
        fields["terminal_origin"] = origin
    if UNREGISTERED_FINAL_DELIVERY in usage or (
        isinstance(early := prior.get(UNREGISTERED_FINAL_DELIVERY), dict) and early.get("delivery_id", "") is None
    ):
        fields[UNREGISTERED_FINAL_DELIVERY] = usage.get(UNREGISTERED_FINAL_DELIVERY)
    if isinstance(stamp := usage.get("peer_reply"), dict):  # what a letter root's final gives its sender (peer_letters)
        fields["peer_reply"] = dict(stamp) if origin == TERMINAL_ORIGIN_MODEL_FINAL else {}
    path = str(usage.get("terminal_salvage_path") or "")
    if path:
        fields["terminal_salvage_path"] = path
    # Presence silence records a conscious accepted silence with no delivered answer.
    for key in ("wake_silent", "presence_explicit_silence", "spoke_elsewhere", "owner_message_sent", "main_message_sent",
                "main_message_sent_latest", "terminal_plan_review_open"):
        if usage.get(key) is True:
            fields[key] = True
    if usage.get("wake_summary"):
        fields["wake_summary"] = str(usage["wake_summary"])  # a self-started run's name, never over a title
        if summary_names_run(metadata, task_contract) and not str(title or prior.get("title") or "").strip():
            fields["suggested_name"] = first_sentence(fields["wake_summary"])
        fields.update({"fold_read": True} if usage.get("fold_read") is True else {})  # it stands for what was read
        from ouroboros.delivery_facts import own_summary  # whether this run's attempt staged its sentence
        fields.update(own_summary(usage.get("wake_summary_own"), prior))
    from ouroboros.memory_reading import finish_stamp  # what this work was shown whole or read; empty: nothing
    fields["read_spans"] = finish_stamp(usage)
    for key in ("terminal_provider_notice", "terminal_provider_cause", "terminal_host_notice"):
        if isinstance(usage.get(key), str) and usage[key]:
            fields[key] = usage[key]
    handovers = usage.get("authoring_handovers")
    if isinstance(handovers, list) and handovers:
        fields["authoring_handovers"] = handovers
    # Keep both the typed Stop and its logical owner when copied (owner_stop_terminal_fields).
    for key in ("cancel_origin", "cancel_origin_copy", "terminal_connection_refusal"):
        if isinstance(usage.get(key), dict) and usage[key]:
            fields[key] = dict(usage[key])
    return fields


def typed_cause(row: Dict[str, Any]) -> str:
    """A row's recorded cause, or in place of a pre-start control's generic one its typed cause (the host's ceiling or
    deadline, ``worker_chat_lane.conversation_exception_terminal``), as every reader of that end names it."""
    from ouroboros.outcomes import recorded_cause

    cause, axes = recorded_cause(row), row.get("outcome_axes") if isinstance(row.get("outcome_axes"), dict) else {}
    review, execution = (axes.get(key) if isinstance(axes.get(key), dict) else {} for key in ("review", "execution"))
    if cause in ("cancelled", "finalize_requested") and review.get("trigger") == "before_task_start":
        return str(execution.get("reason_code") or cause)
    return cause


def ended_by(row: Dict[str, Any]) -> str:
    """What decided an attempt's end, as its terminal row (or the registration's view of one) records it, ``""`` for a
    technical or any other end: my human's Wrap up (``owner_requested_finalization``, or a forced rail keeping that
    control beside a provider's facts, ``loop_round_limits._handle_provider_unavailable``), their Stop or Wrap up
    before the body (the control as its cause beside that start, ``worker_chat_lane.conversation_exception_terminal``,
    unless its typed cause is a technical ceiling's; any other ``cancelled`` is a cancel whose cause is its origin), a
    required extension's hold (``HOLD_REASON``, both writers), their Stop's origin (an immediate Stop's first), or, on an
    adopted answer, what that answer's registration recorded (``finalization_recovery.ended_by``, ``ended_by_event``)."""
    from ouroboros.deployment_extensions import HOLD_REASON
    from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION, recorded_cause
    from ouroboros.owner_continue import OWNER_STOP_SOURCES, TECHNICAL_CANCEL_SOURCES

    def record(value: Any) -> Dict[str, Any]:
        return value if isinstance(value, dict) else {}

    cause, axes, origin = recorded_cause(row), record(row.get("outcome_axes")), record(row.get("cancel_origin"))
    if origin.get("source") in TECHNICAL_CANCEL_SOURCES:
        return ""  # the host's own stop (Restart, shutdown, a restore): an open Stop of my human's keeps its origin
    # A pre-start control's typed cause: a technical ceiling or deadline the host sent keeps its own (``control_cause``).
    if cause in ("cancelled", "finalize_requested") and typed_cause(row) == cause and record(
            axes.get("review")).get("trigger") == "before_task_start":
        return cause
    # A forced rail's control is a model wait's own (``_handle_model_wait_control``: none below) or my human's Wrap up.
    forced = record(record(row.get("trace_refs")).get("forced_finalization")).get("control_reason")
    # Stop now and Wrap up share one loop reason; an immediate Stop's recorded source names it (``owner_stop_origin``).
    for found in (origin.get("source") if origin.get("stop_policy") == "immediate" else None, cause, forced,
                  origin.get("source"), record(row.get("finalization_recovery")).get("ended_by")):
        if isinstance(found, str) and found in {REASON_OWNER_REQUESTED_FINALIZATION, HOLD_REASON} | OWNER_STOP_SOURCES:
            return found
    return ""


def owner_ended(row: Dict[str, Any]) -> bool:
    """My human's Stop or Wrap up ended it (``ended_by``, a hold apart): the one test the wake's interruption lines and
    its standing list share."""
    from ouroboros.deployment_extensions import HOLD_REASON

    return ended_by(row) not in ("", HOLD_REASON)


def ended_by_event(send_event: Dict[str, Any], reason_code: str, usage: Dict[str, Any], trace_refs: Any) -> dict:
    """The registered answer's decided end (``ended_by`` over the facts its stored row will carry) with its producing
    attempt, so adoption keeps it only for that exact attempt (``terminal_outbox.registered_answer``); local custody
    beside the event, never chat metadata. ``{}`` without such an end or a known attempt."""
    attempt, origin = send_event.get("task_attempt"), usage.get("cancel_origin")
    cause = ended_by({"reason_code": reason_code, "cancel_origin": origin, "trace_refs": trace_refs})
    return {"ended_by": {"cause": cause, "task_attempt": attempt}} if cause and type(attempt) is int else {}


def deliver_final_message_live(
    event_queue: Any, pending_events: List[Dict[str, Any]], task_id: str,
    *, drive_root: Any = None, register: bool = True,
) -> bool:
    """Send the buffered FINAL ``send_message`` through the live worker queue.

    Returns True only when the live ``put`` actually succeeded; a missing final
    frame or a refused transport answers False (the buffered copy still exists).
    ``register=False`` is the answer-first pipeline's word that it already owed
    this frame (``register_final_answer_owed`` ran just before): the row is not
    registered a second time.

    The host appends the terminal frame after deferred tool-time messages,
    which can share its ``task_id``. Take the newest eligible send for this
    task, or the newest eligible send as a legacy fallback if none matches.
    Proactive messages, Main notices and relay replies are never eligible.

    Never lost, never doubled — without treating ``queue.put()`` as a delivery
    receipt: the buffered copy is KEPT (an event can still die between put and
    supervisor processing), and both copies carry the same ``delivery_id`` so
    the supervisor's send_message handler delivers exactly one of them. On a
    live-transport failure only the buffered copy exists; if the worker dies
    during post-task only the live copy ever left; in the normal case the live
    copy arrives first and the post-return drain's copy is suppressed.

    §8-A2 (ONE seam for normal/cancel/reap): when ``drive_root`` names the
    CANONICAL data root, the answer is registered as OWED in the durable outbox
    (``supervisor/terminal_delivery.py``, cross-process locked — safe from the
    worker) BEFORE it is enqueued, so a supervisor crash between the put and
    the send is replayed on boot/tick instead of losing both copies. The same
    ``delivery_id`` dedupe guarantees nothing double-delivers. Fail-soft: a
    registration failure only costs the crash insurance, never the send.
    """
    tid = str(task_id or "")
    final = None
    for event in reversed(pending_events):
        if (isinstance(event, dict) and event.get("type") == "send_message"
                and event.get("system_type") not in ("proactive_message", "main_notice", "relay_reply")):
            if str(event.get("task_id") or "") == tid:
                final = event
                break
            if final is None:
                final = event
    if final is None:
        return False
    if not str(final.get("delivery_id") or "").strip():
        from supervisor.terminal_delivery import delivery_id_for  # the identity the owed row and its marker share
        final["delivery_id"] = delivery_id_for(tid, final.get("text"))
    if register and drive_root is not None and str(drive_root).strip() and final.get("chat_id"):
        # OWED before ENQUEUED. Rows without a chat id are not registered (the
        # replay could never send them, so they would only age into a false
        # "delivery gave up" disclosure), and an EMPTY root is refused rather
        # than resolved relative to the process CWD.
        try:
            from supervisor.terminal_delivery import register_pending_delivery

            register_pending_delivery(pathlib.Path(drive_root), dict(final))
        except Exception:
            log.debug("final-answer owed registration failed for %s", tid, exc_info=True)
    try:
        event_queue.put(stamp_finalization_enqueue(dict(final)))
    except Exception:
        log.warning(
            "Live final-answer delivery failed; keeping buffered delivery",
            exc_info=True,
        )
        return False
    return True


OWED_REGISTERED, OWED_UNREGISTERED, OWED_SKIPPED = "registered", "unregistered", "skipped"
UNREGISTERED_FINAL_DELIVERY = "_unregistered_final_delivery"


def _unregistered_delivery_fields(delivery_id: Any, attempt: Any) -> dict:
    if type(attempt) is int and attempt >= 0 and (delivery_id is None or isinstance(delivery_id, str) and delivery_id):
        return {UNREGISTERED_FINAL_DELIVERY: {"delivery_id": delivery_id, "task_attempt": attempt}}
    return {}


def unregistered_exception_answer(task: dict, text: str | None, *, will_enqueue: bool) -> dict:
    """Keep the first failure before its send. With a live carrier but no selected final (`text=None`),
    record the pending decision, not an inferred ID or a replayable message."""
    from ouroboros.terminal_time import source_task_attempt
    from supervisor.terminal_delivery import delivery_id_for

    if not will_enqueue or not (tid := str(task.get("id") or "")):
        return {}
    if text is not None and (type(chat := task.get("chat_id")) is not int or chat <= 0):
        return {}
    did = None if text is None else delivery_id_for(tid, text)
    return _unregistered_delivery_fields(did, source_task_attempt(task))


def register_final_answer_owed(
    task: Dict[str, Any], send_event: Dict[str, Any], *, env_drive_root: Any, publication=None,
    result_usage: Dict[str, Any] | None = None,
) -> str:
    """GR2-5 (§8-A2, ONE outbox for EVERY root): owe the final answer durably.

    Called as soon as the final frame is built, BEFORE the live send and before
    durable result persistence for every ROOT (``agent_task_pipeline.emit_task_results``
    owes, sends, then stores), so a crash in that window leaves an owed row the
    boot replay delivers instead of a persisted result nobody was told about — the
    cancel lanes are the ones that write first and owe before they SETTLE the
    intent. Registration happens regardless of the blocking/nonblocking post-task
    split: the nonblocking lane used to buffer the send with NO delivery_id and NO
    owed registration, so a worker crash before the buffered drain lost the
    owner's answer with nothing to replay. Mints the canonical
    ``final:<tid>:<digest>`` id onto the buffered event and registers it in the
    durable outbox; the registry's delivery_id dedupe keeps the normal path
    single-send (the live put passes ``register=False`` to
    ``deliver_final_message_live`` and the send handler suppresses the second
    copy). Fail-soft: registration is crash insurance, never a gate on the send.
    Rows without a chat id are skipped (the replay could never send them) unless the
    replay addresses them (``PROJECT_ROOM_ADDRESS``), and an
    EMPTY canonical root is refused rather than resolved relative to the process
    CWD (AR2-4).

    Returns the typed disposition: ``registered`` (newly owed, already owed or
    already delivered — the answer is durably tracked), ``unregistered`` (a
    disclosed write failure: the send still happens, without crash insurance)
    or ``skipped`` (no chat id / no canonical root: nothing to owe).
    For a live root, ``result_usage`` carries the refused answer's identity into
    the same write as its terminal result; the summary can find the live owner
    even if the first put is itself waiting on that write. It carries no payload
    or replay authority.
    """
    from ouroboros.delegate_resume import AnswerHeld
    try:
        # The CANONICAL data root the supervisor's boot/tick replay reads: the
        # parent/budget root for split children, the task's own drive for an
        # ordinary root (whose ``budget_drive_root`` is legitimately empty).
        outbox_root = str(task.get("budget_drive_root") or env_drive_root or "").strip()
        if not outbox_root or (not send_event.get("chat_id") and send_event.get("address") != PROJECT_ROOM_ADDRESS):
            return OWED_SKIPPED
        from supervisor.terminal_delivery import delivery_id_for, register_pending_delivery

        if not str(send_event.get("delivery_id") or "").strip():
            send_event["delivery_id"] = delivery_id_for(str(task.get("id") or ""), send_event.get("text"))
        registered = register_pending_delivery(pathlib.Path(outbox_root), dict(send_event),
                                              **({"publication": publication} if publication else {}))
    except AnswerHeld:
        raise
    except Exception:
        log.debug("final-answer owed registration failed for %s", task.get("id"), exc_info=True)
        registered = False
    if not registered and result_usage is not None:
        result_usage.update(_unregistered_delivery_fields(send_event.get("delivery_id", ""), send_event.get("task_attempt")))
    return OWED_REGISTERED if registered else OWED_UNREGISTERED


def build_completion_observations(drive_root: Any, task: Dict[str, Any], trace: Dict[str, Any], *,
                                  final_text: str = "", tool_metrics: dict | None = None) -> Dict[str, Any]:
    """Retain task-observed actions for synthesis without inventing delivery receipts.

    Answers later finals displaced (``delivery_facts.DISPLACED_ANSWER_KEY``) are stored whole, each with its exact
    character range in the stored source; one ``final_text`` contains whole is not stored again.

    The exact recorded returns live in the existing artifact store. Packet-only
    synthesis receives counts and the latest return of EACH send-family tool,
    so an earlier photo is not hidden by a tail of later text sends. Skill state
    is the existing task-related readiness projection, not owner-click authorship.
    """
    from ouroboros.artifacts import store_actor_source_bytes
    from ouroboros.delivery_facts import DISPLACED_ANSWER_KEY
    from ouroboros.observability import redact_projection
    from ouroboros.skill_readiness import acceptance_skill_lifecycle
    from ouroboros.tool_capabilities import OWNER_DELIVERY_TOOL_NAMES

    calls = trace.get("tool_calls")
    displaced = [str(text) for text in trace.get(DISPLACED_ANSWER_KEY) or () if str(text) not in str(final_text or "")]
    deliveries = [{key: call[key] for key in (
        "tool", "tool_call_id", "status", "code", "result", "result_partial", "is_error",
    ) if key in call} for call in (calls or [])
        if isinstance(call, dict) and call.get("tool") in OWNER_DELIVERY_TOOL_NAMES]
    coverage: Dict[str, Any] = {}
    try:
        skills = acceptance_skill_lifecycle(
            task.get("budget_drive_root") or drive_root, trace,
            str(task.get("root_task_id") or task.get("id") or ""),
            task_started_at=str(task.get("started_at") or ""), history_coverage=coverage,
        )
    except Exception:
        skills, coverage = [], {"complete": False, "status": "unavailable"}
        log.debug("Completion skill-state observations unavailable", exc_info=True)
    snapshot = redact_projection({
        "observed_at": utc_now_iso(), "trace_available": isinstance(calls, list),
        "delivery_results": deliveries, "skill_state": skills,
        "skill_history_coverage": coverage,
        "delivery_receipt_coverage": "not_observed_by_tool_trace",
        "skill_state_scope": "current_state_of_task_related_skills; not action attribution",
        **({DISPLACED_ANSWER_KEY: displaced} if displaced else {}),
    }).value
    counts: Dict[str, Any] = {}
    latest: Dict[str, Any] = {}
    for row in snapshot["delivery_results"]:
        name = str(row["tool"])
        count = counts.setdefault(name, {"calls": 0, "reported_ok": 0, "status_unknown": 0})
        count["calls"] += 1
        count["reported_ok"] += int(row.get("status") == "ok")
        count["status_unknown"] += int(not row.get("status"))
        latest[name] = {**row, "result": truncate_review_artifact(str(row.get("result") or ""), limit=600)}
    projection = {**snapshot, "delivery_counts": counts, "delivery_results": list(latest.values()),
                  "delivery_results_omitted": len(deliveries) - len(latest),
                  "skill_state": snapshot["skill_state"][:_COMPLETION_SKILL_PREVIEW_ROWS],
                  "skill_state_omitted": max(0, len(skills) - _COMPLETION_SKILL_PREVIEW_ROWS)}
    if str(task.get("delegation_role") or "").lower() == "subagent":
        from ouroboros.post_task_synthesis import task_tool_metrics
        from ouroboros.terminal_time import source_task_attempt

        # Children have no host_task_facts row. Bind the same live counters to their producing attempt.
        projection["tool_metrics"] = {"task_attempt": source_task_attempt(task),
                                      **(task_tool_metrics(trace) if tool_metrics is None else tool_metrics)}
    if not deliveries and not skills and not displaced:
        return projection  # no full action record to store for an ordinary empty turn
    text = json_dumps_utf8(snapshot, ensure_ascii=False, sort_keys=True, default=str)
    raw = text.encode("utf-8")
    if displaced:  # answers finals replaced: their bytes live in the stored source alone, apart from the final's
        answers, at = [], text.index(f'"{DISPLACED_ANSWER_KEY}": [') + len(DISPLACED_ANSWER_KEY) + 5
        for answer in snapshot[DISPLACED_ANSWER_KEY]:
            value = json_dumps_utf8(answer, ensure_ascii=False)  # as the stored source spells it
            answers.append({"chars": len(answer), "source_range": [at, at + len(value)]})
            at += len(value) + 2
        projection[DISPLACED_ANSWER_KEY] = {"count": len(answers), "answers": answers}
    try:
        projection["source_ref"] = store_actor_source_bytes(
            task.get("budget_drive_root") or drive_root, str(task.get("id") or ""),
            category="context_checkpoints", source_id="completion", data=raw, extension="json",
        )
        projection["source_ref"]["reader"] = {
            "tool": "get_task_result",
            "arguments": {"task_id": str(task.get("id") or ""), "include_completion_source": True},
        }
        projection["source_status"] = "available"
    except (OSError, ValueError, TimeoutError):
        projection["source_status"] = "unavailable"
        log.warning("Completion observations full source unavailable", exc_info=True)
    return projection


def displaced_answer_note(result: Dict[str, Any]) -> str:
    """One line for a reader of this result outside its room: its finals replaced earlier answers, how large, and the
    exact call that reads each whole (``build_completion_observations``; past three, where all ranges are); a copy that
    was not stored is said to be unavailable. Empty when nothing was displaced."""
    observations = result.get("completion_observations") if isinstance(result, dict) else None
    displaced = observations.get("displaced_answer") if isinstance(observations, dict) else None
    if not isinstance(displaced, dict) or not displaced.get("answers"):
        return ""
    answers, reader = displaced["answers"], (observations.get("source_ref") or {}).get("reader") or {}
    said = f"Before its final this task wrote {len(answers)} answer(s) that later answers replaced"
    if observations.get("source_status") != "available" or not reader.get("arguments"):
        return f"[{said}; their stored copy is unavailable (the completion source was not written)]"
    calls = []
    for answer in answers[:3]:
        start, end = answer["source_range"]
        arguments = {**reader["arguments"], "source_start_char": start, "source_end_char": end}
        calls.append(f"{answer['chars']} chars: {reader.get('tool')}({json.dumps(arguments)})")
    more = (f"; {len(answers) - 3} more, every range in completion_observations.displaced_answer.answers"
            if len(answers) > 3 else "")
    return f"[{said}; each call reads one whole, as a JSON string: " + "; ".join(calls) + more + "]"


def _retained_text_projection(
    drive_root: Any, task_id: str, ref: dict, unavailable: dict, start_char: Any, end_char: Any,
    *, read_facts: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Read one retained text range; add provenance only if reading the source succeeds."""
    from ouroboros.artifacts import read_actor_source_bytes, text_source_range_projection

    try:
        raw = read_actor_source_bytes(drive_root, task_id, ref)
        projection, reason = text_source_range_projection(raw.decode("utf-8"), unavailable["kind"], start_char, end_char)
    except ValueError as exc:
        reason = "source_identity_mismatch" if "verification" in str(exc) else "source_ref_invalid"
        return {**unavailable, "reason": reason}
    except (OSError, RuntimeError):
        return {**unavailable, "reason": "source_unavailable"}
    return {**(projection or unavailable), **(read_facts or {}), **({"reason": reason} if reason else {})}


def completion_source_projection(
    drive_root: Any, task_id: str, result: Dict[str, Any], start_char: Any = None, end_char: Any = None,
) -> Dict[str, Any]:
    """Read the selected task's complete stored observations through its canonical root."""
    unavailable = {"schema": 1, "kind": "task_completion_observations", "status": "unavailable"}
    observations = result.get("completion_observations")
    ref = observations.get("source_ref") if isinstance(observations, dict) else None
    if not isinstance(ref, dict) or ref.get("kind") != "task_source":
        return {**unavailable, "reason": "source_unavailable"}
    return _retained_text_projection(drive_root, str(result.get("task_id") or task_id), ref, unavailable, start_char, end_char)


# The store's own class marker for a retained focus answer (``source_handles/
# context_checkpoints/focus_source_<reader>-<sha256>.md``): it only names WHICH
# retained category a ref addresses — no right, reader or project is ever
# derived from a name. One definition: the projection's glob and the admission
# helper (``recent_tasks.retained_focus_source_refusal``) both read it.
FOCUS_SOURCE_CATEGORY_DIR = "source_handles/context_checkpoints"
FOCUS_SOURCE_NAME_PREFIX = "focus_source_"


def focus_source_projection(
    drive_root: Any, task_id: str, result: Dict[str, Any], start_char: Any = None, end_char: Any = None,
    sha256: str = "",
) -> Dict[str, Any]:
    """Read the bytes a task's focus source_ref answered at authoring time (focus.source_handle).

    ``sha256`` selects a HISTORICAL retained source by digest: a roster row quotes
    the handle it saw, and a later focus of the same author must not substitute
    its own evidence for that row's.  The store is write-once and digest-named,
    so the selector resolves to exactly one immutable file or to nothing.
    """
    from ouroboros.artifacts import task_artifact_dir_path
    from ouroboros.focus import compact_focus

    unavailable = {"schema": 1, "kind": "task_focus_source", "status": "unavailable"}
    focus = compact_focus(result.get("focus"))
    handle = focus.get("source_handle") if focus else None
    wanted = str(sha256 or "").strip().lower()
    if wanted and (not isinstance(handle, dict) or str(handle.get("sha256") or "") != wanted):
        if len(wanted) != 64 or any(c not in "0123456789abcdef" for c in wanted):
            return {**unavailable, "reason": "source_ref_invalid"}
        from fnmatch import fnmatch
        from ouroboros.evidence_packs import handle_info, packed_handle_names
        try:  # loose handles and this task's packed ones answer the same selector
            store = task_artifact_dir_path(drive_root, str(task_id), create=False) / FOCUS_SOURCE_CATEGORY_DIR
            name_prefix = FOCUS_SOURCE_NAME_PREFIX
            matches = {p.name for p in store.glob(f"{name_prefix}*-{wanted}.md") if not p.is_symlink()}
            matches.update(n for n in packed_handle_names(drive_root, str(task_id)) if fnmatch(n, f"{name_prefix}*-{wanted}.md"))
        except (OSError, ValueError):
            matches = set()
        if len(matches) != 1:
            return {**unavailable, "reason": "source_unavailable", "requested_sha256": wanted}
        selected_handle_path = f"{FOCUS_SOURCE_CATEGORY_DIR}/{matches.pop()}"
        try:
            info = handle_info(drive_root, str(task_id), selected_handle_path) or {}
        except ValueError:
            return {**unavailable, "reason": "source_identity_mismatch"}
        except OSError:
            return {**unavailable, "reason": "source_unavailable"}
        handle = {"kind": "task_source", "root": "artifact_store", "path": selected_handle_path,
                  "size": info.get("size", 0), "sha256": wanted}
        focus = None  # a historical selector carries no current source_ref/authored_at claim
    if not isinstance(handle, dict):
        return {**unavailable, "reason": "source_unavailable"}
    current = {"source_ref": focus["source_ref"], "authored_at": focus["authored_at"]} if focus else {"historical": True}
    return _retained_text_projection(drive_root, str(task_id), handle, unavailable, start_char, end_char, read_facts=current)


def host_acceptance_source(drive_root: Any, task_id: str, digest: str, *, anchor: Any = None) -> tuple:
    """``(ref, bytes)`` of this physical author's own HOST acceptance record, named by digest.

    These records are history: the retired task acceptance wrote them and nothing
    writes a new one. The digest fixes the path (no caller path, no store search);
    the bytes must hash to it and decode to a host-root task-acceptance run of this
    very task, or this raises. The model's ``review_source_sha256`` reader and the
    owner's record download (``gateway.task_archive.serve_task_source``) share it.
    """
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.source_retention import retained_task_roots

    if len(digest) != 64 or digest.strip("0123456789abcdef"):
        raise ValueError("review source digest is invalid")
    path = f"source_handles/context_checkpoints/acceptance-{digest}.json"
    # The selector addresses exact bytes, not their current placement. Only
    # this author's known retained drives can supply a not-yet-canonical file.
    from ouroboros.evidence_packs import handle_info

    # An anchor stays as configured: the confined readers re-spell its rows' paths themselves.
    stored = handle_info(drive_root, task_id, path, anchor=anchor)
    if stored is None:
        stored = next((info for child in retained_task_roots(drive_root, task_id)
                       if (info := handle_info(child, task_id, path, anchor=anchor)) is not None), None)
    if stored is None:
        raise FileNotFoundError(path)
    ref = {"kind": "task_source", "root": "artifact_store", "path": path, "size": stored["size"], "sha256": digest}
    raw = read_actor_source_bytes(drive_root, task_id, ref, anchor=anchor)
    run = json.loads(raw)
    request = run.get("request") if isinstance(run, dict) else None
    if (not isinstance(request, dict) or run.get("authority") != "host_root"
            or request.get("surface") != "task_acceptance" or request.get("task_id") != task_id):
        raise ValueError("review source identity verification failed")
    return ref, raw


def review_source_projection(drive_root: Any, task_id: str, digest: str,
                             start_char: Any = None, end_char: Any = None) -> Dict[str, Any]:
    """Read a physical author's exact host acceptance record, named by its digest.

    Host acceptance panels (``host_acceptance_source``) and the exact subject an
    older record's acceptance debt pinned qualify (both read-only history); no
    caller path, successor substitution or artifact-store search.
    """
    from ouroboros.artifacts import read_actor_source_bytes, text_source_range_projection

    unavailable = {"schema": 1, "kind": "task_review_source", "status": "unavailable"}
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        return {**unavailable, "reason": "source_ref_invalid"}
    try:
        from ouroboros.task_results import load_task_result

        debt = (load_task_result(drive_root, task_id, strict=True) or {}).get("acceptance_debt") or {}
        historical_ref = debt.get("source_ref") or {}
        if isinstance(historical_ref, dict) and historical_ref.get("sha256") == digest:
            ref, raw = historical_ref, read_actor_source_bytes(drive_root, task_id, historical_ref)
        else:
            ref, raw = host_acceptance_source(drive_root, task_id, digest)
        projection, reason = text_source_range_projection(raw.decode("utf-8"), unavailable["kind"], start_char, end_char)
        return {**(projection or unavailable), "task_id": task_id, "source_ref": ref,
                **({"reason": reason} if reason else {})}
    except (ValueError, TypeError, AttributeError, KeyError, UnicodeError):
        return {**unavailable, "reason": "source_identity_mismatch"}
    except (OSError, RuntimeError):
        return {**unavailable, "reason": "source_unavailable"}


def build_sealed_final_package(result_row: Any, final_text: str) -> Dict[str, Any]:
    """Seal recorded reply preparation and artifact facts, not delivery receipts.

    The manifest comes from the DURABLE task result the pipeline just stored
    (whose ``artifacts`` merge the run's own store with the files helpers
    returned to its task, said so on their rows: a run's own file may have
    one's name) via ``artifact_bundle_from_result``, which only re-stats
    existence on the already-known list — never an independent filesystem walk.
    """
    from ouroboros.delegate_folder_results import RESULT_KIND
    from ouroboros.outcomes import artifact_bundle_from_result
    from ouroboros.dialogue_provenance import is_presence_task

    row = result_row if isinstance(result_row, dict) else {}
    manifest = [
        {"name": record["name"], "size_bytes": int(record.get("size") or 0),
         "status": str(record.get("status") or ""),
         **({"returned_by_helper": True} if record.get("kind") == RESULT_KIND else {})}
        for record in (artifact_bundle_from_result(row).get("artifacts") or [])
        if isinstance(record, dict) and record.get("name")
    ]
    omitted = max(0, len(manifest) - _SEALED_MANIFEST_MAX_FILES)
    package = {
        "final_result_text": str(final_text or ""),
        "artifact_manifest": manifest[:_SEALED_MANIFEST_MAX_FILES],
        **({"artifact_manifest_omitted": omitted} if omitted else {}),
        "completion_observations": row.get("completion_observations") or {"status": "unavailable"},
        **({"terminal_host_notice": terminal_host_notice_text(row)} if terminal_host_notice_text(row) else {}),
    }
    if row.get("wake_silent") is True:  # the finish submitted no words; the retained ones are not speech
        package.update(final_result_text="", wake_silent=True, internal_terminal_text=str(row.get("result") or ""),
                       **({"owner_message_sent": True} if row.get("owner_message_sent") is True else {}))
    if is_presence_task(row):
        metadata = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
        # Remember the event-time body, not today's replay policy: a historical
        # host diagnostic may actually have reached an adapter before this fix.
        package["final_result_text"] = str(metadata.get("presence_result_text") or "")
        package["presence_delivery"] = {
            "reply_recorded": "presence_result_text" in metadata,
            "outcome": str(metadata.get("presence_outcome") or "unknown"),
            "work_ref": str(metadata.get("presence_work_ref") or ""),
            **{key: str(row.get(key) or "unknown") for key in ("terminal_origin", "status", "reason_code")},
        }
        package["internal_terminal_text"] = str(row.get("result") or final_text or "")
        if notice := terminal_notice_text(row):
            package["terminal_host_notice"] = notice
    elif (row.get("terminal_origin") == TERMINAL_ORIGIN_HOST_SALVAGE and row.get("terminal_provider_cause") in _BOOK_REFUSALS
          and row.get("wake_silent") is not True):
        package.update(final_result_text="", intermediate_result_text=str(row.get("result") or final_text or ""),
                       terminal_host_notice=terminal_notice_text(row))
    return package


def sealed_final_prompt_section(sealed_final: Dict[str, Any] | None) -> str:
    """Render the sealed package as mandatory ground truth for synthesis prompts: every recorded
    text whole; only the artifact manifest is bounded (``_SEALED_MANIFEST_MAX_FILES``, its omitted count named)."""
    if not isinstance(sealed_final, dict) or not sealed_final:
        return ""
    final_text = str(sealed_final.get("final_result_text") or "").strip() or "(empty final message)"
    rows = [
        f"- {path_for_prose(str(item.get('name')))} ({item.get('size_bytes')} bytes)"
        + (" [returned by a helper]" if item.get("returned_by_helper") else "")
        + (f" [{item.get('status')}]" if item.get("status") not in ("", "ready", None) else "")
        for item in (sealed_final.get("artifact_manifest") or [])
        if isinstance(item, dict) and item.get("name")
    ]
    omitted = int(sealed_final.get("artifact_manifest_omitted") or 0)
    if omitted:
        rows.append(f"- ... {omitted} more file(s) exist in the store (list bounded)")
    manifest_text = "\n".join(rows) if rows else "(no files in the artifact store)"
    observations = json_dumps_utf8(sealed_final.get("completion_observations") or {"status": "unavailable"},
                                   ensure_ascii=False, default=str)
    host_notice = str(sealed_final.get("terminal_host_notice") or "")
    introduction = (
        "Below are the final answer submitted for delivery and a host-built\n"
        "manifest of this task's durable artifact store (plain filesystem facts).\n"
        "Outcomes stated here OVERRIDE impressions from the error trace: if the\n"
        "trace suggests failure but this package shows a delivered result or\n"
        "artifact, describe the recovery honestly instead of declaring the\n"
        "deliverable missing.\n"
    )
    heading, presence_facts, internal_text = "Final result text (submitted for delivery):\n", "", ""
    presence = sealed_final.get("presence_delivery")
    if sealed_final.get("wake_silent") is True:
        heading, final_text = "Final result text:\n", (
            "(none from the finish: this run sent its own messages earlier; its silent finish sent none)"
            if sealed_final.get("owner_message_sent") is True else
            "(none: the run finished silently; no model words were submitted)")
        if raw := str(sealed_final.get("internal_terminal_text") or ""):
            internal_text = "Internal run result (retained, never sent to the owner):\n" + raw + "\n"
    if partial := sealed_final.get("intermediate_result_text"):
        introduction = "The work stopped before it submitted a final answer. The host retained its intermediate output.\n"
        heading, final_text = "Final result text:\n", "(none submitted)"
        internal_text = "Retained intermediate output:\n" + str(partial) + "\n"
    if isinstance(presence, dict):
        introduction = (
            "The recorded automatic-reply body was prepared for the Presence adapter;\n"
            "it is not a provider delivery receipt. Preserve its recorded origin and task status.\n"
            "Internal terminal text is diagnostic evidence, not an authored external reply.\n"
            "Historical host-origin reply bodies remain historical facts, not proof of delivery.\n"
        )
        heading = "Recorded automatic-reply body:\n"
        presence_facts = "Recorded Presence facts:\n" + json.dumps(presence, ensure_ascii=False) + "\n"
        if not presence.get("reply_recorded"):
            final_text = "(automatic reply record unavailable)"
        raw = str(sealed_final.get("internal_terminal_text") or "")
        if raw and raw != str(sealed_final.get("final_result_text") or ""):
            internal_text = "Internal terminal text (separate from the automatic reply):\n" + raw + "\n"
    return (
        "## Sealed final outcome (host-attested ground truth)\n"
        + introduction +
        "An empty final answer, manifest, or observation section is not evidence that no action occurred.\n"
        "Tool success records a submitted/queued action, not a chat receipt or proof the owner received it.\n"
        "Skill readiness is current task-related state; it does not attribute an owner's click to this task.\n"
        "Use the inline counts/results and coverage below; source refs are for later agent readers,\n"
        "not additional evidence you have read. Omitted or unavailable facts remain unknown.\n"
        + presence_facts + heading + f"{final_text}\n" + internal_text
        + (f"Host-authored terminal notice (separate from the model answer):\n{host_notice}\n" if host_notice else "") +
        "Artifact store manifest (task_results/artifacts/<task_id>/):\n"
        f"{manifest_text}\nTask completion observations:\n{observations}\n\n"
    )


def artifact_store_roots(canonical_root: Any, task_id: str, *, task: Any = None,
                         child_root: Any = None) -> List[pathlib.Path]:
    """The task's artifact store directories: the canonical one and, for a split root, the child drive's.

    The child drive is the caller's when it knows it (the pipeline's ``env.drive_root``),
    else the task row's (``child_drive_root`` / ``drive_root``, the supervisor's own
    resolution of a running task's drive), else the durable result's; the same store
    named twice is listed once. Fail-soft: an unreadable result adds no store.
    """
    from ouroboros.headless import ARTIFACTS_DIR

    row = task if isinstance(task, dict) else {}
    child = str(child_root or row.get("child_drive_root") or row.get("drive_root") or "").strip()
    if not child and canonical_root:
        try:
            from ouroboros.task_results import load_task_result

            stored = load_task_result(pathlib.Path(canonical_root), str(task_id)) or {}
            child = str(stored.get("child_drive_root") or stored.get("headless_child_drive_root")
                        or stored.get("drive_root") or "").strip()
        except Exception:
            log.debug("artifact store roots: durable child drive unreadable for %s", task_id, exc_info=True)
    stores: List[pathlib.Path] = []
    for root in (str(canonical_root or ""), child):
        store = pathlib.Path(root) / ARTIFACTS_DIR / str(task_id)
        if root and store.resolve(strict=False) not in [known.resolve(strict=False) for known in stores]:
            stores.append(store)
    return stores


def rescued_files_fact(task_id: str, stores: List[pathlib.Path]) -> Dict[str, Any]:
    """How many deliverable files the task's artifact stores hold (TZ-2 C2).

    Each distinct store is read by the shared unmeasured listing
    (``artifacts.collect_task_artifact_records(measure=False, strict=True)``), so a
    store's metadata, receipt stream, staged inputs and source handles are never
    counted, a registration whose file is gone is not a file, and an unregistered
    output is. The listing reads only the registration's content; the confined walk
    opens each deliverable for its kind and size, but none is read, hashed, copied or
    registered, and the fact says so (``hash_computed``). ``state`` is
    ``positive``, ``zero`` (every store was listed and holds none; a store never
    created is one nothing was written to) or ``unknown`` (a store could not be
    listed — ``count`` is then what the listed stores held, a floor, never a total).
    The count is physical files per store: the same name in two stores is two
    listed files, never assumed to be one copy. Never raises.
    """
    rows: List[Dict[str, Any]] = []
    for store in stores:
        try:
            count, readable = _listed_file_count(task_id, pathlib.Path(store)), True
        except Exception:
            count, readable = 0, False
        rows.append({"store": str(store), "count": count, "readable": readable})
    total = sum(int(row["count"]) for row in rows)
    unreadable = not rows or any(not row["readable"] for row in rows)
    state = "unknown" if unreadable else ("positive" if total else "zero")
    return {"count": total, "state": state, "hash_computed": False, "stores": rows}


def _listed_file_count(task_id: str, store: pathlib.Path) -> int:
    """Deliverables the shared listing finds in ``store``; raises when it cannot vouch for them.

    The listing reads a missing store as empty; the store's own ``lstat`` decides
    first, so only a store that is not there counts as zero, never a file or link.
    """
    from ouroboros.artifacts import collect_task_artifact_records, task_artifact_dir_path

    drive = store.parents[2]
    if task_artifact_dir_path(drive, task_id) != store:
        raise ValueError(f"{store} is not task {task_id}'s artifact store")
    try:
        mode = os.lstat(store).st_mode
    except FileNotFoundError:
        return 0
    if not stat.S_ISDIR(mode):  # a file or a link where the store directory should be
        raise NotADirectoryError(str(store))
    return len(collect_task_artifact_records(drive, task_id, measure=False, strict=True))


def rescued_files_sentence(fact: Dict[str, Any], *, typed: bool = False) -> Any:
    """Say the file count and its state in English or as a template with a literal count; no hashes are computed."""
    state, count = str(fact.get("state") or "unknown"), int(fact.get("count") or 0)
    noun = "store" if len(fact.get("stores") or []) <= 1 else "stores"
    summary = {
        "positive": f"{{n}} listed in the task's artifact {noun}",
        "zero": f"none — listing the task's artifact {noun} found no files",
    }.get(state, "unknown — a task artifact store could not be listed" + ("; {n} listed before the failure" if count else ""))
    said = f"Files rescued: {summary} (hashes not computed)."
    return {"template": said, "values": {"n": str(count)} if "{n}" in summary else {}} if typed else said.format(n=count)


def _quota_effect_address(tool: str | None, meta: Any) -> str | tuple | None:
    """Distinct exact addresses: a video attempt, or a Plan ask number and its ledger record id."""
    if not isinstance(meta, dict):
        return None
    if tool in ("generate_video", "recover_video"):
        attempt = meta.get("video_attempt_id")
        return attempt if isinstance(attempt, str) and attempt else None
    ask, record = meta.get("plan_ask_id"), meta.get("plan_ask_record")
    return (ask, record) if tool == "plan_task" and all(isinstance(v, str) and v for v in (ask, record)) else None


def _prior_tool_allows_quota_continue(call: Any, proven: Any = frozenset()) -> bool:
    """Tool return is not external settlement; ``proven`` holds only the effects corroborated by the trace walk."""
    if not isinstance(call, dict) or not (tool := call.get("tool")):
        return False
    status = call.get("status")
    code, result_status = call.get("tool_result_code"), call.get("tool_result_status")
    if not status or status in ("unknown", "executor_error") or code in ("EXECUTOR_ERROR", "IMAGE_OUTCOME_UNKNOWN"):
        return False
    meta = call.get("tool_result_meta", {})
    # Older Restart receipts already name the lost ACK.
    if (not isinstance(meta, dict) or meta.get("owner_pause_not_started") is False
            or meta.get("backend_settled") is False or meta.get("restart_status") == "unconfirmed"):
        return False
    if "timeout" in (status, result_status) or code == "MCP_TIMEOUT":
        # Older MCP timeouts did not distinguish joined cleanup in the no-send bit alone.
        return (status == result_status == "timeout" and code == "MCP_TIMEOUT"
                and meta.get("mcp_call_not_sent") is True
                and meta.get("operation_outcome") == "completed_no_effect")
    outcome = meta.get("operation_outcome")
    if tool == "finish_task":
        return outcome == "completed_no_effect"
    if "operation_outcome" in meta or code in ("VIDEO_GENERATION_PENDING", "VIDEO_RATE_LIMITED",
                                               "VIDEO_RECIPIENT_UNPROVEN"):
        return outcome in ("completed", "completed_no_effect") or (
            outcome == "unknown" and _quota_effect_address(tool, meta) in proven)
    if tool == "plan_task" and call.get("tool_result_status", status) == "ok":
        # Only a read or a revision sends nothing: an ask or continuation saved without its stamped outcome proves no dispatch.
        return meta.get("plan_effect", call.get("plan_effect")) in ("read", "write")
    # A saved trace can predate the operation_outcome stamp but still carry its producer's facts.
    if ((meta.get("physical_dispatch") is True and meta.get("refused_step") is True)
            or (meta.get("target_files_changed") is True and "files_attempted" in meta
                and "files_changed" in meta and meta["files_changed"] is None)):
        return False
    # Generic errors prove no settlement; admission checks live writers separately.
    return call.get("tool_result_status", status) in ("ok", "blocked", "unavailable")


def _recorded_plan_asks(at: Any, asks: set) -> bool:
    """One read of the task's plan record at the finish (``plan_ask.state_location``); an unreadable one proves nothing.
    An addressed ask is the one holding that number AND ledger record id: made before the ask was recorded and sent
    (``plan_ask.dispatch_ask``), the id tells it from a later ask reusing the number after a lost record. Each seat's
    current operation has a recorded status and is neither lost after the hand-off nor awaiting its receipt (the rule of
    the stamp, ``plan_review._publish``); each operation a continuation superseded (``reopen_participant``) is settled."""
    from ouroboros import plan_record

    try:
        root, task_id = at
        record = plan_record.load_plan_record(root, str(task_id or ""))
    except Exception:
        return False
    statuses = plan_record.PARTICIPANT_STATUSES
    by_address = {(ask.get("ask_id"), ask.get("record_id")): ask for ask in record.get("asks") or ()}

    def known(p: Dict[str, Any]) -> bool:
        return (p.get("status") in statuses and not plan_record.awaits_dispatch(p)
                and not (p.get("status") == "pending" and p.get("unresolved"))
                and all(isinstance(o, dict) and o.get("status") in statuses - {"pending"} for o in p.get("prior_operations") or ()))

    return all(bool((by_address.get(address) or {}).get("participants")) and all(map(known, by_address[address]["participants"]))
               for address in asks)


def _prior_tools_allow_quota_continue(calls: List[Any], plan_record_at: Any = None) -> bool:
    """Only a later typed recovery of the same video attempt can settle a prior outstanding take here.
    An unknown Plan dispatch still needs the task's addressed plan record, read once if no other effect blocks."""
    asks, videos = set(), set()
    for call in reversed(calls):
        tool, meta = (call.get("tool"), call.get("tool_result_meta")) if isinstance(call, dict) else (None, None)
        address = _quota_effect_address(tool, meta)
        if _prior_tool_allows_quota_continue(call, videos):
            if tool == "recover_video" and address and meta.get("operation_outcome") in ("completed", "completed_no_effect"):
                videos.add(address)
        elif isinstance(address, tuple) and _prior_tool_allows_quota_continue(call, {address}):
            asks.add(address)
        else:
            return False
    return not asks or (plan_record_at is not None and _recorded_plan_asks(plan_record_at, asks))


def _terminal_resource_observation(usage: Dict[str, Any], reason_code: str,
                                   trace: Dict[str, Any] | None, attempt: Any, plan_record_at: Any = None) -> Dict[str, Any]:
    """Keep terminal wait diagnosis separate from proof of non-dispatch across all attempted routes."""
    refusal = usage.get("resource_refusal")
    if reason_code != "resource_refusal_no_resend" or not isinstance(refusal, dict):
        return {}
    fields = {"reason": refusal.get("reason"), "transport_reason": refusal.get("transport_reason")}
    current = usage.get("_quota_round")
    if not isinstance(current, dict):
        return fields
    ids = current.get("attempt_ids")
    selected = refusal.get("physical_attempt_id")
    round_idx = refusal.get("round")
    trace = trace if isinstance(trace, dict) else {}
    calls, candidate = trace.get("tool_calls"), trace.get("delivery_candidate")
    forced = trace.get("forced_finalization")
    # The round was stamped before composing the host notice. Ignore only that exact candidate.
    host_notice_candidate = (
        isinstance(candidate, dict) and isinstance(forced, dict)
        and forced.get("source") == forced.get("reason_code") == reason_code
        and isinstance(digest := candidate.get("content_sha256"), str) and bool(digest)
        and forced.get("candidate_sha256") == digest
        and type(revision := candidate.get("revision")) is int and revision > 0
        and type(forced.get("candidate_revision")) is int
        and forced["candidate_revision"] == revision
    )
    if (type(attempt) is int and attempt >= 0 and type(current.get("attempt")) is int and current["attempt"] == attempt
            and type(round_idx) is int and round_idx > 0 and type(current.get("round")) is int and current["round"] == round_idx
            and isinstance(ids, (list, tuple)) and isinstance(selected, str) and selected and selected in ids
            and refusal.get("temporary") is True and fields["transport_reason"] == "quota"
            and usage.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE and not usage.get("_pending_transport_outcome")
            and isinstance(calls, list) and (not candidate or host_notice_candidate)
            and _prior_tools_allow_quota_continue(calls, plan_record_at)):
        fields["unstarted_request"] = {"attempt": attempt, "round": round_idx}
        if project := usage.get("_quota_moved_presence_project"):
            fields["moved_presence_project"] = project
    return fields


def model_execution_projection(usage: Dict[str, Any], *, reason_code: str = "", trace: Dict[str, Any] | None = None,
                               attempt: Any = None, plan_record_at: Any = None, standard_attempt: Any = None) -> Dict[str, Any] | None:
    """Project the ordinary solve response or terminal resource observation, not post-task authorship.
    ``plan_record_at`` is the task's plan record location, ``(root, task_id)``, read only for a quota Continue
    candidate whose last obstacle is a saved Plan ask's unknown dispatch outcome. ``standard_attempt``: the physical
    attempt this projection is (``source_task_attempt``, a first direct turn's 0), else the loop's ``_task_attempt``."""
    initial = usage.get("initial_model_request")
    initial = initial if isinstance(initial, dict) else {}
    calls = usage.get("llm_call_refs")
    call = next((row for row in reversed(calls if isinstance(calls, list) else [])
                 if isinstance(row, dict) and row.get("usable_solve_response") is True
                 and row.get("llm_call_id")), {})
    resource = _terminal_resource_observation(usage, reason_code, trace, attempt, plan_record_at)
    from ouroboros.lead_fact import PROCESSING_LAST_KEY, STANDARD_RETRY_KEY, receipt_fact

    # The owner's own facts of this attempt (never a Place's row or payload: ``owner_only_execution``): its provider
    # answered the host's Standard retry, also when that answer failed or the solve had no usable response; its newest
    # own receipt, independent of that mark.
    own = standard_attempt if type(standard_attempt) is int and standard_attempt >= 0 else usage.get("_task_attempt")
    retried = type(own) is int and usage.get(STANDARD_RETRY_KEY) == own
    receipt = receipt_fact(usage.get(PROCESSING_LAST_KEY))
    if not initial and not call and not resource and not retried:
        return None
    return {
        "requested_model": initial.get("model"),
        "requested_use_local": initial.get("use_local"),
        "used_model": call.get("model"),
        "reported_model": call.get("reported_model"),
        "used_local": call.get("use_local"),
        "provider": call.get("provider"),
        "llm_call_id": call.get("llm_call_id"),
        # The host's OWN last typed failure, beside the model it was running.
        # A nanny that died on its own lane used to be reported by the reviewer
        # role it played, so its death read as the delegated leaf's fault (I9).
        "last_llm_error_kind": usage.get("_last_llm_error_kind") or None,
        "source": "usable_solve_response" if call else "not_observed",
        **({"resource_refusal": resource} if resource else {}),
        **({"standard_retry": True} if retried else {}),
        **({"processing": receipt} if receipt else {}),
    }


def saved_presence_quota_project(task: Dict[str, Any], ctx: Any) -> Dict[str, Any] | None:
    """A verified move in its worker, {} for known unmoved text, None for unreadable or ineligible work."""
    metadata, task_id = task.get("metadata"), task.get("id")
    if (ctx is None or task.get("source") != "presence" or not task.get("_presence_turn") or not task_id
            or not isinstance(metadata, dict) or not isinstance(metadata.get("presence"), dict)
            or metadata.get("execution_transport") is not None):
        return None
    from ouroboros.presence_carrier import moved_text_turn_binding
    from ouroboros.store import StoreError
    from ouroboros.task_carrier import execution_owner
    from ouroboros.tool_access import canonical_data_root

    try:
        binding = moved_text_turn_binding(canonical_data_root(ctx), task_id, metadata)
    except (OSError, StoreError, ValueError):
        return None
    if binding and execution_owner(task).get("kind") == "pooled" and metadata.get("presence_request_waits") is False:
        return {"project_id": binding["project_id"], "chat_id": binding["project_chat_id"]}
    return None if binding else {}


def moved_presence_quota_project(record: Dict[str, Any]) -> Dict[str, Any]:
    """Read the attempt-bound destination; older or claimed Presence event retries never compete."""
    if record.get("source") != "presence" or record.get("presence_retry_next"):
        return {}
    metadata = record.get("metadata")
    if (not isinstance(metadata, dict) or metadata.get("presence_request_waits") is not False
            or metadata.get("execution_transport") is not None
            or metadata.get("presence_retry_proof")):
        return {}
    observed = record.get("model_execution")
    refusal = observed.get("resource_refusal") if isinstance(observed, dict) else None
    project = refusal.get("moved_presence_project") if isinstance(refusal, dict) else None
    if not isinstance(project, dict) or not isinstance(project.get("project_id"), str) or not project["project_id"]:
        return {}
    chat = project.get("chat_id")
    return {"project_id": project["project_id"], "chat_id": chat} if type(chat) is int and chat > 0 else {}


def promoted_project_work_id(record: Dict[str, Any]) -> str:
    """An admitted promotion or its origin carried on the verified Continue binding, never a room-name guess."""
    task_id, project_id = record.get("task_id"), record.get("project_id")
    if not isinstance(task_id, str) or not task_id:
        return ""
    if moved_presence_quota_project(record):
        return task_id
    if not isinstance(project_id, str) or not project_id or record.get("_is_direct_chat") is True:
        return ""
    if record.get("source") in ("promote_chat_to_task", "presence_promote"):
        return task_id
    admission = record.get("continuation_admission")
    binding = admission.get("binding") if isinstance(admission, dict) else None
    origin = binding.get("promoted_project_work_id") if isinstance(binding, dict) else None
    if not isinstance(origin, str) or not origin:
        return ""
    from ouroboros.owner_continue import VERB, binding_sha

    return origin if (binding.get("verb") == VERB and binding.get("successor_task_id") == task_id
                      and binding.get("project_id") == project_id and binding.get("chat_id") == record.get("chat_id")
                      and admission.get("binding_sha256") == binding_sha(binding)) else ""


def quota_continue_cause(result: Dict[str, Any]) -> str:
    """The observed, recoverable quota case for promoted Project work, never an inline retry policy."""
    owner = result.get("execution_owner")
    observation = result.get("model_execution")
    if not isinstance(owner, dict) or not isinstance(observation, dict):
        return ""
    resource = observation.get("resource_refusal")
    if not isinstance(resource, dict):
        return ""
    request = resource.get("unstarted_request")
    if not isinstance(request, dict):
        return ""
    attempt = request.get("attempt")
    if (owner.get("kind") == "pooled" and owner.get("task_id") == result.get("task_id")
            and result.get("terminal_origin") == TERMINAL_ORIGIN_HOST_NOTICE
            and not result.get("finalization_recovery") and not result.get("delegated_runs_unreconciled")
            and type(request.get("round")) is int and request["round"] > 0
            and resource_refusal_cause(result, "resource_refusal_no_resend") == "subscription_window_exhausted"
            and type(result.get("task_attempt")) is int and type(attempt) is int
            and type(owner.get("task_attempt")) is int and attempt == result["task_attempt"] == owner["task_attempt"]
            and promoted_project_work_id(result)):
        return "subscription_window_exhausted"
    return ""


def resource_refusal_cause(record: Dict[str, Any], reason: str) -> str:
    """Project the typed quota diagnosis without turning it into a Continue decision."""
    projection = record.get("model_execution")
    refusal = projection.get("resource_refusal") if isinstance(projection, dict) else None
    if reason == "resource_refusal_no_resend" and isinstance(refusal, dict) and refusal.get("transport_reason") == "quota":
        return "subscription_window_exhausted"
    return reason


def build_swarm_efficiency(env: Any, task: Dict[str, Any]) -> Dict[str, Any] | None:
    """Observed fan-out from the root row, plus current subtree depth.

    Swarm intent with no observed fan-out stays explicit; requested counts and
    lanes never claim actual concurrency, dispatch lanes or child-wait time.
    Producer-owned facts need no shared-journal read. This explicit observation
    catches up legacy history; missing/damaged history cannot claim zero.
    """
    task_id = str(task.get("id") or task.get("task_id") or "")
    if not task_id:
        return None
    metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
    swarm_intent = metadata.get("subagents_mode") == "swarm"
    try:
        from ouroboros.swarm_rollup import load_swarm_rollup

        drive_root = getattr(env, "drive_root", None)
        if drive_root is None:
            return None
        from ouroboros.swarm_receipt import publish
        try:
            facts = load_swarm_rollup(drive_root, task_id)
        finally:
            if (not (task.get("parent_task_id") or metadata.get("parent_task_id"))
                    and str(task.get("root_task_id") or metadata.get("root_task_id") or task_id) == task_id):
                canonical = pathlib.Path(task.get("budget_drive_root") or drive_root)
                if canonical.resolve() != pathlib.Path(drive_root).resolve():
                    try:
                        load_swarm_rollup(canonical, task_id)
                    except Exception:
                        log.debug("canonical swarm history unavailable", exc_info=True)
                # Other known actors/usage still deserve a provisional receipt
                # when fan-out is unavailable. Publishing never repairs history.
                publish(canonical, task_id, task=task)
        child_ids = facts.get("child_ids", [])
        if not child_ids:
            if swarm_intent:
                # Absence proves neither a planned count nor a plain-task intent.
                return {
                    "intent_source": "swarm",
                    "planned": None,
                    "observed_started": 0,
                    "status": "no_fanout_observed",
                }
            return None
        rollup: Dict[str, Any] = {
            "subagent_count": len(child_ids),
            "fanout_count": facts.get("fanout_count", 0),
            "fanout_interval_sec_total": round(facts.get("fanout_interval_sec_total", 0), 3),
            "lanes_requested": facts.get("lanes_requested", []),
        }
        try:
            # A depth read failure must not erase observed fan-out.
            from ouroboros.depth_evidence import build_depth_summary
            from ouroboros.task_status import find_child_tasks

            canonical = pathlib.Path(task.get("budget_drive_root") or drive_root)
            rollup["depth"] = build_depth_summary(
                task.get("task_contract"),
                find_child_tasks(
                    canonical, parent_task_id=task_id, root_task_id=task_id,
                    scope="subtree", materialize_artifacts=False,
                ),
            )
        except Exception:
            log.debug("swarm depth summary failed", exc_info=True)
        if swarm_intent:
            rollup["intent_source"] = "swarm"
            rollup["requested_count"] = facts.get("requested_count", 0)
        return rollup
    except Exception:
        log.debug("swarm efficiency rollup failed", exc_info=True)
        return None
