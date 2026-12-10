"""Owner-message text plumbing for the main loop: plain-text extraction,
append-or-merge of user turns, stale-image eviction, owner-marked content,
owner-directive bookkeeping, round-progress text and checkpoint events.
Extracted from loop.py (v7 L-B split); loop.py re-exports every name."""

from __future__ import annotations

from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY, QUOTE_HANDLES_KIND, bound_host_row
from ouroboros.context_view_facts import CONTEXT_FACTS_NAME, FRESH_FACTS_KEY, size_refusal
from ouroboros.config import runtime_setting

import copy
import hashlib
import logging
from contextlib import nullcontext
from dataclasses import dataclass, field
import json
import pathlib
import queue
import time

from typing import Any, Dict, List, Optional, Tuple
from ouroboros.llm import LLMClient
from ouroboros.observability import timed_phase
from ouroboros.context_timing import timed_section
from ouroboros.llm_observability import emit_main_live_log
from ouroboros.utils import sanitize_tool_result_for_log


log = logging.getLogger("ouroboros.loop")
_BINDING = (HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY)  # a host row's type and its text's binding

# Closed set of typed source-acknowledgement refusals (never model prose).
ACK_OWNER_INPUT_UNREAD = "owner_input_unread"
ACK_SOURCE_NOT_OBSERVED = "source_not_observed"
ACK_OWNER_SOURCE_CHANGED = "owner_source_changed"
ACK_QUEUE_GENERATION_CHANGED = "queue_generation_changed"
# Not a refusal: a queue fact could not be read, so only known facts were compared.
ACK_QUEUE_STATE_UNKNOWN = "queue_state_unknown"
# The four facts a source selector renders and an acknowledgement compares.
OBSERVATION_FACTS = ("owner_source_sha256", "owner_generation", "fence_token", "queue_generation")


def _loop():
    """The parent loop module, read at call time.

    The loop's members stay monkeypatch-addressable at their historical
    ``ouroboros.loop`` bindings (tests rebind them there), so this leaf
    resolves every cross-reference through the module at each call instead
    of freezing whatever object a from-import saw at import time.
    """
    from ouroboros import loop

    return loop


def _emit_checkpoint_event(
    event_queue: Optional[queue.Queue],
    task_id: str,
    drive_logs: Optional[pathlib.Path],
    data: Dict[str, Any],
) -> None:
    """Emit one checkpoint: the producer's own durable rows first, then the one live frame.

    The worker writes its intermediate logs itself (owner decision 1A(3), 14 Oct
    2026): the row lands in ``events.jsonl`` — and in the dialogue store (the
    progress stream) when it is an explicit System row (``system_type == "task_checkpoint"``), which is
    what projects it into chat history — with the producer's own ``ts``, before
    the live ``log_event`` frame is queued. The supervisor's nested log branch
    only addresses and pushes that frame; the worker log sink suppresses the
    append's copy, so one checkpoint is one row set and one frame. The task's
    event endpoint (``log_addressing.TurnEventQueue``) stamps lineage and chat
    by value onto the row before it is written, so the durable copy is
    attributed the way the live one is. A row that could not be written is
    retained by the bounded process retry buffer and the frame still goes out.
    The next worker append/exit retries it without emitting another live frame.
    """
    from ouroboros import dialogue_store
    from ouroboros.utils import append_jsonl, utc_now_iso

    payload = {"ts": utc_now_iso(), "type": "task_checkpoint", "task_id": task_id, **data}
    stamp = getattr(event_queue, "stamp", None)
    if callable(stamp):
        stamp({"type": "log_event", "data": payload})
    if drive_logs:
        try:
            append_jsonl(drive_logs / "events.jsonl", payload)
            if payload.get("system_type") == "task_checkpoint":
                dialogue_store.append_quietly(drive_logs.parent, "progress", payload)
        except Exception:
            log.debug("Checkpoint row of %s not written; the live frame still goes out", task_id, exc_info=True)
    if event_queue is not None:
        emit_main_live_log(event_queue, payload, now=utc_now_iso)


def _extract_plain_text_from_content(content: Any) -> str:
    """Extract text from strings or multipart content for transcript sealing."""
    if isinstance(content, list):
        return "".join(block.get("text", "") for block in content if isinstance(block, dict))
    return content if isinstance(content, str) else "" if content is None else str(content)


def _append_or_merge_user_message(
    messages: List[Dict[str, Any]], text: str, *, slot: Any = None, kind: str = "", bound: str = "",
) -> None:
    """Append a user message, merging only when its tail is known unsent (``kind``: typed, never merged; ``bound``:
    host state that merges as untyped text does and otherwise stands as its typed row, bound to its text)."""
    _append_or_merge_user_content(messages, text, slot=slot, kind=kind, bound=bound)


def transcript_growth_signature(messages: List[Dict[str, Any]]) -> Tuple[int, int]:
    """(row count, tail content length): moves on every append AND every merge.

    A tuple, not a sum — the append-or-merge seam grows the tail in place, so a
    row count alone cannot tell whether the host has just spoken to Main.
    """
    return (len(messages), len(str(messages[-1].get("content") or "")) if messages else 0)


def _evict_stale_image_blocks(messages, *, incoming=0, owner_mode="max"):
    from ouroboros.context_images import evict_stale_image_blocks
    return evict_stale_image_blocks(messages, incoming=incoming, owner_mode=owner_mode)


def _append_or_merge_user_content(
    messages: List[Dict[str, Any]], content: Any, *, slot: Any = None, kind: str = "", stamp: Any = None,
    bound: str = "",
) -> None:
    """Append user content without flattening multipart blocks.

    ``slot`` is the execution slot the send observer parks the previous send's
    digests on (the loop's ToolContext). Merge only when that recorded send
    proves the tail absent; an unknown or sent tail stays intact. ``kind`` types
    the row at delivery (``context_budget.OWNER_WORDS_KIND``): a typed row is its
    own row, and nothing merges into a typed tail, so provenance never has to be
    recovered from text. ``stamp`` (else ``slot``) receives the eviction's origin. ``bound``: a host row whose
    merge is decided as for untyped content; a row of its own is typed and bound to its text (``bound_host_row``),
    and later text merges into it as into an untyped tail, which it then is again.
    """
    from ouroboros.context_compaction import _capsule_metadata

    tail = messages[-1] if messages and not _capsule_metadata(messages[-1])[0] else {}  # a capsule is one block
    plain = set(tail) <= {"role", "content"} or (  # the one bound kind that merges (``loop_round_limits``)
        tail.get(HOST_CONTEXT_KIND_KEY) == QUOTE_HANDLES_KIND and set(tail) <= {"role", "content", *_BINDING})
    from ouroboros.transcript_prefix import sanction_rewrite, unsent_in_previous_send

    if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") in ("image_url", "image") for b in content):
        owner_mode = getattr(getattr(stamp or slot, "context_fit_plan", None), "preferred_mode", "max")
        if _evict_stale_image_blocks([*messages, {"content": content}], owner_mode=owner_mode) and (stamp or slot) is not None:
            sanction_rewrite(stamp or slot, "image_eviction")
    if kind or not (messages and tail.get("role") == "user" and unsent_in_previous_send(slot, tail) and plain):
        # Typed words, unknown or sent content, any typed tail and a capsule stay intact (slot-less producers too).
        messages.append(bound_host_row(bound, content) if bound and isinstance(content, str) else
                        {"role": "user", **({HOST_CONTEXT_KIND_KEY: kind} if kind else {}), "content": content})
        return
    prior = messages[-1].get("content")
    if isinstance(prior, list):
        suffix = list(content) if isinstance(content, list) else [{"type": "text", "text": "\n\n---\n\n" + str(content or "")}]
        merged = list(prior) + suffix
    else:
        prior_text = prior if isinstance(prior, str) else str(prior or "")
        prefix = prior_text.rstrip() + "\n\n---\n\n" if prior_text else ""
        merged = (([{"type": "text", "text": prefix}] if prefix else []) + list(content)
                  if isinstance(content, list) else prefix + str(content or ""))
    from ouroboros.context_assembly_trace import move_contributions

    prior_row = messages[-1]
    messages[-1] = {**{key: value for key, value in prior_row.items() if key not in _BINDING}, "content": merged}
    move_contributions(slot, prior_row, messages[-1])


def _append_reply_context(messages, target, owner_ctx, *, root=None, owner_row=None):
    from ouroboros.chat_uploads import attachment_reply_context
    from ouroboros.context_budget import REPLY_CITATION_KIND, REPLY_SOURCE_SHA_KEY, host_row_intact
    from ouroboros.dialogue_provenance import excerpt_citation, program_reply_text

    if program := program_reply_text(target, root=root, owner_row=owner_row, room=getattr(owner_ctx, "current_chat_id", None)):
        messages.append(bound_host_row(REPLY_CITATION_KIND, program))
    elif not (citation := excerpt_citation(target)):
        if source := attachment_reply_context(target):
            messages.append(bound_host_row(REPLY_CITATION_KIND, source))
    else:
        from ouroboros.owner_words import attachments_line

        # The full source is a host row of its own, bound to its exact text (address, author, words and files). A later
        # citation of the same source adds only its own selection while a row bound to that same text is still exactly as
        # produced; with no such proof (a file known later, a read that now succeeds) the source is shown whole again.
        source = bound_host_row(REPLY_CITATION_KIND, "\n".join(part for part in (
            f"[Full source from {target.get('author') or 'author not recorded'} at {target['address']}]",
            target["text"] or "(source unavailable)", attachments_line(target.get("attachments"))) if part))
        if not any(row.get(HOST_CONTEXT_KIND_KEY) == REPLY_CITATION_KIND
                   and row.get(HOST_TEXT_SHA_KEY) == source[HOST_TEXT_SHA_KEY] and host_row_intact(row) for row in messages):
            messages.append(source)
        _loop()._append_or_merge_user_message(messages, citation, slot=owner_ctx, kind=REPLY_CITATION_KIND)
        messages[-1][REPLY_SOURCE_SHA_KEY] = source[HOST_TEXT_SHA_KEY]


def _append_addressed_reply_context(messages, owner_ctx, drive_root, reference, *, owner_row=None):
    """Cite the addressed row for direct input and program notes in the same room store."""
    from ouroboros.owner_words import reply_target

    root = getattr(owner_ctx, "budget_drive_root", None) or drive_root
    target = (owner_row or {}).get("_owner_reply_target") or reply_target(root, reference)
    _append_reply_context(messages, target, owner_ctx, root=root, owner_row=owner_row)
    return target


def _owner_marked_content(content: Any) -> Any:
    """Mark direct owner injections with the same priority tag as mailbox messages."""
    prefix = "[Message from my human]: "
    if isinstance(content, list):
        blocks = [dict(block) if isinstance(block, dict) else block for block in content]
        for block in blocks:
            if isinstance(block, dict) and str(block.get("type") or "") in {"text", "input_text"}:
                block["text"] = prefix + str(block.get("text") or "")
                return blocks
        return [{"type": "text", "text": prefix.rstrip()}] + blocks
    return prefix + str(content or "")


def _record_owner_directive(
    ctx: Any,
    *,
    source: str,
    content: Any,
    msg_id: str = "",
    origin: Optional[Dict[str, str]] = None,
    reply_to: Optional[Dict[str, str]] = None,
    carried: bool = False,
    words: Any = None,
    attachments: Any = None,
) -> None:
    """Retain the task-local owner corpus across transcript compaction.

    This is deliberately a provenance-preserving list, not a semantic decision
    parser: reviewers interpret the owner's verbatim words.  Structural control
    messages never call this helper. ``words``: the exact text a rendered ``content`` was delivered as (#2941).

    ``origin`` carries the typed ids the caller already holds (a task message's
    ``source_task_id``, and ``relayed_from_task_id`` when a parent relayed a
    sibling's words; an owner answer's card as ``source_task_id`` + ``quiz_id``): the row
    keeps them so every reader of this one corpus can tell a directive from a relayed
    proposal, and find an answer's question, without inferring it from the text.
    ``reply_to`` is the message these words reply to (``owner_words.reply_target``): its
    author's words beside them, carried with the row, never counted as my human's.
    ``carried``: words that reached this run unaddressed (a relayed quote, a drafted objective's
    corpus, a place event), kept but owing no reply. One source is one row (the same id or owner
    message); my human's direct delivery of words first carried makes that row owed, and the row
    keeps where a later copy's source proved its words end (``proved_words``).
    """
    if ctx is None:
        return
    if isinstance(content, str) and not content.strip() and not attachments:
        return
    if content in (None, [], {}):
        return
    directives = getattr(ctx, "_owner_directives", None)
    if not isinstance(directives, list):
        directives = []
        setattr(ctx, "_owner_directives", directives)
    stable_id = str(msg_id or "").strip()
    client, room = (str((origin or {}).get(key) or "") for key in ("client_message_id", "chat_id"))  # unique per room
    digest = (origin or {}).get("row_sha256")
    from ouroboros.safety_evidence import trusted_mail_kind
    direct_kind = trusted_mail_kind((origin or {}).get("mail_kind"), source=source) if not carried else ""
    for known in directives:
        if isinstance(known, dict) and (digest or known.get("row_sha256")):
            if digest != known.get("row_sha256"):
                continue
            if not carried:
                known.pop("carried", None)
                if direct_kind and known.get("source") == "owner_mailbox":
                    known["mail_kind"] = direct_kind
            from ouroboros.delegated_owner_projection import proved_words
            known.update(proved_words(known, words if isinstance(words, str) else content, origin or {}))
            return
        if isinstance(known, dict) and ((stable_id and str(known.get("msg_id") or "") == stable_id) or (
                client and str(known.get("client_message_id") or "") == client
                and room in ("", str(known.get("chat_id") or room)))):
            if not carried:
                known.pop("carried", None)
                if direct_kind and known.get("source") == "owner_mailbox":
                    known["mail_kind"] = direct_kind
            return
    try:
        frozen_content = json.loads(json.dumps(content, ensure_ascii=False, default=str))
    except (TypeError, ValueError):
        frozen_content = str(content)
    row = {"source": str(source or "owner"), "content": frozen_content,
           **({"words": words} if words is not None and words != frozen_content else {})}
    if stable_id:
        row["msg_id"] = stable_id
    for key, value in (origin or {}).items():
        if key == "mail_kind":
            if trusted := trusted_mail_kind(value, source=row["source"]):
                row["mail_kind"] = trusted
        elif key == "delivered":  # what a delivered copy verified (``verified_delivery``), kept whole; a non-record is dropped
            if isinstance(value, dict) and value:
                row[key] = dict(value)
        elif value:
            row[key] = str(value)
    if reply_to:
        row["reply_to"] = dict(reply_to)
    if attachments:
        from ouroboros.chat_uploads import stored_refs
        row["attachments"] = stored_refs(attachments)
    if carried:
        row["carried"] = True
    directives.append(row)


def append_addressed_task_message(messages, ctx, entry, task_id, event_queue, *,
                                  place_owner_words=False, recovered=False):
    """Project task-message provenance into the transcript and its review premises.

    Plan and acceptance share the principal's corpus. A host frame or descendant
    escalation is not a directive; a parent's relay remains the sibling's words,
    not the parent's. Independent roots and peers are context outside the corpus:
    owner_source_sha256, post-drain growth and acceptance do not gain owner words.
    The renderer keeps typed sender/relay attribution, including in live events.
    """
    from ouroboros.context_budget import OWNER_WORDS_KIND
    from ouroboros.owner_mailbox import CONTEXT_ONLY_TASK_PROVENANCES, deliver_task_message

    provenance = str(entry.get("provenance") or "ancestor_task")
    principal = provenance not in CONTEXT_ONLY_TASK_PROVENANCES
    if principal:
        _loop()._record_owner_directive(
            ctx, content=entry.get("text") or "", msg_id=str(entry.get("msg_id") or ""),
            source="relayed_peer_message" if provenance == "peer_via_ancestor" else "principal_task_message",
            origin={"source_task_id": str(entry.get("source_task_id") or ""),
                    "relayed_from_task_id": str(entry.get("relayed_from_task_id") or "")},
        )
    words = OWNER_WORDS_KIND if principal or place_owner_words else ""  # owned words do not fold as context
    history = "[Previous-attempt mailbox history; not a new delivery]\n" if recovered else ""
    deliver_task_message(entry, task_id, event_queue,
                         lambda text: _loop()._append_or_merge_user_message(messages, history + text, slot=ctx, kind=words))
    from ouroboros.context_assembly_trace import note_contribution  # the row this delivery reached, live or recovered

    arrival = entry.get("place_arrival") if isinstance(entry.get("place_arrival"), dict) else {}
    note_contribution(ctx, messages[-1], "place_arrival" if provenance == "place_event" else "task_mail",
                      source=arrival.get("source_event_id") or entry.get("msg_id"), form="containing_row")


def restore_acknowledged_task_mail(ctx, drive_root, messages, seen):
    """A from-start retry rebuilds its own held maps and ordinary same-tree input once, not as a new delivery."""
    from ouroboros.owner_mailbox import (
        KIND_TASK_MESSAGE, PROVENANCE_PEER_TASK, acknowledged_task_message_ids, drain_owner_entries,
    )

    attempt = getattr(ctx, "task_attempt", None)
    if type(attempt) is not int or attempt <= 1:
        return
    from ouroboros.owner_relay import held_owner_messages
    held = held_owner_messages(ctx, defer_persist=True)  # own maps before any writer, without opening a write here; built maps stay
    # This start restored no saved transcript: a row its record holds as having reached this work is told once more when
    # its carriage is read again, judged by this attempt's built input under its held receipt (``owner_relay.inject_carried``).
    ctx._untold_carried = {address: True for address, row in held.items()
                           if isinstance(row, dict) and isinstance(row.get("carried"), dict)
                           and not row["carried"].get("went_to") and not row["carried"].get("work_reply")}
    acked = acknowledged_task_message_ids(drive_root, ctx.task_id, attempt_key=attempt)
    if not acked:
        return
    for entry in drain_owner_entries(drive_root, ctx.task_id, include_acknowledged=True, kinds={KIND_TASK_MESSAGE}):
        mid = entry["msg_id"]
        if (mid in acked and mid not in seen and entry.get("source_task_id") and not entry.get("reply_to")
                and entry["provenance"] in {"ancestor_task", PROVENANCE_PEER_TASK, "peer_via_ancestor"}):
            append_addressed_task_message(messages, ctx, entry, ctx.task_id, None, recovered=True)
            seen.add(mid)  # suppress receipts' duplicate views; the durable ACK already exists


def _initialize_owner_directives(ctx: Any, messages: List[Dict[str, Any]]) -> None:
    """Capture the run's first user turn before system notices are added.

    Drafted and continued work seed the retained owner corpus. Ordinary stamped first
    turns are ``initial_user`` (``run_origin``'s ``owner_ingress``). Unstamped turns
    and host-composed ``ui_control`` turns use ``initial_text``. An agent-note opening stays outside this corpus. A late quiz or
    living-card press without words is ``owner_press``. A living form with words is
    ``owner_mailbox``. An unavailable living submission or an unresolved late quiz answer
    is ``owner_card_input``. A private Presence quiz with words uses ``owner_quiz_answer``. Confirmed place
    words and schedule text ride as ``place_confirmed`` and ``schedule_text`` outside
    the owner sources. The host uses the source for owner-input counting and to keep
    word verification to records of words. Models read the label beside the input when
    judging acceptance, Safety or the work's result.
    """
    existing = getattr(ctx, "_owner_directives", None)
    if isinstance(existing, list) and existing:
        return
    if getattr(ctx, "_admission_author", None):
        return  # the note is visible in the dialogue, not an opening owner input
    metadata = getattr(ctx, "task_metadata", None)
    metadata = metadata if isinstance(metadata, dict) else {}
    from ouroboros.answer_facts import answer_source, card_input, unrecorded_entry_input
    from ouroboros.delegated_owner_projection import COPY_EVENT, COPY_WORDS, door_words
    from ouroboros.dialogue_provenance import run_origin
    from ouroboros.owner_quiz import late_answer_ref, late_answer_owner_text
    from ouroboros.owner_continue import ROW_IDS, verified_delivery
    from ouroboros.owner_words import (
        OWNER_SOURCES, PLACE_CONFIRMED, SCHEDULE_ITEM_IDS, SCHEDULE_TEXT, answered_card_reply,
        place_confirmed_words, reply_target, scheduled_text_items, task_schedule_items,
    )
    from ouroboros.presence_message_facts import place_row_facts

    def schedule_text() -> None:  # the schedule this run fired from, then what its tree carried (a helper's field)
        for item in (*scheduled_text_items(metadata, getattr(ctx, "task_contract", None)), *task_schedule_items({"metadata": metadata})):
            _loop()._record_owner_directive(ctx, source=SCHEDULE_TEXT, content=item["content"], carried=True,
                                            origin={key: item.get(key) for key in SCHEDULE_ITEM_IDS})
    late = late_answer_ref(metadata.get("late_answer"))
    answered = ((late or {}).get("answer_snapshot") or {}).get("quiz") or {}
    if answered.get("presence_contact"):
        # The named owner ingress carries the host-bound answer snapshot: its human words are authority, the card
        # rides beside them; the source-work link in the model's frame and the external request are context.
        _loop()._record_owner_directive(ctx, source=answer_source(answered), content=late_answer_owner_text(answered),
                                      origin={"source_task_id": late["task_id"], "quiz_id": late["quiz_id"], "ts": answered.get("answered_at")},
                                      reply_to=answered_card_reply(answered, late["task_id"]), attachments=answered.get("attachments"))
        return
    author = metadata.get("objective_author")
    # A task/Continue order or a scheduler's frozen corpus, not the supplier's objective, seeds owner input.
    if ((isinstance(author, dict) and author.get("kind") in {"task", "continuation"})
            or (metadata.get("schedule_id") and metadata.get("owner_corpus"))):
        from ouroboros.safety_evidence import trusted_mail_kind
        from ouroboros.delegated_owner_projection import continuation_line, with_cited_events
        records = (metadata.get("budget_drive_root") or getattr(ctx, "budget_drive_root", None)
                   or getattr(ctx, "drive_root", None))
        for index, row in enumerate(with_cited_events(metadata.get("owner_corpus") or [],
                                                      continuation_line(records, metadata))):
            if isinstance(row, dict) and (row.get("source") in OWNER_SOURCES or row.get("source") in {PLACE_CONFIRMED, SCHEDULE_TEXT}):
                # Continue seeded its original in slot zero, with the address on the task: named by its source as
                # recorded, then read as the host reads it (a form whose typing went unrecorded is data).
                if index == 0 and row.get("source") == "origin_message" and not row.get("carried"):
                    from ouroboros.owner_words import _opening, _opening_identity
                    if _opening(row, metadata.get("origin_message_ref") or {}, first=True):
                        row = {**row, **_opening_identity(ctx, read=True)}
                row = unrecorded_entry_input(row)
                mail_kind = trusted_mail_kind(row.get("mail_kind"), source=row.get("source"))
                _loop()._record_owner_directive(
                    ctx, source=str(row["source"]), content=row.get("content"), words=row.get("words"),
                    msg_id=str(row.get("msg_id") or ""),
                    origin={**{key: row[key] for key in (*ROW_IDS[1:], *SCHEDULE_ITEM_IDS, COPY_EVENT, COPY_WORDS, "ts", "received", "basis", "cited") if row.get(key)},
                            **({"mail_kind": mail_kind} if mail_kind else {}),
                            **({"delivered": delivered} if (delivered := verified_delivery(row)) else {})},
                    reply_to=row.get("reply_to") if isinstance(row.get("reply_to"), dict) else None, carried=True,
                    attachments=row.get("attachments"),
                )
        schedule_text()
        return  # A drafted or scheduled objective is not an owner directive.
    focus, presence = metadata.get("focus") or {}, metadata.get("presence") or {}
    event = presence.get("event") or {}
    from ouroboros.presence_context import focus_owner_now
    if words := place_confirmed_words(focus_owner_now(ctx), presence.get("observed_text"), event.get("message")):
        # A place event from an account its connector account confirms now: my human's words, said where others can
        # hear, beside the frame as provenance (outside OWNER_SOURCES); an order exists only through a verified cite.
        from ouroboros.presence_message_facts import event_reader  # this turn's record keeps the replied words whole
        _loop()._record_owner_directive(ctx, source=PLACE_CONFIRMED, content=words, carried=True, **place_row_facts(
            event.get("conversation_id"), event.get("message"), source=event_reader(getattr(ctx, "task_id", ""))),
            msg_id=f"chat {focus.get('room_chat_id')} / {event.get('source_event_id') or ''}")
    for message in messages:
        if isinstance(message, dict) and str(message.get("role") or "") == "user":
            # The door's stamp names who started the run; a control's prompt is the host's words even then.
            composed = isinstance(author, dict) and author.get("kind") == "ui_control"
            stamped = run_origin({"metadata": metadata})["owner_ingress"] and not composed
            root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
            target = reply_target(root, metadata.get("reply_reference")) if stamped else {}
            # A late answer's head: my human's words with the card they answered, never the host's frame; a press
            # without words is their act, kept under the door's own message id and time.
            if stamped and (submitted := card_input(metadata, root, "initial_user")):
                from ouroboros.safety_evidence import opening_card_mail_kind
                door = metadata.get("origin_message_ref") or {}
                opening_kind = opening_card_mail_kind(submitted)
                _loop()._record_owner_directive(ctx, source=submitted["source"], content=submitted["content"],
                        reply_to=submitted.get("reply_to"), origin={**{key: door.get(key) for key in ("chat_id", "client_message_id", "ts", "row_sha256")},
                                                                   **{key: submitted.get(key) for key in ("source_task_id", "quiz_id")},
                                                                   **({"mail_kind": opening_kind} if opening_kind else {})},
                        attachments=submitted.get("attachments"))  # a late answer's Reply files, words or none
                break
            snapshot = (metadata.get("origin_message_snapshot") or {}) if stamped else {}
            content = message.get("content")
            if snapshot.get("placeholder_text"):
                content = ""
            elif snapshot.get("attachments") and isinstance(metadata.get("origin_message_text"), str):
                content = metadata["origin_message_text"]
            door = metadata.get("origin_message_ref") or {}  # its hash proves where my human's words end in the content
            _loop()._record_owner_directive(ctx, source="initial_user" if stamped else "initial_text", content=content,
                                            origin={"row_sha256": door["row_sha256"], **door_words(door, content)}
                                            if stamped and door.get("row_sha256") else None,
                                            attachments=snapshot.get("attachments"), reply_to=target or None)
            break
    schedule_text()


def owner_source_sha256(ctx: Any) -> str:
    """Address the retained exact owner corpus, independently of its meaning and of how a work order shows a copy."""
    from ouroboros.delegated_owner_projection import COPY_EVENT, COPY_WORDS

    rows = getattr(ctx, "_owner_directives", [])
    rows = [{k: v for k, v in row.items() if k not in (COPY_EVENT, COPY_WORDS)} if isinstance(row, dict) else row
            for row in (rows if isinstance(rows, list) else [])]
    return hashlib.sha256(json.dumps(rows, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":"), default=str).encode("utf-8")).hexdigest()


def _owner_rows(ctx: Any) -> List[Dict[str, Any]]:
    """The owner's own rows delivered to this run, in arrival order (never ``initial_text``, peers or carried words)."""
    from ouroboros.owner_words import OWNER_SOURCES

    return [row for row in getattr(ctx, "_owner_directives", None) or []
            if isinstance(row, dict) and row.get("source") in OWNER_SOURCES and not row.get("carried")]


def owner_input_revision(ctx: Any) -> int:
    """How many of the owner's own rows were delivered to this run (``_owner_rows``)."""
    return len(_owner_rows(ctx))


def owner_reply_scope(ctx: Any, *, prefix_size: int | None = None) -> dict | None:
    """Bind a frozen reply to this exact addressed prefix, not to an ordinal from another run."""
    rows = _owner_rows(ctx)
    size = len(rows) if prefix_size is None else prefix_size
    if type(size) is not int or not 0 <= size <= len(rows):
        return None
    body = json.dumps(rows[:size], ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return {"size": size, "sha256": hashlib.sha256(body.encode("utf-8")).hexdigest()}


OWNER_REPLY_OWED_REFUSAL = "owner_reply_owed: your human wrote after your last live message; answer before finishing silently"


def owner_reply_owed(ctx: Any) -> bool:
    """Owner rows arrived after this run's latest LIVE text send to my human (``tools/owner_delivery.py``).

    A failed or deferred send discharges nothing; queue admission is not a read receipt, and
    whether a sent line answered completely remains the author's judgment, not the host's.
    A direct Reply to this work (``work_reply``) is discharged only by its own answer: one
    answer does not close another work-reply relay's debt, and an ordinary message closes none;
    a first answer already kept discharges its own row by address (``discharge_reply_row``).
    """
    if any(relay.get("work_reply") is True for relay in (getattr(ctx, "_open_relays", None) or {}).values()):
        return True
    answered = set(getattr(ctx, "_answered_reply_rows", None) or ())
    return any(str(row.get("msg_id") or "") not in answered
               for row in _owner_rows(ctx)[int(getattr(ctx, "_owner_reply_revision", None) or 0):])


def discharge_reply_row(ctx: Any, relay: Dict[str, Any]) -> None:
    """A first answer that the outbox or history already holds for my human's Reply to this work answers that Reply's
    own row (``control_runtime._relay_answered``), in whatever order a run restored from before those sends meets them:
    its one direct source (``relay.source.address``, the row ``_first_answer_witness`` checks, never another quote)
    joins this turn's ``_answered_reply_rows``, so another unanswered owner row still holds a silent finish."""
    source = relay.get("source") if isinstance(relay.get("source"), dict) else {}
    if address := str(source.get("address") or ""):  # a list, as the checkpoint keeps it (``owner_wait``)
        ctx._answered_reply_rows = sorted({*(getattr(ctx, "_answered_reply_rows", None) or ()), address})


def work_reply_finish_hold(tools: Any, messages: List[Dict[str, Any]], content: str) -> bool:
    """Hold a regular finish while my human's direct Reply to this work is open and the work can answer it in its
    source room (``open_work_reply_ids``). Its local result is no answer to a question it was not keyed to: the host
    names the one way, ``send_user_message(reply_to_relay=...)``, and sends no words. The attempted final stands in
    the transcript before the notice. A stop is never held here; a forced rail cannot wait, its keyed words ride
    its one call (``commit_forced_work_replies``)."""
    from ouroboros.tools.control_runtime import open_work_reply_ids

    if not (ids := open_work_reply_ids(tools)):
        return False
    if content.strip():
        messages.append({"role": "assistant", "content": content})
    _append_or_merge_user_message(messages, (
        "[SYSTEM NOTICE] Completion held: work_reply_open: your human's Reply to this work has no answer in its source "
        "room yet. Answer each with send_user_message(reply_to_relay=<id>), then finish: " + ", ".join(map(repr, ids))))
    return True


def queue_inspection_unknown(ctx: Any, exc: BaseException) -> Dict[str, Any]:
    """The one typed stamp for a queue inspection that could not be read.

    Unknown queue state is not evidence that a new message arrived; the stamp is
    disclosed on the execution trace and returned for the caller's own record.
    """
    mark = {"status": "unknown", "reason": "queue_inspection_failed", "error_type": type(exc).__name__}
    trace = getattr(ctx, "_execution_trace", None)
    if isinstance(trace, dict):
        trace.setdefault("review_decision", {})["admission_inspection"] = mark
    return mark


def _acceptance_observation_state(ctx: Any) -> Dict[str, Any]:
    """Current ingress facts; the queue still owns the final compare-and-seal.

    The local facts are always computed. An inspect failure is caught HERE:
    ``queue_generation`` stays ``None`` and the state carries the non-rendered
    ``admission_inspection`` mark (the ``tool_count`` convention — it never
    changes the rendered selector row's bytes).
    """
    agent = getattr(ctx, "owner_message_admission_agent", None)
    token = getattr(ctx, "_task_acceptance_fence_token", None)
    inspect = getattr(ctx, "inspect_acceptance_fence", None)
    state: Any = {}
    unknown = None
    if token is not None and callable(inspect):
        try:
            state = inspect(token=str(token))
        except Exception as exc:
            unknown = queue_inspection_unknown(ctx, exc)
    facts = {
        "owner_source_sha256": owner_source_sha256(ctx),
        "owner_row_count": len(getattr(ctx, "_owner_directives", None) or ()),  # private: distinguish dialogue from a fence change
        "owner_generation": int(getattr(agent, "_owner_message_generation", 0) or 0) if agent else None,
        "fence_token": token,
        "queue_generation": int(state.get("owner_message_generation") or 0) if isinstance(state, dict) and state else None,
    }
    if unknown is not None:
        facts["admission_inspection"] = unknown
    return facts


def owner_authority_kinds(entries: List[Dict[str, Any]]) -> List[str]:
    """Typed kinds of drained mailbox entries that carry owner authority.

    Context-only task mail (a host system frame, a descendant's escalation, an
    independent task) wakes the mind but is not the owner's input — the same
    provenance boundary the ordinary drain uses for the owner corpus. Passive
    carriage (``owner_mailbox.passive_mail``: a row another work answers) neither
    wakes nor enters the corpus, so it never holds acceptance or the seal open.
    """
    from ouroboros.owner_mailbox import CONTEXT_ONLY_TASK_PROVENANCES, KIND_OWNER_TEXT, KIND_TASK_MESSAGE, passive_mail

    kinds: List[str] = []
    for entry in entries:
        if passive_mail(entry):
            continue
        kind, provenance = str(entry.get("kind") or KIND_OWNER_TEXT), str(entry.get("provenance") or "ancestor_task")
        if kind != KIND_TASK_MESSAGE or provenance not in CONTEXT_ONLY_TASK_PROVENANCES:
            kinds.append(f"{kind}:{provenance}" if kind == KIND_TASK_MESSAGE else kind)
    return kinds


def _pending_owner_input(ctx: Any) -> Tuple[List[str], List[Dict[str, Any]]]:
    """Unread owner-authority input as ``(direct kinds, entries)``, one peek over a COPY of the seen-set.

    The entries are exactly the ones ``owner_authority_kinds`` counts (the round top performs the real drain),
    so a caller can ask what they carry without a second read of the mailbox.
    """
    from ouroboros.owner_mailbox import drain_owner_entries

    incoming = getattr(ctx, "_acceptance_observation_incoming", None)
    direct = ["direct_incoming"] if incoming is not None and not incoming.empty() else []
    drive_root, task_id = getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or "")
    if drive_root is None or not task_id:
        return direct, []
    entries = [entry for entry in drain_owner_entries(
        pathlib.Path(drive_root), task_id, set(getattr(ctx, "_loop_mailbox_seen_ids", None) or ()),
        getattr(ctx, "task_attempt", None) or 1) if owner_authority_kinds([entry])]
    return direct, entries


def _pending_owner_input_kinds(ctx: Any, *, ids: bool = False) -> List[str]:
    """Unread owner-authority input a source acknowledgement must not hide (``ids``: the entries' ids instead of their
    kinds): a peek over a COPY of the seen-set (the round top performs the real drain)."""
    direct, entries = _pending_owner_input(ctx)
    return direct + ([str(entry.get("msg_id") or "") for entry in entries] if ids
                     else owner_authority_kinds(entries))


def _pending_quiz_comment(entry: Dict[str, Any]) -> bool:
    """A typed comment in an answered quiz; neither the asking task's label nor a secret-form outcome."""
    from ouroboros.owner_mailbox import KIND_QUIZ_ANSWER
    from ouroboros.owner_quiz import secret_outcome_block

    if entry.get("kind") != KIND_QUIZ_ANSWER or secret_outcome_block(entry) is not None:
        return False
    delivery = entry.get("quiz_delivery")
    block = delivery.get("answer_snapshot") if isinstance(delivery, dict) else None
    return isinstance(block, dict) and isinstance(block.get("comment"), str) and bool(block["comment"].strip())


def capture_acceptance_observation(
    ctx: Any, llm_trace: Dict[str, Any], incoming_messages: Any = None,
) -> Dict[str, Any]:
    """Call after ingress drain, immediately before Main sees the current turn.

    No source is acknowledged here. A later Main decision must name these exact
    retained bytes; arrivals during the model call remain unread ingress and
    yield ``{}``. An unknown queue state yields the full local observation: a
    good observation is never clobbered by a failed re-capture.
    """
    from ouroboros.loop_transport import _owner_signal_pending

    lock = getattr(ctx, "owner_message_admission_lock", None)
    with lock if lock is not None else nullcontext():
        observation: Dict[str, Any] = {}
        if not _owner_signal_pending(
            incoming_messages, getattr(ctx, "drive_root", None), str(getattr(ctx, "task_id", "") or ""),
            getattr(ctx, "_loop_mailbox_seen_ids", None), getattr(ctx, "task_attempt", None) or 1,
            owner_authority_only=True,
        ):
            observation = _acceptance_observation_state(ctx)
            observation["tool_count"] = len(llm_trace.get("tool_calls") or [])
        ctx._acceptance_observation = observation
        ctx._acceptance_observation_incoming = incoming_messages
        return dict(observation)


@dataclass(frozen=True)
class AcceptanceAck:
    """Typed outcome of one owner-source acknowledgement; truthy iff ``ok``.

    ``cause`` is one of the closed ``ACK_*`` refusals (empty when ok); ``unknown``
    is ``ACK_QUEUE_STATE_UNKNOWN`` when a queue fact could not be read (never a
    refusal); ``facts`` carries the observed and current facts and, for a
    refusal, what differed.
    """

    ok: bool
    cause: str = ""
    unknown: str = ""
    facts: Dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        return self.ok


def _observation_facts(observation: Any) -> Dict[str, Any]:
    observation = observation if isinstance(observation, dict) else {}
    return {key: observation.get(key) for key in OBSERVATION_FACTS}


def _record_acceptance_source_ack(ctx: Any, ack: AcceptanceAck, *, observed: Any, current: Any) -> AcceptanceAck:
    """One durable worker-side row per acknowledgement, independent of supervisor lag."""
    from ouroboros import task_pacing
    from ouroboros.utils import append_jsonl, utc_now_iso

    marks = [row.get("admission_inspection") for row in (observed, current)
             if isinstance(row, dict) and isinstance(row.get("admission_inspection"), dict)]
    meta = getattr(ctx, "_current_llm_call_meta", None)
    row = {
        "ts": utc_now_iso(), "type": "acceptance_source_ack",
        "task_id": str(getattr(ctx, "task_id", "") or ""),
        "round": meta.get("round") if isinstance(meta, dict) else None,
        "ok": ack.ok, "cause": ack.cause, "unknown": ack.unknown,
        "error_type": str(marks[0].get("error_type") or "") if marks else "",
        "observed": _observation_facts(observed), "current": _observation_facts(current),
        "pending_kinds": list(ack.facts.get("pending_kinds") or []),
        "pending_quiz_comment": bool(ack.facts.get("pending_quiz_comment")),
    }
    try:
        append_jsonl(task_pacing.acceptance_timing_events_path(ctx), row)
    except Exception:
        log.warning("acceptance_source_ack row could not be written for %s", row["task_id"], exc_info=True)
    ctx._acceptance_source_ack = ack
    return ack


@timed_phase("source_ack")
def acknowledge_acceptance_observation(ctx: Any, source_sha256: str) -> AcceptanceAck:
    """Advance only consumed ingress, never criteria or the review verdict.

    A pre-check over KNOWN facts: an unknown queue state is disclosed, never read
    as a change, and the fence generation advances only from a known value — the
    queue's compare-and-seal at ``end`` stays the single fail-closed authority.
    """
    observed = getattr(ctx, "_acceptance_observation", None)
    observed = observed if isinstance(observed, dict) else {}
    facts: Dict[str, Any] = {"named": source_sha256, "observed": _observation_facts(observed)}

    def refuse(cause: str, **detail: Any) -> AcceptanceAck:
        return AcceptanceAck(False, cause, "", {**facts, **detail})

    if observed.get("owner_source_sha256") != source_sha256:
        ack = refuse(ACK_SOURCE_NOT_OBSERVED, latest_observed_sha256=str(observed.get("owner_source_sha256") or ""))
        return _record_acceptance_source_ack(ctx, ack, observed=observed, current=None)
    direct, pending_entries = _pending_owner_input(ctx)
    if direct or pending_entries:
        pending = direct + owner_authority_kinds(pending_entries)
        return _record_acceptance_source_ack(
            ctx, refuse(ACK_OWNER_INPUT_UNREAD, pending_kinds=pending,
                        pending_quiz_comment=any(map(_pending_quiz_comment, pending_entries))),
            observed=observed, current=None)
    current = _acceptance_observation_state(ctx)
    facts["current"] = _observation_facts(current)
    unknown = ACK_QUEUE_STATE_UNKNOWN if any(
        isinstance(row.get("admission_inspection"), dict) for row in (observed, current)) else ""

    def known_differ(key: str) -> bool:
        return current[key] is not None and observed.get(key) is not None and current[key] != observed.get(key)

    if current["owner_source_sha256"] != observed["owner_source_sha256"] or known_differ("owner_generation"):
        ack = refuse(ACK_OWNER_SOURCE_CHANGED)
    elif current["fence_token"] != observed.get("fence_token") or known_differ("queue_generation"):
        ack = refuse(ACK_QUEUE_GENERATION_CHANGED)
    else:
        ctx._acceptance_ack_source_sha256 = source_sha256
        ctx._task_acceptance_owner_generation = current["owner_generation"]
        if current["queue_generation"] is not None:
            ctx._task_acceptance_fence_generation = current["queue_generation"]
        ack = AcceptanceAck(True, "", unknown, facts)
    return _record_acceptance_source_ack(ctx, ack, observed=observed, current=current)


def acceptance_observation_prompt(ctx: Any, observation: Dict[str, Any]) -> str:
    """Fresh exact-source selector for Main, not another semantic classifier."""
    if not observation:
        return ""
    candidate = getattr(ctx, "_delivery_candidate", None)
    retained = (
        "The retained complete answer remains available. " if candidate is not None
        else "When selecting a completion, use this source selector. "
    )
    # ``tool_count`` stays on the stored observation (delivery bounds material
    # tool indices with it) but changes every round, and the unknown-queue mark
    # is a host fact; rendering either would rewrite this message's bytes and
    # break prompt caches that reuse only a byte-prefix of the previous request
    # (issue #906).
    facts = {key: value for key, value in observation.items() if key in OBSERVATION_FACTS}
    offer = getattr(ctx, "_completion_offered", None) or {}
    draft_hash = offer.get("answer_sha256")
    return (
        "[ACCEPTANCE_SUBJECT_OBSERVATION]\n"
        + json.dumps(facts, ensure_ascii=False, sort_keys=True)
        + "\n" + retained + "In your ordinary decision, "
        "use acceptance_subject.owner_source_sha256 above to acknowledge this exact source. "
        "Keep effective_criteria/material_tool_indices when the subject is unchanged; "
        "supply complete effective_criteria or exact material_tool_indices when it changed, "
        "even if the answer text is unchanged. New read-only observations can matter. "
        "Raw owner messages stay evidence; their count is not a change in requirements. "
        "While a review is running, answer status questions through send_user_message "
        "and keep the retained deliverable; a short progress reply is not its replacement. "
        "This observation supersedes an earlier source selector, not the owner's words."
        + (f" Read the new input before choosing the unselected draft answer_sha256={draft_hash}. "
           "To keep it, use that hash and set acceptance_subject.owner_source_sha256 to the owner_source_sha256 "
           "shown above, even if the same hash is also shown as retained. Or give a complete revised answer."
           if draft_hash else "")
    )


def prepare_acceptance_observation(ctx: Any, trace: dict, incoming: Any, messages: list) -> None:
    """Capture the owner-source facts every round; while delivery control asks Main to select a
    completion, or one-shot facts returned its answer (it may still select one), append them when they
    changed (earlier rows stay for prefix caching)."""
    from ouroboros.delivery_facts import noted

    observed = capture_acceptance_observation(ctx, trace, incoming)
    if not (getattr(ctx, "_delivery_control_required", False) or getattr(ctx, "_completion_offered", None)
            or noted(getattr(ctx, "_delivery_candidate", None))):
        return
    note = acceptance_observation_prompt(ctx, observed)
    if not note:
        return
    latest = next((row for row in reversed(messages) if row.get("acceptance_observation")), None)
    if isinstance(latest, dict) and latest.get("content") == note:
        return  # the transcript already ends its observation history with these exact facts
    messages.append({"role": "user", "content": note, "acceptance_observation": True})


def _latch_final_answer_marker(llm_trace: Dict[str, Any], content: str | None) -> None:
    """Anytime capture of an explicit FINAL ANSWER marker; marker-only, never mined prose. The
    tool-call count stamp keeps the stale-answer invariant: later grounding invalidates this
    fallback unless the model emits a newer marker."""
    from ouroboros.outcomes import FINAL_ANSWER_MARKER, extract_final_answer

    text = content or ""
    answer = extract_final_answer(text)
    if not answer:
        if any(line.strip().startswith(FINAL_ANSWER_MARKER) for line in text.splitlines()):
            llm_trace.pop("best_valid_final_answer", None)
            llm_trace.pop("best_valid_final_answer_tools", None)
        return
    llm_trace["best_valid_final_answer"] = answer
    llm_trace["best_valid_final_answer_tools"] = len(llm_trace.get("tool_calls") or [])


def _visible_round_text(content: Any, *, strip: bool = True) -> str:
    """The round's visible assistant text as a plain string. ``content`` may be
    a string OR a list of typed blocks; collect the ``text`` of every block
    EXCEPT reasoning ones (Anthropic ``thinking``/``redacted_thinking``,
    Gemini ``part.thought``) — the exact complement of
    extract_display_reasoning. A regular Gemini part carries ``text`` with NO
    ``type``, so key on the ABSENCE of a reasoning marker (not ``type ==
    'text'``) to avoid dropping real answer text; a non-empty block list never
    stringifies to a raw repr, and a thinking-only list correctly reads as 'no
    visible text' (narration falls back to readable reasoning). Salvage can keep
    the exact whitespace."""
    if isinstance(content, list):  # reasoning/thinking blocks are display reasoning, not visible answer text
        content = "".join(b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str)
                          and str(b.get("type") or "") not in ("thinking", "reasoning", "redacted_thinking")
                          and b.get("thought") is not True)
    return (content.strip() if strip else content) if isinstance(content, str) else ""


def shown_round(author: Any, content: Any, msg: Dict[str, Any], *, replay: bool = False) -> Tuple[Any, Dict[str, Any]]:
    """``(content, msg)`` for ``_emit_round_progress`` at a model round's first showing: its visible words with a
    rejected Mermaid diagram repaired once, keyed by the call that wrote them (``mermaid_repair``; ``replay`` only
    reads its row). ``msg`` and the transcript keep the words as written; a later showing passes them unchanged."""
    from ouroboros.llm_messages import DISPLAY_KEY
    from ouroboros.mermaid_repair import delivered_text

    display = msg.get(DISPLAY_KEY)
    visible = _visible_round_text((display.get("text") or "") if isinstance(display, dict) else content)
    shown = delivered_text(author, visible, field="progress", replay=replay) if visible else visible
    return (content, msg) if shown == visible else (shown, {"content": shown})


def _round_words(ctx: Any, content: Any, msg: Dict[str, Any], *, replay: bool = False) -> Optional[tuple]:
    """``shown_round``'s words, or None when their repair's row or shown words can be neither read nor recorded
    (``mermaid_repair.UNREADABLE``): a round's progress is an optional showing, so no undetermined words are shown, the
    transcript keeps them as written and the round goes on. A first showing still meets a control that closed
    meanwhile first (``mermaid_repair.controls_met``); money and authority refusals are never this."""
    from ouroboros import mermaid_repair

    try:
        return shown_round(ctx, content, msg, replay=replay)
    except mermaid_repair.UNREADABLE:
        log.warning("A round's words are not shown: their Mermaid repair's row is unreadable", exc_info=True)
        if not replay:
            mermaid_repair.controls_met(ctx)
        return None


def show_round(limit: Any, content: Any, msg: Dict[str, Any], emit_progress, *, transport_wait: Any = None,
               emit: Any = None, batch: Any = None) -> Optional[tuple]:
    """Show a round's words once (``emit``, default ``_emit_round_progress``) as ``shown_round`` gives them, after the
    caller saved its boundary, then run its ``batch`` (``loop._dispatch_tool_batch``). While a control or refusal the
    optional repair met holds, nothing shows: the batch closes NOT STARTED, then a Pause parks (after it, or at an
    interim round's boundary) and the rest propagate. A held or warm park's Resume, or a launch lock an interim round
    waited for, returns here: the words show as the repair's row left them and the next round goes on. A terminal rail
    that ends that wait returns its result for the loop, nothing shown. Words no write or read could place are not
    shown, and the batch runs through its own checks (``_round_words``)."""
    from ouroboros.budget_pause import BudgetPauseRequested
    from ouroboros.loop_delivery import _merge_finalization_trace
    from ouroboros.loop_round_limits import _handle_model_wait_control
    from ouroboros.model_wait import ModelWaitInterrupted, pause_control_kind
    from ouroboros.usage_accounting import BillingAuthorityUnavailable, BudgetExceeded, ControlAuthorityUnavailable

    emit = emit or _emit_round_progress
    try:
        shown = _round_words(limit.tools._ctx, content, msg)
    except (ModelWaitInterrupted, BudgetPauseRequested, BudgetExceeded, BillingAuthorityUnavailable,
            ControlAuthorityUnavailable) as met:
        if batch is not None:
            batch(ended_by=met)  # a Pause parks after the closed batch (``post_batch``); the rest propagate
        elif not (isinstance(met, ModelWaitInterrupted) and pause_control_kind(met)):
            raise
        elif ended := _handle_model_wait_control(limit, met, transport_episode=transport_wait):
            return (*ended[:2], _merge_finalization_trace(limit.llm_trace, ended[2]))
        if (shown := _round_words(limit.tools._ctx, content, msg, replay=True)) is not None:
            emit(*shown, emit_progress, limit.llm_trace)
        return
    if shown is not None:
        emit(*shown, emit_progress, limit.llm_trace)
    if batch is not None:
        batch()


def _emit_round_progress(content: Any, msg: Dict[str, Any], emit_progress, llm_trace: Dict[str, Any]) -> None:
    """Emit redacted progress safely to users.

    Visible text is retained in ``reasoning_notes``. Provider reasoning stays
    display-only; the native message and transcript remain unchanged.

    Both emissions are the model's own words, so both carry ``narration=True``:
    this function is the single producer of model narration. Display reasoning
    also carries ``reasoning=True``: it is the model's thinking, shown whole in the
    card's details, while only visible text may name the card or its collapsed line.
    """
    from ouroboros.llm_messages import DISPLAY_KEY

    if isinstance(display := msg.get(DISPLAY_KEY), dict):  # the lane's projection: history bytes hold more
        content, msg = display.get("text") or "", {**msg, "reasoning": display.get("reasoning") or ""}
    visible_text = _visible_round_text(content)
    if visible_text:
        safe_text = sanitize_tool_result_for_log(visible_text)
        emit_progress(safe_text, narration=True)
        llm_trace["reasoning_notes"].append(safe_text)
    elif str(runtime_setting("OUROBOROS_REASONING_SUMMARY", "auto")).strip().lower() != "off":
        display_reasoning = LLMClient.extract_display_reasoning(msg)
        if display_reasoning:
            emit_progress(sanitize_tool_result_for_log(display_reasoning), narration=True, reasoning=True)


def _handle_text_response(
    content: Optional[str],
    llm_trace: Dict[str, Any],
    accumulated_usage: Dict[str, Any],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Handle LLM response without tool calls (final response).

    The answer is delivered as written; only its trace note, which feeds the stored
    trace summary, is redacted like the round narration (``_emit_round_progress``)."""
    content = content or ""
    if content.strip():
        llm_trace["reasoning_notes"].append(sanitize_tool_result_for_log(content).strip())
        from ouroboros.task_finalization import TERMINAL_ORIGIN_MODEL_FINAL

        accumulated_usage["terminal_origin"] = TERMINAL_ORIGIN_MODEL_FINAL
    return content, accumulated_usage, llm_trace


# ---------------------------------------------------------------------------
# The per-round context facts line (owner decisions 5A and 11 Oct 1A): one host
# row of room, money, time, nanny and tool facts, appended as the newest tail
# before the model call — the one every-round carrier, with no advice.
# ---------------------------------------------------------------------------


CONTEXT_FACTS_HEADER = "[CONTEXT_FACTS]"


def subagents_fact_line() -> str:
    """The room's current delegation choice belongs only to the round's dynamic tail."""
    from ouroboros import config
    from ouroboros.settings_integrity import actor_is_scheduled, live_subagents_mode, room_subagents_mode_applies
    from ouroboros.subagent_runtime import subagents_availability

    if not room_subagents_mode_applies():
        return ""
    try:
        settings = config.load_settings()
        if subagents_availability(settings) != "available":
            return "Subagents: Off — off in Settings"
        mode = live_subagents_mode(settings=settings)
        if mode == "auto" and actor_is_scheduled():
            return "Subagents: Auto — scheduled work"
        return f"Subagents: {mode.title()} — set by my human for this chat"
    except Exception:
        log.debug("Subagents fact unavailable for the facts line", exc_info=True)
        return "Subagents: unknown (room settings unavailable)"


def _build_context_facts(ctx: Any, *, money: Optional[Dict[str, Any]] = None, measured: bool = True,
                         focus_fact: str = "", subagents_fact: Optional[str] = None,
                         now: Optional[float] = None) -> tuple[str, Dict[str, Any]]:
    """Build the round's ``[CONTEXT_FACTS]`` text and its structured delta state (5A)."""
    from ouroboros.context_budget import OWNER_LOW_TARGET_TOKENS, delta_segment, facts_delta_baseline, over_target_cue
    from ouroboros.context_runtime_facts import round_clock_fact
    from ouroboros.context_source_view import superseded_host_fact
    from ouroboros.event_usage import format_cumulative_token_fact
    from ouroboros.loop_routes import priced_schemas
    from ouroboros.nanny_pacing import nanny_burn_fact
    from ouroboros.transcript_prefix import SCOPED_SANCTION_ATTR, cache_facts, reasoning_retirement_fact

    usage = ctx.accumulated_usage
    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    estimate = usage.get("_context_prompt_estimate") if measured else None
    reserve = usage.get("_context_reply_allowance_tokens")
    capacity = usage.get("_context_capacity_total_tokens") if measured else None
    target = usage.get("_context_target_total_tokens") if measured else None
    target_input = usage.get("_context_target_input_tokens") if measured else None
    if target_input is None and target is not None:
        profile = str(usage.get("_context_profile") or "")
        if profile == "owner_low" or (not profile and ctx.active_context_mode == "low" and int(target) == OWNER_LOW_TARGET_TOKENS):
            floor_hint = int(usage.get("_context_response_reserve_tokens") or reserve or 0)
            target_input = min(int(target), max(0, int(capacity) - floor_hint)) if capacity is not None else int(target)
    # The task's own anchor outranks comparable same-model witnesses; its largest accepted input floors W.
    anchor, anchor_round = usage.get("_context_anchor_input_tokens"), usage.get("_context_anchor_round")
    accepted = usage.get("_context_accepted_input_tokens") if measured else None
    from ouroboros.context_anchor import refused_input
    refused = refused_input(usage, getattr(ctx, "context_fit_plan", None)) if measured else None
    from ouroboros.lead_fact import model_fact_words
    from ouroboros.context_view_facts import largest_parts, largest_parts_text, memory_facts, mode_words, window_fact
    carried, over_active, cue_shown = facts_delta_baseline(ctx.messages)
    scoped_rebuild = bool(getattr(tool_ctx, SCOPED_SANCTION_ATTR, None) or getattr(ctx, SCOPED_SANCTION_ATTR, None))
    if scoped_rebuild or (usage.get("_context_anchor_rewritten") and anchor_round is not None
                          and int(anchor_round) == int(ctx.round_idx) - 1):
        carried, over_active, cue_shown = {}, False, ""
    mode_seg = f"mode {mode_words(getattr(ctx, 'context_fit_plan', None), ctx.active_context_mode)}"
    model_seg = model_fact_words(tool_ctx, ctx.active_model)
    delta_state: Dict[str, Any] = {}
    round_seg = _round_fact(ctx, tool_ctx)
    gloss = round_seg[len(f"round {ctx.round_idx}"):] if round_seg.endswith(")") else ""
    parts = [f"round {ctx.round_idx}" if gloss and carried.get("round_limit") == gloss else round_seg]
    if carried.get("round_limit") != gloss:
        delta_state["round_limit"] = gloss
    notes = [note for note in (f"largest accepted input {int(accepted):,}" if accepted and accepted != anchor else "",
                               f"refused at ~{int(refused):,}" if refused else "") if note]
    source = window_fact(getattr(ctx, "context_fit_plan", None), usage.get("_context_response_reserve_tokens")) if measured else ""
    evidence = "; ".join(notes) or ("largest accepted input is the anchor" if accepted else ("unmeasured" if not measured else "none on this route"))
    for key, seg, shown in (("mode", mode_seg, None), ("model", model_seg, None),
            ("window", source or ("window unknown" if capacity is None else f"window {int(capacity):,}"), None),
            ("window_evidence", "; ".join(notes), f"window evidence: {evidence}")):
        delta_segment(parts, carried, delta_state, key, seg, shown=shown)
    parts.extend(filter(None, [memory_facts(getattr(ctx, "context_fit_plan", None), ctx.active_context_mode, ctx.messages)]))
    effective_target = target_input if target_input is not None else target
    capped = False
    if effective_target is not None:
        capped = target_input is not None and target is not None and int(target_input) < int(target)
        delta_segment(parts, carried, delta_state, "target", f"target {int(effective_target):,} (Low {int(target):,} "
                      "capped by window)" if capped else f"target {int(effective_target):,}")
    if estimate is None:
        parts.append("input unmeasured")
    else:
        how = ("cold chars/4 estimate: no usable measurement of this model here yet" if anchor is None else
               ("after a rewrite, " if usage.get("_context_anchor_rewritten") else "")
               + f"round {anchor_round} accepted {int(anchor):,}, {int(estimate) - int(anchor):+,} since")
        if anchor is None and usage.get("_context_measurement_basis") in {"fresh_route_usage", "fresh_model_usage"}:
            how = "fresh same-model measurement at comparable input size"
        if usage.get("_context_measurement_basis") == "refused_input":  # a changed candidate is counted, not stated
            how = "host estimate at the density of the size-refused request: its provider-stated input over its estimate"
        floor = int(usage.get("_context_response_reserve_tokens") or reserve or 0)
        parts.append(f"input ~{int(estimate):,} before this line ({how})")
        delta_segment(parts, carried, delta_state, "reserve", f"reply reservation {int(reserve or 0):,}"
                      + (f" (reply floor {floor:,})" if floor != int(reserve or 0) else ""))
        # Known-window admission acts on this prediction; a reservation is no provider observation.
        parts.append(f"predicted free ~{int(capacity) - int(estimate) - floor:,}" if capacity is not None
                     and refused is None else "free unknown (acceptance established no reply room)")
        book = int(usage.get("_context_required_book_tokens") or 0)
        if effective_target is not None:  # a directly required handbook stands beside the target, never inside it
            input_only = target_input is not None
            excess = (int(estimate) - int(effective_target) - book) if input_only else (
                int(estimate) + floor - int(effective_target) - book)
            if excess > 0:
                raw_schemas = getattr(ctx, "tool_schemas", None)
                sent_schemas = priced_schemas(ctx) if raw_schemas is not None else None
                if sent_schemas is not None:
                    compact_callable = any(isinstance(s, dict) and (s.get("function") or {}).get("name") == "compact_context" for s in sent_schemas)
                elif raw_schemas is not None:
                    compact_callable = False  # route explicitly withheld tool catalog (e.g. tool-less Ollama)
                else:
                    tools_obj = getattr(ctx, "tools", None)
                    compact_callable = "compact_context" in (tools_obj.available_tools() if tools_obj is not None and hasattr(tools_obj, "available_tools") else ())
                cue = over_target_cue(input_only=input_only, compact_callable=compact_callable, window_capped=capped)
                emit_cue = bool(cue and (not over_active or cue_shown != cue))
                cue_suffix = f" ({cue})" if emit_cue else ""
                floor_suffix = f" (reply floor {floor:,})" if (not input_only and floor != int(reserve or 0)) else ""
                parts.append(f"over target {excess:,}{cue_suffix}{floor_suffix}")
                delta_state["over_target_active"] = True
                if emit_cue:
                    delta_state["over_target_cue_shown"] = cue
            else:
                floor_suffix = f" (reply floor {floor:,})" if (not input_only and floor != int(reserve or 0)) else ""
                parts.append(f"target room {-excess:,}{floor_suffix}")
                delta_state["over_target_active"] = False
    parts.append("largest by kind " + largest_parts_text(largest_parts(ctx, measured=measured)))
    from ouroboros.context_compaction import _capsule_metadata
    # The mind's own folds stay countable to it (17.10.2026: after 42 folds it told the owner it never folded).
    delta_segment(parts, carried, delta_state, "own_notes",
                  f"own notes in view {sum(1 for row in ctx.messages if (_capsule_metadata(row)[1] or {}).get('authorship') == 'actor')}")
    for cf in cache_facts(ctx, now):  # the previous landing and account, history changes, images (C2 S3)
        if cf.startswith("previous usable input cache "):
            delta_segment(parts, carried, delta_state, "prev_cache", cf)
        else:
            parts.append(cf)
    cost = usage.get("cost")
    delta_segment(parts, carried, delta_state, "own_cost",
                  (f"own recorded cost ${float(cost):.2f}" + (" (total not final)" if usage.get("cost_final") is False else ""))
                  if cost is not None else "own cost unknown")
    parts.extend(filter(None, [format_cumulative_token_fact(usage)]))  # beside the cost, unknown counters left out
    facts = dict(money or {})
    parts.extend(_money_facts(facts, carried=carried, delta_state=delta_state))
    parts.extend([f"quota {facts['quota']}"] if facts.get("quota") is not None else [])  # never a standing "unknown"
    parts.extend([facts["main_room"]] if facts.get("main_room") is not None else [])
    _prev_cache = usage.get("_last_round_cache_usage") or {}
    _prev_up = str(_prev_cache.get("served_upstream") or "") if _prev_cache.get("model") == ctx.active_model else ""
    _prov = getattr(ctx.context_fit_plan, "provider", "")
    _eff_routing = None
    if _prov == "openrouter" and ctx.active_model:
        try:
            from ouroboros.config import get_runtime_mode
            from ouroboros.consciousness_authority import effective_runtime_mode
            from ouroboros.llm_routing import openrouter_chat_routing, resolve_target
            from ouroboros.serving_preferences import work_route_state

            _t = resolve_target(ctx.active_model)
            if tool_ctx is not None and (_work := work_route_state(tool_ctx).choice(ctx.active_model)) is not None:
                _t["work_route_options"] = _work.options
                _t["work_route_options_by"] = _work.by
            if tool_ctx is not None:
                _t["effective_runtime_mode"] = effective_runtime_mode(get_runtime_mode(), getattr(tool_ctx, "task_metadata", None) or {})
            _droot = getattr(tool_ctx, "budget_drive_root", None) or getattr(tool_ctx, "drive_root", None) if tool_ctx is not None else None
            _eff_routing = openrouter_chat_routing(_t, [], drive_root=_droot)
        except Exception:
            _eff_routing = None
    tariff_seg = cached_tariff_text(ctx.active_model, _prov, usage.get("_context_prompt_estimate"),
                                    unknown="", served_provider=_prev_up, routing=_eff_routing)
    delta_segment(parts, carried, delta_state, "tariff",
                  tariff_seg or ("tariff unavailable" if carried.get("tariff") else ""))
    if tool_ctx is not None:
        try:  # a facts row never takes the round down: an unreadable clock is said, not raised
            parts.append(round_clock_fact(tool_ctx, now, carried=carried, delta_state=delta_state))
            parts.extend(part for part in (nanny_burn_fact(tool_ctx), _final_answer_fact(tool_ctx)) if part)
        except Exception:
            log.debug("time/nanny facts unavailable for the facts line", exc_info=True)
            parts.append("time and nanny facts unavailable")
    if waited := float(usage.get("_slot_waited_sec") or 0.0):  # ``loop_transport.SLOT_WAITED_KEY``: the install's limit, no provider's
        parts.append(f"waited {f'{waited / 60.0:.1f} min' if waited >= 60 else f'{max(1, round(waited))} s'} so far in line "
                     "under this install's Requests at once per model limit")
    delta_segment(parts, carried, delta_state, "tool_results", _tool_results_fact(usage))
    if focus_fact == "self-authored focus: none; my human reads nothing under this work's name":
        delta_segment(parts, carried, delta_state, "focus", "self-authored focus: none",
                      gloss="; my human reads nothing under this work's name")
    elif focus_fact:
        parts.append(focus_fact)
    parts.extend(filter(None, [reasoning_retirement_fact(usage, ctx.round_idx),
                               superseded_host_fact(ctx.messages, carried=carried, delta_state=delta_state)]))
    sub_parts: list = []
    delta_segment(sub_parts, carried, delta_state, "subagents", subagents_fact_line() if subagents_fact is None else subagents_fact)
    return f"{CONTEXT_FACTS_HEADER} " + " | ".join(parts) + ("\n" + sub_parts[0] if sub_parts else ""), delta_state


def context_facts_line(ctx: Any, *, money: Optional[Dict[str, Any]] = None, measured: bool = True,
                       focus_fact: str = "", subagents_fact: Optional[str] = None, now: Optional[float] = None) -> str:
    """Round facts, no advice (owner decisions 5A, 11 Oct 1A)."""
    line, delta_state = _build_context_facts(ctx, money=money, measured=measured, focus_fact=focus_fact,
                                             subagents_fact=subagents_fact, now=now)
    ctx.accumulated_usage["_context_facts_delta_state"] = delta_state
    return line


def _round_fact(ctx: Any, tool_ctx: Any) -> str:
    """The round and the round limit that binds first (``loop._resolve_loop_max_rounds``)."""
    try:
        limit = _loop()._resolve_loop_max_rounds(tool_ctx)
    except Exception:
        log.debug("round limit unavailable for the facts line", exc_info=True)
        return f"round {ctx.round_idx} (round limit unknown)"
    return f"round {ctx.round_idx}" + (" (no round limit)" if limit is None else f" of {int(limit)} max")


def _money_facts(facts: Dict[str, Any], *, carried: Optional[Dict[str, str]] = None,
                 delta_state: Optional[Dict[str, Any]] = None) -> list:
    """Each money bound under its own name, as known, unknown or absent; nothing summed."""
    from ouroboros import task_pacing
    from ouroboros.context_budget import delta_segment, with_gloss

    parts: list = []
    wallet = facts.get("wallet") if isinstance(facts.get("wallet"), dict) else {}
    status = wallet.get("status") or ""
    if status == "known":
        lim = wallet.get("limit_usd")
        val = f"shared wallet ${float(wallet['remaining_usd']):.2f} known headroom" + (f" of ${float(lim):.2f} limit" if lim is not None else "")
        text = with_gloss(carried, delta_state, "wallet_known", val, " (unreserved; shared with other tasks)")
    else:
        val = text = ("shared wallet: no global limit" if status == "no_global_limit"
                      else f"shared wallet unknown ({wallet.get('reason') or 'not observed'})")
    if carried is not None and delta_state is not None:
        delta_segment(parts, carried, delta_state, "wallet", val, shown=text)
    else:
        parts.append(text)
    ceiling = facts.get("cost_ceiling")
    ceiling = ceiling if isinstance(ceiling, task_pacing.CostCeiling) else None
    cap = ceiling.root_cap_usd if ceiling is not None else None
    tree = facts.get("tree")
    degraded = isinstance(tree, dict) and bool(tree.get("integrity_degraded"))
    group = isinstance(tree, dict) and tree.get("accounting_basis") == "billing_group"
    tree_line = ("" if not isinstance(tree, dict) or degraded
                 else _whole_work_line(tree) if group else task_pacing.tree_spend_line(tree, ceiling))
    if cap is not None and not tree_line and not group:  # a rendered tree line already names the cap
        parts.append(f"hard tree cap ${float(cap):.2f}")
    if ceiling is not None and ceiling.state == task_pacing.COST_CEILING_ACTIVE and ceiling.ceiling_usd is not None:
        parts.append(f"in-task cost ceiling ${float(ceiling.ceiling_usd):.2f} ({ceiling.basis})")
    elif ceiling is not None and ceiling.state == task_pacing.COST_CEILING_EXHAUSTED_SOFT_LAND:
        parts.append("in-task cost ceiling exhausted (no room above the planning margin)")
    elif ceiling is not None and ceiling.state == task_pacing.COST_CEILING_UNKNOWN:
        parts.append("in-task cost ceiling unknown")
    if degraded:
        parts.append("task tree spend unknown (ledger integrity degraded)")
    elif tree_line:
        age = tree.get("age_sec")
        parts.append(tree_line + (f"; ledger snapshot {float(age):.0f} s old" if isinstance(age, (int, float)) else ""))
    elif cap is not None:
        parts.append("task tree spend unknown")
    return parts


def _whole_work_line(tree: Dict[str, Any]) -> str:
    """A Continue's whole-work group reading: group known spend, the room left on the
    binding axis and both axes, as ``usage_admission.task_money_snapshot`` observed them."""
    if tree.get("settled_usd") is None:
        return ""

    def axis(name: str) -> str:
        row = tree.get(f"{name}_axis") if isinstance(tree.get(f"{name}_axis"), dict) else {}
        spent, limit = row.get("settled_usd"), row.get("limit_usd")
        spent_text = "unknown" if spent is None else f"~${float(spent):.2f}"
        return f"{name} {spent_text} of " + ("no cap" if limit is None else f"${float(limit):.2f}")

    known = float(tree["settled_usd"])
    holds = max(0.0, float(tree.get("accounted_usd") or known) - known)
    room = tree.get("remaining_known_usd")
    left = ("no cap binds" if room is None
            else f"${float(room):.2f} left ({tree.get('binding_axis') or 'unknown'} cap binds)")
    return (f"whole-work group spend ~${known:.2f} known (+${holds:.2f} open holds not counted), {left}; "
            f"{axis('root')}, {axis('group')}")


def _final_answer_fact(tool_ctx: Any) -> str:
    """Under the answer protocol only: whether a FINAL ANSWER line is latched (``_latch_final_answer_marker``)."""
    from ouroboros.contracts.task_contract import answer_protocol_active

    try:
        if not answer_protocol_active(tool_ctx):
            return ""
    except Exception:
        return ""
    trace = getattr(tool_ctx, "_execution_trace", None)
    if not isinstance(trace, dict) or not trace.get("best_valid_final_answer"):
        return "FINAL ANSWER line latched: none"
    later = len(trace.get("tool_calls") or []) - int(trace.get("best_valid_final_answer_tools") or 0)
    return (f"FINAL ANSWER line latched earlier, not current ({later} later tool calls)"
            if later > 0 else "FINAL ANSWER line latched: yes, current")


def _tool_results_fact(usage: Dict[str, Any]) -> str:
    """Counts of the delivered tool results this loop observed (``task_pacing.record_tool_activity``)."""
    activity = usage.get("_pacing_tool_activity")
    rows = [row for row in activity.values() if isinstance(row, dict)] if isinstance(activity, dict) else []
    calls = sum(int(row.get("calls") or 0) for row in rows)
    errors = sum(int(row.get("error_calls") or 0) for row in rows)
    return f"observed tool results {calls} ({errors} errored)"


def _fmt_tariff_rate(rate: float) -> str:
    """Format per-1M USD rate preserving sub-$0.10 precision (e.g. $0.069 vs $0.070)."""
    val = float(rate)
    if val == 0.0:
        return "$0.00"
    if abs(val) < 0.10:
        return f"${val:.3g}" if abs(val) < 0.01 else f"${val:.3f}"
    return f"${val:.2f}"


def cached_tariff_text(
    model: str,
    provider: str,
    prompt: Optional[int],
    *,
    unknown: str = "tariff unknown",
    served_provider: str = "",
    routing: Any = None,
) -> str:
    """Quote fresh exact-model endpoint rates: unique served upstream match, else honest [min-max] range across admitted pool."""
    try:
        from ouroboros.openrouter_routing import admitted_endpoints
        from ouroboros.pricing import get_pricing, pricing_at_prompt
        from ouroboros.provider_models import normalize_model_identity

        provider = str(provider or "")
        model = str(model or "") if provider == "openrouter" else normalize_model_identity(str(model or ""))
        catalog = get_pricing(provider=provider, model=model if provider == "openrouter" else "", allow_live_fetch=False)
        if provider == "openrouter":
            pool = admitted_endpoints(catalog, routing, model=model) if routing else catalog
            if not pool:
                return unknown
            # Quote uniquely matched advertised upstream tariff when provider_name identifies one endpoint.
            served = str(served_provider or "").strip().lower()
            if served:
                matched = [
                    row for row in pool.values()
                    if str((getattr(row, "source", {}) or {}).get("provider_name") or "").strip().lower() == served
                ]
                if len(matched) == 1:
                    row = matched[0]
                    if getattr(row, "tiers", ()) and prompt is None:
                        return unknown and "tariff unknown (input tier unmeasured)"
                    rates = pricing_at_prompt(row, prompt or 0)
                    if len(rates) == 4 and rates[0] is not None and rates[3] is not None:
                        cache = "unknown" if rates[1] is None else f"{_fmt_tariff_rate(rates[1])}/M"
                        return (f"cached catalog tariff {_fmt_tariff_rate(rates[0])}/M in, {_fmt_tariff_rate(rates[3])}/M out, "
                                f"cache read {cache} (advertised for {served_provider}, estimated input tier)")
            rows = list(pool.values())
        else:
            rows = [catalog[model]] if model in catalog else []
        quoted = []
        for row in rows:
            if getattr(row, "tiers", ()) and prompt is None:
                return unknown and "tariff unknown (input tier unmeasured)"
            rates = pricing_at_prompt(row, prompt or 0)
            if len(rates) != 4 or rates[0] is None or rates[3] is None:
                return unknown
            quoted.append(tuple(rates))
        if not quoted:
            return unknown
        if all(row == quoted[0] for row in quoted):
            rates = quoted[0]  # pricing SSOT already uses dollars per MILLION tokens.
            cache = "unknown" if rates[1] is None else f"{_fmt_tariff_rate(rates[1])}/M"
            return (f"cached catalog tariff {_fmt_tariff_rate(rates[0])}/M in, {_fmt_tariff_rate(rates[3])}/M out, "
                    f"cache read {cache} (estimated input tier)")
        in_min, in_max = min(r[0] for r in quoted), max(r[0] for r in quoted)
        out_min, out_max = min(r[3] for r in quoted), max(r[3] for r in quoted)
        cache_rates = [r[1] for r in quoted if r[1] is not None]
        if len(cache_rates) == len(quoted):
            c_min, c_max = min(cache_rates), max(cache_rates)
            cache = f"{_fmt_tariff_rate(c_min)}/M" if c_min == c_max else f"{_fmt_tariff_rate(c_min)}-{_fmt_tariff_rate(c_max)}/M"
        else:
            cache = "unknown"
        in_s = f"{_fmt_tariff_rate(in_min)}/M" if in_min == in_max else f"{_fmt_tariff_rate(in_min)}-{_fmt_tariff_rate(in_max)}/M"
        out_s = f"{_fmt_tariff_rate(out_min)}/M" if out_min == out_max else f"{_fmt_tariff_rate(out_min)}-{_fmt_tariff_rate(out_max)}/M"
        return f"cached catalog tariff {in_s} in, {out_s} out, cache read {cache} ({len(quoted)} endpoints)"
    except Exception:
        log.debug("cached tariff unavailable for the facts line", exc_info=True)
    return unknown


def _own_focus_fact(ctx: Any, now: float) -> Tuple[str, str]:
    """Observe one physical task result, never a successor or an execution replica.

    Strict admission leaves unreadable records untouched. This reads the current
    result once per preparation; no history scan, second store or focus clock: the
    line's age is computed at the row's sample instant ``now`` (``ago_text``), outside
    the identity, so a reprepare of the same row keeps its text and the cache. A root
    that may publish (``may_publish_focus``) and has no line is told so while the pool
    carries it (``execution_kind``: a work card shows the line), a turn handed off by
    ``continue_in_background`` too; a live direct turn of Main (a reply, a wake) answers
    in chat, and a child or a speaker may not publish: they are told nothing.
    """
    from ouroboros.deadline_utils import ago_text, parse_deadline_ts
    from ouroboros.context_view_facts import focus_line
    from ouroboros.focus import compact_focus, focus_fingerprint
    from ouroboros.store import StoreError
    from ouroboros.task_results import load_task_result

    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    metadata = getattr(tool_ctx, "task_metadata", {}) or {}
    root = (metadata.get("budget_drive_root") or getattr(tool_ctx, "budget_drive_root", None)
            or getattr(tool_ctx, "drive_root", None) or getattr(ctx, "drive_root", None))
    task_id = str(getattr(ctx, "task_id", "") or "")
    if not root or not task_id:
        return "absent", ""
    try:
        result = load_task_result(root, task_id, strict=True)
        raw = result.get("focus") if result else None
        if raw is None:
            from ouroboros.task_carrier import execution_kind
            from ouroboros.tools.project_journal import may_publish_focus

            # The carrier, not the origin: ``is_direct_chat`` stays true after a handoff to the pool.
            carded = tool_ctx is not None and execution_kind(tool_ctx) == "pooled" and may_publish_focus(tool_ctx)
            return "absent", ("self-authored focus: none; my human reads nothing under this work's name"
                              if carded else "")
        focus = compact_focus(raw)
        if focus is None:
            return "unknown", "own focus unavailable"
    except (OSError, ValueError, TypeError, StoreError):
        log.debug("Cannot read this task's authored focus", exc_info=True)
        return "unknown", "own focus unavailable"
    if focus["author_task_id"] != task_id:
        return "absent", ""
    view = {key: focus[key] for key in ("text", "authored_at", "author_task_id", "source_ref")}
    handle = focus.get("source_handle")
    if handle:
        view["retained_source"] = {"reader": "get_task_result", "task_id": task_id,
                                   "include_focus_source": True, "focus_source_sha256": handle["sha256"]}
    authored = parse_deadline_ts(focus["authored_at"])
    written = f"written {ago_text(now - authored.timestamp())}" if authored else "written at an unreadable time"
    return focus_fingerprint(focus), focus_line(ctx.messages, focus_fingerprint(focus), written, view)


def _unsent_facts_row(messages: List[Dict[str, Any]], usage: Dict[str, Any], round_idx: Any) -> Optional[int]:
    """Where this round's newest facts row stands while no candidate has carried it (``FRESH_FACTS_KEY``: written with
    the row; ``loop_model_call._presend_context_fit`` clears it at each candidate's admission and at every end of a call
    but a refusal before dispatch): the last facts row in view, exactly as written. None otherwise: a row a send may
    have carried, an earlier round's and any words of another author stay where they are."""
    from ouroboros.context_budget import host_row_intact

    fresh = usage.get(FRESH_FACTS_KEY)
    if not fresh or usage.get("_context_facts_round") != round_idx:
        return None
    at = max((i for i, row in enumerate(messages) if row.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME), default=None)
    row = messages[at] if at is not None else {}
    return at if (row.get("role") == "user" and host_row_intact(row) and row.get(HOST_TEXT_SHA_KEY) == fresh
                  and row.get("content") == usage.get("_context_facts_line")) else None


@timed_section("context_facts")
def append_context_facts(ctx: Any, *, money: Optional[Dict[str, Any]] = None) -> bool:
    """Append facts for this round's current route and working view, before dispatch.

    An unchanged or cache-marker-only reprepare reuses the row, with values as of its
    sample instant. A fallback, owner switch or recovery rewrite gets fresh facts
    rather than inheriting another route's window and tariff. Sent history is never
    rewritten; the producer-labelled standalone rows let refusal recovery address
    obsolete snapshots. A row of this round no candidate carried never left the process
    (``_unsent_facts_row``): fresh facts, told against the view as sent, take its place
    whenever its own facts no longer hold (its quota part included, by the census's own
    reading), never as a superseded copy a refusal pass or a map pays for again (#3649).
    The caller remeasures including this line before sending.
    """
    from ouroboros.context_compaction import context_reclaim_transcript_sha256
    from ouroboros.context_view_facts import append_refused_sends
    from ouroboros.main_room_state import main_room_due, main_room_part
    from ouroboros.subscription_census import quota_part
    from ouroboros.transcript_prefix import reasoning_retirement_fact

    usage = ctx.accumulated_usage
    refused_added = append_refused_sends(usage, ctx.messages)
    plan = ctx.context_fit_plan
    now = time.time()  # the row's one sample instant: its clock segment and its focus line's age
    pending = _unsent_facts_row(ctx.messages, usage, ctx.round_idx)
    sent = copy.copy(ctx)  # the view as sent: what a new row tells is told against it
    sent.messages = [row for i, row in enumerate(ctx.messages) if i != pending]
    focus_identity, focus_fact = _own_focus_fact(sent, now)
    subagents_fact = subagents_fact_line()
    quota, quota_term = quota_part(sent)  # the census file alone, change-only against the latest part in view
    main_room, main_room_term = main_room_part(sent)  # Main room facts, change-only for non-owner-Main roots
    source = [{k: v for k, v in m.items() if k != "cache_control"} for m in ctx.messages if m.get(HOST_CONTEXT_KIND_KEY) != CONTEXT_FACTS_NAME]
    source.append({"role": "system", "content": json.dumps(ctx.tool_schemas, ensure_ascii=False, sort_keys=True)})
    key = (ctx.round_idx, ctx.active_model, ctx.active_context_mode, ctx.active_effort,
           str(getattr(plan, "route_fp", "")), str(getattr(plan, "status", "")),
           bool(getattr(plan, "stale", False)), int(getattr(plan, "window_tokens", 0) or 0),
           context_reclaim_transcript_sha256(source), focus_identity, subagents_fact, reasoning_retirement_fact(usage, ctx.round_idx),
           quota_term, main_room_term)
    visible = any(m.get(HOST_CONTEXT_KIND_KEY) == CONTEXT_FACTS_NAME and m.get("content") == usage.get("_context_facts_line")
                  for m in ctx.messages)
    due = quota if pending is None else quota_part(ctx)[0]  # an unsent row's part is current when nothing more is due
    main_due = main_room if pending is None else main_room_due(ctx, main_room_term)
    if tuple(usage.get("_context_facts_key") or ()) == key and visible and due is None and main_due is None:  # a due part is sent
        return refused_added
    if pending is not None:  # before the measure and the superseded count this line states
        if "cache_control" in ctx.messages.pop(pending):  # a recovery sealed it: the mark goes to a row that is sent
            _loop().seal_task_transcript(ctx.messages)
    measured = False
    if plan is not None:
        try:
            measured = _loop()._measure_round_main_fit(ctx, automatic_pass_used=False) is not None
        except Exception:
            log.debug("context facts measurement unavailable", exc_info=True)
    if money is None:
        from ouroboros import task_pacing

        tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
        # A changed reprepare can follow a long quota wait in the same round.
        # The unchanged-row fast path above already avoids redundant observations.
        if usage.get("_context_facts_round") == ctx.round_idx:
            usage.pop("_round_money_observation", None)
        observed = task_pacing.round_money_observation(
            usage, ctx.round_idx, tree_reader=lambda: _loop()._loop_tree_accounting(
                refresh=True, max_age_sec=_loop()._TREE_ACCOUNTING_MAX_STALE_SEC))
        money = {"wallet": observed["wallet"], "tree": observed["tree"],
                 "cost_ceiling": getattr(tool_ctx, "_cost_ceiling", None)}
    if quota is not None:
        money = {**money, "quota": quota}
    if main_room is not None:
        money = {**money, "main_room": main_room}
    from ouroboros.context_budget import FACTS_DELTA_KEY

    line = context_facts_line(ctx, money=money, measured=measured, focus_fact=focus_fact, subagents_fact=subagents_fact,
                              now=now)
    delta_state = usage.pop("_context_facts_delta_state", None)
    ctx.messages.append(row := bound_host_row(CONTEXT_FACTS_NAME, line,
                                              extra={FACTS_DELTA_KEY: delta_state} if isinstance(delta_state, dict) else None))
    if (trial := getattr(ctx, "unsent_max", None)) is not None:
        trial.rows.append(row)  # it states a Max not sent yet: one that never goes takes it along (``loop_routes.leave_max``)
    usage[FRESH_FACTS_KEY] = row[HOST_TEXT_SHA_KEY]  # new: no candidate has carried it yet
    usage["_context_facts_round"] = ctx.round_idx
    usage["_context_facts_key"] = key
    usage["_context_facts_line"] = line
    return True


def seal_refused_retry(ctx: Any, disposition: Any) -> None:
    """Where a size-refused round's retry marks its transcript, decided once its rows are final; any other request
    keeps the mark its seal placed.

    Its long tail is worth cache entries with the room of one more round left in the window
    (``REFUSED_RETRY_ROOM_TOKENS``, ``_refused_retry_room``), and on a fallback's route until it refuses by size itself
    (the round's latest size refusal names its route): the mark then stands before this round's facts row, as an ordinary
    seal's does, and where a refused candidate already carried that row, it stays where the round's seal placed it, never
    on the row's clock and money. Without that room the next request is most likely cut again, and an hour's write, twice
    the price of plain input, is never read; an unknown window proves no room. The retry then marks no row and buys no
    entry of its own (the builder leaves the end of the system part unmarked too): reading one its route's last request
    wrote would take proof of the account, options, bytes and tier it was written under, for a rare and small saving.
    Its rows keep the form its marked requests gave them (``bare_retry`` in its attempt's prefix fact).
    """
    from ouroboros.context_anchor import CONTEXT_REFUSAL_ROUND_KEY
    from ouroboros.context_budget import REFUSED_RETRY_ROOM_TOKENS
    from ouroboros.transcript_prefix import ATTEMPT_PREFIX_KEY

    usage, measurement = ctx.accumulated_usage, getattr(disposition, "measurement", None)
    if usage.get(CONTEXT_REFUSAL_ROUND_KEY) != ctx.round_idx:
        return
    end, refusal = _unsent_facts_row(ctx.messages, usage, ctx.round_idx), size_refusal(usage, ctx.round_idx) or {}
    own = refusal.get("route_fp") and refusal["route_fp"] == getattr(measurement, "route_fp", None)
    room = _refused_retry_room(ctx, measurement, refusal if own or not refusal.get("route_fp") else {})
    if (getattr(ctx, "fallback_source", None) is None or own) and (room is None or room < REFUSED_RETRY_ROOM_TOKENS):
        end = 0
        if isinstance(fact := usage.get(ATTEMPT_PREFIX_KEY), dict):
            fact["bare_retry"] = True
    elif end is None:  # its facts row went out already: the mark the round's seal placed stays
        return
    for row in ctx.messages:
        row.pop("cache_control", None)
    _loop().seal_task_transcript(ctx.messages[:end])


def _refused_retry_room(ctx: Any, measurement: Any, refusal: Dict[str, Any]) -> Optional[int]:
    """The input a size-refused round's retry leaves before its route would refuse again, None for an unknown window.

    What the route's own refusal just said (``remember_size_refusal``) outranks a wider record: the endpoint serving this
    round may take less than another one took, and may count more tokens in the same bytes than the route's density says.
    A provider's refusal that names no limit leaves the window unknown: it may refuse below a size it once took."""
    import math

    from ouroboros.send_clock import pending_clock_row_tokens

    usable = getattr(getattr(measurement, "window_record", None), "usable", None)
    if usable is None or refusal and refusal.get("basis") not in {"known_window_prediction", "exact_local_count"} and (
            "input_limit" not in refusal):
        return None
    counted = math.ceil(int(getattr(measurement, "raw_input_tokens", 0) or 0) * float(refusal.get("density") or 0))
    return min(usable, refusal.get("input_limit", usable)) - max(measurement.estimated_input_tokens, counted) - (
        pending_clock_row_tokens(getattr(ctx.tools._ctx, "task_metadata", None), task_type=ctx.task_type))  # added after it
