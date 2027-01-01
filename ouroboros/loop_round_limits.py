"""Round-limit and terminal-drain handling for the main loop: owner-stop drain
and its window, incoming-message drain, the round's authored context view, the
round-limit context, and the limit/forced/owner-stop/provider-unavailable/deadline
handlers. Extracted from loop.py (v7 L-B split); loop.py re-exports every name."""

from __future__ import annotations

import functools
import logging
import json
import copy
import pathlib
import queue

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple
from ouroboros import held_note_relay, task_pacing
from ouroboros.context import build_incoming_user_content
from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, OWNER_WORDS_KIND, QUOTE_HANDLES_KIND, WHOLE_CATEGORY
from ouroboros.deadline_utils import parse_deadline_ts
from ouroboros.llm import LLMClient
from ouroboros.loop_budget import finish_held_round, held_in_round, lost_in_round, no_call_answer
from ouroboros.loop_llm_call import REFUSED_CANDIDATE_KEY, RESTORED_UNKNOWN_ROUND_KEY
from ouroboros.recorded_text import display_content, display_text, recorded_json
from ouroboros.reply_source import addressed_target, append_reply_source
from ouroboros.loop_tool_execution import prune_reclaim_trace_refs, reclaim_trace_refs
from ouroboros.loop_transport import TransportWaitEpisode, end_episode_budget, finalize_now_transport_terminal as _finalize_now_transport_terminal
from ouroboros.outcomes import REASON_OWNER_REQUESTED_FINALIZATION
from ouroboros.owner_mailbox import stamp_owner_delivery as _stamp_owner_delivery
from ouroboros.safety_evidence import mailbox_mail_kind
from ouroboros.store import acquisition_budget
from ouroboros.tools.registry import ToolRegistry
from ouroboros.transcript_prefix import SIZE_PASS_ROWS_ATTR, departure, rewrite_view, sanction_rewrite, size_pass_host_rows
from ouroboros.transport_custody import restored_loss_words, round_lost_answers
from ouroboros.usage_accounting import invalidate_task_cache_splits
from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN, _narrow_round_deadline, _owner_stop_control_is_current, _owner_stop_window_elapsed, handle_finalize_now_entry  # noqa: F401 -- _owner_stop_control_is_current stays a facade surface

if TYPE_CHECKING:  # annotation-only names; lazy under future annotations, never imported at runtime
    from ouroboros.loop_delivery import DeliveryCandidate


def _loop():
    """Resolve the historical ``ouroboros.loop`` bindings at call time so tests can rebind them on the facade."""
    from ouroboros import loop

    return loop


@dataclass
class _CompactionRoundContext:
    tools: ToolRegistry
    drive_root: Optional[pathlib.Path]
    drive_logs: pathlib.Path
    task_id: str
    round_idx: int
    event_queue: Optional[queue.Queue]
    emit_progress: Callable[[str], None]
    tool_schemas: Optional[List[Dict[str, Any]]] = None
    fit_candidate: Optional[Callable[[list, list], Dict[str, Any]]] = None
    extra_tool_schemas: Tuple[Dict[str, Any], ...] = ()  # host-admitted feature schemas, under the same selection


def _arrival(row: Any = None, received: Any = "", *, held: bool = False) -> Dict[str, Any]:
    """Where and when an owner row arrived, for its corpus row's ``origin``: the room, client id and accept time
    of the chat row the host holds for it; without one, ``received``, when its mailbox entry was written or (none
    given) this drain read it. A time the host does not have is never invented."""
    from ouroboros.utils import utc_now_iso

    row = row if isinstance(row, dict) else {}
    ids = {key: row.get(key) for key in ("chat_id", "client_message_id")}
    if row and held:
        from ouroboros.owner_relay import owner_row_identity
        identity = owner_row_identity(row)
        ids.update(chat_id=str(identity["chat_id"]), row_sha256=identity["row_sha256"])
    return {**ids, "ts": row["ts"]} if row.get("ts") else {**ids, "received": str(received or utc_now_iso())}


def _stamp_row(owner_ctx: Any, row: Dict[str, Any]) -> Any:
    """``_stamp_owner_delivery`` of one queued or mailbox owner row, by its own fields (the one reading of them)."""
    return _stamp_owner_delivery(
        owner_ctx, msg_id=str(row.get("msg_id") or ""), client_message_id=str(row.get("client_message_id") or ""),
        text=str(row.get("text") or ""), ts=str(row.get("ts") or ""), source_ref=row.get("origin_message_ref"),
        origin_suppressed=row.get("origin_suppressed") is True, reply=row.get("reply_reference"),
        origin_message_row=row.get("origin_message_row"), attachment_authority=row)


def _append_direct_input(messages, owner_ctx, drive_root, task_id, injected):
    """Put a direct turn's accepted quote beside (not inside) the owner's new words."""
    if not isinstance(injected, dict):
        _loop()._record_owner_directive(owner_ctx, source="direct_incoming", content=injected, origin=_arrival())
        _stamp_row(owner_ctx, {"text": str(injected)})
        _loop()._append_or_merge_user_message(messages, _loop()._owner_marked_content(injected), slot=owner_ctx, kind=OWNER_WORDS_KIND)
        return
    attachment_facts = {}
    owner_content = _owner_content(injected, drive_root, task_id, attachment_facts=attachment_facts)
    ref = injected.get("origin_message_ref")
    held = _stamp_row(owner_ctx, injected)
    owner_row = held if isinstance(ref, dict) and ref.get("row_sha256") else None
    target, root = addressed_target(owner_ctx, drive_root, injected.get("reply_reference"), owner_row)
    _loop()._record_owner_directive(owner_ctx, source="direct_incoming", content=owner_content,
        origin=_arrival(held or injected, held=bool(held)), msg_id=str(injected.get("client_message_id") or injected.get("msg_id") or ""),
        reply_to=target or None)
    append_reply_source(messages, owner_ctx, target, root, owner_row=owner_row, owner=True)  # now in the corpus
    _loop()._append_or_merge_user_content(messages, _loop()._owner_marked_content(owner_content), slot=owner_ctx, kind=OWNER_WORDS_KIND)
    from ouroboros.owner_held_state import stamp_input

    stamp_input(owner_ctx, messages[-1], held, addressed=True)
    _note_owner_contribution(owner_ctx, messages[-1], "direct_input", attachment_facts)


def _owner_content(entry: Dict[str, Any], drive_root: Any, task_id: str, *, attachment_facts=None) -> Any:
    """This delivery's content; its words survive an unexpected image-composition failure.

    The drain has already marked the entry seen, so a raise here would consume it unread.
    """
    try:
        return build_incoming_user_content(entry, drive_root, task_id, attachment_facts=attachment_facts)
    except Exception as exc:  # noqa: BLE001 - per-file outcomes are typed inside; this is the residue
        logging.getLogger(__name__).warning("owner content composition failed", exc_info=True)
        return (f"{entry.get('text') or ''}\n\n[attached images were not composed: "
                f"{type(exc).__name__}: {exc}; any attached files remain as listed]").strip()


def _append_owner_mail_input(messages, owner_ctx, entry, content, fact, *, wordless=False, forward=False) -> int:
    """Speech and Host evidence are distinct; a file without a caption is an arrival, not speech."""
    if wordless:
        # The arrival fact replaces only the caption, leaving the files in this delivery.
        arrival = [{"type": "text", "text": fact}, *content[1:]] if isinstance(content, list) else fact
        messages.append({"role": "user", "content": display_content(arrival)})
        return len(messages) - 1
    from ouroboros.client_surface import noted_owner_text

    if isinstance(content, list):
        content = [dict(block) for block in content]
        content[0]["text"] = noted_owner_text(owner_ctx, entry, content[0]["text"])
    else:
        content = noted_owner_text(owner_ctx, entry, content)
    _loop()._append_or_merge_user_content(messages, content if forward else _loop()._owner_marked_content(content), slot=owner_ctx,
                                          kind=OWNER_WORDS_KIND)
    pos = len(messages) - 1
    if fact:
        messages.append({"role": "user", "content": display_text(fact)})
    return pos


def _append_mail_dialogue(messages, owner_ctx, drive_root, task_id, entry, living) -> Optional[int]:
    """Project one addressed owner letter; return its owner arrival position for the round's arrival note."""
    from ouroboros.answer_facts import accepted_answer_stamp, mark_press_arrival, row_source
    from ouroboros.chat_references import delivery_reply
    from ouroboros.chat_uploads import attachment_delivery_block, delivery_manifest_refs
    from ouroboros.delegated_owner_projection import copy_fields
    from ouroboros.owner_held_state import stamp_input
    from ouroboros.loop_messages import mail_model_text
    from ouroboros.owner_words import OWNER_FORWARD, OWNER_PRESS, accepted_work_card, answered_card_reply, answered_card_source, reply_target

    held = _stamp_row(owner_ctx, entry)  # the corpus row names the same room and time as its held source
    live_source = entry.get("origin_message_row") is not None
    if live_source and not held:
        words = recorded_json(str(entry.get("text") or ""))
        messages.append({"role": "user", "content": f"[Host fact: this mailbox message's canonical source could not be verified. Unverified mailbox text: {words}]"})
        return None

    chats = str(getattr(owner_ctx, "budget_drive_root", "") or "") or drive_root  # the room's rows
    dmsg = entry.get("text") or ""
    model_msg, card_files = mail_model_text(entry, held, chats)
    attachment_facts = {}
    owner_content = _owner_content({**entry, "text": model_msg}, drive_root, task_id,
                                   attachment_facts=attachment_facts)
    source = living.get("source") or row_source(entry, "owner_mailbox", chats)
    forward = model_msg if source == OWNER_FORWARD else ""  # another author's words under the host's line, in every copy
    reference = (delivery_reply(held.get("reply_to"), entry.get("reply_reference"))
                 if live_source else entry.get("reply_reference"))
    with acquisition_budget(0) if live_source else nullcontext():
        target = (living.get("reply_to") or answered_card_reply(*answered_card_source(entry, chats))
                  or (held or {}).get("_owner_reply_target") or reply_target(chats, reference, with_source=live_source))
    ref = entry.get("origin_message_ref")
    owner_row = held if isinstance(ref, dict) and ref.get("row_sha256") else None
    accepted = ref.get("ts") if isinstance(ref, dict) and ref.get("row_sha256") and ref.get("client_message_id") == entry.get("client_message_id") else None
    if isinstance(fallback := entry.get("work_reply_fallback"), dict) and fallback:
        from ouroboros.work_reply import append_fallback_context
        append_fallback_context(messages, fallback, reply_target=target, reply_reference=entry.get("reply_reference"))

    fact = "" if card_files else attachment_delivery_block(entry.get("attachment_manifest"))  # its frame names them
    _loop()._record_owner_directive(
        owner_ctx, source=source,
        content=living["content"] if living else forward or (dmsg if fact else (
            owner_content if model_msg == dmsg else _owner_content(entry, drive_root, task_id))),
        words=None if living or forward else dmsg,
        msg_id=str(entry.get("msg_id") or ""),
        # Keep the physical identity, the card fields and the writer's typed kind apart from the mailbox delivery id.
        origin={**_arrival(held or {"ts": accepted}, entry.get("ts"), held=bool(held)), "client_message_id": entry.get("client_message_id"),
                "source_task_id": living.get("source_task_id"), "quiz_id": living.get("quiz_id"), **accepted_answer_stamp(living, retained=True),
                "mail_kind": mailbox_mail_kind(entry, living, source=source), **copy_fields(entry)},
        reply_to=target or accepted_work_card(held.get("reply_to") if held else reference) or None,
        attachments=living.get("attachments") or (((held or {}).get("attachments")
                    or delivery_manifest_refs(entry.get("attachment_manifest"))) if fact else None),
    )
    with acquisition_budget(0) if live_source else nullcontext():
        append_reply_source(messages, owner_ctx, target, chats, owner_row=owner_row, owner=True)  # in the corpus now
    wordless = bool(fact and not model_msg)
    pos = _append_owner_mail_input(messages, owner_ctx, entry, owner_content, fact, wordless=wordless, forward=bool(forward))
    stamp_input(owner_ctx, messages[pos], held, addressed=True)
    _note_owner_contribution(owner_ctx, messages[pos], "mailbox_input", attachment_facts, owner_words=not wordless)
    if source == OWNER_PRESS:
        mark_press_arrival(owner_ctx, messages[pos])
    return pos


def _drain_incoming_messages(
    messages: List[Dict[str, Any]],
    incoming_messages: queue.Queue,
    drive_root: Optional[pathlib.Path],
    task_id: str,
    event_queue: Optional[queue.Queue],
    _owner_msg_seen: set,
    owner_ctx: Any = None,
    defer_content_ack: bool = False,
    place_live_runs: bool = False, closing: bool = False,
) -> Dict[str, Any]:
    """Injects dialogue; returns typed keys: controls to act on and facts of this delivery. ``closing``: the read before
    an answer leaves (``owner_mailbox.read_before_close``).

    ``defer_content_ack``: transcript content (including closure reasons) is ACKed once
    a saved state holds it (``working_checkpoint``: the next ``ready`` save, a
    returned result's final save, or the published exact pause), so a crash in
    between delivers it again instead of losing it. Non-content controls are
    acknowledged at once. ``place_live_runs`` (the round top alone, never a delivery
    close, a forced finalization or a live call): my human's rows the host's placement at receipt
    left are placed into the sessions it holds open (``place_rows_into_runs``), each once. The last row of my
    human's this drain delivers closes with the host's arrival lines (``arrival_notes.mark_arrival``).
    """
    controls: Dict[str, Any] = {}
    arrivals: List[int] = []  # positions of my human's rows this drain delivered (typed, never merged)
    from ouroboros.answer_facts import OWNER_CARD_INPUT, accepted_answer_stamp, card_input, mark_press_arrival, submission_evidence_lines
    from ouroboros.loop_messages import owner_input_revision, void_unread_answers
    from ouroboros.owner_held_state import UNREADABLE, input_standings, leave_unread, read_restored_rows, settle_carried_files, stamp_input

    recovering = bool(getattr(owner_ctx, "_restore_accepted_owner_mail", False))
    revision = owner_input_revision(owner_ctx) if recovering else None
    read_restored_rows(owner_ctx)  # deferred own-row join; independent of first transcript recovery
    if recovering:
        owner_ctx._restored_owner_inputs = input_standings(messages)
    start = len(messages)  # this drain's rows follow: the facts row stands before the first of my human's words

    def ack_saved(entry: Dict[str, Any]) -> None:
        if not acknowledge_transcript_entry(drive_root, task_id, entry) or event_queue is None:
            return
        if ((entry.get("relay") and not (entry.get("host_carried") or entry.get("work_reply")))  # a carried row posts no receipt to the room
                or entry.get("quiz_delivery") or entry.get("card_delivery")):
            from ouroboros.owner_relay import retained_relay
            event_queue.put_nowait({"type": "owner_message_injected", "task_id": task_id,
                                   "relay_ack": (entry["_relay_delivery"] if "_relay_delivery" in entry
                                                 else retained_relay(entry)) if entry.get("relay") else None,
                                   "quiz_ack": entry.get("quiz_delivery"),
                                   "card_ack": entry.get("card_delivery")})

    def ack_content(entry: Dict[str, Any]) -> None:
        if defer_content_ack and owner_ctx is not None:
            from ouroboros.working_checkpoint import defer_content_ack as defer

            defer(owner_ctx, lambda: ack_saved(entry))
        else:
            ack_saved(entry)
    if owner_ctx is not None and getattr(owner_ctx, "last_owner_delivery", None) is not None:
        owner_ctx.last_owner_delivery = None
    before_rows, delivered = len(getattr(owner_ctx, "_owner_directives", None) or []), False
    while not incoming_messages.empty():
        try:
            _append_direct_input(messages, owner_ctx, drive_root, task_id, incoming_messages.get_nowait())
            arrivals.append(len(messages) - 1)
            controls["asks_this_work"] = True
        except queue.Empty:
            break

    if drive_root is not None and task_id:
        from ouroboros.owner_mailbox import (
            KIND_CARD_INPUT, KIND_FINALIZE_NOW, KIND_HURRY, KIND_OWNER_MODEL, KIND_OWNER_PAUSE, KIND_OWNER_TEXT,
            KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED, KIND_TASK_MESSAGE, PROVENANCE_AGENT_NOTE, acknowledge_transcript_entry,
            asks_this_work, deliver_quiz_answer, drain_owner_entries, read_before_close,
        )
        from ouroboros.loop_messages import append_addressed_task_message

        if owner_ctx:
            owner_ctx._loop_mailbox_seen_ids = _owner_msg_seen
        attempt = getattr(owner_ctx, "task_attempt", None) or (1 if owner_ctx is not None else None)
        status = {}
        _owner_msg_seen -= {mark[len(UNREADABLE):] for mark in _owner_msg_seen if mark.startswith(UNREADABLE)}
        entries = (read_before_close if closing else drain_owner_entries)(
            drive_root, task_id, _owner_msg_seen, attempt, _read_status=status)
        if status.get("read_failed"):
            controls["mailbox_read_failed"] = True
        for entry in entries:
            kind = entry.get("kind") or KIND_OWNER_TEXT
            if kind == "relay_entry" and leave_unread(owner_ctx, entry, controls, _owner_msg_seen):
                continue
            if asks_this_work(entry):
                controls["asks_this_work"] = True  # the typed ask that ends a retry's own pause (``interrupted_retry_after``)
            if kind == "relay_entry":
                from ouroboros.owner_relay import inject_relay
                start = len(messages)
                if shown := inject_relay(owner_ctx, entry, messages):  # rows addressed to this work, read by no round
                    controls["owner_carried_addressed"] = controls.get("owner_carried_addressed", []) + shown
                arrivals += [at for at in range(start, len(messages))
                             if messages[at].get(HOST_CONTEXT_KIND_KEY) == OWNER_WORDS_KIND]  # its quoted rows
                delivered = True
                ack_content(entry)
                continue
            if kind == KIND_FINALIZE_NOW:
                handle_finalize_now_entry(entry, owner_ctx, drive_root, task_id, controls)
                continue
            if kind == KIND_OWNER_PAUSE:
                # ACK the wake only. The launch boundary still reads the durable Pause fence.
                acknowledge_transcript_entry(drive_root, task_id, entry, wake_id="owner_pause_wake")
                continue
            if kind == KIND_HURRY:
                # HQ1 (§19.7.2 item 6): one typed act, never recorded or injected as a directive.
                from ouroboros.owner_hurry import HURRY_WORDS, apply_latch

                if apply_latch(owner_ctx, entry, event_queue=event_queue):
                    _loop()._append_or_merge_user_message(messages, HURRY_WORDS, slot=owner_ctx, kind=OWNER_WORDS_KIND)
                controls["hurry"] = str(entry.get("msg_id") or "hurry")
                continue
            if kind == KIND_OWNER_MODEL:
                from ouroboros.owner_model import apply_current

                controls["owner_model"] = apply_current(owner_ctx) or controls.get("owner_model", False)
                acknowledge_transcript_entry(drive_root, task_id, entry, wake_id="owner_model_wake")
                continue
            dmsg = entry.get("text") or ""
            if kind == KIND_TASK_MESSAGE:
                provenance = str(entry.get("provenance") or "ancestor_task")
                if provenance == PROVENANCE_AGENT_NOTE:
                    note = entry.get("agent_note") or {}
                    if note.get("late_result_origin"):
                        from ouroboros.extension_late_result import stage_live_letter

                        stage_live_letter(owner_ctx, entry)  # a finish holds only for one it owes (``owed_letter``)
                        continue  # only an addressed physical request may get this letter; no transcript ACK here
                    with acquisition_budget(0) if note.get("row_address") else nullcontext():
                        append_reply_source(messages, owner_ctx, *addressed_target(owner_ctx, drive_root, note.get("reply_reference")))
                    controls["agent_note"] = True  # a fresh signed input earns consideration, not owner authority
                arrival = entry.get("place_arrival") if isinstance(entry.get("place_arrival"), dict) else {}
                if provenance == "place_event":
                    from ouroboros.place_intake import arrival_owner_words
                    from ouroboros.presence_continuation import note_place_delivery
                    note_place_delivery(owner_ctx, entry, controls)  # the event is context; my human's words are theirs
                    arrival = {**arrival, "confirmed_words": arrival_owner_words(owner_ctx, drive_root, entry)}  # now
                    entry = {**entry, "place_arrival": arrival}  # its delivered prefix reads the same fact
                    if confirmed := arrival["confirmed_words"]:  # provenance, as at the opening
                        from ouroboros.owner_words import PLACE_CONFIRMED
                        from ouroboros.presence_message_facts import place_row_facts
                        from ouroboros.presence_runner import presence_chat_id
                        room = presence_chat_id(str((entry.get("sender_origin") or {}).get("conversation_key") or ""))
                        _loop()._record_owner_directive(owner_ctx, source=PLACE_CONFIRMED, carried=True,
                            content=confirmed, msg_id=f"chat {room} / {arrival.get('source_event_id') or ''}",
                            **place_row_facts(arrival.get("conversation_id"), arrival.get("message"),
                                              _arrival(received=entry.get("ts"))))
                append_addressed_task_message(messages, owner_ctx, entry, task_id, event_queue,
                                              place_owner_words=arrival.get("confirmed_words") or arrival.get("owner_words"))
                words_index = len(messages) - 1  # my human's words row, captured BEFORE any image append (#6813)
                # #6813: build image blocks for place event attachments so photos reach the model input.
                if provenance == "place_event" and entry.get("attachment_manifest"):
                    from ouroboros.context import _build_attachment_image_blocks
                    task_for_images = {**entry, "drive_root": drive_root, "id": task_id,
                                       "attachment_images": entry.get("attachment_manifest") or [],
                                       "task_contract": {"attachment_manifest": entry.get("attachment_manifest")}}
                    image_blocks = _build_attachment_image_blocks(task_for_images)
                    if image_blocks:
                        _loop()._append_or_merge_user_content(messages, image_blocks, slot=owner_ctx, kind=OWNER_WORDS_KIND)
                if provenance == "place_event" and (arrival.get("confirmed_words") or arrival.get("owner_words")):
                    arrivals.append(words_index)  # my human's words, from their confirmed account
                if (entry.get("work_attention") or {}).get("kind") == "act_refused":
                    controls["agent_note"] = True  # what I sent did not land: my final waits one round for it
                ack_content(entry)
                continue
            if kind in (KIND_QUIZ_ANSWER, KIND_QUIZ_CLOSED):
                from ouroboros.owner_quiz import SECRET_OUTCOME_ROW_KIND, secret_outcome_block

                if secret_outcome_block(entry) is not None:
                    # The host reports a form outcome, not words or a new directive. The actual
                    # cancel action remains in the canonical question with its owner attribution.
                    deliver_quiz_answer(entry, task_id, event_queue if kind == KIND_QUIZ_ANSWER else None,
                        lambda text: _loop()._append_or_merge_user_message(messages, text, slot=owner_ctx,
                                                                           kind=SECRET_OUTCOME_ROW_KIND))
                    ack_content(entry)
                    continue
            from ouroboros.owner_words import OWNER_PRESS
            living = card_input(entry, getattr(owner_ctx, "budget_drive_root", None) or drive_root)
            if kind in (KIND_QUIZ_CLOSED, KIND_CARD_INPUT):
                if kind == KIND_CARD_INPUT and living.get("source") == OWNER_CARD_INPUT:
                    dmsg = "\n".join(["[Card input] " + living["content"], *submission_evidence_lines(living, opening=True)])
                _loop()._record_owner_directive(
                    owner_ctx, source=living.get("source", "owner_mailbox"), content=living.get("content", dmsg),
                    origin={**_arrival(received=entry.get("ts")), **accepted_answer_stamp(living, retained=True),
                            "source_task_id": living.get("source_task_id"),
                            "mail_kind": mailbox_mail_kind(entry, living)},  # its writer's typed kind (never its id or words)
                    reply_to=living.get("reply_to"), msg_id=str(entry.get("msg_id") or ""))
                _loop()._append_or_merge_user_message(messages, dmsg, slot=owner_ctx, kind=OWNER_WORDS_KIND)
                if living.get("source") == OWNER_PRESS:
                    mark_press_arrival(owner_ctx, messages[-1])
                arrivals.append(len(messages) - 1)
                ack_content(entry)
                continue
            if kind == KIND_QUIZ_ANSWER:
                from ouroboros.owner_quiz import mailbox_answer_model_text
                from ouroboros.owner_relay import owner_row_address

                source, held = _record_quiz_delivery(owner_ctx, entry, dmsg)
                attachment_facts: Dict[str, Any] = {}
                # A Reply's staged image reaches the asker as owner mail's does (this delivery's manifest only).
                model_entry = {**entry, "text": mailbox_answer_model_text(entry, task_id)}
                content = _owner_content(model_entry, drive_root, task_id, attachment_facts=attachment_facts) if (
                    entry.get("attachment_manifest") or entry.get("attachment_manifest_ref")) else None
                deliver_quiz_answer(
                    model_entry, task_id, event_queue,
                    lambda text: _loop()._append_or_merge_user_content(messages, content, slot=owner_ctx,
                                                                       kind=OWNER_WORDS_KIND)
                    if isinstance(content, list) else
                    _loop()._append_or_merge_user_message(messages, text, slot=owner_ctx, kind=OWNER_WORDS_KIND),
                )
                arrivals.append(len(messages) - 1)
                stamp_input(owner_ctx, messages[-1], held, addressed=True)
                if attachment_facts:
                    _note_owner_contribution(
                        owner_ctx, messages[-1], "mailbox_input", attachment_facts,
                        owner_words=False, source_address=owner_row_address(held) if held else "",
                    )
                if source == OWNER_PRESS:
                    mark_press_arrival(owner_ctx, messages[-1])
                ack_content(entry)
                continue
            pos = _append_mail_dialogue(messages, owner_ctx, drive_root, task_id, entry, living)
            if pos is not None:
                arrivals.append(pos)
            ack_content(entry)
            if pos is not None and event_queue is not None:
                try:
                    event_queue.put_nowait({"type": "owner_message_injected", "task_id": task_id, "text": dmsg})
                except Exception:
                    pass
    if arrivals:  # my human's words or press reached this work: the host's facts close the last row of theirs
        from ouroboros.arrival_notes import mark_arrival
        mark_arrival(owner_ctx, messages, arrivals)  # by position, before the facts row below shifts them
    if owner_ctx is not None and drive_root is not None:  # what happened since this work last heard my human
        from ouroboros.return_facts import place_before_words
        place_before_words(owner_ctx, messages, start, before_rows)
    if owner_ctx is not None:  # the catch-up of the host's carriage at receipt: every live member below, each row once
        if settle_carried_files(owner_ctx, messages):  # files words shown earlier left pending behind a held writer
            controls["agent_note"] = controls["files_decided"] = True  # no new words; read before any final or stop
        from ouroboros.owner_relay import carry_to_members
        grown = len(getattr(owner_ctx, "_owner_directives", None) or []) > before_rows
        if grown or controls.get("owner_carried_addressed") or controls.get("files_decided"):  # a row that went elsewhere informs
            void_unread_answers(owner_ctx)
        carry_to_members(owner_ctx, delivered=delivered or grown)
        if place_live_runs:  # and the sessions this run holds open, each row once per run (and the host's facts)
            from ouroboros.delegate_interactions import place_rows_into_runs
            for line in place_rows_into_runs(owner_ctx):
                _loop()._append_or_merge_user_message(messages, line, slot=owner_ctx)
    _show_held_quote_handles(owner_ctx, messages)
    if recovering:
        owner_ctx._restore_accepted_owner_mail, owner_ctx._restored_owner_inputs = False, None
        if controls.get("owner_carried_addressed") or owner_input_revision(owner_ctx) != revision:
            # Carried words do not join the direct owner corpus. Advance the shared evidence clock so even
            # a no-call exit cannot mistake the parked answer for one prepared after this input.
            value = int(getattr(owner_ctx, "_delivery_evidence_revision", 0) or 0) + 1
            owner_ctx._delivery_evidence_revision = owner_ctx._restored_owner_revision = value
            controls["restored_owner_input_changed"] = True
    return controls


def _note_owner_contribution(ctx, row, form, attachment_facts=None, *, owner_words=True, source_address=None):
    from ouroboros.attachment_access import note_owner_message

    source = (
        ((getattr(ctx, 'last_owner_delivery', None) or {}).get('source_row_address', ''))
        if source_address is None else source_address
    )
    note_owner_message(ctx, row, form, attachment_facts, source=source, owner_words=owner_words)


def _show_held_quote_handles(owner_ctx: Any, messages: List[Dict[str, Any]]) -> None:
    """Show this turn's quote handles in a bound row of their own unless the newest such row already holds them."""
    if owner_ctx is not None and getattr(owner_ctx, "_held_owner_messages", None) and (
            getattr(owner_ctx, "task_metadata", None) or {}).get("delegation_role") != "subagent":
        # A helper has no verb that takes a handle: no list for it. A fold keeps the newest row whole beside my
        # human's words (``context_budget.owner_context_rows``); a restore or renewal without it shows it again.
        text = "[Host fact: owner_quote_handles held by this turn]\n" + json.dumps(list(owner_ctx._held_owner_messages))
        if text != next((row.get("content") for row in reversed(messages)
                         if row.get(HOST_CONTEXT_KIND_KEY) == QUOTE_HANDLES_KIND), None):
            _loop()._append_or_merge_user_message(messages, text, slot=owner_ctx, kind=QUOTE_HANDLES_KIND, bound=True)


def _record_quiz_delivery(ctx, entry: dict, text: str) -> Tuple[str, Any]:
    """Record the live answer and its card before delivery; return its input type and held source, if any."""
    from ouroboros.answer_facts import accepted_answer_stamp, answer_source, bound_card_facts
    from ouroboros.owner_quiz import late_answer_owner_text
    from ouroboros.owner_relay import retain_owner_message
    from ouroboros.owner_words import answered_card_reply

    delivery = entry.get("quiz_delivery") or {}
    answer = delivery.get("answer_snapshot")
    held = None
    if isinstance(answer, dict):
        text = late_answer_owner_text(answer)
        held = retain_owner_message(ctx, (answer.get("delivery") or {}).get("answer_row"), direct=True)
    source = answer_source(answer)
    _loop()._record_owner_directive(
        ctx, source=source, content=text, msg_id=str(entry.get("msg_id") or ""),
        origin={"source_task_id": delivery.get("task_id"), "quiz_id": delivery.get("quiz_id"), **accepted_answer_stamp(answer),
                **_arrival(held, entry.get("ts"), held=True), **({} if held else bound_card_facts(answer, delivery.get("task_id")))},
        reply_to=answered_card_reply(answer, delivery.get("task_id")),
        attachments=answer.get("attachments") if isinstance(answer, dict) else None,  # a Reply's file, words or none
    )
    return source, held


def _context_overflow_retries(tool_ctx: Any, record: str = "_context_overflow_retries") -> set:
    """Per-task ``(round_id, pass)`` record of the refusal passes (``REFUSAL_PASSES``): once per round, any route.
    ``_context_overflow_changed`` keeps the rounds a pass changed the candidate in (owner 2A, a fallback's re-entry)."""
    retries = getattr(tool_ctx, record, None)
    if not isinstance(retries, set):
        retries = set()
        setattr(tool_ctx, record, retries)
    return retries


def _run_round_compaction(messages: List[Dict[str, Any]], ctx: _CompactionRoundContext) -> List[Dict[str, Any]]:
    """Apply the authored view; Main fit owns automatic cuts. Append changed roster, marks and held-note facts to the outgoing
    tail, after the rewrite but before acceptance and sealing. A fresh fold defers the roster one round (owner 6C);
    append_mark_changes adds only changes no visible row or memory_mark result states yet."""
    from ouroboros.loop_routes import settle_max_ask
    from ouroboros.mark_anchors import append_mark_changes
    from ouroboros.peer_roster import maybe_append_roster_note
    from ouroboros.tools.owner_delivery import publish_pending_owner_dialogue

    publish_pending_owner_dialogue(ctx.tools._ctx, messages)
    pending = getattr(ctx.tools._ctx, "_pending_compaction", None)
    selected_names = getattr(ctx.tools._ctx, "_pending_tool_schema_names", None)
    authored = isinstance(pending, dict) or (pending is None and selected_names is not None)
    if authored:
        viewed = _run_authored_context_view(messages, ctx, pending, selected_names)
        messages = settle_max_ask(ctx.tools._ctx, pending, viewed)
    elif pending is not None:
        # A count-only request saved by an earlier version named a helper summarizer that no longer exists.
        ctx.tools._ctx._pending_compaction = None
        ctx.emit_progress("Context view kept unchanged: a saved count-only reclaim named a retired helper; "
                          "fold with compact_context(working_note=...).")
    # Normally consumed by process_tool_results before any owner-wait park. This
    # also covers a typed producer notification published outside a tool batch.
    if notices := getattr(ctx.tools._ctx, "_pending_review_context", None):
        from ouroboros.review_history_view import acknowledge_review_context, review_context_updates
        updates = review_context_updates(ctx.tools._ctx, families=notices, messages=messages)
        messages = [*messages, *updates]
        acknowledge_review_context(ctx.tools._ctx, notices)
    if not authored:  # an authored view retires host rows in its own checkpointed fold
        messages = _retire_superseded_host_state(messages, ctx)
    receipt = (getattr(ctx.tools._ctx, "_context_view_receipt", None) or {}) if authored else {}
    held = receipt.get("status") == "applied" and bool(receipt.get("selection_fingerprint"))  # an applied fold:
    ctx.tools._ctx._roster_held = held = held and not getattr(ctx.tools._ctx, "_roster_held", False)  # one round
    if not held:
        maybe_append_roster_note(ctx.tools._ctx, messages, ctx.drive_root)
    from ouroboros.skill_context_snapshot import maybe_append_skill_snapshots
    maybe_append_skill_snapshots(ctx.tools._ctx, messages, ctx.drive_root)
    append_mark_changes(ctx.tools._ctx, messages)
    held_note_relay.append_round_changes(ctx, messages)
    return messages


def _retire_superseded_host_state(messages, ctx):
    """Superseded host rows leave where this send already departs from the last one, before the
    producers append, so a standing note whose full text left comes back current
    (``context_source_view.retire_superseded_at_departure``)."""
    from ouroboros import context_compaction  # noqa: F401 -- the public facade loads its source-view leaf first
    from ouroboros.context_source_view import retire_superseded_at_departure

    tool_ctx = ctx.tools._ctx
    root = getattr(tool_ctx, "budget_drive_root", None) or ctx.drive_root
    if ctx.tool_schemas is None or root is None:
        return messages
    rebuilt, fact = retire_superseded_at_departure(tool_ctx, messages, ctx.tool_schemas, drive_root=root,
                                                   task_id=ctx.task_id)
    if fact:
        invalidate_task_cache_splits(ctx.task_id)
        _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs,
                                       {"checkpoint_kind": "host_state_retired", "round": ctx.round_idx, **fact})
    return rebuilt


def _run_authored_context_view(messages, ctx, pending, selected_names):
    """Apply one source/schema view together at the existing completed boundary.

    Two ``at_source`` counts point at the candidate receipt's address (``receipt_source``): the ``context_view`` event
    counts each structure equal to the retained receipt's (keys or elements) instead of repeating it; the receipt row
    of an applied fold counts what left (tool turns, calls, other rows) and stayed, and samples the removed turns
    (``fold_facts_view``), whose lists the stored receipt carries; unstored, the row carries those lists itself."""
    from ouroboros.context_budget import ContextReclaimRequest, authored_view_fields
    from ouroboros.context_compaction import context_reclaim_transcript_sha256
    from ouroboros.review_history import complete_reads, read_refusal
    from ouroboros.tool_policy import remember_nano_selection, request_tool_schema_selection, select_tool_schemas
    from ouroboros.tools import compact_context as compact
    from ouroboros.tools.tool_discovery import restore_text_schema_source

    tool_ctx = ctx.tools._ctx
    mode = getattr(tool_ctx, "active_context_mode", "") or "max"
    current_tools = ctx.tool_schemas
    if current_tools is None:
        ctx.emit_progress("Context view kept unchanged: active schema snapshot is unavailable.")
        return messages
    proposal = pending or {}
    registry = ctx.tools
    extra_tool_schemas = getattr(ctx, 'extra_tool_schemas', ())
    if extra_tool_schemas:
        from types import SimpleNamespace
        registry = SimpleNamespace(schemas=lambda: [*ctx.tools.schemas(), *extra_tool_schemas],
            policy_hidden_reason=getattr(ctx.tools, 'policy_hidden_reason', lambda name: None))
    review_pointer, review_capsule, review_transfers, expected_selection = None, None, [], None
    names = proposal.get("schema_names")
    if names is not None:
        requested = request_tool_schema_selection(tool_ctx, registry, names,
                                                  context_mode=mode, current_schemas=current_tools)
        selected_names = requested.selection.chosen if mode == "nano" else None
    from ouroboros.tool_policy import nano_standing
    schemas = (list(restore_text_schema_source(current_tools, select_tool_schemas(registry.schemas(), context_mode=mode,
                   schema_names=selected_names, standing=nano_standing(tool_ctx), observation_slot=tool_ctx).schemas))
               if selected_names is not None else list(current_tools))
    fit_candidate = ctx.fit_candidate
    if fit_candidate is None:
        # Main's applied route/mode already live on its tool context, including
        # after a wait or fallback; do not carry a second routing snapshot here.
        fit_candidate = lambda candidate, selected: _loop()._measure_main_context_view(
            getattr(tool_ctx, "context_fit_plan", None), candidate, selected,
            mode, getattr(tool_ctx, "active_effort", "medium"), str(ctx.round_idx),
            usage=getattr(tool_ctx, "_accumulated_usage", None))
    memory_plan, memory_price, plain_fit = None, None, fit_candidate  # plain_fit: in the memory form now held
    addresses = proposal.get("view_address") or ()
    if addresses:
        from ouroboros import memory_floor, section_floor
        plan = getattr(tool_ctx, "context_fit_plan", None)
        observed_core = proposal["observed"].get("memory_core_sha256")
        try:
            if plan is None or not observed_core or section_floor.shown_core(plan, mode) != observed_core:
                raise ValueError("memory snapshot changed; inspect the current view")
            memory_plan = memory_floor.select_view(plan, mode, addresses, owner_note=bool(proposal.get("working_note", "").strip()),
                                                   tool_names=[schema["function"]["name"] for schema in schemas])
        except ValueError as exc:
            tool_ctx._pending_compaction = None
            tool_ctx._context_view_receipt = {"status": "selection_failed", "reason": str(exc)}
            return messages
        memory_price = {"view_address": list(addresses), "re_read_input_tokens_estimate": memory_floor.view_tokens(json.dumps(
            messages, ensure_ascii=False)), "basis": "system prefix changes; later cached input may be re-read"}
        fit_candidate = lambda candidate, selected: plain_fit(memory_plan.reproject_transcript(candidate, mode), selected)
    if pending is None:
        # Schema-only enablement uses the same candidate fit/publication. It
        # does not fabricate an authored note or rewrite existing history.
        try:
            before_sha = context_reclaim_transcript_sha256(messages)
            fit = fit_candidate(copy.deepcopy(messages), copy.deepcopy(schemas))
            if context_reclaim_transcript_sha256(messages) != before_sha:
                fit = {"accepted": False, "reason": "binding_mismatch"}
        except Exception as exc:
            fit = {"accepted": False, "reason": type(exc).__name__}
        changed = schemas != current_tools
        receipt = {"status": "applied" if fit.get("accepted") is True and changed else
                   "no_op" if fit.get("accepted") is True else "fit_rejected", "fit": fit,
                   "schema_names": [s["function"]["name"] for s in schemas]}
        candidate = messages
    else:
        observed = proposal["observed"]
        request = ContextReclaimRequest(
            route_fp="actor", round_id=str(ctx.round_idx),
            transcript_sha256=context_reclaim_transcript_sha256(messages),
            measurement_basis="cold_estimate", measurement_density=1.0, reclaim_goal_tokens=0,
            **authored_view_fields(proposal),
        )
        candidate, receipt = compact.materialize_authored_view(
            messages, request=request, observed_messages=observed["messages"],
            observed_tool_schemas=observed["tool_schemas"], tool_schemas=schemas,
            fit_candidate=fit_candidate, drive_root=ctx.drive_root or pathlib.Path(ctx.drive_logs).parent,
            task_id=ctx.task_id, trace_refs_by_tool_call_id=reclaim_trace_refs(tool_ctx),
            exposed_units=observed.get("exposed_units"), written_at=proposal.get("written_at"),
            rebound_sha256=observed.get("rebound_view_sha256") or "",
        )
        from ouroboros.context_source_view import fold_note_position, retire_host_rows_after_fold
        candidate = retire_host_rows_after_fold(candidate, receipt, observed_messages=observed["messages"],
                                                keep_unit_ids=request.keep_unit_ids)
        if receipt["status"] == "no_op" and (proposal.get("review_transfers") or proposal.get("review_notes")):
            from ouroboros.review_history_view import retain_transfer_only_checkpoint
            try:
                receipt = retain_transfer_only_checkpoint(tool_ctx, observed["messages"], receipt)
            except compact.SELECTION_FAILURES as exc:
                receipt = compact.selection_failure(receipt, exc)
        if receipt["status"] == "applied" and receipt.get("selection_fingerprint"):
            # Only an authored selection changes review presentation. Restoring
            # source rows leaves the existing selected account and indexes intact.
            from ouroboros.review_history_view import prepare_review_view, refresh_compacted_review_context
            try:
                with complete_reads():  # the selection and its projection, from reads no refusal cut short
                    review_pointer, review_capsule, review_transfers, expected_selection = prepare_review_view(
                        tool_ctx, candidate, receipt, proposal.get("review_transfers") or [], proposal.get("review_notes") or [])
                    # The mind's own review selection (review_notes/transfers) replaces the index in place; an ordinary
                    # fold changes no index before its note.
                    floor = None if proposal.get("review_notes") or proposal.get("review_transfers") else fold_note_position(
                        candidate, receipt)
                    candidate = refresh_compacted_review_context(tool_ctx, candidate, floor=floor, **(
                        {"selection": review_pointer} if review_pointer else {}))
            except compact.SELECTION_FAILURES as exc:
                receipt = compact.selection_failure(receipt, exc)
    if memory_plan is not None and receipt["status"] in ("applied", "no_op"):
        from ouroboros.memory_floor import owner_note_capsule
        try:
            with complete_reads():
                note = owner_note_capsule(memory_plan, addresses, proposal.get("working_note", ""), request,
                    drive_root=ctx.drive_root or pathlib.Path(ctx.drive_logs).parent, task_id=ctx.task_id, mode=mode,
                    written_at=proposal.get("written_at"))
            candidate = memory_plan.reproject_transcript(candidate, mode) + ([note] if note else [])
            receipt.update(status="applied", memory_view=memory_price)
        except compact.SELECTION_FAILURES as exc:
            refusal = read_refusal(exc)
            if refusal is None and not isinstance(exc, ValueError):
                raise
            receipt = (compact.selection_failure(receipt, exc) if refusal is not None else
                       {"status": "selection_failed", "reason": str(exc)})
    # A manifest row a call carries stays true; a text turn names its tools in the connections map.
    if receipt["status"] == "applied" and any(row.get('_host_context_kind') == 'tool_manifest' for row in candidate):
        from ouroboros.tools.tool_discovery import update_resident_notice
        candidate = copy.deepcopy(candidate)
        update_resident_notice(ctx.tools, schemas, candidate)
    if pending is not None:  # an applied view's facts, kept with the receipt they appear in
        receipt.update(compact.fold_receipt_facts(proposal["observed"]["messages"], candidate, receipt))
    receipt_source, retained_receipt = None, None
    if receipt["status"] not in ("no_op", "selection_failed"):  # a failed fold's row: ``kept_view``
        from ouroboros.artifacts import store_actor_source_bytes
        import hashlib
        head = compact.receipt_head(receipt, proposal["observed"]["messages"] if pending is not None else None, candidate)

        raw = recorded_json({"stage": "candidate_materialization", "published": False,
                          "receipt": receipt}, ensure_ascii=False, sort_keys=True).encode("utf-8")
        try:
            source = store_actor_source_bytes(
                ctx.drive_root or pathlib.Path(ctx.drive_logs).parent, ctx.task_id,
                category="context_checkpoints", source_id=hashlib.sha256(raw).hexdigest(),
                data=raw, extension="json")
            notice = {**head, "receipt_source": {  # read_file(root, path) reads it as is
                key: source[key] for key in ("kind", "root", "path", "size", "sha256")}}
            from ouroboros.context_timing import prologue_step
            from ouroboros.observability import promote_task_source_ref
            from ouroboros.task_custody import canonical_owner_root

            root = ctx.drive_root or pathlib.Path(ctx.drive_logs).parent
            try:  # its time rides the next round's receipt as ``prologue.source_retention``
                prologue_step(tool_ctx, "source_retention", promote_task_source_ref, root,
                              getattr(tool_ctx, "budget_drive_root", None) or canonical_owner_root(root),
                              source, task_id=ctx.task_id)
                retained_receipt = copy.deepcopy(receipt)
                receipt_source = {**source, "task_id": ctx.task_id}
            except compact.RECEIPT_RETENTION_FAILURES as exc:
                # The local receipt remains valid; the event keeps all structures.
                notice["receipt_retention_error"] = compact.receipt_retention_error(exc)
        except (OSError, ValueError):
            notice = {**head, "receipt_source": "unavailable"}
        if memory_price:
            notice["memory_view"] = memory_price
        if receipt["status"] == "applied":  # what the fold freed and kept; the next request's count measures its re-read
            observed = proposal["observed"]["messages"] if pending is not None else None  # what the fold counted
            facts = compact.fold_facts_view(receipt, observed, stored=notice["receipt_source"] != "unavailable")  # else inline
            notice.update(reclaimed_tokens=receipt.get("reclaimed_tokens"), residue=compact.residue_by_kind(candidate),
                          resulting_input_tokens=(receipt.get("fit") or {}).get("estimated_input_tokens"),
                          basis="host estimates", **{key: value for key, value in facts.items() if value})
        exceptions = receipt.get("request_exceptions") or []
        if receipt.get("inherited_selections_unapplied"):
            notice["inherited_selections_unapplied"] = receipt["inherited_selections_unapplied"]
        if exceptions:
            notice["request_exceptions"] = exceptions
        with_receipt = [*candidate, compact.receipt_row(notice)]
        try:
            final_fit = fit_candidate(copy.deepcopy(with_receipt), copy.deepcopy(schemas))
            for detail in ("sample", "request_exceptions", "bodies_removed", "notes_kept"):
                if final_fit.get("accepted") is True or detail not in notice:
                    continue  # optional detail must not undo a fitting view; the counted omission names the receipt
                notice[f"{detail}_omitted"] = len(notice.pop(detail))  # an inline list (no address); notes stay in view
                if detail == "bodies_removed":
                    notice.pop("restore_checkpoint", None)
                with_receipt = [*candidate, compact.receipt_row(notice)]
                final_fit = fit_candidate(copy.deepcopy(with_receipt), copy.deepcopy(schemas))
        except Exception as exc:
            final_fit = {"accepted": False, "reason": type(exc).__name__}
        if final_fit.get("accepted") is True:
            candidate = with_receipt
            receipt["fit_after"] = final_fit
        else:
            receipt.update(status="fit_rejected", fit=final_fit)
            candidate = messages
            ctx.emit_progress("Context view kept unchanged: the complete candidate and receipt do not fit.")
    if receipt["status"] == "applied" and review_pointer is not None:
        from ouroboros.review_history_view import publish_review_history_view
        try:
            publish_review_history_view(tool_ctx, review_capsule, receipt, transfers=review_transfers,
                                        pointer=review_pointer, expected_selection=expected_selection)
            receipt["selected_review_history_view"] = review_pointer
        except compact.SELECTION_FAILURES as exc:
            receipt = compact.selection_failure(receipt, exc, publishing=True)
    if receipt["status"] == "selection_failed":  # the earlier view, its arrivals and why, as the next request goes
        candidate = compact.kept_view(messages, receipt, lambda rows: plain_fit(rows, copy.deepcopy(current_tools)))
        ctx.emit_progress("Context view kept unchanged: this fold could not be applied.")
    if receipt["status"] == "applied":
        if memory_plan is not None:
            tool_ctx.context_fit_plan = tool_ctx._authored_memory_plan = memory_plan
            from ouroboros.loop_model_call import _adopt_view_facts
            from ouroboros.primary_route_observation import hold_selection
            _adopt_view_facts(tool_ctx, memory_plan, mode)
            hold_selection(tool_ctx, addresses, owner_note=bool(proposal.get("working_note", "").strip()))
            sanction_rewrite(tool_ctx, "compaction", scope="system")  # the chosen memory form rebuilt the system row
        receipt["view_revision"] = receipt["after_transcript_sha256"] = context_reclaim_transcript_sha256(candidate)
        from ouroboros.main_context_authority import publish_working_notes

        publish_working_notes(tool_ctx, candidate)  # a successor's notes row, review history or not
        source_append = bool(receipt.get("restored_unit_refs")) and not receipt.get("selection_fingerprint") and schemas == current_tools
        current_tools[:] = schemas
        if not source_append:
            invalidate_task_cache_splits(ctx.task_id)
            prune_reclaim_trace_refs(tool_ctx, candidate)
            sanction_rewrite(tool_ctx, "compaction")
    if mode == "nano" and selected_names is not None and receipt["status"] in {"applied", "no_op"}:
        remember_nano_selection(tool_ctx, schemas)
    tool_ctx._pending_compaction = None
    tool_ctx._pending_tool_schema_names = None
    tool_ctx._context_view_receipt = receipt
    event_receipt = receipt
    if receipt_source is not None:
        # The saved candidate precedes the final fit and publication. Only equal
        # structures move behind its reader; later facts stay in the event.
        at_source = {key: len(value) for key, value in receipt.items()
                     if isinstance(value, (dict, list, tuple)) and value == retained_receipt.get(key)}
        source_ref = {key: value for key, value in receipt_source.items() if key != "read"}
        receipt_source["read"] = {"tool": "memory_read", "arguments": {"source_ref": source_ref}}
        event_receipt = {**{key: value for key, value in receipt.items() if key not in at_source},
                         "at_source": at_source, "receipt_source": receipt_source,
                         "receipt_stage": "candidate_materialization"}
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs,
                                   {"checkpoint_kind": "context_view", "round": ctx.round_idx, **event_receipt})
    return candidate


@dataclass
class _RoundLimitContext:
    messages: List[Dict[str, Any]]
    llm: LLMClient
    active_model: str
    active_effort: str
    max_retries: int
    drive_logs: pathlib.Path
    task_id: str
    round_idx: int
    event_queue: Optional[queue.Queue]
    accumulated_usage: Dict[str, Any]
    task_type: str
    active_use_local: bool
    max_rounds: Optional[int]  # None = no round limit (the round gate never fires)
    deadline_ts: Optional[float] = None
    # Drive root for durable salvage (latest_llm_response_text) on the provider-death
    # path; optional so existing positional construction stays valid.
    drive_root: Optional[pathlib.Path] = None
    # STATUS/budget drive root + root task id for the forced-finalization
    # orphan note: child results live under the parent BUDGET drive, not a
    # (possibly forked) drive_root — same root get_task_result uses.
    status_drive_root: Optional[pathlib.Path] = None
    root_task_id: str = ""
    delivery_candidate: Optional[DeliveryCandidate] = None
    tools: Optional[ToolRegistry] = None
    llm_trace: Optional[Dict[str, Any]] = None
    incoming_messages: Optional[queue.Queue] = None
    owner_msg_seen: Optional[set] = None
    forced_service_evidence_fingerprint: str = ""
    # The round's exact tool envelope, so a forced wrap-up call keeps the same
    # provider prefix as the working round instead of rebuilding it tool-less.
    # LAST field: existing positional construction (tests included) stays valid.
    tool_schemas: Optional[List[Dict[str, Any]]] = None
    emit_progress: Optional[Callable[..., None]] = None  # the room's progress: a forced answer shows what it displaced
    resume_candidate: bool = False


def _best_effort_tail(*, urgent: bool = False) -> str:
    tail = _loop()._FORCED_BEST_EFFORT_TAIL
    return tail.replace(" now ", " NOW ", 1) if urgent else tail


def _handle_round_limit(ctx: _RoundLimitContext) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    finish_reason = f"⚠️ Task exceeded MAX_ROUNDS ({ctx.max_rounds})."
    prompt = f"[ROUND_LIMIT] {finish_reason} {_best_effort_tail()}"
    return _loop()._forced_final_answer(ctx, prompt=prompt, fallback_text=finish_reason, reason_code="round_limit")


def _handle_forced_finalization(ctx: _RoundLimitContext, reason: str) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Finalize within the cooperative grace window."""
    reason_lines = str(reason or "").splitlines()
    if reason_lines and reason_lines[0].strip() == REASON_OWNER_REQUESTED_FINALIZATION:
        return _handle_owner_stop_finalization(ctx, str(reason))
    if reason_lines and reason_lines[0].strip() == REASON_OWNER_STOPPED_DIRECT_TURN:
        return _handle_direct_turn_hard_stop(ctx)
    from ouroboros.project_dialogue import TASK_CAUSE_PHRASES

    # The host fallback speaks the rail's owner sentence; an unknown rail stays raw.
    rail = (reason_lines[0].strip() if reason_lines else "") or "deadline"
    cause = TASK_CAUSE_PHRASES.get(rail, f"Task reached {rail}")
    fallback = f"⚠️ {cause}; finalization grace produced no answer."
    if held_in_round(ctx):
        return finish_held_round(ctx, fallback, "finalization_grace", control=rail)
    prompt = (f"[FINALIZE_NOW] The supervisor opened a finalization grace window (reason: {reason or 'deadline'}). "
              f"The task will be stopped shortly. {_best_effort_tail(urgent=True)}")
    return _loop()._forced_final_answer(ctx, prompt=prompt, fallback_text=fallback, reason_code="finalization_grace")


def _handle_direct_turn_hard_stop(ctx: _RoundLimitContext, reply: Any = None) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Stop now for an in-process turn ends, without a paid Wrap up, with its candidate, the ``reply`` its last call
    just gave, or a typed host fallback.
    Unlike a killed pooled worker it can still reach post-work: ``emit_task_results`` copies the skip marker
    to the task before ``post_task_checkpoint.is_root_post_task`` decides, preventing any post-Stop model call.
    """
    live_trace = getattr(ctx, "llm_trace", None)
    llm_trace = live_trace if isinstance(live_trace, dict) else {}
    tool_ctx = getattr(getattr(ctx, "tools", None), "_ctx", None)
    if tool_ctx is not None:
        tool_ctx._skip_post_task_synthesis = True
    _loop()._finalize_forced_services(ctx, llm_trace)
    ctx.accumulated_usage["execution_status"] = "failed"
    ctx.accumulated_usage["reason_code"] = REASON_OWNER_REQUESTED_FINALIZATION
    from supervisor.owner_stop import host_stop_origin
    # The accepted frame names the host (``owner_stop.host_stop_source``); an open Stop still wins at the terminal.
    if host := host_stop_origin(getattr(tool_ctx, "_host_stop_source", "")):
        ctx.accumulated_usage["cancel_origin"] = host
    notice = restored_loss_words(ctx.accumulated_usage, ctx.round_idx)
    candidate = _loop()._current_delivery_candidate(ctx, llm_trace) or reply
    if candidate is not None:
        return _loop()._forced_fallback_result(
            ctx, llm_trace, candidate.full_text, REASON_OWNER_REQUESTED_FINALIZATION,
            retained_source="owner_stop_retained_candidate", provider_notice=notice,
        )
    return _loop()._forced_fallback_result(
        ctx, llm_trace,
        f"⏹ {'A restart or shutdown' if host else 'The owner'} stopped this chat turn; no further work was done.{notice}",
        REASON_OWNER_REQUESTED_FINALIZATION, source="owner_stopped_direct_turn",
    )


def _handle_owner_stop_finalization(
    ctx: _RoundLimitContext, control_text: str,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Owner-requested finalization: zero or one tool-less model turn; one where newer words overtook the kept answer."""
    llm_trace = live if isinstance(live := getattr(ctx, "llm_trace", None), dict) else {}
    fallback = "⚠️ The owner requested finalize-then-stop; no final answer could be produced inside the grace window."
    candidate = _loop()._current_delivery_candidate(ctx, llm_trace)
    if candidate is not None and not candidate.overtaken or _owner_stop_window_elapsed(ctx):
        _loop()._finalize_forced_services(ctx, llm_trace)
        ctx.accumulated_usage.update(execution_status="failed", reason_code=REASON_OWNER_REQUESTED_FINALIZATION)
        return _loop()._forced_fallback_result(
            ctx, llm_trace, candidate.full_text if candidate is not None else fallback,
            REASON_OWNER_REQUESTED_FINALIZATION,
            **({"retained_source": "owner_stop_retained_candidate"} if candidate is not None
               else {"source": "owner_stop_window_elapsed"}),
        )
    child_block = "\n".join(str(control_text or "").splitlines()[1:]).strip()
    prompt = (f"[OWNER_STOP] The owner asked this task to summarize and stop now. {_best_effort_tail(urgent=True)} "
              f"Do not start new work." + (f"\n\n{child_block}" if child_block else ""))
    return _loop()._forced_final_answer(
        ctx, prompt=prompt, fallback_text=fallback,
        reason_code="owner_requested_finalization", single_semantic_turn=True,
    )


def _handle_provider_unavailable(
    ctx: _RoundLimitContext, *, error_kind: str = "provider_unavailable",
    wait_cause: str = "", waited_sec: float = 0.0,
    control_reason: Optional[str] = None,
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Provider-death rail wrapper: every arm carries terminal provenance, decided by
    ``_provider_unavailable_result`` where the salvage is known (retained model
    output is ``host_salvage``, the host's own notice ``host_notice``, model
    candidates ``model_final``). Read the recognized control here so ordinary
    and delegated-hold terminal paths share the same cause."""
    owner_ctx = getattr(ctx.tools, "_ctx", None)
    if control_reason is None:
        control_reason = str(getattr(owner_ctx, "_transport_repeat_control_reason", "") or "")
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN, host_stop_origin, owner_stop_origin
    if host := host_stop_origin(getattr(owner_ctx, "_host_stop_source", "")):  # the accepted frame's alone
        ctx.accumulated_usage["cancel_origin"] = host  # the host's teardown ended the wait; its notice says so
    result = _loop()._provider_unavailable_result(
        ctx, error_kind=error_kind, wait_cause=wait_cause, waited_sec=waited_sec,
        control_reason=control_reason,
    )
    if host:
        result[1].setdefault("cancel_origin", host)
    if control_reason == REASON_OWNER_STOPPED_DIRECT_TURN and result[1].get("reason_code") == "provider_unavailable":
        # This accepted Stop ended the wait. Keep the provider failure/UNKNOWN
        # facts, carrying the control beside them on the existing stop origin.
        root = getattr(owner_ctx, "budget_drive_root", None) or ctx.drive_root
        origin = owner_stop_origin(root, ctx.task_id) if root else {}
        if origin.get("stop_policy") == "immediate":
            result[1]["cancel_origin"] = {**origin, "control_reason": control_reason}
    elif control_reason == REASON_OWNER_REQUESTED_FINALIZATION:
        # An accepted Wrap up ended the wait: the forced rail's record (``trace_refs``) keeps it beside the provider's
        # facts, as a model wait's control (``_handle_model_wait_control``); cause and stop origin stay as composed.
        result[2].setdefault("forced_finalization", {})["control_reason"] = control_reason
    return result


def _loop_exit_after_exception(
    exc: BaseException, ctx: Optional[_RoundLimitContext], exit_ctx: Any, llm_trace: Dict[str, Any],
    transport_episode: Optional[TransportWaitEpisode],
) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Return a refused opening as its own notice. Outside the model-call try, route controls ending tool
    admission or a budget hold through the same deadline/stop rails as a live wait. Re-raise already
    routed controls (including Stop for supervisor settlement) and all other errors with their loop evidence."""
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.model_wait import ModelWaitInterrupted, propagate_model_control
    from supervisor.worker_chat_lane import ConversationRefusal

    if isinstance(exc, ConversationRefusal):
        exit_ctx.accumulated_usage.update(exc.usage)
        return exc.owner_text, exit_ctx.accumulated_usage, llm_trace
    if isinstance(exc, PhysicalDispatchInterrupted):
        try:
            propagate_model_control(exc, role="main")
        except ModelWaitInterrupted as interrupted:
            exc = interrupted
    controlled = None
    if isinstance(exc, ModelWaitInterrupted) and ctx is not None and not getattr(exc, "control_rails_seen", False):
        controlled = _handle_model_wait_control(ctx, exc, transport_episode=transport_episode)
    if controlled is None:
        exit_ctx.attach_exception_evidence(exc)
        raise exc
    text, accumulated_usage, forced_trace = controlled
    _loop()._merge_finalization_trace(llm_trace, forced_trace)
    return text, accumulated_usage, llm_trace


def _handle_model_wait_control(
    ctx: _RoundLimitContext, error: Any, *, transport_episode: Optional[TransportWaitEpisode] = None, post_batch=False,
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Rejoin the existing terminal rails after a model call yields to control.

    The interrupted provider is not a new summary opportunity. Retain the
    candidate through the common no-call recorder; hard pooled cancellation
    remains the supervisor's death-then-settlement transaction.
    """
    from ouroboros.cancel_intents import STOP_POLICY_IMMEDIATE, active_intent, stop_policy
    from ouroboros.model_wait import OWNER_WORDS_WAITING, ModelWaitInterrupted, current_model_wait, pause_control_kind, propagate_model_control
    from ouroboros.transport_custody import _no_create, outcome_unknown_on_chain, provider_unsent

    reason = error.control_reason
    # Routed ONCE: whatever this rail re-raises is final for the loop (the
    # supervisor owns a Stop's settlement); the loop's outer handler, which
    # catches a hold's interruption raised outside the model call, must not
    # hand the same error back here.
    error.control_rails_seen = True
    if reason in {"owner_model", OWNER_WORDS_WAITING, "route_moved"}:  # route_moved: route_choice.ROUTE_MOVED_WAKE
        from ouroboros.compatible_profiles import drain_owed_custody; drain_owed_custody()
        return None  # a refused call's wait or a granted repeat yielded; the next drain applies the primary or the words
    if reason == "owner_launch_authority_unavailable" and not post_batch:
        # Only the positively unsent handoff waits, and only on positive lock contention;
        # sent effects never retry. Reuse this task's live stack and control/deadline
        # checks, no scheduler. Any other physical cause (permission, identity, kernel)
        # ends the wait typed with that cause; the original unsent evidence rides along.
        from ouroboros.owner_pause import LaunchBusy, OwnerPauseRefused, launch_admission
        from ouroboros.store import StoreBusy
        from ouroboros.usage_accounting import current_usage_scope
        from ouroboros.llm_attempt import require_physical_dispatch_window
        while True:
            try:
                require_physical_dispatch_window()
                with launch_admission(current_usage_scope()):
                    pass
                return None
            except (OwnerPauseRefused, StoreBusy) as exc:
                busy = isinstance(exc, (LaunchBusy, StoreBusy))
                if busy and exc.reason == "contention" and getattr(exc, "rollback_confirmed", None) is not False:
                    import time
                    from ouroboros.budget_pause import _HOLD_POLL_SEC

                    time.sleep(_HOLD_POLL_SEC)
                    continue
                cause = f"{reason}:{exc.reason}" if busy else str(exc)
                error = ModelWaitInterrupted(cause, role=error.model_role, cause=error)
            except Exception as exc:
                # Physical pre-send controls carry no model_role. Rejoin the
                # same typed contract as the model-call boundary, retaining the
                # no-dispatch cause instead of leaking it or masking Stop.
                try:
                    propagate_model_control(exc, role=error.model_role)
                except ModelWaitInterrupted as interrupted:
                    error = interrupted
                else:
                    raise
            reason = error.control_reason
            break

    def keep_ledger_attempts(*ids: str) -> None:
        usage = ctx.accumulated_usage
        usage["ledger_attempt_ids"] = list(dict.fromkeys((*usage.get("ledger_attempt_ids", []), *ids)))

    if reason == "owner_pause":
        # Before request bytes (a pre-dispatch wait or the send's launch
        # handoff) nothing is in flight. After them the receiver abandoned its
        # local wait: the sender settles and retains the late answer, which is
        # never adopted; the loop pauses at the previous ready point.
        from ouroboros.budget_pause import enter_owner_pause

        if getattr(error, "receiver_abandoned", False):
            abandoned = list(getattr(error, "ledger_attempt_ids", None) or [])
            keep_ledger_attempts(*getattr(error, "call_attempt_ids", ()), *abandoned)  # the call's others ended: counted, not lost
            owner_ctx = getattr(ctx.tools, "_ctx", None)
            if owner_ctx is not None:
                owner_ctx._abandoned_model_attempts = list(dict.fromkeys([
                    *(getattr(owner_ctx, "_abandoned_model_attempts", None) or []), *abandoned]))
        if post_batch:
            from ouroboros.working_checkpoint import save_before_effects
            save_before_effects(ctx, "post_batch")
        enter_owner_pause(ctx)
        return None

    def end_wait(detail: str) -> None:  # once, by whichever control or authority park ends this worker's round
        if transport_episode is not None:
            end_episode_budget(transport_episode, ctx.drive_logs, ctx.task_id, ctx.active_model, detail=detail)

    if reason not in {"cancelled", "finalize_requested", "deadline", "execution_deadline", "absolute_ceiling"}:
        if pause_control_kind(error) == "authority":
            # An unreadable owner-Pause fence or launch lock is neither a Stop nor money. Save the
            # same work on the technical rail if it can be captured; otherwise keep this typed cause.
            from ouroboros.budget_pause import RAIL_CONTROL_AUTHORITY, request_pause

            try:
                request_pause(ctx, rail=RAIL_CONTROL_AUTHORITY, scope="task", reason_text=f"control authority unreadable: {reason}", cause=reason)
            finally:  # that save carries the round's wait (``loop._wait_to_park``, or the round top); this worker's own ends
                end_wait(reason)
        raise error
    owner = current_model_wait()
    root = ctx.status_drive_root or ctx.drive_root
    intent = active_intent(root, ctx.task_id) if root is not None else None
    hard_stop = isinstance(intent, dict) and stop_policy(intent) == STOP_POLICY_IMMEDIATE
    if hard_stop or reason != "finalize_requested":  # a Pause never comes here: every ending control closes the open wait
        end_wait(reason)
    from supervisor.owner_stop import runner_reads_stop  # a carried Presence author ends on its own Stop rail (#2012)
    if hard_stop and owner is not None and owner.worker_slot_held and not runner_reads_stop(owner):
        final = ModelWaitInterrupted("cancelled", role=error.model_role, cause=error)
        final.control_rails_seen = True
        raise final from error

    controls = _drain_incoming_messages(
        ctx.messages, ctx.incoming_messages or queue.Queue(), ctx.drive_root,
        ctx.task_id, ctx.event_queue, ctx.owner_msg_seen if ctx.owner_msg_seen is not None else set(),
        owner_ctx=getattr(ctx.tools, "_ctx", None), defer_content_ack=True,
    )
    capture = getattr(error, "physical_attempt_capture", None)
    previous = getattr(error, "previous_error", None)
    same_attempt = (getattr(capture, "provider", None) == "claudexor" and capture.state != "settled"
                    and getattr(previous, "physical_attempt_capture", None) is capture)
    # A not-started operation has a known outcome, but only a refused create leaves Wrap up a send.
    unsent = same_attempt and _no_create(previous) and not controls.get("owner_model")
    unknown = not (same_attempt and provider_unsent(previous)) and outcome_unknown_on_chain(error)
    keep_ledger_attempts(*getattr(error, "ledger_attempt_ids", []), *([capture.attempt_id] if capture is not None else []))
    if unknown:
        ctx.accumulated_usage["_last_llm_error_kind"] = "provider_outcome_unknown"
    control_text = str(controls.get("finalize_now") or "")
    first_line = control_text.splitlines()[0].strip() if control_text else ""
    revoked = reason == "finalize_requested" and not control_text and not hard_stop
    if revoked and not unknown:
        return None  # a revoked control cannot stop a still-unstarted call, nor the round's open wait
    end_wait("finalize_now")
    if hard_stop or first_line == REASON_OWNER_STOPPED_DIRECT_TURN:
        return _handle_direct_turn_hard_stop(ctx)
    if reason == "cancelled":
        raise error
    if revoked:  # a provider already interrupted in flight keeps the ordinary unknown no-resend rail
        return _handle_provider_unavailable(ctx, error_kind="provider_outcome_unknown")
    from ouroboros.llm_attempt import PhysicalDispatchInterrupted
    from ouroboros.usage_accounting import POSITIVE_PHYSICAL_ATTEMPT_STATES

    sent = not unsent and getattr(capture, "state", None) in POSITIVE_PHYSICAL_ATTEMPT_STATES
    if (reason == "finalize_requested" and not sent
            and (unsent or previous is None or isinstance(previous, PhysicalDispatchInterrupted))):
        # A request to finish after the drain, my human's Wrap up or a limit of the host, can still use its bounded
        # finalizer if admission never sent, as one that lands between rounds does. An open wait has its
        # own terminal. Otherwise a stale error-kind alone does not fence the summary, but a physical loss does,
        # even before the fallback walk returns an episode and after the next route clears the last error projection.
        usage = ctx.accumulated_usage
        no_call_source, _ = _loop().provider_no_call_source(usage, False)
        unresolved = (round_lost_answers(usage, ctx.round_idx) or usage.get("_pending_transport_outcome")
                      or isinstance(usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict))
        if transport_episode is not None or (not unresolved and no_call_source in ("", "provider_outcome_unknown_no_resend")):
            return _maybe_early_finalize(ctx, ctx.tools, controls, transport_episode=transport_episode)
    reason_code = (REASON_OWNER_REQUESTED_FINALIZATION
                   if first_line == REASON_OWNER_REQUESTED_FINALIZATION else
                   "deadline_local" if reason == "deadline" else "finalization_grace")
    trace = ctx.llm_trace if isinstance(ctx.llm_trace, dict) else {}
    _loop()._finalize_forced_services(ctx, trace)
    ctx.accumulated_usage.update(execution_status="failed", reason_code=reason_code)
    line = "⚠️ The model wait ended on the task's stop or deadline; no further model call was made."
    fallback = "" if _loop()._live_delivery_candidate(ctx) is not None else _loop()._last_assistant_text(ctx.messages)
    result = no_call_answer(ctx, trace, fallback or line, reason_code, source="model_wait_control",
                            retained_source="model_wait_retained_candidate")
    result[2].setdefault("forced_finalization", {}).update(
        control_reason=reason, operation_id=str(getattr(error, "operation_id", "") or ""),
        physical_attempt_state=str(getattr(capture, "state", "") or ""),
    )
    return result


def local_deadline_remaining(tool_ctx: Any, limit_ctx: Any = None) -> Optional[float]:
    """Seconds left on the task's explicit calendar ``deadline_at`` or API/CLI execution budget, whichever ends first;
    ``None`` without either. A read deadline is also stamped on ``limit_ctx`` for the round's later rails."""
    from ouroboros.model_wait import explicit_execution_window_remaining

    meta = getattr(tool_ctx, "task_metadata", {})
    if not isinstance(meta, dict):
        return None
    deadline = parse_deadline_ts(meta.get("deadline_at"))
    execution_left = explicit_execution_window_remaining(tool_ctx)
    if deadline is None and execution_left is None:
        return None
    if deadline is not None and limit_ctx is not None:
        limit_ctx.deadline_ts = deadline.timestamp()
    return min(value for value in ((deadline - _loop().utc_now()).total_seconds() if deadline else None,
                                   execution_left) if value is not None)


def _maybe_deadline_local_finalize(
    ctx: _RoundLimitContext, tools: ToolRegistry
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Loop-local graceful finalization on an explicit task deadline or execution budget.

    When a round boundary enters the finalization reserve on an explicit calendar
    ``deadline_at`` or API/CLI ``execution_timeout_sec`` (#939) — and neither an
    elapsed bound nor a lost answer bars a fresh send — ask for a final answer
    without executing ordinary host tools. If a bound interrupts an in-flight model
    call, this loop skips its host tools and makes no further answer request. Never fires
    without an explicit bound; confirmed waits extend only the execution budget."""
    remaining = local_deadline_remaining(tools._ctx, ctx)
    if remaining is None or remaining > task_pacing.effective_finalization_reserve_sec(tools._ctx):
        return None
    from ouroboros.loop_completion_schema import ends_before_revision

    if remaining <= 0.0 and ends_before_revision(tools._ctx, _loop()._live_delivery_candidate(ctx), "deadline_local"):
        from ouroboros.model_wait import ModelWaitInterrupted
        return _handle_model_wait_control(ctx, ModelWaitInterrupted("deadline"))
    if lost_in_round(ctx):
        return None  # the next ordinary request meets the deadline's own admission
    fallback = "⚠️ Task reached its deadline; local finalization produced no answer."
    if held_in_round(ctx):
        return finish_held_round(ctx, fallback, "deadline_local")
    prompt = (f"[DEADLINE] The task's remaining time is ~{max(0.0, remaining)/60:.1f} min "
              f"and the run will stop at it. {_best_effort_tail(urgent=True)}")
    return _loop()._forced_final_answer(ctx, prompt=prompt, fallback_text=fallback, reason_code="deadline_local")


def _maybe_early_finalize(
    limit_ctx: _RoundLimitContext, tools: ToolRegistry, controls: Dict[str, Any],
    *, transport_episode: Optional[TransportWaitEpisode] = None,
    cost_ceiling: Optional[task_pacing.CostCeiling] = None,
) -> Optional[Tuple[str, Dict[str, Any], Dict[str, Any]]]:
    """Consume supervisor grace, then local deadline, then the round's cost rail."""
    if controls.get("finalize_now"):
        # The owner's "Stop now" on a direct turn costs no call, so it is
        # honest whatever the transport is doing — never reported to the owner
        # as a provider-outage terminal.
        control = (str(controls["finalize_now"]).splitlines() or [""])[0].strip()
        if control == REASON_OWNER_STOPPED_DIRECT_TURN:
            end_episode_budget(transport_episode, limit_ctx.drive_logs, limit_ctx.task_id, limit_ctx.active_model, detail="finalize_now")
            return _handle_direct_turn_hard_stop(limit_ctx)
        if transport_episode is not None:
            # Every other finalize_now flavor during an active outage takes the
            # honest no-resend terminal (rationale in the helper); control
            # bookkeeping was done by the drain, terminalization is prompt.
            return _finalize_now_transport_terminal(
                transport_episode, drive_logs=limit_ctx.drive_logs,
                task_id=limit_ctx.task_id, model=limit_ctx.active_model, control_reason=control,
                handle_provider_unavailable=functools.partial(_handle_provider_unavailable, limit_ctx),
            )
        if lost_in_round(limit_ctx):
            # Its wait can be closed already (a granted repeat's route moved before this drain): still no paid recap.
            return _handle_provider_unavailable(limit_ctx, error_kind="provider_outcome_unknown", control_reason=control)
        if controls.get("finalize_deadline_ts") is not None:
            _narrow_round_deadline(limit_ctx, controls["finalize_deadline_ts"])
        return _loop()._handle_forced_finalization(limit_ctx, str(controls["finalize_now"]))
    # A completed-tool wait may expire without a mailbox control. Preserve
    # that existing execution bound before a soft-budget finalizer labels it.
    from ouroboros.model_wait import ModelWaitInterrupted

    waiter = getattr(tools._ctx, "model_wait_context", None)
    reason = waiter.control_reason() if waiter is not None else None
    retained = getattr(limit_ctx, "resume_candidate", False)
    if (reason in {"absolute_ceiling", "execution_deadline"} or (retained and reason in {"cancelled", "deadline"})
            or (transport_episode is not None and reason == "cancelled")):
        return _handle_model_wait_control(limit_ctx, ModelWaitInterrupted(reason),
                                          transport_episode=transport_episode)
    # The owner's Pause (a Stop above still wins): the root's durable fence, not
    # the wake control, decides; entering the exact pause buys no model round.
    from ouroboros.budget_pause import enter_cold_sleep, enter_owner_pause

    enter_owner_pause(limit_ctx)
    enter_cold_sleep(limit_ctx)  # the model's own cold sleep armed in the last tool batch
    if retained:
        # A selected answer does not need a paid wrap-up. An actual elapsed bound still ends it.
        if (remaining := local_deadline_remaining(tools._ctx, limit_ctx)) is not None and remaining <= 0.0:
            return _handle_model_wait_control(limit_ctx, ModelWaitInterrupted("deadline"), transport_episode=transport_episode)
        return None
    # An active episode owns the deadline sliver: its last free redial +
    # no-resend terminal replace the paid deadline_local finalize call.
    if transport_episode is None and (deadline_result := _maybe_deadline_local_finalize(limit_ctx, tools)) is not None:
        return deadline_result
    # Typed soft landing: the ledger fence stays the untouched backstop;
    # an exhausted ceiling wraps up BEFORE spending a round, even in an outage.
    return _loop()._soft_land_exhausted_ceiling(limit_ctx, cost_ceiling) if cost_ceiling is not None else None


def _finalize_limit_ctx(
    ctx: "_RoundLimitContext", tools: Any,
    llm_trace: Optional[Dict[str, Any]] = None,
) -> "_RoundLimitContext":
    """Resolve the deadline + STATUS/budget drive root + root task id from the live
    ToolContext onto an already-constructed round-limit context (child results live under
    the parent BUDGET drive, not the forked drive_root), then attach the live tool/trace
    references needed to publish a forced DeliveryCandidate. Returns the same (mutated)
    context."""
    meta = getattr(tools._ctx, "task_metadata", {}) if isinstance(getattr(tools._ctx, "task_metadata", {}), dict) else {}
    ctx.deadline_ts = _loop()._task_deadline_epoch(tools)
    ctx.status_drive_root = pathlib.Path(
        str(meta.get("budget_drive_root") or getattr(tools._ctx, "budget_drive_root", "") or "")
        or (ctx.drive_root if ctx.drive_root is not None else pathlib.Path(ctx.drive_logs).parent)
    )
    ctx.root_task_id = str(meta.get("root_task_id") or ctx.task_id)
    candidate = getattr(tools._ctx, "_delivery_candidate", None)
    ctx.delivery_candidate = candidate if isinstance(candidate, _loop().DeliveryCandidate) else None
    ctx.tools = tools
    ctx.llm_trace = llm_trace
    return ctx


# ---------------------------------------------------------------------------
# Model-free rungs of size recovery (provider refusal or a known-window prediction; walked by
# ``loop_model_call._recover_context_overflow`` on the round-call context).
# ---------------------------------------------------------------------------


def _measure_trial_candidate(ctx: Any, messages: list, *, frame=None, facts_cost=False, refresh_facts=False, in_place=False) -> Any:
    """Measure ``messages`` as the sealed candidate with its next facts line; the live round stays untouched (``in_place``: they are the caller's own copy, left prepared as measured)."""
    from ouroboros.loop_messages import append_context_facts

    trial = copy.copy(ctx)
    trial.messages = messages if in_place else copy.deepcopy(messages)
    trial.accumulated_usage = dict(ctx.accumulated_usage)
    trial.tools = copy.copy(ctx.tools)
    trial.tools._ctx = copy.copy(ctx.tools._ctx)
    trial.tools._ctx.messages = trial.messages
    trial.tools._ctx._accumulated_usage = trial.accumulated_usage
    if frame is not None:
        trial.context_fit_plan, trial.active_context_mode, trial.tool_schemas = frame
        trial.tools._ctx.context_fit_plan = trial.context_fit_plan
        trial.tools._ctx.active_context_mode = trial.active_context_mode
    before = None
    if refresh_facts or messages is not ctx.messages:
        _loop().seal_task_transcript(trial.messages)
        if facts_cost:
            before = _loop()._measure_round_main_fit(trial, automatic_pass_used=True)
        append_context_facts(trial)
    after = _loop()._measure_round_main_fit(trial, automatic_pass_used=True)
    if not facts_cost:
        return after
    return after, (max(0, after.measurement.estimated_input_tokens - before.measurement.estimated_input_tokens)
                   if before and after else 0)


def _run_emergency_address_pass(ctx: Any, disposition: Any, *, rung: str, goal_tokens: Optional[int] = None,
                                cause: str = "context_size") -> Any:
    """Publish a source view, pricing its next facts once across successive replacements.

    An unknown goal takes the category. Only a provider-started pass may release a shown chosen read."""
    from ouroboros.context_budget import ContextReclaimRequest
    from ouroboros.context_compaction import context_reclaim_transcript_sha256
    from ouroboros.context_source_view import emergency_address_view
    from ouroboros.window_learning import read_room

    measurement = disposition.measurement
    tool_ctx = ctx.tools._ctx
    # This round's first size pass names the host rows its batch's first show did not count (C2 S3,
    # X11): on the tool context while its candidates are measured, kept only if it applies.
    first = cause == "context_size" and (getattr(tool_ctx, SIZE_PASS_ROWS_ATTR, None) or {}).get("round") != ctx.round_idx
    if first:
        setattr(tool_ctx, SIZE_PASS_ROWS_ATTR, size_pass_host_rows(ctx))

    policy = getattr(ctx, "refusal_policy", None) if cause == "context_size" else None

    def measure_candidate(messages: list) -> int:
        trial = _measure_trial_candidate(ctx, messages, refresh_facts=bool(policy and policy.get("facts_priced")))
        return trial.measurement.estimated_input_tokens

    from ouroboros.review_history_view import materialize_change_parts  # host_copies: old review rows hand over
    request = ContextReclaimRequest(
        route_fp=measurement.route_fp, round_id=measurement.round_id,
        transcript_sha256=context_reclaim_transcript_sha256(ctx.messages),
        measurement_basis=measurement.measurement_basis, measurement_density=measurement.measurement_density,
        reclaim_goal_tokens=int(goal_tokens) if goal_tokens else WHOLE_CATEGORY, allow_partial_shrink=True,
    )
    rebuilt, receipt = emergency_address_view(
        ctx.messages, request, rung=rung, cause=cause, hand_over=lambda rows: materialize_change_parts(tool_ctx, rows),
        observation=getattr(tool_ctx, "_last_context_observation", {}) or {},
        measure_candidate=measure_candidate,
        trace_refs_by_tool_call_id=reclaim_trace_refs(tool_ctx),
        drive_root=pathlib.Path(ctx.drive_root or ctx.drive_logs.parent), task_id=ctx.task_id,
        usable_input=read_room(ctx, disposition),
        **({"release_shown_chosen": bool(policy.get("provider_refused"))}
           if policy and rung == "bodies" else {}),
    )
    if receipt.status == "applied":
        from ouroboros.context_renewal import publish_reclaimed_transcript

        publish_reclaimed_transcript(ctx, rebuilt, by=f"{(policy or {}).get('by', 'refusal_pass') if cause == 'context_size' else cause}:{rung}")
        if policy is not None:
            policy["facts_priced"] = True
    elif first:
        setattr(tool_ctx, SIZE_PASS_ROWS_ATTR, None)  # a pass that changed nothing names nothing
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "type": "context_reclaim", "checkpoint_kind": "context_reclaim_emergency", "rung": rung, "cause": cause,
        "round": ctx.round_idx, "route_fp": measurement.route_fp, "round_id": measurement.round_id,
        "status": receipt.status, "reclaimed_tokens": receipt.reclaimed_tokens,
        "checkpoint_ref": receipt.checkpoint_ref, "selected_unit_ids": list(receipt.selected_unit_ids),
        **({"fit": fit_info} if (fit_info := getattr(receipt, "fit", None)) else {}),
    })
    return receipt


def _coarsen_memory_view(ctx: Any, fit: Any, *, saving: Optional[int] = None, slack: int = 0, telling_floor: bool = False,
                         tellings_only: bool = False, measured: bool = False, last_forms: bool = False) -> bool:
    """Narrow memory beside the actual transcript without inventing a smaller route window.

    Memory and ordinary host forms pay the slack. Whole-or-outline sections pay only excess.
    The first measured pass tries tellings before the Map's parts; ``tellings_only`` keeps the Map whole."""
    plan = ctx.context_fit_plan
    measurement = fit.measurement
    if plan is None or getattr(plan, "core", None) is None:
        return False
    mode = str(ctx.active_context_mode or "max")
    before = plan.projection(mode)
    capacity = measurement.capacity_total_tokens
    from ouroboros.window_learning import in_walk, route_schema_trials
    trials = (route_schema_trials(ctx.tools, ctx.messages, ctx.tool_schemas, mode, plan.model, plan.provider == "local")
              if capacity is not None else None)
    unread = start_unread(ctx.tools._ctx, getattr(ctx, "accumulated_usage", None))
    def project(room):
        return plan.reproject_for_route(
            window_tokens=int(capacity or 0), known_window=capacity is not None, admitted=True,
            ratio=measurement.measurement_density,
            output_reserve=int(plan.output_reserve_tokens), tool_schemas=ctx.tool_schemas, start_mode=mode,
            tool_frames=(lambda selected: trials(selected).price()) if trials else None,
            current_messages=ctx.messages, measured_input_tokens=measurement.reprojection_input_tokens,
            reasoning_effort=str(getattr(ctx, "active_effort", "") or ""), input_anchor=getattr(measurement, "reprojection_anchor", None),
            refused_tokens=(int(saving) if saving or (saving == 0 and slack)
                            else max(1, int(measurement.capacity_deficit_tokens or 0))),
            **({"slack_tokens": int(room)} if room else {}),
            unsent_start=unread, **{name: True for name, asked in (
                ("telling_floor", telling_floor), ("tellings_only", tellings_only), ("last_forms", last_forms), ("long_to_nano", in_walk(ctx))) if asked},
        )
    def carried(view):  # what a request holds of memory: its system text and the program data row beside the transcript
        return view.system_content_json, getattr(view, "room_data", "")

    rebound = project(slack)
    raw_goal = measurement.estimated_input_tokens - (saving or 0) - slack
    ceiling = raw_goal if measured or saving else None
    if measured:
        ceiling = (getattr(ctx, "refusal_policy", None) or {}).get("input_ceiling", raw_goal)
    if (slack or measured) and (capacity is not None or ceiling is not None) and (rebound.initial_mode != mode or
            carried(rebound.projection(mode)) != carried(before)):
        selected = rebound.initial_mode
        schemas, note = trials(selected).price() if trials else (ctx.tool_schemas, [])
        rows = [*rebound.reproject_transcript(ctx.messages, selected), *note]
        from ouroboros.send_clock import pending_clock_row_tokens
        priced, charge = _measure_trial_candidate(ctx, rows, frame=(rebound, selected, schemas), facts_cost=True)
        clock = pending_clock_row_tokens(getattr(ctx.tools._ctx, "task_metadata", None), task_type=getattr(ctx, "task_type", ""))
        if charge or clock:
            retry = priced.measurement
            bound = min(WHOLE_CATEGORY if ceiling is None else ceiling, WHOLE_CATEGORY if retry.capacity_total_tokens is None
                        else retry.capacity_total_tokens - retry.response_reserve_tokens + retry.required_book_tokens - slack)
            if retry.estimated_input_tokens + clock > bound:
                rebound = project(slack + max(retry.estimated_input_tokens + clock, raw_goal + charge + clock) - bound)
    selected_mode = rebound.initial_mode
    after = rebound.projection(selected_mode)
    trial = trials(selected_mode) if trials else None
    if (selected_mode == mode and carried(after) == carried(before)
            and (trial is None or trial.schemas == ctx.tool_schemas and not trial.notice)):
        return False
    from ouroboros.loop_model_call import _adopt_view_facts, map_at_parts, shown_fields

    maps_retry = mode == "max" and selected_mode == "low"
    books_only = maps_retry and map_at_parts(after) and (  # named only where the Map really stepped
        (before.memory_facts.get("floor") or {}).get("runs") == (after.memory_facts.get("floor") or {}).get("runs"))
    mode = selected_mode
    ctx.active_context_mode = ctx.tools._ctx.active_context_mode = mode
    ctx.context_fit_plan = rebound
    ctx.tools._ctx.context_fit_plan = rebound
    ctx.messages[:] = rebound.reproject_transcript(ctx.messages, mode)
    if maps_retry and not books_only:
        sanction_rewrite(ctx.tools._ctx, "memory_coarsened", scope="system")
    if trial:
        trial.adopt(ctx.tools._ctx, ctx.tool_schemas, ctx.messages, by="memory_coarsened")
    rewrite_view(ctx.tools._ctx, ctx.task_id, "low_retry" if maps_retry else "memory_coarsened")
    ctx.tools._ctx.messages = ctx.messages
    _adopt_view_facts(ctx.tools._ctx, rebound, mode)  # the narrowed view's fact, read back as a memory shortage
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "checkpoint_kind": "context_fit_low_retry" if books_only else "context_memory_coarsened", "round": ctx.round_idx,
        **({"preferred_mode": plan.preferred_mode, "owner_visible": True} if maps_retry else {}),
        "route_fp": measurement.route_fp, **shown_fields(mode),
        "window_tokens": rebound.window_tokens,
        "input_tokens_estimate": measurement.estimated_input_tokens,
    })
    return True


COLD_RETURN_ATTR = "_cold_returned"  # on a task's tool context: this process resumed it from a continuation


def start_unread(slot: Any, usage: Any = None) -> bool:
    """No request of this work has been read: none recorded as sent or restored as observed (``departure`` has no
    baseline), no reply read its input (``transcript_prefix.note_prefix_answer``'s count in ``usage``, by default the
    slot's; an output-limited or empty reply counts though no prefix was kept) and no cold return
    (``owner_wait.rebind_restored_route``), where an absent record proves nothing. Only such a view is still its
    start (``ContextFitPlan.reproject_for_route(unsent_start=...)``, ``_shorten_book_map``)."""
    from ouroboros.transcript_prefix import _answer

    usage = getattr(slot, "_accumulated_usage", None) if usage is None else usage
    return (departure(slot, (), None) == (0, "no_baseline") and not _answer(usage)[0]
            and not getattr(slot, COLD_RETURN_ATTR, False))


def _record_presend_fit_refusal(ctx: Any, refused: Dict[str, Any]) -> None:
    """Record a pre-dispatch context-fit refusal on ``ctx`` and emit its checkpoint."""
    ctx.accumulated_usage.update({
        REFUSED_CANDIDATE_KEY: refused, "_last_llm_error_kind": "context_overflow", "reason_code": "context_overflow",
        "_last_llm_error": "No result room in the final candidate; pre-send size recovery.",
        "_last_llm_provider_message": "", "_last_llm_status_code": None, "_last_llm_provider_code": "",
        "_last_llm_provider_fields": {}, "_last_llm_provider_answer": {}, "_last_llm_provider_message_cut": False,
        "_last_llm_size_refusal": None,
    })
    ctx.accumulated_usage["_last_llm_failure"] = {
        "model": ctx.active_model, "failure_code": "context_overflow",
        "error": ctx.accumulated_usage["_last_llm_error"],
    }
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {
        "checkpoint_kind": "context_fit_refused", "round": ctx.round_idx, **refused,
    })


def pre_admission_size_refusal(
    usage: Dict[str, Any], prior_refused: Any, prior_capture: Any, current_capture: Any, *, admitted: bool,
) -> bool:
    """Whether a call ended in a proven pre-admission size refusal with zero sends (such as local exact
    ``bound_reply_allowance`` before dispatch): no candidate passed admission, no new physical capture exists,
    no unresolved transport attempt exists, and a fresh ``REFUSED_CANDIDATE_KEY`` record was stamped."""
    refused = usage.get(REFUSED_CANDIDATE_KEY)
    return (not admitted and current_capture is prior_capture and refused is not None and refused is not prior_refused
            and not isinstance(usage.get(RESTORED_UNKNOWN_ROUND_KEY), dict))


def book_yield_due(ctx: Any) -> bool:
    """Whether the refused view still takes its directly required handbook's yields (``_shorten_book_map``): an unread
    (``start_unread``) integrating Low start carrying that handbook (its optional maps, then ``BOOK_MAPS``); an
    unread Nano start takes only an optional map such as DESIGN, never the Body Map. A helper's or nanny's Low view
    (``context_fit._integrating``) takes none, as the reviewed 23.11 gate kept it."""
    from ouroboros import memory_floor
    from ouroboros.context_fit import _integrating

    mode = str(getattr(ctx, "active_context_mode", "") or "")
    plan = ctx.context_fit_plan
    core = getattr(plan, "core", None)
    if (mode not in ("low", "nano") or core is None or getattr(plan, f"{mode}_projection", None) is None
            or not core.required_book_tokens() or not start_unread(ctx.tools._ctx, ctx.accumulated_usage)):
        return False
    facts = plan.projection(mode).memory_facts or {}
    if mode == "low":
        return _integrating(core, facts.get("role"))
    rows = {row.get("section_id") for row in facts.get("host_sections_addressed", ())}
    return any(part.section_id in memory_floor.OPTIONAL_STEPS and part.section_id not in rows
               for part in core.dynamic_head_sections)


def _shorten_book_map(ctx: Any) -> bool:
    """An unread start's request that cannot go out with its directly required handbook takes the book's next yield
    (``memory_floor.step_book_map``: optional maps, then in an integrating Low start the Body Map at its parts;
    owner 23.11.2026, 1), one per refusal, so the sender prices each candidate before another refusal asks more.
    Memory, mode, schemas and reserves stay as chosen; a view a reply read keeps its forms."""
    from ouroboros import memory_floor

    if not book_yield_due(ctx):  # A helper's Low view never reaches the map step.
        return False
    mode = str(getattr(ctx, "active_context_mode", "") or "")
    if (stepped := memory_floor.step_book_map(ctx.context_fit_plan, mode)) is None:
        return False
    ctx.context_fit_plan = ctx.tools._ctx.context_fit_plan = stepped
    ctx.messages[:] = stepped.reproject_transcript(ctx.messages, mode)
    rewrite_view(ctx.tools._ctx, ctx.task_id, "book_map_shortened")
    ctx.tools._ctx.messages = ctx.messages
    from ouroboros.loop_model_call import _adopt_view_facts, shown_fields

    _adopt_view_facts(ctx.tools._ctx, stepped, mode)
    _loop()._emit_checkpoint_event(ctx.event_queue, ctx.task_id, ctx.drive_logs, {  # one owner-visible fact per yield
        "checkpoint_kind": "context_fit_low_retry", "round": ctx.round_idx, "route_fp": str(stepped.route_fp or ""),
        "book_map": stepped.projection(mode).memory_facts["host_sections_addressed"][-1]["section_id"],
        **shown_fields(mode), "owner_visible": True})
    return True
