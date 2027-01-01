"""Canonical Project dialogue projections and routing annotations.

Project conversion keeps the original owner-row reference on the immutable task binding. The room projects
that row without copying it into ``chat.jsonl``; terminal task projections append to the canonical biography.
``chat_annotations.jsonl`` owns no Project state; only its token-bound ``needs_manual_target`` decision card
carries routing authority.
"""

from __future__ import annotations

import hashlib
import json
import logging
import pathlib
from typing import Any, Callable, Dict, Iterable, List, Optional

from ouroboros.answer_facts import (
    OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS, accepted_answer_stamp, form_reading_adds_facts, has_living_card, is_answered_card,
    press_record, pressed_option_record, retained_card_input, retained_reads_more, submitted_fields_line,
    unavailable_submission, unrecorded_entry_input,
)
from ouroboros.binding_keys import (
    owner_message_ref_is_valid, projectable_ref, source_ref_identity as _source_ref_identity,
)
from ouroboros.outcome_ending import DISPLAY_PHASE, FELL_SHORT, outcome_ending, recorded_phase
from ouroboros.owner_source import same_answer_submission
from ouroboros.chat_annotations import (  # noqa: F401 — receipt readers and writers use this public surface
    AGENT_RECEIPT_ID_PREFIX, ROUTING_DESTINATION_FIELDS, ROUTING_RECEIPT_FIELDS,
    append_chat_annotation, chat_annotation_receipt, latest_chat_annotations, scoped_chat_annotations,
)
from ouroboros.pause_notices import SAFETY_RECORD_UNWRITABLE
from ouroboros.review_records import recorded_author_stop
from ouroboros.room_membership import HistoryBindings, history_reservations, opening_address, room_membership  # noqa: F401 — public compatibility surface
from ouroboros.task_finalization import TERMINAL_ORIGIN_HOST_SALVAGE, provider_incident_line, schedule_report_run
from ouroboros.terminal_outbox import FIRST_SEND_UNCONFIRMED
from ouroboros import dialogue_store
from ouroboros.utils import strip_markdown

log = logging.getLogger(__name__)


# The closed lifecycle vocabulary of a Project question, shared with
# web/modules/question_presentation.js: one leading word answers "is there an
# unanswered question for me?", the rest is context. Both sides are pinned on the
# emitted rows in web/tests/fixtures/question_presentation_parity.json.
QUESTION_STATUS = {
    "waiting": "Waiting for your answer",
    "open": "Unanswered",
    "resumed": "Unanswered · task continued",
    "expired_terminal": "Unanswered · task finished",
    "answered": "You answered",
    "answer_pending": "Answer recorded · delivery pending",
    "answer_saved": "Answer saved · the task reads it when it continues",
    "answer_unknown": "Answer recorded · delivery unknown",
    "closure_pending": "Question closed · update pending",
    "superseded": "Replaced by a newer question",
    "closed": "Question closed",
    "unknown": "Status unavailable",
}
_QUIZ_LIFECYCLE = {"open", "answered", "expired_terminal", "superseded", "closed"}


def question_for_display(block: Any) -> dict | None:
    """Only a missing lifecycle field means a legacy open question. A damaged one proves no state."""
    from ouroboros.owner_quiz import STATE_OPEN

    if not isinstance(block, dict):
        return None
    if "state" not in block:
        return {**block, "state": STATE_OPEN}
    state = block["state"]
    return block if isinstance(state, str) and state in _QUIZ_LIFECYCLE else None


def owner_wait_projection(quiz_id: str, owner_wait: Any, block: Any) -> Dict[str, Any]:
    """A different question may share this wait. Only this card's end outlives the wait."""
    from ouroboros.owner_quiz import wait_for_display, wait_questions

    waiting = owner_wait if isinstance(owner_wait, dict) else {}
    block = block if isinstance(block, dict) else {}
    facts: Dict[str, Any] = {}
    if waiting.get("state") and quiz_id in wait_questions(waiting):
        waiting = wait_for_display(waiting, {quiz_id: block}, quiz_id=quiz_id)
        if waiting.get("state"):
            facts["owner_wait_state"] = str(waiting["state"])
        if waiting.get("quiz_id") == quiz_id and waiting.get("resume_reason"):
            facts["owner_wait_resume_reason"] = str(waiting["resume_reason"])
    elif block.get("wait_ended_at") and waiting.get("quiz_id"):
        facts["owner_wait_state"] = "resumed"
    if block.get("wait_ended_at"):
        facts["wait_ended_at"] = str(block["wait_ended_at"])
    return facts


def question_status(state: str, facts: Dict[str, Any], wait_for_answer: bool) -> str:
    """One status sentence; waiting needs positive wait evidence (a live record, or the
    original required flag before any record exists), never an inference from silence."""
    if state not in _QUIZ_LIFECYCLE:
        return QUESTION_STATUS["unknown"]
    if state != "open":
        return QUESTION_STATUS[state]
    wait_state = str(facts.get("owner_wait_state") or "")
    resumed = wait_state == "resumed" or bool(facts.get("wait_ended_at"))
    waiting = not resumed and (wait_state == "waiting" or (not wait_state and wait_for_answer))
    return QUESTION_STATUS["waiting" if waiting else "resumed" if resumed else "open"]


def project_question_pointer(row: Dict[str, Any], block: Any, project: Any,
                             owner_wait: Any = None) -> Optional[Dict[str, Any]]:
    """Read projection of one Project question into Main; never another ask.

    The row is complete for display: question, option labels and details, stake, the recorded
    answer and the wait facts ride with the pointer, so the browser paints the Project's own form
    from history, the live frame or the census alone; task detail only opens the original."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
    from ouroboros.owner_quiz import CLOSURE_FIELDS, question_delivery_projection, secret_facts

    quiz = row.get("quiz") if isinstance(row.get("quiz"), dict) else row
    task_id, quiz_id = str(row.get("task_id") or ""), str(quiz.get("quiz_id") or "")
    block = block if isinstance(block, dict) else {}
    project = project if isinstance(project, dict) else {}
    if not task_id or not quiz_id or not project.get("id") or not project.get("chat_id"):
        return None
    # The published row alone cannot reopen a question whose current block is gone.
    current = question_for_display(block) if block.get("quiz_id") == quiz_id else None
    state = current["state"] if current else "unknown"
    facts = owner_wait_projection(quiz_id, owner_wait, block or quiz)
    # The block drops its required flag when its bound closes; the durable row keeps it.
    still_required = bool(block.get("wait_for_answer")) if block else bool(quiz.get("wait_for_answer"))
    name = str(project.get("name") or "Project")
    lead = question_status(state, facts, still_required)
    delivery = question_delivery_projection(block)
    if state in {"answered", "closed"} and delivery.get("state") == "owed":
        # An accepted late answer whose dispatch witness ended with its process: no retry knows more.
        reason = delivery.get("reason_code")
        lead = QUESTION_STATUS["closure_pending" if state == "closed" else "answer_unknown"
                               if reason == "late_answer_delivery_unknown" else "answer_saved"
                               if reason == "awaiting_recipient_read" else "answer_pending"]
    options = next((value for value in (quiz.get("options"), block.get("options")) if isinstance(value, list)), [])
    labels = [str(option.get("label") if isinstance(option, dict) else option or "") for option in options]
    # Aligned details from the row's option objects or the block's own list (a legacy ask has none).
    details = ([str(option.get("detail") or "") if isinstance(option, dict) else "" for option in options]
               if any(isinstance(option, dict) for option in options) else block.get("option_details"))
    details = [str(v or "") for v in details] if isinstance(details, list) and 0 < len(labels) == len(details) else None
    question = str(quiz.get("question") or row.get("text") or block.get("question") or "")
    assumption = str(quiz.get("assumption") or block.get("assumption") or "")
    stake = str(quiz.get("stake") or block.get("stake") or "")
    host_facts = str(quiz.get("host_facts") or block.get("host_facts") or "")
    recommended = block.get("recommended_index")
    if not isinstance(recommended, int) or isinstance(recommended, bool):
        recommended = next((i for i, option in enumerate(options)
                            if isinstance(option, dict) and option.get("recommended") is True), None)
    pointer: Dict[str, Any] = {
        "role": "system", "system_type": "project_question_pointer", "task_id": task_id,
        "quiz_id": quiz_id, "quiz_state": state,
        "project_id": str(project["id"]), "project_name": name,
        "project_chat_id": int(project["chat_id"]), "chat_id": WEB_UI_CHAT_ID,
        "ts": str(block.get("asked_at") or row.get("ts") or ""),
        "text": f"{lead} in {name}", "is_progress": False, "markdown": False,
        # Display fields only when known: a narrower producer must never blank a complete row.
        **({"question": question} if question else {}),
        **({"options": labels} if isinstance(quiz.get("options"), list) or isinstance(block.get("options"), list) else {}),
        **({"option_details": details} if details else {}),
        **({"stake": stake} if stake else {}),
        **({"assumption": assumption} if assumption else {}),
        **({"host_facts": host_facts} if host_facts else {}),
        **({"recommended_index": recommended} if recommended is not None else {}),
        **secret_facts(quiz, block),  # a secret request's copy keeps its form
        **facts,
        **({"source_status": "unavailable"} if current is None else {}),
    }
    if still_required:
        pointer["wait_for_answer"] = True
    if isinstance(block.get("answered_index"), int) and not isinstance(block.get("answered_index"), bool):
        pointer["answered_index"] = int(block["answered_index"])
    if str(block.get("comment") or ""):
        pointer["comment"] = str(block["comment"])
    if block.get("attachments"):  # a Telegram Reply's files, as every card states them: no stored id, path or link
        from ouroboros.chat_uploads import answer_files

        pointer["attachments"] = answer_files(block["attachments"])
    for key in (*CLOSURE_FIELDS, "materials"):
        if block.get(key):
            pointer[key] = block[key]
    if delivery:
        pointer["question_delivery"] = delivery
    return pointer


def _text_sha256(value: Any) -> str:
    normalized = " ".join(str(value or "").split())
    # Keep old UTF-8 digests and distinguish surrogate code points from literal backslashes.
    return hashlib.sha256(normalized.encode("utf-8", "surrogatepass")).hexdigest()


def build_owner_message_ref(*, chat_id: int, client_message_id: str, ts: str, text: str) -> Dict[str, Any]:
    """The canonical owner-row identity, built AT INGRESS from host-known facts.

    Identity is captured where the host writes the canonical row and passed by
    value downstream (BIBLE P2/P5); it is never re-derived from content later.
    ``text_sha256`` rides along as an integrity checksum, not a lookup key."""
    return {
        "chat_id": int(chat_id or 0),
        "client_message_id": str(client_message_id or ""),
        "ts": str(ts or ""),
        "text_sha256": _text_sha256(text),
    }


def lens_bindings(bindings: Dict[Any, Any] | HistoryBindings, project_chat_id: Any) -> List[Dict[str, Any]]:
    """Indexed reads already placed each opening by reservation. A raw historical lens still
    admits numeric strings and skips unreadable rows, in binding order."""
    if isinstance(bindings, HistoryBindings):
        return list(bindings.openings.values()) if bindings.chat == project_chat_id else []
    chat = opening_address(project_chat_id)
    return [row for row in bindings.values() if isinstance(row, dict) and chat is not None
            and opening_address(row.get("project_chat_id")) == chat]


def source_refs_for_project(drive_root: Any, project_chat_id: int, *, bindings=None, partial_entries=None) -> List[Dict[str, Any]]:
    """Canonical owner-row references held by bindings for one Project lens (``lens_bindings``): of the map its caller
    holds, else of that lens's rows alone, read now (``store_bindings.select_bindings``; typed errors when it cannot)."""
    if bindings is None:
        from ouroboros.store_bindings import select_bindings

        bindings = select_bindings(drive_root, project_chats=(project_chat_id,)).rows
    origins = physical_origin_refs(drive_root, lens_bindings(bindings, project_chat_id), partial_entries=partial_entries)
    return [dict(ref) for ref in origins if ref]


def physical_origin_refs(root: Any, bindings: List[Dict[str, Any]], *, partial_entries=None) -> List[Optional[Dict[str, Any]]]:
    """Each binding's owner-row address, in order, or None: a physical address by value; an older partial address
    (a room and checksum, with a client id or time when it saved one) only while it resolves to one readable
    original, every such address of the read resolved together (``owner_message_entries``)."""
    refs = [projectable_ref(binding) for binding in bindings]
    partial = [ref for ref in refs if ref is not None and "row_sha256" not in ref]
    found = owner_message_entries(root, partial) if partial else {}
    if partial_entries is not None:  # keep the same witnesses: a rival may arrive before a second lookup
        partial_entries.update(found)
    return [ref if ref is not None and (owner_message_ref_is_valid(ref) if "row_sha256" in ref
                                        else found.get(_source_ref_identity(ref)) is not None) else None
            for ref in refs]


def project_origin_rows(drive_root: Any, project_chat_id: int, *, bindings=None, gaps=None, gap_notices=None,
                        snapshot=None, indexed=False, on_unreadable=None, partial_entries=None) -> List[Dict[str, Any]]:
    """Origin rows a Project lens can synthesize when the canonical row is gone.

    Keep one copy per identity with matching text, attachments and any typed answer.
    Without recorded visibility even an exact address needs a visible original.
    Resolve partial addresses together or use the lens's ``partial_entries`` as they
    stood at admission, misses included. Store failures propagate. Date corrections
    also receive a recorded gap or source error through ``on_unreadable``."""
    from ouroboros.chat_chain import source_row_id
    from ouroboros.host_notice import record_origin_gap
    from ouroboros.room_membership import binding_origin_allowed
    from ouroboros.store import StoreError
    from ouroboros.store_bindings import room_address, room_rows, with_texts

    bound = []
    if indexed:
        snapshot = history_reservations(drive_root).openings(drive_root, project_chat_id)
    placed = isinstance(snapshot, HistoryBindings)
    if placed and (snapshot.chat != project_chat_id or bindings is not None):
        raise StoreError("Conflicting Project history selections")
    selected = (with_texts(drive_root, bindings) if bindings is not None else
                room_rows(drive_root, project_chat_id, snapshot=snapshot, selected=snapshot.tasks if placed else None))
    for row in selected:
        same_chat = placed or room_address(row.get("project_chat_id")) == int(project_chat_id or 0)
        ref, text = projectable_ref(row), row.get("source_text")
        if same_chat and row.get("source_text_unreadable"):  # store_bindings.COPY_UNREADABLE
            record_origin_gap(gaps, gap_notices, "origin_unreadable", task=row.get("task_id"))
            if on_unreadable is not None and ref is not None:
                on_unreadable(dialogue_store.HistoryGap("Retained opening unavailable"))
        if not (same_chat and ref is not None and _source_ref_identity(ref) is not None
                and ref.get("chat_id") is not None
                and isinstance(text, str) and text and ref.get("text_sha256") == _text_sha256(text)):
            continue
        bound.append((row, ref, text))
    if partial_entries is None:
        try:
            partial_entries = owner_message_entries(drive_root, [ref for _, ref, _ in bound if "row_sha256" not in ref])
        except (OSError, StoreError) as exc:
            if on_unreadable is not None:
                on_unreadable(exc)
            partial_entries = {}
    rows: List[Dict[str, Any]] = []
    seen: Dict[Any, Dict[str, Any]] = {}
    for row, ref, text in bound:
        found = None if "row_sha256" in ref else partial_entries.get(_source_ref_identity(ref))
        original = found.row if found is not None else None
        if ref.get("row_sha256") and "source_projectable" not in row:
            try:
                original = resolve_owner_message_source(drive_root, ref)
            except (OSError, StoreError) as exc:
                if on_unreadable is not None:
                    on_unreadable(exc)
        if "source_projectable" not in row and original is None:
            record_origin_gap(gaps, gap_notices, "origin_visibility")
            continue
        if original is not None and not binding_origin_allowed(int(ref["chat_id"]), original):
            continue
        identity = ref.get("row_sha256") or (source_row_id(original) if original else _source_ref_identity(ref))
        typed = opening_input(original, drive_root, retained=row.get("source_input"))
        if identity in seen:
            old = seen[identity].get("source_input", {})
            if ref.get("row_sha256"):
                form = has_living_card(old) or has_living_card(typed)
                if (form_reading_adds_facts(old, typed) if form else (
                        typed.get("source") not in (None, "owner_card_input") and (
                            old.get("source") in (None, "owner_card_input") or "content" not in old and "content" in typed))):
                    seen[identity]["source_input"] = {**(accepted_answer_stamp(old, retained=True) if same_answer_submission(old, typed, bound=True) else {}), **typed}
                elif same_answer_submission(old, typed, bound=True):
                    seen[identity]["source_input"] = {**accepted_answer_stamp(typed, retained=True), **old}
            continue
        media = row.get("source_attachments")
        rows.append(seen.setdefault(identity, {"ref": dict(ref), "text": text, "origin_id": project_origin_identity(ref),
                     **({"attachments": media} if isinstance(media, list) and media else {}),
                     **({"channel": row["source_channel"]} if row.get("source_channel") else {}),
                     "text_placeholder": row.get("source_text_placeholder") is True,
                     **({"source_input": typed} if typed else {})}))
    return rows


def opening_forward(row: Any, retained: Any = None) -> Dict[str, Any]:
    """The forward a bound opening is, as a corpus takes it: from its physical row, else as its start retained it; else {}."""
    from ouroboros.presence_message_facts import forwarded_text

    kept = retained if isinstance(retained, dict) and retained.get("source") == OWNER_FORWARD else {}
    told = forwarded_text(row) or kept.get("content")
    return {"source": OWNER_FORWARD, "content": told} if told and isinstance(told, str) else {}


def opening_input(row: Optional[Dict[str, Any]], root: Any, *, retained: Any = None) -> Dict[str, Any]:
    """A bound opening's card or forward as the host reads it, not its display text; ``retained`` names that same opening."""
    from copy import deepcopy

    if forward := opening_forward(row, retained):
        return forward
    saved = {}
    if isinstance(retained, dict) and retained.get("source") in (OWNER_PRESS, OWNER_CARD_INPUT, "owner_quiz_answer", "owner_mailbox"):
        saved = {key: retained[key] for key in ("source", "source_task_id", "quiz_id", "card_id", "pressed", "content")
                 if isinstance(retained.get(key), str)}
        if isinstance(retained.get("submitted_values"), dict):
            saved["submitted_values"] = deepcopy(retained["submitted_values"])
        if isinstance(retained.get("entered_fields"), list):
            saved["entered_fields"] = list(retained["entered_fields"])
        if "form" in retained and (retained["form"] is None or type(retained["form"]) is bool):
            saved["form"] = retained["form"]
        saved = unrecorded_entry_input({**saved, **accepted_answer_stamp(retained, retained=True)})  # #3769: untyped forms are data of unknown authorship
    item = retained_card_input(row, row.get("_owner_source_root") or root) if row is not None else {}
    if not item:
        return saved
    same = same_answer_submission(item, saved, bound=True)  # retained is bound to this opening, not a card address
    if same and retained_reads_more(item, saved):
        return {**accepted_answer_stamp(item, retained=True), **saved}
    reply = item.get("reply_to") if isinstance(item.get("reply_to"), dict) else {}
    return {"source": item["source"], "source_task_id": str(item.get("source_task_id") or ""), "content": item["content"],
            **(accepted_answer_stamp(saved, retained=True) if same else {}),
            **accepted_answer_stamp(item, retained=True),
            **{key: value for key, value in (("quiz_id", item.get("quiz_id")), ("card_id", reply.get("card_id")),
                                          ("pressed", item.get("pressed") or reply.get("pressed_label"))) if value},
            **{key: reply[key] for key in ("submitted_values", "entered_fields", "form") if key in reply}}


def opening_words(origin: Dict[str, Any], *, legacy_quiz_reply: bool = False) -> Dict[str, Any]:
    """Project opening words or card fact with delivery time, digest and files. Flat quiz copies know their publisher,
    not their author. Use ``legacy_quiz_reply`` only to compare a prior compact reading field for field."""
    ref = origin.get("ref") if isinstance(origin.get("ref"), dict) else {}
    typed = unrecorded_entry_input(origin["source_input"]) if isinstance(origin.get("source_input"), dict) else {}
    source, content = typed.get("source") or "origin_message", typed.get("content")
    if not isinstance(content, str):
        shown = "" if origin.get("text_placeholder") else str(origin.get("text") or "")
        if source == OWNER_PRESS:
            content = typed.get("pressed") or ""
        elif source == OWNER_CARD_INPUT or typed.get("card_id"):  # its retained display stays whole beside it, as data
            source, content = OWNER_CARD_INPUT, unavailable_submission(shown)
        else:
            content = shown
    item = {"source": source, "ts": str(ref.get("ts") or ""), "content": content,
            **({"row_sha256": ref["row_sha256"]} if ref.get("row_sha256") else {}),
            **({"attachments": origin["attachments"]} if origin.get("attachments") else {}),
            **accepted_answer_stamp(typed, retained=True), **{key: typed[key] for key in ("source_task_id", "quiz_id", "card_id") if typed.get(key)},
            **{key: typed[key] for key in ("submitted_values", "entered_fields", "form") if key in typed}}
    asker, card = typed.get("source_task_id"), typed.get("quiz_id") or typed.get("card_id")
    living = bool(typed.get("card_id"))
    if asker and card and (living or source != OWNER_PRESS) and ((pressed := typed.get("pressed")) or typed.get("quiz_id")):
        attributed = living or legacy_quiz_reply
        item["reply_to"] = {"address": f"{'card' if living else 'quiz'} {card} of task {asker}",
                            "author": f"Ouroboros, task {asker}" if attributed else "an unrecorded author",
                            "text": (pressed_option_record(pressed, asker, author_unrecorded=not attributed)
                                     if pressed and source != OWNER_PRESS else ""),
                            **{key: typed[key] for key in ("card_id", "submitted_values", "entered_fields", "form") if key in typed},
                            **({"pressed_label": pressed} if living and pressed else {})}
    return item


def opening_view(origin: Dict[str, Any]) -> Dict[str, Any]:
    """A line reader's view of one retained opening (``opening_words``): ``text`` stands under my human's name, their
    words unchanged, or the host's record of a press without words (``answer_facts.press_record``) or of an input whose
    words are unknown. The card and submitted fields stand beside those words under ``host_lines``."""
    item = opening_words(origin)
    text = (press_record(item["content"], item.get("source_task_id"), card=item) if item["source"] == OWNER_PRESS else
            f"(host record: {item['content']})" if item["source"] == OWNER_CARD_INPUT and item["content"] else item["content"])
    card = item.get("reply_to")
    fields = submitted_fields_line(item)
    lines = [f"[{card['author']}: the card my human answered, not my human's words; {card['address']}]"
             + (f" {card['text']}" if card.get("text") else "")] if card and (card.get("text") or is_answered_card(card)) else []
    return {"source": item["source"], "text": text, "host_lines": lines + ([fields] if fields else [])}


def bound_room_chat(rooms: Callable[..., int], row: Dict[str, Any]) -> int:
    """The Project room a row's task lives in by the one room rule (``rooms`` is
    ``projects_registry.RoomResolver``), 0 when it lives in none: a row that
    carries only its task id resolves through the task's own recorded lineage."""
    return int(rooms(row.get("task_id"), row.get("parent_task_id"), row.get("root_task_id")) or 0)


def _entry_source_identities(entry: Dict[str, Any]) -> set:
    """An owner row's source keys: an inbound row's, or a card's recorded answer's, keyed by the owner's words, not its
    frame (``owner_relay.source_words``)."""
    from ouroboros.owner_relay import source_words

    text = source_words(entry)
    if text is None:
        return set()
    from ouroboros.chat_chain import _row_chat_id
    chat_id = _row_chat_id(entry)
    client_id = str(entry.get("client_message_id") or "")
    ts = str(entry.get("ts") or "")
    text_hash = _text_sha256(text)
    from ouroboros.owner_relay import owner_row_identity
    return {(chat_id, client, stamp, text_hash) for client in (client_id, "") for stamp in (ts, "")
            if client or entry.get("direction") == "in"} | {
                (chat_id, client_id, ts, text_hash, owner_row_identity(entry)["row_sha256"])}


def entry_matches_source_ref(entry: Dict[str, Any], refs: Iterable[Dict[str, Any]]) -> bool:
    """Whether ``entry`` is the original row identified by one binding ref."""
    ref_keys = {key for ref in refs if isinstance(ref, dict) if (key := _source_ref_identity(ref)) is not None}
    return bool(ref_keys and _entry_source_identities(entry) & ref_keys)


def project_origin_identity(ref: dict) -> str:
    """Same binding identity on retained context and its eventual physical row."""
    return _text_sha256(json.dumps(_source_ref_identity(ref), separators=(",", ":")))


def matching_project_origin(entry: dict, refs: list) -> str:
    if not refs:
        return ""
    keys = _entry_source_identities(entry)
    return next((project_origin_identity(ref) for ref in refs if _source_ref_identity(ref) in keys), "")


def legacy_owner_source_chat_keys(chat_id: int) -> tuple[Optional[int], ...]:
    """Indexed chat keys for an owner reference predating client ids (not a display rule)."""
    from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

    return (chat_id, None) if chat_id == WEB_UI_CHAT_ID else (chat_id,)


def resolve_owner_message_source(drive_root: Any, ref: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Resolve the owner source by its stored identity, checking its original text hash."""
    found = owner_message_entry(drive_root, ref)
    return found.row if found is not None else None


def unique_inbound_message(root, rooms, client_id):
    """An older delivery names a client id within its admitted rooms. Over the readable rows only one physical
    identity answers: an unread line hides only itself. Nothing answers before the import is complete."""
    from ouroboros.chat_chain import _row_chat_id, source_row_id
    if not client_id:
        return None
    found = None
    for entry in dialogue_store.iter_probes(root, "chat", [("client_message_id", client_id)]):
        row = entry.row
        if row.get("direction") == "in" and _row_chat_id(row) in rooms:
            if found is not None and source_row_id(found) != source_row_id(row):
                return None
            found = row
    return found if dialogue_store.range_coverage(root, "chat")["imported"] else None


def owner_message_entry(drive_root, ref, *, require_imported=True):
    """First stored occurrence of one identified source, including an identical replay (``owner_message_entries``)."""
    key = _source_ref_identity(ref) if isinstance(ref, dict) else None
    if key is None:
        return None
    if require_imported and len(key) == 4:
        # A partial identity already requires full coverage for uniqueness. Check before
        # walking the room: a checksum alone has no index to retry cheaply.
        dialogue_store.require_imported(drive_root, "chat")
        return owner_message_entries(drive_root, [ref])[key]
    found = owner_message_entries(drive_root, [ref])[key]
    if found is None and require_imported:
        dialogue_store.require_imported(drive_root, "chat")
        # The matching segment may have landed between the first lookup and this proof of coverage.
        found = owner_message_entries(drive_root, [ref])[key]
    return found


def owner_message_entries(drive_root: Any, refs: Iterable[Any]) -> Dict[tuple, Any]:
    """The stored original of each source of one read, keyed by its identity (``_source_ref_identity``), its rows read
    together: client ids in one indexed probe, times by room and stamp, and a pre-identity address naming only a room
    and a text checksum by one walk of that room's rows for every such address of the read (no index holds a checksum).
    Each answers with its first stored occurrence (an identical replay is the same source) or None: no row, two
    distinct rows its saved fields cannot tell apart, or a partial address while the import still runs (a row still
    importing may share it; an unread line hides only itself). It never requires the import (``owner_message_entry``)."""
    from ouroboros.chat_chain import indexed_stamps, source_row_id
    from ouroboros.owner_relay import source_words

    wanted = {key: ref for ref in refs if isinstance(ref, dict) and (key := _source_ref_identity(ref)) is not None}
    answers: Dict[tuple, Any] = dict.fromkeys(wanted)
    if any(len(key) == 4 for key in wanted) and not dialogue_store.range_coverage(drive_root, "chat")["imported"]:
        wanted = {key: ref for key, ref in wanted.items() if len(key) == 5}
    clients, stamps, rooms = set(), set(), {}
    for chat_id, client_id, ts, digest, *physical in wanted:
        if client_id and not physical:
            clients.add(client_id)
        elif ts:
            stamps.update((room, key) for room in legacy_owner_source_chat_keys(chat_id) for key in indexed_stamps(ts))
        else:
            rooms.setdefault(chat_id, set()).add(digest)
    candidates = list(dialogue_store.iter_probes(drive_root, "chat", [("client_message_id", client) for client in sorted(clients)]))
    for room, ts in sorted(stamps, key=str):
        candidates += dialogue_store.rows_by_identity(drive_root, room, ts)
    for chat_id, digests in rooms.items():
        keys = [("chat_id", chat_id)] + ([("chat_id", None)] if chat_id == 1 else [])
        candidates += [entry for entry in dialogue_store.iter_probes(drive_root, "chat", keys)
                       if (words := source_words(entry.row)) is not None and _text_sha256(words) in digests]
    for entry in sorted({entry.seq: entry for entry in candidates}.values(), key=lambda entry: entry.seq):
        for key in wanted.keys() & _entry_source_identities(entry.row):
            if answers[key] is None:
                answers[key] = entry
            elif answers[key] is not False and source_row_id(answers[key].row) != source_row_id(entry.row):
                answers[key] = False  # the saved fields cannot distinguish the two sources
    return {key: entry or None for key, entry in answers.items()}


def routing_target_label(
    drive_root: Any, action: str, target: str, *, task: Any = None,
    project_id: str = "", fallback: str = "Task",
) -> str:
    """Resolve one deterministic event-time label for an existing raw target (``fallback``: an unnamed task's)."""
    target = str(target or "").strip()
    if not target:
        return ""
    try:
        from ouroboros.project_facts import project_display_name
        from ouroboros.projects_registry import get_reserved_project, task_presentation_snapshot

        if action == "project_route":
            project = get_reserved_project(drive_root, target) or {}
            return project_display_name(project.get("name"), target) or "Project"
        return task_presentation_snapshot(
            drive_root, target, task=task, project_id=project_id, fallback=fallback,
        )["target_label"]
    except Exception:
        log.debug("Routing target label resolution failed for %s", target, exc_info=True)
        return fallback


# Q3=A: the HOST owns the owner-facing sentence for a REFUSED routing act: one factual PHRASE per typed reason (≤ 60 chars,
# lower-case start, no codes, no trailing period) after the prefix its act and outcome give (routing_refusal_cause).
# Receipts, System rows, the picker’s 409 toast (verbatim) and tool results (after the code) read this table.
# An unmapped reason stays visible in raw form ("Not started (<reason>)").
ROUTING_REFUSAL_CAUSES: Dict[str, str] = {
    "workspace_unusable": "the working folder can't be used",
    "workspace_provisioning_failed": "no working folder could be created for the project",
    "worker_pool_unavailable": "no worker is available right now",
    "worker_pool_state_unavailable": "the worker pool could not be checked",
    "duplicate_task_id": "this task already exists",
    "admission_reservation_owned": "another request already owns this task id",
    "admission_reservation_lost": "the task lost its place in the queue",
    "admission_reservation_failed": "the task could not be admitted",
    "admission_fence": "the task could not be admitted",
    "admission_rejected": "the task could not be admitted",
    "invalid_admission_reservation": "the task id or its token was missing",
    "task_id_lookup_failed": "the task record could not be read",
    "empty_objective": "the request was empty",
    "project_routing_fence": "the project no longer accepts new work",
    "project_routing_fence_changed": "the project changed while the task was being prepared",
    "project_routing_fence_lookup_failed": "the project state could not be checked",
    "project_binding_failed": "the project could not be set up",
    "project_registration_failed": "the project could not be set up",
    "ensure_project_scope_failed": "the project could not be set up",
    "project_source_error": "the project folder could not be attached",
    "note_claim_unrecorded": "its chosen note could not be linked to the new project",
    "attachment_admission_rejected": "the attachments could not be staged",
    "staging_unavailable": "the attachments could not be staged",
    "queue_snapshot_persist_unavailable": "the task queue could not be saved",
    "queue_snapshot_persist_failed": "the task queue could not be saved",
    "invalid_skill_repair_constraint": "the skill repair request was invalid",
    "skill_repair_payload_missing": "the skill's files are missing",
    "skill_repair_payload_unreadable": "the skill's files could not be read",
    "skill_repair_admission_unwritable": "the skill repair request could not be recorded",
    "repair_promotion_failed": "the skill repair request could not be started",
    "task_acceptance_fence": "the task tree is closing after its author stopped it",
    "restart_intake_closed": "a restart is under way and takes no new work",
    "restart_admission_unconfirmed": "a restart began before the queue could save it",
    "billing_authority_unavailable": "the spending record could not be read",
    "invalid_task_depth": "the task depth was invalid",
    # Billed inside its letter's ceiling and group alone; the owner starts separate work (peer_letters.separate_work_refusal).
    "letter_work_starts_no_separate_root": "a letter's work cannot start separate work",
    "promotion_persistence_failed": "the task record could not be saved",
    "routing_receipt_persist_failed": "the receipt could not be saved",
    "routing_annotation_persist_failed": "the receipt could not be saved",
    "source_continuation_publish_failed": "the source hand-off could not be published",
    "confirmation_timeout": "no confirmation arrived in time",
    "target_unknown": "that task is no longer running",
    "direct_chat_turn": "that reply has already been given",
    "subagent_target": "that task is a subagent of another task",
    "cancel_pending": "that task is being stopped",
    "target_closed": "that task has already finished",
    "presence_author_closed": "that conversation turn is not taking messages now",
    "presence_author_elsewhere": "that conversation turn runs in another process",
    "presence_author_unreadable": "that conversation turn's state could not be read",
    "target_finished": "that task has already finished",
    "acceptance_fence_sealed": "that task has already finished",
    "mailbox_write_failed": "the message could not be saved",
    # An unverifiable mailbox write: the message may be saved or not, never a statement about the task's start.
    "mailbox_write_unconfirmed": "the message may not have reached the task",
    "project_scope_conflict": "the task already belongs to another project",
    "missing_task_or_project": "no task or project was named",
    "project_unavailable": "the project is no longer available",
    "reply_target_unavailable": "the message or card you replied to is unavailable",
    "private_owner_source_invalid": "its owner answer could not be verified",
    "private_owner_source_unavailable": "its owner answer could not be read",
    # Historical routing-card refusal codes, retained for receipt replay.
    "target_unspecified": "no destination was chosen",
    "invalid_project_id": "that project id is not valid",
    "target_not_found": "that project does not exist",
    "turn_ended_unread": "the turn ended before reading this message",  # unanswered_owner_mail: the turn's own ending
    "turn_stopped_before_finishing": "the turn was stopped before finishing",
    "turn_ended_before_finishing": "the turn ended before finishing",
    "turn_finished_without_reply": "the turn finished without replying to this message",
}

# Host refusals and relay answers stand in their source chat regardless of the task's room;
# relay answers are also work speech (WORK_SPEECH_ELSEWHERE_TYPES), never terminal facts.
ORIGIN_ADDRESSED_NOTICE_TYPES = frozenset({"task_not_started", "task_start_unconfirmed", "steer_not_delivered", "relay_reply"})
# Rows whose task is their subject, never their speaker: those, and a Stop's receipt (``terminal_delivery``), whose room
# stays the room rule's. Each is a row of the conversation, never of that task's card nor its evidence (CLIENT_CONTRACT §5).
SUBJECT_ROW_TYPES = ORIGIN_ADDRESSED_NOTICE_TYPES | frozenset({"cancel_receipt"})

# A root's deliberate notice to Main (send_user_message destination="main"); never a task's final answer.
MAIN_NOTICE_TYPE = "main_notice"
# Host rows about an act in Main, pinned there whatever the task's Project binding.
MAIN_PINNED_ROW_TYPES = frozenset({"project_started", "project_handoff", "project_completion_summary"})
# Model-authored work speech written to a fixed address (Main, a relay's source room): one row,
# also a member of its work's room (``room_membership.row_rooms``), so a Project keeps its whole
# conversation. Presence private contact is Main's too and never a place room's (``row_rooms``).
WORK_SPEECH_ELSEWHERE_TYPES = frozenset({MAIN_NOTICE_TYPE, "relay_reply"})
# Rows whose written address is the producer's, never their task's room. The bus write seam
# (``message_bus.send_with_budget``) and the supervisor send handler read this one set;
# membership is ``room_membership.row_rooms``.
ROOM_FIXED_ROW_TYPES = (MAIN_PINNED_ROW_TYPES | ORIGIN_ADDRESSED_NOTICE_TYPES | WORK_SPEECH_ELSEWHERE_TYPES
                        | frozenset({"project_question_pointer"}))

# Statuses of an act that LANDED (or is still in flight): no cause sentence.
_LANDED_ROUTING_STATUSES = frozenset({"scheduled", "delivered", "read", "pending", "dispatch_pending", "accepted"})


def routing_refusal_cause(action: str, status: str, reason: str, options: Any = None) -> str:
    """The owner-facing sentence for one routing receipt; "" when the act landed or when the picker keeps «Choose a target» (a refusal WITH options).

    The prefix states only what the act's outcome proves: an UNCONFIRMED act reads "Not confirmed" whatever it was;
    a turn that took the message and ended without finishing "Not answered"; a refused steer "Not delivered"; a refused
    scope bind "Not moved"; every other refused act "Not started". An unconfirmed act with an unknown reason says that
    its message, or its task, may or may not have got there; any other unknown reason stays raw
    (``Not started (<reason>)`` — DESIGN sanctions raw over invented)."""
    status_text = str(status or "").strip()
    if status_text in _LANDED_ROUTING_STATUSES or (status_text == "needs_manual_target" and isinstance(options, list) and options):
        return ""
    refused = {"steer_task": "Not delivered", "mailbox_delivery": "Not delivered", "ensure_project_scope": "Not moved",
               }.get(str(action or "").strip(), "Not started")
    prefix = {"unconfirmed": "Not confirmed", "unanswered": "Not answered"}.get(status_text, refused)
    reason_text = str(reason or "").strip()
    phrase = ROUTING_REFUSAL_CAUSES.get(reason_text, "")
    if phrase:
        if reason_text == "workspace_provisioning_failed" and prefix == "Not started":
            return f"{prefix}: {phrase}. Open the project's Working folder"
        return f"{prefix}: {phrase}"
    if status_text == "unconfirmed":
        return f"{prefix}: the {'message may not have arrived' if refused == 'Not delivered' else 'task may or may not have started'}"
    return f"{prefix} ({reason_text})" if reason_text else prefix


def routing_option_label(option: Any) -> str:
    """One human label per manual-routing option — the HOST SSOT (the durable
    routing_options history row and the Telegram skill both render through it;
    web mirrors it as chat_activity.routingOptionLabel)."""
    if not isinstance(option, dict):
        return ""
    if str(option.get("label") or "").strip():
        return str(option["label"]).strip()
    if str(option.get("action") or "") == "new_task_in_project":
        return f"New task in {str(option.get('project_name') or 'Project')}"
    if option.get("title") or option.get("project_name"):
        return str(option.get("title") or option.get("project_name"))
    return "Project" if option.get("project_id") and not option.get("task_id") else "Task"


# Failed is a result that was checked and not accepted; Stopped, work that ended before one (``outcome_ending``).
OUTCOME_PHASE_HEADLINE = {"working": "Working", "done": "Done", "warn": "Done with warnings",
                          "error": "Failed", "cancelled": "Stopped"}
# A run that chose to finish without a message (catalog code task.headline.quiet).
QUIET_RUN_HEADLINE = "Done · no message"

# One sentence per typed cause, not status × reason. Host text keeps unknown codes;
# details-bearing views pair a neutral sentence with the exact codes, never a guess.
# Browser twin: task_reason_words.TASK_CAUSE_PHRASES; outcome_phase_parity.json pins both.
TASK_CAUSE_PHRASES = {
    # Reasons of a task-acceptance decision stored before the result review. A clean accepted decision renders no
    # clause (clean_pass, clean_pass_obligations_closed carry no sentence); one with a sentence states its cause.
    "previous_revision_accepted": "The reviewers approved an earlier version of this answer; the current version was not re-reviewed.",
    "admission_close_unconfirmed": "Reviewers approved this answer; the supervisor did not confirm that task admission was closed.",
    "author_stop": "Ouroboros stopped with unfinished work.",
    "review_outcome_received": "Ouroboros received the reviewers' outcome and finished on that.",
    "author_finish": "Ouroboros chose to finish with this answer without the reviewers' sign-off.",  # the decision, never its delivery (``finish_cause``)
    "author_finish_pending": "Ouroboros chose to finish before the reviewers' verdict; it is kept when it arrives.",
    "author_finish_over_fail": "Ouroboros received the reviewers' FAIL of this answer and chose to finish with it unchanged.",
    "author_finish_revised": "The reviewers judged an earlier version of this answer; Ouroboros chose to finish with a revised one they did not review.",
    "author_finish_revised_unjudged": "No verdict formed on the review of an earlier version of this answer; Ouroboros chose to finish with a revised one nobody reviewed.",
    "author_finish_revised_unsent": "The review of an earlier version of this answer was never sent; Ouroboros chose to finish with a revised one nobody reviewed.",
    "review_degraded": "The reviewers did not reach a verdict on this answer.",
    "infra_failure": "The review could not run because of an infrastructure failure, so there is no verdict.",
    "acceptance_preparation_failed": "Ouroboros could not assemble the evidence for this answer's review, so this preparation attempt dispatched no new reviewers; the work itself is kept.",
    "dialogue_terminal": "The reviewers and Ouroboros could not agree, and both positions were kept.",
    "improvement_capsule": "The reviewers asked for one more pass and Ouroboros was given their notes.",
    "fence_reopen_failed": "The requested extra pass could not be started, so the answer stands as it was.",
    "review_cycles_exhausted": "The task used up its review rounds before the answer was signed off.",
    "open_obligations": "The answer was delivered with reviewer requests still open.",
    "improvement_window_closed": "There was no room left for another pass, so the answer stands as it was.",
    "capsule_spent": "The one allowed improvement pass was already used.",
    "reviewer_fail_no_capsule": "A reviewer rejected the answer and suggested nothing to change.",
    # #6073: the rejection itself, named when an ``error`` ending's record also names a technical cause.
    "review_rejected": "The reviewers rejected the result.",
    "no_actionable_changes": "The re-review was not clean and suggested nothing to change.",
    "identical_acceptance_refused": "Nothing had changed since the last review, so the recorded verdict stands.",
    "review_skipped_deadline_reserve": "There was not enough time left to review the answer.",
    "result_review_not_dispatched": "The required review of this answer was not sent.",
    "delivery_binding_superseded": "The answer or its evidence changed, so the earlier review no longer covered it.",
    "owner_followup": "A new message from you arrived, so the review was set aside for it.",
    "evidence_refresh": "The work changed after the review was frozen, so it no longer covered the answer.",
    "revision_unavailable_on_forced_rail": "The task had to stop, so the requested rework never happened.",
    "owner_hurry": "You asked me to hurry, so no further review was started.",
    "unspecified": "The answer was not signed off, and no cause was recorded.",
    # The rail that ended the task before an owed acceptance panel could run.
    "acceptance_bypassed_budget_exhausted": "The task ran out of budget before the answer could be reviewed.",
    "acceptance_bypassed_round_limit": "The task hit its round limit before the answer could be reviewed.",
    "acceptance_bypassed_deadline": "The task ran out of time before the answer could be reviewed.",
    "acceptance_bypassed_provider_unavailable": "The model provider was unavailable, so the answer was never reviewed.",
    "acceptance_bypassed_context_overflow": "The task outgrew its context before the answer could be reviewed.",
    "acceptance_bypassed_children_unabsorbed": "Some sub-tasks had not been folded in, so the answer was never reviewed.",
    # Execution reason codes, carried verbatim from the card's own old table. The plan review's outcome CLASS at
    # delivery (outcome_axes.execution.plan_review, review_projection): one sentence per class;
    # plan_review_advisory serves a legacy row that recorded the open review without a class.
    "plan_review_unanswered": "Only some of the plan reviewers answered; the work went on with their notes.",
    "plan_review_none_answered": "None of the plan reviewers answered; the work went on without their notes.",
    "plan_review_answered_open": "The plan reviewers answered, but the review was never closed; the work went on with their notes.",
    "plan_review_advisory": "The plan review was never closed; the work went on with what the reviewers said.",
    "plan_review_awaiting": "Not every plan reviewer had answered when the task ended.",
    "plan_review_quorum_unreachable": "Too few plan reviewers could answer, so the work was held.",
    "plan_review_objections_open": "Objections to the plan were still open when this answer was delivered; the work went on with them disclosed.",
    "plan_review_unreadable": "The plan record could not be read, so the state of the plan review is unknown.",
    "host_child_status_suffix": "A child task had not settled when the answer was delivered",
    "invalid_delivery_control_after_repair": "Ouroboros's final delivery instruction could not be read even after repair, so the answer stands as delivered.",
    "calls_disabled": "Calls (beta) were switched off",
    "budget_exhausted": "The task ran out of budget before it could finish cleanly",
    "billing_authority_unreadable": "Ouroboros could not read this task's billing authority, so it admitted no further paid call; budget exhaustion was not established",
    "control_authority_unreadable": "Ouroboros could not read a control this task needs before a call, so it admitted none; budget exhaustion was not established",
    SAFETY_RECORD_UNWRITABLE: "This work's Safety record could not keep the objection a reading raised to a call, so the call did not run; budget exhaustion was not established",
    "billing_authority_refused": "This task's billing lineage was missing or not its own, so it admitted no further paid call; budget exhaustion was not established",
    # The other forced-finalization rails (outcomes.BEST_EFFORT_REASON_CODES, ACCEPTANCE_BYPASS_REASON_BY_RAIL keys):
    # the loop's typed reason_code when a limit ended it; each names only its limit, the status word says the rest.
    "round_limit": "The task hit its round limit before it could finish cleanly",
    "finalization_grace": "The task hit a time limit and had to wrap up before it could finish cleanly",
    "deadline_local": "The task reached its deadline before it could finish cleanly",
    "context_overflow": "The task outgrew its context before it could finish cleanly",
    "context_capacity": "The next request did not fit this model's context window; the work saved so far is kept",
    "required_reference_unavailable": "The handbook this task requires could not be read",
    "output_recovery_exhausted": "Incomplete model replies exhausted recovery; saved work remains available",
    "children_unabsorbed": "Some sub-task results were never folded in, so the task had to wrap up",
    # The supervisor's timeout rails (queue_timeouts.TIMEOUT_TERMINAL_REASONS): the reaper's task_done reason_code,
    # spoken on its grace toast, its kill notice and its salvage line through this same table, never as the code.
    "absolute_ceiling": "The task reached its maximum running time",
    "deadline": "The task reached its deadline",
    "idle_timeout": "The task made no progress for too long",
    # The reason codes outcomes.derive_loop_outcome stamps from typed terminal facts.
    "provider_failure": "The model provider failed to answer, so the task could not finish",
    "empty_final_text": "The task ended without a final answer",
    "deep_self_review_unavailable": "The deep self-review could not run",
    "deep_self_review_error": "The deep self-review stopped on an error",
    # A helper the host could not start (agent_dispatch.executor_blocked_outcome): it never ran and spent nothing.
    "subagent_executor_unavailable": "This subagent could not start because its route was unavailable; it spent nothing",
    "subagent_workspace_unprepared": "No start sent: working folder not prepared; nothing was spent",
    "subagent_inputs_unprepared": "No start sent: input files not prepared; nothing was spent",
    "delegate_tools_invisible": "This subagent could not start because the tools that run its session are hidden from it; it spent nothing",
    "delegate_visibility_unverified": "This subagent could not start because its tools could not be checked; it spent nothing",
    # Work the host refused or lost before admitting it (task_admission, workspace_preparation, control_delegation, queue).
    "request_lost_with_server": "This subagent could not start because the server ended before admitting it; it is not retried by itself",
    "preparation_interrupted_by_restart": "This subagent could not start because the server stopped while its working folder was being prepared; it is not retried by itself",
    "preparation_interrupted_by_generation_exit": "This subagent could not start because the preparation of its working folder was interrupted; it is not retried by itself",
    "root_owner_paused": "This subagent could not start because its work is paused; that work takes no new subagents until it is resumed",
    "delegation_rights_may_fan_out": "This subagent could not start because its parent may have only one",
    "project_routing_fence_changed": "This work could not start or go on because its Project changed",
    "consciousness_task_limit": "This task could not start because the limit on tasks Ouroboros runs on its own initiative was reached",
    # #869: the provider-death rail's terminal words; the amount of retained text is
    # said by the notice, this clause only names why the task ended.
    "provider_unavailable": "The task could not get a usable model answer, so it could not finish",
    "resource_refusal_no_resend": "Model access did not become available, so the task could not finish.",
    "subscription_window_exhausted": "Model subscription quota ran out before the task could finish.",
    "accounting_wait_expired": "Accounting access did not recover within this turn’s wait window",
    "delivery_control_degraded": "Ouroboros's final delivery instruction could not be applied, so the answer stands as delivered.",
    "authoring_handover_incomplete": "The saved result records an incomplete model handover.",
    "configured_actor_first_undetermined": "First coding attempt: outcome unknown.",
    "configured_actor_first_failed": "First coding attempt failed.",
    "configured_actor_first_cancelled": "First coding attempt cancelled.",
    "configured_actor_first_interrupted": "First coding attempt interrupted.",
    "configured_actor_first_succeeded": "First coding session finished.",
    "configured_actor_first_succeeded_source_unverified": "First coding session ended; brief coverage unverified.",
    "configured_actor_first_refused": "First coding attempt: start refused.",
    "configured_actor_not_started": "First coding attempt did not start.",
    "delegated_custody_unreconciled": "Some delegated work was never reconciled.",
    # The one non-reason-code key, a task-result FIELD (task_finalization.terminal_result_fields): a standing
    # limitation of the answer rather than the thing that ended the task.
    "terminal_plan_review_open": "The plan review was still open when this answer was delivered",
    "child_results_deferred": "Some sub-task results were deferred instead of being folded into this answer",
    "child_dispositions_unavailable": "Some decisions about sub-task results could not be read.",
    "tool_failure": "A tool this task used failed and nothing recovered it",
    "receipt_absent": "No confirmed check run or result review examined the latest result; other checks may have run.",
    "verification_red_unreconciled": "A check did not pass and no later run recorded as the same check passed; this record does not say whether other checks passed after it.",
    "children_undecided": "Some finished sub-task results carry no recorded decision on how this answer used them.",
    "expected_output_ungrounded": "A retired check recorded no tool calls or structured answer; it does not assess the written result.",
    "residual_tool_errors_without_review": "Tool errors remain in the record.",
    "dangerous_safety_return_overridden": "Ouroboros repeated a call the Safety Supervisor had read as DANGEROUS, and the host let it through.",
    "artifacts_unavailable": "Some result files are missing or could not be preserved.",
    "partial_result": "The result is partial; remaining work is described in task details.",
    "task_exception": "The task stopped on an internal error",
    # Continue's technical endings: worker/reaper/recovery and model-call failures.
    "llm_api_error": "A model call ended in an error, so the task could not finish",
    "provider_rejected_tool_dialect": "The model provider rejected the tool format of this task's requests, so the task could not finish",
    "execution_deadline": "The task's execution time limit ran out",
    "reaper_wedged_worker_alive": "The task timed out and its worker could not be confirmed stopped",
    "workers_unavailable": "The worker pool was unavailable, so the task was not scheduled",
    "worker_pool_unavailable": "No worker was available to run the task",
    "evolution_disabled_in_light_mode": "Evolution is off while Access is Light",
    "worker_crash_signal": "The worker process running the task crashed",
    "worker_crash_retry_exhausted": "The worker process running the task kept crashing until its retries ran out",
    "worker_crash_owner_wait": "The worker process died while the task was waiting; completed actions were not retried",
    "worker_crash_budget_pausing": "The worker process died while a continuation was being saved; no exact continuation was available",
    "orphaned_running_after_worker_restart": "The workers restarted while the task was running, and it recorded no ending",
    "interrupted_retry_lost": "The task was interrupted, and its retry was lost when the workers restarted",
    # A messenger turn whose process ended unseen (task_status.PRESENCE_ATTEMPT_LOST): a restart never replays it.
    "presence_attempt_lost": "The turn was cut off. Whether its last words or actions took effect is unknown, and it will not run again by itself.",
    # Recovery finalized a dead attempt from its already registered answer instead of a retry
    # (working_checkpoint.adopt_registered_answer): the answer stands, the packaging does not.
    "finalization_incomplete": "The answer was authored, but the task's finalization did not complete, so its review evidence, artifacts and cost accounting are incomplete.",
    # The same row once the model's final answer is proven delivered (working_checkpoint.delivered_answer_cause): it reads Done.
    "finalization_incomplete_delivered": "The answer was delivered. The task stopped before its review evidence, artifacts and cost accounting were stored.",
    # The Done card's delivery disposition (terminal_projection._project_row): not reason codes but the
    # row-level warning keys of a delivery the host could not confirm; terminal_delivery_clause adds the copy pointer.
    "terminal_delivery_exhausted": "Sending the final answer was not confirmed after the delivery attempts ran out",
    "terminal_delivery_unknown": "Delivery of this final answer is unconfirmed. The result is in task details.",
    "answer_sent": "Ouroboros sent this exact answer to the task's room.",  # beside an author's finish (FINISH_DELIVERY)
    "answer_delivery_unconfirmed": "Sending this exact answer to the task's room is not confirmed.",
    # Presentation only, not a producer's reason code; the exact code remains in details.
    "reason_undescribed": "The recorded reason has no description yet.",
    # A cut-off work whose record names no cause: Stopped never stands alone unless a person stopped it.
    "cause_unrecorded": "The task was cut off before it could finish, and no cause was recorded.",
}

def _cause_phrase(code: str, undescribed: Optional[List[str]] = None) -> str:
    """Raw host text, or a neutral sentence with exact codes collected for accessible details."""
    if not code or code in TASK_CAUSE_PHRASES or undescribed is None:
        return TASK_CAUSE_PHRASES.get(code, code)
    if code not in undescribed:
        undescribed.append(code)
    return TASK_CAUSE_PHRASES["reason_undescribed"]


TERMINAL_DELIVERY_REGISTRY_UNREADABLE = ("Delivery of the final answer could not be confirmed because the delivery "
                                         "registry could not be read. The result is in task details.")


def terminal_delivery_clause(delivery: dict) -> str:
    """The card's one sentence about a delivery the host could not confirm (exhausted / unknown).

    An exhausted delivery names the saved copy when one exists and says so when it
    does not — never a claimed copy. The browser twin is terminalDeliveryClause.
    """
    state = delivery.get("state")
    if state == "unknown" and delivery.get("registry") == "unreadable":
        return TERMINAL_DELIVERY_REGISTRY_UNREADABLE
    if state == "exhausted" and delivery.get("scope") == "task":
        return "Delivery of a terminal message from this task could not be confirmed. The affected answer is unknown."
    sentence = ("The first attempt to send the final answer could not be confirmed"
                if state == "exhausted" and delivery.get("reason") == FIRST_SEND_UNCONFIRMED
                else TASK_CAUSE_PHRASES.get(f"terminal_delivery_{state}", ""))
    if state != "exhausted":
        return sentence
    path = delivery.get("preserved_path", "")
    return sentence + (f"; a copy of the answer is saved at {path}." if path else
                       "; the saved copy for this answer could not be verified." if path is None else
                       "; no copy of the answer could be saved.")


def outcome_phase(result: Dict[str, Any], event: Dict[str, Any]) -> str:
    """The phase every owner surface paints a record with: its ending (``outcome_ending``), whose stop and cut share
    ``cancelled`` (Stopped)."""
    ending = outcome_ending(result, event)
    return DISPLAY_PHASE.get(ending, ending)


def completion_status_label(result: Dict[str, Any], event: Dict[str, Any]) -> str:
    """The one owner-visible status word for a host-authored task row."""
    return OUTCOME_PHASE_HEADLINE[outcome_phase(result, event)]


def append_canonical_task_summary(drive_root: Any, row: Dict[str, Any], *, retained: bool = False) -> bool:
    """Append one task-summary row (the one chat writer seam). A root's projection row answers False
    on a busy store and its readiness appends it again (content dedup); a ``retained`` row (a child's
    terminal row, host task facts) has no such owner, so a busy store keeps it in the retry buffer."""
    from ouroboros._usage_wait import ACQUISITION_SLICE_SEC
    from ouroboros.store import StoreError, acquisition_budget

    if not str(row.get("summary_id") or "").strip():
        return False
    if retained:
        return dialogue_store.append_quietly(pathlib.Path(drive_root), "chat", dict(row)) is not None
    try:
        with acquisition_budget(ACQUISITION_SLICE_SEC):
            return dialogue_store.append(pathlib.Path(drive_root), "chat", dict(row), idempotent=True) is not None
    except (StoreError, OSError, ValueError):
        return False


def canonical_task_summary_receipt(result: Dict[str, Any]) -> Dict[str, Any]:
    """The receipt proving this task's own terminal row reached the canonical chat.

    ``terminal_projection`` stamps it after the chat append (deduped by the
    readiness token on retry), so another composer can tell that a task already
    spoke for itself without scanning chat text (BIBLE P5). Empty when no row was
    appended for that task.
    """
    tid = str(result.get("task_id") or result.get("id") or "").strip()
    receipt = result.get("canonical_terminal_projection")
    if not tid or not isinstance(receipt, dict):
        return {}
    if str(receipt.get("summary_id") or "") != f"task-terminal:{tid}":
        return {}
    return dict(receipt)


def canonical_task_summary_reached_chat(result: Dict[str, Any], chat_id: Any) -> bool:
    """Did this task's own terminal row already reach THAT chat?

    A settled task whose row landed inline gets a receipt, so "a receipt exists" answers
    nothing: it is true of every completed, failed and cancelled child alike. A child's row
    the retry buffer lands later carries no receipt, so a composer may name that child once
    more. The question a second writer actually has is whether the reader it is about to
    address has already been told, and only the row's own chat answers that. A receipt
    written before the chat was recorded says nothing either, so it never
    silences anybody.
    """
    row_chat = canonical_task_summary_receipt(result).get("chat_id")
    if row_chat is None or chat_id is None:
        return False
    return str(row_chat) == str(chat_id)


def _narrative_result_ref_is_valid(value: Any, task_id: str) -> bool:
    if not isinstance(value, dict):
        return False
    return (
        str(value.get("kind") or "") == "task_result"
        and str(value.get("task_id") or "") == str(task_id or "")
        and str(value.get("reader") or "") == "get_task_result"
    )


def continuation_narrative_is_valid(value: Any, task_id: str) -> bool:
    """Validate the small, authored summary persisted beside a task result."""
    if not isinstance(value, dict) or not str(value.get("text") or "").strip():
        return False
    tid = str(task_id or "").strip()
    if not tid or str(value.get("task_id") or "") != tid:
        return False
    if str(value.get("summary_kind") or "") != "authored_root_summary":
        return False
    if str(value.get("summary_id") or "") != f"task-narrative:{tid}":
        return False
    result_ref = value.get("result_ref")
    coverage = value.get("source_coverage")
    return bool(
        _narrative_result_ref_is_valid(result_ref, tid)
        and isinstance(coverage, dict)
        and _narrative_result_ref_is_valid(coverage.get("task_result"), tid)
        and coverage.get("task_result") == result_ref
    )


def resolve_legacy_continuation_narrative(
    drive_root: Any, task_id: str, result_ref: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Find the newest authored row by exact task identity in the dialogue store."""
    from ouroboros import dialogue_store as ds

    tid = str(task_id or "").strip()
    expected_ref = dict(result_ref) if isinstance(result_ref, dict) else {}
    if not tid or not _narrative_result_ref_is_valid(expected_ref, tid):
        return None
    for entry in ds.iter_probes(drive_root, "chat", [("task_id", tid)], newest_first=True):
        row = entry.row
        # Same authored row `continuation_narrative_is_valid` owns, plus the exact expected ref.
        if (str(row.get("type") or "") != "task_summary" or row.get("result_ref") != expected_ref
                or not continuation_narrative_is_valid(row, tid)):
            continue
        return {
            "text": str(row.get("text") or ""),
            "task_id": tid,
            "summary_id": f"task-narrative:{tid}",
            "summary_kind": "authored_root_summary",
            "result_ref": dict(expected_ref),
            "source_coverage": dict(row["source_coverage"]),
            "source": {
                "kind": "dialogue_row",
                "path": str(ds.path(drive_root)),
                "history_id": entry.history_id,
                "summary_id": str(row.get("summary_id") or ""),
            },
            "written_at": str(row.get("ts") or ""),
        }
    ds.require_imported(drive_root, "chat")
    return None


def historical_terminal_projection(entry: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Small immutable lifecycle observation, never revived review/cost truth; its word is read by today's rule."""
    from ouroboros.task_status import SETTLED_STATUSES

    if (entry.get("type") != "task_summary"
            or entry.get("summary_kind") not in {"terminal_result_projection", "terminal_root_projection"}
            or entry.get("outcome_authority") != "canonical_task_result_after_finalization"
            or entry.get("outcome_final") is not True
            or not entry.get("task_id") or entry.get("status") not in SETTLED_STATUSES
            or entry.get("outcome_phase") not in {"done", "warn", "error", "cancelled"}):
        return None
    projection = {"status": entry["status"], "phase": recorded_phase(entry),
                  "ts": str(entry.get("ts") or ""), "provenance": entry["outcome_authority"]}
    if isinstance(entry.get("model_execution"), dict):
        projection["model_execution"] = dict(entry["model_execution"])
    return projection


def append_terminal_task_projection(
    drive_root: Any, task_id: str, task: Dict[str, Any], result: Dict[str, Any],
    task_done_event: Dict[str, Any],
) -> bool:
    """Fail-soft terminal projection; lifecycle cleanup must always continue."""
    try:
        from ouroboros.terminal_projection import append_terminal_projection

        return append_terminal_projection(drive_root, task_id, task, task_done_event, result=result)
    except Exception:
        log.warning("Failed to append canonical terminal projection for %s", task_id, exc_info=True)
        return False


SALVAGE_EXCERPT_LABEL = "Preserved intermediate output (not a final answer)"


def _stop_receipt_reached_chat(result: Dict[str, Any], chat_id: Any) -> bool:
    """Did the stop receipt publish these bytes into the chat THIS row targets?

    Only the successful sender records the destination: a task's admission chat
    or an enqueued receipt cannot prove delivery after lineage rebinding. Main
    keeps its excerpt unless it received that receipt itself. A legacy receipt
    without delivery evidence keeps the bytes too.
    """
    receipt = result.get("cancel_receipt")
    if not isinstance(receipt, dict) or not receipt or chat_id is None:
        return False
    lineage = receipt.get("delivered_chat_id")
    return lineage is not None and str(lineage) == str(chat_id)


def _completion_excerpt(result: Dict[str, Any], *, chat_id: Any = None,
                        salvage_only: bool = False) -> str:
    """One plain-text excerpt for BOTH lifecycle writers (event + task_summary).

    Markdown markers are stripped BEFORE whitespace flattening: the stripper's
    line-anchored heading/list patterns need the original newlines, and a
    flatten-first order would glue a ``##`` mid-line where no pattern (and no
    renderer) can treat it as markup again.

    Host-salvaged bytes are LABELLED, not hidden. They are real applied work, so
    a row that dropped them left a bare headline and a reason code over a task
    that had in fact produced something. The label says what the bytes are while
    the caller's own pointer keeps owning the untruncated copy. ``chat_id`` is
    the row's destination: only there can the stop receipt already have
    published the same text, and only there does the label stand alone.

    Durable rows ask for ``salvage_only`` because the normal answer is already
    in the room, but salvaged bytes are not. A legacy schedule's report stays
    in its own result regardless of origin; neither a room nor a mirror quotes it.
    """
    salvaged = str(result.get("terminal_origin") or "") == TERMINAL_ORIGIN_HOST_SALVAGE
    if schedule_report_run(result) or (salvage_only and not salvaged):
        return ""
    body = ""
    for key in ("summary", "result", "error"):
        body = " ".join(strip_markdown(str(result.get(key) or "")).split())
        if body:
            break
    if not body:
        return ""
    excerpt = body if len(body) <= 240 else body[:239].rstrip() + "…"
    if not salvaged:
        return excerpt
    if _stop_receipt_reached_chat(result, chat_id):
        return f"{SALVAGE_EXCERPT_LABEL}."
    return f"{SALVAGE_EXCERPT_LABEL}: {excerpt}"


# Open-review classes stating a standing limitation (never the merely awaited); all but unreadable say the work went on.
PLAN_REVIEW_WENT_ON = frozenset({"plan_review_unanswered", "plan_review_none_answered", "plan_review_answered_open",
                                 "plan_review_objections_open"})
PLAN_REVIEW_OPEN_CLASSES = PLAN_REVIEW_WENT_ON | {"plan_review_unreadable"}


def _plan_review_key(result: Dict[str, Any], event: Dict[str, Any], fallback: str, stopped: bool = False) -> str:
    """``plan_review_<class>`` when ``execution.plan_review`` names a class with a sentence, else the caller's
    fallback; after the author's stop a class saying the work went on yields to ``terminal_plan_review_open``.
    The twin of ``planReviewKey``."""
    for source in (result, event):
        axes = source.get("outcome_axes") if isinstance(source.get("outcome_axes"), dict) else {}
        execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
        key = f"plan_review_{str(execution.get('plan_review') or '')}"
        if key in TASK_CAUSE_PHRASES:
            return "terminal_plan_review_open" if stopped and key in PLAN_REVIEW_WENT_ON else key
    return fallback


def _terminal_limitations(result: Dict[str, Any], event: Dict[str, Any], reason: str,
                          *, held: bool = False, stopped: bool = False) -> List[str]:
    """Standing limitations of the delivered answer, from facts already stored: deferred children, and a plan review
    still open at delivery, stated when the record carries the ``terminal_plan_review_open`` flag OR names an open
    class on ``execution.plan_review`` (it rides the live event and the replayed row where the result-only flag does
    not). The class words it; without one ``plan_review_advisory`` speaks when that is the recorded reason (so the
    join states it once). A HELD task states the hold as its primary cause, never a limitation of work that went on,
    and after the author's STOP no plan clause says the work went on. The twin of ``terminalLimitations``."""
    deferred, flagged = False, False
    for source in (result, event):
        axes = source.get("outcome_axes") if isinstance(source.get("outcome_axes"), dict) else {}
        objective = axes.get("objective") if isinstance(axes.get("objective"), dict) else {}
        execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else {}
        deferred = deferred or str(objective.get("deferred_count") or "0").strip() not in {"0", ""}
        flagged = flagged or source.get("terminal_plan_review_open") is True or (
            f"plan_review_{execution.get('plan_review') or ''}" in PLAN_REVIEW_OPEN_CLASSES)
    flagged = flagged and not held
    plan_key = reason if reason == "plan_review_advisory" and not stopped else "terminal_plan_review_open"
    return [TASK_CAUSE_PHRASES["child_results_deferred"] if deferred else "",
            TASK_CAUSE_PHRASES[_plan_review_key(result, event, plan_key, stopped)] if flagged else ""]


def _join_cause_clauses(clauses: List[str]) -> str:
    """One line, one clause per distinct fact, separated by a middle dot.

    A clause that is not last drops its own full stop so the line reads as one
    statement rather than a row of stubs. The browser twin is joinCauseClauses.
    """
    kept = list(dict.fromkeys(clause for clause in clauses if clause))
    return " · ".join(c[:-1] if index < len(kept) - 1 and c.endswith(".") else c
                      for index, c in enumerate(kept))


def _code_text(value: Any) -> str:
    """A reason code is a string; a malformed one (an array...) is no code, never its printed form (twin: log_events.js)."""
    return value if isinstance(value, str) else ""


def _completion_verdict(result: Dict[str, Any], event: Dict[str, Any], *, include_review_details: bool = True,
                        leftover_files: bool = True, undescribed: Optional[List[str]] = None) -> str:
    """Every simultaneous cause this record holds, as ONE terminated host clause.

    Functional causes precede independent review caveats; neither replaces the other. A line read away from the
    work's card leaves pure provenance and a known count of ``leftover_files`` to that card, never rewriting axes.
    Unknown review obligations remain visible. ``undescribed`` is a details-bearing surface's list
    (``_cause_phrase``); authored prose is never touched. Python twin of ``taskReasonDetail`` and
    ``taskReasonCodes``.
    """
    from ouroboros.outcomes import (
        ACCEPTANCE_ACCEPTED, ACCEPTANCE_BYPASS_REASON_BY_RAIL, REASON_FINAL_MESSAGE, REASON_OWNER_REQUESTED_FINALIZATION, DETAIL_ONLY_WARNINGS,
        WARN_DELEGATED_CUSTODY_UNRECONCILED, WARN_RESIDUAL_TOOL_ERRORS_WITHOUT_REVIEW, WARN_VERIFICATION_RED,
        current_custody_debt, plan_review_awaiting,
    )
    from ouroboros.tool_error_words import (
        configured_actor_cause_key, first_attempt_clause_key, red_check_phrase, residual_tool_errors_phrase)

    first_attempt = ""  # the first coding attempt's proven fact, stated beside a different primary reason
    review: Dict[str, Any] = {}  # the decision and what its author's finish went over (``finish_cause``)
    review_axis_failed = False  # the review axis's own verdict: the reviewers rejected the result (#6073)
    veto: Dict[str, Any] = {}
    objective: Dict[str, Any] = {}
    completion: Dict[str, Any] = {}
    execution: Dict[str, Any] = {}
    artifacts: Dict[str, Any] = {}
    unstamped_execution_reason = ""
    for source in (event, result):
        axes = source.get("outcome_axes") if isinstance(source.get("outcome_axes"), dict) else {}
        execution = axes.get("execution") if isinstance(axes.get("execution"), dict) else execution
        typed = _code_text(execution.get("reason_code"))
        if typed and typed != WARN_DELEGATED_CUSTODY_UNRECONCILED:
            unstamped_execution_reason = typed
        artifacts = axes.get("artifacts") if isinstance(axes.get("artifacts"), dict) else artifacts
        value = source.get("task_completion", execution.get("task_completion"))
        if isinstance(value, dict):
            completion = value
        objective = axes.get("objective") if isinstance(axes.get("objective"), dict) else objective
        if isinstance(objective.get("receipt_veto"), dict):
            veto = objective["receipt_veto"]
        if isinstance(canonical := axes.get("review"), dict):
            review = canonical
            review_axis_failed = review_axis_failed or str(canonical.get("status") or "").lower() == "fail"
        elif isinstance(old := source.get("review_status"), dict) and isinstance(old.get("acceptance_decision"), dict):
            review = {"acceptance_decision": old["acceptance_decision"]}
            review_axis_failed = review_axis_failed or str(old.get("status") or "").lower() == "fail"
    decision = raw_decision if isinstance(raw_decision := review.get("acceptance_decision"), dict) else {}
    status = str(decision.get("status") or "").strip()
    cause = str(decision.get("reason") or "")
    raw_reason = _code_text(result.get("reason_code") or event.get("reason_code"))
    record = {**event, **result}
    origin = result.get("cancel_origin") or event.get("cancel_origin")
    ending = outcome_ending(result, event)
    from supervisor.owner_stop import owner_stop_ending
    stopped = owner_stop_ending({"reason_code": raw_reason, "cancel_origin": origin,
                                 "outcome_axes": {"execution": execution}})[1] == "stop"
    # An old custody stamp can hide the cause; current debt is a separate fact (#1583).
    reason = unstamped_execution_reason if raw_reason == WARN_DELEGATED_CUSTODY_UNRECONCILED else raw_reason
    custody = WARN_DELEGATED_CUSTODY_UNRECONCILED if current_custody_debt(result, event) else ""
    earlier = execution.get("earlier_stop") if ending == "stop" else None
    if ((reason in {REASON_FINAL_MESSAGE, ""} and typed != WARN_DELEGATED_CUSTODY_UNRECONCILED)
            or (typed == "cancelled" and reason == earlier)
            # A pre-start control's code says which control it was; its typed cause, why (``task_finalization.typed_cause``).
            or (reason in {"cancelled", "finalize_requested"} and review.get("trigger") == "before_task_start")):
        reason = typed or reason
    author_stop = completion.get("action") == "stop" and execution.get("status") != "cancelled" and not origin
    review_cause = (cause if status and (status != ACCEPTANCE_ACCEPTED or cause in TASK_CAUSE_PHRASES)
                    and (ending in {"done", "warn"} or recorded_author_stop(decision)
                         or ((ending in FELL_SHORT or (ending == "stop" and author_stop))
                             and status != ACCEPTANCE_ACCEPTED and not custody
                             # #6073: an ``error`` ending BY ITS REVIEW is a result checked and not
                             # accepted; its rejection speaks even when the record also names a technical cause.
                             and ((ending == "error" and review_axis_failed)
                                  or reason in {REASON_FINAL_MESSAGE, ""}))) else "")
    # Author-accepted completion is not reviewer approval: its sentence explains its warning in every view (owner,
    # 8 Nov 2026); only an earlier version's approval stays a details-view fact.
    if not include_review_details and review_cause == "previous_revision_accepted":
        review_cause = ""
    held = ending == "error" and str(objective.get("source") or "").startswith("plan_review_")
    asked = raw_reason == REASON_OWNER_REQUESTED_FINALIZATION  # its answer carries its own marker; a stop names its origin
    review_cause = "" if asked and not stopped else review_cause
    if reason == "foreign_install_root" and (result.get("reason_detail") or event.get("reason_detail")):
        clause = str(result.get("reason_detail") or event["reason_detail"])
    elif (ending == "stop" or stopped) and isinstance(origin, dict) and origin:
        # The recorded cause and the relation the record PROVES (#1061).
        from supervisor.cancel_publication import cancel_cause_clauses

        clause = _join_cause_clauses(cancel_cause_clauses(origin, result, event))
    elif asked:
        clause = ""
    elif held:
        # A task HELD by a blocking plan review states the objective's own reason.
        clause = _cause_phrase(str(objective.get("reason") or ""), undescribed)
    elif (reason in {REASON_FINAL_MESSAGE, ""} or (ending == "stop" and reason == "cancelled")
          or (author_stop and reason == "plan_review_advisory")):
        # A stop is the primary cause; the plan clause its exit stamped stands among the limitations below.
        clause = (TASK_CAUSE_PHRASES["author_stop"] if author_stop
                  else TASK_CAUSE_PHRASES["plan_review_awaiting"] if plan_review_awaiting(event, result) and ending == "done" else "")
        first_attempt = "" if not isinstance((first_terminal := execution.get("actor_first_terminal")), dict) or first_terminal.get("reason") != "initial_execution_display_only" else _cause_phrase(first_attempt_clause_key(reason, execution), undescribed)
    else:
        # A healed debt is never restored here: naming the code again would
        # state a debt the same record shows as empty. The recorded open-review
        # reason speaks through the wave's class when the record names one.
        detail = veto.get("detail") if veto.get("reason") == reason else ""
        from ouroboros.task_finalization import resource_refusal_cause
        from ouroboros.working_checkpoint import delivered_answer_cause
        key = configured_actor_cause_key(_plan_review_key(result, event, reason) if reason == "plan_review_advisory"
                                         else delivered_answer_cause(record, reason) or resource_refusal_cause(record, reason), execution)
        if key == "resource_refusal_no_resend" and record.get("card_quota_refusal") is True:
            key = "subscription_window_exhausted"
        incident = provider_incident_line(result) if ending in FELL_SHORT and reason in {"provider_unavailable", "context_capacity"} else ""
        clause = (" ".join(strip_markdown(str(detail)).split()) if detail
                  else incident or _cause_phrase(key, undescribed))
        first_attempt = _cause_phrase(first_attempt_clause_key(reason, execution), undescribed)
    # The bypass sentence already names its rail; do not repeat the same cause.
    if review_cause and (reason == review_cause or ACCEPTANCE_BYPASS_REASON_BY_RAIL.get(reason) == review_cause):
        clause = ""
    from ouroboros.project_completion_facts import FINISH_DELIVERY, finish_cause
    finish_clause = _cause_phrase(finish_cause(review_cause, review.get("author_finish_over")), undescribed)
    # #6073: since #6071 an ``error`` ending says only that this result was checked and not accepted. When the
    # record also names a technical cause beside that rejection, the rejection is named FIRST and the technical
    # cause after it: the review's own cause when its decision names one, the table's rejection phrase otherwise.
    rejected_by_review = ending == "error" and review_axis_failed and not asked
    rejection = ((finish_clause or TASK_CAUSE_PHRASES["review_rejected"])
                 if rejected_by_review and reason not in {REASON_FINAL_MESSAGE, ""} else "")
    warnings = list(objective.get("warnings") or []) if isinstance(objective.get("warnings"), list) else []
    warnings.append(objective.get("warning") or "")
    excluded = {"", "delegated_custody_unreconciled", "terminal_delivery_unknown", "terminal_delivery_exhausted",
                *FINISH_DELIVERY, *(DETAIL_ONLY_WARNINGS if not include_review_details else ())}
    context = [f"Earlier recorded stop: {_cause_phrase(earlier, undescribed)}"] if isinstance(earlier, str) and earlier else []
    if ending == "stop" and execution.get("cancel_policy_reason") == "evolution_disabled_in_light_mode":
        context.insert(0, TASK_CAUSE_PHRASES["evolution_disabled_in_light_mode"])
    # The failure the record holds, in owner words; a record without the fact keeps its code's sentence.
    named = {WARN_RESIDUAL_TOOL_ERRORS_WITHOUT_REVIEW: residual_tool_errors_phrase(execution), WARN_VERIFICATION_RED: red_check_phrase(objective)}
    warning_clauses = [named.get(str(w)) or TASK_CAUSE_PHRASES.get(str(w), str(w)) for w in warnings if str(w) not in excluded]
    bundle = record.get("artifact_bundle") if isinstance(record.get("artifact_bundle"), dict) else {}
    artifact_status = bundle.get("status") or record.get("artifact_status") or artifacts.get("status")
    if artifact_status in {"failed", "missing"}:
        warning_clauses.append(TASK_CAUSE_PHRASES["artifacts_unavailable"])
    if decision.get("open_obligations"):
        warning_clauses.append(TASK_CAUSE_PHRASES["open_obligations"])
    if (objective.get("status") == "best_effort" and not clause and not objective.get("deferred_count")
            and raw_reason != REASON_OWNER_REQUESTED_FINALIZATION and review_cause in {"", "previous_revision_accepted"}):
        warning_clauses.append(TASK_CAUSE_PHRASES["partial_result"])
    remainder = (execution.get("mutation_attribution") or {}).get("uncommitted_remainder") or {}
    count = remainder.get("count")
    remainder_clause = ("Uncommitted files in the saved candidate could not be checked" if remainder.get("state") == "unknown"
                        else f"{count} uncommitted file{'s' if count != 1 else ''} remain{'s' if count == 1 else ''} in the saved candidate"
                        if leftover_files and remainder.get("state") == "known" and type(count) is int and count > 0 else "")
    line = _join_cause_clauses([rejection, clause, first_attempt, *context, *warning_clauses,
                                finish_clause,
                                *(TASK_CAUSE_PHRASES[code] for code in FINISH_DELIVERY if code in warnings),
                                _author_stop_rationale(decision, completion), remainder_clause,
                                str((execution.get("evolution_cleanup") or {}).get("line") or ""),
                                *_incident_cause_clauses(decision, reason),
                                *_terminal_limitations(result, event, reason, held=held, stopped=author_stop),
                                TASK_CAUSE_PHRASES.get(custody, custody) if custody else ""])
    line = line or (TASK_CAUSE_PHRASES["cause_unrecorded"] if ending == "cut" else "")
    return line if not line or line.endswith((".", "!", "?", "…", ")")) else line + "."


def _incident_cause_clauses(decision: Dict[str, Any], reason: str) -> List[str]:
    """An old record's unresolved local evidence-assembly failure states both facts: it and the rail."""
    from ouroboros.outcomes import REASON_FINAL_MESSAGE

    incident = decision.get("acceptance_incident")
    if not isinstance(incident, dict) or not incident or str(incident.get("status") or "") == "resolved":
        return []
    rail = TASK_CAUSE_PHRASES.get(reason, "") if reason not in {"", REASON_FINAL_MESSAGE} else ""
    return [TASK_CAUSE_PHRASES["acceptance_preparation_failed"], rail]


def _author_stop_rationale(decision: Dict[str, Any], completion: Optional[Dict[str, Any]] = None) -> str:
    """The agent's own reason for an explicit stop, or for accepting a result its reviewers did not approve, beside
    the typed sentence (TZ-2 C4). Only the AUTHOR's recorded rationale reaches the row: the reviewer rationale stays
    in the card. The twin of ``authorStopRationale``."""
    author = completion if (completion or {}).get("action") == "stop" else (decision.get("author_disposition") if (
        recorded_author_stop(decision) or decision.get("reason") in {"author_finish", "author_finish_pending"}) else None)
    return " ".join(strip_markdown(str(author.get("rationale") or "")).split()) if isinstance(author, dict) else ""


def _run_lives_in_its_project(
    drive_root: Any, task_id: str, project_id: str, task: Dict[str, Any], result: Dict[str, Any],
) -> Optional[bool]:
    """Only explicit room addressing or a durable binding proves membership.

    A binding re-homes earlier rows too. Registration alone proves nothing: a
    hidden admission can predate its room, leaving that room empty of this run.
    """
    try:
        from ouroboros.projects_registry import get_reserved_project, project_binding_for_task

        placed = (result.get("root_phase_checkpoint") or {}).get("project_result")
        if isinstance(placed, dict) and placed.get("bound_chat"):
            return placed["project_id"] == project_id  # the strict presentation read proved a live room
        project_chat = (get_reserved_project(drive_root, project_id, strict=True) or {}).get("chat_id")
        if isinstance(placed, dict):
            return type(placed["chat_id"]) is int and placed["chat_id"] == project_chat
        chat_id = result.get("chat_id")
        if chat_id is None:
            chat_id = task.get("chat_id")
        if chat_id is not None and project_chat is not None and int(chat_id) == int(project_chat):
            return True
        binding = project_binding_for_task(drive_root, task_id, strict=True) or {}
        return str(binding.get("project_id") or "") == str(project_id)
    except Exception:
        log.debug("project-room membership check failed for %s", task_id, exc_info=True)
        return None


# Typed answers of the Main-mirror seam (#1154): INELIGIBLE is a POSITIVE finding
# (this run owes Main nothing); UNKNOWN leaves the obligation owed for a retry.
MAIN_MIRROR_OWED, MAIN_MIRROR_INELIGIBLE, MAIN_MIRROR_UNKNOWN = "owed", "ineligible", "unknown"


def _enqueue_main_completion(drive_root: Any, tid: str, event: Dict[str, Any], *, event_queue: Any = None, receipts=None) -> tuple:
    from ouroboros.terminal_projection import retain_main_delivery, claim_main_delivery
    from supervisor.event_observation import delivery_outstanding
    from supervisor.terminal_delivery import enqueue_terminal_delivery, register_pending_delivery

    event = retain_main_delivery(drive_root, tid, event, receipts=receipts)
    if event.get("terminal_projection_token"):
        if event_queue is None:
            from supervisor.workers import get_event_q
            try:
                event_queue = get_event_q(create=False)
            except Exception:
                event_queue = None  # unattached daemon: cached debt still reaches boot/tick replay
        outstanding = delivery_outstanding(event_queue, event.get("delivery_id"))
        if outstanding is not False:  # queued, handler-inflight or unobservable: no copy or retry-clock spend
            if outstanding is None:
                register_pending_delivery(pathlib.Path(drive_root), event)  # boot/tick can discover unattached debt
            return (MAIN_MIRROR_OWED if outstanding else MAIN_MIRROR_UNKNOWN), False
    if not claim_main_delivery(drive_root, event):
        return MAIN_MIRROR_OWED, False
    if not register_pending_delivery(pathlib.Path(drive_root), event):
        return MAIN_MIRROR_UNKNOWN, False
    try:
        queued = bool(enqueue_terminal_delivery(drive_root, event, event_queue=event_queue))
    except Exception:
        log.warning("Main mirror remains owed after queue failure for %s", tid, exc_info=True)
        queued = False
    return MAIN_MIRROR_OWED, queued


def project_completion_delivery_outcome(
    drive_root: Any, evt: Dict[str, Any], task_id: str, task: Dict[str, Any],
    result: Dict[str, Any], task_done_event: Dict[str, Any],
    *, event_queue: Any = None, source_delivery: Optional[dict] = None, receipts: Optional[dict] = None,
) -> tuple:
    """An addressed event keeps its token, payload and clock until a receipt or unconfirmed first send.
    A direct turn needs a Main origin in the binding. Registration alone proves no room membership.
    Return (durability, queued). A queue refusal leaves registered debt for replay. An unreadable
    scope cannot establish ineligibility. External delivery remains at-least-once.
    """
    tid = str(task_id or "").strip()
    task = task if isinstance(task, dict) else {}
    result = result if isinstance(result, dict) else {}
    if not tid:
        return MAIN_MIRROR_INELIGIBLE, False
    try:
        from ouroboros import projects_registry as projects

        # Once publication was addressed, later Project deletion/rebinding cannot
        # invalidate the already accepted Main debt or change its exact content.
        ready = result.get("canonical_terminal_projection_ready")
        retained = ready.get("main_delivery") if isinstance(ready, dict) else None
        if isinstance(retained, dict) and isinstance(retained.get("event"), dict):
            return _enqueue_main_completion(drive_root, tid, retained["event"], event_queue=event_queue, receipts=receipts)

        placed = (result.get("root_phase_checkpoint") or {}).get("project_result", {})
        if placed is None:
            return MAIN_MIRROR_UNKNOWN, False
        direct = any(bool(row.get("_is_direct_chat")) for row in (evt, task, result, task_done_event)
                     if isinstance(row, dict))
        if placed:
            if placed["project_id"] != result.get("project_id"):
                return MAIN_MIRROR_UNKNOWN, False
            if not placed["project_id"] or ((placed["direct"] or direct) and not placed["from_main"]):
                return MAIN_MIRROR_INELIGIBLE, False
        elif direct:
            source = (projects.project_binding_for_task(drive_root, tid, strict=True) or {}).get("source_ref")
            if not owner_message_ref_is_valid(source) or source["chat_id"] != 1:
                return MAIN_MIRROR_INELIGIBLE, False
        from ouroboros.task_results import resolve_task_lineage
        from ouroboros.task_status import SETTLED_STATUSES
        metadata = task.get("metadata") if isinstance(task.get("metadata"), dict) else {}
        lineage = resolve_task_lineage(
            tid, metadata=metadata,
            root_task_id=result.get("root_task_id") or task.get("root_task_id"),
            parent_task_id=result.get("parent_task_id") or task.get("parent_task_id"),
            delegation_role=result.get("delegation_role") or task.get("delegation_role"),
            original_task_id=result.get("original_task_id") or task.get("original_task_id"),
            timeout_retry_from=result.get("timeout_retry_from") or task.get("timeout_retry_from"),
        )
        status = str(result.get("status") or task_done_event.get("status") or "").lower()
        if not lineage["is_root_task"] or status not in SETTLED_STATUSES:
            return MAIN_MIRROR_INELIGIBLE, False
        snapshot = projects.task_presentation_snapshot(drive_root, tid, task=task, result=result, strict=True,
            project_id=str(result.get("project_id") or task.get("project_id") or ""))
        if not snapshot["project_id"] or not snapshot["project_routable"]:
            # A bound room missing since the card was written is a gap. Only deletion closes its door.
            if placed.get("bound_chat") is not None:
                project = projects.get_reserved_project(drive_root, placed["project_id"], strict=True)
                if not project or project["lifecycle"] == projects.PROJECT_ACTIVE:
                    return MAIN_MIRROR_UNKNOWN, False
            return MAIN_MIRROR_INELIGIBLE, False
        membership = _run_lives_in_its_project(drive_root, tid, snapshot["project_id"], task, result)
        if membership is None:
            return MAIN_MIRROR_UNKNOWN, False
        if not membership:  # a late registration may hold no work by this root
            return MAIN_MIRROR_INELIGIBLE, False
        # Text preserves only the labelled salvage excerpt, never a cut of the authored answer (which rides whole
        # in its typed key or not at all). The Project reference is the sole door, so the text invites nothing;
        # promising the same action in prose would duplicate it. Salvaged bytes exist nowhere else in this row.
        from ouroboros.terminal_projection import completion_notice, current_answer_delivery
        excerpt = _completion_excerpt(result, chat_id=1, salvage_only=True)
        chat = (placed["bound_chat"] or placed["chat_id"]) if placed else None
        delivery = current_answer_delivery(drive_root, {**result, "task_id": tid}, source_delivery,
                                           receipts=receipts, destination_chat_id=chat)
        clause = terminal_delivery_clause(delivery)
        source_clause = f"Source Project: {clause}" if clause else ""
        said = lambda **view: _join_cause_clauses([_completion_verdict(result, task_done_event, **view), source_clause])
        # Canonical text keeps the full verdict; a person's line leaves what asks nothing of them to the work's card.
        undescribed, person = [], {"include_review_details": False, "leftover_files": False}
        verdict, shown, cause = said(), said(**person), said(**person, undescribed=undescribed)  # details keep the codes
        detail = " ".join(part for part in (verdict, excerpt) if part)
        from ouroboros.terminal_time import terminal_time_fact
        from ouroboros.owner_continue import continuation_offer
        from ouroboros.project_completion_facts import completion_facts
        offer = continuation_offer(result, tid)  # what the row can offer now; a history read states it afresh
        event = {
            "type": "send_message", "chat_id": 1, "task_id": tid,
            "text": (f"{snapshot['target_label']} · {completion_status_label(result, task_done_event)}"
                     + (f"\n{detail}" if detail else "")),
            "role": "system", "system_type": "project_completion_summary",
            "delivery_id": f"project-completion:{tid}",
            "progress_meta": {
                **completion_facts(drive_root, tid, task, result, task_done_event, phase=outcome_phase(result, task_done_event)),
                "project_id": snapshot["project_id"],
                "project_name": snapshot["project_name"],
                "task_name": snapshot["task_name"],
                "target_label": snapshot["target_label"], "status": status,
                "terminal_time": terminal_time_fact(result),
                "completion_notice": {**completion_notice({**task_done_event, **result, "terminal_delivery": delivery}),
                                      "salvage": excerpt, "cause": cause, "undescribed": undescribed},
                **({"continuation_offer": offer} if offer.get("eligible") or offer.get("successor_task_id") else {}),
                **({"completion_reason": shown or OUTCOME_PHASE_HEADLINE[outcome_phase(result, task_done_event)]}
                   if shown or outcome_phase(result, task_done_event) != "done" else {}),
            },
        }
        return _enqueue_main_completion(drive_root, tid, event, event_queue=event_queue, receipts=receipts)
    except Exception:
        log.warning("Failed to enqueue Project completion summary for %s", tid, exc_info=True)
        return MAIN_MIRROR_UNKNOWN, False


def enqueue_project_completion_summary(
    drive_root: Any, evt: Dict[str, Any], task_id: str, task: Dict[str, Any],
    result: Dict[str, Any], task_done_event: Dict[str, Any],
) -> bool:
    """Whether this call queued a live Main copy; the typed pair also reports durability."""
    return project_completion_delivery_outcome(drive_root, evt, task_id, task, result, task_done_event)[1]


def announce_project_started(
    drive_root: Any, project: Dict[str, Any], task_id: str, *, task: Any = None,
) -> bool:
    """Owe Main's one durable entry row when the AGENT starts a Project.

    Mirrors ``enqueue_project_completion_summary``'s delivery mechanics: the
    same terminal-delivery outbox, with the restart-surviving
    ``delivery_id=project-start:<project_id>`` dedupe as the ONLY dedupe.
    Called exclusively from the agent-initiated creation seams (owner decision
    2=A): the promote_chat_to_task bind and a REAL ensure_project_scope create
    (``created is True`` from ``create_project``). Owner HTTP/API creation and
    manual task-to-project conversion stay silent.
    """
    project = project if isinstance(project, dict) else {}
    pid = str(project.get("id") or "").strip()
    tid = str(task_id or "").strip()
    if not pid:
        return False
    try:
        from ouroboros.projects_registry import task_presentation_snapshot
        from supervisor.terminal_delivery import enqueue_terminal_delivery

        snapshot = task_presentation_snapshot(
            drive_root, tid, task=task if isinstance(task, dict) else None,
            project_id=pid,
        )
        event = {
            "type": "send_message", "chat_id": 1, "task_id": tid,
            "text": f"{snapshot['target_label']} · Started",
            "role": "system", "system_type": "project_started",
            "delivery_id": f"project-start:{pid}",
            "progress_meta": {
                "project_id": pid,
                "project_name": snapshot["project_name"],
                "target_label": snapshot["target_label"],
                "task_name": snapshot["task_name"],
            },
        }
        return bool(enqueue_terminal_delivery(drive_root, event))
    except Exception:
        log.warning("Failed to enqueue Project started row for %s", pid, exc_info=True)
        return False


__all__ = ["AGENT_RECEIPT_ID_PREFIX", "announce_project_started",
    "append_chat_annotation", "append_canonical_task_summary",
    "append_terminal_task_projection", "build_owner_message_ref", "chat_annotation_receipt",
    "entry_matches_source_ref", "latest_chat_annotations", "legacy_owner_source_chat_keys", "scoped_chat_annotations",
    "enqueue_project_completion_summary", "project_completion_delivery_outcome",
    "completion_status_label", "outcome_phase", "owner_message_ref_is_valid",
    "project_origin_rows", "project_question_pointer",
    "routing_target_label", "resolve_owner_message_source",
    "source_refs_for_project",
]
