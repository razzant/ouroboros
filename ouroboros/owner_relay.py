"""Exact owner quotes and contextual notes share one idempotent mailbox entry.

Quote authority is a host-stored ingress row the teller holds or opened by its address
(``owner_citation.quotable_at``), never its lane. The mailbox is the durable delivery owner; ACK follows saved cognition.
Return addresses are retained by the recipient independently of the teller.
How a member comes to hold my human's rows lives here too: the host's carriage of a
work's rows down its tree at receipt (``carry_at_receipt``) and each drain's catch-up
(``carry_to_members``), its birth set from its record and room (``task_words_text``, files
staged by ``chat_uploads``), and the identity read of a text already sent
(``words_unseen_in`` for a review's brief; an ordinary
helper's typed first-input anchor for in-process carriage), which lets the host render a row once without guessing.
"""
from __future__ import annotations

import copy
import json
import logging
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Any

from ouroboros import owner_held_state
from ouroboros.answer_facts import answer_limits_text, rebuilt_card_frame, with_answer_limits
from ouroboros.chat_chain import _FULL_DIGEST, _row_chat_id, format_address
from ouroboros.chat_uploads import (
    NOT_GIVEN as NOT_GIVEN, retained_attachments_note, row_attachments, selected_birth_files, stage_birth_files, stage_quoted,
)
from ouroboros.context_budget import OWNER_WORDS_KIND
from ouroboros.owner_held_state import flush_held_state as flush_held_state
from ouroboros.owner_held_state import held_copy as _held_copy
from ouroboros.owner_held_state import owner_row_identity as owner_row_identity
from ouroboros.owner_held_state import owner_source_row as owner_source_row
from ouroboros.owner_held_state import persist_held_state as persist_held_state
from ouroboros.owner_held_state import quote_content as quote_content
from ouroboros.owner_held_state import takes_source as takes_source
from ouroboros.owner_held_state import uncarried as _uncarried
from ouroboros.owner_source import QUOTED_SPEECH, SPEECH, recognized_speech
from ouroboros.reply_source import captured_selection as captured_selection
from ouroboros.safety_evidence import CLOSED_STAMP, UNKINDED_STAMP
from ouroboros.store import StoreError, acquisition_budget

log = logging.getLogger(__name__)
KIND_RELAY = "relay_entry"
# A carried row's ``went_to`` when no work was delivered it: a head of the room routed it. A typed marker, never a
# task id (an id carries no colon) and never the empty value that means ``reached this work``.
ROUTED_BY_HEAD = "routed:head"


def owner_row_address(row) -> str:
    return format_address(owner_row_identity(row))


def quotable_owner_row(row, drive_root=None, *, accounts=None) -> bool:
    """An attested owner row (``owner_words.owner_row``, over the caller's one place snapshot when given) or an
    owner's answered card."""
    from ouroboros.owner_quiz import secret_outcome_block
    from ouroboros.owner_words import owner_row
    # A secret request's answer row is the host's outcome frame: never a quotable owner row.
    return owner_row(row, drive_root, accounts=accounts) or bool(row and row.get("type") == "quiz_answer"
        and row.get("source") == "owner_quiz_answer" and (row.get("quiz") or {}).get("state") == "answered"
        and secret_outcome_block(row) is None)


def owner_text(row) -> str:
    from ouroboros.answer_facts import living_card_input
    if living := living_card_input(row):
        return living["content"]
    if row.get("type") == "quiz_answer":
        from ouroboros.owner_quiz import late_answer_owner_text
        return late_answer_owner_text(row["quiz"])
    return "" if row.get("text_placeholder") else str(row.get("text") or "")


def input_text(row) -> str:
    """An owner row's words as a corpus and a model take them: a forward's stand under the host's line (``forwarded_text``)."""
    from ouroboros.presence_message_facts import forwarded_text
    return forwarded_text(row) or owner_text(row)


def source_placeholder_text(row) -> str:
    """Host placeholder for a file-only owner row (inbound ``text_placeholder`` or ordinary file-only ``quiz_answer``)."""
    if not isinstance(row, dict) or row.get("type") != "quiz_answer":
        return str(row.get("text") or "") if isinstance(row, dict) and row.get("text_placeholder") is True else ""
    if not (row.get("direction") != "in" and row.get("source") == "owner_quiz_answer" and isinstance(quiz := row.get("quiz"), dict)
            and quiz.get("state") == "answered" and quotable_owner_row(row) and quiz.get("answered_index") is None
            and not (quiz.get("secret_request") or quiz.get("secret_outcome")) and not owner_text(row)):
        return ""
    from ouroboros.chat_uploads import answer_evidence, attachment_placeholder
    return attachment_placeholder(None, {"chat_attachments": files}) if (files := answer_evidence(row_attachments(row))) else ""


def source_words(row) -> str | None:
    """The words an owner row's identity checksum covers (``project_dialogue``): an inbound row's stored text, a host
    placeholder included; an answered card's recorded answer (``owner_text``) or file-only placeholder, never its frame;
    ``None`` for any other row. A source reference and its text copy are built from these words."""
    if row.get("source") == "live_call" and row.get("version_of"):
        return None  # a later ASR reading has a chat address, not a second owner-input identity
    if str(row.get("direction") or "") == "in":
        return str(row.get("text") or "")
    return (owner_text(row) or source_placeholder_text(row) or None) if row.get("type") == "quiz_answer" and quotable_owner_row(row) else None


def owner_row_source(row) -> tuple[dict, str]:
    """``(ref, words)``: one held owner row's canonical identity by value and the words its checksum covers, the
    ``source_ref``/``source_text`` pair a start carries when that row opens it (``source_words``)."""
    from ouroboros.project_dialogue import build_owner_message_ref
    words = source_words(row) or ""
    address = owner_row_identity(row)
    ref = build_owner_message_ref(chat_id=address["chat_id"], client_message_id=row.get("client_message_id"),
                                  ts=address["ts"], text=words)
    return {**ref, "row_sha256": address["row_sha256"]}, words


def source_upload_specs(ctx, refs) -> list:
    """The files of the row this run answers, as staging specs for separate work it starts without choosing another
    row: the refs its origin snapshot carries by value (upload id, saved identity), never the row resolved again.
    A saved upload of this store is read by its id and verified while copied; one that is gone stays
    ``source_missing`` at staging and no copy stands in for it. A file of another store (``outside_store``) is read
    only from this run's own staged copy of exactly those bytes, hash and size (``artifacts.held_attachment_manifest``;
    no other row of its manifest travels), else, or when that copy is gone by the admission, it is named with that
    reason. ``inherited``: staging names a failure and refuses nothing; ``path_only``: an image
    rides as a path, never as pixels in the new work's first round."""
    from ouroboros.chat_uploads import stored_refs, upload_id, uploads_dir
    from ouroboros.tool_access import canonical_data_root
    root, own, specs = canonical_data_root(ctx), None, []
    for ref, held in zip(stored_refs(refs), [item for item in refs if isinstance(item, dict)]):
        upload, reason = upload_id(ref.get("upload")), str(ref.get("unavailable") or "")
        path = str(uploads_dir(root) / upload) if upload and not reason else ""
        if reason == "outside_store" and ref.get("sha256"):
            if own is None:
                own = _own_staged_files(ctx, root)
            path = own.get((ref["sha256"], ref.get("size")), "")
        specs.append({**ref, "path": path, "label": str(ref.get("name") or "attachment"), "inherited": True,
                      "path_only": True, **({} if path or reason else {"unavailable": "missing"}),
                      **({"admitted_to": held["admitted_to"]} if held.get("admitted_to") else {})})
    return specs


def _own_staged_files(ctx, root) -> dict:
    """``(sha256, size) -> path`` of the inputs this run's own stores hold now, each verified against its captured
    identity; ``{}`` when it declared none or its manifest cannot be read."""
    from ouroboros.artifacts import held_attachment_manifest
    contract = getattr(ctx, "task_contract", None)
    if not (isinstance(contract, dict) and (contract.get("attachment_manifest") or contract.get("attachment_manifest_ref"))):
        return {}
    try:
        rows = held_attachment_manifest(dict.fromkeys(str(drive) for drive in (ctx.drive_root, root) if drive),
                                        str(ctx.task_id), contract)
    except (OSError, ValueError, TypeError):
        return {}
    return {(row["sha256"], row.get("size")): row["abs_path"] for row in rows
            if row.get("status") == "staged" and row.get("abs_path") and row.get("sha256")}


def mark_context_files(carried, own, reached=()) -> None:
    """``carried``: ``(corpus item, row to mark)`` pairs of my human's rows a start carried into this work by value.
    One that is neither the message the work answers (``own``: its opening identity) nor a row the work holds
    (``reached``: the hashes of its held rows, whose files a delivery or a relay staged here) is context: its files
    were not copied here, so each is named with that fact and the act of a work holding the row that gives it.
    Staging skips a marked file (``stage_birth_files``)."""
    for item, row in carried:
        digest = item.get("row_sha256")
        same_room = not (item.get("chat_id") and own.get("chat_id")) or str(item["chat_id"]) == str(own["chat_id"])
        if digest in reached or own and (digest == own["row_sha256"] if digest and own.get("row_sha256") else same_room and any(
                own.get(key) and str(item.get(key) or "") == str(own[key]) for key in ("client_message_id", "msg_id"))):
            continue
        address = str(item.get("msg_id") or "") if str(item.get("msg_id") or "").startswith("row:") else ""
        if digest and item.get("ts") and item.get("chat_id") not in (None, ""):
            address = format_address({"chat_id": item["chat_id"], "ts": item["ts"], "row_sha256": digest})
        act = (f"owner_source='{address}' at start_task, or tell_task(quote=['{address}']) to a running work, gives it"
               if address else "its holder's owner_source at start_task, or tell_task(quote=[...]), gives it")
        for ref in row.get("attachments") or []:
            if isinstance(ref, dict):
                ref["staged"] = f"{NOT_GIVEN}: {act}"


def origin_snapshot(row, root, *, include_reply=False) -> dict:
    """Display facts attested by this exact row, its files with the word of their acceptance (``admitted_to``). A
    different store's files have no local download. A Place opening must be checked even without files: keep that
    fact, not account data (``owner_source.place_source_rows``)."""
    from ouroboros.chat_references import reference_from_row
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.presence_message_facts import door_message_facts
    from ouroboros.project_dialogue import opening_input
    from ouroboros.room_membership import binding_origin_allowed
    from ouroboros.tools.vision_media_recipient import row_admitted_to
    clean = {k: v for k, v in row.items() if k not in ("carried", "_owner_source_root")}
    facts = {"projectable": binding_origin_allowed(_row_chat_id(clean), clean)}
    if typed := opening_input(row, root):
        facts["input"] = typed
    elif row_provenance(clean) != "place" and (told := door_message_facts(clean)):
        facts["message_facts"] = told
    if include_reply:
        facts["reply"] = reference_from_row(owner_source_row(row), row.get("_owner_source_root") or root)
    files = origin_files(row, root)
    if files:
        facts.update(attachments=files, source=str(clean.get("source") or ""), **row_admitted_to(clean))
    if row_provenance(clean) == "place" and row_provenance(facts) != "place":
        facts["from_place"] = True
    if placeholder := source_placeholder_text(clean):
        facts["placeholder_text"] = placeholder
    return facts


def origin_files(row, root) -> list:
    files = row_attachments(row, row.get("_owner_source_root") or root)
    if row.get("_owner_source_root") and (not root or Path(row["_owner_source_root"]).resolve() != Path(root).resolve()):
        for file in files:
            file.pop("upload", None)
            file["unavailable"] = file.get("unavailable") or "outside_store"
    return files


def held_owner_messages(ctx, *, defer_persist=False) -> dict:
    held = getattr(ctx, "_held_owner_messages", None)
    if isinstance(held, dict):
        if getattr(ctx, "_held_reply_recovery", None) is not None:
            owner_held_state.read_restored_rows(ctx)
    else:
        held = {}
        ctx._held_owner_messages = held
        metadata = getattr(ctx, "task_metadata", None) or {}
        # Continue carries host-retained rows; it does not acquire arbitrary history.
        from ouroboros.api_continuation import successor_sources
        inherited = successor_sources(metadata)
        own = owner_held_state.read_held_state(ctx)
        if not hasattr(ctx, "_open_relays"):
            ctx._open_relays = copy.deepcopy(own["open_relays"] if own and "open_relays" in own
                                             else inherited.get("open_relays") or {})
        held.update(copy.deepcopy(inherited.get("held_owner_messages") or {}))
        from ouroboros.owner_source import quotable_opening
        from ouroboros.tool_access import canonical_data_root
        if ref := metadata.get("origin_message_ref"):
            root = canonical_data_root(ctx)
            if row := quotable_opening(ctx, root, ref):
                held[owner_row_address(row)] = _held_copy(row, root)
        held.update(copy.deepcopy((own or {}).get("held_owner_messages") or {}))
        if owner_held_state.keep_restored_reply_state(ctx, held):
            return held
        ctx._held_prebuild_read_pending = own is None
        ctx._held_state_seed = set(ctx._open_relays) if own is None else None
        if not defer_persist:
            persist_held_state(ctx)
        elif own is None or (held, ctx._open_relays) != (own.get("held_owner_messages", {}), own.get("open_relays", {})):
            owner_held_state.settle_seed(ctx)
            ctx._held_state_dirty = True
    return held


def retain_owner_message(ctx, row=None, *, client_message_id="", source_ref=None, accounts=None, source_root=None,
                         direct=False, reply=None):
    """Hold one owner row of this turn by its address and return it (``None`` when nothing was held), so its corpus
    row can name the same room and time; ``accounts``: the caller's one place snapshot for its rows. A row named
    by its accepted ref is resolved exactly. An older delivery naming only a client id is looked up in the
    context's chat and the room the room rule names for its tree: a task
    bound to a Project after admission keeps its admitted chat (``control_relay._teller_room``). ``source_root``:
    the data root the row was read from (a teller's, for a relayed row), kept beside it as ``_owner_source_root``.
    New mailbox deliveries carry the ingress identity; an unavailable exact source is not a room lookup."""
    if ctx is None:
        return None
    if row is None and (source_ref is not None or client_message_id) and getattr(ctx, "drive_root", None):
        from ouroboros.projects_registry import project_chat_for_task_tree
        from ouroboros.tool_access import canonical_data_root
        root, meta = canonical_data_root(ctx), getattr(ctx, "task_metadata", None) or {}
        if source_ref is not None:  # the delivery door stamped its source room, which can differ from the work's
            row = _delivery_source(root, client_message_id, source_ref=source_ref)
        else:
            chat_id = getattr(ctx, "current_chat_id", None)  # a context may carry no chat: Main's lookup
            chat = 1 if chat_id is None else int(chat_id)
            bound = project_chat_for_task_tree(root, str(getattr(ctx, "task_id", "") or ""), meta.get("parent_task_id", ""),
                                               meta.get("root_task_id", ""), strict=True)  # unreadable now: raises
            row = _delivery_source(root, client_message_id, rooms={chat, bound} if bound else {chat})
    from ouroboros.tool_access import canonical_data_root
    root = source_root or (row or {}).get("_owner_source_root") or (
        canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None)
    if quotable_owner_row(row, root, accounts=accounts):
        held = _held_copy(row, root)
        if direct:
            held[owner_held_state.DIRECT] = True
        if target := row.get("_owner_reply_target") or (captured_selection(root, row, reply) if direct else None):
            if takes_source(held, target):
                held["_owner_reply_target"] = copy.deepcopy(target)
                row = {**row, "_owner_reply_target": target}
        rows, address = held_owner_messages(ctx), owner_row_address(row)
        rows[address] = owner_held_state.merge_row(rows.get(address), held)
        persist_held_state(ctx)
        return row
    return None


def quote_rows(ctx, handles, *, opened=None) -> tuple[list, str]:
    if handles == []:
        return [], ""  # An unquoted note reads no owner source or account snapshot.
    from ouroboros.delegated_owner_projection import _reply_bodies
    from ouroboros.owner_words import REPLY_TARGET, _chat_ref, _tree_words, owner_place_accounts
    from ouroboros.tool_access import canonical_data_root
    root = canonical_data_root(ctx)
    accounts = partial(owner_place_accounts, snapshots={})
    current = {handle: row for handle, row in held_owner_messages(ctx).items()
               if quotable_owner_row(row, row.get("_owner_source_root") or root, accounts=accounts)}
    handles, refusal = opened(ctx, handles, current) if opened and isinstance(handles, list) else (handles, "")
    if not isinstance(handles, list) or any(not isinstance(h, str) or h not in current for h in handles):
        return [], refusal or "QUOTE_NOT_HELD: choose only held owner handles: " + json.dumps(list(current), ensure_ascii=False)
    from ouroboros.chat_references import has_source
    selected, captured, targets = list(dict.fromkeys(handles)), {}, {}
    if any(isinstance(reply := current[h].get("reply_to"), dict) and not has_source(current[h].get("_owner_reply_target"))
           and (reply.get("excerpt") or reply.get("kind") == "peer_letter") for h in selected):
        rows = _tree_words(ctx)[0]  # already captured words, never a new history read
        captured = {row["ref"]: row for row in rows if row["source"] != REPLY_TARGET}
        targets = _reply_bodies(rows)
    quotes, limits = [], owner_held_state.post_answer_context(ctx)
    for handle in selected:
        row = current[handle]
        source = captured.get(_chat_ref(row) if row.get("client_message_id") else handle, {})
        full = _with_captured_reply(row, source.get("reply_citation"), targets)
        quotes.append(owner_quote(root, with_answer_limits(full, limits), address=handle))
    return quotes, ""


def _with_captured_reply(row: dict, citation, targets: dict) -> dict:
    """Attach this passage's or letter part's already captured body without changing the canonical row's identity."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.delegated_owner_projection import _carried_selection, _reply_body_key, same_passage

    original = row.get("reply_to") or {}
    if isinstance(original, dict) and peer_reply.is_key(original.get("address")):  # a letter part has no passage
        body = targets.get(_reply_body_key(original["address"]), {})  # its acceptance capture for that exact key
        return {**row, "_owner_reply_target": peer_reply.complete_target(original, body)} if takes_source(row, body) else row
    selection = _carried_selection(citation, targets, attachments=True)
    if selection and (selection.get("text") or selection.get("attachments")):
        selection.update({k: citation[k] for k in ("role",) if citation.get(k)})
        if same_passage({**original, "author": original.get("author") or original.get("author_label")}, selection):
            selection["author"] = original.get("author") or original.get("author_label") or selection["author"]
            return {**row, "_owner_reply_target": selection}
    return row


def owner_quote(root, row: dict, *, address: str = "") -> dict:
    """One retained owner row as a quote: exact words, attachments and where/when."""
    from ouroboros.answer_facts import (OWNER_CARD_INPUT, OWNER_FORWARD, card_reference_view, carried_form_reading,
                                        late_quiz_input, living_card_input, press_record, row_source)
    from ouroboros.dialogue_provenance import RoomLabelResolver, row_provenance
    from ouroboros.owner_quiz import late_answer_ref, recorded_answer_frame, resolved_late_quiz
    from ouroboros.owner_words import answered_card_source
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.presence_message_facts import feed_facts, owner_forward
    from ouroboros.projects_registry import list_reserved_projects
    root = row.get("_owner_source_root") or root
    labels = {int(p["chat_id"]): p["name"] for p in list_reserved_projects(root)}
    chat_id, clock = _row_chat_id(row), owner_held_state.place_clock(row)  # an edit's words are as old as the edit
    if chat_id not in labels and row_provenance(row) == "place":
        labels[chat_id] = RoomLabelResolver(root).label(row).partition(" [chat_id=")[0]
    quote = {"text": owner_text(row), "attachments": copy.deepcopy(row.get("attachments") or []),
             "source": {"chat_id": chat_id, "label": labels.get(chat_id, "Main"), "ts": clock.get("edited_at") or clock.get("sent_at") or str(row.get("ts") or ""),
                        "address": address or owner_row_address(row),
                        "client_message_id": str(row.get("client_message_id") or "")},
             "owner_row": copy.deepcopy(_uncarried(row)),
             **({"input_source": OWNER_FORWARD, **feed_facts(row)} if owner_forward(row) else {})}  # the words stay exact
    reply = row.get("_owner_reply_target") or row.get("reply_to")
    peer = isinstance(reply, dict) and peer_reply.is_key(reply.get("address"))
    if root and (any(row.get(k) for k in ("late_answer", "card_press", "card_delivery")) or peer or isinstance(reply, dict) and reply.get("excerpt")):
        quote["owner_row"].setdefault("_owner_source_root", str(root))
    if isinstance(reply, dict) and reply:
        from ouroboros.chat_references import stored_reply
        # Clients and history get just the preview. Captured words stay on the internal owner row.
        quote["reply_to"] = stored_reply(copy.deepcopy((row.get("reply_to") or peer_reply.public_target(reply)) if peer else reply))
    if late := late_answer_ref(row.get("late_answer")):
        block = resolved_late_quiz(root, late)
        fact = late_quiz_input(late, block)
        quote.update(input_source=fact["source"], text=fact["content"])
        if fact.get("quiz_id"):
            quote["question_frame"] = recorded_answer_frame(block, asker=late["task_id"])
        return quote
    if carried := row.get("corpus_answer"):
        quote["input_source"] = carried["source"]
        card = card_reference_view(row.get("_owner_corpus_card") or carried.get("reply_to") or {})
        if (reading := carried_form_reading(row)).get("source") == OWNER_CARD_INPUT:
            quote.update(input_source=OWNER_CARD_INPUT, text=reading["content"])
        if card.get("text"):  # a reference without a body has no frame
            quote["question_frame"] = rebuilt_card_frame(card, carried)
        # The envelope drops the row and history reads the quote: a form's card, and the fields it retained, ride on it.
        quote.update({k: copy.deepcopy(card[k]) for k in ("card_id", "submitted_values", "entered_fields", "form") if k in card})
    if living := living_card_input(row, root):
        quote.update(input_source=living["source"], text=living["content"])
        for key in ("card_id", "submitted_values", "entered_fields", "form", "question_frame"):
            quote.pop(key, None)
        if target := living.get("reply_to"):
            quote["question_frame"] = f"Card of task {living['source_task_id']}: {target['text']}"
            if living["source"] == "owner_press":
                quote["question_frame"] += "\n" + press_record(living["content"], living["source_task_id"], card=living)
            quote.update({k: copy.deepcopy(target[k]) for k in ("card_id", "submitted_values", "entered_fields", "form") if k in target})
    answered, asker = answered_card_source(row, root)
    if isinstance(answered, dict):  # the delivered quiz snapshot, under the asking task's name
        quote["input_source"] = row_source(row, "owner_mailbox", root)
        quote["question_frame"] = recorded_answer_frame(answered, asker=str(asker or ""))
    return quote


def relay_envelope(relay_id: str, quotes: list, *, chat_id: int, summary: str = "", label: str = "Main") -> dict:
    # The singular UI shape carries the first quote; the additive list retains
    # every selected source independently (never splice different owner rows).
    # `summary` is the teller's one line for the owner, which the room shows in place of the note.
    visible = [{k: copy.deepcopy(v) for k, v in q.items() if k != "owner_row"} for q in quotes]
    first = visible[0] if visible else {"text": "", "attachments": [], "source": {
        "chat_id": chat_id, "label": label, "ts": "", "client_message_id": "", "address": ""}}
    return {"relay_id": relay_id, **first, "quotes": visible, **({"summary": summary} if summary else {})}


def _source_label(root, chat_id: int) -> str:
    """The room a note without owner quotes came from, for its card: Main, else that Project's name. A registry
    that cannot be read names no Project ("Project"): presentation never refuses the owner's words."""
    if int(chat_id) == 1:
        return "Main"
    from ouroboros.projects_registry import list_reserved_projects
    try:
        return next((str(p.get("name") or "Project") for p in list_reserved_projects(root) if p.get("chat_id") == chat_id),
                    "Main")
    except Exception:
        logging.getLogger(__name__).debug("Relay source label of chat %s unreadable", chat_id, exc_info=True)
        return "Project"


class RelayWriteUnconfirmed(OSError):
    """No append receipt; a negative read-back alone rules out a deliverable row."""
    row_visible: bool | None = None


def is_plain_relay_note(entry: dict) -> bool:
    """True only for a positively known note-only ``KIND_RELAY`` (empty owner rows & quotes, no work Reply,
    host carriage or attachments). Legacy, malformed, quoted or file-only relays stay False (fail-safe)."""
    relay = entry.get("relay") if isinstance(entry, dict) else None
    return (isinstance(entry, dict) and entry.get("kind") == KIND_RELAY
            and isinstance(entry.get("owner_rows"), list) and not entry["owner_rows"]
            and isinstance(relay, dict) and isinstance(relay.get("quotes"), list) and not relay["quotes"]
            and not entry.get("work_reply") and not entry.get("host_carried") and not entry.get("attachments"))


def write_relay(root, task_id: str, *, relay_id: str, note: str, quotes: list, chat_id: int,
                teller_task_id: str, canonical_root=None, sender_origin=None, client_surface=None, summary: str = "",
                host_carried=None, work_reply=False, admit=None, attachment_route=None, sent_at="") -> tuple[dict, bool]:
    """Dedupe and append under the mail lock; the caller revalidates a finish for a new or possibly readable quote.
    ``host_carried`` (``went_to``: "" for an addressed row) marks carriage to a member of its tree (``carry_to_members``):
    held and shown there, in no corpus, with no receipt and no return."""
    from ouroboros.owner_mailbox import _holds, _mailbox_path, iter_mail_records
    from ouroboros.task_custody import task_mail_lock
    from ouroboros.utils import append_jsonl, utc_now_iso
    path = _mailbox_path(Path(root), task_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    label = {} if quotes else {"label": _source_label(canonical_root or root, chat_id)}
    quote_roots = {str(q["owner_row"].get("_owner_source_root") or "") for q in quotes}
    source_root = (quote_roots.pop() if len(quote_roots) == 1 else "") or str(canonical_root or root)
    entry = {"kind": KIND_RELAY, "msg_id": f"relay:{relay_id}:{task_id}", "ts": utc_now_iso(),
             "text": note, "relay": relay_envelope(relay_id, quotes, chat_id=chat_id, summary=summary, **label),
             "owner_rows": [q["owner_row"] for q in quotes], "source_task_id": teller_task_id,
             "relay_canonical_root": source_root, **({"sent_at": sent_at} if sent_at else {})}  # a note that waited says when
    if client_surface:
        entry["client_surface"] = copy.deepcopy(client_surface)
    if sender_origin:
        entry["sender_origin"] = copy.deepcopy(sender_origin)
    if isinstance(host_carried, dict):
        entry["host_carried"] = dict(host_carried)
    if work_reply:  # ``attachment_route``: its fresh original's recipient (``vision_media_recipient.addressed_media_route``)
        entry.update(work_reply=True, **({"_attachment_route": dict(attachment_route)} if attachment_route else {}))
    with task_mail_lock(root, task_id) as locked:
        if not locked:
            raise OSError("relay mailbox lock unavailable")
        for prior in iter_mail_records(path):  # to the first match; a torn earlier append costs only its own row
            if prior.get("msg_id") == entry["msg_id"]:
                if any(prior.get(k) != entry.get(k) for k in (
                        "text", "relay", "owner_rows", "source_task_id", "work_reply", "host_carried")):
                    raise ValueError("relay identity already names different words")
                return prior, False
        if admit is not None and not admit():
            return {}, False  # the same mail lock orders the receiver's final drain; no append began
        outcome = {}
        try:
            if append_jsonl(path, entry, require_lock=True, ensure_record_boundary=True, outcome=outcome):
                return entry, True
        except OSError:
            log.debug("Relay mailbox append failed for %s", task_id, exc_info=True)
        if outcome.get("write_attempted") is False and not work_reply:
            raise OSError("relay mailbox append did not begin")
        error = RelayWriteUnconfirmed("relay mailbox append outcome unknown")
        if quotes and not work_reply and host_carried is None:
            try:
                error.row_visible = _holds(path, entry["msg_id"])
            except OSError as exc:
                raise error from exc
        raise error


def carried_quote_line(quote: dict, *, address: str, fact=None, input_source="") -> str:
    """The one line over an owner row's quoted words, for a relay's quote and a carried row alike: the pinned
    prefix, the time and the room the quote names (a part the host does not have is left out, never invented), for speech
    in a call that a program recognized it (``QUOTED_SPEECH``), the carriage fact of a carried row (``reached this work`` |
    ``went to <task>`` | ``delivery to <task> unconfirmed`` | ``in the project room; routed by a head``, for
    ``ROUTED_BY_HEAD``) and the row's handle."""
    source = quote.get("source") if isinstance(quote, dict) and isinstance(quote.get("source"), dict) else {}
    from ouroboros.answer_facts import QUOTE_HEADINGS, row_source

    kind = input_source or quote.get("input_source") or row_source(quote.get("owner_row") or {}, "")
    heading, _under = QUOTE_HEADINGS.get(kind, QUOTE_HEADINGS[""])
    parts = [heading, str(source.get("ts") or ""), str(source.get("label") or ""),
             QUOTED_SPEECH if input_source in SPEECH or recognized_speech(quote.get("owner_row")) else ""]
    if isinstance(fact, dict):
        went = str(fact.get("went_to") or "")
        where = ("the source room handles the answer; context only" if fact.get("handled_by_source_room") else
                 f"delivery to {went} unconfirmed; context only" if fact.get("delivery_unconfirmed") else
                 "in the project room; routed by a head" if went == ROUTED_BY_HEAD else f"went to {went}" if went
                 else "reached this work")
        parts.append(f"carried to this work by the host ({where})")
    return "[" + "; ".join(part for part in [*parts, f"handle {address}"] if part) + "]"


# The typed fact a Reply target read for its source carries (``owner_words.reply_target(with_source=True)``): True when
# the physical source was read (an empty one, or files alone, included) or held whole by value, False when it was not.
SOURCE_AVAILABLE = "source_available"


def reply_source_available(row: dict):
    """True | False | None: what ``row``'s reference says of the source of the passage or message it replies to, as the
    host read it (``with_reply_source``); ``None`` where no read stands beside it (an older structure, a locator alone)."""
    target = row.get("_owner_reply_target") if isinstance(row, dict) else None
    fact = target.get(SOURCE_AVAILABLE) if isinstance(target, dict) else None
    return fact if isinstance(fact, bool) else None


def with_reply_source(row: dict, root=None, *, again: bool = False, whole: bool = False) -> dict:
    """``row`` with the whole source of what it replies to (words and files) beside its reference, under the typed fact
    of that read (``SOURCE_AVAILABLE``): a passage's source, or a live frame's (``whole``) ordinary Reply without a
    body by value. A reference with the fact stays (``again`` rereads an unavailable one); other candidates are read
    via ``owner_words.reply_target``, never judged by their text. An unavailable source keeps its reference, passage
    and preview, claiming no words. No Reply or a locator alone (work card, late result) is unchanged. An ordinary
    Reply marked ``unresolved`` is reread only ``again`` and at an exact row address. A recovered ``unresolved`` or
    whole-message frame takes the reader's author label if the reference kept none."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.chat_references import exact_row_address, has_source
    from ouroboros.dialogue_provenance import excerpt_citation
    from ouroboros.owner_words import reply_target

    reply, root = row.get("_owner_reply_target") or row.get("reply_to"), row.get("_owner_source_root") or root
    if isinstance(reply, dict) and peer_reply.is_key(reply.get("address")):
        return {**row, "_owner_reply_target": peer_reply.target(root if again or SOURCE_AVAILABLE not in reply else None, reply)}
    if root is None or not isinstance(reply, dict) or not (excerpt_citation(reply) or whole and (
            SOURCE_AVAILABLE in reply or not has_source(reply))):  # an ordinary Reply: a live frame's, no body held
        return row
    if reply.get(SOURCE_AVAILABLE) is True or reply.get(SOURCE_AVAILABLE) is False and not again:
        return row
    reference = {key: value for key, value in reply.items() if key != SOURCE_AVAILABLE}
    if again and reply.get("unresolved") and not reply.get("excerpt") and exact_row_address(reply.get("address")):
        del reference["unresolved"]  # read anew; without an exact address (or a root, above) it stays unread
    target = reply_target(root, reference, with_source=True)
    available = target.get(SOURCE_AVAILABLE) if isinstance(target, dict) else None
    if not isinstance(available, bool):
        return row
    held = {key: value for key, value in reply.items() if key not in ("text", "attachments", SOURCE_AVAILABLE)}
    if available:
        if ((held.pop("unresolved", None) or whole and not reply.get("excerpt"))
                and not (held.get("author") or held.get("author_label")) and (author := target.get("author"))):
            held["author"] = author
        held.update(text=str(target.get("text") or ""), **({"attachments": target["attachments"]}
                                                           if target.get("attachments") else {}))
    return {**row, "_owner_reply_target": {**held, SOURCE_AVAILABLE: available}}


def _quote_body(row: dict, line: str, living: dict | None = None, root=None, *,
                cited: bool | str = False, attachment_note: str = "") -> str:
    """The quoted row under its line: its words whole (a press without words: the host's record of the act) and the
    fields a form was submitted with, by name; then the message it replies to, the card it answers and the files it
    carries as host frames. Only when the words above are the exact comment does the quiz frame point to them instead
    of repeating them. The question, act, selected detail, route, times, files and assumption still ride beside them.
    ``cited``: the replied row's words stand in a source row above (``reply_source``), or a text bounds them here."""
    from ouroboros.answer_facts import (card_input, card_reference_view, host_written_card, press_record, row_words,
                                        submitted_fields_line, unrecorded_entry_input, wordless_press)
    from ouroboros.dialogue_provenance import excerpt_citation, place_message_facts
    from ouroboros.owner_words import OWNER_PRESS, answered_card_source
    from ouroboros.presence_message_facts import forwarded_text
    from ouroboros.reply_source import quote_context

    root, told = row.get("_owner_source_root") or root, ""
    living = card_input(row, root) if living is None else living
    if living:
        living = unrecorded_entry_input(living)
        text = (press_record(living["content"], living["source_task_id"], card=living)
                if living["source"] == OWNER_PRESS else living["content"])
    else:
        text = (told := forwarded_text(row)) or row_words(row, root)
    # A living submission's own card is the snapshot it was pressed on; a rebuilt answer's is a reference by address
    # (``card_reference_view``). The frame stands only where a body is held, and says which kind it is; a rebuilt card
    # names this submission's retained pressed choice separately from the reference body.
    carried = row.get("corpus_answer") or {}
    card = living.get("reply_to") if living else card_reference_view(
        row.get("_owner_corpus_card") or carried.get("reply_to") or {})
    answered, asker = answered_card_source(row, root)
    body = line if host_written_card(answered) and wordless_press(answered) else f"{line}\n{text}"
    if fields := submitted_fields_line(card):  # the words alone lose an empty field and where a value ends
        body += "\n" + fields
    reply = row.get("_owner_reply_target") or row.get("reply_to")
    if isinstance(reply, dict) and reply:
        reply = reply if cited else with_reply_source(row, root).get("_owner_reply_target") or reply  # a passage's source
        body += quote_context({k: v for k, v in reply.items() if k != "excerpt"}, cited)
        if citation := excerpt_citation(reply):
            body += "\n" + citation
    if not told and (facts := place_message_facts(owner_source_row(row), parent_reader="the reference above" if isinstance(reply, dict) and reply.get("text") else "")):
        body += "\n" + facts  # a selected passage, a link behind a word, an album: what its own room shows beside the words
    if card and card.get("text") and not row.get("late_answer"):
        frame = (f"{card.get('author')}: {card['text']}"
                 + (f"\n[Host note: {card['note']}]" if card.get("note") else "")) if living else rebuilt_card_frame(card, carried)
        body += f"\n[Host question frame]\n{frame}"
    if isinstance(answered, dict):  # the bound answer, with the stored card's selected detail for this model
        from ouroboros.owner_quiz import recorded_answer_frame
        above = bool(text.strip()) and str(answered.get("comment") or "") == text  # the words stand above, whole
        body += "\n[Host question frame]\n" + recorded_answer_frame(answered, asker=str(asker or ""), words_above=above, model_input=True)
    if attachment_note:
        body += "\n" + attachment_note
    elif row.get("attachments"):
        body += "\n[Host-retained attachments]\n" + json.dumps(row["attachments"], ensure_ascii=False)
    # The answer's own waiting-period restrictions ride inside the shared internal quote, so every renderer of it
    # (direct injection, carried catch-up to a running helper, a session's placement frame) keeps them; the visible
    # relay envelope is built from the quotes' source/text, never from this body, so they stay off the note card.
    if limits := answer_limits_text(row):
        body += "\n" + limits
    return body


def _quotes_by_row(entry: dict) -> list:
    """``(row, its quote)`` for each owner row of a relay entry (the envelope lists the quotes in the rows' order;
    an entry built without one gives an empty quote)."""
    quotes = _relay_quotes(entry.get("relay") or {})
    return [(row, quotes[index] if index < len(quotes) and isinstance(quotes[index], dict) else {})
            for index, row in enumerate(entry.get("owner_rows") or [])]


def _relay_quotes(relay: dict) -> list:
    if not isinstance(relay, dict):
        return []
    if "quotes" in relay:
        return relay["quotes"] if isinstance(relay["quotes"], list) else []
    return [{key: relay[key] for key in ("source", "text", "attachments", "reply_to", "question_frame")
             if key in relay}] if isinstance(relay.get("source"), dict) else []


def quote_receipt_address(source: dict, row: dict) -> str:
    """The address retained in a quote, or its paired physical row when the old quote omitted it."""
    if source.get("address"):
        return source["address"]
    if (row and source.get("chat_id") is not None and int(source["chat_id"]) == _row_chat_id(row)
            and source.get("client_message_id") == row.get("client_message_id")):
        return owner_row_address(row)
    return ""


def retained_relay(entry: dict, delivered: set | None = None) -> dict:
    """The internal return/ACK envelope names only injected quotes and their stores; the visible source is unchanged."""
    relay = copy.deepcopy(entry.get("relay") or {})
    rows, roots, kept = entry.get("owner_rows") or [], {}, []
    quotes = _relay_quotes(relay)
    for index, quote in enumerate(quotes):
        if delivered is not None and index not in delivered:
            continue
        row = rows[index] if index < len(rows) else {}
        source = quote.get("source") or {}
        if not source.get("address") and (address := quote_receipt_address(source, row)):
            quote = {**quote, "source": {**source, "address": address}}
        kept.append(quote)
        if root := row.get("_owner_source_root") or entry.get("relay_canonical_root"):
            roots[str(quote.get("source", {}).get("address") or "")] = str(root)
    if quotes:
        if not kept:
            return {}  # the peer note entered, but none of its owner quotes did
        for key in quotes[0]:
            relay.pop(key, None)
        relay.update(kept[0], quotes=kept)
    if roots:
        relay["_owner_source_roots"] = roots
    return relay


def inject_relay(ctx, entry: dict, messages: list) -> list:
    """Only exact owner rows enter the owner corpus, carried from the teller (no reply owed); the note has its
    own voice. My human's direct Reply to this work (``work_reply``) is owed here, held with that fact; the tree hears it
    as any row that reached this work (``owner_mailbox.member_carriage``). A ``host_carried`` entry takes the carried
    mode (``inject_carried``). Returns the addresses of carried rows shown under ``reached this work``; ``[]`` otherwise."""
    from ouroboros import loop, reply_source
    from ouroboros.answer_facts import accepted_answer_stamp, card_input, card_reference_view, carried_form_reading, mark_press_arrival, row_source
    from ouroboros.note_signature import note_head
    from ouroboros.owner_words import OWNER_PRESS, accepted_work_card, answered_card_reply, answered_card_source, owner_place_accounts, reply_target
    from ouroboros.safety_evidence import verified_chat_mail_kind
    from ouroboros.tool_access import canonical_data_root

    if isinstance(entry.get("host_carried"), dict):
        return inject_carried(ctx, entry, messages)
    addressed = entry.get("work_reply") is True
    root = canonical_data_root(ctx) if getattr(ctx, "drive_root", None) else None
    # The teller may have read the quoted place from a different canonical data
    # root than the recipient. Each forwarded row retains its source; the
    # envelope root is the fallback for older rows, not a new source for all of them.
    fallback_root = entry.get("relay_canonical_root") or root
    place_accounts = partial(owner_place_accounts, snapshots=entry.get("_place_accounts") or {})  # ``leave_unread``'s read
    delivered = set()
    for index, (row, quote) in enumerate(_quotes_by_row(entry)):
        source_root = row.get("_owner_source_root") or fallback_root
        # A held place row is not permanent authority: account revocation between
        # relay creation and delivery must prevent stale words from entering the
        # recipient's corpus or message frame.
        if not quotable_owner_row(row, source_root, accounts=place_accounts):
            continue
        retain_owner_message(ctx, row, accounts=place_accounts, source_root=source_root)
        address = owner_row_address(row)
        # Keep a submission's own card first, then a rebuilt card reference, a chat target or the accepted work preview.
        living = card_input(row, source_root)
        reading = living or carried_form_reading(row)
        answered, asker = answered_card_source(row, source_root)
        carried_answer = row.get("corpus_answer") or {}  # a rebuilt quote's card, rejoined by its address
        # The addressed letter is already admitted. Its optional Reply source must not wait behind progress.
        with acquisition_budget(0) if addressed else nullcontext():
            replied = (living.get("reply_to") or answered_card_reply(answered, asker)
                       or card_reference_view(row.get("_owner_corpus_card") or carried_answer.get("reply_to") or {})
                       or row.get("_owner_reply_target") or reply_target(source_root, row.get("reply_to"), with_source=addressed)
                       or accepted_work_card(row.get("reply_to")) or None)
        source = reading.get("source") or row_source(row, "owner_mailbox", source_root)
        teller = entry.get("source_task_id")
        author = reading.get("source_task_id") or asker or carried_answer.get("source_task_id")
        words = reading.get("content") if reading else input_text(row)
        # File-only quotes still have a corpus row; others keep their files on the held owner row until selected.
        files = origin_files({**row, "_owner_source_root": source_root}, root) if not str(owner_text(row)).strip() else None
        loop._record_owner_directive(ctx, source=source, content=words, msg_id=address, carried=not addressed,
                                     attachments=files,
                                     origin={"source_task_id": author or teller, "relayed_from_task_id": teller if author else None,
                                             "quiz_id": (answered or {}).get("quiz_id") or carried_answer.get("quiz_id"),
                                             "client_message_id": row.get("client_message_id"),
                                             "chat_id": str(_row_chat_id(row)), "ts": row.get("ts"), **owner_held_state.place_clock(row),
                                             **(accepted_answer_stamp(reading, retained=True) or accepted_answer_stamp(answered)),
                                             "mail_kind": verified_chat_mail_kind(row, source, living),
                                             "row_sha256": owner_row_identity(row)["row_sha256"],
                                             "relay_source_root": str(source_root) if source_root and str(source_root) != str(root) else ""},
                                     reply_to=replied)
        line = carried_quote_line(quote, address=address, input_source=recognized_speech(row) or source)
        with acquisition_budget(0) if addressed else nullcontext():
            cited = reply_source.append_reply_source(messages, ctx, replied, source_root, owner=True, quoted=row)
            body = _quote_body(row, line, living, source_root, cited=cited is not None)
        content = quote_content(ctx, entry, row, body)
        loop._append_or_merge_user_message(messages, content, slot=ctx, kind=OWNER_WORDS_KIND)
        owner_held_state.stamp_input(ctx, messages[-1], row, addressed=addressed, source=cited)
        if source == OWNER_PRESS:
            mark_press_arrival(ctx, messages[-1])
        delivered.add(index)  # the answer's restrictions now ride inside _quote_body's body, not a second message
        if addressed and ctx is not None:
            owner_held_state.record_reply_receipt(ctx, held_owner_messages(ctx).get(address), row, root, source_root)
    note = str(entry.get("text") or "")
    relay = entry["relay"]
    if addressed and delivered:
        loop._append_or_merge_user_message(messages,
            f"[Host: The owner addressed this work directly. Interpret their words in this work; "
            f"send the answer once in their source room with send_user_message(reply_to_relay={relay['relay_id']!r}). "
            "This input does not end the work or authorize a separate work by itself.]", slot=ctx)
    elif not addressed:
        head = note_head(entry.get("source_task_id"), entry.get("sender_origin"), f", relay {relay['relay_id']}" + (
            f", sent {entry['sent_at']} UTC" if entry.get("sent_at") else ""))
        loop._append_or_merge_user_message(messages, f"{head}\n{note}", slot=ctx)
    # The deferred ACK describes this injection, not a later account snapshot. In particular, revocation after
    # injection cannot erase a real read, while a row refused before it earns no read or return context.
    entry["_relay_delivery"] = retained_relay(entry, delivered)
    if addressed and entry["_relay_delivery"]:
        entry["_relay_delivery"]["work_reply"] = True
    if ctx is not None:
        relays = getattr(ctx, "_open_relays", None)
        if not isinstance(relays, dict):
            ctx._open_relays = relays = {}
        theirs = owner_held_state.ways_back([*_relay_quotes(relay), relay])
        back = entry["_relay_delivery"] if addressed else retained_relay(entry, delivered & theirs)
        if back and (theirs or addressed):
            relays[relay["relay_id"]] = copy.deepcopy(back)
        else:
            relays.pop(relay["relay_id"], None)
        persist_held_state(ctx)
    return []


def first_request_stamps(messages: list) -> dict:
    """Owner-word references and sources before the first assistant turn. Missing stamps attest no delivery."""
    stamps = {}
    for message in messages if isinstance(messages, list) else ():
        if not isinstance(message, dict) or message.get("role") == "assistant":
            break
        content = message.get("content")
        blocks = [content] if isinstance(content, str) else content if isinstance(content, list) else []
        for block in blocks:
            if isinstance(block, (str, dict)):
                stamps.update(stamped_sources(block.get("text") if isinstance(block, dict) else block))
    return stamps


def _stamp_parts(line: str) -> list[str]:
    """The parts of one owner-words stamp line as ``words_stamp`` prints it (``[… · owner · …]``); ``[]`` for any
    other line, a reply target's stamp among them. The one parser of a stamp for every reader of one. A row of the same
    set under a voice of its own (``CLOSED_STAMP``, ``SPEECH``) is read in that place, so its reference stays found."""
    line = line.strip()
    parts = line[1:-1].split(" · ") if line.startswith("[") and line.endswith("]") else []
    parts = ["owner" if index < 2 and part in (CLOSED_STAMP, UNKINDED_STAMP, *SPEECH.values()) else part for index, part in enumerate(parts)]
    return parts if "owner" in parts[:2] else []


def stamped_sources(text: Any) -> dict[str, str]:
    """``{reference: source}`` of every owner-words stamp in a rendered text (a review subject, a brief, a member's
    first request): the last part of each stamp line, whole, so one reference is never found inside a longer one,
    and the source part the stamp names before it (``room_message``, ``owner_mailbox of task …``)."""
    stamps: dict[str, str] = {}
    for line in str(text or "").split("\n"):
        if parts := _stamp_parts(line):
            stamps[parts[-1]] = parts[parts.index("owner") + 1] if len(parts) > 2 else ""
    return stamps


def stamped_refs(text: Any) -> set:
    """The reference tokens of every owner-words stamp in a rendered text (``stamped_sources``)."""
    return set(stamped_sources(text))


def _stamp_blocks(text: str) -> list[tuple[str, str]]:
    """``(time, words)`` under every owner-words stamp line of a rendered text: the stamp's time part (``""`` when
    undated) and the lines beneath it up to the next stamp line, as a row with no reference is told
    (``words_unseen_in``)."""
    blocks: list[tuple[str, list[str]]] = []
    for line in text.split("\n"):
        if parts := _stamp_parts(line):
            blocks.append(("" if parts[0] == "owner" else parts[0], []))
        elif blocks:
            blocks[-1][1].append(line)
    return [(when, "\n".join(lines).strip()) for when, lines in blocks]


def words_unseen_in(ctx: Any, text: Any) -> list[dict[str, Any]]:
    """My human's rows of this run's set (``work_words``; never a reply target, another author's words) whose
    identity a rendered ``text`` does not hold. Identity is the stamp's reference token, matched whole, under
    either reference the row has printed (``_earlier_refs``); a row with no reference is told by its words under
    a stamp with its time (``_stamp_blocks``: the words whole at the block's head, never a substring of the text).
    Never the whole stamp: a row's source, and a referenced row's date, may change for a reader that did see it.
    A text with no stamp at all (unreadable, or rendered without words) holds no row: every row is unseen."""
    from ouroboros.owner_words import REPLY_TARGET, _earlier_refs, named_parts, work_words

    rows = [row for row in work_words(ctx)[0] if row.get("source") != REPLY_TARGET]
    text = str(text or "")
    seen, earlier, blocks = stamped_refs(text), _earlier_refs(ctx), _stamp_blocks(text)

    def held(row: dict) -> bool:
        if row["ref"]:
            return row["ref"] in seen or earlier.get(row["ref"]) in seen
        words = row["text"].strip()
        return bool(words) and any(when == row["ts"] and (block == words or block.startswith(words + "\n"))
                                   for when, block in blocks)

    return named_parts([row for row in rows if not (seen and held(row))])


def inject_carried(ctx, entry: dict, messages: list) -> list:
    """The carried mode: each row is held by its address with the carriage fact beside it (persisted for a
    Continue) and shown once under the carried line, typed as my human's words; it enters no corpus, owes no
    reply, opens no return and prints no teller line. A row held under the same standing renders nothing (an
    addressed row is never downgraded by a context entry; a context row addressed since flips, and is shown); a row
    proved in the ordinary helper's first usable input renders no words, only the host fact when a context row
    is now addressed to this work. Until that input is pinned its view is not known: a draft may be rebuilt before
    it is sent, so the quote is delivered as a row of the transcript, which no rebuilding of the view replaces (a
    repeat beside the view's own copy is the cheaper error than a loss). The schedule alone decides which physical
    rows are subject to the copy choice. Later addressed files stage by saved hash. Returns addressed rows."""
    from ouroboros import context_input_selection, loop, reply_source
    from ouroboros.answer_facts import card_input, mark_press_arrival, row_source
    from ouroboros.delegate_documents import task_contract
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.owner_mailbox import passive_facts, passive_mail
    from ouroboros.owner_words import OWNER_PRESS, _chat_ref, owner_place_accounts, owner_row, task_governing_words
    from ouroboros.tool_access import canonical_data_root

    fact_of = entry["host_carried"]
    went = str(fact_of.get("went_to") or "")
    earlier_ref = str(fact_of.get("earlier_ref") or "")
    held = held_owner_messages(ctx) if ctx is not None else {}
    enrich = fact_of.get("enrich")
    metadata = getattr(ctx, "task_metadata", None) or {}
    birth = _field_rows(task_governing_words({"metadata": metadata})[0]) if enrich else {}
    session = getattr(ctx, "_configured_subagent_route_kind", "") == "agent_session"
    helper = metadata.get("delegation_role") == "subagent" and not session
    state = getattr(ctx, "_historical_author_inputs", None) or {}
    first = next(iter(state.get("anchors") or ()), {}) if state.get("task_id") == getattr(ctx, "task_id", None) else {}
    recovering = getattr(ctx, "_restore_accepted_owner_mail", False)
    restored = getattr(ctx, "_restored_owner_inputs", None)
    contract = task_contract(ctx)
    limited_attachments = "inherited_attachment_paths" in contract
    upper = metadata.get(owner_held_state.ATTACHMENT_SELECTION_UPPER)
    drive = getattr(ctx, "drive_root", None)
    attachment_root = canonical_data_root(ctx) if limited_attachments and drive else None
    seen_rows = {}
    if helper:
        # A saved pin retains the first accepted view; neither the current system message nor a draft not yet
        # sent can stand for it.
        seen_rows = first.get("helper_owner_rows") if first.get("position") == "first" and first.get("source_ref") and (
            first.get("status") == "captured" and first.get("physical_source_status") == "observed_projection") else None
        seen_rows = seen_rows if isinstance(seen_rows, dict) else {}
    elif session and limited_attachments:
        if not recovering:
            seen_rows = context_input_selection.helper_owner_rows_in_system(ctx, messages)
    elif not recovering:
        stamps = first_request_stamps(messages)
    addressed, addressed_here = [], owner_held_state.is_addressed(fact_of)
    accounts = partial(owner_place_accounts, snapshots=entry.get("_place_accounts") or {})
    for row, quote in _quotes_by_row(entry):
        source_root = row.get("_owner_source_root") or entry.get("relay_canonical_root") or attachment_root or drive
        if row_provenance(row) == "place" and not owner_row(row, source_root, accounts=accounts):
            continue  # a queued quote does not carry its former confirmation into this delivery
        source = quote.get("source") if isinstance(quote.get("source"), dict) else {}
        address = str(source.get("address") or "") or owner_row_address(row)
        prior = held.get(address)
        digest = owner_row_identity(row)["row_sha256"]
        same_prior = isinstance(prior, dict) and owner_row_identity(prior)["row_sha256"] == digest
        if enrich:
            if same_prior:
                if takes_source(prior, row.get("_owner_reply_target")):
                    prior["_owner_reply_target"] = copy.deepcopy(row["_owner_reply_target"])
            elif prior is None and (inherited := _inherited_selection(birth, address, row, earlier_ref=earlier_ref)):
                # The birth stamp keeps the words and their standing; this later row supplies only the missing source.
                carrier = inherited["carrier"]
                standing = carrier.removeprefix("went to ") if carrier.startswith("went to ") else ""
                if fact_of.get("delivery_unconfirmed"):
                    standing = standing.removesuffix(" (unconfirmed)")
                birth_ref = {"birth_ref": earlier_ref} if earlier_ref and inherited["ref"] == earlier_ref else {}
                held[address] = {**copy.deepcopy(row), "carried": {"went_to": standing, **birth_ref, **passive_facts(fact_of)}}
            continue
        retold = helper and same_prior and not went and (getattr(ctx, "_untold_carried", None) or {}).pop(address, False)  # once per address
        if isinstance(prior, dict) and (not helper or same_prior) and not (retold or recovering):
            if same_prior and takes_source(prior, row.get("_owner_reply_target")):
                prior["_owner_reply_target"] = copy.deepcopy(row["_owner_reply_target"])
            prior_fact = prior.get("carried")
            if went or (same_prior and owner_held_state.standing(prior) >= 2) or (
                    isinstance(prior_fact, dict) and not prior_fact.get("went_to") and not addressed_here) or (
                    not helper and not isinstance(prior_fact, dict)):
                continue  # the same standing, or addressed already: nothing more to show
        arrived = {**copy.deepcopy(row), "carried": {**fact_of, "from": str(entry.get("source_task_id") or ""),
                                                    "went_to": went, "at": str(entry.get("ts") or "")}}
        row = held[address] = prior if retold else owner_held_state.merge_row(prior, arrived)
        in_transcript = restored is not None and digest in restored
        if in_transcript:
            seen, from_context = True, not restored[digest]
        elif helper or (session and limited_attachments):
            standing = (context_input_selection.helper_owner_rows_in_system(ctx, messages) if retold else seen_rows).get(digest)
            seen, from_context = standing in ("context", "tree"), standing == "context"
        elif recovering:
            seen, from_context = False, False
        else:
            refs = {address, _chat_ref(row) if row.get("client_message_id") else "", earlier_ref}
            sources = [stamps[ref] for ref in refs - {""} if ref in stamps]
            seen, from_context = bool(sources), any(part.startswith(("room_message", "marked_message")) for part in sources)
        cited = (addressed_here and (not seen or from_context)  # the row its Reply answers, before its words or fact
                 and reply_source.append_carried_reply(messages, ctx, row, entry))
        after_cut = not limited_attachments or (  # None: its first occurrence is unreadable behind a held writer
            addressed_here and attachment_root is not None and row_attachments(row, source_root)
            and Path(source_root).resolve() == attachment_root
            and owner_held_state.files_after_cut(attachment_root, row, upper))
        copy_files = not passive_mail(entry) and after_cut is True
        if not seen:
            living = card_input(row, source_root)
            kind = living.get("source") or row_source(row, "")
            line = carried_quote_line(quote, address=address, fact=fact_of, input_source=recognized_speech(row) or kind)
            read, bounded = (row, True) if cited else reply_source.carried_passage(ctx, row, source_root)
            note = ""
            if limited_attachments and addressed_here and (files := row_attachments(row, source_root)):
                owner_held_state.show_files_decision(row, files, pending=after_cut is None)
                if not copy_files:
                    if after_cut is not None:  # the same receipt as the birth view, without annotating the held row
                        selected_birth_files(ctx.drive_root, ctx.task_id, [{"attachments": files}], contract, late_rows=set())
                    note = retained_attachments_note(files)
            body = _quote_body(read, line, living, source_root, cited=bounded, attachment_note=note)
            loop._append_or_merge_user_message(messages, quote_content(ctx, entry, row, body) if copy_files else body,
                                               slot=ctx, kind=OWNER_WORDS_KIND)
            owner_held_state.stamp_input(ctx, messages[-1], row, addressed=addressed_here, source=cited)
            if kind == OWNER_PRESS:
                mark_press_arrival(ctx, messages[-1])
        elif after_cut is None:  # its words stand in view; the first drain that reads the cut decides its files
            owner_held_state.show_files_decision(row, row_attachments(row, source_root), pending=True)
        elif ctx is not None and copy_files and row_attachments(row, source_root):
            stage_quoted(ctx, entry, row)  # its words stand in the first request; its bytes are on this drive
        if seen and (not addressed_here or not from_context):
            continue  # shown at birth under the standing it has now: nothing more
        if seen:
            location = "context" if in_transcript else "starting words"
            loop._append_or_merge_user_message(
                messages, f"[Host fact: the row {address} in your {location} was addressed to this work]", slot=ctx)
            owner_held_state.stamp_input(ctx, messages[-1], row, addressed=True, source=cited)
        if addressed_here:
            addressed.append(address)
    if ctx is not None:
        persist_held_state(ctx)
    return addressed


def task_words_text(drive_root: Any, task: dict, *, audience: str = "child", indent: str = "",
                    stage: bool = False, marks: Any = None, source_metadata: dict | None = None,
                    rendered: list | None = None) -> str:
    """A task's set rendered from its record at its start (a helper's birth), ``owner_words``'s set in its rendering:
    the field it was scheduled with and the rows its record holds, then the live rows of its room, read once here, and
    the lines of what the room's read or the tree (``tree_gaps``) could not tell; without ``drive_root`` the record alone.
    ``stage`` (a birth): eligible files are staged on the task's own drive, named by path, as its copy choice allows.
    ``marks``: the acting marks the caller's capture holds, so the marked rows are cut from them (``_live_words``).
    ``rendered`` receives the rows this rendering printed, as ``project_rows`` takes them: a brief of the same request
    points at a body one of them prints (``main_context_authority.project_main_task_authority``); never stored."""
    from ouroboros.owner_words import (_deduped, _held_place_status, _held_words, _live_words, _mapping, _room_of,
                                       owner_place_accounts, render_owner_words, render_schedule_text,
                                       task_governing_words, task_schedule_items, tree_gaps)
    from ouroboros.delegated_owner_projection import WORK_ORDER_PROJECTION, project_rows, with_card_facts

    record = _mapping(task)
    meta = _mapping(record.get("metadata"))
    task_id = str(record.get("id") or record.get("task_id") or "")
    root_id = str(record.get("root_task_id") or meta.get("root_task_id") or "")
    addressed = source_metadata is not None
    held = _mapping(record.get("held_owner_messages") or meta.get("held_owner_messages"))
    accounts = partial(owner_place_accounts, snapshots={})
    gaps, judged = [], [] if drive_root is None else [*_held_place_status(held, drive_root, accounts, meta, record.get("origin_message_ref"))]
    rows, absent = task_governing_words(record, addressed=addressed, unconfirmed={found[0] for found in judged if not found[2]})
    if drive_root is not None:
        room = _room_of(drive_root, task_id, record.get("parent_task_id") or meta.get("parent_task_id"), root_id)
        live, gaps = _live_words(drive_root, room, accounts, marks, addressed=addressed, brief=True)
        base = [*(row for context in (False, True) for row in _held_words(
            held, drive_root, task_id, context=context, accounts=accounts, read=True, addressed=addressed)), *live]
        # A displaced source row that is also a held, room, origin or marked row here keeps that category's files,
        # copied as before. A row that names its physical row answers only to that exact row here, files or none: a
        # matching reference, a retained origin without a digest included, is no proof of it. Only a by-value row
        # that names no physical row is told by its reference, as before.
        files = {key: twin["attachments"] for twin in base if twin.get("attachments")
                 for key in (("row", twin.get("row_sha256")), ("ref", twin["ref"])) if key[1]}
        for row in rows:
            twin = files.get(("row", row["row_sha256"]) if row.get("row_sha256") else ("ref", row["ref"]))
            if twin and any(str(ref.get("staged") or "").startswith(NOT_GIVEN) for ref in row.get("attachments") or []):
                row["attachments"] = [dict(ref) for ref in twin]
        rows = [*rows, *base]
        if addressed:
            # Keep only a digest that its rendered row brought in, not a digest
            # another row can donate when a legacy reference coalesces by value.
            for row in rows:
                if row.get("row_sha256"):
                    row["_capture_row_sha256"] = row["row_sha256"]
        contract = _mapping(record.get("task_contract")) or _mapping(meta.get("task_contract"))
        selection = stage and "inherited_attachment_paths" in contract
        upper_field = owner_held_state.ATTACHMENT_SELECTION_UPPER
        upper = record.get(upper_field, meta.get(upper_field))
        # Check standing before deduplication: the first carrier may be passive even for a row read in this room.
        late_rows = {digest for row in rows if (digest := row.get("row_sha256")) and row.get("attachments")
                     and not row["carrier"].startswith("went to ") and owner_held_state.attachment_source_after_cut(
                         drive_root, row.get("address") or _words_identity(row), upper, digest=digest)
                     } if selection else set()
        rows = _deduped(rows, addressed=addressed)
        if stage and task_id:
            from supervisor.queue_timeouts import _task_drive_for_task

            drive = (record.get("child_drive_root") or record.get("drive_root") or meta.get("child_drive_root")
                     or _task_drive_for_task(dict(record), task_id, canonical=drive_root))
            fresh = selected_birth_files(drive, task_id, rows, contract, late_rows=late_rows) if selection else rows
            stage_birth_files(drive_root, drive, task_id, fresh)
    compressed = audience == "child" and (record.get(WORK_ORDER_PROJECTION) is True or meta.get(WORK_ORDER_PROJECTION) is True)
    rows = with_card_facts(rows, drive_root) if compressed else rows  # an answered card closes with what its answer's frame gives
    shown = project_rows(rows) if compressed else rows
    if rendered is not None:
        rendered[:] = rows
    gaps = [*gaps, *tree_gaps(record, rows, judged).values()]
    words = render_owner_words(shown, absent, audience=audience, root_task_id=root_id, indent=indent, gaps=gaps)
    items = task_schedule_items(record)
    if source_metadata is not None:
        # Observe the very rows being rendered, never re-read their current stores
        # or copy their words/attachments into the diagnostic map. Only a row read
        # from this work's own room names its showing room; a held, marked or carried
        # address keeps where it was written, which is navigation, not a reader.
        source_metadata.update(rows=[{**{key: row[key] for key in (
            "ref", "address", "room_id", "origin_ref", "source", "carrier", "task_id", "ts", "author") if key in row},
            **({"row_sha256": row["_capture_row_sha256"]} if row["text"] == shown[i]["text"] and row.get("_capture_row_sha256") else {})}
            for i, row in enumerate(rows)],
            gaps=list(gaps), absence=absent, schedules=[{key: item[key] for key in (
                "source", "schedule_id", "field", "supplier", "supplier_task_id", "supplied_at") if key in item} for item in items])
    schedule = render_schedule_text(items, audience=audience, indent=indent)
    return "\n\n".join(part for part in (words, schedule) if part)


def select_return(ctx, relay_id: str) -> tuple[dict, str]:
    if not owner_held_state.settle_seed(ctx):  # don't use an inherited address the unreadable record may have closed
        return {}, "RELAY_RETURN_UNRESOLVED: this start's own record could not be read; no return address is confirmed"
    relays = getattr(ctx, "_open_relays", None) or {}
    if relay_id and relay_id in relays:
        return relays[relay_id], ""
    if not relay_id and len(relays) == 1:
        return next(iter(relays.values())), ""
    return {}, "RELAY_RETURN_UNRESOLVED: a work's note is answered with tell_task; my human's words from a place, in this work's own room; open relay ids: " + json.dumps(list(relays), ensure_ascii=False)


def quoted_receipt_sources(root, relay: dict) -> dict:
    """Each quoted source, once in the store that owns it. Resolve old addressless quotes in one batch per store."""
    from ouroboros.dialogue_store import annotation_sources

    found, weak = {}, {}
    for quote in _relay_quotes(relay):
        source = quote.get("source") or {}
        if source.get("client_message_id"):  # a source that names no room stays unplaced (None), never Main by guess
            room = None if source.get("chat_id") is None else int(source["chat_id"])
            address = quote_receipt_address(source, quote.get("owner_row") or {})
            source_root = relay.get("_owner_source_roots", {}).get(address) or root
            message = source["client_message_id"]
            found.setdefault((room, message, address, source_root), quote)
            if room is not None and not address:
                weak.setdefault(source_root, set()).add(message)
    resolved = {}
    for store, ids in weak.items():
        try:
            resolved[store] = annotation_sources(store, ids)
        except (OSError, StoreError):
            pass
    placed = {}
    for (room, message, address, store), quote in found.items():
        if not address and (identity := resolved.get(store, {}).get((room, message))):
            address = identity[1]
        placed.setdefault((room, message, address, store), quote)
    return placed


def acknowledge_relay(root, target: str, entry: dict) -> None:
    """Called only after the mailbox's durable content acknowledgement."""
    from ouroboros.project_dialogue import append_chat_annotation
    relay = entry["_relay_delivery"] if "_relay_delivery" in entry else retained_relay(entry)
    sources = quoted_receipt_sources(root, relay)
    facts = relay_target_facts(root, target) if sources else {}
    for room, message_id, address, source_root in sources:
        append_chat_annotation(source_root, message_id, action="steer_task", target=target, status="read",
                               source_chat_id=room, source_row_address=address, routing_token=entry["relay"]["relay_id"],
                               **facts)


def work_display_name(task) -> str:
    """The work's name as the UI shows it (room_work.js: its suggested name, then its title); never its id or its text."""
    return str((task or {}).get("suggested_name") or (task or {}).get("title") or "").strip()


def relay_target_facts(root, target: str, task=None) -> dict:
    from ouroboros.projects_registry import project_chat_for_task, list_reserved_projects
    from ouroboros.task_results import load_task_result
    task = task or load_task_result(root, target) or {}
    chat_id = project_chat_for_task(root, target, strict=True) or task.get("chat_id", 1)  # unreadable now: raises
    project = next((p for p in list_reserved_projects(root) if p["chat_id"] == chat_id), {})
    name = work_display_name(task)  # never the work's text or id: a nameless work is the receipt's `the work`
    return {"project_id": str(project.get("id") or ""), "project_name": str(project.get("name") or ("Main" if chat_id else "Hidden")),
            "project_chat_id": int(chat_id), "target_task_ids": [target], "target_titles": [name] if name else []}


def publish_relay_ack(root, target: str, relay: dict, bridge) -> None:
    """The receiver's saved ACK updates the same source annotation live, with the row as saved (#968),
    never a second read of the work. A read row the sidecar could not take still goes out from the
    work's facts, as before: the mailbox ACK is the authority. Each quoted message reads its own room's row and its
    ACK goes to that room; a quote that names no room has no known addressee, so it is sent none."""
    if bridge is None:
        return
    from ouroboros.chat_annotations import ROUTING_RECEIPT_FIELDS, placed_token_receipts
    quotes = quoted_receipt_sources(root, relay)
    stores, receipts = {}, {}
    for room, message_id, address, store in quotes:
        if room is not None:
            stores.setdefault(store, set()).add(message_id)
    for store, ids in stores.items():
        try:
            receipts[store] = placed_token_receipts(store, ids, relay["relay_id"])
        except OSError:  # the durable mailbox ACK still stands if its annotation cannot be read
            pass
    for room, message_id, address, source_root in quotes:
        if room is None:
            continue
        saved = receipts.get(source_root, {}).get((room, message_id, address), {})
        fields = ({key: saved[key] for key in ROUTING_RECEIPT_FIELDS if key in saved} if saved.get("status") == "read"
                  else {"action": "steer_task", "target": target, "status": "read",
                        "routing_token": relay["relay_id"], **relay_target_facts(root, target)})
        if address:
            fields["source_row_address"] = address
        bridge.send_routing_ack(room, client_message_id=message_id, **fields)


def publish_relay(root, target: str, entry: dict, bridge, task=None) -> None:
    """One target chat row, even after an append-before-receipt crash. The delivery is the quoted rows' receipt: they
    ride on down the target's tree at once (``carry_relay_at_receipt``). A program turn's note reaches the app alone."""
    if entry.get("owner_rows") and not entry.get("host_carried"):
        carry_relay_at_receipt(root, target, entry)
    from supervisor.message_ingress import _INGRESS_LOCK
    from supervisor.message_bus import log_chat
    from ouroboros import dialogue_store, task_results
    from ouroboros.chat_references import program_turn, projection_fields
    from ouroboros.contracts.chat_id_policy import is_a2a_chat_id
    from ouroboros.note_signature import card_sender
    task = task or task_results.load_task_result(root, target) or {}
    facts = relay_target_facts(root, target, task)
    with _INGRESS_LOCK:
        # The saved row of this relay id, by its indexed client id: an append-before-receipt crash
        # finds it here (a relay saved before the upgrade, once its archive segment is imported).
        stored = next((dict(found.row) for found in dialogue_store.rows_by_client_id(root, entry["msg_id"])
                       if found.row.get("type") == KIND_RELAY), None)
        if stored is None:
            # The saved row also names the room the note came from and the work it was written for, by the name
            # the UI showed then (the mailbox entry keeps its identity bytes; Main's note card reads the receiver
            # from it, and says `this work` for a work without a readable name).
            sender = card_sender(root, str(entry.get("source_task_id") or ""), entry.get("sender_origin"))
            title = work_display_name(task)
            receiver = {"task_id": target, **({"title": title} if title else {})}
            stored = log_chat("out", facts["project_chat_id"], 0, entry["text"], ts=entry["ts"],
                              task_id=target, record_type=KIND_RELAY, client_message_id=entry["msg_id"],
                              message_meta={"relay": {**entry["relay"], **({"sender": sender} if sender else {}),
                                                      "target": receiver}},
                              drive_root=root, require_write=True)
    if bridge is not None and stored["chat_id"] and not is_a2a_chat_id(stored["chat_id"]):  # a caller there waits for its answer
        local = program_turn(root, str(entry.get("source_task_id") or ""))  # the teller's; never a connector
        try:
            bridge.send_message(stored["chat_id"], stored["text"], task_id=target, ts=stored["ts"],
                                system_type=KIND_RELAY, **({"local_only": True} if local else {}),
                                progress_meta={"kind": KIND_RELAY, **projection_fields(stored)})
        except Exception:
            logging.getLogger(__name__).warning("Relay %s saved; live publication failed", entry["msg_id"], exc_info=True)


# --- carriage: my human's rows reach every live member of the tree -------------------------------------------

def _words_identity(row: dict) -> Any:
    """The physical address when known, else the reference the earlier carrier printed."""
    from ouroboros.project_dialogue import _text_sha256
    if row.get("row_sha256") and row["ref"].startswith("chat "):
        room = row["ref"][5:].partition(" / ")[0]
        return format_address({"chat_id": room, "ts": row["ts"], "row_sha256": row["row_sha256"]})
    return row["ref"] or ("words", _text_sha256(row["text"]), str(row.get("ts") or ""))


def _member_identity(row: dict) -> tuple[str, str]:
    """An exact physical identity, or a legacy by-value row (never a physical row's alias). A writer's kind shown beside
    a row (``mail_kind``), its delivery clocks, an input's shared body (``COPY_EVENT``) and its reply facts are no part
    of it: a field written before rows carried these facts keeps its identity's bytes."""
    from ouroboros.delegated_owner_projection import COPY_EVENT, COPY_WORDS, REPLY_FACTS, WORK_CARD_REPLY
    from ouroboros.owner_source import WORD_CLOCK_FIELDS
    from ouroboros.project_dialogue import _text_sha256

    digest = row.get("row_sha256")
    if isinstance(digest, str) and _FULL_DIGEST.fullmatch(digest):
        return "row_sha256", digest
    by_value = {key: value for key, value in row.items()
                if key not in ("mail_kind", COPY_EVENT, COPY_WORDS, *REPLY_FACTS, WORK_CARD_REPLY, *WORD_CLOCK_FIELDS)}
    return "governing_word", _text_sha256(json.dumps(by_value, sort_keys=True, ensure_ascii=False))


def _field_rows(rows: list) -> dict:
    from ouroboros.owner_words import REPLY_TARGET

    field = {}
    for row in rows:
        if row["source"] != REPLY_TARGET:
            identity = _member_identity(row)
            field[identity] = row
            if identity[0] != "row_sha256":
                field[_words_identity(row)] = row
    return field


def _inherited_selection(field: dict, address: str, row: dict, *, earlier_ref: str = "") -> dict:
    """The birth-time citation a later source can complete, only for that same owner row and selection: an exact
    physical row's by its digest, else the legacy lookup by the reference its carrier printed, then the earlier one."""
    from ouroboros.chat_references import has_source
    from ouroboros.delegated_owner_projection import same_passage
    from ouroboros.owner_words import _carrier_ref

    inherited = (field.get(("row_sha256", owner_row_identity(row)["row_sha256"]))  # a field's rows are never empty
                 or field.get(_carrier_ref(row, canonical=address)) or field.get(earlier_ref) or {})
    citation = inherited.get("reply_citation") or {}
    target = row.get("_owner_reply_target")
    if (has_source(target) and citation.get("reply_view") == "unread" and citation.get("excerpt")
            and inherited.get("text") == owner_text(row) and same_passage(citation, target)):
        return inherited
    return {}


def _pristine_form(ctx, row: dict, targets: dict | None = None) -> tuple:
    """``(address, chat row)`` for a row of the set this run holds no chat row for (a direct turn's input): its
    words, time, room and client id as the corpus recorded them, in the shape a quote is built from. These bytes are
    the quote's address (``row_address``), which earlier work holds the row under: an answer's card body rides only where
    its field kept it. A field with the recorded kind (``form``, including unknown) or ``entered_fields`` can carry
    form facts even without that body, including an empty ``{}`` or ``[]``. An earlier field omits empty facts and does
    not create a missing reply body: its stored reading keeps the same address. Known submission facts left out by
    that older representation ride beside the row as a passive card reference, never in its hashed answer. A whole
    message the row replies to (``REPLY_ADDRESS``) rides beside it too, by that address with its body where this set
    holds one: what it answers, never part of its address nor any authority."""
    from ouroboros.answer_facts import REBUILT_ANSWER_STAMP, accepted_answer_stamp, card_reference
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.delegated_owner_projection import REPLY_ADDRESS, WORK_CARD_REPLY, _carried_selection, _reply_body_key

    ref, client = str(row.get("ref") or ""), ""
    chat_id = _row_chat_id({"chat_id": getattr(ctx, "current_chat_id", None)})
    if ref.startswith("chat "):
        head, _sep, client = ref[5:].partition(" / ")
        chat_id = int(head) if head.strip().isdigit() else chat_id
    elif ref.startswith("message "):
        client = ref[8:]
    pristine = {"direction": "in", "chat_id": chat_id, "ts": str(row.get("ts") or ""), "text": row["text"],
                **({"client_message_id": client} if client else {}),
                **({"attachments": copy.deepcopy(row["attachments"])} if row.get("attachments") else {})}
    if selection := _carried_selection(citation := row.get("reply_citation"), targets or {}, attachments=True):
        pristine["reply_to"] = {**selection, "author_label": selection["author"],
                                **({"role": citation["role"]} if citation.get("role") else {})}
    elif (card := row.get(WORK_CARD_REPLY)) and "answer_input" not in row:
        pristine["_owner_reply_target"] = card  # the accepted reference is not a byte of the rebuilt owner row
    elif (whole := row.get(REPLY_ADDRESS)) and "answer_input" not in row:
        body = (targets or {}).get(_reply_body_key(whole)) or {}
        pristine["_owner_reply_target"] = peer_reply.restored_target(whole, copy.deepcopy(body))
    if "answer_input" in row or row["source"] in ("owner_press", "owner_card_input", "owner_forward"):
        fact = row.get("answer_input") or {}
        address = fact.get("reply_address")
        target = (targets or {}).get(_reply_body_key(address)) or {}
        answer = {"source": row["source"], **{k: fact[k] for k in ("source_task_id", "quiz_id") if fact.get(k)}}
        typed = "form" in fact or "entered_fields" in fact
        fields = ("card_id", "pressed_label", "submitted_values", "entered_fields", "form")
        if target or address and typed:
            answer["reply_to"] = {"address": address,
                                  **({"author": target.get("author"), "text": target["text"]} if target else {}),
                                  **{k: fact[k] for k in fields if k in fact and (typed or fact[k])}}
        if not typed and (fact.get("card_id") or "submitted_values" in fact) and any(
                k in fact and k not in answer.get("reply_to", {}) for k in fields):
            if card := card_reference(fact, target):
                pristine["_owner_corpus_card"] = card  # known values, no added provenance of entered text
        if row["source"] == "owner_press" and "shown" not in fact:
            answer["rendered"] = True  # an older inherited field holds only the host's account
        pristine.update(text=fact.get("shown", row["text"]), corpus_answer=answer)
        if stamp := accepted_answer_stamp(row, retained=True):
            pristine[REBUILT_ANSWER_STAMP] = stamp
    return owner_row_address(pristine), pristine


def _rows_to_carry(ctx, root, refused=None) -> list:
    """``(identities, address, quote, went_to, earlier ref, passive fact)`` of tree and held context rows, excluding
    targets alone and context kept by the root alone. Carriage comes from ``member_carriage``; quotes use the held row
    (or a Place opening confirmed only now) without carriage or its recorded form. Identities are physical digests, else
    current and earlier addresses/refs. Copy events name shared words (``started_words``); rebuilt whole-Reply proofs
    stay outside the raw row. ``refused`` takes why a Place row could not be judged."""
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE, _reply_bodies, _reply_body_key, copy_facts
    from ouroboros.owner_mailbox import member_carriage
    from ouroboros.owner_words import REPLY_TARGET, _carrier_ref, _deduped, _earlier_refs, _held_place_status, _held_words, _tree_words

    held, opening = held_owner_messages(ctx), getattr(ctx, "_unheld_place_opening", None)
    by_ref, by_hash, passive, known = {}, {}, set(), {**({owner_row_address(opening): opening} if opening else {}), **held}
    for key, value in known.items():
        if isinstance(value, dict):
            fact = value.get("carried") if isinstance(value.get("carried"), dict) else {}
            canonical = _carrier_ref(value, canonical=key)
            if (carriage := member_carriage(fact)) is None:
                passive.update({canonical, key, ("row_sha256", owner_row_identity(value)["row_sha256"])})
                continue  # an observer's root-only copy does not become its tree's mail
            source, quiet = (str(key), _uncarried(value), carriage[0]), carriage[1]
            birth_ref = fact.get("birth_ref")
            by_hash[owner_row_identity(value)["row_sha256"]] = (*source, birth_ref, canonical, quiet)
            by_ref[canonical] = None if canonical in by_ref else (*source, "", quiet)
            if birth_ref:
                by_ref[birth_ref] = None if birth_ref in by_ref else (*source, canonical, quiet)
    rows, _root, accounts = _tree_words(ctx)
    if refused is not None:
        refused += [why for *_, why in _held_place_status(known, root, accounts, None, None) if why]
    rows = _deduped(rows + _held_words(held, root, str(ctx.task_id), context=True, accounts=accounts))
    targets = _reply_bodies(rows)
    earlier, carried = _earlier_refs(ctx), []
    for row in rows:
        if row["source"] == REPLY_TARGET or row["ref"] in passive or (identity := _member_identity(row)) in passive:
            continue
        if identity[0] == "row_sha256":
            source = by_hash.get(identity[1])
            if source is None:
                continue  # the carried field holds its words, but a physical quote needs its original
            address, pristine, went, birth_ref, canonical, quiet = source
            promoted = canonical if birth_ref and row["ref"] == birth_ref else ""
        elif source := by_ref.get(row["ref"]):
            address, pristine, went, promoted, quiet = source
        else:
            address, pristine = _pristine_form(ctx, row, targets)
            pristine["_owner_corpus_rebuilt"] = True  # words and card facts, not a recorded chat row
            if copied := copy_facts(row):
                pristine["_owner_corpus_copy"] = copied  # presentation only, no part of its address
            went, promoted, quiet = "", "", {}
        pristine = _with_captured_reply(pristine, row.get("reply_citation"), targets)
        before = row["ref"] if promoted else earlier.get(row["ref"], "")
        identities = {identity}
        if identity[0] != "row_sha256":
            identities.update({_words_identity(row), address, before, promoted} - {""})
        quote = owner_quote(root, pristine, address=address)
        if pristine.get("_owner_corpus_rebuilt") and (target := pristine.get("_owner_reply_target")):
            if proof := targets.get(_reply_body_key(target["address"]), {}).get(AUTHORED_SOURCE):
                quote[AUTHORED_SOURCE] = proof
        carried.append((identities, address, quote, went, before, quiet))
    return carried


def _carry_to_member(root, drive, task_id: str, member: dict, rows: list, teller: str) -> None:
    """One ``host_carried`` entry per missing row: addressed ``carry:<address>`` also covers context
    ``carry-context:<address>``. An unconfirmed Project copy (even at birth) does not cover a later addressed
    entry; a historical passive Reply inherited at birth still counts as held. An exact selected passage's source
    can complete a held row once (``carry-source:<address>``)."""
    from ouroboros.chat_references import has_source
    from ouroboros.owner_mailbox import _mailbox_path, iter_mail_records
    from ouroboros.owner_words import task_governing_words

    field = _field_rows(task_governing_words(member)[0])
    ids = {}
    for parsed in iter_mail_records(_mailbox_path(Path(drive), task_id)):
        key = str(parsed.get("msg_id") or "")
        ids[key] = ids.get(key, False) or any(
            isinstance(row, dict) and has_source(row.get("_owner_reply_target")) for row in parsed.get("owner_rows") or [])
    for identities, address, quote, went, before, quiet in rows:
        carried, context, source = (f"relay:{kind}:{address}:{task_id}" for kind in ("carry", "carry-context", "carry-source"))
        inherited = [field[key]["carrier"] for key in identities & field.keys()]
        held = carried in ids or bool(went and context in ids) or (before.startswith("msg ") and before in field) or any(
            went or quiet or not (carrier.startswith("went to ") and carrier.endswith(" (unconfirmed)"))
            for carrier in inherited)
        # Only the source moves, never the standing or the words; birth citations need no earlier mail.
        row, cited = quote["owner_row"], (quote["owner_row"].get("_owner_reply_target") or {}).get("excerpt")
        enrich = bool(held and source not in ids and cited and has_source(row.get("_owner_reply_target"))
                      and (not (ids.get(carried) or ids.get(context)) if carried in ids or context in ids
                           else _inherited_selection(field, address, row, earlier_ref=before)))
        if held and not enrich:
            continue
        relay_id = "carry-source" if enrich else "carry-context" if went else "carry"
        write_relay(drive, task_id, relay_id=f"{relay_id}:{address}", note="",
                    quotes=[quote], chat_id=int(quote["source"]["chat_id"]), teller_task_id=teller,
                    canonical_root=root, host_carried={"went_to": went, **({"earlier_ref": before} if before else {}),
                                                       **({"enrich": True} if enrich else {}), **quiet})


def carry_to_members(ctx, *, delivered: bool) -> None:
    """Reconcile my human's rows with every live member below this run at the end of a drain, the catch-up of the
    host's carriage at receipt (``carry_at_receipt``): the tree's members for a root, the direct children for a
    helper; a member whose record and mailbox hold a row under none of its references gets it once
    (``_carry_to_member``), teller the tree's root, so two drains, and the host before them, write identical bytes.
    No delivery state: the only memory is a skip memo. A helper's quiet drain (nothing delivered, no helper
    scheduled since its last pass, nothing failed, not the attempt's first) reads no member; a root's drain reads
    its census and skips the members' reads when the live set is unchanged and the drain was quiet. A write that fails
    for one member stops no other; the next drain, also after a refused read, writes what is missing, exactly once."""
    if ctx is None or not getattr(ctx, "drive_root", None) or not getattr(ctx, "task_id", ""):
        return
    metadata = getattr(ctx, "task_metadata", None) or {}
    task_id, helper = str(ctx.task_id), metadata.get("delegation_role") == "subagent"
    memo = getattr(ctx, "_carriage_memo", None)
    if not isinstance(memo, dict):  # ``attempt`` starts as no attempt's value: the attempt's first pass is due
        memo = ctx._carriage_memo = {"attempt": (), "members": None, "failed": False, "scheduled": 0}
    scheduled, attempt = len(getattr(ctx, "_last_scheduled_subagents", None) or []), getattr(ctx, "task_attempt", None)
    due = delivered or memo["failed"] or memo["attempt"] != attempt or scheduled != memo["scheduled"]
    if helper and not due:
        return
    from ouroboros.task_status import FINAL_STATUSES, find_child_tasks
    from ouroboros.tool_access import canonical_data_root
    from supervisor.queue_timeouts import _task_drive_for_task

    root, failed = canonical_data_root(ctx), []  # why the next drain must repeat this pass
    memo.update(attempt=attempt, scheduled=scheduled)
    try:
        census = (find_child_tasks(root, parent_task_id=task_id, scope="direct", materialize_artifacts=False) if helper
                  else find_child_tasks(root, root_task_id=str(metadata.get("root_task_id") or task_id),
                                        exclude_task_id=task_id, materialize_artifacts=False))
        live = {str(row.get("task_id") or ""): row for row in census
                if str(row.get("task_id") or "") and str(row.get("status") or "") not in FINAL_STATUSES}
        rows = _rows_to_carry(ctx, root, failed) if live and (due or set(live) != memo["members"]) else []
        if not rows:
            memo.update(members=set(live), failed=bool(failed))
            return
    except Exception:
        log.warning("Carriage: the members of %s could not be read; the next drain reads them", task_id, exc_info=True)
        memo["failed"] = True
        return
    for tid, member in live.items():
        try:
            _carry_to_member(root, _task_drive_for_task(member, tid, canonical=root), tid, member, rows,
                             str(metadata.get("root_task_id") or task_id))
        except Exception:
            log.warning("Carriage to member %s of %s failed; the next drain writes it", tid, task_id, exc_info=True)
            failed.append(tid)
    memo.update(members=set(live), failed=bool(failed))


def carry_at_receipt(drive_root, work_id: str, quotes: list, *, went_to: str = "", tree: str = "", quiet=None) -> Any:
    """At receipt (inv. 26), outside every turn and seat, mail the work's held quotes to live members but not the
    work itself; its logical ``tree`` (default: the work) is the teller, as in drain catch-up. Ordinary carriage wakes
    sleeping members and frames into the tree's open sessions (``place_at_receipt``); ``quiet`` leaves passive mail
    for the next drain and sends no frame. ``went_to`` names where context went. The work's drain and the starters'
    round tops catch up any failed member writes or placements. Returns the placement thread or None."""
    from ouroboros.delegate_interactions import place_at_receipt
    from ouroboros.owner_words import _chat_ref
    from ouroboros.task_status import FINAL_STATUSES, find_child_tasks
    from supervisor.queue_timeouts import _task_drive_for_task

    tree = tree or work_id
    rows = [({address, ("row_sha256", owner_row_identity(quote["owner_row"])["row_sha256"]),
              _chat_ref(quote["owner_row"]) if quote["owner_row"].get("client_message_id") else ""} - {""},
             address, quote, went_to, "", quiet or {})
            for quote in quotes for address in [quote["source"]["address"]]]
    try:
        census = find_child_tasks(drive_root, root_task_id=tree, exclude_task_id=work_id, materialize_artifacts=False)
    except Exception:
        log.warning("Carriage at receipt: the members of %s could not be read; its drain carries", tree, exc_info=True)
        census = []
    for member in census:
        tid = str(member.get("task_id") or "")
        if tid and str(member.get("status") or "") not in FINAL_STATUSES:
            try:
                _carry_to_member(drive_root, _task_drive_for_task(member, tid, canonical=drive_root), tid, member, rows, tree)
            except Exception:
                log.warning("Carriage at receipt to %s of %s failed; the next drain writes it", tid, tree, exc_info=True)
    return place_at_receipt(drive_root, tree, rows) if rows and not quiet else None


def _delivery_source(root, client_message_id: str, *, source_ref=None, rooms=None, accepted_row=None):
    """Reuse the row verified by ingress only for its exact reference and writing room."""
    from ouroboros.project_dialogue import owner_message_ref_is_valid, resolve_owner_message_source, unique_inbound_message

    try:
        if source_ref is None:
            return unique_inbound_message(root, rooms, client_message_id)
        if (owner_message_ref_is_valid(source_ref) and source_ref["client_message_id"] == client_message_id
                and (rooms is None or source_ref["chat_id"] in rooms)):
            return (accepted_row if accepted_row and owner_row_source(accepted_row)[0] == source_ref
                    else resolve_owner_message_source(root, source_ref))
    except (OSError, StoreError):
        log.debug("Owner delivery source %s unavailable", client_message_id, exc_info=True)
    return None  # an explicit source that cannot resolve is never replaced by a different row


def carry_held_at_receipt(drive_root, work_id: str, row, *, reply=None, tree: str = "") -> Any:
    """``carry_at_receipt`` of my human's quotable ``row`` (or a callable reading it) quoted as the work that received it
    will hold it (``retain_owner_message``: beside its source root), with a replied passage's source (``captured_selection``;
    ``reply``: the reference as delivery carried it, holding that source as acceptance captured it, so members name it
    whole when history cannot be read). An unquotable row carries nothing and logs nothing; a failure (the row's read,
    its quote, a session's placement) is logged, the delivery stands and the work's drain carries."""
    try:
        row = row() if callable(row) else row
        if not quotable_owner_row(row, drive_root):
            return None
        held = {**row, "_owner_source_root": str(Path(drive_root).resolve(strict=False))}
        if selection := captured_selection(drive_root, row, reply):
            held["_owner_reply_target"] = selection
        quote = owner_quote(drive_root, held, address=owner_row_address(row))
        return carry_at_receipt(drive_root, work_id, [quote], tree=tree)
    except Exception:
        logging.getLogger(__name__).warning("Carriage at receipt for %s failed; its drain carries", work_id, exc_info=True)


def carry_row_at_receipt(drive_root, work_id: str, chat_id: int, client_message_id: str, reply=None, *,
                         source_ref=None, accepted_row=None) -> Any:
    """``carry_held_at_receipt`` of the accepted chat row the room delivered to ``work_id`` (``server_owner_routing``)."""
    return carry_held_at_receipt(drive_root, work_id, lambda: _delivery_source(
        drive_root, client_message_id, source_ref=source_ref, rooms={chat_id}, accepted_row=accepted_row), reply=reply)


def carry_relay_at_receipt(root, target: str, entry: dict) -> Any:
    """``carry_at_receipt`` of a relay's quoted rows still quotable now (a teller's ``tell_task``), each quoted as
    the target's drain will hold it (``inject_relay``: beside the root it was read from)."""
    from ouroboros.owner_words import owner_place_accounts

    quotes, accounts = [], partial(owner_place_accounts, snapshots={})
    try:
        for row, _quote in _quotes_by_row(entry):
            source_root = row.get("_owner_source_root") or entry.get("relay_canonical_root") or root
            if quotable_owner_row(row, source_root, accounts=accounts):
                held = {**copy.deepcopy(row), "_owner_source_root": str(source_root)}
                quotes.append(owner_quote(root, held, address=owner_row_address(row)))
    except Exception:
        logging.getLogger(__name__).warning("Carriage at receipt: relay rows to %s unreadable", target, exc_info=True)
        return None
    return carry_at_receipt(root, target, quotes) if quotes else None


def carry_room_context(drive_root, chat_id: int, client_message_id: str, roots: list, went_to: str,
                       reply=None, *, source_ref=None, delivery_unconfirmed=False, accepted_row=None) -> None:
    """After Project routing, carry the accepted row to the other live roots (``addressable_roots``) and their trees.
    ``went_to`` names the recipient; ``ROUTED_BY_HEAD`` names fallback to a head. Unconfirmed routing leaves passive
    copies. Failure for one root stops neither the others nor the original delivery; each drain catches up its tree."""
    from ouroboros.owner_mailbox import PROJECT_REPLY_CONTEXT
    from supervisor.queue_timeouts import _task_drive_for_task

    try:
        row = _delivery_source(drive_root, client_message_id, source_ref=source_ref, rooms={chat_id}, accepted_row=accepted_row)
        if not quotable_owner_row(row, drive_root):
            return
        address = owner_row_address(row)
        if selection := captured_selection(drive_root, row, reply):
            row = {**row, "_owner_reply_target": selection}
        quote = owner_quote(drive_root, row, address=address)
    except Exception:
        log.warning("Carriage: room %s row %s unreadable at ingress", chat_id, client_message_id, exc_info=True)
        return
    quiet = {"context_only": True, "delivery_unconfirmed": True, PROJECT_REPLY_CONTEXT: True} if delivery_unconfirmed else {}
    destination = went_to or ROUTED_BY_HEAD
    for root in roots:
        tid = str((root or {}).get("task_id") or "")
        if not tid or tid == went_to:
            continue
        try:
            write_relay(_task_drive_for_task(root, tid, canonical=drive_root), tid, relay_id=f"carry-context:{address}",
                        note="", quotes=[quote], chat_id=int(chat_id), teller_task_id=tid, canonical_root=drive_root,
                        host_carried={"went_to": destination, **quiet})
            carry_at_receipt(drive_root, tid, [quote], went_to=destination, quiet=quiet)
        except Exception:
            log.warning("Carriage: room %s row %s could not be carried to root %s", chat_id, address, tid, exc_info=True)
