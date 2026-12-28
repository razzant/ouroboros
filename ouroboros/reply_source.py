"""The row a Reply answers, beside the words that reply, in the acting mind's view: one reading for every Reply.

The opening words, direct input, owner mail, an agent note, a relayed quote, a quote carried to this work addressed to
it and a restored continuation bring the replied row through ``append_reply_source``: a program's message by its
locator, a selected passage by its citation beside its full source, any other row by its words whole (past
``WHOLE_REPLY_CHARS`` its two ends, its size and the exact read of it all, only where this model can make that read:
``source_reader``), with the delivery outcome of a file it lost. Those words ride once, in a host row bound to them
(``context_budget.append_reply_citation``); a later Reply to the same row, to all of it or a passage, is named beside
its own words by a short reference or its citation bound to that row (``REPLY_SOURCE_SHA_KEY``), as a relayed or
carried quote naming it is (``owner_held_state.stamp_input``), so a physical cut keeps it while they stand. The rows of
my human's Replies are marked theirs and stand through folds with their words (``context_budget.owner_context_rows``).
Context, never my human's words: the Safety check reads their corpus, never these rows
(``safety_evidence.checked_call_evidence``). A quote carried only as context keeps its own frame (``carried_passage``).
"""
from __future__ import annotations

import json
from typing import Any, Mapping, Optional

from ouroboros.context_budget import (HOST_TEXT_SHA_KEY, OWNER_REPLY_CITATION_KEY, REPLY_CITATION_KIND,
                                      REPLY_SOURCE_SHA_KEY, append_reply_citation, bound_host_row)

WHOLE_REPLY_CHARS, WHOLE_REPLY_HEAD, WHOLE_REPLY_TAIL = 8192, 2048, 4096  # a replied row whole, else its two ends


def quote_context(reply: Mapping, cited=False) -> str:
    """A held Reply beside relayed words or in a schedule's prior source. Only the host's letter
    reading belongs here; serializing its capture as well would repeat the words and expose a private key."""
    from ouroboros import peer_letter_reply

    if peer_letter_reply.is_key(reply.get("address")):
        return peer_letter_reply.quote_context(reply, cited)
    shown = {key: value for key, value in reply.items() if not (cited and key == "text")}
    return ("\n[Host reference: the message these owner words reply to; context, not the owner's words"
            + ("; its words stand in its Reply source row above]\n" if cited is True else "]\n")
            + json.dumps(shown, ensure_ascii=False) + (f"\n{cited}" if isinstance(cited, str) and cited else ""))


def captured_selection(drive_root, row: dict, reply=None) -> dict:
    """A selected passage's source, carried by the accepting host or read at its exact address without waiting."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.chat_references import delivery_reply, has_source, reply_target
    from ouroboros.store import acquisition_budget

    stored = row.get("reply_to")
    if not isinstance(stored, dict):
        return {}
    if peer_reply.is_key(stored.get("address")):
        with acquisition_budget(0):
            return peer_reply.target(drive_root, delivery_reply(stored, reply))
    if not stored.get("excerpt"):
        return {}
    reference = delivery_reply(stored, reply)
    if reference.get("source_author") and reference.get("row_sha256") and reference.get("text"):
        # The delivery captured the canonical author with these bytes, not the preview's role label.
        target = reply_target(None, {**reference, "author": reference["source_author"]})
    else:
        if reference.get("author_default"):
            reference = {key: value for key, value in reference.items() if key != "author_label"}
        with acquisition_budget(0):
            target = reply_target(drive_root, reference)
    # A captured source is available by value. A reader renders these bytes without rereading the dialogue.
    from ouroboros.owner_relay import SOURCE_AVAILABLE

    return {**target, SOURCE_AVAILABLE: True} if has_source(target) else {}


def _row_chat(address: str) -> Optional[str]:
    """The room an exact row address names (``row:<chat>@<ts>#<digest>``); None for any other address."""
    from ouroboros.chat_chain import parse_address

    try:
        return str(parse_address(address)["chat_id"])
    except ValueError:
        return None


def _bounded(head: str, text: str, reader: Optional[tuple]) -> str:
    """``head``, then ``text`` verbatim, except past ``WHOLE_REPLY_CHARS`` where ``reader`` (``source_reader``) names
    the exact read that returns its omitted middle to this model: then its two ends, its size and that read."""
    if len(text) <= WHOLE_REPLY_CHARS or not reader:
        return f"{head}]\n{text}"
    room, address = reader
    return (f"{head}; {len(text)} chars, its middle {len(text) - WHOLE_REPLY_HEAD - WHOLE_REPLY_TAIL} omitted here, "
            f"whole: memory_read(room_id='{room}', rows=true, from='{address}', to='{address}')]\n"
            f"{text[:WHOLE_REPLY_HEAD]}\n[…]\n{text[-WHOLE_REPLY_TAIL:]}")


def _read_row(ctx: Any, room: str, address: str) -> tuple:
    """``(row, words)``: the one row ``memory_read(room_id=room, rows=true, from=address, to=address)`` returns from
    this work's store and its words as that read renders them (``tools/chronicle._row_line``); ``(None, "")``, as
    while the chronicle is not active: that read then refuses (``_activated``), and this never imports for it."""
    from ouroboros.chat_chain import format_address, iter_room_rows
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.dialogue_provenance import render_row_text
    from ouroboros.store import StoreError
    from ouroboros.tool_access import canonical_data_root

    try:
        root = canonical_data_root(ctx)
        if not ((store := ChronicleStore(root)).log_path.exists() and store.activation()):
            return None, ""
        for found, row, _ in iter_room_rows(root, room, from_addr=address, to_addr=address):
            if format_address(found) == address:
                return row, render_row_text(row, root=root)
    except (LookupError, AttributeError, StoreError, OSError, ValueError, TypeError):
        pass
    return None, ""


def source_reader(ctx: Any, target: Mapping[str, Any], room: Any = None) -> Optional[tuple]:
    """``(room, address)`` of the one exact read that returns to this model the middle a replied row's source past
    ``WHOLE_REPLY_CHARS`` leaves out, else None, and the source rides whole by value, as an external session's frame
    always carries it: ``memory_read`` is this model's call (``repair_call_available``) and, from this work's store, it
    reads that very row showing those words, in ``room`` (where the Reply was written: it shows the row after a move
    took it from the room its address names) or else in that room. A Project lifecycle notice renders its stored
    notice, not the answer my human saw (``chat_references.project_answer_text``): its saved answer row in the Project
    (``project_row_address``) is read instead. Short sources read nothing."""
    text, address = target.get("text"), str(target.get("address") or "")
    if not (ctx is not None and isinstance(text, str) and len(text) > WHOLE_REPLY_CHARS and _row_chat(address)):
        return None
    from ouroboros.chat_chain import source_row_id
    from ouroboros.chat_references import project_answer_text
    from ouroboros.tools.arg_feedback import repair_call_available

    if getattr(ctx, "_configured_subagent_route_kind", "") == "agent_session" or not repair_call_available(
            ctx, "memory_read"):
        return None
    middle = text[WHOLE_REPLY_HEAD:len(text) - WHOLE_REPLY_TAIL]
    for chat in dict.fromkeys(str(chat) for chat in (room, _row_chat(address)) if chat not in (None, "")):
        row, words = _read_row(ctx, chat, address)
        if row is None or (target.get("row_sha256") and source_row_id(row) != target["row_sha256"]):
            continue
        if middle in words:
            return chat, address
        answer = str(row.get("project_row_address") or "") if middle in project_answer_text(row) else ""
        at = _row_chat(answer) if answer else None
        return (at, answer) if at is not None and middle in _read_row(ctx, at, answer)[1] else None
    return None


def reply_source_text(target: Mapping[str, Any], *, reader: Optional[tuple] = None) -> str:
    """The replied row's words as one host row: a selected passage's full source (``[Full source from …]``), else the
    row whole (``[Reply source from …]``), each with the files the row names and the delivery outcome of each it lost;
    "" for a program's message, a card or a work, and for a row with neither words nor files. Past the cap only a
    ``reader`` this model can make (``source_reader``) leaves the middle out."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.chat_uploads import retained_attachments_note

    address, text = str(target.get("address") or ""), target.get("text")
    if peer_reply.is_key(address):
        return peer_reply.source_text(target)  # a physical row reader names the card, not these exact part words
    text = text if isinstance(text, str) else ""
    if target.get("program_source") or not address or not target.get("excerpt") and _row_chat(address) is None:
        return ""
    author = target.get("author") or target.get("author_label") or "author not recorded"
    files = retained_attachments_note(target.get("attachments"))
    if target.get("excerpt"):
        head = f"[Full source from {author} at {address}"
        body = _bounded(head, text, reader) if text else f"{head}]\n(source unavailable)"
    elif not text.strip() and not files:
        return ""
    else:
        head = f"[Reply source from {author} at {address}"
        body = _bounded(head, text, reader) if text else f"{head}]"
    return f"{body}\n{files}" if files else body


def shown_target(target: Mapping[str, Any], root: Any) -> Mapping[str, Any]:
    """What a whole row my human replied to showed them, for a source row here and an external session's live frame
    (``delegate_message_store.placement_text``), whichever reading holds its words (``reply_target``'s, or a live
    frame's reference read for its source): a Project lifecycle notice shows its authored answer, under Ouroboros
    (``chat_references.project_answer_text``); the target itself keeps the stored notice the checks read."""
    from ouroboros import peer_letter_reply as peer_reply

    if root is None or target.get("excerpt") or not target.get("text") or peer_reply.is_key(target.get("address")):
        return target
    from ouroboros.chat_chain import resolve_row
    from ouroboros.chat_references import project_answer_text
    from ouroboros.store import StoreError

    try:
        row, found = resolve_row(root, str(target.get("address") or ""))
    except (StoreError, OSError, ValueError, TypeError):
        return target
    if not row or (target.get("row_sha256") and found["address"]["row_sha256"] != target["row_sha256"]):
        return target  # a stored progress source's full identity outvotes a chat-only short-address match
    answer = project_answer_text(row)
    return {**target, "author": "Ouroboros", "text": answer} if answer else target


def session_target(target: Mapping[str, Any], root: Any) -> Mapping[str, Any]:
    """One external-session whole Reply: the visible body, author and availability from one exact read.

    A capture may prove both words and author, or just words. A legacy capture's display label proves neither. An
    unread original stays owed even when its proved words ride by value. Work/program locators are unchanged.
    """
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.chat_references import reply_target
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE, _authored, captured_reply_author
    from ouroboros.dialogue_provenance import PROGRAM_REPLY_SOURCES
    from ouroboros.owner_relay import SOURCE_AVAILABLE

    address = target.get("address")
    if peer_reply.is_key(address):
        return peer_reply.target(root, target)
    if not _row_chat(str(address or "")) or target.get("program_source") in PROGRAM_REPLY_SOURCES:
        return target
    captured = {**target, "ref": address}
    if author := captured_reply_author(captured):
        return {k: v for k, v in target.items() if k != "author_label"} | {"author": author, SOURCE_AVAILABLE: True}
    ref = {k: v for k, v in target.items() if k != "unresolved"}  # retry only this exact address
    read = reply_target(root, ref, with_source=True, visible=True)
    if read.get("program_source") in PROGRAM_REPLY_SOURCES or SOURCE_AVAILABLE not in read:
        return target
    shown = {k: v for k, v in target.items() if k not in ("text", "attachments", AUTHORED_SOURCE)}
    if read[SOURCE_AVAILABLE]:
        shown.pop("unresolved", None)
        shown.update({k: read[k] for k in ("text", "attachments", AUTHORED_SOURCE) if k in read})
        if read.get("author"):
            shown["author"] = read["author"]
            if shown.get("author_label") != read["author"]:
                shown.pop("author_label", None)
    else:
        shown.pop("author", None)
        shown.pop("author_label", None)
        if chars := _authored(captured)[0]:
            shown.update(text=target["text"][:chars], author="author not recorded", authored_source=target[AUTHORED_SOURCE])
    return {**shown, SOURCE_AVAILABLE: read[SOURCE_AVAILABLE]}


def held_reply_roots(ctx: Any) -> dict:
    """``{address: data root}`` of the Replies this work's held rows answer: the root the host read each row from
    (``_owner_source_root``, a teller's for a relayed row), the first held row naming an address deciding; never a root
    a row carries by value."""
    roots: dict = {}
    held = getattr(ctx, "_held_owner_messages", None)
    for row in held.values() if isinstance(held, Mapping) else ():
        target = (row.get("_owner_reply_target") or row.get("reply_to")) if isinstance(row, Mapping) else None
        if isinstance(target, Mapping) and target.get("address") and row.get("_owner_source_root"):
            roots.setdefault(str(target["address"]), row["_owner_source_root"])
    return roots


def session_reply_rows(rows: list, root: Any, roots: Any = None, *, views: Any = None, prepared: Any = None) -> list:
    """Project a START's whole-message targets before rendering and attesting the bytes actually supplied, each read
    where the host read the held row answering it (``roots``: ``held_reply_roots``), else at ``root``.

    A first request's tail shares its compiled block's already prepared Reply views. A Continue can use the compiled
    order's capture if today's read fails. Selected passages, card answers and program locators keep their readers.
    """
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.owner_words import REPLY_TARGET
    from ouroboros.owner_relay import SOURCE_AVAILABLE

    def shown(row):
        if row.get("source") != REPLY_TARGET or row.get("reply_view") or not _row_chat(row.get("ref") or "") and not peer_reply.is_key(row.get("ref")):
            return row
        if prepared and (view := prepared.get(row["ref"])):
            return _with_reply_view(row, view)
        source = session_target({**row, "address": row["ref"]}, (roots or {}).get(row["ref"]) or root)
        if SOURCE_AVAILABLE not in source:
            return row  # the work order already uses a locator for programs
        held = (views.get(row["ref"]) or {}) if isinstance(views, dict) else {}
        if peer_reply.is_key(row["ref"]):
            if peer_reply.captured({**held, "ref": row["ref"]}) and not peer_reply.captured(source):
                source = session_target({**held, "ref": row["ref"], "address": row["ref"]}, None)
            return _with_reply_view(row, _reply_view(source))
        if not source[SOURCE_AVAILABLE] and (held.get(SOURCE_AVAILABLE) is True or AUTHORED_SOURCE in held):
            reading = session_target({**held, "address": row["ref"]}, None) if AUTHORED_SOURCE in held else held
            if reading[SOURCE_AVAILABLE] or reading.get("text") and not source.get("text"):
                source.pop(AUTHORED_SOURCE, None)
                source.update(reading)
        return {k: v for k, v in source.items() if k not in ("address", "unresolved", "author_label")} | {
            "text": source.get("text", ""), "author": source.get("author") or "author not recorded"}
    return [shown(row) for row in rows]


def _with_reply_view(row, view):
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE, PEER_CAPTURE

    return {**{key: value for key, value in row.items() if key not in ("attachments", AUTHORED_SOURCE, PEER_CAPTURE)}, **view}


def apply_session_reply_views(rows: list, views: Any) -> list:
    """Overlay the selected whole Reply view, never a different form of the target."""
    from ouroboros.owner_words import REPLY_TARGET

    return [_with_reply_view(row, view)
            if row.get("source") == REPLY_TARGET and not row.get("reply_view") and (view := views.get(row["ref"]))
            else row for row in rows] if isinstance(views, dict) and views else rows


def _proved_reply_words(copies: list) -> dict:
    """Keep only the words proved by one unambiguous row identity and byte span, never a carrier's preview."""
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE, _authored

    bodies, authors = {}, set()
    for row in copies:
        chars, digest = _authored(row)
        if chars:
            fact = row[AUTHORED_SOURCE]
            bodies[digest, row["text"][:chars]] = fact["sha256"]
            if isinstance(author := fact.get("author"), str) and author:
                authors.add(author)
    if len(bodies) != 1:
        return {}
    ((digest, words), checksum), = bodies.items()
    proof = {"row_sha256": digest, "chars": len(words), "sha256": checksum}
    if len(authors) == 1:
        proof["author"] = authors.pop()
    return {"text": words, "author": proof.get("author", "author not recorded"), AUTHORED_SOURCE: proof}


def refresh_compiled_reply_rows(ctx: Any, rows: list, views: Any, *, evidence: dict | None = None) -> list:
    """Select one whole Reply per address for a fresh physical START, before carrier deduplication.

    A frozen complete view keeps its bytes. For an incomplete or legacy view an exact read wins; on a miss all
    retained copies can prove words, but neither an address nor those words prove the original was read now.
    """
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE, captured_reply_author
    from ouroboros.owner_relay import SOURCE_AVAILABLE
    from ouroboros.owner_words import REPLY_TARGET, _data_root

    copies, selected = {}, {}
    for row in rows:
        if row.get("source") == REPLY_TARGET and not row.get("reply_view") and (_row_chat(row["ref"]) or peer_reply.is_key(row["ref"])):
            copies.setdefault(row["ref"], []).append(row)
    views = views if isinstance(views, dict) else {}
    root, roots = None, None
    for address, linked in copies.items():
        view = {**(views.get(address) or {}), "ref": address}
        if peer_reply.is_key(address):
            held = next((copy for copy in (view, *linked) if peer_reply.captured(copy)), None)
            if held is None and roots is None:
                root, roots = _data_root(ctx), held_reply_roots(ctx)
            read = peer_reply.target(None if held is not None else (roots.get(address) or root),
                                     {**(held or linked[0]), "address": address})
            selected[address] = _reply_view(read)
            continue
        if view.get(SOURCE_AVAILABLE) is True:
            author = captured_reply_author(view)
            if author or AUTHORED_SOURCE not in view:  # also a completed empty, file-only or non-author view
                selected[address] = _reply_view(view)
                if author:
                    selected[address]["author"] = author
                continue
        if roots is None:
            root, roots = _data_root(ctx), held_reply_roots(ctx)
        read = session_target({"address": address}, roots.get(address) or root)
        if SOURCE_AVAILABLE not in read:
            continue  # program locators do not become authored Reply targets
        selected[address] = {"text": "", "author": "author not recorded", **_reply_view(read)}
        if not read[SOURCE_AVAILABLE]:
            selected[address].update(_proved_reply_words([*linked, view]))
    if evidence is not None and selected:
        evidence["compiled_reply_views"] = selected  # only for this request's tail, not its durable receipt
    return apply_session_reply_views(rows, selected)


WORK_ORDER_REPLY_VIEWS = "work_order_reply_views"


def work_order_reply_views(task: Mapping[str, Any]) -> Any:
    metadata = task.get("metadata") if isinstance(task.get("metadata"), Mapping) else {}
    return task.get(WORK_ORDER_REPLY_VIEWS, metadata.get(WORK_ORDER_REPLY_VIEWS))


def _reply_view(source):
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.delegated_owner_projection import AUTHORED_SOURCE
    from ouroboros.owner_relay import SOURCE_AVAILABLE

    return ({key: source[key] for key in ("text", "author", "attachments", AUTHORED_SOURCE, SOURCE_AVAILABLE) if key in source}
            | peer_reply.context_facts(source))


def capture_work_order_reply_views(rows: list, root: Any, roots: Any = None) -> dict:
    """Freeze the visible-source view for a new compiled order (``session_reply_rows``); its raw governing rows stay
    unchanged."""
    views = {shown["ref"]: _reply_view(shown)
             for row, shown in zip(rows, session_reply_rows(rows, root, roots)) if shown is not row}
    return {WORK_ORDER_REPLY_VIEWS: views} if views else {}


def _reference(target: Mapping[str, Any]) -> str:
    """A short line naming the row a Reply answers whose words already stand in an intact source row above."""
    from ouroboros.peer_letter_reply import is_key, locator, source_header

    if is_key(target.get("address")):
        return source_header(target) + " (Host: the quoted lines stand under this stamp above.)"
    words = " ".join(str(target.get("text") or "").split())
    author = target.get("author") or target.get("author_label") or "author not recorded"
    shown = words if len(words) <= 160 else words[:159].rstrip() + "…"  # a Reply's one-line preview
    return (f"[My human's words below reply to {author} at {locator(target)}; its words stand in the Reply "
            "source row above] " + json.dumps(shown, ensure_ascii=False))


def append_reply_source(messages: list, ctx: Any, target: Any, root: Any = None, *, owner_row: Any = None,
                        owner: bool = False, quoted: Any = None, opening: bool = False) -> Optional[dict]:
    """Bring the row a Reply answers beside the words that reply, before them: ``owner``, my human's words (their rows
    are marked theirs), else an agent note's (its own context, which a fold may take). A program's message gets its
    locator; a selected passage its full source and its citation, bound to that source; any other row its words whole,
    for my human's words once those are in their corpus (a list: the Safety check reads it, never these rows), or
    where a file of it was lost. Words already standing intact are not repeated: a short reference bound to them stands
    before my human's new words instead. ``quoted``: my human's row whose words ride in a quote that names its target
    (``owner_relay._quote_body``), so only the source row is added, its room the one that Reply was written in (else
    this work's); ``opening``: the run's opening words, whose source the opening's own row
    (``context.build_runtime_section``) or a restored transcript may already hold, gain it only if they lack it.
    Returns the row that holds the replied row's words, or None."""
    from ouroboros import peer_letter_reply as peer_reply
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.dialogue_provenance import excerpt_citation, program_reply_text

    listed = isinstance(getattr(ctx, "_owner_directives", None), list)
    if not isinstance(target, Mapping) or not target or quoted and not listed:
        return None
    room = _row_chat_id(quoted) if isinstance(quoted, Mapping) else getattr(ctx, "current_chat_id", None)
    if program := program_reply_text(target, root=root, owner_row=owner_row, room=room):
        return None if quoted else append_reply_citation(messages, program, owner=owner)
    citation = excerpt_citation(target)
    peer = peer_reply.is_key(target.get("address"))
    if not peer and not target.get("excerpt") and target.get("source_available") is False and (address := target.get("address")):
        messages.append({"role": "user", "content": f"[Host fact: Reply source unavailable at {address}.]"})
        return None  # a locator alone did not deliver a source row
    if not (peer or citation or owner and listed or _lost_file(target)):
        return None
    target = shown_target(target, root)
    reader = source_reader(ctx, target, room)
    if not (words := reply_source_text(target, reader=reader)):
        return None
    before, text = len(messages), target.get("text")  # a passage's full source and its whole row are one row's words
    other = reply_source_text({**target, "excerpt": not target.get("excerpt")}, reader=reader) if text and not peer else ""
    source = append_reply_citation(messages, words, owner=owner, also=other)
    reused = len(messages) == before
    if quoted or opening and reused:
        return source
    if citation or reused and owner and listed:
        messages.append(bound_host_row(REPLY_CITATION_KIND, citation or _reference(target), extra={
            REPLY_SOURCE_SHA_KEY: source[HOST_TEXT_SHA_KEY], OWNER_REPLY_CITATION_KEY: owner}))
    return source


def carried_passage(ctx: Any, row: Mapping[str, Any], root: Any) -> tuple:
    """``(row, source)`` for a quote carried only as context (``owner_relay.inject_carried``), which keeps its own
    frame: ``row`` with the source of the passage it replies to read (``owner_relay.with_reply_source``), and that
    source past ``WHOLE_REPLY_CHARS`` as ``reply_source_text``'s two ends with the read ``source_reader`` proves for
    this model. "" otherwise: the source rides by value in the quote."""
    from ouroboros.chat_chain import _row_chat_id
    from ouroboros.owner_relay import SOURCE_AVAILABLE, with_reply_source
    from ouroboros.store import acquisition_budget

    with acquisition_budget(0):
        row = with_reply_source(row, root)
        target = row.get("_owner_reply_target")
        if not (isinstance(target, Mapping) and target.get("excerpt") and target.get(SOURCE_AVAILABLE) is True):
            return row, ""
        reader = source_reader(ctx, target, _row_chat_id(row))
    return row, reply_source_text(target, reader=reader) if reader else ""


def _lost_file(target: Mapping[str, Any]) -> bool:
    """A whole row with a file whose delivery failed: its source row stands for any Reply, as it always did."""
    from ouroboros.chat_uploads import attachment_ref_delivery_block

    return not target.get("excerpt") and bool(attachment_ref_delivery_block(target.get("attachments")))


def addressed_target(ctx: Any, drive_root: Any, reference: Any, owner_row: Any = None) -> tuple:
    """``(target, root)`` of a Reply read from this work's store: the held row's own target, else one exact read."""
    from ouroboros.chat_references import reply_target

    root = getattr(ctx, "budget_drive_root", None) or drive_root
    return (owner_row or {}).get("_owner_reply_target") or reply_target(root, reference), root


def append_carried_reply(messages: list, ctx: Any, row: Mapping[str, Any], entry: Mapping[str, Any]) -> Optional[dict]:
    """``append_reply_source`` for a row the host carried to this work addressed to it (``owner_relay.inject_carried``),
    its target chosen as a relayed row's is (``owner_relay.inject_relay``): a card it answers first, which is cited
    nowhere, else the chat row its Reply answers, read from the store the row came from, else this work's."""
    from ouroboros.answer_facts import answered_card_reply, answered_card_source, card_input, card_reference_view
    from ouroboros.chat_references import reply_target
    from ouroboros.store import acquisition_budget

    if not (row.get("_owner_reply_target") or row.get("reply_to")):
        return None
    root = (row.get("_owner_source_root") or entry.get("relay_canonical_root")
            or getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None))
    answer = row.get("corpus_answer") if isinstance(row.get("corpus_answer"), Mapping) else {}
    if (card_input(row, root).get("reply_to") or answered_card_reply(*answered_card_source(row, root))
            or card_reference_view(row.get("_owner_corpus_card") or answer.get("reply_to") or {})):
        return None
    with acquisition_budget(0):
        target = row.get("_owner_reply_target") or reply_target(root, row.get("reply_to"), with_source=True)
        return append_reply_source(messages, ctx, target, root, owner=True, quoted=row)


def owner_opening(ctx: Any, metadata: Any) -> bool:
    """Whether my human's message opened this run (``run_origin``'s ``owner_ingress``): not an agent note's admission,
    a control's prompt, a task's or a continuation's objective, or a schedule's."""
    from ouroboros.dialogue_provenance import run_origin

    metadata = metadata if isinstance(metadata, dict) else {}
    author = metadata.get("objective_author") if isinstance(metadata.get("objective_author"), Mapping) else {}
    admission = getattr(ctx, "_admission_author", None)
    return not (admission or author.get("kind") in {"ui_control", "task", "continuation"} or metadata.get("schedule_id")
                ) and bool(run_origin({"metadata": metadata, "admission_author": admission})["owner_ingress"])


def append_opening_reply(messages: list, ctx: Any, target: Any = None) -> None:
    """``append_reply_source`` for the message that opened the run, once its words are in the corpus: with the target
    ``loop_messages._initialize_owner_directives`` read for them, else one read. A program's message is left to the
    opening's own row (``context.build_runtime_section``). A restored continuation saved before its opening's source
    rode in its transcript gains that row now (``loop._resume_continuation``); one that holds it is left as it is. If
    that read finds no words now (a store still importing its history), the opening's own entry keeps the target read
    at its start: taken only for the very row and passage the reference names, never another row's. A whole Reply its
    acceptance could not read (``unresolved``) is read anew at its exact row address alone, as a live frame reads one
    again (``owner_relay.with_reply_source``): once the store answers, that row rides in; the corpus keeps its entry."""
    from ouroboros.chat_references import exact_row_address, has_source, reply_target

    metadata = getattr(ctx, "task_metadata", None)
    if not owner_opening(ctx, metadata):
        return
    root = getattr(ctx, "budget_drive_root", None) or getattr(ctx, "drive_root", None)
    reference = metadata.get("reply_reference") if isinstance(metadata.get("reply_reference"), Mapping) else {}
    if reference.get("unresolved") and not reference.get("excerpt") and exact_row_address(reference.get("address")):
        reference, target = {key: value for key, value in reference.items() if key != "unresolved"}, None
    if target is None:
        target = reply_target(root, reference)
        for entry in () if has_source(target) else getattr(ctx, "_owner_directives", None) or ():
            saved = entry.get("reply_to") if isinstance(entry, Mapping) and entry.get("source") in ("initial_user", "owner_forward") else None
            if (isinstance(saved, Mapping) and has_source(saved) and saved.get("address") == reference.get("address")
                    and saved.get("excerpt") == reference.get("excerpt")):
                target = saved
    if isinstance(target, Mapping) and not target.get("program_source"):
        append_reply_source(messages, ctx, target, root, owner=True, opening=True)
