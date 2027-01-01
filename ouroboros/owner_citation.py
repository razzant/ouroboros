"""My human's word by its address: opened, proved theirs, cited, filed in a place's note, shown to Safety (BIBLE P0, P5).

That a message or a press is theirs is a fact of its one stored row, never of its delivery to this work. So a door that
needs their word takes it in one of three forms (``cited_owner_basis``): their exact words that reached this run, the
complete label they pressed, or the address of any message or press of theirs this focus may read (``row_at``). Safety
reads, beside the rows this work holds, the rows its own calls name to it (``shown_rows``). An address proves who said
it, where and when; what it covers is the judgment of the citing mind and of Safety, so it grants nothing.
"""
from __future__ import annotations

import json
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros.store import StoreError

OWNER_EVIDENCE = "owner_evidence"  # ``call_tool``'s own key, beside the target's arguments
SHOWN = "shown_owner_row"  # a source of Safety's bundle outside ``owner_words.OWNER_SOURCES``: it answers no card
_SHOWN_CHARS = 64 * 1024  # what the shown rows may take of one check's request
_NOT_THEIRS = ("that row is not my human's own message or answer (another author's, a program's, a post of my own, a forward, an "
               "imported earlier message, speech heard in a call, or an account its place does not confirm as theirs)")


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def is_address(value: Any) -> bool:
    from ouroboros.chat_chain import parse_address

    try:
        return bool(isinstance(value, str) and parse_address(value))
    except ValueError:
        return False


def _accounts(ctx: Any) -> Mapping[str, Any]:
    """Whose place rows are my human's now: one snapshot for one pass over rows."""
    from ouroboros.owner_words import owner_place_accounts
    from ouroboros.tool_access import canonical_data_root

    return owner_place_accounts(canonical_data_root(ctx))


def _by_them(root: Any, events: list[tuple[Mapping[str, Any], Iterable[tuple[str, str]]]],
             accounts: Mapping[str, Any], posts: Any = None) -> List[bool | str]:
    """Which of these events of one connected chat are their own, in their order: by an account that chat confirms now, by no
    program, no other author's words, and no post of mine that its connector heard as that account's (``another_hand``)."""
    from ouroboros.place_arrivals import another_hand
    from ouroboros.places import forwarded_message, owner_confirmed_row
    from ouroboros.presence_message_facts import sent_by_program

    own = [owner_confirmed_row({**event, "historical_import": None}, accounts) and not sent_by_program(event)
           and not forwarded_message(_mapping(event.get("transport")).get("message")) for event, _ in events]
    others = iter(another_hand(root, [item for item, theirs in zip(events, own) if theirs], posts))
    result = []
    for theirs in own:
        mark = next(others) if theirs else True
        result.append(mark if isinstance(mark, str) else not mark)
    return result


def _opened(ctx: Any, address: str, accounts: Mapping[str, Any], cache=None, *,
            forwards: bool = False) -> Tuple[Optional[Dict[str, Any]], bool, str]:
    """``(row, app, refusal)`` for the words my human wrote or pressed at ``address``, as they stand. Read now,
    every time: this focus's own right to that exact ``memory_read``, the row, whose it is (``quotable_owner_row``: a place
    row by the account its place confirms now, never a program's, a post of mine, a forward or a secret's outcome) and what
    the chat stored of that message since (``message_now``). Speech heard in a call is a recognition, not their written word.
    ``forwards``: a message they forwarded to Main opens too, for a quote that says whose words it holds."""
    from ouroboros.chat_chain import format_address, parse_address, resolve_row, row_address
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.held_notes import tool_restriction
    from ouroboros.owner_relay import owner_text, quotable_owner_row
    from ouroboros.place_arrivals import AddressIndexesPending, RevisionReadBound, message_now
    from ouroboros.place_message_recent import since_it_was_sent
    from ouroboros.places import forwarded_row
    from ouroboros.presence_message_facts import posted_via_app, sent_by_program
    from ouroboros.tool_access import canonical_data_root

    address, root = str(address or "").strip(), canonical_data_root(ctx)
    try:
        room = str(parse_address(address)["chat_id"])
    except ValueError as exc:
        return None, False, str(exc)
    read = {"room_id": room, "rows": True, "from": address, "to": address}
    if tool_restriction(ctx, "memory_read", read) != (read, ""):
        return None, False, "this work may not read that row with memory_read"
    try:
        row, found = resolve_row(root, address)
        if row is None:
            return None, False, f"no stored row has that address ({found['status']})"
        if row_provenance(row) == "place" and not str(row.get("text") or "").strip():  # a bare photo is no stranger's for that
            return None, False, "that message holds no words, only a file or a gesture"
        if (row.get("source") == "live_call" or forwarded_row(row) and not forwards
                or not quotable_owner_row(row, root, accounts=accounts) or sent_by_program(row)):
            return None, False, _NOT_THEIRS
        linked, posts = (None if cache is not None else since_it_was_sent(root, row, found["seq"])) or (None, None)
        told = message_now(root, row, found["seq"], cache, linked)
        # The original tells whose a message is, also when a later edit forgets to say so.
        now, words, original, names = told or (row, str(row.get("text") or "").strip(), None, ())
        own, first, last = _by_them(root, [(row, names), (original or now, names), (now, names)], accounts, posts) if told else (True, True, True)
    except RevisionReadBound:
        return None, False, "the linked revisions exceed the addressed read bound; the standing words are unverified"
    except AddressIndexesPending:
        return None, False, ("this message's standing words are unverified: its chat could not tell them and this store "
                             "has not built its index of messages yet; try again later")
    except (StoreError, OSError) as exc:
        return None, False, f"that room's history cannot be read now ({type(exc).__name__}); try again"
    if not (own and first):
        return None, False, _NOT_THEIRS
    if words != str(row.get("text") or "").strip() or not last:  # nor when another hand put their old words back
        return None, False, f"that message was changed or deleted later, by {format_address(row_address(now))}"
    if gap := next((mark for mark in (own, first, last) if isinstance(mark, str)), ""):
        return None, False, f"authorship cannot be verified: {gap}"
    if not owner_text(row).strip():
        return None, False, "that message holds no words of theirs, only a file"
    return row, any(posted_via_app(event) for event in (row, original, now)), ""


def row_at(ctx: Any, address: str, *, forwards: bool = False) -> Tuple[Optional[Dict[str, Any]], str]:
    """``(row, "")`` for a word of my human's an act may stand on (``_opened``), else ``(None, why)``. A post an app made for
    their account is none: Safety may be shown it and told so, an order has nobody to weigh that."""
    row, app, refusal = _opened(ctx, address, _accounts(ctx), forwards=forwards)
    if row is not None and app:
        return None, ("an app posted that message for their account, and nothing stored proves that they wrote it; "
                      "call_tool's owner_evidence can still show it to Safety")
    return row, refusal


def event_address(root: Any, event: Any) -> str:
    """The address of the stored message a place event is; "" when none is found. ``row_at`` alone proves whose it is and
    that it still stands, when an act names it."""
    from ouroboros import dialogue_store
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.presence_runner import presence_chat_id

    told = event if isinstance(event, Mapping) else vars(event)
    try:
        rows = dialogue_store.rows_by_client_id(root, str(told.get("source_event_id") or ""),
                                                chat_id=presence_chat_id(str(told.get("conversation_key") or "")))
    except (StoreError, OSError):
        return ""
    return next((format_address(row_address(entry.row)) for entry in rows if entry.row.get("direction") == "in"), "")


def heard_address(ctx: Any, selector: Any = True) -> str:
    """The address of a message that reached this place's turn: the one that opened it, or a later one by its
    ``source_event_id``; "" where the turn is no place's."""
    from ouroboros.tool_access import canonical_data_root

    event = _mapping(_mapping(_mapping(getattr(ctx, "task_metadata", None)).get("presence")).get("event"))
    named = {} if selector is True else {"source_event_id": selector}
    return event_address(canonical_data_root(ctx), {**event, **named}) if event and getattr(ctx, "drive_root", None) else ""


def opening_address(ctx: Any) -> List[str]:
    """``heard_address`` of the message that opened this turn, where it is my human's words now: its frame shows the words
    alone, and ``tell_task`` passes them to another work by their address."""
    from ouroboros.owner_words import place_confirmed_words
    from ouroboros.presence_context import focus_owner_now

    presence = _mapping(_mapping(getattr(ctx, "task_metadata", None)).get("presence"))
    message = _mapping(presence.get("event")).get("message")
    if not (message is not None and place_confirmed_words(focus_owner_now(ctx), presence.get("observed_text"), message)):
        return []
    return [address] if (address := heard_address(ctx)) else []


def sent_time(row: Mapping[str, Any]) -> str:
    """When a place's message was written, where its chat told that: a late or imported one is no fresh word. "" for any
    other row, and for an older one kept without its route."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.place_arrivals import writing_key

    return (writing_key(row)[0] or "") if row_provenance(row) == "place" and _mapping(row.get("transport")) else ""


def _answers(row: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    """What a place's message answers, under its own author. Its room is named: another room's work reads this. So are its
    author and words as they were, by their digest: a message edited between two answers to it, or two that came with no
    id, are two questions, and every later reader pairs by this name. A passage selected in it is this message's own
    (``excerpt``, as a Reply in the app keeps it): "yes" to the second of two questions is no answer to the first."""
    from ouroboros.owner_relay import SOURCE_AVAILABLE
    from ouroboros.presence_message_facts import reply_target, reply_word_field
    from ouroboros.utils import sha256_text

    message = _mapping(_mapping(row.get("transport")).get("message"))
    target, quote = reply_target(message, room=f"room {row.get('chat_id')}"), _mapping(message.get("quote"))
    selected, at = quote.get("text"), quote.get("position")
    picks = isinstance(selected, str) and bool(selected.strip())
    if not (target and (target["text"] or picks)):
        return target
    words = target["text"]
    target["address"] += f", as it read then (#{sha256_text(json.dumps([target['author'], words]))[:12]})"
    if not picks or reply_word_field(_mapping(message.get("reply_to_message"))) is None:
        return target  # a passage that came without its message stands as that, by its author's label
    wire, picked = words.encode("utf-16-le"), selected.encode("utf-16-le")
    if not (type(at) is int and at >= 0 and wire[2 * at:2 * at + len(picked)] == picked):  # not told, or they do not stand there
        first = words.find(selected)
        at = len(words[:first].encode("utf-16-le")) // 2 if first >= 0 > words.find(selected, first + 1) else None
    return {**target, "excerpt": {"text": selected, "start_utf16": at}, SOURCE_AVAILABLE: True}


def _sent_files(root: Any, row: Mapping[str, Any]) -> List[Dict[str, Any]]:
    """The files of a place's message as saved uploads, the one form a quote's files take (its card, their delivery, a
    helper, a Continue): one copy per content however often it is quoted, and a new one beside a copy somebody edited
    since. One that is gone or never came is named."""
    from ouroboros.artifacts import copy_artifact_file, held_attachment_manifest
    from ouroboros.chat_uploads import measure_upload, safe_upload_name, store_upload, unavailable_ref, uploads_dir
    from ouroboros.presence_message_facts import unreceived_attachments

    try:
        held = held_attachment_manifest((root,), str(row.get("task_id") or ""), row)
    except (OSError, ValueError, TypeError):
        held = [{"label": "files whose record cannot be read"}]
    files = []
    for item in held:
        try:
            upload = f"{item['sha256'][:32]}_{safe_upload_name(item['label'])}"
            if not (uploads_dir(root) / upload).exists():
                copy_artifact_file(item["abs_path"], uploads_dir(root) / upload, expected=item)
            ref = measure_upload(upload, root)
            files.append(ref if ref["sha256"] == item["sha256"] else store_upload(item["abs_path"], item["label"], data_dir=root)[1])
        except (KeyError, OSError, ValueError):
            files.append(unavailable_ref(item.get("label")))
    missed = unreceived_attachments(_mapping(row.get("transport")).get("message"))
    return [*files, *(unavailable_ref(item["name"] or "a file that did not arrive") for item in missed)]


def quotable_at(ctx: Any, handles: Iterable[Any], held: Dict[str, Any]) -> Tuple[Optional[List[str]], str]:
    """``(handles, "")`` for ``tell_task``'s quote: beside the rows this run holds (``held``), any message or press of my
    human's it may read, by its address (``row_at``), joined to ``held`` with what a place's message answers and its files.
    Else ``(None, why)``. An answer to a question card stays with the work that received it: a link to one must let no
    call through unread (``_corpus_item``)."""
    from ouroboros.answer_facts import answered_card_source
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.dialogue_store import ROW_SHA_KEY
    from ouroboros.owner_held_state import held_copy, owner_row_identity
    from ouroboros.owner_relay import owner_row_address
    from ouroboros.tool_access import canonical_data_root

    named, root = [], canonical_data_root(ctx)
    for handle in handles:
        address = handle if isinstance(handle, str) and handle in held else ""
        if not address:
            if not is_address(handle):
                return None, (f"QUOTE_NOT_HELD: {handle!r} is neither one of owner_quote_handles nor the row address of a message "
                              f"of my human's, as memory_read shows it. Listed now: "
                              + json.dumps(list(dict.fromkeys([*held, *opening_address(ctx)])), ensure_ascii=False))
            row, refusal = row_at(ctx, handle, forwards=True)
            if row is not None and answered_card_source(row, root)[0]:
                row, refusal = None, ("that row answers a question card, and only the work that received the answer quotes it; "
                                      "tell it in your note")
            if row is None:
                return None, f"QUOTE_NOT_HELD: {handle}: {refusal}."
            address = owner_row_address(row)
            held.setdefault(address, held_copy(row, root))
        named.append(address)
        row = held[address]
        if row_provenance(row) == "place" and row.get("_owner_source_root") in (None, "", str(root)):
            answers = None if row.get("_owner_reply_target") else _answers(row)
            files = [] if row.get("attachments") else _sent_files(root, row)
            held[address] = {**row, **({"_owner_reply_target": answers} if answers else {}),  # the row keeps its own identity
                             **({ROW_SHA_KEY: owner_row_identity(row)["row_sha256"], "attachments": files} if files else {})}
    return named, ""


def evidence_refusal(ctx: Any, address: Any) -> Any:
    """``None`` when a call may run with this ``owner_evidence``: the address opens a row of my human's, and this work
    keeps it for its Safety checks (``shown_rows``; saved with the work's state, ``owner_wait.continuation_state``).
    Else the result of a call that did not run, with the reason."""
    from ouroboros.tools.tool_result import ToolResult

    from ouroboros.tools.arg_feedback import full_row_arguments

    if address in (None, ""):
        return None
    given = {OWNER_EVIDENCE: str(address).strip()}
    if (refused := full_row_arguments(ctx, OWNER_EVIDENCE, given)) is not None:  # beside a call's arguments, so not yet read
        return refused
    named, accounts = given[OWNER_EVIDENCE], _accounts(ctx)
    row, app, refusal = _opened(ctx, named, accounts)
    if row and _shown_view(ctx, named, row, accounts, app=app)[1] > _SHOWN_CHARS:
        row, refusal = None, "that message is too long for a check to read beside the call; point at a shorter one"
    if row is None:
        return ToolResult(status="blocked", code="ACCESS_BLOCKED", meta={"operation_outcome": "completed_no_effect"},
                          text=f"⚠️ TOOL_ACCESS_BLOCKED: nothing was executed. owner_evidence: {refusal}.")
    # The newest last: this call's own is never the one left out for room.
    ctx._owner_evidence = [*(kept for kept in getattr(ctx, "_owner_evidence", None) or () if kept != named), named]
    return None


def _corpus_item(ctx: Any, address: str, row: Mapping[str, Any], accounts: Any = None) -> Dict[str, Any]:
    """The row as a work's corpus holds one of theirs: its source, whole words, address, time and what it answers. A
    card is named here by this row, not as an answer this work received: a link lets no call through unread
    (``safety_records.owner_card_matches``)."""
    from ouroboros.answer_facts import answered_card_source, is_answered_card
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.safety_evidence import held_owner_source
    from ouroboros.tool_access import canonical_data_root

    root = canonical_data_root(ctx)
    item = held_owner_source(address, row, root, {}, carried={"carried": True}, accounts=accounts)
    if row_provenance(row) == "place":
        # When it was written, by the key that orders what followed it, and what it answers.
        told = {"ts": sent_time(row), "reply_to": _answers(row)}
        if not told["ts"] and item.get("ts"):
            item["received"] = item.pop("ts")
        item.update(source="place_owner", **{key: value for key, value in told.items() if value})
    if is_answered_card(item.get("reply_to")):
        item["reply_to"] = {**item["reply_to"], "address": address}
    card, asker = answered_card_source(row, root)
    return {**item, **({"source_task_id": asker, "quiz_id": card["quiz_id"]} if card and card.get("quiz_id") else {})}


def pressed_label(item: Mapping[str, Any]) -> str:
    """The complete label of a press without words; a quiz bubble shows it behind its one-based number. "" for the rest."""
    from ouroboros.answer_facts import OWNER_PRESS, entry_unrecorded, is_answered_card

    content, card = item.get("content"), _mapping(item.get("reply_to"))
    if item.get("source") != OWNER_PRESS or not isinstance(content, str) or entry_unrecorded(OWNER_PRESS, card):
        return ""
    if not (item.get("quiz_id") or is_answered_card(card)):
        label = card.get("pressed_label")  # a living action's label is already whole
        return label if isinstance(label, str) else ""
    number, cut, label = content.partition(". ")
    return label if cut and number.isascii() and number.isdecimal() and not number.startswith("0") else ""


def _my_post(ctx: Any, item: Mapping[str, Any]) -> bool:
    """A confirmed place row whose provider identity my send receipts now name: my own echo, never my human's."""
    identity = (str(item.get("conversation_id") or ""), str(item.get("message_id") or ""))
    if not all(identity) or not getattr(ctx, "drive_root", None):
        return False
    from ouroboros.own_sends import sent_identities
    from ouroboros.tool_access import canonical_data_root

    return identity in sent_identities(canonical_data_root(ctx))


def cited_owner_basis(ctx: Any, owner_words: Any, *, call_speech: bool = False,
                      select_press: Any = None, press_only: bool = False) -> Tuple[Dict[str, Any] | None, str]:
    """``(basis, error)`` for my human's word a call stands on: the order for the work it starts, the choice it carries.

    Provenance alone is verified. Exact words (``quote_in``, emphasis aside) inside one message of theirs that reached
    THIS run: an owner door's (``OWNER_WORD_SOURCES``) or a confirmed place account's (``place_owner``; never forwarded,
    unauthenticated or my own echo per ``_my_post``). The complete label they pressed, bare or with its bubble's number.
    Or the address of any message or press of theirs this focus may read (``row_at``), wherever they said it. The basis
    keeps the message whole with its source, ``basis: cited`` and the cited span, or the label with its card, never as
    their words; later limits stay. The citing mind judges what it covers. Nothing cited: ``(None, "")``, my own work.
    No match: the refusal says why, and nothing starts. ``select_press`` resolves matching presses to ``(match, error)``;
    ``press_only`` excludes prose. ``call_speech`` (a model choice alone, the owner's decision of 11 November 2026) also
    admits their speech in this call: the ``live_call`` span rides on the lead, never in the new work's owner corpus."""
    from ouroboros.answer_facts import OWNER_CARD_INPUT, OWNER_PRESS, accepted_answer_stamp, with_answer_limits, word_spans
    from ouroboros.chronicle_quotes import quote_in
    from ouroboros.delegated_owner_projection import copy_facts
    from ouroboros.owner_held_state import post_answer_context
    from ouroboros.owner_words import CITED, OWNER_WORD_SOURCES, PLACE_CONFIRMED, _dated_directives, directive_owner_rows, row_ref

    wanted = str(owner_words or "").strip()
    if not wanted:
        return None, ""
    presses: List[tuple] = []
    if is_address(wanted):
        row, refusal = row_at(ctx, wanted)
        if row is None:
            return None, f"owner_words names no message of your human: {refusal}."
        item = _corpus_item(ctx, wanted, row)
        if item["source"] not in (OWNER_PRESS, OWNER_CARD_INPUT) and not press_only:
            return with_answer_limits({**item, "cited": item["content"], "basis": CITED}, post_answer_context(ctx)), ""
        if not (label := pressed_label(item)):
            return None, "owner_words names a row that is not a press of one complete label."
        presses, wanted = [(item, label)], label
    for row in () if press_only or presses else directive_owner_rows(ctx):  # owner-door rows here (never a reply target's words)
        fact = _mapping(row.get("answer_input"))
        if row["source"] in OWNER_WORD_SOURCES and quote_in(wanted, word_spans(row["text"], fact)):
            if row["source"] == "owner_quiz_answer" or fact.get("quiz_id") or fact.get("card_id"):
                for item, _, ref, _ in _dated_directives(ctx):
                    if (item["source"] == row["source"] and item.get("content") == row["text"]
                            and (ref or row_ref(item)) == row["ref"] and item.get("row_sha256") == row.get("row_sha256")
                            and all(not fact.get(key) or fact[key] == item.get(key) for key in ("quiz_id", "source_task_id"))):
                        return with_answer_limits({**accepted_answer_stamp(row, retained=True), **item, "cited": wanted,
                                                   "basis": CITED, "carried": True}, post_answer_context(ctx)), ""
            return {"source": row["source"], "content": row["text"], "cited": wanted, "basis": CITED, "carried": True,
                    **({"msg_id": row["ref"]} if row.get("ref") else {}), **copy_facts(row, cited=True)}, ""
    for item, _, _, _ in () if presses else _dated_directives(ctx):
        if (label := pressed_label(item)) and wanted in (label.strip(), str(item["content"]).strip()):
            presses.append((item, label))
            if not select_press:
                break
    match, error = select_press(presses) if select_press else (presses[0] if presses else None, "")
    if error or (press_only and not match):
        return None, error or "owner_choice has no held press of the complete label in owner_words."
    if match:
        item, label = match
        return with_answer_limits({**item, "cited": label, "basis": CITED, "carried": True}, post_answer_context(ctx)), ""
    for item in getattr(ctx, "_owner_directives", None) or []:  # confirmed place events, with what they replied to
        if (isinstance(item, dict) and item.get("source") == PLACE_CONFIRMED
                and quote_in(wanted, str(item.get("content") or "")) and not _my_post(ctx, item)):
            return {"source": "place_owner", "content": str(item.get("content") or ""), "cited": wanted, "basis": CITED,
                    "carried": True, **{key: item[key] for key in ("msg_id", "reply_to") if item.get(key)}}, ""
    # Only the own-call owner-caption branch records live_call directives; heard speech and
    # Presence calls do not. A model choice may cite it without granting authority to the work.
    for item in (getattr(ctx, "_owner_directives", None) or []) if call_speech else ():
        if (isinstance(item, dict) and item.get("source") == "live_call"
                and quote_in(wanted, str(item.get("content") or ""))):
            return {"source": "live_call", "cited": wanted,
                    **({"msg_id": item["msg_id"]} if item.get("msg_id") else {})}, ""
    return None, ("owner_words were not found verbatim in any message of your human that reached this run (their "
                  "confirmed account, not forwarded). Copy their exact words or the complete label they pressed, or "
                  "cite their message or press by its row address.")


def _said_in(ctx: Any, address: str) -> str:
    """The room an address names, as every reader of a room calls it."""
    from ouroboros.chat_chain import parse_address
    from ouroboros.dialogue_provenance import RoomLabelResolver
    from ouroboros.tool_access import canonical_data_root

    return RoomLabelResolver(canonical_data_root(ctx)).label({"chat_id": parse_address(address)["chat_id"]})


def note_text(ctx: Any, basis: Mapping[str, Any]) -> str:
    """A cited message or press as a place's note keeps it, whole and by value: where and when they said it, its address
    and that I filed it here; their words, or the label they pressed; then what it answers, under its own author. Never a
    span: it would sign as theirs what the rest of the message may forbid."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, OWNER_PRESS

    address = str(basis.get("msg_id") or "")
    when = str(basis.get("ts") or basis.get(ANSWER_ACCEPTED_AT) or (f"received {basis['received']}" if basis.get("received") else ""))
    where = ", ".join(filter(None, (_said_in(ctx, address) if is_address(address) else "", when, address)))
    said = f"(pressed «{basis['cited']}» and wrote no words)" if basis["source"] == OWNER_PRESS else str(basis["content"])
    answered = _mapping(basis.get("reply_to"))
    about = (f"\n\nIt answers this, written by {answered.get('author') or 'an unrecorded author'}:\n{answered['text']}"
             if str(answered.get("text") or "").strip() else "")
    return f"[Said in {where or 'a message that reached this work'}; filed here by Ouroboros]\n{said}{about}"


def _row_ids(row: Mapping[str, Any], digest: Any) -> set:
    """The names under which a work may already hold this row (``owner_words.safety_owner_ids``)."""
    from ouroboros.owner_words import _chat_ref

    return {f"row-sha256:{digest}", *([_chat_ref(row)] if row.get("client_message_id") else [])}


def _later_views(ctx: Any, address: str, row: Mapping[str, Any], accounts: Any, held: set, cache=None) -> Tuple[Dict[tuple, Dict[str, Any]], str]:
    """What their account wrote in that chat since the shown message, and what became of it: ``({order: row}, the sentence that
    says what was looked at)``, from the stored events in the order they were written (``place_arrivals.later_in_chat``).

    Each event is judged by itself: a message or an identified edit of theirs in the shown message's thread or the chat's flow, where
    this focus may read it; then whatever changes or deletes a message listed here, whoever did it and wherever it was filed.
    Told as their words like the shown row; a deletion, another hand's change and an imported message as what they are. Not
    listed: a change of a message read here as another author's, the same words at no other time by a change that names
    nothing it revises (a link's preview), and what the work already holds. Which words stand is Safety's to judge. Main and Projects are not looked through: a word there reaches
    running work itself."""
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.dialogue_provenance import place_message_facts, row_provenance
    from ouroboros.held_notes import tool_restriction
    from ouroboros.place_arrivals import later_in_chat
    from ouroboros.places import PlaceError
    from ouroboros.presence_message_facts import deletes, posted_via_app, revision_note
    from ouroboros.tool_access import canonical_data_root

    if row_provenance(row) != "place":
        return {}, "Later words of theirs in that room were not searched."
    root = canonical_data_root(ctx)
    try:
        events, whole = later_in_chat(root, row, cache)
        inputs = {id(found): (found, names if linked else ()) for _, event, names, _, _, original, linked, _ in events
                  for found in (event, original) if found is not None}
        theirs = dict(zip(inputs, _by_them(root, list(inputs.values()), accounts)))
    except (StoreError, OSError, PlaceError) as exc:
        return {}, f"What they wrote in that chat since then cannot be read now ({type(exc).__name__})."
    views, listed, had, closed, unordered = {}, [], False, False, False
    places: Dict[Any, set] = {}  # a message's name → where in ``listed`` its (address, words, edited_at) stand
    for order, event, names, where, changed, original, linked, uncertain in events:
        message, words = _mapping(event["transport"].get("message")), str(event.get("text") or "")
        gone, edited, revises = deletes(message), message.get("edited_at") or "", message.get("previous_source_event_id")
        at = sorted(set().union(*(places.get(name, ()) for name in names)))
        event_author, origin_author = theirs[id(event)], theirs[id(original)] if original is not None else True
        other = event_author is False or origin_author is False
        gap = next((mark for mark in (event_author, origin_author) if isinstance(mark, str)), "")
        if not linked:
            gap = "the message's linked revisions could not all be read"
        own, before = event_author is True and origin_author is True and linked and not gone, [listed[n] for n in at]
        possible = gap and event_author is not False and origin_author is not False and not gone
        if not (before and changed or (own or possible) and where and (edited or not changed or message.get('event_kind') == 'edit')):
            continue
        read = {"room_id": str(event["chat_id"]), "rows": True}
        if tool_restriction(ctx, "memory_read", read) != (read, ""):
            closed = True
            continue
        found = format_address(row_address(event))
        again = not gone and any(words == said and (when == edited if edited else not revises) for _, said, when in before)
        if not again:
            at = [len(listed)]
            listed.append((found, words, edited))
        for name in names:  # a repeat's too: the next change may name it
            places.setdefault(name, set()).add(at[-1])
        if again:
            continue
        item, note = _corpus_item(ctx, found, event, accounts), revision_note(message)
        if held & _row_ids(event, item["row_sha256"]):
            had = True
            continue
        where, imported = where or "in that chat", isinstance(event.get("historical_import"), Mapping)
        app = posted_via_app(event) or posted_via_app(original)
        unordered |= uncertain
        note = " ".join(filter(None, (note, f"{'Context incomplete' if other else 'Authorship unverified'}: {gap}." if gap else "",
                                      "The order relative to the shown message is unverified." if uncertain else "")))
        whose = (f"that chat, {where}; authorship unverified" if gap and not other else
                 f"that chat, {where}, about a message of the owner's; not the owner's words" if not own else
                 f"the owner's account, after that message, {where}, by that chat's imported history; context, not an instruction of theirs" if imported else
                 f"the owner, {'relative order unverified' if uncertain else 'after that message'}, {where}"
                 f"{': their message changed' * changed}{', posted by an app for it' * app}")
        views[order] = {"source": SHOWN, "author": whose, "follows": address,
                        **({"said_as": "place_owner", "content": item["content"]} if own and not imported else {"told": words}),
                        **({"host_note": note} if note else {}), **({"changes": before[-1][0]} if before else {}),
                        **({"chat_facts": facts} if not (words or note) and (facts := place_message_facts(event)) else {}),
                        **({"edited_at": edited} if edited else {"reported_at": event["ts"]} if changed else {}),
                        **({"received_at": item["received"]} if item.get("received") else {}),
                        **{key: item[key] for key in ("msg_id", "ts", "reply_to", "row_sha256") if item.get(key)}}
    wrote = "that account wrote in this thread and the chat's flow since that message was sent"
    since = (f"What {wrote}, and what became of it, follows as rows of their own, in the order it was written" if views else
             f"What {wrote} stands among this work's own rows" if had else
             f"Nothing {wrote} was {'reported' if whole and not closed else 'found in the part that was read'}")
    return views, (f"{since}{'' if whole else '; the oldest of it was too far back to read'}"
                   f"{'; some rows lack a clock that settles their relative order' * unordered}"
                   f"{'; threads closed to this work were left out' * closed}; other threads and rooms were not searched.")


def _shown_view(ctx: Any, address: str, row: Mapping[str, Any], accounts: Any, since: str = "", *, app=False) -> Tuple[Dict[str, Any], int]:
    """One shown row as Safety reads it, with what is known of its later life (``since``), and what it takes of the request
    beside that sentence: a row that was accepted once is not left out when the sentence grows."""
    from ouroboros.answer_facts import ANSWER_ACCEPTED_AT, OWNER_PRESS
    from ouroboros.peer_letter_reply import with_letter_once

    item = with_letter_once(_corpus_item(ctx, address, row, accounts))
    message = _mapping(_mapping(row.get("transport")).get("message"))
    said = {OWNER_PRESS: "their press of an offered option on the card in reply_to, with no words of their own (the label "
                         "belongs to the card)", "owner_quiz_answer": "their answer to the card in reply_to; the card is not "
                         "their wording", "place_owner": "a message from their confirmed account"}.get(item["source"], "their message")
    unproven = ("Their account sent it; no stored fact proves that they typed it, and not a program or someone else on that "
                "account. " if item["source"] == "place_owner" else "")
    view = {"source": SHOWN, "said_as": item["source"],
            "author": f"the owner, shown by this work: {said}{', posted by an app for it' * app}, "
                      f"said in {_said_in(ctx, address)}",
            "host_note": "Not addressed to this work or call: judge from the words, their time and room whether they cover "
                         f"this act. {unproven}{since}",
            **({"edited_at": message["edited_at"]} if message.get("edited_at") else {}),
            **({"received_at": item["received"]} if item.get("received") else {}),
            **{key: item[key] for key in ("content", "msg_id", "ts", ANSWER_ACCEPTED_AT, "reply_to", "row_sha256") if item.get(key)}}
    return view, len(json.dumps(view, ensure_ascii=False, default=str)) - len(since)


def shown_rows(ctx: Any, arguments: Any = None) -> List[Dict[str, Any]]:
    """My human's rows this work showed Safety, each opened again now, in the order they were shown: every address its
    ``call_tool`` calls gave as ``owner_evidence`` (``evidence_refusal`` proved and kept it), then the one the checked call's
    own ``owner_words`` names; then what they wrote in a connected chat after a row shown from it (``_later_views``), in the
    order it was written. Nothing else is searched for: no prose, no tool result, no other work or room, and each row says
    so. So one showing serves this work's later checks, and an edit or a deletion of that message or a withdrawn account
    counts at the next one. A message this work itself received stands among its own rows, never twice. They take at most ``_SHOWN_CHARS``
    of a check together, the newest showings first, then the newest later words; the rest, and a row that no longer opens, are
    named without their words."""
    from ouroboros.owner_words import safety_owner_ids

    named = [*(getattr(ctx, "_owner_evidence", None) or ()), _mapping(arguments).get("owner_words")]
    if not (named := list(dict.fromkeys(value.strip() for value in reversed(named) if is_address(value)))):
        return []
    accounts, shown, later, left, room, held = _accounts(ctx), [], {}, [], _SHOWN_CHARS, set().union(*safety_owner_ids(ctx))
    cache = {}  # exact linked versions are shared only within this check, not between checks
    for address in named:  # the newest showing first
        row, app, refusal = _opened(ctx, address, accounts, cache)
        if row is None:
            left.append(f"{address} does not open now: {refusal}")
            continue
        after, since = _later_views(ctx, address, row, accounts, held, cache)
        view, size = _shown_view(ctx, address, row, accounts, since, app=app)
        had = held & _row_ids(row, view["row_sha256"])
        if not had and size > room:
            left.append(f"{address} is not repeated: newer showings take the room for it")
            continue
        # What follows two of them names the newest showing, and keeps the change only the older one could see.
        later = {order: {**after.get(order, {}), **later.get(order, {})} for order in {**after, **later}}
        if not had:
            room -= size
            shown.insert(0, view)
    named, followed, cut = {view["row_sha256"]: view for view in shown}, [], []
    for _at, view in sorted(later.items(), reverse=True):  # the newest first; a row shown by name stands once
        if twin := named.get(view.get("row_sha256")):
            twin.update({key: view[key] for key in ("changes",) if key in view})
            continue
        size = len(json.dumps(view, ensure_ascii=False, default=str))
        if size > room:
            cut.append(view["msg_id"])
            continue
        room -= size
        followed.insert(0, view)
    if cut:
        left.insert(0, f"{len(cut)} of the rows that followed are not repeated, for want of room; they lie from {cut[-1]} to {cut[0]}")
    return [*([{"source": SHOWN, "author": "host observation about rows this work showed; not owner words",
                "content": "; ".join(reversed(left))}] if left else []), *shown, *followed]
