"""One request the host composes prints an owner body once; every other row keeps its stamp, delivery and authority and
points there. A session may read a body again beside it: its native history, or an earlier prompt's fragment the engine
adds to a fresh session (``delegate_continuation.continuation_words``), which the host never cuts by prose.

Proof of a copy is a recorded identity, never a mail id or equal words: another row of the same captured event with
the same words, led by the event's own physical row (``_body_groups``); a body another complete host block of the same
request showed whole (``capture_rows``: a fresh start's assignment for its tail, a continuation's prompt for its
assignment); a door's or Continue's objective, or the predecessor brief, holding them (``project_objective``,
``project_authority``); a Reply target whose own host address names a row this input shows whole (``_replied_row``)
or the other view of that message printed whole above, the same authored bytes by each view's producer (``_views``;
in another block of the request, by the proof ``capture_rows`` recorded of it); an older cite by its basis and the one addressed physical row of its corpus, or, once an older Continue stripped it,
through that same row and basis in its own Continue line (``with_cited_events``). Only words share: files, a Reply's
cited passage and the message it answers stay named under each row's own stamp. Compiled orders project only when
scheduled with ``WORK_ORDER_PROJECTION``; Safety reads its rows unchanged (``owner_words.safety_sources``)."""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

COPY_EVENT = "copied_owner_event_sha256"  # presentation only; not a corpus identity or a Safety source (it only withholds: unconfirmed_words)
CONTINUE_SPANS = "continuation_objective_word_spans"
WORK_ORDER_PROJECTION = "work_order_owner_body_projection"
REPLY_ADDRESS = "reply_address"  # the message a whole-message Reply answers; presentation only, as COPY_EVENT is
WORK_CARD_REPLY = "work_card_reply"  # accepted card context beside an inherited row, never part of its identity
COPY_WORDS = "copied_owner_words_chars"  # how long the words are (all the text if no door's note follows); presentation only too
CARD_FACTS = "answered_card_facts"  # what an answer's own snapshot gives beyond its card (``reply_context``); presentation only
# A Reply target's producer's proof that its text opens with its message's authored words (``chat_references.
# authored_source``): the row digest, word count in characters and word digest. A whole read also records its author.
AUTHORED_SOURCE = "authored_source"
PEER_CAPTURE = "peer_letter_capture"  # context alone: accepted words bound to the exact letter part
PEER_REFERENCE = "peer_letter_reference"
PEER_BODY_POINTER = "_peer_body_pointer"  # ephemeral render fact: another block in this request holds the exact body
SPOKEN = "recognized_speech"  # which recognition of speech in a call the words are (``owner_source.SPEECH``); presentation only
# What a row keeps wherever it is carried by value, and a twin of it supplies: no part of its identity.
REPLY_FACTS = (REPLY_ADDRESS, "reply_beside", CARD_FACTS, AUTHORED_SOURCE, PEER_CAPTURE, PEER_REFERENCE, SPOKEN)
_CARD_TEXT = "answered_card_text"  # a card's text before its answer's facts (``with_card_facts``); presentation only
_ATTACHMENTS = ("[ATTACHMENTS]\n", "\n[END_ATTACHMENTS]")  # candidate suffix of a door note, not attachment evidence
_PLAIN = {"origin_message", "initial_user", "owner_mailbox", "direct_incoming", "room_message", "marked_message"}
_SHAPED = ("answer_input", "card", "input_source", "quiz_id", "placeholder_text")  # bytes a pointer never stands for
_SAME_WORDS = "(Host: this message's authored words, printed above under this same stamp in this input.)"


def _digest(value):
    return value if isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value) else ""


def _sha(text):
    from ouroboros.recorded_text import sha256_recorded

    return sha256_recorded(text)


def _door_cuts(text):
    """``text`` whole, then each beginning of it that a door's note of staged files would follow
    (``server_owner_routing.mailbox_attachment_note``, a direct turn's own): candidates for a check against the hash its
    source recorded (``copy_fields``), never a cut by themselves, since my human may write the same marker."""
    note, text = "\n\n" + _ATTACHMENTS[0], str(text or "")
    yield text
    while note in text:
        text = text.rpartition(note)[0]
        yield text


def _heads(text, words=None):
    """``text`` whole, then, where the host recorded how long my human's words are in it (``COPY_WORDS``: the beginning
    whose hash its source recorded, a door's note of files after it), those words alone. A marker cuts nothing."""
    text, words = str(text or ""), int(words) if isinstance(words, str) and words.isdigit() else words
    yield text
    if type(words) is int and 0 < words < len(text):  # a corpus row keeps it as its decimal text
        yield text[:words]


def _closes_with_note(text):
    """Whether ``text`` ends as a door's note does (its closing marker, then the host's image lines at most)."""
    _before, note, after = str(text or "").rpartition(_ATTACHMENTS[1])
    return bool(note) and not any(line.strip() and not line.startswith("[") for line in after.split("\n"))


def _words(text, words=None, recorded=()):
    """The ``_heads`` a pointer may stand for: the recorded words before a note, else the whole unless it closes as a
    door's note does, so the files a row names stay under its own stamp even where another printing names the same.
    ``recorded``: the event's words a printing's ``COPY_WORDS`` proved (``_recorded``); those exact bytes are words."""
    heads = list(_heads(text, words))
    yield from heads[1:] or [head for head in heads if head in recorded or not _closes_with_note(head)]


def _noted_after(text, head, recorded=()):
    """Whether ``text`` is ``head``, another printing's whole words, then a door's note closing it: the boundary is that
    printing's length, a fact of the same recorded event; the note's form only narrows what may share."""
    text = str(text or "")
    return (bool(head.strip()) and text.startswith(head) and (head in recorded or not _closes_with_note(head))
            and text[len(head):].startswith("\n\n" + _ATTACHMENTS[0]) and _closes_with_note(text))


def _holds(text, head, words=None):
    """Whether ``text``, a printing of the event ``head`` was printed from, holds ``head`` whole at its beginning: one of
    its own ``_heads``, or ``head`` with a door's note after it (``_noted_after``)."""
    return head in set(_heads(text, words)) or _noted_after(text, head)


def _shared(text, whole, *, stripped=False, words=None, whole_words=None, recorded=()):
    """The words of ``text`` (``_words``) that ``whole``, another printing of the same event, holds too: one of its own
    ``_words``, else one of them followed in ``text`` by a door's note alone (``_noted_after``; '' when the words differ).
    ``words``/``whole_words``: each printing's ``COPY_WORDS``; ``recorded``: the event's (``_recorded``). ``stripped``:
    white space at an edge aside; the note follows the other printing's exact bytes, its last line break included."""
    heads = [head for head in _words(whole, whole_words, recorded) if head.strip()]
    held = [head.strip() if stripped else head for head in heads]
    found = next((head for head in _words(text, words, recorded) if head.strip() and (head.strip() if stripped else head) in held), "")
    return found or next((str(text)[:len(head)] for head in heads if _noted_after(text, head, recorded)), "")


def mail_copy_event(entry):
    """A typed ingress reference from the mailbox writer, never an id parsed out of a delivery key. It names the words:
    a Reply leaves them standing, and staged files add the door's note after them (``_heads``)."""
    from ouroboros.project_dialogue import _text_sha256, owner_message_ref_is_valid

    ref, text = entry.get("origin_message_ref"), entry.get("text")
    files = entry.get("attachment_manifest") or entry.get("attachment_manifest_ref")
    if (entry.get("kind") == "owner_text" and not entry.get("origin_suppressed")
            and not any(entry.get(key) for key in ("late_answer", "quiz_delivery", "card_delivery", "card_press"))
            and owner_message_ref_is_valid(ref) and ref.get("chat_id", 0) > 0
            and entry.get("client_message_id") in (None, "", ref["client_message_id"]) and isinstance(text, str)
            and any(ref["text_sha256"] == _text_sha256(words) for words in (_door_cuts(text) if files else (text,)))):
        return _digest(ref.get("row_sha256"))
    return ""


def door_words(ref, text):
    """How long my human's words are in ``text`` by the hash its typed ingress reference ``ref`` recorded of them
    (``text_sha256``): ``{COPY_WORDS: n}`` for the longest beginning with that hash, before a door's note of staged files
    or all the text where none follows; {} when no beginning has it. A marker alone proves nothing."""
    from ouroboros.project_dialogue import _text_sha256, owner_message_ref_is_valid

    if not (owner_message_ref_is_valid(ref) and isinstance(text, str)):
        return {}
    words = next((len(head) for head in _door_cuts(text) if _text_sha256(head) == ref["text_sha256"]), 0)
    return {COPY_WORDS: words} if words else {}


def copy_fields(entry):
    """What a row of a mailbox entry keeps of the event its words copy (``mail_copy_event``): the event, and how long the
    words are (``door_words``). {} when the entry proves no copy. Presentation only, as ``COPY_EVENT`` is."""
    if not (event := mail_copy_event(entry)):
        return {}
    return {COPY_EVENT: event, **door_words(entry["origin_message_ref"], entry["text"])}


def copy_facts(row, *more, cited=False):
    """The presentation facts a row built from ``row`` keeps of the event its words copy (``COPY_EVENT``, ``COPY_WORDS``)
    and of ``more`` such keys, each where ``row`` has one: never a corpus identity or a Safety source. ``cited``: ``row``
    is the printing a cite quotes, so its own physical digest, where it has one, is the event the cite copies."""
    facts = {COPY_EVENT: (cited and row.get("row_sha256")) or row.get(COPY_EVENT)}
    facts.update((key, row.get(key)) for key in (COPY_WORDS, *more))
    return {key: value for key, value in facts.items() if value}


def _event(row):
    physical, copy = _digest(row.get("row_sha256")), _digest(row.get(COPY_EVENT))
    return "" if physical and copy and physical != copy else physical or copy


def unconfirmed_words(row, unconfirmed):
    """Whether ``row``'s words are an event ``unconfirmed`` names (``owner_words.unconfirmed_place_rows``): its own
    physical row, else the event a copy without one copies (``COPY_EVENT``). This only withholds authority; the copy
    never takes that row's identity, quote handle or files from it."""
    return (row.get("row_sha256") or row.get(COPY_EVENT)) in unconfirmed


def _plain(row):
    """Whose words alone may point at the same event's bytes: its stamp (where it went included), files line and cited
    passage stay beside the pointer (``owner_words.words_block``); a form, card or placeholder never shares."""
    return row.get("source") in _PLAIN and not any(row.get(key) for key in _SHAPED)


def _recorded(rows):
    """Per event, the words a printing of it recorded by its source's hash (``COPY_WORDS``, all its text where no note
    follows): my human's own bytes, whatever they close with, so a printing of exactly them is words too (``_words``).
    One pass; a printing without that record (an older or a cited row) adds nothing, whatever its text shows."""
    found = {}
    for row in rows:
        text, words = row.get("text"), row.get(COPY_WORDS)
        words = int(words) if isinstance(words, str) and words.isdigit() else words  # a corpus row keeps decimal text
        if (_plain(row) and isinstance(text, str) and type(words) is int and 0 < words <= len(text)
                and (event := _event(row))):
            found.setdefault(event, set()).add(text[:words])
    return found


def proved_words(known, text, origin):
    """What ``known``, the corpus row of one physical row (``loop_messages._record_owner_directive``), keeps of a later
    delivery of that row the corpus does not add (the exact ``text`` it was delivered as, its ``origin``): where that
    delivery's source hash proved my human's words end (``COPY_WORDS``, ``copy_fields``), when both name the same event
    and ``known`` holds exactly those words with no record of its own; else {}. The door's row keeps its own mail's
    proof, so words closing as a door's note does still point (``_recorded``); a marker alone proves nothing."""
    words = origin.get(COPY_WORDS)
    if (COPY_WORDS not in known and type(words) is int and isinstance(text, str) and 0 < words <= len(text)
            and known.get("content") == text[:words] and (event := _event(origin)) and event == _event(known)):
        return {COPY_WORDS: str(words)}  # decimal text, as the corpus keeps every origin value
    return {}


def _printed(row, typed_stamps=True):
    """Kind and stamp as printed, body before display escaping for the exact version and frame keys."""
    from ouroboros.answer_facts import _mapping, flat_answer_view
    from ouroboros.owner_words import words_block, words_stamp

    source = flat_answer_view(_mapping(row.get("answer_input")), row.get("source"), "")[0]
    stamp = words_stamp({**row, "source": source}, typed_stamps=typed_stamps)
    return source, stamp, words_block(row, typed_stamps=typed_stamps, raw=True).removeprefix(stamp + "\n")


def _pointed(row, stamp, words):
    """The row with a pointer for ``words``, the head of its text shown under ``stamp``; its own file note stays."""
    return {**row, "text": f"(Host: same recorded text as {stamp} in this input.)" + row["text"][len(words):]}


def _told(row, told, typed_stamps=True):
    """``row`` as a pointer to its whole block that another host part of this request printed under this very stamp
    (``told_rows``), or ``None``: that version, or an answered card as it was printed before its answer's facts
    (``with_card_facts``), which then follow the pointer, so the question and answer are not printed twice."""
    from ouroboros.peer_letter_reply import captured, is_key

    peer = is_key(row.get("ref"))
    if peer and not captured(row):
        return None  # a block that printed the same unavailable fact did not print the source
    if row_version(row, typed_stamps) in told:
        added = ""
    elif _CARD_TEXT in row and row_version({**row, "text": row[_CARD_TEXT]}, typed_stamps) in told:
        added = row["text"][len(row[_CARD_TEXT]):]
    else:
        return None
    return {**row, "source": _printed(row, typed_stamps)[0], "answer_input": None,
            **({PEER_BODY_POINTER: True} if peer else {}),
            "text": "(Host: full text under this same stamp in this request's message.)" + added}


def _body_groups(rows, typed_stamps=True):
    """``(event, leader, [(copy, its shared words)], the leader's stamp)`` per recorded event: the words are shown once,
    under a leader no other row's stamp repeats, the event's own physical row where this input holds it."""
    from ouroboros.owner_words import words_stamp

    stamps = [words_stamp(row, typed_stamps=typed_stamps) for row in rows]
    uses, groups, recorded = Counter(stamps), defaultdict(list), _recorded(rows)
    for i, row in enumerate(rows):
        if event := _event(row):
            groups[event].append(i)
    for event, indices in groups.items():
        able = [i for i in indices if _plain(rows[i]) and isinstance(rows[i].get("text"), str)
                and rows[i]["text"].strip() and uses[stamps[i]] == 1]
        if able:
            lead = next((i for i in able if _digest(rows[i].get("row_sha256")) == event), able[0])
            copies = [(i, _shared(rows[i].get("text"), rows[lead]["text"], words=rows[i].get(COPY_WORDS),
                                  whole_words=rows[lead].get(COPY_WORDS), recorded=recorded.get(event, ())))
                      for i in indices if i != lead and _plain(rows[i])]
            yield event, lead, [(i, words) for i, words in copies if words], stamps[lead]


def _reply_index(rows, shown, stamps, anchors):
    """Read once per input what a Reply's target may name: by time, the rows printed whole under a stamp no other row
    repeats (``_replied_row``); by body, the bodies another host block showed whole (``_replied_anchor``)."""
    uses, by_time, by_body = Counter(stamps), defaultdict(list), defaultdict(list)
    for i, row in enumerate(rows):
        if shown[i] is row and _plain(row) and uses[stamps[i]] == 1:
            by_time[str(row.get("ts") or "")].append(i)
    for (event, digest), anchor in anchors.items():
        by_body[digest].append((event, anchor))
    return by_time, by_body


def _replied_row(target, rows, by_time):
    """The one whole row of this input a Reply's target names: the target's own host address (the locator its capture
    resolved), with that row's time and digest, and the exact same words; ``None`` when any part is unproven."""
    from ouroboros.chat_chain import parse_address

    try:
        address = parse_address(target.get("ref"))
    except ValueError:
        return None
    text, room = target.get("text"), address["chat_id"]
    found = [i for i in by_time.get(address["ts"], ()) if _holds(rows[i].get("text"), text, rows[i].get(COPY_WORDS))
             and str(rows[i].get("ref") or "").startswith((f"chat {room} / ", f"row:{room}@"))
             and _digest(rows[i].get("row_sha256")).startswith(address["row_sha256"])]
    return found[0] if len(found) == 1 and isinstance(text, str) and text.strip() else None


def _replied_anchor(target, by_body):
    """``_replied_row`` over the bodies a START showed whole (``_reply_index``): the stamp, or ''."""
    from ouroboros.chat_chain import parse_address

    try:
        address = parse_address(target.get("ref"))
    except ValueError:
        return ""
    text, room = target.get("text"), address["chat_id"]
    bodies = by_body.get(_sha(text), ()) if isinstance(text, str) and text.strip() else ()
    found = {anchor["stamp"] for event, anchor in bodies if anchor["ts"] == address["ts"]
             and event.startswith(address["row_sha256"]) and anchor["ref"].startswith((f"chat {room} / ", f"row:{room}@"))}
    return found.pop() if len(found) == 1 else ""


def _proved(row, recorded, anchors):
    """The words of ``row``'s event that a printing in this request proved by its source's hash: those of this block
    (``_recorded``), and the row's whole text where another host block printed exactly those bytes proved so
    (``capture_rows``)."""
    event, text = _event(row), str(row.get("text") or "")
    return {*recorded.get(event, ()), *([text] if (anchors.get((event, _sha(text))) or {}).get("words") else [])}


def project_rows(rows, *, typed_stamps=True, anchors=None, told=(), views=None):
    """Keep each provenance line (including unknown mail), sharing only a proven same-input body: this block's own
    leader, or one another complete host block of this request showed whole (``anchors``, ``start_anchors``; ``told``:
    the versions it printed whole under the same stamp). A Reply's target keeps its author, address and the passage
    cited beside the reply, and shares only a whole body shown above, or the authored words another view of the same
    message showed whole there: in this block (``_views``), or in another block of this request under this same stamp
    (``views``, by ``capture_rows``); each Reply names the target it answers."""
    from ouroboros.owner_words import REPLY_TARGET, words_stamp

    anchors, shown, recorded = anchors or {}, list(rows), _recorded(rows)
    stamps = [words_stamp(row, typed_stamps=typed_stamps) for row in rows]
    again = _views(rows)
    uses = Counter(stamp for i, stamp in enumerate(stamps) if i not in again)
    for *_led, copies, stamp in _body_groups(rows, typed_stamps):
        for i, words in copies:
            shown[i] = _pointed(rows[i], stamp, words)
    for i, row in enumerate(rows if anchors else ()):
        event, said = _event(row), _proved(row, recorded, anchors)
        if _plain(row) and (words := next((head for head in _words(row.get("text"), row.get(COPY_WORDS), said)
                                           if (event, _sha(head)) in anchors), "")):
            shown[i] = _pointed(row, anchors[(event, _sha(words))]["stamp"], words)
    for i, row in enumerate(rows if told else ()):
        if uses[stamps[i]] == 1 and (view := _told(row, told, typed_stamps)) is not None:
            shown[i] = view
    if replies := [i for i, row in enumerate(rows) if row.get("source") == REPLY_TARGET and shown[i] is row]:
        by_time, by_body = _reply_index(rows, shown, stamps, anchors)
        for i in replies:
            if (at := _replied_row(rows[i], rows, by_time)) is not None:
                shown[i] = _pointed(rows[i], stamps[at], rows[i]["text"])
            elif stamp := _replied_anchor(rows[i], by_body):
                shown[i] = _pointed(rows[i], stamp, rows[i]["text"])
            elif i in again and shown[again[i][0]] is rows[again[i][0]]:  # its words once; each view keeps its files, host lines
                shown[i] = {**rows[i], "text": _SAME_WORDS + rows[i]["text"][again[i][1]:]}
            elif views and (view := _view(rows[i]))[0] and views.get(view[1]) == stamps[i]:  # another block's view
                shown[i] = {**rows[i], "text": _SAME_WORDS + rows[i]["text"][view[0]:]}
    for i, row, target in _with_targets(rows):
        if target is not None and not row.get("reply_citation") and (i + 1 == len(rows) or rows[i + 1] is not target):
            stamp = words_stamp(target, typed_stamps=typed_stamps)  # printed beside another Reply; a citation names its own
            shown[i] = {**shown[i], "reply_beside": f"[Host reference: a reply to the message under {stamp} in this input.]"}
    return shown


def row_version(row, typed_stamps=True):
    """``delivery_key`` of a row as its section prints it whole."""
    source, _stamp, body = _printed(row, typed_stamps)
    return delivery_key(row, source, body, typed_stamps=typed_stamps)


def delivery_key(row, source, body, *, typed_stamps=True, ref=None):
    """One printed version of a row: its stamp (time, voice, kind, task, destination, a reply target's author), its
    reference, its physical digest and its exact body. Equal words under another stamp or address are another one."""
    from ouroboros.owner_words import words_stamp

    stamp = words_stamp({**row, "source": source, "ref": ""}, typed_stamps=typed_stamps)
    return _sha(json.dumps([str(row.get("ref") or "") if ref is None else ref, stamp, _digest(row.get("row_sha256")),
                            body], ensure_ascii=False))[:32]


def _authored(row):
    """``(chars, digest)``: how long the authored words opening a Reply target's text are, and its message's full digest,
    by its producer's proof (``AUTHORED_SOURCE``) where every part holds (the digest its host address names, the digest
    of exactly those characters); ``(0, "")`` otherwise. Equal words, a prefix or a line that reads like the host's
    prove nothing."""
    from ouroboros.chat_chain import parse_address

    fact, text = row.get(AUTHORED_SOURCE), row.get("text")
    if not isinstance(fact, dict) or not isinstance(text, str):
        return 0, ""
    try:
        named = parse_address(row.get("ref"))["row_sha256"]
    except ValueError:
        return 0, ""
    chars, digest = fact.get("chars"), _digest(fact.get("row_sha256"))
    if (type(chars) is int and 0 < chars <= len(text) and text[:chars].strip() and digest.startswith(named)
            and _digest(fact.get("sha256")) == _sha(text[:chars])):
        return chars, digest
    return 0, ""


def captured_reply_author(row):
    """Author recorded by a whole-source reader, not the label beside an older word-only proof."""
    author = row[AUTHORED_SOURCE].get("author") if _authored(row)[0] else None
    return author if isinstance(author, str) else ""


def _views(rows):
    """``{position: (its first view's position, how long the words they share are)}`` per Reply target viewing the same
    message as an earlier one of this input (whole and by a selected passage, ``owner_words._reply_body_key``): one host
    address and author, and each view's own proof (``_authored``) of the same physical row and the same authored bytes
    opening its text. What follows them in a view (the host's lines) and its files stay under its own stamp."""
    from ouroboros.owner_words import REPLY_TARGET

    first, again = {}, {}
    for i, row in enumerate(rows):
        chars, key = _view(row) if row.get("source") == REPLY_TARGET else (0, None)
        if chars and (lead := first.setdefault(key, i)) != i:
            again[i] = (lead, chars)
    return again


def _view(row):
    """``(chars, key)`` of a Reply target view by its own proof (``_authored``): how long its authored words are, and
    what names them in this request: its host address, author, its message's full digest and the digest of those words
    (its proof's own, which ``_authored`` checked against them); ``(0, None)`` without that proof."""
    chars, digest = _authored(row)
    return (chars, (row["ref"], str(row.get("author") or ""), digest, row[AUTHORED_SOURCE]["sha256"])) if chars else (0, None)


def named_by_adjacency(rows):
    """One stored list from before rows named their whole-message target (``REPLY_ADDRESS``), read as it was stored
    (``owner_words.task_governing_words``), never once merged with another list, as copies (the rows given stay as they
    are): a target names the row right before it only where one carrier brought both, that row is the one message (one
    physical row, or one reference, however many copies) that could answer since the last pair so named, and no row
    before the target names it itself. A merge keeps a message's first copy alone, so a target can stand after a row it
    never answered, never before its own: a row after it names nothing for it. Where more than one message is possible,
    nothing is inferred and the target stays a row of its own."""
    from ouroboros.owner_words import REPLY_TARGET

    def message(row):
        digest = _digest(row.get("row_sha256"))
        return ("row_sha256", digest) if digest else ("ref", row["ref"]) if row.get("ref") else ("row", id(row))

    def answers(row):  # a row with no record of what it answers, no selected passage and no card answer
        return row.get("source") != REPLY_TARGET and not any(row.get(key) for key in (
            "reply_citation", "answer_input", REPLY_ADDRESS, WORK_CARD_REPLY, "reply_beside"))
    out, able, named = [], set(), set()
    for row in rows:
        if (out and row.get("source") == REPLY_TARGET and row.get("ref") and not row.get("reply_view") and row["ref"] not in named
                and answers(out[-1]) and able == {message(out[-1])}
                and all(out[-1].get(key) == row.get(key) for key in ("carrier", "task_id"))):
            out[-1], able = {**out[-1], REPLY_ADDRESS: row["ref"]}, set()
        elif answers(row):
            able.add(message(row))
        fact = row.get("answer_input")
        named.update((row.get(REPLY_ADDRESS), fact.get("reply_address") if isinstance(fact, dict) else None))
        out.append(row)
    return out


def same_passage(prior, citation) -> bool:
    """Two carriers' records of one selected reply: the exact address and passage (offsets refer to the rendered
    body, so the selections are compared to each other, never to raw Markdown) and one source actor. Each reader
    labels a person its own way (``You`` and ``User [source=web]``), so the host's role for the replied row decides
    when both recorded it, else the label itself; an identity is never read out of a label."""
    actor = "role" if prior.get("role") and citation.get("role") else "author"
    return all(prior.get(key) == citation.get(key) for key in ("address", "excerpt", actor))


def _reply_body_key(address: Any, view: Any = None, author: Any = None) -> tuple:
    """A stored row can supply a whole-row notice and a distinct authored body (or no readable body)."""
    return str(address or ""), str(view or ""), str(author or "author not recorded") if view else ""


def _reply_bodies(rows: list) -> dict:
    from ouroboros.owner_words import REPLY_TARGET

    return {_reply_body_key(row["ref"], row.get("reply_view"), row.get("author")): row
            for row in rows if row["source"] == REPLY_TARGET}


def _carried_selection(citation: Any, bodies: dict, *, attachments: bool = False) -> dict:
    """Rejoin one reply's citation to its by-value source view, never to an ordinary Reply's display."""
    from ouroboros.answer_facts import _mapping

    citation = _mapping(citation)
    if not (address := citation.get("address")):
        return {}
    # An older field did not distinguish the target's views; never infer authored words from that row.
    author, view = citation.get("author") or "", citation.get("reply_view")
    body = bodies.get(_reply_body_key(address, view, author), {}) if view else {}
    return {"address": address, "author": author, "excerpt": citation.get("excerpt"), "text": body.get("text", ""),
            **({"attachments": body["attachments"]} if attachments and body.get("attachments") else {})}


def _with_targets(rows):
    """``(position, row, the message it replies to)`` per row of a printed set: the target the row's own record names,
    never the one beside it; else ``None``. A target no row names stands as its own row, so what is owed keeps it."""
    from ouroboros.owner_words import REPLY_TARGET

    def named(row):
        cited, answered = row.get("reply_citation") or {}, row.get("answer_input") or {}
        return [key for key in (_reply_body_key(cited.get("address"), cited.get("reply_view"), cited.get("author")),
                                _reply_body_key(answered.get("reply_address")), _reply_body_key(row.get(REPLY_ADDRESS))) if key[0]]
    bodies, keys = _reply_bodies(rows), [named(row) for row in rows]
    claimed = {key for row_keys in keys for key in row_keys}
    alone = {id(body) for key, body in bodies.items() if key not in claimed}
    for i, row in enumerate(rows):
        if row.get("source") != REPLY_TARGET or id(row) in alone:
            yield i, row, next((bodies[key] for key in keys[i] if key in bodies), None)


def named_parts(rows):
    """``rows`` as a flat section prints them, each whole Reply to a letter part naming that part by its locator
    (``peer_letter_reply.quote_context``) where the part's own block does not follow it: an earlier Reply's block of the
    same part stands for both (``owner_words._deduped``), or the list prints no targets (``owner_words.project_words``).
    The name comes from the row's own ``REPLY_ADDRESS``, so nothing is read; a line ``project_rows`` gave the row stays."""
    from ouroboros.peer_letter_reply import is_key, quote_context

    named = list(rows)
    for i, row in enumerate(named):
        part = row.get(REPLY_ADDRESS)
        if is_key(part) and not row.get("reply_beside") and (i + 1 == len(named) or named[i + 1].get("ref") != part):
            named[i] = {**row, "reply_beside": quote_context({"address": part}, True).strip()}
    return named


def frame_version(row, target=None, identity=None):
    """All that one live frame gives of a row: its identity (``owner_relay._member_identity``), whether it was addressed
    to this work or held as context (``owner_row_standing``) and where it went, its kind, words, fields, selected passage
    and files, and ``target``, the message it replies to, by its address, author, body and files. Neither a stamp's
    wording nor where a file is staged is part of it. A START's fact takes it from the rows its blocks printed, a
    placement from the quote its frame is made of: equal only when the START gave it all."""
    from ouroboros.chat_uploads import attachment_identity
    from ouroboros.context_input_selection import owner_row_standing
    from ouroboros.owner_relay import SOURCE_AVAILABLE, _member_identity
    from ouroboros.owner_words import OWNER_CARD_INPUT, OWNER_PRESS, unread_target
    from ouroboros.peer_letter_reply import captured as peer_capture, is_key as peer_key

    def given(one):
        source, _stamp, body = _printed({**one, "attachments": None})
        return [source if source in (OWNER_PRESS, OWNER_CARD_INPUT) else "", body, attachment_identity(one.get("attachments"))]
    carrier = str(row.get("carrier") or "")
    went = carrier.removeprefix("went to ") if carrier.startswith("went to ") else ""
    replied = [str(target.get(key) or "") for key in ("ref", "author", "reply_view")] + given(target) if target else []
    if target and peer_key(target.get("ref")):
        replied.append({"peer_letter_part_read": peer_capture(target) is not None})
    elif target and target.get(SOURCE_AVAILABLE) is True and target.get("text") == unread_target({**target, SOURCE_AVAILABLE: False}):
        replied.append(True)  # only values whose printable body could be the unread marker need a distinct key
    return _sha(json.dumps([*(identity or _member_identity(row)), owner_row_standing(row), went, *given(row), replied],
                           ensure_ascii=False))[:32]


def reply_coverage(row, target, identity):
    """A START that gave the exact whole Reply source covers its locator even if a fresh read fails. A locator's
    key is separate from the version of any full body, and never valid against a fresh successful read."""
    return "reply:" + frame_version(row, {"ref": target["ref"]}, identity=identity)


def _card_in_brief(block, reply):
    """An answered card in one line, for a reader whose work it was not about: whose it is, its address, its question's
    opening and its length, every option by its label, the pressed one with its detail and the part they quote, so that
    a typed "1" or "yes" keeps its meaning; "" where ``block`` is no record of the card."""
    from ouroboros.answer_facts import pressed_index, quoted_part
    from ouroboros.chat_references import _snippet

    if not isinstance(block, dict) or not str(block.get("question") or "").strip():
        return ""
    options, details = (value if isinstance(value := block.get(key), list) else [] for key in ("options", "option_details"))
    index = pressed_index(block)
    detail = str(details[index]).strip() if index is not None and 0 <= index < len(details) else ""
    pressed = f" (host record: my human pressed option {index + 1}{f': {detail}' if detail else ''})" if index is not None else ""
    pressed += f" {part}" if (part := quoted_part(block)) else ""
    offered = "; ".join(f"{n}. {label}" for n, label in enumerate(options, 1))
    return (f"[Answer to a card of {reply['author']}, {reply['ref']}: "
            f"{_snippet(block['question'])} [{len(reply['text'])} chars in full]{f' Options: {offered}.' if offered else ''}{pressed}]")


def answered_in_brief(found, reference, block):
    """``found``, one chat row's rows (``owner_words._chat_words``), for a reader that a global mark alone brings them to:
    my human's words stay whole, for a mark quotes a part and the condition can stand in the rest. What they answered,
    mostly my own and about other work, stands in one line: an ordinary message of mine as their row's own record gives
    it (``reference``: address, opening, length), a question card by its opening, options and press
    (``_card_in_brief``). An earlier message of theirs, a selected passage, a form, files and an
    unread target stay as they are."""
    from ouroboros.dialogue_provenance import relation_text

    target = found[1] if len(found) > 1 else {}
    if not target.get("text") or target.get("attachments") or found[0].get("reply_citation"):
        return found
    line = _card_in_brief(block, target) if target["ref"].startswith("quiz ") else (
        relation_text({"reply_to": reference}, model=True).strip() if reference.get("role") == "assistant"
        and reference.get("snippet") and target["ref"].startswith("row:") else "")
    return [{**found[0], "reply_beside": line}] if line else found


def reply_context(found, reference, block, asker):
    """``found``, one chat row's rows (``owner_words._chat_words``), with what that row's own record gives of the message
    it answers: beside the words, a work card as acceptance captured it (its address and preview: no task is read and
    nothing granted); on an answered card's row, what the answer's snapshot gives beyond it (``with_card_facts``)."""
    from ouroboros.chat_references import accepted_work_card
    from ouroboros.dialogue_provenance import relation_text
    from ouroboros.owner_quiz import answer_card_facts

    if str(reference.get("address") or "").startswith("task:"):
        found[0]["reply_beside"] = relation_text({"reply_to": reference}, model=True).strip()
        if len(found) == 1 and not block and "answer_input" not in found[0] and (card := accepted_work_card(reference)):
            found[0][WORK_CARD_REPLY] = card
    if block and len(found) > 1 and found[1]["ref"].startswith("quiz ") and (facts := answer_card_facts(block, str(asker or ""))):
        found[1][CARD_FACTS] = facts
    return found


def with_card_facts(rows, root):
    """``rows`` with each card my human answered that a row replies to (a ``REPLY_TARGET`` at ``quiz <id> of task
    <asker>``) closed by what its answer's frame gives beyond the card and words (``owner_quiz.answer_card_facts``): by the
    answer's own snapshot (``CARD_FACTS``), else as the host records that card at that address under ``root``. The card
    prints once by its address, so these do too; one neither records answered, or whose frame gives nothing more, stays as
    it is. A closed card keeps its own text beside (``_CARD_TEXT``), so a block that printed it before its answer is named, not printed again (``_told``)."""
    from ouroboros.owner_quiz import STATE_ANSWERED, answer_card_facts, quiz_states
    from ouroboros.owner_words import REPLY_TARGET

    states, closed = {}, []
    for row in rows:
        ref, facts = str(row.get("ref") or ""), row.get(CARD_FACTS)
        quiz, of, asker = ref.removeprefix("quiz ").partition(" of task ")
        if not facts and root is not None and row.get("source") == REPLY_TARGET and ref.startswith("quiz ") and of and asker:
            block = (states[asker] if asker in states else states.setdefault(asker, quiz_states(root, asker))).get(quiz) or {}
            facts = block.get("state") == STATE_ANSWERED and answer_card_facts(block, asker)
        if facts:
            row = {**row, "text": f"{row.get('text') or ''}\n{facts}", _CARD_TEXT: str(row.get("text") or "")}
        closed.append(row)
    return closed


def capture_rows(rows, evidence, *, typed_stamps=True, shown=None):
    """Record the versions of a whole block the caller is appending, as ``shown`` (default ``rows``) prints them: each
    row's ``delivery_key`` (a pointer's body is its block's leader), the ``frame_version`` a live frame of it would give,
    with and without its reply target, and each body shown whole as an anchor, marked where a printing of this block
    proved exactly those bytes my human's words (``_recorded``); of a Reply target shown whole, the authored words its
    own proof names (``_view``), which another view of that message in a later block of this request may name
    (``views``; a START's recorded fact, ``start_owner_evidence``, keeps none of them). Nothing from the surrounding
    assignment text, and no store, is read."""
    from ouroboros.owner_relay import SOURCE_AVAILABLE, _member_identity
    from ouroboros.owner_words import REPLY_TARGET, _kept

    recorded = _recorded(rows)
    for row, view in zip(rows, rows if shown is None else shown):
        if not _kept(row):
            continue
        source, stamp, body = _printed(row, typed_stamps)
        evidence.setdefault("keys", set()).add(key := delivery_key(row, source, body, typed_stamps=typed_stamps))
        whole = view.get("text") == row.get("text") and not view.get(PEER_BODY_POINTER)
        if whole or row.get("source") != REPLY_TARGET:  # a target's pointer is no second block under its stamp
            evidence.setdefault("stamps", Counter())[stamp] += 1
        if not whole:
            continue
        evidence.setdefault("whole", {})[key] = stamp
        if row.get("source") == REPLY_TARGET and (view := _view(row))[0]:  # its authored words, by its own proof
            evidence.setdefault("views", {})[view[1]] = stamp
        if _plain(row) and (event := _event(row)):
            evidence.setdefault("anchors", {}).update({(event, _sha(words)): {
                "stamp": stamp, "ts": str(row.get("ts") or ""), "ref": str(row.get("ref") or ""),
                **({"words": True} if words in recorded.get(event, ()) else {})}
                for words in _heads(row.get("text"), row.get(COPY_WORDS)) if words.strip()})
    for _i, row, target in _with_targets(rows):
        if _kept(row) and row.get("source") != REPLY_TARGET:  # a live frame gives its words and names its files beside them, without the note
            frames, identity = evidence.setdefault("frames", set()), _member_identity(row)
            for words in _heads(row.get("text"), row.get(COPY_WORDS)):
                framed = {**row, "text": words}
                frames.update(frame_version(framed, replied, identity) for replied in (None, target))
                if target and target.get(SOURCE_AVAILABLE) is True:
                    frames.add(reply_coverage(framed, target, identity))


def start_anchors(evidence, rows):
    """The bodies of other host blocks of this request (``evidence``) that a section of ``rows`` may point at: each stamp
    names one block in the whole input, a row printed there whole under its own stamp (``told_rows``) being that block."""
    stamps, told = Counter(evidence.get("stamps") or {}), told_rows(evidence)
    stamps.update(_printed(row)[1] for row in rows if not told or _told(row, told) is None)
    return {key: anchor for key, anchor in (evidence.get("anchors") or {}).items() if stamps[anchor["stamp"]] == 1}


def told_rows(evidence):
    """The versions another host block of this request prints whole, each under a stamp nothing else there repeats."""
    stamps = evidence.get("stamps") or {}
    return {key for key, stamp in (evidence.get("whole") or {}).items() if stamps[stamp] == 1}


def start_bodies(evidence):
    """The bodies a START's complete host blocks showed whole (``capture_rows``), each under a stamp nothing else there
    repeats (``start_anchors``), as its recorded fact keeps them: ``[event, words digest, stamp, proved]``."""
    return sorted([event, digest, anchor["stamp"], bool(anchor.get("words"))]
                  for (event, digest), anchor in start_anchors(evidence, ()).items())


def started_words(row, bodies):
    """``row``'s text for a live frame into a run whose own START showed its words whole (``start_bodies``): those
    words named by that printing's stamp, by ``project_rows``'s rule for another block's body (the same recorded event,
    the exact bytes; a door's note after them stays); '' when that START showed none of them. The run's START is its
    assignment, the request that opened a fresh session or a later one into a resumed session."""
    anchors = {(event, digest): {"stamp": stamp, **({"words": True} if proved else {})}
               for event, digest, stamp, proved in bodies}
    event, text = _event(row), str(row.get("text") or "")
    said = _proved(row, _recorded([row]), anchors)
    words = next((head for head in _words(text, row.get(COPY_WORDS), said) if (event, _sha(head)) in anchors), "")
    if not (event and _plain(row) and words.strip()):
        return ""
    stamp = anchors[event, _sha(words)]["stamp"]
    return f"(Host: same recorded text as {stamp}, carried whole with your assignment.)" + text[len(words):]


def unseen_start_rows(rows, keys, earlier, frames=()):
    """The rows of ``rows`` a START does not hold, each with the message it replies to once: neither its printed version
    (``delivery_key``, under either reference the row has printed) stands in ``keys``, with that of its target, nor all it
    gives (``frame_version``, under its own identity) in ``frames``. An address, a shared source event or equal words
    alone hold nothing."""
    def held(row):
        source, _stamp, body = _printed(row)
        ref = str(row.get("ref") or "")
        refs = {ref, str(earlier.get(ref) or "")} - {""} if ref else {""}
        return any(delivery_key(row, source, body, ref=one) in keys for one in refs)

    owed, given = [], set()
    for _i, row, target in _with_targets(rows):
        if not (held(row) and (target is None or held(target)) or frames and frame_version(row, target) in frames):
            owed += [row] if target is None or id(target) in given else [row, target]
            given.add(id(target))
    return owed


_STRIPPED = {"source", "content", "msg_id", "carried"}  # a cite after an older Continue dropped its basis
_LINE_HOPS = 32


def continuation_line(drive_root, metadata):
    """The owner corpora of this record's Continue line, nearest predecessor first, over its recorded
    ``continuation.predecessor_task_id`` edges; a task a line's episode started (no edge of its own) begins at its
    host-recorded starter (``objective_author`` of kind ``task``). No other work is read; an unreadable record or a
    cycle ends it."""
    from ouroboros.task_results import load_task_result

    seen, current = set(), metadata
    for hop in range(_LINE_HOPS):
        line = current.get("continuation") if isinstance(current, dict) else None
        earlier = str(line.get("predecessor_task_id") or "") if isinstance(line, dict) else ""
        author = current.get("objective_author") if hop == 0 and not earlier and isinstance(current, dict) else None
        if isinstance(author, dict) and author.get("kind") == "task":
            earlier = str(author.get("task_id") or "")
        if not earlier or earlier in seen or not drive_root:
            return
        seen.add(earlier)
        try:
            record = load_task_result(drive_root, earlier) or {}
        except Exception:  # noqa: BLE001 — an unreadable episode proves nothing further back
            return
        current = record.get("metadata") if isinstance(record.get("metadata"), dict) else {}
        yield current.get("owner_corpus") if isinstance(current.get("owner_corpus"), list) else []


def _cite_basis(row):
    from ouroboros.chronicle_quotes import quote_in

    return (row.get("basis") == "cited" and row.get("carried") is True
            and set(row) <= _STRIPPED | {"cited", "basis"} and isinstance(row.get("cited"), str)
            and row["cited"].strip() and quote_in(row["cited"], row["content"]))


def _physical(corpus):
    """``{address: {(digest, words)}}`` of a corpus's physical rows, read once for every cite that names one."""
    from ouroboros.owner_words import row_ref

    found = defaultdict(set)
    for item in corpus:
        if isinstance(item, dict) and isinstance(item.get("content"), str) and (digest := _digest(item.get("row_sha256"))):
            found[row_ref(item)].add((digest, item["content"]))
    return found


def _addressed(physical, row):
    """The one physical row (``_physical``) at the address ``row`` recorded, with its exact text: its event, else ''."""
    versions = physical.get(row["msg_id"]) or ()
    return next((digest for digest, content in versions if len(versions) == 1 and content == row["content"]), "")


def _line_cite(row, event, line):
    """Whether the nearest earlier capture of this line holding the same row (source, address, text) beside the same
    physical row still records it as a cite with its basis, through captures that hold it only stripped."""
    for corpus, physical in line:
        same = [item for item in corpus if isinstance(item, dict)
                and all(item.get(key) == row[key] for key in ("source", "msg_id", "content"))]
        if len(same) != 1 or _addressed(physical, same[0]) != event:
            return False
        if _cite_basis(same[0]):
            return True
        if set(same[0]) != _STRIPPED or same[0].get("carried") is not True:
            return False
    return False


def with_cited_events(corpus, line=()):
    """An older cite's row (``basis: cited``, written before ``COPY_EVENT``) names its event only through the one
    physical row of this same corpus with its exact text and the address the cite recorded; a cite an older Continue
    stripped to ``_STRIPPED`` does so only when ``line`` (``continuation_line``) proves its basis. Else as is."""
    rows, read, rest = [dict(row) if isinstance(row, dict) else row for row in corpus], [], iter(line)

    def walk():  # each earlier record read once, only as far as a stripped row needs it
        yield from read
        for earlier in rest:
            read.append((earlier, _physical(earlier)))
            yield read[-1]
    cites = [(row, cited) for row in rows if isinstance(row, dict) and isinstance(row.get("msg_id"), str)
             and isinstance(row.get("content"), str) and row["content"].strip()
             and ((cited := _cite_basis(row)) or set(row) == _STRIPPED and row["carried"] is True)]
    physical = _physical(rows) if cites else {}
    for row, cited in cites:
        if (event := _addressed(physical, row)) and (cited or _line_cite(row, event, walk())):
            row[COPY_EVENT] = event
    return rows


def remember_span(spans, lines, row, body, prefix=""):
    """Record the position at the producer, never recover the row by searching rendered prose."""
    if (spans is not None and body and _plain(row) and (event := _event(row))
            and lines[-1] == prefix + body):
        spans.append((len(lines) - 1, len(prefix), len(body), event))


def finish_spans(spans, lines, text):
    """Offsets into ``text`` as its task stores it: ``build_task_contract`` strips the objective, so the white space it
    takes from a first or last body is no part of that body's span."""
    if not spans:
        return
    pending = {line: (prefix, size, event) for line, prefix, size, event in spans}
    spans[:] = []
    stored, offset = len(text.strip()), len(text.lstrip()) - len(text)
    for i, line in enumerate(lines):
        if i in pending:
            prefix, size, event = pending[i]
            start, end = max(offset + prefix, 0), min(offset + prefix + size, stored)
            if start < end:
                spans.append([start, end, event])
        offset += len(line) + 1


def span_fact(text, spans):
    """The spans' fact for an objective of ``text`` (stored stripped); recompute it after any change to the text."""
    return {CONTINUE_SPANS: {"objective_sha256": _sha(text.strip()), "spans": spans}} if spans else {}


def _naming(rows, anchors=None):
    """``(events, named)``: the recorded events whose words this request's owner section prints, and
    ``named(event, text, stripped)``, ``text`` with a pointer for those words where they open it, to the one block
    printing them whole: this section's or, with ``anchors``, another host block's. ``stripped``: white space at an edge
    aside, for a text its store strips (an objective); else only the same bytes."""
    anchors, recorded = anchors or {}, _recorded(rows)
    events = {event: (rows[lead], next((anchors[event, _sha(head)]["stamp"] for head in _heads(rows[lead].get("text"), rows[lead].get(COPY_WORDS))
                                        if (event, _sha(head)) in anchors), stamp))
              for event, lead, _copies, stamp in _body_groups(rows)}

    def named(event, text, stripped):
        words = _shared(text, events[event][0]["text"], stripped=stripped, whole_words=events[event][0].get(COPY_WORDS),
                        recorded=recorded.get(event, ())) if event in events else ""
        return f"(Host: full text in this input under {events[event][1]}.)" + text[len(words):] if words else text
    return events, named


def project_authority(authority, rows, *, anchors=None):
    """The predecessor brief as one outgoing input prints it: the recorded opening of that work points at the owner
    section where its own physical row (``origin_message_ref``'s digest) stands with the same bytes. No store strips this
    text, so white space at an edge is a difference too. A bounded, partial or other text, or a reference naming no
    physical row, stays as it is; the stored brief is never changed."""
    if not isinstance(authority, dict) or not isinstance(text := authority.get("origin_message_text"), str):
        return authority
    ref, (_events, named) = authority.get("origin_message_ref"), _naming(rows, anchors)
    event = _digest(ref.get("row_sha256")) if isinstance(ref, dict) else ""
    return {**authority, "origin_message_text": named(event, text, stripped=False)}


def project_objective(objective, metadata, rows, *, anchors=None):
    """Only for a fresh input containing the matched full owner section below it. The objective is stored stripped and
    the row keeps every byte, so white space at a body's edge alone is no difference; a file note stays in place."""
    if not isinstance(objective, str):
        return objective
    events, named = _naming(rows, anchors)
    door = metadata.get("origin_message_ref")
    opening = _digest(door.get("row_sha256")) if isinstance(door, dict) else ""
    if opening in events and not metadata.get("objective_author") and events[opening][0].get("source") in (
            "initial_user", "origin_message"):
        if (shown := named(opening, objective, stripped=True)) != objective:
            return shown  # the door's own message, recorded once
    fact = metadata.get(CONTINUE_SPANS)
    if not (isinstance(fact, dict) and isinstance(fact.get("spans"), list) and fact.get("objective_sha256") == _sha(objective)):
        return objective
    parts, last = [], 0
    for span in fact["spans"]:
        if not (isinstance(span, list) and len(span) == 3 and type(span[0]) is int and type(span[1]) is int
                and last <= span[0] < span[1] <= len(objective) and isinstance(span[2], str)):
            return objective
        start, end, event = span
        if event in events:
            parts += [objective[last:start], named(event, objective[start:end], stripped=True)]
            last = end
    return "".join([*parts, objective[last:]])
