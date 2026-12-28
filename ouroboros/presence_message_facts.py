"""What a connector reports about one place message beyond its words, as host-labelled facts.

Read from ``event.message`` (CREATING_SKILLS "Places and focus transport ingress"): attachment records
that did not arrive (``attachments[]`` with a non-``staged`` status, or the slack/email dialect
``content_available: false``), descriptions of content without words (``non_text``), the reported origin of
its text (``forward_origin``), the replied message and its quoted part (alone, too), an album, and the address
behind linked words.
``event.text``, the person's exact words, is never read for meaning or changed: the focus frame
(``presence_context``) renders these lines in their own labelled block, once, from the event record, so the
frame re-renders from that record. Staged files are the host attachment manifest's to show, never repeated
here. Every value a sender or connector controls is quoted or escaped, so one fact stays one line. A cut
names ``source``, the caller's exact reader of the whole record (``event_reader``; a row's address).
A confirmed account's row in the owner corpus keeps the same message's facts beside its words
(``place_row_facts``): what it replies to, its provider identity and its send time.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import Any, Mapping

from ouroboros.archive_reader import display_name, size_words

STAGED = "staged"
WAKE_FRAME = "the wake opening recorded for this continued work (continuation.owner_sources.wake), not a live event"
SCHEDULED_FRAME = "the place event retained through scheduled work: history for this run, not a message that woke it"
CARRIED_PLACE_FRAME = "the place event carried from an earlier turn: history for this run, not a message that woke it"
# The ``non_text`` kind of an observed change rather than new words (CREATING_SKILLS; ``place_intake.observed_change``).
STATE_CHANGE = "state_change"
HEADING = "What the connector reports about this message (host facts, not their words):"
# A connector may describe content without words in up to this many characters (a poll with its options, a
# checklist, a contact card); a longer description is cut with its count shown, never silently.
DESCRIPTION_CHARS = 4000
_KNOWN_STATUSES = frozenset({"too_large", "failed", "unsupported"})
_TOKEN = re.compile(r"[A-Za-z0-9][A-Za-z0-9._+/-]{0,126}")
# Characters that end or reorder a line where JSON quoting leaves them as they are.
_UNQUOTED_BREAKS = {ord(char): f"\\u{ord(char):04x}" for char in
                    "\x85\u2028\u2029\u061c\u200e\u200f\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069"}


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _first(record: Mapping[str, Any], *keys: str) -> str:
    return next((value.strip() for key in keys if isinstance(value := record.get(key), str) and value.strip()), "")


def _quoted(value: Any) -> str:
    """Free text a sender wrote, quoted so that it can neither end its line nor reorder it."""
    return json.dumps(str(value), ensure_ascii=False).translate(_UNQUOTED_BREAKS)


def _token(value: Any) -> str:
    """A short provider value (a MIME type, a kind, an id) as it is when it is one plain token, else quoted with
    every control, format and separator character escaped: a sender's value never forges another line."""
    text = str(value)
    return text if _TOKEN.fullmatch(text) else display_name(text)


def _ident(value: Any) -> str:
    return str(value) if type(value) is int else _token(value)


def attachment_outcome(record: Any) -> dict[str, Any] | None:
    """One ``attachments[]`` record in the shared vocabulary: ``status`` (staged, too_large, failed,
    unsupported or another word), ``name``, ``type``, ``size`` and ``reason``; None for a non-record. A record
    without ``status`` is staged unless it carries ``content_available: false``."""
    if not isinstance(record, Mapping):
        return None
    status = _first(record, "status").lower()
    if not status:
        unstaged = record.get("content_available") is False
        status = (("unsupported" if _first(record, "stage_error") == "unsupported_mime_type" else "failed")
                  if unstaged else STAGED)
    size = next((value for key in ("file_size", "size") if type(value := record.get(key)) is int and value > 0), None)
    return {"status": status, "name": _first(record, "file_name", "name", "filename"),
            "type": _first(record, "mime_type", "content_type", "mimetype") or _first(record, "kind"),
            "size": size, "reason": _first(record, "note", "reason", "stage_error")}


def unreceived_attachments(message: Any) -> list[dict[str, Any]]:
    """The records whose bytes did not arrive, each with its reason (email's ``attachment_stage_note`` when
    the record names none)."""
    message = _mapping(message)
    records = message.get("attachments") if isinstance(message.get("attachments"), list) else []
    fallback = _first(message, "attachment_stage_note")
    return [{**outcome, "reason": outcome["reason"] or fallback} for record in records
            if (outcome := attachment_outcome(record)) is not None and outcome["status"] != STAGED]


def non_text_items(message: Any) -> list[tuple[str, str]]:
    """``message.non_text`` as ``(kind, description)`` pairs; malformed items are not this fact."""
    items = _mapping(message).get("non_text")
    return [(_first(item, "kind") or "content", _first(item, "description")) for item in items
            if isinstance(item, Mapping) and _first(item, "description")] if isinstance(items, list) else []


def carries_content(message: Any) -> bool:
    """Whether the message carried something besides text and staged files: an event made only of these is
    never an empty one."""
    return bool(unreceived_attachments(message) or non_text_items(message))


def cut(message: Any) -> bool:
    """Whether these facts show part of ``message`` only (a description past ``DESCRIPTION_CHARS``)."""
    return any(len(description) > DESCRIPTION_CHARS for _kind, description in non_text_items(message))


def event_reader(task_id: Any, part: str = "message") -> str:
    """The exact reader of part of a focus turn's event as its task record keeps it (``metadata.presence.event``),
    for a view that shows less of it; ``""`` without a task."""
    return (f'query_data(op="json", kind="task_result", ids=[{json.dumps(str(task_id))}], '
            f'select="metadata.presence.event.{part}")') if task_id else ""


def _when(epoch: Any) -> str:
    try:
        return datetime.fromtimestamp(int(epoch), timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (TypeError, ValueError, OverflowError, OSError):
        return ""


def _name(value: Mapping[str, Any]) -> str:
    """The name a person or chat gives itself."""
    return " ".join(part for part in (_first(value, "first_name"), _first(value, "last_name")) if part) or _first(
        value, "title", "display_name", "name")


def _account(value: Any) -> str:
    """A person or chat as the provider names it: name, @username and id, each only when given."""
    value = _mapping(value)
    name = _name(value)
    username = _first(value, "username")
    handle = (f"@{username}" if re.fullmatch(r"\w{1,64}", username, re.ASCII) else f"@{display_name(username)}"
              ) if username else ""
    ident = f"id {_ident(value['id'])}" if value.get("id") not in (None, "") else ""
    words = " ".join(part for part in (_quoted(name) if name else "", handle) if part)
    return f"{words} ({ident})" if words and ident else words or ident


def _origin(origin: Any) -> str:
    """A message's reported text origin (``forward_origin``) as the connector names it: who, signed and when, each only
    when given. One that names nobody is an unidentified source: never "another author", since the connector may mark
    words it could not attribute (an earlier revision), which proves no other writer."""
    if isinstance(origin, str):
        return _quoted(origin)
    origin = _mapping(origin)
    who = (_account(origin.get("sender_user")) or (_quoted(origin["sender_user_name"]) if _first(
        origin, "sender_user_name") else "") or _account(origin.get("sender_chat") or origin.get("chat"))
           or "an unidentified source")
    signed = f", signed {_quoted(origin['author_signature'])}" if _first(origin, "author_signature") else ""
    when = f", at {_when(origin.get('date'))}" if _when(origin.get("date")) else ""
    return who + signed + when


def reply_word_field(reply: Mapping[str, Any]) -> str | None:
    """The field carrying the replied message's words, including an explicitly empty string."""
    return next((key for key in ("text", "caption") if isinstance(reply.get(key), str)), None)


def reply_target(message: Any, *, source: str = "", room: str = "this room") -> dict[str, str] | None:
    """A provider reply target for a carried owner corpus: exact supplied words, independently named author.

    The quote is only a fragment when no full reply was supplied; neither it nor the reply becomes owner speech.
    ``source`` (the event record's exact reader) joins the address of words carried, so a view that folds them
    names where they stay whole; a platform id alone is no host address. ``room``: the chat as its reader must name it.
    """
    message = _mapping(message)
    reply = _mapping(message.get("reply_to_message"))
    ident = reply.get("message_id") if reply.get("message_id") not in (None, "") else message.get("reply_to_message_id")
    quote = _mapping(message.get("quote")).get("text")
    if not reply and ident in (None, "") and not isinstance(quote, str):
        return None
    author = _account(reply.get("from")) or _account(reply.get("sender_chat"))
    if reply.get("forward_origin"):  # who sent it stays named; the text's reported origin stands beside, as reported
        origin = f"reported text origin: {_origin(reply['forward_origin'])}"
        author = f"{author} ({origin})" if author else origin
    field = reply_word_field(reply)
    words = reply[field] if field else None
    if words is None and isinstance(quote, str):
        words, author = quote, (author or "author not recorded") + " (quoted excerpt)"
    address = f"platform message {_ident(ident)} in {room}" if ident not in (None, "") else f"replied message in {room} (id not provided)"
    if source and words:
        address += f"; the words as carried: {source}"
    return {"address": address, "author": author, "text": words if words is not None else ""}


def place_row_facts(conversation_id: Any, message: Any, origin: Mapping[str, Any] | None = None, *,
                    source: str = "") -> dict[str, Any]:
    """A confirmed place event's corpus-row facts beside its words: the message it replies to (its provider address and
    any words the connector carried, as context under its author; with ``source``, the exact reader of the event record
    that carried its words), its provider identity (``own_sends.message_identity``), so a later reader tells my own post
    through my human's account once that post's receipt is known, and its send time as ``ts`` (``message.sent_at`` no
    later than the receipt ``origin`` names as ``received``, else none); ``origin``: the row's other typed ids."""
    from ouroboros.own_sends import message_identity
    from ouroboros.presence_history import source_order_block

    found = message_identity(conversation_id, message)
    identity = {"conversation_id": found[0], "message_id": found[1]} if found else {}
    sent = (source_order_block(message, received=str((origin or {}).get("received") or "")) or {}).get("time")
    return {"reply_to": reply_target(message, source=source), "origin": {**(origin or {}), **identity, **({"ts": sent} if sent else {})}}


def _links(message: Mapping[str, Any], text: str) -> list[str]:
    """Addresses behind linked words (``text_link`` entities, UTF-16 offsets into the event's text)."""
    wire, lines = text.encode("utf-16-le", "surrogatepass"), []  # a stored text may keep a file name's raw byte
    for key in ("entities", "caption_entities"):
        for entity in message.get(key) if isinstance(message.get(key), list) else []:
            entity = _mapping(entity)
            start, length, url = entity.get("offset"), entity.get("length"), _first(entity, "url")
            if entity.get("type") != "text_link" or not url:
                continue
            if type(start) is type(length) is int and start >= 0 and length > 0 and 2 * (start + length) <= len(wire):
                try:
                    words = wire[2 * start:2 * (start + length)].decode("utf-16-le")
                except UnicodeDecodeError:
                    pass  # A boundary splits a surrogate pair.
                else:
                    lines.append(f"Link behind {_quoted(words)}: {_quoted(url)}.")
                    continue
            lines.append(f"Link (text unknown due to invalid UTF-16 range): {_quoted(url)}.")
    return lines


def _reply(message: Mapping[str, Any], parent_reader: str = "") -> list[str]:
    reply = _mapping(message.get("reply_to_message"))
    ident = reply.get("message_id") if reply.get("message_id") not in (None, "") else message.get("reply_to_message_id")
    quote = _first(_mapping(message.get("quote")), "text")
    if elsewhere := _mapping(message.get("external_reply")):  # a message of another chat: its words are only the quote's
        chat = _account(elsewhere.get("chat"))
        return [f"Replies to a message of another chat{f', {chat}' if chat else ''}; reported origin: {_origin(elsewhere.get('origin'))}; "
                + (f"quotes from it: {_quoted(quote)}." if quote else "the event carries none of its words.")]
    if not reply and ident in (None, ""):  # a quote alone is still an excerpt of someone's message
        return [f"Quotes from a message the event does not identify (author not recorded): {_quoted(quote)}."] if quote else []
    author = _account(reply.get("from")) or _account(reply.get("sender_chat"))
    words = _first(reply, "text", "caption")
    files = [name for record in reply.get("attachments") or [] if (name := _first(_mapping(record), "file_name"))]
    quoted, shown = f": {_quoted(words)}", f"; its same words are shown above ({parent_reader})"
    # A wake's proved parent replaces its copy only where the reference is the shorter text.
    body = (shown if parent_reader and words and len(shown) < len(quoted) else
            quoted if words else ", whose words the event does not carry")
    line = ("Replies to " + (f"message {_ident(ident)}" if ident not in (None, "") else "a message")
            + (f" by {author}" if author else "")
            + body
            + (f"; it carried {', '.join(display_name(name) for name in files)}" if files else "")
            + (f"; that message's reported text origin: {_origin(reply['forward_origin'])}"
               if reply.get("forward_origin") else "") + ".")
    return [line, *([f"Quotes from it: {_quoted(quote)}."] if quote else [])]


def connector_fact_lines(message: Any, *, text: str = "", sender: str = "", source: str = "",
                         parent_reader: str = "") -> list[str]:
    """Every fact this module reads from ``message``, one sentence each, in a fixed order; a cut names ``source``."""
    message = _mapping(message)
    whole = f"; whole: {source}" if source else "; no reader of the whole was given"
    lines = [f"Not received: {display_name(item['name'] or 'an unnamed file')} "
             f"({_token(item['type']) if item['type'] else 'type unknown'}, {size_words(item['size'])}): "
             + (item["status"].replace("_", " ") if item["status"] in _KNOWN_STATUSES else _token(item["status"]))
             + (f", {_quoted(item['reason'])}" if item["reason"] else ", no reason given") + "."
             for item in unreceived_attachments(message)]
    lines += [f"Content without words, {_token(kind)}: {_quoted(description[:DESCRIPTION_CHARS])}"
              + (f" [truncated {len(description) - DESCRIPTION_CHARS} chars{whole}]"
                 if len(description) > DESCRIPTION_CHARS else "") + "." for kind, description in non_text_items(message)]
    if message.get("forward_origin"):
        # The reported origin of the text, as given: a forward's writer, or words of an earlier revision the connector
        # could not attribute. It never says the whole text is another's, nor denies the sender's own part of it.
        lines.append(f"The channel's own post {_origin(message['forward_origin'])}, forwarded automatically into its "
                     "discussion group: the start of this comment thread."
                     if message.get("is_automatic_forward") is True else
                     f"Reported text origin: {_origin(message['forward_origin'])}; this does not confirm that all the "
                     f"text was written by {_quoted(sender) if sender else 'the sender'}.")
    lines += _reply(message, parent_reader)
    if album := message.get("media_group_id"):
        position = message.get("media_group_position")
        lines.append(f"Part of album {_quoted(album)}" + (f" (item {position})" if type(position) is int else "")
                     + ": each item of an album arrives as its own event.")
    return lines + _links(message, str(text or ""))


def connector_facts(message: Any, *, text: str = "", sender: str = "", source: str = "",
                    parent_reader: str = "") -> str:
    """The facts as one labelled block, or ``""`` when the message carries none."""
    lines = connector_fact_lines(message, text=text, sender=sender, source=source, parent_reader=parent_reader) if message else []
    return "\n".join([HEADING, *(f"- {line}" for line in lines)]) if lines else ""


def door_message_facts(row: Any) -> str:
    """What the connector of my human's own door reports beside a row's words: links behind them, a passage of another
    chat they answer. A forward's origin stands in its heading (``forwarded_text``)."""
    row = _mapping(row)
    message = {key: value for key, value in _mapping(_mapping(row.get("transport")).get("message")).items() if key != "forward_origin"}
    return connector_facts(message, text="" if row.get("text_placeholder") else str(row.get("text") or ""))


def owner_forward(row: Any) -> bool:
    """A message my human forwarded at their own door (their bot, Main, a Project), or the mailbox entry delivering it. A
    place's forward stays its place's row, whoever sent it there."""
    from ouroboros.dialogue_provenance import row_provenance
    from ouroboros.places import accepted_source, forwarded_row

    return forwarded_row(row) and row_provenance(accepted_source(row)) != "place"


def forwarded_text(row: Any) -> str:
    """A forwarded message as every reader of my human's inputs takes it, live or by value: the host's line naming the
    act as theirs, the writer the connector reports and how many lines are the writer's (a text can imitate the host's
    own lines), the words exact, then its other facts; of a mailbox entry, also what the host put after the words (its
    staged files). ``""``: no forward."""
    from ouroboros.places import accepted_source

    if not owner_forward(row):
        return ""
    entry, row = _mapping(row), accepted_source(row)
    origin = _mapping(_mapping(row.get("transport")).get("message")).get("forward_origin")
    writer = _mapping(_mapping(origin).get("sender_user")).get("id")
    whose = ("their own words from elsewhere" if writer not in (None, "") and str(writer) == str(row.get("user_id") or "")
             else "not my human's words")
    words = "" if row.get("text_placeholder") else str(row.get("text") or "")
    lines = words.rstrip().count("\n") + 1  # a goal keeps no blank end of it
    extent = f"; its text is the next {f'{lines} lines' if lines > 1 else 'line'}" if words else ""
    head = f"[Forwarded by my human; {whose}; reported text origin: {_origin(origin)}{extent}]"
    after = str(entry.get("text") or "").removeprefix(words) if entry is not row else ""
    return "\n".join(part for part in (head, words, door_message_facts(row)) if part) + after


def feed_facts(row: Any) -> dict[str, str]:
    """What the feed says beside the sender of a forwarded row: the writer its connector names ("" for none given)."""
    from ouroboros.places import accepted_source, forwarded_row

    if not forwarded_row(row):
        return {}
    origin = accepted_source(row)["transport"]["message"]["forward_origin"]
    if isinstance(origin, str):
        return {"forwarded_from": " ".join(origin.split())}
    origin = _mapping(origin)
    account = _mapping(origin.get("sender_user") or origin.get("sender_chat") or origin.get("chat"))
    return {"forwarded_from": " ".join((_name(account) or _first(origin, "sender_user_name") or _first(account, "username")).split())}


def writer_named(name: Any) -> str:
    """A forward's writer as a mind reads the name its connector gave (``feed_facts``)."""
    return display_name(name) if name else "an unnamed author"


def forwarded_by(row: Any) -> str:
    """What stands before the sender wherever a mind reads who a forwarded row is from: its writer comes first.
    ``""``: no forward."""
    told = feed_facts(row)
    return f"{writer_named(told['forwarded_from'])}, forwarded by " if told else ""


def opening_told(task: Mapping[str, Any], text: Any) -> str:
    """``text``, the first input or the objective of a work my human's own message opened, with what its connector
    reports: a forward under the host's line, typed words followed by their facts. What the host put around the words
    (staged files, a picker's comment) keeps its place. ``""``: nothing to add, or another mind or the host wrote it
    (``objective_author``)."""
    from ouroboros.dialogue_provenance import run_origin

    record, text = {**task, **_mapping(task.get("metadata"))}, str(text or "")  # a promoted work keeps its opening beside its metadata
    snapshot = _mapping(record.get("origin_message_snapshot"))
    opening, facts = _mapping(snapshot.get("input")), str(snapshot.get("message_facts") or "")
    forward = str(opening.get("content") or "") if opening.get("source") == "owner_forward" else ""
    if (not (forward or facts) or (forward or facts).strip() in text or record.get("objective_author")
            or not run_origin(task)["owner_ingress"]):
        return ""
    words = "" if snapshot.get("placeholder_text") else str(record.get("origin_message_text") or "").strip()
    before, found, after = text.partition(words) if words else ("", "", text)
    if not found:  # no words of the message in the turn's text: the host's own text, if any, follows
        before, after = "", f"\n\n{text.lstrip()}" if text.strip() else ""
    return before + (forward or "\n".join(part for part in (words, facts) if part)) + after


def with_told_objective(task: dict[str, Any]) -> dict[str, Any]:
    """``task`` whose contract states its objective as the first input does (``opening_told``): a plan council, a result
    review, a session and the finish door read the goal there, never another author's words as bare text."""
    contract = task.get("task_contract")
    if isinstance(contract, dict) and (told := opening_told(task, contract.get("objective"))):
        contract["objective"] = told.strip()
    return task


def staged_attachment_facts(authority: Mapping[str, Any]) -> dict[str, Any]:
    """A host manifest's inline facts, without local paths, media data or permission to read them."""
    manifest = authority.get("attachment_manifest")
    rows = [{key: row[key] for key in ("ordinal", "label", "status", "reason", "mime", "size", "sha256", "is_image",
                                      "path_only") if key in row}
            for row in (manifest if isinstance(manifest, list) else ()) if isinstance(row, Mapping)]
    ref = _mapping(authority.get("attachment_manifest_ref"))
    count = ref.get("count")
    if type(count) is int and count > len(rows):
        # A task-relative source identifies the staging report; it does not give the checker file access.
        return {"items": rows, "total_declarations": count, "inline_range": [0, len(rows)],
                "view": "inline preview [start, end); the full manifest is not available to Safety",
                "manifest": {key: ref[key] for key in ("kind", "root", "path", "sha256", "size") if key in ref}}
    return {"items": rows} if rows else {}


DELETED = "message_deleted"
REWRITES = frozenset({DELETED, "message_changed", "edited_message", "edited_channel_post"})


def rewrites(message: Any, *, dated: bool = True) -> bool:
    """Whether an event without words still says that a message's own words changed or are gone, by the connector's typed
    facts: Slack's ``subtype``, the ``event_kind`` of Telegram and of any connector that reports deletions, an
    ``edited_at`` (``dated``: alone, it is also a message first heard after its edit). Every other event without words
    (assigned, closed, reacted to) leaves them."""
    facts = _mapping(message)
    return (dated and bool(facts.get("edited_at")) or facts.get("event_kind") == "edit"
            or any(facts.get(key) in REWRITES for key in ("subtype", "event_kind") if isinstance(facts.get(key), str)))


def deletes(message: Any) -> bool:
    """Whether the event takes the message back, also when it repeats the words it took away."""
    return DELETED in (_mapping(message).get("subtype"), _mapping(message).get("event_kind"))


def revision_note(message: Any) -> str:
    """One sentence for an event that changes or deletes a message sent before, else "". A provider sends either as an event of
    its own, and its words alone read as said again, or as nothing said. Where the connector describes the change itself (a
    ``state_change``), its own facts say it."""
    message = _mapping(message)
    if any(kind == STATE_CHANGE for kind, _description in non_text_items(message)):
        return ""
    of = f"the message sent {_token(message['sent_at'])}" if message.get("sent_at") else "an earlier message"
    if deletes(message):
        return f"The chat reports {of} deleted; who deleted it is not told."
    if not (message.get("previous_source_event_id") or rewrites(message, dated=False)):
        return ""
    return f"A later version of {of}, " + (f"edited {_token(message['edited_at'])}." if message.get("edited_at") else
                                            "changed at a time not given; a link's preview counts as a change too.")


AHEAD = "recorded ahead of its own turn, if it gets one"


def place_row_notes(row: Mapping[str, Any]) -> str:
    """What memory prints beside an inbound place row's words, else "": its ``revision_note``, and that its connector had it
    recorded ahead of its turn (``stop_after``), so other work does not take it for a message nobody took.
    Not among the row's facts: a repeat of the same words stays one (``memory_inventory``)."""
    from ouroboros.dialogue_provenance import row_provenance

    if row.get("direction") != "in" or row_provenance(row) != "place":
        return ""
    notes = (revision_note(_mapping(row.get("transport")).get("message")),
             AHEAD.capitalize() if row.get("recorded_before_turn") else "")
    return "\n".join(f"[{note}]" for note in notes if note)


def sent_by_program(row: Any) -> bool:
    """Whether the connector names a program as this place row's author: a bot, a channel's automatic forward, or the event's
    own fact ``from_bot``. A connector also falls back to that fact for an app's post by an account whose kind it does not
    know; such a row says so itself (``posted_via_app``) and stays that account's, told as an app's."""
    from ouroboros.places import FACT_FROM_BOT

    transport = _mapping(_mapping(row).get("transport"))
    return bool(_mapping(transport.get("message")).get("is_automatic_forward") or _mapping(transport.get("actor")).get("is_bot")
                or FACT_FROM_BOT in (transport.get("facts") or ()) and not posted_via_app(row))


def posted_via_app(row: Any) -> bool:
    """Whether an app posted this place row's message for its account. That names the client, never who wrote it: a person
    may have written through it, or a program did. A turn still hears such a post as its account's words (CREATING_SKILLS)."""
    transport = _mapping(_mapping(row).get("transport"))
    provider = _mapping(_mapping(transport.get("message")).get("provider_facts"))
    # Before Slack Bridge 1.11.1 this was the app marker's name, not the users.info result (actor.is_bot).
    return bool(provider.get("posted_via_app") or str(transport.get("provider")).casefold() == "slack" and provider.get("actor_is_bot"))


def _message_facts(message: Mapping[str, Any]) -> dict[str, Any]:
    """The same one-message projection for the waking event and a selected captured message."""
    facts = {key: message[key] for key in ("message_id", "sent_at", "sent_at_epoch", "event_type", "event_kind", "revision",
             "edited_at", "previous_source_event_id", "reply_to_message_id", "quote", "external_reply", "forward_origin",
             "is_automatic_forward", "media_group_id", "media_group_position", "non_text", "entities",
             "caption_entities", "mentions", "reply_targets") if key in message}
    if reply := _mapping(message.get("reply_to_message")):
        facts["reply_to_message"] = {key: reply[key] for key in (
            "message_id", "from", "sender_chat", "sent_at", "text", "caption", "forward_origin", "non_text") if key in reply}
        facts["reply_to_message"].update(_connector_files(reply))
    facts.update(_connector_files(message))
    return facts


def _connector_files(message):
    records = message.get("attachments")
    if not isinstance(records, list):
        return {}
    fallback = _first(message, "attachment_stage_note")
    return {"attachments": [{**row, "reason": row["reason"] or (fallback if row["status"] != STAGED else "")}
                            for item in records if (row := attachment_outcome(item)) is not None]}


def _capture_event(presence):
    event = _mapping(presence.get("event"))
    return event if presence.get("binding_id") and event.get("source_event_id") and event.get("conversation_key") else {}


def captured_occasion(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """Safety's single request snapshot. A derived work may carry it without its original FOCUS frame.

    Never expand a thread, previous turn, or provider envelope into the request. Report unrecorded words distinctly
    from a captured event whose text is empty. This is occasion and provenance, never owner authority.
    """
    presence = _mapping(metadata.get("presence"))
    if not (event := _capture_event(presence)) or unverified_place_capture(metadata):
        return {}
    place = _mapping(presence.get("place"))
    text = presence.get("observed_text")
    message, conversation = _mapping(event.get("message")), _mapping(event.get("conversation"))
    happened = {key: event[key] for key in ("source_event_id", "provider", "account_id", "conversation_id",
                                          "thread_id", "conversation_key", "actor", "origin", "destination", "facts")
                if key in event}
    happened["conversation"] = {key: conversation[key] for key in ("type", "kind", "name", "title", "is_private",
                                "channel_type", "chat_type", "is_forum", "is_im", "is_group", "is_channel")
                                if type(conversation.get(key)) in (str, bool)}
    happened["message"] = _message_facts(message)
    return {"event": happened,
            **({"message_text": text} if isinstance(text, str) else {"message_text_status": "not recorded"}),
            **({"attachments": files} if (files := _mapping(presence.get("staged_attachments"))) else {}),
            **({"place_at_event": {"place_id": presence.get("place_id"), "label": place.get("label"),
                                   "state": place.get("state"), "matched_wakes": [wake for wake in place.get("wakes") or ()
                                      if wake["fact"] in (_mapping(metadata.get("focus")).get("matched_wakes") or ())]}}
               if place else {}),
            **({"notes_at_event": place["notes"]} if place.get("notes") else {}),
            **({"circle_at_event": presence["circle"]} if presence.get("circle") else {})}


def carried_presence_metadata(metadata: Mapping[str, Any]) -> dict:
    """Give a new Place root its route and separately its verified historical proof, never the occurrence itself."""
    from ouroboros.schedule_contract import (
        CARRIED_PLACE_CAPTURE_SHA, LIVE_PLACE_CAPTURE_PREFIX, PLACE_CAPTURE_SHA, UNVERIFIED_PLACE_CAPTURE,
        inherited_place_capture_sha, retained_place_capture_source, scheduled_run,
    )

    copied = dict(metadata["presence"])
    scheduled = scheduled_run(metadata)
    retained = retained_place_capture_source(metadata)
    if retained:
        copied.pop(PLACE_CAPTURE_SHA, None)
    if digest := inherited_place_capture_sha(metadata):
        return {"presence": copied, CARRIED_PLACE_CAPTURE_SHA: digest if scheduled else LIVE_PLACE_CAPTURE_PREFIX + digest}
    if retained:
        copied[UNVERIFIED_PLACE_CAPTURE] = True
    return {"presence": copied}


def unverified_place_capture(metadata: Mapping[str, Any]) -> bool:
    """A retained carrier is still used by delivery and restrictions; it does not prove a historical capture."""
    from ouroboros.schedule_contract import (
        UNVERIFIED_PLACE_CAPTURE, original_place_capture, retained_place_capture_source,
        witnessed_place_capture_sha,
    )

    presence = _mapping(metadata.get("presence"))
    if not presence:
        return False
    if retained_place_capture_source(metadata):
        return not witnessed_place_capture_sha(metadata)
    return (presence.get(UNVERIFIED_PLACE_CAPTURE) is True
            or (bool(_capture_event(presence)) and not original_place_capture(metadata)))


def place_capture_gap():
    return {"source": "schedule_place_gap", "content": "No verified historical Place capture is available "
            "to this work. The retained event and notes, if any, are not evidence for this check."}


def captured_sender(event, *, scheduled: bool = False, carried: bool = False):
    """Label an event's speaker without assigning the words of a reported forward to its sender. ``scheduled``: the
    event is history retained through scheduled work, not what woke this turn."""
    began = ("a chat event retained through scheduled work, history for this check and not a wake" if scheduled
             else "a chat event carried from an earlier turn, history for this check and not a wake" if carried
             else "a chat event that woke this turn")
    if origin := _mapping(event.get("message")).get("forward_origin"):
        return (f"{began}: event.actor sent message_text and the connector reports its text "
                f"origin as {_origin(origin)}; authorship by event.actor is not confirmed; the other keys are host facts")
    return f"{began}: event.actor wrote message_text; the other keys are host facts"


def place_occasion(typed, metadata, notes):
    """Standing words at capture, only where different from the current notes read for this call."""
    from ouroboros.schedule_contract import carried_live_capture, scheduled_run

    at_event = typed.pop("notes_at_event", None) or []
    place_id = (typed.get("place_at_event") or {}).get("place_id") or _mapping(metadata.get("focus")).get("place_id")
    circle_then, now = typed.pop("circle_at_event", None), [n for n in notes if n["place_id"] == place_id]

    def versions(rows):
        return sorted((str(n.get("text")), str(n.get("author")), str(n.get("at") or "")) for n in rows)

    if versions(at_event) != versions(n for n in now if "circle" not in n):
        typed["notes_at_event"] = at_event
    circle_now = next(({"name": n["circle"], "text": n["text"], "text_author": n["author"], "placed_by": n["placed_by"]}
                       for n in now if "circle" in n), None)
    if (circle_then or {}).get("text") and circle_now != {key: circle_then.get(key) for key in (
            "name", "text", "text_author", "placed_by")}:
        typed["circle_at_event"] = circle_then
    frame = (SCHEDULED_FRAME if scheduled_run(metadata) else CARRIED_PLACE_FRAME if carried_live_capture(metadata)
             else "the place event captured for this work")
    return {"source": "initial_text", "host_frame": frame, **typed}


def continued_wake_occasion(metadata: Mapping[str, Any]) -> dict[str, Any]:
    """The previous opening as already carried by Continue, not a live event or owner authority."""
    from ouroboros.api_continuation import successor_sources

    wake = _mapping(successor_sources(metadata).get("wake"))
    if wake.get("source") != "consciousness_wake":
        return {}
    text = wake.get("observed_text")
    if not isinstance(text, str) and not isinstance(wake.get("focus"), Mapping):
        return {}  # an own-clock wake with no event words: its reason rides the work's own record
    return {"source": "initial_text", "host_frame": WAKE_FRAME,
            "event": {key: wake[key] for key in ("wake_cause", "wake_reason", "focus", "reported") if key in wake},
            **({"attachments": files} if (files := _mapping(wake.get("staged_attachments"))) else {}),
            **({"message_text": text} if isinstance(text, str) else {"message_text_status": "not recorded"})}


_ROUTE_FIELDS = ("provider", "account_id", "conversation_id", "thread_id")


def _landing(event: Mapping[str, Any]) -> tuple[str, str, str, str] | None:
    """The separate route an automatic reply was retained for (``event.destination``, read as
    ``place_guard._reply_route`` does): its transport or provider, an account (``*``: any), its conversation and
    thread; ``None`` naming no route."""
    route = _mapping(event.get("destination"))
    provider = str(route.get("provider") or route.get("transport") or "")
    conversation, account = str(route.get("conversation_id") or ""), str(route.get("account_id") or "")
    if not (provider and conversation):
        return None
    return provider, "" if account == "*" else account, conversation, str(route.get("thread_id") or "")


def exact_route(record):
    """Lossless delivery identity; the serialized conversation key is not reversible."""
    route = tuple(record.get(key) for key in _ROUTE_FIELDS)
    return route if all(isinstance(part, str) for part in route) and all(route[:3]) and route[1] != "*" else None


def _delivered_event(identity, message, *, wake, route, text, actor, authority):
    """The exact message retained for coverage, with the sender and words that reached this work."""
    from ouroboros.dialogue_provenance import reaction_fact

    message = _mapping(message)
    if not identity or reaction_fact(message):
        return {}
    actor = _mapping(actor)
    sender = _account({**actor, "id": actor.get("platform_actor_id") or actor.get("id")})
    return {"source_event_id": str(identity), "message": dict(message), "wake": wake,
            **(dict(zip(_ROUTE_FIELDS, route)) if route else {}),
            **({"text": text} if isinstance(text, str) else {}),
            **({"sender": sender} if sender else {}), "actor": dict(actor),
            **({"attachments": files} if (files := staged_attachment_facts(authority)) else {})}


def delivered_mail_event(entry, arrival):
    """The mailbox's host-stamped route and the text/actor in its one rendered input; no history or context payload."""
    raw = entry.get("text")
    try:
        body = _mapping(json.loads(raw)) if isinstance(raw, str) else {}
    except ValueError:
        body = {}
    from ouroboros.presence_bindings import conversation_key

    key = _mapping(entry.get("sender_origin")).get("conversation_key")
    route = exact_route(arrival)
    if (route is None or conversation_key(*route) != key or body.get("conversation_key") not in (None, key)
            or body.get("source_event_id") not in (None, arrival.get("source_event_id"))):
        route = None  # a missing or disagreeing copy proves neither address
    return _delivered_event(arrival.get("source_event_id"), arrival.get("message"),
                            wake=arrival.get("wake") is not False, route=route, text=body.get("event"),
                            actor=body.get("actor"), authority=body)


def delivered_reentry_events(rows):
    """Whole incoming rows in the reentry note, never imports, deliveries, reactions (the latter have no anchor), or
    messages recorded ahead of a turn of their own."""
    for row in rows:
        if (row.get("direction") == "in" and row.get("type") != "presence_delivery" and not row.get("recorded_before_turn")
                and not isinstance(row.get("historical_import"), dict)):
            transport = _mapping(row.get("transport"))
            actor = _mapping(transport.get("actor")) or {"display_name": row.get("sender_label"),
                                                        "platform_actor_id": row.get("sender_session_id")}
            delivery = _delivered_event(row.get("client_message_id"), transport.get("message"), wake=False,
                                        route=exact_route(transport), text=row.get("text"), actor=actor, authority=row)
            if delivery:
                yield delivery


def _late_message(row):
    """One selected delivered message as evidence, never the speaker's authority or proof of text authorship."""
    message = _mapping(row.get("message"))
    text, facts = row.get("text"), _message_facts(message)
    origin, sent = facts.pop("forward_origin", None), facts.pop("sent_at", None)
    facts.pop("message_id", None)
    actor = _mapping(row.get("actor"))
    sender_facts = {key: actor[key] for key in ("platform_actor_id", "id", "kind", "authenticated", "origin", "is_bot",
                                              "sender_chat") if key in actor}
    return {"source_event_id": str(row["source_event_id"]), "sender": row.get("sender") or "sender not recorded",
            "text_source": "recorded delivery; no owner authority",
            **({"sent_at": sent} if isinstance(sent, str) else {}),
            **({"text": text} if isinstance(text, str) else {"text_status": "not recorded with this delivery"}),
            **({"reported_text_origin": origin} if origin else {}), **({"sender_facts": sender_facts} if sender_facts else {}),
            **({"message_facts": facts} if facts else {}),
            **({"attachments": row["attachments"]} if row.get("attachments") else {})}


def place_call_message(ctx, metadata, name, args, place, ext_tool):
    """The one place message the proposed action addresses: by the resolved route, or as a tool that names no thread can.

    A connector tool supplies its message selector; an automatic reply instead uses the actual covered input.
    No event from another route is shown here, and an unrelated call gets no later context at all.
    """
    if unverified_place_capture(metadata):
        return {}
    from ouroboros.own_sends import message_identity
    from ouroboros.presence_continuation import covered_reply_event
    from ouroboros.place_reply import _gesture_on_waking_message
    from ouroboros.tool_effects import EFFECT_GESTURE, EFFECT_READ, argument_value, connector_of, effect_of

    presence = _mapping(metadata.get("presence"))
    event = _mapping(presence.get("event"))
    route = exact_route(event) if presence.get("binding_id") and event.get("source_event_id") else None
    # Auxiliary reads neither identify the action's target nor compete with it.
    attributable = place.get("writes_attributable", place.get("attributable")) is True
    routes = {exact_route(found) for row in place.get("places", ()) if row.get("effects") != [EFFECT_READ]
              for found in row.get("routes", ())}
    same = bool(route and attributable and routes == {route})
    # An automatic reply can land outside the conversation it answers: its retained destination is then a separate
    # route, the one the place facts name. The source stays the event's own, where an anchor is read and matched alone.
    if not same and name == "place_reply" and route and attributable:
        same = bool((landing := _landing(event)) and landing != route and {
            tuple(str(_mapping(found).get(key) or "") for key in _ROUTE_FIELDS)
            for row in place.get("places", ()) for found in row.get("routes", ())} == {landing})
    if name == "place_reply":
        anchor = covered_reply_event(ctx, metadata) or event
        if not anchor.get("source_event_id"):
            return {}
        if not same or exact_route(anchor) != route:
            return {"reply_anchor": {"source_event_id": anchor["source_event_id"],
                                     "text_status": "not established for this route"}}
        if anchor is event:
            return {}  # the opening is already on the evidence surface
        address = message_identity(route[2], anchor.get("message"))
        return {"reply_anchor": {**_late_message(anchor), **({"message_id": address[1]} if address else {})}}
    effect = effect_of(name, ext_tool=ext_tool, ctx=ctx, args=args)
    # The selector belongs to the published declaration, not a field guessed from provider arguments.
    ident = argument_value(args, effect.message) if effect.declared and effect.message else None
    if type(ident) not in (str, int) or not (identity := str(ident).strip()):
        return {}
    if (not same and route and (attributable or not (place.get("places") or place.get("touches")))
            and not (place.get("problem") or place.get("places_unreadable"))
            and effect.effect != EFFECT_READ and not argument_value(args, effect.thread)
            and (connector := connector_of(name, ext_tool)) and connector == presence.get("transport_skill")
            and (_gesture_on_waking_message(metadata, effect, args) if effect.effect == EFFECT_GESTURE
                 else str(argument_value(args, effect.conversation) or "") == route[2])):
        # A threadless gesture can identify the exact waking message; a threadless edit or deletion one message of this
        # conversation, whose ids name it in any thread. Neither can borrow a different account or narrow a
        # contradictory resolved route. With no matched place, the call must name the account itself.
        untargeted_thread = (*route[:3], "")
        same = ((not routes or routes == {untargeted_thread})
                and (str(args.get("account_id") or "") == route[1]
                     or (attributable and routes == {untargeted_thread})))
    return {"addressed_message": captured_target(event, identity, same_route=same, waking_text=presence.get("observed_text"),
                                                  delivered=getattr(ctx, "_presence_delivered", None) or ())}


def captured_target(event: Mapping[str, Any], identity: str, *, same_route: bool, delivered=(), waking_text=None) -> dict[str, Any]:
    """Find one already captured message by its platform id, never by matching words or by opening a store.

    A thread snapshot belongs to the admitted event's route. Keep explicit empty text; disagreeing captures prove
    neither one current revision nor its author. No returned text has owner authority.
    """
    from ouroboros.own_sends import message_identity

    field = {"message_id": identity}
    if not same_route:
        return {**field, "text_status": "not established for this route"}
    from ouroboros.dialogue_provenance import reaction_fact

    message = _mapping(event.get("message"))
    origin = message_identity(event.get("conversation_id"), message)
    wake = event.get("source_event_id") if origin and origin[1] == identity and not reaction_fact(message) else None
    route = exact_route(event)
    matching = {wake: ({**field, "text_source": "the waking message above"},
                       _first(message, "previous_source_event_id"))} if wake else {}
    for row in delivered:
        if (route is None or exact_route(row) != route
                or not (address := message_identity(route[2], row.get("message")))
                or address[1] != identity):
            continue
        revision = row["source_event_id"]
        previous = _first(_mapping(row.get("message")), "previous_source_event_id")
        candidate = ({**field, **_late_message(row)}, previous)
        if (revision == wake and row.get("text") == waking_text
                and _message_facts(_mapping(row.get("message"))) == _message_facts(message)
                and _first(_mapping(row.get("actor")), "platform_actor_id", "id")
                == _first(_mapping(event.get("actor")), "platform_actor_id", "id")):
            continue  # the opening carries this very revision; do not repeat its content
        if revision in matching and matching[revision] != candidate:
            return {**field, "text_status": "ambiguous among the delivered messages"}
        matching[revision] = candidate
    if matching:
        return _selected_revision(matching) or {**field, "text_status": "ambiguous among the delivered messages"}
    return _snapshot_target(event, message, identity)


def _selected_revision(matching):
    """A unique, connected chain of provider predecessors, not the order in which replies reached us."""
    tips = matching.keys() - {previous for _, previous in matching.values()}
    if len(tips) != 1:
        return None
    tip = cursor = next(iter(tips))
    visited = set()
    while cursor in matching and cursor not in visited:
        visited.add(cursor)
        cursor = matching[cursor][1]
    return matching[tip][0] if cursor not in matching and visited == matching.keys() else None


def _snapshot_target(event, message, identity):
    """A captured reply or thread is fallback evidence, not a live estimate of the current revision."""
    from ouroboros.presence_context import _thread_author, _thread_time

    field = {"message_id": identity}
    reply = _mapping(message.get("reply_to_message"))
    reply_ids = {str(value).strip() for value in (reply.get("message_id"), message.get("reply_to_message_id"))
                 if type(value) in (str, int) and str(value).strip()}
    if identity in reply_ids:
        if len(reply_ids) > 1:
            return {**field, "text_status": "ambiguous in the waking message's reply target"}
        if reply_word_field(reply) is not None or _connector_files(reply).get("attachments") or non_text_items(reply):
            return {**field, "text_source": "the waking message's recorded reply target above"}
    conversation = _mapping(event.get("conversation"))
    observed = (_mapping(_mapping(conversation.get("thread_history")).get("data")).get("messages"),
                _mapping(conversation.get("history")).get("rows"))
    selected = None
    for row in (row for rows in observed if isinstance(rows, list) for row in rows):
        row = _mapping(row)
        # A provider may reuse ts as an id only without an explicit one; disagreeing explicit ids prove neither.
        ids = {str(value).strip() for key in ("message_id", "id")
               if type(value := row.get(key)) in (str, int) and str(value).strip()}
        if not ids and type(row.get("ts")) in (str, int):
            ids = {str(row["ts"]).strip()}
        if identity not in ids:
            continue
        if len(ids) > 1:
            return {**field, "text_status": "ambiguous in the captured thread"}
        field_name = next((key for key in ("text", "body", "caption") if isinstance(row.get(key), str)), None)
        facts = _message_facts(row)
        if field_name is None and not (carries_content(row) or facts.get("attachments")):
            continue
        origin = facts.pop("forward_origin", None)
        facts.pop("message_id", None)
        facts.pop("sent_at", None)
        user = _mapping(row.get("user"))
        actor_id, name = ((str(user.get("login") or user.get("id") or ""), str(user.get("name") or ""))
                          if user else _thread_author(row))
        candidate = {**field, **({"text": row[field_name]} if field_name else {"text_status": "not recorded in the snapshot"}),
                     "sender": {"id": actor_id, "name": name},
                     "sent_at": _thread_time(row), "text_source": "recorded thread snapshot; no owner authority",
                     **({"reported_text_origin": origin} if origin else {}),
                     **({"message_facts": facts} if facts else {})}
        if selected is not None and selected != candidate:
            return {**field, "text_status": "ambiguous in the captured thread"}
        selected = candidate
    return selected or {**field, "text_status": "not among the messages this turn received"}
