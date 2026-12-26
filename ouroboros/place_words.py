"""When my human's words for a place reach the author of a letter there: at the latest with the first call that names it,
once, and again when they changed.

The words themselves and their rendering are ``place_guard``'s (``authored_notes``, ``destination_line``); here is only
when a work is told them. They ride the results of its calls as host annotations, in every mode (its own work with
Safety off included): the call that opens a connector's tool that delivers words, the first one that names the place
(a read included), at the latest its first letter there. The author reads them with its next model request, so a read
and a letter issued in one step come too early for each other. A letter always names where it landed.

A work is not told twice what it holds: the last words it was told for that very place, compared as they stand now
(removed words are news too), while they are the last ones its transcript still shows for that place, or another call
of the same step or the frame of the place's own turn has them. Words folded out of view come again; what was told
survives a Pause and a restart with the transcript (``owner_wait.continuation_state``).
"""

from __future__ import annotations

import json
import re
from dataclasses import replace
from typing import Any, Mapping

from ouroboros import place_guard as guard
from ouroboros import places
from ouroboros.tool_effects import EFFECT_MESSAGE, EFFECT_READ, connector_of, delivers_words

LETTER, NOTES = "[DESTINATION]", "[PLACE NOTES]"
STAND = "the words for this place stand above, unchanged"


def with_destination_facts(ctx: Any, name: str, args: Mapping[str, Any], result: Any, *, ext_tool: Any = None,
                           shown: str = "") -> Any:
    """``result`` (a ``ToolResult``) with the words this call owes its author (the module's rule), the producer's text
    kept apart. A blocked refusal before dispatch names its own destination; a host-refused further step can finish a
    dispatched call, and its line describes the target, not whether an earlier part was delivered. ``ext_tool`` is the
    descriptor the call was dispatched with, so a publication that replaced it meanwhile never redescribes the act.
    ``shown``: the address of my human's word this call showed its check (``_can_stay``)."""
    try:
        meta = getattr(result, "meta", None)
        started_refusal = (isinstance(meta, Mapping) and meta.get("refused_step") is True
                           and meta.get("physical_dispatch") is True)
        root = guard._drive_root(ctx)
        if not isinstance(args, Mapping) or root is None or (
                getattr(result, "status", "") == "blocked" and not started_refusal):
            return result
        notes = tuple(filter(None, (*(_opened(ctx, root) if name == "enable_tools" else _met(ctx, root, name, args, ext_tool)),
                                    _can_stay(ctx, root, shown) if getattr(result, "status", "") == "ok" else "")))
    except Exception:  # the call already ran: a missing note never turns its result into a failure
        import logging
        logging.getLogger(__name__).warning("destination facts for %s unavailable", name, exc_info=True)
        return result
    if not notes:
        return result
    return replace(result, text="\n\n".join((result.text, *notes)), host_annotations=(*result.host_annotations, *notes),
                   producer_text=(result.producer_text if result.host_annotations or result.producer_text is not None else result.text))


def _met(ctx: Any, root: Any, name: str, args: Mapping[str, Any], ext_tool: Any) -> list[str]:
    """The places this call names: every one a letter changes, a group's write beside the words included, and the one
    or ones another call is about; not the many a read only searches across."""
    call, met = guard._call_destinations(ctx, name, args, ext_tool, False), {}
    searched = sum(reach.via == {"touches"} for reach in call.reaches.values())
    for reach in call.reaches.values():  # place id -> whether a letter lands there
        changes = bool(reach.effects - {EFFECT_READ})
        if changes or reach.via != {"touches"} or searched == 1:
            met[reach.place.place_id] = met.get(reach.place.place_id, False) or (
                changes and call.effect.effect == EFFECT_MESSAGE)
    records = places.place_records(root) if met else None
    return [_told(ctx, records, records.places[key], letter) for key, letter in met.items() if key in records.places]


def _opened(ctx: Any, root: Any) -> list[str]:
    """What the ``enable_tools`` call that opened a connector's tool says when that tool can deliver words: those of its
    account-wide place, which every chat without a place of its own falls under, and of its only chat; and which chats
    have words of their own. One connector may hold dozens, so they are named, never printed. A place's own turn opens
    its connector's tool to answer there: it hears only what changed in its own words since its frame, and the rules
    of other chats come with the first call there."""
    from ouroboros.tool_call_log import current_tool_call_id

    opened, lines, records = (getattr(ctx, "_schemas_opened", None) or {}).get(current_tool_call_id()) or (), [], None
    for connector in dict.fromkeys(connector_of(tool, None) for tool in sorted(opened) if delivers_words(tool)):
        records = records or places.place_records(root)
        mine = [place for place in records.places.values() if place.connector == connector]
        if own_place := [place for place in mine if _own_place(ctx, place)]:
            lines += [_told(ctx, records, place) for place in own_place]
            continue
        chats = sum(bool(place.conversation_id) for place in mine)
        shown = [place for place in mine if not place.conversation_id or chats == 1]
        lines += [_told(ctx, records, place) for place in shown]
        if own := sorted(json.dumps(place.label or place.place_id, ensure_ascii=False) for place in mine
                         if place not in shown and _human(guard.authored_notes(records, place))):
            line = (f"Chats of {connector} with words of their own, shown by the first call that names one "
                    "(by a letter only after it has gone): " + ", ".join(own))
            lines.append("" if _holds(ctx, f"chats of {connector}", f"Chats of {connector} ", line) else f"{NOTES} {line}")
    return lines


def _told(ctx: Any, records: Any, place: Any, letter: bool = False) -> str:
    """One place's line, or "" when this call has nothing to say about it."""
    entries, label = guard.authored_notes(records, place), place.label or place.place_id
    if not place.conversation_id:
        account = f" of {place.account_id}" if place.account_id not in ("", "*") else ""
        label += f" (any {place.connector} chat{account} without a place of its own)"
    elif any(other.label == place.label and other is not place for other in records.places.values()):
        label += f" ({place.connector} {place.conversation_id})"  # one person in two messengers: whose words these are
    line = guard.destination_line(label, entries, LETTER if letter else NOTES)
    own = _own_place(ctx, place)
    framed = own and _as_framed(ctx, records, place)
    if not (letter or _human(entries) or own and not framed or place.place_id in (getattr(ctx, "_place_words_told", None) or {})):
        return ""  # a call that sends nothing speaks only of my human's words, or of their removal
    if not _holds(ctx, place.place_id, f"{label}: ", line.partition("] ")[2], framed=framed):
        return line
    if own or not letter:
        return ""
    return line if line == guard.destination_line(label, [], LETTER) else f"{LETTER} {label}: {STAND}"


def _can_stay(ctx: Any, root: Any, address: str) -> str:
    """What a place's own turn hears once a word of my human's it showed has carried a call: it serves this work alone, and
    where it would serve the next ones. "" elsewhere, for a row no note may stand on, and once a note there holds it. Whether
    the word covers more than this call is the mind's to judge."""
    if not address:
        return ""
    from ouroboros.chat_chain import full_addresses
    from ouroboros.owner_citation import row_at

    address = full_addresses(root, address)
    place = next(filter(lambda place: _own_place(ctx, place), places.place_records(root).places.values()), None)
    if place is None or any(address in note.text for note in place.notes) or row_at(ctx, address)[0] is None:
        return ""
    filing = json.dumps({"action": "add_note", "place_id": place.place_id, "owner_words": address}, ensure_ascii=False)
    return ("[Host] Safety has that word of your human's for this work alone; the next work here will have to show it again. If it "
            "also covers later requests in this place, file it in the place's notes, which every check here reads: "
            f'call_tool(name="configure_presence", arguments={filing}).')


def _human(entries: list[Mapping[str, Any]]) -> bool:
    return any(entry["author"] in places.OWNER_VOICE for entry in entries)


def _own_place(ctx: Any, place: Any) -> bool:
    """The place whose event this very turn answers: its frame says the place's words. Work it hands off inherits the
    focus and not the frame."""
    metadata = guard._metadata(ctx)
    return bool(metadata.get("presence_event_identity")) and (metadata.get("focus") or {}).get("place_id") == place.place_id


def _as_framed(ctx: Any, records: Any, place: Any) -> bool:
    """Whether the place's words stand now as this turn's own frame said them, and by the same hands."""
    def words(notes: Any, circle: Any) -> tuple:
        circle = circle or {}
        return ([(note.get("text"), note.get("author")) for note in notes or ()],
                [circle.get(key) or "" for key in ("name", "text", "text_author", "placed_by")])

    presence = guard._metadata(ctx).get("presence") or {}
    return words((presence.get("place") or {}).get("notes"), presence.get("circle")) == words(
        [{"text": note.text, "author": note.author} for note in place.notes], records.circle_context(place.place_id))


def _holds(ctx: Any, key: str, subject: str, words: str, *, framed: bool = False) -> bool:
    """Whether these are the last words this work was told for ``key`` and the last it still sees about ``subject``
    (their beginning); else they are told now. ``framed``: nothing was told yet, and the turn's own frame says the same."""
    told = getattr(ctx, "_place_words_told", None)
    if told is None:
        told = ctx._place_words_told = {}
    if key not in told and framed:
        return True
    rows = [row for row in getattr(ctx, "messages", None) or () if isinstance(row, Mapping)]
    step = next((row for row in reversed(rows) if row.get("tool_calls")), None)  # its results join the view together
    running, said = getattr(ctx, "_place_words_step", None) or (None, set())
    if step is None or running is not step:
        said = set()
    if told.get(key) == words and (key in said or _last_shown(rows, subject) == words):
        return True
    told[key] = words
    ctx._place_words_step = (step, said | {key})
    return False


def _last_shown(rows: list, subject: str) -> str:
    """The host's latest line about ``subject`` that a tool result still carries; a repeat's short receipt is none. A
    fold may take the newest of them and leave an older one, with a leave that was withdrawn since."""
    line = re.compile(rf"^(?:{re.escape(LETTER)}|{re.escape(NOTES)}) ({re.escape(subject)}.*)$", re.M)
    for row in reversed(rows):
        if row.get("role") == "tool":
            content = row.get("content")
            text = "\n".join(str(part.get("text") or "") if isinstance(part, Mapping) else str(part or "")
                             for part in (content if isinstance(content, list) else [content]))
            if said := [words for words in line.findall(text) if not words.endswith(STAND)]:
                return said[-1]
    return ""


__all__ = ["LETTER", "NOTES", "with_destination_facts"]
