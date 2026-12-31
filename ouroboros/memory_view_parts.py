"""Line sinks and shared fragments of the memory view: rendering and numeric story prices, and the room
offsets a local server's send uses (``llm_messages.project_local_system_prefix``). A renderer's default ``part``
returns its lines, and a captured fact that is not a mapping reads as an empty one."""
from __future__ import annotations

import hashlib
import itertools
from typing import Any, Dict, List, Mapping, Optional

from ouroboros.context_timing import counted
from ouroboros.memory_view_account import page_quotes, quote_line

LANE_RUNS = frozenset({"room_row", "room_rows", "work"})  # the runs ``memory_view._room_runs`` draws for lane 1's rows


def mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def rendered(lines, kind="framing", sources=(), form="whole", room_id=None):
    """An optional inspection sink observes these exact lines, without choosing their form."""
    return lines


def standing_story(snapshot):
    """``(told records by their teller, retold sections, accounts, the other records, these three in story order)`` of a
    view's story: the same at every level, so sorted once a snapshot."""
    groups = vars(snapshot).get("_standing_story")
    if groups is None:
        groups = told, retold, accounts, pages, standing = {}, [], [], [], []
        for entry in snapshot.story:
            if teller := entry.get("told_by"):
                told.setdefault(teller, []).append(entry)
            else:
                (retold if entry["kind"] == "legacy" else accounts if entry["kind"] == "account" else pages).append(entry)
                standing.append(entry)
        vars(snapshot)["_standing_story"] = groups  # whole or not at all: a story that cannot be sorted fails each reader
    return groups


def story_record_form(entry, addressed, leads):
    """One record's visible form: an address takes precedence over its lead or uncertified opening."""
    if entry["id"] in addressed:
        return "address"
    if entry["id"] in leads:
        return "lead" if "lead_rule" in entry else "opening"
    return "whole"


def story_record_lines(entry, form, gone, whole, shorter, *, quote_sink=None):
    """The fixed record framing and its selected lines, used in delivery and in the holding receipt."""
    return whole(entry, gone, quote_sink=quote_sink) if form == "whole" else ["", shorter(entry, gone, lead=form != "address")]


def beside_text(snapshot, told, dropped, whole, part):
    """Records of my story whole beside the talk, where a tight window holds them shorter in the story itself: that reads the
    same at the head of every room's request. My human's words on them stand once: there, or here where the story had to
    let them go (``dropped``)."""
    lines = [*part(["## My tellings that stand whole here", "", "My story above holds each of these shorter."])]
    for entry in standing_story(snapshot)[4]:
        if entry["id"] in told:
            quotes = tuple(ident for n, q in enumerate(entry.get("quotes") or ()) if q.get("speaker") == "human"
                           and (ident := f"quote:{entry['id']}:{n}") not in dropped)
            lines.extend(part(whole(entry, quotes), "account" if entry["kind"] == "account" else "story_record", [entry]))
    return "\n".join(lines)


class StoryPrices:
    """A joined story run's escaped characters with an extra LF for each emitted line, including an empty line.

    Subtract one LF after joining. Store only local numbers: a quotation costs its own line and LF, whether inside
    one of a record's strings or between strings. A removed quote changes the sum, never a fixed run's price key.
    """

    def __init__(self, snapshot, json_chars):
        self.pieces, self.identity = vars(snapshot).setdefault("_pieces", {}), id(snapshot)
        self.json_chars, self.total = json_chars, 0

    def lines(self, key, make):
        piece = ("story run", key)
        if piece not in self.pieces:
            self.pieces[piece] = self._measure_lines(piece, make)
        return self.pieces[piece]

    def _measure_lines(self, piece, make):
        counted("view_pieces", key=(self.identity, piece))
        return sum(self.json_chars(line) + 2 for line in make())

    def quotes(self, entry, gone, *, short):
        return sum(self.lines(("quote", id(entry), n), lambda: [quote_line(quote)])
                   for n, quote in page_quotes(entry, gone, short=short))

    def quoted_lines(self, key, make, entry, gone, *, short):
        fixed = self.pieces.get(("story run", key))
        has_quotes = entry.get("quotes")
        if not short and has_quotes and fixed is None:
            # A full page reads its body, selected quotes, then fixes. Price quotes at that point without
            # including them in the fixed run; each selected quote is formatted and escaped only on a miss.
            quote_chars = 0

            def take_quotes():
                nonlocal quote_chars
                quote_chars = self.quotes(entry, gone, short=False)

            fixed = self.lines(key, lambda: make(gone, quote_sink=take_quotes))
            return fixed + quote_chars
        if fixed is None:
            fixed = self.lines(key, lambda: make(None))
        return fixed + self.quotes(entry, gone, short=short) if has_quotes else fixed

    def put(self, key, make, _kind="framing", sources=(), form="whole", *, quotes=None):
        if quotes is None:
            self.total += self.lines(key, make)
        else:
            self.total += self.quoted_lines(key, make, sources[0], quotes, short=form != "whole")


def story_block_chars(snapshot, key, emit, json_chars):
    """Reuse the two most recent story keys without retaining a key for every level of the fit."""
    state = vars(snapshot)
    recent = state.get("_story_size", ())
    for index, (priced, chars) in enumerate(recent):
        if priced == key:
            if index:
                state["_story_size"] = recent[::-1]
            return chars
    prices = StoryPrices(snapshot, json_chars)
    emit(snapshot, dict(key), prices.put)
    chars = max(0, prices.total - 2)
    state["_story_size"] = ((key, chars), *recent[:1])
    return chars


class RoomLines:
    """The room block's lines as ``part`` draws each run (``memory_view._room_text``). With ``pages`` (a dict) it also
    records where the record's closed pages end: right after the last line of a row of a person (its captured
    ``person`` fact) that the selected form drew as a row of its own, never inside a range (F7a) or a work's gist;
    and where lane 1's drawn runs end (``lane_end``). Positions are of the text as drawn; no closed page, no record."""

    def __init__(self, part, pages: Optional[Dict[str, Any]] = None):
        self.part, self.pages, self.drawn, self.closing, self.lane = part, pages, [], [], 0

    def put(self, _key, make, *how) -> None:
        lines = self.part(make(), *how)
        self.drawn.extend(lines)
        if self.pages is not None and lines and how and how[0] in LANE_RUNS:
            self.lane, sources = len(self.drawn), how[1] if len(how) > 1 else ()
            if how[0] == "room_row" and len(sources) == 1 and mapping(sources[0]).get("person") is True:
                self.closing.append(len(self.drawn))

    def text(self) -> str:
        if self.pages is not None and self.closing:
            ends = list(itertools.accumulate(len(line) + 1 for line in self.drawn))  # each line's end with its newline
            self.pages.update(ends=[ends[count - 1] - 1 for count in self.closing], lane_end=ends[self.lane - 1] - 1)
        return "\n".join(self.drawn)


def join_room_parts(parts, floor_note="") -> str:
    """Join the selected room texts and their final floor note using the room's wire separators."""
    return "\n\n".join(filter(None, (*parts, floor_note)))


def placed_pages(pages: Optional[Dict[str, Any]], found: Optional[Dict[str, Any]], texts: List[Any], text: str) -> str:
    """``text`` (``render_room``'s, its ``texts`` joined by a blank line), with ``pages`` given the room's closed pages
    (``found``, at the room's place ``at``) in ``text``'s own characters, and the length and digest of ``text`` a reader
    checks before it uses them (``room_chars``, ``room_sha256``)."""
    if pages is not None and found and found.get("ends"):
        before = sum(len(piece) + 2 for piece in texts[:found["at"]] if piece)  # the parts before the room, joined
        pages.update(room_chars=len(text), room_sha256=hashlib.sha256(text.encode("utf-8")).hexdigest(),
                     ends=[before + end for end in found["ends"]], lane_end=before + found["lane_end"])
    return text
