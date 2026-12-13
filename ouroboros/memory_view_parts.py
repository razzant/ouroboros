"""The memory view's line sink and mapping read: a renderer's default ``part`` returns the lines it is given, and a
captured fact that is not a mapping reads as an empty one. ``RoomLines`` is the room block's sink, which also says
where the record's closed pages end for a local server's send (``llm_messages.project_local_system_prefix``)."""
from __future__ import annotations

import hashlib
import itertools
from typing import Any, Dict, List, Mapping, Optional

LANE_RUNS = frozenset({"room_row", "room_rows", "work"})  # the runs ``memory_view._room_runs`` draws for lane 1's rows


def mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def rendered(lines, kind="framing", sources=(), form="whole", room_id=None):
    """An optional inspection sink observes these exact lines, without choosing their form."""
    return lines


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
