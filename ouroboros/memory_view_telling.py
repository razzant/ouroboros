"""How my story shows a telling, and what a telling takes out of the common view.

A telling (``chronicle_store.publish_telling``) is one text of mine that stands in place of what it retells: rows
of any rooms and earlier records. It stands in ``## My story`` among the pages no part or account holds, in the
order it was written (``memory_view._story_pages``: the trailing zone, by publication sequence, so a continuing
close never enters the settled retellings before it and re-sends the story behind them), with its words whole.
The old kinds keep their places; a journal without a telling reads byte for byte as before.

Where it stands is a fact its write recorded (``over.scope``, ``tools/chronicle_telling._scope``), read here and
never guessed (``scope_of``): ``conversation`` when everything under it lies in one conversation, ``across``
otherwise. Every doubt reads as ``across``, the scope whose telling keeps its words whole on every window.

Only facts of the records. Nothing here reads a file, and nothing here imports ``memory_view``.
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping

from ouroboros.memory_view_parts import mapping

# The story's line about tellings: it follows the story's opening lines from the first telling on, and a story
# without one says nothing (``status``).
ORDER_LINE = ("My tellings stand among those pages in the order I wrote them; each stands in place of what it retells, "
              "which stays one memory_read below it by the telling's id.")


def scope_of(record: Mapping[str, Any]) -> str:
    """``conversation`` or ``across``, from what the telling's write recorded.

    One conversation key and no record under it that lies across conversations (an account, a telling that
    recorded none) is ``conversation``. A telling from before the fact is ``conversation`` only when it stands
    over rows of its own room alone, which lie in one conversation whatever its key; over anything else it is
    ``across``."""
    over = mapping(record.get("over"))
    recorded = over.get("scope")
    if isinstance(recorded, Mapping):
        return "conversation" if len(recorded.get("conversations") or ()) == 1 and not recorded.get("across") else "across"
    alone = set(mapping(over.get("rooms"))) <= {str(record.get("room_id"))} and not over.get("tellings")
    return "conversation" if alone else "across"


def facts(record: Mapping[str, Any]) -> Dict[str, Any]:
    """What a telling's story entry carries beside a page's keys: its scope and the counts of what it stands in
    place of (rows and notes by the refs it recorded, the rooms they lie in, the records it holds). {} for any
    other record, so an old record's entry keeps its keys."""
    if record.get("kind") != "telling":
        return {}
    over = mapping(record.get("over"))
    rooms = mapping(over.get("rooms"))
    refs = [str(ref) for held in rooms.values() for ref in held]
    notes = sum(ref.startswith("note:") for ref in refs)
    return {"scope": scope_of(record), "holds": {"rows": len(refs) - notes, "notes": notes, "rooms": len(rooms),
                                                 "records": len(over.get("tellings") or ())}}


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def lines(entry: Mapping[str, Any]) -> List[str]:
    """Under a telling's words: how much it stands in place of, and the one reader that names each row span and
    record below it. [] for any other entry."""
    if entry.get("kind") != "telling":
        return []
    holds = mapping(entry.get("holds"))
    named = [_n(holds["rows"], "row") + f" of {_n(holds['rooms'], 'room')}" if holds.get("rows") else "",
             _n(holds["notes"], "note") if holds.get("notes") else "",
             _n(holds["records"], "record") if holds.get("records") else ""]
    named = [words for words in named if words]
    what = " and ".join([", ".join(named[:-1]), named[-1]] if len(named) > 1 else named) or "nothing it holds now"
    return [f"- stands in place of {what}; each with its reader, one read below: memory_read(node_id='{entry['id']}')"]


def status(story: List[Mapping[str, Any]]) -> Dict[str, int]:
    """``{"tellings": n}`` for a story that holds a telling (those another telling holds too), else {}: the
    status of a story without one keeps its keys."""
    count = sum(1 for entry in story if entry.get("kind") == "telling")
    return {"tellings": count} if count else {}


def order_lines(story_status: Mapping[str, Any]) -> List[str]:
    """The story's line about tellings, when the view holds one."""
    return [ORDER_LINE] if story_status.get("tellings") else []
