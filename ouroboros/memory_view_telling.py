"""How my story shows a telling, and what a telling takes out of the common view.

A telling (``chronicle_store.publish_telling``) is one text of mine that stands in place of what it retells: rows
of any rooms and earlier records. It stands in ``## My story`` among the pages no part or account holds, in the
order it was written (``memory_view._story_pages``: the trailing zone, by publication sequence, so a continuing
close never enters the settled retellings before it and re-sends the story behind them), with its words whole.
The old kinds keep their places; a journal without a telling reads byte for byte as before.

What it holds leaves the common view and stays one read below it. Its rows are sealed, as a page's are. A record
it holds carries ``told_by`` (the telling's id) exactly as a record a selected account tells in its place does,
so every form that skips a told record skips it: it is not drawn at the top, its human quotes are not carried
apart, it is not credited as read (``held``: the store's one holder, laid over the accounts' ``told_map``, whose
answers for the old records stay as they were). With a story, such a record leaves its own room's page too, where
one line names how many of the room's records my tellings and accounts tell (``told_heading``, ``held_in``); a
storyless nanny keeps it, and its own room's tellings, on its page. A retold section a telling holds counts as
folded (``memory_inventory.legacy_units``), as a part's member does: it is no story entry, the old memory's
progress counts it, and its room's line still names the telling (``sections_under``, ``folded_here``). A room whose rows a telling
or a conversation page homed elsewhere took names what stands over them now (``rooms_of``, ``sealed_line``).

What changes below a telling after it froze a record shows beside it, as beside an account (``change_lines``): my
acceptances as one count, the rest whole, and beside its lead what lies inside a nested source in that count too; an
address carries no change, as a part's address carries none.

Where it stands is a fact its write recorded (``over.scope``, ``tools/chronicle_telling._scope``), read here and
never guessed (``scope_of``): ``conversation`` when everything under it lies in one conversation, ``across``
otherwise. Every doubt reads as ``across``, the scope whose telling never stands by its address alone.
On a window too tight for the whole view (``memory_forms.list_elements``) a telling within one conversation takes
the forms a page and a part take, by the same rungs and at the same stages: whole, then its lead, then its
address, then the count. A telling across conversations that the mind wrote or accepted takes the first of those
steps and no other, as a selected account does (``keeps_lead``): whole while it fits, then its first sentence with
my human's quotes, its later changes and its address (owner, 22.12.2026), a helper that drafted it and a bad ending
of that work named beside them (``ending_lines``). A helper's telling still in draft takes a page's every form
whatever its scope. No rung, threshold or count is the telling's own.

Only facts of the records. Nothing here reads a file, and nothing here imports ``memory_view``.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Set

from ouroboros.memory_view_account import change_lines, source_entries
from ouroboros.memory_view_parts import mapping

# The story's line about tellings: it follows the story's opening lines from the first telling on, and a story
# without one says nothing (``status``).
# What a telling across conversations is headed by: its own name, as an account has one, never
# the label of the one room it is homed in. A telling within one conversation keeps its home room's label.
ACROSS_LABEL = "My telling across rooms"
# The conversation key of the import's pseudo-room (``chronicle_import.LEGACY_ROOM_ID``): retellings whose rooms
# the import could not tell. Unknown provenance is never one conversation.
UNKNOWN_KEY = "room:legacy"
ORDER_LINE = ("My tellings stand among those pages in the order I wrote them; each stands in place of what it retells, "
              "which stays one memory_read below it by the telling's id.")


def scope_of(record: Mapping[str, Any]) -> str:
    """``conversation`` or ``across``, from what the telling's write recorded.

    One conversation key and no record under it that lies across conversations (an account, a telling that
    recorded none, a record of unknown provenance) is ``conversation``; the key of the import's pseudo-room
    (``UNKNOWN_KEY``, which a telling written before the rule could record) is no conversation. A telling from before the fact is ``conversation`` only when it stands
    over rows of its own room alone, which lie in one conversation whatever its key; over anything else it is
    ``across``."""
    over = mapping(record.get("over"))
    recorded = over.get("scope")
    if isinstance(recorded, Mapping):
        keys = list(recorded.get("conversations") or ())
        return "conversation" if len(keys) == 1 and keys[0] != UNKNOWN_KEY and not recorded.get("across") else "across"
    alone = set(mapping(over.get("rooms"))) <= {str(record.get("room_id"))} and not over.get("tellings")
    return "conversation" if alone else "across"


def keeps_lead(entry: Mapping[str, Any]) -> bool:
    """Whether a story entry goes no lower than its first sentence on any window, never to an address alone nor to a
    count: a selected account, and a telling across conversations that the mind wrote or accepted. Its scope and its
    label stay the facts they are while it is a helper's undecided draft; only its forms are a page's until I decide."""
    return entry.get("kind") == "account" or entry.get("scope") == "across" and entry.get("status") != "draft"


def facts(record: Mapping[str, Any], label: Callable[..., str], fixes: Mapping[str, List[Dict[str, Any]]],
          acceptances: Optional[Mapping[str, str]] = None) -> Dict[str, Any]:
    """What a telling's story entry carries beside a page's keys (and, across conversations, in place of its home
    room's ``label``: ``ACROSS_LABEL``): its scope, the counts of what it stands in
    place of (rows and notes by the refs it recorded, the rooms they lie in, the records it holds and, when its
    write recorded any, how many of the rows it took through a finished work's gist or as the host's facts of one) and those
    records as it froze them with what changed since (``sources``, as an account's:
    ``memory_view_account.source_entries`` over the story's ``fixes`` and ``acceptances``). {} for any other
    record, so an old record's entry keeps its keys."""
    if record.get("kind") != "telling":
        return {}
    over = mapping(record.get("over"))
    rooms = mapping(over.get("rooms"))
    refs = [str(ref) for held in rooms.values() for ref in held]
    notes = sum(ref.startswith("note:") for ref in refs)
    scope = scope_of(record)
    through = mapping(over.get("through_gist"))  # rows taken with a finished work, never read
    counts = {"through_gist": through.get("count"), "host_facts": mapping(through.get("host_facts")).get("count")}
    return {"scope": scope, **({"label": ACROSS_LABEL} if scope == "across" else {}),
            "holds": {"rows": len(refs) - notes, "notes": notes, "rooms": len(rooms),
                      "records": len(over.get("tellings") or ()),
                      **{name: n for name, n in counts.items() if isinstance(n, int) and n > 0}},
            "sources": source_entries(over.get("tellings"), label, fixes, acceptances)}


def held(records: Iterable[Mapping[str, Any]]) -> Dict[str, str]:
    """``record id -> the telling that holds it``, from interpreted records: each record's own ``held_by`` and, for
    a telling among them, the holder of each record it names (``ChronicleStore._interpret``: the store's one
    holder as it stands now, never a second precedence here)."""
    out: Dict[str, str] = {}
    for record in records:
        if record.get("held_by"):
            out[str(record["id"])] = str(record["held_by"])
        for ref in mapping(record.get("over")).get("tellings") or () if record.get("kind") == "telling" else ():
            if mapping(ref).get("held_by"):
                out.setdefault(str(ref["id"]), str(ref["held_by"]))
    return out


def held_in(story: Iterable[Mapping[str, Any]]) -> Dict[str, str]:
    """``record id -> telling`` for the story entries a telling holds: what a room's page leaves to my story.
    A view without a story holds none, and so keeps them."""
    story = list(story)
    kinds = {entry.get("id"): entry.get("kind") for entry in story}
    return {entry["id"]: entry["told_by"] for entry in story if kinds.get(entry.get("told_by")) == "telling"}


def folded_here(record: Mapping[str, Any], unit: Any, story: bool) -> bool:
    """Whether a room's page leaves out a retold section as folded: the inventory's verdict
    (``memory_inventory.legacy_units``), except that a view without a story keeps a section whose one fold is a
    telling's hold, as it keeps a held page: it has no story to find that telling in."""
    held_alone = (bool(record.get("held_by")) and not record.get("folded_into")
                  and not (getattr(unit, "rows", 0) and getattr(unit, "uncovered", 0) == 0))
    return bool(getattr(unit, "folded", False)) and (story or not held_alone)


def sections_under(records: Iterable[Mapping[str, Any]], story: Iterable[Mapping[str, Any]],
                   span: Callable[[Mapping[str, Any]], Any]) -> List[Dict[str, Any]]:
    """The retold sections of a room that a telling of this story holds, as ``told_here`` takes a record: a held
    section counts as folded and so is no story entry (as a part's member is none), and its room still names the
    telling that tells it. A view without a story holds no telling and gets none."""
    acting = {entry.get("id") for entry in story if entry.get("kind") == "telling"}
    return [{"id": record["id"], "room_id": str(record["room_id"]), "told_by": record["held_by"], "source_period": span(record)}
            for record in records if record.get("kind") == "legacy" and record.get("held_by") in acting]


def rooms_of(record: Mapping[str, Any]) -> Set[str]:
    """The rooms whose rows a record seals: a conversation page's ``covers.rooms``, a telling's ``over.rooms``."""
    held_rows = record.get("over") if record.get("kind") == "telling" else record.get("covers")
    return {str(room) for room in mapping(mapping(held_rows).get("rooms"))}


def room_fact(sealing: Iterable[Mapping[str, Any]]) -> Dict[str, int]:
    """``{"tellings": n}`` for a room whose rows ``n`` acting tellings stand over (``sealing``: the records that
    seal rows there), else {}: a room without one keeps its facts' keys."""
    count = sum(1 for record in sealing if record.get("kind") == "telling")
    return {"tellings": count} if count else {}


def room_words(facts: Mapping[str, Any]) -> str:
    """What a room's standing facts add when tellings stand over its rows: a room all of whose rows a telling
    took has no page and is told all the same."""
    return f"; tellings over its rows: {facts['tellings']}" if facts.get("tellings") else ""


def sealed_line(items: Iterable[Mapping[str, Any]], room_id: Any) -> str:
    """A room's one line for what stands now over rows that records homed elsewhere took here (``memory_sealing.room_seals``;
    a view saved before the kind was kept names a page): every id once, by kind, and the room's own reader of them."""
    kinds: Dict[str, List[str]] = {}
    for item in items:
        kinds.setdefault(item.get("kind") or "page", []).append(item["id"])
    named = "; ".join(f"{kind}{'s' if len(ids) > 1 else ''} {', '.join(ids)}" for kind, ids in kinds.items())
    return (f"- rows of this room stand under {named}; memory_read(members=true, room_id='{room_id}') lists every record "
            "that took rows here with its first words, memory_read(node_id='<id>') reads one whole")


def told_heading(told: Iterable[Mapping[str, Any]]) -> str:
    """The heading over a room's line of records told elsewhere, by who tells them."""
    told = list(told)
    who = [word for word, key in (("accounts", "accounts"), ("tellings", "tellings")) if any(item.get(key) for item in told)]
    return f"### Records of this room my {' and '.join(who) or 'accounts'} tell"


def counted(entries: Iterable[Mapping[str, Any]]) -> str:
    """What a count of story records standing by address counts: pages and parts, and tellings where one is among
    them (one within a single conversation, or still a helper's draft; mine or one I accepted across conversations
    keeps its first sentence, ``keeps_lead``)."""
    return "pages, parts and tellings" if any(entry.get("kind") == "telling" for entry in entries) else "pages and parts"


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def ending_lines(entry: Mapping[str, Any]) -> List[str]:
    """What stands beside the first sentence of a record that goes no lower (``keeps_lead``) of how its writer's work ended:
    the linked terminal rows (``memory_sealing._terminal_line``: ``host summary (failed, final=true)``) that name anything
    but a completed work, or no ending this reads. A sentence that reads well must not stand without them."""
    return [line for line in entry.get("terminal_links") or () if keeps_lead(entry) and set(re.findall(
        r"(?:host summary|task final report) \(([^,)]*)", line) or ["not read"]) - {"completed", "status not recorded"}]


def lines(entry: Mapping[str, Any]) -> List[str]:
    """Under a telling's words: how much it stands in place of, the one reader that names each row span and
    record below it, then what changed below it since (``change_lines``). [] for any other entry."""
    if entry.get("kind") != "telling":
        return []
    holds = mapping(entry.get("holds"))
    named = [_n(holds["rows"], "row") + f" of {_n(holds['rooms'], 'room')}" if holds.get("rows") else "",
             _n(holds["notes"], "note") if holds.get("notes") else "",
             _n(holds["records"], "record") if holds.get("records") else ""]
    named = [words for words in named if words]
    what = " and ".join([", ".join(named[:-1]), named[-1]] if len(named) > 1 else named) or "nothing it holds now"
    for name, how in (("through_gist", "through the gist of their finished work"), ("host_facts", "the host's facts of finished work")):
        if holds.get(name):  # a fact its write recorded: those rows were not read
            what += f"; {holds[name]} of the rows {how}"
    return [f"- stands in place of {what}; each with its reader, one read below: "
            f"memory_read(members=true, node_id='{entry['id']}')",
            *change_lines(entry)]


def status(story: List[Mapping[str, Any]]) -> Dict[str, int]:
    """``{"tellings": n}`` for a story that holds a telling (those another telling holds too), else {}: the
    status of a story without one keeps its keys."""
    count = sum(1 for entry in story if entry.get("kind") == "telling")
    return {"tellings": count} if count else {}


def count_words(story_status: Mapping[str, Any]) -> str:
    """What the story's line of counts adds after its parts once the story holds a telling: how many act (those
    another telling holds too, as a folded page is counted among the pages). A story without one adds nothing."""
    return f"; tellings: {story_status['tellings']}" if story_status.get("tellings") else ""


def order_lines(story_status: Mapping[str, Any]) -> List[str]:
    """The story's line about tellings, when the view holds one."""
    return [ORDER_LINE] if story_status.get("tellings") else []
