"""Held notes act while a work runs: the later changes of the heads I hold and the new rows of the sources they link.

**Heads.** My view captures the heads of the global notes that claim my situation once (``held_notes``); a
continuation reuses that capture. At each round's tail, after any fold and after the mark changes
(``loop_round_limits._run_round_compaction``), the host compares the heads my situation's names hold on the shelf now
with what my view shows and appends one typed host row (``HEAD_CHANGES_KIND``). A head my view never showed (a claim
or a held head's link written after my capture, or a capture that held none) comes whole, with its label and exact
reader. A changed head comes as its exact changed lines, whole lines, against the version my view shows whole, with
every write between those two publications in journal order (``knowledge_versions.publication_edits``: a return to an
earlier revision is two writes) and the readers this actor may call; a later change is stated against that same
version again, so it replaces the earlier change row and never leans on it. A version is a base only while the
request holds it whole: the capture while the projection keeps it (``held_note_form``), a whole row while the last
accepted request carried it; a change an accepted request carried without its version is stated whole again. A note
no longer held is named once; the head shown before is not withdrawn. An edit below a head's first `## ` line states
nothing; a note's edit is no proof that it took in any conversation. My lines quote a topic as JSON; another author's
text is indented under them.

**Sources** (``held_note_sources``): which linked conversation this work hears, the rows it owes and how they print.

**Nothing accepted is withdrawn.** A row once appended stays as it was, so a prefix the provider cached stays valid;
only a fold retires it, first one a later row makes redundant (``superseded_head_rows``). The one exception is a
source row no accepted request carried yet (its record has no ``credited``): before an ordinary request, at a round's
tail, at a continuation's restore and before a send after a wait or a failed attempt of its call (a quota wait, each
route of a walk and the resend after an owner's answer, the next attempt: ``revalidate_restored``; a send that
waited in the install queue meanwhile, ``queue_wait_admission``, and a timeout repeat holding such a row are not
sent), it is withdrawn where its exact source is not heard now (receiver, source or reader guard), its link's words
changed or the links cannot be read (``_withdraw_unaccepted``), whether or not a request that was never accepted held
it once; its rows come again under the link that stands. I rewrite nothing saved: what such a request held stays in
its own record, and a continuation's source keeps the row it was read with. A Live connection's rows always stand:
what it delivered is not taken back. A source row covers its positions while it stands; an accepted request whose
exposure carried it (``exposed_units``: the physical candidate's, or the rows a Live connection delivered) makes them
this work's for good (``credit_sent``; ``STATE_ATTR``, kept by a continuation). Rows a fold retired before any
accepted request carried them come again, marked as earlier than rows already here; a row named shown whole above
in Other conversations counts only where the request that carried it drew it (its observation's ``memory_facts``),
else it comes again.

**Room.** Only the physical window cuts, never a mode's target: what the route's capacity leaves beside the reply
reserve (``_window``). A tail first measures the request with everything it owes whole and adds that when it fits.
Else it chooses by the calibrated estimate and measures the final request again: heads first, then the newest source
rows across every room (``held_note_sources.fitted``); the rest is still said, in its shortest exact form
(``_choose``): a head as its reader line, a room's rows as one gap line with their exact reader, and whole where the
text is no longer than that line or this actor has no reader of the head. At a round's tail these go in past the
window too, where the request's own admission decides as it does for any row: its size passes, else the ordinary
capacity refusal. Another boundary (``append_held_changes``, a Live connection's) adds nothing past the window its
measure reports, and a head no reader reads waits there, unless its caller takes that duty (``mandatory``: it measures,
fits or refuses before its send). An unknown capacity keeps every row whole.

**Cost.** A quiet round stats the knowledge journal and the claim records against the stamp its start's selection
was read at (``held_notes.SEED_ATTR``) and, with a linked source, the place store and the chat stream's end; the shelf,
the places and the rooms are read only when those moved, the shelf under its writers' lock and again after a reading
that left part of it unread. Only foci that run the round's tail producers hear this (roots, Main turns, wakes,
Presence turns, helpers and nannies); an external session runs no tail, and its starts carry their linked rows as
prompt data (``held_note_sources.session_rows``). What cannot be read now stays owed: the next tail reads again, and
the work hears it once per kind of failure (``_once``).
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from typing import Any, Callable, Collection, Dict, List, Mapping, Optional, Tuple

from ouroboros.held_note_sources import SOURCE_ROWS_KIND
from ouroboros.physical_attempt_context import LinkedRowsWithheld

log = logging.getLogger(__name__)

HEAD_CHANGES_KIND = "ouroboros_held_note_changes"
STATE_ATTR = "_held_note_relay"  # what my rows proved (``_state``): a continuation keeps it (``owner_wait``)
_READ_ATTR = "_held_note_relay_read"  # this process: names, the shelf's stamp and selection, places, drawings
_HEAD_HEADER = ("[Host facts: the heads of global notes I hold here changed after this work's view was captured — "
                "the exact lines, who wrote them and when; a note's edit is no proof that it took in any conversation]")
_REV = r"[0-9a-f]{64}"
_TOPIC = r'"(?:[^"\\\n]|\\.)*"'  # a JSON string on one line (``_quoted``)
_HEAD_STATED = re.compile(rf"^- note ({_TOPIC}) at ({_REV}|none): "
                          rf"(whole head|head changed since ({_REV})|head not shown|no longer held)", re.MULTILINE)
_SOURCE_STATED = re.compile(rf"^- source room (-?\d+) from #(-?\d+) through #(-?\d+) \((?:({_TOPIC}); linked by )?")
_UNREAD_LINE = ("[Host facts: this round's tail could not read my held notes or the sources they link; what they owe "
                "since stays owed, and a later tail that reads them states it]")
_RESTEPS = 3  # a candidate the final measure refuses is chosen again this many times, each within what it lacked


def _kind(row: Any, kind: str) -> bool:
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, host_row_intact

    return isinstance(row, dict) and row.get(HOST_CONTEXT_KIND_KEY) == kind and host_row_intact(row)


def _quoted(topic: str) -> str:
    return json.dumps(topic, ensure_ascii=False)


def _mode(ctx: Any) -> str:
    return str(getattr(ctx, "active_context_mode", "") or "max")


# --- what my rows state ----------------------------------------------------------------------------------------------

def _statements(row: Any) -> List[Tuple[str, str, str, str]]:
    """``(topic, revision, kind, since)`` of each note an intact head row states: ``whole`` (its head whole),
    ``diff`` (its changed lines against version ``since``), ``told`` (only its exact readers) or ``none``."""
    if not _kind(row, HEAD_CHANGES_KIND):
        return []
    kinds, found = {"whole head": "whole", "head not shown": "told", "no longer held": "none"}, []
    for quoted, revision, what, since in _HEAD_STATED.findall(row["content"]):
        try:
            topic = json.loads(quoted)
        except ValueError:
            continue
        if isinstance(topic, str):
            found.append((topic, revision, "diff" if since else kinds[what], since))
    return found


def _source_stated(row: Any) -> Optional[Tuple[str | int, int, int, int]]:
    """``(source, room, start, through)`` of an intact source row. Legacy rows carry only a numeric room key, never
    an exact source. Read the host's header only, not the quoted data beneath it."""
    if not _kind(row, SOURCE_ROWS_KIND):
        return None
    found = _SOURCE_STATED.match([*row["content"].split("\n", 2), ""][1])
    if found is None:
        return None
    room = int(found[1])
    return json.loads(found[4]) if found[4] else room, room, int(found[2]), int(found[3])


def _replaces(later: Tuple[str, str, str, str], earlier: Tuple[str, str, str, str]) -> bool:
    """Whether a later statement of a note makes an earlier one redundant: a whole head replaces every earlier one; a
    change replaces an earlier change against the same version (it restates every line since); any statement replaces
    a ``no longer held``. A change never replaces the whole head it is stated against, and nothing replaces by
    naming a version only."""
    _topic, _revision, kind, since = later
    return kind == "whole" or (kind == "diff" and earlier[2] == "diff" and earlier[3] == since) or (
        earlier[2] == "none" and kind != "none")


def superseded_head_rows(messages: List[Dict[str, Any]]) -> set:
    """Positions of intact head rows every statement of which a later intact head row makes redundant
    (``_replaces``): a fold may retire such a copy first, as nothing my view holds changes."""
    later: Dict[str, List[Tuple[str, str, str, str]]] = {}
    superseded = set()
    for position in range(len(messages) - 1, -1, -1):
        statements = _statements(messages[position])
        if not statements:
            continue
        if all(any(_replaces(other, statement) for other in later.get(statement[0], ())) for statement in statements):
            superseded.add(position)
        for statement in statements:
            later.setdefault(statement[0], []).append(statement)
    return superseded


def _state(ctx: Any) -> Dict[str, Any]:
    """What my rows proved, JSON values a continuation keeps: per exact source the stream positions covered for good
    (``rooms``: carried by an accepted request, or examined and holding nothing to show), the sources whose rows were
    shown (``shown``) and whose end was stated (``ended``); per standing row of mine by digest (``rows``) the rows it
    names shown above (``claims``) and those no request drew (``failed``), a change's versions (``bases``: ``capture``
    or a whole row's digest), those its request lacked (``unbased``) and the captures a request was found to hold as
    sent (``proven``), and the journal stamp at which a whole head was read (``stamp``). A source record has no
    ``credited`` field until observed in an accepted request; it is false until range accounting succeeds. ``opened``
    marks the first row shown from its room. ``absent`` lists my rows the last accepted request lacked; ``capture``
    is the journal stamp of this work's initial view."""
    state = getattr(ctx, STATE_ATTR, None)
    if not isinstance(state, dict):
        state = {}
        setattr(ctx, STATE_ATTR, state)
    for key, empty in (("rooms", {}), ("shown", []), ("ended", []), ("rows", {}), ("absent", [])):
        if not isinstance(state.get(key), type(empty)):
            state[key] = empty
    state["rooms"] = {key: spans for key, spans in state["rooms"].items() if isinstance(spans, list)}
    state.setdefault("capture", None)
    return state


def _cover(state: Dict[str, Any], source: str, spans: List[List[int]]) -> None:
    from ouroboros.held_note_sources import merged

    if spans:
        state["rooms"][source] = merged([*state["rooms"].get(source, []), *spans])


def _read(ctx: Any) -> Dict[str, Any]:
    """What this process read for the work: never kept by a continuation."""
    read = getattr(ctx, _READ_ATTR, None)
    if not isinstance(read, dict):
        read = {"names_key": object(), "names": (), "quiet": {}, "named": set()}
        setattr(ctx, _READ_ATTR, read)
    return read


def _task(ctx: Any) -> Dict[str, Any]:
    meta = getattr(ctx, "task_metadata", None)
    return {"metadata": dict(meta) if isinstance(meta, Mapping) else {},
            "task_contract": getattr(ctx, "task_contract", None)}


# --- what my situation holds now --------------------------------------------------------------------------------------

def _names(ctx: Any, root: Any, read: Dict[str, Any]) -> Tuple[str, ...]:
    """My situation names as the start reads them (a helper's carried ones; else from my room as the memory view
    resolves it now, my place and route facts and an own-clock wake's), read again only when the room my lineage is
    bound to changes."""
    from ouroboros.chronicle_store import DELEGATED_FOCUS_ROLES
    from ouroboros.mark_anchors import _room_key
    from ouroboros.memory_inventory import membership_facts
    from ouroboros.memory_view import view_role, view_room_id
    from ouroboros.memory_view_events import carried_names, situation_names

    key = _room_key(ctx, root)
    if read["names_key"] == key:
        return read["names"]
    task = _task(ctx)
    role = view_role(task)
    if role in DELEGATED_FOCUS_ROLES:
        names = tuple(carried_names(task) or ())
    else:
        room = view_room_id(task, ctx, root, project_chat_ids=membership_facts(root).project_chat_ids,
                            presence=role == "presence")
        names = situation_names(task, room)
    read.update(names_key=key, names=names)
    return names


def _take_seed(ctx: Any, state: Dict[str, Any], read: Dict[str, Any]) -> None:
    """The start's own shelf reading (``held_notes.SEED_ATTR``), taken once: its stamp dates my capture, and its
    selection stands for the shelf while the stamp does, unless it left something unread (its names are empty then)."""
    from ouroboros import knowledge
    from ouroboros.held_notes import SEED_ATTR

    seed = getattr(ctx, SEED_ATTR, None)
    if not isinstance(seed, dict):
        return
    setattr(ctx, SEED_ATTR, None)
    stamp = seed.get("stamp")
    state["capture"] = list(stamp[0]) if isinstance(stamp, tuple) and stamp[0] else None
    read.update(stamp=stamp, selected_for=tuple(seed.get("names") or ()), recorded=list(seed.get("recorded") or ()),
                selection=[(entry, note) for entry, note in seed.get("pairs") or ()
                           if entry.topic != knowledge.OVERVIEW_TOPIC])


def _selection(ctx: Any, root: Any, names: Tuple[str, ...], read: Dict[str, Any]) -> list:
    """The heads my names hold on the shelf now, each with its note, each held note's recorded source entries
    (``read["recorded"]``) and, while any is linked, the chat stream's end those links reach (``read["upper"]``,
    ``held_note_sources.chat_upper``; no stream is probed otherwise). The end is taken first: links whose stamp (the
    knowledge journal and the claim records) is unchanged after it stood for every row before it, so a row said after a
    link's removal is never read under that link. When the stamp moved or my names changed, the links and the end are
    read again under the shelf's writers' lock. What cannot be read then (a note, a claim record, a link) raises: what
    my view shows stands, nothing is withdrawn or kept, and the next tail reads again. A folder or a note the listing
    itself had to pass over only hides heads: the others stand, ``read["gaps"]`` and ``read["listed"]`` (each topic's
    read error) say which are unknown (``_head_statements``), and the next tail reads again though no stamp moved."""
    from ouroboros import held_notes, knowledge, knowledge_versions
    from ouroboros.held_note_sources import chat_upper

    def linked(recorded: Any) -> bool:
        return any(entries for _topic, entries in recorded or ())

    shelf, gaps = knowledge.resolve_knowledge_address(root, knowledge.OVERVIEW_TOPIC, "global"), []
    upper = chat_upper(root) if linked(read.get("recorded")) else 0
    try:
        stamp = knowledge_versions.publication_view_stamp(shelf)
    except OSError:
        stamp = None
    if stamp is not None and read.get("stamp") == stamp and read.get("selected_for") == names:
        read["upper"] = upper
        return read["selection"]
    with knowledge.knowledge_write_lock(shelf.shelf):
        try:
            stamp = knowledge_versions.publication_view_stamp(shelf)
        except OSError:
            stamp = None
        inventory = knowledge.inventory_knowledge(shelf, navigation=True, gaps=gaps)
        pairs = held_notes.held_selection(root, names, inventory, {}, ctx, strict=True)
        recorded = held_notes.recorded_links(pairs, strict=True)
        upper = chat_upper(root) if linked(recorded) else 0
    selection = [(entry, note) for entry, note in pairs if entry.topic != knowledge.OVERVIEW_TOPIC]
    read.update(stamp=stamp, selected_for=() if held_notes.unread_shelf(inventory, gaps) else names,
                selection=selection, recorded=recorded, upper=upper, gaps=gaps,
                listed={row["topic"]: row.get("read_error") for row in inventory})
    return selection


def _snapshot(ctx: Any, read: Dict[str, Any]) -> Any:
    """This plan's captured memory view (``None`` without one)."""
    plan = getattr(ctx, "context_fit_plan", None)
    key = (id(plan), getattr(plan, "core_sha256", None))
    if read.get("snapshot_key") != key:
        read.update(snapshot_key=key, snapshot=getattr(getattr(plan, "core", None), "memory_view", None))
    return read["snapshot"]


def _drawn(ctx: Any, read: Dict[str, Any], facts: Mapping[str, Any]) -> Mapping[str, Tuple[str, ...]]:
    """The addresses a projection of this plan's core with ``facts`` draws whole in Other conversations (a
    ``conversation_row`` in its whole form, never an opening, a count or a pointer), each with the lines it draws:
    what a row of mine may name instead of printing it again."""
    from ouroboros.memory_floor import kept_level
    from ouroboros.memory_view import render_room

    snapshot = _snapshot(ctx, read)
    if snapshot is None or not snapshot.active:
        return {}
    key = (read["snapshot_key"], hashlib.sha256(json.dumps(facts, sort_keys=True, default=str).encode()).hexdigest())
    if read.get("drawn_key") != key:
        found: Dict[str, Tuple[str, ...]] = {}

        def part(lines, kind="framing", sources=(), form="whole", room_id=None):
            if lines and kind == "conversation_row" and form == "whole":
                drawn = tuple(line for line in lines if isinstance(line, str) and line.strip())
                found.update((source["address"], drawn) for source in sources if isinstance(source, Mapping)
                             and isinstance(source.get("address"), str) and not source.get("again"))
            return lines

        render_room(snapshot, kept_level(snapshot, facts), part=part)
        read.update(drawn_key=key, drawn=found)
    return read["drawn"]


def _own_core(plan: Any, sent: Any) -> bool:
    """Whether a view drawn from ``sent`` (a core identity) is this plan's own core, the one my renderings read."""
    return bool(sent) and sent == getattr(plan, "core_sha256", None)


def _shown_now(ctx: Any, read: Dict[str, Any]) -> Callable[[str], bool]:
    """``address → whether the request this tail builds draws it whole`` (``_drawn``), rendered at the first ask."""
    from ouroboros.section_floor import shown_core

    plan, drawn = getattr(ctx, "context_fit_plan", None), []

    def shown(address: str) -> bool:
        if not drawn:
            mode = _mode(ctx)
            drawn.append(_drawn(ctx, read, plan.projection(mode).memory_facts)
                         if _own_core(plan, shown_core(plan, mode)) else {})
        return address in drawn[0]
    return shown


# --- heads -----------------------------------------------------------------------------------------------------------

def _stepped(ctx: Any) -> frozenset:
    """The held heads this tail's projection shortens (``held_note_form``): no version of theirs shows whole."""
    plan = getattr(ctx, "context_fit_plan", None)
    facts = plan.projection(_mode(ctx)).memory_facts
    return frozenset(row.get("section_id") for row in facts.get("host_sections_addressed", ())
                     if isinstance(row, Mapping) and row.get("held_note_form"))


def _chains(capture: Mapping[str, Tuple[str, bool]], messages: list,
            state: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Per note: the revision my view names last (``shown``; ``none``: no longer held), the version later changes are
    stated against (``base``) and where the request holds it whole (``ref``: ``capture``, or the digest of a whole row
    of mine the last accepted request carried), and whether its latest statement is a change whose own request lacked
    its version (``broken``). A reader-only line moves only ``shown``; so does a capture the projection shortens."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY

    chains = {topic: {"shown": revision, "base": revision if kept else None, "ref": "capture" if kept else None,
                      "whole": {revision: "capture"} if kept else {}, "broken": False}
              for topic, (revision, kept) in capture.items()}
    absent, records = set(state["absent"]), state["rows"]
    for row in messages:
        statements = _statements(row)
        if not statements:
            continue
        digest = row.get(HOST_TEXT_SHA_KEY)
        unbased = set((records.get(digest) or {}).get("unbased", ()))
        for topic, revision, kind, since in statements:
            chain = chains.setdefault(topic, {"shown": None, "base": None, "ref": None, "whole": {}, "broken": False})
            if kind == "none":
                chain.update(shown="none", base=None, ref=None, broken=False)
                continue
            chain["shown"] = revision
            if kind == "whole":
                carried = digest not in absent
                if carried:
                    chain["whole"][revision] = digest
                chain.update(base=revision if carried else None, ref=digest if carried else None, broken=False)
            elif kind == "diff":
                leans = since in chain["whole"] and topic not in unbased
                chain.update(base=since if leans else None, ref=chain["whole"].get(since) if leans else None,
                             broken=not leans)
    return chains


def _label_and_head(entry: Any) -> str:
    from ouroboros.held_notes import _HEADING

    return entry.full_text.removeprefix(_HEADING + "\n\n")


def _whole(entry: Any, why: str) -> Dict[str, Any]:
    from ouroboros.memory_view_legacy import indented

    lead = f"- note {_quoted(entry.topic)} at {entry.revision}: "
    told = f"{lead}head not shown (physical window; {why}): {entry.reader} reads it whole" if entry.reader else ""
    return {"topic": entry.topic, "kind": "whole", "told": told,
            "lines": [f"{lead}whole head, {why}; its label and head:", indented(_label_and_head(entry))]}


def _version_head(address: Any, revision: str) -> Tuple[Optional[str], int]:
    """The head of one version of the note (``None`` when its text does not parse as a note) and its text's length;
    ``VersionUnavailable`` when that text cannot be read."""
    from ouroboros.held_notes import note_head
    from ouroboros.knowledge_versions import find_version
    from ouroboros.markdown_source import parse_markdown_source

    text = find_version(address, revision)[0]
    try:
        return note_head(parse_markdown_source(text.encode("utf-8"), str(address.path))), len(text)
    except (ValueError, UnicodeError):
        return None, len(text)


def _edits(address: Any, since: Any, now: Any, current: str) -> List[str]:
    """The writes of this note between two journal stamps, oldest first: time, focus, mode, reason and the revision
    each wrote (``current``: the revision read with ``now``), an attempt no later reading saw in the note's bytes
    saying so; one line saying why when that span cannot be read."""
    from ouroboros.held_note_sources import flat
    from ouroboros.knowledge_versions import VersionUnavailable, focus_text, publication_edits, reason_text
    from ouroboros.memory_view_legacy import INDENT

    try:
        rows = publication_edits(address, since, now, current=current)
    except VersionUnavailable as exc:
        return [f"{INDENT}its writes since that version are not listed: {flat(exc)}"]
    return [f"{INDENT}{item['ts']} · focus {flat(focus_text(item['focus']))} · {item['mode']} · reason: "
            f"{flat(reason_text(item['reason']))} → {item['revision']}"
            + ("" if item["written"] else " (attempted; the note's bytes afterward do not confirm it)")
            for item in rows]


def _changed(ctx: Any, root: Any, entry: Any, note: Any, chain: Mapping[str, Any], read: Dict[str, Any],
             state: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """One held note whose revision moved past the one my view shows: nothing when the head my view shows kept every
    byte; else its head's exact changed lines against the version the request holds whole (``chain``), or its whole
    head."""
    from ouroboros import text_change
    from ouroboros.held_note_sources import flat
    from ouroboros.held_notes import note_head, version_reader
    from ouroboros.knowledge_versions import VersionUnavailable, _lines
    from ouroboros.memory_view_legacy import INDENT

    shown, base = chain["shown"], chain["base"]
    if read["quiet"].get(entry.topic) == (shown, entry.revision):
        return None
    try:
        shown_head, shown_length = _version_head(note.address, shown)
        new = note_head(note.source)
        if shown_head == new:
            read["quiet"][entry.topic] = (shown, entry.revision)
            return None
        if base is None:
            return _whole(entry, f"changed since {shown}, a version this request does not hold whole")
        base_head, length = (shown_head, shown_length) if base == shown else _version_head(note.address, base)
    except VersionUnavailable as exc:
        return _whole(entry, f"changed since {shown}, and the version this view showed is not readable here "
                             f"({flat(exc)})")
    if base_head is None:
        return _whole(entry, f"changed since {shown}, whose text does not parse as a note")
    stamp = state["capture"] if chain["ref"] == "capture" else (state["rows"].get(chain["ref"]) or {}).get("stamp")
    edits = _edits(note.address, stamp, (read.get("stamp") or (None,))[0], entry.revision)
    base_reader = version_reader(ctx, root, entry.topic, base, length) or "not available to this actor"
    lead = f"- note {_quoted(entry.topic)} at {entry.revision}: "
    lines = [f"{lead}head changed since {base}, the version this view shows whole ({len(edits)} listed line(s) of "
             "its writes since, oldest first):", *edits,
             f"{INDENT}Exact readers: {entry.reader or 'not available to this actor'}; the version this view shows "
             f"whole: {base_reader}"]
    old_raw, new_raw, newline = base_head.encode("utf-8"), new.encode("utf-8"), b"\n"
    blocks = text_change.line_blocks(base_head, new, text_change.exact_change(base_head, new))
    for old_start, old_end, new_start, new_end, removed, added in blocks:
        old_line, new_line = old_raw.count(newline, 0, old_start) + 1, new_raw.count(newline, 0, new_start) + 1
        lines.append(f"{INDENT}@ head line {old_line} → line {new_line}: {removed} chars removed, {added} added")
        lines += [INDENT + line for line in _lines(old_raw, old_start, old_end, "-")[1]
                  + _lines(new_raw, new_start, new_end, "+")[1]]
    if not blocks:
        lines.append(f"{INDENT}Its head is again exactly that of {base}.")
    told = (f"{lead}head not shown (physical window): {entry.reader} reads it whole; the version this view shows "
            f"whole: {base_reader}") if entry.reader else ""
    return {"topic": entry.topic, "kind": "diff", "ref": chain["ref"], "lines": lines, "told": told}


def _gone(ctx: Any, root: Any, topic: str, shown: str) -> Dict[str, Any]:
    """The line naming a note no longer held, once; the head shown before stays, with its reader where it reads."""
    from dataclasses import replace

    from ouroboros import knowledge
    from ouroboros.held_notes import version_reader
    from ouroboros.knowledge_versions import VersionUnavailable

    reason, reader = "the note is not on the shelf now", ""
    try:
        shelf = knowledge.resolve_knowledge_address(root, knowledge.OVERVIEW_TOPIC, "global")
        address = replace(shelf, topic=topic)
        note = knowledge.read_knowledge_note(address)
        reason = ("the note is archived" if note.source is not None and note.state != "active" else
                  "no recorded claim of it, nor a held head's link to it, names this situation now")
        reader = version_reader(ctx, root, topic, shown, _version_head(address, shown)[1])
    except (OSError, ValueError, VersionUnavailable):
        pass
    line = (f"- note {_quoted(topic)} at none: no longer held here ({reason}); the head shown before is not withdrawn"
            + (f": {reader} still reads it" if reader else ""))
    return {"topic": topic, "kind": "none", "lines": [line], "told": line}


def _head_statements(ctx: Any, root: Any, core: Any, selection: list, messages: List[Dict[str, Any]],
                     read: Dict[str, Any], state: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What this tail owes of the heads, each note once, in topic order: its whole head, its change against the
    version the request holds whole, or that it is no longer held."""
    from ouroboros import knowledge
    from ouroboros.held_notes import HeldNoteSection

    parts = [part for part in getattr(core, "dynamic_sections", ())
             if isinstance(part, HeldNoteSection) and part.topic != knowledge.OVERVIEW_TOPIC]
    stepped = _stepped(ctx) if parts else frozenset()
    chains = _chains({part.topic: (part.revision, part.section_id not in stepped) for part in parts}, messages, state)
    current = {entry.topic: (entry, note) for entry, note in selection}
    stated: List[Dict[str, Any]] = []
    for topic in sorted(current):
        entry, note = current[topic]
        chain = chains.get(topic)
        if chain is None or chain["shown"] in (None, "none"):
            stated.append(_whole(entry, "now held here (a claim or a held head's link this view did not hold)"))
        elif chain["broken"]:
            stated.append(_whole(entry, "stated again: the request that carried its last change lacked the version "
                                        "that change was stated against"))
        elif chain["shown"] != entry.revision and (change := _changed(ctx, root, entry, note, chain, read, state)):
            stated.append(change)
    gone = [topic for topic in sorted(set(chains) - set(current)) if chains[topic]["shown"] not in (None, "none")]
    if unseen := [topic for topic in gone if read.get("listed", {}).get(topic, read.get("gaps"))]:
        raise OSError(f"held note(s) not readable now: {', '.join(unseen)}")  # unknown, never no longer held
    return stated + [_gone(ctx, root, topic, chains[topic]["shown"]) for topic in gone]


# --- sources ---------------------------------------------------------------------------------------------------------

def _covered(messages: List[Dict[str, Any]], state: Dict[str, Any]) -> Dict[str, List[List[int]]]:
    """Per exact source: the positions covered for good, and those a source row of mine standing intact states, less
    the rows it names shown above that its request did not draw."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY
    from ouroboros.held_note_sources import merged, owed

    covered = {source: [list(span) for span in spans] for source, spans in state["rooms"].items()}
    for row in messages:
        stated = _source_stated(row)
        if stated is None or not isinstance(stated[0], str):
            continue
        source, _room, start, through = stated
        failed = (state["rows"].get(row.get(HOST_TEXT_SHA_KEY)) or {}).get("failed", ())
        covered.setdefault(source, []).extend(owed(start, through, [[seq, seq] for seq in failed]))
    return {source: merged(spans) for source, spans in covered.items()}


def _source_pieces(ctx: Any, root: Any, names: Tuple[str, ...], messages: List[Dict[str, Any]],
                   read: Dict[str, Any], state: Dict[str, Any], ordinary: bool) -> List[Dict[str, Any]]:
    """The source pieces this tail owes (``held_note_sources.owed_pieces``), through the stream end read with the
    links (``_selection``); ranges that hold nothing to show are covered at once. Nothing linked and nothing shown
    before reads no place and no stream. Before an ``ordinary`` request the rows no accepted request carried stand
    only under the links heard now (``_withdraw_unaccepted``)."""
    from ouroboros.held_note_sources import hearing, owed_pieces

    recorded = read.get("recorded") or [] if names else []
    if not any(entries for _topic, entries in recorded) and not state["shown"]:
        if ordinary:  # nothing linked hears a row no accepted request carried, whatever ``shown`` says of other lists
            _withdraw_unaccepted(ctx, messages, {})
        return []
    heard, refused, wider = hearing(ctx, root, names, recorded, read)
    if ordinary:
        _withdraw_unaccepted(ctx, messages, heard)
    ending = {source for source in state["shown"] if isinstance(source, str)} - set(state["ended"])
    state["ended"] = [source for source in state["ended"] if source not in heard]  # a later lapse ends it again
    failed = {address for record in state["rows"].values() if (missing := record.get("failed"))
              for seq, address in record.get("claims", ()) if seq in missing}
    shown = _shown_now(ctx, read)
    pieces, examined = owed_pieces(root, heard, refused, wider, _covered(messages, state), ending, read,
                                   lambda address: address not in failed and shown(address),
                                   upper=read.get("upper") if names else None)
    for source, spans in examined.items():
        _cover(state, source, spans)
    return pieces


# --- what no accepted request carried ---------------------------------------------------------------------------------

def revalidate_restored(ctx: Any, messages: List[Dict[str, Any]], *,
                        retained_digests: Collection[str] = ()) -> frozenset:
    """Before a send no round's tail precedes: a continuation's restore (``loop._resume_continuation``), or a send
    after a wait or an earlier attempt of the same call (``loop_model_call._reprepare_waiting_main``, each send of a
    route walk and so the resend after an owner's answer, ``revalidate_acting``). The source rows ``messages`` hold
    that no accepted request carried stand only under the links heard now (``_withdraw_unaccepted``); links that
    cannot be read now hold none of them. A request holding no such row reads nothing. A later tail states what the
    links that stand owe. A Live adapter's exact ``retained_digests`` can prove a prior native write and keep that
    already delivered history before its response can credit exposure. This is not new credit. Which rows ``messages``
    hold decides, never my record's ``shown``: another list's withdrawal (a route's trial) may have changed it. Returns
    the digests withdrawn; never raises."""
    heard: Mapping[str, Mapping[str, Any]] = {}
    try:
        saved = getattr(ctx, STATE_ATTR, None)
        if not _unaccepted(saved if isinstance(saved, dict) else {}, messages, retained_digests):
            return frozenset()  # no row of mine stands here that an accepted request did not carry
        from ouroboros.held_note_sources import hearing

        found = _situation(ctx)
        if found is not None and found[4]:
            _core, root, read, _proved, names, _selected = found
            heard = hearing(ctx, root, names, read.get("recorded") or [], read)[0]
    except Exception:
        log.debug("held note relay: a restored row's link could not be read now", exc_info=True)
    return _withdraw_unaccepted(ctx, messages, heard, retained_digests=retained_digests)


def revalidate_acting(ctx: Any, messages: List[Dict[str, Any]], sent: Any = ()) -> bool:
    """``revalidate_restored`` before the next attempt of a call that sends ``ctx``'s acting list ``messages``
    (``ToolContext.messages``; another list, a helper's own request, is not examined): a request built now holds only
    the linked rows heard now. True when ``sent``, the request built from them before (it may be ``messages``
    itself), held a row withdrawn now: those bytes, a timeout's exact repeat, never go again (``loop_llm_call``,
    ``transport_custody.exact_repeat_admission``)."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY

    if ctx is None or messages is not getattr(ctx, "messages", None):
        return False
    held = {row.get(HOST_TEXT_SHA_KEY) for row in sent or () if isinstance(row, dict)}
    return bool(revalidate_restored(ctx, messages) & held)


def queue_wait_admission(ctx: Any, messages: List[Dict[str, Any]], sent: Any,
                         once: bool = False) -> Optional["QueueWaitAdmission"]:
    """The check a send's queue wait asks of ``sent``, the request built from ``ctx``'s acting list ``messages``
    (``physical_attempt_context.with_queue_wait_admission``; another list, a helper's own request, has none).
    ``once``: its caller admitted that send once (a forced wrap-up's ``candidate_predicate``, at its price), so a
    refusal ends the call instead of an unadmitted next attempt."""
    if ctx is None or messages is not getattr(ctx, "messages", None):
        return None
    return QueueWaitAdmission(ctx, sent, once)


class QueueWaitAdmission:
    """Raises ``LinkedRowsWithheld`` once a queue wait ends where the request it was built for holds a row
    ``revalidate_restored`` would withdraw now. What it consults is frozen when that request is prepared: each row
    of mine no accepted request carried by digest, exact source and header line, never the list itself, which
    ``vision_routing.prepare_messages_for_send`` may hand back as the acting list a later withdrawal edits, and no
    payload. Read only: the late sender a Pause leaves behind runs it too, so it changes neither the acting list
    nor my record and reads places and links into its own copy of what this process read. A request prepared anew
    in the same attempt takes its own (``for_send``; ``physical_attempt_context.rebind_queue_wait_admission``)."""

    def __init__(self, ctx: Any, sent: Any, once: bool = False):
        self.ctx, self.once, self.held = ctx, once, _unaccepted_entries(getattr(ctx, STATE_ATTR, None), sent)

    def for_send(self, sent: Any) -> "QueueWaitAdmission":
        return QueueWaitAdmission(self.ctx, sent, self.once)

    def __call__(self) -> None:
        saved = getattr(self.ctx, STATE_ATTR, None)
        saved = saved if isinstance(saved, dict) else {}
        rows = saved.get("rows") if isinstance(saved.get("rows"), dict) else {}
        if not any(not isinstance((rows.get(entry[0]) or {}).get("credited"), bool) for entry in self.held):
            return  # nothing of mine in that request that an accepted request did not carry: nothing is read
        heard: Mapping[str, Mapping[str, Any]] = {}
        try:
            from ouroboros.held_note_sources import hearing

            found = _situation(self.ctx, read=dict(_read(self.ctx)))
            if found is not None and found[4]:
                heard = hearing(self.ctx, found[1], found[4], found[2].get("recorded") or [], found[2])[0]
        except Exception:
            log.debug("held note relay: a queued request's links could not be read now", exc_info=True)
        if _unheard(saved, self.held, heard, ())[0]:
            withheld = LinkedRowsWithheld("A linked conversation this request held rows of is not heard after its "
                                          "queue wait; the prepared request was not sent")
            withheld.retryable = not self.once
            raise withheld


def _unaccepted_entries(state: Any, messages: Any) -> Tuple:
    """``_source_entries`` of the rows of ``messages`` whose record in ``state`` names no accepted request, whatever
    its ``shown`` says of the lists examined before. Reads my record and the rows alone."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY

    rows = state.get("rows") if isinstance(state, dict) and isinstance(state.get("rows"), dict) else {}
    return tuple(_source_entries(row for row in messages or () if isinstance(row, dict)
                                 and not isinstance((rows.get(row.get(HOST_TEXT_SHA_KEY)) or {}).get("credited"), bool)))


def _source_entries(messages: Any) -> List[Tuple[str, Tuple, str]]:
    """``(digest, (source, room, start, through), header line)`` of each intact source row of ``messages``."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY

    return [(row[HOST_TEXT_SHA_KEY], stated, [*row["content"].split("\n", 2), ""][1])
            for row in messages if (stated := _source_stated(row)) is not None]


def _unaccepted(state: Mapping[str, Any], messages: List[Dict[str, Any]], retained: Collection[str]) -> bool:
    """Whether ``messages`` hold a row of the source kind whose record names no accepted request (``credited``) and
    that no ``retained`` write proves: read from each row's kind and my record alone, before any shelf, place or
    room is read."""
    from ouroboros.context_budget import HOST_CONTEXT_KIND_KEY, HOST_TEXT_SHA_KEY

    rows = state.get("rows") if isinstance(state.get("rows"), dict) else {}
    return any(isinstance(row, dict) and row.get(HOST_CONTEXT_KIND_KEY) == SOURCE_ROWS_KIND
               and row.get(HOST_TEXT_SHA_KEY) not in retained
               and not isinstance((rows.get(row.get(HOST_TEXT_SHA_KEY)) or {}).get("credited"), bool)
               for row in messages)


def _unheard(state: Mapping[str, Any], entries: Any, heard: Mapping[str, Mapping[str, Any]],
             retained: Collection[str]) -> Tuple[set, set]:
    """``(gone, opened)``, read only: the digests of the unaccepted rows among ``entries`` (``_source_entries``) whose
    exact source or link ``heard`` no longer proves, and the sources such a row opened."""
    from ouroboros.held_note_sources import linked_by, source_header

    rows = state.get("rows") if isinstance(state.get("rows"), dict) else {}
    gone, opened = set(), set()
    for digest, stated, header in entries:
        record = rows.get(digest) or {}
        if isinstance(record.get("credited"), bool) or digest in retained:
            continue
        source, room, start, through = stated
        link = heard.get(source)  # its header line sits under ``SOURCE_HEADER``
        if link is None or header not in (source_header(room, start, through, linked_by(link), again)
                                          for again in (False, True)):
            gone.add(digest)
            if record.get("opened"):
                opened.add(source)
    return gone, opened


def _withdraw_unaccepted(ctx: Any, messages: List[Dict[str, Any]], heard: Mapping[str, Mapping[str, Any]], *,
                         retained_digests: Collection[str] = ()) -> frozenset:
    """Withdraw each unaccepted row whose exact source or link is no longer proved now. A source only such
    a row opened counts as never shown. Its positions are owed again; notices, ends and every accepted row stay.
    Returns the digests withdrawn; never raises: rows it could not examine stand."""
    withdrawn: frozenset = frozenset()
    try:
        from ouroboros.context_budget import HOST_TEXT_SHA_KEY

        entries = _source_entries(messages)
        if not entries:
            return withdrawn  # no source row here: my record is neither read nor made
        state = _state(ctx)
        gone, opened = _unheard(state, entries, heard, retained_digests)
        if not gone:
            return withdrawn
        messages[:] = [row for row in messages if not (isinstance(row, dict) and row.get(HOST_TEXT_SHA_KEY) in gone)]
        withdrawn = frozenset(gone)
        for digest in gone:
            state["rows"].pop(digest, None)
        standing = {stated[0] for row in messages if (stated := _source_stated(row)) is not None}
        state["shown"] = [source for source in state["shown"] if source not in opened or source in standing]
        log.info("held note relay: withdrew %d source row(s) no accepted request carried", len(gone))
    except Exception:
        log.debug("held note relay: the rows no accepted request carried were not revalidated", exc_info=True)
    return withdrawn


# --- room ------------------------------------------------------------------------------------------------------------

def _window(fit: Mapping[str, Any]) -> Optional[int]:
    """The most a measured request may hold on this route beside its reply reserve, in calibrated tokens (its own
    admission line); ``None`` when the route's capacity is unknown."""
    capacity = fit.get("capacity_total_tokens")
    if type(capacity) is not int or capacity <= 0:
        return None
    return capacity - int(fit.get("response_reserve_tokens") or 0)


def _choose(heads: list, texts: list, rowed: list, free: int, price: Callable[[int], int],
            mandatory: bool) -> Tuple[list, List[int], bool]:
    """``(heads, kept rows per piece, least)`` for ``free`` tokens beside the notices ``texts``, which always come;
    ``price`` turns JSON-escaped characters into this route's tokens. A head comes whole while it fits, else as its
    reader line where that is shorter; a head no reader of this actor reads comes whole when ``mandatory`` and waits
    when not. The source pieces keep the newest rows the rest holds (``held_note_sources.fitted``); when not even
    their gap lines fit it, each piece takes its shorter form, its rows whole or one gap line naming them all.
    ``least``: nothing here can be said in fewer tokens."""
    from ouroboros.held_note_sources import fitted, piece_text
    from ouroboros.memory_view import json_chars

    def cost(text: str) -> int:
        return price(json_chars(text))

    chosen, least, used = [], True, cost(_HEAD_HEADER)
    for head in heads:
        whole, told = cost("\n".join(head["lines"])), cost(head["told"]) if head["told"] else None
        shorter = told is not None and told < whole
        if used + whole <= free or not (shorter or (told is None and not mandatory)):
            chosen.append((head, head["lines"]))
            used, least = used + whole, least and not shorter
        elif shorter:
            chosen.append((head, [head["told"]]))
            used += told
    spent = (used if chosen else 0) + sum(cost(piece_text(piece)) for piece in texts)
    kept = fitted(rowed, price, free - spent) if rowed and free > spent else None
    if kept is None:
        return chosen, [len(piece["rows"]) if cost(piece_text(piece)) <= cost(piece_text(piece, 0)) else 0
                        for piece in rowed], least
    return chosen, list(kept), False


def _rows(chosen: list, notices: list, rowed: list, kept: list) -> List[Tuple[dict, dict]]:
    from ouroboros.context_budget import bound_host_row
    from ouroboros.held_note_sources import piece_text

    rows = []
    if chosen:
        lines = [_HEAD_HEADER, *(line for _head, form in chosen for line in form)]
        rows.append((bound_host_row(HEAD_CHANGES_KIND, "\n".join(lines)), {"heads": chosen}))
    rows += [(bound_host_row(SOURCE_ROWS_KIND, piece_text(piece)), {"piece": piece}) for piece in notices]
    rows += [(bound_host_row(SOURCE_ROWS_KIND, piece_text(piece, count)), {"piece": piece, "kept": count})
             for piece, count in zip(rowed, kept)]
    return rows


def _fit(messages: List[Dict[str, Any]], heads: list, pieces: list,
         measure: Optional[Callable[[list], Mapping[str, Any]]], mandatory: bool) -> List[Tuple[dict, dict]]:
    """The rows this tail adds: everything whole when the request measured with it fits the window (or its capacity
    is unknown); else chosen within what the request leaves (``_choose``), measured again with them and chosen again
    within what a refused candidate lacked, at most ``_RESTEPS`` times, then in the least form. The least form goes in
    past the window when ``mandatory`` (its request's own admission decides); else nothing is added there."""
    from ouroboros.memory_floor import tokens_of

    texts, rowed = [piece for piece in pieces if "rows" not in piece], [piece for piece in pieces if "rows" in piece]
    whole = _rows([(head, head["lines"]) for head in heads], texts, rowed, [None] * len(rowed))
    fit = (measure([*messages, *(row for row, _meta in whole)]) or {}) if measure is not None else {}
    window = _window(fit)
    if window is None or int(fit.get("estimated_input_tokens") or 0) <= window:
        return whole
    fit = measure(messages) or {}
    estimated, raw = int(fit.get("estimated_input_tokens") or 0), fit.get("raw_input_tokens")
    density = fit.get("measurement_density")
    ratio = (estimated / raw if type(raw) is int and raw > 0 and estimated > 0 else
             float(density) if isinstance(density, (int, float)) and density > 0 else 1.0)
    free = (_window(fit) or window) - estimated
    for step in range(_RESTEPS + 1):
        chosen, kept, least = _choose(heads, texts, rowed, free if step < _RESTEPS else 0,
                                      lambda chars: math.ceil(tokens_of(chars) * ratio) + 1, mandatory)
        rows = _rows(chosen, texts, rowed, kept)
        if not rows:
            break
        after = measure([*messages, *(row for row, _meta in rows)]) or {}
        over = int(after.get("estimated_input_tokens") or 0) - (_window(after) or window)
        if over <= 0 or (least and mandatory):
            return rows
        if least:
            break
        free -= over
    return []


def _book(state: Dict[str, Any], rows: List[Tuple[dict, dict]], read: Dict[str, Any]) -> None:
    """What the rows this tail adds need later: a change's versions, the stamp a whole head was read at, the rows a
    source row names shown above and whether it opens its room, the rooms shown and ended, the notices said."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY

    for row, meta in rows:
        record = state["rows"].setdefault(row[HOST_TEXT_SHA_KEY], {})
        if "heads" in meta:
            whole = [head for head, form in meta["heads"] if form is head["lines"]]
            if bases := {head["topic"]: head["ref"] for head in whole if head["kind"] == "diff"}:
                record["bases"] = bases
            if any(head["kind"] == "whole" for head in whole) and read.get("stamp"):
                record["stamp"] = list(read["stamp"][0]) if read["stamp"][0] else None
            continue
        piece = meta["piece"]
        if piece.get("named") is not None:
            read.setdefault("named", set()).add(piece["named"])
        if piece.get("end"):
            state["ended"] = sorted({*state["ended"], piece["name"]}, key=str)
        elif "rows" in piece:
            shown = piece["rows"][len(piece["rows"]) - meta["kept"]:] if meta["kept"] is not None else piece["rows"]
            if claims := [[item.seq, item.address] for item in shown if item.drawn]:
                record["claims"] = claims
            if piece["name"] not in state["shown"]:
                record["opened"] = True
                state["shown"] = sorted({*state["shown"], piece["name"]}, key=str)


def _prune(state: Dict[str, Any], messages: List[Dict[str, Any]]) -> None:
    """Forget what rows of mine a fold retired need."""
    from ouroboros.context_budget import HOST_TEXT_SHA_KEY

    standing = {row.get(HOST_TEXT_SHA_KEY) for row in messages
                if _kind(row, HEAD_CHANGES_KIND) or _kind(row, SOURCE_ROWS_KIND)}
    state["rows"] = {digest: record for digest, record in state["rows"].items() if digest in standing}
    state["absent"] = [digest for digest in state["absent"] if digest in standing]


# --- the round's tail and the accepted request --------------------------------------------------------------------

def _situation(ctx: Any, read: Optional[Dict[str, Any]] = None
               ) -> Optional[Tuple[Any, Any, Dict[str, Any], Dict[str, Any], Tuple[str, ...], list]]:
    """``(core, root, read, state, names, selection)`` of a work that hears held notes: its plan's core, its data root,
    what this process read, what its rows proved, its situation names and the heads they hold on the shelf now.
    ``None`` for a work without a view or one started on declared input alone."""
    from ouroboros.contracts.task_contract import task_input_sources
    from ouroboros.tool_access import canonical_data_root

    core = getattr(getattr(ctx, "context_fit_plan", None), "core", None)
    if core is None or task_input_sources(_task(ctx)) == "declared":
        return None
    root = canonical_data_root(ctx)
    if read is None:
        read, state = _read(ctx), _state(ctx)
        _take_seed(ctx, state, read)
    else:  # a reader that may change nothing of this work: its own copy of what this process read, my record as it is
        state = getattr(ctx, STATE_ATTR, None) or {}
    names = _names(ctx, root, read)
    return core, root, read, state, names, _selection(ctx, root, names, read) if names else []


def append_round_changes(round_ctx: Any, messages: List[Dict[str, Any]]) -> bool:
    """A round's tail (``loop_round_limits._run_round_compaction``), measured on the adopted route as a tool batch is;
    without the round's schema set the window's capacity is unknown. What this tail owes is never left unsaid: the
    request it builds goes through its own admission next, which no row of mine bypasses (the module docstring's
    Room)."""
    from ouroboros import loop

    tool_ctx, schemas, round_id = round_ctx.tools._ctx, round_ctx.tool_schemas, str(round_ctx.round_idx)
    return _append(tool_ctx, messages, None if schemas is None else (
        lambda candidate: loop._measure_tool_result_batch(tool_ctx, candidate, schemas, round_id=round_id)), True, True)


def append_held_changes(ctx: Any, messages: List[Dict[str, Any]], *,
                        measure: Optional[Callable[[list], Mapping[str, Any]]] = None, mandatory: bool = False) -> bool:
    """Append the head row and the source rows a boundary outside the round's tail owes (a Live connection's; the
    module docstring has the contract); True when it appended any. ``measure(candidate)`` returns the Main measurement
    fields of a candidate request: nothing is appended past the window it reports, and what waits stays owed. Without
    it the window's capacity is unknown. ``mandatory``: only for a caller that measures, fits or refuses its own
    request before every send, as a round does; then what this boundary owes is added in its least form past that
    window too."""
    return _append(ctx, messages, measure, mandatory, False)


def _append(ctx: Any, messages: List[Dict[str, Any]], measure: Optional[Callable[[list], Mapping[str, Any]]],
            mandatory: bool, ordinary: bool) -> bool:
    if ctx is None:
        return False
    links_read = not ordinary
    try:
        found = _situation(ctx)
        if found is None:
            return False
        core, root, read, state, names, selection = found
        _prune(state, messages)
        pieces = _source_pieces(ctx, root, names, messages, read, state, ordinary)
        links_read = True
        heads = _head_statements(ctx, root, core, selection, messages, read, state)
        rows = _fit(messages, heads, pieces, measure, mandatory) if heads or pieces else []
        _book(state, rows, read)
        messages.extend(row for row, _meta in rows)
        read["failing"] = None  # a whole tail read and stated: a later failure is said again
        return bool(rows)
    except Exception as exc:  # nothing this tail owes is covered: all of it stays owed
        if not links_read:  # an ordinary request holds no unaccepted source row on links this tail could not read
            _withdraw_unaccepted(ctx, messages, {})
        if not _once(ctx, "failing", exc, "my held notes or their linked sources could not be read") or not ordinary:
            return False  # a Live boundary only logs it
        from ouroboros.context_budget import bound_host_row
        from ouroboros.held_note_sources import flat

        messages.append(bound_host_row(HEAD_CHANGES_KIND, f"{_UNREAD_LINE} ({flat(f'{type(exc).__name__}: {exc}')})"))
        return True


def _once(ctx: Any, key: str, exc: Exception, what: str) -> bool:
    """Whether this failure is new: a warning once per kind (``key`` in what this process read) until the reading it
    failed succeeds again and clears ``key``; a debug line while it repeats. Never raises."""
    kind = type(exc).__name__
    try:
        read = _read(ctx)
        new, read[key] = read.get(key) != kind, kind
    except Exception:
        new = True
    log.log(logging.WARNING if new else logging.DEBUG, "held note relay: %s (%s); what it owes stays owed", what, kind,
            exc_info=True)
    return new


def _texts(content: Any) -> str:
    """The text one physical row's content holds, its blocks joined as they were sent."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(_texts(block) for block in content)
    if isinstance(content, Mapping):
        return "".join(_texts(content.get(key)) for key in ("text", "content") if key in content)
    return ""


def _physical_text(ctx: Any, observation: Mapping[str, Any], delivered_rows: Optional[list] = None) -> Optional[str]:
    """The text the observed request held as it was sent, read once per accepted request that has something to prove:
    its sealed candidate's rows and a native lane's own system, or the rows a Live connection states it delivered (its
    response's delivered snapshot); ``None`` without either. Only it proves a capture or a drawn
    row whole: a separate row of mine is proven by its exposed unit."""
    from pathlib import Path

    from ouroboros.context_compaction import physical_message_rows
    from ouroboros.observability import read_blob_ref, read_call_manifest_ref

    if observation.get("exposure_basis") == "live_delivered_rows":
        return ("\n".join(_texts(row.get("content")) for row in delivered_rows if isinstance(row, Mapping))
                if delivered_rows is not None else None)
    ref = observation.get("physical_source_ref")
    if observation.get("physical_source_status") != "observed_projection" or not ref:
        return None
    for root in dict.fromkeys(filter(None, (getattr(ctx, "budget_drive_root", None), getattr(ctx, "drive_root", None)))):
        try:
            manifest = read_call_manifest_ref(Path(root), ref, task_id=ctx.task_id)
            sealed = read_blob_ref(Path(root), manifest["full_payload_ref"], task_id=ctx.task_id)
            rows = physical_message_rows(sealed)
            if rows is not None:
                return "\n".join(_texts(content) for content in [
                    sealed.get("system"), *(row.get("content") for row in rows if isinstance(row, Mapping))])
        except (OSError, ValueError, KeyError, TypeError):
            log.debug("held note relay: the accepted request's candidate is not readable here", exc_info=True)
    return None


def _held_capture(ctx: Any, observation: Mapping[str, Any]) -> Dict[str, str]:
    """Per topic, the label and head the observed request's view holds whole: my plan's own capture, less the heads its
    projection shortened (``held_note_form``). This is the plan's word; ``credit_sent`` proves each in the text the
    request held as sent (``_physical_text``)."""
    from ouroboros.held_notes import HeldNoteSection

    plan = getattr(ctx, "context_fit_plan", None)
    sent = observation.get("memory_core_sha256")
    if sent and not _own_core(plan, sent):
        return {}
    addressed = (observation.get("memory_facts") or {}).get("host_sections_addressed", ())
    stepped = {row.get("section_id") for row in addressed if isinstance(row, Mapping) and row.get("held_note_form")}
    return {part.topic: _label_and_head(part) for part in getattr(getattr(plan, "core", None), "dynamic_sections", ())
            if isinstance(part, HeldNoteSection) and part.section_id not in stepped}


def _captured_carriers(ctx: Any, observation: Mapping[str, Any], held: Dict[str, str], read: dict) -> set[str]:
    """Captured heads live in the changing block C. Cache its renderer identity, not an earlier send's proof."""
    if (observation.get("physical_source_status") != "observed_projection" or not held
            or not (carriers := observation.get("physical_carriers")) or not (mode := observation.get("memory_mode"))):
        return set()
    from ouroboros.context_assembly_trace import digest

    projection = ctx.context_fit_plan.projection(mode)
    previous, sha, topics = read.get("capture_carrier", (None, "", set()))
    if previous is not projection:
        blocks = projection.system_message().get("content")
        block = blocks[-1].get("text", "") if isinstance(blocks, list) and blocks else ""
        sha, topics = digest(block), {topic for topic, head in held.items() if head in block}
        read["capture_carrier"] = projection, sha, topics
    return topics if sha in carriers else set()


def credit_sent(ctx: Any, messages: Any = None, *, observation: Optional[Mapping[str, Any]] = None,
                delivered_rows: Optional[list] = None) -> None:
    """After an accepted request (``loop._record_transcript_prefix``, after ``record_context_view``; a Live connection
    passes its response's delivered snapshot alongside the canonical observation): what its exposure proves of my rows.
    ``messages`` is unused: a plan or a logical transcript proves nothing. Only an exposure counts, the candidate's
    (``observed_projection``) or a Live connection's delivered rows; without one nothing changes. A source row carried
    the first time makes its positions this work's for good, less those it names shown above that this request did not
    draw; a change carried without its version is stated whole at the next tail; the rows of mine this request lacked
    stand as no version (``absent``). Nothing is withdrawn. Use located block hashes for capture proof when available;
    otherwise read this request's text at most once, never borrow proof from an earlier request."""
    if ctx is None:
        return
    try:
        from ouroboros.context_budget import HOST_TEXT_SHA_KEY
        from ouroboros.context_compaction import _unit_from_slice
        from ouroboros.held_note_sources import owed

        observation = getattr(ctx, "_last_context_observation", None) if observation is None else observation
        if not isinstance(observation, Mapping) or not (
                observation.get("physical_source_status") == "observed_projection"
                or observation.get("exposure_basis") == "live_delivered_rows"):
            return
        observed, state = observation.get("messages"), _state(ctx)
        if not isinstance(observed, list):
            return
        exposed = {(ref.get("unit_id"), ref.get("raw_sha256")) for ref in observation.get("exposed_units") or ()
                   if isinstance(ref, Mapping)}
        mine, carried = [], {}
        for index, row in enumerate(observed):
            if _kind(row, HEAD_CHANGES_KIND) or _kind(row, SOURCE_ROWS_KIND):
                unit = _unit_from_slice(observed, index, index, trace_refs_by_tool_call_id={})
                digest = row[HOST_TEXT_SHA_KEY]
                mine.append((digest, row))
                carried[digest] = carried.get(digest, False) or (
                    unit is not None and (unit.unit_id, unit.raw_sha256) in exposed)
                if carried[digest] and _kind(row, SOURCE_ROWS_KIND):  # observation precedes fallible range accounting
                    state["rows"].setdefault(digest, {}).setdefault("credited", False)
        plan, read = getattr(ctx, "context_fit_plan", None), _read(ctx)
        view: Dict[str, Any] = {}  # what the plan draws, and the text the request held as sent: each read at most once

        def sent_text() -> Optional[str]:
            if "text" not in view:
                view["text"] = _physical_text(ctx, observation, delivered_rows)
            return view["text"]

        def drawn(address: str) -> bool:
            if "drawn" not in view:
                view["drawn"] = (_drawn(ctx, read, observation.get("memory_facts") or {})
                                 if _own_core(plan, observation.get("memory_core_sha256")) else {})
            lines = view["drawn"].get(address)
            return bool(lines) and (text := sent_text()) is not None and "\n".join(lines) in text

        for digest, row in mine:
            record = state["rows"].setdefault(digest, {})
            if not carried[digest]:
                continue
            stated = _source_stated(row)
            if stated is not None and (not record.get("credited") or record.get("failed")):
                source, _room, start, through = stated
                prior = set(record.get("failed", ())) if record.get("credited") else None
                failed = {seq for seq, address in record.get("claims", ())
                          if (prior is None or seq in prior) and not drawn(address)}
                if isinstance(source, str):  # covered first: a cover that fails leaves the record owing as before
                    _cover(state, source, owed(start, through, [[seq, seq] for seq in failed]) if prior is None else
                           [[seq, seq] for seq in prior - failed])
                record.update(credited=True, failed=sorted(failed))
            for topic, _revision, kind, _since in _statements(row):
                ref = (record.get("bases") or {}).get(topic)
                if kind != "diff" or ref is None or topic in record.get("unbased", ()):
                    continue
                if ref != "capture":
                    lacked = not carried.get(ref, False)
                else:
                    if "held" not in view:
                        view["held"] = held = _held_capture(ctx, observation)
                        view["verified"] = _captured_carriers(ctx, observation, held, read)
                    head = view["held"].get(topic)
                    lacked = head is None or (topic not in view["verified"] and (
                        (text := sent_text()) is None or head not in text))
                if lacked:
                    record["unbased"] = sorted({*record.get("unbased", ()), topic})
        state["absent"] = sorted(digest for digest, ok in carried.items() if not ok)
        read["credit_failing"] = None
    except Exception as exc:  # what this request did not credit stays uncredited, and so owed and revalidated
        _once(ctx, "credit_failing", exc, "an accepted request's rows could not be credited")
