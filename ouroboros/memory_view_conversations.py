"""My other conversations in every integrating focus: ``## Other conversations``, after ``## This room``.

Every focus that integrates -- a Main turn, a root, a wake of consciousness, a reply in a place -- holds every
other conversation of mine at some granularity (BIBLE P1 "The subject of continuity"); the focus's role decides
nothing here, a delegated child or nanny carries none of it (``ViewSpec.other_conversations``). One group per
conversation -- a place conversation without its thread, a Project, Main -- in a stable order by its key; the
focus's own room is ``## This room``. A group names where it is and who reads it (``RoomLabelResolver``), its
running work, and each of its rooms that has open rows, a note of mine or running work:

- a place room with a recorded living person's words or my outward reply (sealed rows too), or any non-place
  room, is **engaged**: its open words stay whole, notes stay whole, and tasks carry their host facts and first gist
  sentence. Without my human's confirmed words or forward or my outward reply it is **overheard**: line forms
  count its unread words with the conversation's other overheard rooms. A bot inside a conversation keeps its
  words too; children never travel as reports;
- arrivals from bots or my own unconfirmed account alone are **events**: the host names their first text,
  last recorded author, counts and reader. A tighter ordinary form counts such rooms per conversation.
  Arrivals without a recorded author are counted in the event line (owner choice A). Notes remain mine
  and stay whole even beside events; running work remains named in the group. These host forms owe no telling.

A writer's terminal rows its page links below it (``memory_sealing.linked_rows``) are that page's, never open
here. A room's later delivery of words it already holds (the same ``text_sha256``, not my human's; by the same
recorded speaker, or by none, with the same connector facts), and one row several rooms hold by membership beyond the one keeping it whole
(``_once``), is one line naming that earlier copy and its reader; its text is not read.
The capture keeps consideration and author facts: an act of mine (an outward reply, a quiet or ``fold_read``
finish) counts as read only what its work was shown whole or read (``memory_reading``), each fold keeping its own
sentence; a finish without that stamp counts every row before it. A replacement is my telling of the
same source printed in this block beside its address, a host fact, or a recorded
window/mode emergency. ``memory_forms.STAGES`` orders remote ordinary forms first,
then this room's intermediate replies, remote untold words, this room's final replies,
remote last-gist counts and story/notes; owner words stay whole until the physical floor.
The clean-start guard excludes emergencies when ordinary forms fit the complete frame.
Rendering and source classification live in ``memory_view_conversation_forms``. Texts are read
only for the open words a group may show, in one read;
sizes come from stored ``text_chars``.
"""
from __future__ import annotations

import contextlib
import datetime
import logging
from typing import AbstractSet, Any, Callable, Dict, Iterable, Iterator, List, Mapping, Optional, Set, Tuple

from ouroboros import chat_chain, memory_inventory, memory_view_events as events
from ouroboros.context_timing import timed, timed_section
from ouroboros.recorded_text import display_text, has_surrogate
from ouroboros.memory_view_rows import row_facts, row_mark, row_time, rows_upto
from ouroboros.memory_view_work import entry_reader_rank, stored_row_fields, task_lines
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.dialogue_provenance import (AGENT_AUTHOR, _derives, label_under_route, owner_speech, place_row_facts,
                                           recorded_person, recorded_speaker, row_class, transport_facts, warm_lineage)

_RANKS = ("retold", "considered", "nobody considered")  # F6w folds the first first
MAIN = str(WEB_UI_CHAT_ID)
Entry = Tuple[Dict[str, Any], Dict[str, Any], int]


def _instant(value: Any) -> Optional[datetime.datetime]:
    try:
        moment = datetime.datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return moment if moment.tzinfo else moment.replace(tzinfo=datetime.timezone.utc)


def conversation_of(room: str, entries: List[Entry], notes: List[Dict[str, Any]],
                    projects: Iterable[int]) -> Tuple[str, Dict[str, Any]]:
    """``(key, place facts)``: a place conversation is its provider, account and conversation, without the thread;
    Main and each Project are their own; any other room is its own too."""
    if room == MAIN:
        return "main", {}
    if room.lstrip("-").isdigit() and int(room) in projects:
        return f"project:{room}", {}
    for _address, meta, _pos in reversed(entries):
        facts = place_row_facts(meta)
        if facts.get("provider") and facts.get("conversation_id"):
            return ":".join(str(facts.get(key) or "") for key in ("provider", "account_id", "conversation_id")), facts
    key = next((str(note["origin"].get("conversation_key")) for note in notes
                if note.get("origin", {}).get("conversation_key")), "")
    return (key.rsplit(":", 1)[0], {}) if key.count(":") >= 3 else (f"room:{room}", {})


def _task_line(root_id: str, group: List[Tuple[Entry, Dict[str, Any]]], summaries: Mapping[str, Any],
               upto: str) -> Dict[str, Any]:
    """One line for a task's lane-2 rows in another conversation: the host's word for its ending from its stored
    facts and the root's closing sentence (the block names the task's reader once); children by count, never their
    words."""
    from ouroboros.memory_view import _task_status_row
    from ouroboros.memory_view_work import gist_opening

    terminal = _task_status_row(root_id, group)
    # The card's stored word ("Stopped", "Done"), as this task's own room reads it; a row without one keeps its status.
    status = (str(terminal[1].get("outcome") or terminal[1].get("status") or "status not recorded") if terminal is not None
              else "running or unreported")
    sentence = gist_opening(summaries.get(root_id) or {})
    children = {str(entry[1].get("task_id")) for entry, _cls in group
                if entry[1].get("task_id") and str(entry[1].get("task_id")) != root_id}
    first, last = group[0][0], group[-1][0]
    parts = ([f"children {len(children)}"] if children else []) + [f"rows {len(group)}"]
    summary = f"; «{sentence}»" if sentence else ""
    return {"task": root_id, **task_lines(root_id, row_time(first[1].get("ts"), upto), status, parts, summary),
            "first": chat_chain.format_address(first[0]), "last": chat_chain.format_address(last[0]),
            **stored_row_fields([entry for entry, _ in group]),
            "pos": first[2], "last_pos": last[2], "chars": sum(int(e[1].get("text_chars") or 0) for e, _c in group)}


@contextlib.contextmanager
def named_in(lost: Optional[Dict[str, Any]], what: str) -> Iterator[None]:
    """A read beside my conversations: its failure is named in ``lost`` by its error type, and they stay."""
    import sqlite3

    from ouroboros.store import StoreError

    try:
        yield
    except (sqlite3.Error, OSError, ValueError, AttributeError, StoreError) as exc:
        if lost is None:
            raise
        lost[what] = type(exc).__name__
        logging.getLogger(__name__).warning("memory view: %s unavailable (%s)", what, lost[what])


def capture(*args: Any, lost: Optional[Dict[str, Any]] = None, **facts: Any) -> List[Dict[str, Any]]:
    """The other conversations, by key (``_capture``). A dialogue that fails under them leaves none and is named in ``lost``:
    this room, my story and my marks were read before them. Without ``lost`` the failure is raised."""
    from ouroboros.memory_view_marks import unread_dialogue
    from ouroboros.store import StoreError

    try:
        return _capture(*args, lost=lost, **facts)
    except StoreError as exc:
        if lost is None:
            raise
        lost.update(unread_dialogue(exc, "marks", "story", "room"))
        return []


@timed_section("memory_view.conversations")
def _capture(store: Any, root: Any, spec: Any, label: Callable[..., str], by_room: Mapping[str, List[Entry]],
            notes: Mapping[str, List[Dict[str, Any]]], lineage: Mapping[str, Any], *, quiet: Mapping[str, List[Entry]],
            sealed: Mapping[str, List[Entry]], gaps: Mapping[str, set], projects: Any,
            summaries: Optional[Mapping[str, Any]] = None,
            ordered_seals: AbstractSet[str] = frozenset(), lost: Optional[Dict[str, str]] = None) -> List[Dict[str, Any]]:
    """The other conversations, by key. The full catalogue includes the focus room when calculating event readers;
    the visible groups then exclude it (``spec.room_id``). From the rows ``memory_inventory.open_rows_by_room`` read for this capture.
    ``lost`` takes the error type of a task store that did not say which works run; without it the failure is raised."""
    from ouroboros import memory_view as mv
    from ouroboros import memory_reading as reading
    from ouroboros.memory_room_activity import quiet_finishes, running_by_room
    from ouroboros.memory_sealing import linked_rows
    from ouroboros.memory_view_work import gists

    summaries = gists(by_room, chat_chain.format_address, quiet, sealed)[0] if summaries is None else summaries
    membership = memory_inventory.membership_facts(root)
    upto = rows_upto(entry for rows in by_room.values() for entry in rows)  # one for the block, stated in its opening
    running: Dict[str, List[str]] = {}
    with named_in(lost, "running_works"):
        running = running_by_room(root, by_room, notes, membership.bindings, projects or [])
    rooms = sorted(set(by_room) | set(notes) | {room for room, kinds in gaps.items() if kinds}
                   | {room for room, tasks in running.items() if tasks})
    linked = linked_rows(root, store, by_room, projects or ())
    here = {entry[0]["row_sha256"] for entry in by_room.get(str(spec.room_id), ())} if spec.room_lanes else set()
    # Every work whose finish row is in hand (with its stamp, or ended before stamps), and one read of the stored
    # stamp and status of the works whose replies are in hand (open, or sealed after their room's first open row)
    # and whose finish is not (``reading.reply_marks``).
    later = {}
    for room, rows in sealed.items():
        first_open = min((entry[2] for entry in by_room.get(room, ())), default=None)
        for entry in reversed(rows) if first_open is not None else ():
            if entry[2] > first_open:
                later.setdefault(room, []).append(entry)
            elif room in ordered_seals:
                break  # otherwise a resumed import can put a greater ordinal at an earlier coordinate
        if room in later:
            later[room].reverse()  # preserve the reader's order across these stamps
    finished: Dict[str, Tuple[int, Mapping[str, Any]]] = {}
    ended = set()
    for rows in (*by_room.values(), *quiet.values(), *later.values()):
        for _a, meta, pos in rows:
            ended.add(_finished(meta, pos, finished))
    stored = reading.reply_marks(root, {reading.sender_of(meta) for rows in (*by_room.values(), *later.values())
                                        for _a, meta, _p in rows if meta.get("direction") == "out"} - ended)
    # Labels come from the rows in hand (open and sealed): a room's newest row that came over a transport, whose tail
    # metadata 7 keeps its conversation's name and audience. Only rooms none of whose rows carries them, and their
    # conversations, read the newest inbound row's transport, all in one read (``warm``), never a row per room.
    in_hand = {room: [*sealed.get(room, ()), *by_room.get(room, ())] for room in rooms}
    samples = {room: next((meta for _address, meta, _pos in reversed(rows) if meta.get("transport")
                           or meta.get("presence_provenance")), None) for room, rows in in_hand.items()}
    unnamed = [room for room, meta in samples.items() if _scalars([meta] if meta else []) is None]
    places = (conversation_of(room, in_hand[room], notes.get(room, []), membership.project_chat_ids)[1]
              for room in unnamed)
    getattr(label, "warm", lambda _rooms: None)([*unnamed, *(chat for place in places if place and (chat := _conversation_chat(place)) is not None)])
    warm_lineage(lineage, ((meta, pos) for room in rooms for _address, meta, pos in sealed.get(room, ())))
    groups: Dict[str, Dict[str, Any]] = {}
    shown: List[Tuple[Dict[str, Any], Entry, Dict[str, Any], Any]] = []  # (room, row, author, earlier copy or None)
    for room in rooms:
        held = by_room.get(room, [])
        entries = [entry for entry in held if entry[0]["row_sha256"] not in linked]
        if held and not entries and not notes.get(room) and not running.get(room) and not gaps.get(room):
            continue  # all that is open here are pages' own later rows, linked below them: nothing waits here
        classed = [(entry, row_class(entry[1], pos=entry[2], **lineage)) for entry in entries]
        spoken = [(entry, cls) for entry, cls in classed if cls["lane"] == 1]
        key, place = conversation_of(room, held or sealed.get(room, []), notes.get(room, []), membership.project_chat_ids)
        # The acts that consider here (§3.4 (i)): my outward replies, quiet finishes and ``fold_read`` finishes,
        # each counting what its work was shown whole or read (``memory_reading``); a finish without that stamp
        # counts every row at or before it, as before the stamp existed.
        replies = [entry for entry, cls in spoken if _outward(cls["author"])]
        ours = any(_ours(entry[1], cls["author"]) for entry, cls in spoken)
        participated = not place or bool(replies) or any(cls["author"].get("owner_confirmed") is True for _entry, cls in spoken)
        lowest = min((entry[2] for entry in entries), default=-1)  # by stream position: display order may differ
        for address, meta, pos in reversed(sealed.get(room, ())):
            if ours and participated and lowest < 0:
                break
            if ours and participated and pos < lowest:
                if room in ordered_seals:
                    break
                continue  # this row adds nothing; a different coordinate can still carry a later act
            author = row_class(meta, pos=pos, **lineage)
            if author["lane"] == 1:
                participated |= author["author"].get("owner_confirmed") is True
            if author["lane"] == 1 and _outward(author["author"]):
                ours, participated = True, True
                replies += [(address, meta, pos)] if pos > lowest else []
            elif author["lane"] == 1 and _ours(meta, author["author"]):
                ours = True
        engaged = not place or ours
        overheard = bool(place) and engaged and not participated
        # A reply counts its work's finish stamp wherever that finish lives (a stamp of another room names only its
        # events and thread messages here); a work not in hand and not read above keeps the positional rule.
        # In an overheard room only stamped acts create a debt (``counted``): an act from before the rule ranks as
        # before but makes no room owe a page.
        # An act before the room's lowest open position names no open row: it stays out of every index.
        lowest = lowest if entries else None
        acts, folding, telling, debt = (reading.Acts(room, project_chat_ids=membership.project_chat_ids) for _ in range(4))
        for _address, meta, pos in replies:  # open, or sealed after the first open row
            task = reading.sender_of(meta)
            mark = finished[task][1] if task in finished else stored.get(task)
            acts.add(pos, mark)
            debt.add(pos, mark) if mark is not None else None
        stamped = {e[0]["row_sha256"]: e for e in [*quiet.get(room, ()), *held]
                   if e[1].get("fold_read") is True and e[1].get("wake_summary") and _mark(e[1]) is not None}
        legacy = max((e for e in held if e[1].get("fold_read") is True and e[1].get("wake_summary")
                      and _mark(e[1]) is None), key=lambda e: e[2], default=None)  # the last one tells, as before
        folds = [e for e in sorted([*stamped.values(), *([legacy] if legacy else [])], key=lambda e: e[2])
                 if lowest is not None and e[2] >= lowest]
        for _address, meta, pos in (e for e in [*quiet_finishes(quiet.get(room, ()), lineage), *(
                e for e in held if e[1].get("fold_read") is True and e[1].get("wake_summary"))] if lowest is not None and e[2] >= lowest):
            acts.add(pos, _mark(meta))
            debt.add(pos, _mark(meta)) if _mark(meta) is not None else None
        for _address, meta, pos in folds:
            folding.add(pos, _mark(meta))
        for _address, meta, pos in (e for e in held if e[1].get("wake_summary") and lowest is not None and e[2] >= lowest):
            telling.add(pos, _mark(meta))
            debt.add(pos, _mark(meta)) if _mark(meta) is not None else None
        noted = max((_instant(note.get("ts")) for note in notes.get(room, ()) if _instant(note.get("ts"))), default=None)
        sample = samples[room]
        group = groups.setdefault(key, {"key": key, "rooms": [], "running": [], "latest": "", "place": bool(place),
                                        "rows_upto": upto})
        if place and "label" not in group:  # a conversation; its rooms carry their own ids
            group["label"] = conversation_label(label, place, [meta for _a, meta, _p in in_hand[room]])
        facts = memory_inventory.room_facts(store, room, entries, lineage, len(notes.get(room, ())),
                                            classes=[cls for _entry, cls in classed])
        if not membership.rooms.complete:  # the view and directory each name this capture's gap once
            facts["placement_incomplete"] = True
        latest = str(facts.get("latest") or "")
        group["latest"] = max(group["latest"], latest)
        group["running"] = sorted({*group["running"], *running.get(room, ())})
        newest = max(entries, key=entry_reader_rank, default=None)
        item: Dict[str, Any] = {"room_id": room, "label": label(room, sample), "engaged": engaged, "facts": facts,
                                "running_tasks": list(running.get(room, ())),
                                "overheard": overheard,
                                "first": lowest if lowest is not None else -1,
                                "notes": [], "words": [], "tasks": [], "silent": "", "folds": [],
                                "newest": chat_chain.format_address(newest[0]) if newest else "",
                                "last": max((entry[2] for entry in entries), default=-1)}
        stated = _room_route(room, in_hand[room]) if place and engaged else ""
        if stated:
            item["via"] = display_text(stated)  # its room line states the route once (``render_group``)
        group.setdefault("label", item["label"])
        group["rooms"].append(item)
        if not engaged:
            previous = [(e, row_class(e[1], pos=e[2], **lineage)) for e in sealed.get(room, ())]
            item["events"] = events.capture([*previous, *spoken])
        item["notes"] = list(notes.get(room, ()))
        again = _repeats(sorted((*sealed.get(room, ()), *held), key=lambda entry: entry[2]))
        folded_rows: Dict[int, List[Entry]] = {}  # by the fold that first counted them: each keeps its sentence
        visible = [(entry, cls) for entry, cls in spoken if entry[0]["row_sha256"] not in here  # once, in this room
                   and room != str(spec.room_id) and (engaged or cls["author"]["kind"] == "host"
                                                      or (cls["author"]["kind"] == "place_fact"
                                                          and entry[1].get("direction") == "out"))]
        # What my human told me stays whole, and so does a relay row, which may carry their words quoted (``relay_quotes``):
        # a fold of what a finish read stands for its room's other words only. One walk of the folds per room.
        foldable = [n for n, (entry, cls) in enumerate(visible) if not owner_speech(entry[1], cls["author"], forwards=True)
                    and cls["author"]["kind"] != "host" and entry[1].get("type") != "relay_entry"] if folding else []
        claims = folding.claims([visible[n][0] for n in foldable]) if foldable else {}
        claimed = {foldable[k]: act for k, act in claims.items()}
        for n, (entry, cls) in enumerate(visible):
            if n in claimed:
                folded_rows.setdefault(claimed[n], []).append(entry)
                continue
            author = cls["author"]
            host = author["kind"] == "host"
            owner = not host and owner_speech(entry[1], author, forwards=True)
            # Under the room's route, an untransported row says so. Program and standalone host rows also
            # travel apart from that heading; a transport they actually record stays explicit in both views.
            alone = host or author["kind"] == AGENT_AUTHOR
            recorded = isinstance(entry[1].get("transport"), dict) and transport_facts(entry[1]["transport"])
            in_room = ({"in_room": label_under_route(entry[1], author, stated)}
                       if stated and not (alone and recorded) else {})
            if host:
                shown.append((item, entry, {**author, "rank": 1, "counted": False, **in_room}, None))
                continue
            told = telling.considers(entry)
            # The rank keeps every act, an act from before the rule too; ``counted`` (what awaits a page) takes in an
            # overheard room only stamped acts.
            considered = told or acts.considers(entry)
            counted = (debt if overheard else acts).considers(entry) or told and not overheard  # an act of mine named it
            rank = 0 if told else 1 if not _unconsidered(entry, cls["author"], considered) or (
                noted is not None and (_instant(entry[1].get("ts")) or noted) <= noted) else 2
            shown.append((item, entry, {**author, "rank": rank, "counted": counted, **in_room},
                          None if owner else again.get(entry[0]["row_sha256"])))
        for k, rows in sorted(folded_rows.items()):
            fold = folds[k]
            item["folds"].append({"sentence": str(fold[1]["wake_summary"]), "ts": str(fold[1].get("ts") or ""),
                                  "task": str(fold[1].get("task_id") or ""), "finish_address": chat_chain.format_address(fold[0]),
                                  "count": len(rows), "owing": sum(1 for e in rows if not overheard or debt.considers(e)), "chars": sum(int(e[1].get("text_chars") or 0) for e in rows),
                                  "from": chat_chain.format_address(rows[0][0]), "to": chat_chain.format_address(rows[-1][0]),
                                  "first_ts": rows[0][1].get("ts"), "last_ts": rows[-1][1].get("ts"),
                                  **stored_row_fields(rows), "stream_span": [min(e[2] for e in rows), max(e[2] for e in rows)]})
        tasks: Dict[str, List[Tuple[Entry, Dict[str, Any]]]] = {}
        for entry, cls in classed:
            task = str(entry[1].get("root_task_id") or entry[1].get("task_id") or "")
            if cls["lane"] == 2 and task:
                tasks.setdefault(task, []).append((entry, cls))
        item["tasks"] = sorted((_task_line(task, rows, summaries, upto) for task, rows in tasks.items()),
                               key=lambda line: line["pos"])
    focus: Dict[str, str] = {}
    with named_in(lost, "running_works"):
        focus = _running_focus(root, {task for group in groups.values() for task in group["running"]})
    for group in groups.values():
        group["running"] = [f"get_task_result(task_id='{task}')" + (f": {focus[task]}" if task in focus else "")
                            for task in group["running"]]
        group["rooms"].sort(key=lambda room: (room["first"] if room["first"] >= 0 else 1 << 62, room["room_id"]))
    shown = _once(shown, [room for key in sorted(groups) for room in groups[key]["rooms"]])
    event_rooms = [room for group in groups.values() for room in group["rooms"] if room.get("events")]
    rows = timed("memory_view.conversations.read_rows", mv._row_texts, root,
                 [entry for _item, entry, _author, earlier in shown if earlier is None]
                 + [entry for room in event_rooms for entry in events.text_entries(room["events"])])
    _write_lines(shown, event_rooms, rows, root, upto)
    ordered = [groups[key] for key in sorted(groups)]
    if event_rooms or any(room["overheard"] or len(group["rooms"]) > 1 for group in ordered for room in group["rooms"]):
        events.locate_catalogue(ordered)  # event, unread and several-room headers read their place in it
    for group in ordered:
        group["rooms"] = [room for room in group["rooms"] if room["room_id"] != str(spec.room_id)]
        group["latest"] = max((str(room["facts"].get("latest") or "") for room in group["rooms"]), default="")
        visible = sorted({task for room in group["rooms"] for task in running.get(room["room_id"], ())})
        group["running"] = [f"get_task_result(task_id='{task}')" + (f": {focus[task]}" if task in focus else "")
                            for task in visible]
    return [group for group in ordered if group["rooms"]]


@timed_section("memory_view.conversations.render_rows")
def _write_lines(shown, event_rooms, rows, root, upto):
    """Render words and their exact reader references after selecting and reading their source rows.

    ``rows`` parses a body when it is asked for: each place that shows it gets its words, then the body goes, as all of
    them together weigh more than the words of every room. Kept to the end are the rows an event room samples and the
    host's notices, which are compared whole across a room."""
    from ouroboros import memory_view as mv
    from ouroboros.host_notice import coalesce_room_host_items
    from ouroboros.unanswered_owner_mail import annotate_unanswered_words

    sampled = {entry[0]["row_sha256"] for room in event_rooms for entry in events.text_entries(room["events"])}
    places: Dict[str, List[int]] = {}
    for n, (_item, entry, _author, _earlier) in enumerate(shown):
        places.setdefault(entry[0]["row_sha256"], []).append(n)
    words: List[Optional[Dict[str, Any]]] = [None] * len(shown)
    texts: Dict[str, Dict[str, Any]] = {}
    for sha, row in rows:
        for n in places.get(sha, ()):
            words[n] = _word(mv, shown[n], {sha: row}, root, upto)
        if sha in sampled or any(words[n]["kind"] == "host" for n in places.get(sha, ())):
            texts[sha] = row
    for room in event_rooms:
        events.finish_capture(room["events"], texts)
    by_room: Dict[int, tuple[Dict[str, Any], List[Tuple[str, Dict[str, Any]]]]] = {}
    for n, (item, entry, _author, _earlier) in enumerate(shown):
        word = words[n] if words[n] is not None else _word(mv, shown[n], {}, root, upto)  # no row answered its address
        by_room.setdefault(id(item), (item, []))[1].append((entry[0]["row_sha256"], word))
    # One batch over every room's whole owner rows (a copy naming another room's row carries no second fact).
    annotate_unanswered_words(root, [word for _item, pairs in by_room.values() for _sha, word in pairs])
    for item, pairs in by_room.values():
        item["words"].extend(coalesce_room_host_items(pairs, texts))


def _word(mv, place, texts, root, upto="") -> Dict[str, Any]:
    """One shown row's words in its room, from its body in ``texts``."""
    item, entry, author, earlier = place
    # A wordless reaction leaves its target's words to its own reader (``dialogue_provenance.reaction_note``).
    heading = {**author, "label": author["in_room"]} if "in_room" in author else None
    word = mv._spoken(entry, author, texts, root, room=item["room_id"], upto=upto, heading=heading, reaction_excerpt=False)
    if earlier is not None:  # the earlier copy's words: one line naming it, this row's text never read
        first, where = {"ts": earlier[0]["ts"], "address": chat_chain.format_address(earlier[0]),
                        **row_facts(earlier[0])}, earlier[1] or item["room_id"]
        same = "the same words as" if earlier[1] is None else f"the same row as in room {where},"
        word.update(again=first["address"], again_room=where,
                    line=f"{word['head']} delivered again: {same} [{row_mark(first)}]")
    return {**word, "id": f"{item['room_id']}:{word['address']}", "rank": author["rank"],
            "counted": author.get("counted", False)}


def _once(shown: List[Tuple[Dict[str, Any], Entry, Dict[str, Any], Any]],
          order: List[Dict[str, Any]]) -> List[Tuple[Dict[str, Any], Entry, Dict[str, Any], Any]]:
    """Each canonical row (its ``row_sha256``) whole once in the block: a row several of my rooms hold by membership
    (``memory_inventory.rooms_of_row``: where it was written, the Projects its binding names) keeps its words in the
    room it was written in when that room shows it, else in the first room shown; every other room keeps its entry
    as one line naming that room and the row's reader (``(address, room)``). Membership, attribution and counts stay;
    only the same row, never equal words of another row (``_repeats``) or similar words."""
    rank = {id(item): n for n, item in enumerate(order)}
    holder: Dict[str, Tuple[Tuple[int, int], Dict[str, Any]]] = {}
    for item, entry, _author, earlier in shown:
        if earlier is None:
            key = (0 if item["room_id"] == str(chat_chain._row_chat_id(entry[1])) else 1, rank.get(id(item), 1 << 30))
            held = holder.get(entry[0]["row_sha256"])
            if held is None or key < held[0]:
                holder[entry[0]["row_sha256"]] = (key, item)
    marked = []
    for item, entry, author, earlier in shown:
        if earlier is not None:  # a later copy of words this room already holds (``_repeats``)
            earlier = (earlier, None)
        elif holder[entry[0]["row_sha256"]][1] is not item:
            earlier = (entry[0], holder[entry[0]["row_sha256"]][1]["room_id"])
        marked.append((item, entry, author, earlier))
    return marked


def conversation_label(label: Callable[..., str], place: Mapping[str, Any], rows: List[Mapping[str, Any]]) -> str:
    """A place conversation's own name, as each of its rooms' labels begins (``RoomLabelResolver``): its provider,
    account and conversation without a thread, named by the newest of ``rows`` that carries the conversation's scalars."""
    flow = {**{key: place.get(key) for key in ("provider", "account_id", "conversation_id")}, "thread_id": ""}
    scalars = _scalars(rows)
    chat = _conversation_chat(place)
    if chat is None:
        return "Place " + " ".join(display_text(str(flow[key] or "")) for key in ("provider", "conversation_id"))
    named = label(chat, {"transport": {**flow, **({"conversation": scalars} if scalars else {})}})
    return named.rsplit(" [chat_id=", 1)[0]


def _scalars(rows: List[Mapping[str, Any]]) -> Optional[Mapping[str, Any]]:
    """The conversation's own name and audience (tail metadata 7) from the newest of ``rows`` that carries them."""
    carried = (row["transport"] for row in reversed(rows) if isinstance(row.get("transport"), Mapping))
    return next((transport["conversation"] for transport in carried if isinstance(transport.get("conversation"), Mapping)),
                None)


def _conversation_chat(place: Mapping[str, Any]) -> Optional[int]:
    """A place conversation's own chat id, without a thread: the room ``conversation_label`` names it by."""
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id

    keys = [place.get(key) for key in ("provider", "account_id", "conversation_id")]
    key = conversation_key(*keys, "")
    return None if has_surrogate(key) else presence_chat_id(key)


def _room_route(room: str, rows: List[Entry]) -> str:
    """The route a place room's line states (``transport_facts``): that of the newest of its ``rows`` whose transport
    derives this room's chat id (``dialogue_provenance._derives``), else ``""``; heads under the line read relative to
    it (``label_under_route``)."""
    for _address, meta, _pos in reversed(rows) if room.lstrip("-").isdigit() else ():
        transport = meta.get("transport")
        if isinstance(transport, Mapping) and _derives(transport, int(room)):
            return transport_facts(transport)
    return ""


def _repeats(rows: List[Entry]) -> Dict[str, Dict[str, Any]]:
    """``row_sha256 -> the earlier copy's address`` of a room's later deliveries of words it already holds, its rows
    (sealed and open) in position order, the same non-empty words (``text_sha256``, whitespace aside): a row with no
    recorded speaker repeats the room's earliest copy, a recorded speaker's row only that speaker's own earliest copy
    (never an unrecorded one), and the same connector-facts digest from row_meta, in Main the same writer of a forward.
    Differing facts keep their own row and reader; edited words and wordless rows are none. No similarity, prefix or length."""
    first: Dict[Tuple[str, str, str], Dict[str, Any]] = {}  # (words, speaker or "" for any, facts) -> earliest copy
    found: Dict[str, Dict[str, Any]] = {}
    from ouroboros.dialogue_provenance import non_owner_author
    from ouroboros.presence_message_facts import forwarded_by

    for address, meta, _pos in rows:
        if non_owner_author(meta):  # the neutral receipt's text is not the letter's identity or words
            continue  # repeated appearances of one letter are already covered by _once
        digest = meta.get("text_sha256") if int(meta.get("text_chars") or 0) else ""
        if digest:
            speaker, facts = recorded_speaker(meta), str(meta.get("message_facts_sha256") or forwarded_by(meta))
            earlier = first.get((digest, speaker, facts))
            if earlier is not None and earlier["row_sha256"] != address["row_sha256"]:
                found[address["row_sha256"]] = earlier
            first.setdefault((digest, "", facts), address)
            first.setdefault((digest, speaker, facts), address)
    return found


def _ours(row: Mapping[str, Any], author: Mapping[str, Any]) -> bool:
    """A recorded living person or my outward reply, including before the open frontier."""
    return events.starts_conversation(author)


def _outward(author: Mapping[str, Any]) -> bool:
    """My own outward row: a reply or delivery of mine, which considers what came before it; an arrival from my own
    account (``via == "own_account"``: an operator session or a ``gh`` call publishing as me) considers nothing."""
    return author.get("kind") == "ouroboros" and author.get("via") != "own_account"


def _mark(meta: Mapping[str, Any]) -> Optional[Mapping[str, Any]]:
    """A finish's stamp of what its work was shown here, or None: a finish written before the stamp existed."""
    mark = meta.get("read_spans")
    return mark if isinstance(mark, Mapping) else None


def _finished(meta: Mapping[str, Any], pos: int, finishes: Dict[str, Tuple[int, Mapping[str, Any]]]) -> str:
    """The work a finish row ends, keeping its latest stamped finish by stream pos across all row sets."""
    task = str(meta.get("task_id") or "")
    if not task or meta.get("summary_kind") not in ("terminal_root_projection", "terminal_result_projection") and (
            meta.get("quiet_finish") is not True):
        return ""
    stamp = _mark(meta)
    if stamp is not None and (task not in finishes or pos > finishes[task][0]):
        finishes[task] = pos, stamp
    return task


def _unconsidered(entry: Entry, author: Mapping[str, Any], considered: Any) -> bool:
    """A recorded person's words no act of mine counted as read, not my human's: words nobody considered (a silent
    room's count, ``F6w``'s last rank). ``considered``: whether an act counted it, the room's acts
    (``memory_reading.Acts``), or a position (every row at or before it). A reaction, a row with no recorded speaker,
    my words and my account's are not."""
    if not recorded_person(author) or owner_speech(entry[1], author, forwards=True):
        return False
    return not (considered if isinstance(considered, bool) else considered.considers(entry)
                if hasattr(considered, "considers") else entry[2] <= considered)


def nobody_considered(spoken: List[Tuple[Entry, Mapping[str, Any]]], considered: Any) -> int:
    """How many of a room's words nobody considered (``_unconsidered``)."""
    return sum(1 for entry, cls in spoken if _unconsidered(entry, cls["author"], considered))


@timed_section("memory_view.conversations.running_focus")
def _running_focus(root: Any, tasks: Set[str]) -> Dict[str, str]:
    """The focus each running task authored for itself, with its time (one read of their display documents)."""
    import json

    from ouroboros.focus import compact_focus
    from ouroboros.memory_view import _minute
    from ouroboros.task_store import display_documents

    found = {}
    for task, text in display_documents(root, tasks).items() if tasks else ():
        line = compact_focus(json.loads(text).get("focus"))
        if line and line.get("author_task_id") == task:
            found[task] = f"{' '.join(str(line['text']).split())} ({_minute(line['authored_at'])})"
    return found


from ouroboros.memory_view_conversation_forms import (  # noqa: F401 -- compatibility exports for existing readers
    source_index as source_index,
    _gist_lines as _gist_lines,
    _unread_line as _unread_line,
    _fold_line as _fold_line,
    group_form as group_form,
    floor_steps as floor_steps,
    identity_line as identity_line,
    render_group as render_group,
    pieces as pieces,
    owed as owed,
    folded_rooms as folded_rooms,
    owner_items as owner_items,
)
