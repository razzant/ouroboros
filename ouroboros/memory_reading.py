"""A mark of reading follows delivery: what an actor was shown whole or read, and what its acts count as read.

One predicate for every reader (BIBLE P1, "the unread is named"):

- **Recording.** At each accepted model request (``loop._record_transcript_prefix``, after a usable answer) the
  host notes, from facts the request already holds:
  - the rows of the work's own room the request's view drew whole: the lane-1 rows the selected forms of "This
    room" did not shorten (``memory_floor.kept_level`` of that request's projection), merged only across adjacent
    stream positions; a room's row selection need not be dense;
  - the waking event, the place arrivals an answered send covered (``presence_continuation.covered_send``) and
    the messages of the waking event's thread snapshot (``presence_context._thread_snapshot``);
  - my human's rows the view drew whole (``owner_words_sources``) and records it drew whole (notes, retold sections,
    story records); words another conversation's block drew whole count nothing: only an act in their room does;
  - exact reads (``memory_read(rows=true)``, ``memory_read(node_id=…)``) whose result this request carried whole:
    a read is staged when its tool runs and credited only once an accepted request delivered it, row by row as the
    delivered text holds each row whole; a row or record too long for one page counts once its windows reach its end.
    A record is read at one revision (the one named, else the one current at the read): its windows join only within
    that revision, and the record keeps which revision was read (``revisions``), as it does for a story record the
    view drew whole;
  - the finished works whose own gist the request carried whole (``gists``): the gist is that work's telling of its
    rows, so a later telling may stand over those rows through it (``memory_coverage``), never as rows read.
  The record lives in the work's usage, so it survives a park, a pause and a resume with the work's saved state.
  A room's ``exact`` map keeps the new proofs apart from compatibility fields an older body can still write.
- **The stamp.** A work's finish carries ``read_spans`` (``stamp``: its own room's spans, its exact reads of other
  rooms, the events and thread messages, my human's rows by digest); a work under this rule starts with an empty
  one (``task_results``), so a work that never wrote its own finish counts nothing. A finish written before this
  rule has none and keeps the positional rule. An unversioned span's stored endpoints are observed; its interior
  alone cannot prove a row that changed membership. A mixed finish keeps the exact proofs beside those ranges.
- **Consideration.** ``Acts`` indexes a room's considering acts (an outward reply, a quiet finish, a ``fold_read``
  finish) once; a question is logarithmic and ``claims`` gives each row its earliest fold in one walk of the folds.
  An act never names a row after its own position. A reply counts its work's finish stamp wherever that finish
  lives (``reply_marks``), nothing while its work has not ended.
- **Delegated coverage** reads the same record (``memory_coverage``).
"""
from __future__ import annotations

import bisect
import logging
import threading
from collections import Counter
from operator import itemgetter
from typing import AbstractSet, Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from ouroboros.recorded_text import sha256_recorded as _digest
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID

STAMP = "read_spans"
RECORD = "memory_reading"  # usage key: kept with the work's saved state (checkpoints, parks, pauses)
NOTHING: Dict[str, Any] = {"room": None, "spans": [], "events": [], "messages": []}  # counts nothing
_LOCK = threading.Lock()
_KEY = 80  # the opening of a staged text, found in the delivered result before its digest is compared
log = logging.getLogger(__name__)
ProjectChats = Optional[AbstractSet[int] | Callable[[], Optional[AbstractSet[int]]]]


# --- spans ----------------------------------------------------------------------------------------

def merged(spans: Iterable[Sequence[int]]) -> List[List[int]]:
    """Integer position intervals, overlapping or touching ones joined: no stream position lies between ``b`` and
    ``b + 1``, so a join never names a row neither interval held."""
    out: List[List[int]] = []
    for first, last in sorted((int(a), int(b)) for a, b in spans):
        if out and first <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], last)
        else:
            out.append([first, last])
    return out


def inside(spans: Sequence[Sequence[int]], pos: int, starts: Optional[Sequence[int]] = None, *,
           endpoints_only: bool = False) -> bool:
    """Whether ``pos`` lies in a sorted, merged list of spans, with or without a prebuilt starts index."""
    at = (bisect.bisect_right(spans, pos, key=itemgetter(0)) if starts is None else bisect.bisect_right(starts, pos)) - 1
    return at >= 0 and (pos in spans[at] if endpoints_only else spans[at][0] <= pos <= spans[at][1])


def needs_exact_span(room: str, entry: Tuple[Any, Mapping[str, Any], int],
                     project_chat_ids: ProjectChats = None) -> bool:
    """Whether this row can join the room after a legacy span was written across its position."""
    address, meta, _ = entry
    try:
        written = int(meta.get("chat_id", address.get("chat_id", WEB_UI_CHAT_ID)))
    except (TypeError, ValueError):
        written = WEB_UI_CHAT_ID
    routed_through_main = meta.get("logical_room_chat_id") == WEB_UI_CHAT_ID
    if room != str(WEB_UI_CHAT_ID):
        if not room.isdecimal() or written != int(room):
            return room.isdecimal()
        # A physical Telegram opening or a logical Main reply can gain Project membership through binding
        # even when its written chat number matches the Project's.
        if (direction := meta.get("direction")) == "in":
            from ouroboros.chat_references import TELEGRAM_SOURCE, telegram_chat_row

            source = meta.get("source")
            collision_candidate = source == TELEGRAM_SOURCE and telegram_chat_row(
                source, written, meta.get("client_message_id"))
        else:
            collision_candidate = direction == "out" and not meta.get("type") and routed_through_main
    elif meta.get("schedule_report_only") is True:
        return True
    else:
        collision_candidate = routed_through_main
    if written != WEB_UI_CHAT_ID and collision_candidate:
        projects = project_chat_ids() if callable(project_chat_ids) else project_chat_ids
        return projects is None or written in projects
    return False


def span_evidence(entry: Mapping[str, Any], key: str) -> Tuple[Sequence[Sequence[int]], Sequence[Sequence[int]]]:
    """Exact proof and legacy-compatible ranges, separately. Older bodies only write the latter."""
    exact = (entry.get("exact") or {}).get(key, ())
    compatible = entry.get(key, ())
    return exact, () if compatible is exact or compatible == exact else compatible


def message_keys(message: Any, conversation: Any = "") -> List[str]:
    """A provider message's identities, as the thread snapshot marks its waking message (``message_id``, ``id``,
    ``ts``), each scoped by its conversation so that two chats' numbers never meet."""
    if not isinstance(message, Mapping):
        return []
    return [f"{conversation}:{value}" for value in (message.get("message_id"), message.get("id"), message.get("ts"))
            if value not in (None, "")]


def sender_of(meta: Mapping[str, Any]) -> str:
    """The work a delivery of mine records as its sender: the row's task, else the delivery's own origin."""
    origin = (meta.get("transport") or {}).get("origin") if isinstance(meta.get("transport"), Mapping) else None
    return str(meta.get("task_id") or (origin.get("task_id") if isinstance(origin, Mapping) else "") or "")


def row_keys(meta: Mapping[str, Any]) -> Tuple[str, List[str]]:
    """``(event id, message keys)`` of a row from its stored facts."""
    from ouroboros.dialogue_provenance import place_row_facts

    facts = place_row_facts(meta)
    return str(facts.get("source_event_id") or ""), message_keys(facts.get("message"), facts.get("conversation_id") or "")


# --- recording ------------------------------------------------------------------------------------

def whole_positions(room: Mapping[str, Any], gone: Mapping[str, Iterable[str]]) -> List[int]:
    """Positions of the lane-1 rows ``memory_view._room_text`` draws whole under the selected forms ``gone``:
    a row it turns into an opening, a pointer, a work's gist or an aggregate count is not whole; an immune row is."""
    from ouroboros.memory_view_work import folded_work_rows

    short = {ident.removeprefix("bare:") for step in ("F2", "F7", "F7p") for ident in gone.get(step, ())}
    work = folded_work_rows(room, gone)
    return [item["pos"] for item in room.get("lane1") or ()
            if item.get("program_source") != "late_result"
            and (item.get("immune") or (item["address"] not in short and item["address"] not in work))]


def record_of(ctx: Any, usage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The work's reading record, in its usage when it has one (saved with the work), else on the context."""
    holder = usage if isinstance(usage, dict) else getattr(ctx, "_accumulated_usage", None)
    if not isinstance(holder, dict):
        holder = getattr(ctx, "_reading_holder", None)
        if not isinstance(holder, dict):
            holder = {}
            setattr(ctx, "_reading_holder", holder)
    record = holder.get(RECORD)
    if not isinstance(record, dict):
        record = holder[RECORD] = {"spans_exact": True}
    for key, empty in (("rooms", {}), ("events", []), ("messages", []), ("nodes", []), ("windows", {}),
                       ("pending", []), ("revisions", {}), ("gists", {})):
        record.setdefault(key, empty)
    return record


def _add(record: Dict[str, Any], room: Any = None, *, spans=(), read=(), shas=(), events=(), messages=(),
         nodes=(), drawn=()) -> None:
    """Only observed ordinals enter a span, even when a reader reports a complete page in dialogue order."""
    if room is not None:
        entry = record["rooms"].setdefault(str(room), {})
        # Only the finish's own room and explicit reads go in the considering stamp, not other drawn words.
        for key, positions in (("spans", spans), ("read", read), ("drawn", drawn)):
            if positions:
                exact, legacy = span_evidence(entry, key)
                proved = merged([*exact, *((pos, pos) for pos in positions)])
                entry.setdefault("exact", {})[key] = proved
                if not legacy:
                    entry[key] = proved  # also readable after downgrade; an older writer cannot amend the proof
            elif key != "drawn":
                entry.setdefault(key, [])
        entry["shas"] = sorted({*entry.get("shas", ()), *(str(s) for s in shas if s)})
    for key, values in (("events", events), ("messages", messages), ("nodes", nodes)):
        record[key] = sorted({*record[key], *(str(value) for value in values if value)})


def _staged(line: str) -> Dict[str, Any]:
    return {"key": line[:_KEY], "length": len(line), "sha": _digest(line)}


def row_window_fingerprint(room: Any, entry: Tuple[Any, Any, int], rendered: str) -> str:
    """Bind character coordinates to this room, stored occurrence and exact rendered row."""
    address, _row, pos = entry
    return _digest(f"{room}\n{pos}\n{address['row_sha256']}\n{rendered}")


def note_read(ctx: Any, room: Any, entries: Sequence[Tuple[Any, Any, int, str]], *,
              window: Optional[Tuple[Tuple[Any, Any, int], int, int, int, str, str]] = None) -> None:
    """Stage whole rendered entries and optionally one window (entry, begin, end, total, text, row fingerprint).

    An accepted request must deliver the staged text (``note_view``).
    A fingerprint binds the whole rendered row, not just the words in this window.
    """
    from ouroboros.tool_call_log import current_tool_call_id

    if ctx is None or not (entries or window):
        return
    # An older body restoring pending reads must also credit these entries one by one.
    staged = {"call": current_tool_call_id(), "room": str(room), "contiguous": False,
              "rows": [[int(entry[2]), str(entry[0]["row_sha256"]), _staged(entry[3])] for entry in entries]}
    if window is not None:
        entry, begin, end, total, text, fingerprint = window
        staged["window"] = [int(entry[2]), begin, end, total, _staged(text), "row:" + fingerprint]
    with _LOCK:
        record_of(ctx)["pending"].append(staged)


def note_node(ctx: Any, node_id: Any, text: str, start: int, revision: Any = "") -> None:
    """An exact read of one record returned ``text`` from character ``start``, as of ``revision`` (the one the read
    named, else the record's current one then): staged until an accepted request delivers it whole. Its continuation
    is the result's window line (``result_window``: the first line ``chars a–b of n; next_start=N`` or
    ``…; complete``), never a word of the body."""
    import re
    from ouroboros.tool_call_log import current_tool_call_id

    if ctx is None or not node_id or not text:
        return
    found = re.search(r"^chars \d+–\d+ of \d+; (?:next_start=(\d+)|complete)", text, re.M)
    found = found if found and found.group(1) else None
    with _LOCK:
        record_of(ctx)["pending"].append({"call": current_tool_call_id(), "node": str(node_id), "text": _staged(text),
                                          "begin": int(start or 0), "next": int(found.group(1)) if found else None,
                                          "revision": str(revision or "")})


def note_listed(ctx: Any, entries: Iterable[Tuple[Any, str, Any]]) -> None:
    """A room's read (``memory_read(room_id=…)``) returned these records whole, each ``(id, its text as printed, the
    revision printed)``: staged as an exact read of each from its first character to its end, credited when an
    accepted request delivers that text whole. The stub of a record too large for the page is not among them."""
    from ouroboros.tool_call_log import current_tool_call_id

    if ctx is None:
        return
    with _LOCK:
        record_of(ctx)["pending"].extend(
            {"call": current_tool_call_id(), "node": str(ident), "text": _staged(text), "begin": 0, "next": None,
             "revision": str(revision or "")} for ident, text, revision in entries if ident and text)


def _delivered(content: str, staged: Mapping[str, Any]) -> bool:
    """Whether ``content`` holds the staged text whole: its opening found, the slice from there matching its digest."""
    start = content.find(staged["key"])
    while start >= 0:
        if _digest(content[start:start + staged["length"]]) == staged["sha"]:
            return True
        start = content.find(staged["key"], start + 1)
    return False


def _tool_texts(messages: Sequence[Mapping[str, Any]], calls: Iterable[str]) -> Dict[str, str]:
    """The text of the tool results of ``calls`` this request carried, and of no other."""
    from ouroboros.loop_messages import _extract_plain_text_from_content

    wanted = set(calls)
    return {str(m.get("tool_call_id")): _extract_plain_text_from_content(m.get("content"))
            for m in messages or () if isinstance(m, Mapping) and m.get("role") == "tool"
            and str(m.get("tool_call_id") or "") in wanted}


def _proved(record: Dict[str, Any], ident: str, revision: str, lead: Optional[bool] = True) -> None:
    """``ident`` was shown whole or read at ``revision``. ``lead``: a bare id stands at it from now on
    (``revisions``); False: only when the record holds none; None: never (a room's own entry, which set no such
    revision before and sets none now). A revision that does not lead stays beside the one that does (``proved``,
    a list an id of revisions that did not lead when they came), so no proof is lost to the order they came in."""
    held = record["revisions"].get(ident)
    if lead or (held is None and lead is not None):
        record["revisions"][ident], revision = revision, held
    if revision and revision != record["revisions"].get(ident):
        others = record.setdefault("proved", {}).setdefault(ident, [])
        if revision not in others:
            others.append(revision)


def read_revision(record: Mapping[str, Any], ident: Any, versions: Sequence[str]) -> Optional[str]:
    """The latest of a record's ``versions`` (oldest first) this work was shown whole or read; None when none of them."""
    known = {(record.get("revisions") or {}).get(ident), *((record.get("proved") or {}).get(ident) or ())}
    return next((version for version in reversed(versions) if version in known), None)


def _promote(record: Dict[str, Any], messages: Sequence[Mapping[str, Any]]) -> None:
    """Credit each staged read this request carried: only the rows and records its delivered text held whole."""
    if not record["pending"]:
        return
    texts, left = _tool_texts(messages, {str(staged.get("call") or "") for staged in record["pending"]}), []
    for staged in record["pending"]:
        content = texts.get(staged.get("call") or "")
        if content is None:
            if staged.get("contiguous") is True:
                staged["contiguous"] = False  # a later downgrade must also credit these staged rows one by one
            left.append(staged)  # not delivered yet: a later accepted request may carry it
            continue
        if staged.get("node") and _delivered(content, staged["text"]):
            # Two pages of one record read at two revisions are two partial reads, never one whole one.
            revision = str(staged.get("revision") or "")
            window = "node:" + staged["node"] + ("@" + revision if revision else "")
            got = record["windows"].setdefault(window, {"got": [], "end": None})
            if staged.get("next") is None:
                got["end"] = staged.get("begin", 0)  # the window that reached the record's end
            else:
                got["got"] = merged([*got["got"], [staged.get("begin", 0), max(staged.get("begin", 0), staged["next"] - 1)]])
            end = got["end"]
            if end is not None and (end == 0 or got["got"] and got["got"][0][0] == 0 and got["got"][0][1] >= end - 1):
                _add(record, nodes=[staged["node"]])
                if revision:
                    _proved(record, staged["node"], revision)
                if revision and staged["node"] not in record.get("story_shown", (staged["node"],)):
                    record["story_shown"].append(staged["node"])  # read since the capture: its older form is not newer
                record["windows"].pop(window, None)
        if staged.get("node"):
            continue
        whole = [pos for pos, _sha, text in staged["rows"] if _delivered(content, text)]
        if (window := staged.get("window")) and isinstance(window[-1], str) and window[-1].startswith("row:"):
            # Old staged windows ended in a text receipt, not a rendered-row identity. They never complete a new read.
            pos, begin, end, total, text, key = window
            if (end > begin or total == 0) and _delivered(content, text):
                got = record["windows"].setdefault(key, {"pos": pos, "room": staged["room"], "total": total, "got": []})
                got["got"] = merged([*got["got"], [begin, max(begin, end - 1)]])
                if total == 0 or got["got"][0][0] == 0 and got["got"][0][1] >= total - 1:
                    whole.append(pos)
                    record["windows"].pop(key, None)
        _add(record, staged["room"], read=whole)
    record["pending"] = left


def reads_staged(ctx: Any) -> bool:
    """Whether this work holds an exact read no delivery has credited yet. A look only: it takes no lock and creates
    no record, so a live call's media loop may ask it."""
    holder = getattr(ctx, "_accumulated_usage", None)
    if not isinstance(holder, dict):
        holder = getattr(ctx, "_reading_holder", None)
    record = holder.get(RECORD) if isinstance(holder, dict) else None
    return isinstance(record, dict) and bool(record.get("pending"))


def note_delivered(ctx: Any, rows: Sequence[Mapping[str, Any]]) -> None:
    """A proof of delivery that is not an accepted request of the text loop: the rows a live call's adopted
    connection held when a usable answer of it ended (``live_context_view.record_live_exposure``). The staged reads
    those rows carry are credited exactly as a request's are (``_promote``): a result not among them stays staged,
    and one cut short credits only the rows and records it held whole. Nothing a view drew is credited here: these
    rows do not prove which form of the call's start view its connection carried. A failure credits nothing."""
    with _LOCK:
        try:
            record = record_of(ctx)
            _promote(record, rows)
            if isinstance(holder := getattr(ctx, "_accumulated_usage", None), dict):
                holder[STAMP] = stamp(record)
        except Exception:
            log.warning("reading record unavailable; this delivery's reads count nothing", exc_info=True)


def _arrivals(ctx: Any) -> Tuple[List[str], List[str]]:
    """``(event ids, message keys)``: the waking event and the place arrivals an answered send covered
    (``reply_anchor``'s covered set), and the waking event's thread snapshot messages."""
    metadata = getattr(ctx, "task_metadata", None) or {}
    event = ((metadata.get("presence") or {}).get("event") or {}) if isinstance(metadata, Mapping) else {}
    delivered = getattr(ctx, "_presence_delivered", None) or []
    covered = delivered[:int(getattr(ctx, "_presence_covered", 0) or 0)]
    history = ((event.get("conversation") or {}).get("thread_history") or {}) if isinstance(event, Mapping) else {}
    thread = (history.get("data") or {}).get("messages") if isinstance(history, Mapping) else None
    keys = [key for row in thread or () for key in message_keys(row, event.get("conversation_id") or "")]
    return [str(row["source_event_id"]) for row in [event, *covered] if row.get("source_event_id")], keys


def _room_whole(snapshot: Any, gone: Mapping[str, Sequence[str]]) -> List[Mapping[str, Any]]:
    """The room's own entries the view drew whole: its unsealed notes, its retold sections and its pages."""
    room = snapshot.room if isinstance(snapshot.room, dict) else {}
    notes = [] if gone.get("F8a") else [n for n in room.get("notes") or () if n["id"] not in gone.get("F8", ())]
    return [*notes, *(r for r in [*room.get("legacy", ()), *room.get("under_parts", ())]
                      if r["id"] not in gone.get("F4", ()) and not r.get("standing"))]


def _drawn_records(snapshot: Any, gone: Mapping[str, Sequence[str]]) -> List[str]:
    """Record ids the view drew whole: unsealed notes, retold sections and pages of the room, story records."""
    from ouroboros.memory_view_account import quote_holder

    # A record whose words stand but whose quotes of my human's had to go is not whole either.
    cut = {quote_holder(ident) for ident in gone.get("F7", ()) if ident.startswith("quote:")}
    shortened, counted_rooms = {*gone.get("F5", ()), *gone.get("F5l", ()), *cut} - {*gone.get("F5w", ())}, set(gone.get("F3", ()))
    # A start that draws its older pages as one count (F5a) still draws whole every entry it did not shorten: each
    # account, telling, page and part outside F5 and F5l (``memory_view``'s story renderer).
    # A retold record is whole only where the story's renderer prints its words (``memory_view_legacy.retold_record``):
    # a gap, and a section whose words the capture did not keep, stand as one pointer line and are not read.
    story = [r["id"] for r in snapshot.story if r.get("id") and r["id"] not in shortened
             and not r.get("told_by")  # told through an account: its words are absent
             and not (r.get("kind") == "legacy" and (str(r.get("room_id")) in counted_rooms
                                                     or r.get("gap") or not r.get("text")))]
    return [*(r["id"] for r in _room_whole(snapshot, gone)), *story]


def _literal_gists(snapshot, messages, gone, drawn):
    """Attribute identical-looking words by the selected form, only in the delivered system view.

    The loop records its accepted conversation before provider layout changes. A copied line
    elsewhere in the request cannot stand for the view. Ordinary gists need no second render.
    """
    from ouroboros.memory_view import FloorLevel
    from ouroboros.memory_view_work import model_room

    leading = messages[0] if messages and isinstance(messages[0], Mapping) else {}
    if leading.get("role") != "system":
        return set()
    seen = set()

    def observe(lines, kind="framing", sources=(), form="whole", room_id=None):
        if lines and sources and form in ("whole", "gist") and kind in (
                "task_fact", "task_gist", "work", "conversation_task", "conversation_gist", "conversation_fold"):
            source = sources[-1] if kind == "conversation_fold" else sources[0]
            work = source.get("work_id") or source.get("task")
            if work in drawn and drawn[work] in " ".join(lines[0].split()):
                seen.add(work)
        return lines

    room, _ = model_room(snapshot, FloorLevel(tuple((gone or {}).items())), witness=observe)
    content = leading.get("content")
    if isinstance(content, list):
        # The changing context is the last system block, after the common text and story.
        block = content[-1] if content and isinstance(content[-1], Mapping) else {}
        content = block.get("text") if block.get("type") == "text" else None
    return seen if room and isinstance(content, str) and room in content else set()


def _sent_gists(snapshot: Any, messages: Sequence[Any], gone=None) -> Dict[str, Dict[str, Any]]:
    """The finished works whose own gist this request carried whole: ``«summary»``, as every form of the view draws
    a gist (a task's line, a work's line), stands whole in the request's host-built text, white space aside. A work
    drawn as a bare line, or whose gist was cut to its first sentence, is not among them; of several works with one
    and the same summary, none is unless the text holds a copy for each. Per work: the position of
    its gist's row (a later row of the work is no part of what that gist tells), the attempt that finished with it
    where recorded and, by room, the positions of my replies the gist is established for (``memory_view_work.bind``)."""
    from ouroboros.loop_messages import _extract_plain_text_from_content

    found: Dict[str, Dict[str, Any]] = {}
    rooms = [snapshot.room] if isinstance(snapshot.room, dict) else []
    rooms += [room for group in snapshot.conversations or () for room in group.get("rooms") or ()]
    for room in rooms:
        for task in room.get("lane2", room.get("tasks", ())) or ():
            if isinstance(task.get("gist"), Mapping) and task.get("task"):
                found.setdefault(str(task["task"]), {"gist": task["gist"], "replies": {}})
        for word in room.get("lane1", room.get("words", ())) or ():
            gist, work = word.get("gist"), str(word.get("work_id") or word.get("task_id") or "")
            if isinstance(gist, Mapping) and work and not work.startswith("relay:"):
                entry = found.setdefault(work, {"gist": gist, "replies": {}})
                if gist.get("established") and isinstance(word.get("pos"), int):
                    entry["replies"].setdefault(str(room.get("room_id")), []).append(word["pos"])
    if not found:
        return {}
    sent = " ".join(" ".join(_extract_plain_text_from_content(m.get("content")) for m in messages or ()
                             if isinstance(m, Mapping) and m.get("role") in ("system", "user")).split())
    # The text names no work. Works whose summaries are the same words are told apart only by how many copies
    # the request holds: a copy for each credits each, fewer credit none of them (which one it was is not known).
    drawn = {work: "«" + " ".join(str(entry["gist"].get("summary") or "").split()) + "»" for work, entry in found.items()}
    literals = {work: text for work, text in drawn.items() if "[JSON literal] " in text}
    proved = _literal_gists(snapshot, messages, gone, literals) if literals else set()
    sharing = Counter(drawn.values())
    return {work: {**{key: entry["gist"][key] for key in ("pos", "finish_attempt") if key in entry["gist"]},
                   "replies": entry["replies"]} for work, entry in found.items()
            if isinstance(entry["gist"].get("pos"), int) and (
                work in proved if work in literals else sent.count(drawn[work]) >= sharing[drawn[work]])}


def note_view(ctx: Any, usage: Optional[Dict[str, Any]] = None, messages: Optional[Sequence[Any]] = None) -> None:
    """After an accepted request: credit the reads it delivered and what its view drew whole, then keep the work's
    stamp in ``usage`` (the terminal fields carry it to the finish row). A failure leaves an empty stamp (it counts
    nothing) and a warning, never the positional rule."""
    from ouroboros.memory_floor import kept_level
    from ouroboros.section_floor import own_view

    holder = usage if isinstance(usage, dict) else getattr(ctx, "_accumulated_usage", None)
    with _LOCK:
        record, here = record_of(ctx, usage), None
        try:
            _promote(record, messages or ())
            plan = getattr(ctx, "context_fit_plan", None)
            core = getattr(plan, "core", None)
            snapshot = getattr(core, "memory_view", None)
            if snapshot is not None and snapshot.active:  # the waking thread and covered arrivals are the request's
                events, keys = _arrivals(ctx)  # own rows, whichever start it went with and whether or not lanes are
                _add(record, events=events, messages=keys)
            # A start sent again after a sleep was credited when its own capture was in this plan; the new one is not
            # shown, so nothing of it is credited. It is the capture this work holds from here on, though, taken
            # before any read the work now makes: the record names it with nothing settled, so such a read is kept
            # against its older form when it is first drawn (``story_shown`` below).
            noted = getattr(plan, "core_sha256", None)
            if snapshot is not None and snapshot.active and own_view(plan) is not plan:
                if noted and record.get("story_view") != noted:
                    record["story_view"], record["story_shown"] = noted, []
            elif snapshot is not None and snapshot.active:
                gone = dict(kept_level(snapshot, plan.projection(getattr(ctx, "active_context_mode", "") or "max")
                                       .memory_facts).addressed)
                room = snapshot.room if isinstance(snapshot.room, dict) else {}
                for source in (snapshot.owner_words_sources or {}).get("rows") or ():
                    if source.get("row_sha256") and source.get("room_id") is not None:
                        _add(record, source["room_id"], shas=[source["row_sha256"]])
                drawn = set(_drawn_records(snapshot, gone))
                _add(record, nodes=drawn)
                # Once a captured view, not once a round. The capture is named by the plan's own identity (``noted``:
                # the hash of its whole core, the view included).
                # The revisions the capture drew: a start's view is sent again every round, and a record this focus
                # read since at a later revision keeps that read. A capture met for the first time (its identity is
                # kept with the record, so a resumed work holds it) sets what it drew. The same capture again sets
                # only a record it draws whole for the first time (another route's wider form of it) and this focus
                # has not read exactly since (``story_shown``: what this capture has settled). A plan that names
                # no capture only fills in a record that holds no revision yet. That is the revision a bare id
                # stands at; whatever was drawn whole is proved either way (``_proved``).
                shown = {r["id"]: r["revision"] for r in snapshot.story if r.get("id") in drawn and r.get("revision")}
                if noted and record.get("story_view") != noted:
                    record["story_view"], record["story_shown"], settled = noted, sorted(shown), frozenset()
                elif noted:
                    if record.get("story_shown") is None:  # saved before this list: what it holds stays as it was read
                        record["story_shown"] = sorted(record["revisions"])
                    settled = frozenset(record["story_shown"])
                    record["story_shown"] += [ident for ident in shown if ident not in settled]
                else:
                    settled = frozenset(shown)
                for ident, revision in shown.items():
                    _proved(record, ident, revision, lead=ident not in settled)
                # The room's own entries (a nanny's room page, an unsealed note) drawn whole are shown at their
                # revision too: proved for a write that names it, and no more than that, as before.
                for entry in _room_whole(snapshot, gone):
                    if entry.get("revision") and entry["id"] not in shown:
                        _proved(record, entry["id"], entry["revision"], lead=None)
                # The gists likewise, once a capture in one set of forms (a wider form of the same capture can
                # carry whole a gist a narrower one cut); a plan that carries no identity is credited this round.
                # Crediting again only merges: a later position, a union of replies.
                level = (noted, tuple(sorted((step, tuple(ids)) for step, ids in gone.items())))
                if not noted or getattr(ctx, "_gists_noted", None) != level:
                    for work, gist in _sent_gists(snapshot, messages or (), gone).items():
                        kept = record["gists"].get(work)
                        if kept is None or gist["pos"] >= int(kept["pos"]):  # the later gist, with its own attempt
                            kept = record["gists"][work] = {**gist, "replies": kept["replies"] if kept else {}}
                        for room_id, positions in gist["replies"].items():
                            kept["replies"][room_id] = sorted({*kept["replies"].get(room_id, ()), *positions})
                    try:
                        ctx._gists_noted = level
                    except AttributeError:  # a context that keeps no attribute is searched again next round
                        pass
                # The words of my other conversations this level drew whole are shown to this focus, as its own
                # room's are: a write may stand over them (``memory_coverage._shown_row``). They are kept apart
                # from ``spans``, which alone the finish stamp carries, so what an act considers does not change.
                if snapshot.spec.other_conversations and snapshot.conversations and (
                        not noted or getattr(ctx, "_drawn_noted", None) != level):
                    from ouroboros.memory_view_conversation_forms import drawn_whole

                    for other, positions in drawn_whole(snapshot, gone).items():
                        _add(record, other, drawn=positions)
                    try:
                        ctx._drawn_noted = level
                    except AttributeError:
                        pass
                if snapshot.spec.room_lanes and room.get("room_id"):
                    here = str(room["room_id"])
                    _add(record, here, spans=whole_positions(room, gone))
            record["here"] = here or record.get("here")
            if isinstance(holder, dict):
                holder[STAMP] = stamp(record)
        except Exception:  # an unrecorded view counts nothing; it never falls back to the positional rule
            log.warning("reading record unavailable; this request's view counts nothing", exc_info=True)
            if isinstance(holder, dict):
                holder.setdefault(STAMP, dict(NOTHING))


def _stamp_ranges(entry: Mapping[str, Any], *keys: str) -> Tuple[List[List[int]], List[List[int]], bool]:
    proved, legacy = [], []
    for key in keys:
        exact, older = span_evidence(entry, key)
        proved.extend(exact)
        legacy.extend(older)
    # The compatibility union can bury a known endpoint of either input range in its interior.
    exact = merged([*proved, *((p, p) for span in legacy for p in span)])
    return (merged([*legacy, *exact]) if legacy else exact), exact, bool(legacy)


def stamp(record: Mapping[str, Any]) -> Dict[str, Any]:
    """The finish's stamp: its own room's spans (shown or read), its exact reads of other rooms (``reads``), my
    human's rows by digest, the events and thread messages."""
    here = record.get("here")
    entry = (record.get("rooms") or {}).get(str(here)) or {} if here else {}
    spans, exact_spans, legacy = _stamp_ranges(entry, "spans", "read")
    out = {"room": here, "spans": spans,
           "events": list(record.get("events") or ()), "messages": list(record.get("messages") or ())}
    if entry.get("shas"):
        out["shas"] = list(entry["shas"])
    reads, exact_reads = {}, {}
    for room, other in (record.get("rooms") or {}).items():
        if room == str(here):
            continue
        compatible, exact, older = _stamp_ranges(other, "read")
        legacy |= older
        if compatible:
            reads[room] = compatible
        if exact:
            exact_reads[room] = exact
    if reads:
        out["reads"] = reads
    if (spans or reads) and record.get("spans_exact") is True and not legacy:
        out["spans_exact"] = True
    else:
        if exact_spans:
            out["exact_spans"] = exact_spans
        if exact_reads:
            out["exact_reads"] = exact_reads
    return out


def finish_stamp(usage: Mapping[str, Any]) -> Dict[str, Any]:
    """The stamp a finish carries: the work's own, else an explicit empty one (a work under this rule that recorded
    nothing counts nothing; only a finish written before the rule has no stamp), with the messages of my human's that it
    named as settled (``delivery_facts.settled``)."""
    from ouroboros.delivery_facts import SETTLED

    kept = usage.get(STAMP)
    return {**(kept if isinstance(kept, Mapping) else NOTHING), **({"told": usage[SETTLED]} if usage.get(SETTLED) else {})}


# --- consideration --------------------------------------------------------------------------------

class _Index:
    """One room's acts, indexed once: the last unstamped position (the positional rule), merged spans bounded by
    each act's own position (its own room's, and its exact reads of this room), and the newest act naming each event,
    message and digest."""

    def __init__(self, room: str, acts: Sequence[Tuple[int, Optional[Mapping[str, Any]]]],
                 project_chat_ids: ProjectChats) -> None:
        self.room, self.project_chat_ids = room, project_chat_ids
        self.legacy = max((at for at, mark in acts if mark is None), default=-1)
        exact, interior, self.events, self.messages, self.shas = [], [], {}, {}, {}
        for at, mark in acts:
            if mark is None:
                continue
            for key, values in ((self.events, mark.get("events")), (self.messages, mark.get("messages"))):
                for value in values or ():
                    key[value] = max(key.get(value, -1), at)
            proved, older = _act_ranges(room, mark, at)
            exact.extend(proved)
            interior.extend(older)
            for sha in (mark.get("shas") or ()) if str(mark.get("room")) == room else ():
                self.shas[sha] = max(self.shas.get(sha, -1), at)
        self.exact, self.interior = merged(exact), merged(interior)
        self.keyed = bool(self.events or self.messages)

    def names(self, entry: Tuple[Any, Mapping[str, Any], int], keys: Callable[[], Tuple[str, List[str]]]) -> bool:
        pos = entry[2]
        if pos <= self.legacy or inside(self.exact, pos) or (
                self.shas.get(str(entry[0].get("row_sha256")), -1) >= pos):
            return True
        if inside(self.interior, pos) and not needs_exact_span(self.room, entry, self.project_chat_ids):
            return True
        if not self.keyed:
            return False
        event, messages = keys()
        return (bool(event) and self.events.get(event, -1) >= pos) or any(
            self.messages.get(key, -1) >= pos for key in messages)


def act_spans(room: str, mark: Mapping[str, Any]) -> List[Sequence[int]]:
    """A stamp's compatibility spans in ``room``: its own room's, else reads it made of that room."""
    if str(mark.get("room")) == room:
        return list(mark.get("spans") or ())
    return list(((mark.get("reads") or {}).get(room)) or ())


def _act_ranges(room: str, mark: Optional[Mapping[str, Any]], at: int) -> Tuple[List[Sequence[int]], List[Sequence[int]]]:
    """An act's exact positions and compatible legacy interiors, bounded by the act."""
    if mark is None:
        return [[-1, at]], []  # the pre-stamp positional rule
    spans = act_spans(room, mark)
    if mark.get("spans_exact") is True:
        return [[a, min(b, at)] for a, b in spans if a <= at], []
    proved = (mark.get("exact_spans") if str(mark.get("room")) == room
              else (mark.get("exact_reads") or {}).get(room)) or ()
    # The bound at `at` is a limit, never an original endpoint with proof of reading.
    exact: List[Sequence[int]] = [[a, min(b, at)] for a, b in proved if a <= at]
    exact.extend([p, p] for a, b in spans for p in ((a,) if a == b else (a, b)) if p <= at)
    return exact, [[a + 1, end] for a, b in spans if a < (end := min(b - 1, at))]


class Acts:
    """A room's considering acts, each ``(position, stamp)``: ``None`` is a finish written before stamps (it counts
    every row at or before it); a stamp names exactly what its work was shown or read, never a row after the act.
    The index is built once at the first question; an event or a thread message counts in any room of its act."""

    def __init__(self, room: Any, *, project_chat_ids: ProjectChats = None) -> None:
        self.room, self.acts, self._all = str(room), [], None
        self.project_chat_ids = project_chat_ids
        self._keys: Dict[int, Tuple[str, List[str]]] = {}
        self.ops = 0  # rows a fold walk examined (``claims``): flat in the number of folds a row misses

    def add(self, pos: int, mark: Optional[Mapping[str, Any]]) -> None:
        self.acts.append((int(pos), mark))
        self._all = None

    def __bool__(self) -> bool:
        return bool(self.acts)

    def _row_keys(self, entry: Tuple[Any, Mapping[str, Any], int]) -> Callable[[], Tuple[str, List[str]]]:
        def keys() -> Tuple[str, List[str]]:
            if id(entry[1]) not in self._keys:
                self._keys[id(entry[1])] = row_keys(entry[1])
            return self._keys[id(entry[1])]
        return keys

    def considers(self, entry: Tuple[Any, Mapping[str, Any], int]) -> bool:
        if self._all is None:
            self._all = _Index(self.room, self.acts, self.project_chat_ids)
        return self._all.names(entry, self._row_keys(entry))

    def claims(self, entries: Sequence[Tuple[Any, Mapping[str, Any], int]]) -> Dict[int, int]:
        """``{entry index: act index}``: for each entry some act names, the earliest such act by position, in one walk
        of the acts over the entries' sorted positions and key maps (an act claims only rows at or before it)."""
        named = [n for n, entry in enumerate(entries) if self.considers(entry)]  # the room's index rules out misses
        if not named:
            return {}
        order = sorted(named, key=lambda n: entries[n][2])
        by_key: Dict[str, List[int]] = {}
        if self._all.keyed or self._all.shas:
            for n in reversed(order):
                event, messages = self._row_keys(entries[n])() if self._all.keyed else ("", ())
                sha = str(entries[n][0].get("row_sha256"))
                keys = [*("m:" + m for m in messages), *(["e:" + event] if event else ()),
                        *(["s:" + sha] if sha in self._all.shas else ())]
                for key in keys:
                    by_key.setdefault(key, []).append(n)
        claimed: Dict[int, int] = {}
        plain, suspect = order, []
        if self._all.interior:
            plain = []
            for n in order:
                bucket = suspect if needs_exact_span(self.room, entries[n], self.project_chat_ids) else plain
                bucket.append(n)
        claim_plain = self._span_walk(entries, plain, claimed)
        claim_suspect = self._span_walk(entries, suspect, claimed) if suspect else None

        for act in sorted(range(len(self.acts)), key=lambda k: self.acts[k][0]):
            at, mark = self.acts[act]
            exact, interior = _act_ranges(self.room, mark, at)
            claim_plain(act, exact)
            claim_plain(act, interior)
            if claim_suspect is not None:
                claim_suspect(act, exact)
            proofs = mark or {}
            shas = proofs.get("shas") if str(proofs.get("room")) == self.room else ()
            for key in [*("e:" + e for e in proofs.get("events") or ()),
                        *("m:" + m for m in proofs.get("messages") or ()),
                        *("s:" + s for s in shas or ())]:
                pending = by_key.get(key)
                while pending and entries[pending[-1]][2] <= at:
                    self.ops += 1
                    claimed.setdefault(pending.pop(), act)
        return claimed

    def _span_walk(self, entries, order, claimed):
        positions = [entries[n][2] for n in order]
        skip = list(range(len(order) + 1))  # next unclaimed index in this partition

        def free(k):
            while skip[k] != k:
                skip[k] = skip[skip[k]]
                k = skip[k]
            return k

        def claim(act, spans):
            for a, b in spans:
                k, end = free(bisect.bisect_left(positions, a)), bisect.bisect_right(positions, b)
                while k < end:
                    self.ops += 1
                    claimed.setdefault(order[k], act)
                    skip[k] = k + 1
                    k = free(k + 1)

        return claim


def reply_marks(root: Any, tasks: Iterable[str]) -> Dict[str, Optional[Mapping[str, Any]]]:
    """What my replies count as read, for works whose finish row is not in hand: the stamp their stored result keeps;
    ``NOTHING`` while a work has not ended; the positional rule (None) for a work that ended before stamps or is
    not in the store. One indexed read of those works' status and stamp. A task store that cannot be read (absent,
    as in a read-only report's root, or failing) holds none of them: every one is not in the store, with one logged
    warning; a capture never fails on it."""
    import json
    import sqlite3

    from ouroboros.store import StoreError, open_store
    from ouroboros.task_status import FINAL_STATUSES

    ids = sorted({str(task) for task in tasks if task})
    if not ids:
        return {}
    found = {}
    try:
        with open_store(root, write=False) as txn:
            for task_id, status, mark in txn.conn.execute(
                    "SELECT t.task_id, t.status, CASE WHEN json_valid(b.body) THEN json_extract(b.body, '$.read_spans') "
                    "END FROM tasks AS t LEFT JOIN task_bodies AS b ON b.task_id = t.task_id "
                    "WHERE t.task_id IN (SELECT value FROM json_each(?))", (json.dumps(ids),)):
                stored = json.loads(mark) if isinstance(mark, str) and mark else None
                found[str(task_id)] = (NOTHING if str(status or "") not in FINAL_STATUSES  # not ended: whatever is stored
                                       else stored if isinstance(stored, dict) else None)
    except (sqlite3.Error, OSError, StoreError):
        log.warning("stored reading stamps unreadable; %d works take the positional rule", len(ids), exc_info=True)
        return {task: None for task in ids}
    return {task: found.get(task) for task in ids}
