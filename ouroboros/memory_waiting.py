"""Waiting classes and their closure acts; neutral measures of one captured memory view."""
import json
from collections import Counter
from functools import cache
from itertools import groupby
from types import MappingProxyType

from ouroboros.chronicle_store import is_late_review_mark
from ouroboros.late_review_marks import SURFACE_NAMES, clean_pass, landing_words, mark_outcome, outcome_words


WAITING_CLASSES = MappingProxyType({
    "late_reviews": {"subject": "late reviews", "action": "memory_mark",
                     "parameter": ("release_ids",),
                     "reader": "memory_read(room_id='late_reviews', start=0)",
                     "act": "memory_mark(release_ids=[...], reason=...)",
                     "focus": "integrating", "moment": "when folding"},
    "notes": {"subject": "unsealed mind notes", "action": "chronicle_write",
              "parameter": ("covers", "note_ids"),
              "reader": "memory_read(room_id='notes', start=0)",
              "act": "chronicle_write(kind='page', room_id=..., covers={'note_ids': [...]})",
              "focus": "integrating", "moment": "when folding"},
    "drafts": {"subject": "helper drafts awaiting my decision", "action": "chronicle_write",
               "parameter": ("accepted",),
               "reader": "memory_read(room_id=<room>, members=true) in each room named",
               "act": "chronicle_write(kind='decision', target_id=..., accepted=true|false, reason=...)",
               "focus": "integrating", "moment": "when folding"},
    "conversations": {"subject": "conversations whose words no page holds", "action": "chronicle_write",
                      "parameter": ("covers", "conversation"),
                      "reader": "memory_read(room_id='conversations', start=0)",
                      "act": "chronicle_write(kind='page', room_id=..., covers={'to': ..., 'conversation': true})",
                      "focus": "integrating", "moment": "when folding"},
})


def late_reviews(marks):
    return [mark for mark in marks if is_late_review_mark(mark)]


def mind_notes(notes):
    return [(room, note) for room, items in notes.items() for note in items if note.get("author_kind") == "mind"]


def measure(marks, notes, conversations=(), drafts=None):
    """Captured active marks, unsealed notes, my other conversations (``memory_view_conversations.capture``'s
    groups: what of them no page holds, no extra read) and the acting helper drafts no decision has met
    (``ChronicleStore.waiting_drafts``; None: not read). An open project awaits nothing by being open."""
    from ouroboros.memory_view_conversations import owed

    reviews, unsealed, debts = late_reviews(marks), mind_notes(notes), owed(conversations)

    def facts(items, date):
        stamps = [str(date(item) or "") for item in items]
        return {"count": len(items), "oldest": min(stamps) if stamps and all(stamps) else "unknown" if stamps else "none"}

    rooms = Counter(room for room, _note in unsealed)
    outcomes = [mark_outcome(mark) for mark in reviews]  # the facts published with each mark: no read here
    return {"late_reviews": {**facts(reviews, lambda mark: mark.get("ts")),
                             "in_rooms": len({str(mark["room_id"]) for mark in reviews if mark.get("room_id")}),
                             "without_room": sum(not mark.get("room_id") for mark in reviews),
                             "clean_pass": sum(1 for outcome in outcomes if clean_pass(outcome)),
                             "unrecorded": sum(1 for outcome in outcomes if outcome is None)},
            "notes": {**facts(unsealed, lambda item: item[1].get("date")),
                      "rooms": sorted(rooms.items(), key=lambda item: (-item[1], item[0]))[:3]},
            **({"drafts": {**facts(drafts, lambda item: item[1][:10]),  # each draft labelled there, folded ones too
                           "rooms": [list(i) for i in sorted(Counter(room for room, _ts in drafts).items(),
                                                             key=lambda i: (-i[1], i[0]))[:3]],  # lists: the frame is JSON
                           "in_rooms": len({room for room, _ts in drafts if room})}} if drafts is not None else {}),
            "conversations": {**facts(debts, lambda item: str(item["earliest"])[:10]),
                              "largest": [[item["group"]["label"], item["chars"]] for item in  # JSON-stable pairs
                                          sorted(debts, key=lambda item: -item["chars"])[:3]]}}


def text(waiting):
    if not waiting:
        return ""
    lines = []
    for name, cls in WAITING_CLASSES.items():
        facts = waiting.get(name)
        if facts is None:  # a view captured before this class existed (a retired class's saved facts are not read)
            continue
        rooms = ", ".join([*(f"room {room}: {count}" for room, count in facts.get("rooms", ())),
                           *(f"{label} ~{chars} chars" for label, chars in facts.get("largest", ()))])
        held = facts.get("in_rooms")  # absent in a view captured before the count existed
        where = f" in {held} room{'' if held == 1 else 's'}" if held else ""
        if without := facts.get("without_room"):
            where += f", {without} without a room"
        # Late reviews: how many say PASS with nothing to read and, while any remain, how many keep no outcome on
        # the mark (the list reads those records). Absent in a view captured before these counts; facts, never a
        # suggestion.
        told = (f", {facts['clean_pass']} PASS with no findings"
                + (f", {facts['unrecorded']} with no outcome kept on the mark (the list reads the record where one exists)"
                   if facts.get("unrecorded") else "")
                if facts.get("count") and "clean_pass" in facts else "")
        # "kept since" names each kept mark's placement stamp, so it appears only when one exists; an empty
        # class keeps the shared word and its date slot reads "none" (never a kept-since of nothing).
        oldest = "oldest kept since" if name == "late_reviews" and facts["count"] else "oldest"
        lines.append(f"{cls['subject']} {facts['count']}{where}, {oldest} {facts['oldest']}{told}"
                     + (f", most in {rooms}" if rooms else "") + f"; {cls['reader']}; act {cls['act']}")
    return "; waiting for me at the start: " + " | ".join(lines) if lines else ""


def owed_listing(groups):
    """``(head, body)`` of the conversations whose words no page holds (``owed``), oldest first: per room, the words an
    act of mine counted (or I said) that await a page, how many more nobody considered, its newest open row's address
    and its reader. Facts only."""
    from ouroboros import memory_view as mv, memory_view_conversations as conversations

    owed = conversations.owed(groups)
    lines = [line for item in owed for line in (conversations.identity_line(item["group"]), *(
        f"  - {room['label']}; open since {mv._minute(room['facts']['earliest'])}; ~{room['facts']['chars']} chars; "
        f"{item['awaiting'][room['room_id']][0]} words read or said here await a page, "
        f"{item['awaiting'][room['room_id']][1]} more nobody considered; newest open row {room['newest'] or 'none'}; "
        f"memory_read(room_id='{room['room_id']}', rows=true)"
        for room in item["rooms"]))]
    return f"Conversations whose words no page holds: {len(owed)}", "\n".join(lines)


def listing(kind, marks, notes, label=None, outcome=mark_outcome, landing=None):
    """Exact ids and dates for the existing memory_read's paged list modes; no source prose. Late reviews are grouped
    by the room of their work, the room with the oldest first (``label`` names a room), each with the review it is
    (``late_review_marks.SURFACE_NAMES``), its work, its date, its outcome in words and its exact reader: what a
    wake once held as one pointer per mark is read here by choice. ``outcome`` reads one mark's outcome; the
    reader passes one that also reads the review record of a mark older than its own outcome facts, so the head
    can say how many of all listed are a PASS with no findings. ``landing`` (the reader's) says what is recorded
    of the change a commit review read; with it the head counts the PASS commit reviews with no commit under
    that review and no merged receipt of their task: approved work that may never have landed, by these two
    records alone."""
    if kind == "late_reviews":
        from ouroboros.memory_view_marks import source_reader

        rows = []
        for m in late_reviews(marks):
            told, became = outcome(m), landing(m) if landing else None
            room, review = str(m.get("room_id") or ""), m.get("review") or {}
            reader = (f"memory_read(node_id='{m['id']}')" if room and not review.get("placement_text") else
                      f"{source_reader(m['target_ref'], review.get('source_read'))}; mark {m['id']}")
            settled = review.get("settled_at")
            rows.append({"id": m["id"], "room": room, "date": str(settled or m.get("ts") or "unknown"),
                         "date_label": "settled" if settled else "kept since",
                         "task": str(review.get("task_id") or "unknown"), "reader": reader,
                         "review": SURFACE_NAMES.get(str((m.get("author") or {}).get("surface") or ""),
                                                     str((m.get("author") or {}).get("surface") or "review")),
                         "outcome": "; ".join(filter(None, (outcome_words(told), landing_words(became)))),
                         "clean": clean_pass(told),
                         "idle": isinstance(became, dict) and not (became.get("commit") or became.get("unread"))
                                 and not (became.get("pr") and (became.get("status") or "merged") == "merged")
                                 and isinstance(told, dict) and told.get("verdict") == "PASS"})
        rows.sort(key=lambda row: (row["date"], row["id"]))
        rooms = {}
        for row in rows:
            rooms.setdefault(row["room"], []).append(row)
        lines = []
        for room, items in sorted(rooms.items(), key=lambda item: (item[1][0]["date"], item[0])):
            heading = (f"room {room}" + (f" ({label(room)})" if label else "")) if room else "Without a room"
            lines.append(f"{heading}: {len(items)}")
            lines += [f"  - {row['date_label']} {row['date']}; {row['review']} of task {row['task']}; {row['outcome']}; "
                      f"{row['reader']}" for row in items]
        without, room_count = len(rooms.get("", ())), len(rooms) - int("" in rooms)
        return (f"{WAITING_CLASSES[kind]['subject']}: {len(rows)} in {room_count} room{'' if room_count == 1 else 's'}"
                + (f" ({len(rows) - without} placed, {without} without a room)" if without else "")
                + f"; {sum(row['clean'] for row in rows)} PASS with no findings"
                + (f"; {sum(row['idle'] for row in rows)} PASS commit reviews with no commit under that review and no "
                   "merged receipt of their task" if landing else ""), "\n".join(lines))
    rows = [{"id": n["id"], "room": room, "date": str(n.get("date") or "unknown")} for room, n in mind_notes(notes)]
    rows.sort(key=lambda row: (row["date"], row["id"]))
    return (f"{WAITING_CLASSES[kind]['subject']}: {len(rows)}",
            "\n".join(f"{row['id']}; room {row['room']}; {row['date']}; memory_read(node_id='{row['id']}')" for row in rows))


# What stands in a view and no item of a telling takes, by its piece or kind of run (``memory_view``).
_GOVERNING, _HOST = "my human's words that govern this work", "the host's headings, facts and counts"
_NO_ITEM = {"marks": "marks I keep in view", "late_reviews": "late reviews", "owner_words": _GOVERNING, "origin": _GOVERNING,
            "project_words": "my human's words in this project that my records hold"}


def memory_places(snapshot, shown=None, reading=None):
    """My memory by place, the heaviest first: what stands ``at_gate``, in my shortest tellings, where Max is decided; with
    ``shown``, a view's level, also ``in_view`` there and ``whole``, all there is to read. The tokens come from the run prices
    a fit keeps, nothing is drawn, and a level's places sum to its two blocks. A weight is what stands: no saving, no advice.

    ``over`` is the one item of a telling that takes a place (``tools/chronicle_telling``), None where no item does. This room's
    open rows lie by day in stored order, parted by the live ones: what governs this work or waits for an answer, and my last
    reply. A conversation with a running work has no item. My human's words, whole at the gate, count apart (``his_at_gate``).
    ``reading``: this work's record of what it was shown whole or read (``memory_reading.record_of``)."""
    from ouroboros import memory_floor as floor, memory_view as mv
    from ouroboros.memory_reading import inside, span_evidence
    from ouroboros.memory_view_conversation_forms import folds
    from ouroboros.memory_view_work import word_reader_rank

    levels = {"at_gate": floor.telling_level(snapshot), **({} if shown is None else {"in_view": shown, "whole": mv.FULL_VIEW})}
    room, at = snapshot.room or {}, {}  # ``at``: the places, by row address, conversation, room of records, record or name
    here, label = str(room.get("room_id")), room.get("label", "this room")

    def place(key, name="", over=None, rows=()):
        if key not in at:
            at[key] = dict(place=name or key, over=over, rows=[], records={}, folded=0, sizes=Counter())
        at[key]["rows"] += rows
        return at[key]

    ends = [{"pos": rank, "address": address, "ts": ts} for task in room.get("lane2", ()) for rank, address, ts in zip(
        task.get("stored_rank") or (task["pos"], task.get("last_pos", task["pos"])),
        task.get("stored_bounds") or (task["first"], task["last"]), (task["ts"], task.get("last_ts")))]
    for (day, live), run in groupby(sorted([*room.get("lane1", ()), *ends], key=word_reader_rank), key=lambda row: (
            str(row.get("ts") or "undated")[:10], bool(row.get("immune") or row.get("protected_reply")))):
        run = list(run)
        first, rows = run[0]["address"], [(here, row) for row in run if "kind" in row]
        held = place("the live exchange here", rows=rows) if live else place(
            first, f"{label} {day}", {"room_id": here, "from": first, "to": run[-1]["address"]}, rows)
        at.update((row["address"], held) for row in run)
    for group in snapshot.conversations:
        last = max(group["rooms"], key=lambda item: item.get("last", -1))
        over = {"room_id": last["room_id"], "to": last.get("newest"), "conversation": True}
        held = place(group["key"], group["label"], over if over["to"] and not group["running"] else None, [
            (item["room_id"], word) for item in group["rooms"] for word in item["words"]])
        for fold in (fold for item in group["rooms"] for fold in folds(item)):  # open rows the capture holds by a sentence
            held["folded"] += fold["count"]
            held["sizes"]["whole"] += fold.get("chars", 0)

    for name, level in levels.items():
        gone, prices = dict(level.addressed), floor.StoryPrices(snapshot, mv.json_chars)

        def weigh(chars, kind="framing", sources=(), form="whole"):
            source = sources[0] if sources else {}
            if kind in ("story_record", "story_quotes", "account", "legacy", "room_record", "note"):
                ident, home = source["id"], str(source.get("room_id") or here)
                named = label if home == here else f"room {home}" if source.get("scope") == "across" else source.get("label")
                held = (place(ident, "my unsealed note", {"room_id": here, "note_ids": [ident]}) if kind == "note" else
                        place(ident, "my account", ident) if source.get("kind") == "account" else
                        place(("records", home), f"my records, {named}", {"tellings_of": {"room_id": home}}))
                held["records"][ident] = source
            else:
                held = form != "count" and at.get(source.get("address") or source.get("first")) or place(_NO_ITEM.get(kind, _HOST))
            held["sizes"][name] += chars

        def story(key, make, *how, quotes=None):
            before = prices.total
            prices.put(key, make, *how, quotes=quotes)
            weigh(prices.total - before, *how)

        def piece(key, make):
            if key[0] == "room":
                return mv.room_block_chars(snapshot, gone, weigh)
            held = at[key[2]] if key[1:2] == ("group",) else place(_NO_ITEM.get(key[0], _HOST))
            held["sizes"][name] += snapshot.piece(key, make)
        mv._story_runs(snapshot, dict(mv._story_key(level)), story)
        mv._room_parts(snapshot, gone, piece)

    @cache
    def seen(where):  # the spans of a room's positions this work was shown whole or read
        return [spans for key in ("read", "spans", "drawn") for spans in span_evidence(reading["rooms"].get(where) or {}, key) if spans]

    def fact(held):
        rows, records, sizes = held["rows"], held["records"], held["sizes"]
        his = [row["line"] for _room, row in rows if row.get("owner_side") and not row.get("again")] + [
            mv.quote_line(quote) for entry in records.values() for quote in entry.get("quotes") or () if quote.get("speaker") == "human"]
        words = sum(2 + mv.json_chars(line) for line in his)
        sizes["at_gate"] = max(0, sizes["at_gate"] - words)
        fields = {name: floor.tokens_of(sizes[name]) for name in levels} | {"his_at_gate": floor.tokens_of(words)}
        if reading is not None and records:
            fields |= {"records": len(records), "his_quotes": len(his), "read_records": len(records.keys() & set(reading["nodes"]))}
        elif reading is not None and (rows or held["folded"]):
            fields |= {"rows": len(rows) + held["folded"], "his_rows": len(his),
                       "read_rows": sum(any(inside(spans, row["pos"]) for spans in seen(where)) for where, row in rows)}
        return {"kind": "memory_place", "place": held["place"], **fields, "over": held["over"]}
    standing = {id(held): held for held in at.values() if held["sizes"]["at_gate"]}  # nothing at the gate: nothing to take
    return sorted(map(fact, standing.values()), key=lambda row: (-row["at_gate"], row["place"]))


def heaviest_line(snapshot, *, items):
    """The floor note's line of ``memory_places``: the three heaviest that one item takes, the same at every level of a walk, so
    made once a capture. Without ``items`` (Nano) it names them and the list that holds the items."""
    made = snapshot.__dict__.setdefault("_heaviest_lines", {})
    if items not in made:
        named = [f"{row['place']} {row['at_gate']:,}" + (f" (+{row['his_at_gate']:,})" if row["his_at_gate"] else "")
                 + (f" {json.dumps(row['over'], ensure_ascii=False)}" if items else "")
                 for row in memory_places(snapshot) if row["over"]][:3]
        what = "tokens, + my human's words" + (", and the one item of a telling's over that takes it" if items else "")
        made[items] = f"Heaviest where Max is decided ({what}): {'; '.join(named) or 'none'}; every place: compact_context(inspect=true)."
    return made[items]
