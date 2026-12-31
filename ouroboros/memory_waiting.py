"""Waiting classes and their closure acts; neutral measures of one captured memory view."""
from collections import Counter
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
               "reader": "memory_read(room_id='drafts', start=0)",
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
    groups: what of them no page holds, no extra read; None: not read) and the acting helper drafts no decision has met
    (``ChronicleStore.waiting_drafts``; None: not read). An open project awaits nothing by being open."""
    from ouroboros.memory_view_conversations import owed

    reviews, unsealed, debts = late_reviews(marks), mind_notes(notes), owed(conversations or ())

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
            **({"drafts": {**facts(drafts, lambda item: item[1][:10]), "without_room": sum(not room for room, _ts, _id in drafts),
                           "rooms": [list(i) for i in sorted(Counter(room for room, _ts, _id in drafts if room).items(),
                                                             key=lambda i: (-i[1], i[0]))[:3]],  # lists: the frame is JSON
                           "in_rooms": len({room for room, _ts, _id in drafts if room})}} if drafts is not None else {}),
            **({} if conversations is None else {"conversations": {
                **facts(debts, lambda item: str(item["earliest"])[:10]),
                "chars": sum(item["chars"] for item in debts),
                "largest": [[item["group"]["label"], item["chars"]] for item in  # JSON-stable pairs
                            sorted(debts, key=lambda item: -item["chars"])[:3]]}})}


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
        if total := facts.get("chars"):  # every open row of theirs, as the three largest are measured
            where += f", ~{total} chars in all"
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


def untold_listing(groups):
    """``(head, body)`` of every room that holds messages of my human's I have not told, the oldest first, those a view shows
    whole among them: how many, from when to when, and the reader of what is untold there from the first to the last."""
    from ouroboros import memory_view as mv
    from ouroboros.memory_view_conversation_forms import _kind
    from ouroboros.memory_view_rows import printed
    from ouroboros.memory_view_work import stored_row_extents

    held = []
    for room in (room for group in groups for room in group["rooms"]):
        words = {}
        for word in room["words"]:
            if _kind(word) == "owner":
                words.setdefault(word["id"], word)  # a row stored twice is one message, read where it stands first
        held += [([*words.values()], room)] if words else []
    held.sort(key=lambda pair: pair[0][0]["pos"])
    lines = ["{}; {} messages, {} → {}; memory_read(room_id='{}', rows=true, untold=true, from='{}', to='{}')".format(
        room["label"], len(words), mv._minute(words[0]["ts"]), mv._minute(words[-1]["ts"]), room["room_id"],
        *printed(words, *(address for _ts, address in stored_row_extents(words)))) for words, room in held]
    return f"My human's messages I have not told: {sum(len(words) for words, _room in held)} in {len(held)} rooms", "\n".join(lines)


def listing(kind, marks, notes, label=None, outcome=mark_outcome, landing=None, drafts=()):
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
    rows = [{"id": ident, "room": room or "none", "date": ts[:10] or "unknown"}
            for room, ts, ident in sorted(drafts, key=lambda draft: draft[1:])] if kind == "drafts" else sorted(
        ({"id": n["id"], "room": room, "date": str(n.get("date") or "unknown")} for room, n in mind_notes(notes)),
        key=lambda row: (row["date"], row["id"]))
    return (f"{WAITING_CLASSES[kind]['subject']}: {len(rows)}",
            "\n".join(f"{row['id']}; room {row['room']}; {row['date']}; memory_read(node_id='{row['id']}')" for row in rows))
