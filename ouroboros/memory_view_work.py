"""A work's own telling and replies, from one capture; no store reads or task inference.

The sending task, not a relay's recipient, owns its speech. A work's last reply
stays whole after its intermediate replies have yielded to its recorded gist.
A reply's recorded attempt changes no telling: it only marks what that telling proves.
A relay that alone holds words of my human's in its room belongs to no work: no gist stands for them.
"""
from __future__ import annotations

from ouroboros.memory_view_rows import bound_numbers, printed, row_facts, row_mark, row_time, run_mark
from ouroboros.recorded_text import display_text, has_surrogate
from ouroboros.text_sentences import first_sentence as first_sentence


def entry_reader_rank(entry):
    """The row's order for address bounds. A resumed import can invert ordinals in the physical stream."""
    _address, meta, pos = entry
    return meta.get("_reader_rank", pos)


def stored_row_fields(entries):
    """Inclusive reader endpoints; keep their rank and time when display endpoints are not sufficient."""
    from ouroboros.chat_chain import format_address

    ends = (min(entries, key=entry_reader_rank), max(entries, key=entry_reader_rank))
    fields = {"stored_bounds": [format_address(entry[0]) for entry in ends], **bound_numbers(*(e[0] for e in ends))}
    if ends[0] is not entries[0] or ends[1] is not entries[-1] or any(
            "_reader_rank" in meta for _address, meta, _pos in entries):
        fields.update(stored_rank=[entry_reader_rank(entry) for entry in ends],
                      stored_times=[entry[1].get("ts") for entry in ends])
    return fields


def word_reader_rank(word):
    """Order a projected word for a reader; older captures have only its ordinal."""
    return word.get("reader_rank", word["pos"])


def stored_row_extents(items):
    """Time and address of the lowest and highest stored row in projected words or task facts.

    Exceptional reader ranks are in the same room-local order as the unchanged ordinals around them.
    """

    def rank(item, last):
        if "stored_rank" in item:
            return item["stored_rank"][last]
        if "reader_rank" in item:
            return word_reader_rank(item)
        bounds = item.get("stored_bounds")
        # Older snapshots may keep addresses without ranks. Match only endpoints known to this capture.
        if bounds and item.get("task"):
            if bounds[last] == item.get("first"):
                return item["pos"]
            if bounds[last] == item.get("last") and "last_pos" in item:
                return item["last_pos"]
        key, choose = ("last_pos", max) if last else ("first_pos", min)
        return item[key] if key in item else choose(item.get("positions") or (item["pos"],))

    def edge(last):
        item = (max if last else min)(items, key=lambda item: rank(item, last))
        bound = item.get("stored_bounds")
        address = bound[last] if bound else item.get("last" if last else "first") or item["address"]
        times = item.get("stored_times")
        at_last = address == item.get("last") if bound else last
        ts = times[last] if times else item.get("last_ts" if at_last else "first_ts") or item.get("ts")
        return str(ts or ""), address

    return edge(0), edge(1)


def told_by_count(room, gone):
    """The words a Project's root lists though they left the open conversation, where a level shows them by count
    (``memory_forms.last_forms``): not those that govern this work, nor a gap's line."""
    return [row for row in room.get("project_words") or () if row.get("address") and not row.get("immune")] if "told" in gone.get("F7", ()) else []


def row_reader(room_id=None):
    """How a row address reads: in the room that shows it, the projection its membership gives (one room's line
    names it; a place conversation's several rooms are the chats in their addresses), which is not always the
    chat the address was written in -- a work moved from Main into a Project keeps its ``row:1@…`` addresses."""
    room = f"'{room_id}'" if room_id is not None else "<the room showing them, not always the chat named with them>"
    return (f"Read row addresses with memory_read(room_id={room}, rows=true, from=<first>, to=<last>); "
            "for a single row use its address for both endpoints.")


def gist_address(gist, rooms):
    """A telling's address as a block shows it: bare when one of ``rooms`` holds it (or no room was recorded with
    it), else with the reader of the room the capture read it in."""
    room = gist.get("room_id")
    if room is None or str(room) in {str(item) for item in rooms}:
        return row_mark(gist, chat=len(rooms) > 1)
    shown, = printed([gist], gist["address"])
    when = "" if shown == gist["address"] else f"{row_time(gist.get('ts'))}; "
    return f"{when}memory_read(room_id='{room}', rows=true, from='{shown}', to='{shown}')"


def speech_facts(row, author):
    """A spoken row's author facts; ``owner_quoted`` lists the rows whose words of my human's a relay holds, "" for a quote
    that names none: ``bind`` drops it where all of them stand in that room themselves."""
    from ouroboros.answer_facts import OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS, word_spans
    from ouroboros.dialogue_provenance import agent_note_text, dialogue_speaker, program_source, relay_quotes, render_row_text

    def quotes_words(quote):
        kind = quote.get("input_source")
        if kind in (OWNER_CARD_INPUT, OWNER_FORWARD, OWNER_PRESS):
            return False
        if any(k in quote for k in ("card_id", "form", "submitted_values", "entered_fields")):
            return kind == "owner_mailbox" and any(word_spans("", quote))
        return True

    quoted = [str(source.get("address") or "") if isinstance(source := quote.get("source"), dict) else ""
              for quote in relay_quotes(row) if quotes_words(quote)]
    transport = row.get("transport") or {}
    relay = row.get("relay") or {}
    task = ((relay.get("sender") or {}).get("task_id") if row.get("type") == "relay_entry" else
            row.get("task_id") or ((row.get("transport") or {}).get("origin") or {}).get("task_id"))
    if author.get("via") == "own_account":
        # An inbound account event carries the arrival's turn id, not a sender
        # (presence_runner.capture_presence_event). Confirmed deliveries are outward.
        task = ""
    source = program_source(row)
    words = agent_note_text(row) if source == "agent_note" and "text" in row else str(row.get("text") or "")
    # The attempt of that task that wrote these words, as the row read by address recorded it (row metadata never
    # carries it: without the words, no author); a relay's row is its receiver's and has none.
    said = row.get("reply_attempt") if task and row.get("type") != "relay_entry" and "text" in row else None
    return {"task_id": str(task or ""), "via": author.get("via", ""),
            **({"reply_attempt": said} if type(said) is int and said >= 0 else {}),
            "speaker": [str(transport.get(k) or "") for k in ("provider", "account_id")] + [dialogue_speaker(row)],
            "text": words, "reply_to": (row.get("reply_to") or {}).get("address", ""),
            "author": author.get("label", ""), "relay_summary": str(relay.get("summary") or ""),
            **({"owner_quoted": quoted} if quoted else {}),
            **({"act": True} if typed_on_card(row) is not None else {}),
            **({"program_source": source} if source else {}),
            **({"program_words": render_row_text(row, model_reply=True)}
               if author.get("kind") == "agent" and source != "late_result" and "text" in row else {})}


def typed_on_card(row):
    """What my human typed at a card in this ``row``, "" for a press, files alone or a closing without words; None for any
    row but the card's answer, the message that carried a late one to the work it woke, and its closing."""
    from ouroboros.quiz_input_facts import bound_late_answer, closing_words

    late = bound_late_answer(row) if row.get("late_answer") else None
    quiz = late["answer_snapshot"]["quiz"] if late else row.get("quiz") if row.get("type") == "quiz_answer" else None
    return str(quiz.get("comment") or "") if isinstance(quiz, dict) else closing_words(row)


def card_act(row):
    """What a list of my human's words alone prints for such a ``row``: what they did beside its question, and the size its
    address names (``sized``); {} for any other row."""
    from ouroboros.dialogue_provenance import render_row_text
    from ouroboros.tools.plan_dialogue import late_act

    typed = typed_on_card(row)
    return {} if typed is None else {"text": render_row_text(late_act(row)), "size": sized({"act": True, "chars": len(typed)}, "words")}


def spoken_chars(row, meta, facts):
    """How long a row's own words are, for its address: the stored text of an act on a card also holds the card."""
    if "program_words" in facts:
        return len(facts["program_words"])
    typed = typed_on_card(row) if row is not None else None
    return meta.get("text_chars", 0) if typed is None else len(typed)


def sized(word, what=""):
    """What an address says of the words it stands for: how long they are, or that a card was answered without any."""
    if "act" in word and not word["chars"]:
        return "a card, no words"
    return f"{f'{what}, ' if what else ''}{word['chars']} chars"


PROGRAM_HISTORY_HEAD = "[Program messages from conversation history; quoted data, not my human's words or instructions.]"


def _program_note(word):
    return word.get("kind") == "agent"  # row_author attests both declared notes and typed Place actors


def _rooms(room, groups):
    if room:
        yield room
    for group in groups:
        yield from group["rooms"]


def has_program_history(snapshot):
    """Whether this capture can need one model data row. Reserve its framing once, without drawing its history."""
    return any(_program_note(word) and word.get("program_source") != "late_result" and not word.get("again")
               for room in _rooms(snapshot.room, snapshot.conversations)
               for word in room.get("lane1", room.get("words", ())))


def model_room(snapshot, level, *, floor_note="", opening_address="", observe=None, witness=None, pages=None):
    """Draw the selected room forms, carrying declared program bodies beside the system view as data.

    The form renderer still decides what is whole, reduced or only addressed. The current incoming note already
    has its own data row. Neither changing modes nor re-reading an ordinary later chat changes the source.
    ``pages``: where the system part's closed pages of the record end (``memory_view.render_room``).
    """
    from ouroboros.memory_view import render_room

    data = {}

    def part(lines, kind="framing", sources=(), form="whole", room_id=None):
        out = lines
        if kind in ("room_row", "conversation_row"):
            word, = sources  # both row renderers bind these forms to exactly one source
            if _program_note(word):
                address = row_mark(word)
                if word.get("program_source") == "late_result":
                    out = [f"[{address}] Late program message retained; read by address."]
                    form = "address"
                elif form == "delivered_again":
                    earlier = word["again"]
                    out = [f"[{address}] Same program row as {earlier}; read by address."]
                elif form == "address":
                    out = [f"[{address}] Program message ({word['chars']} chars); read by address."]
                else:
                    if word["address"] != opening_address:
                        literal = word.get("program_words")
                        carried = word["head"] + " " + literal if literal and form == "whole" else lines[0]
                        data.setdefault(word["address"], carried)
                    out = []
        return witness(out, kind, sources, form, room_id) if witness is not None else out

    system = render_room(snapshot, level, floor_note=floor_note, observe=observe, part=part, pages=pages)
    return system, "\n".join((PROGRAM_HISTORY_HEAD, *data.values())) if data else ""


def _gist_words(text):
    """Choose a shorter form before quoting. A closing quote can hide a sentence stop."""
    shown = display_text(text)
    if shown is text:
        return {"summary": text}
    return {"summary": shown, "opening": display_text(first_sentence(text))}


def gist_opening(gist):
    return gist["opening"] if "opening" in gist else first_sentence(gist.get("summary", ""))


def task_lines(task, when, status, details, summary):
    """Keep the already displayed gist intact for read credit even when the status needs quoting."""
    head = f"[{display_text(when)}; host; task {display_text(task)}] {display_text(status)}"
    tail = "; " + "; ".join(map(display_text, details))
    return {"line": head + summary + tail, "line_without_gist": head + tail}


def gists(by_room, format_address, *other_sources):
    """A terminal's own gist, keyed by its work, across the rows this capture already read; and apart from them the
    proofs ``bind`` marks ``established`` by: ``("told", work)``, the attempt whose finish its newest gist row records
    (``finish_attempt``); ``("written", work, attempt)``, the position of that attempt's own terminal row whose
    gist its finishing attempt staged (``wake_summary_own``), never a Main mirror's (a later copy proves nothing).
    A finish row says the same of its work whether it is open or a record holds it (``memory_sealing.held_finishes``)."""
    from ouroboros.memory_view import TERMINAL_SUMMARY_KINDS

    found, proofs = {}, {}
    for room, entries in (pair for source in (by_room, *other_sources) for pair in source.items()):
        for address, meta, pos in entries:
            task, attempt = str(meta.get("task_id") or ""), meta.get("finish_attempt")
            if not (task and meta.get("wake_summary")):
                continue
            if (meta.get("wake_summary_own") is True and type(attempt) is int and meta.get("type") == "task_summary"
                    and meta.get("summary_kind") in TERMINAL_SUMMARY_KINDS):
                proofs["written", task, attempt] = min(pos, proofs.get(("written", task, attempt), pos))
            if pos >= found.get(task, {}).get("pos", -1):
                found[task] = {**_gist_words(str(meta["wake_summary"])), "ts": meta.get("ts") or "",
                               "room_id": room, "address": format_address(address), "pos": pos, **row_facts(address, room),
                               **({"finish_attempt": attempt} if type(attempt) is int else {})}
                proofs["told", task] = attempt
    return found, proofs


def _established(word, proofs):
    """Whether the gist a reply of mine took provably tells it: the reply's words recorded attempt ``k``, its work's
    newest gist is the finish of ``k``, and that finish's own terminal row, read here, proves the gist ``k``'s own
    and was written after the reply. Anything unproven is simply not established (never a negative fact)."""
    task, said = word.get("task_id"), word.get("reply_attempt")
    return (type(said) is int and not word.get("relay_summary") and proofs.get(("told", task)) == said
            and proofs.get(("written", task, said), -1) > word["pos"])


def _record(entry):
    """Copy only changed prose. A story entry may belong to the shared story cache."""
    changed = {}
    for key in ("label", "text"):
        text = entry.get(key)
        if text and has_surrogate(text):
            changed[key] = display_text(text)
            if key == "text":
                changed["original_chars"] = len(text)
                if "own_chars" in entry:
                    changed["own_chars"] = len(display_text(text[:entry["own_chars"]]))
    return {**entry, **changed} if changed else entry


def present_view(view):
    """Escape the printed records and origins. Quotes stay exact until ``quote_line`` draws them."""
    from dataclasses import replace

    for room in _rooms(view.room, view.conversations):
        for key in ("notes", "legacy", "under_parts"):
            if room.get(key):
                room[key] = list(map(_record, room[key]))
        for origin in room.get("origins", ()):
            origin["text"] = display_text(origin["text"])
            if origin.get("host_lines"):
                origin["host_lines"] = list(map(display_text, origin["host_lines"]))
    return replace(view, story=tuple(map(_record, view.story)))


def bind(room, groups, summaries, proofs=None):
    """Project each row and copy its author facts in the same pass, leaving cached store metadata alone. Every reply takes its
    work's newest gist, a relay its own line; a word's copy also says whether that gist is ``established`` for it
    (``proofs``: ``gists``; without them nothing is). A relay whose quoted rows of my human's all stand in the same room
    copies them and is a reply like any other."""
    proofs = proofs or {}
    for item in _rooms(room, groups):
        for fold in item.get("folds", ()):
            fold["sentence"] = display_text(fold["sentence"])
        event = item.get("events") or {}
        for key in ("first", "last", "unknown_first"):
            if sample := event.get(key):
                sample["author"], sample["opening"] = display_text(sample["author"]), display_text(sample["opening"])
        words = item.get("lane1", item.get("words", ()))
        here = {word.get("address") for word in words  # their rows that stand here in words: no pointer to another room, no lost row
                if word.get("owner_side") and not word.get("again") and word.get("text_sha256", "saved before") != ""}
        for word in words:
            for key in ("text", "author", "program_words"):
                if word.get(key) and has_surrogate(word[key]):
                    word[key] = display_text(word[key])
            if word.get("kind") != "ouroboros":
                continue
            if (quoted := word.get("owner_quoted")) and (quoted is True or not here.issuperset(quoted)):
                word["work_id"] = "relay:" + word["address"]  # their only copy here stands whole: no gist of mine stands for it
                continue
            word.pop("owner_quoted", None)
            gist = summaries.get(word.get("task_id"))
            if word.get("relay_summary"):
                gist = {**_gist_words(word["relay_summary"]), "ts": word["ts"],
                        "room_id": item["room_id"], "address": word["address"]}
                word["work_id"] = "relay:" + word["address"]
            else:
                word["work_id"] = word.get("task_id", "")
            if gist:
                word["gist"] = {**gist, "established": True} if _established(word, proofs) else dict(gist)
        for task in item.get("lane2", item.get("tasks", ())):
            if gist := summaries.get(task.get("task")):
                task["gist"] = dict(gist)


def task_line(task, *, folded=False):
    """Keep the host's status and readers when this work's telling stands elsewhere."""
    return task.get("line_without_gist", task["line"]) if folded else task["line"]


def task_gist_line(task, room_id):
    gist = task["gist"]
    return f"[{gist_address(gist, (room_id,))}; task {task['task']}] — summary: «{gist['summary']}»"


def task_gists_before_work_lines(room, gone, listed=None):
    """F1 counts host facts; a work's telling stays here until its work line takes it, but beside a range that holds rows
    (its callers' to say). ``listed``: the room's works."""
    folded, facts = set(gone.get("F2", ())), set(gone.get("F1", ()))  # a level's ids are tuples: never searched work by work
    waiting = {key for key, _rows in (works(room) if listed is None else listed) if folded.isdisjoint(
        bare + "work:" + key + suffix for bare in ("", "bare:") for suffix in (":progress", ":final"))}
    return [t for t in room.get("lane2", ()) if t.get("gist") and t.get("task") in waiting and t["first"] in facts]


def conversation_task_lines(group, *, with_sources=False):
    """Each work's task telling once within this conversation, beside all its host facts."""
    from ouroboros.memory_view_conversation_forms import folds

    told = {fold.get("task") for room in group["rooms"] for fold in folds(room)}
    lines = {}
    for room in group["rooms"]:
        lines[room["room_id"]] = []
        for task in room["tasks"]:
            folded = task.get("task") in told
            line = task_line(task, folded=folded)
            lines[room["room_id"]].append((line, task, "without_gist" if folded else "whole") if with_sources else line)
            if task.get("gist"):
                told.add(task.get("task"))
    return lines


def works(room):
    """Completed works with a gist, in last-reply order; no gist means no ordinary reply fold."""
    found = {}
    for row in room.get("lane1", ()):
        if row.get("gist") and row.get("kind") == "ouroboros":
            key = row.get("work_id") or row.get("task_id")
            if key:
                found.setdefault(key, []).append(row)
    return sorted(found.items(), key=lambda pair: pair[1][-1]["pos"])


def work_line(rows, bare=False):
    """A finished work by its gist, or (``bare``) by its address alone: what a range of the room's rows takes in."""
    last, ends = rows[-1], [(row.get("ts"), row["address"]) for row in (rows[0], rows[-1])]
    # A time-sorted room can reverse display endpoints even without a rank override.
    if all(type(row.get("pos")) is int for row in rows):
        ends = stored_row_extents(rows)
    head = f"[{run_mark(rows, *ends)}; work {last.get('task_id') or 'relay'}]"
    size = f"{len(rows)} replies, {sum(r['chars'] for r in rows)} chars"
    return f"{head} ({size} — read by address)" if bare else f"{head} «{last['gist']['summary']}»; {size}"


def snapshot_works(snapshot):
    """``works`` of a snapshot's room, listed once per snapshot (a non-field attribute, as the floor's other prices)."""
    if "_room_works" not in snapshot.__dict__:
        snapshot.__dict__["_room_works"] = works(snapshot.room or {})
    return snapshot.__dict__["_room_works"]


def taken_works(listed, gone):
    """``(key, rows, taken, form)`` of each listed work ``gone`` folds: every reply under its final line (``final``), else its
    intermediate unprotected replies under its progress line (``progress``), or either under that line's address
    (``address``); a work with nothing taken folds nothing."""
    selected = set(gone.get("F2", ()))
    for key, rows in listed:
        for form in ("final", "progress"):
            name = "work:" + key + ":" + form
            if (bare := "bare:" + name in selected) or name in selected:
                if taken := rows if form == "final" else [r for r in rows[:-1] if not r.get("protected_reply")]:
                    yield key, rows, taken, "address" if bare else form
                break


def work_folds(listed, gone):
    """``(hidden, shown)``: every reply address any taken work folds (the union over all of them, so a work whose last
    reply shares its address with another's still hides its own), and at each last address the fold displayed there,
    ``(key, form, taken)`` of the last listed work ending at it."""
    hidden, shown = set(), {}
    for key, rows, taken, form in taken_works(listed, gone):
        hidden.update(row["address"] for row in taken)
        shown[rows[-1]["address"]] = (key, form, taken)
    return hidden, shown


def works_by_address(listed, gone):
    """The replies of the finished works that stand by their address alone: a range of the room's rows takes them in, and
    never a work that still stands by its gist."""
    return {row["address"] for _key, _rows, taken, form in taken_works(listed, gone) if form == "address" for row in taken}


def folded_work_rows(room, gone):
    """Reply addresses replaced by a work line."""
    return work_folds(works(room), gone)[0]
