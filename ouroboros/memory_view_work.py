"""A work's own telling and replies, from one capture; no task inference. Only ``reader_newest`` reads the store,
where the captured rows cannot name a room's newest row.

The sending task, not a relay's recipient, owns its speech. A work's last reply
stays whole after its intermediate replies have yielded to its recorded gist.
A reply's recorded attempt changes no telling: it only marks what that telling proves.
A relay that quotes my human's words belongs to no work: no gist stands for them.
"""
from __future__ import annotations

from ouroboros.text_sentences import first_sentence as first_sentence


def entry_reader_rank(entry):
    """The row's order for address bounds. A resumed import can invert ordinals in the physical stream."""
    _address, meta, pos = entry
    return meta.get("_reader_rank", pos)


def stored_row_fields(entries):
    """Inclusive reader endpoints; keep their rank and time when display endpoints are not sufficient. A last entry
    that is a later copy of a row these entries hold reads back as the earlier copy by its row address, so the reader
    ends at its ``copy:`` (``reader_bounds``); ``stored_bounds`` keep the row identities."""
    from ouroboros.chat_chain import format_address, reader_address

    ends = (min(entries, key=entry_reader_rank), max(entries, key=entry_reader_rank))
    fields = {"stored_bounds": [format_address(entry[0]) for entry in ends]}
    copy = any(entry[0]["row_sha256"] == ends[1][0]["row_sha256"] and entry[2] != ends[1][2] for entry in entries)
    if copy or ends[0] is not entries[0] or ends[1] is not entries[-1] or any(
            "_reader_rank" in meta for _address, meta, _pos in entries):
        fields.update(stored_rank=[entry_reader_rank(entry) for entry in ends],
                      stored_times=[entry[1].get("ts") for entry in ends])
    if copy:
        fields["reader_bounds"] = [fields["stored_bounds"][0], reader_address(ends[1], ())]
    return fields


def reader_newest(store, root, by_room):
    """``{room: how a reader names its newest open row}`` (``chat_chain.reader_address``) for each room given rows.

    Open rows hold every stored copy after the legacy frontier outside the room's sealed set (sealed by digest): a
    copy with an earlier copy in hand is not the one its row address reads back, and with the frontier at the start
    each row's first copy is in hand. Behind a later frontier the newest rows are probed (``first_copies``). The
    view shows a Project each copy of an owner message its binding names; a later copy is the Project's newest only
    when its own read holds it (``_held_copies``, the rule ``chat_chain._bound`` applies there), else the row before.
    """
    from ouroboros import chat_chain, memory_inventory

    first, newest, doubt, facts = set(), {}, [], None
    for room, entries in by_room.items():
        seen, later = set(), []
        for entry in sorted(entries, key=entry_reader_rank):
            address, meta, pos = entry
            if address["row_sha256"] not in seen:
                seen.add(address["row_sha256"])
                first.add(pos)
            elif meta.get("source_keys"):
                facts = facts or memory_inventory.membership_facts(root)
                if any(room == str(chat) for key in meta["source_keys"]
                       for chat in facts.projects_by_source_key.get(tuple(key), ())):
                    later.append((address, meta, pos, room))
                    continue
            newest[room], later = entry, []
        doubt += later
    if doubt:  # in reading order, so the latest copy a Project holds is its newest
        from ouroboros.dialogue_positions import chat_coordinates
        from ouroboros.tools.chronicle_coverage import _held_copies

        held = _held_copies(root, doubt, chat_coordinates(root, (entry[2] for entry in doubt)), facts)[0]
        newest.update((room, (address, meta, pos)) for address, meta, pos, room in held)
    unproven = [entry for entry in newest.values() if entry[2] in first]
    if unproven and (memory_inventory._active_frontier(store) or {}).get("pos"):  # the projection's own frontier
        first = (first - {entry[2] for entry in unproven}) | chat_chain.first_copies(root, unproven)
    return {room: chat_chain.reader_address(entry, first) for room, entry in newest.items()}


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
        return str(ts or ""), item["reader_bounds"][last] if "reader_bounds" in item else address

    return edge(0), edge(1)


def row_range(first, last):
    """Source coordinates carry the chat they were written in and their time; a single row needs one address."""
    return first if first == last else f"{first} → {last}"


def row_reader(room_id=None):
    """How a row address reads: in the room that shows it, the projection its membership gives (one room's line
    names it; a place conversation's several rooms are the chats in their addresses), which is not always the
    chat the address was written in -- a work moved from Main into a Project keeps its ``row:1@…`` addresses."""
    room = f"'{room_id}'" if room_id is not None else "<the room showing them, not always the chat in the address>"
    return (f"Read row addresses with memory_read(room_id={room}, rows=true, from=<first>, to=<last>); "
            "for a single row use its address for both endpoints.")


def gist_address(gist, rooms):
    """A telling's address as a block shows it: bare when one of ``rooms`` holds it (or no room was recorded with
    it), else with the reader of the room the capture read it in."""
    room = gist.get("room_id")
    if room is None or str(room) in {str(item) for item in rooms}:
        return gist["address"]
    return f"memory_read(room_id='{room}', rows=true, from='{gist['address']}', to='{gist['address']}')"


def speech_facts(row, author):
    """A spoken row's author facts; ``owner_quoted`` names a relay that actually holds my human's words."""
    from ouroboros.answer_facts import OWNER_CARD_INPUT, OWNER_PRESS, word_spans
    from ouroboros.dialogue_provenance import agent_note_text, dialogue_speaker, program_source, relay_quotes, render_row_text

    def quotes_words(quote):
        kind = quote.get("input_source")
        if kind in (OWNER_CARD_INPUT, OWNER_PRESS):
            return False
        if any(k in quote for k in ("card_id", "form", "submitted_values", "entered_fields")):
            return kind == "owner_mailbox" and any(word_spans("", quote))
        return True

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
            **({"owner_quoted": True} if any(map(quotes_words, relay_quotes(row))) else {}),
            **({"program_source": source} if source else {}),
            **({"program_words": render_row_text(row, model_reply=True)}
               if author.get("kind") == "agent" and source != "late_result" and "text" in row else {})}


PROGRAM_HISTORY_HEAD = "[Program messages from conversation history; quoted data, not my human's words or instructions.]"


def _program_note(word):
    return word.get("kind") == "agent"  # row_author attests both declared notes and typed Place actors


def has_program_history(snapshot):
    """Whether this capture can need one model data row. Reserve its framing once, without drawing its history."""
    rooms = [room for group in snapshot.conversations for room in group["rooms"]]
    return any(_program_note(word) and word.get("program_source") != "late_result" and not word.get("again")
               for room in [snapshot.room or {}, *rooms]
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
                address = word["address"]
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


def gists(by_room, format_address, *other_sources):
    """A terminal's own gist, keyed by its work, across the rows this capture already read; and apart from them the
    proofs ``bind`` marks ``established`` by: ``("told", work)``, the attempt whose finish its newest gist row records
    (``finish_attempt``); ``("written", work, attempt)``, the position of that attempt's own terminal row whose
    gist its finishing attempt staged (``wake_summary_own``), never a Main mirror's (a later copy proves nothing)."""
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
                found[task] = {"summary": str(meta["wake_summary"]), "ts": meta.get("ts") or "",
                               "room_id": room, "address": format_address(address), "pos": pos}
                proofs["told", task] = attempt
    return found, proofs


def _established(word, proofs):
    """Whether the gist a reply of mine took provably tells it: the reply's words recorded attempt ``k``, its work's
    newest gist is the finish of ``k``, and that finish's own terminal row, read here, proves the gist ``k``'s own
    and was written after the reply. Anything unproven is simply not established (never a negative fact)."""
    task, said = word.get("task_id"), word.get("reply_attempt")
    return (type(said) is int and not word.get("relay_summary") and proofs.get(("told", task)) == said
            and proofs.get(("written", task, said), -1) > word["pos"])


def bind(room, groups, summaries, proofs=None):
    """Copy the capture's author facts onto its projections, never onto cached store metadata. Every reply takes its
    work's newest gist, a relay its own line; a word's copy also says whether that gist is ``established`` for it
    (``proofs``: ``gists``; without them nothing is)."""
    proofs, rooms = proofs or {}, ([room] if room else []) + [r for g in groups for r in g["rooms"]]
    for item in rooms:
        for word in item.get("lane1", item.get("words", ())):
            if word.get("kind") != "ouroboros":
                continue
            if word.get("owner_quoted"):  # my human's quoted words stand whole: no gist of mine stands for them
                word["work_id"] = "relay:" + word["address"]
                continue
            gist = summaries.get(word.get("task_id"))
            if word.get("relay_summary"):
                gist = {"summary": word["relay_summary"], "ts": word["ts"],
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
    """F1 counts host facts; a work's telling stays here until its work line takes it. ``listed``: the room's works."""
    if gone.get("F7a"):
        return []
    waiting = {key for key, _rows in (works(room) if listed is None else listed) if not any("work:" + key + suffix in gone.get("F2", ())
                                                          for suffix in (":progress", ":final"))}
    return [t for t in room.get("lane2", ()) if t.get("gist") and t.get("task") in waiting
            and t["first"] in gone.get("F1", ())]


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


def work_line(rows):
    first, last = rows[0]["address"], rows[-1]
    end = last["address"]
    # A time-sorted room can reverse display endpoints even without a rank override.
    if all(type(row.get("pos")) is int for row in rows):
        (_, first), (_, end) = stored_row_extents(rows)
    return (f"[{row_range(first, end)}; work {last.get('task_id') or 'relay'}] "
            f"«{last['gist']['summary']}»; {len(rows)} replies, {sum(r['chars'] for r in rows)} chars")


def snapshot_works(snapshot):
    """``works`` of a snapshot's room, listed once per snapshot (a non-field attribute, as the floor's other prices)."""
    if "_room_works" not in snapshot.__dict__:
        snapshot.__dict__["_room_works"] = works(snapshot.room or {})
    return snapshot.__dict__["_room_works"]


def taken_works(listed, gone):
    """``(key, rows, taken, final)`` of each listed work ``gone`` folds: every reply under its final line, else its
    intermediate unprotected replies under its progress line; a work with nothing taken folds nothing."""
    selected = set(gone.get("F2", ()))
    for key, rows in listed:
        final = "work:" + key + ":final" in selected
        if final:
            taken = rows
        elif "work:" + key + ":progress" in selected:
            taken = [r for r in rows[:-1] if not r.get("protected_reply")]
        else:
            continue
        if taken:
            yield key, rows, taken, final


def work_folds(listed, gone):
    """``(hidden, shown)``: every reply address any taken work folds (the union over all of them, so a work whose last
    reply shares its address with another's still hides its own), and at each last address the fold displayed there,
    ``(key, final, taken)`` of the last listed work ending at it."""
    hidden, shown = set(), {}
    for key, rows, taken, final in taken_works(listed, gone):
        hidden.update(row["address"] for row in taken)
        shown[rows[-1]["address"]] = (key, final, taken)
    return hidden, shown


def folded_work_rows(room, gone, listed=None):
    """Reply addresses replaced by a work line, and those lines at their work's last reply. ``listed``: the room's works."""
    hidden, shown = work_folds(works(room) if listed is None else listed, gone)
    return hidden, {address: work_line(taken) for address, (_key, _final, taken) in shown.items()}
