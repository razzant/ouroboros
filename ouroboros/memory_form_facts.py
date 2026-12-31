"""Receipts for the forms actually visible, and the exact composition of a drawn view.

These diagnostics share the renderers' source identities. Floor receipts cache only
counts; an explicit inspection can draw a retained snapshot's ordinary forms to
account for every escaped character, without keeping its words in the map.
"""
from ouroboros import memory_view as mv, memory_view_conversations as conversations, memory_view_legacy as legacy
from ouroboros.memory_view_work import (works, folded_work_rows, task_gists_before_work_lines, told_by_count, snapshot_works,
                                        taken_works, work_folds, works_by_address)
from ouroboros.memory_view_account import counted_changes
from ouroboros.memory_view_conversation_forms import folds
from ouroboros.memory_view_parts import standing_story


def _aggregate_source(source, room_id):
    """Display endpoints need not enclose the selected rows in the stored stream."""
    fold = "from" in source
    task = source.get("task")
    result = {"selection": ("Open lane-1 rows folded through the finish, excluding owner speech, relays, "
                            "linked rows and rows also shown in this focus's room." if fold else
                            "Captured open lane-2 rows grouped by root_task_id or, if absent, task_id.")}
    if fold:
        result["gist_source"] = (_composition_source({"address": source["finish_address"]}, room_id)
                                 if source.get("finish_address") else {"read_gap": "Finish row address was not captured."})
    if room_id is not None and source.get("stored_bounds"):
        first, last = source["stored_bounds"]
        args = {"room_id": room_id, "rows": True, "from": first, "to": last}
        if task and not fold:
            args["task_id"] = task
        result.update(range_read={"tool": "memory_read", "arguments": args},
                      row_membership_gap="Inclusive stored bounds. The reader can return rows outside the captured selection.")
    else:
        result["row_membership_gap"] = "Stored bounds were not captured. Display endpoints are navigation only."
        if task and not fold:
            result["navigation"] = {"tool": "get_task_result", "arguments": {"task_id": task}}
    return result


def _composition_source(source, room_id=None, *, citation=False):
    """Only captured coordinates and facts; never a row's words, gist, quote or correction."""
    if "key" in source and "rooms" in source:
        return _composition_group(source)
    fields = ("id", "kind", "room_id", "address", "first", "last", "ts", "last_ts", "first_ts", "first_pos", "occurrences",
              "date", "period",
              "source_period", "period_basis", "revision", "status", "written", "selection", "told_by",
              "part", "task", "task_id", "work_id", "immune", "owner_side", "owner_quoted", "ref",
              "scope", "target", "accounts", "count", "span", "earliest", "latest", "running_tasks",
              "key", "pos", "last_pos", "from", "to", "engaged", "overheard", "newest",
              "transfer", "written_at", "stated_period", "byline", "source", "carrier", "supplier",
              "schedule_id", "field", "supplier_task_id", "supplied_at", "missing", "revision_known",
              "status_now", "current_revision", "later_corrections", "folded_into", "sha256", "again", "again_room")
    result = {key: source[key] for key in fields if key in source}
    if isinstance(source.get("author"), str):  # a row's speaker label; chronicle records already carry their byline
        result["author"] = source["author"]
    if isinstance(source.get("origin_ref"), dict):
        result["origin_ref"] = {key: source["origin_ref"][key] for key in
            ("chat_id", "client_message_id", "ts", "text_sha256", "row_sha256") if key in source["origin_ref"]}
    room_id = source.get("room_id", room_id)
    if room_id is not None:
        result["room_id"] = room_id
    address = source.get("address")
    if not address and "carrier" in source and str(source.get("ref") or "").startswith("row:"):
        address = result["address"] = source["ref"]  # e.g. a quoted target's own reference
    first, last = source.get("first"), source.get("last")
    if citation and (source.get("missing") or not source.get("revision") or not source.get("revision_known")):
        result["read_gap"] = ("The cited record was missing from this chronicle at capture." if source.get("missing") else
                              "The captured facts do not establish that this journal held the cited revision.")
    elif citation:
        result["read"] = {"tool": "memory_read", "arguments": {"node_id": source["id"], "revision": source["revision"]}}
    elif "from" in source or (source.get("task") and isinstance(first, str) and isinstance(last, str)):
        result.update(_aggregate_source(source, room_id))
    elif room_id is not None and int(source.get("occurrences") or 1) > 1 and isinstance(first, str) and first:
        lo, hi = source.get("stored_bounds") or (first, address or first)
        result["read"] = {"tool": "memory_read", "arguments": {"room_id": room_id, "rows": True, "from": lo, "to": hi}}
        result["row_membership_gap"] = "Interleaved rows between first and last occurrence are returned by this range reader."
    elif room_id is not None and (address or (isinstance(first, str) and first and first == last)):
        result["read"] = {"tool": "memory_read", "arguments": {"room_id": room_id, "rows": True,
                                                               "from": address or first, "to": address or first}}
    elif isinstance(address, str) and address.startswith("row:"):
        # A row's address names the chat it was written in; a moved or held row shows
        # elsewhere, so only a captured showing room makes an exact reader.
        result["read_gap"] = ("No showing room was captured; the address prefix is where the row was written "
                              "(navigation only), and a held row may live in another store.")
    elif source.get("id") and not address:
        args = {"node_id": source["id"]}
        reader = "read"
        if source.get("kind") == "mark":
            result["read_basis"] = "Mark record by ID; its visibility and release state are read as of now."
        elif source.get("revision"):
            args["revision"] = source["revision"]
            result["read_basis"] = "Record text at the captured revision; the reader also reports later relationships."
        else:
            reader = "navigation"
            result["read_gap"] = "The captured record revision is unknown."
        result[reader] = {"tool": "memory_read", "arguments": args}
    elif (source.get("task") or source.get("task_id")) and "carrier" not in source:
        # A carried owner row's task_id names its carrier, not the work that wrote it.
        result["navigation"] = {"tool": "get_task_result", "arguments": {"task_id": source.get("task") or source["task_id"]}}
        result["row_membership_gap"] = "Capture has no row-address bounds; the task reader reads the work, not this historical projection."
    else:
        result["read_gap"] = "No exact source reader in this captured metadata; current room/catalogue is navigation only."
    if source.get("again"):  # a repeat line names its earlier copy, not this row's words
        result["earlier"] = ({"read": {"tool": "memory_read", "arguments": {"room_id": source["again_room"], "rows": True,
                                                                            "from": source["again"], "to": source["again"]}}}
                             if source.get("again_room") else
                             {"read_gap": "Snapshot predates the earlier copy's room; the rendered line names it."})
    if result.get("running_tasks") is not None:
        result["running_work"] = [{"task_id": task, "navigation": {"tool": "get_task_result", "arguments": {"task_id": task}}}
                                  for task in result["running_tasks"]]
        if result["running_tasks"]:
            result["running_basis"] = "The work and its retries as they are now, not a source captured with this view."
    if source.get("gist"):
        result["gist_source"] = _composition_source({key: source["gist"][key] for key in
            ("room_id", "address", "ts") if key in source["gist"]})
    if "sources" in source:
        result["cited_sources"] = [_composition_source(s, citation=True) for s in source.get("sources") or ()]
    for key in ("words", "notes", "tasks"):
        if isinstance(source.get(key), (list, tuple)):
            result[key] = [_composition_source(item, room_id) for item in source[key]]
    if held := folds(source):
        result["folds"] = [_composition_source(fold, room_id) for fold in held]
    if source.get("events"):
        event = source["events"]
        result["events"] = {key: event[key] for key in ("count", "unknown_count", "unknown_chars", "unknown_last") if key in event}
        result["events"]["samples"] = {key: _composition_source(event[key], room_id) for key in
                                      ("first", "last", "unknown_first") if event.get(key)}
        if "bounds" in event:
            bounds = event["bounds"]
            result["events"]["bounds"] = [_composition_source(bound, room_id) for bound in bounds]
            result["events"]["selection"] = "Inbound lane-1 arrivals in captured open and sealed entries; bounds are inclusive, not an enumeration."
            if bounds and room_id is not None:
                result["events"]["range_read"] = {"tool": "memory_read", "arguments": {"room_id": room_id, "rows": True,
                    "from": bounds[0]["address"], "to": bounds[-1]["address"]}}
        result["events"]["membership_gap"] = "Capture keeps samples and counts, not every arrival address."
    if "facts" in source:
        result["facts"] = {key: source["facts"][key] for key in
            ("rows", "earliest", "latest", "running_tasks", "pages", "last_covered", "gaps") if key in source["facts"]}
    return result


def _portable_source(ref):
    """A task-relative handle also needs its owner to travel through memory_read."""
    if (isinstance(ref, dict) and ref.get("kind") == "task_source" and ref.get("root") == "artifact_store"
            and ref.get("task_id") and ref.get("path") and ref.get("sha256") and ref.get("size") is not None):
        return {"tool": "memory_read", "arguments": {"source_ref": ref}}


def _refusal_source(refusal):
    """A helper's refused fold: the retold record that stayed open, and its answer's own reader when retained."""
    path = refusal.get("path")
    if reader := _portable_source(refusal.get("source_ref")):
        answer = {"read": reader}
    elif path:
        answer = {"canonical_path": path, "read_gap": "Canonical data path only; no portable source reference was captured."}
    else:
        answer = {"read_gap": "No portable reference or canonical path for the helper's answer was captured."}
    return {"kind": refusal.get("kind"), "retold_record": _composition_source(
                {key: refusal[key] for key in ("id", "revision") if key in refusal}),
            "answer": answer}


def _mark_source(mark):
    # The mark record has its own native node reader. Its target, including
    # the retained full review, is a distinct source.
    result = _composition_source({**mark, "kind": "mark"})
    if late := mark.get("late_review"):
        reader = _portable_source(late.get("source_ref"))
        result["review"] = {"task_id": late.get("task_id"), "sha256": late.get("sha256"),
                            **({"read": reader} if reader else
                               {"read_gap": "No portable reader for the full review was captured; the mark record identifies its target."})}
    return result


def _sealed_source(record):
    """What stands over rows other records took here: read by its own id in its own room, never credited to the showing one."""
    result = _composition_source(record)
    if "room_id" not in record:
        result["publishing_room_gap"] = "Snapshot predates the sealing page's own room; the showing room did not publish it."
    return result


def _change(kind, change_id, target, gap="Snapshot predates the change record's id; only the changed record is named."):
    """A printed signed change: its immutable record at its own revision, and the record it changes (as of that
    correction; a decision binds no revision). Never its words."""
    result = {"kind": kind, "target": target}
    if change_id:
        result.update(id=change_id, read={"tool": "memory_read", "arguments": {"node_id": change_id, "revision": change_id}})
    else:
        result["read_gap"] = gap
    if kind == "correction" and change_id:
        result["target_read"] = {"tool": "memory_read", "arguments": {"node_id": target, "revision": change_id}}
    else:
        result["target_navigation"] = {"tool": "memory_read", "arguments": {"node_id": target}}
    return result


def _rendered_changes(kind, form, source):
    """Readers of the signed changes the drawn form prints, never their words: a record's ``fixes`` where
    ``_fix_lines`` runs, an account's ``told_fixes`` and its sources' later changes (``account_lines``).
    A nested change keeps both readers: the change's, and the frozen revision its citing edge names
    (``source_change_lines``). What stands as one count (``counted_changes``) is named by that count's own reader."""
    if source.get("kind") in ("account", "telling"):  # what stands beside this form as one count is not printed each
        source = counted_changes(source, short=form in ("lead", "opening"))[0]
    if form != "address" and (kind == "story_record" or kind == "room_record" and "stamp" in source):
        changes = [_change(fix["kind"], fix.get("id"), fix["target"]) for fix in source.get("fixes") or ()]
        if source.get("kind") != "telling":  # a telling's held records stand beside it as an account's sources do
            return changes
    elif kind != "account":
        return []
    else:
        changes = [_change(fix["kind"], fix.get("id"), fix["target"]) for fix in source.get("told_fixes") or ()]
    for src in source.get("sources") or ():
        if src.get("missing"):
            continue
        ident, printed, ids = str(src.get("id")), len(src.get("later_fixes") or ()), src.get("later_corrections") or []
        changes += [_change("correction", ids[n] if len(ids) == printed else None, ident,
                            "Captured later-correction ids do not match the printed corrections; only the source is named.")
                    for n in range(printed)]
        if src.get("status_now") == "rejected" and src.get("status") != "rejected":
            changes.append(_change("rejection", src.get("rejection_id"), ident))
        for nested in src.get("nested_changes") or ():
            event = nested.get("event") or {}
            name = "correction" if event.get("kind") == "correction" else "rejection"
            member = str(nested.get("source_id"))
            cited = ({"read": {"tool": "memory_read", "arguments": {"node_id": member, "revision": nested["revision"]}}}
                     if nested.get("revision") else
                     {"navigation": {"tool": "memory_read", "arguments": {"node_id": member}},
                      "read_gap": "Part member; the member revision the citing edge used was not recorded."})
            changes.append({**_change(name, event.get("id"), member), "via": list(nested.get("via") or ()),
                            "cited_source": cited})
    return changes


def _composition_group(group, *, identity_only=False):
    # ``running`` is rendered focus prose, never a metadata source. New captures
    # retain IDs by room separately; old snapshots must not reverse-parse prose.
    rooms = [{key: room[key] for key in ("room_id", "running_tasks") if key in room}
             for room in group["rooms"]] if identity_only else group["rooms"]
    result = {"key": group["key"], "rooms": [_composition_source(room) for room in rooms]}
    if identity_only and group.get("running"):  # the line or heading prints each running work's reader, its focus if authored
        result["running_focus_gap"] = ("A running work prints as its task reader, with authored focus text beside it "
                                       "only where the capture found one; that text was read at capture, no immutable "
                                       "reference to it was kept, and the task reader reads the work as it is now.")
    if "catalogue_start" in group:
        result["catalogue_start"] = group["catalogue_start"]
    if any("running_tasks" not in room for room in group["rooms"]):
        result["running_tasks_gap"] = "Snapshot predates structured running IDs by room; rendered focus is not parsed."
    return result


def _composition_key(key):
    """Piece identities contain sets; serialize their members deterministically, without reinterpreting them."""
    if isinstance(key, (set, frozenset)):
        return sorted(key)
    return [_composition_key(item) for item in key] if isinstance(key, (tuple, list)) else key


def memory_composition(snapshot, level):
    """Exact, disjoint metadata for the two rendered memory blocks, with no physical-floor note.

    The renderer calls ``part`` as it emits lines; ``_room_parts`` and conversation
    ``pieces`` supply section boundaries. No inventory of alternative rungs is priced here.
    Escaped characters add; tokens are rounded once per block, never per row.
    """
    from ouroboros.section_floor import tokens_of

    gone, room = dict(level.addressed), snapshot.room or {}
    hidden = folded_work_rows(room, gone)
    work_sources = {rows[-1]["address"]: [row for row in rows if row["address"] in hidden]
                    for _key, rows in works(room)}
    sections, fragments, scope = [], [], "story"

    def part(lines, kind="framing", sources=(), form="whole", room_id=None):
        if lines:
            sources = work_sources[sources[0]["address"]] if kind == "work" else list(sources)
            fragments.append({"kind": kind, "form": form,
                "sources": [(_composition_group(s, identity_only=True) if kind == "conversation_identity" else
                            _refusal_source(s) if kind == "refusal" else
                            _mark_source(s) if kind in ("mark", "late_review") else
                            _sealed_source(s) if kind == "sealed_by" else
                            _composition_source(s, room_id if room_id is not None else
                            room.get("room_id") if scope == "room" else None)) for s in sources],
                "text_json_chars": sum(mv.json_chars(line) for line in lines),
                "separator_before": "\n" if fragments else "", "line_joins": len(lines) - 1,
                "separator_json_chars": 2 * (len(lines) - 1 + bool(fragments))})
            if changes := [change for s in sources for change in _rendered_changes(kind, form, s)]:
                fragments[-1]["changes"] = changes
            if form == "without_gist":  # the line keeps the host's status and readers; the telling stands elsewhere
                for drawn in fragments[-1]["sources"]:
                    if "gist_source" in drawn:
                        drawn["gist_alternative"] = {**drawn.pop("gist_source"), "basis":
                            "This span's line renders without the telling; it stands on the span that shows it."}
            if form != "address" and kind in ("story_record", "room_record"):
                # A whole page prints its writer's captured terminal rows (a first sentence, a bad ending); the node reader
                # re-resolves them live.
                for drawn, entry in zip(fragments[-1]["sources"], sources):
                    links = entry.get("terminal_links") if form == "whole" else mv.tellings.ending_lines(entry)
                    if links and (kind == "story_record" or "stamp" in entry):
                        drawn["terminal_links_gap"] = (
                            "Host-linked terminal rows were resolved against live history at capture and print with "
                            "their own captured row reader; the node reader re-resolves them at read time, so rows "
                            "written after capture appear there and are no member of this span.")
        return lines

    def section(key, text):
        nonlocal fragments
        price = sum(p["text_json_chars"] + p["separator_json_chars"] for p in fragments)
        if price != mv.json_chars(text):
            raise ValueError("memory composition does not cover the renderer's section")
        sections.append((key, fragments, price))
        fragments = []
        return price

    story = mv._story_text(snapshot, dict(mv._story_key(level)), part=part)
    section(("story",), story)
    story_sections, sections = sections, []

    def piece(key, make):
        nonlocal scope
        scope = key[0]
        text = make()
        if text and not fragments:
            if key[0] == "owner_words":
                metadata = snapshot.owner_words_sources
                part([text], key[0], metadata.get("rows", ()))
                if metadata:
                    fragments[0]["capture"] = {name: metadata[name] for name in ("gaps", "absence", "schedules") if name in metadata}
                else:
                    fragments[0]["source_gap"] = "Captured governing block has no per-row coordinates; not a reconstructed reader."
            else:
                part([text], key[0])
        return section(key, text)

    mv._room_parts(snapshot, gone, piece, part=part)

    def block(parts):
        rows, identities, total = [], [], 0
        for key, entries, size in parts:
            if not size:
                continue
            if rows:  # _room_parts joins nonempty sections with a blank line
                rows.append({"kind": "separator", "form": "literal", "separator": "\n\n",
                             "text_json_chars": 0, "separator_json_chars": 4, "json_chars": 4,
                             "span": [total, total + 4]})
                total += 4
            identities.append(_composition_key(key))  # a room's selected IDs occur once, not in every row
            for row in entries:
                size = row["text_json_chars"] + row["separator_json_chars"]
                row.update(piece=len(identities) - 1, json_chars=size, span=[total, total + size])
                total += size
                rows.append(row)
        return {"json_chars": total, "estimated_tokens": tokens_of(total), "pieces": identities, "parts": rows}

    blocks = {"story": block(story_sections), "room": block(sections)}
    return {"blocks": blocks, "estimated_tokens": sum(b["estimated_tokens"] for b in blocks.values()),
            "represented_story_records": [_composition_source(e) for e in snapshot.story if e.get("told_by")],
            "units": "JSON-escaped characters, excluding enclosing quotes; spans are half-open within each block",
            "token_rule": "tokens_of(story.json_chars) + tokens_of(room.json_chars); two roundings, no floor note",
            "scope": "Ordinary memory only, not selected Low, a calibrated request price or possible savings. "
                     "Parts refer to the block's piece index; only parts contribute size. Sources may recur as readers. "
                     "Completion and permission to fold are not inferred."}


def ordinary_composition(snapshot):
    """``memory_composition`` of the ordinary level, on an explicit inspection; its retained digest reader
    (``tools/compact_context``) survives issuer changes and cold restores."""
    from ouroboros.memory_floor import FORMS_VERSION, ordinary_level

    level = ordinary_level(snapshot)
    return {"forms_version": FORMS_VERSION, "ordinary_addressed": _composition_key(level.addressed),
            **memory_composition(snapshot, level)}


def _kept(snapshot, key, make):
    """A number of this snapshot made once (``key`` names its source, the form it takes and every fact of a level that
    form reads, so equal keys make equal numbers): a level's counts reuse their unchanged sources' numbers and make
    only the changed ones. Only numbers; the aggregation still runs whole, in its own order."""
    kept = snapshot.__dict__.setdefault("_form_numbers", {})
    if key not in kept:
        kept[key] = make()
    return kept[key]


def form_counts(snapshot, level):
    cache = snapshot.__dict__.setdefault("_form_counts", {})
    if level.addressed not in cache:
        cache[level.addressed] = _count_forms(snapshot, level)
    return cache[level.addressed]


# The floor note's words for its bins of reduced forms (``memory_floor.floor_forms``): first the forms a child's parent
# sent, then ``form_counts``' kinds.
FORM_BINS = {"sent": "sent by my parent", "retold": "my telling", "host": "host facts",
             "emergency": "emergency without my telling", "window": "Window emergency over unread words"}


# The forms a level holds, by step, in the floor note's words.
_SHOWN = (("F2", "{} of my replies"), ("F7", "{} owner rows"), ("F7p", "{} other spoken rows"),
          ("F6w", "{} words of my other conversations"), ("F6g", "{} other conversations as their lines"),
          ("F6a", "{} count line of my other conversations (the window's last rung)"), ("F4", "{} room records"),
          ("F5l", "{} story records by first sentence"), ("F5", "{} pages or parts of my story"), ("F3", "{} retold rooms"),
          ("F1", "{} task fact lines"))
_SHOWN += (("F7a", "{} aggregate row ranges"), ("F5a", "{} aggregate story lists"))
_SHOWN += (("F8", "{} unsealed notes by label"), ("F8a", "{} aggregate note lists"),
           ("F5w", "{} of those story records whole beside this conversation"))


def addressed_text(steps):
    """``3 task fact lines, 2 owner rows``: the reduced forms a view holds, in its floor note's words."""
    return ", ".join(text.format(steps[step]) for step, text in _SHOWN if steps.get(step))


def form_fact(fact):
    return f"{fact['lines']} lines/{fact['sources']} sources"


def forms_text(forms, kinds=("sent", "retold", "host", "emergency")):
    """Reduced forms as the floor note counts them (``memory_floor.floor_forms``) in its words: each kind's bin, then its
    labels' lines and sources, or none; the bin of the forms a child's parent sent only where it sent some."""
    return "; ".join(FORM_BINS[kind] + ": " + (", ".join(f"{label}: {form_fact(fact)}" for label, fact in forms.get(
        kind, {}).items()) or "none") for kind in kinds if kind != "sent" or forms.get(kind))


def talk_since(room, gone):
    """From which row on every untold row of this conversation stands whole, by the rule that credits a reading
    (``memory_reading.whole_positions``): the minute of the first row after the newest one drawn otherwise, "" when that is
    the last row of all, None when all of them stand. The message a wake answers is left aside: its frame carries it. So is
    a program's late note, which stands by its address in every view: it hides none of the talk around it."""
    from ouroboros.memory_reading import whole_positions

    whole, since = set(whole_positions(room, gone)), ""
    for row in reversed(room.get("lane1") or ()):
        if row.get("answered") or row.get("program_source") == "late_result":
            continue
        if row.get("pos") not in whole:
            return since
        since = mv._minute(row.get("ts") or "?")
    return None


def _conversation_sources(snapshot):
    sources = snapshot.__dict__.get("_conversation_sources")
    if sources is None:
        sources = {}
        for data in conversations.source_index(snapshot).values():
            for rid, kinds in data["rooms"].items():
                sources[rid] = kinds["unread"], kinds["owner"], kinds["told"] + kinds["untold"] + kinds["fixed"]
        object.__setattr__(snapshot, "_conversation_sources", sources)
    return sources


def _count_forms(snapshot, level):
    """Visible replacement lines and their sources, after grouping; never sum swallowed rungs."""
    from ouroboros.memory_forms import stage_of
    gone = {step: set(ids) for step, ids in level.addressed}
    counts = {kind: {} for kind in ("retold", "host", "emergency", "window")}
    def add(kind, form, lines, sources):
        if sources:
            entry = counts[kind].setdefault(form, {"lines": 0, "sources": 0})
            entry["lines"] += lines
            entry["sources"] += sources
    beside = gone.get("F5w", set())  # a record whole beside the talk carries its quotes there
    add("emergency", "story quotes", 0, sum(mv.quote_holder(ident) not in beside for ident in
                                            gone.get("F7", set()) & mv.story_quote_rows(snapshot).keys()))
    room, listed = snapshot.room or {}, snapshot_works(snapshot)
    hidden, by_address = work_folds(listed, gone)[0], works_by_address(listed, gone)
    addressed = by_address | gone.get("F2", set()) | gone.get("F7", set()) | gone.get("F7p", set())
    addressed |= {i[5:] for i in addressed if i.startswith("bare:")}
    aggregate = [r for r in room.get("lane1", ()) if r["address"] in addressed and not r.get("immune")] if gone.get("F7a") else []
    grouped = {r["address"] for r in aggregate}
    folded_rows, separate = hidden - by_address, addressed - hidden - grouped
    bare = gone.get("F2", set()) | gone.get("F7p", set())
    add("emergency", "room ranges", bool(aggregate), sum(int(r.get("occurrences", 1)) for r in aggregate))
    for key, rows in listed:
        folded = [r for r in rows if r["address"] in folded_rows]
        add("retold", "works", int(bool(folded)), len(folded))
        alone = [r for r in rows if r["address"] in by_address - grouped]
        add("emergency", "room addresses", int(bool(alone)), len(alone))
    for row in room.get("lane1", ()):
        if row["address"] in separate:
            add("emergency", "room addresses" if ("bare:" + row["address"] in bare or row["address"] in gone.get("F7", ())) else "room openings",
                1, int(row.get("occurrences", 1)))
    tasks = [t for t in room.get("lane2", ()) if t["first"] in gone.get("F1", ())]
    sole = sum(stage_of(snapshot, "F1", t["first"]) == "task_only" for t in tasks)
    add("emergency", "sole task gists", int(bool(sole)), sole)
    add("host", "task facts", int(bool(tasks) and not sole), len(tasks) - sole)
    lined = {key for key, _rows, _taken, form in taken_works(listed, gone) if form != "address"}
    on_task_lines = [t for t in room.get("lane2", ()) if t.get("gist") and t["first"] not in gone.get("F1", ())
                     and t.get("task") not in lined] if aggregate or by_address else []
    task_gists = on_task_lines + ([] if aggregate else task_gists_before_work_lines(room, gone, listed))
    add("retold", "task gists", len(task_gists), len(task_gists))
    counted = {id(row) for row in told_by_count(room, gone)}
    add("emergency", "sealed owner messages by count", int(bool(counted)), len(counted))
    for row in room.get("project_words") or ():
        if row.get("address") in gone.get("F7", ()) and id(row) not in counted:
            add("emergency", "sealed owner addresses", 1, 1)
    for entry in [*room.get("legacy", ()), *room.get("under_parts", ())]:
        if entry["id"] in gone.get("F4", ()):
            form = mv.room_record_form(entry, gone["F4"])
            add("retold" if entry.get("standing") or form == "lead" else "emergency", "room records", 1 if form == "address" else
                _kept(snapshot, ("label lines", "F4", id(entry)), lambda: len(mv._page_label(entry).splitlines())), 1)
    for step, entries, aggregate_step, label in (
            ("F5", [e for e in standing_story(snapshot)[-1] if e["id"] not in gone.get("F5w", ())], "F5a", "story"),
            ("F8", room.get("notes", ()), "F8a", "notes")):
        aggregated = [e for e in entries if e["id"] in gone.get(step, ())] if gone.get(aggregate_step) else []
        grouped_ids = {e["id"] for e in aggregated}
        add("emergency", label + " lists", int(bool(aggregated)), len(aggregated))
        for entry in entries:
            if entry["id"] in grouped_ids:
                continue
            if step == "F5" and entry["id"] in gone.get(step, ()):
                add("emergency", label + " pointers", 1, 1)
            elif entry["id"] in gone.get("F5l" if step == "F5" else step, ()):
                lead = "lead_rule" in entry and bool(entry.get("text", "").strip())
                lines = _kept(snapshot, ("label lines", step, id(entry)), lambda: len(
                    (mv._page_label(entry) if step == "F5" else mv._note_pointer(entry)).splitlines()))
                add("retold" if lead else "emergency", label + (" leads" if lead else " openings"), lines, 1)
    for key, records in _kept(snapshot, ("pointer rooms",), lambda: legacy.pointer_rooms(snapshot.story)).items():
        if key in gone.get("F3", ()):  # the helper's retelling and a room's transfers are each one line
            add("emergency", "old story ranges", _kept(snapshot, ("old story lines", key), lambda: len(
                legacy.room_pointer(records).split("\n"))), len(records))
    _remote_counts(snapshot, gone, add)
    return counts


def _remote_counts(snapshot, gone, add):
    from ouroboros.memory_view_conversation_forms import local_key
    from ouroboros.memory_view_events import totals
    sources, index = _conversation_sources(snapshot), conversations.source_index(snapshot)
    cache = snapshot.__dict__.setdefault("_conversation_form_counts", {})
    lost = groups_counted = global_unread = global_owned = event_arrivals = 0
    for group in snapshot.conversations:
        data = index[group["key"]]
        state = local_key(group, gone, data)
        count = state[3] == 4
        key = (*state, count and "unread" in gone["F6a"])
        if key not in cache:
            cache[key] = _group_counts(group, data, sources, state, key[-1])
        global_owned += sum(ident.startswith("count:") for ident in state[5])
        facts, missing, unread = cache[key]
        for kind, name, lines, n in facts:
            add(kind, name, lines, n)
        lost += missing
        if count:
            event_arrivals += totals(group["rooms"])[1]
        groups_counted += count
        global_unread += unread
    add("emergency", "conversation count", int(bool(groups_counted)), lost or groups_counted)
    add("host", "event counts", int(bool(event_arrivals) and not groups_counted), event_arrivals)
    add("window", "unread count", int(bool(global_unread)), global_unread)
    add("emergency", "my human's messages by count", int(bool(global_owned)), global_owned)


def _group_counts(group, data, sources, state, aggregate_unread):
    """Only numbers for one local form; grouping another conversation cannot change them."""
    from ouroboros.memory_view_conversation_forms import _visible_gists
    from ouroboros.memory_view_events import totals
    form, words, owners, event_count = state[3:]
    count = form == 4
    facts, lost, global_unread = [], 0, 0
    def add(kind, name, lines, n):
        if n:
            facts.append((kind, name, lines, n))
    def of_rooms(counts):  # the last form and a counted conversation have one line of a kind for all of their rooms
        return int(any(counts)) if form >= 3 else sum(map(bool, counts))
    event_rooms, arrivals = totals(group["rooms"])
    if not count:
        add("host", "event counts" if event_count else "events", int(bool(event_rooms)) if event_count else event_rooms, arrivals)
    if form and not count:
        add("host", "conversation facts", 1, 1)
        gists = data["gists"]
        shown = gists[-1:] if form == 3 else gists
        add("retold", "work gists", len(shown), len(shown))
        if form >= 2:
            missing = data["untold"] + len(gists) - len(shown) + sum(len(r["notes"]) for r in group["rooms"])
            add("emergency", "untold by count under gists" if form == 2 else "untold and older gists by count", 1, missing)
            host_rooms = [sum(int(w.get("occurrences", 1)) for w in data["rooms"][r["room_id"]]["host"]) for r in group["rooms"]]
            add("host", "host notices", of_rooms(host_rooms), sum(host_rooms))
        no_gist = [sum(not t.get("gist") for t in r["tasks"]) for r in group["rooms"]]
        add("host", "tasks without gist", of_rooms(no_gist), sum(no_gist))
    elif not count and data["gists"]:
        n = len(_visible_gists(group, data, words))
        add("retold", "work gists", n, n)
        # Told words that yielded under their work's task line here: that line's sentence is their telling.
        lined = {t.get("task") for r in group["rooms"] for t in r["tasks"] if t.get("gist")}
        under = [w for w in data["words"] if w["id"] in words and data["kinds"][w["id"]] == "told"
                 and (w.get("work_id") or w.get("task_id")) in lined]
        add("retold", "task gists", len({w.get("work_id") or w.get("task_id") for w in under}), len(under))
    unconsidered, overheard, folded = [], 0, []
    for remote in group["rooms"]:
        unread, owner, rest = sources[remote["room_id"]]
        if count:
            host_n = sum(int(w.get("occurrences", 1)) for w in data["rooms"][remote["room_id"]]["host"])
            lost += len(rest) + host_n + len(remote["notes"]) + len(remote["tasks"]) + sum(int(f.get("count", 0)) for f in folds(remote))
            lost += int(not remote["engaged"] and not remote.get("events") and not host_n)
        elif form:
            if form == 1:
                add("retold", "note leads", len(remote["notes"]), len(remote["notes"]))
        else:
            unread = [w for w in unread if w["id"] in words]
        if aggregate_unread:
            global_unread += len(unread)
        elif form and remote.get("overheard"):
            overheard += len(unread)
        else:
            unconsidered.append(len(unread))
        folded.append([int(fold["count"]) for fold in folds(remote)] if not count else [])
        for word in owner:
            if word["id"] in owners and "count:" + word["id"] not in owners:
                add("emergency", "other owner openings", 1, 1)
        if not form:
            for word in rest:
                raw, bare = word["id"] in words, "bare:" + word["id"] in words
                if (raw or bare) and data["kinds"][word["id"]] == "untold":
                    add("emergency", "other addresses" if bare else "other openings", 1, 1)
    add("host", "unread", of_rooms(unconsidered), sum(unconsidered))
    add("host", "unread in rooms without my human's word or my reply", int(bool(overheard)), overheard)
    many = list(map(len, folded))  # drawn: the newest fold, and one line for those before it (``_fold_lines``, ``_folds_of``)
    add("retold", "read and folded", min(2, sum(many)) if form == 3 else sum(min(2, n) for n in many), sum(map(sum, folded)))
    return tuple(facts), lost, global_unread
