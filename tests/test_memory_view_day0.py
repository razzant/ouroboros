"""The memory view's exact bytes for a journal that holds no telling: the day-0 pin.

One installation with every record kind that existed before the ``telling`` (legacy retelling, pages, a part over a
part, accounts shown, withdrawn and never selected, a page both folded and replaced by an account, helper drafts in
each state, notes sealed and open, corrections, marks, a conversation page) is built under a fixed clock and fixed
ids. Everything the view modules produce for it is hashed, section by section: the captured snapshot and its two
texts for Main, a Project room, a delegated child and a storyless nanny; every floor element with both of its
forms and the view at each stage of the ladder; the fits of Max, Low and Nano in a tight frame; the inventory; the
``memory_read`` listings (story, members, rooms, every record); the extensions' reader; what the Light fallback
would consider. The digests were taken on the view as it stood before it learned to draw a telling: a change to
any byte an old journal gets moves one of them, and the section's name says where.
"""
from __future__ import annotations

import hashlib
import json
import re

from ouroboros import chat_chain, memory_fallback, memory_floor as mf, memory_forms, memory_inventory, memory_view as mv
from ouroboros.chronicle_import import row_lineage
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_reader import read_memory
from ouroboros.tools import chronicle_coverage
from ouroboros.tools.chronicle import _memory_read, page_covers, publish_covered_page
from ouroboros.tools.registry import ToolContext
from tests import _memory_inventory_shared as shared
from tests._chronicle_pages import fixed_ids_and_clock
from tests.test_memory_view_room import MAIN_TASK, _addr, _install, _ts, _view

MIND = shared.MIND
LIGHT = {"kind": "helper", "writer": "fallback_page", "route": {"model": "configured-light"},
         "attribution": "helper draft, not lived"}
# section name -> the first 20 hex of the sha256 of its canonical JSON, taken before the view knew a telling. The 30 of
# Main's and Alpha's room text (snapshot, text, elements, stages and fits; no story, child, nanny or reader) were taken
# again when a row's head and a task's line came to name rows by short ids, once per block instead of once per line.
DAY0 = {
    "main.snapshot": "0f014e5e4ff36f699157", "main.story": "b883e480420a4fe14e02",
    "main.room": "762c6550bde3d83e9de4", "alpha.snapshot": "3bb0ad624415720a1bc3",
    "alpha.story": "b883e480420a4fe14e02", "alpha.room": "1565eae50800a5ca72ed",
    "child.snapshot": "778829c53f73ef268885", "child.story": "b883e480420a4fe14e02",
    "child.room": "ae1b02f8233eb78f6198", "nanny.snapshot": "f57a4edb5d14eac7377c",
    "nanny.story": "12ae32cb1ec02d01eda3", "nanny.room": "db9bffcea6c7c1c718f5",
    "nanny.alpha.snapshot": "f58a1c186c23d61e71eb", "nanny.alpha.story": "12ae32cb1ec02d01eda3",
    "nanny.alpha.room": "5e9bec40f90871c2eb94", "child.sources": "5fb12005b5dc1afb156d",
    "main.elements": "67d91915a1f8569ef1ca", "main.at.task_facts": "b4307e4013147768816b",
    "main.at.work_progress": "710311af58fd06d88527", "main.at.story_ordinary": "7ddf8b9d270317ac3f16",
    "main.at.story_openings": "7464de6a633d47b5a7ba", "main.at.protected_replies": "1b1a6929b9422f87ca33",
    "main.at.story_count": "538bb50687edaca473ad", "main.at.room_ranges": "b8d28c65a31ac49d8ce6",
    "main.at.owner": "0459ead75744b9cb5382", "main.fit.max.max": "ad58e61c1591def2e5d9",
    "main.fit.low.max": "437a5fc0a3afc5223228", "main.fit.low.low": "3a447c62373f5a699aed",
    "main.fit.nano.nano": "1152771774f66bd1331d", "alpha.elements": "7c4730eeb39b2b8e0a1a",
    "alpha.at.remote_told": "c0465bd1311d61ce90c8", "alpha.at.remote_gists": "5a5a3f01e45294fa7d98",
    "alpha.at.remote_all": "855ea2a0f7b679a28a77", "alpha.at.remote_last": "a77261bbc8da9eaaf455",
    "alpha.at.story_openings": "84d0ff9372cd1634bba1", "alpha.at.remote_count": "4bb70843abfc9300f144",
    "alpha.at.story_count": "0e200ead4459ebb56608", "alpha.at.owner": "c8fa7256dad8503e6243",
    "alpha.fit.max.max": "550fbc52646ff611c22a", "alpha.fit.low.max": "fa04447d8b6b9b028969",
    "alpha.fit.low.low": "76b1f1e14fabb6accef1", "alpha.fit.nano.nano": "7d0efbf8505fa92e7a15",
    "child.elements": "3fb2ec740dff4239bd5c", "child.at.story_ordinary": "03c30bea90dd12d024ae",
    "child.at.story_openings": "e0ba550042dbce9dcf27", "child.at.story_count": "d8c071b1617c2459ecf5",
    "child.fit.max.max": "46229d4e76bc535ae9cb", "child.fit.low.max": "e79e695e476e18b6f9db",
    "child.fit.low.low": "dba488f8b880ac84d8f6", "child.fit.nano.nano": "84f0cbbe0f672e820fe9",
    "inventory": "4632f45f81ec07324cde", "read.story": "d6e6cd137a5bd5ad34e3", "read.rooms": "697888990b08f1ae6920",
    "read.members": "6301e440c1c012a5a6b8", "read.nodes": "2bad9ee16a9a12588f77", "reader": "15dc8a801f28264fca1f",
    "fallback": "acc607121f29c5c89ddc",
}


def old_world(root, monkeypatch):
    """``(rooms, named record ids)`` of the installation above, activated, with its journal written."""
    fixed_ids_and_clock(monkeypatch, chronicle_coverage)
    rooms, rows = _install(root)
    # A finished work whose replies are longer than its line, and words of my human that are neither governing nor
    # after my last reply: the forms of a work's replies (F2) and of my human's rows (F7) exist in this view too.
    work = {"direction": "out", "task_id": "work0001", "root_task_id": "work0001"}
    shared.append(root / "logs" / "chat.jsonl",
                  shared.msg(_ts(30), "Please count the crates in the hall, " + "every row and every shelf of it, " * 6,
                             client_message_id="m30"),
                  shared.msg(_ts(31), "Counting now: " + "the tally by row and by shelf, " * 10, reply_attempt=1, **work),
                  shared.msg(_ts(32), "Done.", direction="system", type="task_summary", task_id="work0001",
                             root_task_id="work0001", summary_kind="terminal_root_projection", status="completed",
                             outcome_authority="canonical_task_result_after_finalization", terminal_origin="model_final",
                             wake_summary="The count is done. Two crates were short.", wake_summary_own=True,
                             terminal_time={"attempt": {"task_id": "work0001", "task_attempt": 1}}),
                  shared.msg(_ts(33), "The count is finished: " + "twelve crates stand, two are short, " * 8, **work))
    store = ChronicleStore(root)
    alpha, beta = str(rooms["alpha"]), str(rooms["beta"])

    def page(room, first, last, text, author=MIND, **more):
        result = publish_covered_page(root, store, author, room, text, {"from": _addr(first), "to": _addr(last)}, **more)[0]
        assert result.ok, result
        return result.record["id"]

    def part(room, text, *members, author=MIND):
        result = store.publish_part(room_id=room, text=text, member_ids=list(members), author=author,
                                    expected_sequence=store.room_head(room))
        assert result.ok, result
        return result.record["id"]

    def account(text, sources, replaces=None, shown=True):
        result = store.publish_account(room_id="1", text=text, sources=sources, author=MIND)
        assert result.ok, result
        if replaces is not None:
            assert store.select_account(result.record["id"], replaces=replaces, author=MIND, reason="told once",
                                        shown=shown).ok
        return result.record["id"]

    first = page("1", rows[0], rows[3], "The first exchange. They asked me to look at X and I answered.", lead_rule=1)
    second = page("1", rows[8], rows[10], "A quiz and a word of my own. They chose Right.")
    fix = store.correct(first, "One more fact: the child's report failed.", MIND)
    assert fix.ok
    inner = part("1", "Main's first hours, told once.", first, second)
    outer = part("1", "Main after the update. The first hours and what followed.", inner)
    alpha_page = page(alpha, rows[11], rows[12], "Alpha began. They gave me words and I replied.", lead_rule=1,
                      quotes=[{"address": _addr(rows[11]), "text": "alpha words", "speaker": "human"}])
    beta_page = page(beta, rows[13], rows[14], "Beta began, as a helper tells it.", author=LIGHT)
    assert store.decide(beta_page, True, MIND, "matches the rows").ok
    draft = page("1", rows[16], rows[17], "A running work spoke, as a helper tells it.", author=LIGHT)
    rejected = page("1", rows[19], rows[19], "A start nobody needs told.", author=LIGHT)
    assert store.decide(rejected, False, MIND, "not what happened").ok
    covers = page_covers(root, "1", from_addr=_addr(rows[20]), to_addr=_addr(rows[21]))["covers"]
    assert store.publish_page(room_id="1", text="A candidate from before.", covers=covers, author=LIGHT,
                              metadata={"candidate": True}).ok
    open_note = store.write_note(room_id="1", task_id="t1", text="An open question for later. Who counts the crates?",
                                 author=MIND, metadata={"lead_rule": 1}).record["id"]
    sealed_note = store.write_note(room_id="1", task_id="t1", text="A note a page then sealed.", author=MIND).record["id"]
    sealing = publish_covered_page(root, store, MIND, "1", "What that note held.", {"note_ids": [sealed_note]})[0]
    assert sealing.ok, sealing
    across = account("Across alpha and beta I learned to count before promising.", [alpha_page, beta_page, outer],
                     replaces=[alpha_page, first])  # ``first`` is folded into a part and replaced by an account
    account("Never chosen for the common view.", [beta_page])
    withdrawn = account("Shown once, then withdrawn.", [alpha_page], replaces=[])
    assert store.select_account(withdrawn, replaces=[], author=MIND, reason="not now", shown=False).ok
    assert store.correct(across, "Said better: count, then promise.", MIND).ok
    assert store.correct(alpha_page, "Alpha, corrected after the account was written.", MIND).ok
    place = publish_covered_page(root, store, MIND, "777", "The place conversation, every room of it.",
                                 {"to": _addr(rows[18]), "conversation": True})[0]
    assert place.ok, place
    assert store.mark({"kind": "chronicle", "id": sealing.record["id"]}, "Keep this page in view.", MIND, room_id="1").ok
    assert store.mark({"kind": "task", "task_id": "root1"}, "For every focus.", MIND, room_id="1", scope="global").ok
    return rooms, {"first": first, "inner": inner, "outer": outer, "alpha": alpha_page, "beta": beta_page,
                   "draft": draft, "note": open_note, "sealing": sealing.record["id"], "account": across,
                   "place": place.record["id"]}


def _role(name):
    spec = mv.ROLE_DEFAULTS[name]
    return {field: getattr(spec, field) for field in ("role", "story", "room_page", "room_lanes", "origin_words",
                                                      "other_conversations", "marks", "knowledge", "owner_words")}


def _rootless(text, root):
    """A record's reader without the one thing that changes with where the test runs: a retained source names the
    data root by its absolute path, and the reader's own page bound counts that path's characters."""
    for path in {form for each in (root, root.resolve()) for form in (str(each), json.dumps(str(each))[1:-1])}:
        if path in text:
            text = re.sub(r"^chars 0–\d+ of \d+; complete$", "chars <counted with the root's path>", text.replace(path, "<root>"),
                          flags=re.M)
    return text


def _sourceless(value):
    """The readers' sections without the old memory import's receipt id: it is a digest of the imported files'
    own bytes (``chronicle_import``: ``legacy-import-<digest of the sources' sha256>``), which a platform's file
    writes change (the hosted Windows leg gave another id, and every other item and section the same)."""
    return json.loads(re.sub(r"legacy-import-[0-9a-f]{16}", "legacy-import-<sources>", json.dumps(value, ensure_ascii=False, default=str)))


def sections(root, rooms, named):
    """Every section of the pin: its name and the data whose canonical JSON is hashed."""
    store, out = ChronicleStore(root), {}
    alpha = str(rooms["alpha"])

    def view(name, task, **spec):
        snapshot, room = _view(root, task, **spec)
        out[name + ".snapshot"], out[name + ".story"], out[name + ".room"] = mv.snapshot_json(snapshot), mv.render_story(snapshot), room
        return snapshot

    main = view("main", MAIN_TASK)
    project = view("alpha", {"id": "focus1", "type": "task", "chat_id": rooms["alpha"]}, room_id=alpha)
    child = view("child", {"id": "kid9", "type": "task", "chat_id": 1}, **_role("child"))
    view("nanny", {"id": "nan9", "type": "task", "chat_id": 1}, **_role("nanny"))
    view("nanny.alpha", {"id": "nan8", "type": "task", "chat_id": rooms["alpha"]}, **_role("nanny"), room_id=alpha)
    out["child.sources"] = mv.working_sources_line(child.spec, child)
    for name, snapshot in (("main", main), ("alpha", project), ("child", child)):
        table = mf._elements(snapshot)
        out[name + ".elements"] = [[step, ident, whole, short, table.stages[step, ident]]  # the texts by their own
                                   for step, ident, whole, short in mf.floor_elements(snapshot)]  # reader, not the table
        taken: set = set()
        for stage in memory_forms.STAGES:  # the ladder, one stage after another, as a tightening window walks it
            added = {(step, ident) for step, ident, *_ in table.listed if table.stages[step, ident] == stage}
            if added:
                taken |= added
                level = table.level(memory_forms.normalized(taken))
                out[f"{name}.at.{stage}"] = [mv.render_story(snapshot, level), mv.render_room(snapshot, level)]
        for mode, owner, spare in (("max", "max", 4_000), ("low", "max", 2_500), ("low", "low", 1_500), ("nano", "nano", 800)):
            fit = mf.render_view_for_mode(snapshot, mode=mode, owner_mode=owner, window_tokens=200_000, known_window=True,
                                          output_reserve=10_000, ratio=1.0, non_memory_tokens=190_000 - spare)
            out[f"{name}.fit.{mode}.{owner}"] = [fit.story, fit.room, fit.note, [list(pair) for pair in fit.level.addressed],
                                                 json.dumps(fit.facts, sort_keys=True, default=str)]
    lineage, units = row_lineage(root), memory_inventory.legacy_units(store, root)
    by_id = {unit.record_id: unit for unit in units}
    records = store.records()
    out["inventory"] = {
        "counts": memory_inventory.story_counts(store), "units": repr(units),
        "pointers": memory_inventory.legacy_pointers(store), "progress": memory_inventory.legacy_progress(units),
        "rooms": {room: memory_inventory.room_facts(store, room, memory_inventory.open_room_rows(root, room), lineage, 0)
                  for room in ("1", alpha, str(rooms["beta"]), "777")},
        "periods": {record["id"]: repr(memory_inventory.record_period(store, record, by_id))
                    for record in store.interpret(records) if record["kind"] in ("page", "part", "account", "legacy")},
        "open": {room: [chat_chain.format_address(address) for address, _meta, _pos in entries]
                 for room, entries in sorted(memory_inventory.open_rows_by_room(root).items())}}
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="reader01", current_chat_id=1)
    out["read.story"] = _memory_read(ctx, story=True)
    out["read.rooms"] = [_memory_read(ctx, room_id=room) for room in ("1", alpha, "*", "conversations", "notes", "legacy")]
    out["read.members"] = [_memory_read(ctx, members=True, room_id="1"), _memory_read(ctx, members=True, room_id=alpha),
                           *(_memory_read(ctx, members=True, node_id=named[key])
                             for key in ("outer", "inner", "first", "account", "sealing", "place"))]
    out["read.nodes"] = _sourceless([_rootless(_memory_read(ctx, node_id=record["id"]), root) for record in records])
    out["reader"] = _sourceless([read_memory(root, "catalog", {"area": area}) for area in ("rooms", "records", "story", "marks")] + [
        read_memory(root, "catalog", {"area": "relations", "address": {"kind": "record", "id": named[key]}, "relation": relation})
        for key, relation in (("account", "sources"), ("outer", "members"))] + [
        read_memory(root, "document", {"address": {"kind": "record", "id": named[key]}}) for key in ("outer", "account", "alpha")])
    out["fallback"] = [repr(list(memory_fallback.max_room_units(store))),
                       repr(list(memory_fallback.candidate_units(root, store, None, allow_legacy=True)))]
    return out


def _shape(value):
    """What a failed section looked like, item by item, for a run whose machine cannot be reached (a hosted
    Windows leg): each item's length and digest, and the first lines of its texts that hold a backslash, a
    carriage return or a drive letter, the usual marks of a platform's own path or line ending."""
    def texts(item):
        if isinstance(item, str):
            yield item
        elif isinstance(item, dict):
            for key in sorted(item):
                yield from texts(item[key])
        elif isinstance(item, (list, tuple)):
            for each in item:
                yield from texts(each)

    out = []
    for item in value if isinstance(value, list) else [value]:
        whole = item if isinstance(item, str) else json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        marked = [line[:200] for text in texts(item) for line in text.split("\n")
                  if "\\" in line or "\r" in line or re.search(r"\b[A-Za-z]:[\\/]", line)]
        out.append({"chars": len(whole), "sha": hashlib.sha256(whole.encode("utf-8")).hexdigest()[:10], "marked": marked[:6]})
    return out


def digests(found):
    return {name: hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:20]
            for name, value in found.items()}


def test_a_journal_without_a_telling_keeps_every_byte_of_its_view(tmp_path, monkeypatch):
    rooms, named = old_world(tmp_path, monkeypatch)
    found = sections(tmp_path, rooms, named)
    # The fixture holds what it claims: a story with accounts, parts and pages, a record both folded and told, a
    # draft that waits, forms on every part of the ladder.
    main = mv.snapshot_from_json(found["main.snapshot"])
    kinds = {entry["kind"] for entry in main.story}
    assert kinds >= {"legacy", "page", "part", "account"} and any(entry.get("told_by") for entry in main.story)
    assert main.waiting and {step for step, *_ in found["main.elements"]} >= {"F1", "F2", "F5l", "F5", "F5a", "F7", "F8"}
    assert found["main.fit.low.low"][3] and found["main.fit.nano.nano"][3] and found["child.fit.nano.nano"][3]  # tight frames
    assert not ChronicleStore(tmp_path).records(kinds=("telling",))
    got = digests(found)
    assert got == DAY0, json.dumps({name: {"digest": digest, "items": _shape(found[name])}
                                    for name, digest in got.items() if DAY0.get(name) != digest}, indent=1)
