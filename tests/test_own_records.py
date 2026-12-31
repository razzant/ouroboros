"""Words over what I wrote myself (``ouroboros/own_records.py``): my chronicle's records, my knowledge notes, my Projects'
journals and workpads, and my scratchpad's notes.

``chat_history(words=…)`` says them under its messages; ``memory_read(words=…)`` pages the whole list. Pinned here: who
gets neither text nor count, that a gap is never "none", and that a printed count is the list its reader gives.
No test calls a model or the network; every record is invented.
"""
from __future__ import annotations

import ast
import json
import os
import pathlib
import re
import sqlite3
import threading
from contextlib import closing, contextmanager

import pytest

from ouroboros import dialogue_store, dialogue_words, knowledge, own_records
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.gateway import recall
from ouroboros.tools import chronicle
from ouroboros.tools.chronicle import _memory_mark, _memory_read, page_covers
from ouroboros.tools.control_runtime import _chat_history
from ouroboros.tools.knowledge import _knowledge_read, _knowledge_write
from tests.test_memory_members import addr, chat, ctx_for, write

HEAD = "\n\nIn what I wrote myself:\n"


def said(root, ctx, words, **args) -> tuple[str, list]:
    """``chat_history(words=…)``: its header, and the lines of my own records under the messages."""
    text = str(_chat_history(ctx, words=words, **args))
    mine = text.split(HEAD)[1].split("\n") if HEAD in text else []
    return text.split("\n\n")[0], mine


def listed(ctx, words, **args) -> tuple[str, list]:
    head, window, *lines = _memory_read(ctx, words=words, **args).split("\n")
    return head, [line for line in lines if line]


def shelf_note(root, topic: str, text: str, scope: str = "global"):
    address = knowledge.resolve_knowledge_address(root, topic, scope)
    result = knowledge.write_knowledge_note(address, text)
    assert result.ok, result
    return address


def follow(ctx, line: str) -> str:
    """The answer of the ``memory_read``/``knowledge_read`` call a line prints last."""
    name, args = re.findall(r"(memory_read|knowledge_read)\(([^()]*)\)", line)[-1]
    given = {word.arg: ast.literal_eval(word.value) for word in ast.parse(f"call({args})").body[0].value.keywords}
    return str({"memory_read": _memory_read, "knowledge_read": _knowledge_read}[name](ctx, **given))


def install(root):
    """Two rooms with my tellings, a correction, a released mark, and notes on two shelves, one archived."""
    rows, ctx = chat(root), ctx_for(root)
    dialogue_store.append(root, "chat", {"chat_id": 7, "direction": "in", "ts": "2026-10-03T10:00:00+00:00",
                                         "text": "The lantern order is on its way."})
    page = write(ctx, kind="page", text="I looked at the build.", covers={"from": addr(rows[1]), "to": addr(rows[2])},
                 told=[addr(rows[2])])["node_id"]
    first = write(ctx, kind="note", text="The lantern budget is forty. It was agreed.")["node_id"]
    second = write(ctx, kind="note", text="Lanterns arrive by sea.")["node_id"]
    far = write(ctx, kind="note", room_id="7", text="Lantern order: two boxes, green.")["node_id"]
    fix = write(ctx, kind="correction", target_id=page, text="The build waited for the lantern lamp, not the test.")["node_id"]
    mark = json.loads(_memory_mark(ctx, node_id=first, text="Lantern budget holds until spring."))
    assert mark["ok"], mark
    assert json.loads(_memory_mark(ctx, release_ids=[mark["mark_id"]], reason="Spring came."))["ok"]
    shelf_note(root, "lamps", "---\nsummary: Lamps\n---\n# Lamps\nNothing here.\n\n## Oil\nThe lantern burns oil.\n\n## Glass\nBlue.\n")
    old = knowledge.read_knowledge_note(shelf_note(
        root, "harbour", "---\nsummary: Harbour\n---\n# Harbour\nThe lantern stood at the pier.\n", "project:demo"))
    kept = _knowledge_write(ctx, topic="harbour", scope="project:demo", mode="archive", reason="Its meaning is in lamps.",
                            expected_revision=old.revision)
    assert knowledge.read_knowledge_note(old.address).state == "archived", kept
    return ctx, {"page": page, "first": first, "second": second, "far": far, "fix": fix, "mark": mark["mark_id"]}


def test_everything_i_wrote_with_the_words_is_found_whatever_it_is_now(tmp_path):
    """Another room's telling, a record by its correction, a released mark and an archived note of another Project."""
    ctx, ids = install(tmp_path)
    header, mine = said(tmp_path, ctx, ["lantern"])
    assert "My own records and notes: 5 records in 2 rooms and 2 knowledge notes." in header
    assert len(mine) == 4 and sum("room:7" in line for line in mine) == 1
    main = next(line for line in mine if "room:1" in line)
    assert "5 records" not in main and "4 records" in main and "; all: memory_read(words=['lantern'], room_id='1')" in main
    _head, lines = listed(ctx, ["lantern"], room_id="1")
    text = "\n".join(lines)
    assert len(lines) == 4 and all(ids[name] in text for name in ("page", "first", "second", "mark"))
    assert f"in a correction of it, {ids['fix']}: «The build waited for the lantern lamp" in text
    assert re.search(rf"mark {ids['mark']}, \d{{4}}-\d\d-\d\d, released: «", text)
    oil = next(line for line in mine if "knowledge note lamps" in line)
    assert "«## Oil The lantern burns oil.»" in oil and "(global)" in oil
    opened = follow(ctx, oil)
    assert "The lantern burns oil." in opened and "Blue." not in opened and "Nothing here." not in opened
    pier = next(line for line in mine if "knowledge note harbour" in line)
    assert "(project:demo, archived)" in pier and "stood at the pier" in follow(ctx, pier)
    assert "two boxes, green" in follow(ctx, next(line for line in mine if "room:7" in line))


def test_words_of_a_note_meet_in_one_section_and_a_page_is_found_from_each_room_it_covers(tmp_path):
    ctx, _ids = install(tmp_path)
    assert "My own records and notes: none." in said(tmp_path, ctx, ["lantern blue"])[0]  # two sections of one note
    from tests.test_chronicle_tools import _github_row

    rows = [_github_row("repo.1", "i1", 1, "first issue"), _github_row("repo.1", "i2", 2, "second issue")]
    for row in rows:
        dialogue_store.append(tmp_path, "chat", row)
    one, two = (str(row["chat_id"]) for row in rows)
    page = write(ctx, kind="page", room_id=two, text="Quartz issues were read.",
                 covers={"to": addr(rows[1]), "conversation": True})["node_id"]
    write(ctx, kind="correction", target_id=page, text="One of them was about basalt.")
    for word in ("quartz", "basalt"):  # by its text, and by a correction under it, which names no room of its own
        _head, there = listed(ctx, [word], room_id=one)
        assert len(there) == 1 and f"recorded in room:{two} over rows of this one, page {page}" in there[0]
        assert "recorded in" not in listed(ctx, [word], room_id=two)[1][0]
        assert listed(ctx, [word], room_id="1")[1] == []
    write(ctx, kind="decision", target_id=page, accepted=False, reason="Told anew.")  # it covers what it covered
    for word in ("quartz", "basalt"):
        assert ", withdrawn" in listed(ctx, [word], room_id=one)[1][0]


def _granted(*grants):
    """A Presence ceiling with these tools, each ``(name, its fixed arguments)``."""
    from ouroboros.presence_authority import (PresenceArgumentBinding, PresenceCapabilityCeiling, PresenceToolGrant,
                                              presence_ceiling_payload)

    zero = "0" * 64
    return {"capability_ceiling": presence_ceiling_payload(PresenceCapabilityCeiling(
        skill_name="synthetic-presence", skill_content_hash=zero, profile_fingerprint=zero, state_fingerprint=zero,
        selection_fingerprint=zero, model_slot="main", inline_max_rounds=1, resource_grants=(), digest=zero,
        tool_grants=tuple(PresenceToolGrant(name, tuple(PresenceArgumentBinding((key,), "static", static_value=value)
                                                        for key, value in fixed.items())) for name, fixed in grants)))}


def test_the_door_for_outside_programs_answers_byte_for_byte_as_before(tmp_path):
    chat(tmp_path)
    write(ctx_for(tmp_path), kind="note", text="Another matter.")  # the chronicle is in use
    before = json.dumps(recall.answer(tmp_path, [("words", "build")]))
    write(ctx_for(tmp_path), kind="note", text="SECRETNOTE about the build.")
    shelf_note(tmp_path, "works", "---\nsummary: Works\n---\n# Works\nSECRETSHELF build.\n")
    assert json.dumps(recall.answer(tmp_path, [("words", "build")])) == before


NO_RECORDS = "my records, journals, workpads and scratchpad were not read here, this work has no reader of them"
NO_NOTES = "my knowledge notes were not read here, this work has no reader of them"


@pytest.mark.parametrize("contract, records, notes", [
    ({}, True, True),
    ({"disabled_tools": ["knowledge_read"]}, True, False),
    ({"disabled_tools": ["memory_read"]}, False, True),
    ({"disabled_tools": ["memory_read", "knowledge_read"]}, False, False),
    (_granted(("chat_history", {}), ("memory_read", {}), ("knowledge_read", {})), True, True),
    (_granted(("chat_history", {}), ("memory_read", {"room_id": "7"}), ("knowledge_read", {"topic": "lamps"})), False, False),
    (_granted(("chat_history", {})), False, False),
], ids=["a root", "no notes", "no records", "neither", "a Presence with both", "a Presence bound to one room and note", "a Presence without"])
def test_an_actor_without_the_exact_reader_gets_neither_text_nor_count(tmp_path, contract, records, notes):
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    write(ctx, kind="note", text="SECRETNOTE about the build.")
    shelf_note(tmp_path, "works", "---\nsummary: Works\n---\n# Works\nSECRETSHELF build.\n")
    ctx.task_contract = contract
    text = str(_chat_history(ctx, words=["build"]))
    assert rows[0]["text"] in text  # the messages stand as before
    assert ("SECRETNOTE" in text, "1 record in 1 room" in text) == (records, records)
    assert ("SECRETSHELF" in text, "1 knowledge note" in text) == (notes, notes)
    if not records and not notes:
        assert "My own records and notes: not read here, this work has no reader of them." in text
    else:
        assert (NO_RECORDS in text, NO_NOTES in text) == (not records, not notes)
        header = said(tmp_path, ctx, ["zebra"])[0]  # nothing found in the half that was read is not "none"
        assert ("none in the part that was read" in header) is not (records and notes)
    text = _memory_read(ctx, words=["build"])  # the list itself keeps the same rule
    assert ("SECRETNOTE" in text, "SECRETSHELF" in text) == (records, notes)
    assert (NO_RECORDS in text, NO_NOTES in text) == (not records, not notes)


def test_notes_past_the_count_are_told_of_without_a_reader_of_records(tmp_path):
    ctx = ctx_for(tmp_path)
    for n in range(3):
        shelf_note(tmp_path, f"works{n}", f"---\nsummary: Works\n---\n# Works\nThe build, part {n}.\n")
    ctx.task_contract = {"disabled_tools": ["memory_read"]}
    assert said(tmp_path, ctx, ["build"], count=1)[1][-1] == "- 2 more lines: a larger count shows them"


def test_a_search_beside_messages_waits_for_no_writer_and_writes_nothing(tmp_path, monkeypatch):
    ctx, _ids = install(tmp_path)
    monkeypatch.setattr(ChronicleStore, "_publishing", lambda *_a, **_k: pytest.fail("a lock, a catch-up or a write"))
    assert len(said(tmp_path, ctx, ["lantern"])[1]) == 4
    with ChronicleStore(tmp_path).log_path.open("ab") as stream:  # another writer is between its append and its index
        stream.write(b"\n")
    header, mine = said(tmp_path, ctx, ["lantern"])
    assert "my records were not read (no current chronicle index at hand)" in header and "2 knowledge notes" in header
    assert len(mine) == 2


def test_a_long_publication_is_a_gap_beside_messages_not_a_wait(tmp_path):
    import sqlite3
    import time
    from contextlib import closing

    install(tmp_path)
    with closing(sqlite3.connect(ChronicleStore(tmp_path).index_path, isolation_level=None)) as writer:
        writer.execute("BEGIN EXCLUSIVE")
        begun = time.monotonic()
        found = own_records.find(tmp_path, dialogue_words.parse(["lantern"]))
        assert time.monotonic() - begun < 4 and "my records were not read" in found.gaps[0] and len(found.notes) == 2


@pytest.mark.parametrize("failure", [ValueError, RuntimeError])  # a stored value that does not read; a link to itself
def test_a_failure_of_the_section_never_takes_the_messages(tmp_path, monkeypatch, failure):
    ctx, _ids = install(tmp_path)

    def fails(*_args, **_kw):
        raise failure("unreadable")

    monkeypatch.setattr("ouroboros.own_records._place_lines", fails)
    text = str(_chat_history(ctx, words=["lantern"]))
    assert "The lantern order is on its way." in text and f"not read ({failure.__name__}), unknown here and not none" in text


def test_a_record_filed_under_no_address_is_still_listed(tmp_path):
    ctx, _ids = install(tmp_path)
    write(ctx, kind="note", room_id="--1", text="The marmalade note.")
    assert "no chat of this address, room:--1, 1 record: note" in said(tmp_path, ctx, ["marmalade"])[1][0]


def test_a_lost_stretch_of_the_journal_is_named_and_a_correction_of_it_is_found(tmp_path):
    ctx, _ids = install(tmp_path)
    store = ChronicleStore(tmp_path)
    with store.log_path.open("ab") as stream:
        stream.write(b'{"kind": "transaction", "records": [{"broken\n')
    lost = next(record["id"] for record in store.records(kinds=("gap",)))
    write(ctx, kind="correction", target_id=lost, text="It held the walnut plan.")
    head, lines = listed(ctx, ["walnut"])
    assert "; 1 stretch of my chronicle's journal could not be read" in head and f"gap {lost}" in lines[0]


def test_an_old_projects_copy_of_a_global_note_is_not_shown_under_a_reader_that_opens_another(tmp_path):
    ctx, _ids = install(tmp_path)
    shelf_note(tmp_path, "overview", "---\nsummary: All\n---\n# All\nThe obsidian map, global.\n")
    copy = tmp_path / "projects" / "demo" / "knowledge" / "overview.md"
    copy.write_text("---\nsummary: Old\n---\n# Old\nThe obsidian map, an old copy.\n", encoding="utf-8")
    _header, mine = said(tmp_path, ctx, ["obsidian"])
    assert len(mine) == 1 and "global" in follow(ctx, mine[0])


def test_each_record_says_what_it_is_now(tmp_path):
    from tests.test_memory_members import LIGHT

    ctx, ids = install(tmp_path)
    store, rows = ChronicleStore(tmp_path), [entry.row for entry in dialogue_store.iter_rows(tmp_path, "chat")]
    covers = page_covers(tmp_path, "1", from_addr=addr(rows[3]), to_addr=addr(rows[4]))["covers"]
    draft = store.publish_page(room_id="1", text="A saffron draft.", covers=covers, author=LIGHT)
    assert draft.ok and "a helper's draft, not yet accepted" in listed(ctx, ["saffron"])[1][0]
    write(ctx, kind="decision", target_id=draft.record["id"], accepted=False, reason="No.")
    assert ", withdrawn: «" in listed(ctx, ["saffron"])[1][0]
    write(ctx, kind="decision", target_id=ids["page"], accepted=False, reason="Told anew.")
    assert any(ids["page"] in line and ", withdrawn, in a correction of it" in line for line in listed(ctx, ["lantern"], room_id="1")[1])


def test_the_oldest_first_and_one_room(tmp_path):
    ctx, ids = install(tmp_path)
    newest, oldest = (said(tmp_path, ctx, ["lantern"], room_id="1", order=order)[1] for order in ("newest", "oldest"))
    assert newest == oldest[::-1] and len(newest) == 4 and ids["far"] not in "".join(newest)
    assert ("My own records: 4 records in 1 room; knowledge notes are searched only without room_id." in
            said(tmp_path, ctx, ["lantern"], room_id="1")[0])


def test_what_could_not_be_read_is_a_gap_never_none(tmp_path, monkeypatch):
    chat(tmp_path)
    ctx = ctx_for(tmp_path)
    header, mine = said(tmp_path, ctx, ["lantern"])
    assert ("My own records and notes: none in the part that was read; chronicle not activated: my records are unknown "
            "here, not none.") in header and mine == []
    assert "chronicle not activated" in listed(ctx, ["lantern"])[0]
    assert not ChronicleStore(tmp_path).log_path.exists()  # reading activated nothing

    write(ctx, kind="note", text="The lantern is lit.")
    assert said(tmp_path, ctx, ["lantern"])[1]
    monkeypatch.setattr(ChronicleStore, "_current", lambda self, **_kw: None)  # another writer is ahead of the index
    header, mine = said(tmp_path, ctx, ["lantern"])
    assert "my records were not read (no current chronicle index at hand); memory_read(words=…) reads them" in header
    assert mine == [] and "none in the part that was read" in header
    assert len(listed(ctx, ["lantern"])[1]) == 1  # the list itself brings the index up to date

    shelf_note(tmp_path, "lamps", "---\nsummary: Lamps\n---\n# Lamps\nThe lantern burns oil.\n")
    knowledge.resolve_knowledge_address(tmp_path, "broken").path.write_bytes(b"lantern \xff\xfe")
    header, mine = said(tmp_path, ctx, ["lantern"])
    assert "1 knowledge note; " in header and "1 note was not read" in header and len(mine) == 1


def test_a_count_is_the_list_its_reader_gives_and_the_messages_pages_stay_as_they_were(tmp_path, monkeypatch):
    ctx, _ids = install(tmp_path)
    _header, mine = said(tmp_path, ctx, ["lantern"])
    for line in mine:
        if found := re.search(r"room:(\S+), (\d+) records?: ", line):
            assert len(listed(ctx, ["lantern"], room_id=found.group(1))[1]) == int(found.group(2)), line
    assert said(tmp_path, ctx, ["lantern"], count=1)[1][-1] == "- 3 more lines: memory_read(words=['lantern'])"

    for n in range(3):
        dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "ts": f"2026-10-04T1{n}:00:00+00:00",
                                                 "text": f"lantern message {n}"})
    first = str(_chat_history(ctx, words=["lantern message"], count=2))
    token = re.search(r"snapshot=(\S+)\. ", first).group(1)
    page = str(_chat_history(ctx, words=["lantern message"], count=2, offset=2, snapshot=token))
    write(ctx, kind="note", text="One more lantern message was read.")
    assert f"snapshot={token}. " in str(_chat_history(ctx, words=["lantern message"], count=2))
    assert str(_chat_history(ctx, words=["lantern message"], count=2, offset=2, snapshot=token)) == page
    assert "My own records" not in page  # said once, with the first page

    monkeypatch.setattr(chronicle, "tool_result_limit", lambda _name: 700)
    whole, start = "", 0
    while True:
        head, window, body = _memory_read(ctx, words=["lantern"], start=start).split("\n", 2)
        whole += body
        found = re.search(r"next_start=(\d+) \(newest first\); memory_read\(words=\['lantern'\], start=(\d+)\)", window)
        if found is None:
            break
        start = int(found.group(1))
    monkeypatch.undo()
    assert whole == _memory_read(ctx, words=["lantern"]).split("\n", 2)[2]


def test_dates_keep_what_was_written_then_or_stands_over_rows_of_then(tmp_path):
    """The bound tests a record's own time or the time of the rows under it; what it leaves out is counted."""
    ctx, ids = install(tmp_path)
    for first, last in (("00:00:00", "01:00:00"), ("00:00:01.200", "00:00:01.800")):  # around its rows, and between two of them
        header, mine = said(tmp_path, ctx, ["looked build"], date_from=f"2026-10-01T{first}Z", date_to=f"2026-10-01T{last}Z")
        assert "1 record in 1 room" in header and ids["page"] in mine[0]  # written today over rows of then
    header, mine = said(tmp_path, ctx, ["lantern"], date_from="2026-10-01T00:00:00Z", date_to="2026-10-01T01:00:00Z")
    assert sum(ids["page"] in line for line in mine) == 1 and not any(ids["first"] in line for line in mine)  # by its correction
    assert "1 record in 1 room in these dates, 4 at other times and 2 knowledge notes as they read now." in header and "at any date" not in "".join(mine)
    old = knowledge.resolve_knowledge_address(tmp_path, "lamps").path
    os.utime(old, (1_700_000_000, 1_700_000_000))  # last written before the dates begin
    header, mine = said(tmp_path, ctx, ["lantern"], date_from="2026-10-01T00:00:00Z")
    assert not any("note lamps" in line for line in mine) and "1 knowledge note as they read now, 1 last written before these dates" in header
    assert any("; at any date: memory_read(words=['lantern'], room_id='1')" in line for line in mine)


@pytest.mark.parametrize("filters, named", [({"voice": "owner"}, "voice"), ({"provider": "telegram"}, "a transport or actor filter")])
def test_a_filter_that_names_whose_messages_reads_no_record_of_mine(tmp_path, filters, named):
    ctx, _ids = install(tmp_path)
    header, mine = said(tmp_path, ctx, ["lantern"], **filters)
    assert f"My own records and notes: not searched with {named}." in header and mine == []


def test_a_mark_the_host_placed_is_not_my_word(tmp_path):
    ctx, ids = install(tmp_path)
    placed = ChronicleStore(tmp_path).mark({"node_id": ids["first"]}, "Harpoon settings changed.", {"kind": "host"}, room_id="1")
    assert placed.ok, placed
    assert "My own records and notes: none." in said(tmp_path, ctx, ["harpoon"])[0]


# --- journals, workpads and the scratchpad ------------------------------------------------------------

def actor(root, role: str = "root", project: str = "") -> object:
    ctx = ctx_for(root, "work0001")
    ctx.task_metadata, ctx.project_id = {"delegation_role": role}, project
    return ctx


def open_line(ctx, line: str) -> str:
    """The answer of the call a line prints last, whichever reader it names."""
    from ouroboros.tools.core_file_tools import _read_file
    from ouroboros.tools.project_journal import _journal_read

    name, args = re.findall(r"(memory_read|journal_read|read_file)\(([^()]*)\)", line.split("; all: ")[0])[-1]
    given = {word.arg: ast.literal_eval(word.value) for word in ast.parse(f"call({args})").body[0].value.keywords}
    return str({"memory_read": _memory_read, "journal_read": _journal_read, "read_file": _read_file}[name](ctx, **given))


@pytest.fixture
def files(tmp_path, monkeypatch):
    """Two Projects, one of them without a room, each with a journal and a workpad, and a scratchpad with a folded note."""
    from ouroboros.memory import Memory, scratchpad_block_sha256
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.project_journal import _journal_write, _workpad_write, record_task_finalization

    monkeypatch.setattr("ouroboros.config.DATA_DIR", tmp_path)
    chat(tmp_path)
    room = str(create_project(tmp_path, "atlas", name="Atlas")["chat_id"])
    for pid in ("atlas", "loose"):
        own = actor(tmp_path, project=pid)
        for kind, text in (("checkpoint", f"The juniper crate of {pid} was opened."), ("note", "Nothing more."),
                           ("done", f"The juniper crate of {pid} is empty.")):
            assert _journal_write(own, kind, text).startswith("OK"), text
        record_task_finalization(pid, {"id": "t1", "title": "Juniper by the host", "text": "x", "workspace_root": "/w/juniper"},
                                 kind="done", exec_status="completed")
        _workpad_write(own, f"# Plan of {pid}\n\nCount the boxes.\n\n## Wood\n\nThe juniper smells.\n")
    memory = Memory(drive_root=tmp_path)
    first = memory.append_scratchpad_block("Ask about the juniper oil.")
    memory.append_scratchpad_block("Buy bread.")
    memory.fold_scratchpad_blocks("Oil is settled, the resin waits.", [scratchpad_block_sha256(first)])
    memory.fold_scratchpad_blocks("All settled.", [scratchpad_block_sha256(memory.load_scratchpad_blocks()[0])])
    write(ctx_for(tmp_path), kind="note", text="A juniper note of Main.")
    return tmp_path, room


def test_journals_workpads_and_the_scratchpad_are_found_under_their_place_and_open_by_their_own_reader(files):
    root, room = files
    ctx = actor(root)
    header, mine = said(root, ctx, ["juniper"])
    assert "My own records and notes: 1 record, 4 journal rows, 2 workpads, 1 scratchpad note in 3 rooms." in header, header
    assert len(mine) == 4 and "by the host" not in "".join(mine)  # the host's milestones are not my word
    for place, name in ((room, "Project Atlas"), ("project:loose", "a Project without a room")):
        line = next(line for line in mine if f"room:{place}, 2 journal rows, 1 workpad: " in line)
        assert name in line and f"; all: memory_read(words=['juniper'], room_id='{place}')" in line
        _head, lines = listed(ctx, ["juniper"], room_id=place)
        assert [re.match(r"- (journal row \w+|workpad \w+)", each).group(1) for each in lines] == [
            f"workpad {'atlas' if place == room else 'loose'}", "journal row done", "journal row checkpoint"]
        pad, last, first = (open_line(ctx, each) for each in lines)
        assert "The juniper smells." in pad and "Count the boxes" not in pad and ", as it reads now: «## Wood" in lines[0]
        assert "is empty." in last and "was opened" not in last and "was opened." in first and "returned=1" in first
    note = next(line for line in mine if "my scratchpad, room:scratchpad, 1 scratchpad note" in line)
    assert "Ask about the juniper oil." in open_line(ctx, note)  # folded since, still found
    assert listed(ctx, ["juniper"], room_id="scratchpad")[1] == ["- " + note.split("1 scratchpad note: ")[1]]
    memory_line = listed(ctx, ["resin"])[1][0]  # a fold's own words, folded again since
    assert ", a fold of earlier ones: «" in memory_line and "Oil is settled, the resin waits." in open_line(ctx, memory_line)
    assert "Ask about the juniper oil." not in open_line(ctx, memory_line)  # it opens at the fold, not at what it replaced
    assert [line.split(";")[0] for line in listed(ctx, ["juniper"], room_id="project:atlas")[1]] == [
        line.split(";")[0] for line in listed(ctx, ["juniper"], room_id=room)[1]]  # by the Project's id as by its room
    assert "no Project of this id keeps files here" in listed(ctx, ["juniper"], room_id="project:elsewhere")[0]
    assert said(root, ctx, ["juniper"], room_id="1")[1] and "journal" not in "".join(listed(ctx, ["juniper"], room_id="1")[1])


def test_what_a_line_names_opens_after_more_was_written(files):
    from ouroboros.memory import Memory
    from ouroboros.tools.project_journal import _journal_write, _workpad_write

    root, room = files
    row, pad, note = (listed(actor(root), [words], room_id=where)[1][0] for words, where in (
        ("crate opened", room), ("smells", room), ("juniper oil", "scratchpad")))
    _journal_write(actor(root, project="atlas"), "note", "A later row.")
    _workpad_write(actor(root, project="atlas"), "# Anew\n", mode="overwrite", expected_revision=re.search(r"version='(\w+)'", pad)[1])
    Memory(drive_root=root).append_scratchpad_block("A later note.")
    for line, words in ((row, "crate of atlas was opened."), (pad, "The juniper smells."), (note, "Ask about the juniper oil.")):
        assert words in open_line(actor(root), line)


def test_a_row_of_mine_that_opens_like_the_hosts_is_mine(files):
    from ouroboros.tools.project_journal import _journal_write

    root, room = files
    for text in ("Task finished (my own words): the quince.", "work lives at the quince shed."):
        _journal_write(actor(root, project="atlas"), "note", text)
    assert len(listed(actor(root), ["quince"], room_id=room)[1]) == 2


@pytest.mark.parametrize("role, project, contract, sees, closed", [
    ("root", "", {}, "atlas loose oil", ""),
    ("subagent", "atlas", {}, "atlas", "other Projects' journals, other Projects' workpads, my scratchpad"),
    ("subagent", "", {}, "", "Projects' journals, Projects' workpads, my scratchpad"),
    ("root", "", {"disabled_tools": ["journal_read", "read_file"]}, "", "Projects' journals, my scratchpad"),
    ("root", "", _granted(("chat_history", {}), ("memory_read", {}), ("knowledge_read", {}), ("journal_read", {"project_id": "atlas"})),
     "", "Projects' journals, my scratchpad"),
], ids=["a root", "a helper of one Project", "a helper of none", "a root without two readers", "a Presence bound to one Project"])
def test_each_file_is_read_only_by_who_may_open_it(files, role, project, contract, sees, closed):
    root, _room = files
    ctx = actor(root, role, project)
    ctx.task_contract = contract
    pads = ("workpad atlas," in (both := "".join(listed(ctx, ["smells"])[1])), "workpad loose," in both)
    assert pads == ("Projects' workpads" not in closed or "atlas" in sees, "workpads" not in closed), both
    text = str(_chat_history(ctx, words=["juniper crate", "juniper oil"]))
    for name, words in (("atlas", "crate of atlas"), ("loose", "crate of loose"), ("oil", "juniper oil.")):
        assert (words in text) == (name in sees.split()), (name, text)
    assert (f"not open to this work: {closed}." in text) if closed else "not open" not in text, text


def test_dates_and_damage_in_the_files(files):
    root, room = files
    ctx, pad, journal = actor(root), root / "projects" / "atlas" / "workpad.md", root / "projects" / "loose" / "journal.jsonl"
    header = said(root, ctx, ["juniper"], date_from="2026-10-01T00:00:00Z", date_to="2026-10-02T00:00:00Z")[0]
    assert "2 workpads in 2 rooms in these dates, 6 at other times" in header, header
    os.utime(pad, (1_700_000_000, 1_700_000_000))  # last written before the dates begin
    assert "1 workpad in 1 room in these dates, 7 at other times" in said(root, ctx, ["juniper"], date_from="2026-10-01T00:00:00Z",
                                                                         date_to="2026-10-02T00:00:00Z")[0]
    with journal.open("ab") as stream:
        stream.write(b'{"broken\n')
    pad.write_bytes(b"juniper \xff")
    header, _mine = said(root, ctx, ["juniper"])
    assert "4 journal rows" in header and "; 2 of my journals, workpads and scratchpad were not read whole" in header, header
    assert "none in the part that was read; 1 of my" in listed(ctx, ["zebra"], room_id=room)[0]
    (root / "state" / "projects.json").write_text("{broken", encoding="utf-8")  # no Project's room is known: said, not guessed
    assert "my journals, workpads and scratchpad were not read (" in said(root, ctx, ["juniper"])[0]


# --- a thousand Projects ------------------------------------------------------------------------------

def many_projects(root, count: int) -> None:
    """Projects as a busy install keeps them: a journal, a workpad and a note of each."""
    row = {"ts": "2026-10-02T00:00:00+00:00", "kind": "note", "text": "The juniper of this one."}
    for number in range(count):
        home = root / "projects" / f"many-{number:03d}"
        (home / "knowledge").mkdir(parents=True)
        (home / "journal.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (home / "workpad.md").write_text("# Pad\n\nThe juniper waits.\n", encoding="utf-8")
        (home / "knowledge" / "wood.md").write_text("# Wood\n\nThe juniper smells.\n", encoding="utf-8")


def test_a_search_opens_each_file_once_and_resolves_no_path_anew_for_each(files, monkeypatch):
    """The cost at a number of Projects, not at two: with 1 300 of them the paths alone were 82 000 calls."""
    root, _room = files
    many_projects(root, 60)
    opened, looked, real_open, real_lstat = [], [], pathlib.Path.open, os.lstat
    monkeypatch.setattr(pathlib.Path, "open", lambda path, *args, **kwargs: (
        opened.append(str(path)), real_open(path, *args, **kwargs))[1])
    monkeypatch.setattr(os, "lstat", lambda path, **kwargs: (looked.append(str(path)), real_lstat(path, **kwargs))[1])
    found = own_records.find(root, dialogue_words.parse(["juniper"]), ctx=actor(root))
    assert sum(hit.kind == "journal row" for hit in found.records) == 64 and len(found.notes) == 60 and found.gaps == []
    mine = [path for path in opened if "many-" in path]
    assert len(mine) == len(set(mine)) == 180, mine
    # one walk down to the shelf and a look at the note: twice the depth is already a second resolving of each
    assert len(looked) < 62 * 1.5 * len((root / "projects" / "many-000" / "knowledge").resolve().parts), len(looked)


def test_small_files_are_read_side_by_side_and_told_in_their_order(files, monkeypatch):
    root, _room = files
    many_projects(root, 20)
    begun, together, real = [], threading.Event(), own_records._workpad_hits

    def meeting(*args):  # one after another, the first would wait here for a second that never begins
        begun.append(args)
        if len(begun) > 1:
            together.set()
        return real(*args) if together.wait(30) else ([], 1)

    monkeypatch.setattr(own_records, "_workpad_hits", meeting)
    pads = [hit.ident for hit in own_records._file_hits(actor(root), root, dialogue_words.parse(["juniper"]), "", None, [])[0]
            if hit.kind == "workpad"]
    assert together.is_set() and pads == sorted(pads) and len(pads) == 22


@pytest.mark.parametrize("allowed", [0, 1])
def test_where_no_more_threads_start_the_same_is_read_and_counted_once(files, monkeypatch, allowed):
    root, _room = files
    many_projects(root, 40)
    (root / "projects" / "many-000" / "knowledge" / "bad.md").write_bytes(b"juniper \xff")
    whole, start = own_records.find(root, dialogue_words.parse(["juniper"]), ctx=actor(root)), threading.Thread.start

    def limited(thread):  # each pool numbers its threads from nought
        if int(thread.name.rsplit("_", 1)[1]) >= allowed:
            raise RuntimeError("can't start new thread")
        start(thread)

    monkeypatch.setattr(threading.Thread, "start", limited)
    monkeypatch.setattr(own_records, "_BATCH", 1, raising=False)
    for _ in range(3):
        assert own_records._note_hits(root, dialogue_words.parse(["juniper"]), None, gaps := []) == (whole.notes, 0)
        assert gaps == whole.gaps == ["1 note was not read"]


def test_a_page_of_records_is_handed_over_as_one_row(tmp_path, monkeypatch):
    ctx, _ids = install(tmp_path)
    handed, real = [], own_records._open

    @contextmanager
    def counting(*args, **kwargs):
        with real(*args, **kwargs) as db:
            db.row_factory = lambda _cursor, row: (handed.append(str(row)), row)[1]
            yield db

    monkeypatch.setattr(own_records, "_open", counting)
    hits, _outside, _gaps = own_records._record_hits(tmp_path, dialogue_words.parse(["lantern"]), "", None, False)
    assert len(hits) == 5 and len([row for row in handed if "antern" in row]) == 1, handed


def test_a_span_stored_as_text_reads_as_before(tmp_path):
    """What a record holds under a name the search asks for keeps its old reading: an object, an object written as text, no object."""
    install(tmp_path)
    words, span = dialogue_words.parse(["cinnabar"]), {"start": "2020-01-01T00:00:00Z", "end": "2020-01-03T00:00:00Z"}
    store, then = ChronicleStore(tmp_path), own_records.bound_of({"date_from": "2020-01-02T00:00:00Z", "date_to": "2020-01-02T12:00:00Z"})
    body = {"ts": "2026-10-01T00:00:00Z", "text": "Cinnabar.", "author": {"kind": "helper"}, "metadata": {"candidate": {}}}
    with closing(sqlite3.connect(store.index_path)) as db:
        for number, kept in enumerate((span, json.dumps(span), None)):
            db.execute("INSERT INTO records (id, kind, room, target, body) VALUES (?, 'telling', '1', '', ?)",
                       (f"tel-{number}", json.dumps({**body, "over": {"scope": {"ts_span": kept}}})))
        db.execute("INSERT INTO records (id, kind, room, target, body) VALUES ('odd', 'legacy', '1', '', ?)",
                   (json.dumps({"ts": "2020-01-02T01:00:00Z", "text": {"note": "Киноварь, cinnabar"}}),))
        db.commit()
    hits, outside, _gaps = own_records._record_hits(tmp_path, words, "", then, False)
    assert ([hit.ident for hit in hits], outside, hits[1].state) == (["odd", "tel-1", "tel-0"], 1, "offered, not accepted")
    assert hits[0].said == '{"note":"Киноварь, cinnabar"}'


def test_a_link_leads_out_of_no_shelf(files):
    root, _room = files
    many_projects(root, 1)
    shelf, outside = root / "projects" / "many-000" / "knowledge", root / "outside"
    for folder in (outside / "deep", shelf / " deep"):
        folder.mkdir(parents=True)
        (folder / "secret.md").write_text(f"The juniper of {folder.parent.name}.\n", encoding="utf-8")
    try:
        (shelf / "leak.md").symlink_to(outside / "deep" / "secret.md")
        (shelf / "deep").symlink_to(outside / "deep", target_is_directory=True)
        (shelf / "alias.md").symlink_to(shelf / "wood.md")
    except OSError:
        pytest.skip("no links here")
    # a topic is trimmed: the name of the real folder " deep" would read through the link "deep"
    found = own_records.find(root, dialogue_words.parse(["juniper"]), records=False)
    assert sorted(note.topic for note in found.notes) == ["alias", "wood"] and found.gaps == []
    listed = [row["topic"] for row in knowledge.inventory_knowledge(found.notes[0].address, navigation=True)]
    assert listed == ["alias", "wood"]


def test_what_was_not_listed_is_said_in_the_old_order(files, monkeypatch):
    root, _room = files
    real = knowledge._shelf_addresses

    def broken(address, **kwargs):
        def some():
            yield next(iter(real(address, **kwargs)))
            raise PermissionError("no")
        return some() if address.scope == "global" else real(address, **kwargs)

    for topic in ("a", "b"):
        shelf_note(root, topic, "The juniper on a shelf.\n")
    monkeypatch.setattr(knowledge, "_shelf_addresses", broken)
    monkeypatch.setattr("ouroboros.memory_reader._project_dirs", lambda _root: (_ for _ in ()).throw(PermissionError("no")))
    found = own_records.find(root, dialogue_words.parse(["juniper"]), records=False)
    assert [note.topic for note in found.notes] == ["a"]  # what was met before the listing broke off is kept
    assert found.gaps == ["part of the global shelf was not read", "the shelves of my Projects were not read"]
