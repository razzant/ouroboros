"""Words over what I wrote myself (``ouroboros/own_records.py``): my chronicle's records and my knowledge notes.

``chat_history(words=…)`` says them under its messages; ``memory_read(words=…)`` pages the whole list. Pinned here: who
gets neither text nor count, that a gap is never "none", and that a printed count is the list its reader gives.
No test calls a model or the network; every record is invented.
"""
from __future__ import annotations

import ast
import json
import os
import re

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


NO_RECORDS = "my records were not read here, this work has no reader of them"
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
