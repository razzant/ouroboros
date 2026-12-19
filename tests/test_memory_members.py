"""``memory_read(members=true)``: descent through my own tellings by the relations the chronicle records.

A room lists its acting tellings in publication order, then its untold rows as the maximal runs of the store's one
open-row set (``memory_inventory.open_room_rows``) in the room's reading order; a page seals rows and notes, a part
folds members, an account cites source versions, a selection replaces records, a legacy section retells a range of
its room. Each line carries the lead or the labelled opening, the author kind as stored, period, counts and readers.
The read never activates the chronicle: before activation a room names "chronicle not activated". No address is an
argument error, the answer pages by the tool's own bound, and deeper stored levels join an answer only whole.
No test calls a model or the network.
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re

import pytest

from ouroboros import chat_chain, dialogue_store, memory_inventory, tool_call_log as calls
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.memory_members import NO_LEAD, NOT_ACTIVATED
from ouroboros.tools import chronicle
from ouroboros.tools.chronicle import _chronicle_write, _memory_read, page_covers
from ouroboros.tools.registry import ToolContext
from tests import _memory_inventory_shared as shared
from tests._chronicle_pages import read_everything

LIGHT = {"kind": "helper", "writer": "fallback_page", "route": {"model": "configured-light"},
         "attribution": "helper draft, not lived"}


def ctx_for(root: pathlib.Path, task_id: str = "root0001") -> ToolContext:
    # The read floor is not these tests' subject: their integrating mind read what it writes over.
    return read_everything(ToolContext(repo_dir=root, drive_root=root, task_id=task_id, current_chat_id=1))


def ts(n: int) -> str:
    return f"2026-10-01T00:{n // 60 % 60:02d}:{n % 60:02d}+00:00"


def addr(row) -> str:
    return chat_chain.format_address(chat_chain.row_address(row))


def write(ctx, **args) -> dict:
    reply = json.loads(_chronicle_write(ctx, **args))
    assert reply["ok"], reply
    return reply


def snapshot(root: pathlib.Path) -> dict:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file()}


def chat(root: pathlib.Path) -> list:
    """Five rows of Main: my human asks, I answer, twice, and my human thanks."""
    said = [("in", "Please look at the build."), ("out", "The build is red. The test is flaky."),
            ("in", "Fix it then."), ("out", "Fixed."), ("in", "Thanks.")]
    rows = [{"chat_id": 1, "direction": d, "ts": ts(i), "text": t, **({"task_id": "taskA001"} if d == "out" else {})}
            for i, (d, t) in enumerate(said)]
    for row in rows:
        dialogue_store.append(root, "chat", row)
    return rows


def listed(text: str) -> list:
    """The answer's listed lines, without its header, its window line or any context level."""
    body = text.split("\n")[2:]
    level = next((i for i, line in enumerate(body) if line.startswith("context, level")), len(body))
    return body[:level]


def members(ctx, **args) -> str:
    return _memory_read(ctx, members=True, **args)


def install(root: pathlib.Path):
    """A page with its lead over rows 1-2 (the lead rule recorded), then a note written without it."""
    rows, ctx = chat(root), ctx_for(root)
    with calls.invocation_scope({"chronicle_lead_rule": 1}):
        page = write(ctx, kind="page", text="I found the build red. Then I fixed it.",
                     covers={"from": addr(rows[1]), "to": addr(rows[2])})
    note = write(ctx, kind="note", text="Remember the flaky test. Its name is in the log.")
    return ctx, rows, page["node_id"], note["node_id"]


# --- the room ---------------------------------------------------------------------------------------

def test_a_room_lists_its_tellings_in_publication_order_then_its_untold_rows_as_runs(tmp_path):
    ctx, rows, page, note = install(tmp_path)
    text = members(ctx, room_id="1")
    head = text.split("\n")[0]
    assert head.startswith("members of room:1: its acting tellings in publication order, then its untold rows")
    assert "untold rows: 3 in 2 runs" in head
    lines = listed(text)
    assert [line.split(" ", 3)[1:3] for line in lines] == [["page", page], ["note", note], ["untold", "rows"],
                                                          ["untold", "rows"]]
    # The page's delivered lead stands without a label; the note's first sentence is labelled as an opening.
    assert "«I found the build red.»;" in lines[0] and NO_LEAD not in lines[0]
    assert f"«Remember the flaky test.»{NO_LEAD};" in lines[1]
    assert "by mind (root, task root0001)" in lines[0] and "seals 2 rows" in lines[0]
    assert f"memory_read(node_id='{page}'); under it: memory_read(members=true, node_id='{page}')" in lines[0]
    assert "under it" not in lines[1]  # a note folds nothing and seals nothing
    # Row 0 alone, then rows 3-4: the page's sealed rows 1-2 break the run in the room's reading order.
    assert "1 row, " in lines[2] and f"from {addr(rows[0])} to {addr(rows[0])} in reading order" in lines[2]
    assert "2 rows, " in lines[3] and f"from {addr(rows[3])} to {addr(rows[4])} in reading order" in lines[3]
    assert f"memory_read(room_id='1', rows=true, from='{addr(rows[3])}', to='{addr(rows[4])}')" in lines[3]
    assert "speakers: " in lines[3] and "2026-10-01 00:00Z → 2026-10-01 00:00Z" in lines[3]


def test_untold_rows_are_the_one_open_row_computation(tmp_path, monkeypatch):
    """The runs are collected by ``memory_inventory.open_room_rows`` from its own one read, never computed a second
    way: what it collects is what the room lists, so a narrower collection narrows the runs."""
    ctx, rows, _page, _note = install(tmp_path)
    assert "untold rows: 3 in 2 runs" in members(ctx, room_id="1").split("\n")[0]
    runs: list = []
    assert [entry[0] for run in (memory_inventory.open_room_rows(tmp_path, "1", runs=runs),) for entry in run] == [
        entry[0] for run in runs for entry in run]  # the open set and its runs: the same rows, one read
    assert [len(run) for run in runs] == [1, 2]
    real = memory_inventory.open_room_rows

    def narrow(root, room, gaps=None, *, runs=None, every=None):
        found: list = []
        kept = real(root, room, gaps, runs=found, every=every)
        if runs is not None:
            runs.append(found[0][:1])
        return kept[:1]

    monkeypatch.setattr(memory_inventory, "open_room_rows", narrow)
    text = members(ctx, room_id="1")
    assert "untold rows: 1 in 1 run" in text.split("\n")[0]
    assert [line for line in listed(text) if line.startswith("- untold")] == [
        line for line in listed(text) if f"from {addr(rows[0])} to {addr(rows[0])}" in line]


def test_a_run_edge_sharing_its_time_with_a_captured_row_reads_no_positions(tmp_path, monkeypatch):
    """Two different rows written at one time, then a third, all untold: one run whose ends are the first and the
    third. The room's read holds every row of the first's key, so its reader names it from that one key read, never
    reading the key's positions as if another row of it were unknown; the line reads as before."""
    from ouroboros import dialogue_positions

    ctx = ctx_for(tmp_path)
    rows = [{"chat_id": 1, "direction": "in", "ts": ts(t), "text": text}
            for t, text in ((0, "Same time, first."), (0, "Same time, second."), (1, "Later."))]
    for row in rows:
        dialogue_store.append(tmp_path, "chat", row)
    write(ctx, kind="note", text="A note that activates the chronicle.")
    real, choose, asked = dialogue_positions.ordinals_of, chat_chain.first_copies, []

    def first_copies(*args, **kw):  # the positions it reads while it chooses: a contested key's
        with monkeypatch.context() as inner:
            inner.setattr(dialogue_positions, "ordinals_of", lambda *got, **more: asked.append(got) or real(*got, **more))
            return choose(*args, **kw)

    monkeypatch.setattr(chat_chain, "first_copies", first_copies)
    text = members(ctx, room_id="1")
    assert "untold rows: 3 in 1 run" in text.split("\n")[0]
    assert f"memory_read(room_id='1', rows=true, from='{addr(rows[0])}', to='{addr(rows[2])}')" in text
    assert asked == []


def test_before_activation_a_room_names_the_gap_and_the_read_activates_nothing(tmp_path, monkeypatch):
    """The path is passive: it never imports the legacy memory, while every other memory_read does first."""
    from ouroboros import chronicle_import

    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    before = snapshot(tmp_path)

    def refuse(*_args, **_kwargs):
        raise AssertionError("the chronicle was activated")

    monkeypatch.setattr(chronicle_import, "ensure_activated", refuse)
    text = members(ctx, room_id="1")
    assert text.split("\n")[0] == (f"members of room:1; {NOT_ACTIVATED}: the one-time legacy import has not run, so this "
                                   "room's tellings and untold rows are unknown here, not none; a memory_read of a room or a "
                                   "record, or any chronicle_write, activates it")
    assert "untold rows: none" not in text and listed(text) == [""]
    assert NOT_ACTIVATED in members(ctx, node_id="anything").split("\n")[0]
    assert snapshot(tmp_path) == before and not (tmp_path / "memory" / "chronicle").exists()
    with pytest.raises(AssertionError, match="activated"):  # the room's records read activates first
        _memory_read(ctx, room_id="1")
    monkeypatch.undo()
    write(ctx, kind="note", text="Now active.")
    text = members(ctx, room_id="1")
    assert NOT_ACTIVATED not in text and "untold rows: 5 in 1 run" in text.split("\n")[0]
    assert f"from {addr(rows[0])} to {addr(rows[4])}" in listed(text)[-1]


def test_the_chronicle_is_read_once_for_the_whole_answer(tmp_path, monkeypatch):
    """Chronicle state is read in batch: the index opens as often for a room of six tellings as for one of two."""
    ctx, rows, _page, _note = install(tmp_path)
    opened = []
    original = ChronicleStore._index

    def counted(store):
        opened.append(1)
        return original(store)

    monkeypatch.setattr(ChronicleStore, "_index", counted)
    members(ctx, room_id="1")
    two = len(opened)
    monkeypatch.setattr(ChronicleStore, "_index", original)
    for n in range(4):
        write(ctx, kind="note", text=f"Note {n}.")
    monkeypatch.setattr(ChronicleStore, "_index", counted)
    opened.clear()
    assert len(listed(members(ctx, room_id="1"))) == 8
    assert len(opened) == two


# --- each relation by its own name ------------------------------------------------------------------

def test_a_page_seals_rows_and_notes_and_a_part_folds_members(tmp_path):
    ctx, rows, page, note = install(tmp_path)
    sealer = write(ctx, kind="page", text="The note is kept here.", covers={"note_ids": [note]})["node_id"]
    head = ChronicleStore(tmp_path).room_head("1")
    part = write(ctx, kind="part", text="The build arc settled.", member_ids=[page], expected_sequence=head)["node_id"]
    text = members(ctx, node_id=page)
    assert text.split("\n")[0] == (f"members of page {page} (room:1): it seals rows (room:1 2 recorded, 2 found, 0 "
                                   "missing) and 0 notes: the rows as runs in each sealed room's reading order, then the notes")
    assert listed(text)[0].startswith("- sealed rows of room:1: 2 rows, ") and \
        f"from {addr(rows[1])} to {addr(rows[2])}" in listed(text)[0]
    notes = members(ctx, node_id=sealer)
    assert "it seals rows (none recorded) and 1 note" in notes.split("\n")[0]
    assert listed(notes)[0].startswith(f"- note {note} [")
    folded = members(ctx, node_id=part)
    assert folded.split("\n")[0] == f"members of part {part} (room:1): it folds 1 record, in its recorded order"
    assert listed(folded)[0].startswith(f"- page {page} [") and f"folded into part {part}" in listed(folded)[0]
    room = listed(members(ctx, room_id="1"))
    assert any(line.startswith(f"- part {part} [") and "folds 1 record" in line for line in room)
    # A note folds and seals nothing: its rung says so instead of inventing a member.
    assert members(ctx, node_id=note).split("\n")[0].startswith(
        f"members of note {note} (room:1): nothing stands under a note in the chronicle's relations")


def test_an_account_cites_versions_and_a_selection_replaces(tmp_path):
    ctx, _rows, page, note = install(tmp_path)
    account = write(ctx, kind="account", text="Across the build work I learned to rerun flaky tests.",
                    sources=[page, note])["node_id"]
    fix = write(ctx, kind="correction", target_id=page, text="The red was a flaky test, not my code.")["node_id"]
    chosen = write(ctx, kind="selection", target_id=account, replaces=[page], reason="told through it")["node_id"]
    cited = members(ctx, node_id=account)
    assert cited.split("\n")[0] == (f"members of account {account} (room:1): it cites 2 source versions, in its "
                                    "recorded order; nothing sealed or folded")
    first = listed(cited)[0]
    assert first.startswith(f"- page {page} [") and f"cites revision {page}" in first
    assert f"later corrections not in this account: {fix}" in first
    assert f"memory_read(node_id='{page}', revision='{page}')" in first
    replaced = members(ctx, node_id=chosen)
    assert "it 1 record" not in replaced and f"it replaces 1 record: it shows account {account}" in replaced
    assert f"told in my story by account {account}" in listed(replaced)[0]
    room = "\n".join(listed(members(ctx, room_id="1")))
    assert f"shown by selection {chosen} (memory_read(members=true, node_id='{chosen}'))" in room
    assert f"1 correction under it (revision {fix})" in room


def test_drafts_and_withdrawals_are_shown_as_what_they_are(tmp_path):
    ctx, rows, page, _note = install(tmp_path)
    store = ChronicleStore(tmp_path)
    covers = page_covers(tmp_path, "1", from_addr=addr(rows[3]), to_addr=addr(rows[4]))["covers"]
    draft = store.publish_page(room_id="1", text="A helper's retelling of the fix.", covers=covers, author=LIGHT)
    assert draft.ok
    line = next(line for line in listed(members(ctx, room_id="1")) if draft.record["id"] in line.split(" ")[2])
    assert "draft by Light, not yet accepted" in line and "by helper (" in line
    write(ctx, kind="decision", target_id=page, accepted=False, reason="I tell it anew")
    text = members(ctx, room_id="1")
    assert "1 withdrawn or candidate record of this room listed after the acting ones" in text.split("\n")[0]
    gone = [line for line in listed(text) if line.startswith(f"- page {page} ")]
    assert len(gone) == 1 and "; withdrawn;" in gone[0]  # paged after the acting records, named as what it is
    assert listed(text).index(gone[0]) > listed(text).index(line)
    assert members(ctx, node_id=page).split("\n")[0].startswith(f"members of page {page} (room:1), withdrawn: it "
                                                                "formerly sealed rows (room:1 2 recorded, 2 found")
    assert "untold rows: 3 in 1 run" in text.split("\n")[0]  # its rows reopen: 0-2 now one run before the draft's


def test_a_legacy_section_retells_a_positional_range_of_its_room(tmp_path):
    shared.world(tmp_path)
    ctx = ctx_for(tmp_path)
    room = listed(members(ctx, room_id="1"))
    legacy = [line for line in room if line.startswith("- legacy ")]
    assert legacy and all("by legacy_helper (" in line and NO_LEAD in line for line in legacy)
    assert "retells positions 0–6" in legacy[0]
    ident = legacy[0].split(" ")[2]
    text = members(ctx, node_id=ident)
    assert text.split("\n")[0] == f"members of legacy {ident} (room:1): it retells positions 0–6 of the chat stream"
    assert re.fullmatch(r"- range: positions 0–6; 4 rows of room:1 in it, 4 not sealed by a page; "
                        r"memory_read\(room_id='1', rows=true, from='row:1@\S+', to='row:\S+'\)", listed(text)[0])
    assert members(ctx, room_id="legacy").split("\n")[0].endswith("the legacy room names no chat, so no row stands in it")


def test_a_legacy_range_ending_at_a_later_copy_of_its_first_row_reads_the_rows_between(tmp_path):
    """The old memory's one block retells X, A, B and X again (one row stored twice). Its exact window ends at the
    later copy, whose row address reads the first X back: the range's reader names that edge by its ``copy:`` and
    reads A and B between, never X alone; its first edge, a first copy, keeps its row address."""
    from ouroboros.utils import jsonl_generation_signature
    from tests._dialogue import import_all

    shared.projects(tmp_path)
    opening, alpha, bravo = (shared.msg(f"2026-09-01T00:0{n}:00+00:00", text, client_message_id=key) for n, text, key in
                             ((0, "XRAY the shared opening", "x"), (1, "ALPHA between", "a"), (2, "BRAVO between", "b")))
    shared.append(tmp_path / "archive" / shared.ARCHIVE_ONE, opening, alpha)
    shared.append(tmp_path / "archive" / shared.ARCHIVE_TWO, bravo, opening)
    memory = tmp_path / "memory"
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "dialogue_blocks.json").write_text(json.dumps([
        {"ts": "2026-09-02T01:00:00+00:00", "type": "summary", "range": "2026-09-01 00:00 - 00:02",
         "message_count": 4, "content": "### Block zero",
         "rooms": [{"room_id": "1", "label": "Main", "message_count": 4, "content": "Main opened twice."}]}]),
        encoding="utf-8")
    (memory / "dialogue_meta.json").write_text(json.dumps(
        {"chat_log_signature": jsonl_generation_signature(tmp_path / "archive" / shared.ARCHIVE_TWO),
         "last_consolidated_offset": 2}), encoding="utf-8")
    import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    rows = list(chat_chain.iter_room_rows(tmp_path, "1"))
    assert [pos for _address, _row, pos in rows] == [0, 1, 2, 3] and rows[0][0]["row_sha256"] == rows[3][0]["row_sha256"]
    ctx = ctx_for(tmp_path)
    [ident] = [line.split(" ")[2] for line in listed(members(ctx, room_id="1")) if line.startswith("- legacy ")]
    answer = members(ctx, node_id=ident)
    assert len(listed(answer)) == 1, answer
    [line] = listed(answer)
    copy = f"copy:3#{rows[3][0]['row_sha256']}"
    reader = f"memory_read(room_id='1', rows=true, from='{addr(opening)}', to='{copy}')"
    assert line.startswith("- range: positions 0–4; ") and line.endswith(reader), answer
    text = _memory_read(ctx, room_id="1", rows=True, **{"from": addr(opening), "to": copy})
    assert "ALPHA between" in text and "BRAVO between" in text and text.count("XRAY the shared opening") == 2
    node = _memory_read(ctx, node_id=ident)  # the node points to that reader, never prints the window's X..X
    assert f"rows: memory_read(members=true, node_id='{ident}')" in node and "rows: memory_read(rows=true" not in node


def test_a_legacy_section_reads_its_own_rooms_rows_where_another_room_holds_the_window_edges(tmp_path):
    """One block over [X0 in beta, ALPHA in Main] and [BRAVO in Main, X3 in beta] (X stored twice) retells Main and
    beta under the one stored window [0, 4), whose endpoints are beta's X. Each section's reader is chosen from its
    own room's rows there: Main's reads ALPHA and BRAVO, beta's reads X from its first copy to the later one by its
    ``copy:``; the node points to them."""
    from ouroboros.utils import jsonl_generation_signature
    from tests._dialogue import import_all

    beta = shared.projects(tmp_path)["beta"]
    opening = shared.msg("2026-09-01T00:00:00+00:00", "XRAY in beta", chat_id=beta, client_message_id="x")
    alpha, bravo = (shared.msg(f"2026-09-01T00:0{n}:00+00:00", f"{text} in Main", client_message_id=text)
                    for n, text in ((1, "ALPHA"), (2, "BRAVO")))
    shared.append(tmp_path / "archive" / shared.ARCHIVE_ONE, opening, alpha)
    shared.append(tmp_path / "archive" / shared.ARCHIVE_TWO, bravo, opening)
    (tmp_path / "memory").mkdir(parents=True, exist_ok=True)
    (tmp_path / "memory" / "dialogue_blocks.json").write_text(json.dumps([
        {"ts": "2026-09-02T01:00:00+00:00", "type": "summary", "range": "2026-09-01 00:00 - 00:02",
         "message_count": 4, "content": "### Block zero",
         "rooms": [{"room_id": "1", "label": "Main", "message_count": 2, "content": "Main between."},
                   {"room_id": str(beta), "label": "Beta", "message_count": 2, "content": "Beta opened twice."}]}]),
        encoding="utf-8")
    (tmp_path / "memory" / "dialogue_meta.json").write_text(json.dumps(
        {"chat_log_signature": jsonl_generation_signature(tmp_path / "archive" / shared.ARCHIVE_TWO),
         "last_consolidated_offset": 2}), encoding="utf-8")
    import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    ctx, copy = ctx_for(tmp_path), f"copy:3#{chat_chain.source_row_id(opening)}"
    for room, start, end, words, other in (("1", addr(alpha), addr(bravo), ["ALPHA in Main", "BRAVO in Main"], "XRAY"),
                                           (str(beta), addr(opening), copy, ["XRAY in beta"] * 2, "in Main")):
        [ident] = [line.split(" ")[2] for line in listed(members(ctx, room_id=room)) if line.startswith("- legacy ")]
        [line] = listed(members(ctx, node_id=ident))
        assert line.startswith("- range: positions 0–4; ") and line.endswith(
            f"memory_read(room_id='{room}', rows=true, from='{start}', to='{end}')"), line
        text = _memory_read(ctx, room_id=room, rows=True, **{"from": start, "to": end})
        assert all(text.count(said) == words.count(said) for said in words) and other not in text, text
        assert f"rows: memory_read(members=true, node_id='{ident}')" in _memory_read(ctx, node_id=ident)


@pytest.mark.parametrize("gapped", [False, True])
def test_a_legacy_range_names_its_readers_as_a_rooms_runs_do(tmp_path, monkeypatch, gapped):
    """One block retells A, B, C and D, the last two said in the same minute. Its range's edges come with the rows of
    their keys the window read holds, so a key it holds whole answers from its one key read (no position, no body);
    a window read that names a gap (``gapped``) may lack a row between two it holds, so each row is its own reader."""
    from ouroboros import dialogue_positions
    from ouroboros.room_appearances import APPEARANCES_DERIVING, GAP_DETAILS
    from ouroboros.utils import jsonl_generation_signature
    from tests._dialogue import import_all

    shared.projects(tmp_path)
    said = [shared.msg(f"2026-09-01T00:0{minute}:00+00:00", f"{word} retold", client_message_id=word)
            for minute, word in ((0, "ALPHA"), (1, "BRAVO"), (2, "CHARLIE"), (2, "DELTA"))]
    shared.append(tmp_path / "archive" / shared.ARCHIVE_ONE, *said[:2])
    shared.append(tmp_path / "archive" / shared.ARCHIVE_TWO, *said[2:])
    memory = tmp_path / "memory"
    memory.mkdir(parents=True, exist_ok=True)
    (memory / "dialogue_blocks.json").write_text(json.dumps([
        {"ts": "2026-09-02T01:00:00+00:00", "type": "summary", "range": "2026-09-01 00:00 - 00:02",
         "message_count": 4, "content": "### Block zero",
         "rooms": [{"room_id": "1", "label": "Main", "message_count": 4, "content": "Main said four things."}]}]),
        encoding="utf-8")
    (memory / "dialogue_meta.json").write_text(json.dumps(
        {"chat_log_signature": jsonl_generation_signature(tmp_path / "archive" / shared.ARCHIVE_TWO),
         "last_consolidated_offset": 2}), encoding="utf-8")
    import_all(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    assert [pos for _address, _row, pos in chat_chain.iter_room_rows(tmp_path, "1")] == [0, 1, 2, 3]
    ctx = ctx_for(tmp_path)
    [ident] = [line.split(" ")[2] for line in listed(members(ctx, room_id="1")) if line.startswith("- legacy ")]
    if gapped:
        window = memory_inventory._room_entries

        def gapped_window(root, store, room, pos_range=None, gaps=None, **kwargs):
            stored = window(root, store, room, pos_range, gaps, **kwargs)
            if gaps is not None:  # the read of the range's window names a gap
                gaps.add(APPEARANCES_DERIVING)
            return stored

        monkeypatch.setattr(memory_inventory, "_room_entries", gapped_window)
    reads, inside, real = {"positions": [], "bodies": []}, [], chat_chain.first_copies

    def first_copies(*args, **kwargs):
        inside.append(True)
        try:
            return real(*args, **kwargs)
        finally:
            inside.pop()

    def counted(name, read):
        def counting(root, stream, wanted):
            wanted = list(wanted)
            reads[name] += wanted if inside else []
            return read(root, stream, wanted)
        return counting

    monkeypatch.setattr(chat_chain, "first_copies", first_copies)
    monkeypatch.setattr(dialogue_positions, "ordinals_of", counted("positions", dialogue_positions.ordinals_of))
    monkeypatch.setattr(dialogue_store, "rows_at", counted("bodies", dialogue_store.rows_at))
    [line] = listed(members(ctx, node_id=ident))
    ends = [(row, row) for row in said] if gapped else [(said[0], said[-1])]
    expected = [f"memory_read(room_id='1', rows=true, from='{addr(a)}', to='{addr(b)}')" for a, b in ends]
    expected += [f"incomplete: {GAP_DETAILS[APPEARANCES_DERIVING]}"] if gapped else []
    assert line.startswith("- range: positions 0–4; ") and line.split("; ")[2:] == expected, line
    assert reads == {"positions": [], "bodies": []}, reads


# --- arguments, paging and context levels -----------------------------------------------------------

def test_no_address_and_other_modes_are_argument_errors(tmp_path):
    ctx, _rows, page, _note = install(tmp_path)
    for args in ({}, {"room_id": "1", "node_id": page}, {"room_id": "*"}, {"room_id": "Main"},
                 {"room_id": "1", "rows": True}, {"node_id": page, "revision": page}, {"room_id": "1", "after_seq": 2},
                 {"room_id": "1", "story": True}, {"room_id": "1", "from": "row:1@x#abc"}):
        assert "TOOL_ARG_ERROR" in members(ctx, **args), args
    assert "TOOL_ARG_ERROR" in _memory_read(ctx, room_id="1", words=["build"])  # words filter a members listing
    for args in ({"room_id": "1"}, {"node_id": page}, {"room_id": "1", "start": 3}):
        assert "TOOL_ARG_ERROR" not in members(ctx, **args), args


def test_the_answer_pages_by_the_tools_own_bound(tmp_path, monkeypatch):
    ctx, _rows, _page, _note = install(tmp_path)
    for n in range(12):
        write(ctx, kind="note", text=f"Note number {n} keeps one fact. More.")
    whole = members(ctx, room_id="1")
    document = "\n".join(whole.split("\n")[2:])
    monkeypatch.setattr(chronicle, "tool_result_limit", lambda _name: 900)
    seen, start = "", 0
    while True:
        page = members(ctx, room_id="1", start=start)
        assert len(page) <= 900 and page.split("\n")[0] == whole.split("\n")[0]
        window = page.split("\n", 2)
        seen += window[2]
        found = re.search(r"next_start=(\d+) \(listed order\); memory_read\(members=true, room_id='1', start=(\d+)\)",
                          window[1])
        if found is None:
            assert window[1].endswith("complete")
            break
        assert found.group(1) == found.group(2)
        start = int(found.group(1))
    # Paged, the level-1 list does not fit one page, so no context level joins it: the same document page by page.
    assert seen == document.split("\ncontext, level")[0]


def test_deeper_levels_join_only_whole_and_labelled_as_context(tmp_path, monkeypatch):
    ctx, _rows, page, _note = install(tmp_path)
    head = ChronicleStore(tmp_path).room_head("1")
    part = write(ctx, kind="part", text="The build arc settled.", member_ids=[page], expected_sequence=head)["node_id"]
    text = members(ctx, node_id=part)
    assert "\ncontext, level 2: what stands under the entries above, added whole because the page bound fits it" in text
    assert f"\nunder page {page}:\n  - sealed rows of room:1: 2 rows" in text
    level_one = text.split("\ncontext, level")[0]
    monkeypatch.setattr(chronicle, "tool_result_limit", lambda _name: len(level_one) + 120)
    narrow = members(ctx, node_id=part)
    assert "context, level" not in narrow and narrow.split("\n")[1].endswith("complete")
    assert listed(narrow) == listed(text)


def test_the_schema_carries_members_and_words_and_its_lead_names_them():
    """Where field prose does not arrive (the custom route) the lead alone says how to descend; Nano's standing set
    stays inside its budget with both (tests/test_nano_tool_policy.py)."""
    schema = next(entry.schema for entry in chronicle.chronicle_tools() if entry.name == "memory_read")
    properties = schema["parameters"]["properties"]
    assert properties["members"] == {"type": "boolean", "description": "true: list what stands under room_id or node_id."}
    assert properties["words"]["type"] == "array" and properties["words"]["items"] == {"type": "string"}
    assert properties["words"]["description"] == ("members: keep records whose own text or one correction matches an "
                                                  "item (word prefixes, any order; quotes exact).")
    assert ("members=true with room_id lists the room's tellings in publication order, then its untold rows as runs; "
            "with node_id, what that record seals, folds, cites, replaces or retells. Each record line shows its "
            "opening and readers. words keeps records whose own text or one correction matches; runs of rows are not filtered."
            ) in schema["description"]
    assert "members=true" in _memory_read(ctx_for(pathlib.Path("/nonexistent")), node_id="x", rows=True)


def test_words_drop_non_matching_listed_lines_over_the_whole_list_before_paging(tmp_path, monkeypatch):
    """The shared predicate (``dialogue_words``) keeps the matching lines of the listed set; the filter runs over every
    immediate entry first, so a smaller page never changes which entries match, and no context level joins."""
    ctx, _rows, page, note = install(tmp_path)
    for n in range(10):
        write(ctx, kind="note", text=f"Flaky runner number {n} failed again. More.")
    whole = members(ctx, room_id="1")
    assert len(listed(whole)) == 14  # page, 11 notes, two untold runs
    text = members(ctx, room_id="1", words=["flak"])
    assert ("; words: 11 of 12 listed records match in their own text or one correction (applied before paging); "
            "runs of rows are not filtered") in text.split("\n")[0] and "flak" not in text.split("\n")[0]
    lines = listed(text)
    assert [line.split(" ")[1] for line in lines[:-1]] == ["note"] * 11 and "context, level" not in text
    # The runs' rows were not read, so they are not called non-matching: one line names their word search.
    assert lines[-1] == ("- untold rows of room:1: 3 rows in 2 runs, not filtered by words here (this listing reads no "
                         "row's words); a word search of room:1 over their period, which also returns told rows of "
                         "that period: chat_history(words=['flak'], room_id='1', date_from='2026-10-01T00:00:00+00:00', "
                         "date_to='2026-10-01T00:00:04+00:00'); the unfiltered listing prints each run's exact readers")
    both = members(ctx, room_id="1", words=["build red", "flaky test"])
    assert [line.split(" ", 3)[2] for line in listed(both)[:2]] == [page, note]
    assert [line for line in listed(members(ctx, room_id="1", words=["нет такого"])) if "untold" not in line] == []
    monkeypatch.setattr(chronicle, "tool_result_limit", lambda _name: 700)
    seen, start = "", 0
    while True:
        window = members(ctx, room_id="1", words=["flak"], start=start).split("\n", 2)
        assert window[0] == text.split("\n")[0]
        seen += window[2]
        found = re.search(r"next_start=(\d+) \(listed order\); memory_read\(members=true, room_id='1', "
                          r"words=\['flak'\], start=(\d+)\)", window[1])
        if found is None:
            break
        start = int(found.group(1))
    assert seen == "\n".join(text.split("\n")[2:])
    for bad in (["   "], [], "flaky", [3]):
        assert "TOOL_ARG_ERROR" in members(ctx, room_id="1", words=bad), bad


def test_words_judge_what_a_record_says_never_its_id_facts_or_readers(tmp_path):
    """A word found only in reader syntax, an id or a byline matches nothing; a word in the body or in a correction
    standing under the record, though not in its printed opening, keeps the line with an excerpt showing why."""
    ctx, _rows, page, note = install(tmp_path)
    for words in (["members"], ["memory_read"], [page[:8]], ["mind"], ["seals"], ["node_id"]):
        text = members(ctx, room_id="1", words=words)
        assert ": 0 of 2 listed records match" in text.split("\n")[0], words
        assert not any(line.startswith(("- page", "- note")) for line in listed(text)), words
    body = listed(members(ctx, room_id="1", words=["fixed"]))
    assert body[0].startswith(f"- page {page} [") and body[0].endswith("; excerpt: «I found the build red. Then I fixed it.»")
    assert len([line for line in body if line.startswith(("- page", "- note"))]) == 1
    led = listed(members(ctx, room_id="1", words=["found build"]))[0]  # in the printed opening: no excerpt
    assert led.startswith(f"- page {page} [") and "excerpt" not in led
    write(ctx, kind="correction", target_id=note, text="The runner was the cause, not the test.")
    fixed = listed(members(ctx, room_id="1", words=["runner cause"]))
    assert fixed[0].startswith(f"- note {note} [") and "runner was the cause" in fixed[0]
    assert re.search(r"; excerpt \(correction [0-9a-f]+\): «", fixed[0])  # the excerpt names its correction
    sealed = listed(members(ctx, node_id=page, words=["build"]))
    assert len(sealed) == 1 and sealed[0].startswith("- sealed rows of room:1: 2 rows in 1 run, not filtered by words")
    assert "date_from='2026-10-01T00:00:01+00:00', date_to='2026-10-01T00:00:02+00:00'" in sealed[0]


def test_a_page_recorded_in_another_room_stands_on_the_rung_of_each_room_it_seals(tmp_path):
    """A conversation page is recorded in one room and seals rows of several: each sealed room lists it, saying where
    it is recorded; a room it seals nothing of does not."""
    from tests.test_chronicle_tools import _github_row

    shared.world(tmp_path)
    ctx = ctx_for(tmp_path)
    rows = [_github_row("repo.1", "i1", 1, "first issue"), _github_row("repo.1", "i2", 2, "second issue"),
            _github_row("repo.2", "i9", 3, "another repository")]
    for row in rows:
        dialogue_store.append(tmp_path, "chat", row)
    i1, i2, other = (str(row["chat_id"]) for row in rows)
    page = write(ctx, kind="page", room_id=i2, text="Two issues read; the repository is quiet.",
                 covers={"to": addr(rows[1]), "conversation": True})["node_id"]
    there = [line for line in listed(members(ctx, room_id=i1)) if line.startswith(f"- page {page} [")]
    assert len(there) == 1 and f"[recorded in room:{i2}, seals rows of room:{i1};" in there[0]
    own = [line for line in listed(members(ctx, room_id=i2)) if line.startswith(f"- page {page} [")]
    assert len(own) == 1 and f"[room:{i2};" in own[0]
    assert not any(page in line for line in listed(members(ctx, room_id=other)))
    under = members(ctx, node_id=page)
    assert f"room:{i1} 1 recorded, 1 found, 0 missing" in under.split("\n")[0]
    assert f"room:{i2} 1 recorded, 1 found, 0 missing" in under.split("\n")[0]


# --- exact run readers, honest counts, acting seals, one field at a time --------------------------

def _place_row(chat: int, minute: int, text: str, imported: bool = False) -> dict:
    """A place room's arrival; an imported one is an older message stored later, so the room reads by send time."""
    return {"ts": f"2026-10-02T10:{minute:02d}:00+00:00", "direction": "in", "chat_id": chat, "type": "place_arrival",
            "text": text, "source": "presence:chat", "client_message_id": f"m{minute}", "place_id": "place",
            **({"historical_import": {"version": 1, "authorship": "participant",
                                      "received_at": "2026-10-26T00:00:00+00:00"}} if imported else {})}


def _follow(ctx, line: str) -> list:
    """The row addresses every rows=true reader printed on ``line`` returns, in order."""
    found = []
    for call in re.findall(r"memory_read\(room_id='([^']+)', rows=true, from='(\S+)', to='(\S+)'\)", line):
        text = _memory_read(ctx, room_id=call[0], rows=True, **{"from": call[1], "to": call[2]})
        found += re.findall(r"; (row:\S+#[0-9a-f]{12})\]", text)
    return found


def test_a_runs_readers_return_exactly_its_rows_in_a_room_read_by_send_time(tmp_path):
    """Runs follow the room's reading order; rows=true reads stored order. Each run's readers are its stored slices,
    so following them returns exactly the run's rows, never zero rows nor a skipped member."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    write(ctx, kind="note", text="Active.")
    chat_id = (1 << 40) + 77
    live_a, live_c = _place_row(chat_id, 10, "live a"), _place_row(chat_id, 50, "live c")
    old_b, old_x = _place_row(chat_id, 5, "imported b", True), _place_row(chat_id, 30, "imported x", True)
    for row in (live_a, live_c, old_b, old_x):  # stored a, c, b, x; read by send time b, a, x, c
        dialogue_store.append(tmp_path, "chat", row)
    room = str(chat_id)
    write(ctx, kind="page", room_id=room, text="x sealed.", covers={"from": addr(old_x), "to": addr(old_x)})
    runs = [line for line in listed(members(ctx, room_id=room)) if line.startswith("- untold")]
    assert [_follow(ctx, line) for line in runs] == [[addr(live_a), addr(old_b)], [addr(live_c)]]
    assert f"from {addr(old_b)} to {addr(live_a)} in reading order" in runs[0]  # b reads first, a is stored first
    assert runs[0].count("rows=true") == 2  # a and b are not one stored slice: c stands between them
    assert rows  # Main stays as it was


def test_a_page_counts_its_recorded_found_and_missing_rows(tmp_path):
    """An edited row changes its content hash: the page still names the old one, and says where it was looked for,
    never fewer rows; its saved physical window still holds the other row."""
    ctx, rows, page, _note = install(tmp_path)
    seq = next(entry.seq for entry in dialogue_store.iter_rows(tmp_path, "chat")
               if entry.row.get("text") == rows[1]["text"])
    dialogue_store.revise_text(tmp_path, "chat", seq, "The build is red. Edited.")
    text = members(ctx, node_id=page)
    assert "it seals rows (room:1 2 recorded, 1 found, 1 missing)" in text.split("\n")[0]
    gone = [line for line in listed(text) if "not found" in line]
    assert gone == [f"- sealed rows of room:1 not found within the record's stored row bounds: 1 recorded row: "
                    f"{chat_chain.source_row_id(rows[1])[:12]}"]
    assert [found for line in listed(text) for found in _follow(ctx, line)] == [addr(rows[2])]
    from ouroboros.chronicle_store import capture
    from ouroboros.memory_members import _Lister

    with capture(tmp_path, tail="none"):
        named = _Lister(tmp_path, ChronicleStore(tmp_path))._named([page, "not-a-record"])
    assert named[0].line.startswith(f"- page {page} [")
    assert named[1].line == "- record not-a-record: NOT in this chronicle; its words cannot be read here"


def test_a_withdrawn_page_recorded_elsewhere_leaves_the_rooms_it_sealed(tmp_path):
    """Only acting seals make a cross-room page a telling here: withdraw it, reseal one of its rows with another page,
    and the room lists the new page, not the withdrawn one."""
    from tests.test_chronicle_tools import _github_row

    shared.world(tmp_path)
    ctx = ctx_for(tmp_path)
    rows = [_github_row("repo.1", "i1", 1, "first issue"), _github_row("repo.1", "i2", 2, "second issue")]
    for row in rows:
        dialogue_store.append(tmp_path, "chat", row)
    i1, i2 = (str(row["chat_id"]) for row in rows)
    page = write(ctx, kind="page", room_id=i2, text="Two issues read.", covers={"to": addr(rows[1]), "conversation": True})
    assert any(line.startswith(f"- page {page['node_id']} [") for line in listed(members(ctx, room_id=i1)))
    write(ctx, kind="decision", target_id=page["node_id"], accepted=False, reason="told anew")
    again = write(ctx, kind="page", room_id=i1, text="The first issue alone.",
                  covers={"from": addr(rows[0]), "to": addr(rows[0])})["node_id"]
    listing = listed(members(ctx, room_id=i1))
    assert not any(page["node_id"] in line for line in listing)
    assert any(line.startswith(f"- page {again} [") for line in listing)
    assert members(ctx, node_id=page["node_id"]).split("\n")[0].startswith(
        f"members of page {page['node_id']} (room:{i2}), withdrawn: it formerly sealed rows")


def test_words_judge_each_field_alone_and_a_cited_source_at_its_cited_revision(tmp_path):
    """An alternative is never completed across the text and a correction; an account's source is judged as the
    revision it cites (what its printed reader opens); a note matched in its opening shows no excerpt."""
    ctx, _rows, page, note = install(tmp_path)
    zebra = write(ctx, kind="correction", target_id=page, text="Zebra stripes were the cause.")["node_id"]
    for words, kept in ((["found zebra"], 0), (["found build"], 1), (["zebra"], 1)):
        text = members(ctx, room_id="1", words=words)
        assert f": {kept} of 2 listed records match" in text.split("\n")[0], words
    account = write(ctx, kind="account", text="Across the build work.", sources=[page, note])["node_id"]
    write(ctx, kind="correction", target_id=page, text="Quagga markings too.", expected_revision=zebra)
    cited = members(ctx, node_id=account, words=["quagga"])
    assert ": 0 of 2 listed records match" in cited.split("\n")[0]  # added after the cited revision
    assert ": 1 of 2 listed records match" in members(ctx, node_id=account, words=["zebra"]).split("\n")[0]
    opening = [line for line in listed(members(ctx, room_id="1", words=["flaky"])) if line.startswith("- note")]
    assert len(opening) == 1 and "excerpt" not in opening[0]


def test_a_cited_revision_missing_from_this_chronicle_has_no_searchable_words(tmp_path, monkeypatch):
    """A partial journal keeps the source but not the revision an account cites: its words are not judged by today's
    text (an excerpt its reader could not open); the line names the missing revision and matches nothing."""
    ctx, _rows, page, note = install(tmp_path)
    zebra = write(ctx, kind="correction", target_id=page, text="Zebra stripes were the cause.")["node_id"]
    account = write(ctx, kind="account", text="Across the build work.", sources=[page, note])["node_id"]
    assert ": 1 of 2 listed records match" in members(ctx, node_id=account, words=["zebra"]).split("\n")[0]
    original = ChronicleStore._revisions
    monkeypatch.setattr(ChronicleStore, "_revisions",
                        lambda store, db, ident: [rev for rev in original(store, db, ident) if rev != zebra])
    for words in (["zebra"], ["found build"]):
        text = members(ctx, node_id=account, words=words)
        assert ": 0 of 2 listed records match" in text.split("\n")[0], words
    line = next(line for line in listed(members(ctx, node_id=account)) if line.startswith(f"- page {page} ["))
    assert f"cites revision {zebra}" in line and "that revision is not in this chronicle; its words cannot be judged" in line
    assert f"revision='{zebra}'" not in line and f"memory_read(node_id='{page}')" in line


def test_a_room_with_incomplete_appearances_observes_no_untold_rows_without_claiming_none(tmp_path, monkeypatch):
    ctx, _rows, _page, _note = install(tmp_path)
    assert members(ctx, room_id="1").split("\n")[0].endswith("untold rows: 3 in 2 runs")

    def none_observed(root, room, gaps=None, *, runs=None, every=None):
        gaps.add("appearances_deriving")
        return []

    monkeypatch.setattr(memory_inventory, "open_room_rows", none_observed)
    head = members(ctx, room_id="1").split("\n")[0]
    assert head.endswith("; untold rows: none observed") and "incomplete: " in head


def test_an_excerpt_comes_from_the_shared_locator_on_the_original_text(tmp_path):
    """A word far into a long record, and a word inside an identifier (the shared tokenizer splits ``_``), are found
    on the original text; a cut names the field's length."""
    ctx, _rows, _page, _note = install(tmp_path)
    long = write(ctx, kind="note", text="Opening sentence. " + "filler " * 80 + "the chat_history reader answered.")["node_id"]
    line = next(line for line in listed(members(ctx, room_id="1", words=["history"])) if long in line)
    assert "; excerpt: «…" in line and "chat_history reader answered." in line
    assert f"[{len('Opening sentence. ' + 'filler ' * 80 + 'the chat_history reader answered.')} chars in full]" in line


def test_a_row_whose_time_cannot_be_read_is_counted_with_the_room_wide_search(tmp_path):
    """A malformed time beside valid ones is left out of the offered period; the line counts it and names the search
    of the room at every time, so it is not silently outside every reader offered."""
    ctx, _rows, _page, _note = install(tmp_path)
    dialogue_store.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "ts": "yesterday-ish", "text": "Odd."})
    line = next(line for line in listed(members(ctx, room_id="1", words=["flaky"])) if line.startswith("- untold"))
    assert "date_from='2026-10-01T00:00:00+00:00', date_to='2026-10-01T00:00:04+00:00'" in line
    assert ("; 1 of them carries no readable time: chat_history(words=['flaky'], room_id='1') searches the room at "
            "every time") in line
    clean = tmp_path / "clean"
    clean.mkdir()
    ok = listed(members(install(clean)[0], room_id="1", words=["flaky"]))
    assert not any("no readable time" in item for item in ok)


def test_a_rooms_position_map_is_built_once_per_answer(tmp_path, monkeypatch):
    """A fragmented room (sealed and open rows alternating) has many runs; the stored-position map their readers use
    is built once per read of a room's rows, never once per run."""
    import ouroboros.memory_members as members_module

    ctx, rows, _page, _note = install(tmp_path)
    write(ctx, kind="page", text="Row three alone.", covers={"from": addr(rows[3]), "to": addr(rows[3])})
    built: list = []
    real = members_module._position_map
    monkeypatch.setattr(members_module, "_position_map", lambda stored: built.append(id(stored)) or real(stored))
    text = members(ctx, room_id="1")
    assert "untold rows: 2 in 2 runs" in text.split("\n")[0]
    assert len(built) == len(set(built))  # one build for each read (the room's, each expanded page's), not each run
    untold = [line for line in listed(text) if line.startswith("- untold")]
    assert len(untold) == 2 and built.count(built[0]) == 1


# --- a record's rows read back: recorded bounds, recorded positions, copies and gaps (#5697) ---------

def _stored(root: pathlib.Path, room: str = "1") -> list:
    """The room's rows as ``(row address, stream position)``, in stored order."""
    return [(chat_chain.format_address(address), pos) for address, _row, pos in chat_chain.iter_room_rows(root, room)]


def _reads(monkeypatch, *, windows=None) -> dict:
    """What an answer reads of rooms' rows: each direct window (``bounded``, by room) and each
    read at recorded positions or of a room whole (``recovered``: ``memory_inventory._room_entries``, by room and
    position range)."""
    seen: dict = {"bounded": [], "recovered": []}
    rows, entries = chat_chain.iter_room_rows, memory_inventory._room_entries
    recovering = False

    def bounded(*args, **kwargs):
        if not recovering:
            seen["bounded"].append(str(args[1]))
            if windows is not None:
                windows.append((kwargs.get("lower"), kwargs.get("upper")))
        return rows(*args, **kwargs)

    def recovered(*args, **kwargs):
        nonlocal recovering
        seen["recovered"].append((str(args[2]), args[3] if len(args) > 3 else kwargs.get("pos_range")))
        recovering = True
        try:
            return entries(*args, **kwargs)
        finally:
            recovering = False

    monkeypatch.setattr(chat_chain, "iter_room_rows", bounded)
    monkeypatch.setattr(memory_inventory, "_room_entries", recovered)
    return seen


@pytest.mark.parametrize("old", ["reversed telling", "clipped task page"])
def test_rows_an_old_record_misses_between_its_bounds_are_read_at_its_recorded_positions(tmp_path, monkeypatch, old):
    """Before #5697 a task page and a telling kept their first and last row by stream position, which a resumed import
    leaves reversed or clipped by coordinate. A recorded row not found between them is read at the record's positions
    in one read, never the room whole, and the readers return its rows alone, never the row between them it does not
    seal. A record whose bounds hold its rows reads between them alone."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    healthy = write(ctx, kind="page", text="Row zero.", covers={"from": addr(rows[0]), "to": addr(rows[0])})["node_id"]
    at = dict(_stored(tmp_path))
    span = [at[addr(rows[1])], at[addr(rows[3])]]
    sealed = [chat_chain.source_row_id(rows[n]) for n in (1, 3)]
    store = ChronicleStore(tmp_path)
    if old == "reversed telling":
        scope = {"rooms": {"1": {"from": addr(rows[3]), "to": addr(rows[1])}}, "stream_span": span}
        record = store.publish_telling(room_id="1", text="Told before the fix.", author=shared.MIND,
                                       rooms={"1": sealed}, scope=scope).record["id"]
    else:
        covers = {"mode": "tasks", "rows": sealed, "first": chat_chain.row_address(rows[3]),
                  "last": chat_chain.row_address(rows[3]), "count": 2, "stream_span": span}
        record = store.publish_page(room_id="1", text="Paged before the fix.", covers=covers,
                                    author=shared.MIND).record["id"]
    reads = _reads(monkeypatch)
    text = members(ctx, node_id=record)
    assert "(room:1 2 recorded, 2 found, 0 missing)" in text.split("\n")[0]
    assert reads == {"bounded": ["1"], "recovered": [("1", (span[0], span[1] + 1))]}
    lines = [line for line in listed(text) if line.startswith("- sealed rows of room:1")]
    assert [_follow(ctx, line) for line in lines] == [[addr(rows[1])], [addr(rows[3])]]  # row 2 stands between
    for seen in reads.values():
        seen.clear()
    assert "(room:1 1 recorded, 1 found, 0 missing)" in members(ctx, node_id=healthy).split("\n")[0]
    assert reads == {"bounded": ["1"], "recovered": []}


def test_a_row_missing_at_the_records_positions_is_named_though_a_copy_of_it_stands_elsewhere(tmp_path, monkeypatch):
    """With recorded positions a row counts at them alone. After a sealed row is edited, a copy of its old words stored
    later holds the recorded digest outside them: it is not read in the row's place, and the line names where the row
    was looked for without claiming why it is missing."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    page = write(ctx, kind="page", text="I fixed the build.", covers={"task_ids": ["taskA001"]})["node_id"]
    covers, gone = ChronicleStore(tmp_path).get(page)["covers"], chat_chain.source_row_id(rows[3])
    assert gone in covers["rows"]
    seq = next(entry.seq for entry in dialogue_store.iter_rows(tmp_path, "chat")
               if entry.row.get("text") == rows[3]["text"])
    dialogue_store.append(tmp_path, "chat", rows[3])  # the same row again, later: an outbound row is never deduplicated
    dialogue_store.revise_text(tmp_path, "chat", seq, "Fixed. Edited.")
    reads = _reads(monkeypatch)
    text = members(ctx, node_id=page)
    (lo, hi), count = covers["stream_span"], len(covers["rows"])
    assert f"(room:1 {count} recorded, {count - 1} found, 1 missing)" in text.split("\n")[0]
    assert reads["recovered"] == [("1", (lo, hi + 1))]
    lines = [line for line in listed(text) if line.startswith("- sealed rows of room:1")]
    assert lines[-1] == (f"- sealed rows of room:1 not found at the record's positions {lo}–{hi}: 1 recorded row: "
                         f"{gone[:12]}")
    assert addr(rows[3]) not in [found for line in lines for found in _follow(ctx, line)]


@pytest.mark.parametrize(("mode", "edited", "moved"), [
    ("range", 0, False), ("range", 2, False), ("open_to", 0, False), ("open_to", 2, False),
    ("range", 0, True),
], ids=["range-first", "range-last", "open-to-first", "open-to-last", "project-binding"])
def test_a_range_edge_edit_does_not_take_a_later_copy(tmp_path, monkeypatch, mode, edited, moved):
    """Both edge edits leave the original physical interval and recover exactly the other two rows in its room."""
    room = str(shared.projects(tmp_path)["alpha"]) if moved else "1"
    task = "bound" if moved else "taskA001"
    rows = [dict(direction="out", chat_id=1, ts=f"2026-08-04T13:0{i}:41+00:00", text=f"synthetic {i}", task_id=task)
            for i in range(3)]
    seqs = [dialogue_store.append(tmp_path, "chat", row).seq for row in rows]
    ctx = ctx_for(tmp_path)
    request = {"to": addr(rows[-1])}
    if mode == "range":
        request["from"] = addr(rows[0])
    page = write(ctx, kind="page", room_id=room, text="Three entries.", covers=request)["node_id"]
    saved = ChronicleStore(tmp_path).get(page)["covers"]
    assert (saved["mode"], saved["stream_span"]) == (mode, [0, 2])
    copy = dialogue_store.append(tmp_path, "chat", rows[edited])
    dialogue_store.revise_text(tmp_path, "chat", seqs[edited], "Revised original.")
    assert chat_chain.resolve_row(tmp_path, addr(rows[edited]))[1]["seq"] == copy.seq

    windows = []
    reads = _reads(monkeypatch, windows=windows)
    text = members(ctx, node_id=page)
    assert f"(room:{room} 3 recorded, 2 found, 1 missing)" in text.split("\n")[0]
    assert windows == [(seqs[0], seqs[-1] + 1)] and reads == {"bounded": [room], "recovered": []}
    assert [line for line in listed(text) if "not found" in line] == [
        f"- sealed rows of room:{room} not found within the record's stored row bounds: "
        f"1 recorded row: {chat_chain.source_row_id(rows[edited])[:12]}"]
    assert [found for line in listed(text) for found in _follow(ctx, line)] == [
        addr(row) for i, row in enumerate(rows) if i != edited]


def test_an_edited_imported_edge_keeps_a_member_outside_the_old_positive_ordinal_span(tmp_path, monkeypatch):
    """A resumed import puts the middle row beyond the old ordinal span, but inside the physical range."""
    from tests._dialogue import resume_import_behind_live_rows

    first, delayed, last = [shared.msg(ts(n), f"Imported range line {n}.", direction="out") for n in range(3)]
    journal = resume_import_behind_live_rows(tmp_path, monkeypatch, first, delayed, [last])
    first_seq, last_seq = (chat_chain.resolve_row(tmp_path, addr(row))[1]["seq"] for row in (first, last))
    assert _stored(tmp_path) == [(addr(first), 0), (addr(delayed), 2), (addr(last), 1)]
    covers = page_covers(tmp_path, "1", from_addr=addr(first), to_addr=addr(last))["covers"]
    assert {"gen", "line"} <= covers["first"]["hint"].keys()
    covers["stream_span"] = [0, 1]  # what the earlier writer kept: just the two edges' ordinals
    page = journal.publish_page(room_id="1", text="A page written before ordinal extrema.", covers=covers,
                                author=shared.MIND)
    assert page.ok
    dialogue_store.append(tmp_path, "chat", first)
    dialogue_store.revise_text(tmp_path, "chat", first_seq, "Revised first edge.")

    windows = []
    reads = _reads(monkeypatch, windows=windows)
    ctx = ctx_for(tmp_path)
    text = members(ctx, node_id=page.record["id"])
    assert "(room:1 3 recorded, 2 found, 1 missing)" in text.split("\n")[0]
    assert windows == [(first_seq, last_seq + 1)] and reads == {"bounded": ["1"], "recovered": []}
    assert [found for line in listed(text) for found in _follow(ctx, line)] == [addr(delayed), addr(last)]


def test_a_range_with_a_stale_coordinate_recovers_its_original_bound(tmp_path, monkeypatch):
    """A live coordinate of the wrong row gives no fence: the unchanged digest still resolves at its actual slot."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    covers = page_covers(tmp_path, "1", from_addr=addr(rows[1]), to_addr=addr(rows[3]))["covers"]
    covers["first"]["hint"]["seq"] = chat_chain.resolve_row(tmp_path, addr(rows[2]))[1]["seq"]
    page = journal.publish_page(room_id="1", text="A page whose first coordinate is stale.", covers=covers,
                                author=shared.MIND)
    assert page.ok
    reads = _reads(monkeypatch)
    text = members(ctx, node_id=page.record["id"])
    assert "(room:1 3 recorded, 3 found, 0 missing)" in text.split("\n")[0]
    assert reads == {"bounded": ["1"], "recovered": []}
    assert [found for line in listed(text) for found in _follow(ctx, line)] == list(map(addr, rows[1:4]))


def test_an_address_only_range_with_live_bounds_does_not_take_an_interior_rows_later_copy(tmp_path, monkeypatch):
    """An address-only range still has a physical window when both of its original ends resolve."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    first, last = addr(rows[1]), addr(rows[3])
    covers = page_covers(tmp_path, "1", from_addr=first, to_addr=last)["covers"]
    page = journal.publish_page(room_id="1", text="The saved legacy slice.", author=shared.MIND,
                                covers={**covers, "first": first, "last": last})
    assert page.ok
    seq = chat_chain.resolve_row(tmp_path, addr(rows[2]))[1]["seq"]
    dialogue_store.append(tmp_path, "chat", rows[2])
    dialogue_store.revise_text(tmp_path, "chat", seq, "Revised interior row.")
    reads = _reads(monkeypatch)
    text = members(ctx, node_id=page.record["id"])
    assert "(room:1 3 recorded, 2 found, 1 missing)" in text.split("\n")[0]
    assert reads == {"bounded": ["1"], "recovered": []}
    assert [found for line in listed(text) for found in _follow(ctx, line)] == [first, last]


@pytest.mark.parametrize("between", [0, 2])
def test_a_later_copy_of_a_sealed_row_is_named_and_no_reader_or_continuation_returns_the_row_it_would_skip_to(
        tmp_path, monkeypatch, between):
    """A plain row address names a chat, time and digest, so it reads the first copy. A task page over A, U (a row
    it does not seal), the middle rows, A again and T names the other copy apart. Its readers, followed through
    ``next: from=``, return its rows alone. A plain ``from=`` at the second A would restart before U."""
    said = [f"{name} " + " ".join(["word"] * 20) for name in ("Alpha", "Unread", *(f"Sigma{n}" for n in range(between)),
                                                              "Tau")]  # a whole row is wider than a continuation
    rows = [{"chat_id": 1, "direction": "in" if n == 1 else "out", "ts": ts(10 + n), "text": text,
             **({} if n == 1 else {"task_id": "taskC001"})} for n, text in enumerate(said)]
    for row in [*rows[:-1], rows[0], rows[-1]]:
        dialogue_store.append(tmp_path, "chat", row)
    ctx = ctx_for(tmp_path)
    page = write(ctx, kind="page", text="The task's words.", covers={"task_ids": ["taskC001"]})["node_id"]
    sealed = [addr(row) for n, row in enumerate(rows) if n != 1]
    copy = _stored(tmp_path)[-2][1]
    reads = _reads(monkeypatch)
    text = members(ctx, node_id=page)
    assert f"(room:1 {len(sealed)} recorded, {len(sealed)} found, 0 missing)" in text.split("\n")[0]
    assert reads == {"bounded": ["1"], "recovered": []}  # its bounds hold its rows: read between them alone
    lines = [line for line in listed(text) if line.startswith("- sealed rows of room:1")]
    assert lines[-1] == (f"- sealed rows of room:1 at position {copy}: a copy of a recorded row, which no reader here "
                         "returns: a row address reads the row's first copy")
    slices = [found for line in lines for found in re.findall(r"rows=true, from='(\S+)', to='(\S+)'\)", line)]
    if between:  # one row a page: the middle slice continues through ``next: from=``
        head, _end, row = _memory_read(ctx, room_id="1", rows=True, **{"from": slices[1][0], "to": slices[1][1]}
                                       ).split("\n")[:3]
        after = f"next: from={slices[1][1]} (same room and filters; stored order)"
        monkeypatch.setattr(chronicle, "tool_result_limit", lambda _name: len(head) + len(after) + len(row) + 2)
    followed, pages = [], 0
    for start, end in slices:
        while True:
            shown = _memory_read(ctx, room_id="1", rows=True, **{"from": start, "to": end}).split("\n")
            pages += 1
            followed += re.findall(r"; (row:\S+#[0-9a-f]{12})\]", "\n".join(shown[2:]))
            more = re.fullmatch(r"next: from=(\S+) \(same room and filters; stored order\)", shown[1])
            if more is None:
                assert shown[1] == "complete: no further rows (stored order)", shown
                break
            start = more.group(1)
    assert followed == sealed and pages == len(sealed)  # every row once, on a page of its own


def test_a_gap_of_the_read_is_named_beside_the_sealed_rows_and_in_a_context_level(tmp_path, monkeypatch):
    """What a read of the room may lack is named beside the record's rows, so a context level shows it too, where the
    record's own count line is not printed."""
    from ouroboros.room_appearances import APPEARANCES_DERIVING, GAP_DETAILS

    ctx, _rows, page, _note = install(tmp_path)
    head = ChronicleStore(tmp_path).room_head("1")
    part = write(ctx, kind="part", text="The build arc settled.", member_ids=[page], expected_sequence=head)["node_id"]
    real = chat_chain.iter_room_rows

    def lacking(*args, **kwargs):
        if kwargs.get("gaps") is not None:
            kwargs["gaps"].add(APPEARANCES_DERIVING)
        return real(*args, **kwargs)

    monkeypatch.setattr(chat_chain, "iter_room_rows", lacking)
    fact = f"- sealed rows of room:1 may be incomplete here: {GAP_DETAILS[APPEARANCES_DERIVING]}"
    text = members(ctx, node_id=page)
    assert "(room:1 2 recorded, 2 found, 0 missing)" in text.split("\n")[0] and listed(text)[-1] == fact
    folded = members(ctx, node_id=part)
    assert f"\nunder page {page}:\n" in folded and "\n  " + fact in folded


def test_records_whose_bounds_no_longer_resolve_share_one_read_of_the_room_whole(tmp_path, monkeypatch):
    """Two old range pages with address-only edges lose their first bounds after a revision:
    a part's listing that expands both reads the room once and names each page's row not found."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    pages = []
    for n in (0, 2):
        first, last = addr(rows[n]), addr(rows[n + 1])
        covers = page_covers(tmp_path, "1", from_addr=first, to_addr=last)["covers"]
        page = journal.publish_page(room_id="1", text=f"Asked and answered, {n}.", author=shared.MIND,
                                    covers={**covers, "first": first, "last": last})
        assert page.ok
        pages.append(page.record["id"])
    part = write(ctx, kind="part", text="The build arc.", member_ids=pages,
                 expected_sequence=ChronicleStore(tmp_path).room_head("1"))["node_id"]
    for n in (0, 2):
        seq = next(entry.seq for entry in dialogue_store.iter_rows(tmp_path, "chat")
                   if entry.row.get("text") == rows[n]["text"])
        dialogue_store.revise_text(tmp_path, "chat", seq, rows[n]["text"] + " Edited.")
    reads = _reads(monkeypatch)
    folded = members(ctx, node_id=part)
    assert reads == {"bounded": ["1", "1"], "recovered": [("1", (0, None))]}
    for n in (0, 2):
        assert (f"\n  - sealed rows of room:1 not found anywhere in the room: 1 recorded row: "
                f"{chat_chain.source_row_id(rows[n])[:12]}") in folded


def test_an_old_conversation_pages_record_read_names_each_rooms_exact_readers(tmp_path, monkeypatch):
    """A conversation page whose bounds a resumed import reversed still names, in its record read, every room it
    sealed, each with the exact readers of its rows there (one read a room, at the page's positions): neither the
    row it left between them in one room nor the one in the other is returned."""
    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    write(ctx, kind="note", text="Active.")
    place = (1 << 40) + 77
    there = [_place_row(place, minute, f"place words {minute}") for minute in (10, 20, 30)]
    for row in there:
        dialogue_store.append(tmp_path, "chat", row)
    main, away = dict(_stored(tmp_path)), dict(_stored(tmp_path, str(place)))
    span = [main[addr(rows[1])], away[addr(there[2])]]
    rooms = {"1": [chat_chain.source_row_id(rows[n]) for n in (1, 3)],
             str(place): [chat_chain.source_row_id(there[n]) for n in (0, 2)]}
    covers = {"mode": "conversation", "rows": [ref for refs in rooms.values() for ref in refs], "rooms": rooms,
              "first": chat_chain.row_address(there[2]), "last": chat_chain.row_address(rows[1]), "count": 4,
              "stream_span": span}
    page = ChronicleStore(tmp_path).publish_page(room_id="1", text="Both rooms, before the fix.", covers=covers,
                                                 author=shared.MIND).record["id"]
    reads = _reads(monkeypatch)
    document = _memory_read(ctx, node_id=page)
    assert sorted(reads["recovered"]) == sorted([("1", (span[0], span[1] + 1)), (str(place), (span[0], span[1] + 1))])
    lines = document.split("\nRooms this page covers:\n", 1)[1].split("\n")[:2]
    assert [_follow(ctx, line) for line in lines] == [[addr(rows[1]), addr(rows[3])], [addr(there[0]), addr(there[2])]]


def test_a_range_edge_whose_shared_generation_line_names_two_copies_still_finds_the_row_between(tmp_path, monkeypatch):
    """Two archives that open with the same line share a generation, so the first edge's (gen, line) hint names both
    copies of that line. Once the first copy is revised the hint proves no edge and the edge's address reads the
    second copy: a read from there would miss the row between them, so it fences nothing and the room is read once."""
    from ouroboros import dialogue_import
    from tests import _dialogue

    first, between, last = (shared.msg(ts(n), f"Archived line {n}.", direction="out") for n in (1, 2, 3))
    _dialogue.confirm_first_use(tmp_path)
    _dialogue.seed(tmp_path, archives={"chat_20261001T000000.jsonl": [first, between],
                                       "chat_20261002T000000.jsonl": [first, last]})
    dialogue_import.cutover(tmp_path)
    _dialogue.import_all(tmp_path)
    assert _stored(tmp_path) == [(addr(first), 0), (addr(between), 1), (addr(first), 2), (addr(last), 3)]
    journal = ChronicleStore(tmp_path)
    journal.ensure_activated()
    covers = page_covers(tmp_path, "1", from_addr=addr(first), to_addr=addr(last))["covers"]
    gen = covers["first"]["hint"]["gen"]
    copies = [row.seq for row in dialogue_store.legacy_candidates(tmp_path, gen, covers["first"]["hint"]["line"])]
    assert len(copies) == 2 and covers["last"]["hint"]["gen"] == gen and covers["stream_span"] == [0, 3]
    page = journal.publish_page(room_id="1", text="Both archives, read as one range.", covers=covers,
                                author=shared.MIND)
    assert page.ok
    dialogue_store.revise_text(tmp_path, "chat", copies[0], "Revised first copy.")
    assert chat_chain.resolve_row(tmp_path, covers["first"])[1]["seq"] == copies[1]

    reads = _reads(monkeypatch)
    ctx = ctx_for(tmp_path)
    text = members(ctx, node_id=page.record["id"])
    assert "(room:1 3 recorded, 3 found, 0 missing)" in text.split("\n")[0]
    assert reads == {"bounded": ["1"], "recovered": [("1", (0, None))]}
    assert [found for line in listed(text) for found in _follow(ctx, line)] == [addr(between), addr(first), addr(last)]


def test_a_read_with_a_gap_gives_each_sealed_row_its_own_reader_in_a_listing_and_in_the_records_read(tmp_path,
                                                                                                      monkeypatch):
    """A read that names a gap may not have observed every row of its room: a Project row whose appearance is still
    deriving can stand between two sealed rows it did observe. Each sealed row then has its own reader, in a members
    listing and in the record's own read, so once the gap ends no reader returns the row between them."""
    from ouroboros.room_appearances import APPEARANCES_DERIVING

    rows, ctx = chat(tmp_path), ctx_for(tmp_path)
    write(ctx, kind="note", text="Active.")
    at = dict(_stored(tmp_path))
    rooms = {"1": [chat_chain.source_row_id(rows[n]) for n in (1, 3)]}
    covers = {"mode": "conversation", "rows": rooms["1"], "rooms": rooms, "first": chat_chain.row_address(rows[1]),
              "last": chat_chain.row_address(rows[3]), "count": 2,
              "stream_span": [at[addr(rows[1])], at[addr(rows[3])]]}
    page = ChronicleStore(tmp_path).publish_page(room_id="1", text="Asked and fixed.", covers=covers,
                                                 author=shared.MIND).record["id"]
    real, unseen = chat_chain.iter_room_rows, chat_chain.source_row_id(rows[2])

    def deriving(*args, **kwargs):
        if kwargs.get("gaps") is None:
            return real(*args, **kwargs)
        kwargs["gaps"].add(APPEARANCES_DERIVING)
        return [entry for entry in real(*args, **kwargs) if entry[0]["row_sha256"] != unseen]

    with monkeypatch.context() as gapped:
        gapped.setattr(chat_chain, "iter_room_rows", deriving)
        listing = members(ctx, node_id=page)
        record = _memory_read(ctx, node_id=page).split("\nRooms this page covers:\n", 1)[1].split("\n")[0]
    assert "(room:1 2 recorded, 2 found, 0 missing)" in listing.split("\n")[0]
    sealed = [line for line in listed(listing) if line.startswith("- sealed rows of room:1:")]
    assert len(sealed) == 1 and sealed[0].count("rows=true") == record.count("rows=true") == 2
    assert [_follow(ctx, line) for line in (*sealed, record)] == [[addr(rows[1]), addr(rows[3])]] * 2


def test_first_copies_reads_positions_and_bodies_only_where_an_earlier_copy_can_stand(tmp_path, monkeypatch):
    """A printed address reads its row's first copy, and every copy is filed under one (chat, time) key. A key holding
    only the selected rows, two different rows sharing a time included, answers from the one indexed read; for a key
    holding more, only the bodies stored before its last selected row are read, never a later copy's, and two
    selected copies of one row are told apart by the coordinates their addresses print alone. A selected row whose
    address prints none (an imported row's names its legacy line) has its key's positions read instead, once."""
    from ouroboros import dialogue_positions

    copied = {"chat_id": 1, "direction": "out", "ts": ts(9), "text": "Said three times.", "task_id": "taskA001"}
    plain = [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"Plain {n}."} for n in range(3)]
    twins = [{"chat_id": 1, "direction": "in", "ts": ts(5), "text": f"Twin {n}."} for n in range(2)]
    seqs = [dialogue_store.append(tmp_path, "chat", row).seq for row in [copied, *plain, *twins, copied, copied]]
    assert len(set(seqs)) == 8 and chat_chain.resolve_row(tmp_path, addr(copied))[1]["seq"] == seqs[0]
    entries = {entry[0]["hint"]["seq"]: entry for entry in chat_chain.iter_room_rows(tmp_path, "1")}
    reads = {"ordinals": [], "bodies": []}

    def counted(log, real):
        def read(root, stream, wanted):
            wanted = list(wanted)
            log.append(sorted(wanted))
            return real(root, stream, wanted)
        return read

    monkeypatch.setattr(dialogue_positions, "ordinals_of", counted(reads["ordinals"], dialogue_positions.ordinals_of))
    monkeypatch.setattr(dialogue_store, "rows_at", counted(reads["bodies"], dialogue_store.rows_at))

    def unprinted(entry):  # the same row, its address naming no coordinate
        address, row, pos = entry
        return {**address, "hint": {key: value for key, value in address["hint"].items() if key != "seq"}}, row, pos

    for form, positions in ((lambda entry: entry, []), (unprinted, [sorted([seqs[0], seqs[6], seqs[7]])])):
        ordinary = [form(entries[seq]) for seq in seqs[1:6]]  # the plain rows and both twins
        assert chat_chain.first_copies(tmp_path, ordinary) == {entry[2] for entry in ordinary}
        assert reads == {"ordinals": [], "bodies": []}
        assert chat_chain.first_copies(tmp_path, ordinary + [form(entries[seqs[6]])]) == {entry[2] for entry in ordinary}
        assert reads == {"ordinals": positions, "bodies": [[seqs[0]]]}
        for log in reads.values():
            log.clear()
        both = [form(entries[seqs[0]]), form(entries[seqs[6]])]  # the row's first copy and its second
        assert chat_chain.first_copies(tmp_path, both) == {entries[seqs[0]][2]}
        assert reads == {"ordinals": positions, "bodies": []}
        for log in reads.values():
            log.clear()
