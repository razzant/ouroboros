"""Distance order, clean starts, work tellings and final receipts of version 2 forms."""
from copy import deepcopy
import re

import pytest

from ouroboros import memory_floor as mf, memory_forms as forms, memory_view as mv
from ouroboros import memory_view_work as work
from ouroboros.memory_view_rows import row_range
from tests import _memory_view_synthetic as syn
from tests._chronicle_pages import read_everything

HOLDER = "What holds the room: compact_context(inspect=true)."


def test_remote_work_ranges_stay_in_their_source_rooms_and_read_those_replies(tmp_path):
    from ouroboros import chat_chain, dialogue_store as ds
    from ouroboros import memory_view_conversation_forms as conv
    from tests import _memory_inventory_shared as shared
    from tests.test_memory_waiting import _event_row, _event_group, view, _ctx, _memory_read

    shared.world(tmp_path)
    rows = []
    for i, thread in enumerate(("first", "second", "first"), 1):
        row = _event_row("harbor", thread, i, direction="out", type="presence_delivery",
                         task_id="range001", text=f"Outward answer number {i}.")
        ds.append(tmp_path, "chat", row)
        rows.append(row)
    ds.append(tmp_path, "chat", _event_row("harbor", "second", 4, direction="system", type="task_summary",
              task_id="range001", wake_summary="The shared finding. Extra detail.", status="completed"))
    captured = view(tmp_path)
    group = _event_group(captured)
    address = lambda row: chat_chain.format_address(chat_chain.row_address(row))
    short = lambda row: shared.short(tmp_path, row)
    expected = [f"2026-09-09 00:01Z → 2026-09-09 00:03Z; {short(rows[0])} → {short(rows[2])} in chat {rows[0]['chat_id']}",
                f"2026-09-09 00:02Z; {short(rows[1])} in chat {rows[1]['chat_id']}"]
    # Membership in another room must not change the address's room or add another range.
    original = next(w for r in group["rooms"] for w in r["words"] if w["address"] == address(rows[0]))
    other = next(r for r in group["rooms"] if r["room_id"] != str(rows[0]["chat_id"]))
    other["words"].append(dict(original, id="membership-copy", again=original["address"]))
    data = conv._sources(group)
    assert data["replies"]["range001"] == ", ".join(expected)
    for form in (1, 2, 3):
        assert f"[{', '.join(expected)}] «The shared finding.»" in conv.render_group(group, set(), set(), form)
    for span in expected:
        room = int(span.rpartition(" in chat ")[2])
        first, *_, last = [chat_chain.full_address(tmp_path, ident) for ident in re.findall(r"r\d+#[0-9a-f]{4}", span) * 2]
        text = _memory_read(_ctx(tmp_path, "root0001"), room_id=str(room), rows=True, **{"from": first, "to": last})
        for row in rows:
            assert (row["text"] in text) is (row["chat_id"] == room)
    whole = conv.render_group(group, set(), set(), 0)
    assert "; host; task range001] running or unreported; «The shared finding.»; rows 1" in whole
    assert all(row["text"] in whole for row in rows)


def test_compact_remote_readers_follow_coordinates_while_unread_sample_follows_ordinal(tmp_path, monkeypatch):
    import re
    from dataclasses import replace

    from ouroboros import chat_chain, dialogue_import as di, dialogue_store as ds, store
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.memory_reading import NOTHING
    from tests import _dialogue, _memory_inventory_shared as shared
    from tests.test_memory_waiting import _ctx, _event_group, _event_row, _memory_read, view

    older = _event_row("harbor", "bounds", 1, "Mara", "Latest unread by ordinal.")
    later = _event_row("harbor", "bounds", 3, "Nora", "Later in the reader only.")
    reply = {"direction": "out", "type": "presence_delivery", "task_id": "bound001", "delegation_role": "root"}
    first = _event_row("harbor", "bounds", 2, text="Read the first reply.", **reply)
    last = _event_row("harbor", "bounds", 4, text="Read the last reply.", **reply)
    finish = _event_row("harbor", "bounds", 5, direction="system", type="task_summary", task_id="bound001",
                        summary_kind="terminal_root_projection", status="completed", read_spans=NOTHING,
                        wake_summary="Both replies were delivered. Extra detail.")

    def interrupt(*_args):
        raise SystemExit("interrupted")

    _dialogue.confirm_first_use(tmp_path)
    di.cutover(tmp_path)
    ds.append(tmp_path, "chat", {"chat_id": 1, "direction": "in", "ts": older["ts"], "text": "Main opening."})
    di.export_for_older_body(tmp_path)
    _dialogue.seed(tmp_path, live={"chat": [older, first]})
    with monkeypatch.context() as stopped:
        stopped.setattr(di, "import_segment", interrupt)
        with pytest.raises(SystemExit, match="interrupted"):
            di.cutover(tmp_path)
    store.close_connections()
    for row in (later, last, finish):
        ds.append(tmp_path, "chat", row)
    di.cutover(tmp_path)
    chronicle = ChronicleStore(tmp_path)
    assert chronicle.ensure_activated()["kind"] == "activation"
    assert chronicle.publish([], scan_state={"legacy_frontier": {"status": "exact", "pos": 0}}).ok

    room_id = str(older["chat_id"])
    observed = [(row["text"], pos) for _a, row, pos in chat_chain.iter_room_rows(tmp_path, room_id)]
    assert [text for text, _pos in observed] == [row["text"] for row in (older, first, later, last, finish)]
    assert observed[0][1] > observed[2][1] and observed[1][1] > observed[3][1]
    snap = view(tmp_path)
    group = _event_group(snap)
    room, = group["rooms"]
    assert room["engaged"] and not room["overheard"]
    assert [word["text"] for word in room["words"] if word["kind"] == "ouroboros"] == [first["text"], last["text"]]
    snap = mv.snapshot_from_json(mv.snapshot_json(replace(snap, story=[], room=None, conversations=[group])))

    def address(row):
        return chat_chain.format_address(chat_chain.row_address(row))

    def short(row):
        return shared.short(tmp_path, row)

    unread_ids = tuple(word["id"] for word in room["words"] if word["address"] in (address(older), address(later)))
    assert len(unread_ids) == 2
    for rung, ids in (("F6g", (group["key"],)), ("F6w", unread_ids)):
        level = mv.FloorLevel(((rung, ids),))
        rendered = mv.render_room(snap, level)
        line = next(line for line in rendered.splitlines() if "No recorded consideration: 2 words" in line)
        assert (f"[2026-09-09 00:01Z → 2026-09-09 00:03Z; {address(older)} → {short(later)};" in line
                and "«Latest unread by ordinal.»" in line)
        expected = {"unread host facts": (older, later, line)}
        if rung == "F6g":
            assert (f"[2026-09-09 00:02Z → 2026-09-09 00:04Z; {address(first)} → {short(last)}] «Both replies were "
                    "delivered.»") in rendered
            gist = next(line for line in rendered.splitlines() if "«Both replies were delivered.»" in line)
            expected["work gists"] = (first, last, gist)
        for begin, end, displayed in expected.values():
            match = re.search(r"; (row:[^ ]+) → (r\d+#[0-9a-f]{4})[;\]]", displayed)
            assert match is not None and match.groups() == (address(begin), short(end))
            ends = [chat_chain.full_address(tmp_path, ident) for ident in match.groups()]
            contents = _memory_read(_ctx(tmp_path, "root0001"), room_id=room_id, rows=True, **dict(zip(("from", "to"), ends)))
            assert begin["text"] in contents and end["text"] in contents and finish["text"] not in contents


@pytest.mark.parametrize("short", ["F5l", "F5", "F5a"])
def test_short_story_forms_keep_human_quotes_until_the_owner_stage(short):
    page = syn.pages(1, 3000)[0]
    human = dict(speaker="human", address=syn.spoken(1, "human", 40)["address"], text="Keep the original promise.")
    mine = dict(speaker="ouroboros", address=syn.spoken(2, "ouroboros", 40)["address"], text="I will finish this.")
    page.update(quotes=[human, mine], lead_rule=True)
    snap = syn.snapshot(story=[page])
    captured = mv.snapshot_json(snap)
    whole = mv.render_story(snap)
    assert mv.quote_line(human) in whole and mv.quote_line(mine) in whole
    steps = (("F5", (page["id"],)), ("F5a", ("story",))) if short == "F5a" else ((short, (page["id"],)),)
    level = mv.FloorLevel(steps)
    text = mv.render_story(snap, level)
    assert text.count(mv.quote_line(human)) == 1
    assert mv.quote_line(mine) not in text and page["text"] not in text
    assert mv.story_chars(snap, level) == mv.json_chars(text)
    quotes = [(ident, full) for step, ident, full, reduced in mf.floor_elements(snap)
              if step == "F7" and full == mv.quote_line(human) and not reduced]
    assert len(quotes) == 1
    ident = quotes[0][0]
    assert forms.stage_of(snap, "F7", ident) == "owner"
    final = mf.level_with(snap, level, ["F7:" + ident])
    text = mv.render_story(snap, final)
    assert mv.quote_line(human) not in text
    assert mv.story_chars(snap, final) == mv.json_chars(text)
    assert forms.form_counts(snap, final)["emergency"]["story quotes"] == {"lines": 0, "sources": 1}
    assert mv.snapshot_json(snap) == captured


@pytest.mark.parametrize("hidden", ["none", "notes", "words", "older gist"])
def test_emergency_conversation_forms_require_hidden_sources(hidden):
    from ouroboros import memory_view_conversations as conv

    snap, gist = completed_room()
    group = snap.conversations[0]
    remote = group["rooms"][0]
    if hidden == "notes":
        remote["notes"] = syn.conversation(8, notes=1)["rooms"][0]["notes"]
    elif hidden == "words":
        remote["words"][0].pop("gist")
    elif hidden == "older gist":
        remote["tasks"].append(dict(remote["tasks"][0], task="later", work_id="later",
                                    gist=dict(gist, summary="Another completed work.", ts="2027-01-01")))
    elements = {i for s, i, *_ in mf.floor_elements(snap) if s == "F6g"}
    assert ("all:" + group["key"] in elements) is (hidden in ("notes", "words"))
    assert ("last:" + group["key"] in elements) is (hidden != "none")
    for form, prefix in ((2, "all:"), (3, "last:")):
        level = mv.FloorLevel((("F6g", (prefix + group["key"],)),))
        text = conv.render_group(group, set(), set(), form)
        missing = hidden in ("notes", "words") or hidden == "older gist" and form == 3
        assert ("Emergency:" in text) is missing
        assert bool(forms.form_counts(snap, level)["emergency"]) is missing


@pytest.mark.parametrize("extra", [0, 20])
def test_walk_does_not_take_a_form_without_savings(monkeypatch, extra):
    snap = syn.snapshot(story=syn.pages(1, 3000))
    monkeypatch.setattr(mf, "LADDER", ("F5",))
    table = mf._elements(snap)
    table.__dict__["priced"] = (("F5", "page-000", 20, 20 + extra),)
    level = mf.fit_memory_view(snap, frame(0))
    assert level == mv.FULL_VIEW


def test_first_counted_conversation_can_pay_the_shared_header(monkeypatch):
    groups = [syn.conversation(i) for i in range(3)]
    snap = syn.snapshot(conversations=groups)
    monkeypatch.setattr(mf, "LADDER", ("F6a",))
    # The first count costs more; the second amortizes the shared header.
    def price(level):
        return (300, 310, 200, 100)[len(dict(level.addressed).get("F6a", ()))]
    level = mf.fit_memory_view(snap, frame(250), measure=price)
    assert dict(level.addressed)["F6a"] == tuple(g["key"] for g in groups[:2])


def test_three_sentence_completion_is_whole_here_and_one_sentence_in_another_conversation(tmp_path):
    from ouroboros import dialogue_store as ds, memory_view_conversations as conv
    from tests import _memory_inventory_shared as shared
    rooms = shared.world(tmp_path)
    gist = "The API now preserves its callers. The migration has passed. I left one measured follow-up."
    for row in [shared.msg("2026-09-09T01:01:00Z", "I delivered the change.", direction="out",
                           task_id="done001", root_task_id="done001", delegation_role="root"),
                shared.msg("2026-09-09T01:02:00Z", "Done", direction="system", type="task_summary",
                           task_id="done001", root_task_id="done001", summary_kind="terminal_root_projection",
                           status="completed", wake_summary=gist)]:
        ds.append(tmp_path, "chat", row)
    def capture(chat):
        task = {"id": "reader001", "chat_id": chat}
        return mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    own = capture(1)
    task = next(t for t in own.room["lane2"] if t["task"] == "done001")
    assert gist in task["line"]
    short = mv.render_room(own, mv.FloorLevel((("F2", ("work:done001:final",)),)))
    assert gist in short and "; work done001]" in short
    remote = next(g for g in capture(rooms["alpha"]).conversations if g["key"] == "main")
    line = next(t["line"] for r in remote["rooms"] for t in r["tasks"] if t["task"] == "done001")
    assert work.first_sentence(gist) in line and "The migration has passed." not in line
    assert "The migration has passed." not in conv.render_group(remote, set(), set(), 0)


def test_page_and_note_leads_share_the_sentence_boundary_without_rewriting_the_words():
    from ouroboros.text_sentences import first_sentence
    text = "A thought on\ntwo lines. Another sentence! A third?"
    page = dict(syn.pages(1, 500)[0], text=text, lead_rule=True)
    note = {"id": "note1", "role": "root", "date": "2026-11-11", "text": text, "lead_rule": True}
    assert mv._indented(first_sentence(text)) in mv._page_label(page)
    assert ' '.join(first_sentence(text).split()) in mv._note_pointer(note)
    assert "Another sentence!" not in mv._page_label(page) + mv._note_pointer(note)


def size(snap, level=mv.FULL_VIEW):
    return mf.tokens_of(mv.story_chars(snap, level)) + mf.tokens_of(mv.room_chars(snap, level))


def frame(bound):
    return {"margin": bound, "physical": 10**9, "budget": None}


def completed_room():
    rows = [dict(syn.spoken(i, "ouroboros", 3000), task_id="done") for i in range(3)]
    room = syn.room(lane1=rows)
    gist = {"summary": "The build now holds all decisions. Two details remain.", "ts": rows[-1]["ts"],
            "address": rows[-1]["address"], "room_id": "2001"}
    task = syn.task_line(0)
    task.update(task="done", line=task["line"] + " — summary: «" + gist["summary"] + "»")
    group = syn.conversation(1, words=2, word_chars=3000)
    remote_task = deepcopy(task)
    remote_task["line"] = task["line"].replace(gist["summary"], work.first_sentence(gist["summary"]))
    group["rooms"][0]["tasks"] = [remote_task]
    for word in group["rooms"][0]["words"]:
        word.update(kind="ouroboros", task_id="done")
    room["lane2"] = [task]
    work.bind(room, [group], {"done": gist})
    return syn.snapshot(room_facts=room, conversations=[group]), gist


def test_a_told_word_yielding_under_its_task_line_is_counted_as_my_telling():
    """rev_fable REV2 7: a told word of another conversation that yielded under its work's task line, whose sentence
    stands in the same block, was in no bin of the floor note ("my telling: none; host facts: none; emergency…:
    none"). It is my telling, counted once; a word whose gist has no task line here keeps the work-gist count."""
    snap, gist = completed_room()
    level = mf.fit_memory_view(snap, frame(size(snap) - 1))
    assert [step for step, _ids in level.addressed] == ["F6w"] and len(dict(level.addressed)["F6w"]) == 1
    counts = forms.form_counts(snap, level)
    assert counts["retold"] == {"task gists": {"lines": 1, "sources": 1}} and not counts["emergency"]
    assert work.first_sentence(gist["summary"]) in mv.render_room(snap, level)
    note = mf.floor_note(level, window_tokens=size(snap), mode="max", snapshot=snap)
    assert "my telling: task gists: 1 lines/1 sources;" in note
    other, _gist = completed_room()
    other.conversations[0]["rooms"][0]["tasks"] = []  # no task line carries the gist: its gist line tells the word
    counts = forms.form_counts(other, mf.fit_memory_view(other, frame(size(other) - 1)))
    assert "task gists" not in counts["retold"] and counts["retold"]["work gists"] == {"lines": 1, "sources": 1}


@pytest.mark.parametrize("held", [True, False])
@pytest.mark.parametrize("replies", [False, True])
def test_remote_gist_addresses_its_replies_here_or_its_telling_when_none(replies, held):
    """A telling no room of this conversation holds (``held`` False: told in Main, where its address was written)
    stands with that room's reader wherever its own address stands: the line forms without replies here, and the
    whole form once its words yield and no task line here carries it. A real capture executes that reader
    (tests/test_memory_view_room.py, a telling another room holds)."""
    from ouroboros import memory_view_conversation_forms as conv
    snap, gist = completed_room()
    group = snap.conversations[0]
    remote = group["rooms"][0]
    if not held:
        gist = dict(gist, room_id="1")
        work.bind(None, [group], {"done": gist})
    words, first, own = remote["words"], work.first_sentence(gist["summary"]), gist["address"]
    told = own if held else f"memory_read(room_id='1', rows=true, from='{own}', to='{own}')"
    address = row_range(words[0]["address"], words[-1]["address"]) if replies else told
    if not replies:
        remote["words"] = []
    for form in (1, 2, 3):
        text = conv.render_group(group, set(), set(), form)
        assert f"[{address}] «{first}»" in text
        if replies:
            assert gist["address"] not in text
    whole = conv.render_group(group, set(), set(), 0)
    assert remote["tasks"][0]["line"] in whole
    assert all(word["line"] in whole for word in remote["words"])
    if replies:  # its words yield and no task line here carries the telling: the whole form's own gist line
        alone = {**group, "rooms": [{**remote, "tasks": []}]}
        assert f"[{told}] «{first}»" in conv.render_group(alone, {word["id"] for word in words}, set(), 0)
    # A relay's telling belongs to the delivery mark, never to its sender's terminal.
    word = dict(words[0], relay_summary="I sent the public outcome.")
    remote.update(words=[word], tasks=[])
    work.bind(None, [group], {"done": gist})
    assert f"[{word['address']}] «I sent the public outcome.»" in conv.render_group(group, set(), set(), 1)


def test_one_work_telling_per_block_and_progress_before_final():
    snap, gist = completed_room()
    rows = snap.room["lane1"]
    assert mv.render_room(snap).count(gist["summary"]) == 1
    progress = mf.level_with(snap, mv.FULL_VIEW, ["F2:work:done:progress"])
    text = mv.render_room(snap, progress)
    assert text.count(gist["summary"]) == 1
    assert all(r["line"] not in text for r in rows[:-1]) and rows[-1]["line"] in text
    assert "2 replies, 6000 chars" in text and text.index("work done") < text.index(rows[-1]["line"])
    final = mf.level_with(snap, progress, ["F2:work:done:final"])
    text = mv.render_room(snap, final)
    assert text.count(gist["summary"]) == 1 and not any(r["line"] in text for r in rows)
    assert "3 replies, 9000 chars" in text and dict(final.addressed)["F2"] == ("work:done:final",)
    assert mf.view_facts(snap, final, window_tokens=200000, mode="max", allowances={})["floor"]["newest_addressed_row"]


@pytest.mark.parametrize("remote_task", [False, True])
def test_replaced_words_are_told_once_in_their_own_block_at_every_level(remote_task):
    from ouroboros import memory_view_conversations as conv

    snap, gist = completed_room()
    group = snap.conversations[0]
    remote = group["rooms"][0]
    if not remote_task:
        remote["tasks"] = []
    else:
        group["rooms"].append({**deepcopy(remote), "room_id": "other-thread", "words": []})
    other = deepcopy(remote["words"][-1])
    other.update(id="other-work", task_id="later", work_id="later", gist=dict(
        gist, summary="A later work finished.", ts="2027-01-01"))
    remote["words"].append(other)
    order = [f"{s}:{i}" for s, i, *_ in mf.floor_elements(snap)]
    levels = [mf.level_with(snap, mv.FULL_VIEW, order[:i]) for i in range(len(order) + 1)]
    for level in [*levels, *reversed(levels)]:
        gone = {s: set(ids) for s, ids in level.addressed}
        form = conv.group_form(group, gone)
        counted = group["key"] in gone.get("F6a", ())
        receipt = forms.form_counts(snap, level)
        if counted:
            assert receipt["emergency"]["conversation count"]["sources"] >= len(remote["words"])
            continue
        text = conv.render_group(group, gone.get("F6w", set()), gone.get("F7", set()), form)
        if form == 3:
            assert gist["summary"] not in text
            assert receipt["emergency"]["untold and older gists by count"]["sources"] >= 1
        else:
            replaced = any(w["id"] in gone.get("F6w", ()) for w in remote["words"][:2])
            assert text.count(work.first_sentence(gist["summary"])) == int(bool(form or replaced or remote_task))
            if form or replaced and not remote_task:
                address = row_range(remote["words"][0]["address"], remote["words"][1]["address"]) if form else gist["address"]
                assert f"[{address}]" in text


def test_a_room_range_takes_a_finished_work_by_its_address_only_and_its_gist_stands_once():
    """The range line took in every finished work at once: a room lost all its results the moment one line was too many. A work
    stands by its gist beside the range until it steps down to its own address; its gist then stands on its task's line."""
    snap, gist = completed_room()
    assert forms.stage_of(snap, "F7a", snap.room["room_id"]) == "room_ranges"
    assert forms.STAGES.index("physical_rows") < forms.STAGES.index("room_ranges") < forms.STAGES.index("owner")
    final = mf.level_with(snap, mv.FULL_VIEW, ["F2:work:done:final"])
    beside = mf.level_with(snap, final, ["F7a:" + snap.room["room_id"]])
    address = mf.level_with(snap, final, ["F2:bare:work:done:final"])
    aggregate = mf.level_with(snap, address, ["F7a:" + snap.room["room_id"]])
    task_count = mf.level_with(snap, mv.FULL_VIEW, ["F1:" + snap.room["lane2"][0]["first"]])
    for level in (task_count, final, beside, address, aggregate, final, task_count, mv.FULL_VIEW):
        text = mv._room_text(snap.room, dict(level.addressed))
        assert text.count(gist["summary"]) == 1
        assert ("work done]" in text) is (level in (final, beside, address)) and ("read by address" in text) is (level == address), level
        assert ("earlier rows, oldest first" in text) is (level == aggregate)
    assert forms.form_counts(snap, beside)["retold"]["works"] == {"lines": 1, "sources": 3}
    assert forms.form_counts(snap, address)["emergency"]["room addresses"] == {"lines": 1, "sources": 3}
    counts = forms.form_counts(snap, aggregate)
    assert counts["retold"]["task gists"] == {"lines": 1, "sources": 1}
    assert "works" not in counts["retold"]
    facts = mf.view_facts(snap, aggregate, window_tokens=200000, mode="low", allowances={})["floor"]
    assert facts["forms"] == counts
    assert "task gists" in mf.floor_note(aggregate, window_tokens=200000, mode="low", snapshot=snap)
    counted = mf.level_with(snap, aggregate, ["F1:" + snap.room["lane2"][0]["first"]])
    assert gist["summary"] not in mv._room_text(snap.room, dict(counted.addressed))


@pytest.mark.parametrize("remote", [False, True], ids=["two-terminals", "fold-read"])
def test_task_telling_is_built_from_the_same_gist_and_omitted_structurally(tmp_path, remote):
    from tests import _memory_inventory_shared as shared

    rooms = shared.world(tmp_path)
    chat = rooms["beta"] if remote else 1
    old, latest = "An earlier outcome.", "The final outcome holds. Its detail stays here."
    rows = [shared.msg("2026-10-20T01:00:00+00:00", "A substantial reply. " * 150,
                       chat_id=chat, direction="out", task_id="done"),
            shared.msg("2026-10-20T01:01:00+00:00", "Completed.", chat_id=chat, direction="system",
                       task_id="done", type="task_summary", summary_kind="terminal_root_projection", wake_summary=old),
            shared.msg("2026-10-20T01:02:00+00:00", "Completed again.", chat_id=chat, direction="system",
                       task_id="done", type="task_summary" if remote else "project_completion_summary",
                       summary_kind="terminal_root_projection", wake_summary=latest, fold_read=remote)]
    shared.append(tmp_path / "logs" / "chat.jsonl", *rows)
    task = {"id": "next-turn", "chat_id": 1, "_is_direct_chat": True}
    snap = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    if remote:
        group = next(g for g in snap.conversations if any(r["room_id"] == str(chat) for r in g["rooms"]))
        from ouroboros import memory_view_conversations as conv
        text = conv.render_group(group, set(), set(), 0)
        assert any(r["folds"] for r in group["rooms"]), [(r["room_id"], r["folds"]) for r in group["rooms"]]
        assert text.count(work.first_sentence(latest)) == 1
        projection = next(t for r in group["rooms"] for t in r["tasks"] if t["task"] == "done")
    else:
        level = mf.level_with(snap, mv.FULL_VIEW, ["F2:work:done:final"])
        text = mv._room_text(snap.room, dict(level.addressed))
        assert old not in text and text.count(latest) == 1
        projection = next(t for t in snap.room["lane2"] if t["task"] == "done")
        assert latest in projection["line"]
    assert "; host; task done]" in projection["line_without_gist"] and "get_task_result(" not in projection["line"]
    assert mv.render_room(snap).count("get_task_result(task_id=<task>)") == 2  # once in each block that shows tasks
    assert work.first_sentence(latest) not in projection["line_without_gist"]


@pytest.mark.parametrize("fixed", ["repeat", "place_fact"])
def test_repeat_and_place_fact_lines_have_no_individual_concession(fixed):
    from ouroboros import memory_view_conversations as conv

    group = syn.conversation(1, words=1)
    word = group["rooms"][0]["words"][0]
    word.update(line="A fixed fact of this place.", text="A fixed fact of this place.")
    word.update({"again": "row:earlier"} if fixed == "repeat" else {"kind": "place_fact"})
    snap = syn.snapshot(conversations=[group])
    assert not any(s == "F6w" for s, _i, *_rest in mf.floor_elements(snap))
    assert word["line"] in conv.render_group(group, set(), set(), 0)
    for form in (1, 2, 3):
        assert word["line"] not in conv.render_group(group, set(), set(), form)
    counted = mv.FloorLevel((("F6a", (group["key"],)),))
    assert word["line"] not in mv.render_room(snap, counted)
    assert "place facts" not in forms.form_counts(snap, counted)["host"]


def test_emergency_conversation_line_names_omitted_notes_only_when_present():
    from ouroboros import memory_view_conversations as conv

    for notes in (0, 2):
        group = syn.conversation(1, notes=notes)
        for form in (2, 3):
            text = conv.render_group(group, set(), set(), form)
            emergency = next((line for line in text.splitlines() if line.startswith("Emergency:")), "")
            assert bool(emergency) is bool(notes)
            assert ("2 notes by count" in emergency) is bool(notes)
            assert "0 notes" not in emergency and "0 untold" not in emergency  # rev_grok REV1 R4: a zero names nothing
    group = syn.conversation(1)
    group["rooms"][0]["tasks"] = [{"task": f"w{n}", "line": f"[t; host; task w{n}] Done", "pos": n, "gist": {
        "summary": f"Work {n} finished.", "address": f"row:2001@2026-09-0{n + 1}T00:00:00+00:00#{n:012x}",
        "ts": f"2026-09-0{n + 1}T00:00:00+00:00"}} for n in range(2)]
    text = conv.render_group(group, set(), set(), 3)
    assert "Emergency: 2 works, only the last gist shown." in text and "untold" not in text


@pytest.mark.parametrize("swap", [False, True], ids=["P-A", "P-B"])
def test_distance_order_has_two_adjacent_alternatives(monkeypatch, swap):
    snap, _ = completed_room()
    snap.conversations[0]["rooms"][0]["words"][0].pop("gist")
    stages = list(forms.STAGES)
    if swap:
        i = stages.index("work_final")
        stages[i:i+2] = reversed(stages[i:i+2])
        monkeypatch.setattr(forms, "STAGES", tuple(stages))
    order = [(s, i) for s, i, *_ in mf.floor_elements(snap)]
    assert order.index(("F2", "work:done:progress")) < order.index(("F6g", "all:project:2001"))
    assert (order.index(("F2", "work:done:final")) < order.index(("F6g", "last:project:2001"))) is not swap
    assert not any(s == "events" for s, _ in order)


def test_clean_guard_and_window_fact_use_the_same_ordinary_view():
    snap, _ = completed_room()
    level = mf.fit_memory_view(snap, frame(size(snap, mf.ordinary_level(snap)) + 10))
    assert {(s, i) for s, ids in level.addressed for i in ids} <= forms.ordinary_pairs(snap)
    assert not forms.form_counts(snap, level)["emergency"]
    assert forms.form_counts(snap, mf.fit_memory_view(snap, frame(0)))["emergency"]
    shown = mf.render_view_for_mode(snap, mode="low", owner_mode="max", window_tokens=200000,
        known_window=True, output_reserve=10000, non_memory_tokens=164999, ratio=1)
    assert shown.facts["floor"]["ordinary_unfit"]


def test_sole_task_gist_is_not_an_ordinary_fact():
    task = syn.task_line(0)
    task["gist"] = {"summary": "Only telling.", "room_id": "1", "address": task["last"]}
    task["line"] += " — summary: «Only telling.»"
    snap = syn.snapshot(room_facts={**syn.room(), "lane2": [task]})
    assert ("F1", task["first"]) not in forms.ordinary_pairs(snap)
    level = mf.fit_memory_view(snap, frame(0))
    assert forms.form_counts(snap, level)["emergency"]["sole task gists"] == {"lines": 1, "sources": 1}


@pytest.mark.parametrize("reply_here", [False, True])
def test_a_task_whose_only_rows_here_are_relay_notes_keeps_its_gist_until_a_counted_emergency(reply_here):
    """rev_fable REV2 F4: a relay note carries its sender's task id but is its own work (``relay:<address>``), so a
    task whose only rows here were such notes counted as answered: F1 took its line at the ordinary task-facts stage
    and its gist, printed nowhere, counted as a host fact. That gist is the task's sole telling here now; a task whose
    own reply stands here stays an ordinary fact beside its work."""
    task = syn.task_line(0)
    task.update(task="sender", gist={"summary": "Only telling.", "room_id": "1", "address": task["last"]})
    task["line"] += " — summary: «Only telling.»"
    rows = [dict(syn.spoken(1, "ouroboros", 400), task_id="sender", relay_summary="Passed on a limit.")]
    rows += [dict(syn.spoken(2, "ouroboros", 400), task_id="sender")] if reply_here else []
    room = {**syn.room(lane1=rows), "lane2": [task]}
    work.bind(room, [], {"sender": task["gist"]})
    snap = syn.snapshot(room_facts=room)
    assert rows[0]["work_id"] == "relay:" + rows[0]["address"]
    assert forms.stage_of(snap, "F1", task["first"]) == ("task_facts" if reply_here else "task_only")
    counts = forms.form_counts(snap, mf.fit_memory_view(snap, frame(0)))
    if reply_here:
        assert counts["host"]["task facts"] == {"lines": 1, "sources": 1} and "sole task gists" not in counts["emergency"]
    else:
        assert counts["emergency"]["sole task gists"] == {"lines": 1, "sources": 1} and "task facts" not in counts["host"]
        assert ("F1", task["first"]) not in forms.ordinary_pairs(snap)


def test_return_keeps_an_oldest_prefix_of_counted_conversations():
    groups = [syn.conversation(i, words=3, word_chars=n) for i, n in enumerate([40, 8000, 30, 4000, 500])]
    snap = syn.snapshot(conversations=groups)
    all_counted = mv.FloorLevel((("F6a", tuple(g["key"] for g in groups)),))
    for bound in range(size(snap, all_counted) + 20, size(snap), 300):
        level = mf.fit_memory_view(snap, frame(bound))
        chosen = [i for i, g in enumerate(groups) if g["key"] in dict(level.addressed).get("F6a", ())]
        assert chosen == list(range(len(chosen)))


def test_unread_summary_does_not_block_return_of_nearest_conversations():
    groups = [syn.conversation(i, words=5, word_chars=1000) for i in range(10)]
    snap = syn.snapshot(conversations=groups)
    keys = tuple(g["key"] for g in groups)
    restored = mv.FloorLevel((("F6g", keys), ("F6a", (*keys[:-1], "unread"))))
    bound = size(snap, restored) + 60
    level = mf.fit_memory_view(snap, frame(bound))
    chosen = dict(level.addressed).get("F6a", ())
    assert "unread" in chosen
    counted = [i for i, key in enumerate(keys) if key in chosen]
    assert 0 < len(counted) < len(keys)
    assert counted == list(range(len(counted)))
    assert size(snap, level) <= bound


def test_unread_summary_is_not_taken_without_a_saving():
    group = syn.conversation(1, words=1, word_chars=1000)
    group["rooms"][0]["words"][0].update(address="row:a", author="Ann", text="Hello.\n" + "A later paragraph. " * 20)
    snap = syn.snapshot(conversations=[group])
    counted = mv.FloorLevel((("F6a", (group["key"],)),))
    global_line = mv.FloorLevel((("F6a", (group["key"], "unread")),))
    assert size(snap, global_line) >= size(snap, counted)
    level = mf.fit_memory_view(snap, frame(0))
    assert "F6a" not in dict(level.addressed)  # nor is the count of a single conversation, heavier than its own line
    assert size(snap, level) < size(snap, counted)


def test_two_protected_replies_yield_after_room_emergencies_before_counts():
    rows = [dict(syn.spoken(i, "ouroboros", 4000), protected_reply=i in (0, 2)) for i in range(3)]
    groups = [syn.conversation(0, words=2, word_chars=3000)]
    groups[0]["rooms"][0]["words"][0].update(rank=1)
    snap = syn.snapshot(room_facts=syn.room(lane1=rows), conversations=groups)
    order = [(s, i) for s, i, *_ in mf.floor_elements(snap)]
    first_count = order.index(("F6a", groups[0]["key"]))
    for row in (rows[0], rows[2]):
        assert order.index(("F2", rows[1]["address"])) < order.index(("F2", row["address"])) < first_count
    boundary = mf.level_with(snap, mv.FULL_VIEW, [f"{s}:{i}" for s, i in order[:order.index(("F2", rows[0]["address"]))]])
    text = mv.render_room(snap, boundary)
    assert rows[0]["line"] in text and rows[2]["line"] in text and rows[1]["line"] not in text


def test_my_last_reply_uses_the_works_room_while_the_window_holds_it():
    """"Send this" means nothing without the reply it points to. Where my human's open words alone exceed the start's
    room, every older form is taken and that bound is still missed: my last reply then stands whole beside those words,
    in the room kept for the work, and yields before them only to the window itself, a refusal's deficit or Nano's number."""
    from ouroboros.memory_forms import mark_reply_protection

    rows = [syn.said(i, "ouroboros" if i % 2 else "human", syn.prose(2_000), owner_side=not i % 2) for i in range(9)]
    mark_reply_protection(rows, {})
    people, mine, last = [r for r in rows if r["kind"] == "human"], [r for r in rows[1:6:2]], rows[7]
    assert last["protected_reply"] and rows[8]["immune"] and not any(r["protected_reply"] for r in mine)
    snap = syn.snapshot(room_facts=syn.room(lane1=rows), story=syn.pages(2, 3_000), conversations=[syn.conversation(1, words=2)])

    def shown(physical, saving=0, budget=None):
        level = mf.fit_memory_view(snap, {"margin": 100, "physical": physical, "budget": budget}, saving=saving)
        text = mv.render_room(snap, level)
        assert not any(r["line"] in text for r in mine) and "F6a" in dict(level.addressed)  # what is older gave its place
        return level, last["line"] in text, all(r["line"] in text for r in people)

    level, reply, words = shown(10**9)
    assert reply and words and size(snap, level) > 100
    whole = size(snap, level)
    assert shown(whole)[1:] == (True, True)
    assert shown(whole - 1)[1:] == (False, True)  # the window: my reply before my human's words
    assert shown(10**9, budget=100)[1:] == (False, True)
    assert shown(10**9, saving=10**9)[1:] == (False, True)


def test_a_row_no_longer_than_its_address_keeps_its_words_unless_a_range_holds_it():
    """A short row has no opening form (that line would be longer), and its bare address is longer than the row too: such
    an address told less in more characters, and after a refusal my short last reply went back to it, so the request grew
    and was counted again. It goes back where no range came, for my rows and other people's alike. A range costs a row
    nothing and still holds the short ones; a longer row goes by its address as before."""
    def rows(lane, saving=0, kept=mv.FULL_VIEW):
        snap = syn.snapshot(room_facts=syn.room(lane1=lane))
        level = mf.fit_memory_view(snap, {"margin": 0, "physical": 0, "budget": None}, saving=saving, kept=kept)
        text = mv.render_room(snap, level)
        assert size(snap, level) <= size(snap, kept)  # no walk makes the view longer
        return level, dict(level.addressed), [row["line"] in text for row in lane]

    short = [syn.said(i, ("ouroboros", "program")[i % 2], "Done.", owner_side=False) for i in range(40)]
    long = syn.said(40, "ouroboros", syn.prose(900), owner_side=False)
    level, taken, whole = rows([short[1], long])
    assert whole == [True, False] and taken == {"F2": ("bare:" + long["address"],)}
    assert rows([short[1], long], saving=10**6, kept=level)[0] == level  # a refusal finds nothing more to take
    for few in (1, 2, 3):  # one range line is longer than these rows, though not than their addresses
        assert rows(short[:few])[1:] == ({}, [True] * few)
    _level, taken, whole = rows(short)
    assert not any(whole) and taken["F7a"] == ("1",) and len(taken["F2"]) == len(taken["F7p"]) == 20


def test_ladder_override_rebuilds_table_with_only_requested_steps(monkeypatch):
    snap = syn.snapshot(story=syn.pages(2, 3000), room_facts=syn.room(lane1=[syn.spoken(1, "ouroboros", 1000)]))
    all_elements = mf.floor_elements(snap)
    monkeypatch.setattr(mf, "LADDER", ("F5",))
    assert mf.floor_elements(snap) == tuple(e for e in all_elements if e[0] == "F5")
    assert set(dict(mf.fit_memory_view(snap, frame(0)).steps)) == {"F5"}


def test_no_empty_unread_element_and_one_window_line_for_many_rooms():
    groups = [syn.conversation(i, words=2) for i in range(3)]
    snap = syn.snapshot(conversations=groups)
    level = mv.FloorLevel((("F6a", (*(g["key"] for g in groups), "unread")),))
    text = mv.render_room(snap, level)
    assert text.count("Emergency window form:") == 1 and "6 words without recorded consideration" in text
    counts = forms.form_counts(snap, level)
    assert counts["window"]["unread count"] == {"lines": 1, "sources": 6} and "unread" not in counts["host"]
    dry = syn.snapshot(conversations=[syn.conversation(3)])
    assert ("F6a", "unread") not in {(s, i) for s, i, *_ in mf.floor_elements(dry)}


def test_final_counts_cover_sources_without_counting_swallowed_forms():
    room = syn.room(lane1=[syn.spoken(i, "ouroboros", 3000) for i in range(8)], notes=1, legacy=1, legacy_chars=500)
    pages = syn.pages(3, 3000)
    pages[0].update(kind="account", selection="selected-account", sources=[])
    pages[1].update(kind="part", lead_rule=1)
    snap = syn.snapshot(room_facts=room, story=pages, conversations=[syn.conversation(1, words=2, owner=True)])
    level = mf.fit_memory_view(snap, frame(0))
    counts = forms.form_counts(snap, level)
    assert "room openings" not in counts["emergency"]
    assert counts["emergency"]["room ranges"] == {"lines": 1, "sources": 8}
    facts = mf.view_facts(snap, level, window_tokens=200000, mode="low", allowances={})["floor"]
    assert facts["forms"] == counts and "holding" not in facts
    note = mf.floor_note(level, window_tokens=200000, mode="low", snapshot=snap)
    assert all(x in note for x in ("my telling", "host facts", "emergency without", HOLDER))


def test_the_floor_note_names_a_sole_task_gist_lost_even_without_another_cut():
    snap, _gist = completed_room()
    snap.room["lane1"] = []
    task = snap.room["lane2"][0]
    level = mv.FloorLevel((("F1", (task["first"],)),))
    for chosen in (mv.FULL_VIEW, level):
        note = mf.floor_note(chosen, snapshot=snap, mode="low", window_tokens=200000)
        assert note == ("" if not chosen.addressed else "### Physical floor\nLow cuts for the window (200000 tokens). Reduced forms — "
                        "my telling: none; host facts: none; emergency without my telling: sole task gists: 1 lines/1 sources. "
                        f"Read sources with memory_read. {HOLDER}")
    # The same line where the work's replies here still carry its gist lost nothing: there is no cut to name.
    snap, _gist = completed_room()
    told = mv.FloorLevel((("F1", (snap.room["lane2"][0]["first"],)),))
    assert mf.floor_note(told, snapshot=snap, mode="low", window_tokens=200000) == ""


@pytest.mark.parametrize("cause", ["crowded", "route", "held"])
def test_a_start_memory_lowered_without_a_cut_names_its_measure_and_no_forms(cause):
    from tests.test_memory_low_start import _room
    snap = syn.snapshot(story=syn.pages(1, 500))
    text = mf.floor_note(mv.FULL_VIEW, snapshot=snap, window_tokens=1000000, mode="low",
                         lowered_from="max", max_room=_room(cause))
    assert "The host's measure of this start: " in text and "Reduced forms" not in text and HOLDER not in text


def test_unread_words_by_count_are_the_windows_emergency_and_no_failure_of_my_telling():
    group = syn.conversation(1, words=2)
    snap = syn.snapshot(conversations=[group])
    unread = mv.FloorLevel((("F6a", (group["key"], "unread")),))
    text = mf.floor_note(unread, snapshot=snap, window_tokens=200000, mode="low")
    assert "conversation count" in forms.form_counts(snap, unread)["emergency"]
    assert "Window emergency over unread words: unread count: 1 lines/2 sources; not a failure of my telling." in text


def test_view_facts_do_not_publish_working_parts_and_keep_the_note_bytes(tmp_path):
    from types import SimpleNamespace
    from ouroboros import observability, working_checkpoint_encoding

    snap = syn.snapshot(story=syn.pages(3, 40))
    level = mv.FloorLevel((("F5l", ("page-000",)),))
    note = (
        "### Physical floor\n"
        "Low cuts for the window (200000 tokens). Reduced forms — my telling: none; host facts: none; "
        f"emergency without my telling: story openings: 2 lines/1 sources. Read sources with memory_read. {HOLDER}"
    )
    assert mf.floor_note(level, window_tokens=200000, mode="low", snapshot=snap).encode() == note.encode()
    ctx = SimpleNamespace(drive_root=tmp_path, task_id="receipt", task_attempt=1)
    state = {"messages": [{"role": "user", "content": "Frozen working message"}], "trace": {}}
    encode = observability._json_bytes
    assert working_checkpoint_encoding.encode_working(ctx, tmp_path, state, encode)[2] == 1
    for candidate in (mv.FULL_VIEW, level, mf.fit_memory_view(snap, frame(0))):
        facts = mf.view_facts(snap, candidate, window_tokens=200000, mode="low", allowances={})
        state["trace"]["memory_view"] = facts
        _data, _whole, written = working_checkpoint_encoding.encode_working(ctx, tmp_path, state, encode)
        assert written == 0, "view facts (including forms and counts) must stay inline"


@pytest.mark.parametrize("row,author,task", [
    ({"task_id": "direct"}, {}, "direct"),
    ({"transport": {"origin": {"task_id": "origin"}}}, {}, "origin"),
    ({"type": "relay_entry", "task_id": "recipient", "relay": {"sender": {"task_id": "sender"}}}, {}, "sender"),
    ({"type": "relay_entry", "task_id": "recipient"}, {}, ""),
    ({"task_id": "arrival-turn"}, {"via": "own_account"}, ""),
    ({"type": "presence_delivery", "direction": "out", "transport": {"origin": {"task_id": "sender"}}}, {}, "sender"),
])
def test_work_key_is_the_author_not_a_relay_recipient(row, author, task):
    assert work.speech_facts(row, author)["task_id"] == task


OWNER_LIMIT = "Do not touch the invoices until Friday; only the March batch may move."


def _relayed_limit(root, *, quoted):
    """My human speaks in Main and that row is sealed by a page; the mind then relays a note into a Project's
    running work with a one-line summary, quoting those words or not. The Project root's captured view."""
    import dataclasses
    import json
    from ouroboros import dialogue_store as ds, memory_inventory
    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.owner_relay import owner_quote, relay_envelope
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from ouroboros.task_results import write_task_result
    from ouroboros.tools.chronicle import _chronicle_write
    from tests import _memory_inventory_shared as shared
    from tests.test_late_review_marks import _ctx
    shared.world(root)
    beta = create_project(root, "beta", name="Beta")
    write_task_result(root, "recipient", "running", chat_id=1, title="recipient")
    bind_task_to_project(root, "recipient", beta["id"], beta["chat_id"], origin={"absent": "system"})
    owner = {"chat_id": 1, "direction": "in", "ts": "2026-10-01T00:01:00Z", "client_message_id": "owner-limit",
             "text": OWNER_LIMIT}
    ds.append(root, "chat", owner)
    relay = {"chat_id": beta["chat_id"], "direction": "out", "type": "relay_entry", "task_id": "recipient",
             "ts": "2026-10-01T00:02:00Z", "client_message_id": "relay:limit:recipient",
             "text": "A limit from my human for this work. " + "Context of the note. " * 40,
             "relay": {**relay_envelope("limit", [owner_quote(root, owner)] if quoted else [], chat_id=1,
                                        summary="Passed on a limit about invoices."), "sender": {"task_id": "teller"}}}
    ds.append(root, "chat", relay)
    ds.append(root, "chat", {"chat_id": beta["chat_id"], "direction": "out", "task_id": "recipient",
                             "root_task_id": "recipient", "delegation_role": "root", "ts": "2026-10-01T00:05:00Z",
                             "text": "Working on the batch now. " + "More. " * 60})
    his = [format_address(entry[0]) for entry in memory_inventory.open_room_rows(root, "1") if entry[1]["direction"] == "in"]
    sealed = json.loads(_chronicle_write(read_everything(_ctx(root, "root0001")), kind="page", room_id="1",
                                         text="The owner set a limit for the Beta work. Details in the rows.",
                                         covers={"to": format_address(row_address(owner))}, told=his))
    assert sealed["ok"], sealed
    snap = mv.capture_memory_view(root, {"id": "recipient", "chat_id": beta["chat_id"]}, dataclasses.replace(
        mv.ROLE_DEFAULTS["integrator"], room_id=str(beta["chat_id"])))
    return snap, next(r for r in snap.room["lane1"] if r["address"] == format_address(row_address(relay)))


@pytest.mark.parametrize("quoted", [True, False], ids=["owner-quoted", "note-only"])
def test_a_relay_quoting_my_humans_words_keeps_them_whole_at_every_ordinary_stage(tmp_path, quoted):
    """rev_fable REV2 F1: a relay's summary became the gist of the row that also holds my human's quoted words, so a
    clean start replaced them by the relay summary when their own row was sealed. Such a relay belongs to no work and
    stands whole through the ordinary stages, and past them while the room kept for the work can pay for it. Where a window
    keeps no such room it is a row of the talk like any other. A note quoting nobody still folds into its own summary."""
    from ouroboros.chat_chain import short_address

    snap, row = _relayed_limit(tmp_path, quoted=quoted)
    ordinary = mf.ordinary_level(snap)
    text = mv.render_story(snap, ordinary) + "\n" + mv.render_room(snap, ordinary)
    assert text.count(OWNER_LIMIT) == int(quoted) and text.count(short_address(row["address"], row["seq"])) >= 1
    assert text.count("«Passed on a limit about invoices.»") == int(not quoted)
    assert ("owner_quoted" in row, "gist" in row) == (quoted, not quoted)
    if quoted:
        assert not mf.form_counts(snap, ordinary)["emergency"] and row["line"] in text
        # rev_opus REV3D: past the ordinary stages the relay's opening and address yield with my human's words, last.
        assert {forms.stage_of(snap, "F2", ident) for ident in (row["address"], "bare:" + row["address"])} == {"owner"}
        whole = mf.tokens_of(mv.story_chars(snap)) + mf.tokens_of(mv.room_chars(snap))
        def fit(short, physical=None):  # the window itself presses, unless a wider ``physical`` leaves it the work's room
            fitted = mf.fit_memory_view(snap, {"margin": whole - short, "physical": physical or whole - short, "budget": None})
            return dict(fitted.addressed), mv.render_story(snap, fitted) + "\n" + mv.render_room(snap, fitted)
        last = snap.room["lane1"][-1]
        assert last["protected_reply"]
        # The work's room pays for my last reply and for the relay, however little the rest of the window holds.
        for short in (150, 1200):
            taken, shown = fit(short, physical=10**9)
            assert OWNER_LIMIT in shown and last["line"] in shown and "F2" not in taken, taken
        assert len(taken["F6a"]) == 3
        # Without it (a running view that narrows) forms of earlier stages pay for a short gap: my story, the other rooms'
        # lines. Below my tellings the rows of the talk have their turns from the newest: my last reply, then this older relay.
        for short, copy, reply in ((100, True, True), (150, False, True), (1200, False, False)):
            taken, shown = fit(short)
            assert (OWNER_LIMIT in shown, last["line"] in shown) == (copy, reply), (short, taken)
    else:
        assert mf.form_counts(snap, ordinary)["retold"]["works"]["sources"] == 1 and row["line"] not in text


def test_two_finished_threads_keep_their_gists_and_unread_fold_owner_lines():
    from ouroboros import memory_view_conversations as conv
    groups = [syn.conversation(i, words=2, word_chars=2000) for i in (1, 2)]
    summaries = {}
    for i, group in enumerate(groups):
        room = group['rooms'][0]
        own = room['words'][0]
        own.update(kind='ouroboros', task_id=f'task-{i}')
        task = dict(syn.task_line(i), task=f'task-{i}')
        gist = dict(summary=f'Unique result {i}. More detail.', room_id=room['room_id'],
                    address=task['last'], ts=task['last_ts'])
        task['line'] += ' — summary: «' + gist['summary'] + '»'
        room['tasks'] = [task]
        summaries[f'task-{i}'] = gist
    group = {**groups[0], 'rooms': [g['rooms'][0] for g in groups]}
    room = group['rooms'][0]
    room['folded'] = dict(task='previous-work', sentence='A previous reading settled.', ts=room['words'][0]['ts'],
                          count=3, **{'from': 'row:old-first', 'to': 'row:old-last'})
    owner = dict(syn.conversation(9, words=1, owner=True)['rooms'][0]['words'][0])
    room['words'].append(owner)
    work.bind(None, [group], summaries)
    snap = syn.snapshot(conversations=[group])
    for form in (1, 2, 3):
        text = conv.render_group(group, set(), set(), form)
        assert text.count('No recorded consideration:') == (1 if form == 3 else 2)  # the last form: one line of a kind
        assert '3 words read and folded' in text and owner['line'] in text
        assert 'Unique result 1.' in text and ('Unique result 0.' in text) is (form != 3)
        assert 'More detail.' not in text
    level = mv.FloorLevel((('F6g', ('last:' + group['key'],)), ('F6a', (group['key'],))))
    counts = forms.form_counts(snap, level)
    text = mv.render_room(snap, level)
    assert 'read-and-folded rows by count' in text and 'previous reading' not in text
    assert 'last gist' not in counts['emergency'] and 'read and folded' not in counts['retold']
    assert counts['host']['unread'] == {'lines': 1, 'sources': 2}
    assert counts['emergency']['conversation count']['lines'] == 1


def many_rooms(count, *, told=False):
    """An outside conversation of ``count`` rooms, each with all that has a line of its own there: two words nobody
    considered, three folds, a task without a gist and, unless all of it is ``told``, a notice of the host, a note and a
    reply of mine that no telling holds. In the last room neither my human nor I spoke."""
    rooms = []
    for n in range(count):
        room = syn.conversation(100 + n, words=4, notes=1)['rooms'][0]
        room['words'][2].update(kind='host', rank=1)
        room['words'][3].update(kind='ouroboros')
        room['tasks'] = [syn.task_line(n, room['room_id'])]
        room['folds'] = [dict(task=f'read-{n}-{i}', sentence=f'Reading {i} of room {n} settled. More of it.', count=3 + i,
                              ts=syn._ts(90 + i, (n * 7) % count), first_ts=syn._ts(80, n), last_ts=syn._ts(80, n),
                              **{'from': f"row:{room['room_id']}@a{i}", 'to': f"row:{room['room_id']}@b{i}"}) for i in range(3)]
        rooms.append(room)
        if told or n == count - 1:
            del room['words'][3]
        if told:
            del room['words'][2]
            room['notes'] = []
    rooms[-1]['overheard'] = True
    return dict(syn.conversation(99), key='place:many', label='Many rooms', place=True, rooms=rooms, catalogue_start=40)


EVERY_ROOM = "memory_read(room_id='*', start=40)"
KINDS = {'conversation_host': ('host notices',), 'conversation_fold': ('read and folded',), 'conversation_tasks': ('tasks without gist',),
         'conversation_unread': ('unread', "unread in rooms without my human's word or my reply")}


def drawn_kinds(group, *gone):
    """The block, how many lines of each of ``KINDS`` it draws and from which sources, as it says of its own lines, and how
    many lines the receipt counts."""
    from ouroboros.memory_form_facts import memory_composition

    snap, level = syn.snapshot(conversations=[group]), mv.FloorLevel(tuple(gone))
    counts, lines, sources = forms.form_counts(snap, level), dict.fromkeys(KINDS, 0), {kind: [] for kind in KINDS}
    for part in memory_composition(snap, level)['blocks']['room']['parts']:
        if part['kind'] in KINDS:
            lines[part['kind']] += part['line_joins'] + 1
            sources[part['kind']] += part['sources']
    receipt = {kind: sum(counts[place].get(name, {}).get('lines', 0) for place in ('host', 'retold') for name in names)
               for kind, names in KINDS.items()}
    return mv.render_room(snap, level), lines, sources, receipt


@pytest.mark.parametrize('told', [False, True], ids=['with untold words', 'all of it told'])
@pytest.mark.parametrize('count', [2, 200])
def test_a_conversation_of_hundreds_of_rooms_has_one_line_of_each_kind_in_its_last_form(count, told):
    """Each room kept its own lines of unread words, folds, notices and tasks there: one place of hundreds of rooms weighed more
    than all other conversations together. Each kind is one line now, whose numbers are of all the rooms and whose reader
    names every one of them. The forms before it keep a line for each room, and where all is told there is a last form too."""
    from ouroboros.memory_view_conversation_forms import floor_steps, render_group

    group = many_rooms(count, told=told)
    key, first, last = group['key'], group['rooms'][0]['room_id'], group['rooms'][-1]['room_id']
    listed = {ident: short for ident, _whole, short in floor_steps([group])['F6g']}
    assert list(listed) == ([key, 'last:' + key] if told else ['all:' + key, 'last:' + key])
    assert listed['last:' + key] == render_group(group, set(), set(), 3)
    lines = listed['last:' + key].splitlines()
    newest = max(range(count), key=lambda n: (n * 7) % count)
    fold = next(n for n, line in enumerate(lines) if f'«Reading 2 of room {newest} settled. More of it.»: 5 words read and folded' in line)
    assert lines[fold + 1] == f'{3 * count - 1} more folds of {12 * count - 5} words read and folded; {EVERY_ROOM}'
    unread, overheard, tasks = lines[fold - 1], lines[fold + 2], lines[fold + 3]
    assert tasks == f'{count} tasks without a gist; {EVERY_ROOM}' and lines[0].endswith(EVERY_ROOM)
    assert lines[1:fold - 1] == ([] if told else [
        f'Emergency: {count - 1} untold rows; {count} notes by count.', f'{count} host notices; {EVERY_ROOM}'])
    assert unread.startswith(f'No recorded consideration: {2 * count - 2} words')
    if count == 2:  # one room alone holds them: its own run of rows
        assert f'row:{first}@' in unread and 'memory_read(' not in unread
    else:
        assert f'in {count - 1} rooms; ' in unread and unread.endswith(EVERY_ROOM)
    assert ', in 1 room with no recorded word' in overheard and overheard.endswith(f"memory_read(room_id='{last}', rows=true)")

    def held(kind, name):  # every room's own
        return sorted((room['room_id'], item[name]) for room in group['rooms'] for item in room[kind])
    human = {word['id'] for room in group['rooms'] for word in room['words'] if word['kind'] == 'human'}
    every = {'conversation_host': [pair for pair in held('words', 'id') if 'host' in {
                 word['kind'] for room in group['rooms'] for word in room['words'] if word['id'] == pair[1]}],
             'conversation_fold': held('folds', 'task'), 'conversation_tasks': held('tasks', 'task'),
             'conversation_unread': [pair for pair in held('words', 'id') if pair[1] in human]}
    # The receipt counts the lines the block draws, and the block names every row and room behind them, in each form.
    for gone, rooms in ((None, count), (('F6g', (key if told else 'all:' + key,)), count), (('F6g', ('last:' + key,)), 1), (('F6a', (key,)), 1)):
        _shown, drawn, sources, receipt = drawn_kinds(group, *([gone] if gone else []))
        whole, counted = gone is None, gone is not None and gone[0] == 'F6a'
        assert receipt == drawn == {
            'conversation_host': 0 if whole or counted or told else rooms, 'conversation_fold': 0 if counted else 2 * rooms,
            'conversation_tasks': 0 if whole or counted else rooms, 'conversation_unread': 0 if whole else 2 if rooms == 1 else count}, gone
        for kind, lines_drawn in drawn.items():
            named = [(source['room_id'], source.get('id') or source.get('task')) for source in sources[kind]]
            assert sorted(named) == (every[kind] if lines_drawn else []), (gone, kind)
        if gone == ('F6g', ('last:' + key,)):
            assert sources['conversation_fold'][-1]['task'] == f'read-{newest}-2'  # the one that is drawn stands last
    shown, drawn, _sources, receipt = drawn_kinds(group, ('F6a', (key, 'unread')))
    assert drawn['conversation_unread'] == 1 and not receipt['conversation_unread'] and f'{2 * count} words without recorded consideration' in shown


def test_the_lines_drawn_once_follow_nothing_that_yields_beside_them():
    """The lines of a conversation's shorter forms are drawn once for all the measures of a fit. My human's words there stand
    whole, by their first words or as one of the count beside the same lines, and a counted conversation has its own."""
    group = many_rooms(5)
    theirs = [syn.conversation(100 + n, words=1, owner=True, word_chars=900)['rooms'][0]['words'][0] for n in (0, 2)]
    for n, word in zip((0, 2), theirs):
        word.update(id=f"{word['id']}-mine", pos=word['pos'] + 50)
        group['rooms'][n]['words'].append(word)
    key, ids = group['key'], [word['id'] for word in theirs]
    levels = [mv.FloorLevel(tuple(pair for pair in (('F6g', form), ('F7', mine), ('F6a', counted)) if pair[1]))
              for mine in ((), (ids[0],), tuple(ids), (f'count:{ids[0]}', ids[1]), tuple(f'count:{ident}' for ident in ids))
              for form, counted in ((('all:' + key,), ()), (('last:' + key,), ()), ((), (key,)), ((), (key, 'unread')), ((), ()))]
    warm = syn.snapshot(conversations=[group])
    for level in [*levels, *reversed(levels)]:
        assert mv.render_room(warm, level) == mv.render_room(syn.snapshot(conversations=[deepcopy(group)]), level), level.addressed
    counted = mv.render_room(warm, mv.FloorLevel((('F6a', (key,)),)))
    named = [line.startswith('Many rooms: ') for line in counted.splitlines() if 'No recorded consideration:' in line]
    assert named == [False, True]  # the run of each says its chat or its reader; the others' line has only the name to go by


@pytest.mark.parametrize('told', [False, True], ids=['with untold words', 'all of it told'])
def test_a_conversation_of_many_rooms_takes_no_line_from_the_others_and_more_room_shows_more_of_them(told):
    """The line of a conversation of many rooms weighed as many lines as it has rooms. Where the window left just enough
    room for it, it came back first and took the whole part of my other conversations: of 25 rooms, it left 3 of the others
    by a line where a window a little tighter had shown 28."""
    others = [syn.conversation(n, words=2, notes=1, word_chars=900) for n in range(60)]
    talk = [syn.spoken(n, 'ouroboros' if n % 2 else 'human', 700) for n in range(120)]
    shown = {}
    for count in (2, 25):
        snap = syn.snapshot(room_facts=syn.room(lane1=talk), story=syn.placed_pages(20, 1_500),
                            conversations=[*others, many_rooms(count, told=told)])
        for bound in range(14_000, 27_000, 3_000):
            counted = dict(mf.fit_memory_view(snap, {'margin': bound, 'physical': 10**9, 'budget': None}).addressed).get('F6a', ())
            shown.setdefault(count, []).append(sum(group['key'] not in counted for group in others))
    assert shown[25] == sorted(shown[25]) and shown[25][-1] > 40, shown
    assert all(abs(few - many) <= 2 for few, many in zip(shown[2], shown[25])), shown


def test_the_lines_of_many_rooms_read_right_in_a_view_saved_before_they_named_their_parts():
    """Such a view kept no place in the room catalogue, no author of a row and one fold a room; a row may have no time."""
    from ouroboros.memory_view_conversation_forms import render_group

    group = many_rooms(3)
    del group['catalogue_start']
    for room in group['rooms']:
        room['folded'] = room.pop('folds')[-1]
    row = group['rooms'][0]['words'][0]
    row.update(ts=None, head=f"[time not recorded; Sasha; {row['address']}]")
    text = render_group(group, set(), set(), 3)
    assert '4 words from 1 person, ' in text and 'None' not in text and text.count("memory_read(room_id='*')") == 5
    assert '2 more folds of 10 words read and folded' in text
    for room in group['rooms']:
        for word in room['words']:
            word.update(ts=None, head=f"[time not recorded; Sasha; {word['address']}]")
    counted = mv.render_room(syn.snapshot(conversations=[group]), mv.FloorLevel((('F6a', (group['key'], 'unread')),)))
    assert ', 3 rooms, time not recorded; latest by Sasha at a time not recorded: ' in counted and 'None' not in counted


def test_capture_protects_last_outgoing_and_reply_target_of_unanswered_owner(tmp_path):
    from tests import _memory_inventory_shared as shared
    from tests.test_chronicle_tools import addr
    shared.world(tmp_path)
    first = shared.msg('2026-10-20T01:00:00+00:00', 'Earlier answer.', direction='out', task_id='reply-a')
    last = shared.msg('2026-10-20T01:02:00+00:00', 'Latest answer.', direction='out', task_id='reply-b')
    ask = shared.msg('2026-10-20T01:03:00+00:00', 'Explain the earlier answer.', reply_to={'address': addr(first)})
    shared.append(tmp_path / 'logs' / 'chat.jsonl', first, last, ask)
    task = {'id': 'next-turn', 'chat_id': 1, '_is_direct_chat': True}
    snap = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    protected = {r['address'] for r in snap.room['lane1'] if r.get('protected_reply')}
    assert protected == {addr(first), addr(last)}
    assert next(r for r in snap.room['lane1'] if r['address'] == addr(ask))['immune']


def test_a_record_without_a_first_sentence_cannot_be_an_ordinary_lead():
    room = syn.room(notes=1)
    room['notes'][0].update(text='', lead_rule=1)
    snap = syn.snapshot(room_facts=room)
    ident = room['notes'][0]['id']
    assert ('F8', ident) not in forms.ordinary_pairs(snap)
    counts = forms.form_counts(snap, mv.FloorLevel((('F8', (ident,)),)))
    assert not counts['retold'] and counts['emergency']['notes openings']['sources'] == 1


def test_report_counts_a_work_telling_and_fold_read_once_in_each_visible_form():
    from devtools.context_fit_report import view_counts

    snap, _ = completed_room()
    remote = snap.conversations[0]['rooms'][0]
    remote['folded'] = dict(task='earlier', sentence='An earlier reading settled.', ts='2026-10-01',
                            count=3, **{'from': 'row:old-first', 'to': 'row:old-last'})
    whole = view_counts(snap, mv.FULL_VIEW)['retellings']
    assert whole == {'task summary': 2, 'fold_read': 1}
    for suffix in ('progress', 'final'):
        level = mf.level_with(snap, mv.FULL_VIEW, ['F2:work:done:' + suffix])
        assert view_counts(snap, level)['retellings'] == {'task summary': 1, 'works': 1, 'fold_read': 1}
    counted = mv.FloorLevel((('F6a', (snap.conversations[0]['key'],)),))
    assert view_counts(snap, counted)['retellings'] == {'task summary': 1}
    task_count = mf.level_with(snap, mv.FULL_VIEW, ['F1:' + snap.room['lane2'][0]['first']])  # the gist line stays
    assert view_counts(snap, task_count)['retellings'] == {'task summary': 2, 'fold_read': 1}
    assert view_counts(snap, task_count)['host_facts'] == {'earlier tasks': 1}


@pytest.mark.parametrize("form", [1, 2, 3])
def test_conversation_lines_keep_quiet_rooms_only_in_the_identity_count(form):
    from ouroboros import memory_view_conversations as conv
    group = syn.conversation(1, words=1, notes=1)
    group["rooms"][0]["notes"][0]["lead_rule"] = 1
    quiet = syn.conversation(2, engaged=False)["rooms"][0]
    group["rooms"].append(quiet)
    full = conv.render_group(group, set(), set(), 0)
    line = conv.render_group(group, set(), set(), form)
    assert quiet["silent"] in full
    assert quiet["silent"] not in line and quiet["label"] not in line
    assert "1 other;" in line
    assert "0 works" not in line
    snap = syn.snapshot(conversations=[group])
    ident = ("" if form == 1 else "all:" if form == 2 else "last:") + group["key"]
    counts = forms.form_counts(snap, mv.FloorLevel((("F6g", (ident,)),)))
    assert "silent rooms" not in counts["host"]


def test_repeats_never_add_unread_sources_but_unconsidered_words_do():
    from ouroboros import memory_view_conversations as conv
    for genuine in (False, True):
        group = syn.conversation(1, words=2)
        remote = group["rooms"][0]
        remote["words"][0].update(again="row:earlier", line="Already delivered here.")
        if not genuine:
            remote["words"].pop()
        snap = syn.snapshot(conversations=[group])
        for form in (1, 2, 3):
            text = conv.render_group(group, set(), set(), form)
            assert ("No recorded consideration: 1 words;" in text) is genuine
            assert "2 words;" not in text
        for aggregate in (False, True):
            level = mv.FloorLevel((("F6a", (group["key"], "unread") if aggregate else (group["key"],)),))
            counted = forms.form_counts(snap, level)
            entry = counted["window"].get("unread count") if aggregate else counted["host"].get("unread")
            assert (entry or {}).get("sources", 0) == int(genuine)


@pytest.mark.parametrize("kind", ["work", "gist", "unread"])
@pytest.mark.parametrize("number", [1, 2])
def test_compact_source_heads_read_the_named_rows_and_introduce_the_reader_once(tmp_path, kind, number):
    import re
    from ouroboros.chat_chain import format_address, full_address, parse_address, row_address
    from ouroboros import memory_view_conversations as conv
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    shared.world(tmp_path)
    room_id = 1 if kind == "work" else 777
    rows = [shared.msg(f"2026-10-20T01:0{i}:00+00:00", f"Source message {i}. " * 80, chat_id=room_id,
                      direction="in" if kind == "unread" else "out", task_id="done",
                      **({"source": "presence:telegram", "transport": {"provider": "telegram", "actor": {"display_name": "Ann"}}}
                         if kind == "unread" else {})) for i in range(number)]
    terminal = shared.msg("2026-10-20T01:03:00+00:00", "Completed.", chat_id=room_id, direction="system",
                          task_id="done", type="task_summary", summary_kind="terminal_root_projection",
                          wake_summary="Completed outcome. A second sentence.")
    shared.append(tmp_path / "logs" / "chat.jsonl", *rows, *([] if kind == "unread" else [terminal]))
    task = {"id": "next-turn", "chat_id": 1, "_is_direct_chat": True}
    snap = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    if kind == "work":
        before = mv._room_text(snap.room, {})
        text = mv._room_text(snap.room, {"F2": {"work:done:final"}})
        line = next(line for line in text.splitlines() if "work done]" in line)
        assert f"{number} replies," in line
        assert "Completed work replies may stand as their gist." in text
    else:
        group = next(g for g in snap.conversations if any(r["room_id"] == str(room_id) for r in g["rooms"]))
        before = "\n\n".join(conv.pieces([group], {}, lambda _key, make: make()))
        text = "\n\n".join(conv.pieces([group], {"F6g": {"all:" + group["key"]}}, lambda _key, make: make()))
        line = next(line for line in text.splitlines() if ("«Completed outcome." in line if kind == "gist"
                                                         else line.startswith("No recorded consideration:")))
    reader = "from=<first>, to=<last>"
    assert reader not in before and text.count(reader) == 1
    assert "memory_read(" not in line
    named = [terminal] if kind == "gist" else rows
    expected = [format_address(row_address(row)) for row in named]
    shown = re.findall(r"r\d+#[0-9a-f]{4}", line.split("«", 1)[0])
    assert shown == list(dict.fromkeys(shared.short(tmp_path, row) for row in (named[0], named[-1])))
    assert all(line.count(row["ts"][11:16]) == 1 for row in named) and "row:" not in line
    found = [full_address(tmp_path, ident) for ident in shown]
    assert found == list(dict.fromkeys((expected[0], expected[-1])))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="reader", current_chat_id=1)
    showing = snap.room["room_id"] if kind == "work" else group["rooms"][0]["room_id"]  # the room that shows them
    assert showing == str(parse_address(found[0])["chat_id"])  # written there too: neither reading differs here
    read = _memory_read(ctx, room_id=showing, rows=True, **{"from": found[0], "to": found[-1]})
    assert "complete: no further rows" in read
    assert re.findall(r"row:\d+@[^\s;'\])]+#[a-f0-9]+", "\n".join(read.splitlines()[2:])) == expected


def test_work_range_stands_at_the_last_reply_without_repeating_its_time():
    snap, _gist = completed_room()
    middle = syn.spoken(1, "human", 50)
    snap.room["lane1"] = [snap.room["lane1"][0], middle, snap.room["lane1"][-1]]
    rows = [r for r in snap.room["lane1"] if r["kind"] == "ouroboros"]
    text = mv._room_text(snap.room, {"F2": {"work:done:final"}})
    line = next(line for line in text.splitlines() if "work done]" in line)
    assert text.index(middle["line"]) < text.index(line)
    assert f"{rows[0]['address']} → {rows[-1]['address']}" in line.split("«", 1)[0]
    assert line.count(rows[0]["ts"]) == line.count(rows[-1]["ts"]) == 1


def test_task_gist_reader_names_the_room_that_shows_its_telling_when_that_is_another(tmp_path):
    """A task line's telling another room shows carries that room's own reader -- the projection the capture read it
    in -- while the task-facts header names this room for its own addresses. The chat inside a ``row:`` address is
    where the row was written: a work bound to Alpha keeps ``row:1@…``, which Alpha shows and Main no longer does.
    Each printed reader, executed literally, returns exactly that row; the chat in the address says it did not."""
    import re

    from ouroboros.chat_chain import format_address, row_address
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    rooms = shared.world(tmp_path)  # binds task "bound" to Alpha after its reply was written in Main
    alpha = str(rooms['alpha'])
    terminal = shared.msg('2026-10-20T02:00:00+00:00', 'Terminal in another room.', chat_id=777,
                          direction='system', task_id='done', type='task_summary',
                          summary_kind='terminal_root_projection', wake_summary='A completed result.')
    shared.append(tmp_path / 'logs/chat.jsonl', terminal)
    bound = format_address(row_address(shared.msg('2026-09-02T00:00:00+00:00', 'bound work', direction='out',
                                                  task_id='bound')))  # as ``shared.chat`` wrote it, in Main
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id='reader', current_chat_id=1)
    for address, room, text in ((format_address(row_address(terminal)), '777', terminal['text']),
                                (bound, alpha, 'bound work')):
        snap, _gist = completed_room()
        work.bind(snap.room, [], {'done': dict(summary='A completed result.', address=address, room_id=room)})
        lines = mv._room_text(snap.room, {'F1': {snap.room['lane2'][0]['first']}})
        assert ("### Task facts of this conversation (host; one line per task; a row:… address reads with "
                "memory_read(room_id='1', rows=true, from=<address>, to=<address>))") in lines
        reader = f"memory_read(room_id='{room}', rows=true, from='{address}', to='{address}')"
        assert f"[{reader}; task done] — summary: «A completed result.»" in lines
        args = dict(zip(('room_id', 'from', 'to'), re.fullmatch(
            r"memory_read\(room_id='(.+)', rows=true, from='(.+)', to='(.+)'\)", reader).groups()))
        read = _memory_read(ctx, rows=True, **args)
        assert read.split('\n')[2].endswith(f"{address}] {text}") and 'complete: no further rows' in read
    elsewhere = _memory_read(ctx, room_id='1', rows=True, **{'from': bound, 'to': bound})  # the chat in the address
    assert elsewhere.split('\n')[0].endswith('this reading of room 1 did not return that row') and len(
        elsewhere.split('\n')) == 2


@pytest.mark.parametrize("source", ["capture", "shared"])
@pytest.mark.parametrize("shortest", [False, True])
def test_repeated_fits_and_renders_keep_the_captured_payload_and_borrowed_rows(tmp_path, source, shortest):
    import dataclasses
    import json
    from tests import _memory_inventory_shared as shared

    if source == "capture":
        shared.world(tmp_path)
        snapshot = mv.capture_memory_view(tmp_path, {"id": "turn0001", "chat_id": 1}, mv.ROLE_DEFAULTS["integrator"])
    else:
        snapshot = syn.live_scale()
        snapshot.story[0]["quotes"] = [dict(speaker="human", text="Keep this exact promise.",
                                          address=syn.spoken(1, "human", 40)["address"])]
    aliases = {field.name: getattr(snapshot, field.name) for field in dataclasses.fields(snapshot)}
    before = deepcopy(aliases)
    canonical = mv.snapshot_json(snapshot)
    views = []
    for _ in range(2):
        shown = mf.render_view_for_mode(snapshot, mode="low", owner_mode="max", window_tokens=200000,
            known_window=True, output_reserve=10000, ratio=1, non_memory_tokens=180000, shortest=shortest)
        # Each fit is printed independently; prior prices and receipt caches are already populated on the second.
        views.append((shown.story, shown.room, shown.note, json.dumps(shown.facts, sort_keys=True, ensure_ascii=False)))
        assert mv.snapshot_json(snapshot) == canonical
        assert aliases == before
        assert all(getattr(snapshot, name) is value for name, value in aliases.items())
    assert views[0] == views[1]
    if source == "shared":
        assert snapshot.__dict__["_story_quotes"]
        assert "carried" not in snapshot.story[0]["quotes"][0]
