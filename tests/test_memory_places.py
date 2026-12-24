"""Where my memory weighs (``memory_waiting.memory_places``): the floor note names the three heaviest places, an inspection
lists them all, each with the one ``over`` item of a telling that takes it.

What stands at the gate, what a view shows and what there is to read are three numbers and never one; what no item takes is
listed as such; a printed item is taken by the real tool as it stands and never takes the live exchange. Each rule in both
directions; no test calls a model or the network."""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import pytest

from ouroboros import memory_floor as mf, memory_reading as reading, memory_view as mv, memory_waiting as mw
from ouroboros.memory_view_job import canonical_view
from tests import _memory_inventory_shared as shared, _memory_view_synthetic as syn
from tests.test_memory_low_start import _room

LINE = "Heaviest where Max is decided"
UNREAD = {"rooms": {}, "nodes": []}


def row(n, day, kind, chars, room="1", **more):
    """A lane-1 row of ``day`` (December 2026) as the capture keeps it."""
    ts = f"2026-12-{day:02d}T{n // 60 % 24:02d}:{n % 60:02d}:00+00:00"
    address = f"row:{room}@{ts}#{n:012x}"
    head = f"[{ts}; {'Ouroboros' if kind == 'ouroboros' else 'Owner'}; {address}]"
    return {"line": f"{head} " + syn.prose(chars, "mine" if kind == "ouroboros" else "owner"), "head": head, "kind": kind,
            "address": address, "ts": ts, "chars": chars, "pos": n, "owner_side": kind == "human", "task_id": "", **more}


def far_room(i, mine=0, chars=900, his=0, his_chars=300, **more):
    """Another conversation with ``mine`` untold replies of mine and ``his`` messages of my human's before them."""
    group = syn.conversation(i, words=his + mine, word_chars=chars)
    item = group["rooms"][0]
    for n, word in enumerate(item["words"]):
        own = n >= his
        word.update(rank=1, kind="ouroboros" if own else "human", owner_side=not own)
        word["line"] = word["head"] + " " + syn.prose(chars if own else his_chars, "mine" if own else "owner")
    if item["words"]:
        item.update(newest=item["words"][-1]["address"], last=item["words"][-1]["pos"])
    return {**group, **more}


def memory(days=(10, 11, 12), chars=2_000, far=(), pages=0, **more):
    """This room's ``days``, each with my human's question and three replies of mine that no gist tells yet, then the live
    exchange: my last reply and his unanswered word."""
    lane, n = [], 60
    for day in days:
        lane.append(row(n, day, "human", 100))
        lane += [row(n + k, day, "ouroboros", chars * (1 + day - days[0])) for k in (1, 2, 3)]
        n += 10
    lane += [row(n, days[-1], "ouroboros", 500, protected_reply=True), row(n + 1, days[-1], "human", 80, immune=True)]
    return syn.snapshot(room_facts=syn.room("1", lane1=lane), conversations=list(far), story=syn.placed_pages(pages, 900), **more)


def start(snapshot, *, window=200_000, rest=174_000, mode="low", owner="max", reserve=10_000, **more):
    return mf.render_view_for_mode(snapshot, mode=mode, owner_mode=owner, lowered_from=owner if owner != mode else None,
                                   window_tokens=window, known_window=True, output_reserve=reserve, ratio=1.0, non_memory_tokens=rest,
                                   max_room=_room("crowded") if owner == "max" else None, tool_names=["memory_read"], **more)


def the_line(fit):
    return next((line for line in fit.note.split("\n") if line.startswith(LINE)), "")


def by_name(rows):
    return {row["place"]: row for row in rows}


# --- the note ---------------------------------------------------------------------------------------

def test_a_start_my_memory_lowered_names_its_three_heaviest_places_and_any_other_names_none():
    """The old note ranked a far room first by the text it hides: here that room hides more than the whole of this one, stands
    as one line at the gate, and is no target. A Low my human chose and a Max with nothing cut have no such note."""
    snapshot = memory(far=[far_room(1, mine=40, chars=3_000)])
    rows = mw.memory_places(snapshot, mv.FULL_VIEW, UNREAD)
    taken = [found for found in rows if found["over"]]
    assert [found["place"] for found in taken[:3]] == ["Main 2026-12-12", "Main 2026-12-11", "Main 2026-12-10"]
    hidden = by_name(rows)["Project room 1 [chat_id=2001]"]
    assert hidden["whole"] > sum(found["whole"] for found in taken[:3]) and hidden["at_gate"] < 100 < taken[2]["at_gate"]
    line = the_line(start(snapshot))
    for found in taken[:3]:
        assert f"{found['place']} {found['at_gate']:,} (+{found['his_at_gate']:,}) {json.dumps(found['over'])}" in line
    assert line.count('{"room_id"') == 3 and "Project room 1" not in line and "compact_context(inspect=true)" in line
    assert the_line(start(snapshot, window=1_000_000)) == line  # lowered by my memory, though this frame cuts nothing
    assert not start(snapshot, window=1_000_000, owner="low").note and not start(snapshot, window=1_000_000, mode="max").note


def test_the_note_ranks_what_a_telling_takes_never_my_humans_words_that_stand_apart():
    """A far conversation where only his messages stand weighs its one line for a telling, whatever they take; the same room
    with my own untold words short enough to stand whole weighs those."""
    his = far_room(1, his=20, his_chars=2_000)
    snapshot = memory(chars=300, far=[his])
    found = by_name(mw.memory_places(snapshot, mv.FULL_VIEW, UNREAD))["Project room 1 [chat_id=2001]"]
    lines = sum(2 + mv.json_chars(word["line"]) for word in his["rooms"][0]["words"])
    assert found["his_at_gate"] == mf.tokens_of(lines) > 9_000 and found["at_gate"] < 100 and found["his_rows"] == 20
    assert "Project room 1" not in the_line(start(snapshot, rest=179_000))


@pytest.mark.parametrize("rest,missed", [(160_000, False), (178_000, True)])
def test_the_line_stands_in_a_start_that_misses_its_room_and_not_in_the_shortest_view(rest, missed, monkeypatch):
    snapshot = memory(pages=12)
    fit = start(snapshot, rest=rest)
    assert ("Start room is smaller than requested" in fit.note) is missed and the_line(fit)
    again = start(snapshot, rest=rest, level=fit.level)
    assert (again.note, again.level) == (fit.note, fit.level)  # a level priced again carries the receipt its walk priced
    monkeypatch.setattr(mf, "heaviest_line", lambda *_a, **_k: pytest.fail("the shortest view prices no such line"))
    least = start(snapshot, rest=rest, shortest=True)
    assert not the_line(least) and start(snapshot, rest=rest, level=least.level, shortest=True).note == least.note


def _without(monkeypatch):
    """The same start with a note that never names a place: what the walk chose before the line existed."""
    plain = mf.floor_note
    monkeypatch.setattr(mf, "floor_note", lambda *a, **k: plain(*a, **{**k, "weighed": False}))


@pytest.mark.parametrize("spare", [20, -600])  # the window's room for memory beside the reply, less the shortest view
def test_the_line_goes_before_any_open_word_of_my_human_goes_to_an_address(spare, monkeypatch):
    """Where the window holds the shortest view and all his open words, but not this line beside them, the line is what goes;
    where the window takes some of his words anyway, it takes the same ones as before."""
    lane = [row(60 + n, 10 + n // 4, "human", 900) for n in range(12)] + [row(90, 13, "ouroboros", 400, protected_reply=True)]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=lane), story=syn.placed_pages(6, 900))
    least = start(snapshot, shortest=True)
    held = mf.tokens_of(least.story_chars) + mf.tokens_of(least.room_chars)
    rest = 200_000 - 10_000 - held - spare
    with monkeypatch.context() as patch:
        _without(patch)
        before = start(snapshot, rest=rest)
    after = start(snapshot, rest=rest)
    taken = [ident for ident in dict(after.level.addressed).get("F7", ()) if ident.startswith("row:1@")]
    assert after.level == before.level and bool(taken) is (spare < 0) and len(taken) < 12
    window = after.facts["floor"]["physical_allowance_tokens"]
    assert mf.tokens_of(after.story_chars) + mf.tokens_of(after.room_chars) <= window
    if spare > 0:
        assert after.note == before.note and not the_line(after)
        assert the_line(start(snapshot, rest=rest - 2_000))  # with room for it the same memory names its places


def test_nano_names_the_places_in_the_totals_stead_and_pays_at_most_one_lead_for_it(monkeypatch):
    snapshot = memory(far=[far_room(i, mine=2) for i in range(1, 8)], pages=30)
    frame = dict(window=80_000, rest=60_000, mode="nano", reserve=8_000)
    fit = start(snapshot, **frame)
    line = the_line(fit)
    assert "Main 2026-12-12" in line and "{" not in line and line.endswith("every place: compact_context(inspect=true).")
    with monkeypatch.context() as patch:
        _without(patch)
        before = start(snapshot, **frame)
    assert "Holding the room" in before.note and "Holding the room" not in fit.note
    assert mf.view_tokens(fit.note) - mf.view_tokens(before.note) < 20
    kept = [set(dict(shown.level.addressed).get("F5l", ())) for shown in (before, fit)]
    assert len(kept[0] - kept[1]) <= 1 and dict(fit.level.steps)["F2"] == dict(before.level.steps)["F2"]


def test_no_mode_no_world_map_and_no_word_of_my_human_pays_for_the_line(tmp_path, monkeypatch):
    """Whole starts, with a line blown up to 15,000 tokens: memory's own walk pays for it, or it yields. At 170,000 the map
    of my world stands whole only while each price of the shortest view leaves the line out."""
    from ouroboros import context_fit as cf
    from ouroboros.section_floor import HostSection
    from tests import _memory_scale_fixture as scale

    monkeypatch.setattr(cf, "main_output_reserve_tokens", lambda **_kw: 32_768)
    core = scale.core(tmp_path)
    dynamic = (*core.dynamic_sections, HostSection("world", scale.text("World full", 24_000), scale.text("World narrow", 2_400)))
    core = dataclasses.replace(core, dynamic_sections=dynamic, dynamic_text="\n\n".join(dynamic))
    task = {"id": "scale-fit", "type": "task", "chat_id": 1, "text": "work", "_is_direct_chat": True}
    def fitted(window):
        plan = cf.build_context_fit_plan(SimpleNamespace(drive_root=tmp_path), core, task, preferred_mode="max", tool_schemas=scale.tools(),
                                         route_resolver=scale.route_resolver(window, "provider", None, provider="fixture"))
        facts = plan.projection(plan.initial_mode).memory_facts
        note = json.loads(plan.projection(plan.initial_mode).system_content_json)[-1]["text"]
        return plan.initial_mode, [part["section_id"] for part in facts.get("host_sections_addressed", ())], LINE in note, dict(
            facts["floor"]["steps"]).get("F7", 0)
    plain, seen = mf.heaviest_line, {}
    for window in (120_000, 170_000, 300_000, 1_000_000):
        monkeypatch.setattr(mf, "heaviest_line", plain)
        mode, sections, line, words = fitted(window)
        seen[window] = mode, line, "world" in sections, bool(words)
        monkeypatch.setattr(mf, "heaviest_line", lambda snapshot, *, items: plain(snapshot, items=items) + " x" * 30_000)
        blown = fitted(window)
        assert (mode, sections, words) == (blown[0], blown[1], blown[3]), window
    assert seen == {120_000: ("low", True, True, True), 170_000: ("low", True, False, False), 300_000: ("low", True, False, False),
                    1_000_000: ("max", False, False, False)}


def test_a_walk_weighs_the_places_once_and_draws_nothing_for_them(monkeypatch):
    snapshot, calls, places = memory(pages=20, far=[far_room(1, mine=3)]), [], mw.memory_places
    monkeypatch.setattr(mw, "memory_places", lambda *a: calls.append(a) or places(*a))
    assert the_line(start(snapshot)) and len(calls) == 1 and calls[0] == (snapshot,)
    for name in ("render_story", "render_room", "_story_text", "_room_text"):
        monkeypatch.setattr(mv, name, lambda *_a, **_k: pytest.fail("the places are summed from kept prices"))
    assert places(snapshot, mv.FULL_VIEW, UNREAD)


# --- the three sizes and what no item takes -----------------------------------------------------------

def test_the_places_of_a_level_sum_to_its_two_blocks(monkeypatch):
    """Every line lies in one place, at the gate, in the view and whole: none is counted twice and none is left out."""
    snapshot = memory(far=[far_room(1, mine=30), far_room(2, his=3, mine=1), syn.conversation(3, engaged=False)], pages=10,
                      mark_count=4)
    snapshot.story[2]["quotes"] = [{"speaker": "human", "address": "row:1@2026-12-01T00:00:00+00:00#a", "text": "Friday."}]
    shown = start(snapshot).level
    monkeypatch.setattr(mf, "tokens_of", lambda chars: chars)
    rows = mw.memory_places(snapshot, shown, UNREAD)
    blocks = [mv.story_chars(snapshot, level) + mv.room_chars(snapshot, level)
              for level in (mf.telling_level(snapshot), shown, mv.FULL_VIEW)]
    sums = [sum(found["at_gate"] + found["his_at_gate"] for found in rows), *(
        sum(found[size] for found in rows) for size in ("in_view", "whole"))]
    joins = 4 * (len(snapshot.conversations) + 4)  # the blank lines between the pieces belong to no place
    assert all(0 <= block - found <= joins for block, found in zip(blocks, sums)), (blocks, sums)
    assert blocks[0] < blocks[2] and len({tuple(found[size] for size in ("at_gate", "in_view", "whole")) for found in rows}) > 5


def test_a_line_that_counts_many_sources_weighs_in_no_place():
    """A conversation under the shared count and a day whose rows stand as one range take nothing in that view: the shared
    line is the host's, not the first source's."""
    far = [far_room(1, mine=2, chars=200), far_room(2, mine=2, chars=200)]
    snapshot = memory(days=(11, 12), far=far)
    day = [item["address"] for item in snapshot.room["lane1"] if "2026-12-11" in item["address"]]
    shown = mv.FloorLevel((("F2", tuple(day[1:])), ("F7", (day[0],)), ("F7a", ("1",)), ("F6a", (far[0]["key"],))))
    listed = by_name(mw.memory_places(snapshot, shown, UNREAD))
    assert mv.render_room(snapshot, shown).count("2026-12-11") and day[1] not in mv.render_room(snapshot, shown)
    for counted, standing in (("Main 2026-12-11", "Main 2026-12-12"),
                              ("Project room 1 [chat_id=2001]", "Project room 2 [chat_id=2002]")):
        assert listed[counted]["in_view"] == 0 < listed[counted]["at_gate"] and listed[standing]["in_view"] > 0


def test_what_no_item_takes_is_listed_as_such_and_never_named_as_a_target():
    """Marks, my human's governing words, the live exchange and a conversation with a running work weigh here more than any
    day, and stand without an item; the same conversation without a running work has one."""
    marks = [{**mark, "text": syn.prose(4_000)} for mark in syn.marks(6)]
    for running in ([], ["get_task_result(task_id='w1')"]):
        snapshot = memory(days=(11, 12), chars=300, far=[far_room(1, mine=2, chars=200, running=running)], owner_words=syn.OWNER_WORDS)
        snapshot = dataclasses.replace(snapshot, marks=tuple(marks))
        rows = by_name(mw.memory_places(snapshot, mv.FULL_VIEW, UNREAD))
        assert rows["Project room 1 [chat_id=2001]"]["over"] == (None if running else {
            "room_id": "2001", "to": snapshot.conversations[0]["rooms"][0]["newest"], "conversation": True})
        for name in ("marks I keep in view", "my human's words that govern this work", "the live exchange here",
                     "the host's headings, facts and counts"):
            assert rows[name]["over"] is None and rows[name]["at_gate"] > 0
        assert next(iter(rows)) == "marks I keep in view"
        line = the_line(start(snapshot))
        assert "Main 2026-12-12" in line and "marks" not in line and ("Project room 1" in line) is (not running)


def test_rows_an_earlier_work_read_and_folded_count_in_what_their_conversation_holds():
    plain, folded = far_room(1, mine=2), far_room(2, mine=2)
    folded["rooms"][0]["folds"] = [{"sentence": "I read the thread.", "count": 40, "chars": 24_000, "from": "row:2002@a#1",
                                    "to": "row:2002@b#2", "task": "f1"}]
    rows = by_name(mw.memory_places(memory(far=[plain, folded]), mv.FULL_VIEW, UNREAD))
    one, two = rows["Project room 1 [chat_id=2001]"], rows["Project room 2 [chat_id=2002]"]
    assert (one["rows"], two["rows"]) == (2, 42) and two["whole"] - one["whole"] >= 6_000


# --- on a real store: the items, the reading and every kind of focus -----------------------------------

def _say(root, day, minute, text, room=1, **extra):
    stored = shared.msg(f"2026-09-{day:02d}T{8 + minute // 60:02d}:{minute % 60:02d}:00+00:00", text, chat_id=room, **extra)
    shared.append(root / "logs" / "chat.jsonl", stored)
    return stored


def _work(root, day, minute, task, room=1, gist=True):
    """A finished work: his question, two replies and the host's terminal row, with my closing words or without."""
    _say(root, day, minute, f"Please settle {task}.", room, client_message_id=f"m-{task}")
    for n in (1, 2):
        _say(root, day, minute + n, f"Reply {n} of {task}. " + "The finding stands as it was read. " * 30, room, direction="out",
             task_id=task)
    _say(root, day, minute + 3, "Done.", room, direction="system", type="task_summary", task_id=task, root_task_id=task,
         summary_kind="terminal_root_projection", status="completed", terminal_origin="model_final",
         outcome_authority="canonical_task_result_after_finalization",
         **({"wake_summary": f"{task} is settled. More follows."} if gist else {}))


def _gate(snapshot):
    level = mf.telling_level(snapshot)
    return mf.tokens_of(mv.story_chars(snapshot, level)) + mf.tokens_of(mv.room_chars(snapshot, level))


def test_each_printed_item_is_taken_as_it_stands_and_leaves_the_live_exchange_open(tmp_path):
    from ouroboros.tools.chronicle import _chronicle_write
    from ouroboros.tools.registry import ToolContext
    from tests._chronicle_pages import read_everything
    from tests.test_memory_view_room import MAIN_TASK, _install, _view

    rooms, _rows = _install(tmp_path)
    for day in (10, 11):
        for n in range(3):
            _work(tmp_path, day, 10 * n, f"w{day}{n}", gist=n == 0)
    _work(tmp_path, 11, 45, "a1", rooms["alpha"], gist=False)
    question = _say(tmp_path, 12, 1, "And what about the harbor?", client_message_id="last")
    rows = [found for found in mw.memory_places(_view(tmp_path, MAIN_TASK)[0], mv.FULL_VIEW, UNREAD) if found["over"]]
    names = [found["place"] for found in rows]
    assert {"Main 2026-09-10", "Main 2026-09-11", f"Project Alpha [chat_id={rooms['alpha']}]", "my records, Main"} <= set(names)
    ctx = read_everything(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="fold0001", current_chat_id=1))
    for found in rows:
        before = _gate(_view(tmp_path, MAIN_TASK)[0])
        told = json.loads(_chronicle_write(ctx, kind="telling", text=f"{found['place']} is told. The rest follows.",
                                           room_id=str(rooms["beta"]), over=[found["over"]]))
        assert told["ok"], (found, told)
        # A telling takes the spoken rows and the host's rows beside them, or exactly the records the place holds.
        assert told["rows"] >= found["rows"] - found["his_rows"] if "rows" in found else told["records"] == found.get("records", 0)
        after = _view(tmp_path, MAIN_TASK)[0]
        left = by_name(mw.memory_places(after, mv.FULL_VIEW, UNREAD)).get(found["place"])
        assert not left or left.get("rows", 0) == left.get("his_rows", 0), left  # at most my human's words still stand there
        if found["at_gate"] > 500:  # what stood there left the gate; the telling's own lead and heading stand instead
            assert found["at_gate"] - 200 < before - _gate(after) < found["at_gate"] + found["his_at_gate"]
    assert rows[0]["at_gate"] > 500
    reply, last = after.room["lane1"][-2:]
    assert last["text"] == question["text"] and reply["protected_reply"] and reply["text"].startswith("Reply 2 of w112.")


@pytest.mark.parametrize("focus", ["Main", "project", "messenger", "consciousness", "child", "nanny"])
def test_every_kind_of_focus_weighs_its_own_view(tmp_path, focus):
    from tests.test_memory_view_room import API_ROUTE, NANNY_ROUTE, PRESENCE, _install

    rooms, _rows = _install(tmp_path)
    task = {"Main": {"id": "turn0001", "chat_id": 1, "_is_direct_chat": True}, "project": {"id": "r1", "chat_id": rooms["alpha"]},
            "messenger": {"id": "p1", "chat_id": 777, "metadata": PRESENCE},
            "consciousness": {"id": "w1", "metadata": {"usage_category": "consciousness"}},
            "child": {"id": "c1", "chat_id": 1, "delegation_role": "subagent", **API_ROUTE},
            "nanny": {"id": "n1", "chat_id": 1, "delegation_role": "subagent", **NANNY_ROUTE}}[focus]
    snapshot = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    rows = mw.memory_places(snapshot, mv.FULL_VIEW, UNREAD)
    names, total = by_name(rows), sum(found["at_gate"] + found["his_at_gate"] for found in rows)
    assert abs(total - _gate(snapshot)) <= len(rows) + len(snapshot.conversations) + 6
    other = {"Main", *(f"Project {name} [chat_id={rooms[name.lower()]}]" for name in ("Alpha", "Beta"))} & set(names)
    assert other == ({"Main", f"Project Beta [chat_id={rooms['beta']}]"} if focus == "project" else set() if focus in ("child", "nanny")
                     else {f"Project Alpha [chat_id={rooms['alpha']}]", f"Project Beta [chat_id={rooms['beta']}]"} | (
                         {"Main"} if focus == "messenger" else set()))
    assert "my records, Main" in names and all(name in mw.heaviest_line(snapshot, items=False) for name in [
        found["place"] for found in rows if found["over"]][:3])


def test_a_fresh_install_has_nothing_to_take_and_says_so(tmp_path):
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _dialogue
    from tests.test_memory_view_room import MAIN_TASK

    _dialogue.confirm_first_use(tmp_path)
    assert ChronicleStore(tmp_path).ensure_activated()["kind"] == "activation"
    snapshot = mv.capture_memory_view(tmp_path, MAIN_TASK, mv.view_spec_for_task(MAIN_TASK, tmp_path))
    assert [found["over"] for found in mw.memory_places(snapshot, mv.FULL_VIEW, UNREAD)] == [None]
    assert ": none; every place: compact_context(inspect=true)" in mw.heaviest_line(snapshot, items=True)


# --- the list of an inspection ---------------------------------------------------------------------

def _inspected(snapshot, messages=(), level=mv.FULL_VIEW):
    from ouroboros.tools.compact_context import record_context_view
    from tests.test_memory_view_lever import plan

    made, _snapshot = plan()
    facts = mf.view_facts(snapshot, level, window_tokens=200_000, mode="max", allowances={})
    shown = dataclasses.replace(made.max_projection, memory_facts=facts)
    made = dataclasses.replace(made, core=dataclasses.replace(made.core, memory_view=canonical_view(snapshot)), max_projection=shown)
    ctx = SimpleNamespace(context_fit_plan=made, active_context_mode="max")
    record_context_view(ctx, [*made.messages_for("max"), *messages], [])
    return ctx


def _turns(count):
    return [part for n in range(count) for part in (
        {"role": "assistant", "tool_calls": [{"id": f"r{n}", "function": {"name": "read_file", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"r{n}", "content": "Evidence. " * 20})]


def test_an_inspection_pages_every_place_once_after_the_units_and_says_what_each_number_is(tmp_path, monkeypatch):
    """Before any cut too: this view shows its memory whole."""
    from ouroboros import tool_capabilities
    from ouroboros.tools.compact_context import _compact_context

    snapshot = memory(far=[far_room(i, mine=2, chars=200) for i in range(1, 31)], pages=3)
    ctx = _inspected(snapshot, _turns(6))
    monkeypatch.setattr(tool_capabilities, "tool_result_limit", lambda _name: 9_000)
    pages, offset = [], 0
    while offset is not None:
        pages.append(json.loads(_compact_context(ctx, inspect=True, offset=offset)))
        offset = pages[-1].get("next_offset")
    first, listed = pages[0], [found for page in pages for found in page.get("memory_places", ())]
    expected = [{**found, "kind": "memory_place"} for found in mw.memory_places(snapshot, mv.FULL_VIEW, UNREAD)]
    assert listed == expected and len(expected) == first["memory_by_place"]["count"] > 30
    assert [found["at_gate"] for found in listed] == sorted((found["at_gate"] for found in listed), reverse=True)
    said = first["memory_by_place"]
    assert said["at_gate"].startswith("what it costs where Max is decided") and said["in_view"].startswith("what it takes in this view")
    assert said["whole"].startswith("how much there is to read") and all("memory_by_place" not in page for page in pages[1:])
    order = [found["kind"] for page in pages for key in ("units", "memory_places") for found in page.get(key, ())]
    assert said["offset"] == order.index("memory_place") == sum(kind == "tool" for kind in order) == 6
    at, forms = (json.loads(_compact_context(ctx, inspect=True, offset=said[key])) for key in ("offset", "view_address_from"))
    assert not at["units"] and at["memory_places"][0] == expected[0]
    assert "memory_places" not in forms and forms["units"][0].get("view_address")  # the row right after the last place
    assert not any("memory_places" in found for found in first["units"]) and "memory_place" not in first["inventory"]["by_kind"]


def test_a_place_says_how_much_of_it_this_work_was_shown_whole_or_read():
    from ouroboros.tools.compact_context import _compact_context

    snapshot = memory(pages=4, far=[far_room(1, mine=3, chars=200)])
    ctx = _inspected(snapshot)
    def listed():
        return by_name(json.loads(_compact_context(ctx, inspect=True))["memory_places"])
    day, records, far = "Main 2026-12-11", "my records, Main", "Project room 1 [chat_id=2001]"
    assert (listed()[day]["rows"], listed()[day]["his_rows"], listed()[day]["read_rows"]) == (4, 1, 0)
    assert (listed()[records]["records"], listed()[records]["read_records"]) == (4, 0) and listed()[far]["read_rows"] == 0
    held = [item for item in snapshot.room["lane1"] if "2026-12-11" in item["address"]]
    reading._add(reading.record_of(ctx), "1", spans=[held[0]["pos"]], read=[held[2]["pos"]])
    reading._add(reading.record_of(ctx), "2001", drawn=[snapshot.conversations[0]["rooms"][0]["words"][0]["pos"]],
                 nodes=["page-001", "page-003", "elsewhere"])
    after = listed()
    assert (after[day]["read_rows"], after[records]["read_records"], after[far]["read_rows"]) == (2, 2, 1)
    assert "rows" not in after[records] and "records" not in after[day]


def test_a_view_of_no_active_memory_lists_no_places():
    from ouroboros.tools.compact_context import _compact_context, record_context_view

    ctx = SimpleNamespace(active_context_mode="low")
    record_context_view(ctx, [{"role": "user", "content": "Assignment"}, *_turns(1)], [])
    page = json.loads(_compact_context(ctx, inspect=True))
    assert "memory_places" not in page and "memory_by_place" not in page and page["units"]
