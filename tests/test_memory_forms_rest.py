"""My human's Max rests at my tellings (owner, 8 Dec 2026: "C over B", 1A): ``memory_forms.rest_forms``.

A fresh integrating fit in my human's Max (a Low or a Nano the window took from it included) starts its walk at my
rest: a told source whose telling of mine stands in view (my replies in another conversation behind their work's gist,
a finished task's host lines behind its gist), with my marks' stances. ``restore`` never lifts it; the window cuts
below it in the ordinary order and the floor note names the two apart. Owner-selected Low and Nano keep their fit.
"""
import dataclasses
from copy import deepcopy

import pytest

from ouroboros import context_budget, memory_floor as mf, memory_forms as forms, memory_view as mv
from tests import _memory_view_synthetic as syn
from tests.test_memory_distance_forms import completed_room

HUGE = 10**8


def fit(snap, owner="max", mode=None, window=HUGE, **extra):
    return mf.render_view_for_mode(snap, mode=mode or owner, owner_mode=owner, window_tokens=window, known_window=True,
                                   output_reserve=1_000, ratio=1.0, non_memory_tokens=1_000, **extra)


def pairs(level):
    return {(step, ident) for step, ids in level.addressed for ident in ids}


def with_marks(snap, *stances):
    """The snapshot with marks whose entries carry stances, as ``memory_view_marks.mark_entry`` captures them."""
    marks = tuple({**syn.marks(1)[0], "id": f"mark-stance-{n}", "stands": stance} for n, stance in enumerate(stances))
    return dataclasses.replace(snap, marks=snap.marks + marks)


def size(snap, held):
    level = mf._elements(snap).level(held)
    return mf.tokens_of(mv.story_chars(snap, level)) + mf.tokens_of(mv.room_chars(snap, level))


def window_for(snap, margin):
    """The smallest window whose start allowance in a Max frame (``fit``'s reserve and work room) holds ``margin``."""
    reserve = context_budget.context_mode_limits("max", "max", 1_000)[1]
    low, high = 1, HUGE
    while low < high:
        middle = (low + high) // 2
        allowed = mf.floor_allowances(window_tokens=middle, output_reserve_tokens=reserve, non_memory_tokens=1_000,
                                      calibration_ratio=1.0, work_room_levels=snap.spec.work_room_levels)["margin"]
        low, high = (middle + 1, high) if allowed < margin else (low, middle)
    return low


def mixed_room():
    """A finished work here (its replies with a gist), a task with no gist of mine, my replies told by that gist in
    another conversation, a conversation of unread words, lead-marked pages and a standing part's members."""
    snap, gist = completed_room()
    room, groups = deepcopy(snap.room), [deepcopy(group) for group in snap.conversations]
    room["lane2"].append(syn.task_line(1))  # host status alone: no telling of mine
    room["under_parts"] = [dict(item, standing=True) for item in syn.room(under=2)["under_parts"]]
    groups.append(syn.conversation(2, words=3, word_chars=900))  # people's words nobody considered: the unread
    story = syn.placed_pages(3, 2_000)
    return syn.snapshot(room_facts=room, conversations=groups, story=story), gist


def test_a_roomy_max_start_rests_at_my_tellings_and_low_and_nano_keep_their_fit():
    """At rest nothing above my tellings comes back with room to spare; my human's own Low and Nano have no rest."""
    snap, _gist = mixed_room()
    rest, raised = forms.rest_forms(snap, "max")
    assert raised == frozenset()
    stages = {forms.stage_of(snap, step, ident) for step, ident in rest}
    assert stages == {"remote_told", "task_facts"}
    told_task = next(task for task in snap.room["lane2"] if task.get("gist"))
    assert ("F1", told_task["first"]) in rest and all(task.get("gist") for task in snap.room["lane2"]
                                                      if ("F1", task["first"]) in rest)
    shown = fit(snap)
    assert pairs(shown.level) == rest  # the whole window is free: no refill above the rest
    assert "Max holds my memory at rest by the selected mode." in shown.note and " cuts" not in shown.note
    assert shown.note.startswith("### Memory at rest\n") and "Physical floor" not in shown.note  # nothing physical
    assert "at rest by the selected mode: " in shown.note and "failure" not in shown.note
    assert shown.facts["floor"]["own_steps"] == {}
    held = mf.with_max_room(shown.facts, {"floor_need": 1, "zero_need": 1, "need": 1, "window": HUGE, "parts": []}, "max")
    assert held["max_room"]["cause"] == "held" and held["max_room"]["cuts"] == []  # the rest is no cut
    for owner in ("low", "nano"):
        assert forms.rest_forms(snap, owner) == (frozenset(), frozenset())
        assert pairs(fit(snap, owner).level) == set()  # today's fit: whole while it fits
    assert pairs(fit(snap, "max", mode="low").level) == rest  # a Low the window took from Max keeps my rest


def test_what_has_no_telling_of_mine_in_view_stays_whole_while_it_fits():
    """This room's replies and progress, the unread, a task's status with no gist, events and my tellings themselves
    (no first sentence: 1A) are outside the rest: a roomy start shows them whole, as before."""
    snap, _gist = mixed_room()
    shown = fit(snap)
    steps = dict(shown.level.steps)
    assert "F2" not in steps and "F5l" not in steps and "F8" not in steps and "F6g" not in steps
    unread = {word["id"] for word in snap.conversations[-1]["rooms"][0]["words"]}
    assert not unread & {ident for step, ident in pairs(shown.level) if step == "F6w"}
    plain = next(task for task in snap.room["lane2"] if not task.get("gist"))
    assert ("F1", plain["first"]) not in pairs(shown.level)
    room = mv.render_room(snap, shown.level, floor_note=shown.note)
    assert all(row["line"] in room for row in snap.room["lane1"])  # my replies of the finished work, whole here
    assert plain["line"] in room
    story = mv.render_story(snap, shown.level)
    assert all(page["text"] in story for page in snap.story)  # my pages whole, never their first sentences


def test_a_standing_parts_members_stay_pointers_without_the_lead_step():
    """Standing members are short at render and never a form, so leaving the lead step out brings none back whole."""
    snap, _gist = mixed_room()
    members = snap.room["under_parts"]
    assert all(("F4", member["id"]) not in {(s, i) for s, i, *_ in mf.floor_elements(snap)} for member in members)
    room = mv.render_room(snap, fit(snap).level)
    for member in members:
        assert f"memory_read(node_id='{member['id']}')" in room and member["text"] not in room


def test_restore_never_lifts_a_told_source_above_its_rest_and_the_window_cuts_below_it_by_stage():
    snap, _gist = mixed_room()
    rest = forms.rest_forms(snap, "max")[0]
    roomy = fit(snap, window=window_for(snap, size(snap, rest) + 2_000))
    assert pairs(roomy.level) == rest  # room above the rest stays the work's: nothing is refilled
    cut = fit(snap, window=window_for(snap, size(snap, rest) - 50))  # my rest alone no longer fits
    assert rest <= pairs(cut.level)  # the walk began at the rest, and restore gave back only what it cut
    below = pairs(cut.level) - rest
    order = {stage: n for n, stage in enumerate(forms.STAGES)}
    first = min(order[forms.stage_of(snap, step, ident)] for step, ident in below)
    assert forms.STAGES[first] == "remote_unread"  # the farthest form outside the rest goes first, as today
    assert cut.note.startswith("### Physical floor\n")
    assert ("Max holds my memory at rest by the selected mode and cuts for the window (" in cut.note
            and ") below that rest. Reduced forms — at rest by the selected mode: " in cut.note)
    own = cut.facts["floor"]["own_steps"]
    assert own and sum(own.values()) == len(below)


def test_a_lead_stance_lowers_a_record_and_a_whole_stance_raises_a_told_source():
    snap, _gist = mixed_room()
    page = snap.story[0]["id"]
    told = next(ident for step, ident in forms.rest_forms(snap, "max")[0] if step == "F6w")
    word = forms._catalogued(snap)["words"][told]
    marked = with_marks(snap, {"form": "lead", "node": page}, {"form": "whole", "address": word["address"]})
    rest, raised = forms.rest_forms(marked, "max")
    assert ("F5l", page) in rest and ("F6w", told) in raised and ("F6w", told) not in rest
    shown = fit(marked)
    assert ("F5l", page) in pairs(shown.level) and ("F6w", told) not in pairs(shown.level)
    assert word["line"] in mv.render_room(marked, shown.level)  # whole beside its telling
    for owner in ("low", "nano"):  # my human's own modes replay no stance
        assert pairs(fit(marked, owner).level) == set()


def test_a_whole_raise_yields_first_under_a_cut_and_is_named_the_windows():
    snap, _gist = completed_room()
    task = next(task for task in snap.room["lane2"] if task.get("gist"))
    by_task = forms.rest_forms(with_marks(snap, {"form": "whole", "task": task["task"]}), "max")
    assert by_task[0] == frozenset() and {forms.stage_of(snap, *pair) for pair in by_task[1]} == {
        "task_facts", "remote_told"}  # a task's stance raises its line and its told replies
    words = [ident for step, ident in sorted(forms.rest_forms(snap, "max")[0]) if step == "F6w"]
    assert len(words) == 2
    marked = with_marks(snap, *({"form": "whole", "address": forms._catalogued(snap)["words"][word]["address"]}
                                for word in words))
    rest, raised = forms.rest_forms(marked, "max")
    assert rest == {("F1", task["first"])} and raised == {("F6w", word) for word in words}
    table, order = mf._elements(marked), {stage: n for n, stage in enumerate(forms.STAGES)}
    price = lambda level: size(marked, pairs(level))  # noqa: E731
    first = min(raised, key=lambda pair: (order[table.stages[pair]], table.positions[pair[0]][pair[1]]))
    roomy = forms.rest_start(marked, "max", table, price, {"margin": size(marked, rest) + 10_000})
    assert pairs(roomy) == rest  # room for the raises: they stand whole
    tight = forms.rest_start(marked, "max", table, price, {"margin": size(marked, rest | {first})})
    assert pairs(tight) == rest | {first}  # short of room: the first raise yields, the other stays whole
    note = mf.floor_note(tight, window_tokens=1, mode="max", budget_mode="max", snapshot=marked)
    assert ("Max holds my memory at rest by the selected mode and cuts for the window (1 tokens) below that rest."
            in note)  # a raise that yielded is the window's, never my rest


def test_whole_wins_where_my_marks_on_one_record_disagree_and_owner_rows_are_no_rest_form():
    snap, _gist = mixed_room()
    page = snap.story[1]["id"]
    both = with_marks(snap, {"form": "lead", "node": page}, {"form": "whole", "node": page})
    assert ("F5l", page) not in forms.rest_forms(both, "max")[0]
    owner = deepcopy(snap.room)
    owner["lane1"].append(syn.spoken(9, "human", 400))
    asked = syn.snapshot(room_facts=owner, conversations=snap.conversations, story=snap.story)
    marked = with_marks(asked, {"form": "whole", "address": owner["lane1"][-1]["address"]})
    assert not any(step in ("F7", "F7p") for step, _ident in forms.rest_forms(marked, "max")[0] | forms.rest_forms(marked, "max")[1])


def test_my_forms_of_this_work_still_apply_on_the_rest():
    """view_address and the replay of my forms (``form_replay``) select on top of the rest, as on the whole view."""
    snap, _gist = mixed_room()
    page = snap.story[2]["id"]
    chosen = lambda current, level: mf.level_with(current, level, [f"F5l:{page}"], refused=[])  # noqa: E731
    shown = fit(snap, choose_level=chosen)
    assert ("F5l", page) in pairs(shown.level) and forms.rest_forms(snap, "max")[0] <= pairs(shown.level)
    selected = mf.level_with(snap, fit(snap).level, [f"F5:{page}"])
    assert ("F5", page) in pairs(selected) and forms.rest_forms(snap, "max")[0] <= pairs(selected)


@pytest.mark.parametrize("role", ["child", "nanny"])
def test_a_delegated_helper_carries_its_slice_without_my_rest(role):
    snap, _gist = completed_room()
    helper = syn.snapshot(role=role, room_facts=snap.room, story=syn.placed_pages(2, 500))
    assert forms.rest_forms(helper, "max") == (frozenset(), frozenset())
