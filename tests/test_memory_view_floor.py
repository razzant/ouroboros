"""The owner's single start budget, ordered forms and protected commitments."""

from ouroboros.memory_view_job import canonical_view
import dataclasses
import math
import random

import pytest

from ouroboros import context_budget as cb, memory_floor as mf, memory_view as mv
from tests import _memory_view_synthetic as syn
from tests import _memory_inventory_shared as shared
from ouroboros.memory_view_conversation_forms import drawn_whole, identity_line, owner_opening


def tokens(snapshot, level=mv.FULL_VIEW):
    return mf.view_tokens(mv.render_story(snapshot, level)) + mf.view_tokens(mv.render_room(snapshot, level))


def frame(bound, physical=10**9):
    return {"margin": bound, "physical": physical, "budget": None}


def plain(ident):
    """Whose form an element is: its id without what a shorter one puts before it."""
    return ident.removeprefix("count:").removeprefix("bare:")


def shown_as(level, words):
    """How each of my human's ``words`` elsewhere stands at ``level``: 2 whole, 1 by its first words, 0 as one of the count."""
    gone = set(dict(level.addressed).get("F7", ()))
    return [0 if f"count:{word['id']}" in gone else 1 if word["id"] in gone else 2 for word in words]


def test_role_budget_is_one_frame_and_reply_is_charged_once():
    for role, facts, levels in (("integrator", {}, 2), ("consciousness", {"direct_chat": True}, 1),
                                ("integrator", {"direct_chat": True}, 1), ("child", {}, 1)):
        actual = mf.floor_allowances(window_tokens=200_000, output_reserve_tokens=65_536,
            non_memory_tokens=10_000, work_room_levels=cb.start_room_levels(role, **facts))
        assert actual["margin"] == 200_000 - 65_536 - 10_000 - levels * 25_000
        assert actual["physical"] == 200_000 - 65_536 - 10_000
    # Input-only limits use total-equivalent for physical arithmetic and the stated I for B/8.
    actual = mf.floor_allowances(window_tokens=265_536, boundary_tokens=200_000,
                                output_reserve_tokens=65_536, non_memory_tokens=0)
    assert actual["margin"] == 175_000 and actual["physical"] == 200_000
    unknown = mf.floor_allowances(window_tokens=None, output_reserve_tokens=65_536, non_memory_tokens=10)
    assert unknown == {"margin": None, "physical": None, "window": None, "budget": None}
    # The window's own start bound beside an owner target: what a target may never cross for it (owner 15.11, 3A).
    low = mf.floor_allowances(window_tokens=1_000_000, output_reserve_tokens=65_536, non_memory_tokens=10_000,
                              target_tokens=cb.OWNER_LOW_TARGET_TOKENS)
    assert low["budget"] == low["margin"] == 250_000 - 65_536 - 10_000 - 31_250
    assert low["window"] == 1_000_000 - 65_536 - 10_000 - 125_000 and low["physical"] == 1_000_000 - 65_536 - 10_000


def test_story_openings_precede_untold_current_replies():
    replies = [syn.spoken(1, "ouroboros", 5_000), syn.spoken(2, "ouroboros", 50_000)]
    snapshot = syn.snapshot(story=syn.pages(2, 12_000), room_facts=syn.room("1", lane1=replies))
    assert mf.LADDER == ("F1", "F6w", "F6g", "F3", "F2", "F4", "F7p", "F5l", "F5", "F5a", "F7", "F7a", "F8", "F8a", "F6a", "F5w")
    assert mf.fit_memory_view(snapshot, frame(tokens(snapshot))) == mv.FULL_VIEW
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot) - 100))
    assert level.addressed == (("F5l", ("page-000",)),)
    assert replies[0]["line"] in mv.render_room(snapshot, level)
    assert replies[1]["line"] in mv.render_room(snapshot, level)
    assert mv.render_story(snapshot, level) != mv.render_story(snapshot)
    owner_target = mf.fit_memory_view(snapshot, {"margin": 10**9, "physical": 10**9, "budget": 0})
    assert "F2" in dict(owner_target.steps) and "F5" in dict(owner_target.steps)


def test_governing_unanswered_and_uncovered_owner_rows_have_distinct_protection():
    rows = [{**syn.spoken(i, "human", 5_000), "owner_side": True, "immune": i == 2,
             "carried": i == 0} for i in range(3)]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=rows))
    level = mf.fit_memory_view(snapshot, frame(0))
    assert dict(level.addressed)["F7"] == (rows[0]["address"],)
    text = mv.render_room(snapshot, level)
    assert rows[0]["line"] not in text and all(r["line"] in text for r in rows[1:])
    physical = mf.fit_memory_view(snapshot, frame(0, 0))
    assert dict(physical.addressed)["F7"] == tuple(r["address"] for r in rows[:2])
    assert rows[2]["line"] in mv.render_room(snapshot, physical)
    text = mf.render_view_for_mode(snapshot, mode="max", owner_mode="max", window_tokens=80_000,
        known_window=True, output_reserve=65_536, ratio=1, non_memory_tokens=10_000).room
    assert "Start room is smaller" in text


def test_pages_go_before_uncovered_owner_rows_and_the_oldest_rows_go_only_when_pages_are_exhausted():
    rows = [{**syn.spoken(i, "human", 5_000), "owner_side": True} for i in range(2)]
    story = syn.pages(2, 12_000)
    snapshot = syn.snapshot(story=story, room_facts=syn.room("1", lane1=rows))
    pages_cut = tokens(snapshot, mv.FloorLevel((("F5", tuple(p["id"] for p in story)),)))
    level = mf.fit_memory_view(snapshot, frame(0, pages_cut))
    assert dict(level.addressed) == {"F5": tuple(p["id"] for p in story)}
    assert all(r["line"] in mv.render_room(snapshot, level) for r in rows)
    oldest = mf.fit_memory_view(snapshot, frame(0, pages_cut - 1))
    assert dict(oldest.addressed)["F7"] == (rows[0]["address"],) and rows[1]["line"] in mv.render_room(snapshot, oldest)
    both = mf.fit_memory_view(snapshot, frame(0, 0))
    assert dict(both.addressed)["F7"] == tuple(r["address"] for r in rows)


def test_a_project_roots_sealed_owner_rows_fold_only_under_physical_pressure_oldest_first_into_dated_addresses():
    """F7 holds a project root's rows of its human that left the open conversation (``project_words``) before the
    open ones: whole under margin pressure, the oldest first into its dated address (never a retelling) only under
    physical pressure; a store gap line is no row; a mind's own fold of one needs its authored note as any
    uncovered commitment does."""
    def sealed_row(i):
        stamp = f"[2026-09-0{i + 1}T00:00:00+00:00 · owner · room_message · chat 1 / s{i}]"
        address = f"row:1@2026-09-0{i + 1}T00:00:00+00:00#{i:012x}"
        return {"address": address, "ref": f"chat 1 / s{i}", "ts": f"2026-09-0{i + 1}T00:00:00+00:00",
                "line": f"{stamp}\n  " + "w" * 5_000, "short": f"{stamp} (words, 5000 chars — read by address {address})"}

    sealed = [sealed_row(i) for i in range(2)]
    gap = {"line": "[Host fact: my human's rows of room 1 could not be read here (OSError); the host's memory_read(room_id='1', rows=true) reads that room.]"}
    rows = [{**syn.spoken(i, "human", 5_000), "owner_side": True} for i in range(2)]
    snapshot = syn.snapshot(room_facts={**syn.room("1", lane1=rows), "project_words": [*sealed, gap]})
    assert mf.sealed_owner_rows(snapshot.room) == sealed
    full = mv.render_room(snapshot)
    assert all(item["line"] in full for item in sealed) and gap["line"] in full
    assert full.index(sealed[1]["line"]) < full.index("### Open conversation") < full.index(rows[0]["line"])
    soft = mf.fit_memory_view(snapshot, frame(0))  # margin pressure alone: people's words stay whole
    assert "F7" not in dict(soft.addressed) and all(item["line"] in mv.render_room(snapshot, soft) for item in sealed)
    oldest = mf.fit_memory_view(snapshot, frame(0, tokens(snapshot, soft) - 100))
    assert dict(oldest.addressed)["F7"] == (sealed[0]["address"],)
    text = mv.render_room(snapshot, oldest)
    assert sealed[0]["short"] in text and sealed[0]["line"] not in text and gap["line"] in text
    assert sealed[1]["line"] in text and all(row["line"] in text for row in rows)
    physical = mf.fit_memory_view(snapshot, frame(0, 0))
    assert dict(physical.addressed)["F7"] == (*(item["address"] for item in sealed), *(row["address"] for row in rows))
    with pytest.raises(ValueError, match="authored working_note"):
        mf.level_with(snapshot, mv.FULL_VIEW, [f"F7:{sealed[0]['address']}"])
    noted = mf.level_with(snapshot, mv.FULL_VIEW, [f"F7:{sealed[0]['address']}"], owner_note=True)
    assert dict(noted.addressed)["F7"] == (sealed[0]["address"],)


def test_my_range_remembers_open_owner_words_but_not_unrelated_sealed_cuts():
    from types import SimpleNamespace

    from ouroboros import context_fit as cf
    from ouroboros.capability_evidence import CapabilityEvidence
    from ouroboros.primary_route_observation import FormReplay, hold_selection, restored_selection

    # The full rows must be longer than their address forms to be offered by the floor.
    sealed = [syn.said(i, "human", f"Sealed direction {i}. " * 20) for i in range(2)]
    for row in sealed:
        row["short"] = f"{row['head']} (read by address {row['address']})"
    prior, new = [syn.said(i, "human", (text + " ") * 16, owner_side=True) for i, text in (
        (2, "An open instruction my fold covers."), (3, "A fresh instruction my fold never covered."))]

    def capture(*open_rows):
        snap = syn.snapshot(room_facts={**syn.room("1", lane1=list(open_rows)), "project_words": sealed})
        core = cf.ContextCore("Core", "BIBLE", "", "", "Identity", "Facts", '"Assignment"',
                              memory_view=canonical_view(snap))
        evidence = CapabilityEvidence(1_000_000, "confirmed", "metadata", "range-test")
        plan = cf.build_context_fit_plan(None, core, {"id": "range-cut"}, preferred_mode="max",
            route_resolver=lambda *_a, **_kw: ({"provider": "test", "model": "fixture"}, evidence))
        return snap, plan

    _, acting = capture(prior)
    by_address = [f"F7:{row['address']}" for row in [*sealed, prior]]
    short = mf.select_view(acting, "max", by_address, owner_note=True)  # model the prior window's F7 cuts
    authored = [by_address[1], "F7a:1"]  # name only one sealed row; the range groups the open one
    assert mf.capsule_rows(short, authored) == {row["address"]: row["line"] for row in (sealed[1], prior)}

    snap, fresh = capture(prior, new)
    owner = SimpleNamespace(context_fit_plan=short, active_context_mode="max", _primary_view=(("primary", False), fresh))
    hold_selection(owner, authored, owner_note=True)
    assert owner._view_forms == [by_address[2], *authored]

    def check(level, *, waited=False):
        text = mv.render_room(snap, level)
        assert sealed[0]["line"] in text and sealed[1]["short"] in text
        assert prior["line"] not in text
        assert (new["line"] in text) is not waited
        assert ("F7a" in dict(level.addressed)) is not waited

    check(mf.kept_level(snap, owner._primary_view[1].projection("max").memory_facts))
    replay = FormReplay(owner._view_forms)
    check(replay(snap, mv.FULL_VIEW))  # fresh Max can recover an incidental sealed cut
    narrowed = mf.select_view(fresh, "max", [f"F7:{new['address']}"], owner_note=True)
    cut = mf.kept_level(snap, narrowed.projection("max").memory_facts)
    check(replay(snap, cut), waited=True)  # don't group a newer row the window shortened elsewhere

    messages = []
    cold = restored_selection(owner, narrowed, messages)
    check(mf.kept_level(snap, cold.projection("max").memory_facts), waited=True)
    assert replay.waiting(cold.projection("max").memory_facts) == ["F7a:1"]
    assert "F7a:1 (it waits:" in messages[-1]["content"]
    assert owner._view_forms == [by_address[2], *authored]


@pytest.mark.parametrize("lane1, owners", [
    ([{**syn.spoken(i, "human", 8_000), "owner_side": True} for i in range(3)], True),
    ([{**syn.spoken(0, "ouroboros", 24_000), "protected_reply": True}], True),  # my last reply spends the same room
    ([syn.spoken(i, "ouroboros", 1_000) for i in range(400)], False),
])
def test_the_start_room_notice_names_owner_words_only_when_they_keep_the_view_above_it(lane1, owners):
    """The window's walk of a start its window took to chapter maps (an owner's Max rendered ``low``, no target)."""
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=lane1))
    fit = mf.render_view_for_mode(snapshot, mode="low", owner_mode="max", window_tokens=200_000,
        known_window=True, output_reserve=65_536, ratio=1, non_memory_tokens=104_464)
    text, facts = fit.room, fit.facts
    floor = facts["floor"]
    assert (floor["allowance_tokens"], floor["physical_allowance_tokens"]) == (5_000, 30_000)
    assert ("Start room is smaller than requested" in text) is owners
    assert ("uncovered owner words remain in view" in text) is owners
    assert "shortest forms" not in text
    if not owners:
        assert floor['steps']['F7a'] == 1 and 0 < floor['steps']['F2'] <= 400
        assert mf.view_tokens(text) <= floor['allowance_tokens']
    assert "F7" not in dict(floor["steps"])


def test_low_under_my_humans_max_has_no_target_of_its_own_and_the_owners_low_keeps_it():
    """Owner 21.11.2026: a start the window took from my human's Max runs in Low for this window, and only
    the window cuts my memory there: Low's own target binds nothing (no ``by_budget``, no mode budget in its note),
    while the owner's own Low keeps that target. Its cuts are Low's, never named Max's."""
    snapshot = syn.snapshot(conversations=[syn.conversation(i, notes=1, words=3, word_chars=2_000) for i in range(40)])
    frame = dict(known_window=True, output_reserve=65_536, ratio=1, non_memory_tokens=180_000)
    temporary = mf.render_view_for_mode(snapshot, mode="low", owner_mode="max", window_tokens=400_000,
                                        lowered_from="max", **frame)
    owners = mf.render_view_for_mode(snapshot, mode="low", owner_mode="low", window_tokens=400_000, **frame)
    assert temporary.level.by_budget == 0 and temporary.facts["floor"]["target_tokens"] is None
    assert "mode budget" not in temporary.note and "Low for this window" in temporary.note
    assert owners.level.by_budget > 0 and "the Low mode budget (250000 tokens)" in owners.note
    tight = mf.render_view_for_mode(snapshot, mode="low", owner_mode="max", window_tokens=260_000, lowered_from="max",
                                    **frame)
    assert tight.level.by_budget == 0 and "mode budget" not in tight.note
    assert "Low cuts for the window (260000 tokens)." in tight.note and "Max cuts" not in tight.note


def test_other_conversations_fold_their_words_then_a_group_to_its_line_and_only_last_all_to_one_count():
    from ouroboros import memory_view_conversations as conversations

    groups = [syn.conversation(i, notes=1, words=3, word_chars=2_000) for i in range(164)]
    snapshot = syn.snapshot(conversations=groups)
    first = groups[0]
    words = tuple(word["id"] for word in first["rooms"][0]["words"])
    full = mv.render_room(snapshot)
    worded = mv.render_room(snapshot, mv.FloorLevel((("F6w", words),)))
    lined = mv.render_room(snapshot, mv.FloorLevel((("F6g", (first["key"],)),)))
    keys = tuple(group["key"] for group in groups)
    counted = mv.render_room(snapshot, mv.FloorLevel((("F6g", keys), ("F6a", keys))))
    assert len(counted) < len(lined) < len(full) and len(worded) < len(full)
    assert "from=<first>, to=<last>" in worded and first["rooms"][0]["words"][0]["line"] not in worded
    assert first["rooms"][0]["words"][0]["address"] in worded
    assert conversations.identity_line(first) in lined and first["rooms"][0]["notes"][0]["text"] in full
    assert "164 conversations by count: 164 open rooms" in counted
    assert "memory_read(room_id='*', start=0)" in counted and counted.count("No recorded consideration:") == 164
    order = [(step, ident) for step, ident, *_ in mf.floor_elements(snapshot) if step in ("F6w", "F6g", "F6a")]
    assert [step for step, _ident in order][:3] == ["F6w"] * 3 and order[-1] == ("F6a", "unread")
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot) - 1_000))  # the oldest words fold first, alone
    taken = dict(level.addressed)
    assert set(taken) == {"F6w"} and taken["F6w"] == tuple(ident for step, ident in order if step == "F6w")[:len(taken["F6w"])]


def test_an_owner_target_keeps_every_conversation_by_its_line_and_only_the_window_counts_them():
    """Owner 15.11.2026 (3A): a Low target the rest of the request alone exceeds leaves every conversation its line (one
    per conversation, with its gist and address), records the miss as its own fact and names it; the count of
    conversations, the window's last rung, comes only when the window's own start bound needs it."""
    from ouroboros import memory_view_conversations as conversations

    groups = [syn.conversation(i, notes=1, words=3, word_chars=2_000) for i in range(164)]
    snapshot = syn.snapshot(conversations=groups)

    def low(window, fixed=300_000):  # 300,000 before any memory: a 250,000 target cannot be met
        return mf.render_view_for_mode(snapshot, mode="low", owner_mode="low", window_tokens=window, known_window=True,
                                       output_reserve=65_536, ratio=1, non_memory_tokens=fixed)
    missed = low(1_000_000)
    steps, floor = dict(missed.level.addressed), missed.facts["floor"]
    assert "F6a" not in steps and len(steps["F6g"]) == 164 and floor["target_missed"] is True
    assert all(conversations.identity_line(group) in missed.room for group in groups)
    assert "Low's target (250,000 input tokens) is not met at this start" in missed.note and "shortest forms" not in missed.note
    shortest = tokens(snapshot, missed.level)  # every conversation by its line: the floor a target may not cross
    window = (shortest + 300_000 + 65_536) * 8 // 7 - 2_000  # its start bound cannot hold one line per conversation
    counted = low(window)
    assert dict(counted.level.addressed).get("F6a") and counted.facts["floor"]["target_missed"] is True
    fits = low(1_000_000, fixed=10_000)  # a target with room: memory yields only what the target asks
    assert fits.facts["floor"]["target_missed"] is False and "F6a" not in dict(fits.level.addressed)


def test_a_max_start_keeps_memory_at_my_tellings_while_the_books_stay_whole():
    """Owner 15.11.2026 (4A): beside whole books my memory yields far conversations to their lines and no further;
    this room's replies become openings and addresses only in a start the window took to chapter maps (rendered
    ``low``), where only the window bounds the walk."""
    replies = [syn.spoken(i, "ouroboros", 1_000) for i in range(400)]
    groups = [syn.conversation(i, words=3, word_chars=2_000) for i in range(40)]
    snapshot = syn.snapshot(conversations=groups, room_facts=syn.room("1", lane1=replies))

    def fit(mode):
        return mf.render_view_for_mode(snapshot, mode=mode, owner_mode="max", window_tokens=200_000, known_window=True,
                                       output_reserve=65_536, ratio=1, non_memory_tokens=50_000)
    held, maps = fit("max"), fit("low")
    held_steps, maps_steps = dict(held.level.addressed), dict(maps.level.addressed)
    assert held_steps.get("F6g") and not {"F2", "F7a", "F6a"} & set(held_steps)
    assert "shortest forms exceeds it" in held.note  # the books' own step is the next one (context_fit)
    assert maps_steps.get("F2") and "Start room is smaller" not in maps.note


def test_giveback_passes_over_a_reply_that_does_not_fit_and_never_returns_kept_choices():
    replies = [syn.spoken(1, "ouroboros", 1_000), syn.spoken(2, "ouroboros", 20_000)]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=replies))
    bound = tokens(snapshot) - 2_000
    level = mf.fit_memory_view(snapshot, frame(bound))
    assert dict(level.addressed)["F2"] == (replies[1]["address"],)
    kept = mv.FloorLevel((("F2", (replies[0]["address"],)),))
    later = mf.fit_memory_view(snapshot, frame(10**9), kept=kept)
    assert later == kept
    facts = mf.view_facts(snapshot, level, window_tokens=200_000, mode="max", allowances={})
    assert mf.kept_level(snapshot, facts) == level  # counts alone cannot reconstruct a give-back choice


def account(n, chars):
    return {"kind": "account", "id": f"account-{n}", "room_id": "1", "label": "Mine", "scope": "conversation", "period": f"day {n}",
            "text": f"Account {n}. " + syn.prose(chars), "status": "", "stamp": "", "fixes": [], "quotes": [], "selection": f"choice-{n}",
            "sources": [], "holds": {}, "floor_order": [n, n], "lead_rule": 1}


@pytest.mark.parametrize("pasted", [34, 39], ids=["among the fresh ones", "last of all"])
def test_a_tight_window_gives_back_by_turns_from_the_fresh_end_of_each_side(pasted):
    """Owner, 22, 25 and 31 Dec 2026: the fresh talk stands whole from both sides, by the room there is and by no day. My
    human's words of other rooms, of any age, took all of it: a project silent for weeks showed hundreds of them and one
    of my own replies. This conversation, those words, my accounts and the lines of my other conversations now take equal
    turns. A paste that does not fit holds up nothing older, and a view already shown narrows by the same rule."""
    talk = [syn.spoken(i, "ouroboros", 1_600) for i in range(30)]
    groups = [syn.conversation(20 + i, notes=1, words=1, word_chars=40_000 if i == pasted else 1_600, owner=True) for i in range(40)]
    accounts = [account(n, 2_400) for n in range(3)]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=talk), conversations=groups, story=accounts)
    words = [group["rooms"][0]["words"][0] for group in groups]
    assert talk[-1]["ts"] < words[0]["ts"]  # the silent room: everything said here is older than all of theirs
    paste, sides = words[pasted]["id"], {"talk": [row["address"] for row in talk], "theirs": [word["id"] for word in words],
                                     "story": [entry["id"] for entry in accounts], "rooms": [group["key"] for group in groups]}

    def left(level):  # of each side, what still stands shorter
        gone = {plain(ident) for step, ids in level.addressed if step != "F5w" for ident in ids} - beside_talk(snapshot, level)
        return {side: [ident for ident in ids if ident in gone] for side, ids in sides.items()}

    whole, seen = tokens(snapshot), set()
    weight = {ident: mf.view_tokens(row["line"]) for row in (*talk, *words) for ident in (row["address"], row.get("id"))}
    for bound in range(whole // 3, whole, 1_000):
        level = mf.fit_memory_view(snapshot, frame(bound))
        short = left(level)
        assert tokens(snapshot, level) <= bound
        for side, ids in sides.items():  # each from its newest end, but for the paste
            rest = [ident for ident in short[side] if ident != paste]
            assert rest == [ident for ident in ids if ident != paste][:len(rest)], (bound, side)
        back = {side: sum(weight.get(ident, 1) for ident in ids if ident not in short[side]) for side, ids in sides.items()}
        if short["talk"] and set(short["theirs"]) - {paste}:  # equal parts, to a piece; to two where the talk went on as the paste waited
            assert abs(back["talk"] - back["theirs"]) <= 2 * weight[words[0]["id"]] and all(back.values()), (bound, back)
            seen.add("both sides")
        if paste in short["theirs"] and sides["theirs"][pasted - 4] not in short["theirs"]:
            seen.add("words older than the paste")
        later = left(mf.fit_memory_view(snapshot, frame(bound - 3_000), kept=level))
        assert all(set(short[side]) <= set(later[side]) for side in sides) and talk[-1]["address"] not in later["talk"]
        if not short["talk"] and short["theirs"]:
            seen.add("the whole talk of a silent room")
    assert seen == {"both sides", "words older than the paste", "the whole talk of a silent room"}, seen


def test_my_humans_words_elsewhere_come_back_from_the_newest_and_none_is_counted_behind_an_older_one_no_smaller():
    """They had two turns, from the newest and from the shortest, so week-old short words stood before this morning's; for a
    time every second one of them was passed over for the length of the newest. They come back as any side does, from the
    newest: none stands whole while a newer one that is no larger stands in the count. A long one that does not fit
    steps to its first words and holds up nobody: older and shorter ones stand whole behind it."""
    sizes = ([(3_000, 700, 1_200, 90, 500, 210)[i % 6] for i in range(80)], [200] * 60 + [3_000], [200] * 60 + [3_000, 200])
    seen = set()
    for chars in sizes:
        snapshot = syn.snapshot(room_facts=syn.room(lane1=[syn.spoken(i, "ouroboros", 1_600) for i in range(60)]), conversations=[
            syn.conversation(20 + i, words=1, word_chars=size, owner=True) for i, size in enumerate(chars)])
        words = [group["rooms"][0]["words"][0] for group in snapshot.conversations]
        least = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 10**9), saving=10**9))
        for bound in range(least + 1_000, tokens(snapshot), 1_500):
            level = mf.fit_memory_view(snapshot, frame(bound))
            shown = shown_as(level, words)
            for older, form in enumerate(shown):
                newer = [chars[n] for n in range(older + 1, len(chars)) if not shown[n]]
                assert form < 2 or min(newer, default=chars[older] + 1) > chars[older], (bound, older, shown)
            fresh = max((n for n, form in enumerate(shown) if form < 2), default=-1)
            seen |= {"a long one by its first words before older ones that stand whole"} if fresh >= 0 and shown[fresh] == 1 and 2 in shown[:fresh] else set()
            seen |= {"the oldest in the count"} if not shown[0] and shown[-1] else set()
            # Narrowed while it runs, a view shows none of them longer than before, and the newest reply stays whole.
            later = mf.fit_memory_view(snapshot, frame(max(least, bound - 2_000)), kept=level)
            assert all(after <= before for before, after in zip(shown, shown_as(later, words))) and tokens(snapshot, later) <= max(least, bound - 2_000), bound
            assert bound < least + 5_000 or snapshot.room["lane1"][-1]["line"] in mv.render_room(snapshot, later), bound
    assert seen == {"a long one by its first words before older ones that stand whole", "the oldest in the count"}, seen


@pytest.mark.parametrize("works", [False, True], ids=["replies nobody told", "finished works"])
def test_the_talk_keeps_its_depth_when_what_my_human_said_elsewhere_grows_tenfold(works):
    """Every message of theirs that all of the room would have held came back before anything was shared, and so did their
    quotes on my records: about three quarters of any room, and only the last minutes of the talk stood whole. The more they
    wrote elsewhere, the less I saw of what was said here. Below my tellings a side that only grows takes nothing from the
    talk: with ten times their messages, or ten times their quotes, as many of its rows stand whole. What a side does not
    need still goes to the others: with no message of theirs elsewhere the talk stands deeper."""
    lane = ordinary_install().room["lane1"] if works else [syn.spoken(n, "ouroboros", 2_400) for n in range(20)]

    def depth(bound, messages=8, quotes=1):
        story = syn.placed_pages(40, 600)
        for page in story:
            page["quotes"] = [{"speaker": "human", "address": f"row:1@{page['id']}-{n}", "text": f"Keep decision {n} of {page['id']}. " * 4}
                              for n in range(quotes)]
        snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), story=story, conversations=[
            syn.conversation(20 + i, notes=1, words=messages, word_chars=700, owner=True) for i in range(20)])
        level = mf.fit_memory_view(snapshot, frame(bound))
        room = mv.render_room(snapshot, level)
        assert tokens(snapshot, level) <= bound
        return sum(row["line"] in room for row in lane)
    for bound in (8_000, 12_000, 18_000):
        rows = depth(bound)
        assert rows > 2 and abs(depth(bound, messages=80) - rows) <= 1 and abs(depth(bound, quotes=10) - rows) <= 1, (bound, rows)
    assert works or depth(12_000, messages=0) > depth(12_000) + 2  # told replies take no more than was missing


def test_a_message_that_brings_back_the_name_of_its_room_pays_for_it():
    """A message that comes back from the count brings the line that names its room, once for all of that room's. Nobody paid
    for it: beside two hundred rooms with long names my human's words had four times what the talk had, and five of its
    replies stood where nine do. The newest message of a room pays for its name, and the others of that room do not."""
    lane, rows = [syn.spoken(n, "ouroboros", 1_600) for n in range(40)], {}
    for name, words in ((0, 1), (12, 1), (12, 4)):
        groups = []
        for i in range(200):
            group = syn.conversation(i, words=words, word_chars=20, owner=True)
            group["rooms"][0]["label"] = f"Project {'a long name of it ' * name}[chat_id={2000 + i}]"
            group["rooms"].append(syn.conversation(500 + i)["rooms"][0])  # of two rooms each is named, in any form
            groups.append(group)
        snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), conversations=groups)
        least = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 10**9), saving=10**9))
        level = mf.fit_memory_view(snapshot, frame(least + 12_000))
        lines = mv.render_room(snapshot, level).split("\n")
        theirs = sum(mf.view_tokens(line) for line in lines if "; Owner; " in line or line.startswith("#### ") and " — " not in line)
        rows[name, words] = sum(row["line"] in lines for row in lane)
        assert abs(theirs - rows[name, words] * mf.view_tokens(lane[0]["line"])) <= mf.view_tokens(lane[0]["line"]), (name, words, theirs, rows)
    assert min(rows.values()) >= 9 and max(rows.values()) - min(rows.values()) <= 1, rows


@pytest.mark.parametrize("seed", range(6))
def test_each_message_of_my_humans_elsewhere_stands_once_by_its_line_or_in_the_one_number(seed):
    """On installs drawn at random: the length of my human's messages, of my last reply and of my story, the room and the
    room for the work. Each of hundreds stood by a bare address under a heading of its room, which said nothing and cost a
    quarter of the view. A message now stands whole or by its first words under the line of its room, or is one of a count:
    never twice, never nowhere. One line counts for all conversations, only where there is one to count, and the receipt
    gives its number. A room with no message left to show has no heading."""
    rng = random.Random(seed)
    groups = [syn.conversation(20 + i, notes=1, words=rng.choice((1, 3, 6)), word_chars=rng.choice((90, 200, 700, 3_000)), owner=True)
              for i in range(rng.choice((6, 18)))]
    for i, group in enumerate(groups[::3]):  # a conversation of two rooms: each names its own messages
        group["rooms"].append(syn.conversation(120 + i, words=2, word_chars=rng.choice((90, 900)), owner=True)["rooms"][0])
    lane = [syn.spoken(100 + n, "ouroboros", rng.choice((300, 2_000, 6_000))) for n in range(12)]
    lane[-1] = {**syn.spoken(111, "ouroboros", rng.choice((500, 12_000, 40_000))), "protected_reply": True}
    base = ordinary_install(gist_chars=rng.choice((0, 700)))
    snapshot = syn.snapshot(room_facts={**base.room, "lane1": [*base.room["lane1"], *lane]}, conversations=groups, story=(
        *[account(n, rng.choice((2_000, 9_000))) for n in range(rng.choice((0, 3)))], *base.story))
    words = [(room["room_id"], word) for group in groups for room in group["rooms"] for word in room["words"]]
    low, seen, kept = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 0))), set(), mv.FULL_VIEW
    for margin in range(low + 9_000, low - 400, -600):
        physical = margin + rng.choice((0, 3_000, 20_000))
        for level in (mf.fit_memory_view(snapshot, frame(margin, physical)), mf.fit_memory_view(snapshot, frame(margin, physical), kept=kept)):
            text, forms = mv.render_room(snapshot, level), shown_as(level, [word for _room, word in words])
            lines, counted = text.split("\n"), [(room, word["ts"][:10]) for (room, word), form in zip(words, forms) if not form]
            for (_room, word), form in zip(words, forms):
                assert [line for line in lines if word["address"] in line] == [[], [owner_opening(word)], [word["line"]]][form], margin
            days = sorted(day for _room, day in counted)
            assert syn.one_number(text) == ([(len(counted), len({room for room, _day in counted}), days[0], days[-1])] if counted else [])
            assert text.count("Emergency window form: ") == bool(counted)
            facts = mf.form_counts(snapshot, level)["emergency"]
            assert facts.get("my human's messages by count") == ({"lines": 1, "sources": len(counted)} if counted else None)
            assert facts.get("other owner openings", {"sources": 0})["sources"] == forms.count(1)
            named = [n for n, line in enumerate(lines) if line.startswith("#### ") and " — " not in line]  # " — ": a room drawn whole
            assert all("; Owner; " in lines[n + 1] for n in named), margin
            seen |= {"counted"} if counted else set()
            seen |= {"a heading over what stands"} if named else set()
            seen |= {"all in the count"} if len(counted) == len(words) else set()
        kept = level
    assert seen >= {"counted", "a heading over what stands"}, seen


@pytest.mark.parametrize("sizes", [(131,) * 6, (254,) * 4 + (110,) * 10, (2,) * 5], ids=["alike", "two lengths", "a word or two"])
def test_at_the_very_edge_of_the_room_no_message_stays_in_the_count_that_the_view_could_hold(sizes):
    """The one line of the count weighs as much as a short message, and leaves with the last one it counts; the price of each
    line is rounded up on its own. Neither costs a message its place: at any size of the room, to a token, the newest one in
    the count could not stand by its shortest text."""
    groups = [syn.conversation(20 + i, words=1, notes=0, word_chars=size, owner=True) for i, size in enumerate(sizes[::-1])]
    words = [group["rooms"][0]["words"][0] for group in groups]
    for word in words:  # named by its address alone, as a row of theirs is
        head = f"[Owner; {word['address']}]"
        word.update(line=word["line"].replace(word["head"], head), head=head)
    snapshot, seen = syn.snapshot(conversations=groups), set()
    for bound in range(tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 0))), tokens(snapshot)):
        level = mf.fit_memory_view(snapshot, frame(bound, bound))
        gone = dict(level.addressed).get("F7", ())
        assert tokens(snapshot, level) <= bound
        seen.add(len(gone))
        if gone:
            more = mv.FloorLevel(tuple((step, ids[:-1] if step == "F7" else ids) for step, ids in level.addressed if step != "F7" or gone[1:]))
            assert tokens(snapshot, more) > bound, (bound, len(gone))
    assert {0, len(words)} <= seen, seen


def test_a_long_last_reply_takes_nothing_from_my_humans_words_elsewhere_nor_from_the_other_sides():
    """The reply my human answers takes its turn among my replies here, and where a long one gets none, the room kept for the
    work pays for it. Counted before all others into the room they share, it left them nothing: no message of theirs from
    other conversations stood whole, no telling of mine and no other reply."""
    groups = [syn.conversation(20 + i, notes=1, words=4, word_chars=(200, 900)[i % 2], owner=True) for i in range(20)]
    words = [word for group in groups for word in group["rooms"][0]["words"]]
    lane, seen = [syn.spoken(n, "ouroboros", 1_200) for n in range(20)], {}
    for chars in (1_000, 8_000, 24_000, 40_000, 60_000):
        last = {**syn.spoken(20, "ouroboros", chars), "protected_reply": True}
        snapshot = syn.snapshot(room_facts=syn.room(lane1=[*lane, last]), conversations=groups, story=syn.placed_pages(20, 1_500))
        level = mf.fit_memory_view(snapshot, frame(8_000, 38_000))
        room, gone = mv.render_room(snapshot, level), dict(level.addressed)
        paid = 0 if chars < 24_000 else mf.tokens_of(mv.json_chars(last["line"])) + 1  # a shorter one had its turn
        assert last["line"] in room and tokens(snapshot, level) <= 8_000 + paid
        assert shown_as(level, words).count(2) >= 12 and len(beside_talk(snapshot, level)) == 5, chars
        seen.setdefault(bool(paid), set()).add((*gone["F7"], len(gone.get("F6a", ())), *gone["F2"], *beside_talk(snapshot, level)))
        assert not paid or sum(row["line"] in room for row in lane) > 5
    assert len(seen[True]) == 1  # paid by that room, a longer one changes nothing at all


def test_a_view_that_narrows_gives_my_humans_words_back_from_the_newest_and_none_longer_than_it_stood():
    """A running work shows eight old short messages whole and two newer long ones by their first words. When it narrows they
    come back as at a start, from the newest: first those first words, never more of them than it showed, then the short ones."""
    groups = [syn.conversation(20 + i, words=1, word_chars=111 if i < 8 else 3_000, owner=True) for i in range(10)]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=[syn.spoken(i, "ouroboros", 1_600) for i in range(12)]), conversations=groups)
    words, seen = [group["rooms"][0]["words"][0] for group in groups], set()
    level = mf.level_with(snapshot, mv.FULL_VIEW, [f"F7:{word['id']}" for word in words[8:]], owner_note=True)
    assert shown_as(level, words) == [2] * 8 + [1, 1]
    low = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0), kept=level))
    for bound in range(low, tokens(snapshot, level), 20):
        shown = shown_as(mf.fit_memory_view(snapshot, frame(bound), kept=level), words)
        assert max(shown[8:]) < 2 and shown[:8] == sorted(shown[:8]) and shown[8:] == sorted(shown[8:]), (bound, shown)
        assert shown[:8].count(2) < 2 or shown[9], (bound, shown)  # one short message may fit where those first words do not
        seen.add((shown[8:].count(1), 0 < shown[:8].count(2) < 8))
    assert {(0, False), (1, False), (2, False), (2, True)} <= seen, seen


def one_long_reply_beside_forty_messages():
    """Four replies here and then one of 27,000 characters; forty messages elsewhere, each just long enough to have first
    words. ``(the snapshot, its lane, what the two other sides need whole, the least a view of it weighs)``."""
    lane = [syn.spoken(n, "ouroboros", size) for n, size in enumerate((4_400, 4_400, 4_400, 4_400, 27_000))]
    groups = [syn.conversation(20 + n, words=1, word_chars=330, owner=True) for n in range(40)]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), conversations=groups)
    others = sum(mf.view_tokens(line) for group in groups for line in (group["rooms"][0]["words"][0]["line"], identity_line(group)))
    return snapshot, lane, others, tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 10**9), saving=10**9))


def test_what_a_long_message_needs_is_counted_once_for_its_side():
    """A long message comes back whole or by its first words, so its side holds it as two pieces. Counted both, forty of them
    needed half as much again, every other part looked smaller, and the newest reply, larger than such a part, had to wait
    behind older and shorter ones, which took its room. It stands where all the others need leaves it place; in a smaller
    room, where no equal part holds it, the older ones have their turns."""
    snapshot, lane, others, least = one_long_reply_beside_forty_messages()
    newest = mf.view_tokens(lane[-1]["line"])
    for free in (*range(4_000, others + newest - 700, 1_000), *range(others + newest + 100, others + newest + 2_000, 300)):
        room = mv.render_room(snapshot, mf.fit_memory_view(snapshot, frame(least + free)))
        whole = [row["line"] in room for row in lane]
        assert whole[-1] == (free > others + newest) and whole[:-1] == sorted(whole[:-1]) and any(whole), (free, whole)


def test_a_reply_that_misses_by_a_few_tokens_leaves_its_place_to_those_behind_it():
    """What a piece weighs is an estimate. The line that names a room came back with each message unpriced, so the pieces of a
    turn went over the window nearly every time, and the last of them stayed out with nothing in its place: beside forty
    messages the newest reply missed by some tokens, none of the older ones came, and half of the room stood empty."""
    snapshot, lane, others, least = one_long_reply_beside_forty_messages()
    edge, seen = others + mf.view_tokens(lane[-1]["line"]), set()
    for free in range(edge - 700, edge + 300, 50):
        level = mf.fit_memory_view(snapshot, frame(least + free))
        room = mv.render_room(snapshot, level)
        waits = [mf.view_tokens(row["line"]) for row in lane if row["line"] not in room]
        assert not waits or least + free - tokens(snapshot, level) < min(waits), (free, waits)
        seen.add(lane[-1]["line"] in room)
    assert seen == {False, True}


def test_a_newest_message_that_does_not_fit_does_not_end_the_turns():
    """A piece that went over by its measure is passed over, also when it was the first of its round: with nothing placed the
    turns ended there, so a message just too long for a small window left it empty, eighty shorter ones waiting behind it."""
    group = syn.conversation(0, words=81, word_chars=1, owner=True)
    [*short, last] = group["rooms"][0]["words"]
    last.update(line=f"{last['head']} {syn.prose(350, 'owner')}", chars=350)
    snapshot, seen, calls = syn.snapshot(conversations=[group]), set(), []

    def measure(level):
        calls.append(level)
        return tokens(snapshot, level)
    least = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 0)))
    for bound in range(least + 40, least + 400, 10):
        calls.clear()
        level = mf.fit_memory_view(snapshot, frame(bound), measure=measure)
        shown = shown_as(level, [*short, last])
        assert tokens(snapshot, level) <= bound and shown[:-1] == sorted(shown[:-1]) and any(shown), (bound, shown)
        assert len(calls) < 30, (bound, len(calls))  # each round is measured, so rounds that place nothing are few
        seen.add((shown[-1], 2 in shown[:-1]))
    assert (0, True) in seen and (2, True) in seen, seen


def beside_talk(snapshot, level):
    """Who stands whole beside the talk while my story holds it by its first sentence."""
    return set(dict(level.addressed).get("F5w", ()))


def test_my_humans_message_elsewhere_steps_to_its_first_words_and_only_then_into_the_one_number():
    """What other people said elsewhere yields to its first words; my human's messages went straight to a line with a time, an
    id and a size, and hundreds of them stood so in every start. A long one now steps to its first words, and only then is it
    one of a count; a message half of which its first words would say stands whole or in the count. The oldest go first,
    however many there are they never take the room of the fresh talk, and only what stands whole counts as read."""
    talk = [syn.spoken(i, "ouroboros", 1_600) for i in range(30)]
    groups = [syn.conversation(20 + i, words=1, word_chars=300 if i % 3 == 0 else 3_000, owner=True) for i in range(240)]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=talk), conversations=groups)
    words, seen = [group["rooms"][0]["words"][0] for group in groups], set()
    least = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 10**9), saving=10**9))
    for room in (3_000, 12_000, 30_000):
        level = mf.fit_memory_view(snapshot, frame(least + room))
        text, shown = mv.render_room(snapshot, level), shown_as(level, words)
        assert tokens(snapshot, level) <= least + room and [many for many, *_rest in syn.one_number(text)] == [shown.count(0)]
        for word, form in zip(words, shown):
            assert (word["address"] in text) == bool(form) and (not form or (owner_opening(word) if form == 1 else word["line"]) in text)
        for kind in (shown[::3], [form for i, form in enumerate(shown) if i % 3]):  # the short ones, the long ones: the oldest first
            assert 0 not in kind[kind.count(0):], (room, kind)
        assert 1 not in shown[::3] and sum(row["line"] in text for row in talk) >= room // 1_500, room
        credited = drawn_whole(snapshot, dict(level.addressed))
        assert {pos for spans in credited.values() for pos in spans} == {word["pos"] for word, form in zip(words, shown) if form == 2}
        seen |= set(shown)
    assert seen == {0, 1, 2}


def test_a_form_i_choose_for_my_humans_message_elsewhere_is_drawn_noted_and_kept_as_i_chose_it():
    """I may choose either form myself, with a note that keeps the message. What I put into the count was also noted as its
    first words, a form a short message does not have: every later view told me it could not take that form. A bare address
    I chose before there was a count is named as absent: it never puts the message into the count."""
    from types import SimpleNamespace

    from ouroboros.primary_route_observation import FormReplay, hold_selection

    groups = [syn.conversation(n, words=1, word_chars=chars, owner=True) for n, chars in enumerate((300, 3_000))]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=[syn.spoken(1, "ouroboros", 400)]), conversations=groups)
    plan = SimpleNamespace(core=SimpleNamespace(memory_view=snapshot))
    short, long = (group["rooms"][0]["words"][0] for group in groups)
    for word, form in ((long, "F7:"), (long, "F7:count:"), (short, "F7:count:")):
        with pytest.raises(ValueError, match="working_note"):
            mf.level_with(snapshot, mv.FULL_VIEW, [form + word["id"]])
        owner = SimpleNamespace(context_fit_plan=plan, active_context_mode="max", _primary_view=None)
        hold_selection(owner, [form + word["id"]], owner_note=True)
        assert owner._view_forms == [form + word["id"]] and mf.capsule_rows(plan, owner._view_forms) == {word["id"]: word["line"]}
        replay = FormReplay(owner._view_forms)
        room = mv.render_room(snapshot, replay(snapshot, mv.FULL_VIEW))
        assert word["line"] not in room and replay.absent == [] and [many for many, *_rest in syn.one_number(room)] == [1] * (form != "F7:")
        assert (owner_opening(word) in room) if form == "F7:" else word["address"] not in room
    for word in (short, long):
        old = FormReplay([f"F7:bare:{word['id']}"])
        assert old(snapshot, mv.FULL_VIEW) == mv.FULL_VIEW and old.absent == [f"F7:bare:{word['id']}"]


def tokens_of_line(line):
    return mv.json_chars(line) / 4


def test_my_story_reads_the_same_at_the_head_of_every_tight_start_and_what_fits_stands_whole_beside_the_talk():
    """My story opens every request, so a provider reads it from its cache for each of my conversations, unless an account whole
    in one start and short in the next moves its first lines. Below my tellings the story therefore holds each record by its
    first sentence in every room, and what the room there is gives back stands whole beside the talk, once each and read as
    whole: my records by their own time, from the newest. The accounts I selected all came first, however old, before
    yesterday's telling. My human's quote on a telling goes where the telling does."""
    from ouroboros.context_view_facts import _resident_text
    from ouroboros.memory_reading import _drawn_records

    accounts, pages = ([dict(record, text=f"{record['text']} So ended {record['id']}.") for record in records] for records in (
        [account(n, 5_000 + 9_000 * (n == 0)) for n in range(4)], ordinary_install().story))
    pages[-1]["text"] = f"So ended {pages[-1]['id']}."  # one sentence is all I wrote: the story holds it only by its address
    accounts[3]["floor_order"] = [pages[15]["floor_order"][0], 0]  # an account newer than half of my tellings
    by_time = [record["id"] for record in sorted((*accounts, *pages), key=lambda record: record["floor_order"])]
    heads, laid, quoted = set(), {}, pages[4]["id"]
    for name, replies, share in (("a long talk", 60, 2), ("a silent room", 6, 2), ("a small window", 60, 5)):
        lane = [syn.spoken(n, "ouroboros", 2_400) for n in range(replies)]
        snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), story=(*accounts, *pages), conversations=[
            syn.conversation(n, words=3, word_chars=2_000, owner=True) for n in range(30)])
        level = mf.fit_memory_view(snapshot, frame(tokens(snapshot, mf.telling_level(snapshot)) * 2 // (share + 1)))
        story, room, gone = mv.render_story(snapshot, level), mv.render_room(snapshot, level), dict(level.addressed)
        heads.add(story)
        told = laid[name] = beside_talk(snapshot, level)
        assert "## My tellings that stand whole here" in room and room.index("whole here") < room.index("## This room")
        for record in snapshot.story:  # whole once or by its first sentence once
            assert (story + room).count(f"So ended {record['id']}.") == (record["id"] in told), (name, record["id"])
        assert (story.count(KEEP), room.count(KEEP)) == (0, quoted in told), name
        assert told and [ident for ident in by_time if ident in told] == by_time[-len(told):], name
        assert told <= set(_drawn_records(snapshot, gone)) and not told & set(
            mf.view_facts(snapshot, level, window_tokens=0, mode="max", allowances={})["floor"]["pointer_records"])
        assert f"{len(told)} of those story records whole beside this conversation" in mf.floor_note(level, window_tokens=0, mode="max")
        bare = mv.FloorLevel(tuple(pair for pair in level.addressed if pair[0] != "F5w"))  # what stands beside the talk is resident whole
        held_whole, held_short = (int(_resident_text(snapshot, shown).partition("my selected accounts ")[2].split(" ")[0].replace(",", ""))
                                  for shown in (level, bare))
        assert held_whole >= held_short + sum(len(entry["text"]) for entry in accounts if entry["id"] in told) // 4 - 200
        assert level.by_budget == 0 and mf.kept_level(snapshot, mf.view_facts(
            snapshot, level, window_tokens=0, mode="max", allowances={})) == level  # a saved view draws the same
        # The note counts as cut only what stands nowhere whole, and every reader of the drawn parts knows an account for one.
        counts = [fact["sources"] for bins in (mf.form_counts(snapshot, level)[kind] for kind in ("retold", "emergency"))
                  for form, fact in bins.items() if form.startswith("story ")]
        assert sum(counts) == len({*gone["F5l"], *gone.get("F5", ())} - told) + (quoted not in told), counts
        kinds = {}
        mv.render_room(snapshot, level, part=lambda lines, kind="framing", sources=(), form="whole", room_id=None: (
            kinds.update({source["id"]: kind for source in sources if source.get("id") in told}), lines)[1])
        assert kinds == {ident: "account" if ident.startswith("account") else "story_record" for ident in told}
        # A walk that stops at my tellings takes from there only what the story also holds by one: a page it only counts stays.
        floored = mf.fit_memory_view(snapshot, {}, kept=level, saving=10**6, floor=mf.TELLING_STAGES)
        assert beside_talk(snapshot, floored) == told & set(gone.get("F5", ())) and told - beside_talk(snapshot, floored)
        # A view already shown that must narrow gives these up first, and nothing it never held is laid.
        held = tokens(snapshot, level)
        narrowed = mf.fit_memory_view(snapshot, frame(held - 400), kept=level)
        assert tokens(snapshot, narrowed) <= held - 400 and beside_talk(snapshot, narrowed) < told
        assert mv.render_story(snapshot, narrowed) == story
        [one, *_rest] = sorted(told)  # and one I shorten myself leaves the talk too
        assert one not in beside_talk(snapshot, mf.level_with(snapshot, level, ["F5l:" + one]))
    assert len(heads) == 1 and laid["a small window"] < laid["a long talk"], {name: len(told) for name, told in laid.items()}
    assert [quoted in laid[name] for name in ("a long talk", "a small window")] == [True, False]
    assert {ident for ident in laid["a small window"] if ident.startswith("account")} == {"account-3"}


def test_my_humans_quote_stands_once_with_its_record_and_the_receipt_and_a_child_say_the_same():
    """Below my tellings the quotes on my records leave my story in one stroke. A record that stands whole beside the talk then
    carries its quotes there; while the story kept them they are not said twice. For a time the receipt counted as cut a
    quote that stood beside the talk, and a child started with that record whole and without the words its parent saw."""
    story = syn.placed_pages(3, 900)
    for page in story:
        page["quotes"] = [{"speaker": who, "address": f"row:1@{page['id']}-{who}", "text": f"{who} said so on {page['id']}."} for who in ("human", "ouroboros")]
    snapshot = syn.snapshot(story=story, room_facts=syn.room(lane1=[syn.spoken(0, "ouroboros", 200)]))
    ids, quotes = tuple(page["id"] for page in story), tuple(f"quote:{page['id']}:0" for page in story)
    for beside, gone, story_says, talk_says in (
            ((), (), (1, 1, 1), (0, 0, 0)), (ids[2:], (), (1, 1, 1), (0, 0, 0)),
            (ids[2:], quotes, (0, 0, 0), (0, 0, 1)), ((), quotes, (0, 0, 0), (0, 0, 0))):
        level = mf._elements(snapshot).level({*(("F5l", i) for i in ids), *(("F5w", i) for i in beside), *(("F7", i) for i in gone)})
        texts = mv.render_story(snapshot, level), mv.render_room(snapshot, level)
        assert [tuple(text.count(f"human said so on {ident}.") for ident in ids) for text in texts] == [story_says, talk_says]
        assert (mv.story_chars(snapshot, level), mv.room_chars(snapshot, level)) == tuple(map(mv.json_chars, texts))
        unseen = 3 - sum(story_says) - sum(talk_says)
        assert mf.form_counts(snapshot, level)["emergency"].get("story quotes", {"sources": 0})["sources"] == unseen
        carried = mf.carried_story_floor(mf.story_floor_of(syn.held_plan(snapshot, level), "max"))
        child = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=carried)
        drawn = mv.render_story(child, mf.inherited_level(child))
        assert [drawn.count(f"human said so on {ident}.") for ident in ids] == [a + b for a, b in zip(story_says, talk_says)]
        assert [page["text"] in drawn for page in story] == [ident in beside for ident in ids]


KEEP = "Keep this decision of mine word for word."


def ordinary_install(others=10, gist_chars=0):
    """Twenty finished works here by their gists, thirty tellings with a lead, one with a quote of my human's, and ten other
    conversations with a message of theirs in each."""
    lane = []
    for n in range(20):
        row = syn.spoken(n, "ouroboros", 2_400)
        gist = {"summary": f"Work {n} is done and nothing waits." + syn.prose(gist_chars), "ts": row["ts"],
                "address": row["address"], "room_id": "1"}
        lane.append({**row, "task_id": f"w{n}", "work_id": f"w{n}", "gist": gist})
    story = syn.placed_pages(30, 0)
    for n, page in enumerate(story):
        page["text"] = f"Page {n} tells what was decided that day, who asked for it and why it still matters to them. " + syn.prose(1_500)
    story[4]["quotes"] = [{"speaker": "human", "address": "row:1@q", "text": KEEP}]
    return syn.snapshot(room_facts=syn.room(lane1=lane), story=story,
                        conversations=[syn.conversation(n, notes=1, words=1, word_chars=900, owner=True) for n in range(others)])


def test_what_a_start_holds_beside_my_tellings_is_shared_by_the_fresh_talk_and_my_story():
    """Where my tellings fit and there is room to spare, up to thirty pages stood whole again before the first reply of a
    finished work and the first account I selected. The replies, from the newest, and my story, the accounts and then the
    newest tellings, now share that room: while both still wait, neither has got the better of the other by more than a few
    pieces, and no word of my human's is shorter for it. For a time every telling, yesterday's too, stood by one sentence."""
    snapshot = ordinary_install()
    accounts = [account(n, 3_000) for n in range(3)]
    snapshot = dataclasses.replace(snapshot, story=(*accounts, *snapshot.story))
    lane, telling, seen = snapshot.room["lane1"], tokens(snapshot, mf.telling_level(snapshot)), set()
    for bound in range(telling, tokens(snapshot), 500):
        level = mf.fit_memory_view(snapshot, frame(bound))
        room, gone = mv.render_room(snapshot, level), dict(level.addressed)
        whole, mine = [row["line"] in room for row in lane], [entry["id"] not in gone.get("F5l", ()) for entry in snapshot.story]
        kept, pages = mine[:3], mine[3:]
        assert tokens(snapshot, level) <= bound and "F7" not in gone and whole == sorted(whole) and pages == sorted(pages), bound
        talk, told = (sum(len(text) for text, stands in zip(texts, shown) if stands) // 4 for texts, shown in (
            ([row["line"] for row in lane], whole), ([entry["text"] for entry in snapshot.story], mine)))
        assert all(whole) or all(mine) or abs(talk - told) < 2_000, (bound, sum(whole), kept, sum(pages))
        seen.add((any(whole), any(kept), any(pages), all(whole)))
        window = math.ceil((bound + 100_000 + 16_384) / (1 - snapshot.spec.work_room_levels / 8))  # Max holds my tellings: the same room
        shown = mf.render_view_for_mode(snapshot, mode="max", owner_mode="max", window_tokens=window, known_window=True,
                                        output_reserve=16_384, ratio=1, non_memory_tokens=100_000)
        in_max = [row["line"] in shown.room for row in lane]
        assert in_max == sorted(in_max) and sum(whole) - 2 <= sum(in_max) <= sum(whole) + 1, (bound, sum(whole), sum(in_max))
    assert {(False, False, False, False), (True, True, True, False), (True, True, True, True)} <= seen, seen


@pytest.mark.parametrize("install", [(), (0, 700)], ids=["an ordinary install", "all of it in this room"])
def test_a_start_just_too_tight_for_my_tellings_loses_next_to_nothing_and_each_step_little(install):
    """One token too few took all that stood past my tellings at once: my story became a line of count, the finished works of
    the room its range, half of my human's words elsewhere their addresses, while old replies and accounts came back whole.
    The oldest first sentences of my story go first. What is told nowhere follows step by step, the results of the room's
    works one by one, and what stood by my telling takes back no more than was missing. My human's quote on a record stands
    while those sentences go one by one, and leaves with the rest: it no longer takes the room of the talk to stay last."""
    snapshot, was, kept = ordinary_install(*install), None, True
    lane, telling = snapshot.room["lane1"], tokens(snapshot, mf.telling_level(snapshot))
    theirs = [group["rooms"][0]["words"][0] for group in snapshot.conversations]
    for bound in range(telling - 1, telling * 2 // 5, -50):
        level = mf.fit_memory_view(snapshot, frame(bound))
        room, story = mv.render_room(snapshot, level), mv.render_story(snapshot, level)
        assert tokens(snapshot, level) <= bound
        leads = [n for n in range(30) if f"Page {n} tells" in story]
        assert (KEEP in story or not leads) and (kept or KEEP not in story), bound  # after the last of them, and never back
        kept = KEEP in story
        stands = (len(leads), sum(row["line"] in room or row["gist"]["summary"] in room for row in lane),
                  sum(word["line"] in room for word in theirs))
        assert leads == list(range(30 - len(leads), 30)), bound  # my story goes from its oldest end
        assert stands[0] < 15 or stands[1:] == (len(lane), len(theirs)), (bound, stands)
        told = [row["line"] in room or row["gist"]["summary"] in room for row in lane]
        # A step may bring one whole reply back in place of others of the same weight, never more.
        assert was is None or all(before - now <= 5 for before, now in zip(was, stands)), (bound, was, stands)
        assert told == sorted(told), bound  # the results of the oldest works go into the room's range first
        was = stands
    assert not kept and (not install or 0 < was[1] < len(lane)), was


def test_a_talk_nobody_told_keeps_its_fresh_end_in_words_and_not_every_row_by_its_address():
    """An outside chat with no finished work in it: naming each old row by a bare address took the room of the talk, and two
    or three of the newest rows stood in words. The rows stand whole from the newest, and one line of range has the rest."""
    lane = [syn.spoken(n, "ouroboros" if n % 2 else "human", 700) for n in range(120)]
    for row in lane:
        row["owner_side"] = False
    snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), story=syn.placed_pages(20, 1_500),
                            conversations=[syn.conversation(n, notes=1, words=1, word_chars=900, owner=True) for n in range(10)])
    need = tokens(snapshot, mf.telling_level(snapshot))
    for share in (0.8, 0.6, 0.4):
        level = mf.fit_memory_view(snapshot, frame(int(need * share)))
        room = mv.render_room(snapshot, level)
        whole = [row["line"] in room for row in lane]
        assert whole == sorted(whole) and sum(mv.json_chars(row["line"]) // 4 for row in lane if row["line"] in room) > need * share / 4
        assert "read by address" not in room and f"{len(lane) - sum(whole)} earlier rows, oldest first, by address" in room


def test_the_earlier_results_of_my_other_conversations_come_back_beside_the_fresh_talk_and_my_newest_tellings():
    """My human, 11 Nov 2026: the results of all works stay for the neighbouring conversations while old replies here yield;
    22 Dec: the fresh talk stands whole. Beside my tellings a neighbour kept its last result alone, and the rest of the room
    went to pages. The earlier results, the whole replies and my newest tellings share it."""
    snapshot = ordinary_install()
    for group in snapshot.conversations:
        room = group["rooms"][0]
        for n in range(6):
            summary = f"{group['key']} result {n} stands. " + syn.prose(500)
            task = dict(syn.task_line(n, room["room_id"], 60), task=f"{group['key']}-{n}", chars=300)
            task.update(line=f"{task['line']}; «{summary}»", line_without_gist=task["line"],
                        gist={"summary": summary, "address": task["first"], "ts": task["ts"], "room_id": room["room_id"]})
            room["tasks"].append(task)
    need, lane = tokens(snapshot, mf.telling_level(snapshot)), snapshot.room["lane1"]
    for extra, stand in ((0, 1), (1_000, 4), (3_000, 6), (9_000, 6)):
        level = mf.fit_memory_view(snapshot, frame(need + extra))
        room, gone = mv.render_room(snapshot, level), dict(level.addressed)
        results = [sum(f"{group['key']} result {n} stands." in room for n in range(6)) for group in snapshot.conversations]
        replies, pages = [row["line"] in room for row in lane], [page["id"] not in gone.get("F5l", ()) for page in snapshot.story]
        assert results == sorted(results) and sum(results) >= 10 * stand, (extra, results)  # the oldest conversation's go first
        assert replies == sorted(replies) and any(replies) is (extra >= 3_000), (extra, replies)
        assert pages == sorted(pages) and (extra == 9_000) <= sum(pages) and sum(pages) * 1_600 // 4 <= extra / 2 + 400, (extra, sum(pages))


@pytest.mark.parametrize("one_work", [True, False], ids=["the replies of its own work", "replies of others"])
def test_a_last_reply_too_large_for_the_start_comes_back_for_the_window_before_any_other(one_work):
    """The reply my human answers may spend the room kept for the work, and it comes first. What stands before it took a part
    of that room, so the window held it no more, at every start again: the earlier replies of its own work, which show
    nothing while the last one stands by the gist, or any smaller reply that fitted the start."""
    chars = (20_000, 80_000) if one_work else (20_000, 32_000, 80_000)
    lane = [dict(syn.spoken(n, "ouroboros", size)) for n, size in enumerate(chars)]
    lane[-1]["protected_reply"] = True
    for n, row in enumerate(lane):
        key = "w" if one_work else f"w{n}"
        row.update(task_id=key, work_id=key, gist={"summary": "The count is done.", "ts": row["ts"], "address": row["address"], "room_id": "1"})
    snapshot = syn.snapshot(room_facts=syn.room(lane1=lane))
    least = tokens(snapshot, mf.fit_memory_view(snapshot, frame(0, 0)))
    level = mf.fit_memory_view(snapshot, frame(least + 6_000, least + 22_000))
    room = mv.render_room(snapshot, level)
    assert lane[-1]["line"] in room and tokens(snapshot, level) <= least + 22_000
    assert not any(row["line"] in room for row in lane[:-1])


def test_the_reply_my_human_answers_is_not_lost_to_the_overhead_of_one_other_conversation():
    """That reply may spend the room kept for the work. With one other conversation, holding one short message of my human's,
    the count of conversations and the line on reading an address weighed more than what they replaced; the start fitted
    without the reply, so nobody took them back, and the reply lacked that much of the window at every start."""
    reply = dict(syn.spoken(1, "ouroboros", 80_000), protected_reply=True)
    snapshot = syn.snapshot(room_facts=syn.room(lane1=[reply]), conversations=[syn.conversation(0, notes=0, words=1, word_chars=100, owner=True)])
    line = [f"{step}:{ident}" for step, ident, *_ in mf.degradable_elements(snapshot) if step == "F6g"][-1]
    physical = tokens(snapshot, mf.level_with(snapshot, mv.FULL_VIEW, [line]))
    level = mf.fit_memory_view(snapshot, frame(physical - 16_000, physical))
    assert reply["line"] in mv.render_room(snapshot, level) and tokens(snapshot, level) <= physical


def test_a_relay_that_alone_holds_my_humans_words_here_costs_the_talk_nothing_while_the_work_keeps_a_room():
    """A message of mine that brings their words from another chat is their only copy in this room, so it stands whole, and it
    came before the talk: beside a few of them two of my newest replies were left. The room kept for the work pays for them
    now, for as many as it holds. With one more than that they all came first once again, and nothing else had a turn:
    33 relays left fifteen of my newest replies, 34 left one. What that room cannot pay for is a row of the talk like any
    other, from the newest: old ones take nothing, fresh ones the talk's own turns and no other side's. For a time they never
    came back at all, and the talk broke at the newest of them however wide the window was."""
    talk = [syn.spoken(100 + 2 * n, "ouroboros", 1_600) for n in range(20)]
    talk[-1]["protected_reply"] = True
    groups = [syn.conversation(20 + i, notes=1, words=4, word_chars=900, owner=True) for i in range(20)]
    words, seen = [word for group in groups for word in group["rooms"][0]["words"]], {}

    def start(many, budget=None, minute=0, physical=45_000):
        relays = [dict(syn.spoken(minute + n, "ouroboros", 3_000), owner_quoted=[""]) for n in range(many)]
        lane = sorted([*relays, *talk], key=lambda row: row["pos"])
        snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), conversations=groups, story=syn.placed_pages(20, 1_500))
        level = mf.fit_memory_view(snapshot, {"margin": 20_000, "physical": physical, "budget": budget})
        room = mv.render_room(snapshot, level)
        assert tokens(snapshot, level) <= (physical if budget is None else budget)
        whole = [row["line"] in room for row in lane]
        assert not 100 < minute < 138 or whole == sorted(whole)  # among my replies each has its own place
        return [row["line"] in room for row in relays], [row["line"] in room for row in talk], shown_as(level, words)
    for many in (0, 1, 10, 33, 34, 80):
        relays, *rest = start(many)
        seen[many] = sum(relays)
        assert rest == list(start(0)[1:]) and rest[0].count(True) > 10 and rest[1].count(2) > 20 and relays == sorted(relays), many
    assert seen == {0: 0, 1: 1, 10: 10, 33: 32, 34: 32, 80: 32}, seen
    # A target my human chose keeps no such room, nor does a running view that narrows to what the window itself holds.
    for frame_of in ({"budget": 20_000}, {"physical": 20_000}):
        alone, old, fresh = start(0, **frame_of), start(34, **frame_of), start(34, minute=200, **frame_of)
        assert old == ([False] * 34, *alone[1:]) and alone[1].count(True) > 10, frame_of
        assert 0 < sum(fresh[0]) < 34 and fresh[0] == sorted(fresh[0]) and fresh[1][-1], frame_of
        assert abs(fresh[2].count(2) - alone[2].count(2)) <= 1, frame_of  # a relay is a larger piece than a reply: to one message
        for minute in (125, 135):
            one = start(1, minute=minute, **frame_of)
            assert one[0] == [True] and one[1].count(True) >= alone[1].count(True) - 2, (frame_of, minute)
    # Where that room cannot pay for all, the reply my human answers comes first: here it is too long for a turn of its own.
    talk[-1] = {**syn.spoken(138, "ouroboros", 32_000), "protected_reply": True}
    relays, mine, _theirs = start(30, physical=29_000)
    assert mine[-1] and relays[-1] and not relays[0]


def test_a_row_lighter_than_its_address_steps_down_only_into_the_range():
    """A bare address in place of a short answer costs more than the answer and hides it: a work that had to narrow took it
    and stayed over its bound. Such a row stands in words or inside the range of the room's rows, which costs nothing."""
    lane = [dict(syn.spoken(n, "human", 900 if n % 2 else 1), owner_side=False) for n in range(40)]
    snapshot = syn.snapshot(room_facts=syn.room(lane1=lane))
    for bound in range(500, tokens(snapshot), 150):
        level = mf.fit_memory_view(snapshot, frame(bound, bound), kept=mv.FULL_VIEW, saving=tokens(snapshot) - bound)
        room = mv.render_room(snapshot, level)
        assert tokens(snapshot, level) <= bound and not any(mv._row_pointer(row, "words") in room for row in lane[::2]), bound
    least = mv.render_room(snapshot, mf.fit_memory_view(snapshot, frame(0, 0)))
    assert "40 earlier rows, oldest first, by address" in least and not any(row["line"] in least for row in lane)
    # A work that already holds a range, with only short rows beside it, narrows further into the same range.
    kept = mf.level_with(snapshot, mv.FULL_VIEW, ["F7p:bare:" + row["address"] for row in lane[1::2]] + ["F7a:1"])
    held = tokens(snapshot, kept)
    narrowed = mf.fit_memory_view(snapshot, frame(held, held), kept=kept, saving=100)
    assert tokens(snapshot, narrowed) <= held - 100 and lane[38]["line"] in mv.render_room(snapshot, narrowed)


def test_a_range_that_holds_no_row_hides_no_result():
    """Works whose replies stand whole have their gist beside them; a range of the room's rows takes that away. A walk that
    gave every row back but kept the empty range lost the gist of the newest work and named no emergency."""
    snapshot = ordinary_install(0)
    lane, tasks = snapshot.room["lane1"], [dict(syn.task_line(n, "1", 600), task=f"w{n}") for n in range(20)]
    for task, row in zip(tasks, lane):
        task.update(gist=row["gist"], line_without_gist=task["line"], line=f"{task['line']} — summary: «{row['gist']['summary']}»")
    snapshot = dataclasses.replace(snapshot, room={**snapshot.room, "lane2": tasks})
    facts, last = [f"F1:{task['first']}" for task in tasks], ["F2:work:w0:final", "F7a:1"]
    beside, empty = (mv.render_room(snapshot, mf.level_with(snapshot, mv.FULL_VIEW, forms)) for forms in (facts + last[:1], facts + last))
    assert empty == beside and all(row["gist"]["summary"] in empty for row in lane)
    held = mv.render_room(snapshot, mf.level_with(snapshot, mv.FULL_VIEW, [*facts, "F2:bare:work:w0:final", "F7a:1"]))
    assert "1 earlier rows, oldest first" in held and "Work 0 is done" not in held


def test_a_work_goes_by_its_address_only_where_that_shortens_the_view():
    """The gist of a work that stands by its address returns to its task's line. Priced without it, the address looked like a
    saving of the whole gist, and a work that had to narrow came out longer than before."""
    lane = [dict(syn.spoken(n, "ouroboros", 2_400), task_id="w", work_id="w") for n in range(3)]
    gist = {"summary": "The count is done. " + syn.prose(300), "ts": lane[-1]["ts"], "address": lane[-1]["address"], "room_id": "1"}
    task = dict(syn.task_line(0, "1", 20), task="w", gist=gist)
    task.update(line_without_gist=task["line"], line=f"{task['line']} — summary: «{gist['summary']}»")
    snapshot = syn.snapshot(room_facts={**syn.room(lane1=[dict(row, gist=gist) for row in lane]), "lane2": [task]})
    kept = mf.level_with(snapshot, mv.FULL_VIEW, ["F2:work:w:final"])
    least = mf.fit_memory_view(snapshot, frame(0, 0), kept=kept, saving=10**6)
    assert tokens(snapshot, least) <= tokens(snapshot, kept)


def test_room_that_a_large_opening_left_goes_to_the_fresh_talk_and_not_to_old_pages():
    """An account written before leads yields to its opening just below my tellings, and what it leaves is more than was
    missing. That room went to old pages whole while the newest replies of finished works stood by their gists."""
    snapshot = ordinary_install()
    old = {key: value for key, value in account(0, 9_000).items() if key != "lead_rule"}
    snapshot = dataclasses.replace(snapshot, story=(old, *snapshot.story))
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot, mf.telling_level(snapshot)) - 1))
    room, gone = mv.render_room(snapshot, level), dict(level.addressed)
    replies = [row["line"] in room for row in snapshot.room["lane1"]]
    assert sum(replies) >= 2 and replies == sorted(replies)
    assert all(page["id"] in {*gone["F5l"], *gone.get("F5", ())} for page in snapshot.story)


@pytest.mark.parametrize("quoted", [False, True], ids=["alone", "beside a long quote on a record"])
def test_a_few_words_elsewhere_stand_where_the_line_that_counts_them_costs_more(quoted):
    """A word of my human's in another conversation weighs less than the line that would count it: with it in the count the view
    was larger than with the word, and a start that fitted went on to its last forms. A long quote of theirs on a record,
    weighed together with it, had hidden that: what the quote saves is not the word's. Messages that weigh more are counted."""
    story = syn.placed_pages(6, 1_500)
    if quoted:
        story[2]["quotes"] = [{"speaker": "human", "address": "row:1@q", "text": KEEP * 40}]
    for chars, words in ((3, 1), (300, 2)):
        snapshot = syn.snapshot(room_facts=syn.room(lane1=[syn.spoken(1, "ouroboros", 4_000)]), story=story,
                                conversations=[syn.conversation(0, notes=1, words=words, word_chars=chars, owner=True)])
        said = snapshot.conversations[0]["rooms"][0]["words"]
        least = mf.fit_memory_view(snapshot, frame(0, 0))
        gone = [ident for ident in dict(least.addressed).get("F7", ()) if not ident.startswith("quote:")]
        assert gone == ([] if words == 1 else [f"count:{word['id']}" for word in said])
        assert (KEEP in mv.render_story(snapshot, least)) is False
        counted = mf.level_with(snapshot, least, [f"F7:count:{word['id']}" for word in said], owner_note=True)
        assert words == 2 or tokens(snapshot, least) < tokens(snapshot, counted)


def test_a_message_and_the_count_of_its_conversation_are_weighed_together_too():
    """Each of the two counts changes what the other costs. While its conversation stood in the count, one short message did
    not pay for the line that names its room, and once the conversation had its own line back nobody asked again: a small
    Nano start sent the message as a number, though the view with its words was lighter. In no frame, its note included,
    does a count weigh more than what it counts."""
    def nano(snapshot, room, level=None):
        frame_of = dict(mode="nano", owner_mode="nano", window_tokens=10**6, known_window=True, output_reserve=8_192, ratio=1)
        roomy = mf.render_view_for_mode(snapshot, **frame_of, non_memory_tokens=0).facts["floor"]["allowance_tokens"]
        shown = mf.render_view_for_mode(snapshot, **frame_of, non_memory_tokens=roomy - room, level=level)
        assert shown.facts["floor"]["allowance_tokens"] == room
        return shown, mf.view_tokens(shown.story) + mf.view_tokens(shown.room)
    seen = set()
    for chars in (100, 320):
        snapshot = syn.snapshot(room_facts=syn.room(), conversations=[syn.conversation(0, words=1, word_chars=chars, owner=True)])
        for room in range(380, tokens(snapshot), 8):
            shown, weight = nano(snapshot, room)
            uncounted = dataclasses.replace(shown.level, addressed=tuple(pair for pair in shown.level.addressed if pair[0] not in ("F7", "F6a")))
            assert weight <= nano(snapshot, room, uncounted)[1], (chars, room)
            seen.add((chars, len(syn.one_number(shown.room))))
    assert {(100, 0), (320, 1)} <= seen, seen


def test_a_chosen_low_that_the_window_itself_cuts_shares_the_room_by_turns_too():
    """My human's Low takes nothing below my tellings. Where the window cannot hold even those, it is the same shortage as in
    a Max it lowered or in a Nano they chose, and the same rule: the fresh end of the talk stands whole beside the rest."""
    snapshot = syn.snapshot(room_facts=syn.room(lane1=[syn.spoken(i, "ouroboros", 4_000) for i in range(200)]),
                            story=[account(n, 8_000) for n in range(2)], conversations=[syn.conversation(i, notes=1, words=1, word_chars=4_000, owner=True) for i in range(200)])
    lane, theirs = snapshot.room["lane1"], [group["rooms"][0]["words"][0] for group in snapshot.conversations]
    for mode, owner_mode, rest in (("low", "low", 170_000), ("low", "max", 170_000), ("nano", "nano", 20_000)):
        shown = mf.render_view_for_mode(snapshot, mode=mode, owner_mode=owner_mode, window_tokens=400_000, known_window=True,
                                        output_reserve=65_536, ratio=1, non_memory_tokens=rest)
        gone = {plain(ident) for _step, ids in shown.level.addressed for ident in ids}
        back = [sum(mf.view_tokens(row["line"]) for row in side if row.get("id", row["address"]) not in gone) for side in (lane, theirs)]
        assert min(back) > 6_000 and abs(back[0] - back[1]) <= 2 * mf.view_tokens(lane[0]["line"]) and lane[-1]["line"] in shown.room, (owner_mode, back)
        # What the chosen target itself shortened stays so; a window alone gives my accounts their turn.
        assert {f"account-{n}" in beside_talk(snapshot, shown.level) for n in range(2)} == {owner_mode != "low"}


def test_a_chosen_low_spares_this_room_at_every_window_that_holds_it():
    """My human's Low never shortens this room for its target. On the way down the window still asked for more than the
    target's own cuts had given by then, so my replies here went first; my story yielded after them, the window could hold
    them again, and they stayed short: at 372,000 to 400,000 tokens almost all of twenty finished works stood by one line,
    at 1,000,000 all of them whole. What the window itself cannot hold stays short: the oldest, or one that is too large."""
    def start(sizes, window, **more):
        lane = [syn.said(n, "ouroboros", syn.prose(chars, "mine"), task_id=f"t{n}", work_id=f"t{n}",
                         gist={"summary": "The count is done.", "room_id": "1", "ts": "", "address": "", "pos": n}) for n, chars in enumerate(sizes)]
        lane.append(syn.said(len(sizes), "ouroboros", "Last reply.", protected_reply=True))
        story = [dict(page, text=page["text"].replace(".", ";")) if n < 80 else page for n, page in enumerate(syn.placed_pages(110, 6_000))]
        fit = mf.render_view_for_mode(syn.snapshot(room_facts=syn.room(lane1=lane), story=story), mode="low", owner_mode="low", window_tokens=window,
                                      known_window=True, output_reserve=65_536, ratio=1, non_memory_tokens=114_375, **more)
        bounds = mf.floor_allowances(window_tokens=window, output_reserve_tokens=65_536, non_memory_tokens=114_375, calibration_ratio=1,
                                     target_tokens=cb.OWNER_LOW_TARGET_TOKENS, target_input_only=True)
        return [row["line"] in fit.room for row in lane], mf.view_tokens(fit.story) + mf.view_tokens(fit.room), fit, bounds
    levels = set()
    for window in (372_000, 400_000, 1_000_000):
        whole, view, fit, bounds = start([4_000] * 20, window)
        assert all(whole) and bounds["margin"] < view <= bounds["window"] and fit.facts["floor"]["target_missed"], (window, whole, view)
        levels.add(fit.level.addressed)
    assert len(levels) == 1  # what the target took of my story is the same at each of them
    for sizes, passed in (([16_000] * 40, ()), ([8_000] * 20 + [100_000], (20,))):
        whole, view, fit, bounds = start(sizes, 372_000)
        fitting = [stands for n, stands in enumerate(whole) if n not in passed]
        assert fitting == sorted(fitting) and 4 < sum(fitting) < len(fitting) and not any(whole[n] for n in passed), whole
        assert view <= bounds["window"] < view + sizes[0] // 4 + 200, (view, bounds["window"])  # not one more of them fits
        assert fit.level.by_budget == len(dict(fit.level.addressed)["F5l"]), fit.level.steps  # the window's cuts are not the target's
    # Asked how small my memory can be, the walk still answers with this room at its shortest.
    assert sum(start([4_000] * 20, 372_000, shortest=True)[0]) == 1


def test_floor_fact_records_index_runs_against_its_element_order():
    """One representation of the selected forms: index runs in each step's element order, of the forms the fact names,
    exact for a give-back hole and for the mind's selection (F5l to F5, F8 labels to F8a); a fact written before the
    forms were versioned and an older fact's ids still read. A fact of counts alone, of another element order or of
    other forms is read anew, never as a step's first elements. The fact keeps one size whatever the history
    holds, and the trace keeps what a shortage reads without any element id."""
    import json
    from ouroboros.memory_inventory import VIEW_TRACE_KEY, shortage_from_trace

    replies = [syn.spoken(1, "ouroboros", 1_000), syn.spoken(2, "ouroboros", 20_000)]
    snapshot = syn.snapshot(room_facts=syn.room("1", lane1=replies))
    hole = mf.level_with(snapshot, mv.FULL_VIEW, ["F2:" + replies[1]["address"]])  # authored selection may have a hole
    facts = mf.view_facts(snapshot, hole, window_tokens=200_000, mode="max", allowances={})
    assert facts["floor"]["runs"] == {"F2": [[1, 1]]} and facts["floor"]["forms_version"] == mf.FORMS_VERSION == 8
    assert "addressed" not in facts["floor"] and mf.kept_level(snapshot, facts) == hole
    unversioned = {key: value for key, value in facts["floor"].items() if key != "forms_version"}
    assert mf.kept_level(snapshot, {"floor": unversioned}) == mv.FULL_VIEW
    older = {"floor": {**unversioned, "addressed": hole.addressed, "runs": None, "element_order": None}}
    assert mf.kept_level(snapshot, {"floor": {k: v for k, v in older["floor"].items() if k != "runs"}}) == mv.FULL_VIEW
    for anew in ({"steps": {"F2": 1}}, {**facts["floor"], "element_order": "another order"},
                 {**facts["floor"], "forms_version": mf.FORMS_VERSION + 1},
                 {**older["floor"], "forms_version": mf.FORMS_VERSION + 1}):
        assert mf.kept_level(snapshot, {"floor": anew}) == mv.FULL_VIEW  # never the first reply by its count
        budget = mf.kept_level(snapshot, {"floor": {**anew, "steps": {"F2": 1}, "by_budget": 1}})
        assert budget == mv.FloorLevel(by_budget=1)  # the owner's mode budget still frames the walk, no element kept
    room = syn.room("1", notes=3, lane1=[syn.spoken(i, "ouroboros", 400) for i in range(4)])
    chosen = syn.snapshot(room_facts=room, story=syn.pages(4, 400))
    pages, notes = [page["id"] for page in chosen.story], [note["id"] for note in room["notes"]]
    mind = mf.level_with(chosen, mv.FULL_VIEW, [f"F5l:{pages[0]}", f"F5l:{pages[2]}", f"F2:{room['lane1'][1]['address']}",
                                                *(f"F8:{ident}" for ident in notes)])
    mind = mf.level_with(chosen, mind, [f"F5:{pages[2]}", "F8a:1"])
    assert dict(mind.addressed) == {"F2": (room["lane1"][1]["address"],), "F5l": (pages[0],), "F5": (pages[2],),
                                    "F8": tuple(notes), "F8a": ("1",)}
    assert mf.kept_level(chosen, mf.view_facts(chosen, mind, window_tokens=92_000, mode="max", allowances={})) == mind
    sizes = []
    for words in (15, 1_500):  # 150 and 15,000 words of ten other conversations, every one by address
        many = syn.snapshot(room_facts=syn.room("1"), conversations=[syn.conversation(i, words=words) for i in range(10)])
        level = mf.fit_memory_view(many, frame(0))
        assert dict(level.steps)["F6w"] == 10 * words
        trace = {VIEW_TRACE_KEY: mf.trace_facts(mf.view_receipt(many, "", "", mf.view_facts(
            many, level, window_tokens=92_000, mode="max", allowances={})))}
        text = json.dumps(trace)
        assert shortage_from_trace(trace) is None  # the global unread count is a window fact, not a retelling debt
        assert many.conversations[0]["rooms"][0]["words"][0]["id"] not in text
        sizes.append(len(text))
    assert sizes[1] < 1.2 * sizes[0], f"floor fact bytes at 150 and 15,000 words: {sizes}"


def test_story_cuts_old_pages_before_fresh_retellings_without_changing_display(tmp_path):
    from ouroboros.chronicle_store import ChronicleStore
    from tests.test_chronicle_tools import addr, chat, ctx_for, ts, write

    store, ctx = ChronicleStore(tmp_path), ctx_for(tmp_path)
    store.ensure_activated()
    ids = []
    for n in range(3):
        row = chat(tmp_path, [{"chat_id": 1, "direction": "in", "ts": ts(n), "text": f"Words {n}"}])[0]
        ids.append(write(ctx, kind="page", text=f"Page {n}. " + "p" * 8_000,
                         covers={"from": addr(row), "to": addr(row)}, told=[addr(row)])["node_id"])
    part = write(ctx, kind="part", text="Fresh retelling. " + "r" * 8_000, member_ids=ids[1:],
                 expected_sequence=store.room_head("1"))["node_id"]
    snapshot = mv.capture_memory_view(tmp_path, {"id": "next0001", "chat_id": 1}, mv.ROLE_DEFAULTS["integrator"])
    assert [entry["id"] for entry in snapshot.story] == [part, ids[0]]  # cache-friendly display
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot) - 100))
    assert dict(level.addressed)["F5l"] == (ids[0],)
    story = mv.render_story(snapshot, level)
    assert "Fresh retelling." in story and "Page 0." in story and "p" * 8_000 not in story


def test_page_sentence_rung_uses_covered_age_even_when_publication_order_differs():
    old, recent = [{**page, "floor_order": [n, n + 1]} for n, page in enumerate(syn.pages(2, 8_000))]
    snapshot = syn.snapshot(story=[recent, old])
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot) - 100))
    assert dict(level.addressed) == {"F5l": (old["id"],)}
    story = mv.render_story(snapshot, level)
    assert recent["text"] in story and old["text"] not in story
    assert story.index("Page 1.") < story.index("Page 0.")  # display remains publication order
    elements = mf.floor_elements(snapshot)
    assert [ident for step, ident, *_ in elements if step == "F5"] == [old["id"], recent["id"]]


def test_story_giveback_does_not_restore_an_old_small_page_over_a_newer_retelling():
    old = {**syn.pages(1, 1_000)[0], "floor_order": [0, 1]}
    part = {**syn.pages(1, 20_000)[0], "id": "fresh-part", "kind": "part", "floor_order": [1, 4]}
    snapshot = syn.snapshot(story=[part, old])
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot) - 2_000))
    assert dict(level.addressed)["F5l"] == (old["id"], part["id"])
    assert mf.fit_memory_view(snapshot, frame(tokens(snapshot))) == mv.FULL_VIEW
    # The same of two that take turns with the talk, and the newer one that fits nowhere holds up no account I selected.
    old, part = dict(syn.placed_pages(1, 1_000)[0]), dict(syn.placed_pages(2, 8_000)[1])
    mine = {**account(0, 3_000), "floor_order": [1, 1]}
    lane = [syn.spoken(n, "ouroboros", size) for n, size in enumerate((6_000, 200))]
    lane[0].update(task_id="w", work_id="w", gist={"summary": "The count is done.", "ts": lane[0]["ts"], "address": lane[0]["address"], "room_id": "1"})
    snapshot = syn.snapshot(story=[mine, old, part], room_facts=syn.room(lane1=lane))
    leads = tokens(snapshot, mf.telling_level(snapshot))
    assert dict(mf.fit_memory_view(snapshot, frame(leads + 1_000)).addressed)["F5l"] == (old["id"], part["id"])


def _held_story(count, chars, shortened):
    """A parent's view of ``count`` placed pages, the level that holds ``shortened`` (step, page index) forms, and the
    floor it carries to a default child (``story_floor_of``)."""
    story = syn.placed_pages(count, chars)
    parent = syn.snapshot(story=story)
    level = mf._elements(parent).level({(step, story[n]["id"]) for step, n in shortened})
    return story, parent, level, mf.story_floor_of(syn.held_plan(parent, level), "max")


def test_a_default_child_starts_at_its_parents_level_of_my_story_each_shortened_record_by_its_address():
    """Owner, 6 Dec 2026: a default child's start holds my story no finer than its parent held it when it scheduled
    the child. The parent carries places and ids alone (no text, no revision), two places a run; the child's story is
    the parent's byte for byte, names every shortened record's reader and keeps the rest whole, and a roomy start
    walks from there and takes nothing back. A story held whole carries nothing; an integrating view, a nanny and an
    unseeded child start from the whole view."""
    import dataclasses
    import json

    shortened = [("F5", n) for n in range(10)] + [("F5l", n) for n in range(10, 30)]
    story, parent, level, carried = _held_story(40, 3_000, shortened)
    text = json.dumps(carried)
    assert set(carried) == {"forms", "sequence", "F5", "F5l"} and carried["sequence"] == 10_000
    assert [len(run) for step in ("F5", "F5l") for run in carried[step]] == [2, 2]  # one run each: its two places
    assert "Page" not in text and "revision" not in text and len(text) < 300, text
    child = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=mf.carried_story_floor(carried))
    start = mf.inherited_level(child)
    assert mv._story_key(start) == mv._story_key(level)
    shown = mv.render_story(child, start)
    assert shown == mv.render_story(parent, level)  # the same story bytes as its parent holds
    assert all(f"memory_read(node_id='{page['id']}')" in shown for page in story[:30])
    assert all(page["text"] in shown for page in story[30:]) and story[10]["text"] not in shown
    roomy = mf.render_view_for_mode(child, mode="max", owner_mode="max", window_tokens=10**7, known_window=True,
                                    output_reserve=0, ratio=1.0, non_memory_tokens=0)
    assert roomy.level == start and mf.PARENT_LEVEL in roomy.note and "the window" not in roomy.note
    assert mf.story_floor_of(syn.held_plan(parent, mv.FULL_VIEW), "max") == {}  # a story held whole carries nothing
    assert mf.story_floor_of(syn.held_plan(parent, level, sequence=None), "max") == {}  # nor a view that read none
    for view in (parent, syn.snapshot(role="child", story=story), syn.snapshot(role="nanny", story=story),
                 dataclasses.replace(syn.snapshot(role="nanny", story=story), story_floor=carried)):
        assert not mf.inherited_pairs(view) and mf.inherited_level(view) == mv.FULL_VIEW
        assert mf.render_view_for_mode(view, mode="max", owner_mode="max", window_tokens=10**7, known_window=True,
                                       output_reserve=0, ratio=1.0, non_memory_tokens=0).level == mv.FULL_VIEW


def test_a_childs_inherited_story_keeps_records_sealed_since_whole_and_outlives_a_fold_of_its_boundary(caplog):
    """A record sealed after the parent's capture comes whole even where its period falls inside a carried range, and
    a fold since then (the range's first pages gone into a part sealed after the capture) leaves the range's other
    pages at the parent's form: nothing finer than the parent held, nothing less. A floor written for other forms is
    not read, and that child's story starts whole, named once in the log."""
    import dataclasses

    story, _parent, _level, carried = _held_story(20, 2_000, [("F5l", n) for n in range(12)])
    late = {**story[0], "id": "page-late", "text": "Late page. " + syn.prose(2_000), "floor_order": [1_005, 10_001]}
    part = {**story[0], "id": "part-new", "kind": "part", "text": "A part of three pages. " + syn.prose(3_000),
            "floor_order": [1_000, 10_002]}
    now = [part, *story[3:5], late, *story[5:]]
    child = dataclasses.replace(syn.snapshot(role="child", story=now), story_floor=mf.carried_story_floor(carried))
    assert mf.inherited_pairs(child) == {("F5l", page["id"]) for page in story[3:12]}
    shown = mv.render_story(child, mf.inherited_level(child))
    assert late["text"] in shown and part["text"] in shown and story[12]["text"] in shown
    assert not any(page["text"] in shown for page in story[3:12])
    assert mf.carried_story_floor(carried) == carried
    assert mf.carried_story_floor({**carried, "forms": mf.FORMS_VERSION + 1}) == {}
    assert "A carried story floor of other forms is not read" in caplog.text


def test_a_carried_run_of_lead_tellings_never_spans_two_stages():
    """A step's order lists its stages one after another: the lead tellings of pages with a lead rule, then the first
    sentences of pages without one. A parent holding the last of the one and the first of the other carries two runs,
    so a page of the first stage that its parent never listed (a fold withdrawn between the captures) is not taken
    for one of the second's run and comes whole; every form its parent held is found again."""
    import dataclasses

    story = syn.placed_pages(10, 3_000)
    for page in story[6:]:
        page.pop("lead_rule")  # first sentences: the later stage of the same step
    held = {("F5l", page["id"]) for page in story[3:8]}  # the last three lead tellings and the first two openings
    parent = syn.snapshot(story=story)
    carried = mf.story_floor_of(syn.held_plan(parent, mf._elements(parent).level(held)), "max")
    assert [[mf.STAGES[place[0]] for place in run] for run in carried["F5l"]] == [
        ["story_ordinary", "story_ordinary"], ["story_openings", "story_openings"]]
    withdrawn = {**story[5], "id": "page-unfolded", "text": "Unfolded page. " + syn.prose(3_000),
                 "floor_order": [1_006, 99]}  # after the held lead tellings, read by the parent's capture
    child = dataclasses.replace(syn.snapshot(role="child", story=[*story, withdrawn]),
                                story_floor=mf.carried_story_floor(carried))
    assert held <= mf.inherited_pairs(child) and ("F5l", "page-unfolded") not in mf.inherited_pairs(child)
    assert withdrawn["text"] in mv.render_story(child, mf.inherited_level(child))


@pytest.mark.parametrize("written", [(0, 1), (1, 0)], ids=["main-first", "main-last"])
@pytest.mark.parametrize("replied", ["after", "before"])
def test_the_word_my_human_said_later_stays_when_one_of_two_quotes_must_go(tmp_path, replied, written):
    """He asked to send a draft and then took it back, in two rooms. Main's page also holds a reply of mine, after both or
    before both, so its first or its last row stands on the wrong side of the other page's: neither says how old the word
    it quotes is. When one quote must go it is the earlier word, whichever page carries it and whichever I wrote first."""
    from tests.test_memory_sealing import addr, chat, ctx_for, ts, write
    from ouroboros.chronicle_store import ChronicleStore

    ChronicleStore(tmp_path).ensure_activated()
    words = ["Send the draft to the project when it is ready. " * 4, "I changed my mind: keep the draft private for now. " * 4]
    said = [(1, "in", words[0]), (555, "in", words[1]), (1, "out", "Read.")] if replied == "after" else [
        (1, "out", "The draft is here."), (555, "in", words[0]), (1, "in", words[1])]
    rows = chat(tmp_path, [{"chat_id": room, "direction": way, "ts": ts(n + 1), "text": text} for n, (room, way, text) in enumerate(said)])
    pages = [(1, 0, 2, 0 if replied == "after" else 2), (555, 1, 1, 1)]  # room, first and last row covered, the row quoted
    ids = {}
    for room, first, last, quoted in (pages[n] for n in written):
        made = write(ctx_for(tmp_path, "writer01", current_chat_id=room), kind="page", text="A word on the draft. " + "The terms are his. " * 20,
                     covers={"from": addr(rows[first]), "to": addr(rows[last])},
                     quotes=[{"address": addr(rows[quoted]), "text": said[quoted][2].strip(), "speaker": "human"}])
        assert made["ok"], made
        ids[words.index(said[quoted][2])] = made["node_id"]
    task = {"id": "next0001", "chat_id": 1}
    snapshot = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    by_age = [f"quote:{ids[0]}:0", f"quote:{ids[1]}:0"]
    assert [ident for step, ident in mf._elements(snapshot).listed if ident.startswith("quote:")] == by_age
    least = mf.fit_memory_view(snapshot, frame(0))
    assert set(by_age) <= set(dict(least.addressed)["F7"])
    level = mf.fit_memory_view(snapshot, frame(tokens(snapshot, least) + mf.view_tokens(max(words, key=len)) + 60))
    text = mv.render_story(snapshot, level)
    assert [word.strip() in text for word in words] == [False, True]
    placed = [entry["id"] for entry in snapshot.story]  # my pages stay where I published them
    assert placed == sorted(placed, key=lambda ident: next(entry["floor_order"][1] for entry in snapshot.story if entry["id"] == ident))


def test_my_humans_quotes_are_read_by_the_time_in_their_address_in_the_view_and_in_a_childs_floor():
    """The time is the row's own, in UTC where it names no offset, as every period reads it; one that cannot be read goes
    first, and one time leaves the record's sequence and the quote's index to decide. A child finds again exactly the
    quotes its parent held by address, by the same places."""
    import dataclasses
    import json

    story = syn.placed_pages(6, 2_000)
    stamps = ["2026-09-05T10:00:00+00:00", "2026-09-05T08:00:00", "2026-09-05T12:30:00+05:00", "", "no time", "2026-09-05T08:00:00Z"]
    for page, stamp in zip(story, stamps):
        page["quotes"] = [{"speaker": "human", "address": f"row:1@{stamp}#{n:012x}", "text": f"WORD {page['id']} #{n}"} for n in range(2)]
    parent = syn.snapshot(story=story)
    listed = [ident for step, ident in mf._elements(parent).listed if step == "F7"]
    assert listed == [f"quote:{story[at]['id']}:{n}" for at in (3, 4, 2, 1, 5, 0) for n in range(2)]
    for count in range(1, len(listed) + 1):  # every run a walk can take: the oldest first
        dropped = {("F7", ident) for ident in listed[:count]}
        carried = json.loads(json.dumps(mf.story_floor_of(syn.held_plan(parent, mf._elements(parent).level(dropped)), "max")))
        child = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=mf.carried_story_floor(carried))
        assert len(carried["F7"]) == 1 and mf.inherited_pairs(child) == dropped, count


def test_a_childs_inherited_story_leaves_out_exactly_the_owner_quotes_its_parent_held_by_address():
    """My human's words carried on a page (F7 story quotes) are found again by their index on the page: a child starts
    without exactly the quotes its parent's level held by their address, and every quote its parent kept stays in its
    story whole (BIBLE P1: my human's words come last)."""
    import dataclasses

    story = syn.placed_pages(6, 2_000)
    for page in story:  # two human quotes on every page
        page["quotes"] = [{"speaker": "human", "address": f"row:{page['id']}:{n}",
                           "text": f"OWNER QUOTE {page['id']} #{n}"} for n in range(2)]
    parent = syn.snapshot(story=story)
    dropped = {("F7", f"quote:{page['id']}:1") for page in story[:3]}  # the second quote of the first three pages
    carried = mf.story_floor_of(syn.held_plan(parent, mf._elements(parent).level(dropped)), "max")
    child = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=mf.carried_story_floor(carried))
    assert len(carried["F7"]) == 3 and mf.inherited_pairs(child) == dropped
    shown = mv.render_story(child, mf.inherited_level(child))
    kept = [(page, 0) for page in story] + [(page, 1) for page in story[3:]]
    assert all(f"OWNER QUOTE {page['id']} #{n}" in shown for page, n in kept)
    assert not any(f"OWNER QUOTE {page['id']} #1" in shown for page in story[:3])


def test_a_childs_inherited_forms_are_its_roles_slice_never_the_windows_cut():
    """The forms a child starts with from its parent's level of my story are the slice its role names (BIBLE P1): its
    shortest views hold them (``ordinary_level``, ``telling_level``, which the Max gate prices), the Body Map's test
    does not count them as memory a walk took below a telling (``untold_forms``), and its floor note names its
    parent's level for them and the window only for what its own walk took. The same forms in an unseeded child's
    view are the window's: below a telling, and named as the window's cut."""
    import dataclasses

    story, _parent, level, carried = _held_story(30, 3_000, [("F5", n) for n in range(10)])
    seeded = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=carried)
    plain = syn.snapshot(role="child", story=story)
    inherited = {("F5", page["id"]) for page in story[:10]}
    pairs = lambda shown: {(step, ident) for step, ids in shown.addressed for ident in ids}  # noqa: E731
    for minimum in (mf.ordinary_level, mf.telling_level):
        assert inherited <= pairs(minimum(seeded)) and not inherited & pairs(minimum(plain)), minimum
    assert tokens(seeded, mf.telling_level(seeded)) < tokens(plain, mf.telling_level(plain))
    assert mf.untold_forms(seeded, level, mf.TELLING_STAGES) == frozenset()
    assert mf.untold_forms(plain, level, mf.TELLING_STAGES) == inherited
    more = mf._elements(seeded).level(inherited | {("F5l", story[10]["id"])})
    assert mf.untold_forms(seeded, more) == frozenset() and mf.untold_forms(plain, more) == inherited
    notes = [mf.floor_note(shown, window_tokens=200_000, mode="max", snapshot=view)
             for view, shown in ((seeded, level), (seeded, more), (plain, level))]
    assert mf.PARENT_LEVEL in notes[0] and "the window" not in notes[0]
    assert mf.PARENT_LEVEL in notes[1] and "the window (200000 tokens)" in notes[1]
    assert mf.PARENT_LEVEL not in notes[2] and "the window (200000 tokens)" in notes[2]


def test_a_childs_floor_note_files_only_its_own_cuts_as_the_windows_and_as_emergencies():
    """Openings a child starts with from its parent's level of my story are that level, never an emergency of its own:
    a roomy start names the level and its forms apart, with no emergency wording. A cut its own walk takes on top (one
    more page's opening) is the window's, named as an emergency. A first send's soft ask whose start held only the
    parent's level names no window."""
    import dataclasses

    story, _parent, level, carried = _held_story(30, 3_000, [("F5", n) for n in range(10)])
    seeded = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=carried)
    roomy = mf.render_view_for_mode(seeded, mode="max", owner_mode="max", window_tokens=10**7, known_window=True,
                                    output_reserve=0, ratio=1.0, non_memory_tokens=0).note
    assert f"for {mf.PARENT_LEVEL}. Reduced forms — sent by my parent: story pointers: 10 lines/10 sources;" in roomy
    assert "emergency without my telling: none" in roomy, roomy
    more = mf._elements(seeded).level({*((step, ident) for step, ids in level.addressed for ident in ids),
                                       ("F5", story[10]["id"])})
    cut = mf.floor_note(more, window_tokens=200_000, mode="max", snapshot=seeded)
    assert f"for {mf.PARENT_LEVEL} and the window (200000 tokens)" in cut
    assert "emergency without my telling: story pointers: 1 lines/1 sources" in cut, cut
    soft = mf.floor_note(more, window_tokens=200_000, mode="max", snapshot=seeded, preference=dict(level.steps))
    assert "the window" not in soft and "this first send's smaller view" in soft, soft  # the window took none of mine
    assert "the window (200000 tokens)" in mf.floor_note(more, window_tokens=200_000, mode="max", snapshot=seeded,
                                                          preference=dict(more.steps))  # it took page 10 before the ask


def test_a_childs_note_counts_no_quote_its_parent_dropped_that_stands_beside_its_own_talk():
    """A child starts without the quotes its parent's story had to drop. Where its own window has room, a record stands whole
    beside its talk and says them there: its note went on counting them among what its parent had left out."""
    story = syn.placed_pages(3, 900)
    for page in story:
        page["quotes"] = [{"speaker": "human", "address": f"row:1@{page['id']}", "text": KEEP}]
    parent = syn.snapshot(story=story)
    level = mf._elements(parent).level({pair for page in story for pair in (("F5l", page["id"]), ("F7", f"quote:{page['id']}:0"))})
    child = dataclasses.replace(syn.snapshot(role="child", story=story), story_floor=mf.carried_story_floor(
        mf.story_floor_of(syn.held_plan(parent, level), "max")))
    held = {(step, ident) for step, ids in mf.inherited_level(child).addressed for ident in ids}
    for beside in ((), (story[2]["id"],), tuple(page["id"] for page in story)):
        shown = mf._elements(child).level(held | {("F5w", ident) for ident in beside})
        assert mv.render_story(child, shown).count(KEEP) + mv.render_room(child, shown).count(KEEP) == len(beside)
        own, sent = mf.floor_forms(child, shown)
        assert sent["sent"].get("story quotes", {"sources": 0})["sources"] == 3 - len(beside) and "story quotes" not in sent["emergency"]
        assert dict(own.steps) == ({"F5w": len(beside)} if beside else {})


def test_capture_protects_governing_words_and_does_not_recapture_for_fitting(tmp_path):
    shared.world(tmp_path)
    task = {"id": "turn0001", "chat_id": 1, "type": "task", "_is_direct_chat": True,
            "governing_owner_words": [{"text": "next please", "ref": "chat 1 / m1"}]}
    spec = mv.view_spec_for_task(task, tmp_path)
    snapshot = mv.capture_memory_view(tmp_path, task, spec)
    assert snapshot.active and snapshot.spec.work_room_levels == 1
    assert any(i.get("owner_side") and i.get("immune") for i in snapshot.room["lane1"])
    assert mv.snapshot_from_json(mv.snapshot_json(snapshot)) == snapshot
    before = mv.snapshot_json(snapshot)
    mf.fit_memory_view(snapshot, frame(0, 0))
    assert mv.snapshot_json(snapshot) == before


@pytest.mark.parametrize("governing, immune", [
    ([{"text": "да"}], {"m5"}),
    ([{"text": "да", "ref": "chat 1 / m3"}], {"m3"}),
    ([{"source": "initial_user"}, {"text": "да"}], {"m5"}),
])
def test_governing_words_protect_rows_by_identity_never_by_substring(tmp_path, governing, immune):
    shared.world(tmp_path)
    words = {"m3": "когда это будет готово?", "m4": "всегда проверяй логи", "m5": "да"}
    shared.append(tmp_path / "logs" / "chat.jsonl", *[shared.msg(f"2026-09-04T00:0{i}:00+00:00", text, client_message_id=key)
                                                      for i, (key, text) in enumerate(words.items())],
                  shared.msg("2026-09-04T00:09:00+00:00", "answered", direction="out", task_id="t4"))
    task = {"id": "turn0002", "chat_id": 1, "type": "task", "_is_direct_chat": True, "governing_owner_words": governing}
    lane1 = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path)).room["lane1"]
    assert {key for key in words for item in lane1 if item["ref"] == f"chat 1 / {key}" and item["immune"]} == immune


@pytest.mark.parametrize("names, expected", [(None, ""), (("memory_read",), ""),
    (("enable_tools",), "(enable_tools loads memory_read if permitted)"),
    (("list_available_tools",), "list_available_tools shows what this task can call)")])
def test_floor_receipt_names_reachable_sources_and_never_promises_lossless_recall(names, expected):
    note = mf.floor_note(mv.FloorLevel((("F5", ("p",)),)), window_tokens=200_000, mode="nano", tool_names=names)
    assert expected in note and "Nothing is lost" not in note and "brings it back" not in note
    assert "is reachable" not in note and "parent task" not in note  # no grant or reader the request does not carry
    assert "Read sources with memory_read" in note
    assert "chronicle_write" not in note


@pytest.mark.parametrize("mode", ["max", "low"])
def test_a_view_that_cut_nothing_still_says_nothing_outside_nano(mode):
    """Max and Low keep their silence byte for byte: their requests send memory_read's schema whole."""
    for names in (None, ("enable_tools",), ("memory_read",)):
        assert mf.floor_note(mv.FULL_VIEW, window_tokens=200_000, mode=mode, tool_names=names) == ""


LISTING_PATH = ("(memory_read was not among my tools when this view was rendered; list_available_tools shows what "
                "this task can call)")


@pytest.mark.parametrize("names, path", [
    (("compact_context", "enable_tools", "list_available_tools"), "(enable_tools loads memory_read if permitted)"),
    (("compact_context", "list_available_tools"), LISTING_PATH),
    (("compact_context",), "(memory_read was not among my tools when this view was rendered)"),
    (("compact_context", "enable_tools", "list_available_tools", "memory_read"), ""),
    (None, "")])
def test_a_nano_view_names_how_its_request_reaches_memory_read_even_when_it_cut_nothing(names, path):
    """The owner's choice: Nano keeps memory_read on demand. A view that cut nothing still names the existing route
    to it whenever its request lacks the schema -- the cue a quiet Nano lost -- and says nothing when the request
    sends it or its schemas are unknown (no claim). The note promises no whole memory and no grant: a missing schema
    is neither a missing permission nor missing memory, enable_tools loads the reader only where this task's policy
    permits it, and a single row is no ``from`` alone."""
    quiet = mf.floor_note(mv.FULL_VIEW, window_tokens=200_000, mode="nano", tool_names=names)
    assert quiet == (f"### Memory check\nAddresses this view shows read with memory_read.\n{path}" if path else "")
    assert not any(words in quiet for words in ("whole", "not missing", "Nothing is cut", "from=<row: address>"))
    cut = mf.floor_note(mv.FloorLevel((("F5", ("p",)),)), window_tokens=200_000, mode="nano", tool_names=names)
    assert cut.startswith("### Physical floor") and "### Memory check" not in cut and cut.endswith(path)


def test_a_roomy_nano_projection_carries_the_memory_check_only_while_its_request_lacks_the_reader():
    """The note reaches a real projection, priced with it, and leaves my story's bytes alone; once the request
    sends memory_read (loaded by enable_tools) a narrowed rebuild says nothing more."""
    snap = syn.snapshot(room_facts=syn.room("1", lane1=[syn.spoken(1, "human", 900)]))
    sent = ("compact_context", "enable_tools", "list_available_tools")

    def roomy(names):
        return mf.render_view_for_mode(
            snap, mode="nano", owner_mode="nano", window_tokens=1_000_000, known_window=True, output_reserve=8_192,
            ratio=1.0, non_memory_tokens=1_000, tool_names=names)

    fit = roomy(sent)
    assert fit.facts["floor"]["steps"] == {} and "### Physical floor" not in fit.room
    assert fit.room.endswith("\n\n### Memory check\nAddresses this view shows read with memory_read.\n"
                             "(enable_tools loads memory_read if permitted)")
    assert fit.story == mv.render_story(snap)  # the check is this room's block; my story keeps its bytes
    assert roomy((*sent, "memory_read")).room == mv.render_room(snap)


def test_a_selection_keeps_the_reader_path_of_the_request_that_follows_it(monkeypatch):
    """compact_context(view_address=…) renders the view again (``select_view``): before, its floor note lost the
    reader path, since no schema names reached it. It now names the path of the schemas the next request sends
    (the loop's boundary passes them), else those its start priced (a held primary view), and claims nothing
    when the start priced none."""
    from ouroboros import capability_evidence as ce
    from ouroboros import context_fit as cf

    snap = syn.snapshot(story=syn.pages(3, 3_000), room_facts=syn.room("1", lane1=[syn.spoken(1, "human", 900)]))
    core = cf.ContextCore("Required core", "Constitution", "b" * 4_000, "", "Identity", "f" * 1_000, '"Assignment"', memory_view=canonical_view(snap))
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    schemas = [{"type": "function", "function": {"name": name, "description": name, "parameters": {"type": "object"}}}
               for name in ("compact_context", "enable_tools", "list_available_tools", "read_file")]
    # Nano's standing set holds memory_read wherever a request carries it; this request leaves it out (a route's
    # schema ceiling, a contract), which is when the floor names the reader's path.

    def start(tools):
        return cf.build_context_fit_plan(None, core, {"id": "nano-room"}, preferred_mode="nano", tool_schemas=tools,
            route_resolver=lambda *_a, **_kw: ({"provider": "test", "model": "test"},
                                              ce.CapabilityEvidence(1_000_000, "confirmed", "metadata", "nano-route")))

    path = "(enable_tools loads memory_read if permitted)"

    def floor(plan):  # the note closes the room block: its lines, from its heading to the next blank line
        text = "\n\n".join(block["text"] for block in plan.messages_for("nano")[0]["content"])
        start_at = max(text.find("### Memory check"), text.find("### Physical floor"))
        end = text.find("\n\n", start_at)
        return "" if start_at < 0 else text[start_at:] if end < 0 else text[start_at:end]

    plan = start(schemas)
    assert plan.initial_mode == "nano" and floor(plan) == (
        f"### Memory check\nAddresses this view shows read with memory_read.\n{path}")
    address = next(f"{step}:{ident}" for step, ident, *_ in mf.floor_elements(snap) if step == "F5")
    for names, shown in ((None, True), (("compact_context", "enable_tools", "list_available_tools"), True),
                         (("compact_context", "enable_tools", "memory_read"), False)):
        selected = floor(mf.select_view(plan, "nano", [address], tool_names=names))
        assert selected.startswith("### Physical floor\nNano cuts for ") and selected.endswith(path) is shown, names
    assert path not in floor(mf.select_view(start(None), "nano", [address]))


def test_list_forms_do_not_address_new_or_immune_rows_and_stay_silent_when_fit():
    rows = [syn.spoken(i, 'ouroboros', 1000) for i in range(12)]
    rows[4] = {**syn.spoken(4, 'human', 1000), 'owner_side': True, 'immune': True}
    snap = syn.snapshot(room_facts=syn.room(lane1=rows), story=syn.pages(10, 2000))
    held = mf.level_with(snap, mv.FULL_VIEW, ['F2:' + r['address'] for r in rows[:4]])
    selected = mf.level_with(snap, held, ['F7a:1'])
    text = mv.render_room(snap, selected)
    assert '4 earlier rows, oldest first, by address' in text
    assert f"from='{rows[0]['address']}', to='{rows[3]['address']}'" in text
    assert all(row['line'] in text for row in rows[4:])
    assert mf.fit_memory_view(snap, frame(tokens(snap))) == mv.FULL_VIEW
    assert mf.fit_memory_view(snap, frame(10**9), kept=selected) == selected
    assert mf.kept_level(snap, mf.view_facts(snap, selected, window_tokens=92000, mode='nano', allowances={})) == selected
    note = mf.floor_note(selected, window_tokens=92000, mode='nano')
    assert 'aggregate row ranges' in note


def note_snapshot():
    room = syn.room(notes=6, lane1=[syn.spoken(0, 'human', 8000),
                                  *(syn.spoken(i, 'ouroboros', 8000) for i in range(1, 13))])
    room['lane1'][0].update(owner_side=True, carried=False)
    for index, note in enumerate(room['notes']):
        note['text'] = f'Label {index}.\n' + 'Authored detail. ' * 240
    return syn.snapshot(room_facts=room, story=syn.pages(5, 8000), conversations=[syn.conversation(0, notes=1)])


@pytest.mark.parametrize('physical', [None, 10**9])
def test_held_notes_follow_start_targets_and_requested_savings(physical):
    snap = note_snapshot()
    level = mf.fit_memory_view(snap, {'margin': 0, 'budget': 0, 'physical': physical}, saving=10**9)
    assert {'F8', 'F8a'} <= dict(level.steps).keys()
    assert all(note['id'] in mv.render_room(snap, level) for note in snap.room['notes'])
    roomy = mf.fit_memory_view(snap, {'margin': tokens(snap), 'budget': None, 'physical': physical})
    assert roomy == mv.FULL_VIEW


def test_notes_yield_late_to_shortage_without_taking_uncovered_owner_rows():
    snap = note_snapshot()
    prior = mf.level_with(snap, mv.FULL_VIEW, [f'{s}:{i}' for s, i, *_ in mf.floor_elements(snap)
                                             if s not in ('F8', 'F8a', 'F7')], owner_note=True)
    bound = tokens(snap, prior) - 1
    level = mf.fit_memory_view(snap, frame(bound), kept=prior)
    assert dict(level.addressed)['F8'] == (snap.room['notes'][0]['id'],)
    assert 'F8a' not in dict(level.steps)
    assert all(dict(level.addressed)[step] == ids for step, ids in prior.addressed)
    assert tokens(snap, level) <= bound
    assert snap.room['lane1'][0]['line'] in mv.render_room(snap, level)
    assert all(mv._note_lines([note])[0] in mv.render_room(snap, level) for note in snap.room['notes'][1:])
    facts = mf.view_facts(snap, level, window_tokens=92000, mode='nano', allowances={})
    assert mf.kept_level(snap, facts) == level
    assert '1 unsealed notes by label' in mf.floor_note(level, window_tokens=92000, mode='nano')


def test_notes_aggregate_only_when_all_the_label_lines_still_do_not_fit():
    snap = dataclasses.replace(note_snapshot(), story=())  # alone: beside my story the room is shared by turns
    lines = mf.level_with(snap, mv.FULL_VIEW, [f'{s}:{i}' for s, i, *_ in mf.floor_elements(snap)
                                             if s not in ('F8a', 'F7')], owner_note=True)  # remote counts precede note lists
    at_lines = mf.fit_memory_view(snap, frame(tokens(snap, lines)))
    assert dict(at_lines.steps)['F8'] == 6 and 'F8a' not in dict(at_lines.steps)
    level = mf.fit_memory_view(snap, frame(tokens(snap, lines) - 1), kept=lines)
    assert dict(level.steps)['F8'] == 6 and dict(level.steps)['F8a'] == 1
    text = mv.render_room(snap, level)
    assert mv._notes_line(snap.room['notes']) in text
    assert tokens(snap, level) < tokens(snap, lines)
    assert 'aggregate note lists' in mf.floor_note(level, window_tokens=92000, mode='nano')
    assert all(note['id'] in text for note in snap.room['notes'])
    assert mf.fit_memory_view(snap, frame(10**9), kept=level) == level


def test_this_rooms_notes_never_yield_to_lows_target_and_the_window_owns_its_cut():
    """SPEC 2.13 (owner 15.11.2026, 3A): this room does not yield to Low's target. The owner's Low target leaves this
    room's note whole and records its miss; a window whose own start bound cannot hold it shortens it, and the target's
    count (``by_budget``) never names that cut. Nano's number still takes it and owns that cut (owner 11.10, 13.10)."""
    snap = syn.snapshot(room_facts=syn.room(notes=1))
    snap.room['notes'][0]['text'] = 'Held meaning. ' + 'detail ' * 1000
    level = mf.fit_memory_view(snap, {'margin': 0, 'budget': 0, 'physical': 500})
    assert dict(level.steps)['F8'] == 1 and level.by_budget > 0

    def fit(mode, window, fixed):
        return mf.render_view_for_mode(snap, mode=mode, owner_mode=mode, window_tokens=window,
            known_window=True, output_reserve=65536, ratio=1, non_memory_tokens=fixed)
    roomy = fit('low', 1_000_000, 250_000)  # the rest of the request alone exceeds Low's 250,000
    assert 'F8' not in roomy.facts['floor']['steps'] and roomy.facts['floor']['target_missed']
    assert "Low's target (250,000 input tokens) is not met at this start" in roomy.note
    assert roomy.facts['floor']['no_memory_tokens'] == 250_000  # Low's input-only target screen (2A)
    tight = fit('low', 300_000, 250_000)  # the window's own start bound cannot hold the note
    assert tight.facts['floor']['steps']['F8'] == 1 and tight.facts['floor']['by_budget'] == 0
    assert 'only physical pressure can narrow them' not in tight.room
    small = fit('low', 200_000, 108_000)  # a window smaller than Low's target: its own bound takes the note
    assert small.facts['floor']['steps']['F8'] == 1 and small.facts['floor']['by_budget'] == 0
    assert small.facts['floor']['budget_allowance_tokens'] is None and 'mode budget' not in small.note
    nano = fit('nano', 1_000_000, 66_000)  # Nano's number takes the note and owns the cut
    assert nano.facts['floor']['steps']['F8'] == 1 and nano.facts['floor']['by_budget'] > 0
    assert not nano.facts['floor']['target_missed'] and "target (" not in nano.note
    assert 'only physical pressure can narrow them' not in nano.room


def test_lows_target_never_counts_the_windows_cut_of_my_humans_words():
    """Owner 15.11.2026 (3A): my human's words never yield to Low's target. When the window itself cannot hold an
    uncovered row of them, its address is the window's cut: the target's count (``by_budget``) never names it."""
    rows = [{**syn.spoken(0, "human", 200_000), "owner_side": True}]
    snap = syn.snapshot(room_facts=syn.room("1", lane1=rows))
    fit = mf.render_view_for_mode(snap, mode="low", owner_mode="low", window_tokens=400_000, known_window=True,
                                  output_reserve=65_536, ratio=1, non_memory_tokens=310_000)
    floor = fit.facts["floor"]
    assert floor["steps"]["F7"] == 1 and floor["target_missed"]  # 24,464 left beside the rest: the window's cut
    assert floor["by_budget"] == 0
    # Price the room with its real receipt at two edges. At the wider one four separate addresses also fit,
    # but the window has already chosen the range. In either case the fifth row keeps its words; one token less
    # room than the tight edge addresses the fifth too (the measured edge: Astra's case).
    rows = [{**syn.spoken(i, "human", 8_000), "owner_side": True} for i in range(8)]
    snap = syn.snapshot(room_facts=syn.room("1", lane1=rows))
    ids = tuple(row["address"] for row in rows[:4])
    span = ("F7a", ("1",))
    grouped = mv.FloorLevel((("F7", ids), span))
    separate = mv.FloorLevel((("F7", ids),))
    three = mv.FloorLevel((("F7", ids[:-1]), span))
    low = dict(mode="low", owner_mode="low", window_tokens=300_000, known_window=True,
               output_reserve=65_536, ratio=1)

    def price(level, fixed=225_000):
        drawn = mf.render_view_for_mode(snap, **low, non_memory_tokens=fixed, level=level)
        return mf.view_tokens(drawn.story) + mf.view_tokens(drawn.room)

    tight, wider = price(grouped), price(separate)
    assert tight < wider < price(three)
    for shape, bound in ((grouped, tight), (separate, wider)):
        fixed = low["window_tokens"] - low["output_reserve"] - bound
        assert price(shape, fixed) == bound < price(three, fixed)
        edge = mf.render_view_for_mode(snap, **low, non_memory_tokens=fixed)
        floor = edge.facts["floor"]
        assert (floor["steps"]["F7"], floor["steps"]["F7a"], floor["by_budget"]) == (4, 1, 0)
        assert rows[4]["line"] in edge.room
    over = mf.render_view_for_mode(snap, **low,  # one token less room than the tight edge: the fifth row's address
                                   non_memory_tokens=low["window_tokens"] - low["output_reserve"] - tight + 1)
    floor = over.facts["floor"]
    assert (floor["steps"]["F7"], floor["steps"]["F7a"], floor["by_budget"]) == (5, 1, 0)


def test_a_range_i_keep_takes_in_no_words_the_window_cuts_now():
    """A range of my human's rows I keep (``F7a``, my note written for the rows it then held) meets the window's own
    physical stage, which cuts a newer row of theirs to its address. The range never takes that row in: the words stand
    at their own address beside my rows. Only where even that leaves no room does the window range them as its own cut.
    Neither cut is the target's (``by_budget``)."""
    rows = [{**syn.spoken(i, "human", 20_000), "owner_side": True} for i in range(6)]
    snap = syn.snapshot(room_facts=syn.room("1", lane1=rows))
    mine, newer = [f"F7:{row['address']}" for row in rows[:5]], rows[5]["address"]
    kept = mf.level_with(snap, mv.FULL_VIEW, [*mine, "F7a:1"], owner_note=True)
    assert dict(kept.addressed)["F7a"] == ("1",) and newer not in dict(kept.addressed)["F7"]

    def measure(level):
        return tokens(snap, level)

    alone = measure(mf.level_with(snap, mv.FULL_VIEW, [*mine, f"F7:{newer}"], owner_note=True))
    ranged = measure(mf.level_with(snap, mv.FULL_VIEW, [*mine, f"F7:{newer}", "F7a:1"], owner_note=True))
    assert ranged < alone < measure(kept)
    cut = mf.fit_memory_view(snap, frame(None, alone), kept=kept, measure=measure)
    assert newer in dict(cut.addressed)["F7"] and "F7a" not in dict(cut.addressed) and cut.by_budget == 0
    window = mf.fit_memory_view(snap, frame(None, ranged), kept=kept, measure=measure)
    assert newer in dict(window.addressed)["F7"] and dict(window.addressed)["F7a"] == ("1",) and window.by_budget == 0


def test_shortening_sealed_project_words_leaves_my_open_range_in_place():
    """The window shortens an older, separately rendered owner row. Both separate open addresses and
    the already selected range fit after that cut; dropping the selected range is therefore observable."""
    sealed = syn.spoken(0, "human", 20_000)
    sealed["short"] = f"{sealed['head']} (read by address {sealed['address']})"
    opened = [{**syn.spoken(i, "human", 8_000), "owner_side": True} for i in range(1, 6)]
    snap = syn.snapshot(room_facts={**syn.room("1", lane1=opened), "project_words": [sealed]})
    mine = [f"F7:{row['address']}" for row in opened[:4]]
    kept = mf.level_with(snap, mv.FULL_VIEW, [*mine, "F7a:1"], owner_note=True)
    wanted = [f"F7:{sealed['address']}", *mine]
    separate = mf.level_with(snap, mv.FULL_VIEW, wanted, owner_note=True)
    grouped = mf.level_with(snap, separate, ["F7a:1"], owner_note=True)
    bound = tokens(snap, separate)
    assert tokens(snap, grouped) < bound < tokens(snap, kept)
    level = mf.fit_memory_view(snap, frame(None, bound), kept=kept)
    assert level.addressed == grouped.addressed and level.by_budget == 0
    text = mv.render_room(snap, level)
    assert sealed["short"] in text and sealed["line"] not in text and opened[-1]["line"] in text


def test_a_max_start_keeps_my_humans_words_while_its_books_are_whole():
    """The one order at a start (owner 15.11.2026, 4A; consilium 17.11): a Max start floored at my tellings never turns
    my human's words into addresses beside whole books; when the window cannot hold it the books go to chapter maps
    first, and only that frame lets the window take them."""
    rows = [{**syn.spoken(i, "human", 8_000), "owner_side": True} for i in range(3)]
    snap = syn.snapshot(room_facts=syn.room("1", lane1=rows))
    frame = dict(window_tokens=80_000, known_window=True, output_reserve=65_536, ratio=1, non_memory_tokens=10_000)
    start = mf.render_view_for_mode(snap, mode="max", owner_mode="max", **frame)
    assert "F7" not in start.facts["floor"]["steps"]
    maps = mf.render_view_for_mode(snap, mode="low", owner_mode="max", lowered_from="max", **frame)
    assert maps.facts["floor"]["steps"].get("F7")  # the chapter-map frame: the window may take the oldest


def test_short_notes_still_have_selectable_forms_and_a_saving_aggregate():
    snap = syn.snapshot(room_facts=syn.room(notes=20))
    addresses = [f'F8:{note["id"]}' for note in snap.room['notes']]
    lines = mf.level_with(snap, mv.FULL_VIEW, addresses)
    assert dict(lines.steps)['F8'] == 20
    assert tokens(snap, lines) > tokens(snap)
    assert mf.fit_memory_view(snap, frame(tokens(snap), tokens(snap))) == mv.FULL_VIEW
    aggregate = mf.fit_memory_view(snap, frame(0, tokens(snap) - 1))
    assert dict(aggregate.steps)['F8a'] == 1 and dict(aggregate.steps)['F8'] == 20
    assert tokens(snap, aggregate) < tokens(snap)
    restored = mf.level_with(snap, aggregate, [address + ':whole' for address in addresses])
    assert restored == mv.FULL_VIEW


def test_new_forms_do_not_inflate_a_short_notes_minimum_bound(monkeypatch):
    snap = syn.snapshot(room_facts=syn.room(notes=1))
    after = tokens(snap, mf.fit_memory_view(snap, frame(0, 0)))  # the floor's own walk with no room left
    with monkeypatch.context() as before:
        before.setattr(mf, 'LADDER', tuple(step for step in mf.LADDER if step not in ('F8', 'F8a')))
        whole = tokens(snap, mf.fit_memory_view(snap, frame(0, 0)))
    assert after == whole


def test_retold_words_fold_before_considered_ones_and_other_rooms_owner_words_before_this_rooms():
    """F6w folds told work, unread facts, then considered words; F7 takes my
    human's words of my other conversations before this room's; both only as physics demands."""
    group = syn.conversation(0, words=3)
    words = group["rooms"][0]["words"]
    for word, rank in zip(words, (2, 0, 1)):  # the oldest nobody considered, the middle retold, the newest considered
        word["rank"] = rank
        if rank == 0:
            word.update(kind="ouroboros", task_id="told", gist={"summary": "The reply settled it.",
                "room_id": group["rooms"][0]["room_id"], "address": word["address"], "ts": word["ts"]})
    owner = syn.conversation(1, words=2, owner=True)
    room = syn.room(lane1=[syn.spoken(0, "human", 300), syn.spoken(1, "ouroboros", 300)])
    snapshot = syn.snapshot(room_facts=room, conversations=[group, owner])
    order = [(step, ident) for step, ident, *_ in mf.floor_elements(snapshot)]
    assert [ident for step, ident in order if step == "F6w"] == [words[1]["id"], words[0]["id"], words[2]["id"], "bare:" + words[2]["id"]]
    theirs = [word["id"] for word in owner["rooms"][0]["words"]]
    f7 = [ident.removeprefix("count:") for step, ident in order if step == "F7"]  # so short that their first words are all of them
    assert f7[:len(theirs)] == theirs and room["lane1"][0]["address"] in f7[len(theirs):]
    assert not set(theirs) & {ident for step, ident in order if step == "F6w"}  # my human's words never fold early


def test_my_humans_words_of_other_conversations_keep_the_work_room_while_this_rooms_uncovered_words_spend_it():
    """My human's words of my other conversations are ordinary F7 elements of the walk: oldest first, after every rung
    but the last, they yield to keep the work room the start reserves (the margin) and to pay a requested saving, with
    few measures however many there are (240 rows here, ~1,700 on a real install). This room's uncovered owner words
    keep their right to the work room: whole above the margin, folded only at physical pressure."""
    owner = [syn.conversation(i, notes=1, words=4, word_chars=1_500, owner=True) for i in range(60)]
    here = {**syn.spoken(0, "human", 300), "owner_side": True}
    snapshot = syn.snapshot(room_facts=syn.room(lane1=[here]), story=syn.pages(3, 4_000), conversations=owner)
    calls = []

    def measure(level):
        calls.append(level)
        return tokens(snapshot, level)

    full = measure(mv.FULL_VIEW)
    level = mf.fit_memory_view(snapshot, {"margin": full // 3, "physical": full + 10, "budget": None}, measure=measure)
    theirs = [word for group in owner for word in group["rooms"][0]["words"]]
    shown = shown_as(level, theirs)
    assert {0, 2} <= set(shown) and shown == sorted(shown) and tokens(snapshot, level) <= full // 3  # oldest first
    assert here["line"] in mv.render_room(snapshot, level) and "F6a" not in dict(level.steps)  # the lines of those rooms had their turns
    assert len(calls) < 30, len(calls)
    words = owner[0]["rooms"][0]["words"]  # a group's line still saves once its owner words yield
    lined = mv.FloorLevel((("F6g", ("all:" + owner[0]["key"],)), ("F7", (*(word["id"] for word in words[2:]), *("count:" + word["id"] for word in words[:2])))))
    shown = mv.render_room(snapshot, lined)  # by first words or in the count; how a row reads said once for the block
    assert [owner_opening(word) in shown for word in words] == [word["address"] in shown for word in words] == [False, False, True, True]
    assert [many for many, *_rest in syn.one_number(shown)] == [2] and shown.count("Read row addresses with memory_read(") == 1
    paid = mf.fit_memory_view(snapshot, {"margin": None, "physical": full + 10, "budget": None}, saving=full // 2)
    assert dict(paid.addressed).get("F7") and tokens(snapshot, paid) <= full - full // 2  # a refusal's saving
    rows = [{**syn.spoken(i, "human", 4_000), "owner_side": True} for i in range(3)]
    alone = syn.snapshot(room_facts=syn.room(lane1=rows))
    whole = tokens(alone)
    kept = mf.fit_memory_view(alone, {"margin": whole // 2, "physical": whole + 10, "budget": None})
    assert "F7" not in dict(kept.steps) and tokens(alone, kept) > whole // 2  # this room's: the work room is theirs
    pressed = mf.fit_memory_view(alone, {"margin": whole // 2, "physical": whole - 100, "budget": None})
    assert dict(pressed.addressed)["F7"] == (rows[0]["address"],)  # and physics folds them, oldest first



def test_the_last_rung_counts_my_humans_words_apart_from_the_conversations_that_hold_them():
    """At the last rung (F6a, the groups to one count) my human's words of my other conversations have a number of their own
    beside that count, and a list that reads each of them; one F7 did not take stays whole under the line of its room. With a
    margin below that form the view stays above it: it occupies the work room up to the physical bound, and no rung
    deletes the number."""
    groups = [syn.conversation(i, words=6, word_chars=2_000, owner=True) for i in range(8)]
    snapshot = syn.snapshot(room_facts=syn.room(), conversations=groups)
    words = [word for group in groups for word in group["rooms"][0]["words"]]
    keys = tuple(group["key"] for group in groups)
    counted = mv.FloorLevel((("F6g", keys), ("F7", tuple("count:" + word["id"] for word in words)), ("F6a", keys)))
    full = tokens(snapshot)
    level = mf.fit_memory_view(snapshot, {"margin": tokens(snapshot, counted) - 1, "physical": full + 10, "budget": None})
    text = mv.render_room(snapshot, level)
    assert dict(level.steps).get("F6a") and set(shown_as(level, words)) == {0}  # the last rung was taken
    assert syn.one_number(text) == [(48, 8, words[0]["ts"][:10], words[-1]["ts"][:10])] and text.count(" conversations by count: ") == 1
    assert tokens(snapshot, counted) - 1 < tokens(snapshot, level) <= full + 10  # above the margin, in the window
    half = mv.FloorLevel((("F6g", keys), ("F7", tuple("count:" + word["id"] for word in words[:24])), ("F6a", keys)))
    shown = mv.render_room(snapshot, half)
    assert syn.one_number(shown) == [(24, 4, words[0]["ts"][:10], words[23]["ts"][:10])]
    assert [word["line"] in shown for word in words] == [word["address"] in shown for word in words] == [False] * 24 + [True] * 24


def test_a_telling_of_one_sentence_stands_beside_the_talk_or_in_my_story_and_never_in_both():
    """It has no shorter form but its address, so once it stands whole beside the talk its address must stay: with a huge old
    reply waiting that fits nowhere, what was left of the room brought it back whole inside my story as well."""
    said = "We settled the release " + "and what follows it " * 60 + "on Monday."
    story = [dict(page, text=said if n == 5 else page["text"]) for n, page in enumerate(syn.placed_pages(6, 900))]
    lane, beside = [syn.spoken(0, "ouroboros", 14_000), *(syn.spoken(n, "ouroboros", 300) for n in range(1, 4))], 0
    snapshot = syn.snapshot(room_facts=syn.room(lane1=lane), story=story)
    for bound in range(tokens(snapshot, mf.fit_memory_view(snapshot, frame(0))), tokens(snapshot), 40):
        level = mf.fit_memory_view(snapshot, frame(bound))
        drawn = mv.render_story(snapshot, level) + mv.render_room(snapshot, level)
        assert drawn.count(said) <= 1 and tokens(snapshot, level) <= bound, bound
        beside += story[5]["id"] in beside_talk(snapshot, level)
    assert beside
