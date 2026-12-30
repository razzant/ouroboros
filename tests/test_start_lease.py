"""A cold sleep that ends in time sends its answered start again (``ouroboros/start_lease.py``).

The work runs through the production loop on the work-life harness (``tests/_work_life.py``) and arms its own cold
sleep; the real park saves it, the supervisor's own grant returns it (its wake condition, or a Resume by hand) and a new
process restores it from that source with a fresh capture. The stub provider keeps every request it received."""

from __future__ import annotations

from ouroboros.memory_view_job import canonical_view
import copy
import dataclasses
import datetime
import json
import re
import time
from types import SimpleNamespace

import pytest

from ouroboros import start_lease
from tests import _native_model_testing as native, _work_life as wl
from tests._budget_pause_exact_helpers import _fast_hold, _install_queue, _quiet_external

setup, live_wait, main_call = native.setup, native.live_wait, native.main_call  # the fixtures a work's life runs on
OPUS = wl.Place("opus", wl.OPUS, window=400_000, density=1.4, marked=True)
NEW_CAPTURE = "\nCaptured again by the new process."


class Sleeper:
    """One work on one place. ``sleeps`` reads parts and parks it, ``wakes`` returns it in a new process and reads one
    more: each may be repeated, as one work sleeps again and again. ``light``: another place it may switch to."""

    def __init__(self, main_call, monkeypatch, tmp_path, *, place=OPUS, parts=3, light=None):
        from ouroboros import budget_pause, model_sleep

        self.monkeypatch, self.place = monkeypatch, place
        places = {spot.name: spot for spot in (place, light) if spot}
        self.world = wl.World(main_call, monkeypatch, tmp_path, places, primary=place.name, fallbacks=(), memory=0.35,
                              light=light.name if light else "")
        self.root = self.world.ctx.drive_root
        self.parts = wl.growth_files(self.root, [8_000] * parts)
        self.provider = self.world.provider = wl.Provider(dict(places), [], {name: 8_000 for name in self.parts})
        wl.wire_claudexor(self.world.gateway, self.provider)
        wl.wire_remote(self.world.ctx.llm, self.provider, monkeypatch)
        self.sent, answer = [], self.provider.answer  # every request as the provider got it
        self.returns = []  # the place of each return's first request in it

        def kept(place, tools, rows, reply, **kwargs):
            self.sent.append(copy.deepcopy((tools, rows)))
            return answer(place, tools, rows, reply, **kwargs)

        monkeypatch.setattr(self.provider, "answer", kept)
        self.queue, state, self.workers = _install_queue(self.root, monkeypatch)
        monkeypatch.setattr(state, "budget_remaining", lambda _st, **_k: 50.0)
        _fast_hold(monkeypatch, budget_pause)
        _quiet_external(monkeypatch, budget_pause)
        monkeypatch.setattr(model_sleep, "cold_blockers", lambda _ctx, **_kw: [])

    def _parked(self, run):
        """``run`` up to the work's own park, installed as the supervisor installs it; the durable pause row."""
        from ouroboros import budget_pause
        from supervisor.events_budget import install_exact_budget_pause

        with pytest.raises(budget_pause.BudgetPauseRequested) as raised:
            run()
        budget_pause.end_dispatch_fence("task-one")
        row = raised.value.pause
        assert row["rail"] == budget_pause.RAIL_MODEL_SLEEP
        task = {"id": "task-one", "type": "task", "chat_id": 0, "root_task_id": "task-one"}
        self.workers.PENDING.clear()
        self.workers.RUNNING["task-one"] = {"task": task, "worker_id": 0, "attempt": 1}
        install_exact_budget_pause(SimpleNamespace(
            DRIVE_ROOT=self.root, RUNNING=self.workers.RUNNING, PENDING=self.workers.PENDING, WORKERS=self.workers.WORKERS,
            sort_pending=lambda: None, persist_queue_snapshot=lambda reason="": True, bridge=None),
            "task-one", budget_pause.exact_pause_marker(row)["checkpoint"])
        return row

    def sleeps(self, reads=2, shape=lambda work, plan: plan):
        self.provider.script = [*(("read", self.parts.pop(0)) for _ in range(reads)), ("sleep",)]
        plan = shape(self, self.world.plan())
        self.world.ctx.messages[:] = plan.messages_for(plan.initial_mode)
        self.world.tools._ctx.owner_wait_callback = lambda *_a, **_k: "unknown"
        return self._parked(lambda: self.world.run(plan))

    def wakes(self, *then, by_hand=False, again=False, meanwhile=lambda: None, **plan):
        """Grant it (``meanwhile``: and then, before it runs), restore it in a new process with a fresh capture, read one
        more part, act (``then``), then end (or sleep again)."""
        from ouroboros import deadline_utils
        from supervisor.sleep_wake import wake_ready_sleepers

        if by_hand:
            assert self.queue.resume_budget_paused_task("task-one")["ok"]
        else:
            with self.monkeypatch.context() as later:  # its chosen time has come; the answered request is minutes old
                later.setattr(deadline_utils, "utc_now", lambda: datetime.datetime.now(datetime.timezone.utc)
                              + datetime.timedelta(seconds=1_900))
                [outcome] = wake_ready_sleepers(self.queue)
            assert outcome["ok"], outcome
            self.woke = outcome["ready"]["reason"]
        meanwhile()
        self.returns.append(len(self.sent))
        self.provider.script = [("read", self.parts.pop(0)), *then, ("sleep",) if again else ("final", "Done.")]
        self.world.tools = self.world.new_tools()
        slot = self.world.tools._ctx
        slot.task_id, slot.budget_pause_resume = "task-one", self.workers.PENDING[0]["_budget_pause_resume"]
        slot.owner_wait_callback = lambda *_a, **_k: "unknown"
        new = self.world.plan(**{"runtime_extra": NEW_CAPTURE, **plan})
        if again:
            return self._parked(lambda: self.world.run(new))
        assert self.world.run(new)[0] == "Done."
        self._told_beside_their_start()
        return slot

    def _told_beside_their_start(self):
        """In every request: what a kept return told stands beside the start it was counted from, and beside no other."""
        counted = set()
        for at, (_tools, rows) in enumerate(self.sent):
            start = set(re.findall(r'context_captured_at\\":\\"([^\\]+)', _text(rows[0])))
            told = set(re.findall(r"there was captured at (\S+)\. It was captured again", _text(rows[1:])))
            counted |= told if at in self.returns else set()
            assert told == counted & start, (at, start, told)

    def request(self, index):
        """One request's tool list, system row, history data row and everything after them."""
        tools, rows = self.sent[index]
        return tools, rows[0], rows[1], rows[2:]

    def rows(self):
        return [row for row in wl.ledger(self.root) if row["state"] != "released"]

    def returned(self, which=-1):
        """The ledger row of a return's first request, and whether it repeats the start answered before its sleep."""
        at = self.returns[which]
        before, after = self.request(at - 1), self.request(at)
        return self.rows()[at], wl._unmarked(before[:2]) == wl._unmarked(after[:2])


def _text(rows):
    return json.dumps(rows, ensure_ascii=False)


def test_a_return_in_time_sends_the_answered_start_again(main_call, monkeypatch, tmp_path):
    """The whole answered request goes out again and only grows: the provider reads it, and what the work must learn
    of its sleep stands at the end. The new process's own capture is not shown."""
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    work.wakes()
    [back] = work.returns
    (tools, system, history, rows), (tools_after, system_after, history_after, rows_after) = (
        work.request(back - 1), work.request(back))
    assert json.dumps(tools_after) == json.dumps(tools)  # the same bytes, key order included
    assert (system_after, history_after) == (system, history)
    assert wl._unmarked(rows_after)[:len(rows)] == wl._unmarked(rows)
    assert NEW_CAPTURE.strip() not in _text(work.sent[back])
    assert "You slept" in _text(rows_after[len(rows):])
    facts = work.rows()
    assert [row["class"] for row in facts] == ["first_request", *["append"] * (len(facts) - 1)]
    assert [row["start_lease"] for row in facts] == [*[None] * back, "kept", None] and not facts[back]["origins"]
    assert len({_text(row["sent"]["system"]) for row in facts}) == 1  # the sent beginning, as the ledger keeps it
    before, after = work.provider.log[back - 1:back + 1]
    assert after["read"] > before["tokens"] * 0.99


def test_a_kept_start_takes_back_where_its_cached_rows_end_and_its_form(main_call, monkeypatch, tmp_path):
    """The new loop's slot begins with what the last answered request left there; a new start begins with nothing."""
    seen = []

    def cached(work):
        answer = work.provider.answer

        def noted(*args, **kwargs):
            slot = work.world.tools._ctx.model_turn_state
            seen.append((slot.boundary, slot.layouts))
            slot.boundary, slot.layouts = (len(seen), "digest"), {"": "split", "vps": "unsplit"}
            return answer(*args, **kwargs)

        monkeypatch.setattr(work.provider, "answer", noted)
        return work

    work = cached(Sleeper(main_call, monkeypatch, tmp_path))
    work.sleeps()
    work.wakes()
    assert work.returned()[0]["start_lease"] == "kept" and seen[0] == (None, {})
    assert seen[1:] == [((at, "digest"), {"": "split", "vps": "unsplit"}) for at in range(1, len(seen))]


def test_a_work_that_sleeps_again_keeps_the_same_start(main_call, monkeypatch, tmp_path):
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    work.sleeps()
    work.wakes(again=True)
    work.wakes()
    (first, same), (second, same_again) = work.returned(0), work.returned(1)
    assert (first["start_lease"], second["start_lease"], same, same_again) == ("kept", "kept", True, True)
    assert {row["class"] for row in work.rows()[1:]} == {"append"}
    last = [_text(row) for row in work.sent[-1][1][1:]]
    assert sum("You slept" in row for row in last) == 2
    assert sum("[CAPABILITY_OMISSION_MANIFEST" in row for row in last) == 1  # what did not change is not said again
    assert not any("[INDEPENDENT_ROOTS]" in row for row in last)  # the start and its return's row say all of the roster


@pytest.mark.parametrize("by_hand", [False, True], ids=["its time came", "resumed by hand"])
def test_a_pool_workers_return_captures_through_its_job_and_sends_its_next_request_once(main_call, monkeypatch, tmp_path,
                                                                                      by_hand):
    """A cold return and a resumed sleeper build their start before the loop takes the grant: in a pool worker that
    build's capture is a memory-view job, and the return's next request goes out once. (The harness captures under its
    own task and root and then stands a synthetic view in the plan: this proves the door, not the same tree's fence;
    the owner's Pause over the task's own tree is ``tests/test_memory_view_job.py``'s.)"""
    import time

    from ouroboros import memory_view_job as job

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    monkeypatch.setattr(job, "JOBS_SINCE", time.time())
    monkeypatch.setattr(job, "LAST_JOB", {})
    monkeypatch.setattr(job, "_captured", lambda *_a, **_k: pytest.fail("the return's capture ran in the worker"))
    work.wakes(by_hand=by_hand)
    [back] = work.returns
    assert job.LAST_JOB["peak_bytes"] > 0
    assert len(work.sent) - back == 2  # the return's next request, once, then the one after its read
    assert [row["class"] for row in work.rows()].count("first_request") == 1


@pytest.mark.parametrize("by_hand", [False, True], ids=["its time came", "resumed by hand"])
def test_a_sleepers_own_row_reads_through_its_job_once_granted_and_its_grant_opens_no_owner_pause(main_call, monkeypatch,
                                                                                               tmp_path, by_hand):
    """On the row the queue itself holds, at the moment a worker builds the return's start (the grant issued, the loop
    not yet at it): the view comes from a job, told to read with that row's grant. Asleep without a grant the job is
    told nothing; and the grant of a sleep opens no Pause of the owner's."""
    from ouroboros import budget_pause, owner_pause
    from tests._memory_view_context import start_view_facts

    class Done(Exception):
        pass

    work, seen = Sleeper(main_call, monkeypatch, tmp_path), {}
    work.sleeps()
    asleep = {"id": "task-one", "type": "task", "chat_id": 0, "root_task_id": "task-one"}
    assert "captured_here" in start_view_facts(monkeypatch, work.root, asleep), "asleep, no grant: no job reads"

    def meanwhile():
        row = dict(work.workers.PENDING[0])
        seen["granted"] = start_view_facts(monkeypatch, work.root, row)
        owner_pause.install_fence(work.root, "task-one", request_id="pause")
        seen["paused"] = start_view_facts(monkeypatch, work.root, row)
        raise Done

    try:
        with pytest.raises(Done):
            work.wakes(by_hand=by_hand, meanwhile=meanwhile)
    finally:
        budget_pause.end_dispatch_fence("task-one")
    assert seen["granted"].get("peak_bytes", 0) > 0, seen
    assert "was not told to read (OwnerPauseRefused" in seen["paused"].get("captured_here", ""), seen


def _narrowed(work, plan):
    """``plan`` as a refused size before the sleep left it: its memory and host sections at shorter forms."""
    from ouroboros.tool_policy import initial_tool_schemas

    mode = plan.initial_mode
    return plan.reproject_for_route(
        window_tokens=plan.window_tokens, known_window=True, admitted=True, ratio=1.0, start_mode=mode,
        output_reserve=plan.output_reserve_tokens, current_messages=plan.messages_for(mode), refused_tokens=60_000,
        tool_schemas=initial_tool_schemas(work.world.tools, context_mode=mode))


def _seen(slot):
    """What the last send's observation and the task's trace say of the view it carried."""
    seen = slot._last_context_observation
    return json.loads(json.dumps([seen["memory_core_sha256"], seen["memory_mode"], seen["memory_facts"]]))


def test_a_kept_start_speaks_for_the_capture_it_was_drawn_from(main_call, monkeypatch, tmp_path):
    """Its identity, its receipt and its facts row's measures are those it was sent with. The new process's own capture
    is whole, larger and not in view: to publish its facts would claim sections and memory the mind does not have."""
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    work.sleeps(shape=_narrowed)
    was = _seen(work.world.tools._ctx)
    assert was[2]["floor"]["steps"] and was[2]["host_sections_addressed"]
    work.wakes(pages_extra=3, again=True)
    slot = work.wakes(pages_extra=5)  # and what a second sleep saves of it is the same
    assert [work.returned(which)[0]["start_lease"] for which in (0, 1)] == ["kept", "kept"]
    assert _seen(slot) == was
    published = json.loads(json.dumps(slot.memory_view_facts))
    assert {key: published[key] for key in ("floor", "host_sections_addressed", "max_room")} == {
        key: was[2][key] for key in ("floor", "host_sections_addressed", "max_room")}
    measures = [row for row in work.sent[-1][1] if "in this captured build" in _text(row)]
    assert len(measures) == 1 and measures == [row for row in work.sent[0][1] if "in this captured build" in _text(row)]


def test_a_kept_start_credits_no_record_the_mind_was_not_shown(main_call, monkeypatch, tmp_path):
    """The pages written during the sleep stand in the new capture alone, so this work has not read them."""
    from ouroboros.memory_reading import record_of

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    drawn, was = set(record_of(work.world.tools._ctx)["nodes"]), record_of(work.world.tools._ctx)["story_view"]
    slot = work.wakes(pages_extra=3)
    assert work.returned()[0]["start_lease"] == "kept"
    assert "page-010" in drawn and set(record_of(slot)["nodes"]) == drawn
    # The capture behind the kept start is the one a read made from here on is later than: the record names it and
    # holds nothing of it as settled, so its first real form is read as a view, and such a read is not undone by it.
    kept = record_of(slot)
    assert kept["story_view"] == slot.context_fit_plan.core_sha256 != was and kept["story_shown"] == []


def test_a_place_arrival_a_kept_start_answered_is_read(main_call, monkeypatch, tmp_path):
    """An arrival of a place that reached the transcript and an answered send covered is in that request's own rows,
    whichever start it went with: its event is credited as read, while the new capture's records stay unread."""
    from ouroboros.memory_reading import record_of

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    drawn, new_tools = set(record_of(work.world.tools._ctx)["nodes"]), work.world.new_tools

    def arrived():
        tools = new_tools()
        tools._ctx._presence_delivered, tools._ctx._presence_covered = [{"source_event_id": "place-event-1"}], 1
        return tools

    monkeypatch.setattr(work.world, "new_tools", arrived)
    slot = work.wakes(pages_extra=3)
    assert work.returned()[0]["start_lease"] == "kept"
    assert record_of(slot)["events"] == ["place-event-1"] and set(record_of(slot)["nodes"]) == drawn


def test_a_form_chosen_after_a_kept_return_is_drawn_from_the_new_capture(main_call, monkeypatch, tmp_path):
    """The choice works as in a running work, though the start in view came from a capture this process never held."""
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    work.sleeps(shape=_narrowed)
    was = _seen(work.world.tools._ctx)
    slot = work.wakes(("call", "compact_context", {"inspect": True}),
                      ("call", "compact_context", {"view_address": ["F5:page-003"]}), ("read", work.parts[-1]), pages_extra=3)
    [back] = work.returns
    assert work.returned()[0]["start_lease"] == "kept"
    [listed] = [json.loads(wl._unmarked(row)["content"]) for row in work.sent[back + 2][1][-4:] if row.get("role") == "tool"]
    assert listed["memory_view_status"].startswith("captured_at_return") and listed["inventory"]["by_kind"]["memory"]["units"]
    table = listed["ordinary_memory"]  # the memory in view is of a capture this process never held: no weights of another
    assert (table["status"], table["reason"]) == ("unavailable", "different_core") and "rooms" not in table
    before, after = _text(work.request(back + 2)[1]), _text(work.request(back + 3)[1])
    assert NEW_CAPTURE.strip() not in before and NEW_CAPTURE.strip() in after
    core, mode, facts = _seen(slot)
    assert core != was[0] and facts["floor"]["steps"] == {"F5": 1} and "host_sections_addressed" not in facts


def test_a_refused_size_after_a_kept_return_narrows_the_new_capture_below_it(main_call, monkeypatch, tmp_path):
    """The saving is owed by the request that was refused, and the view it is taken from is another, larger one."""
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    work.sleeps(shape=_narrowed)
    was, answered = _seen(work.world.tools._ctx), work.provider.log[-1]["tokens"]
    tight = dataclasses.replace(work.place, bound=answered + 2_500)
    work.provider.places[tight.name] = tight
    slot = work.wakes(("read", work.parts[-1]), pages_extra=3)
    assert work.returned()[0]["start_lease"] == "kept"
    kinds = [row["kind"] for row in work.provider.log[work.returns[0]:]]
    assert kinds.count("refused") == 1, kinds
    core, mode, facts = _seen(slot)
    assert core != was[0] and facts["floor"]["steps"] and NEW_CAPTURE.strip() in _text(work.sent[-1][1][0])


def test_a_start_refreshed_where_it_stands_keeps_what_its_return_told(main_call, monkeypatch, tmp_path):
    """A refused size first renders the works of now inside the kept start. It is still the start from before the sleep,
    so the row after it stays, counted from it as it reads now, and says no more than it did."""
    from ouroboros import context, context_sections, peer_roster
    from ouroboros.live_works import live_works_present
    from tests.test_peer_roster_changes import _roster

    roster, read = _roster(70), peer_roster.independent_roots
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: {**read(root), **copy.deepcopy(roster)})
    monkeypatch.setattr(context_sections, "_live_works_if_readable",  # as a live Supervisor's queue snapshot answers
                        lambda root, exclude="": live_works_present(root, exclude=exclude))
    health = ["- INFO: the disk is wide"]
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_k: "## Health Invariants\n\n" + health[-1])
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=6)
    work.sleeps()
    health.append("- WARNING: the disk is nearly full")
    roster["roots"][5]["status"] = "pending"  # a change of one work, told by the return's row

    def refused_next():
        del roster["roots"][2:]
        work.provider.places[work.place.name] = dataclasses.replace(
            work.place, kind="total_unnumbered", bound=work.provider.log[-1]["tokens"] + wl.REPLY_ALLOWANCE + 1_500)

    answered = sum(row["kind"] == "answered" for row in work.provider.log)
    work.provider.before[answered + 1] = refused_next  # once: the retry that the refresh earned is answered
    work.provider.before[answered + 2] = lambda: work.provider.places.update({work.place.name: work.place})
    slot = work.wakes(("read", work.parts[-2]), ("fold",), ("read", work.parts[-1]))
    assert work.returned()[0]["start_lease"] == "kept"
    [back] = work.returns
    assert [row["kind"] for row in work.provider.log[back:]].count("refused") == 1
    starts = ["\n\n".join(block["text"] for block in work.request(at)[1]["content"]) for at in (back, back + 2)]
    assert len(starts[1]) < len(starts[0]) and all(health[0] in start for start in starts)
    assert all(health[1] in _text(work.request(at)[3]) for at in range(back, len(work.sent)))
    (told, changes), (again, left) = (_news(work.request(at)[3]) for at in (back, back + 2))
    assert len(changes["Runtime context"]["live_works_present"]["works"]) == 1 and len(again) < len(told)
    assert "live_works_present" not in left["Runtime context"]
    view = slot.context_fit_plan.projection(slot.active_context_mode)
    shown = [_facts("Runtime context", "\n\n".join(block["text"] for block in json.loads(text))) for text in (
        view.system_content_json, view.own.system_content_json)]  # a later pass is counted from the view behind it
    assert [len(facts["live_works_present"]["works"]) for facts in shown] == [2, 2]


def test_another_models_view_leaves_the_row_and_the_way_back_brings_it(main_call, monkeypatch, tmp_path):
    """A model with a smaller window reads a view drawn from this process's own capture, which needs no row beside it.
    The return to the work's own model resumes the start it kept, with the row that completes it where it stood."""
    small = wl.Place("small", wl.OPUS_NAMED, window=190_000, density=1.4, marked=True)
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=6, light=small)
    work.sleeps()
    work.wakes(("switch", small.model), ("read", work.parts[-2]), ("return",), ("read", work.parts[-1]), pages_extra=3)
    assert work.returned()[0]["start_lease"] == "kept"
    [back] = work.returns
    places = [row["place"] for row in work.provider.log]
    assert "small" in places[back:] and places[-1] == work.place.name
    away = places.index("small")
    assert wl._unmarked(work.request(-1)[1]) == wl._unmarked(work.request(back)[1]) != wl._unmarked(work.request(away)[1])
    for at in (back, -1):  # after the row it followed
        [woke], [told] = ([i for i, row in enumerate(work.request(at)[3]) if text in _text(row)]
                          for text in ("You slept", "It was captured again at the return"))
        assert told == woke + 1


def test_a_view_drawn_after_a_kept_return_owes_what_the_sent_request_owes(main_call, monkeypatch, tmp_path):
    """The new capture stands whole and is far larger than the start in view: a saving counted from it alone would
    answer a refusal with a larger request. A trial that is rejected leaves the sent start in the plan."""
    from ouroboros.context_budget import START_BOUND_KEY
    from ouroboros.memory_view import json_chars
    from ouroboros.tool_policy import initial_tool_schemas

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps(shape=_narrowed)
    slot = work.wakes(pages_extra=3)
    plan, mode = slot.context_fit_plan, slot.active_context_mode
    fit = dict(window_tokens=plan.window_tokens, known_window=True, admitted=True, ratio=1.0, start_mode=mode,
               output_reserve=plan.output_reserve_tokens, current_messages=slot.messages, refused_tokens=2_000,
               tool_schemas=initial_tool_schemas(work.world.tools, context_mode=mode))

    def size(view):  # of the start and the row that completes it, as a request carries them
        told = [row["content"] for row in view.rows_of(slot.messages) if START_BOUND_KEY in row]
        return len(view.system_content_json) + sum(map(json_chars, (view.room_data, *told)))

    sent, drawn = plan.projection(mode), plan.reproject_for_route(**fit).projection(mode)
    assert size(sent) - size(drawn) > 1_990 * 4 and NEW_CAPTURE.strip() in drawn.system_content_json  # but for rounding
    assert size(sent.own) > size(sent) + 100_000 and not hasattr(drawn, "own")
    rejected = plan.reproject_for_route(**fit, select_mode="low", books_must_save=True)
    assert rejected.projection(mode).system_content_json == sent.system_content_json and rejected.core is plan.core


def _another_account(work, monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "another-test-key")


def _smaller_window(work, monkeypatch):
    smaller = dataclasses.replace(work.place, window=work.provider.log[-1]["tokens"] + 5_000)
    work.world.places[smaller.name] = work.world.primary = work.provider.places[smaller.name] = smaller


def _catalogue(change):
    """The permitted catalogue as the return reads it, after ``change`` of a copy of it."""
    def changed(work, monkeypatch):
        from ouroboros import continuation_tools
        from ouroboros.tool_policy import initial_tool_schemas

        monkeypatch.setattr(continuation_tools, "initial_tool_schemas",
                            lambda tools, **kwargs: change(json.loads(json.dumps(initial_tool_schemas(tools, **kwargs)))))
    return changed


def _withdrawn(schemas):
    return [schema for schema in schemas if schema["function"]["name"] != "web_search"]


def _redefined(schemas):
    next(s for s in schemas if s["function"]["name"] == "read_file")["function"]["description"] += " It names its source."
    return schemas


def _other_member_order(schemas):
    parameters = next(s for s in schemas if s["function"]["name"] == "read_file")["function"]["parameters"]
    parameters["properties"] = dict(reversed(parameters["properties"].items()))
    return schemas


@pytest.mark.parametrize("reason,change,wake", [
    ("resumed_by_hand", None, {"by_hand": True}),
    ("another_run", lambda work, patch: patch.setattr("ouroboros.process_custody.current_custody_session_id",
                                                      lambda: "the next run of the application"), {}),
    ("too_late", lambda work, patch: patch.setattr(start_lease, "time", SimpleNamespace(time=lambda: time.time() + 3_300)), {}),
    ("changed: governance", None, {"system_extra": "\nOne new rule line."}),
    ("changed: safety", lambda work, patch: patch.setenv("OUROBOROS_SAFETY_MODE", "full"), {}),
    ("changed: runtime", lambda work, patch: patch.setattr("ouroboros.config.get_max_active_subagents_per_root", lambda: 1), {}),
    ("changed: runtime", lambda work, patch: patch.setattr("ouroboros.config.get_max_workers", lambda: 1), {}),
    ("changed: owner_rules", lambda work, patch: patch.setenv("OUROBOROS_SAFETY_OWNER_RULES", "Ask me before any push."), {}),
    ("tools", _catalogue(_redefined), {}),
    ("tools", _catalogue(_other_member_order), {}),  # the same contracts in other bytes, as a server may list them
    ("tools", _catalogue(_withdrawn), {}),
    ("another_account", _another_account, {}),
    ("window", _smaller_window, {}),
    ("unreadable", lambda work, patch: patch.setattr(start_lease, "stated_authority", lambda core: 1 / 0), {}),
])
def test_everything_the_owner_named_captures_the_start_again(main_call, monkeypatch, tmp_path, reason, change, wake):
    """A Resume by hand, a restart, an overflow, changed rules, rights or tools, an expired entry, and doubt."""
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    if change is not None:
        change(work, monkeypatch)
    work.wakes(**wake)
    row, same = work.returned()
    assert row["start_lease"].startswith(reason), row["start_lease"]
    assert not same and "continuation_restored" in row["origins"]
    assert work.rows()[work.returns[0] + 1]["start_lease"] is None  # said once


def _said(work, text="Stop publishing."):
    from ouroboros.owner_mailbox import write_owner_message

    assert write_owner_message(work.root, text, "task-one", msg_id="said-1")


def _carried(work, **fact):
    """A row of my human's that the host carries to this work from its room (``carry_room_context``)."""
    from ouroboros.owner_relay import owner_quote, owner_row_address, write_relay

    row = {"ts": "2026-12-03T10:00:00+00:00", "direction": "in", "chat_id": 54, "client_message_id": "said-2",
           "text": "Stop publishing.", "source": "web"}
    address = owner_row_address(row)
    write_relay(work.root, "task-one", relay_id=f"carry-context:{address}", note="", chat_id=54, teller_task_id="task-one",
                quotes=[owner_quote(work.root, row, address=address)], host_carried={"went_to": "another-work", **fact})


def _peer_wrote(work, provenance="independent_task"):
    from ouroboros.owner_mailbox import write_task_message

    assert write_task_message(work.root, "The build is green.", "task-one", source_task_id="peer-1", provenance=provenance)


@pytest.mark.parametrize("before,meanwhile,woke,lease", [
    (_said, None, "owner_text", "owner_input"),
    (None, _said, "timeout", "owner_input"),
    (_carried, None, "control:relay_entry", "owner_input"),
    (None, _carried, "timeout", "owner_input"),
    (None, lambda work: _peer_wrote(work, "ancestor_task"), "timeout", "owner_input"),
    (None, lambda work: _carried(work, context_only=True), "timeout", "kept"),
    (_peer_wrote, None, "mail:peer-1", "kept"),
    (lambda work: _peer_wrote(work, "descendant_task"), None, "mail:peer-1", "kept"),
], ids=["my human's message woke it", "my human wrote as its time came", "a carried row woke it", "a row was carried as its time came",
        "the work it answers to wrote", "a copy of a row another work answers", "a peer's letter woke it", "a helper's letter woke it"])
def test_a_word_that_binds_the_work_is_met_by_a_new_start(main_call, monkeypatch, tmp_path, before, meanwhile, woke, lease):
    """An instruction of my human's, or of the work this one answers to, that it has not read: whether it ended the sleep
    or came while the return was on its way. A letter that only informs comes at the end, as in a running work."""
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    if before:
        before(work)
    work.wakes(meanwhile=(lambda: meanwhile(work)) if meanwhile else lambda: None)
    row, same = work.returned()
    assert (work.woke, row["start_lease"], same) == (woke, lease, lease == "kept")


def test_words_the_work_has_not_heard_are_met_by_a_new_start(main_call, monkeypatch, tmp_path):
    """The return's own view holds my human's words for this work. Those in the start, or held since by their row,
    however the view places them now, leave the start as it is. A new one does not, nor one whose delivery names it
    only by a room and client id another row can share, nor a store or a Project's journal that cannot say. What my
    human told another turn of Main is not this work's, and a marked row is told with its mark."""
    from tests._memory_view_synthetic import said

    def row(i, client=None):
        told = said(i, "human", f"Words {i}.", "54", owner_side=True)
        return {**told, "ref": f"chat 54 / client-{i if client is None else client}"}

    def digest(told):  # the row's own digest, as its address abbreviates it
        return told["address"].rsplit("#", 1)[-1] + "0" * 52

    def sealed(told):
        return {"address": told["address"], "ref": told["ref"], "line": told["line"], "short": told["head"]}

    def seen(plan, room=None, status=None, **own):
        view = plan.core.memory_view
        view = dataclasses.replace(view, room={**view.room, **(room or {})}, owner_words_sources=own,
                                   store_status=status or view.store_status)
        return dataclasses.replace(plan, core=dataclasses.replace(plan.core, memory_view=canonical_view(view)))

    opened, old, heard, new, told, legacy = map(row, range(6))
    unnamed, aliased, again = {**row(6), "ref": "chat 54 / "}, row(7, client=4), row(8, client=5)
    opening = {"ref": opened["ref"], "text": "Words 0.", "origin_ref": {"chat_id": 54, "client_message_id": "client-0",
                                                                       "ts": opened["ts"], "row_sha256": digest(opened)}}
    here = {"room_id": "54", "lane1": [opened], "project_words": [sealed(old)], "origins": [], "origin_gaps": []}
    born = {"ref": "chat 1 / client-9", "carrier": "governing", "source": "owner_mailbox", "row_sha256": "cd" * 32}
    asked, broken_by = {}, start_lease.broken_by

    def ask(ctx, state, shown, plan, **facts):
        def why(name, room, status=None, **own):
            asked[name] = broken_by(ctx, state, shown, seen(plan, room, status, **own), **facts)

        own = {"rows": [born]}
        why("as it was", here, **own)
        why("what was said here is sealed now", {**here, "lane1": [], "project_words": [sealed(old), sealed(opened)]}, **own)
        why("the opening words left the open rows", {**here, "lane1": [], "origins": [opening]}, **own)
        why("an opening without its row's digest", {**here, "lane1": [], "origins": [{"ref": opened["ref"], "text": "Words 0."}]}, **own)
        why("heard while it ran", {**here, "lane1": [opened, heard, told]}, **own)
        why("not heard yet", {**here, "lane1": [opened, new]}, **own)
        why("not heard yet, and sealed", {**here, "project_words": [sealed(old), sealed(new)]}, **own)
        why("not heard yet, without a client id", {**here, "lane1": [opened, unnamed]}, **own)
        why("another row under a client id that was heard", {**here, "lane1": [opened, told, aliased]}, **own)
        why("another row under an older delivery's client id", {**here, "lane1": [opened, again]}, **own)
        why("told only by its client id", {**here, "lane1": [opened, legacy]}, **own)
        why("an answer of mine", {**here, "lane1": [opened, {**new, "owner_side": False}]}, **own)
        why("said in Main", {**here, "room_id": "1", "lane1": [opened, new], "project_words": None}, **own)
        why("a helper's new row", here, **{**own, "rows": [born, {"address": new["address"], "ref": new["ref"], "carrier": "room"}]})
        why("a marked row", here, **{**own, "rows": [born, {"address": new["address"], "ref": new["ref"], "carrier": "marked"}]})
        why("a store that cannot be read now", here, **{**own, "gaps": ["[Host fact: another store.]"]})
        why("the room cannot be read whole", {**here, "project_words": [sealed(old), {"line": "[Host fact: the room.]"}]}, **own)
        bare = {"room_id": "54", "lane1": [], "project_words": None, "origins": [], "origin_gaps": []}  # what it read
        why("the Project's journal cannot be read", bare, {"state": "journal_unreadable", "reason": "OSError"}, **own)
        why("the Project's journal is not open yet", bare, {"state": "import_pending"}, **own)
        why("Main's journal is not open yet", {**bare, "room_id": "1"}, {"state": "import_pending"}, **own)
        return broken_by(ctx, state, shown, plan, **facts)

    monkeypatch.setattr(start_lease, "broken_by", ask)
    work = Sleeper(main_call, monkeypatch, tmp_path)
    slot = work.world.tools._ctx  # one it holds by its address, one its conversation told it under the row's digest
    slot._held_owner_messages = {heard["address"]: {"chat_id": 54, "text": "Words 2.", "ts": heard["ts"]}}
    slot._owner_directives = [{"source": "place_confirmed", "content": "Words 4.", "msg_id": told["ref"],
                               "row_sha256": digest(told), "carried": True},
                              # an older delivery that names no row: its room and client id alone (``row_ref``)
                              {"source": "owner_mailbox", "content": "Words 5.", "chat_id": "54", "client_message_id": "client-5",
                               "msg_id": legacy["ref"], "ts": legacy["ts"]}]
    work.sleeps(shape=lambda _work, plan: seen(plan, here, rows=[born]))
    work.wakes()
    kept = {"as it was", "what was said here is sealed now", "the opening words left the open rows", "heard while it ran",
            "an answer of mine", "said in Main", "a marked row", "Main's journal is not open yet"}
    assert asked == {name: "" if name in kept else "changed: owner_words" for name in asked} and kept < set(asked)


def test_a_list_saved_before_the_door_moves_to_it_once_and_is_then_kept(main_call, monkeypatch, tmp_path):
    """An earlier body sent its whole catalogue. The return that moves it to the standing list and ``call_tool`` starts
    anew however soon it comes; the next sleep keeps the list this body sent."""
    from ouroboros import loop

    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    full = [schema for schema in work.world.tools.schemas() if schema["function"]["name"] != "call_tool"]
    with monkeypatch.context() as earlier:
        earlier.setattr(loop, "initial_tool_schemas", lambda *_a, **_kw: list(full))
        work.sleeps()
    work.wakes(again=True)
    work.wakes()
    (moved, same), (kept, same_again) = work.returned(0), work.returned(1)
    assert (moved["start_lease"], moved["class"], same) == ("tools", "tools_changed", False)
    assert (kept["start_lease"], kept["class"], same_again) == ("kept", "append", True)
    before, after = (work.request(at)[0] for at in (work.returns[0] - 1, work.returns[0]))
    assert len(after) < len(before) and "call_tool" in {tool["function"]["name"] for tool in after}


def test_a_list_in_another_order_is_the_list_that_was_answered(main_call, monkeypatch, tmp_path):
    """A server may list the same tools in another order, and this route's sender puts them in order of their names:
    the start is kept, and no seam is named for a list that goes out as it did."""
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    _catalogue(lambda schemas: schemas[::-1])(work, monkeypatch)
    work.wakes()
    row, same = work.returned()
    assert (row["start_lease"], row["class"], same) == ("kept", "append", True) and not row["origins"]
    assert len({_text(row["sent"]["system"]) for row in work.rows()}) == 1  # the sender's own record of what went out


@pytest.mark.parametrize("cap,lease", [("2", "kept"), ("8", "tools")])
def test_a_search_tool_the_sender_adds_with_other_settings_is_another_list(main_call, monkeypatch, tmp_path, cap, lease):
    """OpenRouter runs a search tool of its own, which its sender adds to the list with the settings it is sent with
    (review r4): a result cap raised during the sleep makes another list though the catalogue is the same, and the
    start is captured again; the same settings keep it."""
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH", "openrouter")
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS", "2")
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS", cap)
    work.wakes()
    row, same = work.returned()
    assert (row["start_lease"], same) == (lease, lease == "kept")


def _wire(kind):
    """What a route's sender puts in its payload of a tool list, from the code that builds that payload."""
    from ouroboros import llm_claudexor
    from ouroboros.llm import LLMClient

    return {"gigachat": LLMClient._gigachat_functions, "anthropic": LLMClient._build_anthropic_tools,
            "claudexor": llm_claudexor._wire_ordered_tools, "chat": LLMClient._sanitize_chat_completion_tools}.get(kind)


def _lease(monkeypatch, route, local, loaded, restored, slept=lambda: None):
    """``(lease, kept)`` of a return whose route answered ``loaded`` before the sleep (``slept`` is what changed during
    it) and that restores ``restored``: everything but the tool list as it was (``start_lease.rebind_kept``)."""
    from ouroboros import continuation_tools, transcript_prefix
    from ouroboros.window_learning import RouteSchemas

    for name, stub in (("broken_by", lambda *_a, **_kw: ""), ("return_changes", lambda *_a: []),
                       ("_as_sent", lambda *_a: "the answered start"), ("_same_account", lambda *_a: True)):
        monkeypatch.setattr(start_lease, name, stub)
    slot = SimpleNamespace(task_contract={})
    sent = [{"role": "system", "content": "start"}, {"role": "user", "content": "task"}]
    transcript_prefix.attempt_prefix_fact(slot, sent, loaded, route, use_local=local)  # the candidate an answer took
    setattr(slot, transcript_prefix.ROUTE_SENDS_ATTR, {route: {
        "sender": getattr(slot, transcript_prefix.PENDING_ROUTE_ATTR)["sender"]}})
    slept()
    record = {"memory_facts": {}, "reports": {}, "roster": None, "skills": [None, []], "reach": None}
    kept = start_lease.rebind_kept(
        slot, {start_lease.LEASE_KEY: record}, sent, [], SimpleNamespace(core=None), mode="max", route=route,
        trial=lambda mode: continuation_tools.RestoredTools(RouteSchemas(restored, []), same=True),
        bind=lambda view, rows: ("the answered start", "max"), use_local=local)
    return getattr(slot, transcript_prefix.START_LEASE_ATTR), kept is not None


@pytest.mark.parametrize("route,lease", [("anthropic/claude-opus-5.5", "tools"), ("anthropic::claude-opus-5-5", "kept"),
                                         ("openai::gpt-6", "kept")])
def test_only_openrouters_sender_sends_its_search_tool(monkeypatch, route, lease):
    """OpenRouter's search tool goes out on OpenRouter alone (``supports_openrouter_extensions``): a result cap
    changed during the sleep makes another list there, and changes nothing a direct route sends (review r7)."""
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH", "openrouter")
    monkeypatch.setenv("OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS", "2")
    tools = [{"type": "function", "function": {"name": "read_file", "description": "read", "parameters": {}}}]
    assert _lease(monkeypatch, route, False, tools, tools, slept=lambda: monkeypatch.setenv(
        "OUROBOROS_MAIN_WEB_SEARCH_MAX_TOTAL_RESULTS", "8")) == (lease, lease == "kept")


@pytest.mark.parametrize("route,local,sender,lease", [
    ("gigachat::GigaChat-2-Max", False, "gigachat", "tools"), ("qwen (local)", True, None, "tools"),
    ("anthropic/claude-opus-5.5", False, "chat", "kept"), ("anthropic::claude-opus-5-5", False, "anthropic", "kept"),
    ("claudexor::codex=gpt-6-astra", False, "claudexor", "kept"),
    ("openrouter@not a name::model", False, None, "tools"),
    ("openai-compatible@work::m (local)", False, "chat", "kept")])
def test_a_reordered_list_keeps_the_start_only_where_its_sender_sorts_it(monkeypatch, route, local, sender, lease):
    """The work loaded B, then A; the return selects A, B. A sender that sorts the list sends the same bytes, and the
    start is kept. GigaChat and a person's own server (``llm_local``) send the order they are handed, so the start is
    captured again (review r5, Astra C4). A route whose sender cannot be told keeps no start. The lane is the one the
    send takes (review r7): a room may run a network model whose id ends in `` (local)``, and its sender sorts."""
    from ouroboros import config, llm_routing

    settings = {"OUROBOROS_CONNECTIONS": [{"kind": "openai-compatible", "name": "work", "api_key": "test-only",
                                           "base_url": "https://compatible.example/v1"}]}  # that room's connection
    monkeypatch.setattr(config, "runtime_settings", lambda: settings)
    monkeypatch.setattr(llm_routing, "runtime_setting", settings.get)
    loaded, restored = ([{"type": "function", "function": {"name": name, "description": name, "parameters": {}}}
                         for name in names] for names in (("write_file", "read_file"), ("read_file", "write_file")))
    if build := _wire(sender):  # the payload's own bytes decide what the lease may claim
        assert (json.dumps(build(loaded)) == json.dumps(build(restored))) == (lease == "kept")
    assert _lease(monkeypatch, route, local, loaded, restored) == (lease, lease == "kept")


def test_a_mark_changed_during_the_sleep_is_told_once_at_the_end(main_call, monkeypatch, tmp_path):
    """The new capture's block holds it, but that block is not shown: the kept start's own boundary decides."""
    from ouroboros.chronicle_store import ChronicleStore
    from tests.test_mark_anchors import ctx_for, mark

    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    peer, held, captured = ctx_for(work.root, "other001"), [], work.world.plan

    def plan(**options):  # the capture as production makes it: its marks and its journal's end, from the work's own store
        built = captured(**options)
        view = built.core.memory_view
        view = dataclasses.replace(view, marks=tuple({**entry, "scope": "global", "room": "Main", "by": "root", "quote": "",
                                                      "target": "a note", "anchor": "", "date": "2026-12-03"} for entry in held))
        return dataclasses.replace(built, core=dataclasses.replace(
            built.core, memory_view=canonical_view(view), memory_view_sequence=ChronicleStore(work.root).mark_changes(0)[1]))

    monkeypatch.setattr(work.world, "plan", plan)
    assert mark(peer, "EARLY_LESSON: read the diff.", {"tool": "edit_text"}, scope="global")["ok"]
    held += [{"id": record["id"], "text": record["text"]} for record in ChronicleStore(work.root).active_marks("1")]
    work.sleeps()
    made = mark(peer, "LATE_LESSON: run the tests after a write.", {"tool": "write_file"}, scope="global")
    held.append({"id": made["mark_id"], "text": "LATE_LESSON: run the tests after a write."})
    work.wakes(("read", work.parts[-1]))
    assert work.returned()[0]["start_lease"] == "kept"
    for at in range(work.returns[0], len(work.sent)):
        told = [row for row in work.request(at)[3] if "LATE_LESSON" in _text(row)]
        assert len(told) == 1 and f"mark {made['mark_id']}: marked by root, task other001" in _text(told)
        assert not any("EARLY_LESSON" in _text(row) for row in work.request(at)[3])


def test_a_work_that_began_during_the_sleep_is_told_as_a_change(main_call, monkeypatch, tmp_path):
    """The start that stays lists the works from before the sleep, so the return's row alone names what reads otherwise."""
    from ouroboros import peer_roster
    from tests.test_peer_roster_changes import _roster

    roster, read = _roster(), peer_roster.independent_roots
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: {**read(root), **copy.deepcopy(roster)})
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.provider.before[1] = lambda: roster["roots"][7].update(status="pending")  # a change it hears while it runs
    work.sleeps()
    roster["roots"].append({**roster["roots"][0], "task_id": "peer-new", "title": "Begun meanwhile"})
    work.wakes()
    [back] = work.returns
    [heard] = [text for row in work.request(back)[3] if "[INDEPENDENT_ROOTS]" in (text := _text(row))]
    works = _news(work.request(back)[3])[1]["Runtime context"]["live_works_present"]["works"]
    assert "peer-07" in heard and set(works) == {"peer-07", "peer-new"}


def _merged(was, change):
    """A merge patch, as the row says to read it."""
    if not isinstance(change, dict):
        return change
    whole = {**(was if isinstance(was, dict) else {})}
    whole.update({key: _merged(whole.get(key), value) for key, value in change.items()})
    return {key: value for key, value in whole.items() if value is not None}


def _facts(name, text):
    """A section's facts as its reader has them: works under their ids, from the object or from the lines after it."""
    from ouroboros.live_works import WORKS_LINES_HEADING
    from tests.test_live_works_line_form import _read

    facts, end = json.JSONDecoder().raw_decode(text, text.index("{", text.rindex(f"## {name}\n")))
    if isinstance((facts.get("live_works_present") or {}).get("works"), str):
        lines = text[end:].split(WORKS_LINES_HEADING, 1)[1].split("\n\n", 1)[0].split("\n")[1:]
        facts["live_works_present"]["works"] = _read(lines)

    def by_id(value):
        if isinstance(value, dict):
            return {key: by_id(item) for key, item in value.items() if item is not None}
        for key in ("task_id", "work_id"):
            if isinstance(value, list) and value and all(isinstance(item, dict) and key in item for item in value):
                return {item[key]: by_id({name: part for name, part in item.items() if name != key}) for item in value}
        return value

    return by_id(facts)


def _news(rows):
    """The row a kept return adds, and the change it states of each section."""
    [row] = [text for row in rows if "Runtime context: {" in (text := str(wl._unmarked(row)["content"]))]
    return row, {name: json.JSONDecoder().raw_decode(row, row.index(f"{name}: {{") + len(name) + 2)[0]
                 for name in ("Runtime context", "Drive state") if f"{name}: {{" in row}


@pytest.mark.parametrize("shape,shorter", [(lambda work, plan: plan, False), (_narrowed, True)], ids=["whole", "shorter"])
def test_the_start_and_the_row_after_it_say_what_a_new_start_would(main_call, monkeypatch, tmp_path, shape, shorter):
    """What the host reports either binds the start or is told once it reads otherwise: a work's state, a number that went away, an entry of the tree's shared notes, a warning."""
    from ouroboros import context, context_sections, peer_roster
    from ouroboros.live_works import WORKS_LINES_HEADING
    from ouroboros.task_tree_ledger import tree_ledger_append
    from tests._live_works_fixture import TOGETHER, pause
    from tests.test_peer_roster_changes import _roster

    roster, read = _roster(45), peer_roster.independent_roots
    held = {row["task_id"]: row for row in roster["roots"][20:23]}  # one word stops two before the sleep and one meanwhile
    pause(held["peer-20"], 20)
    pause(held["peer-21"], 21)
    other = [{"work_id": f"ended-{i}", "title": f"Ended {i}", "root_status": "completed", "helpers_running": 1, "tails": []}
             for i in range(3)]
    money = {"status": "available", "total_usd": 100.0, "remaining_usd": 60.0, "per_task_tree_room_usd": 4.0}
    monkeypatch.setattr(peer_roster, "independent_roots", lambda root: {**read(root), **copy.deepcopy(roster)})
    monkeypatch.setattr(peer_roster, "unlisted_live_work", lambda *_a, **_k: copy.deepcopy(other))
    health = ["- INFO: the disk is wide"]
    monkeypatch.setattr(context, "_runtime_budget_info", lambda *_a, **_k: copy.deepcopy(money))
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_k: "## Health Invariants\n\n" + health[-1])
    work, captured, refresh = Sleeper(main_call, monkeypatch, tmp_path), [], context_sections.refresh_runtime_for_resume
    monkeypatch.setattr(context_sections, "refresh_runtime_for_resume", lambda *args: captured.append(refresh(*args)) or captured[-1])

    def note(text):
        assert tree_ledger_append("tmain", "fact", text, task_id="child001", data_root=work.world.env.drive_root).startswith("OK")

    note("EARLY_NOTE")
    work.sleeps(shape=shape)
    far = max(roster["roots"], key=lambda row: row["title"])
    far["status"] = "pending"
    pause(held["peer-22"], 22)
    for key in ("stop", "waiting", "release", "refusal"):
        del held["peer-21"][key]
    ended = roster["roots"].pop(3)["task_id"]
    roster["roots"].append({**roster["roots"][0], "task_id": "peer-new", "title": "Begun meanwhile"})
    other[1]["helpers_running"], other[2]["root_status"] = 0, "failed"
    money.update(remaining_usd=35.0, total_usd=120.0)
    del money["per_task_tree_room_usd"]
    note("LATE_NOTE")
    health.append("- WARNING: the disk is nearly full")
    work.wakes()

    assert work.returned()[0]["start_lease"] == "kept"
    [back] = work.returns
    added = work.request(back)[3][len(work.request(back - 1)[3]):]
    row, told = _news(added)
    start = "\n\n".join(block["text"] for block in work.request(back)[1]["content"])
    assert (WORKS_LINES_HEADING in start) is shorter
    for part in captured[-1][0].core.dynamic_sections:  # what a start captured at this return shows
        if name := {"runtime": "Runtime context", "drive_state": "Drive state"}.get(part.section_id):
            assert _merged(_facts(name, start), told.get(name, {})) == _facts(name, part.operative_view if shorter else part.full_text)
    runtime = told["Runtime context"]
    works = runtime["live_works_present"]["works"]
    assert set(works) == {far["task_id"], ended, "peer-new", "peer-21", "peer-22"}  # of the others not a word
    assert TOGETHER in str(works["peer-22"]) and start.count(TOGETHER) == (1 if shorter else 4)
    assert works[far["task_id"]] == {"state": "pending"} and works[ended] is None and works["peer-new"]["title"] == "Begun meanwhile"
    assert runtime["budget"] == {"total_usd": 120.0, "remaining_usd": 35.0, "per_task_tree_room_usd": None}
    assert "LATE_NOTE" in row and "EARLY_NOTE" in start and "EARLY_NOTE" not in row
    assert health[0] in start and f"## Health Invariants\n\n{health[1]}" in row
    assert "[INDEPENDENT_ROOTS]" not in _text(added), "a work's change stands once, in the return's row"


def test_a_report_that_shrank_or_went_away_is_told_whole(main_call, monkeypatch, tmp_path):
    """A report family is compared whole with the one the start shows: a warning that cleared is told by what still
    stands, and a family the host no longer reports says so."""
    from ouroboros import context, subagent_runtime

    health = ["- WARNING: the disk is nearly full", "- WARNING: a helper has not answered"]
    records = ['## Review records\n\n{"recent_records":["one"]}']
    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_k: "## Health Invariants\n\n" + "\n".join(health))
    monkeypatch.setattr(subagent_runtime, "review_records_block", lambda **_k: records[-1] if records else "")
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    health.pop()
    records.clear()
    work.wakes()
    assert work.returned()[0]["start_lease"] == "kept"
    [back] = work.returns
    row, _ = _news(work.request(back)[3][len(work.request(back - 1)[3]):])
    start = "\n\n".join(block["text"] for block in work.request(back)[1]["content"])
    assert "a helper has not answered" in start and '"recent_records":["one"]' in start  # as the start reported them
    assert f"## Health Invariants\n\n{health[0]}" in row and "a helper has not answered" not in row
    assert "## Review records\n\nNo longer reported." in row


def _state(work, **changed):
    """The supervisor's own state file, as this return reads it: with a comparable pair of OpenRouter's spend."""
    path = work.world.env.drive_root / "state" / "state.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "openrouter_checked_ledger_settled_usd": 5.0, "session_openrouter_settled_snapshot": 1.0, "openrouter_total_usd": 9.0,
        "session_total_snapshot": 2.0, "budget_drift_pct": 1.0, "openrouter_last_check_at": "2026-12-03T10:00:00+00:00", **changed}))


def test_a_comparison_the_host_withdrew_is_said_to_be_gone(main_call, monkeypatch, tmp_path):
    """Drive state says more than its facts, in paragraphs after them: one that stands no longer is not left to be read."""
    work = Sleeper(main_call, monkeypatch, tmp_path)
    _state(work)
    work.sleeps()
    _state(work, budget_drift_pct=None)  # another key: nothing to compare with
    work.wakes()
    assert work.returned()[0]["start_lease"] == "kept"
    [back] = work.returns
    row, _ = _news(work.request(back)[3][len(work.request(back - 1)[3]):])
    assert "OpenRouter changes since the paired session baseline" in _text(work.request(back)[1])
    assert "OpenRouter changes since\n\nNo longer reported." in row and "local settled spend" not in row


@pytest.mark.parametrize("moved", [True, False], ids=["another source", "the same source"])
def test_a_shorter_form_is_compared_with_its_whole_source(main_call, monkeypatch, tmp_path, moved):
    """Where the start has a report's shorter form, that form and the address of the whole text are one statement: the
    same summary of another source is told with that source's own address, which opens it."""
    from ouroboros import context_sections
    from ouroboros.section_floor import HostSection

    reports, whole = {"review_continuity": "standing"}, ["\n".join(f"Attempt {i}: one finding." for i in range(400))]
    _reported(monkeypatch, reports)
    monkeypatch.setattr(context_sections, "review_status_host_section", lambda *_a, **_k: HostSection(
        "review_continuity", "## Review Continuity\n\n" + whole[-1], "## Review Continuity\n\nOne repository."))
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps(shape=_narrowed)
    if moved:
        whole.append(whole[0].replace("one finding", "no finding"))
    work.wakes()
    assert work.returned()[0]["start_lease"] == "kept"
    [back] = work.returns
    row, _ = _news(work.request(back)[3][len(work.request(back - 1)[3]):])
    start = _text(work.request(back)[1])
    assert "One repository." in start and "host-review_continuity-" in start
    told = re.findall(r"path='([^']*host-review_continuity-[^']*)'", row)
    assert bool(told) is moved is ("One repository." in row)
    for address in told:
        from ouroboros import task_source_store as tss
        from tests._source_store_helpers import read_retained_source_bytes

        assert address not in start
        art_root = work.world.env.drive_root / "task_results" / "artifacts"
        text = next(
            (read_retained_source_bytes(work.world.env.drive_root, entry.name, address).decode("utf-8")
             for entry in (art_root.iterdir() if art_root.is_dir() else ())
             if entry.is_dir() and tss.get_source_info(work.world.env.drive_root, entry.name, address) is not None),
            None,
        )
        if text is None:
            text = next(work.world.env.drive_root.rglob(address.rsplit("/", 1)[-1])).read_text()
        assert "no finding" in text


def test_an_entry_of_several_lines_is_told_whole(main_call, monkeypatch, tmp_path):
    """Two entries of the shared notes may share a line: the later one is told with it, and once."""
    from ouroboros.task_tree_ledger import tree_ledger_append

    def note(text):
        assert tree_ledger_append("tmain", "fact", text, task_id="child001", data_root=work.world.env.drive_root).startswith("OK")

    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    note("The order:\n- read the diff\n\n- run the tests")
    work.sleeps()
    note("The new order:\n- run the tests\n\n- read the diff")
    work.wakes(again=True)
    work.wakes()
    assert [work.returned(which)[0]["start_lease"] for which in (0, 1)] == ["kept", "kept"]
    for back in work.returns:
        rows = [_text(row) for row in work.request(back)[3] if "It was captured again at the return" in _text(row)]
        assert "The new order:\\n- run the tests\\n\\n- read the diff" in rows[-1] and "child001): The order" not in rows[-1]


def _hold(work, directive="halt_fanout", **payload):
    """A helper's delegation constraint on its tree (``tree_note``), which admission enforces unless it is advisory."""
    from ouroboros.task_tree_ledger import tree_ledger_append

    assert tree_ledger_append("tmain", "delegation_constraint", f"Hold: {directive}.", task_id="child001",
                              payload={"directive": directive, "constraint_id": "dc-one", **payload},
                              data_root=work.world.env.drive_root).startswith("OK")


def _lifted(work):
    from ouroboros.task_tree_ledger import tree_ledger_append

    assert tree_ledger_append("tmain", "decision", "Lifted the hold.", task_id="tmain", allow_constraint_override=True,
                              payload={"constraint_id": "dc-one", "decision": "overridden", "constraint_task_id": "child001"},
                              data_root=work.world.env.drive_root).startswith("OK")


def _noted(work):
    from ouroboros.task_tree_ledger import tree_ledger_append

    assert tree_ledger_append("tmain", "fact", "LATE_NOTE", task_id="child001", data_root=work.world.env.drive_root).startswith("OK")


DECLARED = {"id": "tchild", "root_task_id": "tmain", "delegation_role": "subagent", "context": "One question.",
            "configured_subagent": {"route": {"kind": "api_model"}}, "task_contract": {"input_sources": "declared"}}


@pytest.mark.parametrize("task", [{}, DECLARED], ids=["", "a helper with declared inputs"])
@pytest.mark.parametrize("before,meanwhile,lease", [
    (None, _hold, "changed: runtime"), (_hold, _lifted, "changed: runtime"),
    (None, lambda work: _hold(work, advisory=True), "kept"), (None, _noted, "kept")],
    ids=["a hold on delegation", "a hold lifted", "an advisory hold", "a note"])
def test_a_delegation_hold_binds_the_start_and_a_note_is_told(main_call, monkeypatch, tmp_path, before, meanwhile, lease, task):
    """What admission enforces of the tree's notes binds the work as its rules do (``events_schedule_task``): a hold put
    or lifted during the sleep captures the start again. Any other entry is told at the end. A helper that is not shown
    the notes is bound by the same holds, and is told nothing of the notes."""
    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.world.task.update(task)
    if before:
        before(work)
    work.sleeps()
    meanwhile(work)
    work.wakes()
    row, same = work.returned()
    assert (row["start_lease"], same) == (lease, lease == "kept")
    if meanwhile is _noted:
        assert ("LATE_NOTE" in _news(work.request(work.returns[0])[3])[0]) is not bool(task)
    assert not task or not any(text in _text(work.sent) for text in ("LATE_NOTE", "Hold: ", "Lifted the hold", "shared swarm"))


def test_a_note_of_several_paragraphs_is_no_rule(main_call, monkeypatch, tmp_path):
    """Whether an entry binds is told by the holds admission enforces, whatever its text looks like."""
    from ouroboros.task_tree_ledger import tree_ledger_append

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    assert tree_ledger_append("tmain", "fact", "A NOTE.\n\nIts second paragraph.", task_id="child001",
                              data_root=work.world.env.drive_root).startswith("OK")
    work.wakes()
    assert work.returned()[0]["start_lease"] == "kept"
    assert "A NOTE.\n\nIts second paragraph." in _news(work.request(work.returns[0])[3])[0]


def _unreadable(monkeypatch, work, after):
    """From now on every physical read of the tree's ledger breaks off after ``after`` lines, as a disk fault would. The
    file itself stays whole; the list says how many reads broke."""
    import pathlib

    from ouroboros.task_tree_ledger import tree_ledger_path

    ledger, opened, broke = tree_ledger_path("tmain", data_root=work.world.env.drive_root).resolve(), pathlib.Path.open, []

    class Faulty:
        def __init__(self, handle):
            self.handle = handle

        def __enter__(self):
            self.handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self.handle.__exit__(*exc)

        def fileno(self):
            return self.handle.fileno()

        def __iter__(self):
            for count, line in enumerate(self.handle):
                if count == after:
                    broke.append(count)
                    raise OSError(5, "Input/output error")
                yield line

    def path_open(self, mode="r", *args, **kwargs):
        handle = opened(self, mode, *args, **kwargs)
        return Faulty(handle) if mode == "rb" and self.resolve() == ledger else handle

    monkeypatch.setattr(pathlib.Path, "open", path_open)
    return broke


@pytest.mark.parametrize("task", [{}, DECLARED], ids=["", "a helper with declared inputs"])
@pytest.mark.parametrize("case,after", [("a hold put during the sleep", 1), ("a hold lifted during the sleep", 2),
                                        ("a read that broke at both captures", 1)])
def test_a_read_of_the_ledger_that_breaks_off_never_keeps_the_start(main_call, monkeypatch, tmp_path, case, after, task):
    """The ledger is whole, but a read of it stops after its first lines: what lies beyond (a hold, or the entry that
    lifts it) is not known, so the return captures the start again however the lines before it look. Told in the notes
    as a gap and not as a note; a helper that is not shown the notes is shown neither, and is bound the same."""
    from ouroboros.task_tree_ledger import TREE_NOTES_HEADING, tree_ledger_append

    work, heading, broke = Sleeper(main_call, monkeypatch, tmp_path), json.dumps(TREE_NOTES_HEADING)[1:-1], []
    work.world.task.update(task)
    for text in ("STALE_FIRST_NOTE", "STALE_SECOND_NOTE")[:2 if case.startswith("a read") else 1]:
        assert tree_ledger_append("tmain", "fact", text, task_id="child001", data_root=work.world.env.drive_root).startswith("OK")
    if case == "a hold lifted during the sleep":
        _hold(work)
    if case.startswith("a read"):
        broke = _unreadable(monkeypatch, work, after)
    work.sleeps()
    if case.startswith("a hold"):
        (_lifted if "lifted" in case else _hold)(work)
        broke = _unreadable(monkeypatch, work, after)
    work.wakes()
    row, same = work.returned()
    assert broke and (row["start_lease"], same) == ("changed: runtime", False)
    shown = _text(work.sent[work.returns[0]][1][:2])
    assert "STALE_" not in shown
    if task:
        assert heading not in _text(work.sent)
    else:
        gap = shown.partition(heading)[2].split("\\n\\n")[0]
        assert "tree_read" in gap and not re.search(r"- \[\d{4}-", gap)


def _captured_on_the_work(monkeypatch, work):
    """Both processes' captures leave on the work's context what a start's own capture does (``agent``)."""
    from ouroboros import context, return_facts

    work.world.tools._ctx.task_id = "task-one"
    capture, reach = context._capture_context_core, return_facts.reach
    monkeypatch.setattr(return_facts, "reach", lambda _root: reach(work.root))  # this work's own dialogue store
    monkeypatch.setattr(context, "_capture_context_core", lambda env, memory, task, builder, _ctx, *rest, **named: capture(
        env, memory, task, builder, work.world.tools._ctx, *rest, **named))


def test_what_happened_during_the_sleep_is_still_told_beside_my_humans_next_word(main_call, monkeypatch, tmp_path):
    """A capture notes how far its view reaches, and the facts beside a later word begin there. The view that goes out
    again reaches as far as it did before the sleep, not to the capture nobody was sent."""
    from ouroboros import places
    from ouroboros.owner_mailbox import write_owner_message
    from tests.test_return_facts import T0, _arrival, _kept, _owner, _rows

    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    _captured_on_the_work(monkeypatch, work)
    team = places.connect_place(work.root, connector="bridge", provider="chat", account_id="qa", label="Team")
    _rows(work.root, _owner("Evening.", T0, cmid="a"), _arrival(team, "mira", "Said before the sleep.", T0 + 10))
    work.sleeps()
    _rows(work.root, _arrival(team, "tomas", "Rollout moved to Monday.", T0 + 60))

    def said():
        _rows(work.root, _owner("Morning, what happened?", T0 + 36_000, cmid="b"))
        write_owner_message(work.root, "Morning, what happened?", "task-one", msg_id="steer-b", client_message_id="b")

    work.provider.before[sum(row["kind"] == "answered" for row in work.provider.log) + 1] = said  # after the return
    work.wakes(("read", work.parts[-1]))
    assert work.returned()[0]["start_lease"] == "kept"
    [line] = [text for row in work.request(-1)[3] if "The full facts (places, people" in (text := str(row["content"]))]
    facts = _kept(work.root, line)
    assert "Rollout moved to Monday." in facts and "Said before the sleep." not in facts


def test_a_skill_changed_during_the_sleep_counts_as_changed(main_call, monkeypatch, tmp_path):
    """What a work is told of a skill's files at its end is counted from its first look at them, before the sleep."""
    from ouroboros import skill_readiness

    work, files, note = Sleeper(main_call, monkeypatch, tmp_path), ["one"], skill_readiness.note_enabled_skill_digests
    _captured_on_the_work(monkeypatch, work)
    monkeypatch.setattr(skill_readiness, "note_enabled_skill_digests", lambda ctx, _skills: note(ctx, [
        SimpleNamespace(name=name, content_hash=digest, enabled=True, identity_collision=False)
        for name, digest in (("demo", files[-1]), ("other", "same"))]))
    work.sleeps()
    files.append("two")
    slot = work.wakes()
    assert work.returned()[0]["start_lease"] == "kept"
    assert slot._skill_digests_at_start == {"demo": "one", "other": "same"} and slot._skill_changes_observed == {"demo"}


def test_a_kept_start_measures_its_handbook_as_it_was_measured(main_call, monkeypatch, tmp_path):
    """Where the required handbook stands in the sent start rides with that start: the same rows measure the same
    after the return as before the sleep (``context_measurement.rebind_request_sizes``)."""
    from ouroboros.context_measurement import measured_book_placement, rebind_request_sizes

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.world.task["task_contract"] = {"context_requires_development": True}
    work.sleeps()
    before = work.world.tools._ctx.context_fit_plan
    slot = work.wakes()
    assert work.returned()[0]["start_lease"] == "kept"
    after, mode, rows, tools = slot.context_fit_plan, slot.active_context_mode, slot.messages, work.request(-1)[0]
    placed = [measured_book_placement(plan, mode, rows) for plan in (before, after)]
    assert placed[0] is not None and placed[1] == placed[0]
    assert len({rebind_request_sizes(plan, plan.projection(mode), mode, rows, tools, measured_input_tokens=None,
                                     reasoning_effort="") for plan in (before, after)}) == 1


def test_a_later_return_replaces_what_the_earlier_one_told(main_call, monkeypatch, tmp_path):
    """Each row counts from the start in view, so the last one alone says how things stand and the earlier one is spent."""
    from ouroboros import context
    from ouroboros.context_source_view import _obsolete_host_rows

    money = {"status": "available", "remaining_usd": 60.0}
    monkeypatch.setattr(context, "_runtime_budget_info", lambda *_a, **_k: copy.deepcopy(money))
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    work.sleeps()
    money.update(remaining_usd=50.0, reserved_usd=3.0)
    work.wakes(again=True)
    money.update(remaining_usd=40.0)
    slot = work.wakes()
    assert [work.returned(which)[0]["start_lease"] for which in (0, 1)] == ["kept", "kept"]
    told = [i for i, row in enumerate(slot.messages) if "Runtime context: {" in str(row.get("content"))]
    assert len(told) == 2 and _obsolete_host_rows(slot.messages) & set(told) == {told[0]}
    last = slot.messages[told[1]]["content"]
    assert '"budget":{"remaining_usd":40.0,"reserved_usd":3.0}' in last


def test_a_return_row_leaves_with_the_start_it_completes(main_call, monkeypatch, tmp_path):
    """The row says how the start it follows reads now. A Resume by hand captures a new start, and the row, which would
    have it read as the old one, leaves with the old one."""
    from ouroboros import context

    money = {"status": "available", "remaining_usd": 60.0}
    monkeypatch.setattr(context, "_runtime_budget_info", lambda *_a, **_k: copy.deepcopy(money))
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=4)
    work.sleeps()
    money.update(remaining_usd=50.0)
    work.wakes(again=True)
    money.update(remaining_usd=40.0)
    work.wakes(by_hand=True)
    assert [work.returned(which)[0]["start_lease"] for which in (0, 1)] == ["kept", "resumed_by_hand"]
    assert any("Runtime context: {" in _text(row) for row in work.request(work.returns[1] - 1)[3])  # told before
    assert not any("Runtime context: {" in _text(row) for row in work.request(work.returns[1])[3])


def test_a_cut_of_the_window_leaves_the_row_beside_its_start(main_call, monkeypatch, tmp_path):
    """The last resort against a full window cuts old host rows first. This one is no old row while the start it
    completes is in view: without it that start would be read as it was before the sleep."""
    from ouroboros.context_budget import START_BOUND_KEY
    from ouroboros.context_fit import estimate_context_prompt_tokens as price
    from ouroboros.context_renewal import physical_window_cut

    work = Sleeper(main_call, monkeypatch, tmp_path, parts=5)
    work.sleeps()
    slot = work.wakes(("read", work.parts[-1]))
    assert work.returned()[0]["start_lease"] == "kept"
    rows = slot.messages
    for share in (0.01, 0.5):
        left, cut = physical_window_cut(rows, drive_root=tmp_path, task_id="task-one", measure=price,
                                        usable=price(rows) - int(price(rows[2:]) * share))
        assert cut["positions"] and sum(START_BOUND_KEY in row for row in left) == 1


def test_a_fold_after_the_return_leaves_the_kept_start_in_place(main_call, monkeypatch, tmp_path):
    """The kept start is the plan's own view from then on: an ordinary cut of the history does not bring the new
    process's capture in."""
    work = Sleeper(main_call, monkeypatch, tmp_path, parts=6)
    work.sleeps(3)
    work.wakes(("fold",), ("read", work.parts[-1]))
    facts = work.rows()
    assert work.returned()[0]["start_lease"] == "kept"
    assert [row["class"] for row in facts].count("history_rewritten") == 1
    assert {_text(work.request(at)[:3]) for at in range(len(work.sent))} == {_text(work.request(0)[:3])}


def test_each_doubt_about_the_saved_state_captures_the_start_again(main_call, monkeypatch, tmp_path):
    """Asked of one real return with one fact changed at a time, before any route is asked."""
    from ouroboros import transcript_prefix as tp

    work = Sleeper(main_call, monkeypatch, tmp_path)
    work.sleeps()
    asked, broken_by = {}, start_lease.broken_by

    def ask(ctx, state, shown, plan, **facts):
        row, route, sends = state["_pause_row"], facts["route"], getattr(ctx, tp.ROUTE_SENDS_ATTR)

        def why(name, *, on=None, saved=None, pause=None, grant=None, start=shown, **changed):
            slot = copy.copy(ctx)
            for key, value in (on or {}).items():
                setattr(slot, key, value)
            pause = {**row, **(pause or {}), "grant": {**row["grant"], **(grant or {})}}
            asked[name] = broken_by(slot, {**state, **(saved or {}), "_pause_row": pause}, start, plan, **{**facts, **changed})

        why("as it is")
        why("a pause of another kind", pause={"rail": "another_rail"})
        why("my Pause met the sleep", grant={"owner_pause_fence_id": "fence-1"})
        why("a technical pause's own grant", grant={"authority": "authority_readable"})
        why("my human's word ended it, read since", pause={"sleep_ready": {"reason": "owner_text"}})
        why("a control of my human's ended it", pause={"sleep_ready": {"reason": "control:hurry"}})
        why("what ended it is not recorded", pause={"sleep_ready": None})
        for reason in ("task:t1:completed", "run:r1", "run_question:r1", "beacon:t1", "service:web", "mail:t1", "work_attention:t1"):
            why(reason, pause={"sleep_ready": {"reason": reason}})
        why("saved without the record", saved={start_lease.LEASE_KEY: None})
        record = state[start_lease.LEASE_KEY]
        why("saved by a body that carried less", saved={start_lease.LEASE_KEY: {key: record[key] for key in record if key != "layouts"}})
        why("my context mode changed", mode="low")
        why("the mode it ran in is not allowed now", mode=None)
        why("another model is chosen", route="another/model")
        why("the last answer came from another model", on={tp.LAST_ROUTE_ATTR: "another/model"})
        why("the saved row was never answered", start={**shown, "content": [*shown["content"], {"type": "text", "text": "More."}]})
        why("the sent list was another one", saved={"tool_schemas": state["tool_schemas"][1:]})
        why("in its last minute", now=sends[route]["sent_at"] + tp.ENTRIES_KEPT_SEC - 1)
        why("a minute later", now=sends[route]["sent_at"] + tp.ENTRIES_KEPT_SEC)
        # A start of before #4789, answered as it is, whose works list still carries a stop's private payload.
        works = {"works": [{"task_id": "t1", "title": "A work", "state": "pending", "stop": {"reason": "budget", "park_task": {"id": "t1"}}}]}
        stale = {"role": "system", "content": [{"type": "text", "text": "## Runtime context\n\n" + json.dumps({"live_works_present": works})}]}
        sent = {**sends[route], "blocks": tp._system_block_digests(stale)}
        why("it bakes a stop the form of now withholds", start=stale, on={tp.ROUTE_SENDS_ATTR: {route: sent}})
        return broken_by(ctx, state, shown, plan, **facts)

    monkeypatch.setattr(start_lease, "broken_by", ask)
    work.wakes()
    assert asked == {
        "as it is": "", "a pause of another kind": "not_a_sleep", "my Pause met the sleep": "resumed_by_hand",
        "a technical pause's own grant": "resumed_by_hand", "my human's word ended it, read since": "owner_input",
        "a control of my human's ended it": "owner_input", "what ended it is not recorded": "owner_input",
        **dict.fromkeys(("task:t1:completed", "run:r1", "run_question:r1", "beacon:t1", "service:web", "mail:t1",
                         "work_attention:t1"), ""), "saved without the record": "no_record",
        "saved by a body that carried less": "no_record",
        "my context mode changed": "context_mode", "the mode it ran in is not allowed now": "context_mode",
        "another model is chosen": "another_route", "the last answer came from another model": "another_route",
        "the saved row was never answered": "start_not_sent", "the sent list was another one": "start_not_sent",
        "in its last minute": "", "a minute later": "too_late", "it bakes a stop the form of now withholds": "stale_stop"}


def _captured(tmp_path, monkeypatch):
    """A capture by the real producers of the named sections, its Runtime and Drive facts given."""
    from ouroboros.context_sections import runtime_host_section
    from ouroboros.task_tree_ledger import TREE_NOTES_HEADING
    from tests.test_memory_view_lever import _host_section_fixture

    core = _host_section_fixture(tmp_path, monkeypatch)
    facts = {"runtime": runtime_host_section(RUNTIME, TREE_NOTES_HEADING + "- one note"), "drive_state": (
        "## Drive state\n\n" + json.dumps(DRIVE) + "\n\nOpenRouter changes since the last look: none.\n\nOne more rule.")}
    parts = [dataclasses.replace(part, full_text=str(facts.get(part.section_id, part.full_text))) for part in core.dynamic_sections]
    return dataclasses.replace(core, dynamic_sections=tuple(parts))


RUNTIME = {"git_head": "one", "runtime_mode": "pro", "repo_dir": "/body", "budget": {"remaining": 10},
           "queue": {"pending_count": 1, "max_workers": 4, "max_active_subagents_per_root": 12},
           "task": {"id": "t1", "deadline_at": "", "allowed_resources": {}, "absolute_ceiling_at": "10:00"},
           "capabilities": {"web_search_backend": "auto", "filesystem": {"root_paths": {}}, "delegation": {"last": []}},
           "live_works_present": {"works": []}, "main_routing_manifest": {"projects": []}, "routing_contract": {"choices": []},
           "commit_review_authority": [], "a_fact_added_later": 1}
DRIVE = {"last_owner_message_at": "10:00", "evolution_cycle": 1, "evolution_mode_enabled": False, "a_fact_added_later": 1}


@pytest.mark.parametrize("section,path,binds", [
    *((name, (key,), False) for name, keys in (
        ("runtime", ("budget", "live_works_present", "main_routing_manifest", "commit_review_authority")),
        ("drive_state", ("last_owner_message_at", "evolution_cycle"))) for key in keys),
    ("runtime", ("task", "absolute_ceiling_at"), False), ("runtime", ("capabilities", "delegation"), False),
    ("runtime", ("queue", "pending_count"), False),
    ("runtime", ("queue", "max_workers"), True), ("runtime", ("queue", "max_active_subagents_per_root"), True),
    *((name, (key,), True) for name, keys in (
        ("runtime", ("git_head", "runtime_mode", "repo_dir", "routing_contract", "a_fact_added_later")),
        ("drive_state", ("evolution_mode_enabled", "a_fact_added_later"))) for key in keys),
    ("runtime", ("task", "deadline_at"), True), ("runtime", ("task", "allowed_resources"), True),
    ("runtime", ("capabilities", "filesystem"), True), ("runtime", ("capabilities", "web_search_backend"), True)])
def test_a_mixed_section_binds_by_its_rights_and_not_by_how_things_stand(tmp_path, monkeypatch, section, path, binds):
    """Runtime and Drive state say both what the work may do and what goes on around it."""
    core = _captured(tmp_path, monkeypatch)
    before = start_lease.stated_authority(core)
    facts = json.loads(json.dumps({"runtime": RUNTIME, "drive_state": DRIVE}[section]))
    node = facts
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = "changed"
    parts = []
    for part in core.dynamic_sections:
        if part.section_id == section:
            end = json.JSONDecoder().raw_decode(part.full_text, part.full_text.index("{"))[1]
            part = dataclasses.replace(part, full_text=part.full_text[:part.full_text.index("{")] + json.dumps(facts) + part.full_text[end:])
        parts.append(part)
    after = start_lease.stated_authority(dataclasses.replace(core, dynamic_sections=tuple(parts)))
    assert {name for name in before if before[name] != after[name]} == ({section} if binds else set())


#: One text of each report family, as its producer writes it; ``helper_facts`` has two producers (``helper_measures``).
REPORTS = {"health": "## Health Invariants\n\n- WARNING: the disk is nearly full",
           "review_activity": '## Review seat activity\n\n{"seat":"one"}', "review_records": '## Review records\n\n{"recent_records":[1]}',
           "helper_facts": "An Agent-session row also creates a supervising child.",
           "helper_measures": 'Subagent measurements: {"coverage":"one"}',
           "review_continuity": "## Advisory Pre-Review Status\n\nOne attempt."}


def _reported(monkeypatch, reports):
    """The producers of the host's reports, each writing what ``reports`` holds for it at the moment of a capture."""
    from ouroboros import context, context_sections, review_state, subagent_metrics, subagent_runtime
    from ouroboros.section_floor import HostSection

    pool = subagent_runtime.review_facts_block

    def facts(snapshot=None, *, activity_out=None):
        if activity_out is not None and reports.get("review_activity"):
            activity_out.append(reports["review_activity"])
        return pool(snapshot)

    monkeypatch.setattr(context, "build_health_invariants", lambda *_a, **_k: reports.get("health", ""))
    monkeypatch.setattr(subagent_runtime, "review_facts_block", facts)
    monkeypatch.setattr(subagent_runtime, "review_records_block", lambda **_k: reports.get("review_records", ""))
    monkeypatch.setattr(subagent_runtime, "subagent_supervision_fact_line", lambda *_a, **_k: reports.get("helper_facts", ""))
    monkeypatch.setattr(subagent_metrics, "fact_line", lambda *_a, **_k: reports.get("helper_measures", ""))
    monkeypatch.setattr(review_state, "load_state", lambda *_a, **_k: SimpleNamespace(
        latest_attempt=lambda: bool(reports.get("review_continuity")), earlier_open_obligations=lambda *_a: []))
    monkeypatch.setattr(context_sections, "review_status_host_section",
                        lambda *_a, **_k: HostSection("review_continuity", reports["review_continuity"]))


def _cold(work, plan):
    """``plan`` and what a chosen cold sleep would save of it (``lease_record``)."""
    from ouroboros import model_sleep

    slot = work.world.tools._ctx
    slot.active_context_mode, slot._model_sleep = plan.initial_mode, {"mode": model_sleep.MODE_COLD}
    record = start_lease.lease_record(slot, plan)[start_lease.LEASE_KEY]
    return plan, record, {row["section_id"] for row in record["memory_facts"].get("host_sections_addressed") or ()}


def test_every_part_of_a_real_capture_is_of_one_kind_and_acts_as_it(main_call, monkeypatch, tmp_path):
    """BIND: a change captures the start again, under the part's name. TELL: the return row tells it. CARRY: neither,
    and the kept start returns what its record saved, so a second sleep saves the same. A part with no producer's name
    binds with the others that have none: a part added later binds by default."""
    _reported(monkeypatch, dict(REPORTS))
    work = Sleeper(main_call, monkeypatch, tmp_path)
    plan, saved, shortened = _cold(work, work.world.plan())
    core, mode = plan.core, plan.initial_mode
    start, before, kinds = plan.messages_for(mode)[0], start_lease.stated_authority(core), {}
    for field in ("semi_stable_sections", "dynamic_head_sections", "dynamic_sections"):
        for at, part in enumerate(sections := getattr(core, field)):
            changed = dataclasses.replace(part, full_text=part.full_text + "\n\nOne more sentence.")
            now = dataclasses.replace(core, **{field: (*sections[:at], changed, *sections[at + 1:])})
            after = start_lease.stated_authority(now)
            told = "One more sentence." in _text(start_lease.return_changes(start, now, shortened, saved["reports"]))
            name, kind = start_lease.part_name(part), start_lease.part_kind(part)
            kinds.setdefault(kind, set()).add(name)
            assert ([key for key in before if before[key] != after[key]], told) == {
                start_lease.BIND: ([name], name in ("runtime", "drive_state")),  # their observed facts are told
                start_lease.TELL: ([], True), start_lease.CARRY: ([], False)}[kind], (name, kind)
    assert {"health", "review_activity", "review_records", "helper_facts", "review_continuity"} == kinds[start_lease.TELL]
    assert {"subagents", "owner_rules", "installed_skills", "runtime", "drive_state", "unnamed"} <= kinds[start_lease.BIND]
    assert {"identity", "world", "scratchpad", "knowledge_index"} <= kinds[start_lease.CARRY]
    for field, name in (("base_prompt", "governance"), ("bible_md", "governance"), ("body_map", "governance"), ("development_md", "governance")):
        after = start_lease.stated_authority(dataclasses.replace(core, **{field: getattr(core, field) + "\nOne more rule."}))
        assert [key for key in before if before[key] != after[key]] == [name]
    after = start_lease.stated_authority(dataclasses.replace(core, connections=("## Connections\n\nOne more service.", "")))
    assert [key for key in before if before[key] != after[key]] == ["connections"]
    kept = start_lease._as_sent(plan, mode, plan.messages_for(mode), saved)
    assert _cold(work, kept)[1] == saved and set(start_lease.CARRIED) <= set(saved)


@pytest.mark.parametrize("family", ["health", "review_activity", "review_records", "helper_facts", "review_continuity"])
def test_each_report_family_is_told_when_it_comes_changes_or_goes(main_call, monkeypatch, tmp_path, family):
    """Each text is counted whole from the one the start shows: one that came is told, one that changed is told whole, one
    that went is said to be no longer reported, and one that stands as it was is not told again."""
    reports = {}
    _reported(monkeypatch, reports)
    work = Sleeper(main_call, monkeypatch, tmp_path)
    keys = ("helper_facts", "helper_measures") if family == "helper_facts" else (family,)

    def captured(**texts):
        reports.clear()
        reports.update(texts)
        return _cold(work, work.world.plan())

    def told(was, now):
        (plan, record, shortened), later = was, now[0]
        [row] = start_lease.return_changes(plan.messages_for(plan.initial_mode)[0], later.core, shortened, record["reports"])
        return row["content"]

    without = captured(**{key: text for key, text in REPORTS.items() if key not in keys})
    whole, texts = captured(**REPORTS), [REPORTS[key] for key in keys]
    changed = captured(**{**REPORTS, keys[-1]: REPORTS[keys[-1]] + " Since changed."})
    came, moved, went, stood = told(without, whole), told(whole, changed), told(whole, without), told(whole, whole)
    assert all(text in came for text in texts) and not any(text in stood for text in REPORTS.values())
    assert texts[-1] + " Since changed." in moved and not any(text in moved for text in texts[:-1])
    names = {"helper_facts": "An Agent-session row", "helper_measures": "Subagent measurements"}
    assert all(names.get(key, REPORTS[key].split("\n")[0]) + "\n\nNo longer reported." in went for key in keys)


def test_only_a_chosen_cold_sleep_saves_the_record(main_call, monkeypatch, tmp_path):
    from ouroboros import model_sleep

    work = Sleeper(main_call, monkeypatch, tmp_path)
    plan, slot = work.world.plan(), work.world.tools._ctx
    slot.active_context_mode = plan.initial_mode
    for sleep, saved in ((None, False), ({"mode": model_sleep.MODE_WARM}, False), ({"mode": model_sleep.MODE_COLD}, True)):
        slot._model_sleep = sleep
        assert bool(start_lease.lease_record(slot, plan)) is saved, sleep
    record = start_lease.lease_record(slot, plan)
    assert json.loads(json.dumps(record)) == record and set(record[start_lease.LEASE_KEY]) == {
        "run", "authority", "words", "marks_at", "drawn_from", "memory_facts", "memory_line", "witnesses",
        "book_placement", "reports", "reach", "skills", "boundary", "layouts"}
    assert start_lease.lease_record(slot, SimpleNamespace(core=SimpleNamespace())) == {}  # a sleep is never refused for it
