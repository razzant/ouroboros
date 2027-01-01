"""When my body opens a work about my memory alone (``memory_occasion``): the count of what is new, the room it is held
against, the rule, the one line and the frontier it moves."""
from __future__ import annotations

import json
import queue
from dataclasses import replace
from types import SimpleNamespace

import pytest

from ouroboros import memory_occasion as occasion, memory_view as mv
from ouroboros.section_floor import tokens_of
from supervisor.queue_schedules import load_schedule_store
from tests import _memory_view_synthetic as made
from tests.test_memory_view_room import MAIN_TASK, _install, _view


def _price(*texts):
    return sum(tokens_of(mv.json_chars(text)) for text in texts)


def _lines(snapshot):
    from ouroboros.memory_view_conversation_forms import source_index

    here = {row["address"]: row for row in snapshot.room["lane1"]}
    there = {word["address"]: word for group in source_index(snapshot).values() for room in group["rooms"].values()
             for kind in ("owner", "untold", "told") for word in room[kind]}
    return here, there


def test_new_talk_is_every_rooms_untold_words_after_the_last_look(tmp_path):
    """Words of this room and of the others, whole; a program's row is none of them; what stood before the look is not
    new, and nothing is new once the look has reached the newest row."""
    _install(tmp_path)
    snapshot, _text = _view(tmp_path, MAIN_TASK)
    here, there = _lines(snapshot)
    counted = {**{a: r for a, r in here.items() if r["kind"] != "host"}, **there}
    said = " ".join(row["line"] for row in counted.values())
    assert here and there and all(words in said for words in ("please look at X", "alpha words", "beta words"))
    tokens, newest = occasion.new_talk(snapshot, -1)
    assert newest == max(row["pos"] for row in counted.values())
    assert tokens == _price(*(r["line"] for r in counted.values() if not r.get("gist")),
                            *{r["work_id"]: r["gist"]["summary"] for r in counted.values() if r.get("gist")}.values())
    middle = sorted(row["pos"] for row in counted.values())[len(counted) // 2]
    later = [row for row in counted.values() if row["pos"] > middle]
    assert 0 < occasion.new_talk(snapshot, middle)[0] <= _price(*(row["line"] for row in later)) < tokens
    assert occasion.new_talk(snapshot, newest) == (0, newest)


# ------------------------------------------------------------------ the line and the frontier

LOOK = {"since": -1, "at": "", "newest": 41, "tokens": 150_000, "before": 0, "room": 132_000}
HIS = {"id": "his-work", "type": "task", "metadata": {"work_kind": "owner"}}
MINE = {"id": "own-wake", "type": "task", "metadata": {"work_kind": "consciousness", "initiator": "consciousness"}}


@pytest.fixture
def body(tmp_path, monkeypatch):
    """An activated memory with a scheduler beside it; ``switch["on"]`` is my own time."""
    from tests.test_schedule_followup import _fresh_queue, _own_time

    switch = {"on": True}
    _own_time(monkeypatch, switch)
    _install(tmp_path)
    scheduler, pending = _fresh_queue(tmp_path)
    return SimpleNamespace(root=tmp_path, queue=scheduler, pending=pending, switch=switch,
                           rows=lambda: {row["id"]: row for row in scheduler.list_scheduled_tasks(tmp_path)["tasks"]},
                           frontier=lambda: occasion.reached(load_schedule_store(tmp_path)))


def test_an_outgrown_start_leaves_one_line_that_opens_a_root_of_mine_in_main(body):
    assert occasion.open_look(body.root, HIS, LOOK) == ""
    [row] = body.rows().values()
    assert (row["name"], row["trigger"]["type"], row["enabled"], body.frontier()) == ("My memory", "once", True, 41)
    # A second ending of the same roomful, begun before the first one moved the frontier, writes nothing.
    assert occasion.open_look(body.root, {**HIS, "id": "beside"}, LOOK) == "looked_since"
    body.queue.check_scheduled_tasks()
    body.queue.check_scheduled_tasks()
    [work] = body.pending
    assert (work["delegation_role"], work["chat_id"], work.get("project_id")) == ("root", 1, None)
    assert work["text"] == occasion.opening(LOOK, "his-work") and "150,000" in work["text"] and "132,000" in work["text"]
    assert (work["metadata"]["work_kind"], work["metadata"]["initiator"]) == ("consciousness", "consciousness")
    # Its text is no word of my human's, and it may end without a message.
    from ouroboros.loop_messages import _initialize_owner_directives
    from ouroboros.tools.control_runtime import completion_request

    live = SimpleNamespace(task_metadata=work["metadata"], task_id=work["id"], is_direct_chat=False, drive_root=body.root)
    _initialize_owner_directives(live, [{"role": "user", "content": work["text"]}])
    assert not getattr(live, "_owner_directives", [])
    request, error = completion_request(live, {"action": "finish", "silent": True})
    assert request and not error
    # The next roomful waits for the work that is still to look; once that has ended, the fired line is no hindrance.
    from ouroboros.task_results import STATUS_COMPLETED, STATUS_RUNNING, write_task_result

    later = {**LOOK, "since": 41, "newest": 90}
    write_task_result(body.root, work["id"], STATUS_RUNNING, result="")
    assert occasion.open_look(body.root, {**HIS, "id": "later"}, later) == "line_stands"
    body.queue.mutate_scheduled_task("delete", row["id"], reason="off the list", actor="owner", drive_root=body.root)
    assert occasion.open_look(body.root, {**HIS, "id": "later"}, later) == "line_stands"  # its work goes on
    write_task_result(body.root, work["id"], STATUS_COMPLETED, result="")
    body.queue.check_scheduled_tasks()  # the scheduler's pass records how the line's work ended
    assert occasion.open_look(body.root, {**HIS, "id": "later"}, later) == ""
    assert body.frontier() == 90


def test_while_my_own_time_is_off_only_a_work_my_human_began_opens_one_and_it_is_charged_like_that_work(body):
    body.switch["on"] = False
    assert occasion.open_look(body.root, MINE, LOOK) == "own_time_off"
    assert not body.rows() and body.frontier() == -1
    assert occasion.open_look(body.root, HIS, LOOK) == ""
    body.queue.check_scheduled_tasks()
    assert [work["metadata"]["work_kind"] for work in body.pending] == ["owner"]


def test_an_unread_switch_opens_nothing_and_a_letter_never_does(body):
    letter = {**HIS, "metadata": {**HIS["metadata"], "peer_letter": {"place_id": "p1", "letter_id": "l1", "sender_label": "B"}}}
    assert occasion.open_look(body.root, letter, LOOK) == "letter_work"
    body.switch["on"] = None
    assert occasion.open_look(body.root, HIS, LOOK) == "own_time_unknown"
    assert not body.rows() and body.frontier() == -1


def test_a_project_works_look_runs_in_main_on_mains_model(body):
    """The line names the work as its text's author alone: its room would lend the look that room's model and folder."""
    assert occasion.open_look(body.root, {**HIS, "id": "bound", "project_id": "alpha"}, LOOK) == ""  # bound to alpha
    body.queue.check_scheduled_tasks()
    assert [(work["chat_id"], work.get("project_id")) for work in body.pending] == [(1, None)]


@pytest.mark.parametrize("change,own_time,blocks", [
    # Set far ahead or switched off, it is an answer, whether my own time is on or not.
    ({}, True, True), ({}, False, True), ({"enabled": False}, True, True), ({"enabled": False}, False, True),
    ({"due": True}, True, True), ({"due": True}, False, False),  # mine and due: while my own time is off it cannot fire
    ({"name": "Another line"}, True, False), ({"deleted": True}, True, False)])
def test_a_standing_or_switched_off_line_of_this_name_keeps_the_body_from_writing_another(body, change, own_time, blocks):
    fields, deleted = dict(change), change.get("deleted")
    hour = "2000-01-01T00:00:00+00:00" if fields.pop("due", False) else "2999-01-01T00:00:00+00:00"
    fields.pop("deleted", None)
    body.queue.upsert_scheduled_task({"id": "his-own", "name": "My memory", "source": "task_followup", "enabled": True,
                                      "trigger": {"type": "once", "run_at": hour},
                                      "task": {"type": "task", "text": "my own day for it", "chat_id": 1}, **fields},
                                     drive_root=body.root, declare=True)
    if deleted:
        assert body.queue.mutate_scheduled_task("delete", "his-own", reason="not this", actor="owner", drive_root=body.root)["ok"]
    body.switch["on"] = own_time
    assert occasion.open_look(body.root, HIS, LOOK) == ("line_stands" if blocks else "")
    assert body.frontier() == (-1 if blocks else 41)


def test_a_refused_line_leaves_the_occasion_to_the_next_ending_and_light_its_draft(body, monkeypatch):
    from supervisor import schedule_lifecycle

    def refused(*_a, **_kw):
        raise schedule_lifecycle.ScheduleRefused("audit_unavailable", "no")
    with monkeypatch.context() as patch:
        patch.setattr(schedule_lifecycle, "upsert_scheduled_task", refused)
        assert occasion.after_work(HIS, {occasion.LOOK: LOOK}, body.root / "logs") is False
    assert not body.rows() and body.frontier() == -1
    assert occasion.after_work({**HIS, "id": "next"}, {occasion.LOOK: LOOK}, body.root / "logs") is True
    assert (len(body.rows()), body.frontier()) == (1, 41)


# ------------------------------------------------------------------ the rule at a start, and the step after a work

def _facts(room, *, asked=0, mode="max", role="integrator", room_id="1"):
    return {"role": role, "room_id": room_id, "floor": {"mode": mode, "allowance_tokens": 7},
            "max_room": {"allowance": room, "parts": [["core", 9], ["knowledge", 5], ["scratchpad", 3], ["assignment", asked]]}}


def _start(root, snapshot, facts, *, role="main", metadata=None, fork=False):
    """What the tool context of a work carries when its loop begins: on my own data, which names no payer, or in a fork of
    it, for which ``root`` pays."""
    return SimpleNamespace(drive_root=root / "fork" if fork else root, budget_drive_root=str(root) if fork else "",
                           task_metadata=metadata or {}, memory_view_facts=facts,
                           context_fit_plan=SimpleNamespace(model_role=role, core=SimpleNamespace(memory_view=snapshot)))


@pytest.mark.parametrize("facts,room", [
    (_facts(100), 100), (_facts(70, asked=30), 100),  # a long paste is the work's own weight, not my memory's
    (_facts(100, mode="low"), 100),  # Max that my memory lowered keeps Max's room
    ({"floor": {"mode": "low", "allowance_tokens": 70}}, 70),  # a chosen Low: its target's bound is in the allowance
    (_facts(100, mode="nano"), 0), ({"floor": {"mode": "nano", "allowance_tokens": 70}}, 0),
    (_facts(0, asked=30), 0), ({"floor": {"mode": "max", "allowance_tokens": None}}, 0), ({}, 0)])
def test_the_room_is_what_a_start_leaves_my_memory(facts, room):
    assert occasion.start_room(facts) == room


def test_only_what_outgrew_the_room_of_an_integrating_start_is_an_occasion(tmp_path, monkeypatch):
    _install(tmp_path)
    snapshot, _text = _view(tmp_path, MAIN_TASK)
    tokens, newest = occasion.new_talk(snapshot, -1)
    fact = {"since": -1, "at": "", "newest": newest, "tokens": tokens, "before": 0, "room": tokens - 1, "marks": [0, 0],
            "beside": {"knowledge": 5, "scratchpad": 3}}

    def left(facts, snapshot=snapshot, role="main", **lead):
        metadata = {"lead": {"source": "room", "model": "m", "use_local": False, **lead}} if lead else {}
        return occasion.outgrown(_start(tmp_path, snapshot, facts, role=role, metadata=metadata))

    assert left(_facts(tokens)) is None and left(_facts(tokens - 1)) == fact  # it fits; it does not
    # Main's model anywhere is mine, also the one chosen for Main's room and the copy a new room began with; another
    # room's own model says nothing of my window, nor does the start of a wake on a model of its own.
    assert left(_facts(tokens - 1, room_id="7")) == left(_facts(tokens - 1), role="lead") == fact
    assert left(_facts(tokens - 1, room_id="7"), role="lead", copied=True) == fact
    assert left(_facts(tokens - 1, room_id="7"), role="lead", copied=False) is None
    # A wake and a messenger turn think with Main's model until my human gives their role one of its own.
    assert left(_facts(tokens - 1, room_id="9"), role="consciousness") == fact
    monkeypatch.setenv("OUROBOROS_MODEL_CONSCIOUSNESS", "openai/gpt-small")
    assert left(_facts(tokens - 1, room_id="9"), role="consciousness") is None
    # A queued work keeps one more part of the window for itself; a helper and a view that was not read whole say nothing.
    work = replace(snapshot, spec=replace(snapshot.spec, work_room_levels=2))
    unread = replace(snapshot, store_status={"state": "dialogue_unreadable"})
    assert [left(_facts(tokens - 1), given) for given in (work, unread)] == [None, None]
    assert left(_facts(tokens - 1, role="child")) is left(_facts(tokens - 1, mode="nano")) is None  # nor does Nano
    table = tmp_path / "state" / "scheduled_tasks.json"
    table.parent.mkdir(exist_ok=True)
    middle = sorted(row["pos"] for row in snapshot.room["lane1"])[2]
    for position, expected in ((middle, lambda new: {**fact, "since": middle, "at": "then", "tokens": new,
                                                     "before": tokens - new, "room": 1}),
                               (newest, lambda _new: None)):  # whatever stands from before was looked at
        table.write_text(json.dumps({"tasks": [], occasion.LOOK: {"pos": position, "at": "then"}}), encoding="utf-8")
        assert (left(_facts(1)) == occasion.outgrown(_start(tmp_path, snapshot, _facts(1), fork=True))
                == expected(occasion.new_talk(snapshot, position)[0]))
    table.write_text("no table", encoding="utf-8")
    assert left(_facts(1)) is None  # unread: nothing opens and no start fails


def test_each_kind_of_row_is_counted_as_what_it_is():
    """A host row is nobody's talk; a finished work's replies weigh what its closing gist weighs, once, wherever they
    stand, and are as new as the last of them; elsewhere my human's words count and words nobody read do not."""
    here = made.room("1", label="Main")
    gist = {"summary": "The count is done.", "room_id": "1", "address": "a", "ts": "", "pos": 5}
    row = lambda pos, kind, text, **facts: {"address": f"r{pos}", "pos": pos, "kind": kind, "line": text, **facts}  # noqa: E731
    here["lane1"] = [row(1, "human", "my human's words", owner_side=True), row(2, "host", "a notice " * 50),
                     row(3, "ouroboros", "counting " * 50, gist=gist, work_id="w1"),
                     row(9, "ouroboros", "counted " * 50, gist=gist, work_id="w1")]
    away = made.conversation(1, words=3, owner=True), made.conversation(2, words=3)  # the second: people nobody answered
    owners, told = [word["line"] for word in away[0]["rooms"][0]["words"]], {**gist, "summary": "Told elsewhere."}
    away[1]["rooms"][0]["words"].append({**away[1]["rooms"][0]["words"][0], "kind": "ouroboros", "address": "r-told", "id": "told",
                                         "line": "my long reply " * 50, "gist": told, "work_id": "w2", "rank": 1})
    snapshot = replace(made.snapshot(room_facts=here), conversations=list(away))
    assert occasion.new_talk(snapshot, -1)[0] == _price("my human's words", gist["summary"], told["summary"], *owners)
    assert occasion.new_talk(replace(snapshot, conversations=[]), 5) == (_price(gist["summary"]), 9)


def test_the_first_look_says_that_all_of_it_is_new():
    first, later = occasion.opening(LOOK, "t1"), occasion.opening(
        {**LOOK, "since": 3, "at": "2026-12-25T15:30:07+00:00", "before": 2_000_000}, "t1")
    assert "this is the first such work" in first and "from before" not in first
    assert "2,000,000 more stand untold from before" in later and "first such work" not in later
    assert "(2026-12-25T15:30)" in later


def test_the_work_reads_what_my_marks_took_of_the_room_and_nothing_when_i_kept_none(tmp_path):
    """Marks stand whole in every view until I release them, so the work that tidies my memory reads what they weighed at
    the start that opened it, by the price of that start's facts row, whatever I marked since; late reviews are no marks of
    mine. It also reads that my human's standing words stay: a mark on their row brings it to my helpers and reviewers."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.context_view_facts import resident_marks
    from tests import _memory_inventory_shared as shared

    _install(tmp_path)
    store, by = ChronicleStore(tmp_path), {"kind": "task", "task_id": "x"}
    store.mark(by, "Ship on Friday, not before.", shared.MIND, room_id="1")
    snapshot, _text = _view(tmp_path, MAIN_TASK)
    start = _start(tmp_path, snapshot, _facts(1))
    then = resident_marks(tmp_path, start.context_fit_plan)
    store.mark(by, "Marked after that start.", shared.MIND, room_id="1")
    assert resident_marks(tmp_path, start.context_fit_plan)["marks"] == 2
    count, weight = occasion.outgrown(start)["marks"]
    assert (count, weight) == (then["marks"], then["tokens"]) and count == 1 and weight > 0
    late = replace(snapshot, marks=[{**mark, "late_review": True} for mark in snapshot.marks])
    assert occasion.outgrown(_start(tmp_path, late, _facts(1)))["marks"] == [0, 0]
    kept = occasion.opening({**LOOK, "marks": [311, 81_325]}, "t1")
    assert all(said in kept for said in ("311", "81,325", "memory_mark", "standing rules, permissions and limits stay"))
    for look in (LOOK, {**LOOK, "marks": [0, 0]}):  # a trace an earlier body wrote; a start that kept none
        assert "mark" not in occasion.opening(look, "t1")


def test_the_work_reads_what_else_of_mine_stands_whole_and_which_heads_are_the_heaviest(body, monkeypatch):
    """In ten days one note's head grew to 22 thousand tokens and stood whole in 82 works of its room a day; no work about
    my memory saw it, since none of them tells it. The line names the index, the scratchpad and the heaviest heads: only
    notes that stand somewhere, by the size above their first ``## ``. A shelf that cannot be measured costs the work
    this one fact, and an ending that writes no line reads no note."""
    from ouroboros import held_notes, knowledge

    def note(topic, head, claims=("room:1",), below=""):
        metadata = f"claims: [{', '.join(repr(name) for name in claims)}]\n" if claims else ""
        address = knowledge.resolve_knowledge_address(body.root, topic, "global")
        assert knowledge.write_knowledge_note(address, f"---\ntype: note\n{metadata}---\n{head}\n\n## Before\n\n{below}", writer="turn").ok

    for size, topic in enumerate(("small", "work/second", "work/third"), 1):
        note(topic, "Word. " * 100 * size, below="Old. " * 9_000 * (size == 1))
    note("linked", "Word. " * 400, claims=())  # a held head's link holds it
    note("carrier", "See [it](linked.md).")
    note("nowhere", "Word. " * 9_000, claims=())
    assert occasion.open_look(body.root, HIS, {**LOOK, "beside": {"knowledge": 79_180, "scratchpad": 18_447}}) == ""
    text = body.rows()["memory-his-work"]["task"]["text"]
    assert "the index of notes included, 79,180 tokens; my scratchpad 18,447 tokens; heads of notes" in text
    assert "my human's standing words first" in text
    named = text[text.index("the heaviest ") + 13:text.index(". What still guides me")]
    sizes = [_price("Word. " * 100 * words + "\n\n") for words in (4, 3, 2)]  # the text above ``## ``, as the start prices it
    assert named == f"'linked' {sizes[0]:,}, 'work/third' {sizes[1]:,}, 'work/second' {sizes[2]:,}"
    for look in (LOOK, {**LOOK, "beside": {}, "heads": []}):  # a trace an earlier body wrote; nothing beside the talk
        assert "No telling shrinks" not in occasion.opening(look, "t1")

    def unread(_root):
        raise RuntimeError("a note no one can read")
    asked = []
    monkeypatch.setattr(held_notes, "heaviest_heads", lambda root: asked.append(root) or unread(root))
    assert occasion.open_look(body.root, {**HIS, "id": "late"}, LOOK) == "looked_since" and not asked
    body.queue.mutate_scheduled_task("delete", "memory-his-work", reason="told", actor="owner", drive_root=body.root)
    assert occasion.open_look(body.root, {**HIS, "id": "next"}, {**LOOK, "since": LOOK["newest"], "newest": 90}) == "" and asked
    assert "heads of notes" not in body.rows()["memory-next"]["task"]["text"]


def test_an_ending_overtaken_while_it_measures_my_notes_writes_no_second_line(body, monkeypatch):
    from ouroboros import held_notes

    def overtaken(_root):
        monkeypatch.setattr(held_notes, "heaviest_heads", lambda _root: [])
        assert occasion.open_look(body.root, {**HIS, "id": "first"}, LOOK) == ""
        return []
    monkeypatch.setattr(held_notes, "heaviest_heads", overtaken)
    assert occasion.open_look(body.root, {**HIS, "id": "second"}, LOOK) == "looked_since"
    assert list(body.rows()) == ["memory-first"] and body.frontier() == LOOK["newest"]


@pytest.mark.parametrize("outgrew", [True, False])
def test_a_start_keeps_its_own_occasion_for_the_end_of_its_work(tmp_path, monkeypatch, outgrew):
    """The fact is counted on the view a real start captured, when its loop begins, and rides in the work's trace, where a
    later view of the same work does not replace it."""
    from ouroboros import loop
    from ouroboros.context import build_llm_messages
    from ouroboros.loop_model_call import _adopt_view_facts
    from ouroboros.tools.registry import ToolRegistry
    from tests._memory_view_context import world

    env, memory, _rooms = world(tmp_path)
    registry = ToolRegistry(repo_dir=env.repo_dir, drive_root=memory.drive_root)
    ctx = registry._ctx
    messages, _cap = build_llm_messages(env=env, memory=memory, task={**MAIN_TASK, "text": "hi"}, ctx=ctx)
    tokens, newest = occasion.new_talk(ctx.context_fit_plan.core.memory_view, -1)
    monkeypatch.setattr(occasion, "start_room", lambda _facts: 1 if outgrew else tokens)

    def answer(*_a, **_kw):
        monkeypatch.setattr(occasion, "start_room", lambda _facts: tokens if outgrew else 1)
        _adopt_view_facts(ctx, ctx.context_fit_plan, ctx.context_fit_plan.initial_mode)
        return {"role": "assistant", "content": "done"}, 0.0
    monkeypatch.setattr(loop, "call_llm_with_retry", answer)
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", lambda *_a, **_kw: False)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    trace = loop.run_llm_loop(messages=messages, tools=registry, llm=SimpleNamespace(default_model=lambda: "test-model"),
                              drive_logs=memory.drive_root / "logs", emit_progress=lambda *_a, **_kw: None,
                              incoming_messages=queue.Queue(), task_id=MAIN_TASK["id"], drive_root=memory.drive_root)[2]
    assert tokens > 1 and trace["memory_view"] == ctx.memory_view_facts
    parts = dict((ctx.memory_view_facts.get("max_room") or {}).get("parts") or ())
    assert trace.get(occasion.LOOK) == ({"since": -1, "at": "", "newest": newest, "tokens": tokens, "before": 0, "room": 1,
                                         "marks": [0, 0], "beside": {name: parts[name] for name in ("knowledge", "scratchpad")
                                                                     if name in parts}} if outgrew else None)


@pytest.mark.parametrize("trace,drafted,outcome", [({occasion.LOOK: {**LOOK, "marks": [2, 90]}}, 0, "line_written"),
                                                   ({occasion.LOOK: {**LOOK, "since": 7}}, 1, "looked_since"), ({}, 1, None)])
def test_after_a_work_the_line_stands_in_place_of_lights_draft(body, monkeypatch, trace, drafted, outcome):
    from ouroboros import memory_fallback, post_task_synthesis

    drafts = []
    monkeypatch.setattr(memory_fallback, "run_fallback_draft",
                        lambda *a: drafts.append(a) or memory_fallback.FallbackRun("nothing"))
    # A root that worked in a fork of my data writes its line at the root that pays, where the scheduler reads.
    logs, task = body.root / "logs", {**HIS, "metadata": {**HIS["metadata"], "budget_drive_root": str(body.root)}}
    assert post_task_synthesis._run_memory_fallback_draft(
        SimpleNamespace(drive_root=body.root / "fork"), task, None, body.root / "fork" / "logs", trace) == ""
    events = [row for row in map(json.loads, (logs / "events.jsonl").read_text(encoding="utf-8").splitlines())
              if row["type"] == "memory_look"] if (logs / "events.jsonl").exists() else []
    assert (len(drafts), len(body.rows())) == (drafted, 1 - drafted)
    assert [row["outcome"] for row in events] == ([outcome] if outcome else [])
    if outcome == "line_written":  # what my marks took rides from the start to the event and to the work's first words
        assert events[0]["marks"] == [2, 90] and "2 of them took 90 of that room" in next(iter(body.rows().values()))["task"]["text"]
