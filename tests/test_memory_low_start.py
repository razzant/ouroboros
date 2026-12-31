"""One host line in Main per open period of each cause of fresh starts that the window took from my
human's Max (owner A, 07.11.2026, which replaced the line per start of 1B, 29.10; every cause since 22.11.2026, a
period per cause by the coordinator's option C, 22.11.2026).

The start's own Max room decides (``memory_floor.lowered_cause``: memory, what the request itself carries, the route);
the line, without numbers, goes through the terminal outbox under one id per task attempt when its cause has no open
period; a start of the opener's kind (its room and work room) that holds Max closes its periods silently; a delegated
child or nanny, the owner's Low or Nano and an unknown window neither send nor touch the periods.

A window's Nano has its own line (owner, 23.12.2026: nobody who chose Max or Low sits in it unseen), at a start and mid-run
alike, after the first answer in it: ``window_learning.note_nano``. A live call has no such answer and keeps the line of its start.
"""
import json
from types import SimpleNamespace

import pytest

from ouroboros import loop
from ouroboros.context_view_facts import low_start_line
from supervisor import schedule_notes, terminal_delivery as outbox
from tests.test_memory_max_room import _core, _crowded_window, _fact, _start


def _room(cause="crowded", *, window=1_000_000, zero_need=900_000, floor_need=None, levels=1, room_id=None):
    if cause == "route" and floor_need is None:  # the Body Map, core and work room alone exceed this route's window
        floor_need, zero_need = window + 10_000, window + 80_000
    floor_need = zero_need - 70_000 if floor_need is None else floor_need
    return {"cause": cause, "window": window, "allowance": 40_000, "floor_need": floor_need,
            "schemas": zero_need - floor_need, "zero_need": zero_need, "need": zero_need + 150_000, "story": 110_000,
            "unfolded": 60_000, "room": 40_000, "reserve": 65_536, "work": 125_000 * levels, "levels": levels,
            "room_id": room_id, "parts": [["body map", 4_000], ["core", 30_000]]}


def _plan(room, *, role="integrator", model=""):
    facts = {"role": role, **({"max_room": room} if room else {})}
    return SimpleNamespace(projection=lambda _mode: SimpleNamespace(memory_facts=facts), model=model)


@pytest.fixture
def sent(monkeypatch):
    rows = []
    monkeypatch.setattr(outbox, "enqueue_terminal_delivery_outcome",
                        lambda root, event, event_queue=None: rows.append((root, event)) or "queued")
    monkeypatch.setattr(schedule_notes, "owner_chat_id", lambda _root: 7)
    return rows


def test_a_start_memory_lowered_to_low_says_so_without_numbers_or_advice():
    line = low_start_line(_plan(_room()), "low", "rootA")
    assert line == ("Task rootA runs in Low for now, not in your Max: my memory did not fit the window beside the work's "
                    "room even in its shortest tellings. Your setting stays Max.")
    assert not any(char.isdigit() for char in line) and len(line.splitlines()) == 1  # numbers stay in the task's facts
    assert not any(word in line for word in ("may bring", "should", "must", "fold", "episode", "again"))
    # A start that protected words took past the Low frame to Nano is named Nano, never Max (``context_fit``)
    assert low_start_line(_plan(_room()), "nano", "rootA") == (
        "Task rootA runs in Nano for now, not in your Max: my memory did not fit the window beside the work's room even "
        "in its shortest tellings; Low did not fit either. Your setting stays Max.")


def test_what_the_request_carries_and_the_route_send_their_own_lines():
    """Consilium of 22.11.2026 (P6, P7): the opening line goes for every cause, each in its own words, no numbers."""
    request = _room(zero_need=1_100_000, floor_need=950_000)  # the Map fits without the tool schemas, not with them
    assert low_start_line(_plan(request, model="opus"), "low", "rootA") == (  # a period per model: the line names it
        "Task rootA runs in Low for now, not in your Max: even with no memory, what the request itself carries tips "
        "this start over the window on opus. Your setting stays Max.")
    assert "over the window on this route. Your" in low_start_line(_plan(request), "low", "rootA")  # no model named
    assert low_start_line(_plan(_room("route"), model="opus"), "low", "rootA") == (
        "Task rootA runs in Low for now, not in your Max: on opus the window cannot hold my core, the body map and the "
        "rest of this start beside the work's room even with no memory; folding my memory cannot change that. Your "
        "setting stays Max.")
    assert "on this route the window" in low_start_line(_plan(_room("route")), "low", "rootA")  # no model named


@pytest.mark.parametrize("plan", [
    _plan(_room("held")),                              # Max held
    _plan(None),                                       # the owner's Low or Nano, or an unknown window: no Max room
    _plan(_room(), role="child"),                      # a delegated child
    None,
])
def test_every_other_start_gets_no_line(plan):
    assert low_start_line(plan, "low", "t") == ""


def test_a_measured_crowded_start_gets_its_line(monkeypatch):
    core = _core()
    held = _fact(_start(core, 2_000_000, monkeypatch))
    plan = _start(core, _crowded_window(held), monkeypatch)
    assert plan.initial_mode == "low" and _fact(plan)["cause"] == "crowded"
    assert low_start_line(plan, plan.initial_mode, "wake").startswith("Task wake runs in Low for now, not in your Max:")
    assert low_start_line(_start(core, 2_000_000, monkeypatch), "max", "wake") == ""


def test_the_line_goes_through_the_outbox_once_per_low_period(tmp_path, sent):
    """Low, Low: one line; Max closes the period silently; Low again: a new line. A delegated child or nanny, the
    owner's Low or Nano, an unknown window and a held room in a lower mode send nothing and leave the periods as they
    are, open or closed."""
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive",
                          task_attempt=None)
    bit = tmp_path.resolve() / "state" / "low_start_episode.json"

    def start(task, room, mode="low", **plan):
        loop._note_low_start(ctx, _plan(room, **plan), mode, task, None)
        return json.loads(bit.read_text(encoding="utf-8")) if bit.exists() else None

    assert start("rootA", _room())["memory"]["task"] == "rootA"
    [(root, event)] = sent
    assert root == tmp_path.resolve() and event["chat_id"] == 7 and event["task_id"] == ""
    assert event["role"] == "system" and event["system_type"] == "low_start_notice" and event["type"] == "send_message"
    assert event["delivery_id"] == "low_start:rootA:1" and event["text"].startswith("Task rootA runs in Low for now")
    opened = start("rootB", _room())
    assert opened["memory"]["task"] == "rootA" and len(sent) == 1  # Low holds: no second line
    for task, room, mode, plan in (("kid", _room(), "low", {"role": "child"}), ("nan", _room("held"), "max", {"role": "nanny"}),
                                   ("ownerlow", None, "low", {}),
                                   ("voice", _room("held"), "low", {})):  # a held room whose envelope fit lower (Astra 8)
        assert start(task, room, mode, **plan) == opened and len(sent) == 1  # untouched, open
    assert start("rootC", _room("held"), "max") == {} and len(sent) == 1  # Max held: closed, no return line
    for task, room, mode, plan in (("kid", _room(), "low", {"role": "child"}), ("ownerlow", None, "low", {})):
        assert start(task, room, mode, **plan) == {} and len(sent) == 1  # untouched, closed
    assert start("rootD", _room())["memory"]["task"] == "rootD"
    assert [event["delivery_id"] for _root, event in sent] == ["low_start:rootA:1", "low_start:rootD:1"]


def test_a_max_held_only_because_a_read_failed_closes_no_period(tmp_path, sent):
    """A view whose conversations could not be read is short: it fits Max and proves no room for the next start."""
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive",
                          task_attempt=None)
    for task, room, active in (("rootA", _room(), True), ("rootB", _room("held"), False), ("rootC", _room(), True),
                               ("rootD", _room("held"), True), ("rootE", _room(), True)):
        plan = _plan(room)
        plan.core = SimpleNamespace(memory_view=SimpleNamespace(active=active))
        loop._note_low_start(ctx, plan, "max" if room["cause"] == "held" else "low", task, None)
    assert [event["delivery_id"] for _root, event in sent] == ["low_start:rootA:1", "low_start:rootE:1"]


def test_only_a_start_with_the_opening_work_room_that_holds_max_closes_the_period(tmp_path, sent):
    """Opus RV1 F2: a root keeps two eighths of its window for work, a chat turn or wake one. Memory in the band
    between lets a turn hold Max where a root cannot; that proves no room for the next root, so the period stays open
    and the next root's Low adds no line. A root that holds Max closes it, and a turn's own period closes on a turn."""
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive",
                          task_attempt=None)
    starts = (("rootA", "crowded", 2), ("turnA", "held", 1), ("rootB", "crowded", 2),  # a turn's Max: still open
              ("rootC", "held", 2), ("rootD", "crowded", 2),  # a root held Max: the next Low is a new period
              ("rootE", "held", 2), ("turnB", "crowded", 1),  # a chat turn opens its own period
              ("turnC", "held", 1), ("turnD", "crowded", 1))  # and a chat turn's Max closes it
    for task, cause, levels in starts:
        loop._note_low_start(ctx, _plan(_room(cause, levels=levels)), "max" if cause == "held" else "low", task, None)
    assert [event["delivery_id"] for _root, event in sent] == [
        "low_start:rootA:1", "low_start:rootD:1", "low_start:turnB:1", "low_start:turnD:1"]
    bit = json.loads((tmp_path.resolve() / "state" / "low_start_episode.json").read_text(encoding="utf-8"))
    assert (bit["memory"]["task"], bit["memory"]["levels"]) == ("turnD", 1)


def test_each_cause_has_its_own_period_closed_by_a_held_start_of_its_openers_room_and_work_room(tmp_path, sent):
    """The coordinator's option C, 22.11.2026: one period per cause, ``memory`` for the installation and
    ``request:<model>`` and ``route:<model>`` per model. A route start never silences the memory line and a second start
    of an open cause is silent. Fable's seat (22.11): a Max held in another room, or beside another work room, closes
    nothing; one of the opener's room and work room closes its periods silently, the others stay open, and the next
    start of that cause sends its line again. The single episode written before periods silences no first line."""
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive",
                          task_attempt=None)
    bit = tmp_path.resolve() / "state" / "low_start_episode.json"
    bit.parent.mkdir(parents=True)
    bit.write_text(json.dumps({"since": "2026-11-21T10:00:00+00:00", "task": "old", "levels": 1}), encoding="utf-8")
    request = {"zero_need": 1_100_000, "floor_need": 950_000}  # the Map fits without the tool schemas, not with them
    starts = (("rootA", "crowded", 1, "1", "", {}),  # the old episode holds no period: the memory line
              ("rootB", "route", 1, "1", "opus", {}),  # the open memory period never silences the route line
              ("rootC", "crowded", 1, "1", "", {}), ("rootD", "route", 1, "1", "opus", {}),  # both open: silent
              ("rootE", "route", 1, "nova", "glm", {}),  # another model's route: its own period, in another room
              ("rootF", "crowded", 1, "1", "opus", request),  # what the request carries: its own period
              ("turnG", "held", 1, "3", "", {}), ("rootH", "held", 2, "1", "", {}),  # another room or work room
              ("rootI", "crowded", 1, "1", "", {}),  # memory still open: silent
              ("rootJ", "held", 1, "1", "", {}),  # the opener's room and work room: closed silently, nova's stays
              ("rootK", "crowded", 1, "1", "", {}), ("rootL", "route", 1, "1", "glm", {}))  # a new line; glm still open
    for task, cause, levels, room, model, numbers in starts:
        plan = _plan(_room(cause, levels=levels, room_id=room, **numbers), model=model)
        loop._note_low_start(ctx, plan, "max" if cause == "held" else "low", task, None)
    assert [event["delivery_id"] for _root, event in sent] == [
        "low_start:rootA:1", "low_start:rootB:1", "low_start:rootE:1", "low_start:rootF:1", "low_start:rootK:1"]
    assert "on opus the window cannot hold" in sent[1][1]["text"] and "what the request itself" in sent[3][1]["text"]
    periods = json.loads(bit.read_text(encoding="utf-8"))
    assert sorted(periods) == ["memory", "route:glm"]
    assert [(periods[key]["task"], periods[key]["room"]) for key in ("memory", "route:glm")] == [("rootK", "1"), ("rootE", "nova")]


def test_a_refused_start_with_no_known_window_opens_a_period_its_room_can_close(tmp_path, monkeypatch, sent):
    """A first send refused on a route with no known window starts in Low with no Max room to read. Its period
    (``refusal:<model>``) records the room of its receipt and the work room of its captured view, so the next start
    that holds Max there with that work room closes it, and one in another room or beside another work room does
    not. Recorded with no room, as before, nothing could ever close it and the model's later refusals said nothing."""
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive",
                          task_attempt=None)
    bit = tmp_path.resolve() / "state" / "low_start_episode.json"
    core = _core()  # a root's capture: two eighths of its window for work
    real = _start(core, 2_000_000, monkeypatch).projection("max").memory_facts
    assert real["room_id"] == real["max_room"]["room_id"] and real["max_room"]["levels"] == 2  # the receipt's own room

    def refused(task, room_id="1"):
        facts = {"role": "integrator", "first_contact_preference": "maps", "room_id": room_id}  # no Max room
        plan = SimpleNamespace(projection=lambda _mode: SimpleNamespace(memory_facts=facts), model="m", core=core)
        loop._note_low_start(ctx, plan, "low", task, None)
        return json.loads(bit.read_text(encoding="utf-8"))

    def held(task, room_id, levels):
        loop._note_low_start(ctx, _plan(_room("held", levels=levels, room_id=room_id)), "max", task, None)
        return json.loads(bit.read_text(encoding="utf-8"))

    opened = refused("rootA")
    assert (opened["refusal:m"]["room"], opened["refusal:m"]["levels"], opened["refusal:m"]["task"]) == ("1", 2, "rootA")
    assert refused("rootB") == opened and len(sent) == 1  # open: no second line
    assert held("turnC", "1", 1) == opened and held("rootD", "nova", 2) == opened  # another work room, another room
    assert held("rootE", "1", 2) == {}  # the opener's room and work room hold Max: closed silently
    assert refused("rootF")["refusal:m"]["task"] == "rootF"
    assert [event["delivery_id"] for _root, event in sent] == ["low_start:rootA:1", "low_start:rootF:1"]


def test_a_failing_outbox_never_fails_the_start_and_keeps_the_episode_closed(tmp_path, monkeypatch, sent):
    queued = {"outcome": "unavailable"}
    monkeypatch.setattr(outbox, "enqueue_terminal_delivery_outcome", lambda root, event, event_queue=None: (
        sent.append((root, event)) or queued["outcome"]))
    ctx = SimpleNamespace(task_metadata={}, drive_root=tmp_path)
    loop._note_low_start(ctx, _plan(_room()), "low", "t", None)  # the queue refused the line: nothing is open
    monkeypatch.setattr(outbox, "enqueue_terminal_delivery_outcome",
                        lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("store busy")))
    loop._note_low_start(ctx, _plan(_room()), "low", "t", None)  # a raising outbox fails no start either
    monkeypatch.setattr(outbox, "enqueue_terminal_delivery_outcome", lambda root, event, event_queue=None: (
        sent.append((root, event)) or "queued"))
    loop._note_low_start(ctx, _plan(_room()), "low", "u", None)
    loop._note_low_start(ctx, _plan(_room()), "low", "v", None)
    assert [event["delivery_id"] for _root, event in sent] == ["low_start:t:1", "low_start:u:1"]


# --- a window's Nano ----------------------------------------------------------------------------------------------

def _answered(root, mode="nano", *, preferred="max", model="opus", room="1", task="rootA", role="integrator", long=False,
              slot=None, core=True, at=1, window=300_000):
    """One answered request of a work on ``model``, as the round hands it over."""
    from ouroboros.window_learning import note_nano

    plan = SimpleNamespace(core=object() if core else None, preferred_mode=preferred, model=model, low_start=long,
                           window_record=None, window_tokens=window,
                           projection=lambda _mode: SimpleNamespace(memory_facts={"role": role, "room_id": room}))
    slot = slot or SimpleNamespace(task_metadata={"budget_drive_root": str(root)}, drive_root=root / "drive", task_attempt=None)
    note_nano(SimpleNamespace(context_fit_plan=plan, tools=SimpleNamespace(_ctx=slot), active_context_mode=mode, task_id=task,
                              round_idx=at, event_queue=None))
    return slot


@pytest.mark.parametrize("preferred", ["max", "low"])
@pytest.mark.parametrize("window,long,why", [
    (300_000, False, "by the counts so far what it starts with, your message included, leaves no room for the work there"),
    (300_000, True, "by the counts so far the work itself is too long for that"), (0, True, "how large that window is could not be read yet")])
def test_a_work_a_window_keeps_in_nano_says_why_and_what_ends_it(tmp_path, sent, preferred, window, long, why):
    """For a chosen Max and a chosen Low, with the model and its window named, as the count it is, or that nobody knows it; the
    notice carries the same line as one translatable template with its closed mode names."""
    from ouroboros.host_notice import context_mode_term

    chosen = preferred.capitalize()
    _answered(tmp_path, preferred=preferred, long=long, window=window)
    [(root, event)] = sent
    assert event["text"] == (f"Task rootA runs in Nano, the reduced form, until the window of opus{' (300,000 tokens)' if window else ''} or a "
                             f"wider one holds it in Low: {why}. Your setting stays {chosen}.")
    notice = event["progress_meta"]["notice"]
    assert notice["template"].format_map(notice["values"]) == event["text"] and notice["code"] == "window_nano"
    assert notice["terms"] == {"nano": context_mode_term("nano"), "low": context_mode_term("low"), "chosen": context_mode_term(preferred)}
    assert root == tmp_path.resolve() and (event["chat_id"], event["role"], event["system_type"]) == (7, "system", "low_start_notice")


def test_the_nano_line_goes_once_a_period_beside_an_open_low_period(tmp_path, sent):
    """The second work and the second request of a period add nothing; an open Low period silences neither line. An answer
    above Nano on the same model closes the period without a word, so a later Nano speaks again; another model has its own.
    A delegated focus, a Nano my human chose and a plan without a captured core send nothing and close nothing."""
    ctx = SimpleNamespace(task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive", task_attempt=None)
    bit = tmp_path.resolve() / "state" / "low_start_episode.json"
    periods = lambda: set(json.loads(bit.read_text(encoding="utf-8"))) if bit.exists() else None
    loop._note_low_start(ctx, _plan(_room(room_id="5")), "low", "rootL", None)
    slot = _answered(tmp_path)
    assert periods() == {"memory", "nano:opus:7"} and len(sent) == 2
    _answered(tmp_path, slot=slot), _answered(tmp_path, task="rootB")
    for silent in ({"role": "child"}, {"role": "nanny"}, {"preferred": "nano"}, {"core": False}):
        _answered(tmp_path, model="other", task="quiet", **silent), _answered(tmp_path, mode="low", **silent)
    assert periods() == {"memory", "nano:opus:7"} and len(sent) == 2
    _answered(tmp_path, mode="low", model="wide")
    for room in ("1", None):
        loop._note_low_start(ctx, _plan(_room("held", room_id=room), model="wide"), "max", "wake", None)
    assert "nano:opus:7" in periods()  # another model proves nothing of this window, nor does a start that holds Max on it
    _answered(tmp_path, mode="low", slot=slot)
    assert periods() == {"memory"} and len(sent) == 2
    _answered(tmp_path, slot=slot, at=9)  # a later period of the same work: another id, which the outbox does not take for a replay
    _answered(tmp_path, model="small")
    assert [event["delivery_id"] for _root, event in sent] == [
        "low_start:rootL:1", "nano:opus:rootA:1:1", "nano:opus:rootA:1:9", "nano:small:rootA:1:1"]
    assert all(event["task_id"] == "" for _root, event in sent)


def test_works_of_one_chat_share_the_period_and_none_is_lost_or_told_twice(tmp_path, sent, monkeypatch):
    """The shared file alone opens and closes it. An answer above Nano closes it for a work that never left Low too, so the
    next work's fall is told; a work told of its own stretch is not told again after that. A line nobody queued goes after the
    next answer."""
    low = _answered(tmp_path, mode="low", task="rootLow")
    long = _answered(tmp_path, task="rootA")
    _answered(tmp_path, mode="low", task="rootLow", slot=low, at=2), _answered(tmp_path, task="rootA", slot=long, at=2)
    _answered(tmp_path, task="rootB")
    monkeypatch.setattr(outbox, "enqueue_terminal_delivery_outcome", lambda *_args, **_kw: outbox.ENQUEUE_UNAVAILABLE)
    lost = _answered(tmp_path, model="small", task="rootC")
    monkeypatch.setattr(outbox, "enqueue_terminal_delivery_outcome", lambda root, event, **_kw: sent.append((root, event)) or "queued")
    _answered(tmp_path, model="small", task="rootC", slot=lost, at=2)
    assert [event["delivery_id"] for _root, event in sent] == ["nano:opus:rootA:1:1", "nano:opus:rootB:1:1", "nano:small:rootC:1:2"]


@pytest.mark.parametrize("room,told", [("my Main", 1), ("my own messenger", 42_000), ("another person's messenger", 7), ("no room", 7),
                                       ("a Project", "its room"), ("my Main, then moved to a Project", "its room")])
def test_the_nano_line_goes_where_the_work_lives_now_and_never_to_another_person(tmp_path, sent, monkeypatch, room, told):
    """The real registry, bindings and resolver. A messenger's chats share the numbers of Projects' rooms, so only a registered
    Project and the chat bound as his own are my human's; everything else goes to his primary chat (7 here)."""
    from ouroboros.contracts.chat_id_policy import is_project_chat_id
    from ouroboros.projects_registry import bind_task_to_project, create_project
    from supervisor import state

    monkeypatch.setattr(state, "control_in_copy", lambda _path, key: (True, 42_000 if key == "owner_external_chat_id" else None))
    home = create_project(tmp_path, "beta")["chat_id"]
    chat = {"my own messenger": 42_000, "another person's messenger": 55_555, "no room": None, "a Project": home}.get(room, 1)
    assert is_project_chat_id(55_555)
    slot = SimpleNamespace(task_id="rootA", task_metadata={"budget_drive_root": str(tmp_path)}, drive_root=tmp_path / "drive",
                           task_attempt=None, current_chat_id=chat)
    if "moved" in room:
        bind_task_to_project(tmp_path, "rootA", "beta", origin={"absent": "post_hoc_unresolved"})
    _answered(tmp_path, slot=slot, room=str(chat or 1))
    assert [event["chat_id"] for _root, event in sent] == [home if told == "its room" else told]
