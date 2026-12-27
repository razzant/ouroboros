"""In a small window the texts of my tools step aside before my own telling does; in every other they stay whole."""
import contextlib
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from ouroboros import context, context_fit as cf, held_notes, owner_wait, start_frames as frames
from ouroboros.context_measurement import MinimumViewUnfit
from ouroboros.tool_connections import builtin_entries, builtin_entry
from ouroboros.tool_policy import initial_tool_schemas
from ouroboros.tools.registry import ToolContext, ToolRegistry
from tests import _memory_scale_fixture as scale, _memory_view_synthetic as syn

ROUTE = {"provider": "fixture", "model": "fixture"}
TASK = {"id": "scale-fit", "chat_id": 1, "_is_direct_chat": True}


def month(*, told=True, pages=60, rows=120, chars=600):
    """A busy conversation of my human and me beside my story; ``told``: each page opens with my own telling of it."""
    lane = [syn.spoken(i, "ouroboros" if i % 2 else "human", chars) for i in range(rows)]
    for row in lane[::2]:
        row.update(owner_side=True, carried=False)
    story = syn.placed_pages(pages, 3_000) if told else syn.pages(pages, 3_000)
    return syn.snapshot(room_facts=syn.room("1", lane1=lane, lane2=20), story=story)


@pytest.fixture
def registry(tmp_path):
    (tmp_path / "repo").mkdir()
    reg = ToolRegistry(repo_dir=tmp_path / "repo", drive_root=tmp_path)
    reg.set_context(ToolContext(repo_dir=tmp_path / "repo", drive_root=tmp_path))
    return reg


def start(registry, monkeypatch, window, snap, *, rule=True, mode="max", tools=None, asked=None, core=None, **kw):
    """One start of the product's builder with the real tool texts; ``rule=False``: the ordinary frame alone."""
    monkeypatch.setattr(cf, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    evidence = SimpleNamespace(window_tokens=window, status="confirmed" if window else "unknown", stale=False, route_fp="",
                               source="fixture", response_limit={}, route_facts={})

    def route(*_a, **_kw):
        if asked is not None:
            asked.append(window)
        return ROUTE, evidence

    core = core or replace(scale.core(registry._ctx.drive_root, snap), connections=context._connections(registry, TASK))
    tools = initial_tool_schemas(registry, context_mode="max") if tools is None else tools
    return cf.build_context_fit_plan(SimpleNamespace(drive_root=registry._ctx.drive_root), core, TASK, preferred_mode=mode,
                                     tool_schemas=tools, tool_registry=registry if rule else None, route_resolver=route, **kw)


def view(plan):
    return json.dumps(plan.messages_for(plan.initial_mode), ensure_ascii=False)


def sent_names(plan):
    return set(plan.start_schema_names(plan.initial_mode))


def told_pages(plan):
    """How many pages of my story stand in the view by my own telling or whole."""
    from ouroboros import memory_floor as floor

    level = floor.kept_level(plan.core.memory_view, plan.projection(plan.initial_mode).memory_facts)
    return len(plan.core.memory_view.story) - len(set(dict(level.addressed).get("F5", ())))


def test_a_window_just_above_nanos_keeps_my_tellings_as_nanos_does(registry, monkeypatch):
    """The scene this rule came from: at 160,000 a month stood whole, at 170,000, with four times the tool texts and an
    eight times larger reply, a quarter of it. One token above the last Nano start my tellings stay, and what the tools
    gave up stays a call away."""
    snap = month(pages=40, rows=80)
    lo, hi = 150_000, 260_000
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (mid + 1, hi) if start(registry, monkeypatch, mid, snap, rule=False).initial_mode == "nano" else (lo, mid)
    below, above = (start(registry, monkeypatch, window, snap) for window in (hi - 1, hi))
    ordinary = start(registry, monkeypatch, hi, snap, rule=False)
    assert below.initial_mode == "nano" and below.tool_frame == "" and frames.tellings_stand(below)
    assert above.initial_mode in ("low", "max") and above.tool_frame and frames.tellings_stand(above)
    assert told_pages(above) == 40 and not frames.tellings_stand(ordinary) and told_pages(ordinary) < 40
    sent = [s for s in initial_tool_schemas(registry, context_mode="max") if s["function"]["name"] in sent_names(above)]
    assert above.projected_tokens_with_tools(above.initial_mode, sent) + 65_536 <= hi  # my reply's room does not pay
    names = {schema["function"]["name"] for schema in registry.schemas()}
    assert {"call_tool", "enable_tools", "list_available_tools"} <= sent_names(above) < sent_names(ordinary)
    assert all(name in above.core.connections[0] for name in names - sent_names(above))


def test_the_schemas_leave_first_and_every_description_stays(registry, monkeypatch):
    """Where the schemas alone make the room, each tool that lost its own stands in the map with its whole description,
    the task's own list is chosen the same way again, and the route is asked once."""
    asked, snap = [], month()
    plan = start(registry, monkeypatch, 220_000, snap, asked=asked)
    ordinary = start(registry, monkeypatch, 220_000, snap, rule=False)
    assert plan.tool_frame == "syntax" and frames.tellings_stand(plan) and not frames.tellings_stand(ordinary)
    assert plan.initial_mode == "max" and asked == [220_000]
    described = {schema["function"]["name"]: schema["function"]["description"] for schema in registry.schemas()}
    left = sent_names(ordinary) - sent_names(plan)
    shown = set(builtin_entries(plan.core.connections[0]))
    assert left and {builtin_entry(name, described[name]).split("\n")[0] for name in left} <= shown
    assert all(json.dumps(builtin_entry(name, described[name]), ensure_ascii=False)[1:-1] in view(plan) for name in left)
    registry._ctx.context_fit_plan = plan
    for mode in (plan.initial_mode, "nano", "low", "max"):  # a task that falls to Nano and leaves it gets the same list back
        chosen = {s["function"]["name"] for s in initial_tool_schemas(registry, context_mode=mode)}
        assert chosen == sent_names(plan) if mode != "nano" else chosen <= sent_names(plan)


@pytest.mark.parametrize("window,snap", [
    (240_000, dict()), (1_000_000, dict()), (1_000_000, dict(told=False)),
    (340_000, dict(rows=700, chars=1_900)), (None, dict()), (100_000, dict())],
    ids=["small, my tellings fit", "a million", "a million, untold", "crowded, but wider than Low's goal", "unknown", "nano"])
def test_every_other_start_is_the_ordinary_one_byte_for_byte(registry, monkeypatch, window, snap):
    """My human's choice for a wide window holds also where it is crowded: one tool set, whole descriptions."""
    ordinary = start(registry, monkeypatch, window, month(**snap), rule=False)
    monkeypatch.setattr(cf, "framed", lambda *_a: pytest.fail("no lighter frame is tried here"))
    plan = start(registry, monkeypatch, window, month(**snap))
    assert plan.tool_frame == "" and plan.initial_mode == ordinary.initial_mode and view(plan) == view(ordinary)
    assert sent_names(plan) == sent_names(ordinary)
    if snap.get("rows"):
        assert not frames.tellings_stand(plan) and not frames.small_window(plan)


def test_a_month_no_frame_can_hold_takes_the_lightest_and_never_the_manuals_back(registry, monkeypatch):
    """Where not even the lightest start holds my tellings it still leaves the most of my story and of my human's words.
    A rule that then went back to the ordinary start, or stopped at a frame that keeps his words alone, would answer one
    message more with all the manuals and a story of one line."""
    from ouroboros import memory_floor as floor

    def lost(plan, step):
        level = floor.kept_level(plan.core.memory_view, plan.projection(plan.initial_mode).memory_facts)
        return len(dict(level.addressed).get(step, ()))

    for rows in (120, 800):  # a little and far too much of what I have not told
        kept, ordinary = (start(registry, monkeypatch, 190_000, month(told=False, rows=rows), rule=rule) for rule in (True, False))
        assert kept.tool_frame == "names" and not frames.tellings_stand(kept) and lost(kept, "F7") < lost(ordinary, "F7")
    shown = []
    for window in range(180_000, 340_000, 10_000):  # the wider the window, the more of the tools: never the other way
        plan = start(registry, monkeypatch, window, month(rows=300))
        shown.append(-1 if plan.initial_mode == "nano" else len(frames.TOOL_FRAMES) - ("", *frames.TOOL_FRAMES).index(plan.tool_frame))
    assert shown == sorted(shown) and {0, 1, 2} <= set(shown)
    shown = []
    for rows in range(40, 641, 60):  # and one window, the more of what I have not told: the same way
        plan = start(registry, monkeypatch, 220_000, month(rows=rows))
        shown.append(("", *frames.TOOL_FRAMES).index(plan.tool_frame))
    assert shown == sorted(shown) and shown[0] < shown[-1] == 2


def test_the_lightest_start_keeps_the_rule_that_lets_my_telling_stand_by_its_first_sentence(registry, monkeypatch):
    """What I tell where only names stand must be shown by its first sentence later (``chronicle_lead``), or the month
    never counts as told and the texts of the tools never come back."""
    from ouroboros.chronicle_lead import LEAD_RULE

    plan = start(registry, monkeypatch, 190_000, month(told=False))
    entries = builtin_entries(plan.core.connections[0])
    assert plan.tool_frame == "names" and len(entries) == 1 and entries[0].startswith(builtin_entry("chronicle_write", LEAD_RULE))
    assert "chronicle_write" not in sent_names(plan) and "This window is small" in plan.core.connections[0]
    assert not builtin_entries(plan.core.connections[1]) and "This window is small" not in plan.core.connections[1]


def test_the_map_by_names_leads_to_one_description_not_to_the_whole_catalog(registry, monkeypatch):
    """The texts that stepped aside for my memory would come back whole with one look at the built-in namespace, so the
    map names the door that brings a single one, and that door keeps its word."""
    from ouroboros.tools.tool_discovery import enable_tools, list_available_tools

    plan = start(registry, monkeypatch, 190_000, month(told=False))
    sent = [s for s in initial_tool_schemas(registry, context_mode="max") if s["function"]["name"] in sent_names(plan)]
    whole = next(s["function"]["description"] for s in registry.schemas() if s["function"]["name"] == "web_search")
    one = enable_tools(registry, registry._ctx, "web_search", sent, gateway=True)
    every = list_available_tools(registry, registry._ctx, sent, "builtin")
    assert 'enable_tools("<tool>") brings one tool\'s whole description back' in plan.core.connections[0]
    assert "web_search" not in sent_names(plan) and whole in str(one) and len(str(one)) * 10 < len(every)


def test_a_trial_that_the_window_refuses_or_takes_to_nano_never_replaces_a_start_that_fits(registry, monkeypatch):
    plan = start(registry, monkeypatch, 220_000, month(), rule=False)
    tools = initial_tool_schemas(registry, context_mode="max")

    def refused(frame):
        if frame == "syntax":
            raise MinimumViewUnfit("low", fixed_tokens=1, memory_tokens=1, reserve_tokens=1, window_tokens=1, ratio=1.0)
        return replace(plan, initial_mode="nano")

    assert not frames.tellings_stand(plan) and frames.lighter_start(plan, tools, registry, refused) is plan


@pytest.mark.parametrize("who", ["helper", "a call", "no call_tool", "call_tool in view but forbidden", "nano chosen"])
def test_who_has_no_tool_texts_to_give_up_keeps_its_start(registry, monkeypatch, who):
    """A helper has the map by names, a call loads its own schemas, and without ``call_tool`` a schema is the only door."""
    monkeypatch.setattr(cf, "framed", lambda *_a: pytest.fail("no lighter frame is tried here"))
    tools = initial_tool_schemas(registry, context_mode="max")
    kw = {"a call": dict(nano_base=("finish_task",)), "nano chosen": dict(mode="nano"),
          "no call_tool": dict(tools=[s for s in tools if s["function"]["name"] != "call_tool"])}.get(who, {})
    core = None
    if who == "call_tool in view but forbidden":  # as a wake's list: one shared request, its contract checked at the call
        ordinary = registry.callable_rows
        monkeypatch.setattr(registry, "callable_rows", lambda space="": [r for r in ordinary(space) if r["name"] != "call_tool"])
    if who == "helper":
        core = replace(scale.core(registry._ctx.drive_root, month()), delegated_focus=True,
                       connections=context._connections(registry, TASK))
    assert start(registry, monkeypatch, 190_000, month(), core=core, **kw).tool_frame == ""


def test_names_need_the_reader_of_their_descriptions(registry, monkeypatch):
    """Without ``list_available_tools`` a map by names would hide what the tools do; the short list still leaves."""
    ordinary = registry.callable_rows
    monkeypatch.setattr(registry, "callable_rows", lambda space="": [r for r in ordinary(space) if r["name"] != "list_available_tools"])
    assert start(registry, monkeypatch, 190_000, month(told=False)).tool_frame == "syntax"


def test_every_trial_fits_the_window_the_first_start_read(registry, monkeypatch):
    """Another work's answer can move what is known of a window between two builds: the trials would not be comparable."""
    read = []
    real = cf.route_window
    monkeypatch.setattr(cf, "route_window", lambda *a, **kw: read.append(1) or real(*a, **kw))
    assert start(registry, monkeypatch, 190_000, month(told=False)).tool_frame == "names" and len(read) == 1


def test_a_start_with_its_trials_writes_each_host_section_once(registry, monkeypatch):
    """Every walk takes the same host sections behind their readers, and each write locked and opened the task's store
    anew: more than half of what a trial cost. The view is the same as with a write in every walk, a write that failed is
    tried again by the next walk, and the next start writes its own."""
    from ouroboros import artifacts

    written, real, broken = [], artifacts.store_actor_source_bytes, []

    def store(*args, **kw):
        written.append((kw["source_id"], kw["data"]))
        if broken:
            raise broken.pop()
        return real(*args, **kw)

    monkeypatch.setattr(artifacts, "store_actor_source_bytes", store)
    snap = month(told=False)
    plan = start(registry, monkeypatch, 190_000, snap)
    once = sorted(written)
    assert plan.tool_frame == "names" and once and len(set(once)) == len(once)
    assert view(start(registry, monkeypatch, 190_000, snap)) == view(plan) and sorted(written) == sorted(once * 2)
    del written[:]
    broken.append(OSError("the store is busy"))
    assert view(start(registry, monkeypatch, 190_000, snap)) == view(plan)
    assert written.count(written[0]) == 2 and set(written) == set(once)
    del written[:]
    monkeypatch.setattr(cf, "retained_once", contextlib.nullcontext)
    assert view(start(registry, monkeypatch, 190_000, snap)) == view(plan) and len(written) > len(once)


def test_a_work_that_comes_back_keeps_the_frame_it_was_saved_with(registry, monkeypatch):
    """Its saved list and the map that describes the rest return together, whatever window it comes back to; it is not
    judged again. A saved ordinary start stays ordinary where a fresh one would be lighter."""
    snap, tools = month(), initial_tool_schemas(registry, context_mode="max")
    first = start(registry, monkeypatch, 220_000, snap)
    ctx = registry._ctx
    for plan, window in ((first, 1_000_000), (start(registry, monkeypatch, 220_000, snap, rule=False), 220_000)):
        ctx.context_fit_plan = plan
        chosen = initial_tool_schemas(registry, context_mode="max")
        state = json.loads(json.dumps(owner_wait.continuation_state(
            ctx, plan.messages_for(plan.initial_mode), {}, {}, 2, chosen, set()), default=str))
        back = replace(scale.core(registry._ctx.drive_root, snap), connections=context._connections(registry, TASK),
                       held_note_resume=held_notes.restored_capture(state))
        restored = start(registry, monkeypatch, window, snap, core=back, tools=tools)
        assert restored.tool_frame == plan.tool_frame and restored.core.connections == plan.core.connections
        assert sent_names(restored) == {s["function"]["name"] for s in chosen}
    back = replace(back, held_note_resume={**back.held_note_resume, "tool_frame": "a frame of a later version"})
    assert start(registry, monkeypatch, 220_000, snap, core=back, tools=tools).tool_frame == ""


def test_my_humans_pins_keep_their_schemas_in_a_light_start(registry, monkeypatch):
    monkeypatch.setenv("OUROBOROS_STANDING_TOOLS", "plan_task")
    plan = start(registry, monkeypatch, 220_000, month())
    assert plan.tool_frame and "plan_task" in sent_names(plan)
    assert not any(line.startswith("- plan_task") for line in builtin_entries(plan.core.connections[0]))
