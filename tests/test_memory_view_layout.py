"""Where the memory view sits in a request, and what each block's bytes depend on.

A built request holds common governance (A', marked: the core and the one resident Body Map), the handbook a task's
own contract requires (D, marked; ``context_requires_development``, no binding or subject preloads it),
identity with my story (B, marked), then knowledge, my rooms, WORLD and the runtime
facts (C, unmarked). B depends only on the chronicle, identity, the deep review and the
catalog: the same bytes for Main, a Project's root and a wake; each actor's identity reader rides C. Knowledge
edits change only C; a new page changes B and never A' or D. Anthropic keeps the message seal and gives a spare
slot to C before schemas. Codex and direct OpenAI keep all stable items and C as one notice (their cache is
read only inside the leading system group, by prefix: measured 2026-10-03); the view fact of
the first send reaches the cap info, the task context, one event and the trace.
Between two works on one memory, mode, authority, catalogue and route, a clock, a restart, the queue, money, review
records, route health, registration order, the actor's drive, the assignment's size, the calendar between framed starts
or a failed MCP listing moves no schema, A', D, B section or their order; an open leak is a strict xfail on its tracker
item, holding while every moved label is one it excuses. A new page keeps B's declared head and moves only the story.
Fixture: ``tests._memory_inventory_shared`` (three rooms besides Main, legacy memory).
"""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import pathlib
import re
import queue
import sys

import pytest

from tests._memory_view_context import blocks, section, world
from tests.test_doc_context import foreign_tree  # a bound tree body_fact proves foreign

MAIN = {"id": "tmain", "chat_id": 1}
# The task's own direct requirement of the whole handbook: the only thing that adds D (owner 1.11.2026, 25.11.2026).
REQUIRED = {"task_contract": {"context_requires_development": True}}
WAKE = {"id": "wake", "chat_id": 1, "_is_direct_chat": True,
        "metadata": {"initiator": "consciousness", "usage_category": "consciousness"}}


def test_note_labels_and_aggregate_keep_readers_and_do_not_change_other_rooms():
    from ouroboros import memory_view as mv, memory_floor as mf
    from tests.test_memory_view_floor import note_snapshot
    snap = note_snapshot()
    snap.room['notes'][1]['text'] = 'A long first sentence ' * 30 + '.\nSecond sentence stays in the source.'
    snap.room['notes'][2].update(role='child', date='2026-09-03')
    level = mf.level_with(snap, mv.FULL_VIEW, ['F8:' + note['id'] for note in snap.room['notes']])
    rendered = mv.render_room(snap, level)
    first = snap.room['notes'][0]
    assert (f"note {first['id']} by root on 2026-09-02: Label 0. (record opening, no lead); memory_read(node_id='{first['id']}')") in rendered
    long_line = mv._note_pointer(snap.room['notes'][1])
    label = long_line.split(': ', 1)[1].split('; memory_read')[0]
    assert label.startswith(snap.room['notes'][1]['text'].split('\n')[0]) and '\n' not in long_line
    assert 'Second sentence' not in label
    aggregate = mf.level_with(snap, level, ['F8a:1'])
    text = mv.render_room(snap, aggregate)
    assert '6 notes not yet sealed, 2026-09-02 → 2026-09-03, by child, root; ids:' in text
    assert all(note['id'] in text for note in snap.room['notes'])
    assert '(memory_read(node_id=…))' in text
    from tests import _memory_view_synthetic as syn
    assert syn.conversations_text(snap.conversations, {}) in text  # this room's note forms leave the other groups be
    assert mv.render_story(snap, aggregate) == mv.render_story(snap)


def test_note_forms_leave_exact_sources_readable_and_do_not_capture_this_rounds_note(tmp_path):
    from ouroboros import memory_floor as mf, memory_view as mv
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.chronicle import _memory_read
    from tests.test_chronicle_tools import ctx_for, write
    ctx = ctx_for(tmp_path)
    sources = [write(ctx, kind='note', text=f'Label {i}.\n' + 'Unsealed exact words. ' * 160) for i in range(3)]
    assert all(source['ok'] for source in sources)
    task = {'id': 'next-turn', 'chat_id': 1, '_is_direct_chat': True}
    snap = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    assert len(snap.room['notes']) == 3
    original = mv.snapshot_json(snap)
    later = write(ctx_for(tmp_path, task_id='next-turn'), kind='note', text='New this round. Keep this exact wording.')
    assert later['ok']
    for aggregate in (False, True):
        level = mf.level_with(snap, mv.FULL_VIEW, ['F8:' + n['id'] for n in snap.room['notes']]
                              + (['F8a:1'] if aggregate else []))
        text = mv.render_room(snap, level)
        for note in snap.room['notes']:
            assert note['id'] in text and note['text'] in _memory_read(ctx, node_id=note['id'])
        assert later['node_id'] not in {i for _s, ids in level.addressed for i in ids}
    assert mv.snapshot_json(snap) == original
    assert ChronicleStore(tmp_path).get(later['node_id'])['text'] == 'New this round. Keep this exact wording.'


def _messages(env, memory, task, **kwargs):
    from ouroboros.context import build_llm_messages

    return build_llm_messages(env=env, memory=memory, task={"type": "task", "text": "hi", **task}, **kwargs)


def test_the_request_keeps_my_story_before_the_changing_tail_and_the_book_separate(tmp_path):
    env, memory, _rooms = world(tmp_path)
    plain, _cap = _messages(env, memory, MAIN)  # Main carries no handbook by binding: A', B, C
    assert [block["text"].startswith("## DEVELOPMENT.md\n") for block in plain[0]["content"]] == [False] * 3
    messages, _cap = _messages(env, memory, {**MAIN, **REQUIRED})
    content = messages[0]["content"]
    assert messages[1]["role"] == "user"
    assert all("cache_control" in block for block in content[:-1]) and "cache_control" not in content[-1]
    a, d, b, c = (block["text"] for block in content)
    assert d.startswith("## DEVELOPMENT.md\n") and "## DEVELOPMENT.md\n" not in a
    assert (a, b) == tuple(block["text"] for block in plain[0]["content"][:2])  # the handbook moves neither A' nor B
    assert "## My story" in b and "## My story" not in a + d + c
    for heading in ("## Shared understanding", "## Knowledge base", "## This room (Main [chat_id=1])", "## Other conversations"):
        assert heading in c and heading not in a + b, heading
    for gone in ("## Dialogue History", "## Recent chat", "## Project owner origins", "## Legacy Dialogue Summary"):
        assert gone not in a + b + c, gone


def test_b_is_byte_identical_for_main_another_room_and_a_wake(tmp_path):
    """One story for every integrating focus; a wake's room is Main, byte for byte the Main turn's, and its other
    conversations are the block a Main turn holds (owner 06.11, Q2-A)."""
    env, memory, rooms = world(tmp_path)
    views = {name: blocks(env, memory, task) for name, task in (
        ("main", MAIN), ("alpha", {"id": "bound", "chat_id": 1}), ("beta", {"id": "tb", "chat_id": rooms["beta"]}),
        ("wake", WAKE))}
    assert len({view[1] for view in views.values()}) == 1  # B: one story, whatever the room or role
    assert len({view[0] for view in views.values()}) == 1  # A': common governance
    assert len({view[2] for view in views.values()}) == 4  # C: each one's own rooms
    main_c, wake_c = views["main"][2], views["wake"][2]
    assert section(wake_c, "## This room (Main [chat_id=1])") == section(main_c, "## This room (Main [chat_id=1])")
    assert "## This room (Main [chat_id=1])" not in views["alpha"][2]
    assert section(wake_c, "## Other conversations") == section(main_c, "## Other conversations")
    for words in ("alpha again", "beta again"):
        assert words in section(wake_c, "## Other conversations") and words not in section(main_c, "## This room (Main [chat_id=1])")
    assert "memory_read(room_id=" in section(wake_c, "## Other conversations")
    assert section(main_c, "## This room (Main [chat_id=1])") in main_c.split("## Other conversations", 1)[0]  # the room first


_REAL_CLOCKS = {}  # the process's own clocks, taken on first use while none is moved
_REAL_ROOT = {}  # config.DATA_DIR as conftest bound it, kept before the warm-up patches it
_PRODUCT = ("ouroboros", "supervisor")


class KnownLeak(AssertionError):
    """Every moved label is one the case's strict xfail names; else the case fails."""


def _release_root(drive):
    """Product module paths or ``str``s at or under ``drive`` (``config`` apart) moved under the real root: their names."""
    drive, real, changed = pathlib.Path(drive), pathlib.Path(_REAL_ROOT["root"]), []
    for name, module in [(n, m) for n, m in list(sys.modules.items()) if n.split(".")[0] in _PRODUCT and n != "ouroboros.config"]:
        for attr, value in _namespace(module).items():
            if isinstance(value, (str, pathlib.PurePath)) and pathlib.Path(value).is_relative_to(drive):
                setattr(module, attr, type(value)(real / pathlib.Path(value).relative_to(drive)))
                changed.append(f"{name}.{attr}")
    return changed


class _CalendarMeta(type):
    def __instancecheck__(cls, value):
        return isinstance(value, _REAL_CLOCKS["datetime"])

    def __subclasscheck__(cls, other):
        return issubclass(other, _REAL_CLOCKS["datetime"])


def _namespace(module):
    try:
        return dict(vars(module))
    except Exception:  # a module or a proxy without a readable namespace holds no clock of ours
        return {}


@pytest.fixture(scope="module")
def _warm(tmp_path_factory):
    """One family build under the real clocks per module and worker, before any case moves one: it first imports every
    module a build or a fact imports (one loaded under a moved clock can keep it), then rebinds their copies of its root."""
    from ouroboros import claudexor_exit_facts, config, mcp_client, review_ledger, review_price  # noqa: F401
    from ouroboros import reviewer_slot_config, subscription_census  # noqa: F401
    from tests._scale_root import money
    from tests.test_tool_connections import _servers

    _REAL_ROOT.setdefault("root", config.DATA_DIR)
    with pytest.MonkeyPatch.context() as patch:
        root = tmp_path_factory.mktemp("warm")
        _one_root(patch, root / "drive")
        _fixed_host(patch)
        env, memory, _rooms = world(root)
        _queue(env)
        money(env.drive_root, "warm-task", cost=0.01, limit=100.0)  # the settlement path the budget case takes
        mcp_client.reset_manager_for_tests()
        try:
            _servers()
            _start(env, memory, dict(MAIN), ctx=_ctx(env, "tmain"), restart=True, reversed_registration=True)
        finally:
            mcp_client.reset_manager_for_tests()
    _release_root(root / "drive")  # where first imports are meant to happen
    assert not (kept := _release_root(root)), f"a product module still points into the warm-up's root: {kept}"


@pytest.fixture
def case_root(_warm, tmp_path, monkeypatch):
    _one_root(monkeypatch, tmp_path / "drive")  # at teardown no product module may keep this drive
    _fixed_host(monkeypatch)
    yield  # what a test's first imports kept of its drive is rebound in any case, so later tests are not harmed
    assert not (late := _release_root(tmp_path / "drive")), f"first imported under a case's data root: {late}; add it to the warm-up"


@pytest.fixture
def clocks(_warm):
    """``move(wall=, calendar=)``: ``time.time``, ``time_ns``, bare ``gmtime``/``localtime``/``strftime`` and ``date.today()``
    run ``wall`` seconds on, ``datetime.datetime.now``/``utcnow`` ``calendar`` seconds on, ``today`` their sum (also in each
    product module's own name); teardown restores all by identity and the stray-probe cache by value, reports refusals
    and fails on any module first imported meanwhile."""
    import datetime as dt
    import time

    if not _REAL_CLOCKS:
        _REAL_CLOCKS.update(time=time.time, time_ns=time.time_ns, gmtime=time.gmtime, localtime=time.localtime,
                            strftime=time.strftime, datetime=dt.datetime)
    real, stray = _REAL_CLOCKS, sys.modules["ouroboros.context_health"]._STRAY_PROBE_CACHE  # loaded by ``_warm``
    moved = {}  # id -> (the moved object, the name of the real clock it stands in for)
    replaced = []  # (module, name, what stood there)
    loaded = []  # sys.modules and the stray-probe cache (a moved wall stamps it) at the first move

    def put(module, name, value):
        moved[id(value)] = (value, name)
        replaced.append((module, name, vars(module).get(name)))
        setattr(module, name, value)

    def move(*, wall: float, calendar: float) -> None:
        if not loaded:
            loaded.extend((set(sys.modules), dict(stray)))
        put(time, "time", lambda: real["time"]() + wall)
        put(time, "time_ns", lambda: real["time_ns"]() + int(wall * 1e9))
        put(time, "gmtime", lambda secs=None: real["gmtime"](time.time() if secs is None else secs))
        put(time, "localtime", lambda secs=None: real["localtime"](time.time() if secs is None else secs))
        put(time, "strftime", lambda fmt, at=None: real["strftime"](fmt, time.localtime() if at is None else at))
        delta = dt.timedelta(seconds=calendar)

        class Later(real["datetime"], metaclass=_CalendarMeta):
            @classmethod
            def now(cls, tz=None):
                return real["datetime"].now(tz) + delta

            @classmethod
            def utcnow(cls):
                return real["datetime"].utcnow() + delta

            @classmethod
            def today(cls):
                return real["datetime"].today() + delta

        put(dt, "datetime", Later)
        for name, module in list(sys.modules.items()):
            held = _namespace(module).get("datetime") if name.split(".")[0] in _PRODUCT else None
            if held is real["datetime"] or id(held) in moved:
                put(module, "datetime", Later)

    def holding():
        return [(name, module, attr, moved[id(value)][1]) for name, module in list(sys.modules.items())
                for attr, value in _namespace(module).items() if id(value) in moved and moved[id(value)][0] is value]

    yield move
    for module, name, before in reversed(replaced):
        if id(before) not in moved:  # what stood there before this case: a real clock or an enclosing patch
            setattr(module, name, before)
    refused = []
    for name, module, attr, clock in holding():  # also every name bound to a moved object while it was moved
        try:
            setattr(module, attr, real[clock])
        except Exception as exc:  # report, and go on restoring the others
            refused.append(f"{name}.{attr}: {exc!r}")
    left = sorted(f"{name}.{attr}" for name, _module, attr, _clock in holding())
    stray.update(loaded[1] if loaded else {})
    late = sorted(set(sys.modules) - (loaded[0] if loaded else set(sys.modules)))
    assert not refused and not left, f"a moved clock is left in {left}; refused: {refused}"
    assert not late, f"first imported under a moved clock: {late}; import it in the warm-up"


def _calendar_offsets():
    """``(base, later)`` seconds past the real clock: noon UTC tomorrow, so no case depends on the hour it runs, and
    17:43 UTC on the 4th of the month after it (at least four days on, across a month boundary, another hour)."""
    import datetime as dt

    now = dt.datetime.now(dt.timezone.utc)
    base = (now + dt.timedelta(days=1)).replace(hour=12, minute=0, second=0, microsecond=0)
    later = (base.replace(day=1) + dt.timedelta(days=32)).replace(day=4, hour=17, minute=43)
    return (base - now).total_seconds(), (later - now).total_seconds()


def _one_root(monkeypatch, drive):
    """The drive as data root: ``config.DATA_DIR``/``SETTINGS_PATH``, ``OUROBOROS_DATA_DIR`` (``resolve_data_dir``,
    ``usage_ledger``, the evidence store) and a set ``OUROBOROS_SETTINGS_PATH``; ``supervisor.state`` stays the worker's."""
    import os

    from ouroboros import config

    monkeypatch.setattr(config, "DATA_DIR", drive)
    monkeypatch.setattr(config, "SETTINGS_PATH", drive / "settings.json")
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(drive))
    if "OUROBOROS_SETTINGS_PATH" in os.environ:
        monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(drive / "settings.json"))


def _fixed_host(monkeypatch):
    """The host probes of the startup's WORLD refresh as ``tests/test_world_map.py`` holds them: no subprocess, the
    same text on every host; the dated refresh and its splice stay real."""
    from ouroboros import world_profiler

    monkeypatch.setattr(world_profiler, "_tools_found", lambda: ["git", "python3"])
    monkeypatch.setattr(world_profiler, "get_cpu_info", lambda: "test-cpu")
    monkeypatch.setattr(world_profiler, "get_system_memory", lambda: "1.0 GB")


def _ctx(env, task_id, drive_root=None):
    from ouroboros.tools.registry import ToolContext

    return ToolContext(repo_dir=env.repo_dir, drive_root=drive_root or env.drive_root, task_id=task_id,
                       current_chat_id=1)


def _start(env, memory, task, *, ctx, restart=False, reversed_registration=False, window=400_000):
    """What one work sends before its transcript on one model route: the schemas as the Claudexor transport puts them
    on the wire (``llm_claudexor._request``: by name, #3898) and as the OpenAI-shaped transports do
    (``sanitize_function_tools``: sorted), every system block the request declares stable (A' first, B last, D the
    blocks between) and C after them, the delivered user row, and the frame's own facts: the estimate, the start
    room (the allowance beside it) and the host sections it addressed. ``restart`` first runs the startup's WORLD
    refresh (``agent_startup_checks``), as a work after a host restart follows one, and records the calendar date the
    refresh's own clock read when it ran (``refreshed``)."""
    from types import SimpleNamespace

    from ouroboros.llm import LLMClient
    from ouroboros.llm_claudexor import _request
    from ouroboros.llm_messages import SHARED_HEAD_KEY, STABLE_PREFIX_BLOCKS_KEY
    from ouroboros.tool_policy import initial_tool_schemas
    from ouroboros.tools.registry import ToolRegistry
    from ouroboros.world_profiler import refresh_world_profile

    from ouroboros import world_profiler

    refreshed = world_profiler.datetime.now(world_profiler.timezone.utc).strftime("%Y-%m-%d") if restart else None
    if restart:
        refresh_world_profile(str(memory.world_path()), str(env.repo_dir), str(env.drive_root))
    world_bytes = memory.world_path().read_bytes()  # the map this build reads: its date and revision are checked
    registry = ToolRegistry(env.repo_dir, env.drive_root)
    if reversed_registration:  # the same entries, registered in the opposite order
        registry._entries = dict(reversed(list(registry._entries.items())))
    registry.set_context(ctx)
    schemas = initial_tool_schemas(registry, context_mode="max")
    route = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=window)
    messages, cap = _messages(env, memory, task, ctx=ctx, tool_schemas=schemas, tool_registry=registry,
                              route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, route))
    system, user = messages[0], messages[1]
    content, stable = system["content"], system[STABLE_PREFIX_BLOCKS_KEY]
    assert user["role"] == "user" and stable >= 2 and len(content) == stable + 1, (stable, len(content))
    b = content[stable - 1]
    view = cap.get("memory_view") or {}
    return {"wire": _request({"source": "codex", "resolved_model": "exact-model"}, messages, schemas, {})["tools"],
            "schemas (sorted)": json.dumps(LLMClient._sanitize_chat_completion_tools(schemas), ensure_ascii=False),
            "A'": content[0]["text"], "D": [block["text"] for block in content[1:stable - 1]], "B": b["text"],
            "head chars": b.get(SHARED_HEAD_KEY, {}).get("chars"), "C": content[stable]["text"],
            "head": b["text"][:b[SHARED_HEAD_KEY]["chars"]] if SHARED_HEAD_KEY in b else "",
            "user": user["content"] if isinstance(user["content"], str)
            else "".join(part.get("text", "") for part in user["content"]),
            "entries": list(registry._entries), "mode": cap["context_fit"]["initial_mode"],
            "estimate": cap["context_fit"]["max_estimated_tokens"],
            "room": cap["context_fit"]["max_estimated_tokens"] + view.get("floor", {}).get("allowance_tokens", 0),
            "addressed": {row["section_id"] for row in view.get("host_sections_addressed", ())},
            "refreshed": refreshed, "world_sha": hashlib.sha256(world_bytes).hexdigest()}


def _named(text):
    """A block's ``## `` sections in order, keyed by name: the heading line cut before its first `` (`` and at 80
    characters, with its occurrence apart; the label is the name, then `` (n)`` from the second occurrence on, which no
    cut name can hold."""
    named, seen = {}, {}
    for part in re.split(r"(?m)^(?=## )", text):
        name = part.split("\n", 1)[0].split(" (", 1)[0][:80]
        seen[name] = seen.get(name, 0) + 1
        named[(name, seen[name])] = part
    return named


def _label(key):
    name, occurrence = key
    return name if occurrence == 1 else f"{name} ({occurrence})"


def _moved(first, second):
    """The labels of the shared start's parts that differ: the mode, the Claudexor wire list (``… order`` when it holds
    the same entries, every field equal, in another order), the sorted schemas, A', D as a whole, and B's sections
    paired by name: ``B <name>`` (another body), ``B gone <name>``, ``B new <name>``, and ``B order`` when the names
    both works hold stand in another relative order. The wire lists compare as serialized JSON, entry by entry."""
    moved = []
    wire = [[json.dumps(tool, ensure_ascii=False) for tool in start["wire"]] for start in (first, second)]
    if wire[0] != wire[1]:
        moved.append("schemas (Claudexor wire)" + (" order" if sorted(wire[0]) == sorted(wire[1]) else ""))
    moved += [part for part in ("mode", "schemas (sorted)", "A'", "D") if first[part] != second[part]]
    old, new = _named(first["B"]), _named(second["B"])
    common = [[key for key in this if key in that] for this, that in ((old, new), (new, old))]
    return (moved + (["B order"] if common[0] != common[1] else [])
            + [f"B {_label(key)}" for key in old if key in new and old[key] != new[key]]
            + [f"B gone {_label(key)}" for key in old if key not in new]
            + [f"B new {_label(key)}" for key in new if key not in old])


def _queue(env, tasks=()):
    """The supervisor's two published documents: the queue (``tasks`` pending and running) and its dispatch facts."""
    from ouroboros.utils import atomic_write_json, utc_now_iso
    from tests._shared import write_queue_document

    state = env.drive_root / "state"
    write_queue_document(state / "queue_snapshot.json", {
        "ts": utc_now_iso(), "pending": [{"id": f"{task}-pending", "task": {"id": f"{task}-pending", "type": "task"}}
                                         for task in tasks],
        "running": [{"id": f"{task}-running", "task": {"id": f"{task}-running", "type": "task"}} for task in tasks]})
    atomic_write_json(state / "queue_dispatch.json", {"generation": "fixture-generation", "budget_root_fences": [],
                                                      "members": {}})


_LONG = "A long assignment, pasted whole. " * 9_100  # about 300k characters, 75k estimator tokens


def _press(memory):
    """A larger map, the same bytes in both works: 120 places of my own text in the generated WORLD."""
    memory.ensure_files()
    world_path = memory.world_path()
    world_path.write_text(world_path.read_text(encoding="utf-8") + "\n" + "".join(
        f"\n## Place {index}\n\n" + "A host I reach, how, and what worked there. " * 60 for index in range(120)),
        encoding="utf-8", newline="\n")


def _framing_window(env, memory, ctx):
    """The window at which this pressed fixture's first work sits midway between whole and framed: its start room is
    its whole estimate plus half of ``_LONG``. Measured by two whole probes of that work (room against window)."""
    from ouroboros.utils import estimate_tokens

    probes = [_start(env, memory, {**MAIN, **REQUIRED}, ctx=ctx, restart=True, window=window)
              for window in (400_000, 500_000)]
    assert not any(probe["addressed"] for probe in probes), "the pressed fixture is framed at 400k: the fixture moved"
    slope = (probes[1]["room"] - probes[0]["room"]) / 100_000
    target = probes[0]["estimate"] + estimate_tokens(_LONG) / 2
    return round(400_000 - (probes[0]["room"] - target) / slope)


def _regime(first, second, framed):
    """The pressed fixture's own regime, so that a red here says the fixture walked off its edge, not the product."""
    facts = [(start["estimate"], start["room"], sorted(start["addressed"])) for start in (first, second)]
    assert "world" in second["addressed"] and ("world" in first["addressed"] if framed else not first["addressed"]), (
        f"the pressed fixture left its regime (estimate, start room, addressed per build: {facts}): the fixture moved, "
        "not the product")
    return True


def _age(text):
    found = re.search(r'"age_sec":([0-9.]+)', text)
    return float(found.group(1)) if found else None


def _date_reached(first, second):
    import datetime as dt

    today = '"context_captured_at":"' + dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
    return today in second["C"] and today not in first["C"]


def _vary_work(env, monkeypatch, *, task, **_kw):
    return lambda first, second: ('"another-task"' in second["C"] and '"another-task"' not in first["C"]
                                  and task["text"] in second["user"] and task["text"] not in first["user"])


def _vary_time(env, monkeypatch, *, clocks, base, later, **_kw):
    clocks(wall=later, calendar=base)
    return lambda first, second: _age(second["C"]) > 3 * 86_400 > _age(first["C"])


def _vary_datetime(env, monkeypatch, *, clocks, base, later, **_kw):
    clocks(wall=base, calendar=later)
    return _date_reached


def _vary_restart(env, monkeypatch, *, clocks, later, start, **_kw):
    """Each build's C holds, under WORLD's heading, the date its own startup refresh wrote and the revision of the
    map bytes that build read; the two builds' revisions differ and neither reaches the other's C."""
    clocks(wall=later, calendar=later)
    start["restart"] = True

    def dated(build):
        world = build["C"].split("## My World (", 1)[-1]
        return (f"## System (measured at startup, {build['refreshed']})" in world.split("\nRevision of this map", 1)[0]
                and f"Revision of this map: {build['world_sha']}." in world)
    return lambda first, second: (_date_reached(first, second) and first["refreshed"] != second["refreshed"]
                                  and f'"context_captured_at":"{second["refreshed"]}' in second["C"]
                                  and dated(first) and dated(second) and first["world_sha"] != second["world_sha"]
                                  and second["world_sha"] not in first["C"] and first["world_sha"] not in second["C"]
                                  # the declared head the local lanes keep carries no dated WORLD: byte-identical across restarts
                                  and first["C"].split("\n\n## This room (", 1)[0] == second["C"].split("\n\n## This room (", 1)[0])


def _vary_queue(env, monkeypatch, **_kw):
    _queue(env, ("other-a", "other-b", "other-c"))
    return lambda first, second: '"pending_count":3' in second["C"] and '"pending_count":3' not in first["C"]


def _vary_budget(env, monkeypatch, **_kw):
    from tests._scale_root import money
    monkeypatch.setenv("TOTAL_BUDGET", "250")
    money(env.drive_root, "other-task", cost=3.21, limit=250.0)
    return lambda first, second: '"spent_usd":3.21' in second["C"] and '"spent_usd":3.21' not in first["C"]


def _vary_reviews(env, monkeypatch, **_kw):
    """Two settled ledger records, a settled last review of the fixture pool's first seat (``review-1``: its activity
    row in C carries it, ``subagent_runtime.py:380-387``), and a review price."""
    from ouroboros import review_ledger, review_price, reviewer_slot_config
    settled = {"review-1": {"status": "ok", "ts": "2026-10-29T08:00:00+00:00", "cost_usd": 0.4321}}
    price = review_price.ReviewPrice(usd=0.4321, reviews=2, low=0.21, high=0.65)

    class _Seats(dict):  # a coherent return table: every pair the fixture's seats ask answers with their price
        def get(self, _pair, default=None):
            return price

    monkeypatch.setattr(reviewer_slot_config, "reviewer_slot_last_executions", lambda: settled)
    monkeypatch.setattr(review_price, "review_price_table", lambda *_a, **_kw: _Seats())
    for task in ("another-task", "other-task"):
        review_ledger.write_record(env.drive_root, {"record_id": f"rv-{task}", "state": "settled", "task_id": task,
                                                    "root_task_id": task, "surface": "commit_gate",
                                                    "verdict": {"aggregate": "PASS"}})
    words = ("rv-another-task", "0.4321", '"ts":"2026-10-29T08:00:00+00:00"')
    return lambda first, second: all(word in second["C"] and word not in first["C"] for word in words)


def _vary_accounts(env, monkeypatch, **_kw):
    from ouroboros import claudexor_exit_facts, subscription_census as census
    assert claudexor_exit_facts.record_route_health(env.drive_root, {"window_days": 7, "complete": True,
        "generated_at": "2026-11-20T10:00:00+00:00", "routes": [{"harness": "codex", "access": "full", "runs": 40,
        "failed": 9, "top_failures": [{"category": "quota", "code": "quota_exhausted", "count": 9}]},
        {"harness": "claude", "access": "readonly", "runs": 12, "failed": 0, "top_failures": []}]})
    census._write({"type": census.CENSUS_TYPE, "read": "ok", "since": "2026-11-20T10:00:00+00:00",  # in no system block
                   "read_at": "2026-11-20T10:00:00+00:00", "families": {"codex": {"at_limit": 3}}}, env.drive_root)
    return lambda first, second: ("codex full 9/40" in second["C"] and "codex full 9/40" not in first["C"]
                                  and "codex 3 at limit" not in second["C"])  # C too, beside A', D and B


def _vary_registration(env, monkeypatch, *, start, **_kw):
    start["reversed_registration"] = True
    return lambda first, second: len(first["entries"]) > 1 and second["entries"] == first["entries"][::-1]


def _vary_fork(env, monkeypatch, *, start, **_kw):
    """The second work's actor runs on a fork of the drive; C carries the actor's filesystem facts
    (``context.py`` ``filesystem_affordance_map``) and its reader of the canonical identity: relative on the canonical
    drive, absolute on the fork (``tool_access_reads.canonical_runtime_reader``), each in its own work's C alone."""
    fork = env.drive_root.parent / "fork"
    (fork / "memory").mkdir(parents=True)  # a stale copy the canonical identity section must not show
    (fork / "memory/identity.md").write_text("A fork's older snapshot of me.\n", encoding="utf-8")
    start["ctx"] = _ctx(env, "another-task", fork)
    spelled = json.dumps(str(fork.resolve()), ensure_ascii=False)[1:-1]  # as the runtime block writes it
    paths = ("memory/identity.md", str((env.drive_root / "memory/identity.md").resolve(strict=False)))

    def recipe(build):  # the call this work's Runtime JSON holds; executed in tests/test_identity_readback.py
        runtime = json.JSONDecoder().raw_decode(build["C"].split("## Runtime context\n\n", 1)[1])[0]
        shown = runtime["canonical_readers"]["identity"].split(" (reader address,", 1)[0]
        call = ast.parse(shown, mode="eval").body
        return call.func.id, {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}

    return lambda first, second: (spelled in second["C"] and spelled not in first["C"]
                                  and [recipe(first), recipe(second)]
                                  == [("read_file", {"root": "runtime_data", "path": path}) for path in paths]
                                  and "older snapshot" not in second["B"] + second["C"])


def _vary_assignment_size(env, monkeypatch, *, task, **_kw):
    from ouroboros.utils import estimate_tokens

    task["text"] = "A long assignment, pasted whole. " * 4_500  # about 150k characters: the same mode on this route
    grown = estimate_tokens(task["text"]) - estimate_tokens("hi")
    return lambda first, second: (task["text"] in second["user"]
                                  and abs(second["estimate"] - first["estimate"] - grown) <= grown // 20)


def _vary_frame(env, monkeypatch, *, task, **_kw):
    task["text"] = _LONG
    return lambda first, second: _LONG in second["user"] and _regime(first, second, framed=False)


def _vary_framed_day(env, monkeypatch, *, clocks, base, later, task, **_kw):
    clocks(wall=base, calendar=later)
    task["text"] = _LONG
    return lambda first, second: (_LONG in first["user"] and _LONG in second["user"] and _date_reached(first, second)
                                  and _regime(first, second, framed=True))


def _vary_mcp(env, monkeypatch, **_kw):
    """In the second work a listing of one of the two configured servers fails; the last good catalogue stands. The
    request shows no trace of the failure (the map is a function of the catalogue alone:
    ``tests/test_tool_connections.py::test_the_map_is_a_pure_function_of_catalog_facts``), so the witness is the
    manager's own status of that server, and the start must also still hold both servers' rows."""
    from ouroboros import mcp_client
    from tests.test_tool_connections import SLACK, _servers

    def failure():
        return [row.get("last_error") for row in mcp_client.get_manager().status_payload()["servers"]
                if row.get("id") == "gitlab"]

    before = failure()
    _servers(listing={"gitlab": ConnectionError("upstream refused"), "slack": SLACK})
    return lambda first, second: (before == [""] and "upstream refused" in failure()[0]
                                  and all("### mcp_gitlab (GitLab)" in start["B"] and "mcp_slack__history" in str(start["wire"])
                                          for start in (first, second)))


_VARY = {"another_work": _vary_work, "time_time": _vary_time, "datetime": _vary_datetime, "restart": _vary_restart,
         "queue": _vary_queue, "budget": _vary_budget, "review_records": _vary_reviews, "accounts": _vary_accounts,
         "tool_order": _vary_registration, "actor_fork": _vary_fork, "assignment_size": _vary_assignment_size,
         "frame_budget": _vary_frame, "framed_another_day": _vary_framed_day, "mcp_liveness": _vary_mcp}


def _leak(item, what, *known):
    return {"marks": pytest.mark.xfail(strict=True, raises=KnownLeak, reason=f"razzant/ouroboros#3231 item {item}: {what}"),
            "known": known}


def _case(fact, item=None, what="", *known, marks=()):
    leak = _leak(item, what, *known) if item else {"marks": marks, "known": known}
    return pytest.param(fact, leak["known"], id=fact, marks=leak["marks"])


@pytest.mark.parametrize("fact,known", [
    _case("another_work"),
    _case("time_time"),
    _case("datetime"),
    _case("restart"),
    _case("queue"),
    _case("budget"),
    _case("review_records"),
    _case("accounts"),
    _case("tool_order"),
    _case("actor_fork"),
    _case("assignment_size"),
    _case("frame_budget", 3, "at one mode and window a larger assignment frames the start: ## Review takes its "
          "one-line view in the step that gives WORLD, in C, its headings (memory_floor.py:847-852, :995-996; "
          "subagent_runtime.py:431-441)", "B ## Review"),
    _case("framed_another_day"),
    _case("mcp_liveness"),
])
def test_the_shared_blocks_do_not_depend_on_the_capture(tmp_path, monkeypatch, request, case_root, clocks, fact, known):
    """Two works one ``_VARY`` fact apart keep the schemas, A', D, B's sections and order, each fact reaching its witness
    (``mcp_liveness``: the MCP manager); an open leak raises ``KnownLeak`` only when every moved label is named."""
    from ouroboros import mcp_client

    base, later = _calendar_offsets()
    clocks(wall=base, calendar=base)
    env, memory, _rooms = world(tmp_path)
    _queue(env)
    monkeypatch.setenv("TOTAL_BUDGET", "100")
    canonical, window, first_task = _ctx(env, "tmain"), 400_000, {**MAIN, **REQUIRED}  # both works carry D
    if fact in ("frame_budget", "framed_another_day"):
        _press(memory)
        window = _framing_window(env, memory, canonical)
        if fact == "framed_another_day":  # the SAME large assignment in both works
            first_task["text"] = _LONG
    if fact == "mcp_liveness":  # two servers configured in both works
        from tests.test_tool_connections import _servers

        mcp_client.reset_manager_for_tests()
        request.addfinalizer(mcp_client.reset_manager_for_tests)
        _servers()
    first = _start(env, memory, first_task, ctx=canonical, restart=True, window=window)
    assert first["D"] and first["wire"] and first["mode"] == "max", "the fixture no longer builds D, schemas and Max"
    task = {"id": "another-task", "chat_id": 1, "text": "a different owner message, later", **REQUIRED}
    start = {"ctx": _ctx(env, "another-task"), "window": window}
    reached = _VARY[fact](env, monkeypatch, clocks=clocks, base=base, later=later, start=start, task=task,
                          memory=memory)
    second = _start(env, memory, task, **start)
    assert reached(first, second), f"the {fact} fact never reached its witness (the request; for mcp_liveness the manager)"
    moved = _moved(first, second)
    known = set(known)
    unexplained = [label for label in moved if label not in known]
    assert not unexplained, f"{fact}: the shared start moved in {unexplained}"
    if moved:
        raise KnownLeak(f"{fact}: only the named leak moved: {moved}")


def test_full_roles_share_the_first_block_and_only_eligible_tasks_get_the_handbook(tmp_path):
    """A real workspace binding must not invalidate the common governance prefix. Only a task whose own contract
    requires the handbook gets it, as its own block, whatever its binding, surface or role; no binding, unknown
    subject or self-body declaration preloads it (BIBLE P1, owner 25.11.2026)."""
    env, memory, _rooms = world(tmp_path)
    project = foreign_tree(tmp_path / "project")
    tasks = {
        "main": ({**MAIN, "_is_direct_chat": True}, False),
        "wake": (WAKE, False),
        "system-root": ({"id": "root", "workspace": "none"}, False),
        "self-body": ({"id": "self", "context_requires_self_body_docs": True}, False),
        "workspace-root": ({"id": "bound", "workspace_root": str(project)}, False),
        **{source: ({"id": source, "metadata": {"source": source}}, False)
           for source in ("api_task", "cli", "scheduled_task")},
        "presence": ({"id": "presence", "type": "presence", "source": "presence", "_presence_turn": True,
                      "context_requires_development": False, "chat_id": 777}, False),
        "main-required": ({**MAIN, "_is_direct_chat": True, **REQUIRED}, True),
        "workspace-required": ({"id": "bound-required", "workspace_root": str(project), **REQUIRED}, True),
        "api-required": ({"id": "api-required", "metadata": {"source": "api_task"}, **REQUIRED}, True),
    }
    contents = {name: _messages(env, memory, task)[0][0]["content"] for name, (task, _book) in tasks.items()}
    assert all(content[0] == contents["main"][0] for content in contents.values())
    for name, content in contents.items():
        book = tasks[name][1]
        handbook = [block for block in content if block["text"].startswith("## DEVELOPMENT.md\n")]
        assert len(handbook) == int(book), name
        if book:
            assert content[1] == handbook[0] and "cache_control" in handbook[0], name
    # The handbook stays addressed in the common block of every role, never silently (here a legacy single-file
    # revision, whose Map is its source navigation).
    for name, content in contents.items():
        assert "docs/DEVELOPMENT.md" in content[0]["text"], name


@pytest.mark.parametrize("mode,child", [("max", False), ("low", False), ("nano", False), ("max", True), ("nano", True)])
def test_every_mode_and_child_keeps_the_body_map_without_a_separate_handbook(tmp_path, monkeypatch, mode, child):
    """One resident Body Map in the common block of every mode and of a child; the subject marker
    ``context_requires_self_body_docs`` preloads no manual and moves no byte of it."""
    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", mode)
    env, memory, _rooms = world(tmp_path)
    task = {**MAIN, **({"delegation_role": "subagent", "parent_task_id": "bound",
                       "configured_subagent": {"id": "h", "route": {"kind": "api_model"}}} if child else {})}
    prefixes = []
    for flag in (False, True):
        messages, _cap = _messages(env, memory, {**task, "context_requires_self_body_docs": flag})
        content = messages[0]["content"]
        prefixes.append(content[0])
        assert "Full source: `docs/ARCHITECTURE.md`" in content[0]["text"]  # this legacy revision's Map
        assert "## ARCHITECTURE.md" not in content[0]["text"]  # never the whole book
        assert not any(block["text"].startswith("## DEVELOPMENT.md\n") for block in content)
    assert prefixes[0] == prefixes[1]


@pytest.mark.parametrize("book", [False, True])
def test_route_reprojection_keeps_the_captured_handbook_and_counts_it_in_the_floor(tmp_path, monkeypatch, book):
    """D, the handbook a task's own contract requires, is reconstructed from the capture in every mode, never from a
    block index or changed files; without the requirement no mode carries it. The floor counts it in the start's
    measure, while memory's own allowance never pays it."""
    from dataclasses import replace
    from types import SimpleNamespace
    from ouroboros import context, context_fit

    env, memory, _rooms = world(tmp_path)
    entry = env.repo_path("docs/DEVELOPMENT.md")
    entry.write_text("# Development\n\nEngineering handbook.\n\n## Chapters\n\n- [Rules](development/rules.md)\n", encoding="utf-8")
    chapter = env.repo_path("docs/development/rules.md")
    chapter.parent.mkdir()
    chapter.write_text("# Rules\n\nChange rules.\n\n## Detail\n\n" + "handbook body " * 2000, encoding="utf-8")
    task = {"type": "task", "text": "hi", **MAIN, **(REQUIRED if book else {})}
    core = context._capture_context_core(env, memory, task, None, None)
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    route = lambda *_a, **_kw: ({"model": "m", "provider": "p"}, SimpleNamespace(  # noqa: E731
        route_fp="r", status="asserted", stale=False, window_tokens=1_000_000))

    def build(capture):
        return context._build_context_fit_plan(env, capture, task, preferred_mode="max", route_resolver=route)

    plan = build(core)
    assert core.development_required is book
    without = build(replace(core, development_required=False))
    for mode in ("max", "low", "nano"):
        facts = plan.projection(mode).memory_facts["floor"]
        delta = without.projection(mode).memory_facts["floor"]["physical_allowance_tokens"] - facts["physical_allowance_tokens"]
        assert delta == 0, mode  # memory's allowance never pays the required handbook: the window charges it
    need = (plan.projection("max").memory_facts["max_room"]["floor_need"]
            - without.projection("max").memory_facts["max_room"]["floor_need"])
    assert (need > 5000) if book else need == 0  # the Max room's measure counts it beside the Body Map
    chapter.write_text("# Rules\n\nChanged after capture.\n", encoding="utf-8")
    rebuilt = plan.reproject_for_route(window_tokens=2_000_000, known_window=True, ratio=1.0,
                                      output_reserve=plan.output_reserve_tokens, tool_schemas=None)
    # Physical pressure first narrows host facts; D remains the complete captured handbook.
    # Physical pressure on the ordinary view: the required handbook is no memory's or host form's debt (the window
    # charges it at admission), so the shortfall is set below the ordinary view itself.
    tight = plan.projection("max").estimated_tokens - core.required_book_tokens() + plan.output_reserve_tokens - 1
    narrowed = plan.reproject_for_route(window_tokens=tight, known_window=True, ratio=1.0,
                                       output_reserve=plan.output_reserve_tokens, tool_schemas=None)
    for mode in ("max", "low", "nano"):
        before, after = plan.messages_for(mode)[0], rebuilt.messages_for(mode)[0]
        assert after["content"] == before["content"]  # a larger window keeps every shown view
        assert rebuilt.projection(mode).memory_facts == plan.projection(mode).memory_facts
        texts = [block["text"] for block in after["content"]]
        assert sum(text.startswith("## DEVELOPMENT.md\n") for text in texts) == int(book)
        if book:
            assert texts[1] == "## DEVELOPMENT.md\n\n" + core.development_md
        assert all("Changed after capture" not in text for text in texts)
    texts = [block["text"] for block in narrowed.messages_for("max")[0]["content"]]
    assert narrowed.projection("max").system_content_json != plan.projection("max").system_content_json
    assert sum(text.startswith("## DEVELOPMENT.md\n") for text in texts) == int(book)
    if book:
        assert texts[1] == "## DEVELOPMENT.md\n\n" + core.development_md
    assert all("Changed after capture" not in text for text in texts)
    facts = narrowed.projection("max").memory_facts
    receipts = facts["host_sections_addressed"]
    freed = (facts["floor"]["physical_allowance_tokens"]
             - plan.projection("max").memory_facts["floor"]["physical_allowance_tokens"]
             - (tight - 1_000_000))
    # Separate section estimates round individually; the complete request rounds once.
    assert freed > 0 and abs(freed - sum(row["tokens_saved"] for row in receipts)) <= len(receipts) + 1
    assert not {row["section_id"] for row in receipts} & {"architecture", "development", "body_map"}


def test_a_knowledge_edit_changes_only_c_and_a_new_page_changes_b_but_never_a(tmp_path, case_root):
    from tests.test_memory_view_story import _page

    env, memory, _rooms = world(tmp_path)
    a0, b0, c0, _cap = blocks(env, memory, MAIN)
    overview = memory.drive_root / "memory" / "knowledge" / "overview.md"
    overview.write_text("# Overview\n\nWhat is true now: the view is wired.\n", encoding="utf-8")
    a1, b1, c1, _cap = blocks(env, memory, MAIN)
    assert (a1, b1) == (a0, b0) and c1 != c0 and "the view is wired" in c1

    # A new page of my story, each work with its own tool context: B's declared head ends where the story starts and
    # keeps its bytes with the schemas, A' and D; only the story moves, and its earlier bytes stay its prefix.
    _queue(env)
    before = _start(env, memory, {**MAIN, **REQUIRED}, ctx=_ctx(env, "tmain"), restart=True)
    page = _page(memory.drive_root, "1", 11, 12, text="My page about the next request.")
    after = _start(env, memory, {"id": "another-task", "chat_id": 1, "text": "later", **REQUIRED},
                   ctx=_ctx(env, "another-task"))
    assert before["D"] and after["D"], "both works carry their required handbook as D"
    assert f"page {page}" in after["B"] and "My page about the next request." in after["B"]
    assert "My page about the next request." not in after["C"]
    for start in (before, after):
        chars = start["head chars"]  # the declared count itself, never a slice that a negative count could rebuild
        assert isinstance(chars, int) and 0 < chars < len(start["B"]) and start["B"].index("## My story\n") == chars, chars
    assert all(after[part] == before[part] for part in ("head", "wire", "schemas (sorted)", "A'", "D"))
    assert _moved(before, after) == ["B ## My story"]
    told, tail = before["B"][len(before["head"]):].rsplit("\n\nPages sealed by me: ", 1)  # the story's closing counts
    assert tail and after["B"][len(after["head"]):].startswith(told + "\n\n")

    identity = memory.drive_root / "memory" / "identity.md"
    identity.write_text("identity, revised", encoding="utf-8")
    a3, b3, _c3, _cap = blocks(env, memory, MAIN)
    assert a3 == a0 and b3 != b1 and "identity, revised" in b3


@pytest.mark.parametrize("book", [False, True])
@pytest.mark.parametrize("long", [False, True])
@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
@pytest.mark.parametrize("mode", ["max", "low", "nano"])
def test_anthropic_preserves_the_message_seal_and_gives_schemas_only_a_free_slot(tmp_path, monkeypatch, book, long, provider, mode):
    """Exercise the actual wire builders, including a nested direct-Anthropic tool result."""
    from ouroboros.context_fit import seal_task_transcript
    from ouroboros.llm import LLMClient
    from tests.test_review_prompt_caching import _deep_markers, _openrouter_target, _send_direct_anthropic, _tools

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", mode)
    env, memory, _rooms = world(tmp_path)
    messages, _cap = _messages(env, memory, {**MAIN, **(REQUIRED if book else {})})
    seal_task_transcript(messages)
    if long:
        for i in range(6):
            messages.extend([
                {"role": "assistant", "content": "", "tool_calls": [{"id": f"call_{i}", "type": "function",
                    "function": {"name": "zeta_tool", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": f"call_{i}", "content": f"result {i}"},
            ])
        seal_task_transcript(messages, min_prefix_tokens=0)
    canonical, tools = copy.deepcopy(messages), _tools()
    client = LLMClient(api_key="unused")
    if provider == "anthropic":
        payload, usage = _send_direct_anthropic(monkeypatch, messages, tools)
        assert usage.get("prompt_cache_breakpoints_reduced") is None
    else:
        target = _openrouter_target("anthropic/claude-fable-5")
        payload = client._build_remote_kwargs(target, messages, "high", 512, "auto", None, tools, skip_capability_fetch=True)
        client._normalize_payload_cache_ttl(target, payload)
        assert client._cache_breakpoint_tls.pending is None
    kept = LLMClient._payload_cache_breakpoints(payload)
    assert len(kept) == len(_deep_markers(payload)) == 4
    has_book = book  # the required handbook's own block, in every mode
    assert "cache_control" not in payload["tools"][-1]
    system = payload.get("system", payload["messages"][0].get("content"))
    assert ("cache_control" in system[-1]) == (not has_book)
    assert "cache_control" in system[0], "common governance keeps its own breakpoint in every arm"
    sent, built = ([block["text"] for block in blocks] for blocks in (system, canonical[0]["content"]))
    assert "".join(sent) == "".join(built) and len(sent) == len(built) + (not has_book)  # B as head and story, or whole
    # The newest tool result, or the task message itself: the seal changed neither row.
    assert kept[-1]["text"] == ("result 5" if long else messages[1]["content"])
    assert any(block.get("text", "").startswith("## DEVELOPMENT.md\n") for block in kept) == has_book
    assert all(block["cache_control"] == {"type": "ephemeral", "ttl": "1h"} for block in kept)
    assert messages == canonical and tools == _tools()


_STORY_PAGE = ("Story. " * 34_000).strip()  # 238,000 characters: a window of 160,000 tokens cannot hold it whole


def _story_start(tmp_path, monkeypatch, window, mode="low", **task):
    """``(sealed messages, cap)`` of a first request in ``mode`` on a route of ``window`` tokens, with ``_STORY_PAGE``
    as one page of my story."""
    from types import SimpleNamespace

    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.context_fit import seal_task_transcript
    from tests.test_common_story import _page

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", mode)
    env, memory, _rooms = world(tmp_path)
    ChronicleStore(memory.drive_root).ensure_activated()
    _page(memory.drive_root, "1", 10, 11, text=_STORY_PAGE)
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=window)
    messages, cap = _messages(env, memory, {**MAIN, **task},
                              route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))
    seal_task_transcript(messages)
    return messages, cap


def _anthropic_system(monkeypatch, provider, messages):
    """The system blocks the lane itself puts on the wire, with the whole payload."""
    from ouroboros.llm import LLMClient
    from tests.test_review_prompt_caching import _openrouter_target, _send_direct_anthropic, _tools

    client = LLMClient(api_key="unused")
    if provider == "anthropic":
        payload, usage = _send_direct_anthropic(monkeypatch, messages, _tools())
        assert usage.get("prompt_cache_breakpoints_reduced") is None
    else:
        target = _openrouter_target("anthropic/claude-fable-5")
        payload = client._build_remote_kwargs(target, messages, "high", 512, "auto", None, _tools(), skip_capability_fetch=True)
        client._normalize_payload_cache_ttl(target, payload)
        assert client._cache_breakpoint_tls.pending is None
    return payload.get("system", payload["messages"][0].get("content")), payload


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
@pytest.mark.parametrize("window,whole", [(1_000_000, True), (160_000, False)])
def test_resident_memory_keeps_its_breakpoint_where_another_work_agrees_with_it(tmp_path, monkeypatch, provider, window, whole):
    """A new work's first request reads another work's start as far as a breakpoint both ended on the same bytes
    (#3231). B's head (identity, the catalogue, the maps) holds nothing of my story, so works whose stories were cut
    differently still agree on it; the story after it is one text only while no work had it narrowed for its window.
    So B goes as its head and its story, and a narrowed story waits until C's own opening, my overview and the global
    index, has gone: every work repeats that too. The one shared breakpoint ends a whole story; for a narrowed one it
    ends the head on the first request and the opening on later ones, when the history's breakpoint already holds it.
    Nothing is added: four breakpoints, A' and C keep theirs, the texts are B's and C's."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import COMMON_HEAD_KEY, SHARED_HEAD_KEY
    from tests.test_review_prompt_caching import _deep_markers

    messages, cap = _story_start(tmp_path, monkeypatch, window, workspace_root=str(foreign_tree(tmp_path / "project")))
    canonical = copy.deepcopy(messages)
    a, b, c = messages[0]["content"]
    declared = b[SHARED_HEAD_KEY]
    head, story = b["text"][:declared["chars"]], b["text"][declared["chars"]:]
    assert declared["story_whole"] is whole and (_STORY_PAGE in story) is whole  # whole: the page's every word is in it
    assert head.endswith("\n\n") and story.startswith("## My story\n") and "## My story" not in head
    at = c[COMMON_HEAD_KEY]["chars"]
    opening, rest = c["text"][:at], c["text"][at:]
    assert opening.startswith("## Shared understanding\n") and "\n\n## Knowledge base\n" in opening
    assert opening.endswith("\n\n")
    assert "## This room" not in opening and rest.startswith("## ")
    for later in (False, True):
        if later:
            messages += [{"role": "assistant", "content": "Read."}, {"role": "user", "content": "Go on."}]
            canonical = copy.deepcopy(messages)
        system, payload = _anthropic_system(monkeypatch, provider, messages)
        assert [block["text"] for block in system] == (
            [a["text"], head, story, c["text"]] if whole else [a["text"], head, opening, story, rest])
        assert ["cache_control" in block for block in system] == (
            [True, False, True, True] if whole else [True, not later, later, False, True])
        assert len(LLMClient._payload_cache_breakpoints(payload)) == len(_deep_markers(payload)) == 4
        leaked = any(key in json.dumps(payload) for key in (SHARED_HEAD_KEY, COMMON_HEAD_KEY))  # a bare bool
        assert not leaked, "the declarations are the host's own"
        assert messages == canonical


@pytest.mark.parametrize("provider", ["anthropic", "openrouter"])
@pytest.mark.parametrize("case", ["handbook", "child"])
def test_resident_memory_stays_one_block_where_the_allocator_does_not_act(tmp_path, monkeypatch, provider, case):
    """The other direction: the full handbook's own block leaves no spare breakpoint, and a declared child's B holds
    no story to cut. Each is sent block for block as it was built."""
    from ouroboros.llm_messages import SHARED_HEAD_KEY

    child = {"delegation_role": "subagent", "parent_task_id": "bound", "root_task_id": "bound",
             "task_contract": {"input_sources": "declared"}, "configured_subagent": {"route": {"kind": "api_model"}}}
    window, mode, task = {"handbook": (1_000_000, "max", REQUIRED), "child": (160_000, "low", child)}[case]
    messages, _cap = _story_start(tmp_path, monkeypatch, window, mode, **task)
    content = messages[0]["content"]
    assert sum(SHARED_HEAD_KEY in block for block in content) == (case != "child")
    assert any(block["text"].startswith("## DEVELOPMENT.md\n") for block in content) == (case == "handbook")
    system, payload = _anthropic_system(monkeypatch, provider, messages)
    assert [block["text"] for block in system] == [block["text"] for block in content]
    marks, leaked = ["cache_control" in block for block in system], SHARED_HEAD_KEY in json.dumps(payload)
    assert marks == [True] * (len(content) - 1) + [case == "child"] and not leaked


def test_the_view_fact_reaches_the_cap_info_the_task_context_and_one_event(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from ouroboros import config as cfg
    from ouroboros.memory_inventory import VIEW_TRACE_KEY
    from ouroboros.tools.tool_context import ToolContext

    env, memory, _rooms = world(tmp_path)
    monkeypatch.setattr(cfg, "SETTINGS_PATH", memory.drive_root / "settings.json")
    ctx = ToolContext(repo_dir=env.repo_dir, drive_root=memory.drive_root, task_id="tmain", task_metadata={},
                      current_chat_id=1)
    # A known window, pinned as the sibling max_room tests do: the default route's catalogue answer is
    # session-shared state, and an unknown window carries no max_room by contract (test_memory_max_room).
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=1_000_000)
    _messages_out, cap = _messages(env, memory, MAIN, ctx=ctx,
                                   route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))
    facts = cap["memory_view"]
    assert facts["role"] == "integrator" and facts["room_id"] == "1"
    assert facts["store_status"] == {"state": "active", "tail_facts": "filling"}  # open rows read live, no fill yet
    assert facts["legacy_frontier_status"] == "exact"
    assert facts["spec"]["other_conversations"] is True and facts["blocks"]["conversations"] == 4  # every other one
    assert facts["blocks"]["story_tokens"] > 0 and facts["blocks"]["room_tokens"] > 0
    assert facts["floor"]["mode"] == "max" and facts["floor"]["steps"] == {}
    assert ctx.memory_view_facts == {key: facts[key] for key in ("role", "room_id", "floor", "story_status", "max_room")}
    assert facts["max_room"]["cause"] == "held"  # the start's Max room rides with the view fact into the trace
    assert VIEW_TRACE_KEY == "memory_view"
    events = [json.loads(line) for line in (memory.drive_root / "logs" / "events.jsonl").read_text(
        encoding="utf-8").splitlines() if '"context_memory_view"' in line]
    assert len(events) == 1 and events[0]["task_id"] == "tmain" and events[0]["blocks"] == facts["blocks"]


def test_a_declared_input_child_carries_the_view_fact_of_its_omissions(tmp_path):
    """The one builder's view: a child's spec without the story and the room page, captured and recorded. The
    role is read where the declared validator reads it: a role recorded only under ``task_contract.lineage``
    draws the child view (its room's and the global marks, the outline), and an explicit ``memory_view`` widen
    still applies to it."""
    env, memory, rooms = world(tmp_path)
    child = {"id": "kid", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "bound",
             "root_task_id": "bound", "task_contract": {"input_sources": "declared"},
             "configured_subagent": {"route": {"kind": "api_model"}}}
    _messages_out, cap = _messages(env, memory, child)
    spec = cap["memory_view"]["spec"]
    assert cap["memory_view"]["role"] == "child" and spec["room_id"] == str(rooms["alpha"])
    assert spec["marks"] == "room_and_global" and not spec["story"] and not spec["room_page"] and not spec["room_lanes"]
    assert (memory.drive_root / "memory" / "chronicle").exists()  # the one capture activates, as a shared child's
    lineage_only = {**{key: value for key, value in child.items() if key != "delegation_role"},
                    "task_contract": {"input_sources": "declared", "lineage": {"delegation_role": "subagent"}}}
    _out, lineage_cap = _messages(env, memory, lineage_only)
    lineage_spec = lineage_cap["memory_view"]["spec"]
    assert lineage_cap["memory_view"]["role"] == "child" and lineage_spec["room_id"] == str(rooms["alpha"])
    assert lineage_spec["marks"] == "room_and_global" and lineage_spec["knowledge"] is False and lineage_spec == spec
    _out, widened_cap = _messages(env, memory, {**lineage_only, "memory_view": {"knowledge": True}})
    widened = widened_cap["memory_view"]["spec"]
    assert widened_cap["memory_view"]["role"] == "child" and widened["knowledge"] is True  # the explicit widen applies
    assert widened["marks"] == "room_and_global" and not widened["story"] and not widened["room_page"]


@pytest.mark.parametrize("route,story", [("api_model", True), ("agent_session", False)])
def test_a_helpers_role_line_names_exactly_what_its_request_holds(tmp_path, route, story):
    """The child (with my story) and the nanny (without): each loaded item is a section of the
    request, each unloaded one is absent from it."""
    env, memory, rooms = world(tmp_path)
    helper = {"id": "kid", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "bound",
              "root_task_id": "bound", "configured_subagent": {"id": "h", "route": {"kind": route}}}
    _a, b, c, _cap = blocks(env, memory, helper)
    line = section(c, "## Working sources")
    loaded, missing = line.split("Loaded above: ", 1)[1].split(" Not loaded: ", 1)
    alpha = f"Project Alpha [chat_id={rooms['alpha']}]"
    assert f"the page of your parent's room {alpha}" in loaded and f"## This room ({alpha})" in c
    assert ("the top level of your story" in loaded) == story == ("## My story" in b)
    assert ("the top level of your story" in missing) == (not story)
    assert "the whole knowledge index (it arrives with your first delegation)" in missing and "## Shared understanding" not in c
    assert "## Knowledge base" not in c and "knowledge_list" in missing
    assert "the knowledge outline (every note by address and title)" in loaded and "## Knowledge outline" in c
    assert "raw conversations" in missing and "### Open conversation" not in c and "## Live rooms" not in c
    # No root record gave this helper a field; its room's rows of my human are read at its start and drawn.
    assert "my human's words for this work" in loaded
    assert "· owner · room_message · chat " in section(c, "## My human's words for this work (verbatim, dated, host-attested)")


def test_the_tool_schemas_count_in_the_floor_of_every_mode(tmp_path):
    """Schemas reach the plan: the same view leaves less room for memory with them, and Nano
    counts only its own selection of them."""
    from types import SimpleNamespace

    from ouroboros import context

    env, memory, _rooms = world(tmp_path)
    task = {"type": "task", "text": "hi", **MAIN}
    core = context._capture_context_core(env, memory, task, None, None)
    schemas = [{"type": "function", "function": {"name": f"tool_{i}", "description": "d" * 4_000,
                                                 "parameters": {"type": "object", "properties": {}}}} for i in range(30)]

    def route(*_a, **_kw):
        return ({"model": "m", "provider": "p"},
                SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=1_000_000))

    def plan(tools):
        return context._build_context_fit_plan(env, core, task, preferred_mode="max", route_resolver=route,
                                               tool_schemas=tools)

    bare, loaded = plan(None), plan(schemas)
    for mode in ("max", "low"):
        assert (bare.projection(mode).memory_facts["floor"]["allowance_tokens"]
                - loaded.projection(mode).memory_facts["floor"]["allowance_tokens"]) >= 30_000
    assert (bare.projection("nano").memory_facts["floor"]["physical_allowance_tokens"]
            - loaded.projection("nano").memory_facts["floor"]["physical_allowance_tokens"]) >= 30_000
    # Unsent book forms share the selected start view, including its resident schema allowance.


def _without_reader(schemas):
    """The request leaves memory_read out: Nano's standing set carries it wherever the request has room and a contract
    permits it, so these cue tests take the case a route's schema ceiling makes, the one their note describes."""
    return [schema for schema in schemas if schema["function"]["name"] != "memory_read"]


@pytest.mark.parametrize("actor,owner", [("child", "max"), ("child", "nano"), ("root", "max"),
                                         ("child_without_selector", "max")])
def test_a_nano_floor_names_only_the_path_its_own_request_sends(tmp_path, monkeypatch, actor, owner):
    """The real path: the schemas come from the task's registry under the owner's mode, as the agent
    passes them (``initial_tool_schemas``), and the plan's Nano projection is the request. A read-only
    child carries enable_tools in every mode (#1860), so a Nano the window chose for the owner's Max
    sends it too, as the owner's Nano and a root always do: their floor says enable_tools loads
    memory_read if permitted. A child whose contract disables enable_tools sends list_available_tools
    and its own fold (compact_context, in every restricted profile and mode since #2846) alone: its
    floor names list_available_tools, never enable_tools, chronicle_write or a parent's reading."""
    from types import SimpleNamespace

    from ouroboros import context
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.memory_floor import render_view_for_mode, view_tokens
    from ouroboros.memory_view import snapshot_from_json
    from ouroboros.tool_policy import initial_tool_schemas, select_tool_schemas
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", owner)
    env, memory, _rooms = world(tmp_path)
    task = {"type": "task", "text": "hi", **(MAIN if actor == "root" else {
        "id": "kid", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "bound", "root_task_id": "bound",
        "configured_subagent": {"id": "h", "route": {"kind": "api_model"}}})}
    (tmp_path / "registry").mkdir()
    registry = ToolRegistry(repo_dir=tmp_path / "registry", drive_root=tmp_path / "registry")
    if actor != "root":
        registry._ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent")
    if actor == "child_without_selector":
        registry._ctx.task_contract = {"disabled_tools": ["enable_tools"]}
    schemas = _without_reader(initial_tool_schemas(registry, context_mode=owner))
    core = context._capture_context_core(env, memory, task, None, None)

    def plan(window):
        evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=window)
        return context._build_context_fit_plan(env, core, task, preferred_mode=owner, tool_schemas=schemas,
                                               route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))

    roomy = plan(10_000_000)  # Nano's fixed part and reserve, read off a roomy plan; then a window only Nano fits
    shortest = render_view_for_mode(snapshot_from_json(core.memory_view_json), mode="nano", owner_mode=owner,
        window_tokens=10_000_000, known_window=True, output_reserve=roomy.output_reserve_tokens, ratio=1.0,
        non_memory_tokens=10_000_000, lowered_from=None if owner == "nano" else owner,  # no room: its last view
        tool_names=select_tool_schemas(schemas, context_mode="nano").chosen)
    window = (10_000_000 - roomy.projection("nano").memory_facts["floor"]["physical_allowance_tokens"]
              + view_tokens(shortest.story) + view_tokens(shortest.room) + 50)
    start = plan(window)
    from ouroboros.context_budget import context_mode_limits
    from ouroboros.context_fit import tool_schema_tokens
    shown = start.projection(start.initial_mode)
    reserve = context_mode_limits(start.initial_mode, owner, start.output_reserve_tokens)[1]
    assert shown.calibrated_tokens + tool_schema_tokens(list(select_tool_schemas(
        schemas, context_mode=start.initial_mode).schemas)) + reserve <= window
    sent_tools = list(select_tool_schemas(schemas, context_mode="nano").schemas)
    built = roomy.reproject_for_route(window_tokens=window, known_window=True, ratio=1.0,
        output_reserve=roomy.output_reserve_tokens, tool_schemas=sent_tools, start_mode="nano",
        select_mode="nano", refused_tokens=2**31 - 1)
    assert built.initial_mode == "nano"  # both a short-room start and physical recovery keep the same reader path
    floor = section(built.messages_for("nano")[0]["content"][-1]["text"], "### Physical floor")
    sent = select_tool_schemas(schemas, context_mode="nano").chosen
    assert "memory_read" not in sent and ("enable_tools" in floor) == ("enable_tools" in sent), (sent, floor)
    # This receipt explains the reader path; it does not invite a sealing act.
    assert "chronicle_write kind=page" not in floor
    if actor == "child_without_selector":
        assert "enable_tools" not in sent and {"compact_context", "list_available_tools", "finish_task"} <= set(sent)
        assert floor.rstrip().endswith("(memory_read was not among my tools when this view was rendered; "
                                       "list_available_tools shows what this task can call)")
    else:
        assert "enable_tools" in sent and floor.rstrip().endswith("(enable_tools loads memory_read if permitted)")


@pytest.mark.parametrize("actor", ["root", "child", "child_without_selector", "root_without_reader",
                                   "child_without_reader", "root_loading_it_first", "child_loading_it_first"])
def test_an_owners_nano_that_cuts_nothing_names_its_reader_path_and_a_selection_keeps_it(tmp_path, monkeypatch, actor):
    """The owner's choice for Nano: memory_read stays on demand, with a cue. The owner's Nano in a roomy window cuts
    nothing, and the request's own schemas (``initial_tool_schemas`` under the actor's constraint) still name the
    reader's path under ``### Memory check`` -- a quiet Nano had no note at all. The owner's Max of the same work
    says nothing in Max or Low: the path is a Nano note, and those requests send memory_read wherever it is permitted.
    Then the mind selects a shorter form (compact_context with view_address) and the loop's boundary applies it
    (``_run_round_compaction``): the request that follows names the same path, where before the selection's note had
    lost it. Nano's schemas stay its own. The cue is a condition, not a grant: through the loop's own binding,
    enable_tools loads the reader for a root and a read-only child alike, and where the task's contract disables
    memory_read (``root_without_reader``, ``child_without_reader``) refuses it as hidden by policy, as the same
    contract refuses a direct read. A reader loaded before the selection (``*_loading_it_first``) is among the
    schemas the request after it sends, so that note, read from them rather than the start's, carries no cue."""
    from types import SimpleNamespace

    from ouroboros import context, loop
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.loop_round_limits import _CompactionRoundContext, _run_round_compaction
    from ouroboros.memory_floor import view_inventory
    from ouroboros.tool_policy import initial_tool_schemas, select_tool_schemas
    from ouroboros.tools.compact_context import record_context_view
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)
    env, memory, _rooms = world(tmp_path)
    root, permitted = actor.startswith("root"), not actor.endswith("_without_reader")
    first = actor.endswith("_loading_it_first")
    task = {"type": "task", "text": "hi", **(MAIN if root else {
        "id": "kid", "chat_id": 1, "delegation_role": "subagent", "parent_task_id": "bound", "root_task_id": "bound",
        "configured_subagent": {"id": "h", "route": {"kind": "api_model"}}})}
    (tmp_path / "registry").mkdir()
    registry = ToolRegistry(repo_dir=tmp_path / "registry", drive_root=tmp_path / "registry")
    if not root:
        registry._ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent")
    if actor == "child_without_selector" or not permitted:
        registry._ctx.task_contract = {"disabled_tools": ["enable_tools" if permitted else "memory_read"]}
    assert registry._is_local_readonly_subagent() is not root  # each actor is the role its name says
    schemas = _without_reader(initial_tool_schemas(registry, context_mode="nano"))
    sent = list(select_tool_schemas(schemas, context_mode="nano").schemas)
    names = [schema["function"]["name"] for schema in sent]
    catalog = [schema["function"]["name"] for schema in registry.schemas()]
    assert "memory_read" not in names and ("memory_read" in catalog) is permitted
    assert ("enable_tools" in names) is (actor != "child_without_selector")  # every other actor takes the seam below
    path = ("(enable_tools loads memory_read if permitted)" if "enable_tools" in names else
            "(memory_read was not among my tools when this view was rendered; list_available_tools shows what this "
            "task can call)")
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=10_000_000)
    core = context._capture_context_core(env, memory, task, None, None)

    def start(owner, tools):
        return context._build_context_fit_plan(env, core, task, preferred_mode=owner, tool_schemas=tools,
            route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))

    plan = start("nano", schemas)

    def floor(messages):  # the note closing the room block, to the next blank line
        text = "\n\n".join(block["text"] for block in messages[0]["content"])
        start = max(text.find("### Memory check"), text.find("### Physical floor"))
        end = text.find("\n\n", start)
        return "" if start < 0 else text[start:] if end < 0 else text[start:end]

    assert plan.initial_mode == "nano" and not plan.projection("nano").memory_facts["floor"]["mode_switch"]
    assert floor(plan.messages_for("nano")) == f"### Memory check\nAddresses this view shows read with memory_read.\n{path}"
    maxed = start("max", initial_tool_schemas(registry, context_mode="max"))
    assert maxed.initial_mode == "max" and floor(maxed.messages_for("max")) == floor(maxed.messages_for("low")) == ""
    ctx = registry._ctx
    ctx.context_fit_plan, ctx.active_context_mode = plan, "nano"
    messages = plan.messages_for("nano")
    if first:  # the mind loads the permitted reader, then selects in a round that sent it
        loop._setup_dynamic_tools(registry, sent, [], context_mode="nano")
        assert "Call schemas loaded" in registry.execute_result("enable_tools", {"tools": "memory_read"}).text
    record_context_view(ctx, messages, sent)
    eligible = [row["view_address"] for row in view_inventory(plan, "nano")
                if row["kind"] == "memory" and row["eligible"] and not row["selected"]]
    address = next(found for step in ("F2", "F5", "F4", "F3", "F6g", "F6w") for found in eligible
                   if found.split(":", 1)[0] == step)  # a real cut, never an owner row (it needs an authored note)
    assert registry.execute("compact_context", {"view_address": [address]}).startswith("Working view requested")
    after = _run_round_compaction(json.loads(json.dumps(messages)), _CompactionRoundContext(
        registry, tmp_path / "registry", tmp_path / "registry" / "logs", str(task.get("id")), 2, None,
        lambda *_a, **_kw: None, sent, lambda _candidate, _selected: {"accepted": True}))
    assert ctx._context_view_receipt["status"] == "applied", ctx._context_view_receipt
    note = floor(after)
    assert note.startswith("### Physical floor\nNano cuts for "), (address, note)
    assert note.endswith("\n" + path) is not first, (address, note)
    if first:  # the request after the selection sends memory_read: no path is left to name
        assert path not in note and "was not among my tools" not in note, note
    assert [schema["function"]["name"] for schema in sent] == names + ["memory_read"] * first  # else still on demand
    if "enable_tools" in names and not first:  # the cue's condition both ways, through the loop's binding
        loop._setup_dynamic_tools(registry, sent, [], context_mode="nano")
        loaded = registry.execute_result("enable_tools", {"tools": "memory_read"})
        assert ("memory_read" in [schema["function"]["name"] for schema in sent]) is permitted, loaded.text
        assert ("Call schemas loaded" in loaded.text) is permitted and (loaded.status == "blocked") is not permitted
        if not permitted:  # hidden by policy; a direct read with valid arguments is refused by it too, never read
            assert "memory_read — disabled by this task's contract (disabled_tools)" in loaded.text
            direct = registry.execute_result("memory_read", {"room_id": "1", "rows": True})
            assert (direct.status, direct.code) == ("blocked", "RESOURCE_CONSTRAINT_BLOCKED"), direct.text
            assert "task_contract.disabled_tools withholds 'memory_read'" in direct.text


def test_a_schema_only_change_leaves_the_nano_cue_true_of_the_view_it_was_rendered_with(tmp_path, monkeypatch):
    """A schema-only change redraws no view (compact_context with schema_names and no view_address). A read-only Nano
    child whose contract disables enable_tools loads memory_read that way: the request after it sends the reader,
    while its system block keeps the note its view was rendered with. That note states the absence as a fact of the
    tools of that rendering, which the start's schemas bear out, never of the request carrying it or of reach."""
    from types import SimpleNamespace

    from ouroboros import context, loop
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.loop_round_limits import _CompactionRoundContext, _run_round_compaction
    from ouroboros.tool_policy import initial_tool_schemas, select_tool_schemas
    from ouroboros.tools.compact_context import record_context_view
    from ouroboros.tools.registry import ToolRegistry

    monkeypatch.setenv("OUROBOROS_CONTEXT_MODE", "nano")
    monkeypatch.setattr(loop, "_emit_checkpoint_event", lambda *_a, **_kw: None)
    env, memory, _rooms = world(tmp_path)
    task = {"type": "task", "text": "hi", "id": "kid", "chat_id": 1, "delegation_role": "subagent",
            "parent_task_id": "bound", "root_task_id": "bound",
            "configured_subagent": {"id": "h", "route": {"kind": "api_model"}}}
    (tmp_path / "registry").mkdir()
    registry = ToolRegistry(repo_dir=tmp_path / "registry", drive_root=tmp_path / "registry")
    registry._ctx.task_constraint = TaskConstraint(mode="local_readonly_subagent")
    registry._ctx.task_contract = {"disabled_tools": ["enable_tools"]}
    assert "memory_read" in [s["function"]["name"] for s in initial_tool_schemas(registry, context_mode="nano")]
    schemas = _without_reader(initial_tool_schemas(registry, context_mode="nano"))
    sent = list(select_tool_schemas(schemas, context_mode="nano").schemas)
    names = [schema["function"]["name"] for schema in sent]
    assert "enable_tools" not in names and "memory_read" not in names  # finish_task is resident from the start
    assert {"compact_context", "list_available_tools", "finish_task"} <= set(names)
    evidence = SimpleNamespace(route_fp="r", status="asserted", stale=False, window_tokens=10_000_000)
    plan = context._build_context_fit_plan(env, context._capture_context_core(env, memory, task, None, None), task,
        preferred_mode="nano", tool_schemas=schemas,
        route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, evidence))
    ctx = registry._ctx
    ctx.context_fit_plan, ctx.active_context_mode = plan, "nano"
    messages = plan.messages_for("nano")
    cue = ("### Memory check\nAddresses this view shows read with memory_read.\n(memory_read was not among my tools "
           "when this view was rendered; list_available_tools shows what this task can call)")

    def system(rows):
        return "\n\n".join(block["text"] for block in rows[0]["content"])

    assert cue in system(messages)
    record_context_view(ctx, messages, sent)
    assert registry.execute("compact_context", {"working_note": "Loading the reader for one address.",
                                                "schema_names": [*names, "memory_read"]}).startswith("Working view")
    after = _run_round_compaction(json.loads(json.dumps(messages)), _CompactionRoundContext(
        registry, tmp_path / "registry", tmp_path / "registry" / "logs", "kid", 2, None,
        lambda *_a, **_kw: None, sent, lambda _candidate, _selected: {"accepted": True}))
    assert ctx._context_view_receipt["status"] == "applied", ctx._context_view_receipt
    assert sorted(schema["function"]["name"] for schema in sent) == sorted([*names, "memory_read"])  # sent next
    assert system(after) == system(messages)  # no view redrawn: the note its view was rendered with
    rendered = select_tool_schemas(json.loads(plan.start_tool_schemas_json), context_mode="nano").chosen
    assert "memory_read" not in rendered and "not among this request's tools" not in system(after)


def test_the_task_trace_keeps_the_view_fact_of_its_request(tmp_path, monkeypatch):
    import ouroboros.loop as loop
    from ouroboros.memory_inventory import VIEW_TRACE_KEY
    from ouroboros.tools.registry import ToolRegistry

    class FakeLLM:
        def default_model(self):
            return "test-model"

    monkeypatch.setattr(loop, "call_llm_with_retry",
                        lambda *_a, **_kw: ({"role": "assistant", "content": "done"}, 0.0))
    monkeypatch.setattr("ouroboros.tools.review_result.result_review_at_delivery", lambda *_a, **_kw: False)
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    facts = {"role": "integrator", "room_id": "1", "floor": {"steps": {}}, "story_status": {"folded": 0, "total": 2}}
    for given in (facts, None):
        root = tmp_path / ("with" if given else "without")
        root.mkdir()
        registry = ToolRegistry(repo_dir=root, drive_root=root)
        if given:
            registry._ctx.memory_view_facts = given
        _result, _usage, trace = loop.run_llm_loop(
            messages=[{"role": "user", "content": "hi"}], tools=registry, llm=FakeLLM(), drive_logs=root,
            emit_progress=lambda *_a, **_kw: None, incoming_messages=queue.Queue(), task_id="t1", drive_root=root)
        assert trace.get(VIEW_TRACE_KEY) == given


def _codex_wire(messages):
    from ouroboros.llm_claudexor import _request

    target = {"source": "codex", "resolved_model": "gpt-6-sol", "usage_model": "claudexor::codex=gpt-6-sol"}
    payload = _request(target, copy.deepcopy(messages), None, {"reasoning_effort": "high", "model_role": "main"})
    return payload["messages"], target


@pytest.mark.parametrize("book", [False, True])
def test_codex_keeps_identity_and_my_story_in_the_leading_system_group(tmp_path, book):
    """A', optional D and B remain system items, B as two: its shared head (identity, helpers, connections), then my
    story, which hold its bytes between them; only C becomes a notice. A page appended to my story changes the last of
    those items and none before it, so an item-end cache still reads the head (``llm_messages._item_blocks``)."""
    from ouroboros.llm_messages import HOST_CONTEXT_NOTICE_BEFORE_TASK, SHARED_HEAD_KEY
    from tests.test_memory_view_story import _page

    env, memory, _rooms = world(tmp_path)
    task = {**MAIN, **(REQUIRED if book else {})}
    messages, _cap = _messages(env, memory, task)
    wire, target = _codex_wire(messages)
    stable, c = messages[0]["content"][:-1], messages[0]["content"][-1]["text"]
    b, head = stable[-1]["text"], stable[-1][SHARED_HEAD_KEY]["chars"]
    items = [*(block["text"] for block in stable[:-1]), b[:head], b[head:]]
    boundary = len(items)
    assert [message["role"] for message in wire] == ["system"] * boundary + ["user", "user"]
    assert target["wire_layout"] == {"system_prefix_split": True, "moved_blocks": 1}
    assert [item["content"] for item in wire[:boundary]] == [[{"type": "text", "text": text}] for text in items]
    assert "## My story" in wire[boundary - 1]["content"][0]["text"] and "## My story" not in wire[boundary - 2]["content"][0]["text"]
    assert any(item["content"][0]["text"].startswith("## DEVELOPMENT.md\n") for item in wire[:boundary]) == book
    notice = wire[boundary]["content"]
    assert HOST_CONTEXT_NOTICE_BEFORE_TASK in notice and notice.endswith(c)
    assert "## My story" not in notice and "## Shared understanding" in notice

    round2 = messages + [{"role": "assistant", "content": "working"}, {"role": "user", "content": "go on"}]
    wire2, _target = _codex_wire(round2)
    assert wire2[:len(wire)] == wire

    (memory.drive_root / "memory" / "knowledge" / "overview.md").write_text(
        "# Overview\n\nWhat is true now: the cache keeps my story.\n", encoding="utf-8")
    edited, _target = _codex_wire(_messages(env, memory, task)[0])
    assert edited[:boundary] == wire[:boundary] and edited[boundary] != wire[boundary]

    _page(memory.drive_root, "1", 11, 12, text="A page appended to my story.")
    paged, _target = _codex_wire(_messages(env, memory, task)[0])
    # The story's item alone: identity, helpers and connections, the item before it, keep their bytes.
    assert paged[:boundary - 1] == wire[:boundary - 1] and paged[boundary - 1] != wire[boundary - 1]
    assert paged[boundary - 2]["content"][0]["text"] == b[:head]
    assert "A page appended to my story." in paged[boundary - 1]["content"][0]["text"]


@pytest.mark.parametrize("book", [False, True])
def test_direct_openai_and_openrouter_keep_all_stable_items_and_one_notice(tmp_path, monkeypatch, book):
    """Direct OpenAI, a wire without marks, takes B as its shared head and my story (two items); OpenRouter, whose
    marks are breakpoints, keeps every marked block one item with its mark."""
    from ouroboros.llm import LLMClient
    from ouroboros.llm_messages import HOST_CONTEXT_NOTICE_BEFORE_TASK, SHARED_HEAD_KEY

    monkeypatch.setattr(LLMClient, "_SUPPORTED_PARAMS_FETCHED", True, raising=False)
    monkeypatch.setattr("ouroboros.pricing._fetch_live_rows", lambda *_a, **_kw: {})
    env, memory, _rooms = world(tmp_path)
    messages, _cap = _messages(env, memory, {**MAIN, **(REQUIRED if book else {})})
    stable, c = messages[0]["content"][:-1], messages[0]["content"][-1]["text"]
    b, head = stable[-1]["text"], stable[-1][SHARED_HEAD_KEY]["chars"]
    assert any(block["text"].startswith("## DEVELOPMENT.md\n") for block in stable) == book
    tools = [{"type": "function", "function": {"name": "probe", "parameters": {"type": "object", "properties": {}}}}]
    client = LLMClient(api_key="unused")
    for model, key in (("openai::gpt-6-sol", "OPENAI_API_KEY"), ("openai/gpt-6-sol", "OPENROUTER_API_KEY")):
        monkeypatch.setenv(key, "unused")
        target = client._resolve_remote_target(model)
        payload = client._build_remote_kwargs(target, copy.deepcopy(messages), "high", 512, "auto", None, tools,
                                             skip_capability_fetch=True)
        client._normalize_payload_cache_ttl(target, payload)
        marked = key == "OPENROUTER_API_KEY"
        items = [*(block["text"] for block in stable[:-1]), *([b] if marked else [b[:head], b[head:]])]
        wire, boundary = payload["messages"], len(items)
        assert [message["role"] for message in wire] == ["system"] * boundary + ["user", "user"], model
        assert [message["content"][0]["text"] for message in wire[:boundary]] == items
        assert all(("cache_control" in message["content"][0]) == marked for message in wire[:boundary])
        assert all("cache_control" not in tool for tool in payload["tools"])
        assert HOST_CONTEXT_NOTICE_BEFORE_TASK in wire[boundary]["content"] and wire[boundary]["content"].endswith(c)
        assert target["wire_layout"] == {"system_prefix_split": True, "moved_blocks": 1}


def test_the_task_input_pointer_is_a_physical_rescue_and_the_floor_counts_resident_schemas(tmp_path, monkeypatch):
    """A11, #1527 (owner 2026-10-13, A). The owner's words reach Nano as text whatever the 85K target: the
    pointer replaces them only when a known fresh window cannot physically hold the Nano request (the schemas
    it sends and its reply floor) and the pointer request does fit it. A window that holds the request but not
    its work room starts with a notice and the words whole (owner 5b A). An unknown window keeps the words;
    a pointer that does not fit either, or a failed source
    write, names the impossible start. The pointer's reader reaches the end of the exact input. Route recovery
    still counts the current resident schemas without reapplying the start allowance."""
    import math
    from types import SimpleNamespace

    from ouroboros import artifacts, context, context_fit
    from ouroboros.context_budget import NANO_MIN_HEADROOM_TOKENS, OWNER_NANO_TARGET_TOKENS
    from ouroboros.tool_policy import select_tool_schemas
    from ouroboros.tools.core import _read_file
    from ouroboros.tools.registry import ToolContext

    env, memory, _rooms = world(tmp_path)
    final = "FINAL CONSTRAINT: keep the old API alive."
    task = {"type": "task", "text": "x" * 240_000 + "\n" + final, **MAIN}  # ~60K raw tokens of owner words
    core = context._capture_context_core(env, memory, task, None, None)
    big = [{"type": "function", "function": {"name": f"tool_{i}", "description": "d" * 4_000,
                                             "parameters": {"type": "object", "properties": {}}}} for i in range(30)]
    meta = [{"type": "function", "function": {"name": name, "description": "m", "parameters": {"type": "object", "properties": {}}}}
            for name in ("enable_tools", "list_available_tools")]
    heavy_meta = [{"type": "function", "function": {"name": "enable_tools", "description": "d" * 120_000,  # ~30K tokens Nano DOES send
                                                    "parameters": {"type": "object", "properties": {}}}}, meta[1]]

    def plan(tools, ratio, window=1_000_000, *, status="asserted", stale=False):
        monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: ratio)
        return context._build_context_fit_plan(env, core, task, preferred_mode="nano", tool_schemas=tools,
                                               route_resolver=lambda *_a, **_kw: ({"model": "m", "provider": "p"}, SimpleNamespace(
                                                   route_fp="r", status=status, stale=stale, window_tokens=window)))

    def total(built, tools, ratio):  # the calibrated Nano request: schemas it sends and its reply floor
        sent = context_fit.tool_schema_tokens(list(select_tool_schemas(tools, context_mode="nano").schemas))
        return math.ceil((built.nano_projection.estimated_tokens + sent) * ratio) + NANO_MIN_HEADROOM_TOKENS

    pointer = lambda built: built.nano_projection.user_content_json is not None  # noqa: E731
    # Over the target, inside a known window: the words stay text, whatever schemas or density push it there.
    assert total(plan(heavy_meta, 1.0), heavy_meta, 1.0) > OWNER_NANO_TARGET_TOKENS
    for tools, ratio in ((meta, 1.0), (meta + big, 1.0), (heavy_meta, 1.0), (heavy_meta, 0.8), (meta, 1.5)):
        assert not pointer(plan(tools, ratio)), (len(tools), ratio)
    full = total(plan(heavy_meta, 1.0), heavy_meta, 1.0)
    # A known window that cannot hold the words, and holds the pointer request: the exact source replaces them.
    window = full - 30_000
    rescued = plan(heavy_meta, 1.0, window)
    assert pointer(rescued) and total(rescued, heavy_meta, 1.0) <= window
    shown = json.loads(rescued.nano_projection.user_content_json)
    assert shown.startswith("[Exact task input source]") and final not in shown
    assert rescued.max_projection.user_content_json is None and rescued.low_projection.user_content_json is None
    locator = json.loads(shown.split("\n", 2)[2])
    stored = artifacts.read_actor_source_bytes(env.drive_root, task["id"], locator).decode("utf-8")
    assert stored == core.user_content_json  # the exact original input, never a summary
    reader = ToolContext(repo_dir=tmp_path, drive_root=env.drive_root, task_id=task["id"])
    at = stored.rindex(final)
    page = _read_file(reader, locator["path"], root="artifact_store", start_line=1, max_lines=1,
                      start_char=at, max_chars=len(final))
    assert page.endswith(final) and at > 240_000  # the reader reaches the input's last constraint
    # Owner 5b A: missing start room is a notice; the physically fitting words stay whole.
    writes = []
    store = artifacts.store_actor_source_bytes
    monkeypatch.setattr(artifacts, "store_actor_source_bytes", lambda *a, **kw: (writes.append(a) if kw.get("source_id") == "task_input" else None) or store(*a, **kw))
    short_room = plan(heavy_meta, 1.0, full + 10_000)  # holds the request, not its ~21K start work room
    assert total(short_room, heavy_meta, 1.0) <= full + 10_000
    assert not pointer(short_room) and writes == []
    assert 'Start room is smaller than requested' in short_room.nano_projection.system_content_json
    assert not pointer(plan(heavy_meta, 1.0, full + 30_000)) and writes == []  # and with the room: text, as above
    # Owner 7A: a window that cannot hold the pointer request either names the impossible frame before any send.
    # Price a genuinely impossible fixed frame, not an earlier candidate whose
    # remaining memory can still narrow when the start margin is soft.
    fixed_bound = context_fit.tool_schema_tokens(heavy_meta) + NANO_MIN_HEADROOM_TOKENS
    with pytest.raises(context_fit.MinimumViewUnfit, match="Core, assignment, resident control tools and work room") as unfit:
        plan(heavy_meta, 1.0, fixed_bound - 1)
    assert unfit.value.physical and unfit.value.deficit_tokens > 0
    # An unknown or stale window never hides the words.
    assert not pointer(plan(heavy_meta, 1.0, window, status="failed"))
    assert not pointer(plan(heavy_meta, 1.0, window, stale=True))
    monkeypatch.setattr(artifacts, "store_actor_source_bytes", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk")))
    with pytest.raises(context_fit.MinimumViewUnfit):  # no exact source: the words stay and the frame is named
        plan(heavy_meta, 1.0, window)
    monkeypatch.undo()

    # The fit on a route switch counts the resident list: the same window keeps the bare view and narrows the loaded one.
    # The huge assignment above can already exhaust every memory rung under Nano's
    # target. Give this separate route-pressure case memory it can still return.
    task = {**task, "text": "Continue the work whose exact input reader was checked above."}
    core = context._capture_context_core(env, memory, task, None, None)
    built = plan(meta, 1.0)
    resident = lambda tools: built.nano_projection.estimated_tokens + context_fit.tool_schema_tokens(tools) + NANO_MIN_HEADROOM_TOKENS  # noqa: E731
    middle = resident(meta) + 15_000
    assert resident(meta + big) > middle
    on = lambda tools, **kw: built.reproject_for_route(window_tokens=kw.pop("window", middle), known_window=True,  # noqa: E731
                                                       ratio=1.0, output_reserve=65_536, tool_schemas=tools, start_mode="nano", **kw)
    assert on(meta).nano_projection.system_content_json == built.nano_projection.system_content_json
    # Extra resident schemas put this previously fitting view under physical pressure.
    # The shared host/memory ladder narrows it and the entire schema cost remains measured.
    loaded = on(meta + big)
    assert loaded.nano_projection.memory_facts['floor']['steps']
    for step, count in built.nano_projection.memory_facts['floor']['steps'].items():
        assert loaded.nano_projection.memory_facts['floor']['steps'].get(step, 0) >= count
    assert loaded.nano_projection.estimated_tokens < built.nano_projection.estimated_tokens
    assert loaded.core == built.core
    def measured(tools):
        return context_fit.measure_main_fit(on(tools), built.messages_for("nano"), tools,
            profile="owner_nano", rendered_mode="nano", round_id="1").measurement
    assert measured(meta + big).estimated_input_tokens - measured(meta).estimated_input_tokens >= 30_000
    assert measured(meta + big).capacity_deficit_tokens > 0
    # The first request keeps the owner-mode selection: a full list is not what Nano sends there.
    assert (built.nano_projection.memory_facts["floor"]["physical_allowance_tokens"]
            == plan(meta + big, 1.0).nano_projection.memory_facts["floor"]["physical_allowance_tokens"])


def test_aggregate_range_keeps_interleaved_verbatim_rows_in_place():
    from ouroboros import memory_view as mv, memory_floor as mf
    from tests import _memory_view_synthetic as syn
    rows = [syn.spoken(i, 'ouroboros', 1000) for i in range(5)]
    snap = syn.snapshot(room_facts=syn.room(lane1=rows))
    level = mf.level_with(snap, mv.FULL_VIEW, ['F2:' + rows[i]['address'] for i in (1, 3)] + ['F7a:1'])
    text = mv.render_room(snap, level)
    assert text.index(rows[0]['line']) < text.index('2 earlier rows') < text.index(rows[2]['line']) < text.index(rows[4]['line'])
    assert rows[1]['line'] not in text and rows[3]['line'] not in text
    assert f"from='{rows[1]['address']}', to='{rows[3]['address']}'" in text


def test_a_measured_build_times_each_section_on_its_receipt(tmp_path, monkeypatch):
    """The receipt of a build inside ``measured_sections`` carries each section's wall and CPU time;
    a build outside one carries neither, and the request itself is the same. The batch read, the row
    rendering and the running-focus lookup of the other conversations each hold only their own time."""
    from ouroboros.context_timing import measured_sections
    from ouroboros.agent_task_pipeline import build_review_context
    from ouroboros import context_timing, memory_view, memory_view_conversations, skill_catalogue, task_store
    from ouroboros.focus import normalize_focus
    from tests._store_shared import seed_result
    from types import SimpleNamespace

    monkeypatch.setattr("shutil.disk_usage", lambda _path: SimpleNamespace(free=1, total=2))  # free space is dated too

    env, memory, _rooms = world(tmp_path)
    from ouroboros import config as cfg

    monkeypatch.setattr(cfg, "SETTINGS_PATH", memory.drive_root / "settings.json")
    events = memory.drive_root / "logs" / "events.jsonl"
    # A work of the alpha Project is running and has authored its focus: the other conversations name it, and their
    # running-focus lookup has a task to read.
    focus = normalize_focus("Finish the inventory check", {"reader": "get_task_result", "task_id": "alpha-live"},
                            task_id="alpha-live", authored_at="2026-09-03T00:10:00+00:00")
    seed_result(memory.drive_root, "alpha-live", {"status": "running", "project_id": "alpha", "focus": focus})
    # Skill discovery moved ahead of catalog rendering; its cost must still be
    # in installed_skills, and the always-on block and catalog share one read.
    clock = [0.0]
    discoveries = []
    discover = skill_catalogue.discover_context_skills

    def discover_skills(root):
        discoveries.append(root)
        clock[0] += 2.0
        return discover(root)

    monkeypatch.setattr(skill_catalogue, "discover_context_skills", discover_skills)
    monkeypatch.setattr(context_timing, "time", SimpleNamespace(
        perf_counter=lambda: clock[0], thread_time=lambda: clock[0] / 2))

    # The three timed operations of the other conversations run for real, each moving the clock by a step of its own,
    # so every span holds exactly its operation: 3 s for the one batch read of their open rows, 5 s for each row
    # rendered, 7 s for the one read of the running work's focus. Nothing else of theirs moves the clock.
    def stepping(seconds, real):
        def step(*args, **kwargs):
            clock[0] += seconds
            return real(*args, **kwargs)
        return step

    rows, lookups = [], []  # the rows each render pass was given, and the tasks each focus lookup was asked for
    write_lines, running_focus = memory_view_conversations._write_lines, memory_view_conversations._running_focus
    monkeypatch.setattr(memory_view, "_row_texts", stepping(3.0, memory_view._row_texts))
    monkeypatch.setattr(memory_view, "_spoken", stepping(5.0, memory_view._spoken))
    monkeypatch.setattr(task_store, "display_documents", stepping(7.0, task_store.display_documents))
    monkeypatch.setattr(memory_view_conversations, "_write_lines",
                        lambda shown, *rest: rows.append(len(shown)) or write_lines(shown, *rest))
    monkeypatch.setattr(memory_view_conversations, "_running_focus",
                        lambda root, tasks: lookups.append(sorted(tasks)) or running_focus(root, tasks))

    def receipt():
        return [json.loads(line) for line in events.read_text(encoding="utf-8").splitlines()
                if '"context_memory_view"' in line][-1]

    history = events.read_bytes() if events.exists() else b""
    # The request's queue fact is read from the task's budget root. A task naming none reads the session's
    # shared data root, where an earlier test of this worker may have left a snapshot whose age is measured
    # afresh by each build; this world's own drive holds none.
    task = {**MAIN, "budget_drive_root": str(memory.drive_root)}
    with measured_sections():
        timed_messages, _cap = _messages(env, memory, task, review_context_builder=lambda: build_review_context(env))
    timed = receipt()
    assert discoveries == [memory.drive_root]
    assert timed["sections_ms"]["installed_skills"] == 2000
    assert timed["sections_cpu_ms"]["installed_skills"] == 1000
    # One capture rendered real rows of other conversations and read the running work's focus; each named span holds
    # its own step, wall and CPU (half of it), and no other operation's.
    assert len(rows) == 1 and rows[0] >= 2 and lookups == [["alpha-live"]]
    read, render, looking = (f"memory_view.conversations.{name}" for name in ("read_rows", "render_rows", "running_focus"))
    assert [timed["sections_ms"][name] for name in (read, render, looking)] == [3000, 5000 * rows[0], 7000]
    assert [timed["sections_cpu_ms"][name] for name in (read, render, looking)] == [1500, 2500 * rows[0], 3500]
    request = json.dumps(timed_messages, ensure_ascii=False)
    assert "alpha again" in request and "beta again" in request  # the rows that were read and rendered
    assert "get_task_result(task_id='alpha-live'): Finish the inventory check" in request  # the focus that was looked up
    events.write_bytes(history)  # the second build reads the same recent events as the first
    plain_messages, _cap = _messages(env, memory, task, review_context_builder=lambda: build_review_context(env))
    assert discoveries == [memory.drive_root, memory.drive_root]
    plain = receipt()
    assert {"memory_view", "knowledge", "health", "runtime", "registry", "installed_skills",
            "drive_state", "review_records", "review_facts", "review_context", "start_bound", "fit", "total"} == {
        name for name in timed["sections_ms"] if "." not in name}  # dotted names are spans inside these
    assert {"memory_view.chronicle", "memory_view.tail", "memory_view.conversations", "memory_view.story", "fit.frame_max",
            "fit.projections", "knowledge.navigation",
            "memory_view.conversations.read_rows", "memory_view.conversations.render_rows",
            "memory_view.conversations.running_focus"} <= set(timed["sections_ms"])
    assert set(timed["sections_cpu_ms"]) == set(timed["sections_ms"])
    assert timed["sections_ms"]["total"] >= max(timed["sections_ms"].values())  # the build's own time
    assert all(isinstance(ms, int) and ms >= 0 for ms in [*timed["sections_ms"].values(), *timed["sections_cpu_ms"].values()])
    assert "sections_ms" not in plain and "sections_cpu_ms" not in plain
    # The spans stay on the receipt: both requests are the same text, apart from their capture time.
    stamp = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?([+-]\d{2}:?\d{2}|Z)?")
    assert stamp.sub("<ts>", json.dumps(timed_messages)) == stamp.sub("<ts>", json.dumps(plain_messages))
