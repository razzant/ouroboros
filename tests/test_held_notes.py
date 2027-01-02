"""Held knowledge through the ordinary request, its fit, and its continuation."""
from __future__ import annotations

from ouroboros.memory_view_job import canonical_view
import errno
import json
import os
import re
from dataclasses import make_dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from ouroboros import (context, context_budget, context_fit, context_view_facts, held_notes, knowledge, knowledge_versions,
                       memory_floor, memory_view, memory_view_events, own_time_seed)
from ouroboros.agent import _restore_saved_clocks
from ouroboros.memory_view_events import CARRIED_NAMES, CARRIED_PLACE_REVISION
from ouroboros.owner_wait import checkpoint_owner_wait, continuation_state, load_owner_wait, set_owner_wait
from ouroboros.projects_registry import create_project
from ouroboros.realtime_setup import input_from_context_plan
from ouroboros.section_floor import section_views
from ouroboros.tools.knowledge import _knowledge_read
from ouroboros.tools.registry import ToolRegistry
from ouroboros.tools.tool_context import ToolContext
from tests import _memory_view_synthetic as synthetic
from tests._held_notes_world import HEADING, RESERVE, TASK, _blocks, _core, _held, _plan, _route, _write
from tests._held_notes_world import world as world
from tests._live_world import host_world as host_world

PARTS = "## Body map (parts and addresses)"  # the Body Map at its parts, as a frame the window lowered shows it


def _heavy_map(world):
    """A resident Body Map that weighs what the whole Architecture book weighed in Max before 26.11.2026 (the stimulus
    moved from the book's bytes to the Map's): the runtime chapter's authored opening carries the old book text, so
    Max's whole Map is heavy while its parts and addresses stay short, and a frame the window lowers from Max shows
    the parts (``section_floor.lowered_maps``). Call it before the capture."""
    (world[0].repo_dir / "docs/architecture/runtime.md").write_bytes(
        ("# Runtime\n\nRuntime orientation. " + "Book text. " * 20_000
         + "\n\n## Full mechanism\n\nThe mechanism.\n").encode("utf-8"))


def _rebind(monkeypatch, ctx, plan, messages, window, *, tool_schemas=()):
    from ouroboros.loop_model_call import _rebind_context_fit_plan

    monkeypatch.setattr(context, "_context_fit_route", lambda *_a, **_kw: _route(window))
    rebound, mode = _rebind_context_fit_plan(plan, SimpleNamespace(_ctx=ctx), messages, model="fixture", use_local=False,
        start_mode=plan.initial_mode, tool_schemas=list(tool_schemas), preferred_mode=plan.preferred_mode)
    assert rebound.initial_mode == mode
    return rebound


def _cuts(plan, mode=None):
    return [(row["source_ref"]["read"]["arguments"]["topic"], row["held_note_form"])
            for row in plan.projection(mode or plan.initial_mode).memory_facts.get("host_sections_addressed", ())
            if "held_note_form" in row]


def test_default_request_is_byte_identical_and_only_recorded_claims_add_a_section(world, monkeypatch):
    for number in range(20):
        _write(world, f"ordinary-{number}", "Ordinary durable understanding.", claims=())
    with monkeypatch.context() as patch:
        patch.setattr(held_notes, "turn_sections", lambda *_a, **_kw: [])
        baseline = _plan(world)
    quiet = _plan(world)
    for mode in ("max", "low", "nano"):
        assert json.dumps(quiet.messages_for(mode)) == json.dumps(baseline.messages_for(mode))
        assert not _held(quiet, mode)
        line = context_view_facts.memory_facts(quiet, mode)
        assert line == context_view_facts.memory_facts(baseline, mode) and "held note heads" not in line
    assert quiet.core_sha256 == baseline.core_sha256
    assert all(not (world[0].drive_root / "memory" / folder).exists()
               for folder in ("knowledge_note_records", "knowledge_held_versions"))

    note = _write(world, "carried", "Adopted head.", claims=())
    authored = "---\ntype: note\nclaims: ['room:1']\n---\nAdopted head."
    note.address.path.write_bytes(authored.encode("utf-8"))
    assert not _held(_plan(world))  # a field authored outside the note writer has no adoption
    live = knowledge.read_knowledge_note(note.address)
    adopted = knowledge.write_knowledge_note(note.address, authored, writer="turn", expected_revision=live.revision)
    assert adopted.ok and adopted.current.raw == live.raw
    assert "Adopted head." in _held(_plan(world))


def test_claimed_room_reaches_parent_under_low_and_nano_and_its_helpers_by_their_carried_names(world, monkeypatch):
    project = create_project(world[0].drive_root, "nova", name="Nova")
    room = project["chat_id"]
    head = "Working Nova fact. " * 2_000
    _write(world, "nova", head, claims=(f"room:{room}",), summary="Nova's authored summary.")
    project_task = {**TASK, "project_id": project["id"], "chat_id": room}
    monkeypatch.setattr(context_budget, "OWNER_LOW_TARGET_TOKENS", 1_000)
    monkeypatch.setattr(context_budget, "OWNER_NANO_TARGET_TOKENS", 1_000)

    parent = _plan(world, 300_000, mode="low", task=project_task)
    assert parent.initial_mode == "low"
    assert parent.low_projection.memory_facts["floor"]["target_missed"]
    assert "Low's target (1,000 input tokens) is not met" in _blocks(parent)[-1]["text"]
    assert head in _held(parent) and not _cuts(parent)
    nano = _plan(world, 300_000, mode="nano", task=project_task)
    assert nano.initial_mode == "nano" and head in _held(nano) and not _cuts(nano)
    assert nano.nano_projection.memory_facts["floor"]["target_missed"] is True
    assert "Nano's target (1,000 tokens) is not met" in _blocks(nano)[-1]["text"]
    monkeypatch.setattr(context_budget, "OWNER_NANO_TARGET_TOKENS", 85_000)
    fits = _plan(world, 300_000, mode="nano", task=project_task, core=nano.core)
    assert fits.initial_mode == "nano" and _held(fits) == _held(nano) and not _cuts(fits)
    assert fits.nano_projection.memory_facts["floor"]["target_missed"] is False
    assert "Nano's target (" not in _blocks(fits)[-1]["text"]
    assert not _held(_plan(world, 300_000, mode="low"))  # Main is not the claimed room

    # A helper holds the entries its room's integrating work holds now, then the one host sentence; a helper that
    # carries no names (scheduled before the install recorded a claim) holds none.
    for role, dispatch in (("child", {}), ("nanny", {"configured_subagent": {"route": {"kind": "agent_session"}}})):
        delegated = {**project_task, "delegation_role": "subagent", **dispatch}
        for carried, held in (({}, ""), ({CARRIED_NAMES: [f"room:{room}"]}, _held(parent) + "\n\n" + held_notes.HELPER_NOTE)):
            helper = _plan(world, 300_000, mode="low", task={**delegated, "metadata": carried})
            assert helper.low_projection.memory_facts["role"] == role
            assert helper.low_projection.memory_facts["room_id"] == str(room)
            assert _held(helper) == held and not _cuts(helper)


@pytest.fixture
def actors(monkeypatch):
    from ouroboros.tools import control
    from tests.test_available_subagents_runtime import _api_row, _session_row, _settings

    monkeypatch.setattr(control, "load_settings", lambda: _settings(_api_row(), _session_row()))
    monkeypatch.setenv("OUROBOROS_MAX_SUBAGENT_DEPTH", "4")


def _scheduler(world, task_id, metadata, *, drive=None, contract=None, depth=0):
    import queue

    from ouroboros.contracts.task_contract import build_task_contract

    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=Path(drive or world[0].drive_root),
                      budget_drive_root=str(world[0].drive_root), current_task_type="task")
    ctx.task_id, ctx.task_depth, ctx.event_queue, ctx.task_metadata = task_id, depth, queue.Queue(), dict(metadata)
    ctx.task_contract = contract or build_task_contract({"id": task_id, "type": "task", "text": "Collect the figures"})
    return ctx


def _scheduled(ctx, subagent_id="api-builder", **extra):
    """One real schedule_subagent: its result and the child's record as the supervisor builds it."""
    from ouroboros.tools.control_scheduling import _schedule_task
    from supervisor.task_dispatch import build_scheduled_task_payload

    result = _schedule_task(ctx, subagent_id=subagent_id, objective="Collect the figures", expected_output="figures",
                            memory_mode="empty", **extra)
    assert not result.startswith("⚠️"), result
    event = ctx.event_queue.get_nowait()
    return result, build_scheduled_task_payload({**event, "tid": event["task_id"], "parent_id": ctx.task_id,
                                                 "text": event["objective"], "desc": event["objective"]})


def _child_scheduler(world, payload):
    return _scheduler(world, payload["id"], payload["metadata"], drive=payload["drive_root"],
                      contract=payload["task_contract"], depth=payload["depth"])


def test_a_place_turns_helpers_hold_the_place_page_read_its_room_and_pass_its_names_down(world, actors):
    """A place turn's child holds the page that claims the place's room and not Main's, reads that room's marks
    and page, keeps its owner words, and its own child carries the same names; the parent is told the names."""
    from ouroboros import owner_words
    from ouroboros.chronicle_store import ChronicleStore
    from tests._memory_inventory_shared import MIND

    route = {"provider": "chat", "account_id": "team", "conversation_id": "nova", "thread_id": ""}
    names = ["room:789", "place:team-place", "conversation:chat/team/nova"]
    _write(world, "place-page", "The place's working fact.", claims=(names[0],), title="Place page")
    _write(world, "main-page", "Main's working fact.", claims=("room:1",), title="Main page")
    store = ChronicleStore(world[0].drive_root)
    assert store.ensure_activated()["kind"] == "activation"
    store.mark({"kind": "task", "task_id": "x"}, "Mark of the place room", MIND, room_id="789")
    store.mark({"kind": "task", "task_id": "y"}, "Mark of Main", MIND, room_id="1")
    said = {"text": "Find the release figures", "source": "initial_user", "carrier": "ctx", "task_id": "place-turn",
            "ts": "2026-11-19T10:00:00+00:00", "ref": "chat 1 / msg-1"}
    turn = _scheduler(world, "place-turn", {"root_task_id": "place-turn", "presence": {
                                                "place_id": "team-place", "event": route, "place": {"revision": 7}},
                                            "focus": {"place_id": "team-place", "room_chat_id": 789, "transport": route},
                                            owner_words.FIELD: [said]})

    result, child = _scheduled(turn)
    assert child["metadata"][CARRIED_NAMES] == names
    assert child["metadata"][CARRIED_PLACE_REVISION] == 7  # the connection the turn was admitted under travels with them
    assert result.endswith(f"\nheld notes: the child carries my situation names ({', '.join(names)}); it holds the heads "
                           "of the notes that claim them and of the notes their heads link, read at its start; run here, "
                           "it then hears their head changes and the new rows of the sources they link to its exact "
                           "room; an external session hears nothing while it runs, and each of its starts, new or "
                           "continued, can carry eligible linked rows whole. Only a fresh ASK start checks a matching "
                           "catalog text limit: it refuses with ranges rather than cutting rows; otherwise the engine "
                           "can refuse the complete input (claiming now: place-page).")
    without = {**child, "metadata": {key: value for key, value in child["metadata"].items() if key != CARRIED_NAMES}}
    plans = {"carried": _plan(world, task=child), "own facts": _plan(world, task=without)}
    facts = {kind: plan.projection(plan.initial_mode).memory_facts for kind, plan in plans.items()}
    texts = {kind: _blocks(plan)[-1]["text"] for kind, plan in plans.items()}
    assert facts["carried"]["role"] == facts["own facts"]["role"] == "child"
    assert (facts["carried"]["room_id"], facts["own facts"]["room_id"]) == ("789", "1")
    assert "The place's working fact." in _held(plans["carried"]) and "Main's working fact." not in texts["carried"]
    assert not _held(plans["own facts"])
    assert "Mark of the place room" in texts["carried"] and "Mark of Main" not in texts["carried"]
    assert "Mark of Main" in texts["own facts"] and "Mark of the place room" not in texts["own facts"]
    views = {kind: plan.core.memory_view for kind, plan in plans.items()}
    assert views["carried"].owner_words == views["own facts"].owner_words  # my human's words: unchanged
    assert owner_words._HEADINGS["child"] in views["carried"].owner_words
    assert "Find the release figures" in views["carried"].owner_words

    _result, grandchild = _scheduled(_child_scheduler(world, child))
    assert grandchild["metadata"][CARRIED_NAMES] == names
    assert grandchild["metadata"][CARRIED_PLACE_REVISION] == 7  # a helper passes on its carried admission
    assert "The place's working fact." in _held(_plan(world, task=grandchild))


def test_a_declared_child_holds_no_head_and_its_receipt_names_the_omission_only_where_a_note_claims_its_room(world):
    from ouroboros.subagent_work_order import input_source_selection_receipt, work_order_fingerprint

    project = create_project(world[0].drive_root, "nova", name="Nova")
    room = project["chat_id"]
    declared = {**TASK, "id": "declared-child", "project_id": project["id"], "chat_id": room, "delegation_role": "subagent",
                "configured_subagent": {"route": {"kind": "api_model"}}, "metadata": {CARRIED_NAMES: [f"room:{room}"]},
                "task_contract": {"objective": "Judge the release", "input_sources": "declared"}}

    def receipt(plan):
        return json.loads(_blocks(plan)[-1]["text"].split("## Input source selection\n\n", 1)[1].split("\n\n", 1)[0])

    fingerprint = work_order_fingerprint(declared)
    quiet = receipt(_plan(world, task=declared))  # no note claims the room: the receipt as it was
    assert quiet == input_source_selection_receipt(declared, native=True)
    _write(world, "nova", "Nova working head.", claims=(f"room:{room}",))
    plan = _plan(world, task=declared)
    claimed = receipt(plan)
    assert claimed["omitted_automatic"] == [*quiet["omitted_automatic"], "the heads of the knowledge notes that claim "
                                            "this work's room, and of the notes their heads link, which a shared "
                                            "child holds: nova"]
    assert {**claimed, "omitted_automatic": quiet["omitted_automatic"]} == quiet
    assert not _held(plan) and "Nova working head." not in json.dumps(plan.messages_for(plan.initial_mode))
    assert work_order_fingerprint(declared) == fingerprint  # the omission is named outside the work order
    shared = {**declared, "task_contract": {"objective": "Judge the release"}}
    assert "Nova working head." in _held(_plan(world, task=shared))


def test_a_declared_start_whose_shelf_cannot_be_listed_names_no_omission_and_keeps_the_rest(world, monkeypatch):
    """A declared helper's start lists the global shelf once. Listed, its native receipt and its session's memory
    delivery name the heads it leaves out; unlisted (EIO), the native request still builds and the delivery keeps
    its marks, naming no omission, as starts did before helpers held heads."""
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.subagent_work_order import session_memory_references
    from tests._memory_inventory_shared import MIND

    _write(world, "main-page", "Main working head.")
    store = ChronicleStore(world[0].drive_root)
    assert store.ensure_activated()["kind"] == "activation"
    store.mark({"kind": "task", "task_id": "x"}, "Keep the local time zone", MIND, room_id="1")
    contract = {"objective": "Judge the release", "input_sources": "declared"}
    native = {**TASK, "id": "declared-child", "delegation_role": "subagent", "task_contract": contract,
              "configured_subagent": {"route": {"kind": "api_model"}}, "metadata": {CARRIED_NAMES: ["room:1"]}}
    session = _scheduler(world, "declared-session", {CARRIED_NAMES: ["room:1"]}, contract=contract)

    def starts():
        plan = _plan(world, task=native)
        return json.dumps(plan.messages_for(plan.initial_mode)), session_memory_references(session)

    request, delivery = starts()
    assert "which a shared child holds: main-page" in request
    assert "because its input is declared: main-page.]" in delivery and "Keep the local time zone" in delivery

    def unlisted(*_args, **_kwargs):
        raise OSError(errno.EIO, "the shelf listing failed")

    monkeypatch.setattr(knowledge, "inventory_knowledge", unlisted)
    request, delivery = starts()
    assert "Knowledge navigation unavailable: OSError" in request and "which a shared child holds" not in request
    assert "Knowledge navigation unavailable: OSError" in delivery and "Keep the local time zone" in delivery
    assert "because its input is declared" not in delivery and "could not be read here" not in delivery


def test_shared_session_names_unread_heads_even_when_navigation_loads(world, monkeypatch):
    from ouroboros import held_note_sources
    from ouroboros.subagent_work_order import session_memory_references

    _write(world, "main-page", "Working head must not masquerade as delivered.")
    session = _scheduler(world, "session", {CARRIED_NAMES: ["room:1"]})

    def unavailable(*_args, **_kwargs):
        raise OSError(errno.EIO, "the selected heads were not readable")

    monkeypatch.setattr(held_notes, "held_selection", unavailable)
    selection = held_note_sources.session_selection(session)
    prompt_heads = []
    instructions = session_memory_references(session, prompt_heads=prompt_heads, selection=selection)
    assert "main-page" in instructions and "Knowledge navigation unavailable" not in instructions
    assert "[Host: some claimed or linked note heads could not be read (OSError).]" in instructions
    assert "Working head must not masquerade" not in instructions and not prompt_heads
    assert session._session_held_heads is None


def test_a_zero_character_head_reaches_the_parents_receipt_and_the_overview_reference_does_not(world):
    """A claimed note that starts with `## Details` holds a zero-character head: its session start names its title
    and revision, and its start row and the run's terminal receipt name it as ``{topic, revision, chars: 0}`` beside
    a head with text, with no empty blob and no reference for it; the overview's reference is no sent head."""
    from ouroboros import delegate_custody as custody
    from ouroboros.delegate_invocation import invocation_record
    from ouroboros.delegate_terminal import terminal_custody_disclosure
    from ouroboros.subagent_work_order import session_memory_references

    root = world[0].drive_root
    details = _write(world, "details", "## Details\n\nBelow the head.\n", title="Details page")
    plain = _write(world, "plain", "Plain head.\n\n## More\n")
    _write(world, knowledge.OVERVIEW_TOPIC, "The shared understanding.")
    session = _scheduler(world, "session", {CARRIED_NAMES: ["room:1"]})
    body = {"prompt": "Build", "instructions": session_memory_references(session)}
    assert "### Details page\n" in body["instructions"] and "Shared understanding reference." in body["instructions"]
    facts = [{"topic": "details", "revision": details.revision, "chars": 0},
             {"topic": "plain", "revision": plain.revision, "chars": len("Plain head.\n\n")}]
    assert [{key: head[key] for key in ("topic", "revision", "chars")} for head in session._session_held_heads] == facts
    custody._CUSTODY.clear()
    assert custody.record_start_requested(root, run_id="", task_id="session", invocation_id="inv", idempotency_key="inv",
                                          max_seconds=60, request=body, project_id="", project_owned=False,
                                          route="codex", held_heads=session._session_held_heads)
    assert custody.record_started(root, custody.RunCustody(run_id="run", task_id="session", route_id="codex",
                                                           invocation_id="inv"))
    assert custody.emit(root, custody.SETTLED, {"run_id": "run", "task_id": "session", "state": "succeeded"})
    (row,) = [row for row in custody.custody_rows(root) if row.get("type") == custody.START_REQUESTED]
    receipt = terminal_custody_disclosure(root, "session")["terminal_runs"][0]
    assert row["held_heads"] == receipt["held_heads"] == facts and invocation_record(root, "inv")["request"] == body
    assert len(list((root / "observability" / "blobs").glob("*.txt.gz"))) == 1  # the plain head's text alone
    custody._CUSTODY.clear()


def test_with_no_recorded_claim_helpers_carry_the_names_silently_and_hold_nothing(world, actors, monkeypatch):
    """No claim on the install: the parent is told nothing and nothing is held, so a helper's start is byte-equal to
    one built without held heads at all, for a child and a nanny, in a Project room and in a place turn's room; the
    names still travel, so a claim written while the helper waits or runs reaches it (``held_note_relay``)."""
    from ouroboros.memory_view_events import helper_names

    project = create_project(world[0].drive_root, "nova", name="Nova")
    for number in range(3):
        _write(world, f"ordinary-{number}", "Ordinary durable understanding.", claims=())
    route = {"provider": "chat", "account_id": "team", "conversation_id": "nova", "thread_id": ""}
    parents = (_scheduler(world, "project-root", {"root_task_id": "project-root"}),
               _scheduler(world, "place-turn", {"root_task_id": "place-turn", "presence": {"place_id": "p", "event": route},
                                                "focus": {"place_id": "p", "room_chat_id": 789, "transport": route}}))
    parents[0].project_id = project["id"]
    for parent in parents:
        for subagent_id in ("api-builder", "session-builder"):
            result, child = _scheduled(parent, subagent_id=subagent_id)
            assert "held notes:" not in result
            assert child["metadata"][CARRIED_NAMES] == list(helper_names(parent, world[0].drive_root))
            with monkeypatch.context() as patch:
                patch.setattr(held_notes, "turn_sections", lambda *_a, **_kw: [])
                baseline = _plan(world, task=child)
            plan = _plan(world, task=child)
            assert json.dumps(plan.messages_for(plan.initial_mode)) == json.dumps(baseline.messages_for(baseline.initial_mode))


OWN_WAKE = {"initiator": "consciousness", "usage_category": "consciousness", "wake_cause": "own_clock",
            "consciousness_cause": "own", "work_kind": "consciousness", "consciousness_autonomy": "act"}
WAKE_TURN = {**TASK, "id": "wake-turn", "text": "[Wake-up · heartbeat]", "_is_direct_chat": True, "metadata": OWN_WAKE}


def test_a_note_claiming_wake_stands_in_each_own_clock_wake_and_not_in_main_or_the_wakes_helper(world, actors,
                                                                                                monkeypatch):
    """With no note claiming ``wake`` a wake's request is byte for byte the one built without the name; a note that
    claims it stands whole in the wake's request beside Main's notes, and not in a Main turn's or in that of a helper
    the wake schedules, which carries Main's room only."""
    _write(world, "main-page", "Main's working fact.", claims=("room:1",))
    with monkeypatch.context() as patch:
        patch.setattr(memory_view_events, "is_own_clock_wake", lambda _facts: False)  # the names as they were
        before = _plan(world, task=WAKE_TURN)
    quiet = _plan(world, task=WAKE_TURN)
    for mode in ("max", "low", "nano"):
        assert json.dumps(quiet.messages_for(mode)) == json.dumps(before.messages_for(mode))
    assert "Main's working fact." in _held(quiet) and "'wake'" not in _held(quiet)

    _write(world, "own-time", "What I return to on my own clock.", claims=("wake",), title="My own time")
    held = _held(_plan(world, task=WAKE_TURN))
    assert "What I return to on my own clock." in held and "Matched claims: 'wake'" in held
    assert "Main's working fact." in held
    main = _plan(world)
    assert "Main's working fact." in _held(main)
    assert "What I return to on my own clock." not in json.dumps(main.messages_for(main.initial_mode))

    _result, child = _scheduled(_scheduler(world, "wake-turn", OWN_WAKE))
    assert child["metadata"][CARRIED_NAMES] == ["room:1"]
    helper = _plan(world, task=child)
    assert "Main's working fact." in _held(helper)
    assert "What I return to on my own clock." not in json.dumps(helper.messages_for(helper.initial_mode))


def test_reviewers_councils_safety_and_writers_never_reach_the_held_heads():
    """Workers and called sessions receive held heads. Updates join the ordinary round, live input, or delegated
    start; the separate review, council, Safety, chooser and memory-writer requests have no such producer."""
    repo = Path(held_notes.__file__).resolve().parents[1]
    sources = {path.relative_to(repo).as_posix(): path.read_text(encoding="utf-8")
               for folder in ("ouroboros", "supervisor") for path in (repo / folder).rglob("*.py")}
    seams = {"import build_llm_messages": {"ouroboros/agent.py"},
             "held_notes.turn_sections(": {"ouroboros/context.py"},
             "session_selection(": {"ouroboros/held_note_sources.py", "ouroboros/subagent_work_order.py",
                                     "ouroboros/tools/delegate.py",
                                     "ouroboros/delegate_pending.py"},  # the pending send's one recheck of its recorded heads
             "append_held_changes(": {"ouroboros/held_note_relay.py", "ouroboros/live_context_view.py"},
             "held_note_relay.append_round_changes(": {"ouroboros/loop_round_limits.py"},
             "session_memory_references(": {"ouroboros/subagent_work_order.py"},
             "session_host_references(": {"ouroboros/subagent_work_order.py"},
             "session_host(": {"ouroboros/subagent_work_order.py", "ouroboros/tools/delegate.py"}}
    for needle, owners in seams.items():
        assert {path for path, text in sources.items() if needle in text} == owners, needle


def test_place_matches_are_exact_and_the_note_keeps_fenced_lines_and_crlf(world, monkeypatch):
    monkeypatch.setattr("ouroboros.return_facts.turn_sections", lambda *_a, **_kw: ["## Facts at this owner turn"])
    route = {"provider": "chat", "account_id": "team", "conversation_id": "nova", "thread_id": "t/1"}
    place = {"focus": {"place_id": "team-place", "room_chat_id": 789, "transport": route}}
    claims = ("place:team-place", "thread:chat/team/nova/t%2F1", "conversation:chat/Team/nova")
    head = "# Nova\r\n\r\n\x60\x60\x60\x60md\r\n## Within backticks\r\n\x60\x60\x60\r\n## Still in code\r\n\x60\x60\x60\x60\r\n" \
           "~~~\r\n## Within tildes\r\n~~~\r\n  ## Indented line stays\r\n"
    note = _write(world, "work/nova", head + "## Archived detail\r\nOLD BODY", claims=claims, title="Nova team")
    _write(world, "team", "No second channel.", claims=("conversation:chat/team/other",))
    task = {**TASK, "metadata": place}
    plan = _plan(world, task=task)
    block = _blocks(plan)[-1]["text"]
    assert block.index("## Facts at this owner turn") < block.index(HEADING)
    held = _held(plan)
    assert held.count("### Nova team") == 1 and "memory/knowledge/work/nova.md" in held
    assert note.revision in held and held.count("Exact reader:") == 1
    assert "'place:team-place', 'thread:chat/team/nova/t%2F1'" in held
    assert "conversation:chat/Team/nova" not in held and "No second channel." not in held
    assert held.endswith(head) and "Archived detail" not in held and "OLD BODY" not in held
    assert plan.messages_for(plan.initial_mode)[-1] == {"role": "user", "content": TASK["text"]}
    assert not _held(_plan(world))


def test_overview_is_only_a_reference_and_inactive_or_malformed_notes_hold_nothing(world):
    overview = _write(world, "overview", "Shared head.\n## Past orientation\nStill shared in full.")
    archived = _write(world, "inactive", "Archived body.")
    result = knowledge.write_knowledge_note(archived.address, "", mode="archive", reason="No longer in force",
                                            expected_revision=archived.revision)
    assert result.ok
    malformed = _write(world, "malformed", "Syntactically valid a moment ago.")
    malformed.address.path.write_bytes(b"---\nclaims: [\n---\nMalformed body.")
    project = create_project(world[0].drive_root, "private", name="Private")
    _write(world, "separate", "Project shelf body.", scope=f"project:{project['id']}")
    _write(world, "active", "Head without a heading.")

    plan = _plan(world, task={**TASK, "project_id": project["id"]},
                 core=_core(world, {**TASK, "project_id": project["id"], "memory_view": {"room_id": "1"}}))
    dynamic, held = _blocks(plan)[-1]["text"], _held(plan)
    assert dynamic.count("Shared head.\n## Past orientation\nStill shared in full.") == 1
    assert "Shared head." not in held and "Shared understanding reference." in held
    assert f"knowledge_read(topic='overview', scope='global', version='{overview.revision}')" in held
    assert "source metadata unavailable; read the original note" in dynamic
    assert all(word not in held for word in ("inactive", "malformed", "separate", "Project shelf body."))
    assert "Head without a heading." in held


def test_claims_and_lifecycle_are_checked_on_the_bytes_that_supply_the_head(world, monkeypatch):
    active = _write(world, "active", "Still claimed.")
    edited = _write(world, "edited", "Former room head.")
    archived = _write(world, "archived", "Former active head.")
    malformed = _write(world, "malformed", "Former readable head.")
    lookup = knowledge.active_claims

    def after_inventory(*args, **kwargs):
        result = lookup(*args, **kwargs)
        edited.address.path.write_bytes(edited.raw.replace(b"room:1", b"room:2"))
        archived.address.path.write_bytes(archived.raw.replace(b"type: note", (
            b"type: note\narchive: {at: '2026-11-18', reason: 'Moved into history'}")))
        malformed.address.path.write_bytes(malformed.raw.replace(b"type: note", b"type: ["))
        return result

    monkeypatch.setattr(knowledge, "active_claims", after_inventory)
    held = _held(_plan(world))
    assert active.revision in held and "Still claimed." in held
    assert "Former " not in held


def _entries(core):
    return {part.topic: part for part in core.dynamic_sections if isinstance(part, held_notes.HeldNoteSection)}


def test_a_link_in_a_claimed_head_brings_that_head_whole_under_max_and_a_selected_low_or_nano(world, monkeypatch):
    head = "How to work with Sasha. " * 300 + "\n"
    sasha = _write(world, "people/sasha", head + "## History\n\nOlder words.\n", claims=(), title="Sasha",
                   summary="Sasha's summary.")
    _write(world, "work/nova", "What is true of Nova; see [Sasha](../people/sasha.md).\n\n## History\n", title="Nova")
    _write(world, "people/nina", "How to work with Nina.\n", claims=())
    _write(world, "work/other", "Another work; see [Nina](../people/nina.md).\n", claims=(), title="Other")
    entry = ("### Sasha\n\nGlobal note: memory/knowledge/people/sasha.md\n"
             "Linked from the head of Nova (memory/knowledge/work/nova.md), held by 'room:1'\n"
             f"Revision: {sasha.revision}\nExact reader: knowledge_read(topic='people/sasha', scope='global', "
             f"version={sasha.revision!r})\n\n" + head)
    monkeypatch.setattr(context_budget, "OWNER_LOW_TARGET_TOKENS", 1_000)
    monkeypatch.setattr(context_budget, "OWNER_NANO_TARGET_TOKENS", 1_000)
    for mode in ("max", "low", "nano"):
        plan = _plan(world, 300_000, mode=mode)
        assert plan.initial_mode == mode and not _cuts(plan)
        assert _held(plan).endswith("\n\n" + entry)  # whole, after the claimed head that links it
        assert "Older words." not in _held(plan) and "How to work with Nina." not in _held(plan)
    assert plan.nano_projection.memory_facts["floor"]["target_missed"]
    assert _entries(plan.core)["people/sasha"].carried_by == ("work/nova",)


def test_only_a_claimed_heads_own_links_carry_one_hop_and_what_holds_nothing_is_named_under_it(world):
    """Nothing carries from below the first `## ` line, a fenced block, a code span or an indented code block, from a
    linked head (a second hop) or from the overview; a link to a missing, archived or project-shelf note is named in
    one line under the head that links it, and a link to that head itself, or to the overview, which stands in its
    own place, is neither: an unclaimed overview gets no entry, a claimed one no link reason."""
    project = create_project(world[0].drive_root, "nova", name="Nova")
    _write(world, "shelf-note", "A project note.", claims=(), scope=f"project:{project['id']}")
    old = _write(world, "old", "An archived page.", claims=())
    assert knowledge.write_knowledge_note(old.address, "", mode="archive", reason="Out of use.",
                                          expected_revision=old.revision).ok
    _write(world, "near", "One hop away; it links [far](far.md).", claims=())
    for topic in ("far", "fenced", "spanned", "indented", "below", "from-overview"):
        _write(world, topic, f"Only linked as {topic}.", claims=())
    _write(world, "hub", "Hub head: [near](near.md), [gone](gone.md), [old](old.md), [self](hub.md), "
           f"[shared](overview.md), [shelf](../../projects/{project['id']}/knowledge/shelf-note.md).\n"
           "`[spanned](spanned.md)`\n\n"
           "```\n[fenced](fenced.md)\n## inside the fence\n```\n\n    [indented](indented.md)\n\n"
           "## History\n\n[below](below.md)\n", title="Hub")
    overview = _write(world, "overview", "Shared head: [from-overview](from-overview.md).", claims=())
    assert re.findall(r"^Global note: memory/knowledge/(.+)\.md$", _held(_plan(world)), re.M) == ["hub", "near"]
    _write(world, "overview", "Shared head: [from-overview](from-overview.md).", revision=overview.revision)
    held = _held(_plan(world))
    assert re.findall(r"^Global note: memory/knowledge/(.+)\.md$", held, re.M) == ["hub", "overview", "near"]
    assert held.count("Linked from the head of Hub") == 1 and "Linked from the head of Hub" in held.split("### near")[1]
    assert held.count("Linked from this head, not held: ") == 1
    assert ("Matched claims: 'room:1'\nLinked from this head, not held: memory/knowledge/gone.md (no such note), "
            f"memory/knowledge/old.md (archived), projects/{project['id']}/knowledge/shelf-note.md (project shelf)\n"
            "Revision: ") in held
    assert "One hop away" in held and "Only linked as" not in held


def test_a_cycle_and_a_diamond_hold_each_note_once_and_name_every_reason(world):
    _write(world, "a", "A head links [b](b.md).", title="A")
    _write(world, "b", "B head links back to [a](a.md) and on to [d](d.md).", claims=(), title="B")
    _write(world, "c", "C head links [b](b.md) and [a](a.md).", title="C")
    _write(world, "d", "D head, a second hop.", claims=())
    plan = _plan(world)
    held = _held(plan)
    assert re.findall(r"^### (.+)$", held, re.M) == ["A", "C", "B"] and "D head" not in held
    assert ("### A\n\nGlobal note: memory/knowledge/a.md\nMatched claims: 'room:1'\n"
            "Linked from the head of C (memory/knowledge/c.md), held by 'room:1'\nRevision: ") in held
    assert ("### B\n\nGlobal note: memory/knowledge/b.md\n"
            "Linked from the head of A (memory/knowledge/a.md), held by 'room:1'\n"
            "Linked from the head of C (memory/knowledge/c.md), held by 'room:1'\nRevision: ") in held
    assert {topic: part.carried_by for topic, part in _entries(plan.core).items()} == {"a": (), "c": (), "b": ("a", "c")}


def test_six_claims_and_one_claim_whose_head_links_the_rest_hold_the_same_heads(world):
    """The owner's first circle either way: six notes that each claim the room, or the work's note alone claiming it
    with its head linking the other five. The heads are the same text; a label differs only by its reason lines."""
    others = ("joi", "sasha", "nina", "people-others", "tools")
    nova = "What is true of Nova. " * 40 + "\n\n" + " ".join(f"[{topic}]({topic}.md)" for topic in others) + "\n"
    written = {}

    def install(each_claims):
        for topic in ("nova", *others):
            current = written.get(topic)
            written[topic] = _write(world, f"circle/{topic}", nova if topic == "nova" else f"What stands on {topic}. " * 40,
                                    claims=("room:1",) if topic == "nova" or each_claims else (), title=topic.title(),
                                    revision=current.revision if current else None)
        return _entries(_core(world))

    def label(part):  # without the section heading, the reason lines and the revision its own YAML gives
        return [line for line in part.window_label.removeprefix(HEADING + "\n\n").splitlines()
                if not line.startswith(("Matched claims: ", "Linked from ", "Revision: ", "Exact reader: "))]

    one, six = install(False), install(True)  # an overwrite keeps the YAML fields it omits: claims are added second
    assert sorted(six) == sorted(one) == sorted(f"circle/{topic}" for topic in ("nova", *others))
    for topic, part in six.items():
        assert part.full_text[len(part.window_label):] == one[topic].full_text[len(one[topic].window_label):]
        assert label(part) == label(one[topic])
    for topic in others:
        reason = "Linked from the head of Nova (memory/knowledge/circle/nova.md), held by 'room:1'\n"
        assert reason in six[f"circle/{topic}"].window_label and reason in one[f"circle/{topic}"].window_label
        assert "Matched claims" in six[f"circle/{topic}"].window_label
        assert "Matched claims" not in one[f"circle/{topic}"].window_label
        assert (six[f"circle/{topic}"].carried_by, one[f"circle/{topic}"].carried_by) == ((), ("circle/nova",))


def test_links_without_a_recorded_claim_add_nothing_to_the_request_or_the_store(world, monkeypatch):
    for number in range(6):
        _write(world, f"linked-{number}", f"Linked understanding; see [next](linked-{(number + 1) % 6}.md).", claims=())
    with monkeypatch.context() as patch:
        patch.setattr(held_notes, "turn_sections", lambda *_a, **_kw: [])
        baseline = _plan(world)
    plain = _plan(world)
    for mode in ("max", "low", "nano"):
        assert json.dumps(plain.messages_for(mode)) == json.dumps(baseline.messages_for(mode))
    current = knowledge.read_knowledge_note(knowledge.resolve_knowledge_address(world[0].drive_root, "linked-0", "global"))
    _write(world, "linked-0", "Rewritten; see [next](linked-1.md).", claims=(), revision=current.revision)
    assert all(not (world[0].drive_root / "memory" / folder).exists()
               for folder in ("knowledge_note_records", "knowledge_held_versions"))


# A held entry's fields in every build from P1 (bcd912017) to step 2 (ff85e901d), read from ff85e901d's
# ``HeldNoteSection``: those builds restore an entry with ``HeldNoteSection(**entry)``, which refuses any other key.
PREVIOUS_ENTRY_FIELDS = ("section_id", "full_text", "operative_view", "reader", "topic", "revision", "window_label",
                         "summary", "outline_has_summary", "index_has_summary", "source_chars", "index_row",
                         "reader_restriction")


def test_a_restored_capture_replays_the_linked_heads_exactly_after_the_target_changed(world):
    """A restored capture replays the heads it saved, carriers included, after a note changed. It also resumes on the
    build before this one (a Rollback), and here when a later build saved it with a field this build does not know."""
    previous = make_dataclass("PreviousHeldNoteSection", PREVIOUS_ENTRY_FIELDS)  # refuses an unknown key, as there
    sasha = _write(world, "people/sasha", "Sasha before the wait.", claims=(), title="Sasha")
    nova = _write(world, "work/nova", "Nova, before it links.", title="Nova")
    claimed = held_notes.continuation_capture(_plan(world, mode="low"), "low")[held_notes.CAPTURE_KEY]
    _write(world, "work/nova", "Nova links [Sasha](../people/sasha.md).", title="Nova", revision=nova.revision)
    first = _plan(world, mode="low")
    saved = json.loads(json.dumps({**held_notes.continuation_capture(first, "low"), "messages": None,
                                   "tool_schemas": None}))
    capture = saved[held_notes.CAPTURE_KEY]
    assert sorted(claimed) == ["companions", "entries", "frame", "receipts"]  # no head carried: no carriage beside
    assert capture["carried"] == {"held_note:people/sasha": ["work/nova"]}
    entries = [*claimed["entries"], *held_notes.restored_capture(saved)["entries"]]
    assert {tuple(entry) for entry in entries} == {PREVIOUS_ENTRY_FIELDS}  # what the build before saves, key for key
    assert [previous(**entry).topic for entry in entries] == ["work/nova", "work/nova", "people/sasha"]  # its restore

    _write(world, "people/sasha", "Sasha after the wait.", claims=(), title="Sasha", revision=sasha.revision)
    assert "Sasha after the wait." in _held(_plan(world, mode="low"))
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    later = {**saved, held_notes.CAPTURE_KEY: {**capture, "carried": {}, "entries": [  # carriage in the entry, a new field
        {**entry, "carried_by": capture["carried"].get(entry["section_id"], []), "added_later": True}
        for entry in capture["entries"]]}}
    for state in (saved, later):
        ctx._held_note_capture = held_notes.restored_capture(state)
        replayed = _plan(world, mode="low", ctx=ctx)
        assert _held(replayed) == _held(first) and "Sasha before the wait." in _held(replayed)
        assert {topic: part.carried_by for topic, part in _entries(replayed.core).items()} == {
            "work/nova": (), "people/sasha": ("work/nova",)}


def test_a_linked_head_yields_to_the_window_before_any_claimed_head(world):
    """Down a sweep of windows the linked head is the first to step to its summary and the claimed head with a
    summary follows; no head steps while an index or the registry can still take its outline. At the emergency floor
    the linked head is the first to keep only its reader (`c`, without a summary, stays whole until then)."""
    _write(world, "a", "Head a. " * 5_000 + "\n\nIt links [z](z.md).\n", summary="Authored telling of a.")
    _write(world, "c", "Head c. " * 5_000)
    _write(world, "z", "Head z. " * 5_000, claims=(), summary="Authored telling of z.")
    _write(world, "ordinary", "An unclaimed note.", claims=(), summary="Whole index only. " * 8_000)
    captured = _core(world)
    seen = []
    for window in range(196_000, 8_000, -4_000):
        plan = _plan(world, window, core=captured)
        cuts = tuple(_cuts(plan))
        assert not cuts or not _untaken_outlines(plan), window
        if cuts not in seen:
            seen.append(cuts)
    assert [cuts for cuts in seen if all(form == "summary" for _topic, form in cuts)] == [
        (), (("z", "summary"),), (("z", "summary"), ("a", "summary"))]
    emergency = dict(next(cuts for cuts in seen if any(form == "reader" for _topic, form in cuts)))
    assert emergency["z"] == "reader", emergency


def test_a_linked_head_without_a_summary_still_yields_before_the_claimed_head(world):
    """A head only a link holds yields first even without an authored summary: it keeps only its exact reader, marked
    as such, while the claimed heads stand; then the claimed head with a summary steps to it. A claimed head without
    one (`c`) still stays whole until the emergency floor, whose marker is its own."""
    _write(world, "a", "Head a. " * 5_000 + "\n\nIt links [z](z.md).\n", summary="Authored telling of a.")
    _write(world, "c", "Head c. " * 5_000)
    _write(world, "z", "Head z. " * 5_000, claims=())  # carried, no authored summary
    _write(world, "ordinary", "An unclaimed note.", claims=(), summary="Whole index only. " * 8_000)
    captured, seen = _core(world), {}
    for window in range(196_000, 8_000, -4_000):
        plan = _plan(world, window, core=captured)
        seen.setdefault(tuple(_cuts(plan)), plan)
    order = list(seen)
    assert order[1:3] == [(("z", "reader"),), (("z", "reader"), ("a", "summary"))], order  # not `a` first
    first = _held(seen[order[1]])
    assert "Head z. Head z." not in first and "Head a. " * 5_000 in first and "Head c. " * 5_000 in first
    assert "\n\n[Head omitted for the physical window: this note has no authored summary.]" in first
    claimed_first = next(cuts for cuts in order if "c" in dict(cuts))
    assert dict(claimed_first)["a"] == "reader", order  # c yields only at the emergency floor, after a's summary
    floor = _held(seen[claimed_first])
    assert floor.count("[Head omitted at the physical window's emergency floor.]") == len(claimed_first) - 1


def test_a_linked_head_whose_summary_saves_no_room_keeps_only_its_reader_before_the_claimed_head(world):
    """Three heads only a link holds: `y`, whose authored summary is short, steps to it; `x`, whose summary is shorter
    than its head but whose summary form (the summary beside its own marker) is not, and `z`, whose summary is as
    long as its head, keep only their exact readers, marked with why, before the claimed `a` steps."""
    shorter = ("Telling of x. " * 3_000)[:39_960]
    assert len(shorter) < len("Head x. " * 5_000)
    _write(world, "a", "Head a. " * 5_000 + "\n\nIt links [x](x.md), [y](y.md) and [z](z.md).\n",
           summary="Authored telling of a.")
    _write(world, "x", "Head x. " * 5_000, claims=(), summary=shorter)
    _write(world, "y", "Head y. " * 5_000, claims=(), summary="Authored telling of y.")
    _write(world, "z", "Head z. " * 5_000, claims=(), summary="Telling of z, as long as its head. " * 1_150)
    _write(world, "ordinary", "An unclaimed note.", claims=(), summary="Whole index only. " * 8_000)
    captured, seen = _core(world), {}
    for window in range(196_000, 8_000, -4_000):
        plan = _plan(world, window, core=captured)
        seen.setdefault(tuple(_cuts(plan)), plan)
    order = list(seen)
    steps = [("x", "reader"), ("y", "summary"), ("z", "reader"), ("a", "summary")]
    assert order[1:5] == [tuple(steps[:count]) for count in range(1, 5)], order
    held = _held(seen[order[3]])
    assert "Head a. " * 5_000 in held and "Head x. Head x." not in held and "Head z. Head z." not in held
    assert "Telling of x" not in held and "Telling of z" not in held
    assert held.count("\n\n[Head omitted: its summary form saves no room.]") == 2


def _index(plan, mode=None):
    """The form of the global knowledge index in this request: ``whole``, or the ``outline`` the window chose."""
    text = _blocks(plan, mode)[-1]["text"]
    return "outline" if "Outline: every active note" in text else "whole"


def _untaken_outlines(plan, mode=None):
    """The indexes and the registry of this frame that stand whole though the window could take their outline."""
    taken = {row["section_id"] for row in plan.projection(mode or plan.initial_mode).memory_facts.get("host_sections_addressed", ())}
    core = plan.core
    return {part.section_id for part in (*core.semi_stable_sections, *core.dynamic_sections, *core.dynamic_head_sections)
            if part.section_id in memory_floor.WHOLE_OR_OUTLINE_STEPS and part.section_id not in taken
            and part.operative_view is not None and len(part.operative_view) < len(part.full_text)}


def _ordered_world(world):
    """Three claimed heads (``b`` without an authored summary) beside an index that an unclaimed note makes long."""
    for topic in ("c", "b", "a"):
        _write(world, topic, f"Head {topic}. " * 5_000, **({"summary": f"Authored telling of {topic}."} if topic != "b" else {}))
    _write(world, "ordinary", "An unclaimed note.", claims=(), summary="Whole index only. " * 8_000)
    return _core(world)


def test_window_takes_the_body_map_to_its_parts_then_the_index_outline_then_heads_one_at_a_time_and_a_head_without_a_summary_stays(world, monkeypatch):
    _heavy_map(world)
    captured = _ordered_world(world)
    # At 170k Max does not hold beside the work's room. This memory has nothing a window could take below a telling, so
    # nothing needs the Map's room: its Low carries the Map whole and starts with less work room (BIBLE P1). Where the
    # window cannot hold the request beside the whole Map (90k) the Map goes to its parts, before any outline.
    roomy, maps, band, outlined, one, two = (
        _plan(world, window, core=captured) for window in (200_000, 170_000, 90_000, 60_000, 44_000, 30_000))
    assert roomy.initial_mode == "max" and "Book text. Book text." in _blocks(roomy)[0]["text"]
    assert all(plan.initial_mode == "low" for plan in (maps, band, outlined, one, two))
    assert "Book text. Book text." in _blocks(maps)[0]["text"] and PARTS not in _blocks(maps)[0]["text"]
    assert not any(maps.low_projection.memory_facts["floor"]["steps"].values())
    assert "Book text. Book text." not in _blocks(band)[0]["text"] and PARTS in _blocks(band)[0]["text"]
    assert maps.low_projection.memory_facts["floor"]["mode_switch"] == {"from": "max", "to": "low"}
    assert _index(roomy) == _index(maps) == "whole" and _cuts(roomy) == _cuts(maps) == []
    # The band. At 90k this start misses its own bound (the window less the reply reserve and the two eighths a root
    # keeps for work) while the physical window still holds the request with the whole index. Neither yields: only
    # the physical window outlines an index, and a head waits for the outlines. The start has less work room.
    request = band.projected_tokens_with_tools("low", [])
    assert request + RESERVE <= 90_000 < request + RESERVE + 2 * (90_000 // 8)
    assert _index(band) == "whole" and _cuts(band) == []
    assert all(f"Head {topic}. " * 5_000 in _held(band) for topic in "abc")
    # Where the physical window no longer holds the whole index, the outline comes first, as the window's step and
    # never the start room's, and it is enough: every head stands whole.
    assert request + RESERVE > 60_000
    assert _index(outlined) == "outline" and _cuts(outlined) == []
    assert all(f"Head {topic}. " * 5_000 in _held(outlined) for topic in "abc")
    [index_row] = [row for row in outlined.low_projection.memory_facts["host_sections_addressed"]
                   if row["section_id"] == "knowledge_index"]
    assert "start_room" not in index_row
    assert [_index(plan) for plan in (one, two)] == ["outline", "outline"]
    assert _cuts(one) == [("a", "summary")]
    assert _cuts(two) == [("a", "summary"), ("c", "summary")]
    assert "Head b. " * 5_000 in _held(two)
    assert ("Head c. " * 5_000 in _held(one)) and ("Head c. " * 5_000 not in _held(two))
    assert ("Head a. " * 5_000 in _held(one, "max")) and not _cuts(one, "max")
    assert "Head shortened to its authored summary for the physical window." in _held(one)
    assert _blocks(one)[-1]["text"].count("Authored telling of a.") == 1
    assert "Authored telling of a." in _held(one)  # the outline no longer shows it

    # A frame that holds no head is the target's: the same notes, never adopted, outline for the physical window.
    with monkeypatch.context() as patch:
        patch.setattr(held_notes, "turn_sections", lambda *_a, **_kw: [])
        unheld = _core(world)
    held_window = _plan(world, 120_000, core=unheld).projected_tokens_with_tools("low", []) + RESERVE  # as it stands
    short_room, physical = (_plan(world, held_window + spare, core=unheld) for spare in (2_000, -3_000))
    assert any(row.get("start_room") for row in short_room.low_projection.memory_facts["host_sections_addressed"])
    assert [_index(short_room), _index(physical)] == ["whole", "outline"] and not _held(short_room)

    messages = [*roomy.messages_for("max"), {"role": "user", "content": "Owner's words during work."}]
    def rebind(plan, window, mode="max"):
        return plan.reproject_for_route(window_tokens=window, known_window=True, ratio=1, output_reserve=RESERVE,
            tool_schemas=[], start_mode=mode, current_messages=messages, admitted=True)

    still_max = rebind(roomy, 150_000)
    assert still_max.initial_mode == "max" and not _cuts(still_max) and _index(still_max) == "whole"
    # A view already sent keeps no new work room: the outline first, then one head pays what the window still lacks.
    sent_outline, rebound = rebind(roomy, 60_000), rebind(roomy, 31_000)
    assert sent_outline.initial_mode == "low" and _index(sent_outline) == "outline" and not _cuts(sent_outline)
    assert rebound.initial_mode == "low" and _index(rebound) == "outline" and _cuts(rebound) == [("a", "summary")]
    assert rebound.messages_for("low")[1:] == messages[1:]
    # The form a head was sent in stays on its receipt: a narrower frame of the same work never shows it whole again.
    narrower = rebind(rebound, 25_000, "low")
    assert _cuts(narrower) == [("a", "summary"), ("c", "summary")] and "Head a. " * 5_000 not in _held(narrower)

    emergency = _plan(world, 12_000, core=captured)
    assert emergency.initial_mode == "nano"
    assert _cuts(emergency) == [("a", "reader"), ("c", "summary"), ("b", "reader")]
    assert "Authored telling of c." in _held(emergency) and "Authored telling of a." not in _blocks(emergency)[-1]["text"]
    assert "Head b. " * 5_000 not in _held(emergency)
    assert "knowledge_read(topic='b', scope='global', version=" in _held(emergency)


def test_a_numberless_first_pass_never_bare_links_a_shown_head(world):
    """#4321: the first pass after a refusal without a number keeps the frame shown — a held head
    shown at its summary is never bare-linked to make that pass fit, in Low or Nano. A measured pass over the same ask
    may still reach the physical emergency floor, where the exact reader is the legal last form."""
    captured = _ordered_world(world)
    sent = _plan(world, 30_000, core=captured)  # a Low frame: heads shown at their summaries, none at reader
    assert sent.initial_mode == "low" and _cuts(sent) and all(form == "summary" for _t, form in _cuts(sent))
    messages = sent.messages_for("low")

    def repass(target, mode, **order):
        return sent.reproject_for_route(window_tokens=target, known_window=True, ratio=1.0,
            output_reserve=RESERVE, tool_schemas=[], start_mode=mode, current_messages=messages,
            admitted=True, refused_tokens=1, slack_tokens=2**31, **order)

    measured = repass(12_000, "nano")  # a measured pass: the emergency floor is legal, bare links included
    assert measured.initial_mode == "nano" and any(form == "reader" for _t, form in _cuts(measured))
    told = repass(12_000, "nano", tellings_only=True)  # the numberless first pass keeps the shown frame
    assert not any(form == "reader" for _t, form in _cuts(told)), _cuts(told)
    assert _cuts(told) and all(form == "summary" for _t, form in _cuts(told))
    low_told = repass(12_000, "low", tellings_only=True)  # Low never bare-links a shown head on any pass
    assert not any(form == "reader" for _t, form in _cuts(low_told))


def test_a_smaller_window_never_shows_more_of_a_head_and_no_head_yields_beside_a_whole_index(world):
    """Down one descending sweep of windows, from the whole Body Map in Max through the lowered frame (the Map at its
    parts) to the emergency floor: the set of whole heads never grows, a Max frame shortens none, wherever a head has
    yielded the index stands as its outline, and in the lowered frames the index never comes back once outlined. (Max's
    own index step is the target's and is not judged here; this frame sends no tool schemas, so Nano prices like the
    lowered frame.)"""
    _heavy_map(world)
    captured = _ordered_world(world)
    whole, forms, outlined = {"a", "b", "c"}, [], False
    for window in range(196_000, 8_000, -4_000):
        plan = _plan(world, window, core=captured)
        shown = {topic for topic in "abc" if f"Head {topic}. " * 5_000 in _held(plan)}
        assert shown <= whole, (window, sorted(shown), sorted(whole))
        assert shown == {"a", "b", "c"} - {topic for topic, _form in _cuts(plan)}
        assert not _cuts(plan) or (plan.initial_mode != "max" and _index(plan) == "outline"), window
        whole = shown
        form = (plan.initial_mode, _index(plan), tuple(_cuts(plan)))
        if plan.initial_mode != "max":
            assert not (outlined and _index(plan) == "whole"), window
            outlined = outlined or _index(plan) == "outline"
            if form not in forms:
                forms.append(form)
    # The map frames crossed every step in order: the whole index, its outline, each head by address, the emergency.
    assert forms == [("low", "whole", ()), ("low", "outline", ()), ("low", "outline", (("a", "summary"),)),
                     ("low", "outline", (("a", "summary"), ("c", "summary"))),
                     ("nano", "outline", (("a", "reader"), ("c", "summary"), ("b", "reader")))]


def test_no_head_yields_while_an_index_or_the_registry_can_still_take_its_outline(world):
    """Outlines answer to the physical window alone, and a head waits for them. Down a sweep of windows in a project
    room the project's index, the global index and the registry each take their outline for the physical window, in
    their order, before any head steps; none is ever a start-room choice. In the band where this start misses its
    own bound while the physical window still holds everything, nothing yields. A head steps only once the walk has
    no outline left to take and the request still exceeds the head's bound."""
    env, _memory = world
    project = create_project(env.drive_root, "nova", name="Nova")
    task = {**TASK, "project_id": project["id"], "chat_id": project["chat_id"]}
    for topic in ("c", "b", "a"):
        _write(world, topic, f"Head {topic}. " * 5_000, claims=(f"room:{project['chat_id']}",),
               **({"summary": f"Authored telling of {topic}."} if topic != "b" else {}))
    _write(world, "ordinary", "An unclaimed note.", claims=(), summary="Whole index only. " * 4_000)
    _write(world, "local", "A project note.", claims=(), scope="project:nova", summary="Whole project index only. " * 4_000)
    registry = "".join(f"## Source {number}\n\n" + "Registry line. " * 600 + "\n\n" for number in range(8))
    (env.drive_root / "memory" / "registry.md").write_bytes(registry.encode("utf-8"))
    captured = _core(world, task)
    steps = set(memory_floor.WHOLE_OR_OUTLINE_STEPS)
    assert _untaken_outlines(_plan(world, 250_000, core=captured, task=task)) == steps  # all three can be taken here
    band = _plan(world, 120_000, core=captured, task=task)
    request = band.projected_tokens_with_tools("low", [])
    assert request + RESERVE <= 120_000 < request + RESERVE + 2 * (120_000 // 8)  # its own bound missed, the window holds
    assert band.initial_mode == "low" and _untaken_outlines(band) == steps and not _cuts(band)
    crossed = []
    for window in range(224_000, 8_000, -2_000):
        plan = _plan(world, window, core=captured, task=task)
        untaken, cuts = _untaken_outlines(plan), _cuts(plan)
        assert not cuts or not untaken, (window, cuts, sorted(untaken))
        assert not any(row.get("start_room") for row in plan.projection(plan.initial_mode).memory_facts.get(
            "host_sections_addressed", ()) if row["section_id"] in steps), window
        if (state := (len(steps) - len(untaken), len(cuts))) not in crossed:
            crossed.append(state)
    # (outlines taken, heads stepped): each outline in its turn, then each head, then the emergency floor's third.
    assert crossed == [(0, 0), (1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (3, 3)]


def test_nano_prices_its_own_frame_and_carries_no_cut_from_the_map_frame_before_it(world):
    """Across the map frame and Nano a smaller window can buy room back: Nano unloads the tool schemas, so it prices
    its own request and shortens only what that request still lacks. Within one frame the order holds as ever."""
    captured = _ordered_world(world)
    tools = [{"type": "function", "function": {"name": f"fixture_tool_{number}", "description": "schema detail " * 2_000,
                                                "parameters": {"type": "object", "properties": {}}}} for number in range(4)]
    maps, nano, tighter = (_plan(world, window, core=captured, tool_schemas=tools) for window in (60_000, 42_000, 30_000))
    assert maps.initial_mode == "low" and _cuts(maps) == [("a", "summary"), ("c", "summary")]
    assert [nano.initial_mode, tighter.initial_mode] == ["nano", "nano"]
    assert _cuts(nano) == [("a", "summary")] and "Head c. " * 5_000 in _held(nano)  # it fits whole there: no stale cut
    assert _cuts(tighter) == [("a", "summary"), ("c", "summary")] and "Head b. " * 5_000 in _held(tighter)
    assert _index(nano) == _index(tighter) == "outline" and not (_untaken_outlines(nano) | _untaken_outlines(tighter))


def test_a_heads_label_is_its_title_or_an_h1_of_the_head_and_never_a_heading_below_it(world):
    _write(world, "below", "A head without a title.\n\n## History\n\nOlder facts.\n")
    _write(world, "inside", "A head with a smaller heading.\n\n### Detail\n\nStill the head.\n\n## Past\n\n# Deep\n")
    _write(world, "own", "# Nina Petrova\n\nWorks on Nova.\n\n## Contacts\n\nBelow.\n")
    _write(world, "titled", "A titled head.\n\n## History\n\nOlder facts.\n", title="The Nova room")
    _write(world, "blank", "A head whose title is blank.\n\n## History\n", title="  ")
    held = _held(_plan(world))
    labels = dict(reversed(pair) for pair in re.findall(r"^### (.+)\n\nGlobal note: memory/knowledge/(.+)\.md$", held, re.M))
    assert labels == {"below": "below", "inside": "inside", "blank": "blank", "own": "Nina Petrova", "titled": "The Nova room"}
    assert "### History" not in held and held.count("### Detail") == 1  # only the head's own line


def test_a_stepped_head_supplies_its_summary_only_when_the_resident_index_does_not(world):
    for topic, note_type in (("a-person", "person-contact"), ("b-topic", "note")):
        _write(world, topic, f"Head for {topic}. " * 2_200, type=note_type, summary=f"Authored summary for {topic}.")
    _write(world, "ordinary", "An unclaimed note.", claims=(), summary="Whole index only. " * 8_000)
    captured = _core(world)
    roomy, small = (_plan(world, window, mode="low", core=captured) for window in (150_000, 17_800))
    assert not _cuts(roomy) and "Whole index only." in _blocks(roomy)[-1]["text"]
    assert _cuts(small) == [("a-person", "summary"), ("b-topic", "summary")]
    assert "Whole index only." not in _blocks(small)[-1]["text"]
    assert "Authored summary for a-person." not in _held(small)  # the outline keeps it
    assert "Authored summary for b-topic." in _held(small)  # the outline drops it
    for topic in ("a-person", "b-topic"):
        assert _blocks(small)[-1]["text"].count(f"Authored summary for {topic}.") == 1


def test_admitted_low_rebind_prices_emergency_nano_before_deciding_whether_it_buys_room(world, monkeypatch):
    head = "A long head without a summary. " * 2_800
    _write(world, "head", head)
    later = {"role": "user", "content": "Later owner words during the running task."}

    def rebound(contract):
        ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"],
                          task_contract=contract)
        plan = _plan(world, 130_000, mode="low", ctx=ctx)
        assert not _cuts(plan) and head in _held(plan)
        messages = [*plan.messages_for("low"), later]
        result = _rebind(monkeypatch, ctx, plan, messages, 18_000)
        assert messages[1:] == [*plan.messages_for("low")[1:], later]
        return result

    rescued = rebound({})
    assert rescued.initial_mode == "nano" and _cuts(rescued) == [("head", "reader")]
    assert rescued.projected_tokens_with_tools("nano", []) + RESERVE <= 18_000
    no_room = rebound({"disabled_tools": ["knowledge_read"]})
    assert no_room.initial_mode == "low" and not _cuts(no_room) and head in _held(no_room)
    assert no_room.projected_tokens_with_tools("low", []) + RESERVE > 18_000


@pytest.mark.parametrize("deciding_cost", ["memory", "reserve"])
def test_admitted_rebind_compares_both_full_prices(world, deciding_cost):
    note = _write(world, "head", "A held head without a shorter reader. " * 1_000)
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"],
                      task_contract={"disabled_tools": ["knowledge_read"]})
    memory = synthetic.snapshot(mark_count=1)
    captured = replace(_core(world, ctx=ctx), section_root="", memory_view=canonical_view(memory))

    def compare(low_connections, nano_connections, reserve):
        core = replace(captured, connections=(low_connections, nano_connections))
        initial = _plan(world, 130_000, mode="low", core=core)
        messages = initial.messages_for("low")
        low_input = initial.projected_tokens_with_tools("low", [])
        window = low_input + reserve - 16
        fit = dict(window_tokens=window, known_window=True, ratio=1.0, output_reserve=reserve, start_mode="low",
                   tool_schemas=[], current_messages=messages, admitted=True)
        plan = initial.reproject_for_route(**fit)
        nano = initial.reproject_for_route(**fit, select_mode="nano")
        assert note.revision in _held(plan) and plan.messages_for(plan.initial_mode)[1:] == messages[1:]
        return plan, nano, low_input

    if deciding_cost == "memory":
        low, nano, _ = compare("Low connections. " * 4, "", RESERVE)
        assert low.initial_mode == "low"
        assert "### Physical floor" in _blocks(nano)[-1]["text"]
        assert nano.projected_tokens_with_tools("nano", []) > low.projected_tokens_with_tools("low", [])
        roomy_nano, _, _ = compare("Low connections. " * 40, "", RESERVE)
        assert roomy_nano.initial_mode == "nano"
    else:
        low, nano, _ = compare("", "Nano connections. " * 30, RESERVE)
        assert low.initial_mode == "low"
        assert nano.projected_tokens_with_tools("nano", []) > low.projected_tokens_with_tools("low", [])
        reply = context_budget.NANO_MIN_HEADROOM_TOKENS + 1_000
        trimmed_reserve, _, low_input = compare("", "Nano connections. " * 30, reply)
        assert trimmed_reserve.initial_mode == "nano"
        nano_input = trimmed_reserve.projected_tokens_with_tools("nano", [])
        assert low_input < nano_input < low_input + reply - context_budget.NANO_MIN_HEADROOM_TOKENS


@pytest.mark.parametrize("preferred,connections,schemas,kept", [
    # A Max work lowered for the window (the Body Map at its parts), two small tool schemas: Nano admits no more
    # input and its fixed part is no smaller, so the mode is not paid for a note four characters shorter (the full
    # prices would choose Nano).
    ("max", ("", ""), 2, "low"),
    # Low carries a connections map Nano does not: Nano's fixed part is smaller (the full prices would keep Low).
    ("low", ("Low connections. " * 4, ""), 0, "nano"),
])
def test_a_running_work_that_holds_no_head_takes_low_or_nano_by_the_two_frames_alone(world, preferred, connections, schemas, kept):
    """A work already running in Low whose request no longer fits: without held heads the choice is the frames' own
    (Nano only where it admits more input or has a smaller fixed part), never the fully priced views that decide for
    a capture with heads (``test_admitted_rebind_compares_both_full_prices``). In both cases here the two rules
    disagree."""
    tools = [{"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
             for name in ("read_fixture", "memory_read")][:schemas]
    memory = synthetic.snapshot(mark_count=1)
    core = replace(_core(world), section_root="", memory_view=canonical_view(memory), connections=connections)
    if preferred == "max":  # Max lowered for the window: the heavy Map at its parts beside its retained full text,
        _heavy_map(world)   # the one section with a reader here; every other host section keeps its one form
        core = replace(_core(world), memory_view=canonical_view(memory), connections=connections)
        core = replace(core, **{name: tuple(replace(part, operative_view=None) if getattr(part, "operative_view", None)
                                            else part for part in getattr(core, name))
                                for name in ("semi_stable_sections", "dynamic_head_sections", "dynamic_sections")})
    assert not any(isinstance(part, held_notes.HeldNoteSection) for part in core.dynamic_sections)
    initial = _plan(world, 30_000, mode=preferred, core=core)
    assert initial.initial_mode == "low"
    messages = initial.messages_for("low")
    # Three hundred tokens short of the request as it stands: Low cannot hold its own view, so the choice is real.
    window = initial.projected_tokens_with_tools("low", tools) + RESERVE - 300
    fit = dict(window_tokens=window, known_window=True, ratio=1.0, output_reserve=RESERVE, start_mode="low",
               tool_schemas=tools, current_messages=messages, admitted=True)
    plan, low = initial.reproject_for_route(**fit), initial.reproject_for_route(**fit, select_mode="low")
    assert low.projected_tokens_with_tools("low", tools) + RESERVE > window
    assert plan.initial_mode == kept and plan.messages_for(kept)[1:] == messages[1:]


def test_physical_emergency_takes_only_the_inline_summary_past_the_bound(world):
    _write(world, "a-resident", "Person's head. " * 2_000, type="person", summary="This person stays in the index.")
    summary = "Ordinary authored telling. " * 14
    _write(world, "b-inline", "Topic head. " * 2_000, summary=summary)
    later_summary = "A second ordinary telling stays inline. " * 4
    _write(world, "c-inline", "Another topic head. " * 2_000, summary=later_summary)
    _write(world, "unclaimed", "Unclaimed note.", claims=(), summary="Whole index only. " * 6_000)
    captured = _core(world)
    window = 8_700

    def fit(padding):
        statement = TASK["text"] + "x" * padding
        core = replace(captured, user_content_json=json.dumps(statement))
        return _plan(world, window, mode="nano", core=core)

    plain = fit(0)
    summaries = [("a-resident", "summary"), ("b-inline", "summary"), ("c-inline", "summary")]
    assert _cuts(plain) == summaries
    padding = 4 * (window - RESERVE - plain.projected_tokens_with_tools("nano", []))
    assert padding >= 0
    inside, outside = fit(padding), fit(padding + 4)
    assert inside.projected_tokens_with_tools("nano", []) + RESERVE == window
    assert _cuts(inside) == summaries and summary in _held(inside)
    assert _cuts(outside) == [("a-resident", "summary"), ("b-inline", "reader"), ("c-inline", "summary")]
    assert outside.projected_tokens_with_tools("nano", []) + RESERVE <= window
    assert outside.messages_for("nano")[1]["content"] == TASK["text"] + "x" * (padding + 4)
    assert "This person stays in the index." in _blocks(outside)[-1]["text"] and summary not in _held(outside)
    assert later_summary in _held(outside)
    part = next(part for part in captured.dynamic_sections if part.section_id == "held_note:b-inline")
    for plan in (inside, outside):
        receipts = plan.nano_projection.memory_facts["host_sections_addressed"]
        final = section_views((*captured.dynamic_head_sections, part), receipts)[part.section_id]
        [receipt] = [row for row in receipts if row["section_id"] == part.section_id]
        assert receipt["tokens_saved"] == memory_floor.view_tokens(part.full_text) - memory_floor.view_tokens(final)


def test_resident_person_label_yields_for_the_whole_assignment_only_at_the_emergency_floor(world):
    summary = "The person's authored summary stays in the index."
    _write(world, "person", "Held person head. " * 2_000, type="person", summary=summary)
    captured = _core(world)
    window = 8_700
    plain = _plan(world, window, mode="nano", core=captured)
    assert _cuts(plain) == [("person", "summary")]
    padding = 4 * (window - RESERVE - plain.projected_tokens_with_tools("nano", []))
    assert padding >= 0

    for extra, form in ((0, "summary"), (4, "reader")):
        assignment = TASK["text"] + "x" * (padding + extra)
        plan = _plan(world, window, mode="nano", core=replace(captured, user_content_json=json.dumps(assignment)))
        assert plan.messages_for("nano")[1]["content"] == assignment
        assert plan.projected_tokens_with_tools("nano", []) + RESERVE <= window
        assert _cuts(plan) == [("person", form)]
        assert _blocks(plan)[-1]["text"].count(summary) == 1 and summary not in _held(plan)


def test_prepared_voice_prices_its_work_room_while_a_fitting_running_rebind_keeps_the_head(world, host_world, monkeypatch):
    from ouroboros.contracts.live_conversation import LiveOptions
    from ouroboros.realtime_setup import measure_session_wire, session_candidate

    head = "The claimed head in the prepared voice frame. " * 1_050
    _write(world, "work", head, summary="Authored work summary.")
    initial = _plan(world, 130_000, mode="low")
    assert not _cuts(initial) and head in _held(initial)
    host = host_world.host
    host.plan = host.ctx.context_fit_plan = initial
    host.messages[:] = initial.messages_for("low")
    host._reselect_tools("low")
    host.model = replace(host.model, facts=replace(host.model.facts, working_reserve_tokens=RESERVE, basis="estimator"))
    factory, options = host_world.provider["session"], LiveOptions()
    _, _, before, _ = measure_session_wire(host, initial, host.messages, host.schemas, factory, options)
    window = before["fit"]["measurement"]["estimated_input_tokens"] + RESERVE + 600
    host.model = replace(host.model, facts=replace(host.model.facts, conversation_window_tokens=window))
    _, _, prepared = session_candidate(host, factory, options)
    assert prepared["work_room"]["first_send"] and prepared["work_room"]["deficit_tokens"] == 0
    assert _cuts(host.plan) == [("work", "summary")] and head not in _held(host.plan)

    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    running = _rebind(monkeypatch, ctx, initial, initial.messages_for("low"), window)
    assert running.initial_mode == "low" and not _cuts(running) and _held(running) == _held(initial)


def test_only_a_physical_head_step_reasks_the_early_route_question(world, monkeypatch):
    monkeypatch.setattr(context_fit, "_context_route", lambda _task: (
        {"provider": "claudexor", "model": "claudexor::fixture=model", "model_role": "main", "use_local": False}, {}))
    monkeypatch.setattr(context_budget, "OWNER_LOW_TARGET_TOKENS", 1_000)
    head = "Claimed words before the final window is known. " * 1_500
    _write(world, "route", head, summary="Authored route summary.")
    captured = _core(world)
    calls = []

    def run(first):
        calls.clear()

        def resolver(_task, *, allow_fetch):
            window = first if not calls else 130_000
            calls.append(window)
            return _route(window)

        question = context_fit.RouteQuestion(TASK, resolver=resolver)
        return _plan(world, mode="low", core=captured, resolver=question)

    small = _plan(world, 20_000, mode="low", core=captured)
    assert _cuts(small) == [("route", "summary")] and not small.low_projection.memory_facts["floor"]["steps"]
    rechecked = run(20_000)
    assert calls == [20_000, 130_000] and not _cuts(rechecked) and head in _held(rechecked)
    target_only = run(130_000)
    assert calls == [130_000] and not _cuts(target_only) and head in _held(target_only)
    assert target_only.low_projection.memory_facts["floor"]["target_missed"]


@pytest.mark.parametrize("mismatch", [None, "late_row", "changed_schema", "changed_title", "changed_chapter", "outlined_index"],
                         ids=["matching_frame", "late_row", "changed_schema", "changed_title_same_price",
                              "changed_chapter_refit", "outlined_index_refit"])
def test_a_cold_return_replays_the_body_map_parts_it_sent_beside_whole_heads_and_memory(world, monkeypatch, mismatch):
    """#3649 on an inert capture: a running work's request showed the Body Map at its parts list for its required
    handbook (the final sender's step, ``memory_floor.step_book_map``) beside two whole held heads. The continuation
    carries that receipt, so the restored process's own fit replays the frame with the list, and the restore's rebind
    (``owner_wait.rebind_restored_route``) keeps it: the heads stay whole and memory keeps its forms; nothing of theirs
    pays for a Map the answer never read. The same holds where the restore itself adds a late row or adopts a changed
    schema, so the saved frame no longer matches and the held view is refit: the yielded Map stays yielded (#3649).
    Where the Map's text changed (a chapter title at the same uncut price, or added mechanisms), the short parts list
    stays short, retains the current full Map behind a fresh reader, never reuses the old reader, and leaves the
    historical source untouched. The restore prices its tools by M2's own reconciliation
    (``continuation_tools.reconcile_restored_tools``): where it adopts the current catalog (here a changed definition and
    a door the saved list lacks), the changed schema and its own notice reach the restored request beside the parts
    list's reader and both heads."""
    from ouroboros import owner_wait
    from ouroboros.artifacts import read_actor_source_bytes
    from ouroboros.tools.compact_context import record_context_view
    from ouroboros.transcript_prefix import OBSERVER_STATE_ATTRS, observe_send
    from tests._reference_book_fixtures import booked

    _write(world, "a", "A held note. " * 1_500, summary="First summary.")
    _write(world, "b", "Another held note. " * 1_500, summary="Second summary.")
    if mismatch == "outlined_index":
        _write(world, "ordinary", "Ordinary note.", claims=(), summary="Summary only in the whole index. " * 9_000)

    def floor(plan):
        return (plan.low_projection.memory_facts.get("floor") or {}).get("steps")

    def map_rows(plan):
        return [row for row in plan.low_projection.memory_facts.get("host_sections_addressed", ())
                if row["section_id"] in memory_floor.BOOK_MAPS]

    window = 400_000
    saved = [{"type": "function", "function": {"name": "read_loaded_source", "description": "Read a loaded source.",
                                                "parameters": {"type": "object"}}}]
    sent = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    core = booked(replace(_core(world, TASK, sent), development_required=True), world[0].repo_dir.parent,
                  headings=600, body="Its practice. " * 10, development_title="Habits")  # as long as the later title
    first = _plan(world, 65_000 if mismatch == "outlined_index" else window, mode="low", ctx=sent, core=core,
                  tool_schemas=saved)
    accepted = first
    while mismatch != "outlined_index" and not any(row["section_id"] == "body_map" for row in map_rows(accepted)):
        accepted = memory_floor.step_book_map(accepted, "low")  # its required handbook's yields, the Body Map included
    assert _index(accepted) == ("outline" if mismatch == "outlined_index" else "whole")
    assert not _cuts(accepted) and "Mechanism 599: its facts" not in _blocks(accepted)[0]["text"]
    sent.context_fit_plan, sent.active_context_mode = accepted, "low"
    messages = accepted.messages_for("low")
    observe_send(sent, messages, round_idx=1, tools=saved)
    record_context_view(sent, messages, saved)
    state = json.loads(json.dumps(continuation_state(sent, messages, {}, {}, 1, saved, set())))
    originals = map_rows(accepted)
    original = next(row for row in originals if row["section_id"] == "body_map")
    reader = original["reader"]
    source = read_actor_source_bytes(core.section_root, core.section_task_id, original["source_ref"]).decode()
    old_block = state["context_observations"]["_last_context_observation"]["messages"][0]["content"][0]["text"]
    assert reader in old_block and "`docs/development/<name>.md`:\nchange: Habits" in old_block  # the parts: folder, name, title
    assert "Mechanism 599: its facts" in source
    assert source.startswith("## Body map\n") and PARTS in old_block

    restored = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    captured = replace(core, held_note_resume=held_notes.restored_capture(state))
    if mismatch == "changed_title":
        captured = booked(captured, world[0].repo_dir.parent, headings=600, body="Its practice. " * 10,
                          development_title="Rework")
    elif mismatch == "changed_chapter":
        captured = booked(captured, world[0].repo_dir.parent, headings=612, body="Updated chapter practice. " * 12,
                          development_title="Rework")
    cold = _plan(world, window, mode="low", ctx=restored, core=captured, tool_schemas=saved)
    assert (cold.low_projection.memory_facts["held_note_request_tokens"] == state[held_notes.CAPTURE_KEY]["frame"][-1]) is (
        mismatch != "changed_chapter")
    assert [row["section_id"] for row in map_rows(cold)] == [row["section_id"] for row in originals]
    for key in ("_last_context_observation", *OBSERVER_STATE_ATTRS):  # what the continuation's observations restore
        setattr(restored, key, getattr(sent, key, None))
    restored.context_fit_plan, restored.active_context_mode = cold, "low"
    monkeypatch.setattr("ouroboros.loop.get_context_mode", lambda: "low")
    monkeypatch.setattr(context, "_context_fit_route", lambda *_a, **_kw: _route(window))
    monkeypatch.setattr(owner_wait, "_continuation_fit_route", lambda *_a, **_kw: ({
        "model": "fixture", "use_local_model": False, "model_role": "main", "model_route": {},
        "credential_profile_id": None}, ""))
    # The door a list saved before it lacks: since #4818 the universal ``call_tool``, not call_mcp_tool; a list saved
    # without choices moves to it (``continuation_tools.reconcile_restored_tools``).
    from ouroboros.tool_capabilities import TOOL_GATEWAY_NAME

    changed = [{"type": "function", "function": {"name": TOOL_GATEWAY_NAME, "description": "Call a catalog tool.",
                                                  "parameters": {"type": "object"}}},
               {"type": "function", "function": {"name": "read_loaded_source", "description": "source " * 120,
                                                  "parameters": {"type": "object"}}}]
    current = changed if mismatch == "changed_schema" else saved  # what this process's registry serves now
    restored._actor_loaded_tool_names, restored.active_model, restored.active_use_local = set(), "fixture", False
    registry = SimpleNamespace(_ctx=restored, schemas=lambda: current, get_schema_by_name=lambda name: next(
        (schema for schema in current if schema["function"]["name"] == name), None))
    resumed = [json.loads(json.dumps(row)) for row in messages]
    if mismatch in {"late_row", "outlined_index"}:  # a row the restore adds before its first send
        resumed.append({"role": "user", "content": "A late notice the restore added before its first send. " * 40})
    restoring = {**state, "messages": resumed}
    plan, mode = owner_wait.rebind_restored_route(registry, restoring, resumed)
    priced = [shown.low_projection.memory_facts.get("held_note_request_tokens") for shown in (cold, plan)]
    assert (priced[0] != priced[1]) is (mismatch in {"late_row", "changed_schema", "outlined_index"})
    assert mode == "low" and _held(plan) == _held(accepted) and not _cuts(plan) and floor(plan) == floor(accepted)
    block = resumed[0]["content"][0]["text"]
    assert "Mechanism 599: its facts" not in block and PARTS in block  # the yielded Map stays yielded
    assert _index(plan) == "whole"
    if mismatch in {"changed_title", "changed_chapter"}:
        assert [row["section_id"] for row in map_rows(plan)] == [row["section_id"] for row in originals]
        updated = next(row for row in map_rows(plan) if row["section_id"] == "body_map")
        assert updated["reader"] != reader and updated["source_ref"] != original["source_ref"]
        assert reader not in block and updated["reader"] in block
        assert "`docs/development/<name>.md`:\nchange: Rework" in block  # the current parts, still short
        current_map = read_actor_source_bytes(core.section_root, core.section_task_id, updated["source_ref"]).decode()
        assert current_map.startswith("## Body map\n") and "`docs/development/<name>.md`:\nchange: Rework" in current_map
        assert ("Mechanism 611: its facts" in current_map) is (mismatch == "changed_chapter")
        tool_registry = ToolRegistry(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root)
        tool_registry._ctx.task_id = TASK["id"]
        assert "\tchange: Rework" in tool_registry.execute(  # behind the reader's line number
            "read_file", {"root": "artifact_store", "path": updated["source_ref"]["path"]})
        assert read_actor_source_bytes(core.section_root, core.section_task_id, original["source_ref"]).decode() == source
    else:
        assert map_rows(plan) == originals and reader in block and "`docs/development/<name>.md`:\nchange: Habits" in block
    payload = "\n".join(part["text"] for part in resumed[0]["content"])  # the restored request's whole system row
    assert "A held note. " * 1_500 in payload and "Another held note. " * 1_500 in payload  # both heads, whole
    notices = [row["content"] for row in resumed if "The tool set changed since this task's last request" in str(
        row.get("content"))]
    # The catalog the next send carries. A list saved before the door moves onto today's standing list and the door
    # (#4818): the saved on-demand tool leaves the wire and stays callable through ``call_tool``.
    migrated = [row for row in current if row["function"]["name"] == TOOL_GATEWAY_NAME]
    assert restoring["tool_schemas"] == (migrated if mismatch == "changed_schema" else current)
    assert (notices == [f"[SYSTEM NOTICE]\nThe tool set changed since this task's last request: +added "
                        f"{TOOL_GATEWAY_NAME}; \u2212removed read_loaded_source; ~changed none."]) is (mismatch == "changed_schema")


def test_required_handbook_joins_after_the_ordinary_map_frame_has_fit(world):
    head = "A held note. " * 5_000
    _write(world, "a", head, summary="First summary.")
    _write(world, "b", head, summary="Second summary.")
    # The capture composes the handbook only for a task whose own contract requires it.
    required = _core(world, {**TASK, "task_contract": {"context_requires_development": True}})
    assert required.development_required and "Handbook. Handbook." in required.development_md
    required = replace(required, development_md=required.development_md + "Full handbook appendix. " * 1_500)
    ordinary = replace(required, development_required=False)
    fits = _plan(world, 65_000, mode="low", core=ordinary)
    also_fits = _plan(world, 65_000, mode="low", core=required)
    assert not _cuts(fits) and _held(also_fits) == _held(fits)
    assert "Handbook. Handbook." in _blocks(also_fits)[1]["text"]
    assert _cuts(_plan(world, 25_000, mode="low", core=ordinary)) == [("a", "summary"), ("b", "summary")]
    # The ordinary view of this smaller request fits with one head; the added handbook is owed whole.
    ordinary_only = _plan(world, 33_000, mode="low", core=ordinary)
    assert _cuts(ordinary_only) == [("a", "summary")]
    with pytest.raises(context_fit.MinimumViewUnfit, match="directly required handbook") as refusal:
        _plan(world, 33_000, mode="low", core=required)
    assert refusal.value.required_book_tokens > 0


def test_a_start_shaped_like_the_owners_keeps_all_six_heads_whole_while_memory_goes_below_a_telling(world, monkeypatch):
    """The owner's Nova rooms of 18-19 Nov: his Max lowered (the Body Map at its parts), my shortest telling tens of
    thousands of tokens past the start bound, memory's shorter forms inside it. Memory walks down its ladder and all
    six heads stand whole beside the whole index. A head yields only where the window cannot hold the request with
    memory at its shortest forms either, after the index outline, in address order. The fact the mind gets about what
    memory yielded to the window names the heads that stand whole."""
    heads = {"nova": "What is true of Nova now. ", "joi": "What Joi is and who runs it. ",
             "sasha": "How to work with Sasha. ", "nina": "How to work with Nina. ",
             "people-others": "The other people around Nova. ", "tools": "The instruments and the data. "}
    for topic, words in heads.items():
        _write(world, topic, words * 400, summary=f"Authored summary of {topic}.",
               **({"type": "person"} if topic in ("sasha", "nina") else {}))
    _write(world, "library", "An unclaimed note.", claims=(), summary="A long index summary. " * 4_000)
    _heavy_map(world)
    memory = synthetic.snapshot(role="integrator", story=synthetic.pages(3, 80_000))
    memory = replace(memory, spec=replace(memory.spec, work_room_levels=2))  # a root's start keeps two eighths for work
    captured = replace(_core(world), memory_view=canonical_view(memory))
    telling = memory_floor.tokens_of(memory_view.story_chars(memory, memory_floor.telling_level(memory)))

    def facts(plan):  # the owner's Max in Low for this window: the Map at its parts
        assert plan.preferred_mode == "max" and plan.initial_mode == "low"
        assert "Book text. Book text." not in _blocks(plan)[0]["text"] and PARTS in _blocks(plan)[0]["text"]
        return plan.low_projection.memory_facts

    def whole(plan):
        return [topic for topic, words in heads.items() if words * 400 in _held(plan)]

    roomy, shaped, tight = (_plan(world, window, core=captured) for window in (150_000, 100_000, 24_000))
    assert not facts(roomy)["floor"]["steps"] and not _cuts(roomy)
    request, story = shaped.projected_tokens_with_tools("low", []), facts(shaped)["blocks"]["story_tokens"]
    work_room = 100_000 // 8 * 2
    assert request - story + telling + RESERVE + work_room > 100_000 + 20_000  # my telling misses by tens of thousands
    assert request + RESERVE + work_room <= 100_000 and story < telling  # memory below a telling fits
    assert "F5l" in facts(shaped)["floor"]["steps"] and "Page 0. " + synthetic.prose(80_000) not in _blocks(shaped)[-2]["text"]
    assert not _cuts(shaped) and whole(shaped) == list(heads) and _index(shaped) == "whole"
    # Only where memory's shortest forms and the index outline still leave the window short do heads yield, by address.
    assert _cuts(tight) == [("joi", "summary"), ("nina", "summary"), ("nova", "summary")] and _index(tight) == "outline"
    assert whole(tight) == ["sasha", "people-others", "tools"] and "F5l" in facts(tight)["floor"]["steps"]

    held = sum(memory_floor.view_tokens(part.full_text) for part in captured.dynamic_sections
               if isinstance(part, held_notes.HeldNoteSection))
    cut = memory_floor.addressed_text(facts(shaped)["floor"]["steps"])
    line = context_view_facts.memory_facts(shaped, "low")
    assert f"; reduced forms: {cut}; held note heads: {held:,} tokens stand whole; marks in view 0" in line
    # Where the window took nothing from memory, or without held heads, the line is what it was.
    assert "held note heads:" not in context_view_facts.memory_facts(roomy, "low")  # the fact, not the measure's part
    with monkeypatch.context() as patch:
        patch.setattr(held_notes, "turn_sections", lambda *_a, **_kw: [])
        unheld = replace(_core(world), memory_view=captured.memory_view)
    plain = _plan(world, 60_000, core=unheld)
    assert facts(plain)["floor"]["steps"] and not _held(plain)
    assert context_view_facts.memory_facts(plain, "low").endswith(
        f"; reduced forms: {memory_floor.addressed_text(facts(plain)['floor']['steps'])}; marks in view 0")

    # A work already running in Max with the whole Map: where my telling no longer fits beside it the Map goes to its
    # parts, and that drop shortens nothing; memory then folds and the index outlines before the window takes a head.
    running = _plan(world, 400_000, core=captured)
    assert running.initial_mode == "max"
    messages = [*running.messages_for("max"), {"role": "user", "content": "Owner's words during work."}]
    def rebind(window):
        return running.reproject_for_route(window_tokens=window, known_window=True, ratio=1, output_reserve=RESERVE,
            tool_schemas=[], start_mode="max", current_messages=messages, admitted=True)

    mapped, folded, taken = rebind(130_000), rebind(30_000), rebind(22_750)
    assert mapped.initial_mode == "low" and not mapped.low_projection.memory_facts["floor"]["steps"]
    assert not _cuts(mapped) and whole(mapped) == list(heads) and _index(mapped) == "whole"
    assert folded.initial_mode == "low" and not _cuts(folded) and whole(folded) == list(heads)
    assert _index(folded) == "outline" and "F5l" in folded.low_projection.memory_facts["floor"]["steps"]
    assert _cuts(taken) == [("joi", "summary")] and taken.messages_for("low")[1:] == messages[1:]


def test_only_an_admitted_call_for_the_complete_bound_revision_can_shorten_a_head(world, monkeypatch):
    from ouroboros.presence_authority import (PresenceArgumentBinding, PresenceCapabilityCeiling, PresenceToolGrant,
                                             presence_ceiling_payload)

    registry = ToolRegistry(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root)
    ctx = registry._ctx
    ctx.task_id = TASK["id"]
    head = "Unabridged place knowledge. " * 2_300
    note = _write(world, "place-facts", head, summary="What the place note covers.")
    other = _write(world, "other-topic", "Another note.", claims=())
    project_note = _write(world, note.address.topic, head, scope="project:nova", claims=(), summary=note.summary)
    earlier = _write(world, note.address.topic, head, revision=note.revision, summary="Earlier telling.")
    note = _write(world, note.address.topic, head, revision=earlier.revision, summary=note.summary)
    args = {"topic": note.address.topic, "scope": "global", "version": note.revision}
    sha = "a" * 64
    ceiling = PresenceCapabilityCeiling("fixture", sha, sha, sha, sha, "main", 4, (), (), sha)

    def grant(**bound):
        tool = PresenceToolGrant("knowledge_read", tuple(PresenceArgumentBinding((key,), "static", static_value=value)
                                                         for key, value in bound.items()))
        return {"capability_ceiling": presence_ceiling_payload(replace(ceiling, tool_grants=(tool,)))}

    def fit(contract, *, restriction="", result_check):
        ctx.task_contract = contract
        roomy = _plan(world, 130_000, mode="low", ctx=ctx)
        assert not _cuts(roomy) and head in _held(roomy)
        # The window can no longer hold the whole head: only a head with an admitted reader may step.
        plan = _rebind(monkeypatch, ctx, roomy, roomy.messages_for("low"), 18_000)
        actual = registry.execute_result("knowledge_read", args)
        assert result_check(actual), actual.code
        if restriction:
            assert not _cuts(plan) and head in _held(plan)
            assert "Exact reader: " not in _held(plan) and restriction in _held(plan)
        else:
            assert _cuts(plan) == [("place-facts", "summary")] and head not in _held(plan)
            assert "Exact reader: knowledge_read(" in _held(plan)

    def complete(result):
        return result.status == "ok" and result.text.endswith(note.text)

    fit({}, result_check=complete)
    fit(grant(view="note", start_char=0, end_char=0), result_check=complete)
    fit({"disabled_tools": ["knowledge_read"]}, restriction="task_contract.disabled_tools",
        result_check=lambda result: result.code == "RESOURCE_CONSTRAINT_BLOCKED")
    fit({"capability_ceiling": presence_ceiling_payload(ceiling)}, restriction="positive capability ceiling",
        result_check=lambda result: "PRESENCE_CAPABILITY_BLOCKED" in result.text)
    for bindings in ({"topic": other.address.topic, "version": other.revision},
                     {"scope": "project:nova", "version": project_note.revision},
                     {"version": earlier.revision}, {"view": "outline"}, {"start_char": 10, "end_char": 20}):
        fit(grant(**bindings), restriction="Presence argument bindings",
            result_check=lambda result: result.status == "ok" and not complete(result))


def test_cold_restore_rechecks_the_saved_reader_against_the_current_grants(world, monkeypatch):
    head = "These held words must stay whole when the saved reader is denied. " * 390
    note = _write(world, "restored-reader", head, summary="An authored summary.")
    initial = _plan(world, 16_000, mode="low")
    assert _cuts(initial) == [(note.address.topic, "summary")]
    checkpoint = {**held_notes.continuation_capture(initial, "low"), "messages": initial.messages_for("low"),
                  "tool_schemas": []}
    args = {"topic": note.address.topic, "scope": "global", "version": note.revision}

    for allowed, window in ((True, 16_000), (False, 16_000), (True, 12_000)):
        registry = ToolRegistry(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root)
        ctx = registry._ctx
        ctx.task_id = TASK["id"]
        ctx.model_wait_context = None
        ctx.task_contract = {} if allowed else {"disabled_tools": ["knowledge_read"]}
        _restore_saved_clocks(ctx, TASK, checkpoint)
        fresh = _plan(world, window, mode="low", ctx=ctx)
        messages = list(checkpoint["messages"])
        sent = _rebind(monkeypatch, ctx, fresh, messages, window)
        shown = messages[0]["content"][-1]["text"]
        result = registry.execute_result("knowledge_read", args)
        if allowed:
            assert result.status == "ok" and result.text.endswith(note.text)
            assert _held(sent) == _held(initial) and "Exact reader: knowledge_read(" in shown and head not in shown
            assert _cuts(sent) == [(note.address.topic, "summary")]
        else:
            assert result.code == "RESOURCE_CONSTRAINT_BLOCKED"
            assert not _cuts(sent) and head in shown and "Exact reader: knowledge_read(" not in shown
            assert "Exact reader unavailable:" in shown and "task_contract.disabled_tools" in shown
        checkpoint = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 1, [], set())))


def test_reader_retains_an_unjournaled_revision_before_the_note_moves(world, monkeypatch):
    note = _write(world, "Outside-Edit", "Original journaled words.")
    outside = note.raw.replace(b"Original journaled words.", b"Exact observed bytes.\r\n\r\n## History\r\nHalf the note.")
    note.address.path.write_bytes(outside)
    observed = knowledge.read_knowledge_note(note.address)
    with pytest.raises(knowledge_versions.VersionUnavailable):
        knowledge_versions.find_version(note.address, observed.revision)

    history, original = [], knowledge_versions.NoteHistory.__iter__

    def checked(self):
        history.append(self.address.topic)
        return original(self)

    monkeypatch.setattr(knowledge_versions.NoteHistory, "__iter__", checked)
    plan = _plan(world)
    assert history == [note.address.topic]
    retained = knowledge_versions._held_version_path(note.address, observed.revision)
    assert retained.read_bytes() == outside
    history.clear()
    assert _held(_plan(world)) == _held(plan) and not history
    retained.write_bytes(b"Damaged while the live source still exists.")
    assert _held(_plan(world)) == _held(plan) and retained.read_bytes() == outside and not history
    assert "Exact observed bytes." in _held(plan) and observed.revision in _held(plan)
    registry = ToolRegistry(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root)
    alias = note.address.topic.lower() if note.address.path.with_name("outside-edit.md").is_file() else note.address.topic
    pin = registry.execute_result("knowledge_read", {"topic": alias, "scope": "global", "version": observed.revision})
    reader = pin.meta["knowledge_source"]["read"]
    assert pin.text.endswith(observed.text) and reader["arguments"]["topic"] == note.address.topic
    note.address.path.rename(note.address.path.with_name("moved.md"))
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    assert registry.execute_result(reader["tool"], reader["arguments"]).text.endswith(observed.text)
    assert "Topic 'Outside-Edit' not found in global." in _knowledge_read(ctx, note.address.topic, scope="global")
    wrong_address = _knowledge_read(ctx, "other", scope="global", version=observed.revision)
    assert "version_unavailable" in wrong_address
    retained.write_bytes(b"Changed retained bytes.")
    damaged = _knowledge_read(ctx, note.address.topic, scope="global", version=observed.revision)
    assert "version_unavailable" in damaged and "Changed retained bytes." not in damaged


def test_a_remembered_journal_miss_checks_only_appended_history_until_its_topic_changes(world, monkeypatch):
    note = _write(world, "outside", "Originally journaled.")
    note.address.path.write_bytes(note.raw.replace(b"Originally journaled.", b"An outside edit.\n## History\nBody."))
    observed = knowledge.read_knowledge_note(note.address)
    journal = knowledge_versions.journal_path(note.address)
    path = knowledge_versions._held_version_path(note.address, observed.revision)
    real_lines = knowledge_versions._journal_lines
    offsets = []

    def lines(source, needle, *, after=0):
        offsets.append(after)
        return real_lines(source, needle, after=after)

    monkeypatch.setattr(knowledge_versions, "_journal_lines", lines)
    assert observed.revision in _held(_plan(world)) and offsets == [0] and path.read_bytes() == observed.raw
    for other in ("other", "another"):
        end = journal.stat().st_size
        _write(world, other, "An unrelated note.", claims=())
        offsets.clear()
        assert observed.revision in _held(_plan(world)) and offsets == [end] and path.read_bytes() == observed.raw
        offsets.clear()
        assert observed.revision in _held(_plan(world)) and not offsets

    # A failed source publication still captures the exact pre-image in its authored row.
    with monkeypatch.context() as patch:
        def no_source(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "fixture source write failed")

        patch.setattr(knowledge, "write_bytes_atomic", no_source)
        result = knowledge.write_knowledge_note(note.address, "Next words.", mode="append")
    assert result.reason == "publication_incomplete" and result.current.raw == observed.raw
    offsets.clear()
    shown = _held(_plan(world))
    assert observed.revision in shown and offsets[0] > 0 and offsets[1:] == [0]
    assert path.read_bytes().startswith(b"\xff") and not path.with_suffix(".checked").exists()
    note.address.path.unlink()
    registry = ToolRegistry(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root)
    assert registry.execute("knowledge_read", {"topic": note.address.topic, "scope": "global",
                                              "version": observed.revision}).endswith(observed.text)


def test_journal_proof_keeps_readers_without_copies_and_retires_an_outside_edit(world, monkeypatch):
    note = _write(world, "journaled", "Journaled source bytes.")
    retained = knowledge_versions._held_version_path(note.address, note.revision)
    history, original = [], knowledge_versions.NoteHistory.__iter__

    def checked(self):
        history.append(self.address.topic)
        return original(self)

    monkeypatch.setattr(knowledge_versions.NoteHistory, "__iter__", checked)
    assert note.revision in _held(_plan(world)) and not history and not retained.exists()
    record_path = knowledge_versions.claim_record_path(note.address.shelf, note.address.topic)
    record = json.loads(record_path.read_bytes())
    del record["journal_proof"]  # a completed claim from the previous body
    record_path.write_text(json.dumps(record), encoding="utf-8")
    old = _plan(world)
    assert history == [note.address.topic] and 0 < retained.stat().st_size <= 32
    history.clear()
    assert _held(_plan(world)) == _held(old) and not history

    outside = note.raw.replace(b"Journaled source bytes.", b"Outside edit with its entire history below the head.\n## History\nDetail.")
    note.address.path.write_bytes(outside)
    observed = knowledge.read_knowledge_note(note.address)
    body = knowledge_versions._held_version_path(note.address, observed.revision)
    assert observed.revision in _held(_plan(world)) and body.read_bytes() == outside
    later = _write(world, note.address.topic, "Later writer puts the outside bytes on the journal's old side.",
                   revision=observed.revision)
    # That write's row rebuilds the outside bytes, so their copy leaves with every other proof; the new revision's stands.
    assert not body.exists() and not body.with_suffix(".checked").exists() and not retained.exists()
    assert 0 < knowledge_versions._held_version_path(note.address, later.revision).stat().st_size <= 32

    note.address.path.unlink()
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    assert _knowledge_read(ctx, note.address.topic, scope="global", version=note.revision).endswith(note.text)
    assert _knowledge_read(ctx, note.address.topic, scope="global", version=observed.revision).endswith(observed.text)

    new = _write(world, "new", "A completed publication from the current journal.")
    new_copy = knowledge_versions._held_version_path(new.address, new.revision)
    assert new.revision in _held(_plan(world)) and not new_copy.exists()
    journal = knowledge_versions.journal_path(new.address)
    journal.rename(journal.with_suffix(".moved"))
    _write(world, "other-source", "A valid row in the replacement journal.", claims=())
    assert journal.is_file()
    assert new.revision in _held(_plan(world)) and new_copy.read_bytes() == new.raw
    new.address.path.unlink()
    assert _knowledge_read(ctx, new.address.topic, scope="global", version=new.revision).endswith(new.text)


def test_a_linked_notes_revisions_leave_one_proof_and_never_a_file_per_revision(world, monkeypatch):
    """A note only a link holds has no claim record: its first capture proves its revision from the journal once, and
    from then on each write puts the writer's proof of its new revision in place of the one before, so a capture reads
    no journal and the folder keeps one file. An outside edit is held from its exact bytes until the next write."""
    target = _write(world, "people/sasha", "Sasha's head.", claims=())
    _write(world, "work/nova", "Nova links [Sasha](../people/sasha.md).")
    folder = knowledge_versions._held_version_path(target.address, target.revision).parent
    scans, original = [], knowledge_versions.NoteHistory.__iter__

    def counted(self):
        scans.append(self.address.topic)
        return original(self)

    monkeypatch.setattr(knowledge_versions.NoteHistory, "__iter__", counted)
    assert target.revision in _held(_plan(world)) and scans == [target.address.topic]
    assert [path.name for path in folder.iterdir()] == [f"{target.revision}.md"]
    for number in range(3):
        target = _write(world, "people/sasha", f"Sasha's head, version {number}.", claims=(), revision=target.revision)
        scans.clear()
        assert target.revision in _held(_plan(world)) and not scans
        assert [path.name for path in folder.iterdir()] == [f"{target.revision}.md"]
        assert 0 < (folder / f"{target.revision}.md").stat().st_size <= 32
    outside = target.raw.replace(b"version 2", b"an outside edit")
    target.address.path.write_bytes(outside)
    observed = knowledge.read_knowledge_note(target.address)
    assert observed.revision in _held(_plan(world)) and (folder / f"{observed.revision}.md").read_bytes() == outside
    later = _write(world, "people/sasha", "Sasha's head after it.", claims=(), revision=observed.revision)
    assert [path.name for path in folder.iterdir()] == [f"{later.revision}.md"]
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    assert _knowledge_read(ctx, "people/sasha", scope="global", version=observed.revision).endswith(observed.text)
    never = _write(world, "people/nina", "Held nowhere.", claims=())
    _write(world, "people/nina", "Still held nowhere.", claims=(), revision=never.revision)
    assert not knowledge_versions._held_version_path(never.address, never.revision).parent.exists()


def test_a_read_denied_journal_cannot_back_a_held_reader(world, monkeypatch):
    note = _write(world, "restricted-journal", "Words retained before the reader is published.")
    journal = knowledge_versions.journal_path(note.address)
    path = knowledge_versions._held_version_path(note.address, note.revision)
    healthy = _held(_plan(world))
    assert "Exact reader: knowledge_read(" in healthy and not path.exists()
    open_path = Path.open

    def deny_read(path, mode="r", *args, **kwargs):
        if path == journal and mode == "rb":
            raise PermissionError(errno.EACCES, "fixture journal read denied")
        return open_path(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_read)
    assert journal.is_file() and _held(_plan(world)) == healthy and path.read_bytes() == note.raw
    note.address.path.rename(note.address.path.with_name("moved.md"))
    registry = ToolRegistry(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root)
    result = registry.execute_result("knowledge_read", {"topic": note.address.topic, "scope": "global", "version": note.revision})
    assert result.status == "ok" and result.text.endswith(note.text)


def test_failed_copy_can_only_withhold_a_reader_without_verified_journal_bytes(world, monkeypatch):
    note = _write(world, "journaled", "Recoverable without a second copy.")
    outside = _write(world, "outside", "Published before an outside edit.")
    outside.address.path.write_bytes(outside.raw.replace(b"Published before an outside edit.", b"Unjournaled bytes."))
    record = knowledge_versions.claim_record_path(note.address.shelf, note.address.topic)
    state = json.loads(record.read_bytes())
    del state["journal_proof"]
    record.write_text(json.dumps(state), encoding="utf-8")
    attempted, real_write = [], knowledge_versions.utils.write_bytes_atomic

    def no_retained_write(path, data, **kwargs):
        if "knowledge_held_versions" in path.parts:
            attempted.append(path)
            raise OSError(errno.ENOSPC, "fixture disk is full")
        return real_write(path, data, **kwargs)

    monkeypatch.setattr(knowledge_versions.utils, "write_bytes_atomic", no_retained_write)
    shown = _held(_plan(world))
    assert {path.parent for path in attempted} == {
        knowledge_versions._held_version_path(item.address, item.revision).parent for item in (note, outside)}
    assert f"Exact reader: knowledge_read(topic='journaled', scope='global', version={note.revision!r})" in shown
    assert "Exact reader unavailable: This revision could not be retained and is unavailable in the journal." in shown
    assert "Unjournaled bytes." in shown
    assert not attempted[0].parent.exists()
    note.address.path.unlink()
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    assert _knowledge_read(ctx, note.address.topic, scope="global", version=note.revision).endswith(note.text)


def test_navigation_hands_a_cold_or_edited_body_to_the_head_and_reopens_a_changed_file(world, monkeypatch):
    note = _write(world, "read-once", "First revision.")
    other = _write(world, "other-room", "Another room's words. " * 1_000, claims=("room:01",))
    knowledge._NAVIGATION.pop(note.address, None)
    knowledge._NAVIGATION.pop(other.address, None)
    monkeypatch.setattr(knowledge, "time", SimpleNamespace(time_ns=lambda: note.address.path.stat().st_ctime_ns + 10**10))
    reads, read_bytes = [], Path.read_bytes

    def counted(path):
        if path == note.address.path:
            reads.append(path)
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", counted)
    handoffs, turn_sections = [], held_notes.turn_sections

    def handoff(root, task, spec, navigation, *, ctx):
        handoffs.append(set(navigation.get("bodies", ())))
        return turn_sections(root, task, spec, navigation, ctx=ctx)

    monkeypatch.setattr(held_notes, "turn_sections", handoff)
    cold = _plan(world)
    assert "First revision." in _held(cold) and len(reads) == 1
    assert handoffs == [{note.address}] and "other-room" in _blocks(cold)[-1]["text"] and "other-room" not in _held(cold)
    assert note.address in knowledge._NAVIGATION
    reads.clear()
    assert "First revision." in _held(_plan(world)) and len(reads) == 1
    note.address.path.write_bytes(note.raw.replace(b"First revision.", b"Edited revision."))
    reads.clear()
    assert "Edited revision." in _held(_plan(world)) and len(reads) == 1

    assign = knowledge.active_claims
    note.address.path.write_bytes(note.raw.replace(b"First revision.", b"At navigation."))

    def change_after_navigation(*args, **kwargs):
        selected = assign(*args, **kwargs)
        note.address.path.write_bytes(note.raw.replace(b"First revision.", b"At capture."))
        return selected

    monkeypatch.setattr(knowledge, "active_claims", change_after_navigation)
    reads.clear()
    assert "At capture." in _held(_plan(world)) and len(reads) == 2


def test_a_saved_form_replays_only_at_the_same_density_and_request_cost(world, monkeypatch):
    head = "The held head before the frame changed. " * 1_200
    _write(world, "saved", head, summary="An authored summary.")
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.6)
    # The tight window comes from the measured request, not from a literal beside the edge: half of the request that
    # holds the head whole (the head is most of it), plus the reply reserve. The summary fits there with room.
    whole = _plan(world, 60_000, mode="low", ctx=ctx)
    assert not _cuts(whole) and head in _held(whole)
    tight = _plan(world, whole.projected_tokens_with_tools("low", []) // 2 + RESERVE, mode="low", ctx=ctx)
    assert _cuts(tight) == [("saved", "summary")]
    window = 48_000
    carried = _rebind(monkeypatch, ctx, tight, tight.messages_for("low"), window)
    assert _cuts(carried) == _cuts(tight)
    checkpoint = json.loads(json.dumps(held_notes.continuation_capture(carried, "low")))
    resumed = replace(tight.core, held_note_resume=checkpoint[held_notes.CAPTURE_KEY])

    same = _plan(world, window, mode="low", core=resumed)
    recomputed = _plan(world, window, mode="low", core=tight.core)
    assert _cuts(same) == _cuts(carried) and _held(same) == _held(carried)
    assert not _cuts(recomputed) and head in _held(recomputed)

    cost_changed = replace(resumed, user_content_json=json.dumps(TASK["text"] + " More owner words." * 20))
    repriced = _plan(world, window, mode="low", core=cost_changed)
    assert not _cuts(repriced) and _held(repriced) == _held(recomputed)

    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.0)
    recalibrated = _plan(world, window, mode="low", core=resumed)
    assert not _cuts(recalibrated) and _held(recalibrated) == _held(recomputed)


@pytest.mark.parametrize("preferred,window", [("low", 48_000), ("max", 200_000)], ids=["summary", "lower_mode"])
def test_a_cold_return_keeps_the_frame_it_saved_in_the_owners_mode(world, monkeypatch, preferred, window):
    """#3649: a cold return replays what its saved frame sent, the head's summary and Low in the owner's Max, and keeps
    the capture it saved."""
    head = "The held head before the frame changed. " * 1_200
    _write(world, "saved", head, summary="An authored summary.")
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    monkeypatch.setattr(context_fit, "_route_calibration_ratio", lambda *_a, **_kw: 1.6)
    whole = _plan(world, 60_000, mode="low", ctx=ctx)
    tight = _plan(world, whole.projected_tokens_with_tools("low", []) // 2 + RESERVE, mode=preferred, ctx=ctx)
    carried = _rebind(monkeypatch, ctx, tight, tight.messages_for("low"), window)  # a new route before any reply
    assert carried.initial_mode == "low" and _cuts(carried) == [("saved", "summary")]
    capture = json.loads(json.dumps(held_notes.continuation_capture(carried, "low")))[held_notes.CAPTURE_KEY]
    returned = _plan(world, window, mode=preferred, core=replace(tight.core, held_note_resume=capture))
    cold = context_fit.restored_start(returned, list(tight.start))
    assert cold.initial_mode == "low" and _cuts(cold) == _cuts(carried) and _held(cold) == _held(carried)
    assert cold.core.held_note_resume == capture


def test_cold_replay_prices_the_restored_tail_and_resident_schemas(world, monkeypatch):
    from ouroboros.owner_wait import rebind_restored_route

    head = "Facts kept through a wait. " * 1_900
    _write(world, "resumed", head, summary="An authored summary.")
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    resident = [{"type": "function", "function": {"name": "read_loaded_source", "description": "source " * 120}}]
    opening = _plan(world, 48_000, mode="low", ctx=ctx)
    assert not _cuts(opening) and head in _held(opening)
    later = {"role": "user", "content": "These are the owner's later words. " * 180}
    messages = [*opening.messages_for("low"), later]
    tight = _rebind(monkeypatch, ctx, opening, messages, 12_000, tool_schemas=resident)
    assert _cuts(tight) == [("resumed", "summary")] and messages[-1] == later

    def saved():
        return json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 2, resident, set())))

    def replay(state, window):
        core = replace(opening.core, held_note_resume=held_notes.restored_capture(state))
        return _plan(world, window, mode="low", core=core, tool_schemas=[])

    def fresh(state, window):
        core = replace(opening.core, supplementary_messages_json=json.dumps(state["messages"][2:]))
        return _plan(world, window, mode="low", core=core, tool_schemas=state["tool_schemas"])

    small = saved()
    assert _cuts(replay(small, 12_000)) == _cuts(fresh(small, 12_000)) == _cuts(tight)
    carried = _rebind(monkeypatch, ctx, tight, messages, 48_000, tool_schemas=resident)
    before = saved()[held_notes.CAPTURE_KEY]["frame"][-1]
    messages[-1] = {**later, "content": later["content"] + "Another word. " * 200}
    grown = _rebind(monkeypatch, ctx, carried, messages, 48_000, tool_schemas=resident)
    state = saved()
    assert state[held_notes.CAPTURE_KEY]["frame"][-1] == before + 700
    same = replay(state, 48_000)
    assert _cuts(same) == _cuts(grown) == _cuts(tight)
    assert _held(same) == _held(grown) and same.messages_for("low")[1:] == state["messages"][1:]

    changed_tail = {**state, "messages": [*state["messages"], {"role": "user", "content": "Keep going."}]}
    changed_schemas = {**state, "tool_schemas": []}
    for changed in (changed_tail, changed_schemas):
        repriced, fitted = replay(changed, 48_000), fresh(changed, 48_000)
        assert not _cuts(repriced) and _held(repriced) == _held(fitted) and head in _held(repriced)

    monkeypatch.setattr("ouroboros.loop.get_context_mode", lambda: "low")
    monkeypatch.setattr("ouroboros.owner_wait._continuation_fit_route", lambda *_a: ({
        "model": "fixture", "use_local_model": False, "model_role": "main", "model_route": {},
        "credential_profile_id": None,
    }, ""))
    ctx._actor_loaded_tool_names = set()
    ctx.active_model, ctx.active_use_local = "fixture", False
    updated = [{"type": "function", "function": {"name": "read_loaded_source", "description": "Read source."}}]
    oversized = [{"type": "function", "function": {"name": "read_loaded_source", "description": "Frozen schema. " * 15_000}}]
    for frozen, schemas in ((resident, resident), (resident, updated), (oversized, updated)):
        restored = json.loads(json.dumps(state))
        restored["tool_schemas"] = list(frozen)
        ctx.active_context_mode = "low"
        ctx.context_fit_plan = replay(restored, 48_000)
        if frozen == oversized:
            assert ctx.context_fit_plan.initial_mode == "nano"
        registry = SimpleNamespace(_ctx=ctx, schemas=lambda: schemas, get_schema_by_name=lambda _name: schemas[0])
        rebuilt = list(restored["messages"])
        plan, mode = rebind_restored_route(registry, restored, rebuilt)
        assert mode == "low" and rebuilt[-2 if schemas == updated else -1] == messages[-1]
        assert restored["tool_schemas"] == schemas
        if schemas == updated:
            fitted = fresh({**restored, "messages": rebuilt}, 48_000)
            assert not _cuts(plan) and _held(plan) == _held(fitted) and head in _held(plan)
        else:
            assert _cuts(plan) == _cuts(grown) and _held(plan) == _held(grown)


@pytest.mark.parametrize('mode', ['low', 'nano'])
def test_required_book_does_not_change_the_ordinary_held_frame_on_capture_and_restore(world, monkeypatch, mode):
    head = 'An established observation in the working room. ' * 500
    _write(world, 'resumed', head, summary='Authored durable observation.')
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK['id'])
    core = _core(world, ctx=ctx)
    core = replace(core, development_md='# Development\n\n## Review\n\n' + 'Required handbook. ' * 400)
    schemas = [{'type': 'function', 'function': {'name': 'read_loaded_source', 'description': 'Read the source.'}}]
    ordinary = _plan(world, 70_000, mode=mode, core=core, tool_schemas=schemas)
    required = _plan(world, 70_000, mode=mode, core=replace(core, development_required=True), tool_schemas=schemas)
    later = {'role': 'user', 'content': 'Keep this owner follow-up exactly.'}
    fitting = []
    for opening in (ordinary, required):
        messages = [*opening.messages_for(mode), later]
        fitted = _rebind(monkeypatch, ctx, opening, messages, 70_000, tool_schemas=schemas)
        assert fitted.initial_mode == mode and head in _held(fitted)
        state = json.loads(json.dumps(continuation_state(ctx, messages, {}, {}, 2, schemas, set())))
        capture = held_notes.restored_capture(state)
        receipt = fitted.projection(mode).memory_facts['held_note_request_tokens']
        assert capture['frame'][-1] == receipt
        replay = _plan(world, 70_000, mode=mode, core=replace(opening.core, held_note_resume=capture), tool_schemas=[])
        assert replay.initial_mode == mode and _held(replay) == _held(fitted)
        assert replay.messages_for(mode)[1:] == messages[1:]
        assert replay.projection(mode).memory_facts['held_note_request_tokens'] == receipt
        if opening.core.development_required:
            assert any(block['text'].startswith('## DEVELOPMENT.md\n') for block in _blocks(replay))
        fitting.append(receipt)
    assert fitting[0] == fitting[1]


@pytest.mark.parametrize("outlined", [False, True], ids=["whole-index", "outlined-index"])
def test_reprojection_voice_and_cold_resume_keep_held_rows_and_refresh_unrelated_addresses(world, monkeypatch, outlined):
    from ouroboros.task_results import STATUS_RUNNING, write_task_result

    head = "First version of the held head. " * 1_200
    note = _write(world, "moving", head, type="person", title="First held title", summary="First summary.")
    overview = _write(world, "overview", "Protected overview before the wait.\n\n## Still protected\nBelow the head.")
    if outlined:
        previous = _write(world, "earlier-entry", "Prior unclaimed note.", claims=(),
                          summary="A long summary only present in the full navigation. " * 1_800)
    ctx = ToolContext(repo_dir=world[0].repo_dir, drive_root=world[0].drive_root, task_id=TASK["id"])
    initial = ctx.context_fit_plan = _plan(world, 12_000, mode="low", ctx=ctx)
    assert _cuts(initial) == [("moving", "summary")] and "The summary is in the knowledge index." in _held(initial)
    assert ("Outline: every active note" in _blocks(initial)[-1]["text"]) is outlined
    ctx.active_context_mode = initial.initial_mode
    ctx.task_attempt = 1
    messages = initial.messages_for(initial.initial_mode)
    assert "current-entry" not in messages[0]["content"][-1]["text"]
    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING, chat_id=TASK["chat_id"])
    checkpoint = checkpoint_owner_wait(ctx, messages, {}, {}, 1, [], set())
    set_owner_wait(ctx.drive_root, ctx.task_id, {**checkpoint, "state": "waiting"})
    voice = input_from_context_plan(initial, model="voice-fixture", selected_tools=[], output_allowance_tokens=RESERVE)
    assert HEADING + _held(initial) in json.loads(voice.messages_json)[0]["content"][-1]["text"]

    changed = _write(world, "moving", "Edited version of the held head.", revision=note.revision,
                     type="person", title="New held title", summary="New summary.")
    new_overview = _write(world, "overview", "Protected overview after the wait.", revision=overview.revision)
    if outlined:
        previous.address.path.unlink()
    new_summary = previous.summary if outlined else "A new index entry."
    _write(world, "current-entry", "An ordinary note created during the wait.", claims=(), summary=new_summary)
    fresh = _plan(world, 150_000, mode="low")
    assert changed.revision in _held(fresh) and "Edited version" in _held(fresh)
    assert new_overview.revision in _held(fresh) and "Protected overview after the wait." in _blocks(fresh)[-1]["text"]

    cold = ToolContext(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root, task_id=ctx.task_id)
    cold.model_wait_context = None
    cold.task_attempt = 1
    handoff = {**checkpoint, "restart_transaction_id": "fixture-restart"}
    persisted = load_owner_wait(cold, handoff)
    _restore_saved_clocks(cold, {**TASK, "_owner_wait_resume": handoff}, persisted)
    same_frame = _plan(world, 12_000, mode="low", ctx=cold)
    later = {"role": "assistant", "content": "Later reply."}
    restored = [*persisted["messages"], later]
    resumed = _rebind(monkeypatch, cold, same_frame, restored, 12_000)
    assert restored[-1] == later and _cuts(resumed) == _cuts(initial) and _held(resumed) == _held(initial)
    block = restored[0]["content"][-1]["text"]
    assert block.count("First summary.") == 1 and "New summary." not in block
    assert "New held title" not in block and "current-entry" in block and "earlier-entry" not in block
    if outlined:
        assert "moving — First held title" in block
        [index] = [row for row in resumed.low_projection.memory_facts["host_sections_addressed"]
                   if row["section_id"] == "knowledge_index"]
        assert any(part.section_id == "knowledge_index" and "current-entry" in part.full_text
                   for part in resumed.core.dynamic_head_sections)
        assert index["source_ref"]["sha256"] != next(
            row["source_ref"]["sha256"] for row in initial.low_projection.memory_facts["host_sections_addressed"]
            if row["section_id"] == "knowledge_index")
    else:
        assert "[First held title](<moving.md>)" in block and new_summary in block
    assert overview.revision in _held(resumed) and new_overview.revision not in block
    assert block.count("Protected overview before the wait.") == 1 and "Below the head." in block
    # The carried companion is the overview, never WORLD, which rides the changing block after its declared head (#3231).
    carried = held_notes.continuation_capture(initial, initial.initial_mode)[held_notes.CAPTURE_KEY]["companions"]
    assert carried["shared_understanding"]["section_id"] == "shared_understanding"
    heads = [part.section_id for part in resumed.core.dynamic_head_sections]
    assert heads[0] == "shared_understanding" and "world" not in heads, heads
    assert "world" in [part.section_id for part in resumed.core.dynamic_sections]
    [receipt] = [row for row in resumed.low_projection.memory_facts["host_sections_addressed"] if row.get("held_note_form")]
    reader = receipt["source_ref"]["read"]
    registry = ToolRegistry(repo_dir=cold.repo_dir, drive_root=cold.drive_root)
    assert registry.execute(reader["tool"], reader["arguments"]).endswith(note.text)

    wider = _plan(world, 150_000, mode="low", ctx=cold)
    assert not _cuts(wider) and head in _held(wider) and note.revision in _held(wider)
    assert _blocks(wider)[-1]["text"].count("Protected overview before the wait.") == 1
    _restore_saved_clocks(cold, TASK, {"messages": messages})  # saved before held notes existed
    assert not _held(_plan(world, 150_000, ctx=cold))


# ---- the start that opens a Project room no note claims (``held_notes.room_opening``) --------------------------------

NO_CLAIM = "[Host: No active global note claims "


@pytest.fixture
def door(world, monkeypatch):
    """My human's doors over this world, each up to the task its worker is handed: New Project's handler, words typed in
    the web composer (its acceptance, the intake, the lane's first step), and ``start_task`` from such a turn, through
    the supervisor's admission into the real queue. A note claims another room: this install uses claims."""
    import asyncio
    import queue as thread_queue

    import server
    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.tools.control import _start_task
    from supervisor import message_bus, queue, worker_chat_lane, workers
    from tests._dialogue import confirm_first_use
    from tests._web_chat import _web_bridge
    from tests.conversation_carrier_support import dispatched_tasks, isolate_lane_pool

    root, offset = world[0].drive_root, [0]
    confirm_first_use(root)
    _write(world, "elsewhere", "Another room's working fact.", claims=("room:990001",))
    bridge, _echoes = _web_bridge(root, monkeypatch)
    monkeypatch.setattr(message_bus, "get_bridge", lambda: bridge)
    owner = {"owner_id": 1, "owner_chat_id": 1}

    def new_project(name):
        async def body():
            return {"name": name, "no_folder": True}

        state = SimpleNamespace(drive_root=root, repo_dir=world[0].repo_dir)
        response = asyncio.run(api_projects_create(SimpleNamespace(app=SimpleNamespace(state=state), json=body)))
        assert response.status_code == 200, response.body
        return json.loads(response.body)["project"]

    def say(text, project=None):
        room = project or {"id": "", "chat_id": 1}
        [spare] = isolate_lane_pool(monkeypatch, root, event_q=thread_queue.Queue())
        assert workers.open_repo_writer_admission()
        intake = SimpleNamespace(
            DRIVE_ROOT=root, RUNNING=workers.RUNNING, PENDING=workers.PENDING, BUDGET_ROOT_FENCES={},
            load_state=lambda: dict(owner), update_state=lambda change: change(dict(owner)),
            consciousness=SimpleNamespace(), send_with_budget=lambda *_a, **_kw: None,
            handle_chat_direct=worker_chat_lane.handle_chat_direct)
        bridge.ui_send(text, sender_session_id="window", client_message_id=f"typed-{offset[0]}",
                       chat_id=room["chat_id"], project_id=room["id"])
        offset[0] = server._process_bridge_updates(bridge, offset[0], intake)
        [task] = dispatched_tasks(spare)
        return worker_chat_lane.prepare_conversation_task(SimpleNamespace(), task, root)

    def start(turn, **where):
        events = []
        asking = SimpleNamespace(
            pending_events=events, event_queue=None, drive_root=root, current_chat_id=turn["chat_id"], task_id=turn["id"],
            project_id=turn.get("project_id") or "", task_metadata=turn["metadata"], is_direct_chat=True)
        said = _start_task(asking, "Read the survey.", title="Spring survey", workspace="none", **where)
        assert said.startswith("Queued to start: separate task"), said
        [event] = events
        held = queue.reserve_task_admission(event["task_id"], event["routing_token"], drive_root=root)
        assert held["status"] == "reserved", held
        outcome = workers.promote_chat_to_task(event, SimpleNamespace(
            enqueue_task=queue.enqueue_task, persist_queue_snapshot=queue.persist_queue_snapshot,
            DRIVE_ROOT=root, load_state=lambda: dict(owner)))
        assert outcome["status"] == "scheduled", outcome
        return next(row for row in queue.PENDING if row["id"] == event["task_id"])

    return SimpleNamespace(root=root, new_project=new_project, say=say, start=start)


def _told(world, task, room=None, *, window=0, mode="max", ctx=None):
    """The host's lines on an unclaimed room in the request this task's start sends; ``room``: the one it starts in,
    so a silent start is silent there and not in Main."""
    ctx = ctx or _scheduler(world, task["id"], task.get("metadata") or {})
    ctx.context_fit_plan = _plan(world, window, mode=mode, task=task, ctx=ctx)
    assert room is None or ctx.context_fit_plan.core.memory_view.spec.room_id == str(room["chat_id"])
    return [line for block in _blocks(ctx.context_fit_plan) for line in block["text"].splitlines() if NO_CLAIM in line]


def _unclaimed(room):
    return f"{NO_CLAIM}room:{room['chat_id']} at this start.]"


def _tail(ctx, rows, room):
    """An ordinary round's tail of the work ``_told`` started in ``room``, before a route is measured: whether it
    appended to ``rows`` (``held_note_relay``)."""
    from ouroboros import held_note_relay

    ctx.current_chat_id = int(room["chat_id"])
    return held_note_relay.append_round_changes(
        SimpleNamespace(tools=SimpleNamespace(_ctx=ctx), tool_schemas=None, round_idx=1), rows)


def test_the_first_words_typed_in_a_room_are_told_that_no_note_claims_it(world, door, monkeypatch):
    from ouroboros.start_lease import CARRY, part_kind

    project = door.new_project("Spring survey")
    first = door.say("Start here.", project)
    with monkeypatch.context() as tight:  # whole in a frame that keeps nothing it can move
        tight.setattr(context_budget, "OWNER_LOW_TARGET_TOKENS", 1_000)
        tight.setattr(context_budget, "OWNER_NANO_TARGET_TOKENS", 1_000)
        for mode in ("low", "nano"):
            ctx = _scheduler(world, first["id"], first["metadata"])
            assert _told(world, first, window=300_000, mode=mode, ctx=ctx) == [_unclaimed(project)]
            assert ctx.context_fit_plan.initial_mode == mode
    asked, listing = [], knowledge.inventory_knowledge
    with monkeypatch.context() as spy:
        spy.setattr(knowledge, "inventory_knowledge",
                    lambda *a, **kw: asked.append(kw.get("gaps")) or listing(*a, **kw))
        ctx = _scheduler(world, first["id"], first["metadata"])
        assert _told(world, first, ctx=ctx) == [_unclaimed(project)]
        assert _held(ctx.context_fit_plan) == f"\n\n{_unclaimed(project)}", "under the held notes' own heading"
        assert not _tail(ctx, [], project)
        assert asked.count([]) == 1, "one listing serves the line, the held heads and the first tail"
        asked.clear()
        # The room's next words, and a work its first turn starts from those same first words, open nothing.
        assert not _told(world, door.start(first, project_id=project["id"]), project)
        assert not _told(world, door.say("And the autumn one.", project), project)
        assert asked.count([]) == 2, "one such listing in every start: a skipped folder is unknown to its tail too"
    [part] = [part for part in ctx.context_fit_plan.core.dynamic_sections
              if getattr(part, "section_id", "") == held_notes.UNCLAIMED_ROOM]
    assert part_kind(part) == CARRY, "a note this work writes for the room never makes its kept start stale"


def test_a_start_my_human_ordered_is_told_of_the_room_it_registers_and_my_own_is_not(world, door, monkeypatch):
    from ouroboros.agent_task_pipeline import _store_task_result
    from ouroboros.owner_continue import owner_sources
    from ouroboros.project_placement import move_task_to_project, placement_basis
    from ouroboros.task_results import load_task_result
    from supervisor import queue
    from supervisor.continuation_admission import _prepare_project_room, _successor_task

    words = "Open a room for the spring survey."
    asked = door.say(words)
    assert not _told(world, asked), "a turn in Main opens no room"
    made = door.start(asked, project_name="Spring survey")
    assert _told(world, made) == [_unclaimed(made)]
    # My own start, from a wake or declared in my human's turn, integrates the room it registers as theirs does, but
    # the choice of a note for that room was its opener's to make in the same act.
    monkeypatch.setattr("ouroboros.tools.control_routing.own_time_on", lambda _ctx: True)
    for name, turn, declared in (("From a wake", {**asked, "metadata": dict(OWN_WAKE)}, {}),
                                 ("Declared mine", asked, {"mine": True})):
        own = door.start(turn, project_name=name, **declared)
        assert own["metadata"]["initiator"] == "consciousness" and "_room_made" not in own, name
        assert not _told(world, own, own), name

    # A witness of another registration under this room's number is not this one's.
    assert not _told(world, {**made, "_room_made": {**made["_room_made"], "routing_incarnation": "another"}}, made)
    # Work started into a room something else registered opens nothing: this one again, or one that stood empty.
    empty = door.new_project("Left empty")
    assert not _told(world, door.start(asked, project_id=made["project_id"]), made)
    assert not _told(world, door.start(asked, project_id=empty["id"]), empty)
    # Nor does a move, into that empty room or into one the move itself registers (Turn into project).
    for room, name in ((empty["id"], ""), ("autumn-survey", "Autumn survey")):
        moving = door.start(asked)
        place = move_task_to_project(door.root, moving["id"], room, name=name, initiated_by="owner",
                                     origin={"ref": asked["origin_message_ref"], "text": words},
                                     basis=placement_basis(door.root, moving["id"], room),
                                     running=queue.RUNNING, pending=queue.PENDING)
        [moved] = [row for row in queue.PENDING if row["id"] == moving["id"]]
        assert moved["project_id"] == room and place["reason"] == ("created" if name else "attached")
        assert not _told(world, moved, place)
    # Nor a Continue of the work that opened its room, there still.
    _store_task_result(world[0], made, "Read.", {"rounds": 1, "cost": 0}, {"tool_calls": [], "reasoning_notes": []})
    stored = load_task_result(door.root, made["id"])
    host, there = SimpleNamespace(DRIVE_ROOT=door.root), {key: made[key] for key in ("chat_id", "project_id")}
    again = _successor_task(host, made["id"], stored, {"successor_task_id": "continued", **there},
                            {"cause": "context_overflow"}, owner_sources(door.root, stored, made["id"]), {})
    again["_project_admission"] = _prepare_project_room(host, made["id"], again)
    assert not _told(world, again, made)


def test_a_restart_before_the_first_request_keeps_the_order_the_room_was_opened_by(world, door):
    from supervisor import queue

    queue.init(door.root)  # this process's own queue: what it saves is its own to restore
    made = door.start(door.say("Open a room for the spring survey."), project_name="Spring survey")
    queue.RUNNING.clear()  # the turn that asked for it is over
    assert queue.persist_queue_snapshot(reason="before the restart") is True
    queue.PENDING.clear()
    assert queue.restore_pending_from_snapshot() == 1
    [back] = queue.PENDING
    assert back is not made and _told(world, back) == [_unclaimed(made)]


def test_a_room_registered_long_ago_is_never_called_new_and_opens_only_with_my_humans_first_words(world, door, monkeypatch):
    """Being empty opens nothing. My human's first words there do, and since nothing tells a room left unused from one
    made just now, the line gives neither its age nor its maker."""
    from ouroboros import projects_registry

    with monkeypatch.context() as then:
        then.setattr(projects_registry, "utc_now_iso", lambda: "2026-03-02T10:00:00+00:00")
        worked, unused = door.new_project("Worked in first"), door.new_project("Left unused")
    assert not _told(world, door.start(door.say("Look into it."), project_id=worked["id"]), worked)
    assert not _told(world, door.say("How is it going?", worked), worked), "a room with work in it is established"
    assert _told(world, door.say("Is anyone here?", unused)) == [_unclaimed(unused)]


def _claiming(world, topic, claim, **recorded):
    """A note that names ``claim``; ``recorded=False``: authored outside the note writer, so no record holds it."""
    if recorded.get("recorded", True):
        return _write(world, topic, "Held.", claims=(claim,))
    path = knowledge.resolve_knowledge_address(world[0].drive_root, topic, "global").path
    return path.write_text(f"---\ntype: note\nclaims: ['{claim}']\n---\nHeld.", encoding="utf-8")


def _archive(world, topic):
    address = knowledge.resolve_knowledge_address(world[0].drive_root, topic, "global")
    result = knowledge.write_knowledge_note(address, "", writer="turn", mode="archive", reason="Done.",
                                            expected_revision=knowledge.read_knowledge_note(address).revision)
    assert result.ok, result.status


def _elsewhere(world, *claims):
    """The door's one claim goes: its note claims ``claims`` instead, or is archived."""
    if not claims:
        return _archive(world, "elsewhere")
    address = knowledge.resolve_knowledge_address(world[0].drive_root, "elsewhere", "global")
    return _write(world, "elsewhere", "Another fact.", claims=claims, revision=knowledge.read_knowledge_note(address).revision)


def _seeded(world):
    """A fresh install's shelf: the one note its first accepted Start of consciousness writes, by its real writer."""
    knowledge.resolve_knowledge_address(world[0].drive_root, "elsewhere", "global").path.unlink()
    seed = knowledge.resolve_knowledge_address(world[0].drive_root, own_time_seed.TOPIC, "global")
    assert own_time_seed._write(seed, "synthetic-installation") == (own_time_seed.WRITTEN, "")
    assert knowledge.active_claims(world[0].drive_root) == {"wake": [seed]}


@pytest.mark.parametrize("arrange", [
    pytest.param(lambda world, _room: _seeded(world), id="a fresh install, its seed alone"),
    pytest.param(lambda world, _room: _elsewhere(world, "wake"), id="no room is claimed anywhere"),
    pytest.param(lambda world, _room: (_elsewhere(world, "wake"), _claiming(world, "by-hand", "room:990001", recorded=False)),
                 id="the only room claim was never recorded"),
    pytest.param(lambda world, room: (_claiming(world, "survey", room), _archive(world, "survey")),
                 id="the note that named it is archived"),
])
def test_a_room_opened_where_notes_claim_anything_is_told_that_none_claims_it(world, door, arrange):
    """No earlier claim of any room is needed, and an archived note's text claims nothing."""
    project = door.new_project("Spring survey")
    first = door.say("Start here.", project)
    arrange(world, f"room:{project['chat_id']}")
    assert _told(world, first) == [_unclaimed(project)]


@pytest.mark.parametrize("arrange", [
    pytest.param(lambda world, room: _claiming(world, "survey", room), id="a note claims it"),
    pytest.param(lambda world, room: _claiming(world, "survey", room, recorded=False), id="a note names it, unrecorded"),
    pytest.param(lambda world, _room: _elsewhere(world), id="nothing is claimed here"),
    pytest.param(lambda world, _room: knowledge.resolve_knowledge_address(world[0].drive_root, "torn", "global").path.write_bytes(
        b"---\nclaims: [\xff\n---\nTorn."), id="a note could not be read"),
    pytest.param(lambda world, _room: knowledge.resolve_knowledge_address(world[0].drive_root, "torn", "global").path.write_bytes(
        b"---\nclaims: [\n---\nTorn."), id="a note's metadata does not parse"),
    pytest.param(lambda world, _room: knowledge_versions.claim_record_path(
        knowledge.resolve_knowledge_address(world[0].drive_root, "elsewhere", "global").shelf, "elsewhere").write_bytes(b"{not json"),
        id="the only claim's record could not be read"),
])
def test_an_opened_room_hears_nothing_where_a_note_names_it_nothing_is_claimed_or_a_source_is_unread(world, door, arrange):
    project = door.new_project("Spring survey")
    first = door.say("Start here.", project)
    arrange(world, f"room:{project['chat_id']}")
    assert not _told(world, first, project)


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a folder its owner may be refused")
def test_a_folder_the_opening_starts_listing_skipped_is_unknown_and_its_next_tail_reads_it(world, door):
    project = door.new_project("Spring survey")
    first = door.say("Start here.", project)
    note = _claiming(world, "surveys/spring", f"room:{project['chat_id']}")
    hidden, rows = note.address.path.parent, []
    ctx = _scheduler(world, first["id"], first["metadata"])
    hidden.chmod(0)
    try:
        assert not _told(world, first, project, ctx=ctx) and "elsewhere" in _blocks(ctx.context_fit_plan)[-1]["text"]
        assert not _tail(ctx, rows, project), "a folder still skipped says nothing of a head this view never held"
    finally:
        hidden.chmod(0o755)
    # Nothing was published since: the stamp this start read at still stands, its partial reading does not.
    assert _tail(ctx, rows, project)
    assert f'- note "surveys/spring" at {note.revision}: whole head, now held here' in rows[-1]["content"]
    assert not _tail(ctx, rows, project)
    again = _scheduler(world, first["id"], first["metadata"])
    assert not _told(world, first, ctx=again) and "surveys/spring" in _held(again.context_fit_plan)


def test_no_helper_wake_presence_or_declared_request_of_an_opened_room_carries_the_line(world, door):
    project = door.new_project("Spring survey")
    first = door.say("Start here.", project)
    carried = {**first["metadata"], CARRIED_NAMES: [f"room:{project['chat_id']}"]}
    child = {**first, "delegation_role": "subagent", "metadata": carried}
    others = {"child": child, "nanny": {**child, "configured_subagent": {"route": {"kind": "agent_session"}}},
              "declared": {**child, "configured_subagent": {"route": {"kind": "api_model"}},
                           "task_contract": {"objective": "Judge the survey", "input_sources": "declared"}},
              "wake": {**first, "metadata": {**first["metadata"], **OWN_WAKE}},
              "Presence": {**first, "_presence_turn": True}}
    for role, task in others.items():
        assert not _told(world, task, project), role
    assert not _told(world, {**first, "memory_view": {"room_id": "1"}}, {"chat_id": 1}), "a view of another room"
    assert _told(world, first) == [_unclaimed(project)]


def test_a_shelf_that_moved_meanwhile_and_a_work_that_returns_are_told_nothing(world, door, monkeypatch):
    project = door.new_project("Spring survey")
    first = door.say("Start here.", project)
    claims, pending = knowledge.active_claims, [f"room:{project['chat_id']}"]

    def then_claimed(*args, **kwargs):  # another writer claims the room after the listing, before the comparison
        found = claims(*args, **kwargs)
        if pending:
            _claiming(world, "survey", pending.pop())
        return found

    with monkeypatch.context() as meanwhile:
        meanwhile.setattr(knowledge, "active_claims", then_claimed)
        assert not _told(world, first, project) and not pending
    knowledge.resolve_knowledge_address(door.root, "survey", "global").path.unlink()

    sent = _scheduler(world, first["id"], first["metadata"])
    assert _told(world, first, ctx=sent) == [_unclaimed(project)]
    sent.active_context_mode = sent.context_fit_plan.initial_mode
    saved = json.loads(json.dumps(continuation_state(
        sent, sent.context_fit_plan.messages_for(sent.active_context_mode), {}, {}, 1, [], set())))
    back = _scheduler(world, first["id"], first["metadata"])
    back.model_wait_context = None
    _restore_saved_clocks(back, first, saved)  # as a Resume starts it, its first request kept as it was sent
    assert not _told(world, first, project, ctx=back)


def test_a_listing_asked_for_its_gaps_holds_the_ordinary_rows_and_names_only_what_it_could_not_open(world, monkeypatch):
    address = _write(world, "elsewhere", "Another fact.").address
    _write(world, "surveys/spring", "In a folder.", claims=())
    for folder in (".hidden", "named.md", "surveys/deep"):
        (address.shelf / folder).mkdir(parents=True)
        (address.shelf / folder / "inside.md").write_text("Inside.", encoding="utf-8")
    outside = world[0].drive_root / "outside"
    outside.mkdir()
    (outside / "linked.md").write_text("Behind a link.", encoding="utf-8")
    if os.name != "nt":
        (address.shelf / "linked").symlink_to(outside, target_is_directory=True)
    gaps, ordinary = [], knowledge.inventory_knowledge(address, navigation=True)
    assert knowledge.inventory_knowledge(address, navigation=True, gaps=gaps) == ordinary and gaps == []
    assert {"elsewhere", "surveys/spring", "surveys/deep/inside"} <= {row["topic"] for row in ordinary}

    denied, failed = PermissionError(errno.EACCES, "refused"), OSError(errno.EIO, "the disk failed")
    for error, strict, raised in ((denied, False, False), (denied, True, True), (failed, False, True)):
        monkeypatch.setattr(knowledge.os, "walk", lambda _top, *, onerror, error=error: onerror(error) or iter(()))
        if raised:
            with pytest.raises(type(error)):
                knowledge.inventory_knowledge(address, navigation=True, strict=strict, gaps=gaps)
        else:
            assert knowledge.inventory_knowledge(address, navigation=True, gaps=gaps) == ()
    assert gaps == [denied]


# ---- the note an accepted start was linked to (``held_notes.chosen_note_unheld``) --------------------------------------

def _linked_start(world, door):
    """A start that registered its room with ``survey`` chosen for it, waiting for its worker: its queue row carries the
    choice its admission confirmed (``_opening_claim``)."""
    made = door.start(door.say("Open a room for the spring survey."), project_name="Spring survey")
    note = _claiming(world, "survey", f"room:{made['chat_id']}")
    return {**made, "_opening_claim": {"topic": "survey", "chat_id": made["chat_id"]}}, note


def _first_request(world, task):
    """What the worker would send for ``task``, and the refusal that ends it unsent, if any."""
    messages, cap = context.build_llm_messages(*world, task, ctx=_scheduler(world, task["id"], task["metadata"]),
                                               route_resolver=lambda *_a, **_kw: _route(0))
    return json.dumps(messages, ensure_ascii=False), cap.get("authority_source_unavailable")


def _unclaim(note):
    left = knowledge.write_knowledge_note(note.address, "---\ntype: note\nclaims: []\n---\nHeld.", writer="turn",
                                          expected_revision=note.revision)
    assert left.ok, left.status


@pytest.mark.parametrize("meanwhile", [
    pytest.param(lambda _world, note: _unclaim(note), id="its claim was withdrawn"),
    pytest.param(lambda world, note: (_write(world, "hub", "See [it](survey.md).", claims=note.metadata["claims"]),
                                      _unclaim(note)), id="only another held head links it now"),
    pytest.param(lambda world, _note: _archive(world, "survey"), id="it was archived"),
    pytest.param(lambda _world, note: note.address.path.write_bytes(b"---\nclaims: [\xff\n---\nTorn."), id="it cannot be read"),
])
def test_a_start_whose_chosen_note_left_its_room_while_it_waited_sends_nothing_and_restores_nothing(world, door, meanwhile):
    made, note = _linked_start(world, door)
    request, refusal = _first_request(world, made)
    assert refusal is None and "Held." in request
    meanwhile(world, note)
    record = knowledge_versions.claim_record_path(note.address.shelf, "survey")
    stands = note.address.path.read_bytes(), record.read_bytes()

    _request, refusal = _first_request(world, made)

    assert refusal["reason_code"] == "authority_source_unavailable"
    assert refusal["source"] == {"kind": "knowledge_note", "path": "memory/knowledge/survey.md"}
    assert f"does not hold that note in room:{made['chat_id']}" in refusal["detail"]
    assert f"start_task(project_id={made['project_id']!r})" in refusal["detail"], "the way on names the room"
    assert (note.address.path.read_bytes(), record.read_bytes()) == stands, "a withdrawn link is never written again"


def test_a_chosen_note_edited_while_its_start_waited_goes_with_the_head_it_has_now(world, door):
    made, note = _linked_start(world, door)
    _write(world, "survey", "The survey moved to May.", claims=(f"room:{made['chat_id']}",), revision=note.revision)
    request, refusal = _first_request(world, made)
    assert refusal is None and "The survey moved to May." in request


def test_a_chosen_note_another_name_still_holds_is_not_held_by_the_room_it_was_chosen_for(world, door):
    """A start from a place carries that place's name beside its room. A note that claimed both stays held by the
    place, with the page its head links, once its claim of the room is withdrawn; the choice was the room's."""
    made, note = _linked_start(world, door)
    room, head = f"room:{made['chat_id']}", "Held. See [pilots](pilots.md)."
    made = {**made, "metadata": {**made["metadata"], "focus": {"place_id": "team-place", "room_chat_id": 789}}}
    _write(world, "pilots", "Ask the pilots before noon.", claims=())
    both = _write(world, "survey", head, claims=(room, "place:team-place"), revision=note.revision)
    assert f"Matched claims: '{room}', 'place:team-place'\n" in _held(_plan(world, task=made))
    assert _first_request(world, made)[1] is None, "the room's own claim is there: the start goes"

    _write(world, "survey", head, claims=("place:team-place",), revision=both.revision)

    held, refusal = _held(_plan(world, task=made)), _first_request(world, made)[1]
    assert "Matched claims: 'place:team-place'\n" in held and "Ask the pilots before noon." in held
    assert refusal and f"does not hold that note in {room}" in refusal["detail"]


def test_only_a_start_with_no_saved_work_in_the_chosen_room_is_held_to_the_choice(world, door):
    """A start that ended before its first request saved nothing: its retry sends that request, so it is held to the
    choice too. Saved work is not, a withdrawn link being ordinary by then, nor is a helper, a work that moved to
    another room or one started without a choice."""
    from ouroboros.working_checkpoint import attach_recovery

    made, note = _linked_start(world, door)
    _unclaim(note)

    def unheld(task):
        return held_notes.chosen_note_unheld(task, _core(world, task, _scheduler(world, task["id"], task["metadata"])))

    crashed = {**made, "_attempt": 2}  # as the supervisor queues it again
    assert not attach_recovery(door.root, crashed, source_task_id=made["id"], from_attempt=1, cause="worker_crash")
    assert unheld(made) and unheld(crashed)
    for case, task in {
        "a retry of saved work": {**crashed, "_working_recovery": {"from_attempt": 1}},
        "a return from a wait": {**made, "_owner_wait_resume": {"wait_id": "w"}},
        "a helper": {**made, "delegation_role": "subagent"},
        "moved since": {**made, "_opening_claim": {"topic": "survey", "chat_id": 990001}},
        "no choice": {key: value for key, value in made.items() if key != "_opening_claim"},
    }.items():
        assert unheld(task) == {}, case
