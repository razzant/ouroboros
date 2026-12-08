"""The opt-in native context choice travels from the tool to the child's request."""
import json
from pathlib import Path

import pytest

from ouroboros.agent import Env
from ouroboros.child_context import COMPOSED, FLAG
from ouroboros.chronicle_store import ChronicleStore
from ouroboros.context import build_llm_messages
from ouroboros.knowledge import resolve_knowledge_address, write_knowledge_note
from ouroboros.memory import Memory
from ouroboros.task_results import load_task_result
from ouroboros.tools.control_scheduling import _schedule_task
from ouroboros.tools.control_subagent_spec import schedule_subagent_properties
from tests._memory_inventory_shared import MIND, world
from tests.test_delegate_input_files_admission import _child_context
from tests.test_scheduled_effort_intent import _admit, _restore, runtime as scheduled_runtime
from tests._shared import configure_test_subagent


runtime = scheduled_runtime


@pytest.fixture
def start(runtime, monkeypatch):
    from ouroboros.tools.registry import ToolContext

    (runtime.drive / "settings.json").write_text("{}", encoding="utf-8")
    world(runtime.drive)
    ChronicleStore(runtime.drive).mark({"kind": "task", "task_id": "parent"}, "FIXTURE_MARK", MIND,
                                       room_id="1", scope="global")
    (runtime.drive / "memory/WORLD.md").write_text("SYNTHETIC_WORLD", encoding="utf-8")
    for topic, summary in [("briefing", "FIXTURE_AUTHORED_SUMMARY"), ("without-summary", ""),
                           ("unselected", "FIXTURE_INDEX_SUMMARY")]:
        assert write_knowledge_note(resolve_knowledge_address(runtime.drive, topic, "global"),
                                    f"---\ntitle: {topic}\nsummary: {summary}\n---\n\nFIXTURE_BODY_{topic}\n").ok
    assert write_knowledge_note(resolve_knowledge_address(runtime.drive, "people/example", "global"),
                                "---\ntitle: Example\ntype: person\nsummary: FIXTURE_PERSON_SUMMARY\n---\n").ok
    assert write_knowledge_note(resolve_knowledge_address(runtime.drive, "claim", "global"),
                                "---\ntitle: Claim\nclaims: ['room:1']\n---\n\nFIXTURE_CLAIMED_HEAD\n",
                                writer="turn").ok
    parent = ToolContext(repo_dir=runtime.repo, drive_root=runtime.drive, task_id="parent", task_depth=0,
                         current_chat_id=1, task_metadata={"root_task_id": "parent", "governing_owner_words": [
                             {"text": "FIXTURE_OWNER_WORDS", "source": "initial_user", "task_id": "parent"}]})

    def schedule(*, kind="api_model", context="FIXTURE_PARENT_BRIEF", target=None, **params):
        target = target or ("openai/effort-fixture-model" if kind == "api_model" else "codex=gpt-5.6-sol")
        actor = configure_test_subagent(monkeypatch, kind=kind, target=target)
        return _schedule_task(parent, subagent_id=actor, objective="Inspect the synthetic sources",
                              context=context, expected_output="A finding", memory_mode="empty", **params)

    return parent, schedule


def _first_messages(runtime, task, *, child=None, review_builder=None):
    child = child or _child_context(runtime, task)
    child.budget_drive_root = runtime.drive
    own = Path(task["drive_root"] or runtime.drive)
    env = Env(repo_dir=runtime.repo, drive_root=own, budget_drive_root=runtime.drive)
    return build_llm_messages(env, Memory(drive_root=own, repo_dir=runtime.repo), task, review_builder, ctx=child)


def _system_and_user(messages):
    system = "\n".join(block["text"] for message in messages if message["role"] == "system"
                       for block in message["content"] if block["type"] == "text")
    user = next(message["content"] for message in messages if message["role"] == "user")
    return system, user


def test_mixed_forms_survive_queue_restore_and_deliver_exact_sources(runtime, monkeypatch, start):
    parent, schedule = start
    monkeypatch.setenv(FLAG, "1")
    schema = schedule_subagent_properties()
    assert "Omit or pass [] to name none" in schema["knowledge_notes"]["description"]
    assert set(schema["knowledge_notes"]["items"]["properties"]["form"]["enum"]) == {
        "whole", "summary", "reference", "off"}
    forms = {"room_page": "reference", "held_notes": "off", "world": "headings",
             "knowledge": "outline", "story": "whole"}
    notes = [{"topic": topic, "scope": "global", "form": form}
             for topic, form in [("briefing", "summary"), ("without-summary", "summary"),
                                 ("unselected", "off"), ("claim", "whole")]]
    reply = schedule(memory_view=forms, knowledge_notes=notes)
    assert "briefing (global)=summary" in reply
    assert len(parent.pending_events) == 1, reply
    event = parent.pending_events[0]
    assert event["memory_view"] == forms and event["knowledge_notes"] == notes
    task = _admit(runtime, event)
    saved = load_task_result(runtime.drive, task["id"])
    assert saved["memory_view"] == forms and saved["knowledge_notes"] == notes
    monkeypatch.delenv(FLAG)
    task = _restore(runtime)
    assert task[COMPOSED] is task["metadata"][COMPOSED] is True
    assert task["memory_view"] == task["metadata"]["memory_view"] == forms
    assert task["knowledge_notes"] == task["metadata"]["knowledge_notes"] == notes

    messages, _facts = _first_messages(runtime, task)
    system, user = _system_and_user(messages)
    assert "FIXTURE_PARENT_BRIEF" in user and "FIXTURE_OWNER_WORDS" in system and "FIXTURE_MARK" in system
    assert "[BEGIN_PARENT_BRIEF]" in user and "FIXTURE_PARENT_BRIEF" not in system
    for text in ("## My story", "System prompt", "Bible", "identity", "body map"):
        assert text.lower() in system.lower(), text
    assert "[NAMED KNOWLEDGE NOTES]" not in user and "unselected" not in user
    assert "## This room (" not in system and "Parent room records: memory_read(room_id='1')" in system
    assert "## Knowledge outline" in system and "FIXTURE_INDEX_SUMMARY" not in system
    assert "FIXTURE_PERSON_SUMMARY" in system
    assert "SYNTHETIC_WORLD" not in system and "headings only" in system
    assert system.count("FIXTURE_CLAIMED_HEAD") == 1  # explicitly named whole, not the automatic head
    assert "FIXTURE_BODY_briefing" not in system and "FIXTURE_AUTHORED_SUMMARY" in system
    assert "summary unavailable (no_authored_summary)" in system
    assert "FIXTURE_BODY_unselected" not in system and "unselected" in system  # still indexed


def test_cold_continuation_remembers_the_whole_index_and_first_note_revision(runtime, monkeypatch, start):
    from ouroboros.delegation_knowledge_index import with_knowledge_index
    from ouroboros.held_notes import continuation_capture, restored_capture
    from tests.test_delegation_knowledge_index import scheduled

    parent, schedule = start
    monkeypatch.setenv(FLAG, "1")
    reply = schedule(memory_view={"knowledge": "whole"},
                     knowledge_notes=[{"topic": "briefing", "form": "summary"},
                                      {"topic": "without-summary", "form": "reference"}])
    assert len(parent.pending_events) == 1, reply
    task = _admit(runtime, parent.pending_events[0])
    child = _child_context(runtime, task)
    messages, _facts = _first_messages(runtime, task, child=child)
    system, user = _system_and_user(messages)
    assert "FIXTURE_INDEX_SUMMARY" in system
    assert "FIXTURE_AUTHORED_SUMMARY" in system and "FIXTURE_BODY_without-summary" not in system
    assert "knowledge_read(topic='without-summary', scope='global')" in user
    assert "knowledge_read(topic='briefing'" not in user
    first_delegation = [scheduled(child)]
    assert with_knowledge_index(child, first_delegation) is first_delegation
    capture = json.loads(json.dumps(continuation_capture(child.context_fit_plan, None)))
    revised = resolve_knowledge_address(runtime.drive, "briefing", "global")
    from ouroboros.knowledge import read_knowledge_note

    revision = read_knowledge_note(revised).revision
    assert write_knowledge_note(revised, "---\ntitle: Updated\nsummary: FIXTURE_REVISED_SUMMARY\n---\n",
                                expected_revision=revision).ok

    resumed = _child_context(runtime, task)
    monkeypatch.delenv(FLAG)
    resumed._held_note_capture = restored_capture(capture)
    resumed_messages, _facts = _first_messages(runtime, task, child=resumed)
    resumed_system = _system_and_user(resumed_messages)[0]
    assert "FIXTURE_INDEX_SUMMARY" in resumed_system and "FIXTURE_AUTHORED_SUMMARY" in resumed_system
    resumed_delegation = [scheduled(resumed)]
    assert with_knowledge_index(resumed, resumed_delegation) is resumed_delegation
    assert f"version='{revision}'" in resumed_system


def test_declared_can_select_named_note_but_cannot_restore_automatic_context(runtime, monkeypatch, start):
    parent, schedule = start
    monkeypatch.setenv(FLAG, "1")
    parent.task_contract = {"input_sources": "declared"}
    for forms in ({"room_page": "reference"}, {"world": "whole"}, {"knowledge": "whole"},
                  {"held_notes": "whole"}, {"story": "whole"}):
        assert "withheld by declared inputs" in schedule(memory_view=forms)
        assert not parent.pending_events
    assert "cannot widen an inherited declared selection" in schedule(input_sources="shared")
    reply = schedule(memory_view={"story": "off", "room_page": "off", "knowledge": "outline"},
                     knowledge_notes=[{"topic": "briefing", "scope": "global", "form": "whole"}])
    assert len(parent.pending_events) == 1, reply
    messages, _facts = _first_messages(runtime, _admit(runtime, parent.pending_events[0]))
    system, user = _system_and_user(messages)
    assert "FIXTURE_BODY_briefing" in system and "FIXTURE_PARENT_BRIEF" in user
    assert "FIXTURE_OWNER_WORDS" in system and "FIXTURE_MARK" in system and "## Knowledge outline" in system
    assert all(text not in system for text in ("SYNTHETIC_WORLD", "FIXTURE_CLAIMED_HEAD", "## This room (", "## My story"))


def test_gate_and_invalid_choices_refuse_before_enqueue(monkeypatch, start):
    parent, schedule = start
    monkeypatch.delenv(FLAG, raising=False)
    schema = schedule_subagent_properties()
    assert "context_selector" not in schema and "form" not in schema["knowledge_notes"]["items"]["properties"]
    assert "memory_view fields are" in schedule(memory_view={"world": "off"})
    assert not parent.pending_events
    monkeypatch.setenv(FLAG, "1")
    for args, error in [
        ({}, "require an explicit memory_view object"),
        ({"memory_view": None}, "require an explicit memory_view object"),
        ({"memory_view": {}, "context": " "}, "require a nonblank context brief"),
        ({"memory_view": {"story": True}}, "memory_view.story accepts"),
        ({"context_selector": {}}, "context_selector"),
        ({"memory_view": {"unknown": True}}, "memory_view.unknown"),
        ({"memory_view": {"room_page": "summary"}}, "memory_view.room_page accepts"),
        ({"memory_view": {"knowledge": "off"}}, "memory_view.knowledge accepts"),
        ({"memory_view": {"owner_words": False}}, "keeps my human's words"),
        ({"memory_view": {"marks": "none"}}, "keeps my human's words"),
        ({"kind": "agent_session"}, "require an explicit memory_view object"),
        ({"memory_view": {}, "kind": "agent_session", "context": " "}, "require a nonblank context brief"),
        ({"memory_view": {}, "knowledge_notes": [{"topic": "briefing", "form": "reference"}], "kind": "agent_session"},
         "knowledge_note_form_unsupported"),
        ({"knowledge_notes": [{"topic": "briefing", "form": "range"}]}, "form accepts"),
        ({"memory_view": {}, "knowledge_notes": [{"topic": "briefing", "form": "off"}, {"topic": "briefing", "form": "whole"}]},
         "again with a different form"),
    ]:
        assert error in schedule(**args)
        assert not parent.pending_events
    assert "Subagent request queued" in schedule(kind="agent_session", memory_view={})
    assert parent.pending_events[0]["native_child_context_composed"] is True


def test_compact_parent_tool_keeps_composition_instructions(monkeypatch):
    from ouroboros.openai_chat_custom import project_function_tools_to_openai_custom
    from ouroboros.tools.control import get_tools

    monkeypatch.setenv(FLAG, "1")
    tool = next(entry.schema for entry in get_tools() if entry.name == "schedule_subagent")
    projected = project_function_tools_to_openai_custom([{"type": "function", "function": tool}]).wire_tools()
    lead = projected[0]["custom"]["description"].splitlines()[0]
    assert lead == tool["description"]
    for field in ("Required memory_view: {}", "Required context", "Omitted optional blocks are off",
                  "knowledge_notes", "summary for saved authored summaries"):
        assert field in lead


def test_empty_composition_omits_background_and_outline_stays_after_delegation(runtime, monkeypatch, start):
    from ouroboros.delegation_knowledge_index import with_knowledge_index
    from ouroboros.section_floor import HostSection
    from tests.test_delegation_knowledge_index import scheduled

    parent, schedule = start
    monkeypatch.setenv(FLAG, "1")
    brief = "FIXTURE_PARENT_BRIEF " + "x" * 2001
    assert "parent composition (core and navigation)" in schedule(memory_view={}, context=brief)
    assert parent.pending_events[0]["memory_view"] == {}
    task = _admit(runtime, parent.pending_events[0])
    child = _child_context(runtime, task)
    messages, _facts = _first_messages(runtime, task, child=child, review_builder=lambda: HostSection(
        "review_continuity", "OPTIONAL_REVIEW_HISTORY\nGOVERNING_REVIEW_FACT", "GOVERNING_REVIEW_FACT"))
    system, user = _system_and_user(messages)
    assert user.count(brief) == 1 and brief not in system
    assert "GOVERNING_REVIEW_FACT" in system and "OPTIONAL_REVIEW_HISTORY" not in system
    for marker in ("FIXTURE_OWNER_WORDS", "FIXTURE_MARK", "## Knowledge outline", "FIXTURE_PERSON_SUMMARY", "memory_read"):
        assert marker in system
    for marker in ("## My story", "## This room", "SYNTHETIC_WORLD", "FIXTURE_CLAIMED_HEAD", "FIXTURE_INDEX_SUMMARY"):
        assert marker not in system
    row = [scheduled(child)]
    assert with_knowledge_index(child, row) is row


@pytest.mark.parametrize("kind, key, value", [
    ("api_model", "knowledge", "whole"), ("agent_session", "story", "off"),
])
def test_legacy_string_uses_the_role_default_even_after_queue_restore(runtime, monkeypatch, start, kind, key, value):
    parent, schedule = start
    monkeypatch.delenv(FLAG, raising=False)
    reason = f"{key} is true or false"
    reply = schedule(kind=kind, memory_view={key: value})
    assert f"not used ({reason})" in reply and len(parent.pending_events) == 1, reply
    _admit(runtime, parent.pending_events[0])
    monkeypatch.setenv(FLAG, "1")
    task = _restore(runtime)
    assert COMPOSED not in task
    messages, _facts = _first_messages(runtime, task)
    system, _ = _system_and_user(messages)
    assert "## Knowledge outline" in system and "FIXTURE_INDEX_SUMMARY" not in system
    rows = [json.loads(line) for line in (runtime.drive / "logs/events.jsonl").read_text().splitlines()]
    refusals = [row for row in rows if row.get("type") == "context_memory_view_spec_refused"]
    assert [(row["task_id"], row["reason"]) for row in refusals] == [(task["id"], reason)]


def test_session_off_preserves_explicit_documents_and_files(runtime, monkeypatch, start, tmp_path):
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.subagent_runtime import delegate_start_entry
    from tests._delegate_documents_shared import DocumentEngine
    from tests.test_delegate_input_files_admission import BRIEF, SELECTION, _parent_files, _session_first_start

    parent, schedule = start
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    _parent_files(runtime)
    explicit, automatic = tmp_path / "chosen.txt", tmp_path / "automatic.txt"
    explicit.write_bytes(b"EXPLICIT_ENGINE_DOCUMENT")
    automatic.write_bytes(b"AUTOMATIC_ENGINE_DOCUMENT")
    parent.task_contract = {"attachment_manifest": stage_task_attachments(runtime.drive, "parent", [
        {"path": str(explicit), "label": "FIXTURE_SELECTED_DOCUMENT"},
        {"path": str(automatic), "label": "FIXTURE_EXCLUDED_DOCUMENT"}])}
    monkeypatch.setenv(FLAG, "1")
    reply = schedule(kind="agent_session", target="some-route=weak-model", mode="ask", access="readonly",
                     memory_view={"inherited_attachments": "off"}, attachment_paths=["attachments/chosen.txt"],
                     input_files=SELECTION[:1], knowledge_notes=[{"topic": "briefing", "form": "summary"}])
    assert len(parent.pending_events) == 1, reply
    _admit(runtime, parent.pending_events[0])
    task = _restore(runtime)
    rows = task["task_contract"]["attachment_manifest"]
    assert [row["relpath"] for row in rows] == ["attachments/chosen.txt"]
    assert Path(rows[0]["abs_path"]).read_bytes() == explicit.read_bytes()
    engine = DocumentEngine()
    child, wake = _session_first_start((runtime, parent, engine, None), monkeypatch, task)
    payload = json.loads(wake)
    assert payload["status"] == "configured_session_started", payload
    assert [call[2] for call in engine.of("put")] == [explicit.read_bytes()]
    first = engine.of("run")[0][2]
    assert "FIXTURE_AUTHORED_SUMMARY" in first["instructions"]
    assert first["attachments"] == [{"resourceId": "res_1"}]
    assert "FIXTURE_EXCLUDED_DOCUMENT" not in first["prompt"]
    manifest = Path(first["scope"]["root"]) / "inputs.json"
    [file_row] = json.loads(manifest.read_bytes())
    assert file_row["selected_path"] == "brief.md"
    assert (manifest.parent / file_row["local"]).read_bytes() == BRIEF
    run_id = payload["startup"]["run_id"]
    from ouroboros import delegate_custody as custody

    assert custody.emit(runtime.drive, custody.SETTLED, {"run_id": run_id, "task_id": child.task_id,
                                                       "route": "some-route", "state": "failed"})
    continued = json.loads(delegate_start_entry(child, "Continue with fresh context", continue_from=run_id).text)
    assert continued["status"] == "started", continued
    second = engine.of("run")[1][2]
    assert "FIXTURE_AUTHORED_SUMMARY" not in second["instructions"] + second["prompt"]
    assert "attachments" not in second


def test_composed_nanny_first_start_retry_replays_the_captured_note(runtime, monkeypatch, start):
    from ouroboros.knowledge import read_knowledge_note
    from ouroboros.subagent_runtime import delegate_start_entry
    from tests.test_delegate_input_files import Recording
    from tests.test_delegate_input_files_admission import _session_first_start

    parent, schedule = start
    monkeypatch.setenv(FLAG, "1")
    reply = schedule(kind="agent_session", target="some-route=weak-model", mode="ask", access="readonly",
                     memory_view={}, knowledge_notes=[{"topic": "briefing", "form": "summary"}])
    assert len(parent.pending_events) == 1, reply
    _admit(runtime, parent.pending_events[0])
    engine = Recording(fail_first=True)
    child, wake = _session_first_start((runtime, parent, engine, None), monkeypatch, _restore(runtime))
    [first] = engine.requests
    invocation = json.loads(wake)["startup"]["pending_invocation_id"]
    address = resolve_knowledge_address(runtime.drive, "briefing", "global")
    assert write_knowledge_note(address, "---\ntitle: Briefing\nsummary: REVISED_AFTER_SEND\n---\n",
                                expected_revision=read_knowledge_note(address).revision).ok
    monkeypatch.delenv(FLAG)
    retried = json.loads(delegate_start_entry(child, retry_of=invocation).text)
    assert retried["status"] == "started" and retried["idempotent_recovery"] is True, retried
    assert engine.requests == [first, first]
    assert "FIXTURE_AUTHORED_SUMMARY" in first["instructions"] and "REVISED_AFTER_SEND" not in first["instructions"]


@pytest.mark.parametrize("held", ["whole", "off"])
def test_nanny_and_leaf_follow_held_selection_and_automatic_inputs(runtime, monkeypatch, start, tmp_path, held):
    from ouroboros.artifacts import stage_task_attachments
    from ouroboros.held_note_relay import append_held_changes
    from ouroboros.places import connect_place
    from ouroboros.tools.registry import ToolContext, ToolRegistry
    from tests._delegate_documents_shared import DocumentEngine
    from tests.test_delegate_input_files_admission import _session_first_start
    from tests.test_held_note_sources import SOURCE, _row, _write
    from tests.test_skill_always_in_context import _install

    parent, schedule = start
    parent.task_metadata["resource_intent"] = {"kind": "explicit_none"}
    _install(runtime.drive, "mandatory-guide")
    _install(runtime.drive, "optional-guide", always=False)
    source = tmp_path / "automatic.txt"
    source.write_bytes(b"FIXTURE_AUTOMATIC_ATTACHMENT_BYTES")
    parent.task_contract = {"context": "FIXTURE_INHERITED_CALLER_CONTEXT",
                            "notes": "FIXTURE_PREDECESSOR_NOTES", "review_notes": "FIXTURE_REVIEW_NOTES",
                            "attachment_manifest": stage_task_attachments(
                                runtime.drive, "parent", [{"path": str(source), "label": "FIXTURE_AUTOMATIC_ATTACHMENT"}])}
    connect_place(runtime.drive, connector="fixture", provider="chat", account_id="T", scope="account",
                  place_id="t-account")
    registry = ToolRegistry(repo_dir=runtime.repo, drive_root=runtime.drive)
    registry.set_context(ToolContext(repo_dir=runtime.repo, drive_root=runtime.drive, task_id="note-writer"))
    link = f"---\nclaims:\n- room:1\nsources:\n- source: {SOURCE}\n  to: room:1\n---\nFIXTURE_LINKED_HEAD\n"
    assert _write(registry, "linked", link, mode="overwrite").startswith("✅")
    _row(runtime.drive, "FIXTURE_LINKED_ROW")

    monkeypatch.setenv(FLAG, "1")
    view = {key: held for key in ("held_notes", "installed_skills", "inherited_attachments",
                                  "predecessor_notes", "review_continuity")}
    reply = schedule(kind="agent_session", target="some-route=weak-model", mode="ask", access="readonly",
                     memory_view=view, knowledge_notes=[{"topic": "briefing", "form": "summary"}])
    assert len(parent.pending_events) == 1, reply
    _admit(runtime, parent.pending_events[0])
    monkeypatch.delenv(FLAG)
    task = _restore(runtime)
    engine = DocumentEngine()
    child, wake = _session_first_start((runtime, parent, engine, None), monkeypatch, task)
    assert json.loads(wake)["status"] == "configured_session_started", wake
    leaf = engine.of("run")[0][2]
    path = Path(leaf["scope"]["root"]) / "inputs.json"
    files = [path.parent / item["local"] for item in json.loads(path.read_bytes())]
    assert any(file.name == source.name and file.read_bytes() == source.read_bytes() for file in files) is (held == "whole")

    messages, _facts = _first_messages(runtime, task, child=child)
    system, user = _system_and_user(messages)
    native = system + "\n" + user
    external = leaf["prompt"] + "\n" + leaf["instructions"]
    for packet in (native, external):
        assert packet.count("FIXTURE_PARENT_BRIEF") == 1 and "FIXTURE_INHERITED_CALLER_CONTEXT" not in packet
        for marker in ("FIXTURE_OWNER_WORDS", "FIXTURE_MARK", "FIXTURE_PARENT_BRIEF",
                       "FIXTURE_AUTHORED_SUMMARY", "MANDATORY-GUIDE_SENTINEL"):
            assert marker in packet
        for marker in ("FIXTURE_LINKED_HEAD", "optional-guide", "FIXTURE_PREDECESSOR_NOTES",
                       "FIXTURE_REVIEW_NOTES", "FIXTURE_AUTOMATIC_ATTACHMENT"):
            assert (marker in packet) is (held == "whole"), marker
    assert ("FIXTURE_LINKED_ROW" in external) is (held == "whole")
    _row(runtime.drive, "FIXTURE_NEXT_LINKED_ROW")
    append_held_changes(child, messages)
    assert ("FIXTURE_NEXT_LINKED_ROW" in json.dumps(messages)) is (held == "whole")


@pytest.mark.parametrize("view", [{}, {"room_page": "reference", "world": "whole"}], ids=["core", "selected"])
def test_composed_api_first_http_request(tmp_path, monkeypatch, view):
    from tests.test_first_input_selection_wire import WireModel, _episode, _run, _seals

    monkeypatch.setenv(FLAG, "1")

    def select(ctx):
        ctx.task_metadata["governing_owner_words"] = [
            {"text": "WIRE_OWNER_WORDS", "source": "initial_user", "task_id": "parent"}]
        ChronicleStore(ctx.drive_root).mark({"kind": "task", "task_id": "parent"}, "WIRE_MARK", MIND,
                                            room_id="1", scope="global")
        note = resolve_knowledge_address(ctx.drive_root, "wire-note", "global")
        assert write_knowledge_note(note, "---\ntitle: Wire note\nsummary: SAVED_WIRE_SUMMARY\n---\nWIRE_NOTE_BODY\n").ok
        return {"memory_view": view, "knowledge_notes": [{"topic": "wire-note", "scope": "global", "form": "summary"}]}

    evidence = tmp_path / "wire-evidence"
    evidence.mkdir()
    with WireModel(evidence, retry=False) as model:
        episode = _episode(tmp_path, monkeypatch, model, "shared", schedule_args=select)
        final, _usage, _trace = _run(episode)
        assert final == "Cooperation complete."
        raw = Path(model.received[0]["path"]).read_bytes()
        assert _seals(episode, model)
    for marker in (b"GOVERNANCE_CONSTITUTION", b"GOVERNANCE_SYSTEM", b"WIRE_OWNER_WORDS", b"WIRE_MARK",
                   b"INHERITED_BIOGRAPHY", b"INHERITED_REGISTRY", b"## Knowledge outline", b"SAVED_WIRE_SUMMARY"):
        assert marker in raw
    assert raw.count(b"DECLARED_FACTS") == 1 and b"[BEGIN_PARENT_BRIEF]" in raw
    assert (b"INHERITED_WORLD" in raw) is bool(view)
    assert (b"Parent room records: memory_read" in raw) is bool(view)
    for omitted in (b"WIRE_NOTE_BODY", b"INHERITED_ATTACHMENT", b"INHERITED_REVIEW", b"INHERITED_PARENT_NOTES",
                    b"INHERITED_PARENT_CONTEXT"):
        assert omitted not in raw
