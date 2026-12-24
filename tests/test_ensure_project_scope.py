"""move_to_project validates before emitting and never optimistically changes execution scope."""

import json
from types import SimpleNamespace

import pytest

from ouroboros.tools.control import _move_to_project


def context(root, **kw):
    return SimpleNamespace(task_id="one", drive_root=root, budget_drive_root=root, task_metadata={},
                           task_contract={}, project_id="old", pending_events=[], event_queue=None, **kw)


def test_deferred_move_keeps_scope_until_durable_binding(tmp_path):
    ctx = context(tmp_path)
    result = _move_to_project(ctx, project_name="Room")
    assert result == "Move of this work to project 'room' requested; until it lands this work stays in its present room."
    assert ctx.project_id == "old"
    [event] = ctx.pending_events
    assert event["type"] == "ensure_project_scope" and event["task_id"] == "one"
    assert event["project_id"] == "room" and event["_project_admission"]["project"] is None


def test_named_start_and_move_pin_the_replacement_before_transport(tmp_path):
    from ouroboros import projects_registry as registry
    from ouroboros.project_admission import named_project_view
    from ouroboros.tools.control_routing import _start_rooms

    registry.create_project(tmp_path, "room", name="Room")
    registry.begin_project_deletion(tmp_path, "room")
    registry.complete_project_deletion(tmp_path, "room")
    occupied = named_project_view(tmp_path, "Room")["project_id"]
    registry.create_project(tmp_path, occupied, name="Another room")
    ctx = context(tmp_path)
    result = _move_to_project(ctx, project_name="Room")
    [event] = ctx.pending_events
    pid = event["project_id"]
    assert result == f"Move of this work to project '{pid}' requested; until it lands this work stays in its present room."
    assert ctx.project_id == "old"
    assert pid not in {"room", occupied} and pid == event["_project_admission"]["project_id"]
    assert event["_project_admission"]["project"] is None
    assert _start_rooms(ctx, "", "Room", "https://example.invalid/repo.git", private=False) == (pid, pid, "")
    assert _start_rooms(ctx, "room", "Room", "", private=False) == ("room", "room", "")
    registry.create_project(tmp_path, pid, name="Room", admission_basis=event["_project_admission"])
    assert _start_rooms(ctx, "", "Room", "", private=False) == (pid, pid, "")

    # A source promotion keeps its id as the name when the title is too long.
    title = "a" * (registry.PROJECT_NAME_MAX + 1)
    base = named_project_view(tmp_path, title)["project_id"]
    registry.create_project(tmp_path, base)
    registry.begin_project_deletion(tmp_path, base)
    registry.complete_project_deletion(tmp_path, base)
    replacement = named_project_view(tmp_path, title)["project_id"]
    registry.create_project(tmp_path, replacement, origin="promote_chat_to_task")
    assert _start_rooms(ctx, "", title, "https://example.invalid/repo.git", private=False) == (
        replacement, replacement, "")
    # Older source promotions dropped ordinary names too; such a room still answers to its name.
    unnamed = named_project_view(tmp_path, "Київ")["project_id"]
    registry.create_project(tmp_path, unnamed, origin="promote_chat_to_task")
    assert _start_rooms(ctx, "", "Київ", "", private=False) == (unnamed, unnamed, "")


def test_a_renamed_room_is_not_found_by_its_old_name(tmp_path):
    from ouroboros import projects_registry as registry
    from ouroboros.tools.control_routing import _start_rooms

    registry.create_project(tmp_path, "room", name="Room")
    registry.update_project(tmp_path, "room", name="Studio")
    ctx = context(tmp_path)
    result = _move_to_project(ctx, project_name="Room")
    [event] = ctx.pending_events
    pid = event["project_id"]
    assert result == f"Move of this work to project '{pid}' requested; until it lands this work stays in its present room."
    assert ctx.project_id == "old"
    assert pid != "room" and event["_project_admission"]["project"] is None
    assert _start_rooms(ctx, "", "Room", "", private=False) == (pid, pid, "")
    assert _start_rooms(ctx, "room", "Room", "", private=False) == ("room", "room", "")


@pytest.mark.parametrize("name", ["A plan for the north garden and the orchard behind the old stone wall", "Київ."])
def test_a_move_preserves_the_name_used_to_create_the_room(tmp_path, name):
    from ouroboros import projects_registry as registry
    from ouroboros.project_facts import project_id_from_display_name

    room = registry.create_project(tmp_path, project_id_from_display_name(name), name=name)
    ctx = context(tmp_path)
    result = _move_to_project(ctx, project_name=name)
    [event] = ctx.pending_events
    assert result.startswith(f"Move of this work to project '{room['id']}' requested;") and ctx.project_id == "old"
    assert event["_project_admission"]["project"]["id"] == event["project_id"] == room["id"]


def test_a_move_chooses_by_the_whole_title_a_sourced_room_could_only_key(tmp_path):
    from ouroboros import projects_registry as registry
    from ouroboros.project_admission import named_project_view

    title = "x" * registry.PROJECT_NAME_MAX + " east"
    pid = named_project_view(tmp_path, title)["project_id"]
    registry.create_project(tmp_path, pid, origin="promote_chat_to_task", chosen_from=title)
    for name, found in ((title, True), (title.replace("east", "west"), False), (pid, False)):
        ctx = context(tmp_path)
        result = _move_to_project(ctx, project_name=f" {name} ")
        [event] = ctx.pending_events
        assert result.startswith(f"Move of this work to project '{event['project_id']}' requested;") and ctx.project_id == "old"
        assert event["project_name"] == name and (event["project_id"] == pid) is found


def test_a_pending_start_by_id_names_that_id_not_the_title_beside_it(tmp_path):
    from ouroboros.tools.control import _start_task

    ctx = context(tmp_path, current_chat_id=1, last_owner_delivery=None)
    answer = _start_task(ctx, "Water the beds", title="Beds", project_id="orchard", project_name="Garden")
    [event] = ctx.pending_events
    assert f'Queued to start: separate task {event["task_id"]} "Beds" for project \'orchard\';' in answer
    assert "Garden" not in answer
    assert (event["project_id"], event["project_name"], event["project_by_name"]) == ("orchard", "Garden", False)


@pytest.mark.parametrize("origin", ["promote_chat_to_task", "reconcile"])
def test_renaming_a_room_to_its_id_does_not_make_it_answer_to_the_original_name(tmp_path, origin):
    from ouroboros import projects_registry as registry
    from ouroboros.project_admission import named_project_view
    from ouroboros.project_facts import project_id_from_display_name

    name = "x" * 64 + " east"
    pid = project_id_from_display_name(name)
    room = registry.create_project(tmp_path, pid, origin=origin)
    assert named_project_view(tmp_path, name)["project_id"] == pid  # a title was genuinely absent
    registry.update_project(tmp_path, pid, name=name)
    registry.update_project(tmp_path, pid, name=pid)
    selected = named_project_view(tmp_path, name)
    assert selected["project"] is None and selected["project_id"] != pid
    kept = named_project_view(tmp_path, pid)["project"]
    assert kept["id"] == pid and kept["chat_id"] == room["chat_id"]


@pytest.mark.parametrize("name", ["Київ", "x" * 70])
def test_a_room_rebuilt_from_its_store_answers_to_the_name_it_was_created_under(tmp_path, name):
    from ouroboros import projects_registry as registry
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.tools.control_routing import _start_rooms

    pid = project_id_from_display_name(name)
    registry._save(tmp_path, {"projects": []})
    (tmp_path / "projects" / pid).mkdir(parents=True)
    (tmp_path / "projects" / pid / ".project.json").write_text(json.dumps({"id": pid}), encoding="utf-8")
    assert registry.reconcile_projects(tmp_path) == 1
    room = registry.get_project(tmp_path, pid)
    assert (room["name"], room["origin"]) == (pid, "reconcile")  # the store recorded no title
    assert _start_rooms(context(tmp_path), "", name, "", private=False) == (pid, pid, "")


def test_subagent_and_empty_arguments_emit_nothing(tmp_path):
    ctx = context(tmp_path)
    assert "TOOL_ARG_ERROR" in _move_to_project(ctx, project_name="", project_id="")
    ctx.task_contract = {"lineage": {"delegation_role": "subagent"}}
    assert "subagents inherit" in _move_to_project(ctx, project_name="Room")
    assert not ctx.pending_events


@pytest.mark.parametrize("value", ["../escape", "Bad Name!"])
def test_invalid_id_is_refused(tmp_path, value):
    ctx = context(tmp_path)
    assert "TOOL_ARG_ERROR" in _move_to_project(ctx, project_id=value)
    assert not ctx.pending_events


def test_unreadable_binding_is_unknown_not_permission_to_move(tmp_path, monkeypatch):
    """The bindings cannot be read now (their import recorded failed, or the store that holds them cannot answer),
    whichever reader placement uses: refused, nothing emitted. The same move over bindings that read and name no
    binding for this work proceeds to its routing event."""
    from ouroboros import store
    from ouroboros.projects_registry import create_project
    from tests._bindings import break_bindings, heal_bindings

    create_project(tmp_path, "room")  # a registry that reads: only the bindings differ between the moves
    ctx = context(tmp_path)
    break_bindings(tmp_path)
    assert "SCOPE_REJECTED" in _move_to_project(ctx, project_name="Room")
    heal_bindings(tmp_path)

    def busy(*_args, **_kwargs):
        raise store.StoreBusy("test: the store that holds the bindings cannot answer now")

    with monkeypatch.context() as patch:
        patch.setattr(store, "open_store", busy)
        assert "SCOPE_REJECTED" in _move_to_project(ctx, project_name="Room")
    assert not ctx.pending_events and ctx.project_id == "old"
    assert _move_to_project(ctx, project_name="Room").startswith("Move of this work to project 'room' requested;")
    assert [event["type"] for event in ctx.pending_events] == ["ensure_project_scope"] and ctx.project_id == "old"


def test_rejected_move_does_not_change_execution_scope(tmp_path, monkeypatch):
    ctx = context(tmp_path)
    monkeypatch.setattr("ouroboros.tools.control._emit_and_wait_for_routing",
                        lambda *a: ("live", {"status": "rejected", "reason": "project_binding_failed"}))
    assert "SCOPE_REJECTED" in _move_to_project(ctx, project_name="Room")
    assert ctx.project_id == "old"
