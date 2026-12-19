"""Project decisions are reversible; accepted new work reopens without changing routing authority."""
import ast
import json
import queue
from types import SimpleNamespace

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from ouroboros import dialogue_store as ds, projects_registry as registry
from ouroboros.gateway.client_contracts import ProjectUpdateRequest
from ouroboros.gateway.router import collect_routes
from ouroboros.gateway.schema import validate_ingress
from ouroboros.tools.control import _close_project, _list_projects, get_tools
from supervisor import message_ingress, terminal_delivery
from tests._chronicle_pages import read_everything

CLOSED = {"at": "2026-10-01T10:00:00Z", "by": "ouroboros:one", "note": "The work is finished."}


def context(root):
    return SimpleNamespace(task_id="one", drive_root=root / "execution", budget_drive_root=root,
                           task_metadata={}, task_contract={}, event_queue=queue.Queue())


@pytest.fixture
def room(tmp_path):
    registry.create_project(tmp_path, "alpha", name="Alpha", working_dir="/example", origin="owner_ui")
    return tmp_path


def test_closed_is_optional_reversible_metadata_without_a_routing_change(room):
    before = registry.get_project(room, "alpha")
    assert "closed" not in before
    saved = registry.update_project(room, "alpha", closed=CLOSED)
    assert {k: v for k, v in saved.items() if k not in {"closed", "closures"}} == before and saved["closures"] == 1
    assert registry.get_project(room, "alpha", strict=True)["closed"] == CLOSED
    assert registry.list_projects(room)[0]["closed"] == CLOSED
    assert registry.projects_summary(room)[0]["closed"] == CLOSED
    assert registry.project_admission_basis("alpha", saved) == registry.project_admission_basis("alpha", before)
    assert registry.update_project(room, "alpha", name="Renamed")["closed"] == CLOSED
    reopened = registry.update_project(room, "alpha", closed=None)
    assert "closed" not in reopened and reopened["name"] == "Renamed" and reopened["closures"] == 1
    assert "closed" not in json.loads((room / "state/projects.json").read_text())["projects"][0]


def test_each_actual_close_is_counted_once_and_kept_on_reopen_by_every_writer(room):
    """A local return address names the count (``return_identity``): routing identity stays, and only an actual
    close, whoever closes, moves it; an owner's or new work's reopen keeps it."""
    from ouroboros.project_closure import return_identity

    base = registry.get_project(room, "alpha")["routing_incarnation"]
    assert return_identity(registry.get_project(room, "alpha"), "alpha", registry.PROJECT_ACTIVE) == base
    registry.update_project(room, "alpha", closed=CLOSED)
    registry.update_project(room, "alpha", closed={**CLOSED, "note": "Again."})  # already closed: not counted
    assert registry.get_project(room, "alpha")["closures"] == 1
    closed = registry.get_project(room, "alpha")
    assert return_identity(closed, "alpha", registry.PROJECT_ACTIVE) == ""  # proved not open
    registry.update_project(room, "alpha", closed=None)
    registry.update_project(room, "alpha", closed=None)  # already open: nothing
    opened = registry.get_project(room, "alpha")
    assert opened["closures"] == 1 and opened["routing_incarnation"] == base
    assert return_identity(opened, "alpha", registry.PROJECT_ACTIVE) == base + "#1"
    registry.update_project(room, "alpha", closed=CLOSED)
    registry.bind_task_to_project(room, "new", "alpha", origin={"absent": "system"})  # new work reopens
    opened = registry.get_project(room, "alpha")
    assert "closed" not in opened and opened["closures"] == 2
    assert return_identity(opened, "alpha", registry.PROJECT_ACTIVE) == base + "#2"
    assert return_identity(opened, "other", registry.PROJECT_ACTIVE) == ""  # another room's chat


def test_a_room_closed_before_closes_were_counted_counts_that_close_when_it_reopens():
    """A legacy row (synthetic): closed, with no count. Its reopen counts the close it missed, so an address minted
    before it does not revive; a malformed count proves nothing and refuses a new close."""
    from ouroboros.project_closure import apply_closed, return_identity

    legacy = {"id": "alpha", "lifecycle": "active", "routing_incarnation": "example-1", "closed": dict(CLOSED)}
    assert apply_closed(legacy, None) is True and legacy["closures"] == 1 and "closed" not in legacy
    assert return_identity(legacy, "alpha", "active") == "example-1#1"
    assert apply_closed(legacy, None) is False and legacy["closures"] == 1
    never = {"id": "alpha", "lifecycle": "active", "created_at": "2026-01-01T00:00:00Z"}
    assert apply_closed(never, None) is False and "closures" not in never
    assert return_identity(never, "alpha", "active") == "2026-01-01T00:00:00Z"  # never closed: as before
    for count in (-1, "2", True, None):
        broken = {**never, "closures": count}
        assert return_identity(broken, "alpha", "active") is None
        with pytest.raises(ValueError, match="closures"):
            apply_closed(broken, CLOSED)
        assert "closed" not in broken


@pytest.mark.parametrize("value", [True, False, "closed", {}, [], {**CLOSED, "by": ""},
                                  {**CLOSED, "at": None}, {**CLOSED, "note": 1}, {**CLOSED, "extra": "x"},
                                  {**CLOSED, "delivery": ""}])
@pytest.mark.parametrize("already_closed", [False, True])
def test_malformed_closure_refuses_the_whole_partial_update(room, value, already_closed):
    if already_closed:
        registry.update_project(room, "alpha", closed=CLOSED)
    path = room / "state/projects.json"
    before = path.read_bytes()
    with pytest.raises(ValueError, match="closed"):
        registry.update_project(room, "alpha", name="Not saved", closed=value)
    assert path.read_bytes() == before


def test_new_task_reopens_but_invalid_and_replayed_bindings_do_not(room, monkeypatch):
    from ouroboros import store, store_bindings
    from tests._bindings import break_bindings, heal_bindings

    registry.bind_task_to_project(room, "old", "alpha", origin={"absent": "system"})
    registry.update_project(room, "alpha", closed=CLOSED)
    registry.bind_task_to_project(room, "old", "alpha", origin={"absent": "system"})
    assert registry.get_project(room, "alpha")["closed"] == CLOSED
    with pytest.raises(ValueError):
        registry.bind_task_to_project(room, "invalid", "alpha", origin={})
    assert registry.get_project(room, "alpha")["closed"] == CLOSED
    with monkeypatch.context() as patch:
        patch.setattr(store_bindings, "bind", lambda *a: (_ for _ in ()).throw(OSError("disk full")))
        with pytest.raises(OSError):
            registry.bind_task_to_project(room, "failed", "alpha", origin={"absent": "system"})
    assert registry.get_project(room, "alpha")["closed"] == CLOSED
    break_bindings(room)  # the store refuses the bind (typed), nothing is written
    with pytest.raises(store.StoreMigrating):
        registry.bind_task_to_project(room, "refused", "alpha", origin={"absent": "system"})
    heal_bindings(room)
    assert registry.get_project(room, "alpha")["closed"] == CLOSED
    assert registry.project_id_for_task(room, "failed") == registry.project_id_for_task(room, "refused") == ""
    registry.bind_task_to_project(room, "new", "alpha", origin={"absent": "system"})
    assert "closed" not in registry.get_project(room, "alpha")
    assert registry.project_id_for_task(room, "new") == "alpha"


@pytest.mark.parametrize("writer", ["accept_chat", "log_chat"])
def test_only_a_fresh_accepted_owner_message_reopens_its_room(room, writer):
    chat = registry.get_project(room, "alpha")["chat_id"]
    registry.create_project(room, "other")
    registry.update_project(room, "other", closed=CLOSED)
    write = getattr(message_ingress, writer)

    def incoming(source, identity, user=1):
        args = (chat, user, "Owner words") if writer == "accept_chat" else ("in", chat, user, "Owner words")
        return write(*args, source=source, client_message_id=identity, drive_root=room)

    registry.update_project(room, "alpha", closed=CLOSED)
    incoming("skill_repair", "skill")
    incoming("web", "other-user", user=2)
    assert registry.get_project(room, "alpha")["closed"] == CLOSED
    incoming("web", "owner")
    assert "closed" not in registry.get_project(room, "alpha")
    assert registry.get_project(room, "other")["closed"] == CLOSED
    if writer == "accept_chat":
        registry.update_project(room, "alpha", closed=CLOSED)
        assert incoming("web", "owner").duplicate
        assert registry.get_project(room, "alpha")["closed"] == CLOSED


def test_rejected_owner_append_does_not_reopen(room, monkeypatch):
    chat = registry.get_project(room, "alpha")["chat_id"]
    registry.update_project(room, "alpha", closed=CLOSED)
    monkeypatch.setattr(ds, "append", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(RuntimeError, match="persisted"):
        message_ingress.accept_chat(chat, 1, "Words", source="web", client_message_id="owner", drive_root=room)
    assert registry.get_project(room, "alpha")["closed"] == CLOSED


def test_mind_closes_and_reopens_with_one_durable_system_row_per_change(room):
    ctx = context(room)
    before = registry.get_project(room, "alpha")
    assert _close_project(ctx, "alpha", "Finished.").startswith("OK:")
    closed = registry.get_project(room, "alpha")
    assert closed["closed"]["by"] == "ouroboros:one" and closed["closed"]["note"] == "Finished."
    assert closed["routing_incarnation"] == before["routing_incarnation"]
    assert closed["lifecycle"] == registry.PROJECT_ACTIVE
    assert "already closed" in _close_project(ctx, "alpha", "Finished.")
    assert _close_project(ctx, "alpha", "More work.", reopen=True).startswith("OK:")
    assert "closed" not in registry.get_project(room, "alpha")
    assert "already open" in _close_project(ctx, "alpha", "More work.", reopen=True)
    events = [ctx.event_queue.get_nowait(), ctx.event_queue.get_nowait()]
    assert ctx.event_queue.empty()
    assert len(terminal_delivery.pending_deliveries(room)) == 2
    for event in events:
        assert event["role"] == "system" and event["system_type"] == "project_closure"
        assert event["chat_id"] == before["chat_id"] and not event.get("task_id")
        assert event["text"].startswith("Ouroboros ") and "(one)" not in event["text"], "which work: the notice's detail"
        assert event["progress_meta"]["notice"]["details"] == "by task one"
    assert closed["closed"]["at"] not in events[0]["text"]
    assert "Finished." in events[0]["text"] and "message from you" not in events[0]["text"]
    # Reopening is the closure's step; the mind's note is a value put back as written, never translated (RV4 3, 11).
    assert events[0]["progress_meta"]["notice"]["step"] == "reopen_project"
    assert events[0]["progress_meta"]["notice"]["values"] == {"note": "Finished."}
    assert "reopened" in events[1]["text"] and "More work." in events[1]["text"]
    assert "step" not in events[1]["progress_meta"]["notice"]


def test_owner_and_mind_share_one_idempotent_closure_transition(room, monkeypatch):
    ctx = context(room)
    _close_project(ctx, "alpha", "Finished.")
    original = registry.get_project(room, "alpha")["closed"]
    app = Starlette(routes=collect_routes(data_dir=room))
    app.state.drive_root = room
    saves, save = [], registry._save
    monkeypatch.setattr(registry, "_save", lambda *args, **kwargs: (saves.append(True), save(*args, **kwargs))[1])
    with TestClient(app) as client:
        assert client.post("/api/projects/alpha/update", json={"closed": True}).json()["project"]["closed"] == original
        assert "already closed" in _close_project(ctx, "alpha", "A later reason.")
        assert not saves
        assert "closed" not in client.post("/api/projects/alpha/update", json={"closed": False}).json()["project"]
        assert len(saves) == 1
        assert "already open" in _close_project(ctx, "alpha", "Again.", reopen=True)
        client.post("/api/projects/alpha/update", json={"closed": False})
        assert len(saves) == 1
        saved = client.post("/api/projects/alpha/update", json={"closed": True}).json()["project"]["closed"]
        assert saved["by"] == "owner"
        assert "already closed" in _close_project(ctx, "alpha", "Again.")
        assert registry.get_project(room, "alpha")["closed"] == saved and len(saves) == 2


@pytest.mark.parametrize("chat_id", [1, 0, -1, 777, None, "invalid"])
def test_nonproject_owner_messages_skip_the_registry(room, monkeypatch, chat_id):
    monkeypatch.setattr(registry, "list_reserved_projects", lambda *a, **kw: pytest.fail("no registry census"))
    message_ingress.reopen_for_owner_message(room, {"direction": "in", "source": "web", "user_id": 1, "chat_id": chat_id})


def test_mind_refusal_and_notice_failure_keep_their_actual_effects(room, monkeypatch):
    ctx = context(room)
    ctx.task_contract = {"lineage": {"delegation_role": "subagent"}}
    assert "subagents inherit" in _close_project(ctx, "alpha", "Done")
    ctx.task_contract = {}
    for pid, note, reopen in [("../alpha", "Done", False), ("alpha", "", False), ("alpha", "Done", "false")]:
        assert "TOOL_ARG_ERROR" in _close_project(ctx, pid, note, reopen)
    assert "closed" not in registry.get_project(room, "alpha") and ctx.event_queue.empty()
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome", lambda *a, **kw: "unavailable")
    assert "unavailable; the project change is saved" in _close_project(ctx, "alpha", "Done")
    assert registry.get_project(room, "alpha")["closed"]["note"] == "Done"
    registry.begin_project_deletion(room, "alpha")
    assert "no longer active" in _close_project(ctx, "alpha", "Return", True)
    assert registry.get_reserved_project(room, "alpha")["closed"]["note"] == "Done"


def test_open_projects_are_listed_oldest_first_after_dialogue_activity_and_before_limit(room):
    for pid, at in [("alpha", "2026-01-01"), ("beta", "2026-01-02"), ("closed", "2025-01-01"), ("deleted", "2024-01-01")]:
        registry.create_project(room, pid, origin="owner_ui")
        registry.update_project(room, pid, last_active_at=at)
    registry.update_project(room, "closed", closed=CLOSED)
    registry.begin_project_deletion(room, "deleted")
    chat = registry.get_project(room, "alpha")["chat_id"]
    ds.append(room, "chat", {"direction": "out", "chat_id": chat, "text": "New activity", "ts": "2026-02-01"})
    assert [p["id"] for p in registry.list_projects(room, closed=False, oldest_first=True)] == ["beta", "alpha"]
    assert registry.projects_summary(room, closed=False, oldest_first=True, limit=1)[0]["id"] == "beta"
    text = _list_projects(context(room), closed=False, oldest_first=True)
    assert text.index("beta") < text.index("alpha") and "deleted" not in text
    assert "last_active_at=2026-02-01" in text and "closed=false" in text
    text = _list_projects(context(room), closed=True)
    assert '"note": "The work is finished."' in text and '"by": "ouroboros:one"' in text
    # Every listed room here has held activity (owner-made rooms, one with a fresh message), and none has
    # a task running: the reader says when each was last active and whether it is closed, never "running".
    everything = _list_projects(context(room))
    assert "closed=false" in everything and '"note": "The work is finished."' in everything
    assert "running" not in everything


@pytest.mark.parametrize("closed,oldest_first,limit", [
    (False, True, 50), (False, True, 80), (False, True, 999), (True, False, 50), (None, False, 200),
])
def test_project_reader_pages_reach_every_match_and_stop_on_the_last_page(room, closed, oldest_first, limit):
    path = room / "state/projects.json"
    data = json.loads(path.read_text())
    template = data["projects"][0]
    data["projects"] = [{**template, "id": f"room-{i:03}", "chat_id": 10000 + i,
                         "last_active_at": f"2026-10-{i // 24 + 1:02}T{i % 24:02}:00:00Z",
                         **({"closed": CLOSED} if i % 5 == 0 else {})} for i in range(300)]
    path.write_text(json.dumps(data))
    expected = [p["id"] for p in data["projects"] if closed is None or ("closed" in p) == closed]
    if not oldest_first:
        expected.reverse()
    params, seen, pages = {"limit": limit, "closed": closed, "oldest_first": oldest_first}, [], 0
    while True:
        text = _list_projects(context(room), **params)
        ids = [line[2:].split(" — ", 1)[0] for line in text.splitlines() if line.startswith("- ")]
        assert ids and len(ids) <= min(limit, 200)
        seen.extend(ids)
        pages += 1
        next_calls = [line.removeprefix("Next: ") for line in text.splitlines() if line.startswith("Next: ")]
        if len(seen) == len(expected):
            assert not next_calls  # includes a full final page, not just a short page
            break
        assert len(next_calls) == 1 and pages < 10
        call = ast.parse(next_calls[0], mode="eval").body
        assert isinstance(call, ast.Call) and call.func.id == "list_projects"
        params = {kw.arg: ast.literal_eval(kw.value) for kw in call.keywords}
        assert params["start"] == len(seen)
    assert pages > 1 and seen == expected and len(seen) == len(set(seen))
    assert "Next:" not in _list_projects(context(room), start=len(expected), closed=closed, oldest_first=oldest_first)
    assert [p["id"] for p in registry.projects_summary(room, limit=3)] == ["room-299", "room-298", "room-297"]
    schema = next(e.schema for e in get_tools() if e.name == "list_projects")
    assert schema["parameters"]["properties"]["start"]["default"] == 0


@pytest.mark.parametrize("start", [-1, True, 1.5, "1", None])
def test_project_reader_refuses_invalid_offsets(room, start):
    assert "TOOL_ARG_ERROR" in _list_projects(context(room), start=start)


def test_list_projects_reports_an_unreadable_registry_instead_of_claiming_no_projects(room):
    """An unproved emptiness is a typed error (``GET /api/projects``' own readability check), never
    an authoritative "no projects": the registry lost beside its commit witness, and one holding no
    readable room, both answer PROJECTS_ERROR."""
    path = room / "state/projects.json"
    data = json.loads(path.read_text())
    path.unlink()  # lost beside the witness ``create_project`` touched: unreadable, not provably empty
    text = _list_projects(context(room))
    assert "PROJECTS_ERROR" in text and "No matching projects" not in text
    app = Starlette(routes=collect_routes(data_dir=room))
    app.state.drive_root = room
    with TestClient(app) as client:
        assert client.get("/api/projects?all=1").status_code == 500
    path.write_text(json.dumps({**data, "projects": [{"id": "../not-a-project"}]}))  # no readable room
    text = _list_projects(context(room))
    assert "PROJECTS_ERROR" in text and "No matching projects" not in text


def test_list_projects_still_answers_no_projects_for_a_provably_empty_registry(tmp_path):
    path = tmp_path / "state/projects.json"
    app = Starlette(routes=collect_routes(data_dir=tmp_path))
    app.state.drive_root = tmp_path
    with TestClient(app) as client:
        assert "No matching projects" in _list_projects(context(tmp_path))
        assert client.get("/api/projects?all=1").json() == {"projects": [], "complete": True}
        path.parent.mkdir(exist_ok=True)
        path.write_text('{"projects": []}')
        assert "No matching projects" in _list_projects(context(tmp_path), closed=True)
        response = client.get("/api/projects?all=1")
        assert response.status_code == 200 and response.json()["projects"] == []


def test_list_projects_reports_a_damaged_lifecycle_instead_of_claiming_no_projects(room):
    """The tool never mistakes a damaged lifecycle for a filter match count of zero."""
    from ouroboros.project_admission import display_registry_snapshot

    path = room / "state/projects.json"
    data = json.loads(path.read_text())
    template = data["projects"][0]

    def write(rows):
        path.write_text(json.dumps({**data, "projects": rows}))

    write([{**template, "id": "damaged", "chat_id": 50001, "lifecycle": "unknown"}])
    text = _list_projects(context(room))
    assert "PROJECTS_ERROR" in text and "No matching projects" not in text
    assert "PROJECTS_ERROR" in _list_projects(context(room), closed=True)  # the closed filter masks no damage
    assert registry.list_sidebar_projects(room) == []  # the lenient read (no require_readable) is unchanged
    write([{**template, "id": "damaged", "chat_id": 50001, "lifecycle": "unknown"},
           {**template, "id": "gone", "chat_id": 50002, "lifecycle": "tombstoned"}])
    assert "PROJECTS_ERROR" in _list_projects(context(room))
    write([{**template, "id": "gone", "chat_id": 50002, "lifecycle": "tombstoned"}])
    assert "No matching projects" in _list_projects(context(room))
    assert "No matching projects" in _list_projects(context(room), closed=False)
    write([{**template, "id": "healthy", "chat_id": 50003},
           {**template, "id": "damaged", "chat_id": 50001, "lifecycle": "unknown"}])
    text = _list_projects(context(room))
    assert "healthy" in text and "PROJECTS_ERROR" not in text
    rows = {row["id"]: row for row in display_registry_snapshot(room)["projects"]}
    assert rows["damaged"]["chat_id"] == 50001 and rows["damaged"]["lifecycle"] == "unknown"


@pytest.mark.parametrize("unreadable", [None, {"chat_id": 50001}, {"id": "damaged", "chat_id": 0},
                                       {"id": "damaged", "chat_id": 50001, "lifecycle": "unknown"}])
def test_skipped_project_beside_tombstone_does_not_prove_empty_sidebar(room, unreadable, monkeypatch):
    from ouroboros import project_admission

    path = room / "state/projects.json"
    data = json.loads(path.read_text())
    healthy = {**data["projects"][0], "last_active_at": "2026-01-01T00:00:00Z"}
    gone = {**healthy, "id": "gone", "chat_id": 50002, "lifecycle": "tombstoned"}
    another = {**healthy, "id": "beta", "chat_id": 50003, "last_active_at": "2099-01-01T00:00:00Z"}
    app = Starlette(routes=collect_routes(data_dir=room))
    app.state.drive_root = room
    with TestClient(app) as client:
        path.write_text(json.dumps({**data, "projects": [gone, unreadable]}))
        assert client.get("/api/projects?all=1").status_code == 500
        assert "PROJECTS_ERROR" in _list_projects(context(room))
        reserved = {gone["chat_id"]}
        if isinstance(unreadable, dict) and unreadable.get("lifecycle") == "unknown":
            reserved.add(50001)  # the unreadable sidebar row still reserves its valid chat identity
        assert registry.readable_rooms(room) == reserved

        path.write_text(json.dumps({**data, "projects": [gone, unreadable, healthy]}))
        response = client.get("/api/projects?all=1")
        assert response.status_code == 200 and response.json()["complete"] is False, "the skipped room is unknown"
        assert [row["id"] for row in response.json()["projects"]] == [healthy["id"]]

    reads, snapshot = [], project_admission._registry_snapshot

    def observed(*args, **kwargs):
        reads.append(True)
        return snapshot(*args, **kwargs)

    monkeypatch.setattr(project_admission, "_registry_snapshot", observed)

    def page(**kwargs):
        text = _list_projects(context(room), **kwargs)
        assert len(reads) == 1  # filtered and paged results must not re-open the registry for completeness
        reads.clear()
        assert not any(word in text for word in ("damaged", "50001", "gone"))
        return text

    everything = page()
    assert "- alpha —" in everything and "Project registry read is incomplete" in everything
    closed = page(closed=True)
    assert "No readable projects match on this page" in closed and "Project registry read is incomplete" in closed
    assert "No matching projects" not in closed and "PROJECTS_ERROR" not in closed

    path.write_text(json.dumps({**data, "projects": [gone, unreadable, healthy, another]}))
    first = page(closed=False, oldest_first=True, limit=1)
    assert "- alpha —" in first and "Next: list_projects(start=1, limit=1, oldest_first=True, closed=False)" in first
    last = page(closed=False, oldest_first=True, limit=1, start=1)
    assert "- beta —" in last and "Next:" not in last and "Project registry read is incomplete" in last
    past = page(closed=False, oldest_first=True, limit=1, start=2)
    assert "No readable projects match on this page" in past and "Next:" not in past
    assert "Project registry read is incomplete" in past

    path.write_text(json.dumps({**data, "projects": [gone, healthy, another]}))
    assert page(closed=True).startswith("No matching projects.")
    assert page(closed=False, start=2).startswith("No matching projects.")


def test_closure_tool_matches_move_access_and_publishes_its_arguments(tmp_path, monkeypatch):
    from ouroboros import consciousness_authority as ca
    from ouroboros.contracts.task_constraint import TaskConstraint
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    monkeypatch.setenv("OUROBOROS_RUNTIME_MODE", "advanced")
    entries = {e.name: e for e in get_tools()}
    assert "close_project" in entries
    assert entries["close_project"].schema["parameters"]["required"] == ["project_id", "note"]
    for mode in (None, "local_readonly_subagent", "acting_subagent"):
        tools = ToolRegistry(repo_dir=tmp_path, drive_root=tmp_path)
        ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path,
                          task_constraint=TaskConstraint(mode=mode, allow_enable=False) if mode else None)
        tools.set_context(ctx)
        assert bool(tools.get_schema_by_name("close_project")) == bool(tools.get_schema_by_name("move_to_project"))
        assert bool(tools.get_schema_by_name("close_project")) == (mode is None)
    for level in ca.LEVELS:
        disabled = ca.disabled_tools_for(level)
        assert ("close_project" in disabled) == ("move_to_project" in disabled)


def test_owner_update_and_client_contracts_agree(room):
    app = Starlette(routes=collect_routes(data_dir=room))
    app.state.drive_root = room
    with TestClient(app) as client:
        for value in ("true", 1, 0, None, {}, []):
            assert client.post("/api/projects/alpha/update", json={"name": "Unsaved", "closed": value}).status_code == 400
        saved = client.post("/api/projects/alpha/update", json={"closed": True}).json()["project"]
        assert saved["closed"]["by"] == "owner" and saved["name"] == "Alpha"
        assert client.get("/api/projects").json()["projects"][0]["closed"] == saved["closed"]
        document = client.get("/api/contract").json()
        assert document["schemas"]["ProjectUpdateRequest"]["properties"]["closed"] == {"type": "boolean"}
        listed = document["schemas"]["ProjectListResponse"]["properties"]["projects"]["items"]
        assert set(listed["properties"]["closed"]["required"]) == {"at", "by", "note"}
        assert "closed" not in listed.get("required", [])
        assert "closed" not in client.post("/api/projects/alpha/update", json={"closed": False}).json()["project"]
    assert validate_ingress({"closed": False}, ProjectUpdateRequest) == []
    assert validate_ingress({"closed": "false"}, ProjectUpdateRequest)


@pytest.mark.parametrize("order", ["before", "after"])
def test_closing_a_project_makes_its_note_the_rooms_page_and_links_its_own_notice_by_its_delivery(tmp_path, monkeypatch,
                                                                                                  order):
    """S2: the closing note is the room's last page over its open rows, signed by the closing focus as
    ``chronicle_write(kind='page')`` signs one, then the host posts its System notice under the delivery the page names:
    that one row, landed before the page fixed its rows or after it, is the page's, never an open row of my other
    conversations, and the page's reader names its address; a reopening's notice is its own and keeps the project in
    view; an already closed project writes no second page or notice; a refused page leaves the closure standing, says
    why and still owes its notice; nothing open writes none, and the closed record holds the notice: out of my view
    until a reopening."""
    from ouroboros import chat_chain, memory_inventory as mi, memory_view as mv
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools import chronicle
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    rooms = shared.world(tmp_path)
    alpha = str(rooms["alpha"])
    ds.append(tmp_path, "chat", {"chat_id": int(alpha), "direction": "in", "ts": "2026-09-06T00:00:00+00:00",
                                 "text": "is the export done?", "source": "web", "client_message_id": "alpha-late"})
    opened = {entry[0]["row_sha256"] for entry in mi.open_room_rows(tmp_path, alpha)}
    delivered = {}

    def deliver(event, **_kw):  # the bus stores a System row once per delivery, as the outbox does
        if event["delivery_id"] not in delivered:
            delivered[event["delivery_id"]] = row = {
                "chat_id": int(event["chat_id"]), "direction": "system", "type": "project_closure", "text": event["text"],
                "ts": f"2026-09-06T00:0{len(delivered) + 1}:00+00:00", "delivery_id": event["delivery_id"]}
            ds.append(tmp_path, "chat", row)
        return terminal_delivery.ENQUEUE_QUEUED

    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome", lambda _root, event, **kw: deliver(event))
    publish = chronicle.publish_covered_page
    if order == "before":  # the notice lands after the page read its open rows, before the page fixes its own
        def landed_first(root, store, author, room, text, covers, **kw):
            deliver({"chat_id": room, "text": "closed", "delivery_id": kw.get("closure_delivery", "")})
            return publish(root, store, author, room, text, covers, **kw)
        monkeypatch.setattr(chronicle, "publish_covered_page", landed_first)
    # The closing focus read the room it closes: the page's read floor is not this test's subject (its own are below).
    ctx = read_everything(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="one", current_chat_id=1))
    note = "Finished: the export works; nothing is left open."
    said = _close_project(ctx, "alpha", note)
    assert said.startswith("OK: project alpha is closed.") and "is its room's page" in said, said
    store = ChronicleStore(tmp_path)
    [page] = store.room_records(alpha, kinds=("page",))
    assert page["text"] == note and set(page["covers"]["rows"]) == opened and page["covers"]["mode"] == "open_to"
    assert page["metadata"]["closes_project"] == "alpha" and page["author"]["kind"] == "mind"
    [notice] = delivered.values()
    assert page["metadata"]["closure_delivery"] == notice["delivery_id"] and len(mi.open_room_rows(tmp_path, alpha)) == 1
    main = {"id": "main0001", "type": "task", "chat_id": 1, "_is_direct_chat": True}

    def held():
        view = mv.capture_memory_view(tmp_path, main, mv.view_spec_for_task(main, tmp_path))
        return {room["room_id"] for group in view.conversations for room in group["rooms"]}
    assert alpha not in held()  # open there, linked below its page
    reader = chronicle._memory_read(ctx, node_id=page["id"])
    assert chat_chain.format_address(chat_chain.row_address(notice)) in reader, reader
    assert "already closed" in _close_project(ctx, "alpha", "Again.") and len(store.room_records(alpha, kinds=("page",))) == 1
    assert _close_project(ctx, "alpha", "A new export failure.", reopen=True).startswith("OK: project alpha is open.")
    assert len(delivered) == 2 and alpha in held()  # the reopening's own notice keeps the project in view
    monkeypatch.setattr(chronicle, "publish_covered_page", lambda *a, **kw: (_ for _ in ()).throw(OSError("disk full")))
    refused = _close_project(ctx, "beta", "Beta is done.")
    assert "Its page was not written (OSError: disk full); the closure stands." in refused and len(delivered) == 3
    assert registry.get_project(tmp_path, "beta")["closed"]["note"] == "Beta is done."
    registry.create_project(tmp_path, "gamma", name="Gamma")
    gamma = str(registry.get_project(tmp_path, "gamma")["chat_id"])
    assert "Nothing is open in its room: no page." in _close_project(ctx, "gamma", "Never started.")
    assert registry.get_project(tmp_path, "gamma")["closed"]["delivery"] == list(delivered)[-1]
    assert gamma not in held()  # its one row, the notice, is the closed record's: nothing is open there
    assert _close_project(ctx, "gamma", "Started after all.", reopen=True).startswith("OK: project gamma is open.")
    assert gamma in held()  # reopening removes the record: its notices are the room's open rows again


def test_closure_stands_when_its_page_write_is_unconfirmed(tmp_path, monkeypatch):
    from ouroboros import chronicle_store
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    alpha = str(shared.world(tmp_path)["alpha"])
    ds.append(tmp_path, "chat", {"chat_id": int(alpha), "direction": "in", "ts": "2026-09-06T00:00:00+00:00",
                                 "text": "is the export done?", "source": "web", "client_message_id": "alpha-late"})
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda *_a, **_kw: terminal_delivery.ENQUEUE_QUEUED)
    append = chronicle_store.append_jsonl

    def lose_page_confirmation(path, tx, **kwargs):
        assert append(path, tx, **kwargs)
        return not any(row["kind"] == "page" for row in tx["records"])

    monkeypatch.setattr(chronicle_store, "append_jsonl", lose_page_confirmation)
    ctx = read_everything(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="one", current_chat_id=1))
    note = "Finished the report."
    response = _close_project(ctx, "alpha", note)

    assert response.startswith("OK: project alpha is closed.")
    assert "Chronicle write was not confirmed" in response and "not written" not in response
    assert registry.get_project(tmp_path, "alpha")["closed"]["note"] == note
    [page] = chronicle_store.ChronicleStore(tmp_path).room_records(alpha, kinds=("page",))
    assert page["id"] in response and note in _memory_read(ctx, node_id=page["id"])


@pytest.mark.parametrize("rule", [1, None])
def test_a_closing_page_keeps_the_lead_mark_of_the_invocation_that_closed_the_project(tmp_path, monkeypatch, rule):
    """The closing note is written as ``chronicle_write(kind='page')`` writes one: from an invocation whose request
    carried the lead rule it stores ``lead_rule``, from an unmarked one it stores none."""
    from ouroboros import tool_call_log as calls
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    alpha = str(shared.world(tmp_path)["alpha"])
    ds.append(tmp_path, "chat", {"chat_id": int(alpha), "direction": "in", "ts": "2026-09-06T00:00:00+00:00",
                                 "text": "is the export done?", "source": "web", "client_message_id": "alpha-late"})
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda _root, _event, **_kw: terminal_delivery.ENQUEUE_QUEUED)
    ctx = read_everything(ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="one", current_chat_id=1))
    with calls.invocation_scope({"chronicle_lead_rule": rule}):
        said = _close_project(ctx, "alpha", "Finished: the export works. Nothing is left open.")
    assert "is its room's page" in said, said
    [page] = ChronicleStore(tmp_path).room_records(alpha, kinds=("page",))
    assert page["metadata"].get("lead_rule") == rule


def _alpha_with_open_rows(tmp_path, monkeypatch):
    """``(the Alpha project's room, its open rows oldest first)``; the closure's notice is queued, never stored."""
    from ouroboros import memory_inventory as mi
    from tests import _memory_inventory_shared as shared

    alpha = str(shared.world(tmp_path)["alpha"])
    ds.append(tmp_path, "chat", {"chat_id": int(alpha), "direction": "in", "ts": "2026-09-06T00:00:00+00:00",
                                 "text": "is the export done?", "source": "web", "client_message_id": "alpha-late"})
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda _root, _event, **_kw: terminal_delivery.ENQUEUE_QUEUED)
    opened = sorted(mi.open_room_rows(tmp_path, alpha), key=lambda entry: entry[2])
    assert len(opened) > 1
    return alpha, opened


def test_a_closer_shown_its_projects_open_rows_whole_seals_all_of_them(tmp_path, monkeypatch):
    """The closing page meets the read floor every page meets. A focus standing in the project's room, whose
    accepted request carried that room's open rows whole, seals every one of them: the result a close had before."""
    from ouroboros import memory_reading, memory_view as mv
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.registry import ToolContext
    from tests.test_memory_reading_follows_delivery import _ctx as accepted_view

    alpha, opened = _alpha_with_open_rows(tmp_path, monkeypatch)
    task = {"id": "closer01", "type": "task", "chat_id": int(alpha)}
    snapshot = mv.capture_memory_view(tmp_path, task, mv.view_spec_for_task(task, tmp_path))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="closer01", current_chat_id=int(alpha))
    ctx.context_fit_plan, ctx.active_context_mode = accepted_view(snapshot).context_fit_plan, "max"
    memory_reading.note_view(ctx, None, [{"role": "system", "content": mv.render_room(snapshot)}])
    said = _close_project(ctx, "alpha", "Finished: the export works.")
    assert said.startswith("OK: project alpha is closed.") and said.endswith(f"sealing {len(opened)} open rows."), said
    [page] = ChronicleStore(tmp_path).room_records(alpha, kinds=("page",))
    assert set(page["covers"]["rows"]) == {entry[0]["row_sha256"] for entry in opened}
    assert page["metadata"]["closes_project"] == "alpha" and page["metadata"]["coverage_facts"]["left_open"] == {}


def test_a_closer_that_read_nothing_of_the_room_closes_the_project_without_a_page_and_is_told_what_stays_open(
        tmp_path, monkeypatch):
    """A close from Main by a focus that read none of the project's open rows: the project is closed all the same,
    no page is written by status alone, and the reply names the count and scope of the reader for open rows."""
    from ouroboros import chat_chain, memory_inventory as mi, memory_view as mv
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.registry import ToolContext

    alpha, opened = _alpha_with_open_rows(tmp_path, monkeypatch)
    first, last = (chat_chain.format_address(entry[0]) for entry in (opened[0], opened[-1]))
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="closer01", current_chat_id=1)
    said = _close_project(ctx, "alpha", "Finished: the export works.")
    assert said.startswith("OK: project alpha is closed. Room notice queued.") and "⚠️" not in said, said
    assert said.endswith(
        " No page: nothing open in its room was shown to me whole or read."
        f" {len(opened)} rows stay open there (not shown to this writer whole or read), {first} to {last}: "
        f"memory_read(room_id='{alpha}', rows=true, from='{first}', to='{last}')."
        " Reader ranges may include rows outside the selection."), said
    assert ChronicleStore(tmp_path).room_records(alpha, kinds=("page",)) == []
    assert registry.get_project(tmp_path, "alpha")["closed"]["note"] == "Finished: the export works."
    assert len(mi.open_room_rows(tmp_path, alpha)) == len(opened)  # nothing was sealed
    # What a later start shows of it (a consequence stated, not decided here): the closed project's room still
    # stands among my other conversations with its open rows, as any room's do.
    main = {"id": "main0001", "type": "task", "chat_id": 1, "_is_direct_chat": True}
    view = mv.capture_memory_view(tmp_path, main, mv.view_spec_for_task(main, tmp_path))
    assert alpha in {room["room_id"] for group in view.conversations for room in group["rooms"]}


def test_a_closer_that_read_part_of_the_room_seals_that_part_and_is_told_the_rest(tmp_path, monkeypatch):
    from ouroboros import chat_chain
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.registry import ToolContext
    from tests.test_memory_reading_follows_delivery import read

    alpha, opened = _alpha_with_open_rows(tmp_path, monkeypatch)
    addresses = [chat_chain.format_address(entry[0]) for entry in opened]
    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="closer01", current_chat_id=1)
    read(ctx, call_id="r1", room_id=alpha, rows=True, **{"from": addresses[-1], "to": addresses[-1]})
    said = _close_project(ctx, "alpha", "Finished: the export works.")
    [page] = ChronicleStore(tmp_path).room_records(alpha, kinds=("page",))
    assert page["covers"]["rows"] == [opened[-1][0]["row_sha256"]] and page["metadata"]["closes_project"] == "alpha"
    rest = len(opened) - 1
    assert said.startswith("OK: project alpha is closed.") and said.endswith(
        f" The closing note is its room's page {page['id']}, sealing 1 open rows."
        f" {rest} rows stay open there (not shown to this writer whole or read), {addresses[0]} to {addresses[-2]}: "
        f"memory_read(room_id='{alpha}', rows=true, from='{addresses[0]}', to='{addresses[-2]}')."
        + (" Reader ranges may include rows outside the selection." if rest > 1 else "")), said
    left = page["metadata"]["coverage_facts"]["left_open"]["not shown to this writer whole or read"]
    assert (left["count"], left["from"], left["to"]) == (rest, addresses[0], addresses[-2])


def _resume_import_for_closure(room, monkeypatch, first, delayed, live):
    from ouroboros import dialogue_import, store
    from ouroboros.chronicle_store import ChronicleStore
    from tests import _dialogue

    def interrupt(*_args):
        raise SystemExit("interrupted cutover")

    dialogue_import.cutover(room)
    ds.append(room, "chat", first)
    dialogue_import.export_for_older_body(room)
    _dialogue.seed(room, live={"chat": [delayed]})
    with monkeypatch.context() as stopped:
        stopped.setattr(dialogue_import, "import_segment", interrupt)
        with pytest.raises(SystemExit, match="interrupted cutover"):
            dialogue_import.cutover(room)
    store.close_connections()
    ds.append(room, "chat", live)
    dialogue_import.cutover(room)
    chronicle = ChronicleStore(room)
    assert chronicle.ensure_activated()["kind"] == "activation"
    assert chronicle.publish([], scan_state={"legacy_frontier": {"status": "exact", "pos": 0}}).ok
    return chronicle


@pytest.fixture
def resumed_close_room(room, monkeypatch):
    """One interrupted cutover: the last address is neither last by ordinal nor last by display time."""
    from ouroboros import chat_chain, memory_inventory
    from tests import _memory_inventory_shared as shared

    chat = registry.get_project(room, "alpha")["chat_id"]
    delayed = shared.msg("2026-11-29T00:03:00Z", "Delayed import.", chat_id=chat,
                         source="presence:test", type="place_arrival", historical_import={"authorship": "platform_account"})
    live = shared.msg("2026-11-29T00:02:00Z", "Continued live.", chat_id=chat, source="web")
    chronicle = _resume_import_for_closure(
        room, monkeypatch, shared.msg("2026-11-29T00:01:00Z", "Outside this project."), delayed, live)
    # Keep the closure's own System notice out of the synthetic chronology.
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda *_args, **_kw: terminal_delivery.ENQUEUE_QUEUED)
    alpha = str(chat)
    entries = list(chat_chain.iter_room_rows(room, alpha))
    assert [row["text"] for _address, row, _pos in entries] == [delayed["text"], live["text"]]
    assert entries[0][2] > entries[1][2]
    assert [address for address, _meta, _pos in memory_inventory.open_room_rows(room, alpha)] == [
        entries[1][0], entries[0][0]]
    return room, chronicle, alpha, entries


def _read_for_close(ctx, room, first, last):
    from ouroboros import memory_reading
    from ouroboros.chat_chain import format_address
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.chronicle import _memory_read

    bounds = {"from": format_address(first[0]), "to": format_address(last[0])}
    with invocation_scope({"tool_call_id": "close-read"}):
        result = _memory_read(ctx, room_id=room, rows=True, **bounds)
    assert first[1]["text"] in result and last[1]["text"] in result, result
    memory_reading.note_view(ctx, None, [{"role": "tool", "tool_call_id": "close-read", "content": result}])


def test_close_project_seals_all_read_rows_after_resumed_import(resumed_close_room):
    from ouroboros import memory_inventory
    from ouroboros.tools.registry import ToolContext

    root, chronicle, alpha, entries = resumed_close_room
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="closer01", current_chat_id=int(alpha))
    _read_for_close(ctx, alpha, *entries)
    said = _close_project(ctx, "alpha", "The interrupted conversation is settled.")
    assert said.startswith("OK: project alpha is closed.") and "is its room's page" in said, said
    [page] = chronicle.room_records(alpha, kinds=("page",))
    assert page["covers"]["rows"] == [entry[0]["row_sha256"] for entry in entries], "R5_CLOSE_EDGE"
    assert page["metadata"]["coverage_facts"]["left_open"] == {}
    assert memory_inventory.open_room_rows(root, alpha) == []


@pytest.mark.parametrize("read_first", [False, True], ids=["nothing-read", "first-read"])
def test_close_project_names_unread_rows_after_resumed_import(resumed_close_room, read_first):
    from ouroboros import chat_chain, memory_inventory
    from ouroboros.tools.registry import ToolContext

    root, chronicle, alpha, entries = resumed_close_room
    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="closer01", current_chat_id=1)
    if read_first:
        _read_for_close(ctx, alpha, entries[0], entries[0])
    said = _close_project(ctx, "alpha", "The conversation is closed.")
    assert said.startswith("OK: project alpha is closed."), said
    unread = entries[int(read_first):]
    start, end = (chat_chain.format_address(entry[0]) for entry in (unread[0], unread[-1]))
    assert f"{len(unread)} rows stay open there (not shown to this writer whole or read)" in said, said
    assert f"memory_read(room_id='{alpha}', rows=true, from='{start}', to='{end}')" in said, said
    assert ("Reader ranges may include rows outside the selection." in said) == (len(unread) > 1)
    pages = chronicle.room_records(alpha, kinds=("page",))
    if read_first:
        [page] = pages
        assert page["covers"]["rows"] == [entries[0][0]["row_sha256"]]
    else:
        assert pages == []
    assert {entry[0]["row_sha256"] for entry in memory_inventory.open_room_rows(root, alpha)} == {
        entry[0]["row_sha256"] for entry in unread}


def _view_cutoffs(root, alpha):
    from dataclasses import replace

    from ouroboros import memory_view as mv

    spec = mv.ROLE_DEFAULTS["integrator"]
    own = mv.capture_memory_view(root, {"id": "closer01", "chat_id": int(alpha)},
                                 replace(spec, room_id=alpha, other_conversations=False))
    elsewhere = mv.capture_memory_view(root, {"id": "closer01", "chat_id": 1}, replace(spec, room_id="1"))
    [other] = [item for group in elsewhere.conversations for item in group["rooms"] if item["room_id"] == alpha]
    return own, other


def test_snapshot_to_bound_follows_coordinates_after_resumed_import(resumed_close_room):
    from ouroboros import chat_chain, memory_inventory
    from ouroboros.tools.chronicle import _chronicle_write
    from ouroboros.tools.registry import ToolContext

    root, chronicle, alpha, entries = resumed_close_room
    own, other = _view_cutoffs(root, alpha)
    assert own.room["newest"] == other["newest"] == chat_chain.format_address(entries[-1][0])
    assert other["last"] == entries[0][2]

    ctx = ToolContext(repo_dir=root, drive_root=root, task_id="closer01", current_chat_id=1)
    _read_for_close(ctx, alpha, *entries)
    said = _chronicle_write(ctx, kind="page", room_id=alpha, text="The imported and live words are settled.",
                            covers={"to": other["newest"]})
    pages = chronicle.room_records(alpha, kinds=("page",))
    assert len(pages) == 1 and pages[0]["covers"]["count"] == len(entries), said
    assert memory_inventory.open_room_rows(root, alpha) == []


def test_a_closing_page_and_the_views_newest_bound_name_the_newest_copy_not_the_first(resumed_close_room):
    """Closing at the first copy of the repeated row would omit the live reply between the copies."""
    from ouroboros import chat_chain, memory_inventory, memory_reading
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.chronicle import _memory_read
    from ouroboros.tools.registry import ToolContext

    tmp_path, journal, alpha, opened = resumed_close_room
    ds.append(tmp_path, "chat", dict(opened[0][1]))
    stored = list(chat_chain.iter_room_rows(tmp_path, alpha))
    assert [row for _, row, _ in stored] == [opened[0][1], opened[1][1], opened[0][1]]
    bound = f"copy:{stored[-1][2]}#{opened[0][0]['row_sha256']}"
    own, other = _view_cutoffs(tmp_path, alpha)
    assert own.room["newest"] == other["newest"] == bound

    ctx = ToolContext(repo_dir=tmp_path, drive_root=tmp_path, task_id="closer01", current_chat_id=int(alpha))
    with invocation_scope({"tool_call_id": "close-read"}):
        result = _memory_read(ctx, room_id=alpha, rows=True)
    memory_reading.note_view(ctx, None, [{"role": "tool", "tool_call_id": "close-read", "content": result}])
    said = _close_project(ctx, "alpha", "Finished: the repeated opening is settled.")
    assert said.startswith("OK: project alpha is closed.") and "is its room's page" in said, said
    [page] = journal.room_records(alpha, kinds=("page",))
    assert page["covers"]["mode"] == "open_to" and page["covers"]["request"]["to"] == bound
    assert set(page["covers"]["rows"]) == {entry[0]["row_sha256"] for entry in opened}
    assert page["metadata"]["coverage_facts"]["left_open"] == {}
    assert memory_inventory.open_room_rows(tmp_path, alpha) == []


def test_conversation_page_cutoff_uses_coordinates_across_resumed_import_rooms(room, monkeypatch):
    from ouroboros import chat_chain, memory_inventory
    from ouroboros.presence_bindings import conversation_key
    from ouroboros.presence_runner import presence_chat_id
    from ouroboros.tools.chronicle import _chronicle_write, _expand
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    def issue(thread, second, words, repo="repo.1"):
        chat = presence_chat_id(conversation_key("github", "me", repo, thread))
        return shared.msg(f"2026-11-29T00:00:{second:02d}Z", words, chat_id=chat, source="presence:github",
                          transport={"provider": "github", "account_id": "me", "conversation_id": repo,
                                     "thread_id": thread, "actor": {"platform_actor_id": "u7"}})

    outside = issue("issue.3", 1, "A different repository.", "repo.2")
    imported = issue("issue.1", 4, "An imported comment.")
    edge = issue("issue.2", 2, "The conversation cutoff.")
    later = issue("issue.1", 3, "A physically later comment.")
    chronicle = _resume_import_for_closure(room, monkeypatch, outside, imported, edge)
    ds.append(room, "chat", later)
    first_room, edge_room = str(imported["chat_id"]), str(edge["chat_id"])
    sha = chat_chain.source_row_id

    def addr(row):
        return chat_chain.format_address(chat_chain.row_address(row))

    # Through the imported row, the live row has a smaller ordinal but a later coordinate.
    prefix, _, _ = _expand(room, first_room, {}, to_addr=addr(imported), conversation=True)
    assert prefix["rooms"] == {first_room: [sha(imported)]}, "R5_CONVERSATION_EDGE"

    ctx = ToolContext(repo_dir=room, drive_root=room, task_id="reader01", current_chat_id=int(edge_room))
    written = json.loads(_chronicle_write(read_everything(ctx), kind="page", room_id=edge_room,
                                         text="Two threads read to the cutoff.",
                                         covers={"to": addr(edge), "conversation": True}))
    assert written["ok"], written
    covers = chronicle.get(written["node_id"])["covers"]
    assert covers["rooms"] == {first_room: [sha(imported)], edge_room: [sha(edge)]}
    assert covers["rows"] == [sha(edge), sha(imported)]  # stream order still governs the coverage record
    for still in (later, outside):
        assert [entry[0]["row_sha256"] for entry in memory_inventory.open_room_rows(room, still["chat_id"])] == [sha(still)]


@pytest.fixture
def resumed_task_rows(room, monkeypatch):
    from tests import _memory_inventory_shared as shared

    chat = registry.get_project(room, "alpha")["chat_id"]
    task = "selected01"
    imported = shared.msg("2026-11-29T00:03:00Z", "Unread imported result.", chat_id=chat, direction="out", task_id=task)
    live = shared.msg("2026-11-29T00:02:00Z", "Unread live result.", chat_id=chat, direction="out", task_id=task)
    chronicle = _resume_import_for_closure(
        room, monkeypatch, shared.msg("2026-11-29T00:01:00Z", "Outside the task."), imported, live)
    return room, chronicle, chat, task, imported, live


def test_task_page_left_open_reader_opens_both_rows_after_resumed_import(resumed_task_rows):
    from ouroboros import chat_chain, memory_reading
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.chronicle import _chronicle_write, _memory_read
    from ouroboros.tools.registry import ToolContext

    room, chronicle, chat, task, imported, live = resumed_task_rows
    alpha = str(chat)
    ctx = ToolContext(repo_dir=room, drive_root=room, task_id="reader01", current_chat_id=chat)
    args = dict(kind="page", room_id=alpha, text="Both results of the selected task.", covers={"task_ids": [task]})
    refused = json.loads(_chronicle_write(ctx, **args))
    assert not refused["ok"] and refused["reason"] == "not_read", refused
    left = refused["left_open"]["not shown to this writer whole or read"]
    assert left["count"] == 2 and left["readers"] == [
        f"memory_read(room_id='{alpha}', rows=true, from='{left['from']}', to='{left['to']}')"]
    with invocation_scope({"tool_call_id": "left-open-read"}):
        result = _memory_read(ctx, room_id=alpha, rows=True, **{"from": left["from"], "to": left["to"]})
    assert imported["text"] in result and live["text"] in result, "R5_TASK_LEFT_READER"
    assert result.index(imported["text"]) < result.index(live["text"])

    memory_reading.note_view(ctx, None, [{"role": "tool", "tool_call_id": "left-open-read", "content": result}])
    written = json.loads(_chronicle_write(ctx, **args))
    assert written["ok"] and written["coverage_facts"]["left_open"] == {}, written
    assert chronicle.get(written["node_id"])["covers"]["rows"] == [chat_chain.source_row_id(row) for row in (live, imported)]


@pytest.mark.parametrize("reason", ["unread", "held", "running"])
def test_task_telling_left_reader_opens_both_rows_after_resumed_import(resumed_task_rows, reason):
    from ouroboros import chat_chain, memory_reading
    from ouroboros.tool_call_log import invocation_scope
    from ouroboros.tools.chronicle import _chronicle_write, _memory_read
    from ouroboros.tools.registry import ToolContext
    from tests._store_shared import seed_result

    room, chronicle, chat, task, imported, live = resumed_task_rows
    alpha = str(chat)
    args = dict(kind="telling", room_id=alpha, text="Both results of the selected task.", over=[{"task_ids": [task]}])
    metadata = {}
    if reason == "running":
        seed_result(room, task, {"status": "running"})
        metadata = {"delegation_role": "subagent", "parent_task_id": task, "root_task_id": task}
    ctx = ToolContext(repo_dir=room, drive_root=room, task_id="reader01", current_chat_id=chat, task_metadata=metadata)
    if reason == "held":
        holder_ctx = ToolContext(repo_dir=room, drive_root=room, task_id="holder01", current_chat_id=chat)
        [first, last] = chat_chain.iter_room_rows(room, alpha)
        _read_for_close(holder_ctx, alpha, first, last)
        holder = json.loads(_chronicle_write(holder_ctx, **args))
        assert holder["ok"] and holder["rows"] == 2, holder

    refused = json.loads(_chronicle_write(ctx, **args))
    assert not refused["ok"] and refused["reason"] == {
        "unread": "not_read", "held": "already_held", "running": "invalid"}[reason], refused
    [left] = refused["left"][reason]
    assert left["count"] == 2 and left["reader"] == (
        f"memory_read(room_id='{alpha}', rows=true, from='{left['from']}', to='{left['to']}')")
    if reason == "held":
        assert left["holder"] == holder["node_id"]
    with invocation_scope({"tool_call_id": "telling-left-read"}):
        result = _memory_read(ctx, room_id=alpha, rows=True, **{"from": left["from"], "to": left["to"]})
    assert imported["text"] in result and live["text"] in result, f"R5_TELLING_LEFT_READER: {reason}"
    assert result.index(imported["text"]) < result.index(live["text"])
    if reason == "unread":
        memory_reading.note_view(ctx, None, [{"role": "tool", "tool_call_id": "telling-left-read", "content": result}])
        written = json.loads(_chronicle_write(ctx, **args))
        assert written["ok"] and "left" not in written, written
        over = chronicle.get(written["node_id"])["over"]
        assert over["rooms"] == {alpha: [chat_chain.source_row_id(row) for row in (live, imported)]}
        assert set(over["scope"]["rooms"][alpha].values()) == {left["from"], left["to"]}


def test_a_closing_page_names_its_newest_row_without_reading_the_rows_that_share_its_time(room, monkeypatch):
    """Four different messages reached the Project in the same second, the last its newest. The closing page names that
    cutoff from the open rows in hand: each of the four is another row of that time, so naming it reads no position
    and no body of the other three (it read their positions and three bodies when only the newest was asked)."""
    from ouroboros import chat_chain, dialogue_positions
    from ouroboros.chronicle_store import ChronicleStore
    from ouroboros.tools.registry import ToolContext
    from tests import _memory_inventory_shared as shared

    chat = registry.get_project(room, "alpha")["chat_id"]
    rows = [shared.msg("2026-11-29T00:05:00Z", f"Said at once, {n}.", chat_id=chat, source="web") for n in range(4)]
    for row in rows:
        ds.append(room, "chat", row)
    assert ChronicleStore(room).ensure_activated()["kind"] == "activation"
    monkeypatch.setattr(terminal_delivery, "enqueue_terminal_delivery_outcome",
                        lambda *_args, **_kw: terminal_delivery.ENQUEUE_QUEUED)
    reads, inside = {"positions": 0, "bodies": 0}, []
    real = (chat_chain.first_copies, dialogue_positions.ordinals_of, ds.rows_at)

    def first_copies(root, entries, memo=None):
        inside.append(True)
        try:
            return real[0](root, entries, memo)
        finally:
            inside.pop()

    def counted(name, read):
        def counting(root, stream, wanted):
            wanted = list(wanted)
            reads[name] += len(wanted) if inside else 0
            return read(root, stream, wanted)
        return counting

    monkeypatch.setattr(chat_chain, "first_copies", first_copies)
    monkeypatch.setattr(dialogue_positions, "ordinals_of", counted("positions", real[1]))
    monkeypatch.setattr(ds, "rows_at", counted("bodies", real[2]))
    ctx = read_everything(ToolContext(repo_dir=room, drive_root=room, task_id="closer01", current_chat_id=int(chat)))
    said = _close_project(ctx, "alpha", "All four were answered.")
    assert said.startswith("OK: project alpha is closed.") and said.endswith("sealing 4 open rows."), said
    assert reads == {"positions": 0, "bodies": 0}, reads
