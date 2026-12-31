"""One id moves; running resources change only at a leased execution boundary."""

import asyncio
import copy
import json
from types import SimpleNamespace

import pytest

from ouroboros.project_lease import spell_folders
from ouroboros.project_placement import (
    append_placement_notice, move_task_to_project, placement_basis,
    prepare_moved_workspace, readmit_placement, refresh_pending_placement,
)
from ouroboros.projects_registry import (
    bind_task_to_project, create_project, get_project, project_binding_for_task, update_project,
)

ORIGIN = {"absent": "mid_task_no_origin"}
from tests.test_swarm_host_admission import host  # noqa: E402, F401


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    from supervisor import queue, workers

    root = tmp_path / "data"
    repo = tmp_path / "repo"
    root.mkdir()
    repo.mkdir()
    for module in (queue, workers):
        monkeypatch.setattr(module, "DRIVE_ROOT", root)
        monkeypatch.setattr(module, "RUNNING", {})
        monkeypatch.setattr(module, "PENDING", [])
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: True)
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    return root, repo, workers


def place(root, task_id, pid, workers, **kw):
    return move_task_to_project(root, task_id, pid, origin=ORIGIN,
                               basis=placement_basis(root, task_id, pid),
                               running=workers.RUNNING, pending=workers.PENDING, **kw)


@pytest.mark.parametrize("entrance", ["mind", "owner"])
def test_same_work_moves_without_pulling_siblings(runtime, entrance):
    from ouroboros.gateway.projects import api_project_from_task
    from ouroboros.tools.control import _move_to_project
    from ouroboros.utils import append_jsonl
    from supervisor.events_project_routing import _handle_ensure_project_scope

    root, repo, workers = runtime
    original = {"id": "one", "project_id": "", "workspace_root": str(repo)}
    workers.RUNNING.update(one={"task": original}, sibling={"task": {"id": "sibling"}})
    ctx = SimpleNamespace(task_id="one", task_metadata={}, task_contract={}, project_id="",
                          drive_root=root, budget_drive_root=root, pending_events=[])
    if entrance == "mind":
        host = SimpleNamespace(DRIVE_ROOT=root, RUNNING=workers.RUNNING, PENDING=workers.PENDING,
                               append_jsonl=append_jsonl)
        ctx.event_queue = SimpleNamespace(put_nowait=lambda event: _handle_ensure_project_scope(event, host))
        receipt = _move_to_project(ctx, project_name="Room")
        address = f"room:{get_project(root, 'room')['chat_id']}"  # what an ordinary edit of a note's claims names
        assert receipt.startswith(f"OK: this work (one) lives in project 'Room' (room, {address}). "), receipt
    else:
        async def body():
            return {"task_id": "one", "project_id": "room", "name": "Room"}
        request = SimpleNamespace(json=body, app=SimpleNamespace(state=SimpleNamespace(drive_root=root)))
        response = asyncio.run(api_project_from_task(request))
        assert response.status_code == 200, response.body
        assert json.loads(response.body)["binding"]["task_id"] == "one"
    assert project_binding_for_task(root, "one")["project_id"] == "room"
    assert project_binding_for_task(root, "sibling") is None
    assert original == {"id": "one", "project_id": "", "workspace_root": str(repo)}
    assert ctx.project_id == ""
    messages = []
    assert append_placement_notice(ctx, messages)
    assert not append_placement_notice(ctx, messages)
    assert len(messages) == 1 and "Knowledge is not automatically reloaded" in messages[0]["content"]


@pytest.mark.parametrize("later", [None, {"name": "Room", "chat_id": 4242}], ids=["gone", "changed"])
@pytest.mark.parametrize("answer", ["at once", "a later round"])
def test_a_move_names_the_room_its_own_placement_recorded(runtime, monkeypatch, answer, later):
    from ouroboros import projects_registry
    from ouroboros.tools.control import _move_to_project
    from ouroboros.utils import append_jsonl
    from supervisor.events_project_routing import _handle_ensure_project_scope
    from tests._sent_acts import told

    root, repo, workers = runtime
    workers.RUNNING["one"] = {"task": {"id": "one", "project_id": "", "workspace_root": str(repo)}}
    loop = SimpleNamespace(DRIVE_ROOT=root, RUNNING=workers.RUNNING, PENDING=workers.PENDING, append_jsonl=append_jsonl)

    def placed(event):  # the registry row goes, or changes, between the recorded placement and the reading of it
        _handle_ensure_project_scope(event, loop)
        monkeypatch.setattr(projects_registry, "get_project", lambda *_args, **_kwargs: later)

    ctx = SimpleNamespace(task_id="one", task_metadata={}, task_contract={}, project_id="", drive_root=root,
                          budget_drive_root=root, pending_events=[], unconfirmed_routing_acts=[],
                          event_queue=SimpleNamespace(put_nowait=placed) if answer == "at once" else None)
    said = _move_to_project(ctx, project_name="Room")
    if answer != "at once":
        assert "requested; until it lands" in said and "room:" not in said, said
        placed(ctx.pending_events.pop())
        [said] = told(root, ctx)
    room = f"room:{project_binding_for_task(root, 'one')['project_chat_id']}"
    assert (f"(room, {room}). " if answer == "at once" else f"(room): delivered in project {room}, recorded ") in said, said


def test_bound_elsewhere_is_rename_and_creates_nothing(runtime):
    root, _, workers = runtime
    create_project(root, "first", name="First")
    bind_task_to_project(root, "one", "first", origin=ORIGIN)
    outcome = place(root, "one", "second", workers, name="Renamed")
    assert outcome["status"] == "delivered" and outcome["reason"] == "renamed"
    assert get_project(root, "first")["name"] == "Renamed"
    assert get_project(root, "second") is None
    assert project_binding_for_task(root, "one")["project_id"] == "first"


def test_generation_change_between_prepare_and_move_refuses(runtime, tmp_path):
    root, _, workers = runtime
    create_project(root, "room")
    basis = placement_basis(root, "one", "room")
    folder = tmp_path / "new-folder"
    folder.mkdir()
    update_project(root, "room", working_dir=str(folder))
    from ouroboros.project_admission import ProjectAdmissionError

    with pytest.raises(ProjectAdmissionError, match="changed"):
        move_task_to_project(root, "one", "room", origin=ORIGIN, basis=basis,
                             running=workers.RUNNING, pending=workers.PENDING)
    assert project_binding_for_task(root, "one") is None


@pytest.mark.parametrize("preselect", [False, True])
def test_running_move_waits_for_boundary_and_destination_lease(runtime, tmp_path, preselect):
    root, repo, workers = runtime
    folder = tmp_path / "room-folder"
    folder.mkdir()
    create_project(root, "room")
    update_project(root, "room", working_dir=str(folder))
    work = {"id": "one", "project_id": "old", "workspace_root": str(repo), "metadata": {}}
    workers.RUNNING["one"] = {"task": work}
    before = copy.deepcopy(work)
    place(root, "one", "room", workers)
    assert work == before
    del workers.RUNNING["one"]
    workers.PENDING.append(work)
    current_folder = tmp_path / "current-room-folder"
    current_folder.mkdir()
    update_project(root, "room", working_dir=str(current_folder))
    if preselect:
        assert refresh_pending_placement(root, work)
        assert work["project_id"] == "room" and work["workspace_root"] == str(repo)
    workers.RUNNING["other"] = {"task": {"id": "other", "project_id": "room", "workspace_root": str(current_folder),
                                         "workspace_mode": "external"}}  # the room's work in the folder it selects
    assert not readmit_placement(root, work, running=workers.RUNNING, pending=workers.PENDING)
    assert work["workspace_root"] == str(repo)
    workers.RUNNING["other"] = {"task": {"id": "other", "project_id": "room"}}  # the room's work, with no folder
    assert not readmit_placement(root, work, running=workers.RUNNING, pending=workers.PENDING), \
        "#5153: a folder no off-Q reading of this row holds is never bound"
    spell_folders([work])  # alias evidence alone does not validate a workspace
    assert not readmit_placement(root, work, running=workers.RUNNING, pending=workers.PENDING)
    work["_placement_workspace_check"] = prepare_moved_workspace(root, work, repo_dir=repo)
    assert readmit_placement(root, work, running=workers.RUNNING, pending=workers.PENDING), \
        "#4538: a work of the room that shares no folder keeps nothing out"
    assert work["workspace_root"] == str(current_folder) and work["workspace_mode"] == "external"
    assert work["_project_admission"]["project"]["routing_generation"] == get_project(root, "room")["routing_generation"]


def test_a_move_into_a_folder_another_room_holds_waits_before_selection_and_changes_nothing(tmp_path, monkeypatch):
    """Owner 15.11.2026, one queue per folder: the folder a pending move's readmission would select is its lane before
    the chooser picks it (its first pass reads the work's own resource off Q, then decides: ``dispatch_choice``) and
    before readmission writes it, and a launch claimed on the admission lane, not yet RUNNING, holds that folder too
    (``worker_assignment._started_projection``)."""
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"  # folders live beside the data drive, never inside it
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    shared, old, repo = ((tmp_path / name).resolve() for name in ("shared", "old", "repo"))
    for folder in (shared, old, repo):
        folder.mkdir()
    create_project(data, "room")
    update_project(data, "room", working_dir=str(shared))
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "old-room", "root_task_id": "one",
            "workspace_root": str(old), "workspace_mode": "external", "metadata": {}}
    workers.PENDING.append(work)
    place(data, "one", "room", workers)
    holder = {"id": "other", "type": "task", "project_id": "elsewhere", "root_task_id": "other",
              "workspace_root": str(shared), "workspace_mode": "external"}
    workers.RUNNING["other"] = {"task": holder, "worker_id": 0}
    assert dispatch_choice.choose(queue, 5.0, ()) == [], "the chooser leaves it queued"
    assert work["_placement_folder"] == str(shared) and work["workspace_root"] == str(old)
    assert dispatch_choice.choose(queue, 5.0, ()) == [], "and its next pass leaves it queued"
    with queue._queue_lock:  # the queue says who keeps the folder now; the chooser wrote nothing on the row
        assert dispatch_choice.lane_waits() == {"one": {"lane": "folder", "task_id": "other", "project_id": "elsewhere",
                                                        "folder": str(shared)}}
    assert "_lane_wait" not in work and "lane_wait" not in work
    del workers.RUNNING["other"]
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {}
    assert dispatch_choice.choose(queue, 5.0, ()) == [work], "nothing else held it"
    claimed = [{"task": holder}]  # that work's launch is claimed on the admission lane and not RUNNING yet
    assert not readmit_placement(data, work, running=claimed, pending=workers.PENDING)
    assert work["workspace_root"] == str(old) and "placement_applied_at" not in work, "a refusal changes nothing"
    assert readmit_placement(data, work, running=[], pending=workers.PENDING)
    assert work["workspace_root"] == str(shared) and "_placement_folder" not in work


@pytest.mark.parametrize("mode", ["external", "External"])
def test_a_moved_work_that_keeps_its_own_folder_waits_for_it_whatever_its_mode_string(tmp_path, monkeypatch, mode):
    """A pending move of work that keeps its own folder (an explicit resource) waits for that folder's lane, read as the
    lane reads a top-level row: any mode beside a root (``/api/tasks`` takes a free mode string), at the chooser and at
    readmission, which keeps the folder and its mode; with the folder free it starts."""
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    kept, room_folder, repo = ((tmp_path / name).resolve() for name in ("kept", "room-folder", "repo"))
    for folder in (kept, room_folder, repo):
        folder.mkdir()
    create_project(data, "room")
    update_project(data, "room", working_dir=str(room_folder))
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
            "workspace_root": str(kept), "workspace_mode": mode,
            "metadata": {"resource_intent": {"kind": "explicit_resource", "root": str(kept)}}}
    workers.PENDING.append(work)
    place(data, "one", "room", workers)
    workers.RUNNING["other"] = {"task": {"id": "other", "type": "task", "project_id": "elsewhere",
                                         "root_task_id": "other", "workspace_root": str(kept),
                                         "workspace_mode": "external"}, "worker_id": 0}
    assert dispatch_choice.choose(queue, 5.0, ()) == [] and work["_placement_folder"] == str(kept)
    assert not readmit_placement(data, work, running=workers.RUNNING, pending=workers.PENDING)
    assert "placement_applied_at" not in work, "a refusal changes nothing"
    del workers.RUNNING["other"]
    assert dispatch_choice.choose(queue, 5.0, ()) == [work], "nothing else holds its folder"
    assert readmit_placement(data, work, running=[], pending=workers.PENDING)
    assert (work["workspace_root"], work["workspace_mode"], work["project_id"]) == (str(kept), mode, "room")


@pytest.mark.parametrize("own_body", [True, False])
def test_a_moved_body_work_keeps_its_own_resource_and_never_waits_for_the_rooms_busy_folder(tmp_path, monkeypatch,
                                                                                          own_body):
    """The folder a pending move waits for is the one its readmission selects (``project_placement.placement_folder``):
    work that keeps Ouroboros's own body (``keeps_own_resource``) gets no folder from the room, so another room's work
    in that room's folder never holds it, at the chooser or at readmission; work without a resource of its own waits."""
    from ouroboros import subagent_worktrees as sw
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    shared, repo, body = ((tmp_path / name).resolve() for name in ("shared", "repo", "body-copy"))
    for folder in (shared, repo, body):
        folder.mkdir()
    create_project(data, "room")
    update_project(data, "room", working_dir=str(shared))
    if own_body:
        sw._put_record({"path": str(body), "task_id": "one", "kind": "body_candidate"}, data_dir=data)
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "old-room", "root_task_id": "one",
            "workspace_root": "", "workspace_mode": "", "metadata": {}}
    workers.PENDING.append(work)
    place(data, "one", "room", workers)
    holder = {"id": "other", "type": "task", "project_id": "elsewhere", "root_task_id": "other",
              "workspace_root": str(shared), "workspace_mode": "external"}
    workers.RUNNING["other"] = {"task": holder, "worker_id": 0}
    started = list(workers.RUNNING.values())
    assert [row["id"] for row in dispatch_choice.choose(queue, 5.0, ())] == (["one"] if own_body else [])
    assert work["_placement_folder"] == ("" if own_body else str(shared))
    assert readmit_placement(data, work, running=started, pending=workers.PENDING) is own_body
    if own_body:  # readmitted beside the busy folder: it stays on the body, recorded where every resolver reads it
        assert (work["workspace_root"], work["metadata"]["resource_intent"]) == ("", {"kind": "system_repo"})
        assert work["project_id"] == "room" and "_placement_folder" not in work
    else:  # refused: nothing of it changed
        assert work["workspace_root"] == "" and "placement_applied_at" not in work


def test_the_chooser_reads_a_moved_works_copy_records_once_and_its_launch_reads_them_as_before(tmp_path, monkeypatch):
    """The folder a moved body work waits for needs ``keeps_own_resource``, a read of every copy record: the chooser
    reads it once per move, off Q (``dispatch_choice._screen``), and carries it, never reading it under Q; the
    launch's readmission reads it under Q once, as before the folder lane. A candidate retired meanwhile moves the
    lane at once: the launch refuses beside the busy folder, and the next walks wait for it without reading."""
    from ouroboros import subagent_worktrees as sw, workspace_admission
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    shared, repo, body = ((tmp_path / name).resolve() for name in ("shared", "repo", "body-copy"))
    for folder in (shared, repo, body):
        folder.mkdir()
    create_project(data, "room")
    update_project(data, "room", working_dir=str(shared))
    sw._put_record({"path": str(body), "task_id": "one", "kind": "body_candidate"}, data_dir=data)
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
            "text": "work", "workspace_root": "", "workspace_mode": "",
            "metadata": {"resource_intent": {"kind": "system_repo"}}}
    workers.PENDING.append(work)
    place(data, "one", "room", workers)
    workers.RUNNING["other"] = {"task": {"id": "other", "type": "task", "project_id": "elsewhere",
                                         "root_task_id": "other", "workspace_root": str(shared),
                                         "workspace_mode": "external"}, "worker_id": 0}
    reads, real = [], sw._records
    monkeypatch.setattr(sw, "_records", lambda *a, **kw: reads.append(queue._queue_lock._is_owned()) or real(*a, **kw))
    checks, validate = [], workspace_admission.validate_workspace_root
    monkeypatch.setattr(workspace_admission, "validate_workspace_root", lambda *a, **kw: checks.append(
        queue._queue_lock._is_owned()) or validate(*a, **kw))
    walks = [[row["id"] for row in dispatch_choice.choose(queue, 100.0, ())] for _ in range(4)]
    assert walks == [["one"]] * 4 and reads == [False], "body work never waits for the busy folder; one read off Q"
    sw._drop_record(str(body), data)  # its candidate is retired before the launch
    with queue._queue_lock:
        assert not readmit_placement(data, work, running=workers.RUNNING, pending=workers.PENDING)
    assert not checks, "losing the body's resource must not trigger a Git probe under Q"
    assert reads == [False, True] and (work["workspace_root"], work["_placement_folder"]) == ("", str(shared))
    assert [dispatch_choice.choose(queue, 100.0, ()) for _ in range(3)] == [[]] * 3 and len(reads) == 2
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {"one": {"lane": "folder", "task_id": "other", "project_id": "elsewhere",
                                                        "folder": str(shared)}}
    del workers.RUNNING["other"]
    assert dispatch_choice.choose(queue, 100.0, ()) == [work] and checks == [False]
    with queue._queue_lock:
        assert readmit_placement(data, work, running=workers.RUNNING, pending=workers.PENDING)
    assert work["workspace_root"] == str(shared) and checks == [False]


def test_bind_failure_never_changes_pending_or_running(runtime, monkeypatch):
    root, _, workers = runtime
    work = {"id": "one", "project_id": ""}
    workers.PENDING.append(work)
    monkeypatch.setattr("ouroboros.projects_registry.bind_task_to_project",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("write failed")))
    with pytest.raises(OSError, match="write failed"):
        place(root, "one", "room", workers)
    assert work == {"id": "one", "project_id": ""}


def test_deletion_after_prepare_blocks_move_and_boundary(runtime):
    from ouroboros.project_admission import ProjectAdmissionError
    from ouroboros.projects_registry import begin_project_deletion

    root, repo, workers = runtime
    create_project(root, "room")
    basis = placement_basis(root, "one", "room")
    place(root, "already-bound", "room", workers)
    begin_project_deletion(root, "room")
    with pytest.raises(ProjectAdmissionError):
        move_task_to_project(root, "one", "room", origin=ORIGIN, basis=basis,
                             running=workers.RUNNING, pending=workers.PENDING)
    assert project_binding_for_task(root, "one") is None
    pending = {"id": "already-bound", "project_id": "", "workspace_root": str(repo)}
    assert not refresh_pending_placement(root, pending)
    assert pending == {"id": "already-bound", "project_id": "", "workspace_root": str(repo)}


def test_live_memory_reads_follow_binding_without_reloading_or_rescoping(runtime):
    from ouroboros.tools.knowledge import _address
    from ouroboros.tools.project_journal import _resolve_project_id

    root, _, workers = runtime
    ctx = SimpleNamespace(task_id="one", project_id="", drive_root=root, budget_drive_root=root,
                          task_metadata={}, task_contract={}, is_direct_chat=True)
    assert _address(ctx, "notes").scope == "global"
    assert _resolve_project_id(ctx, "", write=True) == ("", "")
    place(root, "one", "room", workers)
    assert _address(ctx, "notes").scope == "project:room"
    assert _resolve_project_id(ctx, "", write=True) == ("room", "")
    assert "TOOL_FORBIDDEN" in _resolve_project_id(ctx, "other", write=True)[1]
    assert _address(ctx, "notes", "global").scope == "global"
    assert ctx.project_id == ""


def test_real_assignment_acquires_destination_before_changing_folder(host, tmp_path, monkeypatch):  # noqa: F811
    from tests.test_main_project_consistency import admit_main
    from tests.test_project_hold_recovery import worker
    from supervisor import workers

    task = admit_main(host, tid="one")
    folder = tmp_path / "destination"
    folder.mkdir()
    create_project(host.root, "room", working_dir=str(folder))
    before = task.get("workspace_root")
    move_task_to_project(host.root, "one", "room", origin=ORIGIN,
                         basis=placement_basis(host.root, "one", "room"),
                         running=workers.RUNNING, pending=host.pending)
    sent = worker(host, monkeypatch)
    workers.RUNNING["occupant"] = {"task": {"id": "occupant", "project_id": "room", "workspace_root": str(folder),
                                            "workspace_mode": "external"}}
    workers.assign_tasks()
    assert not sent and task.get("workspace_root") == before
    workers.RUNNING.clear()
    workers.assign_tasks()
    assert [row["id"] for row in sent] == ["one"]
    assert sent[0]["workspace_root"] == str(folder)
    assert sent[0]["task_contract"]["workspace"]["root"] == str(folder)
    assert workers.RUNNING["one"]["task"]["project_id"] == "room"


@pytest.mark.parametrize("started", ["before the pass", "after its read", "after its claim"])
def test_moved_work_never_starts_in_a_folder_a_delegated_run_writes(host, tmp_path, monkeypatch, started):  # noqa: F811
    """#6932: whenever an engine run starts writing the destination, the moved work keeps its folder and its move,
    unsent and unmarked, until that run's proven end; then it starts there."""
    from ouroboros import project_placement
    from supervisor import dispatch_choice, workers
    from tests.test_main_project_consistency import admit_main
    from tests.test_project_hold_recovery import worker
    from tests.test_sleep_tree_lease import IN_PLACE, _delegated

    task, folder, ends = admit_main(host, tid="one"), tmp_path / "destination", []
    folder.mkdir()
    create_project(host.root, "room", working_dir=str(folder))
    before = task.get("workspace_root")
    move_task_to_project(host.root, "one", "room", origin=ORIGIN, basis=placement_basis(host.root, "one", "room"),
                         running=workers.RUNNING, pending=host.pending)
    sent = worker(host, monkeypatch)

    def start():
        if not ends:
            ends.append(_delegated(host.root, "author", folder, IN_PLACE))

    def then_start(owner, name):
        real = getattr(owner, name)

        def step(*args, **kwargs):
            done = real(*args, **kwargs)
            start()
            return done

        monkeypatch.setattr(owner, name, step)

    if started == "before the pass":
        start()
    elif started == "after its read":
        then_start(dispatch_choice, "_screen")
    else:
        then_start(project_placement, "readmit_placement")
    workers.assign_tasks()
    assert ends and not sent and task.get("workspace_root") == before
    assert not task.get("placement_applied_at") and "_launch_claim" not in task
    assert ends[0]()
    workers.assign_tasks()
    assert [(row["id"], row["workspace_root"]) for row in sent] == [("one", str(folder))]


def test_real_admission_never_adopts_shared_origin(host):  # noqa: F811
    from ouroboros.project_dialogue import build_owner_message_ref
    from supervisor.events_project_routing import _handle_promote_chat_to_task

    text = "One owner message"
    ref = build_owner_message_ref(chat_id=1, client_message_id="owner", ts="2026-10-16T12:00:00Z", text=text)
    create_project(host.root, "sibling-room")
    bind_task_to_project(host.root, "sibling", "sibling-room", origin={"ref": ref, "text": text})
    outcome = _handle_promote_chat_to_task({
        "type": "promote_chat_to_task", "task_id": "separate", "routing_token": "new-token",
        "objective": "Separate work", "title": "Separate", "source_ref": ref, "source_text": text,
        "chat_id": 1, "workspace": "none",
    }, host.ctx)
    assert outcome["status"] == "scheduled"
    assert len(host.pending) == 1 and host.pending[0]["id"] == "separate"
    assert not host.pending[0].get("project_id")
    assert project_binding_for_task(host.root, "separate") is None


def test_restore_of_old_execution_scope_readmits_committed_move(host, tmp_path, monkeypatch):  # noqa: F811
    from tests.test_main_project_consistency import admit_main
    from tests.test_project_hold_recovery import resume_after_app_stop, worker
    from ouroboros import subagent_worktrees as sw
    from supervisor import queue, workers

    original = admit_main(host, tid="one")
    assert queue.persist_queue_snapshot()
    saved = queue.QUEUE_SNAPSHOT_PATH.read_bytes()
    folder = tmp_path / "destination"
    folder.mkdir()
    create_project(host.root, "room", working_dir=str(folder))
    real_publish, attempted = queue.persist_queue_snapshot, []

    def failed_placement(**kwargs):
        if kwargs.get("reason") == "project_placement":
            assert not queue._queue_lock._is_owned()
            attempted.append(True)
            raise OSError("failed placement projection")
        return real_publish(**kwargs)

    monkeypatch.setattr(queue, "persist_queue_snapshot", failed_placement)
    move_task_to_project(host.root, "one", "room", origin=ORIGIN,
                         basis=placement_basis(host.root, "one", "room"),
                         running=workers.RUNNING, pending=host.pending)
    assert attempted == [True] and queue.QUEUE_SNAPSHOT_PATH.read_bytes() == saved
    assert project_binding_for_task(host.root, "one")["project_id"] == "room"
    host.pending.clear()
    reads, real = [], sw._records  # the copy records: whether a read held Q
    monkeypatch.setattr(sw, "_records", lambda *a, **kw: reads.append(queue._queue_lock._is_owned()) or real(*a, **kw))
    assert queue.restore_pending_from_snapshot() == 1
    sent = worker(host, monkeypatch)
    workers.assign_tasks()
    assert not sent  # A move never grants automatic resume after app stop.
    resume_after_app_stop(host, "one")
    workers.assign_tasks()
    assert [r["id"] for r in sent] == [original["id"]]
    assert sent[0]["workspace_root"] == str(folder) and sent[0]["project_id"] == "room"
    # Restore and the passes read no copy record under Q: the chooser once off Q, the launch's readmission as before.
    assert reads == [False, True]


@pytest.mark.parametrize("reopen_failure", [False, True])
def test_preparing_turn_moves_before_carrier_ownership(runtime, tmp_path, monkeypatch, reopen_failure):
    from ouroboros import projects_registry as registry
    from supervisor import conversation_lane, queue

    root, _repo, workers = runtime
    folder = tmp_path / "destination"
    folder.mkdir()
    room = create_project(root, "room", working_dir=str(folder))
    if reopen_failure:
        update_project(root, room["id"], closed={"at": "2026-01-01T00:00:00Z", "by": "owner", "note": "older"})
        real_save = registry._save

        def fail_reopen(drive, data, *, cell=None):
            if cell is None and any(row["id"] == room["id"] and "closed" not in row for row in data["projects"]):
                raise OSError("reopen write failed after bind")
            return real_save(drive, data, cell=cell)

        monkeypatch.setattr(registry, "_save", fail_reopen)
    task = {"id": "one", "type": "task", "chat_id": 1, "text": "owner input", "_project_scope_none": True}
    with queue._queue_lock:
        seed = conversation_lane.admit_turn(task, chat_id=1, standalone_host=True)
    assert seed["worker_id"] is None
    moved = place(root, "one", room["id"], workers)
    out = []
    with queue._queue_lock:
        assert conversation_lane.hand_to_carrier(seed, SimpleNamespace(wid=9, in_q=SimpleNamespace(put=out.append)))
    [dispatched] = out
    assert dispatched["text"] == task["text"] and dispatched["id"] == "one"
    assert (dispatched["project_id"], dispatched["chat_id"]) == (room["id"], room["chat_id"])
    assert dispatched["workspace_root"] == str(folder) and dispatched["workspace_mode"] == "external"
    assert dispatched["placement_applied_at"] == moved["binding"]["bound_at"] and "_project_scope_none" not in dispatched
    assert ("closed" in get_project(root, room["id"])) == reopen_failure


@pytest.mark.parametrize("interleaving", ["created_during_bind", "replaced_during_folder_read", "folder_during_touch"])
@pytest.mark.parametrize("executor", ["carrier", "inline"])
def test_placement_rechecks_the_preparing_row_at_real_handoff(runtime, tmp_path, monkeypatch, interleaving, executor):
    from ouroboros import project_placement as placement, projects_registry as registry
    from supervisor import conversation_lane as lane, inline_carrier, queue

    root, _repo, workers = runtime
    folder, explicit = tmp_path / "destination", tmp_path / "explicit"
    folder.mkdir()
    explicit.mkdir()
    current = folder
    room = create_project(root, "room", working_dir=str(folder))
    packets, latest = [], []

    def admit(text, owned_resource=False):
        task = {"id": "one", "type": "task", "chat_id": 1, "text": text, "_project_scope_none": True,
                "workspace_root": str(explicit), "workspace_mode": "external", "task_contract": {"objective": text},
                "metadata": {"resource_intent": {"kind": "explicit_resource"} if owned_resource else {"kind": "room_default"}}}
        with queue._queue_lock:
            meta = lane.admit_turn(task, chat_id=1, standalone_host=True)
        return meta

    def replace_seed():
        latest.append(admit("current seed", owned_resource=interleaving == "replaced_during_folder_read"))
        with queue._queue_lock:
            assert not lane.hand_to_carrier(latest[0], SimpleNamespace(wid=9, in_q=SimpleNamespace(put=packets.append)))

    if interleaving == "created_during_bind":
        bind = registry.bind_task_to_project

        def during_bind(*args, **kwargs):
            replace_seed()
            return bind(*args, **kwargs)

        monkeypatch.setattr(registry, "bind_task_to_project", during_bind)
    elif interleaving == "folder_during_touch":
        current = tmp_path / "current-destination"
        current.mkdir()
        touch = registry.touch_project

        def after_binding(*args, **kwargs):
            # The binding has committed, but _place has not returned its earlier Project row.
            assert project_binding_for_task(root, "one")["project_id"] == room["id"]
            replace_seed()
            update_project(root, room["id"], working_dir=str(current))
            return touch(*args, **kwargs)

        monkeypatch.setattr(registry, "touch_project", after_binding)
    else:
        admit("obsolete seed")
        prepare = placement._prepare_moved_turn

        def during_folder_read(*args, **kwargs):
            if not latest:
                replace_seed()
            return prepare(*args, **kwargs)

        monkeypatch.setattr(placement, "_prepare_moved_turn", during_folder_read)
    moved = place(root, "one", room["id"], workers)
    [meta] = latest
    assert not packets
    if executor == "carrier":
        with queue._queue_lock:
            assert lane.hand_to_carrier(meta, SimpleNamespace(wid=9, in_q=SimpleNamespace(put=packets.append)))
    else:
        monkeypatch.setattr(workers, "get_event_q", lambda *a, **kw: None)
        monkeypatch.setattr(inline_carrier, "_disclose", lambda *a: None)
        monkeypatch.setattr("supervisor.worker_process.run_worker_task", lambda _agent, task, **kw: packets.append(task))
        with queue._queue_lock:
            slot = inline_carrier.start_inline_turn(meta, executor=inline_carrier.EXECUTOR_INLINE_DEGRADED,
                                                    reason="no_carrier", agent=SimpleNamespace())
        slot.proc.join(5)
        assert not slot.proc.is_alive()
    [sent] = packets
    workspace = {"root": str(explicit if interleaving == "replaced_during_folder_read" else current), "mode": "external"}
    assert sent["text"] == "current seed" and (sent["project_id"], sent["chat_id"]) == (room["id"], room["chat_id"])
    assert sent["task_contract"]["workspace"] == workspace
    assert (sent["workspace_root"], sent["workspace_mode"]) == (workspace["root"], workspace["mode"])
    assert sent["placement_applied_at"] == sent["metadata"]["placement_applied_at"] == moved["binding"]["bound_at"]
    assert sent["_project_admission"]["project"]["working_dir"] == str(current)


def test_preparing_placement_retries_after_destination_temporarily_disappears(runtime, tmp_path, monkeypatch):
    from ouroboros import project_placement as placement, projects_registry as registry
    from ouroboros.gateway.state import _chat_activities_snapshot_safe
    from ouroboros.gateway.work_status import classify_member
    from supervisor import conversation_lane as lane, queue

    root, _repo, workers = runtime
    monkeypatch.setattr(queue, "RUNNING", workers.RUNNING)  # init_queue_refs: census and lane share this row
    folder, offline = tmp_path / "destination", tmp_path / "offline"
    folder.mkdir()
    room = create_project(root, "room", working_dir=str(folder))
    bind = registry.bind_task_to_project

    def bind_then_lose_folder(*args, **kwargs):
        result = bind(*args, **kwargs)
        folder.rename(offline)  # real validation after the durable move now meets a missing folder
        return result

    monkeypatch.setattr(registry, "bind_task_to_project", bind_then_lose_folder)
    clock, jobs, packets, writes, probes = [10.0], [], [], [], []
    monkeypatch.setattr(placement, "monotonic", lambda: clock[0], raising=False)
    monkeypatch.setattr(placement, "submit_project_write", lambda job, **_kw: jobs.append(job) or True)
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: writes.append(kw["reason"]) or True)
    monkeypatch.setattr(queue, "publish_queue_snapshot", queue.persist_queue_snapshot)
    carriers = [SimpleNamespace(wid=wid, busy_task_id=None, in_q=SimpleNamespace(put=packets.append)) for wid in (9, 10)]
    monkeypatch.setattr(lane, "ready_idle_carrier", lambda **_kw: next(c for c in carriers if c.busy_task_id is None))
    prepare = placement._prepare_moved_turn

    def probe(*args):
        probes.append(args[1]["id"])
        return prepare(*args)

    monkeypatch.setattr(placement, "_prepare_moved_turn", probe)
    with queue._queue_lock:
        meta = lane.admit_turn({"id": "one", "type": "task", "chat_id": 1, "text": "owner input",
                               "task_contract": {"objective": "owner input"}, "_project_scope_none": True},
                               chat_id=1)

    moved = place(root, "one", room["id"], workers)
    assert moved["status"] == "delivered" and not folder.exists()
    binding = project_binding_for_task(root, "one")
    assert binding["project_id"] == room["id"] and meta["task"]["chat_id"] == 1
    assert meta["_placement_retry"] == binding["bound_at"]

    def activity():
        bindings = {"one": {"project_id": binding["project_id"], "chat_id": binding["project_chat_id"]}}
        rows = _chat_activities_snapshot_safe(root, bindings, question_details=False)
        return next(row for row in rows if row["activity_id"] == "one")

    def tick():
        assert lane.publish_awaiting_rows() is True
        with queue._queue_lock:
            return lane.dispatch_awaiting_turns()

    row = activity()
    assert row["chat_id"] == room["chat_id"] and row["phase"] == "preparing"
    assert row["project_admission_hold"]["reason"] == "project_folder_unavailable"
    status = classify_member(row)
    assert (status["activity"], status["release"], status["reasons"][0]["code"]) == ("waiting", "self", "project_admission")
    assert "folder" in status["reasons"][0]["text"]

    lane.dispatch_admitted_turn(meta)
    assert "_unpublished" not in meta and not packets and tick() == 0  # first publication but no carrier put
    with queue._queue_lock:
        lane.admit_turn({"id": "next", "type": "task", "chat_id": 1, "text": "independent Main input"}, chat_id=1)
    assert tick() == 1
    [next_turn] = packets
    assert next_turn["id"] == "next" and next_turn["text"] == "independent Main input"
    assert meta["worker_id"] is None and not jobs and probes == ["one"]

    writes_before_retry = list(writes)
    clock[0] += placement._PREPARING_RETRY_SEC
    assert tick() == tick() == 0  # a queued probe is single-flight even when multiple ticks are already due
    assert len(jobs) == 1
    jobs.pop()()
    assert tick() == tick() == 0 and not jobs
    assert writes == writes_before_retry and probes == ["one", "one"]
    assert activity()["project_admission_hold"] == row["project_admission_hold"]

    offline.rename(folder)
    clock[0] += placement._PREPARING_RETRY_SEC
    assert tick() == 0 and len(jobs) == 1
    jobs.pop()()
    assert len(packets) == 1 and "_placement_retry" not in meta
    assert "project_admission_hold" not in activity()
    assert project_binding_for_task(root, "one") == binding  # the retry only updates the carrier, never binds again

    assert tick() == 1 and tick() == 0
    _, sent = packets  # no second put and no further probes after the original id was readmitted
    assert not jobs and probes == ["one", "one", "one"]
    workspace = {"root": str(folder.resolve()), "mode": "external"}
    assert (sent["id"], sent["text"], sent["project_id"], sent["chat_id"]) == ("one", "owner input", "room", room["chat_id"])
    assert sent["task_contract"]["workspace"] == workspace
    assert (sent["workspace_root"], sent["workspace_mode"]) == (workspace["root"], workspace["mode"])
    assert sent["placement_applied_at"] == sent["metadata"]["placement_applied_at"] == binding["bound_at"]


def test_repeated_conversion_of_placed_preparing_turn_never_rearms_folder_retry(runtime, tmp_path, monkeypatch):
    from ouroboros.gateway.projects import api_project_from_task
    from supervisor import conversation_lane as lane, queue
    from tests.conversation_carrier_support import dispatched_tasks, install_lane_spare
    from tests.test_project_lease_ui_conversion import _request

    root, _, workers = runtime
    folder, offline = tmp_path / "destination", tmp_path / "offline"
    folder.mkdir()
    room = create_project(root, "room", working_dir=str(folder))
    monkeypatch.setattr(workers, "WORKERS", {})
    spare = install_lane_spare(workers)
    with queue._queue_lock:
        meta = lane.admit_turn({"id": "repeat-placement", "type": "task", "text": "owner input", "chat_id": 1,
                               "task_contract": {"objective": "owner input"}}, chat_id=1, standalone_host=True)

    def convert():
        response = asyncio.run(api_project_from_task(_request(root, {"task_id": "repeat-placement", "id": room["id"]})))
        assert response.status_code == 200, response.body
        return json.loads(response.body)["binding"]

    first = convert()
    admitted = copy.deepcopy(meta["task"])
    assert admitted["placement_applied_at"] == first["bound_at"] and not spare.in_q
    folder.rename(offline)
    assert convert() == first  # the repeated owner request uses exactly the original stamp
    assert meta["task"] == admitted and "_placement_retry" not in meta
    offline.rename(folder)
    lane.dispatch_admitted_turn(meta)
    lane.dispatch_admitted_turn(meta)
    [sent] = dispatched_tasks(spare)
    assert sent["id"] == admitted["id"] and sent["_phase_generation"] == meta["phase_generation"]
    for key in ("project_id", "chat_id", "_project_admission", "placement_applied_at", "workspace_root", "task_contract"):
        assert sent[key] == admitted[key]


def test_a_lane_wait_names_only_work_holding_the_folder_now_never_a_row_a_walk_picked(tmp_path, monkeypatch):
    """Two rooms share one folder and a schedule control refuses both. A choice alone holds no folder, so no
    wait names it (``dispatch_choice.lane_waits`` counts what runs or is claimed). Work that does hold the folder is
    named for both rows; the chooser writes nothing on a row and persists nothing for a wait."""
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    shared = (tmp_path / "shared").resolve()
    shared.mkdir()
    first, second = ({"id": tid, "type": "task", "chat_id": 0, "_attempt": 1, "project_id": room, "root_task_id": tid,
                      "workspace_root": str(shared), "workspace_mode": "external", "metadata": {}}
                     for tid, room in (("first", "room-a"), ("second", "room-b")))
    workers.PENDING.extend([first, second])
    seen = []
    monkeypatch.setattr(dispatch_choice, "_own_refusal",
                        lambda queue, row, held: seen.append(row["id"]) or "schedule_control")
    marks = []
    monkeypatch.setattr(queue, "persist_queue_snapshot", lambda **kw: marks.append(kw.get("reason")) or True)

    def one_pass():
        assert dispatch_choice.choose(queue, 5.0, (), limit=2) == []

    for _ in range(3):
        one_pass()
    assert seen == ["first", "second"] * 3
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {}, "a walk's pick holds no lane"
    fields = {row["id"]: set(row) for row in (first, second)}  # as the chooser's own passes left them
    workers.RUNNING["other"] = {"task": {"id": "other", "type": "task", "project_id": "elsewhere",
                                         "root_task_id": "other", "workspace_root": str(shared),
                                         "workspace_mode": "external"}, "worker_id": 0}
    one_pass()
    one_pass()
    assert seen == ["first", "second"] * 3, "a real holder keeps both out before the store gate"
    wait = {"lane": "folder", "task_id": "other", "project_id": "elsewhere", "folder": str(shared)}
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {"first": wait, "second": wait}
    # The chooser writes nothing for a wait: no field on either row (the old ``_folder_wait`` note included) and no
    # publication for it (the old ``folder_wait`` reason included).
    assert {row["id"]: set(row) for row in (first, second)} == fields
    assert not {"folder_wait", "lane_wait"} & set(marks), marks


@pytest.mark.parametrize("insensitive", [True, False], ids=["case-insensitive", "case-sensitive"])
def test_the_chooser_reads_a_folders_spelling_off_q_and_keeps_one_folder_one_lane(tmp_path, monkeypatch, insensitive):
    """#5153 at the chooser: running work holds a folder a queued root records in another spelling. The chooser reads
    the row's spelling once, off Q (``dispatch_choice._screen``, ``project_lease.read_spellings``), and keeps it on
    the row under Q. Where the volume reads both spellings as one folder the row then waits, at the decisive gate
    first and by memory alone after, and its wait names the holder and the row's own string; where the volume keeps
    two folders the row is chosen. The volume is simulated (``workspace_admission.kept_path``), alike everywhere."""
    from ouroboros import project_lease, workspace_admission
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    held, variant = tmp_path / "Shared", str(tmp_path / "sHARED")  # unmade: only the simulated volume speaks
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: held
                        if insensitive and str(path).casefold() == str(held).casefold() else path)
    reads, real = [], project_lease.folder_spellings
    monkeypatch.setattr(project_lease, "folder_spellings",
                        lambda folders: reads.append(queue._queue_lock._is_owned()) or real(folders))
    workers.RUNNING["other"] = {"task": {"id": "other", "type": "task", "project_id": "elsewhere",
                                         "root_task_id": "other", "workspace_root": str(held),
                                         "workspace_mode": "external"}, "worker_id": 0}
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
            "text": "work", "workspace_root": variant, "workspace_mode": "external", "metadata": {}}
    workers.PENDING.append(work)
    walks = [[row["id"] for row in dispatch_choice.choose(queue, 100.0, ())] for _ in range(2)]
    if not insensitive:
        assert walks == [["one"]] * 2 and reads == [False, False] and "_folder_spellings" not in work
        return
    assert walks == [[], []] and reads == [False], "read once, off Q; the next walk waits by memory alone"
    assert work["workspace_root"] == variant and work["_folder_spellings"] == {variant: str(held)}
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {"one": {"lane": "folder", "task_id": "other",
                                                        "project_id": "elsewhere", "folder": variant}}


def test_live_lane_compares_file_ids_without_kept_spelling_and_rechecks_reused_ids(tmp_path, monkeypatch):
    from ouroboros import workspace_admission
    from supervisor import dispatch_choice, evolution_lifecycle
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    held, variant = map(str, (tmp_path.resolve() / "Shared", tmp_path.resolve() / "sHARED"))
    identities = {held: (2, 9), variant: (2, 9)}
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: path)

    reads = []

    def file_id(path):
        assert not queue._queue_lock._is_owned()
        reads.append(str(path))
        return identities.get(str(path))

    monkeypatch.setattr(workspace_admission, "directory_file_id", file_id)
    writer = {"id": "other", "type": "task", "project_id": "holder", "root_task_id": "other",
              "workspace_root": held, "workspace_mode": "external"}
    workers.RUNNING["other"] = {"task": writer, "worker_id": 0}
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
            "text": "work", "workspace_root": variant, "workspace_mode": "external", "metadata": {}}
    for fields in ({"_budget_pause": {"reason": "sleep"}}, {"_budget_pause_hold": {"reason": "panic_hold"}},
                   {"_owner_hold": {"reason": "owner"}}):
        workers.PENDING.append({**work, "id": "held", "root_task_id": "held", **fields})
        assert dispatch_choice.choose(queue, 100.0) == [] and reads == [], "a held queue never probes the volumes"
        workers.PENDING.pop()
    workers.PENDING.append(work)
    assert dispatch_choice.choose(queue, 100.0) == []
    with queue._queue_lock:
        assert dispatch_choice.lane_waits() == {"one": {"lane": "folder", "task_id": "other",
                                                       "project_id": "holder", "folder": variant}}
    identities[held] = (2, 10)  # the old number now belongs to a replacement at the candidate's path
    assert dispatch_choice.choose(queue, 100.0) == [work]


def test_a_moved_git_root_is_admitted_from_its_off_q_file_identity_read(tmp_path, monkeypatch, runtime):
    from ouroboros import workspace_admission
    from supervisor import dispatch_choice, evolution_lifecycle, queue

    data, repo, workers = runtime
    git_root, alias = tmp_path.resolve() / "GitRoot", tmp_path.resolve() / "VolumeAlias"
    git_root.mkdir()
    alias.mkdir()
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: path)
    original = workspace_admission.subprocess.run

    def git(args, **options):
        if args == ["git", "rev-parse", "--is-bare-repository", "--show-toplevel"]:
            assert not queue._queue_lock._is_owned()
            assert options["cwd"] == str(alias)
            return workspace_admission.subprocess.CompletedProcess(args, 0, f"false\n{git_root}\n".encode(), b"")
        return original(args, **options)

    monkeypatch.setattr(workspace_admission.subprocess, "run", git)
    identities = {str(git_root): (3, 11), str(alias): (3, 11)}
    monkeypatch.setattr(workspace_admission, "directory_file_id", lambda path: identities.get(str(path)))
    create_project(data, "room", working_dir=str(alias))
    row = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
           "text": "work", "workspace_root": "", "workspace_mode": "", "metadata": {}}
    workers.PENDING.append(row)
    place(data, "one", "room", workers)
    assert dispatch_choice.choose(queue, 100.0) == [row]
    with queue._queue_lock:
        assert readmit_placement(data, row, running=[], pending=[row])
    assert row["workspace_root"] == str(alias) and row["workspace_mode"] == "external"


@pytest.mark.parametrize("insensitive", [True, False], ids=["case-insensitive", "case-sensitive"])
def test_a_room_rebound_between_the_read_and_the_claim_binds_nothing_the_pass_did_not_read(tmp_path, monkeypatch,
                                                                                            insensitive):
    """#5153's counterexample on the production pass (``dispatch_choice.run_pass``): the chooser read a queued move's
    folders off Q while its room recorded ``Original``; before the claim the owner rebinds the room to ``sHARED``, and
    another tree runs in ``Shared``. The claim's readmission, under Q, meets a folder no off-Q reading of the row holds:
    it binds nothing and reads nothing for it, and the row keeps its folder, its move and its place for the next pass to
    read. There, on a case-insensitive volume ``sHARED`` is ``Shared``: the row waits for that tree, its wait naming the
    row's own string, and its claim would wait too. On a case-sensitive one it is a folder of its own and the row starts
    in it, as spelled. Both kept spellings and directory IDs follow the simulated volume."""
    import pathlib

    from ouroboros import project_lease, workspace_admission
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _idle_worker, _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    original, held, variant, repo = (tmp_path.resolve() / name for name in ("Original", "Shared", "sHARED", "repo"))
    for folder in (original, held, variant, repo):
        folder.mkdir(exist_ok=True)  # where this volume reads sHARED as Shared, it is that folder again
    resolve = pathlib.Path.resolve
    monkeypatch.setattr(pathlib.Path, "resolve", lambda path, *args, **kwargs:
                        path if str(path) == str(variant) else resolve(path, *args, **kwargs))
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    looks, reads, real = [], [], project_lease.folder_spellings
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: looks.append(
        (queue._queue_lock._is_owned(), str(path).casefold())) or (
            held if insensitive and str(path).casefold() == str(held).casefold() else path))
    ids = {str(original): (2, 1), str(held): (2, 2), str(variant): (2, 2 if insensitive else 3)}

    def file_id(path):
        assert not queue._queue_lock._is_owned()
        return ids.get(str(path))

    monkeypatch.setattr(workspace_admission, "directory_file_id", file_id)
    monkeypatch.setattr(project_lease, "folder_spellings",
                        lambda folders: reads.append(queue._queue_lock._is_owned()) or real(folders))
    create_project(data, "room")
    update_project(data, "room", working_dir=str(original))
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
            "text": "work", "workspace_root": "", "workspace_mode": "", "metadata": {}}
    workers.PENDING.append(work)
    place(data, "one", "room", workers)
    workers.RUNNING["other"] = {"task": {"id": "other", "type": "task", "project_id": "elsewhere",
                                         "root_task_id": "other", "workspace_root": str(held),
                                         "workspace_mode": "external"}, "worker_id": 1}
    sent, screen, rebound = [], dispatch_choice._screen, []
    _idle_worker(workers, sent)

    def screen_then_rebind(*args, **kwargs):  # the owner rebinds the room once the pass has read the row's folders
        screened = screen(*args, **kwargs)
        if not rebound:
            rebound.append(update_project(data, "room", working_dir=str(variant)))
        return screened

    monkeypatch.setattr(dispatch_choice, "_screen", screen_then_rebind)
    assert dispatch_choice.run_pass(queue, 100.0, ()) is not None and rebound
    assert sent == [] and any(row is work for row in workers.PENDING), "nothing started; the row keeps its place"
    assert (work["workspace_root"], work["workspace_mode"], work["_placement_folder"]) == ("", "", str(variant))
    assert "placement_applied_at" not in work and "placement_applied_at" not in work["metadata"]
    assert project_binding_for_task(data, "one")["project_id"] == "room", "its move stays, unconsumed"
    assert reads == [False] and (True, str(held).casefold()) not in looks, "nothing read for the new folder under Q"
    walk = [row["id"] for row in dispatch_choice.choose(queue, 100.0, ())]
    assert reads == ([False] if insensitive else [False, False]), \
        "same directory ID blocks earlier; a different directory still gets its off-Q spelling check"
    with queue._queue_lock:
        waits = dispatch_choice.lane_waits()
        started = readmit_placement(data, work, running=workers.RUNNING, pending=workers.PENDING)
    if insensitive:
        assert walk == [] and not started and work["workspace_root"] == ""
        assert waits == {"one": {"lane": "folder", "task_id": "other", "project_id": "elsewhere",
                                 "folder": str(variant)}}
        return
    assert walk == ["one"] and waits == {} and started
    assert (work["workspace_root"], work["workspace_mode"]) == (str(variant), "external")
    assert "_folder_spellings" not in work and "_placement_folder" not in work


def test_a_moved_rows_unreadable_own_resource_is_said_once_a_move_and_the_row_waits(tmp_path, monkeypatch, caplog):
    """Opus 16.11.2026: the chooser reads a moved row's own resource off Q (``dispatch_choice._screen``). A failed
    read keeps the row waiting and says why once a move at warning level, as readmission's error said it before
    the folder lane; the next passes say it only at debug."""
    import logging

    from ouroboros import project_placement
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    monkeypatch.setattr(dispatch_choice, "_UNREAD_MOVES", {}, raising=False)
    shared = (tmp_path / "shared").resolve()
    shared.mkdir()
    create_project(data, "room")
    update_project(data, "room", working_dir=str(shared))
    work = {"id": "one", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "", "root_task_id": "one",
            "text": "work", "workspace_root": "", "workspace_mode": "",
            "metadata": {"resource_intent": {"kind": "system_repo"}}}
    workers.PENDING.append(work)
    place(data, "one", "room", workers)

    def unreadable(*_args, **_kwargs):
        raise OSError("a copy record is unreadable")

    monkeypatch.setattr(project_placement, "keeps_own_resource", unreadable)
    with caplog.at_level(logging.DEBUG, logger="supervisor.dispatch_choice"):
        assert [dispatch_choice.choose(queue, 100.0, ()) for _ in range(3)] == [[]] * 3
    assert project_placement.pending_resource(work) is not None, "it still waits for its own resource"
    said = [record.levelno for record in caplog.records if "Own resource of moved one" in record.getMessage()]
    assert said == [logging.WARNING, logging.DEBUG, logging.DEBUG]


def test_a_queued_roots_lane_wait_is_what_holds_its_lane_now_whatever_the_chooser_saw(tmp_path, monkeypatch):
    """Owner 21.11.2026 («5A») and review round 1 (a note the chooser stored went stale and was never written on a full
    pool): the wait is computed under Q from the live rows by the lanes scheduling uses (``dispatch_choice.lane_waits``),
    with no walk at all, so it holds on a full pool and ends the moment the holder lets the lane go."""
    from ouroboros.project_placement import _OWN
    from supervisor import conversation_lane, dispatch_choice
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    shared = str((tmp_path / "shared").resolve())

    def root(tid, project="p", **fields):  # every work here records the shared folder unless it says otherwise
        writes = {"task_constraint": {"mode": "acting_subagent", "surface": "external_workspace", "write_root": shared}}
        return {"id": tid, "type": "task", "chat_id": 0, "_attempt": 1, "project_id": project, "root_task_id": tid,
                "metadata": {}, "workspace_root": shared, "workspace_mode": "external",
                **(writes if fields.get("delegation_role") == "subagent" else {}), **fields}  # a helper here writes

    def waits(running=(), pending=()):
        workers.RUNNING.clear()
        workers.RUNNING.update({meta["task"]["id"]: {"worker_id": 0, **meta} for meta in running})
        workers.PENDING[:] = list(pending)
        with queue._queue_lock:
            return dispatch_choice.lane_waits()

    queued, holder = root("q"), root("x")
    behind_x = {"lane": "folder", "task_id": "x", "project_id": "p", "folder": shared}
    assert waits([{"task": holder}], [queued]) == {"q": behind_x}, "the pool is full and nothing walked: it is said"
    for reason in ("owner", "budget"):  # the owner's Pause or the spending limit gives the lane back
        assert waits([], [root("x", _budget_pause={"reason": reason}), queued]) == {}, reason
    assert waits([], [queued]) == {}, "the holder finished"
    asleep = root("x", _budget_pause={"reason": "sleep"})
    assert waits([], [asleep, queued]) == {}, "a solitary cold sleep releases its lane"
    member = {"task": root("x-kid", delegation_role="subagent", root_task_id="x")}
    assert waits([member], [asleep, queued]) == {"q": behind_x}, "a sleeping tree with a running member keeps it"
    assert waits([{"task": holder, "lane": "conversation"}], [queued]) == {}, "a conversation turn holds no lane"
    assert waits([], [root("x", _launch_claim={"token": "t"}), queued]) == {"q": behind_x}, "a claimed launch holds"
    assert waits([{"task": holder}], [root("q-kid", delegation_role="subagent", root_task_id="y")]) == {}, "a helper"
    assert waits([{"task": holder}], [root("q", project="")]) == {"q": behind_x}, "whatever the waiting row's scope"
    assert waits([{"task": holder}], [root("q", workspace_root="", workspace_mode="")]) == {}, "no folder: no wait"
    monkeypatch.setattr(conversation_lane, "resumes_on_lane", lambda row: row.get("id") == "q")
    assert waits([{"task": holder}], [queued]) == {}, "a returned turn takes no folder lane"
    monkeypatch.undo()
    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    # Another Project's tree in the recorded folder; of two acting in it, the first in sorted order is named.
    folder = {"workspace_root": shared, "workspace_mode": "external"}
    other = {"task": root("o", project="other", **folder)}
    assert waits([other], [root("q", **folder)]) == {"q": {"lane": "folder", "task_id": "o", "project_id": "other",
                                                           "folder": shared}}
    assert waits([other, {"task": root("x", **folder)}], [root("q", **folder)])["q"]["task_id"] == "o"
    # A sleeper granted back to a folder it already holds waits only for those acting in it (one still parked waits
    # for its sleep, below).
    sleeper = root("s", project="s", _budget_pause_resume={"pause": {"reason": "sleep"}}, **folder)
    kid = {"task": root("s-kid", project="s", delegation_role="subagent", root_task_id="s")}
    assert waits([kid, other], [sleeper]) == {"s": {"lane": "folder", "task_id": "o", "project_id": "other",
                                                    "folder": shared}}
    assert waits([kid], [sleeper]) == {}
    # Two exclusively cold trees in one folder never wait for each other; once the second root acts, the first does.
    other_sleeper = root("t", project="t", _budget_pause={"reason": "sleep"}, **folder)
    other_kid = {"task": root("t-kid", project="t", delegation_role="subagent", root_task_id="t")}
    copies = [{"task": {**member["task"], "workspace_mode": "self_worktree"}} for member in (kid, other_kid)]
    assert waits(copies, [sleeper, other_sleeper]) == {}
    woken = {"task": root("t", project="t", **folder)}
    assert waits([kid, woken], [sleeper]) == {"s": {"lane": "folder", "task_id": "t", "project_id": "t",
                                                    "folder": shared}}
    # A moved row whose own resource is unread reads no folder meanwhile: it names nobody.
    unread = {_OWN: {"bound_at": "2026-11-21T00:00:00Z", "kind": "move"}, "_placement_folder": ""}
    assert waits([{"task": root("x")}], [root("q", **unread)]) == {}
    assert waits([other], [root("q", **folder, **unread)]) == {}
    # A folder is said while it answers for the room memory admitted the row to: that room's recorded folder, or an
    # intent that keeps its own; a row whose room changed and whose folder facts did not yet says none of it.
    def admitted(working_dir, kind="room_default"):
        return {"_project_admission": {"project_id": "p", "project": {"id": "p", "working_dir": working_dir}},
                "metadata": {"resource_intent": {"kind": kind, "project_id": "p"}}}

    by_folder = {"q": {"lane": "folder", "task_id": "o", "project_id": "other", "folder": shared}}
    assert waits([other], [root("q", **folder, **admitted(shared))]) == by_folder
    assert waits([other], [root("q", **folder, **admitted("/elsewhere", "explicit_resource"))]) == by_folder
    assert waits([other], [root("q", **folder, **admitted("/elsewhere"))]) == {}
    assert waits([other, {"task": root("x")}], [root("q", **folder, **admitted("/elsewhere"))]) == {}
    # Only a row the chooser's own memory gates would admit waits for its lane (``_candidate_ineligible`` with no
    # lanes and no stat reads): its pause, sleep, hold, the owner's hold, a launch claim or its root's fence first.
    running = [{"task": root("x")}]
    for fields in ({"_budget_pause": {"reason": "owner"}}, {"_budget_pause": {"reason": "sleep"}},
                   {"_budget_pause_hold": {"reason": "panic_hold"}}, {"_owner_hold": {"reason": "owner"}},
                   {"_launch_claim": {"token": "t"}}):
        assert waits(running, [root("q", **fields)]) == {}, fields
    queue.BUDGET_ROOT_FENCES["q"] = {"root_task_id": "q", "fence_id": "f1", "status": "paused", "cause": "owner_pause"}
    assert waits(running, [root("q")]) == {}, "its root's spending fence, not selected against it"
    grant = {"pause_id": "pz", "grant_id": "g1", "authority": "explicit_resume", "root_fence_id": "f1",
             "root_grant_id": "rg", "root_resume_generation": 1}  # Opus S1: a member selected against the fence
    assert waits(running, [root("q", _budget_pause_resume=grant)]) == {"q": behind_x}
    assert waits(running, [root("q", _resume_selection={"fence_id": "f1"})]) == {"q": behind_x}
    queue.BUDGET_ROOT_FENCES.clear()
    resumed = root("q", _budget_pause_resume={"pause_id": "pz", "grant_id": "g1", "authority": "explicit_resume"})
    assert waits(running, [resumed]) == {"q": behind_x}, "Astra B3: its Resume was granted"
    # The serving checkout body work edits in place (#4538) answers in any room: its wait is said whatever the
    # admitted room's folder.
    from ouroboros import project_lease

    monkeypatch.setattr(project_lease, "_SERVING_BODY", ["/srv/body"])
    body = {"workspace_root": "", "workspace_mode": "", "metadata": {"resource_intent": {"kind": "system_repo"}}}
    in_room = {"_project_admission": {"project_id": "p", "project": {"id": "p", "working_dir": "/elsewhere"}}}
    assert waits([{"task": root("b", **body)}], [root("q", **body, **in_room)]) == {
        "q": {"lane": "folder", "task_id": "b", "project_id": "p", "folder": "/srv/body"}}


def test_a_moved_row_names_no_holder_of_the_folder_it_left_until_the_chooser_reads_its_new_one(tmp_path, monkeypatch):
    """Review round 3 (Astra B1) and round 4: a move gives a queued row its new room at once and its folder facts
    only at the chooser's next look (``project_placement`` writes no lane fact), so meanwhile its folder is said
    only while it answers for that room (``dispatch_choice._folder_answers``): it names no holder of the folder it
    left, nor its new room's work without a folder (#4538), and after the chooser's look it names the holder of its
    new room's folder."""
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    old, new = ((tmp_path / name).resolve() for name in ("old", "new"))
    for folder in (old, new):
        folder.mkdir()
    create_project(data, "dest")
    update_project(data, "dest", working_dir=str(new))
    workers.PENDING.append({"id": "q", "type": "task", "chat_id": 0, "_attempt": 1, "project_id": "prior",
                            "root_task_id": "q", "workspace_root": str(old), "workspace_mode": "external",
                            "metadata": {"resource_intent": {"kind": "room_default", "project_id": "prior"}}})

    def holder(tid, project, folder=None):
        workers.RUNNING[tid] = {"worker_id": 0, "task": {"id": tid, "type": "task", "project_id": project,
                                                         "root_task_id": tid, **({"workspace_root": str(folder),
                                                         "workspace_mode": "external"} if folder else {})}}

    def said():
        with queue._queue_lock:
            return dispatch_choice.lane_waits()

    holder("x", "other", old)
    assert said() == {"q": {"lane": "folder", "task_id": "x", "project_id": "other", "folder": str(old)}}
    place(data, "q", "dest", workers)
    assert said() == {}, "right after the move it names no holder of the folder it left"
    holder("z", "dest")
    assert said() == {}, "its new room's work without a folder keeps nothing from it"
    del workers.RUNNING["z"], workers.RUNNING["x"]
    holder("y", "other", new)
    assert dispatch_choice.choose(queue, 100.0, ()) == [], "the chooser's look: its new room's folder is held"
    assert said() == {"q": {"lane": "folder", "task_id": "y", "project_id": "other", "folder": str(new)}}


def test_a_moved_sleeping_root_keeps_its_helpers_folder_from_the_chooser(tmp_path, monkeypatch):
    """Review round 3 (Astra B1), the invariant round 3 broke: a sleeping root whose helper still writes in its
    folder is moved to a room with another folder; the chooser still keeps the old folder for that tree, so of
    two independent works it admits the one in the new folder, as before the move."""
    from tests.test_sleep_tree_lease import _run, _task, cold_park
    from supervisor import dispatch_choice, evolution_lifecycle, state
    from tests._budget_pause_exact_helpers import _install_queue

    data = tmp_path / "data"
    data.mkdir()
    queue, _state, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(state, "budget_remaining", lambda *a, **kw: 100)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    old, new = tmp_path / "old", tmp_path / "new"
    for folder in (old, new):
        folder.mkdir()
    create_project(data, "dest", working_dir=str(new))
    external = {"workspace_mode": "external"}
    _run(workers, {**_task(data, "x", project="prior"), "workspace_root": str(old), **external,
                   "metadata": {"resource_intent": {"kind": "room_default", "project_id": "prior"}}})
    _run(workers, {**_task(data, "kid", tree="x", project="prior", launch_handoffs={"op": {"tool": "write_file"}}),
                   "workspace_root": str(old), **external})
    cold_park(data, monkeypatch, workers, queue, "x", tasks=["kid"])
    workers.PENDING += [{"id": tid, "type": "task", "chat_id": 1, "_attempt": 1, "project_id": tid,
                         "root_task_id": tid, "metadata": {}, "workspace_root": str(folder), **external}
                        for tid, folder in (("old-writer", old), ("new-writer", new))]
    place(data, "x", "dest", workers)
    assert [row["id"] for row in dispatch_choice.choose(queue, 100, (), limit=1)] == ["new-writer"]


@pytest.mark.parametrize("same_volume_folder", [True, False], ids=["alias", "distinct"])
def test_rebound_sleepers_rejected_and_successful_readmission_keep_the_live_writers_folder(
        tmp_path, monkeypatch, same_volume_folder):
    """A rejected move may change the next target but cannot trade away a live child's lease."""
    import pathlib

    from ouroboros import workspace_admission
    from supervisor import dispatch_choice, evolution_lifecycle
    from tests._budget_pause_exact_helpers import _install_queue
    from tests.test_sleep_tree_lease import _run, _task, cold_park

    old, alias, new, repo, data = (tmp_path.resolve() / name for name in ("Shared", "sHARED", "New", "repo", "data"))
    for folder in (old, new, repo, data):
        folder.mkdir()
    resolve = pathlib.Path.resolve
    monkeypatch.setattr(pathlib.Path, "resolve", lambda path, *args, **kwargs:
                        path if str(path) == str(alias) else resolve(path, *args, **kwargs))
    queue, _, workers = _install_queue(data, monkeypatch)
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    monkeypatch.setattr(evolution_lifecycle, "evolution_block_reason", lambda: "")
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: SimpleNamespace(broadcast=lambda frame: None))
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: path)
    ids = {str(old): (2, 1), str(alias): (2, 1 if same_volume_folder else 2), str(new): (2, 3)}

    def file_id(path):
        assert not queue._queue_lock._is_owned()
        return ids.get(str(path))

    monkeypatch.setattr(workspace_admission, "directory_file_id", file_id)
    create_project(data, "dest", working_dir=str(old))
    _run(workers, {**_task(data, "root", project="prior"), "workspace_root": str(old),
                   "metadata": {"resource_intent": {"kind": "room_default", "project_id": "prior"}}})
    child = _task(data, "kid", tree="root", project="prior", launch_handoffs={"op": {"tool": "write_file"}})
    _run(workers, {**child, "workspace_root": str(old), "task_constraint": {
        **child["task_constraint"], "write_root": str(old)}})
    cold_park(data, monkeypatch, workers, queue, "root", tasks=["kid"])
    work = next(row for row in workers.PENDING if row["id"] == "root")
    place(data, "root", "dest", workers)

    def prepared():
        with queue._queue_lock:
            assert refresh_pending_placement(data, work, lane=True)
        spell_folders([work])
        work["_placement_workspace_check"] = prepare_moved_workspace(data, work, repo_dir=repo)

    prepared()  # simulate the exact off-Q folder evidence the chooser would carry into the claim
    update_project(data, "dest", working_dir=str(new))
    with queue._queue_lock:
        assert not readmit_placement(data, work, running=workers.RUNNING, pending=workers.PENDING)
    assert work["workspace_root"] == str(old) and work["_placement_folder"] == str(new)
    competing = [{"id": name, "type": "task", "chat_id": 1, "_attempt": 1, "root_task_id": name,
                  "metadata": {}, "workspace_root": str(folder), "workspace_mode": "external"}
                 for name, folder in (("old-alias", alias), ("new", new))]
    workers.PENDING.extend(competing)

    def picks():
        return {row["id"] for row in dispatch_choice.choose(queue, 100, limit=2)}

    old_available = set() if same_volume_folder else {"old-alias"}
    assert picks() == old_available | {"new"}, "a refused move reserves no destination; the old writer is still there"
    prepared()
    with queue._queue_lock:
        assert readmit_placement(data, work, running=workers.RUNNING, pending=workers.PENDING)
        workers.PENDING.remove(work)
        _run(workers, work)
    assert work["workspace_root"] == str(new)
    assert picks() == old_available, "now the root holds New and its child still holds Shared for the same tree"
    workers.RUNNING.pop("kid")
    assert picks() == {"old-alias"}, "the old lane is released only after its writer leaves"


def test_a_failed_lane_wait_reads_as_none_and_is_warned_once_per_distinct_error(tmp_path, monkeypatch, caplog):
    """Review round 2 (Opus A2, Grok, Astra A2): a display fact never stops a snapshot or the census, so a failure
    says no wait, and an operator sees it: one warning per distinct error, not one per call."""
    import logging

    from ouroboros import project_lease
    from supervisor import dispatch_choice
    from tests._budget_pause_exact_helpers import _install_queue

    queue, _state, workers = _install_queue(tmp_path, monkeypatch)
    monkeypatch.setattr(dispatch_choice, "_LANE_WAIT_ERRORS", set())
    failures = iter(["first", "first", "second"])

    def broken(*_args, **_kwargs):
        raise RuntimeError(next(failures))

    monkeypatch.setattr(project_lease, "lane_holders", broken)
    with caplog.at_level(logging.WARNING, logger="supervisor.dispatch_choice"), queue._queue_lock:
        assert [dispatch_choice.lane_waits() for _ in range(3)] == [{}, {}, {}]
    said = [record.getMessage() for record in caplog.records if "Lane waits unavailable" in record.getMessage()]
    assert len(said) == 2 and "first" in said[0] and "second" in said[1], said
