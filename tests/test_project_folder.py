"""A Project's working folder: the recorded No folder and the one door that reads and repairs it.

The registry row is the authority (``no_folder`` beside ``working_dir``); ``project_folder`` is the one
view and change the Project menu's route and the mind's ``manage_project_folder`` both call. A recorded
No folder stands until a folder is chosen for the Project itself: neither the first promoted task nor a
task's own ``workspace_root`` replaces it, while a row that made no choice keeps provisioning one.
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import types

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
ORIGIN = {"absent": "mid_task_no_origin"}


@pytest.fixture(autouse=True)
def _isolated_work_roots(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path_factory.mktemp("projects_root")))


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data drive apart from the folders (a folder may not overlap the drive), as the supervisor's own."""
    import supervisor.workers as workers

    drive = tmp_path / "data"
    drive.mkdir()
    monkeypatch.setattr(workers, "DRIVE_ROOT", drive)
    return drive


def _folder(tmp_path, name: str) -> pathlib.Path:
    folder = tmp_path / "folders" / name
    folder.mkdir(parents=True)
    return folder.resolve()


def _view(data, project_id="room"):
    from ouroboros import project_folder

    return project_folder.folder_view(data, project_id, repo_dir=REPO)


def _change(data, action, *, expected=None, path="", project_id="room", actor="owner"):
    from ouroboros import project_folder

    expected = _view(data, project_id)["expected"] if expected is None else expected
    return project_folder.change_folder(data, project_id, action=action, expected=expected, actor=actor,
                                        repo_dir=REPO, path=path)


def _events(data, kind="project_folder_changed"):
    log = data / "logs" / "events.jsonl"
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()] if log.exists() else []
    return [row for row in rows if row.get("type") == kind]


def _promote_ctx(enqueued: list) -> types.SimpleNamespace:
    return types.SimpleNamespace(
        enqueue_task=lambda task: enqueued.append(task),
        persist_queue_snapshot=lambda **_kwargs: True,
        load_state=lambda: {"owner_chat_id": 1},
        send_with_budget=lambda *args, **kwargs: None,
    )


def _promote(task_id: str, enqueued: list, **event) -> dict:
    import supervisor.workers as workers

    return workers.promote_chat_to_task({"type": "promote_chat_to_task", "task_id": task_id, "objective": "Do the work",
                                         "project_id": "room", "chat_id": 1, **event}, _promote_ctx(enqueued))


def test_first_promoted_task_reports_why_its_folder_cannot_be_created(data, monkeypatch):
    from ouroboros.projects_registry import create_project, get_project

    create_project(data, "room", name="Room")
    root = data / "projects-that-must-not-be-created"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    enqueued = []
    result = _promote("first-task", enqueued)
    assert (result["status"], result["reason"]) == ("needs_manual_target", "workspace_provisioning_failed")
    assert "data drive" in result["detail"] and "Folder for new projects" in result["detail"]
    assert "Projects → this project" in result["detail"] and "workspace='none'" in result["detail"]
    assert not enqueued and not root.exists() and get_project(data, "room")["working_dir"] == ""


# --- the registry's transition ---------------------------------------------------------------------------------

def test_no_folder_is_its_own_record_apart_from_provenance_and_survives_implicit_writers(data, tmp_path):
    from ouroboros.project_sources import NoFolderChosen
    from ouroboros.projects_registry import create_project, ensure_project_workspace, get_project, update_project

    create_project(data, "room", name="Room")
    update_project(data, "room", provenance="none")  # how every source-less room was always stamped
    legacy = get_project(data, "room")
    assert "no_folder" not in legacy and legacy["routing_generation"] == 0

    chosen = update_project(data, "room", no_folder={"at": "2026-11-15T12:00:00+00:00", "by": "owner"})
    assert chosen["no_folder"] == {"at": "2026-11-15T12:00:00+00:00", "by": "owner"}
    assert (chosen["working_dir"], chosen["routing_generation"], chosen["provenance"]) == ("", 1, "none")
    # A repeat keeps the first record and starts no new generation.
    again = update_project(data, "room", no_folder={"at": "2026-11-16T00:00:00+00:00", "by": "ouroboros:t"})
    assert again["no_folder"]["by"] == "owner" and again["routing_generation"] == 1

    folder = _folder(tmp_path, "task-only")
    before = (data / "state" / "projects.json").read_bytes()
    # The compare-and-set a task's own folder uses reads the choice as set; a plain writer is refused.
    kept = update_project(data, "room", working_dir=str(folder), only_if_empty=("working_dir",))
    assert kept["working_dir"] == "" and "no_folder" in kept
    with pytest.raises(NoFolderChosen):
        update_project(data, "room", working_dir=str(folder))
    assert ensure_project_workspace(data, "room", tmp_path / "repo") == ""  # nothing is provisioned
    assert (data / "state" / "projects.json").read_bytes() == before

    # Choosing the Project's folder names the choice too: it ends No folder in one generation.
    bound = update_project(data, "room", working_dir=str(folder), no_folder=None)
    assert bound["working_dir"] == str(folder) and "no_folder" not in bound and bound["routing_generation"] == 2
    # The low-level removal stays what it was: a room with no choice, not a recorded No folder.
    bare = update_project(data, "room", working_dir="")
    assert bare["working_dir"] == "" and "no_folder" not in bare and bare["routing_generation"] == 3
    for invalid in ({"at": "now"}, {"at": "", "by": "owner"}, "none", {"at": "now", "by": "owner", "note": "x"}):
        with pytest.raises(ValueError):
            update_project(data, "room", no_folder=invalid)


# --- the view ------------------------------------------------------------------------------------------------

def test_view_names_what_one_look_found_and_what_that_state_offers(data, tmp_path, monkeypatch):
    from ouroboros.projects_registry import create_project, update_project

    usable, gone = _folder(tmp_path, "usable"), tmp_path / "folders" / "gone"
    plain_file = tmp_path / "folders" / "a-file"
    plain_file.write_text("not a folder", encoding="utf-8")
    copy = tmp_path / "copies" / "copies.noindex" / "dlg_helper_run"
    copy.mkdir(parents=True)
    for project_id, working_dir in (("usable", usable), ("missing", gone), ("file", plain_file), ("copy", copy), ("unset", "")):
        create_project(data, project_id, name=project_id.title(), working_dir=str(working_dir))
    create_project(data, "none", name="None")
    update_project(data, "none", no_folder={"at": "2026-11-15T12:00:00+00:00", "by": "owner"})
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "copies"))  # bound before it was the copies root

    seen = {pid: _view(data, pid) for pid in ("usable", "missing", "file", "copy", "unset", "none")}
    assert {pid: (view["state"], view["actions"]) for pid, view in seen.items()} == {
        "usable": ("usable", []), "missing": ("missing", ["clear", "choose"]),
        "file": ("unusable", ["clear", "choose"]), "copy": ("unusable", ["clear", "choose"]),
        "unset": ("unset", ["clear", "choose"]), "none": ("none", ["choose"])}
    assert seen["usable"]["reason"] == "" and seen["usable"]["folder"] == str(usable)
    assert "not a directory" in seen["missing"]["reason"] and seen["missing"]["folder"] == str(gone)
    assert "not a directory" in seen["file"]["reason"]
    assert "removed when" in seen["copy"]["reason"]
    assert "protected_overlap" not in seen["copy"]
    create_project(data, "mixed", name="Mixed", working_dir=str(data / "projects/mixed"))
    conflict = _view(data, "mixed")
    assert conflict["state"] == "unusable" and conflict["protected_overlap"]
    assert "data drive" in conflict["reason"] and conflict["actions"] == ["clear", "choose"]
    assert seen["none"]["no_folder"] == {"at": "2026-11-15T12:00:00+00:00", "by": "owner"} and seen["unset"]["no_folder"] is None
    assert len({view["expected"] for view in seen.values()}) == 6
    assert _view(data, "absent") is None
    # Nothing was written by looking, and a bare drive publishes no queue: its work is unknown, never none.
    assert not _events(data) and seen["usable"]["work"] == {"observed": False, "kept": 0, "moved": [], "moved_total": 0}


# --- the change ----------------------------------------------------------------------------------------------

def test_clear_and_choose_repair_a_missing_folder_with_a_receipt_and_strict_expected(data, tmp_path):
    from ouroboros.projects_registry import create_project, get_project

    gone = tmp_path / "folders" / "gone"
    create_project(data, "room", name="Weekly", working_dir=str(gone))
    seen = _view(data)
    cleared = _change(data, "clear", expected=seen["expected"], actor="ouroboros:task-1")
    assert cleared["status"] == "changed" and cleared["view"]["state"] == "none" and cleared["view"]["actions"] == ["choose"]
    row = get_project(data, "room")
    assert row["working_dir"] == "" and row["no_folder"]["by"] == "ouroboros:task-1" and row["routing_generation"] == 1
    assert not gone.exists()  # no placeholder was created for the lost address
    [receipt] = _events(data)
    assert receipt == {key: value for key, value in cleared["receipt"].items() if key != "recorded"}
    assert cleared["receipt"]["recorded"] is True
    assert (receipt["actor"], receipt["action"]) == ("ouroboros:task-1", "clear")
    assert receipt["old"]["working_dir"] == str(gone) and receipt["old"]["state"] == "missing"
    assert receipt["new"] == {"working_dir": "", "no_folder": row["no_folder"]}

    # The word read before the change no longer names the choice: nothing is written.
    before = (data / "state" / "projects.json").read_bytes()
    stale = _change(data, "choose", expected=seen["expected"], path=str(_folder(tmp_path, "new")))
    assert (stale["status"], stale["reason"]) == ("refused", "stale") and stale["view"]["state"] == "none"
    assert (data / "state" / "projects.json").read_bytes() == before and len(_events(data)) == 1

    new = tmp_path / "folders" / "new"
    (new / "kept.txt").write_text("the owner's file", encoding="utf-8")
    chosen = _change(data, "choose", path=str(new))
    assert chosen["status"] == "changed" and chosen["view"]["state"] == "usable" and chosen["view"]["actions"] == []
    row = get_project(data, "room")
    assert row["working_dir"] == str(new.resolve()) and "no_folder" not in row and row["routing_generation"] == 2
    assert (row["provenance"], row["clone_url"]) == ("attached", "") and row["trusted_at"] == chosen["receipt"]["ts"]
    assert (new / "kept.txt").read_text(encoding="utf-8") == "the owner's file" and not (new / ".git").exists()
    assert [event["action"] for event in _events(data)] == ["clear", "choose"]
    # A folder in place is shown and never moved from here.
    healthy = _change(data, "clear")
    assert (healthy["status"], healthy["reason"]) == ("refused", "not_offered")
    assert get_project(data, "room")["working_dir"] == str(new.resolve())


@pytest.mark.parametrize("case", ["absent", "file", "home", "system_repo", "data", "host_copy", "empty"])
def test_choose_refuses_a_folder_that_cannot_last_and_writes_nothing(data, tmp_path, monkeypatch, case):
    from ouroboros.projects_registry import create_project

    create_project(data, "room", name="Room")
    copies = tmp_path / "copies"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    copy = copies / "copies.noindex" / "dlg_helper_run"
    copy.mkdir(parents=True)
    plain_file = tmp_path / "a-file"
    plain_file.write_text("x", encoding="utf-8")
    path = {"absent": tmp_path / "nowhere", "file": plain_file, "home": pathlib.Path.home(), "system_repo": REPO / "docs",
            "data": data / "state", "host_copy": copy, "empty": ""}[case]
    before = (data / "state" / "projects.json").read_bytes()
    refused = _change(data, "choose", path=str(path))
    assert (refused["status"], refused["reason"]) == ("refused", "invalid_folder"), refused
    assert refused["detail"] and refused["view"]["state"] == "unset"
    assert (data / "state" / "projects.json").read_bytes() == before and not _events(data)


def test_the_writers_own_durable_folder_check_has_the_last_word(data, tmp_path, monkeypatch):
    """The attach validation and the registry writer share one durable-folder owner; whatever the writer refuses
    (a spelling only its check resolves) answers ``invalid_folder`` and writes nothing, never an error."""
    from ouroboros import project_sources
    from ouroboros.projects_registry import create_project

    create_project(data, "room", name="Room")
    folder = _folder(tmp_path, "looks-fine")

    def refuse(path, *, drive_root):
        raise project_sources.TemporaryCopyRefused(f"{path} is a host-managed private copy")

    monkeypatch.setattr(project_sources, "require_durable_folder", refuse)
    before = (data / "state" / "projects.json").read_bytes()
    refused = _change(data, "choose", path=str(folder))
    assert (refused["status"], refused["reason"]) == ("refused", "invalid_folder")
    assert "host-managed private copy" in refused["detail"] and refused["view"]["state"] == "unset"
    assert (data / "state" / "projects.json").read_bytes() == before and not _events(data)


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="a folder its owner may not search needs POSIX modes, and root searches it anyway")
@pytest.mark.parametrize("fault", ["no_search", "symlink_loop"])
def test_choosing_a_folder_one_may_not_look_into_is_refused_and_writes_nothing(client, data, tmp_path, fault):
    """A chosen folder whose contents may not be searched, or that resolves to itself, cannot serve: choose answers
    ``invalid_folder`` with the error (the route's 400), writes nothing and leaves the folder as it was, never a
    server error. Python 3.14's pathlib answers a look it may not take as absence: ``no_search`` skips there."""
    from ouroboros.projects_registry import create_project

    create_project(data, "room", name="Room")
    folder = _folder(tmp_path, "closed")
    if fault == "no_search":
        folder.chmod(0o000)
    else:
        folder.rmdir()
        folder.symlink_to(folder)  # the address now resolves to itself
    try:
        if fault == "no_search" and _look_reads_as_absent(folder / ".git"):
            pytest.skip("this Python's pathlib reads a folder it may not search as absent: no error reaches the look")
        before = (data / "state" / "projects.json").read_bytes()
        refused = _change(data, "choose", path=str(folder))
        assert (refused["status"], refused["reason"]) == ("refused", "invalid_folder"), refused
        assert refused["detail"] and refused["view"]["state"] == "unset"
        routed = client.post("/api/projects/room/folder",
                             json={"action": "choose", "expected": refused["view"]["expected"], "path": str(folder)})
        assert routed.status_code == 400 and routed.json()["reason_code"] == "invalid_folder", routed.text
        assert (data / "state" / "projects.json").read_bytes() == before and not _events(data)
    finally:
        if fault == "no_search":
            folder.chmod(0o755)
    if fault == "no_search":
        assert folder.is_dir() and not any(folder.iterdir())
    else:
        assert folder.is_symlink() and pathlib.Path(os.readlink(folder)) == folder


def test_a_row_that_moves_while_the_change_writes_is_refused_as_changed(data, tmp_path, monkeypatch):
    from ouroboros import project_folder, projects_registry
    from ouroboros.projects_registry import create_project, get_project

    create_project(data, "room", name="Room")
    other = _folder(tmp_path, "other")
    real = projects_registry.update_project

    def racing(drive_root, project_id, **kwargs):
        if "admission_basis" in kwargs and "no_folder" in kwargs:
            real(drive_root, project_id, working_dir=str(other))  # another writer lands first
        return real(drive_root, project_id, **kwargs)

    monkeypatch.setattr(projects_registry, "update_project", racing)
    refused = _change(data, "clear")
    assert (refused["status"], refused["reason"]) == ("refused", "changed")
    assert refused["view"]["folder"] == str(other) and refused["view"]["state"] == "usable"
    row = get_project(data, "room")
    assert row["working_dir"] == str(other) and "no_folder" not in row and not _events(data)
    unknown = project_folder.change_folder(data, "absent", action="clear", expected="x", actor="owner", repo_dir=REPO)
    assert (unknown["status"], unknown["reason"], unknown["view"]) == ("refused", "unknown_project", None)


# --- promoted work -------------------------------------------------------------------------------------------

def test_a_recorded_no_folder_room_starts_ordinary_work_in_its_own_scratch_and_provisions_nothing(data, tmp_path):
    import os

    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.tool_access_roots import folderless_scratch_dir

    create_project(data, "room", name="Room")
    assert _change(data, "clear")["status"] == "changed"
    def choice():
        return {key: get_project(data, "room").get(key) for key in ("working_dir", "no_folder", "routing_generation")}

    before = choice()
    enqueued: list = []
    outcome = _promote("ordinary", enqueued)
    assert outcome["status"] == "scheduled", outcome
    task = enqueued[0]
    assert not task.get("workspace_root") and "workspace_autoprovisioned" not in task["metadata"]
    assert task["metadata"]["resource_intent"] == {"kind": "room_default", "project_id": "room"}
    assert choice() == before and before["working_dir"] == "" and before["no_folder"]["by"] == "owner"
    assert not os.listdir(os.environ["OUROBOROS_SUBAGENT_PROJECTS_ROOT"])  # no shared folder appeared
    # The worker's default cwd is this task's own scratch; body work asked for by intent stays with the body.
    ctx = types.SimpleNamespace(workspace_root=None, task_metadata=task["metadata"], project_id="room",
                                drive_root=data, task_id="ordinary")
    assert folderless_scratch_dir(ctx) == (data / "task_drives" / "ordinary").resolve()
    body: list = []
    assert _promote("body", body, resource_intent={"kind": "system_repo"})["status"] == "scheduled"
    assert body[0]["metadata"]["resource_intent"] == {"kind": "system_repo"} and not body[0].get("workspace_root")
    assert folderless_scratch_dir(types.SimpleNamespace(
        workspace_root=None, task_metadata=body[0]["metadata"], project_id="room", drive_root=data, task_id="body")) is None
    assert choice() == before


def test_a_room_that_made_no_choice_still_provisions_its_first_promoted_task_a_folder(data):
    from ouroboros.projects_registry import create_project, get_project, update_project

    create_project(data, "room", name="Room")
    update_project(data, "room", provenance="none")
    enqueued: list = []
    assert _promote("legacy", enqueued)["status"] == "scheduled"
    folder = enqueued[0]["workspace_root"]
    assert folder and enqueued[0]["metadata"]["workspace_autoprovisioned"] is True
    row = get_project(data, "room")
    assert row["working_dir"] == folder and "no_folder" not in row


def test_a_tasks_own_workspace_root_never_ends_the_rooms_recorded_no_folder(data, tmp_path):
    from ouroboros.projects_registry import create_project, get_project, update_project

    create_project(data, "room", name="Room")
    update_project(data, "room", provenance="none", pinned=True)
    assert _change(data, "clear")["status"] == "changed"
    before = get_project(data, "room")
    folder = _folder(tmp_path, "one-off")
    enqueued: list = []
    outcome = _promote("oneoff", enqueued, workspace_root=str(folder))
    assert outcome["status"] == "scheduled", outcome
    assert enqueued[0]["workspace_root"] == str(folder) and "_room_folder_note" not in enqueued[0]
    assert enqueued[0]["metadata"]["resource_intent"] == {"kind": "explicit_resource", "root": str(folder)}
    row = get_project(data, "room")
    # Promotion touches activity; the skipped folder CAS changes none of the other facts.
    assert {key: value for key, value in row.items() if key != "last_active_at"} == {
        key: value for key, value in before.items() if key != "last_active_at"}
    assert row["provenance"] == "none" and not row.get("trusted_at") and row["pinned"] is True
    assert "keeps No folder" in outcome["source_note"] and "this task only" in outcome["source_note"]
    # The same one-off folder into a room that made no choice still becomes that room's folder.
    create_project(data, "open-room", name="Open")
    again: list = []
    assert _promote("oneoff2", again, project_id="open-room", workspace_root=str(folder))["status"] == "scheduled"
    assert get_project(data, "open-room")["working_dir"] == str(folder)


def test_a_promoted_source_chooses_the_projects_folder_and_ends_no_folder(data, tmp_path):
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.promotion_source import resolve_promote_source

    create_project(data, "room", name="Room")
    assert _change(data, "clear")["status"] == "changed"
    folder = _folder(tmp_path, "supplied")
    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=REPO)
    root, note, error, project_id, created = resolve_promote_source(ctx, str(folder), "room")
    assert (root, error, project_id, created) == (str(folder), "", "room", False), (note, error)
    row = get_project(data, "room")
    assert row["working_dir"] == str(folder) and "no_folder" not in row and row["provenance"] == "attached"


@pytest.mark.parametrize("moment", ["success", "before_first_save", "after_first_save", "existing"])
def test_promoted_clone_publishes_its_folder_and_source_on_first_save(data, tmp_path, monkeypatch, moment):
    from ouroboros import project_sources, projects_registry
    from ouroboros.promotion_source import resolve_promote_source

    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=REPO)
    url, pid = "https://example.invalid/example.git", "cloned-room"
    folder = _folder(tmp_path, "cloned")
    (folder / "README.md").write_text("cloned files\n", encoding="utf-8")
    if moment == "existing":
        projects_registry.create_project(data, pid, name="Existing room")
    monkeypatch.setattr(project_sources, "clone_project_repo", lambda *a, **k: (str(folder), "", ""))
    save = projects_registry._save
    writes = []

    class Interrupted(BaseException):
        pass

    def save_and_observe(root, document):
        if moment == "before_first_save":
            raise Interrupted
        save(root, document)
        writes.append(projects_registry.get_project(root, pid))
        if moment == "after_first_save":
            raise Interrupted

    monkeypatch.setattr(projects_registry, "_save", save_and_observe)
    basis = {}
    if moment.endswith("first_save"):
        with pytest.raises(Interrupted):
            resolve_promote_source(ctx, url, pid, admission_basis_out=basis)
    else:
        resolved, _, error, effective, created = resolve_promote_source(ctx, url, pid, admission_basis_out=basis)
        assert (resolved, error, effective, created) == (str(folder), "", pid, moment != "existing")
    assert (folder / "README.md").read_text(encoding="utf-8") == "cloned files\n"
    row = projects_registry.get_project(data, pid)
    if moment == "before_first_save":
        assert not writes and row is None
        return
    assert len(writes) == 1, writes
    assert row == writes[0]
    assert (row["working_dir"], row["provenance"], row["clone_url"]) == (str(folder), "cloned", url)
    assert row["trusted_at"] and "no_folder" not in row
    if moment != "after_first_save":
        assert basis == projects_registry.project_admission_basis(pid, row, frozen=True)
    if moment == "existing":
        assert row["name"] == "Existing room"


def test_http_clone_first_registration_keeps_its_folder_if_the_request_is_interrupted(client, data, tmp_path, monkeypatch):
    from ouroboros import project_sources, projects_registry
    from ouroboros.project_facts import project_id_from_display_name

    url, name = "https://example.invalid/example.git", "Cloned room"
    pid = project_id_from_display_name(name)
    folder = _folder(tmp_path, "cloned-http")
    (folder / "README.md").write_text("cloned files\n", encoding="utf-8")
    monkeypatch.setattr(project_sources, "clone_project_repo", lambda *a, **k: (str(folder), "", ""))
    create = projects_registry.create_project
    saved = []

    def create_and_interrupt(root, project_id, **kwargs):
        assert project_id == pid and kwargs["admission_basis"]["project"] is None
        assert kwargs["working_dir"] == str(folder)
        saved.append(create(root, project_id, **kwargs))
        raise RuntimeError("after the first registration")

    monkeypatch.setattr(projects_registry, "create_project", create_and_interrupt)
    response = client.post("/api/projects", json={"name": name, "git_url": url})
    assert response.status_code == 500 and len(saved) == 1 and saved[0]["created"], response.text
    assert projects_registry.get_project(data, pid)["working_dir"] == str(folder)
    assert (folder / "README.md").read_text(encoding="utf-8") == "cloned files\n"


# --- admitted and moved work ---------------------------------------------------------------------------------

def _queue(data, *, running=(), pending=()):
    """The queue's publication as its readers find it."""
    (data / "state").mkdir(parents=True, exist_ok=True)
    (data / "state" / "queue_snapshot.json").write_text(json.dumps({
        "running": [{"id": task["id"], "task": task} for task in running],
        "pending": [{"id": task["id"], "task": task} for task in pending]}), encoding="utf-8")


def _moved(data, task, monkeypatch, project_id="room"):
    """The real move of one pending row into the room; no start has applied it yet."""
    from ouroboros.project_placement import move_task_to_project, placement_basis

    monkeypatch.setattr("supervisor.queue.persist_queue_snapshot", lambda **kw: True)
    monkeypatch.setattr("supervisor.message_bus.get_bridge", lambda: types.SimpleNamespace(broadcast=lambda event: None))
    move_task_to_project(data, task["id"], project_id, origin=ORIGIN, basis=placement_basis(data, task["id"], project_id),
                         running={}, pending=[task])


def test_view_tells_admitted_work_from_work_a_recorded_move_will_retarget(data, tmp_path, monkeypatch):
    from ouroboros import project_folder
    from ouroboros.projects_registry import create_project

    gone = tmp_path / "folders" / "gone"
    create_project(data, "room", name="Weekly", working_dir=str(gone))
    weekly = {"id": "weekly", "type": "task", "title": "Weekly defaults review", "text": "Review", "chat_id": 1,
              "metadata": {"resource_intent": {"kind": "system_repo"}}}
    notes = {"id": "notes", "type": "task", "title": "Reading notes", "text": "Read", "chat_id": 1, "metadata": {}}
    pinned = {"id": "pinned", "type": "task", "title": "Research", "text": "Read", "chat_id": 1,
              "metadata": {"resource_intent": {"kind": "explicit_none"}}}
    for task in (weekly, notes, pinned):
        _moved(data, task, monkeypatch)
    admitted = {"id": "admitted", "type": "task", "title": "Earlier work", "project_id": "room",
                "workspace_root": str(gone), "workspace_mode": "external", "metadata": {}}
    helper = {**admitted, "id": "helper", "delegation_role": "subagent", "parent_task_id": "admitted"}
    elsewhere = {"id": "elsewhere", "type": "task", "title": "Another room", "project_id": "other", "metadata": {}}
    _queue(data, running=[admitted, helper], pending=[weekly, notes, pinned, elsewhere])

    work = _view(data)["work"]
    assert work == {"observed": True, "kept": 2, "moved_total": 2, "moved": [
        {"task_id": "weekly", "name": "Weekly defaults review", "system_repo": True},
        {"task_id": "notes", "name": "Reading notes", "system_repo": False}]}
    view = _view(data)
    cleared, chosen = project_folder.effects(view, "clear"), project_folder.effects(view, "choose", "/new/folder")
    assert any("2 admitted work(s) keep the folder they were admitted with" in line for line in cleared)
    # Work on Ouroboros's own repository is told apart: No folder keeps it there, a chosen folder would take it away.
    assert any("Weekly defaults review" in line and "even though it already ran" in line
               and line.endswith("it stays on Ouroboros's own repository.") for line in cleared)
    assert any("Reading notes" in line and line.endswith("works in its own temporary area.") for line in cleared)
    assert any("Weekly defaults review" in line and "would work in /new/folder instead of Ouroboros's own repository" in line
               and line.endswith("clear keeps it there.") for line in chosen)
    assert any("Reading notes" in line and line.endswith("it works in /new/folder.") for line in chosen)
    assert chosen[0] == "New work in this Project starts in /new/folder."
    crowded = {**view, "work": {**work, "moved_total": 5}}
    assert project_folder.effects(crowded, "clear")[-1] == "3 more moved work(s) are not listed; the same holds for them."
    # An unreadable publication is unknown, never "no work".
    (data / "state" / "queue_snapshot.json").write_text("{not json", encoding="utf-8")
    unknown = _view(data)
    assert unknown["work"]["observed"] is False
    assert any("could not be read" in line for line in project_folder.effects(unknown, "clear"))


@pytest.mark.parametrize("repair", ["none", "clear", "choose"])
def test_moved_work_takes_the_rooms_default_at_its_next_start_and_admitted_work_keeps_its_own(
        data, tmp_path, monkeypatch, repair):
    """The weekly shape: body work moved into a room whose folder is gone. Readmission reads the room's
    default as it then stands: it fails on the lost folder, runs over the body once No folder is recorded,
    and runs in a chosen folder (the placement contract). A row admitted with the old folder is not retargeted."""
    from ouroboros.project_lease import spell_folders
    from ouroboros.project_placement import prepare_moved_workspace, readmit_placement, refresh_pending_placement
    from ouroboros.projects_registry import create_project
    from ouroboros.workspace_admission import WorkspaceRootError

    gone = tmp_path / "folders" / "gone"
    create_project(data, "room", name="Weekly", working_dir=str(gone))
    weekly = {"id": "weekly", "type": "task", "text": "Review", "chat_id": 1,
              "metadata": {"resource_intent": {"kind": "system_repo"}}}
    admitted = {"id": "admitted", "type": "task", "project_id": "room", "workspace_root": str(gone),
                "workspace_mode": "external", "metadata": {"resource_intent": {"kind": "room_default", "project_id": "room"}}}
    _moved(data, weekly, monkeypatch)
    replacement = _folder(tmp_path, "replacement")
    if repair == "clear":
        assert _change(data, "clear")["status"] == "changed"
    elif repair == "choose":
        assert _change(data, "choose", path=str(replacement))["status"] == "changed"
    assert refresh_pending_placement(data, weekly, lane=True)  # the chooser's look at the row, then its folders
    spell_folders([weekly])
    weekly["_placement_workspace_check"] = prepare_moved_workspace(data, weekly, repo_dir=REPO)

    if repair == "none":
        with pytest.raises(WorkspaceRootError):
            readmit_placement(data, weekly, running={}, pending=[weekly])
        assert "placement_applied_at" not in weekly
    else:
        assert readmit_placement(data, weekly, running={}, pending=[weekly])
        assert weekly["project_id"] == "room" and weekly["metadata"]["resource_intent"] == {"kind": "system_repo"}
        assert weekly["workspace_root"] == ("" if repair == "clear" else str(replacement))
        assert weekly["workspace_mode"] == ("" if repair == "clear" else "external")
    # No move is recorded for the admitted row: readmission leaves its folder where admission put it.
    assert readmit_placement(data, admitted, running={}, pending=[admitted])
    assert admitted["workspace_root"] == str(gone) and admitted["workspace_mode"] == "external"


# --- the owner's route and the mind's tool: one owner ---------------------------------------------------------

@pytest.fixture
def client(data, monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    import ouroboros.config as cfg
    from ouroboros.gateway.router import collect_routes

    monkeypatch.setattr(cfg, "SETTINGS_PATH", data.parent / "settings.json")
    app = Starlette(routes=collect_routes(data_dir=data))
    app.state.drive_root, app.state.repo_dir = data, REPO
    with TestClient(app) as test_client:
        yield test_client


def test_create_and_rebind_refuse_roots_and_jail_escapes_before_mutating(client, data, tmp_path, monkeypatch):
    from ouroboros import project_sources, projects_registry

    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    monkeypatch.setattr(project_sources, "attach_snapshot_init", lambda *_a, **_kw: pytest.fail("Git was initialized"))
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    paths = [tmp_path.anchor, str(pathlib.Path(tmp_path.anchor) / "..")]
    if os.name == "nt":
        paths.append(tmp_path.drive)
    for path in paths:
        create = client.post("/api/projects", json={"name": "Root attempt", "path": path, "init_git": True})
        assert create.status_code == 400 and "filesystem root" in create.json()["error"]
        repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": path})
        assert repair.status_code == 400 and "filesystem root" in repair.json()["error"]
    jail = _folder(tmp_path, "jail")
    outside = _folder(tmp_path, "outside")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    for path in (outside, outside / "missing"):
        create = client.post("/api/projects", json={"name": "Escape attempt", "path": str(path), "init_git": True})
        repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(path)})
        assert create.status_code == repair.status_code == 400
        assert create.json()["error"] == repair.json()["error"] == "path is outside the configured user files root"
    assert client.get(endpoint).json()["folder"] == before
    assert not _events(data)


@pytest.fixture
def managed_picker(tmp_path, monkeypatch):
    from ouroboros import deployment_policy

    if os.name == "nt":
        pytest.skip("managed execution requires a POSIX host")
    first = _folder(tmp_path, "mapped-one")
    second = _folder(tmp_path, "mapped-two")
    executor = {"type": "docker_exec", "container_name": "work", "path_mappings": [
        {"host_path": str(first), "backend_path": "/work/one"},
        {"host_path": str(second), "backend_path": "/work/two"},
    ]}
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({"version": 1, "execution": {"executor": executor}}), encoding="utf-8")
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)
    deployment_policy.reset_for_tests()
    yield first, second
    deployment_policy.reset_for_tests()


@pytest.fixture
def local_projects(client):
    from starlette.testclient import TestClient

    from ouroboros.server_auth import recall_serving_app

    with TestClient(recall_serving_app(client.app)["app"], client=("127.0.0.1", 50000)) as local:
        yield local


def test_managed_terminal_can_create_and_reopen_a_mapped_project(local_projects, managed_picker, monkeypatch):
    """Carry the terminal's choice through the real local routes, with the executor transport in the fixture."""
    from ouroboros import cli_rooms

    first, _ = managed_picker
    folder = _folder(first, "Garden")
    deep = folder / "src" / "tools"
    deep.mkdir(parents=True)
    commands = _managed_picker_commands(monkeypatch)
    requests = []

    def request(method, path, body):
        requests.append((method, path))
        if path == "/api/projects":
            terminal.before_send()
        response = local_projects.request(method, path, json=body)
        response.raise_for_status()
        return response.json()

    terminal = types.SimpleNamespace(base_url="http://127.0.0.1:8765", request=request, binding={"port": 8765})
    monkeypatch.setattr(cli_rooms, "local_owner_client", lambda _: terminal)
    placement = cli_rooms.place(terminal, str(folder))
    assert placement.room is None and placement.options[0].attach == ("Garden", str(folder)), placement.note
    assert not commands
    created = cli_rooms.attach(terminal, *placement.options[0].attach, placement.binding, lambda: None, lambda: None)
    assert created.root == str(folder) and commands
    commands.clear()
    for path in (folder, deep):
        assert cli_rooms.place(terminal, str(path)).room.project_id == created.project_id
    lookup = ("POST", cli_rooms.RESOLVE_FOLDER)
    assert requests == [lookup, ("POST", "/api/projects"), lookup, lookup] and not commands


def test_saved_service_alias_keeps_its_mapped_claim_across_a_file(data, managed_picker):
    from ouroboros import project_folders, projects_registry
    from ouroboros.gateway import agent_note

    mapped, _ = managed_picker
    room, cache = mapped / "garden", mapped.parent / "cache"
    room.mkdir()
    cache.mkdir()
    door = mapped.parent / "door"
    door.symlink_to(pathlib.Path("cache") / ".." / mapped.name)
    assert (door / "garden").samefile(room)
    projects_registry.create_project(data, "old", working_dir=str(door / "garden"))
    projects_registry.create_project(data, "direct", working_dir=str(room))
    cache.rmdir()
    cache.touch()
    found = project_folders.resolve_folder(data, str(room))["found"]
    assert [row["id"] for row in found["candidates"]] == ["old", "direct"]
    assert agent_note._resolve_target(data, {"workspace_path": str(room)})[2]["resolved"] == "main_ambiguous"
    with pytest.raises(agent_note.NoteTargetError) as refused:
        agent_note._resolve_target(data, {"workspace_path": str(door / "garden")})
    assert refused.value.status == 400

    # A failure examining that registration is not a bad path supplied by the caller.
    door.unlink()
    door.symlink_to(pathlib.Path("cache") / ".." / door.name)
    with pytest.raises(agent_note.NoteTargetError) as unavailable:
        agent_note._resolve_target(data, {"workspace_path": str(room)})
    assert unavailable.value.status == 503


def test_folder_reads_follow_service_links_only_up_to_the_mapping(data, managed_picker, monkeypatch):
    from ouroboros import project_facts, project_folders, work_domain

    first, second = managed_picker
    base = first.parent
    service, jump = base / "service", base / "jump"
    (service / "child").mkdir(parents=True)
    jump.symlink_to(service / "child")
    room = first / "garden "
    (room / "leaf ").mkdir(parents=True)
    (service / "door").symlink_to(room)
    (first / "link").symlink_to(service)
    (base / "back").symlink_to(first / "link" / "..")
    # Older registrations predate the picker's restrictions on saved paths.
    saved = {"outer": base, "local": jump / "..", "inner": jump / ".." / "door",
             "ascent": first / "link" / "..", "indirect": base / "back"}
    registry = data / "state" / "projects.json"
    registry.parent.mkdir(exist_ok=True)
    registry.write_text(json.dumps({"projects": [{"id": pid, "working_dir": str(path)}
                                                  for pid, path in saved.items()]}), encoding="utf-8")

    def note(path):
        found = project_facts.open_project_for_folder(data, str(path))
        return found["status"], found["project"]["id"]

    inspect, collision = work_domain.lstat, service.stat()

    def held(path, *, pinned=False):
        assert pinned
        return collision if path == second else inspect(path, pinned=True)

    monkeypatch.setattr(work_domain, "lstat", held)
    assert note(jump / "..") == note(service) == ("exact", "local")
    assert note(second) == ("ancestor", "outer")  # a service inode cannot be an exact work match
    assert note(room / "leaf ") == ("ancestor", "inner")
    for path in (base / "back", first / "link" / ".."):
        with pytest.raises(work_domain.WorkDomainRefused):
            note(path)

    read = os.stat

    def guarded(path, *args, **kwargs):
        if kwargs.get("follow_symlinks", True):
            assert str(path) not in (str(base), str(service))
        return read(path, *args, **kwargs)

    monkeypatch.setattr(os, "stat", guarded)
    assert project_folders.resolve_folder(data, str(second))["found"]["status"] == "no_match"
    for path, status in ((room, "exact"), (room / "leaf ", "ancestor")):
        match = project_folders.resolve_folder(data, str(path))["found"]
        assert match["status"] == status and [row["id"] for row in match["candidates"]] == ["inner"]


def test_managed_folder_lookup_stays_inside_the_pinned_boundary(local_projects, data, managed_picker, monkeypatch):
    from ouroboros import cli_rooms, deployment_policy, projects_registry, work_domain
    from ouroboros.gateway import agent_note

    first, second = managed_picker
    jail = first / "allowed"
    project = jail / "garden"
    deep = project / "sub"
    deep.mkdir(parents=True)
    outside = _folder(first.parent, "outside")
    linked = jail / "linked"
    linked.mkdir()
    shadowed = jail / "shadowed"
    shadowed.mkdir()
    door = first.with_name("service-door")
    door.symlink_to(first)
    plot, old = jail / "plot", door / "allowed" / "plot"
    plot.mkdir()
    for name, folder in (("other", outside), ("linked", linked), ("hidden", second), ("garden", project),
                         ("former", shadowed), ("z-old", old), ("a-direct", plot)):
        projects_registry.create_project(data, name, working_dir=str(folder))
    linked.rmdir()
    linked.symlink_to(project)
    alias = first.with_name("configured-alias")
    alias.symlink_to(first)
    policy = pathlib.Path(os.environ[deployment_policy.POLICY_ENV])
    document = json.loads(policy.read_text(encoding="utf-8"))
    mappings = document["execution"]["executor"]["path_mappings"]
    mappings[0]["host_path"] = str(alias)
    mappings[1]["backend_path"] = "/work/one/allowed/shadowed"
    policy.write_text(json.dumps(document), encoding="utf-8")
    deployment_policy.reset_for_tests()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(alias / "allowed"))
    assert work_domain.managed()  # pin the administrator's paths before watching the reads
    inspect = work_domain.lstat
    reads = []

    def held(path, *, pinned=False):
        assert pinned and path != shadowed
        reads.append(path)
        return inspect(path, pinned=pinned)

    def guard(read, *, link=False):
        def guarded(path, *args, **kwargs):
            if isinstance(path, (str, pathlib.Path)):
                named = pathlib.Path(path)
                if (any(named.is_relative_to(root) for root in (first, second, alias)) or door in named.parents
                        or named == door and not link and kwargs.get("follow_symlinks", True)):
                    pytest.fail(f"direct service read of {path}")
            return read(path, *args, **kwargs)
        return guarded

    def note(path):
        return agent_note._resolve_target(data, {"workspace_path": str(path)})

    def resolve(path, status):
        reads.clear()
        response = local_projects.post(cli_rooms.RESOLVE_FOLDER, json={"path": str(path)})
        assert all(folder.is_relative_to(jail) for folder in reads)
        assert response.status_code == status and response.headers["cache-control"] == "no-store", response.text
        return response.json()

    with monkeypatch.context() as patch:
        patch.setattr(pathlib.Path, "resolve", guard(pathlib.Path.resolve))
        patch.setattr(os.path, "realpath", guard(os.path.realpath))
        patch.setattr(os, "stat", guard(os.stat))
        patch.setattr(os, "lstat", guard(os.lstat, link=True))
        patch.setattr(os, "readlink", guard(os.readlink, link=True))
        patch.setattr(work_domain, "lstat", held)
        for path in (outside, outside / "absent", first, second, shadowed, jail / ".." / "allowed", linked, linked / "sub"):
            assert "found" not in resolve(path, 403)
        plain = jail / "plain"
        plain.touch()
        for path in (plain, plain / "sub" / "leaf"):
            assert "found" not in resolve(path, 400)
        assert "found" not in resolve(old, 403)
        answer = resolve(alias / "allowed" / "garden" / "sub", 200)
        assert answer["complete"] and answer["found"]["status"] == "ancestor"
        assert [row["id"] for row in answer["found"]["candidates"]] == ["garden"]
        assert note(deep)[1] == "garden"

        match = resolve(plot, 200)["found"]
        assert match["status"] == "ambiguous"
        expected = [("z-old", str(old)), ("a-direct", str(plot))]
        assert [(row["id"], row["working_dir"]) for row in match["candidates"]] == expected
        for path in (plot, old):
            chat, pid, routing = note(path)
            assert (chat, pid, routing["resolved"]) == (1, None, "main_ambiguous")
            assert [(row["project_id"], row["working_dir"]) for row in routing["candidates"]] == expected
        plot.rmdir()
        assert resolve(plot, 200)["found"] == match

        reads.clear()
        assert note(outside)[1] == "other"
        assert note(first.parent) == (1, None, {"resolved": "main_no_match"})
        assert not reads
        assert note(second)[1] == "hidden" and second in reads
        for path in (linked / "sub", door / "allowed" / "linked" / "sub", shadowed):
            with pytest.raises(agent_note.NoteTargetError) as refused:
                note(path)
            assert refused.value.status == 400

        def unreadable(path, **options):
            if path == project:
                raise PermissionError("the mapped identity is unknown")
            return held(path, **options)

        patch.setattr(work_domain, "lstat", unreadable)
        assert resolve(jail, 503)["reason_code"] == "projects_unreadable"
        with pytest.raises(agent_note.NoteTargetError) as refused:
            note(jail)
        assert refused.value.status == 503

        patch.setattr(work_domain, "lstat", held)
        door.unlink()
        door.symlink_to(door)
        assert resolve(plot, 503)["reason_code"] == "projects_unreadable"
        with pytest.raises(agent_note.NoteTargetError) as refused:
            note(plot)
        assert refused.value.status == 503


def test_managed_picker_and_both_saves_use_the_mapping_union(client, data, managed_picker, monkeypatch):
    from ouroboros import project_sources, projects_registry

    first, second = managed_picker
    inside = _folder(first, "one")
    alternate = _folder(second, "two")
    (inside / ".git").touch()
    outside = _folder(first.parent, "unmapped")
    monkeypatch.setattr(project_sources, "attach_snapshot_init", lambda *_a, **_kw: pytest.fail("Git was initialized"))
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]

    def listing(path=""):
        response = client.get("/api/fs/dirs", params={"path": str(path)})
        assert response.status_code == 200, response.text
        return response.json()

    start = listing()
    assert start["home"] == start["path"] == str(first)
    assert start["parent"] == "" and start["selectable"]
    assert listing(inside)["parent"] == str(inside.parent)
    assert listing(inside.parent)["dirs"] == [{"name": "one", "path": str(inside), "is_git": True}]
    (inside / ".git").unlink()
    assert listing(second)["parent"] == ""
    assert listing(alternate)["path"] == str(alternate)

    for path in (outside, outside / "missing", first / "..", "/"):
        assert client.get("/api/fs/dirs", params={"path": str(path)}).status_code == 400
        create = client.post("/api/projects", json={"name": "Refused", "path": str(path), "init_git": True})
        repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(path)})
        assert create.status_code == repair.status_code == 400
    assert client.get(endpoint).json()["folder"] == before
    assert projects_registry.get_project(data, "refused") is None

    run = _managed_picker_commands(monkeypatch)
    create = client.post("/api/projects", json={"name": "Mapped", "path": str(inside)})
    assert create.status_code == 200 and create.json()["project"]["working_dir"] == str(inside)
    repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(alternate)})
    assert repair.status_code == 200 and repair.json()["folder"]["folder"] == str(alternate)
    assert repair.json()["folder"]["state"] == "usable"
    assert [cwd for argv, cwd in run if argv[:4] == ["env", "LC_ALL=C", "git", "rev-parse"]] == [
        str(inside), str(alternate), str(alternate),
    ]


def _managed_picker_commands(monkeypatch):
    """Run real Git in the test fixture, substituting only the executor transport."""
    import subprocess

    from ouroboros import work_domain

    calls = []

    def run(argv, *, cwd=None, env=None, stdin=None, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            timeout_sec=None, stop=None):
        calls.append((argv, cwd))
        translated = [str(work_domain.mapped_host_path(word)) if word.startswith("/work/") else word
                      for word in argv]
        child_env = {**os.environ, **(env or {})}
        if translated[:2] == ["env", "LC_ALL=C"]:
            translated = translated[2:]
            child_env["LC_ALL"] = "C"
        result = subprocess.run(translated, cwd=cwd, input=stdin, stdout=stdout, stderr=stderr,
                                env=child_env, timeout=timeout_sec)
        if translated[:2] == ["git", "rev-parse"] and translated[-1] == "--show-toplevel" and result.returncode == 0:
            has_bare_line = "--is-bare-repository" in translated
            bare, separator, raw = result.stdout.partition(b"\n") if has_bare_line else (b"", b"", result.stdout)
            path = os.fsdecode(raw.removesuffix(b"\n"))
            result.stdout = bare + separator + os.fsencode(work_domain.container_path(path)) + b"\n"
        result.backend_settled = result.cli_settled = True
        return result

    monkeypatch.setattr(work_domain, "run_in_work", run)
    return calls


def test_managed_picker_accepts_configured_alias_in_listing_and_both_saves(client, data, managed_picker, monkeypatch):
    from ouroboros import deployment_policy, projects_registry

    physical, _ = managed_picker
    alias = physical.with_name("configured-alias")
    alias.symlink_to(physical, target_is_directory=True)
    team = _folder(physical, "team")
    project = _folder(team, "project")
    replacement = _folder(team, "replacement")
    policy_path = pathlib.Path(os.environ[deployment_policy.POLICY_ENV])
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["execution"]["executor"]["path_mappings"][0]["host_path"] = str(alias)
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    deployment_policy.reset_for_tests()

    def alias_of(path):
        return str(alias / path.relative_to(physical))

    root = client.get("/api/fs/dirs", params={"path": alias_of(physical)})
    assert root.status_code == 200 and root.json()["path"] == str(physical)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", alias_of(team))
    for target in (team, project):
        response = client.get("/api/fs/dirs", params={"path": alias_of(target)})
        assert response.status_code == 200, response.text
        assert response.json()["path"] == str(target)

    unrelated_alias = physical.with_name("unconfigured-alias")
    unrelated_alias.symlink_to(physical, target_is_directory=True)
    refusals = [client.get("/api/fs/dirs", params={"path": str(path)})
                for path in (unrelated_alias, unrelated_alias / "missing")]
    assert [response.status_code for response in refusals] == [400, 400]
    assert refusals[0].json() == refusals[1].json()
    assert "outside the deployment's mapped work folders" in refusals[0].json()["error"].lower()
    with monkeypatch.context() as patch:
        patch.setenv("OUROBOROS_USER_FILES_ROOT", str(unrelated_alias))
        assert client.get("/api/fs/dirs").status_code == 400

    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    expected = client.get(endpoint).json()["folder"]["expected"]
    calls = _managed_picker_commands(monkeypatch)
    created = client.post("/api/projects", json={"name": "Alias project", "path": alias_of(project)})
    assert created.status_code == 200, created.text
    assert created.json()["project"]["working_dir"] == str(project)
    changed = client.post(endpoint, json={"action": "choose", "expected": expected, "path": alias_of(replacement)})
    assert changed.status_code == 200, changed.text
    assert changed.json()["folder"]["folder"] == str(replacement)
    assert {cwd for _argv, cwd in calls} == {str(project), str(replacement)}


@pytest.mark.parametrize("intermediate", [False, True])
def test_managed_picker_refuses_a_jail_with_a_work_side_link(client, data, managed_picker, monkeypatch, intermediate):
    from ouroboros import project_sources, projects_registry

    first, second = managed_picker
    replaced = _folder(first, "team")
    jail = _folder(replaced, "jail") if intermediate else replaced
    target = _folder(jail, "project")
    sibling = _folder(first, "sibling")
    (first / "folders" / "jail").mkdir()  # an existing target after either replacement
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    monkeypatch.setattr(project_sources, "attach_snapshot_init", lambda *_a, **_kw: pytest.fail("Git was initialized"))
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    start = client.get("/api/fs/dirs").json()
    assert start["path"] == str(jail) and start["parent"] == ""
    assert client.get("/api/fs/dirs", params={"path": str(target)}).status_code == 200

    replaced.rename(first / "retired")
    replaced.symlink_to(first, target_is_directory=True)
    for candidate in ("", str(jail), str(sibling), str(second)):
        assert client.get("/api/fs/dirs", params={"path": candidate}).status_code == 400
    for candidate in (jail, sibling, second):
        create = client.post("/api/projects", json={"name": "Refused", "path": str(candidate), "init_git": True})
        repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(candidate)})
        assert create.status_code == repair.status_code == 400
    assert client.get(endpoint).json()["folder"] == before
    assert projects_registry.get_project(data, "refused") is None


def test_managed_attach_snapshot_uses_the_work_executor(client, managed_picker, monkeypatch):
    import subprocess

    from ouroboros import work_domain

    first, _ = managed_picker
    folder = _folder(first, "Snapshot")
    (folder / ".env").write_text("EXAMPLE=placeholder\n", encoding="utf-8")
    secrets = folder / "[draft]"
    secrets.mkdir()
    (secrets / ".env").write_text("EXAMPLE=placeholder\n", encoding="utf-8")
    (folder / "notes.txt").write_text("Notes\n", encoding="utf-8")
    calls = _managed_picker_commands(monkeypatch)
    response = client.post("/api/projects", json={"name": "Snapshot", "path": str(folder), "init_git": True})
    assert response.status_code == 200, response.text
    assert response.json()["project"]["working_dir"] == str(folder)
    assert subprocess.check_output(["git", "ls-tree", "--name-only", "HEAD"], cwd=folder).splitlines() == [b"notes.txt"]
    assert b"/.env\n" in (folder / ".git" / "info" / "exclude").read_bytes()
    assert subprocess.run(["git", "check-ignore", "--", "[draft]/.env"], cwd=folder).returncode == 0
    assert subprocess.run(["git", "check-ignore", "--", "d/.env"], cwd=folder).returncode == 1
    exclude = work_domain.container_path(folder / ".git" / "info" / "exclude")
    assert any(argv[-1] == exclude for argv, _cwd in calls)
    assert any("commit" in argv and cwd == str(folder) for argv, cwd in calls)


def test_managed_snapshot_sends_large_literal_exclusion_list_on_stdin(managed_picker, monkeypatch):
    import subprocess

    from ouroboros import config, project_sources, work_domain

    folder = _folder(managed_picker[0], "snapshot")
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "advanced")
    names = [f"{i:04d}/".encode() + b"x" * 130 + b"/.env" for i in range(1024)]
    names.extend((b"[draft]*?/--name.env", b"-raw-\xff.env", b':name".env'))
    payload = b"\0".join(names) + b"\0"
    assert len(payload) > 128 * 1024
    calls = []

    def run(argv, *, cwd=None, stdin=None, **_kwargs):
        calls.append((argv, cwd, stdin))
        if "--git-dir=." in argv or "--show-toplevel" in argv:
            reason = (b"fatal: not a git repository: '.'\n" if "--git-dir=." in argv else
                      b"fatal: not a git repository (or any of the parent directories): .git\n")
            result = subprocess.CompletedProcess(argv, 128, b"", reason)
        else:
            result = subprocess.CompletedProcess(argv, 0, payload if "diff" in argv else b"", b"")
        result.backend_settled = result.cli_settled = True
        return result

    monkeypatch.setattr(work_domain, "run_in_work", run)
    error, skipped = project_sources.attach_snapshot_init(folder)
    assert error == ""
    assert [name.encode("utf-8", "surrogateescape") for name in skipped] == names
    [removal] = [(argv, cwd, stdin) for argv, cwd, stdin in calls if "update-index" in argv or "rm" in argv]
    assert removal == (
        ["git", "-c", "core.precomposeunicode=false", "update-index", "-z", "--force-remove", "--stdin"],
        str(folder), payload,
    )
    assert [argv[-1] for argv, _cwd, _stdin in calls if argv[0] == "sh"] == [
        work_domain.container_path(folder / ".git" / "info" / "exclude")
    ]


@pytest.mark.skipif(sys.platform != "linux", reason="needs a filesystem that accepts non-UTF-8 names")
@pytest.mark.parametrize("mode", ["advanced", "cyber_pro"])
def test_create_snapshot_receipt_keeps_posix_filename_bytes(client, data, tmp_path, monkeypatch, mode):
    import subprocess

    from ouroboros import config, projects_registry

    monkeypatch.setattr(config, "get_runtime_mode", lambda: mode)
    folder = _folder(tmp_path, "snapshot")
    raw = b"example-\xff.env"
    name = os.fsdecode(raw)
    (folder / name).write_bytes(b"-----BEGIN PRIVATE KEY-----\nsynthetic marker, no key material\n")
    response = client.post("/api/projects", json={"name": "Snapshot", "path": str(folder), "init_git": True})
    assert response.status_code == 200, response.text
    receipt = json.loads(response.content.decode("utf-8"))
    assert receipt["project"]["created"] and projects_registry.get_project(data, "snapshot")["working_dir"] == str(folder)
    tracked = subprocess.check_output(["git", "ls-tree", "-rz", "--name-only", "HEAD"], cwd=folder)
    if mode == "advanced":
        assert [os.fsencode(item) for item in receipt["init_git_skipped"]] == [raw]
        assert tracked == b"" and b"/" + raw + b"\n" in (folder / ".git" / "info" / "exclude").read_bytes()
    else:
        [warning] = receipt["init_git_warnings"]
        assert warning["advisory"] is True and os.fsencode(warning["path"]) == raw
        assert tracked == raw + b"\0"


def test_local_snapshot_excludes_literal_credentials_and_preserves_existing_index(tmp_path, monkeypatch):
    import subprocess

    from ouroboros import config, project_sources, work_domain

    folder = _folder(tmp_path, "snapshot")
    name = "[draft] .env"
    monkeypatch.setattr(config, "get_runtime_mode", lambda: "advanced")
    (folder / name).write_text("EXAMPLE=placeholder\n", encoding="utf-8")
    (folder / "[draft].txt").write_bytes(b"-----BEGIN PRIVATE KEY-----\nsynthetic marker, no key material\n")
    (folder / "d.txt").write_bytes(b"ordinary content\n")
    git_run = work_domain.run

    def fail_commit(argv, **kwargs):
        if "commit" in argv:
            raise subprocess.CalledProcessError(1, argv, stderr=b"commit failed")
        return git_run(argv, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(work_domain, "run", fail_commit)
        assert project_sources.attach_snapshot_init(folder) == ("commit failed", [])

    assert subprocess.run(["git", "check-ignore", "--", name], cwd=folder).returncode == 0
    assert subprocess.run(["git", "check-ignore", "--", "d .env"], cwd=folder).returncode == 1
    assert subprocess.check_output(["git", "ls-files", "-z"], cwd=folder) == b"d.txt\0"
    assert (folder / name).is_file() and (folder / "[draft].txt").is_file()
    index = folder / ".git" / "index"
    before = index.read_bytes()
    error, skipped = project_sources.attach_snapshot_init(folder)
    assert "no confirmed HEAD commit" in error and not skipped
    assert index.read_bytes() == before


@pytest.mark.skipif(os.name == "nt", reason="Windows forbids newlines in filenames")
def test_snapshot_rejects_credential_name_with_newline(tmp_path):
    import subprocess

    from ouroboros.project_sources import attach_snapshot_init

    (tmp_path / ".env\n!notes").write_text("EXAMPLE=placeholder\n", encoding="utf-8")
    error, skipped = attach_snapshot_init(tmp_path)
    assert "newline" in error and not skipped
    assert subprocess.check_output(["git", "ls-files", "-z"], cwd=tmp_path) == b""
    assert b"!notes" not in (tmp_path / ".git" / "info" / "exclude").read_bytes()


@pytest.mark.parametrize("nested_on_host", [True, False])
def test_managed_git_metadata_follows_executor_ancestry(client, managed_picker, monkeypatch, nested_on_host):
    import subprocess

    from ouroboros import deployment_policy, work_domain

    monkeypatch.setenv("LC_ALL", "C")
    outer, separate = managed_picker
    inner = _folder(outer, "inner") if nested_on_host else separate
    backend = "/work/inner" if nested_on_host else "/work/outer/inner"
    folder = inner / "project"
    folder.mkdir()
    (outer / ".git").mkdir()
    policy_path = pathlib.Path(os.environ[deployment_policy.POLICY_ENV])
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["execution"]["executor"]["path_mappings"] = [
        {"host_path": str(outer), "backend_path": "/work/outer"},
        {"host_path": str(inner), "backend_path": backend},
    ]
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    deployment_policy.reset_for_tests()

    def run(argv, *, cwd, **_kwargs):
        assert argv[:4] == ["env", "LC_ALL=C", "git", "rev-parse"]
        assert work_domain.container_path(cwd) == backend + "/project"
        result = subprocess.CompletedProcess(argv, 128, b"", b"fatal: not a git repository")
        result.backend_settled = result.cli_settled = True
        return result

    monkeypatch.setattr(work_domain, "run_in_work", run)
    response = client.post("/api/projects", json={"name": "Mapped", "path": str(folder)})
    if nested_on_host:
        assert response.status_code == 200, response.text
    else:
        assert response.status_code == 400, response.text
        assert "Git worktree could not be resolved" in response.json()["error"]


@pytest.mark.parametrize("parent_marker", [False, True])
def test_managed_git_diagnostic_does_not_hide_broken_metadata(client, data, managed_picker, monkeypatch, parent_marker):
    from ouroboros import projects_registry

    first, _ = managed_picker
    folder = _folder(first, "work")
    (first if parent_marker else folder).joinpath(".git").mkdir()
    _managed_picker_commands(monkeypatch)
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    create = client.post("/api/projects", json={"name": "Broken", "path": str(folder)})
    repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(folder)})
    for response in (create, repair):
        assert response.status_code == 400, response.text
        assert "Git worktree could not be resolved" in response.json()["error"]
        assert "not a git repository" in response.json()["error"]
    assert client.get(endpoint).json()["folder"] == before
    assert projects_registry.get_project(data, "broken") is None


def test_nested_backend_mount_keeps_project_selection_exact(client, data, managed_picker, monkeypatch):
    from ouroboros import deployment_policy, project_sources, projects_registry, work_domain, workspace_admission

    outer, inner = managed_picker
    shadowed = outer / "inner"
    legitimate = inner / "project"
    shadowed.mkdir()
    legitimate.mkdir()
    # This binding predates the nested mount. The registry refuses a new one once the path is shadowed.
    projects_registry.create_project(data, "legacy", name="Legacy", working_dir=str(shadowed))
    policy_path = pathlib.Path(os.environ[deployment_policy.POLICY_ENV])
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["execution"]["executor"]["path_mappings"][1]["backend_path"] = "/work/one/inner"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    deployment_policy.reset_for_tests()
    monkeypatch.setattr(work_domain, "run_in_work", lambda *_a, **_kw: pytest.fail("Git ran for a shadowed path"))

    endpoint = "/api/projects/room/folder"
    projects_registry.create_project(data, "room", name="Room")
    before = client.get(endpoint).json()["folder"]
    listing = client.get("/api/fs/dirs", params={"path": str(outer)})
    assert listing.status_code == 200 and listing.json()["dirs"] == []
    assert client.get("/api/fs/dirs", params={"path": str(shadowed)}).status_code == 400
    for snapshot in (False, True):
        create = client.post("/api/projects", json={"name": "Shadowed", "path": str(shadowed), "init_git": snapshot})
        assert create.status_code == 400 and "shadowed" in create.json()["error"]
    repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(shadowed)})
    assert repair.status_code == 400
    assert client.get(endpoint).json()["folder"] == before
    assert projects_registry.get_project(data, "shadowed") is None

    snapshot = client.post("/api/projects", json={"name": "Outer", "path": str(outer), "init_git": True})
    assert snapshot.status_code == 400 and "replaces host files" in snapshot.json()["error"]
    assert not (outer / ".git").exists() and not (inner / ".git").exists()
    assert project_sources.attach_snapshot_init(shadowed)[0]

    with pytest.raises(project_sources.TemporaryCopyRefused, match="shadowed"):
        projects_registry.create_project(data, "new", name="New", working_dir=str(shadowed))
    assert client.get("/api/projects/legacy/folder").json()["folder"]["state"] == "unusable"
    root, error = workspace_admission.resolve_room_workspace(
        drive_root=data, system_repo_dir=outer.parent / "system", project_id="legacy",
    )
    assert not root and "shadowed" in error
    root, note = workspace_admission.room_chat_lens_dir(data, "legacy")
    assert not root and "shadowed" in note

    listing = client.get("/api/fs/dirs", params={"path": str(inner)})
    assert listing.status_code == 200 and listing.json()["dirs"][0]["path"] == str(legitimate)
    calls = _managed_picker_commands(monkeypatch)
    create = client.post("/api/projects", json={"name": "Inner", "path": str(legitimate), "init_git": True})
    assert create.status_code == 200, create.text
    assert create.json()["project"]["working_dir"] == str(legitimate)
    assert calls and all(cwd == str(legitimate) for _, cwd in calls)
    assert (legitimate / ".git" / "HEAD").is_file()


@pytest.mark.parametrize("marker,git_missing,accepted", [
    (None, True, True),
    ("self", True, False),
    ("parent", True, False),
    ("bare", True, False),
    (None, False, False),
])
def test_managed_attach_when_git_cannot_start(client, data, managed_picker, monkeypatch, marker, git_missing, accepted):
    import subprocess

    from ouroboros import projects_registry, work_domain, workspace_admission

    outer, _ = managed_picker
    folder = _folder(outer, "project")
    if marker == "bare":
        subprocess.run(["git", "init", "-q", "--bare"], cwd=folder, check=True)
    elif marker:
        ((folder if marker == "self" else outer) / ".git").touch()
    def run(argv, **_):
        if argv[0] == "sh" and git_missing:
            return subprocess.CompletedProcess(argv, 0, b"git-missing\n", b"")
        return subprocess.CompletedProcess(argv, 127, b"", b"command failed to start\n")

    monkeypatch.setattr(work_domain, "run_in_work", run)
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(folder)})
    create = client.post("/api/projects", json={"name": "Project", "path": str(folder)})
    assert repair.status_code == create.status_code == (200 if accepted else 400)
    if accepted:
        assert client.get(endpoint).json()["folder"]["state"] == "usable"
        assert workspace_admission.resolve_room_workspace(
            drive_root=data, system_repo_dir=outer.parent / "system", project_id="room",
        ) == (str(folder), "")
    else:
        assert "Git worktree could not be resolved" in create.json()["error"]
        assert client.get(endpoint).json()["folder"] == before


def test_managed_linked_worktree_uses_same_git_for_save_read_and_room_admission(client, data, managed_picker, monkeypatch):
    import subprocess

    from ouroboros import projects_registry, work_domain, workspace_admission

    first, _ = managed_picker
    folder = _folder(first, "linked")
    (folder / ".git").write_text("gitdir: /work/one/repo/.git/worktrees/linked\n", encoding="utf-8")
    backend_root = work_domain.container_path(folder)
    calls = []

    def run(argv, *, cwd, **_kwargs):
        assert argv == ["env", "LC_ALL=C", "git", "rev-parse", "--is-bare-repository", "--show-toplevel"]
        calls.append(cwd)
        result = subprocess.CompletedProcess(argv, 0, f"false\n{backend_root}\n".encode(), b"")
        result.backend_settled = result.cli_settled = True
        return result

    monkeypatch.setattr(work_domain, "run_in_work", run)
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(folder)})
    assert repair.status_code == 200, repair.text
    assert repair.json()["folder"]["state"] == "usable"
    create = client.post("/api/projects", json={"name": "Linked", "path": str(folder)})
    assert create.status_code == 200, create.text
    for project_id in ("room", create.json()["project"]["id"]):
        assert client.get(f"/api/projects/{project_id}/folder").json()["folder"]["state"] == "usable"
        admitted = workspace_admission.resolve_room_workspace(
            drive_root=data, system_repo_dir=first.parent / "system", project_id=project_id,
        )
        assert admitted == (str(folder), "")
    assert calls == [str(folder)] * 7


def test_managed_picker_keeps_folder_when_git_marker_lookup_fails(client, managed_picker, monkeypatch):
    from ouroboros import work_domain

    first, _ = managed_picker
    child = first / "child"
    child.mkdir()
    marker = child / ".git"
    marker.touch()
    original = work_domain.lstat

    def lookup(path, **kwargs):
        if path == marker:
            raise PermissionError("Git marker unavailable")
        return original(path, **kwargs)

    monkeypatch.setattr(work_domain, "lstat", lookup)

    response = client.get("/api/fs/dirs")
    assert response.status_code == 200, response.text
    assert response.json()["dirs"] == [{"name": "child", "path": str(child), "is_git": False}]


def test_only_managed_picker_skips_vanished_children(client, managed_picker, monkeypatch):
    from ouroboros import work_domain

    first, _ = managed_picker
    vanished, survivor = first / "vanished", first / "survivor"
    vanished.mkdir()
    survivor.mkdir()
    lstat = work_domain._final_lstat

    def lookup(directory, name):
        if name == vanished.name and vanished.is_dir():
            vanished.rmdir()
        return lstat(directory, name)

    monkeypatch.setattr(work_domain, "_final_lstat", lookup)
    with pytest.raises(FileNotFoundError):
        work_domain.entries(first, pinned=True)
    vanished.mkdir()
    response = client.get("/api/fs/dirs", params={"path": str(first)})
    assert response.status_code == 200, response.text
    assert response.json()["dirs"] == [{"name": "survivor", "path": str(survivor), "is_git": False}]
    assert client.get("/api/fs/dirs", params={"path": str(vanished)}).status_code == 404


def test_managed_picker_skips_an_unreadable_start_mapping(client, managed_picker, monkeypatch):
    from ouroboros import work_domain

    first, second = managed_picker
    target = _folder(second, "usable")
    probe = work_domain.probe_directory
    entries = work_domain.entries
    listed = []

    def probe_held(path, **kwargs):
        if path == first:
            raise PermissionError("mapping unavailable")
        return probe(path, **kwargs)

    def list_held(path, **kwargs):
        listed.append(path)
        if path == first:
            raise PermissionError("mapping unavailable")
        return entries(path, **kwargs)

    monkeypatch.setattr(work_domain, "probe_directory", probe_held)
    monkeypatch.setattr(work_domain, "entries", list_held)
    assert client.get("/api/fs/dirs", params={"path": str(first)}).status_code == 403
    assert client.get("/api/fs/dirs").json()["path"] == str(second)
    assert client.get("/api/fs/dirs", params={"path": str(target)}).json()["path"] == str(target)
    assert listed == [first, second, target]


@pytest.mark.skipif(os.name != "nt", reason="Windows drive syntax")
def test_bare_drive_is_a_navigation_shortcut_only(client, data, tmp_path, monkeypatch):
    from ouroboros import projects_registry

    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    drive = tmp_path.drive
    root = tmp_path.anchor
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    for address in (drive, f'"{drive}"'):
        opened = client.get("/api/fs/dirs", params={"path": address})
        assert opened.status_code == 200, opened.text
        assert opened.json()["path"] == root
        assert not opened.json()["selectable"]
    assert client.get("/api/fs/dirs", params={"path": drive + "folder"}).status_code == 400
    for address in (drive, root, drive + "folder"):
        assert client.post("/api/projects", json={"name": "Drive", "path": address}).status_code == 400
        assert client.post(endpoint, json={"action": "choose", "expected": before["expected"],
                                           "path": address}).status_code == 400
    assert client.get(endpoint).json()["folder"] == before


def test_managed_picker_refuses_a_replaced_mapping_root(client, managed_picker):
    first, second = managed_picker
    outside = _folder(first.parent, "outside")
    (outside / "unexpected").mkdir()
    assert client.get("/api/fs/dirs").json()["path"] == str(first)
    first.rmdir()
    first.symlink_to(outside, target_is_directory=True)
    assert client.get("/api/fs/dirs", params={"path": str(first)}).status_code == 400
    assert client.get("/api/fs/dirs").json()["path"] == str(second)
    refusal = client.post("/api/projects", json={"name": "Replaced", "path": str(first), "init_git": True})
    assert refusal.status_code == 400
    assert not (outside / ".git").exists()


@pytest.mark.skipif(os.name != "nt", reason="Windows drive availability")
def test_picker_can_retry_after_an_inaccessible_drive(client, tmp_path, monkeypatch):
    import errno

    unavailable = pathlib.Path("Z:\\")
    resolve = type(unavailable).resolve

    def drive_resolve(path, *args, **kwargs):
        if path == unavailable:
            raise OSError(errno.ENODEV, "drive is not ready")
        return resolve(path, *args, **kwargs)

    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    monkeypatch.setattr(type(unavailable), "resolve", drive_resolve)
    response = client.get("/api/fs/dirs", params={"path": str(unavailable)})
    assert response.status_code == 403 and "unavailable" in response.json()["error"]
    assert client.get("/api/fs/dirs", params={"path": str(tmp_path)}).status_code == 200


@pytest.mark.skipif(os.name == "nt", reason="POSIX distinguishes names with trailing spaces")
def test_picker_refuses_to_rewrite_a_folder_name_before_either_save(client, data, tmp_path, monkeypatch):
    from ouroboros import project_sources, projects_registry

    plain = _folder(tmp_path, "Notes")
    spaced = _folder(tmp_path, "Notes ")
    monkeypatch.setattr(project_sources, "attach_snapshot_init", lambda *_a, **_kw: pytest.fail("Git was initialized"))
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    listing = client.get("/api/fs/dirs", params={"path": str(plain.parent)}).json()
    assert str(plain) in {entry["path"] for entry in listing["dirs"]}
    assert str(spaced) not in {entry["path"] for entry in listing["dirs"]}
    for path in (str(spaced), f'"{spaced}"', str(spaced) + "/"):
        assert client.get("/api/fs/dirs", params={"path": path}).status_code == 400
    assert client.post("/api/projects", json={"name": "Refused", "path": str(spaced), "init_git": True}).status_code == 400
    assert client.post(endpoint, json={"action": "choose", "expected": before["expected"],
                                       "path": str(spaced)}).status_code == 400
    assert client.get(endpoint).json()["folder"] == before
    assert projects_registry.get_project(data, "refused") is None


def test_picker_paste_relative_refusal_and_home_identity(client, data, tmp_path, monkeypatch):
    import ouroboros.workspace_admission as admission

    home = _folder(tmp_path, "Home")
    alias = _folder(tmp_path, "Home alias")
    target = _folder(tmp_path, "Field notes")
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    identity = admission.directory_file_id
    monkeypatch.setattr(admission, "directory_file_id", lambda path: identity(alias) if path == home else identity(path))
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    result = client.get("/api/fs/dirs", params={"path": f'"{target}"'})
    assert result.status_code == 200 and result.json()["path"] == str(target)
    assert client.get("/api/fs/dirs", params={"path": str(alias)}).json()["selectable"] is False
    refusal = client.post("/api/projects", json={"name": "Home", "path": str(alias), "init_git": True})
    assert refusal.status_code == 400 and "home directory" in refusal.json()["error"]
    for relative in ("Notes", "D:folder"):
        assert client.get("/api/fs/dirs", params={"path": relative}).status_code == 400
        assert client.post("/api/projects", json={"name": "Relative", "path": relative}).status_code == 400


@pytest.mark.parametrize("links", [False, True])
def test_managed_picker_intersects_jail_and_filters_resolved_links(client, managed_picker, monkeypatch, links):
    first, second = managed_picker
    inside = _folder(first, "jail")
    child = inside / "child"
    child.mkdir()
    outside = _folder(first.parent, "outside")
    marker = outside / "marker"
    marker.touch()
    if links:
        try:
            (inside / "escape").symlink_to(outside, target_is_directory=True)
            (child / ".git").symlink_to(marker)
        except OSError as exc:
            if os.name != "nt":
                raise
            pytest.skip(f"Windows symlink creation unavailable: {exc}")
        assert client.get("/api/fs/dirs", params={"path": str(inside / "escape")}).status_code == 400
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(inside))
    start = client.get("/api/fs/dirs").json()
    assert start["path"] == str(inside) and start["parent"] == ""
    assert start["dirs"] == [{"name": "child", "path": str(child), "is_git": False}]
    assert client.get("/api/fs/dirs", params={"path": str(second)}).status_code == 400
    assert client.post("/api/projects", json={"name": "Outside jail", "path": str(second)}).status_code == 400
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(first.parent))
    assert client.get("/api/fs/dirs").json()["path"] == str(first)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(outside))
    assert client.get("/api/fs/dirs").status_code == 400


def test_picker_policy_error_never_falls_back_to_home(client, monkeypatch):
    from ouroboros import deployment_policy, execution_domain

    def unavailable():
        raise deployment_policy.DeploymentPolicyError("Test execution policy unavailable")

    monkeypatch.setattr(execution_domain, "current", unavailable)
    assert client.get("/api/fs/dirs").status_code >= 400


def _attach(path, *, system_repo_dir, drive_root, owner_picker=False):
    from ouroboros import project_sources

    return project_sources.validate_attach_path(str(path), system_repo_dir=system_repo_dir, drive_root=drive_root,
                                                owner_picker=owner_picker)


def test_an_agent_folder_inside_a_mapping_takes_the_held_descent_and_one_outside_stays_a_local_attach(
        data, managed_picker, monkeypatch):
    """An agent's ``validate_attach_path`` is no owner picker, yet a folder inside a mapping is the work
    domain's: looked at by the pinned descent, never resolved or examined by the service."""
    from ouroboros import project_folder, projects_registry, work_domain

    first, _ = managed_picker
    inside = _folder(first, "Agents")
    outside = _folder(first.parent, "outside-agent")
    roots = {"system_repo_dir": first.parent / "system", "drive_root": data}
    # Load the administrator's mapping before observing how the service handles an agent's path.
    assert work_domain.managed()
    stat = pathlib.Path.stat

    def no_service_stat(self, *args, **kwargs):
        assert not str(self).startswith(str(first)), f"the service examined the work path {self}"
        return stat(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "stat", no_service_stat)
    try:
        assert _attach(inside, **roots) == (inside, "")
    finally:
        monkeypatch.setattr(pathlib.Path, "stat", stat)
    for refused in (inside / ".." / "Agents", first / "missing" / ".." / "Agents"):
        assert _attach(refused, **roots) == (None, "path is not usable: ValueError: use a direct path within a mapped work folder")
    assert _attach(outside, **roots) == (outside, "")  # an unmapped folder stays the agent's ordinary local attach

    # The mind's folder change is the same attach: whitespace names no folder, never the process's own.
    projects_registry.create_project(data, "room", name="Room")
    calls = _managed_picker_commands(monkeypatch)
    expected = _view(data)["expected"]
    blank = project_folder.change_folder(data, "room", action="choose", expected=expected, actor="ouroboros:task-1",
                                         repo_dir=REPO, path="  ")
    assert blank["reason"] == "invalid_folder" and blank["detail"] == "path is required"
    changed = project_folder.change_folder(data, "room", action="choose", expected=expected, actor="ouroboros:task-1",
                                           repo_dir=REPO, path=str(inside))
    assert changed["status"] == "changed" and changed["receipt"]["new"]["working_dir"] == str(inside)
    assert calls and all(cwd == str(inside) for _argv, cwd in calls)


@pytest.mark.parametrize("managed", [False, True])
def test_agent_folder_change_and_promoted_source_both_honor_the_configured_jail(data, tmp_path, monkeypatch,
                                                                            request, managed):
    import ouroboros.config as cfg

    from ouroboros import projects_registry
    from ouroboros.promotion_source import resolve_promote_source

    root = request.getfixturevalue("managed_picker")[0] if managed else tmp_path
    jail = _folder(root, "jail")
    inside = _folder(jail, "inside")
    outside = _folder(root, "outside")
    if managed:
        _managed_picker_commands(monkeypatch)
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    monkeypatch.setattr(cfg, "SETTINGS_PATH", data / "settings.json")
    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=tmp_path / "system")
    projects_registry.create_project(data, "room", name="Room")
    view = _view(data)
    registry = data / "state" / "projects.json"
    before = registry.read_bytes()

    for target in (outside, outside / "missing"):
        refused = _change(data, "choose", expected=view["expected"], actor="ouroboros:t", path=str(target))
        error = "path is outside the configured user files root"
        assert (refused["status"], refused["reason"], refused["detail"]) == ("refused", "invalid_folder", error)
        assert resolve_promote_source(ctx, str(target), "blocked") == ("", "", f"attach: {error}", "blocked", False)
        assert registry.read_bytes() == before and not _events(data)
    assert _view(data) == view

    changed = _change(data, "choose", expected=view["expected"], actor="ouroboros:t", path=str(inside))
    assert changed["status"] == "changed" and _view(data)["folder"] == str(inside)
    assert resolve_promote_source(ctx, str(inside), "promoted") == (str(inside), f"attached {inside}", "", "promoted", True)
    assert projects_registry.get_project(data, "promoted")["working_dir"] == str(inside)


def test_an_address_climbing_through_a_missing_or_plain_name_names_no_folder(client, data, tmp_path, monkeypatch):
    from ouroboros import projects_registry

    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    real = _folder(tmp_path, "real")
    plain = real.parent / "notes.txt"
    plain.touch()
    for unreachable in (real.with_name("missing") / ".." / "real", plain / ".." / "real"):
        assert pathlib.Path(os.path.normpath(unreachable)) == real
        assert client.get("/api/fs/dirs", params={"path": str(unreachable)}).status_code == 400
        assert client.post("/api/projects", json={"name": "Climb", "path": str(unreachable)}).status_code == 400
        assert _attach(unreachable, system_repo_dir=tmp_path / "system", drive_root=data)[0] is None
    assert projects_registry.get_project(data, "climb") is None
    walked = real / ".." / "real"
    listing = client.get("/api/fs/dirs", params={"path": str(walked)})
    assert listing.status_code == 200 and listing.json()["path"] == str(real)
    created = client.post("/api/projects", json={"name": "Walked", "path": str(walked)})
    assert created.status_code == 200 and created.json()["project"]["working_dir"] == str(real)


@pytest.mark.skipif(os.name == "nt", reason="POSIX symlink target traversal")
def test_picker_requires_actual_traversal_of_a_symlink_spelling(client, data, tmp_path, monkeypatch):
    from ouroboros import project_sources, projects_registry

    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    real = _folder(tmp_path, "real")
    waypoint = real.with_name("waypoint")
    waypoint.mkdir()
    alias = real.with_name("shortcut")
    alias.symlink_to(waypoint / ".." / real.name, target_is_directory=True)
    reply = client.get("/api/fs/dirs", params={"path": str(alias)})
    assert reply.status_code == 200 and reply.json()["path"] == str(real)
    created = client.post("/api/projects", json={"name": "Healthy alias", "path": str(alias)})
    assert created.status_code == 200 and created.json()["project"]["working_dir"] == str(real)

    other = _folder(tmp_path, "other")
    resolve = type(alias).resolve
    with monkeypatch.context() as patch:
        patch.setattr(type(alias), "resolve", lambda path, *args, **kwargs:
                      other if path == alias else resolve(path, *args, **kwargs))
        mismatch = client.get("/api/fs/dirs", params={"path": str(alias)})
        assert mismatch.status_code == 400 and "resolved directory" in mismatch.json()["error"]

    waypoint.rmdir()
    monkeypatch.setattr(project_sources, "attach_snapshot_init", lambda *_a, **_kw: pytest.fail("Git was initialized"))
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    assert client.get("/api/fs/dirs", params={"path": str(alias)}).status_code == 404
    create = client.post("/api/projects", json={"name": "Refused", "path": str(alias), "init_git": True})
    repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(alias)})
    assert create.status_code == repair.status_code == 400
    assert client.get(endpoint).json()["folder"] == before
    assert projects_registry.get_project(data, "refused") is None and not (real / ".git").exists()
    assert client.get("/api/fs/dirs", params={"path": str(real)}).status_code == 200


def test_picker_rejects_outside_ascent_prefixes_before_lookup(client, data, tmp_path, monkeypatch):
    from ouroboros import projects_registry

    jail = _folder(tmp_path, "jail")
    target, inside = _folder(jail, "target"), _folder(jail, "inside")
    outside = _folder(tmp_path, "outside")
    candidates = [str(prefix / ".." / jail.name / target.relative_to(jail))
                  for prefix in (outside, outside.with_name("missing"))]
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    for name in ("resolve", "stat"):
        original = getattr(type(jail), name)

        def guarded(path, *args, original=original, **kwargs):
            assert str(path) not in candidates and path not in (outside, outside.with_name("missing"))
            return original(path, *args, **kwargs)

        monkeypatch.setattr(type(jail), name, guarded)
    for candidate in candidates:
        listing = client.get("/api/fs/dirs", params={"path": candidate})
        create = client.post("/api/projects", json={"name": "Refused", "path": candidate})
        repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": candidate})
        assert listing.status_code == create.status_code == repair.status_code == 400
        assert listing.json()["error"] == "directory browsing is confined to the configured user files root"
        assert create.json()["error"] == repair.json()["error"] == "path is outside the configured user files root"
    assert client.get(endpoint).json()["folder"] == before and projects_registry.get_project(data, "refused") is None
    walked = str(inside / ".." / target.name)
    listed = client.get("/api/fs/dirs", params={"path": walked})
    assert listed.status_code == 200 and listed.json()["path"] == str(target)
    changed = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": walked})
    assert changed.status_code == 200 and changed.json()["folder"]["folder"] == str(target)


@pytest.mark.skipif(os.name != "nt", reason="Windows path spelling")
def test_windows_picker_checks_identity_of_case_variant_ascent(client, tmp_path, monkeypatch):
    from ouroboros import workspace_admission

    jail = _folder(tmp_path, "jail")
    target = _folder(jail, "target")
    _folder(jail, "inside")
    alternate = jail.with_name("JAIL")
    if not alternate.is_dir():
        pytest.skip("fixture volume distinguishes these case variants")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    walked = str(alternate / "folders" / "inside" / ".." / target.name)
    listed = client.get("/api/fs/dirs", params={"path": walked})
    assert listed.status_code == 200 and listed.json()["path"] == str(target)

    identity = workspace_admission.directory_file_id
    monkeypatch.setattr(workspace_admission, "directory_file_id", lambda path:
                        (0, 0) if path.parts == alternate.parts else identity(path))
    refused = client.get("/api/fs/dirs", params={"path": walked})
    assert refused.status_code == 400
    assert refused.json()["error"] == "directory browsing is confined to the configured user files root"


def test_local_listing_resolves_folders_but_no_plain_file(client, tmp_path, monkeypatch):
    from ouroboros import deployment_policy

    folder = _folder(tmp_path, "local")
    child = _folder(folder, "child")
    plain = child.with_name("notes.txt")
    plain.touch()
    monkeypatch.delenv(deployment_policy.POLICY_ENV, raising=False)
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    resolve = pathlib.Path.resolve
    resolved = []

    def spied(self, *args, **kwargs):
        resolved.append(self)
        return resolve(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "resolve", spied)
    listed = client.get("/api/fs/dirs", params={"path": str(plain.parent)})
    assert listed.status_code == 200, listed.text
    assert listed.json()["dirs"] == [{"name": child.name, "path": str(child), "is_git": False}]
    assert child in resolved and plain not in resolved


def test_an_unavailable_managed_start_does_not_name_service_home(client, managed_picker, monkeypatch):
    from ouroboros import work_domain

    home = str(pathlib.Path.home())

    def unavailable(*_args, **_kwargs):
        raise PermissionError(home)

    monkeypatch.setattr(work_domain, "probe_directory", unavailable)
    refused = client.get("/api/fs/dirs")
    assert refused.status_code == 400 and home not in refused.json()["error"]


def test_an_opt_in_snapshot_never_nests_git_in_a_bare_store_and_still_snapshots_nested_projects(tmp_path):
    import subprocess

    from ouroboros import project_sources

    store = tmp_path / "store.git"
    store.mkdir()
    subprocess.run(["git", "init", "-q", "--bare"], cwd=store, check=True)
    outer = tmp_path / "outer"
    outer.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=outer, check=True)
    nested = outer / "nested"  # a project the owner starts inside an existing repository, on purpose
    nested.mkdir()
    (nested / "notes.txt").write_text("Notes\n", encoding="utf-8")
    ordinary = tmp_path / "ordinary"
    (ordinary / "objects").mkdir(parents=True)
    (ordinary / "objects" / "notes.txt").write_text("Notes\n", encoding="utf-8")
    (ordinary / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")  # looks like Git but has no refs
    refused = project_sources.attach_snapshot_init(store)
    assert "bare Git repository" in refused[0] and not (store / ".git").exists()
    metadata = outer / ".git"
    refused = project_sources.attach_snapshot_init(metadata)
    assert "Git metadata directory" in refused[0] and not (metadata / ".git").exists()
    for folder in (nested, ordinary):
        assert project_sources.attach_snapshot_init(folder) == ("", [])
        assert subprocess.check_output(["git", "ls-tree", "-r", "--name-only", "HEAD"], cwd=folder).splitlines() == (
            [b"notes.txt"] if folder is nested else [b"HEAD", b"objects/notes.txt"])
    assert subprocess.run(["git", "status", "--porcelain"], cwd=outer, capture_output=True).stdout.strip() == b"?? nested/"


def test_a_managed_opt_in_snapshot_only_probes_a_bare_store(managed_picker, monkeypatch):
    import subprocess

    from ouroboros import project_sources

    first, _ = managed_picker
    store = _folder(first, "store.git")
    subprocess.run(["git", "init", "-q", "--bare"], cwd=store, check=True)
    calls = _managed_picker_commands(monkeypatch)
    refused = project_sources.attach_snapshot_init(store)
    assert "bare Git repository" in refused[0] and not (store / ".git").exists()
    assert calls == [(["env", "LC_ALL=C", "git", "--git-dir=.", "rev-parse", "--is-bare-repository"], str(store))]


@pytest.mark.parametrize("domain", ["local", "managed"])
@pytest.mark.parametrize("kind", ["committed", "unborn", "plain", "nested"])
def test_create_with_snapshot_checks_the_selected_git_root(client, data, tmp_path, monkeypatch, request, domain, kind):
    """A markerless root may already use its parent's Git store. Only an unrelated parent permits a nested init."""
    from ouroboros.projects_registry import get_project
    from tests._workspace_git import git, git_repository

    base = request.getfixturevalue("managed_picker")[0] if domain == "managed" else tmp_path.resolve()
    parent = base / "outer"
    if kind == "plain":
        parent.mkdir()
    else:
        git_repository(parent, unborn=kind == "unborn")
    folder = parent / "app"
    folder.mkdir()
    (folder / "notes.txt").write_text("New notes\n", encoding="utf-8")
    existing = kind in {"committed", "unborn"}
    if existing:
        git(parent, "config", "core.worktree", "../app")
        assert pathlib.Path(git(folder, "rev-parse", "--show-toplevel").decode().splitlines()[0]).resolve() == folder

    def parent_git_files():
        return {file.relative_to(parent): file.read_bytes() for file in (parent / ".git").rglob("*") if file.is_file()}

    before = parent_git_files()
    calls = _managed_picker_commands(monkeypatch) if domain == "managed" else []
    assert not (folder / ".git").exists()
    response = client.post("/api/projects", json={"name": "Snapshot", "path": str(folder), "init_git": True})
    assert response.status_code == (400 if kind == "unborn" else 200), response.text
    assert parent_git_files() == before
    assert (folder / "notes.txt").read_text(encoding="utf-8") == "New notes\n"
    assert (folder / ".git").exists() is not existing
    if kind == "unborn":
        assert "no confirmed HEAD commit" in response.json()["error"]
        assert get_project(data, "snapshot") is None
    else:
        assert response.json()["project"]["working_dir"] == str(folder)
        assert get_project(data, "snapshot")["working_dir"] == str(folder)
        assert git(folder, "ls-tree", "-r", "--name-only", "HEAD").splitlines() == ([] if existing else [b"notes.txt"])
    if domain == "managed":
        assert all(cwd == str(folder) for _, cwd in calls)
        assert any("--show-toplevel" in argv for argv, _ in calls)
        assert any("HEAD^{commit}" in argv for argv, _ in calls) is existing
        assert any("init" in argv for argv, _ in calls) is not existing


def test_http_create_and_rebind_accept_folders_inside_the_configured_jail(client, data, tmp_path, monkeypatch):
    from ouroboros.projects_registry import get_project

    jail = _folder(tmp_path, "jail")
    initial = _folder(jail, "initial")
    replacement = _folder(jail, "replacement")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))

    created = client.post("/api/projects", json={"name": "In jail", "path": str(initial)})
    assert created.status_code == 200, created.text
    project = created.json()["project"]
    assert project["working_dir"] == str(initial)
    assert get_project(data, project["id"])["working_dir"] == str(initial)

    initial.rmdir()
    endpoint = f"/api/projects/{project['id']}/folder"
    before = client.get(endpoint).json()["folder"]
    assert before["state"] == "missing"
    rebound = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(replacement)})
    assert rebound.status_code == 200, rebound.text
    assert rebound.json()["folder"]["folder"] == str(replacement)
    assert get_project(data, project["id"])["working_dir"] == str(replacement)


@pytest.mark.parametrize("sibling_id", [(1, 2), None])
def test_configured_jail_rejects_case_sibling_by_directory_identity(client, data, tmp_path, monkeypatch, sibling_id):
    from ouroboros import projects_registry, workspace_admission

    jail = _folder(tmp_path, "allowed")
    inside = jail / "inside"
    child_link = jail / "child-link"
    inside.mkdir()
    child_link.mkdir()
    marker = inside / ".git"
    marker.touch()
    sibling = jail.with_name("ALLOWED")
    outside = sibling / "inside"
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))

    # Model Windows path equality on a case-sensitive directory without changing the host volume.
    path_type = type(jail)
    resolve = path_type.resolve
    redirects = {child_link.parts: outside, marker.parts: outside / ".git"}

    def resolve_case_sensitive(path, *args, **kwargs):
        if path.parts[:len(sibling.parts)] == sibling.parts:
            return path
        return redirects.get(path.parts) or resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "resolve", resolve_case_sensitive)
    monkeypatch.setattr(path_type, "is_relative_to",
                        lambda path, root: pathlib.PureWindowsPath(path).is_relative_to(pathlib.PureWindowsPath(root)))
    directory_file_id = workspace_admission.directory_file_id

    def case_sensitive_id(path):
        if path.parts == sibling.parts:
            return sibling_id
        if path.parts == jail.parts:
            return (1, 1)
        return directory_file_id(path)

    monkeypatch.setattr(workspace_admission, "directory_file_id", case_sensitive_id)
    projects_registry.create_project(data, "room", name="Room")
    endpoint = "/api/projects/room/folder"
    before = client.get(endpoint).json()["folder"]
    for candidate in (sibling, outside, sibling / "missing"):
        listing = client.get("/api/fs/dirs", params={"path": str(candidate)})
        assert listing.status_code == 400
        assert listing.json()["error"] == "directory browsing is confined to the configured user files root"
        create = client.post("/api/projects", json={"name": "Escape attempt", "path": str(candidate)})
        repair = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(candidate)})
        assert create.status_code == repair.status_code == 400
        assert create.json()["error"] == repair.json()["error"] == "path is outside the configured user files root"
    assert client.get(endpoint).json()["folder"] == before

    listing = client.get("/api/fs/dirs").json()
    assert listing["dirs"] == [{"name": "inside", "path": str(inside), "is_git": False}]
    assert client.get("/api/fs/dirs", params={"path": str(inside)}).json()["path"] == str(inside)
    marker.unlink()
    rebound = client.post(endpoint, json={"action": "choose", "expected": before["expected"], "path": str(inside)})
    assert rebound.status_code == 200, rebound.text
    assert rebound.json()["folder"]["folder"] == str(inside)


def test_configured_jail_accepts_posix_case_aliases_by_directory_identity(monkeypatch):
    from ouroboros import project_sources, workspace_admission

    jail = pathlib.PurePosixPath("/files/Allowed")
    alias = pathlib.PurePosixPath("/Files/allowed")
    sibling = pathlib.PurePosixPath("/files/allowed")
    unrelated = pathlib.PurePosixPath("/other/folder")
    identities = {jail: (1, 1), alias: (1, 1), sibling: (1, 2), unrelated: (1, 3)}
    monkeypatch.setattr(workspace_admission, "directory_file_id", identities.get)

    within = project_sources.within_project_folder_jail
    assert within(alias, jail)
    assert within(alias / "missing", jail)
    assert within(alias / "project" / ".git", jail)
    for outside in (jail.parent, sibling, sibling / "missing", unrelated, unrelated / "missing"):
        assert not within(outside, jail)


def test_folder_listing_stops_at_the_physical_jail_root(client, tmp_path, monkeypatch):
    from ouroboros import workspace_admission

    jail = _folder(tmp_path, "allowed")
    alias = _folder(tmp_path, "alias")
    child = alias / "child"
    child.mkdir()
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    directory_file_id = workspace_admission.directory_file_id
    monkeypatch.setattr(workspace_admission, "directory_file_id",
                        lambda path: directory_file_id(jail if path == alias else path))

    listing = client.get("/api/fs/dirs", params={"path": str(child)})
    assert listing.status_code == 200, listing.text
    assert listing.json()["parent"] == str(alias)
    root = client.get("/api/fs/dirs", params={"path": listing.json()["parent"]})
    assert root.status_code == 200, root.text
    assert root.json()["parent"] == ""


def test_folder_listing_stops_at_the_first_eligible_directory_beyond_the_limit(client, tmp_path, monkeypatch):
    jail = _folder(tmp_path, "jail")
    monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    (jail / ".hidden").mkdir()
    (jail / "000-file").touch()
    names = [f"folder-{i:03}" for i in range(500)]
    for name in reversed(names):
        (jail / name).mkdir()
    (jail / names[0] / ".git").touch()
    exact = client.get("/api/fs/dirs").json()
    assert exact["truncated"] is False

    (jail / "folder-500").mkdir()
    (jail / "folder-501").mkdir()
    path_type = type(jail)
    resolve = path_type.resolve
    expected_stop = jail / "folder-500" / ".git"
    later = jail / "folder-501"

    def bounded_resolve(path, *args, **kwargs):
        if path == expected_stop or path == later:
            pytest.fail(f"Unexpected filesystem probe: {path}")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(path_type, "resolve", bounded_resolve)
    response = client.get("/api/fs/dirs")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["truncated"] is True
    assert result["dirs"] == exact["dirs"]
    assert [row["name"] for row in result["dirs"]] == names
    assert result["dirs"][0]["is_git"] is True


@pytest.mark.parametrize("path", ["~ouroboros_no_such_test_user/docs", "invalid\x00folder"])
def test_folder_listing_rejects_invalid_paths(client, monkeypatch, path):
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    response = client.get("/api/fs/dirs", params={"path": path})
    assert response.status_code == 400
    assert response.json()["error"]


def test_the_new_project_dialogs_no_folder_is_recorded_and_an_older_client_keeps_provisioning(client, data):
    from ouroboros.projects_registry import get_project

    chosen = client.post("/api/projects", json={"name": "Research", "no_folder": True})
    assert chosen.status_code == 200, chosen.text
    project = chosen.json()["project"]
    assert project["no_folder"]["by"] == "owner" and project["working_dir"] == "" and project["provenance"] == "none"
    older = client.post("/api/projects", json={"name": "Older client"})
    assert older.status_code == 200 and "no_folder" not in older.json()["project"]
    assert older.json()["project"]["provenance"] == "none"
    # One source: the recorded choice excludes a folder; an existing id refuses a new explicit source.
    both = client.post("/api/projects", json={"name": "Both", "no_folder": True, "with_workspace": True})
    assert both.status_code == 400 and "choose ONE source" in both.json()["error"]
    repeat = client.post("/api/projects", json={"id": older.json()["project"]["id"], "no_folder": True})
    assert repeat.status_code == 409 and repeat.json()["error_code"] == "project_exists"
    assert "no_folder" not in get_project(data, older.json()["project"]["id"])
    assert client.post("/api/projects", json={"name": "Typed", "no_folder": "yes"}).status_code == 400
    # The list stays the registry's compact projection: no folder is inspected and no new field is published.
    listed = client.get("/api/projects").json()["projects"]
    assert {row["id"] for row in listed} == {project["id"], older.json()["project"]["id"]}
    assert all("no_folder" not in row for row in listed)


@pytest.mark.parametrize("source", ["attached", "unset", "none"])
@pytest.mark.parametrize("identity", ["name", "id"])
def test_no_folder_create_collision_is_a_conflict_and_sourceless_replay_is_unchanged(client, data, tmp_path, source, identity):
    from ouroboros.projects_registry import get_project

    body = {"name": "Existing room"}
    if source == "attached":
        body["path"] = str(_folder(tmp_path, "attached"))
    elif source == "none":
        body["no_folder"] = True
    created = client.post("/api/projects", json=body)
    assert created.status_code == 200, created.text
    project = created.json()["project"]
    before = get_project(data, project["id"])
    raw = (data / "state" / "projects.json").read_bytes()
    key = {identity: project[identity]}
    refused = client.post("/api/projects", json={**key, "no_folder": True})
    assert refused.status_code == 409 and refused.json()["error_code"] == "project_exists", refused.text
    replay = client.post("/api/projects", json=key)
    assert replay.status_code == 200 and replay.json()["project"]["created"] is False
    assert {k: replay.json()["project"].get(k) for k in before} == before
    assert get_project(data, project["id"]) == before
    assert (data / "state" / "projects.json").read_bytes() == raw


def _source_request(source, attached):
    if source == "git_url":
        return {"git_url": "https://example.invalid/source.git"}
    if source == "path":
        return {"path": str(attached), "init_git": True}
    return {source: True}


@pytest.mark.parametrize("source", ["git_url", "path", "with_workspace", "no_folder"])
@pytest.mark.parametrize("lifecycle", ["active", "deleting", "tombstoned"])
def test_explicit_project_create_refuses_a_reserved_id_before_preparing_or_registering(
        client, data, tmp_path, monkeypatch, source, lifecycle):
    from ouroboros import genesis_project, project_sources, projects_registry as registry

    attached = _folder(tmp_path, "attach-source")
    registry.create_project(data, "room", name="Original")
    if lifecycle != "active":
        registry.begin_project_deletion(data, "room")
    if lifecycle == "tombstoned":
        registry.complete_project_deletion(data, "room")
    assert registry.get_reserved_project(data, "room")["lifecycle"] == lifecycle
    registry_path = data / "state" / "projects.json"
    before = registry_path.read_bytes()

    def unexpected(*args, **kwargs):
        pytest.fail("a known reservation must refuse before this operation")

    monkeypatch.setattr(project_sources, "clone_project_repo", unexpected)
    monkeypatch.setattr(project_sources, "attach_snapshot_init", unexpected)
    monkeypatch.setattr(genesis_project, "provision_genesis_project", unexpected)
    monkeypatch.setattr(registry, "create_project", unexpected)
    refused = client.post("/api/projects", json={"id": "room", **_source_request(source, attached)})
    assert refused.status_code == 409 and refused.json()["error_code"] == "project_exists", refused.text
    assert "prepared folder" not in refused.json()["error"]
    assert registry_path.read_bytes() == before and not any(attached.iterdir())


@pytest.mark.parametrize("source", ["git_url", "path", "with_workspace", "no_folder"])
def test_explicit_project_create_keeps_completed_preparation_when_id_is_reserved_late(
        client, data, tmp_path, monkeypatch, source):
    from ouroboros import project_sources, projects_registry as registry
    from tests._workspace_git import git, git_repository

    attached = _folder(tmp_path, "attach-source")
    winner = _folder(tmp_path, "winning-folder")
    request_source = _source_request(source, attached)
    if source == "git_url":
        local_repo = git_repository(tmp_path / "local-source")
        real_run = project_sources.subprocess.run

        def local_clone(args, *a, **kw):
            assert list(args[:4]) == ["git", "clone", "--", request_source["git_url"]], args
            return real_run([*args[:3], str(local_repo), *args[4:]], *a, **kw)

        monkeypatch.setattr(project_sources, "subprocess", types.SimpleNamespace(
            **{**vars(project_sources.subprocess), "run": local_clone}))

    prepared, snapshots = [], []
    real_create = registry.create_project
    registry_path = data / "state" / "projects.json"

    def race(drive_root, project_id, **kwargs):
        assert registry.get_reserved_project(drive_root, project_id, strict=True) is None
        if source == "no_folder":
            assert kwargs["working_dir"] == ""
        else:
            folder = pathlib.Path(kwargs["working_dir"])
            prepared.append((folder, git(folder, "rev-parse", "--verify", "HEAD")))
        real_create(drive_root, project_id, name="Winner", working_dir=str(winner), settings=kwargs["settings"])
        registry.begin_project_deletion(drive_root, project_id)
        registry.complete_project_deletion(drive_root, project_id)
        snapshots.append(registry_path.read_bytes())
        return real_create(drive_root, project_id, **kwargs)

    monkeypatch.setattr(registry, "create_project", race)
    refused = client.post("/api/projects", json={"id": "room", **request_source})
    assert refused.status_code == 409 and refused.json()["error_code"] == "project_exists", refused.text
    assert snapshots == [registry_path.read_bytes()]
    row = registry.get_reserved_project(data, "room", strict=True)
    assert (row["name"], row["working_dir"], row["lifecycle"]) == ("Winner", str(winner), "tombstoned")
    assert "no_folder" not in row and not row.get("provenance")
    if source == "no_folder":
        assert not prepared and "prepared folder" not in refused.json()["error"]
    else:
        [(folder, head)] = prepared
        assert str(folder) in refused.json()["error"] and git(folder, "rev-parse", "--verify", "HEAD") == head


def test_the_route_and_the_tool_read_and_change_through_the_same_owner(client, data, tmp_path):
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.tools.control import _manage_project_folder

    gone = tmp_path / "folders" / "gone"
    create_project(data, "room", name="Weekly", working_dir=str(gone))
    ctx = types.SimpleNamespace(task_id="mind-1", task_metadata={}, task_contract={}, drive_root=data, repo_dir=REPO)

    seen = client.get("/api/projects/room/folder")
    assert seen.status_code == 200, seen.text
    view = seen.json()["folder"]
    told = json.loads(_manage_project_folder(ctx, "room"))
    assert told["ok"] is True and told["status"] == "view" and told["view"] == view
    assert (view["state"], view["actions"], view["folder"]) == ("missing", ["clear", "choose"], str(gone))
    assert set(told["effects"]) == {"clear", "choose"} and "Nothing changed" in told["note"]
    assert client.get("/api/projects/absent/folder").status_code == 404
    assert json.loads(_manage_project_folder(ctx, "absent"))["reason"] == "unknown_project"

    # The mind clears with the word the owner's route read; the owner's stale word is then refused.
    cleared = json.loads(_manage_project_folder(ctx, "room", action="clear", expected=view["expected"],
                                                reason="The helper's copy is gone; the review runs over the body."))
    assert cleared["ok"] is True and cleared["status"] == "changed" and cleared["view"]["state"] == "none"
    assert cleared["receipt"]["actor"] == "ouroboros:mind-1" and cleared["receipt"]["note"].startswith("The helper's copy")
    assert "say what you changed and why" in cleared["note"] and cleared["effects"][0].startswith("New work in this Project")
    assert get_project(data, "room")["no_folder"]["by"] == "ouroboros:mind-1"
    stale = client.post("/api/projects/room/folder", json={"action": "clear", "expected": view["expected"]})
    assert stale.status_code == 409 and stale.json()["reason_code"] == "stale"

    current = client.get("/api/projects/room/folder").json()["folder"]
    assert current == cleared["view"]
    new = _folder(tmp_path, "new")
    for body, status, code in (({"action": "choose", "expected": current["expected"], "path": str(gone)}, 400, "invalid_folder"),
                               ({"action": "clear", "expected": current["expected"]}, 409, "not_offered"),
                               ({"action": "move", "expected": current["expected"]}, 400, None),
                               ({"action": "choose"}, 400, None)):
        refused = client.post("/api/projects/room/folder", json=body)
        assert refused.status_code == status and refused.json().get("reason_code") == code, refused.text
    chosen = client.post("/api/projects/room/folder", json={"action": "choose", "expected": current["expected"], "path": str(new)})
    assert chosen.status_code == 200, chosen.text
    assert chosen.json()["folder"]["state"] == "usable" and chosen.json()["receipt"]["actor"] == "owner"
    assert get_project(data, "room")["working_dir"] == str(new)
    assert [(event["actor"], event["action"]) for event in _events(data)] == [("ouroboros:mind-1", "clear"), ("owner", "choose")]

    # The tool's own refusals write nothing: a change needs the view's word and a reason; a helper may only look.
    count = len(_events(data))
    assert "TOOL_ARG_ERROR" in _manage_project_folder(ctx, "room", action="clear", expected="", reason="why")
    assert "TOOL_ARG_ERROR" in _manage_project_folder(ctx, "room", action="clear", expected="word", reason=" ")
    assert "TOOL_ARG_ERROR" in _manage_project_folder(ctx, "Not Clean!", action="view")
    assert "TOOL_ARG_ERROR" in _manage_project_folder(ctx, "room", action="move")
    helper = types.SimpleNamespace(**{**vars(ctx), "task_metadata": {"delegation_role": "subagent"}})
    assert "subagents" in _manage_project_folder(helper, "room", action="clear", expected="word", reason="why")
    assert json.loads(_manage_project_folder(helper, "room"))["status"] == "view"
    healthy = json.loads(_manage_project_folder(ctx, "room"))
    assert healthy["view"]["actions"] == [] and healthy["effects"] == {} and "in place" in healthy["note"]
    assert len(_events(data)) == count


@pytest.mark.parametrize("failure", ["look", "queue"])
@pytest.mark.parametrize("action", ["clear", "choose"])
@pytest.mark.parametrize("door", ["tool", "route"])
def test_a_change_whose_reading_after_it_fails_answers_its_receipt_and_invites_no_second_write(
        client, data, tmp_path, monkeypatch, door, action, failure):
    """The row is written and its receipt appended; then the reading after it fails: the look at the folder (an
    unreadable path), or the queue (which the view already reads as unknown work). Each door answers the change it
    made, never PROJECTS_ERROR or a 500 that reads as nothing written; a resend of the same word is stale."""
    from ouroboros import project_folder, projects_registry, queue_observation
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.tools import control

    create_project(data, "room", name="Weekly", working_dir=str(tmp_path / "folders" / "gone"))
    _queue(data)  # a readable publication: the room's work reads as observed until the failure
    new = _folder(tmp_path, "new")
    assert _view(data)["work"]["observed"] is True
    body = {"action": action, "expected": _view(data)["expected"], **({"path": str(new)} if action == "choose" else {})}
    written, armed = [], [True]
    real_update, real_observed, real_queue = (projects_registry.update_project, project_folder._observed,
                                              queue_observation.load_queue_document)

    def update(*args, **kwargs):  # the real writer: the failure arms only once it has written
        written.append(real_update(*args, **kwargs))
        return written[-1]

    def observed(row, **kwargs):
        if written and armed[0] and failure == "look":
            raise PermissionError(13, "Permission denied", str(row.get("working_dir") or data))
        return real_observed(row, **kwargs)

    def queue_document(*args, **kwargs):
        if written and armed[0] and failure == "queue":
            raise OSError(5, "Input/output error", "queue_snapshot.json")
        return real_queue(*args, **kwargs)

    monkeypatch.setattr(projects_registry, "update_project", update)
    monkeypatch.setattr(project_folder, "_observed", observed)
    monkeypatch.setattr(queue_observation, "load_queue_document", queue_document)
    entry = next(item for item in control.get_tools() if item.name == "manage_project_folder")
    ctx = types.SimpleNamespace(task_id="mind-1", task_metadata={}, task_contract={}, drive_root=data, repo_dir=REPO)

    def send():
        if door == "tool":
            answer = json.loads(entry.handler(ctx, "room", reason="The helper's copy is gone.", **body))
            return answer, answer.get("view"), answer.get("view_error")
        reply = client.post("/api/projects/room/folder", json=body)
        assert reply.status_code in (200, 409), reply.text
        answer = reply.json()
        return answer, answer.get("folder"), answer.get("folder_error")

    answer, view, error = send()
    assert len(written) == 1 and "PROJECTS_ERROR" not in json.dumps(answer)
    receipt = answer["receipt"]
    assert _events(data) == [{key: value for key, value in receipt.items() if key != "recorded"}]
    if failure == "look":
        assert view is None and error.startswith("PermissionError")
        assert door == "route" or ("do not repeat it" in answer["note"] and answer["ok"] is True)
    else:  # the view stands; only its work is unknown
        assert error is None and view["work"]["observed"] is False
        assert view["state"] == ("none" if action == "clear" else "usable")
    row = get_project(data, "room")
    assert (row.get("no_folder", {}).get("by"), row["working_dir"]) == (
        (receipt["actor"], "") if action == "clear" else (None, str(new)))
    armed[0] = False  # the reading works again: a client that resends the word it held writes nothing
    again = send()[0]
    assert (again.get("reason") or again.get("reason_code")) == "stale" and len(written) == 1 and len(_events(data)) == 1
    assert _view(data)["state"] == ("none" if action == "clear" else "usable")


def _look_reads_as_absent(path: pathlib.Path) -> bool:
    """Whether this interpreter's pathlib answers a look it may not take as absence (3.14) rather than raising."""
    try:
        return not path.exists()
    except PermissionError:
        return False


@pytest.mark.skipif(sys.platform == "win32" or getattr(os, "geteuid", lambda: 1)() == 0,
                    reason="a folder its owner may not search needs POSIX modes, and root searches it anyway")
@pytest.mark.parametrize("fault", ["no_search", "symlink_loop"])
def test_a_folder_the_filesystem_will_not_let_one_look_at_reads_as_unusable_and_clear_repairs_it(
        client, data, tmp_path, fault):
    """Astra 15.11.2026: the registered folder's way loses search permission, or the folder became a symlink loop.
    One look raises (``PermissionError``; ``RuntimeError`` on Python 3.10-3.12) where admission's checks expected a
    path: the view and every door over it read the folder as unusable, with that error as its reason, at its
    recorded address and with its own ``expected``. Clear records No folder; the folder itself is left as it was.
    Python 3.14's pathlib answers a look it may not take as absence and raises nothing: ``no_search`` skips there."""
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.tools.control import _manage_project_folder

    folder = _folder(tmp_path, "weekly")
    (folder / "kept.txt").write_text("the owner's file", encoding="utf-8")
    create_project(data, "room", name="Weekly", working_dir=str(folder))
    healthy = _view(data)
    assert (healthy["state"], healthy["actions"]) == ("usable", [])  # positive: the same folder in place
    way = folder.parent
    if fault == "no_search":
        way.chmod(0o000)
    else:
        (folder / "kept.txt").rename(tmp_path / "kept.txt")
        folder.rmdir()
        folder.symlink_to(folder)  # the address now resolves to itself
    try:
        if fault == "no_search" and _look_reads_as_absent(folder):
            pytest.skip("this Python's pathlib reads a folder it may not search as absent: no error reaches the look")
        view = _view(data)
        assert (view["state"], view["actions"], view["folder"]) == ("unusable", ["clear", "choose"], str(folder))
        assert view["expected"] == healthy["expected"] == _view(data)["expected"]  # the choice did not move
        if fault == "no_search":
            assert "PermissionError" in view["reason"], view["reason"]
        assert str(folder) in view["reason"]
        seen = client.get("/api/projects/room/folder")
        assert seen.status_code == 200 and seen.json()["folder"] == view, seen.text
        ctx = types.SimpleNamespace(task_id="mind-1", task_metadata={}, task_contract={}, drive_root=data, repo_dir=REPO)
        told = json.loads(_manage_project_folder(ctx, "room"))
        assert told["ok"] is True and told["view"] == view and set(told["effects"]) == {"clear", "choose"}
        stale = client.post("/api/projects/room/folder", json={"action": "clear", "expected": "a-word-never-read"})
        assert stale.status_code == 409 and stale.json()["reason_code"] == "stale" and not _events(data)
        cleared = client.post("/api/projects/room/folder", json={"action": "clear", "expected": view["expected"]})
        assert cleared.status_code == 200, cleared.text
        assert cleared.json()["folder"]["state"] == "none" and cleared.json()["receipt"]["old"] == {
            "working_dir": str(folder), "no_folder": None, "state": "unusable", "reason": view["reason"]}
        row = get_project(data, "room")
        assert row["working_dir"] == "" and row["no_folder"]["by"] == "owner"
    finally:
        way.chmod(0o755)
    if fault == "no_search":
        assert (folder / "kept.txt").read_text(encoding="utf-8") == "the owner's file"
    else:
        assert folder.is_symlink() and pathlib.Path(os.readlink(folder)) == folder


@pytest.mark.parametrize(("source", "moment"), [
    ("no_folder", "before_registration"), ("no_folder", "before_choice"),
    ("with_workspace", "before_registration"),  # the route waits off the loop now, so another create can land first
])
def test_a_no_folder_create_never_clears_a_folder_a_promoted_source_attached_meanwhile(
        client, data, tmp_path, monkeypatch, source, moment):
    """Astra 15.11.2026: the supported promote ``source=`` path registers and attaches the same id after the route's
    absent-row check (``before_registration``: the route's registration then finds the row), or between the route's
    own registration and its folder choice (``before_choice``). Either way the route answers 409 and writes nothing
    more: the attached folder, its provenance and its generation stand, no No folder is recorded and no workspace
    relabels it ``genesis``. Without such interleaving a No-folder create records its choice and a source-less
    create stays a lookup."""
    from ouroboros import projects_registry
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.projects_registry import get_project
    from ouroboros.promotion_source import resolve_promote_source

    pid = project_id_from_display_name("Research")
    attached = _folder(tmp_path, "attached")
    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=REPO)
    armed = [True]
    prepared = []
    real_create, real_update = projects_registry.create_project, projects_registry.update_project

    def promote_first():
        armed[0] = False
        folder, _note, error, effective, created = resolve_promote_source(ctx, str(attached), pid)
        assert (folder, error, effective, created) == (str(attached), "", pid, moment == "before_registration"), error

    def create(drive_root, project_id, **kwargs):
        if armed[0] and moment == "before_registration" and kwargs.get("origin") == "owner_ui":
            if source == "with_workspace":
                folder = pathlib.Path(kwargs["working_dir"])
                assert (folder / ".git" / "HEAD").is_file(), "the actual folder was provisioned before registration"
                assert get_project(data, pid) is None
                prepared.append(folder)
            promote_first()
        return real_create(drive_root, project_id, **kwargs)

    def update(drive_root, project_id, **kwargs):
        if armed[0] and moment == "before_choice" and "no_folder" in kwargs:
            promote_first()
        return real_update(drive_root, project_id, **kwargs)

    monkeypatch.setattr(projects_registry, "create_project", create)
    monkeypatch.setattr(projects_registry, "update_project", update)
    refused = client.post("/api/projects", json={"name": "Research", source: True})
    assert not armed[0], "the promoted source ran inside the route"
    assert refused.status_code == 409, refused.text
    row = get_project(data, pid)
    # Registration can carry the folder at generation zero; replacing an empty choice on an existing row advances it.
    generation = 0 if moment == "before_registration" else 1
    assert (row["working_dir"], row["provenance"], row["routing_generation"]) == (str(attached), "attached", generation)
    assert "no_folder" not in row and _view(data, pid)["state"] == "usable"
    if prepared:
        [folder] = prepared
        assert str(folder) in refused.json()["error"] and (folder / ".git" / "HEAD").is_file()
    raw = (data / "state" / "projects.json").read_bytes()
    # Positive: a source-less create of that name is a lookup that writes nothing.
    lookup = client.post("/api/projects", json={"name": "Research"})
    assert lookup.status_code == 200 and lookup.json()["project"]["created"] is False, lookup.text
    assert (data / "state" / "projects.json").read_bytes() == raw
    # Positive: with no one interleaving, a No-folder create records its choice.
    alone = client.post("/api/projects", json={"name": "Reading", "no_folder": True})
    assert alone.status_code == 200, alone.text
    assert alone.json()["project"]["no_folder"]["by"] == "owner" and alone.json()["project"]["working_dir"] == ""
    assert _view(data, alone.json()["project"]["id"])["state"] == "none"


@pytest.mark.parametrize("source", ["", "with_workspace"])
def test_a_create_never_overwrites_a_folder_chosen_after_its_registration(
        client, data, tmp_path, monkeypatch, source):
    """Astra 29.11.2026: the create route waits off the loop, so the owner's other tab can choose a Working folder
    between the route's registration and its source stamp. That choice stands, its provenance and trust kept: a
    source-less create fills only blanks and answers 200; a workspace create answers 409 and names the prepared
    folder it retained. Its new row already has a folder, so a transient move must first make that choice actionable
    in the other tab. Repairing the Project's address does not dispose of the original folder."""
    from ouroboros import project_folder, projects_registry
    from ouroboros.project_facts import project_id_from_display_name

    pid = project_id_from_display_name("Research")
    attached = _folder(tmp_path, "attached")
    armed = [True]
    prepared = []
    real_update = projects_registry.update_project

    def choose_attached(drive_root, project_id):
        armed[0] = False
        view = project_folder.folder_view(drive_root, project_id, repo_dir=REPO)
        chosen = project_folder.change_folder(drive_root, project_id, action="choose", expected=view["expected"],
                                              actor="owner", repo_dir=REPO, path=str(attached))
        assert chosen["status"] == "changed", chosen

    def update(drive_root, project_id, **kwargs):
        if armed[0] and "provenance" in kwargs:  # the route's own source stamp
            row = projects_registry.get_project(drive_root, project_id)
            if source:
                folder = pathlib.Path(row["working_dir"])
                assert (folder / ".git" / "HEAD").is_file()
                prepared.append(folder)
                elsewhere = folder.with_name(folder.name + "-moved")
                folder.rename(elsewhere)
                try:
                    choose_attached(drive_root, project_id)
                finally:
                    elsewhere.rename(folder)
            else:
                assert row["working_dir"] == ""
                choose_attached(drive_root, project_id)
        return real_update(drive_root, project_id, **kwargs)

    monkeypatch.setattr(projects_registry, "update_project", update)
    created = client.post("/api/projects", json={"name": "Research", **({source: True} if source else {})})
    assert not armed[0], "the other tab's choice ran inside the route"
    assert created.status_code == (409 if source else 200), created.text
    row = projects_registry.get_project(data, pid)
    assert (row["working_dir"], row["provenance"]) == (str(attached), "attached") and row["trusted_at"], row
    if source:
        [folder] = prepared
        assert str(folder) in created.json()["error"] and (folder / ".git" / "HEAD").is_file()


def test_the_folder_listing_types_live_in_the_folder_leaf_and_stay_importable_from_contracts():
    """The folder browser's listing (``GET /api/fs/dirs``), shared by the New Project picker and the folder dialog,
    lives in the folder contract leaf; ``gateway/contracts.py`` re-exports it, and the schema finds one type."""
    from ouroboros.gateway import contracts, project_folder_contracts
    from ouroboros.gateway.schema import contract_typed_dict

    for name in ("FsDirsEntry", "FsDirsResponse"):
        leaf = getattr(project_folder_contracts, name)
        assert leaf.__module__ == "ouroboros.gateway.project_folder_contracts"
        assert getattr(contracts, name) is leaf and contract_typed_dict(name) is leaf
        assert name in contracts.__all__ and name in project_folder_contracts.__all__


def test_the_tool_is_registered_once_with_its_policy_and_classes():
    from ouroboros import tool_capabilities
    from ouroboros.tools import control

    entries = [entry for entry in control.get_tools() if entry.name == "manage_project_folder"]
    assert len(entries) == 1 and entries[0].safety_policy == "skip"
    schema = entries[0].schema["parameters"]
    assert schema["required"] == ["project_id"] and schema["properties"]["action"]["enum"] == ["view", "clear", "choose"]
    assert "manage_project_folder" in tool_capabilities.OBSERVE_WORLD_MUTATION_TOOLS


def test_a_view_skips_the_safety_reading_and_every_change_is_read(monkeypatch):
    """A view reads one row, one folder and the queue's publication, as ``list_projects`` reads; clear and choose
    change a room's default and are read as before (``safety.CHECKED_ACTIONS``, beside ``manage_schedules``)."""
    from ouroboros import safety
    from ouroboros.tools import control

    class Read(Exception):
        pass

    declared = next(entry.safety_policy for entry in control.get_tools() if entry.name == "manage_project_folder")
    monkeypatch.setattr(safety, "get_safety_mode", lambda *_a, **_k: (_ for _ in ()).throw(Read()))
    for arguments in ({"project_id": "room"}, {"project_id": "room", "action": "view"}):
        assert safety.check_safety("manage_project_folder", arguments, declared_policy=declared) == (True, "")
    for action in ("clear", "choose"):
        with pytest.raises(Read):
            safety.check_safety("manage_project_folder", {"project_id": "room", "action": action, "expected": "w"},
                                declared_policy=declared)
    assert safety.check_safety("manage_schedules", {"action": "list"}) == (True, "")
    with pytest.raises(Read):  # the action table keeps the schedules' changes read as before
        safety.check_safety("manage_schedules", {"action": "create"})


def test_a_place_turn_changes_only_its_own_rooms_folder_and_may_view_any(data, tmp_path):
    """A Presence speaker (or work acting for its binding) writes only its current room, as its journal writes do;
    an arbitrary project_id does not widen that. Its refusal and a refused change are typed failures."""
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.tools.control import _manage_project_folder
    from ouroboros.tools.tool_result import LegacyTextResultAdapter

    for room in ("room", "other"):
        create_project(data, room, name=room, working_dir=str(tmp_path / "folders" / f"gone-{room}"))
    place = types.SimpleNamespace(task_id="place-turn", task_metadata={"presence": {"binding_id": "b-1"}},
                                  task_contract={}, project_id="room", drive_root=data, repo_dir=REPO)
    seen = json.loads(_manage_project_folder(place, "other"))
    assert seen["status"] == "view" and seen["view"]["state"] == "missing", "a place's work may read any room"
    refused = _manage_project_folder(place, "other", action="clear", expected=seen["view"]["expected"], reason="why")
    assert refused.startswith("⚠️ TOOL_FORBIDDEN") and refused.endswith("(manage_project_folder)"), refused
    assert LegacyTextResultAdapter.from_text("manage_project_folder", refused).status == "blocked"
    assert "no_folder" not in get_project(data, "other") and _events(data) == []
    own = json.loads(_manage_project_folder(place, "room", action="clear", expected=_view(data)["expected"], reason="gone"))
    assert own["status"] == "changed" and own["receipt"]["actor"] == "ouroboros:place-turn"
    stale = _manage_project_folder(place, "room", action="clear", expected="old-word", reason="again")
    assert json.loads(stale)["reason"] == "stale"
    typed = LegacyTextResultAdapter.from_text("manage_project_folder", stale)
    assert (typed.status, typed.code) == ("error", "TOOL_REPORTED_FAILURE"), "ok:false is a typed failure"


# --- one queue per recorded folder (owner 15.11.2026) ----------------------------------------------------------

def _admitted_in(data, tmp_path, project_id: str):
    """Room ``project_id``'s promoted work, admitted with the room's folder, then that folder goes missing, the room
    is set to No folder and the folder returns: the admitted work keeps it (``project_admission.admitted_folder``)."""
    import shutil

    work: list = []
    assert _promote(f"{project_id}-work", work, project_id=project_id)["status"] == "scheduled"
    shared = pathlib.Path(work[0]["workspace_root"])
    shutil.rmtree(shared)
    assert _change(data, "clear", project_id=project_id)["status"] == "changed"
    shared.mkdir()
    return work[0], shared


def _waits_beside(row: dict, holder: dict) -> bool:
    from ouroboros.project_lease import candidate_is_leasable, lane_holders

    running = [{"task": holder}]
    return not candidate_is_leasable(row, lane_holders(running, [row]))


def test_a_bare_folder_task_derived_into_another_room_after_a_clear_waits_for_the_work_admitted_there(data, tmp_path):
    """Counterexample (a): rooms P and Q both name folder A, P first; P's work keeps A; A goes missing, P is cleared
    and A returns. A bare workspace task for A is now derived into Q (it was P, and waited on P's lane): it still
    waits for P's work in A, by the folder."""
    from ouroboros.projects_registry import create_project

    shared = _folder(tmp_path, "shared")
    create_project(data, "p-room", name="P", working_dir=str(shared))
    create_project(data, "q-room", name="Q", working_dir=str(shared))
    frozen, shared = _admitted_in(data, tmp_path, "p-room")
    bare: list = []
    assert _promote("bare", bare, project_id="", workspace_root=str(shared))["status"] == "scheduled"
    assert (bare[0]["project_id"], bare[0]["workspace_root"]) == ("q-room", frozen["workspace_root"])
    assert _waits_beside(bare[0], frozen)


def test_a_folder_attached_to_another_room_after_a_clear_waits_for_the_work_admitted_there(data, tmp_path):
    """Counterexample (b): after P's clear, A returns and is attached to Q, a room that made no choice, by a promoted
    task's own folder (compare-and-set while empty): both are room work, and Q's waits for P's work in A."""
    from ouroboros.projects_registry import create_project, get_project

    create_project(data, "p-room", name="P", working_dir=str(_folder(tmp_path, "shared")))
    frozen, shared = _admitted_in(data, tmp_path, "p-room")
    create_project(data, "q-room", name="Q")
    attached: list = []
    assert _promote("q-work", attached, project_id="q-room", workspace_root=str(shared))["status"] == "scheduled"
    assert get_project(data, "q-room")["working_dir"] == str(shared) == attached[0]["workspace_root"]
    assert _waits_beside(attached[0], frozen)
    elsewhere: list = []
    assert _promote("q-other", elsewhere, project_id="", workspace_root=str(_folder(tmp_path, "elsewhere")))[
        "status"] == "scheduled"
    assert not _waits_beside(elsewhere[0], frozen), "another folder starts beside it"
