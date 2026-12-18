"""A Project's mapped folder, admitted and inspected where its work runs.

Under a managed deployment a folder inside a mapping belongs to the work container (``work_domain``): its Git runs
there, and the service reads only metadata it holds itself, following no link the work made. These tests drive the
admission owners over real folders. Only the executor's transport (``work_domain.run_in_work``) answers in place of a
container, and a command the service runs in a mapped folder fails the test.
"""
from __future__ import annotations

import errno
import functools
import json
import os
import pathlib
import subprocess
import types

import pytest

from tests._workspace_git import git_repository

REPO = pathlib.Path(__file__).resolve().parents[1]
GIT_PROBE = ["env", "LC_ALL=C", "git", "rev-parse", "--is-bare-repository", "--show-toplevel"]
NO_REPOSITORY = b"fatal: not a git repository (or any of the parent directories): .git\n"
# Git's whole message where its search met another filesystem: the folder it names was not searched.
STOPPED_AT_MIDDLE = (b"fatal: not a git repository (or any parent up to mount point /work/a)\n"
                     b"Stopping at filesystem boundary (GIT_DISCOVERY_ACROSS_FILESYSTEM not set).\n")


@pytest.fixture(autouse=True)
def _isolated_work_roots(tmp_path_factory, monkeypatch):
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(tmp_path_factory.mktemp("projects_root")))


@pytest.fixture(autouse=True)
def _no_service_command_in_a_work_folder(monkeypatch):
    """``pytest.fail`` raises past every ``except Exception`` between the command and the test."""
    from ouroboros import work_domain

    run = subprocess.run

    def guarded(argv, *args, **kwargs):
        if kwargs.get("cwd") is not None and work_domain.is_work(kwargs["cwd"]):
            pytest.fail(f"the service ran {argv} in the work folder {kwargs['cwd']}")
        return run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", guarded)


@pytest.fixture
def data(tmp_path, monkeypatch):
    """A data drive apart from the folders, as the supervisor's own."""
    import supervisor.workers as workers

    drive = tmp_path / "data"
    drive.mkdir()
    monkeypatch.setattr(workers, "DRIVE_ROOT", drive)
    return drive


@pytest.fixture
def scheduler(tmp_path, monkeypatch):
    """The real queue and schedule table over their own data drive."""
    from supervisor import queue, state, workers

    root, repo, pending = tmp_path / "data", tmp_path / "repo", []
    root.mkdir()
    repo.mkdir()
    state.init(root)
    state.save_state({"owner_chat_id": 1})
    queue.init(root)
    queue.init_queue_refs(pending, {}, {"value": 0})
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    monkeypatch.setattr("ouroboros.config.get_bg_wakeup_min_sec", lambda: 0)
    return types.SimpleNamespace(queue=queue, pending=pending, root=root)


@pytest.fixture
def deploy(tmp_path, monkeypatch):
    """Pin a managed policy whose container sees the given host folders at the given addresses."""
    from ouroboros import deployment_policy

    if os.name == "nt":
        pytest.skip("managed execution requires a POSIX host")
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)
    policy = tmp_path / "policy.json"

    def pin(*mappings):
        executor = {"type": "docker_exec", "container_name": "work", "path_mappings": [
            {"host_path": str(host), "backend_path": address} for host, address in mappings]}
        policy.write_text(json.dumps({"version": 1, "execution": {"executor": executor}}), encoding="utf-8")
        monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
        deployment_policy.reset_for_tests()

    yield pin
    deployment_policy.reset_for_tests()


@pytest.fixture
def container(monkeypatch):
    """What the executor answers to the Git probe (``git``) and to the look for Git itself (``path``): a status with
    both streams, or an error it raises. ``calls`` keeps every command with its folder."""
    from ouroboros import work_domain

    state = types.SimpleNamespace(calls=[], git=(128, b"", NO_REPOSITORY), path=(0, b"", b""))

    def run(argv, *, cwd=None, **_options):
        state.calls.append((list(argv), str(cwd)))
        answer = {"env": state.git, "sh": state.path}.get(argv[0], (0, b"", b""))
        if isinstance(answer, BaseException):
            raise answer
        result = subprocess.CompletedProcess(argv, *answer)
        result.backend_settled = result.cli_settled = True
        return result

    monkeypatch.setattr(work_domain, "run_in_work", run)
    return state


@pytest.fixture
def plain_preflight(monkeypatch):
    """The admitted task's preflight looks for host tools; what it reports is not this module's subject."""
    from ouroboros import workspace_admission

    monkeypatch.setattr(workspace_admission, "bounded_workspace_preflight",
                        lambda root, **_options: {"schema_version": 1, "workspace_root": str(root)})


def _folder(tmp_path, name: str) -> pathlib.Path:
    folder = tmp_path / "folders" / name
    folder.mkdir(parents=True)
    return folder.resolve()


def _linked_worktree(folder: pathlib.Path) -> pathlib.Path:
    """A worktree whose Git directory only the container's own addresses reach."""
    folder.mkdir()
    (folder / ".git").write_text("gitdir: /work/main/.git/worktrees/app\n", encoding="utf-8")
    return folder


def _admit(folder, data, *, system=REPO):
    from ouroboros.workspace_admission import validate_project_workspace

    return validate_project_workspace(str(folder), system_repo_dir=system, drive_root=data)


def _view(data) -> dict:
    from ouroboros import project_folder

    return project_folder.folder_view(data, "room", repo_dir=REPO)


# --- which Git answers for the folder a task names ---------------------------------------------------------------

def test_the_first_task_of_a_source_project_starts_in_its_mapped_worktree(
        data, tmp_path, monkeypatch, deploy, container, plain_preflight):
    """``source=`` chooses the room's folder, then hands it on as the task's ``workspace_root``. The task's own
    admission asks the same Git the choice did: the service could not read this worktree at all."""
    import supervisor.workers as workers
    from ouroboros.projects_registry import create_project, get_project
    from supervisor.events_project_routing import _prepare_promote_source_off_loop

    host = _folder(tmp_path, "work")
    folder = _linked_worktree(host / "app")
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    create_project(data, "room", name="Room")
    published, enqueued = [], []
    monkeypatch.setattr(workers, "get_event_q", lambda: types.SimpleNamespace(put=published.append))
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=data, REPO_DIR=REPO, enqueue_task=enqueued.append, persist_queue_snapshot=lambda **_options: True,
        load_state=lambda: {"owner_chat_id": 1}, send_with_budget=lambda *_args, **_options: None)

    _prepare_promote_source_off_loop({"type": "promote_chat_to_task", "task_id": "first", "objective": "Do the work",
                                      "project_id": "room", "chat_id": 1, "source": str(folder)}, ctx)
    [chosen] = published
    assert (chosen["_source_error"], chosen["workspace_root"]) == ("", str(folder))
    container.calls.clear()  # what follows is the task's own admission
    outcome = workers.promote_chat_to_task(chosen, ctx)

    assert outcome["status"] == "scheduled", outcome
    [task] = enqueued
    assert task["workspace_root"] == get_project(data, "room")["working_dir"] == str(folder)
    assert task["metadata"]["resource_intent"] == {"kind": "explicit_resource", "root": str(folder)}
    assert (GIT_PROBE, str(folder)) in container.calls


@pytest.mark.parametrize("now", ["worktree", "gone", "link", "blank"])
def test_a_due_followup_checks_the_rooms_folder_as_the_project_does(
        scheduler, tmp_path, deploy, container, plain_preflight, now):
    """That task's follow-up carries the folder by value. When it is due, an absent folder starts it at the same
    address, while a link the work left there is held: it is neither the folder nor its absence."""
    from ouroboros.consciousness_authority import work_kind
    from ouroboros.projects_registry import create_project

    host = _folder(tmp_path, "work")
    folder = _linked_worktree(host / "app")
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    create_project(scheduler.root, "room", name="Room", working_dir=str(folder))
    meta = {"resource_intent": {"kind": "explicit_resource", "root": "  " if now == "blank" else str(folder)}}
    scheduler.queue.upsert_scheduled_task(
        {"id": "later", "name": "Follow-up", "enabled": True, "source": "task_followup",
         "trigger": {"type": "once", "run_at": "2000-01-01T00:00:00+00:00"},
         "task": {"type": "task", "text": "Continue the work", "chat_id": 42, "project_id": "room", "metadata": meta}},
        writer_kind=work_kind(meta), writer_metadata=meta,
        host_followup={"followup_relation": {"kind": "independent"},
                       "followup_origin": {"task_id": "", "root_task_id": ""}})
    if now in ("gone", "link"):
        (folder / ".git").unlink()
        folder.rmdir()
    if now == "link":
        folder.symlink_to(host / "moved-away")

    scheduler.queue.check_scheduled_tasks()

    [row] = scheduler.queue.list_scheduled_tasks(scheduler.root)["tasks"]
    if now in ("link", "blank"):
        assert scheduler.pending == [] and row["hold"]["reason"] == "workspace_unusable"
        return
    [task] = scheduler.pending
    assert task["workspace_root"] == str(folder)
    assert ("workspace_availability" in task["metadata"]) == (now == "gone")
    assert now == "gone" or (GIT_PROBE, str(folder)) in container.calls


@pytest.mark.parametrize("room", ["rebound", "alias"])
def test_a_due_followup_keeps_the_projects_check_when_its_room_names_the_folder_otherwise(
        scheduler, tmp_path, deploy, container, plain_preflight, room):
    """By the time a follow-up is due its room may hold another folder, or name this one by the administrator's alias
    while the task recorded the deployment's own spelling. The recorded folder still answers only to the Git where its
    work runs."""
    from ouroboros.consciousness_authority import work_kind
    from ouroboros.projects_registry import create_project, update_project

    host = _folder(tmp_path, "work")
    alias = host.with_name("alias")
    alias.symlink_to(host)
    folder = _linked_worktree(host / "app")
    (host / "next").mkdir()
    deploy((alias if room == "alias" else host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    create_project(scheduler.root, "room", name="Room",
                   working_dir=str(alias / "app" if room == "alias" else folder))
    meta = {"resource_intent": {"kind": "explicit_resource", "root": str(folder)}}
    scheduler.queue.upsert_scheduled_task(
        {"id": "later", "name": "Follow-up", "enabled": True, "source": "task_followup",
         "trigger": {"type": "once", "run_at": "2000-01-01T00:00:00+00:00"},
         "task": {"type": "task", "text": "Continue the work", "chat_id": 42, "project_id": "room", "metadata": meta}},
        writer_kind=work_kind(meta), writer_metadata=meta,
        host_followup={"followup_relation": {"kind": "independent"},
                       "followup_origin": {"task_id": "", "root_task_id": ""}})
    if room == "rebound":
        update_project(scheduler.root, "room", working_dir=str(host / "next"))

    scheduler.queue.check_scheduled_tasks()

    [task] = scheduler.pending
    assert task["workspace_root"] == str(folder)
    assert (GIT_PROBE, str(folder)) in container.calls


def test_only_the_rooms_recorded_folder_takes_the_projects_check(tmp_path, monkeypatch):
    """Outside the deployment's mappings any other folder a start names is that task's own and keeps the one-off check.
    A mapped one keeps the Project's check wherever it is named (the follow-up above)."""
    from ouroboros import workspace_admission

    own, other = str(tmp_path / "app"), str(tmp_path / "other")
    basis = {"project_id": "room", "project": {"id": "room", "working_dir": own}, "frozen": True}
    project, one_off, checked = "validate_project_workspace", "validate_workspace_root", []
    for check in (project, one_off):
        monkeypatch.setattr(workspace_admission, check,
                            lambda value, *, check=check, **_roots: checked.append(check) or value)

    for explicit, admission, check in (
        (own, basis, project),
        ("", basis, project),  # the room's default
        (other, basis, one_off),
        (f"{own}/.", basis, one_off),  # another spelling is not the recorded folder
        (own, None, one_off),  # a task of no room
        (own, {**basis, "project": {"id": "room", "working_dir": ""}}, one_off),
        (own, {**basis, "project_id": "hall"}, one_off),
        (own, {**basis, "legacy_basis": True}, one_off),
    ):
        answer = workspace_admission.resolve_room_workspace(
            drive_root=tmp_path, system_repo_dir=REPO, project_id="room", explicit_workspace=explicit,
            project_admission=admission)
        assert (answer, checked) == ((explicit or own, ""), [check]), (explicit, admission)
        checked.clear()


def test_a_tasks_own_unmapped_repository_keeps_the_services_git(data, tmp_path, deploy, container):
    from ouroboros.workspace_admission import resolve_room_workspace

    deploy((_folder(tmp_path, "work"), "/work"))
    own = git_repository(tmp_path / "folders" / "own", unborn=True).resolve()
    (own / "src").mkdir()
    admit = functools.partial(resolve_room_workspace, drive_root=data, system_repo_dir=REPO, project_id="")

    assert admit(explicit_workspace=str(own)) == (str(own), "")
    root, error = admit(explicit_workspace=str(own / "src"))
    assert root == "" and "must be the git worktree root" in error
    assert container.calls == []


# --- what the service may say of a mapped folder -----------------------------------------------------------------

@pytest.mark.parametrize("now,state,gap", [
    ("whole", "usable", ""),
    ("gone", "missing", "missing"),
    ("parent gone", "missing", "missing"),
    ("file", "unusable", "not a directory"),
    ("link", "unusable", "not a directory"),
    ("dangling link", "unusable", "not a directory"),
    ("link to itself", "unusable", "not a directory"),
    ("link above", "unusable", "cannot be examined"),
    ("file above", "unusable", "cannot be examined"),
    ("unreadable", "unusable", "cannot be examined: PermissionError"),
])
def test_only_an_absent_mapped_folder_is_missing(data, tmp_path, monkeypatch, deploy, container, now, state, gap):
    """The Project's folder view, a kept address and the direct room answer from one held look. Whatever stands at the
    path, or keeps it from being examined, is unusable: the service neither follows it nor calls it gone."""
    from ouroboros import work_domain
    from ouroboros.projects_registry import create_project
    from ouroboros.workspace_admission import room_chat_lens_dir, unavailable_workspace_address

    host = _folder(tmp_path, "work")
    folder, whole = host / "team" / "app", host / "whole"
    folder.mkdir(parents=True)
    whole.mkdir()
    deploy((host, "/work"))
    create_project(data, "room", name="Room", working_dir=str(folder))
    if now == "unreadable":
        lstat = work_domain.lstat

        def refused(path, **options):
            if pathlib.Path(path) == folder:
                raise PermissionError(errno.EACCES, "Permission denied", str(path))
            return lstat(path, **options)

        monkeypatch.setattr(work_domain, "lstat", refused)
    elif now != "whole":
        folder.rmdir()
        if now in ("parent gone", "link above", "file above"):
            folder.parent.rmdir()
        if now == "link above":
            folder.parent.symlink_to(whole)  # a whole folder that holds no "app"
        elif now == "file above":
            folder.parent.write_text("Notes\n", encoding="utf-8")
        elif now == "file":
            folder.write_text("Notes\n", encoding="utf-8")
        elif now in ("link", "dangling link", "link to itself"):
            folder.symlink_to({"link": whole, "dangling link": host / "moved-away", "link to itself": folder}[now])

    assert _view(data)["state"] == state
    kept = unavailable_workspace_address(str(folder), system_repo_dir=REPO, drive_root=data)
    assert kept == (str(folder) if state == "missing" else "")
    address, note = room_chat_lens_dir(data, "room")
    assert address == str(folder)  # a direct room never falls back to another folder
    assert f"is unusable ({gap}" in note if gap else note == ""


@pytest.mark.skipif(os.name == "nt", reason="creating symlinks may require administrator rights")
def test_a_dangling_local_link_is_unusable_not_a_missing_folder(data, tmp_path):
    from ouroboros.workspace_admission import unavailable_workspace_address

    path = tmp_path / "link"
    path.symlink_to(tmp_path / "gone")
    assert unavailable_workspace_address(path, system_repo_dir=REPO, drive_root=data) == ""


def test_a_configured_alias_answers_as_the_folder_it_names(data, tmp_path, deploy, container):
    """The administrator may spell a mapping through a link. A room recorded by that spelling is admitted, missing or
    unusable as its one folder, while a link below the mapping stays the work's; the record keeps its words."""
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.workspace_admission import (
        resolve_room_workspace, room_chat_lens_dir, unavailable_workspace_address,
    )

    real = _folder(tmp_path, "real")
    alias = real.with_name("alias")
    alias.symlink_to(real)
    (real / "app").mkdir()
    deploy((alias, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    named, folder = str(alias / "app"), str(real / "app")
    create_project(data, "room", name="Room", working_dir=named)
    roots = {"system_repo_dir": REPO, "drive_root": data}

    assert resolve_room_workspace(project_id="room", **roots) == (folder, "")
    assert container.calls == [(GIT_PROBE, folder)]
    assert _view(data)["state"] == "usable" and room_chat_lens_dir(data, "room") == (folder, "")

    (real / "app").rmdir()
    assert _view(data)["state"] == "missing" and unavailable_workspace_address(named, **roots) == folder

    (real / "app").symlink_to(real)
    assert _view(data)["state"] == "unusable" and unavailable_workspace_address(named, **roots) == ""
    assert get_project(data, "room")["working_dir"] == named


def test_an_older_room_named_through_a_link_of_the_services_own_answers_as_its_mapped_folder(
        data, tmp_path, deploy, container):
    """A row saved before mapped folders were checked may reach its folder through a link the service's side made,
    outside every mapping. It is admitted, missing or unusable as that one mapped folder, a link the work left there
    stays the work's, and the record keeps its words."""
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.workspace_admission import (
        resolve_room_workspace, room_chat_lens_dir, unavailable_workspace_address,
    )

    host = _folder(tmp_path, "work")
    door = tmp_path / "door"
    door.symlink_to(host)
    (host / "app").mkdir()
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    named, folder = str(door / "app"), str(host / "app")
    create_project(data, "room", name="Room", working_dir=named)
    roots = {"system_repo_dir": REPO, "drive_root": data}

    assert resolve_room_workspace(project_id="room", **roots) == (folder, "")
    assert container.calls == [(GIT_PROBE, folder)]
    assert _view(data)["state"] == "usable" and room_chat_lens_dir(data, "room") == (folder, "")

    (host / "app").rmdir()
    assert _view(data)["state"] == "missing" and unavailable_workspace_address(named, **roots) == folder

    (host / "app").symlink_to(host)
    assert _view(data)["state"] == "unusable" and unavailable_workspace_address(named, **roots) == ""
    assert get_project(data, "room")["working_dir"] == named


@pytest.mark.parametrize("now", ["whole", "gone", "link"])
def test_a_direct_rooms_tools_use_its_mapped_folder_by_its_spelling(data, tmp_path, monkeypatch, deploy, now):
    """A direct room's tools reach its mapped folder as the deployment spells it, and the service resolves nothing
    there. An absent folder stays their target; a link the work left in its place refuses with the turn's note and
    never leads them to the folder it points at."""
    from ouroboros import work_domain
    from ouroboros.projects_registry import create_project
    from ouroboros.tool_access_roots import project_room_lens_dir
    from ouroboros.tools.registry import ToolContext
    from ouroboros.workspace_admission import room_chat_lens_dir

    host, elsewhere = _folder(tmp_path, "work"), _folder(tmp_path, "elsewhere")
    folder = host / "app"
    folder.mkdir()
    deploy((host, "/work"))
    create_project(data, "room", name="Room", working_dir=str(folder))
    if now != "whole":
        folder.rmdir()
    if now == "link":
        folder.symlink_to(elsewhere)
    address, note = room_chat_lens_dir(data, "room")
    meta = {"_project_room_dir": address, **({"_project_room_note": note} if note else {})}
    ctx = ToolContext(repo_dir=REPO, drive_root=data, system_repo_dir=REPO, task_metadata=meta, task_id="t-room",
                      is_direct_chat=True)
    assert work_domain.managed()  # reading the policy resolves the administrator's own folders, once
    resolve = pathlib.Path.resolve

    def guarded(path, *args, **kwargs):
        if work_domain.is_work(path):
            pytest.fail(f"the service resolved the work path {path}")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "resolve", guarded)
    if now == "link":
        with pytest.raises(ValueError, match=r"is unusable \(not a directory\)"):
            ctx.active_repo_dir()
    else:
        assert ctx.active_repo_dir() == project_room_lens_dir(ctx) == folder


def test_overlap_reads_a_work_folder_by_its_spelling(data, tmp_path, monkeypatch, deploy, container):
    """The work may point a link at the service's own folders. Comparing paths never walks through it, so the folder is
    refused for what it is; a link of the service's own is followed as before."""
    from ouroboros import work_domain
    from ouroboros.workspace_admission import (
        WorkspaceRootError, folders_overlap, protected_overlap, workspace_repair_hint,
    )

    host, system = _folder(tmp_path, "work"), _folder(tmp_path, "system")
    app, lure, door = host / "app", host / "lure", tmp_path / "door"
    app.mkdir()
    (system / "src").mkdir()
    lure.symlink_to(system)
    door.symlink_to(system)
    deploy((host, "/work"))
    for named, cause in ((lure, "is not a directory"), (lure / "src", "is not an available mapped directory")):
        with pytest.raises(WorkspaceRootError, match=cause):
            _admit(named, data, system=system)
    assert container.calls == []

    assert work_domain.managed()  # reading the policy resolves the administrator's own folders, once
    resolve = pathlib.Path.resolve

    def guarded(path, *args, **kwargs):
        if work_domain.is_work(path):
            pytest.fail(f"the service resolved the work path {path}")
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "resolve", guarded)
    for folder, target, side in (
        (app, host, "inside"), (host, app, "around"), (app, app, "inside"),
        (host / "APP" / "src", app, "inside"),  # case-folded, as tool access compares
        (app, host / "application", ""),
        (lure, system, ""), (lure / "src", system, ""), (system, lure, ""),
        (door / "src", system, "inside"), (system.parent, door, "around"),
    ):
        assert folders_overlap(folder, target) == side, (folder, target)
    assert protected_overlap(lure / "src", system_repo_dir=system, drive_root=data) == ""
    assert protected_overlap(door, system_repo_dir=system, drive_root=data) == "Ouroboros system repo"
    hint = workspace_repair_hint(ws_error="refused", explicit_workspace=str(lure / "src"), system_repo_dir=system)
    assert "re-promote it against the project folder" in hint


def test_the_kept_spelling_of_a_work_folder_comes_from_a_held_descriptor(tmp_path, monkeypatch, deploy):
    """macOS names the folder an open reached. A work folder is opened by a descent that stops at the work's links,
    so a name below one keeps its spelling from the last real folder above it."""
    from ouroboros import platform_darwin_abi
    from ouroboros.workspace_admission import kept_path

    host = _folder(tmp_path, "work")
    (host / "App").mkdir()
    (host / "lure").symlink_to(tmp_path)
    deploy((host, "/work"))
    asked = []

    def spelled(path, *, directory_fd=None):
        asked.append((path, directory_fd is not None))
        return path

    monkeypatch.setattr(platform_darwin_abi, "IS_DARWIN", True)
    monkeypatch.setattr(platform_darwin_abi, "kept_spelling", spelled)
    for path in (host / "App" / "later", host / "lure" / "later", tmp_path):
        assert kept_path(path) == path
    assert asked == [(str(host / "App"), True), (str(host), True), (str(tmp_path), False)]


# --- what a probe's answer means ---------------------------------------------------------------------------------

@pytest.mark.parametrize("marked,message,admitted", [
    ("", STOPPED_AT_MIDDLE, True),
    ("middle", STOPPED_AT_MIDDLE, True),
    ("outer", STOPPED_AT_MIDDLE, True),
    ("inner", STOPPED_AT_MIDDLE, False),
    ("folder", STOPPED_AT_MIDDLE, False),
    ("middle", NO_REPOSITORY, False),
    ("outer", NO_REPOSITORY, False),
    ("middle", STOPPED_AT_MIDDLE.splitlines(keepends=True)[0], False),
    ("middle", STOPPED_AT_MIDDLE + b"warning: more\n", False),
], ids=["no marker", "at the boundary", "beyond it", "before it", "broken folder", "searched parent",
        "searched to the top", "cut message", "longer message"])
def test_a_marker_git_never_searched_leaves_a_plain_mapped_folder(
        data, tmp_path, deploy, container, marked, message, admitted):
    """Three mounts, one inside another. A ``.git`` in the folder Git names as another filesystem, or above it, belongs
    to a tree Git did not examine; one it did pass is broken metadata. Only Git's whole message names that folder."""
    from ouroboros.workspace_admission import WorkspaceRootError

    places = {name: _folder(tmp_path, name) for name in ("outer", "middle", "inner")}
    folder = places["folder"] = places["inner"] / "app"
    folder.mkdir()
    deploy((places["outer"], "/work"), (places["middle"], "/work/a"), (places["inner"], "/work/a/b"))
    container.git = (128, b"", message)
    if marked:
        (places[marked] / ".git").mkdir()

    if admitted:
        assert _admit(folder, data) == folder
    else:
        with pytest.raises(WorkspaceRootError, match="Git worktree could not be resolved"):
            _admit(folder, data)


@pytest.mark.parametrize("probe", ["git", "path"])
@pytest.mark.parametrize("refusal", ["stopped", "unmapped"])
def test_a_probe_that_never_started_refuses_the_folder(data, tmp_path, deploy, container, probe, refusal):
    """Stop or a lost mapping closes either probe before anything runs: the folder is refused in admission's own words,
    so the room's start and its folder view both say why, and the service's Git is not asked instead."""
    from ouroboros.projects_registry import create_project
    from ouroboros.tools.shell_process import CommandAdmissionClosed
    from ouroboros.work_domain import WorkDomainRefused
    from ouroboros.workspace_admission import WorkspaceRootError, resolve_room_workspace

    host = _folder(tmp_path, "work")
    folder = host / "app"
    folder.mkdir()
    deploy((host, "/work"))
    create_project(data, "room", name="Room", working_dir=str(folder))
    container.git = (127, b"", b"env: git: No such file or directory\n")
    setattr(container, probe, {"stopped": CommandAdmissionClosed("Stop closed this command before it started"),
                               "unmapped": WorkDomainRefused("the folder is not mapped; nothing was started")}[refusal])

    with pytest.raises(WorkspaceRootError, match="Git probe did not start: "):
        _admit(folder, data)
    root, error = resolve_room_workspace(drive_root=data, system_repo_dir=REPO, project_id="room")
    assert root == "" and error.startswith("project 'room' working_dir is unusable: ") and "did not start" in error
    view = _view(data)
    assert view["state"] == "unusable" and "did not start" in view["reason"]


@pytest.mark.parametrize("probe", ["git", "path"])
@pytest.mark.parametrize("marks", [{}, {"process_not_started": False}], ids=["unmarked", "may have started"])
def test_a_probe_that_may_have_run_keeps_its_own_failure(data, tmp_path, deploy, container, probe, marks):
    host = _folder(tmp_path, "work")
    (host / "app").mkdir()
    deploy((host, "/work"))
    failure = RuntimeError("the executor broke off")
    vars(failure).update(marks)
    container.git = (127, b"", b"env: git: No such file or directory\n")
    setattr(container, probe, failure)

    with pytest.raises(RuntimeError) as caught:
        _admit(host / "app", data)
    assert caught.value is failure


@pytest.mark.parametrize("probe", ["git", "path"])
def test_a_probe_whose_exit_is_unconfirmed_says_so(data, tmp_path, monkeypatch, deploy, container, probe):
    """The container may not confirm that a probe ended: Git may have run there and may still. Admission keeps that
    answer whole, never a Git that could not start or a folder it could not check."""
    from ouroboros import work_domain

    host = _folder(tmp_path, "work")
    (host / "app").mkdir()
    deploy((host, "/work"))
    container.git = (127, b"", b"env: git: No such file or directory\n")
    answer = work_domain.run_in_work

    def unconfirmed(argv, **options):
        result = answer(argv, **options)
        result.backend_settled = argv[0] != {"git": "env", "path": "sh"}[probe]
        return result

    monkeypatch.setattr(work_domain, "run_in_work", unconfirmed)
    with pytest.raises(work_domain.WorkDomainUnsettled, match="custody stays open"):
        _admit(host / "app", data)


# --- the service's own Git ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("name", ["donn\u00e9es", "\u041f\u0440\u043e\u0435\u043a\u0442 \u0401"], ids=["latin", "cyrillic"])
def test_a_local_worktree_path_is_read_as_utf8_whatever_the_code_page(data, tmp_path, monkeypatch, name):
    """Git for Windows prints paths in UTF-8, while text mode without an encoding reads the machine's code page."""
    from ouroboros.workspace_admission import WorkspaceRootError, validate_workspace_root

    repo = git_repository(tmp_path / "folders" / name, unborn=True).resolve()
    (repo / "src").mkdir()
    run = subprocess.run

    def on_cp1252(argv, *args, **kwargs):
        if kwargs.get("text") and not kwargs.get("encoding"):
            kwargs["encoding"] = "cp1252"
        return run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", on_cp1252)
    admit = functools.partial(validate_workspace_root, system_repo_dir=REPO, drive_root=data)
    assert admit(str(repo)) == repo
    with pytest.raises(WorkspaceRootError, match="must be the git worktree root"):
        admit(str(repo / "src"))


@pytest.mark.skipif(os.name == "nt", reason="Windows names are Unicode")
def test_a_worktree_whose_name_is_not_utf8_stays_refused(data, tmp_path):
    """The replaced characters may even spell another folder: they never stand for this one."""
    from ouroboros.workspace_admission import WorkspaceRootError, validate_workspace_root

    folder = tmp_path / "folders" / os.fsdecode(b"caf\xe9")
    try:
        folder.mkdir(parents=True)
    except OSError:
        pytest.skip("this volume keeps only UTF-8 names")
    folder.rmdir()
    git_repository(folder, unborn=True)
    folder.with_name("caf\ufffd").mkdir()
    with pytest.raises(WorkspaceRootError, match="must be the git worktree root"):
        validate_workspace_root(str(folder), system_repo_dir=REPO, drive_root=data)
