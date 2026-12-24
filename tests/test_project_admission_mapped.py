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


def _git_exit_unconfirmed(monkeypatch) -> None:
    """The container answers the Git probe but does not confirm that it ended."""
    from ouroboros import work_domain

    answer = work_domain.run_in_work

    def unconfirmed(argv, **options):
        result = answer(argv, **options)
        result.backend_settled = argv[0] != "env"
        return result

    monkeypatch.setattr(work_domain, "run_in_work", unconfirmed)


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


@pytest.mark.parametrize("now", ["worktree", "gone", "link", "blank", "unconfirmed"])
def test_a_due_followup_checks_the_rooms_folder_as_the_project_does(
        scheduler, tmp_path, monkeypatch, deploy, container, plain_preflight, now):
    """That task's follow-up carries the folder by value. When it is due, an absent folder starts it at the same
    address, while a link the work left there is held: it is neither the folder nor its absence. So is a check whose
    Git the container did not confirm ended, which says so."""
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
    if now == "unconfirmed":
        _git_exit_unconfirmed(monkeypatch)

    scheduler.queue.check_scheduled_tasks()

    [row] = scheduler.queue.list_scheduled_tasks(scheduler.root)["tasks"]
    if now in ("link", "blank", "unconfirmed"):
        assert scheduler.pending == [] and row["hold"]["reason"] == "workspace_unusable"
        detail = row["hold"]["detail"]
        assert now != "unconfirmed" or "could not be checked: " in detail and "custody stays open" in detail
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


def test_every_reader_asks_the_git_where_a_mapped_folder_works(data, tmp_path, deploy, container):
    """One folder, one domain, whichever surface names it: the owner's picker, the Project's record, an explicit
    ``workspace_root`` of a start in no room or in a room that names another folder now, the API's, a child's copy
    source. The service could not read this worktree at all, so each asks the container's Git, once."""
    from ouroboros.gateway.tasks import _resolve_workspace_root
    from ouroboros.projects_registry import create_project
    from ouroboros.workspace_admission import (
        resolve_room_workspace, validate_project_workspace, validate_workspace_root,
    )
    from supervisor.events_subagent_admission import _validate_external_workspace

    host = _folder(tmp_path, "work")
    folder = _linked_worktree(host / "app")
    (host / "next").mkdir()
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    create_project(data, "room", name="Room", working_dir=str(host / "next"))
    roots = {"system_repo_dir": REPO, "drive_root": data}
    child = types.SimpleNamespace(REPO_DIR=REPO, DRIVE_ROOT=data)
    readers = {
        "owner's picker": lambda path: validate_project_workspace(path, owner_picker=True, **roots),
        "Project's record": lambda path: validate_project_workspace(path, **roots),
        "explicit": lambda path: validate_workspace_root(path, **roots),
        "start in no room": lambda path: resolve_room_workspace(project_id="", explicit_workspace=path, **roots),
        "start in a room": lambda path: resolve_room_workspace(project_id="room", explicit_workspace=path, **roots),
        "API": lambda path: _resolve_workspace_root(path, **roots),
        "child's copy source": lambda path: _validate_external_workspace(
            child, path, own_task_drive=str(data / "task"), operation="copy"),
    }
    expected = {"start in no room": (str(folder), ""), "start in a room": (str(folder), ""),
                "child's copy source": ""}

    for name, read in readers.items():
        container.calls.clear()
        assert read(str(folder)) == expected.get(name, folder), name
        assert container.calls == [(GIT_PROBE, str(folder))], name


def test_a_tasks_own_unmapped_repository_keeps_the_services_git(data, tmp_path, deploy, container):
    """Outside the deployment's mappings a folder a start names is that task's own, checked by the service's Git. Only
    the owner's picker refuses it: a Project's folder is chosen among the mapped ones."""
    from ouroboros.workspace_admission import WorkspaceRootError, resolve_room_workspace, validate_project_workspace

    deploy((_folder(tmp_path, "work"), "/work"))
    own = git_repository(tmp_path / "folders" / "own", unborn=True).resolve()
    (own / "src").mkdir()
    admit = functools.partial(resolve_room_workspace, drive_root=data, system_repo_dir=REPO, project_id="")

    assert admit(explicit_workspace=str(own)) == (str(own), "")
    root, error = admit(explicit_workspace=str(own / "src"))
    assert root == "" and "must be the git worktree root" in error
    assert validate_project_workspace(str(own), system_repo_dir=REPO, drive_root=data) == own
    with pytest.raises(WorkspaceRootError, match="outside the deployment's mapped work folders"):
        validate_project_workspace(str(own), system_repo_dir=REPO, drive_root=data, owner_picker=True)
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


@pytest.mark.parametrize("outcome", ["owned", "different_head", "unconfirmed_exit", "kept"])
@pytest.mark.parametrize("alias_in", ["root", "resource"])
def test_genesis_disposal_uses_the_mapped_git_and_the_exact_keep(data, tmp_path, monkeypatch, deploy, outcome, alias_in):
    import shutil

    from ouroboros import work_domain
    from ouroboros.task_results import write_task_result
    from supervisor.workspace_preparation import _dispose_resource

    host = _folder(tmp_path, "real")
    alias = host.with_name("alias")
    alias.symlink_to(host, target_is_directory=True)
    target = host / "seed"
    (target / ".git").mkdir(parents=True)
    deploy((alias, "/work"))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(alias if alias_in == "root" else host))
    resource_path = alias / "seed" if alias_in == "resource" else target
    task_id, basis = "child1", "a" * 40
    calls = []

    def execute(argv, *, cwd=None, timeout_sec=None, **_options):
        calls.append(list(argv))
        if argv[0] == "git":
            assert argv[1:] == ["--git-dir=.git", "rev-parse", "HEAD"]
            assert pathlib.Path(cwd) == target and 0 < timeout_sec <= 5
            head = "b" * 40 if outcome == "different_head" else basis
            result = subprocess.CompletedProcess(argv, 0, head.encode() + b"\n", b"")
            result.backend_settled = outcome != "unconfirmed_exit"
            result.cli_settled = True
            return result
        assert argv == ["rm", "-rf", "--", "/work/seed"]
        shutil.rmtree(target)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(work_domain, "run_in_work", execute)
    if outcome == "kept":
        write_task_result(data, task_id, "completed", owner_keep={"at": "2026-01-01T00:00:00+00:00"})
    expected = {"owned": "removed", "different_head": "retained_not_owned",
                "unconfirmed_exit": "retained_remove_failed", "kept": "retained_remove_failed"}[outcome]
    resource = {"surface": "genesis", "path": str(resource_path), "base_sha": basis}
    assert _dispose_resource(task_id, resource, data_dir=data) == expected
    assert [argv[0] for argv in calls] == (["git", "rm"] if outcome == "owned" else ["git"])
    assert target.exists() == (outcome != "owned")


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


@pytest.mark.parametrize("alias_kind", ["policy", "service"])
def test_automatic_allocation_reserves_a_moved_mapped_project_by_its_old_alias(
        data, tmp_path, deploy, alias_kind):
    from ouroboros import projects_registry as registry
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.project_sources import project_allocation_root
    from ouroboros.project_volume import registered_project_children

    host = _folder(tmp_path, "work")
    door = host.with_name("alias")
    door.symlink_to(host)
    former = host / "app"
    former.mkdir()
    (former / "draft.txt").write_text("keep", encoding="utf-8")
    deploy((door if alias_kind == "policy" else host, "/work"))
    registry.create_project(data, "room", name="App", working_dir=str(door / "app"))
    registry.update_project(data, "room", name="Orchard")
    saved = registry.get_project(data, "room")
    moved = former.rename(tmp_path / "moved")

    root = project_allocation_root(door)
    assert root == host
    reserved = registered_project_children(root, drive_root=data, mapped=True)
    assert reserved("app")
    assert not reserved("app_1") and not reserved("App")  # exact spelling in the mapped namespace
    with pytest.raises(WorkRootUnavailable, match="registered project folder"):
        registered_project_children(root / "app" / "new-projects", drive_root=data, mapped=True)
    assert not former.exists() and (moved / "draft.txt").read_text(encoding="utf-8") == "keep"
    assert registry.get_project(data, "room") == saved


def test_mapped_reservation_shares_service_prefix_reads_without_following_work_links(
        data, tmp_path, monkeypatch, deploy):
    from ouroboros import project_admission, work_domain
    from ouroboros.project_volume import registered_project_children

    host = _folder(tmp_path, "work")
    root, work_link = host / "projects", host / "work-link"
    work_link.symlink_to(root)
    door, deep_door, absent = (host.with_name(name) for name in ("door", "deep-door", "absent"))
    door.symlink_to(host)
    deep_door.symlink_to(work_link)
    deploy((host, "/work"))
    assert work_domain.managed()  # pin the deployment before counting reservation reads
    rows = [door / "projects" / name for name in ("alpha", "beta")]
    rows += [door / "work-link" / "other", deep_door / "other"]
    rows += [parent / str(i) / "alpha" for parent in (host / "sibling", absent) for i in range(100)]
    reads, probes = [], []

    def reservations(drive):
        reads.append(drive)
        return [{"working_dir": str(path)} for path in rows]

    original = pathlib.Path.lstat

    def lstat(path):
        probes.append(path)
        return original(path)

    with monkeypatch.context() as patch:
        patch.setattr(project_admission, "reserved_rooms", reservations)
        patch.setattr(pathlib.Path, "lstat", lstat)
        reserved = registered_project_children(root, drive_root=data, mapped=True)
    assert reserved("alpha") and reserved("beta")
    assert not reserved("other")
    assert reads == [data]
    assert probes.count(door) == probes.count(absent) == 1
    assert len(probes) == len(set(probes)) and not any(path.is_relative_to(host) for path in probes)


@pytest.mark.parametrize("prefix", ["missing", "file"])
def test_service_alias_keeps_its_mapped_address_after_a_prefix_before_parent_traversal_disappears(
        data, tmp_path, monkeypatch, deploy, container, prefix):
    from ouroboros import projects_registry as registry
    from ouroboros.project_volume import registered_project_children
    from ouroboros.workspace_admission import (
        resolve_room_workspace, room_chat_lens_dir, unavailable_workspace_address,
    )

    host, cache = _folder(tmp_path, "work"), _folder(tmp_path, "cache")
    former = host / "projects" / "other"
    former.mkdir(parents=True)
    (former / "draft.txt").write_text("keep", encoding="utf-8")
    door = host.with_name("door")
    door.symlink_to("cache/../work/projects")
    deploy((host, "/work"))
    named = door / "other"
    registry.create_project(data, "room", name="Other", working_dir=str(named))
    registry.update_project(data, "room", name="Orchard")
    moved = former.rename(host / "moved")
    cache.rmdir()
    if prefix == "file":
        cache.write_text("no longer a directory", encoding="utf-8")

    resolve = pathlib.Path.resolve

    def guarded(path, *args, **kwargs):
        assert path != named, "the service tried to resolve the saved work alias"
        return resolve(path, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "resolve", guarded)
    reserved = registered_project_children(former.parent, drive_root=data, mapped=True)
    assert reserved("other") and not reserved("other_1")
    replacement = former.with_name("other_1")
    replacement.mkdir()
    registry.create_project(data, "replacement", name="Other", working_dir=str(replacement))
    container.git = (0, b"false\n/work/projects/other_1\n", b"")
    roots = {"system_repo_dir": REPO, "drive_root": data}
    assert resolve_room_workspace(project_id="replacement", **roots) == (str(replacement), "")
    resolved, error = resolve_room_workspace(project_id="room", **roots)
    assert not resolved and "not an available mapped directory" in error
    address, note = room_chat_lens_dir(data, "room", system_repo_dir=REPO)
    assert address == str(former) and note
    assert unavailable_workspace_address(named, **roots) == str(former)
    assert container.calls == [(GIT_PROBE, str(replacement))]
    assert registry.get_project(data, "room")["working_dir"] == str(named)
    assert not former.exists() and (moved / "draft.txt").read_text(encoding="utf-8") == "keep"


@pytest.mark.parametrize(("parent_traversal", "repair"), [(False, ""), (True, "clear"), (True, "choose")])
def test_old_service_alias_cannot_admit_a_replacement_project_through_a_work_link(
        data, tmp_path, deploy, container, parent_traversal, repair):
    from ouroboros import project_folder, projects_registry as registry
    from ouroboros.project_volume import registered_project_children
    from ouroboros.workspace_admission import resolve_room_workspace, room_chat_lens_dir

    host = _folder(tmp_path, "work")
    former = host / "projects" / "other"
    former.mkdir(parents=True)
    (former / "draft.txt").write_text("keep", encoding="utf-8")
    work_link = host / "work-link"
    target = former.parent
    work_link.symlink_to(target.relative_to(host))
    door = host.with_name("deep-door")
    link = work_link.relative_to(door.parent)
    door.symlink_to(link)
    deploy((host, "/work"))
    named = str(door / "other")
    registry.create_project(data, "room", name="Other", working_dir=named)
    registry.update_project(data, "room", name="Orchard")
    if parent_traversal:
        seed = target / "seed"
        seed.mkdir()
        work_link.unlink()
        work_link.symlink_to(seed.relative_to(host))
        door.unlink()
        door.symlink_to(link / "..")
    moved = former.rename(host / "moved")
    assert not registered_project_children(former.parent, drive_root=data, mapped=True)("other")
    former.mkdir()
    registry.create_project(data, "replacement", name="Other", working_dir=str(former))
    container.git = (0, b"false\n/work/projects/other\n", b"")
    roots = {"system_repo_dir": REPO, "drive_root": data}

    assert resolve_room_workspace(project_id="replacement", **roots) == (str(former), "")
    resolved, error = resolve_room_workspace(project_id="room", **roots)
    assert not resolved and error
    address, note = room_chat_lens_dir(data, "room", system_repo_dir=REPO)
    assert address == ("" if parent_traversal else str(work_link / "other")) and note
    assert container.calls == [(GIT_PROBE, str(former))]
    assert registry.get_project(data, "room")["working_dir"] == named
    assert (moved / "draft.txt").read_text(encoding="utf-8") == "keep"
    if repair:
        view = _view(data)
        assert view["state"] == "unusable" and "parent traversal" in view["reason"]
        assert view["actions"] == ["clear", "choose"]
        container.git = (0, b"false\n/work/moved\n", b"")
        outcome = project_folder.change_folder(
            data, "room", action=repair, expected=view["expected"], repo_dir=REPO, actor="owner", path=str(moved),
        )
        assert outcome["status"] == "changed" and outcome["receipt"]["recorded"]
        expected_dir, expected_state = ("", "none") if repair == "clear" else (str(moved), "usable")
        assert (outcome["view"]["folder"], outcome["view"]["state"]) == (expected_dir, expected_state)
        assert registry.get_project(data, "replacement")["working_dir"] == str(former)
        assert (moved / "draft.txt").read_text(encoding="utf-8") == "keep"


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


@pytest.mark.parametrize("marked", [False, True], ids=["plain", "marked above"])
def test_without_git_a_marker_above_is_read_where_the_container_sees_it(data, tmp_path, deploy, container, marked):
    """One host folder mapped at two addresses, and the Project's folder mapped inside the second. Without Git, the
    container would meet the ``.git`` above that folder at ``/src/.git``: the shared folder's own, first spelled
    ``/workspace/.git``. The service reads that one host file: present, it refuses; absent, the plain folder is
    admitted, never refused for the shared folder's second name."""
    from ouroboros.workspace_admission import WorkspaceRootError

    shared, app = _folder(tmp_path, "shared"), _folder(tmp_path, "app")
    deploy((shared, "/workspace"), (shared, "/src"), (app, "/src/app"))
    container.git = (127, b"", b"env: 'git': No such file or directory\n")
    container.path = (0, b"git-missing\n", b"")
    if marked:
        (shared / ".git").mkdir()
        with pytest.raises(WorkspaceRootError, match="Git worktree could not be resolved"):
            _admit(app, data)
    else:
        assert _admit(app, data) == app


@pytest.mark.parametrize("marker_on_actual_ancestor", [False, True], ids=["no marker", "marker found"])
def test_backend_ancestor_is_read_even_if_another_mount_shadows_its_first_spelling(
        data, tmp_path, deploy, container, marker_on_actual_ancestor):
    from ouroboros.workspace_admission import WorkspaceRootError

    shared, cover, app = (_folder(tmp_path, name) for name in ("shared", "cover", "app"))
    ancestor = shared / "sub"
    hidden = ancestor / "app"
    hidden.mkdir(parents=True)
    (cover / "app").mkdir()
    deploy((shared, "/workspace"), (shared, "/src"), (cover, "/workspace/sub"), (app, "/src/sub/app"))
    # Git searched /src/sub, which is shared/sub. The other mount supplies a different directory only under /workspace.
    ((ancestor if marker_on_actual_ancestor else cover) / ".git").mkdir()
    if marker_on_actual_ancestor:
        with pytest.raises(WorkspaceRootError, match="Git worktree could not be resolved"):
            _admit(app, data)
    else:
        assert _admit(app, data) == app
    assert container.calls == [(GIT_PROBE, str(app))]

    # Ancestor lookup does not loosen exact selection of the workspace itself.
    with pytest.raises(WorkspaceRootError, match="shadowed by another mapped work folder"):
        _admit(hidden, data)
    assert container.calls == [(GIT_PROBE, str(app))]


@pytest.mark.parametrize("names,admitted", [(("HEAD", "objects/"), True), (("HEAD", "objects/", "refs/"), False)],
                         ids=["an ordinary folder", "a bare repository"])
def test_without_git_only_a_bare_repositorys_whole_layout_refuses(data, tmp_path, deploy, container, names, admitted):
    """Git takes a folder for a repository only with HEAD, objects/ and refs/. Where the container has no Git, a folder
    of notes called HEAD beside a folder called objects stays an ordinary folder."""
    from ouroboros.workspace_admission import WorkspaceRootError

    host = _folder(tmp_path, "work")
    folder = host / "app"
    folder.mkdir()
    for name in names:
        if name.endswith("/"):
            (folder / name).mkdir()
        else:
            (folder / name).write_text("Notes\n", encoding="utf-8")
    deploy((host, "/work"))
    container.git = (127, b"", b"env: 'git': No such file or directory\n")
    container.path = (0, b"git-missing\n", b"")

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


def test_a_promotion_whose_folder_check_did_not_end_is_refused_with_its_cleanup(
        data, tmp_path, monkeypatch, deploy, container):
    """When the container does not confirm that the room folder's Git check ended, the folder is neither usable nor
    broken: the start is refused as for an unusable folder, handing its cleanup on, and the refusal says the check
    did not end."""
    import supervisor.workers as workers
    from ouroboros.projects_registry import create_project
    from ouroboros.workspace_admission import resolve_room_workspace

    host = _folder(tmp_path, "work")
    folder = _linked_worktree(host / "app")
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    _git_exit_unconfirmed(monkeypatch)
    create_project(data, "room", name="Room", working_dir=str(folder))
    root, error = resolve_room_workspace(drive_root=data, system_repo_dir=REPO, project_id="room")
    assert root == "" and error.startswith("project 'room' working_dir could not be checked: ")
    assert "is unconfirmed; custody stays open" in error
    enqueued = []
    monkeypatch.setattr(workers, "get_event_q", lambda: types.SimpleNamespace(put=lambda _event: None))
    ctx = types.SimpleNamespace(
        DRIVE_ROOT=data, REPO_DIR=REPO, enqueue_task=enqueued.append, persist_queue_snapshot=lambda **_options: True,
        load_state=lambda: {"owner_chat_id": 1}, send_with_budget=lambda *_args, **_options: None)

    outcome = workers.promote_chat_to_task({"type": "promote_chat_to_task", "task_id": "first",
                                            "objective": "Do the work", "project_id": "room", "chat_id": 1}, ctx)

    assert (outcome["status"], outcome["reason"]) == ("needs_manual_target", "workspace_unusable"), outcome
    assert outcome["never_admitted"] is True and "_admission_cleanup_manifest" in outcome
    assert error in outcome["detail"] and enqueued == []


def test_an_api_start_whose_folder_check_did_not_end_answers_503_before_reserving(
        data, tmp_path, monkeypatch, deploy, container):
    """``POST /api/tasks`` checks an explicit mapped folder before it reserves the task. When the container does not
    confirm that Git ended there, the answer is a 503 that says so: nothing was queued or recorded, and the same
    ``task_id`` may be sent again."""
    from starlette.applications import Starlette
    from starlette.routing import Route
    from starlette.testclient import TestClient

    from ouroboros.gateway.tasks import api_tasks_create
    from ouroboros.task_results import load_task_result

    host = _folder(tmp_path, "work")
    folder = _linked_worktree(host / "app")
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app\n", b"")
    _git_exit_unconfirmed(monkeypatch)
    queued = []
    monkeypatch.setattr("supervisor.queue.enqueue_task", queued.append)
    app = Starlette(routes=[Route("/api/tasks", api_tasks_create, methods=["POST"])])
    app.state.drive_root, app.state.repo_dir = data, REPO

    answer = TestClient(app).post("/api/tasks", json={
        "task_id": "mapped-start", "description": "Revise the worktree.", "workspace_root": str(folder)})

    assert answer.status_code == 503, answer.text
    message = answer.json()["error"]
    assert message.startswith("workspace_root could not be checked: ") and "custody stays open" in message
    assert container.calls == [(GIT_PROBE, str(folder))]
    assert queued == [] and load_task_result(data, "mapped-start") is None


# --- the service's own Git ---------------------------------------------------------------------------------------

@pytest.mark.skipif(os.name == "nt", reason="POSIX permits trailing spaces in directory names")
def test_a_local_git_root_with_trailing_space_is_not_its_sibling(data, tmp_path):
    from ouroboros.workspace_admission import WorkspaceRootError
    from tests._workspace_git import git

    outer = git_repository(tmp_path.resolve() / "outer", unborn=True)
    selected, effective = outer / "app", outer / "app "
    selected.mkdir()
    effective.mkdir()
    git(outer, "config", "core.worktree", "../app ")
    assert git(selected, "rev-parse", "--show-toplevel") == os.fsencode(effective) + b"\n"

    with pytest.raises(WorkspaceRootError, match="must be the git worktree root") as refused:
        _admit(selected, data)
    assert str(refused.value).endswith(str(effective))


def test_an_executor_git_root_with_trailing_space_is_not_its_sibling(data, tmp_path, deploy, container):
    from ouroboros.workspace_admission import WorkspaceRootError, child_source_hint

    host = _folder(tmp_path, "work")
    (host / "app" / "docs").mkdir(parents=True)
    (host / "app ").mkdir()
    deploy((host, "/work"))
    container.git = (0, b"false\n/work/app \n", b"")

    with pytest.raises(WorkspaceRootError, match="must be the git worktree root") as refused:
        _admit(host / "app", data)
    assert str(refused.value).endswith("/work/app ")
    assert container.calls == [(GIT_PROBE, str(host / "app"))]
    # The repair names the root as a call can: in the service's spelling. It names none that a call cannot: a root no
    # mapping reaches, or one whose outer space the call would lose and so write into the neighbour.
    assert child_source_hint(refused.value) == ""
    for root, offered in ((b"/work/app", f"write_root={host / 'app'},"), (b"/", "")):
        container.git = (0, b"false\n" + root + b"\n", b"")
        with pytest.raises(WorkspaceRootError, match="must be the git worktree root") as refused:
            _admit(host / "app" / "docs", data)
        hint = child_source_hint(refused.value)
        assert offered in hint and bool(hint) is bool(offered), hint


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
    """An unrepresentable name must not be taken for a sibling with replacement characters in its name."""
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
