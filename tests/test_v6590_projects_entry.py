"""v6.59.0 (Phase 3) — project entry points: attach/clone sources, provenance,
delete/hide, and the directory-browser confinement.
"""
from __future__ import annotations

import os
import pathlib
import subprocess
import unicodedata

import pytest

from tests._workspace_git import git_repository


def _init_git_repo(path: pathlib.Path) -> None:
    git_repository(path, unborn=True)
    (path / "README.md").write_text("x\n", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(path), check=True)
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@local", "commit", "-qm", "init"],
        cwd=str(path), check=True,
    )


# --- attach validation ----------------------------------------------------------

def test_validate_attach_path_boundaries(tmp_path):
    from ouroboros.project_sources import validate_attach_path

    sys_repo = tmp_path / "sysrepo"
    data = tmp_path / "data"
    sys_repo.mkdir()
    data.mkdir()
    ok_dir = tmp_path / "mycode"
    ok_dir.mkdir()

    resolved, error = validate_attach_path(str(ok_dir), system_repo_dir=sys_repo, drive_root=data)
    assert error == "" and resolved == ok_dir.resolve()

    # Missing path
    _, err_missing = validate_attach_path(str(tmp_path / "nope"), system_repo_dir=sys_repo, drive_root=data)
    assert "does not exist" in err_missing
    # A file, not a directory
    f = tmp_path / "file.txt"
    f.write_text("x")
    _, err_file = validate_attach_path(str(f), system_repo_dir=sys_repo, drive_root=data)
    assert "not a directory" in err_file
    # Home root itself is refused
    _, err_home = validate_attach_path(str(pathlib.Path.home()), system_repo_dir=sys_repo, drive_root=data)
    assert "home directory" in err_home
    # repo/data overlap refused
    _, err_repo = validate_attach_path(str(sys_repo), system_repo_dir=sys_repo, drive_root=data)
    assert "system repo" in err_repo
    _, err_data = validate_attach_path(str(data / "sub"), system_repo_dir=sys_repo, drive_root=data)
    assert err_data  # nonexistent AND under data — either error is a refusal


# --- lasting folders: a host-managed temporary copy never becomes one ---------------

@pytest.mark.parametrize("kind", [
    "copies_root",        # the place: the host's working-copies root holds it
    "recorded",           # the provenance: a private-copy record names it outside that root
    "inside_recorded",    # a subfolder of that recorded copy is still its content
    "unreadable_record",  # a record that cannot be read is never read as absent
])
def test_a_host_managed_copy_never_becomes_a_lasting_project_folder(tmp_path, monkeypatch, kind):
    from types import SimpleNamespace

    from ouroboros import subagent_worktrees as sw
    from ouroboros.project_sources import TemporaryCopyRefused, validate_attach_path
    from ouroboros.projects_registry import create_project, get_project, update_project
    from ouroboros.promotion_source import resolve_promote_source

    data, repo, copies = tmp_path / "data", tmp_path / "repo", tmp_path / "copies"
    data.mkdir()
    repo.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    recorded = (copies / "copies.noindex" if kind == "copies_root" else tmp_path / "earlier_root") / "helper"
    copy = recorded / "src" if kind == "inside_recorded" else recorded
    copy.mkdir(parents=True)
    if kind in ("recorded", "inside_recorded"):
        sw._put_record({"path": str(recorded.resolve()), "task_id": "helper", "kind": "delegated_exec"}, data_dir=data)
    if kind == "unreadable_record":
        sw._record_file(copy, data).parent.mkdir(parents=True)
        sw._record_file(copy, data).write_text("{", encoding="utf-8")

    resolved, error = validate_attach_path(str(copy), system_repo_dir=repo, drive_root=data)
    assert resolved is None and "Project folder outlives its tasks" in error
    if kind == "unreadable_record":  # refused as unknown, never called a copy
        assert error.startswith(f"whether {copy.resolve()} is a host-managed temporary copy is unknown: ")
        assert "cannot be read" in error and "removed when" not in error
    else:
        assert "removed when" in error
    # source= promotion refuses before it registers a row (no dangling Project).
    folder, _, source_error, pid, created = resolve_promote_source(
        SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo), str(copy), "")
    assert (folder, created) == ("", False) and source_error.startswith("attach: ")
    assert get_project(data, pid) is None
    # Every registry write of a new folder refuses it, writing nothing.
    create_project(data, "room")
    registry = data / "state" / "projects.json"
    before = registry.read_bytes()
    with pytest.raises(TemporaryCopyRefused):
        create_project(data, "from-copy", working_dir=str(copy))
    with pytest.raises(TemporaryCopyRefused):
        update_project(data, "room", working_dir=str(copy), provenance="attached")
    assert registry.read_bytes() == before


def test_owner_folders_clones_and_genesis_stay_lasting_project_folders(tmp_path, monkeypatch):
    from ouroboros import subagent_worktrees as sw
    from ouroboros.project_sources import temporary_copy_refusal, validate_attach_path
    from ouroboros.projects_registry import create_project, ensure_project_workspace, get_project, update_project

    data, repo, copies, projects = (tmp_path / name for name in ("data", "repo", "copies", "projects"))
    data.mkdir()
    repo.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects))
    earlier = copies / "copies.noindex" / "helper"
    earlier.mkdir(parents=True)
    create_project(data, "historical", working_dir=str(earlier))  # bound before this root was the copies root
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    # Replaying the old input returns the old row as it is and writes nothing.
    registry = data / "state" / "projects.json"
    before = registry.read_bytes()
    replay = create_project(data, "historical", working_dir=str(earlier))
    assert (replay["created"], replay["working_dir"]) == (False, str(earlier)) and registry.read_bytes() == before
    # Names are not facts: owner folders spelled like host copies attach and bind.
    for name in ("dlg_abc_123", "body_def", "copies.noindex"):
        owned = tmp_path / "owner" / name
        owned.mkdir(parents=True)
        assert validate_attach_path(str(owned), system_repo_dir=repo, drive_root=data) == (owned.resolve(), "")
        assert create_project(data, f"own-{name[:4]}", working_dir=str(owned))["working_dir"] == str(owned)
    # A recorded copy outside the root claims its own subfolders only: not its parent, not similar names.
    recorded = tmp_path / "older" / "helper"
    recorded.mkdir(parents=True)
    sw._put_record({"path": str(recorded.resolve()), "task_id": "helper", "kind": "delegated_exec"}, data_dir=data)
    for neighbour in (recorded.parent, recorded.parent / "helper-notes", recorded.parent / "helperx" / "src"):
        neighbour.mkdir(parents=True, exist_ok=True)
        assert validate_attach_path(str(neighbour), system_repo_dir=repo, drive_root=data) == (neighbour.resolve(), "")
    # Genesis provisions and binds under the durable projects root; a clone lands there too.
    workspace = ensure_project_workspace(data, "fresh", repo)
    assert workspace and get_project(data, "fresh")["working_dir"] == workspace
    assert temporary_copy_refusal(workspace, drive_root=data) == ""
    assert temporary_copy_refusal(projects / "cloned-repo", drive_root=data) == ""
    # The root's boundary: a folder holding it is no copy; another spelling of a copy is, where the volume
    # reads both spellings as one folder (a case-sensitive volume keeps them two folders).
    assert temporary_copy_refusal(copies.parent, drive_root=data) == ""
    swapped = pathlib.Path(str(earlier).swapcase())
    one = swapped.exists() and os.path.samefile(swapped, earlier)
    assert ("inside the host's working-copies root" in temporary_copy_refusal(swapped, drive_root=data)) is one
    # A record bound before the rule stays readable and updatable, never cleared or migrated.
    assert update_project(data, "historical", name="Kept", working_dir=str(earlier))["working_dir"] == str(earlier)
    assert get_project(data, "historical")["name"] == "Kept"
    assert update_project(data, "historical", working_dir="")["working_dir"] == ""  # removing a folder is unchanged


# --- one folder, several spellings: a copy's identity is physical ---------------------

_NFC, _NFD = (unicodedata.normalize(form, "Ёлка-Root") for form in ("NFC", "NFD"))
_SPELLINGS = {  # (as the volume keeps it, as the producer wrote it, as the owner asks for it)
    "case": ("EarlierRoot", "EARLIERroot", "earlierroot"),
    "unicode_form": (_NFD, _NFC, _NFD),
}


def _one_folder_or_skip(base: pathlib.Path, kept: str, *spellings: str) -> None:
    """Make ``base/kept``; skip unless this volume reads every spelling as that one folder."""
    (base / kept).mkdir(parents=True)
    if not all((base / name).exists() and os.path.samefile(base / name, base / kept) for name in spellings):
        pytest.skip("this volume keeps these spellings apart: they name different folders")


def _firmlink(path: pathlib.Path) -> pathlib.Path:
    """``path`` spelled through macOS's Data-volume firmlink, or skip where that names nothing."""
    alias = pathlib.Path("/System/Volumes/Data" + str(path))
    if not (alias.exists() and os.path.samefile(alias, path)):
        pytest.skip("no Data-volume firmlink spells this path")
    return alias


def _produce(kind: str, root: pathlib.Path, tmp: pathlib.Path, data: pathlib.Path) -> pathlib.Path:
    """A real producer's copy under ``root`` as given, its record written the way that producer writes it."""
    from ouroboros import subagent_worktrees as sw

    source = tmp / "source"
    if kind == "standalone":  # a skill payload snapshot: its own .git, no backreference naming its spelling
        source.mkdir()
        (source / "SKILL.md").write_text("---\nname: spelling-probe\ndescription: Disposable fixture\n---\nNothing.\n",
                                         encoding="utf-8")
        return pathlib.Path(sw.provision_payload_snapshot(
            target_root=source, task_id="probe", snapshot_id="spelling", worktree_root=root, data_dir=data).path)
    git_repository(source, unborn=True)
    (source / "src").mkdir()
    (source / "src" / "sample.txt").write_text("fixture\n", encoding="utf-8")
    if kind == "linked":  # a task copy: a linked worktree
        return pathlib.Path(sw.provision_worktree(
            repo_dir=source, task_id="helper", worktree_root=root, data_dir=data, source_is_system_repo=False).path)
    # A long task id's execution snapshot: an 85-character folder whose record stem carries a case-bound digest.
    return pathlib.Path(sw.provision_execution_snapshot(target_root=source, task_id="ABc" * 22,
                                                        snapshot_id="spelling-long-leaf", worktree_root=root,
                                                        data_dir=data).path)


@pytest.mark.parametrize("producer, spelling", [
    ("linked", "case"),          # the incident: written EARLIERroot, kept EarlierRoot, asked earlierroot
    ("standalone", "case"),      # no Git backreference to recover the written spelling
    ("long_leaf", "case"),       # the folder itself asked in another case: only its kept name finds the record
    ("linked", "unicode_form"),  # written NFC, kept and asked NFD
    ("linked", "firmlink"),      # asked through /System/Volumes/Data
])
def test_a_copy_recorded_under_another_spelling_never_becomes_a_lasting_folder(tmp_path, monkeypatch, producer,
                                                                              spelling):
    """Every lasting binding of an earlier root's copy refuses before it writes or initializes anything,
    whichever spelling wrote its record; the record keeps its name, bytes and readers."""
    import asyncio
    import json
    from types import SimpleNamespace

    from ouroboros import subagent_worktrees as sw
    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.private_copy_read import checkout_registration, record_at
    from ouroboros.project_sources import TemporaryCopyRefused, validate_attach_path
    from ouroboros.projects_registry import create_project, get_project, update_project
    from ouroboros.promotion_source import resolve_promote_source

    data, repo, base = tmp_path / "data", tmp_path / "repo", tmp_path / "spellings"
    data.mkdir()
    repo.mkdir()
    kept, written, asked = _SPELLINGS.get(spelling, ("EarlierRoot",) * 3)
    _one_folder_or_skip(base, kept, written, asked)
    recorded = _produce(producer, base / written, tmp_path, data)
    leaf = recorded.name.swapcase() if spelling == "case" else recorded.name
    copy = (_firmlink(base) if spelling == "firmlink" else base) / asked / recorded.parent.name / leaf
    assert os.path.samefile(copy, recorded) and str(copy) != str(recorded)
    if str(copy.resolve()) != str(recorded):  # resolve() keeps the asked spelling: its own record file names nothing
        assert checkout_registration(copy, data) == "absent"
    record = sw._record_file(recorded, data)
    raw, listing = record.read_bytes(), sorted(os.listdir(record.parent))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "current_copies"))
    (copy / "src").mkdir(exist_ok=True)
    for folder in (copy, copy / "src"):  # the copy and what it holds
        resolved, error = validate_attach_path(str(folder), system_repo_dir=repo, drive_root=data)
        assert resolved is None and "removed when its work ends" in error, error
        ws, _, source_error, pid, created = resolve_promote_source(
            SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo), str(folder), "")
        assert (ws, created) == ("", False) and source_error.startswith("attach: ") and get_project(data, pid) is None
    create_project(data, "room")
    registry = data / "state" / "projects.json"
    before = registry.read_bytes()
    for folder in (copy, copy / "src", copy / "not-yet"):  # every registry write, a folder still to come included
        with pytest.raises(TemporaryCopyRefused, match="removed when its work ends"):
            create_project(data, "from-copy", working_dir=str(folder))
        with pytest.raises(TemporaryCopyRefused, match="removed when its work ends"):
            update_project(data, "room", working_dir=str(folder))

    class _Req:  # the UI's attach asking for init_git refuses before git init runs
        app = SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=repo))

        async def json(self):
            return {"id": "gateway-copy", "path": str(copy / "src"), "init_git": True}

    response = asyncio.run(api_projects_create(_Req()))
    assert response.status_code == 400 and "removed when its work ends" in json.loads(response.body)["error"]
    assert not (copy / "src" / ".git").exists() and registry.read_bytes() == before
    # The record keeps its file name and bytes; its readers find it where they always did.
    assert record.read_bytes() == raw and sorted(os.listdir(record.parent)) == listing
    assert record_at(recorded, data) == json.loads(raw) and checkout_registration(recorded, data) == "registered"


@pytest.mark.parametrize("spelling", ["case", "unicode_form", "firmlink"])
def test_the_working_copies_root_under_another_spelling_holds_no_lasting_folder(tmp_path, monkeypatch, spelling):
    """The configured root spelled one way and a folder in it asked for another way: still inside it."""
    from ouroboros.project_sources import TemporaryCopyRefused, temporary_copy_refusal
    from ouroboros.projects_registry import create_project

    data, base = tmp_path / "data", tmp_path / "roots"
    data.mkdir()
    kept, written, asked = _SPELLINGS.get(spelling, ("Copies",) * 3)
    _one_folder_or_skip(base, kept, written, asked)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(base / written))
    helper = (_firmlink(base) if spelling == "firmlink" else base) / asked / "copies.noindex" / "dlg_helper_run"
    helper.mkdir(parents=True)
    for folder in (helper, helper / "not-yet", helper.parent.parent):  # a copy, a folder to come, the root itself
        assert "inside the host's working-copies root" in temporary_copy_refusal(folder, drive_root=data)
        with pytest.raises(TemporaryCopyRefused):
            create_project(data, "in-root", working_dir=str(folder))


def test_folders_a_case_sensitive_volume_keeps_apart_stay_apart(tmp_path, monkeypatch):
    """Where the volume keeps two case spellings as two folders, a record and the working-copies root claim
    only their own folder: an owner's folder differing in case stays a lasting folder."""
    from ouroboros import subagent_worktrees as sw
    from ouroboros.project_sources import temporary_copy_refusal, validate_attach_path

    data, repo = tmp_path / "data", tmp_path / "repo"
    data.mkdir()
    repo.mkdir()
    (tmp_path / "Different").mkdir()
    if (tmp_path / "different").exists():
        pytest.skip("this volume reads both case spellings as one folder")
    recorded, copies = tmp_path / "Different" / "helper", tmp_path / "Copies"
    for folder in (recorded, copies, tmp_path / "different" / "helper", tmp_path / "copies" / "x"):
        folder.mkdir(parents=True)
    sw._put_record({"path": str(recorded), "task_id": "helper", "kind": "delegated_exec"}, data_dir=data)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    assert "removed when its work ends" in temporary_copy_refusal(recorded, drive_root=data)
    assert "working-copies root" in temporary_copy_refusal(copies / "x", drive_root=data)
    for owned in (tmp_path / "different" / "helper", tmp_path / "copies" / "x"):
        assert validate_attach_path(str(owned), system_repo_dir=repo, drive_root=data) == (owned.resolve(), "")


@pytest.mark.parametrize("case", [
    "exact_unreadable",       # this very spelling's record cannot be read: unknown, refused, never called a copy
    "records_unlistable",     # the records folder cannot be listed: unknown, refused
    "same_name_unreadable",   # unreadable, merely sharing the folder's name (another folder's, or this one's under
                              # an unprovable spelling): tied to nothing, the folder passes, the gap is logged
    "same_name_healthy",      # another folder's readable record of this name: passes
    "other_name_unreadable",  # unreadable under another name: never read, passes
])
def test_an_unreadable_record_is_unknown_never_a_copy(tmp_path, monkeypatch, caplog, case):
    from ouroboros import subagent_worktrees as sw
    from ouroboros.private_copy_read import records_naming
    from ouroboros.project_sources import temporary_copy_refusal

    data, folder = tmp_path / "data", tmp_path / "owner" / "helper"
    folder.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(tmp_path / "copies"))
    target = {"exact_unreadable": folder, "other_name_unreadable": tmp_path / "elsewhere" / "other"}.get(
        case, tmp_path / "elsewhere" / "helper")
    file = sw._record_file(target, data)
    file.parent.mkdir(parents=True)
    if case == "same_name_healthy":
        sw._put_record({"path": str(target), "task_id": "other", "kind": "delegated_exec"}, data_dir=data)
    else:
        file.write_text("{", encoding="utf-8")
    if case == "records_unlistable":
        if os.name == "nt" or os.geteuid() == 0:
            pytest.skip("a folder's mode withholds no listing here (Windows, or root)")
        file.parent.chmod(0o311)  # searchable, so its own record file still answers: absent
    try:
        with caplog.at_level("WARNING", logger="ouroboros.project_sources"):
            refusal = temporary_copy_refusal(folder, drive_root=data)
        read = records_naming([folder], data)
    finally:
        file.parent.chmod(0o755)
    unknown = f"whether {folder.resolve()} is a host-managed temporary copy is unknown: "
    if case == "exact_unreadable":
        assert refusal == f"{unknown}the private-copy record of {folder.resolve()} cannot be read"
    elif case == "records_unlistable":
        assert refusal == f"{unknown}the private-copy records folder cannot be read" and read.unlistable
    else:
        assert refusal == "" and not read.rows
        named = case == "same_name_unreadable"  # the read keeps the gap, and the pass says so in the log
        assert read.unreadable == ({file.name} if named else set())
        assert (file.name in caplog.text and "incomplete read of the copy records" in caplog.text) is named


@pytest.mark.parametrize("spelling", ["case", "firmlink"])
@pytest.mark.parametrize("protected", ["data", "repo"])
def test_ouroboros_own_roots_in_another_spelling_refuse_an_attach_before_init_git_writes(tmp_path, protected, spelling):
    """The system-repo and data-drive overlap rule admission applies after ``init_git`` (case-folded, as tool access
    reads it) refuses first, and as one physical folder however spelled (``workspace_admission.protected_overlap``):
    no nested Git, no row. Before, another spelling passed here and ``git init`` ran before the refusal."""
    import asyncio
    import json
    from types import SimpleNamespace

    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.project_sources import validate_attach_path
    from ouroboros.projects_registry import get_project

    base = tmp_path / "roots"
    data, repo = base / "DataDrive", base / "SystemRepo"
    for folder in (data / "sub", repo / "sub"):
        folder.mkdir(parents=True)
    inside = (data if protected == "data" else repo) / "sub"
    if spelling == "firmlink":
        asked = _firmlink(inside)
    else:
        _one_folder_or_skip(tmp_path / "probe", "Kept", "kept")
        asked = base / inside.parent.name.lower() / "sub"
    label = {"data": "Ouroboros data drive", "repo": "Ouroboros system repo"}[protected]
    assert validate_attach_path(str(asked), system_repo_dir=repo, drive_root=data) == (
        None, f"path must not overlap the {label}")

    class _Req:
        app = SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=repo))

        async def json(self):
            return {"id": "aliased", "path": str(asked), "init_git": True}

    response = asyncio.run(api_projects_create(_Req()))
    assert response.status_code == 400 and json.loads(response.body)["error"] == f"path must not overlap the {label}"
    assert not (inside / ".git").exists() and get_project(data, "aliased") is None


def test_kept_spelling_reads_the_volume_and_never_guesses(tmp_path, monkeypatch):
    from ouroboros import platform_darwin_abi as abi

    folder = tmp_path / "Kept" / "Folder"
    folder.mkdir(parents=True)
    (tmp_path / "file.txt").write_text("x\n", encoding="utf-8")
    if abi.IS_DARWIN:
        descriptors = len(os.listdir("/dev/fd"))
        assert abi.kept_spelling(str(folder)) == str(folder.resolve())
        swapped = str(folder.resolve()).swapcase()
        if os.path.exists(swapped):  # a case-insensitive volume answers with the case it stores
            assert abi.kept_spelling(swapped) == str(folder.resolve())
        for unknown in (tmp_path / "absent", tmp_path / "file.txt", "", "nul\0byte"):
            assert abi.kept_spelling(str(unknown)) is None  # absent, not a folder, unusable: never a guess
        assert len(os.listdir("/dev/fd")) == descriptors  # every descriptor closed
    monkeypatch.setattr(abi, "IS_DARWIN", False)
    assert abi.kept_spelling(str(folder)) is None


def test_attach_snapshot_init_is_opt_in_and_idempotent(tmp_path):
    from ouroboros.project_sources import attach_snapshot_init

    folder = tmp_path / "plain"
    folder.mkdir()
    (folder / "notes.txt").write_text("hello\n", encoding="utf-8")
    assert attach_snapshot_init(folder) == ("", [])
    log_out = subprocess.run(["git", "log", "-1", "--format=%s %an"], cwd=str(folder), capture_output=True, text=True).stdout
    assert "ouroboros: attach snapshot" in log_out and "Ouroboros" in log_out
    # Idempotent for an existing repo (no second snapshot, no error).
    assert attach_snapshot_init(folder) == ("", [])
    count = subprocess.run(["git", "rev-list", "--count", "HEAD"], cwd=str(folder), capture_output=True, text=True).stdout.strip()
    assert count == "1"


# --- clone URL forms + typed errors ----------------------------------------------

def test_valid_git_url_forms():
    from ouroboros.project_sources import derive_repo_dir_name, valid_git_url

    assert valid_git_url("https://github.com/user/repo.git")
    assert valid_git_url("https://github.com/user/repo")
    assert valid_git_url("ssh://git@github.com/user/repo.git")
    assert valid_git_url("git@github.com:user/repo.git")
    assert not valid_git_url("/local/path")
    assert not valid_git_url("file:///local/path/repo.git")  # read as a local path, never cloned
    assert not valid_git_url("ftp://x/y")
    assert not valid_git_url("")
    assert derive_repo_dir_name("https://github.com/user/My-Repo.git") == "My-Repo"
    assert derive_repo_dir_name("git@github.com:user/tool.git") == "tool"


def test_clone_project_repo_local_source_and_atomicity(tmp_path, monkeypatch):
    from ouroboros.project_sources import clone_project_repo

    projects_root = tmp_path / "projects"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects_root))
    # invalid URL is typed
    _, code, _ = clone_project_repo("not-a-url")
    assert code == "invalid_url"
    # A real clone from a local https-shaped URL isn't possible offline; validate the
    # existing-destination refusal instead (atomic tmp never left behind).
    (projects_root / "taken").mkdir(parents=True)
    _, code2, detail2 = clone_project_repo("https://github.com/user/taken.git", "taken")
    assert code2 == "exists" and "taken" in detail2
    leftovers = [p.name for p in projects_root.iterdir() if ".tmp." in p.name]
    assert leftovers == []


# --- registry: provenance + delete ------------------------------------------------

def test_update_project_provenance_fields_and_tombstone(tmp_path):
    from ouroboros.projects_registry import (
        begin_project_deletion,
        bind_task_to_project,
        complete_project_deletion,
        create_project,
        delete_project,
        get_project,
        get_reserved_project,
        project_binding_for_task,
        update_project,
    )

    data = tmp_path / "data"
    data.mkdir()
    create_project(data, "p1", name="P1", origin="owner_ui")
    update_project(data, "p1", provenance="attached", clone_url="", trusted_at="2026-07-09T00:00:00Z")
    entry = get_project(data, "p1")
    assert entry["provenance"] == "attached"
    assert entry["trusted_at"].startswith("2026-")

    bind_task_to_project(data, "t1", "p1", entry.get("chat_id"), origin={"absent": "system"})
    assert project_binding_for_task(data, "t1") is not None

    folder = tmp_path / "keepme"
    folder.mkdir()
    update_project(data, "p1", working_dir=str(folder))
    before_deletion = get_project(data, "p1")["routing_generation"]
    with pytest.raises(RuntimeError, match="cancellation/quiescence"):
        delete_project(data, "p1")
    deleting = begin_project_deletion(data, "p1")
    assert deleting["lifecycle"] == "deleting"
    # The preceding working-dir change also advances the routing generation;
    # deletion must advance from THAT source instead of resetting the count.
    assert deleting["routing_generation"] == before_deletion + 1
    complete_project_deletion(data, "p1")
    assert delete_project(data, "p1") is True  # idempotent compatibility completion
    assert get_project(data, "p1") is None
    assert get_reserved_project(data, "p1")["lifecycle"] == "tombstoned"
    assert project_binding_for_task(data, "t1") is not None
    with pytest.raises(ValueError, match="permanently reserved"):
        create_project(data, "p1", name="Resurrected")
    assert folder.is_dir()  # the folder is NEVER touched by delete


# --- fs/dirs confinement ------------------------------------------------------------

def test_api_fs_dirs_confined_to_home(tmp_path):
    import asyncio
    import json

    from ouroboros.gateway.projects import api_fs_dirs

    class _Req:
        def __init__(self, path=""):
            self.query_params = {"path": path} if path else {}

    # Home itself works, and the honesty marker is present (not silently truncated).
    resp = asyncio.run(api_fs_dirs(_Req()))
    payload = json.loads(resp.body)
    assert payload["path"] == str(pathlib.Path.home().resolve())
    assert payload["parent"] == ""
    assert "truncated" in payload and isinstance(payload["truncated"], bool)
    # Outside-home is refused — and NEVER leaks existence (triad r4: the same
    # confined 400 for an existing and a nonexistent outside path, no 404 oracle).
    resp2 = asyncio.run(api_fs_dirs(_Req("/etc")))
    payload2 = json.loads(resp2.body)
    assert resp2.status_code == 400 and "confined" in payload2["error"]
    resp3 = asyncio.run(api_fs_dirs(_Req("/definitely-not-a-real-dir-xyz")))
    payload3 = json.loads(resp3.body)
    assert resp3.status_code == 400 and "confined" in payload3["error"]
    # Inside-home nonexistent still gets an honest 404.
    resp4 = asyncio.run(api_fs_dirs(_Req(str(pathlib.Path.home() / "no-such-dir-xyz-404"))))
    assert resp4.status_code == 404


@pytest.mark.parametrize("init_git", [False, True])
def test_api_projects_create_attach_git_is_optional(tmp_path, init_git):
    """An attached ordinary folder admits room tasks without creating Git state;
    an explicit init still provisions the existing attach snapshot."""
    import asyncio
    import json
    from types import SimpleNamespace

    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.projects_registry import get_project
    from ouroboros.workspace_admission import resolve_room_workspace

    data = tmp_path / "data"
    data.mkdir()
    plain = tmp_path / "plain_folder"
    plain.mkdir()
    (plain / "notes.txt").write_text("owner notes\n", encoding="utf-8")

    class _Req:
        def __init__(self, body):
            self._body = body
            self.app = SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=tmp_path / "repo"))

        async def json(self):
            return self._body

    body = {"name": "Plain", "path": str(plain)}
    if init_git:
        body["init_git"] = True
    resp = asyncio.run(api_projects_create(_Req(body)))
    payload = json.loads(resp.body)
    assert resp.status_code == 200 and payload["project"]["provenance"] == "attached"
    assert get_project(data, "plain")["working_dir"] == str(plain.resolve())
    assert (plain / ".git").exists() is init_git
    assert (plain / "notes.txt").read_text(encoding="utf-8") == "owner notes\n"
    assert resolve_room_workspace(
        drive_root=data, system_repo_dir=tmp_path / "repo", project_id="plain",
    ) == (str(plain.resolve()), "")


@pytest.mark.parametrize("init_git", [False, True])
def test_attach_git_subdir_only_initializes_when_explicitly_requested(tmp_path, init_git):
    """Explicit init can make a selected subdirectory a standalone project;
    a plain attach never creates that Git boundary implicitly."""
    import asyncio
    from types import SimpleNamespace

    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.projects_registry import get_project
    from ouroboros.promotion_source import resolve_promote_source
    from ouroboros.workspace_admission import resolve_room_workspace

    data = tmp_path / "data"
    data.mkdir()
    repo = tmp_path / "owner-repo"
    _init_git_repo(repo)
    sub = repo / "subdir"
    sub.mkdir()
    (sub / "notes.txt").write_text("owner notes\n", encoding="utf-8")
    parent_head = (repo / ".git" / "HEAD").read_bytes()
    parent_index = (repo / ".git" / "index").read_bytes()
    ctx = SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=tmp_path / "system")

    class _Req:
        app = SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=ctx.REPO_DIR))

        async def json(self):
            return {"id": "subdir", "path": str(sub), "init_git": init_git}

    ws, _, error, _, created = resolve_promote_source(ctx, str(sub), "subdir")
    assert not ws and "git worktree root" in error and not created
    assert get_project(data, "subdir") is None
    assert not (sub / ".git").exists()
    resp = asyncio.run(api_projects_create(_Req()))
    if init_git:
        assert resp.status_code == 200, resp.body
        assert get_project(data, "subdir")["working_dir"] == str(sub.resolve())
        top = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"], cwd=sub,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert pathlib.Path(top).resolve() == sub.resolve()
        assert resolve_room_workspace(
            drive_root=data, system_repo_dir=ctx.REPO_DIR, project_id="subdir",
        ) == (str(sub.resolve()), "")
        subject = subprocess.run(
            ["git", "log", "-1", "--format=%s"], cwd=sub,
            capture_output=True, text=True, check=True,
        ).stdout.strip()
        assert subject == "ouroboros: attach snapshot"
    else:
        assert resp.status_code == 400
        assert get_project(data, "subdir") is None
        assert not (sub / ".git").exists()
    assert (sub / "notes.txt").read_text(encoding="utf-8") == "owner notes\n"
    assert (repo / ".git" / "HEAD").read_bytes() == parent_head
    assert (repo / ".git" / "index").read_bytes() == parent_index


# --- create: existing id + new source is a 409, checked before any clone -----------

def test_api_projects_create_conflicts_on_existing_id_with_source(tmp_path, monkeypatch):
    import asyncio
    import json
    from types import SimpleNamespace

    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.projects_registry import create_project, get_project

    data = tmp_path / "data"
    data.mkdir()
    create_project(data, "taken", name="Taken", origin="owner_ui")

    class _Req:
        def __init__(self, body):
            self._body = body
            self.app = SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=tmp_path / "repo"))

        async def json(self):
            return self._body

    # Re-sourcing an existing id must 409 BEFORE any clone/attach side effect.
    called = {"clone": 0}

    def _no_clone(*a, **k):  # pragma: no cover - the guard must prevent this call
        called["clone"] += 1
        raise AssertionError("clone must not run for a conflicting id")

    monkeypatch.setattr("ouroboros.project_sources.clone_project_repo", _no_clone)
    resp = asyncio.run(api_projects_create(_Req({"id": "taken", "git_url": "https://example.com/x.git"})))
    payload = json.loads(resp.body)
    assert resp.status_code == 409
    assert payload["error_code"] == "project_exists"
    assert called["clone"] == 0
    # The registry row is untouched.
    entry = get_project(data, "taken")
    assert entry and str(entry.get("working_dir") or "") == ""
    # A source-less create for the same id stays idempotent (no conflict) AND
    # preserves the historical provenance facts (triad r1: the unconditional
    # trailing stamp used to relabel an attached project provenance=none).
    # (see also test_promote_source_registers_derived_project_and_mirrors_conflict
    # for the agent-side sibling rules)
    from ouroboros.projects_registry import update_project

    folder = tmp_path / "attached_folder"
    folder.mkdir()
    update_project(
        data, "taken", working_dir=str(folder), provenance="attached",
        clone_url="", trusted_at="2026-07-09T00:00:00Z",
    )
    resp2 = asyncio.run(api_projects_create(_Req({"id": "taken"})))
    assert resp2.status_code == 200
    entry2 = get_project(data, "taken")
    assert entry2["provenance"] == "attached"
    assert entry2["trusted_at"] == "2026-07-09T00:00:00Z"
    assert entry2["working_dir"] == str(folder)


# --- promote(source=): derived project id + conflict mirror (triad r2) --------------

def test_promote_source_registers_derived_project_and_mirrors_conflict(tmp_path, monkeypatch):
    """The one-liner `promote_chat_to_task(source=…)` must register a project even
    with NO project_id/name (derived from the source name), stay idempotent on a
    same-folder re-attach (trusted_at preserved), and refuse re-sourcing an existing
    project whose folder differs — mirroring the gateway 409 rule."""
    from types import SimpleNamespace

    import ouroboros.config as config
    from ouroboros.projects_registry import get_project as get_reg_project
    from ouroboros.promotion_source import resolve_promote_source

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    folder = tmp_path / "myrepo"
    git_repository(folder, unborn=True)
    (folder / "x.txt").write_text("x", encoding="utf-8")
    ctx = SimpleNamespace(repo_dir=str(tmp_path / "repo"))

    # An ordinary folder registers and admits without an implicit git init.
    nogit = tmp_path / "plain_folder"
    nogit.mkdir()
    ws0, _, err0, pid0, created0 = resolve_promote_source(ctx, str(nogit), "")
    assert ws0 == str(nogit.resolve()) and err0 == "" and created0
    assert get_reg_project(data, pid0)["working_dir"] == ws0
    assert not (nogit / ".git").exists()

    # No pid given: derived from the folder name, registered with provenance facts.
    ws, note, err, pid, created = resolve_promote_source(ctx, str(folder), "")
    assert err == "" and pid == "myrepo" and ws
    assert created is True  # B1: fresh registration reports the creation fact
    entry = get_reg_project(data, "myrepo")
    assert entry is not None
    assert entry["provenance"] == "attached"
    assert entry["working_dir"] == ws
    trusted_first = entry["trusted_at"]
    assert trusted_first

    # Same folder again: idempotent, original trusted_at preserved.
    ws2, _, err2, pid2, created2 = resolve_promote_source(ctx, str(folder), "myrepo")
    assert err2 == "" and pid2 == "myrepo" and ws2 == ws
    assert created2 is False  # idempotent re-attach: no second creation fact
    assert get_reg_project(data, "myrepo")["trusted_at"] == trusted_first

    # A DIFFERENT folder for the same project id: refused (registry must not lie).
    other = tmp_path / "other"
    git_repository(other, unborn=True)
    ws3, _, err3, _, _ = resolve_promote_source(ctx, str(other), "myrepo")
    assert ws3 == "" and "conflict" in err3
    assert get_reg_project(data, "myrepo")["working_dir"] == ws

    # A git-URL source for an already-bound project id: conflict BEFORE the clone
    # side effect — clone_project_repo must never run (triad r7: no dangling clone
    # behind a refusal).
    import ouroboros.tools.control as control_mod

    def _never_clone(*a, **k):  # pragma: no cover - the guard must prevent this
        raise AssertionError("clone_project_repo must not run on conflict")

    monkeypatch.setattr(control_mod, "clone_project_repo", _never_clone, raising=False)
    monkeypatch.setattr(
        "ouroboros.project_sources.clone_project_repo", _never_clone
    )
    ws4, _, err4, _, _ = resolve_promote_source(ctx, "https://example.com/myrepo.git", "myrepo")
    assert ws4 == "" and "conflict" in err4


def test_promote_with_a_source_keeps_the_display_name_the_model_gave(tmp_path, monkeypatch):
    """A sourced promotion registers the row in its off-loop half, BEFORE the named create.

    ``create_project`` returns an existing row untouched, so the name must reach the first
    call: withheld, a non-Latin name (whose id is ``proj_<digest>``) showed the id everywhere.
    """
    from types import SimpleNamespace

    import ouroboros.config as config
    from ouroboros.project_facts import project_id_from_display_name
    from ouroboros.projects_registry import PROJECT_NAME_MAX, create_project, get_project
    from ouroboros.promotion_source import resolve_promote_source

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    ctx = SimpleNamespace(repo_dir=str(tmp_path / "repo"))
    name = "Переключатели субагентов"
    pid = project_id_from_display_name(name)
    assert pid.startswith("proj_")  # no Latin slug: the id is a digest, the NAME is what people read
    folder = tmp_path / "work"
    folder.mkdir()

    _, _, err, got, created = resolve_promote_source(ctx, str(folder), pid, project_name=name)
    assert err == "" and got == pid and created is True
    assert get_project(data, pid)["name"] == name
    # The worker-side named create that follows finds the row and changes nothing.
    assert create_project(data, pid, name=name, origin="promote_chat_to_task")["created"] is False
    assert get_project(data, pid)["name"] == name

    # No name given stays what it was: the row is named by its id.
    plain = tmp_path / "plain"
    plain.mkdir()
    _, _, err2, pid2, _ = resolve_promote_source(ctx, str(plain), "plain-project")
    assert err2 == "" and get_project(data, pid2)["name"] == "plain-project"

    # A title over the registry limit never turns a finished clone/attach into a refusal.
    longer = tmp_path / "longer"
    longer.mkdir()
    _, _, err3, pid3, created3 = resolve_promote_source(
        ctx, str(longer), "long-title", project_name="x" * (PROJECT_NAME_MAX + 1))
    assert err3 == "" and created3 is True and get_project(data, pid3)["name"] == "long-title"


def test_a_sourced_rooms_first_model_is_set_where_its_row_is_registered(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import ouroboros.config as config
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.promotion_source import resolve_promote_source

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    ctx = SimpleNamespace(repo_dir=str(tmp_path / "repo"))
    folder = tmp_path / "orchard-notes"
    folder.mkdir()
    chosen, other = ({"model_choice": {"kind": "model", "model": model, "use_local": False}} for model in ("vendor/one", "vendor/two"))
    _, _, err, pid, created = resolve_promote_source(ctx, str(folder), "", initial_choice=chosen)
    assert (err, pid, created) == ("", "orchard-notes", True)
    row = get_project(data, pid)
    assert row["model_choice"] == chosen["model_choice"] and "model_choice_copied" not in row
    # Neither the worker-side create that follows nor the same source again gives the row another model.
    assert create_project(data, pid, initial_choice=other)["created"] is False
    assert resolve_promote_source(ctx, str(folder), "", initial_choice=other)[2:] == ("", pid, False)
    assert get_project(data, pid)["model_choice"] == chosen["model_choice"]
