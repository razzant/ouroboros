"""v6.59.0 (Phase 3) — project entry points: attach/clone sources, provenance,
delete/hide, and the directory-browser confinement.
"""
from __future__ import annotations

import errno
import os
import pathlib
import stat
import subprocess
import sys
import threading
import types
import unicodedata

import pytest

from tests._workspace_git import git_repository, seeded_repository
from tests.test_project_admission_mapped import deploy as deploy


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


# --- concurrent clone preparations (#4926): own staging, exclusive publication ------

_SEED_URL = "https://example.test/owner/seed.git"
_ROWS = 5
_DONE = subprocess.CompletedProcess([], 0, "", "")


@pytest.fixture
def projects(tmp_path, monkeypatch):
    """The durable projects root of these clones; a published checkout keeps its read-only objects, so it goes here."""
    from ouroboros.force_remove import force_rmtree

    root = tmp_path / "projects"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    yield root
    force_rmtree(root)


def _fake_git(monkeypatch, step) -> None:
    """``project_sources``' own git, never the shared module: ``step(label, checkout)`` plays one ``git clone``
    (label: the calling thread's name)."""
    from ouroboros import project_sources

    def run(argv, **_kwargs):
        assert argv[:3] == ["git", "clone", "--"], argv
        return step(threading.current_thread().name, pathlib.Path(argv[4]))

    monkeypatch.setattr(project_sources, "subprocess",
                        types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))


def _write_checkout(checkout: pathlib.Path, label: str) -> None:
    """A checkout ``label`` alone wrote, its Git object read-only in a read-only folder like a real pack."""
    pack = checkout / ".git" / "objects" / "pack"
    pack.mkdir(parents=True, exist_ok=True)
    (pack / "pack-1.pack").write_text(label, encoding="utf-8")
    for index in range(_ROWS):
        (checkout / f"row-{index}.txt").write_text(f"{label} {index}\n", encoding="utf-8")
    os.chmod(pack / "pack-1.pack", stat.S_IRUSR | stat.S_IRGRP)
    os.chmod(pack, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)


def _whole(folder: pathlib.Path, label: str) -> bool:
    """Exactly the checkout ``label`` wrote: every row its own, nothing else beside ``.git``."""
    expected = {".git", *(f"row-{index}.txt" for index in range(_ROWS))}
    try:
        return ({path.name for path in folder.iterdir()} == expected
                and all((folder / f"row-{index}.txt").read_text(encoding="utf-8") == f"{label} {index}\n"
                        for index in range(_ROWS))
                and (folder / ".git" / "objects" / "pack" / "pack-1.pack").read_text(encoding="utf-8") == label)
    except OSError:
        return False


def _two_preparations(monkeypatch, call, *, release_first: str, outcome=None):
    """Start ``a``, then ``b`` once ``a`` is inside its clone. Each writes its checkout and holds; then
    ``release_first`` is released and its whole call awaited before the other is released. ``outcome(label)``
    is what each clone then returns (default success). Returns (call results, whether each preparation's own
    tree was still whole when released). Every started worker is released and joined before the test unwinds."""
    entered = {label: threading.Event() for label in "ab"}
    release = {label: threading.Event() for label in "ab"}
    intact, results = {}, {}

    def step(label, checkout):
        try:
            _write_checkout(checkout, label)
        finally:
            entered[label].set()
        assert release[label].wait(timeout=10)
        intact[label] = _whole(checkout, label)  # nobody removed or replaced this preparation's tree
        return outcome(label) if outcome else _DONE

    _fake_git(monkeypatch, step)
    threads = {label: threading.Thread(target=lambda label=label: results.__setitem__(label, call(label)), name=label)
               for label in "ab"}
    try:
        threads["a"].start()
        assert entered["a"].wait(timeout=10)
        threads["b"].start()
        assert entered["b"].wait(timeout=10)
        for label in (release_first, "b" if release_first == "a" else "a"):
            release[label].set()
            threads[label].join(timeout=10)
            assert not threads[label].is_alive()
    finally:
        for event in release.values():
            event.set()
        for thread in threads.values():
            if thread.ident is not None:
                thread.join()
    return results, intact


@pytest.fixture(params=["native", "unavailable"])
def publication(request, monkeypatch):
    """The volume's publication: its native no-replace rename, or none (exFAT on macOS, NFS, some FUSE mounts),
    where a clone claims the name by an exclusive mkdir and renames over its own empty claim."""
    if request.param == "unavailable":
        if os.name == "nt":
            pytest.skip("Windows publishes through its own rename, which never replaces an entry")
        from ouroboros import platform_file_rename

        monkeypatch.setattr(platform_file_rename, "_native_rename", lambda: None)  # rename_exclusive: ENOTSUP
    return request.param


@pytest.mark.parametrize("release_first", ["a", "b"])  # completion in start order, then inverted
def test_overlapping_clones_publish_one_whole_checkout_and_the_other_reads_exists(tmp_path, monkeypatch, release_first,
                                                                                    projects, publication):
    """Two successful preparations of one absent destination: exactly one whole checkout published and one
    ``exists``; neither removes or publishes the other's tree, and no staging is left (#4926)."""
    from ouroboros.project_sources import clone_project_repo

    dest = projects / "seed"
    results, intact = _two_preparations(monkeypatch, lambda _label: clone_project_repo(_SEED_URL, "seed"),
                                        release_first=release_first)
    winner, loser = release_first, "b" if release_first == "a" else "a"
    assert results[winner] == (str(dest), "", "")
    assert results[loser][:2] == ("", "exists") and str(dest) in results[loser][2]
    assert intact == {"a": True, "b": True}
    assert _whole(dest, winner)
    assert os.listdir(projects) == ["seed"]  # the loser's staging went too, read-only objects included


@pytest.mark.parametrize("failure", ["failed", "auth_required", "timed_out"])
def test_a_failing_preparation_never_removes_its_live_sibling(tmp_path, monkeypatch, failure, projects):
    """``b`` fails while ``a`` is still cloning: ``b`` is typed and cleans only its staging; ``a`` publishes whole."""
    from ouroboros.project_sources import clone_project_repo

    def outcome(label):
        if label == "a":
            return _DONE
        if failure == "timed_out":
            raise subprocess.TimeoutExpired(["git", "clone"], 900)
        stderr = ("fatal: Authentication failed for 'https://example.test/owner/seed.git/'"
                  if failure == "auth_required" else "fatal: early EOF")
        return subprocess.CompletedProcess([], 128, "", stderr)

    results, intact = _two_preparations(monkeypatch, lambda _label: clone_project_repo(_SEED_URL, "seed"),
                                        release_first="b", outcome=outcome)
    code = "clone_failed" if failure in ("failed", "timed_out") else "auth_required"
    assert results["b"][:2] == ("", code)
    assert ("timed out" in results["b"][2]) == (failure == "timed_out")
    assert results["a"] == (str(projects / "seed"), "", "")
    assert intact["a"] and _whole(projects / "seed", "a")
    assert os.listdir(projects) == ["seed"]


def _entry_fact(path: pathlib.Path):
    info = os.lstat(path)
    body = (sorted(os.listdir(path)) if stat.S_ISDIR(info.st_mode)
            else os.readlink(path) if stat.S_ISLNK(info.st_mode) else path.read_bytes())
    return info.st_dev, info.st_ino, stat.S_IFMT(info.st_mode), body


def _occupy(dest: pathlib.Path, kind: str, tmp_path: pathlib.Path) -> None:
    if kind == "dangling_link":
        try:
            os.symlink(tmp_path / "nowhere", dest)
        except (OSError, NotImplementedError):
            pytest.skip("symbolic links are unavailable here")
    elif kind == "file":
        dest.write_text("owner bytes\n", encoding="utf-8")
    else:
        dest.mkdir()  # Genesis's exclusive claim, made before its git init
        if kind == "folder":
            (dest / "notes.txt").write_text("keep\n", encoding="utf-8")


_KINDS = ["empty_folder", "folder", "file", "dangling_link"]


@pytest.mark.parametrize("kind", _KINDS)
def test_an_occupied_destination_stays_as_it_was_and_reads_exists(tmp_path, monkeypatch, kind, projects):
    from ouroboros.project_sources import clone_project_repo

    dest = projects / "taken"
    _, code, _ = clone_project_repo("not-a-url")
    assert code == "invalid_url"
    _occupy(dest, kind, tmp_path)
    before = _entry_fact(dest)
    _fake_git(monkeypatch, lambda *_args: pytest.fail("an occupied destination is never cloned"))
    path, code, detail = clone_project_repo("https://github.com/user/taken.git", "taken")
    assert (path, code) == ("", "exists") and "taken" in detail
    assert _entry_fact(dest) == before
    assert os.listdir(projects) == ["taken"]


@pytest.mark.parametrize("kind", _KINDS)
def test_an_entry_made_while_cloning_stays_its_makers_and_the_clone_reads_exists(tmp_path, monkeypatch, kind,
                                                                                    projects, publication):
    """An entry made at the destination during the clone, Genesis's empty folder above all, is never replaced:
    the same entry (POSIX identity) with the same contents stays, and the clone reads ``exists``."""
    from ouroboros.project_sources import clone_project_repo

    dest = projects / "seed"
    made = {}

    def step(label, checkout):
        _write_checkout(checkout, label)
        _occupy(dest, kind, tmp_path)
        made["fact"] = _entry_fact(dest)
        return _DONE

    _fake_git(monkeypatch, step)
    path, code, _ = clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == ("", "exists")
    assert _entry_fact(dest) == made["fact"]
    assert os.listdir(projects) == ["seed"]


def _wrap_at(monkeypatch, name: str, dest: pathlib.Path, effect, seen: list) -> list:
    """Wrap ``os.<name>`` for calls whose target is ``dest``: ``effect(real, *args)`` replaces the call and its name
    is recorded in ``seen``; every other call passes through."""
    real = getattr(os, name)

    def wrapper(*args, **kwargs):
        target = args[1] if name == "rename" else args[0]
        if pathlib.Path(target) != dest:
            return real(*args, **kwargs)
        seen.append(name)
        return effect(real, *args, **kwargs)

    monkeypatch.setattr(os, name, wrapper)
    return seen


def _refuse(*_args, **_kwargs):
    raise PermissionError(errno.EACCES, "Permission denied")


def test_without_native_no_replace_a_claim_that_gains_content_stays_and_reads_exists(tmp_path, monkeypatch, projects):
    """The fallback renames only over this call's own still-empty claim: content written into it meanwhile makes
    the rename refuse, the claim is not removed and its content survives."""
    if os.name == "nt":
        pytest.skip("Windows publishes through its own rename, which never replaces an entry")
    from ouroboros import platform_file_rename
    from ouroboros.project_sources import clone_project_repo

    monkeypatch.setattr(platform_file_rename, "_native_rename", lambda: None)
    dest = projects / "seed"
    filled = {}

    def fill_then_rename(real, src, dst, **kwargs):
        (dest / "foreign.txt").write_text("someone wrote here\n", encoding="utf-8")
        filled["fact"] = _entry_fact(dest)
        return real(src, dst, **kwargs)

    seen = _wrap_at(monkeypatch, "rename", dest, fill_then_rename, [])
    _fake_git(monkeypatch, lambda label, checkout: (_write_checkout(checkout, label), _DONE)[1])
    path, code, detail = clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == ("", "exists") and str(dest) in detail
    assert seen == ["rename"] and _entry_fact(dest) == filled["fact"] and filled["fact"][3] == ["foreign.txt"]
    assert os.listdir(projects) == ["seed"]


@pytest.mark.parametrize("cause", ["native_refused", "claim_refused", "move_refused"])
def test_a_failed_publication_is_typed_and_leaves_no_destination_or_staging(tmp_path, monkeypatch, cause, projects):
    """A genuine refusal of the native rename never falls back to a claim or an ordinary rename; without the
    native rename a refused claim or move is typed too, and only this call's own empty claim is removed."""
    from ouroboros import platform_file_rename
    from ouroboros.project_sources import clone_project_repo

    dest, seen = projects / "seed", []
    if cause == "native_refused":
        monkeypatch.setattr(platform_file_rename, "rename_exclusive", lambda *_a, **_k: _refuse())
        for name in ("mkdir", "rename", "replace"):
            _wrap_at(monkeypatch, name, dest, _refuse, seen)
    else:
        if os.name == "nt":
            pytest.skip("Windows publishes through its own rename, which never replaces an entry")
        monkeypatch.setattr(platform_file_rename, "_native_rename", lambda: None)
        _wrap_at(monkeypatch, "mkdir" if cause == "claim_refused" else "rename", dest, _refuse, seen)
    _fake_git(monkeypatch, lambda label, checkout: (_write_checkout(checkout, label), _DONE)[1])
    path, code, detail = clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == ("", "clone_failed") and "Permission denied" in detail
    assert seen == ({"native_refused": [], "claim_refused": ["mkdir"], "move_refused": ["rename"]}[cause])
    assert os.listdir(projects) == []


class _OsNamed:
    """``project_sources``' own ``os`` under another platform name; every other attribute is the real module's at
    call time, so the global ``os.name``, ``pathlib`` and every other module keep this platform's view."""

    def __init__(self, name: str) -> None:
        self.name = name

    def __getattr__(self, attr):
        return getattr(os, attr)


@pytest.mark.parametrize("platform_name, error", [("nt", errno.EINVAL), ("nt", errno.EEXIST), ("posix", errno.EINVAL)])
def test_only_posix_reads_an_unavailable_native_rename_as_a_reason_to_claim(tmp_path, monkeypatch, projects,
                                                                            platform_name, error):
    """Windows publishes through its own rename, which reads unlisted failures as EINVAL: that first error is the
    typed failure, with no claim and no second rename. The same EINVAL on POSIX means the volume lacks the
    no-replace rename, and the claim publishes; an occupied name reads ``exists`` (#4926)."""
    if platform_name == "posix" and os.name == "nt":
        pytest.skip("Windows publishes through its own rename, which never replaces an entry")
    from ouroboros import platform_file_rename, project_sources

    dest, seen, calls = projects / "seed", [], []
    first = OSError(error, os.strerror(error), str(dest))

    def native(_src, dst, **_kwargs):
        calls.append(pathlib.Path(dst))
        raise first

    monkeypatch.setattr(platform_file_rename, "rename_exclusive", native)
    monkeypatch.setattr(project_sources, "os", _OsNamed(platform_name))
    for name in ("mkdir", "rename", "replace"):
        _wrap_at(monkeypatch, name, dest, lambda real, *args, **kwargs: real(*args, **kwargs), seen)
    _fake_git(monkeypatch, lambda label, checkout: (_write_checkout(checkout, label), _DONE)[1])
    result = project_sources.clone_project_repo(_SEED_URL, "seed")
    assert calls == [dest]
    if error == errno.EEXIST:
        assert result[:2] == ("", "exists") and seen == [] and os.listdir(projects) == []
    elif platform_name == "nt":
        assert result == ("", "clone_failed", f"could not move the clone into place: {first}")
        assert seen == [] and os.listdir(projects) == []
    else:
        assert result == (str(dest), "", "") and seen == ["mkdir", "rename"]
        assert _whole(dest, "MainThread") and os.listdir(projects) == ["seed"]


def test_a_refused_move_whose_own_claim_cannot_be_removed_stays_a_typed_failure_and_is_logged(tmp_path, monkeypatch,
                                                                                               caplog, projects):
    """Without the native rename: a refused move over this call's own empty claim stays ``clone_failed`` with its
    own error even when the claim cannot be removed either; the leftover claim is named in the log, never read as
    another claimant's ``exists``, and nothing in it is deleted."""
    if os.name == "nt":
        pytest.skip("Windows publishes through its own rename, which never replaces an entry")
    from ouroboros import platform_file_rename
    from ouroboros.project_sources import clone_project_repo

    monkeypatch.setattr(platform_file_rename, "_native_rename", lambda: None)
    dest, seen = projects / "seed", []
    def busy(*_args, **_kwargs):
        raise OSError(errno.EBUSY, "Resource busy")

    _wrap_at(monkeypatch, "rename", dest, _refuse, seen)
    _wrap_at(monkeypatch, "rmdir", dest, busy, seen)
    _fake_git(monkeypatch, lambda label, checkout: (_write_checkout(checkout, label), _DONE)[1])
    with caplog.at_level("WARNING", logger="ouroboros.project_sources"):
        path, code, detail = clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == ("", "clone_failed") and "Permission denied" in detail and "busy" not in detail
    assert seen == ["rename", "rmdir"]
    assert os.listdir(projects) == ["seed"] and os.listdir(dest) == []
    assert [r.levelname for r in caplog.records if str(dest) in r.getMessage()] == ["WARNING"]


@pytest.mark.parametrize("where", ["projects_root_is_a_file", "staging_refused"])
def test_a_setup_failure_is_typed_and_never_clones(tmp_path, monkeypatch, where):
    from ouroboros import project_sources

    projects = tmp_path / "projects"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(projects))
    if where == "projects_root_is_a_file":
        projects.write_text("not a folder\n", encoding="utf-8")
    else:
        projects.mkdir()
        mkdir = os.mkdir

        def refuse_inside(path, *args, **kwargs):
            if pathlib.Path(path).parent == projects:
                _refuse()
            return mkdir(path, *args, **kwargs)

        monkeypatch.setattr(os, "mkdir", refuse_inside)
    _fake_git(monkeypatch, lambda *_args: pytest.fail("no clone without its staging"))
    path, code, detail = project_sources.clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == ("", "clone_failed") and "staging folder" in detail
    if where == "projects_root_is_a_file":
        assert projects.read_text(encoding="utf-8") == "not a folder\n"
    else:
        assert os.listdir(projects) == []


def test_a_staging_that_could_not_be_removed_is_logged(tmp_path, monkeypatch, caplog, projects):
    """Removal is best effort: a staging still present after it is named in the log, and nothing else is touched."""
    from ouroboros import force_remove
    from ouroboros.project_sources import clone_project_repo

    monkeypatch.setattr(force_remove, "force_rmtree", lambda _path: None)  # a removal the system refused
    _fake_git(monkeypatch, lambda label, checkout: (_write_checkout(checkout, label),
                                                    subprocess.CompletedProcess([], 128, "", "fatal: early EOF"))[1])
    with caplog.at_level("WARNING", logger="ouroboros.project_sources"):
        path, code, _ = clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == ("", "clone_failed")
    [left] = os.listdir(projects)
    assert left != "seed" and (projects / left).is_dir()
    assert [record.levelname for record in caplog.records if str(projects / left) in record.getMessage()] == ["WARNING"]


def test_concurrent_source_promotions_register_one_cloned_folder(tmp_path, monkeypatch, projects):
    """Through the real resolver: the winner registers its folder; the loser reads ``exists`` and registers nothing."""
    from types import SimpleNamespace

    from ouroboros.projects_registry import get_project
    from ouroboros.promotion_source import resolve_promote_source

    data, repo = tmp_path / "data", tmp_path / "repo"
    data.mkdir()
    repo.mkdir()
    dest = projects / "seed"
    registry = data / "state" / "projects.json"
    after_winner = {}

    def outcome(label):
        if label == "b":
            after_winner["bytes"] = registry.read_bytes()  # the winner registered before the loser is released
        return _DONE

    ctx = SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo)
    results, intact = _two_preparations(monkeypatch, lambda _label: resolve_promote_source(ctx, _SEED_URL, "seed"),
                                        release_first="a", outcome=outcome)
    assert results["a"][0] == str(dest) and results["a"][2:] == ("", "seed", True)
    folder, _, error, pid, created = results["b"]
    assert (folder, pid, created) == ("", "seed", False) and error.startswith("exists: ")
    assert registry.read_bytes() == after_winner["bytes"]
    row = get_project(data, "seed")
    assert (row["working_dir"], row["provenance"], row["clone_url"]) == (str(dest), "cloned", _SEED_URL)
    assert intact == {"a": True, "b": True} and _whole(dest, "a") and os.listdir(projects) == ["seed"]


_REAL_ROWS = {f"row-{index:02d}.txt": (f"row {index}\n" * 20).encode("utf-8") for index in range(30)}
_REAL_ROWS.update({"package.json": b'{"scripts":{"build":"echo synthetic"}}', "Makefile": b"all:"})


def _git(*args, cwd=None) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def _local_seed(tmp_path, monkeypatch) -> pathlib.Path:
    """A real repository holding ``_REAL_ROWS`` that the https ``_SEED_URL`` reaches through ``insteadOf`` in an
    isolated global configuration: real git, no network."""
    work = seeded_repository(tmp_path / "work", _REAL_ROWS)
    config_file = tmp_path / "gitconfig"
    config_file.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config_file))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("GIT_CONFIG_COUNT", raising=False)
    _git("config", "--file", str(config_file), f"url.{work.as_uri()}.insteadOf", _SEED_URL)
    return work


def _assert_whole_real_checkout(dest: pathlib.Path, work: pathlib.Path) -> None:
    assert _git("rev-parse", "HEAD", cwd=dest) == _git("rev-parse", "HEAD", cwd=work)
    assert _git("status", "--porcelain", cwd=dest) == ""
    assert {path.name for path in dest.iterdir()} == {".git", *_REAL_ROWS}
    assert all((dest / name).read_bytes() == data for name, data in _REAL_ROWS.items())


def _post_project(drive, repo, body):
    import asyncio
    import json

    from ouroboros.gateway.projects import api_projects_create

    async def payload():
        return body

    request = types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace(
        drive_root=drive, repo_dir=repo)), json=payload)
    response = asyncio.run(api_projects_create(request))
    return response.status_code, json.loads(response.body)


@pytest.mark.parametrize("door", ["http", "promotion"])
@pytest.mark.parametrize(("conflict", "reason"), [
    ("data_alias", "data drive"), ("destination", "data drive"), ("staging", "system repo"),
    ("temporary", "working-copy"), ("unmapped", "execution domain"),
])
def test_clone_entries_refuse_before_writing_any_conflicting_allocation(tmp_path, monkeypatch, door, conflict, reason):
    from ouroboros import project_sources, work_domain
    from ouroboros.projects_registry import get_reserved_project
    from ouroboros.promotion_source import resolve_promote_source

    # The request's drive/repo are distinct from config.DATA_DIR and config.REPO_DIR. A clone
    # checks both concrete addresses, including an occupied destination holding protected data.
    data, repo, root = (tmp_path / leaf for leaf in ("profile-data", "system", "new-projects"))
    if conflict == "data_alias":
        root = tmp_path / "PROFILE-DATA" / "new-projects"
    if conflict == "destination":
        data = root / "seed" / "private-data"
    if conflict == "staging":
        monkeypatch.setattr(project_sources, "uuid", types.SimpleNamespace(
            uuid4=lambda: types.SimpleNamespace(hex="fixed")))
        repo = root / ".clone-fixed" / "system"
    if conflict == "temporary":
        monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(root / "seed"))
    if conflict == "unmapped":
        monkeypatch.setattr(work_domain, "managed", lambda: True)
    data.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    before = sorted(root.iterdir()) if root.exists() else None
    _fake_git(monkeypatch, lambda *_args: pytest.fail("Git clone must not run for an unusable allocation"))
    if door == "http":
        status, body = _post_project(data, repo, {"id": "seed", "git_url": _SEED_URL})
        assert status == 400 and body["error_code"] == "work_root_unavailable", (status, body)
        detail = body["error"]
    else:
        ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo)
        folder, note, error, pid, created = resolve_promote_source(ctx, _SEED_URL, "seed")
        assert (folder, note, pid, created) == ("", "", "seed", False)
        code, _, detail = error.partition(": ")
        assert code == "work_root_unavailable", error
    assert reason in detail
    assert "Settings → Agents → More: subagent limits and folders → Folder for new projects" in detail
    assert "work_root_unavailable" not in detail and str(tmp_path) not in detail
    assert get_reserved_project(data, "seed") is None and not (data / "state" / "projects.json").exists()
    assert (sorted(root.iterdir()) if root.exists() else None) == before


@pytest.mark.parametrize("door", ["http", "promotion"])
def test_clone_entries_accept_a_separate_child_of_the_same_parent(tmp_path, monkeypatch, door):
    from ouroboros.projects_registry import get_project
    from ouroboros.promotion_source import resolve_promote_source

    source = _local_seed(tmp_path, monkeypatch)
    root = tmp_path / "volume"
    data, repo = root / "data", root / "system"
    for guard in (data, repo):
        guard.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    if door == "http":
        status, body = _post_project(data, repo, {"id": "seed", "git_url": _SEED_URL})
        assert status == 200 and body["project"]["created"], (status, body)
    else:
        ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo)
        folder, _, error, pid, created = resolve_promote_source(ctx, _SEED_URL, "seed")
        assert (folder, error, pid, created) == (str(root / "seed"), "", "seed", True)
    row = get_project(data, "seed")
    assert (row["working_dir"], row["provenance"], row["clone_url"]) == (str(root / "seed"), "cloned", _SEED_URL)
    _assert_whole_real_checkout(root / "seed", source)
    assert {path.name for path in root.iterdir()} == {"data", "system", "seed"}


def test_http_clone_persists_source_in_first_registration(tmp_path, monkeypatch, projects):
    from ouroboros import projects_registry as registry

    data, repo = tmp_path / "data", tmp_path / "system"
    data.mkdir()
    repo.mkdir()
    dest = projects / "seed"

    def clone(_label, checkout):
        assert registry.get_reserved_project(data, "seed", strict=True) is None
        _write_checkout(checkout, "seed")
        return _DONE

    def unavailable_update(*args, **kwargs):
        raise OSError("synthetic interruption after project registration")

    _fake_git(monkeypatch, clone)
    monkeypatch.setattr(registry, "update_project", unavailable_update)
    status, body = _post_project(data, repo, {"id": "seed", "git_url": _SEED_URL})
    row = registry.get_reserved_project(data, "seed", strict=True)
    assert row is not None
    assert (row["working_dir"], row.get("provenance"), row.get("clone_url")) == (str(dest), "cloned", _SEED_URL)
    assert row.get("trusted_at") and _whole(dest, "seed")
    source = {key: row[key] for key in ("working_dir", "provenance", "clone_url", "trusted_at")}
    assert status == 200 and body["project"]["created"] is True, (status, body)
    assert {key: body["project"].get(key) for key in source} == source

    registry_path = data / "state" / "projects.json"
    before_replay = registry_path.read_bytes()
    status, body = _post_project(data, repo, {"id": "seed"})
    assert status == 200 and body["project"]["created"] is False, (status, body)
    assert {key: body["project"].get(key) for key in source} == source
    assert registry_path.read_bytes() == before_replay


@pytest.mark.parametrize("failure", ["root", "root_around_data", "temporary_target", "git", "disk"])
def test_explicit_new_folder_failure_never_registers_a_room(tmp_path, monkeypatch, failure):
    from ouroboros import subagent_worktrees, work_domain
    from ouroboros.projects_registry import get_reserved_project

    data, repo = tmp_path / "data", tmp_path / "system"
    data.mkdir()
    repo.mkdir()
    root = data / "projects" if failure == "root" else tmp_path / "projects"
    if failure == "root_around_data":
        root = tmp_path
    if failure == "temporary_target":
        monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(root / "seed"))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    original_git, original_dirs = subagent_worktrees._git, work_domain.make_dirs

    def git(folder, *argv):
        assert get_reserved_project(data, "seed") is None, "initializing Git must not already have published the room"
        if failure == "git" and argv[0] == "-c":
            assert (folder / ".git").is_dir()
            raise OSError("synthetic internal Git diagnostic")
        if failure in ("root", "root_around_data", "temporary_target"):
            pytest.fail("Git must not run for an unusable allocation")
        return original_git(folder, *argv)

    def make_dirs(folder, **kwargs):
        assert folder == root
        if failure == "disk":
            raise PermissionError("synthetic internal disk diagnostic")
        return original_dirs(folder, **kwargs)

    monkeypatch.setattr(subagent_worktrees, "_git", git)
    monkeypatch.setattr(work_domain, "make_dirs", make_dirs)
    status, body = _post_project(data, repo, {"id": "seed", "with_workspace": True})
    expected = ((500, "workspace_provisioning_failed") if failure in ("git", "disk") else (400, "work_root_unavailable"))
    assert (status, body["error_code"]) == expected and "Folder for new projects" in body["error"]
    if failure in ("root", "root_around_data"):
        protected = "data drive" if failure == "root" else "system repo"
        assert body["error"].startswith(f"The folder for new projects would overlap the Ouroboros {protected}")
    assert "synthetic internal" not in body["error"] and "project" not in body
    assert get_reserved_project(data, "seed") is None and not (data / "state" / "projects.json").exists()
    assert not (root / "seed").exists()
    if failure not in ("root_around_data", "git"):
        assert not root.exists()
    if failure == "git":
        assert not list(root.iterdir())


def test_explicit_new_folder_registers_a_ready_checkout_in_the_docker_image_layout(tmp_path, monkeypatch):
    from ouroboros.projects_registry import get_project

    repo, data, root = (tmp_path / leaf for leaf in ("body/repo", "data", "work/projects"))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    status, body = _post_project(data, repo, {"id": "seed", "name": "New project", "with_workspace": True})
    assert status == 200 and body["project"]["created"], (status, body)
    project = get_project(data, "seed")
    folder = root / "New-project"
    assert (project["working_dir"], project["provenance"], project["clone_url"], project["trusted_at"]) == (
        str(folder), "genesis", "", "")
    assert _git("rev-parse", "--show-toplevel", cwd=folder) and _git("rev-parse", "HEAD", cwd=folder)
    assert _git("status", "--porcelain", cwd=folder) == ""


def _check_mapped_first_task(data, repo, dest, monkeypatch, calls, expected_manifests):
    import asyncio
    import json
    import supervisor.workers as workers
    from ouroboros.gateway.projects import api_project_folder
    from ouroboros.workspace_admission import room_chat_lens_dir
    from tests.test_project_admission_mapped import GIT_PROBE
    from tests.test_work_domain import service_effects_on

    request = types.SimpleNamespace(app=types.SimpleNamespace(state=types.SimpleNamespace(
        drive_root=data, repo_dir=repo)), path_params={"project_id": "seed"}, method="GET")
    queue = []
    monkeypatch.setattr(workers, "DRIVE_ROOT", data)
    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo, enqueue_task=queue.append,
                                load_state=lambda: {"owner_chat_id": 1}, persist_queue_snapshot=lambda **kw: True,
                                send_with_budget=lambda *_a, **_kw: None)
    with service_effects_on(dest.parent.parent, allowed_opens=(str(dest.parent.parent),)) as seen:
        assert room_chat_lens_dir(data, "seed", system_repo_dir=repo) == (str(dest), "")
        view = asyncio.run(api_project_folder(request))
        assert view.status_code == 200 and json.loads(view.body)["folder"]["state"] == "usable", view.body
        assert (GIT_PROBE, str(dest)) in [(a, cwd) for a, cwd, _ in calls]
        calls.clear()
        result = workers.promote_chat_to_task({"task_id": "first", "objective": "Read the project",
                                               "project_id": "seed", "chat_id": 1}, ctx)
        assert result["status"] == "scheduled", result
        [task] = queue
        assert task["workspace_root"] == str(dest)
        manifests = task["metadata"]["workspace_preflight"]["manifests"]
        assert {entry["path"]: entry["scripts"] for entry in manifests} == expected_manifests
        assert (GIT_PROBE, str(dest)) in [(a, cwd) for a, cwd, _ in calls]
    assert not seen, seen


@pytest.mark.parametrize("door", ["http_clone", "promotion", "http_genesis", "automatic_genesis"])
@pytest.mark.parametrize("view", ["cannot_traverse", "different_volume"])
def test_mapped_allocation_requires_service_visibility_before_git(tmp_path, monkeypatch, deploy, door, view):
    from ouroboros import work_domain
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.projects_registry import create_project, ensure_project_workspace, get_reserved_project
    from ouroboros.promotion_source import resolve_promote_source

    root, backend, data, repo = (tmp_path / name for name in ("projects", "executor", "data", "repo"))
    for directory in (root, backend, data, repo):
        directory.mkdir()
    deploy((root, str(backend)))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    assert work_domain.managed()
    calls = []

    def execute(argv, **_kwargs):
        calls.append(list(argv))
        if argv[:2] == ["test", "-e"]:
            return subprocess.CompletedProcess(argv, 1)
        assert view == "different_volume" and argv[0] == "mkdir", argv
        path = pathlib.Path(argv[-1])
        assert path.is_relative_to(backend)
        path.mkdir(parents="-p" in argv, exist_ok="-p" in argv)
        return subprocess.CompletedProcess(argv, 0)

    monkeypatch.setattr(work_domain, "run_in_work", execute)
    if view == "cannot_traverse":
        def deny_child(_directory, name):
            raise PermissionError(errno.EACCES, "synthetic service permissions", name)

        monkeypatch.setattr(work_domain, "_final_lstat", deny_child)
        # The mount metadata is visible but a child lookup is denied. Only the generic
        # executor-backed reader can report that the name is free.
        assert stat.S_ISDIR(work_domain.lstat(root, pinned=True).st_mode)
        assert not work_domain.exists(root / "seed")
        assert calls == [["test", "-e", str(backend / "seed")]]
        calls.clear()

    before = None
    if door == "promotion":
        ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo)
        folder, note, error, pid, created = resolve_promote_source(ctx, _SEED_URL, "seed")
        assert (folder, note, pid, created) == ("", "", "seed", False)
        assert error.startswith("work_root_unavailable: ") and "new project location" in error
    elif door == "automatic_genesis":
        create_project(data, "seed", name="seed")
        before = get_reserved_project(data, "seed")
        with pytest.raises(WorkRootUnavailable, match="new project location"):
            ensure_project_workspace(data, "seed", repo)
    else:
        source = {"git_url": _SEED_URL} if door == "http_clone" else {"with_workspace": True}
        status, answer = _post_project(data, repo, {"id": "seed", **source})
        assert status == 400 and answer["error_code"] == "work_root_unavailable", answer
        assert "new project location" in answer["error"]
    assert get_reserved_project(data, "seed") == before
    assert not list(root.iterdir())
    if view == "cannot_traverse":
        assert not calls and not list(backend.iterdir())
    else:
        assert [argv[0] for argv in calls] == ["mkdir", "mkdir"]
        [claim] = backend.iterdir()
        assert claim.is_dir() and not list(claim.iterdir())


@pytest.mark.parametrize("entry", ["clone", "occupied_on_publish", "publish_unavailable", "unknown_exit",
                                   "parent_refused", "staging_timeout", "git_timeout_cleanup_refused",
                                   "publish_refused_cleanup_timeout", "publish_timeout_after_move",
                                   "publish_unknown_exit_after_move", "publish_missing_receipt", "missing_python",
                                   "explicit_genesis", "automatic_genesis", "genesis_timeout", "genesis_unconfirmed"])
def test_mapped_allocations_only_use_the_work_executor(tmp_path, monkeypatch, entry, deploy):
    from ouroboros import work_domain
    from ouroboros.genesis_project import remove_genesis_project
    from ouroboros.projects_registry import create_project, ensure_project_workspace, get_reserved_project

    seed = _local_seed(tmp_path, monkeypatch)
    data, repo, mapping = (tmp_path / leaf for leaf in ("private-data", "system", "mapped"))
    data.mkdir()
    mapping.mkdir()
    backend = tmp_path / "executor-volume"
    backend.symlink_to(mapping, target_is_directory=True)  # the same volume at a genuinely different address
    root, calls = mapping / "projects", []
    dest = root / "seed"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    deploy((mapping, str(backend)))
    assert work_domain.managed()

    def refused():
        exc = RuntimeError("synthetic executor policy refusal")
        exc.process_not_started = True  # execution_domain._network_none
        raise exc

    def execute(argv, *, cwd=None, env=None, **kw):
        args = list(argv)
        calls.append((args.copy(), cwd, env))
        if cwd is not None:
            assert pathlib.Path(cwd).is_relative_to(mapping)
            cwd = work_domain.container_path(cwd)
            assert pathlib.Path(cwd).is_relative_to(backend)
        if args[0] in ("mkdir", "rm", "python3"):
            for path in args[-2:] if args[0] == "python3" else args[-1:]:
                assert pathlib.Path(path).is_relative_to(backend), args
        if args[0] == "mkdir" and entry == "parent_refused":
            refused()
        if args[0] == "git":
            assert 0 < kw["timeout_sec"] <= 30
            if entry == "genesis_unconfirmed":
                return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"", backend_settled=False,
                                             cli_settled=True)
            if entry == "genesis_timeout":
                raise subprocess.TimeoutExpired(args, kw["timeout_sec"])
        if args[0] == "rm" and entry == "git_timeout_cleanup_refused":
            refused()
        if args[0] == "rm" and entry == "publish_refused_cleanup_timeout":
            raise subprocess.TimeoutExpired(args, 120)
        if args[:2] == ["env", "LC_ALL=C"]:
            assert cwd == str(backend / "projects" / "seed")
            result = subprocess.run(args, cwd=cwd, capture_output=True, check=True)
            # In this test Git resolves the backend alias back to the host spelling.
            # A real container prints the same directory in the container namespace.
            assert result.stdout.splitlines() == [b"false", os.fsencode(dest)]
            result.stdout = b"false\n" + os.fsencode(cwd) + b"\n"
            return result
        if args[0] == "env":
            assert args[:3] == ["env", "GIT_TERMINAL_PROMPT=0", "GIT_ASKPASS="] and not env
            assert args[-3:] == ["--", _SEED_URL, "."]
            args[-2] = str(seed)  # no server contact, actual Git builds the staging repository
            if entry == "unknown_exit":
                return types.SimpleNamespace(returncode=0, stdout=b"", stderr=b"", backend_settled=False,
                                             cli_settled=True)
            if entry == "git_timeout_cleanup_refused":
                raise subprocess.TimeoutExpired(args, 900)
        if args[0] == "python3" and entry == "occupied_on_publish":
            (backend / "projects" / "seed").mkdir()  # a different claimant; even an EMPTY directory counts
            occupied.append(_entry_fact(dest))
        if args[0] == "python3" and entry == "publish_unavailable":
            return subprocess.CompletedProcess(args, 2, b"", b"")
        if args[0] == "python3" and entry == "missing_python":
            return subprocess.CompletedProcess(args, 127, b"", b"")
        if args[0] == "python3" and entry == "publish_refused_cleanup_timeout":
            refused()
        if args[0] == "python3" and entry == "publish_missing_receipt":
            return subprocess.CompletedProcess(args, 137, b"", b"")
        if args[0] == "python3" and sys.platform != "linux":
            # On Linux exercise the actual no-replace helper. Else simulate its receipt with native publication.
            moved = sources._publish(*map(pathlib.Path, args[-2:]))
            result = subprocess.CompletedProcess(args, 0 if moved else 17, b"", b"")
        else:
            result = subprocess.run(args, cwd=cwd, capture_output=True, timeout=60)
        if args[0] == "mkdir" and pathlib.Path(args[-1]).name.startswith(".clone-") and entry == "staging_timeout":
            assert result.returncode == 0
            raise subprocess.TimeoutExpired(args, 120)
        if args[0] == "python3" and entry in ("publish_timeout_after_move", "publish_unknown_exit_after_move"):
            assert result.returncode == 0  # actual move succeeds, caller loses the receipt or exit confirmation
            if entry == "publish_timeout_after_move":
                raise subprocess.TimeoutExpired(args, 30)
            result.backend_settled = False
        return result

    import ouroboros.project_sources as sources

    occupied = []
    monkeypatch.setattr(work_domain, "run_in_work", execute)
    monkeypatch.setattr(work_domain, "local_runner", lambda *_: pytest.fail("host Git"))
    monkeypatch.setattr(sources, "subprocess", types.SimpleNamespace(run=lambda *_a, **_k: pytest.fail("host Git"),
                                                                    TimeoutExpired=subprocess.TimeoutExpired))
    if entry in ("genesis_timeout", "genesis_unconfirmed"):
        status, answer = _post_project(data, repo, {"id": "seed", "with_workspace": True})
        assert status == 500 and answer["error_code"] == "workspace_provisioning_failed", answer
        assert get_reserved_project(data, "seed") is None
        settled = entry == "genesis_timeout"
        assert [args[0] for args, _, _ in calls] == ["mkdir", "mkdir", "git", *(["rm"] if settled else [])]
        assert list(root.iterdir()) == ([] if settled else [dest])
        return
    if entry == "explicit_genesis":
        status, answer = _post_project(data, repo, {"id": "seed", "with_workspace": True})
        assert status == 200, answer
        assert get_reserved_project(data, "seed")["provenance"] == "genesis"
    elif entry == "automatic_genesis":
        create_project(data, "seed")
        assert ensure_project_workspace(data, "seed", repo) == str(dest)
    else:
        status, answer = _post_project(data, repo, {"id": "seed", "git_url": _SEED_URL})
        failures = {
            "parent_refused": ("staging folder", ["mkdir"], "absent"),
            "staging_timeout": ("staging folder may already exist", ["mkdir", "mkdir"], "staging"),
            "git_timeout_cleanup_refused": ("clone timed out after 900s", ["mkdir", "mkdir", "env", "rm"], "staging"),
            "publish_refused_cleanup_timeout": ("refused to publish", ["mkdir", "mkdir", "env", "python3", "rm"], "staging"),
            "publish_timeout_after_move": ("checkout may already exist", ["mkdir", "mkdir", "env", "python3"], "checkout"),
            "publish_unknown_exit_after_move": ("checkout may already exist", ["mkdir", "mkdir", "env", "python3"], "checkout"),
            "publish_missing_receipt": ("checkout may already exist", ["mkdir", "mkdir", "env", "python3"], "staging"),
        }
        if entry in failures:
            message, expected, leftovers = failures[entry]
            assert status == 400 and answer["error_code"] == "clone_failed" and message in answer["error"], answer
            assert [args[0] for args, _, _ in calls] == expected
            assert get_reserved_project(data, "seed") is None
            if leftovers == "checkout":
                _assert_whole_real_checkout(dest, seed)
                assert list(root.iterdir()) == [dest]
            elif leftovers == "staging":
                [remaining] = root.iterdir()
                assert remaining.name.startswith(".clone-")
            else:
                assert not root.exists()
            return
        if entry == "occupied_on_publish":
            assert status == 400 and answer["error_code"] == "exists" and _entry_fact(dest) == occupied[0]
            assert [args[0] for args, _, _ in calls] == ["mkdir", "mkdir", "env", "python3", "rm"]
            assert list(root.iterdir()) == [dest] and get_reserved_project(data, "seed") is None
            return
        if entry in ("publish_unavailable", "missing_python"):
            hint = "no-replace rename" if entry == "publish_unavailable" else "Python 3"
            assert status == 400 and answer["error_code"] == "clone_failed" and hint in answer["error"], answer
            assert [args[0] for args, _, _ in calls] == ["mkdir", "mkdir", "env", "python3", "rm"]
            assert not list(root.iterdir()) and get_reserved_project(data, "seed") is None
            return
        if entry == "unknown_exit":
            assert status == 400 and answer["error_code"] == "clone_failed" and "did not confirm" in answer["error"]
            assert [args[0] for args, _, _ in calls] == ["mkdir", "mkdir", "env"]
            [remaining] = root.iterdir()
            assert remaining.name.startswith(".clone-") and get_reserved_project(data, "seed") is None
            return
        assert status == 200, answer
        _assert_whole_real_checkout(dest, seed)
    row = get_reserved_project(data, "seed")
    assert row["working_dir"] == str(dest) and (dest / ".git" / "HEAD").is_file()
    assert [args[0] for args, _, _ in calls] == (
        ["mkdir", "mkdir", "env", "python3"] if entry == "clone" else ["mkdir", "mkdir", "git", "git", "git"])
    expected = {"package.json": ["build"], "Makefile": ["all"]} if entry == "clone" else {}
    _check_mapped_first_task(data, repo, dest, monkeypatch, calls, expected)
    if entry == "explicit_genesis":
        assert not remove_genesis_project(str(root), projects_root=root)
        assert remove_genesis_project(str(dest), projects_root=root) and not dest.exists()
        assert calls[-1][0] == ["rm", "-rf", "--", str(backend / "projects" / "seed")]


@pytest.mark.parametrize("status", [126, 127])
def test_mapped_publish_reports_python_launch_failure(tmp_path, monkeypatch, status):
    from ouroboros import project_sources, work_domain

    monkeypatch.setattr(work_domain, "run", lambda argv, **_: subprocess.CompletedProcess(argv, status))
    with pytest.raises(OSError, match="Python 3 .* work container"):
        project_sources._publish_in_work(tmp_path / "staging", tmp_path / "project")


def test_two_real_git_clones_of_one_repository_publish_one_whole_checkout(tmp_path, monkeypatch, projects):
    """Real git: both clones finish before either publishes. One whole checkout of the source HEAD with an
    ordinary clone's folder mode under the same umask; the other ``exists``."""
    from ouroboros import project_sources

    work = _local_seed(tmp_path, monkeypatch)
    plain = tmp_path / "plain"
    _git("clone", "-q", _SEED_URL, str(plain))
    dest = projects / "seed"
    both_cloned = threading.Barrier(2, timeout=60)

    def run(argv, **kwargs):
        proc = subprocess.run(argv, **kwargs)
        both_cloned.wait()  # neither publishes before both checkouts are whole
        return proc

    monkeypatch.setattr(project_sources, "subprocess",
                        types.SimpleNamespace(run=run, TimeoutExpired=subprocess.TimeoutExpired))
    results = {}
    threads = [threading.Thread(target=lambda label=label: results.__setitem__(
        label, project_sources.clone_project_repo(_SEED_URL, "seed"))) for label in "ab"]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=120)
            assert not thread.is_alive()
    finally:
        both_cloned.abort()
        for thread in threads:
            if thread.ident is not None:
                thread.join()
    assert sorted(code for _, code, _ in results.values()) == ["", "exists"], results
    assert [path for path, code, _ in results.values() if not code] == [str(dest)]
    _assert_whole_real_checkout(dest, work)
    assert stat.S_IMODE(dest.stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)
    assert os.listdir(projects) == ["seed"]


@pytest.mark.skipif(sys.platform != "darwin", reason="a macOS access-control list")
def test_a_published_clone_keeps_the_projects_roots_inherited_access_list_like_a_plain_clone(tmp_path, monkeypatch,
                                                                                               projects):
    """An access entry the projects root passes only to its direct children reaches a published clone exactly as
    it reaches an ordinary ``git clone`` made there: the checkout is that direct child, never a nested folder."""
    from ouroboros.project_sources import clone_project_repo

    work = _local_seed(tmp_path, monkeypatch)
    entry = "everyone deny writeextattr,directory_inherit,limit_inherit"
    if subprocess.run(["/bin/chmod", "+a", entry, str(projects)], capture_output=True).returncode:
        pytest.skip("this volume keeps no access-control list")

    def access(path):
        return subprocess.run(["/bin/ls", "-led", str(path)], check=True, capture_output=True,
                              text=True).stdout.splitlines()[1:]

    plain = projects / "plain"
    _git("clone", "-q", _SEED_URL, str(plain))
    assert access(plain) == [" 0: group:everyone inherited deny writeextattr"]
    path, code, _ = clone_project_repo(_SEED_URL, "seed")
    assert (path, code) == (str(projects / "seed"), "")
    assert access(projects / "seed") == access(plain)
    assert stat.S_IMODE((projects / "seed").stat().st_mode) == stat.S_IMODE(plain.stat().st_mode)
    _assert_whole_real_checkout(projects / "seed", work)
    assert sorted(os.listdir(projects)) == ["plain", "seed"]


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
    with pytest.raises(RuntimeError, match="permanently reserved"):
        create_project(data, "p1", name="Resurrected")
    assert folder.is_dir()  # the folder is NEVER touched by delete


# --- fs/dirs confinement ------------------------------------------------------------

@pytest.mark.parametrize("jailed", [False, True])
def test_api_fs_dirs_starts_at_home_or_jail_and_browses_above_home(tmp_path, monkeypatch, jailed):
    import asyncio
    import json

    from ouroboros.gateway.projects import api_fs_dirs

    class _Req:
        def __init__(self, path=""):
            self.query_params = {"path": path} if path else {}

    # Windows temp directories may themselves be under the user's home.
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: home))
    jail = tmp_path / "jail"
    jail.mkdir()
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    if jailed:
        monkeypatch.setenv("OUROBOROS_USER_FILES_ROOT", str(jail))
    start = (jail if jailed else home).resolve()
    target = start / "project"
    target.mkdir()

    def browse(path=""):
        response = asyncio.run(api_fs_dirs(_Req(path)))
        return response.status_code, json.loads(response.body)

    status, payload = browse()
    assert status == 200 and payload["path"] == str(start)
    assert payload["selectable"] is jailed
    assert payload["parent"] == ("" if jailed else str(tmp_path.resolve()))
    assert payload["dirs"] == [{"name": "project", "path": str(target), "is_git": False}]
    assert payload["truncated"] is False
    assert browse(str(target))[1]["selectable"] is True
    assert browse(str(start / "not-created"))[0] == 404
    if jailed:
        # Existing and missing paths outside the jail get the same answer.
        outside = browse(str(tmp_path))
        assert outside[0] == 400 and "confined" in outside[1]["error"]
        assert browse(str(tmp_path / "not-created")) == outside
        link = jail / "outside-link"
        try:
            link.symlink_to(home, target_is_directory=True)
        except OSError:
            return  # Windows may require Developer Mode or elevation.
        assert browse(str(link)) == outside
        assert browse()[1]["dirs"] == payload["dirs"]
    else:
        assert browse(payload["parent"])[1]["selectable"] is True
        root = str(tmp_path.anchor)
        status, at_root = browse(root)
        assert status == 200 and at_root["selectable"] is False
        if os.name == "nt":
            assert at_root["parent"] == "/"
            status, drives = browse(at_root["parent"])
            assert status == 200 and drives["path"] == "" and drives["selectable"] is False
            assert root.casefold() in {entry["path"].casefold() for entry in drives["dirs"]}
        else:
            assert at_root["parent"] == ""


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


@pytest.fixture
def project_picker_request(tmp_path, monkeypatch):
    from types import SimpleNamespace

    data, repo = tmp_path / "data", tmp_path / "system"
    data.mkdir()
    repo.mkdir()
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)

    class Request:
        app = SimpleNamespace(state=SimpleNamespace(drive_root=data, repo_dir=repo))
        path_params = {"project_id": "picker"}

        def __init__(self, method, body=None, path=""):
            self.method = method
            self.body = body
            self.query_params = {"path": path}

        async def json(self):
            return self.body

    return Request, data


@pytest.mark.parametrize("surface", ["create", "choose"])
@pytest.mark.parametrize("case", ["unchanged", "replaced", "api_alias", "changed_in_workspace_validation"])
def test_project_save_keeps_the_picker_address(tmp_path, monkeypatch, project_picker_request, surface, case):
    import asyncio
    import json

    from ouroboros import project_sources, workspace_admission
    from ouroboros.gateway.projects import api_fs_dirs, api_project_folder, api_projects_create
    from ouroboros.projects_registry import create_project, get_project

    Request, data = project_picker_request
    picked, other = tmp_path / "picked", tmp_path / "other"
    picked.mkdir()
    other.mkdir()
    reply = asyncio.run(api_fs_dirs(Request("GET", path=str(picked))))
    assert reply.status_code == 200
    listing = json.loads(reply.body)
    assert listing["selectable"] and listing["path"] == str(picked.resolve())
    body = {"path": listing["path"]}
    if case != "api_alias":
        body["from_picker"] = True
    if surface == "choose":
        create_project(data, "picker")
        before = get_project(data, "picker")
        current = asyncio.run(api_project_folder(Request("GET")))
        assert current.status_code == 200
        body.update(action="choose", expected=json.loads(current.body)["folder"]["expected"])
        endpoint = api_project_folder
    else:
        before = None
        body["id"] = "picker"
        endpoint = api_projects_create

    if case in {"replaced", "api_alias"}:
        picked.rmdir()
        try:
            picked.symlink_to(other, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"directory links unavailable: {exc}")
    if case == "replaced":
        if surface == "create":
            body["init_git"] = True

        def stopped_before_git(*args, **kwargs):
            pytest.fail("stale picker path reached Git")

        monkeypatch.setattr(project_sources, "attach_snapshot_init", stopped_before_git)
        monkeypatch.setattr(workspace_admission, "validate_project_workspace", stopped_before_git)
    elif case == "changed_in_workspace_validation":
        monkeypatch.setattr(workspace_admission, "validate_project_workspace", lambda *a, **kw: other.resolve())

    reply = asyncio.run(endpoint(Request("POST", body)))
    payload = json.loads(reply.body)
    saved = get_project(data, "picker")
    if case in {"unchanged", "api_alias"}:
        assert reply.status_code == 200 and saved["working_dir"] == str(picked.resolve())
    else:
        assert reply.status_code == 400 and "select it again" in payload["error"]
        if surface == "choose":
            assert payload["reason_code"] == "invalid_folder"
        assert saved == before


@pytest.mark.parametrize("init_git", [False, True])
def test_project_create_reports_unsettled_workspace_before_registration(
    tmp_path, monkeypatch, project_picker_request, init_git,
):
    import asyncio
    import json

    from ouroboros import project_sources, workspace_admission
    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.projects_registry import get_project
    from ouroboros.work_domain import WorkDomainUnsettled

    Request, data = project_picker_request
    picked = tmp_path / "picked"
    picked.mkdir()

    def unsettled(*args, **kwargs):
        raise WorkDomainUnsettled("Git check has not confirmed exit")

    snapshots = []

    def take_snapshot(path, *, warnings):
        snapshots.append(path)
        return "", []

    monkeypatch.setattr(project_sources, "attach_snapshot_init", take_snapshot)
    monkeypatch.setattr(workspace_admission, "validate_project_workspace", unsettled)
    reply = asyncio.run(api_projects_create(Request("POST", {
        "id": "picker", "path": str(picked.resolve()), "init_git": init_git,
    })))
    payload = json.loads(reply.body)
    error = payload["error"]
    assert reply.status_code == 503 and "has not confirmed exit" in error
    assert payload["error_code"] == "project_folder_unsettled"
    lead = "A local Git snapshot may already exist. Check the folder before trying again. "
    assert error == (lead if init_git else "") + "Project folder could not be checked: Git check has not confirmed exit"
    assert snapshots == ([picked.resolve()] if init_git else [])
    assert get_project(data, "picker") is None


def test_project_create_reports_unsettled_git_snapshot_before_registration(tmp_path, monkeypatch, project_picker_request):
    import asyncio
    import json

    from ouroboros import work_domain, workspace_admission
    from ouroboros.gateway.projects import api_projects_create
    from ouroboros.projects_registry import get_project

    Request, data = project_picker_request
    picked = tmp_path / "picked"
    picked.mkdir()
    commands = []

    def run_git(argv, **kwargs):
        commands.append(argv)
        assert kwargs["cwd"] == str(picked.resolve())
        if "commit" in argv:
            raise work_domain.WorkDomainUnsettled("Git commit has not confirmed exit")
        if "--git-dir=." in argv:
            return subprocess.CompletedProcess(argv, 128, b"", b"fatal: not a git repository: '.'\n")
        if "--show-toplevel" in argv:
            return subprocess.CompletedProcess(argv, 128, b"", b"fatal: not a git repository (or any parent): .git\n")
        return subprocess.CompletedProcess(argv, 0, b"", b"")

    def unexpected_check(*args, **kwargs):
        pytest.fail("unsettled snapshot reached final validation")

    monkeypatch.setattr(work_domain, "run", run_git)
    monkeypatch.setattr(workspace_admission, "validate_project_workspace", unexpected_check)
    reply = asyncio.run(api_projects_create(Request("POST", {
        "id": "picker", "path": str(picked.resolve()), "init_git": True,
    })))
    assert [i for i, command in enumerate(commands) if "commit" in command] == [len(commands) - 1]
    payload = json.loads(reply.body)
    error = payload["error"]
    assert reply.status_code == 503 and "Git commit has not confirmed exit" in error
    assert payload["error_code"] == "project_folder_unsettled"
    assert error.startswith("A local Git snapshot may already exist. Check the folder before trying again. ")
    assert get_project(data, "picker") is None


@pytest.mark.parametrize("phase", ["read", "before_clear", "before_choose", "after_choose"])
def test_project_folder_reports_unsettled_check_at_its_write_boundary(
    tmp_path, monkeypatch, project_picker_request, phase,
):
    import asyncio
    import json

    from ouroboros import workspace_admission
    from ouroboros.gateway.projects import api_project_folder
    from ouroboros.projects_registry import create_project, get_project
    from ouroboros.work_domain import WorkDomainUnsettled

    Request, data = project_picker_request
    picked = tmp_path / "picked"
    picked.mkdir()
    path = str(picked.resolve())
    already_bound = phase in {"read", "before_clear"}
    create_project(data, "picker", working_dir=path if already_bound else "")
    current = asyncio.run(api_project_folder(Request("GET")))
    assert current.status_code == 200
    expected = json.loads(current.body)["folder"]["expected"]
    before = get_project(data, "picker")
    checks = 0

    def check(folder, **kwargs):
        nonlocal checks
        assert pathlib.Path(folder) == picked.resolve()
        checks += 1
        if phase == "after_choose" and checks == 1:
            return picked.resolve()
        raise WorkDomainUnsettled("Git check has not confirmed exit")

    monkeypatch.setattr(workspace_admission, "validate_project_workspace", check)
    body = {"action": "clear" if phase == "before_clear" else "choose", "expected": expected, "path": path}
    reply = asyncio.run(api_project_folder(Request("GET" if phase == "read" else "POST", body)))
    payload = json.loads(reply.body)
    if phase == "after_choose":
        assert checks == 2
        assert reply.status_code == 200 and payload["folder"] is None
        assert "Git check has not confirmed exit" in payload["folder_error"]
        assert payload["receipt"]["new"]["working_dir"] == get_project(data, "picker")["working_dir"] == path
    else:
        assert checks == 1
        assert reply.status_code == 503
        assert payload == {
            "error": "Project folder could not be checked: Git check has not confirmed exit",
            "error_code": "project_folder_unsettled",
        }
        assert get_project(data, "picker") == before


def test_project_create_counts_exclusions_in_the_capped_snapshot_receipt(tmp_path, monkeypatch, project_picker_request):
    import asyncio
    import json

    from ouroboros import project_sources
    from ouroboros.gateway.projects import api_projects_create

    Request, _ = project_picker_request
    picked = tmp_path / "picked"
    picked.mkdir()
    skipped = [f"fixture-{i}" for i in range(51)]
    monkeypatch.setattr(project_sources, "attach_snapshot_init", lambda *a, **kw: ("", skipped))
    reply = asyncio.run(api_projects_create(Request("POST", {"id": "picker", "path": str(picked.resolve()), "init_git": True})))
    payload = json.loads(reply.body)
    assert reply.status_code == 200
    assert payload["init_git_skipped"] == skipped[:50]
    assert (payload["init_git_skipped_total"], payload["init_git_skipped_truncated"]) == (51, True)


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

    # The id derived from the source stays with a deleted project; the refusal names the way on.
    from ouroboros.projects_registry import begin_project_deletion, complete_project_deletion

    for retire in (begin_project_deletion, complete_project_deletion):
        retire(data, "myrepo")
        ws5, _, err5, pid5, _ = resolve_promote_source(ctx, str(folder), "")
        assert ws5 == "" and pid5 == "myrepo" and err5.startswith("project_routing_fence:")
        assert "with project_name and without project_id" in err5


def test_a_source_only_start_does_not_take_a_renamed_project(tmp_path, monkeypatch):
    """#6792: the id a source alone chose takes the Project under it while that Project still goes by
    the source's name, or holds the source's folder. A renamed Project without the folder is another
    act's: the start is refused asking for a name or an id, and the room, the folder and the recorded
    No folder stay. A start that names the id stays as it is."""
    from types import SimpleNamespace

    import ouroboros.config as config
    from ouroboros import projects_registry as registry
    from ouroboros.promotion_source import resolve_promote_source

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    ctx = SimpleNamespace(repo_dir=str(tmp_path / "repo"))

    # The reported shape: a Project made as "Shed", renamed to "Orchard", its No folder recorded.
    shed = tmp_path / "shed"
    shed.mkdir()
    registry.create_project(data, "shed", name="Shed")
    registry.update_project(data, "shed", name="Orchard")
    registry.update_project(data, "shed", no_folder={"at": "2026-12-30T00:00:00Z", "by": "owner"})

    ws, _, err, pid, created = resolve_promote_source(ctx, str(shed), "")
    assert (ws, pid, created) == ("", "shed", False)
    assert str(err).startswith("project_source_fence:") and "Orchard" in str(err)
    assert "project_name" in str(err) and "project_id" in str(err)
    row = registry.get_project(data, "shed")
    assert row["name"] == "Orchard" and row.get("no_folder") and not row.get("working_dir")

    # A repeated start of the same source still finds its Project while the name answers.
    garden = tmp_path / "garden"
    garden.mkdir()
    registry.create_project(data, "garden", name="Garden")
    ws2, _, err2, pid2, created2 = resolve_promote_source(ctx, str(garden), "")
    assert (err2, pid2, created2) == ("", "garden", False) and ws2 == str(garden.resolve())
    assert registry.get_project(data, "garden")["name"] == "Garden"

    # A renamed Project that holds the source's folder is that folder's own Project: the start takes it.
    meadow = tmp_path / "meadow"
    meadow.mkdir()
    registry.create_project(data, "meadow", name="Meadow", working_dir=str(meadow.resolve()))
    registry.update_project(data, "meadow", name="Pasture")
    ws3, _, err3, pid3, created3 = resolve_promote_source(ctx, str(meadow), "")
    assert (err3, pid3, created3) == ("", "meadow", False) and ws3 == str(meadow.resolve())
    assert registry.get_project(data, "meadow")["name"] == "Pasture"

    # A start that names the id still selects that room, folder and No folder included.
    ws4, _, err4, pid4, created4 = resolve_promote_source(ctx, str(shed), "shed")
    assert (err4, pid4, created4) == ("", "shed", False) and ws4 == str(shed.resolve())
    named = registry.get_project(data, "shed")
    assert named["name"] == "Orchard" and named["working_dir"] == ws4 and "no_folder" not in named


def test_a_git_source_never_clones_into_a_renamed_project(tmp_path, monkeypatch):
    """#6792: a Git source's id is the clone's own choice; a renamed Project under it is refused
    before any clone runs, and the row stays."""
    from types import SimpleNamespace

    import ouroboros.config as config
    import ouroboros.project_sources as sources
    from ouroboros import projects_registry as registry
    from ouroboros.promotion_source import resolve_promote_source

    def _never_clone(*a, **k):  # pragma: no cover - the fence must prevent this
        raise AssertionError("clone_project_repo must not run on the source fence")

    data = tmp_path / "data"
    data.mkdir()
    monkeypatch.setattr(config, "DATA_DIR", data)
    monkeypatch.setattr(sources, "clone_project_repo", _never_clone)
    ctx = SimpleNamespace(repo_dir=str(tmp_path / "repo"))

    registry.create_project(data, "myrepo", name="MyRepo")
    registry.update_project(data, "myrepo", name="Harvest")

    ws, _, err, pid, created = resolve_promote_source(ctx, "https://example.com/myrepo.git", "")
    assert (ws, pid, created) == ("", "myrepo", False)
    assert str(err).startswith("project_source_fence:") and "Harvest" in str(err)
    assert registry.get_project(data, "myrepo")["name"] == "Harvest"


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

    # An id chosen from a name that only shares it is refused: that room keeps its name and takes no folder.
    one, other = "x" * 64 + " one", "x" * 64 + " other"
    shared = create_project(data, project_id_from_display_name(one), name=one)["id"]
    refused = resolve_promote_source(ctx, str(plain), shared, project_name=other, by_name=True)
    assert refused[2].reason == "project_routing_fence_changed" and refused[4] is False
    assert "Try again by name" in str(refused[2])
    assert (get_project(data, shared)["name"], get_project(data, shared)["working_dir"]) == (one, "")


@pytest.mark.parametrize("name", ["Київ", "x" * 64 + " east"], ids=["non-ascii", "long"])
@pytest.mark.parametrize("rename_at", [None, "before_source", "create_project", "update_project"])
def test_promoted_source_uses_a_named_replacement_only_while_it_answers_to_that_name(tmp_path, monkeypatch, name, rename_at):
    from ouroboros import project_sources, projects_registry as registry
    from ouroboros.project_admission import named_project_view
    from ouroboros.promotion_source import resolve_promote_source

    data = tmp_path / "data"
    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=tmp_path / "repo")
    old = named_project_view(data, name)["project_id"]
    registry.create_project(data, old, name=name)
    registry.begin_project_deletion(data, old)
    registry.complete_project_deletion(data, old)
    prior = registry.get_reserved_project(data, old, strict=True)
    pid = named_project_view(data, name)["project_id"]
    assert pid != old
    registry.create_project(data, pid, name=name, origin="promote_chat_to_task")
    registry.update_project(data, pid, no_folder={"at": "2026-12-22T00:00:00Z", "by": "owner"})
    assert named_project_view(data, name)["project_id"] == pid
    folder = tmp_path / "input"
    folder.mkdir()

    def rename():
        # An explicitly chosen title equal to the id is not the legacy unnamed row.
        return registry.update_project(data, pid, name=pid)

    competing = []
    if rename_at == "before_source":
        competing.append(rename())
        monkeypatch.setattr(project_sources, "validate_attach_path", lambda *a, **k: pytest.fail("source was inspected"))
    elif rename_at:
        original = getattr(registry, rename_at)

        def interleave(*args, **kwargs):
            monkeypatch.setattr(registry, rename_at, original)
            competing.append(rename())
            return original(*args, **kwargs)

        monkeypatch.setattr(registry, rename_at, interleave)

    ws, _, error, effective, created = resolve_promote_source(ctx, str(folder), pid, project_name=name, by_name=True)
    assert effective == pid and not created
    if rename_at:
        assert not ws and error.reason == "project_routing_fence_changed"
        assert "Try again by name" in str(error)
        [renamed] = competing
        assert not renamed["name_is_fallback"] and renamed["working_dir"] == "" and "no_folder" in renamed
        assert registry.get_reserved_project(data, pid, strict=True) == renamed
    else:
        assert not error and ws == str(folder.resolve())
        row = registry.get_reserved_project(data, pid, strict=True)
        assert row["name"] == name and row["working_dir"] == ws and "no_folder" not in row
        assert resolve_promote_source(ctx, str(folder), pid, project_name=name, by_name=True)[2:] == ("", pid, False)
        # Explicit id still selects that room even when the supplied name no longer matches.
        rename()
        assert resolve_promote_source(ctx, str(folder), pid, project_name=name)[2:] == ("", pid, False)
        assert registry.get_reserved_project(data, pid, strict=True)["trusted_at"] == row["trusted_at"]
    assert registry.get_reserved_project(data, old, strict=True) == prior


def test_a_sourced_room_too_long_to_name_answers_only_to_the_title_that_made_it(tmp_path):
    """Its row shows a shortened title, while only the whole title finds it by name."""
    from ouroboros import projects_registry as registry
    from ouroboros.project_admission import named_project_view
    from ouroboros.promotion_source import resolve_promote_source

    data, folder = tmp_path / "data", tmp_path / "input"
    folder.mkdir()
    ctx = types.SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=tmp_path / "repo")
    title, pid = "x" * (registry.PROJECT_NAME_MAX + 1), "x" * 64

    def start(name):
        return resolve_promote_source(ctx, str(folder), pid, project_name=name, by_name=True)[2:]

    assert named_project_view(data, title)["project_id"] == pid and start(title) == ("", pid, True)
    assert registry.get_project(data, pid)["name"] == title[:79] + "…"
    assert named_project_view(data, title)["project"]["id"] == pid and start(title) == ("", pid, False)
    for other in (pid + " east", pid):
        assert named_project_view(data, other)["project"] is None
        error = start(other)[0]  # chosen before that room existed
        assert error.reason == "project_routing_fence_changed" and "Try again by name" in str(error)
    registry.update_project(data, pid, name=pid)  # now a name of its own, which replaces the title
    assert "name_key" not in registry.get_project(data, pid)
    assert named_project_view(data, pid)["project"]["id"] == pid
    assert named_project_view(data, title)["project"] is None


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
