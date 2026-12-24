"""Project allocation uses actual directory identity before creating anything."""
from __future__ import annotations

import errno
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.test_project_folder import _promote
from tests.test_v6590_projects_entry import _fake_git, _post_project

SETTINGS_ROW = "Settings → Agents → More: subagent limits and folders → Folder for new projects"


@pytest.fixture
def allocation(tmp_path, monkeypatch):
    import supervisor.workers as workers
    from ouroboros import workspace_admission

    parent = tmp_path / "projects"
    copies, data, repo = parent / "builds", tmp_path / "data", tmp_path / "system"
    for directory in (copies, data, repo):
        directory.mkdir(parents=True)
    probe = parent / "VolumeProbe"
    probe.touch()
    alternate = parent / "volumeprobe"
    insensitive = alternate.exists() and probe.samefile(alternate)
    probe.unlink()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
    monkeypatch.setattr(workers, "DRIVE_ROOT", data)
    monkeypatch.setattr(workers, "REPO_DIR", repo)
    # The volume's identity still works if canonical spellings are unavailable (e.g. on NTFS).
    monkeypatch.setattr(workspace_admission, "kept_path", lambda path: path)
    return parent, copies, data, repo, insensitive


@pytest.fixture
def git_calls(monkeypatch):
    from ouroboros import subagent_worktrees

    calls = []

    def clone(_label, checkout):
        calls.append(("clone", checkout))
        (checkout / ".git").mkdir()
        return subprocess.CompletedProcess([], 0, "", "")

    def genesis(checkout, *argv):
        calls.append((argv[0], checkout))
        if argv[0] == "init":
            (checkout / ".git").mkdir()
        return subprocess.CompletedProcess([], 0, "1" * 40, "")

    _fake_git(monkeypatch, clone)
    monkeypatch.setattr(subagent_worktrees, "_git", genesis)
    return calls


@pytest.mark.parametrize("door", ["new_folder", "clone", "first_task"])
@pytest.mark.parametrize("spelling", ["case", "symlink", "missing_case", "missing_unicode", "missing_alias"])
def test_refuses_copy_root_alias_before_any_allocation(allocation, git_calls, monkeypatch, door, spelling):
    from ouroboros.projects_registry import create_project, get_reserved_project, list_reserved_projects

    parent, copies, data, repo, insensitive = allocation
    if spelling == "case":
        if not insensitive:
            pytest.skip("Temporary volume distinguishes case")
        root = parent / "Builds"
    elif spelling == "symlink":
        root = parent / "Alias"
        try:
            root.symlink_to(copies, target_is_directory=True)
        except (NotImplementedError, OSError) as exc:
            pytest.skip(f"Directory symbolic links unavailable: {exc}")
    else:
        if spelling == "missing_unicode":
            nfc, nfd = parent / "Café", parent / "Cafe\N{COMBINING ACUTE ACCENT}"
            nfc.mkdir()
            normalizes = nfd.exists() and nfc.samefile(nfd)
            nfc.rmdir()
            if not normalizes:
                pytest.skip("Temporary volume distinguishes NFC from NFD")
            root, copies = nfd, nfc
        else:
            if not insensitive:
                pytest.skip("Temporary volume distinguishes case")
            project_parent = parent
            if spelling == "missing_alias":
                project_parent = parent.with_name("Alias")
                try:
                    project_parent.symlink_to(parent, target_is_directory=True)
                except (NotImplementedError, OSError) as exc:
                    pytest.skip(f"Directory symbolic links unavailable: {exc}")
            root, copies = project_parent / "BuildsNotCreated", parent / "buildsnotcreated"
        monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(copies))
        assert not root.exists() and not copies.exists()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    before = set(parent.rglob("*"))
    registry = data / "state" / "projects.json"
    if door == "first_task":
        create_project(data, "room", name="Room")
        previous_row = get_reserved_project(data, "room")
        enqueued = []
        response = _promote("allocation-volumes", enqueued)
        assert (response["status"], response["reason"]) == ("needs_manual_target", "workspace_provisioning_failed")
        detail = response["detail"]
        assert not enqueued
        [row] = list_reserved_projects(data, strict=True)
        assert (row["id"], row["chat_id"], row["working_dir"]) == ("room", previous_row["chat_id"], "")
    else:
        source = {"with_workspace": True} if door == "new_folder" else {"git_url": "https://example.invalid/seed.git"}
        status, response = _post_project(data, repo, {"id": "seed", **source})
        assert (status, response.get("error_code")) == (400, "work_root_unavailable"), response
        detail = response["error"]
        assert get_reserved_project(data, "seed") is None
        assert not registry.exists()
    assert "working-copy" in detail and SETTINGS_ROW in detail
    assert not git_calls and set(parent.rglob("*")) == before
    assert not copies.exists() or not list(copies.iterdir())


@pytest.mark.parametrize("door", ["new_folder", "clone", "first_task"])
def test_independent_projects_are_allowed_beside_the_copies_root(allocation, git_calls, monkeypatch, door):
    from ouroboros.projects_registry import create_project, get_reserved_project

    parent, copies, data, repo, _ = allocation
    nested = copies / "nested" / "working-copies"
    nested.mkdir(parents=True)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(nested))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(copies))
    if door == "first_task":
        from ouroboros import subagent_worktrees
        from tests._workspace_git import git_repository

        seed = git_repository(data.parent / "git-seed")

        def provision(checkout, *argv):
            git_calls.append((argv[0], checkout))
            if argv[0] == "init":
                shutil.copytree(seed / ".git", checkout / ".git")
            return subprocess.CompletedProcess(argv, 0, "1" * 40, "")

        monkeypatch.setattr(subagent_worktrees, "_git", provision)
        pid, enqueued = "room", []
        create_project(data, pid, name="Room")
        result = _promote("allocation-sibling", enqueued)
        assert len(enqueued) == 1, result
    else:
        pid = "seed"
        source = {"with_workspace": True} if door == "new_folder" else {"git_url": "https://example.invalid/seed.git"}
        status, response = _post_project(data, repo, {"id": pid, **source})
        assert status == 200, response
    project = Path(get_reserved_project(data, pid)["working_dir"])
    assert project.parent == copies.resolve() and (project / ".git").is_dir()
    assert git_calls and not list(nested.iterdir())


@pytest.mark.parametrize("basename", ["Builds", "Copies"])
@pytest.mark.parametrize("source", [{"with_workspace": True}, {"git_url": "https://example.invalid/seed.git"}])
def test_distinct_sibling_stays_usable(allocation, git_calls, monkeypatch, basename, source):
    from ouroboros.projects_registry import get_reserved_project

    parent, copies, data, repo, insensitive = allocation
    if basename == "Builds" and insensitive:
        pytest.skip("Temporary volume does not distinguish case")
    root = parent / basename
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    status, response = _post_project(data, repo, {"id": "seed", **source})
    assert status == 200, response
    [project] = root.iterdir()
    assert (project / ".git").is_dir() and not list(copies.iterdir())
    assert get_reserved_project(data, "seed")["working_dir"] == str(project.resolve())
    assert git_calls


@pytest.mark.parametrize("source", [{"with_workspace": True}, {"git_url": "https://example.invalid/seed.git"}],
                         ids=["genesis", "clone"])
@pytest.mark.parametrize("placement", ["equal", "ancestor", "existing-ancestor"])
def test_automatic_allocation_does_not_recreate_a_registered_parent(allocation, git_calls, monkeypatch,
                                                                   source, placement):
    from ouroboros import project_admission, projects_registry as registry

    parent, _, data, repo, _ = allocation
    former = parent / "previous-room"
    root = former if placement == "equal" else former / "new-projects"
    former.mkdir()
    registry.create_project(data, "old", working_dir=str(former.resolve()))
    registry.begin_project_deletion(data, "old")
    registry.complete_project_deletion(data, "old")
    old = registry.get_reserved_project(data, "old", strict=True)
    if placement != "existing-ancestor":
        former.rmdir()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))

    reads, reserved_rooms = [], project_admission.reserved_rooms

    def read_reserved(drive):
        reads.append(drive)
        return reserved_rooms(drive)

    monkeypatch.setattr(project_admission, "reserved_rooms", read_reserved)
    status, body = _post_project(data, repo, {"name": "Seed", **source})
    if placement == "existing-ancestor":
        assert status == 200, body
        assert git_calls and Path(body["project"]["working_dir"]).parent == root.resolve()
    else:
        assert not former.exists() and not git_calls
        assert (status, body.get("error_code")) == (400, "work_root_unavailable"), body
        assert "Folder for new projects" in body["error"] and "registered" in body["error"]
        assert registry.get_reserved_project(data, "seed", strict=True) is None
    assert reads == [data]
    assert registry.get_reserved_project(data, "old", strict=True) == old


def test_a_recreated_clone_skips_a_missing_registered_destination(allocation, git_calls, monkeypatch):
    from ouroboros import project_admission, projects_registry as registry
    from ouroboros.gateway import projects as gateway

    places, _, data, repo, _ = allocation
    places = places.resolve()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(places))
    monkeypatch.setattr(gateway, "_broadcast_projects_changed", lambda *_: None)
    old = "garden"
    registry.create_project(data, old, name="Garden")
    registry.begin_project_deletion(data, old)
    registry.complete_project_deletion(data, old)
    new_id = project_admission.named_project_view(data, "Garden")["project_id"]
    # The clone's basename is the new ID, but an older room registered that address.
    address = places / new_id
    address.mkdir()
    (address / "draft.txt").write_text("keep", encoding="utf-8")
    registry.create_project(data, "other", working_dir=str(address), name="Orchard")
    registry.begin_project_deletion(data, "other")
    registry.complete_project_deletion(data, "other")
    old_rows = {pid: registry.get_reserved_project(data, pid, strict=True) for pid in (old, "other")}
    moved = address.rename(places.with_name("moved"))
    occupied = places / f"{new_id}_1"
    occupied.write_text("leave this entry", encoding="utf-8")

    reads, read = [], project_admission.reserved_rooms

    def reservations(root):
        reads.append(root)
        return read(root)

    monkeypatch.setattr(project_admission, "reserved_rooms", reservations)
    body = {"name": "Garden", "git_url": "https://example.invalid/garden.git"}
    status, answer = _post_project(data, repo, body)
    assert status == 200, answer
    assert (answer["project"]["id"], answer["project"]["created"]) == (new_id, True)
    clone = Path(registry.get_project(data, new_id)["working_dir"])
    assert clone == places / f"{new_id}_2" and (clone / ".git").is_dir()
    assert not address.exists() and (moved / "draft.txt").read_text(encoding="utf-8") == "keep"
    assert occupied.read_text(encoding="utf-8") == "leave this entry"
    assert {pid: registry.get_reserved_project(data, pid, strict=True) for pid in old_rows} == old_rows
    status, replay = _post_project(data, repo, {"name": "Garden"})
    assert (status, replay["project"]["id"], replay["project"]["created"]) == (200, new_id, False)
    assert _post_project(data, repo, body)[0] == 409
    assert [kind for kind, _ in git_calls] == ["clone"]
    assert reads == [data]  # no re-read per suffix, or on a lookup/known-room refusal


def test_mapped_registered_parent_uses_pinned_spelling(tmp_path, monkeypatch):
    from ouroboros import project_admission, work_domain
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.project_volume import registered_project_children

    former = tmp_path / "Registered"
    monkeypatch.setattr(project_admission, "reserved_rooms", lambda _: [{"working_dir": str(former)}])
    checks = []

    def pinned(path, *, pinned):
        checks.append((path, pinned))
        return path.stat()

    monkeypatch.setattr(work_domain, "lstat", pinned)
    assert not registered_project_children(tmp_path / "registered" / "projects", drive_root=tmp_path,
                                           mapped=True)("seed")
    assert not checks  # a case variant is not the registered spelling in the mapped namespace
    with pytest.raises(WorkRootUnavailable, match="registered project folder"):
        registered_project_children(former / "projects", drive_root=tmp_path, mapped=True)
    former.mkdir()
    assert not registered_project_children(former / "projects", drive_root=tmp_path, mapped=True)("seed")
    assert checks == [(former, True)] * 2


@pytest.mark.skipif(sys.platform != "darwin", reason="uses the startup Data volume's real firmlink")
@pytest.mark.parametrize("source", [{"with_workspace": True}, {"git_url": "https://example.invalid/garden.git"}],
                         ids=["genesis", "clone"])
@pytest.mark.parametrize("placement", ["child", "missing-ancestor", "sibling", "reverse", "reverse-mixed-case"])
def test_automatic_allocation_reserves_firmlink_addresses(allocation, git_calls, monkeypatch, source, placement):
    from ouroboros import project_admission, projects_registry as registry
    from ouroboros.project_facts import project_folder_basename
    from tests.test_v6590_projects_entry import _firmlink

    parent, _, data, repo, _ = allocation
    parent = parent.resolve()
    alias = _firmlink(parent)
    if placement == "reverse-mixed-case":
        alias = Path("/system/volumes/data").joinpath(*parent.parts[1:])
        if not alias.is_dir() or not alias.samefile(parent):
            pytest.skip("the mixed-case Data prefix does not name the same directory")
    if placement in {"reverse", "reverse-mixed-case"}:
        parent, alias = alias, parent
    name = "Garden"
    old_id = "old-garden"
    basename = (project_folder_basename(name) if "with_workspace" in source else
                project_admission.named_project_view(data, name)["project_id"])
    former = alias / basename
    former.mkdir()
    (former / "draft.txt").write_text("keep", encoding="utf-8")
    registry.create_project(data, old_id, name=name, working_dir=str(former))
    registry.update_project(data, old_id, name="Orchard")
    old = registry.get_reserved_project(data, old_id, strict=True)
    assert old["name"] == "Orchard" and old["working_dir"] == str(former)
    moved = former.rename(data.parent.resolve() / "moved-garden")
    root = {"missing-ancestor": parent / former.name / "new-projects",
            "sibling": parent / "separate"}.get(placement, parent)
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    reads, read = [], project_admission.reserved_rooms

    def reserved_rows(drive):
        reads.append(drive)
        return read(drive)

    monkeypatch.setattr(project_admission, "reserved_rooms", reserved_rows)
    status, body = _post_project(data, repo, {"name": name, **source})
    if placement == "missing-ancestor":
        assert (status, body.get("error_code")) == (400, "work_root_unavailable"), body
        assert "registered project folder" in body["error"] and not git_calls
        assert not root.exists()
    else:
        assert status == 200, body
        checkout = root / (basename if placement == "sibling" else f"{basename}_1")
        assert (checkout / ".git").is_dir() and git_calls
        assert checkout.samefile(body["project"]["working_dir"])
    assert reads == [data] and not former.exists()
    assert (moved / "draft.txt").read_text(encoding="utf-8") == "keep"
    assert registry.get_reserved_project(data, old_id, strict=True) == old


@pytest.mark.parametrize("same_directory", [True, False], ids=["equivalent", "different"])
def test_registered_firmlink_probe_is_lazy_and_shared(tmp_path, monkeypatch, same_directory):
    from ouroboros import project_admission, project_volume as volume

    root, alias = tmp_path / "projects", tmp_path / "counterpart"
    root.mkdir()
    alias.mkdir()
    info = root.stat() if same_directory else alias.stat()
    calls = []

    def observe(path):
        calls.append(path)
        return info if path == alias else path.stat()

    unrelated = [{"working_dir": str(tmp_path / "elsewhere" / str(i) / "Garden")} for i in range(1000)]
    rows = unrelated.copy()
    reads = []

    def reservations(drive):
        reads.append(drive)
        return rows

    monkeypatch.setattr(project_admission, "reserved_rooms", reservations)
    monkeypatch.setattr(volume, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(volume, "_allocation_directory_stat", observe)
    monkeypatch.setattr(volume, "_allocation_volume_rules", lambda *_: (True, True))
    monkeypatch.setattr(volume, "_darwin_data_counterpart", lambda *_: alias)
    assert not volume.registered_project_children(root, drive_root=tmp_path, mapped=False)("garden")
    assert calls == [root]
    calls.clear()
    rows.extend({"working_dir": str(alias / name)} for name in ("Garden", "Café"))
    reserved = volume.registered_project_children(root, drive_root=tmp_path, mapped=False)
    assert reserved("garden") == reserved("CAFE\N{COMBINING ACUTE ACCENT}") == same_directory
    assert not reserved("garden_sibling")
    assert calls == [root, alias] and reads == [tmp_path, tmp_path]


@pytest.mark.parametrize("fold_case", [False, True])
@pytest.mark.parametrize("fold_unicode", [False, True])
def test_missing_suffixes_follow_measured_volume_rules(tmp_path, monkeypatch, fold_case, fold_unicode):
    from ouroboros import project_volume as volume

    monkeypatch.setattr(volume, "_allocation_volume_rules", lambda *_: (fold_case, fold_unicode))
    assert volume.local_allocation_overlap(tmp_path / "New" / "seed", tmp_path / "new") == (
        "inside" if fold_case else "")
    assert volume.local_allocation_overlap(tmp_path / "Café", tmp_path / "Cafe\N{COMBINING ACUTE ACCENT}" / "copies") == (
        "around" if fold_unicode else "")
    assert volume.local_allocation_overlap(tmp_path / "New", tmp_path / "new-sibling") == ""


@pytest.mark.parametrize("platform, relation", [("win32", ""), ("darwin", "inside"), ("linux", "inside")])
def test_missing_case_expansions_follow_host_rules(tmp_path, monkeypatch, platform, relation):
    from ouroboros import project_volume as volume

    monkeypatch.setattr(volume, "sys", SimpleNamespace(platform=platform))
    monkeypatch.setattr(volume, "_allocation_volume_rules", lambda *_: (True, platform == "darwin"))
    assert volume.local_allocation_overlap(tmp_path / "Straße" / "seed", tmp_path / "Strasse") == relation
    assert volume.local_allocation_overlap(tmp_path / "Builds" / "seed", tmp_path / "builds") == "inside"
    assert not list(tmp_path.iterdir())


@pytest.mark.skipif(sys.platform not in {"win32", "darwin"}, reason="exercise the native Windows and macOS volumes")
@pytest.mark.parametrize("spelling, alternate", [("Straße", "Strasse"), ("ﬁ", "fi"), ("Builds", "builds")])
def test_missing_case_names_match_the_native_volume(tmp_path, spelling, alternate):
    from ouroboros.project_volume import local_allocation_overlap

    first, second = tmp_path / spelling, tmp_path / alternate
    first.mkdir()
    try:
        second.mkdir()
    except FileExistsError:
        assert first.samefile(second)
        relation = "inside"
    else:
        assert not first.samefile(second)
        second.rmdir()
        relation = ""
    first.rmdir()
    assert local_allocation_overlap(first / "seed", second) == relation
    assert not list(tmp_path.iterdir())


def test_volume_probe_climbs_from_a_name_without_case(allocation):
    from ouroboros.project_volume import _allocation_volume_rules

    parent, _, _, _, insensitive = allocation
    numeric = parent / "123"
    numeric.mkdir()
    before = set(parent.rglob("*"))
    assert _allocation_volume_rules(numeric, numeric.stat()) == (insensitive, sys.platform == "darwin")
    assert set(parent.rglob("*")) == before


def test_case_probe_does_not_follow_the_alternate_sibling_symlink(allocation, monkeypatch):
    from ouroboros.project_volume import local_allocation_overlap

    parent, _, _, _, insensitive = allocation
    original, alternate = parent / "P", parent / "p"
    original.mkdir()
    link = parent / "lowercase-alias" if insensitive else alternate
    try:
        link.symlink_to(original, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Directory symbolic links unavailable: {exc}")
    assert link.is_symlink() and link.samefile(original)
    if insensitive:
        # Model a sensitive parent: the case-flipped spelling names a separate directory entry.
        real_stat, real_lstat = Path.stat, Path.lstat
        monkeypatch.setattr(Path, "stat", lambda path, **kw: real_stat(
            link if path.parts == alternate.parts else path, **kw))
        monkeypatch.setattr(Path, "lstat", lambda path: real_lstat(link if path.parts == alternate.parts else path))
    assert local_allocation_overlap(original / "Builds", original / "builds") == ""


def test_case_probe_recognizes_two_spellings_of_the_same_link(allocation):
    from ouroboros.project_volume import local_allocation_overlap

    parent, _, _, _, insensitive = allocation
    original, alias = parent / "Real", parent / "Alias"
    original.mkdir()
    try:
        alias.symlink_to(original, target_is_directory=True)
    except (NotImplementedError, OSError) as exc:
        pytest.skip(f"Directory symbolic links unavailable: {exc}")
    before = set(parent.rglob("*"))
    assert local_allocation_overlap(alias / "Builds" / "seed", alias / "builds") == (
        "inside" if insensitive else "")
    assert set(parent.rglob("*")) == before


@pytest.mark.parametrize("slot", ["seed", ".clone-fixed"])
def test_clone_checks_the_actual_destination_and_temporary_folder(allocation, git_calls, monkeypatch, slot):
    from ouroboros import project_sources
    from ouroboros.projects_registry import get_reserved_project

    parent, _, data, repo, _ = allocation
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(parent))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(parent / slot / "uncreated-copies"))
    monkeypatch.setattr(project_sources, "uuid", SimpleNamespace(uuid4=lambda: SimpleNamespace(hex="fixed")))
    before = set(parent.rglob("*"))
    status, response = _post_project(data, repo, {"id": "seed", "git_url": "https://example.invalid/seed.git"})
    assert (status, response.get("error_code")) == (400, "work_root_unavailable"), response
    assert SETTINGS_ROW in response["error"]
    assert not git_calls and set(parent.rglob("*")) == before
    assert get_reserved_project(data, "seed") is None


@pytest.mark.parametrize("all_unreadable", [False, True])
@pytest.mark.parametrize("error", [PermissionError(errno.EACCES, "denied"), OSError(errno.EIO, "unavailable")])
def test_allocation_overlap_recovers_from_unreadable_prefix(tmp_path, monkeypatch, error, all_unreadable):
    from ouroboros.project_volume import local_allocation_overlap

    root = tmp_path / "copies"
    real_stat = os.stat

    def stat_with_gap(path, *args, **kwargs):
        if isinstance(path, Path) and (all_unreadable or path.is_relative_to(root)):
            raise error
        return real_stat(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "stat", stat_with_gap)
        assert local_allocation_overlap(root / "seed", root) == "inside"
        assert local_allocation_overlap(tmp_path / "sibling", root) == ""


@pytest.mark.parametrize("gap", ["copies_only", "whole_chain", "independent_level"])
def test_literal_allocation_nesting_survives_stat_gaps(tmp_path, monkeypatch, gap):
    from ouroboros.project_volume import local_allocation_overlap

    copies, sibling = tmp_path / "copies", tmp_path / "sibling"
    nested = copies / "projects"
    nested.mkdir(parents=True)
    (sibling / "projects").mkdir(parents=True)
    unreadable = sibling if gap == "independent_level" else copies
    real_stat = Path.stat

    def stat_with_gap(path, **kwargs):
        if path == unreadable or (gap == "whole_chain" and path.is_relative_to(copies)):
            raise OSError(errno.EIO, "directory stat unavailable")
        return real_stat(path, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "stat", stat_with_gap)
        if gap == "independent_level":
            assert local_allocation_overlap(sibling / "projects" / "seed", copies) == ""
        else:
            assert local_allocation_overlap(nested / "seed", copies) == "inside"
            assert local_allocation_overlap(copies, nested / "seed") == "around"


def test_cooperative_workspace_refuses_a_missing_case_alias_before_git(allocation, git_calls, monkeypatch):
    from ouroboros import body_candidate, project_volume
    from ouroboros.task_results import write_task_result
    from ouroboros.task_store import read_document
    from ouroboros.tools import control_delegation

    parent, _, data, repo, _ = allocation
    root = parent / "MissingBuilds"
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    monkeypatch.setenv("OUROBOROS_SUBAGENT_WORKTREE_ROOT", str(parent / "missingbuilds"))
    monkeypatch.setattr(project_volume, "_allocation_volume_rules", lambda *_: (True, False))
    monkeypatch.setattr(body_candidate, "serving_repo_dir_for", lambda *_: repo)
    write_task_result(data, "root", "running", root_task_id="root")
    result = control_delegation.ensure_cooperative_shared_root(SimpleNamespace(task_id="root", drive_root=data), "root")
    assert result.startswith("⚠️ COOP_WORKSPACE_ERROR:") and "WorkRootUnavailable" in result
    assert not root.exists() and control_delegation.COOPERATIVE_WORKSPACE not in read_document(data, "root") and not git_calls


@pytest.mark.skipif(sys.platform == "win32", reason="managed execution requires a POSIX host")
@pytest.mark.parametrize("door", ["new_folder", "clone", "promote_clone", "first_task"])
@pytest.mark.parametrize(("relation", "host_is_alias"), [
    ("inside", True), ("shadowed", True), ("separate", True),
    ("inside", False), ("separate", False), ("directory", False),
    ("unverified_parent", False), ("directory_link", False), ("leaf_file", False), ("separate_mapping", False),
])
def test_mapped_staging_policy_compares_pinned_paths(allocation, monkeypatch, caplog, door, relation, host_is_alias):
    from ouroboros import deployment_policy, genesis_project, project_sources, work_domain
    from ouroboros.launch_roots import WorkRootUnavailable
    from ouroboros.projects_registry import create_project, ensure_project_workspace, get_reserved_project
    from ouroboros.promotion_source import resolve_promote_source

    parent, _, data, repo, _ = allocation
    physical = parent / "physical"
    physical.mkdir()
    physical = physical.resolve()
    alias = physical.with_name("alias")
    alias.symlink_to(physical, target_is_directory=True)
    configured = {"host_path": str(alias if host_is_alias else physical), "backend_path": str(alias)}
    mappings = [configured]
    if relation == "shadowed":
        foreign = physical.with_name("foreign")
        foreign.mkdir()
        mappings.append({"host_path": str(foreign), "backend_path": str(alias / "staging" / "copies")})
    elif relation == "separate_mapping":
        foreign = physical.with_name("foreign")
        foreign.mkdir()
        mappings.append({"host_path": str(foreign), "backend_path": str(foreign)})
    policy = data.parent / "policy.json"
    policy.write_text(json.dumps({"version": 1, "execution": {
        "executor": {"type": "docker_exec", "container_name": "work", "path_mappings": mappings},
        "staging_root": str(alias / "staging"),
    }}), encoding="utf-8")
    inside_parent = physical if host_is_alias else alias
    root = inside_parent / "staging" / "copies" / "projects" if relation == "inside" else physical / "projects"
    if relation == "separate_mapping":
        root = foreign / "projects"
    copies_path = physical / "staging" / "copies"
    if relation in {"directory", "directory_link", "leaf_file"}:
        copies_path.parent.mkdir()
    if relation == "directory":
        copies_path.mkdir(parents=True)
    elif relation == "directory_link":
        empty = copies_path.parent / "empty"
        empty.mkdir()
        copies_path.symlink_to(empty, target_is_directory=True)
    elif relation == "leaf_file":
        copies_path.touch()
    monkeypatch.setenv("OUROBOROS_SUBAGENT_PROJECTS_ROOT", str(root))
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    deployment_policy.reset_for_tests()
    calls = []
    staging_reads = []
    actual_lstat = work_domain.lstat

    def lstat(path, *, pinned=False):
        if Path(path) == copies_path:
            staging_reads.append(pinned)
            if relation == "unverified_parent":
                raise NotADirectoryError(errno.ENOTDIR, "cannot hold staging parent")
        info = actual_lstat(path, pinned=pinned)
        if relation == "directory_link" and Path(path) == copies_path:
            assert stat.S_ISLNK(info.st_mode)
        return info

    def make(path, **_kwargs):
        calls.append("mkdir")
        Path(path).mkdir(parents=True, exist_ok=True)

    def fake_clone(_url, staging, dest, *, mapped):
        assert mapped
        calls.append("clone")
        (staging / ".git").mkdir()
        staging.rename(dest)
        return str(dest), "", ""

    def fake_git(checkout, *argv, **_kwargs):
        calls.append(argv[0])
        if argv[0] == "init":
            (checkout / ".git").mkdir()
        return subprocess.CompletedProcess(argv, 0, "1" * 40, "")

    monkeypatch.setattr(work_domain, "make_dirs", make)
    monkeypatch.setattr(work_domain, "make_dir", make)
    monkeypatch.setattr(work_domain, "lstat", lstat)
    monkeypatch.setattr(project_sources, "_clone_and_publish", fake_clone)
    monkeypatch.setattr(genesis_project.sw, "_git", fake_git)
    url = "https://example.invalid/seed.git"
    source = {"with_workspace": True} if door == "new_folder" else {"git_url": url}
    allowed = relation in {"separate", "directory", "separate_mapping"}
    invalid = relation in {"unverified_parent", "directory_link", "leaf_file"}
    before = set(parent.rglob("*"))
    try:
        original_row = None
        if door == "first_task":
            create_project(data, "seed", name="seed")
            original_row = get_reserved_project(data, "seed")
            if allowed:
                assert ensure_project_workspace(data, "seed", repo) == str(root / "seed")
            else:
                with pytest.raises(WorkRootUnavailable) as failure:
                    ensure_project_workspace(data, "seed", repo)
                detail = str(failure.value)
        elif door == "promote_clone":
            ctx = SimpleNamespace(DRIVE_ROOT=data, REPO_DIR=repo)
            folder, note, error, pid, created = resolve_promote_source(ctx, url, "seed")
            if allowed:
                assert (folder, error, pid, created) == (str(root / "seed"), "", "seed", True)
            else:
                assert (folder, note, pid, created) == ("", "", "seed", False)
                code, _, detail = error.partition(": ")
                assert code == "work_root_unavailable", error
        else:
            status, response = _post_project(data, repo, {"id": "seed", **source})
            if allowed:
                assert status == 200, response
            else:
                assert (status, response.get("error_code")) == (400, "work_root_unavailable"), response
                detail = response["error"]
        if allowed:
            assert calls and (root / "seed" / ".git").is_dir()
            assert get_reserved_project(data, "seed")["working_dir"] == str(root / "seed")
            assert staging_reads and all(staging_reads)
        else:
            assert not calls and set(parent.rglob("*")) == before
            assert get_reserved_project(data, "seed") == original_row
            if invalid:
                assert staging_reads and all(staging_reads)
                assert "working-copies staging folder" in detail and "deployment operator" in detail
                assert project_sources.temporary_copy_refusal(root, drive_root=data) == ""
                return
            if relation == "shadowed":
                assert "<staging_root>/copies" in detail and "deployment operator" in detail
                assert "Folder for new projects" not in detail and "Settings →" not in detail
                return
            assert SETTINGS_ROW in detail
            assert "is inside the working-copies staging area" in caplog.text
    finally:
        deployment_policy.reset_for_tests()


@pytest.mark.skipif(sys.platform == "win32", reason="managed execution requires a POSIX host")
@pytest.mark.parametrize("case", [
    "independent", "independent_mounts", "copy_root", "nested_copy", "hidden_subfolder", "unknown",
    "project_mount_from_copy", "staging_mount_from_project", "shared_child_mounts",
])
def test_shadowed_staging_allows_only_independent_existing_project_folders(allocation, monkeypatch, case):
    from ouroboros import deployment_policy, work_domain
    from ouroboros.project_folder import change_folder, folder_view
    from ouroboros.projects_registry import create_project, get_reserved_project
    from ouroboros.workspace_admission import validate_project_workspace

    parent, _, data, repo, _ = allocation
    physical, alias, backing = [(parent / name).resolve() for name in ("physical", "alias", "foreign")]
    physical.mkdir()
    alias.symlink_to(physical, target_is_directory=True)
    sibling, nested = physical / "project", backing / "nested"
    sibling.mkdir()
    nested.mkdir(parents=True)
    staging = alias / "staging"
    hidden_subfolder = physical / "staging" / "copies" / "nested"
    mappings = [{"host_path": str(alias), "backend_path": str(alias)},
                {"host_path": str(backing), "backend_path": str(staging / "copies")}]
    if case == "hidden_subfolder":
        hidden_subfolder.mkdir(parents=True)
        mappings.append({"host_path": str(hidden_subfolder), "backend_path": str(alias / "separate")})
    if case in {"independent_mounts", "project_mount_from_copy", "staging_mount_from_project", "shared_child_mounts"}:
        vendor = nested if case == "project_mount_from_copy" else physical.with_name("assets")
        cache = {"staging_mount_from_project": sibling / "cache", "shared_child_mounts": vendor}.get(
            case, physical.with_name("cache"))
        for source, mount in ((vendor, alias / "project" / "vendor"), (cache, staging / "copies" / "extra")):
            source.mkdir(exist_ok=True)
            mappings.append({"host_path": str(source), "backend_path": str(mount)})
    policy = data.parent / "policy.json"
    policy.write_text(json.dumps({"version": 1, "execution": {
        "executor": {"type": "docker_exec", "container_name": "work", "path_mappings": mappings},
        "staging_root": str(staging),
    }}), encoding="utf-8")
    monkeypatch.delenv("OUROBOROS_USER_FILES_ROOT", raising=False)
    monkeypatch.delenv(deployment_policy.GENERATION_ENV, raising=False)
    monkeypatch.setenv(deployment_policy.POLICY_ENV, str(policy))
    deployment_policy.reset_for_tests()
    # The work container sees a plain folder. Keep actual mapping, admission and registry code.
    monkeypatch.setattr(work_domain, "run", lambda argv, **_: subprocess.CompletedProcess(
        argv, 128, b"", b"fatal: not a git repository (or any of the parent directories): .git\n"))
    if case == "unknown":
        real_lstat = work_domain.lstat

        def unreadable_backing(path, *, pinned=False):
            if Path(path) == backing:
                raise OSError(errno.EIO, "staging backing unavailable")
            return real_lstat(path, pinned=pinned)

        monkeypatch.setattr(work_domain, "lstat", unreadable_backing)
    selected = {"copy_root": backing, "nested_copy": nested, "hidden_subfolder": hidden_subfolder}.get(case, sibling)
    try:
        # Confirm both the shadow and the previously unaffected work-admission route.
        assert work_domain.container_path(physical / "staging" / "copies") == str(staging / "copies")
        assert work_domain.mapped_host_path(str(staging / "copies")) == backing
        with pytest.raises(work_domain.WorkDomainRefused, match="shadowed"):
            work_domain.project_path(physical / "staging" / "copies")
        assert validate_project_workspace(selected, system_repo_dir=repo, drive_root=data) == selected
        before = set(parent.rglob("*"))
        status, response = _post_project(data, repo, {"id": "attach", "path": str(selected), "from_picker": True})
        create_project(data, "room", name="Room")
        saved = get_reserved_project(data, "room")
        view = folder_view(data, "room", repo_dir=repo)
        chosen = change_folder(data, "room", action="choose", expected=view["expected"], actor="owner",
                               repo_dir=repo, path=str(selected), from_picker=True)
        if case in {"independent", "independent_mounts"}:
            assert status == 200, response
            assert chosen["status"] == "changed", chosen
            assert get_reserved_project(data, "room")["working_dir"] == str(selected)
            assert chosen["view"]["state"] == "usable"
            assert folder_view(data, "attach", repo_dir=repo)["state"] == "usable"
        else:
            assert status == 400 and get_reserved_project(data, "attach") is None, response
            assert chosen["status"] == "refused" and chosen["reason"] == "invalid_folder", chosen
            assert "overlaps the working-copies staging area is unknown" in chosen["detail"]
            assert get_reserved_project(data, "room") == saved
            legacy = folder_view(data, "room", repo_dir=repo, row={**saved, "working_dir": str(selected)})
            assert legacy["state"] == "unusable" and "choose" in legacy["actions"], legacy
        assert set(parent.rglob("*")) == before
    finally:
        deployment_policy.reset_for_tests()
