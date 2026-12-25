"""Managed Project addresses and the held-directory operations that consume them."""

import os
from pathlib import Path
import stat
import sys

import pytest

from ouroboros import execution_domain, work_domain


pytestmark = pytest.mark.skipif(os.name != "posix", reason="managed execution needs a POSIX service host")


def _execution(monkeypatch, *roots):
    domain = execution_domain.parse_execution({"executor": {
        "type": "docker_exec", "container_name": "project-mapping-fixture",
        "path_mappings": [{"host_path": str(host), "backend_path": backend} for host, backend in roots],
    }})
    monkeypatch.setattr(work_domain, "_domain", lambda: domain)
    monkeypatch.setattr(execution_domain, "managed_executor_ref", lambda: domain.executor)
    return domain.executor


def test_configured_alias_and_its_descendants_use_the_pinned_mapping(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    physical, alias = base / "volume", base / "preferred"
    project = physical / "project"
    project.mkdir(parents=True)
    (project / "notes.txt").touch()
    alias.symlink_to(physical, target_is_directory=True)
    _execution(monkeypatch, (alias, "/workspace"), (project, "/workspace/project"))

    assert work_domain.project_path(alias) == physical
    assert work_domain.exact_mapped_address(alias) == "/workspace"
    work_domain.require_unshadowed_tree(alias)
    assert os.path.samestat(work_domain.lstat(alias, pinned=True), physical.stat())
    for selected in (alias / "project", project):
        assert work_domain.project_path(selected) == project
        address = work_domain.exact_mapped_address(selected)
        assert address == "/workspace/project"
        assert work_domain.mapped_host_path(address) == project
        work_domain.probe_directory(selected, pinned=True)
        assert work_domain.entries(selected, pinned=True) == [("notes.txt", "file")]


def test_project_spelling_does_not_resolve_a_link_inside_the_mapping(tmp_path, monkeypatch):
    work = tmp_path.resolve() / "workspace"
    project = work / "project"
    project.mkdir(parents=True)
    shortcut = work / "shortcut"
    shortcut.symlink_to(project, target_is_directory=True)
    _execution(monkeypatch, (work, "/workspace"))

    assert work_domain.project_path(shortcut) == shortcut
    assert stat.S_ISLNK(work_domain.lstat(shortcut, pinned=True).st_mode)
    with pytest.raises(OSError):
        work_domain.probe_directory(shortcut, pinned=True)


def test_project_mapping_keeps_the_host_source_of_a_nested_mount(tmp_path, monkeypatch):
    base = tmp_path.resolve()
    physical, alias, nested = base / "volume", base / "preferred", base / "nested-volume"
    (physical / "project").mkdir(parents=True)
    nested.mkdir()
    alias.symlink_to(physical, target_is_directory=True)
    _execution(monkeypatch, (alias, "/workspace"), (nested, "/workspace/project"))

    for hidden in (alias / "project", physical / "project"):
        with pytest.raises(work_domain.WorkDomainRefused, match="shadowed"):
            work_domain.project_path(hidden)
        with pytest.raises(work_domain.WorkDomainRefused, match="shadowed"):
            work_domain.lstat(hidden, pinned=True)
    assert work_domain.project_path(nested) == nested
    assert work_domain.exact_mapped_address(nested) == "/workspace/project"
    work_domain.probe_directory(nested, pinned=True)
    with pytest.raises(work_domain.WorkDomainRefused, match="contains a work mount"):
        work_domain.require_unshadowed_tree(alias)


def test_project_mapping_uses_the_executors_first_mount_for_the_same_host_root(tmp_path, monkeypatch):
    from ouroboros.workspace_executor_paths import map_host_path

    base = tmp_path.resolve()
    host, alias, replacement = base / "volume", base / "alias", base / "replacement"
    (host / "app").mkdir(parents=True)
    (host / "open").mkdir()
    (host / "nested").mkdir()
    replacement.mkdir()
    alias.symlink_to(host, target_is_directory=True)
    executor = _execution(monkeypatch, (host, "/workspace"), (alias, "/src"),
                          (replacement, "/workspace/app"), (host / "nested", "/nested"))

    assert map_host_path(executor, host / "app") == "/workspace/app"
    for spelling in (host, alias):
        with pytest.raises(work_domain.WorkDomainRefused, match="shadowed"):
            work_domain.lstat(spelling / "app", pinned=True)
        for name, address in (("open", "/workspace/open"), ("nested", "/nested")):
            selected = spelling / name
            canonical = work_domain.project_path(selected)
            assert canonical == host / name
            assert work_domain.exact_mapped_address(selected) == map_host_path(executor, canonical) == address
            assert work_domain.container_path(canonical) == address
            assert work_domain.mapped_host_path(address) == canonical
            work_domain.probe_directory(selected, pinned=True)
    assert work_domain.project_path(replacement) == replacement
    assert work_domain.exact_mapped_address(replacement) == "/workspace/app"


def test_project_mapping_rejects_non_direct_addresses(tmp_path, monkeypatch):
    work = tmp_path.resolve() / "workspace"
    work.mkdir()
    _execution(monkeypatch, (work, "/workspace"))
    for refused in (Path("relative"), work / "project" / "..", work / "invalid\0name", work.with_name("outside")):
        with pytest.raises(work_domain.WorkDomainRefused):
            work_domain.project_path(refused)
        with pytest.raises(work_domain.WorkDomainRefused):
            work_domain.exact_mapped_address(refused)


@pytest.mark.parametrize("configured_alias", [True, False])
def test_mapped_project_checks_exact_and_historical_copy_records_without_reopening_paths(
        tmp_path, monkeypatch, configured_alias):
    from ouroboros import config, subagent_worktrees as sw
    from ouroboros.project_sources import validate_attach_path

    base = tmp_path.resolve()
    work, alias = base / "work", base / "preferred"
    (work / "copy" / "src").mkdir(parents=True)
    alias.symlink_to(work, target_is_directory=True)
    other = work / "other" / "copy"
    other.mkdir(parents=True)
    data = base / "data"
    _execution(monkeypatch, (alias if configured_alias else work, "/workspace"))
    monkeypatch.setattr(config, "get_subagent_worktree_root", lambda: str(base / "copies"))
    sw._put_record({"path": str(alias / "copy")}, data)
    exact = sw._record_file(work / "copy", data)
    # An older copy record can name either a configured alias or an alias of the service host.
    historical = sw._record_file(alias / "copy", data, canonical=True)
    assert historical != exact and exact.is_file()
    ordinary_stat, ordinary_lstat = os.stat, os.lstat

    def check_path_read(path, *, follow_symlinks):
        if isinstance(path, int):
            return  # A held descriptor is allowed.
        path = Path(os.fsdecode(path))
        if not configured_alias and path == alias and not follow_symlinks:
            return  # Inspect the service's link itself before entering the first mapped prefix.
        assert not path.is_relative_to(work) and not path.is_relative_to(alias), path

    def no_work_stat(path, *, dir_fd=None, follow_symlinks=True):
        check_path_read(path, follow_symlinks=follow_symlinks)
        return ordinary_stat(path, dir_fd=dir_fd, follow_symlinks=follow_symlinks)

    def no_work_lstat(path, *, dir_fd=None):
        check_path_read(path, follow_symlinks=False)
        return ordinary_lstat(path, dir_fd=dir_fd)

    def no_samefile(*_args):
        pytest.fail("mapped Project copy comparison must use held directories")

    def attach(path):
        return validate_attach_path(path, system_repo_dir=base / "repo", drive_root=data)

    monkeypatch.setattr(os, "stat", no_work_stat)  # Path.lstat goes through stat(follow_symlinks=False).
    monkeypatch.setattr(os, "lstat", no_work_lstat)  # Cover os.path.realpath as well.
    monkeypatch.setattr(os.path, "samefile", no_samefile)
    assert "host-managed private copy" in attach(work / "copy" / "src")[1]
    exact.rename(historical)
    assert "recorded as" in attach(alias / "copy")[1]
    assert "inside the host-managed private copy" in attach(work / "copy" / "src")[1]
    assert attach(other) == (other, "")
    exact.write_text("{", encoding="utf-8")
    historical.unlink()
    assert "cannot be read" in attach(work / "copy")[1]
    monkeypatch.setattr(config, "get_subagent_worktree_root", lambda: str(alias / "other"))
    assert "working-copies root" in attach(other)[1]


def test_historical_mapped_copy_reader_ignores_absent_paths_and_does_not_follow_work_links(tmp_path, monkeypatch):
    import json

    from ouroboros import private_copy_read, subagent_worktrees as sw

    base = tmp_path.resolve()
    work, data = base / "work", base / "data"
    selected = work / "copy"
    selected.mkdir(parents=True)
    (work / "file").touch()
    (work / "alias").symlink_to(work, target_is_directory=True)
    _execution(monkeypatch, (work, "/workspace"))
    matches = private_copy_read.mapped_project_match(selected, work_domain.lstat(selected, pinned=True))

    for parent in ("missing", "file", "alias"):
        path = work / parent / "copy"
        record = sw._record_file(path, data, canonical=True)
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(json.dumps({"path": str(path)}), encoding="utf-8")
    read = private_copy_read.records_naming([selected], data, matches=matches)
    assert read.rows == ()
    assert read.unreadable <= {sw._record_file(work / "alias" / "copy", data, canonical=True).name}


@pytest.mark.skipif(sys.platform != "linux" or not hasattr(os, "O_PATH") or os.geteuid() == 0,
                    reason="needs Linux search descriptors and an unprivileged service process")
def test_pinned_project_reads_search_ancestors_without_listing_them(tmp_path, monkeypatch):
    outer = tmp_path.resolve() / "searchable"
    mapped = outer / "workspace"
    inner = mapped / "team"
    project = inner / "project"
    project.mkdir(parents=True)
    marker = project / "notes.txt"
    marker.touch()
    _execution(monkeypatch, (mapped, "/workspace"))

    # The fixture owns these directories but has the same search-only access as a service in 0711's other class.
    try:
        outer.chmod(0o111)
        mapped.chmod(0o111)
        inner.chmod(0o111)
        with pytest.raises(PermissionError):
            list(inner.iterdir())
        assert os.path.samestat(work_domain.lstat(mapped, pinned=True), mapped.stat())
        assert os.path.samestat(work_domain.lstat(marker, pinned=True), marker.stat())
        work_domain.probe_directory(project, pinned=True)
        assert work_domain.entries(project, pinned=True) == [("notes.txt", "file")]
        with pytest.raises(PermissionError):
            work_domain.entries(inner, pinned=True)
    finally:
        for directory in (outer, mapped, inner):
            directory.chmod(0o700)
