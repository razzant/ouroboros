"""Real Git through the registered ``vcs_restore``: the promised HEAD state, inside the scope only.

#2433: a restore must match HEAD in the index and the files of its scope, staged additions and
untracked files included, whatever mix of changes the scope holds; ignored files, symlink targets
and everything outside the scope keep their bytes and index entries. The preview names the same
scope, staged changes and additions included, and an actual Git failure is reported as such.
A file ignored before the restore stays even when the restore removes the rule that ignored it,
and a workspace folder inside an enclosing repository is the whole scope. A path that changed
between file and folder returns in an order that never deletes what the restore keeps.
"""
from __future__ import annotations

import os
import pathlib
import shlex
import stat
import subprocess

import pytest

from tests._workspace_git import git_repository, world_git
from tests._worlds import clone_repository, world


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode("utf-8")


def _status(repo: pathlib.Path, *paths: str) -> list:
    rows = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames",
                *(["--", *paths] if paths else [])).split("\0")
    return sorted(row for row in rows if row)


@pytest.fixture(autouse=True)
def _allow_safety(monkeypatch):
    monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))


def _lay_project(folder: pathlib.Path) -> None:
    """The project and the system repository every restore below starts from."""
    repo, system = folder / "project", folder / "system"
    for root in (repo, system):
        git_repository(root, unborn=True)
        for args in (("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid"),
                     ("config", "core.autocrlf", "false")):
            world_git(root, *args)
    (system / "system.txt").write_text("system\n", encoding="utf-8")
    world_git(system, "add", "-A")
    world_git(system, "commit", "-qm", "system")
    (repo / "dir").mkdir()
    for name in ("tracked.txt", "deleted.txt", "old.txt", "neighbor.txt", "dir/a.txt"):
        (repo / name).write_text(f"{name} base\n", encoding="utf-8")
    (repo / ".gitignore").write_text("*.ignored\n", encoding="utf-8")
    world_git(repo, "add", "-A")
    world_git(repo, "commit", "-qm", "base")


@pytest.fixture
def project(tmp_path, request):
    from ouroboros.tools.registry import ToolContext, ToolRegistry

    repo, data, system = tmp_path / "project", tmp_path / "data", tmp_path / "system"
    template = world("vcs-restore-scope-project", _lay_project)
    clone_repository(template / system.name, system)
    if getattr(request, "param", None) == "unborn":
        git_repository(repo, unborn=True)
    else:
        clone_repository(template / repo.name, repo)
    data.mkdir()
    registry = ToolRegistry(system, data)
    registry.set_context(ToolContext(repo_dir=system, system_repo_dir=system, drive_root=data,
                                     workspace_root=repo, workspace_mode="external", task_id="restore-test"))
    return registry, repo


def _restore(registry, **args) -> str:
    return registry.execute("vcs_restore", {"confirm": True, **args})


def _outside(repo: pathlib.Path) -> tuple:
    """Every byte and index entry a scoped restore of ``work``/``dir`` must leave alone."""
    (repo / "neighbor.txt").write_text("unrelated working change\n", encoding="utf-8")
    (repo / "staged-neighbor.txt").write_text("unrelated staged addition\n", encoding="utf-8")
    _git(repo, "add", "staged-neighbor.txt")
    (repo / "keep.ignored").write_text("ignored bytes\n", encoding="utf-8")
    return lambda: ((repo / "neighbor.txt").read_text(encoding="utf-8"),
                    (repo / "staged-neighbor.txt").read_text(encoding="utf-8"),
                    (repo / "keep.ignored").read_text(encoding="utf-8"),
                    _git(repo, "ls-files", "-s", "--", "neighbor.txt", "staged-neighbor.txt"))


def _changes(repo: pathlib.Path, form: str) -> list:
    """One scope's uncommitted change of the named form; returns the paths to restore."""
    if form in {"staged_addition", "intent_to_add"}:
        (repo / "new.txt").write_text("staged new\n", encoding="utf-8")
        _git(repo, "add", *(["-N"] if form == "intent_to_add" else []), "new.txt")
        return ["new.txt"]
    if form == "untracked_only":
        (repo / "untracked.txt").write_text("untracked\n", encoding="utf-8")
        return ["untracked.txt"]
    if form == "modified":
        (repo / "tracked.txt").write_text("staged edit\n", encoding="utf-8")
        _git(repo, "add", "tracked.txt")
        (repo / "tracked.txt").write_text("staged edit then working edit\n", encoding="utf-8")
        return ["tracked.txt"]
    if form == "deleted":
        _git(repo, "rm", "-q", "deleted.txt")
        return ["deleted.txt"]
    if form == "rename":
        _git(repo, "mv", "old.txt", "renamed.txt")
        return ["old.txt", "renamed.txt"]
    if form == "directory":
        (repo / "dir" / "a.txt").write_text("edited\n", encoding="utf-8")
        (repo / "dir" / "staged.txt").write_text("staged new\n", encoding="utf-8")
        _git(repo, "add", "dir/staged.txt")
        (repo / "dir" / "nested").mkdir()
        (repo / "dir" / "nested" / "loose.txt").write_text("untracked\n", encoding="utf-8")
        return ["dir"]
    assert form == "mixed"
    return [*_changes(repo, "staged_addition"), *_changes(repo, "untracked_only"), *_changes(repo, "modified")]


@pytest.mark.parametrize("form", ["staged_addition", "intent_to_add", "rename", "mixed"])
def test_scoped_restore_matches_head_inside_and_keeps_everything_outside(project, form):
    registry, repo = project
    outside = _outside(repo)
    paths = _changes(repo, form)
    before = outside()

    result = _restore(registry, paths=paths)

    assert "Restored" in result and "RESTORE_" not in result, result
    assert _status(repo, *paths) == []
    assert not (repo / "new.txt").exists() and not (repo / "untracked.txt").exists()
    assert not (repo / "dir" / "staged.txt").exists() and not (repo / "dir" / "nested").exists()
    assert outside() == before


def test_whole_restore_claims_head_only_when_it_holds(project):
    registry, repo = project
    _changes(repo, "mixed")
    _changes(repo, "directory")
    (repo / "keep.ignored").write_text("ignored bytes\n", encoding="utf-8")

    result = _restore(registry)

    assert "Working directory matches HEAD" in result, result
    assert _status(repo) == [] and _git(repo, "diff", "--cached", "--name-only") == ""
    assert (repo / "keep.ignored").read_text(encoding="utf-8") == "ignored bytes\n"


@pytest.mark.skipif(os.name == "nt", reason="symlinks need a privilege Windows runners lack")
def test_restore_never_follows_a_symlink_into_its_target(project, tmp_path):
    registry, repo = project
    target = tmp_path / "outside-target"
    target.mkdir()
    (target / "precious.txt").write_text("outside the repository\n", encoding="utf-8")
    (repo / "link").symlink_to(target, target_is_directory=True)
    (repo / "tracked-link").symlink_to("tracked.txt")
    _git(repo, "add", "tracked-link")
    _git(repo, "commit", "-qm", "tracked link")
    (repo / "tracked-link").unlink()
    (repo / "tracked-link").symlink_to("neighbor.txt")

    result = _restore(registry)

    assert "Working directory matches HEAD" in result, result
    assert not os.path.lexists(repo / "link") and os.readlink(repo / "tracked-link") == "tracked.txt"
    assert (target / "precious.txt").read_text(encoding="utf-8") == "outside the repository\n"


@pytest.mark.parametrize("name,scope,neighbor", [
    ("[ab].txt", "*].txt", "a.txt"),  # as a pattern the name would also match a.txt
    pytest.param(":!x.txt", "*x.txt", "neighbor.txt",  # as magic: everything except x.txt
                 marks=pytest.mark.skipif(os.name == "nt", reason="':' is not a Windows file name character")),
])
def test_changed_names_are_restored_literally(project, name, scope, neighbor):
    """The restore acts on the exact changed names it read: a glob or magic-looking name never
    widens to a file the requested scope does not cover."""
    registry, repo = project
    (repo / name).write_text("base\n", encoding="utf-8")
    (repo / "a.txt").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "names")
    (repo / name).write_text("changed\n", encoding="utf-8")
    (repo / neighbor).write_text("neighbor's own change\n", encoding="utf-8")

    result = _restore(registry, paths=[scope])

    assert "Restored 1 path(s)" in result, result
    assert (repo / name).read_text(encoding="utf-8") == "base\n"
    assert (repo / neighbor).read_text(encoding="utf-8") == "neighbor's own change\n"


@pytest.mark.parametrize("key", [
    "GIT_LITERAL_PATHSPECS", "GIT_NOGLOB_PATHSPECS", "GIT_GLOB_PATHSPECS", "GIT_ICASE_PATHSPECS",
])
def test_restore_scope_is_unchanged_by_inherited_git_pathspec_modes(project, monkeypatch, key):
    registry, repo = project
    tracked = repo / "dir" / "a.txt"
    original = tracked.read_bytes()
    _changes(repo, "directory")  # modified file, staged addition, and untracked file below a subdirectory
    neighbor = repo / "dir" / "keep.TXT"  # matches only under case-insensitive pathspecs
    neighbor.write_bytes(b"keep staged bytes\n")
    _git(repo, "add", "dir/keep.TXT")
    neighbor.write_bytes(b"keep different working bytes\n")
    index = _git(repo, "ls-files", "-s", "--", "dir/keep.TXT")
    paths = ["dir/a.txt", "dir/*.txt"]  # the exact path still enters the plan if Git ignores the glob

    with monkeypatch.context() as env:
        env.setenv(key, "1")
        preview = _restore(registry, paths=paths, confirm=False)
        result = _restore(registry, paths=paths)
        assert os.environ[key] == "1"

    assert "confirm=true" in preview and "dir/keep.TXT" not in preview, preview
    assert all(p in preview for p in ("dir/a.txt", "dir/staged.txt", "dir/nested/loose.txt")), preview
    assert "Restored 3 path(s)" in result and "RESTORE_" not in result, result
    assert tracked.read_bytes() == original
    assert not (repo / "dir" / "staged.txt").exists() and not (repo / "dir" / "nested" / "loose.txt").exists()
    assert _status(repo) == ["AM dir/keep.TXT"]
    assert _git(repo, "ls-files", "-s", "--", "dir/keep.TXT") == index
    assert neighbor.read_bytes() == b"keep different working bytes\n"


@pytest.mark.skipif(os.name == "nt", reason="these are literal POSIX filenames")
@pytest.mark.parametrize("name,neighbors", [
    (r"docs\a", ("docs/a", "docsa")),  # neither a separator nor a Git glob escape
    (r"dir\..", ("neighbor.txt",)),  # not the whole repository
    ("x:notes", ("neighbor.txt",)),  # no drive-relative syntax on POSIX
])
def test_posix_selection_names_only_the_literal_file(project, name, neighbors):
    registry, repo = project
    for path in (name, *neighbors):
        (repo / path).parent.mkdir(parents=True, exist_ok=True)
        (repo / path).write_bytes(b"base\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "names")
    for path in (name, *neighbors):
        (repo / path).write_bytes(b"edited\n")

    preview = _restore(registry, paths=[name], confirm=False)
    result = _restore(registry, paths=[name])

    assert all(path not in preview for path in neighbors), preview
    assert "Restored 1 path(s)" in result, result
    assert (repo / name).read_bytes() == b"base\n"
    assert all((repo / path).read_bytes() == b"edited\n" for path in neighbors)


@pytest.mark.skipif(os.name != "nt", reason="native Windows pathspec")
def test_windows_backslash_glob_selects_below_the_folder(project):
    registry, repo = project
    _changes(repo, "directory")

    result = _restore(registry, paths=[r"dir\a.*"])

    assert "Restored 1 path(s)" in result, result
    assert _status(repo, "dir") == ["?? dir/nested/loose.txt", "A  dir/staged.txt"]


def test_an_untracked_nested_repository_is_kept_and_reported(project):
    """``git clean -fd`` deliberately skips a nested repository, whose history may exist nowhere
    else: the restore keeps it and says the scope still differs instead of claiming HEAD."""
    registry, repo = project
    git_repository(repo / "vendor", unborn=True)
    (repo / "vendor" / "unique.txt").write_text("history only here\n", encoding="utf-8")
    _changes(repo, "modified")

    result = _restore(registry)

    assert "RESTORE_PARTIAL" in result and "vendor/" in result and "matches HEAD" not in result, result
    assert (repo / "vendor" / "unique.txt").read_text(encoding="utf-8") == "history only here\n"
    assert _status(repo) == ["?? vendor/"]


def test_restore_keeps_a_moved_submodule_checkout_even_when_gitmodules_hides_it(project):
    registry, repo = project
    name = "deps/lib"
    sub = git_repository(repo / name, identity=True)
    old = _git(sub, "rev-parse", "HEAD").strip()
    (repo / ".gitmodules").write_bytes(b'[submodule "lib"]\n\tpath = deps/lib\n\turl = ./unused\n\tignore = all\n')
    _git(repo, "add", ".gitmodules")
    _git(repo, "update-index", "--add", "--cacheinfo", f"160000,{old},{name}")
    _git(repo, "commit", "-qm", "pin submodule")
    _git(sub, "commit", "--allow-empty", "-qm", "advance checkout")
    moved = _git(sub, "rev-parse", "HEAD").strip()
    assert moved != old
    (sub / "work.txt").write_bytes(b"work inside the submodule\n")
    tracked = repo / "tracked.txt"
    base = tracked.read_bytes()
    tracked.write_bytes(b"visible change\n")
    assert _status(repo) == [" M tracked.txt"]

    preview = _restore(registry, confirm=False)
    result = _restore(registry)

    assert all(f"{name}; held: occupied submodule" in text for text in (preview, result)), (preview, result)
    assert "RESTORE_PARTIAL" in result and "matches HEAD" not in result, result
    assert _git(repo, "rev-parse", f":{name}").strip() == old
    assert _git(sub, "rev-parse", "HEAD").strip() == moved
    assert (sub / "work.txt").read_bytes() == b"work inside the submodule\n"
    assert tracked.read_bytes() == base


@pytest.mark.parametrize("paths", [None, ["new-folder"]])
def test_a_file_ignored_before_the_restore_survives_its_rule_being_restored_away(project, paths):
    """Removing a staged ``.gitignore`` makes the file it ignored untracked; the cleanup acts only on the
    untracked names it read before, so that file stays and the restore reports it instead of HEAD."""
    registry, repo = project
    (repo / "new-folder").mkdir()
    (repo / "new-folder" / ".gitignore").write_text("private.txt\n", encoding="utf-8")
    _git(repo, "add", "new-folder/.gitignore")
    (repo / "new-folder" / "private.txt").write_text("ignored before the restore\n", encoding="utf-8")
    (repo / "new-folder" / "scratch.txt").write_text("untracked\n", encoding="utf-8")

    result = _restore(registry, **({"paths": paths} if paths else {}))

    assert "RESTORE_PARTIAL" in result and "new-folder/private.txt" in result, result
    assert "matches HEAD" not in result and "Restored" not in result
    assert (repo / "new-folder" / "private.txt").read_text(encoding="utf-8") == "ignored before the restore\n"
    assert not (repo / "new-folder" / "scratch.txt").exists() and not (repo / "new-folder" / ".gitignore").exists()
    assert _git(repo, "ls-files", "--", "new-folder") == ""
    assert _status(repo) == ["?? new-folder/private.txt"]


@pytest.mark.parametrize("paths", [None, ["a.txt"]])
def test_a_folder_inside_an_enclosing_repository_is_the_whole_scope(project, paths):
    """Status names rows from the repository's top level while a requested path resolves from the
    folder: both scopes restore, and nothing outside the folder is previewed or touched."""
    from ouroboros.tools.registry import ToolContext

    registry, repo = project
    folder, system = repo / "dir", repo.parent / "system"
    registry.set_context(ToolContext(repo_dir=system, system_repo_dir=system, drive_root=repo.parent / "data",
                                     workspace_root=folder, workspace_mode="external", task_id="restore-test"))
    outside = _outside(repo)
    _changes(repo, "directory")  # dir/a.txt edited, dir/staged.txt staged, dir/nested/loose.txt untracked
    before = outside()

    preview = registry.execute("vcs_restore", {"confirm": False, **({"paths": paths} if paths else {})})
    result = _restore(registry, **({"paths": paths} if paths else {}))

    assert "dir/a.txt" in preview and "neighbor.txt" not in preview, preview
    assert ("Restored 1 path(s)" if paths else "matches HEAD") in result and "RESTORE_" not in result, result
    assert (folder / "a.txt").read_text(encoding="utf-8") == "dir/a.txt base\n"
    assert outside() == before
    if paths:  # the rest of the folder keeps its changes
        assert _status(repo, "dir") == ["?? dir/nested/loose.txt", "A  dir/staged.txt"]
    else:
        assert _status(repo, "dir") == [] and not (folder / "nested").exists()


@pytest.mark.parametrize("paths", [None, ["dir"]])
def test_original_untracked_names_are_removed_even_when_restored_rules_ignore_them(project, paths):
    """Checkout may hide a cleanup target; cleanup still uses the original exact names.
    Initially ignored neighbors must survive that same operation."""
    registry, repo = project
    rule = repo / "dir" / ".gitignore"
    rule.write_text("scratch.txt\n", encoding="utf-8")
    _git(repo, "add", "dir/.gitignore")
    _git(repo, "commit", "-qm", "ignore the scratch file")
    rule.write_text("", encoding="utf-8")
    scratch, ignored = repo / "dir" / "scratch.txt", repo / "dir" / "keep.ignored"
    scratch.write_text("untracked before checkout\n", encoding="utf-8")
    ignored.write_text("ignored before checkout\n", encoding="utf-8")
    args = {"paths": paths} if paths else {}
    preview = registry.execute("vcs_restore", {"confirm": False, **args})
    assert "dir/scratch.txt" in preview and "keep.ignored" not in preview, preview

    result = _restore(registry, **args)

    assert not scratch.exists(), result
    assert ignored.read_text(encoding="utf-8") == "ignored before checkout\n"
    assert rule.read_text(encoding="utf-8") == "scratch.txt\n"
    assert "RESTORE_" not in result and _status(repo, "dir") == [], result


@pytest.mark.parametrize(("neighbor", "paths"), [
    ("loose.txt", None),
    pytest.param("keep.ignored", ["tracked.txt"], id='keep.ignored-paths1'),
])
def test_a_file_turned_into_a_folder_returns_without_deleting_kept_files(project, paths, neighbor):
    """HEAD's file returns once the staged child and the original untracked names are gone. Git writes
    it by deleting the folder in its way, so a folder still holding an ignored file is kept and reported."""
    registry, repo = project
    _git(repo, "rm", "-q", "tracked.txt")
    (repo / "tracked.txt").mkdir()
    (repo / "tracked.txt" / "new.txt").write_text("staged child\n", encoding="utf-8")
    _git(repo, "add", "tracked.txt/new.txt")
    (repo / "tracked.txt" / neighbor).write_text("neighbor bytes\n", encoding="utf-8")

    result = _restore(registry, **({"paths": paths} if paths else {}))

    if neighbor == "keep.ignored":
        assert "RESTORE_PARTIAL" in result and "tracked.txt" in result, result
        assert (repo / "tracked.txt" / neighbor).read_text(encoding="utf-8") == "neighbor bytes\n"
        assert _status(repo, "tracked.txt") == ["D  tracked.txt"] and not (repo / "tracked.txt" / "new.txt").exists()
    else:
        assert ("Restored 3 path(s)" if paths else "matches HEAD") in result and "RESTORE_" not in result, result
        assert (repo / "tracked.txt").read_text(encoding="utf-8") == "tracked.txt base\n"
        assert _status(repo, "tracked.txt") == []


@pytest.mark.parametrize("paths,missing", [(None, False), (["dir"], False), (["dir/a.txt"], False),
                                            (["dir/a.txt"], True)])
def test_a_folder_turned_into_a_file_returns_inside_its_scope_only(project, paths, missing):
    """The reverse change returns HEAD's folder, untracked and ignored neighbors as their scope says;
    restoring only a child would delete the staged file outside that scope, so it is reported instead."""
    registry, repo = project
    _git(repo, "rm", "-rq", "dir")
    (repo / "dir").write_text("staged file\n", encoding="utf-8", newline="\n")  # LF: Git's bytes are compared below
    _git(repo, "add", "dir")
    if missing:
        (repo / "dir").unlink()  # the unique outside-scope bytes now live only in the index
    entries = _git(repo, "ls-files", "-s", "-z")
    (repo / "keep.ignored").write_text("ignored neighbor\n", encoding="utf-8")
    (repo / "loose.txt").write_text("untracked neighbor\n", encoding="utf-8")

    result = _restore(registry, **({"paths": paths} if paths else {}))

    assert (repo / "keep.ignored").read_text(encoding="utf-8") == "ignored neighbor\n"
    if paths == ["dir/a.txt"]:
        assert "RESTORE_PARTIAL" in result and "dir/a.txt" in result, result
        assert _git(repo, "ls-files", "-s", "-z") == entries
        assert _git(repo, "show", ":dir") == "staged file\n"
        if missing:
            assert not (repo / "dir").exists()
        else:
            assert (repo / "dir").read_text(encoding="utf-8") == "staged file\n"
        assert _status(repo, "dir") == ["AD dir" if missing else "A  dir", "D  dir/a.txt"]
    else:
        assert ("Restored 2 path(s)" if paths else "matches HEAD") in result and "RESTORE_" not in result, result
        assert (repo / "dir" / "a.txt").read_text(encoding="utf-8") == "dir/a.txt base\n"
        assert (repo / "loose.txt").exists() is bool(paths)  # the untracked neighbor goes with the whole scope


@pytest.mark.parametrize("on_disk", [True, False])
def test_restore_head_file_wont_displace_an_unselected_staged_child(project, on_disk):
    registry, repo = project
    _git(repo, "rm", "tracked.txt")
    folder = repo / "tracked.txt"
    folder.mkdir()
    child = folder / "outside-selection.bin"
    child.write_bytes(b"only staged copy\n")
    _git(repo, "add", "tracked.txt/outside-selection.bin")
    if not on_disk:
        child.unlink()
        folder.rmdir()
    paths = ["track*d.txt"]  # the staged deletion, not the new descendant
    index = _git(repo, "ls-files", "-s")
    assert _status(repo, *paths) == ["D  tracked.txt"]

    preview = _restore(registry, paths=paths, confirm=False)
    result = _restore(registry, paths=paths)

    assert "tracked.txt; held" in preview and "unselected index entry" in preview, preview
    assert "RESTORE_PARTIAL" in result and "tracked.txt; held" in result, result
    assert _git(repo, "ls-files", "-s") == index and child.exists() is on_disk
    if on_disk:
        assert child.read_bytes() == b"only staged copy\n"


@pytest.mark.parametrize("intent", [False, True], ids=["staged", "intent-to-add"])
def test_restoring_only_a_staged_replacement_does_not_checkout_head_children(project, intent):
    registry, repo = project
    _git(repo, "rm", "dir/a.txt")
    (repo / "dir").write_bytes(b"staged stem\n")
    _git(repo, "add", *(["-N"] if intent else []), "dir")
    paths = ["di?" if intent else "*ir"]  # the replacement, not the staged deletion below it
    assert _status(repo, *paths) == [" A dir" if intent else "A  dir"]

    result = _restore(registry, paths=paths)

    assert "Restored 1 path(s)" in result and not (repo / "dir").exists(), result
    assert _git(repo, "ls-files", "--", "dir") == ""
    assert _status(repo, "dir/a.txt") == ["D  dir/a.txt"]


@pytest.mark.parametrize("occupant", ["untracked", "ignored", "fifo"])
def test_staged_deletion_only_discards_a_replacement_when_it_is_selected(project, occupant):
    registry, repo = project
    path = repo / "deleted.txt"
    original = path.read_bytes()
    _git(repo, "rm", "deleted.txt")
    if occupant == "fifo":
        if not hasattr(os, "mkfifo"):
            pytest.skip("requires a FIFO")
        os.mkfifo(path)
    else:
        path.write_bytes(b"replacement\n")
        if occupant == "ignored":
            rule = repo / ".gitignore"
            rule.write_bytes(rule.read_bytes() + b"/deleted.txt\n")
            assert _status(repo, "deleted.txt") == ["D  deleted.txt"]
    args = {"paths": ["deleted.txt"]}

    preview = _restore(registry, confirm=False, **args)
    result = _restore(registry, **args)

    if occupant == "untracked":
        assert "D / -, - / untracked" in preview and "Restored 1 path(s)" in result, (preview, result)
        assert _status(repo, "deleted.txt") == []
        assert path.read_bytes() == original
    else:
        assert "held" in preview and "RESTORE_PARTIAL" in result, (preview, result)
        assert _git(repo, "ls-files", "--", "deleted.txt") == ""
        if occupant == "fifo":
            assert stat.S_ISFIFO(path.lstat().st_mode)
        else:
            assert path.read_bytes() == b"replacement\n"
            assert (repo / ".gitignore").read_bytes().endswith(b"/deleted.txt\n")


def test_case_only_rename_restores_both_sides_but_not_through_an_unselected_alias(project):
    registry, repo = project
    path = repo / "old.txt"
    original = path.read_bytes()
    insensitive = (repo / "OLD.txt").exists()
    _git(repo, "mv", "old.txt", "OLD.txt")
    (repo / "OLD.txt").write_bytes(b"new work\n")
    index = _git(repo, "ls-files", "-s", "--", "OLD.txt")

    narrow = _restore(registry, paths=["old.txt"])

    assert ("RESTORE_PARTIAL" in narrow) is insensitive, narrow
    assert _git(repo, "ls-files", "-s", "--", "OLD.txt") == index
    assert (repo / "OLD.txt").read_bytes() == b"new work\n"
    full = _restore(registry, paths=["old.txt", "OLD.txt"])
    assert "RESTORE_" not in full and _status(repo) == [], full
    assert "OLD.txt" not in os.listdir(repo) and path.read_bytes() == original


@pytest.mark.parametrize("code", ["UU", "UD"])
def test_restore_one_conflict_keeps_the_other_paths_index_stages(project, code):
    registry, repo = project
    path = repo / "tracked.txt"
    original = path.read_bytes()
    stages = []
    for name in ("tracked.txt", "neighbor.txt"):
        base = _git(repo, "rev-parse", f"HEAD:{name}").strip()
        ours = _git(repo, "rev-parse", "HEAD:old.txt").strip()
        theirs = _git(repo, "rev-parse", "HEAD:deleted.txt").strip()
        stages.append(f"0 {'0' * len(base)}\t{name}\n")
        sides = (base, ours) if name == "tracked.txt" and code == "UD" else (base, ours, theirs)
        stages.extend(f"100644 {oid} {i}\t{name}\n" for i, oid in enumerate(sides, 1))
        (repo / name).write_bytes(b"uncommitted resolution\n")
    subprocess.run(["git", "update-index", "--index-info"], cwd=repo, check=True, input="".join(stages).encode())
    index = _git(repo, "ls-files", "-s", "--", "neighbor.txt")
    assert _status(repo, "tracked.txt") == [f"{code} tracked.txt"]
    selected = _git(repo, "ls-files", "-s", "--", "tracked.txt")
    preview = _restore(registry, paths=["tracked.txt"], confirm=False)
    assert _git(repo, "ls-files", "-s", "--", "tracked.txt") == selected
    assert path.read_bytes() == b"uncommitted resolution\n"

    result = _restore(registry, paths=["tracked.txt"])

    for text in (preview, result):
        assert f"conflict {code} (working entry: file)  tracked.txt; restore index and file" in text, text
    assert "Restored 1 path(s)" in result and _status(repo, "tracked.txt") == [], result
    assert path.read_bytes() == original
    assert _git(repo, "ls-files", "-s", "--", "neighbor.txt") == index
    assert (repo / "neighbor.txt").read_bytes() == b"uncommitted resolution\n"


def test_preview_names_the_scope_with_staged_changes_and_additions(project):
    registry, repo = project
    _outside(repo)
    _changes(repo, "mixed")
    before = _status(repo)

    preview = registry.execute("vcs_restore", {"confirm": False, "paths": ["new.txt", "untracked.txt", "tracked.txt"]})

    assert "new.txt" in preview and "untracked.txt" in preview and "tracked.txt" in preview, preview
    assert "neighbor.txt" not in preview and "staged-neighbor.txt" not in preview
    assert "confirm=true" in preview and _status(repo) == before


def test_nothing_in_scope_is_an_honest_no_op(project):
    registry, repo = project
    _outside(repo)
    before = _status(repo)

    result = _restore(registry, paths=["tracked.txt"])

    assert "Nothing to restore" in result and "Restored" not in result, result
    assert _status(repo) == before


@pytest.mark.parametrize("staged_deletion", [False, True])
def test_restore_keeps_a_unicode_file_ignored_under_gits_native_spelling(project, staged_deletion):
    registry, repo = project
    nfc, nfd = "caf\u00e9.txt", "cafe\u0301.txt"
    _git(repo, "config", "core.precomposeunicode", "true")
    (repo / ".gitignore").write_bytes(f"/{nfc}\n".encode())
    _git(repo, "add", ".gitignore")
    if staged_deletion:
        (repo / nfc).write_bytes(b"old tracked version\n")
        _git(repo, "add", "-f", "--", nfc)
    _git(repo, "commit", "-qm", "Unicode ignore rule")
    if staged_deletion:
        _git(repo, "rm", "-q", "--", nfc)
    kept = repo / nfd
    kept.write_bytes(b"initially ignored bytes\n")
    if any(row.startswith("?? ") for row in _status(repo)):
        pytest.skip("requires Git's native directory precomposition")
    raw_rows = _git(repo, "-c", "core.precomposeunicode=false", "status", "--porcelain=v1", "-z",
                    "--untracked-files=all", "--no-renames").split("\0")
    assert f"?? {nfd}" in raw_rows
    assert _status(repo) == ([f"D  {nfc}"] if staged_deletion else [])
    loose = repo / "libre\u0301.txt"
    loose.write_bytes(b"nonignored Unicode file\n")
    edited = repo / "tracked.txt"
    base = edited.read_bytes()
    edited.write_bytes(b"visible edit\n")
    index = _git(repo, "ls-files", "-s", "-z")

    preview = _restore(registry, confirm=False)
    assert kept.read_bytes() == b"initially ignored bytes\n"
    result = _restore(registry)

    assert kept.read_bytes() == b"initially ignored bytes\n"
    assert _git(repo, "ls-files", "-s", "-z") == index
    assert edited.read_bytes() == base and not loose.exists(), (preview, result)
    if staged_deletion:
        assert f"{nfc}; held: a staged deletion has a working entry outside the discard set" in preview, preview
        assert "RESTORE_PARTIAL" in result and nfc in result and "matches HEAD" not in result, result
    else:
        assert nfd not in preview and nfc not in preview and "RESTORE_" not in result, (preview, result)


@pytest.mark.parametrize("nested", [False, True], ids=["root", "subfolder"])
@pytest.mark.parametrize("selected", [False, True], ids=["native-miss", "native-match"])
@pytest.mark.parametrize("staged_deletion", [False, True], ids=["loose", "recreated"])
def test_restore_unicode_glob_uses_native_scope_for_preview_and_apply(project, nested, selected, staged_deletion):
    registry, repo = project
    folder = repo / "dir" if nested else repo
    registry._ctx.workspace_root = folder
    composed, decomposed = "caf\u00e91[ab].txt", "cafe\u03011[ab].txt"
    physical, neighbor = folder / decomposed, folder / "cafe\u03011a.txt"
    staged_name = (folder / composed).relative_to(repo).as_posix()
    _git(repo, "config", "core.precomposeunicode", "true")
    if staged_deletion:
        (folder / composed).write_bytes(b"HEAD bytes\n")
        _git(repo, "add", "--", staged_name)
        _git(repo, "commit", "-qm", "one selected candidate")
        _git(repo, "rm", "--", staged_name)
    physical.write_bytes(b"working bytes\n")
    neighbor.write_bytes(b"outside the mask\n")
    raw_name = physical.relative_to(repo).as_posix()
    raw_rows = _git(repo, "-c", "core.precomposeunicode=false", "status", "--porcelain=v1", "-z",
                    "--untracked-files=all").split("\0")
    if f"?? {staged_name}" not in _status(repo) or f"?? {raw_name}" not in raw_rows:
        pytest.skip("requires different native and physical names in Git status")
    scope = [(("caf\u00e9" if selected else "cafe") + "*].txt")]
    before = _git(repo, "ls-files", "-s", "-z")

    preview = _restore(registry, paths=scope, confirm=False)
    assert physical.read_bytes() == b"working bytes\n" and _git(repo, "ls-files", "-s", "-z") == before
    result = _restore(registry, paths=scope)

    assert neighbor.read_bytes() == b"outside the mask\n"
    if not selected:
        assert "Nothing to restore" in preview and "Nothing to restore" in result, (preview, result)
        assert physical.read_bytes() == b"working bytes\n" and _git(repo, "ls-files", "-s", "-z") == before
    elif staged_deletion:
        assert "restore index and file" in preview and "Restored 1 path(s)" in result, (preview, result)
        assert physical.read_bytes() == b"HEAD bytes\n" and _git(repo, "show", f":{staged_name}") == "HEAD bytes\n"
    else:
        assert raw_name in preview and "Restored 1 path(s)" in result, (preview, result)
        assert not physical.exists() and _git(repo, "ls-files", "-s", "-z") == before


@pytest.mark.parametrize("reverse,scope,edited", [
    (False, "file", True),
    (False, "file-slash", True),
    (False, "file-dot", True),
    (True, "directory", True),
    (True, "directory-slash", True),
    (True, "directory-dot", True),
    (False, "bound-glob", True),
    (True, "all", True),
    (False, "all", False),
])
def test_restore_uses_the_one_indexed_name_of_a_unicode_alias(project, reverse, scope, edited):
    from ouroboros.tools.registry import ToolContext

    registry, repo = project
    nfc, nfd = "caf\u00e9", "cafe\u0301"
    a, b = (nfd, nfc) if reverse else (nfc, nfd)
    indexed, disk = f"{a}/{b}.txt", f"{b}/{a}.txt"
    working = repo / disk
    working.parent.mkdir()
    working.write_bytes(b"base\n")
    if not (repo / indexed).exists():
        pytest.skip("requires a filesystem that aliases these Unicode spellings")
    assert (repo / indexed).samefile(working)
    raw = ("-c", "core.precomposeunicode=false")
    blob = _git(repo, "hash-object", "-w", "--", disk).strip()
    # Pin the index spelling independently of the spelling returned by readdir.
    _git(repo, *raw, "update-index", "--add", "--cacheinfo", f"100644,{blob},{indexed}")
    _git(repo, *raw, "commit", "-qm", "Unicode spelling")
    _git(repo, "config", "core.precomposeunicode", "false" if reverse else "true")
    index = _git(repo, *raw, "ls-files", "-s", "-z")
    assert f"\t{indexed}\0" in index and f"\t{disk}\0" not in index

    paths = {"file": [disk], "file-slash": [disk + "/"], "file-dot": [disk + "/."],
             "directory": [b], "directory-slash": [b + "/"], "directory-dot": [b + "/."],
             "bound-glob": ["*.txt"], "all": []}[scope]
    if scope == "bound-glob":
        system = repo.parent / "system"
        registry.set_context(ToolContext(repo_dir=system, system_repo_dir=system, drive_root=repo.parent / "data",
                                         workspace_root=working.parent, workspace_mode="external",
                                         task_id="restore-test"))
    outside = _outside(repo) if paths else None
    before = outside() if outside else None
    body = b"worktree edit longer than base\n" if edited else b"base\n"
    working.write_bytes(body)
    index = _git(repo, *raw, "ls-files", "-s", "-z")

    preview = _restore(registry, paths=paths, confirm=False)
    assert working.read_bytes() == body and _git(repo, *raw, "ls-files", "-s", "-z") == index
    result = _restore(registry, paths=paths)

    selected_edit = edited and scope not in {"file-slash", "file-dot"}
    if selected_edit:
        assert indexed in preview and "restore index and file" in preview and "untracked" not in preview, preview
        assert ("Restored 1 path(s)" if paths else "Working directory matches HEAD") in result, result
    else:
        assert "Nothing to restore" in preview and "Nothing to restore" in result, (preview, result)
    assert "RESTORE_" not in result, result
    assert (repo / indexed).read_bytes() == working.read_bytes() == (b"base\n" if selected_edit else body)
    assert _git(repo, *raw, "ls-files", "-s", "-z") == index
    if outside:
        assert outside() == before


@pytest.mark.parametrize("staged_deletion", [False, True])
def test_restore_resolves_disk_spelling_with_case_and_normalization_change(project, staged_deletion):
    registry, repo = project
    indexed, disk = "caf\u00e9.txt", "CAFE\u0301.TXT"
    working = repo / disk
    working.write_bytes(b"base\n")
    if not (repo / indexed).exists():
        pytest.skip("requires a filesystem aliasing both case and Unicode normalization")
    assert (repo / indexed).samefile(working)

    _git(repo, "config", "core.precomposeunicode", "false")
    blob = _git(repo, "hash-object", "-w", "--", disk).strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},{indexed}")
    _git(repo, "commit", "-qm", "index spelling")
    if staged_deletion:
        _git(repo, "update-index", "--force-remove", "--", indexed)
    edited = b"uncommitted working version\n"
    working.write_bytes(edited)

    outside = _outside(repo)
    before = outside()
    index = _git(repo, "ls-files", "-s", "-z")

    preview = _restore(registry, confirm=False, paths=[disk])
    assert indexed in preview and "restore index and file" in preview, preview
    assert working.read_bytes() == edited and _git(repo, "ls-files", "-s", "-z") == index

    result = _restore(registry, paths=[disk])
    assert "Restored 1 path(s)" in result and "RESTORE_" not in result, result
    assert (repo / indexed).read_bytes() == b"base\n"
    assert _git(repo, "show", f":{indexed}") == "base\n"
    assert outside() == before


@pytest.mark.parametrize("staged_deletion", [False, True], ids=["modified", "recreated"])
def test_native_untracked_row_does_not_survive_restore_to_decomposed_index_name(project, staged_deletion):
    registry, repo = project
    indexed, disk = "cafe\u0301.txt", "caf\u00e9.txt"
    path, alias = repo / indexed, repo / disk
    base, edited = b"base\n", b"only working version before restore\n"
    path.write_bytes(base)
    if not alias.exists() or not path.samefile(alias):
        pytest.skip("requires one directory entry for the two Unicode spellings")
    _git(repo, "config", "core.precomposeunicode", "true")
    raw = ("-c", "core.precomposeunicode=false")
    blob = _git(repo, *raw, "hash-object", "-w", "--", indexed).strip()
    _git(repo, *raw, "update-index", "--add", "--cacheinfo", f"100644,{blob},{indexed}")
    _git(repo, *raw, "commit", "-qm", "decomposed index name")
    entry = (*raw, "ls-files", "-s", "-z", "--", indexed)
    original = _git(repo, *entry)
    assert f"\t{indexed}\0" in original
    if indexed not in os.listdir(repo) or f"?? {disk}" not in _status(repo):
        pytest.skip("requires Git to report the already-indexed physical name as native untracked")
    if staged_deletion:
        _git(repo, *raw, "rm", "--cached", "--", indexed)
    path.unlink()
    alias.write_bytes(edited)
    outside = _outside(repo)
    before = outside()
    index = _git(repo, *entry)

    preview = _restore(registry, paths=[disk], confirm=False)
    assert _git(repo, *entry) == index and alias.read_bytes() == edited
    assert indexed in preview and "restore index and file" in preview, preview
    assert ("D / -, - / untracked" in preview) is staged_deletion, preview
    result = _restore(registry, paths=[disk])

    assert "Restored 1 path(s)" in result and "RESTORE_" not in result, result
    assert set(os.listdir(repo)) & {indexed, disk} == {indexed}
    assert path.read_bytes() == base and _git(repo, *entry) == original
    assert outside() == before


def test_restore_keeps_distinct_unicode_entries_distinct_even_when_hard_linked(project):
    registry, repo = project
    nfc, nfd = "caf\u00e9.txt", "cafe\u0301.txt"
    tracked, loose = repo / nfc, repo / nfd
    tracked.write_bytes(b"tracked bytes\n")
    if loose.exists():
        pytest.skip("requires two distinct directory entries")
    raw = ("-c", "core.precomposeunicode=false")
    _git(repo, *raw, "add", "--", nfc)
    _git(repo, *raw, "commit", "-qm", "tracked Unicode name")
    try:
        os.link(tracked, loose)
    except OSError as exc:
        pytest.skip(f"requires hard links: {exc}")
    index = _git(repo, *raw, "ls-files", "-s", "-z")

    preview = _restore(registry, paths=[nfd], confirm=False)
    result = _restore(registry, paths=[nfd])

    assert nfd in preview and "untracked" in preview and nfc not in preview, preview
    assert "Restored 1 path(s)" in result and "RESTORE_" not in result, result
    assert not loose.exists() and tracked.read_bytes() == b"tracked bytes\n"
    assert _git(repo, *raw, "ls-files", "-s", "-z") == index


@pytest.mark.parametrize("project", ["unborn"], indirect=True)
@pytest.mark.parametrize("intent", [False, True], ids=["staged", "intent-to-add"])
def test_unborn_branch_only_cleans_untracked_without_discarding_the_index(project, intent):
    registry, repo = project
    first, loose = repo / "first.txt", repo / "loose.txt"
    first.write_bytes(b"first staged version\n")
    _git(repo, "add", *(["-N"] if intent else []), first.name)
    first.write_bytes(b"different working version\n")
    loose.write_bytes(b"untracked\n")
    index = _git(repo, "ls-files", "-s", "-z")
    before = _status(repo)
    assert index and any(row.endswith(first.name) for row in before)

    for confirm in (False, True):
        refused = _restore(registry, confirm=confirm)  # both paths selected
        assert "HEAD has no commit" in refused and "RESTORE_BLOCKED" in refused, refused
        assert first.read_bytes() == b"different working version\n" and loose.read_bytes() == b"untracked\n"
        assert _git(repo, "ls-files", "-s", "-z") == index and _status(repo) == before

    removed = _restore(registry, paths=[loose.name])

    assert "Removed 1 untracked path(s)" in removed and "to HEAD" not in removed, removed
    assert not loose.exists() and first.read_bytes() == b"different working version\n"
    assert _git(repo, "ls-files", "-s", "-z") == index and _status(repo) == [row for row in before if row != "?? loose.txt"]


def test_restore_leaves_an_orphan_with_prior_head_history_untouched(project):
    registry, repo = project
    _git(repo, "switch", "--orphan", "orphan")
    assert (repo / ".git/logs/HEAD").stat().st_size > 0
    loose = repo / "loose.txt"
    loose.write_bytes(b"new work\n")
    index = _git(repo, "ls-files", "-s", "-z")
    result = _restore(registry, paths=[loose.name])
    assert "could not be read or verified as unborn" in result, result
    assert loose.read_bytes() == b"new work\n" and _git(repo, "ls-files", "-s", "-z") == index


def test_head_moving_during_the_plan_stops_before_discarding_files(project, monkeypatch):
    from ouroboros.tools import git_vcs_ops

    registry, repo = project
    tracked, loose = repo / "tracked.txt", repo / "loose.txt"
    tracked.write_bytes(b"tracked edit\n")
    loose.write_bytes(b"untracked\n")
    head = _git(repo, "rev-parse", "HEAD")
    plan_restore = git_vcs_ops._plan_restore

    def advance_head(*args):
        plan = plan_restore(*args)
        _git(repo, "commit", "--allow-empty", "-qm", "advance HEAD")
        return plan

    monkeypatch.setattr(git_vcs_ops, "_plan_restore", advance_head)
    result = _restore(registry)

    assert _git(repo, "rev-parse", "HEAD") != head
    assert "Target HEAD changed" in result and "RESTORE_BLOCKED" in result, result
    assert tracked.read_bytes() == b"tracked edit\n" and loose.read_bytes() == b"untracked\n"
    assert _status(repo) == [" M tracked.txt", "?? loose.txt"]


def test_index_lock_failure_is_reported_and_changes_nothing(project):
    registry, repo = project
    paths = _changes(repo, "mixed")
    (repo / ".git" / "index.lock").write_text("", encoding="utf-8")
    before = _status(repo)

    result = _restore(registry, paths=paths)

    assert "RESTORE_ERROR" in result and "index.lock" in result, result
    assert _status(repo) == before


def test_restore_preview_does_not_start_the_named_file_monitor(project):
    """The monitor check of tests/test_vcs_read_slice.py:316, for the restore preview (#6659
    defect 3): a project whose Git settings name a file monitor must not have it started by a
    confirm=false preview, before anybody confirms the restore."""
    registry, repo = project
    marker = repo / "helper-ran"
    helper = repo / "helper.sh"
    helper.write_text(f"#!/bin/sh\ntouch {shlex.quote(marker.as_posix())}\nprintf x\n",
                      encoding="utf-8", newline="\n")
    helper.chmod(0o755)
    # Git hands these values to sh, which would eat a Windows path's backslashes: then nothing
    # could execute and the check below would hold vacuously.
    command = shlex.quote(helper.as_posix())
    _git(repo, "config", "core.fsmonitor", command)
    _changes(repo, "modified")
    # Prove the configured monitor can execute for this repository: Git itself starts it.
    _git(repo, "status")
    assert marker.exists()
    marker.unlink()

    preview = _restore(registry, confirm=False)

    assert "RESTORE_" not in preview, preview
    assert "tracked.txt" in preview  # the preview really read the worktree
    assert not marker.exists()
