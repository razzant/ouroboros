"""Real Git witnesses for retention of ignored files across preview and stash replay."""

import os
import stat
import subprocess
import sys
import unicodedata
from types import SimpleNamespace

import pytest

from ouroboros import argv_budget
from ouroboros.git_observation import host_git_env
from supervisor import git_ops, update_merge
from supervisor.git_ops_rescue import ignored_transition_refusal
from tests.test_git_ops_rescue_snapshot import (
    _fail_first_tree_command, _git_state, _ignored_rules_repo, _owner_file, _target_commit,
)
from tests.test_update_dirty_stash import _git


_PRIVATE = b"private witness\x00\xff\r\n"


def _commit(repo, *paths):
    _git(repo, "add", "--", *paths).check_returncode()
    _git(repo, "commit", "-qm", "fixture rules").check_returncode()


def _stash_work(repo):
    _git(repo, "stash", "push", "-qu").check_returncode()
    result = _git(repo, "rev-parse", "--verify", "stash@{0}")
    result.check_returncode()
    return result.stdout.strip()


def _private(repo, path):
    _owner_file(repo, path, _PRIVATE)
    assert _git(repo, "check-ignore", "-q", "--", path).returncode == 0
    return repo / path


@pytest.mark.skipif(os.name != "posix", reason="POSIX symlink target requires an otherwise empty directory")
def test_restart_refuses_cleanup_when_excludes_link_needs_parent_traversal(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "config", "core.symlinks", "true").check_returncode()
    _git(repo, "config", "core.excludesFile", "top/source").check_returncode()
    (repo / "sub").mkdir()
    (repo / "top").symlink_to("sub/../one", target_is_directory=True)
    _commit(repo, "top", _owner_file(repo, "one/source", b"draft.local\n"))
    assert ignored_transition_refusal(local_dirty=False) == ""  # no ignored payload at risk yet
    draft = _private(repo, "draft.local")
    before = _git_state(repo)
    _fail_first_tree_command(monkeypatch)

    ok, reason = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    assert not ok and "parent traversal" in reason and "draft.local" in reason, reason
    assert _git_state(repo) == before and (repo / "sub").is_dir()
    assert draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize("keeps", [False, True], ids=["drops-pattern", "comment-only"])
def test_absolute_excludes_alias_of_checkout_uses_landing_rules(tmp_path, monkeypatch, keeps):
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch)
    physical = repo.resolve()
    alias = physical.with_name(physical.name.swapcase())
    if not alias.is_dir() or not alias.samefile(physical):
        pytest.skip("filesystem has no case alias for the checkout root")
    rule = _owner_file(repo, "Rules.txt", b"draft.local\n")
    _commit(repo, rule)
    _git(repo, "config", "core.excludesFile", str(alias / rule)).check_returncode()
    target = _target_commit(tmp_path, repo, rule, b"# update\n" + (b"draft.local\n" if keeps else b""))
    draft = _private(repo, "draft.local")
    before = _git_state(repo)

    reason = ignored_transition_refusal(target, local_dirty=False)

    assert (not reason if keeps else "draft.local" in reason), reason
    assert _git_state(repo) == before and draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize("where", ["in-checkout", "external-to-checkout", "external-parent", "wholly-external"])
def test_configured_excludes_reparse_metadata_requires_proof_only_with_ignored_files(tmp_path, monkeypatch, where):
    """Imitate Windows lstat reparse metadata; Git otherwise uses an ordinary directory."""
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch)
    _commit(repo, _owner_file(repo, "rules/source", b"draft.local\n"))
    destination = repo.resolve() / "rules"
    folder = destination if where == "in-checkout" else tmp_path.resolve() / "profile"
    if folder != destination:
        _owner_file(folder, "source", b"draft.local\n")
    if where == "wholly-external":
        destination = tmp_path.resolve() / "redirected-profile"
        _owner_file(destination, "source", b"draft.local\n")
    configured = folder / "source"
    if where == "external-parent":
        # Normal Win32 paths consume '..' before following a junction. A walk
        # through its target would instead look under unrelated/ and miss the rule.
        destination = tmp_path.resolve() / "unrelated" / "redirected-profile"
        destination.mkdir(parents=True)
        configured = folder / ".." / repo.name / "rules" / "source"
    _git(repo, "config", "core.excludesFile", str(configured)).check_returncode()
    lstat, readlink = type(folder).lstat, os.readlink

    def observe(path, *args, **kwargs):
        info = lstat(path, *args, **kwargs)
        if path == folder:
            return SimpleNamespace(st_mode=info.st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return info

    monkeypatch.setattr(type(folder), "lstat", observe)
    monkeypatch.setattr(os, "readlink", lambda path, *args, **kwargs: str(destination)
                        if os.fsdecode(path) == str(folder) else readlink(path, *args, **kwargs))
    assert ignored_transition_refusal(local_dirty=False) == ""
    draft = _private(repo, "draft.local")
    before = _git_state(repo)

    reason = ignored_transition_refusal(local_dirty=False)

    assert (not reason if where == "wholly-external" else "reparse point" in reason and "draft.local" in reason), reason
    assert _git_state(repo) == before and draft.read_bytes() == _PRIVATE


@pytest.mark.skipif(os.name != "posix", reason="native directory symlinks")
def test_absent_default_excludes_under_external_home_link_keeps_ordinary_update(tmp_path, monkeypatch):
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, b"draft.local\n")
    home, actual = tmp_path / "home", tmp_path / "external-profile"
    actual.mkdir()
    home.symlink_to(actual, target_is_directory=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    target = _target_commit(tmp_path, repo, ".gitignore", b"draft.local\n# incoming comment\n")
    draft = _private(repo, "draft.local")

    assert ignored_transition_refusal(target, local_dirty=False) == ""
    assert draft.read_bytes() == _PRIVATE


@pytest.mark.skipif(os.name != "posix", reason="native directory symlinks")
def test_auto_return_refuses_link_edit_relocated_to_excludes_address(tmp_path, monkeypatch):
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "config", "core.symlinks", "true").check_returncode()
    _git(repo, "config", "merge.renames", "true").check_returncode()
    outside = tmp_path / "outside"
    _owner_file(outside, "one/source", b"draft.local\n")
    _owner_file(outside, "two/source", b"# ordinary text\n")
    previous, middle = repo / "previous", repo / "middle"
    previous.symlink_to(outside / "one", target_is_directory=True)
    _commit(repo, "previous")
    previous.unlink()
    previous.symlink_to(outside / "two", target_is_directory=True)
    stash = _stash_work(repo)
    _git(repo, "mv", "previous", "middle").check_returncode()
    _git(repo, "commit", "-qm", "relocate the original link").check_returncode()
    (outside / "top").symlink_to(middle, target_is_directory=True)
    _git(repo, "config", "core.excludesFile", str(outside / "top" / "source")).check_returncode()
    draft = _private(repo, "draft.local")
    before = _git_state(repo)
    capture = git_ops.git_capture

    def read_only(cmd, **kwargs):
        assert cmd[1:3] != ["stash", "apply"], cmd
        return capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", read_only)
    result = update_merge.restore_update_stash(stash)

    assert result.status == "preserved" and "middle" in result.note and "draft.local" in result.note, result
    assert _git_state(repo) == before and middle.readlink() == outside / "one"
    assert _git(repo, "rev-parse", "stash@{0}").stdout.strip() == stash
    assert _git(repo, "check-ignore", "-q", "--", "draft.local").returncode == 0
    assert draft.read_bytes() == _PRIVATE


@pytest.mark.skipif(os.name != "posix", reason="native directory symlinks")
@pytest.mark.parametrize("retarget", [True, False], ids=["retarget-link", "restore-unrelated-edit"])
def test_auto_return_rechecks_intermediate_excludes_links(tmp_path, monkeypatch, retarget):
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "config", "core.symlinks", "true").check_returncode()
    _git(repo, "config", "core.excludesFile", "top/source").check_returncode()
    middle = repo / "middle"
    (repo / "top").symlink_to("middle", target_is_directory=True)
    middle.symlink_to("one" if retarget else "two", target_is_directory=True)
    _commit(repo, "top", "middle", _owner_file(repo, "one/source", b"draft.local\n"),
            _owner_file(repo, "two/source", b"# no draft exclusion here\n"))
    if retarget:
        middle.unlink()
        middle.symlink_to("two", target_is_directory=True)
    else:
        _owner_file(repo, "f.txt", b"unrelated local work\n")
    stash = _stash_work(repo)
    if not retarget:
        # The landed commit points to a different directory than the stash base
        # and tip. An unrelated replay must not inspect that old link as a write.
        middle.unlink()
        middle.symlink_to("one", target_is_directory=True)
        _commit(repo, "middle")
    draft = _private(repo, "draft.local")
    before = _git_state(repo)
    capture = git_ops.git_capture
    applies = []

    def observe(cmd, **kwargs):
        if cmd[1:3] == ["stash", "apply"]:
            applies.append(cmd[3])
            assert not retarget, "automatic restore started before proving the link would survive"
        return capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", observe)

    result = update_merge.restore_update_stash(stash)

    if retarget:
        assert result.status == "preserved" and "middle" in result.note and "draft.local" in result.note, result
        assert _git_state(repo) == before and not applies
    else:
        assert result.status == "restored" and applies == [stash], result
        assert (repo / "f.txt").read_bytes() == b"unrelated local work\n"
    assert os.readlink(middle) == "one"
    assert _git(repo, "rev-parse", "stash@{0}").stdout.strip() == stash
    assert _git(repo, "check-ignore", "-q", "--", "draft.local").returncode == 0
    assert draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize("relevant", [True, False], ids=["incoming-rule", "unrelated-comment-rule"])
def test_auto_return_checks_renames_from_stash_base_to_landed_head(tmp_path, monkeypatch, relevant):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"/dir/private.txt\n")
    _git(repo, "config", "merge.renames", "true").check_returncode()
    template = b"private.txt\nlong-unused-name-one\nlong-unused-name-two\n"
    _owner_file(repo, "src/template.txt", template)
    _commit(repo, "src/template.txt")
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    moved = "dir/.gitignore" if relevant else "src/moved.txt"
    (repo / moved).parent.mkdir(exist_ok=True)
    _git(repo, "mv", "src/template.txt", moved).check_returncode()
    if relevant:
        _owner_file(repo, ".gitignore", b"# the nested rule now owns this pattern\n")
        _commit(repo, ".gitignore")
    else:
        _commit(repo, _owner_file(repo, "docs/.gitignore", b"# an independent rule source\n"))
    _git(repo, "checkout", "-q", branch).check_returncode()
    edited = template.split(b"\n", 1)[1]
    _owner_file(repo, "src/template.txt", edited)
    stash = _stash_work(repo)
    _git(repo, "checkout", "-q", "remote-sim").check_returncode()
    draft = _private(repo, "dir/private.txt")  # can appear after landing, before boot restore
    before = _git_state(repo)

    result = update_merge.restore_update_stash(stash)

    if relevant:
        assert result.status == "preserved" and moved in result.note, result
        assert _git_state(repo) == before
        assert (repo / moved).read_bytes() == template
    else:
        assert result.status == "restored", result
        assert (repo / moved).read_bytes() == edited
    assert _git(repo, "rev-parse", "stash@{0}").stdout.strip() == stash
    assert _git(repo, "check-ignore", "-q", "dir/private.txt").returncode == 0
    assert draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize(("incoming", "body", "kept", "accepted"), [
    pytest.param(".gitignore", b"!draft.local\n", "new/draft.local", False, id="relocated-rule"),
    pytest.param("draft.local", b"version prior to update\n", "new/draft.local", False, id="relocated-file"),
    pytest.param("draft.local", b"version prior to update\n", "elsewhere/draft.local", True, id="unaffected-directory"),
])
def test_stash_tracked_additions_can_follow_directory_renames(tmp_path, monkeypatch, incoming, body, kept, accepted):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"draft.local\n")
    _git(repo, "config", "merge.renames", "true").check_returncode()
    _git(repo, "config", "merge.directoryRenames", "true").check_returncode()
    _commit(repo, _owner_file(repo, "old/anchor", b"tracked\n"))
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _git(repo, "mv", "old", "new").check_returncode()
    _git(repo, "commit", "-qm", "move tracked directory").check_returncode()
    _git(repo, "checkout", "-q", branch).check_returncode()
    _git(repo, "add", "-f", "--", _owner_file(repo, f"old/{incoming}", body)).check_returncode()
    stash = _stash_work(repo)
    _git(repo, "checkout", "-q", "remote-sim").check_returncode()
    draft = _private(repo, kept)
    before = _git_state(repo)

    result = update_merge.restore_update_stash(stash)

    relocated = "new/" + incoming
    if accepted:
        assert result.status == "restored", result
        assert (repo / relocated).read_bytes() == body
    else:
        assert result.status == "preserved" and relocated in result.note, result
        assert _git_state(repo) == before
        if incoming == ".gitignore":
            assert not (repo / relocated).exists()
    assert _git(repo, "check-ignore", "-q", "--", kept).returncode == 0
    assert draft.read_bytes() == _PRIVATE


def test_stash_rule_stays_in_a_directory_that_still_exists_on_both_sides(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"draft.local\n")
    _git(repo, "config", "merge.renames", "true").check_returncode()
    _git(repo, "config", "merge.directoryRenames", "true").check_returncode()
    _commit(repo, _owner_file(repo, "old/anchor", b"stays\n"), _owner_file(repo, "old/obsolete", b"removed\n"))
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _git(repo, "rm", "old/obsolete").check_returncode()
    _commit(repo, _owner_file(repo, "new/unrelated", b"independent addition\n"))
    _git(repo, "checkout", "-q", branch).check_returncode()
    rule = _owner_file(repo, "old/.gitignore", b"!draft.local\n")
    _git(repo, "add", "--", rule).check_returncode()
    stash = _stash_work(repo)
    _git(repo, "checkout", "-q", "remote-sim").check_returncode()
    draft = _private(repo, "new/draft.local")

    result = update_merge.restore_update_stash(stash)

    assert result.status == "restored", result
    assert (repo / rule).read_bytes() == b"!draft.local\n"
    assert not (repo / "new/.gitignore").exists()
    assert _git(repo, "check-ignore", "-q", "--", "new/draft.local").returncode == 0
    assert draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize("live_parent_keeps", [False, True], ids=["loose-rule-needed", "tracked-rule-still-keeps"])
def test_auto_return_checks_tracked_rules_before_restoring_the_untracked_parent(tmp_path, monkeypatch, live_parent_keeps):
    root_rule = b"/d/draft.local\n"
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch, root_rule)
    edited = b"# carry the rule separately\n" + (root_rule if live_parent_keeps else b"")
    _owner_file(repo, ".gitignore", edited)
    loose = _owner_file(repo, "d/.gitignore", b"/draft.local\n")
    stash = _stash_work(repo)
    draft = _private(repo, "d/draft.local")
    before = _git_state(repo)

    result = update_merge.restore_update_stash(stash)

    if live_parent_keeps:
        assert result.status == "restored", result
        assert (repo / loose).read_bytes() == b"/draft.local\n"
        assert (repo / ".gitignore").read_bytes() == edited
    else:
        assert result.status == "preserved" and "d/draft.local" in result.note, result
        assert _git_state(repo) == before and not (repo / loose).exists()
        assert (repo / ".gitignore").read_bytes() == root_rule
    assert _git(repo, "rev-parse", "stash@{0}").stdout.strip() == stash
    assert _git(repo, "check-ignore", "-q", "--", "d/draft.local").returncode == 0
    assert draft.read_bytes() == _PRIVATE


def test_auto_return_refuses_before_a_partial_loose_rule_set_can_expose_a_draft(tmp_path, monkeypatch):
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, b"draft.local\n")
    _commit(repo, _owner_file(repo, "d/sub/f/anchor", b"tracked\n"))
    parent = repo / _owner_file(repo, "d/.gitignore", b"!draft.local\n")
    nested = repo / _owner_file(repo, "d/sub/.gitignore", b"draft.local\n")
    stash = _stash_work(repo)
    draft = _private(repo, "d/sub/f/draft.local")
    before = _git_state(repo)
    capture = git_ops.git_capture

    def read_only(cmd, **kwargs):
        assert cmd[1:3] != ["stash", "apply"] and cmd[1] not in ("reset", "clean"), cmd
        return capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", read_only)
    mode = nested.parent.stat().st_mode & 0o777
    if os.name == "posix":
        nested.parent.chmod(0o555)  # Git 2.53 can write the first rule and fail at the second.
    try:
        result = update_merge.restore_update_stash(stash)
    finally:
        if os.name == "posix":
            nested.parent.chmod(mode)

    assert result.status == "preserved" and "d/sub/f/draft.local" in result.note, result
    assert not parent.exists() and not nested.exists()
    assert _git_state(repo) == before and _git(repo, "rev-parse", "stash@{0}").stdout.strip() == stash
    assert draft.read_bytes() == _PRIVATE
    assert _git(repo, "check-ignore", "-q", "--", "d/sub/f/draft.local").returncode == 0


def test_before_stash_checks_partial_removal_of_nested_loose_rules(tmp_path, monkeypatch):
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, b"draft.local\n")
    _commit(repo, _owner_file(repo, "d/sub/f/anchor", b"tracked\n"))
    _commit(repo, _owner_file(repo, ".gitignore", b"draft.local\n/d/sub/\n"))
    rules = {"d/.gitignore": b"!/sub/\n", "d/sub/.gitignore": b"!draft.local\n",
             "d/sub/f/.gitignore": b"draft.local\n"}
    for path, data in rules.items():
        _owner_file(repo, path, data)
        assert _git(repo, "check-ignore", "-q", "--", path).returncode == 1
    name = "d/sub/f/draft.local"
    draft = _private(repo, name)
    before = _git_state(repo)

    reason = ignored_transition_refusal(before_stash=True)

    assert name in reason, reason
    assert all((repo / path).read_bytes() == data for path, data in rules.items())
    assert _git_state(repo) == before and draft.read_bytes() == _PRIVATE
    # All three, no rules and any single rule keep the draft hidden. The two
    # outer rules together expose the directory and then the file.
    (repo / "d/sub/f/.gitignore").unlink()
    assert _git(repo, "check-ignore", "-q", "--", name).returncode == 1
    (repo / "d/sub/.gitignore").unlink()
    assert _git(repo, "check-ignore", "-q", "--", name).returncode == 0
    (repo / "d/.gitignore").unlink()
    assert _git(repo, "check-ignore", "-q", "--", name).returncode == 0


@pytest.mark.parametrize("shape", ["sibling-chains", "nested-comments"])
def test_stash_still_returns_independent_or_comment_only_loose_rules(tmp_path, monkeypatch, shape):
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, b"draft.local\n")
    if shape == "sibling-chains":
        directories = [f"d{i}/sub" for i in range(6)]
        rules = {f"d{i}/.gitignore": b"!other.local\n" for i in range(6)}
        rules.update({f"{path}/.gitignore": b"other.local\n" for path in directories})
    else:
        directories = ["d/sub/f/g/h"]
        parts = directories[0].split("/")
        rules = {"/".join((*parts[:depth], ".gitignore")): b"# fixture comment\n"
                 for depth in range(1, len(parts) + 1)}
        rules["d/.gitignore"] = b"other.local\n"
    _commit(repo, *(_owner_file(repo, f"{path}/anchor", b"tracked\n") for path in directories))
    for path, data in rules.items():
        _owner_file(repo, path, data)
    stash = _stash_work(repo)
    drafts = [_private(repo, f"{path}/draft.local") for path in directories]

    result = update_merge.restore_update_stash(stash)

    assert result.status == "restored", result
    assert all((repo / path).read_bytes() == data for path, data in rules.items())
    assert all(draft.read_bytes() == _PRIVATE for draft in drafts)


@pytest.mark.parametrize("parent_rule", [False, True], ids=["sparse-rule-only", "also-ignored-on-disk"])
def test_dirty_preview_wont_stage_bytes_hidden_only_by_a_sparse_rule(tmp_path, monkeypatch, parent_rule):
    root_rules = b"/d/draft.local\n" if parent_rule else b"# no rule for draft.local here\n"
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, root_rules)
    _commit(repo, _owner_file(repo, "d/.gitignore", b"/draft.local\n"),
            _owner_file(repo, "d/anchor", b"tracked directory\n"))
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _commit(repo, _owner_file(repo, "remote.txt", b"update\n"))
    _git(repo, "checkout", "-q", branch).check_returncode()
    _git(repo, "update-index", "--skip-worktree", "d/.gitignore").check_returncode()
    (repo / "d/.gitignore").unlink()
    draft = _private(repo, "d/draft.local")
    _owner_file(repo, "f.txt", b"ordinary work\n")
    before = _git_state(repo)
    blob = _git(repo, "hash-object", "--", "d/draft.local").stdout.strip()
    assert _git(repo, "cat-file", "-e", blob).returncode != 0

    plan = update_merge.plan_managed_update_merge(fetch=False)

    if parent_rule:
        assert plan["kind"] == "clean", plan
        assert _git(repo, "show", f"{plan['local_snapshot']}:f.txt").stdout == "ordinary work\n"
    else:
        assert plan["reason"] == "ignored_files_at_risk" and "d/draft.local" in plan["error"], plan
    assert _git(repo, "cat-file", "-e", blob).returncode != 0
    assert _git_state(repo) == before and draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize("keeps", [False, True], ids=["parent-drops-exclusion", "parent-comment-only"])
def test_assisted_index_checks_missing_sparse_rule_together_with_the_incoming_parent_rule(tmp_path, monkeypatch, keeps):
    parent_rule = b"/d/draft.local\n"
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch, parent_rule)
    name = _owner_file(repo, "d/.gitignore", b"/draft.local\n")
    _commit(repo, name, _owner_file(repo, "d/anchor", b"keep the directory\n"))
    _git(repo, "update-index", "--skip-worktree", name).check_returncode()
    (repo / name).unlink()
    draft = _private(repo, "d/draft.local")
    target = _target_commit(tmp_path, repo, ".gitignore", b"# incoming\n" + (parent_rule if keeps else b""))
    before = _git_state(repo)

    assert ignored_transition_refusal(target, local_dirty=False) == ""
    reason = ignored_transition_refusal(target, local_dirty=False, assisted=True)

    assert (not reason if keeps else "d/draft.local" in reason), reason
    assert _git_state(repo) == before and draft.read_bytes() == _PRIVATE


@pytest.mark.parametrize("keeps", [False, True], ids=["drops-pattern", "comment-only"])
@pytest.mark.skipif(sys.platform != "darwin", reason="Git's macOS index precomposition")
def test_transition_uses_git_index_spelling_of_live_configured_exclude(tmp_path, monkeypatch, keeps):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    physical = "Re\u0301gles.txt"
    index_name = unicodedata.normalize("NFC", physical)
    _git(repo, "config", "core.precomposeUnicode", "true").check_returncode()
    _git(repo, "config", "core.excludesFile", "./" + physical).check_returncode()
    _commit(repo, _owner_file(repo, physical, b"draft.local\n"))
    if index_name + "\0" not in _git(repo, "ls-files", "-z").stdout:
        pytest.skip("this Git does not precompose fixture paths")
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _owner_file(repo, physical, b"# change\n" + (b"draft.local\n" if keeps else b""))
    _git(repo, "commit", "-qam", "update exclusion").check_returncode()
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", branch).check_returncode()
    (repo / index_name).rename(repo / "temporary-spelling")
    (repo / "temporary-spelling").rename(repo / physical)
    assert physical in os.listdir(repo)
    draft = _private(repo, "draft.local")

    reason = ignored_transition_refusal(target, local_dirty=False)

    assert (not reason if keeps else "draft.local" in reason), reason
    assert draft.read_bytes() == _PRIVATE


def test_distinct_unicode_sibling_is_not_the_configured_exclude(tmp_path, monkeypatch):
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    physical = "Re\u0301gles.txt"
    sibling = unicodedata.normalize("NFC", physical)
    _commit(repo, _owner_file(repo, sibling, b"ordinary tracked bytes\n"))
    if (repo / physical).exists():
        pytest.skip("filesystem aliases the two Unicode spellings")
    _owner_file(repo, physical, b"draft.local\n" + physical.encode() + b"\n")
    _git(repo, "config", "core.excludesFile", "./" + physical).check_returncode()
    draft = _private(repo, "draft.local")
    target = _target_commit(tmp_path, repo, sibling, b"change the unrelated sibling\n")

    assert ignored_transition_refusal(target, local_dirty=False) == ""
    assert draft.read_bytes() == _PRIVATE


def _index_link(repo, path, text):
    oid = subprocess.run(["git", "-C", str(repo), "hash-object", "-w", "--stdin"],
                         input=text, capture_output=True, check=True).stdout.decode().strip()
    _git(repo, "update-index", "--add", "--cacheinfo", f"120000,{oid},{path}").check_returncode()


@pytest.mark.parametrize(("enabled", "link", "blocked"), [
    pytest.param(False, b"!private.log", True, id="literal-negation"),
    pytest.param(False, b"# an ordinary comment", False, id="literal-comment"),
    pytest.param(True, b"follow-me", False, id="native-link-ignored"),
])
def test_checkout_protects_drafts_using_actual_link_representation(tmp_path, monkeypatch, enabled, link, blocked):
    if enabled and os.name != "posix":
        pytest.skip("Windows native symlink privilege is not assumed")
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "config", "core.symlinks", str(enabled).lower()).check_returncode()
    _commit(repo, _owner_file(repo, "d/follow-me", b"!private.log\n"))
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _index_link(repo, "d/.gitignore", link)
    _git(repo, "commit", "-qm", "incoming Git mode 120000").check_returncode()
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", branch).check_returncode()
    draft = _private(repo, "d/private.log")

    reason = ignored_transition_refusal(target, local_dirty=False)

    assert ("d/private.log" in reason if blocked else not reason), reason
    _git(repo, "checkout", "-q", "remote-sim").check_returncode()
    rule = repo / "d/.gitignore"
    assert rule.is_symlink() if enabled else rule.read_bytes() == link
    assert _git(repo, "check-ignore", "-q", "d/private.log").returncode == int(blocked)
    assert draft.read_bytes() == _PRIVATE


def test_literal_attribute_blob_is_projected_when_symlinks_are_disabled(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "config", "core.symlinks", "false").check_returncode()
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _index_link(repo, "d/.gitattributes", b".gitignore ident\n")
    _commit(repo, _owner_file(repo, "d/.gitignore", b"# ordinary nested rule\n"))
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", branch).check_returncode()
    _private(repo, "d/private.log")

    reason = ignored_transition_refusal(target, local_dirty=False)

    assert "ident" in reason and "d/.gitignore" in reason, reason


def test_attribute_projection_keeps_the_real_ancestor_for_distinct_unicode_spellings(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"$Id$\n")
    upper, lower = "Ärea", "ärea"
    _commit(repo, _owner_file(repo, f"{upper}/anchor", b"tracked\n"))
    aliases = (repo / lower / "anchor").is_file()
    _git(repo, "checkout", "-qb", "remote-sim").check_returncode()
    _commit(repo, _owner_file(repo, f"{upper}/.gitattributes", b".gitignore ident\n"))
    target = _target_commit(tmp_path, repo, f"{lower}/.gitignore", b"$Id$\n")
    _git(repo, "checkout", "-q", branch).check_returncode()
    draft = _private(repo, f"{lower}/$Id$")

    reason = ignored_transition_refusal(target, local_dirty=False)

    assert ("ident" in reason and ".gitignore" in reason) if aliases else reason == "", reason
    assert draft.read_bytes() == _PRIVATE


def test_collision_queries_batch_literal_paths_without_rejecting_ordinary_stash(tmp_path, monkeypatch):
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    files = [_owner_file(repo, f"scope/file[{i:02d}]-ordinary.txt", b"old\n") for i in range(24)]
    _commit(repo, *files)
    for path in files:
        _owner_file(repo, path, b"local change\n")
    stash = _stash_work(repo)
    expected = {f":(literal){path}" for path in files}
    budget = argv_budget.argv_env_bytes([], host_git_env()) + argv_budget.DEFAULT_HEADROOM_BYTES + 900
    monkeypatch.setattr(argv_budget, "system_argv_limit_bytes", lambda: budget)
    run_git = git_ops._run_git_process_bounded
    batches = []

    def record(argv, **kwargs):
        if "--ignored" in argv and "--" in argv:
            batches.append(argv[argv.index("--") + 1:])
        return run_git(argv, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", record)

    assert ignored_transition_refusal(local_dirty=False, stash_sha=stash) == ""
    assert len(batches) > 1 and {path for batch in batches for path in batch} == expected


@pytest.mark.parametrize("has_ignored", [False, True], ids=["empty-inventory", "ignored-file"])
def test_unproved_root_rule_resolution_refuses_only_with_protected_inventory(tmp_path, monkeypatch, has_ignored):
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    if has_ignored:
        _private(repo, "draft.log")

    reason = ignored_transition_refusal(local_dirty=False, conflict_paths=(b"",))

    assert ("draft.log" in reason if has_ignored else not reason), reason
