"""A scratch worktree's registration ends with the lifecycle that made it (real Git).

The leak: ``git worktree add`` killed during checkout leaves a registration locked ``initializing``; the old gate then
deleted its temp folder without asking Git, and ``git worktree prune`` skips a locked entry for good. Release is by the
exact path, only after the writer's end is proven, and never through a repository-wide prune.
"""

from __future__ import annotations

import functools
import os
import pathlib
import shutil
import subprocess

import pytest

import ouroboros.preflight_runner as pr
from ouroboros.tools import shell_process
from ouroboros.worktree_removal import _repo_git, listed_worktree, remove_worktree_registration
from supervisor import git_ops, update_merge_plan
from tests._shared import retire_synthetic_retention
from tests.test_preflight_runner import _make_repo

posix_only = pytest.mark.skipif(os.name == "nt", reason="a shell smudge filter holds the checkout")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          capture_output=True, text=True, check=True).stdout.strip()


def registrations(repo) -> list[str]:
    common = pathlib.Path(git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")) / "worktrees"
    return sorted(entry.name for entry in common.iterdir()) if common.is_dir() else []


def neighbour(repo, tmp_path) -> pathlib.Path:
    """Another owner's registration whose folder is missing: ``git worktree prune`` would drop it."""
    other = tmp_path / "neighbour-tree"
    git(repo, "worktree", "add", "-q", "--detach", str(other), "HEAD")
    shutil.rmtree(other)
    return other


def hold_checkout(repo):
    """Every later checkout blocks inside ``worktree add``, while its ``initializing`` lock is on disk."""
    (repo / ".gitattributes").write_text("held.txt filter=held\n", encoding="utf-8")
    (repo / "held.txt").write_text("x\n", encoding="utf-8")
    git(repo, "add", ".gitattributes", "held.txt")
    git(repo, "commit", "-qm", "held")
    git(repo, "config", "filter.held.smudge", "sleep 60; cat")


@posix_only
def test_an_interrupted_add_releases_its_own_registration_once_its_tree_is_gone(tmp_path, monkeypatch):
    monkeypatch.setenv("LC_ALL", "de_DE.UTF-8")  # Git translates the lock reason where it has the catalogue
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    other = neighbour(repo, tmp_path)
    hold_checkout(repo)
    root = tmp_path / "scratch"
    root.mkdir()
    rc, error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=3)
    assert rc == 124 and error == "git worktree add exceeded 3s; termination requested" and unproven == "", (
        rc, error, unproven)
    common = repo / ".git" / "worktrees"
    assert (common / "repo" / "locked").read_text(encoding="utf-8").strip() == "initializing", "the leaking state"
    git(repo, "worktree", "prune")
    assert "repo" in registrations(repo), "prune never drops a locked entry"
    neighbour_again = neighbour(repo, tmp_path)  # the prune above took the first one: put one back
    pr._release_hermetic_tree(repo, root, root / "repo", True, unproven)
    assert not root.exists()
    assert registrations(repo) == [neighbour_again.name] and other.name == neighbour_again.name
    assert git(repo, "fsck", "--connectivity-only") == ""


@posix_only
def test_the_gate_leaves_no_registration_behind_a_timed_out_add(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    hold_checkout(repo)
    root = (tmp_path / "preflight-root").resolve()
    root.mkdir()
    monkeypatch.setattr(pr, "_open_preflight_root", lambda *_a, **_k: root)
    monkeypatch.setattr(pr, "_add_hermetic_worktree", functools.partial(pr._add_hermetic_worktree, timeout=3))
    verdict = pr.run_hermetic_pytest(repo)
    assert verdict and "could not create hermetic worktree" in verdict and "exceeded 3s" in verdict, verdict
    assert registrations(repo) == [] and not root.exists()


@posix_only
def test_an_add_whose_tree_is_not_proven_gone_keeps_folder_and_registration(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    hold_checkout(repo)
    real = shell_process.retire_tracked
    monkeypatch.setattr(shell_process, "retire_tracked", lambda proc, **kw: real(proc, **kw) and False)
    root = tmp_path / "scratch"
    root.mkdir()
    rc, _error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=3)
    assert rc == 124 and "not proven gone" in unproven
    pr._release_hermetic_tree(repo, root, root / "repo", True, unproven)
    assert root.is_dir() and registrations(repo) == ["repo"]
    # the unproof above is manufactured: the real reap ran
    assert retire_synthetic_retention(root, f"hermetic preflight: {unproven}")


def test_an_add_measured_gone_reports_no_uncertainty_and_still_releases(tmp_path):
    """The ordinary case keeps its contract: an add that exited by itself and whose whole tree ``retire_tracked``
    measured gone reports no uncertainty, so the release still disposes of its folder and its registration."""
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    root = tmp_path / "scratch"
    root.mkdir()
    rc, error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=30)
    assert rc == 0 and unproven == "", (rc, error, unproven)
    pr._release_hermetic_tree(repo, root, root / "repo", True, unproven)
    assert not root.exists() and registrations(repo) == []


def test_a_gate_whose_add_exited_without_a_proven_end_runs_no_pass_there(tmp_path, monkeypatch):
    """The measurement decides, never the returncode's sign: an add that exited by itself but whose whole tree is
    not proven gone starts no pass in that tree, and the release keeps its folder and its registration."""
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    real = shell_process.retire_tracked
    monkeypatch.setattr(shell_process, "retire_tracked", lambda proc, **kw: real(proc, **kw) and False)
    ran = []
    monkeypatch.setattr(pr, "_execute_pytest_pass", lambda *args, **kwargs: ran.append(args) or (0, "", ""))
    root = tmp_path / "preflight-root"
    root.mkdir()
    monkeypatch.setattr(pr, "_open_preflight_root", lambda *_a, **_k: root)
    verdict = pr.run_hermetic_pytest(repo)
    assert verdict and "could not create hermetic worktree" in verdict, verdict
    assert "not proven gone" in verdict, verdict
    assert verdict.splitlines()[1].startswith(f"RETAINED (not deleted): {root.resolve()}, with the git worktree "
                                              f"registration of {root.resolve() / 'repo'}"), verdict
    assert ran == [], ran
    assert root.is_dir() and registrations(repo) == ["repo"]
    # both the gate's own retention and the hermetic release name the same unconfirmed end
    assert retire_synthetic_retention(
        root, "git worktree add's process tree was not proven gone",
        "hermetic preflight: git worktree add's process tree was not proven gone")


def test_release_is_exact_and_keeps_every_deliberate_hold(tmp_path):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    other = neighbour(repo, tmp_path)
    mine = tmp_path / "mine"
    git(repo, "worktree", "add", "-q", "--detach", str(mine), "HEAD")
    git(repo, "worktree", "lock", "--reason", "operator hold", str(mine))
    assert "operator hold" in remove_worktree_registration(repo, mine) and mine.is_dir()
    git(repo, "worktree", "unlock", str(mine))
    git(repo, "worktree", "lock", "--reason", "initializing", str(mine))
    assert remove_worktree_registration(repo, mine)
    assert listed_worktree(repo, mine)[0] == "registered"
    assert remove_worktree_registration(repo, mine, override_initializing=True) == ""
    assert listed_worktree(repo, mine)[0] == "not listed" and not mine.exists()
    assert remove_worktree_registration(repo, mine) == "", "a path Git does not list costs nothing"
    assert registrations(repo) == [other.name], "the neighbour's missing-folder registration is untouched"


@pytest.mark.parametrize("alias", [False, pytest.param(True, marks=pytest.mark.skipif(
    os.name == "nt", reason="needs a directory symlink"))], ids=["canonical", "alias"])
def test_a_vanished_initializing_registration_is_still_released(tmp_path, alias):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    real = (tmp_path / "real").resolve()
    real.mkdir()
    scratch = real / "wt"
    git(repo, "worktree", "add", "-q", "--detach", str(scratch), "HEAD")
    git(repo, "worktree", "lock", "--reason", "initializing", str(scratch))
    shutil.rmtree(scratch)
    if alias:
        (tmp_path / "alias").symlink_to(real, target_is_directory=True)
        scratch = tmp_path / "alias" / "wt"
    other = neighbour(repo, tmp_path)
    assert listed_worktree(repo, scratch)[2] == "initializing"
    assert remove_worktree_registration(repo, scratch, override_initializing=True) == ""
    assert registrations(repo) == [other.name]


def test_stderr_cannot_authorize_overriding_a_user_lock(tmp_path):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    mine = tmp_path / "mine"
    git(repo, "worktree", "add", "-q", "--detach", str(mine), "HEAD")
    git(repo, "worktree", "lock", "--reason", "operator hold", str(mine))
    run = _repo_git(repo)

    def misleading(args, timeout):
        rc, out, err = run(args, timeout)
        return rc, out, "lock reason: initializing" if args[:2] == ["worktree", "remove"] else err

    assert remove_worktree_registration(repo, mine, git=misleading, override_initializing=True)
    assert mine.is_dir() and listed_worktree(repo, mine)[2] == "operator hold"


def test_a_tree_git_refuses_to_validate_stays_with_its_registration(tmp_path):
    """Killed before the ``.git`` pointer was written: Git will not remove it, so nothing is deleted."""
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    scratch = tmp_path / "wt"
    git(repo, "worktree", "add", "-q", "--detach", str(scratch), "HEAD")
    git(repo, "worktree", "lock", "--reason", "initializing", str(scratch))
    (scratch / ".git").unlink()
    assert remove_worktree_registration(repo, scratch, override_initializing=True)
    assert scratch.is_dir() and listed_worktree(repo, scratch)[2] == "initializing"


def test_a_registry_git_cannot_list_is_unknown_and_keeps_everything(tmp_path):
    assert listed_worktree(tmp_path, tmp_path / "x")[0] == "unknown"
    assert remove_worktree_registration(tmp_path, tmp_path / "x") == "Git could not list its worktrees"


def _rejecting_z(repo):
    """Run real Git except for the recorded old-Git option refusal; never consult plain porcelain."""
    run = _repo_git(repo)

    def wrapped(args, timeout):
        if "-z" in args:
            return 129, "", "error: unknown switch `z'\nusage: git worktree list [<options>]\n"
        assert args != ["worktree", "list", "--porcelain"]
        return run(args, timeout)

    return wrapped


@pytest.mark.parametrize("name", ["mine", pytest.param("mine\nsecond line", marks=pytest.mark.skipif(
    os.name == "nt", reason="newline in names requires POSIX"))])
def test_old_git_reads_the_exact_registration_and_lock_from_disk(tmp_path, name):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    mine = (tmp_path / name).resolve()
    git(repo, "worktree", "add", "-q", "--detach", str(mine), "HEAD")
    git(repo, "worktree", "lock", "--reason", "operator hold", str(mine))
    neighbour = tmp_path / "neighbour"
    git(repo, "worktree", "add", "-q", "--detach", str(neighbour), "HEAD")
    git(repo, "worktree", "lock", "--reason", "operator hold", str(neighbour))
    keep = (neighbour / "untracked"); keep.write_bytes(b"operator bytes\n")
    rejecting = _rejecting_z(neighbour)  # a linked cwd still resolves the original common registry
    state, path, lock = listed_worktree(neighbour, mine, git=rejecting)
    assert (state, path, lock) == ("registered", str(mine), "operator hold")
    assert remove_worktree_registration(neighbour, mine, git=rejecting, override_initializing=True) and mine.is_dir()
    git(repo, "worktree", "unlock", str(mine))
    git(repo, "worktree", "lock", "--reason", "initializing", str(mine))
    assert remove_worktree_registration(neighbour, mine, git=rejecting, override_initializing=True) == ""
    assert listed_worktree(neighbour, mine, git=rejecting)[0] == "not listed" and not mine.exists()
    assert listed_worktree(neighbour, neighbour, git=rejecting)[2] == "operator hold"
    assert keep.read_bytes() == b"operator bytes\n" and registrations(repo) == [neighbour.name]


def test_old_git_with_no_gitfile_in_a_present_folder_keeps_the_registration(tmp_path):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    mine = tmp_path / "mine"
    git(repo, "worktree", "add", "-q", "--detach", str(mine), "HEAD")
    git(repo, "worktree", "lock", "--reason", "initializing", str(mine))
    (mine / ".git").unlink()
    rejecting = _rejecting_z(repo)
    assert listed_worktree(repo, mine, git=rejecting) == ("unknown", "", "")
    assert remove_worktree_registration(repo, mine, git=rejecting, override_initializing=True)
    assert mine.is_dir() and registrations(repo) == [mine.name]


@pytest.mark.parametrize("answer", [(124, "", "timed out"), (128, "", "fatal: I/O error"),
                                    (129, "", "unrelated usage error"), (0, "worktree incomplete\0", "")])
def test_other_nul_listing_errors_do_not_start_a_second_read(tmp_path, answer):
    def failed(args, timeout):
        assert args == ["worktree", "list", "--porcelain", "-z"]
        return answer

    assert listed_worktree(tmp_path, tmp_path / "mine", git=failed) == ("unknown", "", "")


def _diverged(tmp_path, monkeypatch):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    # A managed checkout carries a repository-local identity (``git_ops._ensure_git_identity``); the planner's merge
    # needs one, and a CI host cannot auto-detect an e-mail address. This fixture's is fictional.
    git(repo, "config", "user.name", "Fixture Author")
    git(repo, "config", "user.email", "fixture@example.invalid")
    git(repo, "branch", "-M", "ouroboros")
    git(repo, "checkout", "-q", "-b", "official")
    (repo / "official.txt").write_text("o\n", encoding="utf-8")
    git(repo, "add", "official.txt")
    git(repo, "commit", "-qm", "official")
    target = git(repo, "rev-parse", "HEAD")
    git(repo, "checkout", "-q", "ouroboros")
    (repo / "local.txt").write_text("l\n", encoding="utf-8")
    git(repo, "add", "local.txt")
    git(repo, "commit", "-qm", "local")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "_managed_update_target", lambda *_a: ("managed", "ouroboros", "managed/ouroboros"))
    monkeypatch.setattr(git_ops, "_resolve_managed_update_target", lambda *_a: ("managed/ouroboros", target, ""))
    monkeypatch.setattr("supervisor.update_merge.managed_update_constitution_present", lambda _sha: True)
    return repo


def test_the_update_planner_disposes_of_its_own_scratch_without_pruning_the_repository(tmp_path, monkeypatch):
    repo = _diverged(tmp_path, monkeypatch)
    other = neighbour(repo, tmp_path)
    plan = update_merge_plan.plan_managed_update_merge(branch="ouroboros")
    assert plan["kind"] == "clean", plan
    assert registrations(repo) == [other.name]


@pytest.mark.parametrize("step", ["add", "merge", "write-tree"])
def test_a_zero_exit_without_tree_retirement_stops_the_plan(tmp_path, monkeypatch, step):
    import tempfile

    repo = _diverged(tmp_path, monkeypatch)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    retire = shell_process.retire_tracked
    seen = []

    def unconfirmed(proc, **kwargs):
        assert retire(proc, **kwargs)  # fixture Git has no surviving children
        if step in proc.args:
            seen.append(proc.returncode)
            return False  # only replace the already observed custody result
        return True

    monkeypatch.setattr(shell_process, "retire_tracked", unconfirmed)
    plan = update_merge_plan.plan_managed_update_merge(branch="ouroboros", build=True)
    assert seen == [0] and plan["kind"] == "unknown" and "tree exit not proven" in plan["error"], plan
    [scratch] = (tmp_path / "scratch").glob("ouro-update-wt-*/wt")
    assert scratch.is_dir() and listed_worktree(repo, scratch)[0] == "registered"


def test_a_refused_removal_keeps_the_planners_folder_and_registration(tmp_path, monkeypatch):
    repo = _diverged(tmp_path, monkeypatch)
    real, seen = git_ops.git_capture, []

    def refusing(cmd, **kwargs):
        if cmd[1:3] == ["worktree", "remove"]:
            seen.append(pathlib.Path(cmd[-1]))
            return 128, "", "fatal: refused"
        assert cmd[1:3] != ["worktree", "prune"], "the planner never prunes the repository"
        return real(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", refusing)
    assert update_merge_plan.plan_managed_update_merge(branch="ouroboros")["kind"] == "clean"
    assert len({os.path.realpath(path) for path in seen}) == 1, seen  # a macOS alias may add one retry, by Git's spelling
    scratch = seen[0]
    try:
        assert scratch.is_dir() and listed_worktree(repo, scratch)[0] == "registered"
    finally:
        git(repo, "worktree", "remove", "--force", str(scratch))
        shutil.rmtree(scratch.parent, ignore_errors=True)


def test_a_removal_that_did_not_end_by_itself_is_final_and_never_retried(tmp_path, monkeypatch):
    """A ``git worktree remove`` that ended by the wall-clock bound the removal itself asked for is not asked for
    again and is never read as success: the planner's folder and its registration stay."""
    import tempfile
    repo = _diverged(tmp_path, monkeypatch)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    real, seen = git_ops.git_capture, []

    def timed_out(cmd, **kwargs):
        if cmd[1:3] == ["worktree", "remove"]:
            seen.append((tuple(cmd[1:3]), kwargs.get("timeout")))
            assert kwargs.get("require_settled") is True
            raise subprocess.SubprocessError("git process timed out after 30s; no confirmed exit")
        assert cmd[1:3] != ["worktree", "prune"], "the planner never prunes the repository"
        return real(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", timed_out)
    assert update_merge_plan.plan_managed_update_merge(branch="ouroboros")["kind"] == "clean"
    assert seen == [(("worktree", "remove"), 30)], seen
    [scratch] = (tmp_path / "scratch").glob("ouro-update-wt-*/wt")
    try:
        assert scratch.is_dir() and listed_worktree(repo, scratch)[0] == "registered"
    finally:
        git(repo, "worktree", "remove", "--force", str(scratch))
        shutil.rmtree(scratch.parent, ignore_errors=True)


def test_a_planner_whose_add_did_not_end_by_itself_touches_nothing(tmp_path, monkeypatch):
    """A Git ended by a signal (or one that raised) may still have a writer: its folder and registration stay."""
    import tempfile
    repo = _diverged(tmp_path, monkeypatch)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    real, calls = git_ops.git_capture, []

    def cut_off(cmd, **kwargs):
        calls.append(cmd[1:3])
        out = real(cmd, **kwargs)
        if cmd[1:3] == ["worktree", "add"]:
            assert kwargs.get("require_settled") is True
            raise subprocess.SubprocessError("Git ended by signal")
        return out
    monkeypatch.setattr(git_ops, "git_capture", cut_off)
    plan = update_merge_plan.plan_managed_update_merge(branch="ouroboros")
    assert plan["kind"] == "unknown", plan
    assert ["worktree", "remove"] not in calls and ["worktree", "prune"] not in calls
    [scratch] = (tmp_path / "scratch").glob("ouro-update-wt-*/wt")
    assert len(registrations(repo)) == 1
    assert scratch.is_dir() and listed_worktree(repo, scratch)[0] == "registered"
    git(repo, "worktree", "remove", "--force", str(scratch))
    shutil.rmtree(scratch.parent, ignore_errors=True)


def test_a_later_writer_that_escapes_keeps_the_planners_scratch(tmp_path, monkeypatch):
    """``ended`` covers every region that writes into the planner's worktree, not only its first add and merge: a
    writer that escapes after the merge (here the clean-commit builder) may still have a child there."""
    import tempfile
    repo = _diverged(tmp_path, monkeypatch)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    real, calls = git_ops.git_capture, []

    def spy(cmd, **kwargs):
        calls.append(cmd[1:3])
        return real(cmd, **kwargs)

    def escaping(*_args, **_kwargs):
        raise RuntimeError("its end is not confirmed")
    monkeypatch.setattr(git_ops, "git_capture", spy)
    monkeypatch.setattr(update_merge_plan, "_build_clean_merge_commit", escaping)
    try:
        plan = update_merge_plan.plan_managed_update_merge(branch="ouroboros", build=True)
        assert plan["kind"] == "unknown", plan
        assert ["worktree", "remove"] not in calls, calls
        assert registrations(repo) == ["wt"], registrations(repo)
    finally:
        for scratch in (tmp_path / "scratch").glob("ouro-update-wt-*/wt"):
            git(repo, "worktree", "remove", "--force", str(scratch))
            shutil.rmtree(scratch.parent, ignore_errors=True)


def test_a_nested_builder_git_timeout_is_not_a_confirmed_end(tmp_path, monkeypatch):
    """The builder returns a typed failure after a nested Git hit the wall-clock bound; the planner must not treat
    that normal return as proof the writer ended, so the scratch worktree and registration stay."""
    import supervisor.update_candidate as uc
    import tempfile
    repo = _diverged(tmp_path, monkeypatch)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))
    real = uc._git_run

    def timed_out(cmd, **kwargs):
        if "write-tree" in cmd:
            assert kwargs.get("require_settled") is True
            raise subprocess.SubprocessError("git process timed out after 300s")
        return real(cmd, **kwargs)
    monkeypatch.setattr(uc, "_git_run", timed_out)
    try:
        plan = update_merge_plan.plan_managed_update_merge(branch="ouroboros", build=True)
        assert plan["kind"] == "unknown" and "timed out" in plan["error"], plan
        assert registrations(repo) == ["wt"], registrations(repo)
    finally:
        for scratch in (tmp_path / "scratch").glob("ouro-update-wt-*/wt"):
            git(repo, "worktree", "remove", "--force", str(scratch))
            shutil.rmtree(scratch.parent, ignore_errors=True)


def test_a_release_costs_one_git_call_and_never_reads_the_list(tmp_path):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    mine = tmp_path / "mine"
    git(repo, "worktree", "add", "-q", "--detach", str(mine), "HEAD")
    run, seen = _repo_git(repo), []

    def spy(args, timeout=30):
        seen.append(args[:2])
        return run(args, timeout)
    assert remove_worktree_registration(repo, mine, git=spy) == "" and not mine.exists()
    assert seen == [["worktree", "remove"]]


def test_an_unreasoned_lock_is_distinct_from_an_unlocked_worktree(tmp_path):
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    tree = tmp_path / "owned"
    git(repo, "worktree", "add", "--detach", str(tree), "HEAD")
    for adapter in (None, _rejecting_z(repo)):
        assert listed_worktree(repo, tree, git=adapter)[2] == ""
    git(repo, "worktree", "lock", str(tree))
    for adapter in (None, _rejecting_z(repo)):
        assert listed_worktree(repo, tree, git=adapter)[2] is None
        assert remove_worktree_registration(repo, tree, git=adapter, override_initializing=True)
    assert tree.is_dir() and registrations(repo) == [tree.name]


@pytest.mark.skipif(os.name == "nt", reason="a name with a newline or a trailing space needs POSIX")
def test_the_list_is_read_exactly_for_names_with_a_newline_a_trailing_space_or_non_ascii(tmp_path):
    """Registered ``wt\nx`` and ``wt `` must never stand for ``wt``; an alias of a non-ASCII name is still found."""
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    awkward = [tmp_path / "wt\nx", tmp_path / "wt ", tmp_path / "wт é"]
    for path in awkward:
        git(repo, "worktree", "add", "-q", "--detach", str(path), "HEAD")
    plain = tmp_path / "wt"
    assert listed_worktree(repo, plain)[0] == "not listed", "no registration is named wt"
    assert remove_worktree_registration(repo, plain) == "" and all(path.is_dir() for path in awkward)
    for path in awkward:
        assert listed_worktree(repo, path)[0] == "registered"
    (tmp_path / "real").mkdir()
    (tmp_path / "alias").symlink_to(tmp_path / "real")
    via_alias = tmp_path / "alias" / "wт é2"
    git(repo, "worktree", "add", "-q", "--detach", str(via_alias), "HEAD")
    git(repo, "worktree", "lock", "--reason", "initializing", str(via_alias))
    shutil.rmtree(tmp_path / "real" / "wт é2")
    assert listed_worktree(repo, via_alias)[0] == "registered"
    assert remove_worktree_registration(repo, via_alias, override_initializing=True) == ""
    for path in awkward:
        assert remove_worktree_registration(repo, path) == "" and not path.exists()
    assert registrations(repo) == []


@pytest.mark.parametrize("step", ["add", "merge"])
def test_a_writer_measured_gone_after_a_timeout_or_signal_fails_the_plan_and_releases_its_scratch(
        tmp_path, monkeypatch, step):
    """The plan fails (never ready), but a writer whose whole tree was measured gone leaves nothing to protect: the
    planner's exact registration and folder go, and the repository is never pruned."""
    import supervisor.update_candidate as uc
    import tempfile
    repo = _diverged(tmp_path, monkeypatch)
    other = neighbour(repo, tmp_path)
    (tmp_path / "scratch").mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path / "scratch"))

    def ended_by_signal(real):
        def run(cmd, **kwargs):
            out = real(cmd, **kwargs)  # the real writer ran and returned: nothing of it remains
            if step in cmd:
                assert kwargs.get("require_settled") is True
                exc = subprocess.SubprocessError("git: normal process tree exit not proven (rc -15)")
                exc.tree_ended = True
                raise exc
            return out
        return run
    monkeypatch.setattr(git_ops, "git_capture", ended_by_signal(git_ops.git_capture))
    monkeypatch.setattr(uc, "_git_run", ended_by_signal(uc._git_run))
    plan = update_merge_plan.plan_managed_update_merge(branch="ouroboros", build=True)
    assert plan["kind"] == "unknown" and not plan.get("merge_commit") and "rc -15" in plan["error"], plan
    assert registrations(repo) == [other.name] and not list((tmp_path / "scratch").glob("ouro-update-wt-*/wt"))


def test_require_settled_says_whether_the_tree_it_refuses_still_ended(tmp_path, monkeypatch):
    """A timeout's exit code is no normal exit, so the call still raises; ``tree_ended`` carries the measurement apart
    from it. Portable: the child exits with that code itself, nothing is killed."""
    import sys
    argv = [sys.executable, "-c", f"raise SystemExit({git_ops.FETCH_TIMEOUT_RC})"]
    with pytest.raises(subprocess.SubprocessError, match=f"rc {git_ops.FETCH_TIMEOUT_RC}") as measured:
        git_ops._run_git_process_bounded(argv, timeout=30, cwd=tmp_path, require_settled=True)
    assert measured.value.tree_ended is True and not str(measured.value).startswith("git ")
    real = shell_process.retire_tracked
    monkeypatch.setattr(shell_process, "retire_tracked", lambda proc, **kw: real(proc, **kw) and False)
    for argv in (argv, [sys.executable, "-c", "pass"]):
        with pytest.raises(subprocess.SubprocessError, match="not proven") as unmeasured:
            git_ops._run_git_process_bounded(argv, timeout=30, cwd=tmp_path, require_settled=True)
        assert unmeasured.value.tree_ended is False


@pytest.mark.parametrize("tree_ended", [False, True], ids=["root_only", "measured_tree"])
def test_require_settled_preserves_the_interruption_and_its_tree_measurement(tmp_path, monkeypatch, tree_ended):
    from contextlib import nullcontext

    from ouroboros import platform_layer

    interrupted = KeyboardInterrupt("author interrupted")

    class Child:
        returncode = stdin = stdout = stderr = None

        def communicate(self, **_kwargs):
            raise interrupted

        def wait(self, **_kwargs):
            self.returncode = 1  # only the root; its tree may still run

    child, killed = Child(), []
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(lambda _proc: None))
    monkeypatch.setattr(platform_layer, "kill_process_tree", killed.append)

    def retire(proc, *, deadline):
        assert proc is child and proc.returncode == 1 and deadline is not None
        return tree_ended

    monkeypatch.setattr(shell_process, "retire_tracked", retire)
    with pytest.raises(KeyboardInterrupt) as caught:
        git_ops._run_git_process_bounded(["fixture"], cwd=tmp_path, timeout=1, require_settled=True)
    assert caught.value is interrupted and caught.value.tree_ended is tree_ended and killed == [child]


@pytest.mark.parametrize("exit_kind, has_job, stop_code, expected", [
    ("natural", False, 77, 77),
    ("stop", True, 77, 77),
    ("request_only", True, 77, 1),
    ("stop", True, None, 1),
])
def test_only_opted_in_job_stop_uses_the_reserved_exit(tmp_path, monkeypatch, exit_kind, has_job, stop_code, expected):
    """Git's own exit 77 without a Job is ordinary, as are the legacy Job exit and the request-only termination's
    unchanged code. Only ordinary Stop of a Job with a reserved code reaches the measured abnormal-exit branch."""
    from contextlib import nullcontext

    from ouroboros import platform_layer

    class Child:
        pid = 2**31 - 2  # no process or native handle
        returncode = stdin = stdout = stderr = None

        def communicate(self, **_kwargs):
            if exit_kind == "stop":
                shell_process._end_tree(self)
            elif exit_kind == "request_only":
                assert platform_layer.request_process_tree_kill(self)["requested"] is True
            else:
                self.returncode = 77
            return "", ""

    child, job, ended = Child(), object(), []
    if has_job:
        child._ouroboros_job = job

    def terminate(handle, code):
        assert handle is job
        ended.append(code)
        child.returncode = code
        return ""

    def unexpected(*_args, **_kwargs):
        pytest.fail("this fake must never reach a process killer")

    monkeypatch.setattr(shell_process, "tracked_start", lambda: nullcontext(lambda _proc: None))
    monkeypatch.setattr(shell_process, "contained_popen", lambda *_a, **_kw: child)
    monkeypatch.setattr(shell_process, "retire_tracked",
                        lambda proc, *, deadline: proc is child and child.returncode is not None)
    monkeypatch.setattr(shell_process, "job_has_running_member", lambda _job: None)
    for module in (shell_process, platform_layer):
        monkeypatch.setattr(module, "IS_WINDOWS", has_job)
        monkeypatch.setattr(module, "kill_process_tree", unexpected)
    monkeypatch.setattr(platform_layer, "terminate_job", terminate)
    monkeypatch.setattr(platform_layer, "kill_pid_tree", unexpected)

    def run():
        return git_ops._run_git_process_bounded(["fixture"], timeout=30, cwd=tmp_path,
                                                require_settled=True, stop_code=stop_code)

    if exit_kind == "stop" and stop_code is not None:
        with pytest.raises(subprocess.SubprocessError, match=f"rc {expected}") as stopped:
            run()
        assert stopped.value.tree_ended is True and ended == [expected]
    else:
        assert run()[0] == expected and ended == ([1] if has_job else [])


@pytest.mark.parametrize("created", [False, True])
def test_update_git_capture_keeps_nonstart_distinct_from_an_unsettled_spawn(tmp_path, monkeypatch, created):
    def fail(*_args, **_kwargs):
        if not created:
            raise shell_process.CommandAdmissionClosed("Stop closed admission")
        error = OSError("Windows child created, then could not be resumed")
        error.process_not_started = False
        raise error

    monkeypatch.setattr(git_ops, "current_repo_dir", lambda: tmp_path)
    monkeypatch.setattr(shell_process, "contained_popen", fail)
    if created:
        with pytest.raises(subprocess.SubprocessError, match="Git launch end not proven") as unsettled:
            git_ops.git_capture(["git", "worktree", "add"], require_settled=True)
        assert not getattr(unsettled.value, "tree_ended", False)
    else:
        rc, _, error = git_ops.git_capture(["git", "worktree", "add"], require_settled=True)
        assert rc == 127 and error == "Stop closed admission"


def _top_level_root(tmp_path, monkeypatch, repo):
    from ouroboros import test_environment
    (tmp_path / "temp-parent").mkdir(exist_ok=True)
    monkeypatch.setattr(test_environment, "default_temp_parent", lambda: tmp_path / "temp-parent")
    monkeypatch.delenv("OUROBOROS_TEST_TEMP_ROOT", raising=False)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_KEEP", raising=False)
    root = pr._open_preflight_root(None, repo)
    assert root.parent.name.startswith("obs-preflight-")
    return root, root.parent / test_environment.PREFLIGHT_OWNER_MARKER


def _owner(owner_file):
    import json
    return json.loads(owner_file.read_text(encoding="utf-8"))


def test_a_top_level_gate_records_its_repository_and_its_add_for_a_later_sweep(tmp_path, monkeypatch):
    """The owner marker names the repository before any add, says ``materializing`` from before Git starts, and
    only the add's measured end clears it; unmeasured, it stays set (a sweep keeps the container)."""
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    root, owner_file = _top_level_root(tmp_path, monkeypatch, repo)
    assert _owner(owner_file)["repo"] == str(repo) and "materializing" not in _owner(owner_file)
    seen = []
    real_popen = shell_process.contained_popen
    monkeypatch.setattr(shell_process, "contained_popen", lambda *a, **k: seen.append(
        _owner(owner_file).get("materializing")) or real_popen(*a, **k))
    rc, error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=30)
    assert rc == 0 and unproven == "" and seen == [True], (rc, error, unproven, seen)
    owner = _owner(owner_file)
    assert owner["repo"] == str(repo) and owner["pid"] == os.getpid() and owner["materializing"] is False
    pr._release_hermetic_tree(repo, root, root / "repo", True, unproven)
    assert registrations(repo) == []
    shutil.rmtree(root.parent)

    root, owner_file = _top_level_root(tmp_path, monkeypatch, repo)
    real = shell_process.retire_tracked
    monkeypatch.setattr(shell_process, "retire_tracked", lambda proc, **kw: real(proc, **kw) and False)
    rc, error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=30)
    assert rc == 0 and unproven and _owner(owner_file)["materializing"] is True, (rc, error, unproven)
    assert remove_worktree_registration(repo, root / "repo") == ""  # the real reap ran: the unproof is manufactured
    shutil.rmtree(root.parent)


def test_a_top_level_add_whose_marker_cannot_be_written_starts_no_git(tmp_path, monkeypatch):
    """Without the ``materializing`` mark a sweep could take a container Git still writes in, so Git never starts;
    a root no top-level marker owns (a nested gate's) needs none and keeps its ordinary add."""
    from ouroboros import utils
    from ouroboros.test_evidence import stamp_preflight_owner
    repo = _make_repo(tmp_path, {"a.txt": "a\n"})
    root, owner_file = _top_level_root(tmp_path, monkeypatch, repo)
    started, real_write = [], utils.atomic_write_json
    monkeypatch.setattr(shell_process, "contained_popen", lambda *a, **k: started.append(a) or pytest.fail("ran"))

    def refuse(path, data, *a, **k):
        if "materializing" in data:
            raise OSError(28, "No space left on device")
        return real_write(path, data, *a, **k)
    monkeypatch.setattr(utils, "atomic_write_json", refuse)
    rc, error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=30)
    assert rc == 127 and "owner marker could not be written" in error and unproven == "", (rc, error, unproven)
    assert started == [] and registrations(repo) == [] and "materializing" not in _owner(owner_file)
    owner_file.unlink()
    rc, error, unproven = pr._add_hermetic_worktree(repo, root / "repo", timeout=30)
    assert rc == 127 and "owner marker could not be written" in error and not unproven
    assert not started and registrations(repo) == []
    shutil.rmtree(root.parent)

    nested = tmp_path / "outer-owned" / "w"
    nested.mkdir(parents=True)
    assert stamp_preflight_owner(nested.parent, materializing=True) is False
    monkeypatch.undo()
    rc, error, unproven = pr._add_hermetic_worktree(repo, nested / "repo", timeout=30)
    assert rc == 0 and unproven == "" and registrations(repo) == ["repo"], (rc, error, unproven)
    assert remove_worktree_registration(repo, nested / "repo") == ""
