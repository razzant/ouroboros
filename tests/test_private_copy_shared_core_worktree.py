"""A shared common ``core.worktree`` never pulls a private copy's write into another folder (#6808).

When the repository's common config names ``core.worktree`` and ``extensions.worktreeConfig`` is on without that key
moved to ``config.worktree``, every linked checkout obeys the common key: the ``reset --hard`` or ``read-tree --reset -u``
that fills a private copy writes into the folder named THERE. With an absolute ``core.worktree`` at the person's own
project folder, one helper copy overwrites uncommitted edits of tracked files there and the copy itself stays empty.
Each writer of a private copy therefore names the checkout's own folder as its work tree.
"""
from __future__ import annotations

import subprocess

from ouroboros import body_candidate, review_copy_write as copies
from ouroboros import subagent_worktrees as trees

_COMMITTED = b"committed bytes\n"
_EDITED = b"edited, never committed\n"  # the uncommitted edit of a tracked file a copy must never overwrite


def git(cwd, *args, check=True):
    return subprocess.run(["git", *args], cwd=str(cwd), check=check, capture_output=True)


def shared_core_worktree_repo(tmp_path):
    """The repository of the issue: one commit, one uncommitted edit of a tracked file, and a common
    ``core.worktree`` naming the project folder itself — absolute, with ``extensions.worktreeConfig`` on."""
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (("init", "-q"), ("config", "user.name", "Fixture"), ("config", "user.email", "f@example.invalid"),
                 ("config", "core.autocrlf", "false")):
        git(repo, *args)
    (repo / "a.txt").write_bytes(_COMMITTED)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "fixture")
    (repo / "a.txt").write_bytes(_EDITED)
    git(repo, "config", "extensions.worktreeConfig", "true")
    git(repo, "config", "core.worktree", str(repo.resolve()))
    return repo


def test_a_helper_copy_writes_its_own_folder_not_the_shared_worktree(tmp_path):
    repo = shared_core_worktree_repo(tmp_path)
    commit = git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    copy = tmp_path / "copies" / "dlg_copy"

    trees._check_out(repo, copy, commit)

    assert (copy / "a.txt").read_bytes() == _COMMITTED, "the copy comes out whole"
    assert (repo / "a.txt").read_bytes() == _EDITED, "the shared worktree's uncommitted edit survives"


def test_a_body_candidate_writes_its_own_folder_not_the_shared_worktree(tmp_path):
    repo = shared_core_worktree_repo(tmp_path)
    base = git(repo, "rev-parse", "HEAD").stdout.decode().strip()
    data = tmp_path / "data"
    copy = tmp_path / "copies" / "body_copy"
    branch = f"{body_candidate.BRANCH_PREFIX}author"
    git(repo, "worktree", "add", "--no-checkout", "-b", branch, str(copy), base)
    row = {"kind": body_candidate.KIND, "candidate_id": "body_author", "task_id": "author", "owners": ["author"],
           "path": str(copy), "branch": branch, "base_sha": base, "repo_dir": str(repo)}
    trees._put_record(row, data)

    body_candidate._populate(row, data)

    assert (copy / "a.txt").read_bytes() == _COMMITTED, "the copy comes out whole"
    assert (repo / "a.txt").read_bytes() == _EDITED, "the shared worktree's uncommitted edit survives"


def test_a_reviewer_copy_write_names_its_own_work_tree(tmp_path):
    repo = shared_core_worktree_repo(tmp_path)
    tree = git(repo, "rev-parse", "HEAD^{tree}").stdout.decode().strip()
    copy = tmp_path / "copies" / "review_copy"
    git(repo, "worktree", "add", "--detach", "--no-checkout", str(copy), "HEAD")

    def run_git(args, **_options):  # a caller's writer git: it works in the copy's folder
        return subprocess.run(["git", *args], cwd=str(copy), capture_output=True)

    ended = copies.write_files(run_git, tree, copies.CopyWatch(), env={}, checkout=copy)

    assert ended.returncode == 0
    assert (copy / "a.txt").read_bytes() == _COMMITTED, "the copy comes out whole"
    assert (repo / "a.txt").read_bytes() == _EDITED, "the shared worktree's uncommitted edit survives"