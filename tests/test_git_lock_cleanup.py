"""The locks an ended Git command leaves behind (issue #5879).

The app ends a Git command (its time limit, Stop) by killing its whole process tree; Git's own
lock files (``objects/maintenance.lock``, a ref's ``<name>.lock``) then stay, and Git has no stale
check for them: the upkeep never runs again, and the ref can never be updated. Only the app knows
the command it ended is gone, so only the app takes those locks away — right after it ended the
command, and never one a live process holds. Real Git and real child processes throughout; the
hung children are this suite's own stand-ins that take the same lock files a real command takes
and then hang.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

import supervisor.git_ops as git_ops
from supervisor import git_lock_cleanup


def _git(repo, *args):
    proc = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"fixture git {args!r} failed: {proc.stderr}"
    return proc.stdout.strip()


@pytest.fixture
def repo(tmp_path):
    path = tmp_path / "repo"
    path.mkdir()
    _git(path, "init", "-q", "-b", "ouroboros")
    _git(path, "config", "user.name", "Fixture")
    _git(path, "config", "user.email", "fixture@example.invalid")
    (path / "seed.txt").write_text("seed\n", encoding="utf-8")
    _git(path, "add", "seed.txt")
    _git(path, "commit", "-qm", "seed")
    return path


# A child that takes the locks a real Git command takes mid-work — the upkeep's, a ref's, the
# index's — and then hangs, to be ended by its limit.
_HANGING_LOCK_TAKER = """
import pathlib, time
git = pathlib.Path.cwd() / ".git"
(git / "objects" / "maintenance.lock").write_text("upkeep's, interrupted\\n")
(git / "refs" / "heads" / "feature.lock").write_text("a ref mid-update\\n")
(git / "index.lock").write_text("the index mid-write\\n")
time.sleep(120)
"""


def test_an_ended_command_leaves_no_lock_behind_but_a_live_ones_stays(repo, monkeypatch):
    """The ended command's own locks go with it; one that stood before the command is not its to
    take (a live writer's finishes its own write), and an ``index.lock`` is not this sweep's kind."""
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    held = repo / ".git" / "refs" / "heads" / "main.lock"  # stood before the command: someone else's
    held.write_text("a live writer's\\n")
    maintenance = repo / ".git" / "objects" / "maintenance.lock"
    feature = repo / ".git" / "refs" / "heads" / "feature.lock"
    index = repo / ".git" / "index.lock"

    rc, _out, err = git_ops.git_capture([sys.executable, "-c", _HANGING_LOCK_TAKER], timeout=2.0)

    assert rc == git_ops.FETCH_TIMEOUT_RC and "timed out" in err
    assert not maintenance.exists() and not feature.exists()  # the ended command's own locks are gone
    assert index.exists()  # not this sweep's kind: an index.lock belongs to its holder, whatever ended
    assert held.exists()  # stood before the command: not the ended command's to take away


def test_a_command_that_ends_itself_keeps_what_it_left(repo, monkeypatch):
    """Only an ENDED command's locks are the app's to take: a command that finishes on its own has
    already removed its own locks, and the sweep does not run over its leftovers."""
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    script = "import pathlib; (pathlib.Path.cwd() / '.git' / 'objects' / 'maintenance.lock').write_text('left\\n')"

    rc, _out, _err = git_ops.git_capture([sys.executable, "-c", script], timeout=30)

    assert rc == 0
    assert (repo / ".git" / "objects" / "maintenance.lock").exists()


def test_only_an_endable_command_is_remembered(monkeypatch, tmp_path):
    """The store is remembered before a command the app can end (its limit, Stop); an unbounded
    one — nothing here ends it — is not, and keeps the unbounded wait's ordinary shape."""
    from ouroboros.tools import shell_process

    seen = []
    real = git_lock_cleanup.snapshot
    monkeypatch.setattr(git_lock_cleanup, "snapshot", lambda *a, **k: (seen.append(a[1]), real(*a, **k))[1])
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)

    git_ops.git_capture([sys.executable, "-c", "pass"])  # unbounded: no end of its own to sweep after
    git_ops.git_capture([sys.executable, "-c", "pass"], timeout=30)  # bounded: the app may end it

    assert seen == [tmp_path]
    assert shell_process._active_subprocesses == set() or all(
        handle.poll() is not None for handle in shell_process._active_subprocesses
    )


class _LiveSibling:  # a tracked Git handle that still runs: hashable, as the registry is a set
    def __init__(self, cwd: str) -> None:
        self._ouroboros_git_cwd = cwd

    def poll(self):
        return None


class _UntaggedHandle:  # a tracked child no Git path tagged: its argv is all the guard has to read
    def __init__(self, args) -> None:
        self.args = args

    def poll(self):
        return None


def test_a_live_sibling_in_the_same_store_keeps_the_locks(repo):
    """A lock the ended command ran past belongs to it only while no other Git command the app
    tracks runs in the same store: the app cannot say which locks are that one's, so none go."""
    from ouroboros.tools import shell_process

    sibling = _LiveSibling(str(repo))
    held = repo / ".git" / "refs" / "heads" / "feature.lock"  # the sibling's, taken while the ended command ran
    before = git_lock_cleanup.snapshot(["git", "fetch"], repo)
    assert held not in before
    held.write_text("the sibling's, mid-write\\n")

    shell_process._active_subprocesses.add(sibling)
    try:
        assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == []
        assert held.exists()
    finally:
        shell_process._active_subprocesses.discard(sibling)

    # The sibling is gone: the same lock is the ended command's to take away.
    assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == [held]
    assert not held.exists()


def test_a_named_store_is_the_one_swept(tmp_path):
    """A command names its own store — the probe's bare Git on the command line, or ``GIT_DIR``:
    the store it names is the one swept, never the folder it happens to run in."""
    bare = tmp_path / "probe.git"
    (bare / "objects").mkdir(parents=True)
    (bare / "refs" / "heads").mkdir(parents=True)
    lock = bare / "refs" / "heads" / "feed.lock"
    lock.write_text("a feed ref mid-update\\n")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    cmd = ["git", f"--git-dir={bare}", "fetch", "origin"]

    assert git_lock_cleanup.snapshot(cmd, elsewhere) == frozenset({lock})
    assert git_lock_cleanup.remove_ended(cmd, elsewhere, None, frozenset()) == [lock]
    assert not lock.exists()

    lock.write_text("again\\n")
    env = {"GIT_DIR": str(bare)}
    assert git_lock_cleanup.snapshot(cmd[1:], elsewhere, env) == frozenset({lock})
    assert git_lock_cleanup.remove_ended(cmd[1:], elsewhere, env, frozenset()) == [lock]
    assert not lock.exists()


def test_a_worktree_command_sweeps_shared_refs_and_its_own_head(repo, tmp_path):
    """A worktree's admin directory shares the refs with the store it names; the sweep covers both
    (the shared refs, and the admin directory's own HEAD lock)."""
    work = tmp_path / "work"
    _git(repo, "worktree", "add", "-q", "--detach", str(work))
    admin = repo / ".git" / "worktrees" / "work"
    shared = repo / ".git" / "refs" / "heads" / "shared.lock"
    own = admin / "HEAD.lock"

    before = git_lock_cleanup.snapshot(["git", "status"], work)
    assert (shared not in before) and (own not in before)  # neither stood before the command
    shared.write_text("a shared ref mid-update\\n")
    own.write_text("the worktree's HEAD mid-update\\n")

    removed = git_lock_cleanup.remove_ended(["git", "status"], work, None, before)

    assert {shared, own} <= set(removed)
    assert not shared.exists() and not own.exists()


def test_a_store_outside_any_repository_has_nothing_to_sweep(tmp_path):
    """A command that runs outside a store names none: no snapshot, nothing swept, no error."""
    plain = tmp_path / "plain"
    plain.mkdir()

    assert git_lock_cleanup.snapshot(["git", "status"], plain) is None
    assert git_lock_cleanup.remove_ended(["git", "status"], plain, None, frozenset()) == []


@pytest.mark.parametrize(
    "args",
    [
        ["git", "fetch", "origin"],  # the bare git on the PATH, as a tracked runner spawns it
        ["C:/Program Files/Git/cmd/git.exe", "status"],  # a full path to the Git executable
        "git status",  # a command started as one shell string
        ["bash", "-lc", "git pull --rebase"],  # a shell wrapper whose payload carries its own spacing
    ],
)
def test_an_untagged_live_git_sibling_keeps_the_locks(repo, args):
    """A tracked Git child no path tagged — a shell tool's git, an update smoke, a preflight
    worktree add: the guard reads its argv instead, and a command that could be Git blocks the
    sweep, because the store it runs in cannot be proven different from the ended command's."""
    from ouroboros.tools import shell_process

    held = repo / ".git" / "refs" / "heads" / "feature.lock"  # the sibling's, taken while the ended command ran
    before = git_lock_cleanup.snapshot(["git", "fetch"], repo)
    assert held not in before
    held.write_text("the sibling's, mid-write\n")

    sibling = _UntaggedHandle(args)
    shell_process._active_subprocesses.add(sibling)
    try:
        assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == []
        assert held.exists()
    finally:
        shell_process._active_subprocesses.discard(sibling)

    # The sibling is gone: the same lock is the ended command's to take away.
    assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == [held]
    assert not held.exists()


def test_a_live_non_git_command_does_not_block_the_sweep(repo):
    """The guard is Git-specific, not "any live child": an unrelated tracked command (a dev
    server, a smoke's python) must not keep the sweep from running in the common single-command
    case."""
    from ouroboros.tools import shell_process

    held = repo / ".git" / "refs" / "heads" / "feature.lock"
    before = git_lock_cleanup.snapshot(["git", "fetch"], repo)
    held.write_text("the ended command's, mid-write\n")

    sibling = _UntaggedHandle([sys.executable, "-m", "http.server"])
    shell_process._active_subprocesses.add(sibling)
    try:
        assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == [held]
    finally:
        shell_process._active_subprocesses.discard(sibling)


def test_a_pathspec_past_the_separator_names_no_store(repo, tmp_path):
    """``git status -- --git-dir=<elsewhere>``: past ``--`` every word is a pathspec — a literal
    ``--git-dir=...`` there is a file's name, not an option, and must not redirect the sweep to
    another store."""
    elsewhere = tmp_path / "elsewhere"
    (elsewhere / "refs" / "heads").mkdir(parents=True)
    stray = elsewhere / "refs" / "heads" / "stray.lock"
    stray.write_text("not this command's\n")
    standing = repo / ".git" / "refs" / "heads" / "standing.lock"
    standing.write_text("stood before the command\n")
    cmd = ["git", "status", "--", f"--git-dir={elsewhere}"]

    assert git_lock_cleanup._named_store(cmd, repo, None) is None  # the separator stops the scan
    assert git_lock_cleanup._named_store(["git", "--git-dir", str(elsewhere), "status"], repo, None) == elsewhere
    before = git_lock_cleanup.snapshot(cmd, repo)
    assert standing in before  # the repo's own store was resolved, not the pathspec's
    fresh = repo / ".git" / "refs" / "heads" / "fresh.lock"
    fresh.write_text("the ended command's\n")

    assert git_lock_cleanup.remove_ended(cmd, repo, None, before) == [fresh]
    assert stray.exists()


def test_a_linked_worktree_sibling_shares_the_store_and_blocks(repo, tmp_path):
    """A sibling running in another linked worktree: its folder differs from the ended command's,
    but the refs live in one store — the resolved store sets meet, and the sweep waits."""
    from ouroboros.tools import shell_process

    work = tmp_path / "work"
    _git(repo, "worktree", "add", "-q", "--detach", str(work))
    held = repo / ".git" / "refs" / "heads" / "shared.lock"
    before = git_lock_cleanup.snapshot(["git", "fetch"], repo)
    assert held not in before
    held.write_text("the worktree sibling's, mid-write\n")

    sibling = _LiveSibling(str(work))
    shell_process._active_subprocesses.add(sibling)
    try:
        assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == []
        assert held.exists()
    finally:
        shell_process._active_subprocesses.discard(sibling)

    assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == [held]


def test_a_sibling_in_another_repository_does_not_block_the_sweep(repo, tmp_path):
    """The store-set matching is precise, not "any sibling anywhere": a live Git command the app
    tracks in a different store leaves this ended command's sweep free to run."""
    from ouroboros.tools import shell_process

    other = tmp_path / "other"
    other.mkdir()
    _git(other, "init", "-q", "-b", "main")
    held = repo / ".git" / "refs" / "heads" / "feature.lock"
    before = git_lock_cleanup.snapshot(["git", "fetch"], repo)
    held.write_text("the ended command's, mid-write\n")

    sibling = _LiveSibling(str(other))
    shell_process._active_subprocesses.add(sibling)
    try:
        assert git_lock_cleanup.remove_ended(["git", "fetch"], repo, None, before) == [held]
    finally:
        shell_process._active_subprocesses.discard(sibling)
