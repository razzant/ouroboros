"""Checkout and reset: what it is allowed to destroy, and when it must block instead.

Split verbatim out of ``tests/test_git_ops_recovery.py`` by theme. This module owns the
index lock it waits on but never removes, the fetch failure it survives, the rescue snapshot it will not
proceed without, the local head it preserves across a managed restart, the merge states and
unreadable reads it blocks on, and the explicit update intent it applies without ever
falling back to a branch tip.
"""

from __future__ import annotations

import os
import subprocess
import time

import pytest

import supervisor.git_ops as git_ops

from tests._git_ops_recovery_shared import _git
from tests._workspace_git import git_repository

_REAL_RUN = subprocess.run


def _git_only(fake):
    """``fake`` answers the git commands of this checkout; any other program runs for real.

    A git child the tracked runner started (``git_capture``) is released only once a process-table
    read proves its tree ended (``shell_process.retire_tracked``). That read is the host's own, never
    this test's git double: a double that answered it would keep the child named, or raise.
    """
    def run(cmd, *args, **kwargs):
        if list(cmd[:1]) != ["git"]:
            return _REAL_RUN(cmd, *args, **kwargs)
        return fake(cmd, *args, **kwargs)
    return run


# The one lookup of the commit a local-branch reset moves to: the ref `git checkout ouroboros` itself takes.
_BRANCH_LOOKUP = ["git", "rev-parse", "--verify", "--quiet", "refs/heads/ouroboros^{commit}"]


def test_checkout_and_reset_retries_an_old_index_lock_without_removing_it(monkeypatch, tmp_path):
    """The lock's age proves no owner gone: the retry waits for its holder (here, released
    after one refusal) and the file stays theirs (real holders: tests/test_git_lock_owners.py)."""
    tmp_path = git_repository(tmp_path / "repo")
    git_dir = tmp_path / ".git"
    lock_path = git_dir / "index.lock"
    lock_path.write_text("lock", encoding="utf-8")
    stale_ts = time.time() - 60
    os.utime(lock_path, (stale_ts, stale_ts))

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")  # the checkout's own data root (#4696)
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: False)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})

    saved_state = {}
    monkeypatch.setattr(git_ops, "save_state", lambda state: saved_state.update(state))
    monkeypatch.setattr(git_ops, "update_state", lambda mutator, **_kw: mutator(saved_state) or saved_state)

    calls = {"checkout": 0}
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd, **_kwargs: {
        ("git", "rev-parse", "HEAD"): (0, "abc123", ""),
        tuple(_BRANCH_LOOKUP): (0, "abc123", ""),
        ("git", "rev-parse", "--path-format=absolute", "--git-path", "index"): (0, str(git_dir / "index"), ""),
    }[tuple(cmd)])

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] == ["git", "checkout"]:
            calls["checkout"] += 1
            if calls["checkout"] == 1:
                return subprocess.CompletedProcess(
                    cmd,
                    128,
                    stdout="",
                    stderr=f"fatal: Unable to create '{git_dir / 'index.lock'}': File exists.\n",
                )
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "reset"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset("ouroboros", unsynced_policy="ignore")

    assert ok
    assert message == "ok"
    assert calls["checkout"] == 2
    assert lock_path.read_text(encoding="utf-8") == "lock"
    assert saved_state["current_branch"] == "ouroboros"
    assert saved_state["current_sha"] == "abc123"

@pytest.mark.parametrize("fetch_rc,fetch_error", [
    (1, "network down"),
    (git_ops.FETCH_TIMEOUT_RC, "git fetch origin exceeded 117s and was terminated"),
])
def test_checkout_and_reset_continues_when_fetch_fails(monkeypatch, tmp_path, fetch_rc, fetch_error):
    tmp_path = git_repository(tmp_path / "repo")
    _git(tmp_path, "branch", "ouroboros")  # the local branch the reset goes on to, at HEAD

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")  # the checkout's own data root (#4696)
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: name in (None, "origin"))
    monkeypatch.setattr(git_ops, "load_state", lambda: {})

    saved_state = {}
    monkeypatch.setattr(git_ops, "save_state", lambda state: saved_state.update(state))
    monkeypatch.setattr(git_ops, "update_state", lambda mutator, **_kw: mutator(saved_state) or saved_state)

    events = []
    monkeypatch.setattr(git_ops, "append_jsonl", lambda path, payload: events.append(payload))

    def fake_bounded(args):
        assert args == ["fetch", "origin"]
        return fetch_rc, "", fetch_error

    monkeypatch.setattr(git_ops, "_git_network_bounded", fake_bounded)

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] == ["git", "checkout"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "reset"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="def456\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset("ouroboros", reason="restart", unsynced_policy="ignore")

    assert ok
    assert message == "ok"
    assert saved_state["current_branch"] == "ouroboros"
    assert saved_state["current_sha"] == "def456"
    assert events
    assert events[0]["type"] == "reset_fetch_failed"
    assert events[0]["error"] == f"git fetch origin failed: {fetch_error}"
    assert events[0]["remote"] == "origin"
    assert events[0]["continuing_local_reset"] is True

def test_checkout_and_reset_blocks_when_rescue_snapshot_fails(monkeypatch, tmp_path):
    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: False)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(
        git_ops,
        "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros",
            "dirty_lines": [" M BIBLE.md"],
            "unpushed_lines": [],
            "warnings": [],
        },
    )
    monkeypatch.setattr(
        git_ops,
        "_create_rescue_snapshot",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("snapshot failed")),
    )
    events = []
    monkeypatch.setattr(git_ops, "append_jsonl", lambda path, payload: events.append(payload))

    reset_calls = []

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] == ["git", "reset"]:
            reset_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="restart",
        unsynced_policy="rescue_and_reset",
    )

    assert ok is False
    assert "rescue snapshot failed" in message
    assert reset_calls == []
    assert events and events[-1]["type"] == "reset_blocked_rescue_failed"
    assert events[-1]["incomplete_reason"] == "snapshot_error"

def test_checkout_and_reset_blocks_when_untracked_rescue_is_truncated(monkeypatch, tmp_path):
    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: False)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(
        git_ops,
        "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros",
            "dirty_lines": ["?? large.bin"],
            "unpushed_lines": [],
            "warnings": [],
        },
    )
    monkeypatch.setattr(
        git_ops,
        "_create_rescue_snapshot",
        lambda **_kwargs: {
            "path": str(tmp_path / "data" / "archive" / "rescue" / "x"),
            "untracked": {"copied_files": 0, "skipped_files": 0, "truncated": True},
        },
    )
    events = []
    monkeypatch.setattr(git_ops, "append_jsonl", lambda path, payload: events.append(payload))
    reset_calls = []

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] == ["git", "reset"]:
            reset_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="restart",
        unsynced_policy="rescue_and_reset",
    )

    assert ok is False
    assert "untracked-file rescue was incomplete" in message
    assert reset_calls == []
    assert events and events[-1]["type"] == "reset_blocked_rescue_incomplete"
    assert events[-1]["incomplete_reason"] == "untracked_rescue"
    detail = events[-1]["incomplete_detail"]
    assert detail.startswith("untracked rescue copy was truncated") and detail in message
    assert all(term in detail for term in ("200 untracked files", "12 MB", "outside the checkout"))

def test_checkout_and_reset_preserves_local_head_on_managed_restart(monkeypatch, tmp_path):
    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")  # the checkout's own data root (#4696)
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: name in (None, "managed"))
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {
            "managed_remote_name": "managed",
            "managed_remote_branch": "ouroboros",
            "managed_remote_stable_branch": "ouroboros-stable",
        },
    )
    monkeypatch.setattr(git_ops, "load_state", lambda: {})

    saved_state = {}
    monkeypatch.setattr(git_ops, "save_state", lambda state: saved_state.update(state))
    monkeypatch.setattr(git_ops, "update_state", lambda mutator, **_kw: mutator(saved_state) or saved_state)

    def fake_git_capture(cmd, **_kwargs):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, "before-head", ""
        if cmd == _BRANCH_LOOKUP:  # the local branch, never managed/ouroboros
            return 0, "local-sha", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)

    calls = []

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        calls.append(cmd)
        if cmd == ["git", "checkout", "ouroboros"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd == ["git", "reset", "--hard", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="local-sha\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset("ouroboros", reason="restart", unsynced_policy="ignore")

    assert ok
    assert message == "ok"
    assert ["git", "fetch", "managed"] not in calls
    assert ["git", "checkout", "-B", "ouroboros", "managed/ouroboros"] not in calls
    assert ["git", "checkout", "ouroboros"] in calls
    assert saved_state["current_branch"] == "ouroboros"
    assert saved_state["current_sha"] == "local-sha"

def test_checkout_and_reset_cleans_untracked_after_managed_restart_rescue(monkeypatch, tmp_path):
    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {
            "managed_remote_name": "managed",
            "managed_remote_branch": "ouroboros",
        },
    )
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(git_ops, "save_state", lambda _state: None)
    monkeypatch.setattr(
        git_ops,
        "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros",
            "dirty_lines": ["?? scratch.py"],
            "unpushed_lines": [],
            "warnings": [],
        },
    )
    monkeypatch.setattr(
        git_ops,
        "_create_rescue_snapshot",
        lambda **_kwargs: {
            "path": str(tmp_path / "data" / "archive" / "rescue" / "x"),
            "untracked": {"copied_files": 1, "skipped_files": 0, "truncated": False},
        },
    )
    monkeypatch.setattr(git_ops, "append_jsonl", lambda _path, _payload: None)
    # HEAD is already on the branch, as a managed restart finds it: the tree stays at HEAD.
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd, **_kwargs: (0, "local-sha", "")
                        if cmd in (["git", "rev-parse", "HEAD"], _BRANCH_LOOKUP)
                        else (_ for _ in ()).throw(AssertionError(cmd)))

    calls = []

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        calls.append(cmd)
        if cmd == ["git", "checkout", "ouroboros"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd == ["git", "reset", "--hard", "HEAD"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd == ["git", "clean", "-fd"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="local-sha\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="restart",
        unsynced_policy="rescue_and_reset",
    )

    assert ok
    assert message == "ok"
    assert ["git", "clean", "-fd"] in calls
    assert calls.index(["git", "clean", "-fd"]) < calls.index(["git", "checkout", "ouroboros"])

def test_checkout_and_reset_does_not_rescue_for_only_managed_ahead_commits(monkeypatch, tmp_path):
    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {"managed_remote_name": "managed", "managed_remote_branch": "ouroboros"},
    )
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(git_ops, "save_state", lambda _state: None)
    monkeypatch.setattr(
        git_ops,
        "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros",
            "dirty_lines": [],
            "unpushed_lines": ["abc123 local self-modification"],
            "warnings": [],
        },
    )
    monkeypatch.setattr(
        git_ops,
        "_create_rescue_snapshot",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("ahead-only restart should not rescue")),
    )
    # HEAD is already on the branch, as a managed restart finds it: the tree stays at HEAD.
    monkeypatch.setattr(git_ops, "git_capture", lambda cmd, **_kwargs: (0, "local-sha", "")
                        if cmd in (["git", "rev-parse", "HEAD"], _BRANCH_LOOKUP)
                        else (_ for _ in ()).throw(AssertionError(cmd)))

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] in (["git", "reset"], ["git", "clean"], ["git", "checkout"]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="local-sha\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="restart",
        unsynced_policy="rescue_and_reset",
    )

    assert ok
    assert message == "ok"

def test_checkout_and_reset_blocks_when_status_read_is_unreadable(monkeypatch, tmp_path):
    """A `git status` failure must not read as a clean tree: the admission gate treats
    it the same as a genuinely dirty tree, even though dirty_lines itself is empty."""
    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: False)
    events = []
    monkeypatch.setattr(git_ops, "append_jsonl", lambda path, payload: events.append(payload))

    def fake_capture(cmd, *, timeout=None):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, "before-head", ""
        if cmd == _BRANCH_LOOKUP:  # the branch is at HEAD: the tree stays where it is
            return 0, "before-head", ""
        if cmd == ["git", "rev-parse", "--abbrev-ref", "HEAD"]:
            return 0, "ouroboros", ""
        if cmd == ["git", "status", "--porcelain"]:
            return -9, "", ""
        if cmd == ["git", "remote"]:
            return 0, "", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_capture)
    monkeypatch.setattr(
        git_ops,
        "_run_git_resilient",
        lambda *args, **kwargs: (_ for _ in ()).throw(AssertionError((args, kwargs))),
    )

    ok, message = git_ops.checkout_and_reset(
        "ouroboros", reason="restart", unsynced_policy="block",
    )

    assert ok is False
    assert "status_unreadable" in message
    assert events and events[-1]["type"] == "reset_blocked_unsynced_state"
    assert events[-1]["dirty_count"] == 0
    assert events[-1]["warnings"] == ["status_error:git status exited -9 without stderr"]

def test_checkout_and_reset_blocks_clean_merge_in_linked_worktree(monkeypatch, tmp_path):
    """A linked worktree stores MERGE_HEAD outside its .git pointer file."""
    repo = tmp_path / "repo"
    linked = tmp_path / "linked"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "test@ouroboros")
    _git(repo, "commit", "--allow-empty", "-qm", "base")
    _git(repo, "branch", "-M", "main")
    _git(repo, "branch", "side")
    _git(repo, "commit", "--allow-empty", "-qm", "main")
    _git(repo, "worktree", "add", "-q", str(linked), "side")
    _git(linked, "commit", "--allow-empty", "-qm", "side")
    _git(linked, "merge", "--no-commit", "--no-ff", "main")

    assert _git(linked, "status", "--porcelain") == ""
    merge_head = linked / _git(linked, "rev-parse", "--git-path", "MERGE_HEAD")
    assert merge_head.is_file()

    monkeypatch.setattr(git_ops, "REPO_DIR", linked)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")

    ok, message = git_ops.checkout_and_reset(
        "side", reason="restart", unsynced_policy="block",
    )

    assert ok is False
    assert "merge_in_progress" in message
    assert merge_head.is_file()

def test_checkout_and_reset_blocks_on_unreadable_merge_head(monkeypatch, tmp_path):
    """MERGE_HEAD present but not a resolvable SHA must force the block branch too,
    not just a clean git-status read."""
    tmp_path = git_repository(tmp_path / "repo")
    git_dir = tmp_path / ".git"
    (git_dir / "MERGE_HEAD").write_text("not-a-sha\n", encoding="utf-8")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: False)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(
        git_ops,
        "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros",
            "dirty_lines": [],
            "unpushed_lines": [],
            "warnings": [],
        },
    )
    events = []
    monkeypatch.setattr(git_ops, "append_jsonl", lambda path, payload: events.append(payload))

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros", reason="restart", unsynced_policy="block",
    )

    assert ok is False
    assert "merge_head_unreadable" in message
    assert events and events[-1]["type"] == "reset_blocked_unsynced_state"
    assert events[-1]["dirty_count"] == 0

def test_checkout_and_reset_blocks_on_merge_in_progress(monkeypatch, tmp_path):
    """A resolvable MERGE_HEAD (an actual in-progress merge) was never consulted by
    this admission gate before; it must now force the block branch."""
    tmp_path = git_repository(tmp_path / "repo")
    git_dir = tmp_path / ".git"
    (git_dir / "MERGE_HEAD").write_text("a" * 40 + "\n", encoding="utf-8")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_has_remote", lambda name=None: False)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(
        git_ops,
        "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros",
            "dirty_lines": [],
            "unpushed_lines": [],
            "warnings": [],
        },
    )
    events = []
    monkeypatch.setattr(git_ops, "append_jsonl", lambda path, payload: events.append(payload))

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="abc123\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros", reason="restart", unsynced_policy="block",
    )

    assert ok is False
    assert "merge_in_progress" in message
    assert events and events[-1]["type"] == "reset_blocked_unsynced_state"
    assert events[-1]["dirty_count"] == 0

def test_checkout_and_reset_applies_explicit_update_intent(monkeypatch, tmp_path):
    import supervisor.update_merge as update_merge

    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")  # the checkout's own data root (#4696)
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {
            "managed_remote_name": "managed",
            "managed_remote_branch": "ouroboros",
            "managed_remote_stable_branch": "ouroboros-stable",
        },
    )
    monkeypatch.setattr(
        git_ops,
        "_read_update_intent",
        lambda: {"branch": "ouroboros", "target_sha": "remote-sha"},
    )
    monkeypatch.setattr(
        update_merge,
        "read_update_tx_strict",
        lambda: ("valid", {"phase": "applying_replace", "target_sha": "remote-sha"}),
    )
    monkeypatch.setattr(git_ops._update_source, "official_ref_has_constitution", lambda *_a, **_k: True)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})

    saved_state = {}
    monkeypatch.setattr(git_ops, "save_state", lambda state: saved_state.update(state))
    monkeypatch.setattr(git_ops, "update_state", lambda mutator, **_kw: mutator(saved_state) or saved_state)

    def fake_git_capture(cmd, **_kwargs):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, "before-head", ""
        if cmd == ["git", "rev-parse", "--verify", "remote-sha^{commit}"]:  # the checkout's source, verified once
            return 0, "remote-sha", ""
        if cmd == ["git", "rev-list", "--left-right", "--count", "ouroboros...remote-sha"]:
            return 0, "0 1", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)

    calls = []

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        calls.append(cmd)
        if cmd[:4] == ["git", "checkout", "-B", "ouroboros"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "reset"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "clean"]:
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="remote-sha\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="ui_update_apply",
        unsynced_policy="ignore",
    )

    assert ok
    assert message == "ok"
    assert ["git", "checkout", "-B", "ouroboros", "remote-sha"] in calls
    assert saved_state["current_branch"] == "ouroboros"
    assert saved_state["current_sha"] == "remote-sha"

def test_checkout_and_reset_preserves_ahead_head_before_update_intent(monkeypatch, tmp_path):
    import supervisor.update_merge as update_merge

    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {
            "managed_remote_name": "managed",
            "managed_remote_branch": "ouroboros",
        },
    )
    monkeypatch.setattr(
        git_ops,
        "_read_update_intent",
        lambda: {"branch": "ouroboros", "target_sha": "remote-sha"},
    )
    monkeypatch.setattr(
        update_merge,
        "read_update_tx_strict",
        lambda: ("valid", {"phase": "applying_replace", "target_sha": "remote-sha"}),
    )
    monkeypatch.setattr(git_ops._update_source, "official_ref_has_constitution", lambda *_a, **_k: True)
    monkeypatch.setattr(git_ops, "load_state", lambda: {})
    monkeypatch.setattr(git_ops, "save_state", lambda _state: None)
    monkeypatch.setattr(git_ops, "append_jsonl", lambda _path, _payload: None)

    capture_calls = []

    def fake_git_capture(cmd, **_kwargs):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, "before-head", ""
        capture_calls.append(cmd)
        if cmd == ["git", "rev-parse", "--verify", "remote-sha^{commit}"]:
            return 0, "remote-sha", ""
        if cmd == ["git", "rev-list", "--left-right", "--count", "ouroboros...remote-sha"]:
            return 0, "2 1", ""
        if cmd[:2] == ["git", "branch"] and cmd[-1] == "ouroboros":
            return 0, "", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        if cmd[:2] in (["git", "reset"], ["git", "clean"], ["git", "checkout"]):
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")
        if cmd[:2] == ["git", "rev-parse"] and cmd[-1] == "HEAD":
            return subprocess.CompletedProcess(cmd, 0, stdout="remote-sha\n", stderr="")
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="ui_update_apply",
        unsynced_policy="ignore",
    )

    assert ok
    assert message == "ok"
    assert any(cmd[:2] == ["git", "branch"] and cmd[-1] == "ouroboros" for cmd in capture_calls)

def test_checkout_and_reset_blocks_when_update_ahead_check_fails(monkeypatch, tmp_path):
    import supervisor.update_merge as update_merge

    tmp_path = git_repository(tmp_path / "repo")

    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {"managed_remote_name": "managed", "managed_remote_branch": "ouroboros"},
    )
    monkeypatch.setattr(
        git_ops,
        "_read_update_intent",
        lambda: {"branch": "ouroboros", "target_sha": "remote-sha"},
    )
    monkeypatch.setattr(
        update_merge,
        "read_update_tx_strict",
        lambda: ("valid", {"phase": "applying_replace", "target_sha": "remote-sha"}),
    )
    monkeypatch.setattr(git_ops._update_source, "official_ref_has_constitution", lambda *_a, **_k: True)

    def fake_git_capture(cmd, **_kwargs):
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, "before-head", ""
        if cmd == ["git", "rev-parse", "--verify", "remote-sha^{commit}"]:
            return 0, "remote-sha", ""
        if cmd == ["git", "rev-list", "--left-right", "--count", "ouroboros...remote-sha"]:
            return 128, "", "bad revision"
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)

    checkout_calls = []

    def fake_run(cmd, cwd=None, capture_output=False, text=False, check=False, env=None, errors=None):
        checkout_calls.append(cmd)  # every tree step would run here: the refusal precedes them all
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops.subprocess, "run", _git_only(fake_run))

    outcome = git_ops.checkout_and_reset(
        "ouroboros",
        reason="ui_update_apply",
        unsynced_policy="ignore",
    )
    ok, message = outcome

    assert ok is False
    assert "Could not preserve local branch before official update" in message
    assert ["git", "checkout", "-B", "ouroboros", "remote-sha"] not in checkout_calls
    # A refusal that proves no tree step ran: no rollback may then restore over the local work.
    assert getattr(outcome, "before_tree_effects", False) is True

def test_checkout_and_reset_invalid_update_intent_never_falls_back_to_branch_tip(
    monkeypatch, tmp_path
):
    import supervisor.update_merge as update_merge

    tmp_path = git_repository(tmp_path / "repo")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {"managed_remote_name": "managed", "managed_remote_branch": "ouroboros"},
    )
    monkeypatch.setattr(
        git_ops,
        "_read_update_intent",
        lambda: {"branch": "ouroboros", "target_sha": "missing-sha"},
    )
    monkeypatch.setattr(
        update_merge,
        "read_update_tx_strict",
        lambda: ("valid", {"phase": "applying_replace", "target_sha": "missing-sha"}),
    )
    cleared = []
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: cleared.append(True) or True)
    monkeypatch.setattr(git_ops, "append_jsonl", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        git_ops,
        "git_capture",
        lambda cmd: (1, "", "unknown revision")
        if cmd == ["git", "rev-parse", "--verify", "missing-sha^{commit}"]
        else (0, "before-head", "") if cmd == ["git", "rev-parse", "HEAD"]
        else (_ for _ in ()).throw(AssertionError(cmd)),
    )
    monkeypatch.setattr(
        git_ops.subprocess,
        "run",
        _git_only(lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("invalid intent must not touch the checkout")
        )),
    )

    ok, message = git_ops.checkout_and_reset(
        "ouroboros",
        reason="ui_update_apply",
        unsynced_policy="ignore",
    )

    assert ok is False
    assert "checkout was left unchanged" in message
    assert cleared == [True]

def test_checkout_and_reset_rejects_orphan_or_mismatched_update_intent(
    monkeypatch, tmp_path
):
    import supervisor.update_merge as update_merge

    tmp_path = git_repository(tmp_path / "repo")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops,
        "_read_managed_repo_meta",
        lambda: {"managed_remote_name": "managed"},
    )
    monkeypatch.setattr(
        git_ops,
        "_read_update_intent",
        lambda: {"branch": "ouroboros", "target_sha": "intent-sha"},
    )
    monkeypatch.setattr(
        git_ops,
        "git_capture",
        lambda cmd: (0, "intent-sha", "")
        if cmd == ["git", "rev-parse", "--verify", "intent-sha^{commit}"]
        else (0, "before-head", "") if cmd == ["git", "rev-parse", "HEAD"]
        else (_ for _ in ()).throw(AssertionError(cmd)),
    )
    monkeypatch.setattr(
        git_ops._update_source,
        "official_ref_has_constitution",
        lambda *_a, **_k: True,
    )
    monkeypatch.setattr(git_ops, "append_jsonl", lambda *_a, **_k: None)
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: True)
    monkeypatch.setattr(
        git_ops.subprocess,
        "run",
        _git_only(lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("orphan intent must not touch the checkout")
        )),
    )

    for tx in (
        ("absent", {}),
        ("valid", {"phase": "applying_replace", "target_sha": "other-sha"}),
    ):
        monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda tx=tx: tx)
        ok, message = git_ops.checkout_and_reset(
            "ouroboros", reason="ui_update_apply", unsynced_policy="ignore"
        )
        assert ok is False
        assert "checkout was left unchanged" in message

def test_checkout_and_reset_rejects_target_without_constitution(monkeypatch, tmp_path):
    import supervisor.update_merge as update_merge

    tmp_path = git_repository(tmp_path / "repo")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {"managed": True})
    monkeypatch.setattr(
        git_ops,
        "_read_update_intent",
        lambda: {"branch": "ouroboros", "target_sha": "target-sha"},
    )
    monkeypatch.setattr(
        update_merge,
        "read_update_tx_strict",
        lambda: ("valid", {"phase": "applying_replace", "target_sha": "target-sha"}),
    )
    monkeypatch.setattr(
        git_ops,
        "git_capture",
        lambda cmd: (0, "target-sha", "")
        if cmd == ["git", "rev-parse", "--verify", "target-sha^{commit}"]
        else (0, "before-head", "") if cmd == ["git", "rev-parse", "HEAD"]
        else (_ for _ in ()).throw(AssertionError(cmd)),
    )
    monkeypatch.setattr(
        git_ops._update_source,
        "official_ref_has_constitution",
        lambda *_a, **_k: False,
    )
    monkeypatch.setattr(git_ops, "append_jsonl", lambda *_a, **_k: None)
    monkeypatch.setattr(git_ops, "_clear_update_intent", lambda: True)

    ok, message = git_ops.checkout_and_reset(
        "ouroboros", reason="ui_update_apply", unsynced_policy="ignore"
    )

    assert ok is False
    assert "checkout was left unchanged" in message


# --- #5610: the commit examined is the one Git checks out, found once -------------------------

_PRIVATE_PATH = "личное/черновик.txt"
_PRIVATE_BYTES = b"owner's private\x00\xff\r\n"


def _branch_tracking_the_private_file(tmp_path, monkeypatch):
    """HEAD ignores the owner's draft; the real branch `official` replaces it with different bytes."""
    from tests._workspace_git import git
    from tests.test_git_ops_rescue_snapshot import _ignored_rules_repo, _owner_file, _target_commit
    from tests.test_update_dirty_stash import _git as git_result

    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, "личное/\n".encode())
    official_bytes = b"official\x00content\n"
    official = _target_commit(tmp_path, repo, _PRIVATE_PATH, official_bytes)
    _git(repo, "branch", "official", official)
    _owner_file(repo, _PRIVATE_PATH, _PRIVATE_BYTES)
    assert _git(repo, "rev-parse", "HEAD") != official
    assert git(repo, "show", f"refs/heads/official:{_PRIVATE_PATH}") == official_bytes
    assert git_result(repo, "check-ignore", "-q", "--", _PRIVATE_PATH).returncode == 0
    assert not _git(repo, "status", "--porcelain", "--untracked-files=all")
    return repo, official


@pytest.mark.parametrize("policy", ["ignore", "rescue_and_reset"])
@pytest.mark.parametrize("answer", [
    pytest.param((git_ops.FETCH_TIMEOUT_RC, "", "git rev-parse exceeded 30s and was terminated"), id="timeout"),
    pytest.param((128, "", "fatal: bad object refs/heads/official"), id="failure"),
    pytest.param((1, "", "error: unexpected"), id="exit-1-with-a-message"),
    pytest.param((0, "", ""), id="success-without-a-commit"),
])
def test_an_unproven_branch_lookup_stops_before_the_tree(monkeypatch, tmp_path, policy, answer):
    """Only Git's silent "no such ref" lets the branch be created at HEAD. In the reproducer the first lookup timed
    out, a second one found the existing branch, and its checkout overwrote the owner's ignored draft."""
    from tests.test_git_ops_rescue_snapshot import _fail_first_tree_command, _git_state, _regular_files_under

    repo, official = _branch_tracking_the_private_file(tmp_path, monkeypatch)
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    from ouroboros.update_channels import get_rescue_git_timeout_sec

    real_runner, lookups = git_ops._run_git_process_bounded, []
    lookup = ["git", "rev-parse", "--verify", "--quiet", "refs/heads/official^{commit}"]

    def run(cmd, **kwargs):
        if cmd == lookup:
            lookups.append((cmd, kwargs.get("timeout")))
            if len(lookups) == 1:
                return answer
        return real_runner(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", run)
    _fail_first_tree_command(monkeypatch)

    outcome = git_ops.checkout_and_reset("official", reason="restart", unsynced_policy=policy)

    assert outcome.ok is False, outcome
    detail = answer[2] or f"exit {answer[0]}"
    assert outcome.message == f"Could not look up branch official ({detail}); checkout was left unchanged."
    assert outcome.before_tree_effects is True
    assert lookups == [(lookup, get_rescue_git_timeout_sec())]
    assert (_regular_files_under(repo, skip=()), _git_state(repo)) == before
    assert _git(repo, "rev-parse", "refs/heads/official") == official


@pytest.mark.parametrize("policy", ["block", "rescue_and_block", "rescue_and_reset"])
def test_a_tag_named_like_the_branch_cannot_choose_the_commit_checked_for_ignored_files(monkeypatch, tmp_path, policy):
    """`git checkout official` takes the branch even where a tag of the same name points at HEAD. The tree is clean,
    so every protected policy moves it and checks that move."""
    from tests.test_git_ops_rescue_snapshot import (
        _assert_ignored_checkout_refusal, _fail_first_tree_command, _git_state, _regular_files_under,
    )

    repo, official = _branch_tracking_the_private_file(tmp_path, monkeypatch)
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "official", head)
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    _fail_first_tree_command(monkeypatch)

    outcome = git_ops.checkout_and_reset("official", reason="restart", unsynced_policy=policy)

    _assert_ignored_checkout_refusal(outcome.ok, outcome.message, _PRIVATE_PATH, repo, tmp_path, before)
    assert f"Git may overwrite ignored path '{_PRIVATE_PATH}'" in outcome.message
    assert outcome.before_tree_effects is True
    assert _git(repo, "rev-parse", "refs/heads/official") == official
    assert _git(repo, "rev-parse", "refs/tags/official") == head


def test_a_missing_branch_is_created_at_head_and_keeps_ignored_files(monkeypatch, tmp_path):
    """The path the lookup keeps open: a name with no branch, here only a tag, becomes a branch at HEAD."""
    repo, official = _branch_tracking_the_private_file(tmp_path, monkeypatch)
    head = _git(repo, "rev-parse", "HEAD")
    _git(repo, "tag", "fresh", official)

    ok, message = git_ops.checkout_and_reset("fresh", reason="restart", unsynced_policy="rescue_and_reset")

    assert (ok, message) == (True, "ok")
    assert _git(repo, "branch", "--show-current") == "fresh"
    assert _git(repo, "rev-parse", "HEAD") == head
    assert _git(repo, "rev-parse", "refs/heads/fresh") == head
    assert _git(repo, "rev-parse", "refs/tags/fresh") == official
    assert (repo / _PRIVATE_PATH).read_bytes() == _PRIVATE_BYTES


@pytest.mark.parametrize("policy", ["block", "rescue_and_block"])
def test_a_blocking_policy_refuses_a_dirty_tree_as_before_without_checking_the_move(monkeypatch, tmp_path, policy):
    """Neither policy moves this tree, so the move's threat to the draft is not the reason given; the copy that
    rescue_and_block still saves holds no ignored file."""
    from tests._workspace_git import git
    from tests.test_git_ops_rescue_snapshot import _fail_first_tree_command, _git_state, _rescue_files

    repo, _official = _branch_tracking_the_private_file(tmp_path, monkeypatch)
    (repo / "f.txt").write_bytes(b"work in flight\n")
    before = _git_state(repo)
    _fail_first_tree_command(monkeypatch)

    outcome = git_ops.checkout_and_reset("official", reason="restart", unsynced_policy=policy)
    ok, message = outcome

    assert ok is False and message.startswith("Reset blocked (dirty=1) to protect local changes."), message
    assert outcome.before_tree_effects is True
    saved = list((tmp_path / "data" / "archive" / "rescue").glob("*/rescue_meta.json"))
    assert len(saved) == (policy == "rescue_and_block") and ("Rescue saved to" in message) is bool(saved)
    assert all(path.name != "черновик.txt" and _PRIVATE_BYTES not in path.read_bytes()
               for path in _rescue_files(tmp_path))
    for ref in _git(repo, "for-each-ref", "--format=%(refname)", "refs/rescue").splitlines():
        assert _PRIVATE_PATH.encode() not in git(repo, "ls-tree", "-r", "--name-only", "-z", ref).split(b"\0")
    assert (repo / _PRIVATE_PATH).read_bytes() == _PRIVATE_BYTES
    assert (repo / "f.txt").read_bytes() == b"work in flight\n"
    assert _git_state(repo) == before


@pytest.mark.parametrize("policy", ["block", "rescue_and_block"])
def test_no_rescue_copy_takes_a_config_the_owner_untracked_and_excluded(monkeypatch, tmp_path, policy):
    """After ``git rm --cached config`` and an exclude rule, the copy's ``git stash create`` would store the file's
    current bytes in a commit: rescue_and_block refuses before copying, and "block" copies nothing."""
    from tests._workspace_git import git
    from tests.test_git_ops_rescue_snapshot import _fail_first_tree_command, _git_state, _ignored_rules_repo
    from tests.test_update_dirty_stash import _git as git_result

    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "rm", "-q", "--cached", "config")
    (repo / ".git" / "info").mkdir(exist_ok=True)
    (repo / ".git" / "info" / "exclude").write_text("config\n", encoding="utf-8")
    payload = b"owner's sample config\x00\xff\r\n"
    (repo / "config").write_bytes(payload)
    assert git_result(repo, "check-ignore", "-q", "--", "config").returncode == 0
    before = _git_state(repo)
    _fail_first_tree_command(monkeypatch)

    outcome = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy=policy)
    ok, message = outcome

    if policy == "block":
        assert ok is False and message.startswith("Reset blocked (dirty=1) to protect local changes."), message
    else:
        assert ok is False and "Git may capture ignored path 'config'" in message, message
    assert outcome.before_tree_effects is True
    assert not (tmp_path / "data" / "archive").exists() and not _git(repo, "for-each-ref", "refs/rescue")
    assert (repo / "config").read_bytes() == payload and not _git(repo, "ls-files", "config")
    assert _git_state(repo) == before
    # What the refused copy would have kept: Git's stash puts the bytes on disk at a path the index dropped in its tree.
    assert git(repo, "show", f"{_git(repo, 'stash', 'create')}:config") == payload
