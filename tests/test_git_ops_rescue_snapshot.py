"""The rescue snapshot: the recoverable ref and the bytes it must not lose.

Split verbatim out of ``tests/test_git_ops_recovery.py`` by theme. This module owns the
recoverable ref the snapshot writes, the merge topology it captures from an unmerged index,
the non-UTF-8 bytes its diff preserves, the untracked-only case that raises no stash error,
and the hook that treats an unreadable status as dirty rather than clean.
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys

import pytest

import supervisor.git_ops as git_ops
from tests.test_update_dirty_stash import _git


def test_create_rescue_snapshot_writes_recoverable_ref(monkeypatch, tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    (repo / "f.txt").write_text("v1\n", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "v1"], cwd=repo, check=True, capture_output=True)
    # Tracked, uncommitted modification — the kind a rescue_and_reset would wipe.
    (repo / "f.txt").write_text("v2-uncommitted\n", encoding="utf-8")

    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    info = git_ops._create_rescue_snapshot(
        "ouroboros", "test",
        {"current_branch": "ouroboros", "dirty_lines": [" M f.txt"], "unpushed_lines": [], "warnings": []},
    )

    ref = info.get("rescue_ref")
    assert ref and ref.startswith("refs/rescue/")
    assert info.get("rescue_commit")
    # The ref is a real, recoverable git object.
    assert subprocess.run(["git", "rev-parse", "--verify", ref], cwd=repo, capture_output=True).returncode == 0
    # Simulate the wipe, then recover the uncommitted change from the ref.
    subprocess.run(["git", "reset", "--hard", "HEAD"], cwd=repo, check=True, capture_output=True)
    assert (repo / "f.txt").read_text(encoding="utf-8") == "v1\n"
    subprocess.run(["git", "checkout", ref, "--", "f.txt"], cwd=repo, check=True, capture_output=True)
    assert (repo / "f.txt").read_text(encoding="utf-8") == "v2-uncommitted\n"

def _rescue_fixture_repo(tmp_path):
    repo = tmp_path / "repo"; repo.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repo, check=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=repo, check=True)
    subprocess.run(["git", "config", "commit.gpgsign", "false"], cwd=repo, check=True)
    (repo / "f.txt").write_text("base\n", encoding="utf-8")
    subprocess.run(["git", "add", "f.txt"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "base"], cwd=repo, check=True, capture_output=True)
    branch = subprocess.run(
        ["git", "symbolic-ref", "--short", "HEAD"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    return repo, branch

def _conflicted_rescue_repo(tmp_path):
    """A fixture repo parked on a real conflicted merge (MERGE_HEAD + unmerged index)."""
    repo, branch = _rescue_fixture_repo(tmp_path)
    subprocess.run(["git", "checkout", "-q", "-b", "theirs"], cwd=repo, check=True,
                   capture_output=True)
    (repo / "f.txt").write_text("theirs\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "theirs"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "checkout", "-q", branch], cwd=repo, check=True, capture_output=True)
    (repo / "f.txt").write_text("ours\n", encoding="utf-8")
    subprocess.run(["git", "commit", "-am", "ours"], cwd=repo, check=True, capture_output=True)
    assert subprocess.run(["git", "merge", "theirs"], cwd=repo,
                          capture_output=True).returncode != 0
    return repo, branch

def test_create_rescue_snapshot_captures_merge_topology_on_unmerged_index(monkeypatch, tmp_path):
    """On an in-progress conflicted merge the snapshot must keep the uncommitted
    resolution content, disclose the stash failure, and record the merge topology."""
    import pathlib

    repo, branch = _conflicted_rescue_repo(tmp_path)
    (repo / "f.txt").write_text("agent resolution\n", encoding="utf-8")  # uncommitted resolution

    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    info = git_ops._create_rescue_snapshot(
        branch, "merge-test",
        {"current_branch": branch, "dirty_lines": ["UU f.txt"], "unpushed_lines": [], "warnings": []},
    )

    rescue_dir = pathlib.Path(info["path"])
    assert "agent resolution" in (rescue_dir / "changes.diff").read_text(encoding="utf-8")
    # The stash failure ("needs merge") is disclosed instead of silently dropped.
    assert info.get("rescue_stash_error")
    assert "rescue_ref" not in info
    merge_head = subprocess.run(
        ["git", "rev-parse", "MERGE_HEAD"], cwd=repo, capture_output=True, text=True
    ).stdout.strip()
    assert info.get("merge_head") == merge_head
    # Unique conflicted PATHS (one file), not its three stage-1/2/3 index rows.
    assert int(info.get("unmerged_count") or 0) == 1
    assert (rescue_dir / "unmerged.txt").read_text(encoding="utf-8").strip()
    assert (rescue_dir / "merge_msg.txt").exists()

@pytest.mark.parametrize("final_inventory_warning", [False, True])
def test_rescue_uses_shared_binary_bounded_runner_for_diff_and_inventory(monkeypatch, tmp_path, final_inventory_warning):
    from ouroboros import update_channels

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "loose.txt").write_bytes(b"work\n")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(update_channels, "get_rescue_git_timeout_sec", lambda: 41)

    def fake_rescue_capture(cmd):
        if cmd == ["git", "rev-parse", "-q", "--verify", "MERGE_HEAD"]:
            return 1, "", ""
        return 0, "", ""

    bounded = []

    def fake_bounded(cmd, *, timeout, cwd=None, env=None, text=True):
        bounded.append((cmd, timeout, cwd, text))
        if cmd[1] == "ls-files":
            assert env["LC_ALL"] == env["LANGUAGE"] == "C" and env["GIT_OPTIONAL_LOCKS"] == "0"
            if final_inventory_warning and len(bounded) == 3:
                return 0, b"loose.txt\0", b"warning: could not open directory 'private/': Permission denied\n"
            return 0, b"loose.txt\0", b"warning: an unrelated diagnostic\n"
        return 0, b"raw diff\n", b""

    monkeypatch.setattr(git_ops, "rescue_git_capture", fake_rescue_capture)
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", fake_bounded)

    info = git_ops._create_rescue_snapshot(
        "ouroboros", "bounded-diff",
        {
            "current_branch": "ouroboros", "dirty_lines": [], "unpushed_lines": [],
            "warnings": ["parent status referred to bad-\udcff.txt"],
        },
    )

    assert [call[0][:2] for call in bounded] == [["git", "diff"], ["git", "ls-files"], ["git", "ls-files"]]
    assert all(call[1:] == (41, repo, False) for call in bounded)
    assert bounded[1][0] == bounded[2][0] == ["git", "ls-files", "--others", "--exclude-standard", "-z"]
    assert (pathlib.Path(info["path"]) / "changes.diff").read_bytes() == b"raw diff\n"
    rescue = pathlib.Path(info["path"])
    assert (rescue / "untracked" / "loose.txt").read_bytes() == b"work\n"
    incomplete = git_ops._rescue_untracked_incomplete(info)
    if final_inventory_warning:
        assert "could not open directory" in incomplete
    else:
        assert not incomplete
    assert json.loads((rescue / "rescue_meta.json").read_text(encoding="utf-8"))["warnings"] == info["warnings"]

def test_rescue_changes_diff_preserves_non_utf8_bytes(monkeypatch, tmp_path):
    """changes.diff must survive BYTES end-to-end: on an unmerged index it is the only
    carrier of resolutions, and a text-mode decode would corrupt latin-1 content into
    U+FFFD replacement characters."""
    import pathlib

    repo, branch = _conflicted_rescue_repo(tmp_path)
    # The agent's resolution carries a latin-1 byte (0xE9) — NOT valid UTF-8.
    (repo / "f.txt").write_bytes(b"agent r\xe9solution\n")

    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    info = git_ops._create_rescue_snapshot(
        branch, "bytes-test",
        {"current_branch": branch, "dirty_lines": ["UU f.txt"], "unpushed_lines": [], "warnings": []},
    )

    data = (pathlib.Path(info["path"]) / "changes.diff").read_bytes()
    assert b"r\xe9solution" in data  # raw byte preserved
    assert b"\xef\xbf\xbd" not in data  # no U+FFFD replacement corruption

def test_create_rescue_snapshot_untracked_only_has_no_stash_error(monkeypatch, tmp_path):
    """rc==0 with an empty stash sha (nothing tracked to stash) is legitimate, not an error."""
    import pathlib

    repo, branch = _rescue_fixture_repo(tmp_path)
    (repo / "loose.txt").write_text("untracked only\n", encoding="utf-8")

    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    info = git_ops._create_rescue_snapshot(
        branch, "untracked-test",
        {"current_branch": branch, "dirty_lines": ["?? loose.txt"], "unpushed_lines": [], "warnings": []},
    )

    assert "rescue_stash_error" not in info
    assert "rescue_ref" not in info  # nothing stashable — and no error either
    assert "merge_head" not in info
    assert info["untracked"]["copied_files"] == 1
    copied = pathlib.Path(info["path"]) / "untracked" / "loose.txt"
    assert copied.read_text(encoding="utf-8") == "untracked only\n"

def test_rescue_hook_treats_unreadable_status_as_dirty(monkeypatch, tmp_path):
    """A failing `git status` must be treated as a DIRTY tree: the hook attempts the
    rescue (a clean-shortcut on an unreadable tree would silently skip work it could
    not even see), takes the snapshot WITHOUT the evolution link, and writes the
    durable supervisor.jsonl line before returning the pointer."""
    calls = []

    def fake_git_capture(cmd, *, timeout=None):
        if cmd == ["git", "status", "--porcelain"]:
            return 128, "", "fatal: unreadable index"
        if cmd[:3] == ["git", "rev-parse", "-q"]:
            return 1, "", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)
    monkeypatch.setattr(git_ops, "_collect_repo_sync_state", lambda: {"current_branch": "b"})
    monkeypatch.setattr(
        git_ops, "_create_rescue_snapshot",
        lambda branch, reason, state, link_evolution=True: calls.append(
            (branch, reason, link_evolution)
        ) or {"path": "/r", "ts": "T", "untracked": {}},
    )
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")

    result = git_ops.rescue_before_destructive_rollback("status_unreadable")

    assert calls == [("b", "managed_update_rollback:status_unreadable", False)]
    assert result == {"path": "/r", "ref": "", "ts": "T"}
    log_lines = (tmp_path / "data" / "logs" / "supervisor.jsonl").read_text(
        encoding="utf-8"
    ).splitlines()
    rows = [json.loads(line) for line in log_lines if line.strip()]
    assert rows[-1]["type"] == "managed_update_rescue_captured"
    assert rows[-1]["rescue_path"] == "/r"

@pytest.mark.parametrize(
    ("merge_rc", "merge_error"),
    [
        pytest.param(git_ops.FETCH_TIMEOUT_RC, "merge probe timed out", id="timeout"),
        pytest.param(1, "merge probe failed", id="rc-one-with-diagnostic"),
    ],
)
def test_rescue_hook_does_not_false_clean_on_unreadable_merge_head(
    monkeypatch, tmp_path, merge_rc, merge_error,
):
    """A failed MERGE_HEAD probe is unknown, not proof that no merge exists."""
    captured_states = []

    def fake_rescue_capture(cmd):
        if cmd == ["git", "status", "--porcelain"]:
            return 0, "", ""
        if cmd == ["git", "rev-parse", "-q", "--verify", "MERGE_HEAD"]:
            return merge_rc, "", merge_error
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "rescue_git_capture", fake_rescue_capture)
    monkeypatch.setattr(
        git_ops, "_collect_repo_sync_state",
        lambda: {
            "current_branch": "ouroboros", "dirty_lines": [],
            "unpushed_lines": [], "warnings": [],
        },
    )
    monkeypatch.setattr(
        git_ops, "_create_rescue_snapshot",
        lambda branch, reason, state, link_evolution=True: (
            captured_states.append(dict(state))
            or {"path": "/r", "ts": "T", "warnings": list(state["warnings"])}
        ),
    )
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")

    result = git_ops.rescue_before_destructive_rollback("merge_probe_failed")

    assert result == {"path": "/r", "ref": "", "ts": "T"}
    assert captured_states
    assert captured_states[0]["warnings"] == [
        f"merge_head_error:{merge_error}"
    ]
    rows = [
        json.loads(line)
        for line in (tmp_path / "data" / "logs" / "supervisor.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert rows[-1]["warnings"] == [f"merge_head_error:{merge_error}"]

def test_rescue_hook_clean_tree_without_merge_returns_empty(monkeypatch, tmp_path):
    """Clean tree + no MERGE_HEAD → nothing to rescue: no snapshot, no durable line,
    so a replayed rolling_back boot stays idempotent."""
    repo, _branch = _rescue_fixture_repo(tmp_path)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "DRIVE_ROOT", tmp_path / "data")
    monkeypatch.setattr(
        git_ops, "_create_rescue_snapshot",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("a clean tree must not be snapshotted")
        ),
    )

    assert git_ops.rescue_before_destructive_rollback("clean") == {}
    assert not (tmp_path / "data" / "logs" / "supervisor.jsonl").exists()

def test_ensure_local_version_tag_never_tags_a_development_marker(monkeypatch, tmp_path):
    (tmp_path / "VERSION").write_text("7.10.0-alpha.0\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", tmp_path)

    def no_git(cmd):
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", no_git)

    git_ops._ensure_local_version_tag()


def test_ensure_local_version_tag_accepts_rc_versions(monkeypatch, tmp_path):
    repo, _branch = _rescue_fixture_repo(tmp_path)
    (repo / "VERSION").write_text("4.50.0-rc.2\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    monkeypatch.setattr(git_ops, "_ensure_git_identity", lambda: None)

    calls = []

    def fake_git_capture(cmd):
        calls.append(cmd)
        if cmd == ["git", "tag", "-l", "v4.50.0-rc.2"]:
            return 0, "", ""
        if cmd == ["git", "tag", "-l"]:
            return 0, "", ""
        if cmd == ["git", "rev-parse", "HEAD"]:
            return 0, "abc123", ""
        if cmd == ["git", "tag", "-a", "v4.50.0-rc.2", "-m", "Release v4.50.0-rc.2"]:
            return 0, "", ""
        raise AssertionError(cmd)

    monkeypatch.setattr(git_ops, "git_capture", fake_git_capture)

    git_ops._ensure_local_version_tag()

    assert ["git", "tag", "-a", "v4.50.0-rc.2", "-m", "Release v4.50.0-rc.2"] in calls


def test_local_version_tag_refuses_discovery_of_the_enclosing_repo(monkeypatch, tmp_path):
    outer, _branch = _rescue_fixture_repo(tmp_path)
    inner = outer / "archive"
    inner.mkdir()
    (inner / "VERSION").write_text("4.50.0-rc.2\n", encoding="utf-8")
    monkeypatch.setattr(git_ops, "REPO_DIR", inner)
    git_ops._ensure_local_version_tag()
    tags = subprocess.run(["git", "tag", "--list", "v4.50.0-rc.2"], cwd=outer, check=True, capture_output=True)
    assert tags.stdout == b""


# --- #5610: untracked regular files return from archive/rescue/<id>/untracked/ ----------

_RESCUE_TRACKED = {"a.txt", "BIBLE.md", "f.txt"}


@pytest.mark.parametrize(("shape", "entries", "windows"), [
    pytest.param("ordinary", [
        ("plain.txt", b"plain\n", False),
        ("nested/deep/bin.dat", b"\x00\xffPNG\r\n\x00\x1a\n", False),
        ("\u043a\u043e\u0442.txt", "\u043c\u044b\u0443\n".encode(), False),
        ("nested/\u043f\u0430\u043f\u043a\u0430/\u0444\u0430\u0439\u043b.txt", b"nested\n", False),
        ("run.sh", b"#!/bin/sh\nexit 0\n", True),
    ], True, id="ordinary"),
    pytest.param("quote-newline", [
        ('he said "hi"\nand left.txt', b"quoted\n", False),
        ('q"x', b"", False),
    ], False, id="quote-newline"),
    pytest.param("edge-spaces", [
        ("note", b"plain neighbor\n", False),
        (" note", b"leading\n", False),
        ("note ", b"trailing\n", False),
        ("   ", b"whitespace only\n", False),
        # Stripped, this untracked name reads as the TRACKED f.txt: its worktree bytes must
        # never stand in for the file git clean removes.
        (" f.txt", b"leading space owner bytes\n", False),
    ], False, id="edge-spaces"),
    pytest.param("hidden-status", [
        ("plain.txt", b"plain\n", False),
        ("nested/keep.txt", b"kept\n", False),
    ], True, id="hidden-status"),
    pytest.param("raw-non-utf8", [
        (b"bad-\xff.txt", b"raw name\n", False),
    ], False, id="raw-non-utf8"),
    pytest.param("precomposed-git", [
        ("e\u0301quipe/cre\u0300me.txt", b"physical NFD\n", False),
    ], False, id="precomposed-git"),
])
def test_rescue_and_reset_returns_untracked_files_with_exact_names(
    monkeypatch, tmp_path, shape, entries, windows,
):
    """A real reset/clean keeps recoverable native names, bytes, mode and mtime in its rescue."""
    from ouroboros.platform_layer import IS_WINDOWS
    from tests.test_update_dirty_stash import _git

    if IS_WINDOWS and not windows:
        pytest.skip("this file system cannot hold the entry names")
    if shape == "raw-non-utf8" and not sys.platform.startswith("linux"):
        pytest.skip("only a byte-oriented file system keeps a non-UTF-8 name")
    if shape == "precomposed-git" and sys.platform != "darwin":
        pytest.skip("Git precomposition is a macOS behavior")
    hidden = shape == "hidden-status"
    repo, branch = _untracked_fixture(tmp_path, tracked_edit=not hidden)
    if hidden:
        assert _git(repo, "config", "status.showUntrackedFiles", "no").returncode == 0
    if shape == "precomposed-git":
        assert _git(repo, "config", "core.precomposeUnicode", "true").returncode == 0
    if shape == "raw-non-utf8":
        assert _git(repo, "config", "core.quotePath", "false").returncode == 0
    for i, (name, data, executable) in enumerate(entries):
        path = repo / os.fsdecode(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        if os.name == "posix":
            path.chmod(0o751 if executable else 0o640)
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))
    before = _regular_files_under(repo, skip=_RESCUE_TRACKED)
    assert len(before) == len(entries)  # the fixture really put every entry on disk
    if hidden:
        assert not _git(repo, "status", "--porcelain").stdout.strip()
    if shape == "precomposed-git":
        raw = subprocess.run(["git", "ls-files", "--others", "--exclude-standard", "-z"], cwd=repo,
                             capture_output=True, check=True).stdout
        assert list(before) == [os.fsencode(entries[0][0])]
        assert raw == "équipe/crème.txt\0".encode()

    _point_rescue_reset_at(monkeypatch, tmp_path, repo, branch)
    ok, message = git_ops.checkout_and_reset(
        branch, reason="restart", unsynced_policy="rescue_and_reset",
    )

    assert ok, message
    assert (repo / "f.txt").read_text(encoding="utf-8") == "base\n"  # tracked change reset
    assert _regular_files_under(repo, skip=_RESCUE_TRACKED) == {}
    [copy] = (tmp_path / "data" / "archive" / "rescue").glob("*/untracked")
    assert _regular_files_under(copy, skip=()) == before
    metadata = json.loads((copy.parent / "rescue_meta.json").read_text(encoding="utf-8"))
    assert metadata["untracked"] == {"copied_files": len(entries), "skipped_files": 0,
                                     "copied_bytes": sum(len(data) for _, data, _ in entries), "truncated": False}
    shutil.copytree(copy, repo, dirs_exist_ok=True)
    assert _regular_files_under(repo, skip=_RESCUE_TRACKED) == before


@pytest.mark.parametrize("answer", [
    (128, b"", b"fatal: fixture: untracked listing unreadable"),
    (0, b"note.txt\0", b"warning: could not open directory 'notes/': Permission denied"),
    (0, b"note.txt\0unfinished", b""),
    (0, b"note.txt\0\0", b""),
    (0, b"sub/../note.txt\0", b""),
], ids=["nonzero", "partial-with-zero-exit", "missing-nul", "empty-row", "invalid-component"])
def test_rescue_and_reset_refuses_unproven_untracked_inventory(monkeypatch, tmp_path, answer):
    """A failed or malformed listing stops before any tree command, preserving the originals."""
    from tests.test_update_dirty_stash import _git

    repo, branch = _untracked_fixture(tmp_path)
    payload = b"owner's untracked bytes\x00\n"
    (repo / "note.txt").write_bytes(payload)
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _point_rescue_reset_at(monkeypatch, tmp_path, repo, branch)
    inventory_calls = _mock_untracked_inventory(monkeypatch, answer)

    monkeypatch.setattr(git_ops, "_run_git_resilient", lambda cmd, **_kw: pytest.fail(str(cmd)))

    ok, message = git_ops.checkout_and_reset(
        branch, reason="restart", unsynced_policy="rescue_and_reset",
    )

    assert ok is False and "untracked-file rescue was incomplete" in message, message
    assert inventory_calls == [repo]
    assert (repo / "note.txt").read_bytes() == payload
    assert (repo / "f.txt").read_text(encoding="utf-8") == "work in flight\n"
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head
    for copied in (tmp_path / "data" / "archive" / "rescue").glob("*/untracked"):
        assert not any(copied.rglob("*"))


def _mock_untracked_inventory(monkeypatch, answer):
    calls, run = [], git_ops._run_git_process_bounded

    def bounded(cmd, **kwargs):
        if cmd[:3] != ["git", "ls-files", "--others"]:
            return run(cmd, **kwargs)
        assert cmd[3:] == ["--exclude-standard", "-z"] and kwargs["text"] is False
        calls.append(kwargs["cwd"])
        return answer

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", bounded)
    return calls


@pytest.mark.parametrize(("rows", "limits", "skips", "truncated"), [
    (b"one\0two\0", {"max_files": 1}, 0, True),
    (b"one\0two\0", {"max_total_bytes": 3}, 0, True),
    (b"one\0one\0", {}, 1, False),
], ids=["file-limit", "byte-limit", "duplicate-destination"])
def test_rescue_counts_only_files_preserved_without_replacement(monkeypatch, tmp_path, rows, limits, skips, truncated):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "one").write_bytes(b"one")
    (repo / "two").write_bytes(b"two")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    _mock_untracked_inventory(monkeypatch, (0, rows, b""))
    archive = tmp_path / "untracked"

    meta = git_ops._copy_untracked_for_rescue(archive, **limits)

    assert (meta["copied_files"], meta["copied_bytes"], meta["skipped_files"], meta["truncated"]) == (
        1, 3, skips, truncated,
    )
    reason = git_ops._rescue_untracked_incomplete({"untracked": meta})
    assert "200 untracked files" in reason and "12 MB" in reason and "outside the checkout" in reason
    assert list(archive.iterdir()) == [archive / "one"] and (archive / "one").read_bytes() == b"one"


def test_rescue_will_not_merge_into_an_unowned_archive_directory(tmp_path):
    from supervisor.git_ops_rescue import _write_rescue_file

    root = tmp_path / "untracked"
    (root / "notes").mkdir(parents=True)
    existing = root / "notes" / "kept"
    existing.write_bytes(b"already there")

    with pytest.raises(FileExistsError):
        _write_rescue_file(root, set(), ("notes", "new"), b"new", existing.stat())

    assert list(existing.parent.iterdir()) == [existing] and existing.read_bytes() == b"already there"


def test_rescue_discards_a_file_replaced_after_reading(monkeypatch, tmp_path):
    from ouroboros.confined_files import ConfinedDirectory

    repo = tmp_path / "repo"
    repo.mkdir()
    note, replacement = repo / "note.txt", tmp_path / "replacement"
    note.write_bytes(b"before")
    replacement.write_bytes(b"change")
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    _mock_untracked_inventory(monkeypatch, (0, b"note.txt\0", b""))
    identity = ConfinedDirectory.identity

    def swap(directory, name="", **kwargs):
        if name == "note.txt":
            note.rename(tmp_path / "old")  # The open stream still holds this file (Windows: shared delete).
            replacement.rename(note)
        return identity(directory, name, **kwargs)

    monkeypatch.setattr(ConfinedDirectory, "identity", swap)
    archive = tmp_path / "untracked"
    meta = git_ops._copy_untracked_for_rescue(archive)
    assert meta["skipped_files"] == 1 and meta["copied_bytes"] == 0
    assert note.read_bytes() == b"change" and not list(archive.iterdir())


@pytest.mark.parametrize(("change", "detail"), [
    ("same-copy", "size, mode or timestamps changed"),
    ("next-copy", "size, mode or timestamps changed"),
    ("replace", "file was replaced"),
    ("move", "source name was not found"),
    ("add", "Untracked inventory changed"),
])
def test_rescue_blocks_reset_if_source_changes_while_writing_archive(monkeypatch, tmp_path, change, detail):
    """Inject an edit at the archive's utime, after reading bytes but before the copy finishes."""
    from tests.test_update_dirty_stash import _git

    repo, branch = _untracked_fixture(tmp_path)
    note = repo / "notes" / "заметка.txt"
    note.parent.mkdir()
    note.write_bytes(b"before")
    later = repo / "z-next.txt"  # Git lists notes/ before z-next.txt.
    later.write_bytes(b"later")
    moved = note.with_name("moved.txt")
    new = note.with_name("новая.txt")
    head = _git(repo, "rev-parse", "HEAD").stdout.strip()
    original_mtime = note.stat().st_mtime_ns
    _point_rescue_reset_at(monkeypatch, tmp_path, repo, branch)
    archive = tmp_path / "data" / "archive" / "rescue"
    trigger = note.name if change in ("same-copy", "add") else later.name
    edits = []
    utime = os.utime

    def edit_during_utime(path, *args, **kwargs):
        utime(path, *args, **kwargs)
        if not isinstance(path, pathlib.Path) or path.name != trigger or not path.is_relative_to(archive):
            return
        edits.append(path)
        if change == "replace":
            replacement = tmp_path / "replacement"
            replacement.write_bytes(b"edited")
            utime(replacement, ns=(original_mtime, original_mtime))
            replacement.replace(note)
        elif change == "move":
            note.rename(moved)
        elif change == "add":
            new.write_bytes(b"new untracked work")
        else:
            note.write_bytes(b"edited")  # Same length; force a distinct timestamp without waiting.
            utime(note, ns=(original_mtime, original_mtime - 2_000_000_000))

    monkeypatch.setattr(os, "utime", edit_during_utime)
    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    assert len(edits) == 1
    affected = new if change == "add" else note
    assert not ok and "untracked-file rescue was incomplete" in message and affected.name in message, message
    assert _git(repo, "rev-parse", "HEAD").stdout.strip() == head
    assert (repo / "f.txt").read_text(encoding="utf-8") == "work in flight\n"
    assert (moved if change == "move" else note).read_bytes() == (b"before" if change in ("move", "add") else b"edited")
    assert later.read_bytes() == b"later"
    [snapshot] = archive.iterdir()
    assert (snapshot / "untracked" / note.relative_to(repo)).read_bytes() == b"before"
    assert (snapshot / "untracked" / later.name).read_bytes() == b"later"
    if change == "add":
        assert new.read_bytes() == b"new untracked work"
        assert not (snapshot / "untracked" / new.relative_to(repo)).exists()
    meta = json.loads((snapshot / "rescue_meta.json").read_text(encoding="utf-8"))["untracked"]
    assert meta["copied_files"] == 2 and meta["copied_bytes"] == len(b"beforelater")
    assert affected.name in meta["error"] and detail in meta["error"]


def test_rescue_preview_quotes_spaces_and_escapes_native_bytes():
    from supervisor.git_ops_rescue import _rescue_preview

    assert _rescue_preview(os.fsencode("заметка.txt ")) == "'заметка.txt '"
    assert _rescue_preview(os.fsencode("заметка.txt")) == "'заметка.txt'"
    assert _rescue_preview(b"note-\xff \n") == "'note-\\udcff \\n'"


def test_rescue_refuses_a_real_wal_index_but_copies_a_plain_shm_name(monkeypatch, tmp_path):
    from ouroboros.store import counted_connect

    repo = tmp_path / "repo"
    repo.mkdir()
    db = repo / "sample.sqlite"
    conn = counted_connect(str(db), db)
    try:
        assert conn.execute("PRAGMA journal_mode=WAL").fetchone() == ("wal",)
        conn.execute("CREATE TABLE saved (value)")
        assert (repo / "sample.sqlite-shm").exists()
        (repo / "note-shm").write_bytes(b"owner's bytes")
        monkeypatch.setattr(git_ops, "REPO_DIR", repo)
        _mock_untracked_inventory(monkeypatch, (0, b"sample.sqlite-shm\0note-shm\0", b""))
        archive = tmp_path / "untracked"
        meta = git_ops._copy_untracked_for_rescue(archive)
        assert meta["copied_files"] == meta["skipped_files"] == 1
        assert "SQLite WAL index" in git_ops._rescue_untracked_incomplete({"untracked": meta})
        assert list(archive.iterdir()) == [archive / "note-shm"]
        assert (archive / "note-shm").read_bytes() == b"owner's bytes"
    finally:
        conn.close()


@pytest.mark.skipif(os.name != "posix", reason="native symlink fixtures")
def test_rescue_does_not_follow_links_in_the_inventory(monkeypatch, tmp_path):
    repo, outside = tmp_path / "repo", tmp_path / "outside"
    repo.mkdir()
    outside.mkdir()
    (outside / "file").write_bytes(b"other file")
    (repo / "link").symlink_to(outside / "file")
    (repo / "parent-link").symlink_to(outside, target_is_directory=True)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    _mock_untracked_inventory(monkeypatch, (0, b"link\0parent-link/file\0", b""))

    archive = tmp_path / "untracked"
    meta = git_ops._copy_untracked_for_rescue(archive)
    assert meta["skipped_files"] == 2 and meta["copied_files"] == 0
    assert not list(archive.iterdir())


def _untracked_fixture(tmp_path, *, tracked_edit=True):
    from tests.test_update_dirty_stash import _git, _init_repo

    repo, branch = _init_repo(tmp_path)
    (repo / "f.txt").write_text("base\n", encoding="utf-8")
    assert _git(repo, "add", "f.txt").returncode == 0
    assert _git(repo, "commit", "-qm", "tracked f").returncode == 0
    if tracked_edit:
        (repo / "f.txt").write_text("work in flight\n", encoding="utf-8")
    return repo, branch


def _point_rescue_reset_at(monkeypatch, tmp_path, repo, branch):
    """The ordinary local-branch checkout_and_reset path over a disposable repo."""
    from ouroboros.gateway import history_reader
    from tests.test_update_dirty_stash import _point_at

    _point_at(monkeypatch, tmp_path, repo, branch)
    monkeypatch.setattr(git_ops, "_read_managed_repo_meta", lambda: {"managed_local_branch": branch})
    monkeypatch.setattr(git_ops, "_git_network_bounded", lambda *_a, **_kw: pytest.fail("unexpected fetch"))
    reader = history_reader.HistoryReader()
    reader.bind(tmp_path / "data")
    monkeypatch.setattr(history_reader, "reader", reader)


def _regular_files_under(root, *, skip):
    """Return native name bytes (relative separators normalized), bytes, mode and mtime."""
    found = {}
    base = os.fsencode(root)
    for folder, dirs, files in os.walk(base):
        dirs[:] = [name for name in dirs if not (folder == base and name == b".git")]
        for name in files:
            path = os.path.join(folder, name)
            relative = os.path.relpath(path, base).replace(os.fsencode(os.sep), b"/")
            if os.fsdecode(relative) in skip:
                continue
            info = os.lstat(path)
            assert stat.S_ISREG(info.st_mode), relative
            with open(path, "rb") as handle:
                found[relative] = (handle.read(), stat.S_IMODE(info.st_mode), info.st_mtime_ns)
    return found


# --- #5610: ignored files stay in place and out of the permanent archive ----------

def _ignored_rules_repo(tmp_path, monkeypatch, rules=b"*.log\n"):
    """A clean managed checkout whose HEAD carries ignore rules and a tracked ``config``."""
    repo, branch = _untracked_fixture(tmp_path, tracked_edit=False)
    _git(repo, "config", "core.autocrlf", "false").check_returncode()
    (repo / ".gitignore").write_bytes(rules)
    (repo / "config").write_bytes(b"tracked config\n")
    assert _git(repo, "add", ".gitignore", "config").returncode == 0
    assert _git(repo, "commit", "-qm", "ignore rules").returncode == 0
    _point_rescue_reset_at(monkeypatch, tmp_path, repo, branch)
    return repo, branch


def _owner_file(repo, name, data):
    (repo / name).parent.mkdir(parents=True, exist_ok=True)
    (repo / name).write_bytes(data)
    return name


def _rescue_files(tmp_path):
    """Every file of this checkout's rescue archive."""
    root = tmp_path / "data" / "archive" / "rescue"
    return {path for path in root.rglob("*") if path.is_file()}


def _git_state(repo):
    records = [_git(repo, *args) for args in (
        ("symbolic-ref", "HEAD"), ("rev-parse", "HEAD"), ("ls-files", "--stage", "-z"),
    )]
    for record in records:
        record.check_returncode()
    return tuple(record.stdout for record in records)


def _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before):
    assert ok is False and "Git-ignored files could not be kept safe" in message and kept in message, message
    assert (_regular_files_under(repo, skip=()), _git_state(repo)) == before
    assert not list((tmp_path / "data" / "archive" / "rescue").glob("*"))


def _fail_first_tree_command(monkeypatch):
    """A refusal owes its answer before the first destructive Git command, whichever runner carries it."""
    capture = git_ops.git_capture

    def read_only(cmd, **kwargs):
        if cmd[1:2] in (["reset"], ["clean"], ["checkout"]):
            pytest.fail(f"destructive step reached: {cmd}")
        return capture(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "git_capture", read_only)
    monkeypatch.setattr(git_ops, "_run_git_resilient",
                        lambda cmd, **_kw: pytest.fail(f"destructive step reached: {cmd}"))


def _target_commit(tmp_path, repo, relative, data, *, remove=""):
    """Make a target independently of the live checkout and index, even for file/directory conflicts."""
    index = tmp_path / "target-index"
    index_before = (repo / ".git" / "index").read_bytes()

    def scratch(*args, data=None):
        done = subprocess.run(["git", "-C", str(repo), *args], input=data, capture_output=True,
                              env={**os.environ, "GIT_INDEX_FILE": str(index)})
        assert done.returncode == 0, done.stderr
        return done.stdout.decode().strip()

    scratch("read-tree", "HEAD")
    if remove:
        scratch("update-index", "--force-remove", "--", remove)
    blob = scratch("hash-object", "-w", "--stdin", data=data)
    scratch("update-index", "--add", "--cacheinfo", f"100644,{blob},{relative}")
    sha = scratch("commit-tree", scratch("write-tree"), "-p", "HEAD", "-m", "official")
    assert (repo / ".git" / "index").read_bytes() == index_before
    return sha


def _arm_replace(monkeypatch, branch, target):
    """A Replace or branch switch: ``checkout_and_reset`` moves to the armed target SHA."""
    from supervisor import git_ops_reset, update_merge

    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: (
        "valid", {"phase": "applying_replace", "target_sha": target, "pre_update_branch": branch}))
    monkeypatch.setattr(git_ops._update_source, "official_ref_has_constitution", lambda *_a, **_k: True)
    monkeypatch.setattr(git_ops_reset, "_target_lacks_store", lambda _sha: False)
    git_ops._write_update_intent({"branch": branch, "target_sha": target})


@pytest.mark.parametrize("case", ["tracked-lf", "tracked-crlf", "untracked-nested", "nested-negation"])
def test_restart_refuses_before_resetting_when_the_rules_hiding_an_ignored_file_would_be_lost(
    monkeypatch, tmp_path, case,
):
    """Preserve the ignored draft and the ordinary notes, including the owner's uncommitted rules."""
    eol = b"\r\n" if case == "tracked-crlf" else b"\n"
    rules = (b"private" if case == "nested-negation" else b"*.log") + eol
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, rules)
    if case == "nested-negation":
        _owner_file(repo, "d/e/.gitignore", b"# tracked before the edit\n")
        _git(repo, "add", "d/e/.gitignore").check_returncode()
        _git(repo, "commit", "-qm", "tracked nested rule").check_returncode()
        (repo / "d/e/.gitignore").write_bytes(b"private\n")
        _owner_file(repo, "d/.gitignore", b"!private\n")
        kept = "d/e/private"
    elif case == "untracked-nested":
        rule = _owner_file(repo, "личное/.gitignore", "черновик.txt\r\n".encode())
        assert _git(repo, "check-ignore", "-q", "--", rule).returncode == 1  # clean would take the rule itself
        kept = "личное/черновик.txt"
    else:
        (repo / ".gitignore").write_bytes(rules + "личное/".encode() + eol)
        kept = "личное/черновик.txt"
    _owner_file(repo, kept, b"owner's private\x00\n")
    _owner_file(repo, "заметки.md", b"ordinary untracked notes\n")
    assert _git(repo, "check-ignore", "-q", "--", kept).returncode == 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)


def test_restart_refuses_before_reset_hard_when_a_directory_replaced_a_tracked_file(monkeypatch, tmp_path):
    """``reset --hard HEAD`` would restore ``config`` by removing the ``config/`` directory the tracked rule hides."""
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"config/\n__pycache__/\n")
    (repo / "config").unlink()  # an unstaged deletion: the index still holds ``config``
    for name, data in (("config/draft", b"owner's draft\n"), ("__pycache__/notes.cpython-312.pyc", b"code\n")):
        _owner_file(repo, name, data)
    assert _git(repo, "status", "--porcelain", "--untracked-files=all", "-z").stdout == " D config\0"
    assert _git(repo, "check-ignore", "-q", "--", "config/draft").returncode == 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    _assert_ignored_checkout_refusal(ok, message, "config/draft", repo, tmp_path, before)


@pytest.mark.parametrize("nested_survives", [False, True], ids=["rule-removed", "rule-retained"])
def test_restart_projects_rule_files_that_survive_its_first_clean(tmp_path, monkeypatch, nested_survives):
    rules = b"secret\nd/.gitignore\n" + (b"d/e/.gitignore\n" if nested_survives else b"")
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, rules)
    _owner_file(repo, "d/e/keep.txt", b"tracked\n")
    _git(repo, "add", "d/e/keep.txt").check_returncode()
    _git(repo, "commit", "-qm", "keep nested directory").check_returncode()
    _owner_file(repo, ".gitignore", b"secret\n")
    _owner_file(repo, "d/.gitignore", b"!secret\n")
    _owner_file(repo, "d/e/.gitignore", b"secret\n")
    kept = _owner_file(repo, "d/e/secret", b"owner bytes\x00\r\n")
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    assert _git(repo, "check-ignore", "-q", "d/e/.gitignore").returncode == 1
    before = _regular_files_under(repo, skip=()), _git_state(repo)
    if not nested_survives:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    if nested_survives:
        assert ok, message
        assert (repo / kept).read_bytes() == b"owner bytes\x00\r\n"
        assert _git(repo, "check-ignore", "-q", kept).returncode == 0
        assert (repo / "d/e/.gitignore").exists()
    else:
        _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)


@pytest.mark.parametrize("cascade", [False, True], ids=["final-clean", "reopen-after-final-clean"])
@pytest.mark.parametrize("stays", [False, True], ids=["rule-lost", "rule-survives"])
def test_replace_checks_rules_after_the_final_clean(tmp_path, monkeypatch, cascade, stays):
    # In the cascade, losing the configured excludes file exposes a second rule,
    # then a later clean removes that rule and exposes the draft itself.
    rules = b"rules/excludes\n" if cascade else b"d/.gitignore\n"
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, rules)
    _owner_file(repo, "d/anchor", b"keep this directory tracked\n")
    _git(repo, "add", "d/anchor").check_returncode()
    _git(repo, "commit", "-qm", "tracked directory").check_returncode()
    target = _target_commit(tmp_path, repo, ".gitignore", (rules if stays else b"") + b"# official\n")
    _owner_file(repo, ".gitignore", b"!d/.gitignore\n" if cascade else b"# local\n")
    if cascade:
        _owner_file(repo, "rules/excludes", b"d/.gitignore\n")
        _git(repo, "config", "core.excludesFile", "rules/excludes").check_returncode()
    _owner_file(repo, "d/.gitignore", b"private.txt\n")
    kept = _owner_file(repo, "d/private.txt", b"private bytes\x00\r\n")
    assert _git(repo, "check-ignore", "-q", "d/.gitignore").returncode == 1
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    _arm_replace(monkeypatch, branch, target)
    if not stays:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="ui_update_apply", unsynced_policy="rescue_and_reset")

    if stays:
        assert ok and _git(repo, "rev-parse", "HEAD").stdout.strip() == target, message
        assert _git(repo, "check-ignore", "-q", kept).returncode == 0
        assert (repo / kept).read_bytes() == b"private bytes\x00\r\n"
        assert not any(path.name == "private.txt" for path in _rescue_files(tmp_path))
    else:
        _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)
        # Confirm Git's order independently, on the same disposable fixture.
        for ref in ("HEAD", target):
            _git(repo, "reset", "--hard", ref).check_returncode()
            _git(repo, "clean", "-fd").check_returncode()
        assert _git(repo, "check-ignore", "-q", kept).returncode == (0 if cascade else 1)
        if cascade:
            _git(repo, "clean", "-fd").check_returncode()
            assert _git(repo, "check-ignore", "-q", kept).returncode == 1


@pytest.mark.parametrize("case", ["only-local-rule", "head-rule-only", "live-parent-rule"])
def test_before_stash_uses_current_rules_for_untracked_cleanup(tmp_path, monkeypatch, case):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    head_rule = case != "only-local-rule"
    live_rule = case == "live-parent-rule"
    rules = b"d/.gitignore\n" + (b"d/private.txt\n" if head_rule else b"")
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, rules)
    _owner_file(repo, "d/anchor", b"keep this directory tracked\n")
    _git(repo, "add", "d/anchor").check_returncode()
    _git(repo, "commit", "-qm", "tracked directory").check_returncode()
    _owner_file(repo, ".gitignore", b"# local\n" + (b"d/private.txt\n" if live_rule else b""))
    rule = _owner_file(repo, "d/.gitignore", b"private.txt\n")
    kept = _owner_file(repo, "d/private.txt", b"private bytes\x00\r\n")
    assert _git(repo, "check-ignore", "-q", rule).returncode == 1
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))

    assert ignored_transition_refusal() == ""  # Ordinary reset before clean would keep this rule.
    reason = ignored_transition_refusal(before_stash=True)
    assert (reason == "") if live_rule else (kept in reason), reason
    assert (_regular_files_under(repo, skip=()), _git_state(repo)) == before

    # A failed push can leave this boundary visible, even when a completed push restores an excluding HEAD.
    removed = tmp_path / "removed-rule"
    (repo / rule).rename(removed)
    assert _git(repo, "check-ignore", "-q", kept).returncode == int(not live_rule)
    removed.rename(repo / rule)
    _git(repo, "stash", "push", "-qu").check_returncode()
    assert not (repo / rule).exists()
    assert _git(repo, "check-ignore", "-q", kept).returncode == int(not head_rule)
    assert (repo / kept).read_bytes() == b"private bytes\x00\r\n"


@pytest.mark.parametrize("bit", ["assume-unchanged", "skip-worktree"])
def test_restart_checks_ignored_directory_at_a_clean_flagged_index_entry(monkeypatch, tmp_path, bit):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"config/\n")
    _git(repo, "update-index", "--" + bit, "config").check_returncode()
    (repo / "config").unlink()
    kept = _owner_file(repo, "config/draft", b"private\x00\r\n")
    assert _git(repo, "ls-files", "--others", "--ignored", "--exclude-standard", "-z").stdout == kept + "\0"
    assert not _git(repo, "status", "--porcelain", "-uall").stdout
    assert not _git(repo, "diff", "--name-only", "--diff-filter=D", "HEAD", "--").stdout
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    if bit == "assume-unchanged":
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    if bit == "assume-unchanged":
        _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)
    else:
        assert ok and (repo / kept).read_bytes() == b"private\x00\r\n", message
        assert not _rescue_files(tmp_path)


@pytest.mark.parametrize("staged_removal", [False, True], ids=["private-excluded-locally", "capture-collision"])
def test_rescue_and_block_checks_capture_without_projecting_a_checkout(monkeypatch, tmp_path, staged_removal):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    private = "config" if staged_removal else "private.txt"
    if staged_removal:
        _git(repo, "rm", "--cached", "config").check_returncode()
    (repo / ".gitignore").write_bytes(b"*.log\n" + private.encode() + b"\n")
    _owner_file(repo, private, b"private bytes that must stay outside Git\n")
    _owner_file(repo, "notes.md", b"recoverable ordinary notes\n")
    assert _git(repo, "check-ignore", "-q", "--", private).returncode == 0
    oid = _git(repo, "hash-object", private).stdout.strip()
    assert len(oid) == 40 and _git(repo, "cat-file", "-e", oid).returncode != 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_block")

    if staged_removal:
        _assert_ignored_checkout_refusal(ok, message, private, repo, tmp_path, before)
    else:
        assert not ok and "Rescue saved to" in message, message
        [copy] = (tmp_path / "data" / "archive" / "rescue").glob("*/untracked")
        assert {path.name for path in copy.iterdir()} == {"notes.md"}
        assert (copy / "notes.md").read_bytes() == (repo / "notes.md").read_bytes()
        assert (_regular_files_under(repo, skip=()), _git_state(repo)) == before
    assert _git(repo, "cat-file", "-e", oid).returncode != 0


@pytest.mark.parametrize("nested", [False, True], ids=["root-comment", "nested-star-rule"])
def test_restart_rescues_around_rules_that_keep_their_ignored_files_hidden(monkeypatch, tmp_path, nested):
    """A comment in ``.gitignore`` and a rule for an absent path threaten nothing, with or without a nested ``*`` rule."""
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b".venv/\n")
    (repo / ".gitignore").write_bytes(b".venv/\n# owner's note\nabsent/\n")
    rescued = {"заметки.md": b"untracked notes\n", "other/заметки.md": b"same basename, different bytes\r\n"}
    kept = [(".venv/lib.py", b"ignored library\n")]
    if nested:  # ``*`` hides the rule file itself and everything beside it
        kept += [("dir/.gitignore", b"*\n"), ("dir/private.txt", b"owner's private\n")]
    for name, data in [*kept, *rescued.items()]:
        _owner_file(repo, name, data)
    for name, _ in kept:
        assert _git(repo, "check-ignore", "-q", "--", name).returncode == 0
    originals = _regular_files_under(repo, skip=())

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    assert ok, message
    remaining = _regular_files_under(repo, skip=())
    assert all(remaining[os.fsencode(name)] == originals[os.fsencode(name)] for name, _ in kept)
    assert all(not (repo / name).exists() for name in rescued)
    [copy] = (tmp_path / "data" / "archive" / "rescue").glob("*/untracked")
    assert _regular_files_under(copy, skip=()) == {os.fsencode(name): originals[os.fsencode(name)] for name in rescued}


_RULES = b"root/*\n!root/sub/\nroot/sub/another\n"  # one leaf re-included, its sibling left ignored


@pytest.mark.parametrize(("rules", "kept", "target", "refused", "excluded"), [
    pytest.param(b"private.txt\n", ["private.txt"], (".gitignore", b"*.log\n"), True, False, id="target-drops-the-rule"),
    pytest.param(b"private.txt\n", ["private.txt"], (".gitignore", b"*.log\n"), False, True,
                 id="info-exclude-keeps-it-ignored"),
    pytest.param(b"*.tmp\n", ["clash.tmp"], ("clash.tmp", b"official\n"), True, False, id="target-tracks-the-ignored-file"),
    pytest.param(b"*.tmp\n", ["clash.tmp"], ("clash.tmp/a.txt", b"official\n"), True, False, id="file-becomes-directory"),
    pytest.param(b"clash/\n", ["clash/a.txt"], ("clash", b"official\n"), True, False, id="directory-becomes-file"),
    pytest.param(b"root/\n", ["root/sub/x", "root/sub/another"], (".gitignore", _RULES), True, False,
                 id="exception-among-ignored-leaves"),
])
def test_target_checkout_takes_no_ignored_file(tmp_path, monkeypatch, rules, kept, target, refused, excluded):
    """Replace and a branch switch refuse before the tree when the target would overwrite or unignore a file."""
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, rules)
    for name in kept:
        _owner_file(repo, name, b"owner's " + name.encode() + b"\n")
        assert _git(repo, "check-ignore", "-q", "--", name).returncode == 0
    if excluded:
        (repo / ".git" / "info" / "exclude").write_text("private.txt\n", encoding="utf-8")
    assert _git(repo, "status", "--porcelain").stdout.strip() == ""  # ignored files leave Git's view clean
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    sha = _target_commit(tmp_path, repo, *target)
    _arm_replace(monkeypatch, branch, sha)
    if refused:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="ui_update_apply", unsynced_policy="rescue_and_reset")

    if refused:
        _assert_ignored_checkout_refusal(ok, message, kept[0], repo, tmp_path, before)
    else:
        assert ok and _git(repo, "rev-parse", "HEAD").stdout.strip() == sha, message
        after = _regular_files_under(repo, skip=())
        assert all(after[os.fsencode(name)] == before[0][os.fsencode(name)] for name in kept)
        assert not _rescue_files(tmp_path)


def test_target_checkout_allows_a_case_only_tracked_rename(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _owner_file(repo, "foo.txt", b"same bytes\n")
    _git(repo, "add", "foo.txt").check_returncode()
    _git(repo, "commit", "-qm", "tracked before rename").check_returncode()
    folded = (repo / "FOO.txt").exists()
    sha = _target_commit(tmp_path, repo, "FOO.txt", (repo / "foo.txt").read_bytes(), remove="foo.txt")
    _arm_replace(monkeypatch, branch, sha)

    ok, message = git_ops.checkout_and_reset(branch, reason="ui_update_apply", unsynced_policy="rescue_and_reset")

    assert ok and _git(repo, "rev-parse", "HEAD").stdout.strip() == sha, message
    tracked = _git(repo, "ls-files", "-z").stdout.split("\0")
    assert "FOO.txt" in tracked and "foo.txt" not in tracked
    files = _regular_files_under(repo, skip=())
    matches = {name: info[0] for name, info in files.items() if name.lower() == b"foo.txt"}
    if folded:
        assert list(matches.values()) == [b"same bytes\n"]
    else:
        assert matches == {b"FOO.txt": b"same bytes\n"}


@pytest.mark.parametrize("case", ["staged-deletion", "tracked-again-in-target", "narrowed-rules", "hidden-modified-blob",
                                "hidden-blocking-ancestor"])
def test_restore_refuses_before_its_reset_when_an_ignored_file_would_be_lost(tmp_path, monkeypatch, case):
    """Restore runs one ``reset --hard`` and the forced clean of the next start follows it: a file the target
    writes or a rule the target drops refuses first."""
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch, {
        "narrowed-rules": b"*.log\n", "hidden-modified-blob": b"config/\n",
    }.get(case, b"*.tmp\n"))
    if case == "staged-deletion":
        assert _git(repo, "rm", "--cached", "config").returncode == 0
        (repo / ".gitignore").write_bytes(b"*.tmp\nconfig\n")
        kept, target = "config", "HEAD"
    elif case == "narrowed-rules":
        (repo / ".gitignore").write_bytes(b"*.log\nprivate.txt\n")
        assert _git(repo, "commit", "-qam", "rule").returncode == 0
        kept, target = "private.txt", "HEAD~1"
    elif case == "hidden-modified-blob":
        target = _target_commit(tmp_path, repo, "config", b"different tracked config\n")
        assert _git(repo, "diff-tree", "-r", "--no-commit-id", "--name-status", "HEAD", target).stdout == "M\tconfig\n"
        _git(repo, "update-index", "--assume-unchanged", "config").check_returncode()
        (repo / "config").unlink()
        assert not _git(repo, "diff", "--name-only", "--diff-filter=D", "HEAD", "--").stdout
        kept = "config/draft"
    elif case == "hidden-blocking-ancestor":
        _owner_file(repo, "d/config", b"tracked config\n")
        _owner_file(repo, ".gitignore", b"/d\n")
        _git(repo, "add", "-f", ".gitignore", "d/config").check_returncode()
        _git(repo, "commit", "-qm", "track a leaf under an ignored name").check_returncode()
        target = _target_commit(tmp_path, repo, "d/config", b"updated config\n")
        assert _git(repo, "diff-tree", "-r", "--no-commit-id", "--name-status", "HEAD", target).stdout == "M\td/config\n"
        _git(repo, "update-index", "--assume-unchanged", "d/config").check_returncode()
        (repo / "d/config").unlink()
        (repo / "d").rmdir()
        assert not _git(repo, "diff", "--name-only", "--diff-filter=D", "HEAD", "--").stdout
        kept = "d"
    else:
        _owner_file(repo, "clash.tmp", b"official\n")
        for args in (("add", "-f", "clash.tmp"), ("commit", "-qm", "tracked"), ("rm", "--cached", "clash.tmp"),
                     ("commit", "-qm", "untracked")):  # HEAD no longer tracks what the target still tracks
            assert _git(repo, *args).returncode == 0
        kept, target = "clash.tmp", "HEAD~1"
    kept = _owner_file(repo, kept, b"owner's file\n")
    target = _git(repo, "rev-parse", target).stdout.strip()  # fixed before the reset could move HEAD
    # check-ignore alone skips a name that is also the prefix of an indexed path.
    assert _git(repo, "check-ignore", "--no-index", "-q", "--", kept).returncode == 0
    assert kept in _git(repo, "ls-files", "--others", "--ignored", "--exclude-standard", "-z").stdout.split("\0")
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.rollback_to_version(target, reason="test")

    _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)


def test_restore_to_a_target_that_keeps_the_rules_leaves_an_ignored_file_closed(tmp_path, monkeypatch):
    """Restore lands; the forced clean of the next start neither rescues nor removes an ignored file whose rule stays."""
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    log = _owner_file(repo, "local/notes.log", b"owner's log\n")
    log_before = _regular_files_under(repo, skip=())[os.fsencode(log)]
    (repo / "f.txt").write_bytes(b"after the rules\n")
    assert _git(repo, "commit", "-qam", "local").returncode == 0
    target = _git(repo, "rev-parse", "HEAD~1").stdout.strip()

    ok, message = git_ops.rollback_to_version(target, reason="test")

    assert ok and _git(repo, "rev-parse", "HEAD").stdout.strip() == target, message
    snapshots = _rescue_files(tmp_path)  # Restore's own snapshot of a clean tree
    ok, message = git_ops.checkout_and_reset(branch, reason="bootstrap", unsynced_policy="rescue_and_reset")
    assert ok and _rescue_files(tmp_path) == snapshots, message
    assert _regular_files_under(repo, skip=())[os.fsencode(log)] == log_before
    assert not any(path.name == "notes.log" for path in snapshots)


@pytest.mark.parametrize("bit", ["assume-unchanged", "skip-worktree"])
@pytest.mark.parametrize("danger", [False, True], ids=["comment-only", "hides-a-draft"])
def test_restart_checks_hidden_rules_even_when_porcelain_is_clean(tmp_path, monkeypatch, bit, danger):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"*.log\n")
    _git(repo, "update-index", "--" + bit, ".gitignore").check_returncode()
    name = "private.txt" if danger else "private.log"
    (repo / ".gitignore").write_bytes(b"*.log\n" + (b"private.txt\n" if danger else b"# comment\n"))
    private = repo / _owner_file(repo, name, b"owner bytes\x00\r\n")
    assert not _git(repo, "status", "--porcelain").stdout
    assert _git(repo, "check-ignore", "-q", name).returncode == 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    refused = danger and bit == "assume-unchanged"
    if refused:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    if refused:
        _assert_ignored_checkout_refusal(ok, message, name, repo, tmp_path, before)
    else:
        assert ok, message
        assert private.read_bytes() == b"owner bytes\x00\r\n"
        assert _git(repo, "check-ignore", "-q", name).returncode == 0
        assert not _rescue_files(tmp_path)


@pytest.mark.parametrize("retained_rule", [False, True], ids=["hidden-rule-removed", "hidden-comment-only"])
def test_visible_root_edit_does_not_mask_retained_skip_worktree_rule(tmp_path, monkeypatch, retained_rule):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    name = "d/.gitignore"
    _owner_file(repo, name, b"private.txt\n")
    _git(repo, "add", name).check_returncode()
    _git(repo, "commit", "-qm", "track a nested rule").check_returncode()
    _git(repo, "update-index", "--skip-worktree", name).check_returncode()
    on_disk = (b"private.txt\n" if retained_rule else b"") + b"# retained local rule bytes\n"
    _owner_file(repo, name, on_disk)
    _owner_file(repo, ".gitignore", b"*.log\nd/private.txt\n")
    kept = _owner_file(repo, "d/private.txt", b"private bytes\x00\r\n")
    assert _git(repo, "status", "--porcelain", "-uall").stdout == " M .gitignore\n"
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    if not retained_rule:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    if retained_rule:
        assert ok, message
        assert (repo / name).read_bytes() == on_disk
        assert _git(repo, "check-ignore", "-q", kept).returncode == 0
        assert (repo / kept).read_bytes() == b"private bytes\x00\r\n"
        assert not any(path.name == "private.txt" for path in _rescue_files(tmp_path))
    else:
        _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)


@pytest.mark.parametrize("location", ["alias", "dotdot", "absolute", "directory-link"],
                         ids=["case-alias", "dotdot", "absolute", "directory-link"])
def test_target_matches_the_effective_in_tree_excludes_file(tmp_path, monkeypatch, location):
    from supervisor.git_ops_rescue import ignored_transition_refusal
    from supervisor.update_merge_plan import _rule_choice_slots

    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    (repo / "sub").mkdir()
    linked = location == "directory-link"
    if linked:
        if os.name != "posix":
            pytest.skip("native directory symlink fixture")
        (repo / "link").symlink_to("sub", target_is_directory=True)
        _git(repo, "config", "core.symlinks", "true").check_returncode()
        _git(repo, "add", "link").check_returncode()
    rule = _owner_file(repo, "sub/Rules.txt" if linked else "Rules.txt", b"private.txt\n")
    _git(repo, "add", rule).check_returncode()
    if location == "dotdot":
        _owner_file(repo, "sub/anchor", b"keeps the traversal directory in both trees\n")
        _git(repo, "add", "sub/anchor").check_returncode()
    _git(repo, "commit", "-qm", "tracked exclusions").check_returncode()
    address = {"alias": "rules.txt", "dotdot": "sub/../Rules.txt", "absolute": str(repo / "Rules.txt"),
               "directory-link": "link/Rules.txt"}[location]
    if location == "alias" and not (repo / address).exists():
        pytest.skip("this volume has distinct directory entries for the two spellings")
    _git(repo, "config", "core.excludesFile", address).check_returncode()
    private = repo / _owner_file(repo, "private.txt", b"owner's private\x00\r\n")
    assert _git(repo, "check-ignore", "-q", private.name).returncode == 0
    safe = _target_commit(tmp_path, repo, "f.txt" if linked else rule, b"private.txt\n# new comment\n")
    unsafe = _target_commit(tmp_path, repo, rule, b"unrelated.txt\n")

    selected = os.fsencode(address if linked else rule)
    assert _rule_choice_slots([selected, b"other.txt"]) == ({selected: 0}, [])
    assert ignored_transition_refusal(safe, local_dirty=False) == ""
    assert (address if linked else "private.txt") in ignored_transition_refusal(unsafe, local_dirty=False)
    assert private.read_bytes() == b"owner's private\x00\r\n"


@pytest.mark.skipif(os.name != "posix", reason="native directory symlinks")
@pytest.mark.parametrize("case", ["target-retarget", "local-retarget", "outside-hop", "unrelated-code", "no-draft"])
def test_checkout_checks_intermediate_links_in_the_excludes_address(tmp_path, monkeypatch, case):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _git(repo, "config", "core.symlinks", "true").check_returncode()
    outside = case == "outside-hop"
    source_root = tmp_path / "outside" if outside else repo
    top, middle = source_root / "top", repo / "middle"
    rule_names = ["one/source", "two/source"]
    kept = "d/sub/f/draft.local"
    _owner_file(source_root, rule_names[0], b"draft.local\n")
    _owner_file(source_root, rule_names[1], b"# no draft exclusion here\n")
    top.symlink_to(middle if outside else "middle", target_is_directory=True)

    def retarget(folder):
        middle.unlink(missing_ok=True)
        middle.symlink_to(source_root / folder if outside else folder, target_is_directory=True)

    local = case == "local-retarget"
    retarget("two" if local else "one")
    _git(repo, "add", "-f", "middle", *([] if outside else ["top", *rule_names])).check_returncode()
    _git(repo, "commit", "-qm", "track excludes address").check_returncode()
    address = str(top / "source") if outside else "top/source"
    _git(repo, "config", "core.excludesFile", address).check_returncode()
    target = branch if local else "next-rules"
    if local:
        retarget("one")  # A HEAD reset, rather than the target diff, will change this link.
    else:
        _git(repo, "checkout", "-qb", target).check_returncode()
        if case == "unrelated-code":
            _owner_file(repo, "f.txt", b"unrelated code change\n")
        else:
            retarget("two")
        _git(repo, "commit", "-qam", "prepare target").check_returncode()
        _git(repo, "checkout", "-q", branch).check_returncode()
    payload = b"owner bytes\x00\r\n"
    if case != "no-draft":
        _owner_file(repo, kept, payload)
        assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    assert bool(_git(repo, "status", "--porcelain", "-uall").stdout) == local
    before = (_regular_files_under(repo, skip=()), _git_state(repo))
    at_risk = case in ("target-retarget", "local-retarget", "outside-hop")
    if at_risk:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(target, reason="restart", unsynced_policy="rescue_and_reset")

    if at_risk:
        _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)
        assert "middle" in message
        assert middle.readlink() == (source_root / "one" if outside else pathlib.Path("one"))
    else:
        assert ok and _git(repo, "symbolic-ref", "--short", "HEAD").stdout.strip() == target, message
        assert not _rescue_files(tmp_path)
        if case == "unrelated-code":
            assert (repo / kept).read_bytes() == payload and (repo / "f.txt").read_bytes() == b"unrelated code change\n"
        else:
            assert middle.readlink() == pathlib.Path("two")


@pytest.mark.skipif(os.name != "posix", reason="POSIX requires traversal of sub in sub/../Rules.txt")
def test_restart_refuses_when_clean_would_remove_an_exclude_traversal_directory(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _owner_file(repo, "Rules.txt", b"private.txt\n")
    _git(repo, "add", "Rules.txt").check_returncode()
    _git(repo, "commit", "-qm", "track rules file").check_returncode()
    _owner_file(repo, "sub/notes.txt", b"ordinary file\n")
    _git(repo, "config", "core.excludesFile", "sub/../Rules.txt").check_returncode()
    kept = _owner_file(repo, "private.txt", b"owner bytes\n")
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    assert "Would remove sub/" in _git(repo, "clean", "-nd").stdout
    before = _regular_files_under(repo, skip=()), _git_state(repo)
    _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    _assert_ignored_checkout_refusal(ok, message, "sub/../Rules.txt", repo, tmp_path, before)


def test_configured_excludes_path_does_not_resolve_to_its_blocking_prefix(tmp_path, monkeypatch):
    from supervisor.git_ops_rescue import _transition_git, _transition_rule_file

    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    _owner_file(repo, "sub", b"this regular file is not the configured rules file\n")
    _git(repo, "config", "core.excludesFile", "sub/ignore").check_returncode()
    git, env = _transition_git(repo)

    assert _transition_rule_file(git, repo, env, "core.excludesFile", "ignore") == (
        repo.resolve() / "sub" / "ignore", b"sub/ignore",
    )


def test_replace_cannot_count_a_surviving_exclude_below_an_incoming_file(tmp_path, monkeypatch):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"rules/ignore\n")
    target = _target_commit(tmp_path, repo, "rules", b"official file\n")
    _owner_file(repo, ".gitignore", b"# the configured excludes file is currently visible\n")
    _owner_file(repo, "rules/ignore", b"private.txt\n")
    _git(repo, "config", "core.excludesFile", "rules/ignore").check_returncode()
    kept = _owner_file(repo, "private.txt", b"owner bytes\n")
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    assert _git(repo, "check-ignore", "-q", "rules/ignore").returncode == 1
    before = _regular_files_under(repo, skip=()), _git_state(repo)
    _arm_replace(monkeypatch, branch, target)
    _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="ui_update_apply", unsynced_policy="rescue_and_reset")

    _assert_ignored_checkout_refusal(ok, message, kept, repo, tmp_path, before)


@pytest.mark.parametrize("converted", [False, True], ids=["unrelated-attributes", "converted-rule"])
def test_target_projects_effective_attributes_without_requiring_check_attr_source(tmp_path, monkeypatch, converted):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"private.txt\n")
    _git(repo, "checkout", "-qb", "converted-rules").check_returncode()
    relative = ".gitignore" if converted else "unrelated.txt"
    _owner_file(repo, ".gitattributes", relative.encode() + b" working-tree-encoding=UTF-16LE\n")
    # Add the rule exactly as Git would see it on a real checkout.
    rule = "private.txt\n# safe text if it were encoded as UTF-8\n"
    _owner_file(repo, ".gitignore", rule.encode("utf-16-le" if converted else "utf-8"))
    _git(repo, "add", ".gitignore", ".gitattributes").check_returncode()
    _git(repo, "commit", "-qm", "rule checkout representation").check_returncode()
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", branch).check_returncode()
    _owner_file(repo, "private.txt", b"private\n")
    assert _git(repo, "check-ignore", "-q", "private.txt").returncode == 0
    after_checkout = _git(repo, "checkout", "-q", "converted-rules")
    after_checkout.check_returncode()
    assert _git(repo, "check-ignore", "-q", "private.txt").returncode == int(converted)
    _git(repo, "checkout", "-q", branch).check_returncode()
    real_git = git_ops._run_git_process_bounded

    def old_git(argv, **kwargs):
        assert not any(arg.startswith("--source=") for arg in argv), argv
        return real_git(argv, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", old_git)
    reason = ignored_transition_refusal(target, local_dirty=False)
    assert ("working-tree-encoding" in reason) if converted else reason == "", reason


@pytest.mark.parametrize("converted", [True, False], ids=["live-ident", "unrelated-ident"])
def test_restore_keeps_relative_core_attributes_file_bound_to_the_checkout(tmp_path, monkeypatch, converted):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, b"private.txt\n")
    name = ".gitignore" if converted else "unrelated.txt"
    _owner_file(repo, "rules.attr", name.encode() + b" ident\n")
    _git(repo, "add", "rules.attr").check_returncode()
    _git(repo, "commit", "-qm", "custom attribute source").check_returncode()
    _git(repo, "config", "core.attributesFile", "rules.attr").check_returncode()
    target = _target_commit(tmp_path, repo, ".gitignore", b"$Id$\n")
    _owner_file(repo, ".gitignore", b"$Id$\n# local comment\n")
    private = _owner_file(repo, "$Id$", b"owner bytes\x00\r\n")
    assert _git(repo, "check-ignore", "-q", "--", private).returncode == 0
    before = _regular_files_under(repo, skip=()), _git_state(repo)

    reason = ignored_transition_refusal(target, via_head=False)
    assert ("ident" in reason and ".gitignore" in reason) if converted else reason == "", reason
    assert (_regular_files_under(repo, skip=()), _git_state(repo)) == before

    # Real checkout representation differs from the raw target blob only in
    # the first case; both resets here run on disposable fixtures.
    _git(repo, "reset", "--hard", target).check_returncode()
    assert _git(repo, "check-ignore", "-q", "--", private).returncode == int(converted)
    assert (repo / private).read_bytes() == b"owner bytes\x00\r\n"


@pytest.mark.skipif(os.name != "posix", reason="owner read-bit fixture")
def test_unreadable_exclude_makes_status_and_capture_inventory_unknown(tmp_path, monkeypatch):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    if os.geteuid() == 0:
        pytest.skip("root can read mode 000")
    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch)
    exclude = repo / ".git" / "info" / "exclude"
    exclude.write_bytes(b"private.txt\n")
    _owner_file(repo, "private.txt", b"private\n")
    assert _git(repo, "check-ignore", "-q", "private.txt").returncode == 0
    exclude.chmod(0)
    try:
        rc, _, error = git_ops.git_capture(["git", "status", "--porcelain"])
        assert rc and "exclude" in error, (rc, error)
        assert "exclude" in ignored_transition_refusal(None)
        status = git_ops._copy_untracked_for_rescue(tmp_path / "save")
        assert "exclude" in status["error"] and not status["copied_files"]
        assert not (tmp_path / "save").exists()
    finally:
        exclude.chmod(0o644)


@pytest.mark.parametrize("conflict_trees", [False, True], ids=["landed-tree", "conflicted-side"])
def test_stash_untracked_rules_alone_can_expose_a_file_before_failed_apply_cleanup(tmp_path, monkeypatch, conflict_trees):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"secret\n")
    _owner_file(repo, "d/e/.gitignore", b"secret\n")
    _owner_file(repo, "d/e/f/.gitignore", b"# before\n")
    _git(repo, "add", "d").check_returncode()
    _git(repo, "commit", "-qm", "rules from original head").check_returncode()
    _git(repo, "checkout", "-qb", "incoming-rules").check_returncode()
    _owner_file(repo, "d/e/.gitignore", b"# implicit inheritance\n")
    _owner_file(repo, "f.txt", b"their edit\n")
    _git(repo, "commit", "-qam", "new checkout rules").check_returncode()
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    alternative = _git(repo, "rev-parse", "HEAD^{tree}").stdout.strip()
    _git(repo, "checkout", "-q", branch).check_returncode()
    name = _owner_file(repo, "d/e/f/secret", b"private\x00\r\n")
    _owner_file(repo, "d/.gitignore", b"!secret\n")
    _owner_file(repo, "d/e/f/.gitignore", b"secret\n")
    _owner_file(repo, "f.txt", b"our edit\n")
    assert _git(repo, "check-ignore", "-q", name).returncode == 0
    _git(repo, "stash", "push", "-qu").check_returncode()
    stash = _git(repo, "rev-parse", "stash@{0}").stdout.strip()
    assert ignored_transition_refusal("HEAD", local_dirty=False, stash_sha=stash) == ""
    kwargs = {"conflict_trees": (alternative,)} if conflict_trees else {}
    assert name in ignored_transition_refusal("HEAD" if conflict_trees else target, local_dirty=False,
                                              stash_sha=stash, **kwargs)
    assert _git(repo, "checkout", "-q", "incoming-rules").returncode == 0
    assert _git(repo, "stash", "apply", stash).returncode != 0
    assert (repo / "d/.gitignore").read_bytes() == b"!secret\n"
    _git(repo, "reset", "--hard", "HEAD").check_returncode()
    assert _git(repo, "check-ignore", "-q", name).returncode == 1
    assert (repo / name).read_bytes() == b"private\x00\r\n"


@pytest.mark.parametrize("relative", ["cache/file.pyc", "docs/private.txt"], ids=["independent-dir", "rule-ancestor"])
def test_stash_untracked_rule_collision_is_scoped_to_ignored_paths(tmp_path, monkeypatch, relative):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, b"*.pyc\nprivate.txt\n")
    rule = _owner_file(repo, "docs/.gitignore", b"# owner's comment\n")
    _git(repo, "stash", "push", "-qu").check_returncode()
    stash = _git(repo, "rev-parse", "stash@{0}").stdout.strip()
    _owner_file(repo, rule, b"# incoming comment\n")
    _git(repo, "add", rule).check_returncode()
    _git(repo, "commit", "-qm", "track incoming rule").check_returncode()
    _owner_file(repo, relative, b"private bytes\x00\r\n")
    assert not _git(repo, "status", "--porcelain", "-uall").stdout

    reason = ignored_transition_refusal("HEAD", via_head=False, local_dirty=False, stash_sha=stash)

    if relative.startswith("docs/"):
        assert rule in reason, reason
    else:
        assert not reason, reason
        assert _git(repo, "stash", "apply", stash).returncode != 0
        assert (repo / rule).read_bytes() == b"# incoming comment\n"
    assert _git(repo, "check-ignore", "-q", relative).returncode == 0
    assert (repo / relative).read_bytes() == b"private bytes\x00\r\n"


@pytest.mark.parametrize(("case", "stash_name", "kept"), [
    pytest.param("third-parent", "draft.local", "draft.local", id="third-parent"),
    pytest.param("tracked", "draft.local", "draft.local", id="tracked-addition"),
    pytest.param("tracked", "draft.local/index", "draft.local", id="tracked-directory-over-file"),
    pytest.param("tracked", "draft.local", "draft.local/index", id="tracked-file-over-directory"),
    pytest.param("modify-delete", "draft.local", "draft.local", id="tracked-edit-after-target-deleted"),
    pytest.param("independent", "other.local", "draft.local", id="independent-tracked-addition"),
])
def test_stash_apply_conflicting_new_file_keeps_the_ignored_bytes(tmp_path, monkeypatch, case, stash_name, kept):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    rules = b"*.log\n" + (b"/draft.local\n" if case != "third-parent" else b"")
    repo, _ = _ignored_rules_repo(tmp_path, monkeypatch, rules)
    if case == "modify-delete":
        _owner_file(repo, stash_name, b"base\n")
        _git(repo, "add", "-f", stash_name).check_returncode()
        _git(repo, "commit", "-qm", "track ignored spelling").check_returncode()
    _owner_file(repo, stash_name, b"saved before the update\n")
    if case != "third-parent":
        _git(repo, "add", "-f", stash_name).check_returncode()
    _git(repo, "stash", "push", "-qu").check_returncode()
    stash = _git(repo, "rev-parse", "stash@{0}").stdout.strip()
    if case == "third-parent":
        _owner_file(repo, ".gitignore", rules + b"/draft.local\n")
        _git(repo, "commit", "-qam", "ignore later drafts").check_returncode()
    elif case == "modify-delete":
        _git(repo, "rm", stash_name).check_returncode()
        _git(repo, "commit", "-qm", "untrack draft on the destination").check_returncode()
    _owner_file(repo, kept, b"new owner work\x00\r\n")
    assert _git(repo, "check-ignore", "-q", kept).returncode == 0
    before = _git_state(repo)

    reason = ignored_transition_refusal("HEAD", via_head=False, local_dirty=False, stash_sha=stash)

    if case in ("tracked", "modify-delete"):
        assert kept in reason and _git_state(repo) == before, reason
    else:
        assert not reason, reason
        result = _git(repo, "stash", "apply", stash)
        if case == "third-parent":
            assert result.returncode != 0  # Git itself did not replace this file.
        else:
            result.check_returncode()
            assert (repo / stash_name).read_bytes() == b"saved before the update\n"
    assert (repo / kept).read_bytes() == b"new owner work\x00\r\n"


@pytest.mark.parametrize("edited_source", [False, True], ids=["independent-edit", "rename-source-edited"])
def test_stash_can_replay_an_edit_from_a_nonrule_path_onto_new_gitignore(tmp_path, monkeypatch, edited_source):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"dir/private.txt\n")
    pattern = b"private.txt\nunused-name-one\nunused-name-two\n"
    _owner_file(repo, "template.txt", pattern)
    _git(repo, "add", "template.txt").check_returncode()
    _git(repo, "commit", "-qm", "add reusable ignore template").check_returncode()
    _git(repo, "checkout", "-qb", "incoming-rules").check_returncode()
    (repo / "dir").mkdir()
    _git(repo, "mv", "template.txt", "dir/.gitignore").check_returncode()
    _owner_file(repo, ".gitignore", b"# dir now has its own rules\n")
    _git(repo, "commit", "-qam", "move rules into dir").check_returncode()
    target = _git(repo, "rev-parse", "HEAD").stdout.strip()
    _git(repo, "checkout", "-q", branch).check_returncode()
    private = _owner_file(repo, "dir/private.txt", b"owner bytes\x00\n")
    assert _git(repo, "check-ignore", "-q", private).returncode == 0
    if edited_source:
        _owner_file(repo, "template.txt", pattern.split(b"\n", 1)[1])
    else:
        _owner_file(repo, "f.txt", b"unrelated change\n")
    _git(repo, "stash", "push", "-qu").check_returncode()
    stash = _git(repo, "rev-parse", "stash@{0}").stdout.strip()

    reason = ignored_transition_refusal(target, local_dirty=False, stash_sha=stash)

    _git(repo, "checkout", "-q", "incoming-rules").check_returncode()
    assert _git(repo, "check-ignore", "-q", private).returncode == 0
    _git(repo, "stash", "apply", stash).check_returncode()
    assert _git(repo, "check-ignore", "-q", private).returncode == int(edited_source)
    assert (repo / private).read_bytes() == b"owner bytes\x00\n"
    assert ("dir/.gitignore" in reason) if edited_source else reason == "", reason


@pytest.mark.parametrize("case", ["ignored", "ordinary", "destination-inside", "destination-root",
                                  "destination-parent", "off-collision-path", "tracked-submodule"])
def test_embedded_checkout_survives_restart_unless_git_would_write_into_it(tmp_path, monkeypatch, case):
    repo, branch = _ignored_rules_repo(tmp_path, monkeypatch, b"tool/\n" if case == "ignored" else b"*.log\n")
    nested_name = "outer/sub" if case in ("destination-parent", "off-collision-path") else "tool"
    nested = repo / nested_name
    nested.mkdir(parents=True)
    _git(nested, "init", "-q").check_returncode()
    _git(nested, "-c", "user.name=fixture", "-c", "user.email=f@example.com", "-c", "commit.gpgsign=false",
         "commit", "--allow-empty", "-qm", "embedded").check_returncode()
    if case == "tracked-submodule":  # An old-form submodule has a real .git directory.
        _owner_file(repo, ".gitmodules", b'[submodule "tool"]\n\tpath = tool\n\turl = ../fixture\n')
        _git(repo, "add", ".gitmodules", "tool").check_returncode()
        assert _git(repo, "ls-files", "--stage", "tool").stdout.startswith("160000 ")
        _git(repo, "commit", "-qm", "register submodule gitlink").check_returncode()
    _owner_file(nested, "draft.txt", b"these bytes are not in either Git index\n")
    _owner_file(repo, "ordinary.txt", b"rescue me\n")
    dangerous = case.startswith("destination-")
    if case in ("destination-parent", "off-collision-path"):
        assert not _git(repo, "ls-files", "--others", "--ignored", "--exclude-standard", "-z").stdout
        assert _git(repo, "ls-files", "--others", "--exclude-standard", "-z", "--", "outer").stdout == "outer/sub/\0"
    targets = {"destination-root": "tool", "destination-inside": "tool/incoming.txt",
               "destination-parent": "outer", "off-collision-path": "elsewhere"}
    if case == "off-collision-path":
        _owner_file(repo, "elsewhere/note.txt", b"regular file eligible for rescue\n")
    target = _target_commit(tmp_path, repo, targets[case], b"replace\n") if case in targets else None
    if target:
        _arm_replace(monkeypatch, branch, target)
    if dangerous:
        _fail_first_tree_command(monkeypatch)

    ok, message = git_ops.checkout_and_reset(branch, reason="restart", unsynced_policy="rescue_and_reset")

    assert ok is not dangerous and (not dangerous or nested_name in message), message
    assert (nested / "draft.txt").read_bytes() == b"these bytes are not in either Git index\n"
    assert not any(path.name == "draft.txt" for path in _rescue_files(tmp_path))
    if case == "off-collision-path":
        assert _git(repo, "rev-parse", "HEAD").stdout.strip() == target


@pytest.mark.skipif(os.name != "posix", reason="native symlink fixture")
def test_ignored_symlink_is_not_an_ignore_rule(tmp_path, monkeypatch):
    from supervisor.git_ops_rescue import ignored_transition_refusal

    repo, _branch = _ignored_rules_repo(tmp_path, monkeypatch, b"node_modules/\n")
    outside = tmp_path / "outside"
    outside.write_bytes(b"!private.txt\n")
    _owner_file(repo, "node_modules/private.txt", b"private\n")
    (repo / "node_modules/.gitignore").symlink_to(outside)
    safe = _target_commit(tmp_path, repo, ".gitignore", b"node_modules/\n# harmless\n")
    unsafe = _target_commit(tmp_path, repo, ".gitignore", b"*.log\n")

    assert ignored_transition_refusal(safe, local_dirty=False) == ""
    assert "node_modules/" in ignored_transition_refusal(unsafe, local_dirty=False)
    assert outside.read_bytes() == b"!private.txt\n"
