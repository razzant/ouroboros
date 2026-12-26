"""Duplicate-commit detection for managed updates (the 2026-12-26 incident class).

Upstream re-landed three locally merged PR commits under different hashes; the
managed merge produced seventeen conflicts from work already applied once. These
tests pin ``detect_duplicate_local_commits``: exact patch-id equivalence between
local-only commits and the target side, merge-commit robustness, the scan cap and
the honest failure modes.
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Dict

import pytest

from supervisor import update_merge_plan as ump


def _run(root: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(root), *args], capture_output=True, text=True, check=True
    )
    return proc.stdout.strip()


def _commit(root: Path, name: str, content: str, message: str) -> str:
    (root / name).write_text(content, encoding="utf-8")
    _run(root, "add", "-A")
    _run(root, "commit", "-m", message)
    return _run(root, "rev-parse", "HEAD")


@pytest.fixture()
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "repo"
    root.mkdir()
    _run(root, "init", "-b", "main")
    _run(root, "config", "user.email", "test@example.com")
    _run(root, "config", "user.name", "Test")
    _commit(root, "common.txt", "base\n", "base commit")
    return root


def _shas(result: Dict) -> list[str]:
    return result["duplicates"]


def test_identical_patches_under_other_hashes_are_duplicates(repo: Path) -> None:
    # Upstream lands u1(u)+u2(v)+u3(w); local main carries identical patches for
    # a.txt and b.txt with DIFFERENT messages and dates — hash-blind equivalence.
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    _commit(repo, "a.txt", "upstream content\n", "upstream a")
    _commit(repo, "b.txt", "upstream b\n", "upstream b")
    target = _commit(repo, "c.txt", "extra upstream work\n", "upstream extra")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "upstream content\n", "local a (different wording)")
    l2 = _commit(repo, "b.txt", "upstream b\n", "local b (different wording)")

    result = ump.detect_duplicate_local_commits(l2, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert result["local_non_merge_count"] == 2
    assert sorted(_shas(result)) == sorted([l1, l2])
    assert result["all_duplicated"] is True


def test_unique_local_commit_breaks_all_duplicated(repo: Path) -> None:
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    _commit(repo, "a.txt", "upstream content\n", "upstream a")
    target = _commit(repo, "c.txt", "extra upstream work\n", "upstream extra")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "upstream content\n", "local a")
    l2 = _commit(repo, "b.txt", "upstream b\n", "local unique b")

    result = ump.detect_duplicate_local_commits(l2, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert result["local_non_merge_count"] == 2
    assert _shas(result) == [l1]
    assert result["all_duplicated"] is False


def test_no_duplicate_without_equivalent_patch(repo: Path) -> None:
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    target = _commit(repo, "a.txt", "upstream content\n", "upstream a")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "local different content\n", "local a")

    result = ump.detect_duplicate_local_commits(l1, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert result["local_non_merge_count"] == 1
    assert _shas(result) == []
    assert result["all_duplicated"] is False


def test_ancestor_head_reports_empty_range(repo: Path) -> None:
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    target = _commit(repo, "a.txt", "upstream content\n", "upstream a")

    result = ump.detect_duplicate_local_commits(base, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert result["local_non_merge_count"] == 0
    assert _shas(result) == []
    assert result["all_duplicated"] is False


def test_distinct_content_stays_invisible(repo: Path) -> None:
    # Exact patch-id equivalence only: a rewritten line is a different patch, so the
    # limit of the probe stays visible instead of being papered over.
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    target = _commit(repo, "a.txt", "upstream content\nextra upstream line\n", "upstream a")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "upstream content\nextra local line\n", "local near-duplicate")

    result = ump.detect_duplicate_local_commits(l1, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert _shas(result) == []


def test_trailing_whitespace_rewrite_observed_as_equivalent(repo: Path) -> None:
    # Observation on this install's Git: a trailing-whitespace-only rewrite still
    # compares equal under ``git cherry``'s patch-id. Pinned as observed behaviour,
    # not as a guarantee across every Git build.
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    target = _commit(repo, "a.txt", "upstream content\n", "upstream a")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "upstream content \n", "local near-duplicate")

    result = ump.detect_duplicate_local_commits(l1, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert _shas(result) == [l1]


def test_merge_commits_never_reported_as_duplicates(repo: Path) -> None:
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    _commit(repo, "a.txt", "upstream content\n", "upstream a")
    _commit(repo, "b.txt", "upstream b\n", "upstream b")
    target = _commit(repo, "c.txt", "extra upstream work\n", "upstream extra")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "upstream content\n", "local a")
    l2 = _commit(repo, "b.txt", "upstream b\n", "local b")
    _run(repo, "checkout", "-b", "side", l2)
    _commit(repo, "e.txt", "side work\n", "side commit")
    _run(repo, "checkout", "main")
    _run(repo, "merge", "--no-ff", "-m", "merge side", "side")

    result = ump.detect_duplicate_local_commits(_run(repo, "rev-parse", "HEAD"), target, cwd=str(repo))

    assert result["scan"] == "ok"
    # The merge commit itself must not enter the duplicate list; the side branch's
    # own unique commit counts toward the range but stays out of the duplicates.
    assert _run(repo, "rev-parse", "side") not in _shas(result)
    assert result["local_non_merge_count"] == 3  # l1 + l2 + the unique side commit
    assert sorted(_shas(result)) == sorted([l1, l2])
    assert result["all_duplicated"] is False


def test_scan_cap_skips_oversized_ranges(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    target = _commit(repo, "c.txt", "extra upstream work\n", "upstream extra")
    _run(repo, "checkout", "main")
    head = _commit(repo, "a.txt", "one\n", "l1")
    _commit(repo, "b.txt", "two\n", "l2")
    head = _commit(repo, "d.txt", "three\n", "l3")
    monkeypatch.setattr(ump, "_DUPLICATE_SCAN_CAP", 2)

    result = ump.detect_duplicate_local_commits(head, target, cwd=str(repo))

    assert result["scan"] == "skip_cap"
    assert result["local_non_merge_count"] == 3
    assert _shas(result) == []


def test_bad_refs_degrade_to_git_error(repo: Path) -> None:
    result = ump.detect_duplicate_local_commits("deadbeef", "cafebabe", cwd=str(repo))
    assert result["scan"] == "git_error"
    assert _shas(result) == []