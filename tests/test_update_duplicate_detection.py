"""``detect_duplicate_local_commits`` over real Git histories: local commits whose patch, or whose title and author
time, the official side already holds, its bounds, and a comparison that could not finish."""

from __future__ import annotations

import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Dict

import pytest

from ouroboros.gateway.schema import validate_ingress
from ouroboros.gateway.update_contracts import DuplicateLocalCommits
from supervisor import git_ops
from supervisor import update_merge_plan as ump
from tests._workspace_git import git_repository

FEAT, FIX = "feat: manual tariffs", "fix: totals"
# ``name: (parent, path, text, title, author's second)``. Official commits are written a minute after their authors.
LOCAL = {
    "base": (None, "common.txt", "base\n", "base", 1),
    "mine": ("base", "a.txt", "change\n", FEAT, 5),
    "mine-title-twice": ("mine", "c.txt", "other local work\n", FEAT, 5),
    "time-only": ("base", "a.txt", "reviewed\nextra local line\n", "feat: something else", 5),
    "title-only": ("time-only", "a.txt", "two\n", FEAT, 6),
    "fix": ("base", "a.txt", "change\n", FIX, 7),
    "fix-then-feat": ("fix", "b.txt", "first form\n", FEAT, 5),
}
OFFICIAL = {
    "landed": ("base", "a.txt", "change\n", FEAT, 5),
    "landed-title-twice": ("landed", "b.txt", "other official work\n", FEAT, 5),
    "reworked": ("base", "a.txt", "reviewed\nextra official line\n", FEAT, 5),
    "reworked-title-twice": ("reworked", "b.txt", "other official work\n", FEAT, 5),
    "official-fix": ("base", "a.txt", "change\n", FIX, 7),
    "official-fix-then-feat": ("official-fix", "b.txt", "reviewed\n", FEAT, 5),
}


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
    root = git_repository(tmp_path / "repo", identity=True)  # one base commit
    _run(root, "branch", "-m", "main")
    return root


@pytest.fixture(scope="module")
def histories(tmp_path_factory) -> SimpleNamespace:
    """One read-only repository with every commit of ``LOCAL`` and ``OFFICIAL``, each under its name."""
    root = tmp_path_factory.mktemp("histories") / "server.git"
    _run(root.parent, "init", "-q", "--bare", str(root))
    _run(root, "config", "uploadpack.allowFilter", "true")  # for the partial clone
    stream = "".join(
        f"commit refs/heads/{name}\nauthor A <a@example.invalid> {1700000000 + second} +0000\n"
        f"committer C <c@example.invalid> {1700000000 + second + 60 * (name in OFFICIAL)} +0000\n"
        f"data {len(title)}\n{title}\n" + (f"from refs/heads/{parent}\n" if parent else "")
        + f"M 100644 inline {path}\ndata {len(text)}\n{text}\n"
        for name, (parent, path, text, title, second) in {**LOCAL, **OFFICIAL}.items())
    subprocess.run(["git", "-C", str(root), "fast-import", "--quiet"], input=stream.encode(), check=True)
    heads = _run(root, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads/").splitlines()
    sha = dict(row.split() for row in heads)

    def compare(local: str, official: str, cwd: Path = root) -> Dict:
        found = ump.detect_duplicate_local_commits(sha[local], sha[official], cwd=str(cwd))
        assert not validate_ingress(found, DuplicateLocalCommits)
        return found

    return SimpleNamespace(root=root, sha=sha, compare=compare)


def _shas(result: Dict) -> list[str]:
    return [match["sha"] for match in result["matches"]]


def _kinds(result: Dict) -> list[str]:
    return [match["kind"] for match in result["matches"]]


def test_identical_patches_under_other_hashes_are_duplicates(repo: Path) -> None:
    # The first two patches match despite different titles. The latest local commit has no counterpart.
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    _commit(repo, "a.txt", "upstream content\n", "upstream a")
    _commit(repo, "b.txt", "upstream b\n", "upstream b")
    target = _commit(repo, "c.txt", "extra upstream work\n", "upstream extra")
    _run(repo, "checkout", "main")
    l1 = _commit(repo, "a.txt", "upstream content\n", "local a (different wording)")
    l2 = _commit(repo, "b.txt", "upstream b\n", "local b (different wording)")
    local = _commit(repo, "d.txt", "other work\n", "unique local commit")

    result = ump.detect_duplicate_local_commits(local, target, cwd=str(repo))

    assert result["scan"] == "ok"
    assert _shas(result) == [l2, l1]  # the newest first
    assert all(match["kind"] == "patch" and "official_sha" not in match for match in result["matches"])


def test_ancestor_head_reports_empty_range(repo: Path) -> None:
    base = _run(repo, "rev-parse", "HEAD")
    _run(repo, "checkout", "-b", "upstream", base)
    target = _commit(repo, "a.txt", "upstream content\n", "upstream a")

    result = ump.detect_duplicate_local_commits(base, target, cwd=str(repo))

    assert result == {"scan": "ok", "matches": []}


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
    # Neither the merge commit itself nor the side branch's own unique commit is a duplicate.
    assert _shas(result) == [l2, l1]


@pytest.mark.parametrize(("local", "official", "kind", "twin"), [
    pytest.param("mine", "landed", "patch", "landed", id="matching-patch-and-title"),
    pytest.param("mine", "reworked", "subject_time", "reworked", id="title-only"),
    pytest.param("mine-title-twice", "landed", "patch", None, id="matching-patch-title-twice-here"),
    pytest.param("mine", "landed-title-twice", "patch", None, id="matching-patch-title-twice-there"),
    pytest.param("mine-title-twice", "reworked", None, None, id="title-twice-here"),
    pytest.param("mine", "reworked-title-twice", None, None, id="title-twice-there"),
])
def test_title_and_time_name_a_commit_only_when_single_on_each_side(histories, local, official, kind, twin) -> None:
    """A title and author time that occur twice on one side identify no official commit. A matching patch does not
    depend on them and comes first."""
    match = {"sha": histories.sha["mine"], "subject": FEAT, "kind": kind,
             **({"official_sha": histories.sha[twin]} if twin else {})}

    assert histories.compare(local, official) == {"scan": "ok", "matches": [match] if kind else []}


@pytest.mark.parametrize("local", ["fix", "title-only"], ids=["different", "near-match-and-one-field-only"])
def test_distinct_patches_without_a_matching_title_and_time_give_no_lead(histories, local) -> None:
    assert histories.compare(local, "reworked") == {"scan": "ok", "matches": []}


def test_a_shallow_history_can_hide_a_second_commit_with_the_same_title_and_time(histories, tmp_path) -> None:
    _run(tmp_path, "init", "-q", "--bare")
    _run(tmp_path, "fetch", "-q", "--depth=1", histories.root.as_uri(), "mine", "reworked-title-twice")
    assert _run(tmp_path, "rev-parse", "--is-shallow-repository") == "true"
    assert histories.compare("mine", "reworked-title-twice", cwd=tmp_path) == {"scan": "unavailable", "matches": []}


@pytest.mark.parametrize(("late", "scan", "kinds"), [
    pytest.param((), "ok", ["subject_time", "patch"], id="none"),
    pytest.param(("patches",), "partial", ["subject_time", "subject_time"], id="patches"),
    pytest.param(("official",), "partial", ["patch"], id="official-history"),
    pytest.param(("official", "patches"), "unavailable", [], id="official-history-and-patches"),
    pytest.param(("local",), "unavailable", [], id="local-history"),
])
def test_a_read_that_times_out_costs_its_own_leads_and_is_told(histories, monkeypatch, late, scan, kinds) -> None:
    head, target = histories.sha["fix-then-feat"], histories.sha["official-fix-then-feat"]
    asks = {"local": f"{target}..{head}", "official": f"{head}..{target}", "patches": "cherry"}
    real = git_ops._run_git_process_bounded

    def timed_out(cmd, **kwargs):
        too_late = any(asks[part] in cmd for part in late)
        return (git_ops.FETCH_TIMEOUT_RC, b"", b"timed out") if too_late else real(cmd, **kwargs)

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", timed_out)

    result = histories.compare("fix-then-feat", "official-fix-then-feat")

    assert (result["scan"], _kinds(result)) == (scan, kinds)


def test_one_deadline_covers_every_git_call(histories, monkeypatch) -> None:
    clock = SimpleNamespace(now=100.0)
    given = []
    real = git_ops._run_git_process_bounded

    def four_seconds(cmd, *, timeout, **kwargs):
        given.append((cmd[1], timeout))
        clock.now += 4
        return real(cmd, timeout=None, **kwargs)

    monkeypatch.setattr(ump, "time", SimpleNamespace(monotonic=lambda: clock.now))
    monkeypatch.setattr(ump, "_DUPLICATE_SCAN_SEC", 10.0)
    monkeypatch.setattr(git_ops, "_run_git_process_bounded", four_seconds)

    result = histories.compare("fix-then-feat", "official-fix-then-feat")

    assert given == [("rev-parse", 10.0), ("log", 6.0), ("log", 2.0)]  # no time left for cherry
    assert (result["scan"], _kinds(result)) == ("partial", ["subject_time", "subject_time"])


def test_a_history_over_the_bound_proves_no_title_single(histories, monkeypatch) -> None:
    monkeypatch.setattr(ump, "_DUPLICATE_HISTORY_COMMITS", 1)

    assert histories.compare("mine", "landed-title-twice") == {
        "scan": "partial", "matches": [{"sha": histories.sha["mine"], "subject": FEAT, "kind": "patch"}]}
    assert histories.compare("mine-title-twice", "landed") == {"scan": "unavailable", "matches": []}


def test_the_answer_is_short_and_counts_what_it_leaves_out(histories, monkeypatch) -> None:
    monkeypatch.setattr(ump, "_DUPLICATE_MATCHES", 1)
    monkeypatch.setattr(ump, "_DUPLICATE_SUBJECT_CHARS", 10)

    result = histories.compare("fix-then-feat", "official-fix-then-feat")

    assert result["scan"] == "ok" and result["omitted"] == 1
    assert _shas(result) == [histories.sha["fix-then-feat"]] and result["matches"][0]["subject"] == "feat: man…"


def test_a_partial_clone_is_compared_without_a_download(histories, tmp_path, monkeypatch) -> None:
    """Patches need file contents that a partial clone lacks: they are not fetched, and the answer is partial."""
    monkeypatch.delenv("GIT_NO_LAZY_FETCH", raising=False)
    monkeypatch.setenv("GIT_ALLOW_PROTOCOL", "file")
    clone = tmp_path / "clone.git"
    _run(tmp_path, "clone", "-q", "--bare", "--filter=blob:none", histories.root.as_uri(), str(clone))

    def lacking():
        objects = _run(clone, "rev-list", "--objects", "--all", "--missing=print").splitlines()
        return [row for row in objects if row.startswith("?")]

    before = lacking()
    result = histories.compare("fix-then-feat", "official-fix-then-feat", cwd=clone)

    assert before and lacking() == before
    assert (result["scan"], _kinds(result)) == ("partial", ["subject_time", "subject_time"])


def test_bad_refs_or_a_broken_git_cost_only_the_leads(histories, monkeypatch) -> None:
    nothing = {"scan": "unavailable", "matches": []}
    assert ump.detect_duplicate_local_commits("deadbeef", "cafebabe", cwd=str(histories.root)) == nothing

    def broken(*_args, **_kwargs):
        raise RuntimeError("no Git here")

    monkeypatch.setattr(git_ops, "_run_git_process_bounded", broken)
    assert histories.compare("mine", "landed") == nothing
