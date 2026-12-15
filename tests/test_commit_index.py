"""Real Git through commit preparation: what one commit stages, refuses and unstages.

#2417: a selected path already staged as a deletion is not added again (Git refuses it), a
recreated one is, an empty remainder never widens to the whole tree, and names are literal.
An attributed commit whose index already stages paths outside its selection is refused before
any metadata sync or staging, and the exits that unstage after staging touch only the paths the
call selected. Attribution, staging, fingerprint, the tests gate and the Git commit are real;
only the reviewers, the tests runner and publication are stand-ins.

#2680: an author continuation without paths lands the paths its referenced review covered, never
every attributed candidate, and says before Git how the staged tree differs from the reviewed one.

#2715: a staged merge keeps MERGE_HEAD, MERGE_MODE and MERGE_MSG through preparation, every unstaging
exit and the author's continuation, so the commit lands with the reviewed ordered parents.

#3544: a version, flag or intent the index already holds is never staged over; every exit without a commit
undoes only what the call itself changed, while it can still tell, and the owner's staged version is what lands.
#5180: a staged version whose working file differs is never silently a new wave's subject; the call chooses.
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import sys
import uuid

import pytest

from ouroboros import commit_admission
from ouroboros.mutation_attribution import capture_mutation_baseline, resolve_attributed_git_paths
from ouroboros.review_ledger import CouplingOutcome
from ouroboros.task_results import STATUS_RUNNING, write_task_result
from ouroboros.tools import git, review_helpers
from ouroboros.tools.git_plumbing import OwnStaging, _head_identity
from ouroboros.tools.patch_staging import index_entries
from ouroboros.tools.registry import ToolContext
from ouroboros.tools.tool_result import (
    _install_tool_result_sidecar,
    _published_tool_result,
    _restore_tool_result_sidecar,
)
from ouroboros.utils import path_for_prose
from tests._review_change_fixtures import CONTINUATION_DROPS, LANDING_DECISION, returned_reference


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode("utf-8")


def _index(repo: pathlib.Path) -> dict:
    """Each HEAD-to-index row, rename sides apart: what a review and a commit take."""
    rows = _git(repo, "diff", "--cached", "--no-renames", "--name-status", "-z").split("\0")
    return dict(zip(rows[1::2], rows[0::2]))


def _blob(repo: pathlib.Path, name: str, rev: str = "") -> bytes:
    """The exact bytes of NAME's blob in REV ("": the index's stage 0)."""
    return subprocess.run(["git", "cat-file", "blob", f"{rev}:{name}"], cwd=repo, check=True, capture_output=True).stdout


def _blob_id(repo: pathlib.Path, data: bytes) -> str:
    return subprocess.run(["git", "hash-object", "--stdin"], cwd=repo, input=data, check=True,
                          capture_output=True).stdout.decode("ascii").strip()


def _committed(repo: pathlib.Path) -> dict:
    rows = _git(repo, "show", "--no-renames", "--name-status", "-z", "--format=", "HEAD").strip("\n").split("\0")
    return dict(zip(rows[1::2], rows[0::2]))


@pytest.fixture
def task(tmp_path, monkeypatch):
    repo, drive = tmp_path / "repo", tmp_path / "data"
    repo.mkdir()
    drive.mkdir()
    for args in (("init", "-q"), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid"),
                 ("config", "core.autocrlf", "false")):
        _git(repo, *args)
    for name in ("own.txt", "gone.txt", "old.txt", "foreign.txt", "a.txt", "b.txt"):
        (repo / name).write_bytes(b"base\n")  # also the exact bytes several tests restore to HEAD
    (repo / "VERSION").write_bytes(b"1.0.0\n")  # the reviewed-commit binding reads it
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "base")
    ctx = ToolContext(repo_dir=repo, drive_root=drive, task_id="task-index", emit_progress_fn=lambda *a: None)
    ctx.branch_dev = _git(repo, "branch", "--show-current").strip()
    monkeypatch.setattr(review_helpers, "check_worktree_readiness", lambda *a, **kw: [])
    monkeypatch.setattr(commit_admission, "release_metadata_diagnostics", lambda *a, **kw: {
        "status": "not_applicable", "findings": [], "unavailable": []})
    monkeypatch.setattr(git, "_managed_candidate_needs_proof", lambda ctx: False)
    return ctx


def _baseline(ctx) -> None:
    write_task_result(ctx.drive_root, ctx.task_id, STATUS_RUNNING)
    capture_mutation_baseline(ctx.drive_root, ctx.task_id,
                              [{"surface_type": "system_repo", "host_root": str(ctx.repo_dir)}])


def _commit(ctx, monkeypatch, paths=None, *, verdict="PASS", tests=None, calls=None, door=None, land=True, **kwargs):
    """The production ``_repo_commit_push`` (or the public ``door``) under an inert panel. A PASS returns
    before Git like every outcome; ``land`` continues on it as the author would (``land_after_review``)."""
    from ouroboros.review_dispatch import invoke_review_paid_stamp

    def reviewer(_ctx, message, **kw):
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        if calls is not None:
            calls.append(_index(ctx.repo_dir))
        ctx._last_triad_raw_results = [{"slot_id": "critic", "status": "responded", "raw_text": verdict,  # a production seat
                                        "operation_id": f"op-critic-{uuid.uuid4().hex[:12]}", "operation_state": "settled"}]
        if verdict == "FAIL":
            ctx._last_review_critical_findings = [
                {"item": "x", "severity": "critical", "verdict": "FAIL", "reason": "inert critic"}]
            return "Critical feedback", CouplingOutcome(verdict="PASS", status="responded"), "critical_findings", []
        return None, CouplingOutcome(verdict="PASS", status="responded"), "", []

    monkeypatch.setattr(git, "_run_parallel_review", reviewer)
    monkeypatch.setattr(git, "_run_review_preflight_tests", tests or (lambda *a, **kw: None))
    monkeypatch.setattr(git, "_post_commit_result", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_auto_push", lambda *a, **kw: "")
    commit = door or git._repo_commit_push
    first = commit(ctx, "candidate", paths=paths, skip_advisory_review=True, **kwargs)
    if not (land and verdict == "PASS" and str(first).startswith("Review outcome returned before commit")):
        return first
    return commit(ctx, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                  author_disposition=dict(LANDING_DECISION),
                  **{key: value for key, value in kwargs.items() if key not in CONTINUATION_DROPS})


def test_attributed_commit_lands_staged_and_unstaged_deletions_and_renames(task, monkeypatch):
    repo = task.repo_dir
    (repo / "foreign.txt").write_text("dirty before the baseline\n", encoding="utf-8")
    _baseline(task)
    _git(repo, "rm", "-q", "gone.txt")  # already staged, as `git apply --index` leaves it
    _git(repo, "mv", "old.txt", "new.txt")  # a staged rename: its source is a staged deletion too
    (repo / "a.txt").unlink()  # an unstaged deletion still has to be staged
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch)

    assert _git(repo, "rev-parse", "HEAD") != head, result
    assert _committed(repo) == {"gone.txt": "D", "old.txt": "D", "new.txt": "A", "a.txt": "D", "own.txt": "M"}
    assert (repo / "foreign.txt").read_text(encoding="utf-8") == "dirty before the baseline\n"
    assert "foreign.txt" not in _index(repo)


def test_staged_deletion_recreated_on_disk_is_staged_again(task, monkeypatch):
    repo = task.repo_dir
    _baseline(task)
    _git(repo, "rm", "-q", "gone.txt")
    (repo / "gone.txt").write_bytes(b"recreated\n")  # the blob is asserted byte for byte; text mode writes CRLF on Windows
    selected, _evidence, error = resolve_attributed_git_paths(task.drive_root, task.task_id, repo, None)
    assert not error and selected == ["gone.txt"]
    head = _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch, paths=selected)

    assert _git(repo, "rev-parse", "HEAD") != head, result
    assert _committed(repo) == {"gone.txt": "M"}
    assert _git(repo, "show", "HEAD:gone.txt") == "recreated\n"
    assert not _kept_refs(repo), "the verified landing supersedes the saved staged deletion"


def test_only_staged_deletions_never_widen_to_the_whole_tree(task, monkeypatch):
    repo = task.repo_dir
    (repo / "foreign.txt").write_text("dirty before the baseline\n", encoding="utf-8")
    _baseline(task)
    _git(repo, "rm", "-q", "gone.txt")
    head = _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch, paths=["gone.txt"])

    assert _git(repo, "rev-parse", "HEAD") != head, result
    assert _committed(repo) == {"gone.txt": "D"}
    assert _index(repo) == {} and (repo / "foreign.txt").read_text(encoding="utf-8") == "dirty before the baseline\n"


@pytest.mark.parametrize("name", ["[ab].txt", "-lead.txt"])
def test_selected_names_are_staged_literally(task, monkeypatch, name):
    """A glob character or a leading dash is part of a file name, never a pattern or an option."""
    repo = task.repo_dir
    (repo / "a.txt").write_text("dirty before the baseline\n", encoding="utf-8")
    _baseline(task)
    (repo / name).write_text("task file\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch, paths=[name])

    assert _git(repo, "rev-parse", "HEAD") != head, result
    assert _committed(repo) == {name: "A"}
    assert "a.txt" not in _index(repo)


def test_explicit_empty_paths_without_a_baseline_stage_nothing(task, monkeypatch):
    repo = task.repo_dir
    (repo / "own.txt").write_text("unrelated change\n", encoding="utf-8")
    (repo / "loose.txt").write_text("untracked\n", encoding="utf-8")
    calls = []

    result = _commit(task, monkeypatch, paths=[], calls=calls)

    assert "PATH_ERROR" in result and calls == []
    assert _index(repo) == {}


@pytest.mark.parametrize("case", ["typo", "index_lock"])
def test_staging_failures_stay_git_errors(task, monkeypatch, case):
    repo = task.repo_dir
    _baseline(task)
    _git(repo, "rm", "-q", "gone.txt")
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")
    paths = ["own.txt", "gone.txt"]
    if case == "typo":
        task.task_id = "no-baseline"  # the explicit no-baseline contract: a missing name stays an error
        paths = ["own.txt", "gone.txt", "missing.txt"]
    else:
        (repo / ".git" / "index.lock").write_text("", encoding="utf-8")
    before = _git(repo, "ls-files", "-s")

    result = _commit(task, monkeypatch, paths=paths)

    assert "GIT_ERROR (add)" in result, result
    assert ("missing.txt" if case == "typo" else "index.lock") in result
    assert _git(repo, "ls-files", "-s") == before


@pytest.mark.parametrize("staged", ["before_baseline", "unselected_candidate"])
def test_index_outside_the_attributed_selection_is_refused_unchanged(task, monkeypatch, staged):
    repo = task.repo_dir
    if staged == "before_baseline":
        (repo / "foreign.txt").write_text("staged before the baseline\n", encoding="utf-8")
        _git(repo, "add", "foreign.txt")
        outside, paths = "foreign.txt", None
    _baseline(task)
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")
    if staged == "unselected_candidate":
        (repo / "b.txt").write_text("staged task change\n", encoding="utf-8")
        _git(repo, "add", "b.txt")
        outside, paths = "b.txt", ["own.txt"]
    synced, calls = [], []
    monkeypatch.setattr(commit_admission, "auto_sync_release_metadata_if_needed",
                        lambda *a, **kw: synced.append(a) or [])
    entries, head = _git(repo, "ls-files", "-s", "-z"), _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch, paths=paths, calls=calls)

    assert "GIT_INDEX_OUTSIDE_SELECTION" in result and outside in result, result
    from ouroboros.tools.tool_result import LegacyTextResultAdapter
    assert LegacyTextResultAdapter.from_text("commit_reviewed", result).status == "blocked"
    assert ("baseline was captured" if staged == "before_baseline" else "not in paths") in result
    assert calls == [] and synced == []
    assert _git(repo, "ls-files", "-s", "-z") == entries and _git(repo, "rev-parse", "HEAD") == head
    assert (repo / "own.txt").read_text(encoding="utf-8") == "task change\n"


def test_version_selection_retains_already_staged_release_carriers(task, monkeypatch):
    """The real sync may stage release carriers that were not individually named;
    they stay in the same reviewed index, while other names still refuse before sync.
    """
    from ouroboros.tools.git_review_cycle import _stage_candidate_for_review

    repo = task.repo_dir
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.1"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    synced = []
    # Release transformation is tested elsewhere; this is its input/index seam.
    monkeypatch.setattr(commit_admission, "auto_sync_release_metadata_if_needed",
                        lambda *a, **kw: synced.append(True) or ["pyproject.toml"])
    classified, _snapshot, refused = _stage_candidate_for_review(
        task, "release", 0.0, paths=["VERSION"], came_from_detached_checkout=False)
    assert refused is None and set(classified) == {"VERSION", "pyproject.toml"}
    assert synced == [True]
    (repo / "foreign.txt").write_text("other staged work\n", encoding="utf-8")
    _git(repo, "add", "foreign.txt")
    entries = _git(repo, "ls-files", "-s", "-z")
    _classified, _snapshot, refused = _stage_candidate_for_review(
        task, "release", 0.0, paths=["VERSION"], came_from_detached_checkout=False)
    assert "GIT_INDEX_OUTSIDE_SELECTION" in refused["message"] and "foreign.txt" in refused["message"]
    assert synced == [True] and _git(repo, "ls-files", "-s", "-z") == entries


def test_version_carrier_allowance_does_not_adopt_known_foreign_staging(task, monkeypatch):
    """Owner staging in a carrier the sync would not rewrite (its version already matches) still refuses."""
    repo = task.repo_dir
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.1"\n'
                                         "description = 'owner work'\n", encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _baseline(task)
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    entries, synced, calls = _git(repo, "ls-files", "-s", "-z"), [], []
    monkeypatch.setattr(commit_admission, "auto_sync_release_metadata_if_needed",
                        lambda *a, **kw: synced.append(True) or [])
    result = _commit(task, monkeypatch, paths=["VERSION"], calls=calls)
    assert "GIT_INDEX_OUTSIDE_SELECTION" in result and "pyproject.toml" in result, result
    assert synced == calls == [] and _git(repo, "ls-files", "-s", "-z") == entries


@pytest.mark.parametrize("foreign", [None, "pyproject.toml", "VERSION"])
def test_the_version_sync_never_carries_known_foreign_changes_into_the_commit(task, monkeypatch, foreign):
    """The real sync rewrites release carriers and stages them whole. A clean carrier syncs into the
    commit; a carrier already changed when the baseline was captured, or such a VERSION driving the
    sync, refuses before anything is written, staged or reviewed."""
    repo = task.repo_dir
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    if foreign == "pyproject.toml":
        with (repo / "pyproject.toml").open("a", encoding="utf-8") as stream:
            stream.write('description = "owner work"\n')
    if foreign == "VERSION":  # the owner's bump, before the baseline
        (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    _baseline(task)
    own = ("own.txt", "task change\n") if foreign == "VERSION" else ("VERSION", "1.0.1\n")  # this task's change
    (repo / own[0]).write_text(own[1], encoding="utf-8")
    files = {name: (repo / name).read_bytes() for name in ("VERSION", "pyproject.toml")}
    head, calls = _git(repo, "rev-parse", "HEAD"), []

    result = _commit(task, monkeypatch, paths=[own[0]], calls=calls)

    if foreign:
        assert "GIT_ATTRIBUTION_BLOCKED" in result and foreign in result, result
        assert ("pyproject.toml" in result) == (foreign == "pyproject.toml")  # only the foreign path is named
        assert calls == [] and _index(repo) == {} and _git(repo, "rev-parse", "HEAD") == head
        assert {name: (repo / name).read_bytes() for name in files} == files
    else:
        assert _git(repo, "rev-parse", "HEAD") != head, result
        assert _committed(repo) == {"VERSION": "M", "pyproject.toml": "M"}
        assert 'version = "1.0.1"' in _git(repo, "show", "HEAD:pyproject.toml")


@pytest.mark.parametrize("case", ["automatic", "explicit_omission", "explicit_carrier", "clean_carrier"])
@pytest.mark.parametrize("already_staged", [False, True])
def test_the_version_sync_carries_an_uncertain_carrier_only_when_it_is_selected(task, monkeypatch, case, already_staged):
    """A carrier needs rewrite, or already agrees and is staged. Neither route may include an unselected
    uncertain change; explicit selection and clean task-owned carrier expansion remain supported."""
    from ouroboros.mutation_attribution import selection_disclosure

    repo = task.repo_dir
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    with (repo / ("maybe.txt" if case == "clean_carrier" else "pyproject.toml")).open("a", encoding="utf-8") as stream:
        stream.write('description = "observed copy edit"\n')
    if already_staged and case != "clean_carrier":
        carrier = repo / "pyproject.toml"
        carrier.write_text(carrier.read_text(encoding="utf-8").replace('"1.0.0"', '"1.0.1"'), encoding="utf-8")
        _git(repo, "add", "pyproject.toml")
    write_task_result(task.drive_root, task.task_id, STATUS_RUNNING)
    capture_mutation_baseline(task.drive_root, task.task_id, [{  # the copy's observed dirt stays uncertain
        "surface_type": "system_repo", "host_root": str(repo),
        "candidate": {"candidate_id": "recorded-copy"}, "basis": {"kind": "observed"}}])
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")  # this task's bump
    if already_staged and case == "clean_carrier":  # this edit follows the baseline, so it is attributable
        carrier = repo / "pyproject.toml"
        carrier.write_text(carrier.read_text(encoding="utf-8").replace('"1.0.0"', '"1.0.1"'), encoding="utf-8")
        _git(repo, "add", "pyproject.toml")
    files = {name: (repo / name).read_bytes() for name in ("VERSION", "pyproject.toml")}
    entries = _git(repo, "ls-files", "-s", "-z")
    head, calls = _git(repo, "rev-parse", "HEAD"), []
    paths = {"explicit_omission": ["VERSION"], "explicit_carrier": ["VERSION", "pyproject.toml"]}.get(case)

    result = _commit(task, monkeypatch, paths=paths, calls=calls)

    if case in {"automatic", "explicit_omission"}:
        code = "GIT_INDEX_OUTSIDE_SELECTION_BLOCKED" if already_staged else "GIT_ATTRIBUTION_BLOCKED"
        assert code in result and "pyproject.toml (attribution uncertain, not in paths)" in result
        assert "already changed when" not in result, result  # uncertain work is never called known foreign
        assert calls == [] and _git(repo, "ls-files", "-s", "-z") == entries and _git(repo, "rev-parse", "HEAD") == head
        assert {name: (repo / name).read_bytes() for name in files} == files
    else:
        assert _git(repo, "rev-parse", "HEAD") != head, result
        assert _committed(repo) == {"VERSION": "M", "pyproject.toml": "M"}
        carrier = _git(repo, "show", "HEAD:pyproject.toml")
        assert 'version = "1.0.1"' in carrier and ("observed copy edit" in carrier) is (case == "explicit_carrier")
        disclosure = selection_disclosure(task._commit_attribution)
        assert ("selected with uncertain attribution: pyproject.toml" in disclosure) is (case == "explicit_carrier")


def test_tests_gate_unstages_only_the_selection_when_another_path_is_staged_meanwhile(task, monkeypatch):
    """The tests run for minutes with no fingerprint recheck before their refusal unstages."""
    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")

    def tests(*_a, **_kw):
        (repo / "late.txt").write_text("staged while the tests ran\n", encoding="utf-8")
        _git(repo, "add", "late.txt")
        return "1 failed"

    result = _commit(task, monkeypatch, tests=tests)

    assert "1 failed" in result, result
    assert _index(repo) == {"late.txt": "A"}
    assert (repo / "own.txt").read_text(encoding="utf-8") == "task change\n"


@pytest.mark.parametrize("exit_kind", ["tests_refused", "advisory_handback", "protected_refused"])
def test_exits_without_a_baseline_unstage_only_the_named_paths(task, monkeypatch, exit_kind):
    """Without an attribution baseline every exit after staging undoes this call's staging only, even
    when another path is staged in the window before it: the minutes of tests, or the last step
    before each other reset."""
    repo = task.repo_dir
    name = "BIBLE.md" if exit_kind == "protected_refused" else "own.txt"
    if name == "BIBLE.md":
        (repo / name).write_text("base\n", encoding="utf-8")
        _git(repo, "add", name)
        _git(repo, "commit", "-qm", "protected file")
    (repo / name).write_text("named change\n", encoding="utf-8")
    late = []

    def stage_late():
        if not late:
            late.append(True)
            (repo / "late.txt").write_text("staged meanwhile by someone else\n", encoding="utf-8")
            _git(repo, "add", "late.txt")

    tests, marker = None, {"tests_refused": "1 failed",
                           "advisory_handback": "Review outcome returned before commit",
                           "protected_refused": "CORE_PROTECTION_BLOCKED"}[exit_kind]
    if exit_kind == "tests_refused":
        tests = lambda *a, **kw: stage_late() or "1 failed"  # noqa: E731
    elif exit_kind == "protected_refused":
        # Read before staging too: stage the other path only once this call has staged its own.
        monkeypatch.setattr(git, "_current_runtime_mode",
                            lambda: (name in _index(repo) and stage_late()) or "advanced")
    else:
        record = git._record_commit_attempt

        def recorded(*args, **kw):
            if args[2] == "reviewed" and kw.get("phase") == "review_only":
                stage_late()
            return record(*args, **kw)

        monkeypatch.setattr(git, "_record_commit_attempt", recorded)
    head = _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch, paths=[name], tests=tests, land=False)

    assert marker in result and late and _git(repo, "rev-parse", "HEAD") == head, result
    assert _index(repo) == {"late.txt": "A"}
    assert (repo / name).read_text(encoding="utf-8") == "named change\n"


@pytest.mark.parametrize("flow", ["commit", "review_only"])
def test_a_selection_without_a_baseline_refuses_an_index_staging_other_paths(task, monkeypatch, flow):
    """With no attribution facts the refusal names the paths as outside the selected set only."""
    repo = task.repo_dir
    (repo / "foreign.txt").write_text("staged by someone else\n", encoding="utf-8")
    _git(repo, "add", "foreign.txt")
    (repo / "own.txt").write_text("named change\n", encoding="utf-8")
    entries, calls = _git(repo, "ls-files", "-s", "-z"), []
    if flow == "commit":
        result = _commit(task, monkeypatch, paths=["own.txt"], calls=calls)
    else:
        monkeypatch.setattr(git, "_run_parallel_review", lambda *a, **kw: calls.append(a) or (None, None, "", []))
        result = git._run_non_committing_review_cycle(task, "candidate", paths=["own.txt"])["message"]

    assert "GIT_INDEX_OUTSIDE_SELECTION" in result and "outside the selected paths: foreign.txt." in result, result
    assert "attributed" not in result and "baseline" not in result
    assert calls == [] and _git(repo, "ls-files", "-s", "-z") == entries


def test_review_only_empty_selection_changes_nothing(task):
    """The refused empty list stages nothing, so the review-only cycle unstages nothing either."""
    repo = task.repo_dir
    (repo / "foreign.txt").write_text("staged by someone else\n", encoding="utf-8")
    _git(repo, "add", "foreign.txt")
    entries = _git(repo, "ls-files", "-s", "-z")

    outcome = git._run_non_committing_review_cycle(task, "candidate", paths=[])

    assert "PATH_ERROR" in outcome["message"], outcome
    assert _git(repo, "ls-files", "-s", "-z") == entries


def test_rejoin_of_a_pending_wave_keeps_the_uncertain_path_its_selection_named(task, monkeypatch):
    """#2414's resolver lets a selection name an uncertain path (disclosed). A later call of the
    same commit rejoins that pending wave with the computed candidates; its retained uncertain entry
    belongs to the wave, so the rejoin is not refused and the index is unchanged."""
    from ouroboros.mutation_attribution import attributed_git_candidates
    from ouroboros.review_dispatch import invoke_review_paid_stamp

    repo = task.repo_dir
    (repo / "maybe.txt").write_text("changed before the baseline\n", encoding="utf-8")
    _baseline(task)
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")
    evidence = {**attributed_git_candidates(task.drive_root, task.task_id, repo),
                "excluded_preexisting_dirty": [], "uncertain": ["maybe.txt"]}  # #2414's resolver shape
    assert evidence["candidates"] == ["own.txt"]
    monkeypatch.setattr(git, "_task_attributed_commit_paths", lambda ctx, paths: (
        sorted(paths) if paths is not None else list(evidence["candidates"]), evidence, "", None))
    waves = []

    def in_flight(_ctx, message, **kw):
        if getattr(task, "_review_paid_stamp", None) is not None:
            invoke_review_paid_stamp(task._review_paid_stamp)
        waves.append(_index(repo))
        task._last_triad_raw_results = [{"slot_id": "critic", "status": "error", "error": "unavailable",
                                         "operation_id": "paid-original", "operation_state": "in_flight"}]
        return "review unavailable", CouplingOutcome(verdict="PASS", status="responded"), "infra_failure", []

    monkeypatch.setattr(git, "_run_parallel_review", in_flight)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_post_commit_result", lambda *a, **kw: None)
    monkeypatch.setattr(git, "_auto_push", lambda *a, **kw: "")
    first = git._repo_commit_push(task, "candidate", paths=["maybe.txt", "own.txt"], skip_advisory_review=True)
    assert first.startswith("Review outcome returned before commit: reviewers are still running"), first
    assert waves == [{"maybe.txt": "A", "own.txt": "M"}], first
    entries, head = _git(repo, "ls-files", "-s", "-z"), _git(repo, "rev-parse", "HEAD")

    second = git._repo_commit_push(task, "candidate", skip_advisory_review=True)

    # Rejoined, not refused: the same wave's record answers (its double has no process-local
    # custody, so the rejoin reports it lost and starts no second dispatch); its reconcile read
    # the same retained index, and the index and HEAD are unchanged.
    record = re.search(r'"review_record_id": "([^"]+)"', first).group(1)
    assert "GIT_INDEX_OUTSIDE_SELECTION" not in second and record in second, second
    assert waves[1:] and all(wave == waves[0] for wave in waves)
    assert _git(repo, "ls-files", "-s", "-z") == entries
    assert _git(repo, "rev-parse", "HEAD") == head


def test_a_fresh_selection_names_an_uncertain_staged_path_as_uncertain(task):
    """An uncertain path staged outside a fresh selection is refused as uncertain, never as foreign."""
    from ouroboros.mutation_attribution import attributed_git_candidates

    repo = task.repo_dir
    (repo / "maybe.txt").write_text("changed before the baseline\n", encoding="utf-8")
    _baseline(task)
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")
    _git(repo, "add", "maybe.txt")
    evidence = {**attributed_git_candidates(task.drive_root, task.task_id, repo),
                "excluded_preexisting_dirty": [], "uncertain": ["maybe.txt"]}
    entries = _git(repo, "ls-files", "-s", "-z")

    _classified, _snapshot, refused = git._stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=evidence)

    assert refused and "maybe.txt (attribution uncertain, not in paths)" in refused["message"], refused
    assert _git(repo, "ls-files", "-s", "-z") == entries


def test_rejoined_index_must_stay_inside_the_task_candidates(task):
    """A pending wave's retained index may predate this check, so a rejoin judges it too."""
    from ouroboros.mutation_attribution import attributed_git_candidates

    repo = task.repo_dir
    (repo / "foreign.txt").write_text("dirty before the baseline\n", encoding="utf-8")
    _baseline(task)
    (repo / "own.txt").write_text("task change\n", encoding="utf-8")
    _git(repo, "add", "own.txt", "foreign.txt")
    evidence = attributed_git_candidates(task.drive_root, task.task_id, repo)
    task._review_resume_pending = True
    entries = _git(repo, "ls-files", "-s", "-z")

    _classified, _snapshot, refused = git._stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=evidence)

    assert refused is not None and "GIT_INDEX_OUTSIDE_SELECTION" in refused["message"]
    assert "foreign.txt" in refused["message"] and _git(repo, "ls-files", "-s", "-z") == entries
    _git(repo, "reset", "-q", "HEAD", "--", "foreign.txt")
    classified, _snapshot, error = git._stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=evidence)
    assert error is None and classified == ["own.txt"]


# --- #2680: an author continuation lands what its reference reviewed ---------------------------

def _advisory_review(ctx, monkeypatch, paths, *, calls=None) -> dict:
    """The first public call: the outcome and its exact reference return before Git."""
    return returned_reference(_commit(ctx, monkeypatch, paths=paths, calls=calls, land=False))


def _continue(ctx, monkeypatch, reference, *, door=None, **kwargs):
    """The author's continuation from a FRESH context, as a later turn makes it: only durable records carry
    the review. Every progress note keeps the HEAD it was published at; no reviewer may be bought."""
    fresh = ToolContext(repo_dir=ctx.repo_dir, drive_root=ctx.drive_root, task_id=ctx.task_id)
    fresh.branch_dev = ctx.branch_dev
    notes = []
    fresh.emit_progress_fn = lambda text, *_a, **_kw: notes.append((str(text), _git(ctx.repo_dir, "rev-parse", "HEAD")))
    monkeypatch.setattr(git, "_run_parallel_review", lambda *_a, **_kw: pytest.fail("an author continuation buys no reviewer"))
    result = (door or git._repo_commit_push)(fresh, "candidate", review_reference=reference, author_disposition={
        "disposition": "accepted", "rationale": "I read the returned review; this candidate is my decision."}, **kwargs)
    return fresh, result, [note for note in notes if "reviewed tree" in note[0].lower()]


@pytest.mark.parametrize("selection", ["omitted", "explicit_original", "revised"])
def test_an_author_continuation_lands_the_reviewed_paths_unless_it_names_others(task, monkeypatch, selection):
    """The review covered own.txt; local QA beside it, and QA written after the review, is attributed to the
    task too. Omitted paths land the reviewed paths only; an explicit new scope or revised bytes still land in
    the same call, and the staged tree's difference from the reviewed one is published before Git, then
    repeated in the result and the author's decision. No reviewer is bought and the verdict stays as it was."""
    from ouroboros import review_ledger
    from ouroboros.review_state import load_state

    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    (repo / "local-qa.txt").write_text("private synthetic evidence\n", encoding="utf-8")
    calls = []
    reference = _advisory_review(task, monkeypatch, ["own.txt"], calls=calls)
    (repo / "qa").mkdir()
    (repo / "qa" / "late.txt").write_text("private evidence written after the review\n", encoding="utf-8")
    if selection == "revised":
        (repo / "own.txt").write_text("product change, revised after review\n", encoding="utf-8")
    ledger = review_ledger.ledger_root(task)
    reviewed = review_ledger.load_record(ledger, reference["review_record_id"])
    head = _git(repo, "rev-parse", "HEAD")
    named = {"explicit_original": ["own.txt"], "explicit_broader": ["own.txt", "local-qa.txt"]}.get(selection)

    _fresh, result, notes = _continue(task, monkeypatch, reference, **({"paths": named} if named else {}))

    assert _git(repo, "rev-parse", "HEAD") != head, result
    assert _committed(repo) == {"own.txt": "M", **({"local-qa.txt": "A"} if selection == "explicit_broader" else {})}
    assert calls == [{"own.txt": "M"}]
    assert (repo / "local-qa.txt").is_file() and (repo / "qa" / "late.txt").is_file()
    [(disclosure, published_at)] = notes
    assert published_at == head, "the difference is published before the commit exists"
    if selection in {"omitted", "explicit_original"}:
        assert "is exactly the reviewed tree" in disclosure, disclosure
    else:
        assert "differs from the reviewed tree" in disclosure, disclosure
        assert ("not in the reviewed paths: local-qa.txt" if selection == "explicit_broader"
                else "changed since review: own.txt") in disclosure, disclosure
    assert "qa/late.txt" not in disclosure and disclosure in result, result
    author = load_state(task.drive_root).attempts[-1].author_disposition
    assert author["subject_delta"]["text"] == disclosure
    after = review_ledger.load_record(ledger, reference["review_record_id"])
    assert after["author_decision"]["subject_delta"] == author["subject_delta"]
    assert after["verdict"] == reviewed["verdict"] and after["subject"] == reviewed["subject"]


def test_explicit_empty_paths_never_take_the_reviewed_paths(task, monkeypatch):
    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt"])
    head = _git(repo, "rev-parse", "HEAD")

    _fresh, result, notes = _continue(task, monkeypatch, reference, paths=[])

    assert "GIT_NO_ATTRIBUTED_CHANGES" in result and notes == [], result
    assert _git(repo, "rev-parse", "HEAD") == head and _index(repo) == {}


@pytest.mark.parametrize("reverted", ["one", "all"])
def test_reviewed_paths_that_no_longer_differ_are_named_and_left_out(task, monkeypatch, reverted):
    """A reviewed path restored to HEAD is left out and named; nothing else is discovered in its place."""
    repo = task.repo_dir
    _baseline(task)
    for name in ("own.txt", "a.txt"):
        (repo / name).write_text(f"{name} change\n", encoding="utf-8")
    (repo / "local-qa.txt").write_text("private synthetic evidence\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt", "a.txt"])
    _git(repo, "checkout", "--", *(["a.txt"] if reverted == "one" else ["a.txt", "own.txt"]))
    head = _git(repo, "rev-parse", "HEAD")

    _fresh, result, notes = _continue(task, monkeypatch, reference)

    if reverted == "all":
        assert "GIT_NO_CHANGES" in result and "a.txt, own.txt" in result and notes == [], result
        assert _git(repo, "rev-parse", "HEAD") == head and _index(repo) == {}
        return
    assert _committed(repo) == {"own.txt": "M"}, result
    [(disclosure, _at)] = notes
    assert "reviewed but no longer different from HEAD: a.txt" in disclosure, disclosure
    assert "local-qa.txt" not in disclosure


def test_a_reviewed_path_that_is_now_foreign_is_refused_never_dropped(task, monkeypatch):
    """Reviewed before the task had a baseline; the baseline then records both paths as earlier dirt."""
    repo = task.repo_dir
    for name in ("own.txt", "foreign.txt"):
        (repo / name).write_text(f"{name} change\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt", "foreign.txt"])
    _baseline(task)
    head = _git(repo, "rev-parse", "HEAD")

    _fresh, result, _notes = _continue(task, monkeypatch, reference)

    assert "GIT_ATTRIBUTION_BLOCKED" in result and "foreign.txt, own.txt" in result, result
    assert _git(repo, "rev-parse", "HEAD") == head and _index(repo) == {}


@pytest.mark.parametrize("loss", ["record_missing", "binding_mismatch", "tree_pruned"])
def test_an_unavailable_reviewed_composition_asks_for_explicit_paths_before_staging(task, monkeypatch, loss):
    """Without its bound subject the reference names no composition: the call refuses before staging (the
    staged QA keeps its entry), and an explicit selection still continues without another review."""
    from ouroboros import review_ledger

    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    (repo / "local-qa.txt").write_text("private synthetic evidence\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt"])
    ledger, record_id = review_ledger.ledger_root(task), reference["review_record_id"]
    if loss == "record_missing":
        review_ledger.record_path(ledger, record_id).unlink()
    elif loss == "binding_mismatch":
        review_ledger.revise_record(ledger, record_id, lambda payload: {
            **payload, "fingerprints": {**payload["fingerprints"], "binding": "another-subject"}})
    else:  # Git's own pruning of the unreachable reviewed tree (the handback unstaged it)
        _git(repo, "reflog", "expire", "--expire=now", "--all")
        _git(repo, "prune", "--expire=now")
        tree = review_ledger.load_record(ledger, record_id)["subject"]["tree_sha"]
        assert subprocess.run(["git", "cat-file", "-e", f"{tree}^{{tree}}"], cwd=repo, capture_output=True).returncode != 0
    _git(repo, "add", "local-qa.txt")
    entries, head = _git(repo, "ls-files", "-s", "-z"), _git(repo, "rev-parse", "HEAD")

    _fresh, refused, notes = _continue(task, monkeypatch, reference)

    assert "REVIEWED_PATHS_UNAVAILABLE" in refused and "paths" in refused and notes == [], refused
    assert _git(repo, "ls-files", "-s", "-z") == entries and _git(repo, "rev-parse", "HEAD") == head
    _git(repo, "reset", "-q", "HEAD", "--", "local-qa.txt")

    _fresh, landed, notes = _continue(task, monkeypatch, reference, paths=["own.txt"])

    assert _committed(repo) == {"own.txt": "M"}, landed
    [(disclosure, _at)] = notes
    assert "reviewed tree is unavailable" in disclosure, disclosure


def test_the_reviewed_paths_keep_renames_deletions_and_literal_names(task, monkeypatch):
    repo = task.repo_dir
    _baseline(task)
    _git(repo, "mv", "old.txt", "new.txt")
    (repo / "gone.txt").unlink()
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    names = ["[ab].txt", "-lead.txt"] + ([] if sys.platform == "win32" else ["line\nbreak.txt"])
    for name in names:
        (repo / name).write_text("task file\n", encoding="utf-8")
    (repo / "local-qa.txt").write_text("private synthetic evidence\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["old.txt", "new.txt", "gone.txt", "own.txt", *names])

    _fresh, result, notes = _continue(task, monkeypatch, reference)

    assert _committed(repo) == {"old.txt": "D", "new.txt": "A", "gone.txt": "D", "own.txt": "M",
                                **{name: "A" for name in names}}, result
    [(disclosure, _at)] = notes
    assert "is exactly the reviewed tree" in disclosure, disclosure
    assert "local-qa.txt" not in _git(repo, "ls-files") and (repo / "local-qa.txt").is_file()


@pytest.mark.parametrize("case", ["omitted", "explicit_descendant", "new_file"])
def test_a_reviewed_file_now_a_directory_lands_only_reviewed_entries(task, monkeypatch, case):
    """Independent review, critical: a reviewed file is later replaced by a directory of local QA. Omitted paths land
    that exact reviewed entry, its deletion, and nothing the directory holds; a reviewed NEW file whose name now holds
    only a directory is no entry on either side, so it is named and left out. A selection naming the descendant, or
    the replaced name itself, keeps Git's own meaning of those paths."""
    repo, name = task.repo_dir, "new.txt" if case == "new_file" else "own.txt"
    _baseline(task)
    for reviewed in {"own.txt", name}:
        (repo / reviewed).write_text("reviewed change\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, sorted({"own.txt", name}))
    (repo / name).unlink()
    (repo / name).mkdir()
    (repo / name / "local-qa.txt").write_text("unreviewed local evidence\n", encoding="utf-8")
    named = {"explicit_descendant": [name, f"{name}/local-qa.txt"], "explicit_directory": [name]}.get(case)

    _fresh, result, notes = _continue(task, monkeypatch, reference, **({"paths": named} if named else {}))

    assert _committed(repo) == ({"own.txt": "M"} if case == "new_file" else {"own.txt": "D"} if not named
                                else {"own.txt": "D", "own.txt/local-qa.txt": "A"}), result
    if named:
        return
    assert (repo / name / "local-qa.txt").is_file() and "local-qa" not in _git(repo, "ls-files"), result
    [(disclosure, _at)] = notes
    assert ("reviewed but no longer different from HEAD: new.txt" if case == "new_file"
            else "changed since review: own.txt") in disclosure and "local-qa" not in disclosure, disclosure


def test_a_staged_unreviewed_path_refuses_the_continuation_unchanged(task, monkeypatch):
    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    (repo / "local-qa.txt").write_text("private synthetic evidence\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt"])
    _git(repo, "add", "local-qa.txt")
    entries, head = _git(repo, "ls-files", "-s", "-z"), _git(repo, "rev-parse", "HEAD")

    _fresh, result, _notes = _continue(task, monkeypatch, reference)

    assert "GIT_INDEX_OUTSIDE_SELECTION_BLOCKED" in result and "local-qa.txt" in result, result
    assert _git(repo, "ls-files", "-s", "-z") == entries and _git(repo, "rev-parse", "HEAD") == head


@pytest.mark.parametrize("compacted", ["before_the_call", "by_its_own_append", "old_writer_row_by_its_own_append"])
def test_a_compacted_review_source_keeps_its_continuation_and_author_record(task, monkeypatch, compacted):
    """A settled source outside the newest-50 history window keeps the explicit continuation through its exact
    settled record (#2587/#2590), whether it was compacted before the call or by the call's own history append,
    and the landed row keeps the author's decision naming that reference. An old writer's row there (still
    ``reviewing`` with its closed seat's start token, so never compacted) is repaired from that record first and
    then compacted by the call's own append, keeping the same continuation."""
    from ouroboros.review_state import CommitAttemptRecord, _utc_now, load_state, update_state
    from ouroboros.review_state_custody import _strip_attempt_heavy_payload

    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt"])
    source = load_state(task.drive_root).attempts[-1]

    def age(state):  # another task's paid rows are never evicted: the source falls outside the newest 50
        for number in range(1, 52):
            state.attempts.append(CommitAttemptRecord(  # newer than the source, so it is the one outside the window
                ts=_utc_now(), commit_message="other", status="blocked", task_id="another-task",
                repo_key=source.repo_key, tool_name="commit_reviewed", attempt=number, paid=True))
        own = next(row for row in state.attempts if row.attempt == source.attempt and row.task_id == task.task_id)
        if compacted == "before_the_call":
            _strip_attempt_heavy_payload(own)
        elif compacted == "old_writer_row_by_its_own_append":  # the pre-fix writer's shape: its phase and token stayed
            own.status, own.phase = "reviewing", "review"
            own.triad_raw_results[0]["pending_invocation_id"] = "inv-left-by-the-old-writer"
    update_state(task.drive_root, age)

    _fresh, result, _notes = _continue(task, monkeypatch, reference)

    assert _committed(repo) == {"own.txt": "M"}, result
    rows = [row for row in load_state(task.drive_root).attempts if row.task_id == task.task_id]
    kept = next(row for row in rows if row.attempt == source.attempt)
    assert kept.raw_stripped and (kept.status, kept.phase) == ("reviewed", "review_only"), kept
    landed = next(row for row in rows if row.status == "succeeded")
    assert landed.author_disposition.get("review_reference") == reference, landed.author_disposition


def _rejected_review(task, monkeypatch, *, operation=True):
    """A review that FAILs through the public tool, returned before Git; ``operation``: its seat names its operation,
    as every production seat does (a record without it proves no settlement)."""
    from ouroboros.review_dispatch import invoke_review_paid_stamp
    from tests.test_review_commit_landing import REJECTING
    from tests.test_review_ledger import CRITICAL

    seats = [{**REJECTING[0], **({"operation_id": f"op-critic-{uuid.uuid4().hex[:12]}", "operation_state": "settled"}
                                 if operation else {})}]

    def rejected(ctx, *_a, **_kw):
        invoke_review_paid_stamp(ctx._review_paid_stamp)
        ctx._last_triad_raw_results = seats
        ctx._last_review_critical_findings = [CRITICAL]
        return "Critical feedback", None, "critical_findings", []
    monkeypatch.setattr(git, "_run_parallel_review", rejected)
    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *_a, **_kw: None)
    monkeypatch.setattr(git, "_post_commit_result", lambda *_a, **_kw: None)
    monkeypatch.setattr(git, "_auto_push", lambda *_a, **_kw: "")
    return git._repo_commit_push(task, "candidate", paths=["own.txt"], skip_advisory_review=True)


@pytest.mark.parametrize("evidence", ["settled_record", "record_naming_no_operation"])
def test_a_compacted_attempt_collected_with_its_exact_bytes_returns_its_outcome_without_rebuilding_custody(
        task, monkeypatch, evidence):
    """Independent review (regression surface): a FAIL whose attempt row history compaction stripped, then
    collected through its reference with the exact reviewed bytes staged, returns its whole recorded outcome
    read-only from its bound settled record (every seat's answer). No custody is rebuilt from the stripped row, the
    FAIL is never rewritten (it became QUORUM_FAILED), nothing is dispatched, staged or committed. A record whose
    seat names no operation proves nothing: the reference is refused, the record untouched."""
    from ouroboros import review_ledger
    from ouroboros.review_state import load_state, update_state
    from ouroboros.review_state_custody import _strip_attempt_heavy_payload
    from ouroboros.tools.review_collection import reference_for

    _baseline(task)
    (task.repo_dir / "own.txt").write_text("change\n", encoding="utf-8")
    first = _rejected_review(task, monkeypatch, operation=evidence == "settled_record")
    source = load_state(task.drive_root).attempts[-1]
    ledger = review_ledger.ledger_root(task)
    record = review_ledger.load_record(ledger, source.review_record_id)
    assert record["verdict"]["aggregate"] == "FAIL", (first, record["verdict"])
    reference = reference_for(record, source)
    update_state(task.drive_root, lambda state: _strip_attempt_heavy_payload(state.attempts[-1]))
    assert load_state(task.drive_root).attempts[-1].raw_stripped
    _git(task.repo_dir, "add", "own.txt")
    assert git._fingerprint_staged_diff(task.repo_dir)["fingerprint"] == source.pre_review_fingerprint
    head, index = _git(task.repo_dir, "rev-parse", "HEAD"), _git(task.repo_dir, "ls-files", "-s")
    fresh = ToolContext(repo_dir=task.repo_dir, drive_root=task.drive_root, task_id=task.task_id)
    fresh.branch_dev = task.branch_dev
    monkeypatch.setattr(git, "_run_parallel_review", lambda *_a, **_kw: pytest.fail("reading an old outcome buys nothing"))

    result = git._commit_reviewed(fresh, review_reference=reference)

    assert _git(task.repo_dir, "rev-parse", "HEAD") == head and _git(task.repo_dir, "ls-files", "-s") == index, result
    assert review_ledger.load_record(ledger, source.review_record_id)["verdict"] == record["verdict"], result
    assert "REVIEW_CUSTODY_LOST" not in result
    if evidence == "settled_record":
        assert result.startswith("Review outcome already settled, returned read-only: its attempt row was compacted"), result
        shown = json.JSONDecoder().raw_decode(result, result.index("{"))[0]
        assert shown["aggregate"] == "FAIL" and shown["review_reference"] == {**reference, "shown_outcomes": shown["review_reference"]["shown_outcomes"]}, shown
        assert [row["seat_id"] for row in shown["rows"]] == ["critic"] and shown["findings"]["critical_findings"], shown
    else:
        assert "missing or no longer has its exact evidence" in result, result


def _reshape(task, attempt_no, rows, *, record_seats=(), aggregate=None, **fields):
    """The persisted shape an incident left (synthetic, no owner data): attempt ``attempt_no``'s roster and fields,
    and extra seats (and verdict word) on its bound ledger record."""
    from ouroboros import review_ledger
    from ouroboros.review_state import update_state

    def shape(state):
        row = next(item for item in state.attempts if item.attempt == attempt_no and item.tool_name == "commit_reviewed")
        row.triad_raw_results = rows
        for name, value in fields.items():
            setattr(row, name, value)
        return row.review_record_id
    record_id = update_state(task.drive_root, shape)

    def seats(payload):
        verdict = {**payload["verdict"], **({"aggregate": aggregate} if aggregate else {})}
        return {**payload, "rows": [*payload["rows"], *record_seats], "verdict": verdict}
    review_ledger.revise_record(review_ledger.ledger_root(task), record_id, seats)


@pytest.mark.parametrize(("shape", "mode"), [
    ("landed_late_settled_token", "cyber_pro"),
    ("quorum_failed_unsent_and_late_token", "pro"),
    ("terminal_adviser_token", "cyber_pro"),
    ("live_adviser", "pro"),
])
def test_a_finished_review_holding_a_stale_start_token_admits_the_authors_next_intent(task, monkeypatch, request,
                                                                                      shape, mode):
    """Three incidents of 2026-11-04 (synthetic shapes): a finished commit review whose row kept a seat's start token
    after that seat's terminal outcome (a landed late_settled PASS; a QUORUM_FAILED wave with an unsent seat beside a
    late_settled one; an additional adviser's terminal row) read as live custody, so the author's next, different
    intent was refused (Cyber "this other intent waits", Blocking REVIEWED_ATTEMPT_IN_PROGRESS). A settled seat's
    leftover token now holds nothing (#2710), so the new intent buys its own panel; the old verdict, history text
    and landing stay. A still-running adviser keeps its own custody yet holds nothing."""
    from ouroboros import config, review_checking_prune, review_ledger
    from ouroboros.review_state import _attempt_has_active_review_custody, load_state
    from ouroboros.tools.review_subject import checkout_token

    config.reset_runtime_mode_baseline_for_tests()
    config.initialize_runtime_mode_baseline(mode)
    request.addfinalizer(config.reset_runtime_mode_baseline_for_tests)
    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    calls = []
    reference = _advisory_review(task, monkeypatch, ["own.txt"], calls=calls)
    if shape == "landed_late_settled_token":
        _continue(task, monkeypatch, reference)
        assert _committed(repo) == {"own.txt": "M"}
    source = next(row for row in load_state(task.drive_root).attempts if row.attempt == reference["attempt"])
    critic = dict(source.triad_raw_results[0])
    late_token = {"status": "ok", "operation_state": "late_settled", "late_result_pending": False,
                  "pending_invocation_id": "inv-left-on-a-finished-seat", "usage": {}}
    seat = review_ledger.load_record(review_ledger.ledger_root(task), source.review_record_id)["rows"][0]
    adviser_seat = {**seat, "seat_id": "adviser", "operation_id": "op-adviser", "additional": True}
    adviser = {"slot_id": "adviser", "model_id": "adviser-model", "operation_id": "op-adviser",
               "review_plan": {"additional": True}}
    if shape == "landed_late_settled_token":
        _reshape(task, source.attempt, [{**critic, **late_token}], block_reason="author_decision_required",
                 block_details="⚠️ REVIEW_PENDING: physical reviewer work remains in flight.")
    elif shape == "quorum_failed_unsent_and_late_token":
        unsent = {"slot_id": "astra", "model_id": "astra-model", "status": "not_dispatched",
                  "operation_state": "not_dispatched", "operation_id": "op-astra", "late_result_pending": False}
        _reshape(task, source.attempt, [unsent, {**critic, **late_token}], aggregate="QUORUM_FAILED", record_seats=[
            {**seat, "seat_id": "astra", "operation_id": "op-astra", "status": "not_dispatched",
             "operation_state": "not_dispatched"}], block_reason="review_quorum",
            block_details="⚠️ REVIEW_PENDING: physical reviewer work remains in flight.")
    elif shape == "terminal_adviser_token":
        _reshape(task, source.attempt, [critic, {**adviser, **late_token}], record_seats=[adviser_seat])
    else:
        live = {"status": "in_flight", "operation_state": "in_flight", "late_result_pending": True,
                "pending_invocation_id": "inv-adviser-running"}
        _reshape(task, source.attempt, [critic, {**adviser, **live}], record_seats=[
            {**adviser_seat, "status": "pending", "operation_state": "in_flight"}])
    before = next(row for row in load_state(task.drive_root).attempts if row.attempt == source.attempt)
    verdict = review_ledger.load_record(review_ledger.ledger_root(task), source.review_record_id)["verdict"]
    assert _attempt_has_active_review_custody(before) == (shape == "live_adviser"), "only a running seat holds"
    (repo / "a.txt").write_text("the author's next intent\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD")

    result = _commit(task, monkeypatch, paths=["a.txt"], calls=calls, land=mode == "pro")

    assert "this other intent waits" not in result and "REVIEWED_ATTEMPT_IN_PROGRESS" not in result, result
    assert len(calls) == 2 and calls[-1] == {"a.txt": "M"}, "the new intent got its own panel"
    if mode == "pro":
        assert _committed(repo) == {"a.txt": "M"} and _git(repo, "rev-parse", "HEAD") != head, result
    else:
        assert result.startswith("Review outcome returned before commit") and _git(repo, "rev-parse", "HEAD") == head
    after = next(row for row in load_state(task.drive_root).attempts if row.attempt == source.attempt)
    assert (after.status, after.phase, after.block_details) == (before.status, before.phase, before.block_details)
    assert review_ledger.load_record(review_ledger.ledger_root(task), source.review_record_id)["verdict"] == verdict
    running = [row.get("pending_invocation_id") for row in after.triad_raw_results if row.get("pending_invocation_id")]
    if shape == "live_adviser":
        assert running == ["inv-adviser-running"] and _attempt_has_active_review_custody(after)
        active, _owners = review_checking_prune._review_rounds(task.drive_root)
        assert checkout_token(after.review_retry_key, task_id=task.task_id) in active, "its checkout stays held"
    else:
        assert running == ["inv-left-on-a-finished-seat"] and not _attempt_has_active_review_custody(after), running


def test_a_compacted_source_whose_record_names_no_counted_seat_continues_nothing(task, monkeypatch):
    """A record with no counted seat proves no settlement, whatever ``counted_pending`` says of an empty roster: a
    compacted source bound to such a record is refused for the explicit continuation before anything is staged, and
    nothing is committed or bought."""
    from ouroboros import review_ledger
    from ouroboros.review_state import load_state, update_state
    from ouroboros.review_state_custody import _strip_attempt_heavy_payload

    repo = task.repo_dir
    _baseline(task)
    (repo / "own.txt").write_text("product change\n", encoding="utf-8")
    reference = _advisory_review(task, monkeypatch, ["own.txt"])
    update_state(task.drive_root, lambda state: _strip_attempt_heavy_payload(state.attempts[-1]))
    assert load_state(task.drive_root).attempts[-1].raw_stripped
    review_ledger.revise_record(review_ledger.ledger_root(task), reference["review_record_id"],
                                lambda payload: {**payload, "rows": []})
    head, index = _git(repo, "rev-parse", "HEAD"), _git(repo, "ls-files", "-s")

    _fresh, result, _notes = _continue(task, monkeypatch, reference)

    assert "missing or no longer has its exact evidence" in result, result
    assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "ls-files", "-s") == index


# --- #2715: a staged merge keeps its native state through every exit and lands with its parents --------------

_MERGE_STATE = ("MERGE_HEAD", "MERGE_MODE", "MERGE_MSG")


def _merge_state(repo: pathlib.Path) -> dict:
    """What Git keeps for a merge in progress, byte for byte: it alone makes the next commit a merge."""
    git_dir = pathlib.Path(_git(repo, "rev-parse", "--absolute-git-dir").strip())
    return {name: (git_dir / name).read_bytes() if (git_dir / name).exists() else None for name in _MERGE_STATE}


def _staged_merge(ctx, shape: str, *, before_merge=None) -> list:
    """A contributor's commit merged ``--no-ff --no-commit`` onto the commit branch, as ``stage_pr_merge`` leaves
    it; returns the ordered parents its commit must keep. ``ancestor`` leaves the commit branch at the fork point,
    so only MERGE_MODE's ``no-ff`` keeps both parents; ``diverged`` moves the branch on first."""
    repo = ctx.repo_dir
    _git(repo, "checkout", "-q", "-b", "contribution")
    (repo / "contrib").mkdir()
    (repo / "contrib" / "feature.txt").write_bytes(b"contributed\n")
    _git(repo, "add", "contrib/feature.txt")
    _git(repo, "-c", "user.name=Contributor", "-c", "user.email=contrib@example.invalid", "commit", "-qm", "contribution")
    _git(repo, "checkout", "-q", ctx.branch_dev)
    if shape == "diverged":
        (repo / "b.txt").write_text("the commit branch moved on\n", encoding="utf-8")
        _git(repo, "commit", "-qam", "the commit branch moves on")
    if before_merge is not None:
        before_merge()
    parents = [_git(repo, "rev-parse", "HEAD").strip(), _git(repo, "rev-parse", "contribution").strip()]
    _git(repo, "merge", "-q", "--no-ff", "--no-commit", "contribution")
    assert _merge_state(repo)["MERGE_MODE"] == b"no-ff"
    return parents


def _assert_landed_merge(repo: pathlib.Path, parents: list, result: str) -> None:
    commit = _git(repo, "rev-parse", "HEAD").strip()
    assert "OK: committed" in result and commit not in parents, result
    assert _git(repo, "rev-list", "--parents", "-n", "1", commit).split()[1:] == parents
    assert _git(repo, "log", "-1", "--format=%an <%ae>", f"{commit}^2").strip() == "Contributor <contrib@example.invalid>"
    assert _git(repo, "show", f"{commit}:contrib/feature.txt") == "contributed\n"
    assert _merge_state(repo) == dict.fromkeys(_MERGE_STATE)  # the merge commit consumed it


def _public_door():
    return next(tool.handler for tool in git.get_tools() if tool.name == "commit_reviewed")


@pytest.mark.parametrize(("selection", "cwd"), [("whole_tree", "."), ("whole_tree", "contrib"), ("selected", ".")])
def test_unstaging_resets_the_staged_paths_and_keeps_a_staged_merge(task, selection, cwd):
    """Both unstaging forms keep MERGE_HEAD, MERGE_MODE and MERGE_MSG byte for byte: the whole-tree form is a path
    reset naming ``:/``, so from a subdirectory it still resets the whole index; an own record writes back exactly
    the entries it changed, here both paths as they were before it staged them. Files stay as they are."""
    from types import SimpleNamespace

    from ouroboros.tools.git_plumbing import WHOLE_INDEX

    repo = task.repo_dir
    orig = index_entries(repo, ["a.txt", "contrib/feature.txt"])  # before any staging: contrib/ has no entry
    _staged_merge(task, "diverged")
    (repo / "a.txt").write_text("also staged\n", encoding="utf-8")
    _git(repo, "add", "a.txt")
    merging = _merge_state(repo)
    assert _index(repo) == {"a.txt": "M", "contrib/feature.txt": "A"}
    after = index_entries(repo, ["a.txt", "contrib/feature.txt"])
    staged = WHOLE_INDEX if selection == "whole_tree" else OwnStaging(
        _head_identity(repo), "", {path: (orig.get(path), orig.get(path), entry) for path, entry in after.items()})

    git._unstage_candidate(SimpleNamespace(repo_dir=repo / cwd, _staged_selection=staged))

    assert _index(repo) == {} and _merge_state(repo) == merging
    assert (repo / "a.txt").read_text(encoding="utf-8") == "also staged\n"
    assert (repo / "contrib" / "feature.txt").read_text(encoding="utf-8") == "contributed\n"


def test_a_pathless_reset_drops_a_staged_merge(task):
    """The negative control of the test above, on this Git: the command the whole-tree unstage used to run."""
    _staged_merge(task, "diverged")
    _git(task.repo_dir, "reset", "-q", "HEAD")
    assert _merge_state(task.repo_dir) == dict.fromkeys(_MERGE_STATE)


@pytest.mark.parametrize("text_newline", [None, "\r\n"])
def test_the_managed_repair_after_the_shared_unstage_keeps_its_target(task, monkeypatch, text_newline):
    """The managed resolver shares the whole-tree unstage and then re-asserts its target MERGE_HEAD: the target
    stays, and MERGE_MODE and MERGE_MSG now survive beside it."""
    from types import SimpleNamespace

    import supervisor.git_ops as git_ops
    from ouroboros.tools.git_plumbing import WHOLE_INDEX
    from supervisor.update_merge import reestablish_merge_head

    repo = task.repo_dir
    head, target = _staged_merge(task, "diverged")
    merging = _merge_state(repo)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    tx = {"pre_update_sha": head, "pre_update_branch": task.branch_dev, "target_sha": target}
    if text_newline is not None:
        # Model Windows text-mode translation on any host; Git itself wrote the baseline bytes.
        original_open = pathlib.Path.open

        def open_with_platform_newline(path, mode="r", *args, **kwargs):
            if path.name == "MERGE_HEAD" and mode == "w" and kwargs.get("newline") is None:
                kwargs["newline"] = text_newline
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "open", open_with_platform_newline)

    git._unstage_candidate(SimpleNamespace(repo_dir=repo, _staged_selection=WHOLE_INDEX))
    marker = repo / ".git" / "MERGE_HEAD"
    marker.write_bytes(b"unrecognized existing marker\n")
    reestablish_merge_head(tx)
    assert marker.read_bytes() == b"unrecognized existing marker\n"
    marker.unlink()
    reestablish_merge_head({**tx, "pre_update_branch": "unrelated"})
    assert not marker.exists()
    reestablish_merge_head(tx)
    assert _merge_state(repo) == merging and merging["MERGE_HEAD"] == f"{target}\n".encode()


@pytest.mark.parametrize("shape", ["diverged", "ancestor"])
def test_a_staged_merge_lands_with_both_parents_on_the_first_call(task, monkeypatch, shape):
    """The reported path: a staged merge, then one passing public commit_reviewed. A preparation that drops the
    merge before the fingerprint lets Git commit one parent, and the binding then agrees with it."""
    parents = _staged_merge(task, shape)
    _assert_landed_merge(task.repo_dir, parents, _commit(task, monkeypatch, door=_public_door()))


@pytest.mark.parametrize("staging", ["whole_tree", "selected", "attributed"])
@pytest.mark.parametrize("shape", ["diverged", "ancestor"])
def test_a_staged_merge_survives_each_refusing_exit_and_lands_with_its_parents(task, monkeypatch, shape, staging):
    """Through the public commit_reviewed handler, real Git throughout: a red tests preflight, a FAIL returned before
    Git and its identical retry (the same outcome collected again) each leave the merge's staged entry, which no call
    staged (#3544), and keep MERGE_HEAD,
    MERGE_MODE and MERGE_MSG byte for byte; the rebutted retry's PASS, continued by the author, lands one commit with
    the reviewed ordered parents and the contributor's commit as its second parent. Omitted paths stage the whole tree without a baseline, or the task's
    attributed paths with a baseline taken before the merge; named paths stage just those."""
    repo, door = task.repo_dir, _public_door()
    parents = _staged_merge(task, shape, before_merge=(lambda: _baseline(task)) if staging == "attributed" else None)
    merging = _merge_state(repo)
    paths = ["contrib/feature.txt"] if staging == "selected" else None

    exits = [_commit(task, monkeypatch, paths, tests=lambda *_a, **_kw: "1 failed", door=door),
             _commit(task, monkeypatch, paths, verdict="FAIL", door=door),
             _commit(task, monkeypatch, paths, verdict="FAIL", door=door)]

    returned = "Review outcome returned before commit"
    for result, marker in zip(exits, ("1 failed", returned, returned)):
        assert marker in result, result
    assert _git(repo, "rev-parse", "HEAD").strip() == parents[0] and _index(repo) == {"contrib/feature.txt": "A"}
    assert _merge_state(repo) == merging
    landed = _commit(task, monkeypatch, paths, door=door, review_rebuttal="the inert critic's finding is answered")
    _assert_landed_merge(repo, parents, landed)


@pytest.mark.parametrize("staging", ["whole_tree", "selected"])
@pytest.mark.parametrize("shape", ["diverged", "ancestor"])
def test_an_advisory_handback_keeps_the_merge_for_the_authors_continuation(task, monkeypatch, shape, staging):
    """Advisory returns the outcome before Git and unstages; the author's continuation, from a fresh context through
    the same public handler, prepares the branch again, buys no reviewer and lands the reviewed parents."""
    repo, door = task.repo_dir, _public_door()
    parents = _staged_merge(task, shape)
    merging = _merge_state(repo)
    paths = ["contrib/feature.txt"] if staging == "selected" else None

    first = _commit(task, monkeypatch, paths, door=door, land=False)

    assert first.startswith("Review outcome returned before commit"), first
    assert _merge_state(repo) == merging and _git(repo, "rev-parse", "HEAD").strip() == parents[0]
    reference = json.loads(next(line for line in first.splitlines() if line.startswith("{")))["review_reference"]
    _fresh, landed, _notes = _continue(task, monkeypatch, reference, door=door, **({"paths": paths} if paths else {}))
    _assert_landed_merge(repo, parents, landed)


def test_an_ordinary_commit_on_the_current_branch_keeps_one_parent(task, monkeypatch):
    """The positive control of the merge cases: without a merge the same public path lands one parent."""
    repo = task.repo_dir
    head = _git(repo, "rev-parse", "HEAD").strip()
    (repo / "own.txt").write_text("ordinary change\n", encoding="utf-8")

    result = _commit(task, monkeypatch, door=_public_door())

    commit = _git(repo, "rev-parse", "HEAD").strip()
    assert "OK: committed" in result and _git(repo, "rev-list", "--parents", "-n", "1", commit).split()[1:] == [head]


# --- #3544: what the index already holds is reviewed, kept through every exit and landed --------------------------

def _gate(repo: pathlib.Path, seen: list, verdict=None):
    """A tests preflight stand-in that records the staged ``own.txt`` it ran over."""
    def tests(*_a, **_kw):
        seen.append(_git(repo, "show", ":own.txt"))
        return verdict
    return tests


@pytest.mark.parametrize("paths", [None, ["own.txt"]])
@pytest.mark.parametrize("disk", [b"on disk C\n", b"base\n"])  # a third version, or HEAD's own bytes
def test_a_prestaged_version_is_never_silently_reviewed_over_newer_edits(task, monkeypatch, disk, paths):
    """#5180 over #3544: a staged B whose working file differs stops a new wave at $0 before any staging or test, the
    index and file unchanged; ``stage_working_files`` reviews the working bytes, every exit without a commit (a red
    tests gate, a FAIL) returns the index to B exactly, never to HEAD, and the continuation lands the working bytes."""
    repo, seen = task.repo_dir, []
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "own.txt").write_bytes(disk)
    staged = _git(repo, "ls-files", "-s", "own.txt")

    refused = _commit(task, monkeypatch, paths, tests=_gate(repo, seen))
    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused and "own.txt" in refused and seen == [], refused
    assert _git(repo, "ls-files", "-s", "own.txt") == staged and _index(repo) == {"own.txt": "M"}
    assert not (repo / ".gitignore").exists()  # nothing written before the refusal
    for result in (_commit(task, monkeypatch, paths, tests=_gate(repo, seen, "1 failed"), stage_working_files=True),
                   _commit(task, monkeypatch, paths, verdict="FAIL", tests=_gate(repo, seen), stage_working_files=True)):
        assert _git(repo, "ls-files", "-s", "own.txt") == staged and (repo / "own.txt").read_bytes() == disk, result
    assert seen == ([disk.decode()] * 2 if disk != b"base\n" or paths is None else [])  # HEAD's bytes: no change
    if disk != b"base\n":
        landed = _commit(task, monkeypatch, paths, tests=_gate(repo, seen), stage_working_files=True,
                         review_rebuttal="the inert critic's finding is answered")
        assert "OK: committed" in landed and _committed(repo)["own.txt"] == "M", landed
        assert _git(repo, "show", "HEAD:own.txt") == disk.decode()
        assert not _kept_refs(repo), "the verified landing supersedes the saved partial staging"


def test_flags_intents_and_binaries_stay_and_a_later_hand_wins(task, monkeypatch):
    """A whole-tree call's red tests gate leaves an intent-to-add, a skip-worktree and an assume-unchanged entry with
    their flags and a binary the owner staged; of what the call staged, an entry the owner re-staged or flagged during
    the tests stays as the owner left it, and only the rest is undone."""
    repo = task.repo_dir
    (repo / "intent.txt").write_text("intended\n", encoding="utf-8")
    _git(repo, "add", "-N", "intent.txt")
    _git(repo, "update-index", "--skip-worktree", "gone.txt")
    _git(repo, "update-index", "--assume-unchanged", "old.txt")
    (repo / "native.so").write_bytes(b"\0owner's build")
    _git(repo, "add", "-f", "native.so")
    for name in ("gone.txt", "old.txt", "a.txt", "b.txt", "own.txt"):
        (repo / name).write_text("changed on disk\n", encoding="utf-8")
    held = index_entries(repo, ["intent.txt", "gone.txt", "old.txt", "native.so"])

    def late_hand(*_a, **_kw):
        (repo / "a.txt").write_bytes(b"the owner's later version\n")
        _git(repo, "add", "a.txt")
        _git(repo, "update-index", "--assume-unchanged", "b.txt")
        return "1 failed"

    result = _commit(task, monkeypatch, tests=late_hand)

    assert "1 failed" in result and index_entries(repo, list(held)) == held, result
    assert _index(repo) == {"native.so": "A", "a.txt": "M", "b.txt": "M"}
    assert _git(repo, "show", ":a.txt") == "the owner's later version\n"
    assert "+assume-unchanged" in index_entries(repo, ["b.txt"])["b.txt"]


@pytest.mark.parametrize("case", ["peer", "resumed", "moved", "moved_unnamed"])
def test_an_exact_rejoin_syncs_and_adds_nothing(task, monkeypatch, case):
    """A collected peer whose subject did not move under the lock, or a resumed call, runs no release sync and no add:
    the index stays byte for byte and the record carries the open wave's own staging. A peer whose file moved after
    it was matched stages it as a new subject over that staging, unless the call relies on an uncertain path it did
    not name: then the typed refusal comes before any sync or add."""
    from ouroboros.tools import patch_staging
    from ouroboros.tools.git_review_cycle import _stage_candidate_for_review

    repo = task.repo_dir
    orig = index_entries(repo, ["own.txt"])["own.txt"]
    (repo / "own.txt").write_text("reviewed\n", encoding="utf-8")
    _git(repo, "add", "own.txt")
    held = index_entries(repo, ["own.txt"])["own.txt"]
    attribution = None
    if case == "moved_unnamed":
        (repo / "maybe.txt").write_text("uncertain\n", encoding="utf-8")
        _git(repo, "add", "maybe.txt")
        attribution = {"candidates": ["own.txt"], "uncertain": ["maybe.txt"], "selection": {"explicit_uncertain": []}}
    if case != "peer":
        (repo / "own.txt").write_bytes(b"moved after the peer was matched\n")
    task._own_staging_tail = OwnStaging(_head_identity(repo), "open-wave", {"own.txt": (orig, held, held)})
    _wave_rows(task, "open-wave", "reviewing")  # the tail's own wave, still open
    task._review_resume_pending = case == "resumed"
    task._review_collected_peer = None if case == "resumed" else object()
    synced, adds, git_paths, run_cmd = [], [], patch_staging._git_paths, git.run_cmd
    monkeypatch.setattr(commit_admission, "auto_sync_release_metadata_if_needed",
                        lambda *a, **kw: synced.append(a) or [])
    monkeypatch.setattr(patch_staging, "_git_paths", lambda target, args, names, *rest: (
        adds.append(names) if "add" in args else None) or git_paths(target, args, names, *rest))
    monkeypatch.setattr(git, "run_cmd", lambda cmd, *a, **kw: (adds.append(cmd) if "add" in cmd else None) or run_cmd(
        cmd, *a, **kw))
    entries = _git(repo, "ls-files", "-s", "-z")

    classified, _snapshot, refused = _stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=attribution)

    if case == "moved_unnamed":
        assert "REVIEW_SELECTION_CHANGED_BLOCKED" in refused["message"] and "maybe.txt" in refused["message"]
    if case != "moved":
        assert synced == adds == [] and _git(repo, "ls-files", "-s", "-z") == entries
    if case in {"peer", "resumed"}:  # a rejoin notes a working file its wave did not read, and stages nothing
        assert refused is None and classified == ["own.txt"] and task._index_drift == ([] if case == "peer" else
                                                                                        ["own.txt"])
        assert task._staged_selection == OwnStaging(_head_identity(repo), "open-wave", {"own.txt": (orig, held, held)})
    if case == "moved":
        assert refused is None and synced and adds == [["own.txt"]]
        assert _git(repo, "show", ":own.txt") == "moved after the peer was matched\n"
        moved = index_entries(repo, ["own.txt"])["own.txt"]
        assert task._staged_selection == OwnStaging(_head_identity(repo), "open-wave", {"own.txt": (orig, held, moved)})


@pytest.mark.parametrize("case", ["head_moved", "foreign_lock"])
def test_an_exit_that_cannot_prove_its_staging_leaves_the_index(task, monkeypatch, case):
    """A red tests gate undoes nothing once HEAD moved under the call (another file committed during the tests), and a
    foreign ``index.lock`` is neither removed nor written around: the call's staging stays."""
    repo, lock = task.repo_dir, task.repo_dir / ".git" / "index.lock"
    (repo / "own.txt").write_bytes(b"the call's change\n")

    def tests(*_a, **_kw):
        if case == "head_moved":
            (repo / "late.txt").write_text("late\n", encoding="utf-8")
            _git(repo, "add", "late.txt")
            _git(repo, "commit", "-qm", "late", "--", "late.txt")
        else:
            lock.write_bytes(b"another Git\n")
        return "1 failed"

    sentinel = object()
    token = _install_tool_result_sidecar(task, sentinel)
    try:
        result = _commit(task, monkeypatch, paths=["own.txt"], tests=tests)
        typed = _published_tool_result(task, sentinel)
    finally:
        _restore_tool_result_sidecar(token)

    assert "1 failed" in result and (not lock.exists() if case == "head_moved" else lock.read_bytes() == b"another Git\n")
    lock.unlink(missing_ok=True)
    assert _git(repo, "show", ":own.txt") == "the call's change\n" and _index(repo) == {"own.txt": "M"}
    # The caller reads what the exit did not undo and why, beside the unchanged outcome (status and code kept).
    head, warning = result.split("\n\n---\n⚠️ GIT_WARNING (reset): ")
    assert "1 failed" in head and (typed is sentinel or typed.text == result), typed  # a typed result stays paired
    assert warning == ("HEAD moved during this call, so its staging of own.txt was left in the index as it is; compare "
                       "it with the new HEAD before staging again." if case == "head_moved" else warning)
    if case == "foreign_lock":
        assert warning.startswith("Git refused to undo this call's staging (") and "index.lock" in warning, warning
        assert warning.endswith("the index still holds the staging of own.txt; no lock was removed or worked "
                                "around."), warning


@pytest.mark.parametrize("flow", ["commit", "review_only"])
def test_a_returned_outcome_names_the_staging_a_foreign_lock_kept(task, monkeypatch, flow):
    """The reviewed outcome still comes back (a commit's with its ``review_reference``) when a foreign
    ``index.lock`` appears at the exit's undo; the caller reads, once, what the index still holds. The operator's
    review-only cycle (``scripts/run_external_review.py``; public ``review_change`` stages nothing) builds its index
    sentence from that cleanup, never saying the index was unstaged."""
    repo, lock = task.repo_dir, task.repo_dir / ".git" / "index.lock"
    (repo / "own.txt").write_bytes(b"the call's change\n")
    from ouroboros.tools import git_review_cycle

    settle = git._settle_own_staging  # the lock appears after the reviewed bytes were fingerprinted (``write-tree``)
    for module in (git, git_review_cycle):
        monkeypatch.setattr(module, "_settle_own_staging", lambda ctx, **kw: (
            kw.get("retain") or lock.write_bytes(b"another Git\n"), settle(ctx, **kw))[1])
    door = None if flow == "commit" else lambda ctx, message, paths=None, **_kw: (
        git._run_non_committing_review_cycle(ctx, message, paths=paths)["message"])

    result = _commit(task, monkeypatch, paths=["own.txt"], door=door, land=False)

    assert lock.read_bytes() == b"another Git\n", result
    lock.unlink()
    assert _git(repo, "show", ":own.txt") == "the call's change\n" and _index(repo) == {"own.txt": "M"}
    head, warning = result.split("\n\n---\n⚠️ GIT_WARNING (reset): ")
    assert warning.startswith("Git refused to undo this call's staging (") and "index.lock" in warning, warning
    assert "still holds the staging of own.txt" in warning and "none of its paths" not in warning, warning
    if flow == "commit":
        assert returned_reference(head)["review_record_id"], head
    else:
        assert head == ("Review-only cycle passed. Commit was not created, and this call's staging was not all "
                        "undone (see below)."), head


@pytest.mark.parametrize("rows,owns", [
    ([("reviewed", "review_only", False)], "closed"),
    ([("blocked", "preflight", False)], ""),  # another terminal row proves no handed-back outcome
    ([("failed", "review", False)], ""),
    ([("reviewed", "review_only", False), ("reviewed", "review_only", False)], ""),  # collected or ambiguous
    ([("reviewed", "late_wait", True)], "open"),
    ([("reviewed", "review_only", False, "other")], ""),
    ([("reviewed", "review_only", False, "legacy")], ""),
    ([("reviewed", "review_only", False, "spent")], ""),
])
def test_only_one_handed_back_outcome_proves_a_closed_wave(task, rows, owns):
    """A tail is closed only on exactly one row of its task and record, ``reviewed`` in ``review_only`` with no
    custody; an open late_wait keeps its staging carried; anything else proves nothing (#3544)."""
    from ouroboros import review_state
    from ouroboros.tools.git_plumbing import _wave_owns_staging

    attempts = []
    for number, (status, phase, active, *kind) in enumerate(rows, 1):
        row = dict(review_record_id="rec", task_id=task.task_id, status=status, phase=phase,
                   late_result_pending=active, attempt=number)
        if kind != ["legacy"]:  # the durable decoder defaults old rows, but cannot invent their checkout
            row["repo_key"] = review_state.make_repo_key(task.repo_dir if kind != ["other"] else task.drive_root)
        if kind == ["spent"]:
            row["staging_handback_consumed"] = True
        attempts.append(row)
    state_file = task.drive_root / "state" / "advisory_review.json"
    state_file.parent.mkdir()
    state_file.write_text(json.dumps({"attempts": attempts}), encoding="utf-8")

    assert _wave_owns_staging(task, "rec") == owns


def test_a_partly_refused_undo_says_what_the_reread_index_holds(task, monkeypatch):
    """Git may write one of the undo's steps before refusing the next: the warning names the entry that is neither
    the call's staging nor its earlier state, never "none of its paths", and claims nothing it did not reread."""
    from ouroboros.tools import patch_staging

    repo = task.repo_dir
    (repo / "own.txt").write_text("the call's change\n", encoding="utf-8")

    def partly(top, names, _entries):
        blob = subprocess.run(["git", "hash-object", "-w", "--stdin"], cwd=top, input=b"partly\n", check=True,
                              capture_output=True).stdout.decode().strip()
        _git(top, "update-index", "--cacheinfo", f"100644,{blob},own.txt")
        return "the flag step failed"

    def tests(*_a, **_kw):
        monkeypatch.setattr(patch_staging, "restore_index", partly)
        return "1 failed"

    result = _commit(task, monkeypatch, paths=["own.txt"], tests=tests)

    warning = result.split("\n\n---\n⚠️ GIT_WARNING (reset): ")[1]
    assert warning == ("Git refused to undo this call's staging (the flag step failed); own.txt only partly returned "
                       "to its earlier entry; no lock was removed or worked around."), warning
    assert _git(repo, "show", ":own.txt") == "partly\n"


def test_a_refused_recreated_deletion_returns_to_the_staged_deletion(task, monkeypatch):
    """#2417 is the staged entry a selection does re-stage; a refusal returns it to the deletion the index held."""
    repo = task.repo_dir
    _git(repo, "rm", "-q", "gone.txt")
    (repo / "gone.txt").write_bytes(b"recreated\n")

    result = _commit(task, monkeypatch, paths=["gone.txt"], tests=lambda *_a, **_kw: "1 failed")

    assert "1 failed" in result and _index(repo) == {"gone.txt": "D"}, result
    assert (repo / "gone.txt").read_bytes() == b"recreated\n"


def test_a_carrier_the_sync_rewrote_returns_to_its_staged_version_on_refusal(task, monkeypatch):
    """The real sync rewrites and stages a release carrier over the version already staged; a refusal writes that
    version back to the index, and the file keeps the sync's rewrite."""
    repo = task.repo_dir
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    with (repo / "pyproject.toml").open("a", encoding="utf-8") as stream:
        stream.write('description = "owner work"\n')
    _git(repo, "add", "pyproject.toml")
    staged = _git(repo, "ls-files", "-s", "pyproject.toml")
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")

    result = _commit(task, monkeypatch, paths=["VERSION"], tests=lambda *_a, **_kw: "1 failed")

    assert "1 failed" in result and _git(repo, "ls-files", "-s", "pyproject.toml") == staged, result
    assert _index(repo) == {"pyproject.toml": "M"}
    assert 'version = "1.0.1"' in (repo / "pyproject.toml").read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", [RuntimeError, OSError])
def test_a_refused_commit_undoes_only_the_calls_staging(task, monkeypatch, failure):
    """Git refusing the reviewed commit (its run raises RuntimeError) undoes this call's staging and keeps the owner's
    staged version; an unknown outcome (an OSError at the boundary) undoes nothing, since the commit may have run."""
    repo, real = task.repo_dir, git.run_cmd
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "a.txt").write_text("the call's change\n", encoding="utf-8")
    (repo / "own.txt").write_bytes(b"working C\n")
    head = _git(repo, "rev-parse", "HEAD")

    def run_cmd(cmd, *args, **kwargs):
        if list(cmd[:2]) == ["git", "commit"]:
            raise failure("refused")
        return real(cmd, *args, **kwargs)
    monkeypatch.setattr(git, "run_cmd", run_cmd)

    result = _commit(task, monkeypatch, ["own.txt", "a.txt"], stage_working_files=True)

    assert "GIT_ERROR (commit)" in result and _git(repo, "rev-parse", "HEAD") == head, result
    assert _git(repo, "show", ":own.txt") == ("staged B\n" if failure is RuntimeError else "working C\n")
    assert _index(repo) == ({"own.txt": "M"} if failure is RuntimeError else {"own.txt": "M", "a.txt": "M"})
    if failure is OSError:
        [ref] = _kept_refs(repo)
        assert ref in result and _blob(repo, "own.txt", ref) == b"staged B\n"
    else:
        assert not _kept_refs(repo)


def _wave_rows(ctx, record_id, *statuses):
    """This task's review-state rows naming RECORD_ID, one per status ("reviewing" keeps custody)."""
    from ouroboros.review_state import CommitAttemptRecord, make_repo_key, update_state

    def add(state):
        for number, status in enumerate(statuses, start=len(state.attempts) + 1):
            state.attempts.append(CommitAttemptRecord(
                ts="2026-12-06T00:00:00Z", commit_message="candidate", status=status, task_id=ctx.task_id,
                repo_key=make_repo_key(pathlib.Path(ctx.repo_dir)), attempt=number, review_record_id=record_id))
    update_state(pathlib.Path(ctx.drive_root), add)


@pytest.mark.parametrize("case", ["file_to_dir", "file_to_dir_named", "dir_to_file", "flagged_below"])
def test_a_kept_entry_is_never_taken_by_a_directory_or_file_at_its_name(task, monkeypatch, case):
    """#3544 across Git's file/directory replacement: a staged ``own.txt`` whose name now holds a directory, a staged
    ``d/x`` (or a skip-worktree one, which no status row names) under a name that now holds a file. The call's add and
    removal never take the kept entry, at the gate or after the red exit; the working files stay as written."""
    repo, name = task.repo_dir, "own.txt" if case.startswith("file_to_dir") else "d/x"
    if case == "flagged_below":
        (repo / "d").mkdir()
        (repo / "d" / "x").write_bytes(b"tracked below\n")
        _git(repo, "add", "d/x")
        _git(repo, "commit", "-qm", "d/x")
        _git(repo, "update-index", "--skip-worktree", "d/x")
    else:
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_bytes(b"already staged B\n")
        _git(repo, "add", "--", name)
    before = index_entries(repo, [name])
    if name == "own.txt":
        (repo / "own.txt").unlink()
        (repo / "own.txt").mkdir()
        (repo / "own.txt" / "child.txt").write_bytes(b"new unstaged file\n")
    else:
        (repo / "d" / "x").unlink()
        (repo / "d").rmdir()
        (repo / "d").write_bytes(b"a file now\n")
    at_gate = []

    def tests(*_a, **_kw):
        at_gate.append(index_entries(repo, [name, "own.txt/child.txt", "d"]))
        return "1 failed"

    result = _commit(task, monkeypatch, ["own.txt"] if case == "file_to_dir_named" else None, tests=tests)

    if case == "flagged_below":
        assert "1 failed" in result and len(at_gate) == 1, result
    else:  # a staged entry whose working file is gone is refused before staging (#5180)
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in result and name in result and at_gate == [], result
    assert (at_gate or [before])[0] == before == index_entries(repo, [name, "own.txt/child.txt", "d"]), (at_gate, result)
    disk = repo / "own.txt" / "child.txt" if name == "own.txt" else repo / "d"
    assert disk.read_bytes() == (b"new unstaged file\n" if name == "own.txt" else b"a file now\n")


@pytest.mark.skipif(sys.platform == "win32", reason="a carriage return is no Windows file name")
def test_a_prestaged_name_with_a_carriage_return_is_what_the_gate_sees(task, monkeypatch):
    """The read of what the index stages keeps a name's carriage return: read as text it became a line feed, so the
    owner's staged ``cr\\r.txt`` looked unstaged and the call's add put the file on disk over it before the gate."""
    repo, name, at_gate = task.repo_dir, "cr\r.txt", []
    (repo / name).write_bytes(b"staged B\n")
    _git(repo, "add", "--", name)
    (repo / name).write_bytes(b"on disk C\n")
    staged = index_entries(repo, [name])

    def tests(*_a, **_kw):
        at_gate.append(index_entries(repo, [name]))
        return "1 failed"

    refused = _commit(task, monkeypatch, tests=tests)
    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused and path_for_prose(name) in refused, refused  # its exact literal
    assert name not in refused and "\r" not in refused and at_gate == [], refused  # never the raw control character
    assert index_entries(repo, [name]) == staged
    result = _commit(task, monkeypatch, tests=tests, stage_working_files=True)  # the CR name staged and returned

    assert "1 failed" in result and len(at_gate) == 1 and at_gate[0] != staged, (at_gate, result)
    assert index_entries(repo, [name]) == staged and (repo / name).read_bytes() == b"on disk C\n"


@pytest.mark.parametrize("name", ["plain.py", pytest.param("cr\r.py", marks=pytest.mark.skipif(
    sys.platform == "win32", reason="a carriage return is no Windows file name"))])
def test_a_prestaged_name_with_a_carriage_return_lands_its_staged_bytes(task, monkeypatch, name):
    """The CR name through the public commit_reviewed and the author's acceptance, real Git, an inert panel: a C
    written on disk after the review makes the continuation without stage_working_files refuse at $0 (the broken C is
    never what a commit's tests would read beside the staged B); with the working file back at the reviewed B the same
    continuation lands B under its literal name. The agent-repo marker is committed and empty."""
    repo = task.repo_dir
    (repo / "ouroboros").mkdir()
    (repo / "ouroboros" / "__init__.py").write_bytes(b"")
    _git(repo, "add", "ouroboros/__init__.py")
    _git(repo, "commit", "-qm", "marker")
    staged, disk = b"value = 1\n", b"value = (\n"
    (repo / name).write_bytes(staged)
    _git(repo, "add", "--", name)
    blob_b = subprocess.run(["git", "hash-object", "--stdin"], cwd=repo, input=staged, check=True,
                            capture_output=True).stdout.decode("ascii").strip()
    head, door = _git(repo, "rev-parse", "HEAD").strip(), _public_door()

    first = _commit(task, monkeypatch, door=door, land=False)

    assert first.startswith("Review outcome returned before commit") and "syntax errors" not in first, first
    assert _git(repo, "rev-parse", "HEAD").strip() == head and _git(repo, "rev-parse", f":{name}").strip() == blob_b
    (repo / name).write_bytes(disk)
    refused = door(task, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                   author_disposition=dict(LANDING_DECISION))

    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused, refused
    assert _git(repo, "rev-parse", "HEAD").strip() == head and _git(repo, "rev-parse", f":{name}").strip() == blob_b
    assert (repo / name).read_bytes() == disk, refused
    (repo / name).write_bytes(staged)
    landed = door(task, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                  author_disposition=dict(LANDING_DECISION))

    assert "OK: committed" in landed and _git(repo, "rev-parse", "HEAD~1").strip() == head, landed
    assert {path: kind for path, kind in _committed(repo).items() if path != ".gitignore"} == {name: "A"}
    assert _git(repo, "rev-parse", f"HEAD:{name}").strip() == blob_b == _git(repo, "rev-parse", f":{name}").strip()
    assert (repo / name).read_bytes() == staged


@pytest.mark.parametrize("removed, hand", [("own.txt", "own.txt/q"), ("d/x", "d")])
def test_an_undo_never_restores_over_an_entry_staged_since_above_or_below_it(task, monkeypatch, removed, hand):
    """#3544 at the exit: the call staged the removal of ``own.txt`` (or of ``d/x``) and a change of ``a.txt``; while
    its tests ran a hand staged ``own.txt/q`` below that name (or a file ``d`` above it). Restoring the earlier entry
    would make Git drop the hand's entry, so that removal stays, named in the warning; the rest is undone."""
    repo = task.repo_dir
    if removed == "d/x":
        (repo / "d").mkdir()
        (repo / "d" / "x").write_bytes(b"tracked below\n")
        _git(repo, "add", "d/x")
        _git(repo, "commit", "-qm", "d/x")
    (repo / removed).unlink()
    (repo / "a.txt").write_text("the call's other change\n", encoding="utf-8")

    def tests(*_a, **_kw):
        if removed == "d/x":
            (repo / "d").rmdir()
        else:
            (repo / "own.txt").mkdir()
        (repo / hand).write_bytes(b"the hand's file\n")
        _git(repo, "add", "--", hand)
        return "1 failed"

    result = _commit(task, monkeypatch, [removed, "a.txt"], tests=tests)

    head, warning = result.split("\n\n---\n⚠️ GIT_WARNING (reset): ")
    assert "1 failed" in head and warning == (
        f"this call's staging of {removed} was left as it is: its earlier entry would displace {hand}, staged above "
        "or below that name since (Git replaces a file by a directory's files at its name and the reverse); the rest "
        "of its staging was undone. Compare them before staging again."), result
    assert _index(repo) == {removed: "D", hand: "A"} and _git(repo, "show", f":{hand}") == "the hand's file\n"


@pytest.mark.parametrize("old, new", [("own.txt", "own.txt/child.txt"), ("d/x", "d")])
def test_the_calls_own_file_directory_switch_is_undone_without_a_warning(task, monkeypatch, old, new):
    """The positive control: the call itself staged both sides of Git's file/directory replacement (``own.txt``
    became ``own.txt/child.txt``, or ``d/x`` became a file ``d``); its exit returns both to HEAD and warns nothing."""
    repo, at_gate = task.repo_dir, []
    if old == "d/x":
        (repo / "d").mkdir()
        (repo / "d" / "x").write_bytes(b"tracked below\n")
        _git(repo, "add", "d/x")
        _git(repo, "commit", "-qm", "d/x")
    head = _git(repo, "ls-files", "-s", "-z")
    (repo / old).unlink()
    (repo / old).parent.rmdir() if old == "d/x" else (repo / old).mkdir()
    (repo / new).write_bytes(b"the call's file\n")

    def tests(*_a, **_kw):
        at_gate.append(_index(repo))
        return "1 failed"

    result = _commit(task, monkeypatch, [new.partition("/")[0]], tests=tests)

    assert "1 failed" in result and "GIT_WARNING" not in result and at_gate == [{old: "D", new: "A"}], (at_gate, result)
    assert _git(repo, "ls-files", "-s", "-z") == head and (repo / new).read_bytes() == b"the call's file\n"


def test_the_release_sync_is_refused_before_it_takes_a_kept_entry_below_its_carrier(task, monkeypatch):
    """The sync's own native add would replace a staged ``README.md/part`` by the carrier file at that name: a VERSION
    change refuses before any sync, with nothing written or staged; the kept entry and the carrier file stay."""
    from ouroboros.tools import release_sync

    repo, writes = task.repo_dir, []
    (repo / "README.md").mkdir()
    (repo / "README.md" / "part").write_bytes(b"staged part\n")
    _git(repo, "add", "README.md/part")
    _git(repo, "update-index", "--skip-worktree", "README.md/part")  # kept, and no working file to differ (#5180)
    (repo / "README.md" / "part").unlink()
    (repo / "README.md").rmdir()
    (repo / "README.md").write_bytes(b"Version 1.0.0\n")
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    before = _git(repo, "ls-files", "-s", "-z")

    def sync(repo_dir, *, write=True, **_kw):  # a carrier writer; the add after it is the production one
        if write:
            writes.append(repo_dir)
            (pathlib.Path(repo_dir) / "README.md").write_bytes(b"Version 1.0.1\n")
        return ["README.md"]

    monkeypatch.setattr(release_sync, "sync_release_metadata", sync)
    result = _commit(task, monkeypatch)

    assert "release sync would stage README.md" in result and not writes, result
    assert _git(repo, "ls-files", "-s", "-z") == before and (repo / "README.md").read_bytes() == b"Version 1.0.0\n"


@pytest.mark.parametrize("rows", [(), ("reviewed", "reviewed")])
def test_equal_bytes_staged_after_the_wave_closed_stay_the_hand_s(task, monkeypatch, rows):
    """A carried tail adopts only while its own wave still holds custody (``_wave_owns_staging``): once the wave was
    collected (a second row of this task names it) or the review state holds no row of it, an equal add by hand is that
    hand's.
    It stays staged through the call and its red exit, never replaced by the newer working file nor undone."""
    repo = task.repo_dir
    orig = index_entries(repo, ["own.txt"])["own.txt"]
    (repo / "own.txt").write_bytes(b"reviewed\n")
    _git(repo, "add", "own.txt")  # the hand's add, equal to what the closed wave once held
    held = index_entries(repo, ["own.txt"])["own.txt"]
    task._own_staging_tail = OwnStaging(_head_identity(repo), "closed-wave", {"own.txt": (orig, held, held)})
    _wave_rows(task, "closed-wave", *rows)
    (repo / "own.txt").write_text("later on disk\n", encoding="utf-8")
    at_gate = []

    result = _commit(task, monkeypatch, tests=lambda *_a, **_kw: at_gate.append(_git(repo, "show", ":own.txt"))
                     or "1 failed")

    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in result and at_gate == [], (at_gate, result)  # #5180: never C
    assert index_entries(repo, ["own.txt"])["own.txt"] == held and task._own_staging_tail is None


@pytest.mark.parametrize("case, drift", [
    ("modified", True), ("removed", True), ("deletion_recreated", True), ("deletion_ignored", False),
    ("skip_worktree", False), ("assume_unchanged", False), ("equal", False), ("directory_at_deletion", False)])
def test_unstaged_drift_compares_each_staged_entry_with_its_working_file(task, case, drift):
    """#5180's reading: a staged entry differs from its working file when the file changed or is gone, or a staged
    deletion's name holds an untracked file again; an ignored file left by ``git rm --cached``, a directory at a
    deleted name, a flagged entry and equal bytes do not."""
    from ouroboros.tools.git_plumbing import _staged_index, _unstaged_drift

    repo, name = task.repo_dir, "own.txt"
    if case.startswith("deletion") or case == "directory_at_deletion":
        _git(repo, "rm", "-q", "--cached", name)
        if case == "deletion_ignored":
            (repo / ".git" / "info" / "exclude").write_text("own.txt\n", encoding="utf-8")
        if case == "directory_at_deletion":
            (repo / name).unlink()
            (repo / name).mkdir()
            (repo / name / "x").write_bytes(b"x\n")
    else:
        (repo / name).write_bytes(b"staged B\n")
        _git(repo, "add", name)
        if case in {"skip_worktree", "assume_unchanged"}:
            _git(repo, "update-index", f"--{case.replace('_', '-')}", name)
        if case == "removed":
            (repo / name).unlink()
        elif case != "equal":
            (repo / name).write_bytes(b"on disk C\n")
    staged = _staged_index(repo)

    assert name in staged and _unstaged_drift(repo, staged, staged) == ({name} if drift else set())


@pytest.mark.parametrize("flag", [False, True])
def test_stage_working_files_takes_exactly_the_differing_entries(task, monkeypatch, flag):
    """Omitted paths: the owner's staged binary differs on disk and a staged file's name now holds a directory. Without
    the flag the call stops before writing anything (no ``.gitignore`` either); with it the gate reads the binary's
    working bytes, the file's exact entry removed and the directory's file added (never the directory whole), a new
    unnamed build product still left out, and the red exit returns every earlier staged entry exactly."""
    repo, at_gate = task.repo_dir, []
    (repo / "native.so").write_bytes(b"\0staged build")
    _git(repo, "add", "-f", "native.so")
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    before = _git(repo, "ls-files", "-s", "-z")
    (repo / "native.so").write_bytes(b"\0rebuilt")
    (repo / "own.txt").unlink()
    (repo / "own.txt").mkdir()
    (repo / "own.txt" / "child.txt").write_bytes(b"child\n")
    (repo / "build.o").write_bytes(b"\0object")

    def tests(*_a, **_kw):
        at_gate.append((_index(repo), _blob(repo, "native.so")))
        return "1 failed"

    result = _commit(task, monkeypatch, tests=tests, stage_working_files=flag)

    assert _git(repo, "ls-files", "-s", "-z") == before, result
    assert task._index_drift == ["native.so", "own.txt"], "the entries seen differing at entry, the forced ones kept"
    if not flag:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in result and at_gate == [] and not (repo / ".gitignore").exists()
        assert "stages native.so, own.txt, and the working" in result, result  # the two differing entries, named exactly
        # the selection's other change, which the flag stages too; the unnamed build product it leaves out is not one
        assert "selected changes to own.txt/child.txt are not staged either" in result and "build.o" not in result, result
        assert "in paths" not in result, result
        return
    assert "1 failed" in result and at_gate == [({"native.so": "A", "own.txt": "D", "own.txt/child.txt": "A",
                                                  ".gitignore": "A"}, b"\0rebuilt")], (at_gate, result)
    assert task._index_forced == ["native.so", "own.txt"]


@pytest.mark.parametrize("flag", [False, True])
def test_a_differing_release_carrier_stops_before_the_sync_rewrites_it(task, monkeypatch, flag):
    """VERSION selected while the carrier ``pyproject.toml`` stages B and holds C on disk: without the flag nothing is
    synced or staged (C keeps its old version line); with it the sync rewrites C and the gate reads that result, and
    the red exit returns the index to B, the file keeping the rewrite."""
    repo, at_gate = task.repo_dir, []
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\nb = 1\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    staged = _git(repo, "ls-files", "-s", "pyproject.toml")
    with (repo / "pyproject.toml").open("a", encoding="utf-8") as stream:
        stream.write("c = 1\n")
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")

    def tests(*_a, **_kw):
        at_gate.append(_git(repo, "show", ":pyproject.toml"))
        return "1 failed"

    result = _commit(task, monkeypatch, paths=["VERSION"], tests=tests, stage_working_files=flag)

    assert _git(repo, "ls-files", "-s", "pyproject.toml") == staged and _index(repo) == {"pyproject.toml": "M"}, result
    carrier = (repo / "pyproject.toml").read_text(encoding="utf-8")
    if not flag:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in result and "pyproject.toml" in result and at_gate == []
        assert 'version = "1.0.0"' in carrier and "c = 1" in carrier
        return
    assert "1 failed" in result and len(at_gate) == 1 and 'version = "1.0.1"' in at_gate[0] and "c = 1" in at_gate[0]
    assert 'version = "1.0.1"' in carrier


@pytest.mark.parametrize("flag", [False, True])
def test_a_carrier_made_executable_is_no_version_projection(task, monkeypatch, flag):
    """VERSION selected; the staged carrier and its working file hold the same text but the file was made executable,
    which no version projection gives. Without the flag the call stops at $0; with it the gate reads the executable
    entry the working file stages, and the red exit returns the staged one."""
    repo, at_gate = task.repo_dir, []
    if _git(repo, "config", "--bool", "core.filemode").strip() != "true":
        pytest.skip("this checkout does not track chmod changes in the worktree")
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    (repo / "pyproject.toml").write_text('[project]\nname = "ouroboros"\nversion = "1.0.0"\nb = 1\n', encoding="utf-8")
    _git(repo, "add", "pyproject.toml")
    staged = _git(repo, "ls-files", "-s", "pyproject.toml")
    (repo / "pyproject.toml").chmod(0o755)
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")

    def tests(*_a, **_kw):
        at_gate.append(_git(repo, "ls-files", "-s", "pyproject.toml").split()[0])
        return "1 failed"

    result = _commit(task, monkeypatch, paths=["VERSION"], tests=tests, stage_working_files=flag)

    assert _git(repo, "ls-files", "-s", "pyproject.toml") == staged and staged.startswith("100644 "), result
    if not flag:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in result and "pyproject.toml" in result and at_gate == [], result
        return
    assert "1 failed" in result and at_gate == ["100755"], (at_gate, result)


def test_a_crlf_checkout_of_a_version_only_carrier_is_the_due_projection(task, monkeypatch):
    """VERSION selected; ``.gitattributes`` checks the carrier out with CRLF line ends. The index stages B at the old
    version and the file holds B at the new one in CRLF: Git stages that file as B at the new version, so the difference
    is the version projection alone. The call is no refusal, the gate reads that projection, the file keeps its bytes."""
    repo, at_gate = task.repo_dir, []
    (repo / ".gitattributes").write_bytes(b"pyproject.toml text eol=crlf\n")
    (repo / "pyproject.toml").write_bytes(b'[project]\r\nname = "ouroboros"\r\nversion = "1.0.0"\r\n')
    _git(repo, "add", ".gitattributes", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    staged = b'[project]\nname = "ouroboros"\nversion = "1.0.0"\nb = 1\n'
    (repo / "pyproject.toml").write_bytes(staged.replace(b"\n", b"\r\n"))
    _git(repo, "add", "pyproject.toml")
    assert _blob(repo, "pyproject.toml") == staged
    entry, working = _git(repo, "ls-files", "-s", "pyproject.toml"), staged.replace(b"1.0.0", b"1.0.1").replace(b"\n", b"\r\n")
    (repo / "pyproject.toml").write_bytes(working)
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")

    def tests(*_a, **_kw):
        at_gate.append(_blob(repo, "pyproject.toml"))
        return "1 failed"

    result = _commit(task, monkeypatch, paths=["VERSION"], tests=tests)

    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" not in result and "1 failed" in result, result
    assert at_gate == [staged.replace(b"1.0.0", b"1.0.1")], (at_gate, result)
    assert _git(repo, "ls-files", "-s", "pyproject.toml") == entry and (repo / "pyproject.toml").read_bytes() == working


@pytest.mark.parametrize("staged_edit", [True, False], ids=["staged-edit", "working-only-deletion"])
def test_a_flagged_omitted_selection_stages_a_deleted_staged_gitignore_and_writes_none(task, monkeypatch, staged_edit):
    """An omitted selection and a flag do not turn deletion of tracked .gitignore into generated defaults."""
    repo, at_gate = task.repo_dir, []
    (repo / ".gitignore").write_bytes(b"*.tmp\n")
    _git(repo, "add", ".gitignore")
    _git(repo, "commit", "-qm", "ignore rules")
    if staged_edit:
        (repo / ".gitignore").write_bytes(b"*.tmp\n*.log\n")
        _git(repo, "add", ".gitignore")
    else:
        (repo / "own.txt").write_bytes(b"staged B\n")
        _git(repo, "add", "own.txt")
        (repo / "own.txt").write_bytes(b"working C\n")
    staged = _git(repo, "ls-files", "-s", ".gitignore")
    (repo / ".gitignore").unlink()

    def tests(*_a, **_kw):
        at_gate.append((_git(repo, "ls-files", "-s", ".gitignore"), (repo / ".gitignore").exists()))
        return "1 failed"

    result = _commit(task, monkeypatch, tests=tests, stage_working_files=True)

    assert "1 failed" in result and at_gate == [("", False)], (at_gate, result)
    assert not (repo / ".gitignore").exists() and _git(repo, "ls-files", "-s", ".gitignore") == staged, result


def test_the_drive_record_of_carried_staging_is_never_taken_for_an_absent_one(task, monkeypatch):
    """A worker's carried staging on the task's drive: a read that fails now stops the call before anything is staged,
    and the next call reads it again. The attempt, not the file's presence, gives the right to undo."""
    from ouroboros.tools import git_plumbing
    from ouroboros.tools.git_plumbing import OwnStaging

    tail = OwnStaging(_git(task.repo_dir, "rev-parse", "HEAD").strip(), "rec-1",
                      {"own.txt": (None, ("100644 " + "a" * 40 + " 0",), ("100644 " + "b" * 40 + " 0",))},
                      frozenset({"own.txt"}))
    assert git_plumbing._keep_carried(task, tail) == ""
    path, real, fail = git_plumbing._carried_file(task)[0], pathlib.Path.read_text, [1]

    def read_text(self, *args, **kwargs):
        if self == path and fail[0]:
            fail[0] -= 1
            raise PermissionError("busy")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(pathlib.Path, "read_text", read_text)
    with pytest.raises(RuntimeError, match="cannot be read now"):
        git_plumbing._carried_staging(task)
    assert git_plumbing._carried_staging(task) == tail and task._own_staging_tail == tail
    _wave_rows(task, "rec-1", "reviewing")
    _wave_rows(task, "rec-2", "reviewing")
    fail[0] = 1
    with pytest.raises(git_plumbing.StagingHandbackUnavailable, match="No matching attempt"):
        git_plumbing._spend_carried(task, "absent")
    assert git_plumbing._wave_owns_staging(task, "rec-1") == "open"
    assert git_plumbing._spend_carried(task, "rec-1") and path.exists()
    assert not git_plumbing._wave_owns_staging(task, "rec-1")
    assert git_plumbing._wave_owns_staging(task, "rec-2") == "open"
    assert not git_plumbing._spend_carried(task, "rec-1") and fail == [1]


def test_a_paid_reference_collected_without_a_disposition_refuses_stage_working_files(task, monkeypatch):
    """Reading a paid review back never stages new bytes: the field is named as an argument error, nothing changes."""
    (task.repo_dir / "own.txt").write_bytes(b"reviewed\n")
    first = _commit(task, monkeypatch, ["own.txt"], land=False)
    staged = _git(task.repo_dir, "ls-files", "-s", "-z")

    result = git._repo_commit_push(task, "candidate", review_reference=returned_reference(first),
                                   stage_working_files=True)

    assert "stage_working_files" in result and "author_disposition" in result, result
    assert _git(task.repo_dir, "ls-files", "-s", "-z") == staged


def test_a_submodule_is_drift_by_its_commit_and_staged_by_its_new_commit_never_removed(task, monkeypatch):
    """#5180: a staged gitlink is an entry like any file. Its submodule's dirty contents alone are no difference (Git's
    ``--ignore-submodules=dirty``); its commit moved is. Without the flag the call stops at $0; with it the submodule's
    new commit is staged — never the gitlink's removal, as though a file had become a directory — and the red exit
    returns the earlier gitlink."""
    from ouroboros.tools.git_plumbing import _staged_index, _unstaged_drift

    repo, seen, name = task.repo_dir, [], "deps/lib"
    lib = repo.parent / "lib"
    lib.mkdir()
    for args in (("init", "-q"), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid")):
        _git(lib, *args)
    for text in ("one", "two", "three"):
        (lib / "lib.txt").write_text(f"{text}\n", encoding="utf-8")
        _git(lib, "add", "lib.txt")
        _git(lib, "commit", "-qm", text)
    commits = _git(lib, "log", "--format=%H").split()  # newest first, as ``git log`` lists them
    _baseline(task)
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), name)
    before, staged = _git(repo, "ls-files", "-s", "-z"), _staged_index(repo)  # the gitlink stages the submodule's HEAD
    sub, at_gate = repo / name, []  # the submodule's own clone, never ``lib``

    assert name in staged and _unstaged_drift(repo, staged, staged) == set()  # the submodule's own commit: no difference
    (sub / "lib.txt").write_text("dirty only\n", encoding="utf-8")
    assert _unstaged_drift(repo, staged, staged) == set(), "dirty contents alone are no difference"
    _git(sub, "checkout", "-q", "--", "lib.txt")
    _git(sub, "checkout", "-q", commits[-1])
    assert _unstaged_drift(repo, staged, staged) == {name}, "the moved commit is"
    refused = _commit(task, monkeypatch, [".gitmodules", name], tests=_gate(repo, seen))

    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused and name in refused and seen == [], refused
    tests = lambda *_a, **_kw: at_gate.append(_git(repo, "ls-files", "-s", "--", name).split()[1]) or "1 failed"  # noqa: E731
    result = _commit(task, monkeypatch, [".gitmodules", name], tests=tests, stage_working_files=True)

    assert "1 failed" in result and at_gate == [commits[-1]], "the gate read the submodule's new commit"
    assert _git(repo, "ls-files", "-s", "-z") == before, "the red exit returned the gitlink's earlier commit"


# --- #5180 after its first review: exact names and bytes, what replaced a selected entry, the sync, the report -----

def test_a_touched_identical_binary_is_no_difference_and_a_decomposed_name_is_its_own_entry(task):
    """Content decides: a staged binary rewritten with its own bytes (stat changed, no index refresh) does not differ,
    while a file staged under a decomposed (NFD) name whose working bytes changed does, read under that spelling."""
    import os
    import unicodedata

    from ouroboros.tools.git_plumbing import _staged_index, _unstaged_drift

    repo, nfd, icon = task.repo_dir, unicodedata.normalize("NFD", "café.txt"), b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR staged"
    (repo / "icon.png").write_bytes(icon)  # a NUL byte: Git's binary row (``-\t-``) without an index refresh
    (repo / nfd).write_bytes(b"staged B\n")
    _git(repo, "-c", "core.precomposeunicode=false", "add", "--", "icon.png", nfd)
    (repo / "icon.png").write_bytes(icon)  # the same bytes again
    os.utime(repo / "icon.png", (1, 1))
    (repo / nfd).write_bytes(b"on disk C\n")
    staged = _staged_index(repo)

    assert {"icon.png", nfd} <= set(staged) and _unstaged_drift(repo, staged, staged) == {nfd}


def test_stage_working_files_takes_a_decomposed_name_under_its_indexed_spelling(task, monkeypatch):
    """A selected file staged under its NFD name: the call is refused at $0 under that name; the flag stages the
    working bytes into that same entry (no precomposed twin, on macOS or elsewhere), and the red exit restores B."""
    import unicodedata

    repo, nfd, at_gate = task.repo_dir, unicodedata.normalize("NFD", "café.txt"), []
    (repo / nfd).write_bytes(b"staged B\n")
    _git(repo, "-c", "core.precomposeunicode=false", "add", "--", nfd)
    before = _git(repo, "-c", "core.precomposeunicode=false", "ls-files", "-s", "-z")
    (repo / nfd).write_bytes(b"on disk C\n")

    def tests(*_a, **_kw):
        at_gate.append(_git(repo, "-c", "core.precomposeunicode=false", "ls-files", "-s", "-z"))
        return "1 failed"

    refused = _commit(task, monkeypatch, [nfd], tests=tests)
    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused and at_gate == [] and task._index_drift == [nfd], refused
    result = _commit(task, monkeypatch, [nfd], tests=tests, stage_working_files=True)

    assert "1 failed" in result and len(at_gate) == 1, result
    working = _blob_id(repo, b"on disk C\n")
    rows = [row for row in at_gate[0].split("\0") if row.endswith(".txt") and "caf" in row]
    assert rows == [f"100644 {working} 0\t{nfd}"], at_gate
    assert _git(repo, "-c", "core.precomposeunicode=false", "ls-files", "-s", "-z") == before


@pytest.mark.parametrize("case", ["directory", "directory_child_named", "repository",
                                  pytest.param("beneath_link", marks=pytest.mark.skipif(
                                      sys.platform == "win32", reason="symbolic links need privileges there"))])
def test_stage_working_files_follows_what_replaced_a_selected_entry(task, monkeypatch, case):
    """A selected staged entry whose name now holds something else, with the flag: an ordinary directory removes the
    exact entry and adds a file below it only where that file is named itself; an initialized repository stages its
    gitlink at the repository's HEAD; a parent replaced by a symbolic link removes the entry exactly (never a ``git
    add`` beyond the link). The refusal before counts a file below the selected name as a selected change only where it
    is named itself. Each red exit returns every earlier entry exactly."""
    repo, at_gate = task.repo_dir, []
    name, paths = ("d/x", ["d/x"]) if case == "beneath_link" else ("own.txt", ["own.txt"])
    if case == "beneath_link":
        (repo / "d").mkdir()
        (repo / "d" / "x").write_bytes(b"base\n")
        _git(repo, "add", "d/x")
        _git(repo, "commit", "-qm", "d")
    (repo / name).write_bytes(b"staged B\n")
    _git(repo, "add", name)
    before = _git(repo, "ls-files", "-s", "-z")
    (repo / name).unlink()
    if case == "beneath_link":
        (repo / "d").rmdir()
        (repo / "elsewhere").mkdir()
        (repo / "elsewhere" / "x").write_bytes(b"elsewhere\n")
        (repo / "d").symlink_to("elsewhere", target_is_directory=True)
    else:
        (repo / name).mkdir()
    if case.startswith("directory"):
        (repo / name / "foreign.txt").write_bytes(b"not part of this selection\n")
        paths += ["own.txt/foreign.txt"] if case == "directory_child_named" else []
    if case == "repository":
        for args in (("init", "-q"), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid")):
            _git(repo / name, *args)
        (repo / name / "inner.txt").write_bytes(b"inner\n")
        _git(repo / name, "add", "inner.txt")
        _git(repo / name, "commit", "-qm", "inner")
        inner = _git(repo / name, "rev-parse", "HEAD").strip()

    def tests(*_a, **_kw):
        at_gate.append((_index(repo), _git(repo, "ls-files", "-s", "--", name)))
        return "1 failed"

    refused = _commit(task, monkeypatch, paths, tests=tests)
    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in refused and at_gate == [], refused
    assert ("own.txt/foreign.txt" in refused) == (case == "directory_child_named"), refused
    result = _commit(task, monkeypatch, paths, tests=tests, stage_working_files=True)

    assert "1 failed" in result and len(at_gate) == 1, result
    index, entry = at_gate[0]
    if case == "directory":
        assert index == {"own.txt": "D"} and entry == "", "the exact entry goes; its unnamed contents stay unstaged"
    elif case == "directory_child_named":
        assert index == {"own.txt": "D", "own.txt/foreign.txt": "A"} and entry.startswith("100644"), at_gate
    elif case == "repository":
        assert index == {"own.txt": "T"} and entry.split()[:2] == ["160000", inner], at_gate
    else:
        assert index == {"d/x": "D"} and entry == "" and "beyond a symbolic link" not in result, at_gate
    assert _git(repo, "ls-files", "-s", "-z") == before, "the red exit returned every earlier entry"


def test_the_release_sync_never_displaces_a_forced_entry_below_its_carrier(task, monkeypatch):
    """VERSION and a staged ``pyproject.toml/part`` selected, the part gone and ``pyproject.toml`` a file on disk again:
    with the flag the sync would add the carrier over the forced part, so it is refused before anything is synced or
    staged; the index keeps the part (its entry never lost), and VERSION and the carrier keep their bytes."""
    repo = task.repo_dir
    (repo / "pyproject.toml").mkdir()
    (repo / "pyproject.toml" / "part").write_bytes(b"staged part\n")
    _git(repo, "add", "pyproject.toml/part")
    before = _git(repo, "ls-files", "-s", "-z")
    (repo / "pyproject.toml" / "part").unlink()
    (repo / "pyproject.toml").rmdir()
    carrier = b'[project]\nname = "ouroboros"\nversion = "1.0.0"\n'
    (repo / "pyproject.toml").write_bytes(carrier)
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")

    result = _commit(task, monkeypatch, ["VERSION", "pyproject.toml/part"], stage_working_files=True)

    assert "release sync would stage pyproject.toml over an entry the index keeps" in result, result
    assert _git(repo, "ls-files", "-s", "-z") == before and _index(repo) == {"pyproject.toml/part": "A"}
    assert (repo / "pyproject.toml").read_bytes() == carrier and (repo / "VERSION").read_text() == "1.0.1\n"


@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("later_edit", [True, False], ids=["later working edit", "working file as staged"])
def test_an_author_continuation_keeps_a_reviewed_carrier_from_the_sync_unless_flagged(task, monkeypatch, flag,
                                                                                      later_edit):
    """VERSION and ``pyproject.toml`` hand-staged and reviewed. When the working carrier later gains an edit and an old
    version line, the unflagged continuation is refused at $0 before the due sync (nothing committed, the working file
    keeps its bytes); with stage_working_files the continuation takes the working carrier, synced to VERSION. When the
    working file still holds the reviewed bytes, the continuation commits exactly the reviewed blobs."""
    repo = task.repo_dir
    (repo / "pyproject.toml").write_bytes(b'[project]\nname = "ouroboros"\nversion = "1.0.0"\n')
    _git(repo, "add", "pyproject.toml")
    _git(repo, "commit", "-qm", "version carrier")
    reviewed = b'[project]\nname = "ouroboros"\nversion = "1.0.1"\n'
    (repo / "VERSION").write_bytes(b"1.0.1\n")
    (repo / "pyproject.toml").write_bytes(reviewed)
    _git(repo, "add", "VERSION", "pyproject.toml")
    first = _commit(task, monkeypatch, ["VERSION", "pyproject.toml"], land=False)
    assert first.startswith("Review outcome returned before commit"), first
    later = b'[project]\nname = "ouroboros"\nversion = "1.0.0"\nc = 1\n'
    if later_edit:
        (repo / "pyproject.toml").write_bytes(later)
    head, index = _git(repo, "rev-parse", "HEAD"), _git(repo, "ls-files", "-s", "-z")

    landed = git._repo_commit_push(task, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                                   author_disposition=dict(LANDING_DECISION), stage_working_files=flag)

    if not later_edit:
        assert "OK: committed" in landed and _blob(repo, "VERSION", "HEAD") == b"1.0.1\n", landed
        assert _blob(repo, "pyproject.toml", "HEAD") == reviewed and (repo / "pyproject.toml").read_bytes() == reviewed
    elif flag:
        assert "OK: committed" in landed and _blob(repo, "VERSION", "HEAD") == b"1.0.1\n", landed
        assert _blob(repo, "pyproject.toml", "HEAD") == later.replace(b"1.0.0", b"1.0.1"), landed
        assert (repo / "pyproject.toml").read_bytes() == later.replace(b"1.0.0", b"1.0.1")
    else:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in landed, landed
        assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "ls-files", "-s", "-z") == index, landed
        assert (repo / "pyproject.toml").read_bytes() == later and _blob(repo, "pyproject.toml") == reviewed, landed


@pytest.mark.parametrize("flag", [False, True])
def test_the_refusal_names_every_other_selected_change_and_the_flag_stages_them(task, monkeypatch, flag):
    """Beside the differing staged ``own.txt`` the selection holds a modified, a deleted, an intent-to-add and an
    untracked file: the refusal names them all as selected changes outside the staged subject (never asking to name
    what is already named); the flag stages them with the selection as an ordinary call does, the intent-to-add
    entry staying one. A review-only caller, which has no flag, is told to stage by hand."""
    import time

    from ouroboros.tools.git_plumbing import unstaged_edits_refusal

    repo, at_gate = task.repo_dir, []
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "own.txt").write_bytes(b"on disk C\n")
    (repo / "a.txt").write_bytes(b"modified\n")
    (repo / "gone.txt").unlink()
    (repo / "ita.txt").write_bytes(b"intent\n")
    _git(repo, "add", "-N", "ita.txt")
    (repo / "new.md").write_bytes(b"new\n")
    paths = ["own.txt", "a.txt", "gone.txt", "ita.txt", "new.md"]

    def tests(*_a, **_kw):
        at_gate.append(_index(repo))
        return "1 failed"

    result = _commit(task, monkeypatch, paths, tests=tests, stage_working_files=flag)

    if flag:
        assert "1 failed" in result and at_gate == [{"own.txt": "M", "a.txt": "M", "gone.txt": "D", "new.md": "A"}]
        assert index_entries(repo, ["ita.txt"])["ita.txt"][-1] == "+intent-to-add"
        return
    assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in result and at_gate == [], result
    assert "The selected changes to a.txt, gone.txt, ita.txt, new.md are not staged either" in result, result
    assert "in paths" not in result and "stage_working_files=true" in result, result
    operator = unstaged_edits_refusal(task, "candidate", time.time(), review_only=True)["message"]
    assert "stage_working_files" not in operator and "git add exactly these paths and those selected changes" in operator


@pytest.mark.parametrize("settled", [True, False])
def test_a_handback_after_the_flag_says_what_a_continuation_lands(settled):
    """Describe the reviewed bytes and which staging a handback can return. The continuation checks the index it
    actually finds; this message does not promise that its unflagged call will refuse."""
    from types import SimpleNamespace

    from ouroboros.tools.git_plumbing import _LAND_WORKING_FILES, unstaged_edits_sentence

    text = unstaged_edits_sentence(SimpleNamespace(_index_drift=["a.py", "b.py"], _index_forced=["a.py"],
                                                   _index_outside=["c.md"]), settled=settled)

    assert text.index("staged the working files of a.py") < text.index("b.py differ") < text.index("c.md are not staged")
    assert ("undoes that staging" in text) is settled and ("free rejoin" in text) is (not settled), text
    assert "is refused" not in text, text
    assert text.endswith(_LAND_WORKING_FILES) is settled and text.count("stage_working_files=true") == 1, text
    assert "stash" not in text

    quiet = SimpleNamespace(_index_drift=[], _index_forced=[], _index_outside=[])
    assert unstaged_edits_sentence(quiet, settled=True) == ""


def test_author_continuation_can_recheck_after_a_save_during_preflight(task, monkeypatch):
    """A save while testing blocks the current landing; the original review can still authorize a checked retry."""
    repo, waves = task.repo_dir, []
    (repo / "own.txt").write_bytes(b"reviewed\n")
    (repo / "ita.txt").write_bytes(b"intent only\n")
    _git(repo, "add", "-N", "ita.txt")
    first = _commit(task, monkeypatch, ["own.txt", "ita.txt"], land=False, calls=waves)
    reference = returned_reference(first)
    assert waves == [{"own.txt": "M"}]
    intent = index_entries(repo, ["ita.txt"])["ita.txt"]
    assert "+intent-to-add" in intent
    head, before = _git(repo, "rev-parse", "HEAD"), _git(repo, "ls-files", "-s", "-z")

    def save_during_tests(*_a, **_kw):
        assert _blob(repo, "own.txt") == b"reviewed\n"
        (repo / "own.txt").write_bytes(b"saved during tests\n")

    def land():
        return git._repo_commit_push(task, "candidate", skip_advisory_review=True, review_reference=reference,
                                     author_disposition=dict(LANDING_DECISION))

    monkeypatch.setattr(git, "_run_review_preflight_tests", save_during_tests)
    result = land()
    assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "ls-files", "-s", "-z") == before, result
    assert (repo / "own.txt").read_bytes() == b"saved during tests\n" and len(waves) == 1, result
    assert "REVIEW_REVALIDATION_FAILED" in result and "retry this continuation" in result, result
    assert "selected working files" in result and "staged fingerprint unchanged" in result, result
    assert "findings were invalidated" not in result and "must be re-reviewed" not in result, result

    monkeypatch.setattr(git, "_run_review_preflight_tests", lambda *_a, **_kw: None)
    result = land()
    assert "OK: committed" in result and _blob(repo, "own.txt", "HEAD") == b"saved during tests\n", result
    assert len(waves) == 1 and _committed(repo) == {"own.txt": "M"}
    assert index_entries(repo, ["ita.txt"])["ita.txt"] == intent
    assert (repo / "ita.txt").read_bytes() == b"intent only\n"


def test_a_settled_handback_names_only_an_earlier_wave_s_staging_over_an_earlier_version(task):
    """#5180 after its second review: the handback that settles an earlier wave names its staging as returned only where
    that wave took the path over a version the index already held outside this task's own carried staging
    (``over_staged``), never for an ordinary wave that staged from HEAD; a wave still running is not named either."""
    from ouroboros.tools.git_plumbing import unstaged_edits_sentence

    head, entries = _head_identity(task.repo_dir), {"change.py": (("blob2", ()), ("blob3", ()), ("blob3", ()))}
    task._index_drift, task._index_forced, task._index_outside = [], [], []
    task._current_review_record_id, task._author_commit_source = "rec", None
    task._staged_selection = OwnStaging(head, "rec", {})
    task._own_staging_tail = OwnStaging(head, "rec", entries, frozenset({"change.py"}))

    text = unstaged_edits_sentence(task, settled=True)

    assert text.startswith("this handback returns the staging this task's earlier wave left for change.py to the version each "
                           "held before it, where the entry still is what that wave staged"), text
    assert "repeat stage_working_files=true" in text and text.endswith("land unreviewed."), text
    task._own_staging_tail = OwnStaging(head, "rec", entries)  # an ordinary wave that staged from HEAD
    assert unstaged_edits_sentence(task, settled=True) == ""
    task._own_staging_tail = OwnStaging(head, "rec", entries, frozenset({"change.py"}))
    assert unstaged_edits_sentence(task, settled=False) == ""  # a wave still running
    task._current_review_record_id = "later"  # another wave's tail
    assert unstaged_edits_sentence(task, settled=True) == ""


def test_the_refusal_of_a_continuation_names_its_two_exits_and_no_stash(task):
    """A continuation that would land the staged bytes while its tests read the working files is told what it would
    do and given its two exits: the flag for the working files, or working files that match the staged versions
    first. No stash is suggested."""
    import time

    from ouroboros.tools.git_plumbing import unstaged_edits_refusal

    task._index_drift, task._index_outside, task._author_commit_source = ["b.py"], [], "reviewed"

    message = unstaged_edits_refusal(task, "candidate", time.time())["message"]

    assert message.startswith("⚠️ GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED: the index already stages b.py"), message
    assert "this continuation would commit those staged bytes" in message, message  # a continuation, not a new wave
    exits = [message.index("repeat this call with stage_working_files=true"),
             message.index("make the working files match them first"), message.index("repeat this call without the flag")]
    assert exits == sorted(exits) and ".." not in message, message  # the two exits, in order, one period each
    assert "stash" not in message, message


def test_stage_working_files_never_stages_over_an_entry_the_index_keeps_below_the_name(task, monkeypatch):
    """Omitted paths: own.txt's staged deletion holds an untracked file again while the index keeps a skip-worktree
    ``own.txt/k`` below that name. Staging the file would replace the kept entry, so the flagged call is refused before
    anything is synced or staged: the index (flags included) and the files stay, and no gate runs."""
    repo, at_gate = task.repo_dir, []
    _git(repo, "rm", "-q", "--cached", "own.txt")
    (repo / "k.txt").write_bytes(b"kept\n")
    blob = _git(repo, "hash-object", "-w", "k.txt").strip()
    (repo / "k.txt").unlink()
    _git(repo, "update-index", "--add", "--cacheinfo", f"100644,{blob},own.txt/k")
    _git(repo, "update-index", "--skip-worktree", "own.txt/k")
    before = _git(repo, "ls-files", "-s", "-v", "-z")

    def tests(*_a, **_kw):
        at_gate.append(_index(repo))
        return "1 failed"

    result = _commit(task, monkeypatch, tests=tests, stage_working_files=True)

    assert "stage_working_files would stage own.txt over an entry the index keeps" in result and at_gate == [], result
    assert _git(repo, "ls-files", "-s", "-v", "-z") == before and task._index_drift == ["own.txt"], result
    assert (repo / "own.txt").read_bytes() == b"base\n" and not (repo / ".gitignore").exists()


def test_a_read_back_notes_staged_entries_whose_working_files_differ_now(task, monkeypatch):
    """Once the index moved past the reviewed subject, a reference is read back read-only (nothing staged or sent); the
    read-back names beside the reviewed record the staged entries whose working files differ now, and only those."""
    repo = task.repo_dir
    (repo / "own.txt").write_bytes(b"reviewed\n")
    _git(repo, "add", "own.txt")
    first = _commit(task, monkeypatch, ["own.txt"], land=False)
    (repo / "a.txt").write_bytes(b"staged since\n")
    _git(repo, "add", "a.txt")  # the index no longer holds the reviewed subject
    clean = git._repo_commit_push(task, "candidate", review_reference=returned_reference(first))
    (repo / "own.txt").write_bytes(b"edited after the review\n")

    noted = git._repo_commit_push(task, "candidate", review_reference=returned_reference(first))

    assert clean.split(":", 1)[0].endswith("read-only") and "differ from what the index stages" not in clean, clean
    assert ("Note: the working files of own.txt differ from what the index stages now; this read-back is of the "
            "reviewed record, not of those working files.") in noted, noted
    assert _blob(repo, "own.txt") == b"reviewed\n" and _index(repo) == {"own.txt": "M", "a.txt": "M"}


# --- #5180 after its second review: the flag is the author's git add; what a continuation and a collection take -----

@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("later_edit", [True, False], ids=["later working edits", "working files as staged"])
def test_an_omitted_paths_continuation_takes_paths_that_left_the_staged_diff_and_never_widens(task, monkeypatch, flag,
                                                                                              later_edit):
    """A wave reviewed B of own.txt, a new new.txt and a.txt, and a staged deletion of gone.txt; afterwards gone.txt is
    a directory with an unnamed child. When own.txt holds HEAD's bytes again and new.txt is deleted, the unflagged
    continuation is refused at $0 (it would land the reviewed B over differing working files); the flagged one stages
    those working files: own.txt and new.txt leave the staged diff, so it lands a.txt and the deletion. With the working
    files still at the reviewed bytes the unflagged continuation commits the reviewed tree. None adds the unnamed
    child."""
    repo = task.repo_dir
    for name, data in (("own.txt", b"staged B\n"), ("new.txt", b"new B\n"), ("a.txt", b"a B\n")):
        (repo / name).write_bytes(data)
    _git(repo, "add", "own.txt", "new.txt", "a.txt")
    _git(repo, "rm", "-q", "gone.txt")
    first = _commit(task, monkeypatch, land=False)
    assert first.startswith("Review outcome returned before commit"), first
    if later_edit:
        (repo / "own.txt").write_bytes(b"base\n")
        (repo / "new.txt").unlink()
    (repo / "gone.txt").mkdir()
    (repo / "gone.txt" / "child.txt").write_bytes(b"unnamed\n")
    head, index = _git(repo, "rev-parse", "HEAD"), _git(repo, "ls-files", "-s", "-z")

    landed = git._repo_commit_push(task, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                                   author_disposition=dict(LANDING_DECISION), stage_working_files=flag)

    if not later_edit:
        assert "OK: committed" in landed, landed
        assert _committed(repo) == {".gitignore": "A", "own.txt": "M", "new.txt": "A", "a.txt": "M", "gone.txt": "D"}, landed
    elif flag:
        assert "OK: committed" in landed, landed
        assert _committed(repo) == {".gitignore": "A", "a.txt": "M", "gone.txt": "D"}, landed
        assert "new.txt" not in _git(repo, "ls-tree", "--name-only", "HEAD") and _blob(repo, "own.txt", "HEAD") == b"base\n"
    else:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in landed, landed
        assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "ls-files", "-s", "-z") == index, landed
        assert (repo / "own.txt").read_bytes() == b"base\n" and not (repo / "new.txt").exists(), landed
    if "OK: committed" in landed:
        assert "gone.txt/child.txt" not in _git(repo, "ls-tree", "-r", "--name-only", "HEAD") and not _index(repo)
    assert (repo / "gone.txt" / "child.txt").read_bytes() == b"unnamed\n"


def test_a_submodule_set_to_ignore_all_still_shows_its_staged_gitlink(task, monkeypatch):
    """A hidden gitlink is part of the index and every review view, and is selected again after the handback."""
    from ouroboros.tools.review_subject import ReviewSubjectSpec, freeze_subject
    repo, name = task.repo_dir, "deps/lib"
    lib = repo.parent / "lib"
    lib.mkdir()
    for args in (("init", "-q"), ("config", "user.name", "Test"), ("config", "user.email", "test@example.invalid")):
        _git(lib, *args)
    for text in ("one", "two"):
        (lib / "lib.txt").write_text(f"{text}\n", encoding="utf-8")
        _git(lib, "add", "lib.txt")
        _git(lib, "commit", "-qm", text)
    old, new = _git(lib, "log", "--format=%H").split()[::-1]
    _git(repo, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), name)
    _git(repo, "-C", name, "checkout", "-q", old)
    _git(repo, "config", "-f", ".gitmodules", f"submodule.{name}.ignore", "all")
    (repo / ".gitignore").write_bytes(b"*.ignored\n")
    _git(repo, "add", ".gitmodules", ".gitignore")
    # Submodule add staged the newest commit. Establish the old baseline entry even on Git that honours ignore=all at add.
    _git(repo, "update-index", "--cacheinfo", f"160000,{old},{name}")
    _git(repo, "commit", "-qm", "submodule")
    assert _git(repo, "rev-parse", f"HEAD:{name}").strip() == old
    _baseline(task)
    _git(repo, "-C", name, "checkout", "-q", new)
    _git(repo, "update-index", "--cacheinfo", f"160000,{new},{name}")
    assert _git(repo, "rev-parse", f":{name}").strip() == new
    assert _git(repo, "diff", "--cached", "--name-only") == "", "Git's own diff hides it"
    (repo / "own.txt").write_bytes(b"task change\n")
    (repo / "deps/neighbor.ignored").write_bytes(b"excluded\n")
    head, calls = _git(repo, "rev-parse", "HEAD"), []

    def worktree_gitlink(index_gitlink):
        # This is the optional preflight's real subject builder, without sending to a reviewer.
        index_tree = freeze_subject(task, ReviewSubjectSpec("system_repo", str(repo), "index")).tree_sha
        index_path = repo / ".git/index"
        index = index_path.read_bytes()
        worktree = freeze_subject(task, ReviewSubjectSpec("system_repo", str(repo), "worktree"))
        assert _git(repo, "rev-parse", f"{index_tree}:{name}").strip() == index_gitlink
        assert _blob(repo, "own.txt", worktree.tree_sha) == b"task change\n"
        assert "deps/neighbor.ignored" not in _git(repo, "ls-tree", "-r", "--name-only", worktree.tree_sha).splitlines()
        assert index_path.read_bytes() == index
        actual = _git(repo, "rev-parse", f"{worktree.tree_sha}:{name}").strip()
        assert actual == new, f"HEAD={old}; index={index_gitlink}; worktree snapshot={actual}; checked-out={new}"
        assert name in worktree.diff_text and any(row[1] == name for row in worktree.name_status)

    worktree_gitlink(new)

    refused = _commit(task, monkeypatch, ["own.txt"], calls=calls)
    assert "GIT_INDEX_OUTSIDE_SELECTION_BLOCKED" in refused and name in refused and calls == [], refused
    assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "rev-parse", f":{name}").strip() == new
    _git(repo, "add", "own.txt")
    for base in ("", head.strip()):
        subject = freeze_subject(task, ReviewSubjectSpec("system_repo", str(repo), "index", base=base))
        assert name in subject.diff_text and name in subject.render_prompt_diff(unified=0)
        assert any(row[1] == name for row in subject.name_status)
    _git(repo, "restore", "--staged", name)  # this wave stages the move itself and returns the previous link
    worktree_gitlink(old)  # the worktree subject takes the live commit, not the real index
    at_gate = []  # Git 2.54+ ``add`` skips an ignore=all submodule unless forced, exit 0

    def gate(*_a, **_kw):
        at_gate.append(_git(repo, "rev-parse", f":{name}").strip())

    shown = _commit(task, monkeypatch, ["own.txt", name], land=False, tests=gate)
    assert at_gate == [new], shown
    assert _git(repo, "ls-files", "-s", name).split()[:2] == ["160000", old]
    landed = git._repo_commit_push(task, "candidate", skip_advisory_review=True,
                                    review_reference=returned_reference(shown), author_disposition=LANDING_DECISION)

    assert "OK: committed" in landed, landed
    assert _git(repo, "ls-tree", "HEAD", name).split()[:3] == ["160000", "commit", new]
    assert _blob(repo, "own.txt", "HEAD") == b"task change\n"


# --- #5180 after its second review: what an open flagged wave keeps, and the flag over a reviewed deletion ---------


def test_an_open_flagged_wave_keeps_its_forced_version_until_the_flag_repeats(task):
    """A flagged wave staged C over the author's hand-staged B and stays open. After the author edits the file to D, an
    unflagged continuation is refused on C, the version that wave reviewed (it would land C over a differing working
    file); the index keeps C and the flag takes D."""
    from ouroboros.tools.git_review_cycle import _stage_candidate_for_review

    repo = task.repo_dir
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    staged_b = index_entries(repo, ["own.txt"])["own.txt"]
    (repo / "own.txt").write_bytes(b"on disk C\n")
    task._review_resume_pending, task._review_collected_peer = False, None
    task._stage_working_files = True
    _stage_candidate_for_review(task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False,
                                attribution=None)
    held_c = index_entries(repo, ["own.txt"])["own.txt"]
    assert _git(repo, "show", ":own.txt") == "on disk C\n"
    task._own_staging_tail = OwnStaging(_head_identity(repo), "open-wave", {"own.txt": (staged_b, held_c, held_c)},
                                        frozenset({"own.txt"}))
    _wave_rows(task, "open-wave", "reviewing")  # that wave still open
    task._stage_working_files, task._author_commit_source = False, "reviewed"  # the author's continuation
    (repo / "own.txt").write_bytes(b"on disk D\n")

    _classified, _snapshot, refused = _stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=None)

    assert refused is None and task._unstaged_edits_held, refused  # D is not silently staged, C is not landed over it
    assert task._index_drift == ["own.txt"], "the continuation names the version it keeps over the differing working file"
    assert _git(repo, "show", ":own.txt") == "on disk C\n" and (repo / "own.txt").read_bytes() == b"on disk D\n"
    task._stage_working_files = True
    _stage_candidate_for_review(task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False,
                                attribution=None)
    assert _git(repo, "show", ":own.txt") == "on disk D\n"


def test_the_flag_honours_a_reviewed_deletion_whose_name_now_holds_a_directory(task):
    """A staged entry whose name now holds a directory is a reviewed deletion: the flag removes that exact entry and
    leaves the directory's unnamed contents alone, instead of committing the staged blob as a modification."""
    from ouroboros.tools.git_plumbing import _stage_own, _staged_index

    repo = task.repo_dir
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "own.txt").unlink()
    (repo / "own.txt").mkdir()
    (repo / "own.txt" / "child.txt").write_bytes(b"unnamed\n")

    task._stage_working_files = True
    _stage_own(task, ["own.txt"], _staged_index(repo), ["own.txt"], exact=False)

    assert _git(repo, "ls-files", "-s", "--", "own.txt") == "" and _index(repo) == {"own.txt": "D"}
    assert _git(repo, "ls-files", "-s", "--", "own.txt/child.txt") == ""
    assert (repo / "own.txt" / "child.txt").read_bytes() == b"unnamed\n"


# --- #5180 after its third review: what a continuation with omitted paths names after a flagged wave -----------


def _returned_entry(repo: pathlib.Path, case: str) -> tuple[str, list[str]]:
    """One staged entry whose working state the flag takes back to HEAD's (so it leaves the reviewed diff), and a real
    edit beside it: a staged B whose working file holds HEAD's bytes again; an added entry whose file is gone; that
    entry with a directory at its name now."""
    if case == "cancel_to_head":
        name, staged = "old.txt", b"x = B\n"
        (repo / name).write_bytes(staged)
        _git(repo, "add", name)
        (repo / name).write_bytes(b"base\n")
    else:
        name, staged = "new.txt", b"new A\n"
        (repo / name).write_bytes(staged)
        _git(repo, "add", name)
        (repo / name).unlink()
        if case == "file_to_dir":
            (repo / name).mkdir()
            (repo / name / "child.txt").write_bytes(b"unnamed\n")
    (repo / "a.txt").write_bytes(b"a edit\n")
    return name, [name, "a.txt"]


@pytest.mark.parametrize("case", ["cancel_to_head", "added_deleted", "file_to_dir"])
@pytest.mark.parametrize("flag", [False, True])
def test_an_omitted_paths_continuation_names_the_entry_a_flagged_wave_returned(task, monkeypatch, case, flag):
    """A flagged wave reviews the working state of a staged entry that is HEAD's own (or absent) and a real edit, so its
    reviewed diff names the edit alone; its handback returns the earlier staged entry. The continuation with paths
    omitted names that entry too, from the review record (a fresh context: no carried staging): the flag takes the
    working state again and lands exactly the reviewed tree, the directory's child never; without the flag the
    continuation is refused while the working file differs from that staged entry, which it names (the matching
    working file lands it: the next test). Only the flag's entries are named."""
    repo = task.repo_dir
    name, paths = _returned_entry(repo, case)
    before = _git(repo, "ls-files", "-s", "-z")
    first = _commit(task, monkeypatch, paths, land=False, stage_working_files=True)
    assert first.startswith("Review outcome returned before commit") and _git(repo, "ls-files", "-s", "-z") == before, first
    fresh = ToolContext(repo_dir=repo, drive_root=task.drive_root, task_id=task.task_id, emit_progress_fn=lambda *a: None)
    fresh.branch_dev = task.branch_dev
    head = _git(repo, "rev-parse", "HEAD")

    landed = git._repo_commit_push(fresh, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                                   author_disposition=dict(LANDING_DECISION), stage_working_files=flag)

    if flag:
        assert "OK: committed" in landed and _blob(repo, "a.txt", "HEAD") == b"a edit\n" and not _index(repo), landed
        assert _committed(repo) == {"a.txt": "M"} and "staged tree" in landed and "is exactly the reviewed tree" in landed
        if case == "cancel_to_head":
            assert _blob(repo, name, "HEAD") == b"base\n"
        else:
            assert name not in _git(repo, "ls-tree", "--name-only", "HEAD")
        assert "not in the reviewed paths" not in landed, landed
        assert "new.txt/child.txt" not in _git(repo, "ls-tree", "-r", "--name-only", "HEAD")
    else:
        assert "GIT_UNSTAGED_WORKTREE_EDITS_BLOCKED" in landed and name in landed, landed
        assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "ls-files", "-s", "-z") == before, landed
        assert "not in the reviewed paths" not in landed, landed


@pytest.mark.parametrize("case", ["cancel_to_head", "added_deleted", "file_to_dir"])
def test_an_unflagged_continuation_lands_the_entry_a_flagged_wave_returned_once_the_working_file_matches_it(
        task, monkeypatch, case):
    """The other half of that refusal: with the working file back at the bytes the index stages, the unflagged
    continuation lands that staged entry as the index holds it, disclosed as outside the reviewed paths."""
    repo = task.repo_dir
    name, paths = _returned_entry(repo, case)
    before = _git(repo, "ls-files", "-s", "-z")
    first = _commit(task, monkeypatch, paths, land=False, stage_working_files=True)
    assert first.startswith("Review outcome returned before commit") and _git(repo, "ls-files", "-s", "-z") == before, first
    if case == "file_to_dir":
        (repo / name / "child.txt").unlink()
        (repo / name).rmdir()
    (repo / name).write_bytes(_blob(repo, name))
    fresh = ToolContext(repo_dir=repo, drive_root=task.drive_root, task_id=task.task_id, emit_progress_fn=lambda *a: None)
    fresh.branch_dev = task.branch_dev

    landed = git._repo_commit_push(fresh, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                                   author_disposition=dict(LANDING_DECISION))

    assert "OK: committed" in landed and _blob(repo, "a.txt", "HEAD") == b"a edit\n" and not _index(repo), landed
    assert _committed(repo) == {"a.txt": "M", name: "M" if case == "cancel_to_head" else "A"}
    assert _blob(repo, name, "HEAD") == (b"x = B\n" if case == "cancel_to_head" else b"new A\n")
    assert f"not in the reviewed paths: {name}" in landed, landed
    assert "new.txt/child.txt" not in _git(repo, "ls-tree", "-r", "--name-only", "HEAD")


@pytest.mark.parametrize("explicit", [None, ["a.txt"]])
def test_a_continuation_never_takes_a_staged_sibling_the_wave_did_not_touch(task, monkeypatch, explicit):
    """The record names only the entry the wave's flag replaced: a sibling staged by hand after the handback is outside
    the continuation's selection, with paths omitted or named, and nothing is staged or committed."""
    repo = task.repo_dir
    _name, paths = _returned_entry(repo, "cancel_to_head")
    first = _commit(task, monkeypatch, paths, land=False, stage_working_files=True)
    assert first.startswith("Review outcome returned before commit"), first
    (repo / "b.txt").write_bytes(b"a hand's sibling\n")
    _git(repo, "add", "b.txt")
    head = _git(repo, "rev-parse", "HEAD")

    refused = git._repo_commit_push(task, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                                    author_disposition=dict(LANDING_DECISION), stage_working_files=True, paths=explicit)

    assert "GIT_INDEX_OUTSIDE_SELECTION_BLOCKED" in refused and (
        ": b.txt. The review" if explicit is None else ": b.txt, old.txt. The review") in refused, refused
    assert _git(repo, "rev-parse", "HEAD") == head and _git(repo, "show", ":b.txt") == "a hand's sibling\n"


def test_an_open_wave_keeps_its_forced_version_and_names_it_until_the_flag_repeats(task):
    """After the unflagged continuation over an open flagged wave is refused on D, that wave's later unflagged calls are
    refused on the next edit E too (never silently E); with the working file back at the reviewed C the continuation
    keeps C, and its settled handback still names the entry whose earlier staged version it returns."""
    from ouroboros.tools.git_plumbing import _settle_own_staging, unstaged_edits_sentence
    from ouroboros.tools.git_review_cycle import _stage_candidate_for_review

    repo = task.repo_dir
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "own.txt").write_bytes(b"on disk C\n")
    task._review_resume_pending, task._review_collected_peer = False, None
    task._stage_working_files, task._current_review_record_id = True, "open-wave"
    _stage_candidate_for_review(task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False,
                                attribution=None)
    assert _git(repo, "show", ":own.txt") == "on disk C\n" and task._staged_selection.over_staged == frozenset({"own.txt"})
    _settle_own_staging(task, retain=True)  # the wave stays open: its staging is carried
    _wave_rows(task, "open-wave", "reviewing")
    (repo / "own.txt").write_bytes(b"on disk D\n")
    task._stage_working_files, task._author_commit_source = False, "reviewed"  # the author's continuation
    _stage_candidate_for_review(task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False,
                                attribution=None)
    _settle_own_staging(task, retain=True)  # a refused call over it: the wave's staging is carried on in its turn
    assert task._unstaged_edits_held and task._index_drift == ["own.txt"]
    assert task._own_staging_tail.over_staged == frozenset({"own.txt"}) and _git(repo, "show", ":own.txt") == "on disk C\n"
    (repo / "own.txt").write_bytes(b"on disk E\n")

    _classified, _snapshot, refused = _stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=None)

    assert task._unstaged_edits_held and task._index_drift == ["own.txt"], refused  # never silently E
    assert _git(repo, "show", ":own.txt") == "on disk C\n" and (repo / "own.txt").read_bytes() == b"on disk E\n"
    _settle_own_staging(task, retain=True)  # the refused call's exit: the wave's staging is carried on in its turn
    (repo / "own.txt").write_bytes(b"on disk C\n")

    _classified, _snapshot, refused = _stage_candidate_for_review(
        task, "candidate", 0.0, paths=["own.txt"], came_from_detached_checkout=False, attribution=None)
    text = unstaged_edits_sentence(task, settled=True)

    assert refused is None and not task._unstaged_edits_held and _git(repo, "show", ":own.txt") == "on disk C\n"
    assert text.startswith("this handback returns the staging this task's earlier wave left for own.txt to the version each "
                           "held before it"), text


# --- #5180 after its pre-reviews: the forced version of an open wave, a synchronous flagged handback, the call fields ---


def test_a_new_unflagged_wave_over_an_open_flagged_wave_is_refused_on_the_kept_version(task):
    """A flagged wave staged C over the author's hand-staged B and stays open; the author then edits the file to D. A new
    wave without the flag would have bought a review of the stale C (the #5180 class over carried staging): it is now held
    before anything is staged, naming own.txt, and the index keeps C."""
    from ouroboros.tools.git_plumbing import _stage_own, _staged_index

    repo = task.repo_dir
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    staged_b = index_entries(repo, ["own.txt"])["own.txt"]
    (repo / "own.txt").write_bytes(b"on disk C\n")
    task._stage_working_files = True
    _stage_own(task, ["own.txt"], _staged_index(repo), [], exact=False)
    held_c = index_entries(repo, ["own.txt"])["own.txt"]
    task._own_staging_tail = OwnStaging(_head_identity(repo), "open-wave", {"own.txt": (staged_b, held_c, held_c)},
                                        frozenset({"own.txt"}))
    _wave_rows(task, "open-wave", "reviewing")  # that wave still open
    (repo / "own.txt").write_bytes(b"on disk D\n")
    task._stage_working_files = False

    _stage_own(task, ["own.txt"], _staged_index(repo), [], exact=False)

    assert task._unstaged_edits_held and task._index_drift == ["own.txt"] and task._index_forced == []
    assert _git(repo, "show", ":own.txt") == "on disk C\n" and (repo / "own.txt").read_bytes() == b"on disk D\n"


def test_a_synchronous_flagged_handback_names_its_own_staging_and_no_earlier_wave(task, monkeypatch):
    """A flagged wave over the author's hand-staged B is settled in the same call. Its handback names the staging the flag
took and how to land the working files; it never claims to return what an earlier wave left, for this call's staging is
    the only one there was."""
    repo = task.repo_dir
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "own.txt").write_bytes(b"on disk C\n")
    outcome = _commit(task, monkeypatch, ["own.txt"], land=False, stage_working_files=True)

    assert outcome.startswith("Review outcome returned before commit"), outcome
    assert "stage_working_files staged the working files of own.txt" in outcome, outcome
    assert "repeat stage_working_files=true" in outcome and "earlier wave" not in outcome, outcome
    assert _git(repo, "show", ":own.txt") == "staged B\n" and (repo / "own.txt").read_bytes() == b"on disk C\n"


def test_the_record_keeps_only_this_wave_s_own_forced_staging_as_returned(task):
    """``returned_staging`` names the entries THIS wave's flag forced over an earlier version, so an omitted-paths continuation
    names them; a still-open wave's carried entries, which ride the same record, are never another wave's to name."""
    from ouroboros import review_ledger
    from ouroboros.tools import commit_gate

    task._staged_selection = OwnStaging(_head_identity(task.repo_dir), "earlier", {}, frozenset({"a.txt", "own.txt"}))
    task._index_forced = ["a.txt"]  # own.txt is the earlier wave's carried entry

    record_id = commit_gate.settle_commit_review_ledger(task, "candidate", pre_fingerprint={})

    record = review_ledger.load_record(review_ledger.ledger_root(task), record_id)
    assert record["subject"].get("returned_staging") == ["a.txt"], record["subject"]


def test_every_attribute_the_commit_review_reset_assigns_is_saved_and_restored_by_a_wave():
    """The reset assigns exactly ``COMMIT_REVIEW_CALL_FIELDS``, which a ``review_change`` wave saves and restores."""
    import types

    from ouroboros.tools import git_plumbing, git_review_cycle, review_change

    fields = git_plumbing.COMMIT_REVIEW_CALL_FIELDS
    ns = types.SimpleNamespace()
    git_review_cycle._reset_commit_review_state(ns)
    assert set(vars(ns)) == set(fields), sorted(set(vars(ns)) ^ set(fields))
    assert len(fields) == len(set(fields))
    assert all(isinstance(name, str) and name.isidentifier() for name in fields)
    assert set(fields) <= set(review_change._CTX_FIELDS)


@pytest.mark.parametrize("outer_has_state", [True, False], ids=["outer-values", "outer-absence"])
def test_nested_review_wave_restores_outer_retry_state(outer_has_state):
    from types import SimpleNamespace

    from ouroboros.tools import review_change

    outer = {
        "_review_resume_pending": True,
        "_pending_review_attempt": object(),
        "_review_open_peers": [object()],
        "_review_cyber_pending": "outer-pending",
        "_review_moved_peer": True,
        "_review_continuation_seats": frozenset({"outer-op"}),
    } if outer_has_state else {}
    ctx = SimpleNamespace(**outer)
    wave = SimpleNamespace(
        request=SimpleNamespace(subject="worktree", surface="preflight", since_review=""),
        frames={}, retry_key="inner-key", record_id="inner-record", rebuttal_sha="", contract_fp="",
        execution=None, usage_wave_id="", rejoin=None,
    )
    with review_change._wave_context(ctx, wave):
        assert ctx._current_review_retry_key == "inner-key"
        assert not ctx._review_resume_pending and not ctx._review_moved_peer
        assert ctx._pending_review_attempt is None and ctx._review_open_peers == []
        assert ctx._review_cyber_pending == "" and not ctx._review_continuation_seats
    assert vars(ctx) == outer


# --- #5180: a staged entry stage_working_files replaces is kept in Git before the first index write -----------------

def _kept_refs(repo) -> dict:
    """``refs/ouroboros/kept-staging`` ref -> its one ``ls-tree`` row (mode, type, blob, path)."""
    names = _git(repo, "for-each-ref", "--format=%(refname)", "refs/ouroboros/kept-staging/").split()
    return {name: _git(repo, "ls-tree", "-r", name).strip() for name in names}


def _hand_staged_b(repo):
    """A hand stages B (executable, as ``--chmod=+x`` stages it under either ``core.fileMode``) for own.txt, then
    writes C: the index entry the flag replaces. C's mode is whatever Git's own add gives it."""
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "--chmod=+x", "own.txt")
    b = _git(repo, "ls-files", "-s", "own.txt").split("\t")[0]
    assert b.startswith("100755 "), b
    (repo / "own.txt").write_bytes(b"working C\n")
    return b


@pytest.mark.parametrize("filemode", ["true", "false"])
def test_a_replaced_staged_entry_is_kept_in_git_through_the_call_and_dropped_once_returned(task, monkeypatch, filemode):
    """Before the call stages C over the hand's B, Git keeps B (mode and blob) under this task's ref, so a worker that
    dies mid-wave leaves it reachable; the red exit returns B and drops the ref. Without a hand-staged entry no ref."""
    repo, at_gate = task.repo_dir, []
    _git(repo, "config", "core.fileMode", filemode)
    b = _hand_staged_b(repo)
    tests = lambda *_a, **_kw: at_gate.append((_git(repo, "ls-files", "-s", "own.txt"), _kept_refs(repo))) or "1 failed"  # noqa: E731

    result = _commit(task, monkeypatch, ["own.txt"], tests=tests, stage_working_files=True)

    (staged, refs), = at_gate
    mode = "100644" if filemode == "true" else "100755"  # Git's own add: the file's mode, or the index's under false
    assert staged.split()[:2] == [mode, _blob_id(repo, b"working C\n")], (staged, result)
    (name, row), = refs.items()
    assert name.startswith("refs/ouroboros/kept-staging/") and row == b.replace(" 0", "").replace(
        "100755 ", "100755 blob ") + "\town.txt", (row, b)
    assert _git(repo, "ls-files", "-s", "own.txt").split("\t")[0] == b and _kept_refs(repo) == {}, result
    _git(repo, "reset", "-q", "--", "own.txt")
    (repo / "a.txt").write_bytes(b"plain\n")
    _commit(task, monkeypatch, ["a.txt"], tests=lambda *_a, **_kw: at_gate.append(_kept_refs(repo)) or "1 failed")
    assert len(at_gate) == 2 and at_gate[-1] == {}, "an ordinary call over nothing staged keeps nothing"


def test_an_entry_a_stopped_worker_left_replaced_is_named_never_returned_by_itself(task, monkeypatch):
    """A worker stops after replacing B (its exit never ran): a later worker of the task names the kept ref and the
    command at its first call and returns nothing itself; once the hand stages B again, the ref is dropped."""
    from ouroboros.tools import git_review_cycle, kept_staging
    from ouroboros.tools.git_plumbing import _head_identity, _top

    repo = task.repo_dir
    b = _hand_staged_b(repo)
    for module in (git, git_review_cycle):  # the worker stops: no exit settles its staging
        monkeypatch.setattr(module, "_settle_own_staging", lambda ctx, **kw: "")
    _commit(task, monkeypatch, ["own.txt"], tests=lambda *_a, **_kw: "1 failed", stage_working_files=True)
    (name, _row), = _kept_refs(repo).items()
    c = _git(repo, "ls-files", "-s", "own.txt")
    monkeypatch.undo()
    restarted = ToolContext(repo_dir=repo, drive_root=task.drive_root, task_id=task.task_id,
                            emit_progress_fn=lambda *a: None)

    note = kept_staging.unresolved(restarted, _top(repo)[0], _head_identity(repo), None)[name]

    assert f"replaced the entry staged for own.txt and did not return it; Git keeps it as {name}" in note, note
    assert _git(repo, "ls-files", "-s", "own.txt") == c, "never replayed: a later hand may have staged it since"
    subprocess.run(f"git ls-tree -r -z {name} | git update-index -z --index-info", shell=True, cwd=repo, check=True)
    assert _git(repo, "ls-files", "-s", "own.txt").split("\t")[0] == b
    assert kept_staging.unresolved(restarted, _top(repo)[0], "", None) == _kept_refs(repo) == {}


def test_a_refused_undo_names_the_kept_entry_and_never_replays_it_over_a_hand(task, monkeypatch):
    """A foreign ``index.lock`` refuses the exit's return of B: the warning names the ref that keeps B and how to
    stage it; once the hand stages C itself the ref stays, nothing replays it, and its command still stages B."""
    from ouroboros.tools import git_review_cycle

    repo, lock = task.repo_dir, task.repo_dir / ".git" / "index.lock"
    b = _hand_staged_b(repo)
    settle = git._settle_own_staging
    for module in (git, git_review_cycle):
        monkeypatch.setattr(module, "_settle_own_staging", lambda ctx, **kw: (
            kw.get("retain") or lock.write_bytes(b"another Git\n"), settle(ctx, **kw))[1])

    result = _commit(task, monkeypatch, ["own.txt"], tests=lambda *_a, **_kw: "1 failed", stage_working_files=True)

    lock.unlink()
    (name, _row), = _kept_refs(repo).items()
    warning = result.split("⚠️ GIT_WARNING (reset): ")[1]
    assert "Git refused to undo" in warning and f"The entry staged before for own.txt is kept in Git as {name}" in (
        warning), warning
    assert "git update-ref -d" in warning and _git(repo, "show", ":own.txt") == "working C\n"
    monkeypatch.undo()
    _git(repo, "add", "own.txt")  # the hand takes C itself: an independent staging
    restarted = ToolContext(repo_dir=repo, drive_root=task.drive_root, task_id=task.task_id,
                            emit_progress_fn=lambda *a: None)
    from ouroboros.tools import kept_staging
    from ouroboros.tools.git_plumbing import _top

    assert name in kept_staging.unresolved(restarted, _top(repo)[0], "", None)
    assert _git(repo, "show", ":own.txt") == "working C\n" and list(_kept_refs(repo)) == [name]
    subprocess.run(f"git ls-tree -r -z {name} | git update-index -z --index-info", shell=True, cwd=repo, check=True)
    assert _git(repo, "ls-files", "-s", "own.txt").split("\t")[0] == b


def test_a_recreated_staged_deletion_and_a_staged_submodule_commit_are_kept_too(task):
    """The other entries a call may replace: a staged deletion the #2417 path re-adds keeps a ``-deleted`` ref (an empty
    tree; ``git rm --cached`` stages it again), a staged gitlink its commit id, which needs no object here. Neither
    write runs where HEAD holds the entry."""
    from ouroboros.tools import kept_staging
    from ouroboros.tools.git_plumbing import _top

    repo, gitlink = task.repo_dir, "160000 " + "c" * 40 + " 0"
    top, head = _top(repo)[0], _git(repo, "rev-parse", "HEAD").strip()
    refs = kept_staging.keep(task, top, {"gone.txt": None, "deps/lib": (gitlink,)})

    deleted, = (ref for ref in refs if ref.endswith("-deleted"))
    link, = set(refs) - {deleted}
    assert set(_kept_refs(repo)) == set(refs) and _kept_refs(repo)[deleted] == ""
    assert _kept_refs(repo)[link] == "160000 commit " + "c" * 40 + "\tdeps/lib"
    note = "; ".join(kept_staging.unresolved(task, top, head, None).values())
    assert "--literal-pathspecs rm --cached --" in note and deleted in note and "deps/lib" in note, note
    _git(repo, "--literal-pathspecs", "rm", "--cached", "--", "gone.txt")  # the deletion is staged; its ref goes
    kept_staging.unresolved(task, top, head, None)
    assert list(_kept_refs(repo)) == [link]


def test_two_entries_of_one_blob_keep_two_refs_and_returning_one_leaves_the_other(task):
    """An unreturned B (executable) and a later D of the same blob but another mode are two entries: D's return drops
    only D's ref, B's mode binding stays."""
    from ouroboros.tools import kept_staging
    from ouroboros.tools.git_plumbing import _top

    repo, top = task.repo_dir, _top(task.repo_dir)[0]
    blob = _blob_id(repo, b"base\n")
    b, d = ("100755 " + blob + " 0",), ("100644 " + blob + " 0",)
    first, = kept_staging.keep(task, top, {"own.txt": b})
    second, = kept_staging.keep(task, top, {"own.txt": d})
    assert first != second and set(_kept_refs(repo)) == {first, second}
    kept_staging.release(top, {kept_staging.name(kept_staging.prefix(task), "own.txt", d)})
    assert _kept_refs(repo) == {first: "100755 blob " + blob + "\town.txt"}


def test_task_ids_with_dot_and_underscore_keep_separate_recovery_refs(task):
    from ouroboros.tools import kept_staging

    repo = task.repo_dir
    entry = index_entries(repo, ["own.txt"])["own.txt"]
    first = ToolContext(repo_dir=repo, drive_root=task.drive_root, task_id="task.a")
    second = ToolContext(repo_dir=repo, drive_root=task.drive_root, task_id="task_a")
    one, = kept_staging.keep(first, repo, {"own.txt": entry})
    two, = kept_staging.keep(second, repo, {"own.txt": entry})

    assert one != two and set(kept_staging.listed(first, repo)) == {one}
    assert kept_staging.release(repo, {one}) == ""
    assert set(_kept_refs(repo)) == {two} and kept_staging.listed(second, repo)[two]["task_id"] == "task_a"
