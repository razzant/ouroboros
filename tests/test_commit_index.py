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
from ouroboros.tools.tool_result import _install_tool_result_sidecar, _published_tool_result, _restore_tool_result_sidecar
from tests._review_change_fixtures import CONTINUATION_DROPS, LANDING_DECISION, returned_reference


def _git(repo: pathlib.Path, *args: str) -> str:
    return subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True).stdout.decode("utf-8")


def _index(repo: pathlib.Path) -> dict:
    """Each HEAD-to-index row, rename sides apart: what a review and a commit take."""
    rows = _git(repo, "diff", "--cached", "--no-renames", "--name-status", "-z").split("\0")
    return dict(zip(rows[1::2], rows[0::2]))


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
        (repo / name).write_text("base\n", encoding="utf-8")
    (repo / "VERSION").write_text("1.0.0\n", encoding="utf-8")  # the reviewed-commit binding reads it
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
    _head, target = _staged_merge(task, "diverged")
    merging = _merge_state(repo)
    monkeypatch.setattr(git_ops, "REPO_DIR", repo)
    if text_newline is not None:
        # Model Windows text-mode translation on any host; Git itself wrote the baseline bytes.
        original_open = pathlib.Path.open

        def open_with_platform_newline(path, mode="r", *args, **kwargs):
            if path.name == "MERGE_HEAD" and mode == "w" and kwargs.get("newline") is None:
                kwargs["newline"] = text_newline
            return original_open(path, mode, *args, **kwargs)

        monkeypatch.setattr(pathlib.Path, "open", open_with_platform_newline)

    git._unstage_candidate(SimpleNamespace(repo_dir=repo, _staged_selection=WHOLE_INDEX))
    reestablish_merge_head(target)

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
def test_a_prestaged_version_stays_through_each_exit_and_lands(task, monkeypatch, disk, paths):
    """The owner's staged version B is what the index holds when the tests gate stand-in reads ``:own.txt``, what a red
    tests gate and a FAIL returned before Git leave staged, and what lands; the file on disk is never staged over it."""
    repo, seen = task.repo_dir, []
    (repo / "own.txt").write_bytes(b"staged B\n")
    _git(repo, "add", "own.txt")
    (repo / "own.txt").write_bytes(disk)
    staged = _git(repo, "ls-files", "-s", "own.txt")

    for result in (_commit(task, monkeypatch, paths, tests=_gate(repo, seen, "1 failed")),
                   _commit(task, monkeypatch, paths, verdict="FAIL", tests=_gate(repo, seen))):
        assert _git(repo, "ls-files", "-s", "own.txt") == staged and (repo / "own.txt").read_bytes() == disk, result
    landed = _commit(task, monkeypatch, paths, tests=_gate(repo, seen),
                     review_rebuttal="the inert critic's finding is answered")

    assert "OK: committed" in landed and _committed(repo)["own.txt"] == "M", landed  # omitted paths add .gitignore
    assert _git(repo, "show", "HEAD:own.txt") == "staged B\n" and (repo / "own.txt").read_bytes() == disk
    assert len(seen) >= 3 and set(seen) == {"staged B\n"}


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
        (repo / "a.txt").write_text("the owner's later version\n", encoding="utf-8")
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
        (repo / "own.txt").write_text("moved after the peer was matched\n", encoding="utf-8")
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
    if case in {"peer", "resumed"}:
        assert refused is None and classified == ["own.txt"]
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
    (repo / "own.txt").write_text("the call's change\n", encoding="utf-8")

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
    (repo / "own.txt").write_text("the call's change\n", encoding="utf-8")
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
])
def test_only_one_handed_back_outcome_proves_a_closed_wave(task, monkeypatch, rows, owns):
    """A tail is closed only on exactly one row of its task and record, ``reviewed`` in ``review_only`` with no
    custody; an open late_wait keeps its staging carried; anything else proves nothing (#3544)."""
    from types import SimpleNamespace

    from ouroboros import review_state
    from ouroboros.tools.git_plumbing import _wave_owns_staging

    attempts = [SimpleNamespace(review_record_id="rec", task_id=str(task.task_id), status=status, phase=phase,
                                active=active) for status, phase, active in rows]
    monkeypatch.setattr(review_state, "load_state", lambda _root: SimpleNamespace(attempts=attempts))
    monkeypatch.setattr(review_state, "_attempt_has_active_review_custody", lambda row: row.active)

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
    (repo / "own.txt").write_text("staged B\n", encoding="utf-8")
    _git(repo, "add", "own.txt")
    (repo / "a.txt").write_text("the call's change\n", encoding="utf-8")
    head = _git(repo, "rev-parse", "HEAD")

    def run_cmd(cmd, *args, **kwargs):
        if list(cmd[:2]) == ["git", "commit"]:
            raise failure("refused")
        return real(cmd, *args, **kwargs)
    monkeypatch.setattr(git, "run_cmd", run_cmd)

    result = _commit(task, monkeypatch, ["own.txt", "a.txt"])

    assert "GIT_ERROR (commit)" in result and _git(repo, "rev-parse", "HEAD") == head, result
    assert _git(repo, "show", ":own.txt") == "staged B\n"
    assert _index(repo) == ({"own.txt": "M"} if failure is RuntimeError else {"own.txt": "M", "a.txt": "M"})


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

    assert "1 failed" in result and len(at_gate) == 1, result
    assert at_gate[0] == before == index_entries(repo, [name, "own.txt/child.txt", "d"]), (at_gate, result)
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

    result = _commit(task, monkeypatch, tests=tests)

    assert "1 failed" in result and at_gate == [staged] and index_entries(repo, [name]) == staged, (at_gate, result)
    assert (repo / name).read_bytes() == b"on disk C\n"


@pytest.mark.parametrize("name", ["plain.py", pytest.param("cr\r.py", marks=pytest.mark.skipif(
    sys.platform == "win32", reason="a carriage return is no Windows file name"))])
def test_a_prestaged_name_with_a_carriage_return_lands_its_staged_bytes(task, monkeypatch, name):
    """The CR name through the public commit_reviewed and the author's acceptance, real Git, an inert panel: the
    syntax check compiles the staged B (the broken C on disk would block) and the commit takes B under its literal
    name, C staying on disk. The agent-repo marker is committed and empty: present by its entry, not its bytes."""
    repo = task.repo_dir
    (repo / "ouroboros").mkdir()
    (repo / "ouroboros" / "__init__.py").write_bytes(b"")
    _git(repo, "add", "ouroboros/__init__.py")
    _git(repo, "commit", "-qm", "marker")
    staged, disk = b"value = 1\n", b"value = (\n"
    (repo / name).write_bytes(staged)
    _git(repo, "add", "--", name)
    (repo / name).write_bytes(disk)
    blob_b = subprocess.run(["git", "hash-object", "--stdin"], cwd=repo, input=staged, check=True,
                            capture_output=True).stdout.decode("ascii").strip()
    head, door = _git(repo, "rev-parse", "HEAD").strip(), _public_door()

    first = _commit(task, monkeypatch, door=door, land=False)

    assert first.startswith("Review outcome returned before commit") and "syntax errors" not in first, first
    assert _git(repo, "rev-parse", "HEAD").strip() == head and _git(repo, "rev-parse", f":{name}").strip() == blob_b
    landed = door(task, "candidate", skip_advisory_review=True, review_reference=returned_reference(first),
                  author_disposition=dict(LANDING_DECISION))

    assert "OK: committed" in landed and _git(repo, "rev-parse", "HEAD~1").strip() == head, landed
    assert {path: kind for path, kind in _committed(repo).items() if path != ".gitignore"} == {name: "A"}
    assert _git(repo, "rev-parse", f"HEAD:{name}").strip() == blob_b == _git(repo, "rev-parse", f":{name}").strip()
    assert (repo / name).read_bytes() == disk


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
    (repo / "own.txt").write_text("reviewed\n", encoding="utf-8")
    _git(repo, "add", "own.txt")  # the hand's add, equal to what the closed wave once held
    held = index_entries(repo, ["own.txt"])["own.txt"]
    task._own_staging_tail = OwnStaging(_head_identity(repo), "closed-wave", {"own.txt": (orig, held, held)})
    _wave_rows(task, "closed-wave", *rows)
    (repo / "own.txt").write_text("later on disk\n", encoding="utf-8")
    at_gate = []

    result = _commit(task, monkeypatch, tests=lambda *_a, **_kw: at_gate.append(_git(repo, "show", ":own.txt"))
                     or "1 failed")

    assert "1 failed" in result and at_gate == ["reviewed\n"], (at_gate, result)
    assert index_entries(repo, ["own.txt"])["own.txt"] == held and task._own_staging_tail is None
