"""Reviewed commits apply the test policy before the pool panel in the system repository.

The advisory bypass this module used to pin is gone with the advisory (decision 3A): the
deterministic checks and the tests run ahead of the review pool panel. The suite runs
before any commit to the body, a documentation-only diff included (owner answer A,
2026-10-08); ``skip_tests`` is the one exemption, and a managed resolution pays the suite
even then. Skipping the look does not waive the tests.
"""
import json
import subprocess

import pytest

from tests.test_receptive_commit_review import (  # noqa: F401 -- ``author`` is the shared fixture
    _closed_uncollected_wave,
    _commit,
    _join,
    _tests_ran,
    author,
)


def _make_staged_repo(tmp_path):
    """Repo helper with one staged change so the stage cycle reaches the test gate."""
    from ouroboros.tools.registry import ToolContext
    repo = tmp_path / "repo"
    repo.mkdir()
    drive = tmp_path / "drive"
    drive.mkdir()
    (drive / "logs").mkdir(parents=True)
    (drive / "locks").mkdir(parents=True)
    subprocess.run(["git", "init"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@t"], cwd=str(repo), capture_output=True)
    (repo / "dummy.txt").write_text("init", encoding="utf-8")
    subprocess.run(["git", "add", "-A"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(repo), capture_output=True)
    subprocess.run(["git", "branch", "-M", "ouroboros"], cwd=str(repo), capture_output=True)
    # One uncommitted change so `git status --porcelain` is non-empty after the stage
    # cycle runs `git add -A` internally.
    (repo / "new_change.txt").write_text("something", encoding="utf-8")
    # A serving-checkout commit needs a numbered release, including this prose diff.
    (repo / "VERSION").write_text("1.0.1\n", encoding="utf-8")
    (repo / "README.md").write_text(
        "[![Version 1.0.1](https://img.shields.io/badge/version-1.0.1-green.svg)]\n"
        "## Version History\n| 1.0.1 | today | fixture release |\n", encoding="utf-8")
    return ToolContext(repo_dir=repo, drive_root=drive)


class TestEveryCommitRunsTheTests:
    @staticmethod
    def _stub_cycle(monkeypatch, git_mod, called, *, tests_result):
        def _fake_tests(ctx, **kw):
            called["tests"] += 1
            return tests_result

        def _fake_parallel(*a, **kw):
            called["parallel"] += 1
            return None, None, "", []

        monkeypatch.setattr(git_mod, "_run_review_preflight_tests", _fake_tests)
        monkeypatch.setattr(git_mod, "_run_parallel_review", _fake_parallel)
        monkeypatch.setattr(git_mod, "_aggregate_review_verdict", lambda *a, **kw: (False, "", "", [], []))

    @pytest.mark.parametrize("skip", [False, True])
    def test_a_failing_suite_blocks_before_the_panel(self, tmp_path, monkeypatch, skip):
        from ouroboros.tools import git as git_mod

        ctx = _make_staged_repo(tmp_path)
        called = {"tests": 0, "parallel": 0}
        self._stub_cycle(monkeypatch, git_mod, called, tests_result="FAILED: 2 failed, 5 passed")
        outcome = git_mod._run_reviewed_stage_cycle(
            ctx, commit_message="failing suite", commit_start=0.0, skip_advisory_pre_review=skip)
        assert called == {"tests": 1, "parallel": 0}
        assert outcome["status"] == "blocked" and outcome["block_reason"] == "tests_preflight_blocked"
        assert "TESTS_PREFLIGHT_BLOCKED" in outcome["message"]

    @pytest.mark.parametrize("skip", [False, True])
    def test_a_passing_suite_reaches_the_panel(self, tmp_path, monkeypatch, skip):
        from ouroboros.tools import git as git_mod

        ctx = _make_staged_repo(tmp_path)
        called = {"tests": 0, "parallel": 0}
        self._stub_cycle(monkeypatch, git_mod, called, tests_result=None)
        outcome = git_mod._run_reviewed_stage_cycle(
            ctx, commit_message="passing suite", commit_start=0.0, skip_advisory_pre_review=skip)
        assert called == {"tests": 1, "parallel": 1}
        assert outcome.get("block_reason") != "tests_preflight_blocked"
        assert ctx._commit_preflight["status"] == ("skipped" if skip else "not_performed")

    def test_the_bench_env_reaches_review_without_pytest(self, tmp_path, monkeypatch):
        """Bench contract (e1v2/CLB): OUROBOROS_PRE_PUSH_TESTS=0 no-ops the preflight INSIDE
        _run_review_preflight_tests, so the flow reaches the panel with zero pytest spawn."""
        from ouroboros import preflight_runner
        from ouroboros.tools import git as git_mod

        ctx = _make_staged_repo(tmp_path)
        monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "0")
        called = {"parallel": 0, "pytest": 0}

        def _no_pytest(*a, **kw):
            called["pytest"] += 1
            raise AssertionError("real pytest must not spawn under OUROBOROS_PRE_PUSH_TESTS=0")

        def _fake_parallel(*a, **kw):
            called["parallel"] += 1
            return None, None, "", []

        monkeypatch.setattr(preflight_runner, "run_hermetic_pytest", _no_pytest)
        monkeypatch.setattr(git_mod, "_run_parallel_review", _fake_parallel)
        monkeypatch.setattr(git_mod, "_aggregate_review_verdict", lambda *a, **kw: (False, "", "", [], []))
        outcome = git_mod._run_reviewed_stage_cycle(ctx, commit_message="bench env", commit_start=0.0)
        assert called == {"parallel": 1, "pytest": 0}
        assert outcome.get("block_reason") != "tests_preflight_blocked"

    def test_rename_sources_reach_the_gate(self, tmp_path, monkeypatch):
        """The gate classifies the same rename/copy source paths as protected-path
        classification does, not only `git diff --name-only` output."""
        from ouroboros.tools import git as git_mod

        ctx = _make_staged_repo(tmp_path)
        repo = ctx.repo_dir
        subprocess.run(["git", "add", "-A"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-qm", "add"], cwd=str(repo), check=True, capture_output=True)
        (repo / "dummy.txt").rename(repo / "renamed.txt")
        captured = {}

        def _gate(ctx, commit_message, commit_start, *, classification_paths, **kw):
            captured["paths"] = list(classification_paths)
            return {"status": "blocked", "message": "blocked for test", "block_reason": "preflight"}

        monkeypatch.setattr(git_mod, "_preflight_and_tests_gate", _gate)
        outcome = git_mod._run_reviewed_stage_cycle(ctx, commit_message="rename", commit_start=0.0)
        assert outcome["block_reason"] == "preflight"
        assert {"dummy.txt", "renamed.txt"} <= set(captured["paths"])


class TestCommitReviewedLandsInTheSystemRepository:
    """commit_reviewed is the landing in Ouroboros's own body: any other root is
    refused before anything is staged or reviewed, and points at review_change."""

    def _state(self, repo):
        return (subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(repo), capture_output=True, text=True).stdout,
                subprocess.run(["git", "status", "--porcelain"], cwd=str(repo), capture_output=True, text=True).stdout)

    def test_another_root_is_refused_toward_review_change(self, tmp_path, monkeypatch):
        from ouroboros.tools import git as git_mod

        ctx = _make_staged_repo(tmp_path)
        before = self._state(ctx.repo_dir)

        def _no_review(*a, **kw):
            raise AssertionError("a refused root must not reach the review")

        monkeypatch.setattr(git_mod, "_run_reviewed_stage_cycle", _no_review)
        monkeypatch.setattr(git_mod, "_run_parallel_review", _no_review)
        # The registered handler names this call's review record on every outcome; a
        # refusal before any staging, review or record is ID-less, even when an
        # earlier call's id still sits on the context.
        ctx._current_review_record_id = "rl-stale-from-an-earlier-call"
        for root in ("active_workspace", str(tmp_path / "project"), "user_files"):
            result = git_mod._commit_reviewed(ctx, commit_message="land the project", root=root)
            assert result.startswith("⚠️ TOOL_ARG_ERROR: commit_reviewed lands in the system repository")
            assert "review_change" in result and "ordinary git" in result
            assert "review_record_id" not in result and "rl-stale" not in result
        assert self._state(ctx.repo_dir) == before

    def test_the_dispatcher_delivers_the_refusal_for_both_names(self, tmp_path, monkeypatch):
        from ouroboros.tools import git as git_mod
        from ouroboros.tools.registry import ToolRegistry

        ctx = _make_staged_repo(tmp_path)
        monkeypatch.setattr("ouroboros.safety.check_safety", lambda *_a, **_k: (True, ""))
        monkeypatch.setattr(git_mod, "_run_reviewed_stage_cycle",
                            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("must not review")))
        registry = ToolRegistry(ctx.repo_dir, ctx.drive_root)
        registry.set_context(ctx)
        advertised = registry.get_schema_by_name("commit_reviewed")["function"]["parameters"]["properties"]["root"]
        assert advertised["enum"] == ["system_repo"]
        # The older name is a hidden alias (never advertised, still dispatched), so its
        # root is read from the registered entry the dispatcher validates against.
        assert registry.get_schema_by_name("vcs_commit_reviewed") is None
        for name in ("commit_reviewed", "vcs_commit_reviewed"):
            root_schema = registry._entries[name].schema["parameters"]["properties"]["root"]
            assert root_schema["enum"] == ["system_repo"]
            result = registry.execute(name, {"commit_message": "land the project", "root": "active_workspace"})
            assert "commit_reviewed lands in the system repository" in result and "review_change" in result

    def test_no_root_and_the_system_repo_keep_todays_path(self, tmp_path):
        from ouroboros.tools import git as git_mod

        ctx = _make_staged_repo(tmp_path)
        answers = {repr(kwargs): git_mod._commit_reviewed(ctx, commit_message="", **kwargs)
                   for kwargs in ({}, {"root": ""}, {"root": "system_repo"})}
        assert len(set(answers.values())) == 1, answers
        assert "commit_message must be non-empty" in next(iter(answers.values()))


def _attempt(ctx, name, execution, *, returncode=None, subject=None):
    from ouroboros.preflight_inventory import record_failed_attempt

    path = ctx.drive_root / name
    ctx._preflight_test_evidence = str(path)
    lanes = [] if returncode is None else [{"lane": "pytest", "returncode": returncode}]
    record_failed_attempt(ctx, None, subject, None, {"path": path, "execution": execution, "lanes": lanes})
    return "test gate blocked"


def _handback(text):
    return json.JSONDecoder().raw_decode(text, text.index("\n{") + 1)[0]


class TestCollectedRecordTestsFact:
    """What a record's ``tests`` fact says after later calls collect its wave at $0 (#5180): only what THIS call's
    gate ran. A rerun that failed never reads as the earlier pass, a gate that executed no suite claims no reran
    test, and a call that ran none leaves the record's own fact alone."""

    @pytest.mark.parametrize("runner, execution, rc, policy, result, reason, label", [
        ("red", "executed", 1, "run", "failed", "tests_preflight_blocked", "ran"),
        ("no-start", "not_run", None, "NOT_RUN", "unknown", "tests_not_started", "not run: the runner failed"),
        ("interrupted", "executed", 5, "run", "unknown", "tests_interrupted", "interrupted:"),
        ("unknown", "attempted", None, "NOT_RUN", "unknown", "tests_execution_unavailable", "unknown:"),
    ], ids=["red", "no-start", "interrupted", "unknown"])
    def test_the_first_cyber_pro_wave_records_what_its_own_gate_observed(
            self, author, monkeypatch, runner, execution, rc, policy, result, reason, label):  # noqa: F811
        """The first record and its handback both say what the runner's attempt observed; neither reports a pass."""
        from ouroboros import config, review_ledger
        from tests.test_receptive_commit_review import _reference

        a = author
        config.reset_runtime_mode_baseline_for_tests()
        config.initialize_runtime_mode_baseline("cyber_pro")
        try:
            monkeypatch.setattr(a.git, "_run_review_preflight_tests", lambda ctx, **_: _attempt(
                ctx, f"test-{runner}", execution, returncode=rc))
            a.reviewer.release()
            outcome = {}
            _join(_commit(a, outcome))
            assert outcome["result"].startswith("Review outcome returned before commit."), outcome["result"]
            record = review_ledger.load_record(review_ledger.ledger_root(a.ctx),
                                               _reference(outcome["result"])["review_record_id"])
            assert record["tests"] == {"policy": policy, "result": result, "reason": reason}
            handback = _handback(outcome["result"])
            exhibit = handback["tests_exhibit"]
            assert exhibit["status"] == "not_run" and exhibit["tests_this_call"].startswith(label)
            assert handback.get("test_run_this_call") == {"red": {"outcome": "failed"},
                                                         "interrupted": {"outcome": "interrupted"}}.get(runner)
            assert sorted(a.reviewer.rounds) == ["m1", "m2"]
        finally:
            config.reset_runtime_mode_baseline_for_tests()
            config.initialize_runtime_mode_baseline("pro")

    @pytest.mark.parametrize("rc, outcome, result, reason, label", [
        (1, "failed", "failed", "tests_preflight_blocked", "ran"),
        (5, "interrupted", "unknown", "tests_interrupted", "interrupted:"),
    ], ids=["failed", "interrupted"])
    def test_a_later_collection_reports_only_the_tests_it_ran(
            self, author, monkeypatch, rc, outcome, result, reason, label):  # noqa: F811
        from ouroboros import commit_admission, config, review_ledger
        from ouroboros.preflight_receipts import canonical_data_root

        a = author
        monkeypatch.setattr(a.git, "_run_review_preflight_tests", _tests_ran)
        _row, reference = _closed_uncollected_wave(a)
        root = review_ledger.ledger_root(a.ctx)
        unavailable = {"policy": "NOT_RUN", "result": "unknown", "reason": "tests_execution_unavailable"}

        def record():
            return review_ledger.load_record(root, reference["review_record_id"])

        dispatch = record()
        frozen = dispatch["preflight_execution"]
        passed = {"policy": "run", "result": "passed", "proof": "candidate_bound",
                  "tested": frozen["tested"]}
        assert dispatch["tests"] == passed and frozen["status"] == "passed"
        assert frozen["tested"]["file_surface"] == "worktree"
        skipped = {}
        _join(_commit(a, skipped, skip_tests=True))
        assert record()["tests"] == passed, "a collection that runs no tests adds nothing and removes nothing"
        keys = ("tier", "node_lane", "tested")  # retain both #5459 lane scope and #4979 file identity
        expected_exhibit = {key: frozen[key] for key in keys}
        skipped_feedback = _handback(skipped["result"])
        skipped_exhibit = skipped_feedback["tests_exhibit"]
        assert {key: skipped_exhibit[key] for key in keys} == expected_exhibit
        assert skipped_exhibit["tests_this_call"] == "skipped by the author"
        assert "test_run_this_call" not in skipped_feedback

        unrelated = a.repo / "unselected.py"
        unrelated.write_text("value = 'not in the reviewed index'\n", encoding="utf-8")
        subjects = []

        def _unfinished(ctx, *_args, **_kwargs):
            subject = commit_admission.capture_preflight_test_subject(ctx.repo_dir, data_root=canonical_data_root(ctx))
            assert subject is not None
            subjects.append(subject)
            return _attempt(ctx, f"test-unfinished-{len(subjects)}", "executed", returncode=rc, subject=subject)

        config.reset_runtime_mode_baseline_for_tests()
        config.initialize_runtime_mode_baseline("cyber_pro")  # collects on over a red suite
        try:
            monkeypatch.setattr(a.git, "_run_review_preflight_tests", _unfinished)
            before = record()
            collected = {}
            _join(_commit(a, collected))
            settled = record()
            assert collected["result"].startswith("Review outcome returned before commit."), collected["result"]
            [subject] = subjects  # the wave is collected at $0 and its tests rerun once
            tested = {**subject.tested_checkout, "worktree_vs_subject": "different_git_inputs"}
            assert tested["head"] == frozen["tested"]["head"] and tested["index_tree"] == frozen["tested"]["index_tree"]
            assert tested["tree"] != frozen["tested"]["tree"] and tested["worktree_vs_index"] == "different_git_tree"
            comparison = {"tested": tested, "relation": "same_bytes", "compared_with": "the live checkout", "differs": []}
            current = {"policy": "run", "result": result, "reason": reason, **comparison}
            assert settled["tests"] == current
            assert settled["preflight_execution"] == dispatch["preflight_execution"], "the dispatch's frozen exhibit stays"
            handback = _handback(collected["result"])
            exhibit = handback["tests_exhibit"]
            assert exhibit["status"] == "passed" and exhibit["tests_this_call"].startswith(label)
            assert {key: exhibit[key] for key in keys} == expected_exhibit, exhibit
            assert handback["test_run_this_call"] == {"outcome": outcome, **comparison}
            assert settled["verdict"] == before["verdict"] and settled["state"] == before["state"]
            assert [(row["seat_id"], row["answers"]) for row in settled["rows"]] == [
                (row["seat_id"], row["answers"]) for row in before["rows"]], "the seats' answers are the review's"

            _join(_commit(a, {}))
            assert len(subjects) == 2 and record()["tests"] == current, "a second run keeps only its own fact"

            # The runner errored before recording an attempt of its own: the red row the call before left on the
            # context is not this call's evidence, so this call claims no reran test.
            monkeypatch.setattr(a.git, "_run_review_preflight_tests",
                                lambda *_a, **_kw: "⚠️ Unexpected error running tests: the harness refused")
            aborted = {}
            _join(_commit(a, aborted))
            assert record()["tests"] == unavailable
            aborted_feedback = _handback(aborted["result"])
            assert aborted_feedback["tests_exhibit"]["tests_this_call"].startswith("unknown:")
            assert "test_run_this_call" not in aborted_feedback

            # A no-op None (the policy-skip shape: ``OUROBOROS_PRE_PUSH_TESTS=0``, no suite) stamps no passed
            # proof, so it claims no reran test either.
            monkeypatch.setattr(a.git, "_run_review_preflight_tests", lambda *_a, **_kw: None)
            _join(_commit(a, {}))
            assert record()["tests"] == unavailable, "nothing executed: the last fact is kept, not restamped"

            # A fresh green execution is distinct from replaying the original exhibit, too.
            unrelated.unlink()

            def _green(ctx, *_args, **_kwargs):
                ctx._preflight_test_evidence = str(ctx.drive_root / "test-green")
                _tests_ran(ctx)
                commit_admission.log_preflight_test_proof(ctx, ctx._preflight_test_proof, reused=False, phase="pre_commit")

            monkeypatch.setattr(a.git, "_run_review_preflight_tests", _green)
            green = {}
            _join(_commit(a, green))
            assert record()["tests"] == passed, "an actual green rerun honestly replaces the fact"
            assert _handback(green["result"])["test_run_this_call"] == {"outcome": "passed", "tested": frozen["tested"]}
            assert sorted(a.reviewer.rounds) == ["m1", "m2"], "no collection ever bought a wave"
        finally:
            config.reset_runtime_mode_baseline_for_tests()
            config.initialize_runtime_mode_baseline("pro")
