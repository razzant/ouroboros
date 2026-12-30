"""Terminal-Bench scores on Harbor's assigned attempts, including failed and missing trials."""

import json
from pathlib import Path

import pytest

from devtools.benchmarks.terminal_bench import run_tb, tb_trial_audit
from devtools.benchmarks.terminal_bench.datasets import TASK_COUNTS, TB21, TB41, TB41_CPU


def _lock(job, tasks, version=3):
    rows = [{"task": {"name": name}} for name in tasks]
    (job / "lock.json").write_text(json.dumps({"schema_version": version, "trials": rows}), encoding="utf-8")


def _trial(task, reward, *, exception=None, valid=True, cost=None):
    return json.dumps({
        "task_name": task,
        "agent_result": {"cost_usd": cost},
        "verifier_result": {"rewards": {"reward": reward}} if reward is not None else None,
        "exception_info": {"exception_type": exception} if exception else None,
        "reward_valid": valid,
    }).encode()


def _ledger(job, **run):
    return run_tb.write_disclosure_ledger(job_dir=job, out_path=job / "ledger.json", run_meta=run)


def _source(job, trial, head="a" * 40, *, dirty=False, known=True, product="1" * 64, ours="3" * 64):
    """What the agent writes beside a trial's logs before it installs Ouroboros there (``source_copy``)."""
    (job / trial / "agent/source-provenance.json").write_text(
        json.dumps({"head": head, "status_available": known, "dirty": dirty, "copied_tree": {"sha256": product},
                    "agent_files": {"sha256": ours}}), encoding="utf-8")


def test_offline_audit_of_relative_job_directory_reads_the_lock(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _lock(tmp_path, ["one", "two"])
    ledger = _ledger(Path("."), dataset=TB41)
    assert ledger["assigned_trial_count"] == ledger["missing_trial_count"] == 2
    assert ledger["accuracy_pct"] == 0 and ledger["per_task_pass_rate"] == {"one": 0.0, "two": 0.0}


@pytest.mark.parametrize("dataset", [TB41, TB41_CPU])
def test_hub_scoring_preserves_raw_rewards_and_counts_every_assigned_attempt(tmp_path, dataset):
    _lock(tmp_path, ["one"] * 4 + ["two"] * 3)
    for trial, raw in {
        "pass": _trial("one", 0.5),
        "graded": _trial("one", 1, exception="AgentTimeoutError"),
        "invalidated": _trial("one", 1, exception="ApiRateLimitError", valid=False),
        "ungraded": _trial("one", None, exception="HealthcheckError", valid=False),
        "wrong": _trial("two", 0),
        "broken": b"{",
    }.items():
        (tmp_path / trial).mkdir()
        (tmp_path / trial / "result.json").write_bytes(raw)
    ledger = _ledger(tmp_path, dataset=dataset)
    assert ledger["reward_distribution"] == {"1.0": 2, "0.5": 1, "0.0": 1, "null": 3}
    assert ledger["missing_trial_count"] == 1 and ledger["unreadable_trials"] == ["broken"]
    assert (ledger["n_trials"], ledger["n_scored_trials"]) == (7, 3)
    assert ledger["per_task_pass_rate"] == {"one": 0.25, "two": 0.0}
    assert (ledger["accuracy_pct"], ledger["hub_accuracy_pct"]) == (14.29, 28.57)
    assert ledger["trial_coverage_complete"] is False
    assert ledger["provider_or_infra_failure_count"] == 2
    assert ledger["reward_1_clean_count"] == 1 and ledger["wall_clock_cancellation_count"] == 1


@pytest.mark.parametrize("dataset", [TB41, TB41_CPU])
def test_a_provider_error_after_starting_a_working_service_scores_zero(tmp_path, dataset):
    """Harbor graded the running service even though the next model call failed. No Harbor exception was raised."""
    _lock(tmp_path, ["site", "site"])
    for name, reason, infra_failed in (("refused", "provider_unavailable", True), ("question", "owner_answer_needed", False)):
        trial = json.loads(_trial("site", 1.0))
        trial["trial_name"] = name
        trial["agent_result"]["metadata"] = {"summary": {
            "status": "failed", "reason_code": reason, "infra_failed": infra_failed,
        }}
        (tmp_path / name).mkdir()
        (tmp_path / name / "result.json").write_text(json.dumps(trial), encoding="utf-8")
    ledger = _ledger(tmp_path, dataset=dataset)
    assert (ledger["accuracy_pct"], ledger["hub_accuracy_pct"]) == (50.0, 100.0)
    assert (ledger["per_task_pass_rate"], ledger["hub_per_task_pass_rate"]) == ({"site": 0.5}, {"site": 1.0})
    assert ledger["provider_or_infra_failure_count"] == 1
    assert ledger["reward_distribution"] == {"1.0": 2}
    assert {t["trial_name"]: t["score"] for t in ledger["trials"]} == {"refused": 0, "question": 1}


def test_reused_job_does_not_report_accuracy_on_the_new_trials_alone(tmp_path):
    _lock(tmp_path, ["one", "two"])
    ledger = run_tb.write_disclosure_ledger(
        job_dir=tmp_path, out_path=tmp_path / "ledger.json",
        run_meta={"dataset": TB41, "harbor_job": {"binding": "reused"}, "k": 1, "assigned_tasks": ["one", "two"]},
        results=[("new", _trial("one", 1))],
    )
    assert ledger["accuracy_pct"] is ledger["hub_accuracy_pct"] is None
    assert ledger["per_task_pass_rate"] == {} and not ledger["trial_coverage_complete"]


def test_complete_coverage_needs_the_requested_attempts_and_the_unfiltered_dataset(tmp_path, monkeypatch):
    monkeypatch.setitem(TASK_COUNTS, TB41, 2)
    tasks = ["one"] * 5 + ["two"] * 5
    _lock(tmp_path, tasks)
    rows = [(str(i), _trial(task, 1)) for i, task in enumerate(tasks)]
    for trial, _raw in rows:
        (tmp_path / trial / "agent").mkdir(parents=True)
        (tmp_path / trial / "agent/trajectory.json").write_text("{}", encoding="utf-8")
        _source(tmp_path, trial)
    monkeypatch.setattr(tb_trial_audit, "direct_trial_results", lambda _job: rows)
    # An error has a record and counts as a zero. A missing record disqualifies the run.
    rows[-1] = ("last", _trial(tasks[-1], None, exception="HealthcheckError", valid=False))
    run = {"dataset": TB41, "leaderboard_valid": True, "k": 5, "source_head": "a" * 40}
    complete = _ledger(tmp_path, **run)
    assert complete["trial_coverage_complete"] and complete["run"]["leaderboard_valid"]
    assert complete["sources"] == {f"{'a' * 40} {'1' * 64} {'3' * 64}": 9} and complete["one_source"], "the last one ended before its installation"
    for moved in ({"head": "b" * 40}, {"dirty": True}, {"known": False}, {"product": "2" * 64}, {"ours": "4" * 64}):  # a commit, an edit, no answer from Git, ...
        _source(tmp_path, "3", **moved)
        ledger = _ledger(tmp_path, **run)
        assert ledger["trial_coverage_complete"] and not ledger["run"]["leaderboard_valid"]
        assert "checkout changed" in ledger["run"]["report_grade_warning"]
    _source(tmp_path, "3")
    assert not _ledger(tmp_path, **{**run, "source_head": "b" * 40})["run"]["leaderboard_valid"], "all of them on another commit than the launch"
    (tmp_path / "3/agent/source-provenance.json").unlink()
    rows[3] = ("3", _trial(tasks[3], 0))
    assert not _ledger(tmp_path, **run)["run"]["leaderboard_valid"], "a graded attempt had an agent, whatever its reward"
    rows[3] = ("3", _trial(tasks[3], 1))
    _source(tmp_path, "3")
    assert complete["accuracy_pct"] == round(100 * (len(rows) - 1) / len(rows), 2)
    assert not _ledger(tmp_path, **run, task_filters=["*"])["trial_coverage_complete"]
    assert not _ledger(tmp_path, **{**run, "k": 6})["trial_coverage_complete"]
    kept = list(rows)
    rows[:] = [(trial, _trial(task, None, exception="HealthcheckError", valid=False)) for (trial, _raw), task in zip(kept, tasks)]
    dead = _ledger(tmp_path, **run)  # every attempt is on record and none was ever graded: no measurement
    rows[:] = kept
    broken = _ledger(tmp_path, **run, harbor_returncode=1)
    for ledger, said in ((dead, "No trial reached the verifier"), (broken, "Harbor ended with an error")):
        assert ledger["trial_coverage_complete"] and not ledger["run"]["leaderboard_valid"]
        assert ledger["run"]["report_grade"] == "incomplete" and said in ledger["run"]["report_grade_warning"]
    (tmp_path / "0/agent/trajectory.json").unlink()
    unproven = _ledger(tmp_path, **run)  # the leaderboard's CI refuses the whole submission for one such attempt
    assert unproven["trial_coverage_complete"] and not unproven["run"]["leaderboard_valid"]
    assert "without a trajectory" in unproven["run"]["report_grade_warning"]
    rows.pop()
    incomplete = _ledger(tmp_path, **run)
    assert not incomplete["trial_coverage_complete"] and not incomplete["run"]["leaderboard_valid"]
    assert incomplete["accuracy_pct"] == complete["accuracy_pct"]


@pytest.mark.parametrize("costs, assigned, total, known, unknown", [
    ([0.25, 0.5], 2, 0.75, 0.75, 0), ([0.25, None], 2, None, 0.25, 1), ([0.25, 0.5], 3, None, 0.75, 1), ([None], 1, None, None, 1),
    ([0.25, float("nan"), True], 3, None, 0.25, 2)])
def test_a_total_cost_is_known_only_when_every_attempts_cost_is(tmp_path, costs, assigned, total, known, unknown):
    _lock(tmp_path, ["one"] * assigned)
    for i, cost in enumerate(costs):
        (tmp_path / str(i)).mkdir()
        (tmp_path / str(i) / "result.json").write_bytes(_trial("one", 1, cost=cost))
    ledger = _ledger(tmp_path, dataset=TB21)
    assert (ledger["total_cost_usd"], ledger["known_cost_usd"], ledger["trials_without_cost"]) == (total, known, unknown)
    assert "NaN" not in json.dumps(ledger), "a strict reader refuses the whole file"


@pytest.mark.parametrize("dataset", [TB21, run_tb.FRONTIER_HARNESS_DATASET])
def test_legacy_job_lock_uses_the_original_reward_and_carries_missing_attempts(tmp_path, dataset):
    _lock(tmp_path, ["one", "one"], version=2)
    (tmp_path / "trial").mkdir()
    (tmp_path / "trial/result.json").write_bytes(_trial("one", 1, exception="AgentTimeoutError"))
    ledger = _ledger(tmp_path, dataset=dataset)
    assert ledger["per_task_pass_rate"] == {"one": 0.5}
    assert "accuracy_pct" not in ledger and "score" not in ledger["trials"][0]
