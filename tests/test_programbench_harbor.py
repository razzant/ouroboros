"""ProgramBench on Harbor: whole launches against stand-ins for Harbor, Docker and the official checkout.

The stand-ins are small programs that write down how they were called. The archive a trial packs carries the score
the "official CLI" will read from it, so a number can only reach the report through the answer it belongs to.
"""
from __future__ import annotations

import importlib
import io
import json
import os
import pathlib
import random
import re
import runpy
import shutil
import signal
import stat
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common import launcher_audit
from devtools.benchmarks.programbench import official_env, results, run_programbench, tasks
from tests._workspace_git import git_repository, world_git
from tests._worlds import clone_repository, world

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-ins are POSIX scripts, the benchmark is Linux")

KEY = "sk-test-0123456789"
RATES = ["--model-price", "input=3,cache_read=1,cache_write=4,output=5"]
PROMPT = ("The executable is located at `./executable` in the workspace root.\n"
          "Do not decompile the provided `./executable`.\n"
          "Your script produces an executable `./executable`.")
ONE, TWO, THREE, FOUR = "facebook__zstd.1168da0", "jqlang__jq.b33a763", "junegunn__fzf.b56d614", "lua__lua.c6b4848"

PREAMBLE = """#!{python} -I
import io, json, os, pathlib, re, sys, tarfile
lab = pathlib.Path({lab!r})
with (lab / "calls.jsonl").open("a") as log:
    log.write(json.dumps({{"program": {name!r}, "argv": sys.argv[1:], "cwd": os.getcwd(), "environment": dict(os.environ)}}) + "\\n")
"""

OFFICIAL_PYTHON = """
command, request = sys.argv[3], json.load(sys.stdin)
if command == "generate":
    target, answer = pathlib.Path(sys.argv[sys.argv.index("--output") + 1]), {}
    for iid, image in request.pop("images").items():
        answer[iid] = iid.replace("__", "--")
        (target / answer[iid]).mkdir(parents=True)
        (target / answer[iid] / "task.toml").write_text(json.dumps({**request, "image": image}))
else:
    if (lab / "score-down").exists():
        sys.exit("no score available")
    tree, tasks, unreadable = pathlib.Path(sys.argv[sys.argv.index("--tree") + 1]), {}, []
    for iid in request["ids"]:
        if (verdict := tree / iid / f"{iid}.eval.json").is_file():
            try:
                tasks[iid] = {"score": json.loads(verdict.read_text())["score"], "passed": 1, "tests": 1,
                              "error_code": None, "branch_errors": []}
            except json.JSONDecodeError:
                unreadable.append(iid)
    scores, total = [task["score"] for task in tasks.values()], len(request["ids"])
    answer = {"programbench_version": "1.2.5", "benchmark_size": 200, "tasks": tasks, "unreadable": unreadable, "headline": {
        "mean_score": sum(scores) / total, "resolved_pct": 100 * sum(s >= 1 for s in scores) / total,
        "near_resolved_pct": 100 * sum(s >= 0.95 for s in scores) / total}}
json.dump(answer, sys.stdout)
"""

OFFICIAL_CLI = """
for home in sorted(pathlib.Path(sys.argv[2]).iterdir()):
    if re.match(sys.argv[sys.argv.index("--filter") + 1], home.name):
        with tarfile.open(home / "submission.tar.gz") as archive:
            verdict = {"score": float(archive.extractfile("score").read())}
        (home / f"{home.name}.eval.json").write_text(json.dumps(verdict))
"""

HARBOR = """
if sys.argv[1] == "--version":
    print("0.32.0"); sys.exit()
job = json.loads(pathlib.Path(sys.argv[sys.argv.index("-c") + 1]).read_text())
script = json.loads((lab / "trials.json").read_text())
for task in job["tasks"]:
    folder = pathlib.Path(task["path"]).name
    act = script[folder].pop(0)
    trial = pathlib.Path(job["jobs_dir"]) / job["job_name"] / f"{folder}__x"
    (trial / "artifacts/logs/artifacts").mkdir(parents=True)
    (trial / "config.json").write_text(json.dumps({"task": task}))
    if "traceback" in act:
        (trial / "exception.txt").write_text(act["traceback"])
    if "score" in act:
        body = str(act["score"]).encode()
        with tarfile.open(trial / "artifacts/logs/artifacts/submission.tar.gz", "w:gz") as archive:
            member = tarfile.TarInfo("score"); member.size = len(body); archive.addfile(member, io.BytesIO(body))
    if act.get("cut"):
        packed = trial / "artifacts/logs/artifacts/submission.tar.gz"
        packed.write_bytes(packed.read_bytes()[:-act["cut"]])
    for name, value in act.get("logs", {}).items():
        (trial / "agent").mkdir(exist_ok=True)
        (trial / "agent" / name).write_text(json.dumps(value))
    if act.get("killed"):
        continue
    (trial / "result.json").write_text(json.dumps({
        "task_name": "programbench/" + folder, "task_checksum": "sum-of-" + folder,
        "finished_at": "2026-12-29T09:00:00.000123Z",
        "agent_execution": None if act.get("setup_failed") else {"started_at": "2026-12-29T09:00:00Z"},
        "verifier": {"started_at": "2026-12-29T09:00:01Z"} if act.get("verifying") else None,
        "exception_info": {"exception_type": act["exception"]} if act.get("exception") else None,
        "agent_result": {"cost_usd": act.get("cost"), "n_input_tokens": act.get("tokens"),
                         "metadata": {"summary": act["summary"]} if "summary" in act else None},
        "verifier_result": {"rewards": {"reward": act["reward"]}} if "reward" in act else None}))
(lab / "trials.json").write_text(json.dumps(script))
"""

DOCKER = """
if sys.argv[1:3] == ["image", "inspect"] or (sys.argv[1] == "pull" and (lab / "registry-down").exists()):
    sys.exit(1)
"""


def _lay_seed(folder: pathlib.Path) -> None:
    repo = git_repository(folder / "repo", unborn=True, identity=True)
    (repo / "VERSION").write_text("7.0.0\n")
    world_git(repo, "add", "VERSION")
    world_git(repo, "commit", "-qm", "base")


class Lab:
    def __init__(self, root: pathlib.Path) -> None:
        self.root, self.runs = root, root / "runs"
        self.programbench, self.harbor, self.repo = root / "programbench", root / "harbor", root / "repo"
        for path, name, body in (
            (self.programbench / ".venv/bin/python", "official python", OFFICIAL_PYTHON),
            (self.programbench / ".venv/bin/programbench", "official cli", OFFICIAL_CLI),
            (root / "bin/harbor", "harbor", HARBOR), (root / "bin/docker", "docker", DOCKER),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(PREAMBLE.format(python=sys.executable, lab=str(root), name=name) + body)
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
        config = self.harbor / run_programbench.MINI_SWE_AGENT_CONFIG
        config.parent.mkdir(parents=True)
        config.write_text("agent:\n  cost_limit: 0\nmodel:\n  cost_tracking: ignore_errors\n" + PROMPT)
        clone_repository(world("programbench-seed", _lay_seed) / "repo", self.repo)

    def trials(self, **script: list[dict]) -> None:
        names = {"one": ONE, "two": TWO, "three": THREE, "four": FOUR}
        (self.root / "trials.json").write_text(json.dumps(
            {names[key].replace("__", "--"): acts for key, acts in script.items()}))

    def launch(self, *arguments: str, run_id: str = "r", harness: str = "mini-swe-agent",
               model: str = "openai::gpt-6-luna", limit: str = "1") -> int:
        return run_programbench.main([
            "--run-id", run_id, "--harness", harness, "--model", model, "--effort", "medium", "--task-budget-usd", limit,
            "--programbench-root", str(self.programbench), "--harbor-root", str(self.harbor),
            "--harbor-bin", str(self.root / "bin/harbor"), "--repo-dir", str(self.repo), *arguments])

    def report(self, run_id: str = "r") -> dict:
        return json.loads((self.runs / "programbench" / run_id / "report.json").read_text())

    def manifest(self, run_id: str = "r") -> dict:
        launches = sorted((self.runs / "programbench" / run_id / "launches").iterdir())
        return json.loads((launches[-1] / "run_manifest.json").read_text())

    def job(self) -> dict:
        """The newest Harbor job."""
        return json.loads(pathlib.Path(self.calls("harbor")[-1]["argv"][2]).read_text())

    def calls(self, program: str) -> list[dict]:
        rows = [json.loads(line) for line in (self.root / "calls.jsonl").read_text().splitlines()]
        return [row for row in rows if row["program"] == program and row["argv"][:1] != ["--version"]]

    def jobs(self) -> list[list[str]]:
        """The tasks of every Harbor job, in the order the jobs were started."""
        started = [json.loads(pathlib.Path(call["argv"][2]).read_text()) for call in self.calls("harbor")]
        return [[pathlib.Path(task["path"]).name.replace("--", "__") for task in job["tasks"]] for job in started]


@pytest.fixture
def lab(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BENCH_RUNS_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    for key in run_programbench.API_KEYS.values():
        monkeypatch.setenv(key, KEY)
    monkeypatch.setattr(run_programbench, "checkout_problem", lambda root, commit: "")
    clock = iter(range(10_000))  # launches of one second would otherwise be told apart by chance
    monkeypatch.setattr(run_programbench, "timestamp_run_id", lambda prefix: f"{prefix}_{next(clock):04d}")
    return Lab(tmp_path)


def pick(*instance_ids: str) -> list[str]:
    return [part for instance_id in instance_ids for part in ("--task", instance_id)]


def test_the_report_holds_the_leaderboards_three_numbers_over_every_assigned_task(lab, capsys):
    lab.trials(one=[{"score": 1.0, "reward": 1.0, "cost": 0.5}], two=[{"score": 0.96, "reward": 0.5}],
               three=[{"score": 0.2, "reward": 0.2, "exception": "AgentTimeoutError"}], four=[{}])
    assert lab.launch(*pick(ONE, TWO, THREE, FOUR)) == 1
    report = lab.report()
    assert (report["assigned"], report["evaluated"], report["unscored"]) == (4, 3, [FOUR])
    assert (report["resolved_pct"], report["near_resolved_pct"]) == (25.0, 50.0)
    assert report["mean_score"] == pytest.approx(0.54)
    assert not report["complete"] and not report["leaderboard_scale"]
    assert report["tasks"][FOUR]["problem"] == "no_archive"
    assert report["tasks"][THREE]["score"] == 0.2, "an answer cut off by the time limit is still judged"
    # Harbor's own number is shown beside the official one and never enters it.
    assert report["harbor_diagnostic"]["differs"] == {TWO: -0.46}
    assert (report["cost_usd"], report["trials_without_known_cost"]) == (0.5, 3)
    assert "INCOMPLETE" in capsys.readouterr().out
    manifest = lab.manifest()
    assert manifest["requested_task_ids"] == [ONE, TWO, THREE, FOUR]
    assert (manifest["extra"]["outcome"], manifest["extra"]["exit_code"]) == ("incomplete", 1)
    ledger = [json.loads(line) for line in (lab.runs / "programbench/r/result_index.jsonl").read_text().splitlines()]
    assert [row["instance_id"] for row in ledger] == [ONE, TWO, THREE, FOUR]


def test_every_image_is_the_official_one_by_digest_when_solving_and_when_judging(lab):
    lab.trials(one=[{"score": 1.0}])
    assert lab.launch(*pick(ONE)) == 0
    digest = tasks.image_digests()[ONE]
    [task] = lab.runs.glob("programbench/r/launches/*/tasks/*/task.toml")
    name = "programbench/facebook_1776_zstd.1168da0"
    assert json.loads(task.read_text())["image"] == f"{name}:task_cleanroom_v6@{digest}"
    assert [call["argv"] for call in lab.calls("docker")] == [
        ["image", "inspect", f"{name}@{digest}"], ["pull", f"{name}@{digest}"],
        ["tag", f"{name}@{digest}", f"{name}:task_cleanroom_v6"]]
    job = lab.job()
    assert (job["n_samples"], job["retry"]) == (1, {"max_retries": 0})
    [overlay] = job["environment"]["extra_docker_compose"]
    assert "no-new-privileges:true" in pathlib.Path(overlay).read_text()


@pytest.mark.parametrize("failure", [{"setup_failed": True}, {"exception": "HealthcheckError"}, {"exception": "OSError"}],
                         ids=["before-the-agent-phase", "inside-it", "network-before-agent-run"])
def test_the_next_launch_starts_only_what_has_no_answer(lab, failure):
    lab.trials(one=[{"score": 0.5}], two=[{"score": 0.9, "exception": "CancelledError"}, {"score": 0.3}],
               three=[{"score": 0.9, "killed": True}, {"score": 0.4}],
               four=[{"score": 0.9, **failure}, {"score": 0.6}])
    assert lab.launch(*pick(ONE, TWO, THREE, FOUR)) == 1
    first = lab.report()
    assert first["mean_score"] == pytest.approx(0.5 / 4)
    assert {iid: row["problem"] for iid, row in first["tasks"].items()} == {
        ONE: "", TWO: "interrupted", THREE: "interrupted", FOUR: "agent_not_started"}
    before = sorted(lab.runs.glob("programbench/r/launches/*/harbor/*"))
    assert lab.launch("--n-concurrent", "2", *pick(ONE, TWO, THREE, FOUR)) == 0
    assert lab.jobs() == [[ONE, TWO, THREE, FOUR], [TWO, THREE, FOUR]]
    assert [row["score"] for row in lab.report()["tasks"].values()] == [0.5, 0.3, 0.4, 0.6]
    assert [row["interrupted"] for row in lab.report()["tasks"].values()] == [0, 1, 1, 0]
    assert all(folder.is_dir() for folder in before), "an earlier trial is never removed"
    assert not lab.report()["repeated"]


def test_an_answer_whose_diagnostic_was_interrupted_is_not_paid_for_twice(lab):
    lab.trials(one=[{"score": 0.5, "exception": "CancelledError", "verifying": True}])
    assert lab.launch(*pick(ONE)) == 0
    assert (lab.report()["mean_score"], lab.report()["tasks"][ONE]["harbor_reward"]) == (0.5, None)


def test_cancellation_between_agent_completion_and_verification_keeps_either_answer(tmp_path):
    cancelled = {"agent_execution": {"started_at": "t"}, "exception_info": {"exception_type": "CancelledError"}}
    summary = {"status": "completed", "task_id": "task"}
    ouro = {**cancelled, "agent_result": {"metadata": {"summary": summary}}}
    assert results._state(ouro, tmp_path) == results.FINISHED
    trajectory = tmp_path / "mini-swe-agent.trajectory.json"
    trajectory.write_text(json.dumps({"info": {"exit_status": ""}}))
    assert results._state(cancelled, tmp_path) == results.INTERRUPTED
    trajectory.write_text(json.dumps({"info": {"exit_status": "Submitted"}}))
    assert results._state(cancelled, tmp_path) == results.FINISHED
    assert results._state({**cancelled, "exception_info": {"exception_type": "NonZeroAgentExitCodeError"}},
                          tmp_path) == results.FINISHED


def test_a_cut_archive_is_not_graded_as_an_answer(lab):
    lab.trials(one=[{"score": 1.0, "cut": 1}])  # intact tar, last byte of the gzip trailer missing
    assert lab.launch(*pick(ONE)) == 1
    assert lab.report()["tasks"][ONE]["problem"] == "unreadable_archive"
    assert not lab.calls("official cli")


def test_a_repeated_task_keeps_both_answers_and_the_last_one_counts(lab, monkeypatch):
    clock = iter(range(9, 0, -1))  # the host's clock was set back between the launches: names run backwards
    monkeypatch.setattr(run_programbench, "timestamp_run_id", lambda prefix: f"{prefix}_{next(clock)}")
    lab.trials(one=[{"score": 1.0, "cost": 1}, {"score": 0.25, "cost": 2}], two=[{"score": 1.0, "cost": 4}])
    assert lab.launch(*pick(ONE, TWO)) == 0
    assert lab.launch(*pick(ONE, TWO), "--retry-task", ONE) == 0
    report = lab.report()
    assert lab.jobs() == [[ONE, TWO], [ONE]]
    assert (report["mean_score"], report["repeated"], report["cost_usd"]) == (0.625, [ONE], 7)
    [old] = (lab.runs / "programbench/r/superseded" / ONE).iterdir()
    assert json.loads((old / f"{ONE}.eval.json").read_text()) == {"score": 1.0}


def test_job_order_survives_a_missing_result_and_arbitrary_timestamp_precision(tmp_path):
    first = results.Trial("a", tmp_path, results.FINISHED, {"finished_at": "2026-12-29T11:50:00.000000412Z"}, 1)
    latest = results.Trial("b", tmp_path, results.FINISHED, {}, 2)
    assert results.answering([latest, first]) is latest
    with pytest.raises(results.ResultsError, match="cannot order"):
        results.answering([first, results.Trial("c", tmp_path, results.FINISHED, {}, 1)])


@pytest.mark.parametrize("harness, evidence", [
    ("ouroboros", {"ouroboros-run-summary.json": {"status": "completed", "reason_code": "final_message"}}),
    ("mini-swe-agent", {"mini-swe-agent.trajectory.json": {"info": {"exit_status": "Submitted"}}}),
], ids=["task-summary", "mini-trajectory"])
def test_a_crash_before_harbor_finalizes_does_not_repeat_a_finished_solve(lab, monkeypatch, harness, evidence):
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    lab.trials(one=[{"score": 1.0}, {"score": 0.4, "killed": True, "logs": evidence}])
    args = [*pick(ONE), *(RATES if harness == "ouroboros" else [])]
    assert lab.launch(*args, harness=harness) == 0
    assert lab.launch(*args, "--retry-task", ONE, harness=harness) == 0
    assert lab.manifest()["extra"]["job_number"] == 2
    assert lab.launch(*args, harness=harness) == 0
    answer = lab.report()["tasks"][ONE]
    assert answer["recovered_without_harbor_result"] and answer["score"] == 0.4
    assert len(lab.jobs()) == 2 and len(answer["earlier_answers"]) == 1


def test_harbor_deadline_before_a_crash_counts_but_a_cancelled_solve_can_resume(lab):
    timeout = "harbor.trial.errors.AgentTimeoutError: Agent execution timed out after 21600.0 seconds\n"
    cancelled = timeout + "\nDuring handling of the above exception, another exception occurred:\n\nasyncio.exceptions.CancelledError\n"
    lab.trials(one=[{"score": 0.9, "killed": True, "traceback": timeout}],
               two=[{"score": 0.2, "killed": True, "traceback": cancelled}, {"score": 0.4}])
    assert lab.launch(*pick(ONE, TWO)) == 1
    assert lab.launch(*pick(ONE, TWO)) == 0
    assert lab.jobs() == [[ONE, TWO], [TWO]]
    row = lab.report()["tasks"][ONE]
    assert row["exception"] == "AgentTimeoutError" and row["recovered_without_harbor_result"]
    assert row["score"] == 0.9 and not row["earlier_answers"]


def test_an_interrupted_oracle_still_costs_nothing(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"agent": {"name": "oracle"}}))
    trial = results.Trial("launch", tmp_path, results.INTERRUPTED, {})
    assert trial.cost == {"cost_usd": 0.0, "has_unpriced": False, "cost_final": True}


def test_an_answer_is_judged_once(lab):
    """The official CLI would try again whatever failed, and every launch would be another chance for it to pass."""
    lab.trials(one=[{"score": 0.5}], two=[{"killed": True}, {"score": 1.0}])
    assert lab.launch(*pick(ONE, TWO)) == 1
    assert lab.launch(*pick(ONE, TWO)) == 0
    assert lab.launch(*pick(ONE, TWO)) == 0
    asked = [call["argv"][call["argv"].index("--filter") + 1] for call in lab.calls("official cli")]
    assert [bool(re.match(asked[0], iid)) for iid in (ONE, TWO)] == [True, False]
    assert [bool(re.match(asked[1], iid)) for iid in (ONE, TWO)] == [False, True]
    assert len(asked) == 2


def test_unreadable_verdict_on_resume_is_not_evidence_the_judge_never_ran(lab):
    lab.trials(one=[{"score": 0.9}])
    assert lab.launch(*pick(ONE)) == 0
    run = lab.runs / "programbench/r"
    (run / "official" / ONE / f"{ONE}.eval.json").write_text("{")
    assert lab.launch(*pick(ONE)) == 1
    assert len(lab.jobs()) == len(lab.calls("official cli")) == 1
    row = json.loads((run / "result_index.jsonl").read_text().splitlines()[-1])
    assert "unreadable" in row["reason_code"] and row["official_eval_status"] == "unreported"


def test_a_missing_image_leaves_the_paid_answers_for_a_later_launch(lab, capsys):
    lab.trials(one=[{"score": 0.5}])
    (lab.root / "registry-down").touch()
    assert lab.launch(*pick(ONE)) == 1
    assert "docker pull" in capsys.readouterr().err and lab.report()["tasks"][ONE]["state"] == "not_evaluated"
    assert lab.manifest()["extra"]["outcome"] == "incomplete" and not lab.calls("official cli")
    (lab.root / "registry-down").unlink()
    assert lab.launch(*pick(ONE)) == 0
    assert (lab.report()["mean_score"], len(lab.jobs())) == (0.5, 1)


def test_a_failed_score_read_after_spending_is_recoverable(lab, capsys):
    lab.trials(one=[{"score": 0.5, "cost": 0.00152534}])
    (lab.root / "score-down").touch()
    assert lab.launch(*pick(ONE)) == 1
    assert lab.manifest()["extra"]["outcome"] == "incomplete"
    (lab.root / "score-down").unlink()
    assert lab.launch(*pick(ONE)) == 0
    assert len(lab.jobs()) == len(lab.calls("official cli")) == 1
    assert lab.report()["cost_usd"] == 0.00152534
    assert "$0.00152534" in capsys.readouterr().out


def test_a_partial_task_subtotal_survives_without_becoming_a_final_bill(tmp_path):
    task = tmp_path / "agent/ouroboros-task-result.json"
    task.parent.mkdir()
    money = {"scope": "root_tree", "tracked_amount": 0.1, "has_unpriced": True,
             "tracked_final": False, "accounting_open": True}
    task.write_text(json.dumps({"cost_presentation": money}))
    attempt = results.Trial("launch", tmp_path, results.FINISHED, {"agent_result": {"cost_usd": None}})
    assert attempt.cost == {"cost_usd": 0.1, "has_unpriced": True, "cost_final": False}
    report = results.build_report({}, {"mean_score": 0, "resolved_pct": 0, "near_resolved_pct": 0},
                                  about={"harness": "ouroboros", "model": "m"}, benchmark_size=200,
                                  costs=[attempt.cost])
    assert (report["cost_usd"], report["cost_final"], report["trials_without_known_cost"]) == (0.1, False, 1)
    assert "$0.1 (not final)" in results.summary(report)


def test_mini_counts_unpriced_calls_even_without_usage_and_keeps_positive_subtotals(tmp_path):
    logs = tmp_path / "agent"
    logs.mkdir()

    def cost(*prices):
        messages = [{"extra": {"cost": p}} for p in prices]
        stats = {"api_calls": len(messages), "instance_cost": sum(prices)}
        (logs / "mini-swe-agent.trajectory.json").write_text(json.dumps({
            "info": {"model_stats": stats}, "messages": messages}))
        trial = results.Trial("a", tmp_path, results.FINISHED, {"agent_result": {"cost_usd": sum(prices)}})
        return trial.cost

    assert cost(0) == {"cost_usd": None, "has_unpriced": True, "cost_final": False}
    assert cost(0.03, 0) == {"cost_usd": 0.03, "has_unpriced": True, "cost_final": False}
    assert cost(0.03, 0.01) == {"cost_usd": 0.04, "has_unpriced": False, "cost_final": False}


def test_a_stopped_launch_says_so_and_the_next_one_continues(lab, monkeypatch):
    lab.trials(one=[{"score": 0.5}])
    with monkeypatch.context() as stopped:
        stopped.setattr(run_programbench, "call", lambda *_a: (_ for _ in ()).throw(KeyboardInterrupt))
        assert lab.launch(*pick(ONE)) == 130
    assert (lab.manifest()["extra"]["outcome"], lab.manifest()["extra"]["exit_code"]) == ("interrupted", 130)
    assert lab.launch(*pick(ONE)) == 0


@pytest.mark.parametrize("available", [False, True], ids=["no-sighup", "nohup"])
def test_cli_help_respects_unavailable_and_ignored_signals(available, monkeypatch, capsys):
    launcher = run_programbench.__file__
    monkeypatch.setattr(sys, "argv", [launcher, "--help"])
    monkeypatch.setattr(sys, "path", list(sys.path))
    if not available:
        monkeypatch.delattr(signal, "SIGHUP")
    monkeypatch.setattr(signal, "getsignal", lambda sig: signal.SIG_IGN)
    monkeypatch.setattr(signal, "signal", lambda sig, handler: pytest.fail(f"overrode ignored signal {sig}"))
    with pytest.raises(SystemExit) as stopped:
        runpy.run_path(launcher, run_name="__main__")
    assert stopped.value.code == 0 and "usage:" in capsys.readouterr().out


def test_an_interrupted_repeat_leaves_the_earlier_answer_in_place(lab):
    lab.trials(one=[{"score": 0.5}, {"score": 0.9, "exception": "CancelledError"}])
    assert lab.launch(*pick(ONE)) == 0
    assert lab.launch(*pick(ONE), "--retry-task", ONE) == 0
    assert (lab.report()["mean_score"], lab.report()["tasks"][ONE]["interrupted"]) == (0.5, 1)


@pytest.mark.parametrize("change", [
    {"model": "openai::gpt-6-terra"}, {"arguments": ["--effort", "low"]}, {"arguments": ["--cpus", "2"]},
    {"arguments": ["--task", TWO]}, {"limit": "9"}, {"arguments": ["--eval-cpus", "1"]},
], ids=["model", "effort", "limits", "tasks", "budget", "judge"])
def test_one_folder_holds_answers_made_one_way(lab, change, capsys):
    lab.trials(one=[{"score": 0.5}], two=[])
    assert lab.launch(*pick(ONE), "--eval-cpus", "2") == 0
    before = lab.report()
    assert lab.launch(*pick(ONE), "--eval-cpus", "2", *change.get("arguments", []),
                      **{key: value for key, value in change.items() if key != "arguments"}) == 2
    assert "started another way" in capsys.readouterr().err
    assert lab.manifest()["extra"]["refusal"]["stage"] == "configuration"
    assert lab.report() == before and len(lab.jobs()) == 1


def test_a_dry_run_starts_nothing_and_leaves_the_folder_free(lab, capsys):
    lab.trials(one=[{"score": 0.5}])
    assert lab.launch(*pick(ONE), "--dry-run", model="openai::gpt-6-terra") == 0
    assert "budget $1.00" in capsys.readouterr().out
    assert lab.manifest()["extra"]["outcome"] == "dry_run"
    assert not lab.calls("harbor") and not (lab.runs / "programbench/r/run_configuration.json").exists()
    assert lab.launch(*pick(ONE)) == 0


def test_answers_can_be_judged_by_a_later_launch(lab, monkeypatch):
    lab.runs = lab.root / 'Проекты "тест"'
    monkeypatch.setenv("OUROBOROS_BENCH_RUNS_ROOT", str(lab.runs))
    lab.trials(one=[{"score": 0.5}])
    assert lab.launch(*pick(ONE), "--no-eval") == 0
    assert lab.manifest()["extra"]["outcome"] == "answered" and not lab.calls("official cli")
    assert lab.launch(*pick(ONE)) == 0
    assert lab.report()["mean_score"] == 0.5 and len(lab.jobs()) == 1


def test_scoring_an_unfinished_run_starts_no_agent(lab):
    assert lab.launch(*pick(ONE), "--score-only", harness="ouroboros") == 2
    assert not (lab.runs / "programbench/r/run_configuration.json").exists()
    lab.trials(one=[{"score": 0.5}], two=[{"killed": True}])
    lab.launch(*pick(ONE, TWO), "--no-eval")
    assert lab.launch(*pick(ONE, TWO), "--score-only") == 1
    assert (lab.report()["mean_score"], len(lab.jobs())) == (0.25, 1)


def test_two_launches_never_work_in_one_folder(lab, capsys):
    lab.trials(one=[{"score": 0.5}])
    (lab.runs / "programbench/r").mkdir(parents=True)
    with run_programbench.only_launch(lab.runs / "programbench/r"):
        assert lab.launch(*pick(ONE)) == 2
    assert "another launch" in capsys.readouterr().err and lab.launch(*pick(ONE)) == 0


def test_the_children_get_one_key_and_nothing_that_changes_the_run_and_no_record_gets_the_key(lab, monkeypatch):
    for name, value in {"PROGRAMBENCH_HF_REVISION": "main", "PROGRAMBENCH_DOCKER_ORG": "somebody-else",
                        "USE_LOCAL_MAIN": "1", "TOTAL_BUDGET": "1000",
                        "ANTHROPIC_BASE_URL": "https://gateway.example", "OUROBOROS_EFFORT_TASK": "max",
                        "OUROBOROS_MODEL": "unrelated/host"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(lab.root)
    (lab.root / ".env.local").write_text("OPENAI_BASE_URL=https://gateway.example\n")
    lab.trials(one=[{"score": 0.5}])
    assert lab.launch(*pick(ONE)) == 0
    assert lab.manifest()["model_slots"] == {}
    [child] = lab.calls("harbor")
    assert child["environment"]["PYTHON_DOTENV_DISABLED"] == "1"
    assert pathlib.Path(child["cwd"]) == pathlib.Path(lab.job()["jobs_dir"])
    for program in ("harbor", "official cli", "official python"):
        for call in lab.calls(program):
            seen = call["environment"]
            assert (seen["PROGRAMBENCH_HF_REVISION"], seen["HARBOR_TELEMETRY"]) == (tasks.TESTS_REVISION, "0")
            assert not {"PROGRAMBENCH_DOCKER_ORG", "ANTHROPIC_BASE_URL", "OUROBOROS_EFFORT_TASK",
                        "USE_LOCAL_MAIN", "TOTAL_BUDGET"} & seen.keys()
            assert [name for name, value in seen.items() if value == KEY] == (
                ["OPENAI_API_KEY"] if program == "harbor" else [])
    records = [path for path in lab.runs.rglob("*") if path.is_file()]
    assert records and not [path for path in records if KEY.encode() in path.read_bytes()]


def test_ouroboros_is_configured_by_the_launch_alone_and_from_the_attested_checkout(lab, monkeypatch, tmp_path):
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    monkeypatch.setenv("OUROBOROS_MODEL", "unrelated/host")
    monkeypatch.setenv("OUROBOROS_EFFORT_TASK", "high")
    ended = {"status": "failed", "reason_code": "budget_exhausted", "truncated": True, "cost_usd": 0.4}
    lab.trials(one=[{"score": 0.5, "cost": 0.4, "summary": ended}])
    assert lab.launch(*pick(ONE), "--effort", "low", *RATES, harness="ouroboros") == 0
    [entry] = lab.job()["agents"]
    assert lab.calls("harbor")[0]["environment"]["PYTHONPATH"] == str(lab.repo)
    module, name = entry["import_path"].split(":")
    agent = getattr(importlib.import_module(module), name)(logs_dir=tmp_path, **entry["kwargs"])
    # An installation on this host lends the container nothing: its settings would be nobody's choice for this run.
    installation = tmp_path / "installation" / "settings.json"
    installation.parent.mkdir()
    installation.write_text(json.dumps({"OUROBOROS_MAX_ROUNDS": 7, "TOTAL_BUDGET": 500}))
    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(installation))
    settings = agent._container_env()
    from ouroboros.manual_pricing import manual_pricing

    assert manual_pricing("openai::gpt-6-luna", settings) == (3, 1, 4, 5)
    manifest = lab.manifest()
    assert manifest["model_slots"]["OUROBOROS_EFFORT_TASK"] == "low"
    assert all(value == settings[key] for key, value in manifest["model_slots"].items())
    assert manifest["available_subagents"] == json.loads(settings["OUROBOROS_SUBAGENTS"])
    assert {settings[role] for role in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")} == {
        "openai::gpt-6-luna"}
    assert (settings["OUROBOROS_PER_TASK_COST_USD"], settings["TOTAL_BUDGET"], settings["OUROBOROS_MAX_ROUNDS"],
            settings["OUROBOROS_EFFORT_TASK"]) == ("1.0", "1.0", "1000", "low")
    [task] = lab.runs.glob("programbench/r/launches/*/tasks/*/task.toml")
    assert [end.host for end in agent.model_endpoints()] == json.loads(task.read_text())["api_hosts"]
    assert agent.instruction_suffix == "", "both harnesses read the same text"
    assert (agent.workspace_dir, agent.workspace_git) == ("/workspace", "require")
    from devtools.benchmarks.harbor_agent.container_task_runner import build_task_body
    from ouroboros.contracts.task_contract import normalize_resource_policy

    body = build_task_body("Do it", entry["kwargs"])
    [reference] = normalize_resource_policy(body["resource_policy"])["protected_artifacts"]
    assert (reference["paths"], reference["allow"]) == ([official_env.REFERENCE], ["execute"])
    from ouroboros.protected_artifacts import shell_block_reason

    ctx = SimpleNamespace(task_contract={"resource_policy": body["resource_policy"]}, workspace_root="/workspace")
    def blocked(command):
        return shell_block_reason(ctx, command, cwd="", default_cwd=pathlib.Path("/workspace"))

    assert not blocked(f"{official_env.REFERENCE} --help")
    assert "RESOURCE_POLICY_BLOCKED" in blocked(f"sha256sum {official_env.REFERENCE}")
    assert not blocked("rm -f ./executable && ./compile.sh && file ./executable")
    assert not blocked("git diff")
    assert body["allowed_resources"] == {"web": False, "internet": False, "network": False}
    reviewers = [seat for seat in json.loads(settings["OUROBOROS_SUBAGENTS"])["items"] if seat.get("review_eligible")]
    assert [(seat["delivery"], seat["effort"], seat["route"]["target_id"]) for seat in reviewers] == [
        ("packet", "low", "openai::gpt-6-luna")] * 3
    assert lab.report()["tasks"][ONE]["runtime"] == {
        "status": "failed", "reason_code": "budget_exhausted", "truncated": True}
    ledger = json.loads((lab.runs / "programbench/r/result_index.jsonl").read_text().splitlines()[-1])
    assert ledger["runtime_outcome"]["truncated"] is True
    subprocess.run(["git", "-C", str(lab.repo), "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q",
                    "--allow-empty", "-m", "newer"], check=True)
    assert lab.launch(*pick(ONE), "--effort", "low", *RATES, harness="ouroboros") == 2, "another Ouroboros, another run"


def test_a_launch_that_could_not_call_its_model_is_refused_and_leaves_the_folder_free(lab, monkeypatch, capsys):
    lab.trials(one=[{"score": 0.5}])
    assert lab.launch(*pick(ONE), harness="ouroboros") == 2
    assert "OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS=1" in capsys.readouterr().err
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    assert lab.launch(*pick(ONE), harness="ouroboros") == 2
    assert lab.manifest()["extra"]["refusal"]["stage"] == "pricing"
    monkeypatch.delenv("OPENAI_API_KEY")
    assert lab.launch(*pick(ONE)) == 2
    assert "OPENAI_API_KEY is not set" in capsys.readouterr().err
    assert not lab.calls("harbor") and lab.launch(*pick(ONE), model="openai/gpt-6-luna") == 0


def test_a_gateway_key_never_changes_hands_and_a_small_direct_budget_is_enough(lab, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    for model, binding in (("openai::m", "OPENAI_BASE_URL"), ("anthropic::m", "ANTHROPIC_API_BASE"),
                           ("openai/m", "OPENROUTER_BASE_URL")):
        with monkeypatch.context() as gateway:
            gateway.setenv(binding, "https://gateway.invalid/v1")
            for harness in ("mini-swe-agent", "ouroboros"):
                assert lab.launch(*pick(ONE), harness=harness, model=model) == 2
                assert binding in lab.manifest()["extra"]["refusal"]["reason"]
    assert not lab.calls("harbor")
    lab.trials(one=[{"score": 0.5}])
    assert lab.launch(*pick(ONE), harness="ouroboros", model="openai/m") == 0
    assert lab.job()["agents"][0]["kwargs"]["openrouter_min_credit_usd"] == 1


def test_a_model_requires_an_effort_and_a_route_without_web_search():
    command = ["--run-id", "probe", "--harness", "mini-swe-agent", "--model", "openai::m",
               "--task-budget-usd", "1", "--programbench-root", ".", "--harbor-root", "."]
    for missing_or_invalid in ([], ["--effort", "hihg"]):
        with pytest.raises(SystemExit) as refused:
            run_programbench.parse_arguments(command + missing_or_invalid)
        assert refused.value.code == 2
    for model in ("openai::", "anthropic::", "openai/m:online", "   ", "openai::a,openai::b"):
        with pytest.raises(run_programbench.Refused):
            run_programbench.api_host(model)


@pytest.mark.parametrize("model, spelled, host", [
    ("openai::gpt-6-luna", "openai/gpt-6-luna", "api.openai.com"),
    ("openai/gpt-6-luna", "openrouter/openai/gpt-6-luna", "openrouter.ai"),
], ids=["direct", "openrouter"])
def test_the_paired_harness_gets_the_same_model_one_host_and_a_limit_that_holds(lab, model, spelled, host):
    lab.trials(one=[{"score": 0.5, "cost": 0, "tokens": 10}])
    assert lab.launch(*pick(ONE), "--effort", "low", model=model) == 0
    [agent] = lab.job()["agents"]
    assert agent["extra_allowed_hosts"] == [host]
    assert (agent["model_name"], agent["kwargs"]["reasoning_effort"]) == (spelled, "low")
    [task] = lab.runs.glob("programbench/r/launches/*/tasks/*/task.toml")
    assert json.loads(task.read_text())["api_hosts"] == [host]
    assert agent["env"].keys() == {"UV_EXCLUDE_NEWER"}, "the harness's own packages are those of one day"
    # LiteLLM prices an unknown model at zero, and a limit on zeros never stops anything.
    assert float(agent["kwargs"]["cost_limit"]) == 1.0
    config = pathlib.Path(agent["kwargs"]["config_file"]).read_text()
    assert "cost_tracking: default" in config and official_env.reference_prompt(PROMPT) in config
    assert (lab.report()["cost_usd"], lab.report()["trials_without_known_cost"]) == (None, 1)
    lab.trials(one=[{"score": 0.5}])
    assert lab.launch(*pick(ONE), run_id="unlimited", model=model, limit="0") == 0
    assert "cost_tracking: ignore_errors" in pathlib.Path(lab.job()["agents"][0]["kwargs"]["config_file"]).read_text()


def test_a_wrong_checkout_or_task_is_refused_with_a_record(lab, monkeypatch, capsys):
    monkeypatch.setattr(run_programbench, "checkout_problem", tasks.checkout_problem)
    assert lab.launch(*pick(ONE)) == 2
    assert "is not a Git checkout" in capsys.readouterr().err
    monkeypatch.setattr(run_programbench, "checkout_problem", lambda root, commit: "")
    assert lab.launch("--task", "no__such.task") == 2
    assert lab.manifest()["extra"]["refusal"] == {
        "stage": "selection", "reason": "not ProgramBench tasks: no__such.task", "exit_code": 2}
    assert lab.launch("--task-file", str(lab.root / "absent")) == 2
    # A typing mistake in what is only read after the last task must not wait for it.
    assert lab.launch(*pick(ONE), "--compare", str(lab.root / "absent.json")) == 2
    for value in ({TWO: 0.4}, {ONE: 2}, {ONE: {"score": 0.5}}):
        reference = lab.root / "wrong.json"
        reference.write_text(json.dumps(value))
        assert lab.launch(*pick(ONE), "--compare", str(reference)) == 2
    assert not lab.calls("harbor")


def test_a_checkout_must_be_clean_and_at_the_pin(tmp_path):
    lab = Lab(tmp_path)
    head = subprocess.check_output(["git", "-C", str(lab.repo), "rev-parse", "HEAD"], text=True).strip()
    assert tasks.checkout_problem(lab.repo, head) == ""
    assert "the pin is" in tasks.checkout_problem(lab.repo, "0" * 40)
    (lab.repo / "VERSION").write_text("edited\n")
    assert tasks.checkout_problem(lab.repo, head) == "has local edits"


def test_the_installed_evaluator_must_come_from_the_checkout_even_at_the_same_version(tmp_path, monkeypatch, capsys):
    package = SimpleNamespace(__file__=str(tmp_path / "site-packages/programbench/__init__.py"), __version__="1.2.5")
    monkeypatch.setitem(sys.modules, "programbench", package)
    monkeypatch.setattr(official_env, "score", lambda tree, ids: {"evaluated": ids})
    command = ["score", "--programbench-root", str(tmp_path), "--tree", str(tmp_path)]
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"ids": []}'))
    assert official_env.main(command) == 2
    assert "another ProgramBench" in capsys.readouterr().err
    package.__file__ = str(tmp_path / "src/programbench/__init__.py")
    monkeypatch.setattr(sys, "stdin", io.StringIO('{"ids": []}'))
    assert official_env.main(command) == 0
    assert json.loads(capsys.readouterr().out) == {"evaluated": []}


def test_the_gate_set_follows_its_rule_and_the_full_set_is_the_benchmark():
    known = tasks.image_digests()
    shuffled = sorted(known)
    random.Random(42).shuffle(shuffled)
    assert tasks.select("gate-20", known=known) == shuffled[:20] == list(tasks.GATE_20)
    assert len(tasks.select("full", known=known)) == 200 == len(set(known.values()))
    for task_set, named in (("", []), ("full", [ONE]), ("", [ONE, ONE])):
        with pytest.raises(tasks.SelectionError):
            tasks.select(task_set, named, known=known)


def test_the_paired_gate_compares_task_by_task_and_names_unequal_conditions(lab, tmp_path):
    lab.trials(one=[{"score": 0.5}, {"score": 0.4}], two=[{"score": 0.5}, {"score": 0.8}])
    assert lab.launch(*pick(ONE, TWO), run_id="reference") == 0
    reference = lab.runs / "programbench/reference/report.json"
    baseline = tmp_path / "codex.json"
    baseline.write_text(json.dumps({ONE: 0.5, THREE: 0.1}))
    assert lab.launch(*pick(ONE, TWO), "--compare", str(reference), "--effort", "low", "--cpus", "2",
                      "--codex-baseline", str(baseline), limit="3") == 0
    paired = lab.report()["paired"]
    assert (paired["mean"], paired["reference_mean"], paired["passed"]) == (0.6, 0.5, True)
    assert (paired["better"], paired["worse"]) == (1, 1)
    assert paired["unequal_conditions"] == ["effort", "task_budget_usd", "cpus"]
    codex = lab.report()["codex"]
    assert (codex["tasks"], codex["mean"], codex["reference_mean"]) == (1, 0.4, 0.5)
    assert not codex["passed"] and codex["reference_missing"] == [TWO]
    assert "gate_passed" not in lab.report()
    entry = tmp_path / "score.json"
    entry.write_text(json.dumps({ONE: {"a": True, "b": False, "c": False, "d": False}}))
    scores, made_with = results.read_reference(entry, [ONE, TWO])
    against_entry = results.paired_gate(lab.report(), scores, made_with)
    assert (against_entry["reference_mean"], against_entry["reference_missing"]) == (0.125, [TWO])
    assert "unknown" in against_entry["unequal_conditions"]


def test_only_the_twenty_against_the_reference_can_decide_the_gate():
    rows = {iid: {"score": 0.6, "task_checksum": iid} for iid in tasks.GATE_20}
    run = {"complete": True, "harness": "ouroboros", "tasks": rows, "task_budget_usd": 1, "effort": "low"}
    control = {**run, "harness": "mini-swe-agent"}
    scores = dict.fromkeys(rows, 0.5)

    def eligible(reference, *, measured=run, values=scores):
        pair = results.paired_gate(measured, values, reference)
        assert pair["passed"], "the numerical comparison alone would pass"
        return results.is_gate_pair({**measured, "paired": pair})

    assert eligible(control) and eligible({}), "the paired run and the original leaderboard reference"
    assert not eligible(run)
    assert not eligible({**control, "effort": ""}, measured={**run, "effort": ""})
    assert not eligible({**control, "task_budget_usd": 2})
    assert not eligible(control, values={tasks.GATE_20[0]: 0.5})
    assert not eligible(control, measured={**run, "tasks": {tasks.GATE_20[0]: rows[tasks.GATE_20[0]]}})


def test_a_published_decimal_ties_the_identical_test_fraction():
    measured = {"complete": True, "tasks": {ONE: {"score": 471 / 575}}}
    pair = results.paired_gate(measured, {ONE: 0.81913043478261}, {})
    assert pair["passed"] and pair["better"] == pair["worse"] == 0
    assert not results.paired_gate(measured, {ONE: 0.8191305}, {})["passed"]


def test_the_launcher_keeps_the_benchmark_launchers_rules():
    assert "programbench/run_programbench.py" in launcher_audit.MIGRATED_LAUNCHERS
    source = pathlib.Path(run_programbench.__file__)
    assert launcher_audit.audit_source(source.read_text(encoding="utf-8"), name=source.name) == []


# The parts of Harbor's generated task.toml that official_env.py edits, as release 0.32.0 writes them.
TEMPLATE = """
artifacts = [{ source = "/workspace", exclude = ["executable"] }]
[metadata]
cleanroom_image = "programbench/a_1776_b.c:task_cleanroom_v6"
[agent]
timeout_sec = 14400
network_mode = "allowlist"
allowed_hosts = ["api.anthropic.com", "api.openai.com"]
[verifier]
user = "root"
environment_mode = "separate"
[environment]
docker_image = "programbench/a_1776_b.c:task_cleanroom_v6"
network_mode = "allowlist"
allowed_hosts = ["api.anthropic.com", "api.openai.com"]
"""


@pytest.mark.skipif(sys.version_info < (3, 11), reason="official_env.py runs on the official checkout's Python 3.11+")
def test_a_task_gets_the_reference_runs_conditions_or_is_refused():
    import tomllib

    image = "programbench/a_1776_b.c:task_cleanroom_v6"
    asked = {"image": image, "pinned": f"{image}@sha256:0", "timeout_sec": 21600.0, "api_hosts": ["openrouter.ai"]}
    task = tomllib.loads(official_env.cleanroom_task(TEMPLATE, user="agent", **asked))
    assert task["agent"] == {"user": "agent", "timeout_sec": 21600.0, "network_mode": "allowlist",
                             "allowed_hosts": ["openrouter.ai"]}
    assert task["environment"]["docker_image"] == f"{image}@sha256:0"
    assert task["environment"]["healthcheck"]["command"] == official_env.REFERENCE_GUARD
    assert task["verifier"]["collect"][0]["user"] == "agent"
    assert "user" not in tomllib.loads(official_env.cleanroom_task(TEMPLATE, user="", **asked))["agent"]
    for changed in (TEMPLATE.replace("14400", "9000"), TEMPLATE.replace("api.anthropic.com", "example.com"),
                    TEMPLATE + '\n[environment.healthcheck]\ncommand = "true"\n'):
        with pytest.raises((official_env.TemplateChanged, tomllib.TOMLDecodeError)):
            official_env.cleanroom_task(changed, user="agent", **asked)


GENERATOR = """
import pathlib
from types import SimpleNamespace as TaskResources
TEMPLATE_DIR = pathlib.Path(__file__).parent / "task-template"
MIRROR_PATCHED_INSTANCE_IDS = frozenset({"a__b.c"})
class ProgramBenchAdapter:
    def __init__(self, *, output_dir, **_options):
        self.output_dir = output_dir
    def list_instances(self):
        return [TaskResources(instance_id="a__b.c")]
    def generate(self, *, task_ids):
        owner = "somebody" if "a__b.c" in MIRROR_PATCHED_INSTANCE_IDS else "programbench"
        folder = self.output_dir / "a--b.c"
        for path in TEMPLATE_DIR.rglob("*"):
            if path.is_file():
                target = folder / path.relative_to(TEMPLATE_DIR)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(path.read_text().replace("programbench/", owner + "/"))
        return [folder]
"""


@pytest.mark.skipif(sys.version_info < (3, 11), reason="official_env.py runs on the official checkout's Python 3.11+")
def test_mirrored_tasks_run_on_the_official_image_and_a_changed_recipe_stops_the_generation(tmp_path):
    package = tmp_path / "harbor/adapters/programbench/src/programbench"
    image = "programbench/a_1776_b.c:task_cleanroom_v6"
    for name, text in {"adapter.py": GENERATOR, "task-template/task.toml": TEMPLATE,
                       "task-template/instruction.md": PROMPT,
                       "task-template/environment/Dockerfile": f"FROM {image}\nRUN true\n",
                       "task-template/tests/Dockerfile": f"FROM {image}\nRUN rm\n"}.items():
        (package / name).parent.mkdir(parents=True, exist_ok=True)
        (package / name).write_text(text)
    plan = {"images": {"a__b.c": f"{image}@sha256:0"}, "known": ["a__b.c"], "tests_revision": "r", "cpus": 1,
            "memory_mb": 1, "storage_mb": 1, "agent_user": "agent", "timeout_sec": 1.0, "api_hosts": ["openrouter.ai"]}
    assert official_env.generate(tmp_path / "harbor", tmp_path, tmp_path / "out", plan) == {"a__b.c": "a--b.c"}
    prompt = (tmp_path / "out/a--b.c/instruction.md").read_text()
    assert prompt.count(official_env.REFERENCE) == 2 and prompt.count("./executable") == 1
    for part in ("environment", "tests"):
        assert (tmp_path / "out/a--b.c" / part / "Dockerfile").read_text().startswith(f"FROM {image}@sha256:0\n")
    with pytest.raises(official_env.TemplateChanged, match="not the pinned ones"):
        official_env.generate(tmp_path / "harbor", tmp_path, tmp_path / "out", {**plan, "known": ["a__b.c", "d__e.f"]})
    (package / "task-template/tests/Dockerfile").write_text("FROM scratch\n")
    with pytest.raises(official_env.TemplateChanged, match="tests/Dockerfile"):
        official_env.generate(tmp_path / "harbor", tmp_path, tmp_path / "again", plan)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="official_env.py runs on the official checkout's Python 3.11+")
@pytest.mark.skipif(shutil.which("tar") is None, reason="needs tar")
def test_the_answer_archive_holds_the_whole_workspace_and_never_half_of_it(tmp_path):
    """What the reference runner packs: hidden folders, build output and a source folder named like the binary."""
    workspace, artifacts = tmp_path / "workspace", tmp_path / "artifacts"
    artifacts.mkdir()
    for name in (".git/HEAD", "build/out.o", "cmd/executable/main.go", "compile.sh"):
        (workspace / name).parent.mkdir(parents=True, exist_ok=True)
        (workspace / name).write_text(name)
    (workspace / "executable").write_text("reference")
    (workspace / "executable").chmod(0o111)
    command = official_env.TAKE_ANSWER.replace(official_env.WORKSPACE, str(workspace)).replace(
        "/logs/artifacts", str(artifacts))
    assert subprocess.run(["bash", "-c", command]).returncode == 0
    with tarfile.open(artifacts / "submission.tar.gz") as archive:
        names = {name.removeprefix("./") for name in archive.getnames()}
    assert {".git/HEAD", "build/out.o", "cmd/executable/main.go", "compile.sh"} <= names
    if os.geteuid():  # root reads it anyway, which is why the archive is taken as the agent's user
        assert "executable" not in names
    broken = command.replace("tar --ignore", "false; exit 2; tar --ignore")
    assert subprocess.run(["bash", "-c", broken]).returncode and not (artifacts / "submission.tar.gz").exists()
