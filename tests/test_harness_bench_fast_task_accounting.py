"""harness-bench-fast sends each assigned task once, counts it once and never reads a missing record as a clean one.

Offline: the harness's files and the CLI's exits are written by hand; no harness, server or model is started."""
from __future__ import annotations

import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from devtools.benchmarks.harness_bench_fast import ouroboros_cli_wrapper as wrapper
from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf

NOT_READY = "error: HTTP 503: supervisor is still starting\n"
ANSWER = {"task_id": "0123456789abcdef", "status": "failed"}


# ------------------------------------------------ the assignment and its ledger

@pytest.mark.parametrize("entries, ids", [
    (["one", {"id": "two"}, {"task_id": "three"}, {"id": "four", "task_id": "four"}], ["one", "two", "three", "four"]),
    ([{"id": "one"}, {"name": "two"}], None),
    ([{"id": "one", "task_id": "two"}], None),
    ([{"id": "one"}, 2], None),
    ({"one": {}}, None),
], ids=["id_and_task_id", "no_id", "two_ids", "not_a_task", "not_a_list"])
def test_a_task_file_gives_every_task_it_names_or_no_run(tmp_path, monkeypatch, capsys, entries, ids):
    selection = tmp_path / "sample.json"
    selection.write_text(json.dumps({"tasks": entries}), encoding="utf-8")
    if ids:
        assert hbf._task_ids_from_file(selection) == ids
        return
    monkeypatch.setattr(hbf, "compile_profile", lambda *_a, **_kw: {
        "settings_source": {}, "actor": {"model_slots": {}, "available_subagents": {}}})
    monkeypatch.setattr(sys, "argv", ["hbf", "--allow-dirty-seed", "--dry-run", "--bench-root", str(tmp_path), "--task", "extra",
                                      "--model", "vendor/model-1", "--run-root", str(tmp_path / "run"), "--task-file", str(selection)])
    assert hbf.main() == 2
    refusal = json.loads((tmp_path / "run" / "run_manifest.json").read_text(encoding="utf-8"))["extra"]["refusal"]
    assert refusal["stage"] == "task_selection" and "REFUSED" in capsys.readouterr().err


def test_the_ledger_counts_each_assigned_task_once_and_names_what_it_left_out(tmp_path):
    results, ledger = tmp_path / "results.json", tmp_path / "ledger.jsonl"
    results.write_text(json.dumps({"results": [
        {"task_id": "same", "passed": True}, {"task_id": "same", "passed": True},
        {"task_id": "foreign", "passed": True},
        {"task_id": "differ", "passed": False, "error": "wrong"}, {"task_id": "differ", "passed": True}]}), encoding="utf-8")
    left_out = hbf._write_ledger_from_results(
        result_json=results, ledger_output=ledger, requested_task_ids=["missing", "same", "differ"])
    rows = {row["instance_id"]: row for row in map(json.loads, ledger.read_text(encoding="utf-8").splitlines())}
    assert len(ledger.read_text(encoding="utf-8").splitlines()) == 3
    assert {name: (row["status"], row["reason_code"]) for name, row in rows.items()} == {
        "same": ("passed", "passed"), "differ": ("failed", "conflicting_results"), "missing": ("unknown", "missing_result")}
    assert [row["passed"] for row in rows["differ"]["details"]["repeated_rows"]] == [False, True]
    assert left_out == {"unassigned_task_ids": ["foreign"], "repeated_task_ids": ["differ", "same"]}


def test_an_empty_name_in_a_task_file_refuses_the_run(tmp_path):
    tasks, said = tmp_path / "tasks.json", ""
    tasks.write_text(json.dumps(["named", ""]), encoding="utf-8")
    try:
        hbf._task_ids_from_file(tasks)
    except ValueError as refused:
        said = str(refused)
    assert said.endswith(": 2"), "the second entry names no task"


@pytest.mark.parametrize("interrupted", [False, True])
def test_a_started_task_without_a_summary_has_an_unknown_provider_outcome(tmp_path, monkeypatch, interrupted):
    """The harness may kill the wrapper at its own limit: the folder is there, the record is not."""
    logs = tmp_path / "logs"
    for name, receipt in (("clean", {"available": True, "provider_failure": ""}), ("killed", None)):
        (logs / name).mkdir(parents=True)
        if receipt:
            (logs / name / "summary.json").write_text(json.dumps({"task_receipt": receipt}), encoding="utf-8")

    class Final(dict):
        checkpoint = print

    def run(cmd, **_kwargs):
        if interrupted:
            raise KeyboardInterrupt
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(hbf.subprocess, "run", run)
    args = SimpleNamespace(timeout=600, concurrency=1, attempts=1, no_allow_task_failures=False, dry_run=False)
    server = SimpleNamespace(base_url="http://127.0.0.1:1", data_root=None, named=False, model="vendor/model-1")
    final = Final()
    try:
        assert hbf._run_tasks(args, final, {}, server, task_ids=["clean", "killed"], bench_root=tmp_path, repo_dir=tmp_path,
                              results_json=tmp_path / "results.json", ledger_output=tmp_path / "ledger.jsonl",
                              console_log=tmp_path / "console.log", wrapper_log_root=logs) == 0
        assert not interrupted
    except KeyboardInterrupt:
        assert interrupted
    counted = final["task_receipts"]
    assert (counted["summaries"], counted["available"], counted["provider_outcome_unknown"]) == (1, 1, 1)
    rows = list(map(json.loads, (tmp_path / "ledger.jsonl").read_text().splitlines()))
    assert [(r["instance_id"], r["status"], r["official_eval_status"]) for r in rows] == [
        ("clean", "unknown", "unreported"), ("killed", "unknown", "unreported")]


def test_only_the_reported_attempt_has_a_verdict(tmp_path):
    results, ledger = tmp_path / "results.json", tmp_path / "ledger.jsonl"
    results.write_text(json.dumps({"results": [{"task_id": "a", "attempt": 2, "passed": True},
                                               {"task_id": "a", "passed": True}]}))
    left_out = hbf._write_ledger_from_results(
        result_json=results, ledger_output=ledger, requested_task_ids=["a"], attempts=2)
    assert left_out["unassigned_attempt_task_ids"] == ["a"]
    assert [(row["details"]["attempt"], row["status"]) for row in map(json.loads, ledger.read_text().splitlines())] == [
        (1, "unknown"), (2, "passed")]


# ------------------------------------------------ one call of the wrapper

@pytest.fixture
def call(tmp_path, monkeypatch):
    """Runs the wrapper on scripted CLI exits; returns its exit code, its summary and how often the task was sent."""
    class Server:
        base_url, data_root, model, attached = "http://127.0.0.1:1", None, "vendor/model-1", True

        def __init__(self, **_kwargs):
            self.attach = self.finish = lambda: None

        def cli_env(self, _repo_dir):
            return {}

    workspace = tmp_path / "hb_cli_one_x"
    workspace.mkdir()
    monkeypatch.chdir(workspace)
    monkeypatch.setattr(wrapper, "RunServer", Server)
    monkeypatch.setattr(wrapper, "_ensure_workspace_git_root", lambda _workspace: {})
    monkeypatch.setattr(wrapper, "time", SimpleNamespace(time=lambda: 0.0, sleep=lambda _seconds: None))

    def run(*exits, answers_at: int = 0):
        sent = []

        def cli(cmd, **_kwargs):
            sent.append(cmd)
            if len(sent) == answers_at:
                with open(cmd[cmd.index("--result-json-out") + 1], "w", encoding="utf-8") as fh:
                    json.dump(ANSWER, fh)
            outcome = exits[min(len(sent), len(exits)) - 1]
            if isinstance(outcome, BaseException):
                raise outcome
            return subprocess.CompletedProcess(cmd, outcome[0], stdout="", stderr=outcome[1])

        monkeypatch.setattr(wrapper.subprocess, "run", cli)
        code = wrapper.main(["--url", Server.base_url, "--model", Server.model, "--log-root", str(tmp_path / "logs"), "--", "solve"])
        [summary] = (tmp_path / "logs").glob("*/summary.json")
        return code, json.loads(summary.read_text(encoding="utf-8")), len(sent)

    return run


def test_a_task_the_server_did_not_take_is_sent_again(call):
    code, summary, sent = call((2, NOT_READY), (2, NOT_READY), (0, ""), answers_at=3)
    assert (code, sent, summary["startup_retries"], summary["task_receipt"]["available"]) == (0, 3, 2, True)


@pytest.mark.parametrize("exit_, answers_at", [
    ((1, "the task said: supervisor is still starting\n"), 0),
    ((2, "task 0123456789abcdef: supervisor is still starting\n"), 0),
    ((2, NOT_READY), 1),
], ids=["failed_task", "quoted_words", "recorded_task"])
def test_a_task_the_server_may_have_taken_is_never_paid_for_twice(call, exit_, answers_at):
    code, summary, sent = call(exit_, answers_at=answers_at)
    assert (code, sent, summary["startup_retries"]) == (exit_[0], 1, 0)


@pytest.mark.parametrize("answers_at", [0, 1])
def test_a_timeout_leaves_a_summary_that_says_what_is_known(call, answers_at):
    late = subprocess.TimeoutExpired(["ouroboros"], 690, output=b"half an ans", stderr=b"waiting\n")
    code, summary, sent = call(late, answers_at=answers_at)
    assert (code, sent, summary["returncode"], summary["timed_out"]) == (124, 1, 124, True)
    assert (summary["stdout_chars"], summary["stderr_chars"]) == (11, 8)
    # A record the task did write is still read; without one nothing is claimed about it.
    assert summary["task_receipt"]["available"] is summary["runtime_outcome"]["available"] is bool(answers_at)
