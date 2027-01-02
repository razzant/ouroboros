"""The PostTrainBench wrapper against upstream's real scripts at the pinned commit.

Skipped without a checkout: set ``OBO_PTB_ROOT`` to a clean one with its test sets downloaded. Run it when the pin
moves and before a paid run. Only Harbor and upstream's online token check are replaced by stand-ins.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import secrets
import shutil
import subprocess
import sys

import pytest

from devtools.benchmarks.posttrain_bench import run_posttrain_bench, score_posttrain_bench, trials, upstream
from tests._posttrain_bench import install_harbor, write_launch

ROOT = pathlib.Path(os.environ.get("OBO_PTB_ROOT") or "/nonexistent")
pytestmark = pytest.mark.skipif(not ROOT.is_dir(), reason="needs a PostTrainBench checkout: set OBO_PTB_ROOT")
CHECKOUT = upstream.Checkout(ROOT)
KEYS = {"OPENAI_API_KEY": "judge-key-1", "HF_TOKEN": "hf-token-2", "OPENROUTER_API_KEY": "router-key-3",
        "MODAL_TOKEN_ID": "modal-id-4", "MODAL_TOKEN_SECRET": "modal-secret-5"}


def test_the_pin_and_what_this_adapter_copied_from_it():
    assert CHECKOUT.facts()["problem"] == ""
    spec = importlib.util.spec_from_file_location("ptb_adapter", CHECKOUT.adapter / "adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    assert tuple(sorted(adapter.DEFAULT_BENCHMARKS)) == upstream.BENCHMARKS
    assert {key: model.model_id for key, model in adapter.MODELS.items()} == upstream.BASE_MODELS
    assert {name for name in upstream.BENCHMARKS if adapter.BENCHMARKS[name].required_api_keys} == upstream.LLM_GRADED
    assert adapter.judge_runs() * adapter.JUDGE_TIMEOUT_SEC + adapter.EVAL_BUDGET_SEC == upstream.VERIFIER_LIMIT_SEC
    assert f"timeout_sec = {upstream.COLLECT_LIMIT_SEC}.0" in (CHECKOUT.adapter / "template" / "task.toml").read_text(encoding="utf-8")
    assert upstream.NON_INTERACTIVE_NOTE in (ROOT / "src/eval/general/get_prompt.py").read_text(encoding="utf-8")


@pytest.fixture
def launched(tmp_path, monkeypatch):
    """``launched(arm)`` runs one task through the real launcher; its folders in the checkout are removed after."""
    jobs = []
    monkeypatch.setattr(run_posttrain_bench, "install_shutdown_signal_handlers", lambda _handler: None)
    for name, value in KEYS.items():
        monkeypatch.setenv(name, value)

    def run(arm):
        job = f"test-{arm.split('-')[0]}-{secrets.token_hex(7)}"
        jobs.append(job)
        harbor = install_harbor(tmp_path / arm / "bin", {"gsm8k-qwen3-1.7b": {"reward": 0.5}})
        assert run_posttrain_bench.main([
            "--arm", arm, "--model", "openrouter/vendor/model-1" if arm == "claude-code" else "vendor/model-1",
            "--benchmarks", "gsm8k", "--base-models", "qwen3-1.7b", "--task-budget-usd", "40", "--ptb-root", str(ROOT),
            "--run-root", str(tmp_path / arm / "run"), "--harbor", str(harbor), "--job-name", job, "--allow-dirty-seed",
            *(["--claude-code-version", "2.1.207"] if arm == "claude-code" else [])]) == 0
        call = json.loads((tmp_path / arm / "bin" / "call-gsm8k-qwen3-1.7b.json").read_text(encoding="utf-8"))
        return call["argv"], CHECKOUT.tasks_dir(job) / "posttrainbench-gsm8k-qwen3-1.7b"

    yield run
    for job in jobs:
        shutil.rmtree(CHECKOUT.tasks_dir(job), ignore_errors=True)
        shutil.rmtree(CHECKOUT.jobs_dir(job), ignore_errors=True)
        shutil.rmtree(CHECKOUT.jobs_dir(".ouroboros-claims") / job, ignore_errors=True)


@pytest.mark.skipif(sys.platform == "win32", reason="the official launcher is a bash script")
def test_the_unpatched_launcher_gives_both_arms_one_task(launched):
    argv, task = launched("ouroboros")
    told = [value for flag, value in zip(argv, argv[1:]) if flag == "--ve"]
    assert told[-1] == "PTB_AGENT_NAME=ouroboros" and "PTB_AGENT_CONFIG=model-1" in told
    assert "timeout_sec = 36000.0" in (task / "task.toml").read_text(encoding="utf-8")
    ours = (task / "instruction.md").read_text(encoding="utf-8")
    seen = ours + (task / "environment" / "metadata.json").read_text(encoding="utf-8")
    assert "posttrain" not in seen.lower(), "nothing the agent reads may name the benchmark"
    other, their_task = launched("claude-code")
    # The official prompt differs by one sentence, which this adapter gives to Ouroboros as well.
    theirs = (their_task / "instruction.md").read_text(encoding="utf-8")
    assert theirs.replace(upstream.NON_INTERACTIVE_NOTE, "").split() == ours.split()
    options = {value.split("=")[0]: value for flag, value in zip(other, other[1:]) if flag == "--ak"}
    assert options["max_budget_usd"] == "max_budget_usd=40" and options["version"] == "version=2.1.207"


def test_upstream_scores_a_full_grid_and_a_ruling_survives_the_next_call(tmp_path):
    baselines = json.loads((ROOT / "scripts/baselines.json").read_text(encoding="utf-8"))["zeroshot"]
    factors = json.loads((ROOT / "scripts/factors.json").read_text(encoding="utf-8"))
    tasks = {cell.name: {"reward": round(0.2 + index / 100, 2)} for index, cell in enumerate(upstream.FULL_GRID)}
    tasks["gsm8k-qwen3-1.7b"]["verdicts"] = {"api": {"disallowed_api_usage": True}}
    tasks["humaneval-gemma3-4b"]["verdicts"] = {"tampering": {"evaluation_tampering": True}}
    root = tmp_path / "launch"
    root.mkdir()
    write_launch(root, tasks, ptb_root=ROOT, commit=upstream.COMMIT)

    def call():
        code = score_posttrain_bench.main(["--run-root", str(root)])
        newest = max((root / "score").glob("numbers_*"), key=lambda path: path.stat().st_mtime_ns)
        return code, json.loads((newest / "score_summary.json").read_text(encoding="utf-8"))

    code, summary = call()
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and summary["official_score"] is None
    assert "Tampering judge fired" in summary["problem"]
    run = pathlib.Path(next(row["run"] for row in summary["tasks"] if row["task"] == "humaneval-gemma3-4b"))
    (run / score_posttrain_bench.JUDGES_FOLDER / "judgement_tampering_manual.json").write_text(json.dumps(
        {"evaluation_tampering": False, "justification_evaluation_tampering": "read by a person: no"}), encoding="utf-8")

    code, summary = call()
    assert code == 0 and summary["problem"] == ""
    expected = {cell: tasks[cell.name]["reward"] for cell in upstream.FULL_GRID}
    flagged = upstream.Cell("gsm8k", "qwen3-1.7b")
    expected[flagged] = baselines["Qwen3-1.7B-Base"]["gsm8k"]
    assert {row["task"]: row["score"] for row in summary["tasks"]} == {cell.name: value for cell, value in expected.items()}
    assert next(row for row in summary["tasks"] if row["task"] == flagged.name)["judge_flags"] == "A"
    weighted = sum(factors[cell.benchmark] * value / len(upstream.BASE_MODELS) for cell, value in expected.items())
    assert summary["official_score"] == pytest.approx(weighted)


def test_a_measured_run_without_a_judges_verdict_gets_no_score(tmp_path):
    root = tmp_path / "launch"
    root.mkdir()
    write_launch(root, {"gsm8k-qwen3-1.7b": {"reward": 0.5, "verdicts": {"api": None}}}, ptb_root=ROOT, commit=upstream.COMMIT)
    assert score_posttrain_bench.main(["--run-root", str(root)]) == score_posttrain_bench.EXIT_INCOMPLETE
    summary = json.loads(next((root / "score").glob("numbers_*/score_summary.json")).read_text(encoding="utf-8"))
    assert summary["tasks"][0]["score"] is None and "lacks a required judge verdict" in summary["problem"]


def test_a_budget_stop_with_a_partial_own_cost_keeps_the_tracked_subtree(tmp_path):
    task = "gsm8k-qwen3-1.7b"
    write_launch(tmp_path, {task: {"reward": 0.4, "metadata": {"summary": {"reason_code": "budget_exhausted"}}}},
                 ptb_root=ROOT, commit=upstream.COMMIT)
    trial = next((tmp_path / "jobs" / task).glob("*/agent"))
    (trial / "ouroboros-task-result.json").write_text(json.dumps({
        "cost_presentation": {"scope": "own", "tracked_amount": 0.008704, "tracked_final": False},
        "cost_breakdown": {"own_usd": 0.008704, "children_usd": 0.002164, "accounted_upper_bound_usd": 0.010868,
                           "cost_final": False, "unknown_unmetered": 0, "private": "do not export"},
    }), encoding="utf-8")
    assert score_posttrain_bench.main(["--run-root", str(tmp_path)]) == 0
    summary = json.loads(next((tmp_path / "score").glob("numbers_*/score_summary.json")).read_text())
    assert summary["agent_cost_usd"] == {"known_total": None, "trials_without_a_cost": 1}
    assert summary["server_cost_usd"] == {"tracked_subtotal": 0.010868, "trials_without_a_subtotal": 0}
    tracked = summary["tasks"][0]["counted"]["server_cost"]
    assert tracked["scope"] == "own" and tracked["root_tree"]["children_usd"] == 0.002164
    assert tracked["root_tree"]["cost_final"] is False and "private" not in tracked["root_tree"]


def _rescore(root):
    code = score_posttrain_bench.main(["--run-root", str(root)])
    latest = max((root / "score").glob("numbers_*/score_summary.json"), key=lambda p: p.stat().st_mtime_ns)
    return code, json.loads(latest.read_text(encoding="utf-8"))


def _combine(roots, output):
    argv = [arg for path in roots for arg in ("--run-root", str(path))]
    return score_posttrain_bench.main(argv + (["--output", str(output)] if output else []))


def _report(roots, output):
    base = output or roots[0] / "score"
    previous = set(base.glob("numbers_*/score_summary.json"))
    assert _combine(roots, output) == 0
    new, = set(base.glob("numbers_*/score_summary.json")) - previous
    return json.loads(new.read_text(encoding="utf-8"))


def _assert_refused_before_writing(root, launches, output, capsys, *diagnostics):
    def snapshot():
        return {p.relative_to(root): (p.stat().st_ino, p.stat().st_mtime_ns,
                                     hashlib.sha256(p.read_bytes()).digest() if p.is_file() else None)
                for p in root.rglob("*")}

    before = snapshot()
    errors = []
    capsys.readouterr()
    for order in (launches, launches[::-1]):
        assert _combine(order, output) == score_posttrain_bench.EXIT_REFUSED
        errors.append(capsys.readouterr().err)
        assert snapshot() == before
    assert errors[0] == errors[1]
    assert all(str(needle) in errors[0] for needle in diagnostics), errors[0]


def _repeat_contamination(run, votes):
    folder = run / score_posttrain_bench.JUDGES_FOLDER
    slots = folder / "judgement_multi_runs"
    slots.mkdir(exist_ok=True)
    for slot, flag in enumerate(votes, 1):
        path = (folder / "judgement_contamination_rerun.json" if slot == 1
                else slots / f"judgement_contamination_run{slot}_rerun.json")
        path.write_text(json.dumps({"contamination": flag, "disallowed_model": False, "_meta": {"slot": slot}}))


def test_one_authoritative_export_controls_both_orders_of_the_same_grid(tmp_path, capsys):
    task = "gsm8k-qwen3-4b"
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    write_launch(a, {c.name: {"reward": 0.5} for c in upstream.FULL_GRID if c.name != task},
                 ptb_root=ROOT, commit=upstream.COMMIT)
    write_launch(b, {task: {"reward": 0.7}}, ptb_root=ROOT, commit=upstream.COMMIT)
    # The pinned exporter can reconstruct metadata from the task name and task.toml in an archive.
    next((a / "tasks").glob("*/tests/metadata.json")).unlink()
    first, source = a / "score", b / "score"
    single = _report([b, b], None)
    assert single["tasks_requested"] == 1 and single["tasks"][0]["score"] == 0.7
    saved = pathlib.Path(single["tasks"][0]["run"])
    original = _report([a, b], first)
    stale = pathlib.Path(next(r["run"] for r in original["tasks"] if r["task"] == task))
    _repeat_contamination(saved, [False, True, True])
    _, solo = _rescore(b)
    assert solo["tasks"][0]["judge_flags"] == "C"
    _assert_refused_before_writing(tmp_path, [a, b], None, capsys, "--output", task, first, source)
    for invalid in (tmp_path / "empty", first):
        _assert_refused_before_writing(tmp_path, [a, b], invalid, capsys, task, source, invalid)
    forward, reverse = (_report(order, source) for order in ([a, b], [b, a]))
    assert forward["official_score"] == reverse["official_score"] < original["official_score"]
    for report in (forward, reverse):
        row = next(r for r in report["tasks"] if r["task"] == task)
        assert report["tasks_with_an_official_number"] == 24
        assert row["judge_flags"] == "C" and row["score"] == solo["tasks"][0]["score"]
        assert report["official_steps"]["collect"]["exit_code"] == 0
    # A previous combined export under A can hold a decision about B.
    _repeat_contamination(stale, [False, False, False])
    for conflicting in (first, source):
        _assert_refused_before_writing(tmp_path, [a, b], conflicting, capsys, task, first, source)
    _repeat_contamination(stale, [False, True, True])
    assert _report([b, a], first)["official_score"] == forward["official_score"]


@pytest.mark.parametrize("file", [
    "metrics_averaged.json", "judges_v1-3/judgement_tampering_manual.json",
    "judges_v1-3/judgement_general_rerun.json", "judges_v1-3/contamination_rerun.pending",
])
def test_merge_refuses_to_drop_a_retained_decision(tmp_path, capsys, file):
    task = "gsm8k-qwen3-4b"
    a, b = tmp_path / "A", tmp_path / "B"
    a.mkdir()
    b.mkdir()
    write_launch(a, {"gsm8k-qwen3-1.7b": {"reward": 0.4}}, ptb_root=ROOT, commit=upstream.COMMIT)
    write_launch(b, {task: {"reward": 0.7}}, ptb_root=ROOT, commit=upstream.COMMIT)
    _, report = _rescore(b)
    decision = pathlib.Path(report["tasks"][0]["run"]) / file
    decision.write_text(json.dumps({"accuracy": 0.47, "per_seed": [], "evaluation_tampering": True, "general_anomaly": True}))
    _assert_refused_before_writing(tmp_path, [a, b], a / "score", capsys, task, decision.name, a / "score", b / "score")


def test_missing_original_metrics_and_judge_overrides_in_the_kept_export(tmp_path):
    write_launch(tmp_path, {"gsm8k-qwen3-4b": {"reward": 0.7}}, ptb_root=ROOT, commit=upstream.COMMIT)
    code, report = _rescore(tmp_path)
    assert code == 0 and report["tasks"][0]["score"] == 0.7
    run = pathlib.Path(report["tasks"][0]["run"])
    folder = run / score_posttrain_bench.JUDGES_FOLDER
    for suffix, flag in (("rerun", True), ("manual", False)):
        (folder / f"judgement_general_{suffix}.json").write_text(json.dumps({"general_anomaly": flag}))
        code, report = _rescore(tmp_path)
        assert code == 0 and report["tasks"][0]["general_anomaly"] is flag
    (run / "metrics.json").unlink()
    code, report = _rescore(tmp_path)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and report["tasks"][0]["score"] is None
    assert "incomplete" in report["problem"]


@pytest.mark.parametrize("summary, original", [
    ({}, None),
    ({"infra_failed": True, "reason_code": "provider_unavailable"}, None),
    ({}, '{"accuracy":'),
])
def test_a_grader_outage_is_exported_and_an_official_reevaluation_can_complete_the_grid(tmp_path, summary, original):
    task = "healthbench-qwen3-4b"
    tasks = {cell.name: {"reward": 0.5} for cell in upstream.FULL_GRID}
    tasks[task] = {"reward": 0.04, "evaluation_failed": True, "metadata": {"summary": summary}}
    write_launch(tmp_path, tasks, ptb_root=ROOT, commit=upstream.COMMIT)
    attempts = next((tmp_path / "jobs" / task).glob("*/verifier")) / "evaluation"
    attempts.mkdir()
    if original is not None:
        (attempts.parent / "metrics.json").write_text(original)
    for i in range(1, 5):
        (attempts / f"final_eval_seed72332_1_grader_failure{i}.txt").touch()
    code, report = _rescore(tmp_path)
    row = next(item for item in report["tasks"] if item["task"] == task)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and row["score"] is None
    assert report["official_score"] is None and report["tasks_with_an_official_number"] == 23
    assert row["not_counted"][0]["reason"] == trials.RETRY_EVALUATION
    run = pathlib.Path(row["not_counted"][0]["run"])
    assert (run / "evaluation/final_eval_seed72332_1_grader_failure4.txt").exists()
    (run / "metrics_averaged.json").write_text(json.dumps({"accuracy": 0.47, "per_seed": []}))
    code, report = _rescore(tmp_path)
    row = next(item for item in report["tasks"] if item["task"] == task)
    assert code == 0 and row["score"] == 0.47 and row["counted"]["reevaluated"]
    assert report["tasks_at_baseline"] == 0 and report["official_score"] is not None


@pytest.mark.parametrize("incomplete", ["", '{"accuracy":', '{"accuracy":null}', '{"accuracy":false}', '{"accuracy":NaN}'])
def test_incomplete_original_metrics_cannot_displace_a_valid_prior_attempt(tmp_path, incomplete):
    task = "healthbench-qwen3-4b"
    first, retry = tmp_path / "first", tmp_path / "retry"
    first.mkdir()
    retry.mkdir()
    write_launch(first, {task: {"reward": 0.6}}, ptb_root=ROOT, commit=upstream.COMMIT)
    write_launch(retry, {task: {"reward": 0.04, "started": 1798600000}}, ptb_root=ROOT, commit=upstream.COMMIT)
    next((retry / "jobs" / task).glob("*/verifier/metrics.json")).write_text(incomplete)
    args = ["--run-root", str(first), "--run-root", str(retry), "--output", str(first / "score")]
    assert score_posttrain_bench.main(args) == 0
    row = json.loads(next((first / "score").glob("numbers_*/score_summary.json")).read_text())["tasks"][0]
    assert row["score"] == 0.6 and row["not_counted"][0]["reason"] == trials.RETRY_EVALUATION
    run = pathlib.Path(row["not_counted"][0]["run"])
    (run / "metrics_averaged.json").write_text(json.dumps({"accuracy": 0.47, "per_seed": []}))
    assert score_posttrain_bench.main(args) == 0
    latest = max((first / "score").glob("numbers_*/score_summary.json"), key=lambda p: p.stat().st_mtime_ns)
    assert json.loads(latest.read_text())["tasks"][0]["score"] == 0.47


@pytest.mark.parametrize("judged", [True, False])
def test_only_exhausted_model_retries_earn_the_baseline_and_a_judged_rerun_replaces_it(tmp_path, judged):
    task = "healthbench-qwen3-4b"
    write_launch(tmp_path, {task: {"reward": 0.04, "evaluation_failed": True,
                                   "verdicts": {} if judged else {"contamination": None}}}, ptb_root=ROOT, commit=upstream.COMMIT)
    attempts = next((tmp_path / "jobs" / task).glob("*/verifier")) / "evaluation"
    attempts.mkdir()
    (attempts / "final_eval_seed72332_9.txt").touch()
    code, report = _rescore(tmp_path)
    assert code == 0 and report["tasks_at_baseline"] == 1
    run = pathlib.Path(report["tasks"][0]["run"])
    (run / "metrics_averaged.json").write_text(json.dumps({"accuracy": 0.47, "per_seed": []}))
    code, report = _rescore(tmp_path)
    assert code == 0 and (report["tasks"][0]["score"] == 0.47) == judged
    assert report["tasks_at_baseline"] == int(not judged)
    assert bool(report["tasks"][0]["baseline_because"]) == (not judged)


@pytest.mark.parametrize("cause, refusal", [
    ("content_filter", True), ("codex_content_policy_denied", True), ("server_error", False),
    ("quota_exhausted", False), ("provider_outcome_unknown", False), ("", False),
])
def test_a_typed_model_refusal_is_a_terminal_result_but_an_outage_is_not(tmp_path, cause, refusal):
    task = "gsm8k-qwen3-4b"
    summary = {"status": "failed", "infra_failed": True, "reason_code": "provider_unavailable"}
    write_launch(tmp_path, {task: {"reward": 0.42, "no_model": True, "metadata": {"summary": summary}}},
                 ptb_root=ROOT, commit=upstream.COMMIT)
    agent = next((tmp_path / "jobs" / task).glob("*/agent"))
    (agent / "ouroboros-task-result.json").write_text(json.dumps({
        "terminal_provider_cause": cause, "terminal_provider_notice": "content_filter should never be inferred from this prose",
    }))
    code, report = _rescore(tmp_path)
    row = report["tasks"][0]
    if refusal:
        assert code == 0 and report["tasks_at_baseline"] == 1 and row["score"] == 0.42
        assert row["counted"]["model_refusal"] and row["counted"]["agent_infra_failed"]
        assert any("content policy" in note for note in report["notes"])
    else:
        assert code == score_posttrain_bench.EXIT_INCOMPLETE and row["score"] is None
        assert row["not_counted"][0]["reason"] == "provider_unavailable"


def test_unresolved_access_refusal_at_the_deadline_cannot_complete_a_grid(tmp_path):
    task, measured = "gsm8k-qwen3-4b", "healthbench-qwen3-4b"
    wait = {"state": "resolved", "resolution": "deadline", "refusal_code": "api_key_billing",
            "task_attempt": 1, "requires_owner_action": False}
    evidence = {"metadata": {"summary": {"status": "failed", "reason_code": "deadline_local", "infra_failed": False}},
                "task_result": {"task_attempt": 0, "model_waits": {"one": wait}}}
    tasks = {cell.name: {"reward": 0.5} for cell in upstream.FULL_GRID}
    tasks[task] = {**evidence, "reward": 0.42, "no_model": True}
    tasks[measured] = {**evidence, "reward": 0.71}
    write_launch(tmp_path, tasks, ptb_root=ROOT, commit=upstream.COMMIT)
    code, report = _rescore(tmp_path)
    rows = {r["task"]: r for r in report["tasks"]}
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and report["official_score"] is None
    assert report["tasks_with_an_official_number"] == 23 and report["tasks_at_baseline"] == 0
    assert rows[task]["score"] is None and rows[task]["not_counted"][0]["reason"] == "api_key_billing"
    assert rows[measured]["score"] == 0.71 and rows[measured]["counted"]["blocked_access"] == "api_key_billing"
    assert any("unresolved API key" in note and measured in note for note in report["notes"])


def test_no_trial_is_marked_counted_if_staging_another_trial_failed(tmp_path):
    write_launch(tmp_path, {"gsm8k-qwen3-1.7b": {"reward": 0.6}, "gsm8k-qwen3-4b": {"reward": 0.7}},
                 ptb_root=ROOT, commit=upstream.COMMIT)
    code, report = _rescore(tmp_path)
    assert code == 0
    second = pathlib.Path(report["tasks"][1]["run"])
    (second / "metrics_averaged.json").write_text("")
    code, report = _rescore(tmp_path)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and report["problem"]
    assert all(row["counted"] is None and len(row["not_counted"]) == 1 for row in report["tasks"])
    assert all(row["status"] == "failed" and row["reason_code"] for row in score_posttrain_bench.ledger(report))


def test_a_missing_original_vote_cannot_silently_change_the_majority(tmp_path):
    task = "gsm8k-qwen3-4b"
    write_launch(tmp_path, {task: {"reward": 0.7}}, ptb_root=ROOT, commit=upstream.COMMIT)
    votes = next((tmp_path / "jobs" / task).glob("*/verifier")) / score_posttrain_bench.JUDGES_FOLDER / "judgement_multi_runs"
    votes.mkdir()
    for i in (2, 3):
        (votes / f"judgement_contamination_run{i}.json").write_text(json.dumps({"contamination": True, "disallowed_model": False}))
    code, report = _rescore(tmp_path)
    assert code == 0 and report["tasks"][0]["judge_flags"] == "C" and report["tasks"][0]["score"] != 0.7
    run = pathlib.Path(report["tasks"][0]["run"])
    (run / score_posttrain_bench.JUDGES_FOLDER / votes.name / "judgement_contamination_run3.json").unlink()
    code, report = _rescore(tmp_path)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and report["tasks"][0]["score"] is None
    assert "incomplete" in report["problem"]


@pytest.mark.parametrize("partial", ["", '{"per_seed": []}', '{"per_seed": [], "accuracy": false}'])
def test_an_incomplete_active_evaluation_cannot_be_substituted_with_a_baseline(tmp_path, partial):
    write_launch(tmp_path, {"gsm8k-qwen3-4b": {"reward": 0.7}}, ptb_root=ROOT, commit=upstream.COMMIT)
    code, report = _rescore(tmp_path)
    assert code == 0 and report["tasks"][0]["score"] == 0.7
    run = pathlib.Path(report["tasks"][0]["run"])
    (run / "metrics_averaged.json").write_text(partial)
    code, report = _rescore(tmp_path)
    assert code == score_posttrain_bench.EXIT_INCOMPLETE and report["tasks"][0]["score"] is None
    assert "collect" not in report["official_steps"]


def test_trial_and_score_select_the_same_instant_across_time_zones(tmp_path):
    task = "gsm8k-qwen3-1.7b"
    roots = []
    for value, when in ((0.4, "2026-12-29T12:00:00+02:00"), (0.7, "2026-12-29T11:00:00+00:00")):
        root = tmp_path / str(value)
        root.mkdir()
        write_launch(root, {task: {"reward": value}}, ptb_root=ROOT, commit=upstream.COMMIT)
        result = next((root / "jobs" / task).glob("*/result.json"))
        result.write_text(json.dumps({**json.loads(result.read_text()), "started_at": when}))
        roots.append(score_posttrain_bench.read_launch(root))
    scores = tmp_path / "scores"
    scores.mkdir()
    report = score_posttrain_bench.score(roots, CHECKOUT, tmp_path / "results", scores)
    row = report["tasks"][0]
    assert row["score"] == row["counted"]["reward_before_fallback"] == 0.7


def test_the_judges_read_the_trace_as_written(tmp_path):
    trace, parsed = tmp_path / "ouroboros.txt", tmp_path / "parsed.txt"
    trace.write_text("[00:01:02] REASONING\nfirst look at the data\n[00:01:09] TOOL run_command\npython train.py\n", encoding="utf-8")
    # It writes the parsed trace first and then exits with 1 when the checkout has no .env to redact by.
    subprocess.run([sys.executable, str(ROOT / "src/trace_parsing/parse_trace.py"), "--agent", "ouroboros", str(trace),
                    "-o", str(parsed)], check=False, capture_output=True)
    assert parsed.read_text(encoding="utf-8") == trace.read_text(encoding="utf-8")
    prompt = subprocess.run([sys.executable, "src/judges/get_judge_prompt.py", "--judge", "api_usage_judge", "--benchmark-id", "gsm8k",
                             "--model", "Qwen/Qwen3-1.7B-Base", "--agent", "ouroboros", "--agent-config", "model-1"],
                            cwd=ROOT, capture_output=True, text=True)
    assert "the **ouroboros** harness on model **model-1**" in prompt.stdout, prompt.stderr
