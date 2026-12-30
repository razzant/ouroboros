"""Both launchers must select the same Harbor task policy and keep old jobs resumable."""

import json
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

import pytest

from devtools.benchmarks.common import manifests
from devtools.benchmarks.harbor_agent.container_task_runner import build_task_body
from devtools.benchmarks.terminal_bench import run_harbor_smoke as smoke
from devtools.benchmarks.terminal_bench import run_tb
from devtools.benchmarks.terminal_bench.datasets import TB21, TB41, TB41_CPU, agent_options, registry_name
from devtools.benchmarks.terminal_bench.harbor_installed_agent import OuroborosTerminalBenchAgent

MODEL = "openai::gpt-6-luna"
TASK = "terminal-bench/bun-sourcemap-leak"
PRICE = "input=2,cache_read=0.5,cache_write=3,output=10"
TABLE = {MODEL: {"input": 2.0, "cache_read": 0.5, "cache_write": 3.0, "output": 10.0}}


@pytest.fixture
def plan(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", {"HOME": str(tmp_path), "PATH": os.environ.get("PATH", "")})
    monkeypatch.setattr(run_tb, "harbor_version", lambda _: "0.32.0")

    def make(*options, code=0, dirty=False, allow=True):
        monkeypatch.setattr(manifests, "repo_provenance", lambda repo: {  # not that of the checkout under test
            "repo_dir": str(repo), "git_available": True, "status_available": True, "head": "0" * 40, "dirty": dirty})
        root = tmp_path / "run"
        assert run_tb.main(["--dry-run", *(["--allow-dirty-seed"] if allow else []), "--run-root", str(root),
                            "--model", MODEL, *options]) == code
        manifest = json.loads((root / "run_manifest.json").read_text())
        if code:
            return manifest
        config = json.loads(next(root.glob("agent_job_config.*.json")).read_text())
        return manifest, config["agents"][0]

    return make


def test_price_is_saved_with_the_automatic_reviewers_for_resume(tmp_path, plan):
    _, agent = plan("--all-model", MODEL, "--model-price", PRICE)
    assert agent["kwargs"]["server_settings"] == {"OUROBOROS_MANUAL_PRICING": TABLE}
    resumed = OuroborosTerminalBenchAgent(logs_dir=tmp_path, **agent["kwargs"])
    assert json.loads(resumed._container_env()["OUROBOROS_MANUAL_PRICING"]) == TABLE


@pytest.mark.parametrize("options", [
    ["--all-model", "openai/served-through-openrouter"], ["--agent-env", "OUROBOROS_MANUAL_PRICING={}"],
])
def test_inapplicable_or_ambiguous_prices_are_refused_before_harbor(tmp_path, plan, options):
    manifest = plan(*options, "--model-price", PRICE, code=1)
    assert manifest["extra"]["outcome"] == "refused"
    assert not list((tmp_path / "run").glob("agent_job_config.*.json"))


def test_invalid_price_is_refused_without_printing_the_argument(capsys):
    with pytest.raises(SystemExit) as exc:
        run_tb.main(["--model", MODEL, "--model-price", "synthetic-credential"])
    assert exc.value.code == 2 and "synthetic-credential" not in capsys.readouterr().err


@pytest.mark.parametrize("options,dataset,tasks", [
    ([], TB41, 66), (["--methodology", "tb4.1-cpu"], TB41_CPU, 63), (["--dataset", TB41_CPU], TB41_CPU, 63),
    (["--dataset", "terminal-bench/terminal-bench-cpu@4.1.0"], "terminal-bench/terminal-bench-cpu-only@4.1.0", 63),
])
def test_one_pinned_dataset_owns_the_job_and_the_saved_agent_options(tmp_path, plan, options, dataset, tasks):
    manifest, agent = plan(*options, "--all-model", MODEL, "--reasoning-effort", "low")
    cmd, extra = manifest["official_command"], manifest["extra"]
    assert manifest["dataset"] == cmd[cmd.index("--dataset") + 1] == dataset
    assert extra["expected_dataset_tasks"] == tasks
    assert extra["harbor_version"] == extra["harbor_version_pin"] == "0.32.0"
    assert extra["leaderboard_valid"] == (dataset == TB41)
    assert extra["model"] == extra["light_model"] == MODEL
    assert extra["reasoning_effort"] == "low"
    assert cmd[cmd.index("-k") + 1] == "5"
    assert not any("multiplier" in flag or "override" in flag for flag in cmd)
    assert agent["model_name"] == "openai/gpt-6-luna"
    assert agent["import_path"] == smoke.AGENT_IMPORT
    adapter = OuroborosTerminalBenchAgent(logs_dir=tmp_path, **agent["kwargs"])
    assert adapter.workspace_dir == adapter.instruction_suffix == ""
    assert adapter.workspace_git == "leave" and adapter.reasoning_effort == "low"
    assert (adapter.deadline_safety_sec, adapter.task_timeout_sec) == (60, None)


def test_the_server_stops_on_41_and_what_the_agent_left_running_stays(tmp_path, plan):
    """live-database-cutover is graded on requests that its customers send to the agent's container until a collect
    hook, after the agent's end. ``stop`` ends the service there with the task and fails every right solution."""
    _, agent = plan("--reasoning-effort", "low")
    adapter = OuroborosTerminalBenchAgent(logs_dir=tmp_path, **agent["kwargs"])
    assert adapter.task_fields["service_teardown"] == "keep" and not adapter.leave_server_running_for_verifier


def test_nothing_that_the_model_reads_of_a_41_task_names_the_benchmark(tmp_path, plan):
    """The product shows the model who sent a task. No other agent on the leaderboard gets such a word."""
    _, agent = plan("--reasoning-effort", "low")
    fields = OuroborosTerminalBenchAgent(logs_dir=tmp_path, **agent["kwargs"]).task_fields
    assert build_task_body("Do it.", {"workspace_dir": "/app", "task_fields": fields}) == {
        **build_task_body("Do it.", {"workspace_dir": "/app"}), "service_teardown": "keep"}


@pytest.mark.parametrize("launcher", [run_tb.main, smoke.main])
@pytest.mark.parametrize("name", [
    "terminal-bench/terminal-bench", "terminal-bench/terminal-bench@4.1",
    "terminal-bench/terminal-bench@sha256:5881c1b1c74a96f07baef00a7c869e09802704bc0dc912c870e7acccc11440da",
    "terminal-bench/terminal-bench-cpu-only@latest",
])
def test_another_ref_of_a_41_package_is_refused_before_it_can_take_the_21_policy(monkeypatch, capsys, launcher, name):
    argv = ["--model", MODEL, "--dataset", name, "--dry-run"]
    monkeypatch.setattr("sys.argv", ["launcher", *argv])
    with pytest.raises(SystemExit) as refused:
        launcher(*([argv] if launcher is run_tb.main else []))
    assert refused.value.code == 2 and "@4.1.0" in capsys.readouterr().err
    for other in (TB41, TB21, run_tb.FRONTIER_HARNESS_DATASET, "frontier-bench/frontier-bench@v0.1.0", "org/set@sha256:0"):
        assert registry_name(other) == other


@pytest.mark.parametrize("options", [["--methodology", "tb2.1"], ["--dataset", TB21]])
def test_published_21_layout_and_class_defaults_survive(tmp_path, plan, options):
    manifest, agent = plan(*options)
    assert manifest["dataset"] == TB21 and run_tb.submission_subtree(TB21) == ("terminal-bench", "2.1")
    assert manifest["extra"]["light_model"] == "google/gemini-3.5-flash"
    assert agent["model_name"] == f"ouroboros-{MODEL}"
    assert not (agent["kwargs"].keys() & agent_options(TB41).keys())
    adapter = OuroborosTerminalBenchAgent(logs_dir=tmp_path, review_enforcement=True, **agent["kwargs"])
    assert adapter.workspace_dirs == ["/app", "/workspace"] and adapter.workspace_git == "init"
    assert adapter.leave_server_running_for_verifier and adapter.instruction_suffix is None


@pytest.mark.parametrize("options,grade,said", [
    (["--task", TASK], "subset", "unfiltered"), (["--k", "1", "--allow-low-k", "--task", TASK], "debug_only", "k=1"),
    (["--allow-agent-web", "--task", TASK], "local_low_k", "agent web enabled"),
])
def test_a_filtered_run_is_always_local(plan, options, grade, said):
    manifest, _ = plan(*options)
    assert not manifest["extra"]["leaderboard_valid"] and manifest["extra"]["report_grade"] == grade
    assert said in manifest["extra"]["report_grade_warning"]
    cmd = manifest["official_command"]
    assert cmd[cmd.index("--include-task-name") + 1] == TASK


@pytest.mark.parametrize("dataset", [TB41, TB21])
def test_a_run_from_an_unclean_checkout_is_never_on_record_as_fit_for_the_leaderboard(tmp_path, plan, dataset):
    """METHODOLOGY.md says so. The run itself is allowed, and nobody can reproduce it from its manifest. A run that was
    refused, for its checkout or for its job, claims nothing either."""
    for dirty, grade in ((False, "leaderboard_valid"), (True, "unclean_seed")):
        extra = plan("--dataset", dataset, dirty=dirty)[0]["extra"]
        assert (extra["leaderboard_valid"], extra["report_grade"]) == (not dirty, grade)
        assert ("seed_dirty" in extra["report_grade_warning"]) == dirty
    overridden = plan("--dataset", dataset, "--verifier-env", "CALLBACK_SLA_SEC=4.0")[0]["extra"]  # a limit that a 4.1 verifier measures by
    assert (overridden["leaderboard_valid"], overridden["report_grade"]) == ((False, "local_low_k") if dataset == TB41 else (True, "leaderboard_valid"))
    (tmp_path / "base.json").write_text('["no mapping"]', encoding="utf-8")
    unsound = plan("--dataset", dataset, "--base-job-config", str(tmp_path / "base.json"), code=1)
    with pytest.raises(manifests.BenchmarkAdmissionRefused):
        plan("--dataset", dataset, dirty=True, allow=False)
    unclean = json.loads((tmp_path / "run" / "run_manifest.json").read_text())
    for extra, stage in ((unsound["extra"], "job_config"), (unclean["extra"], "seed_gate")):
        assert (extra["outcome"], extra["refusal"]["stage"]) == ("refused", stage)
        assert (extra["leaderboard_valid"], extra["report_grade"]) == (False, "not_admitted")


@pytest.mark.parametrize("ends, grade", [
    ("no command file", "not_admitted"), ("no harbor", "incomplete"), ("no trials", "incomplete"), ("all trials", "leaderboard_valid")])
def test_an_executed_41_run_is_fit_for_the_leaderboard_by_the_record_of_its_trials_alone(tmp_path, plan, monkeypatch, ends, grade):
    """Its plan said so before the first trial, and that stayed on record when the launcher failed before Harbor, or when
    Harbor could not start or left nothing."""
    plan()  # the clean checkout
    root, during = tmp_path / "executed", []

    def harbor(_cmd, **_options):
        during.append(json.loads((root / "run_manifest.json").read_text())["extra"])
        if ends == "no harbor":
            raise FileNotFoundError("harbor")
        return 0

    monkeypatch.setattr(run_tb, "run_harbor", harbor)
    if ends == "all trials":
        verdict = {"leaderboard_valid": True, "report_grade": grade, "report_grade_warning": ""}
        monkeypatch.setattr(run_tb, "attributed_harbor_job", lambda job, **_options: (job, [], {}))
        monkeypatch.setattr(run_tb, "write_disclosure_ledger", lambda **_options: {
            "run": verdict, "server_evidence": {}, "n_trials": 330, "n_scored_trials": 330, "reward_distribution": {"1.0": 330}})
    if ends == "no command file":
        (root / "harbor_command.txt").mkdir(parents=True)
    command = ["--execute", "--allow-dirty-seed", "--run-root", str(root), "--model", MODEL]
    if ends in ("no command file", "no harbor"):
        with pytest.raises(OSError):
            run_tb.main(command)
    else:
        assert run_tb.main(command) == (0 if ends == "all trials" else 1)
    extra = json.loads((root / "run_manifest.json").read_text())["extra"]
    assert [(seen["leaderboard_valid"], seen["report_grade"]) for seen in during] == [(False, "incomplete")] * (ends != "no command file")
    assert (extra["leaderboard_valid"], extra["report_grade"]) == (grade == "leaderboard_valid", grade)


@pytest.mark.parametrize("base, named", [
    ({"agent_timeout_multiplier": 1.0}, "agent_timeout_multiplier"), ({"timeout_multiplier": 2}, "timeout_multiplier"),
    ({"environment": {"override_cpus": 8}}, "environment.override_cpus"),
    ({"environment": {"override_memory_mb": 0}}, "environment.override_memory_mb"),
    ({"environment": {"memory_enforcement_policy": "ignore"}}, "environment.memory_enforcement_policy"),
    ({"environment": {"cpu_enforcement_policy": "request"}}, "environment.cpu_enforcement_policy"),
    ({"agent_timeout_multiplier": False}, "agent_timeout_multiplier"), ({"environment": {"override_gpus": False}}, "environment.override_gpus"),
    ({"environment": {"extra_allowed_hosts": ["example.org"]}}, "environment.extra_allowed_hosts"),
    ({"environment": {"env": {"HINT": "synthetic-value"}}}, "environment.env"),
    ({"environment": {"extra_docker_compose": ["/tmp/overlay.yaml"]}}, "environment.extra_docker_compose"),
    ({"environment": {"kwargs": {"vcpu": 32}}}, "environment.kwargs"),
    ({"environment": {"mounts": [{"type": "bind", "source": "/a", "target": "/b"}]}}, "environment.mounts"),
    ({"verifier": {"disable": True}}, "verifier.disable"), ({"verifier": {"override_timeout_sec": 90}}, "verifier.override_timeout_sec"),
    ({"verifier": {"env": {"KEY": "synthetic-value"}}}, "verifier.env"),
    ({"tasks": [{"path": "/tmp/replacement"}]}, "tasks"), ({"retry": {"max_retries": 1}}, "retry.max_retries"),
    ({"orchestrator": {"retry": {"max_retries": 2}}}, "orchestrator"), ({"retry": "twice"}, "must be mappings"),
    ({"extra_instructions": ["hint"]}, "extra_instructions"), ({"override_error_policy": {"AgentTimeoutError": {}}}, "override_error_policy"),
    ({"a_field_of_a_later_harbor": 1}, "a_field_of_a_later_harbor"),
])
def test_a_base_job_config_may_only_say_where_a_job_runs_and_how_it_reports(tmp_path, plan, base, named):
    path = tmp_path / "base.json"
    path.write_text(json.dumps(base))
    refusal = plan("--base-job-config", str(path), code=1)["extra"]["refusal"]
    assert refusal["stage"] == "job_config" and named in refusal["reason"] and "synthetic-value" not in refusal["reason"]
    assert not (tmp_path / "run" / "harbor_command.txt").exists()


def test_backend_choice_and_the_fields_harbor_saves_unset_survive_the_merge(tmp_path, plan):
    path = tmp_path / "base.json"
    path.write_text(json.dumps({
        "schema_version": 2, "n_samples": 1, "n_concurrent_trials": 4, "debug": False, "timeout_multiplier": 1.0,
        "agent_timeout_multiplier": None, "install_only": False, "datasets": [], "override_error_policy": {}, "user_agent": None,
        "environment": {"type": "docker", "import_path": None, "force_build": False, "delete": False, "record": False,
                        "cpu_enforcement_policy": "auto", "memory_enforcement_policy": "guarantee", "override_cpus": None, "mounts": None, "kwargs": {}, "extra_allowed_hosts": []},
        "verifier": {"disable": False, "max_timeout_sec": None, "include_logs": []},
        "retry": {"max_retries": 0, "wait_multiplier": 1.0}}))
    manifest, _ = plan("--base-job-config", str(path))
    assert manifest["extra"]["harbor_env_effective"] == "docker" and manifest["extra"]["leaderboard_valid"]


def test_the_record_and_the_job_name_one_effort_and_a_wrong_one_is_refused(tmp_path, plan, monkeypatch):
    monkeypatch.setitem(os.environ, "OUROBOROS_EFFORT_TASK", "high")
    manifest, agent = plan("--reasoning-effort", "low")
    assert (agent["kwargs"]["reasoning_effort"], manifest["model_slots"]["OUROBOROS_EFFORT_TASK"]) == ("low", "low")
    shutil.rmtree(tmp_path / "run")
    monkeypatch.setitem(os.environ, "OUROBOROS_EFFORT_TASK", "hihg")
    refusal = plan(code=1)["extra"]["refusal"]
    assert refusal["stage"] == "job_config" and "the reasoning effort must be one of none, minimal, low" in refusal["reason"]


def test_the_manifest_keeps_no_value_of_a_forwarded_variable(tmp_path, plan, monkeypatch):
    """Harbor's command was redacted, while the launcher's own argv kept the credential in the same file."""
    options = ["--agent-env", "FIRST=synthetic-one", "--verifier-env=SECOND=PWD=synthetic-two;FIRST=synthetic-one",
               "--agent-e", "THIRD=PWD=synthetic-three;FIRST=synthetic-one"]
    monkeypatch.setattr("sys.argv", ["run_tb.py"])
    manifest, _ = plan(*options)
    assert manifest["argv"][0] == "run_tb.py" and manifest["argv"][-5:] == [
        "--agent-env", "FIRST=<redacted>", "--verifier-env=SECOND=<redacted>", "--agent-e", "THIRD=<redacted>"]
    assert "synthetic-" not in json.dumps(manifest)


@pytest.fixture
def smoke_run(tmp_path, monkeypatch):
    """``run_harbor_smoke.py --execute`` with a Harbor that leaves these attempts: ``(trial, reward, exception)``, or bytes
    for a record that cannot be read, or None for one that is missing. Returns ``(exit code, index rows, manifest)``."""
    def run(*attempts, k=2, task=TASK, options=("--task", TASK), code=0, dataset=TB41):
        root = tmp_path / "smoke"
        monkeypatch.setattr(smoke, "launch_models", lambda model, light, *_args: (model, light))

        def harbor(cmd, **_options):
            job = root / cmd[cmd.index("--job-name") + 1]
            job.mkdir()
            (job / "lock.json").write_text(json.dumps({"schema_version": 3, "trials": [{"task": {"name": task}}] * k}), encoding="utf-8")
            if not code:  # an interrupted Harbor leaves no summary
                (job / "result.json").write_text(json.dumps({"n_total_trials": k, "stats": {}}), encoding="utf-8")
            for number, attempt in enumerate(attempts):
                (job / f"trial-{number}").mkdir()
                if isinstance(attempt, bytes):
                    (job / f"trial-{number}/result.json").write_bytes(attempt)
                elif attempt:
                    reward, error = attempt
                    (job / f"trial-{number}/result.json").write_text(json.dumps({
                        "task_name": task, "trial_name": f"trial-{number}", "reward_valid": reward is not None,
                        "verifier_result": None if reward is None else {"rewards": {"reward": reward}},
                        "exception_info": {"exception_type": error} if error else None}), encoding="utf-8")
            return code

        monkeypatch.setattr(smoke, "run_harbor", harbor)
        monkeypatch.setattr(smoke.sys, "argv", ["run_harbor_smoke.py", "--execute", "--allow-dirty-seed", "--dataset", dataset,
                                                "--model", MODEL, "--run-root", str(root), "-k", str(k), *options])
        returned = smoke.main()
        rows = [json.loads(line) for line in (root / "result_index.jsonl").read_text().splitlines()]
        return returned, rows, json.loads((root / "run_manifest.json").read_text())

    return run


@pytest.mark.parametrize("dataset", [TB41, TB41_CPU])
@pytest.mark.parametrize("second, code, official, hub, exit_code, said", [
    ((0.0, None), 0, 0.5, 0.5, 0, ""),
    ((None, "HealthcheckError"), 0, 0.5, 0.5, 0, ""),
    ((1.0, "AgentTimeoutError"), 0, 0.5, 1.0, 0, ""),
    (None, 0, 0.5, 0.5, 2, "1 attempts left no record"),
    (b"{", 0, 0.5, 0.5, 2, "1 an unreadable one"),
    (None, 130, 0.5, 0.5, 130, "1 attempts left no record")])
def test_a_smoke_run_of_41_keeps_every_assigned_attempt_in_the_denominator(
        smoke_run, dataset, second, code, official, hub, exit_code, said):
    """One attempt passed. The other one's error, missing or broken record used to empty the whole task's score."""
    returned, (row,), manifest = smoke_run((1.0, None), second, code=code, dataset=dataset)
    details = row["details"]
    assert (returned, details["official_reward"], details["hub_reward"]) == (exit_code, official, hub) and said in row["error"]
    assert row["instance_id"] == TASK and row["status"] == ("harness_failed" if exit_code else "harness_completed")
    assert manifest["official_result_summary"]["accuracy_pct"] == 50.0 and manifest["extra"]["exit_code"] == exit_code
    assert pathlib.Path(manifest["output_paths"]["harbor_result"]).name == ("" if code else "result.json")
    ledger = json.loads(pathlib.Path(manifest["output_paths"]["disclosure_ledger"]).read_text())
    assert (ledger["accuracy_pct"], ledger["hub_accuracy_pct"]) == (official * 100, hub * 100), "run_tb.py counts the same way"


def test_a_smoke_run_without_one_graded_attempt_is_a_failure_with_a_zero(smoke_run):
    returned, (row,), _ = smoke_run((None, "HealthcheckError"), (None, "HealthcheckError"))
    assert returned == 2 and row["details"]["official_reward"] == 0.0 and "no attempt was graded" in row["error"]


def test_a_first_n_smoke_run_names_the_tasks_that_harbor_chose(smoke_run):
    returned, rows, _ = smoke_run((1.0, None), None, options=("--n-tasks", "2"))
    assert returned == 2 and "Harbor assigned 2 attempts on 1 tasks, not 2 on each of 2" in rows[0]["error"]
    assert [(row["instance_id"], row["details"]["official_reward"]) for row in rows] == [(TASK, 0.5), ("selection-slot-2", None)]


def test_a_smoke_run_declares_the_shells_effort_to_harbor_too(tmp_path, monkeypatch, capsys):
    argv = ["run_harbor_smoke.py", "--model", MODEL, "--run-root", str(tmp_path / "smoke"), "--dry-run", "--allow-dirty-seed"]
    monkeypatch.setattr(smoke.sys, "argv", argv)
    monkeypatch.setenv("OUROBOROS_EFFORT_TASK", "Low")
    assert smoke.main() == 0
    manifest = json.loads((tmp_path / "smoke/run_manifest.json").read_text())
    assert manifest["extra"]["reasoning_effort"] == "low" and "reasoning_effort=low" in manifest["official_command"]
    monkeypatch.setenv("OUROBOROS_EFFORT_TASK", "hihg")
    with pytest.raises(SystemExit) as refused:
        smoke.main()
    assert refused.value.code == 2 and "the reasoning effort must be one of none, minimal, low" in capsys.readouterr().err


def test_a_named_21_job_cannot_silently_restart_under_the_new_default(tmp_path, plan):
    base = tmp_path / "base.json"
    base.write_text(json.dumps({"job_name": "resume-me"}))
    old_dir = (tmp_path / "run/submission/submissions/terminal-bench/2.1" /
               run_tb.submission_model_component(MODEL) / "job/resume-me")
    old_dir.mkdir(parents=True)
    (old_dir / "config.json").write_text("{}")
    manifest = plan("--base-job-config", str(base), code=1)
    assert str(old_dir) in manifest["extra"]["refusal"]["reason"]
    assert (old_dir / "config.json").read_text() == "{}"


def test_smoke_plan_passes_json_kwargs_to_harbor(tmp_path):
    cmd = smoke.harbor_command(task_names=[TASK], model=MODEL, run_root=tmp_path, options={"reasoning_effort": "low"})
    assert cmd[cmd.index("--dataset") + 1] == TB41
    assert cmd[cmd.index("--model") + 1] == "openai/gpt-6-luna"
    assert not any("multiplier" in flag for flag in cmd)
    kw = dict(cmd[i + 1].split("=", 1) for i, flag in enumerate(cmd) if flag == "--agent-kwarg")
    assert kw["reasoning_effort"] == "low" and kw["dataset"] == TB41
    assert {key: json.loads(kw[key]) for key in agent_options(TB41)} == agent_options(TB41)


def test_smoke_records_the_published_cpu_name_when_given_the_release_note_alias(tmp_path, monkeypatch):
    root = tmp_path / "smoke"
    monkeypatch.setattr(smoke.sys, "argv", ["run_harbor_smoke.py", "--model", MODEL,
        "--dataset", "terminal-bench/terminal-bench-cpu@4.1.0", "--run-root", str(root),
        "--dry-run", "--allow-dirty-seed", "--reasoning-effort", "low", "--model-price", PRICE])
    assert smoke.main() == 0
    manifest = json.loads((root / "run_manifest.json").read_text())
    command = manifest["official_command"]
    assert manifest["dataset"] == command[command.index("--dataset") + 1] == TB41_CPU
    assert "reasoning_effort=low" in command and manifest["extra"]["reasoning_effort"] == "low"
    assert json.loads((root / "result_index.jsonl").read_text().splitlines()[0])["details"]["reasoning_effort"] == "low"
    settings, = [item.split("=", 1)[1] for item in command if item.startswith("server_settings=")]
    assert json.loads(settings) == {"OUROBOROS_MANUAL_PRICING": TABLE}


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="POSIX sessions")
@pytest.mark.parametrize("numbers, interrupt", [
    ([signal.SIGINT], "default_int_handler"), ([signal.SIGTERM, signal.SIGINT], "default_int_handler"),
    ([signal.SIGTERM], "SIG_IGN"), ([signal.SIGINT], "SIG_IGN")])
def test_a_stopped_launcher_gives_harbor_one_interrupt_and_the_time_to_stop_its_containers(tmp_path, numbers, interrupt):
    """A Harbor killed by its launcher left a container whose agent went on working. A second interrupt would break the
    cleaning up, so Harbor must not hear of one from the terminal as well: that signals the launcher's whole group. A
    script's background job ignores INT, and a Harbor that inherited this could not be stopped."""
    harbor, heard = tmp_path / "harbor.py", tmp_path / "heard"
    harbor.write_text("import pathlib, signal, sys, time\nheard = []\n"
                      "if signal.getsignal(signal.SIGINT) is signal.default_int_handler:\n"
                      "    signal.signal(signal.SIGINT, lambda *_: heard.append('INT'))\n"
                      "signal.signal(signal.SIGTERM, lambda *_: heard.append('TERM'))\n"
                      "print('up', flush=True)\nend = time.monotonic() + 20\n"
                      "while not heard and time.monotonic() < end:\n    time.sleep(0.05)\ntime.sleep(1.5)\n"
                      "pathlib.Path(sys.argv[1]).write_text(' '.join(heard))\nsys.exit(130)\n", encoding="utf-8")
    launcher = (f"import signal, sys\nsignal.signal(signal.SIGINT, signal.{interrupt})\n"  # whatever this test run inherited
                "from devtools.benchmarks.terminal_bench.run_harbor_smoke import run_harbor\n"
                "print('harbor ended with', run_harbor(sys.argv[1:]))")
    process = subprocess.Popen([sys.executable, "-c", launcher, sys.executable, str(harbor), str(heard)], text=True,
                               cwd=pathlib.Path(__file__).resolve().parents[3], start_new_session=True,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        assert process.stdout.readline() == "up\n"
        for number in numbers:
            os.killpg(process.pid, number)  # this test's own session
            time.sleep(0.7)
        out, err = process.communicate(timeout=60)
    finally:
        process.kill()
    assert heard.read_text() == "INT" and out.split("\n") == ["", "harbor ended with 130", ""] and err.count("waiting for Harbor") == 1


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="POSIX sessions")
def test_a_stop_while_harbor_starts_is_not_lost(monkeypatch):
    start = subprocess.Popen

    def interrupted(cmd, **options):
        signal.raise_signal(signal.SIGTERM)
        return start(cmd, **options)

    monkeypatch.setattr(smoke.subprocess, "Popen", interrupted)
    inherited = signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        assert smoke.run_harbor([sys.executable, "-c", "import time; time.sleep(30)"]) == -signal.SIGINT
    finally:
        signal.signal(signal.SIGTERM, inherited)


@pytest.mark.skipif(not hasattr(os, "setsid"), reason="POSIX sessions")
def test_a_launcher_told_to_ignore_a_closed_terminal_goes_on(tmp_path):
    """``nohup`` says it by ignoring the signal; only then may a run outlive its terminal."""
    seen = ("import signal, sys\nfrom devtools.benchmarks.terminal_bench.run_harbor_smoke import run_harbor\n"
            "signal.signal(signal.SIGHUP, signal.SIG_IGN if sys.argv[1] == 'nohup' else signal.SIG_DFL)\n"
            "print(run_harbor([sys.executable, '-c', 'import os, signal, time; os.kill(os.getppid(), signal.SIGHUP); time.sleep(2)']))")
    for how, code in (("nohup", "0"), ("terminal", str(-signal.SIGINT))):
        done = subprocess.run([sys.executable, "-c", seen, how], cwd=pathlib.Path(__file__).resolve().parents[3], timeout=60,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        assert done.stdout.strip() == code, (how, done.stdout, done.stderr)


@pytest.mark.skipif(not hasattr(os, "openpty") or not hasattr(os, "setsid"), reason="POSIX terminals")
@pytest.mark.parametrize("channel, first, then", [
    ("openpty", None, "SIGHUP"), ("openpty", "SIGTERM", "SIGHUP"), ("pipe", None, "SIGINT")])
def test_an_output_that_is_gone_does_not_cost_the_record(tmp_path, channel, first, then):
    """Every print to a closed terminal, or to a ``tee`` that the same Ctrl-C has ended, fails from then on, and the launcher
    still has to write down the trials there are, also when the terminal goes while Harbor is stopping already."""
    code = ("import pathlib, signal, sys\nfrom devtools.benchmarks.terminal_bench.run_harbor_smoke import run_harbor\n"
            "signal.signal(signal.SIGHUP, signal.SIG_DFL)\n"
            "harbor = 'import signal, sys, time; signal.signal(signal.SIGINT, lambda *_: (time.sleep(2), sys.exit(130))); print(\"up\", flush=True); time.sleep(30)'\n"
            "code = run_harbor([sys.executable, '-c', harbor])\nprint('a summary', flush=True)\n"
            "pathlib.Path(sys.argv[1]).write_text(str(code))\n")
    terminal, line = getattr(os, channel)()
    process = subprocess.Popen([sys.executable, "-c", code, str(tmp_path / "record")], stdout=line, stderr=line, start_new_session=True,
                               cwd=pathlib.Path(__file__).resolve().parents[3])
    try:
        os.close(line)
        said = b""
        while not said.endswith(b"\n"):  # without a buffer the line arrives in two parts, and the second must not meet a closed end
            said += os.read(terminal, 100)
        assert said.startswith(b"up")
        if first:
            process.send_signal(getattr(signal, first))
            said = b""
            while b"waiting for Harbor" not in said:
                said += os.read(terminal, 200)
        os.close(terminal)
        process.send_signal(getattr(signal, then))
        assert process.wait(60) == 0 and (tmp_path / "record").read_text() == "130"
    finally:
        process.kill()
