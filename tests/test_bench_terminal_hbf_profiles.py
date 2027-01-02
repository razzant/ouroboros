"""Terminal-Bench and harness-bench-fast run on named settings and report what their server served.

Offline: loopback stubs, a stand-in harness and a stand-in CLI. No model, dataset, container or real server is started.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from devtools.benchmarks.common import run_profile as rp
from devtools.benchmarks.common import server_runner
from devtools.benchmarks.common.model_slots import review_pool_projection, single_model_subagents_setting
from devtools.benchmarks.harness_bench_fast import ouroboros_cli_wrapper as wrapper
from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf
from devtools.benchmarks.harbor_agent import container_profile
from devtools.benchmarks.terminal_bench import run_harbor_smoke, run_tb
from devtools.benchmarks.terminal_bench.harbor_installed_agent import OuroborosTerminalBenchAgent
from ouroboros.gateway.owner_authorship import in_force
from ouroboros.provider_models import ALL_PROVIDER_CREDENTIAL_KEYS
from ouroboros.safety_config import supervisor_levels
from ouroboros.server_process import record_service_binding
from tests._benchmark_servers import MODEL, OwnServer, _serving, stub_server

TASK_ID = "0123456789abcdef"
# Records how it was called and leaves the task's record in the named file, as the CLI does.
STAND_IN_CLI = f'''#!{sys.executable}
import json, os, pathlib, sys
argv = sys.argv[1:]
value = lambda flag: argv[argv.index(flag) + 1]
with open(os.environ["STAND_IN_CALLS"], "a") as fh:
    fh.write(json.dumps({{"url": value("--url"), "at": argv.index("run"), "prompt": pathlib.Path(value("--prompt-file")).read_text(),
                         "no_proxy": os.environ.get("no_proxy", "").split(","),
                         "env": {{k: v for k, v in os.environ.items() if k.startswith("OUROBOROS_")}}}}) + "\\n")
pathlib.Path(value("--result-json-out")).write_text(json.dumps({{
    "task_id": "{TASK_ID}", "status": "completed", "model_execution": {{"used_model": "{MODEL}"}}}}))
'''
# `uv run python -m harness_bench run-cli`: the configured command, once per task, from that task's folder.
STAND_IN_HARNESS = f'''#!{sys.executable}
import json, pathlib, shlex, subprocess, sys
argv = sys.argv[1:]
tasks = [argv[i + 1] for i, word in enumerate(argv) if word == "--task"]
output = pathlib.Path(argv[argv.index("--json-output") + 1])
results = []
for task in tasks:
    folder = output.parent / "workspaces" / f"hb_cli_{{task}}_x"
    folder.mkdir(parents=True)
    done = subprocess.run([*shlex.split(argv[argv.index("--cli-command") + 1]), "solve " + task], cwd=folder)
    results.append({{"task_id": task, "passed": done.returncode == 0}})
output.write_text(json.dumps({{"results": results}}))
'''


@pytest.fixture
def own_server(monkeypatch):
    monkeypatch.setattr(OwnServer, "started", [])
    monkeypatch.setattr(OwnServer, "served", {})
    monkeypatch.setattr(server_runner, "IsolatedServer", OwnServer)
    monkeypatch.setattr(rp, "clone_checkout", lambda _repo, clone: clone.mkdir(parents=True) or 0)
    return OwnServer


@pytest.fixture
def decoy(monkeypatch):
    """Another installation's server and choices, which the caller's shell happens to name."""
    with stub_server(_serving(rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "decoy")})[0])) as (address, seen):
        monkeypatch.setenv("OUROBOROS_URL", address)
        monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "7")
        yield seen
    assert seen == [], "the shell's server is not this run's"


class Bench:
    def __init__(self, root: pathlib.Path, monkeypatch) -> None:
        self.root, self.monkeypatch, self.calls_file = root, monkeypatch, root / "calls.jsonl"
        self.out, self.bin = root / "run", root / "bin"
        for folder in (root / "bench", self.bin):
            folder.mkdir()
        for name, text in (("uv", STAND_IN_HARNESS), ("ouroboros", STAND_IN_CLI)):
            (self.bin / name).write_text(text, encoding="utf-8")
            (self.bin / name).chmod(0o755)
        if os.name == "nt":  # Windows uses neither shebangs nor PATH changes in a subprocess's env to find uv.
            build = hbf._harness_command
            monkeypatch.setattr(hbf, "_harness_command", lambda **kw: [sys.executable, str(self.bin / "uv"), *build(**kw)[1:]])
            (self.bin / "ouroboros.cmd").write_text('@"%s" "%%~dp0ouroboros" %%*\n' % sys.executable, encoding="utf-8")
        monkeypatch.setenv("PATH", os.pathsep.join([str(self.bin), os.environ["PATH"]]))
        monkeypatch.setenv("OUROBOROS_BIN", str(self.bin / ("ouroboros.cmd" if os.name == "nt" else "ouroboros")))
        monkeypatch.setenv("STAND_IN_CALLS", str(self.calls_file))
        monkeypatch.chdir(root)

    def settings(self, name: str = "profile.json", **values) -> str:
        (self.root / name).write_text(json.dumps(values), encoding="utf-8")
        return name

    def run(self, *flags: str, tasks: tuple[str, ...] = ("one",)) -> dict:
        self.monkeypatch.setattr(sys, "argv", [
            "hbf", "--allow-dirty-seed", "--bench-root", str(self.root / "bench"), "--run-root", str(self.out),
            "--model", MODEL, *(word for task in tasks for word in ("--task", task)), *flags])
        earlier = set(self.out.glob("attempt_*"))
        code = hbf.main()
        # A root that already existed is left as it is: such a launch answers from a folder of its own.
        [folder] = set(self.out.glob("attempt_*")) - earlier or {self.out}
        text = (folder / "run_manifest.json").read_text(encoding="utf-8")
        return {"code": code, "text": text, "folder": folder, "manifest": json.loads(text), "extra": json.loads(text)["extra"],
                "calls": self.calls(),
                "summaries": [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("per_task_logs/*/summary.json"))],
                "ledger": self.lines(folder / "result_index.jsonl")}

    def calls(self) -> list[dict]:
        return self.lines(self.calls_file)

    @staticmethod
    def lines(path: pathlib.Path) -> list[dict]:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()] if path.is_file() else []


@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


# --------------------------------------------------------------------------- #
# harness-bench-fast
# --------------------------------------------------------------------------- #

def test_hbf_tasks_share_one_server_of_the_runs_own_and_the_report_is_what_it_served(bench, decoy, own_server):
    bench.monkeypatch.setenv("no_proxy", "127.0.0.10")
    profile = bench.settings(OUROBOROS_MAX_ROUNDS=100, OPENROUTER_API_KEY="synthetic-key", GITHUB_TOKEN="synthetic-token")
    ran = bench.run("--settings-path", profile, "--data-dir", "data", tasks=("one", "two"))
    [server] = own_server.started
    assert (ran["code"], server.stopped, server.strict) == (0, 1, True)
    assert server.data_root == (bench.root / "data").resolve()
    assert server.document["OPENROUTER_API_KEY"] == "synthetic-key" and "GITHUB_TOKEN" not in server.document
    assert [(call["url"], call["prompt"]) for call in ran["calls"]] == [
        (server.base_url, "solve one"), (server.base_url, "solve two")]
    for call in ran["calls"]:
        assert call["at"] == 2, "the address is a global flag, before the command"
        assert call["env"]["OUROBOROS_DATA_DIR"] == str(server.data_root)
        assert "127.0.0.1" in call["no_proxy"]
        assert not {"OUROBOROS_URL", "OUROBOROS_MAX_ROUNDS", "OUROBOROS_SETTINGS_PATH"} & call["env"].keys()
    extra = ran["extra"]
    assert extra["server_observation"]["settings"]["OUROBOROS_MAX_ROUNDS"] == 100
    assert extra["server_observation"]["settings"]["OUROBOROS_RUNTIME_MODE"] == "pro"
    assert extra["server_observation"]["serves_expected_data_root"] is True
    assert extra["settings_source"]["deviations"]["OUROBOROS_MAX_ROUNDS"]["reason"] == "named by --settings-path"
    assert extra["settings_source"]["withheld_from_profile"] == ["GITHUB_TOKEN"]
    assert extra["server_observation_at_end"] == {
        "available": True, "mismatches": [], "changed": [], "running_context_mode": "low"}
    assert (extra["own_server"]["data_root"], extra["server_stop_unconfirmed"], extra["outcome"]) == ("new", 0, "completed")
    assert extra["task_receipts"] == {"summaries": 2, "available": 2, "used_models": {"vendor/model-1": 2},
                                      "used_model_is_the_pinned_one": {"true": 2}, "provider_failures": {},
                                      "provider_outcome_unknown": 2}
    assert ran["manifest"]["harness"]["profile_evidence"] == "server_observation"
    assert [summary["server_observation"]["settings"]["OUROBOROS_MODEL"] for summary in ran["summaries"]] == ["vendor/model-1"] * 2
    assert "synthetic-" not in ran["text"] + json.dumps(ran["summaries"]), "no published record names a credential"


def test_hbf_an_unnamed_settings_file_lends_its_connection_and_not_its_choices(bench, decoy, own_server):
    (bench.root / "installation").mkdir()
    home = bench.settings("installation/settings.json", OUROBOROS_MAX_ROUNDS=3, OUROBOROS_MODEL="other/model", OPENROUTER_API_KEY="synthetic-key")
    bench.monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", home)
    assert wrapper.main(["--model", MODEL, "--log-root", str(bench.out), "--", "solve"]) == 0
    [server] = own_server.started
    assert server.document["OPENROUTER_API_KEY"] == "synthetic-key"
    assert (server.document["OUROBOROS_MODEL"], rp.expected_view(server.document)["OUROBOROS_MAX_ROUNDS"]) == (
        MODEL, rp.expected_view(rp.fresh_settings({})[0])["OUROBOROS_MAX_ROUNDS"])
    assert bench.out in server.data_root.parents, "the default data root is new and inside this run"


@pytest.mark.parametrize("saved, ambient, delivery", [("packet", "", "packet"), ("", "packet", "native"), (None, "packet", "packet"),
                                                      (None, "", "native")])
def test_hbf_packet_delivery_is_only_a_named_historical_choice(tmp_path, saved, ambient, delivery):
    settings = {} if saved is None else {"OUROBOROS_SUBAGENTS": single_model_subagents_setting(MODEL, review_delivery=saved)}
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(settings), encoding="utf-8")
    profile = wrapper.compile_profile(MODEL, path, named=True, environ={
        "OUROBOROS_SUBAGENTS": single_model_subagents_setting(MODEL, review_delivery=ambient)})
    served = rp.expected_view(profile["document"])["OUROBOROS_SUBAGENTS"]
    assert [seat["delivery"] for seat in review_pool_projection(served)] == [delivery]
    assert profile["actor"]["review_pool"] == review_pool_projection(served)


def test_hbf_accepts_named_vision_in_the_measured_models_legacy_spelling(bench):
    typed, actual = "openai/gpt-synthetic", "openai::gpt-synthetic"
    path = bench.settings(OUROBOROS_MODEL=typed, OUROBOROS_MODEL_VISION=typed, OPENAI_API_KEY="fake-direct")
    assembled = wrapper.compile_profile("", bench.root / path, named=True, environ={})
    assert assembled["model"] == assembled["document"]["OUROBOROS_MODEL_VISION"] == actual


def test_hbf_own_start_does_not_restart_another_benchmarks_data(bench, own_server):
    root = bench.root / "previous-data"
    rp.claim_data_root(root)
    marker = root / "old-run"
    marker.write_text("keep me", encoding="utf-8")
    ran = bench.run("--data-dir", str(root))
    assert (ran["code"], own_server.started, ran["calls"]) == (1, [], [])
    assert marker.read_text(encoding="utf-8") == "keep me"


def test_terminal_rejects_connection_rows_before_harbor_can_save_them(capsys):
    with pytest.raises(SystemExit):
        run_tb._build_arg_parser().parse_args(["--agent-env", "OUROBOROS_CONNECTIONS=fixture-secret"])
    error = capsys.readouterr().err
    assert "Omit OUROBOROS_CONNECTIONS" in error and "fixture-secret" not in error


@pytest.mark.parametrize("named_file", [False, True])
def test_terminal_named_rows_never_enter_the_container_or_change_the_model(tmp_path, monkeypatch, named_file):
    path = tmp_path / "settings.json"
    raw = {"OPENAI_API_KEY": "fixture-direct", "OPENROUTER_API_KEY": "fixture-off", "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "default", "enabled": False},
        {"kind": "openrouter", "name": "work", "api_key": "fixture-hidden"}]}
    path.write_text(json.dumps(raw))
    environ = {container_profile.SECRET_OPT_IN: "1"}
    monkeypatch.setattr(os, "environ", environ)
    settings = container_profile.lent_settings(raw, named=named_file)
    assert "OUROBOROS_CONNECTIONS" not in settings and "OPENROUTER_API_KEY" not in settings
    main, light = container_profile.launch_models("openai/model", "", settings, environ, {})
    assert main == light == "openai::model"
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=path, host_settings_named=named_file,
                                        ouroboros_model=main)
    env = agent._container_env()
    assert {key: env[key] for key in container_profile.SECRET_KEYS & env.keys()} == {"OPENAI_API_KEY": "fixture-direct"}
    assert "OUROBOROS_CONNECTIONS" not in env and "fixture-hidden" not in str(env)
    assert container_profile.launch_models("openai@default::model", "", settings, environ, {})[0] == "openai@default::model"
    route = "openrouter@work::model"
    for primary, secondary in ((route, ""), (main, route)):
        with pytest.raises(ValueError, match="cannot forward named connections"):
            container_profile.launch_models(primary, secondary, settings, environ, {})
    agent._extra_env = {"OUROBOROS_SUBAGENTS": single_model_subagents_setting(main, review_models=[route])}
    with pytest.raises(ValueError, match="cannot forward named connections"):
        agent._container_env()


def test_container_never_combines_agent_env_key_with_the_hosts_region(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "1")
    monkeypatch.delenv("MINIMAX_REGION", raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY", raising=False)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"MINIMAX_REGION": "cn"}), encoding="utf-8")
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=path)
    agent._extra_env = {"MINIMAX_API_KEY": "synthetic-agent-key", "TOTAL_BUDGET": "2"}
    env = agent._container_env()
    assert not ({"MINIMAX_API_KEY", "MINIMAX_REGION"} <= env.keys())
    assert env["TOTAL_BUDGET"] == "2"
    agent._extra_env = {"ZAI_PLAN": "coding", "ZAI_API_KEY": "synthetic-zai-key"}
    env = agent._container_env()
    assert env["ZAI_PLAN"] == "coding" and env["ZAI_API_KEY"] == "synthetic-zai-key"
    assert container_profile.settings_source(env, {})["connection_settings"].count("ZAI_PLAN") == 1


def test_container_partial_agent_env_credentials_cannot_escape_the_opt_in(tmp_path, monkeypatch):
    monkeypatch.setenv("OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS", "0")
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=tmp_path / "absent.json")
    agent._extra_env = {"OPENAI_API_KEY": "synthetic-agent-key"}
    assert "OPENAI_API_KEY" not in agent._container_env()


@pytest.mark.parametrize("opt_in", [False, True])
def test_container_forwards_independent_provider_options_and_reports_withheld_names(tmp_path, monkeypatch, capsys, opt_in):
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1" if opt_in else "0")
    monkeypatch.delenv("AIMLAPI_API_KEY", raising=False)
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=tmp_path / "absent.json")
    options = {"OPENAI_API_SURFACE": "responses", "OPENAI_COMPATIBLE_CONTINUE_UNCONFIRMED": "fixture-consent",
               "OPENAI_COMPATIBLE_OLLAMA_KEEP_ALIVE": "15m"}
    agent._extra_env = {**options, "AIMLAPI_API_KEY": "fixture-credential", "OUROBOROS_CONNECTIONS": "fixture-rows"}
    env = agent._container_env()
    assert all(env.get(key) == value for key, value in options.items())
    assert ("AIMLAPI_API_KEY" in env) == opt_in and "OUROBOROS_CONNECTIONS" not in env
    lines = capsys.readouterr().err.splitlines()
    assert sum("OUROBOROS_CONNECTIONS" in line and "named" in line for line in lines) == 1
    assert sum("AIMLAPI_API_KEY" in line and "opt-in" in line for line in lines) == int(not opt_in)
    assert not any("fixture-" in line for line in lines)


@pytest.mark.parametrize("source", ["environment", "agent"])
def test_container_keeps_explicit_blank_overrides_of_a_file_key(tmp_path, monkeypatch, source):
    key = "AIMLAPI_API_KEY"
    sources = ({key: ""}, {}) if source == "environment" else ({}, {key: ""})
    forwarded = container_profile.forwarded_connection_settings({key: "fixture", container_profile.SECRET_OPT_IN: "1"},
                                                                *sources)
    assert forwarded[key] == ("", 1 if source == "environment" else 0)
    for secret in container_profile.SECRET_KEYS:
        monkeypatch.delenv(secret, raising=False)
    monkeypatch.setenv(key, sources[0].get(key, "also-overridden"))
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "0")
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({key: "fixture"}), encoding="utf-8")
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=path)
    agent._extra_env = sources[1]
    agent._enforce_container_secret_policy(agent._container_env())


def test_container_does_not_give_a_gateway_key_to_the_builtin_openrouter_route(tmp_path, monkeypatch):
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    monkeypatch.delenv("OPENROUTER_BASE_URL", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    path = tmp_path / "profile.json"
    path.write_text(json.dumps({"OPENROUTER_BASE_URL": "https://fixture.invalid/v1", "OPENROUTER_API_KEY": "fake"}),
                    encoding="utf-8")
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=path)
    assert "OPENROUTER_API_KEY" not in agent._container_env()


def test_terminal_audit_detects_provider_search_sources_in_events(tmp_path):
    from devtools.benchmarks.terminal_bench.tb_trial_audit import audit_trial_online_lookup

    logs = tmp_path / "fixture" / "agent" / "ouroboros-data" / "logs"
    logs.mkdir(parents=True)
    (logs / "events.jsonl").write_text(json.dumps({"type": "llm_call", "web_search_sources": [
        {"url": "https://tbench.ai/synthetic"}]}) + "\n", encoding="utf-8")
    [hit] = audit_trial_online_lookup(tmp_path, "fixture")
    assert (hit["rule"], hit["source"]) == ("tbench_portal", "events.jsonl:web_search_sources")


def test_container_network_preflight_probes_the_configured_legacy_openai_endpoint(tmp_path):
    class NetworkStub:
        async def exec(self, *, command, timeout_sec):
            assert "https://fixture.invalid/v1/models" in command
            assert "api.openai.com" not in command and "synthetic-key" not in command
            return SimpleNamespace(stdout="ok", stderr="", return_code=0)

    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=tmp_path / "absent.json")
    asyncio.run(agent._network_preflight(NetworkStub(), {
        "OPENAI_API_KEY": "synthetic-key", "OPENAI_BASE_URL": "https://fixture.invalid/v1"}))


def test_container_credit_preflight_uses_only_the_selected_key_and_never_sends_gateway_keys(tmp_path, monkeypatch):
    from devtools.benchmarks.harbor_agent import container_env as adapter

    monkeypatch.setenv("OPENROUTER_API_KEY", "synthetic-ambient")
    queried = []
    monkeypatch.setattr(adapter, "openrouter_key_remaining", lambda key: queried.append(key) or 6.0)
    agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path, host_settings_path=tmp_path / "absent.json")
    agent._openrouter_credit_preflight({})
    agent._openrouter_credit_preflight({"OPENROUTER_API_KEY": "synthetic-gateway", "OPENROUTER_BASE_URL": "https://fixture.invalid/v1"})
    agent._openrouter_credit_preflight({"OPENROUTER_API_KEY": "synthetic-selected"})
    assert queried == ["synthetic-selected"]


def test_terminal_disclosure_keeps_unreadable_and_missing_trials_in_the_denominator(tmp_path):
    from devtools.benchmarks.terminal_bench.tb_trial_audit import write_disclosure_ledger

    good = {"task_name": "one", "verifier_result": {"rewards": {"reward": 1}}}
    ledger = write_disclosure_ledger(
        job_dir=tmp_path, out_path=tmp_path / "ledger.json", run_meta={"assigned_tasks": ["one", "two"], "k": 2},
        parse_trial_payload=lambda raw: good if raw == b"good" else None,
        results=[("one__first", b"good"), ("one__bad", b"bad")])
    assert ledger["n_trials"] == 4 and ledger["n_readable_trials"] == 1
    assert ledger["unreadable_trials"] == ["one__bad"]
    assert ledger["per_task_pass_rate"] == {"one": 0.5, "two": 0.0}


def test_terminal_disclosure_reads_the_job_lock_not_just_the_completed_trials(tmp_path):
    job = tmp_path / "job"
    received = job / "one__finished"
    received.mkdir(parents=True)
    (received / "result.json").write_text(json.dumps({"task_name": "one", "verifier_result": {"rewards": {"reward": 1}}}),
                                         encoding="utf-8")
    (job / "lock.json").write_text(json.dumps({"schema_version": 1, "trials": [
        {"task": {"name": name}} for name in ("one", "one", "two", "two")]}), encoding="utf-8")
    ledger = run_tb.write_disclosure_ledger(job_dir=job, out_path=tmp_path / "ledger.json", run_meta={})
    assert ledger["reward_distribution"] == {"1.0": 1, "null": 3}
    assert ledger["missing_trial_count"] == 3 and ledger["per_task_pass_rate"] == {"one": 0.5, "two": 0.0}


def test_terminal_jobs_root_disclosure_excludes_a_sibling_but_keeps_unfinished_trials(tmp_path):
    for name, payload in {
        "one__done": '{"task_name":"one","verifier_result":{"rewards":{"reward":1}}}',
        "one__bad": "{",
        "sibling-job": '{"stats":{"evals":{}}}',
    }.items():
        folder = tmp_path / name
        folder.mkdir()
        (folder / "result.json").write_text(payload, encoding="utf-8")
    (tmp_path / "one__missing" / "agent").mkdir(parents=True)
    ledger = run_tb.write_disclosure_ledger(
        job_dir=tmp_path, out_path=tmp_path / "ledger.json", run_meta={"assigned_tasks": ["one"], "k": 3})
    assert ledger["n_trials"] == 3 and ledger["n_readable_trials"] == 1
    assert ledger["unreadable_trials"] == ["one__bad"]
    assert ledger["missing_trial_count"] == 1 and ledger["per_task_pass_rate"] == {"one": 1 / 3}


def test_hbf_an_attached_server_is_only_read_and_one_on_another_model_gets_no_task(bench, decoy, own_server):
    document = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")})[0]
    with stub_server(_serving(document)) as (address, seen):
        ran = bench.run("--url", address)
    assert (ran["code"], [call["url"] for call in ran["calls"]]) == (0, [address])
    assert set(seen) == {"/api/health", "/api/state", "/api/settings"}, "an attached server is only read"
    assert ran["extra"]["server_observation"]["server"] == "attached" and own_server.started == []
    assert ran["extra"]["settings_source"] == {"source": "attached_server", "compared": ["OUROBOROS_MODEL"], "not_compared": []}
    assert (ran["manifest"]["model_slots"], ran["manifest"]["provider_credentials"]["reason"]) == ({}, "attached_server")

    bench.calls_file.unlink()
    with stub_server(_serving({**document, "OUROBOROS_MODEL": "openrouter::vendor/other"})) as (address, _seen):
        ran = bench.run("--url", address, tasks=("one", "two"))
    assert (ran["code"], ran["calls"], ran["extra"]["refusal"]["stage"]) == (1, [], "server")
    assert ran["extra"]["server_observation"]["refuse"] == ["OUROBOROS_MODEL"]
    # The earlier run's results stay on disk and are not this run's.
    assert [(row["instance_id"], row["status"], row["reason_code"]) for row in ran["ledger"]] == [
        ("one", "not_attempted", "server_not_usable"), ("two", "not_attempted", "server_not_usable")]


@pytest.mark.parametrize("profile, flags, stage, says", [
    ({"OUROBOROS_MODEL": "other/model"}, (), "fixed_model_actor", "settings conflict with --model"),
    ({}, ("--settings-path", "missing.json"), "fixed_model_actor", "names no file"),
    ({}, ("--model", "claudexor::codex=gpt-synthetic"), "fixed_model_actor", "--url"),
    ({}, ("--data-dir", "lived-in"), "server", "no benchmark created it"),
])
def test_hbf_a_request_the_run_cannot_honour_starts_no_server_and_sends_no_task(bench, decoy, own_server, profile, flags, stage, says):
    (bench.root / "lived-in").mkdir()
    (bench.root / "lived-in" / "notes.txt").write_text("mine", encoding="utf-8")
    ran = bench.run("--settings-path", bench.settings(**profile), *flags)
    assert (ran["code"], own_server.started, ran["calls"]) == (1, [], [])
    assert ran["extra"]["outcome"] == "refused" and ran["extra"]["refusal"]["stage"] == stage
    assert says in ran["extra"]["refusal"]["reason"]
    assert [p.name for p in (bench.root / "lived-in").iterdir()] == ["notes.txt"]


def test_hbf_preview_and_failed_retry_do_not_read_a_prior_success(bench, own_server, monkeypatch):
    bench.out.mkdir()
    previous = bench.out / "results.json"
    saved = json.dumps({"results": [{"task_id": "one", "passed": True}]})
    previous.write_text(saved, encoding="utf-8")
    preview = bench.run("--dry-run")
    original = subprocess.run

    def fail_harness(cmd, **kwargs):
        if "--json-output" in cmd:
            assert not pathlib.Path(cmd[cmd.index("--json-output") + 1]).exists()
            return subprocess.CompletedProcess(cmd, 7)
        return original(cmd, **kwargs)

    monkeypatch.setattr(hbf.subprocess, "run", fail_harness)
    retry = bench.run()
    assert (preview["code"], retry["code"]) == (0, 7)
    for run in (preview, retry):
        [row] = run["ledger"]
        assert row["reason_code"] == "missing_result"
        assert pathlib.Path(run["manifest"]["output_paths"]["results_json"]) != previous
    assert previous.read_text(encoding="utf-8") == saved


def test_hbf_a_server_that_serves_other_settings_is_refused_and_stopped(bench, decoy, own_server):
    own_server.served = {"OUROBOROS_MAX_ROUNDS": 5}
    ran = bench.run()
    assert (ran["code"], ran["calls"], own_server.started[0].stopped) == (1, [], 1)
    assert ran["extra"]["server_observation"]["refuse"] == ["OUROBOROS_MAX_ROUNDS"]


def test_hbf_failed_discovery_never_dispatches_an_unspecified_task_set(bench, own_server, monkeypatch):
    original = subprocess.run

    def fail_listing(cmd, **kwargs):
        if cmd[:5] == ["uv", "run", "python", "-m", "harness_bench"]:
            assert cmd[-1] == "list"
            return subprocess.CompletedProcess(cmd, 7, stdout="task_one partial listing", stderr="failed")
        return original(cmd, **kwargs)

    monkeypatch.setattr(hbf.subprocess, "run", fail_listing)
    ran = bench.run(tasks=())
    assert (ran["code"], ran["calls"], own_server.started) == (2, [], [])
    assert ran["extra"]["refusal"]["reason"] == "assigned_ids_unavailable"


def test_hbf_provider_outcome_comes_from_task_receipts_not_failed_grades(tmp_path):
    logs = set()
    for n, outcome in enumerate(("llm_api_error", "", "unknown")):
        path = tmp_path / f"{n}.json"
        path.write_text(json.dumps({"task_receipt": {"available": True, "provider_failure": outcome}}))
        logs.add(path)
    counted = hbf._task_receipts(logs)
    assert counted["provider_failures"] == {"llm_api_error": 1}
    assert counted["provider_outcome_unknown"] == 1
    results, ledger = tmp_path / "results.json", tmp_path / "ledger.jsonl"
    results.write_text(json.dumps({"results": [{"task_id": "one", "passed": False}]}))
    hbf._write_ledger_from_results(result_json=results, ledger_output=ledger, requested_task_ids=["one", "two"])
    failed, missing = (json.loads(line) for line in ledger.read_text().splitlines())
    assert failed["reason_code"] == "harness_reported_failure" and failed["official_eval_status"] == "unreported"
    assert missing["instance_id"] == "two" and missing["reason_code"] == "missing_result"


def test_hbf_ledger_binds_runner_rows_by_attempt_and_caps_the_score(tmp_path):
    results, ledger = tmp_path / "results.json", tmp_path / "ledger.jsonl"
    results.write_text(json.dumps({"results": [
        {"task_id": "one", "attempt": 3, "passed": True},
        {"task_id": "one", "attempt": 2, "passed": True},
        {"task_id": "one", "attempt": 1, "passed": False},
        {"task_id": "one", "attempt": 1, "passed": True},
        {"task_id": "two", "passed": True},
        {"task_id": "other", "attempt": 1, "passed": True},
    ]}), encoding="utf-8")
    ignored = hbf._write_ledger_from_results(
        result_json=results, ledger_output=ledger, requested_task_ids=["one", "two"], attempts=2)
    rows = Bench.lines(ledger)
    assert [(r["instance_id"], r["details"]["attempt"], r["reason_code"]) for r in rows] == [
        ("one", 1, "conflicting_results"), ("one", 2, "passed"),
        ("two", 1, "missing_result"), ("two", 2, "missing_result")]
    assert ignored == {"unassigned_task_ids": ["other"], "repeated_task_ids": ["one"],
                       "unassigned_attempt_task_ids": ["one", "two"]}
    hbf._write_ledger_from_results(result_json=results, ledger_output=ledger, requested_task_ids=["one"])
    assert [r["reason_code"] for r in Bench.lines(ledger)] == ["conflicting_results"]


def test_hbf_preview_lists_every_assigned_attempt(bench):
    ran = bench.run("--dry-run", "--attempts", "3", tasks=("one", "two"))
    assert ran["code"] == 0 and ran["calls"] == []
    assert ran["manifest"]["requested_count"] == len(ran["ledger"]) == 6
    assert all(row["status"] == "not_attempted" for row in ran["ledger"])


def test_hbf_the_wrapper_alone_starts_its_own_server_and_never_assumes_an_address(bench, decoy, own_server, capsys):
    workspace = bench.root / "hb_cli_one_x"
    workspace.mkdir()
    bench.monkeypatch.chdir(workspace)
    assert wrapper.main(["--model", MODEL, "--log-root", str(bench.root / "logs"), "--", "solve"]) == 0
    [server], [call] = own_server.started, bench.calls()
    assert (call["url"], server.stopped) == (server.base_url, 1)
    [summary] = [json.loads(p.read_text(encoding="utf-8")) for p in (bench.root / "logs").glob("*/summary.json")]
    assert (summary["server_started_by"], summary["task_id_guess"], summary["returncode"]) == ("this_call", "one", 0)
    assert summary["task_receipt"]["used_model_is_the_pinned_one"] is True
    assert subprocess.run(["git", "status"], cwd=workspace, capture_output=True).returncode == 0
    with pytest.raises(SystemExit):
        wrapper.main(["--model", MODEL, "--no-start-server", "--", "solve"])
    assert "--url" in capsys.readouterr().err


# --------------------------------------------------------------------------- #
# Terminal-Bench: the container is configured by its environment alone
# --------------------------------------------------------------------------- #

HOST_FILE = {  # an installation's own settings: a connection, limits, reviewers and its owner's choices
    "OPENROUTER_API_KEY": "synthetic-secret", "OPENROUTER_BASE_URL": "http://private.invalid/v1",
    "OUROBOROS_BENCH_ALLOW_CONTAINER_SECRETS": "1", "TOTAL_BUDGET": 12.5,
    "OUROBOROS_SUBAGENTS": single_model_subagents_setting("vendor/reviewer"),
    "OUROBOROS_CONTEXT_MODE": "max", "OUROBOROS_EFFORT_TASK": "low", "OUROBOROS_REVIEW_MAX_CYCLES": 7,
}


@pytest.fixture
def tb(tmp_path, monkeypatch):
    """Builds adapters over the synthetic installation above, free of this process's own settings."""
    monkeypatch.setattr("ouroboros.openrouter_attribution.OPENROUTER_BASE_URL", HOST_FILE["OPENROUTER_BASE_URL"])
    for key in (*container_profile.FORWARDED_KEYS, *HOST_FILE, *ALL_PROVIDER_CREDENTIAL_KEYS, "OUROBOROS_SETTINGS_PATH",
                "OUROBOROS_FINALIZATION_GRACE_SEC"):
        monkeypatch.delenv(key, raising=False)
    host = tmp_path / "installation" / "settings.json"
    host.parent.mkdir()
    host.write_text(json.dumps(HOST_FILE), encoding="utf-8")

    def build(agent_env=None, **kwargs):
        kwargs = {"host_settings_path": str(host), "host_settings_named": False, "ouroboros_model": MODEL,
                  "ouroboros_light_model": MODEL, "openrouter_min_credit_usd": 0, **kwargs}
        agent = OuroborosTerminalBenchAgent(logs_dir=tmp_path / "trial" / "agent", task_timeout_sec=900, **kwargs)
        agent._extra_env = dict(agent_env or {})
        return agent
    return SimpleNamespace(build=build, host=host, root=tmp_path)


class Container:
    """Harbor's environment surface: a loopback server on the container's environment, then the task's record."""

    def __init__(self, tb, agent, *, record=None, **served) -> None:
        self.agent, self.record, self.served, self.steps = agent, record, served, []
        self.data_root = tb.root / "container-data"
        self.data_root.mkdir(exist_ok=True)

    async def upload_file(self, *_args, **_kwargs):
        return None

    async def exec(self, command="", env=None, **_kwargs):
        out = ""
        if "nohup" in command:
            self.steps.append("server")
            view = {**in_force({}, present=False, environ=env), **self.served}
            # Context is disk-authored in /api/settings; this container never wrote a file.
            saved = {**view, "OUROBOROS_CONTEXT_MODE": "low"}
            self.routes = {"/api/health": {"runtime_version": "7.14.8"}, "/api/settings": saved,
                           "/api/extensions": {"skills": []},
                           "/api/state": {"supervisor_ready": True, "workers_total": 1,
                                          "runtime_mode": view["OUROBOROS_RUNTIME_MODE"],
                                          "context_mode": view["OUROBOROS_CONTEXT_MODE"],
                                          "owner_note": "synthetic-private-state"}}
        elif "container_profile" in command:
            self.steps.append("reading")
            assert "synthetic-secret" not in json.dumps(env), "the reading needs no credential"
            with stub_server(self.routes) as (address, _seen):
                record_service_binding(self.data_root, "main", "127.0.0.1", int(address.rsplit(":", 1)[1]), pid=os.getpid())
                plan = {**json.loads(env[container_profile.PLAN_ENV]), "url": address, "data_root": str(self.data_root)}
                out = json.dumps(container_profile.wait_and_observe(plan, sleep=lambda _s: None))
        elif " workspace " in command:
            out = json.dumps({"dir": "/app", "requested": "/app", "git": True, "trust": False})
        elif command.endswith("container_task_runner.py run"):
            self.steps.append("task")
            (self.agent.logs_dir / "ouroboros-task-result.json").write_text(json.dumps(self.record), encoding="utf-8")
            out = json.dumps({"status": "completed"})
        return SimpleNamespace(return_code=0, stdout=out, stderr="")


def _trial(agent, container) -> tuple[dict, str]:
    context, error = SimpleNamespace(metadata={}), ""
    try:
        asyncio.run(agent.run("Do the task.", container, context))
    except RuntimeError as exc:
        error = str(exc)
    return context.metadata, error


def test_tb_a_trial_records_its_profile_what_the_server_served_and_what_answered(tb):
    agent = tb.build()
    record = {"task_id": TASK_ID, "model_execution": {"used_model": MODEL},
              "task_contract": {"disabled_tools": agent._disabled_tools()}}
    container = Container(tb, agent, record=record)
    metadata, error = _trial(agent, container)
    assert (error, container.steps) == ("", ["server", "reading", "task"])

    source, seen = metadata["settings_source"], metadata["server_observation"]
    assert (source["source"], source["applied_as"]) == ("product_fresh_install", "container_environment")
    assert source["deviations"]["TOTAL_BUDGET"]["reason"] == "the installation's connection, limits and reviewers"
    assert source["deviations"]["OUROBOROS_RUNTIME_MODE"]["set_by"] == "environment"
    assert source["connection_settings"] == ["OPENROUTER_API_KEY", "OPENROUTER_BASE_URL"]
    assert not {"OUROBOROS_CONTEXT_MODE", "OUROBOROS_EFFORT_TASK", "OUROBOROS_REVIEW_MAX_CYCLES"} & set(source["deviations"])
    assert (seen["refuse"], seen["mismatches"], seen["open_web_routes"], seen["serves_expected_data_root"]) == ([], [], [], True)
    assert seen["settings"]["TOTAL_BUDGET"] == 12.5
    # This record names withheld tools, but neither the resource grant nor a provider outcome.
    assert metadata["task_receipt"] == {
        "available": True, "task_id": TASK_ID, "used_model": "vendor/model-1", "reported_model": "unknown",
        "provider_failure": "unknown", "used_model_is_the_pinned_one": True, "tools_withheld": True,
        "web_denied": "unknown"}
    written = json.dumps(metadata) + "".join(p.read_text(encoding="utf-8") for p in agent.logs_dir.iterdir() if p.is_file())
    assert not [word for word in ("synthetic-secret", "private.invalid", "synthetic-private-state") if word in written]


@pytest.mark.parametrize("served, refused", [
    ({"OUROBOROS_MODEL": "vendor/other"}, "OUROBOROS_MODEL"),
    ({"OUROBOROS_MAX_ROUNDS": 5}, "OUROBOROS_MAX_ROUNDS"),
    ({"MCP_ENABLED": True}, "web:mcp_servers"),
])
def test_tb_a_server_on_other_settings_gets_no_task_and_its_answer_is_kept(tb, served, refused):
    agent = tb.build()
    container = Container(tb, agent, **served)
    metadata, error = _trial(agent, container)
    assert refused in error and container.steps == ["server", "reading"]
    assert refused in metadata["server_observation"]["refuse"]
    assert metadata["task_receipt"] == {"available": False}


@pytest.mark.parametrize("mode", ["low", "max", "nano"])
def test_tb_checks_the_active_context_even_when_the_saved_default_is_low(tb, mode):
    agent = tb.build(context_mode=mode)
    container = Container(tb, agent, record={"task_id": TASK_ID})
    metadata, error = _trial(agent, container)
    assert (error, container.steps) == ("", ["server", "reading", "task"])
    assert container.routes["/api/settings"]["OUROBOROS_CONTEXT_MODE"] == "low"
    assert container.routes["/api/state"]["context_mode"] == mode
    assert [metadata["server_observation"]["running_context_mode"],
            metadata["server_observation"]["settings"]["OUROBOROS_CONTEXT_MODE"]] == [mode, "low"]


def test_tb_a_server_that_never_answers_is_not_described(tb, monkeypatch):
    agent = tb.build()
    container = Container(tb, agent)
    monkeypatch.setattr(container_profile, "wait_and_observe", lambda *_a, **_k: {"ready": False, "error": "TimeoutError"})
    metadata, error = _trial(agent, container)
    assert "did not become ready: TimeoutError" in error and "task" not in container.steps
    assert metadata["server_observation"] == {"available": False, "reason": "server_not_ready"}


def test_tb_a_run_that_withholds_the_web_closes_every_door_and_an_open_one_keeps_its_tools(tb):
    closed = tb.build(agent_env={"MCP_ENABLED": "true"})
    env = closed._container_env()
    assert (env["OUROBOROS_STARTER_SKILLS"], env["MCP_ENABLED"], env["OUROBOROS_MAIN_WEB_SEARCH"]) == ("[]", "false", "off")
    assert set(rp.NO_WEB_TOOLS) <= set(closed._disabled_tools())
    allowed = tb.build(disable_agent_web="false")
    assert "MCP_ENABLED" not in allowed._container_env()
    assert not set(rp.NO_WEB_TOOLS) & set(allowed._disabled_tools())
    assert container_profile.observation_plan(env, url="", data_root="", wait_sec=1, no_web=None)["no_web"] is None


def test_tb_submission_model_directories_are_portable_and_distinct():
    component = run_tb.submission_model_component
    assert component("example/model") == "ouroboros__example-model"
    models = [MODEL, "openrouter/vendor-model-1", "openrouter-vendor/model-1", "openrouter::vendor/model:free",
              "vendor/model-1", "vendor-model/1", "vendor-model-1", "Vendor/model-1",
              r'C:\..\model<>:"|?* .', "vendor/" + "x" * 300, "vendor/" + "x" * 300 + "y"]
    names = [component(model) for model in models]
    assert len({name.casefold() for name in names}) == len(models)
    for name in names:
        assert name.startswith("ouroboros__") and len(name.encode()) <= 255
        assert not set('<>:"/\\|?*').intersection(name) and not name.endswith((" ", "."))


def test_tb_only_a_named_file_brings_its_choices_and_both_launchers_say_which_it_was(tb, monkeypatch, capsys):
    found, named = tb.build()._container_env(), tb.build(host_settings_named=True)._container_env()
    assert (named["OUROBOROS_CONTEXT_MODE"], named["OUROBOROS_EFFORT_TASK"], named["OUROBOROS_REVIEW_MAX_CYCLES"]) == ("max", "low", "7")
    assert not {"OUROBOROS_CONTEXT_MODE", "OUROBOROS_EFFORT_TASK", "OUROBOROS_REVIEW_MAX_CYCLES"} & set(found)
    # Connection, limits and the API reviewers come from either.
    for key in ("OPENROUTER_API_KEY", "OPENROUTER_BASE_URL", "TOTAL_BUDGET", "OUROBOROS_SUBAGENTS"):
        assert found[key] == named[key]
    assert [seat["route"]["target_id"] for seat in review_pool_projection(found["OUROBOROS_SUBAGENTS"])] == ["vendor/reviewer"]

    monkeypatch.setenv("OUROBOROS_SETTINGS_PATH", str(tb.host))
    monkeypatch.setattr(run_tb, "harbor_version", lambda _: "fixture")
    for label, flags in (("found", []), ("named", ["--settings-path", str(tb.host)])):
        run = tb.root / label
        assert run_tb.main(["--model", MODEL, "--run-root", str(run), "--allow-dirty-seed", *flags]) == 0
        extra = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))["extra"]
        metadata = pathlib.Path(extra["metadata_yaml"])
        assert metadata.parent.name == run_tb.submission_model_component(MODEL)
        rows = yaml.safe_load(metadata.read_text(encoding="utf-8"))["models"]
        assert [row["model_name"] for row in rows if "agent" in row["role"].split("+")] == [extra["model"]] == [MODEL]
        kwargs = json.loads(next(run.glob("agent_job_config.*.json")).read_text(encoding="utf-8"))["agents"][0]["kwargs"]
        monkeypatch.setattr(sys, "argv", ["run_harbor_smoke.py", "--model", MODEL, "--allow-dirty-seed", "--task", "one",
                                          "--run-root", str(tb.root / f"smoke-{label}"), *flags])
        assert run_harbor_smoke.main() == 0
        smoke = json.loads((tb.root / f"smoke-{label}" / "harbor_command.json").read_text(encoding="utf-8"))["cmd"]
        assert (kwargs.get("host_settings_named", True), "host_settings_named=false" in smoke) == (label == "named", label == "found")
        # The adapter Harbor builds from that job reads what the launcher recorded, and a job written
        # before the kwarg existed keeps the whole file.
        agent = OuroborosTerminalBenchAgent(logs_dir=run / "logs", **kwargs)
        assert agent._container_env().get("OUROBOROS_CONTEXT_MODE") == ("max" if label == "named" else None)
        kwargs.pop("host_settings_named", None)
        assert OuroborosTerminalBenchAgent(logs_dir=run / "logs", **kwargs)._container_env()["OUROBOROS_CONTEXT_MODE"] == "max"


@pytest.mark.parametrize("kwargs, agent_env", [
    ({}, {}),
    ({"context_mode": "nano", "safety_mode": "off", "reasoning_effort": "max"}, {"OUROBOROS_MAX_ROUNDS": "50"}),
    ({"safety_mode": "full", "host_settings_named": True}, {"OUROBOROS_REVIEW_MAX_CYCLES": "3", "OUROBOROS_CONTEXT_MODE": "low"}),
])
def test_tb_the_reading_expects_what_a_server_on_that_environment_serves(tb, monkeypatch, kwargs, agent_env):
    monkeypatch.setenv("OUROBOROS_REVIEW_MAX_CYCLES", "5")
    agent = tb.build(agent_env=agent_env, **kwargs)
    env = agent._container_env()
    view = in_force({}, present=False, environ=env)
    view.update({key: result["next_task"] for key, result in supervisor_levels(None, environ=env).items()})
    plan = container_profile.observation_plan(env, url="", data_root="", wait_sec=1, no_web=())
    assert plan["expected"] == {key: view[key] for key in plan["expected"]} and set(plan["chosen"]) <= set(plan["expected"])
    record = container_profile.settings_source(env, agent._origins)
    assert {key: row["value"] for key, row in record["deviations"].items() if key in plan["expected"]} == {
        key: rp.public_value(key, view[key]) for key in record["deviations"] if key in plan["expected"]}
    # --agent-env outranks the launch environment, which outranks the file.
    assert record["deviations"]["OUROBOROS_REVIEW_MAX_CYCLES"]["reason"] == (
        "--agent-env" if "OUROBOROS_REVIEW_MAX_CYCLES" in agent_env else "the launch environment")


def test_tb_the_report_counts_what_servers_answered_and_never_fills_a_gap(tb):
    seen = {"available": True, "refuse": [], "settings": {"OUROBOROS_MODEL": "vendor/model-1"}, "runtime_version": "7.14.8"}
    good = {"server_observation": seen, "task_receipt": {"available": True, "used_model_is_the_pinned_one": True}}
    trials = {"a": good, "b": good, "c": {"server_observation": {**seen, "refuse": ["OUROBOROS_MODEL"]}},
              "d": {**good, "task_receipt": {"available": True, "used_model_is_the_pinned_one": False}}, "e": {}}
    for name, metadata in trials.items():
        (tb.root / "job" / name).mkdir(parents=True)
        (tb.root / "job" / name / "result.json").write_text(json.dumps(
            {"task_name": name, "trial_name": name, "agent_result": {"metadata": metadata}}), encoding="utf-8")
    ledger = run_tb.write_disclosure_ledger(job_dir=tb.root / "job", out_path=tb.root / "ledger.json", run_meta={})
    evidence = ledger["server_evidence"]
    assert {key: evidence[key] for key in ("trials", "observed", "refused", "not_observed")} == {
        "trials": 5, "observed": 3, "refused": 1, "not_observed": 1}
    assert [row["trials"] for row in evidence["servers"]] == [3, 1]
    assert evidence["task_receipts"] == {"another_model_answered": 1, "no_task_record": 2, "pinned_model_answered": 2}


@pytest.mark.parametrize("named", [False, True])
def test_hbf_gives_every_role_the_name_its_only_provider_takes(tmp_path, named):
    """With one provider's own key a server respells Main and leaves the other fixed roles as typed. A
    file that names the same model in the typed spelling is no conflict."""
    from devtools.benchmarks.harness_bench_fast.run_server import compile_profile

    saved = {"OPENAI_API_KEY": "synthetic", **({"OUROBOROS_MODEL": "openai/model-1"} if named else {})}
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(saved), encoding="utf-8")
    profile = compile_profile("openai/model-1", path, named=named, environ={})
    assert profile["model"] == "openai::model-1"
    assert set(profile["actor"]["model_slots"].values()) == {"openai::model-1"}
    assert {row["route"]["target_id"] for row in profile["actor"]["review_pool"]} == {"openai::model-1"}
    assert profile["document"]["OPENAI_API_KEY"] == "synthetic"


def _one_providers_key(tmp_path, monkeypatch, launcher):
    """A settings file with a single provider's own key; ``launcher`` runs from a clean checkout of its own."""
    import subprocess

    from devtools.benchmarks.common import manifests, model_slots, run_profile

    for key in (*manifests.MODEL_SLOT_KEYS, *model_slots._ACTIVE_LOCAL_ROUTE_KEYS, model_slots.SUBAGENTS_SETTING,
                "OUROBOROS_REVIEWER_SLOTS", "USE_LOCAL_HEAVY"):
        monkeypatch.setenv(key, "")  # restored afterwards: --all-model writes into this environment
    for key in run_profile.ALL_PROVIDER_CREDENTIAL_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    seed = tmp_path / "seed"
    seed.mkdir()
    for command in (["init", "-q"], ["commit", "-q", "--allow-empty", "-m", "seed"]):
        subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *command],
                       cwd=seed, check=True)
    monkeypatch.setattr(launcher, "repo_root_from_devtools", lambda: seed)
    monkeypatch.chdir(tmp_path)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"OPENAI_API_KEY": "synthetic"}), encoding="utf-8")
    return settings


def test_tb_gives_every_role_the_name_its_only_provider_takes(tmp_path, monkeypatch):
    """The container's server respells Main, Light and Fallbacks for a single provider's own key and leaves
    the other fixed roles and the roster as typed. Records of what was asked for keep the typed name."""
    from devtools.benchmarks.terminal_bench import run_tb

    settings, launch = _one_providers_key(tmp_path, monkeypatch, run_tb), tmp_path / "launch"
    monkeypatch.setattr(run_tb, "harbor_version", lambda _harbor_bin: "")
    built, build = [], run_tb.harbor_invocation
    monkeypatch.setattr(run_tb, "harbor_invocation", lambda config: built.append(build(config)) or built[-1])
    assert run_tb.main(["--all-model", "openai/model-1", "--settings-path", str(settings), "--run-root", str(launch),
                        "--submission-root", str(tmp_path / "submission")]) == 0
    manifest = json.loads((launch / "run_manifest.json").read_text(encoding="utf-8"))
    assert {manifest["model_slots"][key] for key in run_tb._ALL_MODEL_SLOT_KEYS} == {"openai::model-1"}
    assert "openai/model-1" not in json.dumps(manifest["available_subagents"])
    assert manifest["extra"]["model"] == "openai/model-1"
    metadata = pathlib.Path(manifest["extra"]["metadata_yaml"]).read_text(encoding="utf-8")
    assert metadata.count("model_name:") == 1 and 'model_name: "openai/model-1"' in metadata
    assert 'model_provider: "openai"' in metadata and "commit_review_triad" in metadata
    [agent] = built[-1][1]["agents"]
    assert agent["kwargs"]["ouroboros_model"] == "openai::model-1"
    assert "::" not in agent["model_name"]


def test_tb_smoke_gives_every_role_the_name_its_only_provider_takes(tmp_path, monkeypatch):
    from devtools.benchmarks.terminal_bench import run_harbor_smoke

    settings, launch = _one_providers_key(tmp_path, monkeypatch, run_harbor_smoke), tmp_path / "launch"
    monkeypatch.setattr("sys.argv", ["run_harbor_smoke.py", "--model", "openai/model-1",
                                     "--settings-path", str(settings), "--run-root", str(launch)])
    assert run_harbor_smoke.main() == 0
    manifest = json.loads((launch / "run_manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["model_slots"].values()) == {"openai::model-1"}
    assert "openai/model-1" not in json.dumps(manifest["available_subagents"])
    command = manifest["official_command"]
    assert {"ouroboros_model=openai::model-1", "ouroboros_light_model=openai::model-1"} <= set(command)
    assert command[command.index("--model") + 1] == "openai/model-1"


@pytest.mark.parametrize("launcher", [run_tb, run_harbor_smoke])
def test_terminal_launch_does_not_resolve_through_an_unforwarded_named_connection(tmp_path, monkeypatch, launcher):
    settings = _one_providers_key(tmp_path, monkeypatch, launcher)
    monkeypatch.setenv(container_profile.SECRET_OPT_IN, "1")
    settings.write_text(json.dumps({"OPENAI_API_KEY": "synthetic", "OUROBOROS_CONNECTIONS": [
        {"kind": "openrouter", "name": "not-forwarded", "api_key": "synthetic-router"}]}), encoding="utf-8")
    launch = tmp_path / "launch"
    flags = ["--settings-path", str(settings), "--run-root", str(launch)]
    if launcher is run_tb:
        monkeypatch.setattr(run_tb, "harbor_version", lambda _harbor_bin: "")
        assert run_tb.main(["--all-model", "openai/model-1", *flags]) == 0
    else:
        monkeypatch.setattr(sys, "argv", ["run_harbor_smoke.py", "--model", "openai/model-1", *flags])
        assert run_harbor_smoke.main() == 0
    manifest = json.loads((launch / "run_manifest.json").read_text(encoding="utf-8"))
    assert manifest["model_slots"]["OUROBOROS_MODEL"] == "openai::model-1"
