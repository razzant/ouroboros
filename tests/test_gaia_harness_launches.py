"""GAIA's outside harnesses: every launch keeps its own folder and what it was assigned, like ``run_gaia.py``'s.

A stand-in for Inspect; no CLI, dataset or model."""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import pathlib
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from devtools.benchmarks.gaia import audit_leakage, run_harness, score_gaia
from devtools.benchmarks.gaia.inspect_solver import harness_auth


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """``run(ids, answers)``: one launch whose Inspect answers these samples; ``None``: it dies without a log."""
    real, seen = subprocess.run, SimpleNamespace(answers=None, argv=[], env={}, unsent=set())

    def inspect(argv, *args, **kwargs):
        if "inspect_ai" not in argv:
            return real(argv, *args, **kwargs)
        seen.argv, seen.env = argv, kwargs["env"]
        if seen.answers is None:
            return SimpleNamespace(returncode=3)
        logs = pathlib.Path(argv[argv.index("--log-dir") + 1])
        logs.mkdir(parents=True)
        (logs / "own.json").write_text(json.dumps({
            "status": "success", "eval": {"dataset": {"sample_ids": list(seen.answers)}, "config": {"epochs": 1}},
            "samples": [{"id": name, "epoch": 1, "scores": {"gaia_scorer": {"value": value}},
                         "metadata": {"harness_result_status": "not_started"} if name in seen.unsent else {
                             "harness_trace": str(pathlib.Path(kwargs["env"]["GAIA_HARNESS_RUN_ROOT"]) / name)}}
                for name, value in seen.answers.items()]}), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run_harness.subprocess, "run", inspect)
    monkeypatch.setattr("devtools.benchmarks.common.manifests.repo_provenance", lambda _repo: {"head": "synthetic"})
    out = tmp_path / "run"

    def run(ids: str, answers: dict | None, *extra: str, model: str = "gpt-5.5") -> int:
        seen.answers = answers
        return run_harness.main(["--harness", "codex", "--model", model, "--sample-id", ids, "--out-dir", str(out), *extra])

    return SimpleNamespace(run=run, out=out, seen=seen)


@pytest.fixture
def client(tmp_path, monkeypatch, name):
    """Exercise the Inspect solver with synthetic credentials and capture the proposed CLI call."""
    module = importlib.import_module(f"devtools.benchmarks.gaia.inspect_solver.{name}_solver")
    monkeypatch.setenv("GAIA_HARNESS_RUN_ROOT", str(tmp_path / "run_root"))
    monkeypatch.setattr(harness_auth, "SAVED_SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: tmp_path))
    env = {}
    monkeypatch.setattr(module, "os", SimpleNamespace(environ=env))
    monkeypatch.setenv("GAIA_BWRAP_ISOLATE", "0")
    spawn = Mock(return_value=subprocess.CompletedProcess(["cli"], 0, "FINAL ANSWER: 7", ""))
    monkeypatch.setattr(module.subprocess, "run", spawn)

    def solve():
        solver = getattr(module, f"{name}_solver")()
        state = asyncio.run(solver(SimpleNamespace(input_text="Toy question", sample_id="a", metadata={}), None))
        return state.metadata

    return SimpleNamespace(solve=solve, spawn=spawn, env=env, saved=harness_auth.SAVED_SETTINGS,
                           legacy=tmp_path / "file1.txt")


@pytest.mark.parametrize("name", ["codex", "claude_code", "hermes"])
@pytest.mark.parametrize("failure, unsent", [
    (FileNotFoundError("missing executable"), True), (PermissionError("cannot execute"), True),
    (subprocess.TimeoutExpired("cli", 30), False), (BrokenPipeError("output interrupted"), False),
    (subprocess.CompletedProcess(["cli"], 1, '{"is_error":true}', "provider error"), False),
    (subprocess.CompletedProcess(["cli"], 127, "", "command failed"), False),
])
def test_only_proven_spawn_failures_mark_the_sample_unsent(client, failure, unsent):
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        client.env[key] = "FAKE"
    if isinstance(failure, Exception):
        client.spawn.side_effect = failure
    else:
        client.spawn.return_value = failure
    metadata = client.solve()
    assert metadata.get("harness_result_status") == ("not_started" if unsent else None)
    assert metadata["harness_returncode"] == (-1 if isinstance(failure, Exception) else failure.returncode)
    client.spawn.assert_called_once()


@pytest.mark.skipif(os.name != "posix", reason="inert shell stand-ins for a Linux wrapper and its command")
@pytest.mark.parametrize("name, cli", [("codex", "codex"), ("claude_code", "claude"), ("hermes", "hermes")])
def test_wrapped_launch_is_proved_for_each_attempt_even_when_the_cli_disappears(tmp_path, monkeypatch, name, cli):
    module = importlib.import_module(f"devtools.benchmarks.gaia.inspect_solver.{name}_solver")
    monkeypatch.setattr(harness_auth, "SAVED_SETTINGS", tmp_path / "settings.json")
    monkeypatch.setattr("devtools.benchmarks.gaia.bwrap_isolate.answer_cache_dirs", lambda: [])
    for key in ("GAIA_BWRAP_ISOLATE", "GAIA_SHARED_FILES_ROOT", "GAIA_LAUNCH_ROOT"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GAIA_HARNESS_RUN_ROOT", str(tmp_path / "run_root"))
    monkeypatch.setenv("PATH", str(tmp_path))  # only the stand-ins below can be found
    for key in ("OPENAI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"):
        monkeypatch.setenv(key, "FAKE")

    def program(command, body):
        path = tmp_path / command
        path.write_text("#!/bin/sh\n" + body + "\n", encoding="utf-8")
        path.chmod(0o700)
        return path

    def attempt():
        state = SimpleNamespace(input_text="Toy question", sample_id="a", metadata={})
        return asyncio.run(getattr(module, name + "_solver")()(state, None)).metadata

    # Same error text and status from the actual CLI and from the wrapper.
    failure = 'echo "bwrap: exec failed" >&2; exit 127'
    wrapper = program("bwrap", 'while [ "$1" != "--" ]; do shift || exit 2; done\nshift\nexec "$@"')
    tool = program(cli, failure)
    launched = attempt()
    assert launched["harness_returncode"] == 127 and "harness_result_status" not in launched
    assert launched[name + "_stderr"].strip() == "bwrap: exec failed"

    away = tool.rename(tmp_path / "away")
    missing = attempt()
    assert missing["harness_result_status"] == "not_started" and missing["harness_returncode"] != 0
    away.rename(tool)
    program(cli, 'echo "FINAL ANSWER: 7"')
    success = attempt()
    assert success["harness_returncode"] == 0 and success[name + "_raw"] == "FINAL ANSWER: 7\n"
    program("bwrap", failure)
    rejected = attempt()
    assert rejected["harness_result_status"] == "not_started" and rejected["harness_returncode"] == 127
    wrapper.rename(tmp_path / "wrapper-away")
    assert attempt()["harness_result_status"] == "not_started"


_ROUTES = [("codex", "openai"), ("claude_code", "anthropic"), ("hermes", "openai"), ("hermes", "openrouter")]


@pytest.mark.parametrize("name, provider", _ROUTES)
@pytest.mark.parametrize("case", ["saved-pair", "env-address", "saved-address", "legacy-key"])
def test_harness_refuses_an_ambiguous_key_before_spawn(client, name, provider, case):
    key, base = provider.upper() + "_API_KEY", provider.upper() + "_BASE_URL"
    gateway = "https://gateway.invalid/private"
    client.env["GAIA_HERMES_PROVIDER"] = provider
    saved = {}
    if case == "saved-pair":
        saved = {key.lower(): "FAKE", base.lower(): gateway}
    elif case == "env-address":
        client.env[base], saved[key] = gateway, "FAKE"
    elif case == "saved-address":
        client.env[key], saved[base] = "FAKE", gateway
    else:
        saved[base] = gateway
        client.legacy.write_text(f"{provider}: FAKE\n")
    client.saved.write_text(json.dumps(saved))
    metadata = client.solve()
    client.spawn.assert_not_called()
    assert metadata["harness_result_status"] == "not_started"
    assert all(field in metadata[name + "_stderr"] for field in (key, base))
    assert "FAKE" not in str(metadata) and gateway not in str(metadata)


@pytest.mark.parametrize("name, env, conflict", [
    ("codex", {"OPENAI_API_KEY": "FAKE", "OPENAI_BASE_URL": "https://gateway.invalid"}, "OPENAI_BASE_URL"),
    ("hermes", {"OPENROUTER_API_KEY": "FAKE", "OPENROUTER_BASE_URL": "https://gateway.invalid",
                "OPENROUTER_API_BASE": "https://other.invalid"}, "OPENROUTER_API_BASE"),
])
def test_harness_refuses_conflicting_destinations_even_with_an_env_pair(client, name, env, conflict):
    client.env.update(env)
    metadata = client.solve()
    assert metadata["harness_result_status"] == "not_started"
    assert conflict in metadata[name + "_stderr"]
    assert "FAKE" not in str(metadata) and ".invalid" not in str(metadata)
    client.spawn.assert_not_called()


@pytest.mark.parametrize("name, provider", _ROUTES)
def test_harness_checks_saved_address_before_using_legacy_key(client, name, provider):
    client.env["GAIA_HERMES_PROVIDER"] = provider
    client.legacy.write_text(f"{provider}: FAKE-legacy\n")
    client.saved.write_text("{")
    assert client.solve()["harness_result_status"] == "not_started"
    client.spawn.assert_not_called()
    client.saved.write_text("{}")
    client.solve()
    assert client.spawn.call_args.kwargs["env"][provider.upper() + "_API_KEY"] == "FAKE-legacy"


@pytest.mark.parametrize("name, provider", _ROUTES)
def test_harness_does_not_lend_a_disabled_saved_key_to_the_client(client, provider):
    key = provider.upper() + "_API_KEY"
    client.env["GAIA_HERMES_PROVIDER"] = provider
    client.saved.write_text(json.dumps({key: "FAKE-off", "OUROBOROS_CONNECTIONS": [
        {"kind": provider, "name": "default", "enabled": False},
        {"kind": provider, "name": "work", "api_key": "FAKE-other"}]}))
    client.solve()
    assert key not in client.spawn.call_args.kwargs["env"]


@pytest.mark.parametrize("name, provider", _ROUTES)
def test_harness_hands_a_saved_key_to_the_direct_provider(client, name, provider):
    key, base = provider.upper() + "_API_KEY", provider.upper() + "_BASE_URL"
    client.env["GAIA_HERMES_PROVIDER"] = provider
    client.saved.write_text(json.dumps({key: "FAKE-direct"}))
    client.legacy.write_text(f"{provider}: FAKE-other\n")
    client.solve()
    child = client.spawn.call_args.kwargs["env"]
    assert child[key] == "FAKE-direct" and key not in client.env
    assert child[base] == {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com",
                           "openrouter": "https://openrouter.ai/api/v1"}[provider]
    if name == "codex":
        assert 'model_providers.openai_http.base_url="https://api.openai.com/v1"' in client.spawn.call_args.args[0]


@pytest.mark.parametrize("name, env", [
    ("codex", {"GAIA_CODEX_HTTP_PROVIDER": "0", "OPENAI_API_KEY": "FAKE", "OPENAI_BASE_URL": "https://gateway.invalid"}),
    ("codex", {"CODEX_API_KEY": "FAKE-client"}),
    ("claude_code", {"ANTHROPIC_AUTH_TOKEN": "FAKE-token", "ANTHROPIC_BASE_URL": "https://gateway.invalid"}),
    ("claude_code", {"ANTHROPIC_API_KEY": "FAKE-client", "ANTHROPIC_BASE_URL": "https://gateway.invalid"}),
    ("hermes", {"GAIA_HERMES_PROVIDER": "custom"}),
    ("hermes", {"GAIA_HERMES_PROVIDER": "openai", "OPENAI_API_KEY": "FAKE", "OPENAI_BASE_URL": "https://gateway.invalid"}),
    ("codex", {}),
])
def test_harness_preserves_client_auth_and_transport(client, env):
    client.env.update(env)
    if env:
        client.saved.write_text(json.dumps(dict.fromkeys(
            ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "OPENROUTER_API_KEY"), "FAKE-unused")))
    client.solve()
    assert client.spawn.call_args.kwargs["env"] == env
    assert not any("openai_http" in arg for arg in client.spawn.call_args.args[0])


@pytest.mark.parametrize("answers, unsent, outcome, code", [
    ({}, set(), "no_scored_samples", 1),
    ({"a": "I"}, {"a"}, "no_task_sent", 1),
    ({"a": "I", "b": "C"}, {"a"}, "unattempted_samples", 1),
    ({"a": "I"}, set(), "completed", 0),
])
def test_an_empty_score_for_a_missing_cli_is_no_result(launch, answers, unsent, outcome, code):
    launch.seen.unsent = unsent
    assert launch.run(",".join(answers), answers) == code
    extra = json.loads((launch.out / "run_manifest.json").read_text())["extra"]
    assert (extra["outcome"], extra["inspect_eval"]["unattempted_scored"]) == (outcome, len(unsent))


def test_an_assigned_id_no_harness_was_given_stays_in_the_run(launch):
    assert launch.run("a,typo", {"a": "C"}) == 1
    summary = score_gaia.summarize(launch.out)
    assert (summary["raw_accuracy"], summary["assigned_but_not_selected"]) == (1 / 2, ["typo"])
    assert summary["log_sources"][0]["unchanged_since_launch"] is True
    manifest = json.loads((launch.out / "run_manifest.json").read_text())
    assert (manifest["extra"]["solve_model"], manifest["extra"]["outcome"]) == ("gpt-5.5", "unattempted_samples")


def test_same_model_over_two_hermes_providers_is_two_runs(launch, monkeypatch):
    monkeypatch.delenv("GAIA_HERMES_MODEL", raising=False)
    for provider, sample in (("openrouter", "a"), ("openai", "b")):
        monkeypatch.setenv("GAIA_HERMES_PROVIDER", provider)
        launch.run(sample, {sample: "C"}, "--harness", "hermes", model="")
        record = json.loads((launch.out / "run_manifest.json").read_text())
        assert record["extra"]["solve_model"] == launch.seen.env["GAIA_HERMES_MODEL"] == "openai/gpt-5.5"
        assert record["harness"]["settings"]["GAIA_HERMES_PROVIDER"] == provider
    summary = score_gaia.summarize(launch.out)
    assert summary["profile"] == "hermes" and summary["raw_accuracy"] is None


def test_a_failed_launch_takes_no_answer_of_an_older_one_for_its_own(launch):
    assert launch.run("a", {"a": "C"}) == 0
    assert launch.run("b", None) == 3
    summary = score_gaia.summarize(launch.out)
    # The second launch's task was assigned and never answered: one of two.
    assert (summary["assigned"], summary["raw_accuracy"]) == (2, 1 / 2)
    assert [row["outcome"] for row in summary["launches_without_an_answer"]] == ["harness_nonzero_exit"]


def test_every_launch_has_a_folder_of_its_own_and_a_rerun_joins_the_first(launch):
    launch.run("a,b", {"a": "C"})
    first = launch.seen.env["GAIA_HARNESS_RUN_ROOT"]
    launch.run("b", {"b": "C"}, "--max-samples", "1")
    assert launch.seen.env["GAIA_HARNESS_RUN_ROOT"] != first
    home = pathlib.Path(launch.seen.env["GAIA_HARNESS_RUN_ROOT"]).parent
    assert pathlib.Path(launch.seen.argv[launch.seen.argv.index("--log-dir") + 1]).parent == home
    summary = score_gaia.summarize(launch.out)
    assert (summary["assigned"], summary["raw_accuracy"]) == (2, 1.0)
    launch.run("a,b", {"a": "I", "b": "I"}, model="gpt-other")
    assert score_gaia.summarize(launch.out)["raw_accuracy"] is None
    assert len(score_gaia.summarize(launch.out)["launches_left_out"]) == 1


def test_an_audit_still_reports_the_traces_a_sample_does_not_name(launch):
    launch.run("a", {"a": "C"})
    trace = pathlib.Path(launch.seen.env["GAIA_HARNESS_RUN_ROOT"]) / "samples" / "a" / "attempt-1" / "codex_trace.jsonl"
    trace.parent.mkdir(parents=True)
    trace.write_text("{}\n", encoding="utf-8")
    log, = score_gaia.run_logs(launch.out)
    data = json.loads(log.read_text())
    data["samples"][0]["metadata"] = {}
    log.write_text(json.dumps(data), encoding="utf-8")
    assert audit_leakage.main(["--run-dir", str(launch.out)]) == 0
    row, = map(json.loads, (launch.out / "leakage_audit.jsonl").read_text().splitlines())
    assert row["evidence"] == "unattributed"
