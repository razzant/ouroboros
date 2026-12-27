"""The regular SWE-bench adapter talks to exactly one server, the one its flags name.

Default: loopback stubs, a toy checkout and a stand-in CLI. OUROBOROS_E2E_DEEP=mock
also starts an isolated product server with a scripted loopback model.
"""
from __future__ import annotations

import json
import os
import pathlib

import pytest

from devtools.benchmarks.common import run_profile as rp
from devtools.benchmarks.common import server_runner
from devtools.benchmarks.swe_bench import swebench_predictions as swe
from tests._benchmark_servers import MODEL, OwnServer, _serving, stub_server
from tests._swe_bench_cli import TASK_ID, Bench, check_keyless_prediction

@pytest.fixture
def bench(tmp_path, monkeypatch):
    return Bench(tmp_path, monkeypatch)


def test_swe_persists_completed_predictions_before_server_finish(bench, monkeypatch):
    from devtools.benchmarks.common.run_server import RunServer

    with stub_server(_serving(rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "fixture")})[0])) as (url, seen):
        def fail_finish(_server):
            raise RuntimeError("synthetic finish failure")

        monkeypatch.setattr(RunServer, "finish", fail_finish)
        with pytest.raises(RuntimeError, match="synthetic finish failure"):
            bench.run("--url", url)
    [prediction] = bench._lines(bench.here / "out" / "predictions.jsonl")
    assert prediction["instance_id"] == "case1" and seen


@pytest.fixture
def decoy(monkeypatch):
    """Another installation's server, which the caller's shell happens to name."""
    with stub_server(_serving(rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "decoy")})[0])) as (address, seen):
        monkeypatch.setenv("OUROBOROS_URL", address)
        monkeypatch.setenv("OUROBOROS_MAX_ROUNDS", "7")
        yield seen
    assert seen == [], "the shell's server is not this run's"


def test_an_attached_server_is_read_and_used_and_nothing_else_is(bench, decoy):
    bench.monkeypatch.setenv("no_proxy", "127.0.0.10")
    document = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")})[0]
    with stub_server(_serving(document)) as (address, seen):
        ran = bench.run("--url", address)
    assert (ran["code"], [row["instance_id"] for row in ran["predictions"]]) == (0, ["case1"])
    assert [call["url"] for call in ran["calls"]] == [address]
    assert "OUROBOROS_URL" not in ran["calls"][0]["env"] and "OUROBOROS_MAX_ROUNDS" not in ran["calls"][0]["env"]
    assert "127.0.0.1" in ran["calls"][0]["no_proxy"]
    assert set(seen) == {"/api/health", "/api/state", "/api/settings"}, "an attached server is only read"
    extra = ran["manifest"]["extra"]
    assert extra["server_observation"]["server"] == "attached"
    assert extra["server_observation"]["settings"]["OUROBOROS_MODEL"] == "vendor/model-1"
    assert extra["settings_source"] == {"source": "attached_server"}
    assert extra["server_observation_at_end"] == {
        "available": True, "mismatches": [], "changed": [], "running_context_mode": "low"}
    # Its files are not readable from here, so nothing local is published as its models or credentials.
    assert (ran["manifest"]["model_slots"], extra["model_slots_basis"]) == ({}, "attached_server_not_read")
    assert not list(bench.here.glob("out/*.server")), "no server of our own was prepared"
    assert ran["ledger"][0]["details"]["task_receipt"] == {
        "available": True, "task_id": TASK_ID, "used_model": "vendor/model-1", "reported_model": "unknown",
        "provider_failure": "unknown"}


def test_an_attached_server_that_runs_other_settings_gets_no_task(bench, decoy):
    (bench.here / "expected.json").write_text(json.dumps({
        "OUROBOROS_MAX_ROUNDS": 100, "GITHUB_TOKEN": "synthetic-token"}), encoding="utf-8")
    with stub_server(_serving(rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")})[0])) as (address, _seen):
        ran = bench.run("--url", address, "--settings-path", "expected.json", prompts=("fix", "fix"))
    assert isinstance(ran["code"], swe.ServerNotUsable) and ran["calls"] == []
    # Only what the file names is held against the server; the rest of its settings is reported as served.
    assert ran["manifest"]["extra"]["server_observation"]["refuse"] == ["OUROBOROS_MAX_ROUNDS"]
    assert ran["manifest"]["extra"]["settings_source"] == {
        "source": "attached_server", "compared": ["OUROBOROS_MAX_ROUNDS"], "not_compared": ["GITHUB_TOKEN"]}
    assert (ran["manifest"]["extra"]["outcome"], ran["manifest"]["extra"]["refusal"]["stage"]) == ("refused", "server")
    # Every assigned row stays in the ledger, so the denominator does not shrink.
    assert [(row["instance_id"], row["status"], row["reason_code"]) for row in ran["ledger"]] == [
        ("case1", "not_attempted", "server_not_usable"), ("case2", "not_attempted", "server_not_usable")]


def test_a_failed_attempt_never_reports_an_earlier_attempts_result(bench, decoy):
    earlier = bench.here / "out" / "predictions.jsonl.attempts" / "case1" / "attempt-earlier" / "task_result.json"
    earlier.parent.mkdir(parents=True)
    solved = json.dumps({"task_id": "fedcba9876543210", "reason_code": "solved_before", "status": "completed"})
    earlier.write_text(solved, encoding="utf-8")
    with stub_server(_serving(rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")})[0])) as (address, _seen):
        ran = bench.run("--url", address, "--continue-on-error", prompts=("fail", "fix"))
    assert [(row["instance_id"], row["status"], row["reason_code"]) for row in ran["ledger"]] == [
        ("case1", "failed", "cli_failed"), ("case2", "completed", "patch_generated")]
    assert [row["instance_id"] for row in ran["predictions"]] == ["case2"]
    assert "solved_before" not in json.dumps(ran["ledger"]) and earlier.read_text(encoding="utf-8") == solved
    assert len({call["result"] for call in ran["calls"]}) == 2


def test_best_effort_patch_preserves_both_prediction_and_runtime_reason(bench):
    document = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")})[0]
    with stub_server(_serving(document)) as (address, _seen):
        ran = bench.run("--url", address, prompts=("partial",))
    [prediction], [row] = ran["predictions"], ran["ledger"]
    assert prediction["model_patch"].startswith("diff --git ")
    assert (row["prediction_written"], row["details"]["returncode"]) == (True, 1)
    assert (row["runtime_outcome"]["execution_status"], row["runtime_outcome"]["reason_code"]) == (
        "best_effort", "round_limit")


def test_current_attempt_needs_patch_file_and_counts_typed_provider_failure(bench):
    document = rp.fresh_settings({"OUROBOROS_MODEL": (MODEL, "measured")})[0]
    report = bench.here / "report.json"
    with stub_server(_serving(document)) as (address, _seen):
        ran = bench.run("--url", address, "--continue-on-error", "--report-output", str(report),
                        prompts=("fix", "patch-unavailable", "provider-down"))
    assert [row["instance_id"] for row in ran["predictions"]] == ["case1"]
    assert [(row["status"], row["reason_code"]) for row in ran["ledger"]] == [
        ("completed", "patch_generated"), ("failed", "round_limit"), ("provider_failure", "provider_unavailable")]
    assert ran["ledger"][1]["details"]["attempt_dir"] == str(pathlib.Path(ran["calls"][1]["result"]).parent)
    assert json.loads(report.read_text())["provider_failure_count"] == 1


def test_repeat_cannot_pair_a_crashed_manifest_with_old_predictions(bench, own_server, monkeypatch):
    assert bench.run("--model", MODEL)["predictions"]
    output = bench.here / "out" / "predictions.jsonl"
    first = output.read_bytes()
    monkeypatch.setattr(swe, "_records", lambda _: pytest.fail("synthetic input error"))
    with pytest.raises(pytest.fail.Exception, match="synthetic input error"):
        bench.run("--model", MODEL)
    assert not output.exists()
    [saved] = output.parent.glob("predictions.jsonl.previous_*")
    assert saved.read_bytes() == first
    assert json.loads(output.with_suffix(".jsonl.run_manifest.json").read_text())["extra"]["outcome"] == "crashed"


def test_public_report_excludes_early_errors_and_private_profile_strings(bench, own_server, monkeypatch):
    marker = "SYNTHETIC_PRIVATE_BENCH_MARKER"
    profile = bench.here / (marker + ".json")
    profile.write_text(json.dumps({"OUROBOROS_MAX_ROUNDS": 13, "_why": {"OUROBOROS_MAX_ROUNDS": marker},
                                   "OPENROUTER_API_KEY": marker}), encoding="utf-8")
    report = bench.here / "report.json"
    flags = ("--settings-path", profile.name, "--model", MODEL, "--report-output", report.name)
    ran = bench.run(*flags)
    observed = json.loads(report.read_text())
    assert observed["server_observation"]["settings"]["OUROBOROS_MAX_ROUNDS"] == 13
    assert marker not in report.read_text() and str(bench.root) not in report.read_text()
    assert marker in ran["text"], "the argv stays in the private run manifest only"

    def broken(*_args):
        raise RuntimeError(marker)

    monkeypatch.setattr(rp, "clone_checkout", broken)
    assert isinstance(bench.run(*flags)["code"], swe.ServerNotUsable)
    assert json.loads(report.read_text())["outcome"] == "refused"
    assert marker not in report.read_text()


@pytest.fixture
def own_server(monkeypatch):
    monkeypatch.setattr(OwnServer, "started", [])
    monkeypatch.setattr(OwnServer, "served", {})
    monkeypatch.setattr(server_runner, "IsolatedServer", OwnServer)
    monkeypatch.setattr(rp, "clone_checkout", lambda _repo, clone: clone.mkdir(parents=True) or 0)
    return OwnServer.started


def test_the_flags_reach_the_runs_own_server_from_an_unrelated_folder(bench, decoy, own_server):
    (bench.here / "profile.json").write_text(json.dumps({
        "OUROBOROS_MAX_ROUNDS": 100, "OPENROUTER_API_KEY": "synthetic-key", "GITHUB_TOKEN": "synthetic-token"}), encoding="utf-8")
    ran = bench.run("--settings-path", "profile.json", "--isolated-data-root", "data", "--model", MODEL)
    [server] = own_server
    assert ran["code"] == 0 and server.stopped == 1 and server.strict is True
    assert server.data_root == (bench.here / "data").resolve()
    assert (server.document["OUROBOROS_MODEL"], server.document["OUROBOROS_MAX_ROUNDS"]) == (MODEL, 100)
    assert server.document["OPENROUTER_API_KEY"] == "synthetic-key" and "GITHUB_TOKEN" not in server.document
    if os.name == "posix":
        assert server.settings_path.stat().st_mode & 0o077 == 0
    [call] = ran["calls"]
    assert (call["url"], call["env"]["OUROBOROS_DATA_DIR"]) == (server.base_url, str(server.data_root))
    extra = ran["manifest"]["extra"]
    assert extra["server_observation"]["serves_expected_data_root"] is True
    assert extra["server_observation"]["settings"]["OUROBOROS_MAX_ROUNDS"] == 100
    assert extra["settings_source"]["deviations"]["OUROBOROS_MAX_ROUNDS"]["reason"] == "named by --settings-path"
    assert extra["settings_source"]["withheld_from_profile"] == ["GITHUB_TOKEN"]
    assert (extra["own_server"]["data_root"], extra["server_stop_unconfirmed"]) == ("new", 0)
    assert extra["model_slots_basis"] == "own_server_settings_file" and ran["manifest"]["model_slots"]
    assert ran["ledger"][0]["details"]["task_receipt"]["used_model_is_the_pinned_one"] is True
    assert "synthetic-" not in ran["text"], "a manifest names no credential"


def test_an_unnamed_settings_file_lends_its_connection_and_not_its_choices(bench, decoy, own_server, monkeypatch):
    home = bench.root / "installation" / "settings.json"
    home.parent.mkdir()
    home.write_text(json.dumps({"OUROBOROS_MAX_ROUNDS": 3, "OPENROUTER_API_KEY": "synthetic-key"}), encoding="utf-8")
    monkeypatch.setattr(swe, "caller_settings_path", lambda raw: home if not raw else pathlib.Path(raw))
    ran = bench.run("--model", MODEL)
    [server] = own_server
    assert ran["code"] == 0 and server.document["OPENROUTER_API_KEY"] == "synthetic-key"
    assert ran["manifest"]["extra"]["server_observation"]["settings"]["OUROBOROS_MAX_ROUNDS"] == "unlimited"


@pytest.mark.parametrize("enabled", [True, False])
def test_pinning_a_model_keeps_the_named_panel_unchanged(bench, own_server, enabled):
    from devtools.benchmarks.common.model_slots import single_model_subagents_setting
    from ouroboros.configured_subagents import parse_configured_subagents

    roster = json.loads(single_model_subagents_setting("vendor/old", review_slots=2, review_effort="high",
                                                       review_delivery="packet"))
    roster["enabled"] = enabled
    template = {"OUROBOROS_SUBAGENTS": roster}
    (bench.here / "historical.json").write_text(json.dumps(template), encoding="utf-8")
    ran = bench.run("--model", MODEL, "--settings-path", "historical.json")
    [server] = own_server
    assert ran["code"] == 0 and server.document["OUROBOROS_MODEL"] == MODEL
    assert parse_configured_subagents(server.document["OUROBOROS_SUBAGENTS"]) == parse_configured_subagents(roster)
    rows = ran["manifest"]["extra"]["server_observation"]["settings"]["OUROBOROS_SUBAGENTS"]["rows"]
    assert [(seat["model"], seat["delivery"], seat["effort"]) for seat in rows if seat["reviews"]] == [
        ("vendor/old", "packet", "high"), ("vendor/old", "packet", "high")]


@pytest.mark.parametrize("flags, says", [
    (("--settings-path", "missing.json"), "names no file"),
    (("--settings-path", "broken.json"), "cannot be read"),
    (("--model", MODEL, "--isolated-data-root", "lived-in"), "no benchmark created it"),
    (("--model", "claudexor::codex=gpt-synthetic"), "--url"),
])
def test_a_request_the_run_cannot_honour_starts_no_server_and_sends_no_task(bench, decoy, own_server, flags, says):
    (bench.here / "broken.json").write_text("{", encoding="utf-8")
    lived_in = bench.here / "lived-in" / "notes.txt"
    lived_in.parent.mkdir()
    lived_in.write_text("mine", encoding="utf-8")
    ran = bench.run(*flags)
    assert isinstance(ran["code"], swe.ServerNotUsable) and says in str(ran["code"])
    assert (own_server, ran["calls"]) == ([], [])
    assert [row["reason_code"] for row in ran["ledger"]] == ["server_not_usable"]
    assert ran["manifest"]["extra"]["server_observation"] == {"available": False, "reason": "no_task_reached_a_server"}
    assert [p.name for p in lived_in.parent.iterdir()] == ["notes.txt"] and lived_in.read_text(encoding="utf-8") == "mine"


@pytest.mark.parametrize("flags", [("--url", "http://127.0.0.1:9", "--model", MODEL),
                                   ("--cli", "ouroboros --url http://127.0.0.1:9")])
def test_two_answers_to_which_server_are_refused(bench, flags):
    with pytest.raises(SystemExit):
        bench.run(*flags)


@pytest.mark.skipif(os.environ.get("OUROBOROS_E2E_DEEP") != "mock", reason="explicit isolated live smoke")
@pytest.mark.timeout(900)
def test_keyless_real_server_and_cli_use_the_requested_root_and_profile(bench, tmp_path):
    check_keyless_prediction(bench, tmp_path)
