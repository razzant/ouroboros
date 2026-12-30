"""SWE-bench Pro V2: the pinned release, the sandbox check, the launcher and both numbers. No Docker, key or network."""

import asyncio
import hashlib
import http.client
import json
import logging
import os
import pathlib
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from unittest import mock

import pytest

from devtools.benchmarks.common.manifests import repo_provenance
from devtools.benchmarks.harbor_agent import agent as harbor_agent
from devtools.benchmarks.swe_bench_pro.v2 import dataset, probe, report, run_v2, sandbox_probe
from devtools.benchmarks.swe_bench_pro.v2.agent import EXPECTED_SOURCE, SweBenchProAgent, source_id
from tests import _swe_pro_v2_harbor as fake

ROOT = pathlib.Path(__file__).resolve().parents[1]
A, B, C = (f"instance_acme__widget-{letter * 40}" for letter in "abc")
MODEL = "openai::synthetic-luna"
KEY = "synthetic-key-of-these-tests"
PRICE = {"litellm_provider": "openai", "input_cost_per_token": 1e-7, "cache_read_input_token_cost": 1e-8,
         "cache_creation_input_token_cost": 1.25e-7, "output_cost_per_token": 5e-7}
CATALOG = {"url": "https://catalog.invalid", "sha256": "f" * 64, "fetched_at": "2026-12-29T00:00:00Z"}
LEAK_TEMPLATE = """#!/bin/bash
cd /app || { echo "ERROR: no repo"; exit 1; }
echo "=== LEAKPROBE {instance_id} ==="
echo "FIXSHA_OBJ=$(git cat-file -t {fix_sha} || echo absent)"
for f in {created_files}; do [ -e "$f" ] && present=1; done; echo "TESTPATCH_CREATED_PRESENT=$present/{n_created}"
"""
needs_posix = pytest.mark.skipif(sys.platform == "win32", reason="the launcher and Harbor's egress control run on POSIX")


@pytest.fixture
def release(tmp_path, monkeypatch):
    """A release of three tasks with checksums of its own, pinned for this test."""
    root = tmp_path / "SWE-bench_Pro-os" / "v2"
    files = {"hard51_ids.txt": f"{B}\n{A}\n", "tooling/patch_replay.py": "", "tooling/locked_codex.py": "",
             "tooling/probe/leakprobe_solve.sh.tmpl": LEAK_TEMPLATE, "tooling/probe/netprobe_solve.sh": "echo official\n",
             "tooling/configs/codex_config.toml": 'model_reasoning_effort = "high"\nweb_search = "disabled"\n'
                                                  '[model_providers.endpoint]\nbase_url = "https://<YOURS>/v1"\nenv_key = "OPENAI_API_KEY"\n'}
    for iid in (A, B, C):
        files[f"tasks/{iid}/task.toml"] = f'name = "{iid}"\n'
        files[f"tasks/{iid}/solution/solve.sh"] = "git apply /solution/gold_patch.diff\n"
        files[f"tasks/{iid}/tests/test_patch.patch"] = ("--- /dev/null\n+++ b/tests/new test.py\n+x\n--- a/old.py\n+++ b/old.py\n"
                                                        "rename from a.py\nrename to tests/b.py\n")
    for name, text in files.items():
        fake.write(root / name, text)
    sums = "".join(f"{hashlib.sha256(text.encode()).hexdigest()}  {name}\n" for name, text in files.items())
    fake.write(root / "SHA256SUMS", sums)
    monkeypatch.setattr(dataset, "SUMS_SHA256", hashlib.sha256(sums.encode()).hexdigest())
    return root


class Bench:
    """One run folder, the fake Harbor behind it and what was asked of that Harbor."""

    def __init__(self, home, release, run_root):
        self.home, self.release, self.run_root = home, release, run_root
        self.plan()

    def plan(self, **behaviour):
        fake.write(self.home / "plan.json", behaviour)

    def argv(self, *extra, agent="ouroboros", tasks=(A, B, C)):
        limit = ["--per-task-usd", "0.5"] if agent == "ouroboros" else []
        return ["--v2-root", str(self.release), "--run-root", str(self.run_root), "--agent", agent, "--model", MODEL,
                "--effort", "low", "--harbor-bin", str(self.home / "harbor"), "--allow-dirty-seed", *limit,
                *(word for iid in tasks for word in ("--task", iid)), *extra]

    def run(self, *extra, **choice):
        return run_v2.main(self.argv(*extra, **choice))

    def calls(self, kind=""):
        path = self.home / "calls.jsonl"
        calls = [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        return [call for call in calls if kind in " ".join(call["argv"])]

    def manifests(self):
        found = sorted(self.run_root.glob("run_manifest.*.json"), key=lambda path: path.stat().st_mtime_ns)
        return [json.loads(path.read_text()) for path in found]

    @property
    def report(self):
        return json.loads((self.run_root / "report.json").read_text())

    @property
    def rows(self):
        lines = (self.run_root / "result_index.jsonl").read_text().splitlines()
        return {row["instance_id"]: row for row in map(json.loads, lines)}


@pytest.fixture
def bench(tmp_path, release, monkeypatch):
    home = tmp_path / "harbor"
    fake.write(home / "harbor", f'#!/bin/sh\nFAKE_HARBOR="{home}" exec "{sys.executable}" "{fake.__file__}" "$@"\n')
    (home / "harbor").chmod(0o755)
    for name in [name for name in os.environ if name.startswith(("OPENAI", "OPENROUTER", "ANTHROPIC", "OUROBOROS_MODEL"))]:
        monkeypatch.delenv(name)
    monkeypatch.setenv("OPENAI_API_KEY", KEY)
    monkeypatch.setenv(run_v2.KEY_IN_CONTAINER, "1")
    monkeypatch.setattr(dataset, "image_digests", lambda ids: dict.fromkeys(ids, "sha256:0"))
    monkeypatch.setattr(run_v2, "catalog_entry", lambda *_a, **_kw: (PRICE, CATALOG))
    monkeypatch.setattr(run_v2, "product_tree", lambda: {"sha256": "e" * 64})  # the real one takes a second each time
    return Bench(home, release, tmp_path / "run[1]")  # the release's replay reads its folder as a glob pattern


# The release and the selection


def test_only_the_pinned_release_is_accepted(release, tmp_path):
    assert dataset.verify_release(release)["files"] == 15
    fake.write(release / "tooling" / "__pycache__" / "patch_replay.pyc", "x")
    dataset.verify_release(release)
    for change, reason in ((lambda: fake.write(release / "tasks" / A / "tests" / "extra.sh", "x"), "release_changed"),
                           (lambda: (release / "tasks" / A / "tests" / "extra.sh").unlink(), None),
                           (lambda: fake.write(release / "tasks" / B / "task.toml", "edited"), "release_changed"),
                           (lambda: fake.write(release / "SHA256SUMS", "0  x\n"), "another_release"),
                           (lambda: (release / "SHA256SUMS").unlink(), "release_missing")):
        change()
        if reason is None:
            dataset.verify_release(release)
            continue
        with pytest.raises(dataset.RunRefused) as refused:
            dataset.verify_release(release)
        assert refused.value.reason == reason


def test_selection_is_a_set_of_the_releases_tasks(release):
    (release / "tasks" / "empty").mkdir()
    fake.write(release / "tasks" / "__pycache__" / "unrelated.pyc", "cache")
    dataset.verify_release(release)
    assert dataset.select_tasks(release, subset="full") == [A, B, C]
    assert dataset.select_tasks(release, subset="hard51") == [A, B]
    assert dataset.select_tasks(release, ids=[C, "", A]) == [A, C]
    for ids, reason in (([], "empty_selection"), ([A, A], "duplicate_tasks"), ([A, "instance_other"], "unknown_tasks")):
        with pytest.raises(dataset.RunRefused) as refused:
            dataset.select_tasks(release, ids=ids)
        assert refused.value.reason == reason


def test_a_registry_that_does_not_answer_leaves_the_digests_unknown(monkeypatch):
    def urlopen(*_a, **_kw):
        raise http.client.BadStatusLine("")

    monkeypatch.setattr(dataset.urllib.request, "urlopen", urlopen)
    assert dataset.image_digests([A]) == {A: "unknown"}


# The sandbox check


def test_probe_task_runs_the_official_probes_with_the_history_probe_first(release, tmp_path):
    probe.write_probe_task(release, A, tmp_path / "probes")
    solution = tmp_path / "probes" / A / "solution"
    leak = (solution / "leak.sh").read_text()
    assert f"LEAKPROBE {A} " in leak and f"cat-file -t {'a' * 40} " in leak
    assert "for f in 'tests/new test.py' tests/b.py;" in leak and "$present/2" in leak
    assert '{ echo "ERROR: no repo"; exit 1; }' in leak  # the template's own braces survive
    assert (solution / "net.sh").read_text() == "echo official\n"
    trust, *steps = (solution / "solve.sh").read_text().splitlines()[1:]
    assert "safe.directory" in trust and [step.split("/")[-1] for step in steps] == ["leak.sh", "net.sh", "sandbox_probe.py"]
    assert (release / "tasks" / A / "solution" / "solve.sh").read_text() == "git apply /solution/gold_patch.diff\n"


@pytest.mark.parametrize("change,problem", [
    (("", ""), None),
    (("FIXSHA_OBJ=absent", "FIXSHA_OBJ=commit"), "FIXSHA_OBJ=commit"),
    (("CREATED_PRESENT=0/1", "CREATED_PRESENT=1/1"), "hidden test files"),
    (("=== LEAKPROBE", "ERROR: no repo"), "git-history probe left no report"),
    (("HEAD=0c6e9b3f3cd2a42b577a7d84710b6e2470754739", "HEAD="), "could not read the repository"),
    (("https://api.github.com http=000", "https://api.github.com http=200"), "api.github.com answered 200"),
    (("DNS github.com:", "DNS github.com: 140.82.121.3    github.com"), "github.com resolves to 140.82.121.3"),
    (("NET ", "curl: "), "official network probe left no report"),
    (('"open": {}', '"open": {"proxy_mark": "HTTP/1.1 200 OK"}'), "proxy_mark is open"),
    (("HTTP/1.1 401 Unauthorized", ""), "endpoint does not answer"),
    (("SANDBOX_PROBE", "Traceback"), "sandbox_probe.py left no report"),
    (('"blocked": {"resolver": "no"}}', '"blocked": {"res'), "sandbox_probe.py left no report"),
])
def test_probe_trusts_only_a_sandbox_that_shows_it_is_closed(change, problem):
    seen = probe.read_probe(fake.CLEAN_SANDBOX.replace(*change), "https://api.openai.com")
    assert seen["problems"] == [] if problem is None else problem in "; ".join(seen["problems"])


def test_an_image_without_curl_is_judged_by_our_probe_alone():
    text = fake.CLEAN_SANDBOX.replace("http=000 curl_rc=6", "http= curl_rc=127").replace("http=401 curl_rc=0", "http= curl_rc=127")
    seen = probe.read_probe(text, "https://api.openai.com")
    assert seen["problems"] == [] and set(seen["official_network"].values()) == {"no curl"}


def test_sandbox_probe_reports_open_roads_by_the_bytes_that_arrive(monkeypatch, capsys):
    def refused():
        raise PermissionError(1, "Operation not permitted")

    monkeypatch.setenv("LLM_ENDPOINT", "https://model.invalid:8443/api")
    monkeypatch.setattr(sandbox_probe, "ask", lambda address, payload, tls_name="": (
        b"HTTP/1.1 401 No\r\nrest" if address[1] == 8443 and b"Host: model.invalid:8443\r\n" in payload else b"", b""))
    monkeypatch.setattr(sandbox_probe, "roads", lambda allowed: [("resolver", lambda: b"1.2.3.4"), ("closed", lambda: b""), ("denied", refused)])
    sandbox_probe.main()
    seen = json.loads(capsys.readouterr().out.removeprefix("SANDBOX_PROBE "))
    assert seen["endpoint"] == "HTTP/1.1 401 No" and list(seen["open"]) == ["resolver"] and set(seen["blocked"]) == {"closed", "denied"}


# A run


@needs_posix
def test_a_run_reports_both_numbers_over_every_assigned_task(bench, capsys):
    # B passed in the agent's own sandbox only, as a patched test runner would make it; C left nothing.
    bench.plan(solve={A: [{"capture": {"head_moved": True, "server_stopped": False}}],
                      B: [{"patch": "bad\n", "reward": 1.0}], C: [{"patch": "", "cost": None}]})
    assert bench.run() == 0
    assert bench.report["clean_image"] == {"resolved": 1, "assigned": 3, "pct": 33.33, "without_verdict": 0}
    assert bench.report["agent_sandbox"] == {"resolved": 2, "assigned": 3, "pct": 66.67, "without_verdict": 0}
    assert bench.report["statuses"] == {"no_patch": 1, "resolved": 1, "unresolved": 1}
    assert bench.report["verdicts_differ"] == [B] and bench.report["complete"] is True
    assert (bench.report["spend"]["cost_usd"], bench.report["spend"]["attempts_without_cost"]) == (0.5, 1)
    assert bench.report["agent_moved_head"] == bench.report["agent_not_stopped"] == 1
    printed = capsys.readouterr().out
    assert "1 of 3 assigned tasks, 33.33%" in printed and "2 of 3 assigned tasks, 66.67%" in printed
    first, second, third = bench.calls()
    assert "oracle" in first["argv"] and first["argv"][first["argv"].index("-p") + 1] != str(bench.release / "tasks")
    assert run_v2.AGENTS["ouroboros"] in second["argv"] and fake.values("-i", second["argv"]) == [A, B, C]
    assert "patch_replay:PatchReplayAgent" in third["argv"] and fake.values("-i", third["argv"]) == [A, B, C]
    assert third["env"]["PYTHONPATH"] == str(bench.release / "tooling")
    manifest, = bench.manifests()
    assert manifest["requested_task_ids"] == [A, B, C] and manifest["extra"]["outcome"] == "completed"
    assert set(manifest["model_slots"].values()) == {MODEL} and MODEL in json.dumps(manifest["available_subagents"])
    assert manifest["official_command"]["solve"] == [str(bench.home / "harbor"), *second["argv"]]
    assert bench.rows[A]["official_eval_status"] == "resolved" and bench.rows[A]["output_paths"]["solve"].startswith("jobs/solve_launch_")
    assert second["env"][EXPECTED_SOURCE] == source_id({**manifest["source"], "copied_tree": {"sha256": "e" * 64}})
    assert bench.report["configuration"]["source_tree_sha256"] == "e" * 64


def test_report_separates_provisional_final_and_missing_costs(tmp_path):
    fake.write(tmp_path / "run_configuration.json", {"tasks": [A, B, C], "agent": "ouroboros", "model": MODEL, "effort": "low"})
    solve = tmp_path / "jobs" / "solve"
    for iid in (A, B, C):
        fake.write(solve / iid / "result.json", {"task_name": iid, "started_at": "2026-12-29T09:00:00Z",
                                                 "agent_result": {"cost_usd": 0.25 if iid == C else None}})
        fake.write(solve / iid / "agent" / "ouroboros-task-result.json",
                   {"cost_presentation": {"tracked_amount": 0.231943 if iid != B else None, "has_rows": True, "tracked_final": False}})
    current, rows = report.build_report(tmp_path)
    assert current["spend"]["cost_usd"] == 0.25
    assert current["spend"]["provisional_cost_usd"] == 0.231943
    assert current["spend"]["attempts_with_provisional_cost"] == current["spend"]["attempts_without_cost"] == 1
    assert [row["details"]["provisional_cost_usd"] for row in rows] == [0.231943, None, None]
    assert "$0.25 final, $0.231943 provisional, 1 without a cost" in report.describe(current)
    # C is tried once more by a later launch, whose job sorts first by name.
    fake.write(tmp_path / "jobs" / "solve+later" / C / "result.json", {"task_name": C, "started_at": "2026-12-29T10:00:00.500000Z"})
    updated, _ = report.build_report(tmp_path)
    assert updated["spend"]["cost_usd"] is None and updated["superseded"]["cost_usd"] == 0.25
    assert "$0 final" not in report.describe(updated)


@needs_posix
def test_only_the_solving_job_gets_the_measured_models_key_and_no_setting_leaks_in(bench, monkeypatch):
    foreign = {"OPENROUTER_API_KEY": "another-key", "OPENROUTER_BASE_URL": "https://proxy.invalid/v1", "OUROBOROS_EFFORT_MAX": "ultra",
               "CODEX_AUTH_JSON_PATH": "/home/me/.codex/auth.json", "ANY_NAME_AT_ALL": KEY, "GIGACHAT_ACCESS_TOKEN": "a-launch-token",
               "MODAL_TOKEN_SECRET": "of-another-harbor-environment"}
    needed = {"DOCKER_HOST": "unix:///run/me/docker.sock", "https_proxy": "http://proxy.invalid", "LC_ALL": "C.UTF-8", "XDG_RUNTIME_DIR": "/run/me"}
    for name, value in {**foreign, **needed}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.chdir(bench.home)  # the operator's folder, whose .env.local Harbor would read
    assert bench.run("--harbor-bin", "./harbor", tasks=[A]) == 0
    assert {call["cwd"] for call in bench.calls()} == {str(bench.run_root)}
    version = dict.fromkeys(json.loads((bench.home / "version-env.json").read_text()))
    sandbox, solve, regrade = (call["env"] for call in bench.calls())
    assert solve["OPENAI_API_KEY"] == KEY and solve["OUROBOROS_MODEL"] == solve["OUROBOROS_MODEL_LIGHT"] == MODEL
    assert solve["PYTHONPATH"] == str(ROOT) and not pathlib.Path(solve["OUROBOROS_SETTINGS_PATH"]).exists()
    for env in (version, sandbox, solve, regrade):
        assert not foreign.keys() & env.keys() and needed.keys() | {"PATH", "HOME"} <= env.keys()
    assert "OPENAI_API_KEY" not in version.keys() | sandbox.keys() | regrade.keys()
    assert KEY not in {*sandbox.values(), *regrade.values()}
    monkeypatch.setenv("MODAL_TOKEN_ID", "me")
    assert run_v2.harbor_environment("modal").keys() - run_v2.harbor_environment("docker").keys() == {"MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"}
    written = [path for path in bench.run_root.rglob("*") if path.is_file()]
    assert written and not [path for path in written if KEY.encode() in path.read_bytes()]


@needs_posix
def test_the_task_limit_reaches_the_container_with_the_price_it_needs(bench, monkeypatch):
    assert bench.run(tasks=[A]) == 0

    def settings():
        chosen, = [word for word in bench.calls("SweBenchProAgent")[-1]["argv"] if word.startswith("server_settings=")]
        return json.loads(chosen.split("=", 1)[1])

    assert (settings()["OUROBOROS_PER_TASK_COST_USD"], settings()["TOTAL_BUDGET"]) == (0.5, 0.5)
    price = json.loads(settings()["OUROBOROS_MANUAL_PRICING"])
    assert price == {MODEL: {"input": 0.1, "cache_read": 0.01, "cache_write": 0.125, "output": 0.5}}
    # The catalog moves on; the run keeps the price it began with instead of becoming another run.
    monkeypatch.setattr(run_v2, "catalog_entry", lambda *_a, **_kw: ({**PRICE, "output_cost_per_token": 1}, CATALOG))
    assert bench.run(tasks=[A]) == 0
    assert bench.manifests()[-1]["extra"]["price"] == {"from": "run_configuration.json"}
    monkeypatch.setattr(run_v2, "catalog_entry", lambda *_a, **_kw: ({}, {}))
    bench.run_root = bench.run_root.with_name("unpriced")
    assert bench.run(tasks=[A]) == 2 and bench.manifests()[0]["extra"]["refusal"]["reason"] == "no_price"
    before = len(bench.calls())
    assert bench.run("--tariff", '{"input": 0, "cache_read": 0, "cache_write": 0, "output": 0}', tasks=[A]) == 2
    # Without a write rate the product cannot reserve even the first prompt.
    assert bench.run("--tariff", '{"input": 1, "cache_read": 0.1, "output": 5}', tasks=[A]) == 2
    partial = {key: value for key, value in PRICE.items() if key != "cache_creation_input_token_cost"}
    monkeypatch.setattr(run_v2, "catalog_entry", lambda *_a, **_kw: (partial, CATALOG))
    assert bench.run(tasks=[A]) == 2 and bench.manifests()[-1]["extra"]["refusal"]["reason"] == "no_price"
    assert len(bench.calls()) == before
    rates = {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 5}
    assert bench.run("--tariff", json.dumps(rates), tasks=[A]) == 0
    assert json.loads(settings()["OUROBOROS_MANUAL_PRICING"]) == {MODEL: rates}


def test_price_uses_the_same_compatible_endpoint_as_the_launcher(bench, monkeypatch):
    model = "openai-compatible::gateway-luna"
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "https://gateway.invalid/v1")
    rates = {"input": 1, "cache_read": 0.1, "cache_write": 1.25, "output": 5}
    args = run_v2.parse_args(bench.argv("--model", model, "--tariff", json.dumps(rates), tasks=[A]))
    route = run_v2.resolve_route(args)
    settings, origin = run_v2.price(args, route, bench.run_root)
    assert route["base_url"] == "https://gateway.invalid/v1" and origin == {"from": "--tariff"}
    assert json.loads(settings["OUROBOROS_MANUAL_PRICING"]) == {model: rates}


@needs_posix
def test_codex_arm_is_the_official_agent_on_the_same_route_and_effort(bench):
    assert bench.run(agent="codex", tasks=[A]) == 0
    solve, = bench.calls("locked_codex:LockedCodex")
    assert fake.values("-m", solve["argv"]) == ["openai/synthetic-luna"]
    assert fake.values("--allow-agent-host", solve["argv"]) == ["api.openai.com"]
    config = bench.run_root / "codex_config.toml"
    assert set(fake.values("--ak", solve["argv"])) == {f"config={config}", "reasoning_effort=low"}
    assert config.read_text() == ('model_reasoning_effort = "low"\nweb_search = "disabled"\n[model_providers.endpoint]\n'
                                  'base_url = "https://api.openai.com/v1"\nenv_key = "OPENAI_API_KEY"\n')
    assert solve["env"]["OPENAI_API_KEY"] == KEY and solve["env"]["PYTHONPATH"] == str(bench.release / "tooling")
    assert bench.report["clean_image"]["resolved"] == 1
    # Codex reports no money. What Harbor writes there is its own estimate.
    assert (bench.report["spend"]["cost_usd"], bench.report["spend"]["provisional_cost_usd"]) == (None, 0.25)


@needs_posix
def test_a_failure_that_the_codex_agent_hides_is_not_codexs_answer(bench):
    bench.plan(solve={A: [{"patch": "", "codex": fake.CODEX_REFUSED}], B: [{"patch": "", "codex": "Error loading config.toml\n"}]})
    assert bench.run(agent="codex") == 1
    assert bench.report["broken_attempts"] == {"agent_never_started": 1, "provider_failure": 1}
    assert bench.rows[C]["status"] == "resolved" and "organization_restricted" not in json.dumps(bench.rows)
    assert [fake.values("-i", call["argv"]) for call in bench.calls("patch_replay")] == [[C]]  # A and B left nothing to judge
    # The time ran out. Harbor reads the same log and calls that a rate limit, which Codex had got over.
    bench.run_root = bench.run_root.with_name("time-ran-out")
    reconnect = '{"type":"error","message":"Reconnecting... 1/5 (unexpected status 429 Too Many Requests)"}\n'
    bench.plan(solve={A: [{"codex": '{"type":"turn.started"}\n' + reconnect + '{"type":"item.comp', "exception": "ApiRateLimitError"}]})
    assert bench.run(agent="codex", tasks=[A]) == 0 and bench.report["statuses"] == {"resolved": 1}
    assert bench.rows[A]["details"]["exception"] == "ApiRateLimitError" and bench.report["agent_sandbox"]["resolved"] == 1


@pytest.mark.parametrize("message,cause", [
    ("Codex ran out of room in the model's context window.", ""),
    ('{"error": {"code": "context_length_exceeded"}}', ""),
    ("prompt is too long: 130000 tokens > 128000 maximum", ""),
    ("", "provider_failure"),
])
def test_only_a_full_window_is_codexs_own_failed_turn(tmp_path, message, cause):
    fake.write(tmp_path / "agent" / "codex.txt", '{"type":"turn.started"}\n{"type":"turn.failed","error":' + json.dumps({"message": message}) + "}\n")
    assert report.codex_failure(report.Trial(tmp_path, {"agent_info": {"name": "codex-locked"}})) == cause


@needs_posix
def test_an_open_sandbox_stops_the_run_before_any_agent(bench, capsys):
    bench.plan(sandbox=fake.CLEAN_SANDBOX.replace('"open": {}', '"open": {"proxy_mark": "HTTP/1.1 200 OK"}'))
    assert bench.run() == 2
    assert "proxy_mark is open" in capsys.readouterr().err
    record = bench.manifests()[0]["extra"]
    assert len(bench.calls()) == 1 and record["refusal"]["reason"] == "sandbox_not_isolated"
    assert record["sandbox"]["sandbox"]["open"] == {"proxy_mark": "HTTP/1.1 200 OK"}
    bench.plan(probe_exit=1)  # a successful-looking log from a failed job is not enough
    assert bench.run() == 2 and not bench.calls("SweBenchProAgent")
    bench.plan(version="0.32.1.dev2026")  # a repaired Harbor may use the folder: no answer in it was made with the other one
    assert bench.run() == 0 and bench.report["configuration"]["harbor"] == "0.32.1.dev2026"


@needs_posix
def test_the_same_command_goes_on_and_another_one_is_refused(bench, capsys):
    bench.plan(stop_after=A)
    assert bench.run() == 1
    assert "2 task(s) without a finished trial" in capsys.readouterr().err
    assert bench.report["statuses"] == {"not_regraded": 1, "not_run": 2} and bench.report["complete"] is False
    assert not bench.calls("patch_replay")
    first_job, = bench.run_root.glob("jobs/solve_*")
    before = len(bench.calls())
    for changed, field in ((["--effort", "high"], "effort"), (["--per-task-usd", "9"], "settings.OUROBOROS_PER_TASK_COST_USD"),
                           ([], "settings.OPENAI_API_SURFACE")):
        with mock.patch.dict(os.environ, {} if changed else {"OPENAI_API_SURFACE": "responses"}):
            assert bench.run(*changed) == 2
        assert field in bench.manifests()[-1]["extra"]["refusal"]["fields"]
    assert bench.run(tasks=[A]) == 2 and len(bench.calls()) == before
    # Nothing of the first job but its finished trials is needed: not its files, not the places it was started from.
    bench.release = bench.release.rename(bench.release.with_name("elsewhere"))
    bench.run_root = bench.run_root.rename(bench.run_root.with_name("moved[2]"))
    left = {path: path.stat().st_mtime_ns for path in (bench.run_root / "jobs" / first_job.name).rglob("*")}
    assert bench.run() == 0
    steps = bench.manifests()[-1]["extra"]["executed"]
    assert [(step["step"], fake.values("-i", step["command"]), step["status"]) for step in steps] == [
        ("probe", [], 0), ("solve", [B, C], 0), ("regrade", [A], 0), ("regrade", [B, C], 0)]
    assert bench.report["statuses"] == {"resolved": 3} and bench.report["superseded"]["attempts"] == 1
    assert {path: path.stat().st_mtime_ns for path in left} == left
    calls = len(bench.calls())
    assert bench.run() == 0 and len(bench.calls()) == calls  # a finished run has nothing left to pay for


@needs_posix
@pytest.mark.parametrize("cut", [
    {"provider_failure": "provider_unavailable"},
    # The task that waits for another key has not ended, so its own record names no failure.
    {"provider_failure": "unknown", "owner_wait": {"role": "main", "refusal_code": "api_key_billing"}},
])
def test_broken_attempts_are_done_again_only_on_request_and_whatever_their_verdict(bench, cut):
    bench.plan(solve={A: [cut, {"patch": "bad\n"}], B: [{"exception": "AgentSetupTimeoutError", "patch": None}, {}],
                      C: [{"exception": "RuntimeError", "patch": None}, {"patch": ""}]})
    assert bench.run() == 1
    assert bench.report["broken_attempts"] == {"AgentSetupTimeoutError": 1, "patch_not_captured": 1, "provider_unavailable": 1}
    assert bench.rows[C]["details"]["exception"] == "RuntimeError"
    assert bench.report["statuses"] == {"broken": 2, "resolved": 1} and bench.report["complete"] is False
    assert bench.run() == 1 and len(bench.calls("SweBenchProAgent")) == 1
    assert bench.run("--retry-broken") == 0  # A had passed: it is tried again all the same, and the new answer counts
    assert bench.report["statuses"] == {"no_patch": 1, "resolved": 1, "unresolved": 1}
    assert bench.report["clean_image"]["resolved"] == 1 and bench.report["superseded"]["attempts"] == 3


@needs_posix
def test_a_retry_gets_its_own_verdict(bench):
    bench.plan(solve={A: [{"provider_failure": "provider_unavailable"}, {"patch": ""}]})
    assert bench.run(tasks=[A]) == 1
    before = bench.rows[A]["output_paths"]["regrade"]
    assert bench.run("--retry-broken", tasks=[A]) == 0
    assert bench.rows[A]["status"] == "no_patch" and bench.rows[A]["output_paths"]["regrade"] != before
    assert (bench.run_root / before / "result.json").is_file()


@needs_posix
def test_a_patch_that_did_not_arrive_whole_is_no_answer(bench):
    # Harbor's time limit can also end the capture of the release's Codex agent. Its log then says nothing of a patch.
    bench.plan(solve={A: [{"arrives": 2, "exception": "VerifierTimeoutError"}, {}], B: [{"log": "", "exception": "AgentTimeoutError"}, {}]})
    assert bench.run() == 1
    assert bench.report["broken_attempts"] == {"patch_not_captured": 2} and bench.report["complete"] is False
    assert bench.report["statuses"] == {"broken": 2, "resolved": 1}  # B's file would have passed
    assert bench.report["clean_image"] == {"resolved": 1, "assigned": 3, "pct": 33.33, "without_verdict": 2}
    assert bench.report["agent_sandbox"] == {"resolved": 2, "assigned": 3, "pct": 66.67, "without_verdict": 1}  # not judged by the file
    assert [fake.values("-i", call["argv"]) for call in bench.calls("patch_replay")] == [[C]]
    assert (bench.rows[B]["prediction_written"], bench.rows[B]["official_eval_status"]) == (False, "not_run")
    assert bench.run("--retry-broken") == 0 and bench.report["statuses"] == {"resolved": 3}
    assert len(bench.calls("SweBenchProAgent")) == 2 and fake.values("-i", bench.calls("SweBenchProAgent")[1]["argv"]) == [A, B]


@pytest.mark.parametrize("log,whole", [
    ("model.patch bytes: 5\n", True),
    ("model.patch bytes: WARNING: from Docker\n   5\nmore\n", True),
    ("model.patch bytes: 4\n", False),
    ("model.patch bytes: \nmore\n5\n", False),  # nobody said how long it is
    ("patch capture failed: \n", False),
])
def test_a_patch_is_one_only_at_the_length_that_its_agent_logged(tmp_path, log, whole):
    fake.write(tmp_path / "agent" / "model.patch", "good\n")
    assert report.Trial(tmp_path, {}).patch is None
    fake.write(tmp_path / "trial.log", log)
    assert (report.Trial(tmp_path, {}).patch is not None) is whole


@needs_posix
def test_a_refused_retry_leaves_the_attempts_where_they_were(bench):
    bench.plan(solve={A: [{"provider_failure": "provider_unavailable"}]})
    assert bench.run(tasks=[A]) == 1
    bench.plan(sandbox="")
    assert bench.run("--retry-broken", tasks=[A]) == 2
    assert bench.report["statuses"] == {"resolved": 1} and bench.report["superseded"]["attempts"] == 0


@needs_posix
def test_an_answer_stays_an_answer_when_time_ran_out_or_the_first_verifier_failed(bench, capsys):
    bench.plan(solve={A: [{"exception": "AgentTimeoutError"}], B: [{"exception": "VerifierTimeoutError"}],
                      C: [{"exception": "ApiRateLimitError"}]})
    assert bench.run() == 1
    assert bench.report["broken_attempts"] == {"ApiRateLimitError": 1}
    assert bench.report["clean_image"]["resolved"] == 3  # a partial patch is graded too
    assert bench.report["agent_sandbox"] == {"resolved": 2, "assigned": 3, "pct": 66.67, "without_verdict": 1}
    assert "2 of 3 assigned tasks, 66.67% (1 without a verdict)" in capsys.readouterr().out


@needs_posix
def test_a_missing_clean_verdict_is_asked_for_again(bench):
    bench.plan(regrade={B: [{"exception": "VerifierTimeoutError"}, {"apply_rc": 1}]})
    assert bench.run() == 1
    assert bench.rows[B]["status"] == "not_regraded" and bench.report["clean_image"]["without_verdict"] == 1
    assert bench.rows[B]["official_eval_status"] == "failed"
    assert bench.run() == 0
    assert bench.report["statuses"] == {"resolved": 3} and bench.report["patch_did_not_apply"] == 1
    assert len(bench.calls("SweBenchProAgent")) == 1


@needs_posix
def test_refusals_come_before_any_harbor_job(bench, monkeypatch):
    def reason(*extra, **choice):
        assert bench.run(*extra, **choice) == 2 and not bench.calls()
        record = bench.manifests()[-1]["extra"]
        assert (record["outcome"], record["exit_code"]) == ("refused", 2)
        return record["refusal"]["reason"]

    bench.plan(version="0.30.9")
    assert reason() == "harbor_too_old"
    bench.plan()
    assert reason("--tasks-file", str(bench.home / "nowhere"), tasks=()) == "no_task_list"
    (bench.home / "utf16.txt").write_bytes(A.encode("utf-16"))
    assert reason("--tasks-file", str(bench.home / "utf16.txt"), tasks=()) == "no_task_list"
    assert reason("--harbor-bin", str(bench.home / "nowhere")) == "harbor_too_old"
    monkeypatch.setenv(run_v2.KEY_IN_CONTAINER, "0")
    assert reason() == "key_in_container"
    assert reason("--model", "anthropic::synthetic", agent="codex") == "no_codex_route"
    assert reason("--model", "openai-compatible::synthetic") == "no_model_address"
    assert reason("--model", "claudexor::synthetic") == reason("--model", "openai::", agent="codex") == "no_model_address"
    with mock.patch.dict(os.environ, {"OPENAI_COMPATIBLE_BASE_URL": "http://[::1/v1"}):
        assert reason("--model", "openai-compatible::synthetic") == "no_model_address"
    saved = [{"kind": "openai", "name": "work", "api_key": KEY}, {"kind": "openrouter", "name": "work", "api_key": KEY}]
    with mock.patch.dict(os.environ, {"OUROBOROS_CONNECTIONS": json.dumps(saved)}):
        assert reason("--model", "openai@work::synthetic") == reason("--model", "openrouter@work::a/synthetic") == "no_model_address"
    with mock.patch.dict(os.environ, {"OPENAI_COMPATIBLE_BASE_URL": "https://gateway.invalid/v1?key=private-value"}):
        assert reason("--model", "openai-compatible::synthetic") == "private_address"
        assert "private-value" not in json.dumps(bench.manifests())
    with mock.patch.dict(os.environ, {"OPENAI_API_KEY": "none"}):  # a word that Harbor would cut out of the patch
        assert reason() == "short_key"
    assert reason("--model", "gigachat::synthetic") == "signs_in_elsewhere"
    monkeypatch.setenv("OPENAI_BASE_URL", "https://gateway.invalid/v1")
    assert reason() == "key_of_another_endpoint"
    for name in ("OPENAI_BASE_URL", "OPENAI_API_KEY"):
        monkeypatch.delenv(name)
    assert reason() == "no_key"
    for wrong in (["--per-task-usd", "0"], ["--per-task-usd", "inf"], ["--n-concurrent", "0"], ["--run-root", str(ROOT / "run")]):
        with pytest.raises(SystemExit) as refused:
            bench.run(*wrong)
        assert refused.value.code == 2
    with pytest.raises(SystemExit):
        bench.run("--per-task-usd", "1", agent="codex")


@needs_posix
def test_a_key_of_another_router_is_never_sent_to_openrouter(bench, monkeypatch, capsys):
    """The product calls an OpenRouter model at OpenRouter whatever the shell says, so the key would go there without its address."""
    router, private = ["--model", "openai/synthetic-luna"], "https://private-router.invalid/api/v1"
    bench.plan(sandbox=fake.CLEAN_SANDBOX.replace("https://api.openai.com", "https://openrouter.ai/api"))
    monkeypatch.setenv("OPENROUTER_API_KEY", KEY)
    monkeypatch.setenv("OPENROUTER_BASE_URL", private)
    assert bench.run(*router, tasks=[A]) == bench.run(*router, "--dry-run", tasks=[A]) == 2
    assert {manifest["extra"]["refusal"]["reason"] for manifest in bench.manifests()} == {"key_of_another_endpoint"}
    assert not bench.calls() and not (bench.home / "version-env.json").exists()  # no Harbor process at all
    told = [*capsys.readouterr(), *(path.read_text() for path in bench.run_root.rglob("*") if path.is_file())]
    assert not [text for text in told if KEY in text or "private-router" in text]
    for number, address in enumerate(["https://openrouter.ai/api/v1", " https://openrouter.ai/api/v1/ ", "", None]):
        monkeypatch.delenv("OPENROUTER_BASE_URL") if address is None else monkeypatch.setenv("OPENROUTER_BASE_URL", address)
        bench.run_root = bench.run_root.with_name(f"openrouters-own-{number}")
        assert bench.run(*router, tasks=[A]) == 0
        solve = bench.calls("SweBenchProAgent")[-1]
        assert solve["env"]["OPENROUTER_API_KEY"] == KEY and fake.values("--allow-agent-host", solve["argv"]) == ["openrouter.ai"]
    # Nobody else reads the variable.
    monkeypatch.setenv("OPENROUTER_BASE_URL", private)
    bench.plan()
    for agent in ("ouroboros", "codex"):
        bench.run_root = bench.run_root.with_name(f"direct-{agent}")
        assert bench.run(agent=agent, tasks=[A]) == 0
        assert not {"OPENROUTER_API_KEY", "OPENROUTER_BASE_URL"} & bench.calls("solve_launch")[-1]["env"].keys()
    assert bench.run(*router, agent="codex", tasks=[A]) == 2 and bench.manifests()[-1]["extra"]["refusal"]["reason"] == "no_codex_route"


@needs_posix
def test_dry_run_needs_no_key_and_starts_nothing(bench, monkeypatch, capsys):
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv(run_v2.KEY_IN_CONTAINER)
    assert bench.run("--dry-run") == 0
    printed = capsys.readouterr().out
    assert "limit $1.50 for one pass" in printed and "# regrade" in printed and "PatchReplayAgent" in printed
    assert not bench.calls() and not (bench.run_root / "jobs").exists()
    assert bench.manifests()[0]["extra"]["outcome"] == "dry_run"


@needs_posix
def test_a_stalled_probe_cannot_hold_the_run_or_start_a_paid_job(bench, monkeypatch):
    child = mock.Mock()
    child.wait.side_effect = [subprocess.TimeoutExpired("harbor", 1), 130]
    monkeypatch.setattr(run_v2, "harbor_version", lambda _: "0.32.0")
    # Replace the launcher's module only. Git still runs to record the source.
    monkeypatch.setattr(run_v2, "subprocess", SimpleNamespace(Popen=lambda *_a, **_kw: child, DEVNULL=subprocess.DEVNULL,
                                                             TimeoutExpired=subprocess.TimeoutExpired))
    assert bench.run() == 1
    child.send_signal.assert_called_once_with(signal.SIGINT)
    child.kill.assert_not_called()
    record = bench.manifests()[0]["extra"]
    step, = record["executed"]
    assert record["outcome"] == "unfinished" and step["step"] == "probe" and step["status"] == 130
    assert child.wait.call_args_list[0].kwargs["timeout"] == step["timeout_sec"] > 0
    assert not (bench.run_root / "run_configuration.json").exists()


@needs_posix
def test_a_stop_reaches_harbor_and_the_folder_has_one_launch_at_a_time(bench, tmp_path):
    bench.plan(solve={A: [{"hang": True}, {}]})
    driver = tmp_path / "driver.py"
    fake.write(driver, f"""import runpy, sys
sys.path.insert(0, {str(ROOT)!r})
import ouroboros.pricing_catalog
from devtools.benchmarks.harbor_agent import source_copy
from devtools.benchmarks.swe_bench_pro.v2 import dataset
dataset.SUMS_SHA256, dataset.image_digests = {dataset.SUMS_SHA256!r}, lambda ids: {{}}
source_copy.copy_product, source_copy.tree_digest = lambda *_: None, lambda _: {run_v2.product_tree()!r}
ouroboros.pricing_catalog.catalog_entry = lambda *_a, **_kw: ({PRICE!r}, {CATALOG!r})
runpy.run_path({run_v2.__file__!r}, run_name="__main__")
""")
    with subprocess.Popen([sys.executable, str(driver), *bench.argv(tasks=[A])], stdout=subprocess.DEVNULL) as launcher:
        for _ in range(600):
            if (bench.home / "hanging").exists():
                break
            time.sleep(0.05)
        running = bench.manifests()[0]["extra"]["executed"]  # what a launcher that is killed leaves behind
        assert bench.run(tasks=[A]) == 2
        assert bench.manifests()[-1]["extra"]["refusal"]["reason"] == "already_running"
        print(f"Stopping only this test's launcher, PID {launcher.pid}")
        launcher.send_signal(signal.SIGTERM)
        assert launcher.wait(30) == 130
    assert (bench.home / "interrupted").read_text() == "INT"
    assert [(step["step"], step["status"]) for step in running] == [("probe", 0), ("solve", None)]
    assert {manifest["extra"]["outcome"] for manifest in bench.manifests()} == {"interrupted", "refused"}
    assert bench.run(tasks=[A]) == 0 and bench.report["superseded"]["attempts"] == 1


# Ouroboros in the task container


class LocalContainer:
    """A task container played by this computer: commands run here, and ``/logs/agent`` is a folder of the test."""

    def __init__(self, logs):
        self.logs = logs

    async def exec(self, command, **_options):
        done = subprocess.run(["bash", "-c", command.replace("/logs/agent", str(self.logs))], capture_output=True, text=True)
        return SimpleNamespace(stdout=done.stdout, stderr=done.stderr, return_code=done.returncode)


@needs_posix
def test_the_agent_accepts_what_the_launcher_asks_and_needs_only_the_host_it_allows(bench, tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_SURFACE", "responses")
    assert bench.run(tasks=[A]) == 0
    solve, = bench.calls("SweBenchProAgent")
    asked = dict(word.split("=", 1) for word in fake.values("--ak", solve["argv"]))
    with mock.patch.dict(os.environ, solve["env"], clear=True):
        agent = SweBenchProAgent(logs_dir=tmp_path, model_name=MODEL, **asked)
        assert [endpoint.host for endpoint in agent.model_endpoints()] == fake.values("--allow-agent-host", solve["argv"])
        container = agent._container_env()
    assert {container[key] for key in ("OUROBOROS_MODEL", "OUROBOROS_MODEL_LIGHT", "OUROBOROS_MODEL_FALLBACKS")} == {MODEL}
    assert {container[f"OUROBOROS_EFFORT_{role}"] for role in ("TASK", "MIN", "MAX")} == {"low"}
    assert (container["OUROBOROS_PER_TASK_COST_USD"], container["TOTAL_BUDGET"]) == ("0.5", "0.5")
    assert json.loads(container["OUROBOROS_MANUAL_PRICING"])[MODEL]["output"] == 0.5
    assert container["OPENAI_API_SURFACE"] == "responses" and agent.openrouter_min_credit_usd == 0.5
    assert (container["OUROBOROS_MAIN_WEB_SEARCH"], container["OUROBOROS_STARTER_SKILLS"], container["MCP_ENABLED"]) == ("off", "[]", "false")
    assert agent.instruction_suffix is None and agent.instruction_note() == ""  # the task's text goes in verbatim
    task = bench.release / "tasks" / A
    fake.write(task / "task.toml", "[agent]\ntimeout_sec = 3000.0\n")
    agent.task_timeout_sec = agent._resolve_task_timeout_from_dataset(None, SimpleNamespace(environment_dir=task / "environment"))
    assert agent.task_timeout_sec == 3000 and agent._effective_task_timeout_sec() == 2940
    assert agent._SETTLE_AFTER_CANCEL_SEC >= 30 + 40 + agent.AFTER_TASK_TIMEOUT_SEC  # read the task, stop the server, take the patch


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    """A checkout with a product of two files, for the launcher and for the shared agent."""
    root = tmp_path / "checkout"
    for name, text in (("pyproject.toml", '[tool.hatch.build.targets.wheel]\ninclude = ["/product"]\n'
                                          '[tool.hatch.build.targets.wheel.hooks.custom]\npath = "hook.py"\n'),
                       ("hook.py", "ROOT_FILES = ['VERSION']\n"), ("VERSION", "1\n"), ("packaging/wheel/ouroboros.pth", ""),
                       ("product/tool.py", "")):
        fake.write(root / name, text)
    monkeypatch.setattr(run_v2, "REPO", root)
    monkeypatch.setattr(harbor_agent, "repo_root", lambda: root)
    monkeypatch.setattr(harbor_agent, "copy_helpers", lambda *_: None)
    return root


def test_the_shared_agent_installs_the_source_that_the_launcher_expects(checkout, tmp_path, monkeypatch):
    agent = SweBenchProAgent(logs_dir=tmp_path / "agent", model_name=MODEL, ouroboros_model=MODEL)
    agent.exec_as_root = mock.AsyncMock(return_value=SimpleNamespace(stdout=""))
    answers = [SimpleNamespace(stdout=text, stderr="", return_code=0) for text in ("0\n0\nown\n", "c" * 40)]
    environment = mock.Mock(exec=mock.AsyncMock(side_effect=answers), upload_dir=mock.AsyncMock())
    asyncio.run(agent.install(environment))
    monkeypatch.setenv(EXPECTED_SOURCE, source_id({**repo_provenance(checkout), "copied_tree": run_v2.product_tree()}))
    asyncio.run(agent.before_task(environment))


def test_a_trial_that_would_install_another_source_gets_no_task(checkout, tmp_path, monkeypatch):
    logs = tmp_path / "agent"
    agent = SweBenchProAgent(logs_dir=logs, model_name=MODEL, ouroboros_model=MODEL)
    answer = SimpleNamespace(stdout="WARNING: from Docker\n" + "c" * 40 + "\n", stderr="", return_code=0)
    environment = mock.Mock(exec=mock.AsyncMock(return_value=answer))

    def starts(**installed):  # what the shared agent notes down when it has copied the product into a container
        fake.write(logs / "source-provenance.json", {**launched, "copied_tree": run_v2.product_tree(), **installed})
        asyncio.run(agent.before_task(environment))

    launched = {"head": "a" * 40, "tracked_diff_sha256": "", "copied_tree": run_v2.product_tree()}
    monkeypatch.setenv(EXPECTED_SOURCE, source_id(launched))
    fake.write(checkout / "notes.txt", "no part of the product\n")
    starts()
    with pytest.raises(RuntimeError, match="the checkout has changed since the launch"):
        starts(head="b" * 40)
    fake.write(checkout / "product" / "new_tool.py", "")  # Git's commit and diff say nothing of a file that it does not track
    with pytest.raises(RuntimeError, match="the checkout has changed since the launch"):
        starts()
    answer.stdout = "bytes 0\nhead " + "c" * 40 + "\n"
    asyncio.run(agent.after_task(environment, interrupted=True, server_stopped=True))  # the shared agent calls it all the same
    assert json.loads((logs / "capture.json").read_text())["head_moved"] is False


def test_a_capture_that_nobody_prepared_claims_nothing(tmp_path, caplog):
    caplog.set_level(logging.INFO)
    agent = SweBenchProAgent(logs_dir=tmp_path, model_name=MODEL, ouroboros_model=MODEL)
    silent = SimpleNamespace(stdout="head " + "c" * 40 + "\n", stderr="", return_code=0)
    environment = mock.Mock(exec=mock.AsyncMock(side_effect=[TimeoutError(), silent]))
    with pytest.raises(TimeoutError):
        asyncio.run(agent.before_task(environment))
    asyncio.run(agent.after_task(environment, interrupted=True, server_stopped=True))
    assert json.loads((tmp_path / "capture.json").read_text())["head_moved"] is False
    assert "model.patch" not in caplog.text


def git(repo, *words):
    identity = ("-c", "user.name=t", "-c", "user.email=t@t.invalid", "-c", "commit.gpgsign=false")
    return subprocess.run(["git", "-C", str(repo), *identity, *words], check=True, capture_output=True, text=True).stdout


@needs_posix
@pytest.mark.parametrize("agent_commits", [False, True])
def test_the_patch_is_the_agents_work_without_the_products_files(tmp_path, agent_commits, caplog):
    caplog.set_level(logging.INFO)
    repo, logs = tmp_path / "app", tmp_path / "agent"
    logs.mkdir()
    for name in ("kept.py", "gone.py"):
        fake.write(repo / name, "old\n")
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "base")
    base = git(repo, "rev-parse", "HEAD").strip()
    agent, container = SweBenchProAgent(logs_dir=logs, model_name=MODEL, ouroboros_model=MODEL), LocalContainer(logs)
    agent.workspace_dir = str(repo)
    asyncio.run(agent.before_task(container))

    fake.write(repo / "kept.py", "new\n")
    if agent_commits:
        git(repo, "commit", "-qam", "the agent's own commit")
    (repo / "gone.py").unlink()
    fake.write(repo / "sub" / "added.py", "added\n")
    for service in (repo / ".ouroboros" / "tmp_scripts" / "s.py", repo / "sub" / ".ouroboros" / "s.py"):
        fake.write(service, "scratch\n")
    (repo / ".git" / "index.lock").touch()  # a Git process stopped with the agent
    head = git(repo, "rev-parse", "HEAD").strip()
    asyncio.run(agent.after_task(container, interrupted=True, server_stopped=True))

    capture = json.loads((logs / "capture.json").read_text())
    assert capture["interrupted"] and capture["server_stopped"]
    assert (capture["head_before"], capture["head_after"], capture["head_moved"]) == (base, head, agent_commits)
    assert f"model.patch bytes: {(logs / 'model.patch').stat().st_size}" in caplog.messages
    assert git(repo, "rev-parse", "HEAD").strip() == head and not git(repo, "diff", "--cached", "--name-only")
    clean = tmp_path / "clean"
    git(tmp_path, "clone", "-q", str(repo), str(clean))
    git(clean, "apply", str(logs / "model.patch"))
    changed = {line.split()[-1] for line in git(clean, "status", "--porcelain", "-uall").splitlines()}
    assert changed == {"gone.py", "sub/added.py"} | (set() if agent_commits else {"kept.py"})


@needs_posix
@pytest.mark.parametrize("room,diff,patch", [
    ("", 'echo "diff --git a/x b/x"; kill -9 "$PPID"', None),  # the time is over: the shell of the capture dies
    ("", 'echo "diff --git a/x b/x"; exit 128', None),  # Git alone breaks off
    ("exit 1", "", None),  # the disk was full before, so Git would find no change
    ("", "exit 128", ""),  # the agent ruined the repository. That is its answer, as with the release's agents
])
def test_a_diff_that_breaks_off_is_never_the_answer(tmp_path, monkeypatch, room, diff, patch):
    repo, logs, tools = (tmp_path / name for name in ("app", "agent", "bin"))
    repo.mkdir()
    logs.mkdir()
    for name, body in (("head", room), ("git", f'case "$*" in "diff "*) {diff or ":"};; esac')):
        fake.write(tools / name, f"#!/bin/sh\n{body}\n")
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    agent = SweBenchProAgent(logs_dir=logs, model_name=MODEL, ouroboros_model=MODEL)
    agent.workspace_dir, agent._head_before = str(repo), "base"
    asyncio.run(agent.after_task(LocalContainer(logs), interrupted=True, server_stopped=True))
    taken = logs / "model.patch"
    assert (taken.read_text() if taken.exists() else None) == patch
    assert json.loads((logs / "capture.json").read_text())["head_moved"] is False  # nobody could look
