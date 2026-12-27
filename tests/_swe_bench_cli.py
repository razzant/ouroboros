"""Toy checkout, stand-in CLI and isolated real CLI probe shared by SWE-bench checks."""
from __future__ import annotations

import json
import os
import pathlib
import shlex
import subprocess
import sys

from devtools.benchmarks.swe_bench import swebench_predictions as swe
from tests._benchmark_servers import MODEL

TASK_ID = "0123456789abcdef"
# Records how it was called, then answers like the CLI: a patch on stdout, the task's record in the named file.
STAND_IN_CLI = f'''
import json, os, pathlib, sys
argv = sys.argv[1:]
value = lambda flag: argv[argv.index(flag) + 1]
with open(os.environ["STAND_IN_CALLS"], "a") as fh:
    fh.write(json.dumps({{"url": value("--url"), "result": value("--result-json-out"),
                         "no_proxy": os.environ.get("no_proxy", "").split(","),
                         "env": {{k: v for k, v in os.environ.items() if k.startswith("OUROBOROS_")}}}}) + "\\n")
if pathlib.Path(value("--prompt-file")).read_text() == "fail":
    sys.exit("synthetic failure")
prompt = pathlib.Path(value("--prompt-file")).read_text()
best_effort = prompt in ("partial", "patch-unavailable")
payload = {{"task_id": "{TASK_ID}", "status": "completed", "model_execution": {{"used_model": "{MODEL}"}}}}
if best_effort:
    payload.update(outcome_axes={{"objective": {{"status": "not_evaluated"}}, "execution": {{"status": "best_effort"}}}},
                   reason_code="round_limit")
if prompt == "provider-down":
    payload.update(status="failed", outcome_axes={{"execution": {{"status": "infra_failed",
        "failure": {{"kind": "provider", "reason_code": "provider_unavailable"}}}}}})
pathlib.Path(value("--result-json-out")).write_text(json.dumps(payload))
patch = "diff --git a/double.py b/double.py"
if prompt not in ("patch-unavailable", "provider-down") and "--patch-out" in argv:
    pathlib.Path(value("--patch-out")).write_text(patch)
print(patch)
if best_effort or prompt == "provider-down":
    sys.exit(1)
'''


class Bench:
    """One caller's folder: relative inputs, a clean task checkout, the stand-in CLI and what it was told."""

    def __init__(self, root: pathlib.Path, monkeypatch) -> None:
        self.root, self.monkeypatch = root, monkeypatch
        self.here = root / "caller"
        task = root / "task"
        for folder in (self.here, task):
            folder.mkdir()
        (task / "double.py").write_text("def double(x):\n    return x\n", encoding="utf-8")
        for args in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@example.invalid",
                                                    "commit", "-qm", "seed"]):
            subprocess.run(["git", *args], cwd=task, check=True, capture_output=True)
        self.task, self.calls_file, self.cli = task, root / "calls.jsonl", root / "stand_in_cli.py"
        self.cli.write_text(STAND_IN_CLI, encoding="utf-8")
        monkeypatch.setenv("STAND_IN_CALLS", str(self.calls_file))
        monkeypatch.chdir(self.here)

    def run(self, *flags: str, prompts: tuple[str, ...] = ("fix",)) -> dict:
        rows = [{"instance_id": f"case{n}", "workspace_root": str(self.task), "problem_statement": prompt}
                for n, prompt in enumerate(prompts, 1)]
        (self.here / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
        self.monkeypatch.setattr(sys, "argv", [
            "swebench_predictions.py", "--allow-dirty-seed", "--input", "rows.jsonl", "--output", "out/predictions.jsonl",
            "--cli", shlex.join([sys.executable, str(self.cli)]), *flags])
        try:
            code: object = swe.main()
        except swe.ServerNotUsable as exc:
            code = exc
        out = self.here / "out"
        return {"code": code, "calls": self._lines(self.calls_file), "text": self._read(out / "predictions.jsonl.run_manifest.json"),
                "manifest": json.loads(self._read(out / "predictions.jsonl.run_manifest.json") or "{}"),
                "ledger": self._lines(out / "predictions.jsonl.ledger.jsonl"),
                "predictions": self._lines(out / "predictions.jsonl")}

    @staticmethod
    def _read(path: pathlib.Path) -> str:
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def _lines(self, path: pathlib.Path) -> list[dict]:
        return [json.loads(line) for line in self._read(path).splitlines()]


def check_keyless_prediction(bench, tmp_path):
    """Also exercised by the explicitly selected Linux server-profile suite."""
    from tests.system_e2e.harness import MOCK_SLUG, ScriptedStubModel, keyless_settings

    config = bench.here / "profile.json"
    given = bench.here / "data"
    report = bench.here / "settings-report.json"
    (bench.here / "rows.jsonl").write_text(json.dumps({"instance_id": "case1", "workspace_root": str(bench.task),
        "problem_statement": "Change double.py to return twice x."}) + "\n", encoding="utf-8")
    home = tmp_path / "home"
    home.mkdir()
    env = {"PATH": os.environ["PATH"], "HOME": str(home), "USERPROFILE": str(home), "TMPDIR": str(tmp_path),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": str(swe.REPO_ROOT), "GIT_CONFIG_NOSYSTEM": "1",
           "NO_PROXY": "localhost,127.0.0.1", "OUROBOROS_URL": "http://127.0.0.1:1"}
    with ScriptedStubModel([{"tool": "write_file", "arguments": {"path": "double.py",
                          "content": "def double(x):\n    return 2 * x\n"}}]) as stub:
        document = keyless_settings(stub, OUROBOROS_CONTEXT_MODE_AUTO_LOW="false", OUROBOROS_RUNTIME_MODE="advanced",
                                    OUROBOROS_MAX_ROUNDS="17")
        config.write_text(json.dumps(document), encoding="utf-8")
        assert stub.base_url.startswith("http://127.0.0.1:")
        ran = subprocess.run([sys.executable, "-m", swe.__name__, "--allow-dirty-seed", "--input", "rows.jsonl",
                              "--output", "out/predictions.jsonl", "--timeout", "180", "--server-ready-timeout", "90",
                              "--model", MOCK_SLUG, "--settings-path", config.name, "--isolated-data-root", given.name,
                              "--report-output", report.name], cwd=bench.here, env=env,
                             capture_output=True, text=True, timeout=850)
        for log in bench.here.glob("out/predictions.jsonl.server/*/server.log"):
            if ran.returncode:
                print(log.read_text(encoding="utf-8", errors="replace")[-5000:])
        assert ran.returncode == 0, ran.stderr
        assert stub.script_consumed() and stub.calls
    observed = json.loads(report.read_text())
    extra = json.loads((bench.here / "out/predictions.jsonl.run_manifest.json").read_text())["extra"]
    [row] = bench._lines(bench.here / "out/predictions.jsonl.ledger.jsonl")
    [prediction] = bench._lines(bench.here / "out/predictions.jsonl")
    assert "return 2 * x" in prediction["model_patch"]
    assert row["details"]["task_receipt"]["used_model_is_the_pinned_one"] is True
    server = observed["server_observation"]
    assert (server["serves_expected_data_root"], server["running_runtime_mode"], server["refuse"]) == (True, "advanced", [])
    assert (server["settings"]["OUROBOROS_CONTEXT_MODE"], server["settings"]["OUROBOROS_MAX_ROUNDS"]) == ("low", 17)
    assert given.is_dir() and extra["server_url"].startswith("http://127.0.0.1:")
    assert extra["server_url"] not in report.read_text() and observed["server_stop_unconfirmed"] == 0
