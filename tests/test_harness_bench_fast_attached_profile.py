"""The runner and its task wrapper both verify the same named server profile."""
from __future__ import annotations

import json
import shlex
import subprocess
import sys
from types import SimpleNamespace

import pytest

from devtools.benchmarks.common import run_profile as rp
from devtools.benchmarks.harness_bench_fast import ouroboros_cli_wrapper as wrapper
from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf
from tests._benchmark_servers import _serving


@pytest.mark.parametrize("wrapper_model", ["openai::gpt-5.5", "openai::gpt-other"])
def test_named_profile_is_verified_by_the_runner_and_wrapper(tmp_path, monkeypatch, wrapper_model):
    requested, resolved = "openai/gpt-5.5", "openai::gpt-5.5"
    address = "http://127.0.0.1:1"
    settings, run = tmp_path / "settings.json", tmp_path / "run"
    settings.write_text(json.dumps({"OUROBOROS_MODEL": requested}), encoding="utf-8")
    document, _ = rp.fresh_settings({})
    observed = _serving(document, **{key: "" for key in rp.ALL_PROVIDER_CREDENTIAL_KEYS},
                        OUROBOROS_CONNECTIONS="[]", OUROBOROS_MODEL=resolved)
    observed["/api/settings"]["OPENAI_API_KEY"] = "synthetic-masked"
    reads, sent = [], []

    def get(url, path, _timeout):
        assert url == address
        reads.append(path)
        return observed[path]

    def run_task(_args, server, **_kwargs):
        sent.append((server.base_url, server.model))
        return 0, {"returncode": 0}

    def run_harness(cmd, **_kwargs):
        cli = shlex.split(cmd[cmd.index("--cli-command") + 1])[2:]
        observed["/api/settings"]["OUROBOROS_MODEL"] = wrapper_model
        return subprocess.CompletedProcess(cmd, wrapper.main([*cli, "synthetic prompt"]))

    monkeypatch.setattr(rp, "_get", get)
    monkeypatch.setattr(hbf, "subprocess", SimpleNamespace(run=run_harness, STDOUT=subprocess.STDOUT))
    monkeypatch.setattr(wrapper, "_run_task", run_task)
    monkeypatch.setattr(sys, "argv", ["hbf", "--bench-root", str(tmp_path), "--run-root", str(run),
                                      "--allow-dirty-seed", "--url", address, "--settings-path", str(settings),
                                      "--model", requested, "--task", "one"])
    accepted = wrapper_model == resolved
    assert hbf.main() == (0 if accepted else 1)
    assert reads.count("/api/settings") == (4 if accepted else 3)
    assert sent == ([(address, resolved)] if accepted else [])
    [record] = (run / "per_task_logs").glob("*/summary.json")
    summary = json.loads(record.read_text(encoding="utf-8"))
    if accepted:
        assert summary["model"] == resolved
        assert summary["server_observation"]["model_respelling"]["OUROBOROS_MODEL"]["observed"] == resolved
    else:
        assert summary["server_observation"]["refuse"] == ["OUROBOROS_MODEL"]
