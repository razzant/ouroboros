"""Every EditBench launch keeps its manifest, paid rows and summary in a folder of its own.

Offline: the server is a loopback stand-in and the task rows are written by hand; no model is called."""
from __future__ import annotations

import json
import sys
import tempfile

import pytest

from devtools.benchmarks.common import run_profile
from devtools.benchmarks.editbench import run_editbench as bench
from tests import _benchmark_servers


class Server(_benchmark_servers.OwnServer):
    base_url = "(not started)"

    def __init__(self, clone, data_root, settings_path, *, settings_authoritative_env):
        super().__init__(clone, data_root, settings_path, settings_authoritative_env=settings_authoritative_env, stdio_path=None)


class Stopped(Exception):
    pass


@pytest.fixture
def launch(tmp_path, monkeypatch):
    """Runs one whole launch with two tasks; ``stops`` ends it after the first, ``serves`` changes what its server serves."""
    home = tmp_path / "home"
    (home / "Ouroboros" / "data").mkdir(parents=True)
    (home / "Ouroboros" / "data" / "settings.json").write_text('{"OPENROUTER_API_KEY": "FAKE-key"}', encoding="utf-8")
    for key in run_profile.ALL_PROVIDER_CREDENTIAL_KEYS:
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setattr(bench.pathlib.Path, "home", lambda: home)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(bench, "_clone_working_tree", lambda run_root: run_root / "clone")
    monkeypatch.setattr(bench, "_fixture_preflight", lambda names: ({name: {} for name in names}, []))
    monkeypatch.setattr(bench, "IsolatedServer", Server)
    serving = _benchmark_servers._serving
    monkeypatch.setattr(_benchmark_servers, "_serving", lambda document, **changes: {
        **serving(document, **changes), "/api/extensions": {"skills": []}})

    def run(model, *flags, stops=False, serves=None):
        def one_run(_server, _run_root, _data_root, task, config, idx, _timeout, measured=""):
            if stops and idx == 2:
                raise Stopped
            return {"run": f"{task}.{config}_{idx}", "task": task, "config": config, "measured": measured, "pass": True,
                    "files_matched": 1, "wall_sec": 1, "edit_tool_calls": {}, "edit_tool_errors": {},
                    "usage": {"cost_usd": 1.0, "llm_calls": 1}}

        monkeypatch.setattr(bench, "_one_run", one_run)
        monkeypatch.setattr(Server, "served", serves or {})
        monkeypatch.setattr(sys, "argv", ["run_editbench.py", "--configs", "full", "--runs", "2", "--allow-dirty-seed",
                                          "--model", model, *flags])
        return bench.main()

    return run


def _files(folder):
    return {path.name: path.read_bytes() for path in folder.iterdir() if path.is_file()}


@pytest.mark.parametrize("ending, written", [
    ("refused", {"run_manifest.json"}),
    ("stopped", {"run_manifest.json", "runs.json"}),
    ("finished", {"run_manifest.json", "runs.json", "summary.json"}),
])
def test_a_second_launch_leaves_the_first_ones_results_as_they_were(launch, tmp_path, capsys, ending, written):
    out = tmp_path / "out"
    assert launch("vendor/first", "--out", str(out)) == 0
    first = _files(out)
    assert set(first) == {"run_manifest.json", "runs.json", "summary.json"}
    assert f"results: {out}\n" in capsys.readouterr().out  # a new folder is used as named

    if ending == "refused":
        assert launch("vendor/second", "--out", str(out), serves={"OUROBOROS_TASK_REVIEW_MODE": "required"}) == 3
    elif ending == "stopped":
        with pytest.raises(Stopped):
            launch("vendor/second", "--out", str(out), stops=True)
    else:
        assert launch("vendor/second", "--out", str(out)) == 0

    assert _files(out) == first
    [own] = [path for path in out.iterdir() if path.is_dir()]
    assert str(own) in capsys.readouterr().out
    assert set(_files(own)) == written
    manifest = json.loads((own / "run_manifest.json").read_text(encoding="utf-8"))
    assert (manifest["output_paths"]["results"], manifest["extra"]["requested_out_dir"]) == (str(own), str(out))
    assert manifest["extra"]["model_pin"] == "vendor/second"
    if "runs.json" in written:
        rows = json.loads((own / "runs.json").read_text(encoding="utf-8"))
        assert {row["measured"].rpartition("::")[2] for row in rows} == {"vendor/second"}


def test_without_out_the_results_stay_inside_the_run_root(launch, tmp_path):
    assert launch("vendor/first") == 0
    [run_root] = tmp_path.glob("editbench_*")
    assert set(_files(run_root / "results")) == {"run_manifest.json", "runs.json", "summary.json"}
