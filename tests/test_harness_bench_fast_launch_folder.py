"""A repeated harness-bench-fast launch writes to a folder of its own and keeps what was there.

Offline: task discovery, the settings compiler and the server are stand-ins; no harness is started."""
from __future__ import annotations

import json
import sys

import pytest

from devtools.benchmarks.harness_bench_fast import run_harness_bench_fast as hbf

EARLIER = {"run_manifest.json": '{"earlier": "manifest"}', "results.json": '{"results": [{"task_id": "one", "passed": true}]}',
           "result_index.jsonl": '{"earlier": "row"}\n', "console.log": "earlier\n",
           "per_task_logs/earlier/summary.json": '{"earlier": "summary"}'}


def _refuse_settings(*_args, **_kwargs):
    raise ValueError("unusable settings")


def _interrupt(*_args, **_kwargs):
    raise KeyboardInterrupt


@pytest.mark.parametrize("stage, stand_in, flags, outcome", [
    ("compile_profile", _refuse_settings, [], "refused"),
    ("_read_task_ids", _interrupt, [], None),
    (None, None, ["--dry-run"], "dry_run"),
], ids=["refused", "interrupted", "preview"])
def test_a_launch_on_an_occupied_folder_touches_and_reads_nothing_in_it(
        tmp_path, monkeypatch, capsys, stage, stand_in, flags, outcome):
    requested = tmp_path / "run"
    for name, text in EARLIER.items():
        (requested / name).parent.mkdir(parents=True, exist_ok=True)
        (requested / name).write_text(text, encoding="utf-8")
    monkeypatch.setattr(hbf, "compile_profile", lambda *_a, **_kw: {
        "settings_source": {}, "actor": {"model_slots": {}, "available_subagents": {}}})
    if stage:
        monkeypatch.setattr(hbf, stage, stand_in)
    monkeypatch.setattr(sys, "argv", ["hbf", "--allow-dirty-seed", "--bench-root", str(tmp_path), "--model", "vendor/model-1",
                                      "--run-root", str(requested), "--task", "one", *flags])

    own = []
    for _launch in range(2):  # the second one starts in the same second and still gets its own folder
        before = set(requested.glob("attempt_*"))
        try:
            hbf.main()
        except KeyboardInterrupt:
            assert outcome is None
        [folder] = set(requested.glob("attempt_*")) - before
        assert str(folder) in capsys.readouterr().err
        own.append(folder)

    assert {name: (requested / name).read_text(encoding="utf-8") for name in EARLIER} == EARLIER
    for folder in own:
        manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        assert (manifest["run_root"], manifest["extra"]["requested_run_root"]) == (str(folder), str(requested))
        assert {str(folder)} == {path[:len(str(folder))] for path in manifest["output_paths"].values()}
        assert outcome in (None, manifest["extra"]["outcome"])
        if outcome == "dry_run":
            [row] = [json.loads(line) for line in (folder / "result_index.jsonl").read_text(encoding="utf-8").splitlines()]
            assert row["reason_code"] == "missing_result"  # the earlier pass is not this launch's
