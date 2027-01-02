"""One folder per launch for Continual Learning, EditBench, GAIA and Harness-Bench Fast."""
from __future__ import annotations

import ast
import threading
import time

import pytest

from devtools.benchmarks.common import launcher_audit
from devtools.benchmarks.common.launch_folder import claim_launch_folder


def test_launches_started_together_never_share_a_folder(tmp_path, monkeypatch):
    requested, claimed, together = tmp_path / "runs" / "new", [], threading.Barrier(8)
    clock = time.strftime
    monkeypatch.setattr(time, "strftime", lambda *args: (time.sleep(0.05), clock(*args))[1])  # another thread's turn

    def start():
        together.wait()
        claimed.append(claim_launch_folder(requested))

    launches = [threading.Thread(target=start) for _ in range(8)]
    for launch in launches:
        launch.start()
    for launch in launches:
        launch.join()
    assert len(set(claimed)) == 8 and all(folder.is_dir() for folder in claimed)
    assert [folder for folder in claimed if folder.parent != requested] == [requested]


def test_exact_launch_id_cannot_reuse_or_nest_inside_an_earlier_launch(tmp_path):
    folder = tmp_path / "launches" / "launch_1"
    assert claim_launch_folder(folder, exact=True) == folder
    with pytest.raises(FileExistsError):
        claim_launch_folder(folder, exact=True)
    assert not list(folder.iterdir())


def test_an_existing_folder_is_left_as_it_is_even_when_empty(tmp_path):
    own = claim_launch_folder(tmp_path)
    assert own.parent == tmp_path and own.name.startswith("attempt_") and list(own.iterdir()) == []


@pytest.mark.parametrize("mutation", [None, "reuse", "read", "shadow"])
def test_structural_gate_exempts_only_the_canonical_exclusive_folder_claim(monkeypatch, mutation):
    module = claim_launch_folder.__module__
    launcher = f"from {module} import claim_launch_folder\n"
    if mutation == "shadow":
        launcher += "def claim_launch_folder(path):\n    path.mkdir()\n"
    launcher += "def main():\n    claim_launch_folder(out)\n    admit_benchmark_run(out)\n"
    if mutation in {"reuse", "read"}:
        lookup = launcher_audit._unit_for_module
        operation = {"reuse": "path.mkdir(exist_ok=True)", "read": "path.mkdir(); path.read_text()"}[mutation]
        tree = ast.parse(f"def claim_launch_folder(path):\n    {operation}\n")
        monkeypatch.setattr(launcher_audit, "_unit_for_module", lambda name:
                            launcher_audit._Unit(tree, module) if name == module else lookup(name))
    found = launcher_audit._pre_admission_violations(launcher_audit._Unit(ast.parse(launcher), "fixture"))
    if mutation is None:
        assert found == []
    else:
        assert len(found) == 1 and "claim_launch_folder -> mkdir" in found[0]
