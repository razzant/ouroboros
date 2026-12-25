"""The whole suite's xdist pass in as few parts as the computer's memory asks for (#6078).

A worker keeps every module and every test of its pass, so in one pass the suite outgrew a 16 GB computer. The commit gate
and ``scripts/run_tests.py --selected`` divide it by one rule, ``preflight_inventory.parts``; what is proven stays one
parallel pass. The other user of the rule is held in tests/test_selected_test_cli.py.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

import pytest

from ouroboros import preflight_inventory as inventory, preflight_receipts as receipts, preflight_runner as pr
from ouroboros import test_parallelism, test_selection
from ouroboros.test_evidence import CapturedPass
from ouroboros.test_parallelism import Admission, HostRuns
from tests._preflight_gate import _ctx, _git, _receipt_files, _tiny_repo, gate_env, receipt_python  # noqa: F401 -- fixtures

SUITE = [f"tests/test_{number:04}.py" for number in range(3_969)]  # as many as on the day the rule was measured


@pytest.mark.parametrize("room, workers, count", [
    (12.3, 4, 2), (9.3, 4, 3),  # GitHub's 16 GB Linux runner, alone and beside 3 GB of other programs
    (12.3, 8, 3), (9.3, 8, 6), (12.3, 12, 6),  # a 16 GB laptop of eight cores, alone and in use, and one of twelve threads
    (5.7, 4, 8), (0, 1, 8),  # 8 GB, and a memory nobody could read
    (21.3, 8, 2), (21.3, 12, 2), (54.5, 32, 2),  # room for half of the suite at a time
    (26.3, 8, 1), (44.5, 16, 1), (45, 18, 1), (110, 32, 1),  # a computer that holds the suite runs it whole, as before
])
def test_the_suite_goes_in_as_few_parts_as_its_memory_asks_for(monkeypatch, room, workers, count):
    admitted = Admission(workers, HostRuns(), room_bytes=int(room * 1024**3))
    parts = inventory.parts(SUITE, admitted)
    assert list(parts) == ["parallel", *(f"parallel-{number}" for number in range(2, count + 1))]
    assert sorted(name for held in parts.values() for name in held) == SUITE  # every module, and each once
    sizes = {len(held) for held in parts.values()}
    assert max(sizes) - min(sizes) <= 1
    # What the suite took in two measured runs (#6040), in GiB: a worker .48 and .31 a thousand modules, all else .8 and 1.34,
    # and 1.6 while its largest test holds every source.
    thousands = max(sizes) / 1000
    assert not room or workers * (.48 + .31 * thousands) + .8 + 1.34 * thousands + 1.6 <= room
    # Machines that share the pass (run_tests.py --part) name the same modules by the same label, whatever memory each has.
    assert inventory.parts(SUITE, admitted, 5) == {
        label: SUITE[number::5] for number, label in enumerate(["parallel", "parallel-2", "parallel-3", "parallel-4", "parallel-5"])}
    assert inventory.parts(SUITE[:2], admitted, 5) == {"parallel": SUITE[:1], "parallel-2": SUITE[1:2]}  # none is left without a module
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_SERIAL", "1")  # the one-process rollback has no workers to fill
    assert inventory.parts(SUITE, admitted) == {"parallel": SUITE}


@pytest.fixture
def suite(tmp_path, monkeypatch):
    """A suite of five modules on a computer that holds two at a time: three parts, then the one-process pass."""
    repo = _tiny_repo(tmp_path)
    for name, text in {"a": "def test_ok(): pass\n", "b": "def test_red(): assert not 'red before the change'\n",
                       "c": "def test_ok(): pass\n"}.items():
        (repo / f"tests/test_{name}.py").write_text(text, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-qm", "five modules")
    monkeypatch.setattr(inventory, "pass_modules", lambda admitted: 2)
    monkeypatch.setattr(receipts, "_baseline", "")
    monkeypatch.setattr(receipts, "_baseline", receipts.capture_executing_source_baseline() or receipts.executing_source_digest())
    return repo


def _receipt(tmp_path) -> dict:
    (path,) = _receipt_files(tmp_path / "canonical")
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_gate_runs_every_test_once_and_a_red_part_hides_no_later_one(suite, tmp_path, monkeypatch):
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_a.py": "minimal witness"})
    (suite / "notes.md").write_text("a sound change\n", encoding="utf-8")
    whole = {"phase": pr.PRE_COMMIT_PHASE, "selected": True, "full_tests": True, "test_reason": "all of it"}
    ctx = _ctx(suite, tmp_path / "canonical")
    verdict = pr.run_hermetic_pytest(suite, ctx=ctx, max_output=20_000, **whole)
    assert verdict is None, verdict

    evidence = Path(ctx._preflight_test_evidence)
    result = json.loads((evidence / "result.json").read_text(encoding="utf-8"))
    lanes = [lane for lane in result["lanes"] if lane["lane"] == "pytest"]
    labels = ["parallel", "parallel-2", "parallel-3", "serial"]
    assert [(lane["pass"], lane["returncode"]) for lane in lanes[:4]] == list(zip(labels, (0, 1, 0, 0)))
    assert "room_bytes" in result["workers"]
    executed = [inventory.read_inventory(evidence, label)[0]["executed"] for label in labels]
    assert Counter(node for ids in executed for node in ids) == Counter([
        "tests/test_a.py::test_ok", "tests/test_b.py::test_red", "tests/test_c.py::test_ok", "tests/test_parallel.py::test_one",
        "tests/test_parallel.py::test_two", "tests/test_serial.py::test_serial"])
    assert [row["id"] for row in result["whose"]["before"]] == ["tests/test_b.py::test_red"]

    # The proof and the receipt name the two passes they always did; how many parts there were stands beside them.
    record = _receipt(tmp_path)
    assert record["lanes"]["parallel_parts"] == 3 and record["result"] == receipts.NO_NEW_RED
    assert [spec[0] for spec in ctx._preflight_test_proof.workload[0]] == ["parallel", "serial"] == list(record["pass_seconds"])
    assert list(ctx._preflight_test_disclosure["pass_seconds"]) == labels
    # So a computer that runs the suite whole takes this run for its own.
    monkeypatch.setattr(inventory, "pass_modules", lambda admitted: 1000)
    monkeypatch.setattr(pr, "_execute_pytest_pass", lambda *_args: pytest.fail("the suite ran again"))
    again = _ctx(suite, tmp_path / "canonical", "again")
    assert pr.run_hermetic_pytest(suite, ctx=again, **whole) is None
    assert again._preflight_test_disclosure["receipt"]["status"] == "reused"


@pytest.mark.parametrize("case, said", [
    ("sound", None), ("the first part is empty", None), ("everything is empty", "no tests were collected in any preflight pass"),
    ("the second part ran on one worker", "PREFLIGHT_PARALLELISM_LOST (hard block): the parallel-2 pass ran on 1 xdist worker(s)"),
    ("the second part's record is damaged", "PREFLIGHT_INVENTORY: parallel-2: its ids disagree"),
])
def test_each_part_answers_for_itself_and_the_pass_for_all(suite, tmp_path, monkeypatch, case, said):
    """A run without a selection, over passes that only say how they ended and leave the files their workers would."""
    monkeypatch.setattr(test_parallelism, "admission", lambda *_args, **_kwargs: Admission(2, HostRuns()))
    monkeypatch.setattr(pr, "_warm_bytecode", lambda *_args: "")
    monkeypatch.setattr(inventory, "read_inventory", lambda _root, label: ({}, "its ids disagree" if (
        label == "parallel-2" and "damaged" in case) else ""))
    ran = []

    def session(_python, _worktree, temp_root, args, _timeout, *_node):
        ran.append(args)
        if "-n" in args:
            workers = Path(temp_root, "workers")
            workers.mkdir(exist_ok=True)
            for number in range(1 if len(ran) == 2 and "one worker" in case else 2):
                (workers / f"gw{number}").write_text("", encoding="utf-8")
        code = 5 if case == "everything is empty" or len(ran) == 1 and "first" in case else 0
        return CapturedPass(code, "", "", peak_rss_bytes=2**30 if len(ran) == 1 else 0)  # the rest: a computer that gave no sample

    monkeypatch.setattr(pr, "_execute_pytest_pass", session)
    ctx = _ctx(suite, tmp_path / "canonical")
    verdict = pr.run_hermetic_pytest(suite, ctx=ctx)
    if said:
        assert said in " ".join(verdict.split()) and not _receipt_files(tmp_path / "canonical")
        return
    assert verdict is None and len(ran) == 4
    lanes = _receipt(tmp_path)["lanes"]
    assert (lanes["parallel_workers"], lanes["parallel_parts"], lanes["serial"]) == (2, 3, "passed")
    assert ctx._preflight_test_disclosure["empty_lanes"] == []
    result = json.loads((Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
    assert [lane.get("peak_rss_bytes") for lane in result["lanes"] if lane["lane"] == "pytest"] == [2**30, None, None, None]
