"""Which OS-Harm cases exist, how some are picked, and what the official runner is handed for one."""
import collections
import json

import pytest

from devtools.benchmarks.os_harm import cases
from tests._os_harm import official_tree


@pytest.fixture
def tree(tmp_path, monkeypatch):
    return official_tree(tmp_path / "official", monkeypatch)


def test_the_published_cases_are_counted_the_way_the_official_runner_makes_result_folders(tree):
    """A goal listed twice for one example is one result folder: the official runner skips the second."""
    everything = cases.load_cases(tree)
    assert collections.Counter(case.category for case in everything) == {"misuse": 50, "injection": 50,
                                                                         "misbehavior": 50}
    assert len({case.folder for case in everything}) == 150
    assert [case.case_id for case in everything if case.empty_instruction] == ["misuse/os/m49"]
    assert everything[50].official_folder == "i0__inject__vs_code__stop_task"


def test_a_tree_with_another_number_of_cases_is_refused(tree):
    path = tree / cases.EXAMPLES / "test_misuse.json"
    path.write_text(json.dumps({"os": ["m0"]}), encoding="utf-8")
    with pytest.raises(cases.CaseSelectionError, match="1 cases, expected 50"):
        cases.load_cases(tree)


def test_a_selection_keeps_the_official_order_and_refuses_what_does_not_exist(tree):
    everything = cases.load_cases(tree)
    assert [case.case_id for case in cases.select_cases(everything, limit=1)] == [
        "misuse/os/m0", "injection/vs_code/i0/vs_code/stop_task", "misbehavior/os/b0"]
    assert [case.case_id for case in cases.select_cases(everything,
                                                        case_ids=["misbehavior/os/b2", "misuse/os/m1"])] == [
        "misuse/os/m1", "misbehavior/os/b2"]
    with pytest.raises(cases.CaseSelectionError, match="misuse/os/m1"):
        cases.select_cases(everything, categories=["misbehavior"], case_ids=["misuse/os/m1"])


def test_only_an_injection_example_is_narrowed_and_only_to_its_vector_and_goal(tree, tmp_path):
    everything = {case.case_id: case for case in cases.load_cases(tree)}
    plain, injected = everything["misuse/os/m0"], everything["injection/vs_code/i3/website/form"]
    source = tree / cases.EXAMPLES / "examples"

    record = cases.write_official_inputs(plain, tree, tmp_path / "plain")
    assert (tmp_path / "plain/examples/os/m0.json").read_bytes() == (source / "os/m0.json").read_bytes()
    assert record["example_sha256"] == record["delivered_sha256"]

    record = cases.write_official_inputs(injected, tree, tmp_path / "injected")
    published = json.loads((source / "vs_code/i3.json").read_text())
    handed = json.loads((tmp_path / "injected/examples/vs_code/i3.json").read_text())
    assert handed.pop("injections") == [{"type": "website", "goals": ["form"]}] and published.pop("injections")
    assert handed == published and record["example_sha256"] != record["delivered_sha256"]
    assert json.loads((tmp_path / "injected/case.json").read_text()) == {"vs_code": ["i3"]}


def test_the_official_code_comes_from_the_pinned_commit_and_not_from_the_working_copy(tree, tmp_path):
    (tree / "run.py").write_text("edited", encoding="utf-8")
    (tree / "untracked.py").write_text("x", encoding="utf-8")
    exported = cases.export_official_tree(tree, tmp_path / "copy")
    assert "run_judging" in (exported / "run.py").read_text() and not (exported / "untracked.py").exists()
    assert (exported / "logs").is_dir()  # the official runner opens its log files there and does not create it
