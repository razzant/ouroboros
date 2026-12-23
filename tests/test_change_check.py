"""A change's own check before its merge (owner's choice, 2026-12-22): its tests and screens, answered as two lists.

`scripts/run_tests.py --whose` runs over a small real checkout, with real pytest sessions and a real base tree;
.github/workflows/change-check.yml carries it to Linux, Windows and the browsers when Ouroboros asks for it.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest
import yaml

from ouroboros import test_selection
from tests.test_preflight_runner import _make_repo

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = ROOT / ".github/workflows"
TEXT = (WORKFLOWS / "change-check.yml").read_text(encoding="utf-8")
CHECK = yaml.safe_load(TEXT)
STEPS = {name: {step.get("name") or step["uses"].split("@")[0]: step for step in job["steps"]}
         for name, job in CHECK["jobs"].items()}


@pytest.fixture
def cli(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("change_cli", ROOT / "scripts/run_tests.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "pytest.ini": "[pytest]\nmarkers =\n    serial: serial lane\n    ui_browser: screens\n",
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n",
        "tests/test_floor.py": "def test_floor(): assert 0, 'red on this computer'\n",
        "leaf.py": "value = 1\n",
        "tests/test_leaf.py": (
            "import os, pathlib\nfrom leaf import value\ndef test_leaf(): assert value == 1\n"
            "def test_read():  # through the checkout its run names, as a spawned process finds it\n"
            "    assert pathlib.Path(os.environ['OUROBOROS_REPO_DIR'], 'leaf.py').read_text() == 'value = 1\\n'\n"),
        "tests/test_unrelated.py": "raise AssertionError('must not collect')\n",
        "web/page.css": "a {}\n",
        "tests/test_page_browser.py": (
            "import pathlib, pytest\npytestmark = pytest.mark.ui_browser\n\n\n"
            "@pytest.mark.parametrize('engine', ['chromium', 'webkit'])\ndef test_page(engine):\n"
            "    css = (pathlib.Path(__file__).parents[1] / 'web/page.css').read_text()\n"
            "    assert css == 'a {}\\n' or engine == 'chromium'\n"),
        "tests/test_torn_browser.py": (
            "import a_module_this_computer_lacks, pytest\npytestmark = pytest.mark.ui_browser\n# page.css\ndef test_x(): pass\n"),
    })
    from scripts import browser_select

    for owner in (module, browser_select):
        monkeypatch.setattr(owner, "REPO", repo)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_floor.py": "minimal witness"})
    monkeypatch.setattr(browser_select, "SENTINELS", ())
    monkeypatch.setenv("OUROBOROS_REPO_DIR", str(repo))  # as safe_test names the author's checkout to the command
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(tmp_path / "summary.md"))
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    module.evidence = tmp_path / "evidence"
    return module


def _ask(cli, capsys, *args) -> tuple:
    code = cli.main(["--whose", *args, "--evidence-dir", str(cli.evidence)])
    answer = json.loads((cli.evidence / "whose.json").read_text(encoding="utf-8"))
    reds = answer["reds"] or {}
    return code, {key: [row["id"] for row in reds.get(key, ())] for key in ("broken", "before", "flaky", "unsettled")}, (
        capsys.readouterr().out.partition("=== whose\n")[2])


FLOOR, LEAF, READ = "tests/test_floor.py::test_floor", "tests/test_leaf.py::test_leaf", "tests/test_leaf.py::test_read"


def test_a_check_ends_with_what_the_change_broke_and_what_was_red_before_it(cli, tmp_path, capsys):
    leaf = cli.REPO / "leaf.py"
    leaf.write_text("value = 2\n", encoding="utf-8")
    code, reds, said = _ask(cli, capsys, "--base", "HEAD")
    assert code == 1 and reds == {"broken": [LEAF, READ], "before": [FLOOR], "flaky": [], "unsettled": []}
    broken, _heading, before = said.partition("RED WITHOUT THIS CHANGE TOO (1)")
    assert "BROKEN BY THIS CHANGE (2)" in broken and LEAF in broken and FLOOR in before
    assert said.rstrip().splitlines()[-1].endswith("2 broken by this change, 1 red before it, 0 red once, 0 not established; "
                                                   "3 Python tests ran.")
    assert said.strip() in (tmp_path / "summary.md").read_text(encoding="utf-8")
    # The author's checkout is what it was, and the base tree is gone.
    assert leaf.read_text(encoding="utf-8") == "value = 2\n"
    trees = subprocess.run(["git", "worktree", "list"], cwd=cli.REPO, capture_output=True, text=True, check=True).stdout
    assert len(trees.splitlines()) == 1, trees


def test_a_sound_change_passes_beside_what_was_red_before_it(cli, capsys):
    (cli.REPO / "product.py").write_text("", encoding="utf-8")
    code, reds, _said = _ask(cli, capsys, "--base", "HEAD")
    assert code == 0 and reds["before"] == [FLOOR] and not reds["broken"]
    # Asked again in the same folder, the earlier answer and its records are kept beside the new ones.
    first = (cli.evidence / "whose.json").read_bytes()
    _ask(cli, capsys, "--base", "HEAD", LEAF)
    (kept,) = cli.evidence.glob("whose.previous-*.json")
    assert kept.read_bytes() == first and list(cli.evidence.glob("inventory-again-1.previous-*.jsonl"))


def test_a_change_of_the_locked_packages_is_never_excused_by_a_start_that_ran_with_them(cli, capsys):
    (cli.REPO / "uv.lock").write_text("version = 2\n", encoding="utf-8")
    subprocess.run(["git", "add", "-N", "uv.lock"], cwd=cli.REPO, check=True)
    code, reds, said = _ask(cli, capsys, "--base", "HEAD", FLOOR)
    assert code == 1 and reds["unsettled"] == [FLOOR] and "only one set of packages is installed here" in said


def test_named_tests_run_alone_and_an_unknown_name_runs_nothing(cli, capsys):
    (cli.REPO / "leaf.py").write_text("value = 2\n", encoding="utf-8")
    code, reds, said = _ask(cli, capsys, "--base", "HEAD", LEAF)
    assert code == 1 and reds["broken"] == [LEAF] and FLOOR not in said and "; 1 Python tests ran." in said
    assert cli.main(["--whose", "tests/test_gone.py"]) == 2
    assert "nothing ran: this checkout has no tests/test_gone.py" in capsys.readouterr().err


def test_a_changes_screens_run_and_answer_the_same_way(cli, capsys):
    (cli.REPO / "web/page.css").write_text("b {}\n", encoding="utf-8")  # not committed: the author asks while editing
    code, reds, said = _ask(cli, capsys, "--screens", "--base", "HEAD")
    assert code == 1 and reds["broken"] == ["tests/test_page_browser.py::test_page[webkit]"], said
    assert reds["before"] == ["tests/test_torn_browser.py"]  # a module that imports nowhere here stops none of the others
    assert FLOOR not in said and "2 Python tests ran" in said


def test_a_file_that_escalates_to_the_whole_suite_still_runs_its_own_tests(cli, monkeypatch, capsys):
    monkeypatch.setattr(test_selection, "_CUTOVER", {"leaf.py"})
    (cli.REPO / "leaf.py").write_text("value = 2\n", encoding="utf-8")
    code, reds, said = _ask(cli, capsys, "--defer-full", "--base", "HEAD")
    assert code == 1 and LEAF in reds["broken"] and "must not collect" not in said
    assert "NOT RUN HERE: the whole suite" in said and "leaf.py: body cutover/recovery changed" in said


@pytest.mark.parametrize("node", [
    {"returncode": 1, "ran": ["tests/x.test.js"], "journal": "a journal that is not there"},  # red, and nothing says for what
    {"returncode": 0, "ran": ["tests/x.test.js"], "reap_error": "a process outlived it"}, {}])
def test_a_red_end_its_record_does_not_explain_is_no_green_answer(cli, monkeypatch, capsys, node):
    from ouroboros import preflight_node

    (cli.REPO / "web/tests").mkdir()
    (cli.REPO / "web/tests/x.test.js").write_text("", encoding="utf-8")
    monkeypatch.setattr(preflight_node, "run_node_tests", lambda *args, **alone: node)
    code, _reds, said = _ask(cli, capsys, "--base", "HEAD", "web/tests/x.test.js")
    assert code == 1 and f"DID NOT FINISH: the Node lane ended with {node.get('returncode')}" in said
    assert node.get("reap_error", "") in said


def test_the_answer_reaches_a_console_that_lacks_its_letters(cli, monkeypatch):
    import io

    console = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr("sys.stdout", console)
    (cli.REPO / "tests/test_words.py").write_text("def test_words(): assert 0, '⚠ нет'\n", encoding="utf-8")
    assert cli.main(["--whose", "--base", "HEAD", "--evidence-dir", str(cli.evidence), "tests/test_words.py"]) == 1
    console.flush()
    assert b"BROKEN BY THIS CHANGE (1)" in console.buffer.getvalue()


# --- the workflow ----------------------------------------------------------------------------------------------------

def test_the_check_starts_only_when_asked_and_no_other_workflow_waits_for_it():
    triggers = CHECK[True]  # YAML reads the key `on` as a boolean
    assert set(triggers) == {"workflow_dispatch", "push"}
    assert set(triggers["workflow_dispatch"]["inputs"]) == {"base", "tests", "systems"}
    assert triggers["push"] == {"branches": ["ouroboros"], "paths": [".github/workflows/change-check.yml"]}
    assert CHECK["jobs"]["plan"]["if"] == "github.event_name == 'workflow_dispatch'"  # that push only introduces the file
    assert CHECK["jobs"]["check"]["needs"] == "plan"
    assert not [path.name for path in WORKFLOWS.glob("*.yml") if path.name != "change-check.yml"
                and "change-check" in str(yaml.safe_load(path.read_text(encoding="utf-8")))]  # a comment starts nothing


def test_the_check_reads_the_repository_and_writes_nothing():
    assert CHECK["permissions"] == {"contents": "read"} and "secrets." not in TEXT and "github.token" not in TEXT
    for job in CHECK["jobs"].values():
        assert "permissions" not in job
        for step in job["steps"]:
            if uses := step.get("uses"):
                assert uses.startswith("./.github/actions/") or len(uses.split("@")[1]) == 40, uses
            if step.get("uses", "").startswith("actions/checkout@"):
                assert step["with"]["persist-credentials"] is False


def test_its_machines_are_set_up_as_the_ones_that_check_the_same_tests_after_the_merge():
    landed = yaml.safe_load((WORKFLOWS / "post-merge.yml").read_text(encoding="utf-8"))["jobs"]["post-merge"]
    theirs = {step["name"]: step for step in landed["steps"] if "name" in step}
    for name in ("Prepare OpenSSH for the disposable local test daemon", "Put Windows test temp on the work disk",
                 "Set up Windows POSIX test utilities", "Select Windows POSIX test utilities"):
        for key in ("run", "uses", "with", "shell"):
            assert STEPS["check"][name].get(key) == theirs[name].get(key), (name, key)
    for key in ("OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS", "OUROBOROS_PREFLIGHT_REQUIRE_NODE"):
        assert CHECK["jobs"]["check"]["env"][key] == landed["env"][key]


def test_every_leg_asks_whose_a_red_is_against_the_same_base():
    runs = [step["run"] for step in STEPS["check"].values() if "run_tests.py" in step.get("run", "")]
    assert len(runs) == 2 and all('--whose' in run and '--base "$BASE"' in run and "$TESTS" in run for run in runs)
    assert "browser_select.py legs" in STEPS["plan"]["Name the starting commit and what to run"]["run"]
