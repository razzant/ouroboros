"""The selected CLI runs explicit modules through both real pytest lanes."""
import importlib.util
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import test_selection
from ouroboros.preflight_inventory import MODULE
from ouroboros.preflight_runner import LANE_EXCLUSION_EXPR
from tests.ci_verdicts import SESSION_UNAVAILABLE
from tests._shared import suite_python
from tests.test_preflight_runner import _make_repo

WINDOWS_COMMAND_LINE = 32_767  # CreateProcess takes a command line shorter than this, terminator included
# The fields the two plugins a run writes are filled from (``preflight_probe.WORKER_PROBE_SOURCE``,
# ``preflight_inventory.SOURCE``). A path or a module name may spell any of them, and that is never a field.
TEMPLATE_FIELDS = ("__WORKER_LOG__", "__RESULTS_POINTER__", "__COLLECTION_PATH__", "__SCOPE__", "__ONLY__", "__RESULT_PATH__")


def plugin_values(argv, directory):
    """The module-level values (``_path``, ``_scope``) of the inventory plugin that ``argv`` loads, read by running
    the source the run generated."""
    module = next(arg for arg in argv if arg.startswith(MODULE + "_"))
    return runpy.run_path(str(Path(directory) / f"{module}.py"))


def plugin_scope(argv, directory):
    """The scope that plugin carries: what each of its pytest processes collects."""
    return plugin_values(argv, directory)["_scope"]


def refuse_long_pytest_launches(monkeypatch, limit=WINDOWS_COMMAND_LINE):
    """Refuse a pytest launch whose command line reaches ``limit`` characters, as Windows does (WinError 206)
    before the program starts: this platform takes such a line, so the guard is what makes a long scope fail
    here. Returns the argv of every pytest launch that was accepted."""
    # Preserve the class identity used by the tracked Git launcher to choose containment.
    original_init, accepted = subprocess.Popen.__init__, []

    def bounded_init(self, args, *rest, **options):
        if list(args[1:3]) == ["-m", "pytest"]:
            if len(subprocess.list2cmdline(args)) >= limit:
                raise FileNotFoundError(2, "[WinError 206] The filename or extension is too long")
            accepted.append(list(args))
        return original_init(self, args, *rest, **options)

    monkeypatch.setattr(subprocess.Popen, "__init__", bounded_init)
    return accepted


def test_selected_cli_skips_unrelated_collection_and_records_both_lanes(tmp_path, monkeypatch, capsys):
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n",
        "tests/test_floor.py": "def test_floor(): assert True\n",
        "leaf.py": "value = 1\n",
        "tests/test_leaf.py": "from leaf import value\ndef test_leaf(): assert value == 2\n",
        "tests/test_unrelated.py": "raise AssertionError('must not collect')\n",
    })
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_floor.py": "minimal witness"})
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the selected passes run two real workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    node = []
    monkeypatch.setattr(cli, "_node_lane", lambda: node.append(True) or (0, ""))
    (repo / "leaf.py").write_text("value = 2\n", encoding="utf-8")
    evidence = tmp_path / "evidence"
    github_output = tmp_path / "github-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(github_output))
    args = ["--selected", "--base", "HEAD", "--evidence-dir", str(evidence)]
    assert cli.main(args) == 0
    row = json.loads((evidence / "selection.json").read_text(encoding="utf-8"))
    assert row["tier"] == "selected" and row["expected_files"] == ["tests/test_floor.py", "tests/test_leaf.py"]
    assert row["omitted_files"] == 1 and set(row["inventory"]) == {"parallel", "serial"}
    assert sorted(row["inventory"]["parallel"]["executed"]) == sorted(row["inventory"]["parallel"]["expected"])
    empty = row["inventory"]["serial"]
    assert empty["collection_reports"] == 1 and empty["expected"] == empty["executed"] == []
    assert empty["exitcode"] in (0, 5)
    assert "selected: 2/3 Python modules" in capsys.readouterr().out
    assert node == [True]
    assert row["outcomes"] == {"parallel": "success", "serial": "success"}
    assert github_output.read_text(encoding="utf-8").splitlines() == ["parallel_outcome=success", "serial_outcome=success"]
    # The same entry point escalates a verifier change and exposes the hidden failure.
    with (repo / "pytest.ini").open("a", encoding="utf-8") as stream:
        stream.write("\n# changed verifier\n")
    assert cli.main(args) != 0
    assert json.loads((evidence / "selection.json").read_text(encoding="utf-8"))["tier"] == "full"
    assert github_output.read_text(encoding="utf-8").splitlines()[-2:] == ["parallel_outcome=failure", "serial_outcome=skipped"]
    assert node == [True, True]


def test_selected_cli_reuse_keeps_raw_inventory_and_projections_by_attempt(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    module = "tests/test_fixture.py"
    chosen = test_selection.TestSelection("selected", "base", (module,), (), (), "policy", 1)
    monkeypatch.setattr(test_selection, "select_tests", lambda *a, **k: chosen)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {module: "fixture floor"})
    monkeypatch.setattr(cli, "_node_lane", lambda: (0, ""))
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    (evidence / "base.json").write_bytes(b"another producer's evidence")
    public = f"{module}::test_param[masked]"
    lanes = ("parallel", "serial")
    paths = [evidence / "selection.json", *(evidence / f"inventory-{lane}.jsonl" for lane in lanes),
             *(evidence / lane / name for lane in lanes for name in ("results.json", "events.jsonl"))]

    def run(label, argv, cwd):
        if label == "warm":
            return 0
        identity = f"{label}-{attempt}"
        raw = [f"{module}::test_param[{identity}-{suffix}]" for suffix in ("a", "b")]
        code = int(attempt == 3)
        reports = [{"nodeid": public, "phase": phase, "outcome": "failed" if code and phase == "call" else "passed"}
                   for _ in raw for phase in ("setup", "call", "teardown")]
        lane = evidence / label
        lane.mkdir(exist_ok=True)
        assert not (lane / "events.jsonl").exists() and not (lane / "results.json").exists()
        (lane / "results.json").write_text(json.dumps({"session": identity, "session_exit_code": code,
                                                      "reports": reports, "tests_collected": len(raw)}), encoding="utf-8")
        logs = [{"event": "session", "session": identity}, *({"event": "report", **r} for r in reports)]
        (lane / "events.jsonl").write_text("\n".join(map(json.dumps, logs)) + "\n", encoding="utf-8")
        rows = [{"event": "start"}, {"event": "evidence_session", "session": identity},
                {"event": "collection", "ids": raw},
                *({"event": "report", "when": "teardown", "nodeid": node, "outcome": "passed"} for node in raw),
                {"event": "finish", "exitcode": code}]
        (evidence / f"inventory-{label}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        if (label, attempt) == ("parallel", 2):
            (lane / SESSION_UNAVAILABLE).touch()  # a producer that never confirmed its session in this directory
        return code

    monkeypatch.setattr(cli, "_run", run)
    history = {}
    for attempt in (1, 2, 3):
        assert cli.main(["--selected", "--evidence-dir", str(evidence)]) == int(attempt == 3)
        assert len(list(evidence.glob("selection.previous-*.json"))) == attempt - 1
        selection = paths[0].read_bytes()
        if attempt < 3:
            history[selection] = [path.read_bytes() for path in paths]
    for archive in evidence.glob("selection.previous-*.json"):
        suffix = archive.stem.removeprefix("selection")
        assert [path.with_stem(path.stem + suffix).read_bytes() for path in paths] == history.pop(archive.read_bytes())
    assert not history
    current = json.loads(selection)
    assert current["outcomes"] == {"parallel": "failure", "serial": "skipped"}
    assert current["inventory"]["parallel"]["session"] == "parallel-3"
    assert (evidence / "inventory-serial.jsonl").read_bytes() == b""
    assert not (evidence / "serial" / "results.json").exists() and not (evidence / "serial" / "events.jsonl").exists()
    assert (evidence / "base.json").read_bytes() == b"another producer's evidence"
    # The second attempt's producer never confirmed its session: its marker is set aside with that attempt's files
    # (one suffix), and never stands at the current name over a later attempt.
    [parked] = (evidence / "parallel").glob(SESSION_UNAVAILABLE + ".previous-*")
    assert not (evidence / "parallel" / SESSION_UNAVAILABLE).exists()
    assert (evidence / f"selection{parked.suffix}.json").is_file()


def test_selected_cli_runs_a_changed_test_modules_importers_and_only_selects_opt_in_ones(tmp_path, monkeypatch, capsys):
    """Selection names modules: an importer whose only test is in an excluded lane is scope, not execution."""
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    hub = "def helper():\n    return 1\n\n\ndef test_hub():\n    assert helper() == 1\n"
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "pytest.ini": "[pytest]\nmarkers =\n    serial: serial lane\n    ui_browser: opt-in lane\n",
        "tests/__init__.py": "",
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n",
        "tests/test_floor.py": "def test_floor(): assert True\n",
        "tests/test_hub.py": hub,
        "tests/test_importer.py": "from tests.test_hub import helper\n\n\ndef test_importer():\n    assert helper() == 1\n",
        "tests/test_opt_in.py": "import pytest\nfrom tests.test_hub import helper\n\n\n@pytest.mark.ui_browser\n"
                                "def test_opt_in():\n    raise AssertionError('an excluded lane must not run')\n",
        "tests/test_unrelated.py": "raise AssertionError('must not collect')\n",
    })
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_floor.py": "minimal witness"})
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the selected passes run two real workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.setattr(cli, "_node_lane", lambda: (0, ""))
    (repo / "tests/test_hub.py").write_text(hub + "# changed\n", encoding="utf-8")
    evidence = tmp_path / "evidence"
    assert cli.main(["--selected", "--base", "HEAD", "--evidence-dir", str(evidence)]) == 0
    row = json.loads((evidence / "selection.json").read_text(encoding="utf-8"))
    assert row["expected_files"] == ["tests/test_floor.py", "tests/test_hub.py", "tests/test_importer.py", "tests/test_opt_in.py"]
    assert ["tests/test_opt_in.py", "direct import: tests.test_hub"] in row["reasons"]
    executed = [node for lane in row["inventory"].values() for node in lane["executed"]]
    collected = [node for lane in row["inventory"].values() for node in lane["expected"]]
    assert {"tests/test_hub.py::test_hub", "tests/test_importer.py::test_importer"} <= set(executed)
    assert not [node for node in collected if node.startswith("tests/test_opt_in.py")]  # selected, never collected
    assert row["outcomes"] == {"parallel": "success", "serial": "success"} and row["outcome"] == "success"
    assert "selected: 4/5 Python modules" in capsys.readouterr().out


def test_selected_cli_starts_pytest_with_a_scope_longer_than_one_windows_command_line(tmp_path, monkeypatch, capsys):
    """Windows CI refused the post-merge run before pytest started: 662 ``--select-test`` options made a
    command line past 32,767 characters (WinError 206). The scope now travels in the run's inventory plugin, off
    the command line, and pytest still collects exactly it: a scope of non-ASCII names (with a space and a tab),
    lane markers, the policy, and an unrelated module that is never collected."""
    from ouroboros.preflight_inventory import SELECT, selection_passes

    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    importer = "from leaf import value\n\n\ndef test_it():\n    assert value == 2\n"
    lanes = ("import pytest\nfrom leaf import value\n\n\ndef test_plain():\n    assert value == 2\n\n\n"
             "@pytest.mark.serial('exclusive')\ndef test_serial():\n    assert value == 2\n\n\n"
             "@pytest.mark.ui_browser\ndef test_opt_in():\n    raise AssertionError('an excluded lane must not run')\n")
    folder = "tests/проверки_выбранной_области"  # kept short: the longest path stays under a Windows MAX_PATH
    long_scope = {f"{folder}/test_проверка_{n:03d}_имя_модуля_для_заполнения_вектора.py": importer for n in range(340)}
    odd = {"tests/папка с пробелом/test_пробел.py": importer, "tests/test_ü_unicode.py": importer,
           **({"tests/папка\tс табом/test_\tтаб.py": importer} if os.name != "nt" else {})}  # no tab in a Windows name
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "pytest.ini": "[pytest]\nmarkers =\n    serial: serial lane\n    ui_browser: opt-in lane\n",
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n",
        "tests/test_floor.py": "def test_floor(): assert True\n",
        "leaf.py": "value = 1\n",
        "tests/test_lanes.py": lanes,
        "tests/test_unrelated.py": "raise AssertionError('must not collect')\n",
        **long_scope, **odd,
    })
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_floor.py": "minimal witness"})
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the selected passes run two real workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.setattr(cli, "_node_lane", lambda: (0, ""))
    (repo / "leaf.py").write_text("value = 2\n", encoding="utf-8")
    # The control: spelled out inline, as its spec names it, this scope is past what Windows launches.
    inline = selection_passes(test_selection.select_tests(repo))[0].args
    assert len(subprocess.list2cmdline([sys.executable, "-m", "pytest", *inline])) > WINDOWS_COMMAND_LINE
    launches = refuse_long_pytest_launches(monkeypatch)
    evidence = tmp_path / "evidence"
    assert cli.main(["--selected", "--base", "HEAD", "--evidence-dir", str(evidence)]) == 0

    row = json.loads((evidence / "selection.json").read_text(encoding="utf-8"))
    selected = row["expected_files"]
    assert sorted(selected) == sorted(["tests/test_floor.py", "tests/test_lanes.py", *long_scope, *odd])
    assert "tests/test_unrelated.py" not in selected and sum(not path.isascii() for path in selected) > 300
    assert len(launches) == 2  # one launch per lane, each accepted under the bound
    for launch in launches:
        assert not [arg for arg in launch if arg.startswith(SELECT)] and len(subprocess.list2cmdline(launch)) < 2_000
        assert plugin_scope(launch, evidence / "probe") == selected  # exactly the selection, in order
    assert [launch[launch.index("tests/") + 2] for launch in launches] == [
        f"not exclusive and {LANE_EXCLUSION_EXPR}", f"exclusive and {LANE_EXCLUSION_EXPR}"]  # the gate's pass split
    parallel, serial = row["inventory"]["parallel"], row["inventory"]["serial"]
    assert sorted(parallel["executed"]) == sorted(parallel["expected"])
    assert {node.split("::")[0] for node in parallel["executed"]} == set(selected)  # every selected module ran
    assert all(f"{path}::test_it" in parallel["executed"] for path in odd)
    assert "tests/test_lanes.py::test_plain" in parallel["executed"]
    assert serial["executed"] == serial["expected"] == ["tests/test_lanes.py::test_serial"]
    assert not [node for lane in row["inventory"].values() for node in lane["expected"]
                if "test_opt_in" in node or "test_unrelated" in node]
    assert row["outcomes"] == {"parallel": "success", "serial": "success"} and row["outcome"] == "success"
    assert SELECT not in capsys.readouterr().out  # the command the CLI prints no longer lists the scope


def test_selected_cli_runs_where_the_evidence_directory_and_a_module_spell_template_fields(tmp_path, monkeypatch):
    """``--evidence-dir`` is the caller's path and the scope is the selection's: spelling a field of either plugin's
    template (``TEMPLATE_FIELDS``) changes neither, so the worker probe and the inventory plugin the run writes
    there report to the directories it reads."""
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    named = "tests/test_" + "_and_".join(TEMPLATE_FIELDS) + ".py"  # a module that spells every field
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n",
        "tests/test_floor.py": "def test_floor(): assert True\n",
        named: "def test_named(): assert True\n",
        "tests/test_unrelated.py": "raise AssertionError('must not collect')\n",
    })
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_floor.py": "minimal witness"})
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the selected passes run two real workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.setattr(cli, "_node_lane", lambda: (0, ""))
    (repo / named).write_text("def test_named(): assert True\n# changed\n", encoding="utf-8")
    evidence = tmp_path.joinpath(*TEMPLATE_FIELDS)  # an evidence directory that spells every field
    assert cli.main(["--selected", "--base", "HEAD", "--evidence-dir", str(evidence)]) == 0
    row = json.loads((evidence / "selection.json").read_text(encoding="utf-8"))
    assert row["expected_files"] == sorted(["tests/test_floor.py", named])
    parallel = row["inventory"]["parallel"]
    assert sorted(parallel["executed"]) == sorted(parallel["expected"]) == sorted([
        "tests/test_floor.py::test_floor", f"{named}::test_named"])
    assert row["outcomes"] == {"parallel": "success", "serial": "success"} and row["outcome"] == "success"
    # The gate's plugin reported where its readers look (observed_worker_ids, recorded_session): a file per worker of
    # the parallel pass, and the pointer each pass's controller leaves at its own results directory (the serial pass last).
    workers = [path.name for path in (evidence / "workers").iterdir()]
    assert workers and all(name.startswith("gw") for name in workers), workers
    assert (evidence / "ci-evidence-dir").read_text(encoding="utf-8") == str((evidence / "serial").resolve())


@pytest.mark.skipif(os.name == "nt", reason="the fixture links the real package; Windows symlinks need privileges")
def test_cli_wrapper_owns_a_selected_run_and_keeps_its_full_inventory(tmp_path):
    """The real `python scripts/run_tests.py --selected` path: safe_test owns it, CI's REQUIRE
    controls survive its scrub while a credential does not, and both lanes' complete native
    inventories stay in durable evidence after the scratch is released."""
    from ouroboros.test_evidence import diagnostic_directory

    real = Path(__file__).resolve().parents[1]
    files = {path: "def test_floor():\n    assert True\n" for path in test_selection.FLOOR_TESTS}
    files.update({
        ".gitignore": "__pycache__/\n.pytest_cache/\nouroboros\n",
        "scripts/run_tests.py": (real / "scripts/run_tests.py").read_text(encoding="utf-8"),
        "scripts/safe_test.py": (real / "scripts/safe_test.py").read_text(encoding="utf-8"),
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n",
        "leaf.py": "value = 1\n",
        "tests/test_leaf.py": "import os\nfrom leaf import value\ndef test_leaf():\n    assert value == 2\n"
                              "    assert os.environ['OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS'] == '1'\n"
                              "    assert os.environ['OUROBOROS_PREFLIGHT_REQUIRE_NODE'] == '1'\n"
                              "    assert 'FIXTURE_API_KEY' not in os.environ\n",
        "tests/test_unrelated.py": "raise AssertionError('must not collect')\n",
    })
    repo = _make_repo(tmp_path, files)
    (repo / "ouroboros").symlink_to(real / "ouroboros", target_is_directory=True)
    (repo / "leaf.py").write_text("value = 2\n", encoding="utf-8")
    evidence = diagnostic_directory(tmp_path / "evidence", "selected-wrapper-" + tmp_path.name)
    env = {**os.environ, "OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS": "1", "OUROBOROS_PREFLIGHT_REQUIRE_NODE": "1",
           "FIXTURE_API_KEY": "must-not-cross", "OUROBOROS_TEST_EVIDENCE_ROOT": str(evidence),
           "OUROBOROS_PREFLIGHT_TEST_WORKERS": "2", "OURO_TEST_WORKER_BUDGET": "2"}
    result = subprocess.run([suite_python(), str(repo / "scripts/run_tests.py"), "--selected", "--base", "HEAD"],
                            cwd=repo, env=env, capture_output=True, text=True, timeout=300)
    (evidence / "launcher.stdout").write_text(result.stdout, encoding="utf-8")
    (evidence / "launcher.stderr").write_text(result.stderr, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr
    run = Path(next(line.split(" ", 1)[1] for line in result.stderr.splitlines() if line.startswith("SAFE_TEST_EVIDENCE ")))
    outcome = json.loads((run / "result.json").read_text(encoding="utf-8"))
    assert (outcome["returncode"], outcome["containment_error"], outcome["evidence_error"], outcome["retention_reason"]) == (0, "", "", "")
    # This fixture lacks the battery conftest that declares a basetemp, so pytest's own
    # empty default stays as undeclared command content: retained, never guessed away.
    root, last = Path(outcome["scratch"]), result.stderr.splitlines()[-1]
    if last.startswith("SAFE_TEST_RETAINED "):
        left = sorted(str(path.relative_to(root)) for path in root.rglob("*"))
        assert all(item == "tmp" or item.startswith("tmp/pytest-of-") for item in left), left
        assert not [path for path in root.rglob("*") if path.is_file() and not path.is_symlink()], left
        import shutil
        shutil.rmtree(root)  # this test's own ended root: no file, nothing undeclared but pytest's empty default
    else:
        assert last == f"SAFE_TEST_RELEASED {root}", result.stderr
    row = json.loads((run / "pytest/selection.json").read_text(encoding="utf-8"))
    assert row["tier"] == "selected" and "tests/test_unrelated.py" not in row["expected_files"]
    assert row["outcomes"] == {"parallel": "success", "serial": "success"} and row["outcome"] == "success"
    for lane in ("parallel", "serial"):
        events = [json.loads(line)["event"] for line in
                  (run / f"pytest/inventory-{lane}.jsonl").read_text(encoding="utf-8").splitlines()]
        assert events[0] == "start" and events[-1] == "finish", events
    executed = row["inventory"]["parallel"]["executed"]
    assert "tests/test_leaf.py::test_leaf" in executed and sorted(executed) == sorted(row["inventory"]["parallel"]["expected"])


def test_merges_run_the_selected_scope_and_qualification_runs_remain_full():
    """The affected selection runs after merges (post-merge.yml, owner decision 3A); manual and
    release runs of ci.yml keep the full default suite and no selected step."""
    import yaml
    from tests.test_platform_ci_events import ROOT, WORKFLOW

    post = yaml.safe_load((ROOT / ".github/workflows/post-merge.yml").read_text(encoding="utf-8"))
    steps = {step.get("id"): step for step in post["jobs"]["post-merge"]["steps"] if step.get("id")}
    selected = steps["selected"]
    # The tier only: the step's exact command (--each-commit, --keep-going, its evidence directory) has one owner,
    # tests/test_post_merge_workflow.py::test_the_steps_check_retry_attribute_hand_over_and_report_in_order.
    assert selected["run"].startswith("python scripts/run_tests.py --selected ")
    # The run's exit belongs to classify and summary, which retry, bisect and decide the job.
    assert selected["timeout-minutes"] > 0 and selected["continue-on-error"] is True
    assert "continue-on-error" not in steps["classify"]
    for job in ("quick-test", "full-test-runs"):
        runs = [step.get("run", "") for step in WORKFLOW["jobs"][job]["steps"]]
        assert not any("--selected" in run for run in runs), job
        assert sum("python scripts/run_tests.py --lane-pass " in run for run in runs) == 2, job


@pytest.mark.parametrize("tier", ["selected", "full"])
def test_ci_summary_discloses_the_executed_tier(tmp_path, tier):
    from tests.ci_evidence import render_summary

    (tmp_path / "selection.json").write_text(json.dumps({"tier": tier}), encoding="utf-8")
    summary = render_summary(tmp_path / "parallel", producer_outcome="success", artifact_outcome="success")
    assert f"Selection: **{tier}**" in summary


def test_a_warm_interrupted_before_its_passes_leaves_the_node_outcome_on_disk(tmp_path, monkeypatch, capsys):
    """The typed Node outcome reaches selection.json before the warm runs. A warm interrupted on its way (its
    memory wait, its walk) ends the run before any pass writes the record again, and the red the lane observed
    stays on disk for the reader that picks the run up — the post-merge leg's --keep-going can meet exactly
    this interruption between its Node lane and its passes. #5253: that lane runs what `test_selection.node_scope`
    chose, its record and progress line say which, and a full escalation deferred to the landed matrix
    (--defer-full) keeps every web test."""
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    module, floor = "tests/test_fixture.py", tuple(sorted(test_selection.NODE_FLOOR_TESTS))
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {module: "fixture floor"})
    lanes = []  # what each run handed the lane: a red one that named the Node it ran
    monkeypatch.setattr(cli, "_node_lane", lambda files=None: lanes.append(files) or (2, "node"))

    def interrupted_warm(files=(), evidence=None):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_warm_bytecode", interrupted_warm)
    monkeypatch.setattr(cli, "_run", lambda label, argv, cwd, node="": pytest.fail("a pass must not start"))
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "OUROBOROS_PREFLIGHT_SERIAL"):
        monkeypatch.delenv(name, raising=False)
    for index, (tier, node_tests, flags, lane) in enumerate((("selected", None, [], "complete Node lane"),
                                                             ("selected", floor, [], f"Node floor of {len(floor)}"),
                                                             ("full", None, ["--defer-full"], "complete Node lane"))):
        chosen = test_selection.TestSelection(tier, "base", (module,), (), (), "policy", 1, node_tests=node_tests)
        monkeypatch.setattr(test_selection, "select_tests", lambda *a, chosen=chosen, **k: chosen)
        evidence = tmp_path / str(index)
        with pytest.raises(KeyboardInterrupt):
            cli.main(["--selected", "--keep-going", *flags, "--evidence-dir", str(evidence)])
        row = json.loads((evidence / "selection.json").read_text(encoding="utf-8"))
        assert row["node"] == "failure" and lanes[-1] == node_tests
        assert row["node_tests"] == (list(floor) if node_tests else None)
        assert row["node_problem"] == f"the {lane} did not run to completion (runner exit 2)"
        assert lane in capsys.readouterr().out


def test_a_selected_leg_hands_node_its_floor_and_a_defer_full_or_each_commit_leg_every_web_test(tmp_path, monkeypatch):
    """#5253 through `main` and a real selection of a candidate holding the six floor web tests and a red seventh,
    changed outside the lane's inputs: plain --selected starts Node on the six; --defer-full alone (no escalation, no
    --each-commit) and --each-commit on all seven, and the records say which. With no web test the record names
    none, never the whole lane. Node itself is not started: the argv `_node_lane` gives it is the evidence."""
    import types

    from ouroboros import preflight_node

    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    floor, red = sorted(test_selection.NODE_FLOOR_TESTS), "tests/zz_red.test.js"
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_floor.py": "minimal witness"})
    monkeypatch.setattr(preflight_node, "resolve_node", lambda: "node")
    monkeypatch.setattr(preflight_node, "probe_node_version", lambda node: "24.0.0")
    handed = []

    def node_verdict(label, argv, cwd, node):  # what Node would answer for the files the lane starts it with
        files = argv(types.SimpleNamespace(workers=1))
        handed.append(files[files.index("--test-concurrency=1") + 1:])
        return int(red in handed[-1])

    def stop_at_the_warm(*_args):  # the record is on disk before the warm; no Python pass runs here
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_run", node_verdict)
    monkeypatch.setattr(cli, "_warm_bytecode", stop_at_the_warm)
    for name in ("GITHUB_OUTPUT", "GITHUB_STEP_SUMMARY", "OUROBOROS_PREFLIGHT_SERIAL"):
        monkeypatch.delenv(name, raising=False)
    base = {"tests/conftest.py": "", "tests/test_floor.py": "def test_floor(): pass\n", "leaf.py": "value = 1\n"}
    web = {**{f"web/{path}": "// green\n" for path in floor}, f"web/{red}": "// red\n"}

    def candidate(name, files):
        (tmp_path / name).mkdir()
        repo = _make_repo(tmp_path / name, files)
        (repo / "leaf.py").write_text("value = 2\n", encoding="utf-8")  # no input of the Node lane
        return repo

    def leg(repo, name, *flags):  # its evidence outside the checkout: a later leg reads the same changes
        monkeypatch.setattr(cli, "REPO", repo)
        with pytest.raises(KeyboardInterrupt):
            cli.main(["--selected", "--keep-going", *flags, "--evidence-dir", str(tmp_path / name)])
        return json.loads((tmp_path / name / "selection.json").read_text(encoding="utf-8"))

    suite = candidate("suite", {**base, **web})
    for name, flags, ran, recorded in (("plain", [], floor, floor), ("defer", ["--defer-full"], [*floor, red], None),
                                        ("each", ["--each-commit"], [*floor, red], None)):
        row = leg(suite, name, *flags)
        assert handed[-1] == ran and (row["tier"], row["node_tests"]) == ("selected", recorded), name
        assert row["node"] == ("failure" if red in ran else "success"), name
    started = len(handed)
    row = leg(candidate("bare", base), "bare", "--defer-full")
    assert len(handed) == started and (row["node"], row["node_tests"]) == ("success", [])


def test_a_long_selection_runs_its_xdist_pass_in_parts_that_hold_every_test_once(tmp_path, monkeypatch):
    """A worker keeps every module and test of its pass, and in one pass the whole suite outgrew a 16 GB runner (#6040). A pass
    whose worker died under a test goes on without that test (#6252)."""
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    names = ["a", "b", "c", "d", odd := "e[linux]", "f"]  # a name that spells a parameter is still a module's
    module = ("import pytest\n\n\n@pytest.mark.parametrize('n', range(3))\ndef test_plain(n):\n    assert n != {red}\n\n\n"
              "@pytest.mark.serial('exclusive')\ndef test_alone():\n    pass\n")
    repo = _make_repo(tmp_path, {
        ".gitignore": "__pycache__/\n.pytest_cache/\n",
        "pytest.ini": "[pytest]\nmarkers =\n    serial: serial lane\n",
        "tests/conftest.py": "def pytest_addoption(parser): parser.addoption('--ci-evidence-dir')\n\n\n"
                             "def pytest_testnodedown(node, error):  # a dead worker ends the session, as in this suite\n"
                             "    if error:\n        node.config.pluginmanager.get_plugin('dsession').triggershutdown()\n",
        **{f"tests/test_{name}.py": module.format(red=1 if name == odd else 9) for name in names},
        "tests/test_f.py": "import os\nimport pytest\n\n\n@pytest.mark.xdist_group('one worker')\n@pytest.mark.parametrize('n', range(3))\n"
                           "def test_plain(n):\n    if n == 1 and 'PYTEST_XDIST_WORKER' in os.environ:\n        os._exit(1)\n\n\n"
                           "@pytest.mark.serial('exclusive')\ndef test_alone():\n    pass\n",
    })
    monkeypatch.setattr(cli, "REPO", repo)
    monkeypatch.setattr("ouroboros.preflight_inventory.pass_modules", lambda admitted: 2)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {"tests/test_a.py": "minimal witness"})
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # nested slots: the selected passes run two real workers
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    monkeypatch.setattr(cli, "_node_lane", lambda: (0, ""))
    launches = refuse_long_pytest_launches(monkeypatch)

    def run(name, *options):
        evidence = tmp_path / name
        assert cli.main(["--selected", "--base", "HEAD", "--full-tests", "--test-reason", "all of it",
                         "--evidence-dir", str(evidence), *options]) == 1
        return evidence, json.loads((evidence / "selection.json").read_text(encoding="utf-8"))

    evidence, row = run("whole", "--keep-going")
    parts = ["parallel", "parallel-2", "parallel-3"]
    assert row["tier"] == "full" and row["outcomes"] == {
        "parallel": "success", "parallel-2": "failure", "parallel-3": "failure", "serial": "success", "parallel-3-round-2": "success"}
    assert [Path(argv[argv.index("--ci-evidence-dir") + 1]) for argv in launches] == [evidence / name for name in row["outcomes"]]
    held = [row["inventory"][label]["expected"] for label in parts]
    assert [sorted({node.split("::")[0] for node in ids}) for ids in held] == [
        ["tests/test_a.py", "tests/test_d.py"], ["tests/test_b.py", f"tests/test_{odd}.py"], ["tests/test_c.py", "tests/test_f.py"]]
    assert sorted(node for ids in held for node in ids) == [
        f"tests/test_{name}.py::test_plain[{n}]" for name in names for n in range(3)]  # every test, and each once
    broken, killer = row["inventory"]["parallel-3"], "tests/test_f.py::test_plain[1]"
    assert all(sorted(row["inventory"][label]["executed"]) == sorted(row["inventory"][label]["expected"])
               for label in row["outcomes"] if label != "parallel-3")
    assert (broken["failed"], broken["went_on"], "problem" in broken) == ([killer], "parallel-3-round-2", False)
    assert sorted([killer, *broken["executed"], *row["inventory"]["parallel-3-round-2"]["executed"]]) == sorted(broken["expected"])
    assert row["inventory"]["serial"]["executed"] == [f"tests/test_{name}.py::test_alone" for name in names]
    assert row["inventory"]["parallel-2"]["failed"] == [f"tests/test_{odd}.py::test_plain[1]"]
    # Without --keep-going failed tests end the run before its next pass, never before the other parts of theirs.
    assert run("stopped")[1]["outcomes"] == {
        "parallel": "success", "parallel-2": "failure", "parallel-3": "failure", "serial": "skipped"}
    # The one-process rollback has no workers to fill: it stays one session over everything.
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_SERIAL", "1")
    row = run("rollback", "--keep-going")[1]
    assert row["outcomes"] == {"parallel": "skipped", "serial": "skipped", "single": "failure"}
    assert len(row["inventory"]["single"]["executed"]) == 4 * len(names)


def _cli_over(monkeypatch, *files):
    """The command over a selection already made: it asks no Git, runs no Node and warms nothing."""
    spec = importlib.util.spec_from_file_location("selected_cli", Path(__file__).resolve().parents[1] / "scripts/run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    chosen = test_selection.TestSelection("selected", "base", files, (), (), "policy", len(files))
    monkeypatch.setattr(test_selection, "select_tests", lambda *_args, **_kwargs: chosen)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {})
    monkeypatch.setattr(cli, "_node_lane", lambda: (0, ""))
    monkeypatch.setattr(cli, "_warm_bytecode", lambda *_args: None)
    for name in ("OUROBOROS_PREFLIGHT_SERIAL", "GITHUB_OUTPUT"):
        monkeypatch.delenv(name, raising=False)
    return cli


def test_the_parts_are_planned_for_every_worker_the_run_may_get(tmp_path, monkeypatch):
    """Another run may end before this one's first part, which then reserves the slots the other held."""
    from ouroboros import host_memory, test_parallelism

    cli = _cli_over(monkeypatch, "tests/test_a.py")
    monkeypatch.setattr(cli, "_cpu_default", lambda: 12)
    monkeypatch.setattr(test_parallelism, "other_runs", lambda: test_parallelism.HostRuns(slots=11))
    monkeypatch.setattr(test_parallelism, "physical_memory", lambda: host_memory.MemorySnapshot(30 * 2**30, 24 * 2**30))
    for name in ("OURO_TEST_WORKER_BUDGET", "OUROBOROS_PREFLIGHT_TEST_WORKERS"):
        monkeypatch.delenv(name, raising=False)

    def plan(_files, admitted, _machines):  # nothing runs: only what the plan is made of
        raise KeyboardInterrupt(admitted.workers, admitted.room_bytes // 2**30)

    monkeypatch.setattr("ouroboros.preflight_inventory.parts", plan)
    with pytest.raises(KeyboardInterrupt) as planned:
        cli.main(["--selected", "--evidence-dir", str(tmp_path / "evidence")])
    assert planned.value.args == (12, 21)


@pytest.mark.parametrize("ended, code, goes_on", [
    ("tests failed", 1, True), ("a process outlived it", 1, False), ("its journal has no end", 0, False), ("stopped for memory", 2, False)])
def test_only_failed_tests_let_the_other_parts_of_a_pass_run(tmp_path, monkeypatch, ended, code, goes_on):
    """Without --keep-going: one pass runs on past a failed test, and nothing runs on past a session that ended badly."""
    cli = _cli_over(monkeypatch, "tests/test_a.py", "tests/test_b.py", "tests/test_c.py")
    monkeypatch.setattr("ouroboros.preflight_inventory.pass_modules", lambda admitted: 1)
    evidence = tmp_path / "evidence"

    def run(label, _argv, _cwd):
        first, test = label == "parallel", f"{label}::test"
        failed = first and ended == "tests failed"
        rows = [{"event": "start"}, {"event": "collection", "ids": [test]},
                *([{"event": "report", "when": "call", "nodeid": test, "outcome": "failed"}] if failed else []),
                {"event": "report", "when": "teardown", "nodeid": test, "outcome": "passed"},
                *([] if first and ended == "its journal has no end" else [{"event": "finish", "exitcode": int(failed)}])]
        (evidence / f"inventory-{label}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        return code if first else 0

    monkeypatch.setattr(cli, "_run", run)
    assert cli.main(["--selected", "--evidence-dir", str(evidence)]) == (code or 1)
    outcomes = json.loads((evidence / "selection.json").read_text(encoding="utf-8"))["outcomes"]
    assert outcomes == {"parallel": "failure", **dict.fromkeys(("parallel-2", "parallel-3"), "success" if goes_on else "skipped"),
                        "serial": "skipped"}


def _machine(cli, monkeypatch, evidence, options, *, red=(), dead=(), cut="", gone="", began=True):
    """One machine's selected run, whose passes only leave the records real ones would: its exit, the passes it started and its
    selection.json. ``dead``: the modules whose test takes its worker with it, which ends that pass while the next test runs
    beside it (not ``began``: the worker dies before that test, which xdist then names all the same); ``cut``: the one that is
    running when the machine itself stops; ``gone``: the one a further round does not find. The only test of ``test_a`` belongs
    to the serial pass."""
    from ouroboros.test_parallelism import Admission, HostRuns
    from tests.test_post_merge_check import _identified, _row, _whole

    started, alone = [], "tests/test_a.py::test_alone"

    def run(label, argv, _cwd, *_node):
        started.append(label)
        scope = plugin_scope(argv(Admission(4, HostRuns())), evidence / "probe")
        tests = [alone] if label == "serial" else [
            f"{path}::test_it" for path in scope if path != "tests/test_a.py" and not ("round" in label and path == gone)]
        broken = next((node for node in tests if node.split("::")[0] in (*dead, cut) and label != "serial"), None)
        done = tests[:tests.index(broken)] if broken else tests
        beside = tests[len(done) + 1:len(done) + 2] if broken else []
        code = int(bool(broken) or any(node.split("::")[0] in red for node in done)) if tests else 5
        reports = [row for node in done for row in _whole(node, _row(node, "failed" if node.split("::")[0] in red else "passed"))]
        raw = [node + "[made-at-collection]" for node in tests]
        stopped = bool(broken) and broken.startswith(cut or "-")
        rows = [{"event": "start"}, {"event": "evidence_session", "session": label}, {"event": "collection", "ids": raw},
                *({"event": "running", "nodeid": node} for node in (*raw[:len(done)], *raw[len(done) + (not began):len(done) + 2 * bool(broken)])),
                *({"event": "report", "when": "teardown", "nodeid": node, "outcome": "passed"} for node in raw[:len(done)]),
                *([] if not broken or stopped else [{"event": "report", "when": "???", "nodeid": raw[len(done)], "outcome": "failed"}]),
                *([] if stopped else [{"event": "finish", "exitcode": code}])]
        (evidence / f"inventory-{label}.jsonl").write_text("\n".join(map(json.dumps, rows)) + "\n", encoding="utf-8")
        if broken and not stopped:
            reports += [_row(broken, phase="setup"), _row(broken, "failed", phase="crash"), *(_row(node, phase="setup") for node in beside)]
        (evidence / label).mkdir(exist_ok=True)
        journal = [{"event": "session", "session": label}, *({"event": "start", "nodeid": node} for node in (*done, *filter(None, [broken]), *beside)),
                   *({"event": "report", **row} for row in reports), *({"event": "finish", "nodeid": node} for node in done)]
        (evidence / label / "events.jsonl").write_text("\n".join(map(json.dumps, journal)) + "\n", encoding="utf-8")
        if stopped:
            raise KeyboardInterrupt
        _identified(evidence / label, reports, platform="Windows", session=label, exit_code=code,
                    **({"selected": tests} if label == "serial" else {"collected": len(tests)}))
        return code

    monkeypatch.setattr(cli, "_run", run)
    try:
        code = cli.main(["--selected", "--keep-going", "--evidence-dir", str(evidence), *options])
    except KeyboardInterrupt:
        code = None
    return code, started, json.loads((evidence / "selection.json").read_text(encoding="utf-8"))


def test_machines_share_the_xdist_pass_and_the_leg_runs_what_none_of_them_finished(tmp_path, monkeypatch):
    """post-merge.yml's `windows-part` machines and the Windows leg after them (#6252): every module runs to its end once, what a
    pass that broke off saw stays red, and the check measures the range as if one machine had run it all."""
    from scripts import post_merge_check as pmc
    from tests.test_post_merge_check import HEAD, _identified, _whole

    files = tuple(f"tests/test_{name}.py" for name in "abcdefghijkl")
    cli = _cli_over(monkeypatch, *files)
    monkeypatch.setattr(cli, "MACHINE_PASSES", 2)
    monkeypatch.setattr(test_selection, "FLOOR_TESTS", {files[0]: "its test is the serial pass's"})
    parts = tmp_path / "parts"

    def machine(number, attempt=1, **how):
        return _machine(cli, monkeypatch, parts / f"post-merge-part-{number}-77-{attempt}", ["--part", f"{number}/3"], **how)

    # Each runs every third pass, and one pass that breaks off does not end the others; no Node lane, no serial pass.
    code, started, row = machine(1, red={"tests/test_d.py"}, cut="tests/test_j.py")
    assert (code, started) == (None, ["parallel", "parallel-4"]) and "node" not in row
    assert row["outcomes"] == {"parallel": "success", "parallel-4": "skipped"} and row["part"] == [1, 3]
    assert "made-at-collection" not in json.dumps(row)  # a raw id may hold what no public artifact shows
    assert machine(2, red={"tests/test_e.py"})[:2] == (1, ["parallel-2", "parallel-5"])
    # What a test left that took its worker with it runs last there: a machine cut in it has its other passes done.
    assert machine(3, dead={"tests/test_c.py"}, cut="tests/test_i.py")[:2] == (None, ["parallel-3", "parallel-6", "parallel-3-round-2"])

    leg, options = tmp_path / "leg", ["--parts", "3", "--parts-from", str(parts)]
    code, started, row = _machine(cli, monkeypatch, leg, options)
    assert (code, started) == (1, ["parallel-3", "parallel-4", "serial"])  # the red of another machine is this run's too
    assert row["outcomes"] == {**dict.fromkeys(("parallel", *(f"parallel-{n}" for n in range(2, 7)), "serial"), "success"),
                               "parallel-5": "failure"}
    assert sorted(node.split("::")[0] for inventory in row["inventory"].values() for node in inventory["executed"]) == sorted(files)
    assert {label: why for label, why in row["shared"].items() if why} == dict.fromkeys(
        ("parallel-3", "parallel-4"), "on its machine: did not finish")

    retried = lambda ids, directory: _identified(directory, [r for node in ids for r in _whole(node)], selected=ids)  # noqa: E731
    record = pmc.classify(leg, run=retried, node=lambda: 0)
    assert record["problems"] == [] and record["selection_executed"]
    assert [(red["id"], red["why"], red["retry"]) for red in record["failed"]] == [  # no second run excuses a worker's crash
        ("tests/test_c.py::test_it", "its worker crashed on the machine that began this pass", "not run, as it ends its process")]
    assert [red["id"][11] for red in record["flaky"]] == ["d", "e"]  # and none that only ran when its machine stopped
    wanted = [f"{path}::test_it" for path in files[1:]]
    settled = pmc.same_run_verdicts(leg, wanted, head=HEAD, system="windows", run_id="77", attempt="1")
    assert settled == {node: "kept" if node[11] in "cde" else "passed" for node in wanted}
    (leg / "base.json").write_text(json.dumps({"base": "base", "head": HEAD}), encoding="utf-8")
    (leg / "classification.json").write_text(json.dumps(record), encoding="utf-8")
    text = pmc.render_summary(leg, system="windows", debt=[])[0]
    assert "The parallel pass was shared by 3 machines in 6 parts" in text and "Left to this machine: parallel-3 (on its machine: " in text

    # A later attempt of a machine answers first and an earlier one for what it lacks; one over another selection not at all.
    machine(1, attempt=2, cut="tests/test_g.py")
    assert machine(3, attempt=2, dead={"tests/test_c.py"})[:2] == (1, ["parallel-3", "parallel-6", "parallel-3-round-2"])
    code, started, row = _machine(cli, monkeypatch, tmp_path / "again", options)
    assert (code, started) == (1, ["parallel-4", "serial"])  # a pass that went on comes with the round it went on in
    assert (row["outcomes"]["parallel-3"], row["outcomes"]["parallel-3-round-2"]) == ("failure", "success")
    record = pmc.classify(tmp_path / "again", run=retried, node=lambda: 0)
    assert record["selection_executed"] and [red["why"] for red in record["failed"]] == ["its worker crashed"]
    assert machine(1, attempt=3)[0] == 0  # the floor's test belongs to the serial pass, which is the leg's: no red of this machine
    monkeypatch.setattr(test_selection, "select_tests", lambda *_args, **_kwargs: test_selection.TestSelection(
        "selected", "base", files[:-1], (), (), "policy", len(files)))
    code, started, row = _machine(cli, monkeypatch, tmp_path / "other", options)
    assert (code, len(started), row["cut"]) == (0, 7, {}) and set(row["shared"].values()) == {"no record of it came from another machine"}
    # Nothing arrived, and nothing was shared: the leg runs all of it, as the check of a small window does.
    assert _machine(cli, monkeypatch, tmp_path / "alone", ["--parts", "3", "--parts-from", str(tmp_path / "none")])[0] == 0
    assert _machine(cli, monkeypatch, tmp_path / "small", ["--parts", "0", "--parts-from", str(parts)])[1] == ["parallel", "serial"]


def test_a_pass_goes_on_without_the_tests_that_took_their_workers_with_them(tmp_path, monkeypatch):
    """One hanging test ended a Windows pass that still owed 21,747 others, which no check of that range then ran (#6252)."""
    from scripts import post_merge_check as pmc
    from tests.test_post_merge_check import HEAD, _identified, _row, _whole

    files, asked = [f"tests/test_{name}.py" for name in "abcdefghijkl"], []
    cli = _cli_over(monkeypatch, *files)

    def check(name, dead, **how):
        code, started, row = _machine(cli, monkeypatch, tmp_path / name, [], red={"tests/test_b.py", "tests/test_h.py"},
                                      dead={f"tests/test_{letter}.py" for letter in dead}, **how)
        assert code == 1 and started[:2] == ["parallel", "serial"]
        record = pmc.classify(tmp_path / name, run=lambda ids, directory: asked.append(ids) or _identified(
            directory, [row for node in ids for row in _whole(node, _row(node, "failed"))], selected=ids), node=lambda: 0)
        settled = pmc.same_run_verdicts(tmp_path / name, [f"{path}::test_it" for path in files[1:]], head=HEAD, system="windows",
                                        run_id="77", attempt="1")
        return started[2:], row["outcomes"], record, "".join(node[11] for node, answer in settled.items() if answer == "passed")

    # Reds on both sides of them were seen whole, so a repeat confirms each for the bisection.
    further, outcomes, record, settled = check("two", "cf")
    assert further == ["parallel-round-2", "parallel-round-3"] and outcomes["parallel-round-3"] == "failure"
    assert record["problems"] == [] and record["selection_executed"] and record["selection"]["calls"] == {
        "parallel": 2, "serial": 1, "parallel-round-2": 3, "parallel-round-3": 6}
    assert {red["id"][11]: (red["why"], red["retry"]) for red in record["failed"]} == {
        **dict.fromkeys("bh", ("failed in call", "failed")), **dict.fromkeys("cf", ("its worker crashed", "not run, as it ends its process"))}
    assert asked == [["tests/test_b.py::test_it", "tests/test_h.py::test_it"]]  # one that ends its worker would end this process too
    assert settled == "degijkl"  # a test that passed in any round closes its issue row: no later check may run it again
    # Nothing is left behind the last test, and nothing runs then.
    further, _outcomes, record, settled = check("last", "l")
    assert settled == "cdefgijk"
    assert further == [] and record["selection_executed"]
    # Each test it left is accounted for: one that the next round does not find was never run.
    further, _outcomes, record, settled = check("gone", "c", gone="tests/test_g.py")
    assert settled == "efijkl"  # then the one that ran beside the crash is not accounted for either
    assert further == ["parallel-round-2"] and not record["selection_executed"]
    assert record["not_run"] == {"parallel": ["tests/test_g.py::test_it[made-at-collection]"]}
    # A worker that died between two tests took none with it: xdist names the next one, which never began.
    further, _outcomes, record, _settled = check("idle", "c", began=False)
    assert further == [] and not record["selection_executed"]
    # Three times at most: a hanging test costs a quarter of an hour, and the step has its limit.
    further, _outcomes, record, _settled = check("many", "cdefg")
    assert further == ["parallel-round-2", "parallel-round-3", "parallel-round-4"] and not record["selection_executed"]


@pytest.mark.parametrize("ended", [{}, {"code": 2}, {"exitcode": None}, {"failed_phases": ["call"]}, {"problem": "worker collections disagree"},
                                   {"parallel": False}, {"label": "parallel-2-round-4"}])
def test_only_a_named_test_and_a_clean_end_let_a_pass_go_on(tmp_path, monkeypatch, ended):
    """A worker that died under no test, a process that outlived the pass or a session without its end say nothing of the rest."""
    from ouroboros import preflight_inventory as inventory

    cli = _cli_over(monkeypatch, "tests/test_a.py")
    monkeypatch.setattr(inventory, "repeat_pass", lambda _spec, ids, label, **_how: (label, sorted(ids)))
    row = {"expected": ["a", "b", "c"], "executed": ["a"], "failed": ["b"], "failed_phases": ["???"], "exitcode": 1, "problem": inventory.IDS_DIFFER}
    row.update((key, value) for key, value in ended.items() if key in row)
    spec, before = SimpleNamespace(label=ended.get("label", "parallel-2"), parallel=ended.get("parallel", True)), dict(row)
    further = cli._goes_on(spec, ended.get("code", 1), row, tmp_path)
    if ended:
        assert further is None and row == before
    else:
        assert further == ("parallel-2-round-2", ["c"]) and row["went_on"] == "parallel-2-round-2" and "problem" not in row


def test_the_post_merge_check_owes_every_part_of_the_xdist_pass(tmp_path):
    """A part is a pass of its own there: its reds are read, one that did not run is a problem, and while a part is
    unaccounted for this run settles no expected failure, since a test of that part may share its public id."""
    from scripts import post_merge_check as pmc
    from tests.test_post_merge_check import HEAD, _bound_inventory, _identified, _row, _selection, _whole, _xfail

    breach, red, alone = "tests/a.py::test_breach", "tests/b.py::test_red", "tests/s.py::test_alone"

    def check(second):
        inventory = {"parallel": _bound_inventory("parallel", [breach], 0), "serial": _bound_inventory("serial", [alone], 0)}
        if second != "skipped":
            inventory["parallel-2"] = _bound_inventory("parallel-2", [red], 1)
        _selection(tmp_path, inventory=inventory)
        record = json.loads((tmp_path / "selection.json").read_text(encoding="utf-8"))
        record["outcomes"] = {"parallel": "success", "parallel-2": second, "serial": "success"}
        record["outcome"] = "failure"
        (tmp_path / "selection.json").write_text(json.dumps(record), encoding="utf-8")
        _identified(tmp_path / "parallel", _whole(breach, _xfail(breach)), collected=1, session="parallel")
        _identified(tmp_path / "serial", _whole(alone), selected=[alone], session="serial")
        again = lambda _ids, directory: _identified(directory, _whole(red, _row(red, "failed")), selected=[red])  # noqa: E731
        return (pmc.classify(tmp_path, run=again, node=lambda: 0),
                pmc.same_run_verdicts(tmp_path, [breach], head=HEAD, system="linux", run_id="77", attempt="1"))

    record, settled = check("skipped")
    assert record["problems"] == ["the parallel-2 pass did not run"] and not record["selection_executed"]
    assert settled == {breach: "kept"}
    _identified(tmp_path / "parallel-2", _whole(red, _row(red, "failed")), collected=1, exit_code=1, session="parallel-2")
    record, settled = check("failure")
    assert record["problems"] == [] and record["selection_executed"]
    assert [(row["id"], row["pass"], row["retry"]) for row in record["failed"]] == [(red, "parallel-2", "failed")]
    assert record["selection"]["calls"] == {"parallel": 1, "parallel-2": 1, "serial": 1} and settled == {breach: "xfailed"}
