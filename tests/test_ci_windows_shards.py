"""Whole-file shards of every OS preserve both passes and cannot publish incomplete proof."""
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest
import yaml

from ouroboros.preflight_runner import LANE_EXCLUSION_EXPR, PARALLEL_PASS_FLAGS, SERIAL_PASS_FLAGS
from tests._shared import suite_python
from tests.ci_evidence import file_shards, reconcile_shards
from tests.ci_verdicts import PLANNED_SHARDS_ENV
from ouroboros.test_parallelism import NESTED_WORKERS_ENV

ROOT = Path(__file__).resolve().parents[1]
SHA, RUN = "a" * 40, "42"
EXPRESSIONS = {name: f"{prefix}exclusive and {LANE_EXCLUSION_EXPR}"
               for name, prefix in (("parallel", "not "), ("serial", ""))}
# The full-test matrix: runner image, `runner.os` (the artifacts' OS name) and its shard count.
SHARDED = (("ubuntu-latest", "Linux", 4), ("macos-latest", "macOS", 4), ("windows-latest", "Windows", 8))
LANES = {"parallel": "parallel", "serial": "exclusive"}  # evidence label -> `run_tests.py --lane-pass`
PASS_FLAGS = {"parallel": PARALLEL_PASS_FLAGS, "serial": SERIAL_PASS_FLAGS}


def test_file_assignment_keeps_modules_and_balances_independent_of_input_order():
    weights = {"tests/b.py": 9, "tests/a.py": 9, "tests/c.py": 5, "tests/d.py": 4}
    expected = {"tests/a.py": 1, "tests/b.py": 2, "tests/c.py": 1, "tests/d.py": 2}
    assert file_shards(weights, 2) == expected
    assert file_shards(dict(reversed(list(weights.items()))), 2) == expected
    assert set(file_shards(weights, 1).values()) == {1}


def test_real_pytest_manifests_and_xdist_prove_both_passes_by_whole_file(tmp_path):
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    for name, parallel, serial in (("mixed", 4, 3), ("credential_shapes", 3, 2), ("services_tool_v2", 2, 2)):
        (suite / "tests" / f"test_{name}.py").write_text(
            "import pytest\n"
            "calls = 0\n"
            "@pytest.fixture(scope='module')\n"
            "def shared():\n"
            "    global calls\n"
            "    calls += 1\n"
            "    return calls\n"
            f"@pytest.mark.parametrize('n', range({parallel}), ids={['x@y', 'x::y', 'x@y::z', 'plain'][:parallel]!r})\n"
            "def test_parallel(n, shared): assert shared == 1\n"
            "@pytest.mark.serial('exclusive')\n"
            f"@pytest.mark.parametrize('n', range({serial}), ids={['x@y', 'x::y', 'x@y::z'][:serial]!r})\n"
            "def test_serial(n, shared): assert shared == 1\n"
            "@pytest.mark.ui_browser\n"
            "def test_excluded(): raise AssertionError('opt-in lane ran')\n", encoding="utf-8")
    entry = tmp_path / "run.py"
    entry.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"os.chdir({str(suite)!r})\n"
        f"os.environ.update(GITHUB_SHA={SHA!r}, GITHUB_RUN_ID={RUN!r}, GITHUB_RUN_ATTEMPT='1')\n"
        "import pytest\n"
        "raise SystemExit(pytest.main(sys.argv[1:]))\n", encoding="utf-8")
    assignments, selections = {}, {}
    for lane in EXPRESSIONS:
        for shard in (None, 1, 2):
            public = tmp_path / ("manifest/attempt1" if shard is None else f"shards/shard{shard}-attempt1") / lane
            args = ["tests/", "-p", "tests.conftest", "--rootdir", str(suite), "--confcutdir", str(suite),
                    "-o", "addopts=", "-m", EXPRESSIONS[lane], "-q", "--ci-evidence-dir", str(public)]
            args += (["--default-suite-manifest", "--collect-only"] if shard is None
                     else [f"--default-suite-shard={shard}/2"])
            if lane == "parallel" and shard is not None:
                args += ["-n", "2", "--dist", "loadgroup", "--max-worker-restart=0"]
            result = subprocess.run(
                [sys.executable, "-I", "-S", str(ROOT / "scripts/safe_test.py"),
                 "--temp-parent", str(tmp_path), "--", suite_python(), str(entry), *args],
                env={**os.environ, NESTED_WORKERS_ENV: "2"},
                capture_output=True, text=True, encoding="utf-8", timeout=90)
            assert result.returncode == 0, result.stdout + result.stderr
            data = json.loads((public / "results.json").read_text(encoding="utf-8"))
            proof = data[f"default_{lane}"]
            assert data["session_exit_code"] == 0
            if shard is None:
                selections[lane] = set(proof["full"])
                assert not data["reports"] and "shard" not in proof
            else:
                assignments[lane, shard] = set(proof["assigned"])
                assert {row["nodeid"] for row in data["reports"]} == assignments[lane, shard]
        gaps, _ = reconcile_shards(tmp_path / "manifest", tmp_path / "shards", count=2,
                                   sha=SHA, run_id=RUN, lane_key=f"default_{lane}")
        assert gaps == []
        assert assignments[lane, 1].isdisjoint(assignments[lane, 2])
        assert assignments[lane, 1] | assignments[lane, 2] == selections[lane]
    # test_services_tool_v2.py's whole-file mark is a bare `serial` (tests/conftest.py): the xdist pass holds it.
    assert len(selections["parallel"]) == 9 and len(selections["serial"]) == 7
    assert selections["parallel"].isdisjoint(selections["serial"])
    owners = {}
    for (_, shard), nodes in assignments.items():
        for node in nodes:
            path = node.split("::", 1)[0]
            assert owners.setdefault(path, shard) == shard  # Even the mixed-marker file stays together.
    # The full-selection guard also refuses an explicit narrowing control.
    narrowed = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "scripts/safe_test.py"),
         "--temp-parent", str(tmp_path), "--", suite_python(), str(entry),
         *args, "-k", "test_parallel"], capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert narrowed.returncode != 0 and "DEFAULT_SUITE_INCOMPLETE" in narrowed.stderr


def _proofs(tmp_path, lane):
    full = [f"tests/{name}.py::test_case[{index}]" for name in "abcd" for index in range(3)]
    weights = dict(Counter(node.split("::", 1)[0] for node in full))
    owners = file_shards(weights, 2)
    paths = {}
    for shard in (None, 1, 2):
        proof = {"full": full, "file_weights": [[path, weight] for path, weight in weights.items()]}
        if shard:
            proof.update(shard=[shard, 2], assigned=[node for node in full if owners[node.split("::", 1)[0]] == shard])
        path = tmp_path / ("manifest/attempt1" if shard is None else f"shards/shard{shard}-attempt1") / "results.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({
            lane: proof, "session_exit_code": 0,
            "github": {"sha": SHA, "run_id": RUN, "run_attempt": "1"},
            "reports": [{"nodeid": node, "phase": "call", "outcome": "passed"}
                        for node in proof.get("assigned", [])]}), encoding="utf-8")
        paths[shard] = path
    return paths


@pytest.mark.parametrize("lane", ["default_parallel", "default_serial"])
@pytest.mark.parametrize("fault", ["none", "missing node", "duplicate assignment", "duplicate execution",
    "wrong file", "weights", "missing projection", "missing lane", "red shard", "red manifest",
    "duplicate proof", "foreign run", "newer red", "newer green"])
def test_existing_reconciler_accepts_only_complete_default_proofs(tmp_path, lane, fault):
    paths = _proofs(tmp_path, lane)
    path = paths[None if fault == "red manifest" else 1]
    data = json.loads(path.read_text(encoding="utf-8"))
    if fault == "missing node":
        data["reports"].pop()
    elif fault == "duplicate assignment":
        data[lane]["assigned"].append(data[lane]["assigned"][0])
    elif fault == "duplicate execution":
        data["reports"].append(data["reports"][0])
    elif fault == "wrong file":
        data[lane]["assigned"][0] = "tests/b.py::test_case[0]"
    elif fault == "weights":
        data[lane]["file_weights"][0][1] += 1
    elif fault == "missing lane":
        data.pop(lane)
    elif fault in {"red shard", "red manifest"}:
        data["session_exit_code"] = 1
    elif fault == "foreign run":
        data["github"]["run_id"] = "43"
    elif fault == "duplicate proof":
        other = path.parent.with_name("duplicate")
        other.mkdir()
        shutil.copyfile(path, other / "results.json")
    elif fault.startswith("newer"):
        older = dict(data, session_exit_code=1)
        path.write_text(json.dumps(older), encoding="utf-8")
        path = path.parent.with_name("shard1-attempt2") / "results.json"
        path.parent.mkdir()
        data["github"]["run_attempt"] = "2"
        data["session_exit_code"] = int(fault == "newer red")
    path.write_text(json.dumps(data), encoding="utf-8")
    if fault == "missing projection":
        path.unlink()
    result = subprocess.run(
        [sys.executable, "-I", "-S", str(ROOT / "tests/ci_evidence.py"), "reconcile-shards",
         "--lane", lane, "--manifest", str(tmp_path / "manifest"), "--shards", str(tmp_path / "shards"),
         "--count", "2", "--sha", SHA, "--run-id", RUN, "--summary", str(tmp_path / "summary.md")],
        capture_output=True, text=True, encoding="utf-8", timeout=30)
    assert result.returncode == (0 if fault in {"none", "newer green"} else 1), result.stdout + result.stderr
    assert ("GAP " in result.stdout) == (result.returncode == 1)


@pytest.mark.parametrize("value", ["0/4", "1", "1/2/3"])
def test_invalid_file_shard_is_refused(value):
    from tests.default_lane import _shard

    with pytest.raises(pytest.UsageError, match="DEFAULT_SUITE_SHARD"):
        _shard(SimpleNamespace(getoption=lambda name: value))


def _jobs():
    return yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))["jobs"]


def _script(name):
    spec = importlib.util.spec_from_file_location(f"{name}_script", ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("label", ["parallel", "serial"])
def test_ci_lane_and_legacy_flags_execute_the_same_retry_targets(tmp_path, label):
    """Run the two passing recipes over one whole file and one exact retry case."""
    suite = tmp_path / "suite"
    (suite / "tests").mkdir(parents=True)
    (suite / "tests/conftest.py").touch()
    (suite / "conftest.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT)!r})\npytest_plugins = ['tests.conftest']\n", encoding="utf-8")
    (suite / "tests/test_whole.py").write_text(
        "import pytest\n"
        "@pytest.mark.serial('fixture')\ndef test_parallel(): pass\n"
        "@pytest.mark.serial('exclusive')\ndef test_serial(): pass\n"
        "@pytest.mark.ui_browser\ndef test_opt_in(): raise AssertionError('wrong lane')\n", encoding="utf-8")
    (suite / "tests/test_param.py").write_text(
        "import pytest\n"
        "@pytest.mark.parametrize('value', [1, 2], ids=['x@y::z', 'other'])\n"
        "def test_parallel(value): assert value == 1\n"
        "@pytest.mark.serial('exclusive')\n"
        "@pytest.mark.parametrize('value', [1, 2], ids=['x@y::z', 'other'])\n"
        "def test_serial(value): assert value == 1\n", encoding="utf-8")
    entry = tmp_path / "entry.py"
    entry.write_text(
        "import os, runpy, sys\n"
        f"from pathlib import Path\nos.chdir({str(suite)!r})\n"
        f"os.environ[{NESTED_WORKERS_ENV!r}] = '1'\n"
        f"main = runpy.run_path({str(ROOT / 'scripts/run_tests.py')!r})['main']\n"
        "main.__globals__['REPO'] = Path.cwd()\nraise SystemExit(main(sys.argv[1:]))\n", encoding="utf-8")
    whole, node = "tests/test_whole.py", f"tests/test_param.py::test_{label}[x@y::z]"
    ci_retry = _script("ci_retry")
    round_dir = tmp_path / "retry"
    round_dir.mkdir()
    argsfile = round_dir / "args file.txt"
    direct = ci_retry.write_argsfile(argsfile, [whole, node])
    command = [suite_python(), str(entry), "--lane-pass", LANES[label], whole, "tests/test_param.py",
               "-q", "--tb=short", f"--ci-evidence-dir={tmp_path / 'original'}", "--default-suite-shard=1/2"]
    retried = ci_retry.retry_command(command, argsfile=argsfile, direct=direct, round_dir=round_dir)
    control = [suite_python(), str(entry), whole, node, "-m", EXPRESSIONS[label], *PASS_FLAGS[label],
               "-q", "--tb=short", f"--ci-evidence-dir={tmp_path / 'legacy'}"]
    for argv, proof in ((control, tmp_path / "legacy"), (retried, round_dir)):
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(ROOT / "scripts/safe_test.py"),
             "--temp-parent", str(tmp_path), "--evidence-dir", str(tmp_path / "raw"), "--", *argv],
            capture_output=True, text=True, encoding="utf-8", timeout=45)
        assert result.returncode == 0, result.stdout + result.stderr
        reports = json.loads((proof / "results.json").read_text(encoding="utf-8"))["reports"]
        assert {row["nodeid"] for row in reports if row["phase"] == "call" and row["outcome"] == "passed"} == {
            f"{whole}::test_{label}", node}


def _assert_the_runner_expands_each_pass(monkeypatch, tmp_path, steps, modules=("tests/",)):
    """Each `tests_<label>` step's runner command, as `run_tests.main` starts it and as a scripts/ci_retry.py round
    re-runs it: exactly the `-m "<expression>"` and flags the step spelled before `--lane-pass`, then its own
    paths and options. A round keeps the lane, names its tests by the argument file and drops only the shard."""
    run_tests, ci_retry = _script("run_tests"), _script("ci_retry")
    monkeypatch.delenv("OUROBOROS_TEST_EVIDENCE_ROOT", raising=False)
    started = []
    monkeypatch.setattr(run_tests, "_run", lambda name, argv, cwd: started.append(argv) or 0)
    rendered = {"${{ runner.temp }}": "RUNNER_TEMP", "${{ matrix.shard }}": "2", "${{ matrix.shards }}": "8",
                '$(cat "$RUNNER_TEMP/journal_modules.txt")': " ".join(modules)}
    for label, lane in LANES.items():
        text = steps[f"tests_{label}"]["run"]
        for expression, value in rendered.items():
            text = text.replace(expression, value)
        command = shlex.split(text)
        runner = command[command.index("--") + 1:]
        head = ["python", "scripts/run_tests.py", "--lane-pass", lane]
        assert runner[:4 + len(modules)] == [*head, *modules], runner
        own = runner[4 + len(modules):]
        assert "-m" not in own and not set(own) & set(PARALLEL_PASS_FLAGS + SERIAL_PASS_FLAGS), own
        expanded = [sys.executable, "-m", "pytest", "-m", EXPRESSIONS[label], *PASS_FLAGS[label]]
        round_dir = tmp_path / label / "retry-1"
        round_dir.mkdir(parents=True)
        argsfile = round_dir / "argsfile.txt"
        direct = ci_retry.write_argsfile(argsfile, ["tests/test_case.py::test_example[x@y::z]"])
        retried = ci_retry.retry_command(runner, argsfile=argsfile, direct=direct, round_dir=round_dir)
        assert retried[:5] == [*head, f"@{argsfile}"]  # the lane and its value survive the round
        round_own = [f"--ci-evidence-dir={round_dir}" if arg.startswith("--ci-evidence-dir=") else arg
                     for arg in own if not arg.startswith("--default-suite-shard")]
        assert retried[5:] == round_own
        for argv, after in ((runner, [*modules, *own]), (retried, [f"@{argsfile}", *round_own])):
            started.clear()
            assert run_tests.main(argv[2:]) == 0
            assert started == [[*expanded, *after]], label


@pytest.mark.parametrize("job, modules", [("quick-test", ("tests/",)),
                                         ("journal-persist", ("tests/test_store.py", "tests/test_store_import.py"))])
def test_the_other_wrapped_default_passes_hand_pytest_the_gates_expression_and_flags(monkeypatch, tmp_path, job, modules):
    """quick-test's shards and journal-persist's selected modules run the same two lanes (full-test-runs: below)."""
    steps = {step["id"]: step for step in _jobs()[job]["steps"] if "id" in step}
    _assert_the_runner_expands_each_pass(monkeypatch, tmp_path, steps, modules)


def test_every_os_runs_whole_file_shards_of_both_passes_and_its_checks_once(tmp_path, monkeypatch):
    job = _jobs()["full-test-runs"]
    # The legs come from the run's plan (tests/test_platform_ci_events.py runs that step per scope).
    assert job["needs"] == "shard-plan"
    assert job["strategy"]["matrix"] == {"include": "${{ fromJSON(needs.shard-plan.outputs.legs) }}"}
    assert job["strategy"]["fail-fast"] is False and "continue-on-error" not in job
    steps = {step["id"]: step for step in job["steps"] if "id" in step}
    for label in EXPRESSIONS:
        run, collect = steps[f"tests_{label}"], steps[f"manifest_{label}"]
        # The witness spells the expression (an independent oracle); the pass names its lane, never a `-m`.
        assert f'-m "{EXPRESSIONS[label]}"' in collect["run"] and " -m " not in run["run"]
        # scripts/ci_retry.py wraps each pass; the shard option stays its last argument.
        assert run["run"].startswith(
            f'python scripts/ci_retry.py --evidence-dir "${{{{ runner.temp }}}}/ci-evidence/{label}" '
            f"--accepted tests/accepted_failures.json -- python scripts/run_tests.py --lane-pass {LANES[label]} tests/ ")
        assert run["run"].endswith("--default-suite-shard=${{ matrix.shard }}/${{ matrix.shards }}")
        assert run["env"] == {"GH_TOKEN": "${{ github.token }}"}  # The accepted-failure check reads issues.
        assert "matrix.shard" not in run["if"]
        # Every OS witnesses its own two passes on its first shard.
        assert "matrix.shard == 1" in collect["if"] and "runner.os == 'Windows'" not in collect["if"]
        assert "--default-suite-shard" not in collect["run"] and "ci_retry" not in collect["run"]
        assert "--collect-only -q --default-suite-manifest" in collect["run"]
        assert "continue-on-error" not in run and "continue-on-error" not in collect
        assert run["timeout-minutes"] == (120 if label == "parallel" else 90)
    # What each pass and its retry round hand pytest: the expression and flags the step spelled before
    # `--lane-pass` (tests/test_preflight_runner.py compares them with the gate's own passes).
    _assert_the_runner_expands_each_pass(monkeypatch, tmp_path, steps)
    assert {"issues": "read"}.items() <= job["permissions"].items()
    for name in ("setup_node", "posix_tools", "select_posix_tools"):
        assert "matrix.shard" not in steps[name]["if"]  # Every runner needs the utilities and node.
    for name in ("tests_size", "attachment_browser_install", "attachment_browser", "composer_browser", "tracked_chromium"):
        assert "matrix.shard == 1" in steps[name]["if"]
    for step in job["steps"]:
        if "run_tests.py --node" in step.get("run", "") or "test_no_core_a2a_telegram_imports.py" in step.get("run", ""):
            assert "matrix.shard == 1" in step["if"]
    mandatory = {step["name"]: step for step in job["steps"] if step.get("name") in (
        "Require both shard projections", "Upload the shard proof", "Require both manifest projections",
        "Upload the manifests")}
    assert len(mandatory) == 4
    for step in mandatory.values():
        assert "continue-on-error" not in step and "!cancelled()" in step["if"]
        assert ("matrix.shard == 1" in step["if"]) is ("manifest" in step["name"])
        if "Upload" in step["name"]:
            assert step["with"]["if-no-files-found"] == "error"
            # The reconciliation sorts the artifacts by OS, then judges this commit, run and attempt.
            assert all(f"{key}" in step["with"]["name"] for key in (
                "runner.os", "github.sha", "github.run_id", "github.run_attempt"))
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("workflow shell unavailable on this host")
    # A pass proves itself by its export, or, killed before it, by its journal and its retry verdict.
    cases = [({}, True), ({"parallel": ("events.jsonl", "verdict.json")}, True),
             ({"serial": ("events.jsonl",)}, False), ({"parallel": ("verdict.json",)}, False),
             ({"serial": ()}, False), ({"parallel": ("results.json:empty",)}, False)]
    for number, (changes, accepted) in enumerate(cases):
        temp = tmp_path / f"shard-case-{number}"
        for label in EXPRESSIONS:
            for name in changes.get(label, ("results.json",)):
                (temp / "ci-evidence" / label).mkdir(parents=True, exist_ok=True)
                (temp / "ci-evidence" / label / name.split(":")[0]).write_text(
                    "" if name.endswith(":empty") else "{}", encoding="utf-8")
        command = mandatory["Require both shard projections"]["run"].replace("${{ runner.temp }}", str(temp))
        # As `shell: bash` runs it: errexit stops the loop at the first pass without a proof.
        result = subprocess.run([bash, "--noprofile", "--norc", "-eo", "pipefail", "-c", command],
                                capture_output=True, timeout=10)
        assert (result.returncode == 0) is accepted, changes
    command = mandatory["Require both manifest projections"]["run"]
    assert command.count("test -s ") == 2  # Manifests are not retried: only their export proves them.
    command = command.replace("${{ runner.temp }}", str(tmp_path))
    files = [Path(line.split('"')[1]) for line in command.splitlines()]
    for missing in (0, 1, None):
        for index, path in enumerate(files):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("" if index == missing else "{}", encoding="utf-8")
        result = subprocess.run([bash, "-e", "-c", command], capture_output=True, timeout=10)
        assert (result.returncode == 0) == (missing is None)


def _artifacts(proof, os_name, count):
    """One OS's two passes as full-test downloads them: its manifest artifact and a proof per shard."""
    files = [f"tests/test_{index:02}.py" for index in range(count + 1)]
    owners = file_shards({path: 2 for path in files}, count)
    identity = {"sha": SHA, "run_id": RUN, "run_attempt": "1"}
    for label in EXPRESSIONS:
        full = [f"{path}::test_{label}" for path in files]
        block = {"full": full, "file_weights": [[path, 2] for path in files], "pass": label}
        for shard in range(count + 1):
            directory = (proof / "manifest" / f"default-ci-manifest-{os_name}-{SHA}-{RUN}-1" if shard == 0
                         else proof / "shards" / f"default-ci-shard-{os_name}-{shard}-{SHA}-{RUN}-1")
            lane = dict(block, **({"shard": [shard, count], "assigned": [
                node for node in full if owners[node.split("::", 1)[0]] == shard]} if shard else {}))
            (directory / label).mkdir(parents=True, exist_ok=True)
            (directory / label / "results.json").write_text(json.dumps({
                f"default_{label}": lane, "session_exit_code": 0, "github": identity,
                "environment": {"platform": "Darwin" if os_name == "macOS" else os_name},
                "reports": [{"nodeid": node, "phase": "call", "outcome": "passed", "duration_seconds": 1.0}
                            for node in lane.get("assigned", [])]}), encoding="utf-8")


@pytest.mark.parametrize("outcome", ["success", "failure", "cancelled", "skipped", ""])
def test_full_test_result_requires_the_matrix_and_every_os_reconciliation(tmp_path, outcome):
    jobs = _jobs()
    job = jobs["full-test"]
    assert job["needs"] == ["shard-plan", "full-test-runs", "journal-persist"]
    assert job["if"] == "${{ !cancelled() && needs.full-test-runs.result != 'skipped' }}"
    assert "continue-on-error" not in job
    gate, *steps = job["steps"]
    # The macOS legs of a release have the same steps in a job of their own, which reads their results and their list.
    for wave, part in (("", ""), ("macos-", "mac_")):
        assert jobs[f"{wave}full-test"]["env"] == {
            "MATRIX_RESULT": f"${{{{ needs.{wave}full-test-runs.result }}}}",
            "PERSIST_RESULT": f"${{{{ needs.{wave}journal-persist.result }}}}",
            "SYSTEMS": f"${{{{ needs.shard-plan.outputs.{part}systems }}}}"}
    assert "env" not in gate
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("workflow shell unavailable on this host")
    # The matrix (WAL) and the PERSIST journal legs each have to succeed on their own.
    for matrix, persist in ((outcome, "success"), ("success", outcome)):
        result = subprocess.run([bash, "-c", gate["run"]],
                                env={**os.environ, "MATRIX_RESULT": matrix, "PERSIST_RESULT": persist},
                                capture_output=True, text=True, timeout=10)
        assert (result.returncode == 0) == (outcome == "success"), (matrix, persist)
    for step in steps:
        assert step["if"] == "${{ !cancelled() }}" and "continue-on-error" not in step
    (reconcile,) = [step for step in steps if "run" in step]
    assert "full-test" in jobs["release"]["needs"], "nothing is published without the reconciled matrix"
    if outcome != "success":
        return  # The loop below is the same for every outcome of the matrix.
    # Every OS the plan named, with its own shard count, is reconciled in both passes: run the step itself. After a
    # release the plan names macOS alone, beside the proofs `full-test` has already judged.
    assert "for spec in $SYSTEMS; do" in reconcile["run"] and "SYSTEMS" not in reconcile["env"]
    every = [f"{os_name}:{count}" for _, os_name, count in SHARDED]
    script = reconcile["run"].replace("python3 -I -S", f'"{sys.executable}" -I -S')
    for case, (planned, missing) in enumerate(((every, None), (every, ("macOS", 3)), (["macOS:4"], None))):
        proof = tmp_path / f"proof-{case}"
        for _, os_name, count in SHARDED:
            _artifacts(proof, os_name, count)
        if missing:
            shutil.rmtree(proof / "shards" / f"default-ci-shard-{missing[0]}-{missing[1]}-{SHA}-{RUN}-1")
        summary = tmp_path / f"summary-{case}.md"
        result = subprocess.run([bash, "-c", script], cwd=ROOT, capture_output=True, text=True, timeout=120,
                                env={**os.environ, "PROOF": str(proof), "SHA": SHA, "RUN_ID": RUN,
                                     "SYSTEMS": " ".join(planned), "GITHUB_STEP_SUMMARY": str(summary)})
        text = summary.read_text(encoding="utf-8")
        if missing is None:
            assert result.returncode == 0, result.stdout + result.stderr
            assert text.count("reconciliation — complete") == 2 * len(planned)
        else:
            assert result.returncode == 1 and text.count("**GAP** shard 3/4: no proof") == 2, text


def _hold_no_test(results):
    """A shard that no test of a pass falls to proves that: an empty assignment, no report, exit 0."""
    data = json.loads(results.read_text(encoding="utf-8"))
    data["default_serial"]["assigned"] = data["reports"] = []
    results.write_text(json.dumps(data), encoding="utf-8")


def _lose_a_report(results):
    """A pass that was killed: the last of its tests has no report."""
    data = json.loads(results.read_text(encoding="utf-8"))
    last = data["reports"][-1]["nodeid"]
    data["reports"] = [row for row in data["reports"] if row["nodeid"] != last]
    results.write_text(json.dumps(data), encoding="utf-8")


@pytest.mark.parametrize(("os_name", "shard", "change", "whole"), [
    pytest.param("macOS", 3, None, True, id="every-proof"),
    pytest.param("macOS", 3, lambda proof: _hold_no_test(proof / "serial/results.json"), True,
                 id="a-pass-without-tests"),
    pytest.param("Linux", 1, shutil.rmtree, False, id="no-first-linux-shard"),
    pytest.param("Windows", 8, shutil.rmtree, False, id="no-last-windows-shard"),
    pytest.param("macOS", 3, shutil.rmtree, False, id="no-macos-shard"),
    # What a download that broke off can leave.
    pytest.param("macOS", 3, lambda proof: [shutil.rmtree(proof / label) for label in EXPRESSIONS], False,
                 id="an-empty-folder"),
    pytest.param("macOS", 3, lambda proof: shutil.rmtree(proof / "serial"), False, id="one-pass-of-two"),
    pytest.param("macOS", 3, lambda proof: (proof / "serial/results.json").write_bytes(b'{"reports": ['), False,
                 id="half-a-file"),
    # What a killed pass can leave.
    pytest.param("macOS", 3, lambda proof: _lose_a_report(proof / "parallel/results.json"), False,
                 id="a-test-without-a-report"),
])
def test_a_run_without_every_planned_shard_leaves_the_complete_file_times_in_use(
        tmp_path, os_name, shard, change, whole):
    """`ci-durations` replaces the table that the next run packs its shards by. A release whose Mac never came, a tag
    that published nothing or a download that broke off has no whole file times: its table then carries the UI nodes
    alone, and `shard-plan` goes on with the last complete file weights."""
    job = _jobs()["ci-durations"]
    assert {"shard-plan", "full-test", "macos-full-test", "ui-smoke"} <= set(job["needs"])
    assert "!cancelled()" in job["if"]
    downloads = {step["with"]["path"]: step for step in job["steps"] if "pattern" in step.get("with", {})}
    assert {path: step["with"]["pattern"].split("-*")[0] for path, step in downloads.items()} == {
        "${{ runner.temp }}/durations/default": "default-ci-shard",
        "${{ runner.temp }}/durations/ui": "ui-ci-full-shard"}
    (record,) = [step for step in job["steps"] if step.get("id") == "record"]
    assert record["env"] == {
        PLANNED_SHARDS_ENV: "${{ needs.shard-plan.outputs.systems }} ${{ needs.shard-plan.outputs.mac_systems }}"}

    for _, name, count in SHARDED:
        _artifacts(tmp_path / "proof", name, count)
    default, page = tmp_path / "durations/default", "tests/test_ui.py::page[chromium]"
    default.parent.mkdir()
    (tmp_path / "proof/shards").rename(default)
    ui = tmp_path / "durations/ui" / f"ui-ci-full-shard-1-{SHA}-{RUN}-1"
    ui.mkdir(parents=True)
    (ui / "results.json").write_text(json.dumps({
        "ui_browser": {"full": [page], "shard": [1, 8], "assigned": [page]}, "session_exit_code": 0,
        "environment": {"platform": "Linux"}, "github": {"sha": SHA, "run_id": RUN, "run_attempt": "1"},
        "reports": [{"nodeid": page, "phase": phase, "outcome": "passed", "duration_seconds": 1.0}
                    for phase in ("setup", "call", "teardown")]}), encoding="utf-8")
    if change:
        change(default / f"default-ci-shard-{os_name}-{shard}-{SHA}-{RUN}-1")
    command = record["run"]
    for name, value in (("runner.temp", tmp_path.as_posix()), ("github.run_id", RUN), ("github.sha", SHA)):
        command = command.replace(f"${{{{ {name} }}}}", value)
    result = subprocess.run([sys.executable, *shlex.split(command)[1:]], cwd=ROOT, capture_output=True, text=True,
                            env={**os.environ, PLANNED_SHARDS_ENV: "Linux:4 Windows:8 macOS:4"}, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    table = json.loads((tmp_path / "ci-durations/ci-durations.json").read_text(encoding="utf-8"))
    assert {name: len(files) for name, files in table["platforms"].items()} == (
        {"linux": 5, "darwin": 5, "windows": 9} if whole else {})
    assert table["ui_nodes"] == {page: 3000}
    count = {name: count for _, name, count in SHARDED}[os_name]
    assert (f"::notice::no whole proof of {os_name} shard {shard}/{count}:" in result.stdout) is not whole


def test_each_journal_mode_is_proven_by_its_own_lane():
    """Fresh installs run the shipped interpreter's WAL, installs updated in place keep an older SQLite's
    PERSIST: the matrix probes WAL, while quick-test and journal-persist (on the systems the run's plan
    names: all three for a release, whose macOS leg follows it, and Ubuntu under `scope=tests`) probe PERSIST."""
    jobs = _jobs()
    persist = jobs["journal-persist"]
    limits = {step.get("id"): step.get("timeout-minutes") for step in persist["steps"]}
    assert (limits["tests_parallel"], limits["tests_serial"], persist["timeout-minutes"]) == (90, 30, 135)
    assert persist["needs"] == "shard-plan"
    assert persist["strategy"]["matrix"]["os"] == "${{ fromJSON(needs.shard-plan.outputs.persist) }}"
    for name in ("journal-persist", "macos-journal-persist", "quick-test"):
        setup = next(step for step in jobs[name]["steps"] if step.get("uses") == "./.github/actions/setup-python-env")
        assert "interpreter" not in (setup.get("with") or {}), name  # setup-python's SQLite

    def probe(name):
        return next(step["run"] for step in jobs[name]["steps"] if "store._journal_mode" in step.get("run", ""))

    assert probe("journal-persist").endswith(" PERSIST") and probe("quick-test").endswith(" PERSIST")
    assert probe("full-test-runs").endswith(" WAL")
    for wave in ("", "macos-"):
        assert jobs[f"{wave}journal-persist"]["if"] == jobs[f"{wave}full-test-runs"]["if"], (
            "full-test needs it wherever the matrix runs")
