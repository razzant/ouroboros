import errno
import inspect
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
import textwrap
import time

import pytest

from ouroboros import preflight_probe
from ouroboros.platform_layer import force_kill_pid, pid_is_alive
from ouroboros.test_parallelism import WORKERS_ENV
from ouroboros.settings_defaults import settings_env_keys
from tests._cases import case_folders

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# The nested fixture repos below are TINY (1-3 probe tests) and pin the xdist
# worker count so the parallel pass costs seconds, not a full `-n auto` fan-out.
_FIXTURE_PYTEST_INI = "[pytest]\nmarkers =\n    serial: real-process/port/global-state test; runs in the serial pass\n"


def _preflight_plugin_problems() -> list:
    """Ask the GATE'S OWN verifier whether this interpreter can host a real pass."""
    from ouroboros.preflight_runner import _verify_preflight_plugins

    with tempfile.TemporaryDirectory(prefix="ouroboros-plugin-probe-") as probe:
        return _verify_preflight_plugins(sys.executable, pathlib.Path(probe))


# Probed ONCE, at import, and stated in exactly ONE place.
#
# The real-spawn tests further down run a NESTED pytest under `sys.executable`,
# and the gate is deliberately fail-closed: `run_hermetic_pytest` returns
# PREFLIGHT_PLUGIN_MISSING before any pass unless that interpreter really carries
# pytest-xdist and pytest-timeout. On an interpreter without them, every one of
# those tests fails on that single environment fact instead of on its own
# subject — a dozen identical failures, none of which is about the behaviour
# under test, and all of which drown the one message that would tell an operator
# what to install.
#
# So the fact is asserted once (below, in
# `test_plugin_verification_passes_on_the_interpreter_running_this_suite`) and
# otherwise carried by this marker. The hermetic and stubbed tests stay
# UNCONDITIONAL — they are the ones that pin the fail-closed behaviour itself,
# and they must never be silenced by the environment they are describing.
#
# The skip must not be able to conceal ITSELF, which is what an earlier revision
# did: the control test carried this same marker, so its `_PREFLIGHT_PLUGIN_
# PROBLEMS == []` assertion was skipped in precisely the case where it would have
# failed, and an unprovisioned run reported a clean suite with a dozen quiet
# skips while every behavioural proof of the parallel-pass machinery went
# unexecuted. `OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS` is the seam that fixes that:
# where the environment is provisioned (CI's `quick-test`/`full-test` set it, and
# a repair-round gate command should too) the control test HARD-FAILS on a
# missing plugin instead of skipping, so the twelve skips can never be silent.
_PREFLIGHT_PLUGIN_PROBLEMS = _preflight_plugin_problems()

_REQUIRE_PLUGINS_ENV = "OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS"

# Names the tests that go dark, so a `-rs` line is actionable rather than a count.
_REAL_SPAWN_SKIP_REASON = (
    "this interpreter cannot host a real preflight pass, so a nested run can only "
    "return PREFLIGHT_PLUGIN_MISSING — install pytest-xdist>=3.5 and "
    "pytest-timeout>=2.1 into it (pyproject.toml declares both), or set "
    f"{_REQUIRE_PLUGINS_ENV}=1 to turn this skip into a hard failure: "
    + "; ".join(_PREFLIGHT_PLUGIN_PROBLEMS)
)

requires_preflight_plugins = pytest.mark.skipif(
    bool(_PREFLIGHT_PLUGIN_PROBLEMS), reason=_REAL_SPAWN_SKIP_REASON
)


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)


def _commit_all(repo: pathlib.Path) -> None:
    _git(repo, "add", ".")
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    )


def _delete_loose_object(repo: pathlib.Path, oid: str) -> None:
    obj_path = repo / ".git" / "objects" / oid[:2] / oid[2:]
    assert obj_path.exists(), (
        "fixture assumption: a fresh repo keeps this object loose"
    )
    # git stores loose objects read-only; Windows refuses to unlink a
    # read-only file (WinError 5), so lift the bit first.
    obj_path.chmod(0o644)
    obj_path.unlink()


def _make_repo(tmp_path: pathlib.Path, files: dict[str, str]) -> pathlib.Path:
    """Init a tiny git repo whose `tests/` holds only the given probe files."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "checkout", "-b", "ouroboros")
    (repo / "pytest.ini").write_text(_FIXTURE_PYTEST_INI, encoding="utf-8")
    (repo / "tests").mkdir()
    for rel, body in files.items():
        target = repo / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(textwrap.dedent(body), encoding="utf-8")
    _commit_all(repo)
    return repo


@pytest.fixture
def two_pass_env(monkeypatch, preflight_timeout_diagnostics):
    """Deterministic env for the real-spawn two-pass tests."""
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", raising=False)
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    # These tiny fixture repos explicitly need two workers to prove concurrency;
    # they must not inherit the surrounding battery's full fan-out.
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TEST_WORKERS", "2")
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")  # These scenarios prove real xdist concurrency.
    # The operator-environment downgrade the scrub must defeat. Every real-spawn
    # test below therefore ALSO proves the parallel lane stayed parallel: if
    # PYTEST_XDIST_AUTO_NUM_WORKERS were inherited, `-n auto` would resolve to one
    # worker and the "parallel" pass would silently be a serial one.
    monkeypatch.setenv("PYTEST_XDIST_AUTO_NUM_WORKERS", "1")
    # This file is serial-only, but never let an outer xdist worker's marker
    # leak into the nested run and turn the lane-partition probes false-red.
    monkeypatch.delenv("PYTEST_XDIST_WORKER", raising=False)
    monkeypatch.delenv("PYTEST_XDIST_TESTRUNUID", raising=False)
    # The bytecode warm is a real contained root over the candidate; these scenarios are about the passes.
    # `test_the_gate_warms_its_prefix_once_before_the_passes` runs the real one, returned here.
    from ouroboros import preflight_runner
    real_warm = preflight_runner._warm_bytecode
    monkeypatch.setattr(preflight_runner, "_warm_bytecode", lambda *args, **kwargs: "")
    return real_warm


# ── Pass-spec contract (unit) ─────────────────────────────────────────


def test_two_pass_specs_mirror_ci(monkeypatch):
    """The gate runs CI's exact split: one xdist pass of everything but `serial("exclusive")` (`--dist loadgroup`:
    resource groups), then those alone in one process."""
    from ouroboros import preflight_runner as pr

    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    specs = pr._preflight_pass_specs()
    assert [spec.label for spec in specs] == ["parallel", "serial"]
    parallel, serial = specs

    assert parallel.args[:3] == ["tests/", "-m", f"not exclusive and {pr.LANE_EXCLUSION_EXPR}"]
    for flag in ("-n", "auto", "--dist", "loadgroup", "--max-worker-restart=0", "--timeout=300"):
        assert flag in parallel.args, f"parallel pass lost {flag}"
    # pytest-timeout picks its own method: SIGALRM fails one test; the thread method (Windows) stops a worker.
    assert not any(arg.startswith("--timeout-method") for arg in parallel.args)

    # The serial pass carries the same per-test hang bound like CI, and no xdist flag; one process would stop at a
    # module that does not import, where xdist runs the rest. It forces the timeout
    # plugin against a candidate `-p no:timeout`, as the parallel pass does, and loads the gate's own plugin
    # for its reading of `serial("exclusive")`.
    assert serial.args == ["tests/", "-m", f"exclusive and {pr.LANE_EXCLUSION_EXPR}", "--timeout=300",
                           "--continue-on-collection-errors",
                           "-p", "timeout", "-p", pr.WORKER_PROBE_MODULE, "-q", "--tb=line", "--no-header"]

    # `parallel` is read off the argv, not the label: it gates the xdist-only
    # diagnoses so they cannot fire on a pass that never ran a worker.
    assert parallel.parallel is True
    assert serial.parallel is False


def test_the_parallel_pass_forces_the_plugins_and_the_worker_probe(monkeypatch):
    """Verifying the INTERPRETER proves the plugins are installed; it does not
    prove the CANDIDATE's pytest configuration lets them load. A repo whose
    `addopts` carries `-p no:xdist -p no:timeout` — with a conftest declaring and
    ignoring `-n`/`--dist`/`--timeout` — would run the nominal parallel lane
    serially and exit 0. So the pass loads them by name, and carries the gate's
    own probe plugin so the worker count can be read back afterwards.

    Entry-point names (`xdist`, `timeout`), not module paths: pytest skips an
    entry point whose name is already registered, so forcing them cannot
    double-register the plugin autoload would have loaded anyway — which
    `-p xdist.plugin` would, failing an otherwise green run."""
    from ouroboros import preflight_runner as pr

    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    parallel, serial = pr._preflight_pass_specs()

    assert pr._FORCED_PLUGIN_FLAGS == ["-p", "xdist", "-p", "timeout"]
    for index in range(0, len(pr._FORCED_PLUGIN_FLAGS), 2):
        pair = pr._FORCED_PLUGIN_FLAGS[index:index + 2]
        assert pair[1] and "." not in pair[1], f"{pair[1]!r} is a module path, not an entry-point name"
    joined = " ".join(parallel.args)
    assert " ".join(pr._FORCED_PLUGIN_FLAGS) in joined, "the parallel pass does not force its plugins"
    assert f"-p {pr.WORKER_PROBE_MODULE}" in joined, "the parallel pass carries no worker probe"

    # The serial pass carries the per-test timeout, so it forces the timeout plugin and never xdist; it loads
    # the gate's plugin too, which reads `serial("exclusive")` for both passes (the worker count is the parallel one's).
    assert serial.args.count("-p") == 2 and "timeout" in serial.args
    assert "xdist" not in serial.args and pr.WORKER_PROBE_MODULE in serial.args
    assert "-p" not in pr._preflight_pass_specs(["tests/", "-n", "2"])[0].args, (
        "an explicit caller argv must be forwarded verbatim"
    )


def test_lane_expr_matches_pyproject():
    """`LANE_EXCLUSION_EXPR` is the SSOT: a command-line `-m` REPLACES the
    pyproject addopts `-m`, so any drift silently re-admits an excluded lane."""
    from ouroboros.preflight_runner import LANE_EXCLUSION_EXPR

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    addopts = re.search(r"^addopts\s*=\s*\"(.*)\"\s*$", pyproject, re.MULTILINE)
    assert addopts, "pyproject.toml addopts line not found"
    markexpr = re.search(r"-m '([^']+)'", addopts.group(1))
    assert markexpr, "pyproject.toml addopts carries no -m markexpr"
    assert markexpr.group(1) == LANE_EXCLUSION_EXPR


def test_default_addopts_carry_the_durations_report():
    """`addopts` is prepended to EVERY argv, so this one line is the single home of
    the per-test timing report: the default local run, both CI jobs, and both gate
    passes (which run with the candidate worktree as cwd and read its pyproject).
    Without it the suite has no timing evidence on any surface, and a budget
    conversation about the gate is an argument about remembered numbers.

    Pinned with their values: `--durations=0` alone would print every test on
    every local run of every install, and a bare `--durations=25` without the
    floor turns a fast suite into twenty-five sub-second rows."""
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    addopts = re.search(r"^addopts\s*=\s*\"(.*)\"\s*$", pyproject, re.MULTILINE)
    assert addopts, "pyproject.toml addopts line not found"
    flags = shlex.split(addopts.group(1))
    assert "--durations=25" in flags, f"addopts carries no slowest-test report: {flags!r}"
    assert "--durations-min=1.0" in flags, f"addopts reports durations without a floor: {flags!r}"


def _ci_pytest_suite_commands(job: str) -> list[tuple[str, str]]:
    """The `(lane, trailing_args)` of ONE ci.yml job's full-suite pytest runs.

    Scoped to a single job on purpose. The gate's claim is "each CI job runs this
    split", and a whole-file substring search cannot see the difference between
    both jobs carrying it and one job carrying it twice.
    """
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    block = re.search(
        rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:$|\Z)",
        ci,
        re.MULTILINE | re.DOTALL,
    )
    assert block, f"ci.yml has no `{job}:` job"
    # A pass that spells its own `-m` over `tests/` would be a second copy of the split.
    assert not re.findall(r'run: python (?:scripts/ci_retry\.py .*? -- python )?(?:-m pytest|scripts/run_tests\.py) '
                          r'tests/ -m "', block.group(1)), f"{job} spells a pass's markexpr itself"
    # `tests/` only — the per-file guard steps run one file and are not the split.
    # Each pass runs under the owned runner, whose `--lane-pass` expands the gate's constants,
    # behind scripts/ci_retry.py (one retry per failed test, FLAKY recorded).
    return re.findall(r'run: python scripts/ci_retry\.py .*? -- python scripts/run_tests\.py '
                      r'--lane-pass (\S+) tests/ (.*)', block.group(1))


@pytest.mark.parametrize("job", ["quick-test", "full-test-runs"])
def test_each_ci_job_runs_the_same_split_the_gate_runs(job, monkeypatch):
    """The gate's whole promise is "what CI will do, before you push". Both jobs
    must carry BOTH passes, each the gate's own markexpr and flag vector — checked
    per job, because a search of the whole workflow file stays green while either
    job alone drifts. CI names the pass (`run_tests.py --lane-pass`); the runner
    expands it from the gate's constants, compared here with the gate's own argv."""
    import importlib.util

    from ouroboros import preflight_runner as pr

    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    commands = _ci_pytest_suite_commands(job)
    assert [lane for lane, _tail in commands] == ["parallel", "exclusive"], f"{job} runs {commands!r}"
    spec = importlib.util.spec_from_file_location("run_tests_script", REPO_ROOT / "scripts" / "run_tests.py")
    run_tests = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_tests)

    gate_parallel, gate_serial = pr._preflight_pass_specs()
    # The exact `-m` and flag VECTOR, contiguous and in order: `--dist loadscope` without
    # `--max-worker-restart=0` is a different gate, and so is the same set in an
    # order that separates a flag from its value.
    assert run_tests.lane_pass_args("parallel") == gate_parallel.args[1:3 + len(pr.PARALLEL_PASS_FLAGS)]
    assert run_tests.lane_pass_args("exclusive") == gate_serial.args[1:3 + len(pr.SERIAL_PASS_FLAGS)]
    # ...and the serial pass carries none of the xdist ones, neither expanded nor added by the step.
    for flag in set(pr.PARALLEL_PASS_FLAGS) - set(pr.SERIAL_PASS_FLAGS):
        assert flag not in run_tests.lane_pass_args("exclusive")
    for _lane, tail in commands:
        assert not set(tail.split()) & set(pr.PARALLEL_PASS_FLAGS + pr.SERIAL_PASS_FLAGS), (
            f"{job} adds a pass flag beside --lane-pass: {tail!r}")


def test_explicit_pytest_args_stay_single_pass():
    """An explicit `pytest_args=` keeps today's single-pass behaviour verbatim."""
    from ouroboros import preflight_runner as pr

    specs = pr._preflight_pass_specs(["tests/test_one.py", "-q"])
    assert len(specs) == 1
    assert specs[0].args == ["tests/test_one.py", "-q"]
    assert specs[0].parallel is False
    # ...but a caller who brings their own `-n` still gets the xdist diagnoses.
    assert pr._preflight_pass_specs(["tests/", "-n", "4"])[0].parallel is True


@pytest.mark.parametrize("token,parallel", [
    ("-n", True),
    # pytest accepts a short option and its value as ONE token, and xdist really
    # does distribute such a run — so it must reach the xdist-only diagnoses.
    ("-n4", True),
    # ...while `--no-header` (in DEFAULT_PYTEST_ARGS, i.e. on EVERY invocation)
    # starts with `-n` as a STRING and must never be read as an xdist flag.
    ("--no-header", False),
    ("--tb=line", False),
    ("-q", False),
])
def test_parallel_detection_reads_the_argv_not_the_label(token, parallel):
    """`PreflightPass.parallel` gates both hard-block diagnoses. Missing a real
    xdist form costs a crashed worker its remediation; matching a non-xdist form
    hands an ordinary failure a mark-it-serial instruction that cannot fix it."""
    from ouroboros import preflight_runner as pr

    assert pr._preflight_pass_specs(["tests/", token])[0].parallel is parallel


def test_explicit_empty_pytest_args_stay_single_pass():
    """An EMPTY explicit argv is still an explicit argv: ONE pass, never the
    two-pass split (which would run tests the caller never asked for under xdist
    requirements they never opted into). Only `pytest_args is None` means "no
    argv supplied".

    But an empty sequence must still select `DEFAULT_PYTEST_ARGS`, because that
    is what the pre-two-pass runner's truthiness test did. Forwarding a literally
    empty argv instead changes the discovery target (rootdir, not `tests/`) and
    drops the output flags — a behaviour change smuggled in as a bug fix."""
    from ouroboros import preflight_runner as pr

    specs = pr._preflight_pass_specs([])
    assert len(specs) == 1, "an explicit empty argv must not expand to two passes"
    assert specs[0].args == pr.DEFAULT_PYTEST_ARGS, "empty argv lost the legacy defaults"
    assert specs[0].label == "single"
    assert specs[0].parallel is False
    # ...and the default (nothing supplied) is still the two-pass split.
    assert len(pr._preflight_pass_specs()) == 2
    assert len(pr._preflight_pass_specs(None)) == 2


def test_serial_escape_hatch_forces_single_pass(monkeypatch):
    """`OUROBOROS_PREFLIGHT_SERIAL=1` is the operator rollback lever to the
    legacy single serial pass. `_preflight_env` scrubs it before the candidate
    suite runs, so it can never change what the tests themselves observe."""
    from ouroboros import preflight_runner as pr

    monkeypatch.setenv("OUROBOROS_PREFLIGHT_SERIAL", "1")
    specs = pr._preflight_pass_specs()
    assert len(specs) == 1
    assert specs[0].args == [*pr.DEFAULT_PYTEST_ARGS, "--continue-on-collection-errors"]  # as the two passes run on
    from types import SimpleNamespace

    from ouroboros.commit_admission import PreflightTestProof
    assert PreflightTestProof.tier.fget(SimpleNamespace(selection=None, workload=((("single", tuple(specs[0].args)),),))) == "full"
    assert "-n" not in specs[0].args
    assert "-m" not in specs[0].args
    assert specs[0].parallel is False


def test_preflight_plugins_are_declared_dependencies():
    """The gate fails closed on a missing plugin instead of degrading to serial,
    so the plugins must be declared in EVERY place the environment is provisioned.

    `pyproject.toml` is the dependency authority for source, wheel, and packaged
    installs. Declaring pytest there without pytest-xdist/pytest-timeout produced an
    installation whose every commit hard-blocks with PREFLIGHT_PLUGIN_MISSING.
    """
    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for pin in ("pytest-xdist>=3.5", "pytest-timeout>=2.1"):
        assert pin in pyproject, f"[project].dependencies does not declare {pin}"


def test_required_plugin_minimums_match_requirements():
    """The probe's version floors and the declared dependencies are the same
    promise, and a probe that accepts an older xdist than the gate depends on is
    not a check."""
    from ouroboros.preflight_runner import _REQUIRED_PREFLIGHT_PLUGINS

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    for _module, dist, minimum in _REQUIRED_PREFLIGHT_PLUGINS:
        pin = f"{dist}>=" + ".".join(str(part) for part in minimum)
        assert pin in pyproject, f"the probe requires {pin}, pyproject.toml does not"


def test_plugin_verification_passes_on_the_interpreter_running_this_suite(tmp_path):
    """Live control for the hostile cases below: the gate's own environment must
    verify clean, or a green result there would prove nothing.

    This is the SINGLE place the suite states its own environment, and it must
    NOT carry `requires_preflight_plugins` — that is what made the control
    tautological. The marker's predicate is `bool(_PREFLIGHT_PLUGIN_PROBLEMS)`,
    so a marked control skipped itself in exactly the case its assertion was
    written to catch, and an unprovisioned interpreter produced a clean-looking
    run in which every real-spawn proof of the parallel machinery had silently
    gone unexecuted.

    So the gate is an EXPLICIT provisioning declaration instead. With
    `OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS` set (CI's `quick-test`/`full-test` set
    it at job level) a missing plugin is one loud, actionable failure naming
    what to install. Without it the run is declaring itself unprovisioned, and
    this test reports that as a skip whose reason names both the missing
    distributions and the flag that would have made it fatal.
    """
    from ouroboros.preflight_runner import _verify_preflight_plugins

    if _PREFLIGHT_PLUGIN_PROBLEMS and not os.environ.get(_REQUIRE_PLUGINS_ENV, "").strip():
        pytest.skip(
            "unprovisioned interpreter, and this run did not declare "
            f"{_REQUIRE_PLUGINS_ENV}=1, so every real-spawn preflight regression below "
            "is INERT rather than passing — " + _REAL_SPAWN_SKIP_REASON
        )

    assert _PREFLIGHT_PLUGIN_PROBLEMS == [], (
        f"{_REQUIRE_PLUGINS_ENV} declares this environment provisioned, but "
        f"{sys.executable} cannot host a real preflight pass: "
        + "; ".join(_PREFLIGHT_PLUGIN_PROBLEMS)
    )
    # ...and the skip marker is keyed off the gate's own verifier rather than a
    # private guess: a fresh call from a different directory must agree with the
    # import-time verdict, so a provisioned interpreter really runs the
    # real-spawn lane instead of quietly skipping it.
    assert _verify_preflight_plugins(sys.executable, tmp_path) == []


def test_the_real_spawn_lane_declares_which_tests_go_dark_when_it_skips():
    """The skip must be self-reporting. Twelve `s` characters in pytest's dot
    output are indistinguishable from twelve passes at a glance, and the whole
    point of the marker is that the tests it guards are the ONLY behavioural
    proofs of the forced-plugin and worker-probe machinery the gate injects into
    every real parallel pass. So the reason names the distributions to install
    AND the flag that converts the skip into a failure."""
    assert "pytest-xdist>=3.5" in _REAL_SPAWN_SKIP_REASON
    assert "pytest-timeout>=2.1" in _REAL_SPAWN_SKIP_REASON
    assert _REQUIRE_PLUGINS_ENV in _REAL_SPAWN_SKIP_REASON
    # ...and CI, which provisions the plugins, declares the flag — otherwise no
    # shipped environment ever executes the lane and the pins stay inert.
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    for job in ("quick-test", "full-test-runs"):
        block = re.search(
            rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:$|\Z)", ci, re.MULTILINE | re.DOTALL
        )
        assert block, f"ci.yml has no `{job}:` job"
        assert f'{_REQUIRE_PLUGINS_ENV}: "1"' in block.group(1), (
            f"{job} installs the plugins but does not require them, so a provisioning "
            "regression there would show up as silent skips"
        )


def test_plugin_verification_reports_an_absent_module(tmp_path):
    """...and a genuinely absent module is reported rather than assumed present."""
    from ouroboros.preflight_runner import _preflight_env, _probe_plugins

    problems = _probe_plugins(
        sys.executable, tmp_path, env=_preflight_env(tmp_path, tmp_path / "repo", create=False, workers=1),
        spec=(("ouroboros_definitely_not_installed", "ouroboros-nonesuch", (1, 0)),),
    )
    assert problems and "ouroboros-nonesuch" in problems[0]


def test_plugin_verification_ignores_the_candidate_working_directory(tmp_path):
    """The candidate-controlled import surface is the working directory. A probe
    run from the diff-applied tree could be answered by a candidate-supplied
    `xdist.py`, which is the whole thing the probe exists to rule out."""
    from ouroboros.preflight_runner import _preflight_env, _probe_plugins

    (tmp_path / "ouroboros_probe_decoy.py").write_text("VERSION = '9.9'\n", encoding="utf-8")
    spec = (("ouroboros_probe_decoy", "ouroboros-probe-decoy", (1, 0)),)

    env = _preflight_env(tmp_path, tmp_path / "repo", create=False, workers=1)
    problems = _probe_plugins(sys.executable, tmp_path, env=env, spec=spec)
    assert problems, "an importable file in the probe cwd satisfied the probe"


def test_plugin_verification_ignores_a_module_only_the_operators_path_reaches(tmp_path, monkeypatch):
    """The check imports as the passes will, in the gate's own environment: a constant module that only the
    operator's PYTHONPATH reaches is one no pass can import, so it is reported missing, never accepted."""
    from ouroboros import preflight_runner as pr

    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "ouroboros_probe_elsewhere.py").write_text("VERSION = '9.9'\n", encoding="utf-8")
    spec = (("ouroboros_probe_elsewhere", "ouroboros-probe-elsewhere", (1, 0)),)
    gate = pr._preflight_env(tmp_path, tmp_path / "repo", create=False, workers=1)
    assert pr._probe_plugins(sys.executable, tmp_path, env={**gate, "PYTHONPATH": str(elsewhere)}, spec=spec) == []

    monkeypatch.setenv("PYTHONPATH", str(elsewhere))
    monkeypatch.setattr(pr, "_REQUIRED_PREFLIGHT_PLUGINS", spec)
    [problem] = pr._verify_preflight_plugins(sys.executable, tmp_path)
    assert problem.startswith("ouroboros-probe-elsewhere: ouroboros_probe_elsewhere is not importable"), problem


# ── Parallelism is real, not nominal (unit) ───────────────────────────


def test_worker_count_respects_physical_room_and_the_parent_allocation(monkeypatch):
    """CPU defaults and operator requests cannot spend unavailable worker slots."""
    from ouroboros import config, host_memory, test_parallelism as budget

    monkeypatch.delenv(budget.NESTED_WORKERS_ENV, raising=False)
    peak = config.TEST_WORKER_PEAK_RSS_BYTES
    monkeypatch.setattr(budget, "physical_memory", lambda: host_memory.MemorySnapshot(10 * peak, 4 * peak))
    monkeypatch.setattr(budget, "other_runs", lambda: budget.HostRuns())  # a quiet host; the ledger has its own test
    monkeypatch.setenv(WORKERS_ENV, "1")
    assert preflight_probe._preflight_worker_count() == 1
    monkeypatch.setenv(WORKERS_ENV, "0")
    assert preflight_probe._preflight_worker_count() == 1
    monkeypatch.setenv(WORKERS_ENV, "16")
    assert preflight_probe._preflight_worker_count() == 3
    monkeypatch.setenv(budget.NESTED_WORKERS_ENV, "2")
    assert preflight_probe._preflight_worker_count() == 2


@pytest.mark.parametrize("hostile", [
    # Decides what `-n auto` resolves to: an inherited "1" runs the whole
    # "parallel" pass on a single worker while the argv still reads parallel.
    ("PYTEST_XDIST_AUTO_NUM_WORKERS", "1"),
    # Can append `-p no:xdist`, its own `-m`, or `-p no:randomly` to EVERY run.
    ("PYTEST_ADDOPTS", "-p no:xdist"),
    # Decide whether the verified plugins load at all.
    ("PYTEST_CURRENT_TEST", "tests/test_outer.py::test_outer (call)"),
])
def test_external_pytest_controls_never_reach_the_candidate_suite(tmp_path, monkeypatch, hostile):
    """Every one of these weakens the pass while the argv still reads like a full
    parallel run, and a green pass under any of them is indistinguishable from a
    green pass under the real gate. They are dropped WHOLESALE (`PYTEST_*`), not
    by name, so a plugin adding tomorrow's control variable is covered too."""
    from ouroboros.preflight_runner import _preflight_env

    key, value = hostile
    monkeypatch.setenv("OURO_TEST_WORKER_BUDGET", "2")
    monkeypatch.setenv(key, value)
    env = _preflight_env(tmp_path / "root", tmp_path / "root" / "repo")

    if key == "PYTEST_XDIST_AUTO_NUM_WORKERS":
        # Not merely dropped: re-injected with a count THIS process chose, or
        # `-n auto` would fall back to the runner host's cpu count anyway.
        assert int(env[key]) >= 2, "the inherited single-worker downgrade survived"
    else:
        assert key not in env, f"{key} leaked into the candidate suite"


def test_projected_settings_keys_never_reach_the_candidate_suite(subtests, tmp_path, monkeypatch):
    """`config.apply_settings_to_env` exports every one of these from the owner's
    settings.json into the server process, and most carry neither the OUROBOROS_
    prefix nor a secret suffix (OPENAI_COMPATIBLE_BASE_URL, USE_LOCAL_*,
    LOCAL_MODEL_*, MCP_*, GITHUB_REPO, TOTAL_BUDGET). Inherited, they made the
    hermetic verdict depend on the operator's install profile: with
    OPENAI_COMPATIBLE_BASE_URL alone set, tests/test_settings_effort.py routed on
    it and lost four tests; USE_LOCAL_MAIN lost a different four. The scrub is
    DERIVED from `settings_env_keys()`, so tomorrow's settings key is covered
    without anyone extending a hand-kept list."""
    case_paths = case_folders(tmp_path)
    for key in settings_env_keys():
        tmp_path = next(case_paths)
        with subtests.test(key=key), monkeypatch.context() as monkeypatch:
            from ouroboros.preflight_runner import _preflight_env

            monkeypatch.setenv(key, "owner-runtime-state")
            env = _preflight_env(tmp_path / "root", tmp_path / "root" / "repo")
            assert env.get(key) != "owner-runtime-state", f"{key} leaked into the candidate suite"


def test_the_worker_probe_is_prepended_to_pythonpath(tmp_path, monkeypatch):
    """`-p ouroboros_preflight_probe` is an ordinary import, so it resolves through
    `sys.path`. PREPENDED, not appended: an inherited `PYTHONPATH` entry (or a
    candidate module of that name) that came first would shadow the gate's probe,
    and a shadowed probe writes no worker files — which reads as
    `PREFLIGHT_PARALLELISM_LOST` on a lane that was fine, or, if the shadow writes
    its own, as parallelism that never happened."""
    from ouroboros import preflight_runner as pr

    monkeypatch.setenv("PYTHONPATH", "/inherited/first")
    root = tmp_path / "root"
    env = pr._preflight_env(root, root / "repo")

    entries = env["PYTHONPATH"].split(os.pathsep)
    assert entries[0] == str(pr.probe_dir(root.resolve(strict=False))), (
        "the gate's probe dir is shadowable"
    )
    assert "/inherited/first" not in entries, "an owner import path leaked into the candidate"

    module = pr.install_worker_probe(root)
    assert module.startswith(pr.WORKER_PROBE_MODULE + "_"), module
    assert module != pr.WORKER_PROBE_MODULE, "the probe module name carries no nonce"
    assert (pr.probe_dir(root) / f"{module}.py").exists()
    # The RETURNED name is the only one a file is written under, so a caller that
    # discards it and passes the bare stem hands pytest a `-p` import that cannot
    # resolve — a usage error (exit 4) before a single test is collected, on every
    # default two-pass run.
    assert not (pr.probe_dir(root) / f"{pr.WORKER_PROBE_MODULE}.py").exists()
    # Written into the gate's disposable temp root, NEVER into the worktree the
    # candidate diff was applied to — the gate must not add a file to the tree it
    # is judging.
    assert not (root / "repo").exists()


def test_the_parallel_pass_loads_the_probe_module_that_was_actually_written(tmp_path, monkeypatch):
    """The nonce is only worth having if it reaches the argv.

    `-p name` resolves through `sys.path`, and `python -m pytest` puts the
    CANDIDATE worktree at `sys.path[0]`, ahead of the PYTHONPATH entry the gate
    prepends — so a repository containing a top-level `ouroboros_preflight_probe`
    would shadow the gate's probe, report zero workers, and hard-block every green
    parallel run as PREFLIGHT_PARALLELISM_LOST. The nonce defeats that only if the
    pass loads the generated name; building the specs against the stem instead
    breaks the pass outright.
    """
    from ouroboros import preflight_runner as pr

    monkeypatch.delenv("OUROBOROS_PREFLIGHT_SERIAL", raising=False)
    module = pr.install_worker_probe(tmp_path)
    parallel, serial = pr._preflight_pass_specs(probe_module=module)

    assert module in parallel.args, "the parallel pass does not load the generated probe"
    assert parallel.args[parallel.args.index(module) - 1] == "-p", "the probe is not a `-p` operand"
    assert pr.WORKER_PROBE_MODULE not in parallel.args, (
        "the parallel pass loads the bare stem, which names no file on the probe path"
    )
    assert module in serial.args, "the serial pass loads the same generated plugin for its `serial(\"exclusive\")` reading"


def test_serial_file_manifest_entries_exist_and_partition():
    """A renamed/removed file left in `_SERIAL_RESOURCES` silently drops a mark; the files that record harm to
    sibling workers name the whole machine (`exclusive`), this one among them (it spawns real pytest trees and
    its reaper kills whole trees), and a resource is read off the mark the way the gate's plugin reads it."""
    from types import SimpleNamespace

    from tests.conftest import EXCLUSIVE, _SERIAL_RESOURCES, serial_resource

    for name in _SERIAL_RESOURCES:
        assert (REPO_ROOT / "tests" / name).exists(), f"_SERIAL_RESOURCES names a missing file: {name}"
    assert {name for name, resource in _SERIAL_RESOURCES.items() if resource == EXCLUSIVE} >= {
        "test_preflight_runner.py", "test_preflight_process_containment.py", "test_update_apply_routing.py"}
    assert all(resource in ("", EXCLUSIVE) for resource in _SERIAL_RESOURCES.values())

    def item(marker):
        return SimpleNamespace(get_closest_marker=lambda name: marker if name == "serial" else None)

    assert serial_resource(item(None)) is None
    assert serial_resource(item(SimpleNamespace(args=()))) == ""
    assert serial_resource(item(SimpleNamespace(args=("db",)))) == "db"
    assert serial_resource(item(SimpleNamespace(args=(EXCLUSIVE,)))) == EXCLUSIVE


# ── Result classification (unit, no spawn) ────────────────────────────


def test_classify_plugin_missing():
    from ouroboros.preflight_runner import _classify_pass_result

    output = (
        "ERROR: usage: pytest [options] [file_or_dir]\n"
        "pytest: error: unrecognized arguments: -n auto --dist loadscope\n"
    )
    result = _classify_pass_result(
        "parallel", 4, output, 8000, parallel=True, agent_python="/opt/py/bin/python3"
    )
    assert result is not None
    assert "PREFLIGHT_PLUGIN_MISSING" in result
    assert "/opt/py/bin/python3" in result
    assert "pytest-xdist" in result and "pytest-timeout" in result


def test_classify_does_not_blame_plugins_for_an_unrelated_usage_error():
    """`-n` is a SUBSTRING of `--no-header`, which `DEFAULT_PYTEST_ARGS` passes on
    every invocation, so a substring test blamed missing xdist for any usage
    error at all. Only a whole-token match against the parallel flags counts."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = "pytest: error: unrecognized arguments: --no-header\n"
    result = _classify_pass_result("parallel", 4, output, 8000, parallel=True)
    assert result is not None, "a usage error still blocks"
    assert "PREFLIGHT_PLUGIN_MISSING" not in result
    assert "pytest-xdist" not in result


def test_classify_skips_xdist_diagnoses_on_a_non_parallel_pass():
    """The serial and legacy passes carry no `-n`/`--dist`, so they have no
    workers to crash and no xdist plugin to miss. Both labels would still block
    (nonzero exit), but with a remediation that is wrong by construction."""
    from ouroboros.preflight_runner import _classify_pass_result

    crash_text = "[gw0] node down: Not properly terminated\nworker gw0 crashed while running 'x'\n"
    result = _classify_pass_result("serial", 1, crash_text, 8000, parallel=False)
    assert result is not None
    assert "PARALLEL_WORKER_CRASH" not in result
    assert "@pytest.mark.serial" not in result, "cannot ask a serial-lane test to be marked serial"
    assert "node down" in result, "the raw pytest output is still reported"

    usage = "pytest: error: unrecognized arguments: -n auto\n"
    assert "PREFLIGHT_PLUGIN_MISSING" not in _classify_pass_result("single", 4, usage, 8000, parallel=False)


@pytest.mark.parametrize("returncode,output,label,remediation_marker,body_marker", [
    (4, "pytest: error: unrecognized arguments: -n auto --dist loadscope\n",
     "PREFLIGHT_PLUGIN_MISSING", "pyproject.toml", "unrecognized arguments"),
    (1, "worker gw3 crashed while running 'tests/test_x.py::test_y'\n",
     "PARALLEL_WORKER_CRASH", "nothing recorded why", "worker gw3 crashed"),
])
def test_hard_block_remediation_survives_caller_truncation(
    returncode, output, label, remediation_marker, body_marker
):
    """`review_helpers._run_review_preflight_tests` re-truncates this string from
    the TAIL at the same 8000 limit (ouroboros/utils.py::truncate_review_artifact),
    so a remediation emitted AFTER a full-budget body is the first thing
    destroyed — exactly when the output is long enough to need it."""
    from ouroboros.preflight_runner import _classify_pass_result

    # Comfortably larger than the longest remediation (~430 chars) so this test
    # keeps pinning ORDER, not the exact prose length; the too-small-budget
    # extreme is pinned separately by
    # `test_diagnosis_never_overruns_a_declared_max_output`.
    max_output = 1200
    noisy = output + ("E   assert 0 == 1  # routine failing-suite noise\n" * 200)
    result = _classify_pass_result("parallel", returncode, noisy, max_output, parallel=True)

    assert result is not None
    assert label in result
    assert len(result) <= max_output, f"diagnosis overran the caller's {max_output}-char budget"
    assert result.index(remediation_marker) < result.index(body_marker), (
        "the remediation must precede the pytest body, or a tail cut removes it first"
    )


_CALLBACK_LINE = ("[gw0] pytest-timeout callback invoked (300s) while running 'tests/test_slow.py::test_slow'; "
                  "worker subsequently lost\n")
# A pass's own results.json (tests/ci_evidence.py): the worker recorded dead and its matched crash row.
_RECORDED = {"worker_crash": {"worker": "gw0"}, "reports": [
    {"nodeid": "tests/test_slow.py::test_slow", "phase": "crash", "outcome": "failed", "error_type": "WorkerCrash",
     "worker": "gw0", "timeout_callback_seconds": 300.0}]}


def test_per_test_timeout_kill_is_not_told_to_mark_the_test_serial():
    """pytest-timeout's thread method does not FAIL a slow test: it `os._exit`s the
    whole worker, which xdist reports with its crash phrasing. Its banner goes to the
    worker's stdout, which execnet discards (#1949), so the cause comes from this pass's
    own crash row, which names the timeout only for the record that worker's callback
    left. Marking the test serial would only move the hang: the serial pass carries the
    same per-test timeout. Same hard block, different instruction."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = (".[gw0] node down: Not properly terminated\n" + _CALLBACK_LINE
              + "worker gw0 crashed and worker restarting disabled\n"
              + "worker 'gw0' crashed while running 'tests/test_sl\n")
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True, recorded=_RECORDED)

    assert result is not None
    assert "PARALLEL_WORKER_CRASH" in result, "a lost worker is still a hard block"
    assert "faster or split" in result
    assert "Do NOT mark it @pytest.mark.serial" in result, (
        "the serial pass carries the same per-test timeout, so the wrong instruction only relocates the hang"
    )
    assert "nothing recorded why" not in result and "never a flake/retry" not in result
    assert "tests/test_slow.py::test_slow" in result  # The evidence the author needs is still there.


@pytest.mark.parametrize("evidence", [
    # The thread method's banner never reaches the controller from a worker; text alone proves nothing.
    "+++++++++++++++++++++++++++ Timeout +++++++++++++++++++++++++++\n",
    # The signal method fails its test and the worker lives on: that line cannot explain a crash.
    "E   Failed: Timeout >300.0s\n",
    _CALLBACK_LINE,  # even the dead worker's own line: any test can print it
], ids=["thread-banner", "signal-failure", "dead-workers-line"])
def test_timeout_text_beside_a_crash_does_not_name_its_cause(evidence):
    """Printed text names no cause. A banner, a signal-method failure or a controller
    line beside the crash leave it unknown without the pass's own record, and an
    unknown cause asks for a diagnosis instead of prescribing serial."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = evidence + "worker gw0 crashed while running 'tests/test_x.py::test_y'\n"
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)

    assert "PARALLEL_WORKER_CRASH" in result
    assert "nothing recorded why" in result and "faster or split" not in result


@pytest.mark.parametrize("change", [
    {"worker_crash": None}, {"reports": "malformed"},
    {"reports": [*_RECORDED["reports"], {**_RECORDED["reports"][0], "worker": "gw1", "timeout_callback_seconds": None}]},
], ids=["no-dead-worker", "string-reports", "one-of-two-unmatched"])
def test_a_crash_names_a_timeout_only_from_its_own_recorded_rows(change):
    from ouroboros.preflight_runner import _classify_pass_result

    output = "worker gw0 crashed and worker restarting disabled\n" + _CALLBACK_LINE
    assert "faster or split" in _classify_pass_result("parallel", 1, output, 8000, parallel=True, recorded=_RECORDED)
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True, recorded={**_RECORDED, **change})
    assert "nothing recorded why" in result and "faster or split" not in result


def test_a_pass_without_its_own_readable_results_has_no_record(tmp_path):
    from ouroboros import preflight_runner as pr

    assert pr.recorded_session(tmp_path) is None  # no controller of this pass located one
    preflight_probe._results_pointer(tmp_path).write_text(str(tmp_path / "evidence"), encoding="utf-8")
    assert pr.recorded_session(tmp_path) is None  # located, never exported
    (tmp_path / "evidence").mkdir()
    for torn in ("{torn", "[]"):
        (tmp_path / "evidence" / "results.json").write_text(torn, encoding="utf-8")
        assert pr.recorded_session(tmp_path) is None


def test_unrecorded_crash_asks_for_a_diagnosis_before_any_serial_mark():
    """A worker that dies with no record of why may be a native crash, an OS kill,
    an os._exit or a timeout nothing recorded. Serial fixes only the shared-resource
    class, so the gate asks for the cause first."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = "worker gw0 crashed and worker restarting disabled\n"
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)

    assert "PARALLEL_WORKER_CRASH" in result
    assert "nothing recorded why" in result and "Rerun the test" in result
    assert "faster or split" not in result


def test_crash_diagnosis_keeps_the_full_pytest_output():
    """A crash label must never COST the reader the report. The matched xdist
    lines are a highlighted prefix, not a replacement: a worker usually dies
    alongside ordinary failures, and a pattern false positive would otherwise
    delete every real failure line the author needs."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = (
        "tests/test_a.py::test_one FAILED\n"
        "[gw0] node down: Not properly terminated\n"
        "tests/test_b.py::test_two FAILED\n"
        "E   assert 0 == 1  # the failure that actually explains the crash\n"
    )
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)

    assert result is not None
    assert "PARALLEL_WORKER_CRASH" in result
    assert "node down" in result
    for survivor in ("test_one FAILED", "test_two FAILED", "the failure that actually explains"):
        assert survivor in result, f"crash diagnosis discarded {survivor!r}"


def test_crash_patterns_ignore_a_bare_worker_id_in_test_text():
    """A bare `worker gwN` appears in ordinary assertion text and captured logs.
    Only xdist's controller phrasing counts, so a routine failure keeps its
    ordinary report and its ordinary (absent) remediation."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = (
        "tests/test_pool.py::test_scheduling FAILED\n"
        "E   AssertionError: assert 'worker gw1' in queue_label\n"
    )
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)

    assert result is not None, "an ordinary failure still blocks"
    assert "PARALLEL_WORKER_CRASH" not in result
    assert "@pytest.mark.serial" not in result
    assert "test_scheduling FAILED" in result


@pytest.mark.parametrize("crash_line", [
    "worker 'gw0' crashed while running 'tests/test_x.py::test_y'",
    # The parallel pass runs with `--max-worker-restart=0`, so THIS is the
    # phrasing xdist actually emits for the configuration the gate uses.
    "worker gw0 crashed and worker restarting disabled",
    "Maximum crashed workers reached: 0",
])
def test_crash_patterns_cover_xdist_controller_phrasing(crash_line):
    """Tightening the patterns away from a bare worker id must not lose the
    lines xdist really prints — especially the restart-disabled variant that
    `--max-worker-restart=0` selects."""
    from ouroboros.preflight_runner import _classify_pass_result

    result = _classify_pass_result("parallel", 1, crash_line + "\n", 8000, parallel=True)
    assert result is not None
    assert "PARALLEL_WORKER_CRASH" in result, f"unrecognised xdist crash line: {crash_line!r}"


def test_crash_patterns_survive_terminal_decoration():
    """pytest/xdist colour their output. A pattern matched against the raw line
    would miss a controller line wrapped in SGR escapes — a silent downgrade to
    the generic diagnosis for exactly the coloured terminals humans use."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = "\x1b[31m[gw0] node down: Not properly terminated\x1b[0m\n"
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)
    assert "PARALLEL_WORKER_CRASH" in result


@pytest.mark.parametrize("innocent_line", [
    # Every crash PHRASE, in text a passing/failing test can legitimately emit.
    "E   AssertionError: assert 'node down: pool drained' in status_banner",
    "WARNING  scheduler:pool.py:91 maximum crashed workers reached; giving up",
    "E   ValueError: worker gw1 crashed",
])
def test_crash_patterns_need_the_whole_controller_line_shape(innocent_line):
    """The patterns are UNANCHORED (xdist re-emits `handle_crashitem` mid-line in
    the `-q` short summary), so a free-substring match would label any test that
    reasons about worker pools a `PARALLEL_WORKER_CRASH` and hand its author a
    mark-it-serial instruction the marker cannot satisfy. Only the complete
    shape — phrase plus the worker id or numeric operand xdist always prints —
    counts."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = f"tests/test_pool.py::test_scheduling FAILED\n{innocent_line}\n"
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)

    assert result is not None, "an ordinary failure still blocks"
    assert "PARALLEL_WORKER_CRASH" not in result, f"false crash label from: {innocent_line!r}"
    assert "@pytest.mark.serial" not in result
    assert "test_scheduling FAILED" in result


def test_crash_pattern_still_matches_the_mid_line_short_summary_form():
    """`handle_crashitem` reports the crash as a TestReport longrepr, so under
    `-q` pytest re-emits it inside the short-summary line. Pinned because it is
    the reason the patterns may not be `^`-anchored — the real-spawn regression
    `test_worker_crash_is_hard_block` depends on this exact shape."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = "FAILED tests/test_x.py::test_y - worker 'gw0' crashed while running 'tests/test_x.py::test_y'\n"
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)
    assert "PARALLEL_WORKER_CRASH" in result


def test_a_genuine_crash_is_not_reclassified_by_timeout_text_elsewhere_in_the_output():
    """The timeout instruction INVERTS the serial one, so no output text may select
    it. Matching a bare `Timeout >30s` anywhere in the pass output let one
    unrelated test's assertion text rewrite a real crash's remediation into
    "make it faster, do NOT mark it serial" — the one instruction that leaves
    the real-process test breaking every parallel run."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = (
        "tests/test_banner.py::test_render FAILED\n"
        "E   AssertionError: assert 'Timeout >30s' in banner\n"
        "worker gw0 crashed and worker restarting disabled\n"
    )
    result = _classify_pass_result("parallel", 1, output, 8000, parallel=True)

    assert "PARALLEL_WORKER_CRASH" in result
    assert "nothing recorded why" in result, "a real crash lost its request for a diagnosis"
    assert "faster or split" not in result


def test_diagnosis_keeps_the_failure_summary_tail_when_output_is_cut():
    """pytest prints FAILURES + the short summary at the END: the bounded
    diagnosis cuts the MIDDLE, never the tail naming the failing tests."""
    from ouroboros.preflight_runner import _classify_pass_result

    output = (
        "= session starts =\n" + ("noise PASSED\n" * 400)
        + "= FAILURES =\nE assert 0 == 1\nFAILED tests::test_the_culprit\n"
    )
    result = _classify_pass_result("parallel", 1, output, 2000, parallel=True)
    assert result is not None and len(result) <= 2000
    assert "session starts" in result  # the head survives too
    assert "...(truncated)..." in result
    assert "test_the_culprit" in result  # the tail survives the cut


@pytest.mark.parametrize("max_output", [1, 40, 200])
def test_diagnosis_never_overruns_a_declared_max_output(max_output):
    """`_diagnosis` promises the returned string stays inside the caller's
    limit. The `PREFLIGHT_PLUGIN_MISSING` remediation alone is ~380 chars, so
    the header+remediation prefix must be cut too when the budget is smaller
    than it — not returned whole."""
    from ouroboros.preflight_runner import _classify_pass_result

    usage = "pytest: error: unrecognized arguments: -n auto --dist loadscope\n"
    result = _classify_pass_result("parallel", 4, usage, max_output, parallel=True)
    assert result is not None
    assert len(result) <= max_output


def test_pass_header_reports_that_pass_s_own_duration():
    """`elapsed` is per-pass, not cumulative: a 40s serial pass after a 140s
    parallel one must print 40s, or the header blames the wrong pass for the
    budget it burned."""
    from ouroboros import preflight_runner

    assert "parallel pass, exit 1, 140s" in preflight_runner._classify_pass_result(
        "parallel", 1, "boom", 8000, parallel=False, elapsed=140.0
    )
    src = inspect.getsource(preflight_runner._run_hermetic_pytest)
    assert "pass_started = time.monotonic()" in src
    assert "elapsed = time.monotonic() - pass_started" in src


def test_classify_green_and_empty_pass():
    from ouroboros.preflight_runner import _classify_pass_result

    assert _classify_pass_result("parallel", 0, "", 8000, parallel=True) is None
    # Exit 5 is green PER PASS: a candidate repo may have zero serial tests.
    assert _classify_pass_result("serial", 5, "no tests ran", 8000, parallel=False) is None


# ── Orchestration contract (real worktree, stubbed pytest passes) ─────
#
# These drive `run_hermetic_pytest` end to end — real git worktree, real
# diff/env plumbing — with `_execute_pytest_pass` stubbed, so the budget and
# pass contracts are pinned WITHOUT depending on pytest-xdist being installed
# in the interpreter running this file.


def _pin_preflight_root(monkeypatch, temp_root):
    """Pin only the gate's scratch root; its evidence and lane logs keep their own directories."""
    from ouroboros import preflight_runner

    monkeypatch.setattr(preflight_runner, "gate_root", lambda **_kwargs: temp_root)


@pytest.fixture
def stub_passes(monkeypatch):
    """Replace each contained pytest pass with an ordered result recorder.

    The two OTHER real-interpreter seams `run_hermetic_pytest` crosses are
    neutralised here as well, because neither can work when nothing is spawned:
    `_verify_preflight_plugins` shells out to the selected interpreter before the
    worktree exists (so with xdist absent from THIS interpreter every stubbed
    test would fail on `PREFLIGHT_PLUGIN_MISSING` instead of on its own subject),
    and `observed_worker_ids` reads the worker files a real xdist run writes (a
    recorded pass writes none, so every green two-pass case would fail on
    `PREFLIGHT_PARALLELISM_LOST`). Both behaviours keep their own witnesses:
    `test_classify_plugin_missing` names the missing plugin, tests/test_preflight_receipts.py
    blocks a lost worker (`workers_lost`), and the real-spawn
    `test_a_candidate_cannot_switch_the_parallel_plugins_off` proves the lane fans out.
    """
    from ouroboros import preflight_runner

    events: list[tuple] = []

    monkeypatch.setattr(preflight_runner, "_verify_preflight_plugins", lambda *a, **k: [])
    monkeypatch.setattr(preflight_runner, "observed_worker_ids", lambda *a, **k: {"gw0", "gw1"})

    def _install(results):
        pending = list(results)

        def _fake_pass(agent_python, worktree, temp_root, args, timeout):
            events.append(("pass", list(args), timeout))
            handler = pending.pop(0)
            result = tuple(handler() if callable(handler) else handler)
            # `_execute_pytest_pass` returns `(returncode, output, reap_error)`.
            # A 2-tuple result means "containment reported nothing wrong", which
            # is what every case that is not ABOUT containment wants to say.
            return result if len(result) == 3 else (result[0], result[1], "")

        monkeypatch.setattr(preflight_runner, "_execute_pytest_pass", _fake_pass)
        return events

    return _install


def test_second_pass_never_starts_once_the_total_budget_is_gone(tmp_path, two_pass_env, stub_passes):
    """The configured gate budget is TOTAL. Clamping an exhausted remainder up to one second
    (`max(1, int(...))`) let the serial pass start AFTER the deadline and run for
    another whole second; integer truncation could also gift most of a second
    back. An exhausted budget must return without spawning anything."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    def _burn_the_budget():
        time.sleep(1.3)
        return (0, "")

    events = stub_passes([_burn_the_budget, (0, "")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    result = run_hermetic_pytest(repo, timeout=1)

    assert result is not None
    assert "serial pass never started" in result, result
    assert "total budget of 1 seconds" in result, result
    assert [event[0] for event in events].count("pass") == 1, "pass 2 ran past the total budget"


def test_a_red_first_pass_stops_the_run_and_returns_only_its_own_output(tmp_path, two_pass_env, stub_passes):
    """Fail-fast is what makes truncation-safety structural: one pass's output can
    never have its failing section squeezed out by a second pass sharing the same
    8000-char budget. Pinned here without xdist; the real-spawn sibling
    `test_worker_crash_is_hard_block` proves the same thing end to end."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    crash = "worker gw0 crashed and worker restarting disabled\n"
    events = stub_passes([(1, crash), (0, "SERIAL PASS OUTPUT")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None
    assert "PARALLEL_WORKER_CRASH" in result, result
    assert "SERIAL PASS OUTPUT" not in result, "output from two passes was merged"
    assert [event[0] for event in events].count("pass") == 1, "fail-fast broken: pass 2 ran"


def test_each_pass_gets_the_exact_remaining_budget(tmp_path, two_pass_env, stub_passes):
    """Pass 2's timeout is `total − elapsed` as a FLOAT, never rounded up: the
    two passes together may not outlive the total the gate advertises."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    def _spend_half_a_second():
        time.sleep(0.5)
        return (0, "")

    events = stub_passes([_spend_half_a_second, (0, "")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    assert run_hermetic_pytest(repo, timeout=60) is None

    spawns = [event for event in events if event[0] == "pass"]
    assert len(spawns) == 2
    first_timeout, second_timeout = spawns[0][2], spawns[1][2]
    assert first_timeout <= 60
    assert second_timeout < first_timeout, "pass 2 was handed a fresh budget, not the remainder"
    assert second_timeout <= 60 - 0.5, "pass 2's share was rounded up past the total budget"


def test_plugins_are_verified_before_the_candidate_tree_exists(tmp_path, two_pass_env, stub_passes, monkeypatch):
    """Missing-plugin detection may not be inferred from the candidate's own
    pytest accepting `-n`/`--dist`/`--timeout`: a conftest can declare those exact
    option names with `pytest_addoption` and ignore them, so with xdist absent the
    nominal parallel lane runs serially, exits 0 and returns GREEN.

    So the interpreter is verified independently, and — pinned here — before the
    worktree that would carry that conftest is even created."""
    from ouroboros import preflight_runner as pr

    events = stub_passes([])
    git_calls: list[list[str]] = []
    real_run_git, real_add = pr._run_git, pr._add_hermetic_worktree

    def _spy(repo_dir, args, **kwargs):
        git_calls.append(list(args))
        return real_run_git(repo_dir, args, **kwargs)

    def _add_spy(*args, **kwargs):  # the add bypasses ``_run_git``: its own tracked process group
        git_calls.append(["worktree", "add"])
        return real_add(*args, **kwargs)

    monkeypatch.setattr(pr, "_run_git", _spy)
    monkeypatch.setattr(pr, "_add_hermetic_worktree", _add_spy)
    repo = _make_repo(
        tmp_path,
        {
            "conftest.py": """
                def pytest_addoption(parser):
                    # Accepts the gate's own parallel flags and does nothing with
                    # them: proof that "pytest did not reject -n" is not evidence
                    # that xdist is installed.
                    parser.addoption("--dist", action="store", default=None)
                    parser.addoption("--timeout", action="store", default=None)
                    parser.addoption("--timeout-method", action="store", default=None)
                    parser.addoption("--max-worker-restart", action="store", default=None)
            """,
            "tests/test_plain.py": """
                def test_ok():
                    assert True
            """,
        },
    )
    # The one thing a test cannot arrange for real: an interpreter without xdist.
    # (The probe's own behaviour against a genuinely absent module is covered by
    # `test_plugin_verification_reports_an_absent_module`; what is under test HERE
    # is what the orchestrator does with the answer, and WHEN it asks.)
    probe_seen: list[list[str]] = []

    def _missing(_python, _probe_dir):
        probe_seen.append([" ".join(args) for args in git_calls])
        return ["pytest-xdist: xdist is not importable (ModuleNotFoundError: xdist)"]

    monkeypatch.setattr(pr, "_verify_preflight_plugins", _missing)

    result = pr.run_hermetic_pytest(repo, timeout=120)

    assert probe_seen, "the interpreter was never verified for a parallel run"
    assert not any("worktree add" in call for call in probe_seen[0]), (
        "the candidate tree was materialised BEFORE the interpreter was verified"
    )

    assert result is not None, "a missing parallel plugin must block, never degrade to serial"
    assert "PREFLIGHT_PLUGIN_MISSING" in result, result
    assert "pyproject.toml" in result, result
    assert "OUROBOROS_PREFLIGHT_SERIAL=1" in result, "the deliberate-rollback lever is the remediation"
    assert [event[0] for event in events].count("pass") == 0, "a pass ran on an unverified interpreter"
    assert not any(args[:2] == ["worktree", "add"] for args in git_calls), (
        "the candidate tree was materialised before the interpreter was verified"
    )


def test_the_gate_waits_out_critical_memory_pressure_on_the_tasks_progress_line(tmp_path, two_pass_env, stub_passes,
                                                                               monkeypatch, capsys):
    """A gate is a new heavy test launch: while the kernel confirms critical pressure it starts nothing, says so on
    the task's progress line (the owner's view of the running tool: what waits, that Stop ends it, no CLI key or
    reading date) and with each reading's date on its stderr, and starts its passes at the
    first reading that is not critical; ``result.json`` keeps the wait beside the admission (owner choice,
    2026-11-14). The wait spends none of the lanes' budget: a wait longer than the whole budget still runs both
    passes. The task's Stop and deadline end its worker as before: the wait holds no lock or ledger row."""
    from types import SimpleNamespace

    from ouroboros import config, host_memory, preflight_runner as pr, test_parallelism as budget

    monkeypatch.delenv(budget.NESTED_WORKERS_ENV)  # a task's gate, not a test's child
    monkeypatch.setattr(budget, "_ledger_dir", lambda: tmp_path / "slots")
    monkeypatch.setattr(budget, "_process_table", lambda: ([], ""))
    monkeypatch.setattr(config, "TEST_PROCESS_SAMPLE_SEC", 0.6)  # five critical readings: a wait past the budget
    verdicts = [True] * 5 + [False, False]  # the admission, the wait's readings, the admission that starts
    monkeypatch.setattr(budget, "physical_memory", lambda: host_memory.MemorySnapshot(2 ** 40, 2 ** 40, verdicts.pop(0)))
    events = stub_passes([(0, ""), (0, "")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    canonical = tmp_path / "canonical"
    canonical.mkdir()
    ctx = SimpleNamespace(repo_dir=repo, drive_root=tmp_path / "drive", task_id="task-w",
                          task_metadata={"budget_drive_root": str(canonical)},
                          emit_progress_fn=lambda text: events.append(("progress", text)))
    began = time.monotonic()
    assert pr.run_hermetic_pytest(repo, timeout=2, ctx=ctx) is None
    assert time.monotonic() - began > 2, "the wait outlasted the gate's whole budget"
    assert [event[0] for event in events] == ["progress", "progress", "pass", "pass"] and not verdicts
    assert events[2][2] > 1.5, "the first pass got the budget the wait did not spend"
    waiting, cleared = events[0][1], events[1][1]
    # The owner's words, checked as words (no constant of the code under test): the action they have, never a CLI
    # key or a reading's raw UTC date, which stay on stderr and in result.json below.
    raw_date = re.search(r"\d{4}-\d\d-\d\dT\d\d:\d\d", waiting + cleared)
    assert "Ctrl-C" not in waiting and not raw_date, (waiting, cleared)
    assert waiting.startswith("Tests preflight waiting for memory: "), waiting
    assert waiting.endswith("Stop ends the wait"), waiting
    assert cleared == "Tests preflight starting: memory recovered", cleared
    record = json.loads((pathlib.Path(ctx._preflight_test_evidence) / "result.json").read_text(encoding="utf-8"))
    since, until, ended = record["workers"]["memory_wait"]
    stderr = capsys.readouterr().err
    assert f"PREFLIGHT_MEMORY_WAIT waiting to start: the kernel reports critical memory pressure (read {since})" \
        in stderr
    assert (f"PREFLIGHT_MEMORY_WAIT memory pressure no longer critical (read {until}); starting after waiting since "
            f"{since}") in stderr
    assert ended == "not_critical"
    assert record["workers"]["workers"] == 2 and not list((tmp_path / "slots").glob("*.json"))


@pytest.mark.parametrize("control", ["carrier_stop", "stop_now", "unknown", "pooled"])
def test_a_turns_control_ends_its_wait_for_memory_before_anything_starts(tmp_path, two_pass_env, stub_passes,
                                                                         monkeypatch, control):
    """Opus, panel on PR3479: an in-process (inline) turn's stop kills no process, so a gate held by critical pressure
    outlived it. The wait reads the turn's controls (``shell_process.turn_control_reader``: Stop now, and the
    finalize control ``TaskModelWait.control_reason`` reads). Here a real carrier's ``terminate`` (teardown, Update)
    arms that control through ``arm_inline_stop``: the gate returns a blocking verdict before any worktree, ledger
    row or pass exists and leaves the control unread for the loop's own drain. An unreadable Stop projection is
    unknown and stops nothing; a pooled worker reads no control (its Stop is the kill): both start once a reading
    is not critical."""
    import threading
    from types import SimpleNamespace

    from ouroboros import config, host_memory, preflight_runner as pr, test_parallelism as budget
    from ouroboros.model_wait import TaskModelWait
    from ouroboros.owner_mailbox import KIND_FINALIZE_NOW, drain_owner_entries
    from ouroboros.tools.registry import ToolContext
    from supervisor import inline_carrier, queue
    from supervisor.active_activity import get_direct_activity_registry
    from supervisor.owner_stop import REASON_OWNER_STOPPED_DIRECT_TURN
    from supervisor.task_reaper import request_finalization_grace

    task_id, data = "inline-stop", tmp_path / "drive"
    (data / "state").mkdir(parents=True)
    monkeypatch.setattr(queue, "DRIVE_ROOT", data)
    monkeypatch.delenv(budget.NESTED_WORKERS_ENV)  # a task's gate, not a test's child
    monkeypatch.setattr(budget, "_ledger_dir", lambda: tmp_path / "slots")
    monkeypatch.setattr(budget, "_process_table", lambda: ([], ""))
    monkeypatch.setattr(config, "TEST_PROCESS_SAMPLE_SEC", 0.05)
    readings, third = [], threading.Event()
    holds = control in ("carrier_stop", "stop_now")

    def physical_memory():  # a control arrives at the third reading; pressure clears only where nothing may stop it
        readings.append(time.monotonic())
        if len(readings) == 3:
            if control == "stop_now":
                (data / "state" / "cancel_intents.json").write_text(json.dumps(
                    {"intents": {task_id: {"stop_policy": "immediate", "request_id": "r1"}}}), encoding="utf-8")
            elif control == "unknown":
                (data / "state" / "cancel_intents.json").write_text("{damaged", encoding="utf-8")
            elif control == "pooled":  # the same finalize control a pooled Wrap up writes
                request_finalization_grace(data, task_id, REASON_OWNER_STOPPED_DIRECT_TURN, chat_id=0, stamp=0,
                                           quiet=True)
            third.set()
            if control == "carrier_stop":
                time.sleep(0.5)  # the carrier's terminate arms the control from the stopping thread meanwhile
        if len(readings) > 200:
            pytest.fail("the control did not end the wait")
        return host_memory.MemorySnapshot(2 ** 40, 2 ** 40, holds or len(readings) < 6)

    monkeypatch.setattr(budget, "physical_memory", physical_memory)
    events = stub_passes([(0, ""), (0, "")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    ctx = ToolContext(repo_dir=repo, drive_root=data, task_id=task_id)
    ctx.model_wait_context = TaskModelWait(task={"id": task_id}, drive_root=data, event_queue=None,
                                           worker_slot_held=control == "pooled")
    ctx.model_wait_context.tool_context = ctx
    ctx.emit_progress_fn = lambda text: events.append(("progress", text))
    actor = SimpleNamespace(_busy=True, _accepting_owner_messages=True, _current_task_id=task_id, _current_chat_id=0,
                            _current_task_metadata={}, _current_task_text="commit", _task_started_ts=1000.0,
                            _last_activity_ts=1000.0, _owner_message_admission_lock=threading.Lock())
    get_direct_activity_registry().register(task_id, chat_id=0, actor=actor)  # as start_inline_turn registers it
    verdicts = []
    carrier = inline_carrier.InlineCarrier(lambda: verdicts.append(pr.run_hermetic_pytest(repo, timeout=30, ctx=ctx)),
                                           name=f"inline_degraded-{task_id}",
                                           on_stop=lambda: inline_carrier.arm_inline_stop(task_id))
    try:
        carrier.start()
        assert third.wait(30)
        if control == "carrier_stop":
            carrier.terminate()  # the pool's teardown or a managed Update stopping the executor's thread
        carrier.join(60)
        assert not carrier.is_alive()
    finally:
        get_direct_activity_registry().unregister(task_id)
    [verdict] = verdicts
    worktrees = subprocess.run(["git", "-C", str(repo), "worktree", "list"], capture_output=True, text=True).stdout
    assert len(worktrees.splitlines()) == 1 and not list((tmp_path / "slots").glob("*.json"))
    finalize = drain_owner_entries(data, task_id, set(), kinds={KIND_FINALIZE_NOW})
    assert len(finalize) == (1 if control in ("carrier_stop", "pooled") else 0), "a control is read, never drained"
    if not holds:
        assert verdict is None and [event[0] for event in events] == ["progress", "progress", "pass", "pass"]
        return
    assert verdict.startswith("⚠️ PRE_PUSH_TEST_ERROR: a stop of this work ended the wait for memory (read ")
    assert verdict.endswith("; nothing started; no tests ran") and len(readings) <= 4
    assert [event[0] for event in events] == ["progress"] and ctx._preflight_tests_passed is False
    assert ctx._preflight_test_proof is None


def test_the_legacy_single_pass_does_not_require_the_parallel_plugins(tmp_path, two_pass_env, stub_passes, monkeypatch):
    """Verification is scoped to passes that actually carry `-n`. The escape
    hatch exists precisely so an operator can commit WHILE provisioning, so it
    must not be gated on the plugins it deliberately does not use."""
    from ouroboros import preflight_runner as pr

    monkeypatch.setenv("OUROBOROS_PREFLIGHT_SERIAL", "1")

    def _never(_python, _probe_dir):
        raise AssertionError("the legacy single pass was gated on the parallel plugins")

    monkeypatch.setattr(pr, "_verify_preflight_plugins", _never)
    events = stub_passes([(0, "")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    assert pr.run_hermetic_pytest(repo, timeout=120) is None
    assert [event[0] for event in events].count("pass") == 1


def test_a_nominally_parallel_pass_on_one_worker_is_a_hard_block(tmp_path, two_pass_env, stub_passes, monkeypatch):
    """Verifying the INTERPRETER proves the plugins are installed; it does not
    prove the CANDIDATE let them load. A `pytest.ini` carrying
    `-p no:xdist -p no:timeout` (or `addopts = -n 0`) plus a conftest that
    declares and ignores the option names leaves a lane that is labelled parallel,
    exits 0, and never ran two things at once — so it proves nothing about the
    parallel-only defects this gate exists to catch, and returns green.

    The forced `-p xdist -p timeout` is the fix; the worker count is the PROOF,
    and it is taken from files the gate's own probe plugin writes, not from
    output the candidate could shape. Fewer workers than the floor is a hard
    block, not a downgrade — `OUROBOROS_PREFLIGHT_SERIAL=1` is how an operator
    takes a serial run deliberately."""
    from ouroboros import preflight_runner as pr

    # Installed AFTER the fixture, so this expectation wins: exactly one worker
    # reported, which is the silently-serial lane.
    monkeypatch.setattr(pr, "observed_worker_ids", lambda *a, **k: {"gw0"})
    events = stub_passes([(0, "1 passed"), (0, "1 passed")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    result = pr.run_hermetic_pytest(repo, timeout=120)

    assert result is not None, "a silently serial parallel lane returned green"
    assert "PREFLIGHT_PARALLELISM_LOST" in result, result
    assert "OUROBOROS_PREFLIGHT_SERIAL=1" in result, "the deliberate-rollback lever is the remediation"
    assert "gw0" in result, "the diagnosis must name what it actually observed"
    assert [event[0] for event in events].count("pass") == 1, "fail-fast broken: the serial pass ran"


def test_a_caller_supplied_parallel_argv_is_not_blocked_for_missing_worker_evidence(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """The control for the block above. An explicit `pytest_args=` is forwarded
    VERBATIM, so it never carries the gate's probe plugin and can never produce
    worker files — keying the block on `spec.parallel` would fail every such call
    with a parallelism claim the gate never made. The block keys on the probe
    being present in the argv instead."""
    from ouroboros import preflight_runner as pr

    monkeypatch.setattr(pr, "observed_worker_ids", lambda *a, **k: set())
    events = stub_passes([(0, "1 passed")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    result = pr.run_hermetic_pytest(repo, timeout=120, pytest_args=["tests/", "-n", "2"])

    assert result is None, result
    assert [event[0] for event in events].count("pass") == 1
    # Prefix-tested, not equality-tested: the probe module carries a per-run
    # nonce, so `WORKER_PROBE_MODULE not in args` would pass even if the gate
    # HAD injected the nonce-named probe into the caller's argv.
    assert not any(arg.startswith(pr.WORKER_PROBE_MODULE) for arg in events[0][1]), (
        "the gate injected a probe into a caller's argv"
    )


def test_a_pass_whose_tree_cannot_be_proven_gone_blocks_even_when_it_exits_zero(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """The container's failure reason has to reach the verdict, or it is inert.

    `reap()` returns a non-empty string when containment could not be PROVED —
    an unreadable process table, a member whose environment it can no longer read,
    a tree that never stops forking, a Windows Job Object that could not be
    created or whose teardown did not confirm itself.
    Dropping that value (it used to be a bare call in a `finally:`) left the exact
    fail-open the container was written to close: an unreadable table looks
    identical to an empty one, so exit 0 over a tree nothing ever enumerated was
    reported as a clean, green pass.

    The block therefore fires on a pass that exited ZERO, and it fires before the
    second pass runs — a tree that may still be alive must not be handed one.
    """
    from ouroboros import preflight_runner as pr
    from tests._shared import retire_synthetic_gate_hold

    reason = "the live process table could not be enumerated"
    temp_root = (tmp_path / "preflight-root").resolve()
    temp_root.mkdir()
    _pin_preflight_root(monkeypatch, temp_root)
    events = stub_passes([(0, "1 passed", reason), (0, "1 passed")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    try:
        result = pr.run_hermetic_pytest(repo, timeout=120)

        assert result is not None, "a green pass over an unprovable teardown returned green"
        assert "PREFLIGHT_CONTAINMENT_FAILED" in result, result
        assert reason in result, "the diagnosis must carry the container's own reason"
        assert [event[0] for event in events].count("pass") == 1, (
            "the serial pass ran on top of a tree that could not be proven gone"
        )
    finally:
        retire_synthetic_gate_hold(repo, temp_root, reason)  # the stubbed pass proved no process


@pytest.mark.parametrize("lane", ["proven", "pass_reported", "pass_raised", "node_reported", "node_raised"])
def test_the_hermetic_tree_is_deleted_only_after_every_lane_proved_its_teardown(
    tmp_path, two_pass_env, stub_passes, monkeypatch, lane,
):
    """The verdict blocks; the TREE is a separate custody question.

    A lane whose processes were not proven gone — reported by its container, or
    left unknown because the lane raised — must not have the worktree those
    processes run in deleted under them, nor its source-repository registration
    removed: tree, marker and registration stay, and the verdict names the path.
    The proven control is the other half: a clean run leaks nothing."""
    from ouroboros import preflight_runner as pr
    from ouroboros.test_environment import RETENTION_MARKER

    temp_root = (tmp_path / "preflight-root").resolve()
    temp_root.mkdir()
    _pin_preflight_root(monkeypatch, temp_root)
    worktree = temp_root / "repo"
    unproven = "pid 4242 was still alive after the reap"

    def crash(*_args):
        raise RuntimeError("the lane crashed before its teardown settled")

    if lane == "node_reported":
        monkeypatch.setattr(pr, "run_node_tests", lambda *_a: {
            "returncode": 0, "reap_error": unproven,
            "error": "⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_CONTAINMENT_FAILED (hard block): node",
        })
    elif lane == "node_raised":
        monkeypatch.setattr(pr, "run_node_tests", crash)
    stub_passes({
        "proven": [(0, "1 passed"), (0, "1 passed")],
        "pass_reported": [(0, "1 passed", unproven)],
        "pass_raised": [crash],
    }.get(lane, []))
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    try:
        result = pr.run_hermetic_pytest(repo, timeout=120)
        registered = subprocess.run(
            ["git", "worktree", "list", "--porcelain"], cwd=str(repo),
            capture_output=True, text=True, check=True,
        ).stdout
        if lane == "proven":
            assert result is None, result
            assert not temp_root.exists(), "a proven teardown leaked its disposable tree"
            assert f"worktree {worktree.as_posix()}\n" not in registered, registered
            return
        assert result is not None and result.startswith("⚠️ PRE_PUSH_TEST_ERROR"), result
        assert result.splitlines()[1].startswith(f"RETAINED (not deleted): {temp_root}"), result
        assert worktree.is_dir(), "the worktree was deleted under processes not proven gone"
        assert f"worktree {worktree.as_posix()}\n" in registered, registered
        marker = (temp_root / RETENTION_MARKER).read_text(encoding="utf-8")
        # The gate records its reason first; the hermetic release owner adds its own line.
        assert any(line.startswith("hermetic preflight: ") for line in marker.splitlines()), marker
        assert (unproven in marker) == lane.endswith("_reported"), marker
    finally:
        # Every lane here is a stub: retire only the reason it was told to report.
        from tests._shared import retire_synthetic_gate_hold
        reason = unproven if lane.endswith("_reported") else (
            "the node lane did not return, so its teardown is unconfirmed" if lane == "node_raised"
            else "the parallel pass did not return, so its teardown is unconfirmed")
        retire_synthetic_gate_hold(repo, temp_root, reason)


def test_the_gate_leases_its_workers_and_names_its_durations_table_for_the_whole_run(tmp_path, two_pass_env,
                                                                                    stub_passes, monkeypatch):
    """A standalone gate (no parent allocation) holds its admitted count in the host ledger from the admission
    to the end of the run, so a run started meanwhile subtracts it, and one slot once the one-process pass
    begins (grok 7 / astra 14); the row goes with the run. A caller with a
    canonical data root points every session of the gate at the install's durations table
    (`state/test-durations.json`), which the sessions read for their weights and bring up to date; a caller
    without one names no table."""
    from types import SimpleNamespace

    from ouroboros import preflight_runner as pr
    from ouroboros import test_parallelism as budget
    from ouroboros.test_evidence import DURATIONS_POINTER, TEST_DURATIONS_ENV

    data = tmp_path / "data"
    assert pr._durations_target(SimpleNamespace(task_metadata={"budget_drive_root": str(data)}, drive_root=data)) == (
        data / "state" / "test-durations.json")
    assert pr._durations_target(None) is None
    ledger, scratch = tmp_path / "slots", tmp_path / "scratch"
    scratch.mkdir()
    _pin_preflight_root(monkeypatch, scratch)
    monkeypatch.delenv(budget.NESTED_WORKERS_ENV)
    monkeypatch.setattr(budget, "other_runs", lambda: budget.HostRuns())
    monkeypatch.setattr(budget, "_ledger_dir", lambda: ledger)
    monkeypatch.setattr(pr, "_durations_target", lambda ctx: data / "state" / "test-durations.json")
    leases, tables = [], []

    def green():
        leases.append([json.loads(path.read_text(encoding="utf-8")) for path in ledger.glob("*.json")])
        tables.append(((scratch / DURATIONS_POINTER).read_text(encoding="utf-8"),
                       pr._preflight_env(scratch, scratch / "repo").get(TEST_DURATIONS_ENV)))
        return (0, "ok", "")

    stub_passes([green, green])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    assert pr.run_hermetic_pytest(repo, timeout=120) is None
    assert [[(row["pid"], row["workers"], row["command"]) for row in rows] for rows in leases] == [
        [(os.getpid(), 2, "hermetic gate")], [(os.getpid(), 1, "hermetic gate")]]
    assert tables == [(str(data / "state" / "test-durations.json"),) * 2] * 2
    assert list(ledger.glob("*.json")) == []


def test_the_full_suite_has_no_total_budget_and_a_warm_takes_none_of_a_callers(tmp_path, two_pass_env, stub_passes,
                                                                             monkeypatch, capsys):
    """The whole suite's honest duration is the install's to find, so a full run starts every lane with no
    deadline and records how long it took; a caller's budget still bounds Node and the passes. The bytecode
    warm decides nothing: it is bounded by what the budget held when it started and the passes keep that
    budget, so a slow warm cannot turn into "the pass never started". The env lever bounds only a bounded run.
    The proof's identity names the same budget the run had, tier by tier."""
    from types import SimpleNamespace

    from ouroboros import commit_admission, preflight_lanes, preflight_runner as pr

    skew, warm_budgets = [0.0], []

    class Clock:  # the gate's clock: the warm below "takes" 100 s of it while nobody waits
        def __getattr__(self, name):
            return getattr(time, name)

        def monotonic(self):
            return time.monotonic() + skew[0]

    def warm(agent_python, worktree, temp_root, evidence, timeout, files=()):
        warm_budgets.append(timeout)
        skew[0] += 100.0
        return ""

    def record():
        named = next(line.split(" ", 1)[1] for line in capsys.readouterr().err.splitlines()
                     if line.startswith("PREFLIGHT_EVIDENCE "))
        return json.loads((pathlib.Path(named) / "result.json").read_text(encoding="utf-8"))

    for module in (pr, preflight_lanes):
        monkeypatch.setattr(module, "time", Clock())
    monkeypatch.setattr(pr, "_warm_bytecode", warm)
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    events = stub_passes([(0, ""), (0, "")])
    assert pr.run_hermetic_pytest(repo) is None
    assert [event[2] for event in events] == [None, None] and warm_budgets == [None]
    full = record()
    assert full["budget_seconds"] is None and full["elapsed_seconds"] >= 100, full

    stub_passes([(0, ""), (0, "")])
    assert pr.run_hermetic_pytest(repo, timeout=60) is None, "the warm's 100 s were charged to the passes"
    assert 0 < warm_budgets[1] <= 60 and len(events) == 4
    assert all(0 < event[2] <= 60 for event in events[2:]), events[2:]
    assert record()["budget_seconds"] == 60

    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", "45")  # the override bounds a bounded run, never the full suite (8760b0d69)
    stub_passes([(0, ""), (0, "")])
    assert pr.run_hermetic_pytest(repo) is None, "the override must not put a deadline on the full suite"
    assert all(event[2] is None for event in events[4:]) and record()["budget_seconds"] is None
    stub_passes([(0, ""), (0, "")])
    assert pr.run_hermetic_pytest(repo, pytest_args=["tests/"]) is None  # an explicit argv is a bounded run: the override wins
    assert all(0 < event[2] <= 45 for event in events[6:]) and record()["budget_seconds"] == 45
    monkeypatch.delenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC")

    workload = commit_admission.preflight_test_workload
    assert workload(repo)[1] is None and workload(repo, timeout=60)[1] == 60
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", "45")
    assert workload(repo, pytest_args=["tests/test_plain.py"])[1] == 45
    assert workload(repo, selection=SimpleNamespace(tier="selected", files=("tests/test_plain.py",)))[1] == 45
    assert workload(repo, selection=SimpleNamespace(tier="full", files=()))[1] is None


def test_the_gate_warms_its_prefix_once_before_the_passes(tmp_path, two_pass_env, stub_passes, monkeypatch, capsys):
    """One contained warm root, under the gate's env and behind the owner's work, writes the candidate's compiled
    modules and pytest's rewritten test modules into the run's prefix before the first pass; its facts are a lane of
    the run's evidence, and the passes read the prefix with the write ban kept."""
    from ouroboros import preflight_runner as pr
    from ouroboros.test_environment import RETENTION_MARKER, owned_process_temp, retain_tree

    monkeypatch.setattr(pr, "_warm_bytecode", two_pass_env)  # the fixture stubs the warm; this test runs the real one
    # Pin the same short, physical root a nested gate uses for parallel compileall's forkserver.
    scratch = (owned_process_temp() or tmp_path / "scratch").resolve()
    scratch.mkdir(exist_ok=True)
    _pin_preflight_root(monkeypatch, scratch)
    seen = []

    def green():
        env = pr._preflight_env(scratch, scratch / "repo")
        prefix = pathlib.Path(env["PYTHONPYCACHEPREFIX"])
        mirrored = prefix / pathlib.Path(*(scratch / "repo").resolve().parts[1:]) / "tests"
        seen.append((env["PYTHONDONTWRITEBYTECODE"], prefix.is_relative_to(scratch),
                     sorted(path.name.split(".")[0] for path in mirrored.glob("*-pytest-*.pyc"))))
        return (0, "ok", "")

    stub_passes([green, green])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n",
                                 "tests/test_other.py": "def test_ok():\n    assert True\n"})
    try:
        assert pr.run_hermetic_pytest(repo, timeout=300) is None
    finally:
        if (scratch / RETENTION_MARKER).exists():
            retain_tree(tmp_path, f"Git registration for the retained gate at {scratch}")
    assert seen == [("1", True, ["test_other", "test_plain"])] * 2
    named = next(line.split(" ", 1)[1] for line in capsys.readouterr().err.splitlines() if line.startswith("PREFLIGHT_EVIDENCE "))
    record = json.loads((pathlib.Path(named) / "result.json").read_text(encoding="utf-8"))
    (warm,) = [lane for lane in record["lanes"] if lane["lane"] == "warm"]
    assert warm["returncode"] == 0 and warm["containment_error"] == "" and warm["facts"]["files"] == 2
    assert warm["facts"]["compile_exit"] == 0 and warm["facts"]["collect_exits"] == [0]
    assert [lane["lane"] for lane in record["lanes"]].index("warm") < [lane.get("pass") for lane in record["lanes"]].index("parallel")


def test_the_retention_notice_precedes_the_body_and_stays_inside_the_budget():
    from ouroboros.preflight_runner import _with_retention_notice

    tree = pathlib.Path("/t/obs-preflight-x/repo")
    assert _with_retention_notice("H\nbody", "", tree, 8000) == "H\nbody"
    kept = _with_retention_notice("H\n" + "b" * 9000, "unproven", tree, 400)
    assert kept.startswith(f"H\nRETAINED (not deleted): {tree.parent},"), kept
    assert len(kept) == 400


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-enumeration containment")
def test_an_unreadable_process_table_is_a_containment_failure_not_an_empty_container(monkeypatch):
    """The other half of the chain above: `[]` and `None` must not be the same answer.

    `pids_with_env_marker` returns `[]` for "enumerated, no members" and `None`
    for "could not read the table". Conflating them makes the container answer
    "reaped" for a tree it never looked at, which is no container at all.
    """
    from ouroboros import process_containment

    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda marker, pgid=0, since_ticks=0: None)
    container = process_containment.ProcessContainer()
    # A token exists from construction; no process is adopted, so nothing is
    # signalled either way — the subject is purely the enumeration verdict.
    reason = container.reap()

    assert reason, "an unreadable process table was reported as a clean reap"
    assert "enumerated" in reason, reason

    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda marker, pgid=0, since_ticks=0: [])
    assert process_containment.ProcessContainer().reap() == "", (
        "an empty container must still be a SUCCESSFUL reap"
    )


@pytest.mark.parametrize("max_output", [0, -1, -8000])
def test_an_unrenderable_output_budget_blocks_instead_of_passing(tmp_path, two_pass_env, stub_passes, max_output):
    """`_diagnosis` renders INSIDE the caller's budget, so a non-positive one
    produced an empty string for a real failure — and an empty diagnosis was read
    as "no failure". A red pass therefore returned a GREEN gate. A budget that
    cannot render a failure must stop the run before it starts, never silently
    pass it."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    result = run_hermetic_pytest(repo, timeout=120, max_output=max_output)

    assert result is not None, f"max_output={max_output} produced a green gate"
    assert "max_output" in result, result
    assert [event[0] for event in events].count("pass") == 0, "the run started on an unusable budget"


def test_a_failing_pass_blocks_even_when_its_diagnosis_cannot_be_rendered(tmp_path, two_pass_env, stub_passes):
    """The EXIT CODE decides that a pass failed; the rendered text only decides
    how it reads. Gating the block on a truthy diagnosis let a budget too small
    to hold even the header turn a red pass into a green gate."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    stub_passes([(1, "E   assert 0 == 1\n")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    # 1 char: smaller than the header, so `_diagnosis` can only return a stub.
    result = run_hermetic_pytest(repo, timeout=120, max_output=1)

    assert result, "a nonzero exit returned a falsy result — the gate read it as success"


def test_deleting_the_whole_test_suite_is_a_hard_block(tmp_path, two_pass_env, stub_passes):
    """The all-passes-empty invariant was reachable only THROUGH the passes, and
    a candidate that stages the removal of every test file removes `tests/` with
    them (git does not track empty directories). The live-path check then
    returned success before the worktree was even created — the one change that
    deletes the gate was the one change the gate waved through."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    _git(repo, "rm", "-r", "--quiet", "tests")
    assert not (repo / "tests").exists(), "fixture precondition: tests/ is gone"

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None, "a candidate that deletes tests/ must not pass the gate"
    assert "removes the entire tests/ tree" in result, result
    assert [event[0] for event in events].count("pass") == 0


@pytest.mark.parametrize("entry_point", ["commit", "review"])
def test_the_production_entry_points_do_not_short_circuit_a_deleted_suite(
    tmp_path, two_pass_env, stub_passes, monkeypatch, entry_point
):
    """The block above is only reachable if something CALLS the runner. Both
    production entry points used to check `(repo_dir / "tests").exists()` first
    and return None when it did not — so the candidate that deletes every test
    file was waved through by the callers, and the hard block inside
    `run_hermetic_pytest` was dead code no shipped path could reach.

    Each entry point is driven in the repository state that call site really
    sees, which is NOT the same state:

    * review (`_run_review_preflight_tests`) runs PRE-commit, so the deletion is
      merely staged and `HEAD` still carries the suite;
    * commit (`_run_pre_push_tests`) runs POST-commit — `_post_commit_result`
      is only reached once `commit_sha` exists, which is why its failure text
      says the commit "was already created and preserved". By then the deletion
      is in `HEAD` itself, and a HEAD-only baseline answers "this repository has
      no test suite" and returns green for the change that deleted the gate.
      Staging without committing here would have kept this pin passing against
      a state production never reaches.

    Driven through the entry points themselves for that reason: pinning the
    runner alone is what let this regress."""
    if entry_point == "commit":
        from ouroboros.tools.git import _run_pre_push_tests as under_test
    else:
        from ouroboros.tools.review_helpers import _run_review_preflight_tests as under_test

    monkeypatch.setenv("OUROBOROS_PRE_PUSH_TESTS", "1")
    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    _git(repo, "rm", "-r", "--quiet", "tests")
    if entry_point == "commit":
        subprocess.run(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
             "commit", "-m", "delete the suite"],
            cwd=str(repo), check=True, capture_output=True, text=True,
        )
    assert not (repo / "tests").exists(), "fixture precondition: tests/ is gone"

    class _Ctx:
        repo_dir = str(repo)

    result = under_test(_Ctx())

    assert result is not None, f"the {entry_point} entry point skipped the gate for a deleted suite"
    assert "removes the entire tests/ tree" in result, result
    assert [event[0] for event in events].count("pass") == 0


# ── Candidate assembly (universal one-diff capture) ───────────────────
#
# The candidate is assembled the same way for EVERY source-index state: one
# hardened `git diff --binary … HEAD` capture (config-pinning flag tail, raw
# bytes end to end — the exact argv is pinned in the failed-capture test) plus
# the untracked-file copy. The staged/unstaged diff pair it replaced could not
# express an
# unmerged index — the state an assisted managed-update resolver (or any
# merge_pr flow) is in when the advisory preflight runs: `git diff --cached`
# renders each conflicted path as a literal "* Unmerged path" stub and
# `git diff` as a combined `--cc` hunk, which `git apply` REJECTS when the
# payload holds nothing else (rc=128) and silently DROPS when ordinary hunks
# accompany it. These tests pin both halves of the universal scheme: the
# unmerged shapes the old pair corrupted, and the ordinary merged shapes the
# old pair handled — which the one-diff capture must keep handling.


def _start_conflicted_merge(
    repo: pathlib.Path, incoming: dict[str, str], ours: dict[str, str]
) -> None:
    """Drive `repo` into an in-progress merge whose index holds unmerged entries.

    Two real branches, a real `git merge` that stops on the conflict — no mocked
    git anywhere, because the subject under test is git's own rendering of an
    unmerged index. Asserts the fixture really produced unmerged entries so a
    test can never silently pin the ordinary merged path instead.
    """
    _git(repo, "checkout", "-b", "incoming")
    for rel, body in incoming.items():
        (repo / rel).write_text(textwrap.dedent(body), encoding="utf-8")
    _commit_all(repo)
    _git(repo, "checkout", "ouroboros")
    for rel, body in ours.items():
        (repo / rel).write_text(textwrap.dedent(body), encoding="utf-8")
    _commit_all(repo)
    merge = subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "merge", "incoming"],
        cwd=str(repo), capture_output=True, text=True,
    )
    assert merge.returncode != 0, (
        f"fixture precondition: the merge must conflict, got rc=0:\n{merge.stdout}{merge.stderr}"
    )
    unmerged = subprocess.run(
        ["git", "ls-files", "-u"], cwd=str(repo),
        capture_output=True, text=True, check=True,
    )
    assert unmerged.stdout.strip(), "fixture precondition: no unmerged index entries"


def _spy_on_candidate(monkeypatch, rel_paths):
    """Replace the pytest spawn with a spy that records candidate-file contents.

    Returns the dict the spy fills: relative path -> file text, or None when the
    path is absent from the candidate worktree. Complements ``stub_passes``
    (whose fixture setup still neutralises the plugin/worker seams): the
    recorder it installs is replaced, because these tests need the WORKTREE
    argument — the one thing the recorder drops.
    """
    from ouroboros import preflight_runner

    seen: dict[str, object] = {}

    def _spy(agent_python, worktree, temp_root, args, timeout):
        wt = pathlib.Path(worktree)
        for rel in rel_paths:
            target = wt / rel
            seen[rel] = target.read_text(encoding="utf-8") if target.is_file() else None
        return (0, "", "")

    monkeypatch.setattr(preflight_runner, "_execute_pytest_pass", _spy)
    return seen


def test_a_mixed_unmerged_index_drops_neither_staged_nor_conflicted_changes(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """The SILENT failure mode, worse than the rc=128 one: with an ordinary hunk
    in each diff stream (an auto-merged staged file, an unstaged edit) alongside
    the conflict, `git apply` exits 0 and just DROPS the `--cc` hunk. The
    candidate then carried the ordinary changes but NOT the resolution — a
    chimera tree nobody has, whose green or red verdict is equally meaningless.
    On the unfixed base this test fails on the conflict-file assertion."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
        "conflict.txt": "base\n",
        "auto.txt": "base auto\n",
        "notes.txt": "base notes\n",
    })
    _start_conflicted_merge(
        repo,
        incoming={"conflict.txt": "incoming\n", "auto.txt": "incoming auto\n"},
        ours={"conflict.txt": "ours\n"},
    )
    # Resolve the conflict and touch an unrelated tracked file — both WITHOUT
    # `git add`, exactly how a resolver's tree looks mid-work.
    (repo / "conflict.txt").write_text("resolved\n", encoding="utf-8")
    (repo / "notes.txt").write_text("edited notes\n", encoding="utf-8")

    stub_passes([])
    seen = _spy_on_candidate(monkeypatch, ["conflict.txt", "auto.txt", "notes.txt"])

    assert run_hermetic_pytest(repo, timeout=120) is None
    assert seen["auto.txt"] == "incoming auto\n", "staged auto-merged change lost"
    assert seen["notes.txt"] == "edited notes\n", "unstaged ordinary change lost"
    assert seen["conflict.txt"] == "resolved\n", (
        "the conflicted file's resolution was silently dropped — the candidate "
        f"is a chimera: {seen!r}"
    )


def test_an_unmerged_resolution_by_deletion_is_absent_from_the_candidate(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """Deleting the conflicted file (plain `rm`, no `git rm`) is a legitimate
    resolution. `git diff --binary HEAD` renders it as an ordinary deletion
    hunk, so the candidate must NOT carry the file — a candidate that resurrects
    it from HEAD would test a tree the resolver explicitly deleted from."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
        "conflict.txt": "base\n",
    })
    _start_conflicted_merge(
        repo, incoming={"conflict.txt": "incoming\n"}, ours={"conflict.txt": "ours\n"}
    )
    (repo / "conflict.txt").unlink()  # resolution by deletion, no `git rm`

    stub_passes([])
    seen = _spy_on_candidate(monkeypatch, ["conflict.txt"])

    assert run_hermetic_pytest(repo, timeout=120) is None
    assert seen["conflict.txt"] is None, (
        f"a file deleted as the conflict resolution reappeared in the candidate: {seen!r}"
    )



def _capture_world(folder: pathlib.Path) -> None:
    """The capture world: one commit carrying every file a scenario below changes, and a branch that conflicts."""
    _git(folder, "init")
    _git(folder, "checkout", "-b", "ouroboros")
    _git(folder, "config", "core.autocrlf", "false")  # an operator autocrlf would rewrite the very bytes under test
    (folder / "pytest.ini").write_text(_FIXTURE_PYTEST_INI, encoding="utf-8")
    (folder / "tests").mkdir()
    (folder / "tests" / "test_plain.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    for rel, data in {"crlf.txt": b"one\n", "latin.txt": b"plain\n", "tool.sh": b"#!/bin/sh\necho hi\n",
                      "blob.bin": b"\x00\x01\x02", "victim.txt": b"victim base\n", "zero.txt": b"a\nb\nc\nd\n",
                      "conflict.txt": b"base\n"}.items():
        (folder / rel).write_bytes(data)
    _commit_all(folder)
    _git(folder, "checkout", "-b", "incoming")
    (folder / "conflict.txt").write_bytes(b"incoming\n")
    _commit_all(folder)
    _git(folder, "checkout", "ouroboros")
    (folder / "conflict.txt").write_bytes(b"ours\n")
    _commit_all(folder)


def test_the_candidate_is_the_live_worktree_byte_for_byte(subtests, tmp_path, two_pass_env, stub_passes, monkeypatch):
    """The one-diff capture (`_assemble_live_source`: `git diff --binary … HEAD`, `_apply_diff`, `_copy_untracked`)
    hands the passes exactly the live worktree, whatever shape each change has. One real repository in the middle
    of a conflicted merge carries every shape at once: an unmerged path resolved in the worktree without `git add`
    (git renders it as a `--cc` hunk the old staged/unstaged pair could not replay), CRLF line endings (a text-mode
    hop translates them; on Windows `core.autocrlf=true` is the default), a staged binary change (only `--binary`
    can carry it), a chmod-only change, NUL-free non-UTF-8 content (it travels on plain diff lines, where a decode
    with errors="replace" once substituted it silently), an untracked file with a non-UTF-8 name, a staged delete
    with the same name recreated untracked, and a `diff.context=0` config whose zero-context hunks `git apply`
    rejects without `--unidiff-zero`. Each shape is a subtest on the bytes the pass sees."""
    from ouroboros import preflight_runner
    from ouroboros.preflight_runner import run_hermetic_pytest
    from tests._worlds import clone_repository, world

    repo = clone_repository(world("preflight-capture", _capture_world), tmp_path / "repo")
    merge = subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "merge", "incoming"],
                           cwd=str(repo), capture_output=True, text=True)
    assert merge.returncode != 0, f"fixture precondition: the merge must conflict:\n{merge.stdout}{merge.stderr}"
    assert subprocess.run(["git", "ls-files", "-u"], cwd=str(repo), capture_output=True, text=True,
                          check=True).stdout.strip(), "fixture precondition: no unmerged index entries"
    expected = {
        "conflict.txt": b"resolved\n",
        "crlf.txt": b"one\r\ntwo\r\n",
        "latin.txt": b"plain\ncaf\xe9 au lait\n",
        "zero.txt": b"a\nb\nEDITED\nd\n",
        "blob.bin": b"\x00\xff\xfe\x00",
        "victim.txt": b"reborn\n",
    }
    for rel in ("conflict.txt", "crlf.txt", "latin.txt", "zero.txt", "blob.bin"):
        (repo / rel).write_bytes(expected[rel])
    _git(repo, "add", "blob.bin")
    _git(repo, "rm", "-q", "victim.txt")
    (repo / "victim.txt").write_bytes(expected["victim.txt"])  # untracked now
    _git(repo, "config", "diff.context", "0")
    filemode = subprocess.run(["git", "config", "--get", "core.filemode"], cwd=str(repo), capture_output=True,
                              text=True).stdout.strip().lower() == "true"
    if filemode:
        os.chmod(repo / "tool.sh", 0o755)
    raw_name = None
    if os.name == "posix":
        try:
            with open(os.path.join(os.fsencode(str(repo)), b"fixture_\xff.dat"), "wb") as handle:
                handle.write(b"untracked payload\n")
            raw_name = os.fsdecode(b"fixture_\xff.dat")
            expected[raw_name] = b"untracked payload\n"
        except (OSError, UnicodeError):  # APFS and friends enforce UTF-8 names
            raw_name = None

    stub_passes([])  # neutralises the plugin and worker seams; the spy below replaces the recorder
    seen: dict = {}

    def _spy(agent_python, worktree, temp_root, args, timeout):
        candidate = pathlib.Path(worktree)
        for rel in expected:
            seen[rel] = (candidate / rel).read_bytes() if (candidate / rel).is_file() else None
        seen["tool.sh mode"] = (candidate / "tool.sh").stat().st_mode & 0o111
        return (0, "", "")

    monkeypatch.setattr(preflight_runner, "_execute_pytest_pass", _spy)
    assert run_hermetic_pytest(repo, timeout=120) is None
    for rel, data in expected.items():
        with subtests.test(path=rel):
            assert seen[rel] == data, f"the candidate's {rel} is not the live worktree's"
    with subtests.test(path="tool.sh mode"):
        if not filemode:
            pytest.skip("this filesystem does not track the executable bit")
        assert seen["tool.sh mode"], "the executable bit never reached the candidate"
    with subtests.test(path="non-UTF-8 name"):
        if raw_name is None:
            pytest.skip("byte filenames are a POSIX property this filesystem does not have")
        assert seen[raw_name] == b"untracked payload\n"


def test_a_failed_capture_is_a_named_hard_block_not_a_test_failure(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """When the one-diff capture itself fails, the verdict must say so in the
    gate's named-hard-block vocabulary — PREFLIGHT_CANDIDATE_ASSEMBLY, with a
    remediation that owns the failure itself and does NOT blame the merge in
    progress (an unmerged index is a supported source state for this capture,
    per the function's own docstring) — and no pass may run, because there is
    no candidate worth running it against. A bare "hermetic preflight failed"
    here reads as an infrastructure flake and invites a retry that cannot
    succeed. The interception below pins the EXACT capture argv, the whole
    config-pinning tail included (`--no-ext-diff --no-textconv --no-color
    --src-prefix=a/ --dst-prefix=b/`): dropping any of those flags re-opens
    the door to an operator git config — a diff driver, textconv filter,
    colour escapes, or diff.noprefix/srcPrefix — that reshapes the payload
    into something `git apply` cannot re-apply."""
    from ouroboros import preflight_runner
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
        "conflict.txt": "base\n",
    })
    _start_conflicted_merge(
        repo, incoming={"conflict.txt": "incoming\n"}, ours={"conflict.txt": "ours\n"}
    )

    events = stub_passes([])
    real_run_git = preflight_runner._run_git
    capture_argv = [
        "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
        "--src-prefix=a/", "--dst-prefix=b/", "HEAD",
    ]

    def _broken_capture(repo_dir, args, **kwargs):
        if list(args) == capture_argv:
            return subprocess.CompletedProcess(
                ["git", *args], 1, "", "synthetic capture failure"
            )
        return real_run_git(repo_dir, args, **kwargs)

    monkeypatch.setattr(preflight_runner, "_run_git", _broken_capture)

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None
    assert "PREFLIGHT_CANDIDATE_ASSEMBLY" in result, result
    assert "hard block" in result, result
    assert "is not a test failure" in result, result
    assert "synthetic capture failure" in result, result
    # The remediation must not send the operator off to "finish the merge":
    # an unmerged index is a state this capture supports, so the block means
    # the capture/apply ITSELF failed and the text says exactly that.
    assert "supported source state" in result, result
    assert "mid-merge" not in result, result
    assert [event[0] for event in events].count("pass") == 0, (
        "a pass ran against a candidate whose capture failed"
    )


@pytest.mark.parametrize(
    "failure_mode, misread",
    [
        pytest.param(
            "capture_timeout", "pytest timed out",
            id="git-diff-timeout-is-not-a-pytest-timeout",
        ),
        pytest.param(
            "untracked_permission", "hermetic preflight failed",
            id="untracked-copy-permission-error-is-not-a-generic-failure",
        ),
    ],
)
def test_a_raised_assembly_exception_is_owned_by_the_assembly_block(
    tmp_path, two_pass_env, stub_passes, monkeypatch, failure_mode, misread
):
    """The assembly block must own RAISED exceptions, not only the rc!=0 path
    the failed-capture test above pins. `_run_git` raises
    subprocess.TimeoutExpired when the diff capture outruns its budget, and
    `_copy_untracked` raises OSErrors (PermissionError, FileNotFoundError) from
    the filesystem copy. On the unfixed base the block caught RuntimeError
    alone, so these flew past it into the OUTER handlers and were misread as a
    pytest timeout ("pytest timed out after N seconds") or a generic "hermetic
    preflight failed" — retryable-looking verdicts for a candidate that was
    never assembled. Both cases raise REAL exceptions through the real code
    path; neither returns a CompletedProcess(rc=1)."""
    from ouroboros import preflight_runner
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
    })
    events = stub_passes([])

    if failure_mode == "capture_timeout":
        real_run_git = preflight_runner._run_git
        capture_argv = [
            "diff", "--binary", "--no-ext-diff", "--no-textconv", "--no-color",
            "--src-prefix=a/", "--dst-prefix=b/", "HEAD",
        ]

        def _timing_out_capture(repo_dir, args, **kwargs):
            if list(args) == capture_argv:
                raise subprocess.TimeoutExpired(cmd=["git", *args], timeout=30)
            return real_run_git(repo_dir, args, **kwargs)

        monkeypatch.setattr(preflight_runner, "_run_git", _timing_out_capture)
    else:

        def _denied_copy(repo_dir, worktree):
            raise PermissionError(13, "Permission denied", str(worktree))

        monkeypatch.setattr(preflight_runner, "_copy_untracked", _denied_copy)

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None
    assert "PREFLIGHT_CANDIDATE_ASSEMBLY" in result, result
    assert "hard block" in result, result
    assert "is not a test failure" in result, result
    assert "supported source state" in result, result
    assert misread not in result, result
    assert [event[0] for event in events].count("pass") == 0, (
        "a pass ran against a candidate whose assembly raised"
    )


def test_a_timed_out_gate_command_is_named_as_the_gate_failing_not_as_a_test(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """A command of the gate's own that outruns its budget reaches the author as the gate
    not completing, with that command's program, first sub-command and budget named and
    never its arguments (the gate's private checkout path among them); no pass ran, so no
    test result is claimed."""
    from ouroboros import preflight_runner
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    events = stub_passes([])
    private = str(tmp_path / "gate-private" / "worktree")
    from ouroboros import preflight_inventory
    recorded = []
    monkeypatch.setattr(preflight_inventory, "record_failed_attempt", lambda *args: recorded.append(dict(args[-1])))
    for command in (["git", "worktree", "prune"],
                    ["git", "-c", "core.autocrlf=false", "worktree", "add", "--detach", private, "HEAD"]):
        def _stuck(*_args, command=command, **_kwargs):
            raise subprocess.TimeoutExpired(cmd=command, timeout=30)

        monkeypatch.setattr(preflight_runner, "run_node_tests", _stuck)
        result = run_hermetic_pytest(repo, timeout=120)

        assert result and "the gate could not complete: `git worktree` timed out after 30 seconds" in result
        assert "the gate's own command, not a test" in result and private not in result and "--detach" not in result
    assert "gate_command_timeout" in [evidence.get("block_cause") for evidence in recorded]
    assert [event[0] for event in events].count("pass") == 0


def test_a_staged_change_reverted_in_the_worktree_lands_as_head_content(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """Merged-path regression for the one-diff capture: a change that is staged
    but reverted in the worktree must land as HEAD content. Both schemes model
    the WORKTREE, not the index — the old pair replayed stage(A→B) then
    unstage(B→A) and netted out, the one-diff capture simply emits no hunk —
    so this pins that dropping the two-step replay did not silently start
    honouring the index's intermediate bookkeeping."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
        "reverted.txt": "base\n",
    })
    (repo / "reverted.txt").write_text("changed\n", encoding="utf-8")
    _git(repo, "add", "reverted.txt")
    (repo / "reverted.txt").write_text("base\n", encoding="utf-8")  # back to HEAD

    stub_passes([])
    seen = _spy_on_candidate(monkeypatch, ["reverted.txt"])

    assert run_hermetic_pytest(repo, timeout=120) is None
    assert seen["reverted.txt"] == "base\n", (
        f"candidate honoured the staged intermediate, not the worktree: {seen!r}"
    )


def test_disposable_index_matches_source_while_files_match_live_worktree(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """Tests see both projections: live bytes on disk and staged bytes in Git."""
    from ouroboros import preflight_runner
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
        "dual.txt": "head\n",
    })
    (repo / "dual.txt").write_text("staged\n", encoding="utf-8")
    _git(repo, "add", "dual.txt")
    (repo / "dual.txt").write_text("live\n", encoding="utf-8")

    stub_passes([])
    seen: dict[str, str] = {}

    def _spy(agent_python, worktree, temp_root, args, timeout):
        candidate = pathlib.Path(worktree)
        seen["live"] = (candidate / "dual.txt").read_text(encoding="utf-8")
        seen["staged"] = subprocess.run(
            ["git", "show", ":dual.txt"], cwd=candidate, check=True,
            capture_output=True, text=True,
        ).stdout
        seen["tree"] = subprocess.run(
            ["git", "write-tree"], cwd=candidate, check=True,
            capture_output=True, text=True,
        ).stdout.strip()
        return (0, "", "")

    monkeypatch.setattr(preflight_runner, "_execute_pytest_pass", _spy)

    source_tree = subprocess.run(
        ["git", "write-tree"], cwd=repo, check=True, capture_output=True, text=True
    ).stdout.strip()
    assert run_hermetic_pytest(repo, timeout=120) is None
    assert seen == {"live": "live\n", "staged": "staged\n", "tree": source_tree}


def test_non_unmerged_source_write_tree_failure_is_a_hard_block(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    from ouroboros import preflight_runner
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    events = stub_passes([])
    real_run_git = preflight_runner._run_git

    def _broken_write_tree(repo_dir, args, **kwargs):
        if pathlib.Path(repo_dir).resolve() == repo.resolve() and list(args) == ["write-tree"]:
            return subprocess.CompletedProcess(
                ["git", *args], 128, "", "synthetic index corruption"
            )
        return real_run_git(repo_dir, args, **kwargs)

    monkeypatch.setattr(preflight_runner, "_run_git", _broken_write_tree)

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None and "PREFLIGHT_SOURCE_INDEX" in result
    assert "synthetic index corruption" in result
    assert [event[0] for event in events].count("pass") == 0


def test_a_staged_add_removed_from_the_worktree_is_absent_from_the_candidate(
    tmp_path, two_pass_env, stub_passes, monkeypatch
):
    """A file `git add`ed and then deleted from the worktree exists only in the
    index. The worktree-vs-HEAD capture emits no hunk for it (absent on both
    sides) and the untracked copy cannot see it (it is IN the index, so
    `ls-files --others` skips it) — the candidate must not resurrect it. The
    old pair reached the same absence the long way round: staged add, then
    unstaged delete."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(tmp_path, {
        "tests/test_plain.py": "def test_ok():\n    assert True\n",
    })
    (repo / "ghost.txt").write_text("ghost\n", encoding="utf-8")
    _git(repo, "add", "ghost.txt")
    (repo / "ghost.txt").unlink()

    stub_passes([])
    seen = _spy_on_candidate(monkeypatch, ["ghost.txt"])

    assert run_hermetic_pytest(repo, timeout=120) is None
    assert seen["ghost.txt"] is None, (
        f"an index-only file was resurrected in the candidate: {seen!r}"
    )


def test_a_failing_post_commit_gate_stops_publication(monkeypatch):
    """A hard block the MANAGED commit path converts to a warning is not a block.

    `_post_commit_result` must return the failure (not just store it in the
    warning ref) so the managed gate can act on it. For a managed-update merge
    the gate's verdict is read BEFORE the tag and the push — an auto-created
    version tag on an unverified merge is immutable and would strand the
    corrected commit. Ordinary commits deliberately keep the warning-only
    contract (their own commit stays preserved for inspection).
    """
    from ouroboros.tools import git as git_module

    monkeypatch.setattr(git_module, "_log_test_failure", lambda *a, **k: None)
    # Module-global counter the function rebinds; monkeypatch restores it so this
    # pin cannot shift another test's consecutive-failure state.
    monkeypatch.setattr(git_module, "_consecutive_test_failures", 0)
    monkeypatch.setattr(
        git_module, "_git_commit_with_tests",
        lambda ctx, force=False: "⚠️ TESTS_FAILED: Post-commit verification failed.\nPREFLIGHT_PLUGIN_MISSING",
    )

    warning_ref = [""]
    blocking = git_module._post_commit_result(object(), "msg", False, warning_ref)

    assert blocking, "the post-commit gate's failure never left the function"
    assert "PREFLIGHT_PLUGIN_MISSING" in blocking, blocking
    assert not blocking.startswith("OK"), "a red gate produced an OK-prefixed result"
    assert "TESTS_FAILED" in warning_ref[0], "the operator-visible warning was dropped"

    # The control: a green gate returns None, so the ordinary path still pushes.
    monkeypatch.setattr(git_module, "_git_commit_with_tests", lambda ctx, force=False: None)
    assert git_module._post_commit_result(object(), "msg", False, [""]) is None
    # ...and a skipped gate is not a failed one — EXCEPT under force, which the
    # managed gate uses so neither skip_tests nor the env toggle can wave a
    # managed merge through untested.
    assert git_module._post_commit_result(object(), "msg", True, [""]) is None

    # The managed gate must act BEFORE anything publishes, and "publishes"
    # starts at the TAG, not at the push. Pinned in source because driving the
    # whole commit path here would assert on mock scaffolding instead of the
    # ordering that matters.
    import ast

    src = inspect.getsource(git_module._repo_commit_push)
    assert "gate_failure = _managed_post_commit_tests_gate(" in src
    tree = ast.parse(src)
    guard = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                 and isinstance(node.test, ast.Name) and node.test.id == "gate_failure")
    assert isinstance(guard.body[0], ast.Return) and guard.body[0].value.id == "gate_failure"
    effects = {"_auto_tag_on_version_bump": [], "_auto_push_after_review": [], "_auto_push": [],
               "_finish_managed_commit": []}
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name):
            continue
        target = node.func.id
        if target == "run_operation" and len(node.args) > 1 and isinstance(node.args[1], ast.Name):
            target = node.args[1].id  # Pause now gates tagging through the real wrapper.
        if target in effects:
            effects[target].append(node.lineno)
    assert {name: len(lines) for name, lines in effects.items()} == {
        "_auto_tag_on_version_bump": 1, "_auto_push_after_review": 2, "_auto_push": 0,
        "_finish_managed_commit": 1}
    assert all(guard.lineno < line for lines in effects.values() for line in lines), effects
    finish = ast.parse(inspect.getsource(git_module._finish_managed_commit))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "run_operation" and len(node.args) > 1
               and isinstance(node.args[1], ast.Name) and node.args[1].id == "managed_assisted_postcommit"
               for node in ast.walk(finish)), "the shared managed tail must gate smoke admission"
    push = ast.parse(inspect.getsource(git_module._auto_push_after_review))
    assert any(isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
               and node.func.id == "run_operation" and len(node.args) > 1
               and isinstance(node.args[1], ast.Name) and node.args[1].id == "_auto_push"
               for node in ast.walk(push)), "the guarded wrapper must still gate the actual push"
    # ...and the helper records the terminal failed attempt rather than dropping it.
    helper = inspect.getsource(git_module._managed_post_commit_tests_gate)
    assert 'block_reason="post_commit_tests_failed"' in helper


def test_the_post_commit_gate_record_carries_the_same_review_metadata_as_its_siblings(monkeypatch):
    """A terminal ledger record that drops the review metadata loses the forensics.

    Every OTHER failure record on the commit path carries which triad models ran,
    which scope model ran, their raw results and any degradation reasons — that is
    how an operator reconstructs, after the fact, whether a block came from a real
    verdict or from a degraded review. The post-commit gate is the NEWEST terminal
    outcome and the one least is known about, so a thinner record here is exactly
    the wrong place to economise.
    """
    from ouroboros.tools import git as git_module

    recorded = {}
    monkeypatch.setattr(git_module, "_post_commit_result", lambda *a, **k: "⚠️ TESTS_FAILED: red")
    monkeypatch.setattr(
        git_module, "_managed_commit_gate_failure", lambda reason, message: message,
    )
    monkeypatch.setattr(
        git_module, "_record_commit_attempt",
        lambda ctx, message, status, **kwargs: recorded.update(status=status, **kwargs),
    )

    class _Ctx:
        _last_triad_models = ["m1", "m2"]
        _last_scope_model = "scope-model"
        _last_triad_raw_results = [{"verdict": "approve"}]
        _last_scope_raw_result = {"in_scope": True}
        _review_degraded_reasons = ["one model timed out"]

    assert git_module._managed_post_commit_tests_gate(
        _Ctx(), "msg", time.time(), False, ["⚠️ TESTS_FAILED: red"],
        {"phase": "committing_assisted"},
        fingerprints=({"fingerprint": "pre-abc"}, {"fingerprint": "post-def"}),
    )

    assert recorded.get("status") == "failed"
    assert recorded.get("triad_models") == ["m1", "m2"]
    assert recorded.get("scope_model") == "scope-model"
    assert recorded.get("triad_raw_results") == [{"verdict": "approve"}]
    assert recorded.get("scope_raw_result") == {"in_scope": True}
    assert recorded.get("degraded_reasons") == ["one model timed out"]
    # The fingerprint columns too, and `matched` rather than pending: the gate is only
    # reached once the binding check has tied the created commit to `post_fingerprint`,
    # so the ledger can name WHICH reviewed revision the gate rejected. Leaving these
    # empty for this class alone is the same forensics hole as dropping the triad data.
    assert recorded.get("pre_review_fingerprint") == "pre-abc"
    assert recorded.get("post_review_fingerprint") == "post-def"
    assert recorded.get("fingerprint_status") == "matched"
    # ...and a ctx that carries none of it still records, rather than raising on a
    # missing attribute and losing the whole entry.
    recorded.clear()
    assert git_module._managed_post_commit_tests_gate(
        object(), "msg", time.time(), False, [""], {"phase": "committing_assisted"},
    )
    assert recorded.get("status") == "failed"
    assert recorded.get("pre_review_fingerprint") == ""


def test_a_red_gate_on_a_managed_update_rolls_the_merge_back(monkeypatch):
    """A managed update whose merge fails the gate must not be left mid-transaction.

    The assisted update writes its transaction as `committing_assisted` BEFORE the
    2-parent merge commit, and that phase means one thing to boot recovery: "the
    process died while committing". Returning the gate block on its own left HEAD
    advanced onto the rejected merge, MERGE_HEAD gone, and the tx sitting in that
    phase — so the next boot promoted it to `pending_boot_smoke` and could finalize
    a merge the gate had just refused, without ever rerunning that gate. (An
    immediate retry fared no better: managed precommit verification fails against
    an already-advanced HEAD.)

    The existing failed-update path is the correct terminal state, so the seam
    routes into it: the rejected merge is preserved on a `failed-update-*` branch,
    the tree resets to `pre_update_sha`, and the marker is CLEARED so nothing can
    promote it later.

    A rollback can itself FAIL, though — no `pre_update_sha` in the marker, a
    `checkout -B` that will not run — and clearing the marker is the very thing it
    does last. So a failed rollback leaves the phase it was called to escape, and the
    danger comes straight back. The tx is therefore re-phased to a terminal
    `gate_blocked` that no recovery path advances.

    The gate is not the only return that reaches this state: BOTH review-binding
    mismatches abandon the commit after the same `committing_assisted` write, so all
    three route through the same helper.
    """
    import types

    from ouroboros.tools import git as git_module

    calls, blocked = [], []

    def _rollback(reason):
        calls.append(reason)
        return True, "reset to pre_update_sha"

    fake = types.ModuleType("supervisor.update_merge")
    fake.rollback_managed_update = _rollback
    fake.mark_update_tx_gate_blocked = (
        lambda reason, detail="": blocked.append(reason) or True
    )
    monkeypatch.setitem(sys.modules, "supervisor.update_merge", fake)

    annotated = git_module._managed_commit_gate_failure(
        "assisted_post_commit_tests_failed", "⚠️ TESTS_FAILED: red",
    )

    assert calls == ["assisted_post_commit_tests_failed"], (
        "the update transaction was abandoned in committing_assisted"
    )
    assert "TESTS_FAILED" in annotated, "the rollback swallowed the gate's own verdict"
    assert "rolled back" in annotated, annotated
    assert not blocked, (
        "a SUCCESSFUL rollback already cleared the marker; rewriting one back is how "
        "a finished transaction reappears on the next boot"
    )

    # A rollback that returns False never got as far as clearing the marker, so the
    # phase it was called to escape is still on disk. Re-phase it, or the next boot
    # resumes the merge this gate just refused.
    calls.clear()
    fake.rollback_managed_update = lambda reason: (False, "no pre_update_sha in tx marker")
    annotated = git_module._managed_commit_gate_failure(
        "assisted_post_commit_tests_failed", "⚠️ TESTS_FAILED: red",
    )
    assert blocked == ["assisted_post_commit_tests_failed"], (
        "a failed rollback left the tx in its pre-gate phase, which boot recovery "
        "reads as an interrupted commit"
    )
    assert "MANAGED_UPDATE_GATE_BLOCKED" in annotated, annotated
    assert "marked gate_blocked" in annotated, (
        f"the operator is not told the tx was pinned shut: {annotated}"
    )

    # A rollback that RAISES is no different from one that returns False, and the
    # PERSISTED state is the assertion that matters: `rollback_managed_update` runs
    # several git commands before it clears the marker, so a raise halfway through
    # leaves the same pre-gate phase on disk. The re-phase must run independently
    # of the rollback's own error handling.
    def _explode(reason):
        raise RuntimeError("no pre_update_sha recorded")

    blocked.clear()
    fake.rollback_managed_update = _explode
    annotated = git_module._managed_commit_gate_failure(
        "assisted_post_commit_tests_failed", "⚠️ TESTS_FAILED: red",
    )
    assert blocked == ["assisted_post_commit_tests_failed"], (
        "a RAISED rollback left the tx in its pre-gate phase; the exception path "
        "must attempt the terminal re-phase independently of the rollback"
    )
    assert "MANAGED_UPDATE_GATE_BLOCKED" in annotated, annotated
    assert "TESTS_FAILED" in annotated

    # And when the re-phase ITSELF cannot be written, the message must stop claiming
    # the transaction is pinned. Telling an operator a dangerous marker is terminal
    # when it is not is worse than the failure it is reporting: it is the one line
    # that would have sent them to clear it before the next boot.
    def _explode_mark(reason, detail=""):
        raise OSError("update tx marker is not writable")

    fake.mark_update_tx_gate_blocked = _explode_mark
    annotated = git_module._managed_commit_gate_failure(
        "assisted_post_commit_tests_failed", "⚠️ TESTS_FAILED: red",
    )
    assert "MANAGED_UPDATE_ROLLBACK_FAILED" in annotated, annotated
    assert "could NOT be re-phased" in annotated, (
        f"an unpinned tx is still reported as pinned shut: {annotated}"
    )

    # And the seams that reach it: the managed test gate and BOTH review-binding
    # mismatches route through the shared managed-failure helpers rather than
    # returning bare and abandoning the commit mid-transaction.
    src = inspect.getsource(git_module._repo_commit_push)
    for call in (
        'binding_kind="commit"',
        'binding_kind="tag"',
    ):
        assert call in src, (
            f"{call} is not routed through _review_binding_failure; that return "
            "abandons the commit in its pre-gate phase just as the red gate did"
        )
    assert src.count("return binding_msg\n") == 0, (
        "a binding mismatch still returns bare, leaving a managed tx parked in "
        "its pre-gate phase for boot recovery to resume"
    )
    gate_src = inspect.getsource(git_module._managed_post_commit_tests_gate)
    assert "_managed_commit_gate_failure(" in gate_src
    binding_src = inspect.getsource(git_module._review_binding_failure)
    assert "_managed_commit_gate_failure(" in binding_src


@pytest.mark.parametrize("rolled_back", [False, True])
def test_a_gate_blocked_update_tx_is_never_promoted_by_boot_recovery(monkeypatch, rolled_back):
    """A refused merge retries rollback, never assisted work or a successful-update finalizer.

    Exercise the dispatcher rather than its spelling: the boot rollback door
    may wrap failures, but it must still call the existing rollback owner.
    """
    from supervisor import update_merge

    tx = {"phase": update_merge.GATE_BLOCKED_PHASE, "attempt_id": "gate-test",
          "pre_update_sha": "a" * 40, "gate_blocked_reason": "tests_failed"}
    calls = []

    def rollback(reason, *, reopen_writer_admission):
        calls.append((reason, reopen_writer_admission))
        return rolled_back, "fixture rollback result"

    def forbidden(*_args, **_kwargs):
        pytest.fail("boot must not resume or promote a gate-refused merge")

    monkeypatch.setattr(update_merge, "read_update_tx_strict", lambda: ("valid", dict(tx)))
    monkeypatch.setattr(update_merge._checkout, "boot_checkout_refusal", lambda _repo: "")
    monkeypatch.setattr(update_merge, "rollback_managed_update", rollback)
    monkeypatch.setattr(update_merge, "_recover_assisted_on_boot", forbidden)
    monkeypatch.setattr(update_merge, "_finalize_pending_boot_smoke", forbidden)
    result = update_merge._finalize_managed_update_locked(True)
    assert calls == [("tests_failed", False)], "boot must retry the rollback owner"
    assert result["finalized"] is False, "boot must not finalize the refused update"
    assert result["rolled_back"] is rolled_back
    assert result["msg"] == "fixture rollback result"
    assert result.get("observed", {}).get("outcome") != "applied"


def test_an_unborn_head_is_proven_absent_not_unreadable(
    tmp_path, two_pass_env, stub_passes
):
    from ouroboros.preflight_runner import run_hermetic_pytest

    events = stub_passes([])
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "checkout", "-b", "ouroboros")

    assert run_hermetic_pytest(repo, timeout=120) is None
    assert [event[0] for event in events].count("pass") == 0


def test_a_broken_head_ref_does_not_masquerade_as_unborn(
    tmp_path, two_pass_env, stub_passes
):
    """A quiet rev-parse rc=1 is ambiguous until symbolic HEAD is readable."""
    from ouroboros.preflight_runner import PRE_COMMIT_PHASE, run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    _git(repo, "rm", "-r", "--quiet", "tests")
    (repo / ".git" / "refs" / "heads" / "ouroboros").write_text(
        "not-an-object-id\n", encoding="utf-8"
    )

    result = run_hermetic_pytest(repo, timeout=120, phase=PRE_COMMIT_PHASE)
    assert result is not None
    assert "PREFLIGHT_TESTS_BASELINE_UNREADABLE" in result
    assert [event[0] for event in events].count("pass") == 0


def test_a_repository_that_never_had_tests_is_still_out_of_scope(tmp_path, two_pass_env, stub_passes):
    """...and the control: the block keys on the committed history carrying a
    suite, not on the working tree lacking one, so a repo with no test suite at
    all is untouched. (A single-commit repo also has no `HEAD~1`, so the
    post-commit baseline must degrade to False rather than to an error.)"""
    from ouroboros.preflight_runner import run_hermetic_pytest

    events = stub_passes([])
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "checkout", "-b", "ouroboros")
    (repo / "value.py").write_text("FLAG = True\n", encoding="utf-8")
    _commit_all(repo)

    assert run_hermetic_pytest(repo, timeout=120) is None
    assert [event[0] for event in events].count("pass") == 0


def test_the_post_commit_baseline_reaches_back_exactly_one_commit(tmp_path, two_pass_env, stub_passes):
    """The `HEAD~1` consult is what makes the block reachable from the POST-commit
    gate, and it must not become a permanent one. Only the IMMEDIATELY preceding
    commit counts: one commit after a deliberate removal, neither `HEAD` nor
    `HEAD~1` carries a suite and the repository is out of scope again — otherwise
    a project that genuinely dropped its tests could never commit anything."""
    from ouroboros.preflight_runner import _head_tracks_tests, run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    _git(repo, "rm", "-r", "--quiet", "tests")
    _commit_all(repo)
    assert _head_tracks_tests(repo), "the deletion commit itself must still be in scope"

    (repo / "value.py").write_text("FLAG = True\n", encoding="utf-8")
    _commit_all(repo)

    assert not _head_tracks_tests(repo), "the baseline reached back more than one commit"
    assert run_hermetic_pytest(repo, timeout=120) is None
    assert [event[0] for event in events].count("pass") == 0


def test_an_unreadable_baseline_tree_hard_blocks_instead_of_reading_as_no_tests(
    tmp_path, two_pass_env, stub_passes
):
    """`ls-tree` returning nonzero is not on its own evidence a ref is absent:
    git fails that way too when the ref resolves fine but its tree cannot be
    read (a corrupt or missing object, a permissions/IO error). Reading that
    failure as "this ref never tracked tests" lets a candidate that deletes
    tests/ sail through the hard block below merely because git could not
    read a real, resolvable ref's tree. The corrupted ref here is HEAD~1,
    which legitimately carries the suite the deletion commit removed."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    tree_oid = subprocess.run(
        ["git", "rev-parse", "HEAD:tests"], cwd=str(repo),
        check=True, capture_output=True, text=True,
    ).stdout.strip()
    _git(repo, "rm", "-r", "--quiet", "tests")
    _commit_all(repo)

    _delete_loose_object(repo, tree_oid)

    result = run_hermetic_pytest(repo, timeout=120)
    assert result is not None, "an unreadable baseline ref must hard-block, not silently pass"
    assert "PREFLIGHT_TESTS_BASELINE_UNREADABLE" in result
    assert [event[0] for event in events].count("pass") == 0


def test_an_unreadable_head_commit_hard_blocks_the_pre_commit_baseline(
    tmp_path, two_pass_env, stub_passes
):
    from ouroboros.preflight_runner import PRE_COMMIT_PHASE, run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    head_oid = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _git(repo, "rm", "-r", "--quiet", "tests")
    _delete_loose_object(repo, head_oid)

    result = run_hermetic_pytest(repo, timeout=120, phase=PRE_COMMIT_PHASE)
    assert result is not None
    assert "PREFLIGHT_TESTS_BASELINE_UNREADABLE" in result
    assert [event[0] for event in events].count("pass") == 0


def test_an_unreadable_first_parent_hard_blocks_the_post_commit_baseline(
    tmp_path, two_pass_env, stub_passes
):
    from ouroboros.preflight_runner import run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    parent_oid = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=str(repo),
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    _git(repo, "rm", "-r", "--quiet", "tests")
    _commit_all(repo)
    _delete_loose_object(repo, parent_oid)

    result = run_hermetic_pytest(repo, timeout=120)
    assert result is not None
    assert "PREFLIGHT_TESTS_BASELINE_UNREADABLE" in result
    assert [event[0] for event in events].count("pass") == 0


def test_the_pre_commit_baseline_is_head_only_after_a_deliberate_removal(tmp_path, two_pass_env, stub_passes):
    """HEAD~1 belongs to the POST-commit phase and false-blocks the pre-commit one.

    The pre-commit review runs while the candidate is still a working-tree change,
    so HEAD alone already says whether this change deletes the suite. Consulting
    HEAD~1 there means that for the FIRST unrelated change staged after a
    deliberate test-removal commit, HEAD legitimately carries no suite while
    HEAD~1 still does — and an `any()` over both rejected that change as
    "removes the entire tests/ tree". The one-commit horizon does expire, but only
    once the NEXT commit exists, which is after the pre-commit gate has already
    refused to let it be made.
    """
    from ouroboros.preflight_runner import PRE_COMMIT_PHASE, _head_tracks_tests, run_hermetic_pytest

    events = stub_passes([])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})
    _git(repo, "rm", "-r", "--quiet", "tests")
    _commit_all(repo)

    # An unrelated next change, staged but NOT committed — the pre-commit phase.
    (repo / "value.py").write_text("FLAG = True\n", encoding="utf-8")
    _git(repo, "add", "value.py")

    assert _head_tracks_tests(repo), "control: the post-commit baseline still sees HEAD~1's suite"
    assert not _head_tracks_tests(repo, ("HEAD",)), "control: HEAD alone carries no suite"

    assert run_hermetic_pytest(repo, timeout=120, phase=PRE_COMMIT_PHASE) is None, (
        "the pre-commit review rejected an unrelated change for a deletion it did not make"
    )
    assert [event[0] for event in events].count("pass") == 0
    # The post-commit phase keeps the wider baseline: this IS the entry point the
    # HEAD~1 consult exists for, since by then the deletion is already in HEAD.
    assert run_hermetic_pytest(repo, timeout=120) is not None, (
        "the post-commit baseline lost its HEAD~1 consult"
    )


def test_a_timed_out_pass_reports_what_the_killed_child_had_already_flushed(tmp_path, two_pass_env, stub_passes):
    """A hang the per-test timeout cannot interrupt (blocked C code under SIGALRM)
    leaves no other evidence of WHICH test hung — and the post-kill
    `communicate` already collects that evidence. Discarding it left the operator
    with "the serial pass timed out" and nothing else."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    stub_passes([(None, "tests/test_a.py .\ntests/test_hangs_here.py ")])
    repo = _make_repo(tmp_path, {"tests/test_plain.py": "def test_ok():\n    assert True\n"})

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None
    assert "timed out" in result
    assert "test_hangs_here" in result, "the killed pass's own output was collected then thrown away"


def test_timeout_keeps_flushed_file_output_without_waiting_for_stdio_eof(tmp_path, monkeypatch):
    """Timeout still preserves the last test; file-backed output needs no pipe retry.

    Replaces the old communicate-timeout simulation. A real detached child that
    holds inherited stdio is covered by test_test_storage's direct-exit witness.
    """
    from ouroboros import preflight_runner as pr, process_containment

    order: list = []

    class _StuckProc:
        pid = 4242
        returncode = None
        stdout = None
        stderr = None

        def communicate(self, timeout=None):
            pytest.fail("stdio EOF must not be awaited")

        def poll(self):
            return 1

        def wait(self, timeout=None):
            order.append("wait")
            raise subprocess.TimeoutExpired("pytest", timeout)

    class _FakeContainer:
        token, peak_rss_bytes = "OURO_PROC_CONTAINER_fixture", 0

        def spawn(self, argv, **kwargs):
            order.append("spawn behind" if kwargs.get("background") else "spawn")  # the gate's tree runs behind the owner
            kwargs["stdout"].write(b"tests/test_a.py .\ntests/test_hangs_here.py ")
            return _StuckProc()

        def reap(self):
            order.append("reap")
            return ""

        def close(self):
            order.append("close")

    monkeypatch.setattr(process_containment, "ProcessContainer", lambda **options: _FakeContainer())
    monkeypatch.setattr(pr, "_terminate_preflight_tree", lambda proc, temp_root: order.append("terminate"))

    returncode, output, reap_error = pr._execute_pytest_pass(
        sys.executable, tmp_path, tmp_path, ["tests/"], 0.01
    )

    assert returncode is None, "a timed-out pass must report no exit code"
    assert reap_error == ""
    assert "test_hangs_here" in output, (
        "both collections timed out and the excerpt was thrown away with them"
    )
    assert order[:4] == ["spawn behind", "wait", "terminate", "reap"], (
        f"the container was not reaped before reading the logs: {order}"
    )


@pytest.mark.parametrize("max_output", [1, 200, 8000])
def test_timeout_excerpt_stays_inside_the_budget_and_keeps_the_tail(max_output):
    """The excerpt shares the caller's 8000-char limit with the message, and the
    caller re-truncates from the TAIL — so it must be bounded here, and it must
    keep the END of the output (progress output stops at the test that never
    finished), not the beginning.

    The bound is UNCONDITIONAL, matching `_diagnosis`: when the message alone
    already fills the budget the message is cut rather than returned whole. An
    earlier revision exempted that case, which made the documented invariant one
    with an exception — and `max_output` is a caller-declared limit, so the one
    thing it must never do is depend on which branch ran."""
    from ouroboros.preflight_runner import _with_timeout_excerpt

    message = "⚠️ PRE_PUSH_TEST_ERROR: pytest timed out after 30 seconds in the serial pass"
    output = ("noise line that is not the answer\n" * 400) + "tests/test_hangs_here.py "
    result = _with_timeout_excerpt(message, output, max_output)

    assert len(result) <= max_output, f"the excerpt overran the {max_output}-char budget"
    assert result.startswith(message) or result == message[:max_output], (
        "the excerpt displaced the message it explains"
    )
    if len(result) > len(message):
        assert result.rstrip().endswith("tests/test_hangs_here.py"), "kept the head instead of the tail"


def test_timeout_message_survives_an_empty_or_missing_excerpt():
    """A pass killed before it flushed anything has no excerpt, and appending an
    empty one would leave a dangling header promising output that never comes."""
    from ouroboros.preflight_runner import _with_timeout_excerpt

    message = "⚠️ PRE_PUSH_TEST_ERROR: pytest timed out"
    assert _with_timeout_excerpt(message, "", 8000) == message
    assert _with_timeout_excerpt(message, "   \n  ", 8000) == message


# ── Real two-pass execution ───────────────────────────────────────────
#
# Every test below spawns a REAL nested pytest, so it needs the parallel-pass
# plugins in `sys.executable`; see `requires_preflight_plugins` at the top of the
# file for why that is a marker and not eleven duplicate failures.


@requires_preflight_plugins
def test_hermetic_pytest_applies_candidate_diff_and_scrubs_live_env(tmp_path, monkeypatch, two_pass_env):
    """BOTH passes must see the candidate diff and the scrubbed env — a probe in
    only one lane would leave the other lane's wiring unproven."""
    import getpass

    from ouroboros.preflight_runner import run_hermetic_pytest

    # Model another run's stale pytest tree without touching the host temp area.
    ambient = tmp_path / "ambient"
    unrelated = ambient / f"pytest-of-{getpass.getuser()}" / "garbage-unrelated" / "keep.txt"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("another run", encoding="utf-8")
    for key in ("TMPDIR", "TEMP", "TMP", "PYTEST_DEBUG_TEMPROOT"):
        monkeypatch.setenv(key, str(ambient))

    # 20-space indent: `_make_repo` dedents the 16-space template around it, so
    # these land one level in, inside the probe function body.
    assertions = "\n".join(
        " " * 20 + line for line in [
            'assert value.FLAG is True',
            'assert extra_value.FLAG is True',
            'assert "OUROBOROS_MANAGED_BY_LAUNCHER" not in os.environ',
            'assert "OUROBOROS_SAFETY_MODE" not in os.environ',
            'assert "OUROBOROS_TASK_REVIEW_MODE" not in os.environ',
            'assert "OUROBOROS_FAKE_API_KEY" not in os.environ',
            'assert os.environ["OUROBOROS_DATA_DIR"].startswith(os.environ["OUROBOROS_TEST_TEMP_ROOT"])',
            'assert os.environ["OUROBOROS_SETTINGS_PATH"].startswith(os.environ["OUROBOROS_DATA_DIR"])',
            'assert os.environ["OUROBOROS_REPO_DIR"].startswith(os.environ["OUROBOROS_TEST_TEMP_ROOT"])',
            'assert pathlib.Path(os.environ["OUROBOROS_DATA_DIR"]).parent in tmp_path.parents',
        ]
    )
    repo = _make_repo(
        tmp_path,
        {
            "value.py": "FLAG = False\n",
            "tests/test_parallel_lane.py": f"""
                import os
                import pathlib
                import extra_value
                import value


                def test_candidate_diff_and_env_are_hermetic(tmp_path):
{assertions}
            """,
            "tests/test_serial_lane.py": f"""
                import os
                import pathlib

                import pytest

                import extra_value
                import value


                @pytest.mark.serial("exclusive")
                def test_candidate_diff_and_env_are_hermetic_in_serial_pass(tmp_path):
{assertions}
            """,
        },
    )
    # Candidate (uncommitted) changes: a tracked edit plus an untracked new file.
    (repo / "value.py").write_text("FLAG = True\n", encoding="utf-8")
    (repo / "extra_value.py").write_text("FLAG = True\n", encoding="utf-8")

    monkeypatch.setenv("OUROBOROS_MANAGED_BY_LAUNCHER", "1")
    monkeypatch.setenv("OUROBOROS_SAFETY_MODE", "light")
    monkeypatch.setenv("OUROBOROS_TASK_REVIEW_MODE", "off")
    monkeypatch.setenv("OUROBOROS_FAKE_API_KEY", "must-not-reach-tests")
    result = run_hermetic_pytest(repo, timeout=120)

    assert unrelated.read_text(encoding="utf-8") == "another run"
    assert result is None, result


@requires_preflight_plugins
def test_both_passes_execute_and_partition(tmp_path, two_pass_env):
    """One worktree, one env, two passes: the unmarked probe must run under an
    xdist worker and the serial probe must NOT — the lane partition IS the gate."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    marker_parallel = tmp_path / "ran_parallel.txt"
    marker_serial = tmp_path / "ran_serial.txt"
    repo = _make_repo(
        tmp_path,
        {
            "tests/test_parallel_probe.py": f"""
                import os


                def test_runs_in_the_parallel_pass():
                    assert os.environ.get("PYTEST_XDIST_WORKER"), "expected an xdist worker"
                    open(r'{marker_parallel}', "w").write(os.environ["PYTEST_XDIST_WORKER"])
            """,
            "tests/test_serial_probe.py": f"""
                import os

                import pytest


                @pytest.mark.serial("exclusive")
                def test_runs_in_the_serial_pass():
                    assert "PYTEST_XDIST_WORKER" not in os.environ, "serial test ran under xdist"
                    open(r'{marker_serial}', "w").write("serial")
            """,
        },
    )

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is None, result
    assert marker_parallel.exists(), "the parallel pass never ran its probe"
    assert marker_serial.exists(), "the serial pass never ran its probe"


@requires_preflight_plugins
def test_the_parallel_pass_really_starts_more_than_one_worker(tmp_path, two_pass_env):
    """A "parallel" pass on ONE worker exercises no concurrency, yet the argv
    still says `-n`, `PreflightPass.parallel` stays True and the green return is
    accepted as proof. `-n auto` resolves through PYTEST_XDIST_AUTO_NUM_WORKERS,
    which the operator environment can carry — `two_pass_env` pins it to "1",
    exactly the inherited downgrade the scrub must defeat — so this asserts the
    property behaviourally, from inside the candidate suite."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    workers_dir = tmp_path / "observed_workers"
    workers_dir.mkdir()
    # `--dist loadscope` distributes by MODULE, so one file is one work unit.
    # xdist's initial round-robin hands the first unit to each node, so four
    # units against the two-worker floor makes both nodes report.
    files = {}
    for index in range(4):
        files[f"tests/test_scope_{index}.py"] = f"""
            import os
            import pathlib


            def test_records_its_worker():
                # The operator's downgrade never arrived: the count is the one
                # the gate chose, and it is at least two.
                assert int(os.environ["PYTEST_XDIST_AUTO_NUM_WORKERS"]) >= 2
                worker = os.environ["PYTEST_XDIST_WORKER"]
                pathlib.Path(r'{workers_dir}', worker).write_text(worker)
        """
    repo = _make_repo(tmp_path, files)

    assert run_hermetic_pytest(repo, timeout=180) is None

    observed = sorted(path.name for path in workers_dir.iterdir())
    assert len(observed) >= 2, f"the parallel lane ran on a single worker: {observed}"


@requires_preflight_plugins
@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership containment")
def test_a_green_pass_cannot_leak_a_child_into_the_next_pass(tmp_path, two_pass_env):
    """Containment must be UNCONDITIONAL, not a timeout/crash path.

    `communicate()` returning only proves the pytest CONTROLLER exited. A test
    that spawned a child and did not wait for it leaves that child alive, and
    after the controller dies nothing can find it: the `pgrep -P` parent->child
    walk is gone with the ppid links. Such a child ran on into pass 2 and then
    past teardown onto the machine. The pass-owned container must reap it before
    returning control to the next pass.

    The child here calls `setsid()` (`start_new_session=True`), which is the
    HARDEST shape: it leaves the controller's process group, so the recorded pgid
    no longer names it, and it is the shape a daemonising child naturally takes.
    Only the container's environment membership token — which the kernel copied
    into the child at fork and which `setsid()`, orphaning and closed stdio all
    leave untouched — can still name it once the controller is gone.

    The probe returns IMMEDIATELY after spawning. An earlier revision recorded
    descendants from a 0.5s background poll and this test slept for two seconds
    so a sample would land while the ppid link still existed; that sleep was the
    test accommodating the defect, since a green pass that spawns and returns
    fast is precisely the leak. Membership is resolved from live kernel state at
    reap time, so no sampling has to happen at all.

    Pinned end to end: pass 1 is green, and pass 2 (a different pytest process
    entirely) observes the pid already dead."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    marker = tmp_path / "escapee.pid"
    repo = _make_repo(
        tmp_path,
        {
            # Stdio to DEVNULL so the child does NOT hold the inherited pipe open
            # — otherwise `communicate` blocks and this becomes the timeout case
            # that was already covered. The argv is deliberately path-free:
            # ownership must not depend on path text. `start_new_session=True`
            # puts it in its OWN session and process group, so the group handle the
            # container recorded at spawn does not cover it.
            "tests/test_leaks_a_child.py": f"""
                import pathlib
                import subprocess
                import sys


                def test_spawns_a_child_and_passes():
                    child = subprocess.Popen(
                        [sys.executable, "-c", "import time; time.sleep(180)"],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                    pathlib.Path(r'{marker}').write_text(str(child.pid))
                    # No sleep: the test returns at once, so the child is born,
                    # detached and orphaned with nothing observing it. That is the
                    # shape the containment must survive.
            """,
            "tests/test_checks_the_child_is_gone.py": f"""
                import os
                import pathlib
                import time

                import pytest


                @pytest.mark.serial("exclusive")
                def test_the_parallel_pass_left_nothing_running():
                    pid = int(pathlib.Path(r'{marker}').read_text().strip())
                    deadline = time.time() + 15
                    while time.time() < deadline:
                        try:
                            os.kill(pid, 0)
                        except OSError:
                            return
                        time.sleep(0.2)
                    raise AssertionError(
                        "pid %d from the parallel pass is still alive in the serial pass" % pid
                    )
            """,
        },
    )

    try:
        result = run_hermetic_pytest(repo, timeout=180)
        assert result is None, result
        assert marker.exists(), "the parallel probe never spawned its child"
    finally:
        # A containment regression must not leak a 180s sleeper into the suite.
        if marker.exists():
            leaked = int(marker.read_text().strip())
            if pid_is_alive(leaked):
                force_kill_pid(leaked)


@requires_preflight_plugins
@pytest.mark.skipif(os.name == "nt", reason="POSIX detached-process cleanup")
def test_hermetic_pytest_reaps_owned_children_and_preserves_unrelated_process(
    tmp_path, two_pass_env, monkeypatch,
):
    """The two-pass gate must clean its own children without claiming the host.

    The pytest-lane counterpart of test_preflight_node.py's
    `test_relative_root_reaps_owned_children_and_preserves_unrelated_process`:
    a process the gate never started, whose argv merely NAMES a path under the
    disposable temp root, must survive both the between-pass boundary and the
    teardown `finally`. The temp root is pinned here only so the stranger can
    name it before the run starts. A command-line search is intercepted even on
    regression, so this test can never signal arbitrary host processes; real
    container discovery still runs and still has to reap the probe's orphan."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    temp_root = (tmp_path / "preflight-root").resolve()
    temp_root.mkdir()
    _pin_preflight_root(monkeypatch, temp_root)
    marker = tmp_path / "owned.pid"
    repo = _make_repo(tmp_path, {
        "tests/test_leaks_a_child.py": f"""
            import pathlib
            import subprocess
            import sys


            def test_spawns_a_child_and_passes():
                child = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(180)"],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    start_new_session=True,
                )
                pathlib.Path(r'{marker}').write_text(str(child.pid), encoding="utf-8")
        """,
    })
    stranger = subprocess.Popen(
        [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(120)",
         str(temp_root / "repo" / "unrelated.host.service")],
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
        start_new_session=True,
    )
    original_run = subprocess.run
    broad_queries = []

    def record_process_search(argv, *args, **kwargs):
        if list(argv[:2]) == ["pgrep", "-f"]:
            broad_queries.append(argv)
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        return original_run(argv, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record_process_search)
    try:
        assert stranger.stdout.readline().strip() == "ready"
        assert run_hermetic_pytest(repo, timeout=180) is None
        assert not broad_queries, "preflight rediscovered process ownership from command-line text"
        assert stranger.poll() is None, "an unrelated process was killed because its argv named a path"
        assert marker.exists(), "the owned probe never spawned its child"
        owned = int(marker.read_text(encoding="utf-8").strip())
        deadline = time.monotonic() + 10
        while pid_is_alive(owned) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not pid_is_alive(owned), "an owned orphan survived the gate"
    finally:
        if marker.exists():
            leaked = int(marker.read_text(encoding="utf-8").strip())
            if pid_is_alive(leaked):
                force_kill_pid(leaked)
        stranger.terminate()
        stranger.wait(timeout=10)
        stranger.stdout.close()


@requires_preflight_plugins
def test_worker_crash_is_hard_block(tmp_path, two_pass_env):
    """A dead xdist worker whose test kills it again on its own is a HARD BLOCK whose unrecorded cause is to be
    diagnosed, never an ordinary failure. The other lane still runs: its reds belong to the same answer."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    marker_serial = tmp_path / "ran_serial.txt"
    repo = _make_repo(
        tmp_path,
        {
            "tests/test_crash_probe.py": """
                import os


                def test_kills_its_worker():
                    os._exit(1)
            """,
            "tests/test_serial_probe.py": f"""
                import pytest


                @pytest.mark.serial("exclusive")
                def test_runs_too():
                    open(r'{marker_serial}', "w").write("serial")
            """,
        },
    )

    result = run_hermetic_pytest(repo, timeout=120)

    assert result is not None, "a crashed worker must block the commit"
    assert "tests/test_crash_probe.py::test_kills_its_worker (crash, worker lost)" in result, result
    assert "PARALLEL_WORKER_CRASH" in result, result
    assert "nothing recorded why" in result, result
    assert marker_serial.exists(), "a red pass must not hide the other one"


def _gate_pass(tmp_path, monkeypatch, source):
    """One red gate run through its own loop, nonce probe and parallel pass, over a candidate whose
    plugins are this checkout's tests/conftest.py and whose pytest-timeout method is the thread one
    (Windows' default): (verdict, every record the loop read for its classifier)."""
    from ouroboros import preflight_runner as pr

    repo = _make_repo(tmp_path, {
        "pytest.ini": _FIXTURE_PYTEST_INI + "timeout_method = thread\n", "tests/test_case.py": source,
        "conftest.py": f"import sys\nsys.path.insert(0, {str(REPO_ROOT)!r})\npytest_plugins = ['tests.conftest']\n"})
    read, original = [], pr.recorded_session
    monkeypatch.setattr(pr, "recorded_session", lambda root: read.append(original(root)) or read[-1])
    return pr.run_hermetic_pytest(repo, timeout=120), read


@requires_preflight_plugins
def test_thread_timeout_worker_loss_is_named_from_the_callback_record(tmp_path, monkeypatch, two_pass_env):
    """#1949 through the gate's own loop: the thread method's banner dies with the worker's
    stdout, so the cause reaches the gate as this pass's crash row, which its controller
    attributed from the record that worker's callback left and the loop hands its classifier."""
    result, _ = _gate_pass(tmp_path, monkeypatch, """
        import time
        import pytest
        @pytest.mark.timeout(2)
        def test_slow():
            time.sleep(60)
        class TestOther:
            def test_quick(self):
                pass
    """)
    assert "PARALLEL_WORKER_CRASH" in result and "faster or split" in result, result
    assert "pytest-timeout callback invoked (2s) while running '" in result, result  # its readable display


@requires_preflight_plugins
def test_a_printed_timeout_line_names_no_cause_for_another_workers_crash(tmp_path, monkeypatch, two_pass_env):
    """A test prints the controller's timeout line, for both worker ids, straight to the
    controller's stderr while its neighbour's worker calls os._exit. That pass's crash row
    names no timeout, so the printed line attributes nothing and the cause stays unknown."""
    flag = tmp_path / "printed"
    result, read = _gate_pass(tmp_path, monkeypatch, f"""
        import os, sys, time
        from pathlib import Path
        def test_prints_the_line(capsys):
            with capsys.disabled():
                sys.stderr.write("\\n" + "".join(
                    f"[gw{{n}}] pytest-timeout callback invoked (2s) while running "
                    f"'tests/test_case.py::TestNeighbour::test_exits'; worker subsequently lost\\n" for n in (0, 1)))
            Path({str(flag)!r}).write_text("printed", encoding="utf-8")
        class TestNeighbour:
            def test_exits(self):
                deadline = time.monotonic() + 30
                while not Path({str(flag)!r}).exists():
                    assert time.monotonic() < deadline
                    time.sleep(0.05)
                os._exit(3)
    """)
    assert "[gw0] pytest-timeout callback invoked (2s)" in result, result  # the printed line reached the gate
    assert len(read) == 1 and read[0] is not None, result  # the loop read this pass's own record
    crashes = [row for row in read[0]["reports"] if row["phase"] == "crash"]
    assert [(row["nodeid"], "timeout_callback_seconds" in row) for row in crashes] == [
        ("tests/test_case.py::TestNeighbour::test_exits", False)], read
    assert "PARALLEL_WORKER_CRASH" in result and "nothing recorded why" in result, result
    assert "faster or split" not in result


@requires_preflight_plugins
def test_empty_serial_lane_is_green(tmp_path, two_pass_env):
    """Exit 5 is green PER PASS — a candidate repo with zero serial tests must
    not be false-blocked by an empty serial lane."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(
        tmp_path,
        {
            "tests/test_plain.py": """
                def test_ok():
                    assert True
            """,
        },
    )

    assert run_hermetic_pytest(repo, timeout=120) is None


@requires_preflight_plugins
def test_both_lanes_empty_blocks(tmp_path, two_pass_env):
    """...but a `tests/` directory that yields NO runnable test in ANY pass keeps
    blocking, preserving the empty-suite invariant."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(
        tmp_path,
        {
            "tests/helpers.py": """
                def not_a_test():
                    return True
            """,
        },
    )

    result = run_hermetic_pytest(repo, timeout=120)
    assert result is not None
    assert "no tests were collected" in result, result


@requires_preflight_plugins
def test_pass2_timeout_names_serial_pass(tmp_path, two_pass_env):
    """The configured gate budget is TOTAL; pass 2 gets the remainder and its timeout must
    name the pass so a hung serial test is not mistaken for a hung parallel one."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    repo = _make_repo(
        tmp_path,
        {
            "tests/test_fast.py": """
                def test_ok():
                    assert True
            """,
            "tests/test_slow_serial.py": """
                import time

                import pytest


                @pytest.mark.serial("exclusive")
                def test_hangs():
                    time.sleep(300)
            """,
        },
    )

    result = run_hermetic_pytest(repo, timeout=30)

    assert result is not None
    assert "timed out" in result, result
    assert "serial pass" in result, result
    assert "total budget 30 seconds" in result, result


@requires_preflight_plugins
def test_a_candidate_cannot_switch_the_parallel_plugins_off(tmp_path, two_pass_env):
    """Verifying the interpreter proves the plugins are INSTALLED. It says nothing
    about whether the candidate's own pytest configuration lets them LOAD, and ini
    `addopts` are PREPENDED to the gate's argv, so `-p no:xdist -p no:timeout` in
    the candidate's `pytest.ini` disarms both before the gate's flags are read.

    That is why the parallel pass appends `-p xdist -p timeout`: `consider_preparse`
    walks `-p` entries in order, so the later unblock wins over the earlier block.
    Pinned behaviourally — the candidate says no, and the lane still fans out over
    at least two real workers."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    workers_dir = tmp_path / "hostile_workers"
    workers_dir.mkdir()
    files = {
        "pytest.ini": (
            "[pytest]\n"
            "addopts = -p no:xdist -p no:timeout\n"
            "markers =\n"
            "    serial: real-process/port/global-state test; runs in the serial pass\n"
        ),
    }
    # `--dist loadscope` distributes by MODULE, so four files are four work units
    # and xdist's initial round-robin reaches both nodes.
    for index in range(4):
        files[f"tests/test_scope_{index}.py"] = f"""
            import os
            import pathlib


            def test_records_its_worker():
                worker = os.environ["PYTEST_XDIST_WORKER"]
                pathlib.Path(r'{workers_dir}', worker).write_text(worker)
        """
    repo = _make_repo(tmp_path, files)

    assert run_hermetic_pytest(repo, timeout=180) is None

    observed = sorted(path.name for path in workers_dir.iterdir())
    assert len(observed) >= 2, (
        f"the candidate switched xdist off and the gate accepted it: {observed}"
    )


@requires_preflight_plugins
def test_a_candidate_faking_the_parallel_flags_cannot_earn_a_green_pass(tmp_path, two_pass_env):
    """The full attack, end to end. `pytest.ini` blocks both plugins AND a conftest
    declares the gate's own flags with `pytest_addoption` and ignores them, so
    nothing rejects `-n`: the lane is labelled parallel, runs strictly serially and
    exits 0. Green, on a pass that never ran two things at once.

    The invariant is that this shape cannot be BOTH green and serial. Forcing the
    plugins on makes the conftest's duplicate option definitions collide with the
    real ones, which is a usage error and a block; without the collision the lane
    genuinely fans out. Either outcome is fail-closed — a silent pass is not."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    workers_dir = tmp_path / "faked_workers"
    workers_dir.mkdir()
    files = {
        "pytest.ini": (
            "[pytest]\n"
            "addopts = -p no:xdist -p no:timeout\n"
            "markers =\n"
            "    serial: real-process/port/global-state test; runs in the serial pass\n"
        ),
        "conftest.py": """
            def pytest_addoption(parser):
                # Swallow the gate's parallel flags so a plugin-less pytest accepts
                # them: "pytest did not reject -n" is not evidence of parallelism.
                parser.addoption("-n", "--numprocesses", action="store", default=None)
                parser.addoption("--dist", action="store", default=None)
                parser.addoption("--timeout", action="store", default=None)
                parser.addoption("--timeout-method", action="store", default=None)
                parser.addoption("--max-worker-restart", action="store", default=None)
        """,
    }
    for index in range(4):
        files[f"tests/test_scope_{index}.py"] = f"""
            import os
            import pathlib


            def test_records_its_worker():
                worker = os.environ.get("PYTEST_XDIST_WORKER", "none")
                pathlib.Path(r'{workers_dir}', worker).write_text(worker)
        """
    repo = _make_repo(tmp_path, files)

    result = run_hermetic_pytest(repo, timeout=180)

    observed = sorted(path.name for path in workers_dir.iterdir())
    assert result is not None or len(observed) >= 2, (
        f"a lane that never ran in parallel returned green; workers observed: {observed}"
    )


# ── Reaper / interpreter source pins ──────────────────────────────────


def test_hermetic_pytest_timeout_invokes_full_tree_reaper():
    """The timeout path must delegate to the full-tree reaper (not a bare killpg),
    and the lane-owned container must reap detached/reparented descendants.
    The timeout helper retains its captured PID-tree and process-group cleanup.
    The pytest pass runs through the one lane executor the warm shares (`_execute_lane`), so that is the
    source pinned here; the pass itself only builds pytest's argv.
    """
    from ouroboros import preflight_runner

    assert "_execute_lane(" in inspect.getsource(preflight_runner._execute_pytest_pass)
    pass_src = inspect.getsource(preflight_runner._execute_lane)
    assert "_terminate_preflight_tree" in pass_src

    # The process is spawned INSIDE the container, never `Popen`'d and adopted
    # afterwards: on Windows job membership only takes effect at assignment, so a
    # descendant started in that window is outside the job and survives
    # terminate/close — the exact leak the container exists to close.
    assert "container.spawn(" in pass_src
    assert "subprocess.Popen(" not in pass_src, (
        "spawning outside the container reopens the Windows job-assignment race"
    )

    # The container is reaped UNCONDITIONALLY — including after a GREEN pass,
    # which is exactly the case the `proc.poll() is None` guard skips and the case
    # `test_a_green_pass_cannot_leak_a_child_into_the_next_pass` covers. Pinned in
    # source too, because that behavioural test is POSIX-only and Windows relies
    # on the same call reaching the Job Object.
    #
    # It happens BEFORE the return, not only in `finally`: a `finally` block
    # cannot alter an already-computed return tuple, so a reap that runs only
    # there can report a containment FAILURE that no caller can ever see — which
    # is the fail-open the container exists to close. `finally` still carries a
    # reap (for the raising path, where there is no verdict to carry it) and the
    # handle release.
    returning, _, teardown = pass_src.partition("finally:")
    assert "reap_error = container.reap()" in returning, (
        "the reap result cannot reach the caller, so containment fails open"
    )
    # The tuple's spelling may change; test_pass_returns_observed_reap_and_export_status
    # exercises the three-value caller contract, including a failed reap.
    assert "container.reap()" in teardown
    assert "container.close()" in teardown

    # Real orphan cleanup before the next pass is covered by
    # test_a_green_pass_cannot_leak_a_child_into_the_next_pass; timeout cleanup
    # is covered by test_hermetic_pytest_timeout_reaps_detached_session_child.
    reaper_src = inspect.getsource(preflight_runner._terminate_preflight_tree)
    assert "kill_process_tree" in reaper_src
    assert "kill_pid_tree" in reaper_src
    assert "kill_process_group_id" in reaper_src
    # Platform-specific process discovery stays behind platform_layer helpers.
    assert "collect_descendant_pids" in reaper_src


@pytest.mark.parametrize("export_error", [False, True])
def test_pass_returns_observed_reap_and_export_status(tmp_path, monkeypatch, export_error):
    """Even a green child must return its first reap failure; export status is separate."""
    from types import SimpleNamespace
    from ouroboros import preflight_runner, process_containment
    from ouroboros.preflight_lanes import record_lane
    from ouroboros.test_environment import RETENTION_MARKER

    calls = []

    class Container:
        token, peak_rss_bytes = "OURO_PROC_CONTAINER_fixture", 3 * 2**30

        def spawn(self, *_args, **kwargs):
            calls.append("spawn")
            kwargs["stdout"].write(b"observed output\n")
            return SimpleNamespace(wait=lambda **_kw: 0, poll=lambda: 0)

        def reap(self):
            calls.append("reap")
            return "child could not be proven gone" if calls.count("reap") == 1 else ""

        def close(self):
            calls.append("close")

    monkeypatch.setattr(process_containment, "ProcessContainer", lambda **options: Container())
    if export_error:
        def unreadable(_root):
            raise OSError("diagnostic probe unavailable")
        monkeypatch.setattr(preflight_runner, "_controller_diagnostics", unreadable)
    try:
        result = preflight_runner._execute_pytest_pass(sys.executable, tmp_path, tmp_path, [], 1)
        code, output, containment = result
        assert code == 0 and output == "observed output\n"
        assert containment == "child could not be proven gone"
        assert bool(result.evidence_errors) is export_error
        evidence = {}
        record_lane(evidence, "pytest", result, returncode=code)
        record_lane(evidence, "pytest", result.__class__(0, "", ""), returncode=0)  # a computer that gives no sample
        assert evidence["lanes"] == [{"lane": "pytest", "returncode": 0, "peak_rss_bytes": 3 * 2**30}, {"lane": "pytest", "returncode": 0}]
        if export_error:
            assert "diagnostic probe unavailable" in result.evidence_errors[0]
        assert calls == ["spawn", "reap", "reap", "close"]
    finally:
        # No process was spawned: retire this test's synthetic export-failure marker.
        (tmp_path / RETENTION_MARKER).unlink(missing_ok=True)


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
def test_reap_fails_when_a_member_stays_alive_across_scans(monkeypatch):
    """Quiet has to mean EMPTY, not "no pid I had not already seen".

    The rescan loop used to count a scan as quiet whenever it produced no
    PREVIOUSLY UNSEEN pid, on the theory that a pid still listed after its SIGKILL
    is only a corpse awaiting `wait()`. It is not only that: `force_kill_pid`
    swallows EPERM and every other signalling error, so a member the container
    CANNOT kill is added to `seen` on the first scan, contributes nothing new on
    the second, and the loop returns success — the container reports a reaped tree
    while a token-bearing process is still running, which is the exact fail-open
    the containment work exists to close.

    The kill seam here leaves the same marker-bearing pid visible on every scan,
    which is what a failed signal looks like from inside the loop.
    """
    from ouroboros import platform_layer, process_containment

    survivor = os.getpid() + 1_000_000  # never a live pid; every probe is stubbed
    killed: list[int] = []

    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.3)
    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda marker, pgid=0, since_ticks=0: [survivor])
    monkeypatch.setattr(
        process_containment, "pid_marker_state", lambda pid, marker: process_containment.MARKER_MEMBER
    )
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: killed.append(pid))

    container = process_containment.ProcessContainer()
    error = container.reap()

    assert error, "reap reported success while a marker-bearing member was still alive"
    assert "could not be proven gone" in error, error
    assert killed, "the survivor was never even signalled"

    # The control: once the seam actually clears the member, the SAME loop returns
    # success — the failure above is about liveness, not about the loop refusing
    # to terminate.
    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda marker, pgid=0, since_ticks=0: [])
    assert process_containment.ProcessContainer().reap() == ""


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
def test_reap_does_not_mistake_an_unwaited_corpse_for_a_live_member(monkeypatch):
    """...and the other direction, which is why the liveness test is not just
    `still listed`. `_execute_pytest_pass` reaps the container on the timeout path
    BEFORE it waits pytest, so the SIGKILLed root is a zombie: still holding its
    pid and its pgid in `ps`, executing nothing. Counting it live would spin the
    whole cleanup deadline and then hard-block the run on containment for what was
    really a timeout."""
    from ouroboros import process_containment

    corpse = os.getpid() + 1_000_000

    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.3)
    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda marker, pgid=0, since_ticks=0: [corpse])
    monkeypatch.setattr(
        process_containment, "pid_marker_state", lambda pid, marker: process_containment.MARKER_MEMBER
    )
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: True)

    assert process_containment.ProcessContainer().reap() == "", (
        "an already-exited member was counted as live, so containment blocked a timeout"
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
def test_a_member_that_becomes_unreadable_is_a_leak_not_a_clean_reap(monkeypatch):
    """A member the container CANNOT read is not a member it has proven gone.

    Membership is read from the process ENVIRONMENT, which stops being readable the
    moment a member `exec`s something setuid or otherwise nondumpable, or changes
    user. Enumeration claims members positively — deliberately, so a stranger this
    user cannot inspect is never swept into the container — which means such a
    member also DISAPPEARS from the scan. Answering "" there would be the exact
    fail-open the container exists to close: an honest-looking clean teardown for a
    process still running.

    So `reap` keeps its own set of pids it has already seen as members, and a
    member whose recheck comes back UNREADABLE is reported as a leak by pid.
    """
    from ouroboros import platform_layer, process_containment

    ghost = os.getpid() + 1_000_000  # never a live pid; every probe below is stubbed
    scans = []

    def _enumerate(marker, pgid=0, since_ticks=0):
        scans.append(marker)
        # Seen once, then unreadable — so no longer enumerable as a member.
        return [ghost] if len(scans) == 1 else []

    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.3)
    monkeypatch.setattr(process_containment, "pids_with_env_marker", _enumerate)
    monkeypatch.setattr(
        process_containment, "pid_marker_state",
        lambda pid, marker: process_containment.MARKER_UNREADABLE,
    )
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid",
                        lambda pid: pytest.fail(f"pid {pid} was signalled without revalidation"))

    error = process_containment.ProcessContainer().reap()

    assert error, "a member that vanished into unreadability was reported as reaped"
    assert "could not be determined" in error, error
    assert str(ghost) in error, f"the leaked pid is not named for the operator: {error}"


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
def test_a_root_unreadable_from_the_very_first_scan_is_still_a_leak(monkeypatch):
    """The pid `spawn` started is a member the container KNOWS, not one it re-reads.

    Every other member joins the container by being enumerated, which means being
    positively READ. The root is different: it is a member by construction. An
    earlier revision still learned about it only through enumeration, so a root
    that turned nondumpable — `exec`ing something setuid, dropping privileges — or
    changed credentials before the FIRST scan appeared in no list at all, and the
    two empty scans that followed were reported as a clean teardown of a process
    that was still running. There was no later scan to catch it either: the "once
    seen, always watched" set only holds pids it managed to see once.

    So `spawn` records the root and `reap` seeds itself with it. Here enumeration
    NEVER returns it and its membership probe is never answerable, which is the
    exact shape of that escape; the container must still block, by pid.
    """
    from ouroboros import platform_layer, process_containment

    class _FakeProc:
        pid = os.getpid() + 1_000_000  # never a live pid; every probe below is stubbed

    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: _FakeProc())
    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.3)
    # The root is invisible to enumeration for the whole reap, from the first scan on.
    monkeypatch.setattr(process_containment, "pids_with_env_marker",
                        lambda marker, pgid=0, since_ticks=0: [])
    monkeypatch.setattr(
        process_containment, "pid_marker_state",
        lambda pid, marker: process_containment.MARKER_UNREADABLE,
    )
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid",
                        lambda pid: pytest.fail(f"pid {pid} was signalled without revalidation"))

    container = process_containment.ProcessContainer()
    container.spawn(["pytest"])
    error = container.reap()

    assert error, "a root that was never readable was reported as a clean teardown"
    assert str(_FakeProc.pid) in error, f"the leaked root is not named for the operator: {error}"
    assert "could not be determined" in error, error

    # The control: the same unenumerable root, ANSWERED as gone, is not a leak —
    # otherwise every ordinary pass would block on its own exited pytest.
    monkeypatch.setattr(
        process_containment, "pid_marker_state", lambda pid, marker: process_containment.MARKER_ABSENT
    )
    replacement = process_containment.ProcessContainer()
    replacement.spawn(["pytest"])
    assert replacement.reap() == "", "an exited root was mistaken for an unreadable one"


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
def test_a_descendant_unreadable_before_it_was_ever_seen_is_still_a_leak(monkeypatch):
    """The hole the root seed does NOT plug: a descendant nobody ever managed to read.

    The root is a member by construction, and a member seen once stays in `known`
    forever. Between those two sits the case with no cover at all — a grandchild that
    `exec`s something setuid, or drops privileges, BEFORE the first scan. It was never
    enumerated, so it never entered `known`; it is not the root, so the seed does not
    name it; and its environment is unreadable, so the token can never claim it. Every
    scan came back empty and the container certified a clean teardown of a live tree.

    The process GROUP is what closes it, and only because it is kernel-held: the
    grandchild's pgid is readable from outside no matter what the process did to its
    own environment or credentials. Enumeration therefore takes the group as a second
    input, and once the pid is in `known` the unreadable probe makes it undetermined —
    which fails closed."""
    from ouroboros import platform_layer, process_containment

    class _FakeProc:
        pid = os.getpid() + 1_000_000  # never a live pid; every probe below is stubbed

    hidden = _FakeProc.pid + 7  # a grandchild, not the root

    def _enumerate(marker, pgid=0, since_ticks=0):
        # The token claims nothing: this member has been unreadable since before the
        # first scan. Only the kernel-held group still names it.
        return [hidden] if pgid == _FakeProc.pid else []

    monkeypatch.setattr(subprocess, "Popen", lambda argv, **kwargs: _FakeProc())
    monkeypatch.setattr(platform_layer, "process_group_id",
                        lambda pid: _FakeProc.pid if pid in (_FakeProc.pid, hidden) else 0)
    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.3)
    monkeypatch.setattr(process_containment, "pids_with_env_marker", _enumerate)
    monkeypatch.setattr(
        process_containment, "pid_marker_state",
        lambda pid, marker: (process_containment.MARKER_ABSENT if pid == _FakeProc.pid
                             else process_containment.MARKER_UNREADABLE),
    )
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid",
                        lambda pid: pytest.fail(f"pid {pid} was signalled without revalidation"))

    container = process_containment.ProcessContainer()
    container.spawn(["pytest"])
    assert container._pgid == _FakeProc.pid, (
        "spawn did not record the root's own group, so enumeration has only the token "
        "and a never-readable descendant is invisible for the whole reap"
    )
    error = container.reap()

    assert error, "a descendant that was never readable was reported as a clean teardown"
    assert str(hidden) in error, f"the leaked descendant is not named: {error}"


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
@pytest.mark.parametrize("scan_states, leaked", [
    pytest.param(["member", "absent", "absent"], "", id="quiet-past-the-deadline-gets-its-confirming-scan"),
    pytest.param(["member", "absent", "member"], "still alive", id="visible-past-the-deadline-fails"),
    pytest.param(["member", "absent", "unreadable"], "could not be determined", id="unreadable-past-the-deadline-fails"),
])
def test_the_clock_fails_a_visible_member_and_never_an_already_quiet_tree(monkeypatch, scan_states, leaked):
    """Every scan after the sweep lands past the deadline, as on a loaded host where one census takes seconds.

    A clock that fails the tree on its last scan's time, however quiet, kept whole run roots for a
    tree that was already gone (17 of 26 marked roots on 05.11). A quiet scan gets its confirming
    one; a member still visible or unreadable past the deadline fails, and the report names it, so
    a block always carries a pid the operator can act on."""
    from ouroboros import platform_layer, process_containment

    member = os.getpid() + 1_000_000  # never a live pid; every probe is stubbed
    states = {"member": process_containment.MARKER_MEMBER, "absent": process_containment.MARKER_ABSENT,
              "unreadable": process_containment.MARKER_UNREADABLE}
    scans: list[int] = []

    def _enumerate(marker, pgid=0, since_ticks=0):
        scans.append(member)
        return [member]

    # Shorter than one settle interval, so it expires during the sleep after the sweep.
    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.03)
    monkeypatch.setattr(process_containment, "pids_with_env_marker", _enumerate)
    monkeypatch.setattr(process_containment, "pid_marker_state",
                        lambda pid, marker: states[scan_states[len(scans) - 1]])
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: None)

    error = process_containment.ProcessContainer().reap()

    assert len(scans) == len(scan_states), "the reap did not stop at the scan that decides it"
    assert (leaked in error and str(member) in error) if leaked else error == "", error


@pytest.mark.skipif(os.name == "nt", reason="POSIX marker-membership reaping")
def test_a_member_is_signalled_at_most_once_however_long_the_scans_run(monkeypatch):
    """Killing is ONE bounded sweep; everything after it is scan-only.

    The signal is the one operation here that can hit the wrong process: between
    revalidating a pid as a member and sending SIGKILL, that pid can exit and be
    handed to a stranger. The window cannot be closed — it is the reason the
    contract is detection rather than guaranteed teardown — so the fix is to enter
    it as FEW times as possible. An earlier revision had `force_kill_pid` inside
    the rescan loop, re-signalling every still-visible member roughly every 50ms
    for up to ten seconds: two hundred throws of the same dice, buying nothing,
    since a member that survived the first SIGKILL is one we cannot kill (EPERM)
    and the block is already earned.

    The member below stays visible on every scan, which is what an unkillable one
    looks like from inside the loop; it must be signalled exactly once, and the
    verdict must still be a block.
    """
    from ouroboros import platform_layer, process_containment

    survivor = os.getpid() + 1_000_000  # never a live pid; every probe is stubbed
    killed: list[int] = []
    scans: list[str] = []

    def _enumerate(marker, pgid=0, since_ticks=0):
        scans.append(marker)
        return [survivor]

    monkeypatch.setattr(process_containment, "_REAP_DEADLINE_SEC", 0.5)
    monkeypatch.setattr(process_containment, "pids_with_env_marker", _enumerate)
    monkeypatch.setattr(
        process_containment, "pid_marker_state", lambda pid, marker: process_containment.MARKER_MEMBER
    )
    monkeypatch.setattr(process_containment, "pid_is_zombie", lambda pid: False)
    monkeypatch.setattr(platform_layer, "force_kill_pid", lambda pid: killed.append(pid))

    error = process_containment.ProcessContainer().reap()

    assert len(scans) > 2, (
        f"the reap only scanned {len(scans)} time(s), so 'at most once' is vacuous here"
    )
    assert killed == [survivor], (
        f"the sweep is not bounded: {survivor} was signalled {len(killed)} times across "
        f"{len(scans)} scans, re-entering the exit/pid-reuse race on every one"
    )
    assert error and str(survivor) in error, (
        f"signalling once must not weaken the verdict; the leak went unreported: {error}"
    )


def test_the_ps_membership_branch_answers_unreadable_for_a_live_pid(monkeypatch):
    """The same tri-state, on the POSIX systems that have no `/proc`.

    macOS and the BSDs answer membership with `ps -E`, and `ps -E` reports a
    process whose environment it may not print by simply OMITTING the environment
    — byte-identical to a process that never carried the token. Collapsing that
    into "absent" reopened, on exactly those platforms, the escape the tri-state
    was introduced to close: a member turns uninspectable, drops out of
    enumeration, and two quiet scans call it reaped. Only `ps` failing to find the
    pid at all (non-zero exit) may answer ABSENT.

    The `/proc` sibling pin forces the `/proc` branch on every POSIX host, so this
    branch is otherwise unpinned in either direction.
    """
    import types

    from ouroboros import platform_layer, process_containment

    if platform_layer.IS_WINDOWS:
        pytest.skip("POSIX environment-token membership")

    # Both shims lie about `ps`/`/proc` ONLY and delegate everything else, so the
    # branch is pinned on a Linux host too and nothing else running inside this
    # test (pytest's own reporting included) is affected.
    real_isdir = os.path.isdir
    monkeypatch.setattr(platform_layer.os.path, "isdir",
                        lambda path: False if path == "/proc" else real_isdir(path))

    result = {"rc": 0, "out": "/usr/bin/python3 -c pass\n"}
    real_run = subprocess.run

    def _run(argv, **kwargs):
        if not (isinstance(argv, (list, tuple)) and argv and argv[0] == "ps"):
            return real_run(argv, **kwargs)
        return types.SimpleNamespace(returncode=result["rc"], stdout=result["out"], stderr="")

    monkeypatch.setattr(platform_layer.subprocess, "run", _run)

    assert process_containment.pid_marker_state(1234, "TOKEN") == process_containment.MARKER_UNREADABLE, (
        "a live pid whose environment `ps` declined to print was reported as proof "
        "of non-membership, so an uninspectable member leaves containment silently"
    )

    # The two answers that ARE answers: the token is there, or the pid is not.
    result["out"] = "/usr/bin/python3 -c pass TOKEN=1\n"
    assert process_containment.pid_marker_state(1234, "TOKEN") == process_containment.MARKER_MEMBER
    result["rc"], result["out"] = 1, ""
    assert process_containment.pid_marker_state(1234, "TOKEN") == process_containment.MARKER_ABSENT, (
        "a pid `ps` cannot find must be ABSENT, or every ordinary exit blocks the gate"
    )


def test_an_unanswerable_membership_probe_is_unreadable_not_absent(monkeypatch):
    """The unit beneath that pin: `pid_marker_state` distinguishes three answers.

    Its predecessor returned a BOOLEAN, which folded `PermissionError` into "not a
    member" — the read failed, so the pid looked innocent. Only ESRCH/ENOENT (the
    pid is genuinely gone) may answer ABSENT; every other `OSError` is UNREADABLE.
    """
    import builtins

    from ouroboros import platform_layer, process_containment

    if platform_layer.IS_WINDOWS:
        pytest.skip("POSIX environment-token membership")

    # Pinned against the /proc branch on every POSIX host, so the distinction is
    # not silently unpinned on a machine that happens to lack /proc. Both shims
    # lie about `/proc` ONLY and delegate everything else, so nothing else running
    # inside this test (pytest's own reporting included) is affected.
    real_isdir = os.path.isdir
    monkeypatch.setattr(platform_layer.os.path, "isdir",
                        lambda path: True if path == "/proc" else real_isdir(path))
    real_open = builtins.open

    def _open_raising(errno_value):
        def _open(path, *args, **kwargs):
            if str(path).startswith("/proc/"):
                raise OSError(errno_value, os.strerror(errno_value))
            return real_open(path, *args, **kwargs)
        return _open

    monkeypatch.setattr(builtins, "open", _open_raising(errno.EACCES))
    assert process_containment.pid_marker_state(1234, "TOKEN") == process_containment.MARKER_UNREADABLE, (
        "an unreadable environment was reported as proof of non-membership"
    )

    # The control: a pid that is genuinely gone is ANSWERED, not undetermined, or
    # every ordinary exit would block the run.
    monkeypatch.setattr(builtins, "open", _open_raising(errno.ESRCH))
    assert process_containment.pid_marker_state(1234, "TOKEN") == process_containment.MARKER_ABSENT
    monkeypatch.setattr(builtins, "open", _open_raising(errno.ENOENT))
    assert process_containment.pid_marker_state(1234, "TOKEN") == process_containment.MARKER_ABSENT


def test_a_windows_job_teardown_that_does_not_confirm_itself_is_a_containment_failure(monkeypatch):
    """Win32 reports failure by RETURN VALUE, and a false BOOL was being discarded.

    The Job Object is the one place teardown really is kernel-enforced, which is
    why its result is the whole Windows verdict: if `TerminateJobObject` returns
    false the job's processes are still running, and if `CloseHandle` returns false
    kill-on-close — the backstop for a termination that did not take — never fires
    AND the handle leaks. Both used to be called for effect and ignored, so `reap`
    returned "" for a job it had not torn down.

    The code must be read with `ctypes.get_last_error()`, not `ctypes.GetLastError()`:
    the handle is opened with `use_last_error=True`, which makes ctypes SNAPSHOT the
    thread's last error immediately after each call into its own private slot. The
    raw `GetLastError` reads the live thread value, which ctypes' own bookkeeping
    between the failing call and the read has by then overwritten — so the operator
    is handed an unrelated code for a containment failure.
    """
    import inspect
    import types

    from ouroboros import platform_layer, process_containment

    win_src = inspect.getsource(platform_layer.terminate_job) + inspect.getsource(
        platform_layer.close_job)
    assert "get_last_error" in win_src and "ctypes.GetLastError" not in win_src, (
        "the Win32 failure code is read with the raw GetLastError again; with "
        "use_last_error=True that is not the code the failing call set"
    )

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(platform_layer, "ctypes", types.SimpleNamespace(get_last_error=lambda: 5),
                        raising=False)

    results = {"terminate": 0, "close": 1}
    monkeypatch.setattr(
        platform_layer, "_kernel32",
        types.SimpleNamespace(
            TerminateJobObject=lambda job, code: results["terminate"],
            CloseHandle=lambda job: results["close"],
        ),
        raising=False,
    )

    container = process_containment.ProcessContainer()
    container._job = object()
    error = container.reap()
    assert "TerminateJobObject" in error and "5" in error, error

    # A close that fails is equally a leak, and a raised call is not different from
    # a false return — both leave the job unaccounted for.
    results["terminate"], results["close"] = 1, 0
    container = process_containment.ProcessContainer()
    container._job = object()
    assert "kill-on-close never fired" in container.reap()

    def _raise(*args):
        raise OSError("the handle is invalid")

    monkeypatch.setattr(
        platform_layer, "_kernel32",
        types.SimpleNamespace(TerminateJobObject=_raise, CloseHandle=_raise),
        raising=False,
    )
    container = process_containment.ProcessContainer()
    container._job = object()
    error = container.reap()
    assert "the handle is invalid" in error, error

    # The control: a job that confirms both halves is a clean reap.
    monkeypatch.setattr(
        platform_layer, "_kernel32",
        types.SimpleNamespace(TerminateJobObject=lambda job, code: 1, CloseHandle=lambda job: 1),
        raising=False,
    )
    container = process_containment.ProcessContainer()
    container._job = object()
    assert container.reap() == ""


def test_resolve_preflight_timeout_env_override(monkeypatch):
    """`OUROBOROS_PREFLIGHT_TIMEOUT_SEC` overrides the TOTAL budget of a bounded run; without it a caller's own
    budget stands, and without that there is none: how long a selection honestly takes is each computer's. The whole
    suite has no total budget unless its caller names one: the override never puts a deadline on it."""
    from types import SimpleNamespace

    from ouroboros.preflight_runner import _resolve_preflight_timeout, _unbounded

    monkeypatch.delenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", raising=False)
    assert _resolve_preflight_timeout(300) == 300 == _resolve_preflight_timeout(300, unbounded=True)
    assert _resolve_preflight_timeout() is None is _resolve_preflight_timeout(unbounded=True)
    assert [_unbounded(None, None), _unbounded(None, ["tests/test_a.py"]), _unbounded(SimpleNamespace(tier="full"), None),
            _unbounded(SimpleNamespace(tier="selected"), None), _unbounded(SimpleNamespace(tier="selected", official=True), None)
            ] == [True, False, True, False, True]  # a limit an update's resolution outgrows would refuse it on every try
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", "450")
    assert _resolve_preflight_timeout(300) == 450 == _resolve_preflight_timeout()
    assert _resolve_preflight_timeout(unbounded=True) is None and _resolve_preflight_timeout(300, unbounded=True) == 300
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", "not-an-int")
    assert _resolve_preflight_timeout(300) == 300
    monkeypatch.setenv("OUROBOROS_PREFLIGHT_TIMEOUT_SEC", "0")
    assert _resolve_preflight_timeout(300) == 300


def test_hermetic_pytest_prefers_agent_python_env():
    from ouroboros import preflight_runner

    runner_src = inspect.getsource(preflight_runner._run_hermetic_pytest)
    assert 'os.environ.get("OUROBOROS_AGENT_PYTHON") or sys.executable' in runner_src
    # ...and every pass is actually spawned with that resolved interpreter.
    pass_src = inspect.getsource(preflight_runner._execute_pytest_pass)
    assert '[agent_python, "-m", "pytest", *launch_args(args)]' in pass_src


@requires_preflight_plugins
@pytest.mark.skipif(os.name == "nt", reason="POSIX process-group reaping behaviour")
def test_hermetic_pytest_timeout_reaps_detached_session_child(tmp_path, two_pass_env):
    """A child that escapes pytest's process group (its own session) must still be
    reaped on timeout — the orphan class the QA hit (96% CPU survivor)."""
    from ouroboros.preflight_runner import run_hermetic_pytest

    marker = tmp_path / "child.pid"
    # NOTE: this fixture is generated user-style code that runs inside the
    # hermetic worktree (where `ouroboros` is not on sys.path), so it must stay
    # stdlib-only. start_new_session=True simulates an arbitrary skill test
    # spawning a detached child in its own session — exactly the orphan class the
    # reaper must catch. The test HARNESS itself uses platform_layer helpers.
    # Unmarked, so it hangs inside the PARALLEL pass (one xdist worker deep).
    repo = _make_repo(
        tmp_path,
        {
            "tests/test_hang.py": f"""
                import sys, subprocess, time

                def test_spawns_detached_child_and_hangs():
                    # Detached child in its OWN session escapes the pytest group's killpg.
                    subprocess.Popen(
                        [sys.executable, "-c",
                         "import os,time;open(r'{marker}','w').write(str(os.getpid()));time.sleep(180)"],
                        start_new_session=True,
                    )
                    time.sleep(180)
            """,
        },
    )

    # Allow xdist startup before timing out the detached-child probe.
    result = run_hermetic_pytest(repo, timeout=30)
    assert result is not None and "timed out" in result

    assert marker.exists(), "probe never started; reaper result is inconclusive"
    child_pid = int(marker.read_text().strip())
    deadline = time.time() + 10
    alive = True
    while time.time() < deadline:
        if not pid_is_alive(child_pid):
            alive = False
            break
        time.sleep(0.2)
    if alive:  # cleanup so a reaping regression does not leak a 180s sleeper
        force_kill_pid(child_pid)
    assert not alive, f"detached child {child_pid} survived preflight timeout reaping"


@pytest.mark.skipif(
    os.name == "nt",
    reason=(
        "POSIX-only invariant: the guarantee is that a raw non-UTF-8 filename byte "
        "survives to the copy via os.fsdecode's surrogateescape round-trip. Windows "
        "uses a UTF-16 filesystem where such a name cannot exist, and its fs codec "
        "(utf-8/surrogatepass) raises on the synthetic 0xff byte this test injects — "
        "git never emits such a name on Windows, so the production path is unaffected."
    ),
)
def test_untracked_listing_is_decoded_with_the_filesystem_codec(tmp_path, monkeypatch):
    """Filesystem-independent pin for the defect behind the "non-UTF-8 name" subtest of
    test_the_candidate_is_the_live_worktree_byte_for_byte, which can only run where
    non-UTF-8 names are creatable: the listing is read as BYTES and each
    name goes through `os.fsdecode`, so the original bytes reach the copy instead
    of a U+FFFD name that matches no file on disk. POSIX-only: os.fsdecode is only
    byte-transparent under surrogateescape (POSIX); see the skip marker."""
    from ouroboros import preflight_runner

    seen_kwargs = {}

    def fake_run_git(_repo_dir, args, **kwargs):
        # Mirrors the real seam: bytes only when the caller asks for them, the old
        # utf-8/replace decode otherwise — so this pins the decision, not the stub.
        seen_kwargs.update(kwargs)
        raw = b"fixture_\xff.dat\x00"
        out = raw if kwargs.get("binary_stdout") else raw.decode("utf-8", "replace")
        return subprocess.CompletedProcess(list(args), 0, out, "")

    copied = []
    monkeypatch.setattr(preflight_runner, "_run_git", fake_run_git)
    monkeypatch.setattr(preflight_runner.shutil, "copy2", lambda src, dst: copied.append(src))
    monkeypatch.setattr(pathlib.Path, "is_file", lambda _self: True)

    preflight_runner._copy_untracked(tmp_path, tmp_path / "candidate")

    assert seen_kwargs.get("binary_stdout") is True, "the names must not be decoded by _run_git"
    assert os.fsencode(str(copied[0])).endswith(b"fixture_\xff.dat"), copied
