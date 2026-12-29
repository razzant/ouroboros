"""Node lane of the hermetic commit gate (ouroboros/preflight_node.py).

The lane's whole contract, one test each: content-keyed activation (an empty
candidate glob means NO node requirement at all), typed hard blocks for a
missing/unusable/too-old runtime, a red suite as `NODE_TESTS_FAILED` with the
failing test named, and a green suite that lets the pytest passes proceed.

Real-spawn tests skip on a host without a usable node — but CI provisions node
22 and sets `OUROBOROS_PREFLIGHT_REQUIRE_NODE=1`, which turns that skip into a
hard failure so a provisioning regression can never look like a green run
(the exact self-concealment `OUROBOROS_PREFLIGHT_REQUIRE_PLUGINS` closes for
the pytest plugins).
"""

import json
import os
import pathlib
import re
import subprocess
import sys
import textwrap
import time

import pytest

from ouroboros import preflight_node as pn

# Spawns real node/git subprocesses and exercises pass-owned process cleanup.

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

_REQUIRE_NODE_ENV = "OUROBOROS_PREFLIGHT_REQUIRE_NODE"


def _node_problem() -> str:
    """Whether THIS host can run the lane's real spawn, per the lane's own resolver."""
    node = pn.resolve_node()
    if not node:
        return "no Node.js runtime resolved (bundled or PATH)"
    version = pn.probe_node_version(node)
    if not version:
        return f"{node} did not answer --version"
    if pn._version_tuple(version) < pn.NODE_MIN_VERSION:
        floor = ".".join(str(part) for part in pn.NODE_MIN_VERSION)
        return f"{node} is v{version}, below the v{floor} floor"
    return ""


_NODE_PROBLEM = _node_problem()

_REAL_NODE_SKIP_REASON = (
    "this host cannot run the node lane's real spawn: " + (_NODE_PROBLEM or "-")
    + " — run `bash scripts/download_node_standalone.sh` or install node >= "
    + ".".join(str(part) for part in pn.NODE_MIN_VERSION)
    + f", or set {_REQUIRE_NODE_ENV}=1 to turn this skip into a hard failure"
)

requires_node = pytest.mark.skipif(bool(_NODE_PROBLEM), reason=_REAL_NODE_SKIP_REASON)

_PASSING_TEST = textwrap.dedent(
    """\
    import test from 'node:test';
    import assert from 'node:assert/strict';
    test('passes', () => { assert.equal(1, 1); });
    """
)

_FAILING_TEST = textwrap.dedent(
    """\
    import test from 'node:test';
    import assert from 'node:assert/strict';
    test('boom_marker_test', () => { assert.equal(1, 2); });
    """
)


def _worktree(tmp_path: pathlib.Path, files: dict) -> pathlib.Path:
    """A bare candidate tree; web/package.json mirrors production ESM shape."""
    worktree = tmp_path / "worktree"
    worktree.mkdir()
    if any(rel.startswith("web/") for rel in files):
        package = worktree / "web" / "package.json"
        package.parent.mkdir(parents=True, exist_ok=True)
        package.write_text(json.dumps({"type": "module"}), encoding="utf-8")
    for rel, body in files.items():
        target = worktree / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(body, encoding="utf-8")
    return worktree


# ── Lane activation (content-keyed) ───────────────────────────────────


def test_empty_glob_keeps_the_lane_inactive_without_touching_node(tmp_path, monkeypatch):
    """No web/tests/*.test.js in the candidate → None, and node is never even
    resolved — the gate's synthetic mini-repo fixtures must keep passing on
    hosts with no node at all."""

    def _explode():
        raise AssertionError("resolve_node was called for an inactive lane")

    monkeypatch.setattr(pn, "resolve_node", _explode)

    bare = _worktree(tmp_path, {"tests/test_ok.py": "def test_ok():\n    assert True\n"})
    assert pn.run_node_tests(bare, tmp_path / "t1", 60, 8000) is None

    # An empty web/tests directory — or one holding only non-test files — is
    # inactive too: the glob is `tests/*.test.js`, not "the directory exists".
    (bare / "web" / "tests").mkdir(parents=True)
    (bare / "web" / "tests" / "helper.js").write_text("export {};\n", encoding="utf-8")
    assert pn.run_node_tests(bare, tmp_path / "t2", 60, 8000) is None


def test_candidate_glob_is_sorted_and_web_relative(tmp_path):
    worktree = _worktree(tmp_path, {
        "web/tests/zz.test.js": _PASSING_TEST,
        "web/tests/aa.test.js": _PASSING_TEST,
        "web/tests/not_a_test.js": "export {};\n",
    })
    assert pn.candidate_node_tests(worktree) == ["tests/aa.test.js", "tests/zz.test.js"]


# ── Typed runtime blocks ──────────────────────────────────────────────


def test_missing_node_is_a_typed_hard_block_when_the_lane_is_active(tmp_path, monkeypatch):
    worktree = _worktree(tmp_path, {"web/tests/x.test.js": _FAILING_TEST})
    monkeypatch.setattr(pn, "resolve_node", lambda: None)

    result = pn.run_node_tests(worktree, tmp_path / "t", 60, 8000)

    assert result is not None and result["files"] == 1
    assert "PREFLIGHT_NODE_MISSING" in result["error"]
    # The remediation must name the provisioning script that actually exists, and the order the lane resolves in.
    assert "python scripts/download_node_standalone.py" in result["error"]
    assert (REPO_ROOT / "scripts" / "download_node_standalone.py").is_file()
    assert "reviewed pinned Node first" in result["error"] and "on PATH, which it names" in result["error"]


@pytest.mark.parametrize("pin", ["planned", "unreadable", "none"])
def test_unprobeable_node_is_a_typed_hard_block(tmp_path, monkeypatch, pin):
    """A node that exists but cannot answer `--version` (the Homebrew-SIGKILL
    class) blocks with the MISSING label rather than being run blind.
    R7 (Fable): the gate's lane is an acting consumer of the pin's Node; with no
    usable Node it asks once for the pin's to be prepared (single-flight, never
    a wait), and only where the pin plans one for this host."""
    from ouroboros import server_boot

    worktree = _worktree(tmp_path, {"web/tests/x.test.js": _PASSING_TEST})
    monkeypatch.setattr(pn, "resolve_node", lambda: "/fake/node")
    monkeypatch.setattr(pn, "probe_node_version", lambda path: "")
    monkeypatch.setattr(pn, "pinned_node_wait", lambda: {"planned": (True, "/planned/node"), "unreadable": (True, ""),
                                                        "none": (False, "")}[pin])
    asked = []
    monkeypatch.setattr(server_boot, "request_pinned_node", lambda root=None: asked.append(root))

    result = pn.run_node_tests(worktree, tmp_path / "t", 60, 8000)

    assert "PREFLIGHT_NODE_MISSING" in result["error"]
    assert "/fake/node" in result["error"]
    assert asked == ([None] if pin == "planned" else [])


@pytest.mark.parametrize("repeat", [False, True])
def test_a_failed_node_probe_neither_starts_a_run_nor_erases_an_earlier_failure(tmp_path, monkeypatch, repeat):
    from ouroboros.preflight_inventory import attempt_outcome
    from ouroboros.preflight_lanes import Lanes

    tree = _worktree(tmp_path, {"web/tests/x.test.js": _FAILING_TEST})
    monkeypatch.setattr(pn, "resolve_node", lambda: "/fake/node")
    monkeypatch.setattr(pn, "probe_node_version", lambda _node: "")
    monkeypatch.setattr(pn, "pinned_node_wait", lambda: (False, ""))
    evidence = {"execution": "executed", "lanes": [{"lane": "node", "returncode": 1}]} if repeat else {}
    lanes = Lanes(evidence, tree, tmp_path, None, 8000, run_pytest=None, run_git=None,
                  run_web=lambda left, files, **kw: pn.run_node_tests(tree, tmp_path, left, 8000, files, **kw))
    assert lanes.web(["tests/x.test.js"], alone=repeat)["execution"] == "not_run"
    assert (evidence["execution"], attempt_outcome(evidence)) == (
        ("executed", "failed") if repeat else ("not_run", "not_started"))
    assert [lane["returncode"] for lane in evidence.get("lanes", [])] == ([1] if repeat else [])


def test_a_node_that_runs_never_asks_for_the_pins_preparation(tmp_path, monkeypatch):
    """The falsifying control: a lane Node that answers `--version` (here too old, so nothing runs) asks for nothing."""
    from ouroboros import server_boot

    worktree = _worktree(tmp_path, {"web/tests/x.test.js": _PASSING_TEST})
    monkeypatch.setattr(pn, "resolve_node", lambda: "/fake/node")
    monkeypatch.setattr(pn, "probe_node_version", lambda path: "18.19.1")
    monkeypatch.setattr(pn, "pinned_node_wait", lambda: (True, "/planned/node"))
    asked = []
    monkeypatch.setattr(server_boot, "request_pinned_node", lambda root=None: asked.append(root))

    result = pn.run_node_tests(worktree, tmp_path / "t", 60, 8000)

    assert "PREFLIGHT_NODE_TOO_OLD" in result["error"] and asked == []


def test_too_old_node_is_a_typed_hard_block(tmp_path, monkeypatch):
    worktree = _worktree(tmp_path, {"web/tests/x.test.js": _PASSING_TEST})
    monkeypatch.setattr(pn, "resolve_node", lambda: "/fake/node")
    monkeypatch.setattr(pn, "probe_node_version", lambda path: "18.19.1")

    result = pn.run_node_tests(worktree, tmp_path / "t", 60, 8000)

    assert "PREFLIGHT_NODE_TOO_OLD" in result["error"]
    assert "18.19.1" in result["error"]


@pytest.mark.parametrize("version,meets_floor", [
    ("20.11.0", True),
    ("20.10.9", False),
    ("18.19.1", False),
    ("v20.11.0", True),      # probe strips the v, but the parser tolerates it
    ("garbage", False),        # unparseable degrades to 0 → blocked, not crashed
])
def test_version_floor_comparison(version, meets_floor):
    assert (pn._version_tuple(version) >= pn.NODE_MIN_VERSION) is meets_floor


# ── Real spawn ────────────────────────────────────────────────────────


def test_node_is_provisioned_where_required():
    """Control mirroring the plugins lane: with the CI flag set, a missing node
    is one loud failure instead of a run full of silent skips."""
    if _NODE_PROBLEM and not os.environ.get(_REQUIRE_NODE_ENV, "").strip():
        pytest.skip(
            "unprovisioned host, and this run did not declare "
            f"{_REQUIRE_NODE_ENV}=1 — " + _REAL_NODE_SKIP_REASON
        )
    assert _NODE_PROBLEM == "", (
        f"{_REQUIRE_NODE_ENV} declares this host provisioned, but the node lane "
        "cannot run a real spawn: " + _NODE_PROBLEM
    )


@requires_node
def test_a_failing_web_test_is_node_tests_failed(tmp_path):
    worktree = _worktree(tmp_path, {
        "web/tests/boom.test.js": _FAILING_TEST,
        "web/tests/ok.test.js": _PASSING_TEST,
    })

    result = pn.run_node_tests(worktree, tmp_path / "t", 120, 8000)

    assert result["files"] == 2
    assert result["returncode"] not in (0, None)
    assert "NODE_TESTS_FAILED" in result["error"]
    # The bounded body must still NAME the failing test.
    assert "boom_marker_test" in result["error"]


@requires_node
def test_a_passing_web_suite_is_green(tmp_path):
    worktree = _worktree(tmp_path, {"web/tests/ok.test.js": _PASSING_TEST})

    result = pn.run_node_tests(worktree, tmp_path / "t", 120, 8000)

    assert result["error"] is None
    assert result["returncode"] == 0
    assert result["files"] == 1
    assert result["node"]


@requires_node
@pytest.mark.skipif(os.name == "nt", reason="POSIX detached-process cleanup")
@pytest.mark.parametrize("outcome", ["pass", "fail", "timeout"])
def test_relative_root_reaps_owned_children_and_preserves_unrelated_process(
    tmp_path, monkeypatch, outcome,
):
    """The real '.' invocation must clean its children without claiming the host.

    A command-line search is intercepted even on regression, so this test can
    never signal arbitrary host processes. Real container discovery still runs.
    """
    from ouroboros.platform_layer import force_kill_pid, pid_is_alive

    pid_file = tmp_path / "owned.json"
    body = f"""
        import test from 'node:test';
        import assert from 'node:assert/strict';
        import {{spawn}} from 'node:child_process';
        import {{writeFileSync}} from 'node:fs';
        const child = spawn(process.execPath, ['-e', 'setInterval(() => {{}}, 1000)'],
                            {{detached: true, stdio: 'ignore'}});
        writeFileSync({json.dumps(str(pid_file))}, JSON.stringify({{root: process.pid, child: child.pid}}));
        child.unref();
        test('owned_fixture', async () => {{
            if ({json.dumps(outcome)} === 'timeout') await new Promise(r => setTimeout(r, 60000));
            assert.equal({json.dumps(outcome)} === 'fail', false);
        }});
    """
    worktree = _worktree(tmp_path, {"web/tests/owned.test.js": textwrap.dedent(body)})
    stranger = subprocess.Popen(
        [sys.executable, "-c", "import time; print('ready', flush=True); time.sleep(120)",
         str(worktree / "unrelated.android.service")],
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
    monkeypatch.chdir(worktree)
    try:
        assert stranger.stdout.readline().strip() == "ready"
        result = pn.run_node_tests(".", ".", 2 if outcome == "timeout" else 30, 8000)
        assert not broad_queries, "preflight rediscovered process ownership from command-line text"
        assert stranger.poll() is None, "an unrelated process was killed because its argv named a path"
        assert pid_file.exists(), "the owned fixture never ran"
        owned = json.loads(pid_file.read_text(encoding="utf-8"))
        deadline = time.monotonic() + 10
        while any(pid_is_alive(pid) for pid in owned.values()) and time.monotonic() < deadline:
            time.sleep(0.05)
        assert not any(pid_is_alive(pid) for pid in owned.values()), "an owned worker or orphan survived"
        if outcome == "timeout":
            assert result["returncode"] is None and "timed out" in result["error"]
        elif outcome == "fail":
            assert result["returncode"] not in (0, None) and "NODE_TESTS_FAILED" in result["error"]
        else:
            assert result["returncode"] == 0 and result["error"] is None
    finally:
        if pid_file.exists():
            for pid in json.loads(pid_file.read_text(encoding="utf-8")).values():
                if pid_is_alive(pid):
                    force_kill_pid(pid)
        stranger.terminate()
        stranger.wait(timeout=10)
        stranger.stdout.close()


@requires_node
def test_node_containment_unknown_remains_a_hard_block(tmp_path, monkeypatch):
    from ouroboros.process_containment import ProcessContainer

    original_reap = ProcessContainer.reap

    def reap_with_unknown(container):
        original_reap(container)
        return "the live process table could not be enumerated"

    monkeypatch.setattr(ProcessContainer, "reap", reap_with_unknown)
    worktree = _worktree(tmp_path, {"web/tests/ok.test.js": _PASSING_TEST})
    result = pn.run_node_tests(worktree, tmp_path / "t", 30, 8000)
    assert result["returncode"] == 0
    assert "PREFLIGHT_CONTAINMENT_FAILED" in result["error"]
    assert "could not be enumerated" in result["error"]
    # The runner keys tree retention on this field, not on the rendered text.
    assert result["reap_error"] == "the live process table could not be enumerated"


@requires_node
def test_both_runners_run_a_selected_node_floor_alone_and_every_web_test_without_one(tmp_path, monkeypatch):
    """#5253 on real Node: the floor `test_selection.node_scope` names runs green beside a red sentinel, which
    only the whole lane (no list) reaches, in the gate's lane and in the CLI's."""
    import importlib.util

    from ouroboros.test_selection import NODE_FLOOR_TESTS

    floor = tuple(sorted(NODE_FLOOR_TESTS))
    worktree = _worktree(tmp_path, {**{f"web/{path}": _PASSING_TEST for path in floor},
                                    "web/tests/sentinel.test.js": _FAILING_TEST})
    narrow = pn.run_node_tests(worktree, tmp_path / "floor", 120, 8000, floor)
    assert (narrow["files"], narrow["returncode"], narrow["error"], narrow["ran"]) == (len(floor), 0, None, list(floor))
    whole = pn.run_node_tests(worktree, tmp_path / "whole", 120, 8000)
    assert whole["files"] == len(whole["ran"]) == len(floor) + 1 and "boom_marker_test" in whole["error"]
    spec = importlib.util.spec_from_file_location("node_floor_cli", REPO_ROOT / "scripts" / "run_tests.py")
    cli = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli)
    monkeypatch.setattr(cli, "REPO", worktree)
    assert cli._node_lane(floor)[0] == 0
    assert cli._node_lane()[0] != 0


def test_only_exactly_the_files_a_green_lane_proved_stand_for_those_a_workload_names():
    """#5253: an exit 0 is no claim about which web tests ran; the gate matches the files the lane proved (its argv's)
    to the workload's, so a floor in place of every web test, as many files but another, or none block."""
    floor = ["tests/a.test.js", "tests/b.test.js"]
    green = {"returncode": 0, "error": None, "reap_error": ""}
    assert pn.node_scope_error({**green, "ran": floor[::-1]}, tuple(floor)) == ""  # the order is no claim
    assert pn.node_scope_error(None, ()) == pn.node_scope_error({**green, "ran": floor}, None) == ""  # nothing owed
    for result, owed in (({**green, "ran": floor}, [*floor, "tests/c.test.js"]),  # a floor for every web test
                         ({**green, "ran": ["tests/a.test.js", "tests/x.test.js"]}, floor),  # as many, another file
                         (green, floor), (None, floor)):  # an exit 0 that names no file; no lane at all
        assert pn.node_scope_error(result, owed).startswith("⚠️ PRE_PUSH_TEST_ERROR: PREFLIGHT_NODE_SCOPE"), result


def _git(repo: pathlib.Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=str(repo), check=True, capture_output=True, text=True)


def _gate_repo(tmp_path: pathlib.Path) -> pathlib.Path:
    """Tiny committed repo the hermetic gate accepts (pytest suite, no web tests)."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "checkout", "-b", "ouroboros")
    (repo / "pytest.ini").write_text(
        "[pytest]\nmarkers =\n    serial: serial-pass marker\n", encoding="utf-8"
    )
    (repo / "tests").mkdir()
    (repo / "tests" / "test_ok.py").write_text("def test_ok():\n    assert True\n", encoding="utf-8")
    _git(repo, "add", ".")
    subprocess.run(
        ["git", "-c", "user.name=Test", "-c", "user.email=test@example.com", "commit", "-m", "init"],
        cwd=str(repo), check=True, capture_output=True, text=True,
    )
    return repo


def _stub_pytest_passes(monkeypatch, calls, nodes=None):
    """Neutralise the pytest side so these tests are about the node lane only
    (same seams tests/test_preflight_runner.py's `stub_passes` documents); ``nodes`` collects each
    pass's carried Node."""
    from ouroboros import preflight_runner as pr

    monkeypatch.setattr(pr, "_verify_preflight_plugins", lambda *a, **k: [])
    monkeypatch.setattr(pr, "observed_worker_ids", lambda *a, **k: {"gw0", "gw1"})

    def _fake_pass(agent_python, worktree, temp_root, args, timeout, node=None):
        calls.append(list(args))
        if nodes is not None:
            nodes.append(node)
        return (0, "", "")

    monkeypatch.setattr(pr, "_execute_pytest_pass", _fake_pass)


@requires_node
def test_gate_blocks_on_the_candidate_worktrees_web_tests(tmp_path, monkeypatch):
    """The glob runs against the ASSEMBLED candidate: an uncommitted failing
    web test activates the lane. The pytest passes run beside its red, asked again
    alone, and the commit it started from has no such test: the change broke it."""
    from ouroboros import preflight_runner as pr

    repo = _gate_repo(tmp_path)
    (repo / "web" / "tests").mkdir(parents=True)
    (repo / "web" / "package.json").write_text(json.dumps({"type": "module"}), encoding="utf-8")
    (repo / "web" / "tests" / "boom.test.js").write_text(_FAILING_TEST, encoding="utf-8")
    calls = []
    _stub_pytest_passes(monkeypatch, calls)

    result = pr.run_hermetic_pytest(repo, timeout=120, phase=pr.PRE_COMMIT_PHASE)

    assert result is not None and "NODE_TESTS_FAILED" in result
    broken = result[result.index("BROKEN BY THIS CHANGE (1)"):]
    assert "web/tests/boom.test.js::boom_marker_test" in broken and "without the change: no such test" in broken
    assert len(calls) == 2, "a red Node lane must not hide what the passes would say"


@requires_node
def test_gate_runs_node_then_both_pytest_passes_when_green(tmp_path, monkeypatch):
    """Capability preservation: a green node lane hands over to the unchanged
    two-pass pytest split instead of replacing or reordering it."""
    from ouroboros import preflight_runner as pr

    repo = _gate_repo(tmp_path)
    (repo / "web" / "tests").mkdir(parents=True)
    (repo / "web" / "package.json").write_text(json.dumps({"type": "module"}), encoding="utf-8")
    (repo / "web" / "tests" / "ok.test.js").write_text(_PASSING_TEST, encoding="utf-8")
    calls = []
    _stub_pytest_passes(monkeypatch, calls)

    assert pr.run_hermetic_pytest(repo, timeout=120) is None
    assert len(calls) == 2, "both pytest passes must still run after a green node lane"


def test_the_pytest_passes_run_the_node_the_lane_ran_and_none_without_a_lane(tmp_path, monkeypatch):
    """The lane's Node is carried to both passes, so a test's own `node` children run it, never another Node only
    named for the environment; with no lane (no web tests) nothing is carried and nothing is resolved by running."""
    from ouroboros import preflight_runner as pr

    nodes = []
    _stub_pytest_passes(monkeypatch, [], nodes)
    lane_node = str(tmp_path / "lane-bin" / "node")  # absolute on every OS (`/lane` is `D:\\lane` on Windows); never run
    ran = {"files": 1, "node": lane_node, "returncode": 0, "error": None, "reap_error": "", "execution": "executed"}
    for name, lane, carried in (("lane", ran, lane_node), ("inactive", None, None)):
        nodes.clear()
        monkeypatch.setattr(pr, "run_node_tests", lambda *_a, lane=lane: lane)
        (tmp_path / name).mkdir()
        assert pr.run_hermetic_pytest(_gate_repo(tmp_path / name), timeout=120) is None
        assert nodes == [carried, carried]
    env = pr._preflight_env(tmp_path / "gate", tmp_path / "gate" / "repo", create=False, workers=1, node=lane_node)
    assert env["PATH"].split(os.pathsep)[0] == os.path.dirname(lane_node)  # named first, not run to decide


# ── Orchestration: the gate runs the lane on the CANDIDATE tree ───────


def test_gate_import_and_call_site_are_wired():
    """`run_hermetic_pytest` calls the lane by its module-level name (so tests
    and operators can stub `preflight_runner.run_node_tests`), after candidate
    assembly and before the pass loop."""
    import inspect

    from ouroboros import preflight_runner as pr

    assert pr.run_node_tests is pn.run_node_tests
    source = inspect.getsource(pr._run_hermetic_pytest)
    assert source.index("_assemble_live_source(") < source.index("run_node_tests(") < source.index("for spec in runs:")
    assembly = inspect.getsource(pr._assemble_live_source)
    assert assembly.index("_copy_untracked(repo, worktree)") < assembly.index("source_evidence(")


# ── CI parity ─────────────────────────────────────────────────────────


def _ci_job_block(job: str) -> str:
    ci = (REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    block = re.search(
        rf"^  {re.escape(job)}:\n(.*?)(?=^  [A-Za-z0-9_-]+:$|\Z)",
        ci, re.MULTILINE | re.DOTALL,
    )
    assert block, f"ci.yml has no `{job}:` job"
    return block.group(1)


@pytest.mark.parametrize("job", ["quick-test", "full-test-runs"])
def test_each_ci_job_runs_the_node_suite_the_gate_runs(job):
    """Both CI jobs run the gate's own Node lane (`candidate_node_tests` over the
    module's WEB_DIR/TESTS_GLOB) through the owned runner, so the three surfaces
    (gate, CI, web/package.json) cannot drift apart silently."""
    block = _ci_job_block(job)
    assert block.count(_NODE_STEP) == 1, f"{job} does not run the gate's node suite exactly once"
    # ...and the job declares the provisioning contract, so a node regression
    # there is a loud failure instead of silent real-spawn skips.
    assert f'{_REQUIRE_NODE_ENV}: "1"' in block


def test_full_test_provisions_node_pinned_by_sha():
    block = _ci_job_block("full-test-runs")
    setup = re.search(r"uses: actions/setup-node@([0-9a-f]{40})", block)
    assert setup, "full-test must provision node via a SHA-pinned actions/setup-node"
    assert "node-version: '22'" in block


def test_package_json_script_matches_the_gate_glob():
    package = json.loads((REPO_ROOT / pn.WEB_DIR / "package.json").read_text(encoding="utf-8"))
    assert package["scripts"]["test"] == f"node --test {pn.TESTS_GLOB}"


# ── ESLint second layer (owner decision D-13 = A) ─────────────────────
#
# The gate keeps the dependency-free acorn walker (web/tests/no_undef.test.js);
# CI additionally runs ESLint's `no-undef` as an independent second opinion.
# Everything a registry move could change is pinned: the step itself, the
# frozen install, the exact versions, and the one-rule config.

_ESLINT_STEP = "run: cd web && npm ci --no-audit --no-fund && npm run lint:undef"
_NODE_STEP = "run: python scripts/run_tests.py --node"


def test_the_eslint_second_layer_runs_wherever_the_node_suite_gates():
    import yaml

    lint = _ci_job_block("lint")
    assert lint.count(_ESLINT_STEP) == 1, "the lint job does not run the ESLint no-undef layer exactly once"
    for job in ("quick-test", "full-test-runs"):
        assert _ESLINT_STEP not in _ci_job_block(job), f"{job} duplicates the lint job's ESLint layer"
    # A second layer is only a second opinion when the first still runs: the lint job is admitted
    # on every event that admits the Node suite, and a release requires both.
    jobs = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))["jobs"]
    assert jobs["lint"]["if"] == jobs["full-test-runs"]["if"]
    assert {"lint", "full-test"} <= set(jobs["release"]["needs"])
    assert "shell: bash" in lint.split(_ESLINT_STEP)[0].rsplit("- name:", 1)[-1]


def test_the_eslint_layer_is_exact_pinned_and_lockfile_frozen():
    """`npm ci` refuses to run without a lockfile that matches package.json, so
    the committed lockfile plus exact (no `^`/`~`) devDependency versions make
    the CI verdict independent of what the registry serves tomorrow."""
    web = REPO_ROOT / pn.WEB_DIR
    package = json.loads((web / "package.json").read_text(encoding="utf-8"))
    dev = package["devDependencies"]
    assert set(dev) == {"eslint", "globals"}, "the layer needs eslint and its globals tables, nothing else"
    for name, version in dev.items():
        assert re.fullmatch(r"\d+\.\d+\.\d+", version), f"{name} is not exact-pinned: {version!r}"
    assert package["scripts"]["lint:undef"] == "eslint --max-warnings=0 app.js theme.js early_looks.js modules tests"
    lock = json.loads((web / "package-lock.json").read_text(encoding="utf-8"))
    assert lock["lockfileVersion"] >= 3
    for name, version in dev.items():
        assert lock["packages"][f"node_modules/{name}"]["version"] == version, (
            f"package-lock.json resolves {name} to a version other than the pinned one"
        )
    # An installed tree must never dirty the checkout (build_repo_bundle.py refuses a dirty tree).
    assert "web/node_modules/\n" in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")


def test_the_eslint_config_carries_only_no_undef_over_the_gate_scope():
    """One rule, so a divergence between the two layers is a scope-model bug in
    one of them and never a style disagreement; the same file scope and the
    same by-design vendored globals as the acorn walker."""
    config = (REPO_ROOT / pn.WEB_DIR / "eslint.config.js").read_text(encoding="utf-8")
    rules = re.findall(r"rules:\s*\{([^}]*)\}", config)
    assert rules, "eslint.config.js declares no rules"
    for body in rules:
        assert re.findall(r"'([a-z-]+)'\s*:", body) == ["no-undef"], body
    assert "files: ['app.js', 'modules/**/*.js']" in config
    # The classic scripts a page runs before its first paint are linted as the scripts they are, like the walker reads it.
    assert re.search(r"files: \['theme\.js', 'early_looks\.js'\],\s*languageOptions: \{[^}]*sourceType: 'script'", config)
    assert "globals.browser" in config and "globals.es2022" in config
    for name in ("Chart", "marked", "DOMPurify", "mermaid", "hljs"):
        assert f"{name}: 'readonly'" in config, f"vendored <script> global {name} missing from the ESLint layer"
    # ...and the first layer is still there: ESLint is a second opinion, not a replacement.
    assert (REPO_ROOT / pn.WEB_DIR / "tests" / "no_undef.test.js").is_file()


@requires_node
def test_node_options_cannot_green_a_red_suite(tmp_path, monkeypatch):
    """Adversarial repro (wave 1): an inherited NODE_OPTIONS test filter
    (--test-name-pattern matching nothing) used to exit 0 on a red suite.
    The lane scrubs NODE_OPTIONS exactly as the pytest lane scrubs PYTEST_*."""
    worktree = _worktree(tmp_path, {
        "web/tests/boom.test.js": _FAILING_TEST,
    })
    monkeypatch.setenv("NODE_OPTIONS", "--test-name-pattern=__no_such_test__")

    result = pn.run_node_tests(worktree, tmp_path / "t", 120, 8000)

    assert result["returncode"] not in (0, None)
    assert "NODE_TESTS_FAILED" in result["error"]
    # The suite genuinely EXECUTED and named its red test — the scrub, not an
    # option-rejection exit, produced the failure (wave-2 hardening).
    assert "boom_marker_test" in result["error"]
