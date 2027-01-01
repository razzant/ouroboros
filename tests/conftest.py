# tests/conftest.py — shared pytest fixtures for the Ouroboros test suite.
#
# Loaded automatically by pytest before any test module runs.
# Cross-module helpers that are not pytest fixtures (e.g. SDK mock, extension
# runtime cleanup) live in ``tests/_shared.py`` instead.
import asyncio
import functools
import gc
import json
import os
import pathlib
import shutil
import runpy
import subprocess
import sys
import tempfile
import threading
import time

_PYTEST_DATA_DIR = None
_PYTEST_ROOT = None
# Empty in an explicit live-DATA run, which installs no disposable defaults.
_PYTEST_DEFAULTS: dict = {}
# The retained short root of scripts/safe_test.py; each pytest controller claims a
# fresh basetemp beneath it in pytest_configure. Empty for bare pytest.
#
# Every pytest process of a run under it — controller, xdist worker, a nested run
# that inherits this environment — creates its session root as a SIBLING directly
# beneath it and redirects its temp directory into that root. Bare pytest keeps the
# invoking temp directory instead: no launcher vouches for a short parent there, and
# a root made beneath an inherited, already redirected TMPDIR would add one level per
# process generation until socket paths pass the AF_UNIX limit (104 bytes on macOS).
_SAFE_TEMP_ROOT = os.environ.get("OUROBOROS_TEST_TEMP_ROOT", "")


# Repo root for a live-DATA run, which has no pytest data dir to hang it off. Created lazily,
# so the hermetic lane never creates an unused temp dir.
_PYTEST_REPO_FALLBACK = None
_NEVER_INHERITED = ("OUROBOROS_MANAGED_BY_LAUNCHER", "OUROBOROS_MANAGED_REPO_DIR",
                    "OUROBOROS_REVIEW_RUN_CAP_USD", "OUROBOROS_CLAUDEXOR_ATTACH_HOME", "OUROBOROS_GIT")
if os.environ.get("OUROBOROS_ALLOW_LIVE_DATA_TESTS") != "1":
    _LIVE_DATA_ROOT = (
        os.environ.get("OUROBOROS_TEST_LIVE_DATA_ROOT")
        or os.environ.get("OUROBOROS_DATA_DIR")
        or str(pathlib.Path.home() / "Ouroboros" / "data")
    )
    # Run the stdlib-only helper by path: no package/config import may precede
    # this boundary, including pytest plugins loaded from test modules.
    _PYTEST_ROOT = pathlib.Path(tempfile.mkdtemp(
        prefix="p" if _SAFE_TEMP_ROOT else "ouroboros-pytest-", dir=_SAFE_TEMP_ROOT or None))
    if not _SAFE_TEMP_ROOT:  # no launcher releases a bare run's root: a commit gate does (ouroboros/test_scratch_custody.py)
        (_PYTEST_ROOT / ".ouroboros-test-owner.json").write_text(
            json.dumps({"pid": os.getpid(), "inode": _PYTEST_ROOT.stat().st_ino}), encoding="utf-8")
    _environment = runpy.run_path(str(pathlib.Path(__file__).resolve().parents[1]
                                    / "ouroboros" / "test_environment.py"))
    _PYTEST_DEFAULTS = _environment["isolated_environment"](
        _PYTEST_ROOT, _PYTEST_ROOT / "data" / "repo", source={},
    )
    _environment["declare_scratch"](_PYTEST_ROOT, "pytest-session")
    if _SAFE_TEMP_ROOT and os.environ.get("PYTHONPYCACHEPREFIX"):
        # One bytecode prefix per RUN, the owner's, warmed once (ouroboros/test_bytecode.py) and read by
        # every controller, worker and child of it; a session prefix of its own would start cold again.
        _PYTEST_DEFAULTS["PYTHONPYCACHEPREFIX"] = os.environ["PYTHONPYCACHEPREFIX"]
    if not _SAFE_TEMP_ROOT:
        for _key in ("TMPDIR", "TEMP", "TMP", "PYTEST_DEBUG_TEMPROOT"):
            _PYTEST_DEFAULTS.pop(_key, None)
    # Bare pytest retains explicitly supplied lane/provider controls (integration
    # CI needs them). safe_test.py and preflight scrub the whole owner environment.
    # HOME is already disposable. Leave Deliverables home-derived so tests that
    # select their own HOME/user-files jail do not inherit an unrelated pin.
    _PYTEST_DEFAULTS["OUROBOROS_DELIVERABLES_ROOT"] = ""
    # xdist supplies basetemp under the controller's session tree, alongside (not
    # beneath) each worker's own sibling root. Fence their common parent: the
    # launcher's root under safe_test, the invoking temp directory otherwise.
    _PYTEST_DEFAULTS["GIT_CEILING_DIRECTORIES"] = str(_PYTEST_ROOT.parent)
    # A commit gate's process already reads that run's verified copy of the managed packages as its user site
    # (ouroboros/preflight_packages.py): its children keep that one, whatever PYTHONPATH they set, and no other.
    if _managed_base := _environment["active_managed_user_base"](sys.modules.get("site")):
        _PYTEST_DEFAULTS["PYTHONUSERBASE"] = _managed_base
        del _PYTEST_DEFAULTS["PYTHONNOUSERSITE"]
    os.environ.update(_PYTEST_DEFAULTS)
    # Run identities, never lane controls: launcher authority, the isolated review's run cap /
    # attach-only engine selection (no test reaches a host engine) and the host's chosen Git.
    for _key in _NEVER_INHERITED:
        os.environ.pop(_key, None)
    # Start as a plain test process, without a worker's role, background UI translation or a
    # server's pin of its own work roots. Tests may still request each explicitly in a child env.
    for _key in ("OUROBOROS_IN_WORKER", "OUROBOROS_UI_LANGUAGE", "OUROBOROS_WORK_ROOT_BASIS"):
        os.environ.pop(_key, None)
    os.environ["OUROBOROS_TEST_LIVE_DATA_ROOT"] = _LIVE_DATA_ROOT
    _PYTEST_DATA_DIR = pathlib.Path(os.environ["OUROBOROS_DATA_DIR"])
    if _SAFE_TEMP_ROOT:
        # pytest's capture already cached the inherited directory before this ran.
        tempfile.tempdir = os.environ["TMPDIR"]
    sys.pycache_prefix = os.environ["PYTHONPYCACHEPREFIX"]

import pytest
pytest.register_assert_rewrite("tests.ui_media_delivery_smoke", "tests._unix_computer_use")
pytest_plugins = ["tests.browser_lane", "tests.ci_evidence", "tests.default_lane"]


# Provider-catalog class state and its snapshot/restore live in tests/_shared.py,
# so a spawned child reuses them without importing this module's isolation boundary.
from tests._shared import (  # noqa: E402
    _PROVIDER_CATALOG_PRISTINE, _provider_catalog_snapshot, _restore_provider_catalog, offline_provider_catalog,
)
from tests import _own_signals, _test_folders  # noqa: E402


def _provider_catalog_class():
    """The real ``LLMClient``, found from the capability mixin that owns the catalog state.

    Not ``ouroboros.llm.LLMClient`` read blindly: a test may monkeypatch that name with a
    stand-in (a function, a fake class), and its patch can still be in force when the
    autouse teardown below runs.
    """
    module = sys.modules.get("ouroboros.llm_capability_policy")
    mixin = getattr(module, "_CapabilityPolicyMixin", None)
    if mixin is None:
        return None
    current = getattr(sys.modules.get("ouroboros.llm"), "LLMClient", None)
    if isinstance(current, type) and current.__module__ == "ouroboros.llm" and issubclass(current, mixin):
        return current
    real = [cls for cls in mixin.__subclasses__()
            if cls.__name__ == "LLMClient" and cls.__module__ == "ouroboros.llm"]
    return real[-1] if real else None


_FUNCTION_JOB_BIRTHS = pytest.StashKey()


@pytest.fixture(autouse=True)
def _record_function_job_births(request):
    """Bound the idle recheck to the ordinary function fixture interval, not ownership."""
    if sys.platform != "win32" or not _PYTEST_POPEN_PATCHED:
        yield
        return
    children = _test_folders.custody.children
    start = len(children)
    try:
        yield
    finally:
        # A nested in-process run can replace the birth list; never use its indices.
        if children is _test_folders.custody.children and start < len(children):
            request.node.stash[_FUNCTION_JOB_BIRTHS] = children, slice(start, len(children))


@pytest.fixture(autouse=True)
def _provider_catalog_state_returns():
    """Hand `LLMClient`'s provider-catalog class state back as the test found it.

    A class not yet imported when the test started is found pristine; a test
    that imports it and fetches gives the empty caches back, and the catalogue
    a clean fetch recorded at the worker-shared data root, which any later test
    would adopt, returns to what the test found.
    """
    cls = _provider_catalog_class()
    saved = _provider_catalog_snapshot(cls) if cls is not None else None
    record = _PYTEST_DATA_DIR / "state" / "openrouter_models.json" if _PYTEST_DATA_DIR is not None else None
    recorded = record.read_bytes() if record is not None and record.is_file() else None
    yield
    cls = _provider_catalog_class()
    if cls is not None:
        _restore_provider_catalog(cls, saved if saved is not None else _PROVIDER_CATALOG_PRISTINE)
    if record is not None and recorded is None:
        record.unlink(missing_ok=True)
    elif record is not None and (not record.is_file() or record.read_bytes() != recorded):
        record.write_bytes(recorded)


_CLOCK_CHECKED: set = set()  # module names whose bound clock a test has already been started on


def _give_late_imports_the_real_clock() -> None:
    """Give every product module imported since the last check the clock ``deadline_utils`` defines.

    Sixteen modules bind that clock by name (``from ouroboros.deadline_utils import utc_now``) and keep whatever
    stood there at their first import; some twenty tests replace it on ``deadline_utils``. A module first imported
    inside one of them kept the test's clock for the rest of the process: ``capability_evidence`` then read every
    stored refusal and density witness as expired in every later test of the worker (the cache life table found
    it). A name a product module itself defines (``ouroboros.utils.utc_now``) is left alone."""
    real = getattr(sys.modules.get("ouroboros.deadline_utils"), "utc_now", None)
    if getattr(real, "__module__", "") != "ouroboros.deadline_utils":
        return  # not imported yet, or a replacement still stands: nothing to hand out
    for name in set(sys.modules) - _CLOCK_CHECKED:
        _CLOCK_CHECKED.add(name)
        module = sys.modules.get(name)
        bound = getattr(module, "utc_now", None) if name.startswith(("ouroboros.", "supervisor.")) else None
        if bound is not None and bound is not real and not str(getattr(bound, "__module__", "")).startswith(
                ("ouroboros", "supervisor")):
            module.utc_now = real


@pytest.fixture(autouse=True)
def _late_imports_keep_the_real_clock():
    """Before each test (the last one's patches are undone by then): ``_give_late_imports_the_real_clock``."""
    _give_late_imports_the_real_clock()
    yield


@pytest.fixture(autouse=True)
def _this_process_knows_its_own_birth():
    """A process keeps its own birth from the system's first answer, and on Windows its first lock asks. Each test starts
    with the real answer known, so neither a guard that denies process calls nor a fake reader meets that question."""
    from ouroboros.process_identity import own_kernel_birth

    own_kernel_birth()


@pytest.fixture(autouse=True)
def _no_earlier_tests_keys_hide_words_here():
    """A process keeps the keys it last read from Settings, to hide them in its logs: an earlier test's made-up key can be
    an ordinary word in this one's."""
    if (redaction := sys.modules.get("ouroboros.redaction")) is not None:
        redaction._LOG_KEYS = (), frozenset()


# Product modules that bind, at their first import, a name some tests replace at its source: ``remote_engines``
# names ``gateways.claudexor.ClaudexorGateway`` as a base in a class statement, and four Host Service door modules
# import ``host_service._authenticated``; ``park_confirmation`` imports ``task_results.write_task_result``. A first
# import under such a replacement failed (a function or an instance as a base) or kept the stand-in after the test's
# own patch was undone, in every later test of that process (#5071, #5115, #5086; a stand-in writer left a later
# park's card ``running``, #5199). A name rebound after the fact would not reach an already built class.
_FIRST_IMPORT_BINDERS = ("ouroboros.remote_engines", "ouroboros.gateway.host_call", "ouroboros.gateway.host_notify",
                         "ouroboros.gateway.host_project_notice", "ouroboros.gateway.host_sign_in",
                         "supervisor.park_confirmation")


@pytest.fixture(autouse=True, scope="session")
def _first_import_binders_bind_the_real_names():
    """Import those modules, and build the work engine's cached gateway class (its first build fixes its base),
    once per test process after its roots are isolated and before any test's own fixtures replace a name. Only a
    process that runs a test pays for it: never collection, never the xdist controller. Its value is the list it
    imported, for tests/test_conftest_binding_guard.py."""
    import importlib.util

    from ouroboros.execution_domain import _work_gateway_class

    # /api/state can first reach server_process through server_liveness under a test's data root;
    # server_restart then copies that root even after the environment has been restored (#5069).
    # Minimal nested pytest sessions deliberately have no uvicorn (tests/_shared.py: SUITE).
    binders = _FIRST_IMPORT_BINDERS
    if importlib.util.find_spec("uvicorn") is not None:
        binders += ("ouroboros.server_process",)
    for name in binders:
        importlib.import_module(name)
    _work_gateway_class()
    yield binders


@pytest.fixture
def provider_catalog_offline(monkeypatch):
    """Keep the window probe local: no live catalog fetch for this test.

    Yields the state as found, keyed by `LLMClient` attribute name, so a test can
    pin that a preparation leaves exactly these caches untouched.
    """
    with offline_provider_catalog(monkeypatch) as saved:
        yield saved


@pytest.fixture(scope="session")
def ui_candidate_checkout(tmp_path_factory):
    """One origin-proof copy of this checkout for the session's host UI cases.

    `direct_server_with_data` enters `case_checkout` over it, so each case keeps its own custody,
    data, ports and processes; copying, the final source check and proven-teardown retirement
    stay `candidate_checkout`'s own (tests/candidate_checkout.py).
    """
    if os.environ.get("OUROBOROS_RUN_UI_SMOKE") != "1":
        pytest.skip("set OUROBOROS_RUN_UI_SMOKE=1 to run browser UI smoke")
    from tests.candidate_checkout import candidate_checkout

    with candidate_checkout(pathlib.Path(__file__).resolve().parents[1],
                            tmp_path_factory.mktemp("ui-candidate") / "repo", origin_proof=True) as owner:
        yield owner


@pytest.fixture
def preflight_timeout_diagnostics(request, monkeypatch, tmp_path):
    """Observe the Windows nested-pytest timeout without changing its gate."""
    import faulthandler
    import json
    from ouroboros import preflight_runner
    from ouroboros.platform_layer import collect_descendant_pids
    from tests import stack_samples

    from ouroboros.test_evidence import diagnostic_directory
    trace_dir = diagnostic_directory(tmp_path / "preflight-diagnostics", "preflight-" + request.node.name)

    def install(*, dump_after=90):
        trace_dir.mkdir(exist_ok=True)
        original_probe = preflight_runner.install_worker_probe
        original_kill = preflight_runner._terminate_preflight_tree

        def probe(temp_root, *args, **kwargs):
            module = original_probe(temp_root, *args, **kwargs)
            path = preflight_runner.probe_dir(temp_root) / (module + ".py")
            # GIL-held stack samples (tests/stack_samples.py says what they cannot see), each
            # process's in its own file beside its event log: one writer per file, whole lines.
            shutil.copyfile(stack_samples.__file__, path.with_name(module + "_samples.py"))
            with path.open("a", encoding="utf-8") as stream:
                stream.write(f'''
import atexit, json, sys, time
from {module}_samples import start as _start_samples
_trace = open({str(trace_dir)!r} + "/" + str(os.getpid()) + ".log", "a", encoding="utf-8")
def _trace_event(event, **facts):
    _trace.write(json.dumps(dict(event=event, pid=os.getpid(), ppid=os.getppid(),
        worker=os.environ.get("PYTEST_XDIST_WORKER", "controller"),
        monotonic=time.monotonic(), **facts)) + "\\n")
    _trace.flush()
_trace_event("probe_import", stdout_fd=sys.stdout.fileno(), stderr_fd=sys.stderr.fileno())
_stop_samples = _start_samples({str(trace_dir)!r} + "/" + str(os.getpid()) + ".samples", {dump_after!r})
def _trace_exit():
    try:
        _trace_event("atexit")
    finally:  # A failed event write still stops and joins the sampler.
        _stop_samples()
atexit.register(_trace_exit)
def pytest_sessionstart(session):
    _trace_event("sessionstart")
def pytest_sessionfinish(session, exitstatus):
    _trace_event("sessionfinish", exitstatus=int(exitstatus))
def pytest_unconfigure(config):
    _trace_event("unconfigure")
def pytest_testnodedown(node, error):
    _trace_event("worker_down", gateway=node.gateway.id, error_type=type(error).__name__)
''')
            return module

        def before_kill(proc, temp_root):
            try:
                facts = {"event": "before_kill", "pid": proc.pid,
                         "monotonic": time.monotonic(), "returncode": proc.poll(),
                         "descendant_pids": collect_descendant_pids(proc.pid)}
                for name in ("stdout", "stderr"):
                    stream = getattr(proc, name)
                    reader = getattr(proc, name + "_thread", None)
                    facts[name] = {"closed": stream.closed if stream else None,
                                   "fd": stream.fileno() if stream and not stream.closed else None,
                                   "reader_alive": reader.is_alive() if reader else None}
                with (trace_dir / "parent.log").open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(facts) + "\n")
                    stream.flush()
                    faulthandler.dump_traceback(file=stream)
            except Exception as exc:
                print(f"preflight diagnostic capture failed: {type(exc).__name__}")
            finally:
                original_kill(proc, temp_root)

        monkeypatch.setattr(preflight_runner, "install_worker_probe", probe)
        monkeypatch.setattr(preflight_runner, "_terminate_preflight_tree", before_kill)
        return trace_dir

    if sys.platform == "win32" and request.node.name == "test_hermetic_pytest_applies_candidate_diff_and_scrubs_live_env":
        install()
    yield install
    if trace_dir.exists():
        for path in sorted([*trace_dir.glob("*.log"), *trace_dir.glob("*.samples")]):
            print(f"\npreflight diagnostic {path.name}:\n{path.read_text(encoding='utf-8')}")

_ORIGINAL_POPEN_INIT = subprocess.Popen.__init__
_PYTEST_CHILD_LIVE_ROOT = os.environ.get("OUROBOROS_TEST_LIVE_DATA_ROOT", "")
_PYTEST_POPEN_PATCHED = False


def _isolated_child_env(value) -> dict:
    from ouroboros.process_containment import CONTAINMENT_ENV_PREFIX
    from ouroboros.test_parallelism import NESTED_WORKERS_ENV, nested_workers

    child_env = dict(value)
    synthetic_home = (child_env.get("HOME") or child_env.get("USERPROFILE"))
    synthetic_home = synthetic_home and synthetic_home != _PYTEST_DEFAULTS["HOME"]
    home_defaults = {"HOME", "USERPROFILE", "OUROBOROS_APP_ROOT", "OUROBOROS_REPO_DIR",
                     "OUROBOROS_SUBAGENT_PROJECTS_ROOT", "OUROBOROS_SUBAGENT_WORKTREE_ROOT",
                     "OUROBOROS_DELIVERABLES_ROOT", "GIT_CONFIG_GLOBAL", "GIT_CONFIG_NOSYSTEM"}
    empty_controls = {"PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX", "PYTHONNOUSERSITE"}
    for key, default_value in _PYTEST_DEFAULTS.items():
        if key == "PYTHONDONTWRITEBYTECODE" and key not in child_env and "PYTHONPYCACHEPREFIX" in child_env:
            continue  # Explicit cache selection may intentionally exercise bytecode writes.
        if synthetic_home and key in home_defaults:
            continue  # A test explicitly selected its own synthetic HOME semantics.
        if key not in child_env or (not child_env[key] and key not in empty_controls):
            child_env[key] = default_value
    if not value.get("OUROBOROS_SETTINGS_PATH"):
        child_env["OUROBOROS_SETTINGS_PATH"] = str(
            pathlib.Path(child_env["OUROBOROS_DATA_DIR"]) / "settings.json")
    for key in _NEVER_INHERITED:
        child_env.pop(key, None)
    if os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT"):  # the outer owner's durable evidence
        child_env.setdefault("OUROBOROS_TEST_EVIDENCE_ROOT", os.environ["OUROBOROS_TEST_EVIDENCE_ROOT"])
    child_env["OUROBOROS_PYTEST_ACTIVE"] = "1"
    child_env["OUROBOROS_TEST_LIVE_DATA_ROOT"] = _PYTEST_CHILD_LIVE_ROOT
    # Custom env={} must retain every outer owner's attribution. Otherwise a
    # test child that changes its process group escapes the owner's token scan.
    child_env.update({key: value for key, value in os.environ.items()
                      if key.startswith(CONTAINMENT_ENV_PREFIX)})
    child_env.update(_test_folders.child_env())
    child_env[NESTED_WORKERS_ENV] = str(nested_workers(child_env))
    child_env["PYTEST_XDIST_AUTO_NUM_WORKERS"] = child_env[NESTED_WORKERS_ENV]
    return child_env


def _install_pytest_child_isolation() -> None:
    """Keep the disposable data root when a test scrubs a child env."""
    global _PYTEST_POPEN_PATCHED
    if _PYTEST_DATA_DIR is None or _PYTEST_POPEN_PATCHED:
        return

    @functools.wraps(_ORIGINAL_POPEN_INIT)
    def isolated_init(self, *args, **kwargs):
        from ouroboros.test_parallelism import bounded_test_command

        positional = list(args)
        if len(positional) > 10:
            positional[10] = _isolated_child_env(os.environ if positional[10] is None else positional[10])
            env = positional[10]
        else:
            kwargs["env"] = _isolated_child_env(os.environ if kwargs.get("env") is None else kwargs["env"])
            env = kwargs["env"]
        if positional:
            positional[0] = bounded_test_command(_own_signals.command(positional[0]), env)
        elif "args" in kwargs:
            kwargs["args"] = bounded_test_command(_own_signals.command(kwargs["args"]), env)
        _ORIGINAL_POPEN_INIT(self, *positional, **kwargs)
        _test_folders.note_child(self, positional, kwargs)

    subprocess.Popen.__init__ = isolated_init
    _PYTEST_POPEN_PATCHED = True


def _restore_pytest_child_isolation() -> None:
    global _PYTEST_POPEN_PATCHED
    if _PYTEST_POPEN_PATCHED:
        subprocess.Popen.__init__ = _ORIGINAL_POPEN_INIT
        _PYTEST_POPEN_PATCHED = False


def _bind_pytest_repo_root() -> None:
    """Point git_ops.REPO_DIR away from the operator's live checkout.

    Unbound, git_ops.REPO_DIR (no env fallback) sends
    update_merge._update_tx_marker_path() at the LIVE repo's .git, so a staged managed merge
    blocks the whole suite through the registry guard. An empty dir with no .git makes the
    strict read `absent` — the honest allow. Direct assignment: init() would also rewrite
    BRANCH_DEV/BRANCH_STABLE.

    Keyed on the REPO opt-in (OUROBOROS_ALLOW_LIVE_REPO_TESTS, the same switch git_ops's own
    destructive-git fuse reads), NOT on the DATA opt-in: they are separate switches, and a run
    that opts into live DATA has not opted into reading the live repo's update transaction.
    """
    if os.environ.get("OUROBOROS_ALLOW_LIVE_REPO_TESTS") == "1":
        return
    from supervisor import git_ops

    global _PYTEST_REPO_FALLBACK
    if _PYTEST_DATA_DIR is None and _PYTEST_REPO_FALLBACK is None:
        _PYTEST_REPO_FALLBACK = pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-pytest-repo-"))
    repo_root = (_PYTEST_DATA_DIR or _PYTEST_REPO_FALLBACK) / "repo"
    git_ops.REPO_DIR = repo_root.resolve(strict=False)
    git_ops.REPO_DIR.mkdir(parents=True, exist_ok=True)


@pytest.fixture(autouse=True, scope="session")
def _no_sweep_of_the_hosts_own_test_folders():
    """A commit gate that a test really runs executes this tree's code, broken or not: ``test_scratch_custody.sweep`` then
    looks at none of the shared temporary places, where other runs of this machine live."""
    from ouroboros import test_scratch_custody

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(test_scratch_custody, "temp_parents", lambda: [])
        yield


def git_ops_repo_root() -> pathlib.Path:
    """The repo root this pytest session binds git_ops (and worker children) to."""
    from supervisor import git_ops

    return git_ops.REPO_DIR


def _bind_pytest_runtime_roots() -> None:
    """Rebind modules that may have been imported before conftest set the env."""
    _bind_pytest_repo_root()
    if _PYTEST_DATA_DIR is None:
        return
    root = _PYTEST_DATA_DIR.resolve(strict=False)
    import ouroboros.config as config
    from supervisor import git_ops, queue, state, workers

    config.DATA_DIR = root
    config.SETTINGS_PATH = root / "settings.json"
    state.init(root)
    queue.init(root)
    # git_ops has no env fallback: keep every rescue/log writer on the disposable
    # data root without init(), which would also overwrite branch/remote authority.
    git_ops.DRIVE_ROOT = root
    workers.DRIVE_ROOT = root
    # git_ops.DRIVE_ROOT was the one runtime root this rebind list missed
    # (issue #455): _log_supervisor and the reset/rescue writers resolve
    # supervisor.jsonl through it. Un-pinned it now lazily follows the env
    # (git_ops.__getattr__), but the explicit session pin keeps every writer
    # on ONE root even for tests that mutate OUROBOROS_DATA_DIR mid-test.
    from supervisor import git_ops

    git_ops.DRIVE_ROOT = root
    # spawn_workers hands str(workers.REPO_DIR) to every child, and the child binds git_ops to
    # it — so leaving this at the live default would send workers started BY A TEST back at the
    # operator's checkout, undoing the isolation above.
    workers.REPO_DIR = git_ops_repo_root()


def _mock_pollution_files(root: pathlib.Path) -> set[pathlib.Path]:
    """Mock-named pollution in the repo root.

    Catches both the ``<MagicMock ...>`` repr files AND a literal ``MagicMock``
    directory — the latter is what an unmocked ``ctx.drive_root / ...`` write
    materialises (``MagicMock/mock.drive_root.__truediv__()...``). The earlier
    file-only guard missed the directory form, which then rode a ``git add -A``
    into a release.
    """
    out: set[pathlib.Path] = set()
    try:
        for p in root.iterdir():
            if p.is_file() and "<MagicMock" in p.name:
                out.add(p)
            elif p.is_dir() and (p.name == "MagicMock" or p.name.startswith("<MagicMock")):
                out.add(p)
    except OSError:
        return out
    return out


# `serial` names the host resource a test cannot isolate: `@pytest.mark.serial("<resource>")`. CI and the
# hermetic commit gate (ouroboros/preflight_runner.py) run ONE xdist pass in which a resource's tests take
# turns on one worker (`xdist_group("serial:<resource>")`) while the other resources and every parallel-safe
# test run beside them; `serial("exclusive")` names the one resource that is the whole machine: a test proven
# to harm live siblings (a reaper that kills xdist workers, a process-global another worker's test observes),
# run alone in the short one-process pass after it. A bare `serial` is a collection error (DEVELOPMENT 14
# "Parallel CI and the `serial` marker"). An owned child, a private root or port 0 is parallel-safe and marks
# nothing (CHECKLISTS Self-Check 18). Whole-file marks below carry the reason each file recorded.
_SERIAL_RESOURCES = {
    # spawns a real pytest subprocess via run_hermetic_pytest + its reaper kills whole process
    # trees / sweeps processes referencing a temp root → can collateral-damage sibling xdist
    # workers under -n (their unrelated tests then fail as a crashed-worker batch).
    "test_preflight_runner.py": "exclusive",
    "test_preflight_process_containment.py": "exclusive",
    # Imports/mutates the process-global server settings facade; when xdist reuses a worker after
    # unrelated server tests, cached route/probe state can escape monkeypatch restoration and turn
    # the mocked capability probe into a real network attempt: it needs no live sibling.
    "test_settings_budget_hotreload.py": "exclusive",
    # Its own autouse fixture documents that the writer fence "deliberately latches PROCESS-wide
    # state" (workers admission/survivor/blocker latches, update_merge/git_ops module globals);
    # under -n the replace-family no-side-effect pins (replace_env["calls"] == []) intermittently
    # observe git calls leaked by co-located modules: it needs no live sibling.
    "test_update_apply_routing.py": "exclusive",
    # Wall-clock assertions over a real-time, rate-limited socket (the microphone's largest gap, its lateness
    # returning to baseline between pictures): a loaded sibling stretches every gap: it needs no live sibling.
    "test_live_upload_weak_line.py": "exclusive",
}
EXCLUSIVE = "exclusive"


def serial_resource(item):
    """The host resource an item's `serial` mark names: "" for a bare mark, None for no mark."""
    marker = item.get_closest_marker("serial")
    if marker is None:
        return None
    return str(marker.args[0]) if marker.args and marker.args[0] is not None else ""


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_collection(session):  # noqa: ARG001
    """Collection imports every test module at once: with the cyclic collector paused it runs 2-3.5x faster
    (opus_rework N3). One collection then frees what it dropped (a fifth of the tree's objects, a few seconds)
    before the rest is frozen out of reach of the tests' own collections. A caller with many files names their
    directory once: pytest re-collects it per named file, 4.3 GB for 803 while paused (test_bytecode walkers)."""
    gc.disable()
    try:
        yield
    finally:
        gc.enable()
        gc.collect()
        gc.freeze()


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):  # noqa: ARG001
    """Tag whole-file serial suites BEFORE pytest's own `-m` deselection runs (tryfirst), derive `exclusive`
    from `serial("exclusive")` so `-m "not exclusive"` / `-m exclusive` partition the two passes, then pin the
    xdist groups. Tests that carry their own `@pytest.mark.serial` decorator are honored natively too."""
    bare = []
    for item in items:
        resource = _SERIAL_RESOURCES.get(pathlib.Path(str(item.fspath)).name)
        if resource is not None and item.get_closest_marker("serial") is None:
            item.add_marker(pytest.mark.serial(resource))
        kind = serial_resource(item)
        if kind == "":
            bare.append(item.nodeid)
        elif kind == EXCLUSIVE:
            item.add_marker(pytest.mark.exclusive)
    if bare:
        raise pytest.UsageError(
            f"a bare @pytest.mark.serial on {len(bare)} test(s), first {bare[0]}: name the host resource the test "
            'cannot isolate, @pytest.mark.serial("<resource>"), or make it parallel-safe '
            '(docs/development/14-build-and-ci.md, "Parallel CI and the `serial` marker")')
    _pin_lane_groups(items, config)


_BROWSER_LANE_MARKERS = ("ui_browser", "ui_browser_docker", "browser")


def pytest_collection_finish(session):
    """Browser lanes keep asserting the Dark palette unless a test asks otherwise.

    A client with no saved Appearance choice follows the system, and Playwright's own default
    `prefers-color-scheme` is `light` — so every page a browser test opens would silently render
    Light. Pages and contexts therefore default to `color_scheme="dark"`; a test that wants Light
    passes `color_scheme=` or calls `page.emulate_media(...)`, which still win. Playwright is
    imported only when a browser-lane test was actually collected.
    """
    if not any(item.get_closest_marker(name) for item in session.items for name in _BROWSER_LANE_MARKERS):
        return
    try:
        from playwright.sync_api import Browser
    except Exception:
        return
    for name in ("new_page", "new_context"):
        original = getattr(Browser, name)
        if getattr(original, "_ouroboros_dark_default", False):
            continue

        def dark_by_default(self, *args, __original=original, **kwargs):
            kwargs.setdefault("color_scheme", "dark")
            return __original(self, *args, **kwargs)

        dark_by_default._ouroboros_dark_default = True
        setattr(Browser, name, functools.wraps(original)(dark_by_default))


_LANE_GROUP_SECONDS = "lane_group_seconds"
_LANE_GROUP = pytest.StashKey()


def _plain_id(nodeid: str) -> str:
    """A node id without the group xdist reads off its end (`id@group`); an `@` inside a parameter stays."""
    head, at, group = nodeid.rpartition("@")
    return head if at and "]" not in group else nodeid


class _GroupsInTheCollectionReport:
    """xdist learns an item's group from its node id (`id@group`) when a worker reports its collection, and runs
    tests by index afterwards. Nothing else may read the suffix: lane proofs, inventories, results, retries and
    verdicts compare plain ids. So an id carries its group only for the length of that report."""

    @pytest.hookimpl(hookwrapper=True)
    def pytest_collection_finish(self, session):
        grouped = [(item, item.nodeid) for item in session.items if _LANE_GROUP in item.stash]
        for item, nodeid in grouped:
            item._nodeid = f"{nodeid}@{item.stash[_LANE_GROUP]}"
        try:
            yield
        finally:
            for item, nodeid in grouped:
                item._nodeid = nodeid


@pytest.hookimpl(optionalhook=True)
def pytest_handlecrashitem(crashitem, report, sched):  # noqa: ARG001
    """The controller names a crashed test by the id its worker reported: give the report the plain one."""
    report.nodeid = _plain_id(report.nodeid)


@pytest.hookimpl(optionalhook=True)
def pytest_configure_node(node):
    """Hand every worker of the one xdist pass ONE reading of the durations table, the controller's, for the
    order of its groups: every session that ends rewrites the owner's table, and workers that had read two
    versions would sort into two orders, which xdist refuses as different collections."""
    config = node.config
    if getattr(config.option, "dist", "") != "loadgroup":
        return
    if not hasattr(config, "_lane_group_seconds"):
        from tests.ci_verdicts import platform_name, recorded_durations_table

        table = recorded_durations_table()[0]
        config._lane_group_seconds = dict(((table or {}).get("platforms") or {}).get(platform_name(sys.platform), {}))
    node.workerinput[_LANE_GROUP_SECONDS] = config._lane_group_seconds


def _pin_lane_groups(items, config) -> None:
    """The one xdist pass's scheduling; inert outside `--dist loadgroup` (a plain `-n` run keeps its order).
    Items are collected in xdist's workers, where `--dist` itself reads "no" and xdist keeps the mode in
    `config.option.loadgroup` (xdist.remote.setup_config): that flag is the one read here.

    A `serial("<resource>")` test joins its resource's group (`serial:<resource>`): the resource's tests take
    turns on one worker while the other resources and every parallel-safe test run beside them. Every other
    test keeps the scope `--dist loadscope` would give it (file, or class when there is one); in a file marked
    `spread` each test is a group of its own, numbered in the one order every worker collects. The group rides
    the item's id only in the collection report (`_GroupsInTheCollectionReport`). Groups are handed
    out longest-first by their files' recorded seconds (the run's durations table as the controller read it,
    `pytest_configure_node`), resource groups first among equals, so no long group starts after the queue drains.
    """
    if not getattr(config.option, "loadgroup", False):
        return
    recorded = getattr(config, "workerinput", {}).get(_LANE_GROUP_SECONDS, {})
    groups, files = {}, {}
    for number, item in enumerate(items):
        resource = serial_resource(item)
        group = f"serial:{resource}" if resource else item.parent.nodeid
        if not resource and item.get_closest_marker("spread"):
            group = f"{group.partition('::')[0]}:{number}"
        item.stash[_LANE_GROUP] = group
        groups[item.nodeid] = group
        files.setdefault(group, set()).add(item.nodeid.split("::", 1)[0])
    weight = {group: sum(recorded.get(path, 0) for path in paths) for group, paths in files.items()}
    order = {item.nodeid: index for index, item in enumerate(items)}
    items.sort(key=lambda item: (-weight[groups[item.nodeid]], not serial_resource(item), order[item.nodeid]))


@pytest.hookimpl(tryfirst=True)
def pytest_cmdline_main(config):
    from ouroboros.test_parallelism import NESTED_WORKERS_ENV, nested_workers

    # Generated entry scripts can call pytest.main directly, bypassing the argv
    # seam. xdist resolves -n auto later in this hook; cap explicit counts too.
    count = getattr(config.option, "numprocesses", None)
    if count and NESTED_WORKERS_ENV in os.environ:
        slots = nested_workers(os.environ)
        config.option.numprocesses = min(count, slots) if isinstance(count, int) else slots
        # xdist's own tryfirst hook may already have expanded -n into gateways.
        config.option.tx = config.option.tx[:slots]


@pytest.hookimpl(tryfirst=True)
def pytest_configure(config):
    config.pluginmanager.register(_GroupsInTheCollectionReport(), "lane-groups-in-the-collection-report")
    config.addinivalue_line("markers", "scale: storage operation-count acceptance measurements")
    config.addinivalue_line("markers", "exclusive: derived here from `serial(\"exclusive\")`, never written by hand: "
                                       "the tests that run alone in the one-process pass after the xdist pass")
    config.addinivalue_line("markers", "spread: a file of long tests that share nothing: the xdist pass hands them "
                                       "out one by one, not as one group on one worker")
    config.addinivalue_line("markers", "starter_skills: the test runs the real starter-skill installer "
                                       "(conftest `_starter_skills_stay_off`); its skill sources are local fixtures")
    config.addinivalue_line("markers", "program_observations: explicitly exercise and join vendor-program observation work")
    evidence = os.environ.get("OUROBOROS_TEST_EVIDENCE_ROOT")
    if not getattr(config.option, "ci_evidence_dir", None) and evidence and _PYTEST_ROOT is not None:
        config.option.ci_evidence_dir = str(pathlib.Path(evidence) / ("pytest-" + _PYTEST_ROOT.name))
    _hold_selected_reports(config, _SAFE_TEMP_ROOT or str(_PYTEST_ROOT or ""))
    if _PYTEST_ROOT is not None:
        config.inicfg["cache_dir"] = str(_PYTEST_ROOT / "pytest-cache")
    _guard_test_tree_deletion(config)


def _hold_selected_reports(config, root) -> None:
    """Each explicit report keeps only what holds it, never the whole run (#5072), in the run's ROOT and in the
    outer test's folder a nested session shares it through. Only a controller holds: it writes the JUnit, and its
    xdist workers write their sidecars into its own results directory (``tests/ci_evidence.py``)."""
    if not root or hasattr(config, "workerinput"):
        return
    from ouroboros.test_environment import retain_selected_output

    active = _test_folders.shared_active_folder(root)
    for selected in (getattr(config.option, "ci_evidence_dir", None), _junit_path(config.option)):
        if selected:
            retain_selected_output(root, selected, active=active)


def _junit_path(option) -> str | None:
    """Where the JUnit writer puts the file ``--junitxml`` names: ``_pytest.junitxml`` expands environment
    variables and ``~`` before its first write, then makes the filename absolute. The raw spelling can name
    another place (a folder literally called ``$TMPDIR``)."""
    spelled = getattr(option, "xmlpath", None)
    return os.path.abspath(os.path.expanduser(os.path.expandvars(spelled))) if spelled else None


def _guard_test_tree_deletion(config) -> None:
    """pytest deletes temp trees on its own; none of it may happen under a live process.

    Tests start servers, workers and git in tmp_path, and a test's exit does not prove
    them gone. The "failed"/"none" retention policies delete tmp_path after passing
    tests with no such proof (``_test_folders`` does, with it), and an explicit
    --basetemp is emptied before the session starts. pytest's
    OWN numbered basetemp is never used either: its exit hook deletes earlier
    sessions' trees and, with tmp_path_retention_count=0, the current one — whatever
    the policy says — so every controller, bare or not, claims a fresh explicit one.
    """
    policy = config.getini("tmp_path_retention_policy")
    if policy != "all":
        raise pytest.UsageError(
            f"tmp_path_retention_policy={policy!r} would delete test trees whose processes "
            "were never proven gone; this suite requires 'all'")
    if hasattr(config, "workerinput"):
        return  # xdist hands each worker a fresh basetemp beneath the controller's.
    if config.option.basetemp is None:
        config.option.basetemp = _claim_fresh_basetemp(_basetemp_parent())
        return
    basetemp = os.path.abspath(config.option.basetemp)  # Same lexical normalization as pytest.
    if os.path.lexists(basetemp):
        # pytest empties ANY existing explicit basetemp before the session starts. An
        # EMPTY directory is no proof either: it can still be a surviving process's
        # working directory, and emptiness says nothing about that process.
        raise pytest.UsageError(
            f"--basetemp {basetemp} already exists, and pytest would delete it "
            "before its processes are proven gone; pass a fresh, never-used path")


def _basetemp_parent() -> pathlib.Path:
    """The launcher's root, else this process's own fresh session root.

    A live-DATA run has no session root; it gets a fresh directory of its own.
    """
    if _SAFE_TEMP_ROOT:
        return pathlib.Path(_SAFE_TEMP_ROOT)
    if _PYTEST_ROOT is not None:
        return _PYTEST_ROOT
    return pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-pytest-"))


def _claim_fresh_basetemp(root: pathlib.Path) -> str:
    """One never-used basetemp per pytest invocation, short enough for socket paths.

    The exclusive mkdir of ``b<N>`` is the claim: a later or concurrent session
    (run_tests.py's second pass, a nested run) takes the next number. pytest gets
    a NOT-yet-existing child, so it never has an existing tree to empty.
    """
    for index in range(10_000):
        claim = root / f"b{index}"
        try:
            claim.mkdir(mode=0o700)
        except FileExistsError:
            continue
        from ouroboros.test_environment import declare_scratch
        declare_scratch(claim, "pytest-basetemp")
        return str(claim / "t")
    raise pytest.UsageError(f"no free basetemp claim beneath {root}")


def pytest_sessionstart(session):  # noqa: ARG001
    from ouroboros.test_parallelism import NESTED_WORKERS_ENV

    session.config._ouroboros_session = session
    _test_folders.number_once(session.config)
    # This process already owns its allocation. Test-created runners begin with
    # one slot; tests of real concurrency opt in by setting their child's key.
    os.environ[NESTED_WORKERS_ENV] = "1"
    _bind_pytest_runtime_roots()
    _install_pytest_child_isolation()
    _own_signals.install()
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    session.config._ouroboros_initial_mock_pollution = _mock_pollution_files(repo_root)


def pytest_sessionfinish(session, exitstatus):  # noqa: ARG001
    crash = getattr(session.config, "_ouroboros_unowned_crash", None)
    if crash and not getattr(session.config, "_ouroboros_worker_crash", None):
        _record_worker_crash(*crash)  # after the run, so "unfinished" names only what never finished
    # Under pytest-xdist this hook fires on the controller AND every worker process against the
    # SHARED repo root. Run the repo-root pollution sweep + exitstatus mutation ONLY on the
    # controller (the single authority): otherwise workers race the same shutil.rmtree and each
    # set their own session.exitstatus, manufacturing a non-deterministic failed-shaped run.
    # Workers carry a `workerinput` config attribute; the controller (and any serial run) do not.
    if not hasattr(session.config, "workerinput"):
        repo_root = pathlib.Path(__file__).resolve().parents[1]
        initial = getattr(session.config, "_ouroboros_initial_mock_pollution", set())
        leaked = sorted(_mock_pollution_files(repo_root) - initial)
        if leaked:
            paths = ", ".join(str(p.relative_to(repo_root)) for p in leaked[:5])
            # Clean it so it never rides a git add -A into a commit, THEN fail so the
            # offending test is fixed at its source (an unmocked drive_root/path).
            for p in leaked:
                try:
                    if p.is_dir():
                        shutil.rmtree(p, ignore_errors=True)
                    else:
                        p.unlink(missing_ok=True)
                except OSError:
                    pass
            # Fail the run loudly WITHOUT relying on pytest.Exit (absent in the pinned pytest
            # version → it would crash the session with AttributeError instead of cleanly
            # failing). Setting session.exitstatus marks the run failed; a printed banner names
            # the offending paths so the unmocked drive_root/path is fixed at its source.
            print(
                f"\n\n❌ TEST POLLUTION: mock-named paths leaked into repo root (cleaned): {paths}\n",
                file=sys.stderr,
            )
            session.exitstatus = 1
    workeroutput = getattr(session.config, "workeroutput", None)
    if workeroutput is not None:  # xdist worker: hand the leak list to the controller
        workeroutput["thread_leaks"] = list(_THREAD_LEAKS)
        workeroutput["test_folders"] = dict(_test_folders.counts)
    # The per-process session tree (unique mkdtemp per controller/worker) is RETAINED,
    # never deleted here: a finished session does not prove that every process its
    # tests started is gone, and nothing at this layer can prove it. The terminal
    # summary names the tree; cleanup belongs to whoever later proves the run idle.


def pytest_unconfigure(config):  # noqa: ARG001
    # Keep child isolation active through every session-finish hook; some tests
    # exercise that hook directly before the real pytest session has ended.
    _restore_pytest_child_isolation()
    _own_signals.remove()


_PHASE_EVENT_LOOPS = pytest.StashKey()


_LAST_ITEM_RAN = pytest.StashKey()


@pytest.hookimpl(wrapper=True)
def pytest_runtestloop(session):
    """pytest-timeout's `--session-timeout` asks the session to stop after any test that ends past its deadline,
    the last one too, and that stop request alone made the exit status 1. After the last test nothing is left to
    stop, so the loop ends as a complete one: the exit status is the tests' and the session guards'. A CI shard
    whose every test passed went red without this (run 42395824706, UI shard 2: 313 of 313 passed, the deadline
    crossed in the last one), and scripts/ci_retry.py rightly refuses a red session that no test explains."""
    try:
        return (yield)
    except session.Failed as stop:
        last_ran = bool(session.items) and session.items[-1].stash.get(_LAST_ITEM_RAN, False)
        if not (last_ran and str(stop).startswith("session-timeout: ")):
            raise
        reporter = session.config.pluginmanager.get_plugin("terminalreporter")
        if reporter is not None:
            reporter.write_line(f"{stop} in the last test: nothing was left to stop")
        return True


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_protocol(item, nextitem):
    """Create both phase loops before fixtures can guard socket operations.

    Windows loop construction opens a local socket pair. Network guards must
    remain active throughout the test and its finalizers, so only construction
    precedes fixture setup. This owner closes both loops even if a phase fails.
    It also notes that the session's last item ran (`pytest_runtestloop`).
    """
    loops = []
    enclosing = _test_folders.custody.folder, _test_folders.custody.owner
    try:
        loops.append(asyncio.new_event_loop())
        loops.append(asyncio.new_event_loop())
        item.stash[_PHASE_EVENT_LOOPS] = loops
        if _SAFE_TEMP_ROOT:
            item.stash[_RETENTION_BEFORE_ITEM] = _basetemp_witness(item)
        _test_folders.begin()
        yield
        if nextitem is None:
            item.stash[_LAST_ITEM_RAN] = True
    finally:
        # The call and teardown hooks close their loops and fail that phase if a close raises;
        # this pass only guarantees the close. A loop whose close already raised is left half
        # closed (on Windows a proactor without its self-pipe), and raising again here, after
        # the reports, would end the whole session as an INTERNALERROR.
        for loop in loops:
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass
        asyncio.set_event_loop(None)
        if _PHASE_EVENT_LOOPS in item.stash:
            del item.stash[_PHASE_EVENT_LOOPS]
        # The item ended: nothing of it is active any more (what an enclosing item had, if one ran a
        # session in this process).
        _test_folders.custody.folder, _test_folders.custody.owner = enclosing


@pytest.hookimpl(hookwrapper=True)
def pytest_fixture_setup(fixturedef, request):  # noqa: ARG001
    """Publish the active test folder as soon as ``tmp_path`` exists, until the item ends, so a nested pytest that a
    fixture's SETUP or a finalizer starts under the shared owner can hold a report in it
    (``_test_folders.shared_active_folder``), not only one the call phase starts (#5072)."""
    outcome = yield
    if fixturedef.argname == "tmp_path" and outcome.excinfo is None:
        value = outcome.get_result()
        _test_folders.custody.folder = str(value) if value is not None else ""
        _test_folders.custody.owner = _SAFE_TEMP_ROOT


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):  # noqa: ARG001
    """Install a fresh asyncio event loop for the test *call* phase.

    Problem: asyncio.run() closes the loop it creates, leaving no current
    loop for the next test's asyncio.get_event_loop() call (RuntimeError).

    This hook installs a fresh loop BEFORE the test body and closes it
    AFTER, preventing cross-test contamination.  The loop is set to None
    after the call phase; a companion pytest_runtest_teardown hook
    installs a temporary loop for fixture finalizers.
    """
    test_loop = item.stash[_PHASE_EVENT_LOOPS][0]
    asyncio.set_event_loop(test_loop)
    # Thread-hygiene baseline, taken AFTER every fixture is set up: a thread a module- or
    # session-scoped fixture starts on its first use (the E2E stub model server) belongs to
    # that fixture for its whole scope and is not a leak of this test; only threads the TEST
    # BODY leaves behind are named at teardown. Thread OBJECTS, not idents: CPython recycles
    # an ident once a baseline thread exits, so a leaked thread could inherit one.
    item.stash[_THREADS_BEFORE_ITEM] = set(threading.enumerate())
    try:
        yield  # test body runs here
    finally:
        test_loop.close()
        asyncio.set_event_loop(None)


@pytest.fixture(autouse=True)
def _rebind_runtime_roots_between_tests():
    _bind_pytest_runtime_roots()
    yield


@pytest.fixture(autouse=True)
def _no_test_keeps_this_computer_awake(monkeypatch):
    """A duty or a launcher loop driven for real asks nothing of the developer's computer, and leaves no timer behind."""
    from ouroboros import stay_awake

    monkeypatch.setattr(stay_awake, "supported", lambda: False)


@pytest.fixture(autouse=True)
def _launcher_no_real_network(request):
    from tests.launcher_network_guard import deny_real_network, launcher_unit_module

    if not launcher_unit_module(request.node.path.name):
        yield
        return
    with deny_real_network() as attempts:
        yield
    assert not attempts, f"Launcher test tried real network I/O, even if caught: {attempts}"


# The process fields a launcher start publishes. The optional told address uses the same reset semantics.
_LAUNCHER_GENERATION = ("_agent_proc", "_agent_job", "_agent_start", "_agent_stopping", "_start_output", "_generation_at", "_told_host")
_LAUNCHER_FIRST_IMPORTED = pytest.StashKey()  # this test imported launcher first: no patch of ours restores it


@pytest.fixture(autouse=True)
def _isolate_restart_generation(monkeypatch, request):
    """Panic and parent observation belong to one process generation, not later tests;
    so do a returning stop's named queue, cancellation fences, launch/schedule memory, the WAL checkpoint
    looks' memory, a launcher's Quit, the server generation a launcher start published (#5189),
    the boot's one reading of its serving checkout (unread: not in place) and the last one of delegated writers."""
    from ouroboros import (
        delegate_recovery,
        installation_stop,
        launcher_bootstrap,
        launcher_server_reaper,
        owner_wait_store,
        peer_ssh,
        project_lease,
        server_control,
        store_checkpoint,
    )
    from supervisor import (
        dispatch_choice,
        pool_admission,
        queue,
        restart_returns,
        schedule_occurrence,
        task_lifecycle,
        worker_assignment,
        worker_owner_wait,
    )

    monkeypatch.setattr(server_control, "_restart_successors", [])
    monkeypatch.setattr(server_control, "_restart_stop_requested", False)
    inputs = {}
    monkeypatch.setattr(server_control, "_PANIC_INPUTS", inputs)  # a Panic input publication is one generation's
    monkeypatch.setattr(server_control, "_PANIC_ROOTS", {})  # so are the data folders it resolved for it
    monkeypatch.setattr(installation_stop, "_HELD", {})  # so is the input its boot restore held work by
    monkeypatch.setattr(peer_ssh, "_MODULE_PANIC_REQUESTED", False)
    monkeypatch.setattr(launcher_bootstrap, "source_handoff", launcher_bootstrap._SourceHandoff())
    if (launcher := sys.modules.get("launcher")) is not None:
        monkeypatch.setattr(launcher, "_quit", launcher_server_reaper.QuitEngineStop())
        # A real _panic_exit latches its one-owner mark; with os._exit stubbed it would park a later test (#5015).
        monkeypatch.setattr(launcher, "_panic_exiting", launcher_server_reaper.PanicExit())
        monkeypatch.setattr(launcher, "_background", None)  # so is the Background a main() run published
        for name in _LAUNCHER_GENERATION:  # and the server a start published: a later main() would stop it
            monkeypatch.setattr(launcher, name, None)
    else:  # its import-time generation comes back after every patch is undone (_restore_a_first_imported_launcher)
        request.node.stash[_LAUNCHER_FIRST_IMPORTED] = True
    monkeypatch.setattr(delegate_recovery, "_restart_parent", None)
    monkeypatch.setattr(project_lease, "_SERVING_BODY", [None])
    monkeypatch.setattr(project_lease, "_WRITERS", {})
    monkeypatch.setattr(queue, "RETURNS_NAMED", {})
    monkeypatch.setattr(queue, "UNREAD_RECEIPTS", {})  # a host admission's unread receipts and withdrawals: this test's
    monkeypatch.setattr(queue, "WITHDRAWING", {})
    monkeypatch.setattr(restart_returns, "AWAITING_UPDATE", set())  # the waits this boot's restore or stop marked
    monkeypatch.setattr(restart_returns, "UNAPPLIED_HERE", set())  # and the receipts it found under an open merge
    monkeypatch.setattr(worker_owner_wait, "_RESUMES_BEGUN", set())  # the Resumes that are writing their grant
    monkeypatch.setattr(owner_wait_store, "_pending", {})  # and the writes a busy store left: an update's stop reads both
    monkeypatch.setattr(owner_wait_store, "_retrying", set())
    # Even an unrelated fence makes the dispatcher index the queue for child ancestry.
    monkeypatch.setattr(task_lifecycle, "CANCELLED_ROOT_FENCES", {})
    monkeypatch.setattr(task_lifecycle, "_ACTIVE_CASCADE_FENCES", {})
    monkeypatch.setattr(schedule_occurrence, "_DEFERRED", {})
    monkeypatch.setattr(worker_assignment, "_COMMITTED_UNSENT", {})
    monkeypatch.setattr(dispatch_choice, "_ADMITTED", {})
    monkeypatch.setattr(pool_admission, "_READY", {"seq": 0, "generation": None, "rss_bytes": None})
    monkeypatch.setattr(pool_admission, "_FACTS", {})  # the last reading and the last fresh size: this test's own
    monkeypatch.setattr(pool_admission, "_VM", {})  # the last macOS VM sample, the base of the next reading's rates
    monkeypatch.setattr(store_checkpoint, "_LOOKS", {"looks": 0, "max": {}})  # the WAL looks' window: this test's own
    monkeypatch.setattr(store_checkpoint, "_SEEN", {})  # the job row's baselines its looks read, per store path
    shared = _PYTEST_DATA_DIR / "state" / "panic_stop.flag" if _PYTEST_DATA_DIR is not None else None
    kept = shared is None or shared.exists()
    yield
    # An accepted Panic saves its input at once (#5015): one a stubbed stop's door saved at the
    # worker-shared root stopped this test's generation, never a later test's.
    for key, publication in list(inputs.items()):
        if not kept and os.path.realpath(key) == os.path.realpath(_PYTEST_DATA_DIR):
            publication.done.wait(5)
            shared.unlink(missing_ok=True)


@pytest.fixture(autouse=True)
def _reset_custody_memo_between_tests():
    """Isolate the process-local custody caches: active custody is keyed only by run ID and
    the delegated-activity memo by path; owed local custody writes (``custody_owed``) belong
    to the test that owed them. Tests reuse these identities: no first-wins binding, shown
    cursor or owed write may leak into another test's quiescence."""
    from ouroboros import custody_owed, delegate_activity, delegate_custody

    delegate_custody._CUSTODY.clear()
    delegate_activity.reset_process_memo()
    custody_owed._FACTS.clear()
    custody_owed._wake, custody_owed._wake_sent = None, False
    yield
    delegate_custody._CUSTODY.clear()
    delegate_activity.reset_process_memo()
    custody_owed._FACTS.clear()


@pytest.fixture(autouse=True)
def _reset_display_projection_memory_between_tests(monkeypatch):
    """The display-projection duty's process memory belongs to the test that made it: the stall rows a
    watchdog queued and an after-update observation not yet published (an owner turn's first dispatch).
    Left behind, they make the next test's maintenance tick find that duty due and start a pass that
    test never set up (``display_projections``); so do the loop context a supervisor run bound and the
    close an exit's last pass made (a restart census), which would leave every later look starting
    nothing. The held first dispatch goes too: a later receipt counts only if it is newer than that one.
    Read from ``sys.modules``: a test that never imported them has nothing to reset, and importing them
    here would load the server's process facts."""
    from collections import deque

    if (projections := sys.modules.get("ouroboros.display_projections")) is not None:
        monkeypatch.setattr(projections, "_ROWS", deque())
        monkeypatch.setattr(projections, "_CONTEXT", None)
        monkeypatch.setattr(projections, "_CLOSED", threading.Event())
    if (facts := sys.modules.get("ouroboros.update_generation_facts")) is not None:
        monkeypatch.setattr(facts, "_pending", False)
        monkeypatch.setattr(facts, "_retry_at", None)
        monkeypatch.setattr(facts, "_direct", None)


@pytest.fixture(autouse=True)
def _reset_local_role_order_records_between_tests(monkeypatch):
    """A strict route's record (``local_role_order._records``) belongs to the test whose sends wrote it: left
    behind, it makes another test's first copy on the same route the alternating one. Read from ``sys.modules``,
    as above: a test that never imported it has nothing to reset."""
    if (order := sys.modules.get("ouroboros.local_role_order")) is not None:
        monkeypatch.setattr(order, "_records", {})


@pytest.fixture(autouse=True)
def _reset_local_request_pages_memory_between_tests(monkeypatch):
    """A local server's paged candidates and the turns that sent their one notice (``local_request_pages``) belong
    to the test whose sends recorded them: left behind, a turn id another test reuses (the helpers' ``x:round:1``)
    takes no pages there. Read from ``sys.modules``, as above."""
    from collections import deque

    if (pages := sys.modules.get("ouroboros.local_request_pages")) is not None:
        monkeypatch.setattr(pages, "_PAGED", deque(maxlen=64))
        monkeypatch.setattr(pages, "_ONE_NOTICE_TURNS", deque(maxlen=64))


@pytest.fixture(autouse=True)
def _unlatch_supervisor_event_bus_between_tests(monkeypatch):
    """A TestClient lifespan runs the server shutdown, whose ``workers.shutdown_event_q()``
    latches ``_EVENT_Q_SHUTDOWN`` for the rest of the xdist worker; the next test in that
    worker that publishes on the bus (``kill_workers_for_update``, a promote, a wake) then
    raises "supervisor event bus is shutting down" against a fixture it never saw. Several
    modules already unlatch it locally (test_promote_event_transport, test_inflight_indicator_seams);
    this does it once for every test. A test that wants the latch sets it itself (monkeypatch).

    The bus itself is created on its first use (a restart or a Stop publishing ``task_done``), so a
    test whose production path published left a real bus attached, and a later test then met a
    consumer it never set up (#2804). A real manager attached during the test is closed through its
    owner, ``shutdown_event_q()``, before ``monkeypatch`` (requested for that order) hands back the
    values a test replaced. A bus already attached when the test began is left alone, and a closed
    one is never restored."""
    from multiprocessing.managers import BaseManager

    from supervisor import workers

    workers._EVENT_Q_SHUTDOWN = False
    found = workers._EVENT_Q_MANAGER
    yield
    attached = workers._EVENT_Q_MANAGER
    if attached is not found and isinstance(attached, BaseManager):
        workers.shutdown_event_q()


@pytest.fixture(autouse=True)
def _clear_server_stop_flags_between_tests():
    """The same class as the event-bus latch above: a TestClient lifespan teardown (and the
    shutdown tests) SET the process-global ``_supervisor_stop`` / ``_restart_requested`` events
    and nothing clears them, so every later test in that xdist worker that ran the off-thread
    custody pass saw "this process is stopping" and the pass ended before its first step — red
    only in the full battery. A test that wants a flag sets it itself."""
    import sys

    server_process = sys.modules.get("ouroboros.server_process")
    preparation = sys.modules.get("supervisor.workspace_preparation")
    if preparation is not None:
        generation = preparation._CURRENT[0]
        # A completed TestClient generation is not the next test's supervisor.
        # In-flight work remains owned and visible to the thread-leak check.
        if generation is not None and generation.closed() and generation.wait_idle(0):
            preparation._reset_for_tests()
    if server_process is not None:
        server_process._supervisor_stop.clear()
        server_process._restart_requested.clear()
    yield


@pytest.fixture(autouse=True)
def _restore_the_live_log_sink_between_tests(monkeypatch):
    """The same class once more: a TestClient lifespan opens the dialogue, whose bridge installs the
    process-global live log sink (``utils.set_log_sink``, bound to that test's root and bridge), and
    nothing removes it; every later progress row in that xdist worker then streamed through the stale
    sink, which resolved rooms against the old root (store reads a cost test counted, red only in the
    full battery). Each test starts without a sink, and one it installs goes with it."""
    from ouroboros import utils

    monkeypatch.setattr(utils, "_log_sink", None)


@pytest.fixture(autouse=True)
def _restore_the_message_bus_between_tests(monkeypatch):
    """And at the bus itself: ``message_bus.init`` (a server boot, or a test opening its own bus) binds the bus's data
    root and bridge as one pair for the process, and nothing unbinds them; a later test's task-addressed send then
    resolved its room in that earlier test's root (#4520). Each test gets back the pair that stood before it."""
    from supervisor import message_bus

    for name in ("DATA_DIR", "_BRIDGE"):
        monkeypatch.setattr(message_bus, name, getattr(message_bus, name))


_HOST_LAUNCHING_MARKERS = ("ui_browser", "browser", "ui_browser_docker")


@pytest.fixture(autouse=True)
def _act_as_the_installs_a_browser_or_e2e_test_launched(request, monkeypatch, tmp_path_factory):
    """Browser and system-E2E tests boot real hosts on roots under this session's temporary tree, then seed
    and read those hosts' stores from this process. A root a host booted carries its own install identity,
    which every other install refuses (install_identity.py, the copied-folder rule), so here the test acts
    as the install it launched, as ``install_identity.acting_as`` lets tooling do: only for a root that
    already carries an identity, and never minting one. The rule's own tests run in the default lane."""
    node = request.node
    path = pathlib.Path(node.path)
    if not (any(node.get_closest_marker(name) for name in _HOST_LAUNCHING_MARKERS)
            or "system_e2e" in path.parts or path.name == "test_e2e_cancellation_scenarios.py"):
        yield
        return
    from ouroboros import install_identity

    base = pathlib.Path(tmp_path_factory.getbasetemp()).resolve()
    ownership = install_identity._ownership

    def as_its_launcher(target, *, initialize=True):
        root = install_identity.layout_root(target)
        if base in root.parents and (root / install_identity.IDENTITY_PATH).is_file():
            with install_identity.acting_as(root):
                return ownership(target, initialize=False)
        return ownership(target, initialize=initialize)

    monkeypatch.setattr(install_identity, "_ownership", as_its_launcher)
    yield


@pytest.fixture(autouse=True)
def _keep_the_pytest_interpreter_tuning():
    """``server.main()`` run in this process sets the server's interpreter switch interval and garbage-collector
    threshold (``server_entrypoint``); the pytest process keeps its own for the next test."""
    import gc
    import sys

    interval, thresholds = sys.getswitchinterval(), gc.get_threshold()
    set_interval, set_threshold = sys.setswitchinterval, gc.set_threshold  # a test may patch either; restore through these
    yield
    set_interval(interval)
    set_threshold(*thresholds)


@pytest.fixture(autouse=True)
def _release_server_admission_between_tests():
    """``server.main()`` and an in-process lifespan hold their data root's admission lock
    until the process exits — production's contract. One pytest process plays many servers
    over many temporary roots; a held root would refuse a later test's real server there."""
    yield
    import sys

    entrypoint = sys.modules.get("ouroboros.server_entrypoint")
    if entrypoint is not None:
        entrypoint.release_admission_for_tests()


@pytest.fixture(autouse=True)
def _keep_process_logging_out_of_the_pytest_process(monkeypatch):
    """Restart and shutdown tests run ``server.main()`` in this process and launcher tests import
    ``launcher``; each would run the per-process logging bootstrap here, leaving root handlers
    bound to that test's tmp dir and captured stderr, the root level at INFO and both excepthooks
    replaced for the rest of the xdist worker. A later test then logged through the stale handlers
    (the supervisor-watchdog stack test lost its watchdog thread that way, red only in the full
    battery). The pytest process owns its own logging: the bootstrap is a no-op here and both hooks
    are restored after every test; tests/test_process_logging.py runs the bootstrap in fresh
    interpreters."""
    import sys
    import threading

    from ouroboros import process_logging

    monkeypatch.setattr(process_logging, "_configured", True)
    monkeypatch.setattr(threading, "excepthook", threading.excepthook)
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)


@pytest.fixture(autouse=True)
def _restore_gateway_settings_bindings_between_tests():
    """``server._sync_gateway_settings_module()`` copies the server module's CURRENT
    ``load_settings`` / ``save_settings`` / ``_apply_settings_to_env`` /
    ``apply_runtime_provider_defaults`` onto ``ouroboros.gateway.settings`` on every
    settings GET/POST, so a test that monkeypatches ``server.load_settings`` and then
    hits the endpoint leaves the TEST-LOCAL loader bound on the gateway module after
    its own monkeypatch is undone (monkeypatch never saw that assignment). The next
    test of the same xdist worker that saves settings through the gateway then reads
    stale "previous rows" and the one-time R12 disclosure fires twice
    (``test_the_save_that_first_makes_the_triad_retrieve_discloses_once_with_numbers``
    after ``test_review_cycles.py``). Snapshot the four bindings before each test and
    restore them afterwards — the same shape as the autouse `_os_environ_isolation`
    environment restore below."""
    try:
        from ouroboros.gateway import settings as _gateway_settings
    except Exception:  # pragma: no cover - the gateway package is always importable in CI
        yield
        return
    names = ("load_settings", "save_settings", "_apply_settings_to_env", "apply_runtime_provider_defaults")
    saved = {name: getattr(_gateway_settings, name, None) for name in names}
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                continue
            setattr(_gateway_settings, name, value)


def shared_settings_document_left_behind(root: pathlib.Path | None) -> list[str] | None:
    """The keys of a ``settings.json`` a test left at the worker-shared pytest data root,
    or ``None`` when nothing was left (or there is no bound root). The file is REMOVED so the
    victims stay green; the caller names the leaker. Plain function so the contract is
    testable without pytest plumbing."""
    if root is None:
        return None
    path = root / "settings.json"
    if not path.exists():
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        keys = sorted(document) if isinstance(document, dict) else ["<not a JSON object>"]
    except (OSError, ValueError):
        keys = ["<unreadable>"]
    path.unlink()
    return keys


@pytest.fixture(autouse=True)
def _no_settings_document_left_at_the_shared_root():
    """``config.SETTINGS_PATH`` is bound ONCE per xdist worker (``_bind_pytest_runtime_roots``)
    and nothing resets the file between tests, so a test that persists a document there hands
    its settings to every later test of that worker — a document without a subagent catalog
    reads, since the read seam mints the factory reviewer rows for it, as a disk catalog that
    shadowed the victims' ``OUROBOROS_SUBAGENTS`` (five ``delegate_start`` refusals in
    tests/test_delegated_skill_payload.py after ``test_extensions_api.py``'s settings POST,
    whose ``server.save_settings`` patch never covered the gateway's owner writer). Name the
    leaker, not the victim: the test that left the file fails, and the file is removed."""
    yield
    keys = shared_settings_document_left_behind(_PYTEST_DATA_DIR)
    if keys is not None:
        pytest.fail(
            "this test left a settings document at the worker-shared pytest data root "
            f"({_PYTEST_DATA_DIR / 'settings.json'}; keys: {', '.join(keys)}); point "
            "ouroboros.config.SETTINGS_PATH at the test's own tree (monkeypatch) or patch the writer it reaches"
        )


def engine_left_at_the_shared_root(root: pathlib.Path | None) -> dict | None:
    """The owned Claudexor engine a test left at the worker-shared pytest data root, or ``None``.

    Inspects ONLY ``root`` (never the teardown-time ``config.DATA_DIR`` or the manager
    singleton, which another fixture may have rebound): the ownership marker
    ``<root>/claudexor/ouroboros-owned.json`` must name ``root`` itself. A daemon is
    stopped only when a ``claudexor_daemon`` ledger row under that root still carries a
    measured live identity, through the production forced stop
    (``process_custody.stop_ledgered_processes``: measured birth + command, never a name
    or a port). A marker with no such row is a stale file: reported, no PID authority.
    After a confirmed stop (or with nothing live) the engine home is removed so the later
    tests of this worker see no provisioned daemon; an unconfirmed stop keeps everything
    and is reported. A record of the engine that served the root
    (``claudexor_served_runtime``: a normal handshake writes it into an existing home) left
    without a marker is reported and removed too: every later cold start would read it.
    Plain function so the contract is testable without pytest plumbing."""
    if root is None:
        return None
    home = pathlib.Path(root) / "claudexor"
    marker_path = home / "ouroboros-owned.json"
    if not marker_path.exists():
        record = home / "ouroboros-served-engine.json"
        if not record.exists():
            return None
        record.unlink()
        return {"marker": {}, "stopped": [], "unconfirmed": [], "stale": True, "foreign": False, "record": True}
    try:
        marker = json.loads(marker_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        marker = {"<unreadable>": True}
    marker = marker if isinstance(marker, dict) else {"<not a JSON object>": True}
    report: dict = {"marker": marker, "stopped": [], "unconfirmed": [], "stale": False, "foreign": False}
    try:
        names_root = pathlib.Path(str(marker.get("data_dir") or "")).resolve() == pathlib.Path(root).resolve()
    except OSError:
        names_root = False
    if not names_root:
        report["foreign"] = True  # a marker of another data plane: a test artifact to name, never PID authority
        shutil.rmtree(home, ignore_errors=True)
        return report
    from ouroboros.claudexor_daemon import CUSTODY_PURPOSE
    from ouroboros.process_custody import process_fingerprint_matches, stop_ledgered_processes
    from ouroboros.process_custody import _read_ledger_records

    _ok, rows, _raw = _read_ledger_records(pathlib.Path(root), strict=False)
    live = [row for row in rows if str(row.get("purpose") or "") == CUSTODY_PURPOSE
            and process_fingerprint_matches(row, require_measured=True)]
    if not live:
        report["stale"] = True
    else:
        report["stopped"] = stop_ledgered_processes(pathlib.Path(root), {CUSTODY_PURPOSE},
                                                   unconfirmed=report["unconfirmed"])
    try:  # the in-process manager may hold the dead child's handle: reap the zombie, drop the singleton
        from ouroboros import claudexor_daemon

        manager = claudexor_daemon.get_owned_daemon(create=False)
        if manager is not None and getattr(manager, "_proc", None) is not None:
            manager._proc.poll()
        claudexor_daemon._MANAGER = None
    except Exception:
        pass
    if not report["unconfirmed"]:
        shutil.rmtree(home, ignore_errors=True)
    return report


@pytest.fixture(autouse=True)
def _no_engine_left_at_the_shared_root():
    """An owned Claudexor daemon spawned at the worker-shared pytest data root outlives the
    battery (own session, daemon scope, reparented to init) and every later test on the
    worker reads a provisioned home. Issue #1772: a real loop exit reconciled custody through
    the ensure transport and downloaded, spawned and admitted an engine under
    ``config.DATA_DIR``. Name the leaker, not the victim: the engine is stopped by its
    measured ledger identity and the test that left it fails. Fixtures that bind their own
    data root start and stop their own engines unaffected: only ``_PYTEST_DATA_DIR`` is read."""
    yield
    report = engine_left_at_the_shared_root(_PYTEST_DATA_DIR)
    if report is not None:
        pytest.fail(
            "this test left an owned Claudexor engine home at the worker-shared pytest data root "
            f"({_PYTEST_DATA_DIR / 'claudexor'}): stopped pids {report['stopped']}, unconfirmed "
            f"{report['unconfirmed']}, stale marker only: {report['stale']}, foreign marker: "
            f"{report['foreign']}, served-engine record only: {report.get('record', False)}; a release or terminal "
            "path must attach only (read_owned_gateway), and a test that needs a real engine binds its own data root"
        )


@pytest.fixture(autouse=True)
def _scrub_inherited_subagent_selection(monkeypatch):
    """Keep tests independent of the operator's saved actor list, account pin
    and structured reviewer panel: a test that pins the legacy comma-list
    branch must never read the shell's `OUROBOROS_REVIEWER_SLOTS`."""
    monkeypatch.delenv("OUROBOROS_SUBAGENT_PROFILE", raising=False)
    monkeypatch.delenv("OUROBOROS_SUBAGENTS", raising=False)
    monkeypatch.delenv("OUROBOROS_REVIEWER_SLOTS", raising=False)
    # The task's absolute ceiling bounds recorded acceptance durations; a shell
    # export must not move the numbers the pacing tests derive from the getter.
    monkeypatch.delenv("OUROBOROS_TASK_ABS_CEILING_SEC", raising=False)


def restored_os_environ():
    """Restore os.environ in place and the private inputs behind its mirrors.

    Restoring on the real os._Environ preserves the C-level putenv sync that
    spawned subprocesses inherit from — swapping a plain dict in (the removed
    monkeypatch idiom) severs it. Plain generator so the isolation contract is
    directly testable without pytest plumbing.
    """
    saved = dict(os.environ)
    module = sys.modules.get("ouroboros.settings_launch_inputs")
    shadows = dict(module.process_shadows()) if module is not None else {}
    try:
        yield
    finally:
        os.environ.clear()
        os.environ.update(saved)
        # If this test was the first to import it, the initial image was empty.
        module = sys.modules.get("ouroboros.settings_launch_inputs")
        if module is not None:
            module.set_process_shadows(shadows)


@pytest.fixture(autouse=True)
def _os_environ_isolation():
    """Restore the EXACT pre-test os.environ and private launch shadows after every test.

    Tests exercise apply_settings_to_env(), owner-settings writers, and ad-hoc
    os.environ mutation — the benchmark launchers write it directly
    (`run_tb.apply_all_model`, `fixed_model_actor_snapshot(target=os.environ)`)
    and `monkeypatch.delenv(raising=False)` records nothing for a key that did
    not exist; under xdist a leaked variable poisons whichever tests share the
    worker afterwards (order-dependent flakes, the `benchmark-scope-1`
    contamination class). One structural snapshot/restore closes the whole leak
    class instead of policing each call site.
    """
    yield from restored_os_environ()


@pytest.fixture
def monkeypatch(_os_environ_isolation, monkeypatch):
    """Run pytest's own undo before restoring the whole environment.

    A direct write followed by a patched delete records the written value for undo.
    The outer snapshot must be in place even for the first autouse user of monkeypatch.
    """
    return monkeypatch


@pytest.fixture(autouse=True)
def _reset_executing_source_baseline_between_tests(monkeypatch):
    """``preflight_receipts`` pins the executing source once per process: a ``server`` import or a
    worker entry in one test would turn durable test receipts on for every later test of that
    xdist worker, so pass counts would depend on test order. Each test starts with no baseline; a
    test that wants durable receipts captures one itself."""
    from ouroboros import preflight_receipts

    monkeypatch.setattr(preflight_receipts, "_baseline", None)


@pytest.fixture(autouse=True)
def _reset_runtime_mode_baseline_between_tests():
    """v5.1.2 iter-2 test isolation fix (Gemini finding F2-7):
    ``ouroboros.config._BOOT_RUNTIME_MODE`` is a module-level global
    pinned by ``initialize_runtime_mode_baseline``. Tests that boot a
    Starlette ``TestClient`` trigger ``server.lifespan`` which pins the
    baseline; subsequent tests inherit the pin and may see different
    rank-comparison behaviour depending on test order. Reset to ``None``
    + remove the env var on every test boundary so each test starts
    with the documented "no pin" state. Tests that need a pin call
    ``initialize_runtime_mode_baseline(...)`` explicitly.
    """
    # The baseline reset only clears OUROBOROS_BOOT_RUNTIME_MODE; the MAIN runtime-mode
    # env (`OUROBOROS_RUNTIME_MODE`, set by apply_settings_to_env/save_settings) is what
    # `get_runtime_mode()` reads.  The operator's inherited runtime mode must not change
    # test semantics either: hermetic review intentionally loads the live non-secret
    # settings before spawning pytest.  Remove it for the test so the documented
    # default applies; the autouse os.environ snapshot restores it afterwards.
    os.environ.pop("OUROBOROS_RUNTIME_MODE", None)
    try:
        from ouroboros.config import reset_runtime_mode_baseline_for_tests
        reset_runtime_mode_baseline_for_tests()
    except Exception:
        pass
    yield
    try:
        from ouroboros.config import reset_runtime_mode_baseline_for_tests
        reset_runtime_mode_baseline_for_tests()
    except Exception:
        pass


@pytest.fixture(autouse=True)
def _hide_bundled_skills(monkeypatch):
    """Keep skill tests isolated from the developer machine's data plane.

    v4.50: neutralise the data-plane skills lookup so a developer
    machine with installed skills under ``~/Ouroboros/data/skills/`` does
    not poison test results. ``discover_skills`` consults
    ``_resolve_data_skills_dir`` for its primary scan; pinning that to
    ``None`` forces tests to either pass an explicit ``drive_root`` (the
    new contract since v4.50 — the helper now honours that argument)
    or stick to ``OUROBOROS_SKILLS_REPO_PATH`` fixtures under tmp_path.

    Production keeps the default behaviour untouched; this fixture only
    neutralises global data-plane lookups inside the pytest process.
    """
    # Patch the data-plane resolver to None unless the caller supplied
    # an explicit ``drive_root`` (in which case the v4.50 implementation
    # honours that argument and never touches the global). The signature
    # check via ``*args`` keeps the fixture compatible with both the
    # legacy zero-arg call and the new drive_root-aware one.
    real_resolver = None
    try:
        import ouroboros.skill_loader as loader_mod
        real_resolver = loader_mod._resolve_data_skills_dir
    except Exception:
        pass

    def _hermetic_resolver(*args, **kwargs):
        if args and args[0] is not None:
            return real_resolver(*args, **kwargs) if real_resolver else None
        return None

    if real_resolver is not None:
        monkeypatch.setattr(
            "ouroboros.skill_loader._resolve_data_skills_dir",
            _hermetic_resolver,
        )


@pytest.fixture(autouse=True)
def _program_observations_stay_off(request, monkeypatch, _os_environ_isolation):
    """Fake engine acquisitions do not implicitly start process-wide observation work."""
    from ouroboros import harness_program_facts

    if not request.node.get_closest_marker("program_observations"):
        monkeypatch.setattr(harness_program_facts, "_request", lambda *_: None)
    yield
    if request.node.get_closest_marker("program_observations"):
        for thread in threading.enumerate():
            if thread.name == "vendor-program-observation":
                thread.join(timeout=5)
                assert not thread.is_alive(), "the observation's test must finish its owned work"


@pytest.fixture(autouse=True)
def _starter_skills_stay_off(request, monkeypatch):
    """No ordinary test starts the starter-skill installer; a test of the installer opts in.

    ``skill_starter.schedule_starter`` is the door of every background starter run: the boot of
    a fresh data root with a ready provider and no onboarding stamp (#1995), a retry of a pending
    run, every onboarding completion. That run clones the configured skill sources (by default
    the Official hub on GitHub) and installs skills while the test goes on, so outside tests
    marked ``starter_skills`` the door starts nothing. A server a test runs in its own
    interpreter does not load this file: its harness closes the door itself (tests/_cost_driver.py
    stubs it; the real-server shutdown tests configure no starter skills).
    """
    if request.node.get_closest_marker("starter_skills"):
        yield
        return
    from ouroboros import skill_starter

    def schedule_starter(drive_root, ids, *, origin, repo_dir=None, expected_reset_id=""):
        thread = threading.Thread(target=lambda: None, name="starter-skills-off", daemon=True)
        thread.start()
        return thread

    monkeypatch.setattr(skill_starter, "schedule_starter", schedule_starter)
    yield


@pytest.fixture(autouse=True)
def _join_starter_threads(monkeypatch, _os_environ_isolation):
    """Every onboarding completion owns its starter work until this test ends.

    Fixture dependencies keep data/config bindings and the environment in force
    until the starter finishes. Join its source refreshes afterwards: it can start them
    after a module-local source fixture has already finalized.
    """
    yield
    starter = sys.modules.get("ouroboros.skill_starter")
    if starter is not None:
        assert starter.join_starters(timeout=240), "starter skill installation did not finish"
        from tests._skill_source_fixtures import join_source_refreshes

        join_source_refreshes(timeout=120)


@pytest.fixture(autouse=True)
def _isolate_evolution_stop_latch(monkeypatch):
    """A received evolution Stop is a process-lifetime latch (#1307); no test inherits one."""
    from supervisor import evolution_lifecycle

    monkeypatch.setitem(evolution_lifecycle._STOP_LATCH, "stopped", False)


@pytest.fixture(autouse=True)
def _isolate_workspace_executor_globals():
    """Snapshot/reset/restore service registries AND their process-lifetime Panic latches.

    Real Panic requests retire admission even with empty registries. A mocked hard exit in
    test_post_task_evolution left that latch set for the next black-box service test.
    Each test gets fresh admission; Panic still latches for its whole test.
    Never terminate saved Popen handles here: production owns process teardown. Lazy imports
    keep stripped builds collectable; only raw state operations run under either module lock
    (services._LOCK is non-reentrant, so calling a service helper there would deadlock).
    """
    try:
        from ouroboros import owned_shutdown, workspace_executor as we
        owned_shutdown._GENERATION_STOP = owned_shutdown._Stop()  # the one owned-work stop is per process
    except Exception:
        we = None
    try:
        from ouroboros.tools import services as svc
    except Exception:
        svc = None
    if we is not None:
        with we._STATE_LOCK:
            saved_we_panic = we._panic_requested
            we._panic_requested = False
            saved_we_services = dict(we._SERVICES)
            saved_we_foreground = dict(we._FOREGROUND)
            we._SERVICES.clear()
            we._FOREGROUND.clear()
    if svc is not None:
        with svc._LOCK:
            saved_svc_panic = svc._panic_requested
            svc._panic_requested = False
            saved_svc_services = dict(svc._SERVICES)
            svc._SERVICES.clear()
    try:
        yield
    finally:
        if we is not None:
            with we._STATE_LOCK:
                we._panic_requested = saved_we_panic
                we._SERVICES.clear()
                we._SERVICES.update(saved_we_services)
                we._FOREGROUND.clear()
                we._FOREGROUND.update(saved_we_foreground)
        if svc is not None:
            with svc._LOCK:
                svc._panic_requested = saved_svc_panic
                svc._SERVICES.clear()
                svc._SERVICES.update(saved_svc_services)


@pytest.fixture
def pinned_path_node(monkeypatch, tmp_path):
    """Opt-in, for a test that runs a real node skill: Ouroboros's own Node consumers wait for the pin's Node (owner,
    14 Nov 2026), which no default-lane run prepares. The PATH Node becomes the exact bundle of an isolated pin that
    names its measured version, so the strict path runs a real Node; this proves the skill, never the shipped pin's
    security qualification. Skips without a runnable PATH Node. Yields that Node's version."""
    from types import SimpleNamespace

    from ouroboros import claudexor_runtime, node_runtime, platform_layer

    found = shutil.which("node")
    version = node_runtime.probe_node_version(found) if found else ""
    if not version:
        pytest.skip("no runnable node on PATH")
    base = tmp_path / "pinned-path-node"
    staged = platform_layer.embedded_node_candidates(base)[0]
    staged.parent.mkdir(parents=True)
    try:
        staged.symlink_to(os.path.realpath(found))
    except OSError:  # Windows without symlink rights
        shutil.copy2(found, staged)

    class _IsolatedPin:  # nothing prepared, no archive: only the exact bundle serves
        pin, pin_error = SimpleNamespace(node_version=version), ""

        def reviewed_node(self, **_kwargs):
            raise claudexor_runtime.ClaudexorRuntimeError("runtime_node_unavailable", "fixture: nothing prepared")

        @staticmethod
        def planned_node(_pin):
            return ""

    bases = platform_layer.bundled_resource_bases
    monkeypatch.setattr(platform_layer, "bundled_resource_bases", lambda: [base, *bases()])
    monkeypatch.setattr(claudexor_runtime, "get_runtime_manager", _IsolatedPin)
    try:
        yield version
    finally:
        for key in [key for key in node_runtime._NODE_HEALTH_MEMO if key[0].startswith(str(base))]:
            node_runtime._NODE_HEALTH_MEMO.pop(key, None)


@pytest.fixture(autouse=True)
def _restore_supervisor_queue_refs():
    """Undo a test's ``init_queue_refs`` rebinding of the supervisor queue's maps.

    Fixtures bind private PENDING/RUNNING objects and rarely bind them back, so a
    later test in the same worker read the earlier one's queue (a scheduled task
    became an extra history read in an unrelated module).
    """
    try:
        from supervisor import queue
    except Exception:
        yield
        return
    saved = (queue.PENDING, queue.RUNNING, queue.QUEUE_SEQ_COUNTER_REF)
    yield
    queue.PENDING, queue.RUNNING, queue.QUEUE_SEQ_COUNTER_REF = saved


@pytest.fixture(autouse=True)
def _isolate_repo_writer_gate():
    """Reset the process-global repo-writer admission latch between tests.

    ``supervisor.workers._repo_writer_gate_reason`` is process-wide by design (the
    managed-update fence). A test that drives a REAL ``rollback_managed_update``
    boot path closes it with ``reopen_writer_admission=False`` — deliberately, on
    the production contract that a restart clears it — but the pytest process
    never restarts, so the latch leaks into whatever test xdist schedules next
    (e.g. the emergency-cleanup shutdown test then sees ``preserve_pending``).
    The readiness proof's marker-window hold names that latch's reason and goes with it, and so do the slots
    a refused update stop still holds and the Windows trees a stop still owes.
    Snapshot → run → restore, same pattern as the service-registry isolation."""
    try:
        from ouroboros import platform_process_target
        from supervisor import worker_chat_lane, worker_pool_lifecycle, workers
    except Exception:
        yield
        return
    with workers._repo_writer_gate_lock:
        saved = workers._repo_writer_gate_reason, workers._repo_writer_return_id, worker_chat_lane._PROOF_HOLD[0]
    try:
        yield
    finally:
        with workers._repo_writer_gate_lock:
            workers._repo_writer_gate_reason, workers._repo_writer_return_id, worker_chat_lane._PROOF_HOLD[0] = saved
        worker_pool_lifecycle._UNENDED_SLOTS.clear()
        worker_pool_lifecycle._LEFT_RUNNING.clear()
        platform_process_target._OWED_TREES.clear()


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_teardown(item, nextitem):  # noqa: ARG001
    """Keep a valid asyncio event loop available during the teardown phase.

    Fixture finalizers run during teardown (LIFO order).  If they call
    asyncio.get_event_loop() after a test that used asyncio.run(), they
    would raise RuntimeError because pytest_runtest_call already cleared
    the loop.  This hook installs a temporary loop for teardown and
    closes it afterwards. Last, a passed test's folder goes (``_test_folders``).
    """
    teardown_loop = item.stash[_PHASE_EVENT_LOOPS][1]
    asyncio.set_event_loop(teardown_loop)
    tmp = (getattr(item, "funcargs", None) or {}).get("tmp_path")
    outcome = None
    try:
        outcome = yield  # fixture finalizers and teardown run here
    finally:
        births = item.stash.get(_FUNCTION_JOB_BIRTHS, None)
        if births is not None:
            del item.stash[_FUNCTION_JOB_BIRTHS]
        teardown_loop.close()
        asyncio.set_event_loop(None)
        from tests._store_journal_shared import give_back_converted_journals

        give_back_converted_journals()  # every monkeypatch undone: what a forced journal converted reverts
        _restore_a_first_imported_launcher(item)
        try:
            _fail_if_the_password_resolver_leaked(item)
            _fail_if_a_thread_leaked(item)
        finally:
            if births is not None:
                _test_folders.retry_windows_jobs(*births)
        _fail_if_retention_was_left(item, tmp)
        if outcome is not None and outcome.excinfo is None:
            _test_folders.release_passed(tmp, run_root=_SAFE_TEMP_ROOT, child_seam=_PYTEST_POPEN_PATCHED)


def _restore_a_first_imported_launcher(item):
    """A launcher this test imported first gets its import-time server generation back (#5189), only now: an undone
    patch of a field a start had already published would bring that server back for every later test."""
    if item.stash.get(_LAUNCHER_FIRST_IMPORTED, False) and (launcher := sys.modules.get("launcher")) is not None:
        for name in _LAUNCHER_GENERATION:
            setattr(launcher, name, None)


_PRISTINE_PASSWORD_RESOLVER = None


def _fail_if_the_password_resolver_leaked(item):
    """A started-and-never-stopped ``patch("ouroboros.server_auth.get_configured_network_password")``
    on a shared xdist worker made the password gate answer '' for every later module (the rc.11
    macos-latest red, the rc.12 ubuntu/macos red — the victim was named, never the leaker). After
    EVERY fixture of the item is torn down (monkeypatch included) the module attribute must be the
    genuine function again; otherwise the test that leaked it is named here and the attribute is
    restored so no victim fails by worker ordering."""
    import os

    import ouroboros.server_auth as server_auth

    global _PRISTINE_PASSWORD_RESOLVER
    current = server_auth.__dict__.get("get_configured_network_password")
    genuine = (getattr(current, "__module__", None) == "ouroboros.server_auth"
               and getattr(current, "__name__", "") == "get_configured_network_password")
    if genuine:
        _PRISTINE_PASSWORD_RESOLVER = _PRISTINE_PASSWORD_RESOLVER or current
        return
    server_auth.get_configured_network_password = _PRISTINE_PASSWORD_RESOLVER or (
        lambda: server_auth.resolve_network_password(
            os.environ.get(server_auth.NETWORK_PASSWORD_KEY, ""), server_auth._saved_password))
    pytest.fail(f"{item.nodeid} left ouroboros.server_auth.get_configured_network_password patched "
                f"({type(current).__name__}); a started patch was never stopped", pytrace=False)


# ---- thread hygiene: name the test that LEAKS a thread, not the victim it pollutes ----
#
# A daemon thread that outlives its test keeps running on the shared xdist worker: a 0.5 s poll
# loop lands in a later test's GLOBAL ``time.sleep`` patch (tests/test_delegate_hold.py pinned
# its backoff by presence instead of position for that), a settings-to-environment re-applier
# overwrites os.environ after the conftest snapshot restored it (tests/test_server_auth.py was
# rewritten around a pure resolver for that). Both times the victim was named and the leaker
# never was. Same shape as the password-resolver guard above: snapshot the live thread idents
# BEFORE the item's fixtures set up, and after EVERY fixture of the item is torn down every
# thread that appeared since must be gone (a bounded grace lets a stopped-but-not-joined
# thread finish); otherwise the item is failed with the thread names and recorded for the
# session report line.
_THREADS_BEFORE_ITEM = pytest.StashKey()
_THREAD_LEAKS: list = []  # (nodeid, [thread names]) — session-scoped, merged onto the controller
_THREAD_LEAK_GRACE_SEC = 2.0
# By-design detached threads, listed by name prefix — each entry names its owner and why.
_DETACHED_THREAD_NAME_PREFIXES = (
    # ouroboros/project_naming.py: the inner namer call is deliberately abandoned when it
    # overruns the wall-clock bound (the outer ``namer-<task_id>`` returns without joining it).
    "namer-call-",
    # ouroboros/gateway/onboarding.py: the idle worker of the module-lifetime single-worker
    # snapshot executor — kept process-global on purpose so a retried completion JOINS an
    # in-flight daemon read (issue #464) instead of starting a second blocked thread.
    "onboarding-snapshot",
    # ouroboros/server_auth.py: the network gate's process-global reader thread, idle between
    # reads — every scope's settings read and the first session-key read run there, in order,
    # off the ASGI loop, and every later request reuses it.
    "auth-gate-reader",
    # ouroboros/process_scope.py: the task-end cleanup a terminal result write starts
    # (``note_task_terminal_transition``) runs outside the store transaction and is never
    # joined by the writer; a test that must observe its outcome calls
    # ``process_scope.wait_for_cleanups()``.
    "task-scope-cleanup-",
)



def _fail_if_a_thread_leaked(item):
    before = item.stash.get(_THREADS_BEFORE_ITEM, None)
    if before is None:
        return
    deadline = time.monotonic() + _THREAD_LEAK_GRACE_SEC
    leaked = []
    for thread in threading.enumerate():
        if thread in before or thread is threading.current_thread():
            continue
        if thread.name.startswith(_DETACHED_THREAD_NAME_PREFIXES):
            continue
        thread.join(timeout=max(0.0, deadline - time.monotonic()))
        if thread.is_alive():
            leaked.append(f"{thread.name}{'' if thread.daemon else ' (non-daemon)'}")
    if not leaked:
        return
    _THREAD_LEAKS.append((item.nodeid, leaked))
    pytest.fail(f"{item.nodeid} leaked {len(leaked)} thread(s) still alive after every fixture "
                f"was torn down: {', '.join(leaked)} — stop/join it at its owner (a fixture "
                f"finalizer or the test's own missing stop), do not widen the tolerance of the "
                f"test it pollutes", pytrace=False)


# ---- retention hygiene: name the test that leaves a marker behind (#1908) ----
#
# Under an owner that releases its scratch (scripts/safe_test.py, run_tests.py, the native
# preflight) a retention marker keeps its test's folder past the run, and the run's root with it. A
# test that manufactures one (an injected fault, a stubbed reap) retires it; one that forgot left
# that root behind every green battery and nothing named it. retain_tree touches the scratch
# declaration above the tree it marks, so one stat clears a test under an unmoved declaration.
_RETENTION_BEFORE_ITEM = pytest.StashKey()
_BASETEMP_DECLARATION: list = []  # this process's, looked up once


def _basetemp_witness(item):
    try:
        if not _BASETEMP_DECLARATION:
            from ouroboros.test_environment import SCRATCH_MARKER
            base = pathlib.Path(item.config._tmp_path_factory.getbasetemp())
            _BASETEMP_DECLARATION.append(next((path / SCRATCH_MARKER for path in (base, *base.parents)
                                               if (path / SCRATCH_MARKER).is_file()), None))
        return _BASETEMP_DECLARATION[0].stat().st_mtime_ns
    except (AttributeError, OSError):  # no basetemp or declaration: the tmp_path top check remains
        return None


def _fail_if_retention_was_left(item, tmp):
    from ouroboros.test_environment import RETENTION_MARKER
    from tests._shared import retention_left_in

    if _RETENTION_BEFORE_ITEM not in item.stash or not isinstance(tmp, pathlib.Path):
        return
    moved = _basetemp_witness(item) != item.stash[_RETENTION_BEFORE_ITEM]
    left = retention_left_in(tmp) if moved or (tmp / RETENTION_MARKER).exists() else ""
    if left:
        pytest.fail(f"{item.nodeid} left retention in its tmp_path, which keeps that folder and the "
                    f"run root {_SAFE_TEMP_ROOT} past the run: {left} — retire what this test "
                    "manufactured (an injected fault, a stubbed reap) with "
                    "tests._shared.retire_synthetic_retention; a real one means its teardown was never proven",
                    pytrace=False)


@pytest.hookimpl(optionalhook=True, trylast=True)
def pytest_testnodedown(node, error):  # noqa: ARG001
    # pytest-xdist controller: merge each worker's leak list (shipped via workeroutput below).
    _THREAD_LEAKS.extend(getattr(node, "workeroutput", {}).get("thread_leaks", []))
    _test_folders.counts.update(getattr(node, "workeroutput", {}).get("test_folders", {}))
    if error is None:
        return
    session = getattr(node.config, "_ouroboros_session", None)
    reason = f"xdist worker {node.gateway.id} died: {error}"
    controller = node.config.pluginmanager.get_plugin("dsession")
    if not _owned_run():
        # Nobody outer reaps this run: xdist's own crash handling lets running tests finish
        # and clean up their children. The facts are recorded when the session ends.
        if controller is not None and not hasattr(node.config, "_ouroboros_unowned_crash"):
            node.config._ouroboros_unowned_crash = (node, reason, controller.sched)
        return
    if session is not None:
        session.shouldfail = reason
    if controller is not None:
        # xdist's loop reads its own shouldstop, not Session.shouldfail. Stop
        # scheduling before it redistributes the dead worker's pending items.
        controller.shouldstop = reason
        controller._max_worker_restart = 0
        controller.triggershutdown()
        scheduler = controller.sched
        # With no collected/assigned test xdist emits no crash report. Its
        # native schedulers expose precisely the work remove_node would use.
        pending = True
        if hasattr(scheduler, "assigned_work"):
            pending = any(not done for unit in scheduler.assigned_work.get(node, {}).values()
                          for done in unit.values())
        elif hasattr(scheduler, "node2pending"):
            pending = bool(scheduler.node2pending.get(node))
        if getattr(scheduler, "collection", None) is None or not pending:
            _record_worker_crash(node, reason, scheduler)
            pytest.exit(reason, returncode=1)


def _owned_run() -> bool:
    """An outer ProcessContainer will reap this run, so aborting live workers strands nothing.

    Without one (a bare pytest), xdist's own crash handling lets running tests finish and
    clean up their children: nobody else would. The token of the test that started this run
    (tests/_test_folders.py) reaps nothing, so it does not count.
    """
    from ouroboros.process_containment import CONTAINMENT_ENV_PREFIX

    own = _test_folders.custody_prefix()
    return any(key.startswith(CONTAINMENT_ENV_PREFIX) and not key.startswith(own) for key in os.environ)


def _record_worker_crash(node, reason, scheduler):
    collected = getattr(scheduler, "collection", None)
    completed = getattr(node.config, "_ouroboros_completed_tests", set())
    node.config._ouroboros_worker_crash = {
        "worker": node.gateway.id, "reason": str(reason),
        "collection_available": collected is not None,
        "unfinished": sorted({_plain_id(nodeid) for nodeid in collected or []} - completed),
    }


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_logreport(report):
    _test_folders.custody.failed |= report.failed  # a subtest's report comes through here too
    outcome = yield
    node = getattr(report, "node", None)
    config = getattr(node, "config", None)
    session = getattr(config, "_ouroboros_session", None)
    if config is not None:
        completed = getattr(config, "_ouroboros_completed_tests", set())
        if report.when in {"teardown", "???"} or report.failed or report.skipped:
            completed.add(report.nodeid)
        config._ouroboros_completed_tests = completed
    if report.when == "???" and session is not None and session.shouldfail:
        controller = config.pluginmanager.get_plugin("dsession")
        _record_worker_crash(node, session.shouldfail, controller.sched)
        if not _owned_run():
            return
        # All consumers have now recorded xdist's native crash report. Do not
        # await another worker's running test: bounded gateway teardown and the
        # outer ProcessContainer own shutdown; evidence retains unfinished IDs.
        error = pytest.exit.Exception(str(session.shouldfail), returncode=1)
        if hasattr(outcome, "force_exception"):
            outcome.force_exception(error)
        else:  # pluggy < 1.1, still allowed by pytest 7's dependency range.
            raise error


def pytest_terminal_summary(terminalreporter):
    if _THREAD_LEAKS:
        tests = ", ".join(f"{nodeid} [{', '.join(names)}]" for nodeid, names in _THREAD_LEAKS)
        terminalreporter.write_line(
            f"thread hygiene: {sum(len(n) for _, n in _THREAD_LEAKS)} leaked thread(s) in "
            f"{len(_THREAD_LEAKS)} test(s): {tests}")
    else:
        terminalreporter.write_line("thread hygiene: no leaked threads")
    terminalreporter.write_line(_test_folders.summary())
    retained = [str(path) for path in (_PYTEST_ROOT, _PYTEST_REPO_FALLBACK) if path is not None]
    basetemp = getattr(getattr(terminalreporter.config, "_tmp_path_factory", None), "_basetemp", None)
    if basetemp is not None and not any(pathlib.Path(basetemp).is_relative_to(path) for path in retained):
        retained.append(str(basetemp))
    if retained:
        terminalreporter.write_line("test session trees retained (never deleted in-session): "
                                    + ", ".join(retained))


# Pre-v5.15 conftest exported four fixtures (``make_git_repo``, ``tool_context``,
# ``make_chat_mock``, ``make_extension_skill``) that no test ever requested as a
# parameter. They were removed in v5.15.0; tests build their own minimal repos /
# contexts under ``tmp_path`` because the per-test layouts diverged enough that a
# shared fixture was always wrong (different branch names, different ``ToolContext``
# shapes, ``MagicMock`` vs real, etc.).




@pytest.fixture(autouse=True)
def _isolate_direct_activities(monkeypatch):
    from supervisor import active_activity

    monkeypatch.setattr(active_activity, "_DIRECT_ACTIVITY_REGISTRY", active_activity.DirectActivityRegistry())


@pytest.fixture(autouse=True)
def _isolate_in_process_worker_state(monkeypatch):
    """A test that calls ``worker_main`` in this process binds its memory view, chat bus and peer wake queue.
    Leave no worker job, stop, turn or output queue for the next test."""
    job = sys.modules.get("ouroboros.memory_view_job")
    if job is not None:
        for name, value in (("JOBS_SINCE", None), ("_stopped", False), ("_turn_owner", ""), ("_turn_beat", None),
                            ("LAST_JOB", {})):
            monkeypatch.setattr(job, name, value)
    yield
    job = job or sys.modules.get("ouroboros.memory_view_job")
    if job is not None:  # imported, and perhaps made a worker, by this very test
        job.JOBS_SINCE, job._stopped, job._turn_owner, job._turn_beat = None, False, "", None
        job.LAST_JOB.clear()
    # worker_main binds the same output queue for chat and peer wakes. Its process normally exits
    # with it. Here a later test on this worker must never send to that abandoned queue.
    if lane := sys.modules.get("supervisor.worker_chat_lane"):
        lane.bind_worker_bus(None)
    if peer := sys.modules.get("ouroboros.peer_channel_queue"):
        peer.bind_worker_event_queue(None)
