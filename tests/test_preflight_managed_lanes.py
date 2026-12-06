"""The processes of a gate run over a packaged interpreter's managed packages: what each of them reads.

Real lanes, real nested sessions and, on Windows, the real pywin32, over the layers and under the statements of
tests/test_preflight_managed_packages.py, which holds the gate's own decisions about what a run copies
(both lay them with tests/_managed_packages.py).
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys

import pytest

from ouroboros import preflight_packages as packages, preflight_receipts as receipts, preflight_runner as pr
from ouroboros import test_environment
from ouroboros.commit_admission import workload_fingerprint
from tests import _managed_packages as layers, _preflight_gate as gate
from tests._managed_packages import (
    NAME, PINS, READ, RELEASED_BOOTSTRAP, RELEASED_PTH, REPO, _digest, _gate, _lay, _link, _locked_repo, _outer,
    _record, _snapshot,
)
from tests._preflight_gate import _ctx, _git, _receipt_files
from tests._shared import SUITE, installed_closure, suite_python

gate_env, receipt_python = gate.gate_env, gate.receipt_python  # the fixtures these tests take, from their shared owners
install, site_python = layers.install, layers.site_python
SEVERAL_RUNS = pytest.mark.timeout(900)  # real gate runs one after another: their own hang bound, not one test's 300 s
WINDOWS_RELEASED = {  # what those wheels hold for a minor: win32/win32api.pyd, pywin32_system32/pywintypes<minor>.dll
    "310": ("24040005bb9c9407f539aaa085e1495d047788ed1e6c51d163ebe0277e582563",
            "d14a89c503599be257b733cafdd66ff8d0e77bc657360dee921d40374820c415"),
    "312": ("8e09d7aa57dc33b663afd219fab21b6a70e9d98cc74a044df4d6cd94799d98c2",
            "9bd7f8c39a84d7b1ea43bfcd33c04631c60f4ff28167e82bb21987cc1c353766"),
}

WINDOWS_PAYLOAD = {  # Sorted UTF-8 member path, NUL, raw sha256 of its content; see the Windows fixture below.
    "310": "fcf57d61f183182135a07914f4cc61d9a0f55b1b18a28ef99bbf66ff5519b0b3",
    "312": "f697288f36234b64cd3017b77e375fd702e200bd68931dd0e593c533c3d569ec",
}


@pytest.fixture(scope="session")
def closure():
    """The installed pytest, pytest-xdist and pytest-timeout, and what this suite's own conftest imports besides
    (``SUITE``), with their dependencies (``installed_closure``). Laid into a layer they give an interpreter with
    nothing installed the gate's passes and a nested session of this suite, and that session ``suite_python``."""
    return installed_closure(SUITE)


_NEEDS_THE_TARGET = '''
import importlib

import ouroboros_layer_fact


def test_needs_the_raised_version():
    assert ouroboros_layer_fact.VERSION == "1.3"


def test_needs_the_new_library():
    assert importlib.import_module("ouroboros_layer_new")
'''


def test_a_candidate_that_needs_what_only_its_own_lock_names_is_an_ordinary_red_run(tmp_path, monkeypatch, install,
                                                                                    site_python, closure):
    """Nothing is installed for a run and no pin counts as installed: real lanes fail, test by test, where the candidate
    already needs the target's version or a library that is not there. That is the tests' own verdict, and it leaves
    neither a proof nor a receipt."""
    monkeypatch.setenv("OUROBOROS_AGENT_PYTHON", site_python)
    receipts.capture_executing_source_baseline()
    _lay(install.folder, closure=closure.files)
    repo = _locked_repo(tmp_path, pins=f"{NAME}==1.2\n{closure.pins}", lanes=("parallel",))
    (repo / packages.LOCK).write_text(f"{NAME}==1.3\nouroboros-layer-new==2.0\n{closure.pins}", encoding="utf-8")
    (repo / "tests" / "test_parallel.py").write_text(_NEEDS_THE_TARGET, encoding="utf-8")
    _git(repo, "commit", "-qam", "use the target's versions")
    ctx = _ctx(repo, install.data)
    verdict = pr.run_hermetic_pytest(repo, ctx=ctx)
    assert verdict and "test_needs_the_raised_version" in verdict and "test_needs_the_new_library" in verdict, verdict
    assert "PREFLIGHT_MANAGED_PACKAGES" not in verdict and "PREFLIGHT_PLUGIN_MISSING" not in verdict
    assert not ctx._preflight_tests_passed and ctx._preflight_test_proof is None and _receipt_files(install.data) == []
    facts = _record(ctx, "managed_packages.json")
    assert facts["distributions"][NAME] == {"installed": "1.2", "pinned": "1.2"} and set(facts["target"]) == {
        NAME, "ouroboros-layer-new"}


_KEEPS = """import runpy, sys
assert not sys.flags.no_site or 'site' not in sys.modules
helper = runpy.run_path(sys.argv[1])
print(helper['active_managed_user_base'](sys.modules.get('site')))
assert not sys.flags.no_site or 'site' not in sys.modules
"""


@pytest.mark.parametrize("case", ["the gate's copy", "-s", "-I", "-S", "PYTHONNOUSERSITE", "a venv", "another base",
                                  "no site folder", "a linked base", "no owner's root"])
def test_a_process_hands_its_children_only_the_gate_copy_it_already_reads(tmp_path, install, site_python, case):
    """``test_environment.active_managed_user_base``, which a pytest session's conftest and a nested gate ask, in real
    processes over an empty user site: only a process that reads a gate run's copy, beneath that run's own root, as its
    user site gets its base back; explicit isolation, a venv, the launcher's or a bare session's own base, one without
    a site folder, one reached through a link and a folder of that name in no test owner's root give nothing."""
    owner = tmp_path.resolve()
    base = owner / ("python-userbase" if case == "another base" else packages.DIRECTORY)
    if case != "no site folder":
        (base / install.folder.relative_to(install.base)).mkdir(parents=True)
    if case != "no owner's root":
        (owner / test_environment.EVIDENCE_POINTER).write_text("evidence\n", encoding="utf-8")
    spelled = base
    if case == "a linked base":
        _link(owner / "alias", owner)
        spelled = owner / "alias" / base.name
    python, flags = install.python if case == "a venv" else site_python, [case] if case in ("-s", "-I", "-S") else []
    off = "1" if case == "PYTHONNOUSERSITE" else ""  # named when empty: the conftest refills an absent key
    answer = subprocess.run([python, "-B", *flags, "-c", _KEEPS, str(REPO / "ouroboros" / "test_environment.py")],
                            env={**os.environ, "PYTHONUSERBASE": str(spelled), "PYTHONNOUSERSITE": off},
                            cwd=tmp_path, capture_output=True, text=True, timeout=60)
    assert answer.returncode == 0, answer.stderr
    assert answer.stdout.strip() == (str(base) if case == "the gate's copy" else "")


def test_this_session_hands_its_children_exactly_the_copy_it_reads(tmp_path):
    """The conftest of this very session. Under a gate run that has a copy its processes read, the session's children
    keep that base, also one started with an explicit environment that names no user base: the conftest's Popen fills
    every session default such an environment lacks (``_isolated_child_env``, tests/conftest.py:291-349), so the child
    below needs none passed. A gate nested in it finds its plugins there from an empty root of its own; any other
    session's children read no user site, as before. The real run below starts this test in a nested session of the
    suite and names the copy it must find (LAYER_COPY). There a command behind scripts/safe_test.py, which reads no user
    site, imports pytest and its two plugins only from ``suite_python``'s venv, as byte copies of the files this session
    reads, while the session's own interpreter behind it does not; any other run makes no venv."""
    from tests import conftest

    if not conftest._PYTEST_DEFAULTS:
        pytest.skip("a live-data run installs no defaults")
    managed, defaults = _outer(), conftest._PYTEST_DEFAULTS
    if "LAYER_COPY" in os.environ:
        assert managed == os.environ["LAYER_COPY"] and os.environ.get("PYTEST_XDIST_WORKER")
        for name in ("pytest", "xdist.plugin", "pytest_timeout"):
            origin = pathlib.Path(sys.modules[name].__file__).resolve(strict=True)
            assert origin.is_relative_to(pathlib.Path(managed).resolve()), (name, origin, managed)
        probe = ("import json, pathlib, sys; import pytest, xdist.plugin, pytest_timeout; print('ORIGINS ' + "
                 "json.dumps({key: str(pathlib.Path(sys.modules[key].__file__).resolve()) for key in "
                 "('pytest', 'xdist.plugin', 'pytest_timeout')}))")
        prepared = suite_python()
        venv = pathlib.Path(prepared).parent.parent.resolve()  # the venv, not where its interpreter links to
        ran = {python: subprocess.run(
            [sys.executable, "-I", "-S", str(REPO / "scripts/safe_test.py"), "--temp-parent", str(tmp_path), "--",
             python, "-c", probe], cwd=REPO, capture_output=True, text=True, timeout=180)
            for python in (prepared, sys.executable)}
        assert prepared != sys.executable and ran[prepared].returncode == 0, ran[prepared].stderr[-2000:]
        [line] = [row for row in ran[prepared].stdout.splitlines() if row.startswith("ORIGINS ")]
        for name, origin in json.loads(line.removeprefix("ORIGINS ")).items():
            assert pathlib.Path(origin).is_relative_to(venv), (name, origin, venv)
            assert not pathlib.Path(origin).is_relative_to(pathlib.Path(managed).resolve()), (name, origin)
            assert pathlib.Path(origin).read_bytes() == pathlib.Path(sys.modules[name].__file__).read_bytes(), name
        plain = [json.loads(row.removeprefix("ORIGINS ")) for row in ran[sys.executable].stdout.splitlines()
                 if row.startswith("ORIGINS ")]
        assert ran[sys.executable].returncode != 0 or not any(  # unprepared, it finds them nowhere or elsewhere
            pathlib.Path(origin).is_relative_to(venv) for origin in plain[0].values())
    elif not managed:
        assert suite_python() == sys.executable  # no gate copy: nothing to prepare, no venv made
    own = str(pathlib.Path(conftest._PYTEST_ROOT).resolve() / "userbase")
    expected = (managed, False) if managed else (own, True)
    assert (defaults["PYTHONUSERBASE"], "PYTHONNOUSERSITE" in defaults) == expected
    assert os.environ["PYTHONUSERBASE"] == defaults["PYTHONUSERBASE"]
    reads = "import site; print(site.USER_BASE if site.ENABLE_USER_SITE else '')"
    child = subprocess.run([sys.executable, "-c", reads], capture_output=True, text=True, check=True, timeout=60,
                           env={key: os.environ[key] for key in ("PATH", "SYSTEMROOT") if key in os.environ})
    assert child.stdout.strip() == managed
    if managed:
        assert pr._verify_preflight_plugins(sys.executable, tmp_path) == []


_INNER_PROBE = "import ouroboros_layer_fact  # a -p plugin from a PYTHONPATH of its own reads the copy too\n"
_OBSERVER = '''
import hashlib
import json
import os
import pathlib
import runpy
import subprocess
import sys
from importlib import metadata

import ouroboros_layer_extra as extra
import ouroboros_layer_fact as fact
import pytest

READ = "import ouroboros_layer_fact; print(ouroboros_layer_fact.VERSION)"
OBSERVED, INNER, SUITE = (os.environ["LAYER_" + name] for name in ("OBSERVED", "INNER", "SUITE"))


def _child(python, *flags, **env):
    """The version a child of this test imports, "" when it finds none."""
    return subprocess.run([python, "-B", *flags, "-c", READ], env={**os.environ, **env}, capture_output=True,
                          text=True).stdout.strip()


def _nested():
    """The suite's own session test, once, in a nested session of it: its conftest, its workers, a -p plugin."""
    if not os.path.exists(OBSERVED + "/nest"):
        return None
    os.unlink(OBSERVED + "/nest")
    session = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-n", "auto", "-p", "inner_probe", "-p", "no:cacheprovider",
         "-o", "addopts=", os.environ["LAYER_SESSION"]], cwd=SUITE, capture_output=True, text=True,
        env={**os.environ, "PYTHONPATH": INNER, "LAYER_COPY": os.environ["PYTHONUSERBASE"]})
    return [session.returncode, (session.stdout + session.stderr)[-4000:]]


def _observe(name, children=None, nested=None):
    files = {"fact": pathlib.Path(fact.__file__), "extra": pathlib.Path(extra.__file__),
             "data": pathlib.Path(extra.__file__).with_name("extra.txt")}
    row = {"worker": os.environ.get("PYTEST_XDIST_WORKER", ""), "base": os.environ.get("PYTHONUSERBASE", ""),
           "keeps": runpy.run_path(SUITE + "/ouroboros/test_environment.py")["active_managed_user_base"](sys.modules.get("site")),
           "versions": [fact.VERSION, metadata.version("ouroboros-layer-fact"), _child(sys.executable)],
           "read": {kind: [str(path), hashlib.sha256(path.read_bytes()).hexdigest()] for kind, path in files.items()},
           "plugins": {key: str(pathlib.Path(sys.modules[key].__file__).resolve(strict=True))
                       for key in ("pytest", "xdist.plugin", "pytest_timeout")},
           "children": children, "nested": nested}
    pathlib.Path(OBSERVED, name + ".json").write_text(json.dumps(row), encoding="utf-8")


@pytest.mark.parametrize("number", range(4))
def test_in_a_worker(number):
    _observe(f"worker-{number}")


@pytest.mark.serial("exclusive")
def test_alone():
    _observe("alone", {
        "another PYTHONPATH": _child(sys.executable, PYTHONPATH=INNER), "-I": _child(sys.executable, "-I"),
        "-s": _child(sys.executable, "-s"), "-S": _child(sys.executable, "-S"),
        "venv": _child(os.environ["LAYER_VENV"]), "bare": _child(sys.executable, PYTHONUSERBASE="")}, _nested())
'''


@SEVERAL_RUNS
def test_every_process_of_a_real_run_reads_the_one_copy_and_an_update_reuses_nothing(tmp_path, monkeypatch, install,
                                                                                     site_python, closure):
    """The real lanes over a tiny repository on a base interpreter that reads a user site: the
    plugin check, warm collection, the admitted xdist workers, the one-process pass, a child of each test and the receipt
    readings get one copy as their user base and the bundle-free PYTHONPATH of the gate, import pytest, its plugins
    and the packages from it and read the installed bytes. A child given another PYTHONPATH keeps the copy; children
    started with -I, -s, -S or without the base, and a venv's child, read none. In the one-process pass a nested pytest
    of this very suite, with its real conftest, a worker and a PYTHONPATH of its own, keeps it too. Unchanged
    packages are then reused from the process, which prepares no environment at all, and from the durable receipt; a
    newer version than the lock pins, installed whole as Update leaves it, runs again and is reported as installed.
    A local base interpreter with incomplete metadata cannot issue a durable receipt for either version."""
    receipts.capture_executing_source_baseline()
    observed, inner, started, build = tmp_path / "observed", tmp_path / "inner", [], pr._preflight_env
    observed.mkdir()
    inner.mkdir()
    (inner / "inner_probe.py").write_text(_INNER_PROBE, encoding="utf-8")
    (observed / "nest").touch()  # a file: nothing in the environment, which a proof binds, differs between the runs
    session = test_this_session_hands_its_children_exactly_the_copy_it_reads.__name__
    for key, value in (("LAYER_OBSERVED", observed), ("LAYER_INNER", inner), ("LAYER_VENV", install.python),
                       ("LAYER_SUITE", REPO), ("LAYER_SESSION", f"tests/{pathlib.Path(__file__).name}::{session}"),
                       ("OUROBOROS_AGENT_PYTHON", site_python)):
        monkeypatch.setenv(key, str(value))
    _lay(install.folder, closure=closure.files)

    # Check the base independently, without our user site. A local legacy install can run all the lanes even
    # when it cannot be identified for a durable receipt. The CI qualification always requires both receipts.
    unidentified = json.loads(subprocess.run(
        [site_python, "-I", "-B", "-c", "import json; from importlib import metadata as m; "
         "print(json.dumps([str(d._path) for d in m.distributions() "
         "if d.read_text('METADATA') is None or d.read_text('RECORD') is None]))"],
        cwd=tmp_path, capture_output=True, text=True, check=True, timeout=60).stdout)
    local_decline = unidentified and not (os.environ.get("GITHUB_ACTIONS") or os.environ.get("CI"))

    def recorded(root, *args, **kwargs):
        env = build(root, *args, **kwargs)
        if pathlib.Path(root).name != "ouroboros-preflight-contract":  # what a proof names, not a run's own root
            started.append((env.get("PYTHONUSERBASE"), env.get("PYTHONNOUSERSITE"), env["PYTHONPATH"]))
        return env

    monkeypatch.setattr(pr, "_preflight_env", recorded)
    repo = _locked_repo(tmp_path, pins=PINS + closure.pins, lanes=("parallel",))
    (repo / "tests" / "test_parallel.py").write_text(_OBSERVER, encoding="utf-8")
    _git(repo, "commit", "-qam", "observe the managed packages")

    def gate(ctx):
        started.clear()
        result, rows = _gate(repo, ctx), {}
        for path in sorted(observed.glob("*.json")):
            rows[path.stem] = json.loads(path.read_text(encoding="utf-8"))
            path.unlink()
        return result, rows

    def assert_read_from_the_copy(ctx, rows, version):
        [(base, no_user_site, path)] = set(started)
        assert pathlib.Path(base).name == packages.DIRECTORY and base != _outer() and no_user_site == ""
        assert pathlib.Path(path) == pr.probe_dir(pathlib.Path(base).parent)
        copy = pathlib.Path(base, install.folder.relative_to(install.base))
        assert set(rows) == {"alone", *(f"worker-{number}" for number in range(4))}
        assert {name for name, row in rows.items() if row["worker"] == ""} == {"alone"}
        for row in rows.values():
            assert row["base"] == row["keeps"] == base and row["versions"] == [version] * 3  # what a conftest keeps
            assert row["read"] == {kind: [str(copy / name), _digest(install.folder / name)]
                                   for kind, name in READ.items()}
            for name, path in row["plugins"].items():
                assert pathlib.Path(path).is_relative_to(copy), (name, path, copy)
        assert rows["alone"]["children"] == {"another PYTHONPATH": version, "-I": "", "-s": "", "-S": "", "venv": "",
                                             "bare": ""}
        facts = _record(ctx, "managed_packages.json")
        assert facts["distributions"][NAME] == {"installed": version, "pinned": "1.2"} and facts["target"] == {}
        assert set(facts["distributions"]) == {NAME, *(line.partition("==")[0] for line in closure.pins.split())}

    def recorded_receipt(ctx, result):
        proof, found = ctx._preflight_test_proof, ctx._preflight_test_disclosure["receipt"]
        assert result["execution"] == "executed" and ctx._preflight_tests_passed and proof is not None, found
        assert packages.tested(proof.workload) == _record(ctx, "managed_packages.json")["identity"]
        if local_decline:
            assert found["status"] == "declined" and found["key"] == "", found
            assert found["reason"].startswith("editable or unidentifiable distributions: "), found
            assert any(path in found["reason"] for path in unidentified) and not _receipt_files(install.data), found
            return ""
        assert found["status"] == "published", found
        record = json.loads((install.data / "state" / receipts.RECEIPTS_DIR / (found["key"] + ".json")).read_text(
            encoding="utf-8"))
        assert (record["task_id"], record["evidence"]) == (ctx.task_id, ctx._preflight_test_evidence)
        assert record["identity"]["workload"] == workload_fingerprint(proof.workload)
        admitted = result["workers"]["workers"]
        assert record["lanes"]["admitted_workers"] == admitted
        assert record["lanes"]["parallel_workers"] >= min(pr.MIN_PREFLIGHT_WORKERS, admitted)
        return found["key"]

    def read_receipt(version, key, origin):
        fresh = _ctx(repo, install.data, "task-b")
        repeated, rows = gate(fresh)
        used = fresh._preflight_test_disclosure["receipt"]
        assert (repeated["execution"], repeated["reused_from"], rows) == ("receipt", origin, {}), version
        assert (used["status"], used["key"], used["origin"]["task_id"]) == ("reused", key, ctx.task_id)

    ctx, before = _ctx(repo, install.data), _snapshot(install.base)
    result, rows = gate(ctx)
    first_key = recorded_receipt(ctx, result)
    assert_read_from_the_copy(ctx, rows, "1.2")
    assert rows["alone"]["nested"][0] == 0 and "1 passed" in rows["alone"]["nested"][1], rows["alone"]["nested"]
    assert [lane["facts"]["collect_exits"] for lane in result["lanes"] if lane["lane"] == "warm"] == [[0]]
    assert _snapshot(install.base) == before
    first_evidence, first_proof = ctx._preflight_test_evidence, ctx._preflight_test_proof
    result, rows = gate(ctx)
    assert (result["execution"], result["reused_from"], rows, started) == ("process_proof", first_evidence, {}, [])
    assert not pathlib.Path(ctx._preflight_test_evidence, "managed_packages.json").exists()
    if not local_decline:
        read_receipt("1.2", first_key, first_evidence)

    _lay(install.folder, closure=closure.files, version="1.3", data="the next version's data, of another length\n")
    after = _snapshot(install.base)
    result, rows = gate(ctx)
    second_key = recorded_receipt(ctx, result)
    assert packages.tested(ctx._preflight_test_proof.workload) != packages.tested(first_proof.workload)
    assert_read_from_the_copy(ctx, rows, "1.3")
    if not local_decline:
        assert first_key != second_key and len(_receipt_files(install.data)) == 2
        read_receipt("1.3", second_key, ctx._preflight_test_evidence)
    assert _snapshot(install.base) == after


_LOADED = '''
import hashlib
import json
import os
import pathlib
import site
import sys
from importlib import metadata


def loaded(*first):
    """What this process loads of pywin32, importing FIRST before the rest: the version, and, as the paths Windows has
    for them below the user site it reads, win32api's extension module, the pywintypes module and the pywintypes DLL
    that is loaded, with that DLL's sha256."""
    for name in first:
        __import__(name)
    import _win32sysloader
    import pywintypes
    import win32api
    dll = _win32sysloader.GetModuleFilename("pywintypes%d%d.dll" % sys.version_info[:2]) or ""
    folder = site.getusersitepackages()
    paths = {"real": folder, "pyd": win32api.__file__, "module": pywintypes.__file__, "dll": dll}
    return {"worker": os.environ.get("PYTEST_XDIST_WORKER", ""), "base": site.USER_BASE, "folder": folder,
            "version": metadata.version("pywin32"),
            "pyd_sha256": hashlib.sha256(pathlib.Path(win32api.__file__).read_bytes()).hexdigest(),
            "dll_sha256": hashlib.sha256(pathlib.Path(dll).read_bytes()).hexdigest() if dll else "",
            **{kind: os.path.normcase(os.path.realpath(path)) for kind, path in paths.items()}}
'''
_BUNDLED = _LOADED + '''
site.PREFIXES[:] = [sys.argv[2]]  # started with -S: CPython's own site.main reads this prefix's site after the user site
site.main()
print(json.dumps(loaded(sys.argv[1])))
'''
_PYWIN32_OBSERVER = _LOADED + '''
import pytest


def _observe(name):
    pathlib.Path(os.environ["LAYER_OBSERVED"], name + ".json").write_text(json.dumps(loaded()), encoding="utf-8")


@pytest.mark.parametrize("number", range(2))
def test_in_a_worker(number):
    _observe(f"worker-{number}")


@pytest.mark.serial("exclusive")
def test_alone():
    _observe("alone")
'''


@SEVERAL_RUNS
@pytest.mark.skipif(os.name != "nt", reason="pywin32 and its DLLs exist only on Windows")
def test_on_windows_every_process_loads_the_official_pywin32_of_the_copy(tmp_path, monkeypatch, install, site_python,
                                                                          closure):
    """The released declaration run for real, on this lane's own pywin32 312 (uv.lock: mcp needs it on Windows), first
    checked against the bytes that release published, and laid with the pytest closure as files in the install's user
    site. Every process of the run loads it from the one copy that run prepared: win32api's extension module and the
    pywintypes DLL Windows has loaded, with the released sha256, in either import order in a plain child, and in the
    workers and the one-process pass of a real gate run; the installed packages are not written. In the plain child a
    second copy of the same verified files competes as the bundle's would: a synthetic layout, a temporary prefix whose
    ``Lib/site-packages`` CPython's own ``site.main`` reads after the user site, its ``.pth`` included (the interpreter
    starts with ``-S``, so its own site-packages stay out). Alone, that copy is the one loaded: the competitor is live.
    Whether the base interpreter has a pywin32 of its own is reported, not assumed. The published bytes are pinned for
    the CPython ABIs cp310 and cp312 win_amd64, which uv.lock's wheels and the packaged builds share: there pywin32 312
    is required, and without it this fails (no package loaded is no evidence); another interpreter ABI is skipped by
    this exact witness alone."""
    import sysconfig
    from importlib import metadata

    minor, abi = "%d%d" % sys.version_info[:2], sysconfig.get_config_var("EXT_SUFFIX") or ""
    if sys.implementation.name != "cpython" or abi != f".cp{minor}-win_amd64.pyd" or minor not in WINDOWS_RELEASED:
        pytest.skip(f"pywin32 312's published bytes are pinned for CPython cp310/cp312 win_amd64, not {abi!r}")
    try:
        dist = metadata.distribution("pywin32")
    except metadata.PackageNotFoundError:
        pytest.fail("this Windows lane has no pywin32 to load")
    assert dist.version == "312" and minor in WINDOWS_RELEASED, (dist.version, minor)
    pyd, dll = WINDOWS_RELEASED[minor]
    files = {file.as_posix(): file for file in dist.files or ()}
    released = {"pywin32.pth": hashlib.sha256(RELEASED_PTH).hexdigest(),
                "win32/lib/pywin32_bootstrap.py": hashlib.sha256(RELEASED_BOOTSTRAP).hexdigest(),
                "win32/win32api.pyd": pyd, f"pywin32_system32/pywintypes{minor}.dll": dll}
    for name, digest in released.items():  # authenticity: the release's bytes, not merely the installed ones
        assert name in files and _digest(dist.locate_file(files[name])) == digest, f"{name} is not pywin32 312's"
    shutil.rmtree(install.folder)
    source_site = pathlib.Path(dist.locate_file("")).resolve(strict=True)
    for file in dist.files:
        relative = pathlib.Path(file.as_posix())
        if relative.anchor or ".." in relative.parts or "__pycache__" in relative.parts:
            continue
        source = source_site / relative
        try:
            if packages._kind(source.lstat()) != "f" or source.resolve(strict=True) != source:
                continue
        except (FileNotFoundError, NotADirectoryError):
            continue
        target = install.folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)

    # A local RECORD enumerates, but does not vouch for, an installed wheel. Compare the private fixture with
    # the locked wheel before any interpreter sees it. Its dist-info is installer metadata; its two .data/scripts
    # members install outside the user site. They are not part of its importable runtime payload.
    def payload(folder):
        content = hashlib.sha256()
        for name in sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()
                           and not p.relative_to(folder).parts[0].endswith((".dist-info", ".data"))):
            content.update(name.encode("utf-8") + b"\0" + hashlib.sha256((folder / name).read_bytes()).digest())
        return content.hexdigest()

    assert payload(install.folder) == WINDOWS_PAYLOAD[minor], "runtime files do not match the locked pywin32 wheel"
    bundled = tmp_path / "bundled"  # the competing copy: the same verified files, under a prefix of the test's own
    stock = bundled / "Lib" / "site-packages"
    shutil.copytree(install.folder, stock)
    assert payload(stock) == WINDOWS_PAYLOAD[minor]

    root = (tmp_path / "root").resolve()
    root.mkdir()
    ordinary_env = pr._preflight_env(root, root / "repo", create=False)
    ordinary_env.update(PYTHONUSERBASE=str(install.base), PYTHONNOUSERSITE="")
    ordinary_env.pop("PYTHONPATH", None)

    def child_read(env, first):  # the user site, then the bundled copy, each by CPython's own site.main
        child = subprocess.run([site_python, "-S", "-B", "-c", _BUNDLED, first, str(bundled)],
                               cwd=root, env=env, capture_output=True, text=True, timeout=120)
        assert child.returncode == 0, child.stderr
        return json.loads(child.stdout)

    def binary_facts(row, folder=None):
        below = os.path.normcase(os.path.realpath(folder)) if folder else row["real"]
        return (
            row["version"], row["pyd_sha256"], row["dll_sha256"],
            *(os.path.relpath(row[kind], below) for kind in ("pyd", "module", "dll")),
        )

    expected = ("312", pyd, dll, os.path.join("win32", "win32api.pyd"),
                *([os.path.join("pywin32_system32", f"pywintypes{minor}.dll")] * 2))
    for first in ("pywintypes", "win32api"):
        ordinary = child_read(ordinary_env, first)
        assert pathlib.Path(ordinary["base"]) == install.base
        assert pathlib.Path(ordinary["real"]) == install.folder.resolve()
        assert binary_facts(ordinary) == expected
        assert binary_facts(child_read({**ordinary_env, "PYTHONNOUSERSITE": "1"}, first), stock) == expected
    # The control user site held only pywin32; the real gate also needs its pytest closure.
    for source, relative in closure.files:
        target = install.folder / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    repo = _locked_repo(tmp_path, pins=f"pywin32==312 ; sys_platform == 'win32'\n{closure.pins}", lanes=("parallel",))
    before, prepare, bases = _snapshot(install.base), packages.prepare, []
    own = "import importlib.util as u; print(bool(u.find_spec('pywintypes')))"
    bundle = subprocess.run([site_python, "-I", "-B", "-c", own], capture_output=True, text=True,
                            timeout=60).stdout.strip()

    def preparing(python, temp_root, *args):
        facts, diagnosis = prepare(python, temp_root, *args)
        assert diagnosis == "" and facts["startup"] == [["pywin32.pth", "pywin32 312"]], (diagnosis, facts)
        assert facts["distributions"]["pywin32"] == {"installed": "312", "pinned": "312"}
        bases.append(packages.user_base(temp_root))
        return facts, diagnosis

    monkeypatch.setattr(packages, "prepare", preparing)
    packages.prepare(site_python, root, _ctx(tmp_path, install.data), {"path": tmp_path}, repo)
    env = pr._preflight_env(root, root / "repo", create=False)
    rows = {f"{first} first": child_read(env, first) for first in ("pywintypes", "win32api")}
    packages.forget(root)

    observed = tmp_path / "observed"
    observed.mkdir()
    monkeypatch.setenv("LAYER_OBSERVED", str(observed))
    monkeypatch.setenv("OUROBOROS_AGENT_PYTHON", site_python)
    receipts.capture_executing_source_baseline()
    (repo / "tests" / "test_parallel.py").write_text(_PYWIN32_OBSERVER, encoding="utf-8")
    _git(repo, "commit", "-qam", "load pywin32 from the managed packages")
    assert _gate(repo, _ctx(repo, install.data))["execution"] == "executed"
    rows.update((path.stem, json.loads(path.read_text(encoding="utf-8"))) for path in observed.glob("*.json"))
    assert set(rows) == {"pywintypes first", "win32api first", "alone", "worker-0", "worker-1"}, rows
    assert all(name.startswith("worker") == bool(row["worker"]) for name, row in rows.items()) and len(bases) == 2
    for name, row in rows.items():
        facts = (name, f"the base interpreter's own pywin32: {bundle}", bases, row)
        base = bases[0 if name.endswith(" first") else 1]
        assert row["base"] == base and pathlib.Path(row["folder"]) == pathlib.Path(
            base, install.folder.relative_to(install.base)), facts
        assert binary_facts(row) == expected, facts
    assert _snapshot(install.base) == before
