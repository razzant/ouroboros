"""The layers, the packaged install and the gate calls that the tests of the gate's copy of the managed packages share
(tests/test_preflight_managed_packages.py, tests/test_preflight_managed_lanes.py; ouroboros/preflight_packages.py).

Every package laid here is a constant, its metadata and RECORD, a ``.pth`` that names a folder beside it, or a module
that needs an ordinary dependency nobody installed, plus, as files, the installed pytest closure for the runs whose
processes import from the copy. The one ``.pth`` line that may run is pywin32 312's, laid as the bytes that release
published and only read, except on Windows, where the scenario loads the lane's own official pywin32. What a run leaves
out is stated without any working code, and a launch record shows that no process read it. The interpreter whose
processes read a user site is the one outside any venv (``site_python``); the dependency-only lane venv
(``receipt_python``) reads none. That the managed writers install for both with ``--user`` (``pip_install_target_args``)
is stated; the install's root and the launcher's pin are synthetic.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ouroboros import platform_layer, preflight_packages as packages, preflight_runner as pr, test_environment
from tests._preflight_gate import _git, _tiny_repo
from tests._shared import base_interpreter

REPO = pathlib.Path(__file__).resolve().parents[1]
FACT, EXTRA, NEEDS = "ouroboros_layer_fact", "ouroboros_layer_extra", "ouroboros_layer_needs"
READ = {"fact": f"{FACT}.py", "extra": f"layer_extra/{EXTRA}.py", "data": "layer_extra/extra.txt"}
NAME, OTHER, LOCAL = "ouroboros-layer-fact", "ouroboros-layer-other", "ouroboros-layer-local"  # LOCAL: in no lock
PINS = (f"# what these runs select by\n{NAME}==1.2\n{OTHER}==1.0\npywin32==312\n"
        "ouroboros-layer-elsewhere==1.0 ; python_version < '3'\n")
INERT = b"VALUE = 1\n"
# pywin32 312 as its win_amd64 wheels in uv.lock hold them (read as archives, never run): the .pth, line endings
# included, and the module its last line imports; ``_RELEASED`` knows them by these bytes alone.
RELEASED_PTH = "".join(f"{line}\r\n" for line in (
    "# .pth file for the PyWin32 extensions", "win32", "win32\\lib", "pythonwin",
    "# And some hackery to deal with environments where the post_install script", "# isn't run.",
    "import pywin32_bootstrap")).encode("ascii")
RELEASED_BOOTSTRAP = "".join(f"{line}\r\n" for line in (
    '# Imported by pywin32.pth to bootstrap the pywin32 environment in "portable"',
    "# environments or any other case where the post-install script isn't run.",
    "#",
    "# In short, there's a directory installed by pywin32 named 'pywin32_system32'",
    "# with some important DLLs which need to be found by Python when some pywin32",
    "# modules are imported.",
    "",
    "",
    "try:",
    "    import pywin32_system32",
    "except ImportError:  # Python ≥3.6: replace ImportError with ModuleNotFoundError",
    "    pass",
    "else:",
    "    import os",
    "",
    "    # We're guaranteed only that __path__: Iterable[str]",
    "    # https://docs.python.org/3/reference/import.html#path-attributes-on-modules",
    "    for path in pywin32_system32.__path__:",
    "        if os.path.isdir(path):",
    "            os.add_dll_directory(path)",
    "            break",
)).encode("utf-8")
PYWIN32_ARCHIVES = {  # uv.lock's sha256 of the two wheels those bytes were read from
    "cp310-win_amd64": "5dbc35d2b5320dc07f25fa31269cfb767471002b17de5eb067d03da68c7cb2db",
    "cp312-win_amd64": "b457f6d628a47e8a7346ce22acb7e1a46a4a78b52e1d17e1af56871bd19a93bc",
}
WIN32_LIB = "win32/lib" if os.name == "nt" else "win32\\lib"  # the .pth's ``win32\lib``, as each platform reads it


def _dist(folder: pathlib.Path, name: str, version: str, files: dict) -> list[str]:
    """One installed distribution as an installer leaves it: FILES, its METADATA and the RECORD that names them all. The
    paths of its files."""
    info = f"{name.replace('-', '_')}-{version}.dist-info"
    files = {**files, f"{info}/METADATA": f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n"}
    files[f"{info}/RECORD"] = "".join(f"{path},,\n" for path in (*files, f"{info}/RECORD"))
    for path, content in files.items():
        (folder / path).parent.mkdir(parents=True, exist_ok=True)
        (folder / path).write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    return sorted(files)


def _lay(folder: pathlib.Path, closure=(), version="1.2", data="data of the extra folder\n") -> list[str]:
    """What Update leaves in the minor's folder: the whole of one version and nothing of the one before, with CLOSURE's
    installed files beside it when the run's processes import pytest from the copy; the distribution's files."""
    shutil.rmtree(folder, ignore_errors=True)
    files = _dist(folder, NAME, version, {
        f"{FACT}.py": f"VERSION = '{version}'\n",
        f"{FACT}.pth": "# the folder beside this file, and one that is not there\n\nlayer_extra\nlayer_absent\n",
        f"{NEEDS}.py": "import ouroboros_layer_absent\n",
        f"layer_extra/{EXTRA}.py": "NAME = 'extra'\n",
        "layer_extra/extra.txt": data})
    (folder / "__pycache__").mkdir()
    (folder / "__pycache__" / "cached.txt").write_text("not part of the packages\n", encoding="utf-8")
    for source, relative in closure:
        (folder / relative).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, folder / relative)
    return files


def _declared(bootstrap: bytes = RELEASED_BOOTSTRAP) -> dict:
    """pywin32 312's declaration as its wheel lays it, as data: the .pth, its module (BOOTSTRAP, none when empty) in the
    folder the .pth names before importing it, and the plain folder that module imports, with a data file in it."""
    files = {"pywin32.pth": RELEASED_PTH, "win32/note.txt": "the folder the .pth names first\n",
             "pywin32_system32/dlls.txt": "where the release keeps its DLLs\n"}
    return {**files, **({f"{WIN32_LIB}/pywin32_bootstrap.py": bootstrap} if bootstrap else {})}


def _locked_repo(tmp_path, pins: str = PINS, **tiny) -> pathlib.Path:
    """The tiny repository with the runtime lock committed at HEAD and before it: either phase's run selects by it."""
    repo = _tiny_repo(tmp_path, **tiny)
    (repo / packages.LOCK).write_text(pins, encoding="utf-8")
    _git(repo, "add", packages.LOCK)
    _git(repo, "commit", "-qm", "pin the runtime")
    _git(repo, "commit", "-q", "--allow-empty", "-m", "a change")
    return repo


@pytest.fixture(scope="session")
def site_python():
    """An interpreter outside any venv, so it reads a user site as the packaged one does: this run's own, or the one its
    venv was made from. Nothing is installed in it; what it imports beyond its own comes from the layer a test lays."""
    python = base_interpreter()
    env = {key: value for key, value in os.environ.items() if key != "__PYVENV_LAUNCHER__"}
    answer = subprocess.run([python, "-I", "-B", "-c", "import sys; print(sys.prefix == sys.base_prefix)"], env=env,
                            capture_output=True, text=True, timeout=60)  # -I hears no environment
    if answer.stdout.strip() != "True":  # a venv's own copy fails: it is the evidence these tests give
        pytest.fail(f"no interpreter outside a venv reads a user site here ({python!r})")
    return python


@pytest.fixture
def install(tmp_path, monkeypatch, receipt_python):
    """A packaged install as its server's process sees it: the data root, the launcher's pin, the minor's folder."""
    data = tmp_path.resolve() / "data"
    base = data / "state" / "python-userbase"
    base.mkdir(parents=True)
    monkeypatch.setattr(platform_layer, "pip_install_target_args", lambda _python: ["--user"])
    monkeypatch.setenv("PYTHONUSERBASE", str(base))
    monkeypatch.delenv("__PYVENV_LAUNCHER__", raising=False)  # a base interpreter started from here stays itself
    named = subprocess.run(
        [receipt_python, "-I", "-S", "-B", "-c",
         "import site, sys; site.USER_BASE, site.USER_SITE = sys.argv[1], None; print(site.getusersitepackages())",
         str(base)], capture_output=True, text=True, check=True).stdout.strip()
    folder = pathlib.Path(named)
    return SimpleNamespace(data=data, base=base, folder=folder, files=_lay(folder), python=receipt_python)


@pytest.fixture
def stubbed_passes(monkeypatch):
    """A green lane outcome fixed on purpose: those tests are about what a run binds, not about its lanes."""
    calls = []
    monkeypatch.setattr(pr, "_warm_bytecode", lambda *_args, **_kwargs: "")
    monkeypatch.setattr(pr, "observed_worker_ids", lambda *_args: {"gw0", "gw1"})
    monkeypatch.setattr(pr, "_execute_pytest_pass", lambda *args: calls.append(args) or (0, "green", ""))
    return calls


@pytest.fixture
def made_ready(monkeypatch):
    """Each time a run makes its copy and checks its plugins, as it happens."""
    made, ready = [], pr._ready_interpreter
    monkeypatch.setattr(pr, "_ready_interpreter", lambda *args, **kwargs: made.append(args) or ready(*args, **kwargs))
    return made


@pytest.fixture
def launches(monkeypatch):
    """Every process started meanwhile, as ``(argv, the PYTHONUSERBASE it was given)``; each still starts.

    Recorded at ``Popen.__init__``, so ``subprocess.Popen`` stays the genuine class: a tracked start
    (``shell_process.contained_popen``) still gets its containment and its measured end."""
    started, init = [], subprocess.Popen.__init__

    def recorded(self, args, *rest, **kwargs):
        env = os.environ if kwargs.get("env") is None else kwargs["env"]
        started.append(([args] if isinstance(args, (str, bytes)) else [str(arg) for arg in args],
                        env.get("PYTHONUSERBASE", "")))
        init(self, args, *rest, **kwargs)

    monkeypatch.setattr(subprocess.Popen, "__init__", recorded)
    return started


def _outer() -> str:
    """The gate copy this very session reads, when it runs inside a packaged gate; "" in any other run."""
    return test_environment.active_managed_user_base(sys.modules.get("site"))


def _reading_a_copy(launches) -> list:
    """The launches given a copy of these tests' own as their user base: the processes that would read it."""
    return [argv for argv, base in launches
            if base and base != _outer() and pathlib.Path(base).name == packages.DIRECTORY]


def _copied(root, install) -> list[str]:
    copy = pathlib.Path(root, packages.DIRECTORY, install.folder.relative_to(install.base))
    return sorted(path.relative_to(copy).as_posix() for path in copy.rglob("*") if path.is_file())


def _digest(path) -> str:
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def _snapshot(folder) -> dict:
    return {path.relative_to(folder).as_posix(): (path.lstat().st_mtime_ns, _digest(path) if path.is_file() else "")
            for path in sorted(pathlib.Path(folder).rglob("*"))}


def _rewrite(path, old: bytes, new: bytes) -> None:
    """Other bytes under the same name, size and times."""
    before, content = path.stat(), path.read_bytes()
    path.write_bytes(content.replace(old, new))
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns) and path.read_bytes() != content


def _link(path: pathlib.Path, target: pathlib.Path) -> None:
    try:
        path.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("this account cannot make links")


def _record(ctx, name: str) -> dict:
    return json.loads(pathlib.Path(ctx._preflight_test_evidence, name).read_text(encoding="utf-8"))


def _gate(repo, ctx, **how) -> dict:
    """The record of one green gate call."""
    verdict = pr.run_hermetic_pytest(repo, ctx=ctx, **how)
    assert verdict is None, verdict
    return _record(ctx, "result.json")
