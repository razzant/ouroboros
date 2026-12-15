"""Per-skill isolated dependency installation helpers.

A skill folder that is a work path (a managed installation's work copy of the reviewed payload,
``work_skill_payloads``) is built in the work domain: every effect there runs as the work domain, every read of
its files is the confined intake, and its interpreters are the container's own. A service folder is built as
before, byte for byte."""

from __future__ import annotations

import contextlib
import hashlib
import importlib.metadata
import json
import os
import platform
import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time
import uuid
import zipfile
from typing import Any, Dict, List

from ouroboros import work_domain
from ouroboros.marketplace.install_specs import install_specs_hash, relative_install_path
from ouroboros.skill_loader import skill_state_dir, skill_state_dir_path
from ouroboros.utils import atomic_write_json, read_json_dict, utc_now_iso, replace_atomic
from ouroboros.verified_download import fetch_exact_file, verify_exact_file


ENV_DIRNAME = ".ouroboros_env"
FINGERPRINT_FILENAME = "fingerprint.json"
DEPS_STATE_FILENAME = "deps.json"
_DEFAULT_TIMEOUT_SEC = 600
_INSTALLER_STDERR_TAIL_BYTES = 12_000
# PYTHONDONTWRITEBYTECODE/PYTHONPYCACHEPREFIX (WA6): preserve bytecode suppression
# into the curated installer env so embedded `python -m venv` / `pip install` never
# write stdlib *.pyc back into a signed+notarized macOS .app bundle (which would
# break the codesign seal). Caches land in data/state/pycache.noindex via the inherited prefix.
_SAFE_ENV_KEYS = {
    "PATH", "SYSTEMROOT", "LANG", "LC_ALL", "LC_CTYPE",
    "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX",
}


def isolated_env_dir(skill_dir: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(skill_dir) / ENV_DIRNAME


def isolated_bin_dirs(skill_dir: pathlib.Path) -> List[pathlib.Path]:
    env_root = isolated_env_dir(skill_dir)
    candidates = [
        env_root / "bin",
        env_root / "python" / ("Scripts" if os.name == "nt" else "bin"),
        env_root / "node" / "node_modules" / ".bin",
        env_root / "cargo" / "bin",
    ]
    return [path for path in candidates if work_domain.exists(path)]


def _present(path: pathlib.Path) -> bool:
    """``Path.is_file`` (links followed); a work path's own metadata, a link counting (a venv's interpreter is one)."""
    return work_domain.kind(path) in ("file", "link") if work_domain.is_work(path) else path.is_file()


def _json(path: pathlib.Path) -> Dict[str, Any] | None:
    """``read_json_dict``; a work file through the confined intake."""
    from ouroboros.work_skill_payloads import _json_read

    return _json_read(path)


def _which(name: str, env: Dict[str, str], env_root: pathlib.Path) -> bool:
    """Whether ``name`` resolves on the build's PATH: the service's lookup, or the work container's own (its PATH
    additions first) for a work folder."""
    if not work_domain.is_work(env_root):
        return bool(shutil.which(name, path=env.get("PATH", "")))
    service = set(os.environ.get("PATH", "").split(os.pathsep))
    added = os.pathsep.join(part for part in env.get("PATH", "").split(os.pathsep) if part and part not in service)
    found = work_domain.run_in_work(["sh", "-c", 'PATH="$1${1:+:}$PATH"; command -v "$2" >/dev/null', "sh", added, name],
                                    timeout_sec=60)
    return work_domain._confirmed(found, f"lookup of {name}").returncode == 0


def _interpreter(env_root: pathlib.Path) -> str:
    """The Python that makes an environment: the service's own, or the work container's for a work folder."""
    from ouroboros.work_skill_payloads import CONTAINER_PYTHON

    return CONTAINER_PYTHON if work_domain.is_work(env_root) else sys.executable


def python_runtime_binary(skill_dir: pathlib.Path) -> pathlib.Path | None:
    bin_dir = isolated_env_dir(skill_dir) / "python" / ("Scripts" if os.name == "nt" else "bin")
    candidate = bin_dir / ("python.exe" if os.name == "nt" else "python")
    return candidate if _present(candidate) else None


def python_env_binding(skill_dir: pathlib.Path) -> str:
    """How the skill's Python environment stands to the running interpreter; a pure read.

    ``absent``; ``current``; ``moved``: the same major.minor recorded under another base
    (``pyvenv.cfg`` ``home``, which ``venv`` writes from ``sys._base_executable``) or with a
    dead interpreter entry, as after the app moved, remounted or re-extracted;
    ``other_python``: a readable other major.minor; ``unreadable``: no home and version.
    The entry's own target is not compared: a Windows launcher or a ``--copies`` binary is a copy."""
    venv = isolated_env_dir(skill_dir) / "python"
    if work_domain.is_work(venv):  # bound to the work container's own interpreter, never to this one
        try:
            if not work_domain.is_dir(venv):
                return "absent"
            return "current" if python_runtime_binary(skill_dir) is not None else "unreadable"
        except OSError:
            return "unreadable"
    try:
        if not venv.is_dir():
            return "absent"
        lines = (venv / "pyvenv.cfg").read_text(encoding="utf-8").splitlines()
        cfg = {key.strip().lower(): value.strip() for key, sep, value in (line.partition("=") for line in lines) if sep}
        version, home = cfg.get("version") or cfg.get("version_info") or "", cfg.get("home", "")
        if not version or not home:
            return "unreadable"
        if version.split(".")[:2] != [str(part) for part in sys.version_info[:2]]:
            return "other_python"
        base = os.path.dirname(os.path.abspath(getattr(sys, "_base_executable", "") or sys.executable))
        live = python_runtime_binary(skill_dir) is not None
    except (OSError, UnicodeError):
        return "unreadable"
    same = os.path.normcase(os.path.realpath(home)) == os.path.normcase(os.path.realpath(base))
    return "current" if live and same else "moved"


def rebind_python_env(skill_dir: pathlib.Path, timeout_sec: int = _DEFAULT_TIMEOUT_SEC) -> None:
    """Point a ``moved`` environment at the running interpreter, keeping its packages (no pip, no network).

    ``venv --upgrade`` keeps an interpreter entry that exists, even a dangling link, so the
    environment's own entries (links, copied binaries, Windows launchers) go first; one run
    of its lexical python then proves it starts as this environment (its ``sys.prefix``)."""
    venv = isolated_env_dir(skill_dir) / "python"
    bin_dir = venv / ("Scripts" if os.name == "nt" else "bin")
    for entry in (bin_dir.iterdir() if bin_dir.is_dir() else ()):
        if re.fullmatch(r"pythonw?(?:_d)?(?:3(?:\.\d+)?)?(?:\.exe)?", entry.name, re.IGNORECASE) and not entry.is_dir():
            entry.unlink()
    env = _installer_env(venv.parent, ecosystem="python")
    probe = "import os, sys; sys.exit(os.path.normcase(os.path.realpath(sys.prefix)) != os.path.normcase(os.path.realpath(sys.argv[1])))"
    for cmd in ([sys.executable, "-m", "venv", "--upgrade", "--without-pip", str(venv)],
                [str(bin_dir / ("python.exe" if os.name == "nt" else "python")), "-c", probe, str(venv)]):
        result = _run(cmd, cwd=venv.parent, env=env, timeout_sec=timeout_sec)
        if result["returncode"] != 0:
            raise RuntimeError("python environment rebind failed" + (f": {result['stderr_tail']}" if result.get("stderr_tail") else ""))


def augment_env_for_skill_deps(env: Dict[str, str], skill_dir: pathlib.Path) -> Dict[str, str]:
    out = dict(env)
    env_root = isolated_env_dir(skill_dir)
    bins = [str(path) for path in isolated_bin_dirs(skill_dir)]
    if bins:
        current = out.get("PATH", "")
        out["PATH"] = os.pathsep.join([*bins, current]) if current else os.pathsep.join(bins)
    python_bin = python_runtime_binary(skill_dir)
    if python_bin:
        out["VIRTUAL_ENV"] = str(python_bin.parent.parent)
    node_modules = env_root / "node" / "node_modules"
    if work_domain.is_dir(node_modules):
        out["NODE_PATH"] = str(node_modules)
    return out


def _installer_env(env_root: pathlib.Path, *, ecosystem: str = "", cache_root: pathlib.Path | None = None) -> Dict[str, str]:
    tmp_dir = env_root / "tmp"
    home_dir = env_root / "home"
    cache_dir = cache_root or env_root / "cache"
    for path in (tmp_dir, home_dir, cache_dir):
        work_domain.make_dirs(path)
    env = {key: os.environ[key] for key in _SAFE_ENV_KEYS if key in os.environ}
    env.update({
        "HOME": str(home_dir), "USERPROFILE": str(home_dir),
        "APPDATA": str(home_dir / "AppData" / "Roaming"),
        "LOCALAPPDATA": str(home_dir / "AppData" / "Local"),
        "TMPDIR": str(tmp_dir), "TMP": str(tmp_dir), "TEMP": str(tmp_dir),
        "PYTHONNOUSERSITE": "1", "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "PIP_CACHE_DIR": str(cache_dir / "pip"), "PIP_CONFIG_FILE": os.devnull,
        "npm_config_cache": str(cache_dir / "npm"), "npm_config_userconfig": str(env_root / "npmrc"),
        "CARGO_HOME": str(env_root / "cargo" / "home"), "CARGO_TARGET_DIR": str(env_root / "cargo" / "target"),
    })
    if ecosystem == "node" and not work_domain.is_work(env_root):  # a container resolves its own node
        # A `#!/usr/bin/env node` launcher (an npm script, npx) must resolve a
        # working runtime: the pin's prepared Node first where it governs, else
        # an emergency only; npm itself runs on it (``_npm_command``). node_runtime
        # owns that verdict, the byte-identical healthy case, and the disclosed
        # residuals; an absent npm is prepared by the same runtime manager below.
        from ouroboros.platform_layer import prepend_skill_node_emergency_path

        prepend_skill_node_emergency_path(env)
    return env


def _wait_for_reviewed_node(env_root: pathlib.Path) -> None:
    """Before an admitted node-family install runs (``npm install``, a declared step or check of the node ecosystem):
    where the reviewed Node pin governs this host, it runs only on the pin's Node, which ``_installer_env`` puts first
    on its PATH. Unprepared, the install waits: it asks for that Node once (single-flight) and fails with the reason,
    recorded like any install failure the next dependency pass retries, never on a PATH Node. A work domain resolves
    its own runtime; without a pin, or on a host the pin has no archive for, nothing changes."""
    if work_domain.is_work(env_root):
        return
    from ouroboros.node_runtime import NodeRuntimeUnavailable, pinned_node_wait
    from ouroboros.platform_layer import select_skill_node_runtime

    governs, planned = pinned_node_wait()
    selected, reason = select_skill_node_runtime() if governs else ("", "")
    if not governs or selected:
        return
    if planned:
        from ouroboros.server_boot import request_pinned_node

        request_pinned_node()
    raise NodeRuntimeUnavailable(f"no reviewed Node for this install: {reason}")


def _pipe_tail(pipe: Any, out: Dict[str, bytes], key: str, max_bytes: int) -> None:
    chunks: list[bytes] = []
    total = 0
    try:
        while True:
            data = pipe.read(4096)
            if not data:
                break
            chunks.append(bytes(data))
            total += len(data)
            while total > max_bytes and chunks:
                extra = total - max_bytes
                if len(chunks[0]) <= extra:
                    total -= len(chunks.pop(0))
                else:
                    chunks[0] = chunks[0][extra:]
                    total -= extra
                    break
    finally:
        try:
            pipe.close()
        except Exception:
            pass
        out[key] = b"".join(chunks)[-max_bytes:]


def _run(cmd: List[str], *, cwd: pathlib.Path, env: Dict[str, str], timeout_sec: int) -> Dict[str, Any]:
    from subprocess import Popen
    from ouroboros.platform_layer import merge_hidden_kwargs, subprocess_new_group_kwargs
    from ouroboros.process_containment import seconds_left
    from ouroboros.tools.shell import _kill_process_group
    from ouroboros.execution_domain import attached_launch
    from ouroboros.tools.shell_process import contained_popen, retire_tracked, tracked_start

    shown, launch = list(cmd), attached_launch(cmd, cwd, env)  # managed: the build runs in the pinned executor
    if launch is not None:
        cmd, env = launch.argv, launch.env
        launch.adopt()
    stderr_tail: Dict[str, bytes] = {}
    kwargs: Dict[str, Any] = {
        "cwd": str(cwd) if launch is None else None,
        "env": env,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.PIPE,
        "stdin": subprocess.DEVNULL,
    }
    kwargs.update(subprocess_new_group_kwargs())
    proc = None
    try:
        with tracked_start() as publish:  # published before the reader thread, the first step that can fail
            proc = contained_popen(Popen, cmd, **merge_hidden_kwargs(kwargs))  # noqa: S603 - argv template is controlled.
            publish(proc)
    except BaseException:
        if launch is not None and proc is None:
            launch.abandon()  # the CLI never started: nothing ran in the container
        raise
    stderr_thread, stop_by = None, None
    try:
        if getattr(proc, "stderr", None) is not None:
            reader = threading.Thread(
                target=_pipe_tail,
                args=(proc.stderr, stderr_tail, "stderr", _INSTALLER_STDERR_TAIL_BYTES),
                daemon=True,
            )
            reader.start()
            stderr_thread = reader
        proc.wait(timeout=timeout_sec)
    except BaseException:  # the deadline or a reader that could not start: never an untracked live child
        stop_by = time.monotonic() + 1  # same cleanup allowance even if the pipe reader never started
        _kill_process_group(proc, deadline=stop_by)
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=seconds_left(stop_by))  # the tree proof requires a root exit first
        raise
    finally:
        retire_tracked(proc, deadline=stop_by)  # a live or unknown tree stays named
        settled = launch is None or launch.settle()  # the CLI's end is not the build's: its group is confirmed ended
        if stderr_thread is not None:
            stderr_thread.join(timeout=1 if stop_by is None else seconds_left(stop_by))
    if not settled:  # its record stays for settlement; the build's outcome is unknown, never a success
        raise work_domain.WorkDomainUnsettled(f"the build {shown[:2]} ended (exit {proc.returncode}) without the "
                                              "container confirming its process group ended")
    result = {"cmd": shown[:2] + ["..."] if len(shown) > 2 else shown, "returncode": proc.returncode}
    stderr_text = stderr_tail.get("stderr", b"").decode("utf-8", errors="replace").strip()
    if stderr_text:
        result["stderr_tail"] = stderr_text
    return result


# pyproject.toml's pip floor (a test holds the two equal): the first pip whose CA bundle no longer has emSign ECC Root CA - G3.
_PIP_FLOOR = "26.2.2"
# A folder beside a venv this installer makes, from before ``venv`` runs until the service's pip is in it: a making or
# seed cut short resumes, any other venv keeps whatever pip it has (its command can be gone while ``python -m pip``
# works). Made with ``mkdir``, it never writes through a name already there; a link there is no mark.
_PIP_SEED_MARK = "python.pip_seed"


def _pip(env_root: pathlib.Path) -> List[str]:
    """pip for an environment's Python: a work container's own, else exactly the service's pip, the release its lock
    holds, which pip's own runner starts on another interpreter (``pip --python``). A service whose dependency sync
    failed can still have an older pip: it is not run, and the Python install fails until a sync brings the floor."""
    if work_domain.is_work(env_root):
        return ["-m", "pip"]
    from packaging.version import Version

    pip = importlib.metadata.distribution("pip")
    if Version(pip.version) < Version(_PIP_FLOOR):
        raise RuntimeError(f"Ouroboros's own pip is {pip.version}, older than {_PIP_FLOOR}, so it downloaded no Python "
                           "package; retry after an Update or a restart syncs Ouroboros's dependencies")
    return [str(pip.locate_file("pip/__pip-runner__.py"))]


def _seed_pip(bin_dir: pathlib.Path, env_root: pathlib.Path, timeout_sec: int) -> None:
    """``ensurepip`` for an environment this installer makes, with the service's pip, not the interpreter's own
    older copy. Nothing is downloaded: the installed files of that pip become its wheel again, and an ordinary install
    writes its metadata and commands and touches no other package. Below 3.12 an environment that has no setuptools
    gets the interpreter's too, as from ``ensurepip``."""
    from ouroboros.extension_isolated_deps import _isolated_python_site_dirs

    runner = _pip(env_root)  # the floor, before any of its files is read
    pip, site = importlib.metadata.distribution("pip"), [str(path) for path in _isolated_python_site_dirs(env_root.parent)]
    here = {name: next(iter(importlib.metadata.distributions(name=name, path=site)), None) for name in ("pip", "setuptools")}
    info = f"pip-{pip.version}.dist-info"
    marks = {f"{info}/{name}" for name in ("INSTALLER", "REQUESTED", "direct_url.json")}  # of the service's own install
    files = [file for file in pip.files or () if file.parts[0] in {"pip", info} and file.hash and str(file) not in marks]
    if not files:
        raise RuntimeError("the service's pip has no record of its files, so the python environment gets no pip")
    with tempfile.TemporaryDirectory(prefix="ouroboros-pip-") as wheels:
        with zipfile.ZipFile(os.path.join(wheels, f"pip-{pip.version}-py3-none-any.whl"), "w") as wheel:
            for file in files:
                wheel.writestr(str(file), file.read_binary())
            rows = [f"{file},{file.hash.mode}={file.hash.value},{file.size}\n" for file in files]
            wheel.writestr(f"{info}/RECORD", "".join([*rows, f"{info}/RECORD,,\n"]))
        # A pip that an interrupted seed left without its RECORD cannot be uninstalled, only written over.
        seed = ["--force-reinstall" if here["pip"] and here["pip"].read_text("RECORD") else "--ignore-installed",
                "--find-links", wheels, f"pip=={pip.version}"]
        if sys.version_info < (3, 12) and not here["setuptools"]:
            bundled = os.path.join(sysconfig.get_path("stdlib"), "ensurepip", "_bundled")
            seed += ["--find-links", sysconfig.get_config_var("WHEEL_PKG_DIR") or bundled, "setuptools"]
        python_bin = bin_dir / ("python.exe" if os.name == "nt" else "python")
        result = _run([str(python_bin), *runner, "install", "--no-index", *seed], cwd=env_root,
                      env=_installer_env(env_root, ecosystem="python"), timeout_sec=timeout_sec)
    if result["returncode"] != 0:
        detail = result.get("stderr_tail") or ""
        raise RuntimeError("pip for the python environment failed" + (f": {detail}" if detail else ""))


def _ensure_python_env(env_root: pathlib.Path, timeout_sec: int) -> pathlib.Path:
    venv_dir = env_root / "python"
    own = not work_domain.is_work(env_root)  # a work container's Python and pip are its image's
    mark = env_root / _PIP_SEED_MARK
    begun = own and mark.is_dir() and not mark.is_symlink()  # this installer's own making, cut short
    binding = python_env_binding(env_root.parent)
    if binding == "unreadable" and not begun:  # a failed read is no other Python: its packages stay
        raise RuntimeError(f"python environment {venv_dir} has no readable pyvenv.cfg; remove it to rebuild")
    if binding == "moved":
        rebind_python_env(env_root.parent, timeout_sec)
    rebuild = binding == "other_python"  # its packages cannot load here; the reviewed specs reinstall below
    create = rebuild or binding == "unreadable" or not work_domain.exists(venv_dir)
    if own and (create or begun):
        # Invalidate the sibling fingerprint before changing the venv: a new pyvenv.cfg and seeded pip
        # can both exist before the installer publishes the new package receipt. Keep deps.json as evidence.
        (env_root / FINGERPRINT_FILENAME).unlink(missing_ok=True)
    if rebuild:
        work_domain.remove_tree(venv_dir)
    if create:
        if own and not begun:
            mark.mkdir(parents=True)
            begun = True
        result = _run([_interpreter(env_root), "-m", "venv", *(["--without-pip"] if own else []), str(venv_dir)],
                      cwd=env_root, env=_installer_env(env_root, ecosystem="python"), timeout_sec=timeout_sec)
        if result["returncode"] != 0:
            detail = result.get("stderr_tail") or ""
            raise RuntimeError("python venv creation failed" + (f": {detail}" if detail else ""))
    bin_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    if begun:  # made just now, or its making was cut short
        _seed_pip(bin_dir, env_root, timeout_sec)
        mark.rmdir()
    return bin_dir


def _install_python_packages(packages: List[str], env_root: pathlib.Path, timeout_sec: int, *,
                             allow_source_build: bool = False, cache_root: pathlib.Path | None = None, review_check: Any = None) -> List[Dict[str, Any]]:
    if not packages:
        return []
    bin_dir = _ensure_python_env(env_root, timeout_sec)
    python_bin = bin_dir / ("python.exe" if os.name == "nt" else "python")
    if review_check is not None:
        review_check()
    flags = [] if allow_source_build else ["--only-binary=:all:"]
    result = _run([str(python_bin), *_pip(env_root), "install", *flags, *packages], cwd=env_root,
                  env=_installer_env(env_root, ecosystem="python", cache_root=cache_root), timeout_sec=timeout_sec)
    if result["returncode"] != 0:
        detail = result.get("stderr_tail") or ""
        raise RuntimeError("pip install failed" + (f": {detail}" if detail else ""))
    return [result]


def _npm_command(launcher: str, env_root: pathlib.Path) -> List[str]:
    """An installer's npm command for the resolved ``launcher``: on the pin's Node where it governs this host
    (``node_runtime.reviewed_npm_command``), as is in a work domain, whose container resolves its own."""
    if work_domain.is_work(env_root):
        return [launcher]
    from ouroboros.node_runtime import reviewed_npm_command

    return reviewed_npm_command(launcher)


def _install_node_package(package: str, env_root: pathlib.Path, timeout_sec: int, *,
                          allow_install_scripts: bool = False, cache_root: pathlib.Path | None = None, review_check: Any = None) -> List[Dict[str, Any]]:
    from ouroboros.platform_layer import bootstrap_process_path

    # A GUI-launched macOS process starts with a truncated PATH; enrich it the
    # same way the process tools do BEFORE deciding npm is absent (T13).
    bootstrap_process_path()
    npm = "npm" if work_domain.is_work(env_root) else shutil.which("npm")  # a container resolves its own npm
    node_root = env_root / "node"
    work_domain.make_dirs(node_root)
    name = package.rsplit("@", 1)[0] if "@" in package[1:] else package
    package_manifest = node_root / "node_modules" / name / "package.json"
    previous_version = (_json(package_manifest) or {}).get("version")
    if review_check is not None:
        review_check()
    managed_node = None
    if not npm:
        # The existing manager prepares the reviewed Node/npm closure, never starting the daemon.
        from ouroboros.claudexor_runtime import get_runtime_manager

        try:
            manager = get_runtime_manager()
            managed_node = pathlib.Path(manager.ensure_cli_command()[0])
            npm_cli = manager._managed_npm_cli(managed_node)
            if not npm_cli.is_file():
                raise RuntimeError("prepared npm CLI is missing")
        except RuntimeError as exc:
            raise RuntimeError(f"npm is not available on PATH; managed Node/npm preparation failed: {exc}") from exc
        npm_command = [str(managed_node), str(npm_cli)]
    else:
        _wait_for_reviewed_node(env_root)
        npm_command = _npm_command(npm, env_root)
    env = _installer_env(env_root, ecosystem="node", cache_root=cache_root)  # after preparation: the pin's Node first
    if managed_node is not None:
        current_path = env.get("PATH", "")
        env["PATH"] = os.pathsep.join([str(managed_node.parent), current_path]) if current_path else str(managed_node.parent)
    env["npm_config_prefix"] = str(node_root)
    flags = [] if allow_install_scripts else ["--ignore-scripts"]
    result = _run([*npm_command, "install", *flags, "--prefix", str(node_root), package], cwd=env_root, env=env,
                  timeout_sec=timeout_sec)
    if result["returncode"] != 0:
        detail = result.get("stderr_tail") or ""
        raise RuntimeError(f"npm install {package!r} failed" + (f": {detail}" if detail else ""))
    results = [result]
    if allow_install_scripts and previous_version and previous_version == (_json(package_manifest) or {}).get("version"):
        # An already installed version can have skipped postinstall earlier.
        # npm install calls that version up-to-date; rebuild only the explicitly
        # authorized package, never every package sharing this environment.
        if review_check is not None:
            review_check()
        rebuilt = _run([*npm_command, "rebuild", "--prefix", str(node_root), package], cwd=env_root, env=env,
                       timeout_sec=timeout_sec)
        results.append(rebuilt)
        if rebuilt["returncode"] != 0:
            raise RuntimeError(f"npm rebuild {package!r} failed: {rebuilt.get('stderr_tail', '')}")
    skill_node_modules = env_root.parent / "node_modules"
    target_node_modules = node_root / "node_modules"
    if work_domain.exists(target_node_modules) and not work_domain.lexists(skill_node_modules):
        try:
            if work_domain.is_work(skill_node_modules):  # a relative link, placed as the work domain
                work_domain.make_symlink(skill_node_modules, f"{env_root.name}/node/node_modules")
            else:
                skill_node_modules.symlink_to(target_node_modules, target_is_directory=True)
        except OSError:
            # Some Windows configurations disallow symlinks. PATH + NODE_PATH
            # still cover CommonJS and CLI binaries; ESM import users will see
            # a normal module-resolution error instead of a privileged fallback.
            pass
    return results


def _install_target(env_root: pathlib.Path, relative: str, *, allow_root: bool = False) -> pathlib.Path:
    target = env_root / relative_install_path(relative, allow_root=allow_root)
    if not work_domain.settle(target).is_relative_to(work_domain.settle(env_root)):
        raise ValueError(f"install path escapes its environment: {relative!r}")
    return target


def _output_facts(env_root: pathlib.Path, relative: str) -> Dict[str, Any]:
    path = _install_target(env_root, relative)
    if work_domain.is_work(path):  # measured through the confined intake, its stamp its own metadata
        if work_domain.kind(path) != "file":
            raise RuntimeError(f"declared install output is missing: {relative}")
        measured, info = work_domain.measure(path, strict=True), work_domain.lstat(path)
        return {"path": relative, "sha256": measured["sha256"], "size_bytes": measured["size"],
                "mtime_ns": info.st_mtime_ns, "inode": info.st_ino, "device": info.st_dev}
    if not path.is_file():
        raise RuntimeError(f"declared install output is missing: {relative}")
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    stat = path.stat()
    return {"path": relative, "sha256": digest.hexdigest(), "size_bytes": stat.st_size,
            "mtime_ns": stat.st_mtime_ns, "inode": stat.st_ino, "device": stat.st_dev}


def _install_download(spec: Dict[str, Any], env_root: pathlib.Path, cache_root: pathlib.Path,
                      timeout_sec: int) -> Dict[str, Any]:
    def verify(path):
        return verify_exact_file(path, size_bytes=spec["size_bytes"], sha256=spec["sha256"],
                                 code_prefix="skill_resource", label="skill resource")
    # A work environment's caches are the work's: the service fetches into its own temporary instead.
    cache = (pathlib.Path(tempfile.mkdtemp(prefix="ouroboros-skill-resource-")) if work_domain.is_work(cache_root)
             else cache_root) / "resources" / spec["sha256"]
    source = fetch_exact_file(url=spec["url"], destination=cache, verify=verify,
                              size_bytes=spec["size_bytes"], overflow_code="skill_resource_size_mismatch",
                              failure_code="skill_resource_download_failed", label="skill resource",
                              timeout_sec=timeout_sec)
    target = _install_target(env_root, spec["target"])
    if work_domain.is_work(target):  # the service's verified file streams into the work, then is checked there
        try:
            work_domain.write_file(target, source, mode=0o644)
            landed = work_domain.measure(target, strict=True)
        finally:
            shutil.rmtree(cache.parents[1], ignore_errors=True)  # this install's own temporary download
        if (landed["size"], landed["sha256"]) != (spec["size_bytes"], spec["sha256"]):
            raise RuntimeError(f"skill resource changed while it was installed: {spec['target']}")
        return {"url": spec["url"], "sha256": spec["sha256"], "size_bytes": spec["size_bytes"],
                "target": spec["target"], "version": str(spec.get("version") or ""), "downloaded": True}
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{uuid.uuid4().hex}.installing")
    try:
        shutil.copyfile(source, temporary)
        verify(temporary)
        replace_atomic(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return {"url": spec["url"], "sha256": spec["sha256"], "size_bytes": spec["size_bytes"],
            "target": spec["target"], "version": str(spec.get("version") or ""), "downloaded": True}


def _install_actions(spec: Dict[str, Any], env_root: pathlib.Path, cache_root: pathlib.Path,
                     timeout_sec: int, logs: List[Dict[str, Any]], review_check: Any = None) -> Dict[str, Any]:
    expected = list(spec.get("outputs") or [])
    if spec["kind"] == "download" and spec["target"] not in expected:
        expected.append(spec["target"])
    steps, check = spec.get("steps") or [], spec.get("check")
    if not steps and check is None and not spec.get("bins"):
        return {"outputs": [_output_facts(env_root, p) for p in expected], "executable_ready": None}
    commands = [step["argv"][0] for step in [*steps, *([check] if check is not None else [])]]
    ecosystem = "node" if spec["kind"] in {"node", "npm"} or any(cmd in {"node", "npm"} for cmd in commands) else ""
    if ecosystem == "node" and (steps or check is not None):  # reviewed first: only an admitted step asks for Node
        if review_check is not None:
            review_check()
        _wait_for_reviewed_node(env_root)
    base_env = _installer_env(env_root, ecosystem=ecosystem, cache_root=cache_root)
    for index, step in enumerate(steps):
        env = augment_env_for_skill_deps(base_env, env_root.parent)
        if review_check is not None:
            review_check()
        result = _run_install_step(step, env_root, env, timeout_sec)
        logs.append({"kind": "build", "step": index, **result})
        if result["returncode"] != 0:
            raise RuntimeError(f"install step {index} failed: {result.get('stderr_tail', '')}")
    env = augment_env_for_skill_deps(base_env, env_root.parent)
    missing = [name for name in spec.get("bins") or [] if not _which(name, env, env_root)]
    if missing:
        raise RuntimeError(f"declared install binaries are unavailable: {missing}")
    if check is not None:
        if review_check is not None:
            review_check()
        result = _run_install_step(check, env_root, env, timeout_sec)
        logs.append({"kind": "readiness_check", **result})
        if result["returncode"] != 0:
            raise RuntimeError(f"executable readiness check failed: {result.get('stderr_tail', '')}")
    outputs = [_output_facts(env_root, relative) for relative in expected]
    return {"outputs": outputs, "executable_ready": True if check is not None else None}


def _run_install_step(step: Dict[str, Any], env_root: pathlib.Path, env: Dict[str, str], timeout_sec: int) -> Dict[str, Any]:
    cwd = _install_target(env_root, step.get("cwd", "."), allow_root=True)
    cmd = list(step["argv"])
    if work_domain.is_work(env_root):  # the container resolves a name on its PATH (the build's additions first)
        if "/" in cmd[0] and not cmd[0].startswith("/"):
            cmd[0] = str(work_domain.settle(cwd / cmd[0]))
        elif cmd[0] in {"python", "python3"}:
            cmd[0] = str(python_runtime_binary(env_root.parent) or _interpreter(env_root))
        return _run(cmd, cwd=cwd, env=env, timeout_sec=timeout_sec)
    # Resolve through the dependency PATH on Windows as well as POSIX. All
    # remaining arguments stay literal; no shell expansion or build language.
    if not pathlib.Path(cmd[0]).is_absolute():
        venv_python = python_runtime_binary(env_root.parent) if cmd[0] in {"python", "python3"} else None
        if venv_python is not None:  # the environment's own; a Windows venv has python.exe, seldom python3.exe
            selected = str(venv_python)
        elif "/" in cmd[0] or "\\" in cmd[0]:
            selected = str((cwd / cmd[0]).resolve())
        else:
            selected = shutil.which(cmd[0], path=env.get("PATH", ""))
            if not selected and cmd[0] in {"python", "python3"}:
                selected = sys.executable  # Same embedded-Python fallback as skill_exec; a bare pip has none.
        if cmd[0] == "npm":  # a bare npm step runs on the pin's Node, as the installer's npm does
            cmd = [*_npm_command(selected or "npm", env_root), *cmd[1:]]
        elif selected:
            cmd[0] = selected
    return _run(cmd, cwd=cwd, env=env, timeout_sec=timeout_sec)


def _resolved_packages(env_root: pathlib.Path) -> List[Dict[str, Any]]:
    from ouroboros.extension_isolated_deps import _isolated_python_site_dirs

    if work_domain.is_work(env_root):  # the work environment's metadata is the work's to read: not recorded here
        return []
    resolved = []
    for dist in importlib.metadata.distributions(path=[str(p) for p in _isolated_python_site_dirs(env_root.parent)]):
        row = {"kind": "python", "name": str(dist.metadata.get("Name") or ""), "version": dist.version}
        for filename, key in (("RECORD", "record_sha256"), ("METADATA", "metadata_sha256")):
            content = dist.read_text(filename)
            if content is not None:
                row[key] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        direct = dist.read_text("direct_url.json")
        if direct:
            row["direct_url"] = json.loads(direct)
        resolved.append(row)
    lock = read_json_dict(env_root / "node" / "package-lock.json") or {}
    for path, package in (lock.get("packages") or {}).items():
        if path and isinstance(package, dict):
            resolved.append({"kind": "npm", "path": path, **{key: package[key] for key in ("version", "resolved", "integrity") if key in package}})
    return resolved


def _reviewed_install_binding(drive_root: pathlib.Path, skill_name: str, skill_dir: pathlib.Path,
                              specs: List[Dict[str, Any]], expected_hash: str = "") -> str:
    """Revalidate new executable declarations through the existing review owner."""
    from ouroboros.skill_dependencies import payload_declared_install_specs
    from ouroboros.skill_loader import load_skill

    loaded = load_skill(skill_dir, drive_root)
    if loaded is None or loaded.load_error or loaded.name != skill_name:
        raise RuntimeError("reviewed install payload cannot be resolved")
    if not loaded.review.gate_for(loaded.content_hash)["executable_review"]:
        raise RuntimeError("install declarations require a fresh executable skill review")
    if expected_hash and loaded.content_hash != expected_hash:
        raise RuntimeError("skill changed during dependency installation; re-review before retrying")
    if install_specs_hash(payload_declared_install_specs(loaded)) != install_specs_hash(specs):
        raise RuntimeError("install specs differ from the hash-covered reviewed declaration")
    return loaded.content_hash


def spec_applies_here(spec: Dict[str, Any]) -> bool:
    """An install spec applies on this host unless its ``platforms`` names neither ``sys.platform`` nor
    ``<sys.platform>-<machine>``; the installer records an inapplicable one as ``not_applicable``."""
    platforms = spec.get("platforms") or []
    return not platforms or bool({sys.platform, f"{sys.platform}-{platform.machine().lower()}"}.intersection(platforms))


def install_isolated_dependencies(
    drive_root: pathlib.Path,
    skill_name: str,
    skill_dir: pathlib.Path,
    specs: List[Dict[str, Any]],
    *,
    timeout_sec: int = _DEFAULT_TIMEOUT_SEC,
    review_dir: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Install declared specs through existing process and dependency owners.

    `installed` records package/resource delivery; executable_ready is unknown
    unless the author declared a successful concrete check. Old package specs
    retain their wheel-only/ignore-scripts behavior without a new probe gate.
    """
    extended = any(spec.get("kind") == "download" or spec.get("steps") or spec.get("check") is not None
                   or spec.get("allow_source_build") is True or spec.get("allow_install_scripts") is True for spec in specs)
    reviewed = review_dir or skill_dir  # the installed folder the review owner binds, whatever folder is built
    reviewed_hash = _reviewed_install_binding(drive_root, skill_name, reviewed, specs) if extended else ""
    review_check = (lambda: _reviewed_install_binding(drive_root, skill_name, reviewed, specs, reviewed_hash)) if extended else None
    env_root = isolated_env_dir(skill_dir)
    work_domain.make_dirs(env_root)
    if work_domain.is_work(env_root):  # a work build keeps its caches in the skill's work state folder
        from ouroboros.execution_domain import skill_state_dir as work_state_dir

        cache_root = work_state_dir(drive_root, skill_name) / "dependency_cache"
    else:
        cache_root = skill_state_dir(drive_root, skill_name) / "dependency_cache"
    installed: List[Dict[str, Any]] = []
    logs: List[Dict[str, Any]] = []
    pending_python: List[Dict[str, Any]] = []
    failure: Dict[str, Any] = {}
    resolved: List[Dict[str, Any]] = []

    def finish(spec: Dict[str, Any], **facts: Any) -> None:
        row = {"kind": spec["kind"], "package": spec.get("package", ""), "bins": list(spec.get("bins") or []),
               "installed": True, "executable_ready": False if spec.get("check") is not None else None, **facts}
        installed.append(row)
        row.update(_install_actions(spec, env_root, cache_root, timeout_sec, logs, review_check))

    def flush_python() -> None:
        if not pending_python:
            return
        logs.extend(_install_python_packages([s["package"] for s in pending_python], env_root, timeout_sec,
                    allow_source_build=pending_python[0].get("allow_source_build") is True, cache_root=cache_root, review_check=review_check))
        for spec in pending_python:
            finish(spec)
        pending_python.clear()

    try:
        for spec in specs:
            if not spec_applies_here(spec):
                installed.append({"kind": spec["kind"], "package": spec.get("package", ""), "installed": False,
                                  "status": "not_applicable", "platforms": spec.get("platforms") or []})
                continue
            kind = str(spec.get("kind") or "").lower()
            if kind in {"pip", "pipx", "uv"}:
                if pending_python and (pending_python[0].get("allow_source_build") is True) != (spec.get("allow_source_build") is True):
                    flush_python()
                pending_python.append(spec)
                # An explicit step/check may depend on this package and precede
                # later resources; plain consecutive pip specs remain batched.
                if spec.get("steps") or spec.get("check"):
                    flush_python()
                continue
            flush_python()
            if kind in {"node", "npm"}:
                logs.extend(_install_node_package(str(spec["package"]), env_root, timeout_sec,
                            allow_install_scripts=spec.get("allow_install_scripts") is True, cache_root=cache_root, review_check=review_check))
                finish(spec)
            elif kind == "download":
                finish(spec, **_install_download(spec, env_root, cache_root, timeout_sec))
            else:
                raise RuntimeError(f"unsupported isolated install kind: {kind}")
        flush_python()
        if review_check is not None:
            review_check()
    except Exception as exc:
        failure = {"error": f"{type(exc).__name__}: {exc}"}
    try:
        resolved = _resolved_packages(env_root)
    except Exception as exc:
        logs.append({"kind": "dependency_metadata_error", "error": f"{type(exc).__name__}: {exc}"})
    checked = [row["executable_ready"] for row in installed if row.get("executable_ready") is not None]
    fingerprint = {
        "schema_version": 1, "installed_at": utc_now_iso(), "skill": skill_name,
        "env_dir": ENV_DIRNAME, "specs_hash": install_specs_hash(specs), "reviewed_content_hash": reviewed_hash,
        "installed": installed, "resolved_packages": resolved, "logs": logs[-10:],
        "executable_ready": bool(checked) and all(checked) and not failure if checked else None,
        "status": "failed" if failure else "installed", "error": failure.get("error", ""),
    }
    if work_domain.is_work(env_root):  # the environment's own corroboration, written there; the record stays here
        fingerprint["work_dir"] = str(skill_dir)
        work_domain.write_text(env_root / FINGERPRINT_FILENAME, json.dumps(fingerprint, indent=2) + "\n")
    else:
        atomic_write_json(env_root / FINGERPRINT_FILENAME, fingerprint, trailing_newline=True)
    atomic_write_json(skill_state_dir(drive_root, skill_name) / DEPS_STATE_FILENAME, fingerprint, trailing_newline=True)
    if failure:
        raise RuntimeError(failure["error"])
    return fingerprint


def read_deps_state(
    drive_root: pathlib.Path,
    skill_name: str,
    skill_dir: pathlib.Path | None = None,
) -> Dict[str, Any]:
    """Return persisted deps.json, optionally verified against the live env.

    Non-creating: a missing state dir reads like a missing file ({})."""
    try:
        path = skill_state_dir_path(drive_root, skill_name) / DEPS_STATE_FILENAME
        state = read_json_dict(path) or {}
    except Exception:
        return {}
    if skill_dir is None:
        return state
    fingerprint = _json(isolated_env_dir(skill_dir) / FINGERPRINT_FILENAME) or {}
    if str(state.get("status") or "") != "installed":
        # The payload-resident fingerprint.json is AGENT-WRITABLE (it lives in
        # the skill dir): it may only ever corroborate a durable deps.json
        # record, never substitute for one. A skill shipping a forged
        # "installed" fingerprint without the runtime-side install record
        # stays non-executable.
        if str(fingerprint.get("status") or "") == "installed":
            state_hash = str(state.get("specs_hash") or "")
            fingerprint_hash = str(fingerprint.get("specs_hash") or "")
            if state_hash and state_hash == fingerprint_hash:
                return _on_this_python(fingerprint, skill_dir)
        return state
    state_hash = str(state.get("specs_hash") or "")
    fingerprint_hash = str(fingerprint.get("specs_hash") or "")
    if str(fingerprint.get("status") or "") != "installed":
        return {**state, "status": "missing", "error": "isolated environment fingerprint is missing"}
    if fingerprint_hash != state_hash:
        return {**state, "status": "stale", "error": "isolated environment fingerprint is stale"}
    records = state.get("installed") or []
    if not isinstance(records, list):
        return {**state, "status": "stale", "error": "installed output records are malformed"}
    for installed in records:
        if not isinstance(installed, dict) or not isinstance(installed.get("outputs", []), list):
            return {**state, "status": "stale", "error": "installed output records are malformed"}
        for output in installed.get("outputs") or []:
            try:
                path = _install_target(isolated_env_dir(skill_dir), output["path"])
                stat = work_domain.lstat(path) if work_domain.is_work(path) else path.stat()
                stamp = (stat.st_size, stat.st_mtime_ns, stat.st_ino, stat.st_dev)
                recorded = tuple(output.get(key) for key in ("size_bytes", "mtime_ns", "inode", "device"))
                if stamp != recorded and work_domain.is_work(path):  # a changed stamp: the bytes decide
                    if work_domain.measure(path, strict=True) != {"size": output["size_bytes"], "sha256": output["sha256"]}:
                        raise RuntimeError(f"installed output changed: {output['path']}")
                elif stamp != recorded:
                    # Preserve fast unchanged reads for large resources. A changed
                    # stat needs byte verification, never a guessed digest match.
                    verify_exact_file(path, size_bytes=output["size_bytes"], sha256=output["sha256"],
                                      code_prefix="skill_output", label="installed output")
            except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                return {**state, "status": "stale", "error": f"installed output unavailable: {exc}"}
    return _on_this_python(state, skill_dir)


def _on_this_python(state: Dict[str, Any], skill_dir: pathlib.Path) -> Dict[str, Any]:
    """``state``, or ``stale`` with its ``python_env`` binding when the Python packages it records
    live in an environment that does not run on this interpreter (``ensure_skill_dependencies`` repairs)."""
    rows = state.get("installed")
    if not (isinstance(rows, list) and any(isinstance(row, dict) and row.get("installed") is True
                                           and row.get("kind") in {"pip", "pipx", "uv"} for row in rows)):
        return state
    binding = python_env_binding(skill_dir)
    if binding == "current":
        return state
    return {**state, "status": "stale", "python_env": binding,
            "error": f"isolated Python environment does not run on this host's Python ({binding})"}
