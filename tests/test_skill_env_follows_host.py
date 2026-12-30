"""A skill's Python environment follows the app that runs it (``marketplace/isolated_deps.py``).

A skill venv names its base interpreter (``pyvenv.cfg`` ``home`` and, on POSIX, an absolute
interpreter link). After the app moves, remounts or is re-extracted that base is gone: the
reader says ``stale`` with the binding, the dependency owner re-points the same major.minor
without pip, and rebuilds through the installer only for another readable major.minor.
Real venvs on ``sys.executable`` in tmp, no network.
"""
from __future__ import annotations

import importlib.metadata
import os
import re
import shutil
import subprocess
import sys
import zipfile
from types import SimpleNamespace

import pytest

from ouroboros.marketplace import isolated_deps
from ouroboros.marketplace.install_specs import install_specs_hash
from ouroboros.skill_dependencies import ensure_skill_dependencies, skill_deps_not_ready
from ouroboros.skill_loader import skill_state_dir
from ouroboros.tools.skill_exec import _skill_deps_exec_block
from ouroboros.utils import atomic_write_json

SPECS = [{"kind": "pip", "package": "sentinel-pkg"}]
WINDOWS = os.name == "nt"
SITE = ("Lib/site-packages" if WINDOWS else "lib/python{}.{}/site-packages".format(*sys.version_info[:2]))


class _Admitted:
    def gate_for(self, _content_hash):
        return {"executable_review": True}


@pytest.fixture
def skill(tmp_path):
    """A reviewed skill whose installed pip package lives in a real venv made by this interpreter."""
    skill_dir, drive = tmp_path / "skill", tmp_path / "data"
    venv = skill_dir / ".ouroboros_env" / "python"
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True,
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    (venv / SITE / "sentinel_pkg.py").write_text("VALUE = 29\n", encoding="utf-8")
    bin_dir = venv / ("Scripts" if WINDOWS else "bin")
    if not WINDOWS:  # what pip writes for a console script: the venv's own python in the shebang
        (bin_dir / "sentinel").write_text(f"#!{bin_dir / 'python'}\nimport sentinel_pkg\nprint(sentinel_pkg.VALUE)\n",
                                          encoding="utf-8")
        (bin_dir / "sentinel").chmod(0o755)
    (skill_dir / ".ouroboroshub.json").write_text('{"install_specs": {"auto": [{"kind": "pip", "package": "sentinel-pkg"}]}}',
                                                  encoding="utf-8")
    record = {"status": "installed", "specs_hash": install_specs_hash(SPECS),
              "installed": [{"kind": "pip", "package": "sentinel-pkg", "installed": True, "outputs": []}]}
    atomic_write_json(skill_dir / ".ouroboros_env" / "fingerprint.json", record)
    atomic_write_json(skill_state_dir(drive, "demo") / "deps.json", record)
    loaded = SimpleNamespace(name="demo", skill_dir=skill_dir, source="local", content_hash="h",
                             review=_Admitted(), manifest=SimpleNamespace(raw_extra={}))
    return SimpleNamespace(drive=drive, loaded=loaded, venv=venv, bin=bin_dir, gone=tmp_path / "Old.app" / "bin")


def _set_home(cfg, home):
    """Rewrite ``pyvenv.cfg``'s ``home``; the replacement is a function because a string one reads
    the ``\\o`` of a Windows path as a regex escape."""
    cfg.write_text(re.sub(r"(?m)^home = .*$", lambda _match: f"home = {home}", cfg.read_text(encoding="utf-8")),
                   encoding="utf-8")


def _move_host(skill, *, copied=False):
    """The app that made the venv is gone: its ``home`` and (POSIX) its interpreter entry name a dead path."""
    _set_home(skill.venv / "pyvenv.cfg", skill.gone)
    if WINDOWS:
        return
    for name in ("python", "python3", "python{}.{}".format(*sys.version_info[:2])):
        (skill.bin / name).unlink(missing_ok=True)
    if copied:  # a rollback snapshot's shape: a copied interpreter file, siblings linked to it
        (skill.bin / "python3").write_bytes(b"\x00copied interpreter of the old app\x00")
    else:
        (skill.bin / "python3").symlink_to(skill.gone / "python3")
    (skill.bin / "python").symlink_to("python3")


def _imports(skill) -> str:
    python = skill.bin / ("python.exe" if WINDOWS else "python")
    done = subprocess.run([str(python), "-c", "import sentinel_pkg; print(sentinel_pkg.VALUE)"],
                          capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    return done.stdout.strip()


def _state(skill):
    return isolated_deps.read_deps_state(skill.drive, "demo", skill.loaded.skill_dir)


@pytest.mark.parametrize("copied", [False, True], ids=["dangling-link", "copied-binary"])
def test_a_moved_env_reads_stale_and_its_owner_repoints_it_without_pip(skill, monkeypatch, copied):
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "current"
    assert _state(skill)["status"] == "installed" and _imports(skill) == "29"
    _move_host(skill, copied=copied)
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "moved"
    stale = _state(skill)
    assert (stale["status"], stale["python_env"]) == ("stale", "moved"), "the old reader said installed"
    assert skill_deps_not_ready(skill.drive, skill.loaded) == ("stale", "status"), "the startup pass picks it up"
    assert "SKILL_EXEC_BLOCKED" in _skill_deps_exec_block(skill.drive, skill.loaded), "never PATH python without its packages"
    assert isolated_deps.read_deps_state(skill.drive, "demo")["status"] == "installed", "the reader wrote nothing"

    def no_reinstall(*_args, **_kwargs):
        raise AssertionError("a moved env keeps its packages: no pip, no network")

    monkeypatch.setattr(isolated_deps, "install_isolated_dependencies", no_reinstall)
    assert ensure_skill_dependencies(skill.drive, skill.loaded) == ("installed", "")
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "current"
    assert _state(skill)["status"] == "installed" and _imports(skill) == "29"
    assert _skill_deps_exec_block(skill.drive, skill.loaded) == ""
    if not WINDOWS:
        assert (skill.bin / "python3").is_symlink(), "the old entry went first: venv --upgrade keeps an existing one"
        console = subprocess.run([str(skill.bin / "sentinel")], capture_output=True, text=True,
                                 env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
        assert console.stdout.strip() == "29", "a console script names the venv's own python, which works again"

    def no_subprocess(*_args, **_kwargs):
        raise AssertionError("a current env needs no repair")

    monkeypatch.setattr(isolated_deps, "_run", no_subprocess)
    assert ensure_skill_dependencies(skill.drive, skill.loaded) == ("installed", "")


def test_another_minor_is_rebuilt_by_the_installer_and_an_unreadable_cfg_is_kept(skill, monkeypatch):
    real_run, pip = isolated_deps._run, []

    def run(cmd, **kwargs):
        if SPECS[0]["package"] in cmd:  # the one download; the environment and its pip are made for real
            pip.append(cmd)
            return {"cmd": cmd[:2], "returncode": 0}
        return real_run(cmd, **kwargs)

    monkeypatch.setattr(isolated_deps, "_run", run)
    cfg = skill.venv / "pyvenv.cfg"
    text = cfg.read_text(encoding="utf-8")
    cfg.unlink()
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "unreadable"
    assert _state(skill)["python_env"] == "unreadable"
    status, detail = ensure_skill_dependencies(skill.drive, skill.loaded)
    assert status == "failed" and "no readable pyvenv.cfg" in detail and not pip
    assert (skill.venv / SITE / "sentinel_pkg.py").exists(), "a failed read deletes nothing"

    cfg.write_text(re.sub(r"(?m)^version = .*$", "version = 3.1.0", text), encoding="utf-8")
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "other_python"
    assert ensure_skill_dependencies(skill.drive, skill.loaded) == ("installed", "")
    assert len(pip) == 1 and not (skill.venv / SITE / "sentinel_pkg.py").exists(), "rebuilt, then reinstalled once"
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "current"
    assert ensure_skill_dependencies(skill.drive, skill.loaded) == ("installed", "") and len(pip) == 1


@pytest.mark.parametrize(("binding", "cut"), [("absent", "venv"), ("other_python", "venv"), ("other_python", "packages")])
def test_an_interrupted_host_venv_never_reuses_installed_receipts(skill, tmp_path, monkeypatch, binding, cut):
    """The new Python can run before its reviewed packages have been installed."""
    assert _state(skill)["status"] == "installed" and _imports(skill) == "29"
    if binding == "absent":
        shutil.rmtree(skill.venv)  # only the venv was lost; both receipts survive
    else:
        cfg = skill.venv / "pyvenv.cfg"
        cfg.write_text(re.sub(r"(?m)^version = .*$", "version = 3.1.0", cfg.read_text(encoding="utf-8")), encoding="utf-8")
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == binding
    wheel = tmp_path / "sentinel_pkg-1.0-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr("sentinel_pkg.py", "VALUE = 29\n")
        archive.writestr("sentinel_pkg-1.0.dist-info/METADATA", "Metadata-Version: 2.1\nName: sentinel-pkg\nVersion: 1.0\n")
        archive.writestr("sentinel_pkg-1.0.dist-info/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr("sentinel_pkg-1.0.dist-info/RECORD", "")

    class Interrupted(BaseException):  # hard stop: neither installer error handler gets to publish a receipt
        pass

    real_run, package_installs = isolated_deps._run, []
    interrupted = False

    def run(cmd, **kwargs):
        nonlocal interrupted
        if cmd[-1] == SPECS[0]["package"]:
            if cut == "packages" and not interrupted:
                interrupted = True
                raise Interrupted
            package_installs.append(cmd)
            return real_run([*cmd[:-1], "--no-index", "--no-deps", str(wheel)], **kwargs)
        result = real_run(cmd, **kwargs)
        if cut == "venv" and cmd[1:3] == ["-m", "venv"] and not interrupted:
            assert result["returncode"] == 0, result
            interrupted = True
            raise Interrupted
        return result

    monkeypatch.setattr(isolated_deps, "_run", run)
    with pytest.raises(Interrupted):
        ensure_skill_dependencies(skill.drive, skill.loaded)
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == "current" and _imports(skill) == ""
    assert (skill.venv.parent / isolated_deps._PIP_SEED_MARK).exists() == (cut == "venv")
    assert isolated_deps.read_deps_state(skill.drive, "demo")["status"] == "installed", "prior receipt is kept"
    before = _state(skill)["status"]
    assert ensure_skill_dependencies(skill.drive, skill.loaded) == ("installed", "")
    assert (before, len(package_installs), _imports(skill)) == ("missing", 1, "29"), "retry must install the real wheel"
    assert _state(skill)["status"] == "installed"
    assert ensure_skill_dependencies(skill.drive, skill.loaded) == ("installed", "") and len(package_installs) == 1


def test_a_new_env_starts_with_the_services_pip_and_only_a_cut_short_seed_comes_back(tmp_path, monkeypatch):
    """The first ``pip`` and ``python -m pip`` of a new environment are the service's release, not the interpreter's
    older ``ensurepip`` copy; nothing is downloaded, and setuptools comes where ``ensurepip`` gives it, below 3.12.
    A later batch leaves an existing environment's pip as it is, even without its command; only a seed cut short
    (its mark still beside the venv) is written again, and no other package is touched."""
    real_run, ran = isolated_deps._run, []
    monkeypatch.setattr(isolated_deps, "_run", lambda cmd, **kwargs: ran.append(list(cmd)) or real_run(cmd, **kwargs))
    env_root = tmp_path / ".ouroboros_env"
    env_root.mkdir()
    bin_dir, site = isolated_deps._ensure_python_env(env_root, 300), env_root / "python" / SITE
    assert ran[0][1:4] == ["-m", "venv", "--without-pip"] and "--no-index" in ran[1] and len(ran) == 2
    assert not (env_root / isolated_deps._PIP_SEED_MARK).exists()
    dists = {dist.metadata["Name"]: dist for dist in importlib.metadata.distributions(path=[str(site)])}
    assert set(dists) == ({"pip", "setuptools"} if sys.version_info < (3, 12) else {"pip"})
    assert dists["pip"].read_text("INSTALLER").strip() == "pip" and dists["pip"].read_text("direct_url.json") is None
    command, python = bin_dir / ("pip.exe" if WINDOWS else "pip"), bin_dir / ("python.exe" if WINDOWS else "python")

    def version(*own):
        return subprocess.run([*map(str, own), "--version"], capture_output=True, text=True, check=True,
                              env={**os.environ, "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"}).stdout

    for own in ([command], [python, "-m", "pip"]):
        said = version(*own)
        assert said.startswith(f"pip {importlib.metadata.version('pip')} from ") and env_root.name in said

    (site / "installed.py").write_text("VALUE = 7\n", encoding="utf-8")
    record, module = site / f"pip-{dists['pip'].version}.dist-info" / "RECORD", site / "pip" / "__main__.py"
    files = [path for path in site.rglob("*") if path.is_file()]
    stamps = {path: path.stat().st_mtime_ns for path in files}
    command.unlink()  # its own pip stays reachable as ``python -m pip``: a later batch keeps it
    ran.clear()
    isolated_deps._ensure_python_env(env_root, 300)
    assert ran == [] and not command.exists() and version(python, "-m", "pip").startswith("pip ")
    assert stamps == {path: path.stat().st_mtime_ns for path in site.rglob("*") if path.is_file()}

    for path in (record, module):  # a seed cut short: its mark is still there
        path.unlink()
    (env_root / isolated_deps._PIP_SEED_MARK).mkdir()
    isolated_deps._ensure_python_env(env_root, 300)
    assert len(ran) == 1 and all(path.is_file() for path in (command, record, module))
    assert not (env_root / isolated_deps._PIP_SEED_MARK).exists()
    others = [path for path in files if path.relative_to(site).parts[0].partition("-")[0] != "pip"]
    assert site / "installed.py" in others and all(stamps[path] == path.stat().st_mtime_ns for path in others)


def test_a_making_cut_short_before_its_cfg_resumes_and_an_unmarked_unreadable_env_is_kept(tmp_path, monkeypatch):
    """``venv`` stopped after it made ``python/`` and before ``pyvenv.cfg``: with this installer's mark beside it the
    next call completes the same venv (``--without-pip``, its packages kept) and seeds it; without the mark, or with
    only a link at the mark's name, the unreadable environment is refused and left as it is."""
    env_root, seeded = tmp_path / ".ouroboros_env", []
    venv, mark = env_root / "python", env_root / isolated_deps._PIP_SEED_MARK
    subprocess.run([sys.executable, "-m", "venv", "--without-pip", str(venv)], check=True,
                   env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
    (venv / "pyvenv.cfg").unlink()
    (venv / SITE / "kept.py").write_text("VALUE = 3\n", encoding="utf-8")
    monkeypatch.setattr(isolated_deps, "_seed_pip", lambda bin_dir, root, timeout: seeded.append(bin_dir))
    real_run, ran = isolated_deps._run, []
    monkeypatch.setattr(isolated_deps, "_run", lambda cmd, **kwargs: ran.append(list(cmd)) or real_run(cmd, **kwargs))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    try:
        os.symlink(elsewhere, mark, target_is_directory=True)
        links = [True]
    except OSError:  # a Windows account without the link privilege
        links = []
    for _ in [False, *links]:
        with pytest.raises(RuntimeError, match="no readable pyvenv.cfg; remove it to rebuild"):
            isolated_deps._ensure_python_env(env_root, 300)
        assert ran == [] and seeded == [] and not (venv / "pyvenv.cfg").exists()
        if mark.is_symlink():
            mark.unlink()
    assert list(elsewhere.iterdir()) == []

    mark.mkdir()
    bin_dir = isolated_deps._ensure_python_env(env_root, 300)
    assert len(ran) == 1 and ran[0][1:] == ["-m", "venv", "--without-pip", str(venv)] and seeded == [bin_dir]
    assert isolated_deps.python_env_binding(env_root.parent) == "current" and not mark.exists()
    assert (venv / SITE / "kept.py").read_text(encoding="utf-8") == "VALUE = 3\n"


def test_a_packageless_or_npm_only_skill_keeps_todays_runtime_choice(skill, tmp_path):
    _move_host(skill)
    record = {"status": "installed", "specs_hash": "npm", "installed": [{"kind": "npm", "package": "x", "installed": True}]}
    atomic_write_json(skill.loaded.skill_dir / ".ouroboros_env" / "fingerprint.json", record)
    atomic_write_json(skill_state_dir(skill.drive, "demo") / "deps.json", record)
    assert _state(skill)["status"] == "installed", "no Python package rides on that interpreter"
    (tmp_path / "plain").mkdir()
    plain = SimpleNamespace(name="plain", skill_dir=tmp_path / "plain", source="local", manifest=SimpleNamespace(raw_extra={}))
    assert _skill_deps_exec_block(skill.drive, plain) == "", "a packageless skill runs as before"


def test_extensions_import_only_this_interpreters_site_packages(tmp_path):
    from ouroboros.extension_isolated_deps import _isolated_python_site_dirs

    env = tmp_path / ".ouroboros_env" / "python"
    mine = env / SITE
    older = env / "lib" / "python3.1" / "site-packages"
    for path in (mine, older):
        path.mkdir(parents=True)
    assert _isolated_python_site_dirs(tmp_path) == [mine.resolve()], "an older Python's packages are not importable here"
    # Windows keeps one unversioned Lib/site-packages and records the minor only in pyvenv.cfg.
    shared = env / "Lib" / "site-packages"
    shared.mkdir(parents=True, exist_ok=True)
    assert shared.resolve() in _isolated_python_site_dirs(tmp_path), "an environment that records no minor keeps it"
    for key in ("version", "version_info"):  # python -m venv writes the first, uv the second
        (env / "pyvenv.cfg").write_text(f"home = C:\\old\n{key} = 3.1.0\n", encoding="utf-8")
        assert shared.resolve() not in _isolated_python_site_dirs(tmp_path), f"another minor's Lib is not importable ({key})"
    (env / "pyvenv.cfg").write_text("home = C:\\new\nversion = {}.{}.0\n".format(*sys.version_info[:2]), encoding="utf-8")
    assert shared.resolve() in _isolated_python_site_dirs(tmp_path), "this minor's Lib still is"


def test_a_half_repaired_env_is_not_current_and_only_package_skills_are_refused(skill, tmp_path):
    from ouroboros.skill_dependencies import unusable_python_env

    assert unusable_python_env(skill.drive, skill.loaded) == ""
    _move_host(skill)
    base = os.path.dirname(os.path.abspath(getattr(sys, "_base_executable", "") or sys.executable))
    _set_home(skill.venv / "pyvenv.cfg", base)  # home rewritten to this host, the interpreter entry still dead
    expected = "current" if WINDOWS else "moved"  # Windows: home and version decide; POSIX: the entry must resolve too
    assert isolated_deps.python_env_binding(skill.loaded.skill_dir) == expected
    assert unusable_python_env(skill.drive, skill.loaded) == ("" if WINDOWS else "moved")
    (tmp_path / "plain").mkdir()
    plain = SimpleNamespace(name="plain", skill_dir=tmp_path / "plain", source="local", manifest=SimpleNamespace(raw_extra={}))
    assert unusable_python_env(skill.drive, plain) == "", "no Python packages: today's interpreter choice"


@pytest.mark.skipif(WINDOWS, reason="a POSIX link stands in for an upgrade that did not take")
def test_the_repair_probe_proves_the_python_runs_as_this_environment(skill, monkeypatch):
    """Starting is not enough: a python that runs as another prefix would import none of the env's packages."""
    real_run = isolated_deps._run

    def upgrade_without_cfg(cmd, **kwargs):
        if "--upgrade" not in cmd:
            return real_run(cmd, **kwargs)
        (skill.bin / "python").symlink_to(getattr(sys, "_base_executable", "") or sys.executable)
        return {"returncode": 0}  # an upgrade that linked the interpreter but left no pyvenv.cfg

    monkeypatch.setattr(isolated_deps, "_run", upgrade_without_cfg)
    (skill.venv / "pyvenv.cfg").unlink()
    with pytest.raises(RuntimeError, match="rebind failed"):  # `-c pass` alone exits 0 here
        isolated_deps.rebind_python_env(skill.loaded.skill_dir)


def test_skill_exec_never_runs_a_package_skill_on_another_python(tmp_path, monkeypatch):
    """The refusal rests on the facts, not on the dependency probe (which reads as ready when it fails)."""
    from ouroboros.tools import skill_exec as skill_exec_mod
    from tests._skill_review_shared import _build_script_skill as _build_skill, _valid_script_manifest
    from tests.test_skill_exec import _make_ctx, _mark_reviewed_and_enabled

    skills_root = tmp_path / "skills"
    manifest = _valid_script_manifest("alpha").replace("scripts:\n", "install_specs:\n  - kind: pip\n    package: wheel\nscripts:\n")
    _mark_reviewed_and_enabled((ctx := _make_ctx(tmp_path)).drive_root, _build_skill(skills_root, "alpha", manifest=manifest), "alpha")
    _mark_reviewed_and_enabled(ctx.drive_root, _build_skill(skills_root, "plain"), "plain")
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    monkeypatch.setattr(skill_exec_mod, "_skill_deps_not_ready", lambda *_args, **_kwargs: ("", ""))
    blocked = skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py")
    assert "SKILL_EXEC_BLOCKED" in blocked and "(absent)" in blocked, "the old code ran PATH python without the packages"
    assert "hello from skill" in skill_exec_mod._handle_skill_exec(ctx, skill="plain", script="hello.py")

    def unreadable(*_args):
        raise RuntimeError("the environment could not be read")

    import ouroboros.skill_dependencies as skill_dependencies
    monkeypatch.setattr(skill_dependencies, "unusable_python_env", unreadable)
    monkeypatch.setattr(skill_exec_mod, "unusable_python_env", unreadable, raising=False)
    with pytest.raises(RuntimeError):  # a failed check runs nothing; the old one fell through to PATH python
        skill_exec_mod._handle_skill_exec(ctx, skill="alpha", script="hello.py")


def test_python_packages_for_other_platforms_never_block_a_skill(tmp_path, monkeypatch):
    """The installer skips a spec whose ``platforms`` excludes this host; the refusal counts it the same way."""
    from ouroboros.skill_loader import find_skill
    from ouroboros.tools import skill_exec as skill_exec_mod
    from tests._skill_review_shared import _build_script_skill as _build_skill, _valid_script_manifest
    from tests.test_skill_exec import _make_ctx, _mark_reviewed_and_enabled

    ctx, skills_root = _make_ctx(tmp_path), tmp_path / "skills"
    elsewhere = "darwin" if sys.platform == "win32" else "win32"
    for name, where in (("portable", elsewhere), ("native", sys.platform)):
        spec = f"install_specs:\n  - kind: pip\n    package: wheel\n    platforms: [{where}]\nscripts:\n"
        manifest = _valid_script_manifest(name).replace("scripts:\n", spec)
        _mark_reviewed_and_enabled(ctx.drive_root, _build_skill(skills_root, name, manifest=manifest), name)
    monkeypatch.setenv("OUROBOROS_SKILLS_REPO_PATH", str(skills_root))
    portable = find_skill(ctx.drive_root, "portable")
    assert ensure_skill_dependencies(ctx.drive_root, portable) == ("installed", "")
    assert isolated_deps.read_deps_state(ctx.drive_root, "portable")["installed"][0]["status"] == "not_applicable"
    ran = skill_exec_mod._handle_skill_exec(ctx, skill="portable", script="hello.py")
    assert "hello from skill" in ran, "refused forever: enabling again installs nothing"
    monkeypatch.setattr(skill_exec_mod, "_skill_deps_not_ready", lambda *_args, **_kwargs: ("", ""))
    assert "(absent)" in skill_exec_mod._handle_skill_exec(ctx, skill="native", script="hello.py")
