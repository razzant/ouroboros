"""The local stdio pre-launch check: what it may call missing, what it leaves to the SDK, and the launch environment.

Windows is selected inside ``skill_mcp`` only, with synthetic native folders; the SDK's own resolver runs unpatched.
"""
from __future__ import annotations

import ntpath
import os
import sys
from types import SimpleNamespace

import pytest
from mcp.os.win32.utilities import get_windows_executable_command  # the SDK's own resolver, never patched here

from ouroboros import execution_domain, platform_layer, skill_mcp
from ouroboros.mcp_browser_guard import STOP_ADDRESS_ENV, STOP_ENV_NAMES, STOP_TOKEN_ENV

TOOL = "ouro-fixture-tool"
ROOT = r"C:\ouro-fixture"  # every searched folder is synthetic, on a real Windows host too
NATIVE = (ROOT + r"\App\python.exe", ROOT + r"\Work", ROOT + r"\Windows\System32", ROOT + r"\Windows",
          rf"{ROOT}\Native;{ROOT}\Shared")
FOLDERS = [ntpath.join(ROOT, folder) for folder in (
    "App", "Work", r"Windows\System32", r"Windows\System", "Windows", r"Windows\Sysnative", "Native", "Shared", "Parent")]


@pytest.fixture()
def windows(monkeypatch):
    def select(paths=NATIVE, pathext=".EXE;.CMD"):
        monkeypatch.setattr(skill_mcp, "sys", SimpleNamespace(platform="win32", executable=sys.executable))
        monkeypatch.setattr(platform_layer, "windows_process_search_paths", lambda: paths)
        monkeypatch.setenv("PATH", rf"{ROOT}\Parent;{ROOT}\Shared")
        monkeypatch.setenv("PATHEXT", pathext)
    return select


@pytest.mark.parametrize("pathext, shim", [(".EXE;.CMD", False), (".EXE;.ps1", True), ("", True)])
def test_a_bare_name_is_sought_in_every_native_and_parent_folder(windows, pathext, shim):
    windows(pathext=pathext)
    names = [TOOL, TOOL + ".exe", TOOL + ".cmd", TOOL + ".bat", *([TOOL + ".ps1"] if shim else [])]
    assert list(skill_mcp._windows_stdio_candidates(TOOL)) == [
        ntpath.join(folder, name) for folder in FOLDERS for name in names]
    with pytest.raises(FileNotFoundError, match="executable is missing before launch"):
        skill_mcp._require_local_stdio_command(TOOL, None, {})


@pytest.mark.parametrize("paths", [
    None, (*NATIVE[:4], None), (*NATIVE[:4], 'C:\\Native;"C:\\Quoted"'), ("python.exe", *NATIVE[1:]),
], ids=["unobserved", "no_native_path", "quoted_path", "relative_image"])
def test_an_incomplete_native_observation_refuses_nothing(windows, paths):
    windows(paths)
    assert skill_mcp._windows_stdio_candidates(TOOL) is None
    skill_mcp._require_local_stdio_command(TOOL, None, {})


def test_only_a_whole_path_or_a_bare_name_is_checked(windows):
    windows()
    absolute = ROOT + r"\Tools\ouro-fixture"
    assert skill_mcp._windows_stdio_candidates(absolute) == (absolute, absolute + ".exe")
    for ambiguous in (r"tools\ouro-fixture", r"\tools\ouro-fixture", '"ouro-fixture"'):
        assert skill_mcp._windows_stdio_candidates(ambiguous) is None


def test_an_existing_or_unreadable_candidate_leaves_the_launch_to_the_sdk(windows, tmp_path, monkeypatch):
    folder = tmp_path / "bin"
    folder.mkdir()
    windows((*NATIVE[:4], str(folder)))
    with pytest.raises(FileNotFoundError):
        skill_mcp._require_local_stdio_command(TOOL, None, {})
    with open(ntpath.join(str(folder), TOOL + ".exe"), "w", encoding="utf-8"):
        pass  # on POSIX a file beside ``bin`` whose name holds the backslash: the same spelling is observed
    skill_mcp._require_local_stdio_command(TOOL, None, {})

    def denied(path, **_options):
        raise PermissionError(13, "synthetic", path)
    windows()
    with monkeypatch.context() as patch:
        patch.setattr(os, "lstat", denied)
        skill_mcp._require_local_stdio_command(TOOL, None, {})


@pytest.mark.parametrize("suffix", [".exe" if os.name == "nt" else "", ".cmd"], ids=["exact", "shim"])
def test_an_sdk_alias_is_never_called_missing(windows, tmp_path, monkeypatch, suffix):
    alias = tmp_path / (TOOL + suffix)
    alias.write_text("", encoding="utf-8")
    alias.chmod(0o755)
    windows()
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(platform_layer, "windows_process_search_paths",
                        lambda: pytest.fail("the SDK already selected a program"))
    selected = get_windows_executable_command(TOOL)
    assert selected != TOOL and os.path.samefile(selected, alias)
    assert skill_mcp._windows_stdio_candidates(TOOL) is None
    skill_mcp._require_local_stdio_command(TOOL, None, {})


def test_the_running_platforms_folder_and_program_checks(tmp_path):
    folder, program = tmp_path / "work", tmp_path / "program"
    with pytest.raises(FileNotFoundError, match="working directory is missing before launch"):
        skill_mcp._require_local_stdio_command(sys.executable, str(folder), {})
    folder.write_text("", encoding="utf-8")
    with pytest.raises(NotADirectoryError, match="working directory is not a directory"):
        skill_mcp._require_local_stdio_command(sys.executable, str(folder), {})
    with pytest.raises(FileNotFoundError, match="executable is missing before launch"):
        skill_mcp._require_local_stdio_command(str(program), str(tmp_path), {})
    program.write_text("", encoding="utf-8")
    skill_mcp._require_local_stdio_command(str(program), str(tmp_path), {})


@pytest.mark.parametrize("cause", ["absent", "dll"])
def test_pywin32_that_cannot_be_imported_is_no_observation(tmp_path, monkeypatch, cause):
    if cause == "absent":
        monkeypatch.setitem(sys.modules, "win32api", None)
    else:
        (tmp_path / "win32api.py").write_text('raise ImportError("DLL load failed while importing win32api")\n', encoding="utf-8")
        monkeypatch.syspath_prepend(tmp_path)
        monkeypatch.delitem(sys.modules, "win32api", raising=False)
    monkeypatch.setattr(skill_mcp, "sys", SimpleNamespace(platform="win32", executable=sys.executable))
    assert platform_layer.windows_process_search_paths() is None
    assert skill_mcp._windows_stdio_candidates(TOOL) is None
    skill_mcp._require_local_stdio_command(TOOL, None, {})


def test_native_search_facts_come_whole_or_not_at_all(monkeypatch):
    class NativeError(Exception):
        pass

    def failed():
        raise NativeError("synthetic")
    image, _cwd, system, windows_dir, path = NATIVE
    native = SimpleNamespace(error=NativeError, GetModuleFileName=lambda _module: image, GetSystemDirectory=lambda: system,
                             GetWindowsDirectory=lambda: windows_dir, GetEnvironmentVariable=lambda _name: path)
    monkeypatch.setitem(sys.modules, "win32api", native)
    assert platform_layer.windows_process_search_paths() == (image, os.getcwd(), system, windows_dir, path)
    native.GetSystemDirectory = failed
    assert platform_layer.windows_process_search_paths() is None


def test_only_the_task_hosts_stop_entries_reach_a_local_start(monkeypatch):
    aliases = {STOP_ADDRESS_ENV.lower(): "inherited", STOP_TOKEN_ENV.title(): "inherited"}
    cfg = SimpleNamespace(command=sys.executable, args=["server.py"], cwd="", env={**aliases, "PLAIN": "1"},
                          skill="", task_session=False)
    host = {STOP_ADDRESS_ENV: "127.0.0.1:1", STOP_TOKEN_ENV: "dummy"}
    handed, managed = [], [None]
    monkeypatch.setattr(execution_domain, "attached_launch", lambda _argv, _cwd, env: handed.append(dict(env)) or managed[0])

    def stop_entries(env):
        return {key.upper(): value for key, value in env.items() if key.upper() in STOP_ENV_NAMES}
    _argv, _cwd, local, _launch = skill_mcp.stdio_launch(cfg, host)
    assert stop_entries(local) == host and local["PLAIN"] == "1"
    assert stop_entries(skill_mcp.stdio_launch(cfg, None)[2]) == {}  # a listing start has no task to ask about
    managed[0] = object()
    assert stop_entries(skill_mcp.stdio_launch(cfg, host)[2]) == {}
    assert len(handed) == 3 and not any(stop_entries(env) for env in handed)


def test_only_the_task_hosts_window_entries_reach_a_local_start(monkeypatch):
    """A listing and a managed start get neither the socket folder nor the holds. A server that may show no window loses
    only the folder: the person's hold still binds it."""
    from ouroboros.window_preview import HOLDS_ENV, PREVIEW_ENV

    host, handed, managed = {PREVIEW_ENV: "{}", HOLDS_ENV: "unused.holds"}, [], [None]
    monkeypatch.setattr(execution_domain, "attached_launch", lambda _argv, _cwd, env: handed.append(dict(env)) or managed[0])

    def window_entries(env):
        return {key.upper(): value for key, value in env.items() if key.upper() in host}

    def started(given, shows=True):
        cfg = SimpleNamespace(command=sys.executable, args=["server.py"], cwd="", skill="", task_session=False,
                              env={PREVIEW_ENV.lower(): "inherited", HOLDS_ENV.title(): "inherited", "PLAIN": "1"},
                              window_preview=shows)
        env = skill_mcp.stdio_launch(cfg, given)[2]
        assert env["PLAIN"] == "1"
        return window_entries(env)

    assert started(host) == host
    assert started(host, shows=False) == {HOLDS_ENV: "unused.holds"}
    assert started(None) == {}
    managed[0] = object()
    assert started(host) == {}
    assert len(handed) == 4 and not any(window_entries(env) for env in handed)
