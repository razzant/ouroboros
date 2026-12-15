from __future__ import annotations

import io
import json
import os
import subprocess
import urllib.error
from pathlib import Path, PureWindowsPath
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import cli, cli_attachments, cli_rooms, launch_roots, platform_layer, server_process
from ouroboros.git_selection import SELECTED_GIT_ENV
from ouroboros.packaged_cli import CALLER_DIR_ENV


@pytest.mark.parametrize("preselected", [False, True], ids=["source-path", "packaged-selection"])
def test_attach_probe_uses_an_absolute_git_without_rewriting_path(tmp_path, monkeypatch, preselected):
    caller = tmp_path.resolve()
    tools, top, extra = caller / "tools", caller / "checkout", caller / "extra tools"
    nested = top / "subfolder"
    tools.mkdir()
    extra.mkdir()
    nested.mkdir(parents=True)
    executable = tools / ("git.exe" if platform_layer.IS_WINDOWS else "git")
    executable.write_text("inert placeholder", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.chdir(caller)
    monkeypatch.setenv("PATH", "tools")
    monkeypatch.delenv(platform_layer.BUNDLE_DIR_ENV, raising=False)
    monkeypatch.setattr(platform_layer, "common_tool_directories", lambda _: [str(extra)])
    monkeypatch.setattr(platform_layer, "_PATH_BOOTSTRAPPED", False)
    monkeypatch.setenv("GIT_DIR", "unrelated")
    monkeypatch.delenv(SELECTED_GIT_ENV, raising=False)
    if preselected:
        monkeypatch.setenv(SELECTED_GIT_ENV, str(executable))
    calls = []

    def run(argv, **kwargs):
        calls.append(argv)
        assert argv[0] == str(executable)
        assert "GIT_DIR" not in kwargs["env"]
        if argv[1:] == ["--version"]:
            kwargs["stdout"].write(b"git version 2.50.0\n")
            return subprocess.CompletedProcess(argv, 0)
        assert kwargs["cwd"] == str(nested)
        return subprocess.CompletedProcess(argv, 0, os.fsencode(top) + b"\n")

    monkeypatch.setattr(cli_rooms.subprocess, "run", run)
    assert cli_rooms.attach_folder(str(nested)) == str(top)
    expected = [[str(executable), "rev-parse", "--show-toplevel"]]
    if not preselected:
        expected.insert(0, [str(executable), "--version"])
    assert calls == expected
    assert os.environ["PATH"] == "tools"
    assert os.environ.get(SELECTED_GIT_ENV) == (str(executable) if preselected else None)


def test_attach_missing_git_keeps_nearest_worktree_marker(tmp_path, monkeypatch):
    checkout = tmp_path.resolve() / "checkout"
    nested = checkout / "nested"
    nested.mkdir(parents=True)
    (checkout / ".git").write_text("gitdir: not-needed-by-the-fallback\n", encoding="utf-8")
    monkeypatch.setenv("PATH", "")
    monkeypatch.delenv(SELECTED_GIT_ENV, raising=False)
    monkeypatch.delenv(platform_layer.BUNDLE_DIR_ENV, raising=False)
    monkeypatch.setattr(platform_layer, "common_tool_directories", lambda _: [])
    monkeypatch.setattr(platform_layer, "_PATH_BOOTSTRAPPED", False)
    probe = Mock(side_effect=lambda *_a, **_kw: pytest.fail("missing Git must not run a subprocess"))
    monkeypatch.setattr(cli_rooms.subprocess, "run", probe)
    assert cli_rooms.attach_folder(str(nested)) == str(checkout)
    probe.assert_not_called()


@pytest.mark.parametrize("quote", ['"', "'"])
def test_quoted_windows_unc_remains_a_full_share_path(monkeypatch, quote):
    unc = r"\\host\share\my notes\input.txt"
    expected = PureWindowsPath(unc)
    assert expected.is_absolute()
    checked = []

    def path_on_windows(path):
        parsed = PureWindowsPath(path)
        checked.append(parsed)
        return SimpleNamespace(is_file=lambda: parsed == expected)

    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(cli_attachments, "Path", path_on_windows)
    cli_attachments._attach_path(f"{quote}{unc}{quote}")
    assert checked == [expected]


@pytest.mark.parametrize("quoted", [False, True])
def test_attach_spaced_path_is_one_file(tmp_path, monkeypatch, quoted):
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.chdir(tmp_path)
    path = Path("two words.txt")
    path.write_text("fixture", encoding="utf-8")
    assert cli_attachments._attach_path(f'"{path}"' if quoted else str(path)) == path


@pytest.mark.skipif(platform_layer.IS_WINDOWS, reason="POSIX filename quoting convention")
def test_attach_keeps_posix_escaped_quote(tmp_path, monkeypatch):
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.chdir(tmp_path)
    path = Path('a "quote".txt')
    path.write_text("fixture", encoding="utf-8")
    assert cli_attachments._attach_path(r'"a \"quote\".txt"') == path


@pytest.mark.parametrize("route", ["cold", "cold-fallback-port", "cold-explicit", "running", "explicit-remote", "packaged"])
def test_run_task_post_paths_follow_the_actual_connection_branch(tmp_path, monkeypatch, route):
    caller, managed = tmp_path.resolve() / "independent caller", tmp_path.resolve() / "managed checkout"
    caller.mkdir()
    managed.mkdir()
    monkeypatch.chdir(managed if route == "packaged" else caller)
    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.setenv(CALLER_DIR_ENV, str(caller))
    if route == "packaged":
        monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    loopback = "http://127.0.0.1:45678"
    serving = "http://127.0.0.1:45679" if route == "cold-fallback-port" else loopback
    data = tmp_path / "model-free data"
    monkeypatch.setattr(launch_roots, "data_dir", lambda: data)
    monkeypatch.setattr(launch_roots, "direct_data_dir", lambda: data)
    cold = route.startswith("cold")
    spawn = Mock(return_value=SimpleNamespace(poll=lambda: None))
    monkeypatch.setattr(cli, "_default_base_url", lambda: serving if spawn.called else loopback)
    monkeypatch.setattr(cli.subprocess, "Popen", spawn)
    monkeypatch.setattr(server_process, "serves_data_root", lambda url, root: url == serving and root == data)
    posts = []

    def urlopen(request, **_):
        method, path = request.get_method(), request.selector
        if (method, path) == ("GET", "/api/health"):
            if cold and not spawn.called:
                raise urllib.error.URLError("synthetic server not yet listening")
            return io.BytesIO(b'{"boot":{"dialogue_ready":true}}')
        assert (method, path) == ("POST", "/api/tasks")
        posts.append((request.full_url, json.loads(request.data)))
        return io.BytesIO(b'{"task_id":"synthetic"}')

    monkeypatch.setattr(cli.urllib.request, "urlopen", urlopen)
    url = {"explicit-remote": "https://example.invalid", "cold-explicit": loopback}.get(route)
    argv = ["--url", url] if url else []
    argv += ["run", "--detach", "--workspace", ".", "--attach", "relative notes.txt"]
    if cold or route == "running":
        argv.append("--start")
    assert cli.main([*argv, "Do work"]) == 0
    [(posted_to, task)] = posts
    assert posted_to == (url or serving) + "/api/tasks"
    assert task["workspace_mode"] == "external" and task["memory_mode"] == "forked"
    assert task["workspace_root"] == (str(caller) if cold else ".")
    assert task["attachments"] == [{"path": str(caller / "relative notes.txt") if cold else "relative notes.txt"}]
    if cold:
        spawn.assert_called_once()
        source = Path(cli.__file__).resolve().parents[1]
        assert spawn.call_args.kwargs["cwd"] == source and source != caller
    else:
        spawn.assert_not_called()
