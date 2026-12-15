from __future__ import annotations

import signal
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import cli, cli_rooms, packaged_cli, platform_layer


@pytest.fixture
def bridge(tmp_path, monkeypatch):
    runtime = packaged_cli.PackagedRuntime(tmp_path / "bundle", tmp_path / "python", tmp_path,
                                          tmp_path / "managed", tmp_path / "data", "1.2.3")
    monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", lambda: runtime)
    monkeypatch.setattr(packaged_cli, "_bootstrap_runtime", lambda _: None)
    monkeypatch.setattr(packaged_cli, "_set_global_bytecode_suppression", lambda _: None)
    monkeypatch.setattr(packaged_cli, "_launch_desktop_app", Mock(side_effect=AssertionError("real launch")))
    monkeypatch.setattr(packaged_cli, "_run_inner_cli", lambda _, args: cli.main(args))
    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    backend = ModuleType("ouroboros.cli_interactive")
    backend.run = Mock(side_effect=lambda args: cli_rooms.session_endpoint(args) and 0)
    monkeypatch.setitem(sys.modules, "ouroboros.cli_interactive", backend)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    return runtime, backend.run


@pytest.mark.parametrize("args, tty, result", [
    (["interactive", "--start", "--help"], True, 0),
    (["interactive", "--start", "--unknown"], True, 2),
    (["interactive", "--start"], False, 2),
    (["--url", "http://remote.invalid:8765", "interactive", "--start"], True, 2),
    (["--url", "http://127.0.0.1:99999", "interactive", "--start"], True, 2),
])
def test_packaged_invalid_redirected_and_remote_requests_never_launch(bridge, monkeypatch, args, tty, result):
    _, run = bridge
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: tty)
    try:
        assert packaged_cli.main(args) == result
    except SystemExit as exc:
        assert exc.code == result
    packaged_cli._launch_desktop_app.assert_not_called()
    if "remote.invalid" in " ".join(args):
        run.assert_called_once()
    else:
        run.assert_not_called()


def test_packaged_outer_entry_never_launches_on_behalf_of_interactive(bridge, monkeypatch):
    runtime, run = bridge
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    runtime.port_file.parent.mkdir(parents=True)
    runtime.port_file.write_text("8765", encoding="utf-8")
    monkeypatch.setattr(cli, "_default_base_url", lambda **_: "http://127.0.0.1:8765")
    monkeypatch.setattr(cli_rooms, "installed_url", lambda: "")
    assert packaged_cli.main(["interactive", "--start"]) == 0
    assert run.call_args.args[0].start is True  # outer parser did not remove the option or launch first
    packaged_cli._launch_desktop_app.assert_not_called()


def test_interactive_start_detaches_the_linux_appimage(tmp_path, monkeypatch):
    appimage = tmp_path / "Ouroboros.AppImage"
    appimage.write_bytes(b"inert fixture")
    mount = tmp_path / "mount"
    runtime = packaged_cli.PackagedRuntime(mount / "usr/lib/ouroboros/_internal", tmp_path / "python", tmp_path,
                                          tmp_path / "repo", tmp_path / "data", "fixture")
    monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", lambda: runtime)
    monkeypatch.setattr(packaged_cli, "IS_MACOS", False)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", False)
    monkeypatch.setattr(platform_layer, "IS_WINDOWS", False)
    monkeypatch.setenv("APPIMAGE", str(appimage))
    monkeypatch.setenv("APPDIR", str(mount))
    monkeypatch.setattr(packaged_cli, "appimage_extracts_and_runs", lambda: False)
    spawn = Mock()
    monkeypatch.setattr(packaged_cli.subprocess, "Popen", spawn)

    packaged_cli.start_for_interactive()

    spawn.assert_called_once()
    assert spawn.call_args.args == ([str(appimage)],)
    assert spawn.call_args.kwargs["cwd"] == str(appimage.parent)
    assert spawn.call_args.kwargs.get("start_new_session") is True


def test_packaged_inner_keeps_caller_distinct_from_managed_repo(tmp_path, monkeypatch):
    runtime = packaged_cli.PackagedRuntime(tmp_path / "bundle", tmp_path / "python", tmp_path,
                                          tmp_path / "managed", tmp_path / "data", "1.2.3")
    caller = tmp_path / "caller"
    caller.mkdir()
    monkeypatch.chdir(caller)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    old_sigint = signal.getsignal(signal.SIGINT)
    def inner(cmd, *, cwd, env):
        assert cmd == [str(runtime.embedded_python), "-m", "ouroboros.cli"]
        assert cwd == str(runtime.repo_dir)
        assert env[packaged_cli.CALLER_DIR_ENV] == str(caller.resolve())
        assert callable(signal.getsignal(signal.SIGINT))  # caught, not ignored/inherited
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(packaged_cli.subprocess, "run", inner)
    assert packaged_cli._run_inner_cli(runtime, []) == 0
    assert signal.getsignal(signal.SIGINT) is old_sigint
