from __future__ import annotations

import signal
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from ouroboros import cli, cli_rooms, packaged_cli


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
    backend.run = Mock(side_effect=lambda args: cli_rooms.start_local(args) and 0 if args.start else 0)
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


def test_packaged_start_is_a_validated_inner_action_follows_its_port_and_names_the_window(bridge, monkeypatch, capsys):
    runtime, run = bridge
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    runtime.port_file.parent.mkdir(parents=True)
    runtime.port_file.write_text("8765", encoding="utf-8")
    monkeypatch.setattr(cli, "_default_base_url", lambda **_: "http://127.0.0.1:8765")
    launch = Mock(side_effect=lambda r: r.port_file.write_text("8766", encoding="utf-8"))
    monkeypatch.setattr(packaged_cli, "_launch_desktop_app", launch)
    monkeypatch.setattr(cli_rooms, "verified_local", lambda _: False)
    health = Mock(return_value={"status": "ok", "boot": {"phase": "ready", "dialogue_ready": False}})
    monkeypatch.setattr(cli_rooms, "local_health", health)
    assert packaged_cli.main(["interactive", "--start"]) == 0
    assert run.call_args.args[0].start is True  # outer parser did not remove the option or launch first
    launch.assert_called_once_with(runtime)
    health.assert_called_once_with("http://127.0.0.1:8766")
    assert "window appears" in capsys.readouterr().err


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
