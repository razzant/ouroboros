from __future__ import annotations

import os
import signal
import sys
from pathlib import Path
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
    monkeypatch.setattr(packaged_cli.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=-signal.SIGINT))
    with pytest.raises(KeyboardInterrupt):  # Ctrl+C while the session waited for the server: no exit code of its own
        packaged_cli._run_inner_cli(runtime, [])
    assert signal.getsignal(signal.SIGINT) is old_sigint


@pytest.mark.parametrize("interactive, rooted_windows", [
    pytest.param(True, False, id="interactive-mac"),
    pytest.param(False, False, id="run-windows"),
    pytest.param(False, True, marks=pytest.mark.skipif(os.name != "nt", reason="native Windows pathname semantics"),
                 id="windows-other-drive"),
])
def test_relative_packaged_paths_reach_bootstrap_inner_cli_and_app(tmp_path, monkeypatch, interactive, rooted_windows):
    caller, app = tmp_path.resolve() / "caller", tmp_path.resolve() / "Ouroboros.app"
    caller.mkdir()
    monkeypatch.chdir(caller)
    rel = dict(zip(packaged_cli.TUPLE_KEYS, ["profile", "managed", "data", "settings.json", "lock", "port"], strict=True))
    rel.update(zip(packaged_cli.WORK_ROOT_KEYS, ["worktrees", "projects", "deliverables"], strict=True))
    if rooted_windows:
        drive = "Z:" if caller.drive.upper() != "Z:" else "Y:"
        app = Path(drive + r"\fixture\Ouroboros.exe")  # no need to mount that drive: Popen is mocked
        rel.update(OUROBOROS_SETTINGS_PATH=r"\other profile\settings.json",
                   OUROBOROS_SUBAGENT_WORKTREE_ROOT="/other profile/worktrees",
                   OUROBOROS_SUBAGENT_PROJECTS_ROOT=drive + r"fixture\projects",
                   OUROBOROS_DELIVERABLES_ROOT=r"\\fixture.invalid\share\deliverables")
    for key, value in rel.items():
        monkeypatch.setenv(key, value)
    absolute = {key: str(caller / value) for key, value in rel.items()}
    if rooted_windows:
        assert app.drive != caller.drive
        assert absolute["OUROBOROS_SETTINGS_PATH"] == caller.drive + r"\other profile\settings.json"
        assert absolute["OUROBOROS_SUBAGENT_WORKTREE_ROOT"] == caller.drive + r"\other profile\worktrees"
        absolute["OUROBOROS_SUBAGENT_PROJECTS_ROOT"] = str(Path(os.path.abspath(drive)) / "fixture" / "projects")
    managed = caller / "managed"
    managed.mkdir()
    monkeypatch.setattr(packaged_cli, "_find_bundle_root", lambda _: app)
    monkeypatch.setattr(packaged_cli, "_find_embedded_python", lambda _: app / "python")
    monkeypatch.setattr(packaged_cli, "_read_version", lambda _: "fixture")
    monkeypatch.setattr(packaged_cli, "_set_global_bytecode_suppression", lambda _: None)
    monkeypatch.setattr(packaged_cli, "select_git", lambda *_a, **_kw: "fixture")
    monkeypatch.setattr(packaged_cli, "IS_MACOS", interactive)
    monkeypatch.setattr(packaged_cli, "IS_WINDOWS", not interactive)
    monkeypatch.setattr(packaged_cli, "_desktop_app_path", lambda _: app)
    monkeypatch.setenv("OUROBOROS_URL", "http://127.0.0.1:8765")
    monkeypatch.setattr(packaged_cli, "_selected_ready", lambda *_a, **_kw: False)
    monkeypatch.setattr(packaged_cli, "_wait_for_ready", lambda url, *_a, **_kw: url)
    spawn = Mock()
    monkeypatch.setattr(packaged_cli.subprocess, "Popen", spawn)

    def bootstrap(context):
        assert (context.repo_dir, context.data_dir, str(context.settings_path)) == (
            managed, caller / "data", absolute["OUROBOROS_SETTINGS_PATH"])
        context.hidden_run(["inert bootstrap subprocess"], cwd=managed, env=os.environ.copy())

    def run(cmd, *, cwd, env):
        assert cwd == managed or cwd == str(managed)
        assert {key: env[key] for key in rel} == absolute
        if cmd[0] != "inert bootstrap subprocess":
            assert env["PYTHONPATH"] == str(managed) and env[packaged_cli.CALLER_DIR_ENV] == str(caller)
            assert cmd[-2:] == (["interactive", "--start"] if interactive else ["run", "Work"])
            if interactive:
                with monkeypatch.context() as child:
                    child.chdir(managed)
                    for key in rel:
                        child.setenv(key, env[key])
                    packaged_cli.start_for_interactive()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(packaged_cli, "bootstrap_repo", bootstrap)
    monkeypatch.setattr(packaged_cli.subprocess, "run", run)
    assert packaged_cli.main(["interactive", "--start"] if interactive else ["run", "--start", "Work"]) == 0
    spawn.assert_called_once()
    if interactive:
        carried = [part for key, value in absolute.items() for part in ("--env", f"{key}={value}")]
        assert spawn.call_args.args == (["open", "-n", *carried, str(app)],)
    else:
        assert spawn.call_args.args == ([str(app)],)
        assert spawn.call_args.kwargs["cwd"] == str(app.parent)
        assert {key: spawn.call_args.kwargs["env"][key] for key in rel} == absolute
