from __future__ import annotations

import sys
from argparse import Namespace
from types import ModuleType
from unittest.mock import Mock

import pytest

from ouroboros import cli, cli_interactive, cli_rooms


@pytest.fixture
def entry(monkeypatch):
    backend = ModuleType("ouroboros.cli_interactive")
    backend.run = Mock(return_value=19)
    monkeypatch.setitem(sys.modules, "ouroboros.cli_interactive", backend)
    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    def tty(stdin=True, stdout=True):
        monkeypatch.setattr(sys.stdin, "isatty", lambda: stdin)
        monkeypatch.setattr(sys.stdout, "isatty", lambda: stdout)
    tty()
    return backend.run, tty


@pytest.mark.parametrize("args, start", [([], False), (["interactive"], False), (["interactive", "--start"], True)])
def test_tty_reaches_terminal_entry_only_for_bare_or_interactive(entry, args, start):
    run, _ = entry
    assert cli.main(args) == 19
    assert bool(getattr(run.call_args.args[0], "start", False)) is start


@pytest.mark.parametrize("stdin,stdout", [(False, True), (True, False), (False, False)])
def test_redirect_preserves_bare_help_and_interactive_never_starts(entry, capsys, stdin, stdout):
    run, tty = entry
    tty(stdin, stdout)
    assert cli.main([]) == 0 and capsys.readouterr().out.startswith("usage:")
    assert cli.main(["interactive", "--start"]) == 2 and "needs a terminal" in capsys.readouterr().err
    run.assert_not_called()


@pytest.mark.parametrize("args,code", [(["--help"], 0), (["interactive", "--start", "--help"], 0),
    (["interactive", "--start", "--unknown"], 2), (["interactive", "--sta"], 2), (["nonesuch"], 2)])
def test_help_and_invalid_args_do_not_reach_interactive(entry, args, code):
    run, _ = entry
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == code
    run.assert_not_called()


def test_url_only_retains_help_and_invalid_explicit_origin_does_not_reach_interactive(entry, capsys):
    run, _ = entry
    assert cli.main(["--url", "http://remote.invalid"]) == 0
    assert capsys.readouterr().out.startswith("usage:")
    assert cli.main(["--url", "http://127.0.0.1:99999", "interactive", "--start"]) == 2
    run.assert_not_called()


@pytest.fixture
def terminal(tmp_path, monkeypatch):
    from ouroboros import server_process

    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    monkeypatch.delenv("OUROBOROS_PORT_FILE", raising=False)
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.chdir(tmp_path)
    binding = Mock(side_effect=cli.ConnectionCLIError("No live main process is recorded"))
    monkeypatch.setattr(server_process, "read_verified_service_binding", binding)
    launch = Mock(side_effect=AssertionError("no source server launch in this test"))
    monkeypatch.setattr(cli, "_start_local_server", launch)
    session = Mock(side_effect=_closed_session)
    monkeypatch.setattr(cli_interactive, "_session", session)

    def invoke(argv):
        # pytest can replace the capture streams between fixture setup and the test call.
        with monkeypatch.context() as streams:
            streams.setattr(sys.stdin, "isatty", lambda: True)
            streams.setattr(sys.stdout, "isatty", lambda: True)
            return cli.main(argv)

    return binding, session, invoke


async def _closed_session(gateway, folder):
    return 19


def test_cold_cli_enters_the_editor_before_starting_any_process(terminal, monkeypatch):
    _, session, invoke = terminal
    monkeypatch.setattr(cli, "_default_base_url", lambda **_: "http://127.0.0.1:8765")

    async def enter(gateway, folder, *, start_at):
        assert gateway.local and gateway.base_url == "http://127.0.0.1:8765"
        assert folder == cli._caller_folder() and start_at == ""
        cli._start_local_server.assert_not_called()
        return 19

    session.side_effect = enter
    assert invoke(["interactive", "--start"]) == 19


@pytest.mark.parametrize("argv, hint", [([], ""), (["interactive"], "stale"), ([], "inherited")])
def test_implicit_terminal_never_downgrades_an_unbound_port(terminal, tmp_path, monkeypatch, capsys, argv, hint):
    from ouroboros.launch_roots import data_dir

    binding, session, invoke = terminal
    if hint:
        port_file = tmp_path / "stale_port"
        port_file.write_text("9876", encoding="utf-8")
        if hint == "inherited":
            monkeypatch.delenv("OUROBOROS_APP_ROOT", raising=False)
            monkeypatch.delenv("OUROBOROS_DATA_DIR")
            monkeypatch.setenv("OUROBOROS_CLIENT_PORT_FILE", str(port_file))
            monkeypatch.setenv("OUROBOROS_OWNER_DATA_ROOT", str(tmp_path / "other-data"))
        else:
            monkeypatch.setenv("OUROBOROS_PORT_FILE", str(port_file))
    assert invoke(argv) == 2
    session.assert_not_called()
    binding.assert_called_once_with(data_dir(), "main")
    assert "--url" in capsys.readouterr().err


@pytest.mark.parametrize("packaged, argv", [(False, []), (True, []), (False, ["interactive", "--start"])])
def test_terminal_uses_live_binding_not_port_hint_and_keeps_caller(terminal, tmp_path, monkeypatch, packaged, argv):
    from ouroboros import packaged_cli

    binding, session, invoke = terminal
    runtime = packaged_cli.PackagedRuntime(tmp_path / "bundle", tmp_path / "python", tmp_path / "app",
                                          tmp_path / "managed", tmp_path / "data", "1.2.3")
    runtime.port_file.parent.mkdir(parents=True)
    # Both a stale TCP port and a non-TCP value must be irrelevant to live selection.
    runtime.port_file.write_text("9876" if packaged else "99999", encoding="utf-8")
    if packaged:
        for key, value in packaged_cli._inner_cli_env(runtime).items():
            monkeypatch.setenv(key, value)
        runtime.repo_dir.mkdir()
        monkeypatch.chdir(runtime.repo_dir)
    binding.side_effect = None
    binding.return_value = {"host": "127.0.0.1", "port": 9877}
    assert invoke(argv) == 19
    gateway, folder = session.call_args.args
    assert (gateway.base_url, gateway.local, folder) == ("http://127.0.0.1:9877", True, str(tmp_path.resolve()))
    binding.assert_called_with(runtime.data_dir, "main")


@pytest.mark.parametrize("flag", [False, True])
def test_named_terminal_origin_remains_available_without_a_local_binding(terminal, monkeypatch, flag):
    _, session, invoke = terminal
    monkeypatch.setenv("OUROBOROS_URL", "https://other.invalid")
    argv = ["--url", "http://127.0.0.1:9876", "interactive"] if flag else []
    assert invoke(argv) == 19
    gateway, folder = session.call_args.args
    assert gateway.base_url == ("http://127.0.0.1:9876" if flag else "https://other.invalid")
    assert not gateway.local and not folder


def test_packaged_explicit_start_joins_verified_port_without_consulting_hint(terminal, monkeypatch):
    from ouroboros import packaged_cli

    binding, session, invoke = terminal
    binding.side_effect = None
    binding.return_value = {"port": 9877, "host": "127.0.0.1"}
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    monkeypatch.setattr(cli, "_default_base_url", Mock(side_effect=AssertionError("consulted a stale hint")))
    launch = Mock(side_effect=AssertionError("started the already-running app"))
    monkeypatch.setattr(packaged_cli, "resolve_packaged_runtime", launch)
    assert invoke(["--url", "http://127.0.0.1:9877", "interactive", "--start"]) == 19
    gateway, _folder = session.call_args.args
    assert gateway.base_url == "http://127.0.0.1:9877" and gateway.local
    launch.assert_not_called()


@pytest.mark.parametrize("url", ["http://remote.invalid:8765", "http://127.0.0.1:9001", "http://127.0.0.1"])
def test_source_start_cannot_launch_remote_or_other_local_installation(terminal, monkeypatch, url):
    monkeypatch.setattr(cli, "_default_base_url", lambda **_: "http://127.0.0.1:8765")
    with pytest.raises(cli.CLIError, match="--start"):
        cli_rooms.session_endpoint(Namespace(url=url, start=True))
    cli._start_local_server.assert_not_called()


def test_old_packaged_client_does_not_treat_managed_repo_as_caller_folder(tmp_path, monkeypatch):
    from ouroboros.packaged_cli import CALLER_DIR_ENV

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OUROBOROS_PACKAGED_CLI", "1")
    monkeypatch.delenv(CALLER_DIR_ENV, raising=False)
    assert cli._caller_folder() == ""
    monkeypatch.setenv(CALLER_DIR_ENV, "not-absolute")
    assert cli._caller_folder() == ""
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI")
    assert cli._caller_folder() == str(tmp_path.resolve())


def test_source_spawn_uses_its_code_root_and_resolves_overrides_in_the_caller(tmp_path, monkeypatch):
    from pathlib import Path

    from ouroboros.launch_roots import TUPLE_KEYS, WORK_ROOT_KEYS

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    for key in (*TUPLE_KEYS, *WORK_ROOT_KEYS):
        monkeypatch.setenv(key, f"custom/{key}")
    monkeypatch.setenv("OUROBOROS_SERVER_REEXEC_ARGV_JSON", '["another server"]')
    launch = Mock()
    monkeypatch.setattr(cli.subprocess, "Popen", launch)

    assert cli._start_local_server("http://127.0.0.1:9876") is launch.return_value
    (command,), kwargs = launch.call_args
    assert command == [sys.executable, "-m", "ouroboros.cli", "server", "--host", "127.0.0.1", "--port", "9876"]
    source = Path(kwargs["cwd"])
    assert source == Path(cli.__file__).resolve().parents[1] and (source / "server.py").is_file()
    assert kwargs["env"]["PYTHONPATH"] == str(source)
    for key in (*TUPLE_KEYS, *WORK_ROOT_KEYS):
        assert Path(kwargs["env"][key]) == tmp_path.resolve() / "custom" / key
    assert "OUROBOROS_SERVER_REEXEC_ARGV_JSON" not in kwargs["env"], "it restarts as itself, not as the caller's server"
    assert cli._caller_folder() == str(tmp_path.resolve())
