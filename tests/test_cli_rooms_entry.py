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


@pytest.mark.parametrize("bound_after_start", [False, True])
def test_started_terminal_never_downgrades_the_ready_endpoint(terminal, monkeypatch, bound_after_start):
    binding, session, invoke = terminal
    if bound_after_start:
        binding.side_effect = None
        binding.return_value = {"host": "127.0.0.1", "port": 9877}
    start = Mock(return_value=cli.OuroborosHTTPClient("http://127.0.0.1:9877"))
    monkeypatch.setattr(cli_rooms, "start_local", start)
    assert invoke(["interactive", "--start"]) == (19 if bound_after_start else 2)
    start.assert_called_once()
    if bound_after_start:
        gateway, _ = session.call_args.args
        assert (gateway.base_url, gateway.local) == ("http://127.0.0.1:9877", True)
    else:
        session.assert_not_called()


def test_source_start_cannot_launch_remote_or_other_local_installation(monkeypatch):
    monkeypatch.setattr(cli, "_default_base_url", lambda **_: "http://127.0.0.1:8765")
    monkeypatch.setattr(cli_rooms, "verified_local", lambda _: False)
    launch = Mock()
    monkeypatch.setattr(cli, "_start_local_server", launch)
    for url in ("http://remote.invalid:8765", "http://127.0.0.1:9001", "http://127.0.0.1"):
        with pytest.raises(cli.CLIError, match="--start"):
            cli_rooms.start_local(Namespace(url=url))
    launch.assert_not_called()


def test_source_start_follows_verified_fallback_port_and_never_uses_env_url(monkeypatch):
    monkeypatch.delenv("OUROBOROS_URL", raising=False)
    monkeypatch.delenv("OUROBOROS_PACKAGED_CLI", raising=False)
    urls = iter(["http://127.0.0.1:8765", "http://127.0.0.1:8765", "http://127.0.0.1:8766"])
    monkeypatch.setattr(cli, "_default_base_url", lambda *, installation: next(urls) if installation else pytest.fail())
    monkeypatch.setattr(cli_rooms, "verified_local", lambda _: False)
    process = Mock()
    process.poll.return_value = None
    launch = Mock(return_value=process)
    monkeypatch.setattr(cli, "_start_local_server", launch)
    monkeypatch.setattr(cli.time, "sleep", lambda _: None)
    health = Mock(side_effect=[None, {"boot": {"dialogue_ready": True}}])
    monkeypatch.setattr(cli_rooms, "local_health", health)
    client = cli_rooms.start_local(Namespace(url=""))
    launch.assert_called_once_with("http://127.0.0.1:8765")
    assert client.base_url == "http://127.0.0.1:8766"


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
