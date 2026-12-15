from __future__ import annotations

import sys
from argparse import Namespace
from types import ModuleType
from unittest.mock import Mock

import pytest

from ouroboros import cli, cli_rooms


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
