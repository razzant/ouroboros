"""``ouroboros link …`` on another computer over SSH (ouroboros/peer_remote_cli.py): which shell its sshd runs, the
command line in that shell's syntax, and one new look at the shell when a stored answer no longer fits.

A new introduction sends one constant ``echo`` first. Only a ``cmd.exe`` or PowerShell answer changes the command; every
other host, an unrecognised one included, gets the POSIX command this product has always sent, byte for byte. Git Bash
(and any MSYS shell) rewrites the arguments of Windows programs, so a positively identified one is refused.
"""
from __future__ import annotations

import base64
import importlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys

import pytest

from ouroboros import peer_channel, peer_link_store, peer_ssh, peer_ssh_manager
from ouroboros.peer_links import PeerLinkError
from ouroboros.peer_ssh_exec import PeerSshCommandResult

LINK = "0123456789abcdef0123456789abcdef"
PROBE = "echo OURO_SHELL %COMSPEC% $PSHOME $COMSPEC $OS"
NOT_FOUND = "ouroboros_cli_not_found"
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="the real Windows shells")

# What the exact probe prints, per shell. cmd and the PowerShells come from the Gate 1 measurements of an older probe
# of the same form; the Windows tests below run this string in the real shells.
_PS_51 = "OURO_SHELL\r\n%COMSPEC%\r\nC:\\Windows\\System32\\WindowsPowerShell\\v1.0\r\n"
_PWSH_7 = "OURO_SHELL\r\n%COMSPEC%\r\nc:\\program files\\powershell\\7\r\n\r\n"
_CMD = "OURO_SHELL C:\\Windows\\system32\\cmd.exe $PSHOME $COMSPEC $OS\r\n"
_POSIX = "OURO_SHELL %COMSPEC%\n"
_GIT_BASH = "OURO_SHELL %COMSPEC% C:\\Windows\\system32\\cmd.exe Windows_NT\n"

# The POSIX command as it stood before this module existed (929a60144).
_POSIX_HEAD = (
    '/bin/sh -c \'PATH="$HOME/.local/bin:$HOME/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '
    'if command -v ouroboros >/dev/null 2>&1; then BIN="$(command -v ouroboros)"; '
    'elif [ -x "$HOME/Ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/.venv/bin/ouroboros"; '
    'elif [ -x "$HOME/ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/ouroboros/.venv/bin/ouroboros"; '
    'elif [ -x "$HOME/Ouroboros/venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/venv/bin/ouroboros"; '
    'else echo "ouroboros_cli_not_found" >&2; exit 127; fi; exec "$BIN" '
)
_SHOW_POSIX = _POSIX_HEAD + f"link show {LINK} --json'"
_LABEL = "Mac's \"box\" & 50% $HOME"
_INVITE_POSIX = (_POSIX_HEAD + "link invite --remote --may-start --json "
                 "'\"'\"'--label=Mac'\"'\"'\"'\"'\"'\"'\"'\"'s \"box\" & 50% $HOME'\"'\"''")


def _cli():
    return importlib.import_module("ouroboros.peer_remote_cli")


def _answer(stdout: str = "", stderr: str = "", rc: int = 0, **kw) -> PeerSshCommandResult:
    return PeerSshCommandResult(rc, stdout, stderr, **kw)


def _b64(label: str) -> str:
    return base64.urlsafe_b64encode(label.encode("utf-8")).rstrip(b"=").decode("ascii")


# ── which shell answers ───────────────────────────────────────────────────────────────────────────────────────────


_ANSWERS = [
    ("sh, bash, zsh, dash, fish", _POSIX, 0, "posix"),
    ("after a login banner", "Welcome to lab-peer\n\n" + _POSIX, 0, "posix"),
    ("OS exported on a POSIX host", "OURO_SHELL %COMSPEC% Linux\n", 0, "posix"),
    ("pwsh on Linux", "OURO_SHELL\n%COMSPEC%\n/opt/microsoft/powershell/7\n", 0, "posix"),
    ("csh without the variables", "", 1, "posix"),
    ("nothing", "", 0, "posix"),
    ("something else", "this host runs a restricted shell\n", 0, "posix"),
    ("a POSIX answer with a non-zero exit", _POSIX, 1, "posix"),
    ("a Git Bash answer with a non-zero exit", _GIT_BASH, 1, "posix"),
    # Astra #16: an answer that names cmd.exe or PowerShell by their own expansion is that shell, whatever the exit
    # status (an AutoRun or profile script can end with an error after the echo); this case expected "posix" before.
    ("a cmd answer with a non-zero exit", _CMD, 1, "cmd"),
    ("a PowerShell answer with a non-zero exit", _PS_51, 1, "powershell"),
    ("cmd.exe", _CMD, 0, "cmd"),
    ("cmd.exe on another drive, upper case", "OURO_SHELL D:\\WINNT\\SYSTEM32\\CMD.EXE $PSHOME $COMSPEC $OS\r\n", 0,
     "cmd"),
    ("cmd.exe after a banner", "Authorised use only.\r\n" + _CMD, 0, "cmd"),
    ("Windows PowerShell 5.1", _PS_51, 0, "powershell"),
    ("PowerShell 7", _PWSH_7, 0, "powershell"),
    ("PowerShell with blank lines for unset variables", _PS_51 + "\r\n\r\n", 0, "powershell"),
]


@pytest.mark.parametrize("name,stdout,rc,expected", _ANSWERS, ids=[row[0].replace(" ", "-") for row in _ANSWERS])
def test_the_probe_answer_names_the_remote_shell(name: str, stdout: str, rc: int, expected: str) -> None:
    cli = _cli()
    assert cli.SHELL_PROBE == PROBE
    assert cli.classify_shell(_answer(stdout, rc=rc), alias="pc") == expected, name


@pytest.mark.parametrize("stdout", [
    _GIT_BASH,
    "OURO_SHELL %COMSPEC% C:\\Windows\\system32\\cmd.exe\n",
    "OURO_SHELL %COMSPEC% Windows_NT\n",
    "banner\nOURO_SHELL %COMSPEC% C:\\WINDOWS\\SYSTEM32\\CMD.EXE Windows_NT\r\n",
], ids=["comspec-and-os", "comspec", "os", "after-a-banner"])
def test_git_bash_as_the_remote_shell_is_refused_by_name(stdout: str) -> None:
    with pytest.raises(PeerLinkError) as refused:
        _cli().classify_shell(_answer(stdout), alias="pc")
    error = refused.value
    assert (error.code, error.status, error.subreason) == ("remote_shell_unsupported", 422, "git_bash_default_shell")
    assert "git_bash_default_shell" in error.raw_detail
    for words in ("pc", "DefaultShell", "cmd.exe", "invitation"):
        assert words in str(error)


def test_the_git_bash_refusal_says_a_pasted_invitation_cannot_find_a_moved_door() -> None:
    """Astra #16: a pasted invitation links once; the door's next port is found only by the command over SSH."""
    with pytest.raises(PeerLinkError) as refused:
        _cli().classify_shell(_answer(_GIT_BASH), alias="pc")
    words = str(refused.value)
    assert "paste" in words and "new port" in words and "new invitation" in words, words


# ── the command in each shell's syntax ────────────────────────────────────────────────────────────────────────────


def test_a_posix_host_gets_the_same_command_text_as_before() -> None:
    """A1: an updated opener can meet a macOS or Linux host with an older Ouroboros."""
    cli = _cli()
    assert cli.remote_command("posix", ["link", "show", LINK, "--json"]) == _SHOW_POSIX
    invite = ["link", "invite", "--remote", "--may-start", "--json"]
    assert cli.remote_command("posix", invite, label=_LABEL) == _INVITE_POSIX
    assert "--label" not in cli.remote_command("posix", invite)


def test_the_cmd_form_tries_the_installed_shims_in_order_then_path() -> None:
    tail = f"link show {LINK} --json"
    text = _cli().remote_command("cmd", tail.split(" "))
    order = [
        f'if exist "%LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros.cmd" ("%LOCALAPPDATA%\\Ouroboros\\bin\\ouroboros.cmd" {tail})',
        'if exist "%LOCALAPPDATA%\\Programs\\Ouroboros\\bin\\ouroboros.cmd" '
        f'("%LOCALAPPDATA%\\Programs\\Ouroboros\\bin\\ouroboros.cmd" {tail})',
        f'if exist "%ProgramFiles%\\Ouroboros\\bin\\ouroboros.cmd" ("%ProgramFiles%\\Ouroboros\\bin\\ouroboros.cmd" {tail})',
        f"(where /q ouroboros.cmd 2>nul & if not errorlevel 1 (ouroboros.cmd {tail})",
        f"(where /q ouroboros.exe 2>nul & if not errorlevel 1 (ouroboros.exe {tail})",
        f"(>&2 echo {NOT_FOUND}& exit 127)",
    ]
    places = [text.find(piece) for piece in order]
    assert -1 not in places and places == sorted(places) and text.startswith("if exist ")
    assert text.count("(") == text.count(")") and text.count('"') % 2 == 0 and "\n" not in text


def test_the_powershell_form_has_no_double_quote_and_keeps_the_exit_code() -> None:
    """D7: sshd hands the command to ``powershell -c`` inside double quotes; the call operator runs the shim and the
    shim's exit code becomes the session's."""
    tail = f"link confirm {LINK} --json"
    text = _cli().remote_command("powershell", tail.split(" "))
    assert '"' not in text and "\n" not in text and "`" not in text
    assert f"& $c {tail}; exit $LASTEXITCODE }}" in text
    assert text.endswith(f"else {{ [Console]::Error.WriteLine('{NOT_FOUND}'); exit 127 }}")
    places = [text.find(piece) for piece in (
        "'Ouroboros\\bin\\ouroboros.cmd', 'Programs\\Ouroboros\\bin\\ouroboros.cmd'", "$env:LOCALAPPDATA",
        "$env:ProgramFiles", "Get-Command -Name ouroboros.cmd, ouroboros.exe", "& $c ")]
    assert -1 not in places and places == sorted(places)
    assert text.count("'") % 2 == 0 and text.count("{") == text.count("}") and text.count("(") == text.count(")")


@pytest.mark.parametrize("label", [
    "Velm", "Мой сервер «Train» ✓", _LABEL, "%COMSPEC% %PATH% !x! ^& ^|", "a | b > c $(whoami) `id`; d", "я" * 256,
    "\U0010ffff" * 120,
], ids=["plain", "cyrillic", "quotes", "cmd-syntax", "sh-syntax", "512-bytes", "highest-code-point"])
@pytest.mark.parametrize("shell", ["cmd", "powershell"])
def test_a_label_crosses_a_windows_shell_only_as_base64url(shell: str, label: str) -> None:
    from ouroboros.cli_peer import LABEL_B64_MAX_BYTES, _label_from_b64

    cli = _cli()
    assert cli.LABEL_MAX_BYTES == LABEL_B64_MAX_BYTES == 512
    text = cli.remote_command(shell, ["link", "invite", "--remote", "--may-start", "--json"], label=label)
    sent = set(re.findall(r"--label-b64 ([A-Za-z0-9_-]+)(?=[;)])", text))
    assert sent == {_b64(label)} and "--label=" not in text and "=" not in next(iter(sent))
    assert _label_from_b64(next(iter(sent))) == label
    assert not next(iter(sent)).startswith("-")  # no valid UTF-8 text begins so: never read as another option


@pytest.mark.parametrize("shell", ["cmd", "powershell"])
def test_a_windows_command_refuses_what_its_shell_could_read_as_syntax(shell: str) -> None:
    cli = _cli()
    for bad in (["link", "show", LINK.upper(), "--json"], ["link", "show", LINK[:-1], "--json"],
                ["link", "revoke", "%COMSPEC%", "--json"], ["link", "confirm", "x&calc", "--json"],
                ["link", "show", "", "--json"], ["link", "invite", "--label=two words"], []):
        with pytest.raises(ValueError):
            cli.remote_command(shell, bad)
    with pytest.raises(ValueError, match="512"):
        cli.remote_command(shell, ["link", "invite", "--json"], label="я" * 257)
    with pytest.raises(ValueError):
        cli.remote_command("csh", ["link", "show", LINK, "--json"])


def test_the_longest_windows_command_keeps_a_margin_under_the_measured_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """A3: Windows Server 2025 delivered 6970 (cmd) and 7007 (PowerShell) characters and refused 8359 and 8396."""
    cli = _cli()
    assert cli.MAX_COMMAND_CHARS <= 6000
    longest = ["link", "invite", "--remote", "--no-may-start", "--json"]
    for shell in ("cmd", "powershell"):
        text = cli.remote_command(shell, longest, label="я" * 256)
        assert len(text) <= cli.MAX_COMMAND_CHARS
        monkeypatch.setattr(cli, "MAX_COMMAND_CHARS", len(text) - 1)
        with pytest.raises(ValueError, match="long"):
            cli.remote_command(shell, longest, label="я" * 256)
        monkeypatch.undo()


# ── one probe, one form, at most one new look ─────────────────────────────────────────────────────────────────────


class _Host:
    """Another computer's shell: the probe answer of ``shell``, and for a ``link`` command either the CLI's reply (its
    own form) or what that shell says about a form it cannot read. Records every command it receives."""

    PROBES = {"posix": _POSIX, "cmd": _CMD, "powershell": _PS_51, "git_bash": _GIT_BASH}

    def __init__(self, shell: str, reply: PeerSshCommandResult | None = None) -> None:
        self.shell, self.sent = shell, []
        self.reply = reply or _answer(json.dumps({"link": {"link_id": LINK}}) + "\n")

    @staticmethod
    def form(command: str) -> str:
        if command == PROBE:
            return "probe"
        return "posix" if command.startswith("/bin/sh -c ") else "cmd" if command.startswith("if exist ") else "powershell"

    def __call__(self, command: str) -> PeerSshCommandResult:
        self.sent.append(self.form(command))
        if command == PROBE:
            return _answer(self.PROBES[self.shell])
        if self.form(command) == self.shell:
            return self.reply
        if self.shell == "git_bash":
            return _answer("", "bash: -c: line 1: syntax error near unexpected token `('\n"
                           f"bash: -c: line 1: `{command}'\n", 2)
        if self.shell == "powershell":
            return _answer("", "At line:1 char:4\r\n+ if exist \"%LOCALAPPDATA%\\Ouroboros ...\r\n+    ~\r\n"
                           "Missing '(' after 'if' in if statement.\r\n    + FullyQualifiedErrorId : MissingOpen\r\n", 1)
        return _answer("", "& was unexpected at this time.\r\n", 1)


_SHOW = ["link", "show", LINK, "--json"]


@pytest.mark.parametrize("shell", ["posix", "cmd", "powershell"])
def test_an_unknown_shell_is_probed_once_and_the_command_uses_its_form(shell: str) -> None:
    host = _Host(shell)
    result, used = _cli().run_link_command(host, _SHOW, alias="pc")
    assert host.sent == ["probe", shell] and used == shell and result is host.reply


@pytest.mark.parametrize("shell", ["posix", "cmd", "powershell"])
def test_a_known_shell_is_not_probed(shell: str) -> None:
    host = _Host(shell)
    result, used = _cli().run_link_command(host, _SHOW, alias="pc", shell=shell)
    assert host.sent == [shell] and used == shell and result is host.reply


@pytest.mark.parametrize("failed", [
    _answer("", "Permission denied (publickey).", 255, reason="auth_required"),
    _answer("", "", -1, timed_out=True, reason="command_timeout"),
    _answer("x" * 10, "", 0, overflow=True),
], ids=["sign-in", "timeout", "overflow"])
def test_a_probe_ssh_could_not_carry_is_the_result_and_no_command_follows(failed: PeerSshCommandResult) -> None:
    sent: list[str] = []
    result, used = _cli().run_link_command(lambda command: sent.append(command) or failed, _SHOW, alias="pc")
    assert sent == [PROBE] and result is failed and used == ""


def test_git_bash_receives_no_link_command() -> None:
    host = _Host("git_bash")
    with pytest.raises(PeerLinkError) as refused:
        _cli().run_link_command(host, _SHOW, alias="pc")
    assert refused.value.code == "remote_shell_unsupported" and host.sent == ["probe"]


@pytest.mark.parametrize("stored,now", [("cmd", "powershell"), ("powershell", "cmd"), ("posix", "cmd")])
def test_a_stale_stored_shell_is_looked_at_once_more_and_the_command_repeated_once(stored: str, now: str) -> None:
    """A2: the owner changed ``DefaultShell`` after the introduction."""
    host = _Host(now)
    result, used = _cli().run_link_command(host, _SHOW, alias="pc", shell=stored)
    assert host.sent == [stored, "probe", now] and used == now and result is host.reply


def test_a_stale_stored_shell_never_loops() -> None:
    broken = _answer("", "The system cannot find the path specified.\r\n", 1)
    host = _Host("powershell", reply=broken)
    result, used = _cli().run_link_command(host, _SHOW, alias="pc", shell="cmd")
    assert host.sent == ["cmd", "probe", "powershell"] and result is broken and used == "powershell"


def test_a_failure_in_the_right_form_is_not_sent_again() -> None:
    """The shell is still the stored one, so the command may have run: confirm and revoke are never repeated."""
    broken = _answer("", "Traceback (most recent call last):\r\nOSError: disk\r\n", 1)
    host = _Host("cmd", reply=broken)
    result, used = _cli().run_link_command(host, _SHOW, alias="pc", shell="cmd")
    assert host.sent == ["cmd", "probe"] and result is broken and used == "cmd"


def test_a_stored_windows_shell_that_became_git_bash_is_refused() -> None:
    host = _Host("git_bash")
    with pytest.raises(PeerLinkError) as refused:
        _cli().run_link_command(host, _SHOW, alias="pc", shell="cmd")
    assert refused.value.code == "remote_shell_unsupported" and host.sent == ["cmd", "probe"]


@pytest.mark.parametrize("reply", [
    _answer(json.dumps({"refusal_code": "link_unknown", "detail": "not found", "status": 401}), "", 1),
    _answer("", f"{NOT_FOUND}\r\n", 127),
    _answer("", "Connection closed by remote host", 255, reason="session_closed"),
    _answer("", "", -1, timed_out=True, reason="command_timeout"),
    _answer("{" * 9, "", 0, overflow=True),
    _answer(json.dumps({"link": None}), "warning: something", 0),
], ids=["refusal", "no-cli", "ssh-lost", "timeout", "overflow", "ok-with-warning"])
def test_an_answer_of_the_cli_or_of_ssh_is_no_reason_to_probe_again(reply: PeerSshCommandResult) -> None:
    host = _Host("cmd", reply=reply)
    assert not _cli().command_form_refused(reply)
    assert _cli().run_link_command(host, _SHOW, alias="pc", shell="cmd") == (reply, "cmd") and host.sent == ["cmd"]


def test_a_new_look_that_ssh_could_not_carry_keeps_the_first_result() -> None:
    first, lost = _answer("", "'$t' is not recognized as an internal or external command,\r\n", 1), _answer(
        "", "Connection timed out", 255, reason="host_unreachable")
    answers = [first, lost]
    result, used = _cli().run_link_command(lambda _command: answers.pop(0), _SHOW, alias="pc", shell="powershell")
    assert result is first and used == "powershell" and answers == []


# ── the manager: a new introduction, a v2 link, a v3 link ─────────────────────────────────────────────────────────


@pytest.fixture
def manager(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    from tests._peer_letters_shared import init_control_state

    root = tmp_path / "data"
    root.mkdir()
    monkeypatch.setenv("OUROBOROS_DATA_DIR", str(root))
    init_control_state(root, enabled=False)
    return peer_ssh_manager._PeerSshManager(root)


def _ssh(monkeypatch: pytest.MonkeyPatch, host: _Host) -> list[str]:
    """Route the manager's one-shot SSH commands to ``host``; return the command texts."""
    commands: list[str] = []

    def run(_alias: str, command: str, **_kw) -> PeerSshCommandResult:
        commands.append(command)
        return host(command)

    monkeypatch.setattr(peer_ssh, "run_ssh_command", run)
    return commands


def _connect(manager) -> PeerLinkError:
    with pytest.raises(PeerLinkError) as refused:
        manager._connect_ssh("pc", label="", own_label=_LABEL, note="", may_start=True, remote_may_start=True)
    return refused.value


_DOOR_CLOSED = _answer(json.dumps({"refusal_code": "peer_door_not_running", "detail": "closed", "status": 503}), "", 1)


def test_connect_sends_a_posix_host_the_same_invite_command_as_before(manager, monkeypatch) -> None:
    """A1, through the real Connect path: green before and after this change."""
    commands = _ssh(monkeypatch, _Host("posix", reply=_DOOR_CLOSED))
    assert _connect(manager).code == "remote_door_not_running"
    assert [command for command in commands if command != PROBE] == [_INVITE_POSIX]


@pytest.mark.parametrize("shell", ["posix", "cmd", "powershell"])
def test_connect_probes_once_and_invites_in_the_remote_shells_form(shell: str, manager, monkeypatch) -> None:
    commands = _ssh(monkeypatch, host := _Host(shell, reply=_DOOR_CLOSED))
    assert _connect(manager).code == "remote_door_not_running"
    assert host.sent == ["probe", shell] and commands[0] == PROBE
    assert (f"--label-b64 {_b64(_LABEL)}" in commands[1]) is (shell != "posix")


def test_connect_to_a_host_whose_shell_is_git_bash_is_refused_before_any_invitation(manager, monkeypatch) -> None:
    _ssh(monkeypatch, host := _Host("git_bash"))
    error = _connect(manager)
    assert (error.code, error.status) == ("remote_shell_unsupported", 422) and host.sent == ["probe"]


def _link_row(root: pathlib.Path, **fields) -> None:
    def write(document: dict) -> None:
        document["links"][LINK] = {"transport": "channel", "channel_role": "opener", "ssh_alias": "pc", **fields}

    peer_link_store.update_registry(root, write)


_V3 = {"invite_version": 3, "remote_door_port": 41000, "peer_door_cert_sha256": "c" * 64}


def _stored_shell(root: pathlib.Path) -> str | None:
    return peer_link_store.read_registry(root)["links"][LINK].get("remote_shell")


def test_a_v2_link_is_never_probed(manager, monkeypatch) -> None:
    """A link with a remote door directory is a macOS or Linux host: one command, also when it fails."""
    _link_row(manager.root, remote_door_dir="/run/user/1000/ouroboros-peer")
    broken = _answer("", "Traceback (most recent call last):\n", 1)
    commands = _ssh(monkeypatch, _Host("posix", reply=broken))
    assert manager._show_peer_link(LINK, "pc") is broken
    assert commands == [_SHOW_POSIX] and _stored_shell(manager.root) is None


def test_a_v3_link_with_a_stored_shell_sends_only_the_command(manager, monkeypatch) -> None:
    _link_row(manager.root, **_V3, remote_shell="cmd")
    _ssh(monkeypatch, host := _Host("cmd"))
    assert manager._show_peer_link(LINK, "pc") is host.reply and host.sent == ["cmd"]


def test_a_v3_link_without_a_stored_shell_is_probed_once_and_remembers_it(manager, monkeypatch) -> None:
    """An invitation pasted by hand reaches no shell until the first remote command."""
    _link_row(manager.root, **_V3)
    _ssh(monkeypatch, host := _Host("powershell"))
    manager._show_peer_link(LINK, "pc")
    manager._show_peer_link(LINK, "pc")
    assert host.sent == ["probe", "powershell", "powershell"] and _stored_shell(manager.root) == "powershell"


def test_a_v3_link_updates_a_stale_stored_shell(manager, monkeypatch) -> None:
    _link_row(manager.root, **_V3, remote_shell="cmd")
    _ssh(monkeypatch, host := _Host("powershell"))
    manager._show_peer_link(LINK, "pc")
    assert host.sent == ["cmd", "probe", "powershell"] and _stored_shell(manager.root) == "powershell"


def test_removing_a_v3_link_there_uses_its_stored_shell(manager, monkeypatch) -> None:
    _link_row(manager.root, **_V3, remote_shell="powershell")
    reply = _answer(json.dumps({"link": {"link_id": LINK, "revoked_at": "2026-12-08T00:00:00+00:00"}}))
    commands = _ssh(monkeypatch, host := _Host("powershell", reply=reply))
    manager._revoke_remote(LINK, "pc")
    assert host.sent == ["powershell"] and f"& $c link revoke {LINK} --json; exit $LASTEXITCODE" in commands[0]


@pytest.mark.parametrize("stderr", [
    "'/bin/sh' is not recognized as an internal or external command,\r\noperable program or batch file.\r\n",
    "The term '/bin/sh' is not recognized as the name of a cmdlet, function, script file, or operable program.\r\n",
], ids=["cmd", "powershell"])
def test_a_shell_that_cannot_read_the_command_is_a_failed_command_not_a_refused_platform(stderr: str) -> None:
    with pytest.raises(PeerLinkError) as failed:
        peer_ssh_manager._parse_remote_cli_result(_answer("", stderr, 1), alias="pc")
    assert (failed.value.code, failed.value.status) == ("remote_cli_failed", 502)
    assert "not recognized" in failed.value.raw_detail


def test_a_remote_refusal_to_host_keeps_its_code_and_says_to_update_there(monkeypatch: pytest.MonkeyPatch) -> None:
    """An older Windows Ouroboros answers ``peer_door_unsupported``: the opener's own sentence, not that version's."""
    reply = _answer(json.dumps({"refusal_code": "peer_door_unsupported", "detail": "old words", "status": 501}), "", 1)
    for windows in (False, True):
        monkeypatch.setattr(peer_channel, "IS_WINDOWS", windows)
        with pytest.raises(PeerLinkError) as refused:
            peer_ssh_manager._parse_remote_cli_result(reply, alias="pc")
        assert (refused.value.code, refused.value.status) == ("peer_door_unsupported", 501)
        assert "pc" in str(refused.value) and "update" in str(refused.value).lower()


@pytest.mark.parametrize("there,code,status", [("peer_door_bind_failed", "remote_door_not_running", 502),
                                               ("peer_door_tls_invalid", "peer_door_tls_invalid", 503)])
def test_a_host_whose_door_cannot_start_is_named(there: str, code: str, status: int) -> None:
    """This computer's own door is refused with the same codes, so a host's are never passed on without its name."""
    reply = _answer(json.dumps({"refusal_code": there, "detail": "what the host found", "status": 503}), "", 1)
    with pytest.raises(PeerLinkError) as refused:
        peer_ssh_manager._parse_remote_cli_result(reply, alias="pc")
    assert (refused.value.code, refused.value.status, refused.value.raw_detail) == (code, status, "what the host found")
    assert "letters door on pc" in str(refused.value)


# ── the real Windows shells ───────────────────────────────────────────────────────────────────────────────────────


def _git_bash() -> str:
    roots = [os.environ.get(name, "") for name in ("ProgramFiles", "ProgramW6432", "LOCALAPPDATA")]
    for path in [pathlib.Path(root) / part for root in roots if root
                 for part in (r"Git\bin\bash.exe", r"Programs\Git\bin\bash.exe")]:
        if path.is_file():
            return str(path)
    return ""


def _windows_shell(name: str) -> tuple[str, str]:
    """``(executable, its option)`` as Win32-OpenSSH starts a ``DefaultShell`` for one command."""
    if name == "cmd":
        return os.environ["COMSPEC"], "/c"
    exe = _git_bash() if name == "git_bash" else shutil.which({"ps51": "powershell.exe", "pwsh7": "pwsh.exe"}[name])
    if not exe:
        reason = f"{name} is not installed here"
        if os.environ.get("OUROBOROS_REQUIRE_REAL_SSHD") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
    return exe, "-c"


def _in_windows_shell(name: str, command: str, env: dict | None = None) -> PeerSshCommandResult:
    exe, option = _windows_shell(name)
    if env is None:  # sshd's sessions do not inherit the module path of the PowerShell that started pytest
        env = {key: value for key, value in os.environ.items() if key.upper() != "PSMODULEPATH"}
    done = subprocess.run(f'"{exe}" {option} "{command}"', capture_output=True, env=env, timeout=120)
    return _answer(done.stdout.decode("utf-8", "replace"), done.stderr.decode("utf-8", "replace"), done.returncode)


@_WINDOWS
@pytest.mark.parametrize("name,expected", [("cmd", "cmd"), ("ps51", "powershell"), ("pwsh7", "powershell"),
                                           ("git_bash", "remote_shell_unsupported")])
def test_live_the_exact_probe_names_each_windows_shell(name: str, expected: str) -> None:
    """A10: the probe string itself, in every shell a Windows sshd can be set to."""
    answer = _in_windows_shell(name, PROBE)
    assert answer.returncode == 0, answer
    try:
        assert _cli().classify_shell(answer, alias="pc") == expected, answer
    except PeerLinkError as refused:
        assert refused.code == expected, answer


_SHIM = "@echo off\r\necho ARGS=%*\r\necho to-stderr 1>&2\r\nexit /b 3\r\n"


def _shim_env(base: pathlib.Path, place: str) -> dict:
    """An environment whose only Ouroboros shim is at ``place`` (``""``: none)."""
    env = {key: os.environ[key] for key in ("SYSTEMROOT", "WINDIR", "COMSPEC", "PATHEXT", "TEMP", "TMP", "USERPROFILE")
           if key in os.environ}
    local, programs, on_path = base / "Local App Data", base / "Program Files (x)", base / "on path"
    for folder in (local, programs, on_path):
        folder.mkdir(parents=True)
    system = pathlib.Path(os.environ["SYSTEMROOT"]) / "System32"
    env.update({"LOCALAPPDATA": str(local), "ProgramFiles": str(programs),
                "PATH": f"{system};{system / 'WindowsPowerShell' / 'v1.0'};{on_path}"})
    folder = {"local": local / "Ouroboros" / "bin", "per_user": local / "Programs" / "Ouroboros" / "bin",
              "machine": programs / "Ouroboros" / "bin", "path": on_path}.get(place)
    if folder is not None:
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "ouroboros.cmd").write_bytes(_SHIM.encode("ascii"))
    return env


@_WINDOWS
@pytest.mark.parametrize("place", ["local", "per_user", "machine", "path"])
@pytest.mark.parametrize("name,shell", [("cmd", "cmd"), ("ps51", "powershell"), ("pwsh7", "powershell")])
def test_live_each_form_runs_the_shim_with_its_arguments_output_and_exit_code(tmp_path: pathlib.Path, name: str,
                                                                              shell: str, place: str) -> None:
    argv = ["link", "invite", "--remote", "--may-start", "--json"]
    answer = _in_windows_shell(name, _cli().remote_command(shell, argv, label=_LABEL), _shim_env(tmp_path, place))
    assert answer.returncode == 3, answer
    assert answer.stdout.strip() == f"ARGS={' '.join(argv)} --label-b64 {_b64(_LABEL)}" and "to-stderr" in answer.stderr


@_WINDOWS
@pytest.mark.parametrize("name,shell", [("cmd", "cmd"), ("ps51", "powershell"), ("pwsh7", "powershell")])
def test_live_each_form_says_when_no_cli_is_installed(tmp_path: pathlib.Path, name: str, shell: str) -> None:
    answer = _in_windows_shell(name, _cli().remote_command(shell, _SHOW), _shim_env(tmp_path, ""))
    assert answer.returncode == 127 and NOT_FOUND in [line.strip() for line in answer.stderr.splitlines()], answer
    assert not _cli().command_form_refused(answer)


@_WINDOWS
@pytest.mark.parametrize("name,wrong", [("cmd", "powershell"), ("cmd", "posix"), ("ps51", "cmd"), ("ps51", "posix"),
                                        ("pwsh7", "cmd"), ("pwsh7", "posix"), ("git_bash", "cmd"),
                                        ("git_bash", "powershell")])
def test_live_a_form_the_shell_cannot_read_is_recognised(tmp_path: pathlib.Path, name: str, wrong: str) -> None:
    """The sign that starts the one new look at a stored shell. ``/bin/sh`` is absent from a plain Windows PATH."""
    answer = _in_windows_shell(name, _cli().remote_command(wrong, _SHOW), _shim_env(tmp_path, "local"))
    assert _cli().command_form_refused(answer), answer
    assert "ARGS=" not in answer.stdout
