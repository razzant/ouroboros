"""``ouroboros link …`` on another computer over SSH: the command in its shell's syntax, and the answer's meaning.

sshd hands a one-shot command to the account's shell. macOS and Linux get the POSIX wrapper this product has always
sent. A Windows sshd runs ``cmd.exe`` or what ``DefaultShell`` names, so a new introduction first asks which shell
answers (``SHELL_PROBE``) and the link remembers it. Nothing here starts a process: callers pass the function that
runs one command there.
"""
from __future__ import annotations

import base64
import json
import logging
import re
import shlex
from typing import Any, Callable, Mapping, Sequence

from ouroboros import peer_channel, peer_ssh
from ouroboros.peer_link_store import PeerLinkError, update_registry
from ouroboros.peer_ssh_exec import (
    REASON_AUTH_REQUIRED,
    REASON_COMMAND_TIMEOUT,
    REASON_FORWARDING_REFUSED,
    REASON_HOST_KEY_FAILED,
    REASON_HOST_UNREACHABLE,
    REASON_INVALID_CONFIG,
    REASON_PEER_CERT_MISMATCH,
    REASON_PEER_DOOR_UNSHAREABLE,
    REASON_PLATFORM_UNSUPPORTED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_SESSION_CLOSED,
    REASON_SESSION_HUNG,
    REASON_SOCKET_PATH_TOO_LONG,
    REASON_SSH_CONFIG_FORWARDS,
    REASON_SSH_CONTAINMENT_FAILED,
    REASON_SSH_NOT_FOUND,
    REASON_SSH_TOO_OLD,
    PeerSshCommandResult,
)

log = logging.getLogger(__name__)

POSIX, CMD, POWERSHELL = "posix", "cmd", "powershell"
REMOTE_SHELLS = (POSIX, CMD, POWERSHELL)
# One harmless line every shell can read. Each expands only its own variables, so the answer names the shell.
SHELL_PROBE = "echo OURO_SHELL %COMSPEC% $PSHOME $COMSPEC $OS"
LABEL_MAX_BYTES = 512  # UTF-8 bytes ``link invite --label-b64`` takes
# Windows Server 2025 (OpenSSH 9.5) delivered 6970 characters to cmd.exe and 7007 to PowerShell; it refused 8359 and 8396.
MAX_COMMAND_CHARS = 6000

_CLI_NOT_FOUND = "ouroboros_cli_not_found"
_TOKEN = re.compile(r"[A-Za-z0-9_-]+")
_LINK_ID = re.compile(r"[0-9a-f]{32}")
_CMD_ANSWER = re.compile(r"OURO_SHELL [A-Z]:\\.*\\cmd\.exe \$PSHOME \$COMSPEC \$OS", re.IGNORECASE)
_DRIVE_PATH = re.compile(r"[A-Za-z]:\\")
_DOOR_UNSHAREABLE = ("Windows networking on this computer will not let ssh.exe keep the letters door open, so it was "
                     "not started. A network add-on (an older VPN, firewall or antivirus layer) can cause this: update "
                     "or remove it, then try again.")


class RemoteShellUnsupported(PeerLinkError):
    """A Windows sshd whose shell is Git Bash (or another MSYS shell), which rewrites the arguments of Windows programs."""

    subreason = "git_bash_default_shell"

    def __init__(self, alias: str) -> None:
        super().__init__(
            "remote_shell_unsupported",
            f"SSH on {alias} opens Git Bash, which changes the arguments of Windows programs. Set the OpenSSH DefaultShell "
            f"there to cmd.exe or PowerShell. An invitation created on {alias} and pasted here links once, but when that "
            f"Ouroboros starts again its letters door takes a new port, which only this command over SSH can find: "
            f"until then the link waits for that setting or a new invitation.",
            422,
            raw_detail=self.subreason,
        )


def classify_shell(answer: PeerSshCommandResult, *, alias: str) -> str:
    """The shell that answered ``SHELL_PROBE``: ``cmd.exe`` fills in ``%COMSPEC%``; PowerShell prints one argument a line
    and fills in ``$PSHOME`` (on Windows, a drive path); either is named so whatever the exit status, since a profile or
    AutoRun script can fail after the echo. Git Bash fills in ``$COMSPEC`` and ``$OS`` and is refused after a probe that
    succeeded. Every other answer, an unreadable one included, is a host that gets the POSIX command."""
    lines = [line.strip() for line in (answer.stdout or "").splitlines() if line.strip()]
    at = next((n for n, line in enumerate(lines) if line.split()[0] == "OURO_SHELL"), None)  # after a login banner
    if at is None:
        return POSIX
    first, after = lines[at], lines[at + 1:at + 3]
    if _CMD_ANSWER.fullmatch(first):
        return CMD
    if first == "OURO_SHELL" and len(after) == 2 and after[0] == "%COMSPEC%" and _DRIVE_PATH.match(after[1]):
        return POWERSHELL
    if (answer.returncode == 0 and first.startswith("OURO_SHELL %COMSPEC% ")
            and first.lower().endswith(("cmd.exe", "windows_nt"))):
        raise RemoteShellUnsupported(alias)
    return POSIX


def remote_command(shell: str, subargs: Sequence[str], *, label: str = "") -> str:
    """``ouroboros <subargs>`` for ``shell``, ``label`` last. The POSIX form quotes any text. A Windows form quotes
    nothing: it takes plain tokens only, and the label crosses as base64url (``ValueError`` for anything else)."""
    if shell == POSIX:
        return _remote_cli_cmd([*subargs, f"--label={label}"] if label else subargs)
    if shell not in REMOTE_SHELLS:
        raise ValueError(f"unknown remote shell {shell!r}")
    args = list(subargs)
    if label:
        raw = label.encode("utf-8")
        if len(raw) > LABEL_MAX_BYTES:
            raise ValueError(f"a label for a Windows host must fit in {LABEL_MAX_BYTES} UTF-8 bytes")
        args += ["--label-b64", base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")]
    if not args or any(not isinstance(arg, str) or not _TOKEN.fullmatch(arg) for arg in args):
        raise ValueError("a Windows remote command takes only letters, digits, '-' and '_'")
    if args[1:2] and args[1] in ("show", "confirm", "revoke") and not _LINK_ID.fullmatch("".join(args[2:3])):
        raise ValueError("a link id is 32 lowercase hexadecimal digits")
    text = (_cmd_form if shell == CMD else _powershell_form)(" ".join(args))
    if len(text) > MAX_COMMAND_CHARS:
        raise ValueError("the remote command is too long for a Windows shell")
    return text


def _cmd_form(tail: str) -> str:
    """``cmd.exe``: the installed shims in order, then ``PATH``; the last command's exit code is the session's."""
    shims = (r"%LOCALAPPDATA%\Ouroboros\bin\ouroboros.cmd", r"%LOCALAPPDATA%\Programs\Ouroboros\bin\ouroboros.cmd",
             r"%ProgramFiles%\Ouroboros\bin\ouroboros.cmd")
    return "".join(f'if exist "{shim}" ("{shim}" {tail}) else ' for shim in shims) + (
        f"(where /q ouroboros.cmd 2>nul & if not errorlevel 1 (ouroboros.cmd {tail}) else "
        f"(where /q ouroboros.exe 2>nul & if not errorlevel 1 (ouroboros.exe {tail}) else "
        f"(>&2 echo {_CLI_NOT_FOUND}& exit 127)))")


def _powershell_form(tail: str) -> str:
    """Windows PowerShell 5.1 and PowerShell 7: the same order. sshd passes the command inside double quotes, so it
    contains none."""
    return (
        "$c = $null; foreach ($s in @('Ouroboros\\bin\\ouroboros.cmd', 'Programs\\Ouroboros\\bin\\ouroboros.cmd')) { "
        "if (-not $c -and $env:LOCALAPPDATA) { $p = Join-Path $env:LOCALAPPDATA $s; "
        "if (Test-Path -LiteralPath $p) { $c = $p } } }; "
        "if (-not $c -and $env:ProgramFiles) { $p = Join-Path $env:ProgramFiles 'Ouroboros\\bin\\ouroboros.cmd'; "
        "if (Test-Path -LiteralPath $p) { $c = $p } }; "
        "if (-not $c) { $g = Get-Command -Name ouroboros.cmd, ouroboros.exe -CommandType Application "
        "-ErrorAction SilentlyContinue | Select-Object -First 1; if ($g) { $c = $g.Source } }; "
        f"if ($c) {{ & $c {tail}; exit $LASTEXITCODE }} else {{ "
        f"[Console]::Error.WriteLine('{_CLI_NOT_FOUND}'); exit 127 }}")


def command_form_refused(res: PeerSshCommandResult) -> bool:
    """Whether the shell there, not the CLI, answered a command: a failed exit with no JSON and no word about a missing
    CLI. Shells say the rest in the computer's language, so its wording is not read."""
    if res.reason or res.timed_out or getattr(res, "overflow", False) or res.returncode == 0:
        return False
    if any(line.strip() == _CLI_NOT_FOUND for line in (res.stderr or "").splitlines()):
        return False
    return _extract_json_dict(res.stdout) is None


def run_link_command(run: Callable[[str], PeerSshCommandResult], subargs: Sequence[str], *, alias: str, shell: str = "",
                     label: str = "") -> tuple[PeerSshCommandResult, str]:
    """``(result, shell)`` of one ``ouroboros link …`` there. An unknown ``shell`` is probed first. A known one is asked
    again only when it could not read the command, and the command is repeated only when another shell answers:
    in the same shell it may have run. A probe SSH could not carry is the result of an unknown shell's command."""
    first = run(remote_command(shell, subargs, label=label)) if shell else None
    if first is not None and not command_form_refused(first):
        return first, shell
    answer = run(SHELL_PROBE)
    if answer.reason or answer.timed_out or getattr(answer, "overflow", False):
        return (answer, "") if first is None else (first, shell)
    now = classify_shell(answer, alias=alias)
    if first is not None and now == shell:
        return first, shell
    return run(remote_command(now, subargs, label=label)), now


def run_for_link(root: Any, link_id: str, row: Mapping[str, Any], run: Callable[[str], PeerSshCommandResult],
                 subargs: Sequence[str], *, alias: str) -> PeerSshCommandResult:
    """One ``ouroboros link …`` at the host of a recorded link. A v2 host is macOS or Linux by its invitation: always the
    POSIX form, never a probe. A v3 link keeps the shell that answered, and replaces it when another one answers; a lost
    write only costs the next command one more probe."""
    if row.get("invite_version") != 3:
        return run(_remote_cli_cmd(subargs))
    stored = row.get("remote_shell") if row.get("remote_shell") in REMOTE_SHELLS else ""
    result, shell = run_link_command(run, subargs, alias=alias, shell=stored)

    def remember(document: dict) -> None:
        if (held := document["links"].get(link_id)) is not None:
            held["remote_shell"] = shell

    if shell and shell != stored:
        try:
            update_registry(root, remember)
        except PeerLinkError:
            log.debug("the shell of linked host %s was not stored", link_id, exc_info=True)
    return result


def _remote_cli_cmd(subargs: Sequence[str]) -> str:
    """Build an injection-safe ``/bin/sh -c`` wrapper locating ``ouroboros`` on minimal SSH PATH."""
    if not subargs or any(not isinstance(arg, str) or not arg or "\x00" in arg for arg in subargs):
        raise ValueError("remote CLI arguments must be non-empty strings without NUL bytes")
    quoted = " ".join(shlex.quote(arg) for arg in subargs)
    inner = (
        'PATH="$HOME/.local/bin:$HOME/bin:/opt/homebrew/bin:/usr/local/bin:$PATH"; '
        'if command -v ouroboros >/dev/null 2>&1; then BIN="$(command -v ouroboros)"; '
        'elif [ -x "$HOME/Ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/.venv/bin/ouroboros"; '
        'elif [ -x "$HOME/ouroboros/.venv/bin/ouroboros" ]; then BIN="$HOME/ouroboros/.venv/bin/ouroboros"; '
        'elif [ -x "$HOME/Ouroboros/venv/bin/ouroboros" ]; then BIN="$HOME/Ouroboros/venv/bin/ouroboros"; '
        'else echo "ouroboros_cli_not_found" >&2; exit 127; fi; '
        f'exec "$BIN" {quoted}'
    )
    return f"/bin/sh -c {shlex.quote(inner)}"


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    """Decode the last top-level JSON object (single- or multi-line) even after shell login banners."""
    raw = (text or "").strip()
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass
    decoder = json.JSONDecoder()
    best: dict[str, Any] | None = None
    best_end = -1
    idx = raw.find("{")
    while idx != -1:
        try:
            obj, end = decoder.raw_decode(raw, idx)
            if isinstance(obj, dict) and end >= best_end:
                best, best_end = obj, end
                idx = raw.find("{", end)
                continue
        except ValueError:
            pass
        idx = raw.find("{", idx + 1)
    return best


def _ssh_failure_to_link_error(reason: str, subreason: str, detail: str, *, alias: str) -> PeerLinkError:
    """Map a ``PeerSshHolder`` or ``run_ssh_command`` failure into a plain owner sentence + raw ``ssh_detail``."""
    who = alias or "remote host"
    raw = (detail or "").strip()
    shell, known_hosts = ("PowerShell", r"%USERPROFILE%\.ssh\known_hosts") if peer_channel.IS_WINDOWS else (
        "Terminal", "~/.ssh/known_hosts")
    if reason == REASON_PLATFORM_UNSUPPORTED:
        return PeerLinkError("peer_door_unsupported", "This system cannot open cross-machine SSH links.", 501,
                             raw_detail=raw)
    if reason == REASON_SSH_NOT_FOUND:
        return PeerLinkError("ssh_not_found", "Install the Windows OpenSSH Client (ssh.exe), then try again."
                             if peer_channel.IS_WINDOWS else "The ssh command was not found on this computer.",
                             503, raw_detail=raw)
    if reason == REASON_SSH_CONFIG_FORWARDS and subreason == "forwards_unconfirmed":
        return PeerLinkError("ssh_config_forwards", f"Could not confirm which port forwards SSH opened for {who}, so "
                             "the channel was not opened.", 400, raw_detail=raw)
    if reason == REASON_SSH_CONFIG_FORWARDS:
        return PeerLinkError("ssh_config_forwards", f"Your SSH config adds port forwards for {who}; use a host entry "
                             "without LocalForward, RemoteForward or DynamicForward.", 400, raw_detail=raw)
    if reason == REASON_SSH_CONTAINMENT_FAILED:
        return PeerLinkError("ssh_containment_failed", "Windows could not contain ssh.exe, so it was not started.",
                             503, raw_detail=raw)
    if reason == REASON_PEER_DOOR_UNSHAREABLE:
        return PeerLinkError("peer_door_unshareable", _DOOR_UNSHAREABLE, 503, raw_detail=raw)
    if reason == REASON_SSH_TOO_OLD:  # the sentence names the version found, 7.7 and how to update
        return PeerLinkError("ssh_too_old", raw or "Update the Windows OpenSSH Client to 7.7 or later, then try again.",
                             503, raw_detail=raw)
    if REASON_PEER_CERT_MISMATCH in (reason, subreason):
        return PeerLinkError("peer_cert_mismatch", f"The letters door on {who} has another certificate than its "
                             "invitation named. Introduce that Ouroboros again.", 502, raw_detail=raw)
    if reason == REASON_SOCKET_PATH_TOO_LONG:
        return PeerLinkError("socket_path_too_long", "Data folder path exceeds the 103-byte SSH Unix socket limit.", 400, raw_detail=raw)
    if reason == REASON_INVALID_CONFIG:
        if subreason == "channel_session_exhausted":
            return PeerLinkError(subreason, "Introduce the linked Ouroboros again.", 409, raw_detail=raw)
        return PeerLinkError("invalid_ssh_alias", f"Enter a valid SSH host name for {who}.", 400, raw_detail=raw)
    if reason == REASON_AUTH_REQUIRED:
        return PeerLinkError(
            "auth_required",
            f"SSH to {who} needs your sign-in. Run `ssh {who}` in {shell} to unlock your key, then try again."
            + (" A key with a passphrase needs the ssh-agent service running." if peer_channel.IS_WINDOWS else ""),
            401,
            raw_detail=raw,
        )
    if reason == REASON_HOST_KEY_FAILED:
        if subreason == "changed":
            return PeerLinkError(
                "host_key_failed",
                f"SSH host key for {who} changed — stopped for safety. Check {known_hosts}, then try again.",
                502,
                raw_detail=raw,
            )
        return PeerLinkError(
            "host_key_failed",
            f"{who} is not in {known_hosts} yet. Connect once with `ssh {who}` in {shell}, then try again.",
            502,
            raw_detail=raw,
        )
    if reason == REASON_REMOTE_DOOR_UNREACHABLE:
        return PeerLinkError(
            "remote_door_unreachable",
            f"Ouroboros on {who} is not running or its letters door is closed.",
            502,
            raw_detail=raw,
        )
    if reason == REASON_FORWARDING_REFUSED:
        if subreason in ("disabled", "return_port_refused"):
            return PeerLinkError(
                "forwarding_refused",
                f"{who} refused SSH forwarding (AllowTcpForwarding or AllowStreamLocalForwarding).",
                502,
                raw_detail=raw,
            )
        return PeerLinkError(
            "forwarding_refused",
            f"Could not open the SSH letter forward to {who}.",
            502,
            raw_detail=raw,
        )
    if reason == REASON_COMMAND_TIMEOUT:
        return PeerLinkError("host_unreachable", f"SSH connection to {who} timed out.", 504, raw_detail=raw)
    if reason in (REASON_HOST_UNREACHABLE, REASON_SESSION_HUNG, REASON_SESSION_CLOSED):
        return PeerLinkError("host_unreachable", f"Cannot reach {who} over SSH.", 502, raw_detail=raw)
    return PeerLinkError(reason or "host_unreachable", f"SSH to {who} failed.", 502, raw_detail=raw)


def _remote_code_unreadable(alias: str) -> PeerLinkError:
    return PeerLinkError("remote_code_unreadable", f"Ouroboros on {alias} did not return a readable code.", 502)


def _is_peer_code(code: Any) -> bool:
    return isinstance(code, str) and len(code) == 6 and code.isascii() and code.isdecimal()


def _parse_remote_cli_result(
    res: PeerSshCommandResult, *, alias: str, reading_code: bool = False,
) -> dict[str, Any]:
    """Parse remote ``ouroboros link ... --json`` output or raise a typed owner-readable refusal."""
    stderr = (res.stderr or "").strip()[-2000:]
    if getattr(res, "overflow", False):
        raise PeerLinkError("remote_cli_output_too_large", f"Remote command on {alias} returned too much output.",
                            502, raw_detail=stderr)
    if res.timed_out:
        raise _ssh_failure_to_link_error(REASON_COMMAND_TIMEOUT, "", stderr, alias=alias)
    if res.reason:
        failure = peer_ssh.classify_ssh_failure(res.stderr, returncode=255) if res.returncode == 255 else None
        sub = failure.subreason if failure is not None and failure.reason == res.reason else ""
        detail = (failure.detail if failure is not None else "") or stderr
        raise _ssh_failure_to_link_error(res.reason, sub, detail[-2000:], alias=alias)
    if res.returncode == 127 or "ouroboros_cli_not_found" in (res.stderr or ""):
        raise PeerLinkError(
            "remote_cli_not_found",
            f"Ouroboros CLI was not found on {alias}; install it on PATH or use «I have an invitation» manually.",
            502,
        )
    data = _extract_json_dict(res.stdout)
    refusal = str(data.get("refusal_code") or data.get("error") or "") if data else ""
    if refusal == "response_interrupted":
        raise PeerLinkError(
            "response_interrupted",
            f"Connection to Ouroboros on {alias} was interrupted before its reply finished; "
            "check its status before retrying.",
            502,
            raw_detail=str(data.get("detail") or stderr).strip()[:300],
        )
    if refusal == "server_unreachable":
        raise PeerLinkError("remote_server_unreachable", f"Ouroboros on {alias} is not running.", 502)
    if refusal == "peer_door_unsupported":  # an older Ouroboros there; its own words may no longer be true here
        raise PeerLinkError(refusal, f"Ouroboros on {alias} cannot host this link; update it there, then try again.", 501,
                            raw_detail=str(data.get("detail") or data.get("error") or ""))
    if refusal == "peer_door_not_running":
        raise PeerLinkError("remote_door_not_running", f"The letters door on {alias} is not running.", 502)
    if refusal == "peer_door_bind_failed":  # this code and the next are also this computer's own door's: name the host
        raise PeerLinkError("remote_door_not_running", f"The letters door on {alias} is not running.", 502,
                            raw_detail=str(data.get("detail") or ""))
    if refusal == "peer_door_tls_invalid":
        raise PeerLinkError(refusal, f"The key of the letters door on {alias} cannot be used.", 503,
                            raw_detail=str(data.get("detail") or ""))
    if refusal:
        detail = str(data.get("detail") or data.get("error") or refusal)
        raw_status = data.get("status")
        status = {"peer_door_dir_invalid": 503, "link_unknown": 401}.get(refusal)
        if status is None:
            status = raw_status if type(raw_status) is int and 400 <= raw_status < 600 else 502
        raise PeerLinkError(refusal, detail, status)
    if res.returncode != 0:
        raise PeerLinkError("remote_cli_failed", f"Remote command on {alias} failed.", 502, raw_detail=stderr)
    if data is None:
        if reading_code:
            raise _remote_code_unreadable(alias)
        raise PeerLinkError("remote_cli_failed", f"Ouroboros on {alias} returned an unreadable response.", 502)
    return data
