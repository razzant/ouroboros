"""OpenSSH argument construction for the peer letter channel."""

from __future__ import annotations

import pathlib
from typing import List


def validate_ssh_alias(alias: str) -> str:
    """Validate an owner SSH alias/host target, rejecting option injection."""
    if not isinstance(alias, str) or not alias or len(alias) > 255 or alias.startswith("-"):
        raise ValueError("SSH alias must be a non-empty string (<=255 chars) not starting with '-'")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in alias):
        raise ValueError("SSH alias must not contain whitespace or control characters")
    return alias


def _control_path(path: pathlib.Path | str) -> str:
    return str(path).replace("%", "%%")


def _foreground_opts(session: str) -> tuple[str, ...]:
    # IgnoreUnknown predates these options (OpenSSH 6.3; RemoteCommand 7.6;
    # SessionType and ForkAfterAuthentication 8.7). Older clients lack the corresponding config too.
    return (
        "IgnoreUnknown=ForkAfterAuthentication,SessionType,RemoteCommand",
        "ForkAfterAuthentication=no",
        f"SessionType={session}",
        "RemoteCommand=none",
        "RequestTTY=no",
    )


def _ssh_opts(*pairs: str) -> List[str]:
    return [tok for item in pairs for tok in ("-o", item)]


def build_master_argv(
    ssh_bin: str,
    *,
    control_socket: pathlib.Path | str,
    alias: str,
    allow_identity_agent: bool = True,
    connect_timeout_sec: float = 10.0,
    server_alive_interval_sec: float = 15.0,
    server_alive_count_max: int = 3,
) -> List[str]:
    """Build the foreground ``ControlMaster`` command with all forwardings cleared."""
    validate_ssh_alias(alias)
    opts = (
        *_foreground_opts("none"),
        "ControlMaster=yes",
        "ControlPersist=no",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        *(("IdentityAgent=none",) if not allow_identity_agent else ()),
        "ForwardX11=no",
        "Tunnel=no",
        "PermitLocalCommand=no",
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "ExitOnForwardFailure=yes",
        "StreamLocalBindUnlink=yes",
        "LogLevel=VERBOSE",
        f"ConnectTimeout={max(1, int(round(connect_timeout_sec)))}",
        f"ServerAliveInterval={max(1, int(round(server_alive_interval_sec)))}",
        f"ServerAliveCountMax={max(1, int(server_alive_count_max))}",
    )
    return [ssh_bin, "-N", "-S", _control_path(control_socket), *_ssh_opts(*opts), alias]


def build_forward_argv(
    ssh_bin: str,
    *,
    control_socket: pathlib.Path | str,
    alias: str,
    direction: str,
    listener: pathlib.Path | str,
    target: pathlib.Path | str,
) -> List[str]:
    """Install one forward on the existing master without reading the owner's config again."""
    validate_ssh_alias(alias)
    if direction not in ("-L", "-R"):
        raise ValueError(f"unsupported forwarding direction: {direction!r}")
    opts = (
        "LogLevel=VERBOSE",
        "ForwardAgent=no",
        "ForwardX11=no",
        "Tunnel=no",
        "PermitLocalCommand=no",
        "BatchMode=yes",
        "ExitOnForwardFailure=yes",
    )
    return [
        ssh_bin,
        "-F",
        "/dev/null",
        "-S",
        _control_path(control_socket),
        *_ssh_opts(*opts),
        "-O",
        "forward",
        direction,
        f"{listener}:{target}",
        alias,
    ]


def build_control_argv(ssh_bin: str, *, control_socket: pathlib.Path | str, action: str, alias: str) -> List[str]:
    """Build a local mux control command (``check`` or ``exit``)."""
    if action not in ("check", "exit"):
        raise ValueError(f"unsupported control action: {action!r}")
    validate_ssh_alias(alias)
    return [ssh_bin, "-F", "/dev/null", "-S", _control_path(control_socket), "-o", "BatchMode=yes", "-O", action, alias]


def build_mux_command_argv(
    ssh_bin: str, *, control_socket: pathlib.Path | str, alias: str, remote_command: str
) -> List[str]:
    """Build a one-shot remote command routed through the existing ``ControlMaster``."""
    validate_ssh_alias(alias)
    # The absence of a mux socket must not turn this command into a fresh login.
    opts = (
        "ProxyCommand=false",
        "LogLevel=VERBOSE",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        "ForwardX11=no",
        "Tunnel=no",
        "PermitLocalCommand=no",
        "BatchMode=yes",
    )
    return [
        ssh_bin,
        "-F",
        "/dev/null",
        "-S",
        _control_path(control_socket),
        *_ssh_opts(*opts),
        alias,
        "--",
        remote_command,
    ]


def build_oneshot_command_argv(
    ssh_bin: str,
    *,
    alias: str,
    remote_command: str,
    allow_identity_agent: bool = True,
    connect_timeout_sec: float = 10.0,
) -> List[str]:
    """Build a standalone one-shot SSH command (e.g. initial ``link invite --remote``)."""
    validate_ssh_alias(alias)
    opts = (
        *_foreground_opts("default"),
        "ControlMaster=no",
        "ControlPath=none",
        "ControlPersist=no",
        "ClearAllForwardings=yes",
        "ForwardAgent=no",
        *(("IdentityAgent=none",) if not allow_identity_agent else ()),
        "ForwardX11=no",
        "Tunnel=no",
        "PermitLocalCommand=no",
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        f"ConnectTimeout={max(1, int(round(connect_timeout_sec)))}",
    )
    return [ssh_bin, *_ssh_opts(*opts), alias, "--", remote_command]
