"""OpenSSH argument construction for the peer letter channel."""

from __future__ import annotations

import pathlib
import re
from typing import List, Optional, Tuple

_LOOPBACK_END = re.compile(r"127\.0\.0\.1:(0|[1-9][0-9]{0,4})")


def validate_ssh_alias(alias: str) -> str:
    """Validate an owner SSH alias/host target, rejecting option injection."""
    if not isinstance(alias, str) or not alias or len(alias) > 255 or alias.startswith("-"):
        raise ValueError("SSH alias must be a non-empty string (<=255 chars) not starting with '-'")
    if any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in alias):
        raise ValueError("SSH alias must not contain whitespace or control characters")
    return alias


def loopback_end(text: str, *, allocate: bool = False) -> str:
    """A TCP end of a v3 forward: the literal ``127.0.0.1`` and a port number. A name, ``::1`` or ``*`` could listen or
    connect elsewhere. ``allocate`` admits port 0, which asks sshd to choose the port of ``-R``."""
    found = _LOOPBACK_END.fullmatch(text) if isinstance(text, str) else None
    if found is None or not (0 if allocate else 1) <= int(found.group(1)) < 65536:
        raise ValueError("a TCP end of a letter forward must be 127.0.0.1 and a port number")
    return text


def _port(value: int) -> int:
    if type(value) is not int or not 0 < value < 65536:
        raise ValueError("forward ports must be integers in 1..65535")
    return value


def _control_path(path: pathlib.Path | str) -> str:
    return str(path).replace("%", "%%")


def _foreground_opts(session: str, *ignore_too: str, client: Optional[Tuple[int, int]] = None) -> tuple[str, ...]:
    # IgnoreUnknown predates these options (OpenSSH 6.3; RemoteCommand 7.6;
    # SessionType and ForkAfterAuthentication 8.7). Older clients lack the corresponding config too.
    # A known Windows client version gets only the options its readconf.c knows and no IgnoreUnknown of ours:
    # OpenSSH keeps the first IgnoreUnknown, so ours would replace the owner's (e.g. for UseKeychain).
    if client is not None:
        return (*(("ForkAfterAuthentication=no", f"SessionType={session}") if client >= (8, 7) else ()),
                "RemoteCommand=none", "RequestTTY=no")
    return (
        ",".join(("IgnoreUnknown=ForkAfterAuthentication", "SessionType", "RemoteCommand", *ignore_too)),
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
    """Install one forward on the existing master without reading the owner's config again. Each end is a Unix socket
    path or, for a v3 link, a :func:`loopback_end`; only the listener of ``-R`` may leave its port to sshd."""
    validate_ssh_alias(alias)
    if direction not in ("-L", "-R"):
        raise ValueError(f"unsupported forwarding direction: {direction!r}")
    for end, allocate in ((listener, direction == "-R"), (target, False)):
        if not str(end).startswith("/"):
            loopback_end(str(end), allocate=allocate)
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
    client_version: Optional[Tuple[int, int]] = None,
) -> List[str]:
    """Build a standalone one-shot SSH command (e.g. initial ``link invite --remote``)."""
    validate_ssh_alias(alias)
    opts = (
        *_foreground_opts("default", client=client_version),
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


def _windows_remote_path(path: str, label: str) -> str:
    # The remote end stays a POSIX path on the Linux/macOS peer; a colon would split the forward spec.
    if not isinstance(path, str) or not path.startswith("/") or any(ch == ":" or ord(ch) < 32 or ord(ch) == 127
                                                                   for ch in path):
        raise ValueError(f"{label} must be an absolute POSIX path without ':' or control characters")
    return path


def build_windows_tunnel_argv(
    ssh_bin: str,
    *,
    alias: str,
    local_port: int,
    remote_door_sock: str,
    remote_return_sock: str,
    local_door_port: int,
    allow_identity_agent: bool = True,
    connect_timeout_sec: float = 10.0,
    server_alive_interval_sec: float = 15.0,
    server_alive_count_max: int = 3,
    client_version: Optional[Tuple[int, int]] = None,
) -> List[str]:
    """Windows opener: one foreground ``ssh.exe`` carrying exactly the two letter forwards on its command line.

    ``-L 127.0.0.1:<local_port>:<remote door.sock>`` and ``-R <remote r-<link16>-<session>.sock>:127.0.0.1:<door>``
    (Win32 OpenSSH has no ControlMaster). ``ClearAllForwardings=no`` keeps these two; forwards from the owner's
    config are refused beforehand (``ssh -G``) and audited from ``-v`` output. ``ExitOnForwardFailure=no`` lets the
    holder classify a refused ``-R`` after probing ``-L``; no ``StreamLocalBindUnlink`` (client-only, ignored by
    sshd's ``-R``), so every rise uses a fresh remote session path. ``-v`` (debug1) is what prints the forward
    lines and ``remote forward success/failure`` the holder audits; ``LogLevel=VERBOSE`` would hide them.
    """
    opts = _windows_tunnel_opts(allow_identity_agent, connect_timeout_sec, server_alive_interval_sec,
                                server_alive_count_max, client_version)
    return _windows_tunnel(ssh_bin, alias, opts, local_port=local_port, local_door_port=local_door_port,
                           remote_door=_windows_remote_path(remote_door_sock, "remote_door_sock"),
                           remote_return=_windows_remote_path(remote_return_sock, "remote_return_sock"))


def build_windows_tls_tunnel_argv(
    ssh_bin: str,
    *,
    alias: str,
    local_port: int,
    remote_door_port: int,
    local_door_port: int,
    allow_identity_agent: bool = True,
    connect_timeout_sec: float = 10.0,
    server_alive_interval_sec: float = 15.0,
    server_alive_count_max: int = 3,
    client_version: Optional[Tuple[int, int]] = None,
) -> List[str]:
    """The same ``ssh.exe`` for a v3 host: ``-L 127.0.0.1:<local_port>:127.0.0.1:<remote_door_port>`` and
    ``-R 127.0.0.1:0:127.0.0.1:<door>``, whose port the host's sshd chooses and ``-v`` reports."""
    opts = _windows_tunnel_opts(allow_identity_agent, connect_timeout_sec, server_alive_interval_sec,
                                server_alive_count_max, client_version)
    return _windows_tunnel(ssh_bin, alias, opts, local_port=local_port, local_door_port=local_door_port,
                           remote_door=f"127.0.0.1:{_port(remote_door_port)}", remote_return="127.0.0.1:0")


def _windows_tunnel(ssh_bin: str, alias: str, opts: tuple[str, ...], *, local_port: int, remote_door: str,
                    remote_return: str, local_door_port: int) -> List[str]:
    validate_ssh_alias(alias)
    if _port(local_port) == _port(local_door_port):
        raise ValueError("the channel port must differ from the letters door port")
    return [ssh_bin, "-N", "-T", "-v", *_ssh_opts(*opts), "-L", f"127.0.0.1:{local_port}:{remote_door}",
            "-R", f"{remote_return}:127.0.0.1:{local_door_port}", alias]


def _windows_tunnel_opts(allow_identity_agent: bool, connect_timeout_sec: float, server_alive_interval_sec: float,
                         server_alive_count_max: int, client: Optional[Tuple[int, int]] = None) -> tuple[str, ...]:
    return (
        *_foreground_opts("none", "LogVerbose", client=client),  # LogVerbose 8.5
        # wins over the owner's file (the first value obtained): its tags change the -v lines
        *(("LogVerbose=none",) if client is None or client >= (8, 5) else ()),
        "ControlMaster=no",
        "ControlPath=none",
        "ControlPersist=no",
        "ClearAllForwardings=no",
        "ForwardAgent=no",
        *(("IdentityAgent=none",) if not allow_identity_agent else ()),
        "ForwardX11=no",
        "Tunnel=no",
        "PermitLocalCommand=no",
        "BatchMode=yes",
        "StrictHostKeyChecking=yes",
        "ExitOnForwardFailure=no",
        f"ConnectTimeout={max(1, int(round(connect_timeout_sec)))}",
        f"ServerAliveInterval={max(1, int(round(server_alive_interval_sec)))}",
        f"ServerAliveCountMax={max(1, int(server_alive_count_max))}",
    )


def build_ssh_config_dump_argv(ssh_bin: str, *, alias: str, allow_identity_agent: bool = True,
                               connect_timeout_sec: float = 10.0, server_alive_interval_sec: float = 15.0,
                               server_alive_count_max: int = 3,
                               client_version: Optional[Tuple[int, int]] = None) -> List[str]:
    """``ssh -G`` for ``alias`` with the Windows tunnel's own options, without connecting: the forwards it lists
    are exactly those the tunnel would carry (the first value wins, so a configured ``ClearAllForwardings yes``
    cannot hide a ``LocalForward`` the tunnel's ``ClearAllForwardings=no`` would still open)."""
    validate_ssh_alias(alias)
    return [ssh_bin, "-G", *_ssh_opts(*_windows_tunnel_opts(allow_identity_agent, connect_timeout_sec,
                                                            server_alive_interval_sec, server_alive_count_max,
                                                            client_version)),
            alias]
