"""The SSH session of a v3 link: two forwards over ``127.0.0.1`` between two TLS letters doors.

``-L`` leads to the host's TLS door, and nothing else is forwarded before its pinned certificate answered there.
``-R 127.0.0.1:0`` leads back to this installation's TLS door; the host's sshd chooses its port, which ssh reports and
this session keeps as its ``remote_end``. Everything else is the supervision of the v2 holders: macOS and Linux keep a
ControlMaster and Unix sockets on this side (:class:`PosixTlsHolder`); on Windows one ``ssh.exe`` asks for both forwards
at once and is published only after the certificate and both ``-R`` lines were read (:class:`WindowsTlsHolder`).

The host's door takes another port whenever that Ouroboros starts. When the known port did not present the pinned
certificate, the holder of a confirmed link asks the host over SSH (``ouroboros link door``) and follows the same
certificate to its new port. Another certificate stops the link until its owner introduces that Ouroboros again.
"""
from __future__ import annotations

import logging
import pathlib
from dataclasses import replace
from typing import Any, List, Optional, Tuple

from ouroboros import peer_channel_tls, peer_remote_cli, peer_ssh, peer_tls, peer_win_ssh
from ouroboros import peer_ssh_exec as _exec
from ouroboros.install_identity import acting_as
from ouroboros.peer_link_store import PeerLinkError, read_registry
from ouroboros.peer_opener_tls import HostDoor, move_host_door, named_door
from ouroboros.peer_ssh_argv import build_oneshot_command_argv, build_windows_tls_tunnel_argv, loopback_end
from ouroboros.peer_ssh_exec import PeerSshCommandResult, PeerSshFailure, PeerSshSession
from ouroboros.utils import utc_now_iso

log = logging.getLogger(__name__)

_ASK_TIMEOUT_SEC = 15.0
_ANY_PORT = f"{peer_tls.LOOPBACK}:0"  # the port of -R is sshd's choice


class _TlsForwards:
    """What a v3 session changes in a holder of either system; mixed in before that holder."""

    def __init__(self, *, remote_door_dir: HostDoor, **options: Any) -> None:
        super().__init__(remote_door_dir="", **options)  # a v3 host has no directory
        self._host_door = remote_door_dir
        self._own_door: dict[str, Any] = {}  # this installation's running TLS door (``ensure_tls_door_running``)

    def _checked_remote_door(self) -> str:
        if named_door(self._host_door.port, self._host_door.cert_sha256) is None:
            raise ValueError("the host's letters door is not named by a port and a certificate")
        return ""

    def _establish_rise(self) -> Tuple[Any, Any, Any, Any, Optional[PeerSshFailure]]:
        from ouroboros.peer_door import ensure_tls_door_running

        try:
            self._own_door = ensure_tls_door_running(self._drive_root)
        except PeerLinkError as exc:
            return None, None, None, None, PeerSshFailure(_exec.REASON_SESSION_CLOSED, exc.code, str(exc),
                                                          occurred_at=utc_now_iso())
        rise = super()._establish_rise()
        failure = rise[4]
        if (failure is None or failure.reason != _exec.REASON_REMOTE_DOOR_UNREACHABLE
                or self._on_up is None  # still being introduced: the invitation named the port a moment ago
                or self._current_proc is not None or self._should_exit()):
            return rise
        if (told := self._follow_host_door(failure)) is not None:
            return None, None, None, None, told
        return super()._establish_rise()

    def _follow_host_door(self, failure: PeerSshFailure) -> Optional[PeerSshFailure]:
        """Ask the host where its door listens now. ``None``: the pinned certificate has another port, recorded and used
        from now on. Otherwise what this attempt reports: ``failure``, retried as ever, or the changed certificate."""
        root, link_id, alias, known = self._drive_root, self._raw_link_id, self._raw_alias, self._host_door
        try:
            with acting_as(root):
                row = read_registry(root)["links"].get(link_id)
                if not isinstance(row, dict) or row.get("revoked_at"):
                    return failure
                answer = peer_remote_cli._parse_remote_cli_result(peer_remote_cli.run_for_link(
                    root, link_id, row, self._run_there, ["link", "door", "--json"], alias=alias), alias=alias)
                now = named_door(answer.get("door_port"), answer.get("door_cert_sha256"))
                if now == known and now.port != known.port and move_host_door(root, link_id, now):
                    log.info("peer-ssh %s: the host's letters door moved to port %s", self._link16, now.port)
                    self._host_door = now
                    return None
        except PeerLinkError as exc:
            log.debug("peer-ssh %s: the host did not say where its letters door is (%s)", self._link16, exc.code)
            # Either needs the host's owner, so it is named; the door itself is still only unreachable.
            return (replace(failure, subreason=exc.code, detail=str(exc))
                    if exc.code in ("remote_shell_unsupported", "remote_cli_not_found") else failure)
        if now is None or now == known:
            return failure
        return PeerSshFailure(_exec.REASON_PEER_CERT_MISMATCH, "", f"the letters door on {alias} reports certificate "
                              f"{now.cert_sha256[:16]}…; this link was made with {known.cert_sha256[:16]}…",
                              occurred_at=utc_now_iso())

    def _ssh_client(self) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        return self._resolve_ssh_executable(), None

    def _run_there(self, command: str) -> PeerSshCommandResult:
        """One command at the host over a sign-in of its own: no session is up. It stops with this holder."""
        ssh_bin, version = self._ssh_client()
        if not ssh_bin:
            return PeerSshCommandResult(255, "", "ssh executable not found", False, _exec.REASON_SSH_NOT_FOUND)
        argv = build_oneshot_command_argv(ssh_bin, alias=self._raw_alias, remote_command=command,
                                          allow_identity_agent=self._allow_identity_agent,
                                          connect_timeout_sec=self._connect_timeout_sec, client_version=version)
        return _exec.run_bounded_command(argv, drive_root=self._drive_root, timeout_sec=_ASK_TIMEOUT_SEC, was_up=False,
                                         owner=self, shutdown_begun=lambda _closing: self._should_exit())


class PosixTlsHolder(_TlsForwards, peer_ssh.PeerSshHolder):
    """A macOS or Linux opener: the ControlMaster listens for ``-L`` on this link's Unix socket and delivers ``-R`` to
    this installation's TLS door socket."""

    _forwarded = ""  # what the last ``ssh -O forward`` printed

    def _run_probe(self, local_end: pathlib.Path) -> Tuple[bool, str]:
        pin, timeout_sec = self._host_door.cert_sha256, self._probe_timeout_sec
        return _exec.run_door_probe(local_end, timeout_sec, lambda end: peer_tls.probe(
            peer_tls.DoorEndpoint(path=str(end)), pin, timeout_sec=timeout_sec), self._link16)

    def _forward_endpoints(self, session: str) -> Tuple[pathlib.Path, pathlib.Path | str, str, str]:
        return (self._local_dir / f"l-{self._link16}.sock", self._own_door["socket_path"], _ANY_PORT,
                f"{peer_tls.LOOPBACK}:{self._host_door.port}")

    def _run_forward(self, argv: List[str]) -> PeerSshCommandResult:
        done = super()._run_forward(argv)
        self._forwarded = done.stdout
        return done

    def _attach_and_probe_forwards(self, **rise: Any) -> Tuple[Optional[PeerSshSession], Optional[PeerSshFailure]]:
        session, failure = super()._attach_and_probe_forwards(**rise)
        if session is None:
            return None, failure
        try:
            end = loopback_end(f"{peer_tls.LOOPBACK}:{self._forwarded.strip()}")
        except ValueError:
            return None, PeerSshFailure(_exec.REASON_FORWARDING_REFUSED, "return_port_unread",
                                        f"ssh did not state the port of the return forward: {self._forwarded[:80]!r}",
                                        occurred_at=utc_now_iso())
        return replace(session, remote_end=end), None


def windows_tls_forward_lines(*, local_port: int, remote_door_port: int, door_port: int) -> dict[str, str]:
    """``peer_win_ssh.windows_forward_lines`` of a v3 session: the exact ``-v`` lines of its two TCP forwards."""
    here = f"{peer_tls.LOOPBACK}:{door_port}"
    reply = f"listen {_ANY_PORT}, connect {here}"
    return {"local": f"debug1: Local connections to {peer_tls.LOOPBACK}:{local_port} forwarded to remote address "
                     f"{peer_tls.LOOPBACK}:{remote_door_port}",
            "remote": f"debug1: Remote connections from {_ANY_PORT} forwarded to local address {here}",
            "listening": f"debug1: Local forwarding listening on {peer_tls.LOOPBACK} port {local_port}.",
            "success": f"debug1: remote forward success for: {reply}",
            "failure": f"debug1: remote forward failure for: {reply}",
            "refused": "Warning: remote port forwarding failed for listen port 0"}


class WindowsTlsHolder(_TlsForwards, peer_win_ssh.WindowsPeerSshHolder):
    """A Windows opener: ``ssh.exe`` listens for ``-L`` on a loopback port and delivers ``-R`` to the TLS door whose
    listener it inherits."""

    def _registered_door_port(self) -> int:
        return int(self._own_door.get("door_port") or 0)

    def _ssh_client(self) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        return self._ssh_bin, self._ssh_version  # the ones this attempt already checked

    def _tunnel_plan(self, ssh_bin: str, session: str, local_port: int, door_port: int) -> peer_win_ssh.TunnelPlan:
        there = self._host_door.port
        argv = build_windows_tls_tunnel_argv(ssh_bin, alias=self._raw_alias, local_port=local_port,
                                             remote_door_port=there, local_door_port=door_port, **self._tunnel_options())
        ours = windows_tls_forward_lines(local_port=local_port, remote_door_port=there, door_port=door_port)
        audit = peer_win_ssh.ForwardAudit(ours, local_port, allocated_to=f"{peer_tls.LOOPBACK}:{door_port}")
        return peer_win_ssh.TunnelPlan(argv, audit, "", f"{peer_tls.LOOPBACK}:{there}")

    def _probe_channel(self, endpoint: Any) -> Tuple[bool, str]:
        """``HEAD /`` over the ``-L`` end: no TLS byte before its listener is this ``ssh.exe``, no request before the
        pinned certificate."""
        import httpx

        target = peer_channel_tls.PinnedTarget(peer_tls.DoorEndpoint(port=endpoint.port), self._host_door.cert_sha256,
                                               endpoint)
        try:
            with httpx.Client(base_url=peer_tls.TLS_BASE_URL, transport=peer_channel_tls.sync_transport(target),
                              trust_env=False, follow_redirects=False, timeout=self._probe_timeout_sec) as client:
                client.head("/")
        except Exception as exc:  # noqa: BLE001 - every failure is this probe's answer
            why = exc.__cause__ or exc  # httpx wraps what the connection raised
            return False, f"{type(why).__name__}: {why}"
        return True, ""
