"""A Windows computer opens a v3 link (ouroboros/peer_ssh_tls.py, peer_win_ssh.py, peer_opener_tls.py).

Win32 OpenSSH has no ControlMaster, so one ``ssh.exe`` carries both forwards from its start: ``-L 127.0.0.1:<port>`` to
the host's TLS letters door and ``-R 127.0.0.1:0`` back to this computer's own. sshd chooses the return port; the audit
of ``ssh.exe``'s ``-v`` output reads it, and it counts only when sshd's confirmation and the allocation are both there.
Nothing is published, introduced or proposed before the pinned certificate answered through that ``ssh.exe``.

The live tests at the end need a Windows computer. The last ones also need its own SSH server: set
``OUROBOROS_WINDOWS_SSH_ALIAS`` to an SSH name of this same computer and account that signs in by key.
"""
from __future__ import annotations

import importlib
import os
import pathlib
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from typing import Any

import pytest

from ouroboros import (
    peer_channel,
    peer_door,
    peer_links,
    peer_ssh,
    peer_ssh_manager,
    peer_tls,
    peer_win_endpoint,
    peer_win_ssh,
    platform_tcp_owner,
)
from ouroboros.install_identity import acting_as
from ouroboros.peer_ssh_exec import (
    REASON_FORWARDING_REFUSED,
    REASON_REMOTE_DOOR_UNREACHABLE,
    REASON_SESSION_HUNG,
    REASON_SSH_CONFIG_FORWARDS,
)
from tests._peer_letters_shared import init_control_state
from tests._peer_windows_host import FAKE_HOST_CLI, LinkStand, wait_until
from tests.test_peer_channel_tls import _CountingTlsServer, _Door, _identity, _loopback_listener, _third_identity
from tests.test_peer_tls_door import _boot_doors, _end_tls_door
from tests.test_peer_win_ssh import _piped_rise, _Proc, _quiet_rise

_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="live Win32 OpenSSH, TCP tables and inherited handles")
LINK = "0123456789abcdef0123456789abcdef"
PIN = "c" * 64
# ``ssh.exe -v`` 9.5p2 on Windows Server 2025 with these two forwards (Gate 1, run 2), the ports replaced.
_SETUP = ("debug1: Local connections to 127.0.0.1:50111 forwarded to remote address 127.0.0.1:41000\r\n"
          "debug1: Local forwarding listening on 127.0.0.1 port 50111.\r\n"
          "debug1: Remote connections from 127.0.0.1:0 forwarded to local address 127.0.0.1:50222\r\n"
          "debug1: ssh_init_forwarding: expecting replies for 1 forwards\r\n")
_SUCCESS = "debug1: remote forward success for: listen 127.0.0.1:0, connect 127.0.0.1:50222\r\n"
_ALLOCATED = "Allocated port 40123 for remote forward to 127.0.0.1:50222\r\n"
_AFTER = ("debug1: Updating allowed port 40123 for forwarding to host 127.0.0.1 port 50222\r\n"
          "debug1: forwarding_success: all expected forwarding replies received\r\n")


def _ssh_tls():
    return importlib.import_module("ouroboros.peer_ssh_tls")


def _opener():
    return importlib.import_module("ouroboros.peer_opener_tls")


def _ours() -> dict[str, str]:
    return _ssh_tls().windows_tls_forward_lines(local_port=50111, remote_door_port=41000, door_port=50222)


def _audit(*texts: str) -> Any:
    audit = peer_win_ssh.ForwardAudit(_ours(), 50111, allocated_to="127.0.0.1:50222")
    for text in texts:
        audit.feed(text.encode())
    return audit


def _holder(tmp_path: pathlib.Path, sessions: tuple[str, ...] = (), pin: str = PIN, **kw: Any) -> Any:
    issued = iter(sessions)
    return _ssh_tls().WindowsTlsHolder(
        link_id=LINK, alias="win-pc", local_dir=tmp_path / "peer", remote_door_dir=_opener().HostDoor(pin, 41000),
        next_session=lambda: next(issued), drive_root=tmp_path / "data", main_port=lambda: 8765,
        ssh_executable=sys.executable, **{"door_port": lambda: 50222, **kw})


# ── the return port in ssh.exe's own words ────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("tail", [_SUCCESS + _ALLOCATED + _AFTER, _ALLOCATED + _SUCCESS, _SUCCESS + _ALLOCATED * 2],
                         ids=["as-measured", "either-order", "repeated"])
def test_the_return_port_is_read_once_both_lines_are_there(tail: str) -> None:
    state = _audit(_SETUP, tail).state()
    assert (state.stray, state.lost, state.confirmed, state.allocated) == (None, "", True, 40123)


@pytest.mark.parametrize("tail", ["", _SUCCESS, _ALLOCATED], ids=["neither", "confirmed-only", "allocated-only"])
def test_one_line_alone_is_no_return_port_and_the_attempt_is_retried(tmp_path: pathlib.Path, tail: str) -> None:
    holder = _holder(tmp_path)
    holder._forward_timeout_sec = 0.2
    audit = _audit(_SETUP + tail)
    assert audit.state().confirmed is False
    failure = holder._await_reverse(_Proc(), lambda: "", audit)
    assert (failure.reason, failure.subreason) == (REASON_SESSION_HUNG, "forward_timeout")


@pytest.mark.parametrize("line", [
    "Allocated port 40123 for remote forward to 127.0.0.1:22",
    "Allocated port 40123 for remote forward to localhost:50222",
    "Allocated port 0 for remote forward to 127.0.0.1:50222",
    "Allocated port 70000 for remote forward to 127.0.0.1:50222",
    _ALLOCATED + "Allocated port 40124 for remote forward to 127.0.0.1:50222",
    "debug1: Remote connections from localhost:0 forwarded to local address 127.0.0.1:50222",
    "debug1: Remote connections from *:0 forwarded to local address 127.0.0.1:50222",
    "debug1: Remote connections from ::1:0 forwarded to local address 127.0.0.1:50222",
    "debug1: remote forward success for: listen 0, connect 127.0.0.1:50222",
    "debug1: remote forward success for: listen 0.0.0.0:0, connect 127.0.0.1:50222",
    "debug1: Local forwarding listening on ::1 port 50111.",
    "debug1: Local connections to LOCALHOST:50111 forwarded to remote address 127.0.0.1:41000",
], ids=["other-target", "named-target", "port-zero", "port-too-large", "two-ports", "named-listener", "any-listener",
        "ipv6-listener", "any-confirmed", "ipv4-any-confirmed", "ipv6-local", "named-local"])
def test_every_other_forward_line_refuses_the_channel(tmp_path: pathlib.Path, line: str) -> None:
    """D3: both ends of both forwards are the literal ``127.0.0.1``; a confirmation of anything else is not ours."""
    failure = _holder(tmp_path)._await_reverse(_Proc(), lambda: "", _audit(_SETUP, _SUCCESS, _ALLOCATED, f"{line}\r\n"))
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "verbose_audit"), failure


def test_an_allocation_before_sshs_request_is_not_ours_to_use(tmp_path: pathlib.Path) -> None:
    failure = _holder(tmp_path)._await_reverse(_Proc(), lambda: "", _audit(_ALLOCATED + _SETUP + _SUCCESS))
    assert (failure.reason, failure.subreason) == (REASON_SSH_CONFIG_FORWARDS, "forwards_unconfirmed")


def test_a_refused_return_forward_is_named(tmp_path: pathlib.Path) -> None:
    refused = ("debug1: Remote: Server has disabled port forwarding.\r\n"
               "debug1: remote forward failure for: listen 127.0.0.1:0, connect 127.0.0.1:50222\r\n"
               "Warning: remote port forwarding failed for listen port 0\r\n")
    failure = _holder(tmp_path)._await_reverse(_Proc(), lambda: refused, _audit(_SETUP, refused))
    assert failure.reason == REASON_FORWARDING_REFUSED


def test_a_v2_tunnel_still_refuses_any_allocated_port() -> None:
    ours = peer_win_ssh.windows_forward_lines(local_port=50111, remote_door_sock="/d/door.sock",
                                              remote_return_sock="/d/r.sock", door_port=50222)
    audit = peer_win_ssh.ForwardAudit(ours, 50111)
    audit.feed(_ALLOCATED.encode())
    assert audit.state().stray is not None


# ── one attempt ───────────────────────────────────────────────────────────────────────────────────────────────────


def _rise(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> tuple[Any, Any, list, list]:
    """One real ``_rise_once`` of the v3 holder over the piped stderr of tests/test_peer_win_ssh.py: the whole rise
    result, the failure, the published descriptors and the processes torn down."""
    holder = kw.pop("holder", None) or _holder(tmp_path)
    rises: list = []
    once = holder._rise_once
    monkeypatch.setattr(holder, "_rise_once", lambda *a: rises.append(once(*a)) or rises[-1])
    monkeypatch.setattr(holder, "_probe_channel", lambda endpoint: peer_win_ssh.probe_windows_channel(endpoint, 1.0))
    failure, published, torn = _piped_rise(tmp_path, monkeypatch, holder=holder, **kw)
    return rises[0], failure, published, torn


def test_the_tunnel_carries_the_two_tcp_forwards(tmp_path: pathlib.Path) -> None:
    plan = _holder(tmp_path)._tunnel_plan("ssh.exe", "0000000000a1", 50111, 50222)
    assert plan.argv[-5:] == ["-L", "127.0.0.1:50111:127.0.0.1:41000", "-R", "127.0.0.1:0:127.0.0.1:50222", "win-pc"]
    assert not [arg for arg in plan.argv if "localhost" in arg.lower() or "::" in arg or ".sock" in arg]


def test_a_rise_publishes_its_end_and_returns_the_allocated_port(tmp_path: pathlib.Path,
                                                                 monkeypatch: pytest.MonkeyPatch) -> None:
    rise, failure, published, torn = _rise(tmp_path, monkeypatch, before_door=_SETUP,
                                           during_door=_SUCCESS + _ALLOCATED + _AFTER)
    assert failure is None and torn == []
    session = rise[0]
    assert (session.local_end, session.remote_end, session.local_door, session.remote_door) == (
        "127.0.0.1:50111", "127.0.0.1:40123", "127.0.0.1:50222", "127.0.0.1:41000")
    assert [(end.port, end.session) for end in published] == [(50111, "0000000000a1")]


def test_nothing_is_published_without_the_allocated_port(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _rise_, failure, published, torn = _rise(tmp_path, monkeypatch, before_door=_SETUP + _SUCCESS)
    assert (failure.reason, failure.subreason) == (REASON_SESSION_HUNG, "forward_timeout")
    assert published == [] and len(torn) == 1


@pytest.fixture
def one_end(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    """A loopback listener as ``ssh.exe``'s ``-L`` end, its owner check recorded (and refused when ``owner`` says so)."""
    listener = _loopback_listener()
    end = peer_win_endpoint.WindowsChannelEndpoint(LINK, "g1", "0000000000a1", listener.getsockname()[1], 4242,
                                                   "win-filetime:1")
    state = SimpleNamespace(listener=listener, end=end, checks=[], owner="")

    def verify(endpoint: Any, sock: Any) -> None:
        state.checks.append(sock.getpeername()[1])
        if state.owner:
            raise OSError(state.owner)

    monkeypatch.setattr(peer_win_endpoint, "verify_endpoint_socket", verify)
    yield state
    listener.close()


def test_the_probe_proves_ssh_exe_and_then_the_pinned_certificate(tmp_path: pathlib.Path, one_end: Any) -> None:
    root = tmp_path / "host"
    (root / "memory").mkdir(parents=True)
    identity = _identity(root)
    with _Door(root, identity, one_end.listener, door="win_tls") as door:
        assert _holder(tmp_path, pin=identity.cert_sha256)._probe_channel(one_end.end) == (True, "")
    assert one_end.checks == [one_end.end.port]
    assert [(entry["method"], entry["path"]) for entry in door.requests] == [("HEAD", "/")]


def test_an_end_held_by_another_process_gets_no_tls_byte(tmp_path: pathlib.Path, one_end: Any) -> None:
    one_end.owner = "the listener is not this ssh.exe"
    with _CountingTlsServer(peer_tls.server_context(_third_identity(tmp_path)), one_end.listener) as other:
        ok, why = _holder(tmp_path)._probe_channel(one_end.end)
    assert not ok and "not this ssh.exe" in why and (other.handshakes, other.received) == (0, b"")


def test_another_certificate_behind_ssh_exe_ends_the_attempt_before_any_request(
        tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, one_end: Any) -> None:
    holder = _holder(tmp_path)
    with _CountingTlsServer(peer_tls.server_context(_third_identity(tmp_path)), one_end.listener) as wrong:
        pinned = holder._probe_channel(one_end.end)
    assert pinned[0] is False and wrong.received == b""
    _rise_, failure, published, torn = _rise(tmp_path, monkeypatch, holder=holder, before_door=_SETUP,
                                             during_door=_SUCCESS + _ALLOCATED, probe_answer=pinned)
    assert (failure.reason, failure.subreason) == (REASON_REMOTE_DOOR_UNREACHABLE, "peer_cert_mismatch")
    assert published == [] and len(torn) == 1


def test_a_v3_tunnel_delivers_to_this_computers_tls_door(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Its port, its listener lent to ``ssh.exe`` (the plain door of the v2 links is another one)."""
    monkeypatch.setattr(peer_door, "ensure_tls_door_running",
                        lambda root: {"listening": True, "door_port": 50333, "door_cert_sha256": PIN})
    holder = _holder(tmp_path, ("0000000000a1",), door_port=None)
    _quiet_rise(monkeypatch, holder)
    seen: list = []
    monkeypatch.setattr(holder, "_rise_once",
                        lambda _ssh, _session, door, main: seen.append((door, main)) or (1, 2, 3, 4, None))
    assert holder._establish_rise()[4] is None and seen == [(50333, 8765)]
    lent: list = []
    monkeypatch.setattr(peer_door, "lend_door_listener", lambda port: lent.append(port) or (_ for _ in ()).throw(
        OSError("not held in this test")))
    holder._spawn_door_port = 50333
    with pytest.raises(Exception, match="50333"):
        holder._spawn_master([], {})
    assert lent == [50333]


# ── which holder, which row ───────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("windows,version,name", [(False, 2, "PeerSshHolder"), (False, 3, "PosixTlsHolder"),
                                                  (True, 2, "WindowsPeerSshHolder"), (True, 3, "WindowsTlsHolder")])
def test_the_host_chooses_the_transport_and_this_computer_the_ssh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
                                                                  windows: bool, version: int, name: str) -> None:
    base = pathlib.Path(tempfile.mkdtemp(prefix="wp5-", dir="/tmp" if os.name != "nt" else None))
    try:
        monkeypatch.setattr(peer_channel, "IS_WINDOWS", windows)
        monkeypatch.setattr(peer_channel, "ensure_door_dir", lambda root, create=False: base)
        manager = peer_ssh_manager._PeerSshManager(base)
        row = {"ssh_alias": "pc", **({"invite_version": 3, "remote_door_port": 41000, "peer_door_cert_sha256": PIN}
                                     if version == 3 else {"remote_door_dir": "/run/o"})}
        assert type(manager._new_holder(LINK, "pc", manager._remote_door(row))).__name__ == name
    finally:
        base.rmdir()


def test_a_windows_opener_accepts_a_v3_invitation_over_its_pinned_end(tmp_path: pathlib.Path,
                                                                      monkeypatch: pytest.MonkeyPatch) -> None:
    """Windows to Windows: the introduction crosses ``ssh.exe``'s verified end, pinned, and both rows are v3."""
    stand = LinkStand(tmp_path / "two", monkeypatch) if (tmp_path / "two").mkdir() is None else None
    host_id, own_id = _identity(stand.host_root), _identity(stand.root)
    door_sock, listener_port = _loopback_listener(), 0
    listener_port = door_sock.getsockname()[1]
    monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 3)
    monkeypatch.setattr(peer_door, "ensure_tls_door_running", lambda root: {
        "listening": True, "door_port": listener_port, "door_cert_sha256": host_id.cert_sha256})
    with acting_as(stand.host_root):
        invite = peer_links.create_invite(stand.host_root, may_start=True, remote=True)["invite"]
    link_id = peer_links.parse_invite(invite)["link_id"]
    end = peer_win_endpoint.WindowsChannelEndpoint(link_id, "g1", "0000000000a1", listener_port, 4242, "win-filetime:1")
    checks: list = []
    monkeypatch.setattr(peer_channel, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_win_endpoint, "live_endpoint", lambda root, lid: end if lid == link_id else None)
    monkeypatch.setattr(peer_win_endpoint, "verify_endpoint_socket", lambda ep, sock: checks.append(ep.port))
    opened = _opener().OpenedChannel(session="0000000000a1", return_port=40123, door_cert_sha256=own_id.cert_sha256,
                                     remote_shell="powershell")
    with _Door(stand.host_root, host_id, door_sock, door="win_tls") as door, acting_as(stand.root):
        link = peer_links.accept_invite(stand.root, invite, may_start=True, ssh_alias="win-pc", _ssh_auto=True,
                                        _start_channel=lambda: opened)
    row, host_row = stand.row(link_id), stand.host_row(link_id)
    assert [(entry["method"], entry["path"]) for entry in door.requests] == [("POST", "/api/peer-links/introduce")]
    assert checks and set(checks) == {listener_port}
    assert (row["invite_version"], row["remote_door_port"], row["peer_door_cert_sha256"], row["own_door_cert_sha256"],
            row["remote_shell"], row["channel_session"]) == (
        3, listener_port, host_id.cert_sha256, own_id.cert_sha256, "powershell", "0000000000a1")
    assert (host_row["invite_version"], host_row["peer_door_cert_sha256"]) == (3, own_id.cert_sha256)
    assert link["code"] == peer_links.link_view(stand.host_root, link_id)["code"]


# ── a real Windows computer ───────────────────────────────────────────────────────────────────────────────────────


@_WINDOWS
def test_live_a_lent_tls_door_listener_still_names_this_process(tmp_path: pathlib.Path) -> None:
    """The loan keeps the address bound while ``ssh.exe`` lives; the kernel's row names the process that bound it, so
    the host's and the opener's own checks see the door, not its borrower."""
    from ouroboros.platform_layer import windows_tcp_owner

    root = tmp_path / "data"
    (root / "memory").mkdir(parents=True)
    with acting_as(root):
        init_control_state(root, enabled=False)
        _boot, stop = _boot_doors(root)
        try:
            port = int(peer_door.ensure_tls_door_running(root)["door_port"])
            loan = peer_win_ssh._lend_door(port)
            try:
                child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], stdin=subprocess.DEVNULL,
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **loan.popen_kwargs())
            finally:
                loan.release()
            try:
                assert windows_tcp_owner.loopback_listener_owners(port) == {os.getpid()} != {child.pid}
            finally:
                child.kill()
                child.wait(10)
        finally:
            stop()


class _LiveHost(LinkStand):
    """Two installations on one Windows computer, joined by its own sshd: ``host_root`` is reached through the SSH name
    ``alias``, whose ``ouroboros`` is a shim over that data root."""

    def __init__(self, base: pathlib.Path, monkeypatch: pytest.MonkeyPatch, alias: str) -> None:
        super().__init__(base, monkeypatch)
        self.alias, self._door_file = alias, base / "door.json"
        # The shim goes where this account's SSH sessions look: the test session has a LOCALAPPDATA of its own.
        # Straight to sshd's cmd.exe, as the product's own commands go: a nested ``cmd /c`` came back with a stray
        # closing quote (QUAL-18 ``C:\...\Local"``).
        told = peer_ssh.run_ssh_command(alias, "echo %LOCALAPPDATA%", drive_root=self.root, timeout_sec=60.0)
        local = pathlib.Path(told.stdout.strip())
        assert told.ok and local.is_absolute() and local.is_dir(), f"ssh {alias} named no LOCALAPPDATA: {told}"
        self.shim = local / "Ouroboros" / "bin" / "ouroboros.cmd"
        if self.shim.exists():
            pytest.fail(f"an installed Ouroboros CLI is at {self.shim}; this test must not replace it", pytrace=False)
        self.boot, self.stop_own = _boot_doors(self.root)
        self.host_boot, self.stop_host = _boot_doors(self.host_root)
        cli = base / "host_cli.py"
        cli.write_text(FAKE_HOST_CLI, encoding="utf-8")
        repo = pathlib.Path(__file__).resolve().parents[1]
        self._made = [folder for folder in (self.shim.parent.parent, self.shim.parent) if not folder.exists()]
        self.shim.parent.mkdir(parents=True, exist_ok=True)
        self.shim.write_text("\r\n".join((
            "@echo off", f'set "FAKE_REPO_ROOT={repo}"', f'set "FAKE_HOST_ROOT={self.host_root}"',
            f'set "FAKE_HOST_DOOR={self._door_file}"', 'set "PYTHONUTF8=1"', 'set "PYTHONDONTWRITEBYTECODE=1"',
            f'"{sys.executable}" "{cli}" %*', "exit /b %ERRORLEVEL%", "")), encoding="utf-8", newline="")
        self.publish()

    def publish(self) -> int:
        with acting_as(self.host_root):
            door = peer_door.ensure_tls_door_running(self.host_root)
        self._door_file.write_text(
            '{"door_port": %d, "door_cert_sha256": "%s"}' % (door["door_port"], door["door_cert_sha256"]), encoding="utf-8")
        return int(door["door_port"])

    def close(self) -> None:
        self.stop_manager()
        self.shim.unlink(missing_ok=True)
        for folder in reversed(self._made):
            folder.rmdir()
        self.stop_own()
        self.stop_host()


@pytest.fixture
def live(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch):
    alias = os.environ.get("OUROBOROS_WINDOWS_SSH_ALIAS", "")
    if not alias:
        reason = "OUROBOROS_WINDOWS_SSH_ALIAS names no SSH host that is this computer"
        if os.environ.get("OUROBOROS_REQUIRE_REAL_SSHD") == "1":
            pytest.fail(reason, pytrace=False)
        pytest.skip(reason)
    base = tmp_path / "live"
    base.mkdir()
    stand = _LiveHost(base, monkeypatch, alias)
    try:
        with stand.owner_api():
            yield stand
    finally:
        stand.close()


@_WINDOWS
def test_live_two_windows_installations_link_over_sshd_and_letters_cross_both_ways(live: _LiveHost) -> None:
    """Connect, the six digits, confirm, a letter each way. The session's return port is the one ``ssh.exe`` reported
    and the host verified; the tunnel's row belongs to this process's ``ssh.exe``."""
    answer = live.connect()
    assert answer.status_code == 200, answer.text
    body = answer.json()
    link_id = body["link"]["link_id"]
    assert body["remote_code"] == body["link"]["code"] and live.row(link_id)["invite_version"] == 3
    done = live.client.post(f"/api/peer-links/{link_id}/confirm", json={"confirm_remote": True})
    assert done.status_code == 200, done.text
    live.wait_up(link_id, timeout=60.0)
    session = peer_ssh_manager.get_manager(live.root)._holders[link_id].holder._current_session
    host_row = live.host_row(link_id)
    assert session.remote_end == f"127.0.0.1:{host_row['channel_return_port']}" and host_row["channel_return_verified_at"]
    assert live.letter(live.root, body["link"]["place_id"], "live-there") == "delivered"
    assert live.letter(live.host_root, host_row["place_id"], "live-back") == "delivered"


@_WINDOWS
def test_live_a_host_door_on_a_new_port_is_found_again(live: _LiveHost) -> None:
    link_id = live.linked()
    live.stop_manager()
    old = live.row(link_id)["remote_door_port"]
    _end_tls_door(live.host_boot)
    new = live.publish()
    assert new != old
    live.restart_manager()
    live.wait_up(link_id, timeout=90.0)
    assert wait_until(lambda: live.row(link_id)["remote_door_port"] == new, "the new port was not recorded")
    assert live.letter(live.host_root, live.host_row(link_id)["place_id"], "live-new-port") == "delivered"


@_WINDOWS
def test_live_an_exposed_return_port_on_first_introduction_stops_ssh_exe_and_refuses_connect(live: _LiveHost) -> None:
    """When the host refuses the first return port as exposed beyond loopback, Connect stops that ssh.exe at once,
    removes its published endpoint descriptor, leaves no promoted return port, and keeps the pending introduction."""
    live.monkeypatch.setattr(platform_tcp_owner, "port_is_loopback_only", lambda _port: False)
    answer = live.connect()
    assert answer.status_code == 409, answer.text
    body = answer.json()
    assert body["refusal_code"] == "gateway_ports_exposed" and "GatewayPorts no" in body["detail"]
    wait_until(lambda: peer_ssh.active_peer_ssh_pids(helpers=False) == [], "ssh.exe stayed alive after refusal")
    assert peer_ssh_manager.get_manager(live.root)._holders == {}
    links = live.links()
    assert len(links) == 1
    link_id, row = next(iter(links.items()))
    assert not row.get("code_confirmed_at")
    assert peer_win_endpoint.live_endpoint(live.root, link_id) is None
    assert not live.host_row(link_id).get("channel_return_port")
