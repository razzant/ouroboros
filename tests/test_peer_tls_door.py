"""The lazy v3 TLS letters door and its admission rules (ouroboros/peer_door.py, server_auth.py, peer_links.py).

The TLS door starts only when this installation hosts, or a v3 link or a live v3 invitation exists, and stops with
the other embedded services. On POSIX it is ``door-tls.sock`` (0600 in the 0700 door folder); on Windows the literal
``127.0.0.1`` on a fresh port per start, while ``door_cert_sha256`` stays the same. Its status names the port and the
certificate hash. While this installation does not host, the Windows TLS door admits only this installation's own
``ssh.exe``; while it hosts, every request authenticates with a link key or a one-time invitation token. Every door
admits only the link versions, transports and roles listed for it.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import hashlib
import json
import os
import pathlib
import socket
import stat
import sys
import threading
import time
from contextlib import ExitStack
from types import SimpleNamespace

import pytest
from starlette.responses import JSONResponse
from starlette.testclient import TestClient

from ouroboros import peer_channel, peer_door, peer_link_store, peer_links, server_auth
from ouroboros.install_identity import acting_as
from ouroboros.peer_link_store import PeerLinkError
from tests._peer_letters_shared import introduce

_POSIX_DOOR = pytest.mark.skipif(not peer_channel.is_door_supported(), reason="POSIX Unix-domain letters door only")
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="the exclusive loopback bind exists on Windows only")
DOORS = ("main", "uds_plain", "uds_tls", "win_plain", "win_tls")
LINK = "0123456789abcdef0123456789abcdef"


def _tls():
    from ouroboros import peer_tls

    return peer_tls


def _root(tmp_path: pathlib.Path) -> pathlib.Path:
    root = tmp_path / "data"
    (root / "memory").mkdir(parents=True)
    return root


def _boot_doors(root: pathlib.Path):
    """Start the letters doors as the server does (``server_boot.serve_peer_door``) on a loop in its own thread;
    returns ``(boot, stop)``, ``stop`` running ``server_boot.stop_embedded_services``."""
    from ouroboros import server_boot

    ready, stop_ev, errors = threading.Event(), threading.Event(), []
    boot = SimpleNamespace(peer_door_task=None, peer_door_server=None, peer_door_listener=ExitStack())

    def runner() -> None:
        async def main() -> None:
            try:
                await server_boot.serve_peer_door(root, boot)
            except BaseException as exc:  # noqa: BLE001 - reported to the test thread
                errors.append(exc)
            finally:
                ready.set()
            while not stop_ev.is_set():
                await asyncio.sleep(0.02)
            await server_boot.stop_embedded_services(boot)

        asyncio.run(main())

    thread = threading.Thread(target=runner, name="wp2-doors", daemon=True)
    thread.start()
    assert ready.wait(10), "the doors did not start"
    if errors:
        raise errors[0]

    def stop() -> None:
        stop_ev.set()
        thread.join(15)
        boot.peer_door_listener.close()

    return boot, stop


def _future(seconds: int = 3600) -> str:
    import datetime

    return (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=seconds)).isoformat()


def _seed(root: pathlib.Path, *, links: dict | None = None, invites: dict | None = None) -> None:
    def change(document: dict) -> None:
        document["links"].update(links or {})
        document["invites"].update(invites or {})

    peer_link_store.update_registry(root, change)


def _v3_invite(cert: str, **extra) -> dict:
    return {"token_sha256": hashlib.sha256(b"token").hexdigest(), "link_id": LINK, "expires_at": _future(),
            "attempt": "a" * 32, "own_key_sha256": "0" * 64, "own_install_id": "install-a", "label": "",
            "note": "", "may_start": False, "created_at": _future(-1), "remote": True, "invite_version": 3,
            "door_cert_sha256": cert, **extra}


def _v3_link(role: str, cert: str = "c" * 64, **extra) -> dict:
    return {"place_id": "p-" + role, "peer_label": "Velm", "peer_url": "", "peer_install_id": "install-b",
            "own_install_id": "install-a", "inbound_key_sha256": "0" * 64, "transport": "channel",
            "channel_role": role, "invite_version": 3, "channel_session": "", "peer_door_cert_sha256": cert,
            "own_door_cert_sha256": cert, **extra}


def _wait(predicate, what: str, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, what
        time.sleep(0.02)


def _join_settle_threads() -> None:
    for thread in threading.enumerate():
        if thread.name.endswith("ssh-settle"):
            thread.join(10)


# ── POSIX: lazy start, publication and stop ───────────────────────────────────────────────────────────────────────


@_POSIX_DOOR
def test_a_boot_without_v3_starts_no_tls_door_and_mints_no_identity(tmp_path):
    root = _root(tmp_path)
    boot, stop = _boot_doors(root)
    try:
        status = peer_channel.door_status(root)
        assert status["listening"] is True  # the plain door, as before
        assert status["tls"]["listening"] is False
        assert not (root / "state" / "peer_tls").exists()
        assert not (pathlib.Path(status["door_dir"]) / "door-tls.sock").exists()
    finally:
        stop()


@_POSIX_DOOR
def test_a_boot_with_a_live_v3_invitation_serves_the_pinned_tls_door(tmp_path):
    peer_tls = _tls()
    root = _root(tmp_path)
    identity = peer_tls.ensure_identity(root)
    _seed(root, invites={"a" * 32: _v3_invite(identity.cert_sha256)})
    boot, stop = _boot_doors(root)
    try:
        tls = peer_channel.door_status(root)["tls"]
        assert (tls["listening"], tls["transport"], tls["door_cert_sha256"]) == (True, "uds_tls",
                                                                                 identity.cert_sha256)
        sock = pathlib.Path(tls["socket_path"])
        assert sock.name == "door-tls.sock" and stat.S_ISSOCK(os.lstat(sock).st_mode)
        assert stat.S_IMODE(os.lstat(sock).st_mode) == 0o600 and stat.S_IMODE(sock.parent.stat().st_mode) == 0o700
        with peer_tls.sync_client(sock, identity.cert_sha256, timeout_sec=10) as client:
            answer = client.post("/api/letters", json={})
        assert answer.status_code == 401 and answer.json()["refusal_code"] == "link_unknown"
        with pytest.raises(Exception):
            with peer_tls.sync_client(sock, "f" * 64, timeout_sec=10) as client:
                client.post("/api/letters", json={})
    finally:
        stop()
    assert not sock.exists() and peer_channel.door_status(root)["tls"]["listening"] is False


@_POSIX_DOOR
def test_the_tls_door_starts_when_first_needed_and_then_stays_one(tmp_path):
    peer_tls = _tls()
    root = _root(tmp_path)
    boot, stop = _boot_doors(root)
    try:
        assert peer_channel.door_status(root)["tls"]["listening"] is False
        first = peer_door.ensure_tls_door_running(root)  # this thread is not the server's loop
        second = peer_door.ensure_tls_door_running(root)
        assert first == second
        assert first["listening"] and first["door_cert_sha256"] == peer_tls.read_identity(root).cert_sha256
        status = peer_channel.door_status(root)["tls"]
        assert {key: status[key] for key in first} == first
        with peer_tls.sync_client(pathlib.Path(first["socket_path"]), first["door_cert_sha256"],
                                  timeout_sec=10) as client:
            assert client.get("/api/letters/x").status_code == 401
    finally:
        stop()


@_POSIX_DOOR
def test_the_tls_door_listens_before_it_is_published(tmp_path, monkeypatch):
    root = _root(tmp_path)
    connected, original = [], peer_channel.register_tls_door_status

    def spy(root_arg, **row):
        if row.get("listening"):
            probe = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                probe.connect(row["socket_path"])
                connected.append(True)
            finally:
                probe.close()
        return original(root_arg, **row)

    monkeypatch.setattr(peer_channel, "register_tls_door_status", spy)
    boot, stop = _boot_doors(root)
    try:
        peer_door.ensure_tls_door_running(root)
        assert connected == [True]
    finally:
        stop()


def test_the_tls_door_is_refused_where_no_server_armed_it(tmp_path):
    with pytest.raises(PeerLinkError) as refused:
        peer_door.ensure_tls_door_running(_root(tmp_path))
    assert (refused.value.code, refused.value.status) == ("peer_door_not_running", 503)


@_POSIX_DOOR
def test_a_needed_tls_door_that_could_not_start_starts_by_itself_once_it_can(tmp_path, monkeypatch):
    """No new invitation, no Reconnect and no call that starts it: while a v3 link needs the door, it is tried
    again after a pause. Its key file is away at boot, so the start fails as it would on a real computer."""
    peer_tls = _tls()
    monkeypatch.setattr(peer_door, "_RETRY_FIRST_SEC", 0.1, raising=False)  # the pause, not the start, is shortened
    root = _root(tmp_path)
    identity = peer_tls.ensure_identity(root)
    _seed(root, links={LINK: _v3_link("opener", identity.cert_sha256)})
    pem, aside = pathlib.Path(identity.path), pathlib.Path(identity.path).with_name("aside.pem")
    pem.rename(aside)
    boot, stop = _boot_doors(root)
    try:
        failed = peer_channel.door_status(root)["tls"]
        assert (failed["listening"], failed["error_code"]) == (False, "peer_door_tls_invalid"), failed
        aside.rename(pem)
        _wait(lambda: peer_channel.door_status(root)["tls"]["listening"], "the TLS door was not started again")
        tls = peer_channel.door_status(root)["tls"]
        assert (tls["transport"], tls["door_cert_sha256"]) == ("uds_tls", identity.cert_sha256)
        with peer_tls.sync_client(pathlib.Path(tls["socket_path"]), identity.cert_sha256, timeout_sec=10) as client:
            assert client.get("/api/letters/x").status_code == 401
    finally:
        stop()
    assert peer_channel.door_status(root)["tls"]["listening"] is False


# ── Windows: the exclusive loopback door on a fresh port (fakes stand in for Win32) ──────────────────────────────


@pytest.fixture()
def windows_tls(tmp_path, monkeypatch):
    """The Windows TLS door path on a real uvicorn; plain loopback listeners stand in for the exclusive binds."""
    from ouroboros import peer_ssh_manager, peer_win_ssh

    state = SimpleNamespace(binds=[], next_ports=[], verdict=(False, "not our ssh.exe"), verifier_calls=[],
                            main_port=None)
    plain = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    plain.bind(("127.0.0.1", 0))
    plain.listen(8)

    @contextlib.contextmanager
    def bound_plain(root, *, main_port):
        try:
            yield plain, tmp_path, f"127.0.0.1:{plain.getsockname()[1]}"
        finally:
            plain.close()

    def bind_tls():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", state.next_ports.pop(0) if state.next_ports else 0))
        sock.listen(64)
        state.binds.append(int(sock.getsockname()[1]))
        return sock

    def verifier_for(door_port):
        def verify(client_port):
            state.verifier_calls.append(door_port)
            return state.verdict

        return verify

    monkeypatch.setattr(peer_door, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_door, "_DOOR_HOLDS", [], raising=False)
    monkeypatch.setattr(peer_channel, "is_channel_supported", lambda: True)
    monkeypatch.setattr(peer_door, "bound_peer_door_socket", bound_plain)
    monkeypatch.setattr(peer_door, "main_server_port", lambda root: state.main_port)
    monkeypatch.setattr(peer_door, "_bind_tls_listener", bind_tls)
    monkeypatch.setattr(peer_win_ssh, "door_client_verifier", verifier_for)
    monkeypatch.setattr(peer_ssh_manager, "stop_all_for_shutdown", lambda timeout_sec=3.0: [])
    state.root = _root(tmp_path)
    yield state
    plain.close()


def _end_tls_door(boot) -> None:
    """The TLS door's server ends by itself (as after a failure): its own completion releases it."""
    root_status = boot.peer_tls_door.root
    boot.peer_tls_door.server.should_exit = True
    _wait(lambda: not peer_channel.door_status(root_status)["tls"]["listening"], "the TLS door did not end")
    _join_settle_threads()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return int(probe.getsockname()[1])


def test_a_windows_tls_door_restart_takes_a_fresh_port_and_keeps_its_certificate(windows_tls):
    root = windows_tls.root
    boot, stop = _boot_doors(root)
    try:
        first = peer_door.ensure_tls_door_running(root)
        assert first["transport"] == "win_tls" and first["door_port"] == windows_tls.binds[-1] > 0
        assert first["door_cert_sha256"] == _tls().read_identity(root).cert_sha256
        _end_tls_door(boot)
        windows_tls.next_ports = [first["door_port"]]  # the system hands the old port out first
        second = peer_door.ensure_tls_door_running(root)
        assert second["door_port"] not in (0, first["door_port"])
        assert second["door_cert_sha256"] == first["door_cert_sha256"]
        assert windows_tls.binds[-2:] == [first["door_port"], second["door_port"]]
        assert peer_channel.door_status(root)["tls"]["door_port"] == second["door_port"]
    finally:
        stop()


def test_a_needed_windows_tls_door_that_ended_comes_back_on_a_fresh_port_by_itself(windows_tls, monkeypatch):
    """The door's server ended by itself while a v3 link needs it; nothing here calls a start, and no new
    invitation or Reconnect is made: the door is started again on another port with its certificate."""
    monkeypatch.setattr(peer_door, "_RETRY_FIRST_SEC", 0.1, raising=False)
    root = windows_tls.root
    identity = _tls().ensure_identity(root)
    _seed(root, links={LINK: _v3_link("receiver", identity.cert_sha256)})
    boot, stop = _boot_doors(root)
    try:
        first = peer_channel.door_status(root)["tls"]
        assert first["listening"] and first["door_port"] == windows_tls.binds[-1]
        boot.peer_tls_door.server.should_exit = True
        _wait(lambda: peer_channel.door_status(root)["tls"]["door_port"] not in (0, first["door_port"]),
              "the TLS door did not come back")
        again = peer_channel.door_status(root)["tls"]
        assert again["listening"] and again["door_cert_sha256"] == first["door_cert_sha256"] == identity.cert_sha256
        assert windows_tls.binds == [first["door_port"], again["door_port"]]
    finally:
        stop()


def test_a_tls_door_nothing_needs_is_not_started_again_after_it_ended(windows_tls, monkeypatch):
    monkeypatch.setattr(peer_door, "_RETRY_FIRST_SEC", 0.05, raising=False)
    root = windows_tls.root
    boot, stop = _boot_doors(root)
    try:
        peer_door.ensure_tls_door_running(root)  # started on demand; no v3 link or invitation, not hosting
        _end_tls_door(boot)
        time.sleep(0.5)
        assert peer_channel.door_status(root)["tls"]["listening"] is False and len(windows_tls.binds) == 1
    finally:
        stop()


def test_a_windows_tls_door_never_takes_the_main_port(windows_tls):
    root = windows_tls.root
    windows_tls.main_port = _free_port()
    windows_tls.next_ports = [windows_tls.main_port]
    boot, stop = _boot_doors(root)
    try:
        door = peer_door.ensure_tls_door_running(root)
        assert windows_tls.binds[0] == windows_tls.main_port
        assert door["door_port"] not in (0, windows_tls.main_port)
    finally:
        stop()


def test_the_windows_tls_listener_is_the_exclusive_loopback_bind(monkeypatch):
    from ouroboros.platform_layer import windows_tcp_owner

    calls = []

    def fake(port: int = 0):
        calls.append(port)
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        return sock

    monkeypatch.setattr(windows_tcp_owner, "bind_windows_exclusive_loopback", fake)
    sock = peer_door._bind_tls_listener()
    try:
        assert calls == [0] and sock.getsockname()[0] == "127.0.0.1"
    finally:
        sock.close()


@_WINDOWS
def test_live_windows_tls_listener_holds_the_loopback_address_exclusively():
    sock = peer_door._bind_tls_listener()
    try:
        assert sock.getsockname()[0] == "127.0.0.1" and sock.getsockname()[1] > 0
        assert sock.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE) == 1
    finally:
        sock.close()


def test_the_windows_tls_door_checks_its_own_ssh_until_this_computer_hosts(windows_tls):
    peer_tls = _tls()
    root = windows_tls.root
    boot, stop = _boot_doors(root)
    try:
        door = peer_door.ensure_tls_door_running(root)
        with peer_tls.sync_client(door["door_port"], door["door_cert_sha256"], timeout_sec=10) as client:
            refused = client.post("/api/letters", json={})
            assert refused.status_code == 403 and refused.json()["refusal_code"] == "peer_route_forbidden"
            assert windows_tls.verifier_calls == [door["door_port"]]
            peer_door.set_tls_hosting(root, True)
            unauthenticated = client.post("/api/letters", json={})
            assert unauthenticated.status_code == 401
            assert unauthenticated.json()["refusal_code"] == "link_unknown"
            assert windows_tls.verifier_calls == [door["door_port"]]  # hosting: no own-ssh check
    finally:
        peer_door.set_tls_hosting(root, False)
        stop()


def _gate_client(root, *, door="win_tls", verdict=(True, ""), hosting=False, calls=None):
    def verify(client_port):
        if calls is not None:
            calls.append(client_port)
        return verdict

    app = peer_door.create_peer_door_app(root, tcp_mode=door.startswith("win"), door=door, client_verifier=verify,
                                         hosting=lambda: hosting)
    return TestClient(app, base_url="http://peer.localhost", client=("127.0.0.1", 50123))


def test_while_not_hosting_the_windows_tls_door_admits_only_its_own_ssh(tmp_path):
    root, calls = _root(tmp_path), []
    with _gate_client(root, verdict=(False, "not ours"), calls=calls) as client:
        refused = client.post("/api/letters", json={})
    assert refused.status_code == 403 and refused.json()["refusal_code"] == "peer_route_forbidden"
    assert calls == [50123]
    with _gate_client(root, verdict=(True, ""), calls=calls) as client:
        missing_key = client.post("/api/letters", json={})
    assert missing_key.status_code == 401 and missing_key.json()["refusal_code"] == "link_unknown"


def test_while_hosting_the_windows_tls_door_authenticates_every_request(tmp_path):
    root, calls = _root(tmp_path), []
    with _gate_client(root, verdict=(False, "sshd"), hosting=True, calls=calls) as client:
        no_key = client.post("/api/letters", json={})
        no_token = client.post("/api/peer-links/introduce", json={})
        bad_key = client.get("/api/letters/x", headers={"X-Ouroboros-Link": f"{LINK}.secret"})
        owner_route = client.get("/api/state")
    assert calls == []  # connections through sshd are not attributed by process
    assert (no_key.status_code, no_key.json()["refusal_code"]) == (401, "link_unknown")
    assert (no_token.status_code, no_token.json()["refusal_code"]) == (401, "invite_unknown")
    assert (bad_key.status_code, bad_key.json()["refusal_code"]) == (401, "link_unknown")
    assert (owner_route.status_code, owner_route.json()["refusal_code"]) == (403, "peer_route_forbidden")


def test_hosting_means_the_switch_a_receiver_v3_link_or_a_live_v3_invitation(tmp_path):
    root = _root(tmp_path)
    assert not peer_door.tls_hosting(root) and not peer_door.tls_door_wanted(root)
    _seed(root, links={"b" * 32: _v3_link("opener")})
    assert not peer_door.tls_hosting(root) and peer_door.tls_door_wanted(root)
    _seed(root, links={"c" * 32: _v3_link("receiver", revoked_at=_future(-60))})
    assert not peer_door.tls_hosting(root)
    _seed(root, invites={"x" * 32: _v3_invite("c" * 64, expires_at=_future(-60))},
          links={"d" * 32: {**_v3_link("receiver"), "invite_version": 2, "peer_door_cert_sha256": ""}})
    assert not peer_door.tls_hosting(root)
    _seed(root, links={"e" * 32: _v3_link("receiver")})
    assert peer_door.tls_hosting(root)
    other = _root(tmp_path / "other")
    _seed(other, invites={"y" * 32: _v3_invite("c" * 64)})
    assert peer_door.tls_hosting(other) and peer_door.tls_door_wanted(other)
    third = _root(tmp_path / "third")
    peer_door.set_tls_hosting(third, True)
    try:
        assert peer_door.tls_hosting(third) and peer_door.tls_door_wanted(third)
    finally:
        peer_door.set_tls_hosting(third, False)
    assert not peer_door.tls_hosting(third)


def _unreadable_registry(monkeypatch) -> None:
    def refuse(_root):
        raise OSError("the link registry could not be read")

    monkeypatch.setattr(peer_link_store, "read_registry", refuse)


def _door_spy(root: pathlib.Path, *, generation: int = 0):
    """A ``_TlsDoor`` whose start and planning are recorded instead of run (no loop, no listener)."""
    door = peer_door._TlsDoor(root, loop=SimpleNamespace())
    door._generation, calls = generation, []
    door.ensure_running = lambda: calls.append("start") or {}
    door.retry_later = lambda: calls.append("plan")
    return door, calls


def test_an_unreadable_link_registry_is_unknown_never_proof_of_no_v3_link(tmp_path, monkeypatch):
    """RR2 A6: the need for the TLS door is unknown (``None``) while the registry cannot be read and nothing else
    says this installation hosts; the switch alone still answers yes."""
    root = _root(tmp_path)
    _unreadable_registry(monkeypatch)
    assert peer_door.tls_door_need(root) is None
    assert peer_door.tls_door_wanted(root) is False and peer_door.tls_door_wanted(root, unreadable=True) is True
    peer_door.set_tls_hosting(root, True)
    try:
        assert peer_door.tls_door_need(root) is True
    finally:
        peer_door.set_tls_hosting(root, False)


def test_boot_with_an_unreadable_registry_reads_the_need_again_later(tmp_path, monkeypatch):
    """RR2 A6: at boot an unreadable registry starts no door and plans the existing retry, which reads the need
    again: still unknown plans once more; readable with a v3 link starts the door; readable without one stops."""
    root = _root(tmp_path)
    monkeypatch.setattr(peer_channel, "is_channel_supported", lambda: True)
    planned, started = [], []
    monkeypatch.setattr(peer_door._TlsDoor, "retry_later", lambda self: planned.append(self))
    monkeypatch.setattr(peer_door._TlsDoor, "ensure_running", lambda self: started.append(self) or {})
    _unreadable_registry(monkeypatch)
    boot = SimpleNamespace()
    try:
        asyncio.run(peer_door.arm_tls_door(root, boot))
    finally:
        with peer_door._TLS_DOORS_LOCK:
            peer_door._TLS_DOORS.pop(peer_door.peer_channel._canonical_root(root), None)
    assert len(planned) == 1 and started == []

    door, calls = _door_spy(root)
    door._retry_now()
    assert calls == ["plan"]
    monkeypatch.undo()
    door, calls = _door_spy(root)
    door._retry_now()
    assert calls == []  # readable and nothing needs the door: no start, no further plan
    from ouroboros import peer_ssh_manager

    _seed(root, links={"b" * 32: _v3_link("opener")})
    synced = []
    monkeypatch.setattr(peer_ssh_manager, "sync_all", lambda root_arg: synced.append(root_arg))  # no SSH here
    door, calls = _door_spy(root)
    door._retry_now()
    assert calls == ["start"] and synced == [root]


def test_a_planned_start_keeps_trying_a_door_that_ran_and_respects_stop_and_panic(tmp_path, monkeypatch):
    """RR2 A6: a door that ran before keeps being started while the registry is unreadable; a stopped door or a
    Panic in progress starts nothing and plans nothing."""
    from ouroboros import peer_ssh

    root = _root(tmp_path)
    _unreadable_registry(monkeypatch)
    door, calls = _door_spy(root, generation=1)
    door._retry_now()
    assert calls == ["start"]
    door, calls = _door_spy(root, generation=1)
    door._stopped = True
    door._retry_now()
    assert calls == []
    monkeypatch.setattr(peer_ssh, "_MODULE_PANIC_REQUESTED", True)
    door, calls = _door_spy(root, generation=1)
    door._retry_now()
    assert calls == []


# ── door tags and the closed admission table ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("door", ["uds_plain", "uds_tls", "win_plain", "win_tls"])
def test_every_door_stamps_its_tag(tmp_path, door):
    seen = []

    async def capture(scope, receive, send):
        seen.append(scope.get("ouroboros_peer_door"))
        await JSONResponse({})(scope, receive, send)

    gate = peer_door.PeerDoorAuthGate(capture, drive_root=_root(tmp_path), tcp_mode=door.startswith("win"),
                                      door=door, client_verifier=lambda port: (True, ""), hosting=lambda: True)
    client = TestClient(gate, base_url="http://peer.localhost", client=("127.0.0.1", 50123))  # no lifespan
    client.post("/api/peer-links/introduce", headers={"X-Ouroboros-Invite": "t"}, json={})
    assert seen == [door]


def test_the_main_port_stamps_main(tmp_path):
    seen = []

    async def capture(scope, receive, send):
        seen.append((scope.get("ouroboros_peer_door"), scope.get("ouroboros_caller")))
        await JSONResponse({})(scope, receive, send)

    scope = {"type": "http", "method": "POST", "path": "/api/peer-links/introduce", "client": ("127.0.0.1", 5),
             "headers": [(b"x-ouroboros-invite", b"t")]}

    async def receive():
        return {"type": "http.request", "body": b"{}"}

    async def send(_message):
        return None

    handled = asyncio.run(server_auth.authenticate_peer_scope(scope, receive, send, app=capture,
                                                              root=_root(tmp_path), require_direct=True,
                                                              door_only=False, door="main"))
    assert handled and seen == [("main", {"kind": "invite", "door_only": False, "door": "main"})]


_ADMITTED = [
    ({}, {"main"}),
    ({"transport": "url"}, {"main"}),
    ({"transport": "url", "invite_version": 1}, {"main"}),
    ({"transport": "channel", "channel_role": "opener"}, {"uds_plain", "win_plain"}),
    ({"transport": "channel", "channel_role": "receiver"}, {"uds_plain"}),
    ({"transport": "channel", "channel_role": "opener", "invite_version": 2}, {"uds_plain", "win_plain"}),
    ({"transport": "channel", "channel_role": "receiver", "invite_version": 2}, {"uds_plain"}),
    ({"transport": "channel", "channel_role": "opener", "invite_version": 3}, {"uds_tls", "win_tls"}),
    ({"transport": "channel", "channel_role": "receiver", "invite_version": 3}, {"uds_tls", "win_tls"}),
    ({"transport": "channel", "channel_role": "receiver", "peer_door_cert_sha256": "c" * 64}, set()),
    ({"transport": "channel", "channel_role": "opener", "own_door_cert_sha256": "c" * 64}, set()),
    ({"transport": "channel", "channel_role": "opener", "invite_version": 4}, set()),
    ({"transport": "channel", "channel_role": "opener", "invite_version": "3"}, set()),
    ({"transport": "url", "invite_version": True}, set()),
    ({"transport": "url", "invite_version": 3}, set()),
    ({"transport": "channel", "channel_role": "receiver", "invite_version": 1}, set()),
    ({"transport": "channel", "channel_role": "", "invite_version": 2}, set()),
    ({"transport": "channel", "invite_version": 3}, set()),
    ({"transport": "channel", "channel_role": "host", "invite_version": 3}, set()),
    ({"transport": "url", "channel_role": "opener"}, set()),
    ({"transport": "carrier-pigeon"}, set()),
]


@pytest.mark.parametrize("row,doors", _ADMITTED)
def test_the_admission_table_is_closed(row, doors):
    admission = server_auth.peer_admission(row)
    assert {door for door in DOORS if server_auth.peer_door_admits(admission, door)} == doors


def _door_app_as(root, door: str):
    app = peer_door.create_peer_door_app(root, tcp_mode=door.startswith("win"), door=door,
                                         client_verifier=lambda port: (True, ""), hosting=lambda: True)

    async def as_root(scope, receive, send):
        with acting_as(root):
            await app(scope, receive, send)

    return TestClient(as_root, base_url="http://peer.localhost", client=("127.0.0.1", 50123))


def test_a_link_key_is_refused_at_a_door_its_link_does_not_use(tmp_path, monkeypatch):
    pair = introduce(tmp_path, monkeypatch)
    with _door_app_as(pair.root_b, "uds_plain") as client:
        refused = client.get("/api/letters/not-a-letter", headers=pair.headers())
    assert (refused.status_code, refused.json()["refusal_code"]) == (403, "peer_route_forbidden")
    for version, admitted, other in ((2, "uds_plain", "uds_tls"), (3, "win_tls", "uds_plain")):
        peer_link_store.update_registry(pair.root_b, lambda doc, version=version: doc["links"][pair.link_id].update(
            transport="channel", peer_url="", channel_role="receiver", channel_session="000000000001",
            invite_version=version, **({"peer_door_cert_sha256": "c" * 64, "own_door_cert_sha256": "d" * 64}
                                       if version == 3 else {})))
        with _door_app_as(pair.root_b, admitted) as client:
            passed = client.get("/api/letters/not-a-letter", headers=pair.headers())
        with _door_app_as(pair.root_b, other) as client:
            wrong = client.get("/api/letters/not-a-letter", headers=pair.headers())
        assert passed.json().get("refusal_code") != "peer_route_forbidden", (version, passed.text)
        assert (wrong.status_code, wrong.json()["refusal_code"]) == (403, "peer_route_forbidden"), version


# ── v3 invitations ────────────────────────────────────────────────────────────────────────────────────────────────

V3_KEYS = {"link_id", "install_id", "door_port", "door_cert_sha256", "label", "key_sha256", "token", "may_start",
           "expires_at"}


def _decode(invite: str) -> dict:
    body = invite.split(":", 2)[2]
    return json.loads(base64.urlsafe_b64decode(body + "=" * (-len(body) % 4)))


@pytest.fixture()
def v3_host(tmp_path, monkeypatch):
    """A host whose remote invitations are v3 and whose TLS door answers on a fixed port."""
    root = _root(tmp_path)
    door = {"listening": True, "door_port": 41000, "socket_path": "", "door_cert_sha256": "c" * 64,
            "transport": "win_tls", "error_code": "", "error": ""}
    monkeypatch.setattr(peer_links, "remote_invite_version", lambda: 3)
    monkeypatch.setattr(peer_door, "ensure_tls_door_running", lambda root_arg: dict(door))
    return SimpleNamespace(root=root, door=door)


def test_a_v3_invitation_names_the_tls_door_port_and_certificate(v3_host):
    with acting_as(v3_host.root):
        made = peer_links.create_invite(v3_host.root, may_start=True, remote=True, label="Laptop")
    assert made["invite"].startswith("ouroboros-invite:3:") and len(made["invite"]) <= 4096
    payload = _decode(made["invite"])
    assert set(payload) == V3_KEYS
    assert (payload["door_port"], payload["door_cert_sha256"]) == (41000, "c" * 64)
    row = next(iter(peer_link_store.read_registry(v3_host.root)["invites"].values()))
    assert (row["remote"], row["invite_version"], row["door_cert_sha256"]) == (True, 3, "c" * 64)
    assert peer_links.parse_invite(made["invite"]) == payload
    preview = peer_links.preview_invite(made["invite"])
    assert (preview["door_port"], preview["door_cert_sha256"], preview["remote"]) == (41000, "c" * 64, True)


def _v3_text(**override) -> str:
    payload = {"link_id": LINK, "install_id": "install-a", "door_port": 41000, "door_cert_sha256": "c" * 64,
               "label": "Velm", "key_sha256": "0" * 64, "token": "t", "may_start": True, "expires_at": _future()}
    payload.update(override)
    payload = {key: value for key, value in payload.items() if value is not ...}
    raw = json.dumps(payload).encode()
    return "ouroboros-invite:3:" + base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


@pytest.mark.parametrize("override", [{"door_port": True}, {"door_port": 0}, {"door_port": 65536},
                                      {"door_port": "41000"}, {"door_cert_sha256": "C" * 64},
                                      {"door_cert_sha256": "c" * 63}, {"door_cert_sha256": ...},
                                      {"url": "http://127.0.0.1:9"}, {"door_dir": "/tmp"}])
def test_a_v3_invitation_with_another_shape_is_refused(override):
    with pytest.raises(PeerLinkError) as refused:
        peer_links.parse_invite(_v3_text(**override))
    assert refused.value.code == "invite_invalid"


_WRONG_TYPES = [{"install_id": 7}, {"install_id": ""}, {"token": None}, {"token": ""}, {"key_sha256": ["0" * 64]},
                {"key_sha256": ""}, {"key_sha256": "0" * 63}, {"key_sha256": "A" * 64}, {"key_sha256": "z" * 64},
                {"key_sha256": " " + "0" * 64}, {"label": 1}, {"link_id": 12345678}, {"may_start": "true"},
                {"may_start": 1},
                {"expires_at": 4102444800}, {"expires_at": "2999-01-01T00:00:00"}, {"expires_at": "soon"}]


@pytest.mark.parametrize("override", _WRONG_TYPES, ids=lambda override: "-".join(f"{k}={v!r}"[:24]
                                                                                 for k, v in override.items()))
def test_a_v3_invitation_with_a_field_of_another_type_is_refused_before_ssh_or_any_write(tmp_path, override):
    """Every field has its type, and the expiry its time zone, before anything starts."""
    root, started = _root(tmp_path), []
    with pytest.raises(PeerLinkError) as refused:
        peer_links.parse_invite(_v3_text(**override))
    assert refused.value.code == "invite_invalid"
    with acting_as(root), pytest.raises(PeerLinkError) as again:
        peer_links.accept_invite(root, _v3_text(**override), ssh_alias="pc", may_start=False,
                                 _start_channel=lambda: started.append(1) or pytest.fail("SSH started"))
    assert again.value.code == "invite_invalid" and started == []
    assert peer_link_store.read_registry(root)["accepting"] == {} and not (root / "state" / "peer_links").exists()


@pytest.mark.parametrize("offset_hours,shift_sec,code", [(5, -3600, "invite_expired"), (-5, 3600, "")])
def test_an_invitation_expiry_is_compared_as_a_time_in_its_zone(offset_hours, shift_sec, code):
    """An hour ago written at +05:00 reads later than now as text, an hour ahead at -05:00 earlier."""
    import datetime

    zone = datetime.timezone(datetime.timedelta(hours=offset_hours))
    when = (datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(seconds=shift_sec)).astimezone(zone)
    text = _v3_text(expires_at=when.isoformat())
    if code:
        with pytest.raises(PeerLinkError) as refused:
            peer_links.parse_invite(text)
        assert (refused.value.code, refused.value.status) == (code, 410)
    else:
        assert peer_links.parse_invite(text)["expires_at"] == when.isoformat()


@pytest.mark.parametrize("prefix", ["ouroboros-invite:1:", "ouroboros-invite:2:", "ouroboros-invite:3:"])
def test_an_oversized_invitation_is_refused_before_it_is_decoded(monkeypatch, prefix):
    decoded = []
    original = base64.urlsafe_b64decode

    def spy(data, *args, **kwargs):
        decoded.append(len(data))
        return original(data, *args, **kwargs)

    monkeypatch.setattr(peer_links.base64, "urlsafe_b64decode", spy)
    with pytest.raises(PeerLinkError) as refused:
        peer_links.parse_invite(prefix + "A" * 5000)
    assert refused.value.code == "invite_invalid" and decoded == []


def test_accepting_a_v3_invitation_needs_the_ssh_name_of_its_host(tmp_path):
    root = _root(tmp_path)
    with acting_as(root):
        with pytest.raises(PeerLinkError, match="SSH name") as refused:
            peer_links.accept_invite(root, _v3_text(), may_start=False)
    assert (refused.value.code, refused.value.status) == ("invalid_request", 400)
    assert peer_link_store.read_registry(root)["accepting"] == {}


def _v3_body(**override) -> dict:
    body = {"link_id": "", "install_id": "install-b", "label": "Laptop", "key_sha256": "1" * 64, "may_start": False,
            "protocol": 1, "session": "000000000001", "door_cert_sha256": "d" * 64, "return_port": 52000}
    body.update(override)
    return body


def _make_v3_invitation(v3_host) -> tuple[str, str]:
    with acting_as(v3_host.root):
        made = peer_links.create_invite(v3_host.root, may_start=True, remote=True, label="Laptop")
    payload = _decode(made["invite"])
    return payload["token"], payload["link_id"]


@pytest.mark.parametrize("door", ["main", "uds_plain", "win_plain"])
def test_a_v3_introduction_at_another_door_leaves_the_invitation_usable(v3_host, door):
    token, link_id = _make_v3_invitation(v3_host)
    before = dict(next(iter(peer_link_store.read_registry(v3_host.root)["invites"].values())))
    with acting_as(v3_host.root):
        with pytest.raises(PeerLinkError) as refused:
            peer_links.introduce(v3_host.root, token, _v3_body(link_id=link_id), door=door)
    assert refused.value.code == "invite_transport_mismatch"
    assert next(iter(peer_link_store.read_registry(v3_host.root)["invites"].values())) == before
    with acting_as(v3_host.root):
        answer = peer_links.introduce(v3_host.root, token, _v3_body(link_id=link_id), door="win_tls")
    row = peer_link_store.read_registry(v3_host.root)["links"][link_id]
    assert (row["transport"], row["channel_role"], row["invite_version"]) == ("channel", "receiver", 3)
    assert (row["peer_door_cert_sha256"], row["own_door_cert_sha256"]) == ("d" * 64, "c" * 64)
    assert (row["channel_session"], row.get("channel_return_port", 0)) == ("", 0)  # promoted only after its check
    assert answer["code"] == row["code"] == peer_links.link_code(
        link_id, row["own_install_id"], "install-b", answer["key_sha256"], "1" * 64, cert_a="c" * 64,
        cert_b="d" * 64)


def test_v1_and_v2_introductions_are_refused_at_the_tls_doors(tmp_path, monkeypatch):
    pair_root = _root(tmp_path)
    with acting_as(pair_root):
        v1 = peer_links.create_invite(pair_root, own_url="http://127.0.0.1:9", may_start=False)
    payload = peer_links.parse_invite(v1["invite"])
    body = {"link_id": payload["link_id"], "install_id": "install-b", "url": "http://127.0.0.1:8",
            "key_sha256": "1" * 64}
    for door in ("uds_tls", "win_tls", "uds_plain"):
        with acting_as(pair_root):
            with pytest.raises(PeerLinkError) as refused:
                peer_links.introduce(pair_root, payload["token"], body, door=door)
        assert refused.value.code == "invite_transport_mismatch", door
    row = next(iter(peer_link_store.read_registry(pair_root)["invites"].values()))
    assert not row.get("claimed_by") and not row.get("used_at")


@pytest.mark.parametrize("override", [{"door_cert_sha256": "D" * 64}, {"door_cert_sha256": ""},
                                      {"return_port": 0}, {"return_port": True}, {"return_port": "52000"},
                                      {"url": "http://127.0.0.1:8"}, {"session": "x"}, {"protocol": True},
                                      {"protocol": 1.0}])
def test_a_v3_introduction_body_is_checked_before_the_invitation_is_claimed(v3_host, override):
    token, link_id = _make_v3_invitation(v3_host)
    with acting_as(v3_host.root):
        with pytest.raises(PeerLinkError):
            peer_links.introduce(v3_host.root, token, _v3_body(link_id=link_id, **override), door="win_tls")
    row = next(iter(peer_link_store.read_registry(v3_host.root)["invites"].values()))
    assert not row.get("claimed_by") and not row.get("used_at")


def test_an_introduction_body_over_16_kib_is_refused_before_it_is_decoded(tmp_path, monkeypatch):
    from ouroboros.gateway import peer_letters_api

    root = _root(tmp_path)
    reached = []
    monkeypatch.setattr(peer_letters_api, "introduce", lambda *a, **k: reached.append(a), raising=False)
    monkeypatch.setattr(peer_links, "introduce", lambda *a, **k: reached.append(a))
    with _door_app_as(root, "uds_plain") as client:
        answer = client.post("/api/peer-links/introduce", headers={"X-Ouroboros-Invite": "t"},
                             content=b'{"pad": "' + b"x" * 16400 + b'"}')
    assert answer.status_code == 400 and reached == []


def test_the_v3_link_code_binds_both_certificates_in_a_fixed_order():
    args = (LINK, "install-a", "install-b", "1" * 64, "2" * 64)
    digest = hashlib.sha256("\0".join(("ouroboros-link-code-v3", *args, "c" * 64, "d" * 64)).encode()).hexdigest()
    code = peer_links.link_code(*args, cert_a="c" * 64, cert_b="d" * 64)
    assert code == str(int(digest, 16))[:6]
    assert code != peer_links.link_code(*args, cert_a="d" * 64, cert_b="c" * 64)
    assert code != peer_links.link_code(*args, cert_a="c" * 64, cert_b="e" * 64)
    assert code != peer_links.link_code(*args, cert_a="e" * 64, cert_b="d" * 64)
    v1 = hashlib.sha256("\0".join(("ouroboros-link-code", *args)).encode()).hexdigest()
    assert peer_links.link_code(*args) == str(int(v1, 16))[:6]


# ── A v3 link reads the TLS door, a v2 link the plain one ─────────────────────────────────────────────────────────


def _doors(*, plain: bool, tls: bool, server: bool = True) -> dict:
    """``peer_channel.door_status`` as this server would publish it: the plain door, and the TLS door under ``tls``."""
    return {"registered": server, "listening": plain, "door_dir": "", "socket_path": "",
            "error_code": "" if plain else "peer_door_bind_failed", "error": "" if plain else "the plain door ended",
            "tls": {"listening": tls, "door_port": 0, "socket_path": "", "door_cert_sha256": "c" * 64 if tls else "",
                    "transport": "uds_tls" if tls else "", "error_code": "" if tls else "peer_door_tls_invalid",
                    "error": "" if tls else "the door key could not be read"}}


@pytest.mark.parametrize("role", ["opener", "receiver"])
def test_circles_status_of_a_v3_link_follows_the_tls_door(tmp_path, monkeypatch, role):
    from ouroboros import place_projection

    root, doors = _root(tmp_path), {}
    monkeypatch.setattr(peer_channel, "door_status", lambda _root: doors["now"])
    v3, v2 = _v3_link(role, code_confirmed_at="confirmed"), {"transport": "channel", "channel_role": role}

    def view(row: dict, **door) -> dict:
        doors["now"] = _doors(**door)
        return place_projection.peer_channel_view(root, LINK, row)

    down = view(v3, plain=True, tls=False)
    assert (down["state"], down["reason"]) == ("stopped", "door_not_running"), down
    assert (down["error_code"], down["detail"]) == ("peer_door_tls_invalid", "the door key could not be read")
    assert view(v3, plain=False, tls=True)["reason"] != "door_not_running"
    if role == "receiver":
        assert view(v3, plain=False, tls=True)["state"] == "listening"
        assert view(v2, plain=True, tls=False)["state"] == "listening"  # a v2 link never looks at the TLS door
    assert view(v2, plain=False, tls=True)["reason"] == "door_not_running"
    assert view(v3, plain=False, tls=False, server=False)["reason"] == "not_owner_process"


def _v2_text() -> str:
    payload = {"link_id": LINK, "install_id": "install-a", "door_dir": "/tmp/ouroboros-peer-x", "label": "Velm",
               "key_sha256": "0" * 64, "token": "t", "may_start": True, "expires_at": _future()}
    return peer_links._encode_invite(payload, prefix=peer_links.INVITE_V2_PREFIX)


def test_holders_reconnect_and_a_pasted_invitation_need_only_the_door_of_their_version(tmp_path, monkeypatch):
    """With the plain door down and the TLS door up, a v3 link keeps its manager and checks the TLS door; a v2 link
    is refused on the plain door as before. Each refusal comes before anything is written."""
    from ouroboros import peer_ssh_manager

    root, checked = _root(tmp_path), []

    def check(door: str):
        def refuse(_root):
            checked.append(door)
            raise PeerLinkError(f"{door}_door_checked", f"the {door} door was checked", 503)
        return refuse

    monkeypatch.setattr(peer_channel, "door_status", lambda _root: _doors(plain=False, tls=True))
    monkeypatch.setattr(peer_channel, "require_local_door_running", check("plain"))
    monkeypatch.setattr(peer_door, "ensure_tls_door_running", check("tls"))
    v2_link = {**_v3_link("opener", code_confirmed_at="confirmed", ssh_alias="box"), "invite_version": 2,
               "peer_door_cert_sha256": "", "own_door_cert_sha256": "", "remote_door_dir": "/tmp/ouroboros-peer-x"}
    _seed(root, links={LINK: _v3_link("opener", code_confirmed_at="confirmed", ssh_alias="box",
                                      remote_door_port=41000),
                       "f" * 32: v2_link})
    try:
        assert peer_ssh_manager.get_manager(root) is not None, "a running TLS door keeps the v3 holders' manager"
        for link_id, door in ((LINK, "tls"), ("f" * 32, "plain")):
            with pytest.raises(PeerLinkError) as refused:
                peer_ssh_manager.reconnect_link(root, link_id)
            assert refused.value.code == f"{door}_door_checked", (link_id, refused.value.code)
        for text, door in ((_v3_text(), "tls"), (_v2_text(), "plain")):
            with pytest.raises(PeerLinkError) as refused:
                peer_ssh_manager.accept_remote_invite(root, invite=text, ssh_alias="box", may_start=False)
            assert refused.value.code == f"{door}_door_checked", (door, refused.value.code)
        assert peer_link_store.read_registry(root)["accepting"] == {}
    finally:
        with peer_ssh_manager._MANAGERS_LOCK:
            peer_ssh_manager._MANAGERS.pop(peer_ssh_manager._canonical_root(root), None)


def test_v3_status_lazy_accept_connect_and_ws_follow_the_tls_door(tmp_path, monkeypatch):
    """Circles status, WS place invalidation, lazy v3 acceptance, and Connect follow the TLS door for v3 links."""
    from ouroboros import peer_ssh_manager, place_projection
    from ouroboros.gateway import ws as gateway_ws

    root = _root(tmp_path)
    doors = {"now": _doors(plain=True, tls=False)}
    checked: list[str] = []
    sent: list[dict] = []
    connected: list[str] = []

    def check(door: str):
        def refuse(_root):
            checked.append(door)
            raise PeerLinkError(f"{door}_door_checked", f"the {door} door was checked", 503)
        return refuse

    monkeypatch.setattr(peer_channel, "door_status", lambda _root: doors["now"])
    monkeypatch.setattr(peer_channel, "require_local_door_running", check("plain"))
    monkeypatch.setattr(peer_door, "ensure_tls_door_running", check("tls"))
    monkeypatch.setattr(gateway_ws, "broadcast_ws_sync", lambda msg: sent.append(msg))
    monkeypatch.setattr(peer_ssh_manager._PeerSshManager, "_connect_ssh",
                        lambda _self, alias, **_kw: connected.append(alias) or {"link": {"link_id": LINK}})
    v3_opener = _v3_link("opener", code_confirmed_at="confirmed", ssh_alias="box", remote_door_port=41000)
    v3_receiver = _v3_link("receiver", code_confirmed_at="confirmed")
    _seed(root, links={LINK: v3_opener, "e" * 32: v3_receiver})
    try:
        # Circles status via channel_status_for_link follows the TLS door for both opener and receiver v3 rows.
        for link_id, row in ((LINK, v3_opener), ("e" * 32, v3_receiver)):
            status = peer_ssh_manager.channel_status_for_link(root, link_id, row=row)
            assert (status["state"], status["reason"], status["error_code"]) == (
                "stopped", "door_not_running", "peer_door_tls_invalid"), (link_id, status)
        doors["now"] = _doors(plain=False, tls=True)
        recv_up = peer_ssh_manager.channel_status_for_link(root, "e" * 32, row=v3_receiver)
        assert recv_up["state"] == "listening", recv_up
        assert peer_ssh_manager.channel_status_for_link(root, LINK, row=v3_opener)["reason"] != "door_not_running"

        # WS invalidation still broadcasts when only the TLS door is listening.
        place_projection.queue_peer_channel_change(root, LINK)
        _wait(lambda: sent, "place_changed was not broadcast while only the TLS door listened")
        assert sent == [{"type": "extension_lifecycle", "skill": "ouroboros", "action": "place_changed",
                         "data": {"place_id": v3_opener["place_id"]}}]

        # Connect over SSH proceeds when only the TLS door is listening.
        out = peer_ssh_manager.connect_ssh(root, ssh_alias="box", may_start=True)
        assert out["link"]["link_id"] == LINK and connected == ["box"]

        # With BOTH doors down (lazy TLS door not started yet), pasting a v3 invite checks the TLS door first,
        # while Connect refuses on the local door before touching SSH.
        doors["now"] = _doors(plain=False, tls=False)
        with peer_ssh_manager._MANAGERS_LOCK:
            peer_ssh_manager._MANAGERS.pop(peer_ssh_manager._canonical_root(root), None)
        with pytest.raises(PeerLinkError) as refused_v3:
            peer_ssh_manager.accept_remote_invite(root, invite=_v3_text(), ssh_alias="box", may_start=False)
        assert refused_v3.value.code == "tls_door_checked"
        with pytest.raises(PeerLinkError) as refused_connect:
            peer_ssh_manager.connect_ssh(root, ssh_alias="box", may_start=True)
        assert refused_connect.value.code == "plain_door_checked" and connected == ["box"]
        assert peer_link_store.read_registry(root)["accepting"] == {}
    finally:
        with peer_ssh_manager._MANAGERS_LOCK:
            peer_ssh_manager._MANAGERS.pop(peer_ssh_manager._canonical_root(root), None)
