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
                                      {"url": "http://127.0.0.1:8"}, {"session": "x"}])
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
