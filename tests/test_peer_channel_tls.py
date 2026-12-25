"""The v3 channel: pinned TLS 1.3 on every exchange and the host's propose → verify → promote of an opener's
return port (ouroboros/peer_channel_tls.py, peer_channel.py, gateways/peer.py, gateway/peer_letters_api.py,
platform_tcp_owner.py).

A v3 host reaches its opener only through ``127.0.0.1:<channel_return_port>``, the opener's ``-R`` forward, and only
after a proposal ``{session, return_port}`` passed, in order: the session ordering of the link, the listener tables of
that port (``127.0.0.1`` alone), and a pinned TLS ``{check}`` through it. Only then are ``channel_session``,
``channel_return_port`` and ``channel_return_verified_at`` written together, and only then does the link's queue wake.
The opener reaches its host through its ``-L`` end. Every v3 request is TLS 1.3 pinned to the row's
``peer_door_cert_sha256`` and dials the literal ``127.0.0.1`` or the Unix socket of that end; a channel body is at
most 4096 bytes for every link version.
"""
from __future__ import annotations

import asyncio
import json
import os
import pathlib
import shutil
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time
from types import SimpleNamespace

import httpcore
import pytest
from starlette.testclient import TestClient

from ouroboros import peer_channel, peer_channel_queue, peer_door, peer_link_store, peer_links, peer_tls, places
from ouroboros import platform_tcp_owner as tcp
from ouroboros.install_identity import acting_as
from tests._peer_letters_shared import introduce, ready_queue, task_count

_UNIX = pytest.mark.skipif(not peer_channel.is_door_supported(), reason="POSIX Unix-domain channel end")
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="live Win32 TCP tables and exclusive loopback binds")
S1, S2 = "000000000100", "000000000200"
AF_INET, AF_INET6, LISTEN = 2, 23, 2
CHANNEL = "/api/letters/channel"
RETURN_HEADER = "x-ouroboros-channel-return"
OLD_CHECK = "2000-01-01T00:00:00+00:00"


# ── installations, rows and doors ─────────────────────────────────────────────────────────────────────────────────


@pytest.fixture()
def short_tmp(tmp_path):
    """A short folder for both data roots: a POSIX door directory and its sockets must fit ``sun_path``."""
    if os.name == "nt":
        yield tmp_path
        return
    path = pathlib.Path(tempfile.mkdtemp(prefix="wp4-", dir="/tmp"))
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def _rewrite(root, link_id, **fields) -> None:
    peer_link_store.update_registry(root, lambda document: document["links"][link_id].update(fields))


def _row(root, link_id) -> dict:
    return dict(peer_link_store.read_registry(root)["links"][link_id])


def _identity(root) -> peer_tls.DoorIdentity:
    with acting_as(root):
        return peer_tls.ensure_identity(root)


def _third_identity(base: pathlib.Path) -> peer_tls.DoorIdentity:
    """A door certificate neither side of the link pins."""
    root = base / "c" / "data"
    (root / "memory").mkdir(parents=True)
    return _identity(root)


@pytest.fixture()
def v3(short_tmp, monkeypatch):
    """A (Laptop, the opener) and B (Velm, the host) as a confirmed v3 link: A's current session is ``S1``; B has not
    promoted a return port yet (its introduction stored no session and no port)."""
    pair = introduce(short_tmp, monkeypatch)
    ident_a, ident_b = _identity(pair.root_a), _identity(pair.root_b)
    _rewrite(pair.root_a, pair.link_id, transport="channel", peer_url="", invite_version=3, channel_role="opener",
             channel_session=S1, remote_door_port=41000, peer_door_cert_sha256=ident_b.cert_sha256,
             own_door_cert_sha256=ident_a.cert_sha256)
    _rewrite(pair.root_b, pair.link_id, transport="channel", peer_url="", invite_version=3, channel_role="receiver",
             channel_session="", peer_door_cert_sha256=ident_a.cert_sha256, own_door_cert_sha256=ident_b.cert_sha256)
    return SimpleNamespace(pair=pair, link=pair.link_id, root_a=pair.root_a, root_b=pair.root_b, ident_a=ident_a,
                           ident_b=ident_b, tmp=short_tmp)


def _promote_directly(v3, session: str, port: int, at: str = OLD_CHECK) -> None:
    _rewrite(v3.root_b, v3.link, channel_session=session, channel_return_port=port, channel_return_verified_at=at)


def _endpoint_fields(row: dict) -> tuple:
    return tuple(row.get(key) for key in ("channel_session", "channel_return_port", "channel_return_verified_at",
                                          "channel_updated_at", "channel_announce_seq"))


def _host_headers(v3) -> dict:
    with acting_as(v3.root_b):
        return peer_links.outgoing_link(v3.pair.place_b, drive_root=v3.root_b).auth_headers()


@pytest.fixture()
def flushes(monkeypatch):
    """Every wake of a link's queue, with that link's ``(channel_session, channel_return_port)`` at that moment."""
    seen: list = []

    def spy(root, link_id, **_kwargs):
        row = peer_link_store.read_registry(root)["links"].get(link_id) or {}
        seen.append((row.get("channel_session"), row.get("channel_return_port")))

    monkeypatch.setattr(peer_channel_queue, "trigger_link_flush", spy)
    return seen


@pytest.fixture()
def dials(monkeypatch):
    """Every connection the product opens through httpcore: ``("tcp", host, port)`` or ``("unix", path)``."""
    seen: list = []
    sync_tcp, sync_unix = httpcore.SyncBackend.connect_tcp, httpcore.SyncBackend.connect_unix_socket
    async_tcp, async_unix = httpcore.AnyIOBackend.connect_tcp, httpcore.AnyIOBackend.connect_unix_socket

    def tcp_sync(self, host, port, *args, **kwargs):
        seen.append(("tcp", host, port))
        return sync_tcp(self, host, port, *args, **kwargs)

    def unix_sync(self, path, *args, **kwargs):
        seen.append(("unix", path))
        return sync_unix(self, path, *args, **kwargs)

    async def tcp_async(self, host, port, *args, **kwargs):
        seen.append(("tcp", host, port))
        return await async_tcp(self, host, port, *args, **kwargs)

    async def unix_async(self, path, *args, **kwargs):
        seen.append(("unix", path))
        return await async_unix(self, path, *args, **kwargs)

    for backend, name, spy in ((httpcore.SyncBackend, "connect_tcp", tcp_sync),
                               (httpcore.SyncBackend, "connect_unix_socket", unix_sync),
                               (httpcore.AnyIOBackend, "connect_tcp", tcp_async),
                               (httpcore.AnyIOBackend, "connect_unix_socket", unix_async)):
        monkeypatch.setattr(backend, name, spy)
    return seen


def _v4_table(*listeners) -> bytes:
    """``MIB_TCPTABLE_OWNER_PID`` listing these ``(address, port)`` listeners (six DWORDs a row)."""
    rows = b"".join(struct.pack("<6I", LISTEN, struct.unpack("<I", socket.inet_aton(address))[0], socket.htons(port),
                                0, 0, 4242) for address, port in listeners)
    return struct.pack("<I", len(listeners)) + rows


def _v6_table(*listeners) -> bytes:
    """``MIB_TCP6TABLE_OWNER_PID``: 56-byte rows, the state after both addresses and their scope ids."""
    rows = b"".join(struct.pack("<16sII16sIIII", socket.inet_pton(socket.AF_INET6, address), 0, socket.htons(port),
                                bytes(16), 0, 0, LISTEN, 4242) for address, port in listeners)
    return struct.pack("<I", len(listeners)) + rows


def _tables(monkeypatch, v4=(), v6=(), *, unreadable=(), windows=True) -> list:
    """Stand in for the kernel listener tables of both families; return the families read."""
    read: list = []

    def fake(table_class, family=AF_INET):
        read.append(family)
        if table_class != tcp._TCP_TABLE_OWNER_PID_LISTENER or family in unreadable:
            raise OSError(f"GetExtendedTcpTable failed with Win32 error 5 (family {family})")
        return _v6_table(*v6) if family == AF_INET6 else _v4_table(*v4)

    monkeypatch.setattr(tcp, "_IS_WINDOWS", windows, raising=False)
    monkeypatch.setattr(tcp, "_read_table", fake)
    return read


def _wait(predicate, what: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while not predicate():
        assert time.monotonic() < deadline, what
        time.sleep(0.02)


def _loopback_listener() -> socket.socket:
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    sock.listen(16)
    return sock


def _closed_port() -> int:
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    sock.close()
    return port


def _unix_listener(path: pathlib.Path) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.bind(str(path))
    os.chmod(path, 0o600)
    sock.listen(16)
    return sock


def _opener_end(v3) -> tuple[pathlib.Path, socket.socket]:
    """A's ``-L`` end on POSIX: its owned ``l-<link16>.sock`` in its door directory."""
    peer_channel.ensure_door_dir(v3.root_a, create=True)
    path = peer_channel.opener_socket_path(v3.root_a, v3.link)
    return path, _unix_listener(path)


class _Door:
    """The letters door app of ``root`` served over TLS 1.3 by uvicorn on ``sock`` in its own thread. Each request is
    recorded (method, path, lower-case headers, body) and ``hook(entry)`` runs before the app answers it."""

    def __init__(self, root, identity, sock, *, door: str, hook=None) -> None:
        import uvicorn

        app = peer_door.create_peer_door_app(root, tcp_mode=door.startswith("win"), door=door,
                                             client_verifier=lambda port: (True, ""), hosting=lambda: True)
        self.requests: list = []

        async def recording(scope, receive, send):
            if scope["type"] != "http":
                await app(scope, receive, send)
                return
            entry = {"method": scope["method"], "path": scope["path"], "body": b"",
                     "headers": {k.decode("latin-1").lower(): v.decode("latin-1") for k, v in scope["headers"]}}
            self.requests.append(entry)

            async def tee():
                message = await receive()
                if message.get("type") == "http.request":
                    entry["body"] += message.get("body", b"")
                return message

            if hook is not None:
                await asyncio.to_thread(hook, entry)
            with acting_as(root):
                await app(scope, tee, send)

        context = peer_tls.server_context(identity)
        config = uvicorn.Config(recording, log_level="warning", log_config=None, proxy_headers=False, lifespan="off",
                                ssl_context_factory=lambda _config, _default: context)
        self.server = uvicorn.Server(config)
        self._sock = sock
        self._thread = threading.Thread(target=lambda: asyncio.run(self.server.serve(sockets=[sock])),
                                        name="wp4-door", daemon=True)

    def __enter__(self) -> "_Door":
        self._thread.start()
        _wait(lambda: self.server.started, "the door did not start")
        return self

    def __exit__(self, *_exc) -> None:
        self.server.should_exit = True
        self._thread.join(15)
        self._sock.close()


class _CountingTlsServer:
    """One TLS 1.3 connection on ``listener``, served with ``context``: counts completed handshakes and keeps every
    byte received after one."""

    def __init__(self, context: ssl.SSLContext, listener: socket.socket) -> None:
        self.handshakes, self.received = 0, b""
        self._context, self._listener = context, listener
        self._thread = threading.Thread(target=self._serve, name="wp4-tls-counter", daemon=True)

    def _serve(self) -> None:
        self._listener.settimeout(15)
        try:
            raw, _ = self._listener.accept()
        except OSError:
            return
        with raw:
            raw.settimeout(10)
            try:
                tls = self._context.wrap_socket(raw, server_side=True)
            except (OSError, ssl.SSLError):
                return
            self.handshakes += 1
            with tls:
                while True:
                    try:
                        chunk = tls.recv(4096)
                    except (OSError, ssl.SSLError):
                        return
                    if not chunk:
                        return
                    self.received += chunk

    def __enter__(self) -> "_CountingTlsServer":
        self._thread.start()
        return self

    def __exit__(self, *_exc) -> None:
        self._thread.join(15)
        self._listener.close()


def _door_client(root, door: str) -> TestClient:
    app = peer_door.create_peer_door_app(root, tcp_mode=door.startswith("win"), door=door,
                                         client_verifier=lambda port: (True, ""), hosting=lambda: True)

    async def as_root(scope, receive, send):
        with acting_as(root):
            await app(scope, receive, send)

    return TestClient(as_root, base_url="http://peer.localhost", client=("127.0.0.1", 50123))


def _propose(v3, body, *, door: str = "win_tls"):
    """A's proposal as it reaches B's TLS door over A's ``-L`` end."""
    with _door_client(v3.root_b, door) as client:
        return client.post(CHANNEL, json=body, headers=v3.pair.headers())


def _refusal(answer) -> tuple:
    body = answer.json()
    return answer.status_code, body.get("refusal_code"), body.get("return_check")


# ── propose → verify → promote on the host ────────────────────────────────────────────────────────────────────────


def test_a_proven_return_port_is_promoted_before_the_queue_of_the_link_wakes(v3, flushes, dials, monkeypatch):
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    read = _tables(monkeypatch, v4=[("127.0.0.1", port)], v6=[("::1", port)])
    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls") as door_a:
        answer = _propose(v3, {"session": S1, "return_port": port})
    assert answer.status_code == 200, answer.text
    assert {key: answer.json()[key] for key in ("ok", "link_id", "session", "return_port", "return_check")} == {
        "ok": True, "link_id": v3.link, "session": S1, "return_port": port, "return_check": "verified"}
    row = _row(v3.root_b, v3.link)
    assert (row["channel_session"], row["channel_return_port"]) == (S1, port) and row["channel_return_verified_at"]
    assert flushes == [(S1, port)], "the queue wakes once, after the row names the verified end"
    assert dials == [("tcp", "127.0.0.1", port)], "the check dials the literal loopback address and nothing else"
    assert sorted(read) == [AF_INET, AF_INET6]
    [check] = door_a.requests
    assert (check["method"], check["path"], check["headers"][RETURN_HEADER]) == ("POST", CHANNEL, "1")
    assert json.loads(check["body"]) == {"check": S1} and len(check["body"]) < 64


def test_a_return_port_presenting_another_certificate_gets_no_http_byte_and_changes_nothing(v3, flushes, dials,
                                                                                             monkeypatch):
    listener = _loopback_listener()
    port = listener.getsockname()[1]
    _tables(monkeypatch, v4=[("127.0.0.1", port)])
    before = _endpoint_fields(_row(v3.root_b, v3.link))
    with _CountingTlsServer(peer_tls.server_context(_third_identity(v3.tmp)), listener) as server:
        answer = _propose(v3, {"session": S1, "return_port": port})
    assert _refusal(answer) == (409, "channel_return_unverified", "mismatch")
    assert (server.handshakes, server.received) == (1, b""), "the pin fails before the first HTTP byte"
    assert _endpoint_fields(_row(v3.root_b, v3.link)) == before and flushes == []
    assert dials == [("tcp", "127.0.0.1", port)]


def test_a_return_port_nobody_answers_on_is_unavailable_and_changes_nothing(v3, flushes, monkeypatch):
    port = _closed_port()
    _tables(monkeypatch, v4=[("127.0.0.1", port)])
    before = _endpoint_fields(_row(v3.root_b, v3.link))
    answer = _propose(v3, {"session": S1, "return_port": port})
    assert _refusal(answer) == (409, "channel_return_unverified", "unavailable")
    assert _endpoint_fields(_row(v3.root_b, v3.link)) == before and flushes == []


@pytest.mark.parametrize("v4,v6", [
    (["127.0.0.1", "0.0.0.0"], []),
    (["127.0.0.1"], ["::"]),
    (["127.0.0.1"], ["::ffff:127.0.0.1"]),
    (["127.0.0.1", "192.168.1.20"], []),
    (["0.0.0.0"], []),
    ([], ["::1"]),
    ([], []),
], ids=["wildcard-ipv4", "wildcard-ipv6", "mapped-ipv6", "lan-ipv4", "wildcard-only", "ipv6-loopback-only", "none"])
def test_a_return_port_not_held_by_127_0_0_1_alone_is_refused_before_any_dial(v3, flushes, dials, monkeypatch, v4, v6):
    port = 41234  # nothing listens here: nothing may dial it either
    _tables(monkeypatch, v4=[(address, port) for address in v4], v6=[(address, port) for address in v6])
    before = _endpoint_fields(_row(v3.root_b, v3.link))
    answer = _propose(v3, {"session": S1, "return_port": port})
    assert _refusal(answer) == (409, "gateway_ports_exposed", "mismatch")
    assert dials == [] and flushes == [] and _endpoint_fields(_row(v3.root_b, v3.link)) == before


@pytest.mark.parametrize("unreadable,windows", [((AF_INET6,), True), ((AF_INET,), True), ((), False)],
                         ids=["ipv6-table-unreadable", "ipv4-table-unreadable", "not-windows"])
def test_a_listener_table_that_cannot_be_read_refuses_the_return_port(v3, flushes, dials, monkeypatch, unreadable,
                                                                       windows):
    port = 41235
    read = _tables(monkeypatch, v4=[("127.0.0.1", port)], unreadable=unreadable, windows=windows)
    answer = _propose(v3, {"session": S1, "return_port": port})
    assert _refusal(answer) == (409, "gateway_ports_exposed", "mismatch")
    assert dials == [] and flushes == []
    assert bool(read) is windows, "off Windows no table is read at all"


@pytest.mark.parametrize("promoted,proposed", [((S1, 41001), (S1, 41002)), ((S2, 41001), (S1, 41001)),
                                               ((S2, 41001), (S1, 41009))],
                         ids=["same-session-other-port", "older-session", "older-session-other-port"])
def test_an_older_session_or_a_moved_port_of_the_same_session_is_stale_before_any_check(v3, flushes, dials,
                                                                                        monkeypatch, promoted,
                                                                                        proposed):
    _promote_directly(v3, *promoted)
    read = _tables(monkeypatch, v4=[("127.0.0.1", proposed[1])])
    before = _endpoint_fields(_row(v3.root_b, v3.link))
    answer = _propose(v3, {"session": proposed[0], "return_port": proposed[1]})
    assert _refusal(answer) == (409, "channel_session_stale", "mismatch")
    assert read == [] and dials == [] and flushes == []
    assert _endpoint_fields(_row(v3.root_b, v3.link)) == before


def test_the_promoted_session_and_port_proposed_again_are_checked_again_and_kept(v3, flushes, dials, monkeypatch):
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    _promote_directly(v3, S1, port)
    _tables(monkeypatch, v4=[("127.0.0.1", port)])
    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls"):
        answer = _propose(v3, {"session": S1, "return_port": port})
    assert answer.status_code == 200, answer.text
    assert (answer.json()["changed"], answer.json()["return_check"]) == (False, "verified")
    row = _row(v3.root_b, v3.link)
    assert (row["channel_session"], row["channel_return_port"]) == (S1, port)
    assert row["channel_return_verified_at"] != OLD_CHECK
    assert flushes == [(S1, port)] and dials == [("tcp", "127.0.0.1", port)]


def test_a_check_finishing_after_a_newer_session_was_promoted_writes_nothing(v3, flushes, monkeypatch):
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    _tables(monkeypatch, v4=[("127.0.0.1", port)])

    def newer_meanwhile(_entry):  # the next rise of A's channel is promoted while this check is on its way
        _promote_directly(v3, S2, 41999, at="2026-12-08T00:00:00+00:00")

    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls", hook=newer_meanwhile) as door_a:
        answer = _propose(v3, {"session": S1, "return_port": port})
    assert len(door_a.requests) == 1, "the check itself reached A and was acknowledged"
    assert _refusal(answer) == (409, "channel_session_stale", "mismatch")
    row = _row(v3.root_b, v3.link)
    assert (row["channel_session"], row["channel_return_port"]) == (S2, 41999) and flushes == []


@pytest.mark.parametrize("change,code,status", [
    ({"revoked_at": "2026-12-08T00:00:00+00:00"}, "link_unknown", 401),
    ({"peer_install_id": "another-install"}, "install_mismatch", 403),
    ({"own_install_id": "another-install"}, "install_mismatch", 403),
    ({"peer_door_cert_sha256": "e" * 64}, "channel_session_stale", 409),
    ({"invite_version": 2}, "channel_session_stale", 409),
], ids=["revoked", "peer-install", "own-install", "pin", "version"])
def test_promotion_reads_the_link_again_under_the_registry_lock(v3, flushes, monkeypatch, change, code, status):
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    _tables(monkeypatch, v4=[("127.0.0.1", port)])
    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls", hook=lambda _entry: _rewrite(v3.root_b, v3.link, **change)):
        answer = _propose(v3, {"session": S1, "return_port": port})
    assert (answer.status_code, answer.json()["refusal_code"]) == (status, code)
    row = _row(v3.root_b, v3.link)
    assert (row["channel_session"], row.get("channel_return_port"), row.get("channel_return_verified_at")) == (
        "", None, None)
    assert flushes == []


@pytest.mark.parametrize("body,code", [
    ({"session": S1}, "invalid_request"),
    ({"session": S1, "return_port": None}, "invalid_request"),
    ({"session": S1, "return_port": "41000"}, "invalid_request"),
    ({"session": S1, "return_port": 41000.0}, "invalid_request"),
    ({"session": S1, "return_port": True}, "invalid_request"),
    ({"session": S1, "return_port": 0}, "invalid_request"),
    ({"session": S1, "return_port": 65536}, "invalid_request"),
    ({"session": "XYZ", "return_port": 41000}, "invalid_session"),
    ({"session": S1, "return_port": 41000, "door_port": 1}, "unexpected_fields"),
    ({"return_port": 41000}, "unexpected_fields"),
    ({}, "unexpected_fields"),
])
def test_a_malformed_proposal_is_refused_before_any_table_read_dial_or_write(v3, flushes, dials, monkeypatch, body,
                                                                             code):
    read = _tables(monkeypatch, v4=[("127.0.0.1", 41000)])
    before = _endpoint_fields(_row(v3.root_b, v3.link))
    answer = _propose(v3, body)
    assert (answer.status_code, answer.json()["refusal_code"]) == (400, code), answer.text
    assert read == [] and dials == [] and flushes == []
    assert _endpoint_fields(_row(v3.root_b, v3.link)) == before


@pytest.mark.parametrize("role", ["receiver", "opener"])
def test_a_v2_channel_call_naming_a_return_port_is_refused_as_before(short_tmp, monkeypatch, role):
    pair = introduce(short_tmp, monkeypatch)
    _rewrite(pair.root_b, pair.link_id, transport="channel", peer_url="", channel_role=role, channel_session=S1)
    with _door_client(pair.root_b, "uds_plain") as client:
        answer = client.post(CHANNEL, json={"session": S1, "return_port": 41000}, headers=pair.headers())
    assert (answer.status_code, answer.json()["refusal_code"]) == (400, "unexpected_fields")
    assert "return_check" not in answer.json()


# ── the opener side of the host's check ───────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("door", ["uds_tls", "win_tls"])
def test_a_v3_opener_answers_its_hosts_check_with_its_current_session(v3, monkeypatch, door):
    headers = _host_headers(v3)
    with _door_client(v3.root_a, door) as client:
        ack = client.post(CHANNEL, json={"check": S1}, headers={**headers, "X-Ouroboros-Channel-Return": "1"})
        plain = client.post(CHANNEL, json={"check": S1}, headers=headers)
        stale = client.post(CHANNEL, json={"check": S2}, headers={**headers, "X-Ouroboros-Channel-Return": "1"})
        proposal = client.post(CHANNEL, json={"session": S1, "return_port": 41000}, headers=headers)
    expected = {"ok": True, "link_id": v3.link, "session": S1, "code_check": "confirmed"}
    assert (ack.status_code, ack.json()) == (200, expected), "an opener has no return port of its own to check"
    assert (plain.status_code, plain.json()) == (200, expected)
    assert (stale.status_code, stale.json()["refusal_code"]) == (409, "channel_session_stale")
    assert (proposal.status_code, proposal.json()["refusal_code"]) == (400, "unexpected_fields")
    assert _row(v3.root_a, v3.link)["channel_session"] == S1


# ── every v3 send is pinned TLS on the promoted or local end ──────────────────────────────────────────────────────


def test_the_host_checks_its_opener_only_through_the_promoted_return_port(v3, dials, monkeypatch):
    from ouroboros.peer_link_store import PeerLinkError

    with acting_as(v3.root_b), pytest.raises(PeerLinkError) as missing:
        peer_channel.check_channel(v3.root_b, v3.link, S1)
    assert missing.value.code == "channel_end_missing" and dials == []
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    _promote_directly(v3, S1, port)
    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls") as door_a, acting_as(v3.root_b):
        ack = peer_channel.check_channel(v3.root_b, v3.link, S1)
    assert (ack["session"], ack["code_check"]) == (S1, "confirmed")
    assert dials == [("tcp", "127.0.0.1", port)]
    [check] = door_a.requests
    assert RETURN_HEADER not in check["headers"] and json.loads(check["body"]) == {"check": S1}


def test_the_hosts_reads_and_its_stop_reach_the_opener_only_over_the_promoted_return_port(v3, dials, monkeypatch):
    from ouroboros.gateways.peer import PeerGateway

    sock = _loopback_listener()
    port = sock.getsockname()[1]
    _promote_directly(v3, S1, port)
    codes = []
    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls") as door_a, acting_as(v3.root_b):
        link = peer_links.outgoing_link(v3.pair.place_b, drive_root=v3.root_b)
        with PeerGateway(link, timeout_sec=10) as gateway:
            for call in (lambda: gateway.get_run("no-such-letter"),
                         lambda: gateway.get_run("no-such-letter", for_stop=True),
                         lambda: gateway.cancel_run("no-such-letter")):
                with pytest.raises(Exception) as refused:
                    call()
                codes.append(getattr(refused.value, "code", ""))
    assert codes == ["letter_not_found"] * 3, codes
    assert [(entry["method"], entry["path"]) for entry in door_a.requests] == [
        ("GET", "/api/letters/no-such-letter"), ("GET", "/api/letters/no-such-letter/state"),
        ("POST", "/api/letters/no-such-letter/cancel")]
    assert dials == [("tcp", "127.0.0.1", port)] * 3


def test_an_unpromoted_or_vanished_return_port_leaves_the_hosts_sends_unsent(v3, dials, monkeypatch):
    from ouroboros.gateways.peer import PeerGateway

    with acting_as(v3.root_b):
        link = peer_links.outgoing_link(v3.pair.place_b, drive_root=v3.root_b)
        assert peer_channel.link_target_valid(link) == (True, "", "")
        with PeerGateway(link, timeout_sec=5) as gateway, pytest.raises(Exception) as unpromoted:
            gateway.get_run("no-such-letter")
    assert unpromoted.value.code == "channel_unavailable" and unpromoted.value.channel_connect_failed
    assert dials == []
    vanished = _closed_port()  # D6: a stale -R end, its SSH session gone without a word
    _promote_directly(v3, S1, vanished)
    with acting_as(v3.root_b), PeerGateway(link, timeout_sec=5) as gateway, pytest.raises(Exception) as gone:
        gateway.get_run("no-such-letter")
    assert gone.value.code == "channel_unavailable" and gone.value.channel_connect_failed
    assert dials == [("tcp", "127.0.0.1", vanished)]


def test_a_registry_that_cannot_be_read_keeps_a_windows_hosts_sends_owed(v3, monkeypatch):
    """N4: a v3 host on Windows whose registry cannot be read now tries again later; its link is not refused."""
    from ouroboros import peer_replies

    def unreadable(_root):
        raise peer_link_store.PeerLinkError("peer_links_unreadable", "state/peer_links.json needs repair", 503)

    monkeypatch.setattr(peer_channel, "IS_WINDOWS", True)
    with acting_as(v3.root_b):
        link = peer_links.outgoing_link(v3.pair.place_b, drive_root=v3.root_b)
        assert link.channel_role == "receiver" and peer_channel.link_target_valid(link) == (True, "", "")
        monkeypatch.setattr(peer_link_store, "read_registry", unreadable)
        ok, code, message = peer_channel.link_target_valid(link)
    assert (ok, code) == (False, "peer_links_unreadable"), message
    assert code in peer_replies.STILL_OWED and "nothing was sent" in message


@_UNIX
def test_the_openers_letters_reach_its_host_only_over_pinned_tls_on_its_local_end(v3, dials, monkeypatch):
    from ouroboros.gateways.peer import PeerGateway

    ready_queue(monkeypatch, v3.root_b)
    path, sock = _opener_end(v3)
    letter = {"letter_id": "wp4-letter-1", "text": "Count the files in /tmp.", "protocol": 1}
    with _Door(v3.root_b, v3.ident_b, sock, door="uds_tls") as door_b, acting_as(v3.root_a):
        link = peer_links.outgoing_link(v3.pair.place_a, drive_root=v3.root_a)
        assert peer_channel.link_target_valid(link) == (True, "", "")
        with PeerGateway(link, timeout_sec=10) as gateway:
            first = gateway.start_run(dict(letter))
            again = gateway.start_run(dict(letter))
            detail = gateway.get_run("wp4-letter-1")
    assert first["runId"] == again["runId"] == detail["runId"] == "wp4-letter-1"
    assert task_count(v3.root_b) == 1, "the same letter_id twice is one piece of work"
    assert [(entry["method"], entry["path"]) for entry in door_b.requests] == [
        ("POST", "/api/letters"), ("POST", "/api/letters"), ("GET", "/api/letters/wp4-letter-1")]
    assert dials == [("unix", str(path))] * 3


@_UNIX
def test_a_local_end_presenting_another_certificate_gets_no_letter(v3, monkeypatch):
    from ouroboros.gateways.peer import PeerGateway

    path, listener = _opener_end(v3)
    with _CountingTlsServer(peer_tls.server_context(_third_identity(v3.tmp)), listener) as server, \
            acting_as(v3.root_a):
        link = peer_links.outgoing_link(v3.pair.place_a, drive_root=v3.root_a)
        with PeerGateway(link, timeout_sec=5) as gateway, pytest.raises(Exception) as refused:
            gateway.start_run({"letter_id": "wp4-letter-2", "text": "Count the files in /tmp.", "protocol": 1})
    assert refused.value.code == "channel_unavailable" and refused.value.channel_connect_failed
    assert (server.handshakes, server.received) == (1, b"")


@_UNIX
def test_a_paused_openers_stop_and_its_read_back_still_go_over_pinned_tls(v3, dials, monkeypatch):
    from ouroboros.gateways.peer import PeerGateway

    ready_queue(monkeypatch, v3.root_b)
    path, sock = _opener_end(v3)
    with _Door(v3.root_b, v3.ident_b, sock, door="uds_tls") as door_b, acting_as(v3.root_a):
        link = peer_links.outgoing_link(v3.pair.place_a, drive_root=v3.root_a)
        with PeerGateway(link, timeout_sec=10) as gateway:
            gateway.start_run({"letter_id": "wp4-stop-1", "text": "Count the files in /tmp.", "protocol": 1})
            places.edit_place(v3.root_a, v3.pair.place_a, "set_state", author=places.AUTHOR_OWNER, state="paused")
            stopped = gateway.cancel_run("wp4-stop-1")
            state = gateway.get_run("wp4-stop-1", for_stop=True)
            with pytest.raises(Exception) as ordinary:
                gateway.get_run("wp4-stop-1")
    assert stopped["accepted"] is True and state["runId"] == "wp4-stop-1"
    assert ordinary.value.code == "peer_link_unavailable"
    assert [(entry["method"], entry["path"]) for entry in door_b.requests] == [
        ("POST", "/api/letters"), ("POST", "/api/letters/wp4-stop-1/cancel"), ("GET", "/api/letters/wp4-stop-1/state")]
    assert dials == [("unix", str(path))] * 3


def test_a_windows_openers_end_is_owner_checked_then_pinned_before_its_first_request(v3, dials, monkeypatch):
    from ouroboros import peer_win_endpoint
    from ouroboros.gateways.peer import PeerGateway

    sock = _loopback_listener()
    port = sock.getsockname()[1]
    endpoint = peer_win_endpoint.WindowsChannelEndpoint(link_id=v3.link, generation="g1", session=S1, port=port,
                                                        ssh_pid=4242, ssh_birth="win-filetime:1")
    owner_checks: list = []
    door_b = _Door(v3.root_b, v3.ident_b, sock, door="win_tls")
    monkeypatch.setattr(peer_channel, "IS_WINDOWS", True)
    monkeypatch.setattr(peer_win_endpoint, "live_endpoint",
                        lambda root, link_id: endpoint if link_id == v3.link else None)
    monkeypatch.setattr(peer_win_endpoint, "verify_endpoint_socket",
                        lambda ep, s: owner_checks.append((ep.port, s.getpeername()[1], len(door_b.requests))))
    with door_b, acting_as(v3.root_a):
        link = peer_links.outgoing_link(v3.pair.place_a, drive_root=v3.root_a)
        assert peer_channel.link_target_valid(link) == (True, "", "")
        with PeerGateway(link, timeout_sec=10) as gateway, pytest.raises(Exception) as unknown:
            gateway.get_run("no-such-letter")
    assert unknown.value.code == "letter_not_found"
    assert owner_checks == [(port, port, 0)], "the ssh.exe owner is proven before any byte reaches the door"
    assert dials == [("tcp", "127.0.0.1", port)]
    assert [(entry["method"], entry["path"]) for entry in door_b.requests] == [("GET", "/api/letters/no-such-letter")]


def test_the_hosts_start_and_wake_leave_the_openers_session_and_the_promoted_port_alone(v3, flushes, monkeypatch):
    sock = _loopback_listener()
    port = sock.getsockname()[1]
    _promote_directly(v3, S1, port)
    before_b = _endpoint_fields(_row(v3.root_b, v3.link))
    with _Door(v3.root_a, v3.ident_a, sock, door="uds_tls") as door_a, acting_as(v3.root_b):
        peer_channel.announce_existing_channels_at_start(v3.root_b)
        for thread in threading.enumerate():
            if thread.name == "peer-channel-start-announce":
                thread.join(15)
        woke = peer_channel.announce_channel(v3.root_b, v3.link)
    assert woke["session"] == S1
    assert _row(v3.root_a, v3.link)["channel_session"] == S1
    after_b = _row(v3.root_b, v3.link)
    assert (after_b["channel_session"], after_b["channel_return_port"], after_b["channel_return_verified_at"]) == (
        before_b[0], before_b[1], before_b[2])
    assert [json.loads(entry["body"]) for entry in door_a.requests] == [{"session": S1}]


# ── the bound on a channel body ───────────────────────────────────────────────────────────────────────────────────


_MARKER = "wp4-oversized-marker"


def _padded(fields: dict, size: int) -> bytes:
    """``fields`` plus a ``pad`` key, serialized to exactly ``size`` bytes."""
    base = json.dumps({**fields, "pad": _MARKER}).encode()
    return json.dumps({**fields, "pad": _MARKER + "x" * (size - len(base))}).encode()


_ROWS = {
    "v2-receiver": ("uds_plain", {"channel_role": "receiver"}),
    "v2-opener": ("uds_plain", {"channel_role": "opener"}),
    "v3-receiver": ("win_tls", {"channel_role": "receiver", "invite_version": 3, "peer_door_cert_sha256": "c" * 64,
                                "own_door_cert_sha256": "d" * 64}),
    "v3-opener": ("uds_tls", {"channel_role": "opener", "invite_version": 3, "peer_door_cert_sha256": "c" * 64,
                              "own_door_cert_sha256": "d" * 64}),
}


@pytest.mark.parametrize("streamed", [False, True], ids=["declared", "streamed"])
@pytest.mark.parametrize("shape", sorted(_ROWS))
def test_a_channel_body_over_4096_bytes_is_refused_before_it_is_decoded(short_tmp, monkeypatch, shape, streamed):
    from ouroboros.gateway import peer_letters_api

    pair = introduce(short_tmp, monkeypatch)
    door, fields = _ROWS[shape]
    _rewrite(pair.root_b, pair.link_id, transport="channel", peer_url="", channel_session=S1, **fields)
    reached, decoded = [], []
    for name in ("set_channel_session", "check_channel_session"):
        monkeypatch.setattr(peer_channel, name, lambda *a, _name=name, **k: reached.append(_name))
    real_loads = json.loads

    def loads(text, *args, **kwargs):
        if _MARKER in (text.decode("utf-8", "replace") if isinstance(text, (bytes, bytearray)) else str(text)):
            decoded.append(len(text))
        return real_loads(text, *args, **kwargs)

    body = _padded({"session": S1}, peer_letters_api.CHANNEL_MAX_BYTES + 1)
    monkeypatch.setattr(json, "loads", loads)
    with _door_client(pair.root_b, door) as client:
        content = iter([body[:2048], body[2048:]]) if streamed else body
        answer = client.post(CHANNEL, content=content, headers=pair.headers())
    monkeypatch.setattr(json, "loads", real_loads)
    assert (answer.status_code, answer.json()["refusal_code"]) == (400, "invalid_request"), answer.text
    assert reached == [] and decoded == []


def test_a_channel_body_of_exactly_4096_bytes_is_read(short_tmp, monkeypatch):
    from ouroboros.gateway import peer_letters_api

    pair = introduce(short_tmp, monkeypatch)
    _rewrite(pair.root_b, pair.link_id, transport="channel", peer_url="", channel_role="receiver", channel_session=S1)
    body = _padded({"session": S1}, 4096)
    assert len(body) == peer_letters_api.CHANNEL_MAX_BYTES == 4096
    with _door_client(pair.root_b, "uds_plain") as client:
        answer = client.post(CHANNEL, content=body, headers=pair.headers())
    assert (answer.status_code, answer.json()["refusal_code"]) == (400, "unexpected_fields")


def test_every_channel_body_this_installation_sends_is_far_under_the_bound():
    from ouroboros.gateway import peer_letters_api

    largest = {"session": "f" * 12, "return_port": 65535}  # a v3 proposal; {"session"} and {"check"} are shorter
    sizes = [len(json.dumps(body).encode()) for body in ({"session": "f" * 12}, {"check": "f" * 12}, largest)]
    assert max(sizes) < 64 < peer_letters_api.CHANNEL_MAX_BYTES


# ── Windows only: the real listener tables and the real opener end ───────────────────────────────────────────────


def _ipv6_listener(address: str, port: int) -> socket.socket:
    sock = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
    sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
    sock.bind((address, port))
    sock.listen(1)
    return sock


@_WINDOWS
def test_live_an_exclusive_loopback_return_port_is_proven_and_promoted(v3, flushes, dials):
    sock = tcp.bind_windows_exclusive_loopback(0)
    port = sock.getsockname()[1]
    with _Door(v3.root_a, v3.ident_a, sock, door="win_tls"):
        answer = _propose(v3, {"session": S1, "return_port": port})
    assert answer.status_code == 200 and answer.json()["return_check"] == "verified", answer.text
    row = _row(v3.root_b, v3.link)
    assert (row["channel_session"], row["channel_return_port"]) == (S1, port) and flushes == [(S1, port)]
    assert dials == [("tcp", "127.0.0.1", port)]


@_WINDOWS
def test_live_a_wildcard_ipv6_listener_on_the_return_port_refuses_it_before_any_dial(v3, flushes, dials):
    sock = tcp.bind_windows_exclusive_loopback(0)
    port = sock.getsockname()[1]
    squatter = _ipv6_listener("::", port)
    try:
        answer = _propose(v3, {"session": S1, "return_port": port})
    finally:
        squatter.close()
        sock.close()
    assert _refusal(answer) == (409, "gateway_ports_exposed", "mismatch")
    assert dials == [] and flushes == [] and not _row(v3.root_b, v3.link).get("channel_return_port")


@_WINDOWS
def test_live_a_windows_openers_verified_end_carries_pinned_tls(v3, dials):
    from ouroboros import peer_win_endpoint
    from ouroboros.gateways.peer import PeerGateway
    from ouroboros.platform_layer import process_start_time

    sock = tcp.bind_windows_exclusive_loopback(0)  # stands in for ssh.exe's -L listener, held by this process
    port = sock.getsockname()[1]
    # A rise's generation is its own 12-hex session (``peer_win_endpoint._parse``); QUAL-18's "g1" was refused.
    endpoint = peer_win_endpoint.WindowsChannelEndpoint(link_id=v3.link, generation=S1, session=S1, port=port,
                                                        ssh_pid=os.getpid(), ssh_birth=process_start_time(os.getpid()))
    with acting_as(v3.root_a):
        peer_win_endpoint.write_descriptor(v3.root_a, endpoint)
        assert peer_win_endpoint.live_endpoint(v3.root_a, v3.link) == endpoint
    with _Door(v3.root_b, v3.ident_b, sock, door="win_tls") as door_b, acting_as(v3.root_a):
        link = peer_links.outgoing_link(v3.pair.place_a, drive_root=v3.root_a)
        with PeerGateway(link, timeout_sec=10) as gateway, pytest.raises(Exception) as unknown:
            gateway.get_run("no-such-letter")
    assert unknown.value.code == "letter_not_found"
    assert dials == [("tcp", "127.0.0.1", port)]
    assert [(entry["method"], entry["path"]) for entry in door_b.requests] == [("GET", "/api/letters/no-such-letter")]
