"""The per-install TLS identity and the pinned dialling side of the v3 letters door (ouroboros/peer_tls.py).

One owner-only PEM, ``state/peer_tls/door.pem``, holds the door's private key and its self-signed leaf. A dialler
speaks TLS 1.3 only, trusts no CA and sends no byte of HTTP until the SHA-256 of the leaf the door presented equals
the pinned ``door_cert_sha256``; every dial goes to the literal ``127.0.0.1`` or to a Unix socket path.
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime
import hashlib
import ipaddress
import json
import os
import pathlib
import socket
import ssl
import stat
import struct
import sys
import tempfile
import threading
import time

import pytest

from ouroboros.peer_link_store import PeerLinkError

_POSIX = pytest.mark.skipif(sys.platform == "win32", reason="POSIX modes and owners")
_WINDOWS = pytest.mark.skipif(sys.platform != "win32", reason="the owner-only DACL exists on Windows only")
_UNIX_SOCKETS = hasattr(socket, "AF_UNIX") and sys.platform != "win32"


def _tls():
    from ouroboros import peer_tls

    return peer_tls


def _mint(*, ca: bool = False, signer=None, cn: str = "ouroboros-peer-door") -> dict:
    """An independent ECDSA P-256 identity (the product's own minting is what the profile test checks)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    now = datetime.datetime.now(datetime.timezone.utc)
    issuer_key, issuer_name = (signer["key"], signer["cert"].subject) if signer else (key, name)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(issuer_name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - datetime.timedelta(minutes=5))
            .not_valid_after(now + datetime.timedelta(days=30))
            .add_extension(x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName("peer.localhost"),
                                                        x509.IPAddress(ipaddress.IPv4Address("127.0.0.1"))]),
                           critical=False)
            .sign(issuer_key, hashes.SHA256()))
    key_pem = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                serialization.NoEncryption())
    cert_pem = cert.public_bytes(serialization.Encoding.PEM)
    der = cert.public_bytes(serialization.Encoding.DER)
    return {"key": key, "cert": cert, "key_pem": key_pem, "cert_pem": cert_pem, "pem": key_pem + cert_pem,
            "sha256": hashlib.sha256(der).hexdigest()}


def _server_context(pem: bytes, *, tls12_only: bool = False) -> ssl.SSLContext:
    """A test server context loading ``pem`` (key + leaf, optionally followed by a chain)."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    if tls12_only:
        ctx.minimum_version = ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    else:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    with tempfile.TemporaryDirectory(prefix="wp2-tls-") as tmp:
        path = pathlib.Path(tmp) / "server.pem"
        path.write_bytes(pem)
        ctx.load_cert_chain(certfile=str(path))
    return ctx


class _TlsServer:
    """A loopback TLS server in a thread: counts, per connection, the application bytes received after its
    handshake and answers a complete request with ``200 ok``."""

    def __init__(self, context: ssl.SSLContext, *, uds: pathlib.Path | None = None) -> None:
        if uds is not None:
            self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            self.sock.bind(str(uds))
            self.endpoint: object = uds
        else:
            self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.sock.bind(("127.0.0.1", 0))
            self.endpoint = int(self.sock.getsockname()[1])
        self.sock.listen(8)
        self.sock.settimeout(0.1)
        self.context = context
        self.received: list[bytes] = []
        self.handshakes: list[str] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="wp2-tls-server", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except (socket.timeout, OSError):
                continue
            conn.settimeout(5)
            try:
                tls = self.context.wrap_socket(conn, server_side=True)
            except (ssl.SSLError, OSError) as exc:
                self.handshakes.append(f"refused: {type(exc).__name__}")
                conn.close()
                continue
            self.handshakes.append("ok")
            got = b""
            try:
                while b"\r\n\r\n" not in got:
                    chunk = tls.recv(4096)
                    if not chunk:
                        break
                    got += chunk
                if b"\r\n\r\n" in got:
                    tls.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\nok")
            except (ssl.SSLError, OSError):
                pass
            finally:
                self.received.append(got)
                with contextlib.suppress(OSError):
                    tls.close()

    def wait(self, count: int = 1, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while len(self.received) + sum(1 for h in self.handshakes if h != "ok") < count:
            assert time.monotonic() < deadline, f"the test server saw {self.handshakes} / {self.received}"
            time.sleep(0.01)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(5)
        self.sock.close()


@pytest.fixture()
def uds_dir():
    """A short private directory for Unix sockets (macOS caps their path near 104 bytes)."""
    path = pathlib.Path(tempfile.mkdtemp(prefix="wp2-", dir="/tmp" if sys.platform != "win32" else None))
    os.chmod(path, 0o700)
    yield path
    for child in path.iterdir():
        child.unlink()
    path.rmdir()


def _transports():
    return ["tcp", "uds"] if _UNIX_SOCKETS else ["tcp"]


def _serve(context: ssl.SSLContext, transport: str, uds_dir: pathlib.Path) -> _TlsServer:
    return _TlsServer(context, uds=uds_dir / "door-tls.sock" if transport == "uds" else None)


def _blocks(data: bytes) -> list[str]:
    return [line.decode()[11:-5] for line in data.splitlines() if line.startswith(b"-----BEGIN ")]


# ── the identity ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_no_identity_exists_before_one_is_needed(tmp_path):
    peer_tls = _tls()
    assert peer_tls.read_identity(tmp_path) is None
    assert not (tmp_path / "state" / "peer_tls").exists()


def test_identity_is_one_owner_only_pem_with_the_planned_leaf(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    peer_tls = _tls()
    identity = peer_tls.ensure_identity(tmp_path)
    path = tmp_path / "state" / "peer_tls" / "door.pem"
    assert pathlib.Path(identity.path) == path == peer_tls.pem_path(tmp_path)
    data = path.read_bytes()
    assert _blocks(data) == ["PRIVATE KEY", "CERTIFICATE"]
    key = serialization.load_pem_private_key(data, password=None)
    cert = x509.load_pem_x509_certificate(data)
    assert isinstance(key, ec.EllipticCurvePrivateKey) and key.curve.name == "secp256r1"
    assert key.public_key().public_numbers() == cert.public_key().public_numbers()
    constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints)
    assert constraints.critical and constraints.value.ca is False
    assert ExtendedKeyUsageOID.SERVER_AUTH in cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value == "ouroboros-peer-door"
    names = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert names.get_values_for_type(x509.DNSName) == ["peer.localhost"]
    assert [str(ip) for ip in names.get_values_for_type(x509.IPAddress)] == ["127.0.0.1"]
    assert 3640 <= (cert.not_valid_after_utc - cert.not_valid_before_utc).days <= 3660
    assert identity.cert_sha256 == hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()
    if sys.platform != "win32":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


def test_identity_is_minted_once_and_then_only_read(tmp_path):
    peer_tls = _tls()
    first = peer_tls.ensure_identity(tmp_path)
    path = pathlib.Path(first.path)
    before = (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns)
    again, read = peer_tls.ensure_identity(tmp_path), peer_tls.read_identity(tmp_path)
    assert again.cert_sha256 == read.cert_sha256 == first.cert_sha256
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


def test_identity_lands_through_the_owner_only_writer(tmp_path, monkeypatch):
    from ouroboros import utils

    peer_tls = _tls()
    writes, original = [], utils.write_owner_only_bytes

    def spy(path, content, **kwargs):
        writes.append(pathlib.Path(path))
        return original(path, content, **kwargs)

    monkeypatch.setattr(utils, "write_owner_only_bytes", spy)
    peer_tls.ensure_identity(tmp_path)
    assert writes == [tmp_path / "state" / "peer_tls" / "door.pem"]


def _damaged_variants() -> dict:
    good, other, ca = _mint(), _mint(), _mint(ca=True)
    second_leaf = _mint(cn="another")
    return {
        "truncated": good["pem"][: len(good["pem"]) // 2],
        "corrupted": good["key_pem"] + good["cert_pem"].replace(b"M", b"!", 3),
        "empty": b"",
        "certificate only": good["cert_pem"],
        "key only": good["key_pem"],
        "key of another certificate": good["key_pem"] + other["cert_pem"],
        "two certificates": good["pem"] + second_leaf["cert_pem"],
        "a CA certificate": ca["pem"],
        "text around the blocks": b"note\n" + good["pem"],
        "oversized": good["pem"] + b"\n" * (16384 - len(good["pem"]) + 1),
    }


@pytest.mark.parametrize("kind", list(_damaged_variants()))
def test_a_damaged_pem_is_refused_and_left_as_it_is(tmp_path, kind):
    peer_tls = _tls()
    path = tmp_path / "state" / "peer_tls" / "door.pem"
    path.parent.mkdir(parents=True, mode=0o700)
    data = _damaged_variants()[kind]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)
    for read in (peer_tls.read_identity, peer_tls.ensure_identity):
        with pytest.raises(PeerLinkError) as refused:
            read(tmp_path)
        assert (refused.value.code, refused.value.status) == ("peer_door_tls_invalid", 503), kind
    assert path.read_bytes() == data


def test_an_oversized_pem_is_refused_before_it_is_parsed(tmp_path, monkeypatch):
    peer_tls = _tls()
    path = tmp_path / "state" / "peer_tls" / "door.pem"
    path.parent.mkdir(parents=True, mode=0o700)
    good = _mint()["pem"]
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(good + b"\n" * 20000)

    def parse(_data):
        raise AssertionError("an oversized PEM reached the parser")

    monkeypatch.setattr(peer_tls, "_parse_identity", parse)
    with pytest.raises(PeerLinkError) as refused:
        peer_tls.read_identity(tmp_path)
    assert refused.value.code == "peer_door_tls_invalid"


def test_a_missing_pem_is_not_reminted_while_a_link_or_invitation_pins_it(tmp_path):
    from ouroboros import peer_link_store

    peer_tls = _tls()
    pinned = peer_tls.ensure_identity(tmp_path).cert_sha256
    pathlib.Path(peer_tls.pem_path(tmp_path)).unlink()
    for rows in ({"links": {"a" * 32: {"own_door_cert_sha256": pinned, "transport": "channel",
                                        "channel_role": "receiver", "invite_version": 3}}},
                 {"invites": {"k": {"remote": True, "invite_version": 3, "door_cert_sha256": pinned,
                                    "expires_at": "2999-01-01T00:00:00+00:00", "link_id": "b" * 32}}}):
        peer_link_store.update_registry(tmp_path, lambda document, rows=rows: [document[key].update(value)
                                                                               for key, value in rows.items()])
        with pytest.raises(PeerLinkError) as refused:
            peer_tls.ensure_identity(tmp_path)
        assert refused.value.code == "peer_door_tls_invalid"
        assert not pathlib.Path(peer_tls.pem_path(tmp_path)).exists()
        peer_link_store.update_registry(tmp_path, lambda document: (document["links"].clear(),
                                                                    document["invites"].clear()))
    assert peer_tls.ensure_identity(tmp_path).cert_sha256 != pinned  # nothing pins it any more: a new identity


@_POSIX
def test_a_pem_other_accounts_may_read_is_refused(tmp_path):
    peer_tls = _tls()
    path = pathlib.Path(peer_tls.ensure_identity(tmp_path).path)
    path.chmod(0o640)
    with pytest.raises(PeerLinkError) as refused:
        peer_tls.read_identity(tmp_path)
    assert refused.value.code == "peer_door_tls_invalid"
    assert stat.S_IMODE(path.stat().st_mode) == 0o640


@_POSIX
def test_a_wider_identity_folder_is_refused(tmp_path):
    peer_tls = _tls()
    path = pathlib.Path(peer_tls.ensure_identity(tmp_path).path)
    path.parent.chmod(0o755)
    with pytest.raises(PeerLinkError) as refused:
        peer_tls.read_identity(tmp_path)
    assert refused.value.code == "peer_door_tls_invalid"


@_POSIX
def test_a_pem_owned_by_another_account_is_refused(tmp_path, monkeypatch):
    peer_tls = _tls()
    peer_tls.ensure_identity(tmp_path)
    monkeypatch.setattr(peer_tls, "_owner_uid", lambda: os.getuid() + 1)
    with pytest.raises(PeerLinkError) as refused:
        peer_tls.read_identity(tmp_path)
    assert refused.value.code == "peer_door_tls_invalid"


def test_a_link_or_a_folder_in_place_of_the_pem_is_refused(tmp_path):
    peer_tls = _tls()
    elsewhere = tmp_path / "elsewhere.pem"
    elsewhere.write_bytes(_mint()["pem"])
    path = tmp_path / "state" / "peer_tls" / "door.pem"
    path.parent.mkdir(parents=True, mode=0o700)
    path.mkdir()
    with pytest.raises(PeerLinkError) as refused:
        peer_tls.ensure_identity(tmp_path)
    assert refused.value.code == "peer_door_tls_invalid" and path.is_dir()
    path.rmdir()
    try:
        path.symlink_to(elsewhere)
    except (OSError, NotImplementedError):
        return  # this account may not make links here
    with pytest.raises(PeerLinkError) as refused:
        peer_tls.read_identity(tmp_path)
    assert refused.value.code == "peer_door_tls_invalid" and path.is_symlink()


def _sid(authority: int, *subs: int) -> bytes:
    return bytes([1, len(subs)]) + authority.to_bytes(6, "big") + b"".join(s.to_bytes(4, "little") for s in subs)


def _acl(*entries: tuple[int, int, bytes]) -> bytes:  # (ACE type, access mask, SID) as Windows lays them out
    body = b"".join(struct.pack("<BBHI", kind, 0, 8 + len(sid), mask) + sid for kind, mask, sid in entries)
    return struct.pack("<BBHHH", 2, 0, 8 + len(body), len(entries), 0) + body


def test_on_windows_the_pem_is_read_only_from_a_private_handle(tmp_path, monkeypatch):
    """The Win32 security reads are recorded here; the live Windows test below runs the native ones."""
    from ouroboros import platform_layer

    peer_tls = _tls()
    good = peer_tls.ensure_identity(tmp_path)
    user, other = _sid(5, 21, 11, 22, 33, 1104), _sid(5, 21, 11, 22, 33, 1105)
    owner_only = _acl((0, 0x1F01FF, _sid(3, 4)))
    wider = _acl((0, 0x1F01FF, _sid(3, 4)), (0, 0x120089, _sid(1, 0)))
    tcp, security = platform_layer.windows_tcp_owner, {"read": (user, owner_only)}

    def read_security(fd: int) -> tuple:
        if security["read"] is None:
            raise OSError("GetSecurityInfo failed with Win32 error 6")
        return security["read"]

    monkeypatch.setattr(platform_layer, "IS_WINDOWS", True)
    monkeypatch.setattr(tcp, "_current_account_sids", lambda: {user}, raising=False)
    monkeypatch.setattr(tcp, "_handle_security", read_security, raising=False)
    monkeypatch.setattr(peer_tls, "_identity_dir", lambda root: pathlib.Path(good.path).parent)
    assert peer_tls.read_identity(tmp_path).cert_sha256 == good.cert_sha256
    for refused_security in ((other, owner_only), (user, wider), None):
        security["read"] = refused_security
        with pytest.raises(PeerLinkError) as refused:
            peer_tls.read_identity(tmp_path)
        assert refused.value.code == "peer_door_tls_invalid", refused_security


@_WINDOWS
def test_live_pem_and_its_folder_are_owner_only_on_windows(tmp_path):
    from ouroboros.platform_layer import windows_tcp_owner

    peer_tls = _tls()
    path = pathlib.Path(peer_tls.ensure_identity(tmp_path).path)
    with open(path, "rb") as handle:
        windows_tcp_owner.verify_windows_private_handle(handle.fileno())
    windows_tcp_owner.verify_windows_owned_path(path.parent)


# ── TLS 1.3 only ──────────────────────────────────────────────────────────────────────────────────────────────────


def test_the_door_context_refuses_a_tls_1_2_client(tmp_path):
    peer_tls = _tls()
    context = peer_tls.server_context(peer_tls.ensure_identity(tmp_path))
    assert context.minimum_version == ssl.TLSVersion.TLSv1_3
    server = _TlsServer(context)
    try:
        client = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        client.minimum_version = client.maximum_version = ssl.TLSVersion.TLSv1_2
        client.check_hostname, client.verify_mode = False, ssl.CERT_NONE
        with socket.create_connection(("127.0.0.1", server.endpoint), timeout=5) as raw:
            with pytest.raises(ssl.SSLError):
                client.wrap_socket(raw, server_hostname="peer.localhost")
        server.wait()
        assert server.handshakes[0].startswith("refused") and not any(server.received)
    finally:
        server.close()


@pytest.mark.parametrize("flavor", ["sync", "async", "probe"])
def test_the_dialler_refuses_a_tls_1_2_door(flavor):
    peer_tls = _tls()
    door = _mint()
    server = _TlsServer(_server_context(door["pem"], tls12_only=True))
    try:
        with pytest.raises(Exception) as failed:
            _dial(peer_tls, flavor, server.endpoint, door["sha256"])
        assert not isinstance(failed.value, AssertionError)
        server.wait()
        assert not any(server.received)
    finally:
        server.close()


def test_the_dialler_context_is_tls_1_3_without_ca_trust():
    peer_tls = _tls()
    context = peer_tls.client_context()
    assert context.minimum_version == ssl.TLSVersion.TLSv1_3
    assert context.verify_mode == ssl.CERT_NONE and context.check_hostname is False
    assert context.get_ca_certs() == []


# ── the exact-leaf pin ────────────────────────────────────────────────────────────────────────────────────────────


class _PositionalOnly:
    """Like httpcore's sync ``ssl_object`` (``_ssl._SSLSocket``): ``getpeercert`` takes no keyword arguments."""

    def __init__(self, der: bytes, version: str = "TLSv1.3") -> None:
        self._der, self._version = der, version

    def version(self) -> str:
        return self._version

    def getpeercert(self, *args):
        return self._der if args == (True,) else {}


def test_the_pin_reads_the_leaf_positionally_and_compares_its_hash():
    peer_tls = _tls()
    der = b"leaf certificate bytes"
    expected = hashlib.sha256(der).hexdigest()
    peer_tls.verify_pin(_PositionalOnly(der), expected)
    for presented, why in ((_PositionalOnly(b"another leaf"), "another leaf"),
                           (_PositionalOnly(der, "TLSv1.2"), "TLS 1.2"),
                           (_PositionalOnly(b""), "no leaf"),
                           (None, "no TLS object")):
        with pytest.raises(peer_tls.PeerCertMismatch) as mismatch:
            peer_tls.verify_pin(presented, expected)
        assert mismatch.value.code == "peer_cert_mismatch", why
    with pytest.raises(peer_tls.PeerCertMismatch):
        peer_tls.verify_pin(_PositionalOnly(der), expected.upper())


def _dial(peer_tls, flavor: str, endpoint, expected: str, *, path: str = "/health") -> int:
    if flavor == "sync":
        with peer_tls.sync_client(endpoint, expected, timeout_sec=5) as client:
            return client.get(path).status_code
    if flavor == "async":
        async def run() -> int:
            async with await peer_tls.async_client(endpoint, expected, timeout_sec=5) as client:
                return (await client.get(path)).status_code

        return asyncio.run(run())
    return peer_tls.probe(endpoint, expected, timeout_sec=5)


@pytest.mark.parametrize("transport", _transports())
@pytest.mark.parametrize("flavor", ["sync", "async", "probe"])
def test_the_genuine_door_answers_through_the_pin(tmp_path, uds_dir, monkeypatch, flavor, transport):
    peer_tls = _tls()
    identity = peer_tls.ensure_identity(tmp_path)
    objects, original = [], peer_tls.verify_pin

    def spy(ssl_object, expected):
        objects.append(f"{type(ssl_object).__module__}.{type(ssl_object).__name__}")
        return original(ssl_object, expected)

    monkeypatch.setattr(peer_tls, "verify_pin", spy)
    server = _serve(peer_tls.server_context(identity), transport, uds_dir)
    try:
        assert _dial(peer_tls, flavor, server.endpoint, identity.cert_sha256) == 200
        server.wait()
        assert server.received[0].startswith(b"HEAD / HTTP/1.1\r\n" if flavor == "probe" else b"GET /health HTTP/1.1")
        assert objects and (flavor != "sync" or objects == ["_ssl._SSLSocket"])  # httpcore's sync TLS object
    finally:
        server.close()


@pytest.mark.parametrize("transport", _transports())
@pytest.mark.parametrize("flavor", ["sync", "async", "probe"])
def test_a_door_with_another_certificate_receives_no_http_byte(tmp_path, uds_dir, flavor, transport):
    peer_tls = _tls()
    pinned = peer_tls.ensure_identity(tmp_path).cert_sha256
    other = _mint()  # the same names, its own key
    server = _serve(_server_context(other["pem"]), transport, uds_dir)
    try:
        with pytest.raises(Exception) as refused:
            _dial(peer_tls, flavor, server.endpoint, pinned)
        assert _is_mismatch(peer_tls, refused.value), repr(refused.value)
        server.wait()
        assert len(server.handshakes) == 1 and not any(server.received), (server.handshakes, server.received)
    finally:
        server.close()


def _is_mismatch(peer_tls, exc: BaseException) -> bool:
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, peer_tls.PeerCertMismatch):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def test_a_leaf_signed_by_a_pinned_ca_does_not_pass_the_exact_leaf_pin():
    peer_tls = _tls()
    authority = _mint(ca=True, cn="ouroboros-peer-door")
    leaf = _mint(signer=authority)
    server = _TlsServer(_server_context(leaf["key_pem"] + leaf["cert_pem"] + authority["cert_pem"]))
    try:
        with pytest.raises(Exception) as refused:
            _dial(peer_tls, "sync", server.endpoint, authority["sha256"])
        assert _is_mismatch(peer_tls, refused.value)
        server.wait()
        assert len(server.handshakes) == 1 and not any(server.received), (server.handshakes, server.received)
    finally:
        server.close()


def test_no_byte_reaches_a_door_before_tls_and_its_pin(tmp_path):
    """A plain request through the pinned client is refused before its first byte is written."""
    peer_tls = _tls()
    expected = peer_tls.ensure_identity(tmp_path).cert_sha256
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.bind(("127.0.0.1", 0))
    listener.listen(1)
    listener.settimeout(5)
    port, seen = listener.getsockname()[1], []

    def accept() -> None:
        try:
            conn, _ = listener.accept()
        except OSError:
            return
        with conn:
            conn.settimeout(5)
            data = b""
            with contextlib.suppress(OSError):
                while chunk := conn.recv(4096):
                    data += chunk
            seen.append(data)

    thread = threading.Thread(target=accept, daemon=True)
    thread.start()
    try:
        with peer_tls.sync_client(port, expected, timeout_sec=5) as client:
            with pytest.raises(Exception) as refused:
                client.get("http://peer.localhost/health")
        assert _is_mismatch(peer_tls, refused.value)
        thread.join(5)
        assert seen == [b""]
    finally:
        listener.close()


# ── literal loopback ──────────────────────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("value", ["localhost:4000", "[::1]:4000", "::1", "0.0.0.0:4000", "peer.localhost:4000",
                                   "127.0.0.2:4000", 0, 65536, -1, True, 4000.0, "127.0.0.1:0", "4000"])
def test_a_door_endpoint_is_the_literal_loopback_or_a_socket_path(value):
    peer_tls = _tls()
    with pytest.raises(ValueError):
        peer_tls.door_endpoint(value)


def test_door_endpoints_name_their_transport():
    peer_tls = _tls()
    assert peer_tls.door_endpoint(4000) == peer_tls.door_endpoint("127.0.0.1:4000")
    assert (peer_tls.door_endpoint(4000).port, peer_tls.door_endpoint(4000).path) == (4000, "")
    if _UNIX_SOCKETS:
        endpoint = peer_tls.door_endpoint(pathlib.Path("/tmp/x/door-tls.sock"))
        assert (endpoint.path, endpoint.port) == ("/tmp/x/door-tls.sock", 0)


@pytest.mark.parametrize("flavor", ["sync", "async", "probe"])
def test_every_door_dial_goes_to_the_literal_ipv4_loopback(tmp_path, monkeypatch, flavor):
    import httpcore

    peer_tls = _tls()
    identity = peer_tls.ensure_identity(tmp_path)
    hosts: list[str] = []
    sync_connect, async_connect, create = (httpcore.SyncBackend.connect_tcp, httpcore.AnyIOBackend.connect_tcp,
                                           socket.create_connection)

    def sync_spy(self, host, port, *args, **kwargs):
        hosts.append(host)
        return sync_connect(self, host, port, *args, **kwargs)

    async def async_spy(self, host, port, *args, **kwargs):
        hosts.append(host)
        return await async_connect(self, host, port, *args, **kwargs)

    def create_spy(address, *args, **kwargs):
        hosts.append(address[0])
        return create(address, *args, **kwargs)

    monkeypatch.setattr(httpcore.SyncBackend, "connect_tcp", sync_spy)
    monkeypatch.setattr(httpcore.AnyIOBackend, "connect_tcp", async_spy)
    monkeypatch.setattr(peer_tls.socket, "create_connection", create_spy)
    server = _TlsServer(peer_tls.server_context(identity))
    try:
        path = "https://localhost/health" if flavor != "probe" else "/health"
        assert _dial(peer_tls, flavor, server.endpoint, identity.cert_sha256, path=path) == 200
        assert hosts and set(hosts) == {"127.0.0.1"}
    finally:
        server.close()


def test_status_fields_are_json_ready(tmp_path):
    """What the door status publishes about the identity is plain text: no key material."""
    peer_tls = _tls()
    identity = peer_tls.ensure_identity(tmp_path)
    text = json.dumps({"door_cert_sha256": identity.cert_sha256})
    assert "PRIVATE" not in text and len(identity.cert_sha256) == 64
