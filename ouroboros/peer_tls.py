"""The TLS identity of this installation's v3 letters door and the pinned dialling side of every v3 door.

One owner-only PEM, ``<data root>/state/peer_tls/door.pem``, holds the door's PKCS#8 private key followed by its
self-signed leaf: ECDSA P-256, ``CA:FALSE``, server authentication, ``CN=ouroboros-peer-door``, SAN ``peer.localhost``
and ``127.0.0.1``, ten years. It is minted once, through ``utils.write_owner_only_bytes`` and only while no link or
invitation names an earlier certificate, and afterwards only read: a PEM that is damaged, larger than
``PEM_MAX_BYTES``, readable by another account or not a regular file is refused ``peer_door_tls_invalid`` and left as
it is. ``door_cert_sha256`` is the SHA-256 of the leaf's DER.

The door serves TLS 1.3 only. A dialler speaks TLS 1.3 only and trusts no CA (``CERT_NONE``: the handshake still
proves possession of the presented leaf's key); it writes no byte until the leaf it received, read with
``getpeercert(True)`` (the positional form every ssl object accepts), hashes to the pinned ``door_cert_sha256``. A
mismatch closes the stream with :class:`PeerCertMismatch`. Every dial goes to the literal ``127.0.0.1`` or to a Unix
socket path, whatever host a URL names.
"""
from __future__ import annotations

import datetime as _dt
import errno
import hashlib
import hmac
import ipaddress
import os
import pathlib
import re
import socket
import ssl
from dataclasses import dataclass
from typing import Any

import httpcore

from ouroboros import platform_layer, utils
from ouroboros.peer_link_store import PeerLinkError

PEM_NAME = "door.pem"
PEM_MAX_BYTES = 16384
LOOPBACK = "127.0.0.1"
DOOR_HOST = "peer.localhost"
TLS_BASE_URL = "https://peer.localhost"
CERT_SHA256 = re.compile(r"[0-9a-f]{64}")
_VALID_FOR = _dt.timedelta(days=3652)
_B64 = rb"[A-Za-z0-9+/=\r\n]+"
_PEM_LAYOUT = re.compile(rb"(-----BEGIN PRIVATE KEY-----\r?\n" + _B64 + rb"-----END PRIVATE KEY-----\r?\n)"
                         rb"(-----BEGIN CERTIFICATE-----\r?\n" + _B64 + rb"-----END CERTIFICATE-----\r?\n?)")


class PeerCertMismatch(httpcore.ConnectError):
    """The door did not present the pinned leaf over TLS 1.3; nothing was written to it."""

    code = "peer_cert_mismatch"


@dataclass(frozen=True)
class DoorIdentity:
    path: str
    cert_sha256: str
    file_sha256: str


@dataclass(frozen=True)
class DoorEndpoint:
    """Where a door listens: ``port`` on the literal ``127.0.0.1``, or the Unix socket ``path``."""

    path: str = ""
    port: int = 0


def _invalid(detail: str) -> PeerLinkError:
    return PeerLinkError("peer_door_tls_invalid", f"the letters door's TLS identity ({PEM_NAME}) {detail}", 503)


def pem_path(root: Any) -> pathlib.Path:
    return pathlib.Path(root) / "state" / "peer_tls" / PEM_NAME


def _owner_uid() -> int:
    return os.getuid()


def _identity_dir(root: Any, *, create: bool = False) -> pathlib.Path | None:
    """The verified identity folder: 0700 and ours on POSIX; ours and no link on Windows, owner-only when made here.
    ``None`` when it does not exist and ``create`` is False."""
    folder = pem_path(root).parent
    try:
        if not create and not os.path.lexists(folder):
            return None
        if platform_layer.IS_WINDOWS:
            tcp = platform_layer.windows_tcp_owner
            return (tcp.ensure_windows_owner_only_dir if create else tcp.verify_windows_owned_path)(folder)
        from ouroboros import peer_channel

        if create:
            folder.parent.mkdir(parents=True, exist_ok=True)
        peer_channel._create_or_verify_0700_dir(folder, uid=_owner_uid(), create=create, label="its folder")
        return folder
    except PeerLinkError as exc:
        raise _invalid(f"cannot be used: {exc}") from exc
    except OSError as exc:
        raise _invalid(f"cannot be used: its folder is not owner-only ({exc})") from exc


def _read_pem(root: Any) -> bytes | None:
    """The PEM's bytes, read from one descriptor after its owner and permissions passed; ``None`` when absent."""
    from ouroboros import confined_files

    folder = _identity_dir(root)
    if folder is None:
        return None
    try:
        handle, observed = confined_files.open_regular_file(folder, PEM_NAME)
    except OSError as exc:
        if isinstance(exc, FileNotFoundError) or exc.errno == errno.ENOENT:
            return None
        raise _invalid(f"is not a regular file: {exc}") from exc
    with handle:
        try:
            if platform_layer.IS_WINDOWS:
                platform_layer.windows_tcp_owner.verify_windows_private_handle(handle.fileno())
            elif observed.st_uid != _owner_uid() or observed.st_mode & 0o077:
                raise PermissionError("another account owns it or may read it")
            data = handle.read(PEM_MAX_BYTES + 1)
        except OSError as exc:
            raise _invalid(f"is not owner-only: {exc}") from exc
    if len(data) > PEM_MAX_BYTES:
        raise _invalid(f"is larger than {PEM_MAX_BYTES} bytes")
    return data


def _parse_identity(data: bytes) -> str:
    """``door_cert_sha256`` of a PEM that is exactly one PKCS#8 P-256 key and its own ``CA:FALSE`` leaf."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    layout = _PEM_LAYOUT.fullmatch(data)
    if layout is None:
        raise _invalid("is not one private key followed by one certificate")
    try:
        key = serialization.load_pem_private_key(layout.group(1), password=None)
        cert = x509.load_pem_x509_certificate(layout.group(2))
        constraints = cert.extensions.get_extension_for_class(x509.BasicConstraints).value
        matches = (isinstance(key, ec.EllipticCurvePrivateKey) and key.curve.name == "secp256r1"
                   and key.public_key().public_numbers() == cert.public_key().public_numbers())
    except Exception as exc:  # noqa: BLE001 - whatever the parser refuses is a damaged identity
        raise _invalid(f"is damaged: {type(exc).__name__}") from exc
    if not matches or constraints.ca:
        raise _invalid("does not hold a P-256 key and its own CA:FALSE leaf")
    return hashlib.sha256(cert.public_bytes(serialization.Encoding.DER)).hexdigest()


def read_identity(root: Any) -> DoorIdentity | None:
    """This installation's door identity, or ``None`` when it has none yet; never creates or repairs anything."""
    data = _read_pem(root)
    if data is None:
        return None
    return DoorIdentity(path=str(pem_path(root)), cert_sha256=_parse_identity(data),
                        file_sha256=hashlib.sha256(data).hexdigest())


def _pinned_elsewhere(root: Any) -> bool:
    """Whether an unrevoked link or a live invitation names a door certificate of this installation."""
    from ouroboros import peer_link_store

    document = peer_link_store.read_registry(root)
    return (any(isinstance(row, dict) and row.get("own_door_cert_sha256") and not row.get("revoked_at")
                for row in document["links"].values())
            or any(isinstance(row, dict) and row.get("door_cert_sha256") and peer_link_store._live(row)
                   for row in document["invites"].values()))


def _mint() -> bytes:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ouroboros-peer-door")])
    start = _dt.datetime.now(_dt.timezone.utc) - _dt.timedelta(minutes=5)
    usage = dict.fromkeys(("content_commitment", "key_encipherment", "data_encipherment", "key_agreement",
                           "key_cert_sign", "crl_sign", "encipher_only", "decipher_only"), False)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(start + _VALID_FOR)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, **usage), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.SubjectAlternativeName([x509.DNSName(DOOR_HOST),
                                                        x509.IPAddress(ipaddress.IPv4Address(LOOPBACK))]),
                           critical=False)
            .sign(key, hashes.SHA256()))
    return (key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                              serialization.NoEncryption()) + cert.public_bytes(serialization.Encoding.PEM))


def ensure_identity(root: Any) -> DoorIdentity:
    """The door identity, minted once when absent. A missing PEM is never replaced while an unrevoked link or a live
    invitation names a door certificate of this installation: they would no longer reach this door."""
    found = read_identity(root)
    if found is not None:
        return found
    path = _identity_dir(root, create=True) / PEM_NAME
    try:
        with utils.json_update_lock(path):  # one minting at a time, across processes
            found = read_identity(root)
            if found is not None:
                return found
            if _pinned_elsewhere(root):
                raise _invalid("is missing while a link or an invitation names its certificate")
            utils.write_owner_only_bytes(path, _mint())
    except TimeoutError as exc:
        raise _invalid("is being written by another process; try again") from exc
    minted = read_identity(root)
    if minted is None:
        raise _invalid("could not be read back after it was written")
    return minted


def server_context(identity: DoorIdentity) -> ssl.SSLContext:
    """The door's TLS 1.3 server context, loaded from the verified PEM (refused if it changed meanwhile)."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    try:
        context.load_cert_chain(certfile=identity.path)
    except (OSError, ValueError) as exc:
        raise _invalid(f"could not be loaded: {exc}") from exc
    current = read_identity(pathlib.Path(identity.path).parent.parent.parent)
    if current is None or current.file_sha256 != identity.file_sha256:
        raise _invalid("changed while it was loaded")
    return context


def client_context() -> ssl.SSLContext:
    """A dialler's TLS 1.3 context without CA trust or host names: the exact-leaf pin is the only proof."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.minimum_version = ssl.TLSVersion.TLSv1_3
    context.check_hostname = False
    context.verify_mode = ssl.CERT_NONE
    return context


def _pin(expected: Any) -> str:
    if not isinstance(expected, str) or not CERT_SHA256.fullmatch(expected):
        raise ValueError("door_cert_sha256 must be 64 lowercase hex digits")
    return expected


def verify_pin(ssl_object: Any, expected: str) -> None:
    """Pass only a TLS 1.3 session whose leaf DER hashes to ``expected``; anything else raises PeerCertMismatch."""
    try:
        version, der = ssl_object.version(), ssl_object.getpeercert(True)
    except Exception as exc:  # noqa: BLE001 - a session that cannot be read is no match
        raise PeerCertMismatch(f"the door's TLS session could not be read ({type(exc).__name__})") from exc
    if version != "TLSv1.3":
        raise PeerCertMismatch("the door did not speak TLS 1.3")
    if not isinstance(der, bytes) or not der:
        raise PeerCertMismatch("the door presented no certificate")
    if not (isinstance(expected, str) and CERT_SHA256.fullmatch(expected)
            and hmac.compare_digest(hashlib.sha256(der).hexdigest(), expected)):
        raise PeerCertMismatch("the door presented another certificate than the pinned one")


def door_endpoint(value: Any) -> DoorEndpoint:
    """A door address: a port (``int`` or ``"127.0.0.1:<port>"``) on the literal loopback, or a socket ``Path``."""
    if isinstance(value, DoorEndpoint):
        return value
    if isinstance(value, pathlib.PurePath) and value.is_absolute() and hasattr(socket, "AF_UNIX"):
        return DoorEndpoint(path=str(value))
    port = value if type(value) is int else None
    if isinstance(value, str):
        host, sep, text = value.rpartition(":")
        if host == LOOPBACK and sep and text.isdigit() and text == str(int(text)):
            port = int(text)
    if port is None or not 1 <= port <= 65535:
        raise ValueError(f"a door is a port on {LOOPBACK} or a Unix socket path, not {value!r}")
    return DoorEndpoint(port=port)


class _PinnedStream(httpcore.NetworkStream):
    """Carries bytes only after its TLS session passed the pin; a plain write closes it."""

    def __init__(self, inner: Any, expected: str, *, pinned: bool = False) -> None:
        self._inner, self._expected, self._pinned = inner, expected, pinned

    def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return self._inner.read(max_bytes, timeout)

    def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not self._pinned:
            self._inner.close()
            raise PeerCertMismatch("nothing is written to a door before its TLS session passed the pin")
        self._inner.write(buffer, timeout)

    def close(self) -> None:
        self._inner.close()

    def start_tls(self, ssl_context: ssl.SSLContext, server_hostname: str | None = None,
                  timeout: float | None = None) -> httpcore.NetworkStream:
        stream = self._inner.start_tls(ssl_context, server_hostname, timeout)
        try:
            verify_pin(stream.get_extra_info("ssl_object"), self._expected)
        except BaseException:
            stream.close()
            raise
        return _PinnedStream(stream, self._expected, pinned=True)

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _AsyncPinnedStream(httpcore.AsyncNetworkStream):
    """Asynchronous twin of :class:`_PinnedStream`."""

    def __init__(self, inner: Any, expected: str, *, pinned: bool = False) -> None:
        self._inner, self._expected, self._pinned = inner, expected, pinned

    async def read(self, max_bytes: int, timeout: float | None = None) -> bytes:
        return await self._inner.read(max_bytes, timeout)

    async def write(self, buffer: bytes, timeout: float | None = None) -> None:
        if not self._pinned:
            await self._inner.aclose()
            raise PeerCertMismatch("nothing is written to a door before its TLS session passed the pin")
        await self._inner.write(buffer, timeout)

    async def aclose(self) -> None:
        await self._inner.aclose()

    async def start_tls(self, ssl_context: ssl.SSLContext, server_hostname: str | None = None,
                        timeout: float | None = None) -> httpcore.AsyncNetworkStream:
        stream = await self._inner.start_tls(ssl_context, server_hostname, timeout)
        try:
            verify_pin(stream.get_extra_info("ssl_object"), self._expected)
        except BaseException:
            await stream.aclose()
            raise
        return _AsyncPinnedStream(stream, self._expected, pinned=True)

    def get_extra_info(self, info: str) -> Any:
        return self._inner.get_extra_info(info)


class _PinnedBackend(httpcore.NetworkBackend):
    """Dials only the door's endpoint, whatever host or port the URL names, through ``inner`` (plain sockets by
    default; a Windows opener's backend proves its ``ssh.exe`` first)."""

    def __init__(self, endpoint: DoorEndpoint, expected: str, inner: Any = None) -> None:
        self._endpoint, self._expected = endpoint, expected
        self._inner = inner if inner is not None else httpcore.SyncBackend()

    def _dial(self, timeout: float | None) -> _PinnedStream:
        if self._endpoint.path:
            stream = self._inner.connect_unix_socket(self._endpoint.path, timeout=timeout)
        else:
            stream = self._inner.connect_tcp(LOOPBACK, self._endpoint.port, timeout=timeout)
        return _PinnedStream(stream, self._expected)

    def connect_tcp(self, host: str, port: int, timeout: float | None = None, local_address: str | None = None,
                    socket_options: Any = None) -> httpcore.NetworkStream:
        return self._dial(timeout)

    def connect_unix_socket(self, path: str, timeout: float | None = None,
                            socket_options: Any = None) -> httpcore.NetworkStream:
        return self._dial(timeout)

    def sleep(self, seconds: float) -> None:
        self._inner.sleep(seconds)


class _AsyncPinnedBackend(httpcore.AsyncNetworkBackend):
    """Asynchronous twin of :class:`_PinnedBackend`."""

    def __init__(self, endpoint: DoorEndpoint, expected: str, inner: Any = None) -> None:
        self._endpoint, self._expected = endpoint, expected
        self._inner = inner if inner is not None else httpcore.AnyIOBackend()

    async def _dial(self, timeout: float | None) -> _AsyncPinnedStream:
        if self._endpoint.path:
            stream = await self._inner.connect_unix_socket(self._endpoint.path, timeout=timeout)
        else:
            stream = await self._inner.connect_tcp(LOOPBACK, self._endpoint.port, timeout=timeout)
        return _AsyncPinnedStream(stream, self._expected)

    async def connect_tcp(self, host: str, port: int, timeout: float | None = None,
                          local_address: str | None = None, socket_options: Any = None) -> httpcore.AsyncNetworkStream:
        return await self._dial(timeout)

    async def connect_unix_socket(self, path: str, timeout: float | None = None,
                                  socket_options: Any = None) -> httpcore.AsyncNetworkStream:
        return await self._dial(timeout)

    async def sleep(self, seconds: float) -> None:
        await self._inner.sleep(seconds)


def sync_transport(endpoint: Any, expected: str, *, inner: Any = None) -> Any:
    """An ``httpx.HTTPTransport`` whose every connection is a fresh pinned TLS 1.3 stream to ``endpoint`` (made through
    ``inner`` when given); its requests name ``https`` (:data:`TLS_BASE_URL`), a plain one is refused unsent."""
    import httpx

    from ouroboros.peer_win_endpoint import _swap_pool

    target, pin = door_endpoint(endpoint), _pin(expected)
    transport = httpx.HTTPTransport(verify=client_context(), limits=httpx.Limits(max_keepalive_connections=0))
    _swap_pool(transport, httpcore.ConnectionPool, httpcore.ConnectionPool(
        ssl_context=client_context(), max_keepalive_connections=0,
        network_backend=_PinnedBackend(target, pin, inner))).close()
    return transport


async def async_transport(endpoint: Any, expected: str, *, inner: Any = None) -> Any:
    """``httpx.AsyncHTTPTransport`` twin of :func:`sync_transport`."""
    import httpx

    from ouroboros.peer_win_endpoint import _swap_pool

    target, pin = door_endpoint(endpoint), _pin(expected)
    transport = httpx.AsyncHTTPTransport(verify=client_context(),
                                         limits=httpx.Limits(max_keepalive_connections=0))
    await _swap_pool(transport, httpcore.AsyncConnectionPool, httpcore.AsyncConnectionPool(
        ssl_context=client_context(), max_keepalive_connections=0,
        network_backend=_AsyncPinnedBackend(target, pin, inner))).aclose()
    return transport


def sync_client(endpoint: Any, expected: str, *, timeout_sec: float) -> Any:
    """An ``httpx.Client`` on ``https://peer.localhost`` over :func:`sync_transport`; no environment proxy, no
    redirect, no kept-alive connection."""
    import httpx

    return httpx.Client(base_url=TLS_BASE_URL, transport=sync_transport(endpoint, expected), trust_env=False,
                        follow_redirects=False, timeout=httpx.Timeout(timeout_sec))


async def async_client(endpoint: Any, expected: str, *, timeout_sec: float) -> Any:
    """``httpx.AsyncClient`` twin of :func:`sync_client`."""
    import httpx

    return httpx.AsyncClient(base_url=TLS_BASE_URL, transport=await async_transport(endpoint, expected),
                             trust_env=False, follow_redirects=False, timeout=httpx.Timeout(timeout_sec))


def probe(endpoint: Any, expected: str, *, timeout_sec: float) -> int:
    """One pinned TLS 1.3 ``HEAD /`` to a door; the HTTP status it answers. The request is sent only after the pin."""
    target, pin = door_endpoint(endpoint), _pin(expected)
    if target.path:
        raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            raw.settimeout(timeout_sec)
            raw.connect(target.path)
        except BaseException:
            raw.close()
            raise
    else:
        raw = socket.create_connection((LOOPBACK, target.port), timeout=timeout_sec)
    with raw, client_context().wrap_socket(raw, server_hostname=DOOR_HOST) as tls:
        verify_pin(tls, pin)
        tls.sendall(b"HEAD / HTTP/1.1\r\nHost: " + DOOR_HOST.encode("ascii") + b"\r\nConnection: close\r\n\r\n")
        head = b""
        while b"\r\n" not in head and len(head) < 8192:
            chunk = tls.recv(8192 - len(head))
            if not chunk:
                break
            head += chunk
    status = head.split(b"\r\n", 1)[0].split(b" ")
    if len(status) < 2 or not status[0].startswith(b"HTTP/1.") or not status[1].isdigit():
        raise httpcore.RemoteProtocolError("the door did not answer with an HTTP status line")
    return int(status[1])
