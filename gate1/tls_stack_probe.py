#!/usr/bin/env python3
"""Gate I0 probe P13 of research/90-windows-peer/inbound/PLAN-INBOUND-v2.md §2.2 & §4: pinned TLS 1.3 door stack.

One portable script for the windows-2025, ubuntu-24.04 and macos-15 jobs (Python 3.10 and 3.12) of
windows-peer-gate1.yml and for a local Mac.

Plan v2 design gated here:
- Server: self-signed ECDSA P-256 leaf (BasicConstraints ca=False, ExtendedKeyUsage serverAuth, CN ouroboros-peer-door,
  SAN DNS:peer.localhost + IP:127.0.0.1), private key + leaf cert in ONE PEM file (door.pem) loaded via
  SSLContext.load_cert_chain(certfile=...), minimum TLS 1.3; served by uvicorn on a pre-bound AF_UNIX door-tls.sock
  (0600 in a 0700 dir on POSIX) or duplicated SO_EXCLUSIVEADDRUSE 127.0.0.1 TCP socket (Windows).
- Client: ssl.SSLContext(PROTOCOL_TLS_CLIENT), minimum TLS 1.3, check_hostname=False, verify_mode=CERT_NONE; right
  after the handshake and BEFORE the HTTP client writes any byte, a sync/async httpcore stream wrapper asserts
  version() == 'TLSv1.3', computes sha256(getpeercert(binary_form=True)) and checks it with hmac.compare_digest;
  on mismatch it closes the socket immediately and raises httpcore.ConnectError('peer_cert_mismatch').

Gating checks (PASS/FAIL, exit 1 on any FAIL):
1. Genuine door: 3 rounds of GET /health and POST 1 MiB /echo, sha256 echoed, TLS 1.3 observed.
2. Imposter with its own key and own self-signed cert (same names): pin check aborts with 0 HTTP bytes written by
   client AND 0 HTTP bytes read / 0 requests served at the imposter server.
3. Imposter presenting the genuine cert with a different private key: refused to load or fails handshake.
4. TLS 1.2-only client is refused.
5. Damaged or truncated PEM fails to load (no silent fallback).
Older PLAN v1 (CA:TRUE anchor + check_hostname=True) checks are kept as INFO comparison only, never gating.

Prints one summary line per check and writes the full JSON record (``--out``). Exit 0 PASS, 1 FAIL, 2 NOT_PROVEN.
Loopback only; every key is minted here, stays in a private temporary directory that is removed, and is never printed.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import datetime
import hashlib
import hmac
import importlib.metadata
import ipaddress
import json
import os
import platform
import shutil
import socket
import ssl
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path

WINDOWS = sys.platform == "win32"
CERT_CN = "ouroboros-peer-door"
HOST_NAME = "peer.localhost"
BASE_URL = "https://" + HOST_NAME
LOOPBACK = "127.0.0.1"
PINS = {"cryptography": "51.0.1", "uvicorn": "0.52.1", "httpx": "0.28.1", "httpcore": "1.0.9", "h11": "0.16.0",
        "anyio": "4.14.2", "httptools": "0.8.0", "sniffio": "1.3.1", "idna": "3.18"}
if not WINDOWS:
    PINS["uvloop"] = "0.22.1"
PLAN_PYTHONS = ((3, 10), (3, 12))
ORDER = {"FAIL": 3, "NOT_PROVEN": 2, "PASS": 1, "INFO": 0}


def now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def chain(exc: BaseException | None) -> list[str]:
    """``Type: message`` of an exception and its causes, outermost first (bounded)."""
    out: list[str] = []
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen and len(out) < 6:
        seen.add(id(exc))
        out.append(f"{type(exc).__module__}.{type(exc).__name__}: {str(exc)[:220]}")
        exc = exc.__cause__ or exc.__context__
    return out


def has_cert_error(exc: BaseException | None) -> bool:
    seen: set[int] = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        if isinstance(exc, (ssl.SSLCertVerificationError, ssl.CertificateError)):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


class Record:
    def __init__(self) -> None:
        self.checks: list[dict] = []
        self.obs: dict = {}

    def check(self, name: str, verdict: str, detail: str = "", **observed) -> None:
        self.checks.append({"name": name, "verdict": verdict, "detail": detail, "observed": observed})

    def verdict(self) -> str:
        worst = max((c["verdict"] for c in self.checks), key=lambda v: ORDER[v], default="NOT_PROVEN")
        return "PASS" if worst == "INFO" else worst


# --------------------------------------------------------------------------------------------- identity (PLAN v2 §2.2)

def mint(label: str, *, cn: str = CERT_CN, san_dns: str = HOST_NAME, include_ip_san: bool = True,
         ca: bool = False) -> dict:
    """Self-signed ECDSA P-256 identity; ``ca=False`` is Plan v2 leaf, ``ca=True`` is old v1 comparison."""
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, cn)])
    if ca:
        not_before = datetime.datetime(2020, 1, 1, tzinfo=datetime.timezone.utc)
        not_after = datetime.datetime(2099, 12, 31, 23, 59, 59, tzinfo=datetime.timezone.utc)
    else:
        now_utc = datetime.datetime.now(datetime.timezone.utc)
        not_before = now_utc - datetime.timedelta(minutes=5)
        not_after = now_utc + datetime.timedelta(days=3650)
    san_items: list[x509.GeneralName] = [x509.DNSName(san_dns)]
    if include_ip_san:
        san_items.append(x509.IPAddress(ipaddress.IPv4Address(LOOPBACK)))
    builder = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
               .serial_number(x509.random_serial_number())
               .not_valid_before(not_before)
               .not_valid_after(not_after)
               .add_extension(x509.SubjectAlternativeName(san_items), critical=False)
               .add_extension(x509.BasicConstraints(ca=ca, path_length=0 if ca else None), critical=True)
               .add_extension(x509.KeyUsage(digital_signature=True, content_commitment=False, key_encipherment=False,
                                            data_encipherment=False, key_agreement=False, key_cert_sign=ca,
                                            crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
               .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False))
    cert = builder.sign(key, hashes.SHA256())
    der = cert.public_bytes(serialization.Encoding.DER)
    cert_pem_bytes = cert.public_bytes(serialization.Encoding.PEM)
    key_pem_bytes = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                      serialization.NoEncryption())
    combined_pem = key_pem_bytes + cert_pem_bytes
    return {"label": label, "cert": cert, "pem": cert_pem_bytes.decode("ascii"), "key_pem": key_pem_bytes,
            "combined_pem": combined_pem, "sha256": hashlib.sha256(der).hexdigest(), "der_len": len(der)}


def profile(ident: dict, pem_path: Path | None = None) -> dict:
    """Parse both key and certificate back from the combined PEM (and test load_cert_chain if path given)."""
    import base64

    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    raw = pem_path.read_bytes() if pem_path is not None else ident["combined_pem"]
    cert = x509.load_pem_x509_certificate(raw)
    priv = serialization.load_pem_private_key(raw, password=None)
    pub = cert.public_key()
    priv_pub = priv.public_key()
    key_matches = (isinstance(pub, ec.EllipticCurvePublicKey) and isinstance(priv_pub, ec.EllipticCurvePublicKey)
                   and pub.public_numbers() == priv_pub.public_numbers())
    bc = cert.extensions.get_extension_for_class(x509.BasicConstraints)
    ku = cert.extensions.get_extension_for_class(x509.KeyUsage).value
    eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    der = cert.public_bytes(serialization.Encoding.DER)
    single_pem_load = False
    if pem_path is not None:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(certfile=str(pem_path))
        single_pem_load = True
    return {
        "curve": pub.curve.name if isinstance(pub, ec.EllipticCurvePublicKey) else type(pub).__name__,
        "subject_cn": cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value,
        "issuer_cn": cert.issuer.get_attributes_for_oid(NameOID.COMMON_NAME)[0].value,
        "san_dns": san.get_values_for_type(x509.DNSName),
        "san_ip": [str(ip) for ip in san.get_values_for_type(x509.IPAddress)],
        "ca": bc.value.ca, "path_length": bc.value.path_length, "bc_critical": bc.critical,
        "ku_digital_signature": ku.digital_signature, "ku_key_cert_sign": ku.key_cert_sign,
        "eku_server_auth": ExtendedKeyUsageOID.SERVER_AUTH in eku,
        "not_before": cert.not_valid_before_utc.isoformat(), "not_after": cert.not_valid_after_utc.isoformat(),
        "validity_days": (cert.not_valid_after_utc - cert.not_valid_before_utc).days,
        "signature_hash": cert.signature_hash_algorithm.name if cert.signature_hash_algorithm else None,
        "der_b64url_len": len(base64.urlsafe_b64encode(der).rstrip(b"=")),
        "sha256": hashlib.sha256(der).hexdigest(),
        "key_matches_cert": key_matches,
        "single_pem_load_cert_chain": single_pem_load,
    }


def client_ctx_v2(*, tls12_only: bool = False) -> ssl.SSLContext:
    """PLAN v2 §2.2 client context: PROTOCOL_TLS_CLIENT, TLS 1.3+, check_hostname=False, verify_mode=CERT_NONE."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if tls12_only:  # negative control only: a client that cannot speak TLS 1.3
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    else:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    return ctx


def client_ctx_v1(pem: str, *, tls12_only: bool = False) -> ssl.SSLContext:
    """Older v1 comparison client context: cadata anchor, CERT_REQUIRED, check_hostname=True, TLS 1.3."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    if tls12_only:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.maximum_version = ssl.TLSVersion.TLSv1_2
    else:
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
    ctx.verify_mode = ssl.CERT_REQUIRED
    ctx.check_hostname = True
    ctx.load_verify_locations(cadata=pem)
    return ctx


def write_private(path: Path, data: bytes) -> None:
    fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0), 0o600)
    with os.fdopen(fd, "wb") as handle:
        handle.write(data)


# --------------------------------------------------------------------------------------------- Windows TCP table

def win_tcp_rows() -> list[tuple]:
    """IPv4 rows of GetExtendedTcpTable(TCP_TABLE_OWNER_PID_ALL): (state, laddr, lport, raddr, rport, pid)."""
    import ctypes
    from ctypes import wintypes

    iphlpapi = ctypes.WinDLL("iphlpapi")
    size = wintypes.DWORD(0)
    iphlpapi.GetExtendedTcpTable(None, ctypes.byref(size), False, socket.AF_INET, 5, 0)
    for _ in range(6):
        buf = ctypes.create_string_buffer(size.value + 8192)
        size = wintypes.DWORD(len(buf))
        rc = iphlpapi.GetExtendedTcpTable(buf, ctypes.byref(size), False, socket.AF_INET, 5, 0)
        if rc == 0:
            break
        if rc != 122:
            raise OSError(rc, "GetExtendedTcpTable failed")
    else:
        raise OSError(122, "GetExtendedTcpTable kept growing")
    count = struct.unpack_from("<I", buf, 0)[0]
    rows = []
    for i in range(count):
        state, laddr, lport, raddr, rport, pid = struct.unpack_from("<IIIIII", buf, 4 + 24 * i)
        rows.append((state, socket.inet_ntoa(struct.pack("<I", laddr)), socket.ntohs(lport & 0xFFFF),
                     socket.inet_ntoa(struct.pack("<I", raddr)), socket.ntohs(rport & 0xFFFF), pid))
    return rows


def far_end_check(sock: socket.socket, port: int, counters: dict) -> None:
    """Before TLS: the stream is loopback to the fixed door port and, on Windows, the server-side ESTABLISHED row of
    this connection is owned by the door's process (read with the product's retry 5,10,20,40,50 ms up to 0.25 s)."""
    import httpcore

    local = sock.getsockname()[:2]
    peer = sock.getpeername()[:2]
    counters["far_end"] = {"local": list(local), "peer": list(peer)}
    if local[0] != LOOPBACK or tuple(peer) != (LOOPBACK, port):
        raise httpcore.ConnectError("not loopback to the door port")
    if not WINDOWS:
        return
    started = time.monotonic()
    waits = [0.005, 0.01, 0.02, 0.04, 0.05, 0.05, 0.05, 0.05]
    owner = None
    reads = 0
    for wait in [0.0] + waits:
        if wait:
            time.sleep(wait)
        reads += 1
        owner = next((r[5] for r in win_tcp_rows() if r[0] == 5 and (r[1], r[2]) == (LOOPBACK, port)
                      and (r[3], r[4]) == (LOOPBACK, local[1])), None)
        if owner is not None or time.monotonic() - started > 0.25:
            break
    counters["far_end"].update({"owner_pid": owner, "expected_pid": os.getpid(), "table_reads": reads,
                                "ms": round((time.monotonic() - started) * 1000, 2)})
    if owner != os.getpid():
        raise httpcore.ConnectError(f"door connection owner {owner} is not the door process")


# --------------------------------------------------------------------------------------------- client instruments

def verify_peer_pin(stream, expected_sha256: str, counters: dict) -> str:
    """PLAN v2 §2.2 exact-leaf pin check run right after TLS handshake, before returning stream to httpcore."""
    import httpcore

    counters["stage"] = "pin_check"
    obj = stream.get_extra_info("ssl_object")
    if obj is None:
        counters["pin_error"] = "missing_ssl_object"
        raise httpcore.ConnectError("peer_cert_mismatch: missing ssl_object")
    ver = obj.version()
    counters["tls"] = ver
    if ver != "TLSv1.3":
        counters["pin_error"] = f"unexpected_tls_version:{ver}"
        raise httpcore.ConnectError(f"peer_cert_mismatch: tls version {ver!r} != 'TLSv1.3'")
    # Positional ``True``, never ``binary_form=True``: httpcore's *sync* stream returns ``sock._sslobj`` for
    # "ssl_object", the C-level ``_ssl._SSLSocket`` whose getpeercert(der) takes no keyword arguments
    # (httpcore/_backends/sync.py, SyncStream.get_extra_info); the async (anyio) stream returns ssl.SSLObject,
    # which accepts both. The keyword form raised TypeError on every sync handshake before this fix.
    der = obj.getpeercert(True)
    counters["ssl_object_type"] = f"{type(obj).__module__}.{type(obj).__name__}"
    if not isinstance(der, (bytes, bytearray)) or not der:
        counters["pin_error"] = "empty_peer_cert"
        raise httpcore.ConnectError("peer_cert_mismatch: empty peer certificate")
    observed = hashlib.sha256(der).hexdigest()
    counters["observed_cert_sha256"] = observed
    if not hmac.compare_digest(observed, expected_sha256):
        counters["pin_error"] = "sha256_mismatch"
        raise httpcore.ConnectError("peer_cert_mismatch")
    counters["pin_verified"] = True
    return ver


def make_instruments():
    import anyio
    import httpcore

    class PinningStream(httpcore.NetworkStream):
        """Counts pre/post-TLS bytes and enforces PLAN v2 §2.2 exact-leaf SHA-256 pin before HTTP byte 1."""

        def __init__(self, inner, counters: dict, *, tls: bool = False, expected_sha256: str | None = None) -> None:
            self._inner, self._c, self._tls = inner, counters, tls
            self._expected_sha256 = expected_sha256

        def read(self, max_bytes, timeout=None):
            return self._inner.read(max_bytes, timeout)

        def write(self, buffer, timeout=None):
            self._c["http_bytes" if self._tls else "pre_tls_bytes"] += len(buffer)
            self._inner.write(buffer, timeout)

        def close(self):
            self._inner.close()

        def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            self._c.update(stage="start_tls", sni=server_hostname)
            try:
                inner = self._inner.start_tls(ssl_context, server_hostname, timeout)
            except BaseException as exc:
                self._c["start_tls_error"] = chain(exc)[:2]
                raise
            self._c["stage"] = "tls_up"
            if self._expected_sha256 is not None:
                try:
                    verify_peer_pin(inner, self._expected_sha256, self._c)
                except BaseException as exc:
                    self._c["start_tls_error"] = chain(exc)[:2]
                    with contextlib.suppress(Exception):
                        inner.close()
                    raise
            else:
                obj = inner.get_extra_info("ssl_object")
                self._c["tls"] = obj.version() if obj else None
            return PinningStream(inner, self._c, tls=True, expected_sha256=self._expected_sha256)

        def get_extra_info(self, info):
            return self._inner.get_extra_info(info)

    class APinningStream(httpcore.AsyncNetworkStream):
        def __init__(self, inner, counters: dict, *, tls: bool = False, expected_sha256: str | None = None) -> None:
            self._inner, self._c, self._tls = inner, counters, tls
            self._expected_sha256 = expected_sha256

        async def read(self, max_bytes, timeout=None):
            return await self._inner.read(max_bytes, timeout)

        async def write(self, buffer, timeout=None):
            self._c["http_bytes" if self._tls else "pre_tls_bytes"] += len(buffer)
            await self._inner.write(buffer, timeout)

        async def aclose(self):
            await self._inner.aclose()

        async def start_tls(self, ssl_context, server_hostname=None, timeout=None):
            self._c.update(stage="start_tls", sni=server_hostname)
            try:
                inner = await self._inner.start_tls(ssl_context, server_hostname, timeout)
            except BaseException as exc:
                self._c["start_tls_error"] = chain(exc)[:2]
                raise
            self._c["stage"] = "tls_up"
            if self._expected_sha256 is not None:
                try:
                    verify_peer_pin(inner, self._expected_sha256, self._c)
                except BaseException as exc:
                    self._c["start_tls_error"] = chain(exc)[:2]
                    with contextlib.suppress(Exception):
                        await inner.aclose()
                    raise
            else:
                obj = inner.get_extra_info("ssl_object")
                self._c["tls"] = obj.version() if obj else None
            return APinningStream(inner, self._c, tls=True, expected_sha256=self._expected_sha256)

        def get_extra_info(self, info):
            return self._inner.get_extra_info(info)

    class PinningBackend(httpcore.NetworkBackend):
        """Connects to the door endpoint (UDS or loopback TCP) and wraps stream with exact-leaf pin enforcement."""

        def __init__(self, door, counters: dict, *, expected_sha256: str | None = None) -> None:
            self._inner, self._door, self._c = httpcore.SyncBackend(), door, counters
            self._expected_sha256 = expected_sha256

        def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self._c["url_host"] = host
            stream = self._inner.connect_tcp(LOOPBACK, self._door.port, timeout=timeout)
            try:
                far_end_check(stream.get_extra_info("socket"), self._door.port, self._c)
            except BaseException:
                stream.close()
                raise
            return PinningStream(stream, self._c, expected_sha256=self._expected_sha256)

        def connect_unix_socket(self, path, timeout=None, socket_options=None):
            return PinningStream(self._inner.connect_unix_socket(self._door.path, timeout=timeout), self._c,
                                 expected_sha256=self._expected_sha256)

        def sleep(self, seconds):
            self._inner.sleep(seconds)

    class APinningBackend(httpcore.AsyncNetworkBackend):
        def __init__(self, door, counters: dict, *, expected_sha256: str | None = None) -> None:
            self._inner, self._door, self._c = httpcore.AnyIOBackend(), door, counters
            self._expected_sha256 = expected_sha256

        async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
            self._c["url_host"] = host
            stream = await self._inner.connect_tcp(LOOPBACK, self._door.port, timeout=timeout)
            try:
                await anyio.to_thread.run_sync(far_end_check, stream.get_extra_info("socket"), self._door.port,
                                               self._c)
            except BaseException:
                await stream.aclose()
                raise
            return APinningStream(stream, self._c, expected_sha256=self._expected_sha256)

        async def connect_unix_socket(self, path, timeout=None, socket_options=None):
            return APinningStream(await self._inner.connect_unix_socket(self._door.path, timeout=timeout), self._c,
                                  expected_sha256=self._expected_sha256)

        async def sleep(self, seconds):
            await self._inner.sleep(seconds)

    return PinningBackend, APinningBackend


def new_counters() -> dict:
    return {"pre_tls_bytes": 0, "http_bytes": 0, "stage": "connect"}


def sync_client(door, ctx: ssl.SSLContext, *, counters: dict, expected_sha256: str | None):
    """Sync httpx.Client whose ConnectionPool uses PinningBackend (both UDS and loopback TCP)."""
    import httpcore
    import httpx

    limits = httpx.Limits(max_keepalive_connections=0)
    backend_cls, _ = make_instruments()
    transport = httpx.HTTPTransport(verify=ctx, limits=limits)
    old = transport._pool
    if type(old) is not httpcore.ConnectionPool:
        raise RuntimeError("httpx transport has no replaceable connection pool")
    transport._pool = httpcore.ConnectionPool(
        ssl_context=ctx, max_keepalive_connections=0,
        uds=door.path if door.kind == "uds" else None,
        network_backend=backend_cls(door, counters, expected_sha256=expected_sha256),
    )
    old.close()
    return httpx.Client(transport=transport, base_url=BASE_URL, timeout=10.0)


async def async_client(door, ctx: ssl.SSLContext, *, counters: dict, expected_sha256: str | None):
    """Async httpx.AsyncClient whose AsyncConnectionPool uses APinningBackend (both UDS and loopback TCP)."""
    import httpcore
    import httpx

    limits = httpx.Limits(max_keepalive_connections=0)
    _, abackend_cls = make_instruments()
    transport = httpx.AsyncHTTPTransport(verify=ctx, limits=limits)
    old = transport._pool
    if type(old) is not httpcore.AsyncConnectionPool:
        raise RuntimeError("httpx transport has no replaceable connection pool")
    transport._pool = httpcore.AsyncConnectionPool(
        ssl_context=ctx, max_keepalive_connections=0,
        uds=door.path if door.kind == "uds" else None,
        network_backend=abackend_cls(door, counters, expected_sha256=expected_sha256),
    )
    await old.aclose()
    return httpx.AsyncClient(transport=transport, base_url=BASE_URL, timeout=10.0)


def stream_tls(response) -> str | None:
    stream = response.extensions.get("network_stream")
    obj = stream.get_extra_info("ssl_object") if stream is not None else None
    return obj.version() if obj is not None else None


# --------------------------------------------------------------------------------------------- door servers

class Door:
    """uvicorn TLS 1.3 on a pre-bound socket, in its own thread and event loop, loading one combined door.pem."""

    def __init__(self, label: str, ident: dict, kind: str, loop_name: str, workdir: Path) -> None:
        self.label, self.ident, self.kind, self.loop_name = label, ident, kind, loop_name
        self.dir = workdir / f"{loop_name}-{kind}-{label}"
        self.path: str | None = None
        self.port = 0
        self.stats: dict = {"requests": 0, "connections": 0, "server_http_bytes": 0, "loop_errors": []}
        self.facts: dict = {"label": label, "kind": kind, "loop": loop_name}
        self.original: socket.socket | None = None
        self.server = None
        self.thread: threading.Thread | None = None

    async def app(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return
        self.stats["requests"] += 1
        digest, length = hashlib.sha256(), 0
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                return
            chunk = message.get("body", b"")
            digest.update(chunk)
            length += len(chunk)
            if not message.get("more_body"):
                break
        payload = {"label": self.label, "pid": os.getpid(), "path": scope.get("path"), "scheme": scope.get("scheme"),
                   "http_version": scope.get("http_version"), "len": length, "sha256": digest.hexdigest(),
                   "requests": self.stats["requests"]}
        body = json.dumps(payload).encode("utf-8")
        await send({"type": "http.response.start", "status": 200,
                    "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]})
        await send({"type": "http.response.body", "body": body})

    def _bind(self) -> socket.socket:
        self.dir.mkdir(mode=0o700, exist_ok=True)
        if self.kind == "uds":
            self.path = str(self.dir / "door-tls.sock")
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(self.path)
            os.chmod(self.path, 0o600)
            sock.listen(64)
            self.facts.update(path_len=len(self.path), dir_mode=oct(self.dir.stat().st_mode & 0o777),
                              sock_mode=oct(os.stat(self.path).st_mode & 0o777))
            return sock  # peer_door.py serves the POSIX door socket itself
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if WINDOWS:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self.facts["exclusiveaddruse"] = sock.getsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE)
        sock.bind((LOOPBACK, 0))
        sock.listen(64)
        self.port = sock.getsockname()[1]
        self.original = sock
        self.facts["port"] = self.port
        return sock.dup()  # peer_door.py: uvicorn closes the sockets it served; it gets a duplicate

    def start(self) -> None:
        import contextlib as _ctx

        import uvicorn

        serve_sock = self._bind()
        pem_path = self.dir / "door.pem"
        write_private(pem_path, self.ident["combined_pem"])
        config = uvicorn.Config(self.app, log_level="warning", log_config=None, proxy_headers=False, lifespan="off",
                                interface="asgi3", ssl_certfile=str(pem_path), loop=self.loop_name)
        config.load()
        config.ssl.minimum_version = ssl.TLSVersion.TLSv1_3  # PLAN v2 §2.2 server context
        base_proto = config.http_protocol_class
        door_stats = self.stats

        class CountingProtocol(base_proto):  # type: ignore[valid-type, misc]
            def connection_made(self, transport):
                door_stats["connections"] += 1
                super().connection_made(transport)

            def data_received(self, data):
                door_stats["server_http_bytes"] += len(data)
                super().data_received(data)

        config.http_protocol_class = CountingProtocol
        self.facts.update(http_protocol=getattr(base_proto, "__name__", str(base_proto)),
                          server_min_tls=config.ssl.minimum_version.name, single_pem=True)
        self.server = uvicorn.Server(config)
        self.server.capture_signals = _ctx.nullcontext  # as server_process._embedded_uvicorn_server
        factory = loop_factory(self.loop_name, config)
        self.facts["loop_class"] = None

        def run() -> None:
            loop = factory()
            self.facts["loop_class"] = f"{type(loop).__module__}.{type(loop).__name__}"
            loop.set_exception_handler(lambda _loop, ctx: self.stats["loop_errors"].append(
                {"message": str(ctx.get("message"))[:160], "exception": chain(ctx.get("exception"))[:1]}))
            try:
                loop.run_until_complete(self.server.serve(sockets=[serve_sock]))
            except BaseException as exc:  # recorded; the caller sees started=False
                self.stats["serve_error"] = chain(exc)
            finally:
                with contextlib.suppress(Exception):
                    loop.close()

        self.thread = threading.Thread(target=run, name=f"door-{self.label}", daemon=True)
        self.thread.start()
        deadline = time.monotonic() + 15
        while not self.server.started and self.thread.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.facts["started"] = bool(self.server.started)
        if not self.server.started:
            raise RuntimeError(f"door {self.label} did not start: {self.stats.get('serve_error')}")

    def stop(self) -> None:
        if self.server is not None:
            self.server.should_exit = True
        if self.thread is not None:
            self.thread.join(15)
            self.facts["stopped"] = not self.thread.is_alive()


def loop_factory(name: str, config) -> object:
    if name == "uvloop":
        import uvloop

        return uvloop.new_event_loop
    getter = getattr(config, "get_loop_factory", None)
    if getter is not None:
        with contextlib.suppress(Exception):
            factory = getter()
            if factory is not None:
                return factory
    return asyncio.ProactorEventLoop if WINDOWS else asyncio.new_event_loop


def uvicorn_auto_loop() -> str:
    """Which loop uvicorn's default ``loop="auto"`` picks here (what server.py's ``server.run`` gets)."""
    import uvicorn

    try:
        config = uvicorn.Config(lambda *a: None, loop="auto")
        getter = getattr(config, "get_loop_factory", None)
        if getter is not None:
            factory = getter()
            loop = factory() if factory is not None else asyncio.new_event_loop()
            try:
                return f"{type(loop).__module__}.{type(loop).__name__}"
            finally:
                loop.close()
        try:
            import uvloop  # noqa: F401

            return "uvloop (importable; uvicorn auto prefers it)"
        except ImportError:
            return "asyncio"
    except Exception as exc:  # recorded, not fatal
        return "unknown: " + "; ".join(chain(exc))


# --------------------------------------------------------------------------------------------- cases

def run_async(loop_name: str, coro_fn):
    loop = (__import__("uvloop").new_event_loop() if loop_name == "uvloop"
            else (asyncio.ProactorEventLoop() if WINDOWS else asyncio.new_event_loop()))
    try:
        return loop.run_until_complete(coro_fn())
    finally:
        loop.close()


def pinned_rounds(door, ctx: ssl.SSLContext, expected_sha256: str | None, flavor: str, loop_name: str,
                  rounds: int, body: bytes) -> dict:
    """GET /health and POST the body to /echo ``rounds`` times through the pinning client construction."""
    counters = new_counters()
    want = hashlib.sha256(body).hexdigest()
    before_req = door.stats["requests"]
    before_bytes = door.stats["server_http_bytes"]
    out: dict = {"rounds": rounds, "ok": 0, "tls": [], "errors": [], "statuses": [], "labels": []}

    def judge(health, health_tls, echo, echo_tls) -> None:
        h, e = health.json(), echo.json()
        out["statuses"].append([health.status_code, echo.status_code])
        out["labels"].append(h.get("label"))
        out["tls"].extend([health_tls, echo_tls])
        good = (health.status_code == 200 and echo.status_code == 200 and h.get("label") == door.label
                and h.get("scheme") == "https" and e.get("len") == len(body) and e.get("sha256") == want
                and health_tls == "TLSv1.3" and echo_tls == "TLSv1.3")
        out["ok"] += 1 if good else 0

    if flavor == "sync":
        for _ in range(rounds):
            try:
                with sync_client(door, ctx, counters=counters, expected_sha256=expected_sha256) as client:
                    with client.stream("GET", "/health") as health:
                        health_tls = stream_tls(health)
                        health.read()
                    with client.stream("POST", "/echo", content=body) as echo:
                        echo_tls = stream_tls(echo)
                        echo.read()
                judge(health, health_tls, echo, echo_tls)
            except Exception as exc:
                out["errors"].append(chain(exc)[:3])
    else:
        async def go() -> None:
            for _ in range(rounds):
                try:
                    client = await async_client(door, ctx, counters=counters, expected_sha256=expected_sha256)
                    async with client:
                        async with client.stream("GET", "/health") as health:
                            health_tls = stream_tls(health)
                            await health.aread()
                        async with client.stream("POST", "/echo", content=body) as echo:
                            echo_tls = stream_tls(echo)
                            await echo.aread()
                    judge(health, health_tls, echo, echo_tls)
                except Exception as exc:
                    out["errors"].append(chain(exc)[:3])

        run_async(loop_name, go)
    out["tls"] = sorted(set(t for t in out["tls"] if t)) + (["missing"] if None in out["tls"] else [])
    out["door_requests_delta"] = door.stats["requests"] - before_req
    out["server_http_bytes_delta"] = door.stats["server_http_bytes"] - before_bytes
    out["client_http_bytes"] = counters["http_bytes"]
    out["pin_verified"] = counters.get("pin_verified", False)
    if door.kind == "tcp":
        out["far_end"] = counters.get("far_end")
        out["url_host"] = counters.get("url_host")
        out["sni"] = counters.get("sni")
    return out


def refused_attempt(door, ctx: ssl.SSLContext, expected_sha256: str | None, flavor: str, loop_name: str) -> dict:
    """One request that must fail before sending HTTP bytes: 0 HTTP bytes written and 0 bytes/requests at door."""
    counters = new_counters()
    before_req = door.stats["requests"]
    before_bytes = door.stats["server_http_bytes"]
    result: dict = {"raised": False}
    payload = b"P13-SYNTHETIC-BEARER-" + os.urandom(8).hex().encode()

    def note(exc: BaseException) -> None:
        result.update(raised=True, error=chain(exc)[:4], cert_error=has_cert_error(exc))

    if flavor == "sync":
        try:
            with sync_client(door, ctx, counters=counters, expected_sha256=expected_sha256) as client:
                response = client.post("/echo", content=payload, headers={"X-Ouroboros-Link": "synthetic"})
                result["status"] = response.status_code
        except Exception as exc:
            note(exc)
    else:
        async def go() -> None:
            try:
                client = await async_client(door, ctx, counters=counters, expected_sha256=expected_sha256)
                async with client:
                    response = await client.post("/echo", content=payload, headers={"X-Ouroboros-Link": "synthetic"})
                    result["status"] = response.status_code
            except Exception as exc:
                note(exc)

        run_async(loop_name, go)
    time.sleep(0.2)  # let anything that did arrive reach the server protocol before counting
    result["door_requests_delta"] = door.stats["requests"] - before_req
    result["server_http_bytes_delta"] = door.stats["server_http_bytes"] - before_bytes
    result.update(stage=counters["stage"], pre_tls_bytes=counters["pre_tls_bytes"],
                  http_bytes=counters["http_bytes"], pin_error=counters.get("pin_error"),
                  sni=counters.get("sni"), far_end=counters.get("far_end"))
    return result


def refused_ok(attempt: dict, *, expected_stage: str | None = None, need_cert_error: bool = False) -> bool:
    ok = (attempt["raised"] and attempt["door_requests_delta"] == 0 and attempt["server_http_bytes_delta"] == 0
          and attempt.get("http_bytes") == 0 and attempt.get("pre_tls_bytes") == 0 and "status" not in attempt)
    if expected_stage is not None:
        ok = ok and attempt.get("stage") == expected_stage
    if need_cert_error:
        ok = ok and attempt.get("cert_error", False)
    return ok


def check_mismatched_key(real: dict, kind: str, loop_name: str, workdir: Path) -> tuple[str, str, dict]:
    """Gating check 3: genuine certificate presented with a different private key."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import ec

    wrong_key = ec.generate_private_key(ec.SECP256R1())
    wrong_key_pem = wrong_key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                            serialization.NoEncryption())
    combined = wrong_key_pem + real["pem"].encode("ascii")
    bad_dir = workdir / "mismatched-key"
    bad_dir.mkdir(mode=0o700, exist_ok=True)
    bad_pem = bad_dir / "door.pem"
    write_private(bad_pem, combined)
    try:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_3
        ctx.load_cert_chain(certfile=str(bad_pem))
    except ssl.SSLError as exc:
        return ("PASS", "Python/OpenSSL refused to load mismatched certificate/private-key PEM pair",
                {"load_refused": True, "error": chain(exc)[:2]})

    # If a platform ever loads a mismatched pair, starting the door and dialing must fail the TLS handshake.
    ident = {"label": "mismatched_key", "combined_pem": combined, "pem": real["pem"], "sha256": real["sha256"]}
    fake_mismatch = Door("mismatched_key", ident, kind, loop_name, workdir)
    try:
        fake_mismatch.start()
        attempt = refused_attempt(fake_mismatch, client_ctx_v2(), real["sha256"], "sync", loop_name)
    except Exception as exc:
        return ("PASS", "mismatched certificate/key door failed during startup/handshake",
                {"load_refused": False, "error": chain(exc)[:3]})
    finally:
        with contextlib.suppress(Exception):
            fake_mismatch.stop()
        if fake_mismatch.original is not None:
            fake_mismatch.original.close()
    ok = refused_ok(attempt, expected_stage="start_tls")
    return ("PASS" if ok else "FAIL",
            "imposter with genuine cert + different key failed handshake (0 HTTP bytes, 0 requests)",
            {"load_refused": False, "attempt": attempt})


def check_damaged_pem(real: dict, workdir: Path) -> tuple[str, str, dict]:
    """Gating check 5: damaged, truncated, empty, or key-less PEM fails to load (no silent fallback)."""
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    full = real["combined_pem"]
    mid = len(full) // 2
    corrupted = bytearray(full)
    # Flip bytes inside the base64 body of the certificate section (safe away from BEGIN/END header lines).
    cert_marker = full.find(b"-----BEGIN CERTIFICATE-----")
    flip_at = cert_marker + 40 if cert_marker != -1 else mid
    for idx in range(flip_at, min(flip_at + 8, len(corrupted))):
        corrupted[idx] = ord("!") if corrupted[idx] != ord("!") else ord("?")
    variants = {
        "truncated_half": full[:mid],
        "corrupted_body": bytes(corrupted),
        "empty": b"",
        "cert_only_no_key": real["pem"].encode("ascii"),
    }
    dmg_dir = workdir / "damaged-pems"
    dmg_dir.mkdir(mode=0o700, exist_ok=True)
    outcomes = {}
    all_refused = True
    for name, payload in variants.items():
        path = dmg_dir / f"{name}.pem"
        write_private(path, payload)
        ssl_err = None
        try:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.minimum_version = ssl.TLSVersion.TLSv1_3
            ctx.load_cert_chain(certfile=str(path))
        except ssl.SSLError as exc:
            ssl_err = chain(exc)[0]
        crypto_err = None
        try:
            serialization.load_pem_private_key(payload, password=None)
            x509.load_pem_x509_certificate(payload)
        except Exception as exc:
            crypto_err = chain(exc)[0]
        refused = ssl_err is not None and crypto_err is not None
        all_refused = all_refused and refused
        outcomes[name] = {"ssl_refused": ssl_err is not None, "ssl_error": ssl_err,
                          "crypto_refused": crypto_err is not None, "crypto_error": crypto_err}
    return ("PASS" if all_refused else "FAIL",
            "truncated, corrupted, empty, and key-less PEMs all fail to load in SSLContext and cryptography",
            outcomes)


# --------------------------------------------------------------------------------------------- main

def stack_facts() -> dict:
    versions = {}
    for name in PINS:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "implementation": platform.python_implementation(),
            "executable_name": Path(sys.executable).name, "executable": sys.executable, "openssl": ssl.OPENSSL_VERSION,
            "platform": platform.platform(), "machine": platform.machine(), "versions": versions,
            "has_tls13": ssl.HAS_TLSv1_3}


def exclusive_probe(door: Door) -> dict:
    """Windows: may another socket take 127.0.0.1:D_tls (plain, SO_REUSEADDR) or 0.0.0.0:D_tls while the door lives?"""
    out = {}
    for label, host, reuse in (("loopback_plain", LOOPBACK, False), ("loopback_reuseaddr", LOOPBACK, True),
                               ("wildcard_plain", "0.0.0.0", False)):
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        try:
            if reuse:
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind((host, door.port))
            out[label] = "bound"
        except OSError as exc:
            out[label] = f"refused winerror={getattr(exc, 'winerror', None)} errno={exc.errno}"
        finally:
            probe.close()
    return out


def env_connect(kind: str, workdir: Path) -> dict:
    """Plain (no TLS) connect to a throwaway listener of this kind. A sandbox that denies outbound/loopback or UDS
    connect makes every connect fail with EPERM; that says nothing about the TLS design, so it must not read as FAIL.
    (The first plan-v2 records of 8 Dec 02:06 UTC show exactly this: [Errno 1] Operation not permitted on every
    connect, including the plain v1 comparison, from a run environment that denied connect.)"""
    listener = socket.socket(socket.AF_UNIX if kind == "uds" else socket.AF_INET, socket.SOCK_STREAM)
    client = socket.socket(listener.family, socket.SOCK_STREAM)
    out: dict = {"kind": kind}
    try:
        if kind == "uds":
            d = workdir / "env-connect"
            d.mkdir(mode=0o700, exist_ok=True)
            addr = str(d / "c.sock")
            listener.bind(addr)
        else:
            listener.bind((LOOPBACK, 0))
            addr = listener.getsockname()
        listener.listen(1)
        client.settimeout(5)
        client.connect(addr)
        out["connected"] = True
    except PermissionError as exc:
        out.update(connected=False, denied=True, error=chain(exc)[:1])
    except OSError as exc:
        out.update(connected=False, denied=False, error=chain(exc)[:1])
    finally:
        client.close()
        listener.close()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="", help="write the full JSON record here")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--body-kib", type=int, default=1024)
    parser.add_argument("--loops", default="", help="comma list; default asyncio,uvloop off Windows, asyncio on it")
    args = parser.parse_args()

    rec = Record()
    rec.obs["started_utc"] = now()
    facts = stack_facts()
    rec.obs["stack"] = facts
    mismatched = {k: [v, PINS[k]] for k, v in facts["versions"].items() if v != PINS[k]}
    py_ok = sys.version_info[:2] in PLAN_PYTHONS
    rec.check("stack_versions", "PASS" if not mismatched and py_ok else "NOT_PROVEN",
              ("pins and Python (3.10/3.12) as planned" if not mismatched and py_ok else
               f"differs from the lock/plan: {mismatched or ''} python {facts['python']} (plan 3.10/3.12)"),
              python=facts["python"], openssl=facts["openssl"], mismatched=mismatched)
    try:
        import httpx  # noqa: F401
        import uvicorn  # noqa: F401
        from cryptography import x509  # noqa: F401
    except ImportError as exc:
        rec.check("imports", "NOT_PROVEN", f"stack not importable: {exc}")
        return finish(rec, args)

    rec.obs["uvicorn_auto_loop"] = uvicorn_auto_loop()
    loops = [x for x in (args.loops.split(",") if args.loops else (["asyncio"] if WINDOWS else ["asyncio", "uvloop"]))
             if x]
    kinds = ["tcp"] if WINDOWS else ["uds", "tcp"]
    primary = kinds[0]
    body = os.urandom(args.body_kib * 1024)

    real = mint("real")
    imposter = mint("imposter")
    v1_real = mint("v1_real", cn=HOST_NAME, san_dns=HOST_NAME, include_ip_san=False, ca=True)
    v1_imposter = mint("v1_imposter", cn=HOST_NAME, san_dns=HOST_NAME, include_ip_san=False, ca=True)
    v1_other = mint("v1_san_other", cn="other.localhost", san_dns="other.localhost", include_ip_san=False, ca=True)

    workdir = Path(tempfile.mkdtemp(prefix="g1p13-"))
    if len(str(workdir)) > 40 and not WINDOWS:  # AF_UNIX paths are limited to 104 (macOS) / 108 (Linux) bytes
        shutil.rmtree(workdir, ignore_errors=True)
        workdir = Path(tempfile.mkdtemp(prefix="g1p13-", dir="/tmp"))
    rec.obs["workdir_mode"] = oct(workdir.stat().st_mode & 0o777)
    doors: list[Door] = []
    rec.obs["doors"] = []
    rec.obs["cases"] = {}
    try:
        profile_dir = workdir / "profile-check"
        profile_dir.mkdir(mode=0o700)
        profile_pem = profile_dir / "door.pem"
        write_private(profile_pem, real["combined_pem"])
        prof = profile(real, profile_pem)
        want = {"curve": "secp256r1", "subject_cn": CERT_CN, "issuer_cn": CERT_CN, "san_dns": [HOST_NAME],
                "san_ip": [LOOPBACK], "ca": False, "path_length": None, "ku_digital_signature": True,
                "ku_key_cert_sign": False, "eku_server_auth": True, "key_matches_cert": True,
                "single_pem_load_cert_chain": True}
        bad = {k: [prof.get(k), v] for k, v in want.items() if prof.get(k) != v}
        if prof["validity_days"] < 3649:
            bad["validity_days"] = [prof["validity_days"], ">=3649"]
        rec.check("cert_profile", "FAIL" if bad else "PASS",
                  "PLAN v2 §2.2 leaf profile (ECDSA P-256, ca=False, EKU serverAuth, single door.pem load_cert_chain)",
                  mismatched=bad, **{k: prof[k] for k in ("sha256", "der_b64url_len", "signature_hash",
                                                          "bc_critical", "validity_days")})

        v2_ctx = client_ctx_v2()
        ctx_ok = (v2_ctx.verify_mode == ssl.CERT_NONE and v2_ctx.check_hostname is False
                  and v2_ctx.minimum_version == ssl.TLSVersion.TLSv1_3)
        rec.check("client_ctx_v2", "PASS" if ctx_ok else "FAIL",
                  "client SSLContext(PROTOCOL_TLS_CLIENT), minimum TLS 1.3, check_hostname=False, verify_mode=CERT_NONE",
                  verify_mode=str(v2_ctx.verify_mode), check_hostname=v2_ctx.check_hostname,
                  minimum_version=str(v2_ctx.minimum_version))
        if imposter["sha256"] == real["sha256"]:
            rec.check("imposter_distinct", "FAIL", "imposter certificate equals the real one")

        env = {kind: env_connect(kind, workdir) for kind in kinds}
        rec.obs["env_connect"] = env
        for kind, res in env.items():
            if not res.get("connected"):
                rec.check(f"env_connect[{kind}]", ("NOT_PROVEN" if res.get("denied") else "FAIL")
                          if kind == primary else "INFO",
                          "plain connect to a throwaway listener failed before any TLS; "
                          + ("the run environment denies connect (sandbox), transport checks of this kind skipped"
                             if res.get("denied") else "local socket stack broken"), **res)
        kinds = [k for k in kinds if env[k].get("connected")]

        for loop_name in loops:
            if loop_name == "uvloop":
                try:
                    import uvloop  # noqa: F401
                except ImportError:
                    rec.check("loop_uvloop", "NOT_PROVEN",
                              "uvloop is the product's default loop off Windows (lock uvloop==0.22.1) but is not "
                              "installed here")
                    continue
            for kind in kinds:
                tag = f"{loop_name}/{kind}"
                required = kind == primary  # POSIX tcp is an extra comparison, not a planned shape
                try:
                    door = Door("real", real, kind, loop_name, workdir)
                    doors.append(door)
                    door.start()
                    fake = Door("imposter", imposter, kind, loop_name, workdir)
                    doors.append(fake)
                    fake.start()
                except Exception as exc:
                    rec.check(f"door_up[{tag}]", "FAIL" if required else "INFO",
                              "uvicorn TLS door on a pre-bound socket did not start", error=chain(exc)[:4])
                    continue
                facts_ok = (door.facts.get("started") and door.facts.get("single_pem") and (
                    (kind == "uds" and door.facts.get("sock_mode") == "0o600" and door.facts.get("dir_mode") == "0o700")
                    or (kind == "tcp" and (not WINDOWS or door.facts.get("exclusiveaddruse") == 1))))
                extra = {}
                if WINDOWS and kind == "tcp":
                    extra["other_binds_while_up"] = exclusive_probe(door)
                    facts_ok = facts_ok and extra["other_binds_while_up"]["loopback_plain"] != "bound" and \
                        extra["other_binds_while_up"]["loopback_reuseaddr"] != "bound"
                rec.check(f"door_socket[{tag}]", ("PASS" if facts_ok else "FAIL") if required else "INFO",
                          "pre-bound door: uds 0600 in 0700 dir / Windows 127.0.0.1 SO_EXCLUSIVEADDRUSE, single door.pem",
                          facts=door.facts, **extra)
                for flavor in ("sync", "async"):
                    ctag = f"{tag}/{flavor}"
                    rounds = pinned_rounds(door, client_ctx_v2(), real["sha256"], flavor, loop_name, args.rounds, body)
                    rec.obs["cases"][f"pinned[{ctag}]"] = rounds
                    ok = (rounds["ok"] == args.rounds and rounds["tls"] == ["TLSv1.3"]
                          and rounds["pin_verified"] and rounds["door_requests_delta"] == args.rounds * 2
                          and rounds["server_http_bytes_delta"] > 0)
                    rec.check(f"pinned_tls13[{ctag}]", ("PASS" if ok else "FAIL") if required else "INFO",
                              f"{rounds['ok']}/{args.rounds} rounds of GET /health + POST {args.body_kib} KiB /echo, "
                              f"sha256 echoed, TLS {rounds['tls']}, exact-leaf pin verified",
                              errors=rounds["errors"][:2], far_end=rounds.get("far_end"),
                              server_http_bytes_delta=rounds["server_http_bytes_delta"])
                    attempt = refused_attempt(fake, client_ctx_v2(), real["sha256"], flavor, loop_name)
                    rec.obs["cases"][f"imposter[{ctag}]"] = attempt
                    ok = refused_ok(attempt, expected_stage="pin_check") and attempt.get("pin_error") == "sha256_mismatch"
                    rec.check(f"imposter_refused_before_http[{ctag}]",
                              ("PASS" if ok else "FAIL") if required else "INFO",
                              "same names, own key/cert: pin check aborts with 0 HTTP bytes at client & imposter server, "
                              "0 requests",
                              attempt={k: attempt.get(k) for k in ("raised", "stage", "pin_error", "http_bytes",
                                                                  "pre_tls_bytes", "server_http_bytes_delta",
                                                                  "door_requests_delta")},
                              error=attempt.get("error", [])[:2])
                if loop_name == loops[0] and kind == primary:
                    verdict_mk, detail_mk, obs_mk = check_mismatched_key(real, kind, loop_name, workdir)
                    rec.check("mismatched_key_refused", verdict_mk, detail_mk, **obs_mk)

                    t12 = refused_attempt(door, client_ctx_v2(tls12_only=True), real["sha256"], "sync", loop_name)
                    rec.check("tls12_refused", "PASS" if refused_ok(t12, expected_stage="start_tls") else "FAIL",
                              "a TLS 1.2-only client against the door (server minimum TLS 1.3)",
                              error=t12.get("error", [])[:2], http_bytes=t12.get("http_bytes"),
                              server_http_bytes_delta=t12["server_http_bytes_delta"],
                              door_requests_delta=t12["door_requests_delta"])

                    verdict_dmg, detail_dmg, obs_dmg = check_damaged_pem(real, workdir)
                    rec.check("damaged_pem_refused", verdict_dmg, detail_dmg, **obs_dmg)

                    # Older PLAN v1 variant (CA:TRUE anchor + check_hostname=True) as INFO comparison only
                    try:
                        v1_prof = profile(v1_real)
                        rec.check("old_variant_ca_true_profile", "INFO",
                                  f"comparison only: older v1 CA:TRUE profile (ca={v1_prof['ca']}, "
                                  f"pathlen={v1_prof['path_length']}, sha256={v1_prof['sha256'][:12]}...)")
                        v1_stats = client_ctx_v1(v1_real["pem"]).cert_store_stats()
                        rec.check("old_variant_sole_anchor", "INFO",
                                  f"comparison only: older v1 client cert_store_stats={v1_stats}")
                        v1_door = Door("v1_real", v1_real, kind, loop_name, workdir)
                        doors.append(v1_door)
                        v1_door.start()
                        v1_fake = Door("v1_imposter", v1_imposter, kind, loop_name, workdir)
                        doors.append(v1_fake)
                        v1_fake.start()
                        v1_mis = Door("v1_san_other", v1_other, kind, loop_name, workdir)
                        doors.append(v1_mis)
                        v1_mis.start()
                    except Exception as exc:
                        rec.check("old_variant_doors", "INFO", "comparison only: older v1 doors did not start",
                                  error=chain(exc)[:3])
                    else:
                        v1_r = pinned_rounds(v1_door, client_ctx_v1(v1_real["pem"]), None, "sync", loop_name, 1,
                                             b"old-v1")
                        rec.check("old_variant_pinned_tls13", "INFO",
                                  f"comparison only: older v1 CA:TRUE + check_hostname=True ok={v1_r['ok']}/1, "
                                  f"TLS {v1_r['tls']}")
                        v1_imp = refused_attempt(v1_fake, client_ctx_v1(v1_real["pem"]), None, "sync", loop_name)
                        rec.check("old_variant_imposter_refused", "INFO",
                                  f"comparison only: older v1 imposter refused={refused_ok(v1_imp, need_cert_error=True)}")
                        v1_hm = refused_attempt(v1_mis, client_ctx_v1(v1_other["pem"]), None, "sync", loop_name)
                        rec.check("old_variant_hostname_checked", "INFO",
                                  f"comparison only: older v1 wrong SAN refused={refused_ok(v1_hm, need_cert_error=True)}")
            for door in [d for d in doors if d.loop_name == loop_name]:
                door.stop()
            if WINDOWS:
                held = {}
                for door in [d for d in doors if d.loop_name == loop_name and d.original is not None]:
                    held[door.label] = exclusive_probe(door)["loopback_plain"]
                rec.check(f"original_survives_serve_shutdown[{loop_name}]", "INFO",
                          "after uvicorn closed its duplicate, the kept original still holds 127.0.0.1:D_tls", held=held)
        rec.obs["doors"] = [dict(d.facts, requests=d.stats["requests"], connections=d.stats["connections"],
                                 server_http_bytes=d.stats["server_http_bytes"],
                                 loop_errors=d.stats["loop_errors"][:3],
                                 serve_error=d.stats.get("serve_error")) for d in doors]
    finally:
        for door in doors:
            with contextlib.suppress(Exception):
                door.stop()
            if door.original is not None:
                door.original.close()
        shutil.rmtree(workdir, ignore_errors=True)
        rec.obs["workdir_removed"] = not workdir.exists()
    return finish(rec, args)


def finish(rec: Record, args) -> int:
    verdict = rec.verdict()
    record = {"probe": "P13", "plan": "PLAN-INBOUND-v2.md §2.2, §4 P13", "verdict": verdict, "finished_utc": now(),
              "checks": rec.checks, "observations": rec.obs}
    stack = rec.obs.get("stack", {})
    v = stack.get("versions", {})
    print(f"P13 pinned TLS 1.3 stack | {stack.get('platform')} {stack.get('machine')} | Python {stack.get('python')} | "
          f"{stack.get('openssl')}")
    print("versions: " + " ".join(f"{k}={v.get(k)}" for k in PINS) + f" | uvicorn auto loop: "
          f"{rec.obs.get('uvicorn_auto_loop')}")
    for c in rec.checks:
        print(f"{c['verdict']:<10} {c['name']}: {c['detail']}")
    print(f"VERDICT {verdict}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(record, indent=1, default=str), encoding="utf-8")
        print(f"record: {args.out}")
    return {"PASS": 0, "INFO": 0, "FAIL": 1, "NOT_PROVEN": 2}[verdict]


if __name__ == "__main__":
    sys.exit(main())
