"""Shared httpx transport construction for remote LLM clients.

Extracted from ``llm.py`` (size-ratchet byte budget, same precedent as
``loop_transport.py``): one factory owns the TCP-keepalive socket options
for every remote httpx client class, so a NAT/VPN mapping silently dropped
during a long silent reasoning stretch is detected by kernel probes within
minutes instead of hanging until the transport read timeout. Linux and
Darwin both get the idle/interval/count tuning where CPython exports the
constants, with values from ``config.py`` and Darwin's idle threshold set via
``TCP_KEEPALIVE`` (``platform_layer.tcp_keepalive_socket_options``); proxy-routed
installs (the cached and web-search clients skip the explicit transport, because
httpx env-proxy mounts require it absent), the Anthropic-native ``requests`` lane and
every other platform, Windows included (``SO_KEEPALIVE`` only), keep their
current behaviour — a disclosed residual.

``OUROBOROS_EXTRA_CA_BUNDLE``: the model transports here, Anthropic via ``requests``, the GigaChat SDK,
catalog and probe clients use ``extra_ca_bundle``'s merged path. Remote MCP, its sign-in and the app's pinned
Node and Claudexor downloads add the file to httpx's own trust (``extra_ca_context``). A Claudexor we start
reads the file itself (``claudexor_ca``).

It also owns how an openai SDK client takes its target: ``openai_client_class`` gives a route
the routing leaf declared keyless the SDK's keyless form, and a private compatible base URL with
its own query the form that composes each request path before that query; ``new_openai_client``
binds a direct OpenAI client to the organization and project its target resolved.

And the cut of a send to the person's own model (``SendCut``, ``cuttable_transport``): the sockets a
send opened, shut from another thread when that send must stop (``model_concurrency``: a background
call gives a local engine to the owner's turn; on Windows, where a shutdown wakes no read, a sync read
checks its cut between slices and an async connection is closed on its own loop). Every client of a
route to such a server records them (``local_http_client``, the no-proxy clients, ``llm_ollama``),
whether or not its server stated itself yet.
"""
from __future__ import annotations

import contextlib
import contextvars
import os
import socket
import stat
import sys
import threading
import time
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple


class ExtraCaBundleError(RuntimeError):
    """``OUROBOROS_EXTRA_CA_BUNDLE`` names a file that cannot serve as a trust anchor."""


class ExtraCaBundleUnreadable(ExtraCaBundleError):
    """The path cannot supply one stable, regular file to the certificate reader."""


_EXTRA_CA_BUNDLE_KEY = "OUROBOROS_EXTRA_CA_BUNDLE"
_merged_bundle_cache: Dict[Tuple[Any, ...], str] = {}
_ssl_context_cache: Dict[str, Any] = {}


def _extra_ca_path(value: Optional[str] = None):
    """The owner's file as a path, or None while the setting is empty; ``value`` stands for the task's setting."""
    import pathlib

    from ouroboros.settings_integrity import runtime_setting

    raw = str((runtime_setting(_EXTRA_CA_BUNDLE_KEY, "") if value is None else value) or "").strip()
    try:
        return pathlib.Path(raw).expanduser() if raw else None
    except RuntimeError as exc:  # a ``~user`` that names no account on this computer
        raise ExtraCaBundleUnreadable(f"{_EXTRA_CA_BUNDLE_KEY} is not readable: {raw} ({exc})") from exc


def _ca_file_identity(extra) -> Tuple[int, int, int, int, int]:
    """Identity and metadata for the loader and the merged-bundle cache; a read need not preserve atime."""
    try:
        info = extra.stat()
    except (OSError, ValueError) as exc:  # ValueError: a path with a NUL byte
        raise ExtraCaBundleUnreadable(f"{_EXTRA_CA_BUNDLE_KEY} is not readable: {extra} ({exc})") from exc
    if not stat.S_ISREG(info.st_mode):
        raise ExtraCaBundleUnreadable(f"{_EXTRA_CA_BUNDLE_KEY} is not a regular file: {extra}")
    return (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


def load_extra_ca_file(extra, context=None, *, identity=None) -> bytes:
    """Validate the file's own certificates and add them to ``context`` when supplied, both with OpenSSL's
    ``cafile`` semantics. A bare revocation list loads but adds no certificate. Count in an unseeded context:
    a root already in the client's trust is also a valid file. This keeps ``TRUSTED CERTIFICATE`` auxiliary
    trust and permits comments and a UTF-8 BOM. The bytes come back as stored, a byte-order mark included."""
    import re
    import ssl

    before = _ca_file_identity(extra) if identity is None else identity
    try:
        extra_bytes = extra.read_bytes()
        cafile = os.fspath(extra)
        counted = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        counted.load_verify_locations(cafile=cafile)
        if not counted.cert_store_stats()["x509"]:
            raise ExtraCaBundleError(f"{_EXTRA_CA_BUNDLE_KEY} holds no certificate to trust: {extra}")
        if context is not None:
            context.load_verify_locations(cafile=cafile)
    except ssl.SSLError as exc:
        der = re.match(rb"\x30[\x81-\x84]", extra_bytes) is not None  # a long ASN.1 SEQUENCE: DER, never PEM text
        binary = ", a binary (DER) certificate: convert it to PEM" if der else ""
        raise ExtraCaBundleError(
            f"{_EXTRA_CA_BUNDLE_KEY} holds no loadable PEM certificate: {extra}{binary} ({exc})") from exc
    except (OSError, ValueError) as exc:  # ValueError: a path with a NUL byte
        raise ExtraCaBundleUnreadable(f"{_EXTRA_CA_BUNDLE_KEY} is not readable: {extra} ({exc})") from exc
    # Both OpenSSL reads and the bytes for a merged bundle must belong to the same ordinary file revision.
    if _ca_file_identity(extra) != before:
        raise ExtraCaBundleUnreadable(f"{_EXTRA_CA_BUNDLE_KEY} changed while it was read: {extra}; try again")
    return extra_bytes


def extra_ca_context(value: Optional[str] = None):
    """httpx's own verifying context with the owner's file added, or None without the setting.

    Each call starts from httpx's default (``SSL_CERT_FILE`` or ``SSL_CERT_DIR`` when set, else certifi)
    and rereads the file. Certificate and hostname checks stay on; the client chooses proxies as before.
    ``value`` is the setting as the caller read it (app downloads, ``claudexor_ca``); otherwise use the
    task's setting. Raises ``ExtraCaBundleError`` like ``extra_ca_bundle``.
    """
    extra = _extra_ca_path(value)
    if extra is None:
        return None
    import httpx

    context = httpx.create_ssl_context()
    load_extra_ca_file(extra, context)
    return context


def extra_ca_bundle() -> Optional[str]:
    """Path of the trust bundle every first-party HTTP client verifies against, or None.

    ``OUROBOROS_EXTRA_CA_BUNDLE`` names a PEM file with the CA certificates the
    default bundle lacks (a TLS-inspecting corporate proxy, a national CA such
    as the one behind GigaChat). httpx, requests and the GigaChat SDK each take
    ONE bundle path and treat it as the whole trust list, so the owner's file is
    merged with certifi into a content-addressed
    ``<data>/state/extra-ca-bundle/<digest>.pem`` and that path is returned: a
    changed owner file yields a new path, so every cache keyed on the path — the
    SSL context below and the provider clients — rotates with it; siblings older
    than a day are pruned (a task still holding an earlier setting keeps its file).
    The file is read again when its identity (device, inode), change time,
    modification time or size differs, so a replacement under the same path is
    seen even when it keeps size and modification time.
    Unset returns None and every client is built exactly as before the setting
    existed. An unreadable or non-PEM file raises ``ExtraCaBundleError``: a
    silent fall-back to certifi would reproduce the very TLS failure the owner
    set the key to cure.
    """
    extra = _extra_ca_path()
    if extra is None:
        return None
    import pathlib

    from ouroboros.config import DATA_DIR

    bundle_dir = pathlib.Path(DATA_DIR) / "state" / "extra-ca-bundle"
    identity = _ca_file_identity(extra)
    key = (str(extra), str(bundle_dir), *identity)
    cached = _merged_bundle_cache.get(key)
    if cached and os.path.isfile(cached):
        return cached
    import certifi

    extra_bytes = load_extra_ca_file(extra, identity=identity).removeprefix(b"\xef\xbb\xbf")  # merged without a BOM

    import hashlib

    from ouroboros.utils import write_bytes_atomic

    base = pathlib.Path(certifi.where()).read_bytes()
    merged = base.rstrip(b"\n") + b"\n" + extra_bytes.rstrip(b"\n") + b"\n"
    digest = hashlib.sha256(merged).hexdigest()[:12]
    target = bundle_dir / f"{digest}.pem"
    try:
        if not target.is_file():
            bundle_dir.mkdir(parents=True, exist_ok=True)
            write_bytes_atomic(target, merged)
        cutoff = time.time() - 86400
        for stale in bundle_dir.glob("*.pem"):
            if stale != target:
                try:
                    if stale.stat().st_mtime < cutoff:
                        stale.unlink()
                except OSError:
                    pass  # a sibling another process is materializing or has just pruned
    except OSError as exc:
        raise ExtraCaBundleError(f"cannot write the merged trust bundle {target}: {exc}") from exc
    _merged_bundle_cache[key] = str(target)
    return str(target)


def trust_ssl_context():
    """The ``ssl.SSLContext`` over the merged bundle, or None without the setting.

    httpx deprecates a path-valued ``verify``; one context per merged bundle is
    built here and shared by every httpx client (a context is read-only after
    construction, so sharing across clients and threads is safe).
    """
    bundle = extra_ca_bundle()
    if bundle is None:
        return None
    context = _ssl_context_cache.get(bundle)
    if context is None:
        import ssl

        context = ssl.create_default_context(cafile=bundle)
        _ssl_context_cache[bundle] = context
    return context


def verify_kwargs() -> Dict[str, Any]:
    """``{"verify": <SSLContext>}`` for an httpx constructor, ``{}`` without the setting."""
    context = trust_ssl_context()
    return {"verify": context} if context is not None else {}


def requests_verify_kwargs() -> Dict[str, Any]:
    """``{"verify": <bundle path>}`` for a ``requests`` call, ``{}`` without the setting."""
    bundle = extra_ca_bundle()
    return {"verify": bundle} if bundle else {}


def remote_httpx_transport(
    async_client: bool = False,
    *,
    trust_env: bool = True,
    limits: Optional[Any] = None,
    extra_ca: bool = True,
):
    """Build the shared keepalive (Async)HTTPTransport.

    Socket options live on the transport (httpx ignores ``socket_options``
    on the Client itself). ``trust_env`` must be forwarded here too: httpx
    uses an explicit transport as-is, so ``Client(trust_env=False)`` alone
    never reaches ``create_ssl_context`` — the no-proxy clients pass
    ``trust_env=False`` to keep SSL_CERT_FILE/SSL_CERT_DIR env isolation.
    ``extra_ca=False``: no owner's bundle (``verify_kwargs``) for a client that speaks plain http only (the built-in
    server on loopback), so an unreadable bundle cannot stop it; its default verification stays as it is.
    """
    import httpx

    from ouroboros.platform_layer import tcp_keepalive_socket_options

    kwargs: Dict[str, Any] = {
        "socket_options": tcp_keepalive_socket_options(),
        "trust_env": trust_env,
    }
    if extra_ca:
        kwargs.update(verify_kwargs())
    if limits is not None:
        kwargs["limits"] = limits
    transport_cls = httpx.AsyncHTTPTransport if async_client else httpx.HTTPTransport
    try:
        return transport_cls(**kwargs)
    except TypeError:
        # httpx < 0.25 has no ``socket_options`` parameter; the dependency pin
        # is a bare ``httpx``, so such a venv is legal. Rebuild without the
        # keepalive tuning (silently absent) rather than killing every remote
        # call at client construction — same guard shape as the openai
        # Default-client getattr fallback below.
        kwargs.pop("socket_options", None)
        return transport_cls(**kwargs)


def _sdk_pool_limits():
    """openai-SDK-equivalent pool limits for long-lived clients.

    An explicit transport ignores the Client-level limits, silently
    downgrading the SDK's 1000/100 pool to the httpx 100/20 defaults — and a
    self-inflicted PoolTimeout would then read as a transport outage.
    """
    import httpx

    return httpx.Limits(
        max_connections=1000, max_keepalive_connections=100, keepalive_expiry=5.0
    )


_SEND_CUT: contextvars.ContextVar = contextvars.ContextVar("ouroboros_send_cut", default=None)

# A shutdown wakes a read blocked on its socket on macOS and Linux. On Windows it wakes neither a pending ``select`` (a
# socket with a timeout) nor the Proactor loop's overlapped ``WSARecv``: there a cut send's sync read checks its cut
# between slices (``_RecordedStream.read``) and its async connection is closed on its own loop (``_LoopClose``). Tests
# take that path on any platform: ``_WINDOWS_CUT`` set, and a shutdown that sends its FIN but wakes no read, as there
# (``_SHUT_HOW = socket.SHUT_WR``).
_WINDOWS_CUT = sys.platform == "win32"
_SHUT_HOW = socket.SHUT_RDWR
_READ_SLICE_SEC = 0.05  # a transport poll, the step the queue itself polls at (``model_concurrency._POLL_SEC``)
_LOOP_CLOSES: set = set()  # the close tasks a cut started on connections' own loops, each held until done


class SendCut:
    """The connections one physical send opened, shut from another thread when that send must stop.

    A model on this computer (the built-in server, llama.cpp, Ollama) computes for the connection that asked and
    stops at its next batch when that connection closes (llama.cpp and Ollama by themselves, the built-in server
    through ``local_model_server.install_abandoned_request_stop``). A send blocked in its client cannot be stopped through
    that client from another thread, and closing the client does not reliably reach a request already in flight;
    a socket shut down (``SHUT_RDWR``) wakes the read blocked on it on macOS and Linux, and on Windows the shut send's
    sync read sees the cut within a slice and its async connection is closed on its loop (``_WINDOWS_CUT``). ``cut``
    shuts every connection recorded so far and every one recorded after it: a cut that comes before the connection
    opens stops it there."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sockets: list = []  # each connection's socket; on Windows an async one's ``_LoopClose``
        self.cut_at: Optional[float] = None  # ``time.monotonic()`` of the cut; None while the send may run
        self._severed = False

    @property
    def severed(self) -> bool:
        """The cut shut a connection of this send that was still open, so its error is the cut's. A client that records
        none (one built without ``cuttable_transport``), or whose connections it closed itself (a refusal or an answer
        read whole), runs to its own end and keeps its own errors. Read under the lock the shut runs under, so the read
        a shut woke sees it."""
        with self._lock:
            return self._severed

    def record(self, sock: Any) -> None:
        with self._lock:
            if self.cut_at is None:
                self._sockets.append(sock)
            else:
                self._severed = _shut(sock) or self._severed

    def record_loop_close(self, loop_close: "_LoopClose") -> bool:
        """Windows: record an async connection the cut closes on its loop; True when the cut came first, so its opener
        closes it before its request is written."""
        with self._lock:
            if self.cut_at is None:
                self._sockets.append(loop_close)
                return False
            self._severed = True
            return True

    def cut(self) -> None:
        with self._lock:
            if self.cut_at is None:
                self.cut_at = time.monotonic()
            sockets, self._sockets = self._sockets, []
            for sock in sockets:
                if isinstance(sock, _LoopClose):
                    sock.close()  # severed on its loop, if still open there
                else:
                    self._severed = _shut(sock) or self._severed


def _shut(sock: Any) -> bool:
    """Shut ``sock`` both ways; whether that ran (a socket its client already closed refuses it). A ``socket.socket``
    is shut through its own class, on every platform: the shutdown ``ssl.SSLSocket`` adds also drops the SSL object the
    read in another thread uses, whose next read would then take the raw socket (TLS records as plain bytes, what had
    already arrived lost) or fail outside httpcore's error types."""
    try:
        if isinstance(sock, socket.socket):
            socket.socket.shutdown(sock, _SHUT_HOW)
        else:
            sock.shutdown(_SHUT_HOW)
    except (OSError, AttributeError):
        return False
    return True


class _LoopClose:
    """Windows: an async connection the cut closes on its own loop. Its stream's ``aclose`` aborts the transport, which
    cancels the overlapped read pending on it (a shutdown from another thread does not) and wakes that read as closed
    (``anyio.ClosedResourceError``, so ``httpcore.ReadError``). Over TLS it stays the plain stream under it, so no TLS
    close runs. ``closed``: the connection's own client closed it first."""

    __slots__ = ("cut", "stream", "sock", "loop", "closed")

    def __init__(self, cut: SendCut, stream: Any, loop: Any):
        self.cut, self.stream, self.loop, self.closed = cut, stream, loop, False
        self.sock = stream.get_extra_info("socket")

    def close(self) -> None:
        """From any thread: have the connection's own loop close it."""
        with contextlib.suppress(RuntimeError):  # its loop has closed, and its connections with it
            self.loop.call_soon_threadsafe(self._close)

    def _close(self) -> None:
        """On the connection's loop: one still open there is the cut's (``SendCut.severed``) and its ``aclose`` runs as
        a task held until done (``_LOOP_CLOSES``); one that ended first keeps its own end."""
        if self.closed or (self.sock is not None and self.sock.fileno() == -1):
            return
        with self.cut._lock:
            self.cut._severed = True
        task = self.loop.create_task(_quiet_close(self.stream))
        _LOOP_CLOSES.add(task)
        task.add_done_callback(_LOOP_CLOSES.discard)


async def _quiet_close(stream: Any) -> None:
    """A close that fails leaves the send to its own end, an answer or its own timeout."""
    with contextlib.suppress(Exception):
        await stream.aclose()


@contextlib.contextmanager
def send_cut_scope(cut: Optional[SendCut]):
    """Bind ``cut`` to the sends made in this context: a ``cuttable_transport`` records their sockets in it."""
    token = _SEND_CUT.set(cut)
    try:
        yield cut
    finally:
        _SEND_CUT.reset(token)


def _record_stream(stream: Any, recorded: type) -> Any:
    """Record ``stream``'s socket in the bound cut and hand it on as ``recorded`` (``_RecordedStream``): its TLS upgrade
    records the upgraded stream's socket too. With no cut bound the stream passes as it is."""
    cut = _SEND_CUT.get()
    if cut is None:
        return stream
    sock = stream.get_extra_info("socket")
    if sock is not None:
        cut.record(sock)
    return recorded(stream, cut)


class _Recorded:
    """A connection's stream and the cut bound where it opened (on Windows an async one's ``_LoopClose`` too); all but
    what a subclass names is the stream's own."""

    def __init__(self, inner: Any, cut: SendCut, loop_close: Optional[_LoopClose] = None):
        self._inner, self._cut, self._loop_close = inner, cut, loop_close

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordedStream(_Recorded):
    """A connection's stream whose TLS upgrade (``start_tls``) records the socket the upgraded stream reads: TLS moves
    the descriptor into a new socket object (``ssl.SSLContext.wrap_socket``), so the one recorded where the
    connection opened no longer shuts it."""

    def start_tls(self, *args: Any, **kwargs: Any) -> Any:
        return _record_stream(self._inner.start_tls(*args, **kwargs), _RecordedStream)

    def read(self, max_bytes: int, timeout: Optional[float] = None) -> bytes:
        """On Windows, where a shutdown wakes no read (``_WINDOWS_CUT``), the read goes in slices of at most
        ``_READ_SLICE_SEC``: what arrives returns as it is, a slice that timed out once the cut severed the connection
        ends the read as the cut's ``httpcore.ReadError``, and one that timed out before never ends it; its own timeout
        still ends it at its deadline. Elsewhere, and for a read that does not wait (``timeout <= 0``), it is the
        stream's own."""
        if not _WINDOWS_CUT or (timeout is not None and timeout <= 0):
            return self._inner.read(max_bytes, timeout=timeout)
        import httpcore

        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            left = _READ_SLICE_SEC if deadline is None else min(deadline - time.monotonic(), _READ_SLICE_SEC)
            if left <= 0:
                raise httpcore.ReadTimeout("timed out")
            try:
                return self._inner.read(max_bytes, timeout=left)
            except httpcore.ReadTimeout:
                if self._cut.severed:
                    raise httpcore.ReadError("connection cut") from None


class _RecordedAsyncStream(_Recorded):
    """As ``_RecordedStream``, on an event loop. On Windows the connection's ``_LoopClose`` stays its own through TLS,
    and its own close marks it closed first."""

    async def start_tls(self, *args: Any, **kwargs: Any) -> Any:
        upgraded = await self._inner.start_tls(*args, **kwargs)
        if self._loop_close is None:
            return _record_stream(upgraded, _RecordedAsyncStream)
        return _RecordedAsyncStream(upgraded, self._cut, self._loop_close)

    async def aclose(self) -> None:
        if self._loop_close is not None:
            self._loop_close.closed = True
        await self._inner.aclose()


class _RecordingBackend:
    """The pool's own network backend, recording each connection's socket where it opens."""

    def __init__(self, inner: Any):
        self._inner = inner

    def connect_tcp(self, *args: Any, **kwargs: Any) -> Any:
        return _record_stream(self._inner.connect_tcp(*args, **kwargs), _RecordedStream)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordingAsyncBackend(_RecordingBackend):
    async def connect_tcp(self, *args: Any, **kwargs: Any) -> Any:
        stream, cut = await self._inner.connect_tcp(*args, **kwargs), _SEND_CUT.get()
        if cut is None or not _WINDOWS_CUT:
            return _record_stream(stream, _RecordedAsyncStream)
        import asyncio

        import httpcore

        try:
            loop_close = _LoopClose(cut, stream, asyncio.get_running_loop())
        except RuntimeError:  # no asyncio loop (trio): recorded as elsewhere
            return _record_stream(stream, _RecordedAsyncStream)
        if cut.record_loop_close(loop_close):  # the cut came first: closed before its request is written
            await stream.aclose()
            raise httpcore.ConnectError("connection cut")
        return _RecordedAsyncStream(stream, cut, loop_close)


def cuttable_transport(async_client: bool = False, *, trust_env: bool = True, extra_ca: bool = True):
    """The (Async)HTTPTransport of a client that talks to a model on this computer: every request on a fresh
    connection (a pooled one would carry no record; a loopback handshake costs nothing beside a model call), each
    connection's socket recorded in the ``SendCut`` bound where it opens (``send_cut_scope``) and again where TLS
    upgrades it (``_RecordedStream``; on Windows an async connection's ``_LoopClose``, once). The backend sits on
    httpx's private pool (httpx 0.28, httpcore 1.0: ``_pool._network_backend``); a transport without it is the
    plain one and its sends cannot be cut, which ``tests/test_model_concurrency.py`` pins."""
    import httpx

    transport = remote_httpx_transport(async_client, trust_env=trust_env,
                                       limits=httpx.Limits(max_keepalive_connections=0), extra_ca=extra_ca)
    pool = getattr(transport, "_pool", None)
    inner = getattr(pool, "_network_backend", None)
    if inner is not None:
        pool._network_backend = (_RecordingAsyncBackend if async_client else _RecordingBackend)(inner)
    return transport


def local_http_client(async_client: bool = False, *, follow_redirects: bool = True, trust_env: bool = True,
                      extra_ca: bool = True):
    """The openai SDK's Default(Async)HttpxClient on a ``cuttable_transport``, for a route to the person's own model
    (the built-in server, ``llm_openai_compatible.local_server_route``); None for an SDK without that class, whose
    default client then serves uncut. ``follow_redirects=False`` is held by the client itself (openai<2 has no
    per-request redirect option); ``trust_env`` reaches the transport's TLS context, as ``keepalive_http_client``'s
    does, and ``extra_ca`` whether the owner's bundle joins it (``remote_httpx_transport``). With an explicit transport
    httpx mounts no environment proxy."""
    import openai

    cls = getattr(openai, "DefaultAsyncHttpxClient" if async_client else "DefaultHttpxClient", None)
    if cls is None:
        return None
    try:
        return cls(transport=cuttable_transport(async_client, trust_env=trust_env, extra_ca=extra_ca),
                   **({} if follow_redirects else {"follow_redirects": False}))
    except TypeError:  # an SDK generation whose Default client rejects a transport: its default construction
        return None


def reaches_directly(target: Mapping[str, Any], no_proxy: bool = False) -> bool:
    """Whether this process reaches ``target``'s server itself, through no proxy: by the send's own no-proxy setting
    (``utils.transport_no_proxy``, or its caller's) unless the launcher requires the proxy (``model_proxy_required``),
    at a loopback address, or with no proxy configured that a client would honor (its mounts need the default
    transport). Only such a client of the person's own server records its connections, so only there can a send be
    cut, and only there does a blank limit queue it (``model_concurrency``)."""
    from ouroboros.transport_custody import is_loopback_base_url

    url = target.get("base_url")
    if not model_proxy_required():
        return bool(no_proxy) or is_loopback_base_url(url) or not env_proxies_configured()
    if is_loopback_base_url(url):
        return True
    if not url:
        return not env_proxies_configured()
    # Match the client's actual scheme and NO_PROXY mounts, without building a client/TLS pool for a queue decision.
    from httpx import URL
    from httpx._utils import URLPattern, get_environment_proxies

    target_url = URL(str(url))
    mounts = {URLPattern(pattern): proxy for pattern, proxy in get_environment_proxies().items()}
    return next((mounts[p] is None for p in sorted(mounts) if p.matches(target_url)), True)


def proxy_may_answer(client: Any, url: str) -> bool:
    """A forward proxy can originate a plaintext reply. Let httpx select its mount, including NO_PROXY;
    an HTTPS tunnel still has to complete the client's verified TLS handshake with the origin."""
    import httpx

    target = httpx.URL(url)
    return target.scheme != "https" and client._transport_for_url(target) is not client._transport


def sdk_http_client(target: Mapping[str, Any], async_client: bool = False, *, follow_redirects: bool = True):
    """The http client of ``target``'s openai SDK client: for a route to the person's own model
    (``llm_openai_compatible.local_server_route``) this process reaches directly (``reaches_directly``) one whose sends
    can be cut (``local_http_client``); for any other route ``keepalive_http_client``. None: the SDK's default client
    serves."""
    from ouroboros.llm_openai_compatible import local_server_route

    build = local_http_client if local_server_route(target) and reaches_directly(target) else keepalive_http_client
    return build(async_client=async_client, follow_redirects=follow_redirects)


def env_proxies_configured() -> bool:
    """True when any proxy httpx would honor is configured.

    Mirrors httpx (``get_environment_proxies`` builds its mounts from
    ``urllib.request.getproxies()``): that includes not only the
    HTTP(S)_PROXY/ALL_PROXY env vars but also macOS SystemConfiguration and
    the Windows registry, so a system-proxy install (no env vars; a typical
    GUI-launched macOS app) is detected too. httpx honors those proxies only
    when no explicit transport is passed, so attaching the keepalive
    transport there would silently break the install's only working egress.
    A lone ``no``/NO_PROXY entry does not count.
    """
    import urllib.request

    proxies = urllib.request.getproxies()
    return any(scheme in ("http", "https", "all") for scheme in proxies)


def redirect_free_sdk_client() -> bool:
    """Whether this openai SDK has the Default client classes, sync and async, that ``keepalive_http_client`` and
    ``local_http_client`` build to refuse redirects; without them the SDK's own client serves, which follows one."""
    import openai

    return all(getattr(openai, name, None) is not None for name in ("DefaultHttpxClient", "DefaultAsyncHttpxClient"))


def keepalive_http_client(async_client: bool = False, *, follow_redirects: bool = True):
    """openai Default(Async)HttpxClient on the keepalive transport, or None.

    None on proxy-routed installs without a trust bundle: they keep the SDK
    default construction so httpx env-proxy mounts survive (disclosed residual:
    no TCP-keepalive tuning there); with a bundle the Default client carries it
    as ``verify`` and still mounts the env proxies. ``follow_redirects=False`` is
    held by the client itself (openai<2 has no per-request redirect option), so a
    proxy-routed install then gets the Default client without a transport, not None.
    """
    proxied = env_proxies_configured()
    bundle = extra_ca_bundle()
    if proxied and bundle is None and follow_redirects:
        return None
    import openai

    cls = getattr(
        openai,
        "DefaultAsyncHttpxClient" if async_client else "DefaultHttpxClient",
        None,
    )
    if cls is None:
        # An SDK build without the Default client classes falls back to SDK
        # default construction (no keepalive tuning) rather than failing the
        # LLM client construction over a tuning concern.
        return None
    # Proxy-routed installs keep SDK default construction (env proxy mounts
    # survive only without an explicit transport) and receive the trust bundle
    # through ``verify``; everyone else gets it on the keepalive transport.
    kwargs: Dict[str, Any] = (
        verify_kwargs() if proxied
        else {"transport": remote_httpx_transport(async_client, limits=_sdk_pool_limits())}
    )
    if not follow_redirects:
        kwargs["follow_redirects"] = False
    try:
        return cls(**kwargs)
    except TypeError:
        # A future SDK generation whose Default client rejects the transport
        # object falls back to SDK default construction the same way.
        return None


_keyless_client_classes: Dict[Any, Any] = {}
_queried_client_classes: Dict[Any, Any] = {}


def _queried_client_class(base):
    """``base`` for a base URL with its own query, which the SDK would otherwise fold into the path: it
    composes each request path after the base's raw path, query inside it, so ``?route=1`` meets
    ``/chat/completions`` as the query ``route=1/chat/completions``. This form keeps the query as the tail
    of its stored base URL, the bytes the address was saved with, and composes each path before it: order,
    repeats and escapes reach the server as typed, and ``copy()``/``with_options()`` carry it with the base.
    A request that adds query parameters of its own (``extra_query``, ``default_query``) takes the SDK's
    merge, which keeps one value per name; no route here sets any."""
    queried = _queried_client_classes.get(base)
    if queried is None:
        class Queried(base):
            def _enforce_trailing_slash(self, url):
                path, mark, query = url.raw_path.partition(b"?")
                return url if path.endswith(b"/") else url.copy_with(raw_path=path + b"/" + mark + query)

            def _prepare_url(self, url):
                import httpx

                subpath = httpx.URL(url)
                if not subpath.is_relative_url:
                    return subpath
                path, _, query = self.base_url.raw_path.partition(b"?")
                return self.base_url.copy_with(
                    raw_path=path + subpath.raw_path.lstrip(b"/") + (b"?" + query if query else b""))

        queried = _queried_client_classes[base] = Queried
        queried.__name__ = queried.__qualname__ = f"Queried{base.__name__}"
    return queried


def _keeps_query_after_path(target: Dict[str, Any]) -> bool:
    """The route whose metadata read keeps the base URL's query verbatim (``llm_ollama._discoverable`` and
    ``_url``): a private compatible address that has one. Every other route keeps the SDK's composition."""
    from ouroboros.server_window import private_host

    base_url = str(target.get("base_url") or "").strip()
    return bool(target.get("provider") == "openai-compatible" and "?" in base_url.partition("#")[0]
                and private_host(base_url))


def ouroboros_client_headers() -> dict[str, str]:
    """Our own client identity for routes that ask callers to identify themselves."""
    from ouroboros import __version__

    return {"User-Agent": f"Ouroboros/{__version__}"}


_profiled_client_classes: dict = {}


def _profiled_client_class(base):
    """Do not inherit ambient SDK headers or allow redirects for a bound key (``profiled_client``).

    The SDK rereads OPENAI_CUSTOM_HEADERS and organization/project even in copy/with_options.
    In particular an ambient Authorization header can replace or duplicate the bound key.
    """
    if base not in _profiled_client_classes:
        class Profiled(base):
            def __init__(self, **kwargs):
                super().__init__(**kwargs)
                if getattr(self._client, "follow_redirects", True):
                    raise RuntimeError("A profiled client must not follow redirects; nothing was sent")
                self.organization = self.project = None
                self._custom_headers = dict(kwargs.get("default_headers") or {})

        _profiled_client_classes[base] = Profiled
    return _profiled_client_classes[base]


def openai_client_class(target: Dict[str, Any], *, async_client: bool = False):
    """The openai SDK client class for ``target``: ordinary, profiled, keyless or query-bearing as needed.

    Only the route declares an endpoint keyless (``target["keyless"]``: the dedicated
    OpenAI-compatible endpoint saved without a key, "Leave empty for no auth"); a key on
    the target always wins. openai 2.x
    refuses a blank key twice before any HTTP: construction raises "Missing credentials"
    and each request "Could not resolve authentication method". A route that needs its key
    and has none refuses here instead, typed (``credential_refusal.require_key``; a compatible route with no address,
    ``require_endpoint``). The keyless form waives
    the construction check and sends the SDK's own explicit ``Authorization`` omission
    with every request, so no credential from any source (a key, the SDK's environment,
    default headers) reaches the endpoint, and no placeholder key exists anywhere. A private compatible
    base URL that carries its own query gets the query form (``_queried_client_class``), so the send
    names the connection its metadata read named; the two forms compose.
    """
    import openai

    from ouroboros.credential_refusal import require_endpoint, require_key

    require_endpoint(target)  # a compatible route without its address never reaches the SDK's default host
    require_key(target)
    client = openai.AsyncOpenAI if async_client else openai.OpenAI
    if _keyless(target):
        keyless = _keyless_client_classes.get(client)
        if keyless is None:
            keyless = _keyless_client_classes[client] = _keyless_client_class(client, async_client)
        client = keyless
    elif profiled_client(target):
        client = _profiled_client_class(client)
    return _queried_client_class(client) if _keeps_query_after_path(target) else client


def _keyless(target: Dict[str, Any]) -> bool:
    return bool(target.get("keyless")) and not str(target.get("api_key") or "").strip()


def profiled_client(target: Dict[str, Any]) -> bool:
    """Whether ``target``'s client is the profiled one, which drops the SDK's environment (``_profiled_client_class``):
    a compatible row's ``profile``, AI/ML API or preserved Z.ai Chat, the one predicate client construction and
    ``sdk_environment_identity`` share; a keyless target is never it."""
    from ouroboros.reasoning_artifacts import preserves_zai_thinking

    profiled = preserves_zai_thinking(target) or target.get("provider") == "aimlapi" or (
        target.get("provider") == "openai-compatible" and bool(target.get("profile")))
    return profiled and not _keyless(target)


_SDK_ACCOUNT_ENV = {"organization": "OPENAI_ORG_ID", "project": "OPENAI_PROJECT_ID"}
_SDK_ACCOUNT_HEADERS = {"openai-organization": "organization", "openai-project": "project"}


def _sdk_header_lines():
    """``OPENAI_CUSTOM_HEADERS`` as the SDK itself parses it while building a client: each line with a colon is a
    header, name and value stripped (a later line of the same name replaces an earlier one)."""
    for line in os.environ.get("OPENAI_CUSTOM_HEADERS", "").split("\n"):
        colon = line.find(":")
        if colon >= 0:
            yield line[:colon].strip(), line[colon + 1:].strip()


def openai_sdk_account() -> Dict[str, str]:
    """The organization and project the openai SDK itself would send, only where set (blank is sent as blank).

    As the SDK builds a client it reads ``OPENAI_ORG_ID`` and ``OPENAI_PROJECT_ID`` and lays the lines of
    ``OPENAI_CUSTOM_HEADERS`` over them; a line naming either header, in any case, decides it (the last such line).
    The direct OpenAI target carries the result (``sdk_account``), so its client, the client cache and the digested
    recipient (``context_window.bound_target_scope``) share one read. Values stay in the target, as its key does."""
    account = {field: os.environ[name] for field, name in _SDK_ACCOUNT_ENV.items() if name in os.environ}
    for name, value in _sdk_header_lines():
        if field := _SDK_ACCOUNT_HEADERS.get(name.lower()):
            account[field] = value
    return account


def sdk_environment_identity(target: Dict[str, Any]) -> list:
    """What the openai SDK would add to ``target``'s requests from this process's environment beyond the account the
    target resolved, by name only (values are never read out): each ``OPENAI_CUSTOM_HEADERS`` line, and
    ``OPENAI_ORG_ID``/``OPENAI_PROJECT_ID`` where the target resolved no ``sdk_account``. A gateway may read any of
    them as another account or tenant, so a send carrying an attached original goes only when none is listed
    (``vision_media._unbound_transport``); nothing is stripped. Not listed: the direct OpenAI target's own
    organization and project (``openai_sdk_account``), a header the route passes itself (it wins), the
    ``Authorization`` a keyless endpoint omits from every request, and all of it on a profiled client
    (``profiled_client``)."""
    if profiled_client(target):
        return []  # its client drops the SDK's environment (``_profiled_client_class``)
    direct, routed = target.get("sdk_account") is not None, target.get("default_headers") or {}
    keyless = _keyless(target)
    added = [] if direct else [name for name in _SDK_ACCOUNT_ENV.values() if name in os.environ]
    for name, _value in _sdk_header_lines():
        lower = name.lower()
        if name and name not in routed and not (direct and lower in _SDK_ACCOUNT_HEADERS) and not (
                keyless and lower == "authorization"):
            added.append("OPENAI_CUSTOM_HEADERS")
    return list(dict.fromkeys(added))


def new_openai_client(target: Dict[str, Any], *, async_client: bool = False, **kwargs: Any):
    """``target``'s SDK client, sending the organization and project the target resolved, or neither.

    The SDK reads its environment again as it is built; what it took there for these two headers is replaced by the
    target's pair, while a header the route passed itself (``default_headers``) still decides. A target that resolved
    no ``sdk_account`` (every route but direct OpenAI) keeps the SDK's own construction."""
    client_class = openai_client_class(target, async_client=async_client)
    account = target.get("sdk_account")
    if account is None:
        return client_class(**kwargs)
    client = client_class(**{field: account[field] for field in _SDK_ACCOUNT_ENV if field in account}, **kwargs)
    client.organization, client.project = account.get("organization"), account.get("project")
    routed = kwargs.get("default_headers") or {}
    client._custom_headers = {name: value for name, value in client._custom_headers.items()
                              if name.lower() not in _SDK_ACCOUNT_HEADERS or name in routed}
    return client


def _keyless_client_class(base, async_client: bool):
    import inspect

    from openai import Omit

    # openai<2 has no construction check to waive: it already accepts a blank key.
    waiver = ({"_enforce_credentials": False}
              if "_enforce_credentials" in inspect.signature(base.__init__).parameters else {})

    def omit_authorization(options):
        headers = options.headers if isinstance(options.headers, Mapping) else {}
        options.headers = {**headers, "Authorization": Omit()}
        return options

    class Keyless(base):
        def __init__(self, **kwargs):  # ``copy()``/``with_options()`` rebuild through here too
            super().__init__(**{**kwargs, "api_key": "", **waiver})

        def _build_headers(self, options, *, retries_taken=0):
            headers = super()._build_headers(options, retries_taken=retries_taken)
            # SDK dictionaries merge case-sensitively; the final Headers object does not.
            # Strip every spelling, including defaults or per-request overrides.
            headers.pop("Authorization", None)
            return headers

    if async_client:
        class KeylessAsync(Keyless):
            async def _prepare_options(self, options):
                return omit_authorization(await super()._prepare_options(options))
        client = KeylessAsync
    else:
        class KeylessSync(Keyless):
            def _prepare_options(self, options):
                return omit_authorization(super()._prepare_options(options))
        client = KeylessSync

    client.__name__ = client.__qualname__ = f"Keyless{base.__name__}"
    return client


MODEL_PROXY_REQUIRED_ENV = "OUROBOROS_MODEL_PROXY_REQUIRED"


def model_proxy_required() -> bool:
    """Honor the launcher's proxy in compatible model clients and HTTP recovery probes."""
    return os.environ.get(MODEL_PROXY_REQUIRED_ENV) == "1"


def _one_shot_model_transport(target: Mapping[str, Any], *, async_client: bool = False) -> dict[str, Any]:
    """Keep direct local sends cancellable; leave proxy mounts to httpx for a proxied send."""
    from ouroboros.llm_openai_compatible import local_server_route

    if model_proxy_required() and not reaches_directly(target):
        # Explicit transports disable httpx's environment proxy mounts.
        return {"trust_env": True, **verify_kwargs()}

    # With the flag, trust the launcher's certificate paths even when the destination is direct.
    return {
        "trust_env": False,
        "mounts": {},
        "transport": (cuttable_transport if local_server_route(target) else remote_httpx_transport)(
            async_client, trust_env=model_proxy_required()),
    }


def model_read_client_options(target: Mapping[str, Any]) -> dict[str, Any]:
    """Share the send's route and trust under the flag. Otherwise keep the recovery probe direct."""
    return _one_shot_model_transport(target) if model_proxy_required() else {"trust_env": False, **verify_kwargs()}


def model_read_get(url: str, **request: Any) -> Any:
    """Read model metadata. Only an opted-in launch supplies its own HTTP client transport."""
    import httpx

    if not model_proxy_required():
        return httpx.get(url, **request, **verify_kwargs())
    with httpx.Client(**model_read_client_options({"base_url": url})) as client:
        return client.get(url, **request)


def make_no_proxy_client(target: Dict[str, Any], timeout: Any) -> Tuple[Any, Any]:
    """Per-call OpenAI client isolated from the proxy/SSL environment unless the launcher requires a proxy
    (``model_proxy_required``); a route to the person's own model sends on a ``cuttable_transport`` (a forked macOS
    worker's sends take this client: ``utils.transport_no_proxy``).

    ``timeout`` is the caller's explicit per-call bound (an ``httpx.Timeout``
    or a float); no default is applied here.
    """
    import httpx

    http_client = httpx.Client(
        timeout=timeout,
        **_one_shot_model_transport(target),
    )
    oa_client = new_openai_client(
        target,
        api_key=str(target.get("api_key") or ""),
        base_url=str(target.get("base_url") or ""),
        default_headers=dict(target.get("default_headers") or {}),
        http_client=http_client,
        max_retries=0,
    )
    return oa_client, http_client


def make_no_proxy_async_client(target: Dict[str, Any], timeout: Any) -> Tuple[Any, Any]:
    """Async variant of :func:`make_no_proxy_client`.

    ``timeout`` is the caller's explicit per-call bound, as above.
    """
    import httpx

    http_client = httpx.AsyncClient(
        timeout=timeout,
        **_one_shot_model_transport(target, async_client=True),
    )
    oa_client = new_openai_client(
        target, async_client=True,
        api_key=str(target.get("api_key") or ""),
        base_url=str(target.get("base_url") or ""),
        default_headers=dict(target.get("default_headers") or {}),
        http_client=http_client,
        max_retries=0,
    )
    return oa_client, http_client


def web_search_openai_client(
    *, api_key: str, base_url: Optional[str], timeout: Optional[float] = None,
    default_headers: Optional[Dict[str, str]] = None, follow_redirects: bool = True,
):
    """Web-search OpenAI client (Q16 coverage) on the keepalive transport.

    ``follow_redirects=False`` (DeepSeek Search) fails closed on an SDK without a usable Default client."""
    from openai import OpenAI

    kwargs: Dict[str, Any] = {"api_key": api_key, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    if default_headers:
        kwargs["default_headers"] = dict(default_headers)
    http_client = keepalive_http_client(follow_redirects=follow_redirects)
    if http_client is None and not follow_redirects:
        raise RuntimeError("this openai SDK cannot build a web search client that refuses redirects")
    if http_client is not None:
        kwargs["http_client"] = http_client
    return OpenAI(**kwargs)
