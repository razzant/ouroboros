"""Shared httpx transport construction for remote LLM clients.

Extracted from ``llm.py`` (size-ratchet byte budget, same precedent as
``loop_transport.py``): one factory owns the TCP-keepalive socket options
for every remote httpx client class, so a NAT/VPN mapping silently dropped
during a long silent reasoning stretch is detected by kernel probes within
minutes instead of hanging until the transport read timeout. Linux and
Darwin both get the idle/interval/count tuning where CPython exports the
constants, with values from ``config.py`` and Darwin's idle threshold set via
``TCP_KEEPALIVE`` (``platform_layer.tcp_keepalive_socket_options``); proxy-routed
sends (their clients skip the explicit transport, because httpx env-proxy mounts
require it absent), the Anthropic-native ``requests`` lane and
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
call gives a local engine to the owner's turn; on Windows, where a shutdown wakes no read, the send's read
checks its cut between slices). Every client of a route to such a server records them
(``local_http_client``, the one-call clients, ``llm_ollama``), whether or not its server stated itself yet.
And what a send's transport shows of how far it got (``send_facts_scope``): observation only, no wait or retry reads it.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import re
import socket
import stat
import sys
import threading
import time
import urllib.request
from collections.abc import Mapping
from typing import Any, Dict, Optional, Tuple

from ouroboros.loopback_http import is_loopback_base_url
from ouroboros.net_tls import default_ssl_context, ssl_context_for_bundle

log = logging.getLogger(__name__)


class ExtraCaBundleError(RuntimeError):
    """``OUROBOROS_EXTRA_CA_BUNDLE`` names a file that cannot serve as a trust anchor."""


class ExtraCaBundleUnreadable(ExtraCaBundleError):
    """The path cannot supply one stable, regular file to the certificate reader."""


_EXTRA_CA_BUNDLE_KEY = "OUROBOROS_EXTRA_CA_BUNDLE"
_merged_bundle_cache: Dict[Tuple[Any, ...], str] = {}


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
    TLS context (``net_tls``) and the provider clients — rotates with it; siblings older
    than a day are pruned (a task still holding an earlier setting keeps its file).
    The file is read again when its identity (device, inode), change time,
    modification time or size differs, so a replacement under the same path is
    seen even when it keeps size and modification time.
    Unset returns None: every client keeps its default roots. An unreadable or
    non-PEM file raises ``ExtraCaBundleError``: a silent fall-back to certifi
    would reproduce the very TLS failure the owner set the key to cure.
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
    """Process-shared ``ssl.SSLContext`` (merged extra CA bundle or ``default_ssl_context()``)."""
    bundle = extra_ca_bundle()
    return default_ssl_context() if bundle is None else ssl_context_for_bundle(bundle)


def verify_kwargs() -> Dict[str, Any]:
    """``{"verify": <SSLContext>}`` for an httpx constructor (merged bundle or shared default)."""
    return {"verify": trust_ssl_context()}


def requests_verify_kwargs() -> Dict[str, Any]:
    """``{"verify": <bundle path>}`` for a ``requests`` call, ``{}`` without the setting."""
    bundle = extra_ca_bundle()
    return {"verify": bundle} if bundle else {}


def remote_httpx_transport(
    *,
    limits: Optional[Any] = None,
    extra_ca: bool = True,
):
    """Build the shared keepalive HTTPTransport.

    Socket options live on the transport (httpx ignores ``socket_options``
    on the Client itself). An explicit transport reads no proxy, in any
    process, and trusts the certificates the environment names
    (SSL_CERT_FILE, SSL_CERT_DIR) whatever its client's ``trust_env``.
    ``extra_ca=False``: no owner's bundle (``verify_kwargs``) for a client that speaks plain http only (the built-in
    server on loopback), so an unreadable bundle cannot stop it; its default verification stays as it is.
    """
    import httpx

    from ouroboros.platform_layer import tcp_keepalive_socket_options

    kwargs: Dict[str, Any] = {
        "socket_options": tcp_keepalive_socket_options(),
    }
    if extra_ca:
        kwargs.update(verify_kwargs())
    else:
        kwargs["verify"] = default_ssl_context()
    if limits is not None:
        kwargs["limits"] = limits
    try:
        return httpx.HTTPTransport(**kwargs)
    except TypeError:
        # httpx < 0.25 has no ``socket_options`` parameter; the dependency pin
        # is a bare ``httpx``, so such a venv is legal. Rebuild without the
        # keepalive tuning (silently absent) rather than killing every remote
        # call at client construction — same guard shape as the openai
        # Default-client getattr fallback below.
        kwargs.pop("socket_options", None)
        return httpx.HTTPTransport(**kwargs)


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

# A shutdown wakes a read blocked on its socket on macOS and Linux. On Windows it does not wake a pending ``select`` (a
# socket with a timeout): there a cut send's read checks its cut between slices (``_RecordedStream.read``). Tests take
# that path on any platform: ``_WINDOWS_CUT`` set, and a shutdown that sends its FIN but wakes no read, as there
# (``_SHUT_HOW = socket.SHUT_WR``).
_WINDOWS_CUT = sys.platform == "win32"
_SHUT_HOW = socket.SHUT_RDWR
_READ_SLICE_SEC = 0.05  # a transport poll, the step the queue itself polls at (``model_concurrency._POLL_SEC``)


class SendCut:
    """The connections one physical send opened, shut from another thread when that send must stop.

    A model on this computer (the built-in server, llama.cpp, Ollama) computes for the connection that asked and
    stops at its next batch when that connection closes (llama.cpp and Ollama by themselves, the built-in server
    through ``local_model_server.install_abandoned_request_stop``). A send blocked in its client cannot be stopped through
    that client from another thread, and closing the client does not reliably reach a request already in flight;
    a socket shut down (``SHUT_RDWR``) wakes the read blocked on it on macOS and Linux, and on Windows the shut send's
    read sees the cut within a slice (``_WINDOWS_CUT``). ``cut`` shuts every connection recorded so far and every one
    recorded after it: a cut that comes before the connection opens stops it there."""

    def __init__(self):
        self._lock = threading.Lock()
        self._sockets: list = []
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

    def cut(self) -> None:
        with self._lock:
            if self.cut_at is None:
                self.cut_at = time.monotonic()
            sockets, self._sockets = self._sockets, []
            for sock in sockets:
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


@contextlib.contextmanager
def send_cut_scope(cut: Optional[SendCut]):
    """Bind ``cut`` to the sends made in this context: a ``cuttable_transport`` records their sockets in it."""
    token = _SEND_CUT.set(cut)
    try:
        yield cut
    finally:
        _SEND_CUT.reset(token)


# How far one physical attempt got, kept in its ledger row (docs/USAGE_STORE.md §3 "Send facts"). A key that is absent
# was not observed. Nothing here may hold a URL, a host, a header, a body or an error's words.
_SEND_FACTS: contextvars.ContextVar = contextvars.ContextVar("ouroboros_send_facts", default=None)
_REQUEST_FACTS = ("request_written", "response_started", "network_error")


@contextlib.contextmanager
def send_facts_scope(facts: Dict[str, Any]):
    """Bind ``facts`` to the sends made in this context and in the copies a sender's thread takes of it."""
    token = _SEND_FACTS.set(facts)
    try:
        yield
    finally:
        _SEND_FACTS.reset(token)


def note_send_fact(key: str, value: Any) -> None:
    """Record one fact of the attempt whose send runs here; nothing outside an attempt."""
    if (facts := _SEND_FACTS.get()) is not None:
        facts[key] = value


def send_trace() -> Dict[str, Any]:
    """The httpx ``extensions`` of one model request: httpcore reports its progress into the bound attempt's facts.

    They describe the attempt's last HTTP request, so a new one (a redirect) starts them over. httpcore suppresses
    a write that failed and goes on to read, so that write's code is kept here or lost. A proxy's ``CONNECT`` runs
    through the same trace and is not the model request."""
    facts = _SEND_FACTS.get()
    if facts is None:
        return {}
    for key in _REQUEST_FACTS:
        facts.pop(key, None)
    tunnel = False

    def trace(name: str, info: Dict[str, Any]) -> None:
        nonlocal tunnel
        with contextlib.suppress(Exception):  # an observation never ends a send
            event = name.partition(".")[2]
            if event == "send_request_headers.started":
                tunnel = info["request"].method == b"CONNECT"
                if not tunnel:
                    facts.update(request_written=False, response_started=False)
            elif tunnel:
                return
            elif event == "send_request_body.complete":
                facts["request_written"] = True
            elif event == "receive_response_headers.complete":
                facts["response_started"] = True
            elif event in ("send_request_headers.failed", "send_request_body.failed"):
                note_network_error(facts, info["exception"])

    return {"trace": trace}


def answer_hook(*, follows_redirects: bool) -> Dict[str, Any]:
    """One request's ``hooks`` for ``requests``: called at its headers, before any body. A followed redirect is no answer."""
    def answered(response, **_kwargs):
        if not (follows_redirects and response.is_redirect):
            note_send_fact("response_started", True)
    return {"response": answered}


def _trace_request(request: Any) -> None:
    request.extensions = {**request.extensions, **send_trace()}


def observe_sends(client: Any) -> Any:
    """``client`` (an openai or anthropic SDK client), its requests traced while an attempt's facts are bound. The hook
    sits on its http client, so it reaches the SDK's own default one, proxy mounts and ``with_options`` copies too."""
    hooks = getattr(getattr(client, "_client", None), "event_hooks", None)
    if isinstance(hooks, dict) and isinstance(before := hooks.get("request"), list):
        before.append(_trace_request)
    return client


def _error_symbol(error: BaseException) -> str:
    """The symbolic code of an error of the TLS library, the name lookup or a socket; "" when it has none."""
    import errno
    import ssl

    number = getattr(error, "errno", None)
    if isinstance(error, ssl.SSLError):  # its errno, like gaierror's, is no errno of the system
        reason = str(getattr(error, "reason", None) or "")
        if re.fullmatch(r"[A-Z][A-Z0-9_]{1,79}", reason):
            return reason
        return next((code.name for code in ssl.SSLErrorNumber if code == number), "")
    if isinstance(error, socket.gaierror):
        return next((name for name in sorted(dir(socket), reverse=True)
                     if name.startswith("EAI_") and getattr(socket, name) == number), "")
    if isinstance(error, OSError) and type(number) is int:
        return re.sub("^WSAE", "E", errno.errorcode.get(number, ""))  # Windows names its socket errors WSAE…
    return ""


def network_error_code(error: Any) -> str:
    """The symbolic code (``ECONNRESET``, ``EAI_NONAME``, ``CERTIFICATE_VERIFY_FAILED``) under a failed send, or "".

    Follows ``__cause__`` and the errors that requests and urllib3 nest in ``args`` or ``reason``; never
    ``__context__``, which can link another send. Only an error under an HTTP library's own counts: a file or a lock
    that failed here is no network error. A timeout the library measured itself has no code."""
    import httpcore
    import httpx
    import requests
    import urllib3

    libraries = (httpx.TransportError, httpcore.NetworkError, httpcore.TimeoutException, httpcore.ProtocolError,
                 httpcore.ProxyError, requests.RequestException, urllib3.exceptions.HTTPError)
    pending, seen = [(error, False)], set()
    while pending:
        current, sent = pending.pop(0)
        if not isinstance(current, BaseException) or id(current) in seen:
            continue
        seen.add(id(current))
        sent = sent or isinstance(current, libraries)
        if sent and (code := _error_symbol(current)):
            return code
        pending += [(nested, sent) for nested in (current.__cause__, getattr(current, "reason", None), *current.args)]
    return ""


def note_network_error(facts: Optional[Dict[str, Any]], error: Any) -> None:
    """Keep the first code of an attempt's request: its failed write's, else that of the error that ended it."""
    with contextlib.suppress(Exception):
        if facts is not None and (code := network_error_code(error)):
            facts.setdefault("network_error", code)


def note_dropped_error(error: Any) -> None:
    """``note_network_error`` of the attempt whose send runs here, for a sender whose own error drops this cause."""
    note_network_error(_SEND_FACTS.get(), error)


def _record_stream(stream: Any) -> Any:
    """Record ``stream``'s socket in the bound cut and hand it on as a ``_RecordedStream``: its TLS upgrade records the
    upgraded stream's socket too. With no cut bound the stream passes as it is."""
    cut = _SEND_CUT.get()
    if cut is None:
        return stream
    sock = stream.get_extra_info("socket")
    if sock is not None:
        cut.record(sock)
    return _RecordedStream(stream, cut)


class _RecordedStream:
    """A connection's stream and the cut bound where it opened. Its TLS upgrade (``start_tls``) records the socket the
    upgraded stream reads: TLS moves the descriptor into a new socket object (``ssl.SSLContext.wrap_socket``), so the
    one recorded where the connection opened no longer shuts it. All else is the stream's own."""

    def __init__(self, inner: Any, cut: SendCut):
        self._inner, self._cut = inner, cut

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)

    def start_tls(self, *args: Any, **kwargs: Any) -> Any:
        return _record_stream(self._inner.start_tls(*args, **kwargs))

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


class _RecordingBackend:
    """The pool's own network backend, recording each connection's socket where it opens."""

    def __init__(self, inner: Any):
        self._inner = inner

    def connect_tcp(self, *args: Any, **kwargs: Any) -> Any:
        return _record_stream(self._inner.connect_tcp(*args, **kwargs))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def cuttable_transport(*, extra_ca: bool = True):
    """The HTTPTransport of a client that talks to a model on this computer: every request on a fresh connection (a
    pooled one would carry no record; a loopback handshake costs nothing beside a model call), each connection's
    socket recorded in the ``SendCut`` bound where it opens (``send_cut_scope``) and again where TLS upgrades it
    (``_RecordedStream``). The backend sits on httpx's private pool (httpx 0.28, httpcore 1.0:
    ``_pool._network_backend``); a transport without it is the plain one and its sends cannot be cut, which
    ``tests/test_model_concurrency.py`` pins."""
    import httpx

    transport = remote_httpx_transport(limits=httpx.Limits(max_keepalive_connections=0), extra_ca=extra_ca)
    pool = getattr(transport, "_pool", None)
    inner = getattr(pool, "_network_backend", None)
    if inner is not None:
        pool._network_backend = _RecordingBackend(inner)
    return transport


def local_http_client(*, follow_redirects: bool = True, extra_ca: bool = True):
    """The openai SDK's DefaultHttpxClient on a ``cuttable_transport``, for a route to the person's own model
    (the built-in server, ``llm_openai_compatible.local_server_route``); None for an SDK without that class, whose
    default client then serves uncut. ``follow_redirects=False`` is held by the client itself (openai<2 has no
    per-request redirect option); ``extra_ca`` says whether the owner's bundle joins the transport's trust
    (``remote_httpx_transport``). With an explicit transport httpx mounts no environment proxy."""
    import openai

    cls = getattr(openai, "DefaultHttpxClient", None)
    if cls is None:
        return None
    try:
        return cls(transport=cuttable_transport(extra_ca=extra_ca),
                   **({} if follow_redirects else {"follow_redirects": False}))
    except TypeError:  # an SDK generation whose Default client rejects a transport: its default construction
        return None


def reaches_directly(target: Mapping[str, Any]) -> bool:
    """Whether a send from this process, or a read about its server, reaches ``target`` through no proxy, whoever asks:
    at a loopback address; where no proxy is configured (``env_proxies_configured``) or none for the address's scheme;
    and at an exception, ``NO_PROXY``'s (a network such as 10.0.0.0/8 too) or the system's own list, neither of which
    httpx itself reads whole.
    Only such a client of the person's own server records its connections, so only there can a send be
    cut, and only there does a blank limit queue it (``model_concurrency``)."""
    url = target.get("base_url")
    if is_loopback_base_url(url) or not env_proxies_configured():
        return True
    if not url:
        return False
    from httpx import URL
    from requests.utils import should_bypass_proxies

    address, proxies = URL(str(url)), configured_proxies()
    return (not (proxies.get(address.scheme) or proxies.get("all")) or should_bypass_proxies(str(url), None)
            or bool(urllib.request.proxy_bypass(address.netloc.decode("ascii"))))


def way_out(target: Mapping[str, Any]) -> tuple:
    """The way a send to ``target`` takes now, as part of a kept client's identity: a client keeps the way it was built
    for, while a person switches the system's proxy on and off under a living process."""
    return () if reaches_directly(target) else tuple(sorted(configured_proxies().items()))


def through_proxy(route: Any, use_local: bool = False) -> str:
    """The words that name the proxy a request to ``route`` (a target, or a model's id) takes, for one that did not get
    through; "" for a direct one and for the built-in model (``use_local``). Host and port alone: the rest of a proxy's
    address may be a password. A direct one whose way is a lone ``NO_PROXY`` hiding this computer's proxy (defect 6 of
    #6668) says so instead, and the fact is warned once."""
    from ouroboros.llm_routing import resolve_target

    try:
        target = resolve_target(route) if isinstance(route, str) else route
        url, proxies = str(target.get("base_url") or ""), configured_proxies()
        if use_local:
            return ""
        if not url or reaches_directly(target):
            return _lone_no_proxy_words(target)
        proxy = proxies.get(url.partition(":")[0].lower()) or proxies["all"]
    except Exception:  # a connection or a proxy gone meanwhile: these words never end the wait they stand in
        return ""
    return f" through the proxy {proxy.rpartition('@')[2].rpartition('://')[2].partition('/')[0]} set on this computer"


def sdk_http_client(target: Mapping[str, Any], *, follow_redirects: bool = True):
    """The http client of ``target``'s openai SDK client: for a route to the person's own model
    (``llm_openai_compatible.local_server_route``) this process reaches directly (``reaches_directly``) one whose sends
    can be cut (``local_http_client``); for any other route ``keepalive_http_client``. None: the SDK's default client
    serves."""
    from ouroboros.llm_openai_compatible import local_server_route

    if local_server_route(target) and reaches_directly(target):
        return local_http_client(follow_redirects=follow_redirects)
    return keepalive_http_client(follow_redirects=follow_redirects, target=target)


def configured_proxies() -> Dict[str, str]:
    """Every proxy httpx would honor, by scheme, as it is set now. A child forked on macOS reads the environment alone:
    asking the system kills it (``utils.transport_no_proxy``, the spawner's word).

    Mirrors httpx (``get_environment_proxies`` builds its mounts from
    ``urllib.request.getproxies()``): that includes not only the
    HTTP(S)_PROXY/ALL_PROXY env vars but also macOS SystemConfiguration and
    the Windows registry, so a system-proxy install (no env vars; a typical
    GUI-launched macOS app) is detected too. httpx honors those proxies only
    when no explicit transport is passed, so attaching the keepalive
    transport there would silently break the install's only working egress.
    A lone ``no``/NO_PROXY entry does not count.
    """
    from ouroboros.utils import transport_no_proxy

    proxies = (urllib.request.getproxies_environment if transport_no_proxy() else urllib.request.getproxies)()
    found = {scheme: url for scheme, url in proxies.items() if scheme in ("http", "https", "all")}
    if not found:
        warn_lone_no_proxy_once()  # defect 6 of #6668: a lone NO_PROXY hides the computer's proxy; the order stays
    return found


def env_proxies_configured() -> bool:
    """Whether any proxy is configured (``configured_proxies``)."""
    return bool(configured_proxies())


_lone_no_proxy_warned = False


def _system_proxy_platform() -> bool:
    """Whether Python reads this computer's own proxy settings — macOS SystemConfiguration, the Windows registry —
    where the environment names none. There any proxy variable in the environment, ``NO_PROXY`` alone included, makes
    ``getproxies`` answer with the environment only, hiding the system's proxy (``loopback_http``'s trap)."""
    return sys.platform == "darwin" or os.name == "nt"


def lone_no_proxy() -> bool:
    """Whether ``NO_PROXY`` is set alone — the only proxy variable with a value — on a computer whose Python reads a
    system proxy (``_system_proxy_platform``): then Python reads the environment only and this computer's proxy stays
    hidden, so model calls leave directly. The order of reading (environment first, system after) stays; only the fact
    is named."""
    if not _system_proxy_platform():
        return False
    env = {name.lower(): value for name, value in os.environ.items()}
    return bool(env.get("no_proxy")) and not any(env.get(name) for name in ("http_proxy", "https_proxy", "all_proxy"))


def warn_lone_no_proxy_once() -> None:
    """The once-per-process warning of a lone ``NO_PROXY`` hiding this computer's proxy (defect 6 of #6668): behind a
    proxy-only network nothing then works, and elsewhere the calls leave by another way than expected."""
    global _lone_no_proxy_warned
    if _lone_no_proxy_warned or not lone_no_proxy():
        return
    _lone_no_proxy_warned = True
    log.warning("NO_PROXY is set with no proxy beside it: on this computer Python reads the environment alone then, "
                "so the system's proxy settings stay hidden and model calls may leave directly.")


def _lone_no_proxy_words(target: Mapping[str, Any]) -> str:
    """What the message of a failed connection adds when the call left directly although a lone ``NO_PROXY`` hides this
    computer's proxy (defect 6 of #6668): "" unless the trap stands for this very target — and the warning goes out
    once."""
    url = str(target.get("base_url") or "")
    if not url or is_loopback_base_url(url) or not lone_no_proxy():
        return ""
    from urllib.parse import urlsplit

    if urllib.request.proxy_bypass(urlsplit(url).hostname or ""):  # among NO_PROXY's own exceptions: direct by design
        return ""
    warn_lone_no_proxy_once()
    return (" although NO_PROXY is set alone: on this computer Python reads the environment only, so its proxy "
            "settings stay hidden and the call left without them")


def redirect_free_sdk_client() -> bool:
    """Whether this openai SDK has the Default client class that ``keepalive_http_client`` and ``local_http_client``
    build to refuse redirects; without it the SDK's own client serves, which follows one."""
    import openai

    return getattr(openai, "DefaultHttpxClient", None) is not None


def keepalive_http_client(*, follow_redirects: bool = True, target: Any = None):
    """openai DefaultHttpxClient on the keepalive transport (or proxy-preserving default), or None.

    ``target`` is what it sends to; one reached directly (``reaches_directly``) takes that transport on any install.
    Proxy-routed installs omit an explicit ``transport`` so httpx env-proxy mounts survive (disclosed residual:
    no TCP-keepalive tuning there), while still passing ``verify_kwargs()`` so both default roots and merged
    extra-CA bundles share the process-scoped ``ssl.SSLContext``. ``follow_redirects=False`` is held by the
    client itself (openai<2 has no per-request redirect option).
    """
    proxied = not reaches_directly(target or {})
    import openai

    cls = getattr(openai, "DefaultHttpxClient", None)
    if cls is None:
        return None  # keep SDK default construction rather than fail over optional pool tuning
    # Only the no-explicit-transport case keeps env proxy mounts; both paths share the trust SSLContext.
    kwargs: Dict[str, Any] = (
        verify_kwargs() if proxied
        else {"transport": remote_httpx_transport(limits=_sdk_pool_limits())}
    )
    if not follow_redirects:
        kwargs["follow_redirects"] = False
    try:
        return cls(**kwargs)
    except TypeError:
        return None  # an SDK that no longer accepts tuning also keeps its own construction


_keyless_client_classes: Dict[Any, Any] = {}
_queried_client_classes: Dict[Any, Any] = {}


def _query_path_base(url):
    path, mark, query = url.raw_path.partition(b"?")
    return url if path.endswith(b"/") else url.copy_with(raw_path=path + b"/" + mark + query)


def _queried_client_class(base):
    """Append the operation before the base query, not inside it as the stock SDK does. Query order, repeats
    and escapes travel unchanged (also through ``copy()``/``with_options()``); the SDK would merge extra or
    default query params by name, but these routes set neither."""
    queried = _queried_client_classes.get(base)
    if queried is None:
        class Queried(base):
            _enforce_trailing_slash = staticmethod(_query_path_base)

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
    """Only private compatible base URLs keep the query their metadata read uses (``llm_ollama._url``)."""
    from ouroboros.server_window import private_host

    base_url = str(target.get("base_url") or "").strip()
    return bool(target.get("provider") == "openai-compatible" and "?" in base_url.partition("#")[0]
                and private_host(base_url))


def slot_base_url(target: Dict[str, Any], base: str) -> str:
    """Serialize the capacity address as the HTTP transport does; permission identities are separate."""
    import httpx
    try:
        url = httpx.URL(base)
        native = (target.get("ollama_record") or {}).get("protocol") == "ollama"
        if not native and _keeps_query_after_path(target):
            url = _query_path_base(url) if url.query else url.copy_with(query=None)
        elif not native and target.get("provider") != "anthropic":
            # Stock OpenAI and GigaChat's HTTPX client append to the entire raw path, query included.
            if not url.raw_path.endswith(b"/"):
                url = url.copy_with(raw_path=url.raw_path + b"/")
        # An authority with an empty path also sends a slash, even before a query.
        return str(url.copy_with(raw_path=url.raw_path))
    except (httpx.InvalidURL, ValueError):
        return base  # parsing failure stays with the sender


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


def openai_client_class(target: Dict[str, Any]):
    """The SDK client for ``target``. Missing required address/key refuses before SDK defaults. Only a compatible
    route explicitly saved without auth gets the keyless class, and a key always wins. That class waives openai 2.x's
    blank-key construction check and explicitly omits ``Authorization`` on every request, including credentials
    from the environment and default headers, with no placeholder. The private query form composes with it.
    """
    import openai

    from ouroboros.credential_refusal import require_endpoint, require_key

    require_endpoint(target)  # a compatible route without its address never reaches the SDK's default host
    require_key(target)
    client = openai.OpenAI
    if _keyless(target):
        keyless = _keyless_client_classes.get(client)
        if keyless is None:
            keyless = _keyless_client_classes[client] = _keyless_client_class(client)
        client = keyless
    elif profiled_client(target):
        client = _profiled_client_class(client)
    return _queried_client_class(client) if _keeps_query_after_path(target) else client


def _keyless(target: Dict[str, Any]) -> bool:
    return bool(target.get("keyless")) and not str(target.get("api_key") or "").strip()


def profiled_client(target: Dict[str, Any]) -> bool:
    """Whether ``target``'s client is the profiled one, which drops the SDK's environment (``_profiled_client_class``):
    a compatible row's ``profile``, AI/ML API or direct Z.ai, the one predicate client construction and
    ``sdk_environment_identity`` share; a keyless target is never it."""
    profiled = target.get("provider") in {"aimlapi", "zai"} or (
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


def openai_sdk_account(target: Mapping | None = None) -> Dict[str, str]:
    """Last custom header wins, even blank. Only routed headers can override a target's frozen SDK pair."""
    if target is None:
        account = {field: os.environ[name] for field, name in _SDK_ACCOUNT_ENV.items() if name in os.environ}
        headers = _sdk_header_lines()
    else:
        account = dict(target.get("sdk_account") or {})
        headers = (target.get("default_headers") or {}).items()
    for name, value in headers:
        if field := _SDK_ACCOUNT_HEADERS.get(name.lower()):
            account[field] = value
    return account


def _bound_sdk_header(name: str, direct: bool) -> bool:
    """The selected key owns Authorization. Direct OpenAI also fixes all credential and account headers."""
    from ouroboros.utils import is_credential_header_name

    return name.lower() == "authorization" or (direct and (
        name.lower() in _SDK_ACCOUNT_HEADERS or is_credential_header_name(name)))


def sdk_environment_identity(target: Dict[str, Any]) -> list:
    """Environment variables whose extra headers might change the tenant of an original (``vision_media``).
    Exclude headers the route supplies, those the client binds or omits, and the profiled client's whole environment."""
    if profiled_client(target):
        return []  # its client drops the SDK's environment (``_profiled_client_class``)
    direct, routed = target.get("sdk_account") is not None, target.get("default_headers") or {}
    added = [] if direct else [name for name in _SDK_ACCOUNT_ENV.values() if name in os.environ]
    for name, _value in _sdk_header_lines():
        if name and name not in routed and not _bound_sdk_header(name, direct):
            added.append("OPENAI_CUSTOM_HEADERS")
    return list(dict.fromkeys(added))


def bind_openai_headers(client: Any, target: Mapping):
    """The SDK rereads its environment at construction and on with_options. An ambient Authorization
    replaces the selected key or, under another spelling, sends both. Keep unrelated headers."""
    direct = target.get("sdk_account") is not None
    if direct:
        account = openai_sdk_account(target)
        client.organization, client.project = account.get("organization"), account.get("project")
    headers = getattr(client, "_custom_headers", None)
    if isinstance(headers, Mapping) and not _keyless(target):
        client._custom_headers = {k: v for k, v in headers.items() if not _bound_sdk_header(k, direct)}
    return client


def new_openai_client(target: Dict[str, Any], **kwargs: Any):
    """Bind the SDK client to the selected key and direct OpenAI's frozen organization and project."""
    client = openai_client_class(target)(**(target.get("sdk_account") or {}), **kwargs)
    return observe_sends(bind_openai_headers(client, target))


def _keyless_client_class(base):
    import inspect

    from openai import Omit

    # openai<2 has no construction check to waive: it already accepts a blank key.
    waiver = ({"_enforce_credentials": False}
              if "_enforce_credentials" in inspect.signature(base.__init__).parameters else {})

    class Keyless(base):
        def __init__(self, **kwargs):  # ``copy()``/``with_options()`` rebuild through here too
            super().__init__(**{**kwargs, "api_key": "", **waiver})

        def _build_headers(self, options, *, retries_taken=0):
            headers = super()._build_headers(options, retries_taken=retries_taken)
            # SDK dictionaries merge case-sensitively; the final Headers object does not.
            # Strip every spelling, including defaults or per-request overrides.
            headers.pop("Authorization", None)
            return headers

        def _prepare_options(self, options):
            options = super()._prepare_options(options)
            headers = options.headers if isinstance(options.headers, Mapping) else {}
            options.headers = {**headers, "Authorization": Omit()}
            return options

    Keyless.__name__ = Keyless.__qualname__ = f"Keyless{base.__name__}"
    return Keyless


def _one_shot_model_transport(target: Mapping[str, Any]) -> dict[str, Any]:
    """Keep direct local sends cancellable; leave proxy mounts to httpx for a proxied send."""
    from ouroboros.llm_openai_compatible import local_server_route

    if not reaches_directly(target):
        return {"trust_env": True, **verify_kwargs()}  # an explicit transport would disable httpx's proxy mounts
    build = cuttable_transport if local_server_route(target) else remote_httpx_transport
    return {"trust_env": False, "mounts": {}, "transport": build()}


def model_read_client_options(target: Mapping[str, Any]) -> dict[str, Any]:
    """A read about ``target``'s server: a send's way there and the certificates it trusts."""
    return {"trust_env": not reaches_directly(target), "verify": trust_ssl_context()}


def model_read_get(url: str, **request: Any) -> Any:
    """Read model metadata at ``url`` (``model_read_client_options``)."""
    import httpx

    return httpx.get(url, **request, **model_read_client_options({"base_url": url}))


def make_no_proxy_client(target: Dict[str, Any], timeout: Any) -> Tuple[Any, Any]:
    """An OpenAI client of one call, closed by its caller after it, on the way ``reaches_directly`` names; a direct one
    sends to the person's own model on a ``cuttable_transport``. Every send of a child forked on macOS takes this
    client (``utils.transport_no_proxy``).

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


def web_search_openai_client(
    *, api_key: str, base_url: Optional[str], timeout: Optional[float] = None,
    default_headers: Optional[Dict[str, str]] = None, follow_redirects: bool = True,
    sdk_account: Optional[Dict[str, str]] = None,
):
    """Web-search OpenAI client (Q16 coverage) on the keepalive transport.

    ``follow_redirects=False`` (DeepSeek Search) fails closed on an SDK without a usable Default client."""
    kwargs: Dict[str, Any] = {"api_key": api_key, "max_retries": 0}
    if base_url:
        kwargs["base_url"] = base_url
    if timeout is not None:
        kwargs["timeout"] = float(timeout)
    if default_headers:
        kwargs["default_headers"] = dict(default_headers)
    http_client = keepalive_http_client(follow_redirects=follow_redirects, target={"base_url": base_url})
    if http_client is None and not follow_redirects:
        raise RuntimeError("this openai SDK cannot build a web search client that refuses redirects")
    if http_client is not None:
        kwargs["http_client"] = http_client
    target = {"api_key": api_key, "sdk_account": sdk_account, "default_headers": default_headers}
    return new_openai_client(target, **kwargs)
