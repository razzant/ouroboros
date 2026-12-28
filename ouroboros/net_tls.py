"""Process-shared ``ssl.SSLContext`` cache for first-party HTTP clients.

Creating a fresh ``httpx.Client`` / ``httpx.HTTPTransport`` without an explicit
``ssl.SSLContext`` re-parses ``certifi.where()`` (or ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``)
on every client construction. One cached context per trust root is safe to share across
clients and threads because nothing writes to it once it is handed out. httpcore names its
protocols on the context before every connection, and that write frees the list another
thread's handshake may be copying (python/cpython#141012), so they are set here, once.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, Iterable, Tuple

_ssl_context_cache: Dict[Any, Any] = {}
_ssl_context_lock = threading.Lock()
_SSL_CONTEXT_CACHE_LIMIT = 16
_ALPN_PROTOCOLS = ("http/1.1",)  # what httpcore asks for while no client here turns HTTP/2 on


def _after_fork_in_child() -> None:
    """Only the forking thread survives ``os.fork()``: replace a potentially-held lock
    and drop any mid-update cache entries in the child while keeping the dict object."""
    global _ssl_context_lock
    _ssl_context_lock = threading.Lock()
    _ssl_context_cache.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _file_identity(path: str) -> Any:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


def _keep_alpn_protocols(alpn_protocols: Iterable[str]) -> None:
    """``set_alpn_protocols`` of a context already handed out: the same list writes nothing, another is refused."""
    asked = tuple(alpn_protocols)
    if asked != _ALPN_PROTOCOLS:
        raise ValueError(f"a shared TLS context offers {_ALPN_PROTOCOLS} only, not {asked}")


def _verifying_context(**roots: str) -> Any:
    """httpx's own verifying context over ``roots``, complete before any other thread can hold it."""
    import ssl

    context = ssl.create_default_context(**roots)
    context.set_alpn_protocols(_ALPN_PROTOCOLS)
    context.set_alpn_protocols = _keep_alpn_protocols  # this instance only: the class stays Python's
    return context


def _cached_ssl_context(key: Tuple[Any, ...], cafile: str) -> Any:
    with _ssl_context_lock:
        context = _ssl_context_cache.get(key)
        if context is not None:
            return context
        context = _verifying_context(cafile=cafile)
        if len(_ssl_context_cache) >= _SSL_CONTEXT_CACHE_LIMIT:
            _ssl_context_cache.pop(next(iter(_ssl_context_cache)), None)
        _ssl_context_cache[key] = context
        return context


def default_ssl_roots() -> Tuple[Any, ...]:
    """Identity of httpx's default roots, also for clients that outlive a request."""
    if cafile := os.environ.get("SSL_CERT_FILE"):
        return ("ssl_cert_file", cafile, _file_identity(cafile))
    if capath := os.environ.get("SSL_CERT_DIR"):
        return ("ssl_cert_dir", capath)
    import certifi

    cafile = certifi.where()
    return ("default", cafile, _file_identity(cafile))


def default_ssl_context(roots: Tuple[Any, ...] | None = None):
    """Share file trust until replacement. Give each new client its own directory
    context so OpenSSL can load rotated PEM files and symlink targets lazily.
    """
    key = roots or default_ssl_roots()
    if key[0] == "ssl_cert_dir":
        return _verifying_context(capath=key[1])
    return _cached_ssl_context(key, key[1])


def ssl_context_for_bundle(bundle: str):
    """One process-shared ``ssl.SSLContext`` per content-addressed merged bundle path."""
    return _cached_ssl_context(("bundle", bundle), bundle)
