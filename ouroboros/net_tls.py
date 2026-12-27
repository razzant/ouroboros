"""Process-shared ``ssl.SSLContext`` cache for first-party HTTP clients.

Creating a fresh ``httpx.Client`` / ``httpx.HTTPTransport`` without an explicit
``ssl.SSLContext`` re-parses ``certifi.where()`` (or ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``)
on every client construction. An ``ssl.SSLContext`` is read-only after construction, so
one cached context per trust root is safe to share across clients and threads.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, Optional, Tuple

_ssl_context_cache: Dict[Any, Any] = {}
_ssl_context_lock = threading.Lock()
_SSL_CONTEXT_CACHE_LIMIT = 16


def _after_fork_in_child() -> None:
    """Only the forking thread survives ``os.fork()``: replace a potentially-held lock
    and drop any mid-update cache entries in the child while keeping the dict object."""
    global _ssl_context_lock
    _ssl_context_lock = threading.Lock()
    _ssl_context_cache.clear()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


def _env_file_identity(path: str) -> Any:
    try:
        info = os.stat(path)
    except OSError:
        return None
    return (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size)


def _cached_ssl_context(key: Tuple[Any, ...], build, *, cache: Optional[Dict[Any, Any]] = None) -> Any:
    store = _ssl_context_cache if cache is None else cache
    with _ssl_context_lock:
        context = store.get(key)
        if context is not None:
            return context
        context = build()
        if len(store) >= _SSL_CONTEXT_CACHE_LIMIT:
            store.pop(next(iter(store)), None)
        store[key] = context
        return context


def default_ssl_context(*, cache: Optional[Dict[Any, Any]] = None):
    """Process-shared default ``ssl.SSLContext`` matching httpx's default trust.

    Honors ``SSL_CERT_FILE`` (cached and rotated on path or file stat identity changes)
    and ``SSL_CERT_DIR`` (uncached fresh context so in-place PEM or symlink target
    rotations inside a hash directory take effect immediately on new clients; OpenSSL
    loads ``capath`` entries lazily on demand anyway), else loads ``certifi.where()``
    once per process so creating temporary httpx/SDK clients does not re-parse the CA
    store each time. Never reads ``OUROBOROS_EXTRA_CA_BUNDLE``.
    """
    import ssl

    if cafile := os.environ.get("SSL_CERT_FILE"):
        key = ("ssl_cert_file", cafile, _env_file_identity(cafile))
        return _cached_ssl_context(key, lambda: ssl.create_default_context(cafile=cafile), cache=cache)
    if capath := os.environ.get("SSL_CERT_DIR"):
        return ssl.create_default_context(capath=capath)
    import certifi

    cafile = certifi.where()
    return _cached_ssl_context(("default", cafile), lambda: ssl.create_default_context(cafile=cafile), cache=cache)


def ssl_context_for_bundle(bundle: str, *, cache: Optional[Dict[Any, Any]] = None):
    """One process-shared ``ssl.SSLContext`` per content-addressed merged bundle path."""
    import ssl

    return _cached_ssl_context(("bundle", bundle), lambda: ssl.create_default_context(cafile=bundle), cache=cache)
