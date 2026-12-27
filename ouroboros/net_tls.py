"""Process-shared ``ssl.SSLContext`` cache for first-party HTTP clients.

Creating a fresh ``httpx.Client`` / ``httpx.HTTPTransport`` without an explicit
``ssl.SSLContext`` re-parses ``certifi.where()`` (or ``SSL_CERT_FILE`` / ``SSL_CERT_DIR``)
on every client construction. An ``ssl.SSLContext`` is read-only after construction, so
one cached context per trust root is safe to share across clients and threads.
"""
from __future__ import annotations

import os
import threading
from typing import Any, Dict, Tuple

_ssl_context_cache: Dict[Any, Any] = {}
_ssl_context_lock = threading.Lock()
_SSL_CONTEXT_CACHE_LIMIT = 16


def _env_path_identity(path: str, *, include_size: bool) -> Any:
    try:
        info = os.stat(path)
    except OSError:
        return None
    base = (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns)
    return (*base, info.st_size) if include_size else base


def _cached_ssl_context(key: Tuple[Any, ...], build) -> Any:
    with _ssl_context_lock:
        context = _ssl_context_cache.get(key)
        if context is not None:
            return context
    context = build()
    with _ssl_context_lock:
        existing = _ssl_context_cache.get(key)
        if existing is not None:
            return existing
        if len(_ssl_context_cache) >= _SSL_CONTEXT_CACHE_LIMIT:
            _ssl_context_cache.pop(next(iter(_ssl_context_cache)), None)
        _ssl_context_cache[key] = context
        return context


def default_ssl_context():
    """One process-shared default ``ssl.SSLContext`` matching httpx's default trust.

    Honors ``SSL_CERT_FILE`` and ``SSL_CERT_DIR`` (rotating when the env var or
    its target stat identity changes), else loads ``certifi.where()`` once per
    process so creating temporary httpx/SDK clients does not re-parse the CA
    store each time. Never reads ``OUROBOROS_EXTRA_CA_BUNDLE``.
    """
    import ssl

    if cafile := os.environ.get("SSL_CERT_FILE"):
        key = ("ssl_cert_file", cafile, _env_path_identity(cafile, include_size=True))
        return _cached_ssl_context(key, lambda: ssl.create_default_context(cafile=cafile))
    if capath := os.environ.get("SSL_CERT_DIR"):
        key = ("ssl_cert_dir", capath, _env_path_identity(capath, include_size=False))
        return _cached_ssl_context(key, lambda: ssl.create_default_context(capath=capath))
    import certifi

    cafile = certifi.where()
    return _cached_ssl_context(("default", cafile), lambda: ssl.create_default_context(cafile=cafile))


def ssl_context_for_bundle(bundle: str):
    """One process-shared ``ssl.SSLContext`` per content-addressed merged bundle path."""
    import ssl

    return _cached_ssl_context(("bundle", bundle), lambda: ssl.create_default_context(cafile=bundle))
