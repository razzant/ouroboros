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
import stat as _stat
import threading
from collections import deque
from typing import Any, Dict, Iterable, List, Tuple

_ssl_context_cache: Dict[Any, Any] = {}
_ssl_context_lock = threading.Lock()
_tls_build_state = threading.local()
_SSL_CONTEXT_CACHE_LIMIT = 16
_ALPN_PROTOCOLS = ("http/1.1",)  # what httpcore asks for while no client here turns HTTP/2 on


def _take_uncacheable() -> bool:
    flag = bool(getattr(_tls_build_state, "uncacheable", False))
    _tls_build_state.uncacheable = False
    return flag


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


def _lstat_identity(path: str) -> Tuple[Any, bool, bool]:
    try:
        info = os.lstat(path)
    except OSError:
        return None, False, False
    return (
        (info.st_dev, info.st_ino, info.st_ctime_ns, info.st_mtime_ns, info.st_size),
        _stat.S_ISLNK(info.st_mode),
        _stat.S_ISDIR(info.st_mode),
    )


def _split_anchored(raw: str) -> Tuple[str, List[str]]:
    drive, rest = os.path.splitdrive(raw)
    if os.altsep:
        rest = rest.replace(os.altsep, os.sep)
    if rest.startswith(os.sep):
        return (drive + os.sep), [part for part in rest.split(os.sep) if part and part != "."]
    cwd = os.getcwd() if not drive else os.path.abspath(drive + ".")
    cdrive, crest = os.path.splitdrive(cwd)
    if os.altsep:
        crest = crest.replace(os.altsep, os.sep)
    parts = [part for part in crest.split(os.sep) if part and part != "."]
    parts.extend(part for part in rest.split(os.sep) if part and part != ".")
    return (cdrive + os.sep), parts


def _paths_walk_identities(paths: Iterable[str]) -> Tuple[Tuple[str, Any, bool], ...]:
    """Snapshot ``lstat`` identities along every traversed directory and symlink component for ``paths``."""
    seen: Dict[str, Tuple[Any, bool, bool]] = {}

    def _lstat(node: str) -> Tuple[Any, bool, bool]:
        cached = seen.get(node)
        if cached is not None:
            return cached
        entry = _lstat_identity(node)
        seen[node] = entry
        return entry

    for path in paths:
        anchor, parts = _split_anchored(path)
        _lstat(anchor)
        cur = anchor
        queue = deque(parts)
        hops = 0
        while queue:
            part = queue.popleft()
            if part == "..":
                if cur != anchor:
                    cur = os.path.dirname(cur) or anchor
                continue
            nxt = cur + part if cur.endswith(os.sep) else os.path.join(cur, part)
            _, is_link, _ = _lstat(nxt)
            if is_link and hops < 40:
                hops += 1
                try:
                    target = os.readlink(nxt)
                except OSError:
                    seen[nxt] = (None, False, False)
                    break
                tdrive, trest = os.path.splitdrive(target)
                if os.altsep:
                    trest = trest.replace(os.altsep, os.sep)
                if trest.startswith(os.sep):
                    cur = tdrive + os.sep
                    _lstat(cur)
                tparts = [p for p in trest.split(os.sep) if p and p != "."]
                queue.extendleft(reversed(tparts))
            else:
                cur = nxt
        if path != anchor and (path.endswith(os.sep) or (os.altsep and path.endswith(os.altsep))):
            seen[path] = (_file_identity(path), False, False)
    return tuple((k, v[0], v[2]) for k, v in seen.items())


def _walk_identities_changed(
    before: Tuple[Tuple[str, Any, bool], ...],
    after: Tuple[Tuple[str, Any, bool], ...],
) -> bool:
    """Detect symlink, file or directory replacement/rename while allowing unrelated directory entry edits."""
    if len(before) != len(after):
        return True
    for (node_a, ident_a, is_dir_a), (node_b, ident_b, is_dir_b) in zip(before, after):
        if node_a != node_b or is_dir_a != is_dir_b:
            return True
        if ident_a == ident_b:
            continue
        if not is_dir_a or ident_a is None or ident_b is None or ident_a[:2] != ident_b[:2]:
            return True
        # Renaming a directory aside/back updates ctime without changing mtime; creating/unlinking a sibling
        # in an unmoved parent directory advances mtime alongside ctime (POSIX sets ctime == mtime; Windows NTFS
        # st_ctime_ns is creation time, so sibling edits preserve ctime while a pure directory rename-restore is not
        # distinguishable by directory timestamps alone).
        if os.name == "nt":
            if ident_b[2] != ident_a[2] or ident_b[3] == ident_a[3]:
                return True
        elif ident_b[3] == ident_a[3] or ident_b[2] != ident_b[3]:
            return True
    return False


def _keep_alpn_protocols(alpn_protocols: Iterable[str]) -> None:
    """``set_alpn_protocols`` of a context already handed out: the same list writes nothing, another is refused."""
    asked = tuple(alpn_protocols)
    if asked != _ALPN_PROTOCOLS:
        raise ValueError(f"a shared TLS context offers {_ALPN_PROTOCOLS} only, not {asked}")


def freeze_http11_alpn(context: Any) -> Any:
    """Set HTTP/1.1 ALPN once so concurrent httpcore handshakes never rewrite ``set_alpn_protocols``."""
    import ssl

    if isinstance(context, ssl.SSLContext) and getattr(context, "set_alpn_protocols", None) is not _keep_alpn_protocols:
        context.set_alpn_protocols(_ALPN_PROTOCOLS)
        context.set_alpn_protocols = _keep_alpn_protocols  # this instance only: the class stays Python's
    return context


def _verifying_context(**roots: str) -> Any:
    """httpx's own verifying context over ``roots``, complete before any other thread can hold it."""
    import ssl

    return freeze_http11_alpn(ssl.create_default_context(**roots))


def _cached_ssl_context(key: Tuple[Any, ...], cafile: str, *, check_roots: bool = False) -> Any:
    with _ssl_context_lock:
        context = _ssl_context_cache.get(key)
        if context is not None:
            return context
        expected_ident = key[2] if check_roots and len(key) > 2 else None
        resolved = os.path.realpath(cafile) if expected_ident is not None else cafile
        resolved_ident = _file_identity(resolved) if expected_ident is not None else None
        resolved_walk = _paths_walk_identities((resolved,)) if expected_ident is not None else ()
        context = _verifying_context(cafile=resolved)
        if check_roots and (
            expected_ident is None
            or (
                resolved_ident != expected_ident
                or _file_identity(resolved) != resolved_ident
                or _walk_identities_changed(resolved_walk, _paths_walk_identities((resolved,)))
            )
            or default_ssl_roots() != key
        ):
            _tls_build_state.uncacheable = True
            return context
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
    return _cached_ssl_context(key, key[1], check_roots=True)


def ssl_context_for_bundle(bundle: str):
    """One process-shared ``ssl.SSLContext`` per content-addressed merged bundle path."""
    return _cached_ssl_context(("bundle", bundle), bundle)
