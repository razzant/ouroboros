"""Starlette 1.6.0, kept for Python 3.10, with two published upstream fixes applied in place.

Starlette 1.11.1 fixes both advisories below but needs Python 3.11, so ``pyproject.toml`` keeps exactly
1.6.0 on Python 3.10. :func:`enable` gives that version the upstream behaviour and leaves any other version
untouched:

- GHSA-g2cf-gvmv-xqv6 (Kludex/starlette#3828, in 1.11.0): multipart field names, filenames and text values
  decode as UTF-8, falling back to latin-1, whatever charset the request names, so no codec the client
  chose is looked up or run.
- GHSA-r9ph-x68w-rx5r (Kludex/starlette#3830, in 1.11.1): terminate path and host patterns with
  ``\\Z`` to require a match through the end of the input.

:func:`enable` first applies ``multipart_backport``, python-multipart 0.0.32's own upstream fixes, when that
version is loaded, whatever the Starlette version. A route compiles its pattern when it is constructed, so each
process enables this before it builds an app: ``server.py``, the peer door, the Host Service and an extension's
route child. This module retires with the Python 3.10 pin.
"""

from __future__ import annotations

import functools
import re

_PATCHED_VERSION = "1.6.0"
_MULTIPART_VERSION = "0.0.32"  # multipart_backport binds this version's internals, so it is imported for it alone


def _utf8_or_latin1(src: bytes | bytearray, codec: str = "") -> str:
    """#3828's decoder; ``codec``, the charset the request named, is ignored as it is upstream."""
    try:
        return src.decode("utf-8")
    except UnicodeDecodeError:
        return src.decode("latin-1")


def enable() -> bool:
    """Apply both fixes when Starlette 1.6.0 is loaded; idempotent. True when they are in place."""
    import python_multipart

    if python_multipart.__version__ == _MULTIPART_VERSION:
        from ouroboros import multipart_backport

        multipart_backport.enable()
    import starlette

    if starlette.__version__ != _PATCHED_VERSION:
        return False
    from starlette import formparsers, routing

    formparsers._user_safe_decode = _utf8_or_latin1  # its three callers look the name up per call
    compile_path = routing.compile_path
    if not getattr(compile_path, "absolute_end", False):

        @functools.wraps(compile_path)
        def ends_absolutely(path: str):
            regex, path_format, convertors = compile_path(path)
            if regex.pattern.endswith("$"):  # 1.6.0 always appends this anchor last; #3830 appends \Z
                regex = re.compile(regex.pattern[:-1] + r"\Z", regex.flags)
            return regex, path_format, convertors

        ends_absolutely.absolute_end = True
        routing.compile_path = ends_absolutely  # Route, WebSocketRoute, Mount and Host call it by name
    return True
