"""This computer's own addresses, and an ``urlopen`` that asks no proxy for them.

The standard opener looks a proxy up in the environment and the system for every address, 127.0.0.1 included: a healthy
server beside its launcher, command line or skill process stayed out of reach, or a proxy's own answer passed for it.
``open_url`` takes the same request and raises the same errors; every hop chooses its own way. ``NO_PROXY`` in the
environment would not do instead: child processes inherit it, and on macOS and Windows any proxy variable hides the
system's proxy settings from every other request.
"""
from __future__ import annotations

import functools
import ipaddress
import socket
import urllib.request
from typing import Any
from urllib.parse import urlsplit


def is_loopback_base_url(base_url: Any) -> bool:
    """True when the configured route targets this very host.

    A loopback OPENAI_COMPATIBLE_BASE_URL (the documented Ollama / LM Studio /
    vLLM setups) is a LOCAL server even though its provider name is not
    "local": its connect failure means that server is down, not that the
    network egress is — so such routes must never classify as a remote
    transport outage worth waiting out. Loopback is
    the whole class: ``localhost`` by name (one trailing dot tolerated, as the
    resolver does), every 127.0.0.0/8 address in every form ``inet_aton``
    accepts — the dotted quad, the ``127.1`` / ``127.0.1`` shorthands, decimal
    ``2130706433``, hex ``0x7f000001``, octal ``0177.0.0.1`` — ``::1`` and the
    IPv4-mapped IPv6 form; any other name stays remote.
    """
    text = str(base_url or "").strip()
    if not text:
        return False
    try:
        host = (urlsplit(text).hostname or "").lower()  # IPv6 brackets already stripped
    except ValueError:
        return False
    host = host.removesuffix(".")
    if host == "localhost":
        return True
    try:
        address = ipaddress.ip_address(host)  # exact dotted quad, IPv6, IPv4-mapped
    except ValueError:
        try:
            # The OS accepts every inet_aton spelling for a local server's URL; so must the class.
            address = ipaddress.IPv4Address(socket.inet_aton(host))
        except (OSError, ValueError):
            return False
    mapped = getattr(address, "ipv4_mapped", None)
    return bool(address.is_loopback or (mapped is not None and mapped.is_loopback))


class _DirectToThisComputer(urllib.request.ProxyHandler):
    def proxy_open(self, req, proxy, type):
        return None if is_loopback_base_url(f"//{req.host}") else super().proxy_open(req, proxy, type)


@functools.cache
def _opener() -> urllib.request.OpenerDirector:
    """One per process, as ``urlopen`` keeps its own: building one loads the TLS trust store."""
    return urllib.request.build_opener(_DirectToThisComputer())


def open_url(request: str | urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen``, except that this computer is reached directly. Any other address, a remote
    ``ouroboros --url`` or a redirect that leaves this computer, keeps the configured proxy."""
    return _opener().open(request, timeout=timeout)
