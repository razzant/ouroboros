"""This computer's own addresses, an ``urlopen`` that asks no proxy for them, and a SOCKS proxy every client can use.

The standard opener looks a proxy up in the environment and the system for every address, 127.0.0.1 included: a healthy
server beside its launcher, command line or skill process stayed out of reach, or a proxy's own answer passed for it.
``open_url`` takes the same request and raises the same errors; after a redirect the new address is judged again.
``NO_PROXY`` in the environment would not do instead: child processes inherit it, and on macOS and Windows any proxy
variable hides the system's proxy settings from every other request.
"""
from __future__ import annotations

import functools
import ipaddress
import os
import re
import socket
import urllib.request
from typing import Any
from urllib.parse import urlsplit


def _read_socks_as_socks5(module: Any) -> None:
    """A SOCKS proxy set with no version is used as SOCKS5. Python writes ``socks4://`` for one in Windows' settings,
    GNOME's terminal sets ``ALL_PROXY=socks://…``, and httpx, which asks Python for the proxies in every client it
    builds, ours and a library's, knows neither and fails right there. The programs behind such a setting speak SOCKS5;
    the names are looked up by them. In the environment the address itself is corrected, for the programs this process
    starts too; one that names its version is the person's own word and stays."""
    for name, url in list(os.environ.items()):
        if name.lower() in ("all_proxy", "http_proxy", "https_proxy") and url.lower().startswith("socks://"):
            os.environ[name] = "socks5h" + url[len("socks"):]
    read = getattr(module, "getproxies_registry", None)  # Windows alone; asked anew for every client
    if read is not None:
        module.getproxies_registry = lambda: {
            scheme: re.sub("^socks4a?://", "socks5h://", url) for scheme, url in read().items()}


_read_socks_as_socks5(urllib.request)  # here, because the launcher, the command line and the server all load this module


def is_loopback_base_url(base_url: Any) -> bool:
    """True when the address names this very host. Loopback is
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
    """One per process, as ``urlopen`` keeps its own."""
    return urllib.request.build_opener(_DirectToThisComputer())


def open_url(request: str | urllib.request.Request, *, timeout: float) -> Any:
    """``urllib.request.urlopen``, except that this computer is reached directly. Any other address, a remote
    ``ouroboros --url`` or a redirect that leaves this computer, keeps the configured proxy."""
    return _opener().open(request, timeout=timeout)
