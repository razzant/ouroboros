"""An installation behind a proxy, as the model lanes meet it (``net_transport.reaches_directly``)."""
from __future__ import annotations

import urllib.request

import pytest

PROXY = "http://proxy.invalid:3128"

#: The process, and where its proxy is set: (told not to ask the system, only the system has it).
PROCESSES = pytest.mark.parametrize(("forked", "system"), [(False, False), (False, True), (True, False), (True, True)],
                                    ids=["environments_proxy", "systems_proxy", "forked_environments_proxy",
                                         "forked_systems_proxy"])


def behind_a_proxy(monkeypatch, proxy=PROXY, *, forked=False, exceptions="", schemes=("http", "https"), system=False):
    """``proxy`` for ``schemes`` and its ``exceptions`` (names, by commas), set in the environment's variables or, with
    ``system``, in the system's own settings, whose exceptions httpx does not read. ``forked``: a child whose spawner
    tells it not to ask the system (``utils.transport_no_proxy``: on macOS that kills it); asking fails the test."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY"):
        monkeypatch.delenv(name, raising=False)
        monkeypatch.delenv(name.lower(), raising=False)
    monkeypatch.setenv("OUROBOROS_PROXY_LOOKUP_FORBIDDEN", str(int(forked)))
    if not system:
        monkeypatch.setenv("NO_PROXY", exceptions)
        for scheme in schemes:
            monkeypatch.setenv(f"{scheme}_PROXY".upper(), proxy)

    def asked(answer):
        return pytest.fail("a forked child asked the system for its proxies") if forked else answer

    # As the library does it, on any platform: the system is asked only where the environment names nothing.
    named, bypass = urllib.request.getproxies_environment, urllib.request.proxy_bypass_environment
    settings = dict.fromkeys(schemes, proxy) if system else {}
    for module in ("urllib.request", "httpx._utils", "requests.utils"):
        monkeypatch.setattr(f"{module}.getproxies", lambda: named() or asked(settings))
    for module in ("urllib.request", "requests.utils"):
        monkeypatch.setattr(f"{module}.proxy_bypass", lambda host: (
            bypass(host) if named() else asked(host in exceptions.split(","))))
