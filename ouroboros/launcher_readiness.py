"""The launcher's ``/api/health`` probe of a server it waits for.

The server answers 200 as soon as its socket serves, during boot too; the probe logs the ``boot``
phase the body reports and leaves the rest to the UI. It has no clock for the launcher's own child,
which it waits for as long as that child lives.

The probe asks the address the server's own binding records, or the one its launcher told it to open while no binding
can be verified (``client_host``): a server on one of this computer's network addresses answers there and not on
``DESKTOP_HOST``, the one the desktop window opens (#5995).
"""

from __future__ import annotations

import json
import logging
import pathlib
import socket
import time
from http.client import HTTPConnection
from typing import Optional

log = logging.getLogger("launcher")

DESKTOP_HOST = "127.0.0.1"  # the only address the desktop window, its bridge and its indicator's state open


def client_host(host) -> str:
    """Where this computer reaches a server bound to, or told to open, ``host``: ``DESKTOP_HOST`` for every address
    or none named, else that address. A name resolves as the server's own IPv4 bind resolves it."""
    try:
        address = socket.gethostbyname(str(host or DESKTOP_HOST))
    except (OSError, UnicodeError):
        return str(host)
    return DESKTOP_HOST if address == "0.0.0.0" else address


def server_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def read_health(port: int, host: str = DESKTOP_HOST) -> Optional[bytes]:
    """The body of a 200 from ``/api/health``, else None. One direct request: neither a proxy nor another address
    a redirect names can answer for this server. Its timeout is a transport bound, not a verdict."""
    connection = HTTPConnection(host, port, timeout=2)
    try:
        connection.request("GET", "/api/health")
        response = connection.getresponse()
        return response.read() if response.status == 200 else None
    except Exception:
        return None
    finally:
        connection.close()


def own_binding(data_dir, proc):
    """This child's recorded ``main`` listener, or None: absent, unreadable, another process's or unmeasurable. It
    needs both the same PID and a measured birth (a stale binding may have the same PID)."""
    from ouroboros.server_process import read_service_bindings, service_binding_is_live

    try:
        binding = read_service_bindings(data_dir).get("main")
        if (isinstance(binding, dict) and binding.get("pid") == proc.pid and int(binding["port"])
                and service_binding_is_live(binding)):
            return binding
    except (OSError, ValueError, TypeError, KeyError):
        pass  # the confirmed-fresh port file can still attest the serving address
    return None


def wait_for_generation_endpoint(data_dir, proc, read_fresh_port, abort_event, *, sleep):
    """Read this child's published address while it lives. ``read_fresh_port`` is available only after pre-start
    removal was confirmed, also supporting older cores. A port publication alone is not an answer to the health probe.
    The server publishes its binding before the port. Read in reverse order so a port that appears during
    the wait cannot outrun its binding, which we need to detect retirement before the child exits.
    """
    while not (abort_event is not None and abort_event.is_set()):
        if proc.poll() is not None:
            break
        published = read_fresh_port() if read_fresh_port is not None else None
        if (binding := own_binding(data_dir, proc)) is not None:
            return int(binding["port"]), binding
        if published:
            return published, None
        sleep(0.25)
    return None, None


def prove_generation(data_dir, proc, find, found, probe, told_host, abort_event) -> tuple:
    """``(answered, (host, port), binding)`` of this child. ``find`` gives its published port, which ``found`` records,
    and its verified binding. While none verifies (its write failed, a read lost a race, the birth is unmeasurable) the
    port is asked at ``told_host``, the address this launcher told this very child to open. The first read that does
    verify is kept: it names the listener, asked from then on, whatever a later read says. A child that is gone (``find``
    has no port then) or a shutdown ends this before any name is looked up."""
    port, binding = find()
    while port is not None:
        found(proc.pid, port)
        if abort_event is not None and abort_event.is_set():
            break
        host, kept = client_host(binding.get("host") if binding else told_host), binding

        def verified() -> bool:
            nonlocal kept
            kept = kept or own_binding(data_dir, proc)
            return kept is not None

        answered = probe(port, abort_event=abort_event, proc=proc, host=host, superseded=None if binding else verified)
        if binding or not verified():
            return answered, (host, port), binding
        binding, port = kept, int(kept["port"])
    return False, (told_host, port), binding


def binding_is_current(data_dir, binding) -> bool:
    """Read just the current binding: a live process can have closed and retired its listener already."""
    from ouroboros.server_process import read_service_bindings

    try:
        return read_service_bindings(data_dir).get("main") == binding
    except (OSError, ValueError):
        return False


def wait_for_ready_endpoint(read_ready, first_failure, abort_event, lifecycle_thread, *, sleep, native_child=None):
    """``(True, the proven (host, port))`` or ``(False, None)``. No clock: wait for the lifecycle's proof, initial
    failure (if supplied), or abort.

    Native host preparation has its own bounded operation before server.py exists. Its thread
    observes shutdown and reaps before finishing; there is no HTTP readiness window to spend there.
    After Setup, an individual failed replacement is not terminal: the lifecycle may still retry.
    """
    if native_child is not None and lifecycle_thread is not None:
        while lifecycle_thread.is_alive() and native_child() is None:
            lifecycle_thread.join(timeout=0.1)
        if native_child() is None:
            return False, None
    while not (abort_event is not None and abort_event.is_set()):
        if ready := read_ready():
            return True, ready
        if lifecycle_thread is not None and not lifecycle_thread.is_alive():
            break
        if first_failure is not None and first_failure.is_set():
            break
        sleep(0.1)
    return False, None


def running_server_url(data_dir, read_port, wait, record_path, *, seconds: float = 10.0) -> str | None:
    """Another launcher's server, for a second headless Open: its live binding, else the port file's port at the
    address that launcher's process record says it told its server to open. That Open may race its bootstrap (an
    absent or stale record), so all are read again between health probes; a final probe can overshoot the soft
    deadline. With no published, answering endpoint there is nothing to open."""
    from ouroboros.server_process import read_service_bindings, service_binding_is_live

    deadline = time.time() + seconds
    while True:
        host, port = DESKTOP_HOST, None
        try:
            host = client_host(json.loads(pathlib.Path(record_path).read_text(encoding="utf-8")).get("server_host"))
        except (OSError, ValueError, AttributeError):
            pass  # none yet, or an older launcher's
        try:
            binding = read_service_bindings(data_dir).get("main")
            if service_binding_is_live(binding):
                host, port = client_host(binding.get("host")), int(binding["port"])
        except (OSError, ValueError, TypeError, KeyError):
            pass
        port = port or read_port()
        if port and wait(port, timeout=1.0, host=host):
            return server_url(host, port)
        if time.time() >= deadline:
            return None
        time.sleep(0.5)


def wait_for_server(port: int, timeout: Optional[float] = None, abort_event=None, proc=None, *,
                    host: str = DESKTOP_HOST, superseded=None) -> bool:
    """Wait for the agent HTTP server to answer ``/api/health`` (200 as soon as its socket serves;
    the body's ``boot`` phase is logged, the UI shows the rest).

    The wait ends with the first answer, ``proc``'s exit or ``abort_event`` (headless mode: a
    shutdown signal only sets the event, so the wait itself owns the early exit). ``timeout`` is a
    bound for probing a server this launcher does not own (the already-running notice); the
    launcher's own child is waited for as long as it lives, at an address no binding verified only
    until ``superseded`` says that one does."""
    deadline = None if timeout is None else time.time() + timeout
    while deadline is None or time.time() < deadline:
        if abort_event is not None and abort_event.is_set():
            return False
        if proc is not None and proc.poll() is not None:
            return False
        body = read_health(port, host)
        if body is not None:
            _log_boot_phase(body)
            return True
        if superseded is not None and superseded():
            return False
        time.sleep(0.5)
    return False


def _log_boot_phase(body: bytes) -> None:
    """One line about the phases the serving generation reports (older cores report none)."""
    try:
        boot = json.loads(body.decode("utf-8")).get("boot")
    except Exception:
        return
    if isinstance(boot, dict):
        log.info("Agent server is serving: boot phase %s, dialogue_ready=%s, tasks_ready=%s",
                 boot.get("phase"), boot.get("dialogue_ready"), boot.get("tasks_ready"))
