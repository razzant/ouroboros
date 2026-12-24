"""The launcher's ``/api/health`` probe of a server it waits for.

The server answers 200 as soon as its socket serves, during boot too; the probe logs the ``boot``
phase the body reports and leaves the rest to the UI. It has no clock for the launcher's own child,
which it waits for as long as that child lives.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Optional

from ouroboros.loopback_http import open_url

log = logging.getLogger("launcher")


def wait_for_generation_endpoint(data_dir, proc, read_fresh_port, abort_event, *, sleep):
    """Read this child's published address while it lives. A binding needs both the same PID and a measured
    birth (a stale binding may have the same PID). ``read_fresh_port`` is available only after pre-start removal
    was confirmed, also supporting older cores. A port publication alone is not an answer to the health probe.
    The server publishes its binding before the port. Read in reverse order so a port that appears during
    the wait cannot outrun its binding, which we need to detect retirement before the child exits.
    """
    from ouroboros.server_process import read_service_bindings, service_binding_is_live

    while not (abort_event is not None and abort_event.is_set()):
        if proc.poll() is not None:
            break
        published = read_fresh_port() if read_fresh_port is not None else None
        try:
            binding = read_service_bindings(data_dir).get("main")
            if isinstance(binding, dict) and binding.get("pid") == proc.pid and service_binding_is_live(binding):
                return int(binding["port"]), binding
        except (OSError, ValueError, TypeError):
            pass  # the confirmed-fresh port file can still attest the serving address
        if published:
            return published, None
        sleep(0.25)
    return None, None


def binding_is_current(data_dir, binding) -> bool:
    """Read just the current binding: a live process can have closed and retired its listener already."""
    from ouroboros.server_process import read_service_bindings

    try:
        return read_service_bindings(data_dir).get("main") == binding
    except (OSError, ValueError):
        return False


def wait_for_ready_port(port, read_ready, first_failure, abort_event, lifecycle_thread, *, sleep,
                        native_child=None) -> tuple[bool, int]:
    """No clock: wait for the lifecycle's proof, initial failure (if supplied), or abort.

    Native host preparation has its own bounded operation before server.py exists. Its thread
    observes shutdown and reaps before finishing; there is no HTTP readiness window to spend there.
    After Setup, an individual failed replacement is not terminal: the lifecycle may still retry.
    """
    if native_child is not None and lifecycle_thread is not None:
        while lifecycle_thread.is_alive() and native_child() is None:
            lifecycle_thread.join(timeout=0.1)
        if native_child() is None:
            return False, port
    while not (abort_event is not None and abort_event.is_set()):
        if ready := read_ready():
            return True, ready
        if lifecycle_thread is not None and not lifecycle_thread.is_alive():
            break
        if first_failure is not None and first_failure.is_set():
            break
        sleep(0.1)
    return False, port


def wait_for_server(port: int, timeout: Optional[float] = None, abort_event=None, proc=None) -> bool:
    """Wait for the agent HTTP server to answer ``/api/health`` (200 as soon as its socket serves;
    the body's ``boot`` phase is logged, the UI shows the rest).

    The wait ends with the first answer, ``proc``'s exit or ``abort_event`` (headless mode: a
    shutdown signal only sets the event, so the wait itself owns the early exit). ``timeout`` is a
    bound for probing a server this launcher does not own (the already-running notice); the
    launcher's own child is waited for as long as it lives. The per-probe HTTP timeout stays: it is
    a transport bound, not a verdict."""
    url = f"http://127.0.0.1:{port}/api/health"
    deadline = None if timeout is None else time.time() + timeout
    while deadline is None or time.time() < deadline:
        if abort_event is not None and abort_event.is_set():
            return False
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with open_url(url, timeout=2) as response:
                if response.status == 200:
                    _log_boot_phase(response)
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def _log_boot_phase(response) -> None:
    """One line about the phases the serving generation reports (older cores report none)."""
    try:
        boot = json.loads(response.read().decode("utf-8")).get("boot")
    except Exception:
        return
    if isinstance(boot, dict):
        log.info("Agent server is serving: boot phase %s, dialogue_ready=%s, tasks_ready=%s",
                 boot.get("phase"), boot.get("dialogue_ready"), boot.get("tasks_ready"))
