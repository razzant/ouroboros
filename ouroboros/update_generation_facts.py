"""Before/after observations on the one retained managed-update attempt.

Facts, never a verdict or chat notification. Samples run at update admission,
confirmed boot adoption and when the display-projection duty publishes a newer
observation (``publish_pending``): a duty overrun or an owner turn's first
dispatch, which their observers record in memory only; no poller or history
replay. Each side holds one sample and the latest observed direct turn. The next
update replaces the record. Producer hooks never infer dispatch from an active
heartbeat.
"""
from __future__ import annotations

import copy
import logging
import os
import pathlib
import sys
import threading
import time

from ouroboros.utils import read_json_dict, utc_now_iso

log = logging.getLogger(__name__)
_lock = threading.Lock()
_duties: dict[str, int] | None = None
_direct: dict | None = None
_pending = False  # an observation newer than the last after-update publication
_cpu_sample: tuple[float, float] | None = None


_STATM = "/proc/self/statm"  # Linux: this process's sizes in pages; the second is its resident set now


def _rss() -> tuple[int | None, str]:
    """This process's memory, measured in-process and named for what it is.

    No subprocess or census on a direct/duty producer. macOS gives the current physical footprint
    (``_footprint``: what the kernel charges the process, compressed pages included, so pressure never
    hides it), labelled ``footprint``, whether or not psutil is installed there (its resident size leaves
    the compressed pages out); psutil (shipped on Windows) the current resident size; Linux the
    current resident size (``_STATM``). Elsewhere, or when that read fails, the stdlib's lifetime
    high-water mark is labelled ``peak``, never presented as current.
    """
    try:
        if sys.platform == "darwin":
            return _footprint(), "footprint"
    except (OSError, AttributeError):
        pass
    try:
        import psutil
        return psutil.Process().memory_info().rss, "current"
    except ImportError:
        pass
    except Exception:
        return None, "unobserved"
    try:
        if sys.platform.startswith("linux"):
            return int(pathlib.Path(_STATM).read_bytes().split()[1]) * os.sysconf("SC_PAGE_SIZE"), "current"
    except (OSError, ValueError, IndexError, AttributeError):
        pass
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(peak) * (1 if sys.platform == "darwin" else 1024), "peak"
    except (ImportError, OSError):
        return None, "unobserved"


_RUSAGE_V0 = ("user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size",
              "resident_size", "phys_footprint", "proc_start_abstime", "proc_exit_abstime")
_RUSAGE_V4 = _RUSAGE_V0 + (  # the fields ``RUSAGE_INFO_V1`` to ``V4`` add, in the kernel's order
    "child_user_time", "child_system_time", "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins",
    "child_elapsed_abstime", "diskio_bytesread", "diskio_byteswritten", "cpu_time_qos_default",
    "cpu_time_qos_maintenance", "cpu_time_qos_background", "cpu_time_qos_utility", "cpu_time_qos_legacy",
    "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive", "billed_system_time", "serviced_system_time",
    "logical_writes", "lifetime_max_phys_footprint", "instructions", "cycles", "billed_energy", "serviced_energy",
    "interval_max_phys_footprint", "runnable_time")


def _footprint(peak: bool = False) -> int:
    """macOS: this process's ``ri_phys_footprint`` (``proc_pid_rusage``, ``RUSAGE_INFO_V0``), from libSystem;
    ``peak``: its lifetime high-water mark instead (``ri_lifetime_max_phys_footprint``, ``RUSAGE_INFO_V4``)."""
    import ctypes

    class Info(ctypes.Structure):  # struct rusage_info_v0, or _v4
        _fields_ = [("uuid", ctypes.c_uint8 * 16),
                    *((name, ctypes.c_uint64) for name in (_RUSAGE_V4 if peak else _RUSAGE_V0))]

    info = Info()
    if ctypes.CDLL(None).proc_pid_rusage(os.getpid(), 4 if peak else 0, ctypes.byref(info)) != 0:
        raise OSError("proc_pid_rusage refused")
    return int(info.lifetime_max_phys_footprint if peak else info.phys_footprint)


def sample() -> dict:
    from ouroboros.gateway.update_progress import _generation
    from ouroboros.server_process import server_source_baseline

    global _cpu_sample
    now, cpu = time.monotonic(), time.process_time()
    with _lock:
        previous, _cpu_sample = _cpu_sample, (now, cpu)
        interval = now - previous[0] if previous else None
        cpu_percent = 100 * (cpu - previous[1]) / interval if interval and interval > 0 else None
        duties, direct = dict(_duties) if _duties is not None else None, copy.deepcopy(_direct)
    rss, rss_measure = _rss()
    return {"generation": _generation(), "source_sha": server_source_baseline(),
            "observed_at": utc_now_iso(), "pid": os.getpid(), "scope": "server_process",
            "rss_bytes": rss, "rss_measure": rss_measure, "cpu_seconds": cpu, "cpu_percent": cpu_percent,
            "cpu_interval_seconds": interval, "duty_overruns": duties,
            "direct_message_first_dispatch": direct}


def _publish_after() -> None:
    """Replace only this serving generation's sample of the retained applied attempt."""
    from ouroboros.gateway import update_progress

    try:
        # The display-projection duty's read for a newer observation, never the supervisor loop's.
        status, record = update_progress._read_saved()
        if status != "valid" or record.get("outcome") != "applied":
            return
        after = (record.get("generation_facts") or {}).get("after") or {}
        if after.get("generation") != update_progress._generation():
            return
        observed = sample()

        def mutate(stored):
            if (stored.get("operation_id") != record.get("operation_id") or stored.get("outcome") != "applied"
                    or ((stored.get("generation_facts") or {}).get("after") or {}).get("generation") != observed["generation"]):
                return None
            return {**stored, "generation_facts": {**stored["generation_facts"], "after": observed}}

        update_progress._store(mutate)
    except Exception:
        log.debug("Could not retain after-update facts", exc_info=True)


def observe_duty_overrun(name: str) -> None:
    """The duty watchdog calls once per journaled overrun, at detection on the supervisor loop: memory only."""
    global _duties, _pending
    with _lock:
        if _duties is None:
            _duties = {}
        _duties[name] = _duties.get(name, 0) + 1
        _pending = True


def observe_direct_dispatch(*, task_id: str, accepted_at: float, dispatched_at: float,
                            attempt_id: str = "") -> None:
    """The direct-turn owner calls at its first actual model dispatch, once per turn.

    Memory only: the display-projection duty publishes it, even after the observed
    turn has left the registry. Both stamps use the same clock. Unobserved admission
    or dispatch produces no row; an unfinished turn remains unobserved rather than
    becoming zero latency.
    """
    global _direct, _pending
    if dispatched_at < accepted_at:
        return
    with _lock:
        _direct = {"task_id": task_id, "attempt_id": attempt_id, "accepted_at": accepted_at,
                   "dispatched_at": dispatched_at, "seconds": dispatched_at - accepted_at}
        _pending = True


def pending() -> bool:
    """An observation newer than the last publication waits (the duty's due condition)."""
    return _pending


def publish_pending() -> None:
    """The display-projection duty's step, off the supervisor loop: the latest observations
    replace this generation's after sample once. One that arrives during the write is
    published by the next pass; passes with nothing new do no I/O. Only the latest
    observation is retained; the lock never spans sampling or I/O.
    """
    global _pending
    with _lock:
        if not _pending:
            return
        _pending = False
    _publish_after()


def projection(*, drive_root=None, state: dict | None = None) -> dict | None:
    """Addressed read for panel and mind; never sample, write, fetch or message."""
    from ouroboros.config import DATA_DIR
    from ouroboros.gateway.update_progress import STATE_KEY

    if state is None:
        state = read_json_dict(pathlib.Path(drive_root or DATA_DIR) / "state" / "state.json") or {}
    record = state.get(STATE_KEY) or {}
    facts = record.get("generation_facts")
    if not isinstance(facts, dict):
        return None
    return {"operation_id": record.get("operation_id"), "outcome": record.get("outcome"),
            "base_sha": record.get("base_sha"), "target_sha": record.get("target_sha"), **copy.deepcopy(facts)}
