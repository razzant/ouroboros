"""Before/after observations on the one retained managed-update attempt.

Facts, never a verdict or chat notification. Samples run at update admission,
confirmed boot adoption and when the display-projection duty publishes a newer
observation (``publish_pending``): a duty overrun or an owner turn's first
dispatch, which their observers record in memory only; no poller or history
replay. Each side holds one sample and the latest observed direct turn. The next
update replaces the record. A first dispatch is the serving process's own record
of the turn's receipt (``observe_direct_turn``), never a guess from a heartbeat
or a carrier's memory.
"""
from __future__ import annotations

import copy
import logging
import math
import os
import pathlib
import sys
import threading
import time

from ouroboros.runtime_limits import BUDGET_PROJECTION_RETRY_SEC
from ouroboros.utils import read_json_dict, utc_now_iso

log = logging.getLogger(__name__)
_lock = threading.Lock()
_duties: dict[str, int] | None = None
_direct: dict | None = None
_pending = False  # an observation newer than the last after-update publication
_retry_at: float | None = None  # one retry at the display projection's write cadence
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


def _publish_after() -> bool:
    """Replace this generation's sample, or confirm there's no matching target. False leaves one retry owed."""
    from ouroboros.gateway import update_progress

    try:
        # The display-projection duty's read for a newer observation, never the supervisor loop's.
        status, record = update_progress._read_saved()
        if status == "unreadable":
            return False
        if status != "valid" or record.get("outcome") != "applied":
            return True
        after = (record.get("generation_facts") or {}).get("after") or {}
        if after.get("generation") != update_progress._generation():
            return True
        observed = sample()

        def mutate(stored):
            if (stored.get("operation_id") != record.get("operation_id") or stored.get("outcome") != "applied"
                    or ((stored.get("generation_facts") or {}).get("after") or {}).get("generation") != observed["generation"]):
                return None
            return {**stored, "generation_facts": {**stored["generation_facts"], "after": observed}}

        update_progress._store(mutate)
        return True  # a concurrent replacement is no longer this sample's target
    except Exception:
        log.debug("Could not retain after-update facts", exc_info=True)
        return False


def observe_duty_overrun(name: str) -> None:
    """The duty watchdog calls once per journaled overrun, at detection on the supervisor loop: memory only."""
    global _duties, _pending
    with _lock:
        if _duties is None:
            _duties = {}
        _duties[name] = _duties.get(name, 0) + 1
        _pending = True


def _seconds(value) -> float | None:
    """A measured duration: a finite, non-negative number (a bool is none), else None."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return float(value)


def _owner_wait(value, handler) -> float | None:
    owner = _seconds(value)
    return owner if owner is not None and (handler is None or owner >= handler) else None


def receipt_owner_wait(row: dict) -> float | None:
    """Read this interval without shortening the handler's wait, even on old clock-skewed receipts."""
    if row.get("resumed"):
        return None
    if row.get("entered_at") and row.get("accepted_at"):
        from ouroboros.deadline_utils import parse_deadline_ts

        entry, accepted = (parse_deadline_ts(row.get(key)) for key in ("entered_at", "accepted_at"))
        if entry is None or accepted is None or accepted > entry:
            return None
    return _owner_wait(row.get("owner_wait_sec"), _seconds(row.get("handler_wait_sec")))


def _observation_epoch(fact) -> float | None:
    """Order receipts by their dated observation, not by bus arrival or a guessed send time."""
    if not isinstance(fact, dict):
        return None
    stamp = fact.get("observed_at" if fact.get("dispatch") == "response_only" else "dispatched_at")
    if not isinstance(stamp, str):
        return None
    from ouroboros.deadline_utils import parse_deadline_ts

    parsed = parse_deadline_ts(stamp)
    return None if parsed is None else parsed.timestamp()


def observe_direct_turn(row: dict) -> None:
    """``supervisor.active_activity.record_direct_turn`` calls it once per receipt the serving process
    records (one per execution, its journal row written or not) when its frame's consumer found it
    current (``events._record_turn_receipt``): memory only, published by the duty.

    Time the first observed engine dispatch from entry and, if known, from canonical acceptance.
    A response-only observation leaves both durations unknown. On a route without observations,
    an answered call (usable or not) keeps the explicitly labelled call-start proxy. Resumed turns
    name their continuation, never a wait from acceptance. An older or malformed receipt changes nothing."""
    global _direct, _pending
    if not isinstance(row, dict) or row.get("type") != "direct_turn":
        return
    basis, task_id, attempt_id = row.get("dispatch"), row.get("task_id"), row.get("execution_id")
    response_only = basis == "response_only"
    handler, at = _seconds(row.get("handler_wait_sec")), _observation_epoch(row)
    if (basis not in ("engine_dispatch_observed", "response_only", "unobserved_call_start")
            or not task_id or not isinstance(task_id, str) or not attempt_id or not isinstance(attempt_id, str)
            or at is None or (not response_only and handler is None)):
        return
    resumed = str(row.get("resumed") or "")
    owner = receipt_owner_wait(row) if not response_only and _seconds(row.get("wait_before_entry_sec")) is not None else None
    stamp_key = "observed_at" if response_only else "dispatched_at"
    fact = {"task_id": task_id, "attempt_id": attempt_id, "dispatch": basis, stamp_key: row[stamp_key],
            "seconds": None if response_only else handler, "owner_wait_sec": owner,
            **({"resumed": resumed} if resumed else {})}
    with _lock:
        latest = _observation_epoch(_direct)
        if latest is not None and at <= latest:
            return
        _direct, _pending = fact, True


def first_call_words(direct) -> str:
    """One side's first model call for the mind: the wait from acceptance where measured, else why not,
    then the handler's; "none" when the side observed none. A sample taken before the serving process
    recorded receipts here (no ``owner_wait_sec`` key) holds the handler's seconds only."""
    if not isinstance(direct, dict):
        return "none"
    basis = direct.get("dispatch")
    if basis == "response_only":
        return "response confirmed, send time unknown"
    seconds = _seconds(direct.get("seconds"))
    handler = "handler unknown" if seconds is None else f"handler {seconds:.1f} s"
    if basis == "unobserved_call_start":
        handler += ", call start: send unobserved"
    elif basis == "engine_dispatch_observed":
        handler += ", to observed engine dispatch start"
    if "owner_wait_sec" not in direct:
        return handler
    owner = None if direct.get("resumed") else _owner_wait(direct["owner_wait_sec"], seconds)
    if owner is not None:
        return f"{owner:.1f} s from acceptance ({handler})"
    return f"{'resumed, no wait from acceptance' if direct.get('resumed') else 'acceptance unknown'} ({handler})"


def pending() -> bool:
    """The duty's due condition; a failed write cannot spin the live loop or the shutdown drain."""
    retry_at = _retry_at
    return _pending if retry_at is None else time.monotonic() >= retry_at


def publish_pending() -> None:
    """The display-projection duty's step, off the supervisor loop: the latest observations
    replace this generation's after sample once. One that arrives during the write is
    published by the next pass; passes with nothing new do no I/O. Only the latest
    observation is retained; the lock never spans sampling or I/O.
    """
    global _pending, _retry_at
    with _lock:
        if not pending():
            return
        retrying = _retry_at is not None
        # Leave the retry deadline in place until the write finishes. Any newer observation sets its own mark.
        _pending = False
    written = _publish_after()
    with _lock:
        _retry_at = None if written or retrying else time.monotonic() + BUDGET_PROJECTION_RETRY_SEC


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
