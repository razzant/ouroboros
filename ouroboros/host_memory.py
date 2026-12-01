"""This host's physical memory: total and reclaimable bytes, spawn-admission room, and critical pressure.

The one reader the pool's admission of new processes (``supervisor.pool_admission``), the test runner's
worker budget (``test_parallelism``) and the overload stop of an owned test tree (``process_overload``)
share. A reading carries the host reserve (``config.HOST_MEMORY_RESERVE_FRACTION`` of the total),
``room_bytes`` above it for inherited nested test budgets (``test_parallelism``), and
``admission_room_bytes`` for non-destructive top-level spawn admission (``pool_admission`` and top-level
``test_parallelism``), while ``process_overload`` compares ``available_bytes`` directly against
``reserve_bytes``; each caller keeps its decision. Only macOS's fixed physical total is cached per process.

macOS: ``hw.memsize``, free + inactive + speculative pages from ``vm_stat`` (``available_bytes``), and the
kernel's pressure level (unreadable: unknown; critical sets ``pressure = True``). Under kernel ``warn``
pressure (``level >= 2``), non-destructive spawn admission bounds ``admission_available_bytes`` by
``DarwinVM.file_bounded_upper_bytes`` — ``free + min(inactive + speculative, file_backed)`` pages (XNU's
printed ``Pages free`` already subtracts ``Pages speculative``, while ``File-backed pages`` includes ``Pages
speculative`` alongside active and inactive file pages), falling back to ``available_bytes`` if ``File-backed
pages`` is absent; at ``normal`` (``level == 1``) or when the level is unreadable (``None``),
``admission_available_bytes`` stays ``None`` so ``admission_bytes == available_bytes``. ``file_bounded_upper_bytes``
is an upper bound on room reclaimable without compressing anonymous pages (equal to ``available_bytes`` when
``file_backed >= inactive + speculative``, and including active file pages inside ``file_backed``), tight when
anonymous pages fill the inactive queue; ``process_overload`` keeps reading ``available_bytes`` so healthy
multi-worker trees on small Macs are not stopped while compressible anonymous pages remain. ``MemorySnapshot.vm``
always carries ``file_bounded_upper_bytes``, compressor occupancy and paging rates for operator diagnostics. Linux: ``/proc/meminfo`` within every memory limit on this process's own cgroup
path, v2 and v1 alike (inside a container MemTotal and MemAvailable are the host's). Windows: ``psutil``; Job
object and commit limits are not read. ``None`` means unknown: an unsupported platform, a failed probe, or a
limit that exists but cannot be read.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import time
from typing import Any, Dict, Mapping, Optional, Sequence

_LINUX_ROOT = Path("/")  # where the Linux probe finds /proc and the cgroup mounts (a fake tree in tests)
# Per cgroup version: the limit file, the usage file, and the memory.stat key of its inactive file pages.
_FILES = {2: ("memory.max", "memory.current", "inactive_file"),
          1: ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")}
# v2 spells "no limit" as "max"; v1 as LONG_MAX rounded down to the kernel page (LONG_MAX itself
# before Linux 3.19). No machine holds 4 EiB, so any limit from here up is that spelling.
_UNLIMITED = 2 ** 62
_LEVELS = {1: "normal", 2: "warn", 4: "critical"}  # kern.memorystatus_vm_pressure_level
# vm_stat's paging counters, cumulative pages since boot, published as rates: paying for memory now,
# as opposed to holding pages compressed or swapped long ago.
_RATES = {"pageins": "Pageins", "swapins": "Swapins", "swapouts": "Swapouts",
          "compressions": "Compressions", "decompressions": "Decompressions"}


@dataclass(frozen=True)
class DarwinVM:
    """macOS ``vm_stat`` and pressure details: ``file_bounded_upper_bytes`` bounds spawn admission at ``level >= 2``; rates are diagnostic."""

    page_size: int
    pages: Mapping[str, int]  # every vm_stat line by its label: pages now, or pages counted since boot
    level: Optional[int]      # the kernel's pressure level (``_LEVELS``); None: unreadable
    at: float                 # ``time.monotonic()`` when vm_stat answered

    def file_bounded_upper_bytes(self) -> Optional[int]:
        """``(free + min(inactive + speculative, file_backed)) * page_size`` when all four lines exist; else None.

        XNU's printed ``Pages free`` already subtracts ``Pages speculative``, while ``File-backed pages``
        (``external_page_count``) includes ``Pages speculative`` beside active and inactive file pages."""
        free, speculative, inactive, file_backed = (self.pages.get(name) for name in (
            "Pages free", "Pages speculative", "Pages inactive", "File-backed pages"))
        if None in (free, speculative, inactive, file_backed):
            return None
        return (free + min(inactive + speculative, file_backed)) * self.page_size

    def measurement(self, previous: Optional["DarwinVM"] = None) -> Dict[str, Any]:
        """The published figures, in bytes; None is unknown (a line this host did not print), never 0.

        ``file_bounded_upper_bytes`` is ``(free + min(inactive + speculative, file_backed)) * page_size``: an
        upper bound on room reclaimable without compressing anonymous pages ("File-backed pages" counts active
        file pages and speculative pages too), reported at every pressure level and engaged as
        ``admission_available_bytes`` under kernel ``warn`` pressure (``level >= 2``) while ``normal``
        (``level == 1``) and ``process_overload`` keep ``available_bytes``. Rates are per second of
        ``rate_interval_sec`` since ``previous``, this process's earlier reading; a counter that went down
        (a reset or wrap) or is missing on either side has no rate this interval, and no earlier reading, or
        one stamped later, gives no interval."""
        page, pages = self.page_size, self.pages
        elapsed = None if previous is None or self.at <= previous.at else self.at - previous.at

        def size(count: Optional[int]) -> Optional[int]:
            return None if count is None else count * page

        def rate(label: str) -> Optional[int]:
            now, then = pages.get(label), previous and previous.pages.get(label)
            usable = elapsed is not None and now is not None and then is not None and now >= then
            return round((now - then) * page / elapsed) if usable else None

        return {
            "pressure_level": _LEVELS.get(self.level, "unknown" if self.level is None else f"level {self.level}"),
            "file_bounded_upper_bytes": self.file_bounded_upper_bytes(),
            "file_backed_bytes": size(pages.get("File-backed pages")),
            "compressor_occupied_bytes": size(pages.get("Pages occupied by compressor")),
            "compressor_stored_bytes": size(pages.get("Pages stored in compressor")),
            "rate_interval_sec": None if elapsed is None else round(elapsed, 3),
            "rates_bytes_per_sec": {name: rate(label) for name, label in _RATES.items()},
        }


@dataclass(frozen=True)
class MemorySnapshot:
    total_bytes: int
    available_bytes: int
    # The macOS kernel's own verdict: True critical, False not (normal, warn; Linux and Windows read none),
    # None when the level could not be read: unknown, never normal, and no consumer reads it as critical.
    pressure: Optional[bool] = False
    # macOS only (None elsewhere): vm_stat details and rates, outside equality.
    vm: Optional[DarwinVM] = field(default=None, compare=False)
    # Non-destructive spawn admission's upper bound when tighter than available_bytes (macOS F_tight at level >= 2); None uses available_bytes.
    admission_available_bytes: Optional[int] = None

    @property
    def reserve_bytes(self) -> int:
        """What every admission leaves to the OS and other work: ``HOST_MEMORY_RESERVE_FRACTION`` of the total."""
        from ouroboros.config import HOST_MEMORY_RESERVE_FRACTION

        return int(self.total_bytes * HOST_MEMORY_RESERVE_FRACTION)

    @property
    def room_bytes(self) -> int:
        """Available memory above the reserve; 0 at or under it."""
        return max(0, self.available_bytes - self.reserve_bytes)

    @property
    def admission_bytes(self) -> int:
        """Reclaimable memory for non-destructive spawn admission, clamped to ``[0, total_bytes]``."""
        raw = self.available_bytes if self.admission_available_bytes is None else min(
            self.available_bytes, self.admission_available_bytes)
        return max(0, min(self.total_bytes, raw))

    @property
    def admission_room_bytes(self) -> int:
        """Spawn-admission memory above the reserve; 0 at or under it."""
        return max(0, self.admission_bytes - self.reserve_bytes)


def _native_output(argv: Sequence[str]) -> str:
    # Bounded, same-call OS probes; no test process or daemon is started here.
    return subprocess.run(argv, check=True, capture_output=True, text=True,
                          encoding="utf-8", timeout=2).stdout


def _darwin_level() -> Optional[int]:
    """The kernel's own pressure level (1 normal, 2 warn, 4 critical). Free + inactive + speculative
    barely moves under pressure: XNU keeps refilling the inactive queue with anonymous pages that it
    then compresses. Only critical (``level >= 4``) sets ``pressure = True`` (warn is routine on a busy
    8 GB Mac running a healthy battery), while warn (``level >= 2``) engages ``file_bounded_upper_bytes``
    for non-destructive spawn admission. An unreadable level is None (unknown); ``available_bytes``
    still applies."""
    try:
        return int(_native_output(["/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level"]).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


@lru_cache(maxsize=1)
def _darwin_total() -> int:
    """Physical RAM is fixed for this process; a failed probe remains retryable."""
    return int(_native_output(["/usr/sbin/sysctl", "-n", "hw.memsize"]).strip())


def _cgroup_mounts(root: Path) -> dict:
    """``{version: [(mount root, mount point)]}`` of every cgroup v2 mount and every v1 mount that carries
    the memory controller, from ``/proc/self/mountinfo`` (its octal escapes undone, proc(5))."""
    mounts = {1: [], 2: []}
    for line in (root / "proc/self/mountinfo").read_text(encoding="utf-8").splitlines():
        head, _, tail = line.partition(" - ")
        fields, kind = head.split(), tail.split()
        if len(fields) >= 5 and len(kind) >= 3 and (
                kind[0] == "cgroup2" or (kind[0] == "cgroup" and "memory" in kind[2].split(","))):
            mounts[2 if kind[0] == "cgroup2" else 1].append(tuple(
                re.sub(r"\\([0-7]{3})", lambda code: chr(int(code.group(1), 8)), field) for field in fields[3:5]))
    return mounts


def _beneath(path: str, top: str) -> Optional[tuple]:
    """The components of cgroup ``path`` below a mount's root ``top``; None when that mount does not show it."""
    parts, prefix = PurePosixPath(path).parts, PurePosixPath(top).parts
    return parts[len(prefix):] if parts[:len(prefix)] == prefix and ".." not in parts else None


def _limit_room(directory: Path, version: int) -> Optional[tuple]:
    """``(limit, room)`` when this cgroup sets a finite memory limit; None when its limit file is absent
    or says unlimited. Room is the limit less the usage beyond inactive file pages, which reclaim as
    MemAvailable counts them. An existing limit or usage that cannot be read raises."""
    limit_name, usage_name, inactive = _FILES[version]
    try:
        text = (directory / limit_name).read_text(encoding="ascii").strip()
    except FileNotFoundError:
        return None
    if text == "max" or (limit := int(text)) >= _UNLIMITED:
        return None
    used = int((directory / usage_name).read_text(encoding="ascii"))
    try:
        stat = dict(line.split() for line in (directory / "memory.stat").read_text(
            encoding="ascii").splitlines() if len(line.split()) == 2)
    except OSError:
        stat = {}  # without the stat file the cache is not credited
    return limit, max(0, limit - max(0, used - int(stat.get(inactive, 0))))


def _cgroup_limits(root: Path) -> list:
    """``(limit, room)`` of every finite memory limit from this process's own cgroup up to the top its
    mount shows, in each hierarchy that carries memory. A hierarchy not mounted here shows no limit;
    one mounted where this cgroup is not visible raises, as an unreadable limit does."""
    try:
        membership = (root / "proc/self/cgroup").read_text(encoding="utf-8")
    except FileNotFoundError:
        return []  # a kernel without cgroups limits nothing
    mounts, limits = _cgroup_mounts(root), []
    for line in membership.splitlines():
        _, controllers, path = line.split(":", 2)
        version = 1 if controllers else 2
        if version == 1 and "memory" not in controllers.split(","):
            continue
        shown = [(point, below) for top, point in mounts[version] if (below := _beneath(path, top)) is not None]
        if not shown:
            if mounts[version]:
                raise ValueError(f"cgroup {path!r} lies outside every mount of its hierarchy")
            continue
        point, below = shown[0]
        for depth in range(len(below), -1, -1):
            if (bound := _limit_room((root / point.lstrip("/")).joinpath(*below[:depth]), version)) is not None:
                limits.append(bound)
    return limits


def physical_memory() -> Optional[MemorySnapshot]:
    """Read total and reclaimable physical memory using native OS facilities."""
    pressure: Optional[bool] = False
    vm: Optional[DarwinVM] = None
    admission_available: Optional[int] = None
    try:
        if sys.platform == "win32":
            import psutil  # The packaged Windows runtime includes psutil.
            memory = psutil.virtual_memory()
            total, available = memory.total, memory.available
        elif sys.platform == "darwin":
            total = _darwin_total()
            text = _native_output(["/usr/bin/vm_stat"])
            at = time.monotonic()
            page_size = int(re.search(r"page size of (\d+) bytes", text).group(1))
            pages = {name.strip(): int(value.strip().rstrip("."))
                     for name, value in (line.split(":", 1) for line in text.splitlines()[1:] if ":" in line)}
            # Overload supervision and normal pressure (level 1 or unreadable) keep free + inactive +
            # speculative as available_bytes; under kernel warn pressure (level >= 2), spawn admission
            # bounds inactive + speculative by File-backed pages so anonymous pages awaiting compression
            # do not masquerade as room. Purgeable is inside active/inactive.
            available = page_size * sum(pages[name] for name in
                                        ("Pages free", "Pages inactive", "Pages speculative"))
            level = _darwin_level()
            pressure = None if level is None else level >= 4
            vm = DarwinVM(page_size, pages, level, at)
            bound = vm.file_bounded_upper_bytes()
            admission_available = min(total, bound) if bound is not None and level is not None and level >= 2 else None
        elif sys.platform.startswith("linux"):
            fields = {name: int(value.split()[0]) * 1024 for name, value in (line.split(":", 1) for line in (
                _LINUX_ROOT / "proc/meminfo").read_text(encoding="utf-8").splitlines())}
            limits = _cgroup_limits(_LINUX_ROOT)
            total = min([fields["MemTotal"], *(limit for limit, _ in limits)])
            available = min([fields["MemAvailable"], *(room for _, room in limits)])
        else:
            return None
        if total <= 0 or available < 0:
            return None
        return MemorySnapshot(total, min(total, available), pressure, vm, admission_available)
    except (OSError, ValueError, LookupError, AttributeError, ImportError, subprocess.SubprocessError):
        return None
