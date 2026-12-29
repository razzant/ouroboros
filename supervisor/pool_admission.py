"""Physical admission of new project processes: the machine is the limit (pool-capacity D, owner Q1 = D).

``worker_pool_lifecycle.admissible_starts`` answers with this rule: a new project process starts while one more of
ours fits, ``admission_bytes - R >= T * (B + 1)``, and the macOS kernel reports no critical pressure (warn tightens
``admission_bytes`` without holding the floor). ``admission_bytes`` comes from ``host_memory.physical_memory`` (macOS's
non-anonymous ``file_bounded_upper_bytes`` under kernel ``warn`` pressure ``level >= 2`` when ``vm_stat`` reports
``File-backed pages``, else ``available_bytes`` as at ``normal`` ``level == 1`` or unreadable ``None``; Linux's
``MemAvailable`` within this process's own cgroup limits; Windows's ``psutil``), ``R`` is the host
reserve (``config.HOST_MEMORY_RESERVE_FRACTION`` of the total), ``T`` the typical size of one of our workers (the mean
of the live workers' own heartbeat reports, both lanes; else this generation's last ``worker_ready`` size; else
unknown) plus, for a start only, what its memory-view job takes while it reads (``view_job_size``: the job's own peak,
gone with it, published apart as ``view_job_bytes``), and ``B`` the processes of both lanes still starting. With no project process acting or starting one start is
admitted without room (the floor), within the owner's cap and readiness fence; with measured memory but unknown ``T``,
only that floor admits. A confirmed critical verdict admits nothing, the floor included (owner choice, 2026-11-14): the
chosen row waits queued, the dated facts say ``memory_pressure_critical``, Stop ends it as any queued row, and the first
pass whose reading is not critical admits it; an unread verdict is unknown, published so, and admits as before.
Readiness parks since the last successful ``worker_ready`` stop growth only when they
outnumber live ready project processes (finiteness); an unknown reading admits what the owner's cap leaves when set
(``max(floor, room)``, ``room = cap - acting - idle - booting``), else one starting process at a time (beyond the
floor, both lanes' booting processes must finish), and says why (``memory_unmeasured: ...``); the owner's
``OUROBOROS_MAX_WORKERS``, when set, caps acting tasks and claims. On macOS (issue #3397, ``loaded_load``) ``T`` is
the mean loaded size of live workers. Each process qualifies at its first Main call or review lease, after any saved
state is restored. Later resident growth counts across handoffs; each execution's own loaded reading can replace the
estimate. A winning lifetime peak is labelled. An acting, unqualified process is charged its growth to ``T`` and its
view job, less what a resident beat of its current handoff already holds; the job only until such a beat says that it
ended (the worker sends one then). Before any load only the floor admits. The worker marks each reading under one lock
on its monotonic clock (``conversation_lane._reading``).

Reuse of an idle process and a warm return never ask; the conversation lane's starts stay outside (4A: spawn
success). A crash replacement (after a confirmed death, a reap, a stranded cancel or a failed readiness) is bound to
no task and could carry new work, so a confirmed critical verdict holds it like any start
(``worker_pool_lifecycle._replacement_waits``, its own reading outside Q and lifecycle serialization): the dead slot is forgotten and the next
ordinary pass admits a process on its reading; the table's last member, or a slot past its first readiness attempt
(its count), stays dead for the crash detector. The machine is read at most once a pass, outside Q and the lifecycle serializer, only when chosen work
needs a new process (``dispatch_choice.run_pass``), and never kept (only its macOS VM sample, the next rates' base).
Workers report RSS, never probe host memory. Pressure stops or cools nobody;
it refuses a new process. Dated admission facts (including both ``available_bytes`` and ``admission_available_bytes``)
are published with the pool's counts (``facts``) and said in words by the owner's /status (``status_words``); the queue
census hashes only whether starts are admitted and why. On macOS they also carry ``vm_measurement``
(``host_memory.DarwinVM.measurement``, rated against this process's previous reading) for operators, omitted from the
mind's runtime facts.
Disclosed residuals: growth after a start is not predicted; active file pages inside macOS ``File-backed pages`` remain
part of the upper bound; neighbours on the host share memory without a common
ledger; Windows Job and commit limits are not read; running out of memory is not prevented, only starting a process
into a measured shortage; a slot held through critical pressure may be replaced beside a process growth
started meanwhile, a surplus quiescence retires. On macOS growth between two reports is not seen; a task that ends
before its first Main call leaves its process unsized, and while none is sized only the floor admits; a process once
sized is not charged the view jobs of its later tasks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Optional, Tuple

from ouroboros.host_memory import MemorySnapshot, physical_memory
from ouroboros.utils import utc_now_iso


@dataclass(frozen=True)
class Reading:
    """One pass's reading of the machine: ``memory`` is None when unknown and ``unmeasured`` then says why;
    ``measurement`` is macOS's diagnostic VM figures (None elsewhere), computed with the reading."""

    memory: Optional[MemorySnapshot]
    unmeasured: str
    at: str
    measurement: Optional[Dict[str, Any]] = field(default=None, compare=False)
    # Under Q, a process keeps its largest reservation until the next machine reading.
    reservations: Dict[int, int] = field(default_factory=dict, compare=False)
    initial_starts: Optional[int] = None


PROBE = Reading(None, "", "")  # before the pass reads: whether a start could be admitted at all
_READY: Dict[str, Any] = {"seq": 0, "generation": None, "rss_bytes": None}  # successful openings; the newest size
_FACTS: Dict[str, Any] = {}  # the last reading's facts, published with the pool's counts (written and read under Q)
RESIDENT = ("current", "footprint")  # measures of what a process holds now; ``peak`` is its lifetime high-water mark
LOADED = ("loaded_mean", "loaded_peak_mean")  # a proven macOS ``T``; the second counts a reading only known as a peak
_VM: Dict[str, Any] = {}  # this process's last macOS VM sample: the base of the next measurement's rates, no more


def read() -> Reading:
    """The machine now. Called outside Q and the lifecycle serializer; never kept beyond its pass, except the macOS
    VM sample the next reading's rates are taken against (readers may interleave: any earlier sample is a valid
    base, and a later-stamped one gives no rate)."""
    try:
        memory = physical_memory()
    except Exception as exc:  # the probe answers None for its own failures; anything else is unknown too
        return Reading(None, f"memory_unmeasured: {type(exc).__name__}", utc_now_iso())
    why = "" if memory is not None else "memory_unmeasured: the host memory probe gave no reading"
    vm = memory.vm if memory is not None else None
    if vm is None:
        return Reading(memory, why, utc_now_iso())
    previous, _VM["sample"] = _VM.get("sample"), vm
    return Reading(memory, why, utc_now_iso(), vm.measurement(previous))


def note_ready(row: Dict[str, Any]) -> None:
    """Under Q: a slot opened on its own ``worker_ready`` row; its size is this generation's newest fresh size."""
    from supervisor import workspace_preparation

    _READY["seq"] += 1
    if type(row.get("rss_bytes")) is int and row["rss_bytes"] > 0:
        _READY.update(generation=workspace_preparation.current_generation(), rss_bytes=row["rss_bytes"])


def note_park(slot: Any) -> None:
    """Under Q: ``slot`` was parked for readiness after the openings counted so far."""
    slot.parked_after_ready = _READY["seq"]


def parked(slots: Iterable[Any]) -> int:
    """Slots parked for readiness since the last successful ``worker_ready`` (one marked by hand counts)."""
    return sum(getattr(slot, "readiness_exhausted", False)
               and getattr(slot, "parked_after_ready", _READY["seq"]) == _READY["seq"] for slot in slots)


def waits_on_its_process(meta: Any, now: Optional[float] = None) -> bool:
    """A running row that holds its process without acting: an accepted owner wait or warm sleep (``owner_wait`` in
    state ``waiting``) or a live ``in_slot_wait`` lease (``model_sleep.declare_in_slot_wait``). Every other row a
    busy slot holds acts, a launch claim whose row is not running yet included."""
    if not isinstance(meta, dict):
        return False
    wait = meta.get("owner_wait")
    if isinstance(wait, dict) and wait.get("state") == "waiting":
        return True
    leases, now = meta.get("active_operation_leases"), time.time() if now is None else now
    return isinstance(leases, dict) and any(
        isinstance(row, dict) and row.get("kind") == "in_slot_wait" and _number(row.get("until_ts")) > now
        for row in leases.values())


def acting(slot: Any, meta: Any, now: Optional[float] = None) -> bool:
    """A busy slot or projected launch acts unless its slot or running row says it waits on its process."""
    return bool(getattr(slot, "active_capacity", True) and not waits_on_its_process(meta, now))


def cold_sleeping(task: Any) -> bool:
    """A pending row paused for sleep holds no place at the scheduling soft cap."""
    return isinstance(task, dict) and isinstance(pause := task.get("_budget_pause"), dict) and pause.get("reason") == "sleep"


def acting_children(root_task_id: str, running: Iterable[Any]) -> int:
    """The acting subagents of one root (``OUROBOROS_MAX_ACTIVE_SUBAGENTS_PER_ROOT`` counts these): a child that
    waits on its process or sleeps without one does not act; a row chosen in this pass does."""
    from supervisor import workers

    now = time.time()
    return sum(1 for meta in running if isinstance(meta, dict) and isinstance(task := meta.get("task"), dict)
               and task.get("delegation_role") == "subagent" and str(task.get("root_task_id") or "") == root_task_id
               and root_task_id and acting(workers.WORKERS.get(meta.get("worker_id")), meta, now))


def typical_size(slots: Iterable[Any], live: Optional[list] = None) -> Tuple[Optional[int], str]:
    """``T`` and its basis: the mean of the live workers' own reports (both lanes, from their tasks' heartbeats),
    else this generation's last ``worker_ready`` size, else None (only the floor admits). ``live``: the live worker
    slots a caller already found (``loaded_load``), so no process is asked twice in one pass."""
    from supervisor import workspace_preparation
    from supervisor.worker_pool_lifecycle import is_worker_slot  # an inline executor's report is the server's size

    sizes = [report["rss_bytes"] for slot in (slots if live is None else live)
             if isinstance(report := getattr(slot, "rss", None), dict) and type(report.get("rss_bytes")) is int
             and (live is not None or is_worker_slot(slot) and slot.proc.is_alive())]
    if sizes:
        return sum(sizes) // len(sizes), "heartbeat_mean"
    if _READY["rss_bytes"] and _READY["generation"] is workspace_preparation.current_generation():
        return _READY["rss_bytes"], "worker_ready"
    return None, "unknown"


def view_job_size(slots: Iterable[Any]) -> int:
    """What a start takes while its memory view is read (``memory_view_job``): the largest peak a live worker's last job
    measured of itself, 0 before any ran. The job is gone when its read is, so no process's own size holds it: a
    measure of its own, beside the workers' typical size and never inside it."""
    from supervisor.worker_pool_lifecycle import is_worker_slot

    return max((job["bytes"] for slot in slots if (job := getattr(slot, "view_job", None))
                and job["pid"] in (None, slot.proc.pid) and is_worker_slot(slot) and slot.proc.is_alive()), default=0)


def _loaded(slot: Any) -> Optional[Dict[str, Any]]:
    """The report pricing this process. A real loaded reading qualifies it and dates its baseline.
    Later resident growth counts across handoffs. Only a peak baseline can use a larger lifetime peak."""
    loaded = getattr(slot, "loaded_rss", None)
    if not loaded or loaded["pid"] != getattr(slot.proc, "pid", None):
        return None
    best = loaded
    for report in (getattr(slot, "handoff_rss", None), getattr(slot, "resident_rss", None), getattr(slot, "rss", None)):
        if (report and report.get("pid") == loaded["pid"] and report["at"] > loaded["at"]
                and (report["rss_measure"] in RESIDENT or report["rss_measure"] == loaded["rss_measure"] == "peak")
                and report["rss_bytes"] > best["rss_bytes"]):
            best = report
    return best


def loaded_size(slot: Any) -> Optional[int]:
    report = _loaded(slot)
    return report["rss_bytes"] if report else None


def note_beat(slot: Any, report: Dict[str, Any]) -> None:
    """Under Q, for a verified macOS handoff. Vitals keep the latest beat of any kind.
    Keep the latest resident independently: a peak can arrive before or after that physical reading.
    On a handoff carry the previous estimate, with its actual timestamp so a later load supersedes it."""
    prior = getattr(slot, "rss", None)
    if not prior or prior.get("pid") != report["pid"] or report["at"] > prior["at"]:
        if prior and (prior.get("task_id"), prior.get("phase_generation")) != (
                report["task_id"], report["phase_generation"]):
            slot.handoff_rss = _loaded(slot)
        slot.rss = report
    resident = getattr(slot, "resident_rss", None)
    if (report["rss_measure"] in RESIDENT
            and (not resident or resident["pid"] != report["pid"] or report["at"] > resident["at"])):
        slot.resident_rss = report


def loaded_load(slots: Iterable[Any], running: Dict[str, Any]) -> Tuple[Optional[int], str, dict]:
    """macOS (#3397), under Q, asking each worker process once whether it lives: ``T`` and its basis, the mean loaded
    size of the live workers of both lanes (``LOADED``: a peak basis when any winning figure is a peak), else
    ``typical_size``'s answer marked a lower bound; and, for each live worker acting on a task without a loaded size,
    the bytes it already holds by a resident beat of that row's own handoff (0 for a lifetime ``peak``,
    another task's or another handoff's beat, or none, so its whole growth is charged) and whether that beat says its
    view job has ended. Booting slots count as starting, reaping ones are ending; idle spares and holders waiting on
    their process are not acting. A process that has just started looks small on macOS, so its size counts only after
    its first model call: it would let dozens of workers start at once."""
    from supervisor.worker_pool_lifecycle import is_worker_slot

    now, live = time.time(), [slot for slot in slots if is_worker_slot(slot) and slot.proc.is_alive()]
    sizes, residents = [], {}
    for slot in live:
        if report := _loaded(slot):
            sizes.append(report)
            continue
        tid = getattr(slot, "busy_task_id", None)
        row = running.get(tid)
        if (tid is None or getattr(slot, "booting", False) or getattr(slot, "reaping", False)
                or not acting(slot, row, now)):
            continue
        beat, job = getattr(slot, "rss", None), getattr(slot, "view_job", None)
        held = (beat and beat.get("pid") == slot.proc.pid and beat["rss_measure"] in RESIDENT
                and beat.get("task_id") == tid and isinstance(row, dict)
                and beat.get("phase_generation") == str(row.get("phase_generation") or ""))
        # The one reading that says what this handoff holds also says, by naming its job, that the job has ended.
        over = bool(held and job and (job["pid"], job["at"]) == (beat["pid"], beat["at"]))
        residents[id(slot.proc)] = (beat["rss_bytes"] if held else 0, over)
    if sizes:
        peak = any(report["rss_measure"] not in RESIDENT for report in sizes)
        return sum(report["rss_bytes"] for report in sizes) // len(sizes), LOADED[peak], residents
    typical, basis = typical_size(slots, live)
    return typical, f"{basis}_lower_bound" if typical else basis, residents


def admit(reading: Optional[Reading], counts: Dict[str, Any], slots: Iterable[Any], *, parked_now: int) -> int:
    """Under Q: how many new project processes may start, from ``counts`` (``pool_slot_counts``) and the pass's
    ``reading`` (None: not read, nothing starts; ``PROBE``: 1 when a reading could admit one). A real reading
    records its dated facts for publication; finiteness publishes its refusal even without a memory read."""
    from supervisor import workers
    from supervisor.worker_pool_lifecycle import is_project_slot, is_worker_slot, worker_ready

    slots = list(slots)
    cap, acting, booting = counts["max_workers"], counts["acting_worker_count"], counts["booting_count"]
    room = None if cap is None else cap - acting - counts["assignable_idle_workers"] - booting
    if parked_now and parked_now > sum(is_project_slot(slot) and is_worker_slot(slot) and worker_ready(slot) for slot in slots):
        _FACTS.clear()
        _FACTS.update(read_at=utc_now_iso(), status="not_read", starts_admitted=0, reason="worker_readiness_finiteness")
        return 0
    if _FACTS.get("reason") == "worker_readiness_finiteness":
        _FACTS.clear()
    if room is not None and room <= 0 or reading is None:
        return 0  # the owner's cap or a pass that has not read the machine
    if reading is PROBE:
        return 1
    floor = int(acting == 0 and booting == 0)
    boots = {id(slot.proc) for slot in slots if getattr(slot, "booting", False)}
    starting = len(boots)
    memory, residents, charge = reading.memory, None, None  # macOS: acting processes not sized loaded, their growth
    if memory is not None and memory.vm is not None:
        typical, basis, residents = loaded_load(slots, workers.RUNNING)
    else:
        typical, basis = typical_size(slots)
    job = view_job_size(slots)
    if memory is None:
        starts, why = max(floor, room if room is not None else int(starting == 0)), reading.unmeasured
    elif memory.pressure is True:
        starts, why = 0, "memory_pressure_critical"
    elif not typical:
        starts, why = floor, "worker_size_unknown"
    elif residents is not None and basis not in LOADED:  # a size before any load sizes no burst: the floor only
        starts, why = floor, "worker_size_unproven"
    else:
        # A start is its worker once loaded and, while it loads, the job that reads its view: a new start is charged
        # both, and so is each acting process not yet sized loaded, until its handoff's own beat says that job ended.
        size = typical + job
        growth = {key: max(0, (typical if over else size) - held) for key, (held, over) in (residents or {}).items()}
        charge = sum(growth.values())
        # Readiness or a loaded report does not replenish an earlier sample. A process moving
        # from booting to unsized spends one reservation, a different boot spends another.
        for key, cost in (growth | dict.fromkeys(boots, size)).items():
            reading.reservations[key] = max(cost, reading.reservations.get(key, 0))
        fits = (memory.admission_room_bytes - sum(reading.reservations.values())) // size
        starts, why = max(floor, fits), "memory_room" if fits > 0 else "memory_full"
    starts = starts if room is None else min(starts, room)
    if reading.initial_starts is not None:
        starts = min(starts, reading.initial_starts)
    _FACTS.clear()
    _FACTS.update({
        "read_at": reading.at, "status": "unknown" if memory is None else "measured",
        "total_bytes": memory and memory.total_bytes, "available_bytes": memory and memory.available_bytes,
        "admission_available_bytes": memory and memory.admission_bytes,
        "reserve_bytes": memory and memory.reserve_bytes,
        "pressure": memory and {True: "critical", False: "not_critical"}.get(memory.pressure, "unknown"),
        "typical_worker_bytes": typical, "typical_basis": basis, **({"view_job_bytes": job} if job else {}),
        "starting_processes": starting,
        "starts_admitted": starts, "reason": why,
        **({} if residents is None else {"unsized_processes": len(residents),
                                         **({} if charge is None else {"unsized_charge_bytes": charge})})})
    if reading.measurement is not None:
        _FACTS["vm_measurement"] = reading.measurement  # diagnostic VM rates/compressor counts for operators
    return starts


def facts() -> Dict[str, Any]:
    """Under Q: dated admission facts, including finiteness without a memory read (``{}`` before the first)."""
    return dict(_FACTS)


def status_words() -> str:
    """The last dated admission in the owner's words for /status (``supervisor.state.status_text``); "" before any.
    Takes Q for the read; under a confirmed critical verdict it says that queued work waits and how it ends."""
    from supervisor.queue import _queue_lock

    with _queue_lock:
        memory = facts()
    if not memory.get("read_at"):
        return ""
    if memory.get("reason") == "memory_pressure_critical":
        return (f"memory_admission: no new project process starts: the kernel reports critical memory pressure (read "
                f"{memory['read_at']}); queued work that needs one waits and starts by itself once a reading is not "
                "critical; Stop ends a queued task")
    detail = ""
    if (isinstance(memory.get("admission_available_bytes"), int)
            and isinstance(memory.get("available_bytes"), int)
            and isinstance(memory.get("reserve_bytes"), int)):
        detail = (f"; admission_available={memory['admission_available_bytes'] / 2 ** 30:.1f} GiB, "
                  f"available={memory['available_bytes'] / 2 ** 30:.1f} GiB, "
                  f"reserve={memory['reserve_bytes'] / 2 ** 30:.1f} GiB")
    return (f"memory_admission: {memory.get('starts_admitted')} new project process(es) admitted "
            f"({memory.get('reason')}), kernel pressure {memory.get('pressure') or 'not read'} "
            f"(read {memory['read_at']}{detail})")


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0
