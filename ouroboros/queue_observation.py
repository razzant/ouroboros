"""Read queue documents by file identity. Readers expand shared task values and take the rows' heartbeats, model
calls and waits and the pool counts from the generation-matched snapshot stamp. The dispatch document certifies
itself. A boot restore reads the saved snapshot by kind of failure instead (``read_saved_queue``) and keeps a damaged
one's exact bytes beside it before anything may replace it (``set_aside_damaged``)."""
import errno
import json
import os
import pathlib
import threading
import time
from typing import Any, Callable, Dict, NamedTuple, Optional

from ouroboros.contracts.schema_versions import SCHEMA_VERSION_KEY
from ouroboros.shared_values import SHARED_KEY, SharedValueMissing, token_digest
from ouroboros.utils import file_identity, fsync_folder, read_json_dict

_sleep = time.sleep  # the admission contention sleeper, independent of the snapshot observation clock

#: ``SHARED_KEY`` (``shared_values``) names the publisher's table of shared task values and a row's reference into it.
#: A ``queue.alive`` stamp older than this proves no live supervisor to its readers (``task_status``);
#: the publisher refreshes it well inside this bound.
QUEUE_ALIVE_FRESH_SEC = 10.0
#: The pool's counts (``queue_publication._pool_counts``). They move with every boot, retirement and reap,
#: with no row changing, so the certificate carries them (``queue.alive`` ``pool``) and a document keeps them as
#: of its own write; ``load_queue_document`` gives its readers the certified ones.
POOL_COUNT_KEYS = ("max_workers", "worker_total", "parked_worker_count", "busy_worker_count",
                   "acting_worker_count", "booting_count", "reaping_count", "retiring_count",
                   "assignable_idle_workers", "lane_carrier_total", "memory_admission")

_CACHE: Dict[pathlib.Path, tuple] = {}  # path -> (identity, expanded document)
_CACHE_LOCK = threading.Lock()


def queue_stamp(document: dict, *, boot: bool = False) -> dict:
    # Boot can recover an older release's snapshot; live readers need its publisher.
    if boot and "generation" not in document:
        return document
    stamp = document.get("_queue_alive") or {}
    return stamp if document.get("generation") and document["generation"] == stamp.get("generation") else {}


class PriorPool:
    def __init__(self, root: pathlib.Path):
        self.root, self.host_pid = root, os.getpid()
        self.ended = threading.Event()
        # Only this boot's permission lives here. Waiting Stops stay in cancel_intents.
        self.providerless_hold: Optional[Callable[[], bool]] = None

    def owned_here(self) -> bool:
        from supervisor import queue

        return self.host_pid == os.getpid() and (not queue.INITIALIZED or queue.is_queue_owner())


_PRIOR_POOL: Optional[PriorPool] = None


def bind_prior_pool(root: Optional[pathlib.Path]) -> None:
    """Each server lifespan and each queue restore starts with a fresh, unconfirmed exit."""
    global _PRIOR_POOL
    _PRIOR_POOL = PriorPool(root) if root is not None else None


def prior_pool(root: Any = None) -> Optional[PriorPool]:
    """The host binds the check before serving, without importing or initializing the queue."""
    pool = _PRIOR_POOL
    if pool is None or root is None:  # the publisher under Q asks about its own pool
        return pool
    from ouroboros.terminal_time import same_drive

    bound = same_drive(pool.root, root)
    if bound is None or pool is not _PRIOR_POOL:
        raise ValueError("queue drive identity unconfirmed")
    return pool if bound else None


def prior_workers_ended(root, document: Optional[dict] = None) -> Optional[bool]:
    """None for a standalone or legacy queue, False while a prior worker may still write.
    The server knows its own boot even before queue init. Other readers see
    the check on the matching certificate. Stop requires the server itself."""
    try:
        prior = prior_pool(root)
    except ValueError:
        return False
    if prior is not None and prior.owned_here():
        return prior.ended.is_set()
    stamp = queue_stamp(document) if document is not None else {}
    if "prior_workers_ended" in stamp:
        return stamp["prior_workers_ended"] is True
    return None if prior is None else False


def pool_observation_status(document: dict) -> str:
    """``unknown`` when the publisher could not measure its pool (``queue_publication._pool_counts``), else
    ``observed``. A document from before the status existed is unknown only when its disablement says
    ``unknown``: that publisher's failed measurement wrote zeros, which are no count."""
    status = document.get("pool_observation_status")
    if status is None:
        return "unknown" if document.get("worker_pool_disabled_reason") == "unknown" else "observed"
    return "observed" if status == "observed" else "unknown"


def shared_value_slots(document: dict):
    """The same reference positions for the writer and reader: task fields and immediate metadata values."""
    for lane in ("pending", "running"):
        for row in document.get(lane) or []:
            task = row.get("task") if isinstance(row, dict) else None
            if not isinstance(task, dict):
                continue
            for key, value in task.items():
                if key == "metadata" and isinstance(value, dict):
                    yield from ((value, name, item) for name, item in value.items())
                else:
                    yield task, key, value


def expand_shared(document: dict) -> dict:
    """Resolve every ``{"$shared": address}`` in the rows from the document's own table, in place.

    A reference the table does not answer raises ``SharedValueMissing``. An old writer could also put a
    literal in that position; this reader never guesses what missing reference bytes meant.
    """
    shared = document.pop(SHARED_KEY, None)
    if not isinstance(shared, dict):
        return document

    for container, key, item in shared_value_slots(document):
        if digest := token_digest(item):
            try:
                container[key] = shared[digest]
            except KeyError:
                raise SharedValueMissing(digest, "queue document") from None
    return document


def _parsed(path: pathlib.Path, *, fresh: bool) -> Optional[dict]:
    """The expanded document of ``path``: the cached one while the file identity holds, else re-read.

    ``fresh`` returns an unshared copy (a restore mutates what it reads) and caches nothing. The identity
    carries the change time, so a withdrawn read permission is re-read; a failed read drops the cached one.
    """
    try:
        identity = file_identity(os.stat(path))
    except OSError:
        identity = None
    if not fresh and identity is not None:
        with _CACHE_LOCK:
            cached = _CACHE.get(path)
        if cached is not None and cached[0] == identity:
            return cached[1]
    try:
        document = read_json_dict(path)
        if document is None:
            raise ValueError(path)
        if path.name == "queue_snapshot.json":
            from supervisor.work_stop_migration import FORMAT_KEY

            # A stamped document that cannot speak the queue's format cannot testify that any task is absent; an
            # unstamped legacy projection is tolerated in the form of what it names (``_misshapen``).
            stamped = SCHEMA_VERSION_KEY in document or FORMAT_KEY in document
            if queue_form(document) if stamped else _misshapen(document):
                raise ValueError(path)
        expand_shared(document)
    except (OSError, ValueError):
        with _CACHE_LOCK:  # an unreadable document is unknown, never an older reading
            _CACHE.pop(path, None)
        return None
    if fresh:
        return document
    if identity is not None:
        with _CACHE_LOCK:
            _CACHE[path] = (identity, document)
    return document


def _view(document: dict) -> dict:
    """A reader's own copy of the row structure; the task values below stay shared with the cache."""
    view = dict(document)
    for lane in ("pending", "running"):
        rows = document.get(lane)
        if isinstance(rows, list):
            view[lane] = [{**row, "task": dict(row["task"])} if isinstance(row, dict) and isinstance(row.get("task"), dict)
                          else (dict(row) if isinstance(row, dict) else row) for row in rows]
    for key in ("acceptance_fences", "budget_root_fences", "roots"):
        if isinstance(document.get(key), list):
            view[key] = [dict(row) if isinstance(row, dict) else row for row in document[key]]
    return view


def load_queue_document(drive_root, name="queue_snapshot.json", *, fresh: bool = False) -> dict:
    """The published document with its matching liveness stamp and derived run-time facts.

    Shared task values are expanded; the returned structure is the caller's to annotate
    (rows and task dicts are copies; the values below them are shared with the reader
    cache unless ``fresh``, which parses an unshared copy for a reader that mutates deeply).
    """
    path = pathlib.Path(drive_root) / "state" / name
    document = _parsed(path, fresh=fresh)
    if document is None:
        return {"_snapshot_missing" if _absent(path) is None else "_snapshot_invalid": True}
    document = document if fresh else _view(document)
    if name != "queue_snapshot.json":
        return document
    try:
        alive = read_json_dict(path.parent / "queue.alive")
    except OSError:
        alive = None  # no liveness proof; the snapshot's task rows are still readable
    return _annotated(document, alive)


def _sound_waits(waits: Any) -> bool:
    """Whether every entry holds exactly a model call and the names of the works waited for: another key would replace a
    row's own facts, a missing or misshapen one would hide a live reader."""
    return isinstance(waits, dict) and all(
        isinstance(facts, dict) and facts.keys() == {"model_request", "awaits"} and isinstance(facts["model_request"], dict)
        and isinstance(facts["awaits"], list) and all(isinstance(name, str) for name in facts["awaits"])
        for facts in waits.values())


def _annotated(document: dict, alive: Any) -> dict:
    """The snapshot with its liveness stamp and the run-time facts derived from it. A certificate whose heartbeats or pool
    are no map (``queue_publication._certify`` writes maps) or whose waits are not what ``published_waits`` writes is
    damaged or foreign: it dates nothing (#5136) and says nothing of any row. One from before the waits names none."""
    document["_queue_alive"] = alive if (isinstance(alive, dict) and _sound_waits(alive.get("row_waits", {})) and all(
        isinstance(alive.get(key, {}), dict) for key in ("heartbeats", "pool"))) else {}
    from ouroboros.model_wait import execution_elapsed_seconds, quota_waited_seconds

    stamp = queue_stamp(document)
    pool = stamp.get("pool")
    if isinstance(pool, dict) and pool_observation_status(document) == "observed":
        # The certificate's counts are as of its stamp, the document's as of the document's own write.
        document.update((key, pool[key]) for key in POOL_COUNT_KEYS if key in pool)
    heartbeats, waits = stamp.get("heartbeats") or {}, stamp.get("row_waits") or {}
    now = time.time()
    for row in document.get("running") or []:
        if not isinstance(row, dict):
            continue
        started = row.get("started_at") or 0
        started = started if isinstance(started, (int, float)) else 0
        row_id = str(row.get("id") or "")
        heartbeat = heartbeats.get(row_id)
        row.update(waits.get(row_id) or {})  # its own model call and the works it waits for, nothing else
        row.update(runtime_sec=round(max(0.0, now - started), 2) if started > 0 else 0.0,
                   quota_wait_sec=quota_waited_seconds(row, now), execution_sec=execution_elapsed_seconds(row, now),
                   heartbeat_lag_sec=round(max(0.0, now - heartbeat), 2) if isinstance(heartbeat, (int, float)) and heartbeat > 0 else None)
    return document


class SavedQueue(NamedTuple):
    """What a boot restore found at ``state/queue_snapshot.json`` (``read_saved_queue``).

    ``status``: ``ok`` (``document`` as ``load_queue_document(fresh=True)`` gives it), ``missing`` (a confirmed
    absence), ``unreadable`` (the snapshot or its certificate failed to read, or changed while read: a later look
    may succeed), ``damaged`` (the same bytes twice and no queue document: ``raw`` holds them), ``ambiguous`` (an
    unresolved reference from a writer that could also store literals there), or ``newer`` (an incompatible later
    schema). ``detail``: the failure as read, for the record."""
    status: str
    document: Dict[str, Any]
    raw: bytes = b""
    detail: str = ""


_DAMAGE_RECHECK_SEC = 0.1  # a foreign writer's bytes still in flight differ at the second read: no damage yet


def read_saved_queue(drive_root, *, schema_version: int, with_liveness: bool = True) -> SavedQueue:
    """The saved queue as a boot restore must decide it: a file it could not read is never an empty queue (#5136).
    A damaged or absent certificate (``queue.alive``) leaves the document uncertified. Boot checks task envelope
    addresses before they can mask a saved pause. Source retention (``with_liveness=False``) reads ownership
    evidence only: naming a task does not require a routable chat or a publisher's heartbeat."""
    path = pathlib.Path(drive_root) / "state" / "queue_snapshot.json"
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return _absent(path) or SavedQueue("missing", {"_snapshot_missing": True})
    except OSError as exc:
        return SavedQueue("unreadable", {}, detail=_failed(path, exc))
    try:
        document, problem = _decoded(raw)
    except SharedValueMissing as exc:
        return SavedQueue("ambiguous", {}, detail=f"state/{path.name}: {exc}")
    if with_liveness and not problem:
        problem = _unaddressable_task(document)
    if problem:
        time.sleep(_DAMAGE_RECHECK_SEC)
        try:
            same = path.read_bytes() == raw
        except OSError as exc:
            return SavedQueue("unreadable", {}, detail=_failed(path, exc))
        if not same:
            return SavedQueue("unreadable", {}, detail=f"state/{path.name}: changed while it was read")
        from supervisor.work_stop_migration import FORMAT_KEY, FORMAT_VERSION

        newer = [f"{key} {document[key]}, this version reads {known}" for key, known in (
            (SCHEMA_VERSION_KEY, schema_version), (FORMAT_KEY, FORMAT_VERSION)) if isinstance(document, dict)
            and type(document.get(key)) is int and document[key] > known]  # either stamp: a later writer's queue
        if newer:
            return SavedQueue("newer", {}, detail=f"state/{path.name}: {'; '.join(newer)}; {problem}")
        return SavedQueue("damaged", {}, raw, f"state/{path.name}: {problem}")
    if not with_liveness:
        return SavedQueue("ok", document)
    alive_path = path.parent / "queue.alive"
    try:
        alive = json.loads(alive_path.read_bytes().decode("utf-8"))
    except FileNotFoundError:
        if (failure := _absent(alive_path)) is not None:
            return failure
        alive = {}
    except OSError as exc:
        return SavedQueue("unreadable", {}, detail=_failed(alive_path, exc))
    except ValueError:
        alive = {}
    return SavedQueue("ok", _annotated(document, alive))


def _unaddressable_task(document: dict) -> str:
    """Check expanded envelopes; an old RUNNING row with only an outer id can still be fenced."""
    for lane in ("pending", "running"):
        for index, row in enumerate(document[lane], 1):
            task = row.get("task")
            if lane == "running" and task in (None, {}) and row.get("id"):
                continue  # the publisher also writes {} for a slot with no task envelope
            if not isinstance(task, dict) or not task.get("id"):
                return f"{lane} row {index} has no task.id"
            if task.get("chat_id") in (None, "") and not (
                    lane == "pending" and isinstance(task.get("_terminalization_retry"), dict)):
                return f"{lane} row {index} has no task.chat_id"
    return ""


def queue_form(document: Any) -> str:
    """What keeps a parsed JSON value from being a queue document this version reads, ``""`` when nothing does. Every
    writer, the first included, saved both lanes as lists of rows, each pending one with its task, and its own keys
    only in their form: a stop format this version reads (only an unstamped document is converted,
    ``work_stop_migration``), a shared table as a map, never a reader's mark. Whatever its stamp, another shape is
    never an empty queue. Pure and unexpanded, for the custody decision a publication asks too (#5136)."""
    from supervisor.work_stop_migration import FORMAT_KEY, reads_stop_format

    if not isinstance(document, dict):
        return f"a JSON {type(document).__name__}, not an object"
    lanes = [lane for lane in ("pending", "running") if not isinstance(document.get(lane), list) or not all(
        isinstance(row, dict) and (lane == "running" or isinstance(row.get("task"), dict)) for row in document[lane])]
    form = {FORMAT_KEY: reads_stop_format(document), SHARED_KEY: isinstance(document.get(SHARED_KEY), dict),
            "_snapshot_invalid": False, "_snapshot_missing": False}
    problems = [f"no list of queue rows in {' and '.join(lanes)}"] if lanes else []
    problems += [f"{key} {document[key]!r:.40}" for key, written in form.items() if key in document and not written]
    return "; ".join(problems)


def _misshapen(document: dict) -> bool:
    """A passive legacy projection may omit one lane or a row's task, but must name at least one lane.
    Broken lanes, shared tables and reader marks testify to nothing (#5136)."""
    lanes = document.keys() & {"pending", "running"}
    return not lanes or any(not isinstance(document[lane], list) or not all(
        isinstance(row, dict) for row in document[lane]) for lane in lanes) or not isinstance(
        document.get(SHARED_KEY, {}), dict) or "_snapshot_invalid" in document or "_snapshot_missing" in document


def _decoded(raw: bytes) -> tuple:
    """``(document, problem)``: the expanded queue document and ``""``, or what keeps these bytes from being one
    (``queue_form``; with whatever parsed as an object, for its schema stamp)."""
    try:
        document = json.loads(raw.decode("utf-8"))
    except ValueError as exc:  # bad UTF-8 and bad JSON alike
        return None, f"{type(exc).__name__}: {exc}"
    if problem := queue_form(document):
        return (document if isinstance(document, dict) else None), problem
    return expand_shared(document), ""


def _absent(path: pathlib.Path) -> Optional[SavedQueue]:
    """None once ``path`` is confirmed absent; else the unreadable verdict that says why it is not."""
    from ouroboros.installation_stop import confirm_absent

    try:
        confirm_absent(path)
    except OSError as exc:
        return SavedQueue("unreadable", {}, detail=_failed(path, exc))
    return None


def _failed(path: pathlib.Path, exc: OSError) -> str:
    code = errno.errorcode.get(exc.errno or 0, "")
    return f"state/{path.name}: {type(exc).__name__}{f' ({code})' if code else ''}"


def set_aside_damaged(drive_root, raw: bytes) -> str:
    """Keep a damaged snapshot's exact bytes under a new name beside it and return that name once they read back
    equal, the copy and its folder entry synced as far as the platform syncs them (``utils.fsync_folder``: a failed
    folder sync fails the copy, so the original is not replaced on it). Never replaces a file; a failed copy leaves
    none behind and raises ``OSError``."""
    state = pathlib.Path(drive_root) / "state"
    stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0)
    for seq in range(100):
        name = f"queue_snapshot.corrupt-{stamp}{f'.{seq}' if seq else ''}.json"
        try:
            fd = os.open(state / name, flags, 0o600)
        except FileExistsError:
            continue
        try:
            try:
                view = memoryview(raw)
                while view:
                    if not (wrote := os.write(fd, view)):
                        raise OSError(errno.EIO, "the kept copy stopped growing", name)
                    view = view[wrote:]
                os.fsync(fd)
            finally:
                os.close(fd)
            fsync_folder(state)
            if (state / name).read_bytes() != raw:
                raise OSError(errno.EIO, "the kept copy reads back different", name)
        except BaseException:
            try:
                (state / name).unlink()
            except OSError:
                pass
            raise
        return name
    raise FileExistsError(errno.EEXIST, "no free name for the kept copy", str(state))


def valid_dispatch_facts(document):
    rows = document.get("budget_root_fences")
    members = document.get("members", {})
    return (isinstance(rows, list) and all(isinstance(row, dict) for row in rows)
            and isinstance(members, dict) and all(isinstance(member, dict) for member in members.values()))


def dispatch_projection(snapshot: dict) -> dict:
    """The writer's exact dispatch facts, also for comparison with a saved, expanded snapshot.

    Dispatch has its own generation. Only the fence and member content ties it to a snapshot.
    The writer publishes nulls in task envelopes, but a reader of a member tests key presence.
    """
    fences = snapshot["budget_root_fences"]
    fenced = {str(row.get("root_task_id") or "") for row in fences}
    members = {}
    for lane in ("pending", "running"):
        for row in snapshot[lane]:
            task = row["task"]
            if str(task.get("root_task_id") or task.get("id") or "") not in fenced:
                continue
            member = {key: task[key] for key in ("id", "_budget_pause", "_continuation_prepared")
                      if task.get(key) is not None}
            for key, fields in (("_budget_pause_hold", ("reason", "release")),
                                ("_owner_wait_resume", ("refusal",)), ("_working_recovery", ("refusal",)),
                                ("_resume_selection", ("fence_id", "refusal")),
                                ("_budget_pause_resume", ("pause_id", "grant_id", "authority", "root_fence_id",
                                                         "selected_by", "selection_door", "root_grant_id",
                                                         "root_resume_generation"))):
                if task.get(key) is not None:
                    value = task[key]
                    member[key] = {k: value[k] for k in fields if k in value} if isinstance(value, dict) else value
            members[str(task.get("id") or "")] = member
    return {"budget_root_fences": fences, "members": members}


def dispatch_probe(drive_root):
    """A generated dispatch document stands from its atomic replacement."""
    document = load_queue_document(drive_root, "queue_dispatch.json")
    return document if isinstance(document.get("generation"), str) and document["generation"].strip() else None
