"""``/api/state``'s display publication: one producer and one encoded body per revision (cost law L6).

Every ``GET /api/state`` used to run the whole census (a queue copy under Q, a hot-fact snapshot, strict
document loads, usage reads, every held custody run, the project registry) in the default executor,
with no single-flight; a client that gave up left its build running and its retry started another.

Now the serving app holds ONE publication of its data root. A request with no refresh in flight starts one executor job
that probes the revision (``probe``: cheap reads) and, only when it differs from the held
publication's, produces the body (``gateway/state.py:_state_snapshot`` plus ``produced_fields``) and
encodes it once. Requests that arrive meanwhile await that same job; a cancelled waiter leaves without
starting anything, and the shared job finishes for the others (a thread is never abandoned midway;
its publication serves the next reader). Readers who joined after the job's reads began may postdate a failed read
it reports (a Retry): they share one later job, once. A committed settings receipt invalidates this app's publisher
before the save answers. A reader arriving after that receipt waits for a publication begun after it: an older flight
finishes once, then those readers share one replacement. This in-memory revision adds no reads or durable state;
ordinary file probes still discover writes made outside this app. It prevents post-save confirmation from reading
pre-save values even when the browser correctly retired its own older requests.

The revision is read BEFORE the production, so a body is never older than its key (a change landing
mid-production makes the next probe differ: one more production, never a stale body kept):

``queue``    the queue's revision (``supervisor.queue_publication.queue_revision``, bumped under Q by every
             mark, so a change is seen before the tick publishes it), the PENDING/RUNNING ids and
             each RUNNING row's live model activity, which the documents do not carry;
``stores``   ``meta.commit_seq`` of the data root's current store and of the last production's
             owned auxiliary stores (a task's ``budget_drive_root``); ``usage`` the usage ledger's
             ``publication_marker`` of the same roots, its count of local days and the local day now;
``dialogue`` the file, both stream ends and the revisions of changes outside append, in one snapshot;
``bindings`` ``projects_registry.bindings_revision`` (the bindings' store revision and the registry file: the census names Projects too);
``files``    the identities of ``state.json`` (and its last-good copy), ``settings.json`` and the
             evolution campaign; ``places`` those of the place store and the link registry, which the
             consciousness state line reads (a linked Ouroboros that may start work names the switch's Off);
             ``checkout`` the runtime checkout's identity and, when another tree, that of the checkout the builtin
             interface's ``web/`` resolves into, observed once per refresh for the key and the body alike;
``window_preview`` the identity of the folder with the window previews' sockets (``window_preview.directory``): a
             session's socket appearing or going moves this folder and no store, and the cards' ``window_previews``
             are read from it (``window_preview.attach_offers``);
``live``     the in-memory census inputs no revision covers: the direct turns (``_direct_turns_source``,
             the one seam for their source), the post-task owners still running, the money limit in force with the
             month it counts (``settings.json``'s stamp covers a save, not an environment or run-cap answer);
``model_routing_catalog`` the live extension model routers and tools, using one detached catalog for the key and
             body rather than reloading extensions or rereading routing settings on a warm poll;
``presence`` the live Presence authors' witnesses (``conversation_lease.live_presence_roots``, observed once per
             refresh for the key and the body alike): who holds one, and whether every held one could be read (a
             released unreadable one makes the census whole again), and the cancel intents
             (``state/cancel_intents.json``): a recorded Stop a live turn has not taken yet is its work's
             ``stop_requested``, which no queue or store revision announces.
``panic_recovery_ready`` whether task startup and saved queue custody were established before the census, and if not why
             (``_panic_queue_state``): an unreadable saved queue is a different publication from an unowned one.
``consciousness_stop_here`` the serving clock's local veto, which still changes when saving Stop fails.
``consciousness_allowance`` the 24 h window the serving clock shows now: this look, not a new body, refreshes a due one.

A component that cannot prove itself unchanged (a registry file written within the clock tick, a
service file likewise) makes the key unequal to every other, so it is never reused. The same holds when the census
or a current, usage or dialogue revision probe failed (``census_reusable``, #4788): a failed probe says nothing about
what a later production can read, even when two probes fail in the same way. A gap covered by the revision
(a turn not written yet, a send proved malformed), or a stable refusal of another install's payer, can be reused.

Process facts (uptime, workers, supervisor readiness, the boot document, served UI, runtime/context/
safety modes, effort range) are assembled per request without I/O and spliced in front of the encoded
body; ``task_bindings`` follows the request's ``bindings_since``, compared with the map's own digest (``map_revision``). ``boot.jobs`` is the store's job rows
as the last production read them: the in-memory value ``/api/health`` serves without a store read.

Display only: no mutation authority is derived from a publication (every door re-reads its own);
its generation and age ride the response headers. A parked deadline bounds reuse on the ordinary state poll;
other clock-only wording (consciousness due) refreshes at the next revision move.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import pathlib
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Tuple

from ouroboros import utils
from ouroboros.store_access import published_dialogue_reads

log = logging.getLogger(__name__)

GENERATION_HEADER = "X-Ouroboros-State-Generation"
AGE_HEADER = "X-Ouroboros-State-Age"


@dataclass(frozen=True)
class Publication:
    """One produced display body and the revision it was produced at."""

    key: Tuple[Any, ...]
    generation: int
    published_at: float
    body: bytes  # the encoded JSON object of every produced field
    bindings: bytes  # the encoded task_bindings map
    bindings_revision: str
    roots: frozenset = frozenset()  # other data roots this production read: the next probe stamps them too
    jobs: Dict[str, Any] = field(default_factory=dict)  # the store's named-job rows this production read
    settings_revision: int = 0  # acknowledged app writes preceding this production
    member_run_activity: dict = field(default_factory=dict)  # addressed observer facts used by nested cards
    panic_recovery_complete: bool = False  # complete census, measured after task and queue readiness
    panic_recovery_reason: Optional[str] = "not_ready"  # why not complete (None when complete): see _panic_queue_state
    park_clock_range: tuple[float | None, float | None] = (None, None)
    builtin_revision: Optional[str] = None  # ``served_ui.revision`` as this production read it; None: no ServedUI
    census_reusable: bool = True  # Only a complete observation of its dependencies can certify the next read.

    def covers_clock(self, now: float) -> bool:
        lower, upper = self.park_clock_range
        return (lower is None or lower <= now) and (upper is None or now < upper)


def encode(value: Any) -> bytes:
    """Compact UTF-8 JSON with POSIX name bytes escaped and non-finite numbers refused."""
    text = utils.json_dumps_utf8(value, ensure_ascii=False, allow_nan=False, indent=None, separators=(",", ":"))
    return text.encode("utf-8")


def wire_bindings(bindings: Any) -> Dict[str, Dict[str, Any]]:
    """The bindings map as a reader receives it: each bound task's Project id and room, without the Project's name.
    The server's own map keeps the name for the census rows that show it; a reader opens only the id, and a name in
    every entry made each rename a new map for every reader and tied the map's revision to the registry."""
    return {str(task): {key: value for key, value in row.items() if key != "project_name"}
            for task, row in (bindings if isinstance(bindings, dict) else {}).items() if isinstance(row, dict)}


def map_revision(bindings: Any) -> str:
    """The revision a reader holds its ``task_bindings`` map by: a digest of the bytes it was sent. The map itself
    names its revision, so it stands while those bytes would be the same, whatever else was written meanwhile (a
    Project touched, the serving process restarted), and it moves exactly when a reader's map would differ."""
    return hashlib.sha256(encode(bindings)).hexdigest()[:16]


def response_body(publication: Publication, live: Dict[str, Any], *, bindings_unchanged: bool) -> bytes:
    """The response bytes: the request's bindings answer and the per-request process facts (``live``) in front of
    the publication's encoded fields. Both sides always hold fields and their keys never meet (``produced_fields``
    owns the rest), so the join is the bytes of one object; no produced byte is decoded or encoded again."""
    head = encode({**live, "task_bindings_unchanged": bool(bindings_unchanged)})
    bindings = b"null" if bindings_unchanged else publication.bindings
    return b'{"task_bindings":' + bindings + b"," + head[1:-1] + b"," + publication.body[1:]


# ---- the revision ------------------------------------------------------------------------------

def _unprovable() -> object:
    """A component that cannot prove itself unchanged: a fresh object equals no other key."""
    return object()


def _queue_revision(folder_waits: Optional[dict] = None) -> Tuple[Any, ...]:
    """The queue's revision, the live ids, each RUNNING row's model activity, sent attempt context, lead, tier receipt
    and Preparing phase/reason (in-memory facts the documents omit), and the admission reservations (id and
    token: one withholds an expired park's Close offer, and its arrival or release moves no document). A work's Standard
    retry is its stored row's, which the store revision covers. Read without Q: ``list()``/``dict()`` copy a dict or
    list whole."""
    from supervisor import queue
    from supervisor.queue_publication import queue_revision
    from supervisor.task_model_wait import connection_wait

    pending = [str(task.get("id") or "") for task in list(queue.PENDING) if isinstance(task, dict)]
    running = []
    for task_id, meta in list(queue.RUNNING.items()):
        meta = meta if isinstance(meta, dict) else {}
        attempt = meta.get("attempt")
        wait = dict(meta.get("_placement_folder_wait") or {})
        if folder_waits is not None and wait:
            folder_waits[str(task_id), attempt] = wait
        live = [(meta.get("active_llm_call") or {}).get("model_activity"), *(meta.get(key) for key in (
            "context_attempt", "lead", "_lead_request_id", "processing_last")), wait, connection_wait(meta)]
        running.append((str(task_id), attempt, json.dumps(live, sort_keys=True, default=str),
                        str(meta.get("turn_phase") or "")))
    reserved = tuple(sorted((str(tid), str(token)) for tid, token in dict(queue.ADMISSION_RESERVATIONS).items()))
    return (queue_revision(), tuple(pending), tuple(running), reserved)


def _store_revision(root: str) -> Any:
    from ouroboros import store

    try:
        with store.open_store(root, write=False) as txn:
            return txn.revision()
    except Exception:
        return None


def _usage_revision(root: str) -> Any:
    """The ledger's marker and what moves the month's facts without a write of a call: a count of the days that runs,
    lands or fails, and the local day itself (at midnight a day is complete, on the first the month is another one)."""
    from ouroboros import store, usage_store
    from ouroboros.budget_period import day_key
    from ouroboros.store_access import published_usage_reads
    from ouroboros.usage_days import count_runs, zone_in_force

    try:
        if published_usage_reads() and store.file_identity(pathlib.Path(root) / usage_store.STORE_REL) is None:
            return ()  # An absent ledger is not a failed marker read; publication changes the key.
        with usage_store.read(root, allow_stale=True) as txn:
            days = txn.days_meta()
            return (*txn.marker(), (days or {}).get("counted"), count_runs(days), day_key(time.time(), zone_in_force(days)))
    except Exception:
        return None


def _owned_dependencies(roots, primary: str, *, previously_owned: bool = False) -> tuple[frozenset[str], bool]:
    """Deduplicate stores by identity without changing the spelling their readers acquire under."""
    from ouroboros.install_identity import StoreForeign, check_store_root

    owned, seen = set(), {pathlib.Path(primary).resolve(strict=False)}
    verified = True
    for root in dict.fromkeys(map(str, roots)):
        try:
            identity = pathlib.Path(root).resolve(strict=False)
            if identity in seen:
                continue
            seen.add(identity)
            check_store_root(root, write=False)
        except StoreForeign:
            if previously_owned:
                verified = False  # The held body may have read it while it was ours.
        except (OSError, RuntimeError, ValueError):
            verified = False
        else:
            owned.add(root)
    return frozenset(owned), verified


def _ledger_revisions(primary: str, roots) -> tuple:
    """Probe published usage and auxiliary stores within one display allowance, not a wait per store."""
    from ouroboros.store_access import published_transactions
    from ouroboros.usage_store import published_display_reads

    owned, verified = _owned_dependencies(roots, primary, previously_owned=True)
    stores = [(primary, _store_revision(primary))]
    with published_transactions(), published_display_reads():
        usage = [(primary, _usage_revision(primary))]
        for root in sorted(owned):
            stores.append((root, _store_revision(root)))
            usage.append((root, _usage_revision(root)))
    return (("stores", tuple(stores) if verified and all(value is not None for _, value in stores) else None),
            ("usage", tuple(usage) if all(value is not None for _, value in usage) else None))


def _dialogue_revision(root: str) -> Any:
    """Appends already advance next_seq, including a change below another room's maximum.
    Only keyed reads. A confirmed empty root has its own key, a failed observation has none."""
    from ouroboros import dialogue_store as ds, room_messages, store
    from ouroboros.installation_stop import confirm_absent

    try:
        path = ds.path(root)
        identity = store.file_identity(path)
        if identity is None:
            if ds.holds_dialogue_files(root, strict=True):
                return None
            confirm_absent(path)
            return ()
        with ds.transaction(root, write=False, existing_only=True) as conn:
            ends = tuple(conn.execute("SELECT next_seq FROM streams WHERE stream=?", (stream,)).fetchone()[0]
                         for stream in ds.STREAMS)
            marks = tuple(ds._meta(conn, key) for key in ("created_at", "chat_text_revision", ds.STATE_REVISION,
                                                          room_messages.GENERATION_KEY, room_messages.REVISION_KEY))
        return (identity, ends, marks) if store.file_identity(path) == identity else None
    except Exception:
        return None


def _bindings_revision(root: str) -> Any:
    from ouroboros.projects_registry import bindings_revision

    try:
        return bindings_revision(root) or _unprovable()
    except Exception:
        return _unprovable()


def _file_stamps(paths) -> Tuple[Any, ...]:
    """The identity of each service file the body reads; one changed within the clock tick proves nothing."""
    started, stamps = time.time_ns(), []
    for path in paths:
        try:
            info = pathlib.Path(path).stat()
        except FileNotFoundError:
            stamps.append(None)
            continue
        except OSError:
            stamps.append(_unprovable())
            continue
        if max(info.st_mtime_ns, info.st_ctime_ns) >= started - utils._RACY_NS:
            return (_unprovable(),)
        stamps.append(utils.file_identity(info))
    return tuple(stamps)


def _service_files() -> Tuple[Any, ...]:
    from ouroboros import config
    from supervisor import state as supervisor_state
    from supervisor.evolution_lifecycle import _evolution_campaign_path

    return (supervisor_state.STATE_PATH, supervisor_state.STATE_LAST_GOOD_PATH, config.SETTINGS_PATH,
            _evolution_campaign_path())


def _place_files(drive_root: str) -> Tuple[Any, ...]:
    """``drive_root``'s place store and link registry (``places.places_path``, ``peer_link_store.registry_path``)."""
    from ouroboros.peer_link_store import registry_path
    from ouroboros.places import places_path

    return places_path(drive_root), registry_path(drive_root)


def _direct_turns_source() -> Tuple[list, bool]:
    """The direct turns the census starts from, with whether the read was complete: the one seam for their
    source (today the process registry; the conversation lane's RUNNING rows replace it)."""
    from ouroboros.gateway import state as gateway_state

    availability: Dict[str, Any] = {"complete": True}
    rows = gateway_state._direct_turns_snapshot_safe(availability=availability)
    return rows, availability["complete"] is True


def _post_task_owners(root: str) -> Tuple[Any, ...]:
    """This process's post-task work on ``root`` still running, with each live owner's model waits."""
    from ouroboros.post_task_checkpoint import POST_TASK_SYNTHESIS_INFLIGHT, POST_TASK_SYNTHESIS_LOCK

    resolved = str(pathlib.Path(root).resolve(strict=False))
    with POST_TASK_SYNTHESIS_LOCK:
        owners = [(task, owner) for (path, task), owner in POST_TASK_SYNTHESIS_INFLIGHT.items() if path == resolved]
    facts = []
    for task, owner in sorted(owners, key=lambda item: str(item[0])):
        waits = None
        if owner is not None and not getattr(owner, "closed", False):
            try:
                waits = json.dumps(owner.snapshot(), sort_keys=True, default=str)
            except Exception:
                waits = _unprovable()
        facts.append((str(task), waits))
    return tuple(facts)


def _presence_authors(root: str, census: Any = None) -> Any:
    """The author census the body reads beside the direct turns (``gateway.state._presence_turns_snapshot_safe``): a
    refresh's one observation, read here when absent."""
    from ouroboros.conversation_lease import live_presence_roots

    try:
        census = live_presence_roots(root) if census is None else census
        return tuple(sorted((str(row["task_id"]), bool(row["local"])) for row in census["roots"])), census["complete"]
    except Exception:
        return _unprovable()


def checkout_identities(builtin_dir: Any) -> Tuple[Any, Any]:
    """(``REPO_DIR``'s identity, that of the checkout the builtin ``web/`` belongs to), one observation for a refresh's
    key and body. The directory counts as its path resolves (through an ordinary symlink: the target, whose files are
    served); its own ``.git`` (a submodule or worktree) makes it that checkout, unknown when that names no commit, and
    only without one is it its parent's. One read when that is ``REPO_DIR``; ``None`` for an app without a ServedUI."""
    from ouroboros.config import REPO_DIR
    from ouroboros.gateway.state import _git_checkout_identity

    repo = _git_checkout_identity(REPO_DIR)
    if builtin_dir is None:
        return repo, None
    try:
        served, core = pathlib.Path(builtin_dir).resolve(), pathlib.Path(REPO_DIR).resolve()
        try:
            (served / ".git").lstat()
            tree = served  # its own metadata decides, never the enclosing checkout's
        except (FileNotFoundError, NotADirectoryError):
            tree = served.parent
    except (OSError, RuntimeError):  # a link that cannot be resolved, or a marker that cannot be read: no checkout
        return repo, (None, "")
    return repo, repo if tree == core else _git_checkout_identity(tree)


def probe(drive_root: str, roots=frozenset(), *, direct: Optional[Tuple[list, bool]] = None,
          builtin_dir: Any = None, checkout: Optional[Tuple[Any, Any]] = None, authors: Any = None,
          folder_waits: Optional[dict] = None, model_catalog: Optional[tuple] = None,
          spend: Optional[dict] = None) -> Tuple[Any, ...]:
    """The revision of everything the body reads (module docstring), read before the production; ``checkout`` and
    ``authors`` and ``spend`` are a refresh's observations (``checkout_identities``, ``live_presence_roots``,
    ``observed_allowance``), read here if absent."""
    from ouroboros.cancel_intents import _intents_path_read
    from ouroboros.extension_routing import model_routing_catalog
    from ouroboros.settings_setup_contract import limit_identity
    from ouroboros.window_preview import directory
    from supervisor.consciousness_carriers import observed_allowance, observed_stop_here

    direct_rows, complete = direct if direct is not None else _direct_turns_source()
    return (
        ("queue", _queue_revision(folder_waits)),
        *_ledger_revisions(str(drive_root), roots),
        ("dialogue", _dialogue_revision(str(drive_root))),
        ("bindings", _bindings_revision(str(drive_root))),
        ("files", _file_stamps(_service_files())),
        ("window_preview", _file_stamps([directory(drive_root)])),
        ("consciousness_stop_here", observed_stop_here(drive_root)),
        ("consciousness_allowance", observed_allowance(drive_root) if spend is None else spend),
        ("places", _file_stamps(_place_files(str(drive_root)))),
        ("checkout", *(checkout if checkout is not None else checkout_identities(builtin_dir))),
        ("live", json.dumps(direct_rows, sort_keys=True, default=str), complete, _post_task_owners(str(drive_root)),
         limit_identity()),
        ("model_routing_catalog", model_routing_catalog() if model_catalog is None else model_catalog),
        ("presence", _presence_authors(str(drive_root), authors), _file_stamps([_intents_path_read(drive_root)])),
    )


# ---- the single-flight publisher -------------------------------------------------------------

def _panic_queue_state(drive_root: str, tasks_ready: bool) -> str:
    """Whether the Panic census may speak for the saved queue: ``ready``, or why not: ``not_ready`` (tasks are
    starting), ``queue_unowned`` (the saved queue is not in this process's custody, so its census says nothing about
    it either way) or ``read_failed`` (the saved queue could not be read, or this process failed to read or restore
    it: a known failure, never reported as unowned)."""
    from supervisor import queue
    from supervisor.queue_snapshot import saved_queue_unowned, saved_queue_unread

    if not tasks_ready:
        return "not_ready"
    # A providerless boot may finish its file recovery without adopting the supervisor queue.
    if not queue.owns_live_queue(drive_root):
        return "queue_unowned"
    try:
        if not saved_queue_unowned(require_readable=True):
            return "ready"
        return "read_failed" if saved_queue_unread() else "queue_unowned"
    except (OSError, ValueError):
        return "read_failed"


def panic_recovery_reason(queue_state: str, census_complete: bool) -> Optional[str]:
    """Why the list is not whole, None when it is. A known failure (the queue's read, a census sub-read or a hold
    without a durable identity, which the census reports as incomplete) is never hidden behind an unowned queue."""
    if queue_state == "ready" and census_complete:
        return None
    if queue_state == "not_ready":
        return "not_ready"
    return "read_failed" if queue_state == "read_failed" or not census_complete else "queue_unowned"


class Publisher:
    """One data root's held publication and its one refresh in flight."""

    def __init__(self, drive_root: str) -> None:
        self.drive_root = str(drive_root)
        self.held: Optional[Publication] = None
        self._lock = threading.Lock()  # held/generation, between the executor job and the loop
        self._generation = 0
        self._settings_revision = 0
        # The refresh in flight: its loop, its future and whether its reads have begun.
        self._flight: Optional[Tuple[asyncio.AbstractEventLoop, asyncio.Future, threading.Event]] = None
        self.productions = 0  # bodies produced in this process (the reuse is observable)

    def invalidate_settings(self) -> None:
        """A committed settings receipt: subsequent requests must not join an older production as confirmation."""
        with self._lock:
            self._settings_revision += 1

    @published_dialogue_reads()
    def refresh(self, produce: Callable[..., Dict[str, Any]], *, tasks_ready: bool = False,
                supervisor_failed: bool = False, builtin_dir: Any = None) -> Publication:
        """On the executor, probe and reuse or produce. Both key and body share one observation of direct turns,
        checkout identities, Presence authors, live folder waits and the extension model catalog."""
        from ouroboros.conversation_lease import live_presence_roots
        from ouroboros.extension_routing import model_routing_catalog
        from supervisor.consciousness_carriers import observed_allowance

        with self._lock:
            held, settings_revision = self.held, self._settings_revision
        panic_queue = _panic_queue_state(self.drive_root, tasks_ready)
        direct, checkout = _direct_turns_source(), checkout_identities(builtin_dir)
        authors = live_presence_roots(self.drive_root)
        model_catalog = model_routing_catalog()
        folder_waits, spend = {}, observed_allowance(self.drive_root)
        key = (*probe(self.drive_root, held.roots if held else frozenset(), direct=direct, checkout=checkout,
                      authors=authors, folder_waits=folder_waits, model_catalog=model_catalog, spend=spend),
               ("panic_recovery_ready", panic_queue), ("supervisor_start", tasks_ready, supervisor_failed))
        probed = all((source, None) not in key for source in ("stores", "usage", "dialogue"))
        if (held is not None and probed and held.census_reusable and held.key == key
                and held.settings_revision == settings_revision and held.covers_clock(time.time())):
            if not held.member_run_activity:
                return held
            from ouroboros.delegate_feed import current_activities

            if held.member_run_activity == current_activities(self.drive_root, held.member_run_activity):
                return held
        produced = produce(direct, checkout, authors, folder_waits, model_catalog)
        bindings = produced.pop("task_bindings") or {}
        roots, verified = _owned_dependencies(produced.get("roots") or (), self.drive_root)
        # A read of the spend that landed since the probe may stand in this body: then the key is not its own.
        verified = verified and observed_allowance(self.drive_root) == spend
        with self._lock:
            self._generation += 1
            self.productions += 1
            publication = Publication(
                key=key, generation=self._generation, published_at=time.time(), body=encode(produced["fields"]),
                bindings=encode(bindings), bindings_revision=str(produced.get("task_bindings_revision") or ""),
                roots=roots, census_reusable=probed and verified and produced.get("census_reusable") is not False,
                jobs=dict(produced.get("jobs") or {}), member_run_activity=produced.get("member_run_activity") or {},
                settings_revision=settings_revision,
                panic_recovery_complete=panic_queue == "ready" and produced.get("panic_recovery_complete") is True,
                panic_recovery_reason=panic_recovery_reason(panic_queue, produced.get("panic_recovery_complete") is True),
                park_clock_range=produced.get("park_clock_range", (None, None)),
                builtin_revision=produced.get("builtin_revision"))
            self.held = publication
        return publication

    async def current(self, produce: Callable[..., Dict[str, Any]], *, tasks_ready: bool = False,
                      supervisor_failed: bool = False, builtin_dir: Any = None) -> Publication:
        """Share a flight with this request's startup state, current local Stop and acknowledged settings. A flight
        already reading on arrival may report an older failure or park deadline state. A later flight shared by
        such readers checks once more if the read failed or its park clock range excludes their arrival."""
        from supervisor.consciousness_carriers import observed_stop_here

        arrived = time.time()
        loop = asyncio.get_running_loop()
        with self._lock:
            minimum = self._settings_revision
        flight = self._flight
        begun = flight[1] if flight is not None and flight[0] is loop and flight[2].is_set() else None
        while True:
            flight = self._flight
            if flight is None or flight[0] is not loop or flight[1].done():
                reading = threading.Event()

                def job(reading=reading):
                    reading.set()  # its reads begin: a reader arriving from now on may postdate them
                    return self.refresh(produce, tasks_ready=tasks_ready, supervisor_failed=supervisor_failed,
                                        builtin_dir=builtin_dir)

                future = asyncio.ensure_future(asyncio.to_thread(job))
                self._flight = (loop, future, reading)
                future.add_done_callback(_retrieve)
            else:
                future = flight[1]
            value = await asyncio.shield(future)  # a cancelled waiter leaves; the shared refresh goes on
            if future is begun and (value.panic_recovery_reason == "read_failed" or not value.census_reusable
                                    or not value.covers_clock(arrived)):
                begun = None  # once: another deadline or a persistent failure does not loop
                continue
            stop = observed_stop_here(self.drive_root)
            same_stop = all(part[1:] == (stop,) for part in value.key
                            if isinstance(part, tuple) and part[:1] == ("consciousness_stop_here",))
            if (value.settings_revision >= minimum and same_stop
                    and ("supervisor_start", tasks_ready, supervisor_failed) in value.key):
                return value


def settings_written(request: Any) -> None:
    """Retire only the request app's existing display publication, without creating one or reading anything."""
    state = getattr(getattr(request, "app", None), "state", None)
    held = getattr(state, "state_publication", None)
    if isinstance(held, Publisher):
        held.invalidate_settings()


def _retrieve(future: asyncio.Future) -> None:
    """A refresh every waiter left still settles quietly; its failure is not an unretrieved one."""
    if not future.cancelled() and future.exception() is not None:
        log.debug("State publication refresh failed", exc_info=future.exception())


_ATTACH_LOCK = threading.Lock()


def publisher(app_state: Any, drive_root: Any) -> Publisher:
    """The serving app's publisher of ``drive_root``: one per app, so a second app (a test, a new generation's
    app) never reads another's publication; an app without a state object shares nothing."""
    root = str(pathlib.Path(drive_root))  # Match the configured spelling the store and its retirement use.
    if app_state is None:
        return Publisher(root)
    with _ATTACH_LOCK:
        held = getattr(app_state, "state_publication", None)
        if not isinstance(held, Publisher) or held.drive_root != root:
            held = Publisher(root)
            setattr(app_state, "state_publication", held)
        return held


def published_jobs(app_state: Any) -> Dict[str, Any]:
    """The store's named-job rows as the app's last publication read them (``{}`` before the first one)."""
    held = getattr(app_state, "state_publication", None) if app_state is not None else None
    publication = held.held if isinstance(held, Publisher) else None
    return dict(publication.jobs) if publication is not None else {}


# ---- the per-request process facts -----------------------------------------------------------

def _worker_counts() -> Tuple[int, int]:
    """(alive, total) of every worker slot of both lanes, project pool and conversation carriers, from this
    process's table (no I/O; a liveness check per process). Not the project ceiling or assignable capacity:
    the queue snapshot publishes those (``queue_publication._pool_counts``)."""
    try:
        from supervisor.workers import WORKERS

        workers = list(WORKERS.values())
        return sum(1 for worker in workers if worker.proc.is_alive()), len(workers)
    except Exception:
        return 0, 0


def live_fields(request: Any, publication: Publication) -> Dict[str, Any]:
    """The process facts of ``StateResponse``, read per request without I/O: never part of the publication."""
    from ouroboros.config import get_context_mode, get_runtime_mode, get_safety_mode, get_skills_repo_path
    from ouroboros.gateway import state as gateway_state
    from ouroboros.settings_scales import effort_range

    supervisor_ready = gateway_state._state_attr(request, "supervisor_ready_event")
    get_supervisor_error = gateway_state._state_attr(request, "get_supervisor_error")
    app_start = float(gateway_state._state_attr(request, "app_start", time.time()) or time.time())
    alive, total = _worker_counts()
    boot = gateway_state._live_boot(request, publication.jobs)
    return {
        "uptime": int(time.time() - app_start),
        "workers_alive": alive,
        "workers_total": total,
        "supervisor_ready": bool(supervisor_ready.is_set()) if supervisor_ready else False,
        "supervisor_error": get_supervisor_error() if callable(get_supervisor_error) else None,
        "boot": boot,
        "panic_recovery_complete": publication.panic_recovery_complete and boot["tasks_ready"],
        # Startup now speaks over whatever the held census found, whole or failed.
        "panic_recovery_reason": publication.panic_recovery_reason if boot["tasks_ready"] else "not_ready",
        "runtime_mode": get_runtime_mode(),
        "context_mode": get_context_mode(),
        # Frozen one-window compatibility field. Persistent auto-Low is retired.
        "context_mode_auto_low": False,
        "effort_range": effort_range(),  # the owner's range, the tolerant read
        "safety_mode": get_safety_mode(),
        "skills_repo_configured": bool(get_skills_repo_path()),
        "served_ui": gateway_state._served_ui_state(request, publication.builtin_revision),
    }


# ---- the produced fields ---------------------------------------------------------------------

def _accounting_block(accounting: Dict[str, Any], available: bool, limit: float) -> Dict[str, Any]:
    def money(name: str) -> Optional[float]:
        return float(accounting.get(name) or 0.0) if available else None

    return {
        "available": available,
        "authority": "physical_attempt_ledger",
        "settled_usd": money("settled_usd"),
        "confirmed_usd": money("confirmed_usd"),
        "estimated_usd": money("estimated_usd"),
        "reserved_usd": money("reserved_usd"),
        "unresolved_upper_bound_usd": money("unresolved_upper_bound_usd"),
        "accounted_usd": money("accounted_usd"),
        "unknown_unmetered": int(accounting.get("unknown_unmetered") or 0) if available else None,
        "cost_final": bool(accounting.get("cost_final")) if available else False,
        "integrity_degraded": bool(accounting.get("integrity_degraded")) if available else True,
        "attempt_counts": dict(accounting.get("attempt_counts") or {}),
        "limit_usd": limit,
        "remaining_known_usd": (float(accounting.get("remaining_known_usd") or 0.0)
                                if available and limit > 0 else None),
        "month": accounting.get("month"),  # ``usage_days.month_facts``, said with and without a monthly limit
        **({"error_code": "ledger_unavailable"} if not available else {}),
    }


def produced_fields(snap: Dict[str, Any]) -> Dict[str, Any]:
    """Every ``StateResponse`` field the production owns, from one ``_state_snapshot``: all but the process
    facts and the bindings map, which ``live_fields`` and the request add at serve time."""
    from supervisor.state import STATE_READ_KEY, control_value

    st = snap["st"]
    runtime_branch, runtime_sha = snap["runtime_identity"]
    limit, spent, available = snap["limit"], snap["spent"], snap["accounting_available"]
    # A read that is not current never renders its controls as known (#1307).
    state_read = st.get(STATE_READ_KEY) if isinstance(st.get(STATE_READ_KEY), dict) else {}
    bg = snap.get("bg_state")
    if not bg:
        from ouroboros.consciousness_view import describe_consciousness_state

        bg_known, bg_requested = control_value(st, "bg_consciousness_enabled")
        bg = describe_consciousness_state({}, bg_requested if bg_known and type(bg_requested) is bool else None)
    return {
        "pending_count": snap["pending_count"],
        "running_count": snap["running_count"],
        "spent_usd": round(spent, 4) if spent is not None else None,
        "budget_limit": limit,
        "budget_pct": round((spent / limit * 100) if limit > 0 else 0, 1) if spent is not None else None,
        # The commit on disk in the core checkout, which a page older than ``served_ui.revision`` compares; the
        # supervisor's recorded pair, whole, only when that checkout names none (``state._runtime_repo_identity``).
        "branch": runtime_branch,
        "sha": (runtime_sha or "")[:8],
        "evolution_enabled": snap["evolution_state"].get("enabled"),
        # Older clients read only the effective position; a saved On is not an effective On.
        "bg_consciousness_enabled": bg.get("enabled"),
        "state_quality": {"quality": str(state_read.get("quality") or "current"),
                          "source": str(state_read.get("source") or "primary"),
                          "unconfirmed": list(state_read.get("unconfirmed") or [])},
        "evolution_cycle": int(st.get("evolution_cycle") or 0),
        "evolution_state": snap["evolution_state"],
        "bg_consciousness_state": bg,
        "spent_calls": int(snap["breakdown"].get("physical_calls") or 0) if available else None,
        "subagents_mode": snap["subagents_mode"],
        "subagents_availability": snap["subagents_availability"],
        "main_route": snap["main_route"],
        "computers": snap.get("computers"),  # None: unread (remote_placement.state_view)
        "processing_tiers": snap.get("processing_tiers") or {"main": "", "default": ""},
        "main_chat": snap.get("main_chat") or {"model_choice": {"kind": "main"}, "processing_choice": ""},
        "model_routing": snap["model_routing"],
        "media_recipients": snap.get("media_recipients") or {},
        "main_account": snap.get("main_account"),  # None: unread
        "github_token_configured": snap["github_token_configured"],
        "accounting": _accounting_block(snap["accounting"], available, limit),
        "projects": snap["projects"],
        "project_messages_revision": snap.get("project_messages_revision"),
        "project_listable_count": snap.get("project_listable_count"),
        "project_chat_ids": snap["project_chat_ids"],
        "main_visible_revision": snap.get("main_visible_revision"),
        "task_bindings_revision": snap["task_bindings_revision"],
        "active_direct_turns": snap.get("active_direct_turns") or [],
        "active_chat_activities": snap.get("active_chat_activities") or [],
        "active_chat_activities_complete": snap.get("active_chat_activities_complete") is True,
        "panic_recovery": snap.get("panic_recovery") or [],
        "current_questions": snap.get("current_questions") or [],
        "current_questions_complete": snap.get("current_questions_complete") is True,
        "current_questions_gaps": snap.get("current_questions_gaps") or [],
        "main_attention": snap.get("main_attention") or [],
        "main_attention_complete": snap.get("main_attention_complete") is True,
        "main_attention_gaps": snap.get("main_attention_gaps") or [],
        "works": snap.get("works") or [],
        "rooms": snap.get("rooms") or {},
        "work_summary": snap.get("work_summary") or {},
        "works_complete": snap.get("works_complete") is True,
        "works_gaps": snap.get("works_gaps") or [],
    }
