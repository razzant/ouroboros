"""Individual placements omitted from compact state, at the revision of the facts read.

A card needs its own binding, even if the bind predates its task row. A room inherited
from a parent or an admitted chat is not such a binding. Only the work projection's
Continue rule can join episodes. Neither lookup reads an opening or makes a claim.
"""
from __future__ import annotations

import hashlib
import json
import logging
import pathlib
import threading
from collections import OrderedDict
from functools import lru_cache
from typing import Any

from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

from ouroboros import project_admission, project_registry_recovery, projects_registry, store, store_bindings, task_store
from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.gateway._helpers import UTF8JSONResponse, json_error, request_drive_root, request_profile_scope
from ouroboros.gateway.schema import validate_ingress
from ouroboros.gateway.work_contracts import StateResolveRequest, StateResolveResponse
from ouroboros.task_results import validate_task_id

log = logging.getLogger(__name__)
MAX_ADDRESSES = 200
_MAX_SETTLE_PASSES = 4

# Any commit can change the next episode. On unrelated commits, seek each task's signature
# instead of asking SQLite to parse its result again. Keep only the fields of two batches.
_EPISODES: OrderedDict[tuple, dict] = OrderedDict()
_LOCK = threading.Lock()


class _SourceMoved(OSError):
    """A placement source changed between reads."""


def _exact_task_id(value: Any) -> bool:
    try:
        return isinstance(value, str) and validate_task_id(value) == value
    except ValueError:
        return False


def _resolvable_chat(chat: Any) -> bool:
    from ouroboros.gateway.work_projection import MAX_SAFE_CHAT

    return type(chat) is int and chat != WEB_UI_CHAT_ID and abs(chat) <= MAX_SAFE_CHAT


class _EpisodeView:
    """The rows one projection relied on, including any absence it took for a pending claim."""

    def __init__(self, results: dict[str, dict | None], unreadable: set[str]):
        self.results = results
        self.unreadable = unreadable
        self.read: set[str] = set()
        self.absent: str | None = None
        self.gaps: list[dict] = []
        self.episode_unread = False

    def episode(self, task_id: str):
        self.read.add(task_id)
        return self.results.get(task_id), task_id in self.results and task_id not in self.unreadable

    def pending_absence(self, task_id: str) -> bool:
        self.absent = task_id  # Confirm quarantine in the closing snapshot.
        return True


def _episode_proofs(task_ids, rows, unreadable):
    """Only a successful walk can depend on a missing successor being free of quarantine."""
    from ouroboros.gateway.work_projection import _latest_episode

    proofs = {}
    for tid in task_ids:
        obs = _EpisodeView(rows, unreadable)
        try:
            latest, gap = _latest_episode(tid, obs)
        except (UnicodeEncodeError, RecursionError):
            # An imported claim can decode but fail canonical encoding for verification.
            continue
        if not gap:
            proofs[tid] = latest, obs
    return proofs


def _load_episodes(root: Any, source: tuple, wanted: dict[str, tuple | None],
                   stamps: dict[str, tuple | None], rows: dict[str, dict | None],
                   unreadable: set[str], fresh_cache: dict[tuple[str, tuple], dict]) -> None:
    from ouroboros.gateway.work_projection import _admit_episode
    docs: dict[str, dict] = {}
    present = {}
    for tid, stamp in wanted.items():
        if isinstance(stamp, task_store.UnindexedEpisode):
            docs[tid] = stamp.document()
        elif stamp is not None:
            present[tid] = stamp
    if present:
        with _LOCK:
            for tid, stamp in present.items():
                key = (source, tid, stamp)
                if key in _EPISODES:
                    _EPISODES.move_to_end(key)
                    docs[tid] = _EPISODES[key]
        for tid, stamp in present.items():
            if tid not in docs and (tid, stamp) in fresh_cache:
                docs[tid] = fresh_cache[tid, stamp]
        if missing := [tid for tid in present if tid not in docs]:
            for tid, doc in task_store.episode_documents(root, missing).items():
                fresh_cache[tid, present[tid]] = docs[tid] = doc
    for tid, stamp in wanted.items():
        doc = docs.get(tid) if stamp is not None else None
        if doc is None:
            stamps[tid] = None
            rows[tid] = None
            unreadable.discard(tid)
            continue
        stamps[tid] = stamp
        admitted = _admit_episode(tid, doc)
        rows[tid] = admitted
        if admitted is None:
            unreadable.add(tid)
        else:
            unreadable.discard(tid)


def _promote_cache(confirmed: dict[tuple, dict]) -> None:
    if not confirmed:
        return
    with _LOCK:
        for key, doc in confirmed.items():
            _EPISODES[key] = doc
            _EPISODES.move_to_end(key)
        while len(_EPISODES) > 2 * MAX_ADDRESSES:
            _EPISODES.popitem(last=False)


def _read_towers(root: Any, database: Any, profile: Any, task_ids: set[str], legacy: bool | str):
    """Walk Continue chains by breadth in short snapshots, decoding outside SQLite, then confirm
    all touched signatures (including observed absences) and bindings in one closing snapshot."""
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS, continued_by_binding

    root_key = str(pathlib.Path(root))
    epoch: str | None = None
    source: tuple = ()
    stamps: dict[str, tuple | None] = {}
    rows: dict[str, dict | None] = {}
    unreadable: set[str] = set()
    fresh_cache: dict[tuple[str, tuple], dict] = {}
    settled = False
    raw_occupied = None

    for attempt in range(_MAX_SETTLE_PASSES):
        active = set(task_ids)
        frontier = list(task_ids)
        for hop in range(WORK_CHAIN_MAX_HOPS + 1):
            if not frontier:
                break
            if missing := [tid for tid in frontier if tid not in stamps]:
                if epoch is None:
                    with store.open_store(root, write=False) as txn:
                        epoch, _ = store_bindings.placement_revision_in(txn, legacy=legacy)
                        found = task_store.episode_stamps(root, missing, txn=txn)
                    source = (root_key, database, profile, epoch)
                else:
                    found = task_store.episode_stamps(root, missing)
                _load_episodes(root, source, {tid: found.get(tid) for tid in missing},
                               stamps, rows, unreadable, fresh_cache)
            if hop == WORK_CHAIN_MAX_HOPS:
                break
            following: list[str] = []
            for tid in frontier:
                try:
                    target = continued_by_binding(rows.get(tid) or {}).get("successor_task_id")
                except (UnicodeEncodeError, RecursionError):
                    continue
                if target not in active and _exact_task_id(target):
                    active.add(target)
                    following.append(target)
            frontier = following

        proofs = _episode_proofs(task_ids, rows, unreadable)
        last_pass = attempt + 1 == _MAX_SETTLE_PASSES
        with store.open_store(root, write=False) as txn:
            revision = txn.revision()
            selected = store_bindings.display_rows_in(txn, task_ids, legacy=legacy)
            if epoch and selected.revision[0] != epoch:
                raise _SourceMoved("Bindings generation changed during the read")
            final_stamps = task_store.episode_stamps(root, active, txn=txn)
            moved = {tid for tid in active if final_stamps.get(tid) != stamps.get(tid)}
            if selected.revision[0] != epoch:
                moved.update(tid for tid in active
                             if stamps.get(tid) is not None and (tid, stamps[tid]) not in fresh_cache)
                epoch = selected.revision[0]
                source = (root_key, database, profile, epoch)
            settled = not moved
            if settled or last_pass:
                absent_successors = {obs.absent for _, obs in proofs.values()
                                     if obs.absent is not None and obs.read.isdisjoint(moved)}
                if absent_successors:
                    # Even broken UTF-8 leaves only the dependent proofs unknown. Decode after release.
                    raw_occupied = task_store.occupied_in(txn)

        if settled or last_pass:
            unreadable.update(moved)
            break
        _load_episodes(root, source, {tid: final_stamps.get(tid) for tid in moved},
                       stamps, rows, unreadable, fresh_cache)

    if raw_occupied is not None:
        occupied = task_store.decode_occupied(raw_occupied)
        if occupied is None:
            unreadable.update(absent_successors)
        else:
            unreadable.update(tid for tid in absent_successors if occupied.get(tid))

    bindings = selected.slim(isolate_errors=True)
    episodes = {tid: (latest, rows[tid]) for tid, (latest, obs) in proofs.items()
                if obs.read.isdisjoint(unreadable)}
    confirmed = {
        (source, tid, stamp): fresh_cache[tid, stamp]
        for tid in active
        if settled and (stamp := stamps.get(tid)) is not None and (tid, stamp) in fresh_cache
    }
    return revision, bindings, episodes, settled, confirmed


def _task_addresses(task_ids, bindings, episodes):
    from ouroboros.gateway.work_projection import state_binding

    tasks = {}
    for tid in task_ids:
        binding = None
        if tid in bindings:
            binding = state_binding(tid, bindings[tid])
            if binding is None or not _resolvable_chat(binding["chat_id"]):
                tasks[tid] = None  # a damaged or non-JS-safe Project binding cannot prove absence
                continue
        latest, row = episodes.get(tid, (None, None))
        slot = {"binding": binding, "latest_task_id": latest}
        if latest is not None and latest != tid:
            # The same walk proved every link. An intermediate card joins its own
            # successor, even if another Continue finished between two polls.
            slot["next_task_id"] = row["continued_by"]["successor_task_id"]
        tasks[tid] = slot
    return tasks


def _sources(root):
    registry = projects_registry._reply_registry_identity(root)
    if registry is None:
        raise OSError("Project registry identity unavailable")
    if project_registry_recovery.history_generation(root) != "current":
        raise OSError("Profile unavailable")
    return store.file_identity(store.store_path(root)), registry


@lru_cache(maxsize=4)
def _reserved_at(root, registry, chat_ids):
    """Reuse just these answers across unrelated task writes. The file-backed by_chats
    otherwise parses the registry each time. Never cache an absence of the file itself."""
    reserved = frozenset(project_admission.by_chats(root, chat_ids))
    if registry != projects_registry._reply_registry_identity(root):
        raise _SourceMoved("Project registry changed during the read")
    return reserved


def _resolve(root, task_ids=(), chat_ids=(), *, stable=None) -> StateResolveResponse:
    """Pin the registry and profile around short store snapshots, as for a Project page.
    A receipt or terminal successor changes commit_seq even without a binding write."""
    database, registry = _sources(root)
    legacy = store_bindings.legacy_present(root)
    if legacy and database is None:
        # No receipt is possible. Avoid the absent store's search for other import inputs.
        raise store.StoreMigrating("Project bindings await import")
    confirmed: dict[tuple, dict] = {}
    with store.published_transactions(), store.acquisition_budget(0):
        if task_ids:
            revision, bindings, episodes, settled, confirmed = _read_towers(
                root, database, projects_registry.registry_profile(registry), task_ids, legacy,
            )
        else:
            with store.open_store(root, write=False) as txn:
                store_bindings.placement_revision_in(txn, legacy=legacy)
                revision = txn.revision()
            settled = True
    tasks = _task_addresses(task_ids, bindings, episodes) if task_ids else {}
    chats_unknown = False
    reserved = ()
    if chat_ids:
        wanted_chats = [chat for chat in chat_ids if _resolvable_chat(chat)]
        try:
            reserved = (project_admission.by_chats(root, wanted_chats) if not projects_registry.registry_reusable(registry)
                        else _reserved_at(root, registry, frozenset(wanted_chats)))
        except _SourceMoved:
            raise
        except Exception:
            if not task_ids or (database, registry) != _sources(root):
                raise
            log.debug("Project chat reservations unavailable alongside task addresses", exc_info=True)
            chats_unknown = True
    if (database, registry) != _sources(root) or (stable is not None and not stable()):
        raise _SourceMoved("Placement sources changed during the read")
    _promote_cache(confirmed)
    # A client can also reuse a negative chat answer. First-use evidence can change outside this revision.
    reusable = settled and not chats_unknown and (not chat_ids or projects_registry.registry_reusable(registry))
    stamp = (hashlib.sha256(repr((database, registry, revision)).encode()).hexdigest()[:32]
             if reusable else None)
    chats = ({str(chat): None for chat in chat_ids} if chats_unknown
             else {str(chat): (chat in reserved if _resolvable_chat(chat) else None) for chat in chat_ids})
    return {
        "placement_revision": stamp,
        "tasks": tasks,
        "chats": chats,
    }


def placement_revision(root: Any) -> str | None:
    """Compact state's invalidation hint. No task, binding or Project rows on this path."""
    try:
        return _resolve(root)["placement_revision"]
    except Exception:
        log.debug("Placement revision unavailable", exc_info=True)
        return None


def _response(request: Request, raw: bytes) -> JSONResponse:
    try:
        body = json.loads(raw)
        if errors := validate_ingress(body, StateResolveRequest):
            return json_error(errors[0], 400)
        tasks, chats = body.get("task_ids", []), body.get("chat_ids", [])
        if len(tasks) + len(chats) > MAX_ADDRESSES:
            return json_error(f"Expected at most {MAX_ADDRESSES} task and chat ids in total.", 400)
        if not all(map(_exact_task_id, tasks)):
            return json_error("Expected exact task ids.", 400)
    except (ValueError, RecursionError):
        return json_error("Expected a JSON object with valid task and chat ids.", 400)
    try:
        root, scope = request_drive_root(request), request_profile_scope(request)
        result = _resolve(
            root, set(tasks), set(chats),
            stable=lambda: request_drive_root(request) == root and request_profile_scope(request) == scope,
        )
        if scope:
            result["profile_scope"] = scope
        return UTF8JSONResponse(result)
    except Exception:
        log.debug("Addressed state unavailable", exc_info=True)
        return json_error("Could not read task and room addresses.", 503)


async def api_state_resolve(request: Request) -> JSONResponse:
    """Parse, read and encode off the server loop, including on large rejected requests."""
    response = await run_in_threadpool(_response, request, await request.body())
    response.headers["Cache-Control"] = "no-store"
    return response
