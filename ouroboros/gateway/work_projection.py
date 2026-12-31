"""Collects for /api/state the results, helpers and pauses of each work.

Server observations for the work projection (``gateway/work_status.py``).

``works_snapshot`` turns the census builder's full activity set (``decision_owners``:
roots, children, answered roots finishing, post-task waiters) plus the queue facts the
census rows drop into ``/api/state`` ``works``/``rooms``/``work_summary``. It adds the
members no queue row names: delegated runs still working and answer upkeep a direct turn
still runs after its actor left. Reads are display reads; a failed read is a disclosed
gap, never an empty room. Nothing here writes, repairs or wakes anything.
"""
from __future__ import annotations

import logging
import pathlib
import threading
import time
from contextlib import nullcontext
from datetime import datetime
from typing import AbstractSet, Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ouroboros.contracts.chat_id_policy import WEB_UI_CHAT_ID
from ouroboros.delegate_custody_current import open_work_custody, tree_unbound_starts
from ouroboros.gateway import work_status as ws
from ouroboros.gateway.member_usage import member_usage
from ouroboros.owner_pause import fence_closed, owner_stopped
from ouroboros.project_naming import without_continue, work_shown_name
from ouroboros.store_binding_rows import InvalidBinding, binding_address
from ouroboros.task_results import _TRULY_TERMINAL_STATUSES, _admit_stored, validate_task_id
from ouroboros.task_store import TaskDocumentDecodeError

log = logging.getLogger(__name__)
MAX_SAFE_CHAT = (1 << 53) - 1

# The last projection's stored results per data root, each beside the row signature it was read at
# (``(write_seq, updated_at)``, the key every census reader memoizes on): the next projection re-reads only a
# document whose row moved. Replaced whole by each projection, so it keeps one projection's working set, the
# documents that projection held anyway; the results are shared read-only.
_RESULTS: Dict[str, Dict[str, Tuple[tuple, dict]]] = {}
_RESULTS_LOCK = threading.Lock()
# The census's execution facts for a member (gateway/state.py), never a work's identity.
_EXECUTION_FACTS = frozenset({"running", "owner_pause_warm", "owner_wait", "cancel_pending", "nothing_to_stop",
                              "tail_unknown", "convertible_to_project", "queue_custodied", "_presence_turn",
                              "silence_attention", "connection_wait", "queue_attempt", "task_attempt", "standard_retry", "close_unconfirmed",
                              "deadline_expired", "model_payer_root"})


def _first_name(*sources: Mapping[str, Any]) -> str:
    for field in ("suggested_name", "title"):
        for source in sources:
            name = without_continue((source or {}).get(field))
            if name:
                return name
    return ""


def _root_key(drive_root: Any) -> str:
    return str(pathlib.Path(drive_root).resolve(strict=False))


def _signature(drive_root: Any, task_id: str) -> Optional[tuple]:
    """The task row's signature from its hot row (no body; batched inside ``store_hot_facts.snapshot``)."""
    from ouroboros.store_hot_facts import read

    try:
        row = read(drive_root, task_id)
    except Exception:
        return None
    return (row["write_seq"], row["updated_at"]) if row else None


def state_binding(task_id: str, facts: Any) -> dict | None:
    """An exact stored move. The Web lookup further restricts which chat ids it can address."""
    project, chat = binding_address(facts)
    if not project or chat <= 0 or facts.get("task_id", task_id) != task_id:
        return None
    return {"project_id": project, "chat_id": chat}


class WorkBindings:
    """Explicit moves for this census. A key outside the selection is not evidence of absence.

    The queue names the first batch. Upkeep, custody and Continue can name more tasks only
    after their own reads. A later batch must still be from the same bindings revision.
    Only a failed selection goes in ``failed``. A damaged row leaves just the tasks that
    need it in ``unplaced``. Questions and owner actions have their own strict ancestry walk.
    """

    def __init__(self, root: Any):
        from ouroboros import store

        self.root = root
        self._deadline = store.acquisition_deadline(store.STORE_WAIT_SEC)
        self._revision = None
        self._known: set[str] = set()
        self._rows: dict[str, Any] = {}
        self.failed: set[str] = set()
        self.unplaced: set[str] = set()

    def include(self, ids: Iterable[Any]) -> None:
        from ouroboros import store, store_bindings
        from ouroboros.store_access import acquisition_until

        missing = {str(key).strip() for key in ids if key} - self._known - {""}
        if not missing:
            return
        self._known.update(missing)
        try:
            database = store.file_identity(store.store_path(self.root))
            legacy = store_bindings.legacy_present(self.root)
            with acquisition_until(self._deadline), store.open_store(self.root, write=False, published_only=True) as txn:
                captured = store_bindings.display_rows_in(txn, missing, legacy=legacy)
            revision = database, captured.revision
            if self._revision is not None and self._revision != revision:
                raise ValueError("Project bindings changed during the census")
            self._revision = revision
            self._rows.update(captured.slim(isolate_errors=True))
        except Exception:
            log.debug("Work bindings unavailable", exc_info=True)
            self.failed.update(missing)

    def get(self, task_id: str) -> dict | None:
        """Only a successful selection can prove absence and let the walk continue."""
        task_id = task_id.strip()
        if task_id not in self._known:
            self.include((task_id,))
        if task_id in self.failed:
            raise InvalidBinding("Project binding could not be read")
        if task_id not in self._rows:
            return None
        facts = self._rows[task_id]
        binding = state_binding(task_id, facts)
        if binding is None:
            raise InvalidBinding("Project binding is unavailable")
        if facts.get("origin_bound"):
            binding["origin_bound"] = True
        # The question pass enriches every census row with the current name.
        binding["project_name"] = binding["project_id"]
        return binding

    def recorded_binding(self, task_id: str):
        """Raw move already read by the census. For identifying a provisional address only."""
        return self._rows.get(task_id.strip())

    def family_bound(self, ids: tuple[str, ...]) -> bool:
        """Even an id with a damaged chat rules out a new conversion. A failed read proves neither."""
        from ouroboros.store_binding_rows import checked_binding

        self.include(ids)
        if self.failed.intersection(ids):
            raise ValueError("Work family bindings unavailable")
        return any(checked_binding(self._rows[tid], tid) for tid in ids if tid in self._rows)


_Bindings = Mapping[str, Any] | WorkBindings


class _Observations:
    """Per-snapshot memo of the few stored reads the projection needs."""

    def __init__(self, drive_root: Any):
        self.drive_root = drive_root
        self._drive_keys: Dict[str, str] = {}
        self.primary_key = self.drive_key()
        self.results: Dict[str, Optional[dict]] = {}
        # TaskReads batches canonical and child-drive observations for finalizing tasks.
        from ouroboros.task_reads import TaskReads

        self.task_reads = TaskReads(drive_root)
        self.effective_results: Dict[str, Dict[str, Any]] = {}
        # The publisher probes stores in the same spelling order as their reads.
        self.dependency_roots: Dict[str, None] = {}
        self.signatures: Dict[str, tuple] = {}
        with _RESULTS_LOCK:
            self.previous = _RESULTS.get(self.primary_key, {})
        self.fences: Dict[Tuple[str, str], dict] = {}
        self.stops: Dict[Tuple[str, str], Optional[frozenset]] = {}
        self.member_run_activity: dict = {}
        self.reviews: Dict[str, bool] = {}
        self.models: Dict[Tuple[str, str], list] = {}
        self.gaps: List[Dict[str, Any]] = []
        self.model_gaps: set[str] = set()
        self.read_failed = False
        # Failed reads are not absence (#3428); dependent tail-only works defer.
        self.unreadable: set[str] = set()
        self.unverified: dict[str, str] = {}  # provisional work address -> gap address
        self.episode_unread = False
        self._occupied: tuple[int | None, dict | None] = (None, None)
        self.chats: set[int] = set()
        self._reserved: dict[int, bool | None] = {}

    def drive_key(self, drive_root: Any = None) -> str:
        """Compare payer stores once per spelling; ids alone do not identify a payer's records."""
        spelling = str(drive_root or self.drive_root)
        if spelling not in self._drive_keys:
            self._drive_keys[spelling] = _root_key(spelling)
        return self._drive_keys[spelling]

    def conversion_rooms(self, chat: int) -> set[int]:
        """Only candidate addresses can collide with a Project. A failed lookup is never an empty set."""
        from ouroboros.projects_registry import by_chats

        if chat not in self._reserved:
            requested = (self.chats | {chat}) - self._reserved.keys()
            try:
                held = by_chats(self.drive_root, requested)
            except Exception:
                self._reserved.update(dict.fromkeys(requested))
                raise
            self._reserved.update((key, key in held) for key in requested)
        if self._reserved[chat] is None:
            raise ValueError("Conversion rooms unavailable")
        return {chat} if self._reserved[chat] else set()

    def result(self, task_id: str) -> Optional[dict]:
        """The task's stored result: the last projection's when its row has not moved since, else one read."""
        if task_id not in self.results:
            stamp, row = self.previous.get(task_id, (None, None))
            # A hot miss reads all of quarantine. Defer the probe until there is a result to cache.
            cached = stamp is not None
            signature = _signature(self.drive_root, task_id) if cached else None
            if stamp is None or stamp != signature:
                try:
                    from ouroboros.task_results import load_task_result

                    row, stamp = load_task_result(self.drive_root, task_id, signed=True)
                    # A signed index without its body is damage even before the Continue walk.
                    if (row is not None or stamp is not None) and _admit_episode(task_id, row) is None:
                        self.unreadable.add(task_id)
                        stamp, row = None, None
                except Exception as exc:
                    log.debug("Work projection could not read %s", task_id, exc_info=True)
                    stamp, row = None, None
                    self.unreadable.add(task_id)
                    self.read_failed |= not isinstance(exc, TaskDocumentDecodeError)
            self.results[task_id] = row
            if stamp is not None and not cached:
                signature = _signature(self.drive_root, task_id)
            if signature is not None and stamp == signature and row is not None:
                self.signatures[task_id] = signature
        return self.results[task_id]

    def episode(self, tid: str):
        row = self.result(tid)
        return row, tid not in self.unreadable

    def pending_absence(self, tid: str) -> bool:
        """Only a pending Continue needs proof of absence from both tables and quarantine."""
        from ouroboros import store, task_store

        try:
            with store.open_store(self.drive_root, write=False) as txn:
                # A hot miss can hide malformed quarantine metadata. The signed read has no
                # store revision, so confirm both tables alongside the strict quarantine read.
                if task_store.episode_stamps(self.drive_root, (tid,), txn=txn):
                    return False
                revision = txn.revision()
                if revision != self._occupied[0]:
                    raw = task_store.occupied_in(txn)
            if revision != self._occupied[0]:
                self._occupied = revision, task_store.decode_occupied(raw)
        except Exception:
            self.read_failed = True
            return False
        occupied = self._occupied[1]
        return occupied is not None and not occupied.get(tid)

    def recover_tapped(self, task_id: str) -> Optional[dict]:
        self.read_failed = True  # Retry the failed strict read even if this snapshot can still prove conversion.
        return self.results[task_id] if task_id in self.signatures else None

    def effective(self, task_id: str) -> Dict[str, Any]:
        """One effective result through the shared canonical/replica reader, memoized for this projection only.

        It never crosses projections: effective truth also folds the queue snapshot, cancel intents,
        worker-restart events and freshness, which no stored signature names. Every child store it
        reads joins ``dependency_roots``, one whose read failed included, so publication probes it.
        """
        task_id = str(task_id)
        if task_id not in self.effective_results:
            try:
                self.effective_results[task_id] = self.task_reads.effective(task_id) or {}
            finally:
                # Include failed and too-fresh child reads so publication probes them to recover.
                self.dependency_roots.update(dict.fromkeys(self.task_reads._stamps))
        return self.effective_results[task_id]

    def keep(self) -> None:
        """Hand this projection's signed results to the next one (only results read at a known signature)."""
        held = {task_id: (signature, self.results[task_id]) for task_id, signature in self.signatures.items()}
        with _RESULTS_LOCK:
            _RESULTS[self.primary_key] = held

    def fence(self, root_id: str, drive_root: Any = None) -> dict:
        key = (self.drive_key(drive_root), root_id)
        if key not in self.fences:
            try:
                from ouroboros.owner_pause import read_fence

                self.fences[key] = read_fence(pathlib.Path(drive_root or self.drive_root), root_id)
            except Exception:
                self.fences[key] = {}
        return self.fences[key]

    def sent_review(self, task_id: str) -> bool:
        """Whether a review the task already sent still runs (``review_operation``), read from its stored result."""
        if task_id not in self.reviews:
            try:
                self.reviews[task_id] = bool(tree_review_operation(
                    self.drive_root, task_id, sent_only=True, result_loader=lambda tid: self.result(tid) or {}))
            except Exception:
                log.debug("Work projection could not read the review of %s", task_id, exc_info=True)
                self.reviews[task_id] = False  # an unreadable operation proves no review
        return self.reviews[task_id]

    def prime_model_handoffs(self, selected: Iterable[Tuple[str, Any]]) -> None:
        """Group by store identity; acquire under its configured spelling, never the grouping key."""
        from ouroboros.install_identity import StoreForeign, check_store_root
        from ouroboros.store_access import inspect_published_usage, published_transactions
        from supervisor.continuation_admission import trees_model_handoffs

        batches: Dict[str, Tuple[Any, set[str]]] = {}
        for root, drive in selected:
            payer = self.drive_key(drive)
            if not root or (payer, root) in self.models:
                continue
            self.models[payer, root] = []
            source = self.drive_root if payer == self.primary_key else drive
            batches.setdefault(payer, (source, set()))[1].add(root)
        for payer, (source, roots) in batches.items():
            auxiliary = payer != self.primary_key
            try:
                check_store_root(source, write=False)
            except (OSError, RuntimeError, ValueError) as exc:
                self.model_gaps.update(roots)
                self.read_failed |= not isinstance(exc, StoreForeign)
                continue  # No read or publication dependency on an unverified store.
            if auxiliary:
                self.dependency_roots[str(source)] = None
            with (published_transactions() if auxiliary else nullcontext(),
                  inspect_published_usage() if auxiliary else nullcontext()):
                answers = trees_model_handoffs(source, sorted(roots))
            for root, rows in answers.items():
                for blocker in rows:
                    if blocker.get("kind") == "attempt_custody_unreadable":
                        self.model_gaps.add(root)
                        self.read_failed |= blocker.get("revision_covered") is not True
                    else:
                        self.models[payer, root].append(blocker)

    def model_handoffs(self, root_id: str, drive_root: Any = None) -> list:
        key = (self.drive_key(drive_root), root_id)
        if key not in self.models:
            self.prime_model_handoffs([(root_id, drive_root)])
        return self.models.get(key, [])

    def resume_attempt(self, task_id: str, drive_root: Any = None) -> dict:
        """Read the census's latest Resume attempt. An unreadable one is a gap, not an absent attempt."""
        from ouroboros.gateway.state import _task_activity_facts

        facts = _task_activity_facts(drive_root or self.drive_root, task_id)
        if facts.get("unavailable"):
            self.gaps.append({"reason": "resume_attempt_unavailable", "task_id": task_id})
            self.read_failed |= not facts.get("invalid")
        attempt = facts.get("resume_attempt")
        return attempt if isinstance(attempt, dict) else {}

    def stop_unknown(self, task_id: str, drive_root: Any = None, owner: Optional[Mapping[str, Any]] = None
                     ) -> Optional[frozenset]:
        key = (self.drive_key(drive_root), task_id)
        if key not in self.stops:
            self.stops[key] = unconfirmed_stops(drive_root or self.drive_root, task_id, owner)
        return self.stops[key]


def tree_review_operation(drive_root: Any, task_id: str, *, sent_only: bool = False, result_loader=None) -> bool:
    """Whether a review ``task_id`` launched still runs (``sent_only``: one it already sent)."""
    from ouroboros import review_operation
    from ouroboros.gateway.history_live import LIVE

    live = LIVE.get()
    observed = {} if live is None else {"live_owners": live["review_operations"], "observer": live["controller"]}
    return review_operation.task_has_live_review_operation(drive_root, task_id, sent_only=sent_only,
                                                           result_loader=result_loader, **observed)


def tree_review_reads(drive_root: Any, root_id: str):
    """The review questions the census asks of one paused root (sent or not) over ONE strict stored read."""
    from ouroboros.task_results import load_task_result

    results: Dict[str, dict] = {}
    answers: Dict[bool, bool] = {}

    def load(task_id: str) -> dict:
        if task_id not in results:
            results[task_id] = load_task_result(drive_root, task_id, strict=True) or {}
        return results[task_id]

    def ask(sent_only: bool = False) -> bool:
        if sent_only not in answers:
            answers[sent_only] = tree_review_operation(drive_root, root_id, sent_only=sent_only, result_loader=load)
        return answers[sent_only]

    return ask


def unbound_run_tails(drive_root: Any, tree: str) -> tuple:
    """Unconfirmed starts beside this paused work, shared by Activity and the roster. Preserve a failed read as a gap."""
    try:
        starts = tree_unbound_starts(drive_root, tree)
    except Exception as exc:
        return [], type(exc).__name__
    return [_typed_unbound(start) for start in starts], None


def _typed_unbound(invocation: str) -> dict:
    # Work tails use opaque ids, but an invocation is never a physical run or Pause authority.
    return {"run_id": invocation, "kind": "run", "state": "unknown", "unbound": True}


def unconfirmed_stops(drive_root: Any, task_id: str, owner: Optional[Mapping[str, Any]] = None) -> Optional[frozenset]:
    """The runs whose stop ``task_id``'s live Pause could not confirm (``external_runs.EXTERNAL_STOP_UNKNOWN``): its
    cold park's pause row, the record its warm park keeps on its stored result (``owner``, waiting under the
    owner's Pause), or, once it ended, the record its root's closed fence keeps for it. The server's and the
    roster's one reading. None means the task's stop observation could not identify its runs."""
    from ouroboros.external_runs import ENDED_MEMBER_RUNS, EXTERNAL_STOP_UNKNOWN
    from ouroboros.owner_pause import fence_closed, read_fence
    from ouroboros.store_hot_facts import lineage_root
    from supervisor.owner_pause_control import warm_paused_member

    observations = []
    if isinstance(owner, Mapping) and warm_paused_member({"owner_wait": owner.get("owner_wait")}):
        observations.append((owner["owner_wait"].get("owner_pause") or {}).get("external_runs"))
    try:
        from ouroboros.budget_pause import LIVE_PAUSE_STATES, budget_pause_row

        row = budget_pause_row(pathlib.Path(drive_root), str(task_id)) if task_id else {}
        if row.get("state") in LIVE_PAUSE_STATES:
            observations.append(row.get("external_runs"))
        if isinstance(owner, Mapping) and owner.get("status") in _TRULY_TERMINAL_STATUSES:  # only an ended owner has one
            fence = read_fence(pathlib.Path(drive_root), lineage_root({"task_id": task_id, **dict(owner)}))
            if fence_closed(fence):
                observations.append(((fence.get(ENDED_MEMBER_RUNS) or {}).get(task_id) or {}).get("external_runs"))
    except Exception:
        log.debug("Work projection could not read the pause of %s", task_id, exc_info=True)
        return None
    records = [record for record in observations if isinstance(record, dict)]
    if any(record.get("custody_read") == "failed" for record in records):
        return None
    return frozenset(str(run["run_id"]) for record in records for run in record.get("runs") or ()
                     if isinstance(run, dict) and run.get("run_id") and run.get("state") == EXTERNAL_STOP_UNKNOWN)


def _continuation(source: Mapping[str, Any]) -> dict:
    if isinstance(source.get("continuation"), dict):
        return source["continuation"]
    metadata = source.get("metadata") if isinstance(source.get("metadata"), dict) else {}
    return metadata.get("continuation") if isinstance(metadata.get("continuation"), dict) else {}


def _episode_identity_source(task_id: str, raw: Mapping[str, Mapping[str, Any]],
                             obs: _Observations) -> Mapping[str, Any]:
    """Census facts that only describe execution cannot replace an episode's stored identity."""
    facts = raw.get(task_id) or {}
    if _EXECUTION_FACTS.issuperset(facts):
        return obs.result(task_id) or {}
    return facts


def _episode_binding(row: dict, *, admitted_to: str | None = None) -> dict:
    """An unencodable claim or receipt proves no edge in the identity or custody walk."""
    from ouroboros.owner_continue import VERB, binding_sha, continued_by_binding

    try:
        if admitted_to is None:
            return continued_by_binding(row)
        receipt = row.get("continuation_admission")
        binding = receipt.get("binding") if isinstance(receipt, dict) else None
        return binding if (isinstance(binding, dict) and binding.get("verb") == VERB
                           and binding.get("successor_task_id") == admitted_to
                           and isinstance(binding.get("predecessor_task_id"), str) and binding["predecessor_task_id"]
                           and receipt.get("binding_sha256") == binding_sha(binding)) else {}
    except (UnicodeEncodeError, RecursionError):
        return {}


def _named_episodes(roots: Iterable[str], raw: Mapping[str, Mapping[str, Any]], obs: _Observations,
                    *, adjacency: Optional[Tuple[set[str], set[str]]] = None) -> Tuple[set[str], List[str]]:
    """Check anchors before neighbors and retain the named frontier at the bound.

    For conversion, collect candidate ancestors for the separate strict check. With unplaced
    custody, use only recorded edges (including forward claims); these can expose gaps,
    never place a new member or offer another control.
    """
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS

    pending = sorted(set(roots) - {""})
    named = set(pending)
    for index, task_id in enumerate(pending):
        if index == WORK_CHAIN_MAX_HOPS:
            break
        source = _episode_identity_source(task_id, raw, obs) if adjacency is None else obs.result(task_id) or {}
        binding = _episode_binding(source, admitted_to=task_id) if adjacency is not None else _continuation(source)
        previous, successor = binding.get("predecessor_task_id"), None
        if adjacency is not None:
            before, after = adjacency
            if previous:
                before.add(task_id)
                after.add(previous)
            if (claim := _episode_binding(source)).get("predecessor_task_id") == task_id:
                successor = claim["successor_task_id"]
                before.add(successor)
                after.add(task_id)
        for neighbor in (previous or source.get("original_task_id"), successor):
            if isinstance(neighbor, str) and neighbor and neighbor not in named:
                named.add(neighbor)
                pending.append(neighbor)
    return named, pending[WORK_CHAIN_MAX_HOPS:]


def _work_of(root_id: str, raw: Mapping[str, Mapping[str, Any]], obs: _Observations,
             memo: Dict[str, Tuple[Tuple[str, str], str]],
             *, census_roots: AbstractSet[str] = frozenset()) -> Tuple[str, str]:
    """Resolve a work's address/name and keep the failed read on the memoized path, even for a proven address."""
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS

    chain, current = {}, root_id
    while current not in memo and current not in chain and len(chain) < WORK_CHAIN_MAX_HOPS:
        source = _episode_identity_source(current, raw, obs)
        hint = _continuation(source)
        stamped = str(hint.get("work_id") or "")
        target = stamped or str(hint.get("predecessor_task_id") or source.get("original_task_id") or "")
        name, failed_origin = "", ""
        if stamped:
            origin = obs.result(stamped) or {}
            name = work_shown_name(origin) or str(hint.get("work_name") or "")
            if stamped not in obs.unreadable and not any(
                    _continuation(row) or row.get("original_task_id") for row in (origin, raw.get(stamped) or {})):
                memo[current] = (stamped, name), ""  # ordinary stamped path already has its origin observation
                break
            stored = obs.result(current) or {}
            binding = _episode_binding(stored, admitted_to=current)
            parent = binding.get("predecessor_task_id")
            if stamped in obs.unreadable:
                if parent == stamped and _continuation(stored).get("work_id") == stamped:
                    memo[current] = (stamped, name), stamped  # the receipt itself addresses the unread origin
                    break
                # An immediate receipt does not authenticate the work_id it inherited from its predecessor.
                target, failed_origin, stamped = parent or stamped, stamped, ""
            elif parent and parent != stamped and _episode_binding(obs.result(parent) or {}) == binding:
                # The readable intermediary can itself depend on an unreadable origin. Follow the proven edge;
                # retain the inherited stamp only for the fully readable path.
                target = parent
        if target and target != current and (raw.get(target) or obs.result(target)
                                             or (target in obs.unreadable and target in census_roots)):
            chain[current] = (source, target, stamped, name, failed_origin)
            current = target
            continue
        gap = target if target in obs.unreadable else current if current in obs.unreadable else failed_origin
        if target and not hint.get("work_id"):
            obs.gaps.append({"reason": "episode_record_unavailable", "task_id": target})
        if gap:
            obs.unverified[current] = gap if hint.get("work_id") else current
        memo[current] = (current, _first_name(source)), gap
        break
    cycle = current not in memo and current in chain
    if current not in memo:
        reason = "episode_chain_cycle" if cycle else "episode_chain_depth_exceeded"
        obs.gaps.append({"reason": reason, "task_id": current})
    address, gap = memo.get(current, ((current, ""), current))
    for task_id, (source, target, stamped, name, failed_origin) in reversed(chain.items()):
        # In reverse, require both ends of the edge when readable. A legacy admission can
        # keep a census-backed predecessor at its own provisional address across a failed read.
        if uncertain := gap or failed_origin:
            binding = _episode_binding(obs.result(task_id) or {}, admitted_to=task_id)
            linked = binding.get("predecessor_task_id") == target and (
                _episode_binding(obs.result(target) or {}) == binding
                or (not (stamped or failed_origin) and address[0] == target
                    and target in census_roots and target in obs.unreadable))
            if not linked:
                address = task_id, _first_name(source)
                obs.unverified[task_id] = gap = uncertain
            elif target not in memo:
                # A matched edge can place the known targets together at the bounded frontier, provisionally.
                # A later observation must not group the frontier's own custody under a second address.
                memo[target] = address, gap
                obs.unverified[target] = gap
        elif stamped:
            address = stamped, name
        memo[task_id] = address, gap
    if cycle and (resolved := memo[current])[0][0] != current:
        # The matched edges closing the cycle borrowed its entry's provisional address.
        # Once the entry's address is known, move that whole segment before grouping controls.
        for task_id in reversed(chain):
            if memo[task_id][0][0] != current:
                break  # an unverified edge already started a separate group
            memo[task_id] = resolved
        obs.unverified.pop(current, None)
    return memo[root_id][0]


def _admit_episode(tid: str, doc: Any) -> dict | None:
    if not isinstance(doc, dict):
        return None
    try:
        _admit_stored(doc, tid, strict=True, noun="episode")
    except ValueError:
        return None
    return doc if doc.get("task_id") == tid else None


def _latest_episode(task_id: str, obs: _Observations, *, roots: AbstractSet[str] = frozenset()) -> Tuple[str, bool]:
    """Return the last proven episode and whether its outcome must be withheld.

    Only a matching claim and receipt advance it. A terminal successor covers a lagging admission
    mark. A scheduled one cannot. A broken or overlong chain leaves a gap instead of a stale outcome."""
    from ouroboros.delegate_resume import verified_successor
    from ouroboros.owner_continue import WORK_CHAIN_MAX_HOPS

    # A lone held tree can prove its own suffix. With several, follow the work's
    # Continue claims from the start so no task id can skip a broken link.
    if len(roots) == 1:
        task_id = next(iter(roots))
    seen = {task_id}
    gap = "episode_record_unavailable"

    def settled() -> Tuple[str, bool]:
        # A work stamp can group a later tree even if the claim leading to it is gone.
        missing = roots - seen
        obs.gaps.extend({"reason": gap, "task_id": key} for key in sorted(missing))
        return task_id, bool(missing) or not prior

    prior, valid = obs.episode(task_id)
    successor = task_id
    while valid:
        if prior is None or "continued_by" not in prior:
            return settled()
        claim = prior["continued_by"]
        successor = claim.get("successor_task_id") if isinstance(claim, dict) else None
        try:
            if not isinstance(successor, str) or validate_task_id(successor) != successor:
                successor = ""
                break
            row, valid = obs.episode(successor)
            if not valid:
                break
            proven = verified_successor(prior, row, task_id, successor)
        except (ValueError, RecursionError):
            successor, valid = task_id, False  # A bad id or unencodable claim belongs to the predecessor.
            break
        if proven and (claim.get("state") == "admitted" or (row or {}).get("status") in _TRULY_TERMINAL_STATUSES):
            if successor in seen:
                gap = "episode_chain_cycle"
                break
            if len(seen) >= WORK_CHAIN_MAX_HOPS:  # keep the same durable-member bound as admission
                gap = "episode_chain_depth_exceeded"
                break
            task_id, prior = successor, row
            seen.add(task_id)
        elif (claim.get("state", "bound") == "bound"
              and (proven or ("continuation_admission" not in (row or {})
                              and _episode_binding(prior).get("predecessor_task_id") == task_id))):
            if row is None and not obs.pending_absence(successor):
                valid = False
                break
            return settled()  # The predecessor can retry a pending Continue.
        else:
            break
    named = successor or task_id
    obs.gaps.append({"reason": gap, "task_id": named})
    obs.episode_unread = obs.episode_unread or not valid or named in obs.unreadable
    return task_id, True


def _earlier_check_barred(drive_root: Any, current: Mapping[str, Any], members: List[Dict[str, Any]],
                          runs: List[Mapping[str, Any]], obs: _Observations) -> bool:
    """What outranks a waiting Continue's Resume check in this read (``work_status.earlier_starts``): earlier work
    observed at work (another member of the work, or a bound run of its tree, which the door's census would name), the
    Continue's own recorded Stop or end, or its passed deadline. A Pause, Panic or Restart has already replaced the wait."""
    from ouroboros.cancel_intents import cancel_pending
    from supervisor.queue_timeouts import _task_deadline_ts

    task_id = str(current.get("task_id") or "")
    stored = obs.result(task_id) or {}
    return (any(member is not current and member["activity"] in {"working", "queued", "waiting"} for member in members)
            or any(run["kind"] == "run" and not run.get("unbound") for run in runs)
            or stored.get("status") in _TRULY_TERMINAL_STATUSES or owner_stopped(stored)
            or cancel_pending(drive_root, task_id)
            or _task_deadline_ts(stored, missing=float("inf")) <= time.time())


def _ended_pause_target(current_id: str, roots: set[str], helper_roots: set[str],
                        ordinary_run_roots: set[str], obs: _Observations) -> str:
    """The ended tree root the owner's Pause reaches (``owner_pause_control._late_work`` / ``_ended_tail``).

    A root may take Pause for a living helper or a bound ordinary run on a non-owner-stopped terminal record,
    unless a Stop is already pending there. Only the latest episode's own tree may take Pause while it holds
    custody; otherwise one unambiguous pausable earlier root keeps its Pause at its own target."""
    def pausable(root_id: str) -> bool:
        if root_id in obs.unreadable:  # The late Pause door needs a readable root.
            return False
        if root_id not in helper_roots:
            if root_id not in ordinary_run_roots:
                return False
            stored_root = obs.result(root_id) or {}
            if stored_root.get("status") not in _TRULY_TERMINAL_STATUSES or owner_stopped(stored_root):
                return False
        # The ended root need not have a census row. Read the same durable Stop intents as the Pause door,
        # once for the whole projection; a pending parked Close is not a Stop.
        return root_id not in obs.task_reads.cancel_intents(obs.drive_root)

    candidates = (current_id,) if current_id in roots else roots
    available = [root for root in candidates if pausable(root)]
    return available[0] if len(available) == 1 else ""


def _episode_row(row: Mapping[str, Any], raw: Mapping[str, Any], root_id: str) -> bool:
    """A live episode root: a non-child row that is its root, or a retry attempt standing for that root."""
    if row.get("parent_task_id") or raw.get("parent_task_id"):
        return False
    original = str(row.get("original_task_id") or raw.get("original_task_id") or "")
    return str(row.get("activity_id") or "") == root_id or original == root_id


def _root_of(row: Mapping[str, Any], raw: Mapping[str, Any]) -> str:
    task_id = str(row.get("activity_id") or "")
    if row.get("parent_task_id") or raw.get("parent_task_id"):
        return str(row.get("root_task_id") or raw.get("root_task_id") or task_id)
    return str(row.get("original_task_id") or raw.get("original_task_id") or task_id)


def _model_payer(facts: Mapping[str, Any]) -> Any:
    return facts.get("model_payer_root") or facts.get("budget_drive_root")


def _member_raw(row: Mapping[str, Any], raw: Mapping[str, Any], obs: _Observations, root_id: str) -> dict:
    hold = raw.get("_budget_pause_hold") if isinstance(raw.get("_budget_pause_hold"), dict) else {}
    pause = raw.get("_budget_pause") if isinstance(raw.get("_budget_pause"), dict) else {}
    facts: Dict[str, Any] = {"hold": hold, "paused_at": pause.get("paused_at") or pause.get("requested_at"),
                             "running": bool(raw.get("running", row.get("live"))), **dict(raw)}
    facts["execution_transport"] = (raw.get("metadata") or {}).get("execution_transport")
    if row.get("phase") in {"budget_pausing", "budget_paused"} and (raw.get("owner_pause_warm") or row.get("kind") == "direct_chat"):
        # Parked warm under a Pause still settling: the review it already sent still runs beside it.
        facts["sent_review"] = obs.sent_review(str(row.get("activity_id") or ""))
    if row.get("phase") in {"budget_paused", "budget_pausing"}:
        from ouroboros.control_actor import pause_author

        fence = obs.fence(root_id, raw.get("budget_drive_root"))
        # The Pause is dated from its press: a settling fence restamps ``paused_at``.
        facts["paused_at"] = fence.get("requested_at") or fence.get("paused_at") or facts["paused_at"]
        facts["pause_by"] = pause_author(fence)
        facts["fences"] = {"owner": fence}
        facts["model_handoffs"] = obs.model_handoffs(root_id, _model_payer(raw))
        facts["parked"] = [str(task) for task in fence.get("parked_members") or () if task]
        facts["resume_attempt"] = obs.resume_attempt(str(row.get("activity_id") or ""), raw.get("budget_drive_root"))
    return facts


def _inflight_upkeep(root_key: str, known: set) -> List[Dict[str, Any]]:
    """Answer upkeep this process still runs for a task no census row names (a direct turn after its answer)."""
    from ouroboros.post_task_checkpoint import POST_TASK_SYNTHESIS_INFLIGHT, POST_TASK_SYNTHESIS_LOCK

    with POST_TASK_SYNTHESIS_LOCK:
        task_ids = [task for (path, task) in POST_TASK_SYNTHESIS_INFLIGHT if path == root_key and task not in known]
    return [{"activity_id": task_id, "phase": "finalizing", "kind": "direct_chat"} for task_id in task_ids]


def _open_runs(drive_root: Any, state=None) -> Dict[str, List[Any]]:
    """Delegated runs with a durable start and no settlement, by their tree's root: members of that root's work,
    which the cascade Stop of that root cancels. A settled run custody still holds (an undisposed patch) runs
    nothing and is not a member; nor is a run the engine already reported finished while its settlement is owed."""
    from ouroboros.delegate_custody_reconcile import open_runs, run_tree_id
    from ouroboros.delegate_custody import TERMINAL_STATES

    held: Dict[str, List[Any]] = {}
    for entry in open_runs(drive_root, state):
        root_id = run_tree_id(entry)
        if root_id and not getattr(entry, "terminal_state", "") and getattr(entry, "resume_start_state", None) not in TERMINAL_STATES:
            held.setdefault(root_id, []).append(entry)
    return held


def _work_custody(root, obs):
    try:
        state, starts, unreadable = open_work_custody(root)
        held = _open_runs(root, state)
    except Exception:
        held, starts, unreadable = {}, {}, True
    if unreadable:
        obs.read_failed = True
        obs.gaps.append({"reason": "delegated_custody_unavailable"})
    return held, starts, unreadable


def _typed_run(entry: Any, obs: _Observations, raw: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    """One open run as a work tail (``work_status.run_tail``): review work, a live run, or a run nobody can confirm,
    from the run's ``source``, its own task's stored outcome and that task's live Pause."""
    task_id = str(entry.task_id or "")
    owner = obs.result(task_id) if task_id else None
    stops = obs.stop_unknown(task_id, (raw.get(task_id) or {}).get("budget_drive_root"), owner) if task_id else None
    kind, state = ws.run_tail(getattr(entry, "source", ""), owner,
                              stop_unknown=stops is None or str(entry.run_id) in stops,
                              start_state=getattr(entry, "resume_start_state", None))
    return {"run_id": str(entry.run_id), "task_id": task_id, "kind": kind, "state": state}


def observe_member_runs(root: Any, runs: dict, *, recorded: bool = False) -> dict:
    """Label addressed member runs for both the work view and the peer roster. Custody still owns Stop.

    ``recorded`` (the roster's; a worker holds no body observer): a run its registration typed live that no current
    observation answered also carries ``seen``, what the body's dated record last saw of its work
    (``delegate_feed.recorded_activity``). It stays unknown; ``work_status`` says ``seen`` in past words only."""
    from ouroboros.delegate_feed import current_activities, recorded_activity

    held = [key for key, run in runs.items() if run["state"] == "live"] if recorded else []
    activities = current_activities(root, runs)
    for key, run in runs.items():
        run["state"] = {True: "live", False: "open", None: "unknown"}[activities.get(key)]
    for key in held:
        if activities.get(key) is None:
            runs[key]["seen"] = recorded_activity(root, *key)
    return activities


def _since(row: Mapping[str, Any]) -> Optional[float]:
    """The work's start in epoch seconds: a census row's number, or a stored result's ISO time."""
    value = row.get("started_at")
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        pass
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def works_snapshot(drive_root: Any, owners: Iterable[Mapping[str, Any]], raw_facts: Mapping[str, Mapping[str, Any]],
                   *, complete: bool = True, bindings: _Bindings | None = None,
                   publication: Optional[dict] = None,
                   questions: Iterable[Mapping[str, Any]] = (),
                   verdicts: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    """``works``, ``rooms``, ``work_summary``, ``works_complete`` and ``works_gaps`` for ``/api/state``;
    ``bindings`` answers for named tasks only (``_bound_room``). ``questions`` are Main's current questions
    (``main_decisions``), which the owner's turn of each room counts as Main's pill does. ``verdicts`` is that same
    measurement's answer for the owner actions (``main_decisions_snapshot``'s out-parameter): given, an action stands in
    the room it proved (a work keeps its own home), never where the census's provisional address put it, and one it
    could not prove is no turn anywhere and a ``works_gaps`` entry; without it the census rows decide, as before.
    The optional ``publication`` collects the read dependencies and reuse witness off the wire. Never raises."""
    try:
        return _snapshot(drive_root, list(owners or ()), dict(raw_facts or {}), complete,
                         bindings if bindings is not None else {}, publication, list(questions or ()), verdicts)
    except Exception:
        log.debug("Work projection unavailable for /api/state", exc_info=True)
        return {"works": [], "rooms": {}, "work_summary": ws.roll_up_summary({}, [], complete=False),
                "works_complete": False, "works_gaps": [{"reason": "work_projection_unavailable"}]}


def durable_binding(row: Mapping[str, Any], task_id: Any, bindings: _Bindings) -> Optional[Mapping[str, Any]]:
    """The first durable move of this task, its parent or its root. An unreadable binding stops the
    walk and marks this task unplaced. An origin-bound row only gates conversion."""
    for key in (task_id, row.get("parent_task_id"), row.get("root_task_id")):
        try:
            binding = bindings.get(str(key)) if key else None
        except InvalidBinding:
            if not isinstance(bindings, WorkBindings):
                raise
            bindings.unplaced.add(str(task_id))
            return None
        if isinstance(binding, dict) and not binding.get("origin_bound"):
            return binding
    return None


def _named(value: Any) -> bool:
    """Whether a stored row names an id at all. A chat id is a value, never a truth value: 0 is the hidden partition
    (``chat_id_policy.HIDDEN_CHAT_ID``), a real room; only a missing id (None, or the empty string) is absent."""
    return value is not None and value != ""


def _bound_room(row: Mapping[str, Any], task_id: str, bindings: _Bindings) -> Mapping[str, Any]:
    """A stored row's room by ``durable_binding``. Unbound, the row's own room stands."""
    if isinstance(bindings, WorkBindings):
        bindings.include((task_id, row.get("parent_task_id"), row.get("root_task_id")))
    binding = durable_binding(row, task_id, bindings)
    if binding is None or not _named(binding.get("chat_id")):
        return row
    return {**row, "chat_id": binding["chat_id"], "project_id": str(binding.get("project_id") or "")}


def _snapshot(drive_root: Any, owners: List[Mapping[str, Any]], raw: Dict[str, Mapping[str, Any]],
              complete: bool, bindings: _Bindings, publication: Optional[dict], questions: Iterable[Mapping[str, Any]],
              verdicts: Optional[Mapping[str, Mapping[str, Any]]] = None) -> Dict[str, Any]:
    from ouroboros.store_hot_facts import snapshot

    obs = _Observations(drive_root)
    custody = _work_custody(drive_root, obs)
    # One hot read per store. A parked member's Resume attempt and its root's fence live on the payer.
    # Only a row captured here lets read_invalid distinguish stored damage from a failed read.
    known = {str(row.get("activity_id") or "") for row in owners} | set(raw) | set(obs.previous)
    requests = [(drive_root, task_id) for task_id in known if task_id]
    for row in owners:
        if row.get("phase") in {"budget_paused", "budget_pausing"}:
            task_id = str(row.get("activity_id") or "")
            facts = raw.get(task_id) or {}
            payer = facts.get("budget_drive_root") or drive_root
            requests.extend(((payer, task_id), (payer, _root_of(row, facts))))
    with snapshot(requests):
        projected = _project(drive_root, owners, raw, complete, obs, bindings, questions, verdicts, custody=custody)
    helpers = {str(row.get("activity_id") or ""): row for row in owners
               if row.get("parent_task_id") or (raw.get(str(row.get("activity_id") or "")) or {}).get("parent_task_id")}
    if helpers:
        spent = member_usage(drive_root, [(task_id, _root_of(row, raw.get(task_id) or {}), _model_payer(raw.get(task_id) or {}))
                                          for task_id, row in helpers.items()], obs)
        for work in projected["works"]:
            for task_id, state in work["members"]["states"].items():
                if task_id in spent:
                    state["usage"] = spent[task_id]
    obs.keep()
    if publication is not None:
        publication.update(roots=list(obs.dependency_roots), runs=obs.member_run_activity,
                           reusable=not obs.read_failed and obs.task_reads.effective_read_complete)
    return projected


def _work_convertible(
    drive_root: Any, work_id: str, current_id: str, entry: Dict[str, Any], work: Dict[str, Any],
    room_row: Dict[str, Any], current_row: Optional[Dict[str, Any]], facts: Any,
    raw: Dict[str, Mapping[str, Any]], bindings: _Bindings, obs: _Observations,
) -> Optional[bool]:
    """Resolve convertibility independently of work confirmation. Unavailable proof returns None or raises."""
    from ouroboros.dialogue_store import OWNER_ROOMS
    from ouroboros.project_placement import convertible_to_project, is_main_room_record

    raw_room = room_row.get("chat_id")
    try:
        room_int = int(raw_room) if raw_room is not None and not isinstance(raw_room, bool) else None
    except (TypeError, ValueError):
        room_int = None
    if (room_int is None or not OWNER_ROOMS[0] <= room_int <= OWNER_ROOMS[1]
            or work.get("project_id") or work.get("place_turn")):
        return False
    family_ids = [work_id, current_id, *entry["roots"]]
    first_src = obs.result(work_id) if work_id != current_id else None
    if work_id in obs.unreadable:  # A failed first record leaves no conversion proof to look for in the family.
        return None
    if work_id != current_id:
        from supervisor.continuation_admission import verified_work_episodes

        family_ids.extend(_named_episodes((current_id,), raw, obs)[0])
        if not obs.unreadable.isdisjoint(family_ids):
            return None
        family_ids.extend(verified_work_episodes(drive_root, current_id, strict=True,
                                                 observed_origin=work_id, recover_tapped=obs.recover_tapped))
    raw_entry = raw.get(current_id) if isinstance(raw.get(current_id), Mapping) else None
    conv_src = obs.result(current_id) or (facts if isinstance(facts, Mapping) and facts and facts is not raw_entry else None)
    source = conv_src or raw_entry or current_row or {}
    if isinstance(bindings, WorkBindings):
        # Include the retry and lineage keys convertible_to_project would otherwise open separately.
        family_ids.extend(source.get(key) for key in ("parent_task_id", "root_task_id", "original_task_id"))
        if bindings.family_bound(tuple(dict.fromkeys(str(tid).strip() for tid in family_ids if tid))):
            return False
    else:
        # Standalone callers can supply a partial display map, even a nonempty one.
        ids = tuple(dict.fromkeys(tid for tid in family_ids if tid))
        if any(durable_binding({}, tid, bindings) for tid in ids):
            return False
        if work_id != current_id:
            from ouroboros.projects_registry import project_binding_for_task

            if any(project_binding_for_task(drive_root, tid, strict=True) for tid in ids):
                return False
    if room_int != WEB_UI_CHAT_ID:
        project_chat_ids = obs.conversion_rooms(room_int)
        room_rec = {**source, "chat_id": room_int}
        main = is_main_room_record(room_rec, drive_root=drive_root, project_chat_ids=project_chat_ids)
        if main is not True:
            return False if main is False else None
    if first_src:
        return convertible_to_project(first_src, main_room=True)
    if conv_src or work_id != current_id:
        return convertible_to_project(source, main_room=True, drive_root=drive_root, strict=True,
                                      check_binding=not isinstance(bindings, WorkBindings))
    if isinstance((raw_entry or {}).get("convertible_to_project"), bool):
        return raw_entry["convertible_to_project"]
    if work.get("kind") == "direct":
        return True
    return convertible_to_project(raw_entry or current_row, main_room=True, bound=False)


def _project(drive_root: Any, owners: List[Mapping[str, Any]], raw: Dict[str, Mapping[str, Any]],
             complete: bool, obs: _Observations, bindings: _Bindings,
             questions: Iterable[Mapping[str, Any]] = (), verdicts: Optional[Mapping[str, Mapping[str, Any]]] = None,
             *, custody=None) -> Dict[str, Any]:
    from supervisor.continuation_admission import ContinueRefusal

    # The decision lists already report a failed census batch. Later reads and damaged rows have their own gaps.
    unplaced_actors = bindings.unplaced if isinstance(bindings, WorkBindings) else set()
    reported = bindings.failed & unplaced_actors if isinstance(bindings, WorkBindings) and verdicts is not None else set()
    rows: Dict[str, Dict[str, Any]] = {}
    census_roots: set[str] = set()
    for row in owners:
        task_id = str(row.get("activity_id") or "")
        if task_id and task_id not in rows:
            rows[task_id] = dict(row)
            if _episode_row(row, raw.get(task_id) or {}, task_id):
                census_roots.add(task_id)
    try:
        upkeep = _inflight_upkeep(obs.primary_key, set(rows))
        if isinstance(bindings, WorkBindings):
            bindings.include(row["activity_id"] for row in upkeep)
        for row in upkeep:
            facts = obs.result(row["activity_id"]) or {}
            room = _bound_room(facts, row["activity_id"], bindings)  # a moved task's upkeep runs in its Project
            row.update({key: room[key] for key in ("chat_id", "project_id") if _named(room.get(key))})
            row["kind"] = "direct_chat" if facts.get("_is_direct_chat", True) else "managed_task"
            rows[row["activity_id"]] = row
    except Exception:
        complete = False
        obs.read_failed = True
        obs.gaps.append({"reason": "answer_upkeep_unavailable"})
    held, unbound, unavailable = custody if custody is not None else _work_custody(drive_root, obs)
    if isinstance(bindings, WorkBindings):
        bindings.include(held)
    obs.chats.update(row["chat_id"] for row in rows.values()
                     if type(row.get("chat_id")) is int and not row.get("project_id"))
    complete = complete and not unavailable
    memo: Dict[str, Tuple[Tuple[str, str], str]] = {}
    groups: Dict[str, Dict[str, Any]] = {}

    def group(work_id: str) -> Dict[str, Any]:
        return groups.setdefault(work_id, {"rows": [], "roots": set(), "runs": [], "name": ""})

    # Give the bounded identity memo a stable visit order, without reordering the census members on the wire.
    roots_by_member = {task_id: _root_of(row, raw.get(task_id) or {}) for task_id, row in rows.items()}
    for root_id in sorted(set(roots_by_member.values())):
        _work_of(root_id, raw, obs, memo, census_roots=census_roots)
    member_work = {}
    for task_id, row in rows.items():
        facts = raw.get(task_id) or {}
        root_id = roots_by_member[task_id]
        work_id, name = memo[root_id][0]
        member_work[task_id] = work_id
        entry = group(work_id)
        entry["rows"].append((row, facts, root_id))
        entry["roots"].add(root_id)
        entry["name"] = entry["name"] or name
    obs.prime_model_handoffs((root_id, _model_payer(facts)) for entry in groups.values()
                             for row, facts, root_id in entry["rows"]
                             if row.get("phase") in {"budget_paused", "budget_pausing"})
    for root_id in sorted(held):
        _work_of(root_id, raw, obs, memo, census_roots=census_roots)
    member_runs, ordinary_run_roots = {}, set()
    for root_id, runs in held.items():
        work_id, name = memo[root_id][0]
        entry = group(work_id)
        for run in runs:
            typed = _typed_run(run, obs, raw)
            entry["runs"].append(typed)
            if typed["kind"] == "run":
                ordinary_run_roots.add(root_id)
            task_id = typed["task_id"]
            if typed["kind"] == "run" and task_id in member_work:
                if member_work[task_id] != work_id:
                    typed["state"] = "unknown"
                    continue
                key = (task_id, typed["run_id"], str(getattr(run, "invocation_id", "") or ""))
                member_runs[key] = typed
        entry["roots"].add(root_id)
        entry["name"] = entry["name"] or name
    if member_runs:
        obs.member_run_activity = observe_member_runs(drive_root, member_runs)
    lost_starts = {}
    for tree, starts in (sorted(unbound.items()) if groups else ()):
        if accepted := {invocation for invocation, lookup_only in starts if lookup_only}:
            # A work's own id needs no read; a root already placed keeps that placement.
            address = (tree if tree in groups and tree not in memo
                       else _work_of(tree, raw, obs, memo, census_roots=census_roots)[0])
            if address in groups:
                groups[address].setdefault("accepted_starts", set()).update(accepted)  # Never a Stop target.
            elif address in obs.unverified:
                lost_starts[tree] = accepted
                obs.gaps.append({"reason": "episode_record_unavailable", "task_id": tree})
    works: List[Dict[str, Any]] = []
    moved, unconfirmed = {}, []  # owner actions placed elsewhere or not proved
    # The census rows' own names: what a sleep waits for is said by them, never by an id or a new read.
    names = {task_id: _first_name(facts) for task_id, facts in raw.items()}
    # Use the shown work name (else the episode's) for both the logical root and its attempt in queue reasons.
    shown = {}
    unplaced = {root for address in obs.unverified for root in groups.get(address, {}).get("roots", ())}
    lost_invocations = {invocation for starts in lost_starts.values() for invocation in starts}
    for entry in groups.values():
        episodes = [(row, facts) for row, facts, root in entry["rows"] if _episode_row(row, facts, root)]
        work_name = entry["name"] or next(filter(None, (_first_name(facts, row) for row, facts in episodes)), "")
        ids = [*entry["roots"], *(str(row.get("activity_id") or "") for row, _facts in episodes)]
        shown.update((key, work_name) for key in ids if work_name and key)
    deferred = set()
    for work_id, entry in groups.items():
        # A census member, even a helper alone, vouches for its tree and Stop.
        # An unplaced run alone stays in the roster until its work is known (#3428).
        if not entry["rows"] and work_id in obs.unverified:
            deferred.update((work_id, obs.unverified[work_id]))
            continue
        members, live_roots, helper_roots, paused_roots = [], [], set(), {}
        for row, facts, root_id in entry["rows"]:
            member = ws.member_with_words(row, _member_raw(row, facts, obs, root_id), names, shown)
            members.append(member)
            if _episode_row(row, facts, root_id):
                live_roots.append((row, facts, member, root_id))
            elif member["activity"] in {"working", "queued", "waiting"}:
                helper_roots.add(root_id)
            if row.get("phase") in {"budget_paused", "budget_pausing"}:
                drive = facts.get("budget_drive_root") or drive_root
                if fence_closed(obs.fence(root_id, drive)):
                    paused_roots.setdefault(root_id, {})[obs.drive_key(drive)] = drive
        accepted = entry.get("accepted_starts", frozenset())
        pending = set(accepted)
        for tree, payers in sorted(paused_roots.items()):
            pending.update(invocation for invocation, _ in unbound.get(tree, ()))
            for payer, drive in payers.items():
                if payer == obs.primary_key:
                    continue
                other, gap = unbound_run_tails(drive, tree)
                pending.update(start["run_id"] for start in other)
                if gap:
                    complete = False
                    obs.read_failed = True
                    obs.gaps.append({"reason": "delegated_custody_unavailable", "task_id": tree, "error": gap})
        entry["runs"].extend(_typed_unbound(invocation) for invocation in sorted(pending))
        current_row = current_state = None
        current_root = ""
        if live_roots:
            row, facts, member, current_root = max(live_roots, key=lambda item: float(item[0].get("started_at") or 0.0))
            episode = {"task_id": row["activity_id"], "state": member}
            unproven, outcome = False, ""
            if row.get("phase") == "finalizing":
                # A split-drive root's census row stays its canonical hot row (running) until copy-back: its
                # settled word is the effective result's, as its card reads it; neither known says none.
                try:
                    effective = obs.effective(str(row["activity_id"]))
                except Exception:
                    log.debug("Work projection could not read %s", row.get("activity_id"), exc_info=True)
                    effective = {}
                    obs.read_failed = True
                outcome = next((word for word in (ws.shown_outcome(effective or {}), ws.shown_outcome(row))
                                if word in _TRULY_TERMINAL_STATUSES), "")
            room_row, current_row, current_state = row, row, member
        else:
            episode_id, unproven = _latest_episode(work_id, obs, roots=entry["roots"])
            stored = obs.result(episode_id) or {}
            episode = {"task_id": episode_id}
            outcome = "" if unproven else ws.shown_outcome(stored)
            # Prefer a placed helper. Only a work without members needs the stored episode's room.
            room_row = min((row for row, _, _ in entry["rows"]), default=None,
                           key=lambda row: row["activity_id"] in unplaced_actors) or _bound_room(stored, episode_id, bindings)
            facts = raw.get(episode_id) or stored
        name = entry["name"] or _first_name(facts)
        if verdicts is not None:  # the work keeps its home; where each of its owner actions stands is the measurement's
            for member in members:
                ws.settle_actions(member, str(room_row.get("chat_id") or 0), verdicts, moved, unconfirmed)
        current_id = str(episode["task_id"])
        room_gaps = {current_id} & unplaced_actors
        if current_row is None and unplaced_actors:
            room_gaps.update(m["task_id"] for m in members if m["task_id"] in unplaced_actors)
        durable = obs.result(current_id)  # Already memoized for a tail-only episode.
        episode_ids = entry["roots"] | {current_id}
        anchors = episode_ids | {work_id}
        unread = (episode_ids & obs.unreadable) | {obs.unverified[ep] for ep in anchors if ep in obs.unverified}
        if not (unplaced <= episode_ids and lost_invocations <= accepted):
            before, after = set(), set()
            named, frontier = _named_episodes(anchors, raw, obs, adjacency=(before, after))
            # An unreadable address with both its neighbors accounted for cannot hide another root.
            blocked = (named & obs.unreadable) - ((before | {work_id}) & after)
            unread.update((named & unplaced) - episode_ids)
            unread.update(tree for tree in named if tree in lost_starts and not lost_starts[tree].issubset(accepted))
            if not unread:
                unread.update((blocked if unproven else blocked - {work_id}) or frontier)
        # Only live rows or runs supply Stop targets. A retry's original belongs to the current
        # episode. An answered successor with no custody adds no target; the earlier roots keep theirs.
        earlier = sorted(root for root in entry["roots"] if root not in {current_id, current_root})
        logical = [current_root] if current_root and current_root != current_id else []
        ended = [] if current_state is not None or current_id not in entry["roots"] else [current_id]
        presence_turn = bool((raw.get(current_id) or {}).get("_presence_turn"))
        checkable = bool(current_state is not None and current_state.get("check")
                         and not _earlier_check_barred(drive_root, current_state, members, entry["runs"], obs))
        # Without a proven order all targets keep Stop; only a unique tree may take Pause.
        unordered = unproven and len(entry["roots"]) > 1
        controls = ws.controls_for(current_state, current_row, earlier_live=() if unordered else earlier,
                                   live_roots=ended + logical + earlier, presence_turn=presence_turn,
                                   earlier_check=checkable)
        from ouroboros.task_carrier import is_live_call, owner_wait_surface
        from ouroboros.owner_model import eligibility

        raw_row = raw.get(current_id) or {}
        if (current_state is not None and durable and current_state["activity"] in {"working", "queued", "waiting"}
                and raw_row.get("queue_custodied", True) is not False
                and not (current_row.get("kind") == "presence" and not current_row.get("executor"))
                and not is_live_call({"execution_owner": {"executor": current_row.get("executor")}})
                and not eligibility(durable) and durable.get("status") not in _TRULY_TERMINAL_STATUSES):
            model_control: dict[str, Any] = {"action": "model", "target": current_id}
            if not owner_wait_surface(raw_row, durable):
                model_control["can_wait"] = False
            controls.append(model_control)
        # A Stop whose own target's door has nothing to reach is no control; every other target keeps its Stop.
        controls = [control for control in controls if not (
            control["action"] in {"stop", "stop_earlier"} and (raw.get(control["target"]) or {}).get("nothing_to_stop"))]
        # A duplicate Stop would break single-action confirmation.
        stop_targets = {control["target"] for control in controls if control["action"] == "stop"}
        earlier_targets = {control["target"] for control in controls if control["action"] == "stop_earlier"}
        if earlier_targets and earlier_targets == stop_targets:
            controls = [control for control in controls if control["action"] != "stop_earlier"]
        if current_state is None:
            if pause_target := _ended_pause_target("" if unordered else current_id, entry["roots"], helper_roots,
                                                   ordinary_run_roots, obs):
                controls.insert(0, {"action": "pause", "target": pause_target})
            # An ended author is never run again. Each held helper has its own
            # addressed Resume in Activity; a work-level press selects none.
            controls.extend({"action": "resume", "target": member["task_id"], "scope": "single"}
                            for member in members if member["activity"] == "paused" and member.get("resumable")
                            and member.get("stop", {}).get("scope") != "tree")
        closes = {member["task_id"]: member["close_expired"] for member in members if member.get("close_expired")}
        controls = [*closes.values(), *(control for control in controls  # Close replaces Resume; a granted Stop stays
                                        if control["target"] not in closes or control["action"] != "resume")]
        home = {"kind": "direct" if room_row.get("kind") == "direct_chat" else "task",
                "project_id": str(room_row.get("project_id") or "")}
        if presence_turn or (current_row or {}).get("kind") == "presence":
            home["place_turn"] = True
        try:
            convertible = not (unread or unproven or room_gaps) and _work_convertible(
                drive_root, work_id, current_id, entry, home, room_row, current_row, facts, raw, bindings, obs)
        except ContinueRefusal as exc:
            convertible = None if exc.revision_covered is None else False
            # A readable pending publication is not a gap, but its disk certificate is not in the reuse key.
            obs.read_failed |= exc.revision_covered is not True
        except Exception:
            log.debug("Work conversion proof unavailable for %s", current_id, exc_info=True)
            convertible = None
        complete = complete and not unread and convertible is not None
        if convertible is None:
            obs.gaps.append({"reason": "conversion_rooms_unavailable", "task_id": current_id})
            obs.read_failed = True
        # A failed model or conversion read says nothing about the episode or its known control doors.
        gaps = [{"reason": "episode_record_unavailable", "task_id": root} for root in sorted(unread)]
        gaps.extend({"reason": "task_bindings_unavailable", "task_id": tid} for tid in sorted(room_gaps))
        work = ws.roll_up_work(work_id, members, episode=episode, name=name, room=room_row.get("chat_id"),
                               focus=(facts or {}).get("focus"), runs=entry["runs"], outcome=outcome, gaps=gaps)
        work.update(home, since=_since(room_row), controls=controls, convertible_to_project=bool(convertible))
        if accepted:
            work["unbound_start"] = True  # the Stop confirmation reads this (task_control_menu.js UNBOUND_STOP_BODY)
        if current_row is not None and current_row.get("lead"):
            work["lead"] = current_row["lead"]
            if isinstance(current_row.get("processing"), dict):
                work["processing"] = current_row["processing"]
        from ouroboros.gateway.model_routing import result_view

        if not (unproven or presence_turn or home.get("place_turn")) and (routed := result_view(current_row, durable)):
            work["model_routing_result"] = routed
        # The owner's message it answers: a direct turn's census row names it, a queue row's own origin does, and what
        # runs on after the answer has the stored task's.
        cmid = room_row.get("client_message_id")
        for record in (facts, durable):
            if not cmid and isinstance(origin := (record or {}).get("origin_message_ref"), Mapping):
                cmid = origin.get("client_message_id")
        if cmid:
            work["client_message_id"] = str(cmid)
        works.append(work)
    from ouroboros.window_preview import attach_offers

    attach_offers(drive_root, works, rows, raw)
    works.sort(key=lambda work: (str(work.get("room") or ""), ws._rank(work["activity"]),
                                 -float(work.get("since") or 0.0), work["work_id"]))
    # Readers keep deferred or provisional rows until a whole projection settles them (#3428).
    complete = complete and not (obs.unverified or obs.episode_unread or obs.model_gaps)
    deferred.difference_update(g["task_id"] for g in obs.gaps if g["reason"] == "episode_record_unavailable")
    obs.gaps.extend({"reason": "episode_record_unavailable", "task_id": tid} for tid in sorted(deferred))
    if unplaced_actors:
        complete, obs.read_failed = False, True
        obs.gaps.extend({"reason": "task_bindings_unavailable", "task_id": tid} for tid in sorted(unplaced_actors - reported))
    obs.gaps.extend({"reason": "attempt_custody_unreadable", "task_id": root} for root in sorted(obs.model_gaps))
    # What waits for the owner is one set: a current question is its room's turn, in its work's when one holds it.
    loose = ws.place_actions(ws.place_questions(works, questions), moved)
    obs.gaps.extend({"reason": "owner_action_unconfirmed", "task_id": task_id} for task_id in dict.fromkeys(unconfirmed))
    by_room: Dict[str, List[Dict[str, Any]]] = {}
    for work in works:
        by_room.setdefault(str(work.get("room") or 0), []).append(work)
    rooms = {chat: ws.roll_up_room(by_room.get(chat, []), complete=complete, questions=loose.get(chat, ()))
             for chat in [*by_room, *(chat for chat in loose if chat not in by_room)]}
    return {"works": works, "rooms": rooms, "work_summary": ws.roll_up_summary(rooms, works, complete=complete),
            "works_complete": bool(complete), "works_gaps": obs.gaps}
